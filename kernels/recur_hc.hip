// Loop4-HC v3.0's depth-attention bridges (include/osmos/gpu/recur_bridge_ops.h): DepthAttnResWorkspaceEntry and
// DepthAttnResCrossPassMixer (0xBakeer/Loop4-HC-v3.0-Qwen4-35B-A3B, loop4hc/modules.py, Apache-2.0), F32, each row's
// sums in the header's order. a port of our Talus/Strata loop4hc_bridge.cuh (aiordanescu/talus-public c1967a9),
// literal where that one used associativity (k_j itself, unit(C_j) from C_j's own mean) and with lane.h's exp, so
// src/recur/ref_hist.c repeats it bit for bit
#include "block.h"
#include "launch.h"
#include "recur_lowrank.h"
#include "recur_math.h"

namespace {

using launches::ok;
using launches::st;
constexpr uint32_t kT = RECUR_THREADS, kTile = RECUR_TILE, kQ = RECUR_QUERY, kK = RECUR_CAND_MAX;
constexpr uint32_t kQParts = kT / kQ;

struct HistArgs {
  RecurHistDev h;
  const float* base;
  const float* prev[kK - 1];
  uint32_t K, n, in;
  float *s, *xin;
};

// NV sums at once, each by block_sum's tree (the same order as NV calls of it)
template <int NV>
__device__ inline void tree_sums(float (&v)[NV], float* lds) {
#pragma unroll
  for (int k = 0; k < NV; k++) lds[k * kT + threadIdx.x] = v[k];
  __syncthreads();
  for (uint32_t s = kT / 2; s > 0; s >>= 1) {
    if (threadIdx.x < s)
#pragma unroll
      for (int k = 0; k < NV; k++) lds[k * kT + threadIdx.x] += lds[k * kT + threadIdx.x + s];
    __syncthreads();
  }
#pragma unroll
  for (int k = 0; k < NV; k++) v[k] = lds[k * kT];
  __syncthreads();
}

// grid (hc, tiles): one stream c of up to kTile rows - s and the bridge's normalized inputs xin
__global__ __launch_bounds__(kT) void attn_kernel(HistArgs a) {
  __shared__ float lds[kK * kT];
  __shared__ float m[kTile][kK], u[kTile][kK], alpha[kTile][kK];
  __shared__ float qs[kTile][kQ], kv[kTile][kK][kQ];
  const uint32_t c = blockIdx.x, t0 = blockIdx.y * kTile, nt = min(kTile, a.n - t0), K = a.K, d = a.h.d;
  const uint64_t D = (uint64_t) a.h.hc * d;
  auto raw = [&](uint32_t j, uint32_t t) {
    return (j ? a.prev[j - 1] : a.base) + (uint64_t) (t0 + t) * D + (uint64_t) c * d;
  };
  // the candidates' rms-match scales m_j, then their unit scales u_j = 1 / rms(C_j), C_j = raw_j m_j
  for (uint32_t t = 0; t < nt; t++) {
    float ss[kK];
#pragma unroll
    for (uint32_t j = 0; j < kK; j++) ss[j] = 0.0f;
    for (uint32_t i = threadIdx.x; i < d; i += kT)
#pragma unroll
      for (uint32_t j = 0; j < kK; j++)
        if (j < K) ss[j] = fmaf(raw(j, t)[i], raw(j, t)[i], ss[j]);
    tree_sums<kK>(ss, lds);
    if (threadIdx.x < K) {
      const uint32_t j = threadIdx.x;
      m[t][j] = j ? recur_rms(ss[0], d) / recur_rms(ss[j], d) : 1.0f;
    }
    __syncthreads();
#pragma unroll
    for (uint32_t j = 0; j < kK; j++) ss[j] = 0.0f;
    for (uint32_t i = threadIdx.x; i < d; i += kT)
#pragma unroll
      for (uint32_t j = 0; j < kK; j++)
        if (j < K) {
          const float v = raw(j, t)[i] * m[t][j];
          ss[j] = fmaf(v, v, ss[j]);
        }
    tree_sums<kK>(ss, lds);
    if (threadIdx.x < K) u[t][threadIdx.x] = 1.0f / recur_rms(ss[threadIdx.x], d);
    __syncthreads();
  }
  // q[t] = unit(base) q_proj + q_hor; k_j[t] = unit(C_j) k_proj: query value qi, part p's run over i = p, + kQParts
  const uint32_t qi = threadIdx.x % kQ, p = threadIdx.x / kQ;
  const float *qp = a.h.q_proj + (uint64_t) c * d * kQ, *kp = a.h.k_proj + (uint64_t) c * d * kQ;
  {
    float acc[kTile];
#pragma unroll
    for (uint32_t t = 0; t < kTile; t++) acc[t] = 0.0f;
    for (uint32_t i = p; i < d; i += kQParts) {
      const float w = qp[(uint64_t) i * kQ + qi];
#pragma unroll
      for (uint32_t t = 0; t < kTile; t++)
        if (t < nt) acc[t] = fmaf(raw(0, t)[i] * u[t][0], w, acc[t]);
    }
#pragma unroll
    for (uint32_t t = 0; t < kTile; t++) lds[t * kT + threadIdx.x] = acc[t];
    __syncthreads();
    for (uint32_t o = threadIdx.x; o < nt * kQ; o += kT) {
      const uint32_t t = o / kQ, q = o % kQ;
      float s = 0.0f;
      for (uint32_t r = 0; r < kQParts; r++) s += lds[t * kT + r * kQ + q];
      qs[t][q] = s + a.h.q_hor[c * kQ + q];
    }
    __syncthreads();
  }
  for (uint32_t t = 0; t < nt; t++) {
    float acc[kK];
#pragma unroll
    for (uint32_t j = 0; j < kK; j++) acc[j] = 0.0f;
    for (uint32_t i = p; i < d; i += kQParts) {
      const float w = kp[(uint64_t) i * kQ + qi];
#pragma unroll
      for (uint32_t j = 0; j < kK; j++)
        if (j < K) acc[j] = fmaf(raw(j, t)[i] * m[t][j] * u[t][j], w, acc[j]);
    }
#pragma unroll
    for (uint32_t j = 0; j < kK; j++) lds[j * kT + threadIdx.x] = acc[j];
    __syncthreads();
    for (uint32_t o = threadIdx.x; o < K * kQ; o += kT) {
      const uint32_t j = o / kQ, q = o % kQ;
      float s = 0.0f;
      for (uint32_t r = 0; r < kQParts; r++) s += lds[j * kT + r * kQ + q];
      kv[t][j][q] = s;
    }
    __syncthreads();
  }
  // alpha = softmax_j(q . k_j / 8 + bias_j): a thread a row
  if (threadIdx.x < nt) {
    const uint32_t t = threadIdx.x;
    float l[kK], mx = -INFINITY;
    for (uint32_t j = 0; j < K; j++) {
      float dot = 0.0f;
      for (uint32_t q = 0; q < kQ; q++) dot = fmaf(qs[t][q], kv[t][j][q], dot);
#ifdef RECUR_BREAK_FOR_TEST
      l[j] = dot * RECUR_INV_SQRT_QUERY + a.h.bias[c]; /* deliberately wrong: slot 0's bias for every candidate */
#else
      l[j] = dot * RECUR_INV_SQRT_QUERY + a.h.bias[j * a.h.hc + c];
#endif
      mx = fmaxf(mx, l[j]);
    }
    float z = 0.0f;
    for (uint32_t j = 0; j < K; j++) l[j] = recur_softmax_exp(l[j] - mx), z += l[j];
    for (uint32_t j = 0; j < K; j++) alpha[t][j] = l[j] / z;
  }
  __syncthreads();
  // s = an fmaf run over j of alpha_j C_j; ns = (s / rms(s)) norm1, na = (base / rms(base)) norm2 (entries)
  for (uint32_t t = 0; t < nt; t++) {
    float* so = a.s + (uint64_t) (t0 + t) * D + (uint64_t) c * d;
    float ss = 0.0f;
    for (uint32_t i = threadIdx.x; i < d; i += kT) {
      float v = 0.0f;
      for (uint32_t j = 0; j < K; j++) v = fmaf(alpha[t][j], raw(j, t)[i] * m[t][j], v);
      so[i] = v;
      ss = fmaf(v, v, ss);
    }
    const float inv = 1.0f / recur_rms(block_sum<kT>(ss, lds), d);
    float* xo = a.xin + (uint64_t) (t0 + t) * a.in + (uint64_t) c * d;
    const float* w1 = a.h.norm1 + (uint64_t) c * d;
    for (uint32_t i = threadIdx.x; i < d; i += kT) xo[i] = so[i] * inv * w1[i];
    if (a.h.norm2) {
      const float* w2 = a.h.norm2 + (uint64_t) c * d;
      for (uint32_t i = threadIdx.x; i < d; i += kT) xo[D + i] = raw(0, t)[i] * u[t][0] * w2[i];
    }
  }
}

// out = (base + g1 (s - base)) + g2 (delta (rms(base) / rms(delta))); a prompt row's out its base. grid (hc, n)
__global__ __launch_bounds__(kT) void combine_kernel(RecurHistDev h, const float* base, const float* s,
                                                     const float* delta, const int32_t* prompt, float* out) {
  __shared__ float lds[kT];
  const uint32_t c = blockIdx.x, t = blockIdx.y;
  const uint64_t at = (uint64_t) t * h.hc * h.d + (uint64_t) c * h.d;
  const float *b = base + at, *sv = s + at, *dl = delta + at;
  if (prompt && prompt[t]) {
    if (out != base)
      for (uint32_t i = threadIdx.x; i < h.d; i += kT) out[at + i] = b[i];
    return;
  }
  float sb = 0.0f, sd = 0.0f;
  for (uint32_t i = threadIdx.x; i < h.d; i += kT) sb = fmaf(b[i], b[i], sb), sd = fmaf(dl[i], dl[i], sd);
  sb = block_sum<kT>(sb, lds), sd = block_sum<kT>(sd, lds);
  const float kd = recur_rms(sb, h.d) / recur_rms(sd, h.d);
  const float *g1 = h.g1 + (uint64_t) c * h.d, *g2 = h.g2 + (uint64_t) c * h.d;
  for (uint32_t i = threadIdx.x; i < h.d; i += kT) {
    const float bv = b[i];
    out[at + i] = bv + g1[i] * (sv[i] - bv) + g2[i] * (dl[i] * kd);
  }
}

}  // namespace

extern "C" bool recur_hist(const RecurHistDev* h, const float* base, const float* const* prev, uint32_t K, uint32_t n,
                           const int32_t* prompt, float* scratch, float* out, void* stream) {
  if (!h || !h->q_proj || !h->k_proj || !h->q_hor || !h->bias || !h->norm1 || !h->a || !h->b || !h->g1 || !h->g2 ||
      !h->hc || !h->d || !recur::rank_ok(h->rank) || !base || !K || K > kK || (K > 1 && !prev) || !n ||
      n > launches::kMaxGridY || !scratch || !out)
    return false;
  HistArgs a = {};
  a.h = *h, a.base = base, a.K = K, a.n = n;
  for (uint32_t j = 0; j + 1 < K; j++) {
    if (!prev[j]) return false;
    a.prev[j] = prev[j];
  }
  const uint32_t D = h->hc * h->d;
  a.in = h->norm2 ? 2 * D : D;
  const recur::Scratch sc = recur::carve(scratch, n, h->hc, h->d, a.in, h->rank);
  a.s = sc.s, a.xin = sc.xin;
  attn_kernel<<<dim3(h->hc, (n + kTile - 1) / kTile), kT, 0, st(stream)>>>(a);
  recur::lowrank(sc.xin, a.in, h->a, h->b, h->rank, D, n, sc, st(stream));
  combine_kernel<<<dim3(h->hc, n), kT, 0, st(stream)>>>(*h, base, sc.s, sc.delta, prompt, out);
  return ok();
}
