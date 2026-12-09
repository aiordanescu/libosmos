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

// the fast path (d a multiple of 256, the query and keys fitting delta's rows, the scales parts'): the same values as
// attn_kernel's, each sum in the same order, in three launches spread over the GPU instead of one block a row-stream:
// stats_kernel (m_j, u_j: the candidates' sums of squares, the same runs and tree), qk_kernel (q and each k_j: the
// query sums' four parts side by side in one thread, the projections staged through LDS a whole row at a time and
// shared by a tile of rows), mix_kernel (logits, softmax, s and the bridge's normalized inputs). scratch: the scales in
// the low-rank parts' space, q and the k_j in delta's (each free until the low-rank product)
constexpr uint32_t kScal = 2 * kK; // a row-stream's scales: (m_j, u_j) for each candidate

// stats[(t hc + c) kScal + 2 j]: m_j, then u_j. grid (hc, n)
__global__ __launch_bounds__(kT) void stats_kernel(HistArgs a, float* stats) {
  __shared__ float lds[kK * kT];
  __shared__ float m[kK];
  const uint32_t c = blockIdx.x, t = blockIdx.y, K = a.K, d = a.h.d;
  const uint64_t at = (uint64_t) t * a.h.hc * d + (uint64_t) c * d;
  const float* raw[kK];
#pragma unroll
  for (uint32_t j = 0; j < kK; j++) raw[j] = (j < K ? (j ? a.prev[j - 1] : a.base) : a.base) + at;
  float ss[kK];
#pragma unroll
  for (uint32_t j = 0; j < kK; j++) ss[j] = 0.0f;
#pragma unroll 4
  for (uint32_t i = threadIdx.x; i < d; i += kT)
#pragma unroll
    for (uint32_t j = 0; j < kK; j++)
      if (j < K) ss[j] = fmaf(raw[j][i], raw[j][i], ss[j]);
  tree_sums<kK>(ss, lds);
  if (threadIdx.x < K) {
    const uint32_t j = threadIdx.x;
    m[j] = j ? recur_rms(ss[0], d) / recur_rms(ss[j], d) : 1.0f;
  }
  __syncthreads();
#pragma unroll
  for (uint32_t j = 0; j < kK; j++) ss[j] = 0.0f;
#pragma unroll 4
  for (uint32_t i = threadIdx.x; i < d; i += kT)
#pragma unroll
    for (uint32_t j = 0; j < kK; j++)
      if (j < K) {
        const float v = raw[j][i] * m[j];
        ss[j] = fmaf(v, v, ss[j]);
      }
  tree_sums<kK>(ss, lds);
  if (threadIdx.x < K) {
    float* o = stats + ((uint64_t) t * a.h.hc + c) * kScal + 2 * threadIdx.x;
    o[0] = m[threadIdx.x], o[1] = 1.0f / recur_rms(ss[threadIdx.x], d);
  }
}

// qk[((t hc + c) (K + 1) + r) Q + q]: r 0 the query (unit(base) q_proj + q_hor), r = j + 1 k_j (unit(C_j) k_proj). a
// block: QG query values, one r, a tile of TM rows - thread (ql, tg) holds rows tg, tg + NG, ... and each its four
// parts' runs side by side (row i of d feeds part i % 4, attn_kernel's part p's run over i = p, p + 4, ... in i
// order). a stage S rows of the projection (S x QG) and the tile's TM x S inputs, the next stage's loads in flight.
// grid (Q / QG, hc, (K + 1) tiles)
template <uint32_t QG, uint32_t TM>
__global__ __launch_bounds__(kT) void qk_kernel(HistArgs a, const float* stats, float* qk, uint32_t tiles) {
  constexpr uint32_t NG = kT / QG, TPT = TM / NG, S = 4096 / QG, W4 = S * QG / 4 / kT, XE = TM * S / kT;
  static_assert(kQParts == 4 && TPT * NG == TM && W4 * 4 * kT == S * QG && XE * kT == TM * S && S % 4 == 0,
                "a stage's loads a whole number a thread");
  __shared__ float wl[S][QG];
  __shared__ float vl[TM][S + 1];
  __shared__ float sc[TM][2];
  const uint32_t g = blockIdx.x, c = blockIdx.y, r = blockIdx.z / tiles, t0 = (blockIdx.z % tiles) * TM;
  const uint32_t nt = min(TM, a.n - t0), d = a.h.d, K = a.K;
  const uint32_t ql = threadIdx.x % QG, tg = threadIdx.x / QG;
  const uint64_t D = (uint64_t) a.h.hc * d;
  const float* w = (r ? a.h.k_proj : a.h.q_proj) + (uint64_t) c * d * kQ + g * QG;
  const float* src = (r > 1 ? a.prev[r - 2] : a.base) + (uint64_t) c * d;
  if (threadIdx.x < nt) {
    const float* st = stats + ((uint64_t) (t0 + threadIdx.x) * a.h.hc + c) * kScal;
    sc[threadIdx.x][0] = r ? st[2 * (r - 1)] : st[1];  // m_j (k_j), u_0 (q)
    sc[threadIdx.x][1] = r ? st[2 * (r - 1) + 1] : 0.0f;
  }
  __syncthreads();
  float acc[TPT][kQParts];
#pragma unroll
  for (uint32_t k = 0; k < TPT; k++)
#pragma unroll
    for (uint32_t p = 0; p < kQParts; p++) acc[k][p] = 0.0f;
  float4 wr[W4];
  float vr[XE];
  auto load = [&](uint32_t s0) {
#pragma unroll
    for (uint32_t k = 0; k < W4; k++) {
      const uint32_t f = threadIdx.x + k * kT, row = f / (QG / 4), c4 = f % (QG / 4);
      wr[k] = *reinterpret_cast<const float4*>(w + (uint64_t) (s0 + row) * kQ + c4 * 4);
    }
#pragma unroll
    for (uint32_t k = 0; k < XE; k++) {
      const uint32_t e = threadIdx.x + k * kT, row = e / S, s = e % S;
      float v = 0.0f;
      if (row < nt) {
        const float x = src[(uint64_t) (t0 + row) * D + s0 + s];
        v = r ? x * sc[row][0] * sc[row][1] : x * sc[row][0];  // attn_kernel's raw m u, raw u
      }
      vr[k] = v;
    }
  };
  load(0);
  for (uint32_t s0 = 0; s0 < d; s0 += S) {
    __syncthreads();
#pragma unroll
    for (uint32_t k = 0; k < W4; k++) {
      const uint32_t f = threadIdx.x + k * kT, row = f / (QG / 4), c4 = f % (QG / 4);
      wl[row][c4 * 4] = wr[k].x, wl[row][c4 * 4 + 1] = wr[k].y, wl[row][c4 * 4 + 2] = wr[k].z,
      wl[row][c4 * 4 + 3] = wr[k].w;
    }
#pragma unroll
    for (uint32_t k = 0; k < XE; k++) {
      const uint32_t e = threadIdx.x + k * kT;
      vl[e / S][e % S] = vr[k];
    }
    __syncthreads();
    if (s0 + S < d) load(s0 + S);
#pragma unroll 2
    for (uint32_t s = 0; s < S; s += kQParts)
#pragma unroll
      for (uint32_t p = 0; p < kQParts; p++) {
        const float wv = wl[s + p][ql];
#pragma unroll
        for (uint32_t k = 0; k < TPT; k++) acc[k][p] = fmaf(vl[tg + k * NG][s + p], wv, acc[k][p]);
      }
  }
#pragma unroll
  for (uint32_t k = 0; k < TPT; k++) {
    const uint32_t t = tg + k * NG;
    if (t >= nt) continue;
    float s = 0.0f;
#pragma unroll
    for (uint32_t p = 0; p < kQParts; p++) s += acc[k][p];
    if (!r) s = s + a.h.q_hor[c * kQ + g * QG + ql];
    qk[(((uint64_t) (t0 + t) * a.h.hc + c) * (K + 1) + r) * kQ + g * QG + ql] = s;
  }
}

// alpha (attn_kernel's logits and softmax), s and xin (its last loop). grid (hc, n)
__global__ __launch_bounds__(kT) void mix_kernel(HistArgs a, const float* stats, const float* qk) {
  __shared__ float lds[kT];
  __shared__ float l[kK], alpha[kK], m[kK];
  const uint32_t c = blockIdx.x, t = blockIdx.y, K = a.K, d = a.h.d;
  const uint64_t D = (uint64_t) a.h.hc * d, at = (uint64_t) t * D + (uint64_t) c * d;
  const float* st = stats + ((uint64_t) t * a.h.hc + c) * kScal;
  if (threadIdx.x < K) {
    const uint32_t j = threadIdx.x;
    const float *q = qk + ((uint64_t) t * a.h.hc + c) * (K + 1) * kQ, *kv = q + (uint64_t) (j + 1) * kQ;
    float dot = 0.0f;
    for (uint32_t x = 0; x < kQ; x++) dot = fmaf(q[x], kv[x], dot);
#ifdef RECUR_BREAK_FOR_TEST
    l[j] = dot * RECUR_INV_SQRT_QUERY + a.h.bias[c]; /* deliberately wrong: slot 0's bias for every candidate */
#else
    l[j] = dot * RECUR_INV_SQRT_QUERY + a.h.bias[j * a.h.hc + c];
#endif
    m[j] = st[2 * j];
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    float e[kK], mx = -INFINITY;
    for (uint32_t j = 0; j < K; j++) mx = fmaxf(mx, l[j]);
    float z = 0.0f;
    for (uint32_t j = 0; j < K; j++) e[j] = recur_softmax_exp(l[j] - mx), z += e[j];
    for (uint32_t j = 0; j < K; j++) alpha[j] = e[j] / z;
  }
  __syncthreads();
  const float* raw[kK];
#pragma unroll
  for (uint32_t j = 0; j < kK; j++) raw[j] = (j < K ? (j ? a.prev[j - 1] : a.base) : a.base) + at;
  float* so = a.s + at;
  float ss = 0.0f;
#pragma unroll 4
  for (uint32_t i = threadIdx.x; i < d; i += kT) {
    float v = 0.0f;
#pragma unroll
    for (uint32_t j = 0; j < kK; j++)
      if (j < K) v = fmaf(alpha[j], raw[j][i] * m[j], v);
    so[i] = v;
    ss = fmaf(v, v, ss);
  }
  const float inv = 1.0f / recur_rms(block_sum<kT>(ss, lds), d);
  float* xo = a.xin + (uint64_t) t * a.in + (uint64_t) c * d;
  const float* w1 = a.h.norm1 + (uint64_t) c * d;
  for (uint32_t i = threadIdx.x; i < d; i += kT) xo[i] = so[i] * inv * w1[i];
  if (a.h.norm2) {
    const float *w2 = a.h.norm2 + (uint64_t) c * d, u0 = st[1];
    for (uint32_t i = threadIdx.x; i < d; i += kT) xo[D + i] = raw[0][i] * u0 * w2[i];
  }
}

bool fast_ok(const RecurHistDev* h, uint32_t K, uint32_t in) {
  return h->d % kT == 0 && (K + 1) * kQ <= h->d && (uint64_t) h->hc * kScal <= (uint64_t) recur::chunks(in) * h->rank &&
         !((uintptr_t) h->q_proj & 15) && !((uintptr_t) h->k_proj & 15);
}

void attn_fast(const HistArgs& a, const recur::Scratch& sc, hipStream_t stream) {
  const uint32_t hc = a.h.hc, n = a.n, K = a.K;
  stats_kernel<<<dim3(hc, n), kT, 0, stream>>>(a, sc.parts);
  if (n <= 4)  // (a decode row's projections read whole rows: fewer, wider blocks are the faster ones here)
    qk_kernel<64, 4><<<dim3(1, hc, K + 1), kT, 0, stream>>>(a, sc.parts, sc.delta, 1);
  else if (n <= 8)
    qk_kernel<32, 8><<<dim3(kQ / 32, hc, K + 1), kT, 0, stream>>>(a, sc.parts, sc.delta, 1);
  else if (n <= 16)
    qk_kernel<16, 16><<<dim3(kQ / 16, hc, K + 1), kT, 0, stream>>>(a, sc.parts, sc.delta, 1);
  else {
    const uint32_t tiles = (n + 31) / 32;
    qk_kernel<64, 32><<<dim3(1, hc, (K + 1) * tiles), kT, 0, stream>>>(a, sc.parts, sc.delta, tiles);
  }
  mix_kernel<<<dim3(hc, n), kT, 0, stream>>>(a, sc.parts, sc.delta);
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
  if (fast_ok(h, K, a.in))
    attn_fast(a, sc, st(stream));
  else
    attn_kernel<<<dim3(h->hc, (n + kTile - 1) / kTile), kT, 0, st(stream)>>>(a);
  recur::lowrank(sc.xin, a.in, h->a, h->b, h->rank, D, n, sc, st(stream));
  combine_kernel<<<dim3(h->hc, n), kT, 0, st(stream)>>>(*h, base, sc.s, sc.delta, prompt, out);
  return ok();
}
