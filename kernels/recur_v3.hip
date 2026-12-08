// alesha-v3's gated bridges (include/osmos/gpu/recur_bridge_ops.h) and the fixed-order low-rank product both bridge
// kinds share (recur_lowrank.h): loopedqwen-next's FourStreamWorkspaceEntry and GroupedCrossPassMixer
// (src/looped_qwen_next/loop_math.py, MIT; Titus's forms and alesha-pro's v3 defaults), in F32, each row's sums in
// the order the header states
#include "block.h"
#include "launch.h"
#include "recur_lowrank.h"
#include "recur_math.h"

namespace {

using launches::ok;
using launches::st;
constexpr uint32_t kT = RECUR_THREADS, kTile = RECUR_TILE;
static_assert(kT == launches::kThreads, "the bridges' block is the house's");

// xin[t][off + c d + i] = (x[t][c d + i] / rms) w[c d + i], rms the row-stream's: grid (hc, n)
__global__ __launch_bounds__(kT) void norm_kernel(const float* x, const float* w, uint32_t hc, uint32_t d,
                                                  float* xin, uint32_t in, uint32_t off) {
  __shared__ float lds[kT];
  const uint32_t c = blockIdx.x, t = blockIdx.y;
  const float* xs = x + ((uint64_t) t * hc + c) * d;
  float acc = 0.0f;
  for (uint32_t i = threadIdx.x; i < d; i += kT) acc = fmaf(xs[i], xs[i], acc);
  const float inv = 1.0f / recur_rms(block_sum<kT>(acc, lds), d);
  float* o = xin + (uint64_t) t * in + off + (uint64_t) c * d;
  const float* ws = w + (uint64_t) c * d;
  for (uint32_t i = threadIdx.x; i < d; i += kT) {
#ifdef RECUR_BREAK_FOR_TEST
    o[i] = xs[i] * inv, (void) ws; /* deliberately wrong (the parity tests must see it): the norm's weight left out */
#else
    o[i] = xs[i] * inv * ws[i];
#endif
  }
}

// parts[c][t][r]: chunk c's sum for row t, rank value r - part p's fmaf run over i = c CHUNK + p, + parts, ..., then
// the parts in order. grid (chunks, tiles); a's rows read once a tile
__global__ __launch_bounds__(kT) void part_kernel(const float* xin, uint32_t in, const float* a, uint32_t rank,
                                                  uint32_t n, float* parts) {
  __shared__ float lds[kTile * kT];
  const uint32_t ch = blockIdx.x, t0 = blockIdx.y * kTile, nt = min(kTile, n - t0);
  const uint32_t np = kT / rank, j = threadIdx.x % rank, p = threadIdx.x / rank;
  const uint32_t i1 = min(in, (ch + 1) * RECUR_CHUNK);
  float acc[kTile];
#pragma unroll
  for (uint32_t t = 0; t < kTile; t++) acc[t] = 0.0f;
  for (uint32_t i = ch * RECUR_CHUNK + p; i < i1; i += np) {
    const float w = a[(uint64_t) i * rank + j];
#pragma unroll
    for (uint32_t t = 0; t < kTile; t++)
      if (t < nt) acc[t] = fmaf(xin[(uint64_t) (t0 + t) * in + i], w, acc[t]);
  }
#pragma unroll
  for (uint32_t t = 0; t < kTile; t++) lds[t * kT + threadIdx.x] = acc[t];
  __syncthreads();
  for (uint32_t o = threadIdx.x; o < nt * rank; o += kT) {
    const uint32_t t = o / rank, r = o % rank;
    float s = 0.0f;
    for (uint32_t q = 0; q < np; q++) s += lds[t * kT + q * rank + r];
    parts[((uint64_t) ch * n + t0 + t) * rank + r] = s;
  }
}

// mid[t][r] = the chunks' parts in chunk order
__global__ void mid_kernel(const float* parts, uint32_t chunks, uint32_t rank, uint32_t n, float* mid) {
  const uint64_t o = (uint64_t) blockIdx.x * kT + threadIdx.x;
  if (o >= (uint64_t) n * rank) return;
  float s = 0.0f;
  for (uint32_t c = 0; c < chunks; c++) s += parts[(uint64_t) c * n * rank + o];
  mid[o] = s;
}

// delta[t][o] = an fmaf run over r of mid[t][r] b[r][o]. grid (out / kT, tiles); b's columns read once a tile
__global__ __launch_bounds__(kT) void b_kernel(const float* mid, const float* b, uint32_t rank, uint32_t out,
                                               uint32_t n, float* delta) {
  __shared__ float m[kTile * RECUR_THREADS];
  const uint32_t o = blockIdx.x * kT + threadIdx.x, t0 = blockIdx.y * kTile, nt = min(kTile, n - t0);
  for (uint32_t k = threadIdx.x; k < nt * rank; k += kT) m[k] = mid[(uint64_t) t0 * rank + k];
  __syncthreads();
  if (o >= out) return;
  float acc[kTile];
#pragma unroll
  for (uint32_t t = 0; t < kTile; t++) acc[t] = 0.0f;
  for (uint32_t r = 0; r < rank; r++) {
    const float w = b[(uint64_t) r * out + o];
#pragma unroll
    for (uint32_t t = 0; t < kTile; t++)
      if (t < nt) acc[t] = fmaf(m[t * rank + r], w, acc[t]);
  }
  for (uint32_t t = 0; t < nt; t++) delta[(uint64_t) (t0 + t) * out + o] = acc[t];
}

// a row-stream's sum of squares (thread runs, then the tree)
__device__ inline float sumsq(const float* v, uint32_t d, float* lds) {
  float acc = 0.0f;
  for (uint32_t i = threadIdx.x; i < d; i += kT) acc = fmaf(v[i], v[i], acc);
  return block_sum<kT>(acc, lds);
}

// out = (a + g1 (s_hat - a)) + g2 delta': grid (hc, n). ns: xin's first half
__global__ __launch_bounds__(kT) void entry_kernel(RecurGatedDev e, const float* anchor, const float* xin,
                                                   const float* delta, float* out) {
  __shared__ float lds[kT];
  const uint32_t c = blockIdx.x, t = blockIdx.y, D = e.hc * e.d;
  const uint64_t at = (uint64_t) t * D + (uint64_t) c * e.d;
  const float *a = anchor + at, *ns = xin + (uint64_t) t * 2 * D + (uint64_t) c * e.d, *dl = delta + at;
  const float ra = recur_rms(sumsq(a, e.d, lds), e.d);
  const float ks = e.s_hat_rms ? ra / recur_rms(sumsq(ns, e.d, lds), e.d) : ra;
  const float kd = e.delta_rms ? ra / recur_rms(sumsq(dl, e.d, lds), e.d) : 1.0f;
  const float *g1 = e.g1 + (uint64_t) c * e.d, *g2 = e.g2 + (uint64_t) c * e.d;
  for (uint32_t i = threadIdx.x; i < e.d; i += kT) {
    const float av = a[i], dv = e.delta_rms ? dl[i] * kd : dl[i];
    out[at + i] = av + g1[i] * (ns[i] * ks - av) + g2[i] * dv;
  }
}

// out = (x + g1 x) + g2 delta': grid (hc, n)
__global__ __launch_bounds__(kT) void mixer_kernel(RecurGatedDev m, const float* x, const float* delta, float* out) {
  __shared__ float lds[kT];
  const uint32_t c = blockIdx.x, t = blockIdx.y;
  const uint64_t at = (uint64_t) t * m.hc * m.d + (uint64_t) c * m.d;
  const float *xs = x + at, *dl = delta + at;
  const float kd = m.delta_rms ? recur_rms(sumsq(xs, m.d, lds), m.d) / recur_rms(sumsq(dl, m.d, lds), m.d) : 1.0f;
  const float *g1 = m.g1 + (uint64_t) c * m.d, *g2 = m.g2 + (uint64_t) c * m.d;
  for (uint32_t i = threadIdx.x; i < m.d; i += kT) {
    const float xv = xs[i], dv = m.delta_rms ? dl[i] * kd : dl[i];
    out[at + i] = xv + g1[i] * xv + g2[i] * dv;
  }
}

// the low-rank product's fast path (in a whole number of chunks, rank 64, 128 or 256, a and b 16-byte aligned): the
// same sums in the same order as part_kernel, mid_kernel and b_kernel - each part's fmaf run over its inputs in i
// order, the parts in part order, the chunks in chunk order, each delta value an fmaf run over r - with the weights
// staged through LDS by whole float4 rows and token tiles sharing them, so a decode step spreads over the GPU and a
// prefill one reads each weight once a tile, not once a row. the order is a sum's, not a thread's: every value
// below is bit for bit part_kernel's, mid_kernel's and b_kernel's (src/recur/ref_v3.c's recur_ref_lowrank)

// parts[ch][t][r] for a column group of JG rank values and a tile of TM rows: thread (jl, tg) holds rows tg, tg + NG,
// ... and each its NP parts' runs side by side (row i of the chunk feeds part i % NP: the chunk starts at a multiple
// of RECUR_CHUNK, a multiple of NP). a stage is S rows of the chunk: the weights' S x JG and the rows' TM x S values,
// the next stage's loads in flight while this one's fmafs run. grid (rank / JG, chunks, tiles)
template <uint32_t NP, uint32_t JG, uint32_t TM>
__global__ __launch_bounds__(kT) void part_fast_kernel(const float* xin, uint32_t in, const float* a, uint32_t n,
                                                       float* parts) {
  constexpr uint32_t rank = kT / NP, NG = kT / JG, TPT = TM / NG, S = 4096 / JG;
  constexpr uint32_t W4 = S * JG / 4 / kT, XE = TM * S / kT;
  static_assert(TPT * NG == TM && W4 * 4 * kT == S * JG && XE * kT == TM * S && S % NP == 0 && RECUR_CHUNK % S == 0,
                "a stage's loads a whole number a thread");
  __shared__ float wl[S][JG];
  __shared__ float xl[TM][S];
  const uint32_t g = blockIdx.x, ch = blockIdx.y, t0 = blockIdx.z * TM, nt = min(TM, n - t0);
  const uint32_t jl = threadIdx.x % JG, tg = threadIdx.x / JG;
  const uint64_t i0 = (uint64_t) ch * RECUR_CHUNK;
  float acc[TPT][NP];
#pragma unroll
  for (uint32_t k = 0; k < TPT; k++)
#pragma unroll
    for (uint32_t p = 0; p < NP; p++) acc[k][p] = 0.0f;
  float4 wr[W4];
  float xr[XE];
  auto load = [&](uint32_t s0) {
#pragma unroll
    for (uint32_t k = 0; k < W4; k++) {
      const uint32_t f = threadIdx.x + k * kT, row = f / (JG / 4), c4 = f % (JG / 4);
      wr[k] = *reinterpret_cast<const float4*>(a + (i0 + s0 + row) * rank + g * JG + c4 * 4);
    }
#pragma unroll
    for (uint32_t k = 0; k < XE; k++) {
      const uint32_t e = threadIdx.x + k * kT, row = e / S, s = e % S;
      xr[k] = row < nt ? xin[(uint64_t) (t0 + row) * in + i0 + s0 + s] : 0.0f;
    }
  };
  load(0);
  for (uint32_t s0 = 0; s0 < RECUR_CHUNK; s0 += S) {
    __syncthreads();
#pragma unroll
    for (uint32_t k = 0; k < W4; k++) {
      const uint32_t f = threadIdx.x + k * kT, row = f / (JG / 4), c4 = f % (JG / 4);
      wl[row][c4 * 4] = wr[k].x, wl[row][c4 * 4 + 1] = wr[k].y, wl[row][c4 * 4 + 2] = wr[k].z,
      wl[row][c4 * 4 + 3] = wr[k].w;
    }
#pragma unroll
    for (uint32_t k = 0; k < XE; k++) {
      const uint32_t e = threadIdx.x + k * kT;
      xl[e / S][e % S] = xr[k];
    }
    __syncthreads();
    if (s0 + S < RECUR_CHUNK) load(s0 + S);
#pragma unroll 2
    for (uint32_t s = 0; s < S; s += NP)
#pragma unroll
      for (uint32_t p = 0; p < NP; p++) {
        const float w = wl[s + p][jl];
#pragma unroll
        for (uint32_t k = 0; k < TPT; k++) acc[k][p] = fmaf(xl[tg + k * NG][s + p], w, acc[k][p]);
      }
  }
#pragma unroll
  for (uint32_t k = 0; k < TPT; k++) {
    const uint32_t t = tg + k * NG;
    if (t >= nt) continue;
    float s = 0.0f;
#pragma unroll
    for (uint32_t p = 0; p < NP; p++) s += acc[k][p];
    parts[((uint64_t) ch * n + t0 + t) * rank + g * JG + jl] = s;
  }
}

// delta[t][o] for OB outputs and a tile of TM rows: mid (the chunks' parts in chunk order, mid_kernel's sums) into
// LDS first, then each output's fmaf run over r with the weights' loads 8 ahead. grid (outputs / OB, tiles)
template <uint32_t OB, uint32_t TM>
__global__ __launch_bounds__(OB) void b_fast_kernel(const float* parts, uint32_t chunks, const float* b, uint32_t rank,
                                                    uint32_t out, uint32_t n, float* delta) {
  __shared__ float m[TM][RECUR_THREADS];
  const uint32_t t0 = blockIdx.y * TM, nt = min(TM, n - t0);
  for (uint32_t k = threadIdx.x; k < TM * rank; k += OB) {
    const uint32_t t = k / rank, r = k % rank;
    float s = 0.0f;
    if (t < nt)
      for (uint32_t c = 0; c < chunks; c++) s += parts[((uint64_t) c * n + t0 + t) * rank + r];
    m[t][r] = s;
  }
  __syncthreads();
  const uint32_t o = blockIdx.x * OB + threadIdx.x;
  if (o >= out) return;
  float acc[TM];
#pragma unroll
  for (uint32_t t = 0; t < TM; t++) acc[t] = 0.0f;
  for (uint32_t r = 0; r < rank; r += 8) {
    float w[8];
#pragma unroll
    for (uint32_t u = 0; u < 8; u++) w[u] = b[(uint64_t) (r + u) * out + o];
#pragma unroll
    for (uint32_t u = 0; u < 8; u++)
#pragma unroll
      for (uint32_t t = 0; t < TM; t++) acc[t] = fmaf(m[t][r + u], w[u], acc[t]);
  }
#pragma unroll
  for (uint32_t t = 0; t < TM; t++)
    if (t < nt) delta[(uint64_t) (t0 + t) * out + o] = acc[t];
}

template <uint32_t NP>
void part_fast(const float* xin, uint32_t in, const float* a, uint32_t n, float* parts, hipStream_t stream) {
  constexpr uint32_t rank = kT / NP;
  const uint32_t chunks = recur::chunks(in);
  if (n <= 8)
    part_fast_kernel<NP, 32, 8><<<dim3(rank / 32, chunks, 1), kT, 0, stream>>>(xin, in, a, n, parts);
  else
    part_fast_kernel<NP, 64, 32><<<dim3(rank / 64, chunks, (n + 31) / 32), kT, 0, stream>>>(xin, in, a, n, parts);
}

bool lowrank_fast(const float* xin, uint32_t in, const float* a, const float* b, uint32_t rank, uint32_t out,
                  uint32_t n, const recur::Scratch& s, hipStream_t stream) {
  if (in % RECUR_CHUNK || (rank != 64 && rank != 128 && rank != 256) || ((uintptr_t) a & 15) || !out ||
      (n + 31) / 32 > launches::kMaxGridY)
    return false;
  switch (rank) {
    case 64: part_fast<4>(xin, in, a, n, s.parts, stream); break;
    case 128: part_fast<2>(xin, in, a, n, s.parts, stream); break;
    default: part_fast<1>(xin, in, a, n, s.parts, stream); break;
  }
  const uint32_t chunks = recur::chunks(in);
  if (n <= 8)
    b_fast_kernel<128, 8><<<dim3((out + 127) / 128, 1), 128, 0, stream>>>(s.parts, chunks, b, rank, out, n, s.delta);
  else
    b_fast_kernel<256, 32><<<dim3((out + 255) / 256, (n + 31) / 32), 256, 0, stream>>>(s.parts, chunks, b, rank, out,
                                                                                         n, s.delta);
  return true;
}

bool shape_ok(const RecurGatedDev* g, uint32_t n) {
  return g && g->norm1 && g->a && g->b && g->g1 && g->g2 && g->hc && g->d && recur::rank_ok(g->rank) && n &&
         n <= launches::kMaxGridY;
}

}  // namespace

namespace recur {

Scratch carve(float* scratch, uint32_t n, uint32_t hc, uint32_t d, uint32_t in, uint32_t rank) {
  Scratch s;
  const uint64_t D = (uint64_t) hc * d;
  s.xin = scratch;
  s.parts = s.xin + (uint64_t) n * in;
  s.mid = s.parts + (uint64_t) chunks(in) * n * rank;
  s.delta = s.mid + (uint64_t) n * rank;
  s.s = s.delta + (uint64_t) n * D;
  return s;
}

void lowrank(const float* xin, uint32_t in, const float* a, const float* b, uint32_t rank, uint32_t out, uint32_t n,
             const Scratch& s, hipStream_t stream) {
  if (lowrank_fast(xin, in, a, b, rank, out, n, s, stream)) return;
  const uint32_t tiles = (n + kTile - 1) / kTile;
  part_kernel<<<dim3(chunks(in), tiles), kT, 0, stream>>>(xin, in, a, rank, n, s.parts);
  mid_kernel<<<(unsigned) (((uint64_t) n * rank + kT - 1) / kT), kT, 0, stream>>>(s.parts, chunks(in), rank, n, s.mid);
  b_kernel<<<dim3((out + kT - 1) / kT, tiles), kT, 0, stream>>>(s.mid, b, rank, out, n, s.delta);
}

}  // namespace recur

extern "C" uint64_t recur_bridge_scratch(uint32_t n, uint32_t hc, uint32_t d, uint32_t in, uint32_t rank) {
  const uint64_t D = (uint64_t) hc * d;
  return (uint64_t) n * in + (uint64_t) recur::chunks(in) * n * rank + (uint64_t) n * rank + 2 * (uint64_t) n * D;
}

extern "C" bool recur_v3_entry(const RecurGatedDev* e, const float* anchor, const float* s, uint32_t n, float* scratch,
                               float* out, void* stream) {
  if (!shape_ok(e, n) || !e->norm2 || !anchor || !s || !scratch || !out) return false;
  const uint32_t D = e->hc * e->d, in = 2 * D;
  const recur::Scratch sc = recur::carve(scratch, n, e->hc, e->d, in, e->rank);
  norm_kernel<<<dim3(e->hc, n), kT, 0, st(stream)>>>(s, e->norm1, e->hc, e->d, sc.xin, in, 0);
  norm_kernel<<<dim3(e->hc, n), kT, 0, st(stream)>>>(anchor, e->norm2, e->hc, e->d, sc.xin, in, D);
  recur::lowrank(sc.xin, in, e->a, e->b, e->rank, D, n, sc, st(stream));
  entry_kernel<<<dim3(e->hc, n), kT, 0, st(stream)>>>(*e, anchor, sc.xin, sc.delta, out);
  return ok();
}

extern "C" bool recur_v3_mixer(const RecurGatedDev* m, const float* x, const float* m_prev, uint32_t n, float* scratch,
                               float* out, void* stream) {
  if (!shape_ok(m, n) || !x || !m_prev || !scratch || !out) return false;
  const uint32_t D = m->hc * m->d;
  const recur::Scratch sc = recur::carve(scratch, n, m->hc, m->d, D, m->rank);
  norm_kernel<<<dim3(m->hc, n), kT, 0, st(stream)>>>(m_prev, m->norm1, m->hc, m->d, sc.xin, D, 0);
  recur::lowrank(sc.xin, D, m->a, m->b, m->rank, D, n, sc, st(stream));
  mixer_kernel<<<dim3(m->hc, n), kT, 0, st(stream)>>>(*m, x, sc.delta, out);
  return ok();
}
