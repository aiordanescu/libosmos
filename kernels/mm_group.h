// MoE grouped WMMA matmul kernels (split from mm.h): multi-matrix dispatch, RM multi-row tiles, grouped GEMM,
// one-tile codebook kernels, and fused gate+up+SwiGLU grouped kernels.
#pragma once
#include "m5_act.h"
#include "mm.h"

namespace mm {

// RM row tiles a wave, a multi-tile step (the experts' prompt-sized matmul): tile's partition a wave (slabs w, w + W,
// ...), its slab decoded for 16 RM rows into the wave's LDS, each x fragment then feeding RM WMMAs - tile loads a
// fragment a WMMA. every output's sums in tile's order (its partition's slabs in turn, each its 16-value steps; the
// partitions summed in w's order): tile's bits. x double-buffered as
// tile's kPipe. LDS: the slabs' 16 RM rows a wave, or the partial sums RM times tile's
template <class S, int RM>
struct RmLds {
  static constexpr int kSlab = S::kWaves * RM * kTile * S::kRowLds, kPart = S::kWaves * RM * 8 * kWave * 2;
  static constexpr int kHalves = kSlab > kPart ? kSlab : kPart;
};
template <quant::Type T, class S, int CT, int RM, bool PIPE = false>
__device__ __attribute__((always_inline)) inline void tile_rm(const uint8_t* __restrict__ w, uint32_t row0,
                                                              uint32_t cols, const _Float16* __restrict__ x16,
                                                              uint32_t xts, uint32_t c0, uint32_t n,
                                                              float* __restrict__ y, uint32_t ys, _Float16* lds_all) {
  static_assert(CT > 1 && RM > 1, "tile's own for a column tile or a row tile");
  constexpr int SL = S::kSlab, G = SL / kTile, CPR = SL / quant::kChunk, CH = RM * S::kLane;
  constexpr int RN_ = run_chunks<T, CPR, CH>();
  const int lane = threadIdx.x % kWave, wave = threadIdx.x / kWave;
  _Float16* lds = lds_all + wave * RM * kTile * S::kRowLds;
  const int tiles = (int) ((n - c0 + kTile - 1) / kTile) < CT ? (int) ((n - c0 + kTile - 1) / kTile) : CT;
  const _Float16* xb[CT];
  for (int ct = 0; ct < CT; ct++) xb[ct] = x16 + x16_at(c0 + ct * kTile, 0, xts);
  f8 acc[RM][CT] = {};
  for (uint32_t k0 = wave * SL; k0 < cols; k0 += S::kWaves * SL) {
#pragma unroll
    for (int i = 0; i < CH / RN_; i++) {  /* the whole slab's chunks in flight: RM times tile's; a lane RN_ of a row's */
      const int d = lane + kWave * i, r = d / (CPR / RN_), c = (d % (CPR / RN_)) * RN_;
      int kk;
      h8 hv[RN_];
      quant::decode_hn<T, RN_>(quant::at<T>(w, row0 + r, cols, k0 / quant::kChunk + c, &kk), kk, hv);
      for (int u = 0; u < RN_; u++) *(h8*) (lds + r * S::kRowLds + (c + u) * quant::kChunk) = hv[u];
    }
    osmos_wave_barrier();
    if constexpr (osmos_cuda) {
      // Stream g = 0..G-1 directly from LDS on CUDA: eliminates 336 B a[RM][G]+bx[G] local-stack spills (0-ULP).
#pragma unroll
      for (int g = 0; g < G; g++) {
        osmos_fa a[RM];
#pragma unroll
        for (int rm = 0; rm < RM; rm++) a[rm] = osmos_load_a_lds(lds + rm * kTile * S::kRowLds + g * kTile, S::kRowLds);
        const uint64_t goff = (uint64_t) (k0 / kTile + g) * kFrag;
#pragma unroll
        for (int ct = 0; ct < CT; ct++)
          if (ct < tiles) {
            const osmos_fb bg = osmos_load_b(xb[ct] + goff);
#pragma unroll
            for (int rm = 0; rm < RM; rm++) acc[rm][ct] = osmos_mma(a[rm], bg, acc[rm][ct]);
          }
      }
      osmos_wave_barrier();
    } else {
      osmos_fa a[RM][G];
      for (int rm = 0; rm < RM; rm++)
        for (int g = 0; g < G; g++) a[rm][g] = osmos_load_a_lds(lds + rm * kTile * S::kRowLds + g * kTile, S::kRowLds);
      osmos_wave_barrier();
      if (PIPE && kPipe<G, CT> && tiles == CT) {  // every tile real: the next tile's x loaded under this one's WMMAs
        osmos_fb bc[G], bn[G];
        for (int g = 0; g < G; g++) bc[g] = osmos_load_b(xb[0] + (uint64_t) (k0 / kTile + g) * kFrag);
#pragma unroll
        for (int ct = 0; ct < CT; ct++) {
          if (ct + 1 < CT)
            for (int g = 0; g < G; g++) bn[g] = osmos_load_b(xb[ct + 1] + (uint64_t) (k0 / kTile + g) * kFrag);
          for (int rm = 0; rm < RM; rm++)
            for (int g = 0; g < G; g++) acc[rm][ct] = osmos_mma(a[rm][g], bc[g], acc[rm][ct]);
          if (ct + 1 < CT)
            for (int g = 0; g < G; g++) bc[g] = bn[g];
        }
      } else
#pragma unroll
        for (int ct = 0; ct < CT; ct++)
          if (ct < tiles) {
            osmos_fb bx[G];
            for (int g = 0; g < G; g++) bx[g] = osmos_load_b(xb[ct] + (uint64_t) (k0 / kTile + g) * kFrag);
            for (int rm = 0; rm < RM; rm++)
              for (int g = 0; g < G; g++) acc[rm][ct] = osmos_mma(a[rm][g], bx[g], acc[rm][ct]);
          }
    }
  }
  float* part = (float*) lds_all;
#pragma unroll
  for (int ct = 0; ct < CT; ct++) {
    if (ct >= tiles) break;  // the block's: every wave the same tiles
    __syncthreads();         // the LDS free: the slabs done, or the tile before summed
    for (int rm = 0; rm < RM; rm++)
      for (int j = 0; j < 8; j++) part[((wave * RM + rm) * 8 + j) * kWave + lane] = acc[rm][ct][j];
    __syncthreads();
    if (wave == 0) {
      for (int rm = 0; rm < RM; rm++)
        for (int j = 0; j < 8; j++) {
          const uint32_t t = c0 + ct * kTile + osmos_acc_col(j);
          float s = part[(rm * 8 + j) * kWave + lane];
          for (int v = 1; v < S::kWaves; v++) s += part[((v * RM + rm) * 8 + j) * kWave + lane];
          if (t < n) y[(uint64_t) t * ys + row0 + rm * kTile + osmos_acc_row(j)] = s;
        }
    }
  }
}

// group_kernel with RM row tiles a wave (tile_rm): its grid's rows RM times fewer
template <quant::Type T, class S, int CT, int RM, bool PIPE = false>
__global__ __launch_bounds__(kWave* S::kWaves) void group_rm_kernel(const uint8_t* const* __restrict__ w,
                                                                     const int32_t* __restrict__ cnt, uint32_t cols,
                                                                     const _Float16* __restrict__ x16,
                                                                     const uint32_t* __restrict__ xoff, uint32_t xts,
                                                                     float* __restrict__ y,
                                                                     const uint32_t* __restrict__ yoff, uint32_t ys) {
  __shared__ __attribute__((aligned(32))) _Float16 lds[RmLds<S, RM>::kHalves];
  const uint32_t m = blockIdx.y, c0 = blockIdx.z * kTile * CT;
  const int32_t cm = cnt[m];
  if (cm <= 0 || c0 >= (uint32_t) cm) return;  // a block past its matrix's tokens: nothing
  tile_rm<T, S, CT, RM, PIPE>(w[m], blockIdx.x * kTile * RM, cols, x16 + (xoff ? xoff[m] : 0u), xts, c0, (uint32_t) cm, y + yoff[m],
                        ys, lds);
}

// the experts' prompt-sized matmul as gemm_kernel's blocks: n matrices of one shape (blockIdx.y the matrix m: its
// weights wt[m], its first cnt[m] tokens, its x the tiled x16 from x16a + xoff[m] with rows xts long, its y at
// ya + yoff[m] + t * ys) - group_kernel's addressing on gemm_kernel's body, so its tiles' sums in tile's order: the
// same bits as group_kernel at every count (a block past the matrix's tokens nothing)
// a stage: up to kStageValues of one partition's slabs in its order (partition p's slabs p, p + W, ...) - a slab of
// 32 values alone would be a barrier every 8 WMMAs; the sums' order the partition's either way
constexpr int kStageValues = 64;
template <class S>
constexpr int stage_slabs() {
  return S::kSlab >= kStageValues ? 1 : kStageValues / S::kSlab;
}

// where a grouped gemm's outputs go, a wave's 16 x 16 tile at a time from the LDS (e [token][row]: rows r .. r + 15 of
// tokens t0 .. t0 + 15, n the matrix's tokens), off its yoff; kRows: its x f16 rows (from x16a + xoff[m], xts apart), not
// tiles: F32 rows, f16 rows, or gated into a tiled x16. the f16s a
// lane 8 values in one store (2-byte stores do not combine)
constexpr int kPutStride = kTile + 1;
struct GroupPutF32 {
  static constexpr bool kF32 = true, kRows = false;
  float* __restrict__ y;
  uint32_t ys;
};
struct GroupPutF16 {
  static constexpr bool kF32 = false, kRows = true;
  _Float16* __restrict__ y;
  uint32_t ys;
  __device__ void operator()(const float (*e)[kPutStride], uint32_t t0, uint32_t n, uint32_t off, uint32_t r) const {
    const uint32_t lane = threadIdx.x % 32, t = t0 + lane % 16, c = lane / 16 * 8;
    if (t >= n) return;
    __attribute__((aligned(16))) _Float16 h[8];
#pragma unroll
    for (uint32_t i = 0; i < 8; i++) {
      float v = e[lane % 16][c + i];
      osmos_keep(v);
      h[i] = (_Float16) v;
    }
    *(uint4*) (y + (uint64_t) t * ys + off + r + c) = *(const uint4*) h;
  }
};
struct GroupPutGate {  // hy4_gate_mul_x16's: v sigmoid(gate) to the tiles, zero past the tokens
  static constexpr bool kF32 = false, kRows = true;
  const float* __restrict__ gate;
  _Float16* __restrict__ x16;
  int32_t* overflow;
  uint32_t ys;
  __device__ void operator()(const float (*e)[kPutStride], uint32_t t0, uint32_t n, uint32_t off, uint32_t r) const {
    const uint32_t lane = threadIdx.x % 32, t = t0 + lane % 16, c = lane / 16 * 8, col = off + r + c;
    __attribute__((aligned(16))) _Float16 h[8] = {};
    if (t < n) {
      const float4* gp = (const float4*) (gate + (uint64_t) t * ys + col);
      const float4 a = gp[0], b = gp[1];
      const float g[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
      bool over = false;
#pragma unroll
      for (uint32_t i = 0; i < 8; i++) {
        float v = e[lane % 16][c + i] * sigmoid(g[i]);
        osmos_keep(v);
        over |= !(fabsf(v) <= kF16Max);
        h[i] = (_Float16) v;
      }
      if (over) atomicOr(overflow, 1);
    }
    *(uint4*) (x16 + x16_at(t, col, ys)) = *(const uint4*) h;
  }
};
template <quant::Type T, class S, int RM, int RN, int WR, int WC, bool ONE_BUF, class Put, class Plane = void>
__device__ __attribute__((always_inline)) inline void group_gemm_body(
    const uint8_t* const* __restrict__ wt, const int32_t* __restrict__ cnt, uint32_t rows, uint32_t cols,
    const _Float16* __restrict__ x16a, const uint32_t* __restrict__ xoff, uint32_t xts,
    const uint32_t* __restrict__ yoff, Put to) {
  static_assert(WR * WC * kWave == 256, "8 waves");
  constexpr int SL = S::kSlab, G = SL / kTile, W = S::kWaves, BM = kTile * RM * WR, BN = kTile * RN * WC;
  constexpr int SP = stage_slabs<S>();
  constexpr bool kSwiz = !osmos_cuda && SP == 1 && SL >= 64;
  static_assert(!kSwiz || (G & (G - 1)) == 0, "swizzle requires power-of-2 G");
  constexpr int RL = kSwiz ? SL : SP * SL + kPad, CPR = SL / quant::kChunk, CH = BM * CPR / 256;  // a thread's chunks a slab
  static_assert((BM * CPR) % 256 == 0, "a slab's chunks whole");
  __shared__ __attribute__((aligned(32))) _Float16 lds2[ONE_BUF ? 1 : 2][BM * RL];
#if defined(__CUDACC__)
  // Schedule all token tiles of the same expert back-to-back so expert weights stay hot in L2 across nz > 1 (0-ULP).
  const uint32_t lin_yz = blockIdx.z * gridDim.y + blockIdx.y;
  const uint32_t m = gridDim.z > 1u ? lin_yz / gridDim.z : blockIdx.y;
  const uint32_t bz = gridDim.z > 1u ? lin_yz % gridDim.z : 0u;
#else
  const uint32_t m = blockIdx.y, bz = blockIdx.z;
#endif
  const int32_t cm = cnt[m];
  if (cm <= 0) return;
  const uint32_t n = (uint32_t) cm;
  const uint8_t* w = wt[m];
  const _Float16* x16 = x16a + (xoff ? xoff[m] : 0u);
  const uint32_t row0 = blockIdx.x * BM, c0 = bz * BN;
  if (row0 >= rows || c0 >= n) return;  // the whole block: past the matrix's rows or its tokens
  const int wave = threadIdx.x / kWave;
#if !defined(__CUDACC__)
  const int lane_r = threadIdx.x & 15;
#endif
  const int wr = wave / WC, wc = wave % WC;
  const _Float16* xb[RN];
  bool live[RN];
#pragma unroll
  for (int j = 0; j < RN; j++) {
    const uint32_t t0 = c0 + (wc * RN + j) * kTile;
    live[j] = t0 < n, xb[j] = x16 + (Put::kRows ? (uint64_t) (t0 < n ? t0 : c0) * xts : x16_at(t0 < n ? t0 : c0, 0, xts));
  }
  auto load_x = [&](int j, uint32_t k) {  // tile j's x fragment at column k (past n, a last tile's rows: columns unread)
    if constexpr (Put::kRows) return osmos_load_b_s(xb[j] + k, (int) xts);
    else return osmos_load_b(xb[j] + (uint64_t) (k / kTile) * kFrag);
  };
  f8 run[RM][RN], acc[RM][RN];
  const uint32_t slabs = cols / SL;
  const int nparts = slabs < (uint32_t) W ? (int) slabs : W;  // (slabs < W: waves nparts..W-1 add +0 in tile)
  auto in_part = [&](int p) { return (int) ((slabs - (uint32_t) p + W - 1) / W); };  // partition p's slabs
  // a stage: partition p's slabs q .. q + ns - 1 (slab p + i W)
  // Q4_K: a thread NR chunks of one row's slab (quant::decode_hn, the group's scales once) - the stage's same chunks
  constexpr int NR = !kRuns<T> ? 1 : CPR % 4 == 0 && (BM * SP * CPR / 4) % 256 == 0 && T != quant::kQ4_K ? 4
                    : CPR % 2 == 0 && (BM * SP * CPR / 2) % 256 == 0 ? 2 : 1;
  constexpr int RUNS = BM * SP * CPR / NR / 256;  // a thread's runs a stage
  constexpr bool kRawSplit = (NR > 1) && (ONE_BUF ? quant::RawRun<T, NR>::kSplitOneBuf : quant::RawRun<T, NR>::kSplit);
  using Raw = std::conditional_t<std::is_void_v<Plane>, quant::RawRun<T, NR>, Plane>;
  auto load_raw_runs = [&](int p, int q, int ns, Raw* out) osmos_cuda_inline {
#pragma unroll
    for (int c = 0; c < RUNS; c++) {
      int u = threadIdx.x + 256 * c;
      if constexpr (!std::is_void_v<Plane>) u = Plane::index(u);
      const int r = u / (SP * CPR / NR), e = u % (SP * CPR / NR), i = e / (CPR / NR);
      const int ck = (e % (CPR / NR)) * NR;
      if (i < ns) {
        const uint32_t k0 = ((uint32_t) p + (uint32_t) (q + i) * W) * SL;
        const uint32_t row = row0 + r < rows ? row0 + r : rows - 1;
        if constexpr (std::is_void_v<Plane>) {
          int kk;
          out[c].load(quant::at<T>(w, row, cols, k0 / quant::kChunk + ck, &kk), kk);
        } else {
          static_assert(kRawSplit && NR == 4 && SP == 1 && SL == 128);
          out[c].load(w, row, k0 + ck * quant::kChunk);
        }
      }
    }
  };
  auto decode_raw_runs = [&](int ns, const Raw* in, h8 (*out)[NR]) osmos_cuda_inline {
#pragma unroll
    for (int c = 0; c < RUNS; c++) {
      const int u = threadIdx.x + 256 * c, e = u % (SP * CPR / NR), i = e / (CPR / NR);
      if (i < ns) in[c].decode(out[c]);
    }
  };
  auto decode_runs = [&](int p, int q, int ns, h8 (*out)[NR]) osmos_cuda_inline {
#pragma unroll
    for (int c = 0; c < RUNS; c++) {
      const int u = threadIdx.x + 256 * c, r = u / (SP * CPR / NR), e = u % (SP * CPR / NR), i = e / (CPR / NR);
      const int ck = (e % (CPR / NR)) * NR;
      if (i < ns) {
        const uint32_t k0 = ((uint32_t) p + (uint32_t) (q + i) * W) * SL;
        const uint32_t row = row0 + r < rows ? row0 + r : rows - 1;
        int kk;
        quant::decode_hn<T, NR>(quant::at<T>(w, row, cols, k0 / quant::kChunk + ck, &kk), kk, out[c]);
      }
    }
  };
  auto put_runs = [&](_Float16* buf, int ns, h8 (*v)[NR]) osmos_cuda_inline {
#pragma unroll
    for (int c = 0; c < RUNS; c++) {
      int u = threadIdx.x + 256 * c;
      if constexpr (!std::is_void_v<Plane>) u = Plane::index(u);
      const int r = u / (SP * CPR / NR), e = u % (SP * CPR / NR), i = e / (CPR / NR);
      const int ck = (e % (CPR / NR)) * NR;
      if (i < ns)
        for (int x = 0; x < NR; x++) {
          if constexpr (kSwiz) {
            const int g_tile = ((ck + x) >> 1) ^ (r & (G - 1));
            const int sub = (ck + x) & 1;
            *(h8*) (buf + r * RL + g_tile * 16 + sub * 8) = v[c][x];
          } else {
            *(h8*) (buf + r * RL + i * SL + (ck + x) * quant::kChunk) = v[c][x];
          }
        }
    }
  };
  auto decode = [&](int p, int q, int ns, h8 (*out)[CH]) osmos_cuda_inline {
#pragma unroll
    for (int i = 0; i < SP; i++)
      if (i < ns) {
        const uint32_t k0 = ((uint32_t) p + (uint32_t) (q + i) * W) * SL;
#pragma unroll
        for (int c = 0; c < CH; c++) {
          const int d = threadIdx.x + 256 * c, r = d / CPR, ck = d % CPR;
          const uint32_t row = row0 + r < rows ? row0 + r : rows - 1;
          int kk;
          out[i][c] = quant::decode_h<T>(quant::at<T>(w, row, cols, k0 / quant::kChunk + ck, &kk), kk);
        }
      }
  };
  auto put = [&](_Float16* buf, int ns, h8 (*v)[CH]) osmos_cuda_inline {
#pragma unroll
    for (int i = 0; i < SP; i++)
      if (i < ns)
#pragma unroll
        for (int c = 0; c < CH; c++) {
          const int d = threadIdx.x + 256 * c, r = d / CPR, ck = d % CPR;
          if constexpr (kSwiz) {
            const int g_tile = (ck >> 1) ^ (r & (G - 1));
            const int sub = ck & 1;
            *(h8*) (buf + r * RL + g_tile * 16 + sub * 8) = v[i][c];
          } else {
            *(h8*) (buf + r * RL + i * SL + ck * quant::kChunk) = v[i][c];
          }
        }
  };
#pragma unroll
  for (int i = 0; i < RM; i++)
#pragma unroll
    for (int j = 0; j < RN; j++) acc[i][j] = f8{};
  int p = 0, q = 0, ns = in_part(0) < SP ? in_part(0) : SP, cur = 0;
  if constexpr (kRawSplit) {
    Raw rv[RUNS];
    load_raw_runs(p, q, ns, rv);
    h8 v[RUNS][NR];
    decode_raw_runs(ns, rv, v);
    put_runs(lds2[0], ns, v);
  } else if constexpr (NR > 1) {
    h8 v[RUNS][NR];
    decode_runs(p, q, ns, v);
    put_runs(lds2[0], ns, v);
  } else {
    h8 v[SP][CH];
    decode(p, q, ns, v);
    put(lds2[0], ns, v);
  }
  __syncthreads();
  for (;;) {
    // the stage after this one: the partition's next slabs, else the next partition's first
    const bool more_p = q + ns < in_part(p);
    const int np = more_p ? p : p + 1, nq = more_p ? q + ns : 0;
    const bool next = np < nparts;
    const int left = next ? in_part(np) - nq : 0, nns = left < SP ? left : SP;
    Raw rv[kRawSplit ? RUNS : 1];
    h8 v[(NR > 1 && !kRawSplit) ? RUNS : (NR > 1 ? 1 : SP)][(NR > 1 && !kRawSplit) ? NR : (NR > 1 ? 1 : CH)];
    if (next) {
      if constexpr (kRawSplit) load_raw_runs(np, nq, nns, rv);
      else if constexpr (NR > 1) decode_runs(np, nq, nns, v);
      else decode(np, nq, nns, v);
    }
    const _Float16* lds = lds2[ONE_BUF ? 0 : cur];
#pragma unroll
    for (int i = 0; i < SP; i++)
      if (i < ns) {
        const uint32_t k0 = ((uint32_t) p + (uint32_t) (q + i) * W) * SL;
        osmos_fb bc[RN];
#pragma unroll
        for (int j = 0; j < RN; j++) bc[j] = load_x(j, k0);
#pragma unroll
        for (int g = 0; g < G; g++) {
          osmos_fb bn[RN];
          if (g + 1 < G) {
#pragma unroll
            for (int j = 0; j < RN; j++) bn[j] = load_x(j, k0 + (g + 1) * kTile);
          }
          if constexpr (RM == 4) {
            osmos_fa a[2];
#pragma unroll
            for (int rh = 0; rh < 2; rh++) {
#pragma unroll
              for (int r = 0; r < 2; r++) {
                const int rr = rh * 2 + r;
#if !defined(__CUDACC__)
                if constexpr (kSwiz) {
                  const int lr = (wr * RM + rr) * kTile + lane_r;
                  const int gs = g ^ (lr & (G - 1));
                  a[r] = *(const osmos_h16*) (lds + lr * RL + gs * 16);
                } else
#endif
                {
                  a[r] = osmos_load_a_lds(lds + (wr * RM + rr) * kTile * RL + i * SL + g * kTile, RL);
                }
              }
#pragma unroll
              for (int j = 0; j < RN; j++)
                if (live[j])
#pragma unroll
                  for (int r = 0; r < 2; r++) acc[rh * 2 + r][j] = osmos_mma(a[r], bc[j], acc[rh * 2 + r][j]);
            }
          } else {
            osmos_fa a[RM];
#pragma unroll
            for (int r = 0; r < RM; r++) {
#if !defined(__CUDACC__)
              if constexpr (kSwiz) {
                const int lr = (wr * RM + r) * kTile + lane_r;
                const int gs = g ^ (lr & (G - 1));
                a[r] = *(const osmos_h16*) (lds + lr * RL + gs * 16);
              } else
#endif
              {
                a[r] = osmos_load_a_lds(lds + (wr * RM + r) * kTile * RL + i * SL + g * kTile, RL);
              }
            }
#pragma unroll
            for (int j = 0; j < RN; j++)
              if (live[j])
#pragma unroll
                for (int r = 0; r < RM; r++) acc[r][j] = osmos_mma(a[r], bc[j], acc[r][j]);
          }
          if (g + 1 < G)
#pragma unroll
            for (int j = 0; j < RN; j++) bc[j] = bn[j];
        }
      }
    if (!more_p) {  // the partition's sum done: into the running sum, the next from zero
#pragma unroll
      for (int i = 0; i < RM; i++)
#pragma unroll
        for (int j = 0; j < RN; j++) {
          if (p == 0) run[i][j] = acc[i][j];
          else
#pragma unroll
            for (int e = 0; e < 8; e++) run[i][j][e] += acc[i][j][e];
          acc[i][j] = f8{};
        }
    }
    if (!next) break;
    if constexpr (kRawSplit) {
      if constexpr (ONE_BUF && RUNS > 1) {
        __syncthreads();
#pragma unroll
        for (int c = 0; c < RUNS; c++) {
          int u = threadIdx.x + 256 * c;
          if constexpr (!std::is_void_v<Plane>) u = Plane::index(u);
          const int r = u / (SP * CPR / NR), e = u % (SP * CPR / NR), i = e / (CPR / NR);
          const int ck = (e % (CPR / NR)) * NR;
          if (i < nns) {
            h8 v1[NR];
            rv[c].decode(v1);
#pragma unroll
            for (int x = 0; x < NR; x++) {
              if constexpr (kSwiz) {
                const int g_tile = ((ck + x) >> 1) ^ (r & (G - 1));
                const int sub = (ck + x) & 1;
                *(h8*) (lds2[0] + r * RL + g_tile * 16 + sub * 8) = v1[x];
              } else {
                *(h8*) (lds2[0] + r * RL + i * SL + (ck + x) * quant::kChunk) = v1[x];
              }
            }
          }
        }
      } else {
        h8 vr[RUNS][NR];
        decode_raw_runs(nns, rv, vr);
        if constexpr (ONE_BUF) __syncthreads();  // single-buffered: wait for WMMAs to finish reading lds2[0] before refill
        put_runs(lds2[ONE_BUF ? 0 : (cur ^ 1)], nns, vr);
      }
    } else {
      if constexpr (ONE_BUF) __syncthreads();  // single-buffered: wait for WMMAs to finish reading lds2[0] before refill
      if constexpr (NR > 1) put_runs(lds2[ONE_BUF ? 0 : (cur ^ 1)], nns, v);  // the other buffer: read last before the barrier ending
      else put(lds2[ONE_BUF ? 0 : (cur ^ 1)], nns, v);                         // the stage before
    }
    __syncthreads();
    if constexpr (!ONE_BUF) cur ^= 1;
    p = np, q = nq, ns = nns;
  }
  // Transpose each 16x16 WMMA tile through the now-free lds2 so every half-wave writes 16 consecutive floats
  // (one exact 64-byte cache line) per token instead of scattering across 16 cache lines ys*4 bytes apart (0-ULP).
  constexpr int kEpiStride = kPutStride;
  static_assert(8 * kTile * kEpiStride * sizeof(float) <= sizeof(lds2), "lds2 fits per-wave 16x17 float tile");
  __syncthreads();
  float (*epi)[kEpiStride] = (float (*)[kEpiStride]) ((uint8_t*) lds2 + wave * kTile * kEpiStride * sizeof(float));
  const int lane = threadIdx.x & 31, half_w = lane >> 4, dr = lane & 15;
#pragma unroll
  for (int j = 0; j < RN; j++) {
    const uint32_t t_tile = c0 + (wc * RN + j) * kTile;
    if (t_tile >= n) continue;
#pragma unroll
    for (int i = 0; i < RM; i++) {
      const uint32_t r = row0 + (wr * RM + i) * kTile;
      if (r >= rows) continue;
#pragma unroll
      for (int e = 0; e < 8; e++)
        epi[osmos_acc_col(e)][osmos_acc_row(e)] = slabs < (uint32_t) W ? run[i][j][e] + 0.0f : run[i][j][e];
      osmos_wave_barrier();
      if constexpr (!Put::kF32) {
        to(epi, t_tile, n, yoff[m], r);
      } else if (r + (uint32_t) dr < rows) {
        float* y = to.y + yoff[m];
#pragma unroll
        for (int tk = 0; tk < kTile; tk += 2) {
          const uint32_t t = t_tile + (uint32_t) (tk + half_w);
          if (t < n) y[(uint64_t) t * to.ys + r + (uint32_t) dr] = epi[tk + half_w][dr];
        }
      }
      osmos_wave_barrier();
    }
  }
}
template <quant::Type T, class S, int RM, int RN, int WR, int WC, bool ONE_BUF = false>
__global__ osmos_launch_256_2 void group_gemm_kernel(const uint8_t* const* __restrict__ wt, const int32_t* __restrict__ cnt,
                                                             uint32_t rows, uint32_t cols, const _Float16* __restrict__ x16a,
                                                             const uint32_t* __restrict__ xoff, uint32_t xts,
                                                             float* __restrict__ ya, const uint32_t* __restrict__ yoff,
                                                             uint32_t ys) {
  group_gemm_body<T, S, RM, RN, WR, WC, ONE_BUF>(wt, cnt, rows, cols, x16a, xoff, xts, yoff, GroupPutF32{ya, ys});
}
template <quant::Type T, class S, int RM, int RN, int WR, int WC, class Put, bool ONE_BUF = false>
__global__ osmos_launch_256_2 void group_gemm_put_kernel(const uint8_t* const* __restrict__ wt,
                                                         const int32_t* __restrict__ cnt, uint32_t rows, uint32_t cols,
                                                         const _Float16* __restrict__ x16a,
                                                         const uint32_t* __restrict__ xoff, uint32_t xts,
                                                         const uint32_t* __restrict__ yoff, Put to) {
  group_gemm_body<T, S, RM, RN, WR, WC, ONE_BUF>(wt, cnt, rows, cols, x16a, xoff, xts, yoff, to);
}

// n matrices at once (blockIdx.y the matrix m): its w from the table, its x the tiled x16 from x16 + xoff[m] (rows xts
// long: a token tile's offset t / 16 * 16 xts, a column's c * 16),
// its first cnt[m] tokens' rows at y + yoff[m] + t * ys - a step's distinct experts, each read once for its tokens,
// or a layer's wo_a groups, each over its slice of the tokens' attention. a block past its matrix's tokens: nothing
template <quant::Type T, class S, int CT>
__global__ __launch_bounds__(kWave* S::kWaves) void group_kernel(const uint8_t* const* __restrict__ w,
                                                                  const int32_t* __restrict__ cnt, uint32_t cols,
                                                                  const _Float16* __restrict__ x16,
                                                                  const uint32_t* __restrict__ xoff, uint32_t xts,
                                                                  float* __restrict__ y,
                                                                  const uint32_t* __restrict__ yoff, uint32_t ys) {
  __shared__ __attribute__((aligned(32))) _Float16 lds[tile_lds_halves<T, S, CT>()];
  const uint32_t m = blockIdx.y, c0 = blockIdx.z * kTile * CT;
  const int32_t cm = cnt[m];
  if (cm <= 0 || c0 >= (uint32_t) cm) return;  // the whole block
  tile<T, S, CT>(w[m], blockIdx.x * kTile, cols, x16 + (xoff ? xoff[m] : 0u), xts, c0, (uint32_t) cm, y + yoff[m],
                 ys, lds);
}

// two same-shape expert roles (gate and up) over the same x16 in one launch (grid.y = 2 * n_mat): doubles active blocks
// at small batch counts and halves launch overhead with identical tiles and 0-ULP identical sums
template <quant::Type T, class S, int CT>
__global__ __launch_bounds__(kWave* S::kWaves) void group_pair_kernel(
    const uint8_t* const* __restrict__ w0, const uint8_t* const* __restrict__ w1, const int32_t* __restrict__ cnt,
    uint32_t n_mat, uint32_t cols, const _Float16* __restrict__ x16, const uint32_t* __restrict__ xoff, uint32_t xts,
    float* __restrict__ y0, float* __restrict__ y1, const uint32_t* __restrict__ yoff, uint32_t ys) {
  __shared__ __attribute__((aligned(32))) _Float16 lds[tile_lds_halves<T, S, CT>()];
  const bool second = blockIdx.y >= n_mat;
  const uint32_t m = second ? blockIdx.y - n_mat : blockIdx.y, c0 = blockIdx.z * kTile * CT;
  const int32_t cm = cnt[m];
  if (cm <= 0 || c0 >= (uint32_t) cm) return;
  tile<T, S, CT>((second ? w1 : w0)[m], blockIdx.x * kTile, cols, x16 + (xoff ? xoff[m] : 0u), xts, c0,
                 (uint32_t) cm, (second ? y1 : y0) + yoff[m], ys, lds);
}

// group_kernel's one column tile (1 .. 16 tokens a matrix) for the codebook types at 128-value slabs (kOneTile):
// tile's sums in tile's order (partition w its slabs w, w + W, ... each in its 16-value steps, the partitions summed
// in w's order), the same f16 A - so group_kernel's bits - with less work a value. a block a 16-row tile at a time,
// the n_mat x rows / 16 tiles blockIdx.x, + gridDim.x, ... (the launch's grid its resident blocks); a slab a lane two
// 32-value groups of a row (dq, dq + 2: each half slab's one), each group's bytes by a few buffer loads (unaligned:
// the hardware's) and its f16s quant's group decoder (its scale's work once); a half slab (64 values) at a time
// through the wave's LDS, its 4 WMMAs; x read for the matrix's tokens alone (its other columns the WMMA's zero: no
// column's sums read another's). IQ3_XXS not taken: its decode_hn runs a group already
// RDNA's alone (gfx11's buffer descriptors and WMMA's lane layout): on CUDA kOneTile is false and group_launch takes
// group_ct's tiles
template <quant::Type T>
constexpr bool kOneTile = !osmos_cuda && (T == quant::kIQ1_S || T == quant::kIQ2_XXS || T == quant::kIQ2_S);
#if defined(__HIP__)
constexpr int kHalfRow = 64 + kPad;  // a half slab's row in LDS
// gfx11's raw buffer descriptor word 3 (32-bit data format, no swizzle: LLVM's and composable_kernel's for gfx11)
constexpr int kBufWord3 = 0x31004000;

// group g (chunks 4 g .. 4 g + 3) of the block at byte off of the buffer, as f16
template <quant::Type T>
__device__ inline void group_h(__amdgpu_buffer_rsrc_t rs, int off, int g, quant::h8* out) {
  const uint32_t d = __builtin_amdgcn_raw_buffer_load_b16(rs, off, 0, 0);
  if constexpr (T == quant::kIQ1_S) {
    quant::iq1s_group_h(d, __builtin_amdgcn_raw_buffer_load_b16(rs, off + 34 + 2 * g, 0, 0),
                        __builtin_amdgcn_raw_buffer_load_b32(rs, off + 2 + 4 * g, 0, 0), out);
  } else if constexpr (T == quant::kIQ2_XXS) {
    const auto q = __builtin_amdgcn_raw_buffer_load_b64(rs, off + 2 + 8 * g, 0, 0);
    quant::iq2xxs_group_h(d, q[0], q[1], out);
  } else if constexpr (T == quant::kIQ2_S) {
    quant::iq2s_group_h(d, __builtin_amdgcn_raw_buffer_load_b32(rs, off + 2 + 4 * g, 0, 0),
                        __builtin_amdgcn_raw_buffer_load_b32(rs, off + 34 + 4 * g, 0, 0),
                        __builtin_amdgcn_raw_buffer_load_b8(rs, off + 66 + g, 0, 0),
                        __builtin_amdgcn_raw_buffer_load_b8(rs, off + 74 + g, 0, 0), out);
  } else {
    static_assert(kOneTile<T>, "a one-tile type");
  }
}

template <quant::Type T, int W>
__global__ __launch_bounds__(kWave* W) void group_tile_kernel(const uint8_t* const* __restrict__ w,
                                                               const int32_t* __restrict__ cnt, uint32_t n_mat,
                                                               uint32_t rows, uint32_t cols,
                                                               const _Float16* __restrict__ x16,
                                                               const uint32_t* __restrict__ xoff, uint32_t xts,
                                                               float* __restrict__ y, const uint32_t* __restrict__ yoff,
                                                               uint32_t ys) {
  using B = quant::Block<T>;
  static_assert(B::values == quant::kQK, "a block 8 groups");
  constexpr int SL = 128, kSlabHalves = W * kTile * kHalfRow, kPartHalves = W * 8 * kWave * 2;
  __shared__ __attribute__((aligned(32))) _Float16 lds_all[kSlabHalves > kPartHalves ? kSlabHalves : kPartHalves];
  const int lane = threadIdx.x % kWave, wave = threadIdx.x / kWave, half = lane / kTile, col = lane % kTile;
  const int dr = lane >> 1, dq = lane & 1;  // the decode's row of the tile, its group of each half slab
  _Float16* lds = lds_all + wave * kTile * kHalfRow;
  const uint32_t per = rows / kTile, total = per * n_mat, rb = cols / B::values * B::bytes;
  for (uint32_t t = blockIdx.x; t < total; t += gridDim.x) {
    const uint32_t m = t / per, row0 = (t % per) * kTile;
    const int32_t cm = cnt[m];
    if (cm <= 0) continue;  // an entry of no tokens: its weights never read (a caller's table may hold none: NULL)
    const uint32_t n = (uint32_t) cm;
    const __amdgpu_buffer_rsrc_t rs =
        __builtin_amdgcn_make_buffer_rsrc((void*) (w[m] + (uint64_t) row0 * rb), 0, (int) (kTile * rb), kBufWord3);
    const _Float16* xb = x16 + (xoff ? xoff[m] : 0u) + x16_at(col, 0, xts);
    const bool live = (uint32_t) col < n;
    f8 acc = {};
    for (uint32_t k0 = wave * SL; k0 < cols; k0 += W * SL) {
      const int g0 = (int) (k0 % B::values) / 32 + dq;  // the lane's groups g0, g0 + 2 of its block
      const int off = (int) (dr * rb + k0 / B::values * B::bytes);
      quant::h8 hv[2][4];
      group_h<T>(rs, off, g0, hv[0]);
      group_h<T>(rs, off, g0 + 2, hv[1]);
#pragma unroll
      for (int hs = 0; hs < 2; hs++) {
        for (int c = 0; c < 4; c++) *(quant::h8*) (lds + dr * kHalfRow + dq * 32 + c * quant::kChunk) = hv[hs][c];
        __builtin_amdgcn_wave_barrier();  // the wave's LDS in order: its writes, then its reads
        h16 a[4], bx[4];
        for (int g = 0; g < 4; g++) a[g] = *(const h16*) (lds + col * kHalfRow + g * kTile);
        __builtin_amdgcn_wave_barrier();
        for (int g = 0; g < 4; g++) {
          bx[g] = h16{};
          if (live) bx[g] = *(const h16*) (xb + (uint64_t) (k0 / kTile + hs * 4 + g) * kFrag);
        }
        for (int g = 0; g < 4; g++) acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a[g], bx[g], acc);
      }
    }
    float* part = (float*) lds_all;
    __syncthreads();  // the slabs' LDS free
    for (int j = 0; j < 8; j++) part[(wave * 8 + j) * kWave + lane] = acc[j];
    __syncthreads();
    if (wave == 0) {
      float* ym = y + yoff[m];
      for (int j = 0; j < 8; j++) {
        float s = part[j * kWave + lane];
        for (int v = 1; v < W; v++) s += part[(v * 8 + j) * kWave + lane];
        if (live) ym[(uint64_t) col * ys + row0 + 2 * j + half] = s;
      }
    }
    __syncthreads();  // wave 0 done with the sums before the next tile's slabs
  }
}
#endif  // __HIP__

// Backend-agnostic gathered B-fragment load from compact tiled x16 via gidx (HIP: 1 col/lane; CUDA: 2 cols/lane).
__device__ inline void init_b_gather(const _Float16* x16, const int32_t* gm, uint32_t t0, uint32_t n, uint32_t cols,
                                     const _Float16*& xb0, const _Float16*& xb1) {
#if defined(__HIP__)
  const uint32_t ti = t0 + (uint32_t) (threadIdx.x & 15);
  const int32_t r = ti < n ? gm[ti] : 0;
  xb0 = x16 + x16_at((uint32_t) (r >= 0 ? r : 0), 0, cols);
  xb1 = nullptr;
#else
  const uint32_t g = (threadIdx.x & 31u) >> 2;
  const int32_t r0 = t0 + g < n ? gm[t0 + g] : 0;
  const int32_t r1 = t0 + g + 8u < n ? gm[t0 + g + 8u] : 0;
  xb0 = x16 + x16_at((uint32_t) (r0 >= 0 ? r0 : 0), 0, cols);
  xb1 = x16 + x16_at((uint32_t) (r1 >= 0 ? r1 : 0), 0, cols);
#endif
}

__device__ inline osmos_fb load_b_gather(const _Float16* xb0, const _Float16* xb1, uint64_t frag_off) {
#if defined(__HIP__)
  (void) xb1;
  return *(const osmos_h16*) (xb0 + frag_off);
#else
  const int q = (int) (threadIdx.x & 3u);
  return {{osmos_pair(xb0 + frag_off + 2 * q), osmos_pair(xb0 + frag_off + 2 * q + 8),
           osmos_pair(xb1 + frag_off + 2 * q), osmos_pair(xb1 + frag_off + 2 * q + 8)}};
#endif
}

// Fused gate + up + SwiGLU directly from compact tiled x16 (via gidx) into tiled xe16:
// eliminates mm_x16_rows, eg_g/eg_u DRAM round-trips, and ops_swiglu_x16_rows while keeping exact tile/group_gemm
// K-partition sums and SwiGLU/f16 bits (0-ULP identical). INK2=true selects Inkling-2's per-row sg/su + softcap SwiGLU.
template <quant::Type T, class S, int CT, bool INK2 = false>
__global__ __launch_bounds__(kWave* S::kWaves) void group_swiglu_kernel(
    const uint8_t* const* __restrict__ wgt, const uint8_t* const* __restrict__ wut, const int32_t* __restrict__ cnt,
    uint32_t rows, uint32_t cols, const _Float16* __restrict__ x16, const uint32_t* __restrict__ xoff,
    const int32_t* __restrict__ gidx, const float* __restrict__ scale, const float* __restrict__ su_scale,
    const uint32_t* __restrict__ yoff, float lim, float ucap, _Float16* __restrict__ xe16, int32_t* __restrict__ overflow) {
  constexpr int SL = S::kSlab, G = SL / kTile, W = S::kWaves;
  constexpr int kPartHalves2 = 2 * W * 8 * kWave * 2;
  constexpr int kLds = (CT == 1 && kRegAShape<T, S>) ? kPartHalves2 : (S::kLdsHalves > kPartHalves2 ? S::kLdsHalves : kPartHalves2);
  __shared__ __attribute__((aligned(32))) _Float16 lds_all[kLds];
  const uint32_t m = blockIdx.y, c0 = blockIdx.z * kTile * CT;
  const int32_t cm = cnt[m];
  if (cm <= 0 || c0 >= (uint32_t) cm) return;
  const uint32_t n = (uint32_t) cm;
  const uint32_t row0 = blockIdx.x * kTile;
  const uint32_t slot0 = xoff[m] / cols, place0 = yoff[m] / rows;
  const int32_t* gm = gidx + slot0;
  const uint8_t *wg = wgt[m], *wu = wut[m];
  const int lane = threadIdx.x % kWave, wave = threadIdx.x / kWave;
  const int tiles = (int) ((n - c0 + kTile - 1) / kTile) < CT ? (int) ((n - c0 + kTile - 1) / kTile) : CT;
  const _Float16 *xb0[CT], *xb1[CT];
#pragma unroll
  for (int ct = 0; ct < CT; ct++) init_b_gather(x16, gm, c0 + (uint32_t) ct * kTile, n, cols, xb0[ct], xb1[ct]);
  f8 acc_g[CT] = {}, acc_u[CT] = {};
#if defined(__HIP__)
  if constexpr (CT == 1 && kRegAShape<T, S>) {
    const int half = lane / kTile, col = lane % kTile;
    for (uint32_t k0 = wave * SL; k0 < cols; k0 += W * SL) {
      osmos_fb bx[G];
      for (int g = 0; g < G; g++) bx[g] = load_b_gather(xb0[0], xb1[0], (uint64_t) (k0 / kTile + g) * kFrag);
      h16 a[G];
#pragma unroll
      for (int g = 0; g < G; g++) {
        const uint32_t k = k0 / quant::kChunk + 2 * g + half;
        int kk;
        const h8 mine = quant::decode_h<T>(quant::at<T>(wg, row0 + col, cols, k, &kk), kk),
                 theirs = lane_other_half(mine);
        for (int j = 0; j < quant::kChunk; j++)
          a[g][j] = half ? theirs[j] : mine[j], a[g][quant::kChunk + j] = half ? mine[j] : theirs[j];
      }
      for (int g = 0; g < G; g++) acc_g[0] = osmos_mma(a[g], bx[g], acc_g[0]);
#pragma unroll
      for (int g = 0; g < G; g++) {
        const uint32_t k = k0 / quant::kChunk + 2 * g + half;
        int kk;
        const h8 mine = quant::decode_h<T>(quant::at<T>(wu, row0 + col, cols, k, &kk), kk),
                 theirs = lane_other_half(mine);
        for (int j = 0; j < quant::kChunk; j++)
          a[g][j] = half ? theirs[j] : mine[j], a[g][quant::kChunk + j] = half ? mine[j] : theirs[j];
      }
      for (int g = 0; g < G; g++) acc_u[0] = osmos_mma(a[g], bx[g], acc_u[0]);
    }
  } else
#endif
  {
    _Float16* lds = lds_all + wave * kTile * S::kRowLds;
    constexpr int CPR = SL / quant::kChunk, NR = run_chunks<T, CPR, S::kLane>();
    auto decode_to_lds = [&](const uint8_t* w, uint32_t k0) osmos_cuda_inline {
      if constexpr (T == quant::kFP8_128 && SL == 128 && NR == 4 && S::kLane / NR == 2) {
        quant::fp8_128_slab_to_lds(w, row0, cols, k0, lane, lds, S::kRowLds);
      } else {
#pragma unroll
        for (int i = 0; i < S::kLane / NR; i++) {
          const int d = lane + kWave * i, r = d / (CPR / NR), c = (d % (CPR / NR)) * NR;
          int kk;
          h8 hv[NR];
          quant::decode_hn<T, NR>(quant::at<T>(w, row0 + r, cols, k0 / quant::kChunk + c, &kk), kk, hv);
#pragma unroll
          for (int u = 0; u < NR; u++) *(h8*) (lds + r * S::kRowLds + (c + u) * quant::kChunk) = hv[u];
        }
      }
      osmos_wave_barrier();
    };
    for (uint32_t k0 = wave * SL; k0 < cols; k0 += W * SL) {
      if constexpr (CT == 1) {
        constexpr bool kPipeU = !osmos_cuda && (NR > 1) && quant::RawRun<T, NR>::kSplitOneBuf;
        constexpr int kURuns = S::kLane / NR;
        osmos_fb bx[G];
        decode_to_lds(wg, k0);
        quant::RawRun<T, NR> rvu[kPipeU ? kURuns : 1];
        if constexpr (kPipeU) {
#pragma unroll
          for (int i = 0; i < kURuns; i++) {
            const int d = lane + kWave * i, r = d / (CPR / NR), c = (d % (CPR / NR)) * NR;
            int kk;
            rvu[i].load(quant::at<T>(wu, row0 + r, cols, k0 / quant::kChunk + c, &kk), kk);
          }
        }
#pragma unroll
        for (int g = 0; g < G; g++) {
          const osmos_fa ag = osmos_load_a_lds(lds + g * kTile, S::kRowLds);
          bx[g] = load_b_gather(xb0[0], xb1[0], (uint64_t) (k0 / kTile + g) * kFrag);
          acc_g[0] = osmos_mma(ag, bx[g], acc_g[0]);
        }
        osmos_wave_barrier();
        if constexpr (kPipeU) {
#pragma unroll
          for (int i = 0; i < kURuns; i++) {
            const int d = lane + kWave * i, r = d / (CPR / NR), c = (d % (CPR / NR)) * NR;
            h8 hv[NR];
            rvu[i].decode(hv);
#pragma unroll
            for (int u = 0; u < NR; u++) *(h8*) (lds + r * S::kRowLds + (c + u) * quant::kChunk) = hv[u];
          }
          osmos_wave_barrier();
        } else {
          decode_to_lds(wu, k0);
        }
#pragma unroll
        for (int g = 0; g < G; g++) {
          const osmos_fa au = osmos_load_a_lds(lds + g * kTile, S::kRowLds);
          acc_u[0] = osmos_mma(au, bx[g], acc_u[0]);
        }
        osmos_wave_barrier();
      } else {
        decode_to_lds(wg, k0);
        osmos_fa a[G];
#pragma unroll
        for (int g = 0; g < G; g++) a[g] = osmos_load_a_lds(lds + g * kTile, S::kRowLds);
        osmos_wave_barrier();
#pragma unroll
        for (int ct = 0; ct < CT; ct++)
          if (ct < tiles) {
            osmos_fb bx[G];
#pragma unroll
            for (int g = 0; g < G; g++) bx[g] = load_b_gather(xb0[ct], xb1[ct], (uint64_t) (k0 / kTile + g) * kFrag);
#pragma unroll
            for (int g = 0; g < G; g++) acc_g[ct] = osmos_mma(a[g], bx[g], acc_g[ct]);
          }
        decode_to_lds(wu, k0);
#pragma unroll
        for (int g = 0; g < G; g++) a[g] = osmos_load_a_lds(lds + g * kTile, S::kRowLds);
        osmos_wave_barrier();
#pragma unroll
        for (int ct = 0; ct < CT; ct++)
          if (ct < tiles) {
            osmos_fb bx[G];
#pragma unroll
            for (int g = 0; g < G; g++) bx[g] = load_b_gather(xb0[ct], xb1[ct], (uint64_t) (k0 / kTile + g) * kFrag);
#pragma unroll
            for (int g = 0; g < G; g++) acc_u[ct] = osmos_mma(a[g], bx[g], acc_u[ct]);
          }
      }
    }
  }
  float* part_g = (float*) lds_all;
  float* part_u = part_g + W * 8 * kWave;
  constexpr int kHStride = kTile + 2;
  constexpr bool kCanFast = (kLds >= kPartHalves2 + kTile * kHStride);
  const bool fast_store = kCanFast && ((slot0 & 15u) == 0u) && (((uintptr_t) xe16 & 15u) == 0u);
  _Float16 (*hepi)[kHStride] = (_Float16 (*)[kHStride]) (lds_all + (kCanFast ? kPartHalves2 : 0));
  const uint32_t n16 = (n + kTile - 1) / kTile * kTile;
  bool over = false;
#pragma unroll
  for (int ct = 0; ct < CT; ct++) {
    if (CT > 1 && ct >= tiles) break;
    __syncthreads();
#pragma unroll
    for (int j = 0; j < 8; j++) {
      part_g[(wave * 8 + j) * kWave + lane] = acc_g[ct][j];
      part_u[(wave * 8 + j) * kWave + lane] = acc_u[ct][j];
    }
    __syncthreads();
    for (int j = wave; j < 8; j += W) {
      const int ac = osmos_acc_col(j), ar = osmos_acc_row(j);
      const uint32_t t = c0 + ct * kTile + (uint32_t) ac;
      const uint32_t r = row0 + (uint32_t) ar;
      if (t < n16) {
        float val = 0.0f;
        if (t < n) {
          float sg = part_g[j * kWave + lane], su = part_u[j * kWave + lane];
          for (int v = 1; v < W; v++) {
            sg += part_g[(v * 8 + j) * kWave + lane];
            su += part_u[(v * 8 + j) * kWave + lane];
          }
          if constexpr (INK2) {
            const float g_s = sg * scale[place0 + t], u_s = su * su_scale[place0 + t];
            val = lim * tanhf(g_s / lim) * (1.0f / (1.0f + expf(-g_s))) * (ucap * tanhf(u_s / ucap));
            osmos_keep(val);
          } else {
            const float vv = swiglu_clamped(sg, su, lim);
            val = scale ? vv * scale[place0 + t] : vv;
            osmos_keep(val);
          }
          over |= !(fabsf(val) <= kF16Max);
        }
        if (fast_store)
          hepi[ac][ar] = (_Float16) val;
        else
          xe16[x16_at(slot0 + t, r, rows)] = (_Float16) val;
      }
    }
    if (fast_store) {
      __syncthreads();
      if (wave == 0) {
        const int tk = lane >> 1, c_off = (lane & 1) * 8;
        uint4 v4;
        __builtin_memcpy(&v4, &hepi[tk][c_off], sizeof v4);
        *(uint4*) (xe16 + x16_at(slot0 + c0 + ct * kTile, row0, rows) + (uint64_t) lane * 8u) = v4;
      }
    }
  }
  if (over) atomicOr(overflow, 1);
}

// Prompt-sized fused gate + up + SwiGLU GEMM: holds both gate and up stages (SP=2 for SL=32 -> 64 K-vals/stage)
// in XOR-swizzled (HIP) or padded (CUDA) LDS, double-buffered (1 barrier/stage + RawRun software-pipelined weight
// prefetch behind WMMAs) whenever 2 buffers fit <= 32 KB (HIP) / 40 KB (CUDA). When BM == 32 (<1,2,2,4> on CUDA),
// halves the thread block (0..127 -> gate, 128..255 -> up) so both matrices decode in parallel with full NR scale
// reuse, 1x weight reads up to 128 tokens, and STACK:0. Supports SL in {128, 64, 32} at strict 0-ULP.
template <quant::Type T, class S, int RM, int RN, int WR, int WC, bool INK2 = false>
__global__ __launch_bounds__(256) void group_gemm_swiglu_kernel(
    const uint8_t* const* __restrict__ wgt, const uint8_t* const* __restrict__ wut, const int32_t* __restrict__ cnt,
    uint32_t rows, uint32_t cols, const _Float16* __restrict__ x16a, const uint32_t* __restrict__ xoff,
    const int32_t* __restrict__ gidx, const float* __restrict__ scale, const float* __restrict__ su_scale,
    const uint32_t* __restrict__ yoff, float lim, float ucap, _Float16* __restrict__ xe16, int32_t* __restrict__ overflow) {
  static_assert(WR * WC * kWave == 256, "8 waves");
  constexpr int SL = S::kSlab, G = SL / kTile, W = S::kWaves, BM = kTile * RM * WR, BN = kTile * RN * WC;
  constexpr int SP = stage_slabs<S>();
  constexpr int kEffSL = SP * SL, kEffG = kEffSL / kTile;
  constexpr bool kSwiz = !osmos_cuda && kEffSL >= 64;
  static_assert(!kSwiz || (kEffG & (kEffG - 1)) == 0, "swizzle requires power-of-2 kEffG");
  constexpr int RL = kSwiz ? kEffSL : kEffSL + kPad, CPR = SL / quant::kChunk;
  constexpr bool kSplitGU = (BM == 32);
  constexpr int kThrPer = kSplitGU ? 128 : 256;
  constexpr int NR = !kRuns<T> ? 1 : CPR % 4 == 0 && (BM * SP * CPR / 4) % kThrPer == 0 && T != quant::kQ4_K ? 4
                    : CPR % 2 == 0 && (BM * SP * CPR / 2) % kThrPer == 0 ? 2 : 1;
  constexpr int RUNS = BM * SP * CPR / NR / kThrPer;
  // On HIP <2,2,2,4> (128 acc+run VGPRs), SL >= 64 double-buffering pushes Q3_K Short past 256 VGPRs (+8 B spill and
  // 32 KB LDS occupancy drop); keep kDbl on SL == 32 (Q4_K, 0 spill) and all RM*RN <= 2 shapes, plus all CUDA shapes.
  constexpr bool kDbl = (2 * 2 * BM * RL * (int) sizeof(_Float16)) <= (osmos_cuda ? 40960 : 32768) &&
                        (osmos_cuda || RM * RN <= 2 || SL == 32);
  constexpr bool kRawSplit = kDbl && (NR > 1) && quant::RawRun<T, NR>::kSplit;
  constexpr bool kRawPipe1 = !kDbl && !kSplitGU && (NR > 1) && quant::RawRun<T, NR>::kSplitOneBuf;
  static_assert((SL == 128 || SL == 64 || SL == 32) && (BM * SP * CPR) % (kThrPer * NR) == 0, "swizzled/padded slabs");
  __shared__ __attribute__((aligned(32))) _Float16 lds2[kDbl ? 2 : 1][2][BM * RL];
#if defined(__CUDACC__)
  const uint32_t lin_yz = blockIdx.z * gridDim.y + blockIdx.y;
  const uint32_t m = gridDim.z > 1u ? lin_yz / gridDim.z : blockIdx.y;
  const uint32_t bz = gridDim.z > 1u ? lin_yz % gridDim.z : 0u;
#else
  const uint32_t m = blockIdx.y, bz = blockIdx.z;
#endif
  const int32_t cm = cnt[m];
  if (cm <= 0) return;
  const uint32_t n = (uint32_t) cm;
  const uint32_t row0 = blockIdx.x * BM, c0 = bz * BN;
  if (row0 >= rows || c0 >= n) return;
  const uint8_t *wg = wgt[m], *wu = wut[m];
  const uint32_t slot0 = xoff[m] / cols, place0 = yoff[m] / rows;
  const int32_t* gm = gidx + slot0;
  const int wave = threadIdx.x / kWave, lane = threadIdx.x & 31;
  const int wr = wave / WC, wc = wave % WC;
  const _Float16 *xb0[RN], *xb1[RN];
  bool live[RN];
#pragma unroll
  for (int j = 0; j < RN; j++) {
    const uint32_t t0 = c0 + (wc * RN + j) * kTile;
    live[j] = t0 < n;
    init_b_gather(x16a, gm, t0, n, cols, xb0[j], xb1[j]);
  }
  f8 run_g[RM][RN], acc_g[RM][RN], run_u[RM][RN], acc_u[RM][RN];
  const uint32_t slabs = cols / SL;
  const int nparts = slabs < (uint32_t) W ? (int) slabs : W;
  auto in_part = [&](int p) { return (int) ((slabs - (uint32_t) p + W - 1) / W); };
  const int tid_m = kSplitGU ? (threadIdx.x & 127) : (int) threadIdx.x;
  const int side_m = kSplitGU ? (threadIdx.x >> 7) : 0;
  auto load_raw_m = [&](const uint8_t* w, int p, int q, int ns, quant::RawRun<T, NR>* out) osmos_cuda_inline {
#pragma unroll
    for (int c = 0; c < RUNS; c++) {
      const int u = tid_m + kThrPer * c;
      const int r = u / (SP * CPR / NR), e = u % (SP * CPR / NR), i = e / (CPR / NR);
      const int ck = (e % (CPR / NR)) * NR;
      if (i < ns) {
        const uint32_t k0 = ((uint32_t) p + (uint32_t) (q + i) * W) * SL;
        const uint32_t row = row0 + r < rows ? row0 + r : rows - 1;
        int kk;
        out[c].load(quant::at<T>(w, row, cols, k0 / quant::kChunk + ck, &kk), kk);
      }
    }
  };
  auto decode_raw_m = [&](int ns, const quant::RawRun<T, NR>* in, h8 (*out)[NR]) osmos_cuda_inline {
#pragma unroll
    for (int c = 0; c < RUNS; c++) {
      const int u = tid_m + kThrPer * c, e = u % (SP * CPR / NR), i = e / (CPR / NR);
      if (i < ns) in[c].decode(out[c]);
    }
  };
  auto decode_w = [&](const uint8_t* w, int p, int q, int ns, h8 (*out)[NR]) osmos_cuda_inline {
#pragma unroll
    for (int c = 0; c < RUNS; c++) {
      const int u = tid_m + kThrPer * c;
      const int r = u / (SP * CPR / NR), e = u % (SP * CPR / NR), i = e / (CPR / NR);
      const int ck = (e % (CPR / NR)) * NR;
      if (i < ns) {
        const uint32_t k0 = ((uint32_t) p + (uint32_t) (q + i) * W) * SL;
        const uint32_t row = row0 + r < rows ? row0 + r : rows - 1;
        int kk;
        if constexpr (NR > 1)
          quant::decode_hn<T, NR>(quant::at<T>(w, row, cols, k0 / quant::kChunk + ck, &kk), kk, out[c]);
        else
          out[c][0] = quant::decode_h<T>(quant::at<T>(w, row, cols, k0 / quant::kChunk + ck, &kk), kk);
      }
    }
  };
  auto put_w = [&](_Float16* buf, int ns, h8 (*v)[NR]) osmos_cuda_inline {
#pragma unroll
    for (int c = 0; c < RUNS; c++) {
      const int u = tid_m + kThrPer * c;
      const int r = u / (SP * CPR / NR), e = u % (SP * CPR / NR), i = e / (CPR / NR);
      const int ck = (e % (CPR / NR)) * NR;
      if (i < ns)
#pragma unroll
        for (int x = 0; x < NR; x++) {
          if constexpr (kSwiz) {
            const int g_tile = ((i * CPR + ck + x) >> 1) ^ (r & (kEffG - 1));
            const int sub = (ck + x) & 1;
            *(h8*) (buf + r * RL + g_tile * 16 + sub * 8) = v[c][x];
          } else {
            *(h8*) (buf + r * RL + i * SL + (ck + x) * quant::kChunk) = v[c][x];
          }
        }
    }
  };
#pragma unroll
  for (int i = 0; i < RM; i++)
#pragma unroll
    for (int j = 0; j < RN; j++) acc_g[i][j] = f8{}, acc_u[i][j] = f8{};
  int p = 0, q = 0, ns = in_part(0) < SP ? in_part(0) : SP, cur = 0;
  if constexpr (kDbl) {
    if constexpr (kSplitGU) {
      const uint8_t* ws = side_m ? wu : wg;
      h8 v[RUNS][NR];
      if constexpr (kRawSplit) {
        quant::RawRun<T, NR> rv[RUNS];
        load_raw_m(ws, 0, 0, ns, rv);
        decode_raw_m(ns, rv, v);
      } else {
        decode_w(ws, 0, 0, ns, v);
      }
      put_w(lds2[0][side_m], ns, v);
    } else if constexpr (osmos_cuda) {
      h8 v[RUNS][NR];
      decode_w(wg, 0, 0, ns, v);
      put_w(lds2[0][0], ns, v);
      decode_w(wu, 0, 0, ns, v);
      put_w(lds2[0][1], ns, v);
    } else {
      h8 vg[RUNS][NR], vu[RUNS][NR];
      decode_w(wg, 0, 0, ns, vg);
      decode_w(wu, 0, 0, ns, vu);
      put_w(lds2[0][0], ns, vg);
      put_w(lds2[0][1], ns, vu);
    }
    __syncthreads();
  } else if constexpr (kRawPipe1) {
    quant::RawRun<T, NR> rvg0[RUNS], rvu0[RUNS];
    load_raw_m(wg, 0, 0, ns, rvg0);
    load_raw_m(wu, 0, 0, ns, rvu0);
    h8 v[RUNS][NR];
    decode_raw_m(ns, rvg0, v);
    put_w(lds2[0][0], ns, v);
    decode_raw_m(ns, rvu0, v);
    put_w(lds2[0][1], ns, v);
    __syncthreads();
  }
  for (;;) {
    const bool more_p = q + ns < in_part(p);
    const int np = more_p ? p : p + 1, nq = more_p ? q + ns : 0;
    const bool next = np < nparts;
    const int left = next ? in_part(np) - nq : 0, nns = left < SP ? left : SP;
    // Double-buffered (or single-buffered RawRun) software pipeline: prefetch next stage's raw/decoded weights before WMMAs
    quant::RawRun<T, NR> rvg[((kDbl && kRawSplit) || kRawPipe1) ? RUNS : 1];
    quant::RawRun<T, NR> rvu[((kDbl && kRawSplit && !kSplitGU) || kRawPipe1) ? RUNS : 1];
    h8 vg_p[(kDbl && !kRawSplit && (kSplitGU || !osmos_cuda)) ? RUNS : 1][(kDbl && !kRawSplit && (kSplitGU || !osmos_cuda)) ? NR : 1];
    h8 vu_p[(kDbl && !kRawSplit && !kSplitGU && !osmos_cuda) ? RUNS : 1][(kDbl && !kRawSplit && !kSplitGU && !osmos_cuda) ? NR : 1];
    if constexpr (kDbl) {
      if (next) {
        if constexpr (kSplitGU) {
          const uint8_t* ws = side_m ? wu : wg;
          if constexpr (kRawSplit) load_raw_m(ws, np, nq, nns, rvg);
          else decode_w(ws, np, nq, nns, vg_p);
        } else if constexpr (kRawSplit) {
          load_raw_m(wg, np, nq, nns, rvg);
          load_raw_m(wu, np, nq, nns, rvu);
        } else if constexpr (!osmos_cuda) {
          decode_w(wg, np, nq, nns, vg_p);
          decode_w(wu, np, nq, nns, vu_p);
        }
      }
    } else if constexpr (kRawPipe1) {
      if (next) {
        load_raw_m(wg, np, nq, nns, rvg);
        load_raw_m(wu, np, nq, nns, rvu);
      }
    } else {
      if constexpr (kSplitGU) {
        h8 v[RUNS][NR];
        decode_w(side_m ? wu : wg, p, q, ns, v);
        put_w(lds2[0][side_m], ns, v);
      } else if constexpr (osmos_cuda || (RM == 2 && RN == 2)) {
        // Decode gate then up sequentially into a single v[RUNS][NR] buffer so <2,2,2,4> stays STACK:0 on sm_120 & HIP.
        h8 v[RUNS][NR];
        decode_w(wg, p, q, ns, v);
        put_w(lds2[0][0], ns, v);
        decode_w(wu, p, q, ns, v);
        put_w(lds2[0][1], ns, v);
      } else {
        h8 vg[RUNS][NR], vu[RUNS][NR];
        decode_w(wg, p, q, ns, vg);
        decode_w(wu, p, q, ns, vu);
        put_w(lds2[0][0], ns, vg);
        put_w(lds2[0][1], ns, vu);
      }
      __syncthreads();
    }
    const _Float16* lds_g = lds2[kDbl ? cur : 0][0];
    const _Float16* lds_u = lds2[kDbl ? cur : 0][1];
#pragma unroll
    for (int s = 0; s < SP; s++)
      if (s < ns) {
        const uint32_t k0 = ((uint32_t) p + (uint32_t) (q + s) * W) * SL;
        const uint64_t g_base = (uint64_t) (k0 / kTile) * kFrag;
        osmos_fb bc[RN];
#pragma unroll
        for (int j = 0; j < RN; j++) bc[j] = load_b_gather(xb0[j], xb1[j], g_base);
#pragma unroll
        for (int g = 0; g < G; g++) {
          osmos_fb bn[RN];
          osmos_fa a_mat[RM];
          if (g + 1 < G) {
            const uint64_t gn_off = g_base + (uint64_t) (g + 1) * kFrag;
#pragma unroll
            for (int j = 0; j < RN; j++) bn[j] = load_b_gather(xb0[j], xb1[j], gn_off);
          }
#pragma unroll
          for (int i = 0; i < RM; i++) {
#if defined(__HIP__)
            if constexpr (kSwiz) {
              const int lr = (wr * RM + i) * kTile + (lane & 15);
              const int gs = (s * G + g) ^ (lr & (kEffG - 1));
              a_mat[i] = *(const osmos_h16*) (lds_g + lr * RL + gs * 16);
            } else
#endif
            {
              a_mat[i] = osmos_load_a_lds(lds_g + (wr * RM + i) * kTile * RL + s * SL + g * kTile, RL);
            }
          }
#pragma unroll
          for (int j = 0; j < RN; j++)
            if (live[j])
#pragma unroll
              for (int i = 0; i < RM; i++) acc_g[i][j] = osmos_mma(a_mat[i], bc[j], acc_g[i][j]);
#pragma unroll
          for (int i = 0; i < RM; i++) {
#if defined(__HIP__)
            if constexpr (kSwiz) {
              const int lr = (wr * RM + i) * kTile + (lane & 15);
              const int gs = (s * G + g) ^ (lr & (kEffG - 1));
              a_mat[i] = *(const osmos_h16*) (lds_u + lr * RL + gs * 16);
            } else
#endif
            {
              a_mat[i] = osmos_load_a_lds(lds_u + (wr * RM + i) * kTile * RL + s * SL + g * kTile, RL);
            }
          }
#pragma unroll
          for (int j = 0; j < RN; j++)
            if (live[j])
#pragma unroll
              for (int i = 0; i < RM; i++) acc_u[i][j] = osmos_mma(a_mat[i], bc[j], acc_u[i][j]);
          if (g + 1 < G)
#pragma unroll
            for (int j = 0; j < RN; j++) bc[j] = bn[j];
        }
      }
    if (!more_p) {
#pragma unroll
      for (int i = 0; i < RM; i++)
#pragma unroll
        for (int j = 0; j < RN; j++) {
          if (p == 0) run_g[i][j] = acc_g[i][j], run_u[i][j] = acc_u[i][j];
          else
#pragma unroll
            for (int e = 0; e < 8; e++) run_g[i][j][e] += acc_g[i][j][e], run_u[i][j][e] += acc_u[i][j][e];
          acc_g[i][j] = f8{}, acc_u[i][j] = f8{};
        }
    }
    if (!next) break;
    if constexpr (kDbl) {
      if constexpr (kSplitGU) {
        if constexpr (kRawSplit) {
          h8 v[RUNS][NR];
          decode_raw_m(nns, rvg, v);
          put_w(lds2[cur ^ 1][side_m], nns, v);
        } else {
          put_w(lds2[cur ^ 1][side_m], nns, vg_p);
        }
      } else if constexpr (kRawSplit) {
        h8 v[RUNS][NR];
        decode_raw_m(nns, rvg, v);
        put_w(lds2[cur ^ 1][0], nns, v);
        decode_raw_m(nns, rvu, v);
        put_w(lds2[cur ^ 1][1], nns, v);
      } else if constexpr (osmos_cuda) {
        h8 v[RUNS][NR];
        decode_w(wg, np, nq, nns, v);
        put_w(lds2[cur ^ 1][0], nns, v);
        decode_w(wu, np, nq, nns, v);
        put_w(lds2[cur ^ 1][1], nns, v);
      } else {
        put_w(lds2[cur ^ 1][0], nns, vg_p);
        put_w(lds2[cur ^ 1][1], nns, vu_p);
      }
      __syncthreads();
      cur ^= 1;
    } else if constexpr (kRawPipe1) {
      h8 v[RUNS][NR];
      decode_raw_m(nns, rvg, v);
      __syncthreads();
      put_w(lds2[0][0], nns, v);
      decode_raw_m(nns, rvu, v);
      put_w(lds2[0][1], nns, v);
      __syncthreads();
    } else {
      __syncthreads();
    }
    p = np, q = nq, ns = nns;
  }
  const uint32_t n16 = (n + kTile - 1) / kTile * kTile;
  // Transpose each 16x16 _Float16 tile through lds2 and emit a single coalesced 512-byte burst (uint4 per lane)
  // directly into xe16 when slot0 is tile-aligned and xe16 is 16B-aligned; else the scalar store (the same bits).
  constexpr int kHStride = kTile + 2;  // 36 bytes = 9 banks (gcd(9,32)=1 -> 0 bank conflicts on 2B writes)
  static_assert(8 * kTile * kHStride * sizeof(_Float16) <= sizeof(lds2), "lds2 fits per-wave 16x18 f16 tile");
  const bool fast_store = ((slot0 & 15u) == 0u) && (((uintptr_t) xe16 & 15u) == 0u);
  if (fast_store) __syncthreads();
  _Float16 (*hepi)[kHStride] = (_Float16 (*)[kHStride]) ((uint8_t*) lds2 + wave * kTile * kHStride * sizeof(_Float16));
  bool over = false;
#pragma unroll
  for (int j = 0; j < RN; j++) {
    const uint32_t t_tile = c0 + (wc * RN + j) * kTile;
    if (t_tile >= n16) continue;
    constexpr int kNCol = osmos_cuda ? 4 : 1;
    float sc_c[kNCol], scu_c[kNCol];
#pragma unroll
    for (int ci = 0; ci < kNCol; ci++) {
      const int ac = osmos_cuda ? ((ci >> 1) * 8 + 2 * (lane & 3) + (ci & 1)) : (lane & 15);
      const uint32_t tc = t_tile + (uint32_t) ac;
      sc_c[ci] = (tc < n && scale) ? scale[place0 + tc] : 1.0f;
      scu_c[ci] = (INK2 && tc < n) ? su_scale[place0 + tc] : 1.0f;
    }
#pragma unroll
    for (int i = 0; i < RM; i++) {
      const uint32_t r0 = row0 + (wr * RM + i) * kTile;
      if (r0 >= rows) continue;
#pragma unroll
      for (int e = 0; e < 8; e++) {
        const int ac = osmos_acc_col(e), ar = osmos_acc_row(e);
        const int ci = osmos_cuda ? ((e >> 2) * 2 + (e & 1)) : 0;
        const uint32_t t = t_tile + (uint32_t) ac;
        const uint32_t r = r0 + (uint32_t) ar;
        float val = 0.0f;
        if (t < n) {
          const float gv = slabs < (uint32_t) W ? run_g[i][j][e] + 0.0f : run_g[i][j][e];
          const float uv = slabs < (uint32_t) W ? run_u[i][j][e] + 0.0f : run_u[i][j][e];
          if constexpr (INK2) {
            const float g_s = gv * sc_c[ci], u_s = uv * scu_c[ci];
            val = lim * tanhf(g_s / lim) * (1.0f / (1.0f + expf(-g_s))) * (ucap * tanhf(u_s / ucap));
            osmos_keep(val);
          } else {
            const float vv = swiglu_clamped(gv, uv, lim);
            val = scale ? vv * sc_c[ci] : vv;
            osmos_keep(val);
          }
          over |= !(fabsf(val) <= kF16Max);
        }
        if (fast_store)
          hepi[ac][ar] = (_Float16) val;
        else if (t < n16)
          xe16[x16_at(slot0 + t, r, rows)] = (_Float16) val;
      }
      if (fast_store) {
        osmos_wave_barrier();
        const int tk = lane >> 1, c_off = (lane & 1) * 8;
        const uint32_t* p4 = (const uint32_t*) &hepi[tk][c_off];
        *(uint4*) (xe16 + x16_at(slot0 + t_tile, r0, rows) + (uint64_t) lane * 8u) = uint4{p4[0], p4[1], p4[2], p4[3]};
        osmos_wave_barrier();
      }
    }
  }
  if (over) atomicOr(overflow, 1);
}

// Fused up + clamped_relu2 * scale into tiled xe16 (Mistral 5 MoE, reading compact MALL-resident x16 via gidx).
template <quant::Type T, class S, int CT>
__global__ __launch_bounds__(kWave* S::kWaves) void group_crelu2_kernel(
    const uint8_t* const* __restrict__ wut, const int32_t* __restrict__ cnt, uint32_t rows, uint32_t cols,
    const _Float16* __restrict__ x16, const uint32_t* __restrict__ xoff, const int32_t* __restrict__ gidx,
    const float* __restrict__ scale, const uint32_t* __restrict__ yoff, float clamp_scale, float inv_clamp,
    _Float16* __restrict__ xe16, int32_t* __restrict__ overflow) {
  constexpr int SL = S::kSlab, G = SL / kTile, W = S::kWaves;
  constexpr int kPartHalves = W * 8 * kWave * 2;
  constexpr int kLds = (CT == 1 && kRegAShape<T, S>) ? kPartHalves
                                                   : (S::kLdsHalves > kPartHalves ? S::kLdsHalves : kPartHalves);
  __shared__ __attribute__((aligned(32))) _Float16 lds_all[kLds];
  const uint32_t m = blockIdx.y, c0 = blockIdx.z * kTile * CT;
  const int32_t cm = cnt[m];
  if (cm <= 0 || c0 >= (uint32_t) cm) return;
  const uint32_t n = (uint32_t) cm;
  const uint32_t row0 = blockIdx.x * kTile;
  const uint32_t slot0 = xoff[m] / cols, place0 = yoff[m] / rows;
  const uint8_t* wu = wut[m];
  const int lane = threadIdx.x % kWave, wave = threadIdx.x / kWave;
  const int tiles = (int) ((n - c0 + kTile - 1) / kTile) < CT ? (int) ((n - c0 + kTile - 1) / kTile) : CT;
  const int32_t* gm = gidx + slot0;
  const _Float16 *xb0[CT], *xb1[CT];
#pragma unroll
  for (int ct = 0; ct < CT; ct++) init_b_gather(x16, gm, c0 + (uint32_t) ct * kTile, n, cols, xb0[ct], xb1[ct]);
  f8 acc[CT] = {};
#if defined(__HIP__)
  if constexpr (CT == 1 && kRegAShape<T, S>) {
    const int half = lane / kTile, col = lane % kTile;
    for (uint32_t k0 = wave * SL; k0 < cols; k0 += W * SL) {
      osmos_fb bx[G];
      for (int g = 0; g < G; g++) bx[g] = load_b_gather(xb0[0], xb1[0], (uint64_t) (k0 / kTile + g) * kFrag);
      h16 a[G];
#pragma unroll
      for (int g = 0; g < G; g++) {
        const uint32_t k = k0 / quant::kChunk + 2 * g + half;
        int kk;
        const h8 mine = quant::decode_h<T>(quant::at<T>(wu, row0 + col, cols, k, &kk), kk),
                 theirs = lane_other_half(mine);
        for (int j = 0; j < quant::kChunk; j++)
          a[g][j] = half ? theirs[j] : mine[j], a[g][quant::kChunk + j] = half ? mine[j] : theirs[j];
      }
      for (int g = 0; g < G; g++) acc[0] = osmos_mma(a[g], bx[g], acc[0]);
    }
  } else
#endif
  {
    _Float16* lds = lds_all + wave * kTile * S::kRowLds;
    constexpr int CPR = SL / quant::kChunk, NR = run_chunks<T, CPR, S::kLane>();
    for (uint32_t k0 = wave * SL; k0 < cols; k0 += W * SL) {
#pragma unroll
      for (int i = 0; i < S::kLane / NR; i++) {
        const int d = lane + kWave * i, r = d / (CPR / NR), c = (d % (CPR / NR)) * NR;
        int kk;
        h8 hv[NR];
        quant::decode_hn<T, NR>(quant::at<T>(wu, row0 + r, cols, k0 / quant::kChunk + c, &kk), kk, hv);
#pragma unroll
        for (int u = 0; u < NR; u++) *(h8*) (lds + r * S::kRowLds + (c + u) * quant::kChunk) = hv[u];
      }
      osmos_wave_barrier();
      osmos_fa a[G];
#pragma unroll
      for (int g = 0; g < G; g++) a[g] = osmos_load_a_lds(lds + g * kTile, S::kRowLds);
      osmos_wave_barrier();
#pragma unroll
      for (int ct = 0; ct < CT; ct++)
        if (CT == 1 || ct < tiles) {
          osmos_fb bx[G];
#pragma unroll
          for (int g = 0; g < G; g++) bx[g] = load_b_gather(xb0[ct], xb1[ct], (uint64_t) (k0 / kTile + g) * kFrag);
#pragma unroll
          for (int g = 0; g < G; g++) acc[ct] = osmos_mma(a[g], bx[g], acc[ct]);
        }
    }
  }
  float* part = (float*) lds_all;
  const uint32_t n16 = (n + kTile - 1) / kTile * kTile;
  bool over = false;
#pragma unroll
  for (int ct = 0; ct < CT; ct++) {
    if (CT > 1 && ct >= tiles) break;
    __syncthreads();
#pragma unroll
    for (int j = 0; j < 8; j++) part[(wave * 8 + j) * kWave + lane] = acc[ct][j];
    __syncthreads();
    for (int j = wave; j < 8; j += W) {
      const uint32_t t = c0 + ct * kTile + osmos_acc_col(j);
      const uint32_t r = row0 + osmos_acc_row(j);
      if (t < n16) {
        float val = 0.0f;
        if (t < n) {
          float su = part[j * kWave + lane];
          for (int v = 1; v < W; v++) su += part[(v * 8 + j) * kWave + lane];
          val = m5act::clamped_relu2(su, clamp_scale, inv_clamp);
          if (scale) val *= scale[place0 + t];
          over |= !(fabsf(val) <= kF16Max);
          osmos_keep(val);
        }
        xe16[x16_at(slot0 + t, r, rows)] = (_Float16) val;
      }
    }
  }
  if (over) atomicOr(overflow, 1);
}

template <quant::Type T, class S, int RM, int RN, int WR, int WC, bool ONE_BUF = false>
__global__ osmos_launch_256_2 void group_gemm_crelu2_kernel(
    const uint8_t* const* __restrict__ wut, const int32_t* __restrict__ cnt, uint32_t rows, uint32_t cols,
    const _Float16* __restrict__ x16a, const uint32_t* __restrict__ xoff, const int32_t* __restrict__ gidx,
    const float* __restrict__ scale, const uint32_t* __restrict__ yoff, float clamp_scale, float inv_clamp,
    _Float16* __restrict__ xe16, int32_t* __restrict__ overflow) {
  static_assert(WR * WC * kWave == 256, "8 waves");
  constexpr int SL = S::kSlab, G = SL / kTile, W = S::kWaves, BM = kTile * RM * WR, BN = kTile * RN * WC;
  constexpr int SP = stage_slabs<S>();
  constexpr bool kSwiz = !osmos_cuda && SP == 1 && SL >= 64;
  static_assert(!kSwiz || (G & (G - 1)) == 0, "swizzle requires power-of-2 G");
  constexpr int RL = kSwiz ? SL : SP * SL + kPad, CPR = SL / quant::kChunk, CH = BM * CPR / 256;
  static_assert((BM * CPR) % 256 == 0, "a slab's chunks whole");
  __shared__ __attribute__((aligned(32))) _Float16 lds2[ONE_BUF ? 1 : 2][BM * RL];
#if defined(__CUDACC__)
  const uint32_t lin_yz = blockIdx.z * gridDim.y + blockIdx.y;
  const uint32_t m = gridDim.z > 1u ? lin_yz / gridDim.z : blockIdx.y;
  const uint32_t bz = gridDim.z > 1u ? lin_yz % gridDim.z : 0u;
#else
  const uint32_t m = blockIdx.y, bz = blockIdx.z;
#endif
  const int32_t cm = cnt[m];
  if (cm <= 0) return;
  const uint32_t n = (uint32_t) cm;
  const uint32_t row0 = blockIdx.x * BM, c0 = bz * BN;
  if (row0 >= rows || c0 >= n) return;
  const uint8_t* w = wut[m];
  const uint32_t slot0 = xoff[m] / cols, place0 = yoff[m] / rows;
  const int wave = threadIdx.x / kWave, lane = threadIdx.x & 31;
  const int wr = wave / WC, wc = wave % WC;
  const int32_t* gm = gidx + slot0;
  const _Float16 *xb0[RN], *xb1[RN];
  bool live[RN];
#pragma unroll
  for (int j = 0; j < RN; j++) {
    const uint32_t t0 = c0 + (wc * RN + j) * kTile;
    live[j] = t0 < n;
    init_b_gather(x16a, gm, t0, n, cols, xb0[j], xb1[j]);
  }
  f8 run[RM][RN], acc[RM][RN];
  const uint32_t slabs = cols / SL;
  const int nparts = slabs < (uint32_t) W ? (int) slabs : W;
  auto in_part = [&](int p) { return (int) ((slabs - (uint32_t) p + W - 1) / W); };
  constexpr int NR = !kRuns<T> ? 1 : CPR % 4 == 0 && (BM * SP * CPR / 4) % 256 == 0 && T != quant::kQ4_K ? 4
                    : CPR % 2 == 0 && (BM * SP * CPR / 2) % 256 == 0 ? 2 : 1;
  constexpr int RUNS = BM * SP * CPR / NR / 256;
  constexpr bool kRawSplit = (NR > 1) && (ONE_BUF ? quant::RawRun<T, NR>::kSplitOneBuf : quant::RawRun<T, NR>::kSplit);
  auto load_raw_runs = [&](int p, int q, int ns, quant::RawRun<T, NR>* out) osmos_cuda_inline {
#pragma unroll
    for (int c = 0; c < RUNS; c++) {
      const int u = threadIdx.x + 256 * c, r = u / (SP * CPR / NR), e = u % (SP * CPR / NR), i = e / (CPR / NR);
      const int ck = (e % (CPR / NR)) * NR;
      if (i < ns) {
        const uint32_t k0 = ((uint32_t) p + (uint32_t) (q + i) * W) * SL;
        const uint32_t row = row0 + r < rows ? row0 + r : rows - 1;
        int kk;
        out[c].load(quant::at<T>(w, row, cols, k0 / quant::kChunk + ck, &kk), kk);
      }
    }
  };
  auto decode_raw_runs = [&](int ns, const quant::RawRun<T, NR>* in, h8 (*out)[NR]) osmos_cuda_inline {
#pragma unroll
    for (int c = 0; c < RUNS; c++) {
      const int u = threadIdx.x + 256 * c, e = u % (SP * CPR / NR), i = e / (CPR / NR);
      if (i < ns) in[c].decode(out[c]);
    }
  };
  auto decode_runs = [&](int p, int q, int ns, h8 (*out)[NR]) osmos_cuda_inline {
#pragma unroll
    for (int c = 0; c < RUNS; c++) {
      const int u = threadIdx.x + 256 * c, r = u / (SP * CPR / NR), e = u % (SP * CPR / NR), i = e / (CPR / NR);
      const int ck = (e % (CPR / NR)) * NR;
      if (i < ns) {
        const uint32_t k0 = ((uint32_t) p + (uint32_t) (q + i) * W) * SL;
        const uint32_t row = row0 + r < rows ? row0 + r : rows - 1;
        int kk;
        quant::decode_hn<T, NR>(quant::at<T>(w, row, cols, k0 / quant::kChunk + ck, &kk), kk, out[c]);
      }
    }
  };
  auto put_runs = [&](_Float16* buf, int ns, h8 (*v)[NR]) osmos_cuda_inline {
#pragma unroll
    for (int c = 0; c < RUNS; c++) {
      const int u = threadIdx.x + 256 * c, r = u / (SP * CPR / NR), e = u % (SP * CPR / NR), i = e / (CPR / NR);
      const int ck = (e % (CPR / NR)) * NR;
      if (i < ns)
        for (int x = 0; x < NR; x++) {
          if constexpr (kSwiz) {
            const int g_tile = ((ck + x) >> 1) ^ (r & (G - 1));
            const int sub = (ck + x) & 1;
            *(h8*) (buf + r * RL + g_tile * 16 + sub * 8) = v[c][x];
          } else {
            *(h8*) (buf + r * RL + i * SL + (ck + x) * quant::kChunk) = v[c][x];
          }
        }
    }
  };
  auto decode = [&](int p, int q, int ns, h8 (*out)[CH]) osmos_cuda_inline {
#pragma unroll
    for (int i = 0; i < SP; i++)
      if (i < ns) {
        const uint32_t k0 = ((uint32_t) p + (uint32_t) (q + i) * W) * SL;
#pragma unroll
        for (int c = 0; c < CH; c++) {
          const int d = threadIdx.x + 256 * c, r = d / CPR, ck = d % CPR;
          const uint32_t row = row0 + r < rows ? row0 + r : rows - 1;
          int kk;
          out[i][c] = quant::decode_h<T>(quant::at<T>(w, row, cols, k0 / quant::kChunk + ck, &kk), kk);
        }
      }
  };
  auto put = [&](_Float16* buf, int ns, h8 (*v)[CH]) osmos_cuda_inline {
#pragma unroll
    for (int i = 0; i < SP; i++)
      if (i < ns)
#pragma unroll
        for (int c = 0; c < CH; c++) {
          const int d = threadIdx.x + 256 * c, r = d / CPR, ck = d % CPR;
          if constexpr (kSwiz) {
            const int g_tile = (ck >> 1) ^ (r & (G - 1));
            const int sub = ck & 1;
            *(h8*) (buf + r * RL + g_tile * 16 + sub * 8) = v[i][c];
          } else {
            *(h8*) (buf + r * RL + i * SL + ck * quant::kChunk) = v[i][c];
          }
        }
  };
#pragma unroll
  for (int i = 0; i < RM; i++)
#pragma unroll
    for (int j = 0; j < RN; j++) acc[i][j] = f8{};
  int p = 0, q = 0, ns = in_part(0) < SP ? in_part(0) : SP, cur = 0;
  if constexpr (kRawSplit) {
    quant::RawRun<T, NR> rv[RUNS];
    load_raw_runs(p, q, ns, rv);
    h8 v[RUNS][NR];
    decode_raw_runs(ns, rv, v);
    put_runs(lds2[0], ns, v);
  } else if constexpr (NR > 1) {
    h8 v[RUNS][NR];
    decode_runs(p, q, ns, v);
    put_runs(lds2[0], ns, v);
  } else {
    h8 v[SP][CH];
    decode(p, q, ns, v);
    put(lds2[0], ns, v);
  }
  __syncthreads();
  for (;;) {
    const bool more_p = q + ns < in_part(p);
    const int np = more_p ? p : p + 1, nq = more_p ? q + ns : 0;
    const bool next = np < nparts;
    const int left = next ? in_part(np) - nq : 0, nns = left < SP ? left : SP;
    quant::RawRun<T, NR> rv[kRawSplit ? RUNS : 1];
    h8 v[(NR > 1 && !kRawSplit) ? RUNS : (NR > 1 ? 1 : SP)][(NR > 1 && !kRawSplit) ? NR : (NR > 1 ? 1 : CH)];
    if (next) {
      if constexpr (kRawSplit) load_raw_runs(np, nq, nns, rv);
      else if constexpr (NR > 1) decode_runs(np, nq, nns, v);
      else decode(np, nq, nns, v);
    }
    const _Float16* lds = lds2[ONE_BUF ? 0 : cur];
#pragma unroll
    for (int i = 0; i < SP; i++)
      if (i < ns) {
        const uint32_t k0 = ((uint32_t) p + (uint32_t) (q + i) * W) * SL;
        const uint64_t g_base = (uint64_t) (k0 / kTile) * kFrag;
        osmos_fb bc[RN];
#pragma unroll
        for (int j = 0; j < RN; j++) bc[j] = load_b_gather(xb0[j], xb1[j], g_base);
#pragma unroll
        for (int g = 0; g < G; g++) {
          osmos_fa a[RM];
          osmos_fb bn[RN];
#pragma unroll
          for (int r = 0; r < RM; r++) {
#if defined(__HIP__)
            if constexpr (kSwiz) {
              const int lr = (wr * RM + r) * kTile + (lane & 15);
              const int gs = g ^ (lr & (G - 1));
              a[r] = *(const osmos_h16*) (lds + lr * RL + gs * 16);
            } else
#endif
            {
              a[r] = osmos_load_a_lds(lds + (wr * RM + r) * kTile * RL + i * SL + g * kTile, RL);
            }
          }
          if (g + 1 < G) {
            const uint64_t gn_off = g_base + (uint64_t) (g + 1) * kFrag;
#pragma unroll
            for (int j = 0; j < RN; j++) bn[j] = load_b_gather(xb0[j], xb1[j], gn_off);
          }
#pragma unroll
          for (int j = 0; j < RN; j++)
            if (live[j])
#pragma unroll
              for (int r = 0; r < RM; r++) acc[r][j] = osmos_mma(a[r], bc[j], acc[r][j]);
          if (g + 1 < G)
#pragma unroll
            for (int j = 0; j < RN; j++) bc[j] = bn[j];
        }
      }
    if (!more_p) {
#pragma unroll
      for (int i = 0; i < RM; i++)
#pragma unroll
        for (int j = 0; j < RN; j++) {
          if (p == 0) run[i][j] = acc[i][j];
          else
#pragma unroll
            for (int e = 0; e < 8; e++) run[i][j][e] += acc[i][j][e];
          acc[i][j] = f8{};
        }
    }
    if (!next) break;
    if constexpr (kRawSplit) {
      h8 vr[RUNS][NR];
      decode_raw_runs(nns, rv, vr);
      if constexpr (ONE_BUF) __syncthreads();
      put_runs(lds2[ONE_BUF ? 0 : (cur ^ 1)], nns, vr);
    } else {
      if constexpr (ONE_BUF) __syncthreads();
      if constexpr (NR > 1) put_runs(lds2[ONE_BUF ? 0 : (cur ^ 1)], nns, v);
      else put(lds2[ONE_BUF ? 0 : (cur ^ 1)], nns, v);
    }
    __syncthreads();
    if constexpr (!ONE_BUF) cur ^= 1;
    p = np, q = nq, ns = nns;
  }
  const uint32_t n16 = (n + kTile - 1) / kTile * kTile;
  constexpr int kHStride = kTile + 2;
  static_assert(8 * kTile * kHStride * sizeof(_Float16) <= sizeof(lds2), "lds2 fits per-wave 16x18 f16 tile");
  const bool fast_store = ((slot0 & 15u) == 0u) && (((uintptr_t) xe16 & 15u) == 0u);
  if (fast_store) __syncthreads();
  _Float16 (*hepi)[kHStride] = (_Float16 (*)[kHStride]) ((uint8_t*) lds2 + wave * kTile * kHStride * sizeof(_Float16));
  bool over = false;
#pragma unroll
  for (int j = 0; j < RN; j++) {
    const uint32_t t_tile = c0 + (wc * RN + j) * kTile;
    if (t_tile >= n16) continue;
    constexpr int kNCol = osmos_cuda ? 4 : 1;
    float sc_c[kNCol];
#pragma unroll
    for (int ci = 0; ci < kNCol; ci++) {
      const int ac = osmos_cuda ? ((ci >> 1) * 8 + 2 * (lane & 3) + (ci & 1)) : (lane & 15);
      const uint32_t tc = t_tile + (uint32_t) ac;
      sc_c[ci] = (tc < n && scale) ? scale[place0 + tc] : 1.0f;
    }
#pragma unroll
    for (int i = 0; i < RM; i++) {
      const uint32_t r0 = row0 + (wr * RM + i) * kTile;
      if (r0 >= rows) continue;
#pragma unroll
      for (int e = 0; e < 8; e++) {
        const int ac = osmos_acc_col(e), ar = osmos_acc_row(e);
        const int ci = osmos_cuda ? ((e >> 2) * 2 + (e & 1)) : 0;
        const uint32_t t = t_tile + (uint32_t) ac;
        const uint32_t r = r0 + (uint32_t) ar;
        float val = 0.0f;
        if (t < n) {
          const float uv = slabs < (uint32_t) W ? run[i][j][e] + 0.0f : run[i][j][e];
          val = m5act::clamped_relu2(uv, clamp_scale, inv_clamp);
          if (scale) val *= sc_c[ci];
          over |= !(fabsf(val) <= kF16Max);
          osmos_keep(val);
        }
        if (fast_store)
          hepi[ac][ar] = (_Float16) val;
        else if (t < n16)
          xe16[x16_at(slot0 + t, r, rows)] = (_Float16) val;
      }
      if (fast_store) {
        osmos_wave_barrier();
        const int tk = lane >> 1, c_off = (lane & 1) * 8;
        const uint32_t* p4 = (const uint32_t*) &hepi[tk][c_off];
        *(uint4*) (xe16 + x16_at(slot0 + t_tile, r0, rows) + (uint64_t) lane * 8u) = uint4{p4[0], p4[1], p4[2], p4[3]};
        osmos_wave_barrier();
      }
    }
  }
  if (over) atomicOr(overflow, 1);
}

}  // namespace mm
