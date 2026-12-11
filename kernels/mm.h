// the matmul for the quantized weights, every step's however many tokens (1 .. 16): a wave a tile of 16 rows x 16
// tokens, K in steps of 16 - the rows' 16 weights at that step decoded to f16 (quant.h's decode_h), one WMMA
// (f32 <- f16, 16 x 16 x 16) accumulating against the tokens' f16 activations. a column's results are the same bits
// whatever the other columns hold, so a token's are whatever it is batched with.
#pragma once
#include <type_traits>

#include "port.h"
#include "block.h"
#include "quant.h"

namespace mm {

constexpr int kTile = 16;
constexpr int kWave = 32;

typedef _Float16 h16 __attribute__((ext_vector_type(16)));
using quant::h8;
typedef float f8 __attribute__((ext_vector_type(8)));

constexpr int kPad = 8;  // f16s past a row in LDS: rows 2 banks apart, so the reads do not collide

// a type's tile: SL values a slab, W waves a block (K split W ways), U chunks in flight a lane - the decode's latency
// is what a single token's matmul waits on, and LDS bounds the waves that hide it, so each type takes the slab and
// waves that fit it (mm.hip's table)
template <int SL, int W, int U>
struct Shape {
  static constexpr int kSlab = SL, kWaves = W, kUnroll = U;
  static constexpr int kRowLds = SL + kPad;
  static constexpr int kChunks = kTile * SL / quant::kChunk;  // a slab's 8-value chunks
  static constexpr int kLane = kChunks / kWave;               // a lane's of them
  static_assert(kLane % U == 0, "a lane's chunks a whole number of U");
  static constexpr int kSlabHalves = W * kTile * kRowLds, kPartHalves = W * 8 * kWave * 2;
  static constexpr int kLdsHalves = kSlabHalves > kPartHalves ? kSlabHalves : kPartHalves;
};

// the activations' layout (x16): tiled as WMMA reads them - token t's column c at (t / 16) 16 xts + (c / 16) 256 +
// (t % 16) 16 + c % 16, xts the row's length: a wave's fragment (16 tokens x 16 columns) 512 contiguous bytes, so a
// load touches 4 lines, not 16 (a token's row each)
constexpr int kFrag = kTile * kTile;
__host__ __device__ inline uint64_t x16_at(uint32_t t, uint32_t c, uint32_t xts) {
  return (uint64_t) (t / kTile) * kTile * xts + (c / kTile) * kFrag + (t % kTile) * kTile + c % kTile;
}

// a value into the tiled x16 as mm_x16 puts it: f16, nearest; past f16's range (or NaN) the overflow flag set - every
// kernel that writes an x16 (mm_x16's own, and the ops that write theirs beside their F32 output) through this
constexpr float kF16Max = 65504.0f;
__device__ inline void x16_put(_Float16* x16, uint32_t t, uint32_t c, uint32_t xts, float v, int32_t* overflow) {
  if (!(fabsf(v) <= kF16Max)) atomicOr(overflow, 1);
  x16[x16_at(t, c, xts)] = (_Float16) v;
}

// the tiles' x double-buffered (each tile's fragments loaded under the one before's WMMAs) for a slab of few
// fragments: a tile's G fragments are 8 G VGPRs, so a second set is cheap at G 2 and ruinous at 8. the order of the
// sums is the same either way: the same bits
template <int G, int CT>
constexpr bool kPipe = CT > 1 && G <= 2;

// one column tile (a decode's 1-16 tokens): each lane decodes its row of WMMA's A operand itself (lane l: row l % 16;
// lanes 0-15 a step's even chunk, 16-31 its odd, the halves traded across the lane halves), no LDS between the
// decode and the WMMA - the same f16 in the same places, so the same sums. the types where it beat the slab through
// LDS; Q6_K's short rows (64-value slabs) and the rest keep the LDS's
template <quant::Type T>
constexpr bool kRegA = !osmos_cuda && (T == quant::kQ5_K || T == quant::kQ5_KR || T == quant::kQ6_K || T == quant::kQ8_0 ||
                       T == quant::kIQ4_NL || T == quant::kIQ4_XS || T == quant::kQ4_K || T == quant::kQ5_1);
template <quant::Type T, class S>
constexpr bool kRegAShape = kRegA<T> && !(T == quant::kQ6_K && S::kSlab < 128);
__device__ inline h8 lane_other_half(h8 v) {  // lane l ^ 16's 8 halves
  typedef uint32_t u4 __attribute__((ext_vector_type(4)));
  const u4 w = __builtin_bit_cast(u4, v);
  u4 o;
  for (int i = 0; i < 4; i++) o[i] = (uint32_t) __shfl_xor((int) w[i], kTile, kWave);
  return __builtin_bit_cast(h8, o);
}

// a block's 16-row tile (row0 ..) x CT tiles of 16 token columns, tokens c0 .. c0 + 16 CT (the tiled x16 above, xts
// its row length) into y (token t's row r at y[t * ys + r], the first n tokens). K split over the block's waves: wave
// w the slabs w, w + W, ... - each decoded as the matvec decodes (lanes along a row: the loads coalesced) into the
// wave's LDS as f16 once, read in WMMA's layout (lane l: row l % 16) a step of 16 at a time; then a column tile at a
// time its steps' x loaded together and its WMMAs in step order. the waves' tiles summed in w's order, through the
// same LDS. the split is the shape's and a column's sums are its own: a token's bits are the same whatever the batch,
// its place in it, or CT
// an epilogue's: y = silu(y scale) - q4x_scale_silu's expression - and its f16 into x16 (cols wide), for the next
// matmul (the mixers' down, then up: one launch fewer a mixer)
struct Silu {
  float scale;
  _Float16* x16;
  int32_t* overflow;
  uint32_t cols;
  bool plain;  // no silu: y as the tile stores it and its f16 (mm_run_x16: mm_run then mm_x16's bytes)
};

// the chunks a lane decodes together (quant::decode_hn, a group's scales or codes once) for the kRuns types: RUN_MAX of
// a group where a slab's row (CPR chunks) and a lane's share (CH) hold whole runs of it, else 2, else 1 (the prompt
// gemm's own choice: group_gemm_kernel's NR)
#ifndef RUN_MAX
#define RUN_MAX 4
#endif
template <quant::Type T>
constexpr bool kRuns = T == quant::kQ4_K || T == quant::kQ5_K || T == quant::kIQ3_XXS || T == quant::kIQ3_S ||
                       T == quant::kIQ2_S || T == quant::kIQ2_XXS || T == quant::kIQ2_XS || T == quant::kIQ4_NL ||
                       T == quant::kIQ4_XS || T == quant::kFP8_128 || T == quant::kQ8_0;
template <quant::Type T, int CPR, int CH>
constexpr int run_chunks() {
  return !kRuns<T> ? 1 : CPR % RUN_MAX == 0 && CH % RUN_MAX == 0 ? RUN_MAX : CPR % 2 == 0 && CH % 2 == 0 ? 2 : 1;
}

// the store tile ends with (y's row r of token t); an epilogue's own instead: take(ct, j, t, s) for each of the
// sums - its tile ct, its rows 2 j + half, token t (t >= n among them: the epilogue's to skip) - by the thread
// of wave j % waves (a thread's own j every call, so it may keep state for them)
struct StoreY {
  float scale = 1.0f;  // y's sums times it (a tensor's own scale, NVFP4's: the multiply a separate pass's, its bits)
};
template <quant::Type T, class S, int CT, bool E = false, class Take = StoreY>
__device__ __attribute__((always_inline)) inline void tile(const uint8_t* __restrict__ w, uint32_t row0,
                                                           uint32_t cols, const _Float16* __restrict__ x16,
                                                           uint32_t xts, uint32_t c0, uint32_t n,
                                                           float* __restrict__ y, uint32_t ys, _Float16* lds_all,
                                                           Silu ep = {}, Take take = {}) {
  constexpr int SL = S::kSlab, G = SL / kTile;
  // an epilogue with work of its own (the silu, a take): each wave its share of the sums' rows (wave v: rows j = v,
  // v + waves ..), not wave 0 all eight while the others wait - every sum the same waves' parts in the same order
  constexpr bool kSpread = E || !__is_same(Take, StoreY);
  const int lane = threadIdx.x % kWave, wave = threadIdx.x / kWave, half = lane / kTile, col = lane % kTile;
  _Float16* lds = lds_all + wave * kTile * S::kRowLds;
  const int tiles = (int) ((n - c0 + kTile - 1) / kTile) < CT ? (int) ((n - c0 + kTile - 1) / kTile) : CT;
  const _Float16* xb[CT];  // each tile's fragments: a step kFrag on (the lane's column osmos_load_b's)
  for (int ct = 0; ct < CT; ct++) xb[ct] = x16 + x16_at(c0 + ct * kTile, 0, xts);
  f8 acc[CT] = {};
  if constexpr (!osmos_cuda && CT == 1 && T == quant::kNVFP4 && SL == quant::Block<T>::values) {
    // NVFP4 at one tile: a slab one block a row - a lane its row's 36 bytes whole (9 words, lanes l and l + 16 the
    // same), the next slab's in flight under this one's WMMAs, both of a step's chunks decoded where they are
    // (quant::nvfp4_h: decode_h's bits) - A's f16 in kRegA's places, the same sums. a chunk's loads apart (decode_h:
    // a byte and two words each) waited at every step
    constexpr int NW = quant::Block<T>::bytes / 4;
    static_assert(quant::Block<T>::bytes % 4 == 0, "a block whole words");
    uint32_t cw[NW], nw[NW];
    auto fetch = [&](uint32_t k0, uint32_t* v) {
      int kk;
      const uint32_t* b = (const uint32_t*) quant::at<T>(w, row0 + col, cols, k0 / quant::kChunk, &kk);
#pragma unroll
      for (int i = 0; i < NW; i++) v[i] = b[i];
    };
    // long rows' waves in step (a barrier without the fence a slab step in kLockstep: the loads in flight across it) -
    // a line's 3.5 blocks are 3 or 4 waves', and drifting apart over a long row a line is evicted before its last
    // wave reads it. shorter rows lose more to the barriers than they gain: past kLockstepSlabs alone in step
    constexpr uint32_t kLockstep = 4, kLockstepSlabs = 16;
    const uint32_t slabs = cols / SL;
    // the loop compiled twice: a runtime barrier's branch in the one loop slows the others
    auto run = [&](auto in_step) {
      uint32_t k0 = wave * SL, it = 0;
      if (k0 < cols) fetch(k0, cw);
      for (; k0 < cols; k0 += S::kWaves * SL, it++) {
        const uint32_t k1 = k0 + S::kWaves * SL;
        if constexpr (decltype(in_step)::value)
          if (it % kLockstep == 0) osmos_s_barrier();
        if (k1 < cols) fetch(k1, nw);
        osmos_fb bx[G];
        for (int g = 0; g < G; g++) bx[g] = osmos_load_b(xb[0] + (uint64_t) (k0 / kTile + g) * kFrag);
#pragma unroll
        for (int g = 0; g < G; g++) {
          const uint32_t sb = cw[0] >> (8 * g) & 0xFF, q0 = cw[1 + 2 * g], q1 = cw[2 + 2 * g];
          const h8 lo = quant::nvfp4_h(quant::Nvfp4Raw{sb, q0, q1, 2 * g}),
                   hi = quant::nvfp4_h(quant::Nvfp4Raw{sb, q0, q1, 2 * g + 1});
          h16 a;
          for (int j = 0; j < quant::kChunk; j++) a[j] = lo[j], a[quant::kChunk + j] = hi[j];
          acc[0] = osmos_mma(a, bx[g], acc[0]);
        }
        for (int i = 0; i < NW; i++) cw[i] = nw[i];
      }
    };
    if (slabs % S::kWaves == 0 && slabs / S::kWaves > kLockstepSlabs)
      run(std::true_type{});
    else
      run(std::false_type{});
  } else if constexpr (CT == 1 && kRegAShape<T, S>) {  // the A operand straight from the decode (kRegA)
    for (uint32_t k0 = wave * SL; k0 < cols; k0 += S::kWaves * SL) {
      h16 a[G];
      osmos_fb bx[G];
#pragma unroll
      for (int g = 0; g < G; g++) {
        const uint32_t k = k0 / quant::kChunk + 2 * g + half;  // this lane's chunk of the step: the even, or the odd
        int kk;
        const uint8_t* p = quant::at<T>(w, row0 + col, cols, k, &kk);
        const h8 mine = quant::decode_h<T>(p, kk), theirs = lane_other_half(mine);
        for (int j = 0; j < quant::kChunk; j++)
          a[g][j] = half ? theirs[j] : mine[j], a[g][quant::kChunk + j] = half ? mine[j] : theirs[j];
      }
      for (int g = 0; g < G; g++) bx[g] = osmos_load_b(xb[0] + (uint64_t) (k0 / kTile + g) * kFrag);
      for (int g = 0; g < G; g++) acc[0] = osmos_mma(a[g], bx[g], acc[0]);
    }
  } else
  for (uint32_t k0 = wave * SL; k0 < cols; k0 += S::kWaves * SL) {
    constexpr int CPR = SL / quant::kChunk, NR = run_chunks<T, CPR, S::kLane>();
    if constexpr (NR > 1) {  // a lane NR of a row's chunks a run (decode_hn: a group's scales once), U chunks in flight
      static_assert(S::kUnroll % NR == 0 || NR % S::kUnroll == 0, "runs whole in the unroll");
      constexpr int RU = S::kUnroll > NR ? S::kUnroll / NR : 1;
#pragma unroll 1
      for (int i0 = 0; i0 < S::kLane / NR; i0 += RU) {
#pragma unroll
        for (int i = i0; i < i0 + RU; i++) {
          const int d = lane + kWave * i, r = d / (CPR / NR), c = (d % (CPR / NR)) * NR;
          int kk;
          h8 hv[NR];
          quant::decode_hn<T, NR>(quant::at<T>(w, row0 + r, cols, k0 / quant::kChunk + c, &kk), kk, hv);
          for (int u = 0; u < NR; u++) *(h8*) (lds + r * S::kRowLds + (c + u) * quant::kChunk) = hv[u];
        }
      }
    } else
#pragma unroll 1
    for (int i0 = 0; i0 < S::kLane; i0 += S::kUnroll) {
#pragma unroll
      for (int i = i0; i < i0 + S::kUnroll; i++) {
        const int d = lane + kWave * i, r = d / (SL / quant::kChunk), c = d % (SL / quant::kChunk);
        const uint32_t k = k0 / quant::kChunk + c;  // the chunk of the row
        int kk;
        const h8 hv = quant::decode_h<T>(quant::at<T>(w, row0 + r, cols, k, &kk), kk);
        *(h8*) (lds + r * S::kRowLds + c * quant::kChunk) = hv;  // 16 bytes, aligned: kRowLds * 2 a multiple of 16
      }
    }
    osmos_wave_barrier();  // the wave's LDS in order: its writes, then its reads
    if constexpr (CT == 1 && (T == quant::kBF16R || T == quant::kFP8_128)) {
      // Stream one 16x16 fragment at a time at CT==1: cuts ~100 VGPRs (a[G]+bx[G]) for higher wave occupancy while
      // running the exact same osmos_mma chain in g = 0..G-1 order (0-ULP identical)
#pragma unroll
      for (int g = 0; g < G; g++) {
        const osmos_fa ag = osmos_load_a(lds + g * kTile, S::kRowLds);
        const osmos_fb bg = osmos_load_b(xb[0] + (uint64_t) (k0 / kTile + g) * kFrag);
        acc[0] = osmos_mma(ag, bg, acc[0]);
      }
      osmos_wave_barrier();
    } else {
      osmos_fa a[G];
      for (int g = 0; g < G; g++) a[g] = osmos_load_a(lds + g * kTile, S::kRowLds);
      osmos_wave_barrier();
      if (kPipe<G, CT> && tiles == CT) {  // every tile real: the next tile's x loaded under this one's WMMAs
        osmos_fb bc[G], bn[G];
        for (int g = 0; g < G; g++) bc[g] = osmos_load_b(xb[0] + (uint64_t) (k0 / kTile + g) * kFrag);
#pragma unroll
        for (int ct = 0; ct < CT; ct++) {
          if (ct + 1 < CT)
            for (int g = 0; g < G; g++) bn[g] = osmos_load_b(xb[ct + 1] + (uint64_t) (k0 / kTile + g) * kFrag);
          for (int g = 0; g < G; g++) acc[ct] = osmos_mma(a[g], bc[g], acc[ct]);
          if (ct + 1 < CT)
            for (int g = 0; g < G; g++) bc[g] = bn[g];
        }
      } else
#pragma unroll
        for (int ct = 0; ct < CT; ct++)
          if (CT == 1 || ct < tiles) {  // the whole wave: past the tokens, nothing
            osmos_fb bx[G];
            for (int g = 0; g < G; g++) bx[g] = osmos_load_b(xb[ct] + (uint64_t) (k0 / kTile + g) * kFrag);
            for (int g = 0; g < G; g++) acc[ct] = osmos_mma(a[g], bx[g], acc[ct]);
          }
    }
  }
  float* part = (float*) lds_all;
#pragma unroll
  for (int ct = 0; ct < CT; ct++) {
    if (CT > 1 && ct >= tiles) break;  // the block's: every wave the same tiles
    __syncthreads();  // the LDS free: the slabs done, or the tile before summed
    for (int j = 0; j < 8; j++) part[(wave * 8 + j) * kWave + lane] = acc[ct][j];
    __syncthreads();
    if (CT == 1 && wave != 0 && !kSpread) return;
    if (wave == 0 || kSpread) {
      for (int j = kSpread ? wave : 0; j < 8; j += kSpread ? S::kWaves : 1) {
        const uint32_t t = c0 + ct * kTile + osmos_acc_col(j);
        float s = part[j * kWave + lane];
        for (int v = 1; v < S::kWaves; v++) s += part[(v * 8 + j) * kWave + lane];
        if constexpr (E) {
          if (!ep.plain) {
            const float u = s * ep.scale;
            s = silu(u);
          }
          if (t < n) x16_put(ep.x16, t, row0 + osmos_acc_row(j), ep.cols, s * take.scale, ep.overflow);
          else if (ep.plain) ep.x16[x16_at(t, row0 + osmos_acc_row(j), ep.cols)] = (_Float16) 0.0f;  // mm_x16's tile
                                                                                                 // past n: zero
        }
        if constexpr (__is_same(Take, StoreY)) {
          if (t < n) y[(uint64_t) t * ys + row0 + osmos_acc_row(j)] = s * take.scale;
        } else {
          take(ct, j, t, s);
        }
      }
    }
  }
}

// a prompt's GEMM (cols >= the shape's W slabs, many tokens): a block BM = 16 RM WR rows x BN = 16 RN WC tokens, its
// 256 threads' waves WR x WC, wave (wr, wc) the RM x RN 16 x 16 tiles at rows 16 RM wr .., tokens 16 RN wc ... each
// slab (BM rows x SL values of K) decoded once into LDS by the block - every wave's A - and each wave's x fragments
// its own; two slabs' LDS, the next decoded under this one's WMMAs, a barrier a slab. the order is tile's: partition p (tile's wave p) its slabs p, p + W, ... each in its 16-value steps, one
// WMMA chain a 16 x 16 tile from zero; the partitions in turn, a running sum (run = p 0's, then run += p's) - tile's
// part[0] + part[1] + ... - so a token's bits are tile's, whatever the batch
template <quant::Type T, class S, int RM, int RN, int WR, int WC>
__global__ __launch_bounds__(256) void gemm_kernel(const uint8_t* __restrict__ w0, const uint8_t* __restrict__ w1,
                                                    uint32_t rows0, uint32_t rows1, uint32_t cols,
                                                    const _Float16* __restrict__ x16, uint32_t n,
                                                    float* __restrict__ y0, float* __restrict__ y1, uint32_t ys0,
                                                    uint32_t ys1, float sc0, float sc1) {
  static_assert(WR * WC * kWave == 256, "8 waves");
  constexpr int SL = S::kSlab, G = SL / kTile, W = S::kWaves, BM = kTile * RM * WR, BN = kTile * RN * WC;
  constexpr int RL = SL + kPad, CPR = SL / quant::kChunk, CH = BM * CPR / 256;  // a thread's chunks a slab
  static_assert((BM * CPR) % 256 == 0, "a slab's chunks whole");
  __shared__ __attribute__((aligned(32))) _Float16 lds2[2][BM * RL];
  const uint8_t* w = blockIdx.y ? w1 : w0;
  const uint32_t rows = blockIdx.y ? rows1 : rows0, ys = blockIdx.y ? ys1 : ys0;
  float* y = blockIdx.y ? y1 : y0;
  const float sc = blockIdx.y ? sc1 : sc0;
  const uint32_t row0 = blockIdx.x * BM, c0 = blockIdx.z * BN;
  if (row0 >= rows) return;  // the whole block
  const int wave = threadIdx.x / kWave;
  const int wr = wave / WC, wc = wave % WC;
  const _Float16* xb[RN];
  bool live[RN];
  for (int j = 0; j < RN; j++) {
    const uint32_t t0 = c0 + (wc * RN + j) * kTile;
    // a tile past the tokens loads the block's first (c0 < n: the grid's) - its WMMA skipped (live), its rows never
    // past the x16's round16(n) (not the block's 256 tokens: the buffer is sized to the step)
    live[j] = t0 < n, xb[j] = x16 + x16_at(t0 < n ? t0 : c0, 0, cols);
  }
  f8 run[RM][RN], acc[RM][RN];
  const uint32_t slabs = cols / SL;
  const int nparts = slabs < (uint32_t) W ? (int) slabs : W;  // (slabs < W: waves nparts..W-1 add +0 in tile)
  constexpr int NR = (T == quant::kQ8_0 && CPR % 4 == 0 && (BM * CPR / 4) % 256 == 0) ? 4 : 1;
  constexpr int RUNS = BM * CPR / NR / 256;
  auto decode_runs = [&](uint32_t k0, h8 (*out)[NR]) {
#pragma unroll
    for (int c = 0; c < RUNS; c++) {
      const int u = threadIdx.x + 256 * c, r = u / (CPR / NR), ck = (u % (CPR / NR)) * NR;
      const uint32_t row = row0 + r < rows ? row0 + r : rows - 1;
      int kk;
      quant::decode_hn<T, NR>(quant::at<T>(w, row, cols, k0 / quant::kChunk + ck, &kk), kk, out[c]);
    }
  };
  auto put_runs = [&](_Float16* buf, h8 (*v)[NR]) {
#pragma unroll
    for (int c = 0; c < RUNS; c++) {
      const int u = threadIdx.x + 256 * c, r = u / (CPR / NR), ck = (u % (CPR / NR)) * NR;
#pragma unroll
      for (int x = 0; x < NR; x++) *(h8*) (buf + r * RL + (ck + x) * quant::kChunk) = v[c][x];
    }
  };
  auto decode = [&](uint32_t k0, h8* out) {
#pragma unroll
    for (int c = 0; c < CH; c++) {
      const int d = threadIdx.x + 256 * c, r = d / CPR, ck = d % CPR;
      const uint32_t row = row0 + r < rows ? row0 + r : rows - 1;
      int kk;
      out[c] = quant::decode_h<T>(quant::at<T>(w, row, cols, k0 / quant::kChunk + ck, &kk), kk);
    }
  };
  auto put = [&](_Float16* buf, const h8* v) {
#pragma unroll
    for (int c = 0; c < CH; c++) {
      const int d = threadIdx.x + 256 * c, r = d / CPR, ck = d % CPR;
      *(h8*) (buf + r * RL + ck * quant::kChunk) = v[c];
    }
  };
  for (int i = 0; i < RM; i++)
    for (int j = 0; j < RN; j++) acc[i][j] = f8{};
  if constexpr (NR > 1) {
    h8 v[RUNS][NR];
    decode_runs(0, v);
    put_runs(lds2[0], v);
  } else {
    h8 v[CH];
    decode(0, v);
    put(lds2[0], v);
  }
  __syncthreads();
  int p = 0, cur = 0;
  uint32_t sl = 0;
  for (;;) {
    const uint32_t k0 = sl * SL;
    // the slab after this one in the order: the partition's next, else the next partition's first
    const bool more_p = sl + W < slabs;
    const int np = more_p ? p : p + 1;
    const uint32_t nsl = more_p ? sl + W : (uint32_t) np;
    const bool next = np < nparts;
    h8 v_run[NR > 1 ? RUNS : 1][NR > 1 ? NR : 1];
    h8 v_one[NR > 1 ? 1 : CH];
    if (next) {
      if constexpr (NR > 1) decode_runs(nsl * SL, v_run);
      else decode(nsl * SL, v_one);
    }
    const _Float16* lds = lds2[cur];
#pragma unroll
    for (int g = 0; g < G; g++) {
      osmos_fa a[RM];
      osmos_fb b[RN];
      for (int i = 0; i < RM; i++) a[i] = osmos_load_a(lds + (wr * RM + i) * kTile * RL + g * kTile, RL);
      for (int j = 0; j < RN; j++) b[j] = osmos_load_b(xb[j] + (uint64_t) (k0 / kTile + g) * kFrag);
      for (int j = 0; j < RN; j++)
        if (live[j])
          for (int i = 0; i < RM; i++) acc[i][j] = osmos_mma(a[i], b[j], acc[i][j]);
    }
    if (!more_p) {  // the partition's sum done: into the running sum, the next from zero
      for (int i = 0; i < RM; i++)
        for (int j = 0; j < RN; j++) {
          if (p == 0) run[i][j] = acc[i][j];
          else
            for (int e = 0; e < 8; e++) run[i][j][e] += acc[i][j][e];
          acc[i][j] = f8{};
        }
    }
    if (!next) break;
    if constexpr (NR > 1) put_runs(lds2[cur ^ 1], v_run);
    else put(lds2[cur ^ 1], v_one);  // the other buffer: read last before the barrier ending the slab before
    __syncthreads();
    cur ^= 1, p = np, sl = nsl;
  }
  for (int j = 0; j < RN; j++)
    for (int i = 0; i < RM; i++) {
      const uint32_t r = row0 + (wr * RM + i) * kTile;
      if (r >= rows) continue;
      for (int e = 0; e < 8; e++) {
        const uint32_t t = c0 + (wc * RN + j) * kTile + osmos_acc_col(e);
        if (t < n) {
          const float v = slabs < (uint32_t) W ? run[i][j][e] + 0.0f : run[i][j][e];
          y[(uint64_t) t * ys + r + osmos_acc_row(e)] = v * sc;
        }
      }
    }
}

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
    osmos_fa a[RM][G];
    for (int rm = 0; rm < RM; rm++)
      for (int g = 0; g < G; g++) a[rm][g] = osmos_load_a(lds + rm * kTile * S::kRowLds + g * kTile, S::kRowLds);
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
  if (c0 >= (uint32_t) cnt[m]) return;  // a block past its matrix's tokens: nothing
  tile_rm<T, S, CT, RM, PIPE>(w[m], blockIdx.x * kTile * RM, cols, x16 + (xoff ? xoff[m] : 0u), xts, c0, (uint32_t) cnt[m], y + yoff[m],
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

template <quant::Type T, class S, int RM, int RN, int WR, int WC, bool ONE_BUF = false>
__global__ __launch_bounds__(256) void group_gemm_kernel(const uint8_t* const* __restrict__ wt, const int32_t* __restrict__ cnt,
                                                          uint32_t rows, uint32_t cols, const _Float16* __restrict__ x16a,
                                                          const uint32_t* __restrict__ xoff, uint32_t xts,
                                                          float* __restrict__ ya, const uint32_t* __restrict__ yoff,
                                                          uint32_t ys) {
  static_assert(WR * WC * kWave == 256, "8 waves");
  constexpr int SL = S::kSlab, G = SL / kTile, W = S::kWaves, BM = kTile * RM * WR, BN = kTile * RN * WC;
  constexpr int SP = stage_slabs<S>();
  constexpr int RL = SP * SL + kPad, CPR = SL / quant::kChunk, CH = BM * CPR / 256;  // a thread's chunks a slab
  static_assert((BM * CPR) % 256 == 0, "a slab's chunks whole");
  __shared__ __attribute__((aligned(32))) _Float16 lds2[ONE_BUF ? 1 : 2][BM * RL];
  const uint32_t m = blockIdx.y, n = (uint32_t) cnt[m];
  const uint8_t* w = wt[m];
  const _Float16* x16 = x16a + (xoff ? xoff[m] : 0u);
  float* y = ya + yoff[m];
  const uint32_t row0 = blockIdx.x * BM, c0 = blockIdx.z * BN;
  if (row0 >= rows || c0 >= n) return;  // the whole block: past the matrix's rows or its tokens
  const int wave = threadIdx.x / kWave;
  const int wr = wave / WC, wc = wave % WC;
  const _Float16* xb[RN];
  bool live[RN];
  for (int j = 0; j < RN; j++) {
    const uint32_t t0 = c0 + (wc * RN + j) * kTile;
    live[j] = t0 < n, xb[j] = x16 + x16_at(t0 < n ? t0 : c0, 0, xts);  // (a dead tile the block's first: as gemm's)
  }
  f8 run[RM][RN], acc[RM][RN];
  const uint32_t slabs = cols / SL;
  const int nparts = slabs < (uint32_t) W ? (int) slabs : W;  // (slabs < W: waves nparts..W-1 add +0 in tile)
  auto in_part = [&](int p) { return (int) ((slabs - (uint32_t) p + W - 1) / W); };  // partition p's slabs
  // a stage: partition p's slabs q .. q + ns - 1 (slab p + i W)
  // Q4_K: a thread NR chunks of one row's slab (quant::decode_hn, the group's scales once) - the stage's same chunks
  constexpr int NR = !kRuns<T> ? 1 : CPR % 4 == 0 && (BM * SP * CPR / 4) % 256 == 0 && T != quant::kQ4_K ? 4
                    : CPR % 2 == 0 && (BM * SP * CPR / 2) % 256 == 0 ? 2 : 1;
  constexpr int RUNS = BM * SP * CPR / NR / 256;  // a thread's runs a stage
  auto decode_runs = [&](int p, int q, int ns, h8 (*out)[NR]) {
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
  auto put_runs = [&](_Float16* buf, int ns, h8 (*v)[NR]) {
#pragma unroll
    for (int c = 0; c < RUNS; c++) {
      const int u = threadIdx.x + 256 * c, r = u / (SP * CPR / NR), e = u % (SP * CPR / NR), i = e / (CPR / NR);
      const int ck = (e % (CPR / NR)) * NR;
      if (i < ns)
        for (int x = 0; x < NR; x++) *(h8*) (buf + r * RL + i * SL + (ck + x) * quant::kChunk) = v[c][x];
    }
  };
  auto decode = [&](int p, int q, int ns, h8 (*out)[CH]) {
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
  auto put = [&](_Float16* buf, int ns, h8 (*v)[CH]) {
#pragma unroll
    for (int i = 0; i < SP; i++)
      if (i < ns)
#pragma unroll
        for (int c = 0; c < CH; c++) {
          const int d = threadIdx.x + 256 * c, r = d / CPR, ck = d % CPR;
          *(h8*) (buf + r * RL + i * SL + ck * quant::kChunk) = v[i][c];
        }
  };
  for (int i = 0; i < RM; i++)
    for (int j = 0; j < RN; j++) acc[i][j] = f8{};
  int p = 0, q = 0, ns = in_part(0) < SP ? in_part(0) : SP, cur = 0;
  if constexpr (NR > 1) {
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
    h8 v[NR > 1 ? RUNS : SP][NR > 1 ? NR : CH];
    if (next) {
      if constexpr (NR > 1) decode_runs(np, nq, nns, v);
      else decode(np, nq, nns, v);
    }
    const _Float16* lds = lds2[ONE_BUF ? 0 : cur];
#pragma unroll
    for (int i = 0; i < SP; i++)
      if (i < ns) {
        const uint32_t k0 = ((uint32_t) p + (uint32_t) (q + i) * W) * SL;
#pragma unroll
        for (int g = 0; g < G; g++) {
          osmos_fa a[RM];
          osmos_fb b[RN];
          for (int r = 0; r < RM; r++) a[r] = osmos_load_a(lds + (wr * RM + r) * kTile * RL + i * SL + g * kTile, RL);
          for (int j = 0; j < RN; j++) b[j] = osmos_load_b(xb[j] + (uint64_t) (k0 / kTile + g) * kFrag);
          for (int j = 0; j < RN; j++)
            if (live[j])
              for (int r = 0; r < RM; r++) acc[r][j] = osmos_mma(a[r], b[j], acc[r][j]);
        }
      }
    if (!more_p) {  // the partition's sum done: into the running sum, the next from zero
      for (int i = 0; i < RM; i++)
        for (int j = 0; j < RN; j++) {
          if (p == 0) run[i][j] = acc[i][j];
          else
            for (int e = 0; e < 8; e++) run[i][j][e] += acc[i][j][e];
          acc[i][j] = f8{};
        }
    }
    if (!next) break;
    if constexpr (ONE_BUF) __syncthreads();  // single-buffered: wait for WMMAs to finish reading lds2[0] before refill
    if constexpr (NR > 1) put_runs(lds2[ONE_BUF ? 0 : (cur ^ 1)], nns, v);  // the other buffer: read last before the barrier ending
    else put(lds2[ONE_BUF ? 0 : (cur ^ 1)], nns, v);                         // the stage before
    __syncthreads();
    if constexpr (!ONE_BUF) cur ^= 1;
    p = np, q = nq, ns = nns;
  }
  for (int j = 0; j < RN; j++)
    for (int i = 0; i < RM; i++) {
      const uint32_t r = row0 + (wr * RM + i) * kTile;
      if (r >= rows) continue;
      for (int e = 0; e < 8; e++) {
        const uint32_t t = c0 + (wc * RN + j) * kTile + osmos_acc_col(e);
        if (t < n) y[(uint64_t) t * ys + r + osmos_acc_row(e)] = slabs < (uint32_t) W ? run[i][j][e] + 0.0f : run[i][j][e];
      }
    }
}

// one matrix, or two of one type on the same x16 (blockIdx.y the matrix: a pair's blocks in one launch - the shared
// expert's gate and up, q_a and kv), each tile as alone; the grid's rows the larger's, a block past its matrix's
// rows nothing
template <quant::Type T, class S, int CT>
__global__ __launch_bounds__(kWave* S::kWaves) void kernel(const uint8_t* __restrict__ w0,
                                                            const uint8_t* __restrict__ w1, uint32_t rows0,
                                                            uint32_t rows1, uint32_t cols,
                                                            const _Float16* __restrict__ x16, uint32_t n,
                                                            float* __restrict__ y0, float* __restrict__ y1,
                                                            uint32_t ys0, uint32_t ys1, float sc0, float sc1) {
  __shared__ __attribute__((aligned(32))) _Float16 lds[S::kLdsHalves];
  const uint32_t row0 = blockIdx.x * kTile;
  if (row0 >= (blockIdx.y ? rows1 : rows0)) return;  // the whole block
  tile<T, S, CT>(blockIdx.y ? w1 : w0, row0, cols, x16, cols, blockIdx.z * kTile * CT, n, blockIdx.y ? y1 : y0,
                 blockIdx.y ? ys1 : ys0, lds, Silu{}, StoreY{blockIdx.y ? sc1 : sc0});
}

// a batch's matrices (mm_batch): one type and cols, each its own x16 - blockIdx.y the part, each tile as alone
constexpr int kBatch = 8;
struct Parts {
  const uint8_t* w[kBatch];
  const _Float16* x16[kBatch];
  float* y[kBatch];
  uint32_t rows[kBatch], ys[kBatch], tile_end[kBatch];
};
template <quant::Type T, class S, int CT>
__global__ __launch_bounds__(kWave* S::kWaves) void batch_kernel(Parts p, uint32_t count, uint32_t cols, uint32_t n) {
  __shared__ __attribute__((aligned(32))) _Float16 lds[S::kLdsHalves];
  const uint32_t ti = blockIdx.x;
  uint32_t b = 0;
  while (b + 1 < count && ti >= p.tile_end[b]) b++;
  const uint32_t row0 = (ti - (b ? p.tile_end[b - 1] : 0)) * kTile;
  tile<T, S, CT>(p.w[b], row0, cols, p.x16[b], cols, blockIdx.z * kTile * CT, n, p.y[b], p.ys[b], lds, Silu{},
                 StoreY{});
}

// one matrix with the silu epilogue (mm_run_silu)
template <quant::Type T, class S, int CT>
__global__ __launch_bounds__(kWave* S::kWaves) void kernel_silu(const uint8_t* __restrict__ w, uint32_t rows,
                                                                 uint32_t cols, const _Float16* __restrict__ x16,
                                                                 uint32_t n, float* __restrict__ y, uint32_t ys,
                                                                 Silu ep) {
  __shared__ __attribute__((aligned(32))) _Float16 lds[S::kLdsHalves];
  const uint32_t row0 = blockIdx.x * kTile;
  if (row0 >= rows) return;
  tile<T, S, CT, true>(w, row0, cols, x16, cols, blockIdx.z * kTile * CT, n, y, ys, lds, ep);
}

// the hyper-connection mixer's up with q4x_hc_gated_mean's mean as its epilogue: up's rows hc streams of dim, a
// block one 16-row tile of each stream in turn (tile's own sums, the same bits as mm_run's), each wave keeping its rows'
// sum += xn sigmoid(up) in stream order - the gated mean's expression and order - then out = sum / hc and its f16 for
// the next matmul; up's own F32 (hc dim a token) never written nor read back
struct GatedMean {
  const float* xn;  // [token][hc][dim]
  float* out;       // [token][dim]
  _Float16* x16;    // out's f16 (dim wide, its tokens from row0), or nullptr
  int32_t* overflow;
  uint32_t row0, hc, dim;
};
template <quant::Type T, class S, int CT>
__global__ __launch_bounds__(kWave* S::kWaves) void kernel_gated_mean(const uint8_t* __restrict__ w, uint32_t cols,
                                                                      const _Float16* __restrict__ x16, uint32_t n,
                                                                      GatedMean gm) {
  __shared__ __attribute__((aligned(32))) _Float16 lds[S::kLdsHalves];
  const uint32_t d0 = blockIdx.x * kTile, c0 = blockIdx.z * kTile * CT;

  float sum[CT][8] = {};
  for (uint32_t s = 0; s < gm.hc; s++) {
    tile<T, S, CT, false>(w, s * gm.dim + d0, cols, x16, cols, c0, n, nullptr, 0, lds, {},
                          [&](int ct, int j, uint32_t t, float g) {
                            if (t < n)
                              sum[ct][j] += gm.xn[((uint64_t) t * gm.hc + s) * gm.dim + d0 + osmos_acc_row(j)] * sigmoid(g);
                          });
    __syncthreads();  // wave 0 done with the sums' LDS before the next stream's slabs
  }
#pragma unroll
  for (int ct = 0; ct < CT; ct++)
    for (int j = threadIdx.x / kWave; j < 8; j += S::kWaves) {  // the rows this wave took (tile's kSpread)
      const uint32_t t = c0 + ct * kTile + osmos_acc_col(j), d = d0 + osmos_acc_row(j);
      if (t >= n) continue;
      const float v = sum[ct][j] / (float) gm.hc;
      gm.out[(uint64_t) t * gm.dim + d] = v;
      if (gm.x16) x16_put(gm.x16, gm.row0 + t, d, gm.dim, v, gm.overflow);
    }
}

// prompt-sized GEMM for the hyper-connection mixer's up + gated mean: gemm_kernel's exact partition schedule per
// stream, accumulating sum += xn * sigmoid(up) in stream order without materializing up's F32 output (0-ULP identical
// to mm_run + q4x_hc_gated_mean)
template <quant::Type T, class S, int RM, int RN, int WR, int WC>
__global__ __launch_bounds__(256) void gemm_gated_mean_kernel(const uint8_t* __restrict__ w, uint32_t cols,
                                                              const _Float16* __restrict__ x16, uint32_t n,
                                                              GatedMean gm) {
  static_assert(WR * WC * kWave == 256, "8 waves");
  constexpr int SL = S::kSlab, G = SL / kTile, W = S::kWaves, BM = kTile * RM * WR, BN = kTile * RN * WC;
  constexpr int RL = SL + kPad, CPR = SL / quant::kChunk, CH = BM * CPR / 256;
  static_assert((BM * CPR) % 256 == 0, "a slab's chunks whole");
  __shared__ __attribute__((aligned(32))) _Float16 lds2[2][BM * RL];
  const uint32_t d0 = blockIdx.x * BM, c0 = blockIdx.z * BN;
  if (d0 >= gm.dim) return;
  const int wave = threadIdx.x / kWave;
  const int wr = wave / WC, wc = wave % WC;
  const _Float16* xb[RN];
  bool live[RN];
  for (int j = 0; j < RN; j++) {
    const uint32_t t0 = c0 + (wc * RN + j) * kTile;
    live[j] = t0 < n, xb[j] = x16 + x16_at(t0 < n ? t0 : c0, 0, cols);
  }
  const uint32_t slabs = cols / SL;
  const int nparts = slabs < (uint32_t) W ? (int) slabs : W;  // (slabs < W: waves nparts..W-1 add +0 in tile)
  f8 sum[RM][RN];
  for (int i = 0; i < RM; i++)
    for (int j = 0; j < RN; j++) sum[i][j] = f8{};
  auto put = [&](_Float16* buf, const h8* v) {
#pragma unroll
    for (int c = 0; c < CH; c++) {
      const int d = threadIdx.x + 256 * c, r = d / CPR, ck = d % CPR;
      *(h8*) (buf + r * RL + ck * quant::kChunk) = v[c];
    }
  };
  for (uint32_t s = 0; s < gm.hc; s++) {
    const uint32_t row0 = s * gm.dim + d0, row_end = (s + 1) * gm.dim;
    auto decode = [&](uint32_t k0, h8* out) {
#pragma unroll
      for (int c = 0; c < CH; c++) {
        const int d = threadIdx.x + 256 * c, r = d / CPR, ck = d % CPR;
        const uint32_t row = row0 + r < row_end ? row0 + r : row_end - 1;
        int kk;
        out[c] = quant::decode_h<T>(quant::at<T>(w, row, cols, k0 / quant::kChunk + ck, &kk), kk);
      }
    };
    f8 run[RM][RN], acc[RM][RN];
    for (int i = 0; i < RM; i++)
      for (int j = 0; j < RN; j++) acc[i][j] = f8{};
    {
      h8 v[CH];
      decode(0, v);
      put(lds2[0], v);
    }
    __syncthreads();
    int p = 0, cur = 0;
    uint32_t sl = 0;
    for (;;) {
      const uint32_t k0 = sl * SL;
      const bool more_p = sl + W < slabs;
      const int np = more_p ? p : p + 1;
      const uint32_t nsl = more_p ? sl + W : (uint32_t) np;
      const bool next = np < nparts;
      h8 v[CH];
      if (next) decode(nsl * SL, v);
      const _Float16* lds = lds2[cur];
#pragma unroll
      for (int g = 0; g < G; g++) {
        osmos_fa a[RM];
        osmos_fb b[RN];
        for (int i = 0; i < RM; i++) a[i] = osmos_load_a(lds + (wr * RM + i) * kTile * RL + g * kTile, RL);
        for (int j = 0; j < RN; j++) b[j] = osmos_load_b(xb[j] + (uint64_t) (k0 / kTile + g) * kFrag);
        for (int j = 0; j < RN; j++)
          if (live[j])
            for (int i = 0; i < RM; i++) acc[i][j] = osmos_mma(a[i], b[j], acc[i][j]);
      }
      if (!more_p) {
        for (int i = 0; i < RM; i++)
          for (int j = 0; j < RN; j++) {
            if (p == 0) run[i][j] = acc[i][j];
            else
              for (int e = 0; e < 8; e++) run[i][j][e] += acc[i][j][e];
            acc[i][j] = f8{};
          }
      }
      if (!next) break;
      put(lds2[cur ^ 1], v);
      __syncthreads();
      cur ^= 1, p = np, sl = nsl;
    }
    for (int j = 0; j < RN; j++)
      for (int i = 0; i < RM; i++) {
        const uint32_t d_base = d0 + (wr * RM + i) * kTile;
        if (d_base >= gm.dim) continue;
        for (int e = 0; e < 8; e++) {
          const uint32_t t = c0 + (wc * RN + j) * kTile + osmos_acc_col(e);
          if (t < n) {
            const float g = slabs < (uint32_t) W ? run[i][j][e] + 0.0f : run[i][j][e];
            sum[i][j][e] += gm.xn[((uint64_t) t * gm.hc + s) * gm.dim + d_base + osmos_acc_row(e)] * sigmoid(g);
          }
        }
      }
    if (s + 1 < gm.hc) __syncthreads();  // lds2[0] free for the next stream
  }
  for (int j = 0; j < RN; j++)
    for (int i = 0; i < RM; i++) {
      const uint32_t d_base = d0 + (wr * RM + i) * kTile;
      if (d_base >= gm.dim) continue;
      for (int e = 0; e < 8; e++) {
        const uint32_t t = c0 + (wc * RN + j) * kTile + osmos_acc_col(e);
        const uint32_t d = d_base + osmos_acc_row(e);
        if (t < n) {
          const float v = sum[i][j][e] / (float) gm.hc;
          gm.out[(uint64_t) t * gm.dim + d] = v;
          if (gm.x16) x16_put(gm.x16, gm.row0 + t, d, gm.dim, v, gm.overflow);
        }
      }
    }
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
  __shared__ __attribute__((aligned(32))) _Float16 lds[S::kLdsHalves];
  const uint32_t m = blockIdx.y, c0 = blockIdx.z * kTile * CT;
  if (c0 >= (uint32_t) cnt[m]) return;  // the whole block
  tile<T, S, CT>(w[m], blockIdx.x * kTile, cols, x16 + (xoff ? xoff[m] : 0u), xts, c0, (uint32_t) cnt[m], y + yoff[m],
                 ys, lds);
}

// two same-shape expert roles (gate and up) over the same x16 in one launch (grid.y = 2 * n_mat): doubles active blocks
// at small batch counts and halves launch overhead with identical tiles and 0-ULP identical sums
template <quant::Type T, class S, int CT>
__global__ __launch_bounds__(kWave* S::kWaves) void group_pair_kernel(
    const uint8_t* const* __restrict__ w0, const uint8_t* const* __restrict__ w1, const int32_t* __restrict__ cnt,
    uint32_t n_mat, uint32_t cols, const _Float16* __restrict__ x16, const uint32_t* __restrict__ xoff, uint32_t xts,
    float* __restrict__ y0, float* __restrict__ y1, const uint32_t* __restrict__ yoff, uint32_t ys) {
  __shared__ __attribute__((aligned(32))) _Float16 lds[S::kLdsHalves];
  const bool second = blockIdx.y >= n_mat;
  const uint32_t m = second ? blockIdx.y - n_mat : blockIdx.y, c0 = blockIdx.z * kTile * CT;
  if (c0 >= (uint32_t) cnt[m]) return;
  tile<T, S, CT>((second ? w1 : w0)[m], blockIdx.x * kTile, cols, x16 + (xoff ? xoff[m] : 0u), xts, c0,
                 (uint32_t) cnt[m], (second ? y1 : y0) + yoff[m], ys, lds);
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
    const uint32_t m = t / per, row0 = (t % per) * kTile, n = (uint32_t) cnt[m];
    if (!n) continue;  // an entry of no tokens: its weights never read (a caller's table may hold none: NULL)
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

#if defined(__HIP__)
// Fused gate + up + SwiGLU directly from compact tiled x16 (via gidx) into tiled xe16:
// eliminates mm_x16_rows, eg_g/eg_u DRAM round-trips, and ops_swiglu_x16_rows while keeping exact tile/group_gemm
// K-partition sums and SwiGLU/f16 bits (0-ULP identical).
template <quant::Type T, class S, int CT>
__global__ __launch_bounds__(kWave* S::kWaves) void group_swiglu_kernel(
    const uint8_t* const* __restrict__ wgt, const uint8_t* const* __restrict__ wut, const int32_t* __restrict__ cnt,
    uint32_t rows, uint32_t cols, const _Float16* __restrict__ x16, const uint32_t* __restrict__ xoff,
    const int32_t* __restrict__ gidx, const float* __restrict__ scale, const uint32_t* __restrict__ yoff, float lim,
    _Float16* __restrict__ xe16, int32_t* __restrict__ overflow) {
  constexpr int SL = S::kSlab, G = SL / kTile, W = S::kWaves;
  constexpr int kPartHalves2 = 2 * W * 8 * kWave * 2;
  constexpr int kLds = (CT == 1 && kRegAShape<T, S>) ? kPartHalves2 : (S::kLdsHalves > kPartHalves2 ? S::kLdsHalves : kPartHalves2);
  __shared__ __attribute__((aligned(32))) _Float16 lds_all[kLds];
  const uint32_t m = blockIdx.y, n = (uint32_t) cnt[m], c0 = blockIdx.z * kTile * CT;
  if (c0 >= n) return;
  const uint32_t row0 = blockIdx.x * kTile;
  const uint32_t slot0 = xoff[m] / cols, place0 = yoff[m] / rows;
  const int32_t* gm = gidx + slot0;
  const uint8_t *wg = wgt[m], *wu = wut[m];
  const int lane = threadIdx.x % kWave, wave = threadIdx.x / kWave, half = lane / kTile, col = lane % kTile;
  const int tiles = (int) ((n - c0 + kTile - 1) / kTile) < CT ? (int) ((n - c0 + kTile - 1) / kTile) : CT;
  const _Float16* xb[CT];
  for (int ct = 0; ct < CT; ct++) {
    const uint32_t ti = c0 + ct * kTile + (uint32_t) col;
    const int32_t r = ti < n ? gm[ti] : 0;
    xb[ct] = x16 + x16_at((uint32_t) (r >= 0 ? r : 0), 0, cols);
  }
  f8 acc_g[CT] = {}, acc_u[CT] = {};
  if constexpr (CT == 1 && kRegAShape<T, S>) {
    for (uint32_t k0 = wave * SL; k0 < cols; k0 += W * SL) {
      osmos_fb bx[G];
      for (int g = 0; g < G; g++) bx[g] = *(const osmos_h16*) (xb[0] + (uint64_t) (k0 / kTile + g) * kFrag);
      h16 ag[G], au[G];
#pragma unroll
      for (int g = 0; g < G; g++) {
        const uint32_t k = k0 / quant::kChunk + 2 * g + half;
        int kk;
        const h8 mine = quant::decode_h<T>(quant::at<T>(wg, row0 + col, cols, k, &kk), kk),
                 theirs = lane_other_half(mine);
        for (int j = 0; j < quant::kChunk; j++)
          ag[g][j] = half ? theirs[j] : mine[j], ag[g][quant::kChunk + j] = half ? mine[j] : theirs[j];
      }
      for (int g = 0; g < G; g++) acc_g[0] = osmos_mma(ag[g], bx[g], acc_g[0]);
#pragma unroll
      for (int g = 0; g < G; g++) {
        const uint32_t k = k0 / quant::kChunk + 2 * g + half;
        int kk;
        const h8 mine = quant::decode_h<T>(quant::at<T>(wu, row0 + col, cols, k, &kk), kk),
                 theirs = lane_other_half(mine);
        for (int j = 0; j < quant::kChunk; j++)
          au[g][j] = half ? theirs[j] : mine[j], au[g][quant::kChunk + j] = half ? mine[j] : theirs[j];
      }
      for (int g = 0; g < G; g++) acc_u[0] = osmos_mma(au[g], bx[g], acc_u[0]);
    }
  } else {
    _Float16* lds = lds_all + wave * kTile * S::kRowLds;
    constexpr int CPR = SL / quant::kChunk, NR = run_chunks<T, CPR, S::kLane>();
    auto decode_slab = [&](const uint8_t* w, uint32_t k0, osmos_fa* a) {
#pragma unroll
      for (int i = 0; i < S::kLane / NR; i++) {
        const int d = lane + kWave * i, r = d / (CPR / NR), c = (d % (CPR / NR)) * NR;
        int kk;
        h8 hv[NR];
        quant::decode_hn<T, NR>(quant::at<T>(w, row0 + r, cols, k0 / quant::kChunk + c, &kk), kk, hv);
        for (int u = 0; u < NR; u++) *(h8*) (lds + r * S::kRowLds + (c + u) * quant::kChunk) = hv[u];
      }
      osmos_wave_barrier();
      for (int g = 0; g < G; g++) a[g] = osmos_load_a(lds + g * kTile, S::kRowLds);
      osmos_wave_barrier();
    };
    for (uint32_t k0 = wave * SL; k0 < cols; k0 += W * SL) {
      osmos_fa ag[G], au[G];
      decode_slab(wg, k0, ag);
      decode_slab(wu, k0, au);
#pragma unroll
      for (int ct = 0; ct < CT; ct++)
        if (ct < tiles) {
          osmos_fb bx[G];
          for (int g = 0; g < G; g++) bx[g] = *(const osmos_h16*) (xb[ct] + (uint64_t) (k0 / kTile + g) * kFrag);
          for (int g = 0; g < G; g++) acc_g[ct] = osmos_mma(ag[g], bx[g], acc_g[ct]);
          for (int g = 0; g < G; g++) acc_u[ct] = osmos_mma(au[g], bx[g], acc_u[ct]);
        }
    }
  }
  float* part_g = (float*) lds_all;
  float* part_u = part_g + W * 8 * kWave;
  const uint32_t n16 = (n + kTile - 1) / kTile * kTile;
  bool over = false;
#pragma unroll
  for (int ct = 0; ct < CT; ct++) {
    if (CT > 1 && ct >= tiles) break;
    __syncthreads();
    for (int j = 0; j < 8; j++) {
      part_g[(wave * 8 + j) * kWave + lane] = acc_g[ct][j];
      part_u[(wave * 8 + j) * kWave + lane] = acc_u[ct][j];
    }
    __syncthreads();
    for (int j = wave; j < 8; j += W) {
      const uint32_t t = c0 + ct * kTile + osmos_acc_col(j);
      const uint32_t r = row0 + osmos_acc_row(j);
      if (t < n16) {
        float val = 0.0f;
        if (t < n) {
          float sg = part_g[j * kWave + lane], su = part_u[j * kWave + lane];
          for (int v = 1; v < W; v++) {
            sg += part_g[(v * 8 + j) * kWave + lane];
            su += part_u[(v * 8 + j) * kWave + lane];
          }
          // lim infinite: no clamp at all - silu(g) * u as q4x_swiglu_rows has it, a NaN's bits included
          const bool clamp = lim < __builtin_inff();
          const float g1 = clamp ? fminf(sg, lim) : sg, u1 = clamp ? fminf(fmaxf(su, -lim), lim) : su;
          const float vv = silu(g1) * u1;
          val = scale ? vv * scale[place0 + t] : vv;
          over |= !(fabsf(val) <= kF16Max);
        }
        xe16[x16_at(slot0 + t, r, rows)] = (_Float16) val;
      }
    }
  }
  if (over) atomicOr(overflow, 1);
}

// Prompt-sized fused gate + up + SwiGLU GEMM: holds both gate and up slabs in 32 KB XOR-swizzled LDS so each
// activation fragment b[j] is loaded once from compact x16 via gidx for both WMMAs, then writes xe16 directly.
template <quant::Type T, class S, int RM, int RN, int WR, int WC>
__global__ __launch_bounds__(256) void group_gemm_swiglu_kernel(
    const uint8_t* const* __restrict__ wgt, const uint8_t* const* __restrict__ wut, const int32_t* __restrict__ cnt,
    uint32_t rows, uint32_t cols, const _Float16* __restrict__ x16a, const uint32_t* __restrict__ xoff,
    const int32_t* __restrict__ gidx, const float* __restrict__ scale, const uint32_t* __restrict__ yoff, float lim,
    _Float16* __restrict__ xe16, int32_t* __restrict__ overflow) {
  static_assert(WR * WC * kWave == 256, "8 waves");
  constexpr int SL = S::kSlab, G = SL / kTile, W = S::kWaves, BM = kTile * RM * WR, BN = kTile * RN * WC;
  constexpr int RL = SL, CPR = SL / quant::kChunk, NR = 4, RUNS = BM * CPR / NR / 256;
  static_assert(SL == 128 && (BM * CPR / NR) % 256 == 0, "128-value swizzled slabs");
  __shared__ __attribute__((aligned(32))) _Float16 lds2[2][BM * RL];
  const uint32_t m = blockIdx.y, n = (uint32_t) cnt[m];
  const uint32_t row0 = blockIdx.x * BM, c0 = blockIdx.z * BN;
  if (row0 >= rows || c0 >= n) return;
  const uint8_t *wg = wgt[m], *wu = wut[m];
  const uint32_t slot0 = xoff[m] / cols, place0 = yoff[m] / rows;
  const int32_t* gm = gidx + slot0;
  const int wave = threadIdx.x / kWave, col = threadIdx.x & 15;
  const int wr = wave / WC, wc = wave % WC;
  const _Float16* xb[RN];
  bool live[RN];
  for (int j = 0; j < RN; j++) {
    const uint32_t t0 = c0 + (wc * RN + j) * kTile;
    live[j] = t0 < n;
    const uint32_t ti = t0 + (uint32_t) col;
    const int32_t r = ti < n ? gm[ti] : 0;
    xb[j] = x16a + x16_at((uint32_t) (r >= 0 ? r : 0), 0, cols);
  }
  f8 run_g[RM][RN], acc_g[RM][RN], run_u[RM][RN], acc_u[RM][RN];
  const uint32_t slabs = cols / SL;
  const int nparts = slabs < (uint32_t) W ? (int) slabs : W;
  auto decode_w = [&](const uint8_t* w, uint32_t k0, h8 (*out)[NR]) {
#pragma unroll
    for (int c = 0; c < RUNS; c++) {
      const int u = threadIdx.x + 256 * c, r = u / (CPR / NR), ck = (u % (CPR / NR)) * NR;
      const uint32_t row = row0 + r < rows ? row0 + r : rows - 1;
      int kk;
      quant::decode_hn<T, NR>(quant::at<T>(w, row, cols, k0 / quant::kChunk + ck, &kk), kk, out[c]);
    }
  };
  auto put_w = [&](_Float16* buf, h8 (*v)[NR]) {
#pragma unroll
    for (int c = 0; c < RUNS; c++) {
      const int u = threadIdx.x + 256 * c, r = u / (CPR / NR), ck = (u % (CPR / NR)) * NR;
#pragma unroll
      for (int x = 0; x < NR; x++) {
        const int g_tile = ((ck + x) >> 1) ^ (r & 7);
        const int sub = (ck + x) & 1;
        *(h8*) (buf + r * RL + g_tile * 16 + sub * 8) = v[c][x];
      }
    }
  };
  for (int i = 0; i < RM; i++)
    for (int j = 0; j < RN; j++) acc_g[i][j] = f8{}, acc_u[i][j] = f8{};
  int p = 0;
  uint32_t sl = 0;
  for (;;) {
    const uint32_t k0 = sl * SL;
    h8 vg[RUNS][NR], vu[RUNS][NR];
    decode_w(wg, k0, vg);
    decode_w(wu, k0, vu);
    put_w(lds2[0], vg);
    put_w(lds2[1], vu);
    __syncthreads();
#pragma unroll
    for (int g = 0; g < G; g++) {
      osmos_fb b[RN];
      osmos_fa ag[RM], au[RM];
      for (int j = 0; j < RN; j++) b[j] = *(const osmos_h16*) (xb[j] + (uint64_t) (k0 / kTile + g) * kFrag);
      for (int i = 0; i < RM; i++) {
        const int lr = (wr * RM + i) * kTile + col;
        const int gs = g ^ (lr & 7);
        ag[i] = *(const osmos_h16*) (lds2[0] + lr * RL + gs * 16);
        au[i] = *(const osmos_h16*) (lds2[1] + lr * RL + gs * 16);
      }
      for (int j = 0; j < RN; j++)
        if (live[j]) {
          for (int i = 0; i < RM; i++) acc_g[i][j] = osmos_mma(ag[i], b[j], acc_g[i][j]);
          for (int i = 0; i < RM; i++) acc_u[i][j] = osmos_mma(au[i], b[j], acc_u[i][j]);
        }
    }
    const bool more_p = sl + W < slabs;
    const int np = more_p ? p : p + 1;
    const uint32_t nsl = more_p ? sl + W : (uint32_t) np;
    if (!more_p) {
      for (int i = 0; i < RM; i++)
        for (int j = 0; j < RN; j++) {
          if (p == 0) run_g[i][j] = acc_g[i][j], run_u[i][j] = acc_u[i][j];
          else
            for (int e = 0; e < 8; e++) run_g[i][j][e] += acc_g[i][j][e], run_u[i][j][e] += acc_u[i][j][e];
          acc_g[i][j] = f8{}, acc_u[i][j] = f8{};
        }
    }
    if (np >= nparts) break;
    __syncthreads();
    p = np, sl = nsl;
  }
  const uint32_t n16 = (n + kTile - 1) / kTile * kTile;
  bool over = false;
  for (int j = 0; j < RN; j++) {
    const uint32_t t = c0 + (wc * RN + j) * kTile + (uint32_t) col;
    if (t >= n16) continue;
    const float sc = (t < n && scale) ? scale[place0 + t] : 1.0f;
    for (int i = 0; i < RM; i++) {
      const uint32_t r0 = row0 + (wr * RM + i) * kTile;
      if (r0 >= rows) continue;
#pragma unroll
      for (int e = 0; e < 8; e++) {
        const uint32_t r = r0 + (uint32_t) osmos_acc_row(e);
        float val = 0.0f;
        if (t < n) {
          const float gv = slabs < (uint32_t) W ? run_g[i][j][e] + 0.0f : run_g[i][j][e];
          const float uv = slabs < (uint32_t) W ? run_u[i][j][e] + 0.0f : run_u[i][j][e];
          const bool clamp = lim < __builtin_inff();  // (group_swiglu_kernel's)
          const float g1 = clamp ? fminf(gv, lim) : gv, u1 = clamp ? fminf(fmaxf(uv, -lim), lim) : uv;
          const float vv = silu(g1) * u1;
          val = scale ? vv * sc : vv;
          over |= !(fabsf(val) <= kF16Max);
        }
        xe16[x16_at(slot0 + t, r, rows)] = (_Float16) val;
      }
    }
  }
  if (over) atomicOr(overflow, 1);
}

// group_gemm_kernel's blocks for a pair (gate and up of one type and shape) with mm_group_swiglu's epilogue: each
// weight's stages decoded as group_gemm_kernel decodes them (the same NR, the same stages, double-buffered), both
// slabs' WMMAs on one x fragment - every sum in group_gemm_kernel's order, so mm_group's bits for gate and up alike -
// then silu(g) u (the clamp at a finite lim, as group_swiglu_kernel's) as f16 into xe16's slots. x read as
// group_gemm_swiglu_kernel reads it: through gidx from the tokens' own x16 (a lane its token's row). the shapes
// group_gemm_swiglu_kernel does not take (32- and 64-value slabs: Q4_K, Q5_K, IQ4_XS, IQ4_NL)
template <quant::Type T, class S, int RM, int RN, int WR, int WC>
__global__ __launch_bounds__(256) void group_gemm_pair_swiglu_kernel(
    const uint8_t* const* __restrict__ wgt, const uint8_t* const* __restrict__ wut, const int32_t* __restrict__ cnt,
    uint32_t rows, uint32_t cols, const _Float16* __restrict__ x16a, const uint32_t* __restrict__ xoff,
    const int32_t* __restrict__ gidx, const float* __restrict__ scale, const uint32_t* __restrict__ yoff, float lim,
    _Float16* __restrict__ xe16, int32_t* __restrict__ overflow) {
  static_assert(WR * WC * kWave == 256, "8 waves");
  constexpr int SL = S::kSlab, G = SL / kTile, W = S::kWaves, BM = kTile * RM * WR, BN = kTile * RN * WC;
  constexpr int SP = stage_slabs<S>();
  constexpr int RL = SP * SL + kPad, CPR = SL / quant::kChunk, CH = BM * CPR / 256;
  static_assert((BM * CPR) % 256 == 0, "a slab's chunks whole");
  __shared__ __attribute__((aligned(32))) _Float16 lds_g[2][BM * RL];
  __shared__ __attribute__((aligned(32))) _Float16 lds_u[2][BM * RL];
  const uint32_t m = blockIdx.y, n = (uint32_t) cnt[m];
  const uint32_t row0 = blockIdx.x * BM, c0 = blockIdx.z * BN;
  if (row0 >= rows || c0 >= n) return;
  const uint8_t *wg = wgt[m], *wu = wut[m];
  const uint32_t slot0 = xoff[m] / cols, place0 = yoff[m] / rows;
  const int32_t* gm = gidx + slot0;
  const int wave = threadIdx.x / kWave, col = threadIdx.x & 15;
  const int wr = wave / WC, wc = wave % WC;
  const _Float16* xb[RN];
  bool live[RN];
  for (int j = 0; j < RN; j++) {
    const uint32_t t0 = c0 + (wc * RN + j) * kTile;
    live[j] = t0 < n;
    const uint32_t ti = t0 + (uint32_t) col;
    const int32_t r = ti < n ? gm[ti] : 0;
    xb[j] = x16a + x16_at((uint32_t) (r >= 0 ? r : 0), 0, cols);
  }
  f8 run_g[RM][RN], acc_g[RM][RN], run_u[RM][RN], acc_u[RM][RN];
  const uint32_t slabs = cols / SL;
  const int nparts = slabs < (uint32_t) W ? (int) slabs : W;
  auto in_part = [&](int p) { return (int) ((slabs - (uint32_t) p + W - 1) / W); };
  constexpr int NR = !kRuns<T> ? 1 : CPR % 4 == 0 && (BM * SP * CPR / 4) % 256 == 0 && T != quant::kQ4_K ? 4
                    : CPR % 2 == 0 && (BM * SP * CPR / 2) % 256 == 0 ? 2 : 1;
  constexpr int RUNS = BM * SP * CPR / NR / 256;
  auto decode_runs = [&](const uint8_t* w, int p, int q, int ns, h8 (*out)[NR]) {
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
  auto put_runs = [&](_Float16* buf, int ns, h8 (*v)[NR]) {
#pragma unroll
    for (int c = 0; c < RUNS; c++) {
      const int u = threadIdx.x + 256 * c, r = u / (SP * CPR / NR), e = u % (SP * CPR / NR), i = e / (CPR / NR);
      const int ck = (e % (CPR / NR)) * NR;
      if (i < ns)
        for (int x = 0; x < NR; x++) *(h8*) (buf + r * RL + i * SL + (ck + x) * quant::kChunk) = v[c][x];
    }
  };
  auto decode = [&](const uint8_t* w, int p, int q, int ns, h8 (*out)[CH]) {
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
  auto put = [&](_Float16* buf, int ns, h8 (*v)[CH]) {
#pragma unroll
    for (int i = 0; i < SP; i++)
      if (i < ns)
#pragma unroll
        for (int c = 0; c < CH; c++) {
          const int d = threadIdx.x + 256 * c, r = d / CPR, ck = d % CPR;
          *(h8*) (buf + r * RL + i * SL + ck * quant::kChunk) = v[i][c];
        }
  };
  for (int i = 0; i < RM; i++)
    for (int j = 0; j < RN; j++) acc_g[i][j] = f8{}, acc_u[i][j] = f8{};
  int p = 0, q = 0, ns = in_part(0) < SP ? in_part(0) : SP, cur = 0;
  if constexpr (NR > 1) {
    h8 vg[RUNS][NR], vu[RUNS][NR];
    decode_runs(wg, p, q, ns, vg);
    decode_runs(wu, p, q, ns, vu);
    put_runs(lds_g[0], ns, vg);
    put_runs(lds_u[0], ns, vu);
  } else {
    h8 vg[SP][CH], vu[SP][CH];
    decode(wg, p, q, ns, vg);
    decode(wu, p, q, ns, vu);
    put(lds_g[0], ns, vg);
    put(lds_u[0], ns, vu);
  }
  __syncthreads();
  for (;;) {
    const bool more_p = q + ns < in_part(p);
    const int np = more_p ? p : p + 1, nq = more_p ? q + ns : 0;
    const bool next = np < nparts;
    const int left = next ? in_part(np) - nq : 0, nns = left < SP ? left : SP;
    h8 vg[NR > 1 ? RUNS : SP][NR > 1 ? NR : CH], vu[NR > 1 ? RUNS : SP][NR > 1 ? NR : CH];
    if (next) {
      if constexpr (NR > 1) decode_runs(wg, np, nq, nns, vg), decode_runs(wu, np, nq, nns, vu);
      else decode(wg, np, nq, nns, vg), decode(wu, np, nq, nns, vu);
    }
    const _Float16 *lg = lds_g[cur], *lu = lds_u[cur];
#pragma unroll
    for (int i = 0; i < SP; i++)
      if (i < ns) {
        const uint32_t k0 = ((uint32_t) p + (uint32_t) (q + i) * W) * SL;
#pragma unroll
        for (int g = 0; g < G; g++) {
          osmos_fa ag[RM], au[RM];
          osmos_fb b[RN];
          for (int r = 0; r < RM; r++) {
            ag[r] = osmos_load_a(lg + (wr * RM + r) * kTile * RL + i * SL + g * kTile, RL);
            au[r] = osmos_load_a(lu + (wr * RM + r) * kTile * RL + i * SL + g * kTile, RL);
          }
          for (int j = 0; j < RN; j++) b[j] = *(const osmos_h16*) (xb[j] + (uint64_t) (k0 / kTile + g) * kFrag);
          for (int j = 0; j < RN; j++)
            if (live[j]) {
              for (int r = 0; r < RM; r++) acc_g[r][j] = osmos_mma(ag[r], b[j], acc_g[r][j]);
              for (int r = 0; r < RM; r++) acc_u[r][j] = osmos_mma(au[r], b[j], acc_u[r][j]);
            }
        }
      }
    if (!more_p) {
      for (int i = 0; i < RM; i++)
        for (int j = 0; j < RN; j++) {
          if (p == 0) run_g[i][j] = acc_g[i][j], run_u[i][j] = acc_u[i][j];
          else
            for (int e = 0; e < 8; e++) run_g[i][j][e] += acc_g[i][j][e], run_u[i][j][e] += acc_u[i][j][e];
          acc_g[i][j] = f8{}, acc_u[i][j] = f8{};
        }
    }
    if (!next) break;
    if constexpr (NR > 1) put_runs(lds_g[cur ^ 1], nns, vg), put_runs(lds_u[cur ^ 1], nns, vu);
    else put(lds_g[cur ^ 1], nns, vg), put(lds_u[cur ^ 1], nns, vu);
    __syncthreads();
    cur ^= 1;
    p = np, q = nq, ns = nns;
  }
  const uint32_t n16 = (n + kTile - 1) / kTile * kTile;
  bool over = false;
  for (int j = 0; j < RN; j++)
    for (int i = 0; i < RM; i++) {
      const uint32_t r0 = row0 + (wr * RM + i) * kTile;
      if (r0 >= rows) continue;
      for (int e = 0; e < 8; e++) {
        const uint32_t t = c0 + (wc * RN + j) * kTile + osmos_acc_col(e);
        if (t >= n16) continue;
        float val = 0.0f;
        if (t < n) {
          const float gv = slabs < (uint32_t) W ? run_g[i][j][e] + 0.0f : run_g[i][j][e];
          const float uv = slabs < (uint32_t) W ? run_u[i][j][e] + 0.0f : run_u[i][j][e];
          const bool clamp = lim < __builtin_inff();
          const float g1 = clamp ? fminf(gv, lim) : gv, u1 = clamp ? fminf(fmaxf(uv, -lim), lim) : uv;
          const float vv = silu(g1) * u1;
          val = scale ? vv * scale[place0 + t] : vv;
          over |= !(fabsf(val) <= kF16Max);
        }
        xe16[x16_at(slot0 + t, r0 + osmos_acc_row(e), rows)] = (_Float16) val;
      }
    }
  if (over) atomicOr(overflow, 1);
}
#endif  // __HIP__

}  // namespace mm
