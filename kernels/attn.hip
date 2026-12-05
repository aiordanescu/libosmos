// ops (include/osmos/gpu/ops.h): the attention's keys - the compressor, the indexer's scores and its top k
// (sparse_attn.hip the attention itself) - each as ref.py computes it, in F32, reductions in a fixed order
#include <cmath>
#include <cstdlib>
#include <type_traits>
#include "launch.h"
#include <cstdint>

#include <hip/hip_runtime.h>
#include "port.h"

#include "kvload.h"
#include "select.h"

extern "C" {
#include "osmos/gpu/kvfmt.h"
#include "osmos/gpu/ops.h"
}

namespace {

using launches::st;
using launches::ok;

constexpr int kThreads = 256;
constexpr int kWave = 32;
using sel::chunk_slot, sel::chunk_words, sel::chunked, sel::kChunks, sel::kSelectThreads, sel::select_core;

inline bool is_pow2(uint32_t x) { return x && (x & (x - 1u)) == 0; }
inline uint32_t ctz_u32(uint32_t x) { return x ? (uint32_t) __builtin_ctz(x) : 0u; }
__device__ inline uint64_t phys_row(uint32_t idx, const int32_t* bt, uint32_t shift) {
  return bt ? (((uint64_t) (uint32_t) bt[idx >> shift] << shift) + (idx & ((1u << shift) - 1u))) : (uint64_t) idx;
}


// a token that completes a compressed row (its position + 1 a multiple of ratio): the row from the ratio positions
// ending at it (ring row position % slots of kvc and sc), out[t] = sum over them of kvc * softmax(sc), the softmax a
// value at a time; any other token's out[t] zeros
__device__ inline void compress_tok(const float* kvc, const float* sc, uint32_t slots, const int32_t* pos,
                                    uint32_t ratio, uint32_t dim, uint32_t t, float* out) {
  const uint32_t d = blockIdx.x * kThreads + threadIdx.x;
  if (d >= dim) return;
  const int32_t p = pos[t];
  float* o = out + (uint64_t) t * dim + d;
  if ((uint32_t) (p + 1) % ratio) {
    *o = 0;
    return;
  }
  auto at = [&](const float* x, uint32_t j) {
    return x[(uint64_t) ((uint32_t) (p + 1 - ratio + j) % slots) * dim + d];
  };
  float m = -INFINITY;
  for (uint32_t j = 0; j < ratio; j++) m = fmaxf(m, at(sc, j));
  float e[OPS_MAX_RATIO], s = 0;
  for (uint32_t j = 0; j < ratio; j++) s += (e[j] = expf(at(sc, j) - m));
  float v = 0;
  for (uint32_t j = 0; j < ratio; j++) v += at(kvc, j) * (e[j] / s);
  *o = v;
}

__global__ void compress_kernel(const float* kvc, const float* sc, uint32_t slots, const int32_t* pos, uint32_t ratio,
                                uint32_t dim, uint32_t n_tok, float* out) {
  for (uint32_t t = blockIdx.y; t < n_tok; t += gridDim.y) compress_tok(kvc, sc, slots, pos, ratio, dim, t, out);
}

template <uint32_t N>
struct CompressBatch {
  OpsCompressRun r[N];
};

template <uint32_t N>
__global__ void compress_runs_kernel(CompressBatch<N> b, uint32_t slots, uint32_t ratio, uint32_t dim) {
  const OpsCompressRun& run = b.r[blockIdx.z];
  for (uint32_t t = blockIdx.y; t < run.n_tok; t += gridDim.y)
    compress_tok(run.kvc, run.sc, slots, run.pos, ratio, dim, t, run.out);
}

// token t's row into dst: every 1, at row pos % slots; every r, only a token completing a row of r, at row
// ((pos + 1) / r - 1) % slots (or paged physical row via block_table when block_table != nullptr)
// a row's 4-byte words (F32 values, or a packed row's bytes: kvfmt.h's rows are whole words)
__device__ inline void put_rows_tok(uint32_t* dst, uint32_t slots, const int32_t* block_table, uint32_t page_shift,
                                    const uint32_t* src, const int32_t* pos, uint32_t every, uint32_t dim, uint32_t t) {
  const uint32_t p1 = (uint32_t) pos[t] + 1;
  if (p1 % every) return;
  const uint32_t logical = p1 / every - 1;
  const uint64_t row = block_table ? phys_row(logical, block_table, page_shift) : (uint64_t) (logical % slots);
  for (uint32_t d = blockIdx.x * kThreads + threadIdx.x; d < dim; d += gridDim.x * kThreads)
    dst[row * dim + d] = src[(uint64_t) t * dim + d];
}

__global__ void put_rows_kernel(uint32_t* dst, uint32_t slots, const int32_t* block_table, uint32_t page_shift,
                                const uint32_t* src, const int32_t* pos, uint32_t every, uint32_t dim, uint32_t n_tok) {
  for (uint32_t t = blockIdx.y; t < n_tok; t += gridDim.y)
    put_rows_tok(dst, slots, block_table, page_shift, src, pos, every, dim, t);
}

struct PutItem {
  OpsPutRun r;
  uint32_t page_shift;
};

template <uint32_t N>
struct PutBatch {
  PutItem r[N];
};

template <uint32_t N>
__global__ void put_rows_runs_kernel(PutBatch<N> b, uint32_t slots, uint32_t every, uint32_t dim) {
  const PutItem& item = b.r[blockIdx.z];
  const OpsPutRun& run = item.r;
  for (uint32_t t = blockIdx.y; t < run.n_tok; t += gridDim.y)
    put_rows_tok((uint32_t*) run.dst, slots, run.block_table, item.page_shift, (const uint32_t*) run.src, run.pos,
                 every, dim, t);
}

// a token's visible compressed rows: those whose ratio positions are all at or before its own
__device__ inline uint32_t visible(const int32_t* pos, uint32_t t, uint32_t ratio) {
  return (uint32_t) (pos[t] + 1) / ratio;
}

// token t's score[c] = sum over heads h of relu(q_h . k_c) * w_h, for its visible rows c - a product over a run's
// tokens and its rows (the run's tokens share their keys): a block kIxTok tokens x kIxHeads head slots by kIxRows
// rows, a thread kIxR of the slots by kIxC rows, d staged kIxStep at a time, the next stage's loads issued before this
// one's sums. each (token, head, row)'s dot s += q d * k d over d ascending (a multiply, then an add), relu * w, then
// the heads summed in the order a 32-lane xor tree sums them (lane i + lane i ^ off, off 16 .. 1: lane 0's) - the
// bits of a wave a row, a lane a head
constexpr int kIxHeads = 32, kIxTok = 2, kIxRows = 64, kIxR = 8, kIxC = 4, kIxStep = 16;
constexpr int kIxRcFp4 = 84;  // its thread's block (slots x rows): 8 x 4 (8 x 8 and 16 x 4 spill their accumulators)
constexpr int kIxTokFp4 = 4;  // ops_index_score_fp4's tile's tokens
typedef float f4 __attribute__((ext_vector_type(4)));
// GATHER (the candidate layers past 16K: ops_index_score_rows): a tile's rows a token's kept blocks' (list:
// block ids, n_list of them), not its first max_n - a token a tile (TOK 1), each (token, head, row) the same order of
// sums as the plain tile's, so a kept row's score the same bits; the rest unwritten (ops_topk masks them unread)
// FMA (ops_index_score_fp4): the sums' a + q x k one fused step - q and the keys FP4 values (E2M1 times a
// power of two: 2 bits of mantissa each), so q x k is exact and fma(q, k, a) rounds as round(q x k) + a does: the
// same bits in half the instructions. exact but where a product leaves the normal range: each (slot, row)'s
// smallest nonzero |q| x |k| under 2^-126 (a product under- or subnormal-rounded) or its largest at 2^127 (an fma's
// finite past a product's inf), its sum taken again the multiply-then-add way (counted into fallbacks)
template <int TOK, bool GATHER, bool FMA = false, int RR = kIxR, int CC = kIxC>
__device__ inline void index_score_body(
    const float* __restrict__ q, const uint8_t* __restrict__ keys, uint32_t kfmt, const float* __restrict__ w,
    const int32_t* __restrict__ pos, uint32_t ratio, uint32_t heads, uint32_t hd, uint32_t n_tok,
    float* __restrict__ score, uint32_t stride, const uint32_t* __restrict__ list, const uint32_t* __restrict__ n_list,
    uint32_t list_stride, uint32_t block, uint32_t* __restrict__ fallbacks,
    const int32_t* __restrict__ block_table = nullptr, uint32_t page_shift = 0) {
  constexpr int kIxM = kIxHeads * TOK, kIxThreads = (kIxM / RR) * (kIxRows / CC);
  constexpr int TX = kIxRows / CC, G = CC / 4, KS = kIxStep;
  constexpr int QL = kIxM * KS / 4 / kIxThreads, KL = kIxRows * KS / 4 / kIxThreads;  // a thread's float4s
  static_assert(QL >= 1 && KL >= 1 && RR % 4 == 0 && kIxHeads == kWave, "whole float4s; a lane a head");
  static_assert(!GATHER || TOK == 1, "a gathered tile one token's rows");
  constexpr int kStage = KS * (kIxM + 4) + KS * (kIxRows + 4), kSums = kIxM * (kIxRows + 1);
  __shared__ __attribute__((aligned(16))) float lds[kStage > kSums ? kStage : kSums];
  float(*qs)[kIxM + 4] = (float(*)[kIxM + 4]) lds;
  float(*ks)[kIxRows + 4] = (float(*)[kIxRows + 4]) (lds + KS * (kIxM + 4));
  const uint32_t t0 = blockIdx.y * TOK, c0 = blockIdx.x * kIxRows;
  uint32_t n_hi = 0;  // the most rows a token of the tile sees
  for (uint32_t t = t0; t < t0 + TOK && t < n_tok; t++) n_hi = max(n_hi, visible(pos, t, ratio));
  // a tile's row i: c0 + i, or (GATHER) the row of its token's kept list's entry; UINT32_MAX past them
  const uint32_t* lt = GATHER ? list + (uint64_t) t0 * list_stride : nullptr;
  const uint32_t nl = GATHER && t0 < n_tok ? n_list[t0] : 0;
  const auto row_of = [&](uint32_t i) -> uint32_t {
    if constexpr (GATHER) {
      const uint32_t e = (c0 + i) / block;
      const uint32_t r = e < nl ? lt[e] * block + (c0 + i) % block : UINT32_MAX;
      return r < n_hi ? r : UINT32_MAX;
    } else {
      return c0 + i < n_hi ? c0 + i : UINT32_MAX;
    }
  };
  if (GATHER ? c0 >= nl * block : c0 >= n_hi) return;  // the whole block
  const int tx = threadIdx.x % TX, ty = threadIdx.x / TX;
  const float* qp[QL];
  const uint8_t* kp[KL];  // a key row (kvfmt.h's, kfmt), read as kvload.h reads it
  int qi[QL], qd[QL], ki[KL], kd[KL];  // a load's slot (or row) and d in the stage
  for (int j = 0; j < QL; j++) {
    const int i = threadIdx.x + j * kIxThreads;
    qi[j] = i / (KS / 4), qd[j] = i % (KS / 4) * 4;
    const uint32_t t = t0 + qi[j] / kIxHeads, h = qi[j] % kIxHeads;
    qp[j] = t < n_tok && h < heads ? q + ((uint64_t) t * heads + h) * hd + qd[j] : nullptr;
  }
  for (int j = 0; j < KL; j++) {
    const int i = threadIdx.x + j * kIxThreads;
    ki[j] = i / (KS / 4), kd[j] = i % (KS / 4) * 4;
    const uint32_t r = row_of((uint32_t) ki[j]);
    kp[j] = r != UINT32_MAX ? keys + phys_row(r, block_table, page_shift) * kv_row_bytes((KvFmt) kfmt, hd) : nullptr;
  }
  f4 qn[QL];
  kv::Raw kn[KL];  // the keys' bytes in flight, decoded when staged
  for (int j = 0; j < QL; j++) qn[j] = qp[j] ? *(const f4*) qp[j] : f4{};
  for (int j = 0; j < KL; j++) kn[j] = kp[j] ? kv::fetch4(kfmt, kp[j], hd, kd[j]) : kv::Raw{};
  f4 acc[RR][G] = {};
  // (FMA) the guard's bounds: each slot's and row's smallest nonzero |value| and largest, as uint bits (positive
  // floats order as their bits)
  __shared__ uint32_t q_lo[FMA ? kIxM : 1], q_hi[FMA ? kIxM : 1], k_lo[FMA ? kIxRows : 1], k_hi[FMA ? kIxRows : 1];
  float qlo[QL], qhi[QL], klo[KL], khi[KL];
  if constexpr (FMA) {
    for (uint32_t i = threadIdx.x; i < (uint32_t) kIxM; i += kIxThreads) q_lo[i] = 0x7F800000u, q_hi[i] = 0;
    for (uint32_t i = threadIdx.x; i < (uint32_t) kIxRows; i += kIxThreads) k_lo[i] = 0x7F800000u, k_hi[i] = 0;
    for (int j = 0; j < QL; j++) qlo[j] = INFINITY, qhi[j] = 0.0f;
    for (int j = 0; j < KL; j++) klo[j] = INFINITY, khi[j] = 0.0f;
  }
  const auto bound = [](float& lo, float& hi, float v) {
    const float a = fabsf(v);
    lo = a > 0.0f ? fminf(lo, a) : lo, hi = fmaxf(hi, a);  // (a NaN: fmaxf keeps hi; its sum NaN either way)
  };
  for (uint32_t d0 = 0; d0 < hd; d0 += KS) {
    __syncthreads();
    for (int j = 0; j < QL; j++)
      for (int e = 0; e < 4; e++) {
        qs[qd[j] + e][qi[j]] = qn[j][e];
        if constexpr (FMA) bound(qlo[j], qhi[j], qn[j][e]);
      }
    for (int j = 0; j < KL; j++) {
      const f4 kj = kp[j] ? kv::decode4(kfmt, kn[j]) : f4{};
      for (int e = 0; e < 4; e++) {
        ks[kd[j] + e][ki[j]] = kj[e];
        if constexpr (FMA) bound(klo[j], khi[j], kj[e]);
      }
    }
    __syncthreads();
    if (d0 + KS < hd) {
      for (int j = 0; j < QL; j++) qn[j] = qp[j] ? *(const f4*) (qp[j] + d0 + KS) : f4{};
      for (int j = 0; j < KL; j++) kn[j] = kp[j] ? kv::fetch4(kfmt, kp[j], hd, kd[j] + d0 + KS) : kv::Raw{};
    }
#pragma unroll
    for (int d = 0; d < KS; d++) {
      f4 a[RR / 4], b[G];
      for (int i = 0; i < RR / 4; i++) a[i] = *(const f4*) &qs[d][ty * 4 + i * (kIxM / (RR / 4))];
      for (int g = 0; g < G; g++) b[g] = *(const f4*) &ks[d][tx * 4 + g * (kIxRows / G)];
      for (int i = 0; i < RR; i++) {
        const float av = a[i / 4][i % 4];
        if constexpr (FMA) {
          for (int g = 0; g < G; g++)
            for (int e = 0; e < 4; e++) acc[i][g][e] = __fmaf_rn(av, b[g][e], acc[i][g][e]);
        } else {
          for (int g = 0; g < G; g++) acc[i][g] = acc[i][g] + f4{av, av, av, av} * b[g];
        }
      }
    }
  }
  if constexpr (FMA) {
    for (int j = 0; j < QL; j++)
      atomicMin(&q_lo[qi[j]], __float_as_uint(qlo[j])), atomicMax(&q_hi[qi[j]], __float_as_uint(qhi[j]));
    for (int j = 0; j < KL; j++)
      atomicMin(&k_lo[ki[j]], __float_as_uint(klo[j])), atomicMax(&k_hi[ki[j]], __float_as_uint(khi[j]));
  }
  __syncthreads();
  float(*vs)[kIxRows + 1] = (float(*)[kIxRows + 1]) lds;  // [slot][row]: relu(s) * w, in the staging's room
  // (unrolled whole: acc's every index a constant, so it stays in registers - clang 20's CUDA, left a loop, puts acc
  // on the stack and reads it by a generic load of the stack's own address, a fault)
#pragma unroll
  for (int i = 0; i < RR; i++) {
    const int m = ty * 4 + (i / 4) * (kIxM / (RR / 4)) + i % 4;
    const uint32_t t = t0 + m / kIxHeads, h = m % kIxHeads;
    const bool real = t < n_tok && h < heads;  // an empty slot: 0, as a lane past the heads
    const float wv = real ? w[(uint64_t) t * heads + h] : 0.0f;
#pragma unroll
    for (int g = 0; g < G; g++)
#pragma unroll
      for (int e = 0; e < 4; e++) {
        const int c = tx * 4 + g * (kIxRows / G) + e;
        float sdot = acc[i][g][e];
        if constexpr (FMA) {
          const float lo = __uint_as_float(q_lo[m]) * __uint_as_float(k_lo[c]);
          const float hi = __uint_as_float(q_hi[m]) * __uint_as_float(k_hi[c]);
          const uint32_t r = row_of((uint32_t) c);
          if (real && r != UINT32_MAX && (lo < 0x1p-126f || hi >= 0x1p127f)) {  // the multiply-then-add sum
            const float* qr = q + ((uint64_t) t * heads + h) * hd;
            const uint8_t* kr = keys + phys_row(r, block_table, page_shift) * kv_row_bytes((KvFmt) kfmt, hd);
            float sum = 0.0f;
            for (uint32_t d = 0; d < hd; d += 4) {
              const f4 kv4 = kv::load4(kfmt, kr, hd, d);
              for (int x = 0; x < 4; x++) sum = __fadd_rn(sum, __fmul_rn(qr[d + x], kv4[x]));
            }
            sdot = sum;
            if (fallbacks) atomicAdd(fallbacks, 1u);
          }
        }
        vs[m][c] = real ? fmaxf(sdot, 0.0f) * wv : 0.0f;
      }
  }
  __syncthreads();
  for (int o = threadIdx.x; o < TOK * kIxRows; o += kIxThreads) {
    const int tt = o / kIxRows, c = o % kIxRows;
    const uint32_t t = t0 + tt, r = GATHER ? row_of((uint32_t) c) : c0 + c;
    if (t >= n_tok || r == UINT32_MAX || r >= visible(pos, t, ratio)) continue;
    float x[kIxHeads];
    for (int h = 0; h < kIxHeads; h++) x[h] = vs[tt * kIxHeads + h][c];
    for (int off = kIxHeads / 2; off > 0; off >>= 1)
      for (int h = 0; h < off; h++) x[h] = x[h] + x[h + off];
    score[(uint64_t) t * stride + r] = x[0];
  }
}

template <int TOK, bool GATHER, bool FMA = false, int RR = kIxR, int CC = kIxC>
__global__ __launch_bounds__((kIxHeads * TOK / RR) * (kIxRows / CC)) void index_score_kernel(
    const float* __restrict__ q, const uint8_t* __restrict__ keys, uint32_t kfmt, const float* __restrict__ w,
    const int32_t* __restrict__ pos, uint32_t ratio, uint32_t heads, uint32_t hd, uint32_t n_tok,
    float* __restrict__ score, uint32_t stride, const uint32_t* __restrict__ list, const uint32_t* __restrict__ n_list,
    uint32_t list_stride, uint32_t block, uint32_t* __restrict__ fallbacks = nullptr,
    const int32_t* __restrict__ block_table = nullptr, uint32_t page_shift = 0) {
  index_score_body<TOK, GATHER, FMA, RR, CC>(q, keys, kfmt, w, pos, ratio, heads, hd, n_tok, score, stride, list,
                                             n_list, list_stride, block, fallbacks, block_table, page_shift);
}

struct IndexItem {
  OpsIndexRun r;
  uint32_t page_shift;
};

template <uint32_t N>
struct IndexBatch {
  IndexItem r[N];
};

template <bool FMA, uint32_t N>
__global__ __launch_bounds__((kIxHeads * 1 / kIxR) * (kIxRows / kIxC)) void index_score_rows_runs_kernel(
    IndexBatch<N> b, uint32_t kfmt, uint32_t ratio, uint32_t list_stride, uint32_t block, uint32_t heads, uint32_t hd,
    uint32_t stride) {
  const IndexItem& item = b.r[blockIdx.z];
  const OpsIndexRun& run = item.r;
  if (blockIdx.y >= run.n_tok) return;
  index_score_body<1, true, FMA, kIxR, kIxC>(run.q, (const uint8_t*) run.keys, kfmt, run.w, run.pos, ratio, heads, hd,
                                             run.n_tok, run.score, stride, run.list, run.n_list, list_stride, block,
                                             nullptr, run.block_table, item.page_shift);
}

// the indexer's scores on the packed int8 dots (ops_index_score_dot4), ops_index_score's bits. q and the keys
// FP4 (a key E2M1 codes under a UE8M0 power of two a 32; q ops_fp4_round's F32 on that grid): a block's 32 values
// each I 2^E, I an integer of -12 .. 12 (a key's E its scale's - 1; q's the block's largest |value|'s exponent - 3,
// every value checked to be I 2^E), so a head's block dot an integer (|sum| <= 32 x 144: 8 v_dot4_i32_iu8 of 4 int8
// codes a word) times 2^(Eq + Ek) - a quarter of the fused kernel's LDS reads a product. index_score_kernel's own
// sum (d ascending, a multiply then an add in F32) is exact when the blocks whose q and key both hold a nonzero code
// have Eq + Ek within 9 of each other (a partial sum under 2^24 of the smallest one's unit) and every E within +-55
// (no product or sum leaves the normal range): then this sum, the blocks' integers times their powers added in F32
// (exact too), is its bits. an element outside those (a q block off the grid, a NaN scale, the spread past 9: rare,
// the keys RMS-normed) is summed index_score_kernel's way (counted into fallbacks). then relu x w and the heads'
// 32-lane xor tree, as there. a block 4 tokens x 32 heads by NT tiles of 64 rows, q staged once; a thread 2 tokens x
// heads j, j + 8, j + 16, j + 24 by 4 rows - the tree's first two levels its own adds, the last three lane shuffles
// (j a lane's low 3 bits)
constexpr int kDHd = 128, kDB = kDHd / 32, kDW = kDHd / 4, kDTok = 4, kDRows = 64;
constexpr int kDThreads = 256, kDSpread = 9, kDEmin = -55, kDEmax = 55;
constexpr int kDTiles = 8;  // a block's row tiles: 8 (512 rows)
constexpr int kDTilesOne = 2;  // the one-token tile's: 2 (512 rows a block)
static bool g_dot4_four = false;  // (tests, ixbench) a one-token step on the 4-token tile
typedef int i4 __attribute__((ext_vector_type(4)));
// 4 E2M1 codes (a byte each, low nibbles) as int8 2 x their values (0 1 2 3 4 6 8 12, signed): two byte permutes, a
// table each sign
__device__ inline uint32_t e2m1_int4(uint32_t x) {
  const uint32_t sel = x & 0x07070707u, neg = ((x >> 3) & 0x01010101u) * 0xFFu;
  const uint32_t p = osmos_perm(0x0C080604u, 0x03020100u, sel);
  const uint32_t n = osmos_perm(0xF4F8FAFCu, 0xFDFEFF00u, sel);
  return (p & ~neg) | (n & neg);
}
__device__ inline float pow2(int e) { return __uint_as_float((uint32_t) (e + 127) << 23); }  // e within +-126
// an element's exact-sum test: no bad scale, its both-coded blocks' Eq + Ek within kDSpread (g: 4 int8 E's a word,
// INT8_MIN a block with no nonzero code)
__device__ inline bool dot4_exact(uint32_t gq, uint32_t gk) {
  int lo = INT32_MAX, hi = INT32_MIN;
  for (int b = 0; b < kDB; b++) {
    const int eq = (int8_t) (gq >> (8 * b)), ek = (int8_t) (gk >> (8 * b));
    if (eq != INT8_MIN && ek != INT8_MIN) lo = min(lo, eq + ek), hi = max(hi, eq + ek);
  }
  return lo > hi || hi - lo <= kDSpread;
}
__device__ inline int dot4_span(uint32_t g) {  // a slot's (row's) coded blocks' E's spread
  int lo = INT32_MAX, hi = INT32_MIN;
  for (int b = 0; b < kDB; b++) {
    const int e = (int8_t) (g >> (8 * b));
    if (e != INT8_MIN) lo = min(lo, e), hi = max(hi, e);
  }
  return lo > hi ? 0 : hi - lo;
}
// TOK a block's tokens: 4, or 1 (decode's step: its tiles 256 rows - a thread's two groups rows g * 128 +
// tp * 64 + tx * 4 .. where the 4-token tile has them its 2 tokens: at one token that tile 3/4 idle). every element
// summed the same way, so the same bits
template <int NT, int TOK>
__device__ inline void index_score_dot4_body(
    const float* __restrict__ q, const uint8_t* __restrict__ keys, const float* __restrict__ w,
    const int32_t* __restrict__ pos, uint32_t ratio, uint32_t heads, uint32_t n_tok, float* __restrict__ score,
    uint32_t stride, uint32_t* __restrict__ fallbacks, const int32_t* __restrict__ block_table = nullptr,
    uint32_t page_shift = 0) {
  constexpr int kRowBytes = kDHd / 2 + kDB;  // 68
  constexpr bool ONE = TOK == 1;
  constexpr int M = TOK * kIxHeads, ROWS = ONE ? 4 * kDRows : kDRows, H = ROWS / kDRows;
  // the codes 4 a word, word 2i the values 8i, 8i + 2, 8i + 4, 8i + 6 and word 2i + 1 the odd ones (a key byte's
  // low nibbles, its high: any order of d the same integer): q's word x of slot (token tt, head h) at
  // [x][(tt * 8 + h % 8) * 4 + h / 8] - a thread's 4 heads of a token one int4; the keys' at [x][row]
  __shared__ __attribute__((aligned(16))) int32_t qs[kDW][M];
  __shared__ __attribute__((aligned(16))) int32_t ks[kDW][ROWS];
  __shared__ __attribute__((aligned(16))) float sq[kDB][M], sk[kDB][ROWS];  // 2^E (a block with no code: 1)
  __shared__ uint32_t gq[M];                                                  // the E's (dot4_exact's)
  __shared__ __attribute__((aligned(4))) int8_t gk[ROWS][kDB];
  __shared__ uint8_t bq[M];
  __shared__ __attribute__((aligned(4))) uint8_t bk[ROWS][kDB];  // a scale outside the bounds (NaN's, any block)
  const uint32_t tid = threadIdx.x, t0 = blockIdx.y * TOK;
  uint32_t n_hi = 0;  // the most rows a token of the tile sees
  for (uint32_t t = t0; t < t0 + TOK && t < n_tok; t++) n_hi = max(n_hi, visible(pos, t, ratio));
  const uint32_t r00 = blockIdx.x * NT * ROWS;
  if (r00 >= n_hi) return;
  // the keys' staging: thread tid row tid % 64's block tid / 64 (ONE: and rows + 64, + 128, + 192) - its 16 bytes of
  // codes and its scale
  const uint32_t sr = tid % kDRows, sb = tid / kDRows;
  uint32_t kraw[H][4], kscale[H];
  const auto fetch = [&](uint32_t r0) {
    for (int g = 0; g < H; g++) {
      const uint32_t r = r0 + g * kDRows + sr;
      if (r < n_hi) {
        const uint64_t pr = phys_row(r, block_table, page_shift);
        const uint32_t* p = (const uint32_t*) (keys + pr * kRowBytes + sb * 16);
        for (int i = 0; i < 4; i++) kraw[g][i] = p[i];
        kscale[g] = keys[pr * kRowBytes + kDHd / 2 + sb];
      } else {
        for (int i = 0; i < 4; i++) kraw[g][i] = 0;
        kscale[g] = 127;
      }
    }
  };
  fetch(r00);
  if (tid < (uint32_t) M) bq[tid] = 0;
  __syncthreads();
  // q's: two (slot, block)s a thread - 32 values, their largest |value| the exponent, each value checked I 2^E
  for (uint32_t p = tid; p < (uint32_t) (M * kDB); p += kDThreads) {
    const uint32_t s = p % M, b = p / M, tt = s / kIxHeads, h = s % kIxHeads, t = t0 + tt;
    const uint32_t at = (tt * 8 + h % 8) * 4 + h / 8;
    f4 v[8];
    if (t < n_tok && h < heads) {
      const f4* src = (const f4*) (q + ((uint64_t) t * heads + h) * kDHd + b * 32);
      for (int i = 0; i < 8; i++) v[i] = src[i];
    } else {
      for (int i = 0; i < 8; i++) v[i] = f4{};
    }
    float m = 0.0f;
    for (int i = 0; i < 8; i++)
      for (int e = 0; e < 4; e++) m = fmaxf(m, fabsf(v[i][e]));  // (a NaN: fmaxf drops it; the check below finds it)
    const uint32_t mx = (__float_as_uint(m) >> 23) & 0xFF;
    const int E = (int) mx - 127 - 3;
    bool bad = m != 0.0f && (mx == 0 || mx == 0xFF || E < kDEmin || E > kDEmax);
    const bool coded = m != 0.0f && !bad;
    const float inv = coded ? pow2(-E) : 0.0f, sc = coded ? pow2(E) : 1.0f;
    int32_t word[8] = {};
    for (int d = 0; d < 32; d++) {
      const float x = v[d / 4][d % 4], y = x * inv;
      const int I = (int) y;
      bad |= coded && ((float) I * sc != x || I > 12 || I < -12);
      bad |= !coded && x != x;  // (a NaN past an all-zero m)
      word[d / 8 * 2 + d % 2] |= (int32_t) ((uint32_t) (I & 0xFF) << (8 * (d % 8 / 2)));
    }
    for (int i = 0; i < 8; i++) qs[b * 8 + i][at] = bad ? 0 : word[i];
    sq[b][at] = bad ? 1.0f : sc;
    reinterpret_cast<int8_t*>(&gq[at])[b] = coded && !bad ? (int8_t) E : (int8_t) INT8_MIN;
    if (bad) bq[at] = 1;
  }
  const int lane = (int) (tid % kWave), wave = (int) (tid / kWave), j = lane % 8;
  const int tp = wave / 4, tx = (wave % 4) * 4 + lane / 8;  // tokens 2 tp, 2 tp + 1; rows tx * 4 .. (ONE: token 0,
  // its groups' rows rg[0], rg[1] ..)
  const int qa = ONE ? j * 4 : (2 * tp * 8 + j) * 4, qb = ONE ? qa : ((2 * tp + 1) * 8 + j) * 4;  // its int4s of q
  const int rg[2] = {ONE ? tp * kDRows + tx * 4 : tx * 4, ONE ? 2 * kDRows + tp * kDRows + tx * 4 : tx * 4};
  const bool live = ONE || t0 + 2 * tp < n_tok;
  int qsp = 0;  // the thread's slots' spread (and a bad scale), the tiles' own
  bool q_bad = false;
  __syncthreads();
  for (int tt = 0; tt < (ONE ? 1 : 2); tt++)
    for (int a = 0; a < 4; a++) {
      const int at = (tt ? qb : qa) + a;
      qsp = max(qsp, dot4_span(gq[at])), q_bad |= bq[at] != 0;
    }
  for (int n = 0; n < NT; n++) {
    const uint32_t r0 = r00 + n * ROWS;
    if (r0 >= n_hi) break;
    if (n) __syncthreads();  // the last tile's reads done
    for (int g = 0; g < H; g++) {  // the keys' codes and E
      const uint32_t rr = g * kDRows + sr;
      bool any = false;
      for (int i = 0; i < 4; i++) any |= (kraw[g][i] & 0x77777777u) != 0;
      const int E = (int) kscale[g] - 127 - 1;
      for (int i = 0; i < 4; i++) {
        ks[sb * 8 + 2 * i][rr] = (int32_t) e2m1_int4(kraw[g][i] & 0x0F0F0F0Fu);
        ks[sb * 8 + 2 * i + 1][rr] = (int32_t) e2m1_int4((kraw[g][i] >> 4) & 0x0F0F0F0Fu);
      }
      const bool bad = kscale[g] == 0xFF || (any && (E < kDEmin || E > kDEmax));
      sk[sb][rr] = any && !bad ? pow2(E) : 1.0f;
      gk[rr][sb] = any && !bad ? (int8_t) E : (int8_t) INT8_MIN;
      bk[rr][sb] = bad;
    }
    __syncthreads();
    if (n + 1 < NT) fetch(r0 + ROWS);  // the next tile's keys in flight
    if (!live) continue;  // its tokens past the step's: nothing of theirs written, so none computed
    float acc[2][4][4] = {};  // [token (ONE: group)][head j + 8a][row]
#pragma unroll
    for (int b = 0; b < kDB; b++) {
      int ia[2][4][4] = {};
#pragma unroll
      for (int x = 0; x < 8; x++) {
        const int wd = b * 8 + x;
        const i4 a0 = *(const i4*) &qs[wd][qa], a1 = *(const i4*) &qs[wd][qb], kb = *(const i4*) &ks[wd][rg[0]];
        const i4 kb1 = ONE ? *(const i4*) &ks[wd][rg[1]] : kb;
        for (int a = 0; a < 4; a++)
          for (int c = 0; c < 4; c++) {
            ia[0][a][c] = osmos_sudot4(a0[a], kb[c], ia[0][a][c]);
            ia[1][a][c] = osmos_sudot4(a1[a], kb1[c], ia[1][a][c]);
          }
      }
      const f4 s0 = *(const f4*) &sq[b][qa], s1 = *(const f4*) &sq[b][qb], sc = *(const f4*) &sk[b][rg[0]];
      const f4 sc1 = ONE ? *(const f4*) &sk[b][rg[1]] : sc;
      for (int a = 0; a < 4; a++)
        for (int c = 0; c < 4; c++) {  // an exact product, so the fma the multiply-then-add's bits
          acc[0][a][c] = __fmaf_rn((float) ia[0][a][c], s0[a] * sc[c], acc[0][a][c]);
          acc[1][a][c] = __fmaf_rn((float) ia[1][a][c], s1[a] * sc1[c], acc[1][a][c]);
        }
    }
    // the guard: the thread's slots' and rows' spreads summed under kDSpread, else each element's own test
    int ksp = 0;
    bool any_bad = q_bad;
    for (int g = 0; g < (ONE ? 2 : 1); g++)
      for (int c = 0; c < 4; c++)
        ksp = max(ksp, dot4_span(*(const uint32_t*) gk[rg[g] + c])), any_bad |= *(const uint32_t*) bk[rg[g] + c] != 0;
    if (any_bad || qsp + ksp > kDSpread) {
      for (int tt = 0; tt < 2; tt++)
        for (int a = 0; a < 4; a++)
          for (int c = 0; c < 4; c++) {
            const int at = (tt ? qb : qa) + a, rc = rg[tt] + c;
            const uint32_t t = ONE ? t0 : t0 + 2 * tp + tt, h = j + 8 * a, r = r0 + rc;
            if (t >= n_tok || h >= heads || r >= n_hi) continue;
            if (!bq[at] && !*(const uint32_t*) bk[rc] && dot4_exact(gq[at], *(const uint32_t*) gk[rc])) continue;
            const float* qr = q + ((uint64_t) t * heads + h) * kDHd;  // index_score_kernel's sum
            const uint8_t* kr = keys + phys_row(r, block_table, page_shift) * kRowBytes;
            float sum = 0.0f;
            for (uint32_t d = 0; d < (uint32_t) kDHd; d += 4) {
              const f4 kv4 = kv::load4(KV_FP4_POW2, kr, kDHd, d);
              for (int x = 0; x < 4; x++) sum = __fadd_rn(sum, __fmul_rn(qr[d + x], kv4[x]));
            }
            acc[tt][a][c] = sum;
            if (fallbacks) atomicAdd(fallbacks, 1u);
          }
    }
    // relu x w, then the heads' tree: + 16 and + 8 here (heads j + 8a), + 4, + 2, + 1 across the lanes
    for (int tt = 0; tt < 2; tt++) {
      const uint32_t t = ONE ? t0 : t0 + 2 * tp + tt;
      float wv[4];
      for (int a = 0; a < 4; a++) {
        const uint32_t h = j + 8 * a;
        wv[a] = t < n_tok && h < heads ? w[(uint64_t) t * heads + h] : 0.0f;
      }
      for (int c = 0; c < 4; c++) {
        float v[4];
        for (int a = 0; a < 4; a++) {
          const uint32_t h = j + 8 * a;
          v[a] = t < n_tok && h < heads ? fmaxf(acc[tt][a][c], 0.0f) * wv[a] : 0.0f;
        }
        float z = (v[0] + v[2]) + (v[1] + v[3]);
        for (int off = 4; off > 0; off >>= 1) z = z + __shfl_xor(z, off, kWave);
        const uint32_t r = r0 + rg[tt] + c;
        if (j == 0 && t < n_tok && r < visible(pos, t, ratio)) score[(uint64_t) t * stride + r] = z;
      }
    }
  }
}

template <int NT, int TOK>
__global__ __launch_bounds__(kDThreads) void index_score_dot4_kernel(
    const float* __restrict__ q, const uint8_t* __restrict__ keys, const float* __restrict__ w,
    const int32_t* __restrict__ pos, uint32_t ratio, uint32_t heads, uint32_t n_tok, float* __restrict__ score,
    uint32_t stride, uint32_t* __restrict__ fallbacks, const int32_t* __restrict__ block_table = nullptr,
    uint32_t page_shift = 0) {
  index_score_dot4_body<NT, TOK>(q, keys, w, pos, ratio, heads, n_tok, score, stride, fallbacks, block_table,
                                 page_shift);
}

template <int NT, int TOK, uint32_t N>
__global__ __launch_bounds__(kDThreads) void index_score_dot4_runs_kernel(
    IndexBatch<N> b, uint32_t ratio, uint32_t heads, uint32_t stride, uint32_t* __restrict__ fallbacks) {
  const IndexItem& item = b.r[blockIdx.z];
  const OpsIndexRun& run = item.r;
  if (blockIdx.y * TOK >= run.n_tok) return;
  index_score_dot4_body<NT, TOK>(run.q, (const uint8_t*) run.keys, run.w, run.pos, ratio, heads, run.n_tok, run.score,
                                 stride, fallbacks, run.block_table, item.page_shift);
}

// a float's order as an unsigned's
__device__ inline uint32_t order(float f) {
  if (isnan(f)) return 0u;
  const uint32_t u = __float_as_uint(f);
  return (u & 0x80000000u) ? ~u : u | 0x80000000u;
}

// what a selection ranks: a token's rows by score (a row outside the kept blocks -inf: ops_topk under the candidate
// mask), or its blocks of rows by their highest score, its last block highest of all (ops_cand_blocks)
struct Pick {
  const float* score;
  uint32_t n;             // the rows visible
  const uint32_t* keep;   // the kept blocks' bits (rows; NULL: none masked)
  uint32_t block;
  const uint32_t* list;   // (ops_topk_rows) the kept blocks listed, ascending: the items their visible rows
  uint32_t n_list;
  const float* bmax;      // (ops_cand_blocks) each block's highest score, ops_block_max's (NULL: folded here)
  // the list's items: its blocks' rows below n - ascending rows, so only its last block can be partial
  __device__ uint32_t listed() const {
    if (!n_list) return 0;
    const uint32_t last = list[n_list - 1] * block;
    return (n_list - 1) * block + (n > last ? min(block, n - last) : 0);
  }
  __device__ uint32_t row(uint32_t i) const { return list ? list[i / block] * block + i % block : i; }
  template <bool BLOCKS> __device__ uint32_t count() const {
    return BLOCKS ? (n + block - 1) / block : list ? listed() : n;
  }
  template <bool BLOCKS> __device__ uint32_t key(uint32_t i) const {
    if (!BLOCKS && list) return order(score[row(i)]);  // a listed row: kept
    if constexpr (BLOCKS) {
      if (i + 1 == count<true>()) return order(INFINITY);
      if (bmax) return order(bmax[i]);  // ops_block_max's: the same fold, once
      float m = -INFINITY;
      for (uint32_t c = i * block, e = c + block < n ? c + block : n; c < e; c++) m = fmaxf(m, score[c]);
      return order(m);
    } else {
      const uint32_t j = i / block;
      return keep && !((keep[j / 32] >> (j % 32)) & 1u) ? order(-INFINITY) : order(score[i]);
    }
  }
};

// a token's k highest of a Pick's items (ties to the lower index): rows ascending into sel and their count into n_sel,
// or blocks as bits into bits, a block a token
template <bool BLOCKS>
__global__ void select_kernel(const float* score, uint32_t stride, const int32_t* pos, uint32_t ratio, uint32_t k,
                              const uint32_t* keep, uint32_t block, uint32_t keep_words, int32_t* sel,
                              uint32_t sel_stride, int32_t* n_sel, uint32_t* bits, const uint32_t* list = nullptr,
                              const uint32_t* n_list = nullptr, uint32_t list_stride = 0, const float* bmax = nullptr,
                              uint32_t bstride = 0) {
  const uint32_t tid = threadIdx.x, t = blockIdx.x;
  const Pick p = {score + (uint64_t) t * stride, visible(pos, t, ratio), keep ? keep + (uint64_t) t * keep_words : nullptr,
                  block, list ? list + (uint64_t) t * list_stride : nullptr, list ? n_list[t] : 0,
                  bmax ? bmax + (uint64_t) t * bstride : nullptr};
  if constexpr (BLOCKS) {
    bits += (uint64_t) t * keep_words;
    for (uint32_t w = tid; w < keep_words; w += kSelectThreads) bits[w] = 0;
    __syncthreads();
  } else {
    sel += (uint64_t) t * sel_stride, n_sel += t;
  }
  const uint32_t got = select_core(p.count<BLOCKS>(), k, [&](uint32_t c) { return p.key<BLOCKS>(c); },
                                   [&](uint32_t c, uint32_t slot) {
                                     if constexpr (BLOCKS) atomicOr(&bits[c / 32], 1u << (c % 32));
                                     else sel[slot] = (int32_t) p.row(c);
                                   });
  if (!BLOCKS && tid == 0) *n_sel = (int32_t) got;
}

template <bool BLOCKS>
__global__ void chunk_kernel(const float* score, uint32_t stride, const int32_t* pos, uint32_t ratio, uint32_t k,
                             const uint32_t* keep, uint32_t block, uint32_t keep_words, const float* bmax,
                             uint32_t bstride, uint32_t* ckey, uint32_t* citem, uint32_t* ccount) {
  const uint32_t m = blockIdx.x, t = blockIdx.y;
  const Pick p = {score + (uint64_t) t * stride, visible(pos, t, ratio), keep ? keep + (uint64_t) t * keep_words : nullptr,
                  block, nullptr, 0, bmax ? bmax + (uint64_t) t * bstride : nullptr};
  const uint32_t n = p.count<BLOCKS>(), per = (n + kChunks - 1) / kChunks, lo = min(n, m * per), hi = min(n, lo + per);
  uint32_t* ck = ckey + ((uint64_t) t * kChunks + m) * k;
  uint32_t* ci = citem + ((uint64_t) t * kChunks + m) * k;
  const uint32_t got = select_core(hi - lo, k, [&](uint32_t c) { return p.key<BLOCKS>(lo + c); },
                                   [&](uint32_t c, uint32_t slot) { ck[slot] = p.key<BLOCKS>(lo + c), ci[slot] = lo + c; });
  if (threadIdx.x == 0) ccount[t * kChunks + m] = got;
}

template <bool BLOCKS>
__global__ void merge_kernel(const float* score, uint32_t stride, const int32_t* pos, uint32_t ratio, uint32_t k,
                             uint32_t block, uint32_t keep_words, int32_t* sel, uint32_t sel_stride, int32_t* n_sel,
                             uint32_t* bits, const uint32_t* ckey, const uint32_t* citem, const uint32_t* ccount) {
  __shared__ uint32_t off[kChunks + 1];
  const uint32_t tid = threadIdx.x, t = blockIdx.x;
  if (tid == 0) {
    off[0] = 0;
    for (uint32_t m = 0; m < kChunks; m++) off[m + 1] = off[m] + ccount[t * kChunks + m];
  }
  if constexpr (BLOCKS) {
    bits += (uint64_t) t * keep_words;
    for (uint32_t w = tid; w < keep_words; w += kSelectThreads) bits[w] = 0;
  } else {
    sel += (uint64_t) t * sel_stride, n_sel += t;
  }
  __syncthreads();
  const uint32_t* ck = ckey + (uint64_t) t * kChunks * k;
  const uint32_t* ci = citem + (uint64_t) t * kChunks * k;
  const auto at = [&](uint32_t i) { return chunk_slot(off, k, i); };
  const Pick p = {score + (uint64_t) t * stride, visible(pos, t, ratio), nullptr, block, nullptr, 0, nullptr};
  const uint32_t got = select_core(off[kChunks], k, [&](uint32_t i) { return ck[at(i)]; },
                                   [&](uint32_t i, uint32_t slot) {
                                     const uint32_t c = ci[at(i)];
                                     if constexpr (BLOCKS) atomicOr(&bits[c / 32], 1u << (c % 32));
                                     else sel[slot] = (int32_t) p.row(c);
                                   });
  if (!BLOCKS && tid == 0) *n_sel = (int32_t) got;
}

}  // namespace

extern "C" bool ops_compress(const float* kvc, const float* sc, uint32_t slots, const int32_t* pos, uint32_t ratio,
                             uint32_t dim, uint32_t n_tok, float* out, void* stream) {
  if (!ratio || ratio > OPS_MAX_RATIO || slots < ratio || !dim || !n_tok) return false;
  compress_kernel<<<dim3((dim + kThreads - 1) / kThreads, launches::grid_y(n_tok)), kThreads, 0, st(stream)>>>(
      kvc, sc, slots, pos, ratio, dim, n_tok, out);
  return ok();
}

extern "C" bool ops_compress_runs(const OpsCompressRun* runs, uint32_t n_runs, uint32_t slots, uint32_t ratio,
                                  uint32_t dim, void* stream) {
  if (!runs || !n_runs || !ratio || ratio > OPS_MAX_RATIO || slots < ratio || !dim) return false;
  for (uint32_t i = 0; i < n_runs; i++)
    if (!runs[i].kvc || !runs[i].sc || !runs[i].pos || !runs[i].out || !runs[i].n_tok) return false;
  if (n_runs == 1)
    return ops_compress(runs[0].kvc, runs[0].sc, slots, runs[0].pos, ratio, dim, runs[0].n_tok, runs[0].out, stream);
  const hipStream_t ss = st(stream);
  const uint32_t gx = (dim + kThreads - 1) / kThreads;
  for (uint32_t a = 0; a < n_runs; a += OPS_RUNS_MAX) {
    const uint32_t c = n_runs - a < OPS_RUNS_MAX ? n_runs - a : OPS_RUNS_MAX;
    uint32_t max_tok = 0;
    for (uint32_t i = 0; i < c; i++)
      if (runs[a + i].n_tok > max_tok) max_tok = runs[a + i].n_tok;
    if (c <= 8) {
      CompressBatch<8> b{};
      for (uint32_t i = 0; i < c; i++) b.r[i] = runs[a + i];
      compress_runs_kernel<8><<<dim3(gx, launches::grid_y(max_tok), c), kThreads, 0, ss>>>(b, slots, ratio, dim);
    } else {
      CompressBatch<OPS_RUNS_MAX> b{};
      for (uint32_t i = 0; i < c; i++) b.r[i] = runs[a + i];
      compress_runs_kernel<OPS_RUNS_MAX>
          <<<dim3(gx, launches::grid_y(max_tok), c), kThreads, 0, ss>>>(b, slots, ratio, dim);
    }
    if (!ok()) return false;
  }
  return true;
}

extern "C" bool ops_put_rows(void* dst, uint32_t slots, const void* src, const int32_t* pos, uint32_t every,
                             uint32_t fmt, uint32_t vals, uint32_t n_tok, void* stream) {
  if (!dst || !src || !pos || !slots || !every || !vals || !n_tok || fmt > KV_FP4_POW2 ||
      vals % kv_block((KvFmt) fmt))
    return false;
  const uint64_t row_bytes = kv_row_bytes((KvFmt) fmt, vals);
  if (row_bytes % 4) return false;
  const uint32_t dim = (uint32_t) (row_bytes / 4);
  put_rows_kernel<<<dim3((dim + kThreads - 1) / kThreads, launches::grid_y(n_tok)), kThreads, 0, st(stream)>>>(
      (uint32_t*) dst, slots, nullptr, 0, (const uint32_t*) src, pos, every, dim, n_tok);
  return ok();
}

extern "C" bool ops_put_rows_paged(void* dst, const int32_t* block_table, uint32_t page_rows, const void* src,
                                   const int32_t* pos, uint32_t every, uint32_t fmt, uint32_t vals, uint32_t n_tok,
                                   void* stream) {
  if (!dst || !block_table || !is_pow2(page_rows) || !src || !pos || !every || !vals || !n_tok || fmt > KV_FP4_POW2 ||
      vals % kv_block((KvFmt) fmt))
    return false;
  const uint64_t row_bytes = kv_row_bytes((KvFmt) fmt, vals);
  if (row_bytes % 4) return false;
  const uint32_t dim = (uint32_t) (row_bytes / 4);
  put_rows_kernel<<<dim3((dim + kThreads - 1) / kThreads, launches::grid_y(n_tok)), kThreads, 0, st(stream)>>>(
      (uint32_t*) dst, 0, block_table, ctz_u32(page_rows), (const uint32_t*) src, pos, every, dim, n_tok);
  return ok();
}

extern "C" bool ops_put_rows_runs(const OpsPutRun* runs, uint32_t n_runs, uint32_t slots, uint32_t every, uint32_t fmt,
                                  uint32_t vals, void* stream) {
  if (!runs || !n_runs || !every || !vals || fmt > KV_FP4_POW2 || vals % kv_block((KvFmt) fmt)) return false;
  const uint64_t row_bytes = kv_row_bytes((KvFmt) fmt, vals);
  if (row_bytes % 4) return false;
  for (uint32_t i = 0; i < n_runs; i++)
    if (!runs[i].dst || !runs[i].src || !runs[i].pos || !runs[i].n_tok ||
        (runs[i].block_table ? (slots || !is_pow2(runs[i].page_rows)) : !slots))
      return false;
  if (n_runs == 1)
    return runs[0].block_table
               ? ops_put_rows_paged(runs[0].dst, runs[0].block_table, runs[0].page_rows, runs[0].src, runs[0].pos,
                                    every, fmt, vals, runs[0].n_tok, stream)
               : ops_put_rows(runs[0].dst, slots, runs[0].src, runs[0].pos, every, fmt, vals, runs[0].n_tok, stream);
  const uint32_t dim = (uint32_t) (row_bytes / 4), gx = (dim + kThreads - 1) / kThreads;
  const hipStream_t ss = st(stream);
  for (uint32_t a = 0; a < n_runs; a += OPS_RUNS_MAX) {
    const uint32_t c = n_runs - a < OPS_RUNS_MAX ? n_runs - a : OPS_RUNS_MAX;
    uint32_t max_tok = 0;
    for (uint32_t i = 0; i < c; i++)
      if (runs[a + i].n_tok > max_tok) max_tok = runs[a + i].n_tok;
    if (c <= 8) {
      PutBatch<8> b{};
      for (uint32_t i = 0; i < c; i++)
        b.r[i] = {runs[a + i], runs[a + i].block_table ? ctz_u32(runs[a + i].page_rows) : 0u};
      put_rows_runs_kernel<8><<<dim3(gx, launches::grid_y(max_tok), c), kThreads, 0, ss>>>(b, slots, every, dim);
    } else {
      PutBatch<OPS_RUNS_MAX> b{};
      for (uint32_t i = 0; i < c; i++)
        b.r[i] = {runs[a + i], runs[a + i].block_table ? ctz_u32(runs[a + i].page_rows) : 0u};
      put_rows_runs_kernel<OPS_RUNS_MAX>
          <<<dim3(gx, launches::grid_y(max_tok), c), kThreads, 0, ss>>>(b, slots, every, dim);
    }
    if (!ok()) return false;
  }
  return true;
}

extern "C" bool ops_index_score(const float* q, const void* keys, uint32_t keys_fmt, const float* w, const int32_t* pos,
                                uint32_t ratio, uint32_t max_n, uint32_t heads, uint32_t head_dim, uint32_t n_tok,
                                float* score, uint32_t stride, void* stream) {
  if (!ratio || !max_n || max_n > stride || !heads || heads > (uint32_t) kWave || !head_dim || !n_tok) return false;
  if (head_dim % kIxStep || keys_fmt > KV_FP4_POW2 || head_dim % kv_block((KvFmt) keys_fmt)) return false;
  constexpr int threads = (kIxHeads * kIxTok / kIxR) * (kIxRows / kIxC);
  index_score_kernel<kIxTok, false><<<dim3((max_n + kIxRows - 1) / kIxRows, (n_tok + kIxTok - 1) / kIxTok), threads, 0,
                                      st(stream)>>>(q, (const uint8_t*) keys, keys_fmt, w, pos, ratio, heads, head_dim,
                                                    n_tok, score, stride, nullptr, nullptr, 0, 1);
  return ok();
}

extern "C" bool ops_index_score_fp4_paged(const float* q, const void* keys, const float* w, const int32_t* pos,
                                          uint32_t ratio, uint32_t max_n, uint32_t heads, uint32_t head_dim,
                                          uint32_t n_tok, float* score, uint32_t stride, uint32_t* fallbacks,
                                          const int32_t* block_table, uint32_t page_rows, void* stream) {
  if (!ratio || !max_n || max_n > stride || !heads || heads > (uint32_t) kWave || !head_dim || !n_tok) return false;
  if (head_dim % kIxStep || head_dim % kv_block(KV_FP4_POW2)) return false;
  if (block_table && !is_pow2(page_rows)) return false;
  const uint32_t shift = block_table ? ctz_u32(page_rows) : 0u;
  constexpr int tok = kIxTokFp4;  // the tile's tokens
  // the thread's block: 8 slots x 4 rows (8 x 8 and 16 x 4 spill their accumulators)
  constexpr int rc = kIxRcFp4;
  const auto launch = [&](auto T, auto R, auto C) {
    constexpr int TK = decltype(T)::value, RK = decltype(R)::value, CK = decltype(C)::value;
    constexpr int threads = (kIxHeads * TK / RK) * (kIxRows / CK);
    index_score_kernel<TK, false, true, RK, CK><<<dim3((max_n + kIxRows - 1) / kIxRows, (n_tok + TK - 1) / TK),
                                                  threads, 0, st(stream)>>>(q, (const uint8_t*) keys, KV_FP4_POW2, w,
                                                                            pos, ratio, heads, head_dim, n_tok, score,
                                                                            stride, nullptr, nullptr, 0, 1, fallbacks,
                                                                            block_table, shift);
  };
  using std::integral_constant;
  static_assert(rc == 84, "the thread's block: 8 x 4");
  const auto with_rc = [&](auto T) { launch(T, integral_constant<int, 8>{}, integral_constant<int, 4>{}); };
  with_rc(integral_constant<int, tok>{});
  return ok();
}

extern "C" bool ops_index_score_fp4(const float* q, const void* keys, const float* w, const int32_t* pos,
                                    uint32_t ratio, uint32_t max_n, uint32_t heads, uint32_t head_dim, uint32_t n_tok,
                                    float* score, uint32_t stride, uint32_t* fallbacks, void* stream) {
  return ops_index_score_fp4_paged(q, keys, w, pos, ratio, max_n, heads, head_dim, n_tok, score, stride, fallbacks,
                                   nullptr, 0, stream);
}

extern "C" void ops_index_score_dot4_four(bool on) { g_dot4_four = on; }

extern "C" bool ops_index_score_dot4_paged(const float* q, const void* keys, const float* w, const int32_t* pos,
                                           uint32_t ratio, uint32_t max_n, uint32_t heads, uint32_t head_dim,
                                           uint32_t n_tok, float* score, uint32_t stride, uint32_t* fallbacks,
                                           const int32_t* block_table, uint32_t page_rows, void* stream) {
  if (!ratio || !max_n || max_n > stride || !heads || heads > (uint32_t) kWave || head_dim != (uint32_t) kDHd ||
      !n_tok || (block_table && !is_pow2(page_rows)))
    return false;
  const uint32_t shift = block_table ? ctz_u32(page_rows) : 0u;
  if (n_tok == 1 && !g_dot4_four) {  // decode's step: the one-token tile
    constexpr int span = kDTilesOne * 4 * kDRows;
    index_score_dot4_kernel<kDTilesOne, 1><<<dim3((max_n + span - 1) / span, 1), kDThreads, 0, st(stream)>>>(
        q, (const uint8_t*) keys, w, pos, ratio, heads, n_tok, score, stride, fallbacks, block_table, shift);
    return ok();
  }
  constexpr int span = kDTiles * kDRows;
  index_score_dot4_kernel<kDTiles, kDTok><<<dim3((max_n + span - 1) / span, (n_tok + kDTok - 1) / kDTok), kDThreads,
                                            0, st(stream)>>>(q, (const uint8_t*) keys, w, pos, ratio, heads, n_tok,
                                                             score, stride, fallbacks, block_table, shift);
  return ok();
}

extern "C" bool ops_index_score_dot4(const float* q, const void* keys, const float* w, const int32_t* pos,
                                     uint32_t ratio, uint32_t max_n, uint32_t heads, uint32_t head_dim, uint32_t n_tok,
                                     float* score, uint32_t stride, uint32_t* fallbacks, void* stream) {
  return ops_index_score_dot4_paged(q, keys, w, pos, ratio, max_n, heads, head_dim, n_tok, score, stride, fallbacks,
                                    nullptr, 0, stream);
}

extern "C" bool ops_index_score_dot4_runs(const OpsIndexRun* runs, uint32_t n_runs, uint32_t ratio, uint32_t heads,
                                          uint32_t head_dim, uint32_t stride, uint32_t* fallbacks, void* stream) {
  if (!runs || !n_runs || !ratio || !heads || heads > (uint32_t) kWave || head_dim != (uint32_t) kDHd) return false;
  uint32_t live = 0, last_live = 0;
  for (uint32_t i = 0; i < n_runs; i++) {
    if (!runs[i].q || !runs[i].keys || !runs[i].w || !runs[i].pos || !runs[i].score || !runs[i].n_tok ||
        runs[i].max_n > stride || (runs[i].block_table && !is_pow2(runs[i].page_rows)))
      return false;
    if (runs[i].max_n) live++, last_live = i;
  }
  if (!live) return true;
  if (live == 1) {
    const OpsIndexRun& r = runs[last_live];
    return ops_index_score_dot4_paged(r.q, r.keys, r.w, r.pos, ratio, r.max_n, heads, head_dim, r.n_tok, r.score,
                                      stride, fallbacks, r.block_table, r.page_rows, stream);
  }
  const hipStream_t ss = st(stream);
  OpsIndexRun buf[OPS_RUNS_MAX];
  uint32_t m = 0, max_tok = 0, max_n = 0;
  auto flush = [&]() -> bool {
    if (!m) return true;
    auto launch = [&](auto NTag) -> bool {
      constexpr uint32_t N = decltype(NTag)::value;
      IndexBatch<N> b{};
      for (uint32_t i = 0; i < m; i++) b.r[i] = {buf[i], buf[i].block_table ? ctz_u32(buf[i].page_rows) : 0u};
      if (max_tok == 1 && !g_dot4_four) {
        if (max_n <= 2048) {
          constexpr uint32_t span = 1 * 4 * kDRows;
          index_score_dot4_runs_kernel<1, 1, N><<<dim3((max_n + span - 1) / span, 1, m), kDThreads, 0, ss>>>(
              b, ratio, heads, stride, fallbacks);
        } else {
          constexpr uint32_t span = kDTilesOne * 4 * kDRows;
          index_score_dot4_runs_kernel<kDTilesOne, 1, N><<<dim3((max_n + span - 1) / span, 1, m), kDThreads, 0, ss>>>(
              b, ratio, heads, stride, fallbacks);
        }
      } else {
        constexpr uint32_t span = kDTiles * kDRows;
        index_score_dot4_runs_kernel<kDTiles, kDTok, N>
            <<<dim3((max_n + span - 1) / span, (max_tok + kDTok - 1) / kDTok, m), kDThreads, 0, ss>>>(
                b, ratio, heads, stride, fallbacks);
      }
      return ok();
    };
    const bool r = m <= 8 ? launch(std::integral_constant<uint32_t, 8>{})
                          : launch(std::integral_constant<uint32_t, OPS_RUNS_MAX>{});
    m = 0, max_tok = 0, max_n = 0;
    return r;
  };
  for (uint32_t i = 0; i < n_runs; i++) {
    if (!runs[i].max_n) continue;
    if (m == OPS_RUNS_MAX && !flush()) return false;
    buf[m++] = runs[i];
    if (runs[i].n_tok > max_tok) max_tok = runs[i].n_tok;
    if (runs[i].max_n > max_n) max_n = runs[i].max_n;
  }
  return flush();
}

extern "C" bool ops_index_score_rows_paged(const float* q, const void* keys, uint32_t keys_fmt, const float* w,
                                           const int32_t* pos, uint32_t ratio, const uint32_t* list,
                                           const uint32_t* n_list, uint32_t list_stride, uint32_t block, uint32_t heads,
                                           uint32_t head_dim, uint32_t n_tok, float* score, uint32_t stride,
                                           const int32_t* block_table, uint32_t page_rows, void* stream) {
  if (!ratio || !list || !n_list || !list_stride || !block || kIxRows % block || !heads || heads > (uint32_t) kWave ||
      !head_dim || !n_tok || (block_table && !is_pow2(page_rows)))
    return false;
  if (head_dim % kIxStep || keys_fmt > KV_FP4_POW2 || head_dim % kv_block((KvFmt) keys_fmt)) return false;
  const uint32_t shift = block_table ? ctz_u32(page_rows) : 0u;
  constexpr int threads = (kIxHeads * 1 / kIxR) * (kIxRows / kIxC);
  const uint32_t tiles = (uint32_t) (((uint64_t) list_stride * block + kIxRows - 1) / kIxRows);
  if (keys_fmt == KV_FP4_POW2)
    index_score_kernel<1, true, true><<<dim3(tiles, n_tok), threads, 0, st(stream)>>>(
        q, (const uint8_t*) keys, keys_fmt, w, pos, ratio, heads, head_dim, n_tok, score, stride, list, n_list,
        list_stride, block, nullptr, block_table, shift);
  else
    index_score_kernel<1, true, false><<<dim3(tiles, n_tok), threads, 0, st(stream)>>>(
        q, (const uint8_t*) keys, keys_fmt, w, pos, ratio, heads, head_dim, n_tok, score, stride, list, n_list,
        list_stride, block, nullptr, block_table, shift);
  return ok();
}

extern "C" bool ops_index_score_rows(const float* q, const void* keys, uint32_t keys_fmt, const float* w,
                                     const int32_t* pos, uint32_t ratio, const uint32_t* list, const uint32_t* n_list,
                                     uint32_t list_stride, uint32_t block, uint32_t heads, uint32_t head_dim,
                                     uint32_t n_tok, float* score, uint32_t stride, void* stream) {
  return ops_index_score_rows_paged(q, keys, keys_fmt, w, pos, ratio, list, n_list, list_stride, block, heads, head_dim,
                                    n_tok, score, stride, nullptr, 0, stream);
}

extern "C" bool ops_index_score_rows_runs(const OpsIndexRun* runs, uint32_t n_runs, uint32_t keys_fmt, uint32_t ratio,
                                          uint32_t list_stride, uint32_t block, uint32_t heads, uint32_t head_dim,
                                          uint32_t stride, void* stream) {
  if (!runs || !n_runs || !ratio || !list_stride || !block || kIxRows % block || !heads || heads > (uint32_t) kWave ||
      !head_dim || head_dim % kIxStep || keys_fmt > KV_FP4_POW2 || head_dim % kv_block((KvFmt) keys_fmt))
    return false;
  for (uint32_t i = 0; i < n_runs; i++)
    if (!runs[i].q || !runs[i].keys || !runs[i].w || !runs[i].pos || !runs[i].list || !runs[i].n_list ||
        !runs[i].score || !runs[i].n_tok || (runs[i].block_table && !is_pow2(runs[i].page_rows)))
      return false;
  if (n_runs == 1)
    return ops_index_score_rows_paged(runs[0].q, runs[0].keys, keys_fmt, runs[0].w, runs[0].pos, ratio, runs[0].list,
                                      runs[0].n_list, list_stride, block, heads, head_dim, runs[0].n_tok, runs[0].score,
                                      stride, runs[0].block_table, runs[0].page_rows, stream);
  constexpr int threads = (kIxHeads * 1 / kIxR) * (kIxRows / kIxC);
  const uint32_t tiles = (uint32_t) (((uint64_t) list_stride * block + kIxRows - 1) / kIxRows);
  const hipStream_t ss = st(stream);
  for (uint32_t a = 0; a < n_runs; a += OPS_RUNS_MAX) {
    const uint32_t c = n_runs - a < OPS_RUNS_MAX ? n_runs - a : OPS_RUNS_MAX;
    uint32_t max_tok = 0;
    for (uint32_t i = 0; i < c; i++)
      if (runs[a + i].n_tok > max_tok) max_tok = runs[a + i].n_tok;
    auto launch = [&](auto NTag) -> bool {
      constexpr uint32_t N = decltype(NTag)::value;
      IndexBatch<N> b{};
      for (uint32_t i = 0; i < c; i++)
        b.r[i] = {runs[a + i], runs[a + i].block_table ? ctz_u32(runs[a + i].page_rows) : 0u};
      if (keys_fmt == KV_FP4_POW2)
        index_score_rows_runs_kernel<true, N><<<dim3(tiles, max_tok, c), threads, 0, ss>>>(
            b, keys_fmt, ratio, list_stride, block, heads, head_dim, stride);
      else
        index_score_rows_runs_kernel<false, N><<<dim3(tiles, max_tok, c), threads, 0, ss>>>(
            b, keys_fmt, ratio, list_stride, block, heads, head_dim, stride);
      return ok();
    };
    const bool r = c <= 8 ? launch(std::integral_constant<uint32_t, 8>{})
                          : launch(std::integral_constant<uint32_t, OPS_RUNS_MAX>{});
    if (!r) return false;
  }
  return true;
}

// a token's set bits (its candidate blocks) as their indices, ascending: a block a token, each thread a run of words,
// their counts' prefix in thread order
constexpr int kListThreads = 256;
__global__ __launch_bounds__(kListThreads) void cand_list_kernel(const uint32_t* bits, uint32_t words, uint32_t* list,
                                                                  uint32_t list_stride, uint32_t* n_list) {
  __shared__ uint32_t at[kListThreads];
  const uint32_t t = blockIdx.x, tid = threadIdx.x;
  const uint32_t* b = bits + (uint64_t) t * words;
  const uint32_t per = (words + kListThreads - 1) / kListThreads, lo = tid * per, hi = min(words, lo + per);
  uint32_t n = 0;
  for (uint32_t i = lo; i < hi; i++) n += __popc(b[i]);
  at[tid] = n;
  __syncthreads();
  if (tid == 0) {
    uint32_t a = 0;
    for (int i = 0; i < kListThreads; i++) {
      const uint32_t x = at[i];
      at[i] = a, a += x;
    }
    n_list[t] = min(a, list_stride);
  }
  __syncthreads();
  uint32_t o = at[tid];
  uint32_t* l = list + (uint64_t) t * list_stride;
  for (uint32_t i = lo; i < hi; i++)
    for (uint32_t x = b[i]; x; x &= x - 1)
      if (o < list_stride) l[o++] = i * 32 + (uint32_t) __ffs(x) - 1;
}

extern "C" bool ops_cand_list(const uint32_t* bits, uint32_t words, uint32_t n_tok, uint32_t* list,
                              uint32_t list_stride, uint32_t* n_list, void* stream) {
  if (!bits || !words || !n_tok || !list || !list_stride || !n_list) return false;
  cand_list_kernel<<<n_tok, kListThreads, 0, st(stream)>>>(bits, words, list, list_stride, n_list);
  return ok();
}

extern "C" uint64_t ops_select_scratch(uint32_t n_tok, uint32_t k) {
  if (!n_tok || !k) return 0;
  const uint32_t nt = n_tok < sel::kChunkTok ? n_tok : sel::kChunkTok;
  return chunk_words(nt, k) * sizeof(uint32_t);
}

extern "C" bool ops_topk(const float* score, uint32_t stride, const int32_t* pos, uint32_t ratio, uint32_t k,
                         const uint32_t* keep, uint32_t block, uint32_t keep_words, uint32_t n_tok, int32_t* sel,
                         uint32_t sel_stride, int32_t* n_sel, void* scratch, uint64_t scratch_bytes, void* stream) {
  if (!ratio || !k || k > OPS_MAX_SELECT || k > sel_stride || !n_tok ||
      (keep && (!block || keep_words < ((stride + block - 1) / block + 31) / 32)))  // (its blocks rounded up: the
                                                                                  // last part one)
    return false;
  if (scratch && scratch_bytes >= chunk_words(n_tok, k) * sizeof(uint32_t) && chunked(n_tok, stride, k)) {
    uint32_t* ck = (uint32_t*) scratch;
    uint32_t* ci = ck + (uint64_t) n_tok * kChunks * k;
    uint32_t* cc = ci + (uint64_t) n_tok * kChunks * k;
    chunk_kernel<false><<<dim3(kChunks, n_tok), kSelectThreads, 0, st(stream)>>>(
        score, stride, pos, ratio, k, keep, block ? block : 1, keep_words, nullptr, 0, ck, ci, cc);
    if (!ok()) return false;
    merge_kernel<false><<<n_tok, kSelectThreads, 0, st(stream)>>>(score, stride, pos, ratio, k, block ? block : 1,
                                                                   keep_words, sel, sel_stride, n_sel, nullptr, ck, ci,
                                                                   cc);
    return ok();
  }
  select_kernel<false><<<n_tok, kSelectThreads, 0, st(stream)>>>(score, stride, pos, ratio, k, keep, block ? block : 1,
                                                                  keep_words, sel, sel_stride, n_sel, nullptr);
  return ok();
}

extern "C" bool ops_topk_rows(const float* score, uint32_t stride, const int32_t* pos, uint32_t ratio, uint32_t k,
                              const uint32_t* list, const uint32_t* n_list, uint32_t list_stride, uint32_t block,
                              uint32_t n_tok, int32_t* sel, uint32_t sel_stride, int32_t* n_sel, void* stream) {
  if (!ratio || !k || k > OPS_MAX_SELECT || k > sel_stride || !n_tok || !list || !n_list || !list_stride || !block)
    return false;
  select_kernel<false><<<n_tok, kSelectThreads, 0, st(stream)>>>(score, stride, pos, ratio, k, nullptr, block, 0, sel,
                                                                  sel_stride, n_sel, nullptr, list, n_list,
                                                                  list_stride);
  return ok();
}

extern "C" bool ops_cand_blocks(const float* score, uint32_t stride, const int32_t* pos, uint32_t ratio, uint32_t block,
                                uint32_t topk_blocks, uint32_t n_tok, uint32_t* keep, uint32_t keep_words,
                                void* scratch, uint64_t scratch_bytes, void* stream) {
  return ops_cand_blocks_max(score, stride, pos, ratio, block, topk_blocks, n_tok, keep, keep_words, nullptr, 0,
                             scratch, scratch_bytes, stream);
}

// a token's blocks' highest scores: each block's visible rows folded as Pick's key folds them (from -inf,
// fmaxf in row order: a +0 and a -0 met in the same order), a thread a block
__global__ void block_max_kernel(const float* score, uint32_t stride, const int32_t* pos, uint32_t ratio,
                                 uint32_t block, uint32_t n_tok, float* bmax, uint32_t bstride) {
  for (uint32_t t = blockIdx.y; t < n_tok; t += gridDim.y) {
    const uint32_t n = visible(pos, t, ratio), nb = (n + block - 1) / block;
    const float* sc = score + (uint64_t) t * stride;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < nb; i += gridDim.x * blockDim.x) {
      float m = -INFINITY;
      for (uint32_t c = i * block, e = c + block < n ? c + block : n; c < e; c++) m = fmaxf(m, sc[c]);
      bmax[(uint64_t) t * bstride + i] = m;
    }
  }
}

extern "C" bool ops_cand_blocks_max(const float* score, uint32_t stride, const int32_t* pos, uint32_t ratio,
                                    uint32_t block, uint32_t topk_blocks, uint32_t n_tok, uint32_t* keep,
                                    uint32_t keep_words, float* bmax, uint32_t bstride, void* scratch,
                                    uint64_t scratch_bytes, void* stream) {
  if (!ratio || !block || !topk_blocks || !n_tok || !keep || keep_words < ((stride + block - 1) / block + 31) / 32)
    return false;
  if (bmax && bstride < (stride + block - 1) / block) return false;
  if (bmax) {
    block_max_kernel<<<dim3(64, launches::grid_y(n_tok)), kThreads, 0, st(stream)>>>(score, stride, pos, ratio, block,
                                                                                     n_tok, bmax, bstride);
    if (!ok()) return false;
  }
  const uint32_t nb = (stride + block - 1) / block;
  if (scratch && scratch_bytes >= chunk_words(n_tok, topk_blocks) * sizeof(uint32_t) &&
      chunked(n_tok, nb, topk_blocks)) {
    uint32_t* ck = (uint32_t*) scratch;
    uint32_t* ci = ck + (uint64_t) n_tok * kChunks * topk_blocks;
    uint32_t* cc = ci + (uint64_t) n_tok * kChunks * topk_blocks;
    chunk_kernel<true><<<dim3(kChunks, n_tok), kSelectThreads, 0, st(stream)>>>(
        score, stride, pos, ratio, topk_blocks, nullptr, block, keep_words, bmax, bstride, ck, ci, cc);
    if (!ok()) return false;
    merge_kernel<true><<<n_tok, kSelectThreads, 0, st(stream)>>>(score, stride, pos, ratio, topk_blocks, block,
                                                                  keep_words, nullptr, 0, nullptr, keep, ck, ci, cc);
    return ok();
  }
  select_kernel<true><<<n_tok, kSelectThreads, 0, st(stream)>>>(score, stride, pos, ratio, topk_blocks, nullptr, block,
                                                                 keep_words, nullptr, 0, nullptr, keep, nullptr,
                                                                 nullptr, 0, bmax, bstride);
  return ok();
}
