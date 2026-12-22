// ops (include/osmos/gpu/ops.h): the reference kernels' activation roundings - act_quant's FP8, fp4_act_quant's
// FP4 - and BF16, each value as ref.py rounds it
#include <cmath>
#include "block.h"
#include "launch.h"

#include "kvload.h"
#include "paged.h"
#include "round.h"

extern "C" {
#include "osmos/gpu/ops.h"
}

namespace {

using launches::kThreads;
using launches::grid;
using launches::st;
using launches::ok;

using namespace rnd;

constexpr int kWave = 32;
constexpr int kWaves = kThreads / kWave;
constexpr float kFp4Max = 6.0f;          // E2M1's largest
constexpr int kE4m3ScaleFloorExp = -9;   // fp4_act_quant's E4M3-scale amax floor: 6 * 2^-9
constexpr int kPow2ScaleFloorExp = -126; // and its power-of-two one: 6 * 2^-126

unsigned wave_grid(uint64_t blocks) { return (unsigned) ((blocks + kWaves - 1) / kWaves); }

// a wave a block, a lane a value (fp4's longer blocks: lanes strided): the loads coalesced, the max round.h's xor tree
// packed (or NULL): rows of dim as kvfmt.h's KV_FP8 - a value's code at its place, a block's scale after the row's codes
__global__ void fp8_kernel(float* x, uint64_t blocks, uint8_t* packed, uint32_t dim) {
  static_assert(kWave == kRndWave, "round.h's wave");
  const uint64_t b = (uint64_t) blockIdx.x * kWaves + threadIdx.x / kWave;
  if (b >= blocks) return;
  const uint64_t i = b * kFp8Block + threadIdx.x % kWave;
  uint32_t code, scale;
  x[i] = fp8_block_coded(x[i], code, scale);
  if (packed) {
    uint8_t* row = packed + i / dim * kv_row_bytes(KV_FP8, dim);
    const uint32_t j = (uint32_t) (i % dim);
    row[j] = (uint8_t) code;
    if (j % kFp8Block == 0) row[dim + j / kFp8Block] = (uint8_t) scale;
  }
}

constexpr uint32_t kUe8m0Nan = 0xFF;

// a block of `block` values (at most a wave's: a lane a value); packed: rows of dim, two codes a byte (the even
// value's the low nibble), a block's scale after the row's codes - its E4M3 code (e4m3_scale) or its UE8M0
__global__ void fp4_kernel(float* x, uint64_t blocks, uint32_t block, bool e4m3_scale, uint8_t* packed,
                           uint32_t dim) {
  const uint64_t b = (uint64_t) blockIdx.x * kWaves + threadIdx.x / kWave;
  if (b >= blocks) return;
  float* v = x + b * block;
  const uint32_t lane = threadIdx.x % kWave;
  float amax = 0;
  bool nan_lane = false;
  for (uint32_t j = lane; j < block; j += kWave) {
    const float vj = v[j];
    nan_lane |= isnan(vj);
    amax = fmaxf(amax, fabsf(vj));
  }
  if (__any(nan_lane)) {
    for (uint32_t j = lane; j < block; j += kWave) v[j] = __builtin_nanf("");
    if (!packed) return;
    const uint64_t i = b * block + lane;
    uint8_t* row = packed + i / dim * kv_row_bytes(e4m3_scale ? KV_FP4_E4M3 : KV_FP4_POW2, dim);
    const uint32_t j = (uint32_t) (i % dim);
    if (lane < block && lane % 2 == 0) row[j / 2] = 0;
    if (lane == 0) row[dim / 2 + j / block] = (uint8_t) (e4m3_scale ? kE4m3Nan : kUe8m0Nan);
    return;
  }
  amax = wave_amax(amax);
  float s;
  if (e4m3_scale)
    s = e4m3(fmaxf(amax, kFp4Max * ldexpf(1.0f, kE4m3ScaleFloorExp)) / kFp4Max);
  else
    s = exp2f(ceilf(log2f(fmaxf(amax, kFp4Max * ldexpf(1.0f, kPow2ScaleFloorExp)) / kFp4Max)));
  uint32_t code = 0;
  for (uint32_t j = lane; j < block; j += kWave) {
    const float q = e2m1(fminf(fmaxf(v[j] / s, -kFp4Max), kFp4Max));
    v[j] = q * s, code = e2m1_code(q);
  }
  if (!packed) return;
  const uint32_t pair = __shfl_xor(code, 1, kWave);  // (a wave the whole block: every lane here)
  const uint64_t i = b * block + lane;
  uint8_t* row = packed + i / dim * kv_row_bytes(e4m3_scale ? KV_FP4_E4M3 : KV_FP4_POW2, dim);
  const uint32_t j = (uint32_t) (i % dim);
  if (lane < block && lane % 2 == 0) row[j / 2] = (uint8_t) (code | pair << 4);
  /* an E4M3 scale past E4M3's 448 (a block's amax past 6 x 448: none of the model's own) kept as E4M3's NaN, so its
     values read back NaN - loud (forward_greedy refuses a row with one), never a wrong value */
  if (lane == 0)
    row[dim / 2 + j / block] = (uint8_t) (e4m3_scale ? (s > kFp8Max ? kE4m3Nan : e4m3_code(s)) : ue8m0_code(s));
}

// 2 blocks of 16 values per 32-lane wave (halves grid size & eliminates 50% idle lanes on KV_FP4_E4M3)
__global__ void fp4_kernel_16(float* x, uint64_t blocks, bool e4m3_scale, uint8_t* packed, uint32_t dim) {
  const uint32_t lane = threadIdx.x % kWave, sub_b = lane >> 4, sl = lane & 15u;
  const uint64_t b = ((uint64_t) blockIdx.x * kWaves + threadIdx.x / kWave) * 2u + sub_b;
  const bool active = b < blocks;
  const float vj = active ? x[b * 16u + sl] : 0.0f;
  const uint32_t nan_mask = (uint32_t) __ballot(active && isnan(vj));
  const bool has_nan = (nan_mask & (sub_b ? 0xffff0000u : 0x0000ffffu)) != 0u;
  float amax = active ? fabsf(vj) : 0.0f;
#pragma unroll
  for (int off = 8; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor(amax, off, 16));
  const float s = (active && !has_nan)
                      ? (e4m3_scale
                             ? e4m3(fmaxf(amax, kFp4Max * ldexpf(1.0f, kE4m3ScaleFloorExp)) / kFp4Max)
                             : exp2f(ceilf(log2f(fmaxf(amax, kFp4Max * ldexpf(1.0f, kPow2ScaleFloorExp)) / kFp4Max))))
                      : 1.0f;
  const float q = (active && !has_nan) ? e2m1(fminf(fmaxf(vj / s, -kFp4Max), kFp4Max)) : 0.0f;
  const uint32_t code = (active && !has_nan) ? e2m1_code(q) : 0u;
  const uint32_t pair = __shfl_xor(code, 1, kWave);
  if (!active) return;
  if (has_nan) {
    x[b * 16u + sl] = __builtin_nanf("");
    if (!packed) return;
    const uint64_t i = b * 16u + sl;
    uint8_t* row = packed + i / dim * kv_row_bytes(e4m3_scale ? KV_FP4_E4M3 : KV_FP4_POW2, dim);
    const uint32_t j = (uint32_t) (i % dim);
    if ((sl & 1u) == 0u) row[j / 2] = 0;
    if (sl == 0u) row[dim / 2 + j / 16u] = (uint8_t) (e4m3_scale ? kE4m3Nan : kUe8m0Nan);
    return;
  }
  x[b * 16u + sl] = q * s;
  if (!packed) return;
  const uint64_t i = b * 16u + sl;
  uint8_t* row = packed + i / dim * kv_row_bytes(e4m3_scale ? KV_FP4_E4M3 : KV_FP4_POW2, dim);
  const uint32_t j = (uint32_t) (i % dim);
  if ((sl & 1u) == 0u) row[j / 2] = (uint8_t) (code | pair << 4);
  if (sl == 0u)
    row[dim / 2 + j / 16u] = (uint8_t) (e4m3_scale ? (s > kFp8Max ? kE4m3Nan : e4m3_code(s)) : ue8m0_code(s));
}

// Fused optional RMS + RoPE + FP4 round & pack per token in LDS (collapses 2-3 launches in DS4 compress_rows -> 1)
__global__ void rms_rope_fp4_kernel(const float* __restrict__ x, uint32_t dim, const float* __restrict__ w, float eps,
                                    uint32_t rd, const float* __restrict__ freqs, const int32_t* __restrict__ pos,
                                    uint32_t block, bool e4m3_scale, uint8_t* __restrict__ packed) {
  __shared__ float lds[kThreads];
  __shared__ float row[OPS_MAX_KV_DIM];
  const uint32_t t = blockIdx.x, tid = threadIdx.x;
  const float* xt = x + (uint64_t) t * dim;
  if (w) {
    float ss = 0.0f;
    for (uint32_t i = tid; i < dim; i += kThreads) {
      const float xi = xt[i];
      row[i] = xi;
      ss += xi * xi;
    }
    const float r = 1.0f / sqrtf(block_sum<kThreads>(ss, lds) / (float) dim + eps);
    for (uint32_t i = tid; i < dim; i += kThreads) row[i] = (row[i] * r) * w[i];
  } else {
    for (uint32_t i = tid; i < dim; i += kThreads) row[i] = xt[i];
  }
  __syncthreads();
  const uint32_t half = rd / 2, r0 = dim - rd;
  const int32_t p_tok = pos[t];
  for (uint32_t p = tid; p < half; p += kThreads) {
    float* v = row + r0 + 2 * p;
    const float ang = (float) p_tok * freqs[p];
    const float c = cosf(ang), sn = sinf(ang);
    const float a = v[0], b = v[1];
    v[0] = a * c - b * sn;
    v[1] = a * sn + b * c;
  }
  __syncthreads();
  const uint32_t lane = tid % kWave, wave = tid / kWave;
  uint8_t* out = packed + (uint64_t) t * kv_row_bytes(e4m3_scale ? KV_FP4_E4M3 : KV_FP4_POW2, dim);
  if (block == 16u) {
    const uint32_t sub_b = lane >> 4, sl = lane & 15u, nblks = dim / 16u;
    for (uint32_t wbase = wave * 2u; wbase < nblks; wbase += kWaves * 2u) {
      const uint32_t blk = wbase + sub_b;
      const bool active = blk < nblks;
      const uint32_t j = blk * 16u + sl;
      const float vj = active ? row[j] : 0.0f;
      const uint32_t nan_mask = (uint32_t) __ballot(active && isnan(vj));
      const bool has_nan = (nan_mask & (sub_b ? 0xffff0000u : 0x0000ffffu)) != 0u;
      float amax = active ? fabsf(vj) : 0.0f;
#pragma unroll
      for (int off = 8; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor(amax, off, 16));
      const float s =
          (active && !has_nan)
              ? (e4m3_scale
                     ? e4m3(fmaxf(amax, kFp4Max * ldexpf(1.0f, kE4m3ScaleFloorExp)) / kFp4Max)
                     : exp2f(ceilf(log2f(fmaxf(amax, kFp4Max * ldexpf(1.0f, kPow2ScaleFloorExp)) / kFp4Max))))
              : 1.0f;
      const float q = (active && !has_nan) ? e2m1(fminf(fmaxf(vj / s, -kFp4Max), kFp4Max)) : 0.0f;
      const uint32_t code = (active && !has_nan) ? e2m1_code(q) : 0u;
      const uint32_t pair = __shfl_xor(code, 1, kWave);
      if (!active) continue;
      if (has_nan) {
        if ((sl & 1u) == 0u) out[j / 2] = 0;
        if (sl == 0u) out[dim / 2 + blk] = (uint8_t) (e4m3_scale ? kE4m3Nan : kUe8m0Nan);
        continue;
      }
      if ((sl & 1u) == 0u) out[j / 2] = (uint8_t) (code | pair << 4);
      if (sl == 0u)
        out[dim / 2 + blk] = (uint8_t) (e4m3_scale ? (s > kFp8Max ? kE4m3Nan : e4m3_code(s)) : ue8m0_code(s));
    }
  } else {
    const uint32_t nblks = dim / 32u;
    for (uint32_t blk = wave; blk < nblks; blk += kWaves) {
      const uint32_t j = blk * 32u + lane;
      const float vj = row[j];
      if (__any(isnan(vj))) {
        if ((lane & 1u) == 0u) out[j / 2] = 0;
        if (lane == 0u) out[dim / 2 + blk] = (uint8_t) (e4m3_scale ? kE4m3Nan : kUe8m0Nan);
        continue;
      }
      const float amax = wave_amax(fabsf(vj));
      const float s = e4m3_scale
                          ? e4m3(fmaxf(amax, kFp4Max * ldexpf(1.0f, kE4m3ScaleFloorExp)) / kFp4Max)
                          : exp2f(ceilf(log2f(fmaxf(amax, kFp4Max * ldexpf(1.0f, kPow2ScaleFloorExp)) / kFp4Max)));
      const float q = e2m1(fminf(fmaxf(vj / s, -kFp4Max), kFp4Max));
      const uint32_t code = e2m1_code(q);
      const uint32_t pair = __shfl_xor(code, 1, kWave);
      if ((lane & 1u) == 0u) out[j / 2] = (uint8_t) (code | pair << 4);
      if (lane == 0u)
        out[dim / 2 + blk] = (uint8_t) (e4m3_scale ? (s > kFp8Max ? kE4m3Nan : e4m3_code(s)) : ue8m0_code(s));
    }
  }
}

// Fused multi-head forward RoPE + in-place FP4 (block=32, pow2 scale) for DS4 indexer queries (b->qix):
// caches rope_dim/2 (cos, sin) pairs in LDS per token and halves DRAM traffic (1 pass over qix instead of 2)
constexpr uint32_t kMaxRopeHalf = 256;
__global__ void rope_fp4_kernel(float* __restrict__ x, uint32_t heads, uint32_t head_dim, uint32_t rope_dim,
                                const float* __restrict__ freqs, const int32_t* __restrict__ pos) {
  __shared__ float s_cs[kMaxRopeHalf], s_sn[kMaxRopeHalf];
  const uint32_t t = blockIdx.y, tid = threadIdx.x;
  const uint32_t half_rd = rope_dim / 2, r0 = head_dim - rope_dim;
  const float p_tok = (float) pos[t];
  for (uint32_t p = tid; p < half_rd; p += kThreads) {
    const float ang = p_tok * freqs[p];
    s_cs[p] = cosf(ang), s_sn[p] = sinf(ang);
  }
  __syncthreads();
  const uint32_t lane = tid % kWave, wave = tid / kWave;
  const uint32_t row_len = heads * head_dim, per_row = row_len / 32u;
  float* xt = x + (uint64_t) t * row_len;
  for (uint32_t b = blockIdx.x * kWaves + wave; b < per_row; b += gridDim.x * kWaves) {
    const uint32_t c = b * 32u + lane;
    float v = xt[c];
    const uint32_t d = c % head_dim;
    if (d >= r0) {
      const float other = __shfl_xor(v, 1, kWave);
      const uint32_t idx = (d - r0) / 2;
      const float cs = s_cs[idx], sn = s_sn[idx];
      const float a = (lane & 1u) ? other : v, bb = (lane & 1u) ? v : other;
      v = (lane & 1u) ? a * sn + bb * cs : a * cs - bb * sn;
    }
    if (__any(isnan(v))) {
      xt[c] = __builtin_nanf("");
      continue;
    }
    const float amax = wave_amax(fabsf(v));
    const float s = exp2f(ceilf(log2f(fmaxf(amax, kFp4Max * ldexpf(1.0f, kPow2ScaleFloorExp)) / kFp4Max)));
    const float q = e2m1(fminf(fmaxf(v / s, -kFp4Max), kFp4Max));
    xt[c] = q * s;
  }
}

// values on a format's grid already (each its code's value times one scale a block: another's rounding, the
// oracle's) packed so each reads back as itself: a wave a block (at most 32: a lane a value), the block's scale the
// largest whose every value is its code's value times it, exactly - E4M3's 126 finite scales, or a power of two's
// 254. a block with none (not on the grid) packs NaN's code (E4M3's 0x7F, UE8M0's 0xFF): its values read back NaN
__global__ void pack_kernel(uint32_t fmt, const float* src, uint64_t blocks, uint32_t block, uint32_t dim,
                            uint8_t* dst) {
  const uint64_t b = (uint64_t) blockIdx.x * kWaves + threadIdx.x / kWave;
  if (b >= blocks) return;
  const uint32_t lane = threadIdx.x % kWave;
  const uint64_t i = b * block + lane;
  const bool mine = lane < block;
  const float v = mine ? src[i] : 0.0f;
  const bool e4m3_scale = fmt == KV_FP4_E4M3, fp8 = fmt == KV_FP8;
  const int n_codes = e4m3_scale ? 0x7F : kUe8m0Nan;  // the finite scales, codes 0 .. n - 1
  uint32_t scale = e4m3_scale ? kE4m3Nan : kUe8m0Nan, code = 0;
  for (int c = n_codes - 1; c >= 0; c--) {
    const float s = e4m3_scale ? e4m3_value((uint32_t) c) : ue8m0_value((uint32_t) c);
    if (!(s > 0.0f) || !isfinite(s)) continue;
    const float q = v / s;
    const float back = fp8 ? e4m3(fminf(fmaxf(q, -kFp8Max), kFp8Max)) : e2m1(fminf(fmaxf(q, -kFp4Max), kFp4Max));
    const bool exact = !mine || (fabsf(q) <= (fp8 ? kFp8Max : kFp4Max) && back * s == v &&
                                 signbit(back * s) == signbit(v));
    if (__all(exact)) {
      scale = (uint32_t) c, code = fp8 ? e4m3_code(back) : e2m1_code(back);
      break;
    }
  }
  uint8_t* row = dst + i / dim * kv_row_bytes((KvFmt) fmt, dim);
  const uint32_t j = (uint32_t) (i % dim);
  if (fp8) {
    if (mine) row[j] = (uint8_t) code;
    if (!lane) row[dim + j / block] = (uint8_t) scale;
    return;
  }
  const uint32_t pair = __shfl_xor(code, 1, kWave);
  if (mine && lane % 2 == 0) row[j / 2] = (uint8_t) (code | pair << 4);
  if (!lane) row[dim / 2 + j / block] = (uint8_t) scale;
}

// four values a thread, 2D grid (quads_per_row, rows): zero 64-bit div/mod, compile-time format
template <uint32_t FMT>
__global__ void unpack_kernel(const uint8_t* __restrict__ src, uint64_t rows, uint32_t dim, uint32_t qpr,
                              const int32_t* __restrict__ block_table, uint32_t page_shift, float* __restrict__ dst) {
  const uint32_t q = blockIdx.x * kThreads + threadIdx.x;
  if (q >= qpr) return;
  const uint32_t d = q * 4u;
  const uint64_t rb = kv_row_bytes((KvFmt) FMT, dim);
  for (uint64_t r = blockIdx.y; r < rows; r += gridDim.y) {
    const uint64_t pr = paged::phys_row((uint32_t) r, block_table, page_shift);
    *(kv::f4*) (dst + r * dim + d) = kv::load4(FMT, src + pr * rb, dim, d);
  }
}

__global__ void bf16_kernel(float* x, uint64_t n) {
  const uint64_t i = (uint64_t) blockIdx.x * kThreads + threadIdx.x;
  if (i < n) x[i] = bf16_round(x[i]);
}

}  // namespace

// a packed format's rows: dim whole blocks, n whole rows; the FP4 blocks a wave's at most (packed: a lane a value)
static bool rows_ok(uint64_t n, uint32_t dim, uint32_t block) {
  return dim && dim % block == 0 && dim % 4 == 0 && n % dim == 0 && block <= (uint32_t) kWave;
}

extern "C" bool ops_fp4_round(float* x, uint64_t n, uint32_t block, bool e4m3_scale, void* packed, uint32_t dim,
                              void* stream) {
  if (!x || !n || !block || n % block) return false;
  if (packed && (!rows_ok(n, dim, block) || block != (e4m3_scale ? KV_FP4_E4M3_BLOCK : KV_FP4_POW2_BLOCK)))
    return false;
  const uint64_t blocks = n / block;
  if (block == 16u)
    fp4_kernel_16<<<wave_grid((blocks + 1) / 2), kThreads, 0, st(stream)>>>(x, blocks, e4m3_scale, (uint8_t*) packed,
                                                                            dim);
  else
    fp4_kernel<<<wave_grid(blocks), kThreads, 0, st(stream)>>>(x, blocks, block, e4m3_scale, (uint8_t*) packed, dim);
  return ok();
}

extern "C" bool ops_rms_rope_fp4(const float* x, uint32_t dim, const float* w, float eps, uint32_t rope_dim,
                                 const float* freqs, const int32_t* pos, uint32_t block, bool e4m3_scale,
                                 uint32_t n_tok, void* packed, void* stream) {
  if (!x || !packed || !pos || !n_tok || !dim || dim > OPS_MAX_KV_DIM || dim % block || dim % 4 ||
      !launches::eps_ok(eps) || (block != 16u && block != 32u) ||
      block != (e4m3_scale ? KV_FP4_E4M3_BLOCK : KV_FP4_POW2_BLOCK) ||
      (rope_dim && (!freqs || rope_dim > dim || rope_dim % 2)))
    return false;
  rms_rope_fp4_kernel<<<n_tok, kThreads, 0, st(stream)>>>(x, dim, w, eps, rope_dim, freqs, pos, block, e4m3_scale,
                                                          (uint8_t*) packed);
  return ok();
}

extern "C" bool ops_rope_fp4(float* x, uint32_t heads, uint32_t head_dim, uint32_t rope_dim, const float* freqs,
                             const int32_t* pos, uint32_t n_tok, void* stream) {
  if (!x || !pos || (rope_dim && !freqs) || !heads || !head_dim || head_dim % 32u || rope_dim > head_dim ||
      rope_dim % 2u || (head_dim - rope_dim) % 32u || rope_dim / 2u > kMaxRopeHalf || !n_tok ||
      n_tok > launches::kMaxGridY)
    return false;
  const uint32_t per_row = heads * (head_dim / 32u);
  const uint32_t gx = n_tok >= 16u ? 1u : ((per_row + kWaves - 1u) / kWaves);
  rope_fp4_kernel<<<dim3(gx, n_tok), kThreads, 0, st(stream)>>>(x, heads, head_dim, rope_dim, freqs, pos);
  return ok();
}

extern "C" bool ops_fp8_round(float* x, uint64_t n, void* packed, uint32_t dim, void* stream) {
  if (!x || !n || n % kFp8Block || (packed && !rows_ok(n, dim, kFp8Block))) return false;
  fp8_kernel<<<wave_grid(n / kFp8Block), kThreads, 0, st(stream)>>>(x, n / kFp8Block, (uint8_t*) packed, dim);
  return ok();
}

extern "C" bool ops_kv_pack(uint32_t fmt, const float* src, uint64_t rows, uint32_t dim, void* dst, void* stream) {
  if (!src || !dst || fmt < KV_FP8 || fmt > KV_FP4_POW2 || !rows || !rows_ok(rows * dim, dim, kv_block((KvFmt) fmt)))
    return false;
  const uint32_t block = kv_block((KvFmt) fmt);
  const uint64_t blocks = rows * dim / block;
  pack_kernel<<<wave_grid(blocks), kThreads, 0, st(stream)>>>(fmt, src, blocks, block, dim, (uint8_t*) dst);
  return ok();
}

extern "C" bool ops_kv_unpack_paged(uint32_t fmt, const void* src, uint64_t rows, uint32_t dim,
                                    const int32_t* block_table, uint32_t page_rows, float* dst, void* stream) {
  if (fmt > KV_FP4_POW2 || !src || !dst || !rows || !dim || dim % kv_block((KvFmt) fmt) || dim % 4) return false;
  if (block_table && !paged::is_pow2(page_rows)) return false;
  const uint32_t qpr = dim / 4u, gx = (qpr + kThreads - 1u) / kThreads;
  const uint32_t gy = rows < launches::kMaxGridY ? (uint32_t) rows : launches::kMaxGridY;
  const uint32_t shift = block_table ? paged::ctz_u32(page_rows) : 0u;
  const hipStream_t ss = st(stream);
  switch (fmt) {
    case KV_F32:
      unpack_kernel<KV_F32><<<dim3(gx, gy), kThreads, 0, ss>>>((const uint8_t*) src, rows, dim, qpr, block_table, shift,
                                                               dst);
      break;
    case KV_FP8:
      unpack_kernel<KV_FP8><<<dim3(gx, gy), kThreads, 0, ss>>>((const uint8_t*) src, rows, dim, qpr, block_table, shift,
                                                               dst);
      break;
    case KV_FP4_E4M3:
      unpack_kernel<KV_FP4_E4M3><<<dim3(gx, gy), kThreads, 0, ss>>>((const uint8_t*) src, rows, dim, qpr, block_table,
                                                                    shift, dst);
      break;
    case KV_FP4_POW2:
      unpack_kernel<KV_FP4_POW2><<<dim3(gx, gy), kThreads, 0, ss>>>((const uint8_t*) src, rows, dim, qpr, block_table,
                                                                    shift, dst);
      break;
    default: return false;
  }
  return ok();
}

extern "C" bool ops_kv_unpack(uint32_t fmt, const void* src, uint64_t rows, uint32_t dim, float* dst, void* stream) {
  return ops_kv_unpack_paged(fmt, src, rows, dim, nullptr, 0, dst, stream);
}

extern "C" bool ops_round_bf16(float* x, uint64_t n, void* stream) {
  if (!x || !n) return false;
  bf16_kernel<<<grid(n), kThreads, 0, st(stream)>>>(x, n);
  return ok();
}

