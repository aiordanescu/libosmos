// the lane's experts over int8 inputs (kernels/lane.h's contract; include/osmos/gpu/q8.h): group/gate_up kernels
// over q8_codes.h's per-block int8 decoders.
#pragma once
#include "m5_act.h"
#include "q8_codes.h"
#include "q8_round.h"

namespace q8 {

// the fused gate + up's activation on the two sums of output row r: the lane's (lane_swiglu, its weight scale[win ? win[r]
// : r], NULL 1) or Inkling's (each sum times its row's tensor scale sg[r] / su[r], then gcap tanh(g / gcap) sigmoid(g)
// (ucap tanh(u / ucap)) - ink2's swiglu_of, the weights at its sum). the matvec's and the matmul's the same function:
// the same bits
enum Act { kActLane = 0, kActInk2 = 1 };
struct ActArgs {
  const float* scale;
  const int32_t* win;
  float lim;
  const float *sg, *su;
  float gcap, ucap;
};
__device__ inline float activate_lane(float g, float u, const ActArgs& a, uint32_t r) {
  return lane_swiglu(g, u, a.lim, a.scale ? a.scale[a.win ? a.win[r] : r] : 1.0f);
}
__device__ inline float activate(int kind, float g, float u, const ActArgs& a, uint32_t r) {
  if (kind == kActInk2) {
    const float gv = g * a.sg[r], uv = u * a.su[r];
    return a.gcap * tanhf(gv / a.gcap) * (1.0f / (1.0f + expf(-gv))) * (a.ucap * tanhf(uv / a.ucap));
  }
  return activate_lane(g, u, a, r);
}

// round one 32-value block across a wave (lane i holds value i) into q_blk[0..31] and *d_blk (NaN-safe)
__device__ inline void round_wave(float v, int lane, int8_t* q_blk, float* d_blk) {
  q8r::wave_round(v, lane, q_blk, d_blk);
}

// a launch's NT input rows for output rows r0 .. r0 + NT - 1: row r's own (xin NULL), else row xin[r] (a token's row,
// rounded once for all its experts); the rows past the count read as the count's last - summed, never stored - so no
// table entry past it is read
template <int NT>
__device__ inline void in_rows(const int32_t* xin, uint32_t r0, uint32_t cnt, uint32_t* xr) {
#pragma unroll
  for (int t = 0; t < NT; t++) {
    const uint32_t r = r0 + ((uint32_t) t < cnt ? (uint32_t) t : cnt - 1);
    xr[t] = xin ? (uint32_t) xin[r] : r;
  }
}

constexpr int32_t kSelAllHi = 0x7fffffff;
constexpr int kFusedWaves = 16;
// On CUDA (sm_120), 512 threads/block (kFusedWaves=16) caps register allocation at 128 regs/thread, causing
// MAX_NT > 4 fused gate+up kernels to spill 136-384 B/thread to local memory. Running 8 waves/block (256 threads,
// 4 rows/wave across 2 passes) lifts the per-thread register cap to 255 -> 0 stack spills at exact 0-ULP!
#if defined(__CUDACC__)
template <int MAX_NT>
constexpr int kMultiFusedWaves = MAX_NT > 4 ? 8 : kFusedWaves;
#else
template <int MAX_NT>
constexpr int kMultiFusedWaves = kFusedWaves;
#endif

template <int NT> constexpr int kGroupWaves = NT <= 4 ? kFullWaves : (NT <= 8 ? 12 : 8);
template <quant::Type T, int NT>
constexpr int kGateUpWaves =
    NT <= 2 ? kFullWaves : (NT <= 8 ? (kQuarters<T> && NT >= 4 ? 8 : 12) : (kQuarters<T> ? 6 : 8));

// Shared single-matrix int8 matvec body over L lanes/row (used by group_tok_kernel, multi_16, multi_32)
template <quant::Type T, int NT, int L, int P_OVERRIDE = 0, bool USE_SH_XR = false>
__device__ inline __attribute__((always_inline)) void group_tok_body(
    const uint8_t* __restrict__ rb, uint32_t row, uint32_t rows, uint32_t cols, uint32_t nblk, uint32_t r0, int32_t cm,
    const int32_t* __restrict__ xin, const int8_t* __restrict__ q, const float* __restrict__ d, float* __restrict__ y,
    uint32_t ys, const uint32_t* sh_xr = nullptr) {
  constexpr int P = P_OVERRIDE ? P_OVERRIDE : (NT < 4 ? NT : 4);
  const int ll = (threadIdx.x & (kWave - 1)) & (L - 1);
  uint32_t xr[USE_SH_XR ? 1 : NT];
  if constexpr (!USE_SH_XR) in_rows<NT>(xin, r0, (uint32_t) cm, xr);
  float acc[NT];
#pragma unroll
  for (int t = 0; t < NT; t++) acc[t] = 0.0f;
  for (uint32_t s = ll; s < nblk; s += L) {
    Codes c;
    codes<T>(rb + (s / kBlocksPer<T>) * quant::Block<T>::bytes, (int) (s % kBlocksPer<T>), c);
#pragma unroll
    for (int t0 = 0; t0 < NT; t0 += P) {
      int4 a[P], b[P];
      float xd[P];
#pragma unroll
      for (int i = 0; i < P; i++) {
        if (t0 + i < NT) {
          const uint32_t xri = USE_SH_XR ? sh_xr[t0 + i] : xr[t0 + i];
          const int4* xp = (const int4*) (q + (uint64_t) xri * cols + (uint64_t) s * LANE_Q8_VALUES);
          a[i] = xp[0], b[i] = xp[1];
          xd[i] = d[(uint64_t) xri * nblk + s];
        }
      }
#pragma unroll
      for (int i = 0; i < P; i++) {
        if (t0 + i < NT) {
          const int x[kWords] = {a[i].x, a[i].y, a[i].z, a[i].w, b[i].x, b[i].y, b[i].z, b[i].w};
          acc[t0 + i] = fmaf(xd[i], block_sum<T>(c, x), acc[t0 + i]);
        }
      }
    }
  }
#pragma unroll
  for (int t = 0; t < NT; t++) {
    float v = acc[t];
    for (int o = L / 2; o > 0; o >>= 1) v += __shfl_xor(v, o, kWave);
    if (ll == 0 && row < rows && t < cm) y[(uint64_t) (r0 + t) * ys + row] = v;
  }
}

// Shared paired gate+up int8 K-loop + lane reduction over L lanes/row (used by gate_up_kernel & gate_up_fused_body_16)
template <quant::Type T, int NT, int L, int P_OVERRIDE = 0, bool USE_SH_XR = false>
__device__ inline __attribute__((always_inline)) void gate_up_dot(
    const uint8_t* __restrict__ rg, const uint8_t* __restrict__ ru, uint32_t cols, uint32_t nblk, uint32_t r0,
    int32_t cm, const int32_t* __restrict__ xin, const int8_t* __restrict__ q, const float* __restrict__ d,
    float (&ag)[NT], float (&au)[NT], const uint32_t* sh_xr = nullptr) {
  constexpr int P = P_OVERRIDE ? P_OVERRIDE : (NT < 2 ? NT : 2);
  const int ll = (threadIdx.x & (kWave - 1)) & (L - 1);
  uint32_t xr[USE_SH_XR ? 1 : NT];
  if constexpr (!USE_SH_XR) in_rows<NT>(xin, r0, (uint32_t) cm, xr);
#pragma unroll
  for (int t = 0; t < NT; t++) ag[t] = au[t] = 0.0f;
  for (uint32_t s = ll; s < nblk; s += L) {
    Codes cg, cu;
    const uint64_t at = (s / kBlocksPer<T>) * quant::Block<T>::bytes;
    const int sub = (int) (s % kBlocksPer<T>);
    codes<T>(rg + at, sub, cg);
    codes<T>(ru + at, sub, cu);
#pragma unroll
    for (int t0 = 0; t0 < NT; t0 += P) {
      int4 a[P], b[P];
      float xd[P];
#pragma unroll
      for (int i = 0; i < P; i++) {
        if (t0 + i < NT) {
          const uint32_t xri = USE_SH_XR ? sh_xr[t0 + i] : xr[t0 + i];
          const int4* xp = (const int4*) (q + (uint64_t) xri * cols + (uint64_t) s * LANE_Q8_VALUES);
          a[i] = xp[0], b[i] = xp[1];
          xd[i] = d[(uint64_t) xri * nblk + s];
        }
      }
#pragma unroll
      for (int i = 0; i < P; i++) {
        if (t0 + i < NT) {
          const int x[kWords] = {a[i].x, a[i].y, a[i].z, a[i].w, b[i].x, b[i].y, b[i].z, b[i].w};
          int qsum[4] = {0, 0, 0, 0};
          if constexpr (kQuarters<T>)
            for (int k = 0; k < 4; k++) qsum[k] = dot4(0x01010101, x[2 * k + 1], dot4(0x01010101, x[2 * k], 0));
          ag[t0 + i] = fmaf(xd[i], block_sum<T>(cg, x, qsum), ag[t0 + i]);
          au[t0 + i] = fmaf(xd[i], block_sum<T>(cu, x, qsum), au[t0 + i]);
        }
      }
    }
  }
#pragma unroll
  for (int t = 0; t < NT; t++)
    for (int o = L / 2; o > 0; o >>= 1) ag[t] += __shfl_xor(ag[t], o, kWave), au[t] += __shfl_xor(au[t], o, kWave);
}

// matrix blockIdx.y: G = 32 / L rows a wave, L = LANE_Q8_LANES(cols) lanes a row; (lo, hi] runtime count filter
template <quant::Type T, int NT, int L>
__global__ __launch_bounds__(kWave* kWavesPerBlock) osmos_waves_per_eu(kGroupWaves<NT>)
void group_tok_kernel(const uint8_t* const* __restrict__ w, const int32_t* __restrict__ cnt,
                      const int32_t* __restrict__ xrow, const int32_t* __restrict__ xin, uint32_t rows, uint32_t cols,
                      const int8_t* __restrict__ q, const float* __restrict__ d, float* __restrict__ y, uint32_t ys,
                      int32_t lo, int32_t hi) {
  constexpr int G = kWave / L;
  const int lane = threadIdx.x & (kWave - 1);
  const uint32_t m = blockIdx.y, row = (blockIdx.x * kWavesPerBlock + (threadIdx.x >> 5)) * G + lane / L;
  const int32_t cm = cnt[m];
  if (cm <= lo || cm > hi) return;
  const uint32_t nblk = cols / LANE_Q8_VALUES, r0 = (uint32_t) xrow[m];
  const uint8_t* rb = w[m] + (uint64_t) (row < rows ? row : 0) * row_bytes<T>(cols);
  group_tok_body<T, NT, L>(rb, row, rows, cols, nblk, r0, cm, xin, q, d, y, ys);
}

// gate and up at once, then activation into F32 h (unfused fallback when fused LDS round is not used)
template <quant::Type T, int NT, int L>
__global__ __launch_bounds__(kWave* kWavesPerBlock) osmos_waves_per_eu(kGateUpWaves<T, NT>)
void gate_up_kernel(const uint8_t* const* __restrict__ wg, const uint8_t* const* __restrict__ wu,
                    const int32_t* __restrict__ cnt, const int32_t* __restrict__ xrow, const int32_t* __restrict__ xin,
                    uint32_t rows, uint32_t cols, const int8_t* __restrict__ q, const float* __restrict__ d,
                    int act_kind, ActArgs act, float* __restrict__ h, uint32_t hs, int32_t lo, int32_t hi) {
  constexpr int G = kWave / L;
  const int lane = threadIdx.x & (kWave - 1), ll = lane & (L - 1);
  const uint32_t m = blockIdx.y, row = (blockIdx.x * kWavesPerBlock + (threadIdx.x >> 5)) * G + lane / L;
  const int32_t cm = cnt[m];
  if (cm <= lo || cm > hi) return;
  const uint32_t nblk = cols / LANE_Q8_VALUES, r0 = (uint32_t) xrow[m];
  const uint64_t off = (uint64_t) (row < rows ? row : 0) * row_bytes<T>(cols);
  float ag[NT], au[NT];
  gate_up_dot<T, NT, L>(wg[m] + off, wu[m] + off, cols, nblk, r0, cm, xin, q, d, ag, au);
#pragma unroll
  for (int t = 0; t < NT; t++)
    if (ll == 0 && row < rows && t < cm)
      h[(uint64_t) (r0 + t) * hs + row] = activate(act_kind, ag[t], au[t], act, r0 + t);
}

// L=16 multi-count single-launch down/up kernel (MAX_NT in {4, 8, 16}; sh_xr eliminates SGPR spills at MAX_NT=16)
template <quant::Type T, int MAX_NT, int WAVES_EU>
__global__ __launch_bounds__(kWave* kWavesPerBlock) osmos_waves_per_eu(WAVES_EU)
void group_tok_multi_16_kernel(const uint8_t* const* __restrict__ w, const int32_t* __restrict__ cnt,
                               const int32_t* __restrict__ xrow, const int32_t* __restrict__ xin, uint32_t rows,
                               uint32_t cols, const int8_t* __restrict__ q, const float* __restrict__ d,
                               float* __restrict__ y, uint32_t ys, int32_t lo, int32_t hi) {
  static_assert(MAX_NT >= 4, "group_tok_multi_16_kernel: MAX_NT >= 4");
  constexpr bool kShXr = MAX_NT > 8;
  const uint32_t m = blockIdx.y;
  const int32_t cm = cnt[m];
  if (cm <= lo || cm > hi) return;
  __shared__ uint32_t sh_xr[kShXr ? MAX_NT : 1];
  const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
  const uint32_t row = (blockIdx.x * kWavesPerBlock + wave) * 2u + (lane >> 4);
  const uint32_t nblk = cols / LANE_Q8_VALUES, r0 = (uint32_t) xrow[m];
  const uint8_t* rb = w[m] + (uint64_t) (row < rows ? row : 0) * row_bytes<T>(cols);
  const uint32_t* xr_ptr = kShXr ? sh_xr : nullptr;
  if constexpr (kShXr) {
    if (threadIdx.x < (uint32_t) MAX_NT) {
      const uint32_t r = r0 + (threadIdx.x < (uint32_t) cm ? threadIdx.x : (uint32_t) cm - 1u);
      sh_xr[threadIdx.x] = xin ? (uint32_t) xin[r] : r;
    }
    __syncthreads();
  }
  if (cm == 1) {
    group_tok_body<T, 1, 16, 0, kShXr>(rb, row, rows, cols, nblk, r0, cm, xin, q, d, y, ys, xr_ptr);
  } else if (cm == 2) {
    group_tok_body<T, 2, 16, 0, kShXr>(rb, row, rows, cols, nblk, r0, cm, xin, q, d, y, ys, xr_ptr);
  } else if (cm <= 4 || MAX_NT <= 4) {
    group_tok_body<T, 4, 16, 0, kShXr>(rb, row, rows, cols, nblk, r0, cm, xin, q, d, y, ys, xr_ptr);
  } else if constexpr (MAX_NT > 4) {
    if (cm <= 8 || MAX_NT <= 8) {
      group_tok_body<T, 8, 16, 2, kShXr>(rb, row, rows, cols, nblk, r0, cm, xin, q, d, y, ys, xr_ptr);
    } else if constexpr (MAX_NT > 8) {
      if (cm <= 12)
        group_tok_body<T, 12, 16, 1, kShXr>(rb, row, rows, cols, nblk, r0, cm, xin, q, d, y, ys, xr_ptr);
      else
        group_tok_body<T, 16, 16, 1, kShXr>(rb, row, rows, cols, nblk, r0, cm, xin, q, d, y, ys, xr_ptr);
    }
  }
}

// L=32 multi-count single-launch down/up kernel (MAX_NT in {4, 8, 16}; collapses 4-6 launches/layer to 1-2)
template <quant::Type T, int MAX_NT, int WAVES_EU>
__global__ __launch_bounds__(kWave* kWavesPerBlock) osmos_waves_per_eu(WAVES_EU)
void group_tok_multi_32_kernel(const uint8_t* const* __restrict__ w, const int32_t* __restrict__ cnt,
                               const int32_t* __restrict__ xrow, const int32_t* __restrict__ xin, uint32_t rows,
                               uint32_t cols, const int8_t* __restrict__ q, const float* __restrict__ d,
                               float* __restrict__ y, uint32_t ys, int32_t lo, int32_t hi) {
  static_assert(MAX_NT >= 4, "group_tok_multi_32_kernel: MAX_NT >= 4");
  constexpr bool kShXr = MAX_NT > 8;
  const uint32_t m = blockIdx.y;
  const int32_t cm = cnt[m];
  if (cm <= lo || cm > hi) return;
  __shared__ uint32_t sh_xr[kShXr ? MAX_NT : 1];
  const int wave = threadIdx.x >> 5;
  const uint32_t row = blockIdx.x * kWavesPerBlock + (uint32_t) wave;
  const uint32_t nblk = cols / LANE_Q8_VALUES, r0 = (uint32_t) xrow[m];
  const uint8_t* rb = w[m] + (uint64_t) (row < rows ? row : 0) * row_bytes<T>(cols);
  const uint32_t* xr_ptr = kShXr ? sh_xr : nullptr;
  if constexpr (kShXr) {
    if (threadIdx.x < (uint32_t) MAX_NT) {
      const uint32_t r = r0 + (threadIdx.x < (uint32_t) cm ? threadIdx.x : (uint32_t) cm - 1u);
      sh_xr[threadIdx.x] = xin ? (uint32_t) xin[r] : r;
    }
    __syncthreads();
  }
  if (cm == 1) {
    group_tok_body<T, 1, 32, 0, kShXr>(rb, row, rows, cols, nblk, r0, cm, xin, q, d, y, ys, xr_ptr);
  } else if (cm == 2) {
    group_tok_body<T, 2, 32, 0, kShXr>(rb, row, rows, cols, nblk, r0, cm, xin, q, d, y, ys, xr_ptr);
  } else if (cm <= 4 || MAX_NT <= 4) {
    group_tok_body<T, 4, 32, 0, kShXr>(rb, row, rows, cols, nblk, r0, cm, xin, q, d, y, ys, xr_ptr);
  } else if constexpr (MAX_NT > 4) {
    if (cm <= 8 || MAX_NT <= 8) {
      group_tok_body<T, 8, 32, 2, kShXr>(rb, row, rows, cols, nblk, r0, cm, xin, q, d, y, ys, xr_ptr);
    } else if constexpr (MAX_NT > 8) {
      if (cm <= 12)
        group_tok_body<T, 12, 32, 1, kShXr>(rb, row, rows, cols, nblk, r0, cm, xin, q, d, y, ys, xr_ptr);
      else
        group_tok_body<T, 16, 32, 1, kShXr>(rb, row, rows, cols, nblk, r0, cm, xin, q, d, y, ys, xr_ptr);
    }
  }
}

// L=16 single-matrix fused exp_up + clamped_relu2 * scale + LDS Q8_0 round (2-part MoE e.g. m5):
// 0-ULP bit-identical to q8_group_by_count + m5_clamped_relu2_q8, eliminating F32 eg_u DRAM round-trip & launch.
template <quant::Type T, int NT, int P_OVERRIDE = 0, int WAVES = kFusedWaves, bool USE_SH_XR = false>
__device__ inline __attribute__((always_inline)) void up_crelu2_fused_body_16(
    const uint8_t* __restrict__ w_m, uint32_t row0, uint32_t rows, uint32_t cols, uint32_t nblk, uint32_t r0,
    int32_t cm, const int32_t* __restrict__ xin, const int8_t* __restrict__ q, const float* __restrict__ d,
    float clamp_scale, float inv_clamp, const float* __restrict__ scale, int8_t* __restrict__ hq,
    float* __restrict__ hqd, float (*lds_h)[32], const uint32_t* sh_xr = nullptr) {
  static_assert(WAVES == 16 || WAVES == 8, "up_crelu2_fused_body_16: WAVES in {8, 16}");
  constexpr int kPasses = 16 / WAVES;
  constexpr int P = P_OVERRIDE ? P_OVERRIDE : (NT < 4 ? NT : 4);
  const int lane = threadIdx.x & 31, ll = lane & 15, wave = threadIdx.x >> 5;
  const uint64_t rbytes = row_bytes<T>(cols);
  uint32_t xr[USE_SH_XR ? 1 : NT];
  if constexpr (!USE_SH_XR) in_rows<NT>(xin, r0, (uint32_t) cm, xr);
#if defined(__CUDACC__)
#pragma unroll 1
#else
#pragma unroll
#endif
  for (int p = 0; p < kPasses; p++) {
    const uint32_t local_row = (uint32_t) ((p * WAVES + wave) * 2) + (uint32_t) (lane >> 4);
    const uint32_t row = row0 + local_row;
    const uint8_t* rb = w_m + (uint64_t) (row < rows ? row : 0u) * rbytes;
    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; t++) acc[t] = 0.0f;
    for (uint32_t s = ll; s < nblk; s += 16) {
      Codes c;
      codes<T>(rb + (s / kBlocksPer<T>) * quant::Block<T>::bytes, (int) (s % kBlocksPer<T>), c);
#pragma unroll
      for (int t0 = 0; t0 < NT; t0 += P) {
        int4 a[P], b[P];
        float xd[P];
#pragma unroll
        for (int i = 0; i < P; i++) {
          if (t0 + i < NT) {
            const uint32_t xri = USE_SH_XR ? sh_xr[t0 + i] : xr[t0 + i];
            const int4* xp = (const int4*) (q + (uint64_t) xri * cols + (uint64_t) s * LANE_Q8_VALUES);
            a[i] = xp[0], b[i] = xp[1];
            xd[i] = d[(uint64_t) xri * nblk + s];
          }
        }
#pragma unroll
        for (int i = 0; i < P; i++) {
          if (t0 + i < NT) {
            const int x[kWords] = {a[i].x, a[i].y, a[i].z, a[i].w, b[i].x, b[i].y, b[i].z, b[i].w};
            acc[t0 + i] = fmaf(xd[i], block_sum<T>(c, x), acc[t0 + i]);
          }
        }
      }
    }
#pragma unroll
    for (int t = 0; t < NT; t++) {
      float v = acc[t];
      for (int o = 8; o > 0; o >>= 1) v += __shfl_xor(v, o, kWave);
      if (ll == 0 && row < rows && t < cm) {
        float yv = m5act::clamped_relu2(v, clamp_scale, inv_clamp);
        if (scale) yv *= scale[r0 + (uint32_t) t];
        lds_h[t][local_row] = yv;
      }
    }
  }
  __syncthreads();
#pragma unroll
  for (int p = 0; p < kPasses; p++) {
    const int tw = p * WAVES + wave;
    if (tw < cm && tw < NT)
      round_wave(lds_h[tw][lane], lane, hq + (uint64_t) (r0 + tw) * rows + row0,
                 hqd + (uint64_t) (r0 + tw) * (rows / LANE_Q8_VALUES) + row0 / LANE_Q8_VALUES);
  }
}

template <quant::Type T>
__global__ __launch_bounds__(kWave* kFusedWaves) osmos_waves_per_eu(16)
void up_crelu2_fused_16_kernel(const uint8_t* const* __restrict__ w, const int32_t* __restrict__ cnt,
                               const int32_t* __restrict__ xrow, const int32_t* __restrict__ xin, uint32_t rows,
                               uint32_t cols, const int8_t* __restrict__ q, const float* __restrict__ d,
                               float clamp_scale, float inv_clamp, const float* __restrict__ scale,
                               int8_t* __restrict__ hq, float* __restrict__ hqd, int32_t lo, int32_t hi) {
  const uint32_t m = blockIdx.y;
  const int32_t cm = cnt[m];
  if (cm <= lo || cm > hi) return;
  __shared__ float lds_h[1][32];
  const uint32_t row0 = blockIdx.x * 32u, nblk = cols / LANE_Q8_VALUES, r0 = (uint32_t) xrow[m];
  up_crelu2_fused_body_16<T, 1, 0, kFusedWaves>(w[m], row0, rows, cols, nblk, r0, cm, xin, q, d, clamp_scale, inv_clamp,
                                                scale, hq, hqd, lds_h);
}

// up_crelu2_multi_16_kernel's block at rows row0 .. row0 + 31 of an entry of cm rows; sh_xr MAX_NT (LDS)
template <quant::Type T, int MAX_NT>
__device__ inline __attribute__((always_inline)) void up_crelu2_multi_body_16(
    const uint8_t* __restrict__ w_m, uint32_t row0, uint32_t rows, uint32_t cols, uint32_t nblk, uint32_t r0,
    int32_t cm, const int32_t* __restrict__ xin, const int8_t* __restrict__ q, const float* __restrict__ d,
    float clamp_scale, float inv_clamp, const float* __restrict__ scale, int8_t* __restrict__ hq,
    float* __restrict__ hqd, float (*lds_h)[32], uint32_t* sh_xr) {
  constexpr int W = kMultiFusedWaves<MAX_NT>;
  constexpr bool kShXr = MAX_NT > 4;
  const uint32_t* xr_ptr = kShXr ? sh_xr : nullptr;
  if constexpr (kShXr) {
    if (threadIdx.x < (uint32_t) MAX_NT) {
      const uint32_t r = r0 + (threadIdx.x < (uint32_t) cm ? threadIdx.x : (uint32_t) cm - 1u);
      sh_xr[threadIdx.x] = xin ? (uint32_t) xin[r] : r;
    }
    __syncthreads();
  }
  if (cm == 1) {
    up_crelu2_fused_body_16<T, 1, 0, W, kShXr>(w_m, row0, rows, cols, nblk, r0, cm, xin, q, d, clamp_scale, inv_clamp,
                                               scale, hq, hqd, lds_h, xr_ptr);
  } else if (cm == 2) {
    up_crelu2_fused_body_16<T, 2, 0, W, kShXr>(w_m, row0, rows, cols, nblk, r0, cm, xin, q, d, clamp_scale, inv_clamp,
                                               scale, hq, hqd, lds_h, xr_ptr);
  } else if (cm <= 4 || MAX_NT <= 4) {
    up_crelu2_fused_body_16<T, 4, 0, W, kShXr>(w_m, row0, rows, cols, nblk, r0, cm, xin, q, d, clamp_scale, inv_clamp,
                                               scale, hq, hqd, lds_h, xr_ptr);
  } else if constexpr (MAX_NT > 4) {
    if (cm <= 8 || MAX_NT <= 8) {
      up_crelu2_fused_body_16<T, 8, 2, W, kShXr>(w_m, row0, rows, cols, nblk, r0, cm, xin, q, d, clamp_scale, inv_clamp,
                                                 scale, hq, hqd, lds_h, xr_ptr);
    } else if constexpr (MAX_NT > 8) {
      if (cm <= 12)
        up_crelu2_fused_body_16<T, 12, 2, W, kShXr>(w_m, row0, rows, cols, nblk, r0, cm, xin, q, d, clamp_scale,
                                                    inv_clamp, scale, hq, hqd, lds_h, xr_ptr);
      else
        up_crelu2_fused_body_16<T, 16, 2, W, kShXr>(w_m, row0, rows, cols, nblk, r0, cm, xin, q, d, clamp_scale,
                                                    inv_clamp, scale, hq, hqd, lds_h, xr_ptr);
    }
  }
}

template <quant::Type T, int MAX_NT, int WAVES_EU>
__global__ __launch_bounds__(kWave* kMultiFusedWaves<MAX_NT>) osmos_waves_per_eu(WAVES_EU)
void up_crelu2_multi_16_kernel(const uint8_t* const* __restrict__ w, const int32_t* __restrict__ cnt,
                               const int32_t* __restrict__ xrow, const int32_t* __restrict__ xin, uint32_t rows,
                               uint32_t cols, const int8_t* __restrict__ q, const float* __restrict__ d,
                               float clamp_scale, float inv_clamp, const float* __restrict__ scale,
                               int8_t* __restrict__ hq, float* __restrict__ hqd, int32_t lo, int32_t hi) {
  static_assert(MAX_NT >= 4, "up_crelu2_multi_16_kernel: MAX_NT >= 4");
  constexpr bool kShXr = MAX_NT > 4;
  const uint32_t m = blockIdx.y;
  const int32_t cm = cnt[m];
  if (cm <= lo || cm > hi) return;
  __shared__ float lds_h[MAX_NT][32];
  __shared__ uint32_t sh_xr[kShXr ? MAX_NT : 1];
  const uint32_t row0 = blockIdx.x * 32u, nblk = cols / LANE_Q8_VALUES, r0 = (uint32_t) xrow[m];
  up_crelu2_multi_body_16<T, MAX_NT>(w[m], row0, rows, cols, nblk, r0, cm, xin, q, d, clamp_scale, inv_clamp, scale, hq,
                                     hqd, lds_h, sh_xr);
}

// L=16 fused gate+up+LDS-round body (WAVES waves/block = 32 contiguous rows/block, skips F32 h DRAM round-trip)
template <quant::Type T, int NT, int P_OVERRIDE = 0, int WAVES = kFusedWaves, bool USE_SH_XR = false>
__device__ inline __attribute__((always_inline)) void gate_up_fused_body_16(
    const uint8_t* __restrict__ wg_m, const uint8_t* __restrict__ wu_m, uint32_t row0, uint32_t rows, uint32_t cols,
    uint32_t nblk, uint32_t r0, int32_t cm, const int32_t* __restrict__ xin, const int8_t* __restrict__ q,
    const float* __restrict__ d, int act_kind, ActArgs act, int8_t* __restrict__ hq, float* __restrict__ hqd,
    float (*lds_h)[32], const uint32_t* sh_xr = nullptr) {
  static_assert(WAVES == 16 || WAVES == 8, "gate_up_fused_body_16: WAVES in {8, 16}");
  constexpr int kPasses = 16 / WAVES;
  const int lane = threadIdx.x & 31, ll = lane & 15, wave = threadIdx.x >> 5;
  const uint64_t rbytes = row_bytes<T>(cols);
#if defined(__CUDACC__)
#pragma unroll 1
#else
#pragma unroll
#endif
  for (int p = 0; p < kPasses; p++) {
    const uint32_t local_row = (uint32_t) ((p * WAVES + wave) * 2) + (uint32_t) (lane >> 4);
    const uint32_t row = row0 + local_row;
    const uint64_t off = (uint64_t) (row < rows ? row : 0u) * rbytes;
    float ag[NT], au[NT];
    gate_up_dot<T, NT, 16, P_OVERRIDE, USE_SH_XR>(wg_m + off, wu_m + off, cols, nblk, r0, cm, xin, q, d, ag, au, sh_xr);
#pragma unroll
    for (int t = 0; t < NT; t++) {
      if (ll == 0 && row < rows && t < cm) {
        lds_h[t][local_row] = activate(act_kind, ag[t], au[t], act, r0 + t);
      }
    }
  }
  __syncthreads();
#pragma unroll
  for (int p = 0; p < kPasses; p++) {
    const int tw = p * WAVES + wave;
    if (tw < cm && tw < NT)
      round_wave(lds_h[tw][lane], lane, hq + (uint64_t) (r0 + tw) * rows + blockIdx.x * LANE_Q8_VALUES,
                 hqd + (uint64_t) (r0 + tw) * (rows / LANE_Q8_VALUES) + blockIdx.x);
  }
}

template <quant::Type T>
__global__ __launch_bounds__(kWave* kFusedWaves) osmos_waves_per_eu(16)
void gate_up_fused_16_kernel(const uint8_t* const* __restrict__ wg, const uint8_t* const* __restrict__ wu,
                             const int32_t* __restrict__ cnt, const int32_t* __restrict__ xrow,
                             const int32_t* __restrict__ xin, uint32_t rows, uint32_t cols,
                             const int8_t* __restrict__ q, const float* __restrict__ d, int act_kind, ActArgs act,
                             int8_t* __restrict__ hq, float* __restrict__ hqd, int32_t lo, int32_t hi) {
  const uint32_t m = blockIdx.y;
  const int32_t cm = cnt[m];
  if (cm <= lo || cm > hi) return;
  __shared__ float lds_h[1][32];
  const uint32_t row0 = blockIdx.x * 32u, nblk = cols / LANE_Q8_VALUES, r0 = (uint32_t) xrow[m];
  gate_up_fused_body_16<T, 1, 0, kFusedWaves>(wg[m], wu[m], row0, rows, cols, nblk, r0, cm, xin, q, d, act_kind, act,
                                              hq, hqd, lds_h);
}

template <quant::Type T, int MAX_NT, int WAVES_EU, int MIN_NT = 1>
#if defined(__CUDACC__)
__global__ __launch_bounds__(kWave* kMultiFusedWaves<MAX_NT>, (MAX_NT == 8 && MIN_NT >= 5) ? 2 : 1)
#else
__global__ __launch_bounds__(kWave* kMultiFusedWaves<MAX_NT>) osmos_waves_per_eu(WAVES_EU)
#endif
void gate_up_multi_16_kernel(const uint8_t* const* __restrict__ wg, const uint8_t* const* __restrict__ wu,
                             const int32_t* __restrict__ cnt, const int32_t* __restrict__ xrow,
                             const int32_t* __restrict__ xin, uint32_t rows, uint32_t cols,
                             const int8_t* __restrict__ q, const float* __restrict__ d, int act_kind, ActArgs act,
                             int8_t* __restrict__ hq, float* __restrict__ hqd, int32_t lo, int32_t hi) {
  constexpr int W = kMultiFusedWaves<MAX_NT>;
  constexpr bool kShXr = (osmos_cuda || T != quant::kIQ1_M) && MAX_NT > 4;
  const uint32_t m = blockIdx.y;
  const int32_t cm = cnt[m];
  if (cm <= lo || cm > hi) return;
  __shared__ float lds_h[MAX_NT][32];
  __shared__ uint32_t sh_xr[kShXr ? MAX_NT : 1];
  const uint32_t row0 = blockIdx.x * 32u, nblk = cols / LANE_Q8_VALUES, r0 = (uint32_t) xrow[m];
  const uint8_t *wg_m = wg[m], *wu_m = wu[m];
  const uint32_t* xr_ptr = kShXr ? sh_xr : nullptr;
  if constexpr (kShXr) {
    if (threadIdx.x < (uint32_t) MAX_NT) {
      const uint32_t r = r0 + (threadIdx.x < (uint32_t) cm ? threadIdx.x : (uint32_t) cm - 1u);
      sh_xr[threadIdx.x] = xin ? (uint32_t) xin[r] : r;
    }
    __syncthreads();
  }
  if constexpr (MIN_NT <= 1) {
    if (cm == 1) {
      gate_up_fused_body_16<T, 1, 0, W, kShXr>(wg_m, wu_m, row0, rows, cols, nblk, r0, cm, xin, q, d, act_kind, act, hq,
                                               hqd, lds_h, xr_ptr);
      return;
    }
  }
  if constexpr (MIN_NT <= 2) {
    if (cm == 2) {
      gate_up_fused_body_16<T, 2, 0, W, kShXr>(wg_m, wu_m, row0, rows, cols, nblk, r0, cm, xin, q, d, act_kind, act, hq,
                                               hqd, lds_h, xr_ptr);
      return;
    }
  }
  if constexpr (MIN_NT <= 4) {
    if (cm <= 4 || MAX_NT <= 4) {
      gate_up_fused_body_16<T, 4, 0, W, kShXr>(wg_m, wu_m, row0, rows, cols, nblk, r0, cm, xin, q, d, act_kind, act,
                                               hq, hqd, lds_h, xr_ptr);
      return;
    }
  }
  if constexpr (MAX_NT > 4) {
    if constexpr (MIN_NT <= 8) {
      if (cm <= 8 || MAX_NT <= 8) {
        gate_up_fused_body_16<T, 8, 1, W, kShXr>(wg_m, wu_m, row0, rows, cols, nblk, r0, cm, xin, q, d, act_kind, act,
                                                 hq, hqd, lds_h, xr_ptr);
        return;
      }
    }
    if constexpr (MAX_NT > 8) {
      if (cm <= 12)
        gate_up_fused_body_16<T, 12, 1, W, kShXr>(wg_m, wu_m, row0, rows, cols, nblk, r0, cm, xin, q, d, act_kind, act,
                                                  hq, hqd, lds_h, xr_ptr);
      else
        gate_up_fused_body_16<T, 16, 1, W, kShXr>(wg_m, wu_m, row0, rows, cols, nblk, r0, cm, xin, q, d, act_kind, act,
                                                  hq, hqd, lds_h, xr_ptr);
    }
  }
}

// L=32 fused gate+up+round for small counts (NT <= 2, cols >= LANE_Q8_LONG_COLS): 16 waves/block (512 threads),
// each wave computing 2 contiguous rows simultaneously sharing x loads and qsum (95-96 VGPRs, 0 spills, 16 waves/SIMD)
template <quant::Type T, int NT>
__device__ inline __attribute__((always_inline)) void gate_up_fused_body_32(
    const uint8_t* __restrict__ wg_m, const uint8_t* __restrict__ wu_m, uint32_t row0, uint32_t rows, uint32_t cols,
    uint32_t nblk, uint32_t r0, int32_t cm, const int32_t* __restrict__ xin, const int8_t* __restrict__ q,
    const float* __restrict__ d, int act_kind, ActArgs act, int8_t* __restrict__ hq, float* __restrict__ hqd,
    float (*lds_h)[32]) {
  static_assert(NT <= 2, "gate_up_fused_body_32: NT <= 2");
  const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
  const uint64_t rbytes = row_bytes<T>(cols);
  uint32_t xr[NT];
  in_rows<NT>(xin, r0, (uint32_t) cm, xr);
  const uint32_t lr0 = wave * 2u, lr1 = lr0 + 1u;
  const uint64_t off0 = (uint64_t) (row0 + lr0) * rbytes, off1 = off0 + rbytes;
  const uint8_t *rg0 = wg_m + off0, *ru0 = wu_m + off0, *rg1 = wg_m + off1, *ru1 = wu_m + off1;
  float ag0[NT], au0[NT], ag1[NT], au1[NT];
#pragma unroll
  for (int t = 0; t < NT; t++) ag0[t] = au0[t] = ag1[t] = au1[t] = 0.0f;
  for (uint32_t s = lane; s < nblk; s += 32) {
    const uint64_t at = (s / kBlocksPer<T>) * quant::Block<T>::bytes;
    const int sub = (int) (s % kBlocksPer<T>);
    int4 a[NT], b[NT];
    float xd[NT];
#pragma unroll
    for (int t = 0; t < NT; t++) {
      const int4* xp = (const int4*) (q + (uint64_t) xr[t] * cols + (uint64_t) s * LANE_Q8_VALUES);
      a[t] = xp[0], b[t] = xp[1];
      xd[t] = d[(uint64_t) xr[t] * nblk + s];
    }
    int qsum[NT][4] = {};
    if constexpr (kQuarters<T>) {
#pragma unroll
      for (int t = 0; t < NT; t++) {
        const int x[kWords] = {a[t].x, a[t].y, a[t].z, a[t].w, b[t].x, b[t].y, b[t].z, b[t].w};
        for (int k = 0; k < 4; k++) qsum[t][k] = dot4(0x01010101, x[2 * k + 1], dot4(0x01010101, x[2 * k], 0));
      }
    }
    Codes cg, cu;
    codes<T>(rg0 + at, sub, cg);
    codes<T>(ru0 + at, sub, cu);
#pragma unroll
    for (int t = 0; t < NT; t++) {
      const int x[kWords] = {a[t].x, a[t].y, a[t].z, a[t].w, b[t].x, b[t].y, b[t].z, b[t].w};
      ag0[t] = fmaf(xd[t], block_sum<T>(cg, x, kQuarters<T> ? qsum[t] : nullptr), ag0[t]);
      au0[t] = fmaf(xd[t], block_sum<T>(cu, x, kQuarters<T> ? qsum[t] : nullptr), au0[t]);
    }
    codes<T>(rg1 + at, sub, cg);
    codes<T>(ru1 + at, sub, cu);
#pragma unroll
    for (int t = 0; t < NT; t++) {
      const int x[kWords] = {a[t].x, a[t].y, a[t].z, a[t].w, b[t].x, b[t].y, b[t].z, b[t].w};
      ag1[t] = fmaf(xd[t], block_sum<T>(cg, x, kQuarters<T> ? qsum[t] : nullptr), ag1[t]);
      au1[t] = fmaf(xd[t], block_sum<T>(cu, x, kQuarters<T> ? qsum[t] : nullptr), au1[t]);
    }
  }
#pragma unroll
  for (int t = 0; t < NT; t++) {
    float vg0 = ag0[t], vu0 = au0[t], vg1 = ag1[t], vu1 = au1[t];
    for (int o = 16; o > 0; o >>= 1) {
      vg0 += __shfl_xor(vg0, o, kWave), vu0 += __shfl_xor(vu0, o, kWave);
      vg1 += __shfl_xor(vg1, o, kWave), vu1 += __shfl_xor(vu1, o, kWave);
    }
    if (lane == 0 && t < cm) {
      lds_h[t][lr0] = activate(act_kind, vg0, vu0, act, r0 + t);
      lds_h[t][lr1] = activate(act_kind, vg1, vu1, act, r0 + t);
    }
  }
  __syncthreads();
  if (wave < cm && wave < NT)
    round_wave(lds_h[wave][lane], lane, hq + (uint64_t) (r0 + wave) * rows + blockIdx.x * LANE_Q8_VALUES,
               hqd + (uint64_t) (r0 + wave) * (rows / LANE_Q8_VALUES) + blockIdx.x);
}

template <quant::Type T>
__global__ __launch_bounds__(kWave* kFusedWaves) osmos_waves_per_eu(16)
void gate_up_fused_32_kernel(const uint8_t* const* __restrict__ wg, const uint8_t* const* __restrict__ wu,
                             const int32_t* __restrict__ cnt, const int32_t* __restrict__ xrow,
                             const int32_t* __restrict__ xin, uint32_t rows, uint32_t cols,
                             const int8_t* __restrict__ q, const float* __restrict__ d, int act_kind, ActArgs act,
                             int8_t* __restrict__ hq, float* __restrict__ hqd, int32_t lo, int32_t hi) {
  const uint32_t m = blockIdx.y;
  const int32_t cm = cnt[m];
  if (cm <= lo || cm > hi) return;
  __shared__ float lds_h[1][32];
  const uint32_t row0 = blockIdx.x * 32u, nblk = cols / LANE_Q8_VALUES, r0 = (uint32_t) xrow[m];
  gate_up_fused_body_32<T, 1>(wg[m], wu[m], row0, rows, cols, nblk, r0, cm, xin, q, d, act_kind, act, hq, hqd, lds_h);
}

template <quant::Type T>
__global__ __launch_bounds__(kWave* kFusedWaves) osmos_waves_per_eu(kQuarters<T> ? 12 : 16)
void gate_up_multi2_32_kernel(const uint8_t* const* __restrict__ wg, const uint8_t* const* __restrict__ wu,
                              const int32_t* __restrict__ cnt, const int32_t* __restrict__ xrow,
                              const int32_t* __restrict__ xin, uint32_t rows, uint32_t cols,
                              const int8_t* __restrict__ q, const float* __restrict__ d, int act_kind, ActArgs act,
                              int8_t* __restrict__ hq, float* __restrict__ hqd, int32_t lo, int32_t hi) {
  const uint32_t m = blockIdx.y;
  const int32_t cm = cnt[m];
  if (cm <= lo || cm > hi) return;
  __shared__ float lds_h[2][32];
  const uint32_t row0 = blockIdx.x * 32u, nblk = cols / LANE_Q8_VALUES, r0 = (uint32_t) xrow[m];
  if (cm == 1)
    gate_up_fused_body_32<T, 1>(wg[m], wu[m], row0, rows, cols, nblk, r0, cm, xin, q, d, act_kind, act, hq, hqd, lds_h);
  else
    gate_up_fused_body_32<T, 2>(wg[m], wu[m], row0, rows, cols, nblk, r0, cm, xin, q, d, act_kind, act, hq, hqd, lds_h);
}

// L=32 fused gate+up+round body for larger counts (NT <= 16): computes the wave's (32/WAVES) contiguous rows
// sequentially via gate_up_dot<T, NT, 32> so VGPRs stay spill-free while reading each weight row once across all NT
// tokens and fusing activation + LDS Q8 rounding (eliminating e->h DRAM traffic and separate q8_round launches).
template <quant::Type T, int NT, int P_OVERRIDE = 0, int WAVES = kFusedWaves, bool USE_SH_XR = false>
__device__ inline __attribute__((always_inline)) void gate_up_fused_body_32_seq(
    const uint8_t* __restrict__ wg_m, const uint8_t* __restrict__ wu_m, uint32_t row0, uint32_t rows, uint32_t cols,
    uint32_t nblk, uint32_t r0, int32_t cm, const int32_t* __restrict__ xin, const int8_t* __restrict__ q,
    const float* __restrict__ d, int act_kind, ActArgs act, int8_t* __restrict__ hq, float* __restrict__ hqd,
    float (*lds_h)[32], const uint32_t* sh_xr = nullptr) {
  static_assert(WAVES == 16 || WAVES == 8, "gate_up_fused_body_32_seq: WAVES in {8, 16}");
  constexpr int kRowsPerWave = 32 / WAVES;
  constexpr int kPasses = 16 / WAVES;
  const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
  const uint64_t rbytes = row_bytes<T>(cols);
#if defined(__CUDACC__)
#pragma unroll 1
#else
#pragma unroll
#endif
  for (int rw = 0; rw < kRowsPerWave; rw++) {
    const uint32_t lr = (uint32_t) (wave * kRowsPerWave + rw);
    const uint64_t off = (uint64_t) (row0 + lr) * rbytes;
    float ag[NT], au[NT];
    gate_up_dot<T, NT, 32, P_OVERRIDE, USE_SH_XR>(wg_m + off, wu_m + off, cols, nblk, r0, cm, xin, q, d, ag, au, sh_xr);
#pragma unroll
    for (int t = 0; t < NT; t++)
      if (lane == 0 && t < cm) lds_h[t][lr] = activate(act_kind, ag[t], au[t], act, r0 + t);
  }
  __syncthreads();
#pragma unroll
  for (int p = 0; p < kPasses; p++) {
    const int tw = p * WAVES + wave;
    if (tw < cm && tw < NT)
      round_wave(lds_h[tw][lane], lane, hq + (uint64_t) (r0 + tw) * rows + blockIdx.x * LANE_Q8_VALUES,
                 hqd + (uint64_t) (r0 + tw) * (rows / LANE_Q8_VALUES) + blockIdx.x);
  }
}

template <quant::Type T, int MAX_NT, int WAVES_EU>
__global__ __launch_bounds__(kWave* kMultiFusedWaves<MAX_NT>) osmos_waves_per_eu(WAVES_EU)
void gate_up_multi_32_kernel(const uint8_t* const* __restrict__ wg, const uint8_t* const* __restrict__ wu,
                             const int32_t* __restrict__ cnt, const int32_t* __restrict__ xrow,
                             const int32_t* __restrict__ xin, uint32_t rows, uint32_t cols,
                             const int8_t* __restrict__ q, const float* __restrict__ d, int act_kind, ActArgs act,
                             int8_t* __restrict__ hq, float* __restrict__ hqd, int32_t lo, int32_t hi) {
  static_assert(MAX_NT >= 4, "gate_up_multi_32_kernel: MAX_NT >= 4");
  constexpr int W = kMultiFusedWaves<MAX_NT>;
  constexpr bool kShXr = (osmos_cuda || T != quant::kIQ1_M) && MAX_NT > 4;
  const uint32_t m = blockIdx.y;
  const int32_t cm = cnt[m];
  if (cm <= lo || cm > hi) return;
  __shared__ float lds_h[MAX_NT][32];
  __shared__ uint32_t sh_xr[kShXr ? MAX_NT : 1];
  const uint32_t row0 = blockIdx.x * 32u, nblk = cols / LANE_Q8_VALUES, r0 = (uint32_t) xrow[m];
  const uint8_t *wg_m = wg[m], *wu_m = wu[m];
  const uint32_t* xr_ptr = kShXr ? sh_xr : nullptr;
  if constexpr (kShXr) {
    if (threadIdx.x < (uint32_t) MAX_NT) {
      const uint32_t r = r0 + (threadIdx.x < (uint32_t) cm ? threadIdx.x : (uint32_t) cm - 1u);
      sh_xr[threadIdx.x] = xin ? (uint32_t) xin[r] : r;
    }
    __syncthreads();
  }
  if constexpr (MAX_NT <= 4) {
    if (cm == 1)
      gate_up_fused_body_32<T, 1>(wg_m, wu_m, row0, rows, cols, nblk, r0, cm, xin, q, d, act_kind, act, hq, hqd, lds_h);
    else if (cm == 2)
      gate_up_fused_body_32<T, 2>(wg_m, wu_m, row0, rows, cols, nblk, r0, cm, xin, q, d, act_kind, act, hq, hqd, lds_h);
    else
      gate_up_fused_body_32_seq<T, 4, 0, W, false>(wg_m, wu_m, row0, rows, cols, nblk, r0, cm, xin, q, d, act_kind,
                                                   act, hq, hqd, lds_h);
  } else if constexpr (MAX_NT <= 8) {
    if (cm == 1)
      gate_up_fused_body_32_seq<T, 1, 0, W, kShXr>(wg_m, wu_m, row0, rows, cols, nblk, r0, cm, xin, q, d, act_kind,
                                                   act, hq, hqd, lds_h, xr_ptr);
    else if (cm == 2)
      gate_up_fused_body_32_seq<T, 2, 0, W, kShXr>(wg_m, wu_m, row0, rows, cols, nblk, r0, cm, xin, q, d, act_kind,
                                                   act, hq, hqd, lds_h, xr_ptr);
    else if (cm <= 4)
      gate_up_fused_body_32_seq<T, 4, 0, W, kShXr>(wg_m, wu_m, row0, rows, cols, nblk, r0, cm, xin, q, d, act_kind,
                                                   act, hq, hqd, lds_h, xr_ptr);
    else
      gate_up_fused_body_32_seq<T, 8, 1, W, kShXr>(wg_m, wu_m, row0, rows, cols, nblk, r0, cm, xin, q, d, act_kind,
                                                   act, hq, hqd, lds_h, xr_ptr);
  } else {
    if (cm == 1)
      gate_up_fused_body_32_seq<T, 1, 0, W, kShXr>(wg_m, wu_m, row0, rows, cols, nblk, r0, cm, xin, q, d, act_kind,
                                                   act, hq, hqd, lds_h, xr_ptr);
    else if (cm == 2)
      gate_up_fused_body_32_seq<T, 2, 0, W, kShXr>(wg_m, wu_m, row0, rows, cols, nblk, r0, cm, xin, q, d, act_kind,
                                                   act, hq, hqd, lds_h, xr_ptr);
    else if (cm <= 4)
      gate_up_fused_body_32_seq<T, 4, 0, W, kShXr>(wg_m, wu_m, row0, rows, cols, nblk, r0, cm, xin, q, d, act_kind,
                                                   act, hq, hqd, lds_h, xr_ptr);
    else if (cm <= 8)
      gate_up_fused_body_32_seq<T, 8, 1, W, kShXr>(wg_m, wu_m, row0, rows, cols, nblk, r0, cm, xin, q, d, act_kind,
                                                   act, hq, hqd, lds_h, xr_ptr);
    else if (cm <= 12)
      gate_up_fused_body_32_seq<T, 12, 1, W, kShXr>(wg_m, wu_m, row0, rows, cols, nblk, r0, cm, xin, q, d, act_kind,
                                                    act, hq, hqd, lds_h, xr_ptr);
    else
      gate_up_fused_body_32_seq<T, 16, 1, W, kShXr>(wg_m, wu_m, row0, rows, cols, nblk, r0, cm, xin, q, d, act_kind,
                                                    act, hq, hqd, lds_h, xr_ptr);
  }
}

}  // namespace q8
