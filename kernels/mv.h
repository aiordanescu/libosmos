// the decode's matrix-vector products (mv.hip; include/osmos/gpu/mv.h): a wave R rows, a lane its 8-value chunks
// lane, lane + 32, lane + 64, ... of each, in that order, U of them loaded before any is summed. a row's sum is the
// same sequence of fmaf whatever R, U and NT - they only change what is in flight - so its bits are too.
#pragma once
#include "quant.h"

namespace mv {

constexpr int kWave = 32;
constexpr int kWavesPerBlock = 8;
constexpr int kJointMax = 6;

struct PlainOut {
  float* __restrict__ y;
  uint32_t ys;
  struct Row {
    float* p;
    uint32_t ys;
    __device__ inline void put(uint32_t t, float v) const { p[(uint64_t) t * ys] = v; }
  };
  __device__ inline Row at(uint32_t row) const { return {y + row, ys}; }
};

struct JointOut {
  float* y[kJointMax];
  uint32_t off[kJointMax];
  uint32_t end[kJointMax];
  uint32_t ys[kJointMax];
  uint32_t n;
  struct Row {
    float* p;
    uint32_t ys;
    __device__ inline void put(uint32_t t, float v) const { p[(uint64_t) t * ys] = v; }
  };
  __device__ inline Row at(uint32_t row) const {
    float* p = y[0];
    uint32_t s = ys[0];
#pragma unroll
    for (uint32_t i = 0; i < (uint32_t) kJointMax; i++)
      if (i < n && row >= off[i] && row < end[i]) p = y[i] + (row - off[i]), s = ys[i];
    return {p, s};
  }
};

// U chunks c0, c0 + 32, ... of R rows into acc, for NT tokens: x loaded, then the weights decoded, then summed.
// Past 4 tokens with U == 1, x is loaded in two halves (4, then NT - 4) across the decode to halve peak x registers
// while keeping the exact same fmaf order per (row, token).
template <quant::Type T, int NT, int R, int U>
__device__ inline void step(const uint8_t* const* base, const uint32_t* rid, uint32_t c0, uint32_t xs,
                            const float* __restrict__ x, float (&acc)[R][NT]) {
  if constexpr (NT > 4 && U == 1) {
    float4 xa0[4], xb0[4];
#pragma unroll
    for (int t = 0; t < 4; t++) {
      const float4* xp = (const float4*) (x + (uint64_t) t * xs + (uint64_t) c0 * quant::kChunk);
      xa0[t] = xp[0], xb0[t] = xp[1];
    }
    float v[R][quant::kChunk];
#pragma unroll
    for (int q = 0; q < R; q++) {
      int k;
      const uint8_t* b = quant::chunk_at<T>(base[q], rid[q], c0, &k);
      quant::decode<T>(b, k, v[q]);
    }
#pragma unroll
    for (int t = 0; t < 4; t++) {
      const float4 a = xa0[t], b = xb0[t];
#pragma unroll
      for (int q = 0; q < R; q++) {
        const float* vv = v[q];
        float s = acc[q][t];
        s = fmaf(vv[0], a.x, s), s = fmaf(vv[1], a.y, s), s = fmaf(vv[2], a.z, s), s = fmaf(vv[3], a.w, s);
        s = fmaf(vv[4], b.x, s), s = fmaf(vv[5], b.y, s), s = fmaf(vv[6], b.z, s), s = fmaf(vv[7], b.w, s);
        acc[q][t] = s;
      }
    }
    float4 xa1[NT - 4], xb1[NT - 4];
#pragma unroll
    for (int t = 4; t < NT; t++) {
      const float4* xp = (const float4*) (x + (uint64_t) t * xs + (uint64_t) c0 * quant::kChunk);
      xa1[t - 4] = xp[0], xb1[t - 4] = xp[1];
    }
#pragma unroll
    for (int t = 4; t < NT; t++) {
      const float4 a = xa1[t - 4], b = xb1[t - 4];
#pragma unroll
      for (int q = 0; q < R; q++) {
        const float* vv = v[q];
        float s = acc[q][t];
        s = fmaf(vv[0], a.x, s), s = fmaf(vv[1], a.y, s), s = fmaf(vv[2], a.z, s), s = fmaf(vv[3], a.w, s);
        s = fmaf(vv[4], b.x, s), s = fmaf(vv[5], b.y, s), s = fmaf(vv[6], b.z, s), s = fmaf(vv[7], b.w, s);
        acc[q][t] = s;
      }
    }
  } else {
    float4 xa[U][NT], xb[U][NT];
    for (int u = 0; u < U; u++)
      for (int t = 0; t < NT; t++) {
        const float4* xp = (const float4*) (x + (uint64_t) t * xs + (uint64_t) (c0 + u * kWave) * quant::kChunk);
        xa[u][t] = xp[0], xb[u][t] = xp[1];
      }
    float v[U][R][quant::kChunk];
    for (int u = 0; u < U; u++) {
      const uint32_t c = c0 + u * kWave;
      for (int q = 0; q < R; q++) {
        int k;
        const uint8_t* b = quant::chunk_at<T>(base[q], rid[q], c, &k);
        quant::decode<T>(b, k, v[u][q]);
      }
    }
    for (int u = 0; u < U; u++)
      for (int t = 0; t < NT; t++) {
        const float4 a = xa[u][t], b = xb[u][t];
        for (int q = 0; q < R; q++) {
          const float* vv = v[u][q];
          float s = acc[q][t];
          s = fmaf(vv[0], a.x, s), s = fmaf(vv[1], a.y, s), s = fmaf(vv[2], a.z, s), s = fmaf(vv[3], a.w, s);
          s = fmaf(vv[4], b.x, s), s = fmaf(vv[5], b.y, s), s = fmaf(vv[6], b.z, s), s = fmaf(vv[7], b.w, s);
          acc[q][t] = s;
        }
      }
  }
}

// WPB: a block's waves (each its own R rows). always inlined: a second kernel calling one instance (group_tok_exact_kernel)
// otherwise moved its registers - Q3_K's one-token group kernel 122 -> 152 VGPRs, 123 -> 186 us
template <quant::Type T, int NT, int R, int U, int WPB = kWavesPerBlock, class Out = PlainOut>
__device__ inline __attribute__((always_inline)) void rows_of_out(const uint8_t* __restrict__ w, uint32_t rows,
                                                                  uint32_t cols, const float* __restrict__ x,
                                                                  uint32_t xs, Out out, uint32_t live = NT) {
  const uint32_t row0 = (blockIdx.x * WPB + threadIdx.x / kWave) * R;
  const int lane = threadIdx.x % kWave;
  if (row0 >= rows) return;  // the whole wave: no lane of it is left to a shuffle
  const uint8_t* base[R];
  uint32_t rid[R];
  for (int q = 0; q < R; q++)  // past the end: unused
    rid[q] = row0 + q < rows ? row0 + q : row0, base[q] = quant::row_base<T>(w, rid[q], cols);
  const uint32_t chunks = cols / quant::kChunk;
  float acc[R][NT];
  for (int q = 0; q < R; q++)
    for (int t = 0; t < NT; t++) acc[q][t] = 0.0f;
  // whole groups of U chunks, nothing branching inside one, so all U's loads (x's first: they depend on nothing) go
  // out before any is waited for; then the rest one chunk at a time. either way each row's chunks in order
  const uint32_t whole = chunks / (kWave * U) * (kWave * U);
  for (uint32_t c0 = lane; c0 < whole; c0 += kWave * U) step<T, NT, R, U>(base, rid, c0, xs, x, acc);
  for (uint32_t c0 = whole + lane; c0 < chunks; c0 += kWave) step<T, NT, R, 1>(base, rid, c0, xs, x, acc);
  for (int q = 0; q < R; q++) {
    const bool valid = row0 + q < rows;
    const auto dst = (lane == 0 && valid) ? out.at(row0 + q) : typename Out::Row{nullptr, 0};
    for (int t = 0; t < NT; t++) {
      float s = acc[q][t];
      for (int o = kWave / 2; o > 0; o >>= 1) s += __shfl_xor(s, o, kWave);  // a + b = b + a: every lane the same
      if (lane == 0 && valid && (uint32_t) t < live) dst.put((uint32_t) t, s);
    }
  }
}

template <quant::Type T, int NT, int R, int U, int WPB = kWavesPerBlock>
__device__ inline __attribute__((always_inline)) void rows_of(const uint8_t* __restrict__ w, uint32_t rows,
                                                              uint32_t cols, const float* __restrict__ x, uint32_t xs,
                                                              float* __restrict__ y, uint32_t ys, uint32_t live = NT) {
  rows_of_out<T, NT, R, U, WPB, PlainOut>(w, rows, cols, x, xs, PlainOut{y, ys}, live);
}

template <quant::Type T, int NT, int R, int U, int WPB = kWavesPerBlock>
__global__ __launch_bounds__(kWave* WPB) void kernel(const uint8_t* __restrict__ w, uint32_t rows, uint32_t cols,
                                                      const float* __restrict__ x, uint32_t xs, float* __restrict__ y,
                                                      uint32_t ys) {
  rows_of<T, NT, R, U, WPB>(w, rows, cols, x, xs, y, ys);
}

template <quant::Type T, int NT, int R, int U, int WPB = kWavesPerBlock>
__global__ __launch_bounds__(kWave* WPB) void joint_kernel(const uint8_t* __restrict__ w, uint32_t rows, uint32_t cols,
                                                            const float* __restrict__ x, uint32_t xs, JointOut out) {
  rows_of_out<T, NT, R, U, WPB, JointOut>(w, rows, cols, x, xs, out);
}

// many tokens at once (a prompt's): a wave R rows of NW tokens, the block's 8 waves 8 R rows of the same NW tokens,
// their x shared through LDS a step of 32 chunks at a time. lane l still sums its chunks l, l + 32, ... of each row in
// order, 8 fmaf a chunk, then the tree - rows_of's sums, so a token's bits are its own alone. blockIdx.y a tile of NW
// tokens; a tile past n_tok computes its last token again in the spare places and stores none of them
template <quant::Type T, int R, int NW, class Out>
__device__ inline __attribute__((always_inline)) void wide_body(const uint8_t* __restrict__ w, uint32_t rows,
                                                                uint32_t cols, const float* __restrict__ x,
                                                                uint32_t xs, uint32_t n_tok, Out out,
                                                                float4 (&xl)[NW][2][kWave]) {
  constexpr int threads = kWave * kWavesPerBlock;
  const uint32_t t0 = blockIdx.y * NW, row0 = (blockIdx.x * kWavesPerBlock + threadIdx.x / kWave) * R;
  const int lane = threadIdx.x % kWave;
  const uint8_t* base[R];  // a row past the end reads row 0 and stores nothing (the wave still joins the barriers)
  uint32_t rid[R];
  for (int q = 0; q < R; q++) rid[q] = row0 + q < rows ? row0 + q : 0, base[q] = quant::row_base<T>(w, rid[q], cols);
  const uint32_t chunks = cols / quant::kChunk;
  float acc[R][NW];
#pragma unroll
  for (int q = 0; q < R; q++)
#pragma unroll
    for (int t = 0; t < NW; t++) acc[q][t] = 0.0f;
  for (uint32_t s = 0; s < chunks; s += kWave) {
    for (int i = threadIdx.x; i < NW * 2 * kWave; i += threads) {
      const int t = i / (2 * kWave), c = (i / 2) % kWave, h = i % 2;
      const uint32_t tok = t0 + t < n_tok ? t0 + t : n_tok - 1;
      const float* xp = x + (uint64_t) tok * xs + (uint64_t) (s + c) * quant::kChunk;
      xl[t][h][c] = s + c < chunks ? ((const float4*) xp)[h] : float4{0, 0, 0, 0};
    }
    const uint32_t c = s + lane;
    // overlap Q8_0's DRAM weight fetch (3 VGPRs/row) with the xl LDS write + barrier (0-ULP identical FMA order)
    uint16_t q8d[R];
    uint64_t q8q[R];
    if constexpr (T == quant::kQ8_0) {
      if (c < chunks) {
#pragma unroll
        for (int q = 0; q < R; q++) {
          int k;
          const uint8_t* b = quant::chunk_at<T>(base[q], rid[q], c, &k);
          __builtin_memcpy(&q8d[q], b, sizeof q8d[q]);
          __builtin_memcpy(&q8q[q], b + 2 + k * quant::kChunk, sizeof q8q[q]);
        }
      }
    }
    __syncthreads();
    if (c < chunks) {
      float v[R][quant::kChunk];
      if constexpr (T == quant::kQ8_0) {
#pragma unroll
        for (int q = 0; q < R; q++) {
          const float d = quant::f16(q8d[q]);
          const int8_t* qs = (const int8_t*) &q8q[q];
#pragma unroll
          for (int j = 0; j < quant::kChunk; j++) v[q][j] = quant::mul((float) qs[j], d);
        }
      } else {
        for (int q = 0; q < R; q++) {
          int k;
          const uint8_t* b = quant::chunk_at<T>(base[q], rid[q], c, &k);
          quant::decode<T>(b, k, v[q]);
        }
      }
#pragma unroll
      for (int t = 0; t < NW; t++) {
        const float4 a = xl[t][0][lane], b = xl[t][1][lane];
        if constexpr (T == quant::kQ8_0) {
          // j-outer q-inner interleaves R independent accumulator chains (enables RDNA3 VOPD dual-issue, 0-ULP exact)
#pragma unroll
          for (int q = 0; q < R; q++) acc[q][t] = fmaf(v[q][0], a.x, acc[q][t]);
#pragma unroll
          for (int q = 0; q < R; q++) acc[q][t] = fmaf(v[q][1], a.y, acc[q][t]);
#pragma unroll
          for (int q = 0; q < R; q++) acc[q][t] = fmaf(v[q][2], a.z, acc[q][t]);
#pragma unroll
          for (int q = 0; q < R; q++) acc[q][t] = fmaf(v[q][3], a.w, acc[q][t]);
#pragma unroll
          for (int q = 0; q < R; q++) acc[q][t] = fmaf(v[q][4], b.x, acc[q][t]);
#pragma unroll
          for (int q = 0; q < R; q++) acc[q][t] = fmaf(v[q][5], b.y, acc[q][t]);
#pragma unroll
          for (int q = 0; q < R; q++) acc[q][t] = fmaf(v[q][6], b.z, acc[q][t]);
#pragma unroll
          for (int q = 0; q < R; q++) acc[q][t] = fmaf(v[q][7], b.w, acc[q][t]);
        } else {
#pragma unroll
          for (int q = 0; q < R; q++) {
            const float* vv = v[q];
            float m = acc[q][t];
            m = fmaf(vv[0], a.x, m), m = fmaf(vv[1], a.y, m), m = fmaf(vv[2], a.z, m), m = fmaf(vv[3], a.w, m);
            m = fmaf(vv[4], b.x, m), m = fmaf(vv[5], b.y, m), m = fmaf(vv[6], b.z, m), m = fmaf(vv[7], b.w, m);
            acc[q][t] = m;
          }
        }
      }
    }
    __syncthreads();
  }
#pragma unroll
  for (int q = 0; q < R; q++) {
    const bool valid = row0 + q < rows;
    const auto dst = (lane == 0 && valid) ? out.at(row0 + q) : typename Out::Row{nullptr, 0};
#pragma unroll
    for (int t = 0; t < NW; t++) {
      float m = acc[q][t];
      for (int o = kWave / 2; o > 0; o >>= 1) m += __shfl_xor(m, o, kWave);
      if (lane == 0 && valid && t0 + t < n_tok) dst.put(t0 + t, m);
    }
  }
}

template <quant::Type T, int R, int NW>
__global__ __launch_bounds__(kWave* kWavesPerBlock) void wide_kernel(const uint8_t* __restrict__ w, uint32_t rows,
                                                                      uint32_t cols, const float* __restrict__ x,
                                                                      uint32_t xs, uint32_t n_tok,
                                                                      float* __restrict__ y, uint32_t ys) {
  __shared__ float4 xl[NW][2][kWave];  // [token][half of a chunk][chunk of the step]: a lane's float4s side by side
  wide_body<T, R, NW, PlainOut>(w, rows, cols, x, xs, n_tok, PlainOut{y, ys}, xl);
}

template <quant::Type T, int R, int NW>
__global__ __launch_bounds__(kWave* kWavesPerBlock) void wide_joint_kernel(const uint8_t* __restrict__ w, uint32_t rows,
                                                                            uint32_t cols, const float* __restrict__ x,
                                                                            uint32_t xs, uint32_t n_tok, JointOut out) {
  __shared__ float4 xl[NW][2][kWave];
  wide_body<T, R, NW, JointOut>(w, rows, cols, x, xs, n_tok, out, xl);
}

// a prompt's matrix of at most R rows (the mixers' inject, the shared expert's gate): wide_kernel's 8 waves a block
// would be 8 R rows, all but R of them past the end, read and summed for nothing. here a wave all R rows for its own
// NW tokens, their x straight from memory (a wave's own: no LDS, no barrier). lane l sums its chunks l, l + 32, ...
// in order, 8 fmaf a chunk, then the tree - wide_kernel's sums, so its bits
template <quant::Type T, int R, int NW>
__global__ __launch_bounds__(kWave* kWavesPerBlock) void narrow_kernel(const uint8_t* __restrict__ w, uint32_t rows,
                                                                        uint32_t cols, const float* __restrict__ x,
                                                                        uint32_t xs, uint32_t n_tok,
                                                                        float* __restrict__ y, uint32_t ys) {
  const uint32_t t0 = (blockIdx.x * kWavesPerBlock + threadIdx.x / kWave) * NW;
  const int lane = threadIdx.x % kWave;
  if (t0 >= n_tok) return;  // the whole wave
  const uint8_t* base[R];  // a row past the end reads row 0 and stores nothing
  uint32_t rid[R];
  for (int q = 0; q < R; q++) rid[q] = (uint32_t) q < rows ? (uint32_t) q : 0, base[q] = quant::row_base<T>(w, rid[q], cols);
  const float* xt[NW];  // a tile past n_tok computes its last token again and stores none of it
  for (int t = 0; t < NW; t++) xt[t] = x + (uint64_t) (t0 + t < n_tok ? t0 + t : n_tok - 1) * xs;
  const uint32_t chunks = cols / quant::kChunk;
  float acc[R][NW];
  for (int q = 0; q < R; q++)
    for (int t = 0; t < NW; t++) acc[q][t] = 0.0f;
  for (uint32_t c = lane; c < chunks; c += kWave) {
    float v[R][quant::kChunk];
    for (int q = 0; q < R; q++) {
      int k;
      const uint8_t* b = quant::chunk_at<T>(base[q], rid[q], c, &k);
      quant::decode<T>(b, k, v[q]);
    }
    for (int t = 0; t < NW; t++) {
      const float4 a = ((const float4*) (xt[t] + (uint64_t) c * quant::kChunk))[0];
      const float4 b = ((const float4*) (xt[t] + (uint64_t) c * quant::kChunk))[1];
      for (int q = 0; q < R; q++) {
        const float* vv = v[q];
        float m = acc[q][t];
        m = fmaf(vv[0], a.x, m), m = fmaf(vv[1], a.y, m), m = fmaf(vv[2], a.z, m), m = fmaf(vv[3], a.w, m);
        m = fmaf(vv[4], b.x, m), m = fmaf(vv[5], b.y, m), m = fmaf(vv[6], b.z, m), m = fmaf(vv[7], b.w, m);
        acc[q][t] = m;
      }
    }
  }
  for (int q = 0; q < R; q++)
    for (int t = 0; t < NW; t++) {
      float m = acc[q][t];
      for (int o = kWave / 2; o > 0; o >>= 1) m += __shfl_xor(m, o, kWave);
      if (lane == 0 && (uint32_t) q < rows && t0 + t < n_tok) y[(uint64_t) (t0 + t) * ys + q] = m;
    }
}

template <quant::Type T, int R, int NW>
bool narrow_launch(const void* w, uint32_t rows, uint32_t cols, const float* x, uint32_t xs, uint32_t n_tok, float* y,
                   uint32_t ys, hipStream_t s) {
  const uint32_t per_block = kWavesPerBlock * NW;
  narrow_kernel<T, R, NW><<<(n_tok + per_block - 1) / per_block, kWave * kWavesPerBlock, 0, s>>>(
      (const uint8_t*) w, rows, cols, x, xs, n_tok, y, ys);
  return hipGetLastError() == hipSuccess;
}

template <quant::Type T, int R, int NW>
bool wide_launch(const void* w, uint32_t rows, uint32_t cols, const float* x, uint32_t xs, uint32_t n_tok, float* y,
                 uint32_t ys, hipStream_t s) {
  const uint32_t per_block = kWavesPerBlock * R;
  wide_kernel<T, R, NW><<<dim3((rows + per_block - 1) / per_block, (n_tok + NW - 1) / NW), kWave * kWavesPerBlock, 0,
                          s>>>((const uint8_t*) w, rows, cols, x, xs, n_tok, y, ys);
  return hipGetLastError() == hipSuccess;
}

template <quant::Type T, int R, int NW>
bool wide_joint_launch(const void* w, uint32_t rows, uint32_t cols, const float* x, uint32_t xs, uint32_t n_tok,
                       const JointOut& out, hipStream_t s) {
  const uint32_t per_block = kWavesPerBlock * R;
  wide_joint_kernel<T, R, NW><<<dim3((rows + per_block - 1) / per_block, (n_tok + NW - 1) / NW), kWave * kWavesPerBlock,
                                0, s>>>((const uint8_t*) w, rows, cols, x, xs, n_tok, out);
  return hipGetLastError() == hipSuccess;
}

// n matrices of the same shape and type at once (blockIdx.y the matrix): matrix m's w from the table, its x at
// x + (m / x_div) * x_mat (x_mat 0: one x for all), its y at y + m * rows; each row the sums of rows_of, so the bits
// of kernel's
template <quant::Type T, int R, int U>
__global__ __launch_bounds__(kWave* kWavesPerBlock) void group_kernel(const uint8_t* const* __restrict__ w,
                                                                       uint32_t rows, uint32_t cols,
                                                                       const float* __restrict__ x, uint32_t x_mat,
                                                                       uint32_t x_div, float* __restrict__ y) {
  const uint32_t m = blockIdx.y;
  rows_of<T, 1, R, U>(w[m], rows, cols, x + (uint64_t) (m / x_div) * x_mat, cols, y + (uint64_t) m * rows, rows);
}

// matrices of one shape, each with its own few tokens (blockIdx.y the matrix m): its first cnt[m] (<= NT) tokens'
// rows from row xrow[m] of x and of y - an expert once for every token that picked it (forward_lane's verify). its
// rows NT .. past cnt[m] are summed and not stored (x is read there: the caller's rows past the last are its own);
// each row the sums of rows_of, so the bits of a token alone
template <quant::Type T, int NT, int R, int U>
__global__ __launch_bounds__(kWave* kWavesPerBlock) void group_tok_kernel(const uint8_t* const* __restrict__ w,
                                                                           const int32_t* __restrict__ cnt,
                                                                           const int32_t* __restrict__ xrow,
                                                                           uint32_t rows, uint32_t cols,
                                                                           const float* __restrict__ x, uint32_t xs,
                                                                           float* __restrict__ y, uint32_t ys) {
  const uint32_t m = blockIdx.y;
  if (!cnt[m]) return;  // an entry past a table's live ones (q4x_expert_groups' bound)
  const uint64_t r0 = (uint64_t) xrow[m];
  rows_of<T, NT, R, U>(w[m], rows, cols, x + r0 * xs, xs, y + r0 * ys, ys, (uint32_t) cnt[m]);
}

// group_tok_kernel's matrices of exactly NT tokens alone (the rest another launch's: mv_group_tok splits a table by
// count, so a matrix of one token does not pay for the table's most) - a kernel of its own, group_tok_kernel's code
// untouched (its registers: a template parameter added there moved Q3_K's one-token kernel 122 -> 152 VGPRs, 123 ->
// 186 us)
template <quant::Type T, int NT, int R, int U>
__global__ __launch_bounds__(kWave* kWavesPerBlock) void group_tok_exact_kernel(const uint8_t* const* __restrict__ w,
                                                                                 const int32_t* __restrict__ cnt,
                                                                                 const int32_t* __restrict__ xrow,
                                                                                 uint32_t rows, uint32_t cols,
                                                                                 const float* __restrict__ x, uint32_t xs,
                                                                                 float* __restrict__ y, uint32_t ys) {
  const uint32_t m = blockIdx.y;
  if (cnt[m] != NT) return;
  const uint64_t r0 = (uint64_t) xrow[m];
  rows_of<T, NT, R, U>(w[m], rows, cols, x + r0 * xs, xs, y + r0 * ys, ys, (uint32_t) NT);
}

template <quant::Type T, int NT, int R, int U, int WPB = kWavesPerBlock>
bool launch(const void* w, uint32_t rows, uint32_t cols, const float* x, uint32_t xs, float* y, uint32_t ys,
            hipStream_t s) {
  const uint32_t per_block = WPB * R;
  kernel<T, NT, R, U, WPB><<<(rows + per_block - 1) / per_block, kWave * WPB, 0, s>>>((const uint8_t*) w, rows, cols,
                                                                                    x, xs, y, ys);
  return hipGetLastError() == hipSuccess;
}

template <quant::Type T, int NT, int R, int U, int WPB = kWavesPerBlock>
bool joint_launch(const void* w, uint32_t rows, uint32_t cols, const float* x, uint32_t xs, const JointOut& out,
                  hipStream_t s) {
  const uint32_t per_block = WPB * R;
  joint_kernel<T, NT, R, U, WPB><<<(rows + per_block - 1) / per_block, kWave * WPB, 0, s>>>((const uint8_t*) w, rows,
                                                                                          cols, x, xs, out);
  return hipGetLastError() == hipSuccess;
}

template <quant::Type T, int R, int U>
bool group_launch(const void* const* w, uint32_t n, uint32_t rows, uint32_t cols, const float* x, uint32_t x_mat,
                  uint32_t x_div, float* y, hipStream_t s) {
  const uint32_t per_block = kWavesPerBlock * R;
  group_kernel<T, R, U><<<dim3((rows + per_block - 1) / per_block, n), kWave * kWavesPerBlock, 0, s>>>(
      (const uint8_t* const*) w, rows, cols, x, x_mat, x_div, y);
  return hipGetLastError() == hipSuccess;
}

}  // namespace mv
