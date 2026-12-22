#pragma once
#include "ops.h"

// Matrix products over quantized rows. A wave holds kRows output rows by T prompt rows: each input is loaded once for
// kRows of them, each weight once for T. Lane i sums elements i, i + 32, ... in order whatever T is, so a row's bits do
// not depend on the rows read beside it.
constexpr int kRows = 4, kTile = 8, kWaves = 8;
constexpr int kBlock = 32 * kWaves, kBlockRows = kRows * kWaves;

template <int bits> __device__ float block_weight(const byte_t *b, int lane)
{
  const float scale = __half2float(*(const __half *)b);
  if constexpr (bits == 8)
    return scale * int(((const signed char *)b)[2 + lane]);
  return scale * (int((b[2 + lane % 16] >> (lane < 16 ? 0 : 4)) & 15) - 8);
}

template <int bits, int T>
__device__ void products(const byte_t *w, const float *const (&x)[T], int n, float (&sum)[kRows][T])
{
  constexpr int bytes = 2 + bits * 4;
  const int lane = threadIdx.x % 32;
  const size_t stride = size_t(n / 32) * bytes;
  float acc[kRows][T] = {};
  for (int b = 0; b < n / 32; ++b)
  {
    float a[kRows];
#pragma unroll
    for (int r = 0; r < kRows; ++r)
      a[r] = block_weight<bits>(w + r * stride + b * bytes, lane);
#pragma unroll
    for (int t = 0; t < T; ++t)
    {
      const float v = x[t][b * 32 + lane];
#pragma unroll
      for (int r = 0; r < kRows; ++r)
        acc[r][t] = fmaf(a[r], v, acc[r][t]);
    }
  }
#pragma unroll
  for (int r = 0; r < kRows; ++r)
#pragma unroll
    for (int t = 0; t < T; ++t)
      sum[r][t] = sum32(acc[r][t]);
}
__device__ float relu2(float a) { return fmaxf(a, 0) * fmaxf(a, 0); }

template <int T>
__global__ __launch_bounds__(kBlock) void dense_rows(const byte_t *w, const float *x, float *y, int n, int m, int count,
                                                   bool add, bool relu)
{
  const int row = blockIdx.x * kBlockRows + threadIdx.x / 32 * kRows, start = blockIdx.y * T;
  const float *in[T];
#pragma unroll
  for (int t = 0; t < T; ++t)
    in[t] = x + size_t(min(start + t, count - 1)) * n;
  float sum[kRows][T];
  products<8, T>(w + size_t(row) * (n / 32) * 34, in, n, sum);
  if (threadIdx.x % 32)
    return;
  for (int t = 0; t < T && start + t < count; ++t)
#pragma unroll
    for (int r = 0; r < kRows; ++r)
    {
      const float a = relu ? relu2(sum[r][t]) : sum[r][t];
      float &to = y[size_t(start + t) * m + row + r];
      to = add ? to + a : a;
    }
}

// The prompt rows each expert was chosen for: slot = row * active + rank, so outputs keep their rank's place in mix.
struct Routes
{
  int count[experts];
  int slot[experts][max_chunk];
};
__global__ void group_routes(const int *ids, Routes *routes, int n)
{
  int expert = threadIdx.x, count = 0;
  for (int i = 0; i < n * active; ++i)
    if (ids[i] == expert && count < max_chunk)
      routes->slot[expert][count++] = i;
  routes->count[expert] = count;
}

template <bool down, int T>
__device__ void expert_tile(const byte_t *w, const float *x, float *y, const int *slot, int count, int row)
{
  constexpr int n = down ? width : hidden, m = down ? hidden : width;
  const float *in[T];
  int to[T];
#pragma unroll
  for (int t = 0; t < T; ++t)
  {
    to[t] = slot[min(t, count - 1)];
    in[t] = x + size_t(down ? to[t] : to[t] / active) * n;
  }
  float sum[kRows][T];
  products<4, T>(w, in, n, sum);
  if (threadIdx.x % 32)
    return;
  for (int t = 0; t < T && t < count; ++t)
#pragma unroll
    for (int r = 0; r < kRows; ++r)
      y[size_t(to[t]) * m + row + r] = down ? sum[r][t] : relu2(sum[r][t]);
}

template <bool down>
__global__ __launch_bounds__(kBlock) void expert_rows(const byte_t *w, const float *x, float *y, const Routes *routes)
{
  constexpr int n = down ? width : hidden, m = down ? hidden : width;
  const int expert = blockIdx.y, count = routes->count[expert];
  const int row = blockIdx.x * kBlockRows + threadIdx.x / 32 * kRows;
  w += (size_t(expert) * m + row) * (n / 32) * 18;
  for (int at = 0; at < count; at += kTile)
  {
    const int left = count - at;
    const int *slot = routes->slot[expert] + at;
    if (left > 4)
      expert_tile<down, kTile>(w, x, y, slot, left, row);
    else if (left > 1)
      expert_tile<down, 4>(w, x, y, slot, left, row);
    else
      expert_tile<down, 1>(w, x, y, slot, left, row);
  }
}
