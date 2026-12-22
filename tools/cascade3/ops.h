#pragma once
#include "cascade.h"
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

using byte_t = unsigned char;
__device__ float sum32(float a)
{
  for (int d = 16; d; d /= 2)
    a += __shfl_down(a, d, 32);
  return a;
}
__global__ void embed(const byte_t *w, const int *ids, float *x)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  const byte_t *b = w + (size_t(ids[blockIdx.y]) * (hidden / 32) + i / 32) * 34;
  x[blockIdx.y * hidden + i] = __half2float(*(const __half *)b) * int(((const signed char *)b)[2 + i % 32]);
}
// The router's scores: FP32 weights, a wave a row.
__global__ void gate(const float *w, const float *x, float *y)
{
  const int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, lane = threadIdx.x % 32;
  w += row * hidden;
  x += blockIdx.y * hidden;
  float a = 0;
  for (int i = lane; i < hidden; i += 32)
    a = fmaf(w[i], x[i], a);
  a = sum32(a);
  if (!lane)
    y[blockIdx.y * experts + row] = a;
}
__global__ void rms(const float *x, const float *w, float *y, int n, int ng = 1)
{
  int j = threadIdx.x;
  x += blockIdx.x * n;
  y += blockIdx.x * n;
  w += blockIdx.x % ng * n;
  __shared__ float s[256];
  float a = 0;
  for (int i = j; i < n; i += 256)
    a += x[i] * x[i];
  s[j] = a;
  __syncthreads();
  for (int d = 128; d; d /= 2)
  {
    if (j < d)
      s[j] += s[j + d];
    __syncthreads();
  }
  float f = rsqrtf(s[0] / n + 1e-5f);
  for (int i = j; i < n; i += 256)
    y[i] = x[i] * w[i] * f;
}
// Lower index wins on ties, as in the scalar traversal.
__device__ void best32(float &value, int &id)
{
  for (int delta = 16; delta; delta /= 2)
  {
    float other = __shfl_down(value, delta, 32);
    int index = __shfl_down(id, delta, 32);
    if (other > value || (other == value && index < id))
      value = other, id = index;
  }
}

// A wave uses four candidate scores per lane. Apply the correction only
// when choosing experts, then normalize the original sigmoid weights.
__global__ void select_routes(const float *p, const float *bias, int *ids, float *coeff)
{
  int t = blockIdx.x, lane = threadIdx.x;
  p += t * experts;
  ids += t * active;
  coeff += t * active;
  float original[4], corrected[4];
  for (int j = 0; j < 4; ++j)
  {
    int i = j * 32 + lane;
    original[j] = 1 / (1 + expf(-p[i]));
    corrected[j] = original[j] + bias[i];
  }
  float total = 0;
  for (int k = 0; k < active; ++k)
  {
    int winner = lane;
    float score = corrected[0];
    for (int j = 1; j < 4; ++j)
      if (corrected[j] > score)
        score = corrected[j], winner = j * 32 + lane;
    best32(score, winner);
    winner = __shfl(winner, 0, 32);
    float value = __shfl(original[winner / 32], winner % 32, 32);
    if (lane == winner % 32)
      corrected[winner / 32] = -INFINITY;
    if (!lane)
    {
      ids[k] = winner;
      total += coeff[k] = value;
    }
  }
  if (!lane)
    for (int k = 0; k < active; ++k)
      coeff[k] *= 2.5f / (total + 1e-20f);
}

__global__ void mix(float *x, const float *out, const float *coeff)
{
  int t = blockIdx.y, i = blockIdx.x * 128 + threadIdx.x;
  float a = 0;
  for (int k = 0; k < active; k++)
    a += out[(t * active + k) * hidden + i] * coeff[t * active + k];
  x[t * hidden + i] += a;
}
__device__ float silu(float x) { return x / (1 + expf(-x)); }
__global__ void conv(const float *in, float *hist, const float *w, const float *bias, float *out, int count)
{
  int i = blockIdx.x * 128 + threadIdx.x;
  float a = hist[i], b = hist[channels + i], c = hist[2 * channels + i];
  w += i * taps;
  for (int t = 0; t < count; t++)
  {
    float d = in[t * projection + inner + i];
    out[t * channels + i] = silu(bias[i] + a * w[0] + b * w[1] + c * w[2] + d * w[3]);
    a = b;
    b = c;
    c = d;
  }
  hist[i] = a;
  hist[channels + i] = b;
  hist[2 * channels + i] = c;
}
// A wave owns one channel. Keep its 128 state elements in registers across the chunk.
__global__ void scan(const float *in, const float *u, float *s, const float *A, const float *D,
                     const float *bias, float *out, int count)
{
  int i = blockIdx.x * 4 + threadIdx.x / 32, j = threadIdx.x % 32, h = i / (inner / heads);
  s += i * state + j;
  float z[4];
  for (int k = 0; k < 4; k++)
    z[k] = s[k * 32];
  for (int t = 0; t < count; t++, in += projection, u += channels)
  {
    float d = in[inner + channels + h] + bias[h];
    float dt = d > 20 ? d : log1pf(expf(d)), decay = expf(dt * A[h]);
    auto B = u + inner + (i / (inner / groups)) * state + j;
    float a = 0;
    for (int k = 0; k < 4; k++)
    {
      z[k] = decay * z[k] + dt * u[i] * B[k * 32];
      a += z[k] * B[groups * state + k * 32];
    }
    a = sum32(a);
    if (!j)
      out[t * inner + i] = (a + D[h] * u[i]) * silu(in[i]);
  }
  for (int k = 0; k < 4; k++)
    s[k * 32] = z[k];
}
