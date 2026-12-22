#pragma once
#include "ops.h"

// Causal attention over spans of kSpan positions. Keys are stored by dimension, 32 positions together, so a lane
// scores one position and needs no reduction; values are stored by position. Spans start at multiples of kSpan
// whatever the chunk, so an output depends only on its position.
constexpr int kSpan = 128, kSpanRegs = kSpan / 32, kDimRegs = head_dim / 32;
constexpr int heads_q = inner / head_dim;
constexpr int kQueries = 4, kQueryRows = 32; // prompt rows a wave scores (eight spill registers), and a block's

__global__ void store_keys(const float *rows, float *keys, int pos)
{
  const int p = pos + blockIdx.y, d = blockIdx.x * blockDim.x + threadIdx.x;
  keys[(size_t(p / 32) * kv + d) * 32 + p % 32] = rows[size_t(blockIdx.y) * kv + d];
}
__device__ float lane_of(float v, int lane) { return __int_as_float(__builtin_amdgcn_readlane(__float_as_int(v), lane)); }
__device__ float max32(float a)
{
  for (int d = 16; d; d /= 2)
    a = fmaxf(a, __shfl_xor(a, d, 32));
  return a;
}
__device__ float total32(float a)
{
  for (int d = 16; d; d /= 2)
    a += __shfl_xor(a, d, 32);
  return a;
}

// One span's share of Q rows' outputs: values weighted by exp(score - top), their weights' sum, and top.
template <int Q> struct Share
{
  float a[Q][kDimRegs], total[Q], top[Q];
};
template <int Q>
__device__ void share_of(const float (&query)[Q][kDimRegs], const int (&last)[Q], const float *keys, const float *values,
                         int base, Share<Q> &out)
{
  const int lane = threadIdx.x % 32;
  float s[Q][kSpanRegs] = {};
#pragma unroll
  for (int j = 0; j < kDimRegs; ++j)
#pragma unroll 4
    for (int l = 0; l < 32; ++l)
    {
      float key[kSpanRegs];
#pragma unroll
      for (int b = 0; b < kSpanRegs; ++b)
        key[b] = keys[(b * kv + j * 32 + l) * 32 + lane];
#pragma unroll
      for (int i = 0; i < Q; ++i)
      {
        const float c = lane_of(query[i][j], l);
#pragma unroll
        for (int b = 0; b < kSpanRegs; ++b)
          s[i][b] = fmaf(c, key[b], s[i][b]);
      }
    }
#pragma unroll
  for (int i = 0; i < Q; ++i)
  {
    float top = -INFINITY, sum = 0;
#pragma unroll
    for (int b = 0; b < kSpanRegs; ++b)
    {
      if (base + b * 32 + lane > last[i])
        s[i][b] = -INFINITY;
      top = fmaxf(top, s[i][b]);
    }
    out.top[i] = top = max32(top);
#pragma unroll
    for (int b = 0; b < kSpanRegs; ++b)
      sum += s[i][b] = base > last[i] ? 0 : expf(s[i][b] - top);
    out.total[i] = total32(sum);
#pragma unroll
    for (int j = 0; j < kDimRegs; ++j)
      out.a[i][j] = 0;
  }
#pragma unroll
  for (int b = 0; b < kSpanRegs; ++b)
#pragma unroll 4
    for (int l = 0; l < 32; ++l)
    {
      float value[kDimRegs];
#pragma unroll
      for (int j = 0; j < kDimRegs; ++j)
        value[j] = values[(b * 32 + l) * kv + j * 32 + lane];
#pragma unroll
      for (int i = 0; i < Q; ++i)
      {
        const float c = lane_of(s[i][b], l);
#pragma unroll
        for (int j = 0; j < kDimRegs; ++j)
          out.a[i][j] = fmaf(c, value[j], out.a[i][j]);
      }
    }
}

// The spans' shares joined in order of position: the one order both kernels below use.
struct Joined
{
  float a[kDimRegs] = {}, total = 0, peak = -INFINITY;
  __device__ void add(const float (&part)[kDimRegs], float sum, float top)
  {
    const float m = fmaxf(peak, top), keep = expf(peak - m), take = expf(top - m);
#pragma unroll
    for (int j = 0; j < kDimRegs; ++j)
      a[j] = fmaf(a[j], keep, part[j] * take);
    total = fmaf(total, keep, sum * take);
    peak = m;
  }
  __device__ void store(float *out) const
  {
#pragma unroll
    for (int j = 0; j < kDimRegs; ++j)
      out[j * 32 + threadIdx.x % 32] = a[j] / total;
  }
};
template <int Q> __device__ void load_query(const float *q, int head, int first, int rows, float (&query)[Q][kDimRegs])
{
#pragma unroll
  for (int i = 0; i < Q; ++i)
#pragma unroll
    for (int j = 0; j < kDimRegs; ++j)
      query[i][j] = q[size_t(first + min(i, rows - 1)) * inner + head * head_dim + j * 32 + threadIdx.x % 32] *
                    0.08838834764831845f; // 1 / sqrt(head_dim)
}

// A prompt: a block is a head's kQueryRows rows, its waves reading the same keys and values.
__global__ __launch_bounds__(32 * kQueryRows / kQueries) void prompt_attention(const float *q, const float *k, const float *v, float *out, int pos, int count)
{
  constexpr int Q = kQueries;
  const int head = blockIdx.x, first = blockIdx.y * kQueryRows + threadIdx.x / 32 * Q;
  if (first >= count)
    return;
  const int side = head / 16 * head_dim, rows = min(Q, count - first), end = pos + first + rows;
  float query[Q][kDimRegs];
  load_query<Q>(q, head, first, rows, query);
  int last[Q];
#pragma unroll
  for (int i = 0; i < Q; ++i)
    last[i] = pos + first + i;
  Joined sum[Q];
  for (int base = 0; base < end; base += kSpan)
  {
    Share<Q> part;
    share_of<Q>(query, last, k + size_t(base) * kv + side * 32, v + size_t(base) * kv + side, base, part);
#pragma unroll
    for (int i = 0; i < Q; ++i)
      if (base <= last[i])
        sum[i].add(part.a[i], part.total[i], part.top[i]);
  }
#pragma unroll
  for (int i = 0; i < Q; ++i)
    if (i < rows)
      sum[i].store(out + size_t(first + i) * inner + head * head_dim);
}

// One row (decode): a wave a span, sixteen heads a block over the same keys and values, then the spans joined.
constexpr int kShare = head_dim + 2;
__global__ __launch_bounds__(512) void one_shares(const float *q, const float *k, const float *v, float *shares, int pos)
{
  const int side = blockIdx.x, head = side * 16 + threadIdx.x / 32, lane = threadIdx.x % 32, span = blockIdx.y, base = span * kSpan;
  float query[1][kDimRegs];
  load_query<1>(q, head, 0, 1, query);
  const int last[1] = {pos};
  Share<1> part;
  share_of<1>(query, last, k + size_t(base) * kv + side * head_dim * 32, v + size_t(base) * kv + side * head_dim, base, part);
  float *to = shares + (size_t(span) * heads_q + head) * kShare;
#pragma unroll
  for (int j = 0; j < kDimRegs; ++j)
    to[j * 32 + lane] = part.a[0][j];
  if (!lane)
    to[head_dim] = part.total[0], to[head_dim + 1] = part.top[0];
}
__global__ __launch_bounds__(32) void one_join(const float *shares, float *out, int pos)
{
  const int head = blockIdx.x, lane = threadIdx.x;
  Joined sum;
  for (int span = 0; span <= pos / kSpan; ++span)
  {
    const float *from = shares + (size_t(span) * heads_q + head) * kShare;
    float part[kDimRegs];
#pragma unroll
    for (int j = 0; j < kDimRegs; ++j)
      part[j] = from[j * 32 + lane];
    sum.add(part, from[head_dim], from[head_dim + 1]);
  }
  sum.store(out + head * head_dim);
}
