// Qwen3.8-Flash-Next's attention inputs (include/osmos/gpu/q4x_ops.h): q's and k's norm and rotation, the cache's
// Q8_0 rows - the attention itself the core's (attn_core_heads.h: q4x_attn and q4x_attn_lists there)
#include "block.h"
#include "port.h"
#include "launch.h"
#include "rope.h"
#include "x16side.h"

extern "C" {
#include "osmos/gpu/q4x_ops.h"
}

namespace {

using launches::st;
using launches::ok;

constexpr int kHead = Q4X_HEAD_DIM;  // a head's dim: a block's threads, a value a thread


template <uint32_t N>
struct QkBatch {
  Q4xQkRun r[N];
};

template <uint32_t N>
struct KvPutBatch {
  Q4xKvPutRun r[N];
};

template <uint32_t N>
struct QkKvBatch {
  Q4xQkKvRun r[N];
};

__device__ inline void q8_0_wave_store(float v, uint8_t* blk, uint32_t lane) {
  float amax = fabsf(v);
  for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor(amax, o, 32));
  const float d = amax / 127.0f, id = d ? 1.0f / d : 0.0f;
  blk[2 + lane] = (uint8_t) (int8_t) roundf(v * id);
  if (lane == 0) *(_Float16*) blk = (_Float16) d;
}

// a block a (head, token, run): blockIdx.x < heads a q head, past them a KV head - a head H wide, a thread a dim. q's
// row with its gate beside each head (Qwen's: [q h, gate h], the gate copied out) or plain (gate NULL: LFM3's, its gate
// its own matrix). the norm, then the first rope.dim rotated in pairs (i, i + rope.dim / 2) for i < rope.pairs -
// theta_i a running product as ggml's rope cache builds it - the pairs past them (LFM3's zero tail) unrotated, times
// the rotation's magnitude (cos mscale, sin 0: Liquid's). no norms (both NULL): the rotation alone
template <int H, uint32_t N>
__global__ __launch_bounds__(H) void qk_runs_kernel(QkBatch<N> b, uint32_t heads, uint32_t kv_heads, Q4xRope rope,
                                                    const float* q_norm, const float* k_norm, float eps) {
  __shared__ float lds[H], y[H];
  const Q4xQkRun& run = b.r[blockIdx.z];
  const uint32_t h = blockIdx.x, t = blockIdx.y, d = threadIdx.x;
  if (t >= run.n_tok) return;
  const bool is_q = h < heads;
  const uint32_t g = is_q ? h : h - heads;
  float x;
  if (is_q && run.gate) {
    const float* row = run.qfull + (uint64_t) t * 2 * heads * H + 2ull * h * H;
    x = row[d];
    run.gate[((uint64_t) t * heads + h) * H + d] = row[H + d];
  } else if (is_q) {
    x = run.qfull[((uint64_t) t * heads + h) * H + d];
  } else {
    x = run.k[((uint64_t) t * kv_heads + g) * H + d];
  }
  const float* w = is_q ? q_norm : k_norm;  // NULL (both, the host's check): no norm - MiniCPM5's
  if (w) {
    const float r = 1.0f / sqrtf(block_sum<H>(x * x, lds) / (float) H + eps);
    y[d] = x * r * w[d];
  } else {
    y[d] = x;
  }
  __syncthreads();
  float v = y[d];
  const uint32_t half = rope.dim / 2;
  if (d < rope.dim) {
    const uint32_t i = d % half;
    if (i < rope.pairs) {
      float c, s;
      rope_cs(rope, rope_at(rope, run.mpos ? run.mpos + (uint64_t) t * 3 : nullptr, (float) (run.pos0 + (int32_t) t), i),
              i, &c, &s);
      const float x0 = y[i], x1 = y[i + half];
      v = d < half ? x0 * c - x1 * s : x0 * s + x1 * c;
    } else {
      v = y[d] * rope.mscale;
    }
  }
  if (is_q)
    run.q[((uint64_t) t * heads + h) * H + d] = v;
  else
    run.k_out[((uint64_t) t * kv_heads + g) * H + d] = v;
}

// a thread a Q8_0 block of a row, blockIdx.y the run, blockIdx.z 0 for K and 1 for V: its scale, then its 32 values
// rounded to nearest (ggml's quantize_row_q8_0)
template <uint32_t N>
__global__ void kv_put_runs_kernel(KvPutBatch<N> b, uint32_t bpr) {
  const Q4xKvPutRun& run = b.r[blockIdx.y];
  const bool is_v = blockIdx.z != 0;
  const float* x = is_v ? run.v : run.k;
  uint8_t* dst = (uint8_t*) (is_v ? run.vc : run.kc);
  if (!x) return;
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= run.n_tok * bpr) return;
  uint64_t dst_blk = i;
  if (run.block_table) {
    const uint32_t t = i / bpr, bi = i % bpr;
    const uint32_t lp = (uint32_t) run.pos0 + t;
    const uint64_t pt = (uint64_t) (uint32_t) run.block_table[lp / run.page_size] * run.page_size +
                        (lp & (run.page_size - 1u));
    dst_blk = pt * bpr + bi;
  }
  uint8_t* blk = dst + dst_blk * Q4X_KV_BLOCK_BYTES;
  *(_Float16*) blk = (_Float16) q8_0_block<Q4X_KV_BLOCK>(x + (uint64_t) i * Q4X_KV_BLOCK, 1, blk + 2);
}

template <uint32_t N>
bool launch_qk_n(const Q4xQkRun* runs, uint32_t m, uint32_t heads, uint32_t kv_heads, uint32_t dim, const Q4xRope& rope,
                 const float* q_norm, const float* k_norm, float eps, hipStream_t s) {
  QkBatch<N> b{};
  uint32_t max_tok = 0;
  for (uint32_t i = 0; i < m; i++) {
    b.r[i] = runs[i];
    if (b.r[i].n_tok > max_tok) max_tok = b.r[i].n_tok;
  }
  const dim3 grid(heads + kv_heads, max_tok, m);
  if (dim == kHead)
    qk_runs_kernel<kHead, N><<<grid, kHead, 0, s>>>(b, heads, kv_heads, rope, q_norm, k_norm, eps);
  else
    qk_runs_kernel<Q4X_QK_HEAD_NARROW, N><<<grid, Q4X_QK_HEAD_NARROW, 0, s>>>(b, heads, kv_heads, rope, q_norm, k_norm,
                                                                              eps);
  return ok();
}

template <int H, uint32_t N>
__global__ __launch_bounds__(H) void qk_kv_put_runs_kernel(QkKvBatch<N> b, uint32_t heads, uint32_t kv_heads,
                                                           Q4xRope rope, const float* q_norm, const float* k_norm,
                                                           float eps) {
  __shared__ float lds[H], y[H];
  const Q4xQkKvRun& run = b.r[blockIdx.z];
  const uint32_t h = blockIdx.x, t = blockIdx.y, d = threadIdx.x;
  if (t >= run.n_tok) return;
  const uint32_t bpr = kv_heads * (H / Q4X_KV_BLOCK);
  const auto kv_blk = [&](void* dst, uint32_t g) -> uint8_t* {
    uint64_t pt = t;
    if (run.block_table) {
      const uint32_t lp = (uint32_t) run.pos0 + t;
      pt = (uint64_t) (uint32_t) run.block_table[lp / run.page_size] * run.page_size + (lp & (run.page_size - 1u));
    }
    const uint32_t bi = g * (H / Q4X_KV_BLOCK) + (d / Q4X_KV_BLOCK);
    return (uint8_t*) dst + (pt * bpr + bi) * Q4X_KV_BLOCK_BYTES;
  };
  if (h >= heads + kv_heads) {
    if (!run.v) return;
    const uint32_t g = h - heads - kv_heads;
    const float v = run.v[((uint64_t) t * kv_heads + g) * H + d];
    q8_0_wave_store(v, kv_blk(run.vc, g), d & (Q4X_KV_BLOCK - 1u));
    return;
  }
  const bool is_q = h < heads;
  const uint32_t g = is_q ? h : h - heads;
  float x;
  if (is_q && run.gate) {
    const float* row = run.qfull + (uint64_t) t * 2 * heads * H + 2ull * h * H;
    x = row[d];
    run.gate[((uint64_t) t * heads + h) * H + d] = row[H + d];
  } else if (is_q) {
    x = run.qfull[((uint64_t) t * heads + h) * H + d];
  } else {
    x = run.k[((uint64_t) t * kv_heads + g) * H + d];
  }
  const float* w = is_q ? q_norm : k_norm;
  if (w) {
    const float r = 1.0f / sqrtf(block_sum<H>(x * x, lds) / (float) H + eps);
    y[d] = x * r * w[d];
  } else {
    y[d] = x;
  }
  __syncthreads();
  float v = y[d];
  const uint32_t half = rope.dim / 2;
  if (d < rope.dim) {
    const uint32_t i = d % half;
    if (i < rope.pairs) {
      float c, s;
      rope_cs(rope, rope_at(rope, run.mpos ? run.mpos + (uint64_t) t * 3 : nullptr, (float) (run.pos0 + (int32_t) t), i),
              i, &c, &s);
      const float x0 = y[i], x1 = y[i + half];
      v = d < half ? x0 * c - x1 * s : x0 * s + x1 * c;
    } else {
      v = y[d] * rope.mscale;
    }
  }
  if (is_q) {
    run.q[((uint64_t) t * heads + h) * H + d] = v;
  } else {
    if (run.k_out) run.k_out[((uint64_t) t * kv_heads + g) * H + d] = v;
    q8_0_wave_store(v, kv_blk(run.kc, g), d & (Q4X_KV_BLOCK - 1u));
  }
}

template <uint32_t N>
bool launch_qk_kv_n(const Q4xQkKvRun* runs, uint32_t m, uint32_t heads, uint32_t kv_heads, uint32_t dim,
                    const Q4xRope& rope, const float* q_norm, const float* k_norm, float eps, hipStream_t s) {
  QkKvBatch<N> b{};
  uint32_t max_tok = 0;
  bool has_v = false;
  for (uint32_t i = 0; i < m; i++) {
    b.r[i] = runs[i];
    if (b.r[i].n_tok > max_tok) max_tok = b.r[i].n_tok;
    if (b.r[i].v) has_v = true;
  }
  const dim3 grid(heads + (has_v ? 2u * kv_heads : kv_heads), max_tok, m);
  if (dim == kHead)
    qk_kv_put_runs_kernel<kHead, N><<<grid, kHead, 0, s>>>(b, heads, kv_heads, rope, q_norm, k_norm, eps);
  else
    qk_kv_put_runs_kernel<Q4X_QK_HEAD_NARROW, N><<<grid, Q4X_QK_HEAD_NARROW, 0, s>>>(b, heads, kv_heads, rope, q_norm,
                                                                                     k_norm, eps);
  return ok();
}

template <uint32_t N>
bool launch_kv_put_n(const Q4xKvPutRun* runs, uint32_t m, uint32_t bpr, hipStream_t s) {
  KvPutBatch<N> b{};
  uint32_t max_tok = 0;
  bool has_v = false;
  for (uint32_t i = 0; i < m; i++) {
    b.r[i] = runs[i];
    if (b.r[i].n_tok > max_tok) max_tok = b.r[i].n_tok;
    if (b.r[i].v) has_v = true;
  }
  const uint32_t max_blocks = max_tok * bpr;
  const uint32_t threads = max_blocks <= 32 ? 32u : max_blocks <= 64 ? 64u : 256u;
  const dim3 grid((max_blocks + threads - 1) / threads, m, has_v ? 2u : 1u);
  kv_put_runs_kernel<N><<<grid, threads, 0, s>>>(b, bpr);
  return ok();
}

}  // namespace

extern "C" bool q4x_rope(uint32_t dim, uint32_t pairs, float base, uint32_t native_ctx, uint32_t ctx, Q4xTheta theta,
                         Q4xRope* rope) {
  if (!rope || !dim || dim % 2 || !pairs || pairs > dim / 2 || !native_ctx || !ctx ||
      (theta != Q4X_THETA_GGML && theta != Q4X_THETA_HF) ||
      (uint64_t) ctx > 64ull * native_ctx || !(base > 1.0f))
    return false;
  if (dim / 2 > Q4X_ROPE_PAIRS_MAX) return false;
  *rope = Q4xRope{dim, pairs, powf(base, -2.0f / (float) dim), 1.0f, 0.0f, 0.0f, 0.0f, 1.0f, theta, {}};
  for (uint32_t i = 0; theta == Q4X_THETA_HF && i < dim / 2; i++)
    rope->inv_freq[i] = 1.0f / powf(base, (float) (2 * i) / (float) dim);
  if (ctx <= native_ctx) return true;  // the plain rotation
  // the model card's static YaRN, llama.cpp's for it: ext 1, beta_fast 32 / beta_slow 1 (ggml_rope_yarn_corr_dims)
  const float factor = (float) ctx / (float) native_ctx;
  const auto corr = [&](float beta) {
    return (float) dim * logf((float) native_ctx / (beta * 2.0f * (float) M_PI)) / (2.0f * logf(base));
  };
  rope->freq_scale = 1.0f / factor, rope->ext_factor = 1.0f;
  rope->corr_lo = fmaxf(0.0f, floorf(corr(32.0f))), rope->corr_hi = fminf((float) (dim - 1), ceilf(corr(1.0f)));
  rope->mscale = 1.0f + 0.1f * logf(1.0f / rope->freq_scale);
  return true;
}

extern "C" bool q4x_qk_runs(const Q4xQkRun* runs, uint32_t n_runs, uint32_t heads, uint32_t kv_heads, uint32_t dim,
                            const Q4xRope* rope, const float* q_norm, const float* k_norm, float eps, void* stream) {
  if (!runs || !n_runs || !rope || (q_norm == nullptr) != (k_norm == nullptr) || !kv_heads || (dim != kHead && dim != Q4X_QK_HEAD_NARROW) ||
      !rope->dim || rope->dim > dim || rope->dim % 2 || !rope->pairs || rope->pairs > rope->dim / 2)
    return false;
  for (uint32_t r = 0; r < n_runs; r++)
    if ((heads && (!runs[r].qfull || !runs[r].q)) || !runs[r].k || !runs[r].k_out || !runs[r].n_tok || runs[r].pos0 < 0)
      return false;
  const hipStream_t s = st(stream);
  for (uint32_t r0 = 0; r0 < n_runs; r0 += Q4X_ATTN_RUNS_MAX) {
    const uint32_t m = n_runs - r0 < Q4X_ATTN_RUNS_MAX ? n_runs - r0 : Q4X_ATTN_RUNS_MAX;
    const bool launched = m == 1   ? launch_qk_n<1>(runs + r0, m, heads, kv_heads, dim, *rope, q_norm, k_norm, eps, s)
                          : m <= 8 ? launch_qk_n<8>(runs + r0, m, heads, kv_heads, dim, *rope, q_norm, k_norm, eps, s)
                                   : launch_qk_n<Q4X_ATTN_RUNS_MAX>(runs + r0, m, heads, kv_heads, dim, *rope, q_norm,
                                                                    k_norm, eps, s);
    if (!launched) return false;
  }
  return true;
}

extern "C" bool q4x_qk(const float* qfull, const float* k, uint32_t n_tok, uint32_t heads, uint32_t kv_heads,
                       uint32_t dim, const Q4xRope* rope, const float* q_norm, const float* k_norm, float eps,
                       int32_t pos0, float* q, float* gate, float* k_out, void* stream) {
  const Q4xQkRun run = {qfull, k, q, gate, k_out, n_tok, pos0};
  return q4x_qk_runs(&run, 1, heads, kv_heads, dim, rope, q_norm, k_norm, eps, stream);
}

extern "C" uint64_t q4x_kv_row_bytes(uint32_t values) {
  return (uint64_t) values / Q4X_KV_BLOCK * Q4X_KV_BLOCK_BYTES;
}

extern "C" bool q4x_kv_put_runs(const Q4xKvPutRun* runs, uint32_t n_runs, uint32_t values, void* stream) {
  if (!runs || !n_runs || !values || values % Q4X_KV_BLOCK) return false;
  for (uint32_t r = 0; r < n_runs; r++)
    if (!runs[r].k || !runs[r].kc || (runs[r].v != nullptr) != (runs[r].vc != nullptr) || !runs[r].n_tok ||
        (runs[r].block_table != nullptr) != (runs[r].page_size != 0) ||
        (runs[r].page_size && ((runs[r].page_size & (runs[r].page_size - 1u)) || runs[r].pos0 < 0)))
      return false;
  const uint32_t bpr = values / Q4X_KV_BLOCK;
  const hipStream_t s = st(stream);
  for (uint32_t r0 = 0; r0 < n_runs; r0 += Q4X_ATTN_RUNS_MAX) {
    const uint32_t m = n_runs - r0 < Q4X_ATTN_RUNS_MAX ? n_runs - r0 : Q4X_ATTN_RUNS_MAX;
    const bool launched = m == 1   ? launch_kv_put_n<1>(runs + r0, m, bpr, s)
                          : m <= 8 ? launch_kv_put_n<8>(runs + r0, m, bpr, s)
                                   : launch_kv_put_n<Q4X_ATTN_RUNS_MAX>(runs + r0, m, bpr, s);
    if (!launched) return false;
  }
  return true;
}

extern "C" bool q4x_qk_kv_put_runs(const Q4xQkKvRun* runs, uint32_t n_runs, uint32_t heads, uint32_t kv_heads,
                                   uint32_t dim, const Q4xRope* rope, const float* q_norm, const float* k_norm,
                                   float eps, void* stream) {
  if (!runs || !n_runs || !rope || (q_norm == nullptr) != (k_norm == nullptr) || !kv_heads ||
      (dim != kHead && dim != Q4X_QK_HEAD_NARROW) || !rope->dim || rope->dim > dim || rope->dim % 2 || !rope->pairs ||
      rope->pairs > rope->dim / 2)
    return false;
  for (uint32_t r = 0; r < n_runs; r++)
    if ((heads && (!runs[r].qfull || !runs[r].q)) || !runs[r].k || !runs[r].kc ||
        (runs[r].v != nullptr) != (runs[r].vc != nullptr) || !runs[r].n_tok || runs[r].pos0 < 0 ||
        (runs[r].block_table != nullptr) != (runs[r].page_size != 0) ||
        (runs[r].page_size && (runs[r].page_size & (runs[r].page_size - 1u))))
      return false;
  const hipStream_t s = st(stream);
  for (uint32_t r0 = 0; r0 < n_runs; r0 += Q4X_ATTN_RUNS_MAX) {
    const uint32_t m = n_runs - r0 < Q4X_ATTN_RUNS_MAX ? n_runs - r0 : Q4X_ATTN_RUNS_MAX;
    const bool launched =
        m == 1   ? launch_qk_kv_n<1>(runs + r0, m, heads, kv_heads, dim, *rope, q_norm, k_norm, eps, s)
        : m <= 8 ? launch_qk_kv_n<8>(runs + r0, m, heads, kv_heads, dim, *rope, q_norm, k_norm, eps, s)
                 : launch_qk_kv_n<Q4X_ATTN_RUNS_MAX>(runs + r0, m, heads, kv_heads, dim, *rope, q_norm, k_norm, eps, s);
    if (!launched) return false;
  }
  return true;
}

extern "C" bool q4x_kv_put(const float* k, const float* v, uint32_t n_tok, uint32_t values, void* kc, void* vc,
                           void* stream) {
  const Q4xKvPutRun run = {k, v, kc, vc, n_tok, 0, nullptr, 0};
  return q4x_kv_put_runs(&run, 1, values, stream);
}

