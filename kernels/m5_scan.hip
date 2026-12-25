// m5_gdp_scan (include/osmos/gpu/m5_fuse.h): a decode's conv, gates, recurrence and gated norm, a head and sequence a
// block, and the block's router beside them (Crucible's ScanRoute did both first: DESIGN.md)
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>

#include "launch.h"
#include "m5_gdp.h"
#include "route_few.h"

extern "C" {
#include "osmos/gpu/m5_fuse.h"
}

#if !defined(__CUDACC__)
namespace {

constexpr uint32_t kThreads = 256, kWaves = kThreads / 32;
constexpr uint32_t K = 128, V = 64, P = 3;  // the bodies' own (m5_gdp.h)
static_assert(kThreads == route_few::kThreads, "one block size a grid");
static_assert(route_few::kFewTokens <= kWaves, "a wave a token for router");

struct Scan {
  const uint32_t *tok_off, *tok_len;
  const int32_t* pos0;
  float *const *conv_states, *const *ssm_states;
  const float *qkv_in, *conv_w, *a_log, *dt_bias, *z, *norm_w;
  float *qkv, *decay, *beta, *o, *og;
  uint32_t n_slots, d_conv, H;
  float decay_min, eps;
};

// m5_gdp_o_gate_norm's head h of token row tok by one wave: a lane its values lane and lane + 32, block_sum<64>'s tree
__device__ inline __attribute__((always_inline)) void gate_norm(const Scan& a, uint32_t h, uint32_t tok) {
  const uint32_t lane = threadIdx.x & 31u;
  const uint64_t at = (uint64_t) tok * a.H * V + (uint64_t) h * V + lane;
  const float g0 = a.o[at] * silu(a.z[at]), g1 = a.o[at + 32u] * silu(a.z[at + 32u]);
  float u = fmaf(g0, g0, 0.0f) + fmaf(g1, g1, 0.0f);
#pragma unroll
  for (int s = 16; s > 0; s >>= 1) u += __shfl_down(u, s, 32);
  const float inv = rsqrtf(__shfl(u, 0, 32) / (float) V + a.eps);
  const float* w = a.norm_w + (uint64_t) h * V + lane;
  a.og[at] = g0 * inv * w[0], a.og[at + 32u] = g1 * inv * w[32];
}

__device__ inline __attribute__((always_inline)) void head_block(const Scan& a, uint32_t h, uint32_t s,
                                                                 float4 (*sh_q)[K / 4], float4 (*sh_k)[P][K / 4]) {
  const uint32_t wave = threadIdx.x >> 5, lane = threadIdx.x & 31u;
  const uint32_t off = a.tok_off[s], len = a.tok_len[s];
  if (!len) return;
  // the head's channels: wave 0 its Q, 1 .. 3 its K, 4 and half of 5 its V, one thread of 6 its gates
  if (wave < 1u + P) {
    const uint32_t blk = wave ? a.H + h * P + (wave - 1u) : h;
    m5gdp::conv_norm_p3(a.pos0, a.n_slots, a.conv_states, a.qkv_in, a.conv_w, a.d_conv, a.qkv, s, off, len, 0u, len, 0u,
                        blk * 128u + lane * 4u, true, wave ? 1.0f : rsqrtf(128.0f));
  } else if (wave < 6u) {
    const uint32_t c = (wave - 4u) * 128u + lane * 4u;
    if (c < P * V)
      m5gdp::conv_norm_p3(a.pos0, a.n_slots, a.conv_states, a.qkv_in, a.conv_w, a.d_conv, a.qkv, s, off, len, 0u, len, 0u,
                          a.H * (1u + P) * K + h * P * V + c, false, 1.0f);
  } else if (threadIdx.x == 6u * 32u) {
    const float a_exp = -expf(a.a_log[h]), dt_b = a.dt_bias[h];
    for (uint32_t t = 0; t < len; t++) m5gdp::gate_p3(nullptr, a.decay, a.beta, a.H, h, off + t, a_exp, dt_b, a.decay_min);
  }
  __syncthreads();
  m5gdp::recur_split_p3<kWaves, true>(a.tok_off, a.tok_len, a.pos0, a.n_slots, a.ssm_states, a.qkv, a.decay, a.beta,
                                      a.a_log, a.dt_bias, a.decay_min, a.H, a.o, 0u, 0u, h, wave, s, sh_q[wave],
                                      sh_k[wave]);
  __syncthreads();
  for (uint32_t t = wave; t < len; t += kWaves) gate_norm(a, h, off + t);
}

// block 0 the router (Score < 0: none), its rounding's blocks last. router and scan blocks never coexist, so unioning
// their LDS keeps every variant at 16,384 B (4 WGs/CU instead of 3 on RDNA3).
template <int Score>
__global__ __launch_bounds__(kThreads) void scan_kernel(Scan a, uint32_t n_seqs, route_few::Job j) {
  __shared__ union {
    route_few::Lds rs;
    struct {
      float4 sh_q[kWaves][K / 4];
      float4 sh_k[kWaves][P][K / 4];
    } s;
  } lds;
  uint32_t b = blockIdx.x;
  if constexpr (Score >= 0) {
    if (!b) return route_few::block<Score>(j, lds.rs);
    b--;
    if (b >= a.H * n_seqs) return route_few::round_block(j, b - a.H * n_seqs);
  }
  head_block(a, b % a.H, b / a.H, lds.s.sh_q, lds.s.sh_k);
}

}  // namespace
#endif

extern "C" bool m5_route_few_ok(const M5RouteFew* r) {
#if defined(__CUDACC__)
  return (void) r, false;
#else
  return r && r->logits && r->bias && r->tab && r->gidx && r->sidx && r->wsel && r->cnt && r->xrow && r->wptr &&
         r->fault && r->x && r->xq && r->xqd && r->n_tok && r->n_tok <= route_few::kFewTokens && r->k &&
         r->k <= OPS_MAX_TOPK && r->k <= r->n_exp && r->n_exp <= route_few::kMaxExperts && std::isfinite(r->scale) &&
         r->x_cols && !(r->x_cols % LANE_Q8_VALUES) &&
         (r->score == OPS_SCORE_SIGMOID || r->score == OPS_SCORE_SIGMOID_LOGIT_BIAS);
#endif
}

extern "C" bool m5_gdp_scan_ok(uint32_t n_tok, uint32_t d_conv, uint32_t k_conv, uint32_t n_heads, uint32_t k_dim,
                               uint32_t v_dim, uint32_t n_hh) {
#if defined(__CUDACC__)
  return (void) n_tok, (void) d_conv, (void) k_conv, (void) n_heads, (void) k_dim, (void) v_dim, (void) n_hh, false;
#else
  return n_tok && n_tok <= M5_SCAN_MAX_TOKENS && k_conv == 4u && k_dim == K && v_dim == V && n_hh == P && n_heads &&
         d_conv == n_heads * (K + P * K + P * V) && !(d_conv & 127u);
#endif
}

extern "C" bool m5_gdp_scan(const M5GdpBatch* b, const M5GdpScan* g, uint32_t n_tok, const M5RouteFew* r, void* stream) {
#if defined(__CUDACC__)
  return (void) b, (void) g, (void) n_tok, (void) r, (void) stream, false;
#else
  if (!b || !g || !m5_gdp_scan_ok(n_tok, g->d_conv, 4u, g->n_heads, K, V, P) || !b->n_seqs || b->n_seqs > n_tok ||
      !b->tok_off || !b->tok_len || !b->pos0 || !b->n_slots || !b->conv_states || !b->ssm_states || !g->qkv_in ||
      !g->conv_w || !g->a_log || !g->dt_bias || std::isnan(g->decay_min) || !g->z || !g->norm_w ||
      !launches::eps_ok(g->eps) || !g->qkv || !g->decay || !g->beta || !g->o || !g->og || (r && !m5_route_few_ok(r)))
    return false;
  const Scan a = {b->tok_off, b->tok_len, b->pos0,  b->conv_states, b->ssm_states, g->qkv_in, g->conv_w,
                  g->a_log,   g->dt_bias, g->z,     g->norm_w,      g->qkv,        g->decay,  g->beta,
                  g->o,       g->og,      b->n_slots, g->d_conv,    g->n_heads,    g->decay_min, g->eps};
  const hipStream_t st = launches::st(stream);
  const uint32_t heads = g->n_heads * b->n_seqs;
  if (!r) {
    scan_kernel<-1><<<heads, kThreads, 0, st>>>(a, b->n_seqs, route_few::Job{});
    return launches::ok();
  }
  const route_few::Job j = {r->logits, r->bias, r->tab, r->gidx, r->sidx, r->cnt,   r->xrow, r->fault,  r->wsel, r->wptr,
                            r->picks,  r->x,    r->xq,  r->xqd,  r->n_tok, r->k,    r->n_exp, r->x_cols, r->scale};
  const uint32_t grid = 1u + heads + route_few::round_blocks(j);
  if (r->score == OPS_SCORE_SIGMOID)
    scan_kernel<OPS_SCORE_SIGMOID><<<grid, kThreads, 0, st>>>(a, b->n_seqs, j);
  else
    scan_kernel<OPS_SCORE_SIGMOID_LOGIT_BIAS><<<grid, kThreads, 0, st>>>(a, b->n_seqs, j);
  return launches::ok();
#endif
}
