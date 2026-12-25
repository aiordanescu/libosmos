// a decode's routed experts and what runs beside them in the same grid (include/osmos/gpu/m5_fuse.h): the mixer's output
// projection under the experts' up, the wide residual under their down, their gather under the shared expert's up. each
// side is its own kernel's body (q8.h, mv.h, m5_norms.h), so its bits
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>

#include "launch.h"
#include "m5_norms.h"
#include "mv_slabs.h"
#include "q8.h"

extern "C" {
#include "osmos/gpu/calib_tap.h"
#include "osmos/gpu/m5_fuse.h"
}

#if !defined(__CUDACC__)
namespace {

using quant::kBF16;
using quant::kIQ1_M;
using quant::kIQ2_XS;
using quant::kMXFP4;
using quant::kMXFP8;

constexpr uint32_t kUpWaves = q8::kFusedWaves, kDownWaves = q8::kWavesPerBlock;
constexpr int kFew = 4;  // an entry's rows in the launch that is shared; entries of 5 to 8 have their own (q8_m5.hip's)

struct Experts {
  const uint8_t* const* w;
  const int32_t *cnt, *xrow, *xin;
  const int8_t* q;
  const float* d;
  uint32_t rows, cols;
  uint32_t a_row;  // blocks an entry
};

// where the slab's blocks go among the others: one every `every`, so its reads overlap theirs from the first
struct Mix {
  uint32_t blocks, every;
  __device__ inline bool slab(uint32_t b, uint32_t* at) const {
    const uint32_t k = b / every;
    if (k < blocks && b % every == every - 1u) return *at = k, true;
    *at = b - (k < blocks ? k : blocks);
    return false;
  }
};

// the shapes faster than their two launches in the same place (gfx1151, Nano's blocks, DESIGN.md "the decode step's
// launches"): more rows, and a lone MXFP8 one, were not
constexpr bool up_slab_wins(uint32_t type, uint32_t n_tok) {
  return type == QTYPE_BF16 ? n_tok >= 1u && n_tok <= 6u : type == QTYPE_MXFP8 && n_tok >= 2u && n_tok <= 4u;
}

template <quant::Type TE, int MAX_NT, quant::Type TS, int NT, int R, int U>
__global__ __launch_bounds__(q8::kWave* kUpWaves) osmos_waves_per_eu(16) void up_slab_kernel(
    Experts e, float clamp, float inv, const float* scale, int8_t* hq, float* hqd, slabs::Slab s, Mix mix) {
  uint32_t at;
  if (mix.slab(blockIdx.x, &at)) {
    mv::rows_of_out<TS, NT, R, U, (int) kUpWaves, mv::JointOut, slabs::RangeBlock>(s.w, s.rows, s.cols, s.x, s.xs, s.out,
                                                                                  NT, slabs::RangeBlock{at});
    return;
  }
  const uint32_t m = at / e.a_row, row0 = at % e.a_row * 32u, nblk = e.cols / LANE_Q8_VALUES;
  const int32_t cm = e.cnt[m];
  if (cm <= 0 || cm > MAX_NT) return;
  __shared__ float lds_h[MAX_NT][32];
  const uint32_t r0 = (uint32_t) e.xrow[m];
  if constexpr (MAX_NT == 1)
    q8::up_crelu2_fused_body_16<TE, 1, 0, kUpWaves>(e.w[m], row0, e.rows, e.cols, nblk, r0, cm, e.xin, e.q, e.d, clamp,
                                                    inv, scale, hq, hqd, lds_h);
  else
    q8::up_crelu2_multi_body_16<TE, MAX_NT>(e.w[m], row0, e.rows, e.cols, nblk, r0, cm, e.xin, e.q, e.d, clamp, inv,
                                            scale, hq, hqd, lds_h, nullptr);
}

struct Wide {
  float* R;
  const float *u, *extra_u, *wl, *rl, *r, *g;
  float* out;
  uint32_t D, n;
  float max_forget, eps;
};
constexpr uint32_t kStreams = 3, kWideVecs = 3;  // Nano's: a thread at most 3 float4 of a row
constexpr uint32_t kWideDim = kWideVecs * 4u * m5norm::kThreads;
static_assert(m5norm::kThreads == q8::kWave * kDownWaves, "one block size a grid");

template <quant::Type TE, int MAX_NT>
__global__ __launch_bounds__(q8::kWave* kDownWaves) osmos_waves_per_eu(16) void down_wide_kernel(Experts e, float* y,
                                                                                                uint32_t ys, Wide a) {
  uint32_t b = blockIdx.x;
  if (b < a.n) {
    __shared__ float lds[m5norm::kThreads], ws[m5norm::kMaxStreams], rhos[m5norm::kMaxStreams];
    __shared__ float a1[m5norm::kMaxStreams], a2[m5norm::kMaxStreams];
    const Q4xX16 none = {nullptr, nullptr, 1, 0};
    m5norm::wide_norm_f4<true, kWideVecs, kStreams, false>(a.R, a.u, a.extra_u, a.wl, a.rl, a.max_forget, a.r, a.g,
                                                           nullptr, nullptr, a.eps, kStreams, a.D, a.out, none, nullptr,
                                                           none, b, lds, ws, rhos, a1, a2);
    return;
  }
  b -= a.n;
  const uint32_t m = b / e.a_row, row = b % e.a_row * kDownWaves + (threadIdx.x >> 5), nblk = e.cols / LANE_Q8_VALUES;
  const int32_t cm = e.cnt[m];
  if (cm <= 0 || cm > MAX_NT) return;
  const uint32_t r0 = (uint32_t) e.xrow[m];
  const uint8_t* rb = e.w[m] + (uint64_t) (row < e.rows ? row : 0u) * q8::row_bytes<TE>(e.cols);
  if (cm == 1)
    q8::group_tok_body<TE, 1, 32>(rb, row, e.rows, e.cols, nblk, r0, cm, e.xin, e.q, e.d, y, ys);
  else if constexpr (MAX_NT > 1) {
    if (cm == 2)
      q8::group_tok_body<TE, 2, 32>(rb, row, e.rows, e.cols, nblk, r0, cm, e.xin, e.q, e.d, y, ys);
    else
      q8::group_tok_body<TE, 4, 32>(rb, row, e.rows, e.cols, nblk, r0, cm, e.xin, e.q, e.d, y, ys);
  }
}

struct Gather {
  const float *src, *gamma;
  const int32_t* sidx;
  float* out;
  uint32_t K, dim, n;
  float eps;
};

template <int NT, int U>
__global__ __launch_bounds__(mv::kWave* mv::kWavesPerBlock) void crelu2_gather_kernel(const uint8_t* w, uint32_t rows,
                                                                                     uint32_t cols, const float* x,
                                                                                     uint32_t xs, mv::Crelu2Out out,
                                                                                     Gather g) {
  if (blockIdx.x < g.n) {
    __shared__ float lds[m5norm::kThreads];
    __shared__ int32_t sh_idx[64];
    m5norm::gather_sum_rms_f4<1>(g.src, g.sidx, g.K, g.dim, g.gamma, g.eps, g.out, Q4xX16{nullptr, nullptr, 1, 0},
                                 blockIdx.x, lds, sh_idx);
    return;
  }
  mv::rows_of_out<kMXFP8, NT, 1, U, mv::kWavesPerBlock, mv::Crelu2Out, slabs::RangeBlock>(
      w, rows, cols, x, xs, out, NT, slabs::RangeBlock{blockIdx.x - g.n});
}

// calls f with n_tok (1 .. 8) as a constant
template <int NT = 1, class F>
bool with_tokens(uint32_t n_tok, F&& f) {
  if (n_tok == NT) return f(std::integral_constant<int, NT>{});
  if constexpr (NT < MV_MAX_TOKENS) return with_tokens<NT + 1>(n_tok, f);
  return false;
}

bool expert_type_ok(uint32_t t, uint32_t cols) {
  if (t == QTYPE_MXFP4) return !(cols % quant::Block<kMXFP4>::values);
  if (t == QTYPE_IQ1_M) return !(cols % quant::Block<kIQ1_M>::values);
  if (t == QTYPE_IQ2_XS) return !(cols % quant::Block<kIQ2_XS>::values);
  return false;
}
template <class F>
bool with_expert_type(uint32_t type, F&& f) {
  if (type == QTYPE_MXFP4) return f(std::integral_constant<quant::Type, kMXFP4>{});
  if (type == QTYPE_IQ1_M) return f(std::integral_constant<quant::Type, kIQ1_M>{});
  if (type == QTYPE_IQ2_XS) return f(std::integral_constant<quant::Type, kIQ2_XS>{});
  return false;
}

bool experts_ok(const M5Experts* e, uint32_t lanes) {
  return e && e->cols && expert_type_ok(e->type, e->cols) && e->w && e->cnt && e->xrow && e->q && e->d && e->n &&
         e->n <= MV_MAX_GROUP && e->max_cnt && e->max_cnt <= MV_MAX_TOKENS && e->rows && !(e->cols % LANE_Q8_VALUES) &&
         LANE_Q8_LANES(e->cols) == lanes;
}
Experts experts_of(const M5Experts* e, uint32_t a_row) {
  return {(const uint8_t* const*) e->w, e->cnt, e->xrow, e->xin, e->q, e->d, e->rows, e->cols, a_row};
}
// the entries that can hold a row, and those of 5 rows and more among them (the tables are by count, the most first)
uint32_t entries(const M5Experts* e) { return e->max_entries && e->max_entries < e->n ? e->max_entries : e->n; }
bool many(const M5Experts* e) { return e->max_cnt > kFew && e->n > kFew; }
uint32_t many_entries(const M5Experts* e) {
  const uint32_t m = e->n / (kFew + 1u), cap = entries(e);
  return m < cap ? m : cap;
}

}  // namespace
#endif

extern "C" bool m5_experts_up_slab_ok(const M5Experts* e, const MvSlab* s, uint32_t n_tok) {
#if defined(__CUDACC__)
  return (void) e, (void) s, (void) n_tok, false;
#else
  return experts_ok(e, 16) && !(e->rows % LANE_Q8_VALUES) && s && s->cols && !(s->cols % quant::kQ32) &&
         up_slab_wins(s->type, n_tok) && e->max_cnt <= n_tok && !g_osmos_calib_tap;
#endif
}

extern "C" bool m5_experts_up_slab(const M5Experts* e, float clamp_scale, const float* scale, int8_t* hq, float* hqd,
                                   const MvSlab* s, uint32_t n_tok, void* stream) {
#if defined(__CUDACC__)
  return (void) e, (void) clamp_scale, (void) scale, (void) hq, (void) hqd, (void) s, (void) n_tok, (void) stream, false;
#else
  slabs::Slab k;
  if (!m5_experts_up_slab_ok(e, s, n_tok) || !launches::pos_finite(clamp_scale) || !hq || !hqd ||
      !slabs::slab_of(*s, n_tok, &k))
    return false;
  const hipStream_t st = launches::st(stream);
  const Experts x = experts_of(e, e->rows / LANE_Q8_VALUES);
  const float inv = 1.0f / clamp_scale;
  const uint32_t blocks = entries(e) * x.a_row;
  return with_expert_type(e->type, [&](auto et) {
    constexpr quant::Type TE = decltype(et)::value;
    const auto go = [&](auto nt, auto type) {
      constexpr int NT = decltype(nt)::value;
      constexpr quant::Type T = decltype(type)::value;
      if constexpr (up_slab_wins((uint32_t) T, NT)) {
        constexpr int U = T == kMXFP8 || NT > 3 ? 1 : NT == 1 ? 4 : 2;  // no more fit the 96 VGPRs of 16 waves
        Mix mix;
        mix.blocks = (k.rows + kUpWaves - 1u) / kUpWaves;
        // spread over the blocks sure to have work: at least one token's picks (entries / n_tok)
        mix.every = blocks / n_tok / mix.blocks + 1u;
        up_slab_kernel<TE, (NT == 1 ? 1 : kFew), T, NT, 1, U><<<blocks + mix.blocks, q8::kWave * kUpWaves, 0, st>>>(
            x, clamp_scale, inv, scale, hq, hqd, k, mix);
        return launches::ok();
      }
      return false;
    };
    const bool ok = with_tokens(n_tok, [&](auto nt) {
      return s->type == QTYPE_BF16 ? go(nt, std::integral_constant<quant::Type, kBF16>{})
                                   : go(nt, std::integral_constant<quant::Type, kMXFP8>{});
    });
    if (!ok || !many(e)) return ok;
    q8::up_crelu2_multi_16_kernel<TE, 8, 12><<<dim3(x.a_row, many_entries(e)), q8::kWave * kUpWaves, 0, st>>>(
        x.w, x.cnt, x.xrow, x.xin, x.rows, x.cols, x.q, x.d, clamp_scale, inv, scale, hq, hqd, kFew, (int32_t) e->max_cnt);
    return launches::ok();
  });
#endif
}

extern "C" bool m5_experts_down_wide_ok(const M5Experts* e, const M5Wide* a, uint32_t n_tok) {
#if defined(__CUDACC__)
  return (void) e, (void) a, (void) n_tok, false;
#else
  return experts_ok(e, 32) && a && a->streams == kStreams && a->dim && !(a->dim % 4u) && a->dim <= kWideDim && n_tok &&
         n_tok <= MV_MAX_TOKENS;
#endif
}

extern "C" bool m5_experts_down_wide(const M5Experts* e, float* y, uint32_t ys, const M5Wide* a, uint32_t n_tok,
                                     void* stream) {
#if defined(__CUDACC__)
  return (void) e, (void) y, (void) ys, (void) a, (void) n_tok, (void) stream, false;
#else
  using launches::a16;
  if (!m5_experts_down_wide_ok(e, a, n_tok) || !y || ys < e->rows || !a->R || !a->u || !a->write || !a->ret || !a->read ||
      !a->gamma || !a->out || !a16(a->R) || !a16(a->u) || !a16(a->extra_u) || !a16(a->gamma) || !a16(a->out) ||
      !launches::eps_ok(a->eps))
    return false;
  const hipStream_t st = launches::st(stream);
  const Experts x = experts_of(e, (e->rows + kDownWaves - 1u) / kDownWaves);
  const Wide w = {a->R, a->u, a->extra_u, a->write, a->ret, a->read, a->gamma, a->out, a->dim, n_tok,
                  a->max_forget, a->eps};
  const uint32_t grid = n_tok + entries(e) * x.a_row;
  return with_expert_type(e->type, [&](auto et) {
    constexpr quant::Type TE = decltype(et)::value;
    if (e->max_cnt == 1)
      down_wide_kernel<TE, 1><<<grid, q8::kWave * kDownWaves, 0, st>>>(x, y, ys, w);
    else
      down_wide_kernel<TE, kFew><<<grid, q8::kWave * kDownWaves, 0, st>>>(x, y, ys, w);
    const bool ok = launches::ok();
    if (!ok || !many(e)) return ok;
    q8::group_tok_multi_32_kernel<TE, 8, 12><<<dim3(x.a_row, many_entries(e)), q8::kWave * kDownWaves, 0, st>>>(
        x.w, x.cnt, x.xrow, x.xin, x.rows, x.cols, x.q, x.d, y, ys, kFew, (int32_t) e->max_cnt);
    return launches::ok();
  });
#endif
}

extern "C" bool m5_crelu2_gather_ok(uint32_t type, uint32_t cols, const M5Gather* g, uint32_t n_tok) {
#if defined(__CUDACC__)
  return (void) type, (void) cols, (void) g, (void) n_tok, false;
#else
  return type == QTYPE_MXFP8 && cols && !(cols % LANE_Q8_VALUES) && g && g->K && g->K <= 64u && g->dim &&
         !(g->dim % 4u) && g->dim <= 4u * m5norm::kThreads && n_tok && n_tok <= MV_MAX_TOKENS && !g_osmos_calib_tap;
#endif
}

extern "C" bool m5_crelu2_gather(uint32_t type, const void* w, uint32_t rows, uint32_t cols, const float* x, uint32_t xs,
                                 uint32_t n_tok, float clamp_scale, float* y, uint32_t ys, const M5Gather* g,
                                 void* stream) {
#if defined(__CUDACC__)
  return (void) type, (void) w, (void) rows, (void) cols, (void) x, (void) xs, (void) n_tok, (void) clamp_scale,
         (void) y, (void) ys, (void) g, (void) stream, false;
#else
  using launches::a16;
  if (!m5_crelu2_gather_ok(type, cols, g, n_tok) || !w || !rows || !x || !a16(x) || xs % quant::kChunk ||
      (n_tok > 1 && (xs < cols || ys < rows)) || !y || !launches::pos_finite(clamp_scale) || !g->src || !g->sidx ||
      !g->gamma || !g->out || !a16(g->src) || !a16(g->gamma) || !a16(g->out) || !launches::eps_ok(g->eps))
    return false;
  const Gather k = {g->src, g->gamma, g->sidx, g->out, g->K, g->dim, n_tok, g->eps};
  const mv::Crelu2Out out = {y, ys, clamp_scale, 1.0f / clamp_scale};
  return with_tokens(n_tok, [&](auto nt) {
    constexpr int NT = decltype(nt)::value, U = NT == 2 ? 4 : NT == 4 ? 1 : 2;  // mv.hip's MXFP8 shapes
    const uint32_t grid = n_tok + (rows + mv::kWavesPerBlock - 1u) / mv::kWavesPerBlock;
    crelu2_gather_kernel<NT, U><<<grid, mv::kWave * mv::kWavesPerBlock, 0, launches::st(stream)>>>(
        (const uint8_t*) w, rows, cols, x, xs, out, k);
    return launches::ok();
  });
#endif
}
