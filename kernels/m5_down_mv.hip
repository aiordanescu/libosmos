// The decode's down projection, alone or beside its wide residual (osmos/gpu/m5_down.h).
#include "launch.h"
#include "m5_down.h"
#include "m5_norms.h"
#include "q8_codes.h"

extern "C" {
#include "osmos/gpu/m5_down.h"
#include "osmos/gpu/q8.h"
}

#if !defined(__CUDACC__)
namespace {
using namespace m5down;

// Nano's latent width and routed expert width. As in down_wide_kernel, three float4's per thread of three streams.
constexpr unsigned R = 768, F = 4096, B = F / kValues, kStreams = 3, kVecs = 3;
constexpr unsigned waves = m5norm::kThreads / q8::kWave;
constexpr unsigned V = 4, tile = V * q8::kWave;  // one word of scales per lane
static_assert(waves == 8 && kValues == q8::kWave && R % tile == 0);

template <unsigned NT>
__device__ inline void chain(const uint8_t* w, const int8_t* q, const float* d, unsigned row, unsigned l, float* acc) {
  constexpr unsigned preload = NT == 1 ? B / q8::kWave : 1;
#pragma unroll 1
  for (unsigned base = l; base < B; base += preload * q8::kWave) {
    unsigned exponent[preload];
    int inputs[preload][NT];
    float xd[preload][NT];
#pragma unroll
    for (unsigned k = 0; k < preload; k++) {
      const unsigned b = base + k * q8::kWave;
      exponent[k] = *(const unsigned*) (w + scale_at(R, F, b) + row);
#pragma unroll
      for (unsigned t = 0; t < NT; t++) {
        inputs[k][t] = q[t * F + b * kValues + threadIdx.x % q8::kWave];
        xd[k][t] = d[t * B + b];
      }
    }
#pragma unroll
    for (unsigned k = 0; k < preload; k++) {
      const unsigned b = base + k * q8::kWave;
      const unsigned scales = exponent[k];
      int sum[NT][V] = {};
      const auto& input = inputs[k];
      int active = 0;
#pragma unroll
      for (unsigned t = 0; t < NT; t++) active |= input[t];
      unsigned mask = (unsigned) __ballot(active != 0);
      while (mask) {
        constexpr unsigned U = 6;  // issue the plane loads together before consuming them
        unsigned index[U], words[U];
#pragma unroll
        for (unsigned j = 0; j < U; j++) {
          index[j] = mask ? __builtin_ctz(mask) : kValues;
          mask &= mask - 1;
          if (index[j] < kValues) words[j] = *(const uint16_t*) (w + plane_at(R, b, index[j]) + row / 2);
        }
#pragma unroll
        for (unsigned j = 0; j < U; j++) {
          if (index[j] == kValues) continue;
          // four rows' codes, a byte each for a single lookup: rows 0 and 2 (the low nibbles), then 1 and 3
          const int codes = q8::table4(words[j] | words[j] << 12, 0, q8::kMxfp4Tab);
#pragma unroll
          for (unsigned t = 0; t < NT; t++) {
            const int a = __builtin_amdgcn_readlane(input[t], index[j]);
#pragma unroll
            for (unsigned r = 0; r < V; r++) sum[t][r] += (int8_t) (codes >> (r % 2 * 16 + r / 2 * 8)) * a;
          }
        }
      }
#pragma unroll
      for (unsigned r = 0; r < V; r++) {
        const float s = quant::e8m0_m128((scales >> (8 * r)) & 255);
#pragma unroll
        for (unsigned t = 0; t < NT; t++) acc[t * V + r] = fmaf(xd[k][t], s * (float) sum[t][r], acc[t * V + r]);
      }
    }
  }
}

// Each wave owns four of the old lanes. Fold xor 16 and 8 locally, then xor 4, 2 and 1 across waves.
template <unsigned NT>
__device__ inline void project(const M5Experts& e, const uint8_t* w, unsigned i, unsigned row0, float* y, unsigned ys,
                               float part[waves][tile], bool reuse) {
  const unsigned tid = threadIdx.x, wave = __builtin_amdgcn_readfirstlane(tid / q8::kWave), lane = tid % q8::kWave;
  float reduced[NT * V] = {};
#pragma unroll 1
  for (unsigned j = 0; j < 2; j++) {
    float a0[NT * V] = {}, a1[NT * V] = {};
    chain<NT>(w, e.q + i * F, e.d + i * B, row0 + lane * V, wave + j * waves, a0);
    chain<NT>(w, e.q + i * F, e.d + i * B, row0 + lane * V, wave + j * waves + 16, a1);
#pragma unroll
    for (unsigned r = 0; r < NT * V; r++) {
      const float v = a0[r] + a1[r];
      reduced[r] = j ? reduced[r] + v : v;
    }
  }
  for (unsigned z = 0; z < NT; z++) {
    if (reuse || z) __syncthreads();
#pragma unroll
    for (unsigned r = 0; r < V; r++) part[wave][lane * V + r] = reduced[z * V + r];
    __syncthreads();
    if (tid < tile) {
      float u[waves];
#pragma unroll
      for (unsigned j = 0; j < waves; j++) u[j] = part[j][tid];
#pragma unroll
      for (unsigned k = waves / 2; k; k >>= 1)
        for (unsigned j = 0; j < k; j++) u[j] += u[j + k];
      y[(uint64_t) (i + z) * ys + row0 + tid] = u[0];
    }
  }
}

__global__ __launch_bounds__(m5norm::kThreads) osmos_waves_per_eu(16)
void sparse_kernel(M5Experts e, float* y, unsigned ys, M5Wide a, unsigned n) {
  if (blockIdx.x < n) {
    __shared__ float lds[m5norm::kThreads], ws[m5norm::kMaxStreams], rhos[m5norm::kMaxStreams];
    __shared__ float a1[m5norm::kMaxStreams], a2[m5norm::kMaxStreams];
    const Q4xX16 none = {nullptr, nullptr, 1, 0};
    m5norm::wide_norm_f4<true, kVecs, kStreams, false>(a.R, a.u, a.extra_u, a.write, a.ret, a.max_forget, a.read,
                                                       a.gamma, nullptr, nullptr, a.eps, kStreams, a.dim, a.out, none,
                                                       nullptr, none, blockIdx.x, lds, ws, rhos, a1, a2);
    return;
  }
  const unsigned m = (blockIdx.x - n) / (R / tile), row0 = (blockIdx.x - n) % (R / tile) * tile;
  const int count = e.cnt[m];
  if (count <= 0 || count > (int) e.max_cnt) return;
  const auto* w = (const uint8_t*) e.w[m];
  __shared__ float part[waves][tile];
  int t = 0;
  for (; t + 1 < count; t += 2) project<2>(e, w, e.xrow[m] + t, row0, y, ys, part, t != 0);
  if (t < count) project<1>(e, w, e.xrow[m] + t, row0, y, ys, part, t != 0);
}

bool wide_ok(const M5Experts* e, const M5Wide* a, unsigned n) {
  using launches::a16;
  return !a ? n == 0 : m5_experts_down_wide_ok(e, a, n) && a->R && a->u && a->write && a->ret && a->read &&
                           a->gamma && a->out && a16(a->R) && a16(a->u) && a16(a->extra_u) && a16(a->gamma) &&
                           a16(a->out) && launches::eps_ok(a->eps);
}
}  // namespace
#endif

extern "C" bool m5_down_mv(const M5Experts* e, float* y, uint32_t ys, const M5Wide* wide, uint32_t n_tok,
                           void* stream) {
#if defined(__CUDACC__)
  return (void) e, (void) y, (void) ys, (void) wide, (void) n_tok, (void) stream, false;
#else
  if (!e || !y || e->xin || e->rows != R || e->cols != F || ys < R || e->type != QTYPE_MXFP4 || !e->n ||
      e->n > MV_MAX_GROUP || !e->w || !e->cnt || !e->xrow || !e->q || !e->d || !e->max_cnt ||
      e->max_cnt > Q8_MAX_TOKENS || !wide_ok(e, wide, n_tok))
    return false;
  const unsigned entries = e->max_entries && e->max_entries < e->n ? e->max_entries : e->n;
  const M5Wide a = wide ? *wide : M5Wide{};
  const auto grid = n_tok + entries * (R / tile);
  sparse_kernel<<<grid, m5norm::kThreads, 0, launches::st(stream)>>>(*e, y, ys, a, n_tok);
  return launches::ok();
#endif
}
