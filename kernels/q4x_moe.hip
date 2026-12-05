// Qwen3.8-Flash-Next's MoE (include/osmos/gpu/q4x_ops.h): its routing, the experts' tables and inputs, their
// activation and their sum with the shared expert's, F32
#include <climits>
#include "port.h"

#include "block.h"
#include "launch.h"
#include "x16side.h"
#include "moe_tiles.h"

extern "C" {
#include "osmos/gpu/mm.h"
#include "osmos/gpu/mv.h"
#include "osmos/gpu/q4x_ops.h"
}

static_assert(Q4X_FF_TILE == mm::kTile, "the loader's expert-width rule (q4x_ops.h) is the matmul's tile");

namespace {

using launches::kThreads;
using launches::grid;
using launches::st;
using launches::ok;

using moe_tiles::kGroupThreads; /* (moe_tiles.h's: the tiles' block, the router's too) */
using moe_tiles::kMaxExperts;
using moe_tiles::kPlaceInline;
constexpr uint32_t kMaxK = 32;
constexpr float kSumFloor = 6.103515625e-5f; /* llama.cpp's clamp of the picked weights' sum: f16's least normal */



// a block a token: its softmax (ggml's: exp(x - max), times 1 / their sum, the block's trees), then the k greatest by
// its first wave alone - each lane its kRouteLane probabilities in registers (expert lane + 32 i), a pick the wave's
// argmax of those not yet taken by shuffles (the lowest id among equals), no barrier between picks: the same picks in
// the same order as a block-wide argmax a pick (8 barriers each), the same sum and weights
constexpr uint32_t kRouteLane = kMaxExperts / 32; /* a lane's experts at most (n_exp <= kMaxExperts) */
__global__ void route_kernel(const float* logits, uint32_t n_exp, uint32_t k, int32_t* ids, float* w, int32_t* rows) {
  __shared__ float p[kMaxExperts], lds[kThreads];
  const uint32_t t = blockIdx.x;
  const float* l = logits + (uint64_t) t * n_exp;
  float m = -INFINITY;
  for (uint32_t i = threadIdx.x; i < n_exp; i += kThreads) m = fmaxf(m, l[i]);
  m = block_max<kThreads>(m, lds);
  float sum = 0;
  for (uint32_t i = threadIdx.x; i < n_exp; i += kThreads) sum += (p[i] = expf(l[i] - m));
  const float inv = 1.0f / block_sum<kThreads>(sum, lds);
  for (uint32_t i = threadIdx.x; i < n_exp; i += kThreads) p[i] *= inv;
  __syncthreads();
  if (threadIdx.x >= 32) return;
  const uint32_t lane = threadIdx.x;
  float v[kRouteLane];
  for (uint32_t r = 0; r < kRouteLane; r++) v[r] = lane + 32 * r < n_exp ? pick_key(p[lane + 32 * r]) : 0.0f;
  uint32_t taken = 0; /* a lane's experts taken, bit r: expert lane + 32 r */
  float pick[kMaxK], total = 0;
  for (uint32_t j = 0; j < k; j++) {
    float bv;
    const int bi = wave_pick<kRouteLane>(v, n_exp, &taken, &bv);
    pick[j] = bv, total += bv;
    if (!lane) ids[t * k + j] = bi, rows[t * k + j] = (int32_t) t;
  }
  if (lane) return;
  const float div = fmaxf(total, kSumFloor);
  for (uint32_t j = 0; j < k; j++) w[t * k + j] = pick[j] / div;
}

__global__ __launch_bounds__(kGroupThreads) void tiles_kernel(const int32_t* ids, uint32_t n, uint32_t k,
                                                             uint32_t n_exp, uint32_t dim, uint32_t ff,
                                                             Q4xExpertTiles t, Q4xExpertBounds bd) {
  moe_tiles::tiles_block(ids, n, k, n_exp, dim, ff, t, bd);
}

// a block an expert: its picks placed in pick order (the stable sort's) - the picks a block-wide tile at a time, each
// one's place its expert's first plus the expert's picks before it (an exclusive scan of the tile's flags)
__global__ __launch_bounds__(kThreads) void place_kernel(const int32_t* ids, uint32_t n, uint32_t k, uint32_t n_exp,
                                                         Q4xExpertTiles t) {
  __shared__ uint32_t scan[kThreads];
  const uint32_t e = blockIdx.x;
  const int c = t.off[2 * n_exp + e];
  if (!c) return;
  const int p0 = t.off[e], s0 = t.off[n_exp + e];
  int done = 0;
  for (uint32_t i0 = 0; i0 < n && done < c; i0 += kThreads) {
    const uint32_t i = i0 + threadIdx.x, f = i < n && ids[i] == (int32_t) e;
    scan[threadIdx.x] = f;
    __syncthreads();
    for (uint32_t o = 1; o < kThreads; o <<= 1) {  // inclusive scan (Hillis-Steele)
      const uint32_t v = threadIdx.x >= o ? scan[threadIdx.x - o] : 0;
      __syncthreads();
      scan[threadIdx.x] += v;
      __syncthreads();
    }
    if (f) {
      const int q = p0 + done + (int) scan[threadIdx.x] - 1;
      t.where[i] = q, t.gidx[s0 + q - p0] = (int32_t) (i / k), t.hidx[s0 + q - p0] = q;
    }
    done += (int) scan[kThreads - 1];
    __syncthreads();  // the tile's scan read by every thread before the next one's
  }
}

__global__ void swiglu_kernel(const float* g, const float* u, uint64_t n, float* y, Q4xX16 side) {
  const uint64_t i = (uint64_t) blockIdx.x * kThreads + threadIdx.x;
  if (i < n) y[i] = silu(g[i]) * u[i], x16_side(side, i, y[i]);
}

__global__ void moe_sum_kernel(const float* y, const int32_t* where, const float* w, uint32_t n_tok, uint32_t k,
                               uint32_t dim, const float* shared, const float* shared_logit, float* out) {
  const uint64_t i = (uint64_t) blockIdx.x * kThreads + threadIdx.x;
  if (i >= (uint64_t) n_tok * dim) return;
  const uint64_t t = i / dim, d = i % dim;
  float sum = 0;
  for (uint32_t j = 0; j < k; j++) sum += y[(uint64_t) where[t * k + j] * dim + d] * w[t * k + j];
  out[i] = sum + shared[i] * sigmoid(shared_logit[t]);
}

// moe_sum_kernel's, 4 adjacent values a thread: each of a token's k rows one 16-byte load, not 4 - each value the
// same products and sums in the same order, so its bits
constexpr uint32_t kSumVec = 4;
__global__ void moe_sum4_kernel(const float* y, const int32_t* where, const float* w, uint32_t n_tok, uint32_t k,
                                uint32_t dim, const float* shared, const float* shared_logit, float* out) {
  const uint64_t i = ((uint64_t) blockIdx.x * kThreads + threadIdx.x) * kSumVec;
  if (i >= (uint64_t) n_tok * dim) return;
  const uint64_t t = i / dim, d = i % dim;
  float4 sum = {0, 0, 0, 0};
  for (uint32_t j = 0; j < k; j++) {
    const float4 v = *(const float4*) (y + (uint64_t) where[t * k + j] * dim + d);
    const float wj = w[t * k + j];
    sum.x += v.x * wj, sum.y += v.y * wj, sum.z += v.z * wj, sum.w += v.w * wj;
  }
  const float g = sigmoid(shared_logit[t]);
  const float4 sh = *(const float4*) (shared + i);
  *(float4*) (out + i) = float4{sum.x + sh.x * g, sum.y + sh.y * g, sum.z + sh.z * g, sum.w + sh.w * g};
}

}  // namespace

extern "C" bool q4x_route(const float* logits, uint32_t n_tok, uint32_t n_exp, uint32_t k, int32_t* ids, float* w,
                          int32_t* rows, void* stream) {
  if (!logits || !ids || !w || !rows || !n_tok || !n_exp || n_exp > kMaxExperts || !k || k > kMaxK || k > n_exp)
    return false;
  route_kernel<<<n_tok, kThreads, 0, st(stream)>>>(logits, n_exp, k, ids, w, rows);
  return ok();
}

extern "C" void q4x_expert_bounds(uint32_t n, uint32_t n_exp, Q4xExpertBounds* b) {
  const uint32_t most = n < n_exp ? n : n_exp;
  const uint32_t cap[Q4X_TILE_RUNS] = {most, n / 17 < most ? n / 17 : most, n / 33 < most ? n / 33 : most, n / 65};
  b->entries = 0;
  for (int r = 0; r < Q4X_TILE_RUNS; r++) b->first[r] = b->entries, b->count[r] = cap[r], b->entries += cap[r];
  b->slots = n + (MM_TILE - 1) * most;
}

extern "C" bool q4x_expert_tiles(const int32_t* ids, uint32_t n, uint32_t k, uint32_t n_exp, uint32_t dim, uint32_t ff,
                                 const Q4xExpertTiles* t, void* stream) {
  if (!ids || !n || !k || n % k || !n_exp || n_exp > kMaxExperts || !dim || !ff || !t || !t->cnt || !t->gidx ||
      !t->hidx || !t->xg || !t->yg || !t->xd || !t->yd || !t->where || !t->off)
    return false;
  for (int j = 0; j < Q4X_GROUP_TENSORS; j++)
    if ((!t->tab[j] && (!t->base[j] || !t->bytes[j])) || !t->ptr[j]) return false;
  Q4xExpertBounds bd;
  q4x_expert_bounds(n, n_exp, &bd);
  if ((uint64_t) bd.slots * (dim > ff ? dim : ff) > UINT32_MAX) return false;
  tiles_kernel<<<1, kGroupThreads, 0, st(stream)>>>(ids, n, k, n_exp, dim, ff, *t, bd);
  if (!ok()) return false;
  if (n > kPlaceInline) place_kernel<<<n_exp, kThreads, 0, st(stream)>>>(ids, n, k, n_exp, *t);  // an expert a block
  return ok();
}

// a thread a slot's value: swiglu_kernel's expression, then x16_rows_kernel's rounding (mm::x16_put)
__global__ void swiglu_rows_kernel(const float* g, const float* u, uint32_t ff, const int32_t* idx, uint32_t slots,
                                   _Float16* x16, int32_t* overflow) {
  const uint64_t i = (uint64_t) blockIdx.x * kThreads + threadIdx.x;
  if (i >= (uint64_t) slots * ff) return;
  const uint32_t s = (uint32_t) (i / ff), c = (uint32_t) (i % ff);
  const int32_t r = idx[s];
  const uint64_t at = (uint64_t) (r >= 0 ? r : 0) * ff + c;
  mm::x16_put(x16, s, c, ff, r >= 0 ? silu(g[at]) * u[at] : 0.0f, overflow);
}

extern "C" bool q4x_swiglu_rows(const float* g, const float* u, uint32_t ff, const int32_t* idx, uint32_t slots,
                                void* x16, int32_t* overflow, void* stream) {
  if (!g || !u || !idx || !x16 || !overflow || !slots || !ff || ff % mm::kTile) return false;
  const uint64_t work = (uint64_t) slots * ff;
  const uint64_t blocks = (work + kThreads - 1) / kThreads;
  if (blocks > UINT32_MAX) return false;
  swiglu_rows_kernel<<<(unsigned) blocks, kThreads, 0, st(stream)>>>(
      g, u, ff, idx, slots, (_Float16*) x16, overflow);
  return ok();
}

extern "C" bool q4x_swiglu(const float* g, const float* u, uint64_t n, float* y, const Q4xX16* side, void* stream) {
  if (!g || !u || !y || !n) return false;
  swiglu_kernel<<<grid(n), kThreads, 0, st(stream)>>>(g, u, n, y, side_of(side));
  return ok();
}

__global__ void spin_kernel(uint64_t ticks) {  // wall_clock64: a constant rate (clock64 is the shader clock's)
  const uint64_t t0 = osmos_wall_clock();
  while (osmos_wall_clock() - t0 < ticks) osmos_sleep(8);
}

extern "C" bool q4x_spin(uint32_t us, void* stream) {
  static int khz = 0;  // wall_clock64's rate (hipDeviceAttributeWallClockRate, kHz), not the shader clock's: a spin
                       // counted at the wrong rate falls short of `us`
  if (!khz && (hipDeviceGetAttribute(&khz, hipDeviceAttributeWallClockRate, 0) != hipSuccess || khz <= 0)) return false;
  spin_kernel<<<1, 32, 0, st(stream)>>>((uint64_t) us * (uint64_t) khz / 1000);
  return ok();
}

extern "C" bool q4x_moe_sum(const float* y, const int32_t* where, const float* w, uint32_t n_tok, uint32_t k,
                            uint32_t dim, const float* shared, const float* shared_logit, float* out, void* stream) {
  if (!y || !where || !w || !shared || !shared_logit || !out || !n_tok || !k || !dim) return false;
  const bool vec = dim % kSumVec == 0 && ((uintptr_t) y | (uintptr_t) shared | (uintptr_t) out) % 16 == 0;
  if (vec)
    moe_sum4_kernel<<<grid((uint64_t) n_tok * dim / kSumVec), kThreads, 0, st(stream)>>>(y, where, w, n_tok, k, dim,
                                                                                         shared, shared_logit, out);
  else
    moe_sum_kernel<<<grid((uint64_t) n_tok * dim), kThreads, 0, st(stream)>>>(y, where, w, n_tok, k, dim, shared,
                                                                               shared_logit, out);
  return ok();
}
