// Routed MoE 0-ULP M=1..4096 grouped W4A4 GEMM over resident W4H32 expert matrices (osmos/gpu/w4a4.h).
// Bit-identical to calling w4a4_mat per expert token (shared w4a4::dot16_i4 / osmos_wmma_i4 + w4a4::sub_accum).
#pragma clang fp contract(off)
#include <hip/hip_fp16.h>

#include <climits>
#include <cmath>
#include <cstdint>

#include "launch.h"
#include "port.h"
#include "router.h"
#include "w4a4_common.h"

extern "C" {
#include "osmos/gpu/ops.h"
#include "osmos/gpu/w4a4.h"
}

namespace {

using launches::ok;
using launches::st;
using namespace w4a4;

// max_cnt == 1 (decode): 1 wave = 16 rows of expert m, skips cnt[m] == 0 immediately.
__global__ __launch_bounds__(128) void w4a4_group_decode1_kernel(
    const void* const* __restrict__ w, const int32_t* __restrict__ cnt, const int32_t* __restrict__ xrow,
    const int32_t* __restrict__ xin, uint32_t n_tiles, uint32_t ng, const uint8_t* __restrict__ aq,
    const float* __restrict__ asx, float* __restrict__ y, uint32_t ys) {
  const uint32_t m = blockIdx.y;
  if (cnt[m] <= 0) return;
  const uint32_t wave = threadIdx.x >> 5, lane = threadIdx.x & 31u;
  const uint32_t r = lane & 15u, hf = lane >> 4;
  const uint32_t tile = blockIdx.x * 4u + wave;
  if (tile >= n_tiles) return;

  const uint32_t out_row = (uint32_t) xrow[m];
  const uint32_t in_tok = xin ? (uint32_t) xin[out_row] : out_row;
  const uint32_t cols_b = ng * 16u;
  const uint8_t* wp = (const uint8_t*) w[m] + (uint64_t) tile * ng * kSubTileBytes;
  const float acc = tile_dot1(wp, ng, aq + (uint64_t) in_tok * cols_b, asx + (uint64_t) in_tok * ng, r, hf);
  if (hf == 0u) y[(uint64_t) out_row * ys + tile * kTile + r] = acc;
}

#if !defined(__CUDACC__)
// max_cnt in 2..16 (verify / small-batch MoE): CTA-uniform cm==1 dot16_i4 fast path + CH=4 burst-pipelined iu4 WMMA.
__global__ __launch_bounds__(128) void w4a4_group_small_kernel(
    const void* const* __restrict__ w, const int32_t* __restrict__ cnt, const int32_t* __restrict__ xrow,
    const int32_t* __restrict__ xin, uint32_t n_tiles, uint32_t ng, const uint8_t* __restrict__ aq,
    const float* __restrict__ asx, float* __restrict__ y, uint32_t ys, int32_t hi) {
  const uint32_t m = blockIdx.y;
  const int32_t cm = cnt[m];
  if (cm <= 0 || cm > hi) return;
  const uint32_t wave = threadIdx.x >> 5, lane = threadIdx.x & 31u;
  const uint32_t hf = lane >> 4, lr = lane & 15u;
  const uint32_t tile = blockIdx.x * 4u + wave;
  if (tile >= n_tiles) return;

  const uint32_t base_row = (uint32_t) xrow[m];
  const uint32_t cols_b = ng * 16u;
  const uint8_t* wp = (const uint8_t*) w[m] + (uint64_t) tile * ng * kSubTileBytes;
  if (cm == 1) {
    const uint32_t in_tok = xin ? (uint32_t) xin[base_row] : base_row;
    const float acc = tile_dot1(wp, ng, aq + (uint64_t) in_tok * cols_b, asx + (uint64_t) in_tok * ng, lr, hf);
    if (hf == 0u) y[(uint64_t) base_row * ys + tile * kTile + lr] = acc;
    return;
  }

  const bool tok_ok = lr < (uint32_t) cm;
  const uint32_t out_row = base_row + lr;
  const uint32_t in_tok = tok_ok ? (xin ? (uint32_t) xin[out_row] : out_row) : 0u;
  const uint8_t* aqp = tok_ok ? (aq + (uint64_t) in_tok * cols_b) : nullptr;
  const float* sxp = tok_ok ? (asx + (uint64_t) in_tok * ng) : nullptr;
  osmos_f8 acc = {};

  uint32_t g = 0u;
  for (; g + 4u <= ng; g += 4u) {
    const uint8_t* sub0 = wp + (uint64_t) g * kSubTileBytes;
    uint4 ww[4], dw[4], xv[4];
    float sx[4];
#pragma unroll
    for (uint32_t ch = 0u; ch < 4u; ch++) {
      ww[ch] = *(const uint4*) (sub0 + ch * kSubTileBytes + lr * 16u);
      dw[ch] = *(const uint4*) (sub0 + ch * kSubTileBytes + 256u + hf * 16u);
    }
    if (tok_ok) {
#pragma unroll
      for (uint32_t ch = 0u; ch < 4u; ch++) {
        xv[ch] = *(const uint4*) (aqp + (g + ch) * 16u);
        sx[ch] = sxp[g + ch];
      }
    } else {
#pragma unroll
      for (uint32_t ch = 0u; ch < 4u; ch++) {
        xv[ch] = make_uint4(0u, 0u, 0u, 0u);
        sx[ch] = 0.0f;
      }
    }
#pragma unroll
    for (uint32_t ch = 0u; ch < 4u; ch++) {
      osmos_i8 id = {};
      id = osmos_wmma_i4(osmos_i2{(int) ww[ch].x, (int) ww[ch].y}, osmos_i2{(int) xv[ch].x, (int) xv[ch].y}, id);
      id = osmos_wmma_i4(osmos_i2{(int) ww[ch].z, (int) ww[ch].w}, osmos_i2{(int) xv[ch].z, (int) xv[ch].w}, id);
      float dv[8];
      unpack_scales8(dw[ch], dv);
#pragma unroll
      for (int j = 0; j < 8; j++) acc[j] = sub_accum(acc[j], dv[j], sx[ch], id[j]);
    }
  }
  for (; g < ng; g++) {
    const uint8_t* sub = wp + (uint64_t) g * kSubTileBytes;
    const uint4 ww = *(const uint4*) (sub + lr * 16u);
    const uint4 dw = *(const uint4*) (sub + 256u + hf * 16u);
    const uint4 xv = tok_ok ? *(const uint4*) (aqp + g * 16u) : make_uint4(0u, 0u, 0u, 0u);
    const float sx = tok_ok ? sxp[g] : 0.0f;
    osmos_i8 id = {};
    id = osmos_wmma_i4(osmos_i2{(int) ww.x, (int) ww.y}, osmos_i2{(int) xv.x, (int) xv.y}, id);
    id = osmos_wmma_i4(osmos_i2{(int) ww.z, (int) ww.w}, osmos_i2{(int) xv.z, (int) xv.w}, id);
    float dv[8];
    unpack_scales8(dw, dv);
#pragma unroll
    for (int j = 0; j < 8; j++) acc[j] = sub_accum(acc[j], dv[j], sx, id[j]);
  }
  if (tok_ok) {
    float* yt = y + (uint64_t) out_row * ys + tile * kTile;
#pragma unroll
    for (int j = 0; j < 8; j++) yt[2 * j + hf] = acc[j];
  }
}

// max_cnt > 16 (prefill MoE): double-buffered B-in-LDS iu4 WMMA with sparse expert/tile early-exit + xin gather.
template <int RN, int CH>
__global__ __launch_bounds__(256) void w4a4_group_blds_kernel(
    const void* const* __restrict__ w, const int32_t* __restrict__ cnt, const int32_t* __restrict__ xrow,
    const int32_t* __restrict__ xin, uint32_t n_tiles, uint32_t ng, const uint8_t* __restrict__ aq,
    const float* __restrict__ asx, float* __restrict__ y, uint32_t ys, int32_t lo, int32_t hi) {
  static_assert(RN % 2 == 0, "RN even");
  constexpr int BN = RN * 16;
  constexpr uint32_t kNVec = (uint32_t) (BN * CH + 255u) / 256u;
  constexpr uint32_t kNSx = (uint32_t) (BN * CH + 255u) / 256u;

  const uint32_t m = blockIdx.z;
  const int32_t cm_i = cnt[m];
  const uint32_t tok_cta = blockIdx.y * (uint32_t) BN;
  if (cm_i < lo || cm_i > hi || tok_cta >= (uint32_t) cm_i) return;
  const uint32_t cm = (uint32_t) cm_i;

  __shared__ uint4 sB[2][CH][BN + 1];
  __shared__ float sSx[2][CH][BN + 1];
  __shared__ uint32_t sIn[BN];

  const uint32_t tid = threadIdx.x, wave = tid >> 5, lane = tid & 31u;
  const uint32_t hf = lane >> 4, lr = lane & 15u;
  const uint32_t tile = blockIdx.x * 8u + wave;
  const uint32_t base_row = (uint32_t) xrow[m];
  const uint32_t cols_b = ng * 16u;
  const bool full_n = tok_cta + (uint32_t) BN <= cm;
  const uint8_t* wp = (tile < n_tiles) ? ((const uint8_t*) w[m] + (uint64_t) tile * ng * kSubTileBytes) : nullptr;

  if (tid < (uint32_t) BN) {
    const uint32_t lt = tok_cta + tid;
    sIn[tid] = (lt < cm) ? (xin ? (uint32_t) xin[base_row + lt] : (base_row + lt)) : 0u;
  }
  __syncthreads();

  osmos_f8 acc[RN] = {};
  const uint32_t n_stages = ng / (uint32_t) CH;

  if (n_stages > 0u) {
#pragma unroll
    for (uint32_t k = 0u; k < kNVec; k++) {
      const uint32_t idx = tid + k * 256u;
      if (idx < (uint32_t) (BN * CH)) {
        const uint32_t t_cta = idx / (uint32_t) CH, ch = idx % (uint32_t) CH;
        const bool ok_t = full_n || (tok_cta + t_cta < cm);
        sB[0][ch][t_cta] =
            ok_t ? *(const uint4*) (aq + (uint64_t) sIn[t_cta] * cols_b + ch * 16u) : make_uint4(0u, 0u, 0u, 0u);
      }
    }
#pragma unroll
    for (uint32_t k = 0u; k < kNSx; k++) {
      const uint32_t idx = tid + k * 256u;
      if (idx < (uint32_t) (BN * CH)) {
        const uint32_t t_cta = idx / (uint32_t) CH, ch = idx % (uint32_t) CH;
        const bool ok_t = full_n || (tok_cta + t_cta < cm);
        sSx[0][ch][t_cta] = ok_t ? asx[(uint64_t) sIn[t_cta] * ng + ch] : 0.0f;
      }
    }
    __syncthreads();

    for (uint32_t st_i = 0u; st_i < n_stages; st_i++) {
      const int cur = (int) (st_i & 1u);
      const uint32_t g0 = st_i * (uint32_t) CH;

      uint4 ww_all[CH], dw_all[CH];
      if (wp) {
        const uint8_t* sub0 = wp + (uint64_t) g0 * kSubTileBytes;
#pragma unroll
        for (uint32_t ch = 0u; ch < (uint32_t) CH; ch++) {
          ww_all[ch] = *(const uint4*) (sub0 + ch * kSubTileBytes + lr * 16u);
          dw_all[ch] = *(const uint4*) (sub0 + ch * kSubTileBytes + 256u + hf * 16u);
        }
      }

      uint4 p_xv[kNVec];
      float p_sx[kNSx];
      if (st_i + 1u < n_stages) {
        const uint32_t ng0 = (st_i + 1u) * (uint32_t) CH;
#pragma unroll
        for (uint32_t k = 0u; k < kNVec; k++) {
          const uint32_t idx = tid + k * 256u;
          if (idx < (uint32_t) (BN * CH)) {
            const uint32_t t_cta = idx / (uint32_t) CH, ch = idx % (uint32_t) CH;
            const bool ok_t = full_n || (tok_cta + t_cta < cm);
            p_xv[k] = ok_t ? *(const uint4*) (aq + (uint64_t) sIn[t_cta] * cols_b + (ng0 + ch) * 16u)
                           : make_uint4(0u, 0u, 0u, 0u);
          }
        }
#pragma unroll
        for (uint32_t k = 0u; k < kNSx; k++) {
          const uint32_t idx = tid + k * 256u;
          if (idx < (uint32_t) (BN * CH)) {
            const uint32_t t_cta = idx / (uint32_t) CH, ch = idx % (uint32_t) CH;
            const bool ok_t = full_n || (tok_cta + t_cta < cm);
            p_sx[k] = ok_t ? asx[(uint64_t) sIn[t_cta] * ng + ng0 + ch] : 0.0f;
          }
        }
      }

      if (wp) {
#pragma unroll
        for (uint32_t ch = 0u; ch < (uint32_t) CH; ch++) {
          const uint4 ww = ww_all[ch];
          const osmos_i2 af0 = {(int) ww.x, (int) ww.y}, af1 = {(int) ww.z, (int) ww.w};
          float dv[8];
          unpack_scales8(dw_all[ch], dv);
#pragma unroll
          for (int rn = 0; rn < RN; rn += 2) {
            const uint32_t tc0 = (uint32_t) rn * kTile + lr, tc1 = (uint32_t) (rn + 1) * kTile + lr;
            const uint4 b0 = sB[cur][ch][tc0], b1 = sB[cur][ch][tc1];
            const float s0 = sSx[cur][ch][tc0], s1 = sSx[cur][ch][tc1];
            osmos_i8 id0 = {}, id1 = {};
            id0 = osmos_wmma_i4(af0, osmos_i2{(int) b0.x, (int) b0.y}, id0);
            id1 = osmos_wmma_i4(af0, osmos_i2{(int) b1.x, (int) b1.y}, id1);
            id0 = osmos_wmma_i4(af1, osmos_i2{(int) b0.z, (int) b0.w}, id0);
            id1 = osmos_wmma_i4(af1, osmos_i2{(int) b1.z, (int) b1.w}, id1);
            float f0[8], f1[8], p0[8], p1[8];
#pragma unroll
            for (int j = 0; j < 8; j++) f0[j] = (float) id0[j], f1[j] = (float) id1[j];
#pragma unroll
            for (int j = 0; j < 8; j++) p0[j] = __fmul_rn(f0[j], s0), p1[j] = __fmul_rn(f1[j], s1);
#pragma unroll
            for (int j = 0; j < 8; j++) {
              acc[rn][j] = fmaf(dv[j], p0[j], acc[rn][j]);
              acc[rn + 1][j] = fmaf(dv[j], p1[j], acc[rn + 1][j]);
            }
          }
        }
      }

      if (st_i + 1u < n_stages) {
        const int nxt = cur ^ 1;
#pragma unroll
        for (uint32_t k = 0u; k < kNVec; k++) {
          const uint32_t idx = tid + k * 256u;
          if (idx < (uint32_t) (BN * CH)) sB[nxt][idx % (uint32_t) CH][idx / (uint32_t) CH] = p_xv[k];
        }
#pragma unroll
        for (uint32_t k = 0u; k < kNSx; k++) {
          const uint32_t idx = tid + k * 256u;
          if (idx < (uint32_t) (BN * CH)) sSx[nxt][idx % (uint32_t) CH][idx / (uint32_t) CH] = p_sx[k];
        }
        __syncthreads();
      }
    }
  }

  // Exact tail for non-(CH*32)-aligned cols (e.g., ff_exp = 1408, 896, 352)
  if (wp) {
    for (uint32_t g = n_stages * (uint32_t) CH; g < ng; g++) {
      const uint8_t* sub = wp + (uint64_t) g * kSubTileBytes;
      const uint4 ww = *(const uint4*) (sub + lr * 16u);
      const osmos_i2 af0 = {(int) ww.x, (int) ww.y}, af1 = {(int) ww.z, (int) ww.w};
      float dv[8];
      unpack_scales8(*(const uint4*) (sub + 256u + hf * 16u), dv);
#pragma unroll
      for (int rn = 0; rn < RN; rn++) {
        const uint32_t t_cta = (uint32_t) rn * kTile + lr;
        const bool ok_t = full_n || (tok_cta + t_cta < cm);
        const uint32_t in_tok = ok_t ? sIn[t_cta] : 0u;
        const uint4 bv = ok_t ? *(const uint4*) (aq + (uint64_t) in_tok * cols_b + g * 16u) : make_uint4(0u, 0u, 0u, 0u);
        const float sx = ok_t ? asx[(uint64_t) in_tok * ng + g] : 0.0f;
        osmos_i8 id = {};
        id = osmos_wmma_i4(af0, osmos_i2{(int) bv.x, (int) bv.y}, id);
        id = osmos_wmma_i4(af1, osmos_i2{(int) bv.z, (int) bv.w}, id);
        if (ok_t) {
#pragma unroll
          for (int j = 0; j < 8; j++) acc[rn][j] = sub_accum(acc[rn][j], dv[j], sx, id[j]);
        }
      }
    }
    const uint32_t r0 = tile * kTile;
#pragma unroll
    for (int rn = 0; rn < RN; rn++) {
      const uint32_t lt = tok_cta + (uint32_t) rn * kTile + lr;
      if (!full_n && lt >= cm) continue;
      float* yt = y + (uint64_t) (base_row + lt) * ys + r0;
#pragma unroll
      for (int j = 0; j < 8; j++) yt[2 * j + hf] = acc[rn][j];
    }
  }
}
#endif  // !defined(__CUDACC__)

// Fast n_tok == 1 single-wave routing into w4a4_group tables (k <= 32, ~140 B LDS, zero prefix scan).
__global__ __launch_bounds__(32) void w4a4_route_one_kernel(
    const int32_t* __restrict__ idx, const float* __restrict__ wtok, uint32_t k, uint32_t E,
    const void* const* __restrict__ tab, const float* __restrict__ scale_tab, int32_t* __restrict__ gidx,
    int32_t* __restrict__ sidx, float* __restrict__ wsel, float* __restrict__ su, float* __restrict__ a,
    int32_t* __restrict__ cnt, int32_t* __restrict__ xrow, const void** __restrict__ wptr, int32_t* __restrict__ fault,
    uint32_t* __restrict__ picks) {
  __shared__ int32_t idx_s[32], bad_s;
  const uint32_t lane = threadIdx.x;
  if (lane == 0u) bad_s = 0;
  int32_t e = -1;
  if (lane < k) {
    e = idx[lane];
    idx_s[lane] = e;
  }
  __syncthreads();
  if (lane < k) {
    bool b = e < 0 || (uint32_t) e >= E || !tab[e] || !tab[(uint64_t) E + (uint32_t) e] ||
             !tab[(uint64_t) 2u * E + (uint32_t) e];
    for (uint32_t s = 0u; !b && s < lane; s++) b = idx_s[s] == e;
    if (b) bad_s = 1;
  }
  __syncthreads();
  if (bad_s) {
    if (lane < k) {
      cnt[lane] = 0, gidx[lane] = 0, sidx[lane] = 0, xrow[lane] = 0;
      if (scale_tab)
        wsel[lane] = 0.0f, su[lane] = 0.0f, a[lane] = 0.0f;
      else if (wsel)
        wsel[lane] = 0.0f;
    }
    if (lane == 0u) *fault = 1;
    return;
  }
  if (lane < k) {
    uint32_t r = 0u;
    for (uint32_t s = 0u; s < k; s++)
      if (idx_s[s] < e) r++;
    const uint32_t eu = (uint32_t) e;
    gidx[r] = 0, sidx[lane] = (int32_t) r, cnt[r] = 1, xrow[r] = (int32_t) r;
    for (uint32_t q = 0u; q < 3u; q++) wptr[(uint64_t) q * k + r] = tab[(uint64_t) q * E + eu];
    if (scale_tab) {
      wsel[r] = scale_tab[eu];
      su[r] = scale_tab[(uint64_t) E + eu];
      a[lane] = wtok[lane] * scale_tab[(uint64_t) 2u * E + eu];
    } else if (wsel) {
      wsel[r] = wtok[lane];
    }
    if (picks) picks[eu] += 1u;
  }
}

__device__ inline int w4a4_cnt_bucket(int32_t c) { return c > kCntMid ? 0 : (c > kCntSmall ? 1 : (c > 1 ? 2 : 3)); }

// Shared 1024-thread body building 4-bucket routing tables, largest bucket first (33..64, 17..32, 2..16, 1; expert id order within each bucket).
__device__ inline __attribute__((always_inline)) void w4a4_route_body(
    const int32_t* __restrict__ idx, const float* __restrict__ wtok, uint32_t n, uint32_t k, uint32_t E,
    uint32_t chunk, uint32_t max_ent, const void* const* __restrict__ tab, const float* __restrict__ scale_tab,
    int32_t* __restrict__ gidx, int32_t* __restrict__ sidx, float* __restrict__ wsel, float* __restrict__ su,
    float* __restrict__ a, int32_t* __restrict__ cnt, int32_t* __restrict__ xrow, const void** __restrict__ wptr,
    int32_t* __restrict__ fault, uint32_t* __restrict__ picks) {
  constexpr uint32_t kT = 1024u, kWaves = kT / 32u;
  __shared__ int32_t count[W4A4_ROUTE_MAX_EXPERTS], start[W4A4_ROUTE_MAX_EXPERTS], run[W4A4_ROUTE_MAX_EXPERTS];
  __shared__ uint32_t mask[W4A4_ROUTE_MAX_EXPERTS];
  __shared__ int32_t w_start[kWaves], w_b[4][kWaves], b_base[4], bad, total;
  const uint32_t tid = threadIdx.x, lane = tid & 31u, wave = tid >> 5, nk = n * k;
  count[tid] = 0, run[tid] = 0, mask[tid] = 0u;
  if (tid == 0u) bad = 0;
  __syncthreads();
  for (uint32_t m = tid; m < nk; m += kT) {
    const int32_t e = idx[m];
    bool b = e < 0 || (uint32_t) e >= E || !tab[e] || !tab[(uint64_t) E + (uint32_t) e] ||
             !tab[(uint64_t) 2u * E + (uint32_t) e];
    for (uint32_t s = m - m % k; !b && s < m; s++) b = idx[s] == e;
    if (b)
      bad = 1;
    else
      atomicAdd(&count[e], 1);
  }
  __syncthreads();
  if (bad) {
    for (uint32_t m = tid; m < nk; m += kT) {
      gidx[m] = 0, sidx[m] = 0;
      if (scale_tab)
        wsel[m] = 0.0f, su[m] = 0.0f, a[m] = 0.0f;
      else if (wsel)
        wsel[m] = 0.0f;
    }
    for (uint32_t i = tid; i < max_ent; i += kT) cnt[i] = 0, xrow[i] = 0;
    if (tid == 0u) *fault = 1;
    return;
  }
  const int32_t c_own = tid < E ? count[tid] : 0;
  const int32_t full = c_own / (int32_t) chunk, rest = c_own % (int32_t) chunk;
  const int bf = w4a4_cnt_bucket((int32_t) chunk), br = rest ? w4a4_cnt_bucket(rest) : 3;
  int32_t b_own[4] = {0, 0, 0, 0};
  if (full > 0) b_own[bf] += full;
  if (rest > 0) b_own[br] += 1;
  int32_t s_inc = c_own;
  int32_t b_inc[4] = {b_own[0], b_own[1], b_own[2], b_own[3]};
  for (uint32_t d = 1u; d < 32u; d <<= 1) {
    const int32_t sa = osmos_shfl_up_i32(s_inc, (int) d);
    if (lane >= d) s_inc += sa;
#pragma unroll
    for (int b = 0; b < 4; b++) {
      const int32_t ba = osmos_shfl_up_i32(b_inc[b], (int) d);
      if (lane >= d) b_inc[b] += ba;
    }
  }
  if (lane == 31u) {
    w_start[wave] = s_inc;
#pragma unroll
    for (int b = 0; b < 4; b++) w_b[b][wave] = b_inc[b];
  }
  __syncthreads();
  if (wave == 0u) {
    int32_t ws = w_start[lane];
    int32_t wb[4] = {w_b[0][lane], w_b[1][lane], w_b[2][lane], w_b[3][lane]};
    for (uint32_t d = 1u; d < 32u; d <<= 1) {
      const int32_t sa = osmos_shfl_up_i32(ws, (int) d);
      if (lane >= d) ws += sa;
#pragma unroll
      for (int b = 0; b < 4; b++) {
        const int32_t ba = osmos_shfl_up_i32(wb[b], (int) d);
        if (lane >= d) wb[b] += ba;
      }
    }
    w_start[lane] = ws;
#pragma unroll
    for (int b = 0; b < 4; b++) w_b[b][lane] = wb[b];
    if (lane == 31u) {
      b_base[0] = 0;
      b_base[1] = wb[0];
      b_base[2] = wb[0] + wb[1];
      b_base[3] = wb[0] + wb[1] + wb[2];
      total = wb[0] + wb[1] + wb[2] + wb[3];
    }
  }
  __syncthreads();
  const int32_t ws_pre = wave ? w_start[wave - 1u] : 0;
  start[tid] = s_inc + ws_pre - c_own;
  int32_t b_pre[4];
#pragma unroll
  for (int b = 0; b < 4; b++) b_pre[b] = b_inc[b] + (wave ? w_b[b][wave - 1u] : 0) - b_own[b];
  __syncthreads();
  for (uint32_t t0 = 0u; t0 < n; t0 += 32u) {
    const uint32_t t_end = t0 + 32u < n ? t0 + 32u : n;
    const uint32_t m0 = t0 * k, m_end = t_end * k;
    for (uint32_t m = m0 + tid; m < m_end; m += kT) atomicOr(&mask[idx[m]], 1u << (m / k - t0));
    __syncthreads();
    for (uint32_t m = m0 + tid; m < m_end; m += kT) {
      const int32_t e = idx[m];
      const uint32_t t = m / k, bit = t - t0;
      const int32_t rank = __popc(mask[e] & ((1u << bit) - 1u));
      const int32_t r = start[e] + run[e] + rank;
      gidx[r] = (int32_t) t, sidx[m] = r;
      if (scale_tab) {
        const uint32_t eu = (uint32_t) e;
        wsel[r] = scale_tab[eu];
        su[r] = scale_tab[(uint64_t) E + eu];
        a[m] = wtok[m] * scale_tab[(uint64_t) 2u * E + eu];
      } else if (wsel) {
        wsel[r] = wtok[m];
      }
    }
    if (t_end < n) {
      __syncthreads();
      if (tid < E) run[tid] += __popc(mask[tid]), mask[tid] = 0u;
      __syncthreads();
    }
  }
  if (tid < E && c_own) {
    if (picks) picks[tid] += (uint32_t) c_own;
    const int32_t s0 = start[tid];
    for (int32_t j = 0; j < full; j++) {
      const uint32_t i = (uint32_t) (b_base[bf] + b_pre[bf] + j);
      cnt[i] = (int32_t) chunk;
      xrow[i] = s0 + j * (int32_t) chunk;
      for (uint32_t q = 0u; q < 3u; q++) wptr[(uint64_t) q * max_ent + i] = tab[(uint64_t) q * E + tid];
    }
    if (rest > 0) {
      const uint32_t i = (uint32_t) (b_base[br] + b_pre[br] + ((full > 0 && br == bf) ? full : 0));
      cnt[i] = rest;
      xrow[i] = s0 + full * (int32_t) chunk;
      for (uint32_t q = 0u; q < 3u; q++) wptr[(uint64_t) q * max_ent + i] = tab[(uint64_t) q * E + tid];
    }
  }
  for (uint32_t i = (uint32_t) total + tid; i < max_ent; i += kT) cnt[i] = 0;
}

// General n_tok = 1..4096 routing into chunked (up to W4A4_GROUP_CHUNK=64) w4a4_group tables (~16.8 KB LDS).
__global__ __launch_bounds__(1024) void w4a4_route_kernel(
    const int32_t* __restrict__ idx, const float* __restrict__ wtok, uint32_t n, uint32_t k, uint32_t E,
    uint32_t chunk, uint32_t max_ent, const void* const* __restrict__ tab, const float* __restrict__ scale_tab,
    int32_t* __restrict__ gidx, int32_t* __restrict__ sidx, float* __restrict__ wsel, float* __restrict__ su,
    float* __restrict__ a, int32_t* __restrict__ cnt, int32_t* __restrict__ xrow, const void** __restrict__ wptr,
    int32_t* __restrict__ fault, uint32_t* __restrict__ picks) {
  w4a4_route_body(idx, wtok, n, k, E, chunk, max_ent, tab, scale_tab, gidx, sidx, wsel, su, a, cnt, xrow, wptr, fault,
                  picks);
}

// Parallel W4A4 activation quantization helper (1 wave = 1 32-col group, 0-ULP identical to w4a4_quant_x).
__device__ inline void w4a4_quant_block(const float* __restrict__ x, uint32_t n, uint32_t cols, uint8_t* __restrict__ q,
                                        float* __restrict__ sx, uint32_t blk_idx, uint32_t waves_per_blk) {
  const uint32_t ng = cols / kGroup;
  const uint64_t total_g = (uint64_t) n * ng;
  const uint32_t wave = threadIdx.x >> 5, lane = threadIdx.x & 31u;
  const uint64_t gidx = (uint64_t) blk_idx * waves_per_blk + wave;
  if (gidx >= total_g) return;
  const uint32_t t = (uint32_t) (gidx / ng), g = (uint32_t) (gidx % ng);
  const uint32_t col_base = g * kGroup;
  const float v = rht32(x[(uint64_t) t * cols + col_base + lane], lane, col_base);
  float sc = 0.0f;
  quant_pack_wave_i4(v, lane, false, (uint32_t*) (q + (uint64_t) t * (ng * 16u) + g * 16u), sc);
  if (lane == 0u) sx[(uint64_t) t * ng + g] = sc;
}

template <int Score, int R>
__global__ __launch_bounds__(32) void w4a4_route_scored_one_kernel(
    const float* __restrict__ logits, const float* __restrict__ bias, uint32_t k, uint32_t E, float scale,
    const void* const* __restrict__ tab, int32_t* __restrict__ idx_out, float* __restrict__ wtok_out,
    int32_t* __restrict__ gidx, int32_t* __restrict__ sidx, float* __restrict__ wsel, int32_t* __restrict__ cnt,
    int32_t* __restrict__ xrow, const void** __restrict__ wptr, int32_t* __restrict__ fault,
    uint32_t* __restrict__ picks, const float* __restrict__ x, uint32_t cols, uint8_t* __restrict__ xq,
    float* __restrict__ xsx) {
  if (blockIdx.x > 0u) {
    w4a4_quant_block(x, 1u, cols, xq, xsx, blockIdx.x - 1u, 1u);
    return;
  }
  __shared__ int32_t idx_s[32], bad_s;
  __shared__ float wtok_s[32];
  const uint32_t lane = threadIdx.x;
  router::token_wave<Score, R>(logits, bias, E, k, scale, 0u, idx_out, wtok_out, idx_s, wtok_s);
  if (lane == 0u) bad_s = 0;
  __syncthreads();
  int32_t e = lane < k ? idx_s[lane] : -1;
  if (lane < k) {
    bool b = e < 0 || (uint32_t) e >= E || !tab[e] || !tab[(uint64_t) E + (uint32_t) e] ||
             !tab[(uint64_t) 2u * E + (uint32_t) e];
    for (uint32_t s = 0u; !b && s < lane; s++) b = idx_s[s] == e;
    if (b) bad_s = 1;
  }
  __syncthreads();
  if (bad_s) {
    if (lane < k) {
      cnt[lane] = 0, gidx[lane] = 0, sidx[lane] = 0, xrow[lane] = 0;
      if (wsel) wsel[lane] = 0.0f;
    }
    if (lane == 0u) *fault = 1;
    return;
  }
  if (lane < k) {
    uint32_t r = 0u;
    for (uint32_t s = 0u; s < k; s++)
      if (idx_s[s] < e) r++;
    const uint32_t eu = (uint32_t) e;
    gidx[r] = 0, sidx[lane] = (int32_t) r, cnt[r] = 1, xrow[r] = (int32_t) r;
    for (uint32_t q = 0u; q < 3u; q++) wptr[(uint64_t) q * k + r] = tab[(uint64_t) q * E + eu];
    if (wsel) wsel[r] = wtok_s[lane];
    if (picks) picks[eu] += 1u;
  }
}

template <int Score, int R>
__global__ __launch_bounds__(1024) void w4a4_route_scored_kernel(
    const float* __restrict__ logits, const float* __restrict__ bias, uint32_t n, uint32_t k, uint32_t E, float scale,
    uint32_t chunk, uint32_t max_ent, const void* const* __restrict__ tab, int32_t* __restrict__ idx_out,
    float* __restrict__ wtok_out, int32_t* __restrict__ gidx, int32_t* __restrict__ sidx, float* __restrict__ wsel,
    int32_t* __restrict__ cnt, int32_t* __restrict__ xrow, const void** __restrict__ wptr, int32_t* __restrict__ fault,
    uint32_t* __restrict__ picks, const float* __restrict__ x, uint32_t cols, uint8_t* __restrict__ xq,
    float* __restrict__ xsx) {
  if (blockIdx.x > 0u) {
    w4a4_quant_block(x, n, cols, xq, xsx, blockIdx.x - 1u, 32u);
    return;
  }
  __shared__ int32_t idx_s[W4A4_ROUTE_MAX_EXPERTS];
  __shared__ float wtok_s[W4A4_ROUTE_MAX_EXPERTS];
  const uint32_t wave = threadIdx.x >> 5, nk = n * k;
  const bool use_lds = nk <= W4A4_ROUTE_MAX_EXPERTS;
#if defined(__CUDACC__)
  constexpr bool kParScore = (Score != OPS_SCORE_SIGMOID_LOGIT_BIAS && R >= 16);
  __shared__ float keys_s[kParScore ? 4096u : 1u];
  if constexpr (kParScore) {
    if (n <= 32u && (uint64_t) n * E <= 4096u) {
      router::tokens_parallel<Score, R>(logits, bias, n, E, k, scale, keys_s, idx_out, wtok_out,
                                        use_lds ? idx_s : nullptr, use_lds ? wtok_s : nullptr);
    } else {
      for (uint32_t t = wave; t < n; t += 32u)
        router::token_wave<Score, R>(logits, bias, E, k, scale, t, idx_out, wtok_out, use_lds ? idx_s : nullptr,
                                     use_lds ? wtok_s : nullptr);
    }
  } else
#endif
  {
    for (uint32_t t = wave; t < n; t += 32u)
      router::token_wave<Score, R>(logits, bias, E, k, scale, t, idx_out, wtok_out, use_lds ? idx_s : nullptr,
                                   use_lds ? wtok_s : nullptr);
  }
  __syncthreads();
  w4a4_route_body(use_lds ? idx_s : idx_out, use_lds ? wtok_s : wtok_out, n, k, E, chunk, max_ent, tab, nullptr, gidx,
                  sidx, wsel, nullptr, nullptr, cnt, xrow, wptr, fault, picks);
}

// Register-only single-wave softmax + top-K for n_exp <= 256 (0 LDS, 0 barriers, exact 0-ULP with q4x_route).
constexpr float kQ4xSumFloor = 6.103515625e-5f;

__device__ inline void w4a4_wave_softmax_256(const float* __restrict__ l, uint32_t n_exp, uint32_t k, int32_t& my_e,
                                             float& my_w) {
  const uint32_t lane = threadIdx.x & 31u;
  float xr[8];
#pragma unroll
  for (uint32_t r = 0u; r < 8u; r++) {
    const uint32_t i = lane + 32u * r;
    xr[r] = i < n_exp ? l[i] : -INFINITY;
  }
  float mv = fmaxf(fmaxf(fmaxf(fmaxf(-INFINITY, xr[0]), fmaxf(-INFINITY, xr[4])),
                         fmaxf(fmaxf(-INFINITY, xr[2]), fmaxf(-INFINITY, xr[6]))),
                   fmaxf(fmaxf(fmaxf(-INFINITY, xr[1]), fmaxf(-INFINITY, xr[5])),
                         fmaxf(fmaxf(-INFINITY, xr[3]), fmaxf(-INFINITY, xr[7]))));
  for (int s = 16; s > 0; s >>= 1) mv = fmaxf(mv, __shfl_down(mv, s, 32));
  const float m = __shfl(mv, 0, 32);
  float pr[8];
#pragma unroll
  for (uint32_t r = 0u; r < 8u; r++) {
    const uint32_t i = lane + 32u * r;
    pr[r] = i < n_exp ? (0.0f + expf(xr[r] - m)) : 0.0f;
  }
  float sv = ((pr[0] + pr[4]) + (pr[2] + pr[6])) + ((pr[1] + pr[5]) + (pr[3] + pr[7]));
  for (int s = 16; s > 0; s >>= 1) sv += __shfl_down(sv, s, 32);
  const float inv = 1.0f / __shfl(sv, 0, 32);
#pragma unroll
  for (uint32_t r = 0u; r < 8u; r++) {
    const uint32_t i = lane + 32u * r;
    pr[r] = i < n_exp ? pick_key(pr[r] * inv) : 0.0f;
  }
  uint32_t taken = 0u;
  float total = 0.0f;
  my_e = 0, my_w = 0.0f;
  for (uint32_t j = 0u; j < k; j++) {
    float bv;
    const int bi = wave_pick<8>(pr, n_exp, &taken, &bv);
    total += bv;
    if (lane == j) my_e = bi, my_w = bv;
  }
  my_w /= fmaxf(total, kQ4xSumFloor);
}

__global__ __launch_bounds__(32) void w4a4_route_softmax_one_kernel(
    const float* __restrict__ logits, uint32_t k, uint32_t E, const void* const* __restrict__ tab,
    int32_t* __restrict__ idx_out, float* __restrict__ wtok_out, int32_t* __restrict__ gidx,
    int32_t* __restrict__ sidx, int32_t* __restrict__ cnt, int32_t* __restrict__ xrow,
    const void** __restrict__ wptr, int32_t* __restrict__ fault, const float* __restrict__ x, uint32_t cols,
    uint8_t* __restrict__ xq, float* __restrict__ xsx) {
  if (blockIdx.x > 0u) {
    w4a4_quant_block(x, 1u, cols, xq, xsx, blockIdx.x - 1u, 1u);
    return;
  }
  __shared__ int32_t idx_s[32], bad_s;
  const uint32_t lane = threadIdx.x;
  int32_t my_e = -1;
  float my_w = 0.0f;
  w4a4_wave_softmax_256(logits, E, k, my_e, my_w);
  if (lane == 0u) bad_s = 0;
  if (lane < k) {
    idx_s[lane] = my_e;
    if (idx_out) idx_out[lane] = my_e;
    wtok_out[lane] = my_w;
  }
  __syncthreads();
  if (lane < k) {
    bool b = my_e < 0 || (uint32_t) my_e >= E || !tab[my_e] || !tab[(uint64_t) E + (uint32_t) my_e] ||
             !tab[(uint64_t) 2u * E + (uint32_t) my_e];
    for (uint32_t s = 0u; !b && s < lane; s++) b = idx_s[s] == my_e;
    if (b) bad_s = 1;
  }
  __syncthreads();
  if (bad_s) {
    if (lane < k) cnt[lane] = 0, gidx[lane] = 0, sidx[lane] = 0, xrow[lane] = 0;
    if (lane == 0u) *fault = 1;
    return;
  }
  if (lane < k) {
    uint32_t r = 0u;
    for (uint32_t s = 0u; s < k; s++)
      if (idx_s[s] < my_e) r++;
    const uint32_t eu = (uint32_t) my_e;
    gidx[r] = 0, sidx[lane] = (int32_t) r, cnt[r] = 1, xrow[r] = (int32_t) r;
    for (uint32_t q = 0u; q < 3u; q++) wptr[(uint64_t) q * k + r] = tab[(uint64_t) q * E + eu];
  }
}

__global__ __launch_bounds__(1024) void w4a4_route_softmax_kernel(
    const float* __restrict__ logits, uint32_t n, uint32_t k, uint32_t E, uint32_t chunk, uint32_t max_ent,
    const void* const* __restrict__ tab, int32_t* __restrict__ idx_out, float* __restrict__ wtok_out,
    int32_t* __restrict__ gidx, int32_t* __restrict__ sidx, int32_t* __restrict__ cnt, int32_t* __restrict__ xrow,
    const void** __restrict__ wptr, int32_t* __restrict__ fault, const float* __restrict__ x, uint32_t cols,
    uint8_t* __restrict__ xq, float* __restrict__ xsx) {
  if (blockIdx.x > 0u) {
    w4a4_quant_block(x, n, cols, xq, xsx, blockIdx.x - 1u, 32u);
    return;
  }
  __shared__ int32_t idx_s[W4A4_ROUTE_MAX_EXPERTS];
  const uint32_t wave = threadIdx.x >> 5, lane = threadIdx.x & 31u, nk = n * k;
  const bool use_lds = nk <= W4A4_ROUTE_MAX_EXPERTS;
  for (uint32_t t = wave; t < n; t += 32u) {
    int32_t my_e = 0;
    float my_w = 0.0f;
    w4a4_wave_softmax_256(logits + (uint64_t) t * E, E, k, my_e, my_w);
    if (lane < k) {
      const uint32_t m = t * k + lane;
      if (use_lds) idx_s[m] = my_e;
      if (idx_out) idx_out[m] = my_e;
      wtok_out[m] = my_w;
    }
  }
  __syncthreads();
  w4a4_route_body(use_lds ? idx_s : idx_out, wtok_out, n, k, E, chunk, max_ent, tab, nullptr, gidx, sidx, nullptr,
                  nullptr, nullptr, cnt, xrow, wptr, fault, nullptr);
}

#if defined(__CUDACC__)
// Multi-CTA parallel softmax+top-K (8 tokens/CTA) + activation quantization for prefill (0-ULP with single-CTA path).
__global__ __launch_bounds__(256) void w4a4_softmax_quant_cuda(const float* __restrict__ logits, uint32_t n, uint32_t k,
                                                               uint32_t E, int32_t* __restrict__ idx_out,
                                                               float* __restrict__ wtok_out,
                                                               const float* __restrict__ x, uint32_t cols,
                                                               uint8_t* __restrict__ xq, float* __restrict__ xsx,
                                                               uint32_t s_ctas) {
  if (blockIdx.x >= s_ctas) {
    w4a4_quant_block(x, n, cols, xq, xsx, blockIdx.x - s_ctas, 8u);
    return;
  }
  const uint32_t wave = threadIdx.x >> 5, lane = threadIdx.x & 31u;
  const uint32_t t = blockIdx.x * 8u + wave;
  if (t >= n) return;
  int32_t my_e = 0;
  float my_w = 0.0f;
  w4a4_wave_softmax_256(logits + (uint64_t) t * E, E, k, my_e, my_w);
  if (lane < k) {
    const uint32_t m = t * k + lane;
    idx_out[m] = my_e;
    wtok_out[m] = my_w;
  }
}

template <int Score, int R>
__global__ __launch_bounds__(256) void w4a4_scored_quant_cuda(const float* __restrict__ logits,
                                                              const float* __restrict__ bias, uint32_t n, uint32_t k,
                                                              uint32_t E, float scale, int32_t* __restrict__ idx_out,
                                                              float* __restrict__ wtok_out, const float* __restrict__ x,
                                                              uint32_t cols, uint8_t* __restrict__ xq,
                                                              float* __restrict__ xsx, uint32_t s_ctas) {
  if (blockIdx.x >= s_ctas) {
    w4a4_quant_block(x, n, cols, xq, xsx, blockIdx.x - s_ctas, 8u);
    return;
  }
  const uint32_t wave = threadIdx.x >> 5;
  const uint32_t t = blockIdx.x * 8u + wave;
  if (t >= n) return;
  router::token_wave<Score, R>(logits, bias, E, k, scale, t, idx_out, wtok_out, nullptr, nullptr);
}
#endif

/* the widest token_wave covers W4A4_ROUTE_SCORED_MAX_EXPERTS (32 lanes x kScoredR); w4a4_route_scored_quant refuses more */
constexpr int kScoredR = (int) (W4A4_ROUTE_SCORED_MAX_EXPERTS / 32u);

#if defined(__CUDACC__)
// Parallel 256-thread M=1 scored routing + quant for large E (> 128, e.g., NemoChonk E=512):
// computes all E sqrt(softplus)/sigmoid scores in parallel (2/thread instead of 16 sequentially in 1 wave), 0-ULP.
template <int Score>
__global__ __launch_bounds__(256) void w4a4_route_scored_one_cuda(
    const float* __restrict__ logits, const float* __restrict__ bias, uint32_t k, uint32_t E, float scale,
    const void* const* __restrict__ tab, int32_t* __restrict__ idx_out, float* __restrict__ wtok_out,
    int32_t* __restrict__ gidx, int32_t* __restrict__ sidx, float* __restrict__ wsel, int32_t* __restrict__ cnt,
    int32_t* __restrict__ xrow, const void** __restrict__ wptr, int32_t* __restrict__ fault,
    uint32_t* __restrict__ picks, const float* __restrict__ x, uint32_t cols, uint8_t* __restrict__ xq,
    float* __restrict__ xsx) {
  if (blockIdx.x > 0u) {
    w4a4_quant_block(x, 1u, cols, xq, xsx, blockIdx.x - 1u, 8u);
    return;
  }
  __shared__ float sc_s[W4A4_ROUTE_SCORED_MAX_EXPERTS], keys_s[W4A4_ROUTE_SCORED_MAX_EXPERTS];
  __shared__ int32_t idx_s[32], bad_s;
  __shared__ float wtok_s[32];
  const uint32_t tid = threadIdx.x;
  router::token<Score, kScoredR>(logits, bias, E, k, scale, 0u, 256u, sc_s, keys_s, idx_out, wtok_s, idx_s);
  if (tid == 0u) bad_s = 0;
  __syncthreads();
  if (tid >= 32u) return;
  const uint32_t lane = tid;
  int32_t e = lane < k ? idx_s[lane] : -1;
  if (lane < k) {
    if (wtok_out) wtok_out[lane] = wtok_s[lane];
    bool b = e < 0 || (uint32_t) e >= E || !tab[e] || !tab[(uint64_t) E + (uint32_t) e] ||
             !tab[(uint64_t) 2u * E + (uint32_t) e];
    for (uint32_t s = 0u; !b && s < lane; s++) b = idx_s[s] == e;
    if (b) bad_s = 1;
  }
  __syncwarp();
  if (bad_s) {
    if (lane < k) {
      cnt[lane] = 0, gidx[lane] = 0, sidx[lane] = 0, xrow[lane] = 0;
      if (wsel) wsel[lane] = 0.0f;
    }
    if (lane == 0u) *fault = 1;
    return;
  }
  if (lane < k) {
    uint32_t r = 0u;
    for (uint32_t s = 0u; s < k; s++)
      if (idx_s[s] < e) r++;
    const uint32_t eu = (uint32_t) e;
    gidx[r] = 0, sidx[lane] = (int32_t) r, cnt[r] = 1, xrow[r] = (int32_t) r;
    for (uint32_t q = 0u; q < 3u; q++) wptr[(uint64_t) q * k + r] = tab[(uint64_t) q * E + eu];
    if (wsel) wsel[r] = wtok_s[lane];
    if (picks) picks[eu] += 1u;
  }
}
#endif

template <int Score>
bool launch_w4a4_route_scored(const float* logits, const float* bias, uint32_t n_tok, uint32_t k, uint32_t n_exp,
                              float scale, uint32_t chunk, uint32_t max_ent, const void* const* tab, int32_t* idx_out,
                              float* wtok_out, int32_t* gidx, int32_t* sidx, float* wsel, int32_t* cnt, int32_t* xrow,
                              const void** wptr, int32_t* fault, uint32_t* picks, const float* x, uint32_t cols,
                              uint8_t* xq, float* xsx, uint32_t gx, hipStream_t s) {
  if (n_tok == 1u && k <= 32u) {
#if defined(__CUDACC__)
    // For OPS_SCORE_SIGMOID_LOGIT_BIAS, keys depend only on logit + bias (no expf/softplus over E), so 1-wave
    // w4a4_route_scored_one_kernel computes only k sigmoids with 0 stack; parallel 256-thread scoring helps only
    // when all E scores must be evaluated upfront (sigmoid / sqrt(softplus) on E > 128).
    if constexpr (Score != OPS_SCORE_SIGMOID_LOGIT_BIAS) {
      if (n_exp > 128u) {
        const uint32_t gx1 = 1u + (x ? (cols / kGroup + 7u) / 8u : 0u);
        w4a4_route_scored_one_cuda<Score><<<gx1, 256, 0, s>>>(
            logits, bias, k, n_exp, scale, tab, idx_out, wtok_out, gidx, sidx, wsel, cnt, xrow, wptr, fault, picks, x,
            cols, xq, xsx);
        return ok();
      }
    }
#endif
    const uint32_t gx1 = 1u + (x ? cols / kGroup : 0u);
    if (n_exp <= 128u)
      w4a4_route_scored_one_kernel<Score, 4><<<gx1, 32, 0, s>>>(
          logits, bias, k, n_exp, scale, tab, idx_out, wtok_out, gidx, sidx, wsel, cnt, xrow, wptr, fault, picks, x,
          cols, xq, xsx);
    else if (n_exp <= 256u)
      w4a4_route_scored_one_kernel<Score, 8><<<gx1, 32, 0, s>>>(
          logits, bias, k, n_exp, scale, tab, idx_out, wtok_out, gidx, sidx, wsel, cnt, xrow, wptr, fault, picks, x,
          cols, xq, xsx);
    else
      w4a4_route_scored_one_kernel<Score, kScoredR><<<gx1, 32, 0, s>>>(
          logits, bias, k, n_exp, scale, tab, idx_out, wtok_out, gidx, sidx, wsel, cnt, xrow, wptr, fault, picks, x,
          cols, xq, xsx);
    return ok();
  }
#if defined(__CUDACC__)
  if (idx_out && wtok_out && n_tok >= 64u) {
    const uint32_t s_ctas = (n_tok + 7u) / 8u;
    const uint64_t total_g = x ? (uint64_t) n_tok * (cols / kGroup) : 0ull;
    const uint64_t q_ctas = (total_g + 7ull) / 8ull;
    if ((uint64_t) s_ctas + q_ctas <= 0xffffffffull) {
      const uint32_t gx_p = (uint32_t) ((uint64_t) s_ctas + q_ctas);
      if (n_exp <= 128u)
        w4a4_scored_quant_cuda<Score, 4><<<gx_p, 256, 0, s>>>(logits, bias, n_tok, k, n_exp, scale, idx_out, wtok_out,
                                                              x, cols, xq, xsx, s_ctas);
      else if (n_exp <= 256u)
        w4a4_scored_quant_cuda<Score, 8><<<gx_p, 256, 0, s>>>(logits, bias, n_tok, k, n_exp, scale, idx_out, wtok_out,
                                                              x, cols, xq, xsx, s_ctas);
      else
        w4a4_scored_quant_cuda<Score, kScoredR><<<gx_p, 256, 0, s>>>(logits, bias, n_tok, k, n_exp, scale, idx_out,
                                                                     wtok_out, x, cols, xq, xsx, s_ctas);
      if (!ok()) return false;
      w4a4_route_kernel<<<1, 1024, 0, s>>>(idx_out, wtok_out, n_tok, k, n_exp, chunk, max_ent, tab, nullptr, gidx, sidx,
                                           wsel, nullptr, nullptr, cnt, xrow, wptr, fault, picks);
      return ok();
    }
  }
#endif
  if (n_exp <= 128u)
    w4a4_route_scored_kernel<Score, 4><<<gx, 1024, 0, s>>>(
        logits, bias, n_tok, k, n_exp, scale, chunk, max_ent, tab, idx_out, wtok_out, gidx, sidx, wsel, cnt, xrow, wptr,
        fault, picks, x, cols, xq, xsx);
  else if (n_exp <= 256u)
    w4a4_route_scored_kernel<Score, 8><<<gx, 1024, 0, s>>>(
        logits, bias, n_tok, k, n_exp, scale, chunk, max_ent, tab, idx_out, wtok_out, gidx, sidx, wsel, cnt, xrow, wptr,
        fault, picks, x, cols, xq, xsx);
  else
    w4a4_route_scored_kernel<Score, kScoredR><<<gx, 1024, 0, s>>>(
        logits, bias, n_tok, k, n_exp, scale, chunk, max_ent, tab, idx_out, wtok_out, gidx, sidx, wsel, cnt, xrow, wptr,
        fault, picks, x, cols, xq, xsx);
  return ok();
}

// --- Fused routed-MoE gate + up + clamped/scaled SwiGLU directly into W4a4Act (zero F32 ga/up/h DRAM traffic) ---
// 1 CTA = 128 output rows = 4 complete 32-element RHT32 output groups; 0-ULP identical to unfused path.

// Shared 1-token burst-pipelined (8 groups in flight) fused gate+up dot16_i4 helper (0-ULP ascending g).
__device__ inline void w4a4_tile_gus1(const uint8_t* wgp, const uint8_t* wup, uint32_t in_ng, const uint8_t* aqp,
                                      const float* sxp, uint32_t r, uint32_t hf, float& ag_out, float& au_out) {
  const uint32_t sc_off = 256u + ((r & 1u) * 8u + (r >> 1)) * 2u;
  float ag = 0.0f, au = 0.0f;
  uint32_t g0 = 0u;
  for (; g0 + 8u <= in_ng; g0 += 8u) {
    uint4 wgv[4], wuv[4], xx[4];
    float dg[4], du[4], sx[4];
#pragma unroll
    for (uint32_t p = 0u; p < 4u; p++) {
      const uint32_t g = g0 + p * 2u + hf;
      const uint8_t* sg = wgp + (uint64_t) g * kSubTileBytes;
      const uint8_t* su = wup + (uint64_t) g * kSubTileBytes;
      wgv[p] = *(const uint4*) (sg + r * 16u);
      wuv[p] = *(const uint4*) (su + r * 16u);
      dg[p] = (float) (*(const _Float16*) (sg + sc_off));
      du[p] = (float) (*(const _Float16*) (su + sc_off));
      xx[p] = *(const uint4*) (aqp + g * 16u);
      sx[p] = sxp[g];
    }
#pragma unroll
    for (uint32_t p = 0u; p < 4u; p++) {
      const int32_t tg = dot16_i4(make_uint2(wgv[p].x, wgv[p].y), make_uint2(xx[p].x, xx[p].y)) +
                         dot16_i4(make_uint2(wgv[p].z, wgv[p].w), make_uint2(xx[p].z, xx[p].w));
      const int32_t tu = dot16_i4(make_uint2(wuv[p].x, wuv[p].y), make_uint2(xx[p].x, xx[p].y)) +
                         dot16_i4(make_uint2(wuv[p].z, wuv[p].w), make_uint2(xx[p].z, xx[p].w));
      const float pg = __fmul_rn((float) tg, sx[p]);
      const float pu = __fmul_rn((float) tu, sx[p]);
      const float dg1 = osmos_shfl_xor_f(dg[p], 16), du1 = osmos_shfl_xor_f(du[p], 16);
      const float pg1 = osmos_shfl_xor_f(pg, 16), pu1 = osmos_shfl_xor_f(pu, 16);
      if (hf == 0u) {
        ag = fmaf(dg[p], pg, ag);
        au = fmaf(du[p], pu, au);
        ag = fmaf(dg1, pg1, ag);
        au = fmaf(du1, pu1, au);
      }
    }
  }
  for (; g0 < in_ng; g0 += 2u) {
    const uint32_t g = g0 + hf;
    float dg = 0.0f, du = 0.0f, pg = 0.0f, pu = 0.0f;
    if (g < in_ng) {
      const uint8_t* sg = wgp + (uint64_t) g * kSubTileBytes;
      const uint8_t* su = wup + (uint64_t) g * kSubTileBytes;
      const uint4 wgv = *(const uint4*) (sg + r * 16u);
      const uint4 wuv = *(const uint4*) (su + r * 16u);
      const uint4 xx = *(const uint4*) (aqp + g * 16u);
      const int32_t tg = dot16_i4(make_uint2(wgv.x, wgv.y), make_uint2(xx.x, xx.y)) +
                         dot16_i4(make_uint2(wgv.z, wgv.w), make_uint2(xx.z, xx.w));
      const int32_t tu = dot16_i4(make_uint2(wuv.x, wuv.y), make_uint2(xx.x, xx.y)) +
                         dot16_i4(make_uint2(wuv.z, wuv.w), make_uint2(xx.z, xx.w));
      const float sx = sxp[g];
      dg = (float) (*(const _Float16*) (sg + sc_off));
      du = (float) (*(const _Float16*) (su + sc_off));
      pg = __fmul_rn((float) tg, sx);
      pu = __fmul_rn((float) tu, sx);
    }
    const float dg1 = osmos_shfl_xor_f(dg, 16), du1 = osmos_shfl_xor_f(du, 16);
    const float pg1 = osmos_shfl_xor_f(pg, 16), pu1 = osmos_shfl_xor_f(pu, 16);
    if (hf == 0u) {
      ag = fmaf(dg, pg, ag);
      au = fmaf(du, pu, au);
      if (g0 + 1u < in_ng) {
        ag = fmaf(dg1, pg1, ag);
        au = fmaf(du1, pu1, au);
      }
    }
  }
  ag_out = ag;
  au_out = au;
}

__global__ __launch_bounds__(256) void w4a4_group_gus_decode1_kernel(
    const void* const* __restrict__ wg, const void* const* __restrict__ wu, const int32_t* __restrict__ cnt,
    const int32_t* __restrict__ xrow, const int32_t* __restrict__ xin, uint32_t in_ng, uint32_t out_ng,
    const uint8_t* __restrict__ iaq, const float* __restrict__ iasx, float lim, const float* __restrict__ scale,
    uint8_t* __restrict__ oaq, float* __restrict__ oasx) {
  const uint32_t m = blockIdx.y;
  if (cnt[m] <= 0) return;
  __shared__ float sw_lds[128];
  const uint32_t tid = threadIdx.x, wave = tid >> 5, lane = tid & 31u;
  const uint32_t r = lane & 15u, hf = lane >> 4;
  const uint32_t gtile = blockIdx.x * 8u + wave;
  const uint32_t n_tiles = out_ng * 2u;
  const uint32_t out_row = (uint32_t) xrow[m];
  const uint32_t in_tok = xin ? (uint32_t) xin[out_row] : out_row;
  const uint32_t in_cols_b = in_ng * 16u, out_cols_b = out_ng * 16u;

  if (gtile < n_tiles) {
    const uint8_t* wgp = (const uint8_t*) wg[m] + (uint64_t) gtile * in_ng * kSubTileBytes;
    const uint8_t* wup = (const uint8_t*) wu[m] + (uint64_t) gtile * in_ng * kSubTileBytes;
    float ag = 0.0f, au = 0.0f;
    w4a4_tile_gus1(wgp, wup, in_ng, iaq + (uint64_t) in_tok * in_cols_b, iasx + (uint64_t) in_tok * in_ng, r, hf, ag,
                   au);
    if (hf == 0u) {
      const float sc = scale ? scale[out_row] : 1.0f;
      sw_lds[wave * 16u + r] = swiglu_act(ag, au, lim, scale != nullptr, sc);
    }
  }
  __syncthreads();

  if (wave < 4u) {
    const uint32_t og = blockIdx.x * 4u + wave;
    if (og < out_ng) {
      const float v = rht32(sw_lds[wave * 32u + lane], lane, og * kGroup);
      float sx = 0.0f;
      quant_pack_wave_i4(v, lane, false, (uint32_t*) (oaq + (uint64_t) out_row * out_cols_b + og * 16u), sx);
      if (lane == 0u) oasx[(uint64_t) out_row * out_ng + og] = sx;
    }
  }
}

#if !defined(__CUDACC__)
__global__ __launch_bounds__(256) void w4a4_group_gus_small_kernel(
    const void* const* __restrict__ wg, const void* const* __restrict__ wu, const int32_t* __restrict__ cnt,
    const int32_t* __restrict__ xrow, const int32_t* __restrict__ xin, uint32_t in_ng, uint32_t out_ng,
    const uint8_t* __restrict__ iaq, const float* __restrict__ iasx, float lim, const float* __restrict__ scale,
    uint8_t* __restrict__ oaq, float* __restrict__ oasx, int32_t hi) {
  const uint32_t m = blockIdx.y;
  const int32_t cm_i = cnt[m];
  if (cm_i <= 0 || cm_i > hi) return;
  const uint32_t cm = (uint32_t) cm_i;
  __shared__ float sw_lds[16][128];

  const uint32_t tid = threadIdx.x, wave = tid >> 5, lane = tid & 31u;
  const uint32_t hf = lane >> 4, lr = lane & 15u;
  const uint32_t gtile = blockIdx.x * 8u + wave;
  const uint32_t n_tiles = out_ng * 2u;
  const uint32_t base_row = (uint32_t) xrow[m];
  const uint32_t in_cols_b = in_ng * 16u, out_cols_b = out_ng * 16u;

  if (cm == 1u) {
    const uint32_t in_tok = xin ? (uint32_t) xin[base_row] : base_row;
    if (gtile < n_tiles) {
      const uint8_t* wgp = (const uint8_t*) wg[m] + (uint64_t) gtile * in_ng * kSubTileBytes;
      const uint8_t* wup = (const uint8_t*) wu[m] + (uint64_t) gtile * in_ng * kSubTileBytes;
      float ag = 0.0f, au = 0.0f;
      w4a4_tile_gus1(wgp, wup, in_ng, iaq + (uint64_t) in_tok * in_cols_b, iasx + (uint64_t) in_tok * in_ng, lr, hf, ag,
                     au);
      if (hf == 0u) {
        const float sc = scale ? scale[base_row] : 1.0f;
        sw_lds[0][wave * 16u + lr] = swiglu_act(ag, au, lim, scale != nullptr, sc);
      }
    }
    __syncthreads();
    if (wave < 4u) {
      const uint32_t og = blockIdx.x * 4u + wave;
      if (og < out_ng) {
        const float v = rht32(sw_lds[0][wave * 32u + lane], lane, og * kGroup);
        float sx = 0.0f;
        quant_pack_wave_i4(v, lane, false, (uint32_t*) (oaq + (uint64_t) base_row * out_cols_b + og * 16u), sx);
        if (lane == 0u) oasx[(uint64_t) base_row * out_ng + og] = sx;
      }
    }
    return;
  }

  const bool tok_ok = lr < cm;
  const uint32_t out_row = base_row + lr;
  const uint32_t in_tok = tok_ok ? (xin ? (uint32_t) xin[out_row] : out_row) : 0u;
  const uint8_t* aqp = tok_ok ? (iaq + (uint64_t) in_tok * in_cols_b) : nullptr;
  const float* sxp = tok_ok ? (iasx + (uint64_t) in_tok * in_ng) : nullptr;

  if (gtile < n_tiles) {
    const uint8_t* wgp = (const uint8_t*) wg[m] + (uint64_t) gtile * in_ng * kSubTileBytes;
    const uint8_t* wup = (const uint8_t*) wu[m] + (uint64_t) gtile * in_ng * kSubTileBytes;
    osmos_f8 ag = {}, au = {};
    uint32_t g = 0u;
    for (; g + 2u <= in_ng; g += 2u) {
      const uint8_t* sg0 = wgp + (uint64_t) g * kSubTileBytes;
      const uint8_t* su0 = wup + (uint64_t) g * kSubTileBytes;
      uint4 wgv[2], wuv[2], dwg[2], dwu[2], xv[2];
      float sx[2];
#pragma unroll
      for (uint32_t ch = 0u; ch < 2u; ch++) {
        wgv[ch] = *(const uint4*) (sg0 + ch * kSubTileBytes + lr * 16u);
        dwg[ch] = *(const uint4*) (sg0 + ch * kSubTileBytes + 256u + hf * 16u);
        wuv[ch] = *(const uint4*) (su0 + ch * kSubTileBytes + lr * 16u);
        dwu[ch] = *(const uint4*) (su0 + ch * kSubTileBytes + 256u + hf * 16u);
      }
      if (tok_ok) {
#pragma unroll
        for (uint32_t ch = 0u; ch < 2u; ch++) {
          xv[ch] = *(const uint4*) (aqp + (g + ch) * 16u);
          sx[ch] = sxp[g + ch];
        }
      } else {
#pragma unroll
        for (uint32_t ch = 0u; ch < 2u; ch++) {
          xv[ch] = make_uint4(0u, 0u, 0u, 0u);
          sx[ch] = 0.0f;
        }
      }
#pragma unroll
      for (uint32_t ch = 0u; ch < 2u; ch++) {
        const osmos_i2 bf0 = {(int) xv[ch].x, (int) xv[ch].y}, bf1 = {(int) xv[ch].z, (int) xv[ch].w};
        osmos_i8 ig = {}, iu = {};
        ig = osmos_wmma_i4(osmos_i2{(int) wgv[ch].x, (int) wgv[ch].y}, bf0, ig);
        iu = osmos_wmma_i4(osmos_i2{(int) wuv[ch].x, (int) wuv[ch].y}, bf0, iu);
        ig = osmos_wmma_i4(osmos_i2{(int) wgv[ch].z, (int) wgv[ch].w}, bf1, ig);
        iu = osmos_wmma_i4(osmos_i2{(int) wuv[ch].z, (int) wuv[ch].w}, bf1, iu);
        float dg[8], du[8];
        unpack_scales8(dwg[ch], dg);
        unpack_scales8(dwu[ch], du);
#pragma unroll
        for (int j = 0; j < 8; j++) {
          ag[j] = sub_accum(ag[j], dg[j], sx[ch], ig[j]);
          au[j] = sub_accum(au[j], du[j], sx[ch], iu[j]);
        }
      }
    }
    for (; g < in_ng; g++) {
      const uint8_t* sg = wgp + (uint64_t) g * kSubTileBytes;
      const uint8_t* su = wup + (uint64_t) g * kSubTileBytes;
      const uint4 wgv = *(const uint4*) (sg + lr * 16u);
      const uint4 dwg = *(const uint4*) (sg + 256u + hf * 16u);
      const uint4 wuv = *(const uint4*) (su + lr * 16u);
      const uint4 dwu = *(const uint4*) (su + 256u + hf * 16u);
      const uint4 xv = tok_ok ? *(const uint4*) (aqp + g * 16u) : make_uint4(0u, 0u, 0u, 0u);
      const float sx = tok_ok ? sxp[g] : 0.0f;
      const osmos_i2 bf0 = {(int) xv.x, (int) xv.y}, bf1 = {(int) xv.z, (int) xv.w};
      osmos_i8 ig = {}, iu = {};
      ig = osmos_wmma_i4(osmos_i2{(int) wgv.x, (int) wgv.y}, bf0, ig);
      iu = osmos_wmma_i4(osmos_i2{(int) wuv.x, (int) wuv.y}, bf0, iu);
      ig = osmos_wmma_i4(osmos_i2{(int) wgv.z, (int) wgv.w}, bf1, ig);
      iu = osmos_wmma_i4(osmos_i2{(int) wuv.z, (int) wuv.w}, bf1, iu);
      float dg[8], du[8];
      unpack_scales8(dwg, dg);
      unpack_scales8(dwu, du);
#pragma unroll
      for (int j = 0; j < 8; j++) {
        ag[j] = sub_accum(ag[j], dg[j], sx, ig[j]);
        au[j] = sub_accum(au[j], du[j], sx, iu[j]);
      }
    }
    if (tok_ok) {
      const float sc = scale ? scale[out_row] : 1.0f;
#pragma unroll
      for (int j = 0; j < 8; j++)
        sw_lds[lr][wave * 16u + (uint32_t) (2 * j) + hf] = swiglu_act(ag[j], au[j], lim, scale != nullptr, sc);
    }
  }
  __syncthreads();

  const uint32_t og_loc = wave & 3u, t_half = wave >> 2;
  const uint32_t og = blockIdx.x * 4u + og_loc;
  if (og < out_ng) {
    const uint32_t col_base = og * kGroup;
    for (uint32_t lt = t_half * 8u; lt < (t_half + 1u) * 8u && lt < cm; lt++) {
      const uint32_t gt = base_row + lt;
      const float v = rht32(sw_lds[lt][og_loc * 32u + lane], lane, col_base);
      float sx = 0.0f;
      quant_pack_wave_i4(v, lane, false, (uint32_t*) (oaq + (uint64_t) gt * out_cols_b + og * 16u), sx);
      if (lane == 0u) oasx[(uint64_t) gt * out_ng + og] = sx;
    }
  }
}

template <int RN, int CH>
__global__ __launch_bounds__(256) void w4a4_group_gus_blds_kernel(
    const void* const* __restrict__ wg, const void* const* __restrict__ wu, const int32_t* __restrict__ cnt,
    const int32_t* __restrict__ xrow, const int32_t* __restrict__ xin, uint32_t in_ng, uint32_t out_ng,
    const uint8_t* __restrict__ iaq, const float* __restrict__ iasx, float lim, const float* __restrict__ scale,
    uint8_t* __restrict__ oaq, float* __restrict__ oasx, int32_t lo, int32_t hi) {
  static_assert(RN % 2 == 0, "RN even");
  constexpr int BN = RN * 16;
  constexpr uint32_t kNVec = (uint32_t) (BN * CH + 255u) / 256u;
  constexpr uint32_t kNSx = (uint32_t) (BN * CH + 255u) / 256u;

  const uint32_t m = blockIdx.z;
  const int32_t cm_i = cnt[m];
  const uint32_t tok_cta = blockIdx.y * (uint32_t) BN;
  if (cm_i < lo || cm_i > hi || tok_cta >= (uint32_t) cm_i) return;
  const uint32_t cm = (uint32_t) cm_i;

  __shared__ union {
    struct {
      uint4 sB[2][CH][BN + 1];
      float sSx[2][CH][BN + 1];
    } k;
    float out[16][128];
  } sh;
  __shared__ uint32_t sIn[BN];

  const uint32_t tid = threadIdx.x, wave = tid >> 5, lane = tid & 31u;
  const uint32_t hf = lane >> 4, lr = lane & 15u;
  const uint32_t gtile = blockIdx.x * 8u + wave;
  const uint32_t n_tiles = out_ng * 2u;
  const uint32_t base_row = (uint32_t) xrow[m];
  const uint32_t in_cols_b = in_ng * 16u, out_cols_b = out_ng * 16u;
  const bool full_n = tok_cta + (uint32_t) BN <= cm;
  const uint8_t* wgp = (gtile < n_tiles) ? ((const uint8_t*) wg[m] + (uint64_t) gtile * in_ng * kSubTileBytes) : nullptr;
  const uint8_t* wup = (gtile < n_tiles) ? ((const uint8_t*) wu[m] + (uint64_t) gtile * in_ng * kSubTileBytes) : nullptr;

  if (tid < (uint32_t) BN) {
    const uint32_t lt = tok_cta + tid;
    sIn[tid] = (lt < cm) ? (xin ? (uint32_t) xin[base_row + lt] : (base_row + lt)) : 0u;
  }
  __syncthreads();

  osmos_f8 ag[RN] = {}, au[RN] = {};
  const uint32_t n_stages = in_ng / (uint32_t) CH;

  if (n_stages > 0u) {
#pragma unroll
    for (uint32_t k = 0u; k < kNVec; k++) {
      const uint32_t idx = tid + k * 256u;
      if (idx < (uint32_t) (BN * CH)) {
        const uint32_t t_cta = idx / (uint32_t) CH, ch = idx % (uint32_t) CH;
        const bool ok_t = full_n || (tok_cta + t_cta < cm);
        sh.k.sB[0][ch][t_cta] =
            ok_t ? *(const uint4*) (iaq + (uint64_t) sIn[t_cta] * in_cols_b + ch * 16u) : make_uint4(0u, 0u, 0u, 0u);
      }
    }
#pragma unroll
    for (uint32_t k = 0u; k < kNSx; k++) {
      const uint32_t idx = tid + k * 256u;
      if (idx < (uint32_t) (BN * CH)) {
        const uint32_t t_cta = idx / (uint32_t) CH, ch = idx % (uint32_t) CH;
        const bool ok_t = full_n || (tok_cta + t_cta < cm);
        sh.k.sSx[0][ch][t_cta] = ok_t ? iasx[(uint64_t) sIn[t_cta] * in_ng + ch] : 0.0f;
      }
    }
    __syncthreads();

    for (uint32_t st_i = 0u; st_i < n_stages; st_i++) {
      const int cur = (int) (st_i & 1u);
      const uint32_t g0 = st_i * (uint32_t) CH;

      // Load ch=0 weights during p_xv/p_sx staging; share each LDS activation load across BOTH gate and up!
      uint4 wg4 = make_uint4(0u, 0u, 0u, 0u), dwg4 = make_uint4(0u, 0u, 0u, 0u);
      uint4 wu4 = make_uint4(0u, 0u, 0u, 0u), dwu4 = make_uint4(0u, 0u, 0u, 0u);
      const uint8_t* sg0 = wgp ? (wgp + (uint64_t) g0 * kSubTileBytes) : nullptr;
      const uint8_t* su0 = wup ? (wup + (uint64_t) g0 * kSubTileBytes) : nullptr;
      if (sg0) {
        wg4 = *(const uint4*) (sg0 + lr * 16u);
        dwg4 = *(const uint4*) (sg0 + 256u + hf * 16u);
        wu4 = *(const uint4*) (su0 + lr * 16u);
        dwu4 = *(const uint4*) (su0 + 256u + hf * 16u);
      }

      uint4 p_xv[kNVec];
      float p_sx[kNSx];
      if (st_i + 1u < n_stages) {
        const uint32_t ng0 = (st_i + 1u) * (uint32_t) CH;
#pragma unroll
        for (uint32_t k = 0u; k < kNVec; k++) {
          const uint32_t idx = tid + k * 256u;
          if (idx < (uint32_t) (BN * CH)) {
            const uint32_t t_cta = idx / (uint32_t) CH, ch = idx % (uint32_t) CH;
            const bool ok_t = full_n || (tok_cta + t_cta < cm);
            p_xv[k] = ok_t ? *(const uint4*) (iaq + (uint64_t) sIn[t_cta] * in_cols_b + (ng0 + ch) * 16u)
                           : make_uint4(0u, 0u, 0u, 0u);
          }
        }
#pragma unroll
        for (uint32_t k = 0u; k < kNSx; k++) {
          const uint32_t idx = tid + k * 256u;
          if (idx < (uint32_t) (BN * CH)) {
            const uint32_t t_cta = idx / (uint32_t) CH, ch = idx % (uint32_t) CH;
            const bool ok_t = full_n || (tok_cta + t_cta < cm);
            p_sx[k] = ok_t ? iasx[(uint64_t) sIn[t_cta] * in_ng + ng0 + ch] : 0.0f;
          }
        }
      }

      if (sg0) {
#pragma unroll
        for (uint32_t ch = 0u; ch < (uint32_t) CH; ch++) {
          if (ch > 0u) {
            wg4 = *(const uint4*) (sg0 + ch * kSubTileBytes + lr * 16u);
            dwg4 = *(const uint4*) (sg0 + ch * kSubTileBytes + 256u + hf * 16u);
            wu4 = *(const uint4*) (su0 + ch * kSubTileBytes + lr * 16u);
            dwu4 = *(const uint4*) (su0 + ch * kSubTileBytes + 256u + hf * 16u);
          }
          float dg[8], du[8];
          unpack_scales8(dwg4, dg);
          unpack_scales8(dwu4, du);
          const osmos_i2 ag0 = {(int) wg4.x, (int) wg4.y}, ag1 = {(int) wg4.z, (int) wg4.w};
          const osmos_i2 au0 = {(int) wu4.x, (int) wu4.y}, au1 = {(int) wu4.z, (int) wu4.w};
#pragma unroll
          for (int rn = 0; rn < RN; rn++) {
            const uint32_t tc = (uint32_t) rn * kTile + lr;
            const uint4 bv = sh.k.sB[cur][ch][tc];
            const float sv = sh.k.sSx[cur][ch][tc];
            const osmos_i2 b0 = {(int) bv.x, (int) bv.y}, b1 = {(int) bv.z, (int) bv.w};
            osmos_i8 ig = {}, iu = {};
            ig = osmos_wmma_i4(ag0, b0, ig);
            iu = osmos_wmma_i4(au0, b0, iu);
            ig = osmos_wmma_i4(ag1, b1, ig);
            iu = osmos_wmma_i4(au1, b1, iu);
#pragma unroll
            for (int j = 0; j < 8; j++) {
              ag[rn][j] = fmaf(dg[j], __fmul_rn((float) ig[j], sv), ag[rn][j]);
              au[rn][j] = fmaf(du[j], __fmul_rn((float) iu[j], sv), au[rn][j]);
            }
          }
        }
      }

      if (st_i + 1u < n_stages) {
        const int nxt = cur ^ 1;
#pragma unroll
        for (uint32_t k = 0u; k < kNVec; k++) {
          const uint32_t idx = tid + k * 256u;
          if (idx < (uint32_t) (BN * CH)) sh.k.sB[nxt][idx % (uint32_t) CH][idx / (uint32_t) CH] = p_xv[k];
        }
#pragma unroll
        for (uint32_t k = 0u; k < kNSx; k++) {
          const uint32_t idx = tid + k * 256u;
          if (idx < (uint32_t) (BN * CH)) sh.k.sSx[nxt][idx % (uint32_t) CH][idx / (uint32_t) CH] = p_sx[k];
        }
        __syncthreads();
      }
    }
  }

  if (wgp) {
    for (uint32_t g = n_stages * (uint32_t) CH; g < in_ng; g++) {
      const uint8_t* sg = wgp + (uint64_t) g * kSubTileBytes;
      const uint8_t* su = wup + (uint64_t) g * kSubTileBytes;
      const uint4 wg4 = *(const uint4*) (sg + lr * 16u);
      const uint4 wu4 = *(const uint4*) (su + lr * 16u);
      float dg[8], du[8];
      unpack_scales8(*(const uint4*) (sg + 256u + hf * 16u), dg);
      unpack_scales8(*(const uint4*) (su + 256u + hf * 16u), du);
      const osmos_i2 ag0 = {(int) wg4.x, (int) wg4.y}, ag1 = {(int) wg4.z, (int) wg4.w};
      const osmos_i2 au0 = {(int) wu4.x, (int) wu4.y}, au1 = {(int) wu4.z, (int) wu4.w};
#pragma unroll
      for (int rn = 0; rn < RN; rn++) {
        const uint32_t t_cta = (uint32_t) rn * kTile + lr;
        const bool ok_t = full_n || (tok_cta + t_cta < cm);
        const uint4 bv = ok_t ? *(const uint4*) (iaq + (uint64_t) sIn[t_cta] * in_cols_b + g * 16u)
                              : make_uint4(0u, 0u, 0u, 0u);
        const float sx = ok_t ? iasx[(uint64_t) sIn[t_cta] * in_ng + g] : 0.0f;
        const osmos_i2 bf0 = {(int) bv.x, (int) bv.y}, bf1 = {(int) bv.z, (int) bv.w};
        osmos_i8 ig = {}, iu = {};
        ig = osmos_wmma_i4(ag0, bf0, ig);
        iu = osmos_wmma_i4(au0, bf0, iu);
        ig = osmos_wmma_i4(ag1, bf1, ig);
        iu = osmos_wmma_i4(au1, bf1, iu);
        if (ok_t) {
#pragma unroll
          for (int j = 0; j < 8; j++) {
            ag[rn][j] = sub_accum(ag[rn][j], dg[j], sx, ig[j]);
            au[rn][j] = sub_accum(au[rn][j], du[j], sx, iu[j]);
          }
        }
      }
    }
  }

  __syncthreads();
  const uint32_t og_loc = wave & 3u, t_half = wave >> 2;
  const uint32_t og = blockIdx.x * 4u + og_loc;
  const uint32_t col_base = og * kGroup;
#pragma unroll 1
  for (int rn = 0; rn < RN; rn++) {
    const uint32_t t0 = tok_cta + (uint32_t) rn * kTile;
    if (t0 >= cm) break;
    if (wgp && (full_n || t0 + lr < cm)) {
      const uint32_t out_row = base_row + t0 + lr;
      const float sc = scale ? scale[out_row] : 1.0f;
#pragma unroll
      for (int j = 0; j < 8; j++)
        sh.out[lr][wave * 16u + (uint32_t) (2 * j) + hf] = swiglu_act(ag[rn][j], au[rn][j], lim, scale != nullptr, sc);
    }
    __syncthreads();
    if (og < out_ng) {
      for (uint32_t lt = t_half * 8u; lt < (t_half + 1u) * 8u && (full_n || t0 + lt < cm); lt++) {
        const uint32_t gt = base_row + t0 + lt;
        const float v = rht32(sh.out[lt][og_loc * 32u + lane], lane, col_base);
        float sx = 0.0f;
        quant_pack_wave_i4(v, lane, false, (uint32_t*) (oaq + (uint64_t) gt * out_cols_b + og * 16u), sx);
        if (lane == 0u) oasx[(uint64_t) gt * out_ng + og] = sx;
      }
    }
    __syncthreads();
  }
}
#endif  // !defined(__CUDACC__)

#if defined(__CUDACC__)
// --- Native Blackwell/Ampere Tensor Core MoE W4A4 kernels (mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32, 0-ULP) ---

// K-split-16 M=1 MoE decode kernel (1 tile/CTA, 8 waves = 16 groups/iter, 1-barrier ping-pong + prefetch, 0-ULP).
// Used when n_tiles * n_mat is small and ng >= 32 (e.g., NemoChonk down 768x4096 -> 48x10=480 CTAs, ng=128).
__global__ __launch_bounds__(256) void w4a4_group_decode1_cuda_ks16(
    const void* const* __restrict__ w, const int32_t* __restrict__ cnt, const int32_t* __restrict__ xrow,
    const int32_t* __restrict__ xin, uint32_t ng, const uint8_t* __restrict__ aq, const float* __restrict__ asx,
    float* __restrict__ y, uint32_t ys) {
  const uint32_t m = blockIdx.y;
  if (cnt[m] <= 0) return;
  __shared__ float s_dw[2][16][16], s_p[2][16][16];
  const uint32_t wave = threadIdx.x >> 5, lane = threadIdx.x & 31u;
  const uint32_t r = lane & 15u, hf = lane >> 4;
  const uint32_t slot = wave * 2u + hf;
  const uint32_t tile = blockIdx.x;
  const uint32_t out_row = (uint32_t) xrow[m];
  const uint32_t in_tok = xin ? (uint32_t) xin[out_row] : out_row;
  const uint32_t cols_b = ng * 16u;
  const uint8_t* wp = (const uint8_t*) w[m] + (uint64_t) tile * ng * kSubTileBytes;
  const uint8_t* aqp = aq + (uint64_t) in_tok * cols_b;
  const float* sxp = asx + (uint64_t) in_tok * ng;
  const uint32_t sc_off = 256u + ((r & 1u) * 8u + (r >> 1)) * 2u;
  float acc = 0.0f;

  uint4 ww = make_uint4(0u, 0u, 0u, 0u), xx = make_uint4(0u, 0u, 0u, 0u);
  float dw = 0.0f, sx = 0.0f;
  if (slot < ng) {
    const uint8_t* sub = wp + (uint64_t) slot * kSubTileBytes;
    ww = *(const uint4*) (sub + r * 16u);
    dw = (float) (*(const _Float16*) (sub + sc_off));
    xx = *(const uint4*) (aqp + slot * 16u);
    sx = sxp[slot];
  }
  int buf = 0;
  for (uint32_t g0 = 0u; g0 < ng; g0 += 16u) {
    const uint32_t g = g0 + slot, gn = g + 16u;
    uint4 nww = make_uint4(0u, 0u, 0u, 0u), nxx = make_uint4(0u, 0u, 0u, 0u);
    float ndw = 0.0f, nsx = 0.0f;
    if (gn < ng) {
      const uint8_t* sub = wp + (uint64_t) gn * kSubTileBytes;
      nww = *(const uint4*) (sub + r * 16u);
      ndw = (float) (*(const _Float16*) (sub + sc_off));
      nxx = *(const uint4*) (aqp + gn * 16u);
      nsx = sxp[gn];
    }
    if (g < ng) {
      const int32_t tot = dot16_i4(make_uint2(ww.x, ww.y), make_uint2(xx.x, xx.y)) +
                          dot16_i4(make_uint2(ww.z, ww.w), make_uint2(xx.z, xx.w));
      s_dw[buf][slot][r] = dw;
      s_p[buf][slot][r] = __fmul_rn((float) tot, sx);
    }
    __syncthreads();
    if (slot == 0u) {
      const uint32_t lim = (ng - g0 < 16u) ? (ng - g0) : 16u;
      if (lim == 16u) {
#pragma unroll
        for (uint32_t s = 0u; s < 16u; s++) acc = fmaf(s_dw[buf][s][r], s_p[buf][s][r], acc);
      } else {
        for (uint32_t s = 0u; s < lim; s++) acc = fmaf(s_dw[buf][s][r], s_p[buf][s][r], acc);
      }
    }
    ww = nww;
    xx = nxx;
    dw = ndw;
    sx = nsx;
    buf ^= 1;
  }
  if (slot == 0u) y[(uint64_t) out_row * ys + tile * kTile + r] = acc;
}

// K-split-8 M=2..16 MoE verify kernel (1 tile/CTA, 8 warps = 16 groups/iter for cm==1 & Max2 cm==2, 8 groups/iter
// IMMA for cm>=2 when !Max2; 1-barrier ping-pong + prefetch, 0-ULP).
// Used on wide-K / narrow-N MoE down projections (e.g., NemoChonk 768x4096 -> n_tiles=48, ng=128).
template <bool Allow16, bool Max2>
__global__ __launch_bounds__(256) void w4a4_group_small_cuda_ks8(
    const void* const* __restrict__ w, const int32_t* __restrict__ cnt, const int32_t* __restrict__ xrow,
    const int32_t* __restrict__ xin, uint32_t ng, const uint8_t* __restrict__ aq, const float* __restrict__ asx,
    float* __restrict__ y, uint32_t ys, int32_t hi) {
  const uint32_t m = blockIdx.y;
  const int32_t cm_i = cnt[m];
  if (cm_i <= 0 || cm_i > hi) return;
  const uint32_t cm = (uint32_t) cm_i;
  constexpr int kE = Allow16 ? 8 : 4;
  __shared__ union {
    struct {
      float p[2][Max2 ? 1 : 8][Max2 ? 1 : kE][32];
      float d[2][Max2 ? 1 : 8][16];
    } mm;
    struct {
      float dw[2][16][16];
      float p[2][16][Max2 ? 2 : 1][16];
    } d1;
  } sh;

  const uint32_t wave = threadIdx.x >> 5, lane = threadIdx.x & 31u;
  const uint32_t tile = blockIdx.x;
  const uint32_t base_row = (uint32_t) xrow[m];
  const uint32_t cols_b = ng * 16u;
  const uint8_t* wp = (const uint8_t*) w[m] + (uint64_t) tile * ng * kSubTileBytes;

  if (cm == 1u) {
    const uint32_t r = lane & 15u, hf = lane >> 4, slot = wave * 2u + hf;
    const uint32_t in_tok = xin ? (uint32_t) xin[base_row] : base_row;
    const uint8_t* aqp = aq + (uint64_t) in_tok * cols_b;
    const float* sxp = asx + (uint64_t) in_tok * ng;
    const uint32_t sc_off = 256u + ((r & 1u) * 8u + (r >> 1)) * 2u;
    float acc = 0.0f;
    uint4 ww = make_uint4(0u, 0u, 0u, 0u), xx = make_uint4(0u, 0u, 0u, 0u);
    float dw = 0.0f, sx = 0.0f;
    if (slot < ng) {
      const uint8_t* sub = wp + (uint64_t) slot * kSubTileBytes;
      ww = *(const uint4*) (sub + r * 16u);
      dw = (float) (*(const _Float16*) (sub + sc_off));
      xx = *(const uint4*) (aqp + slot * 16u);
      sx = sxp[slot];
    }
    int buf = 0;
    for (uint32_t g0 = 0u; g0 < ng; g0 += 16u) {
      const uint32_t g = g0 + slot, gn = g + 16u;
      uint4 nww = make_uint4(0u, 0u, 0u, 0u), nxx = make_uint4(0u, 0u, 0u, 0u);
      float ndw = 0.0f, nsx = 0.0f;
      if (gn < ng) {
        const uint8_t* sub = wp + (uint64_t) gn * kSubTileBytes;
        nww = *(const uint4*) (sub + r * 16u);
        ndw = (float) (*(const _Float16*) (sub + sc_off));
        nxx = *(const uint4*) (aqp + gn * 16u);
        nsx = sxp[gn];
      }
      if (g < ng) {
        const int32_t tot = dot16_i4(make_uint2(ww.x, ww.y), make_uint2(xx.x, xx.y)) +
                            dot16_i4(make_uint2(ww.z, ww.w), make_uint2(xx.z, xx.w));
        sh.d1.dw[buf][slot][r] = dw;
        sh.d1.p[buf][slot][0][r] = __fmul_rn((float) tot, sx);
      }
      __syncthreads();
      if (slot == 0u) {
        const uint32_t lim = (ng - g0 < 16u) ? (ng - g0) : 16u;
        if (lim == 16u) {
#pragma unroll
          for (uint32_t s = 0u; s < 16u; s++) acc = fmaf(sh.d1.dw[buf][s][r], sh.d1.p[buf][s][0][r], acc);
        } else {
          for (uint32_t s = 0u; s < lim; s++) acc = fmaf(sh.d1.dw[buf][s][r], sh.d1.p[buf][s][0][r], acc);
        }
      }
      ww = nww;
      xx = nxx;
      dw = ndw;
      sx = nsx;
      buf ^= 1;
    }
    if (slot == 0u) y[(uint64_t) base_row * ys + tile * kTile + r] = acc;
    return;
  }

  if constexpr (Max2) {
    const uint32_t r = lane & 15u, hf = lane >> 4, slot = wave * 2u + hf;
    const uint32_t in0 = xin ? (uint32_t) xin[base_row] : base_row;
    const uint32_t in1 = xin ? (uint32_t) xin[base_row + 1u] : (base_row + 1u);
    const uint8_t* aq0 = aq + (uint64_t) in0 * cols_b;
    const uint8_t* aq1 = aq + (uint64_t) in1 * cols_b;
    const float* sx0p = asx + (uint64_t) in0 * ng;
    const float* sx1p = asx + (uint64_t) in1 * ng;
    const uint32_t sc_off = 256u + ((r & 1u) * 8u + (r >> 1)) * 2u;
    float acc0 = 0.0f, acc1 = 0.0f;
    uint4 ww = make_uint4(0u, 0u, 0u, 0u), x0 = make_uint4(0u, 0u, 0u, 0u), x1 = make_uint4(0u, 0u, 0u, 0u);
    float dw = 0.0f, s0 = 0.0f, s1 = 0.0f;
    if (slot < ng) {
      const uint8_t* sub = wp + (uint64_t) slot * kSubTileBytes;
      ww = *(const uint4*) (sub + r * 16u);
      dw = (float) (*(const _Float16*) (sub + sc_off));
      x0 = *(const uint4*) (aq0 + slot * 16u);
      x1 = *(const uint4*) (aq1 + slot * 16u);
      s0 = sx0p[slot];
      s1 = sx1p[slot];
    }
    int buf = 0;
    for (uint32_t g0 = 0u; g0 < ng; g0 += 16u) {
      const uint32_t g = g0 + slot, gn = g + 16u;
      uint4 nww = make_uint4(0u, 0u, 0u, 0u), nx0 = make_uint4(0u, 0u, 0u, 0u), nx1 = make_uint4(0u, 0u, 0u, 0u);
      float ndw = 0.0f, ns0 = 0.0f, ns1 = 0.0f;
      if (gn < ng) {
        const uint8_t* sub = wp + (uint64_t) gn * kSubTileBytes;
        nww = *(const uint4*) (sub + r * 16u);
        ndw = (float) (*(const _Float16*) (sub + sc_off));
        nx0 = *(const uint4*) (aq0 + gn * 16u);
        nx1 = *(const uint4*) (aq1 + gn * 16u);
        ns0 = sx0p[gn];
        ns1 = sx1p[gn];
      }
      if (g < ng) {
        const int32_t t0 = dot16_i4(make_uint2(ww.x, ww.y), make_uint2(x0.x, x0.y)) +
                           dot16_i4(make_uint2(ww.z, ww.w), make_uint2(x0.z, x0.w));
        const int32_t t1 = dot16_i4(make_uint2(ww.x, ww.y), make_uint2(x1.x, x1.y)) +
                           dot16_i4(make_uint2(ww.z, ww.w), make_uint2(x1.z, x1.w));
        sh.d1.dw[buf][slot][r] = dw;
        sh.d1.p[buf][slot][0][r] = __fmul_rn((float) t0, s0);
        sh.d1.p[buf][slot][1][r] = __fmul_rn((float) t1, s1);
      }
      __syncthreads();
      if (slot == 0u) {
        const uint32_t lim = (ng - g0 < 16u) ? (ng - g0) : 16u;
        if (lim == 16u) {
#pragma unroll
          for (uint32_t s = 0u; s < 16u; s++) {
            const float dv = sh.d1.dw[buf][s][r];
            acc0 = fmaf(dv, sh.d1.p[buf][s][0][r], acc0);
            acc1 = fmaf(dv, sh.d1.p[buf][s][1][r], acc1);
          }
        } else {
          for (uint32_t s = 0u; s < lim; s++) {
            const float dv = sh.d1.dw[buf][s][r];
            acc0 = fmaf(dv, sh.d1.p[buf][s][0][r], acc0);
            acc1 = fmaf(dv, sh.d1.p[buf][s][1][r], acc1);
          }
        }
      }
      ww = nww;
      x0 = nx0;
      x1 = nx1;
      dw = ndw;
      s0 = ns0;
      s1 = ns1;
      buf ^= 1;
    }
    if (slot == 0u) {
      y[(uint64_t) base_row * ys + tile * kTile + r] = acc0;
      y[(uint64_t) (base_row + 1u) * ys + tile * kTile + r] = acc1;
    }
    return;
  } else {
    const uint32_t g_row = lane >> 2, q_col = lane & 3u;
    const uint32_t sc_off0 = ((g_row & 1u) * 8u + (g_row >> 1)) * 2u;
    const uint32_t r0 = tile * kTile;
    const bool ok_lo = g_row < cm;
    const uint32_t in_lo = ok_lo ? (xin ? (uint32_t) xin[base_row + g_row] : (base_row + g_row)) : 0u;
    const uint8_t* aq_lo = ok_lo ? (aq + (uint64_t) in_lo * cols_b + q_col * 4u) : nullptr;
    const uint32_t dt0 = 2u * q_col, dt1 = dt0 + 1u;
    const bool ok0 = dt0 < cm, ok1 = dt1 < cm;
    const uint32_t in_d0 = ok0 ? (xin ? (uint32_t) xin[base_row + dt0] : (base_row + dt0)) : 0u;
    const uint32_t in_d1 = ok1 ? (xin ? (uint32_t) xin[base_row + dt1] : (base_row + dt1)) : 0u;
    const float* sx_d0 = ok0 ? (asx + (uint64_t) in_d0 * ng) : nullptr;
    const float* sx_d1 = ok1 ? (asx + (uint64_t) in_d1 * ng) : nullptr;

    if (!Allow16 || cm <= 8u) {
      float acc[4] = {};
      uint32_t w_lo = 0u, w_hi = 0u, x_lo = 0u;
      float sx0 = 0.0f, sx1 = 0.0f, d0 = 0.0f, d1 = 0.0f;
      if (wave < ng) {
        const uint8_t* sub = wp + (uint64_t) wave * kSubTileBytes;
        w_lo = *(const uint32_t*) (sub + g_row * 16u + q_col * 4u);
        w_hi = *(const uint32_t*) (sub + (g_row + 8u) * 16u + q_col * 4u);
        x_lo = ok_lo ? *(const uint32_t*) (aq_lo + wave * 16u) : 0u;
        sx0 = ok0 ? sx_d0[wave] : 0.0f;
        sx1 = ok1 ? sx_d1[wave] : 0.0f;
        if (q_col == 0u) {
          d0 = (float) (*(const _Float16*) (sub + 256u + sc_off0));
          d1 = (float) (*(const _Float16*) (sub + 256u + sc_off0 + 8u));
        }
      }
      int buf = 0;
      for (uint32_t g0 = 0u; g0 < ng; g0 += 8u) {
        const uint32_t g = g0 + wave, gn = g + 8u;
        uint32_t nw_lo = 0u, nw_hi = 0u, nx_lo = 0u;
        float nsx0 = 0.0f, nsx1 = 0.0f, nd0 = 0.0f, nd1 = 0.0f;
        if (gn < ng) {
          const uint8_t* sub = wp + (uint64_t) gn * kSubTileBytes;
          nw_lo = *(const uint32_t*) (sub + g_row * 16u + q_col * 4u);
          nw_hi = *(const uint32_t*) (sub + (g_row + 8u) * 16u + q_col * 4u);
          nx_lo = ok_lo ? *(const uint32_t*) (aq_lo + gn * 16u) : 0u;
          nsx0 = ok0 ? sx_d0[gn] : 0.0f;
          nsx1 = ok1 ? sx_d1[gn] : 0.0f;
          if (q_col == 0u) {
            nd0 = (float) (*(const _Float16*) (sub + 256u + sc_off0));
            nd1 = (float) (*(const _Float16*) (sub + 256u + sc_off0 + 8u));
          }
        }
        if (g < ng) {
          const W4A32 af = {{i4_sext4(w_lo & 0x0F0F0F0Fu), i4_sext4(w_hi & 0x0F0F0F0Fu),
                             i4_sext4((w_lo >> 4) & 0x0F0F0F0Fu), i4_sext4((w_hi >> 4) & 0x0F0F0F0Fu)}};
          const osmos_i4 id = w4a4_mma_s8_k32_n8(af, w4a4_unpack_b32_n8(x_lo));
          sh.mm.p[buf][wave][0][lane] = __fmul_rn((float) id[0], sx0);
          sh.mm.p[buf][wave][1][lane] = __fmul_rn((float) id[1], sx1);
          sh.mm.p[buf][wave][2][lane] = __fmul_rn((float) id[2], sx0);
          sh.mm.p[buf][wave][3][lane] = __fmul_rn((float) id[3], sx1);
          if (q_col == 0u) {
            sh.mm.d[buf][wave][g_row] = d0;
            sh.mm.d[buf][wave][g_row + 8u] = d1;
          }
        }
        __syncthreads();
        if (wave == 0u) {
          const uint32_t lim = (ng - g0 < 8u) ? (ng - g0) : 8u;
          if (lim == 8u) {
#pragma unroll
            for (uint32_t s = 0u; s < 8u; s++) {
              const float dd0 = sh.mm.d[buf][s][g_row], dd1 = sh.mm.d[buf][s][g_row + 8u];
              acc[0] = fmaf(dd0, sh.mm.p[buf][s][0][lane], acc[0]);
              acc[1] = fmaf(dd0, sh.mm.p[buf][s][1][lane], acc[1]);
              acc[2] = fmaf(dd1, sh.mm.p[buf][s][2][lane], acc[2]);
              acc[3] = fmaf(dd1, sh.mm.p[buf][s][3][lane], acc[3]);
            }
          } else {
            for (uint32_t s = 0u; s < lim; s++) {
              const float dd0 = sh.mm.d[buf][s][g_row], dd1 = sh.mm.d[buf][s][g_row + 8u];
              acc[0] = fmaf(dd0, sh.mm.p[buf][s][0][lane], acc[0]);
              acc[1] = fmaf(dd0, sh.mm.p[buf][s][1][lane], acc[1]);
              acc[2] = fmaf(dd1, sh.mm.p[buf][s][2][lane], acc[2]);
              acc[3] = fmaf(dd1, sh.mm.p[buf][s][3][lane], acc[3]);
            }
          }
        }
        w_lo = nw_lo;
        w_hi = nw_hi;
        x_lo = nx_lo;
        sx0 = nsx0;
        sx1 = nsx1;
        d0 = nd0;
        d1 = nd1;
        buf ^= 1;
      }
      if (wave == 0u) {
        if (ok0) {
          y[(uint64_t) (base_row + dt0) * ys + r0 + g_row] = acc[0];
          y[(uint64_t) (base_row + dt0) * ys + r0 + g_row + 8u] = acc[2];
        }
        if (ok1) {
          y[(uint64_t) (base_row + dt1) * ys + r0 + g_row] = acc[1];
          y[(uint64_t) (base_row + dt1) * ys + r0 + g_row + 8u] = acc[3];
        }
      }
      return;
    }

    if constexpr (Allow16) {
      const uint32_t t_hi = 8u + g_row;
      const bool ok_hi = t_hi < cm;
      const uint32_t in_hi = ok_hi ? (xin ? (uint32_t) xin[base_row + t_hi] : (base_row + t_hi)) : 0u;
      const uint8_t* aq_hi = ok_hi ? (aq + (uint64_t) in_hi * cols_b + q_col * 4u) : nullptr;
      const uint32_t dt2 = 8u + dt0, dt3 = dt2 + 1u;
      const bool ok2 = dt2 < cm, ok3 = dt3 < cm;
      const uint32_t in_d2 = ok2 ? (xin ? (uint32_t) xin[base_row + dt2] : (base_row + dt2)) : 0u;
      const uint32_t in_d3 = ok3 ? (xin ? (uint32_t) xin[base_row + dt3] : (base_row + dt3)) : 0u;
      const float* sx_d2 = ok2 ? (asx + (uint64_t) in_d2 * ng) : nullptr;
      const float* sx_d3 = ok3 ? (asx + (uint64_t) in_d3 * ng) : nullptr;
      osmos_f8 acc = {};
      uint32_t w_lo = 0u, w_hi = 0u, x_lo = 0u, x_hi = 0u;
      float sx0 = 0.0f, sx1 = 0.0f, sx2 = 0.0f, sx3 = 0.0f, d0 = 0.0f, d1 = 0.0f;
      if (wave < ng) {
        const uint8_t* sub = wp + (uint64_t) wave * kSubTileBytes;
        w_lo = *(const uint32_t*) (sub + g_row * 16u + q_col * 4u);
        w_hi = *(const uint32_t*) (sub + (g_row + 8u) * 16u + q_col * 4u);
        x_lo = ok_lo ? *(const uint32_t*) (aq_lo + wave * 16u) : 0u;
        x_hi = ok_hi ? *(const uint32_t*) (aq_hi + wave * 16u) : 0u;
        sx0 = ok0 ? sx_d0[wave] : 0.0f;
        sx1 = ok1 ? sx_d1[wave] : 0.0f;
        sx2 = ok2 ? sx_d2[wave] : 0.0f;
        sx3 = ok3 ? sx_d3[wave] : 0.0f;
        if (q_col == 0u) {
          d0 = (float) (*(const _Float16*) (sub + 256u + sc_off0));
          d1 = (float) (*(const _Float16*) (sub + 256u + sc_off0 + 8u));
        }
      }
      int buf = 0;
      for (uint32_t g0 = 0u; g0 < ng; g0 += 8u) {
        const uint32_t g = g0 + wave, gn = g + 8u;
        uint32_t nw_lo = 0u, nw_hi = 0u, nx_lo = 0u, nx_hi = 0u;
        float nsx0 = 0.0f, nsx1 = 0.0f, nsx2 = 0.0f, nsx3 = 0.0f, nd0 = 0.0f, nd1 = 0.0f;
        if (gn < ng) {
          const uint8_t* sub = wp + (uint64_t) gn * kSubTileBytes;
          nw_lo = *(const uint32_t*) (sub + g_row * 16u + q_col * 4u);
          nw_hi = *(const uint32_t*) (sub + (g_row + 8u) * 16u + q_col * 4u);
          nx_lo = ok_lo ? *(const uint32_t*) (aq_lo + gn * 16u) : 0u;
          nx_hi = ok_hi ? *(const uint32_t*) (aq_hi + gn * 16u) : 0u;
          nsx0 = ok0 ? sx_d0[gn] : 0.0f;
          nsx1 = ok1 ? sx_d1[gn] : 0.0f;
          nsx2 = ok2 ? sx_d2[gn] : 0.0f;
          nsx3 = ok3 ? sx_d3[gn] : 0.0f;
          if (q_col == 0u) {
            nd0 = (float) (*(const _Float16*) (sub + 256u + sc_off0));
            nd1 = (float) (*(const _Float16*) (sub + 256u + sc_off0 + 8u));
          }
        }
        if (g < ng) {
          const W4A32 af = {{i4_sext4(w_lo & 0x0F0F0F0Fu), i4_sext4(w_hi & 0x0F0F0F0Fu),
                             i4_sext4((w_lo >> 4) & 0x0F0F0F0Fu), i4_sext4((w_hi >> 4) & 0x0F0F0F0Fu)}};
          const osmos_i8 id = w4a4_mma_s8_k32(af, w4a4_unpack_b32(x_lo, x_hi));
          sh.mm.p[buf][wave][0][lane] = __fmul_rn((float) id[0], sx0);
          sh.mm.p[buf][wave][1][lane] = __fmul_rn((float) id[1], sx1);
          sh.mm.p[buf][wave][2][lane] = __fmul_rn((float) id[2], sx0);
          sh.mm.p[buf][wave][3][lane] = __fmul_rn((float) id[3], sx1);
          sh.mm.p[buf][wave][4][lane] = __fmul_rn((float) id[4], sx2);
          sh.mm.p[buf][wave][5][lane] = __fmul_rn((float) id[5], sx3);
          sh.mm.p[buf][wave][6][lane] = __fmul_rn((float) id[6], sx2);
          sh.mm.p[buf][wave][7][lane] = __fmul_rn((float) id[7], sx3);
          if (q_col == 0u) {
            sh.mm.d[buf][wave][g_row] = d0;
            sh.mm.d[buf][wave][g_row + 8u] = d1;
          }
        }
        __syncthreads();
        if (wave == 0u) {
          const uint32_t lim = (ng - g0 < 8u) ? (ng - g0) : 8u;
          auto fold_one = [&](uint32_t s) __attribute__((always_inline)) {
            const float dd0 = sh.mm.d[buf][s][g_row], dd1 = sh.mm.d[buf][s][g_row + 8u];
            acc[0] = fmaf(dd0, sh.mm.p[buf][s][0][lane], acc[0]);
            acc[1] = fmaf(dd0, sh.mm.p[buf][s][1][lane], acc[1]);
            acc[2] = fmaf(dd1, sh.mm.p[buf][s][2][lane], acc[2]);
            acc[3] = fmaf(dd1, sh.mm.p[buf][s][3][lane], acc[3]);
            acc[4] = fmaf(dd0, sh.mm.p[buf][s][4][lane], acc[4]);
            acc[5] = fmaf(dd0, sh.mm.p[buf][s][5][lane], acc[5]);
            acc[6] = fmaf(dd1, sh.mm.p[buf][s][6][lane], acc[6]);
            acc[7] = fmaf(dd1, sh.mm.p[buf][s][7][lane], acc[7]);
          };
          if (lim == 8u) {
#pragma unroll
            for (uint32_t s = 0u; s < 8u; s++) fold_one(s);
          } else {
            for (uint32_t s = 0u; s < lim; s++) fold_one(s);
          }
        }
        w_lo = nw_lo;
        w_hi = nw_hi;
        x_lo = nx_lo;
        x_hi = nx_hi;
        sx0 = nsx0;
        sx1 = nsx1;
        sx2 = nsx2;
        sx3 = nsx3;
        d0 = nd0;
        d1 = nd1;
        buf ^= 1;
      }
      if (wave == 0u) {
        if (ok0) {
          y[(uint64_t) (base_row + dt0) * ys + r0 + g_row] = acc[0];
          y[(uint64_t) (base_row + dt0) * ys + r0 + g_row + 8u] = acc[2];
        }
        if (ok1) {
          y[(uint64_t) (base_row + dt1) * ys + r0 + g_row] = acc[1];
          y[(uint64_t) (base_row + dt1) * ys + r0 + g_row + 8u] = acc[3];
        }
        if (ok2) {
          y[(uint64_t) (base_row + dt2) * ys + r0 + g_row] = acc[4];
          y[(uint64_t) (base_row + dt2) * ys + r0 + g_row + 8u] = acc[6];
        }
        if (ok3) {
          y[(uint64_t) (base_row + dt3) * ys + r0 + g_row] = acc[5];
          y[(uint64_t) (base_row + dt3) * ys + r0 + g_row + 8u] = acc[7];
        }
      }
    }
  }
}

// max_cnt in 2..16 (verify / small-batch MoE): CTA-uniform cm==1 tile_dot1, cm<=8 single-IMMA half-width, cm>8 full IMMA.
template <bool Allow16>
__global__ __launch_bounds__(128) void w4a4_group_small_cuda(
    const void* const* __restrict__ w, const int32_t* __restrict__ cnt, const int32_t* __restrict__ xrow,
    const int32_t* __restrict__ xin, uint32_t n_tiles, uint32_t ng, const uint8_t* __restrict__ aq,
    const float* __restrict__ asx, float* __restrict__ y, uint32_t ys, int32_t hi) {
  const uint32_t m = blockIdx.y;
  const int32_t cm_i = cnt[m];
  if (cm_i <= 0 || cm_i > hi) return;
  const uint32_t cm = (uint32_t) cm_i;
  const uint32_t wave = threadIdx.x >> 5, lane = threadIdx.x & 31u;
  const uint32_t tile = blockIdx.x * 4u + wave;
  if (tile >= n_tiles) return;

  const uint32_t base_row = (uint32_t) xrow[m];
  const uint32_t cols_b = ng * 16u;
  const uint8_t* wp = (const uint8_t*) w[m] + (uint64_t) tile * ng * kSubTileBytes;
  if (cm == 1u) {
    const uint32_t lr = lane & 15u, hf = lane >> 4;
    const uint32_t in_tok = xin ? (uint32_t) xin[base_row] : base_row;
    const float acc = tile_dot1(wp, ng, aq + (uint64_t) in_tok * cols_b, asx + (uint64_t) in_tok * ng, lr, hf);
    if (hf == 0u) y[(uint64_t) base_row * ys + tile * kTile + lr] = acc;
    return;
  }

  const uint32_t g_row = lane >> 2, q_col = lane & 3u;
  const uint32_t sc_off0 = ((g_row & 1u) * 8u + (g_row >> 1)) * 2u;
  const uint32_t r0 = tile * kTile;
  const bool ok_lo = g_row < cm;
  const uint32_t in_lo = ok_lo ? (xin ? (uint32_t) xin[base_row + g_row] : (base_row + g_row)) : 0u;
  const uint8_t* aq_lo = ok_lo ? (aq + (uint64_t) in_lo * cols_b + q_col * 4u) : nullptr;
  const uint32_t dt0 = 2u * q_col, dt1 = dt0 + 1u;
  const bool ok0 = dt0 < cm, ok1 = dt1 < cm;
  const uint32_t in_d0 = ok0 ? (xin ? (uint32_t) xin[base_row + dt0] : (base_row + dt0)) : 0u;
  const uint32_t in_d1 = ok1 ? (xin ? (uint32_t) xin[base_row + dt1] : (base_row + dt1)) : 0u;
  const float* sx_d0 = ok0 ? (asx + (uint64_t) in_d0 * ng) : nullptr;
  const float* sx_d1 = ok1 ? (asx + (uint64_t) in_d1 * ng) : nullptr;

  if (!Allow16 || cm <= 8u) {
    float acc[4] = {};
    uint32_t g = 0u;
    for (; g + 2u <= ng; g += 2u) {
      const uint8_t* sub0 = wp + (uint64_t) g * kSubTileBytes;
      const uint8_t* sub1 = sub0 + kSubTileBytes;
      const W4A32 af0 = w4a4_load_a32(sub0, g_row, q_col);
      const W4A32 af1 = w4a4_load_a32(sub1, g_row, q_col);
      const float d00 = (float) (*(const _Float16*) (sub0 + 256u + sc_off0));
      const float d01 = (float) (*(const _Float16*) (sub0 + 256u + sc_off0 + 8u));
      const float d10 = (float) (*(const _Float16*) (sub1 + 256u + sc_off0));
      const float d11 = (float) (*(const _Float16*) (sub1 + 256u + sc_off0 + 8u));
      const uint32_t x0_lo = ok_lo ? *(const uint32_t*) (aq_lo + g * 16u) : 0u;
      const uint32_t x1_lo = ok_lo ? *(const uint32_t*) (aq_lo + (g + 1u) * 16u) : 0u;
      const osmos_i4 id0 = w4a4_mma_s8_k32_n8(af0, w4a4_unpack_b32_n8(x0_lo));
      const float sx00 = ok0 ? sx_d0[g] : 0.0f;
      const float sx01 = ok1 ? sx_d1[g] : 0.0f;
      acc[0] = sub_accum(acc[0], d00, sx00, id0[0]);
      acc[1] = sub_accum(acc[1], d00, sx01, id0[1]);
      acc[2] = sub_accum(acc[2], d01, sx00, id0[2]);
      acc[3] = sub_accum(acc[3], d01, sx01, id0[3]);
      const osmos_i4 id1 = w4a4_mma_s8_k32_n8(af1, w4a4_unpack_b32_n8(x1_lo));
      const float sx10 = ok0 ? sx_d0[g + 1u] : 0.0f;
      const float sx11 = ok1 ? sx_d1[g + 1u] : 0.0f;
      acc[0] = sub_accum(acc[0], d10, sx10, id1[0]);
      acc[1] = sub_accum(acc[1], d10, sx11, id1[1]);
      acc[2] = sub_accum(acc[2], d11, sx10, id1[2]);
      acc[3] = sub_accum(acc[3], d11, sx11, id1[3]);
    }
    if (g < ng) {
      const uint8_t* sub = wp + (uint64_t) g * kSubTileBytes;
      const W4A32 af = w4a4_load_a32(sub, g_row, q_col);
      const float d0 = (float) (*(const _Float16*) (sub + 256u + sc_off0));
      const float d1 = (float) (*(const _Float16*) (sub + 256u + sc_off0 + 8u));
      const uint32_t x_lo = ok_lo ? *(const uint32_t*) (aq_lo + g * 16u) : 0u;
      const osmos_i4 id = w4a4_mma_s8_k32_n8(af, w4a4_unpack_b32_n8(x_lo));
      const float sx0 = ok0 ? sx_d0[g] : 0.0f;
      const float sx1 = ok1 ? sx_d1[g] : 0.0f;
      acc[0] = sub_accum(acc[0], d0, sx0, id[0]);
      acc[1] = sub_accum(acc[1], d0, sx1, id[1]);
      acc[2] = sub_accum(acc[2], d1, sx0, id[2]);
      acc[3] = sub_accum(acc[3], d1, sx1, id[3]);
    }
    if (ok0) {
      y[(uint64_t) (base_row + dt0) * ys + r0 + g_row] = acc[0];
      y[(uint64_t) (base_row + dt0) * ys + r0 + g_row + 8u] = acc[2];
    }
    if (ok1) {
      y[(uint64_t) (base_row + dt1) * ys + r0 + g_row] = acc[1];
      y[(uint64_t) (base_row + dt1) * ys + r0 + g_row + 8u] = acc[3];
    }
    return;
  }

  if constexpr (Allow16) {
    const uint32_t t_hi = 8u + g_row;
    const bool ok_hi = t_hi < cm;
    const uint32_t in_hi = ok_hi ? (xin ? (uint32_t) xin[base_row + t_hi] : (base_row + t_hi)) : 0u;
    const uint8_t* aq_hi = ok_hi ? (aq + (uint64_t) in_hi * cols_b + q_col * 4u) : nullptr;
    const uint32_t dt2 = 8u + dt0, dt3 = dt2 + 1u;
    const bool ok2 = dt2 < cm, ok3 = dt3 < cm;
    const uint32_t in_d2 = ok2 ? (xin ? (uint32_t) xin[base_row + dt2] : (base_row + dt2)) : 0u;
    const uint32_t in_d3 = ok3 ? (xin ? (uint32_t) xin[base_row + dt3] : (base_row + dt3)) : 0u;
    const float* sx_d2 = ok2 ? (asx + (uint64_t) in_d2 * ng) : nullptr;
    const float* sx_d3 = ok3 ? (asx + (uint64_t) in_d3 * ng) : nullptr;

    osmos_f8 acc = {};
    uint32_t g = 0u;
    for (; g + 2u <= ng; g += 2u) {
      const uint8_t* sub0 = wp + (uint64_t) g * kSubTileBytes;
      const uint8_t* sub1 = sub0 + kSubTileBytes;
      const W4A32 af0 = w4a4_load_a32(sub0, g_row, q_col);
      const W4A32 af1 = w4a4_load_a32(sub1, g_row, q_col);
      const float d00 = (float) (*(const _Float16*) (sub0 + 256u + sc_off0));
      const float d01 = (float) (*(const _Float16*) (sub0 + 256u + sc_off0 + 8u));
      const float d10 = (float) (*(const _Float16*) (sub1 + 256u + sc_off0));
      const float d11 = (float) (*(const _Float16*) (sub1 + 256u + sc_off0 + 8u));
      const uint32_t x0_lo = ok_lo ? *(const uint32_t*) (aq_lo + g * 16u) : 0u;
      const uint32_t x0_hi = ok_hi ? *(const uint32_t*) (aq_hi + g * 16u) : 0u;
      const uint32_t x1_lo = ok_lo ? *(const uint32_t*) (aq_lo + (g + 1u) * 16u) : 0u;
      const uint32_t x1_hi = ok_hi ? *(const uint32_t*) (aq_hi + (g + 1u) * 16u) : 0u;
      const osmos_i8 id0 = w4a4_mma_s8_k32(af0, w4a4_unpack_b32(x0_lo, x0_hi));
      const float sx00 = ok0 ? sx_d0[g] : 0.0f;
      const float sx01 = ok1 ? sx_d1[g] : 0.0f;
      const float sx02 = ok2 ? sx_d2[g] : 0.0f;
      const float sx03 = ok3 ? sx_d3[g] : 0.0f;
      acc[0] = sub_accum(acc[0], d00, sx00, id0[0]);
      acc[1] = sub_accum(acc[1], d00, sx01, id0[1]);
      acc[2] = sub_accum(acc[2], d01, sx00, id0[2]);
      acc[3] = sub_accum(acc[3], d01, sx01, id0[3]);
      acc[4] = sub_accum(acc[4], d00, sx02, id0[4]);
      acc[5] = sub_accum(acc[5], d00, sx03, id0[5]);
      acc[6] = sub_accum(acc[6], d01, sx02, id0[6]);
      acc[7] = sub_accum(acc[7], d01, sx03, id0[7]);
      const osmos_i8 id1 = w4a4_mma_s8_k32(af1, w4a4_unpack_b32(x1_lo, x1_hi));
      const float sx10 = ok0 ? sx_d0[g + 1u] : 0.0f;
      const float sx11 = ok1 ? sx_d1[g + 1u] : 0.0f;
      const float sx12 = ok2 ? sx_d2[g + 1u] : 0.0f;
      const float sx13 = ok3 ? sx_d3[g + 1u] : 0.0f;
      acc[0] = sub_accum(acc[0], d10, sx10, id1[0]);
      acc[1] = sub_accum(acc[1], d10, sx11, id1[1]);
      acc[2] = sub_accum(acc[2], d11, sx10, id1[2]);
      acc[3] = sub_accum(acc[3], d11, sx11, id1[3]);
      acc[4] = sub_accum(acc[4], d10, sx12, id1[4]);
      acc[5] = sub_accum(acc[5], d10, sx13, id1[5]);
      acc[6] = sub_accum(acc[6], d11, sx12, id1[6]);
      acc[7] = sub_accum(acc[7], d11, sx13, id1[7]);
    }
    if (g < ng) {
      const uint8_t* sub = wp + (uint64_t) g * kSubTileBytes;
      const W4A32 af = w4a4_load_a32(sub, g_row, q_col);
      const float d0 = (float) (*(const _Float16*) (sub + 256u + sc_off0));
      const float d1 = (float) (*(const _Float16*) (sub + 256u + sc_off0 + 8u));
      const uint32_t x_lo = ok_lo ? *(const uint32_t*) (aq_lo + g * 16u) : 0u;
      const uint32_t x_hi = ok_hi ? *(const uint32_t*) (aq_hi + g * 16u) : 0u;
      const osmos_i8 id = w4a4_mma_s8_k32(af, w4a4_unpack_b32(x_lo, x_hi));
      const float sx0 = ok0 ? sx_d0[g] : 0.0f;
      const float sx1 = ok1 ? sx_d1[g] : 0.0f;
      const float sx2 = ok2 ? sx_d2[g] : 0.0f;
      const float sx3 = ok3 ? sx_d3[g] : 0.0f;
      acc[0] = sub_accum(acc[0], d0, sx0, id[0]);
      acc[1] = sub_accum(acc[1], d0, sx1, id[1]);
      acc[2] = sub_accum(acc[2], d1, sx0, id[2]);
      acc[3] = sub_accum(acc[3], d1, sx1, id[3]);
      acc[4] = sub_accum(acc[4], d0, sx2, id[4]);
      acc[5] = sub_accum(acc[5], d0, sx3, id[5]);
      acc[6] = sub_accum(acc[6], d1, sx2, id[6]);
      acc[7] = sub_accum(acc[7], d1, sx3, id[7]);
    }
    if (ok0) {
      y[(uint64_t) (base_row + dt0) * ys + r0 + g_row] = acc[0];
      y[(uint64_t) (base_row + dt0) * ys + r0 + g_row + 8u] = acc[2];
    }
    if (ok1) {
      y[(uint64_t) (base_row + dt1) * ys + r0 + g_row] = acc[1];
      y[(uint64_t) (base_row + dt1) * ys + r0 + g_row + 8u] = acc[3];
    }
    if (ok2) {
      y[(uint64_t) (base_row + dt2) * ys + r0 + g_row] = acc[4];
      y[(uint64_t) (base_row + dt2) * ys + r0 + g_row + 8u] = acc[6];
    }
    if (ok3) {
      y[(uint64_t) (base_row + dt3) * ys + r0 + g_row] = acc[5];
      y[(uint64_t) (base_row + dt3) * ys + r0 + g_row + 8u] = acc[7];
    }
  }
}

// max_cnt > 16 (prefill MoE): double-buffered B-in-LDS native IMMA.16832.S8.S8 with xin gather + coalesced float4 store.
template <int RN, int CH>
__global__ __launch_bounds__(256) void w4a4_group_blds_cuda(
    const void* const* __restrict__ w, const int32_t* __restrict__ cnt, const int32_t* __restrict__ xrow,
    const int32_t* __restrict__ xin, uint32_t n_tiles, uint32_t ng, const uint8_t* __restrict__ aq,
    const float* __restrict__ asx, float* __restrict__ y, uint32_t ys, int32_t lo, int32_t hi) {
  constexpr int BN = RN * 16;
  constexpr uint32_t kNVec = (uint32_t) (BN * CH + 255u) / 256u;
  constexpr uint32_t kNSx = (uint32_t) (BN * CH + 255u) / 256u;

  const uint32_t m = blockIdx.z;
  const int32_t cm_i = cnt[m];
  const uint32_t tok_cta = blockIdx.y * (uint32_t) BN;
  if (cm_i < lo || cm_i > hi || tok_cta >= (uint32_t) cm_i) return;
  const uint32_t cm = (uint32_t) cm_i;

  __shared__ union {
    struct {
      uint4 sB[2][CH][BN + 1];
      float sSx[2][CH][BN + 2];
    } k;
    float out[16][128];
  } sh;
  __shared__ uint32_t sIn[BN];

  const uint32_t tid = threadIdx.x, wave = tid >> 5, lane = tid & 31u;
  const uint32_t g_row = lane >> 2, q_col = lane & 3u;
  const uint32_t tile = blockIdx.x * 8u + wave;
  const uint32_t base_row = (uint32_t) xrow[m];
  const uint32_t cols_b = ng * 16u;
  const bool full_n = tok_cta + (uint32_t) BN <= cm;
  const uint8_t* wp = (tile < n_tiles) ? ((const uint8_t*) w[m] + (uint64_t) tile * ng * kSubTileBytes) : nullptr;
  const uint32_t sc_off0 = ((g_row & 1u) * 8u + (g_row >> 1)) * 2u;

  if (tid < (uint32_t) BN) {
    const uint32_t lt = tok_cta + tid;
    sIn[tid] = (lt < cm) ? (xin ? (uint32_t) xin[base_row + lt] : (base_row + lt)) : 0u;
  }
  __syncthreads();

  osmos_f8 acc[RN] = {};
  const uint32_t n_stages = ng / (uint32_t) CH;

  if (n_stages > 0u) {
#pragma unroll
    for (uint32_t k = 0u; k < kNVec; k++) {
      const uint32_t idx = tid + k * 256u;
      if (idx < (uint32_t) (BN * CH)) {
        const uint32_t t_cta = idx / (uint32_t) CH, ch = idx % (uint32_t) CH;
        const bool ok_t = full_n || (tok_cta + t_cta < cm);
        sh.k.sB[0][ch][t_cta] =
            ok_t ? *(const uint4*) (aq + (uint64_t) sIn[t_cta] * cols_b + ch * 16u) : make_uint4(0u, 0u, 0u, 0u);
      }
    }
#pragma unroll
    for (uint32_t k = 0u; k < kNSx; k++) {
      const uint32_t idx = tid + k * 256u;
      if (idx < (uint32_t) (BN * CH)) {
        const uint32_t t_cta = idx / (uint32_t) CH, ch = idx % (uint32_t) CH;
        const bool ok_t = full_n || (tok_cta + t_cta < cm);
        sh.k.sSx[0][ch][t_cta] = ok_t ? asx[(uint64_t) sIn[t_cta] * ng + ch] : 0.0f;
      }
    }
    __syncthreads();

    for (uint32_t st_i = 0u; st_i < n_stages; st_i++) {
      const int cur = (int) (st_i & 1u);
      const uint32_t g0 = st_i * (uint32_t) CH;

      W4A32 af_all[CH];
      float d0_all[CH], d1_all[CH];
      if (wp) {
        const uint8_t* sub0 = wp + (uint64_t) g0 * kSubTileBytes;
#pragma unroll
        for (uint32_t ch = 0u; ch < (uint32_t) CH; ch++) {
          const uint8_t* sub = sub0 + ch * kSubTileBytes;
          af_all[ch] = w4a4_load_a32(sub, g_row, q_col);
          d0_all[ch] = (float) (*(const _Float16*) (sub + 256u + sc_off0));
          d1_all[ch] = (float) (*(const _Float16*) (sub + 256u + sc_off0 + 8u));
        }
      }

      uint4 p_xv[kNVec];
      float p_sx[kNSx];
      if (st_i + 1u < n_stages) {
        const uint32_t ng0 = (st_i + 1u) * (uint32_t) CH;
#pragma unroll
        for (uint32_t k = 0u; k < kNVec; k++) {
          const uint32_t idx = tid + k * 256u;
          if (idx < (uint32_t) (BN * CH)) {
            const uint32_t t_cta = idx / (uint32_t) CH, ch = idx % (uint32_t) CH;
            const bool ok_t = full_n || (tok_cta + t_cta < cm);
            p_xv[k] = ok_t ? *(const uint4*) (aq + (uint64_t) sIn[t_cta] * cols_b + (ng0 + ch) * 16u)
                           : make_uint4(0u, 0u, 0u, 0u);
          }
        }
#pragma unroll
        for (uint32_t k = 0u; k < kNSx; k++) {
          const uint32_t idx = tid + k * 256u;
          if (idx < (uint32_t) (BN * CH)) {
            const uint32_t t_cta = idx / (uint32_t) CH, ch = idx % (uint32_t) CH;
            const bool ok_t = full_n || (tok_cta + t_cta < cm);
            p_sx[k] = ok_t ? asx[(uint64_t) sIn[t_cta] * ng + ng0 + ch] : 0.0f;
          }
        }
      }

      if (wp) {
#pragma unroll
        for (uint32_t ch = 0u; ch < (uint32_t) CH; ch++) {
          const W4A32 af = af_all[ch];
          const float d0 = d0_all[ch], d1 = d1_all[ch];
#pragma unroll
          for (int rn = 0; rn < RN; rn++) {
            const uint32_t tb0 = (uint32_t) rn * kTile;
            const uint32_t x_lo = ((const uint32_t*) &sh.k.sB[cur][ch][tb0 + g_row])[q_col];
            const uint32_t x_hi = ((const uint32_t*) &sh.k.sB[cur][ch][tb0 + 8u + g_row])[q_col];
            const osmos_i8 id = w4a4_mma_s8_k32(af, w4a4_unpack_b32(x_lo, x_hi));
            const float2 sx01 = *(const float2*) &sh.k.sSx[cur][ch][tb0 + 2u * q_col];
            const float2 sx23 = *(const float2*) &sh.k.sSx[cur][ch][tb0 + 8u + 2u * q_col];
            acc[rn][0] = sub_accum(acc[rn][0], d0, sx01.x, id[0]);
            acc[rn][1] = sub_accum(acc[rn][1], d0, sx01.y, id[1]);
            acc[rn][2] = sub_accum(acc[rn][2], d1, sx01.x, id[2]);
            acc[rn][3] = sub_accum(acc[rn][3], d1, sx01.y, id[3]);
            acc[rn][4] = sub_accum(acc[rn][4], d0, sx23.x, id[4]);
            acc[rn][5] = sub_accum(acc[rn][5], d0, sx23.y, id[5]);
            acc[rn][6] = sub_accum(acc[rn][6], d1, sx23.x, id[6]);
            acc[rn][7] = sub_accum(acc[rn][7], d1, sx23.y, id[7]);
          }
        }
      }

      if (st_i + 1u < n_stages) {
        const int nxt = cur ^ 1;
#pragma unroll
        for (uint32_t k = 0u; k < kNVec; k++) {
          const uint32_t idx = tid + k * 256u;
          if (idx < (uint32_t) (BN * CH)) sh.k.sB[nxt][idx % (uint32_t) CH][idx / (uint32_t) CH] = p_xv[k];
        }
#pragma unroll
        for (uint32_t k = 0u; k < kNSx; k++) {
          const uint32_t idx = tid + k * 256u;
          if (idx < (uint32_t) (BN * CH)) sh.k.sSx[nxt][idx % (uint32_t) CH][idx / (uint32_t) CH] = p_sx[k];
        }
        __syncthreads();
      }
    }
  }

  // Exact tail for non-(CH*32)-aligned cols (e.g., ff_exp = 1408, 896, 352)
  if (wp) {
    for (uint32_t g = n_stages * (uint32_t) CH; g < ng; g++) {
      const uint8_t* sub = wp + (uint64_t) g * kSubTileBytes;
      const W4A32 af = w4a4_load_a32(sub, g_row, q_col);
      const float d0 = (float) (*(const _Float16*) (sub + 256u + sc_off0));
      const float d1 = (float) (*(const _Float16*) (sub + 256u + sc_off0 + 8u));
#pragma unroll
      for (int rn = 0; rn < RN; rn++) {
        const uint32_t tb0 = (uint32_t) rn * kTile;
        const uint32_t tl = tb0 + g_row, th = tb0 + 8u + g_row;
        const uint32_t x_lo =
            (full_n || tok_cta + tl < cm) ? *(const uint32_t*) (aq + (uint64_t) sIn[tl] * cols_b + g * 16u + q_col * 4u) : 0u;
        const uint32_t x_hi =
            (full_n || tok_cta + th < cm) ? *(const uint32_t*) (aq + (uint64_t) sIn[th] * cols_b + g * 16u + q_col * 4u) : 0u;
        const osmos_i8 id = w4a4_mma_s8_k32(af, w4a4_unpack_b32(x_lo, x_hi));
        const uint32_t d0c = tb0 + 2u * q_col, d1c = d0c + 1u, d2c = tb0 + 8u + 2u * q_col, d3c = d2c + 1u;
        const float sx0 = (full_n || tok_cta + d0c < cm) ? asx[(uint64_t) sIn[d0c] * ng + g] : 0.0f;
        const float sx1 = (full_n || tok_cta + d1c < cm) ? asx[(uint64_t) sIn[d1c] * ng + g] : 0.0f;
        const float sx2 = (full_n || tok_cta + d2c < cm) ? asx[(uint64_t) sIn[d2c] * ng + g] : 0.0f;
        const float sx3 = (full_n || tok_cta + d3c < cm) ? asx[(uint64_t) sIn[d3c] * ng + g] : 0.0f;
        acc[rn][0] = sub_accum(acc[rn][0], d0, sx0, id[0]);
        acc[rn][1] = sub_accum(acc[rn][1], d0, sx1, id[1]);
        acc[rn][2] = sub_accum(acc[rn][2], d1, sx0, id[2]);
        acc[rn][3] = sub_accum(acc[rn][3], d1, sx1, id[3]);
        acc[rn][4] = sub_accum(acc[rn][4], d0, sx2, id[4]);
        acc[rn][5] = sub_accum(acc[rn][5], d0, sx3, id[5]);
        acc[rn][6] = sub_accum(acc[rn][6], d1, sx2, id[6]);
        acc[rn][7] = sub_accum(acc[rn][7], d1, sx3, id[7]);
      }
    }
  }

  const bool coal_ok = ((uintptr_t) y % 16u == 0u) && ((ys & 3u) == 0u);
  if (coal_ok) {
    const uint32_t cta_r0 = blockIdx.x * 8u * kTile;
    const uint32_t cta_tiles = (n_tiles - blockIdx.x * 8u) < 8u ? (n_tiles - blockIdx.x * 8u) : 8u;
    const uint32_t vec4_rows = (cta_tiles * kTile) >> 2;
    __syncthreads();
#pragma unroll
    for (int rn = 0; rn < RN; rn++) {
      const uint32_t t0 = tok_cta + (uint32_t) rn * kTile;
      if (t0 >= cm) break;
      if (wp) {
        const uint32_t wr0 = wave * 16u + g_row;
        sh.out[2u * q_col][wr0] = acc[rn][0];
        sh.out[2u * q_col + 1u][wr0] = acc[rn][1];
        sh.out[2u * q_col][wr0 + 8u] = acc[rn][2];
        sh.out[2u * q_col + 1u][wr0 + 8u] = acc[rn][3];
        sh.out[8u + 2u * q_col][wr0] = acc[rn][4];
        sh.out[8u + 2u * q_col + 1u][wr0] = acc[rn][5];
        sh.out[8u + 2u * q_col][wr0 + 8u] = acc[rn][6];
        sh.out[8u + 2u * q_col + 1u][wr0 + 8u] = acc[rn][7];
      }
      __syncthreads();
#pragma unroll
      for (uint32_t k = 0u; k < 2u; k++) {
        const uint32_t idx = tid + k * 256u;
        const uint32_t lt = idx >> 5, col4 = idx & 31u;
        const uint32_t ct = t0 + lt;
        if ((full_n || ct < cm) && col4 < vec4_rows)
          *(float4*) (y + (uint64_t) (base_row + ct) * ys + cta_r0 + col4 * 4u) = *(const float4*) &sh.out[lt][col4 * 4u];
      }
      __syncthreads();
    }
  } else if (wp) {
    const uint32_t r0 = tile * kTile;
#pragma unroll
    for (int rn = 0; rn < RN; rn++) {
      const uint32_t t0 = tok_cta + (uint32_t) rn * kTile;
      const uint32_t c0 = t0 + 2u * q_col, c1 = c0 + 1u, c2 = t0 + 8u + 2u * q_col, c3 = c2 + 1u;
      if (full_n || c0 < cm) {
        y[(uint64_t) (base_row + c0) * ys + r0 + g_row] = acc[rn][0];
        y[(uint64_t) (base_row + c0) * ys + r0 + g_row + 8u] = acc[rn][2];
      }
      if (full_n || c1 < cm) {
        y[(uint64_t) (base_row + c1) * ys + r0 + g_row] = acc[rn][1];
        y[(uint64_t) (base_row + c1) * ys + r0 + g_row + 8u] = acc[rn][3];
      }
      if (full_n || c2 < cm) {
        y[(uint64_t) (base_row + c2) * ys + r0 + g_row] = acc[rn][4];
        y[(uint64_t) (base_row + c2) * ys + r0 + g_row + 8u] = acc[rn][6];
      }
      if (full_n || c3 < cm) {
        y[(uint64_t) (base_row + c3) * ys + r0 + g_row] = acc[rn][5];
        y[(uint64_t) (base_row + c3) * ys + r0 + g_row + 8u] = acc[rn][7];
      }
    }
  }
}

// max_cnt in 2..16 fused routed-MoE gate+up+SwiGLU: 1 CTA = 32 output rows (4 warps: 2 gate + 2 up),
// zero K-loop barriers, 1-2 KB SMEM, CTA-uniform cm==1 tile_dot1, cm<=8 single-IMMA half-width, cm>8 full IMMA.
template <bool Allow16>
__global__ __launch_bounds__(128) void w4a4_group_gus_small_cuda(
    const void* const* __restrict__ wg, const void* const* __restrict__ wu, const int32_t* __restrict__ cnt,
    const int32_t* __restrict__ xrow, const int32_t* __restrict__ xin, uint32_t in_ng, uint32_t out_ng,
    const uint8_t* __restrict__ iaq, const float* __restrict__ iasx, float lim, const float* __restrict__ scale,
    uint8_t* __restrict__ oaq, float* __restrict__ oasx, int32_t hi) {
  const uint32_t m = blockIdx.y;
  const int32_t cm_i = cnt[m];
  if (cm_i <= 0 || cm_i > hi) return;
  const uint32_t cm = (uint32_t) cm_i;

  __shared__ float sh_buf[Allow16 ? 16 : 8][32];

  const uint32_t og = blockIdx.x, tid = threadIdx.x, wave = tid >> 5, lane = tid & 31u;
  const uint32_t is_up = wave >> 1, sub_t = wave & 1u;
  const uint32_t gtile = og * 2u + sub_t;
  const uint32_t base_row = (uint32_t) xrow[m];
  const uint32_t in_cols_b = in_ng * 16u, out_cols_b = out_ng * 16u;
  const uint8_t* wp = (const uint8_t*) (is_up ? wu[m] : wg[m]) + (uint64_t) gtile * in_ng * kSubTileBytes;
  const uint32_t col_base = og * kGroup;

  if (cm == 1u) {
    const uint32_t lr = lane & 15u, hf = lane >> 4;
    const uint32_t in_tok = xin ? (uint32_t) xin[base_row] : base_row;
    const float acc =
        tile_dot1(wp, in_ng, iaq + (uint64_t) in_tok * in_cols_b, iasx + (uint64_t) in_tok * in_ng, lr, hf);
    if (is_up && hf == 0u) sh_buf[0][sub_t * 16u + lr] = acc;
    __syncthreads();
    if (!is_up && hf == 0u) {
      const float sc = scale ? scale[base_row] : 1.0f;
      sh_buf[0][sub_t * 16u + lr] = swiglu_act(acc, sh_buf[0][sub_t * 16u + lr], lim, scale != nullptr, sc);
    }
    __syncthreads();
    if (wave == 0u) {
      const float v = rht32(sh_buf[0][lane], lane, col_base);
      float sx = 0.0f;
      quant_pack_wave_i4(v, lane, false, (uint32_t*) (oaq + (uint64_t) base_row * out_cols_b + og * 16u), sx);
      if (lane == 0u) oasx[(uint64_t) base_row * out_ng + og] = sx;
    }
    return;
  }

  const uint32_t g_row = lane >> 2, q_col = lane & 3u;
  const uint32_t sc_off0 = ((g_row & 1u) * 8u + (g_row >> 1)) * 2u;
  const uint32_t r0 = sub_t * 16u + g_row;
  const bool has_sc = scale != nullptr;
  const bool ok_lo = g_row < cm;
  const uint32_t in_lo = ok_lo ? (xin ? (uint32_t) xin[base_row + g_row] : (base_row + g_row)) : 0u;
  const uint8_t* aq_lo = ok_lo ? (iaq + (uint64_t) in_lo * in_cols_b + q_col * 4u) : nullptr;
  const uint32_t dt0 = 2u * q_col, dt1 = dt0 + 1u;
  const bool ok0 = dt0 < cm, ok1 = dt1 < cm;
  const uint32_t in_d0 = ok0 ? (xin ? (uint32_t) xin[base_row + dt0] : (base_row + dt0)) : 0u;
  const uint32_t in_d1 = ok1 ? (xin ? (uint32_t) xin[base_row + dt1] : (base_row + dt1)) : 0u;
  const float* sx_d0 = ok0 ? (iasx + (uint64_t) in_d0 * in_ng) : nullptr;
  const float* sx_d1 = ok1 ? (iasx + (uint64_t) in_d1 * in_ng) : nullptr;

  if (!Allow16 || cm <= 8u) {
    float acc[4] = {};
    uint32_t g = 0u;
    for (; g + 2u <= in_ng; g += 2u) {
      const uint8_t* sub0 = wp + (uint64_t) g * kSubTileBytes;
      const uint8_t* sub1 = sub0 + kSubTileBytes;
      const W4A32 af0 = w4a4_load_a32(sub0, g_row, q_col);
      const W4A32 af1 = w4a4_load_a32(sub1, g_row, q_col);
      const float d00 = (float) (*(const _Float16*) (sub0 + 256u + sc_off0));
      const float d01 = (float) (*(const _Float16*) (sub0 + 256u + sc_off0 + 8u));
      const float d10 = (float) (*(const _Float16*) (sub1 + 256u + sc_off0));
      const float d11 = (float) (*(const _Float16*) (sub1 + 256u + sc_off0 + 8u));
      const uint32_t x0_lo = ok_lo ? *(const uint32_t*) (aq_lo + g * 16u) : 0u;
      const uint32_t x1_lo = ok_lo ? *(const uint32_t*) (aq_lo + (g + 1u) * 16u) : 0u;
      const osmos_i4 id0 = w4a4_mma_s8_k32_n8(af0, w4a4_unpack_b32_n8(x0_lo));
      const float sx00 = ok0 ? sx_d0[g] : 0.0f;
      const float sx01 = ok1 ? sx_d1[g] : 0.0f;
      acc[0] = sub_accum(acc[0], d00, sx00, id0[0]);
      acc[1] = sub_accum(acc[1], d00, sx01, id0[1]);
      acc[2] = sub_accum(acc[2], d01, sx00, id0[2]);
      acc[3] = sub_accum(acc[3], d01, sx01, id0[3]);
      const osmos_i4 id1 = w4a4_mma_s8_k32_n8(af1, w4a4_unpack_b32_n8(x1_lo));
      const float sx10 = ok0 ? sx_d0[g + 1u] : 0.0f;
      const float sx11 = ok1 ? sx_d1[g + 1u] : 0.0f;
      acc[0] = sub_accum(acc[0], d10, sx10, id1[0]);
      acc[1] = sub_accum(acc[1], d10, sx11, id1[1]);
      acc[2] = sub_accum(acc[2], d11, sx10, id1[2]);
      acc[3] = sub_accum(acc[3], d11, sx11, id1[3]);
    }
    if (g < in_ng) {
      const uint8_t* sub = wp + (uint64_t) g * kSubTileBytes;
      const W4A32 af = w4a4_load_a32(sub, g_row, q_col);
      const float d0 = (float) (*(const _Float16*) (sub + 256u + sc_off0));
      const float d1 = (float) (*(const _Float16*) (sub + 256u + sc_off0 + 8u));
      const uint32_t x_lo = ok_lo ? *(const uint32_t*) (aq_lo + g * 16u) : 0u;
      const osmos_i4 id = w4a4_mma_s8_k32_n8(af, w4a4_unpack_b32_n8(x_lo));
      const float sx0 = ok0 ? sx_d0[g] : 0.0f;
      const float sx1 = ok1 ? sx_d1[g] : 0.0f;
      acc[0] = sub_accum(acc[0], d0, sx0, id[0]);
      acc[1] = sub_accum(acc[1], d0, sx1, id[1]);
      acc[2] = sub_accum(acc[2], d1, sx0, id[2]);
      acc[3] = sub_accum(acc[3], d1, sx1, id[3]);
    }
    if (is_up) {
      if (ok0) sh_buf[dt0][r0] = acc[0], sh_buf[dt0][r0 + 8u] = acc[2];
      if (ok1) sh_buf[dt1][r0] = acc[1], sh_buf[dt1][r0 + 8u] = acc[3];
    }
    __syncthreads();
    if (!is_up) {
      if (ok0) {
        const float sc0 = has_sc ? scale[base_row + dt0] : 1.0f;
        sh_buf[dt0][r0] = swiglu_act(acc[0], sh_buf[dt0][r0], lim, has_sc, sc0);
        sh_buf[dt0][r0 + 8u] = swiglu_act(acc[2], sh_buf[dt0][r0 + 8u], lim, has_sc, sc0);
      }
      if (ok1) {
        const float sc1 = has_sc ? scale[base_row + dt1] : 1.0f;
        sh_buf[dt1][r0] = swiglu_act(acc[1], sh_buf[dt1][r0], lim, has_sc, sc1);
        sh_buf[dt1][r0 + 8u] = swiglu_act(acc[3], sh_buf[dt1][r0 + 8u], lim, has_sc, sc1);
      }
    }
    __syncthreads();
    for (uint32_t lt = wave; lt < cm; lt += 4u) {
      const uint32_t gt = base_row + lt;
      const float v = rht32(sh_buf[lt][lane], lane, col_base);
      float sx = 0.0f;
      quant_pack_wave_i4(v, lane, false, (uint32_t*) (oaq + (uint64_t) gt * out_cols_b + og * 16u), sx);
      if (lane == 0u) oasx[(uint64_t) gt * out_ng + og] = sx;
    }
    return;
  }

  if constexpr (Allow16) {
    const uint32_t t_hi = 8u + g_row;
    const bool ok_hi = t_hi < cm;
    const uint32_t in_hi = ok_hi ? (xin ? (uint32_t) xin[base_row + t_hi] : (base_row + t_hi)) : 0u;
    const uint8_t* aq_hi = ok_hi ? (iaq + (uint64_t) in_hi * in_cols_b + q_col * 4u) : nullptr;
    const uint32_t dt2 = 8u + dt0, dt3 = dt2 + 1u;
    const bool ok2 = dt2 < cm, ok3 = dt3 < cm;
    const uint32_t in_d2 = ok2 ? (xin ? (uint32_t) xin[base_row + dt2] : (base_row + dt2)) : 0u;
    const uint32_t in_d3 = ok3 ? (xin ? (uint32_t) xin[base_row + dt3] : (base_row + dt3)) : 0u;
    const float* sx_d2 = ok2 ? (iasx + (uint64_t) in_d2 * in_ng) : nullptr;
    const float* sx_d3 = ok3 ? (iasx + (uint64_t) in_d3 * in_ng) : nullptr;

    osmos_f8 acc = {};
    uint32_t g = 0u;
    for (; g + 2u <= in_ng; g += 2u) {
      const uint8_t* sub0 = wp + (uint64_t) g * kSubTileBytes;
      const uint8_t* sub1 = sub0 + kSubTileBytes;
      const W4A32 af0 = w4a4_load_a32(sub0, g_row, q_col);
      const W4A32 af1 = w4a4_load_a32(sub1, g_row, q_col);
      const float d00 = (float) (*(const _Float16*) (sub0 + 256u + sc_off0));
      const float d01 = (float) (*(const _Float16*) (sub0 + 256u + sc_off0 + 8u));
      const float d10 = (float) (*(const _Float16*) (sub1 + 256u + sc_off0));
      const float d11 = (float) (*(const _Float16*) (sub1 + 256u + sc_off0 + 8u));
      const uint32_t x0_lo = ok_lo ? *(const uint32_t*) (aq_lo + g * 16u) : 0u;
      const uint32_t x0_hi = ok_hi ? *(const uint32_t*) (aq_hi + g * 16u) : 0u;
      const uint32_t x1_lo = ok_lo ? *(const uint32_t*) (aq_lo + (g + 1u) * 16u) : 0u;
      const uint32_t x1_hi = ok_hi ? *(const uint32_t*) (aq_hi + (g + 1u) * 16u) : 0u;
      const osmos_i8 id0 = w4a4_mma_s8_k32(af0, w4a4_unpack_b32(x0_lo, x0_hi));
      const float sx00 = ok0 ? sx_d0[g] : 0.0f;
      const float sx01 = ok1 ? sx_d1[g] : 0.0f;
      const float sx02 = ok2 ? sx_d2[g] : 0.0f;
      const float sx03 = ok3 ? sx_d3[g] : 0.0f;
      acc[0] = sub_accum(acc[0], d00, sx00, id0[0]);
      acc[1] = sub_accum(acc[1], d00, sx01, id0[1]);
      acc[2] = sub_accum(acc[2], d01, sx00, id0[2]);
      acc[3] = sub_accum(acc[3], d01, sx01, id0[3]);
      acc[4] = sub_accum(acc[4], d00, sx02, id0[4]);
      acc[5] = sub_accum(acc[5], d00, sx03, id0[5]);
      acc[6] = sub_accum(acc[6], d01, sx02, id0[6]);
      acc[7] = sub_accum(acc[7], d01, sx03, id0[7]);
      const osmos_i8 id1 = w4a4_mma_s8_k32(af1, w4a4_unpack_b32(x1_lo, x1_hi));
      const float sx10 = ok0 ? sx_d0[g + 1u] : 0.0f;
      const float sx11 = ok1 ? sx_d1[g + 1u] : 0.0f;
      const float sx12 = ok2 ? sx_d2[g + 1u] : 0.0f;
      const float sx13 = ok3 ? sx_d3[g + 1u] : 0.0f;
      acc[0] = sub_accum(acc[0], d10, sx10, id1[0]);
      acc[1] = sub_accum(acc[1], d10, sx11, id1[1]);
      acc[2] = sub_accum(acc[2], d11, sx10, id1[2]);
      acc[3] = sub_accum(acc[3], d11, sx11, id1[3]);
      acc[4] = sub_accum(acc[4], d10, sx12, id1[4]);
      acc[5] = sub_accum(acc[5], d10, sx13, id1[5]);
      acc[6] = sub_accum(acc[6], d11, sx12, id1[6]);
      acc[7] = sub_accum(acc[7], d11, sx13, id1[7]);
    }
    if (g < in_ng) {
      const uint8_t* sub = wp + (uint64_t) g * kSubTileBytes;
      const W4A32 af = w4a4_load_a32(sub, g_row, q_col);
      const float d0 = (float) (*(const _Float16*) (sub + 256u + sc_off0));
      const float d1 = (float) (*(const _Float16*) (sub + 256u + sc_off0 + 8u));
      const uint32_t x_lo = ok_lo ? *(const uint32_t*) (aq_lo + g * 16u) : 0u;
      const uint32_t x_hi = ok_hi ? *(const uint32_t*) (aq_hi + g * 16u) : 0u;
      const osmos_i8 id = w4a4_mma_s8_k32(af, w4a4_unpack_b32(x_lo, x_hi));
      const float sx0 = ok0 ? sx_d0[g] : 0.0f;
      const float sx1 = ok1 ? sx_d1[g] : 0.0f;
      const float sx2 = ok2 ? sx_d2[g] : 0.0f;
      const float sx3 = ok3 ? sx_d3[g] : 0.0f;
      acc[0] = sub_accum(acc[0], d0, sx0, id[0]);
      acc[1] = sub_accum(acc[1], d0, sx1, id[1]);
      acc[2] = sub_accum(acc[2], d1, sx0, id[2]);
      acc[3] = sub_accum(acc[3], d1, sx1, id[3]);
      acc[4] = sub_accum(acc[4], d0, sx2, id[4]);
      acc[5] = sub_accum(acc[5], d0, sx3, id[5]);
      acc[6] = sub_accum(acc[6], d1, sx2, id[6]);
      acc[7] = sub_accum(acc[7], d1, sx3, id[7]);
    }
    if (is_up) {
      if (ok0) sh_buf[dt0][r0] = acc[0], sh_buf[dt0][r0 + 8u] = acc[2];
      if (ok1) sh_buf[dt1][r0] = acc[1], sh_buf[dt1][r0 + 8u] = acc[3];
      if (ok2) sh_buf[dt2][r0] = acc[4], sh_buf[dt2][r0 + 8u] = acc[6];
      if (ok3) sh_buf[dt3][r0] = acc[5], sh_buf[dt3][r0 + 8u] = acc[7];
    }
    __syncthreads();
    if (!is_up) {
      if (ok0) {
        const float sc0 = has_sc ? scale[base_row + dt0] : 1.0f;
        sh_buf[dt0][r0] = swiglu_act(acc[0], sh_buf[dt0][r0], lim, has_sc, sc0);
        sh_buf[dt0][r0 + 8u] = swiglu_act(acc[2], sh_buf[dt0][r0 + 8u], lim, has_sc, sc0);
      }
      if (ok1) {
        const float sc1 = has_sc ? scale[base_row + dt1] : 1.0f;
        sh_buf[dt1][r0] = swiglu_act(acc[1], sh_buf[dt1][r0], lim, has_sc, sc1);
        sh_buf[dt1][r0 + 8u] = swiglu_act(acc[3], sh_buf[dt1][r0 + 8u], lim, has_sc, sc1);
      }
      if (ok2) {
        const float sc2 = has_sc ? scale[base_row + dt2] : 1.0f;
        sh_buf[dt2][r0] = swiglu_act(acc[4], sh_buf[dt2][r0], lim, has_sc, sc2);
        sh_buf[dt2][r0 + 8u] = swiglu_act(acc[6], sh_buf[dt2][r0 + 8u], lim, has_sc, sc2);
      }
      if (ok3) {
        const float sc3 = has_sc ? scale[base_row + dt3] : 1.0f;
        sh_buf[dt3][r0] = swiglu_act(acc[5], sh_buf[dt3][r0], lim, has_sc, sc3);
        sh_buf[dt3][r0 + 8u] = swiglu_act(acc[7], sh_buf[dt3][r0 + 8u], lim, has_sc, sc3);
      }
    }
    __syncthreads();
    for (uint32_t lt = wave; lt < cm; lt += 4u) {
      const uint32_t gt = base_row + lt;
      const float v = rht32(sh_buf[lt][lane], lane, col_base);
      float sx = 0.0f;
      quant_pack_wave_i4(v, lane, false, (uint32_t*) (oaq + (uint64_t) gt * out_cols_b + og * 16u), sx);
      if (lane == 0u) oasx[(uint64_t) gt * out_ng + og] = sx;
    }
  }
}

// 1-pass Split-Wave MoE Gate+Up+SwiGLU prefill (waves 0..3 gate, waves 4..7 up -> 64 output rows = 2 RHT32 groups/CTA,
// double-buffered sB + float2 sSx + sIn gather, STACK:0, native IMMA.16832.S8.S8, 0-ULP bit-exact).
template <int RN, int CH>
__global__ __launch_bounds__(256) void w4a4_group_gus_blds_cuda(
    const void* const* __restrict__ wg, const void* const* __restrict__ wu, const int32_t* __restrict__ cnt,
    const int32_t* __restrict__ xrow, const int32_t* __restrict__ xin, uint32_t in_ng, uint32_t out_ng,
    const uint8_t* __restrict__ iaq, const float* __restrict__ iasx, float lim, const float* __restrict__ scale,
    uint8_t* __restrict__ oaq, float* __restrict__ oasx, int32_t lo, int32_t hi) {
  constexpr int BN = RN * 16;
  constexpr uint32_t kNVec = (uint32_t) (BN * CH + 255u) / 256u;
  constexpr uint32_t kNSx = (uint32_t) (BN * CH + 255u) / 256u;

  const uint32_t m = blockIdx.z;
  const int32_t cm_i = cnt[m];
  const uint32_t tok_cta = blockIdx.y * (uint32_t) BN;
  if (cm_i < lo || cm_i > hi || tok_cta >= (uint32_t) cm_i) return;
  const uint32_t cm = (uint32_t) cm_i;

  __shared__ union {
    struct {
      uint4 sB[2][CH][BN + 1];
      float sSx[2][CH][BN + 2];
    } k;
    float buf[16][64];
  } sh;
  __shared__ uint32_t sIn[BN];

  const uint32_t tid = threadIdx.x, wave = tid >> 5, lane = tid & 31u;
  const uint32_t g_row = lane >> 2, q_col = lane & 3u;
  const uint32_t is_up = wave >> 2, local_w = wave & 3u;
  const uint32_t gtile = blockIdx.x * 4u + local_w;
  const uint32_t n_tiles = out_ng * 2u;
  const uint32_t base_row = (uint32_t) xrow[m];
  const uint32_t in_cols_b = in_ng * 16u, out_cols_b = out_ng * 16u;
  const bool full_n = tok_cta + (uint32_t) BN <= cm;
  const uint8_t* wp =
      (gtile < n_tiles) ? ((const uint8_t*) (is_up ? wu[m] : wg[m]) + (uint64_t) gtile * in_ng * kSubTileBytes) : nullptr;
  const uint32_t sc_off0 = ((g_row & 1u) * 8u + (g_row >> 1)) * 2u;

  if (tid < (uint32_t) BN) {
    const uint32_t lt = tok_cta + tid;
    sIn[tid] = (lt < cm) ? (xin ? (uint32_t) xin[base_row + lt] : (base_row + lt)) : 0u;
  }
  __syncthreads();

  osmos_f8 acc[RN] = {};
  const uint32_t n_stages = in_ng / (uint32_t) CH;

  if (n_stages > 0u) {
#pragma unroll
    for (uint32_t k = 0u; k < kNVec; k++) {
      const uint32_t idx = tid + k * 256u;
      if (idx < (uint32_t) (BN * CH)) {
        const uint32_t t_cta = idx / (uint32_t) CH, ch = idx % (uint32_t) CH;
        const bool ok_t = full_n || (tok_cta + t_cta < cm);
        sh.k.sB[0][ch][t_cta] =
            ok_t ? *(const uint4*) (iaq + (uint64_t) sIn[t_cta] * in_cols_b + ch * 16u) : make_uint4(0u, 0u, 0u, 0u);
      }
    }
#pragma unroll
    for (uint32_t k = 0u; k < kNSx; k++) {
      const uint32_t idx = tid + k * 256u;
      if (idx < (uint32_t) (BN * CH)) {
        const uint32_t t_cta = idx / (uint32_t) CH, ch = idx % (uint32_t) CH;
        const bool ok_t = full_n || (tok_cta + t_cta < cm);
        sh.k.sSx[0][ch][t_cta] = ok_t ? iasx[(uint64_t) sIn[t_cta] * in_ng + ch] : 0.0f;
      }
    }
    __syncthreads();

    for (uint32_t st_i = 0u; st_i < n_stages; st_i++) {
      const int cur = (int) (st_i & 1u);
      const uint32_t g0 = st_i * (uint32_t) CH;

      W4A32 af_all[CH];
      float d0_all[CH], d1_all[CH];
      if (wp) {
        const uint8_t* sub0 = wp + (uint64_t) g0 * kSubTileBytes;
#pragma unroll
        for (uint32_t ch = 0u; ch < (uint32_t) CH; ch++) {
          const uint8_t* sub = sub0 + ch * kSubTileBytes;
          af_all[ch] = w4a4_load_a32(sub, g_row, q_col);
          d0_all[ch] = (float) (*(const _Float16*) (sub + 256u + sc_off0));
          d1_all[ch] = (float) (*(const _Float16*) (sub + 256u + sc_off0 + 8u));
        }
      }

      uint4 p_xv[kNVec];
      float p_sx[kNSx];
      if (st_i + 1u < n_stages) {
        const uint32_t ng0 = (st_i + 1u) * (uint32_t) CH;
#pragma unroll
        for (uint32_t k = 0u; k < kNVec; k++) {
          const uint32_t idx = tid + k * 256u;
          if (idx < (uint32_t) (BN * CH)) {
            const uint32_t t_cta = idx / (uint32_t) CH, ch = idx % (uint32_t) CH;
            const bool ok_t = full_n || (tok_cta + t_cta < cm);
            p_xv[k] = ok_t ? *(const uint4*) (iaq + (uint64_t) sIn[t_cta] * in_cols_b + (ng0 + ch) * 16u)
                           : make_uint4(0u, 0u, 0u, 0u);
          }
        }
#pragma unroll
        for (uint32_t k = 0u; k < kNSx; k++) {
          const uint32_t idx = tid + k * 256u;
          if (idx < (uint32_t) (BN * CH)) {
            const uint32_t t_cta = idx / (uint32_t) CH, ch = idx % (uint32_t) CH;
            const bool ok_t = full_n || (tok_cta + t_cta < cm);
            p_sx[k] = ok_t ? iasx[(uint64_t) sIn[t_cta] * in_ng + ng0 + ch] : 0.0f;
          }
        }
      }

      if (wp) {
#pragma unroll
        for (uint32_t ch = 0u; ch < (uint32_t) CH; ch++) {
          const W4A32 af = af_all[ch];
          const float d0 = d0_all[ch], d1 = d1_all[ch];
#pragma unroll
          for (int rn = 0; rn < RN; rn++) {
            const uint32_t tb0 = (uint32_t) rn * kTile;
            const uint32_t x_lo = ((const uint32_t*) &sh.k.sB[cur][ch][tb0 + g_row])[q_col];
            const uint32_t x_hi = ((const uint32_t*) &sh.k.sB[cur][ch][tb0 + 8u + g_row])[q_col];
            const osmos_i8 id = w4a4_mma_s8_k32(af, w4a4_unpack_b32(x_lo, x_hi));
            const float2 sx01 = *(const float2*) &sh.k.sSx[cur][ch][tb0 + 2u * q_col];
            const float2 sx23 = *(const float2*) &sh.k.sSx[cur][ch][tb0 + 8u + 2u * q_col];
            acc[rn][0] = sub_accum(acc[rn][0], d0, sx01.x, id[0]);
            acc[rn][1] = sub_accum(acc[rn][1], d0, sx01.y, id[1]);
            acc[rn][2] = sub_accum(acc[rn][2], d1, sx01.x, id[2]);
            acc[rn][3] = sub_accum(acc[rn][3], d1, sx01.y, id[3]);
            acc[rn][4] = sub_accum(acc[rn][4], d0, sx23.x, id[4]);
            acc[rn][5] = sub_accum(acc[rn][5], d0, sx23.y, id[5]);
            acc[rn][6] = sub_accum(acc[rn][6], d1, sx23.x, id[6]);
            acc[rn][7] = sub_accum(acc[rn][7], d1, sx23.y, id[7]);
          }
        }
      }

      if (st_i + 1u < n_stages) {
        const int nxt = cur ^ 1;
#pragma unroll
        for (uint32_t k = 0u; k < kNVec; k++) {
          const uint32_t idx = tid + k * 256u;
          if (idx < (uint32_t) (BN * CH)) sh.k.sB[nxt][idx % (uint32_t) CH][idx / (uint32_t) CH] = p_xv[k];
        }
#pragma unroll
        for (uint32_t k = 0u; k < kNSx; k++) {
          const uint32_t idx = tid + k * 256u;
          if (idx < (uint32_t) (BN * CH)) sh.k.sSx[nxt][idx % (uint32_t) CH][idx / (uint32_t) CH] = p_sx[k];
        }
        __syncthreads();
      }
    }
  }

  // Exact tail for non-(CH*32)-aligned cols
  if (wp) {
    for (uint32_t g = n_stages * (uint32_t) CH; g < in_ng; g++) {
      const uint8_t* sub = wp + (uint64_t) g * kSubTileBytes;
      const W4A32 af = w4a4_load_a32(sub, g_row, q_col);
      const float d0 = (float) (*(const _Float16*) (sub + 256u + sc_off0));
      const float d1 = (float) (*(const _Float16*) (sub + 256u + sc_off0 + 8u));
#pragma unroll
      for (int rn = 0; rn < RN; rn++) {
        const uint32_t tb0 = (uint32_t) rn * kTile;
        const uint32_t tl = tb0 + g_row, th = tb0 + 8u + g_row;
        const uint32_t x_lo =
            (full_n || tok_cta + tl < cm) ? *(const uint32_t*) (iaq + (uint64_t) sIn[tl] * in_cols_b + g * 16u + q_col * 4u) : 0u;
        const uint32_t x_hi =
            (full_n || tok_cta + th < cm) ? *(const uint32_t*) (iaq + (uint64_t) sIn[th] * in_cols_b + g * 16u + q_col * 4u) : 0u;
        const osmos_i8 id = w4a4_mma_s8_k32(af, w4a4_unpack_b32(x_lo, x_hi));
        const uint32_t d0c = tb0 + 2u * q_col, d1c = d0c + 1u, d2c = tb0 + 8u + 2u * q_col, d3c = d2c + 1u;
        const float sx0 = (full_n || tok_cta + d0c < cm) ? iasx[(uint64_t) sIn[d0c] * in_ng + g] : 0.0f;
        const float sx1 = (full_n || tok_cta + d1c < cm) ? iasx[(uint64_t) sIn[d1c] * in_ng + g] : 0.0f;
        const float sx2 = (full_n || tok_cta + d2c < cm) ? iasx[(uint64_t) sIn[d2c] * in_ng + g] : 0.0f;
        const float sx3 = (full_n || tok_cta + d3c < cm) ? iasx[(uint64_t) sIn[d3c] * in_ng + g] : 0.0f;
        acc[rn][0] = sub_accum(acc[rn][0], d0, sx0, id[0]);
        acc[rn][1] = sub_accum(acc[rn][1], d0, sx1, id[1]);
        acc[rn][2] = sub_accum(acc[rn][2], d1, sx0, id[2]);
        acc[rn][3] = sub_accum(acc[rn][3], d1, sx1, id[3]);
        acc[rn][4] = sub_accum(acc[rn][4], d0, sx2, id[4]);
        acc[rn][5] = sub_accum(acc[rn][5], d0, sx3, id[5]);
        acc[rn][6] = sub_accum(acc[rn][6], d1, sx2, id[6]);
        acc[rn][7] = sub_accum(acc[rn][7], d1, sx3, id[7]);
      }
    }
  }

  __syncthreads();
  const bool has_sc = scale != nullptr;
#pragma unroll
  for (int rn = 0; rn < RN; rn++) {
    const uint32_t t0 = tok_cta + (uint32_t) rn * kTile;
    if (t0 >= cm) break;
    const uint32_t wr0 = local_w * 16u + g_row;
    const uint32_t lt0 = 2u * q_col, lt1 = lt0 + 1u, lt2 = 8u + lt0, lt3 = lt2 + 1u;
    if (is_up && wp) {
      sh.buf[lt0][wr0] = acc[rn][0];
      sh.buf[lt1][wr0] = acc[rn][1];
      sh.buf[lt0][wr0 + 8u] = acc[rn][2];
      sh.buf[lt1][wr0 + 8u] = acc[rn][3];
      sh.buf[lt2][wr0] = acc[rn][4];
      sh.buf[lt3][wr0] = acc[rn][5];
      sh.buf[lt2][wr0 + 8u] = acc[rn][6];
      sh.buf[lt3][wr0 + 8u] = acc[rn][7];
    }
    __syncthreads();
    if (!is_up && wp) {
      const float sc0 = (has_sc && (full_n || t0 + lt0 < cm)) ? scale[base_row + t0 + lt0] : 1.0f;
      const float sc1 = (has_sc && (full_n || t0 + lt1 < cm)) ? scale[base_row + t0 + lt1] : 1.0f;
      const float sc2 = (has_sc && (full_n || t0 + lt2 < cm)) ? scale[base_row + t0 + lt2] : 1.0f;
      const float sc3 = (has_sc && (full_n || t0 + lt3 < cm)) ? scale[base_row + t0 + lt3] : 1.0f;
      sh.buf[lt0][wr0] = swiglu_act(acc[rn][0], sh.buf[lt0][wr0], lim, has_sc, sc0);
      sh.buf[lt1][wr0] = swiglu_act(acc[rn][1], sh.buf[lt1][wr0], lim, has_sc, sc1);
      sh.buf[lt0][wr0 + 8u] = swiglu_act(acc[rn][2], sh.buf[lt0][wr0 + 8u], lim, has_sc, sc0);
      sh.buf[lt1][wr0 + 8u] = swiglu_act(acc[rn][3], sh.buf[lt1][wr0 + 8u], lim, has_sc, sc1);
      sh.buf[lt2][wr0] = swiglu_act(acc[rn][4], sh.buf[lt2][wr0], lim, has_sc, sc2);
      sh.buf[lt3][wr0] = swiglu_act(acc[rn][5], sh.buf[lt3][wr0], lim, has_sc, sc3);
      sh.buf[lt2][wr0 + 8u] = swiglu_act(acc[rn][6], sh.buf[lt2][wr0 + 8u], lim, has_sc, sc2);
      sh.buf[lt3][wr0 + 8u] = swiglu_act(acc[rn][7], sh.buf[lt3][wr0 + 8u], lim, has_sc, sc3);
    }
    __syncthreads();
#pragma unroll
    for (uint32_t tp = 0u; tp < 2u; tp++) {
      const uint32_t lt = tp * 8u + wave;
      const uint32_t ct = t0 + lt;
      if (full_n || ct < cm) {
        const uint32_t gt = base_row + ct;
#pragma unroll
        for (uint32_t gi = 0u; gi < 2u; gi++) {
          const uint32_t og = blockIdx.x * 2u + gi;
          if (og < out_ng) {
            const float v = rht32(sh.buf[lt][gi * 32u + lane], lane, og * kGroup);
            float sx = 0.0f;
            quant_pack_wave_i4(v, lane, false, (uint32_t*) (oaq + (uint64_t) gt * out_cols_b + og * 16u), sx);
            if (lane == 0u) oasx[(uint64_t) gt * out_ng + og] = sx;
          }
        }
      }
    }
    __syncthreads();
  }
}
#endif  // defined(__CUDACC__)

}  // namespace

extern "C" {

bool w4a4_route(const int32_t* idx, const float* wtok, uint32_t n_tok, uint32_t k, uint32_t n_exp, uint32_t chunk,
                const void* const* tab, const float* scale_tab, int32_t* gidx, int32_t* sidx, float* wsel, float* su,
                float* a, int32_t* cnt, int32_t* xrow, const void** wptr, int32_t* fault, uint32_t* picks,
                void* stream) {
  if (!idx || !n_tok || !k || k > W4A4_ROUTE_MAX_K || !n_exp || n_exp > W4A4_ROUTE_MAX_EXPERTS || k > n_exp ||
      !chunk || chunk > W4A4_GROUP_CHUNK || (uint64_t) n_tok * k > 0xffffffffu || !tab || !gidx || !sidx || !cnt ||
      !xrow || !wptr || !fault)
    return false;
  if (scale_tab && (!wtok || !wsel || !su || !a)) return false;
  if (!scale_tab && wsel && !wtok) return false;
  const uint32_t max_ent = w4a4_route_max_entries(n_tok * k, n_exp, chunk);
  if (!max_ent || max_ent > 65535u) return false;
  if (n_tok == 1u && k <= 32u) {
    w4a4_route_one_kernel<<<1, 32, 0, st(stream)>>>(idx, wtok, k, n_exp, tab, scale_tab, gidx, sidx, wsel, su, a, cnt,
                                                    xrow, wptr, fault, picks);
    return ok();
  }
  w4a4_route_kernel<<<1, 1024, 0, st(stream)>>>(idx, wtok, n_tok, k, n_exp, chunk, max_ent, tab, scale_tab, gidx, sidx,
                                                wsel, su, a, cnt, xrow, wptr, fault, picks);
  return ok();
}

bool w4a4_route_scored_quant(const float* logits, const float* bias, uint32_t n_tok, uint32_t k, uint32_t n_exp,
                             float scale, int score_kind, uint32_t chunk, const void* const* tab, int32_t* idx_out,
                             float* wtok_out, int32_t* gidx, int32_t* sidx, float* wsel, int32_t* cnt, int32_t* xrow,
                             const void** wptr, int32_t* fault, uint32_t* picks, const float* x, uint32_t cols,
                             const W4a4Act* x_act, void* stream) {
  if (!logits || !bias || !n_tok || !k || k > OPS_MAX_TOPK || k > W4A4_ROUTE_MAX_K || !n_exp ||
      n_exp > OPS_MAX_EXPERTS || n_exp > W4A4_ROUTE_SCORED_MAX_EXPERTS || k > n_exp || !std::isfinite(scale) || !chunk ||
      chunk > W4A4_GROUP_CHUNK || (uint64_t) n_tok * k > 0xffffffffu || !tab ||
      ((uint64_t) n_tok * k > W4A4_ROUTE_MAX_EXPERTS && (!idx_out || !wtok_out)) || !gidx || !sidx || !cnt || !xrow ||
      !wptr || !fault)
    return false;
  if (x && (!cols || (cols % kGroup) || !x_act || !x_act->q || !x_act->sx || !a16(x_act->q) || x_act->cols != cols ||
            n_tok > x_act->cap_rows))
    return false;
  const uint32_t max_ent = w4a4_route_max_entries(n_tok * k, n_exp, chunk);
  if (!max_ent || max_ent > 65535u) return false;
  const uint64_t total_g = x ? (uint64_t) n_tok * (cols / kGroup) : 0ull;
  const uint64_t q_ctas = (total_g + 31ull) / 32ull;
  if (1ull + q_ctas > 0xffffffffull) return false;
  const uint32_t gx = (uint32_t) (1ull + q_ctas);
  uint8_t* xq = x ? x_act->q : nullptr;
  float* xsx = x ? x_act->sx : nullptr;
  if (score_kind == OPS_SCORE_SIGMOID)
    return launch_w4a4_route_scored<OPS_SCORE_SIGMOID>(logits, bias, n_tok, k, n_exp, scale, chunk, max_ent, tab,
                                                       idx_out, wtok_out, gidx, sidx, wsel, cnt, xrow, wptr, fault,
                                                       picks, x, cols, xq, xsx, gx, st(stream));
  if (score_kind == OPS_SCORE_SIGMOID_LOGIT_BIAS)
    return launch_w4a4_route_scored<OPS_SCORE_SIGMOID_LOGIT_BIAS>(logits, bias, n_tok, k, n_exp, scale, chunk, max_ent,
                                                                  tab, idx_out, wtok_out, gidx, sidx, wsel, cnt, xrow,
                                                                  wptr, fault, picks, x, cols, xq, xsx, gx, st(stream));
  if (score_kind == OPS_SCORE_SQRT_SOFTPLUS)
    return launch_w4a4_route_scored<OPS_SCORE_SQRT_SOFTPLUS>(logits, bias, n_tok, k, n_exp, scale, chunk, max_ent, tab,
                                                             idx_out, wtok_out, gidx, sidx, wsel, cnt, xrow, wptr,
                                                             fault, picks, x, cols, xq, xsx, gx, st(stream));
  return false;
}

bool w4a4_route_softmax_quant(const float* logits, uint32_t n_tok, uint32_t k, uint32_t n_exp, uint32_t chunk,
                              const void* const* tab, int32_t* idx_out, float* wtok_out, int32_t* gidx, int32_t* sidx,
                              int32_t* cnt, int32_t* xrow, const void** wptr, int32_t* fault, const float* x,
                              uint32_t cols, const W4a4Act* x_act, void* stream) {
  if (!logits || !n_tok || !k || k > W4A4_ROUTE_SOFTMAX_MAX_K || !n_exp || n_exp > W4A4_ROUTE_SOFTMAX_MAX_EXPERTS ||
      k > n_exp || !chunk || chunk > W4A4_GROUP_CHUNK || (uint64_t) n_tok * k > 0xffffffffu || !tab || !wtok_out ||
      ((uint64_t) n_tok * k > W4A4_ROUTE_MAX_EXPERTS && !idx_out) || !gidx || !sidx || !cnt || !xrow || !wptr ||
      !fault)
    return false;
  if (x && (!cols || (cols % kGroup) || !x_act || !x_act->q || !x_act->sx || !a16(x_act->q) || x_act->cols != cols ||
            n_tok > x_act->cap_rows))
    return false;
  const uint32_t max_ent = w4a4_route_max_entries(n_tok * k, n_exp, chunk);
  if (!max_ent || max_ent > 65535u) return false;
  uint8_t* xq = x ? x_act->q : nullptr;
  float* xsx = x ? x_act->sx : nullptr;
  const hipStream_t s = st(stream);
  if (n_tok == 1u) {
    const uint32_t gx1 = 1u + (x ? cols / kGroup : 0u);
    w4a4_route_softmax_one_kernel<<<gx1, 32, 0, s>>>(logits, k, n_exp, tab, idx_out, wtok_out, gidx, sidx, cnt, xrow,
                                                     wptr, fault, x, cols, xq, xsx);
    return ok();
  }
#if defined(__CUDACC__)
  if (idx_out && n_tok >= 64u) {
    const uint32_t s_ctas = (n_tok + 7u) / 8u;
    const uint64_t total_g = x ? (uint64_t) n_tok * (cols / kGroup) : 0ull;
    const uint64_t q_ctas = (total_g + 7ull) / 8ull;
    if ((uint64_t) s_ctas + q_ctas <= 0xffffffffull) {
      w4a4_softmax_quant_cuda<<<(uint32_t) ((uint64_t) s_ctas + q_ctas), 256, 0, s>>>(
          logits, n_tok, k, n_exp, idx_out, wtok_out, x, cols, xq, xsx, s_ctas);
      if (!ok()) return false;
      w4a4_route_kernel<<<1, 1024, 0, s>>>(idx_out, wtok_out, n_tok, k, n_exp, chunk, max_ent, tab, nullptr, gidx, sidx,
                                           nullptr, nullptr, nullptr, cnt, xrow, wptr, fault, nullptr);
      return ok();
    }
  }
#endif
  const uint64_t total_g = x ? (uint64_t) n_tok * (cols / kGroup) : 0ull;
  const uint64_t q_ctas = (total_g + 31ull) / 32ull;
  if (1ull + q_ctas > 0xffffffffull) return false;
  w4a4_route_softmax_kernel<<<(uint32_t) (1ull + q_ctas), 1024, 0, s>>>(logits, n_tok, k, n_exp, chunk, max_ent, tab,
                                                                        idx_out, wtok_out, gidx, sidx, cnt, xrow, wptr,
                                                                        fault, x, cols, xq, xsx);
  return ok();
}

bool w4a4_group(const void* const* w, const int32_t* cnt, const int32_t* xrow, const int32_t* xin, uint32_t n_mat,
                uint32_t max_cnt, uint32_t rows, uint32_t cols, const W4a4Act* act, float* y, uint32_t ys,
                void* stream) {
  if (!w || !cnt || !xrow || !n_mat || n_mat > launches::kMaxGridY || !max_cnt ||
      (max_cnt > (uint32_t) kCntMid && (max_cnt + 63u) / 64u > launches::kMaxGridY) || !rows || (rows % kTile) || !cols ||
      (cols % kGroup) || !act || !act->q || !act->sx || !a16(act->q) || !act->cap_rows || cols != act->cols || !y ||
      ys < rows)
    return false;
  const uint32_t n_tiles = rows / kTile, ng = cols / kGroup;
  const hipStream_t s = st(stream);
  if (max_cnt == 1u) {
#if defined(__CUDACC__)
    if ((uint64_t) n_tiles * n_mat <= 1024u && ng >= 32u) {
      w4a4_group_decode1_cuda_ks16<<<dim3(n_tiles, n_mat), dim3(256), 0, s>>>(
          w, cnt, xrow, xin, ng, act->q, act->sx, y, ys);
      return ok();
    }
#endif
    w4a4_group_decode1_kernel<<<dim3((n_tiles + 3u) / 4u, n_mat), dim3(128), 0, s>>>(
        w, cnt, xrow, xin, n_tiles, ng, act->q, act->sx, y, ys);
    return ok();
  }
#if defined(__CUDACC__)
  const bool use_ks = (n_tiles <= 64u && ng >= 32u);
  if (max_cnt == 2u && use_ks) {
    w4a4_group_small_cuda_ks8<false, true><<<dim3(n_tiles, n_mat), dim3(256), 0, s>>>(
        w, cnt, xrow, xin, ng, act->q, act->sx, y, ys, 2);
    return ok();
  }
  if (max_cnt <= 8u) {
    if (use_ks)
      w4a4_group_small_cuda_ks8<false, false><<<dim3(n_tiles, n_mat), dim3(256), 0, s>>>(
          w, cnt, xrow, xin, ng, act->q, act->sx, y, ys, (int32_t) max_cnt);
    else
      w4a4_group_small_cuda<false><<<dim3((n_tiles + 3u) / 4u, n_mat), dim3(128), 0, s>>>(
          w, cnt, xrow, xin, n_tiles, ng, act->q, act->sx, y, ys, (int32_t) max_cnt);
    return ok();
  }
  if (max_cnt <= (uint32_t) kCntSmall) {
    if (use_ks)
      w4a4_group_small_cuda_ks8<true, false><<<dim3(n_tiles, n_mat), dim3(256), 0, s>>>(
          w, cnt, xrow, xin, ng, act->q, act->sx, y, ys, (int32_t) max_cnt);
    else
      w4a4_group_small_cuda<true><<<dim3((n_tiles + 3u) / 4u, n_mat), dim3(128), 0, s>>>(
          w, cnt, xrow, xin, n_tiles, ng, act->q, act->sx, y, ys, (int32_t) max_cnt);
    return ok();
  }
  if (use_ks)
    w4a4_group_small_cuda_ks8<true, false><<<dim3(n_tiles, n_mat), dim3(256), 0, s>>>(
        w, cnt, xrow, xin, ng, act->q, act->sx, y, ys, kCntSmall);
  else
    w4a4_group_small_cuda<true><<<dim3((n_tiles + 3u) / 4u, n_mat), dim3(128), 0, s>>>(
        w, cnt, xrow, xin, n_tiles, ng, act->q, act->sx, y, ys, kCntSmall);
  if (!ok()) return false;
  w4a4_group_blds_cuda<2, 4><<<dim3((n_tiles + 7u) / 8u, 1u, n_mat), dim3(256), 0, s>>>(
      w, cnt, xrow, xin, n_tiles, ng, act->q, act->sx, y, ys, kCntSmall + 1, kCntMid);
  if (!ok()) return false;
  if (max_cnt > (uint32_t) kCntMid) {
    w4a4_group_blds_cuda<4, 4><<<dim3((n_tiles + 7u) / 8u, (max_cnt + 63u) / 64u, n_mat), dim3(256), 0, s>>>(
        w, cnt, xrow, xin, n_tiles, ng, act->q, act->sx, y, ys, kCntMid + 1, INT_MAX);
    return ok();
  }
  return true;
#else
  if (max_cnt <= (uint32_t) kCntSmall) {
    w4a4_group_small_kernel<<<dim3((n_tiles + 3u) / 4u, n_mat), dim3(128), 0, s>>>(
        w, cnt, xrow, xin, n_tiles, ng, act->q, act->sx, y, ys, (int32_t) max_cnt);
    return ok();
  }
  w4a4_group_small_kernel<<<dim3((n_tiles + 3u) / 4u, n_mat), dim3(128), 0, s>>>(
      w, cnt, xrow, xin, n_tiles, ng, act->q, act->sx, y, ys, kCntSmall);
  if (!ok()) return false;
  w4a4_group_blds_kernel<2, 4><<<dim3((n_tiles + 7u) / 8u, 1u, n_mat), dim3(256), 0, s>>>(
      w, cnt, xrow, xin, n_tiles, ng, act->q, act->sx, y, ys, kCntSmall + 1, kCntMid);
  if (!ok()) return false;
  if (max_cnt > (uint32_t) kCntMid) {
    w4a4_group_blds_kernel<4, 4><<<dim3((n_tiles + 7u) / 8u, (max_cnt + 63u) / 64u, n_mat), dim3(256), 0, s>>>(
        w, cnt, xrow, xin, n_tiles, ng, act->q, act->sx, y, ys, kCntMid + 1, INT_MAX);
    return ok();
  }
  return true;
#endif
}

bool w4a4_group_gate_up_swiglu(const void* const* wg, const void* const* wu, const int32_t* cnt, const int32_t* xrow,
                               const int32_t* xin, uint32_t n_mat, uint32_t max_cnt, uint32_t rows, uint32_t cols,
                               const W4a4Act* in_act, float lim, const float* scale, const W4a4Act* out_act,
                               void* stream) {
  if (!wg || !wu || !cnt || !xrow || !n_mat || n_mat > launches::kMaxGridY || !max_cnt ||
      (max_cnt > (uint32_t) kCntSmall && (max_cnt + 31u) / 32u > launches::kMaxGridY) || !rows || (rows % kGroup) ||
      !cols || (cols % kGroup) || !in_act || !in_act->q || !in_act->sx || !a16(in_act->q) || !in_act->cap_rows ||
      in_act->cols != cols || !out_act || !out_act->q || !out_act->sx || !a16(out_act->q) || !out_act->cap_rows ||
      out_act->cols != rows ||
      !apart(in_act->q, w4a4_act_q_bytes(in_act->cap_rows, cols), out_act->q,
             w4a4_act_q_bytes(out_act->cap_rows, rows)) ||
      !apart(in_act->sx, w4a4_act_sx_bytes(in_act->cap_rows, cols), out_act->sx,
             w4a4_act_sx_bytes(out_act->cap_rows, rows)))
    return false;
  const uint32_t in_ng = cols / kGroup, out_ng = rows / kGroup;
  const uint32_t gx = (out_ng + 3u) / 4u;
  const hipStream_t s = st(stream);
  if (max_cnt == 1u) {
    w4a4_group_gus_decode1_kernel<<<dim3(gx, n_mat), dim3(256), 0, s>>>(
        wg, wu, cnt, xrow, xin, in_ng, out_ng, in_act->q, in_act->sx, lim, scale, out_act->q, out_act->sx);
    return ok();
  }
#if defined(__CUDACC__)
  if (max_cnt <= 8u) {
    w4a4_group_gus_small_cuda<false><<<dim3(out_ng, n_mat), dim3(128), 0, s>>>(
        wg, wu, cnt, xrow, xin, in_ng, out_ng, in_act->q, in_act->sx, lim, scale, out_act->q, out_act->sx,
        (int32_t) max_cnt);
    return ok();
  }
  if (max_cnt <= (uint32_t) kCntSmall) {
    w4a4_group_gus_small_cuda<true><<<dim3(out_ng, n_mat), dim3(128), 0, s>>>(
        wg, wu, cnt, xrow, xin, in_ng, out_ng, in_act->q, in_act->sx, lim, scale, out_act->q, out_act->sx,
        (int32_t) max_cnt);
    return ok();
  }
  w4a4_group_gus_small_cuda<true><<<dim3(out_ng, n_mat), dim3(128), 0, s>>>(
      wg, wu, cnt, xrow, xin, in_ng, out_ng, in_act->q, in_act->sx, lim, scale, out_act->q, out_act->sx, kCntSmall);
  if (!ok()) return false;
  const uint32_t gx2 = (out_ng + 1u) / 2u;
  w4a4_group_gus_blds_cuda<2, 4><<<dim3(gx2, 1u, n_mat), dim3(256), 0, s>>>(
      wg, wu, cnt, xrow, xin, in_ng, out_ng, in_act->q, in_act->sx, lim, scale, out_act->q, out_act->sx,
      kCntSmall + 1, kCntMid);
  if (!ok()) return false;
  if (max_cnt > (uint32_t) kCntMid) {
    w4a4_group_gus_blds_cuda<4, 4><<<dim3(gx2, (max_cnt + 63u) / 64u, n_mat), dim3(256), 0, s>>>(
        wg, wu, cnt, xrow, xin, in_ng, out_ng, in_act->q, in_act->sx, lim, scale, out_act->q, out_act->sx,
        kCntMid + 1, INT_MAX);
    return ok();
  }
  return true;
#else
  if (max_cnt <= (uint32_t) kCntSmall) {
    w4a4_group_gus_small_kernel<<<dim3(gx, n_mat), dim3(256), 0, s>>>(
        wg, wu, cnt, xrow, xin, in_ng, out_ng, in_act->q, in_act->sx, lim, scale, out_act->q, out_act->sx,
        (int32_t) max_cnt);
    return ok();
  }
  w4a4_group_gus_small_kernel<<<dim3(gx, n_mat), dim3(256), 0, s>>>(
      wg, wu, cnt, xrow, xin, in_ng, out_ng, in_act->q, in_act->sx, lim, scale, out_act->q, out_act->sx, kCntSmall);
  if (!ok()) return false;
  w4a4_group_gus_blds_kernel<2, 4><<<dim3(gx, (max_cnt + 31u) / 32u, n_mat), dim3(256), 0, s>>>(
      wg, wu, cnt, xrow, xin, in_ng, out_ng, in_act->q, in_act->sx, lim, scale, out_act->q, out_act->sx, kCntSmall + 1, INT_MAX);
  return ok();
#endif
}

}  // extern "C"
