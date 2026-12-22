// Fused 2-part W4A4 up + clamped squared-ReLU -> W4a4Act (dense w4a4_mat_crelu2 & routed MoE w4a4_group_up_crelu2).
// 0-ULP bit-identical to w4a4_mat/w4a4_group + m5_clamped_relu2 + w4a4_quant_x; eliminates intermediate F32 DRAM traffic.
#pragma clang fp contract(off)
#include <hip/hip_fp16.h>

#include <climits>
#include <cmath>
#include <cstdint>

#include "launch.h"
#include "port.h"
#include "w4a4_common.h"

extern "C" {
#include "osmos/gpu/w4a4.h"
}

namespace {

using launches::ok;
using launches::st;
using namespace w4a4;

#if !defined(__CUDACC__)
// ---- Dense w4a4_mat_crelu2 (shared expert & dense FFN up -> clamped_relu2 -> W4a4Act) ----

__global__ __launch_bounds__(256) void w4a4_mat_crelu2_decode1(
    const uint8_t* __restrict__ wu, uint32_t in_ng, uint32_t out_ng, const uint8_t* __restrict__ iaq,
    const float* __restrict__ iasx, float clamp_scale, float inv_clamp, uint8_t* __restrict__ oaq,
    float* __restrict__ oasx) {
  __shared__ float sw_lds[128];
  const uint32_t tid = threadIdx.x, wave = tid >> 5, lane = tid & 31u;
  const uint32_t r = lane & 15u, hf = lane >> 4;
  const uint32_t gtile = blockIdx.x * 8u + wave;
  const uint32_t n_tiles = out_ng * 2u;
  if (gtile < n_tiles) {
    const uint8_t* wup = wu + (uint64_t) gtile * in_ng * kSubTileBytes;
    const float au = tile_dot1(wup, in_ng, iaq, iasx, r, hf);
    if (hf == 0u) sw_lds[wave * 16u + r] = crelu2_act(au, clamp_scale, inv_clamp, false, 1.0f);
  }
  __syncthreads();
  if (wave < 4u) {
    const uint32_t og = blockIdx.x * 4u + wave;
    if (og < out_ng) {
      const float v = rht32(sw_lds[wave * 32u + lane], lane, og * kGroup);
      float sx = 0.0f;
      quant_pack_wave_i4(v, lane, false, (uint32_t*) (oaq + og * 16u), sx);
      if (lane == 0u) oasx[og] = sx;
    }
  }
}

__global__ __launch_bounds__(256) void w4a4_mat_crelu2_small(
    const uint8_t* __restrict__ wu, uint32_t in_ng, uint32_t out_ng, uint32_t n_tok, const uint8_t* __restrict__ iaq,
    const float* __restrict__ iasx, float clamp_scale, float inv_clamp, uint8_t* __restrict__ oaq,
    float* __restrict__ oasx) {
  __shared__ float sw_lds[16][128];
  const uint32_t tid = threadIdx.x, wave = tid >> 5, lane = tid & 31u;
  const uint32_t hf = lane >> 4, lr = lane & 15u;
  const uint32_t gtile = blockIdx.x * 8u + wave;
  const uint32_t n_tiles = out_ng * 2u;
  const uint32_t in_cols_b = in_ng * 16u, out_cols_b = out_ng * 16u;
  const bool tok_ok = lr < n_tok;
  const uint8_t* aqp = tok_ok ? (iaq + (uint64_t) lr * in_cols_b) : nullptr;
  const float* sxp = tok_ok ? (iasx + (uint64_t) lr * in_ng) : nullptr;

  if (gtile < n_tiles) {
    const uint8_t* wup = wu + (uint64_t) gtile * in_ng * kSubTileBytes;
    osmos_f8 au = {};
    uint32_t g = 0u;
    for (; g + 4u <= in_ng; g += 4u) {
      const uint8_t* su0 = wup + (uint64_t) g * kSubTileBytes;
      uint4 wuv[4], dwu[4], xv[4];
      float sx[4];
#pragma unroll
      for (uint32_t ch = 0u; ch < 4u; ch++) {
        wuv[ch] = *(const uint4*) (su0 + ch * kSubTileBytes + lr * 16u);
        dwu[ch] = *(const uint4*) (su0 + ch * kSubTileBytes + 256u + hf * 16u);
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
        osmos_i8 iu = {};
        iu = osmos_wmma_i4(osmos_i2{(int) wuv[ch].x, (int) wuv[ch].y}, osmos_i2{(int) xv[ch].x, (int) xv[ch].y}, iu);
        iu = osmos_wmma_i4(osmos_i2{(int) wuv[ch].z, (int) wuv[ch].w}, osmos_i2{(int) xv[ch].z, (int) xv[ch].w}, iu);
        float du[8];
        unpack_scales8(dwu[ch], du);
#pragma unroll
        for (int j = 0; j < 8; j++) au[j] = sub_accum(au[j], du[j], sx[ch], iu[j]);
      }
    }
    for (; g < in_ng; g++) {
      const uint8_t* su = wup + (uint64_t) g * kSubTileBytes;
      const uint4 wuv = *(const uint4*) (su + lr * 16u);
      const uint4 dwu = *(const uint4*) (su + 256u + hf * 16u);
      const uint4 xv = tok_ok ? *(const uint4*) (aqp + g * 16u) : make_uint4(0u, 0u, 0u, 0u);
      const float sx = tok_ok ? sxp[g] : 0.0f;
      osmos_i8 iu = {};
      iu = osmos_wmma_i4(osmos_i2{(int) wuv.x, (int) wuv.y}, osmos_i2{(int) xv.x, (int) xv.y}, iu);
      iu = osmos_wmma_i4(osmos_i2{(int) wuv.z, (int) wuv.w}, osmos_i2{(int) xv.z, (int) xv.w}, iu);
      float du[8];
      unpack_scales8(dwu, du);
#pragma unroll
      for (int j = 0; j < 8; j++) au[j] = sub_accum(au[j], du[j], sx, iu[j]);
    }
    if (tok_ok) {
#pragma unroll
      for (int j = 0; j < 8; j++)
        sw_lds[lr][wave * 16u + (uint32_t) (2 * j) + hf] = crelu2_act(au[j], clamp_scale, inv_clamp, false, 1.0f);
    }
  }
  __syncthreads();
  const uint32_t og_loc = wave & 3u, t_half = wave >> 2;
  const uint32_t og = blockIdx.x * 4u + og_loc;
  if (og < out_ng) {
    const uint32_t col_base = og * kGroup;
    for (uint32_t lt = t_half * 8u; lt < (t_half + 1u) * 8u && lt < n_tok; lt++) {
      const float v = rht32(sw_lds[lt][og_loc * 32u + lane], lane, col_base);
      float sx = 0.0f;
      quant_pack_wave_i4(v, lane, false, (uint32_t*) (oaq + (uint64_t) lt * out_cols_b + og * 16u), sx);
      if (lane == 0u) oasx[(uint64_t) lt * out_ng + og] = sx;
    }
  }
}

template <int RN, int CH, int SWIZ>
__global__ __launch_bounds__(256) void w4a4_mat_crelu2_wmma(
    const uint8_t* __restrict__ wu, uint32_t in_ng, uint32_t out_ng, uint32_t n_tok, const uint8_t* __restrict__ iaq,
    const float* __restrict__ iasx, float clamp_scale, float inv_clamp, uint8_t* __restrict__ oaq,
    float* __restrict__ oasx) {
  static_assert(RN % 2 == 0, "RN even");
  constexpr int BN = RN * 16;
  constexpr uint32_t kNVec = (uint32_t) (BN * CH + 255u) / 256u;
  constexpr uint32_t kNSx = (uint32_t) (BN * CH + 255u) / 256u;

  __shared__ union {
    struct {
      uint4 sB[2][CH][BN + 1];
      float sSx[2][CH][BN + 1];
    } k;
    float out[16][128];
  } sh;

  uint32_t bx = blockIdx.x, by = blockIdx.y;
  swizzle_cta<SWIZ>(bx, by);

  const uint32_t tid = threadIdx.x, wave = tid >> 5, lane = tid & 31u;
  const uint32_t hf = lane >> 4, lr = lane & 15u;
  const uint32_t gtile = bx * 8u + wave;
  const uint32_t n_tiles = out_ng * 2u;
  const uint32_t tok_cta = by * (uint32_t) BN;
  const uint32_t in_cols_b = in_ng * 16u, out_cols_b = out_ng * 16u;
  const bool full_n = tok_cta + (uint32_t) BN <= n_tok;
  const uint8_t* wup = (gtile < n_tiles) ? (wu + (uint64_t) gtile * in_ng * kSubTileBytes) : nullptr;

  osmos_f8 au[RN] = {};
  const uint32_t n_stages = in_ng / (uint32_t) CH;

  if (n_stages > 0u) {
#pragma unroll
    for (uint32_t k = 0u; k < kNVec; k++) {
      const uint32_t idx = tid + k * 256u;
      if (idx < (uint32_t) (BN * CH)) {
        const uint32_t t_cta = idx / (uint32_t) CH, ch = idx % (uint32_t) CH, gt = tok_cta + t_cta;
        sh.k.sB[0][ch][t_cta] = (full_n || gt < n_tok) ? *(const uint4*) (iaq + (uint64_t) gt * in_cols_b + ch * 16u)
                                                       : make_uint4(0u, 0u, 0u, 0u);
      }
    }
#pragma unroll
    for (uint32_t k = 0u; k < kNSx; k++) {
      const uint32_t idx = tid + k * 256u;
      if (idx < (uint32_t) (BN * CH)) {
        const uint32_t t_cta = idx / (uint32_t) CH, ch = idx % (uint32_t) CH, gt = tok_cta + t_cta;
        sh.k.sSx[0][ch][t_cta] = (full_n || gt < n_tok) ? iasx[(uint64_t) gt * in_ng + ch] : 0.0f;
      }
    }
    __syncthreads();

    for (uint32_t st_i = 0u; st_i < n_stages; st_i++) {
      const int cur = (int) (st_i & 1u);
      const uint32_t g0 = st_i * (uint32_t) CH;

      uint4 wu_all[CH], dwu_all[CH];
      if (wup) {
        const uint8_t* su0 = wup + (uint64_t) g0 * kSubTileBytes;
#pragma unroll
        for (uint32_t ch = 0u; ch < (uint32_t) CH; ch++) {
          wu_all[ch] = *(const uint4*) (su0 + ch * kSubTileBytes + lr * 16u);
          dwu_all[ch] = *(const uint4*) (su0 + ch * kSubTileBytes + 256u + hf * 16u);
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
            const uint32_t t_cta = idx / (uint32_t) CH, ch = idx % (uint32_t) CH, gt = tok_cta + t_cta;
            p_xv[k] = (full_n || gt < n_tok) ? *(const uint4*) (iaq + (uint64_t) gt * in_cols_b + (ng0 + ch) * 16u)
                                             : make_uint4(0u, 0u, 0u, 0u);
          }
        }
#pragma unroll
        for (uint32_t k = 0u; k < kNSx; k++) {
          const uint32_t idx = tid + k * 256u;
          if (idx < (uint32_t) (BN * CH)) {
            const uint32_t t_cta = idx / (uint32_t) CH, ch = idx % (uint32_t) CH, gt = tok_cta + t_cta;
            p_sx[k] = (full_n || gt < n_tok) ? iasx[(uint64_t) gt * in_ng + ng0 + ch] : 0.0f;
          }
        }
      }

      if (wup) {
#pragma unroll
        for (uint32_t ch = 0u; ch < (uint32_t) CH; ch++) {
          const uint4 wu4 = wu_all[ch];
          const osmos_i2 af0 = {(int) wu4.x, (int) wu4.y}, af1 = {(int) wu4.z, (int) wu4.w};
          float dv[8];
          unpack_scales8(dwu_all[ch], dv);
#pragma unroll
          for (int rn = 0; rn < RN; rn += 2) {
            const uint32_t tc0 = (uint32_t) rn * kTile + lr, tc1 = (uint32_t) (rn + 1) * kTile + lr;
            const uint4 b0 = sh.k.sB[cur][ch][tc0], b1 = sh.k.sB[cur][ch][tc1];
            const float s0 = sh.k.sSx[cur][ch][tc0], s1 = sh.k.sSx[cur][ch][tc1];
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
              au[rn][j] = fmaf(dv[j], p0[j], au[rn][j]);
              au[rn + 1][j] = fmaf(dv[j], p1[j], au[rn + 1][j]);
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

  if (wup) {
    for (uint32_t g = n_stages * (uint32_t) CH; g < in_ng; g++) {
      const uint8_t* su = wup + (uint64_t) g * kSubTileBytes;
      const uint4 wu4 = *(const uint4*) (su + lr * 16u);
      float du[8];
      unpack_scales8(*(const uint4*) (su + 256u + hf * 16u), du);
      const osmos_i2 au0 = {(int) wu4.x, (int) wu4.y}, au1 = {(int) wu4.z, (int) wu4.w};
#pragma unroll
      for (int rn = 0; rn < RN; rn++) {
        const uint32_t gt = tok_cta + (uint32_t) rn * kTile + lr;
        const bool ok_t = full_n || gt < n_tok;
        const uint4 bv = ok_t ? *(const uint4*) (iaq + (uint64_t) gt * in_cols_b + g * 16u) : make_uint4(0u, 0u, 0u, 0u);
        const float sx = ok_t ? iasx[(uint64_t) gt * in_ng + g] : 0.0f;
        osmos_i8 iu = {};
        iu = osmos_wmma_i4(au0, osmos_i2{(int) bv.x, (int) bv.y}, iu);
        iu = osmos_wmma_i4(au1, osmos_i2{(int) bv.z, (int) bv.w}, iu);
        if (ok_t) {
#pragma unroll
          for (int j = 0; j < 8; j++) au[rn][j] = sub_accum(au[rn][j], du[j], sx, iu[j]);
        }
      }
    }
  }

  __syncthreads();
  const uint32_t og_loc = wave & 3u, t_half = wave >> 2;
  const uint32_t og = bx * 4u + og_loc;
  const uint32_t col_base = og * kGroup;
#pragma unroll 1
  for (int rn = 0; rn < RN; rn++) {
    const uint32_t t0 = tok_cta + (uint32_t) rn * kTile;
    if (t0 >= n_tok) break;
    if (wup && (full_n || t0 + lr < n_tok)) {
#pragma unroll
      for (int j = 0; j < 8; j++)
        sh.out[lr][wave * 16u + (uint32_t) (2 * j) + hf] = crelu2_act(au[rn][j], clamp_scale, inv_clamp, false, 1.0f);
    }
    __syncthreads();
    if (og < out_ng) {
      for (uint32_t lt = t_half * 8u; lt < (t_half + 1u) * 8u && (full_n || t0 + lt < n_tok); lt++) {
        const uint32_t gt = t0 + lt;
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

// ---- Routed MoE w4a4_group_up_crelu2 (2-part MoE up + weighted clamped_relu2 -> W4a4Act) ----

__global__ __launch_bounds__(256) void w4a4_group_crelu2_decode1_kernel(
    const void* const* __restrict__ wu, const int32_t* __restrict__ cnt, const int32_t* __restrict__ xrow,
    const int32_t* __restrict__ xin, uint32_t in_ng, uint32_t out_ng, const uint8_t* __restrict__ iaq,
    const float* __restrict__ iasx, float clamp_scale, float inv_clamp, const float* __restrict__ scale,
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
    const uint8_t* wup = (const uint8_t*) wu[m] + (uint64_t) gtile * in_ng * kSubTileBytes;
    const float au = tile_dot1(wup, in_ng, iaq + (uint64_t) in_tok * in_cols_b, iasx + (uint64_t) in_tok * in_ng, r, hf);
    if (hf == 0u) {
      const float sc = scale ? scale[out_row] : 1.0f;
      sw_lds[wave * 16u + r] = crelu2_act(au, clamp_scale, inv_clamp, scale != nullptr, sc);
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
__global__ __launch_bounds__(256) void w4a4_group_crelu2_small_kernel(
    const void* const* __restrict__ wu, const int32_t* __restrict__ cnt, const int32_t* __restrict__ xrow,
    const int32_t* __restrict__ xin, uint32_t in_ng, uint32_t out_ng, const uint8_t* __restrict__ iaq,
    const float* __restrict__ iasx, float clamp_scale, float inv_clamp, const float* __restrict__ scale,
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
      const uint8_t* wup = (const uint8_t*) wu[m] + (uint64_t) gtile * in_ng * kSubTileBytes;
      const float au =
          tile_dot1(wup, in_ng, iaq + (uint64_t) in_tok * in_cols_b, iasx + (uint64_t) in_tok * in_ng, lr, hf);
      if (hf == 0u) {
        const float sc = scale ? scale[base_row] : 1.0f;
        sw_lds[0][wave * 16u + lr] = crelu2_act(au, clamp_scale, inv_clamp, scale != nullptr, sc);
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
    const uint8_t* wup = (const uint8_t*) wu[m] + (uint64_t) gtile * in_ng * kSubTileBytes;
    osmos_f8 au = {};
    uint32_t g = 0u;
    for (; g + 4u <= in_ng; g += 4u) {
      const uint8_t* su0 = wup + (uint64_t) g * kSubTileBytes;
      uint4 wuv[4], dwu[4], xv[4];
      float sx[4];
#pragma unroll
      for (uint32_t ch = 0u; ch < 4u; ch++) {
        wuv[ch] = *(const uint4*) (su0 + ch * kSubTileBytes + lr * 16u);
        dwu[ch] = *(const uint4*) (su0 + ch * kSubTileBytes + 256u + hf * 16u);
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
        osmos_i8 iu = {};
        iu = osmos_wmma_i4(osmos_i2{(int) wuv[ch].x, (int) wuv[ch].y}, osmos_i2{(int) xv[ch].x, (int) xv[ch].y}, iu);
        iu = osmos_wmma_i4(osmos_i2{(int) wuv[ch].z, (int) wuv[ch].w}, osmos_i2{(int) xv[ch].z, (int) xv[ch].w}, iu);
        float du[8];
        unpack_scales8(dwu[ch], du);
#pragma unroll
        for (int j = 0; j < 8; j++) au[j] = sub_accum(au[j], du[j], sx[ch], iu[j]);
      }
    }
    for (; g < in_ng; g++) {
      const uint8_t* su = wup + (uint64_t) g * kSubTileBytes;
      const uint4 wuv = *(const uint4*) (su + lr * 16u);
      const uint4 dwu = *(const uint4*) (su + 256u + hf * 16u);
      const uint4 xv = tok_ok ? *(const uint4*) (aqp + g * 16u) : make_uint4(0u, 0u, 0u, 0u);
      const float sx = tok_ok ? sxp[g] : 0.0f;
      osmos_i8 iu = {};
      iu = osmos_wmma_i4(osmos_i2{(int) wuv.x, (int) wuv.y}, osmos_i2{(int) xv.x, (int) xv.y}, iu);
      iu = osmos_wmma_i4(osmos_i2{(int) wuv.z, (int) wuv.w}, osmos_i2{(int) xv.z, (int) xv.w}, iu);
      float du[8];
      unpack_scales8(dwu, du);
#pragma unroll
      for (int j = 0; j < 8; j++) au[j] = sub_accum(au[j], du[j], sx, iu[j]);
    }
    if (tok_ok) {
      const float sc = scale ? scale[out_row] : 1.0f;
#pragma unroll
      for (int j = 0; j < 8; j++)
        sw_lds[lr][wave * 16u + (uint32_t) (2 * j) + hf] = crelu2_act(au[j], clamp_scale, inv_clamp, scale != nullptr, sc);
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
__global__ __launch_bounds__(256) void w4a4_group_crelu2_blds_kernel(
    const void* const* __restrict__ wu, const int32_t* __restrict__ cnt, const int32_t* __restrict__ xrow,
    const int32_t* __restrict__ xin, uint32_t in_ng, uint32_t out_ng, const uint8_t* __restrict__ iaq,
    const float* __restrict__ iasx, float clamp_scale, float inv_clamp, const float* __restrict__ scale,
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
  const uint8_t* wup = (gtile < n_tiles) ? ((const uint8_t*) wu[m] + (uint64_t) gtile * in_ng * kSubTileBytes) : nullptr;

  if (tid < (uint32_t) BN) {
    const uint32_t lt = tok_cta + tid;
    sIn[tid] = (lt < cm) ? (xin ? (uint32_t) xin[base_row + lt] : (base_row + lt)) : 0u;
  }
  __syncthreads();

  osmos_f8 au[RN] = {};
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

      uint4 wu_all[CH], dwu_all[CH];
      if (wup) {
        const uint8_t* su0 = wup + (uint64_t) g0 * kSubTileBytes;
#pragma unroll
        for (uint32_t ch = 0u; ch < (uint32_t) CH; ch++) {
          wu_all[ch] = *(const uint4*) (su0 + ch * kSubTileBytes + lr * 16u);
          dwu_all[ch] = *(const uint4*) (su0 + ch * kSubTileBytes + 256u + hf * 16u);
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

      if (wup) {
#pragma unroll
        for (uint32_t ch = 0u; ch < (uint32_t) CH; ch++) {
          const uint4 wu4 = wu_all[ch];
          const osmos_i2 af0 = {(int) wu4.x, (int) wu4.y}, af1 = {(int) wu4.z, (int) wu4.w};
          float dv[8];
          unpack_scales8(dwu_all[ch], dv);
#pragma unroll
          for (int rn = 0; rn < RN; rn += 2) {
            const uint32_t tc0 = (uint32_t) rn * kTile + lr, tc1 = (uint32_t) (rn + 1) * kTile + lr;
            const uint4 b0 = sh.k.sB[cur][ch][tc0], b1 = sh.k.sB[cur][ch][tc1];
            const float s0 = sh.k.sSx[cur][ch][tc0], s1 = sh.k.sSx[cur][ch][tc1];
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
              au[rn][j] = fmaf(dv[j], p0[j], au[rn][j]);
              au[rn + 1][j] = fmaf(dv[j], p1[j], au[rn + 1][j]);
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

  if (wup) {
    for (uint32_t g = n_stages * (uint32_t) CH; g < in_ng; g++) {
      const uint8_t* su = wup + (uint64_t) g * kSubTileBytes;
      const uint4 wu4 = *(const uint4*) (su + lr * 16u);
      float du[8];
      unpack_scales8(*(const uint4*) (su + 256u + hf * 16u), du);
      const osmos_i2 au0 = {(int) wu4.x, (int) wu4.y}, au1 = {(int) wu4.z, (int) wu4.w};
#pragma unroll
      for (int rn = 0; rn < RN; rn++) {
        const uint32_t t_cta = (uint32_t) rn * kTile + lr;
        const bool ok_t = full_n || (tok_cta + t_cta < cm);
        const uint4 bv = ok_t ? *(const uint4*) (iaq + (uint64_t) sIn[t_cta] * in_cols_b + g * 16u)
                              : make_uint4(0u, 0u, 0u, 0u);
        const float sx = ok_t ? iasx[(uint64_t) sIn[t_cta] * in_ng + g] : 0.0f;
        osmos_i8 iu = {};
        iu = osmos_wmma_i4(au0, osmos_i2{(int) bv.x, (int) bv.y}, iu);
        iu = osmos_wmma_i4(au1, osmos_i2{(int) bv.z, (int) bv.w}, iu);
        if (ok_t) {
#pragma unroll
          for (int j = 0; j < 8; j++) au[rn][j] = sub_accum(au[rn][j], du[j], sx, iu[j]);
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
    if (wup && (full_n || t0 + lr < cm)) {
      const uint32_t out_row = base_row + t0 + lr;
      const float sc = scale ? scale[out_row] : 1.0f;
#pragma unroll
      for (int j = 0; j < 8; j++)
        sh.out[lr][wave * 16u + (uint32_t) (2 * j) + hf] =
            crelu2_act(au[rn][j], clamp_scale, inv_clamp, scale != nullptr, sc);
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
// --- Native Blackwell/Ampere Tensor Core W4A4 crelu2 kernels (mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32, 0-ULP) ---

__global__ __launch_bounds__(256) void w4a4_mat_crelu2_decode1_cuda(
    const uint8_t* __restrict__ wu, uint32_t in_ng, const uint8_t* __restrict__ iaq, const float* __restrict__ iasx,
    float clamp_scale, float inv_clamp, uint8_t* __restrict__ oaq, float* __restrict__ oasx) {
  __shared__ float s_du[2][2][8][16], s_pu[2][2][8][16], sw_lds[32];
  const uint32_t og = blockIdx.x, tid = threadIdx.x, wave = tid >> 5, lane = tid & 31u;
  const uint32_t t_i = wave >> 2, kw = wave & 3u;
  const uint32_t r = lane & 15u, hf = lane >> 4;
  const uint32_t slot = kw * 2u + hf;
  const uint32_t gtile = og * 2u + t_i;
  const uint8_t* wup = wu + (uint64_t) gtile * in_ng * kSubTileBytes;
  const uint32_t sc_off = 256u + ((r & 1u) * 8u + (r >> 1)) * 2u;
  float au = 0.0f;

  uint4 wuv = make_uint4(0u, 0u, 0u, 0u), xx = make_uint4(0u, 0u, 0u, 0u);
  float du = 0.0f, sx = 0.0f;
  if (slot < in_ng) {
    const uint8_t* su = wup + (uint64_t) slot * kSubTileBytes;
    wuv = *(const uint4*) (su + r * 16u);
    du = (float) (*(const _Float16*) (su + sc_off));
    xx = *(const uint4*) (iaq + slot * 16u);
    sx = iasx[slot];
  }
  int buf = 0;
  for (uint32_t g0 = 0u; g0 < in_ng; g0 += 8u) {
    const uint32_t g = g0 + slot, gn = g + 8u;
    uint4 nwu = make_uint4(0u, 0u, 0u, 0u), nxx = make_uint4(0u, 0u, 0u, 0u);
    float ndu = 0.0f, nsx = 0.0f;
    if (gn < in_ng) {
      const uint8_t* su = wup + (uint64_t) gn * kSubTileBytes;
      nwu = *(const uint4*) (su + r * 16u);
      ndu = (float) (*(const _Float16*) (su + sc_off));
      nxx = *(const uint4*) (iaq + gn * 16u);
      nsx = iasx[gn];
    }
    if (g < in_ng) {
      const int32_t tu = dot16_i4(make_uint2(wuv.x, wuv.y), make_uint2(xx.x, xx.y)) +
                         dot16_i4(make_uint2(wuv.z, wuv.w), make_uint2(xx.z, xx.w));
      s_du[buf][t_i][slot][r] = du;
      s_pu[buf][t_i][slot][r] = __fmul_rn((float) tu, sx);
    }
    __syncthreads();
    if (slot == 0u) {
      const uint32_t lim = (in_ng - g0 < 8u) ? (in_ng - g0) : 8u;
      if (lim == 8u) {
#pragma unroll
        for (uint32_t s = 0u; s < 8u; s++) au = fmaf(s_du[buf][t_i][s][r], s_pu[buf][t_i][s][r], au);
      } else {
        for (uint32_t s = 0u; s < lim; s++) au = fmaf(s_du[buf][t_i][s][r], s_pu[buf][t_i][s][r], au);
      }
    }
    wuv = nwu;
    xx = nxx;
    du = ndu;
    sx = nsx;
    buf ^= 1;
  }
  if (slot == 0u) sw_lds[t_i * 16u + r] = crelu2_act(au, clamp_scale, inv_clamp, false, 1.0f);
  __syncthreads();
  if (wave == 0u) {
    const float v = rht32(sw_lds[lane], lane, og * kGroup);
    float sx_o = 0.0f;
    quant_pack_wave_i4(v, lane, false, (uint32_t*) (oaq + og * 16u), sx_o);
    if (lane == 0u) oasx[og] = sx_o;
  }
}

// K-split-16 M = 2 fused crelu2 + RHT32 quant (2 tiles x 16 slots/CTA, 1-barrier ping-pong + prefetch, 0-ULP).
__global__ __launch_bounds__(512) void w4a4_mat_crelu2_dot2_cuda_ks16(
    const uint8_t* __restrict__ wu, uint32_t in_ng, uint32_t out_ng, const uint8_t* __restrict__ iaq,
    const float* __restrict__ iasx, float clamp_scale, float inv_clamp, uint8_t* __restrict__ oaq,
    float* __restrict__ oasx) {
  __shared__ float s_du[2][2][16][16], s_pu[2][2][16][2][16];
  __shared__ float sw_lds[2][32];
  const uint32_t og = blockIdx.x, tid = threadIdx.x, wave = tid >> 5, lane = tid & 31u;
  const uint32_t sub_t = wave >> 3, kw = wave & 7u;
  const uint32_t r = lane & 15u, hf = lane >> 4;
  const uint32_t slot = kw * 2u + hf;
  const uint32_t gtile = og * 2u + sub_t;
  const uint32_t in_cols_b = in_ng * 16u, out_cols_b = out_ng * 16u;
  const uint8_t* wup = wu + (uint64_t) gtile * in_ng * kSubTileBytes;
  const uint8_t* iaq1 = iaq + in_cols_b;
  const float* iasx1 = iasx + in_ng;
  const uint32_t sc_off = 256u + ((r & 1u) * 8u + (r >> 1)) * 2u;
  float au0 = 0.0f, au1 = 0.0f;

  uint4 wuv = make_uint4(0u, 0u, 0u, 0u), x0 = make_uint4(0u, 0u, 0u, 0u), x1 = make_uint4(0u, 0u, 0u, 0u);
  float du = 0.0f, s0 = 0.0f, s1 = 0.0f;
  if (slot < in_ng) {
    const uint8_t* su = wup + (uint64_t) slot * kSubTileBytes;
    wuv = *(const uint4*) (su + r * 16u);
    du = (float) (*(const _Float16*) (su + sc_off));
    x0 = *(const uint4*) (iaq + slot * 16u);
    x1 = *(const uint4*) (iaq1 + slot * 16u);
    s0 = iasx[slot];
    s1 = iasx1[slot];
  }
  int buf = 0;
  for (uint32_t g0 = 0u; g0 < in_ng; g0 += 16u) {
    const uint32_t g = g0 + slot, gn = g + 16u;
    uint4 nwu = make_uint4(0u, 0u, 0u, 0u), nx0 = make_uint4(0u, 0u, 0u, 0u), nx1 = make_uint4(0u, 0u, 0u, 0u);
    float ndu = 0.0f, ns0 = 0.0f, ns1 = 0.0f;
    if (gn < in_ng) {
      const uint8_t* su = wup + (uint64_t) gn * kSubTileBytes;
      nwu = *(const uint4*) (su + r * 16u);
      ndu = (float) (*(const _Float16*) (su + sc_off));
      nx0 = *(const uint4*) (iaq + gn * 16u);
      nx1 = *(const uint4*) (iaq1 + gn * 16u);
      ns0 = iasx[gn];
      ns1 = iasx1[gn];
    }
    if (g < in_ng) {
      const int32_t t0 = dot16_i4(make_uint2(wuv.x, wuv.y), make_uint2(x0.x, x0.y)) +
                         dot16_i4(make_uint2(wuv.z, wuv.w), make_uint2(x0.z, x0.w));
      const int32_t t1 = dot16_i4(make_uint2(wuv.x, wuv.y), make_uint2(x1.x, x1.y)) +
                         dot16_i4(make_uint2(wuv.z, wuv.w), make_uint2(x1.z, x1.w));
      s_du[buf][sub_t][slot][r] = du;
      s_pu[buf][sub_t][slot][0][r] = __fmul_rn((float) t0, s0);
      s_pu[buf][sub_t][slot][1][r] = __fmul_rn((float) t1, s1);
    }
    __syncthreads();
    if (slot == 0u) {
      const uint32_t lim = (in_ng - g0 < 16u) ? (in_ng - g0) : 16u;
      if (lim == 16u) {
#pragma unroll
        for (uint32_t s = 0u; s < 16u; s++) {
          const float dv = s_du[buf][sub_t][s][r];
          au0 = fmaf(dv, s_pu[buf][sub_t][s][0][r], au0);
          au1 = fmaf(dv, s_pu[buf][sub_t][s][1][r], au1);
        }
      } else {
        for (uint32_t s = 0u; s < lim; s++) {
          const float dv = s_du[buf][sub_t][s][r];
          au0 = fmaf(dv, s_pu[buf][sub_t][s][0][r], au0);
          au1 = fmaf(dv, s_pu[buf][sub_t][s][1][r], au1);
        }
      }
    }
    wuv = nwu;
    x0 = nx0;
    x1 = nx1;
    du = ndu;
    s0 = ns0;
    s1 = ns1;
    buf ^= 1;
  }
  if (slot == 0u) {
    sw_lds[0][sub_t * 16u + r] = crelu2_act(au0, clamp_scale, inv_clamp, false, 1.0f);
    sw_lds[1][sub_t * 16u + r] = crelu2_act(au1, clamp_scale, inv_clamp, false, 1.0f);
  }
  __syncthreads();
  if (wave < 2u) {
    const float v = rht32(sw_lds[wave][lane], lane, og * kGroup);
    float sx_o = 0.0f;
    quant_pack_wave_i4(v, lane, false, (uint32_t*) (oaq + (uint64_t) wave * out_cols_b + og * 16u), sx_o);
    if (lane == 0u) oasx[(uint64_t) wave * out_ng + og] = sx_o;
  }
}

template <bool N8>
__global__ __launch_bounds__(512) void w4a4_mat_crelu2_small_cuda_ks8(
    const uint8_t* __restrict__ wu, uint32_t in_ng, uint32_t out_ng, uint32_t n_tok, const uint8_t* __restrict__ iaq,
    const float* __restrict__ iasx, float clamp_scale, float inv_clamp, uint8_t* __restrict__ oaq,
    float* __restrict__ oasx) {
  constexpr int kE = N8 ? 4 : 8;
  __shared__ union {
    struct {
      float pu[2][2][8][kE][32];
      float du[2][2][8][16];
    } k;
    float sw[N8 ? 8 : 16][32];
  } sh;

  const uint32_t og = blockIdx.x, tid = threadIdx.x, wave = tid >> 5, lane = tid & 31u;
  const uint32_t sub_t = wave >> 3, kw = wave & 7u;
  const uint32_t g_row = lane >> 2, q_col = lane & 3u;
  const uint32_t gtile = og * 2u + sub_t;
  const uint32_t in_cols_b = in_ng * 16u, out_cols_b = out_ng * 16u;
  const uint8_t* wup = wu + (uint64_t) gtile * in_ng * kSubTileBytes;
  const uint32_t sc_off0 = ((g_row & 1u) * 8u + (g_row >> 1)) * 2u;
  const uint32_t t_lo = g_row, t_hi = 8u + g_row;
  const bool ok_lo = t_lo < n_tok, ok_hi = !N8 && (t_hi < n_tok);
  const uint32_t dt0 = 2u * q_col, dt1 = dt0 + 1u, dt2 = 8u + dt0, dt3 = dt2 + 1u;
  const bool ok0 = dt0 < n_tok, ok1 = dt1 < n_tok, ok2 = !N8 && (dt2 < n_tok), ok3 = !N8 && (dt3 < n_tok);

  auto load_raw = [&](uint32_t g, uint32_t& w_lo, uint32_t& w_hi, uint32_t& x_lo, uint32_t& x_hi, float& sx0,
                      float& sx1, float& sx2, float& sx3, float& d0, float& d1) __attribute__((always_inline)) {
    const uint8_t* su = wup + (uint64_t) g * kSubTileBytes;
    w_lo = *(const uint32_t*) (su + g_row * 16u + q_col * 4u);
    w_hi = *(const uint32_t*) (su + (g_row + 8u) * 16u + q_col * 4u);
    x_lo = ok_lo ? *(const uint32_t*) (iaq + (uint64_t) t_lo * in_cols_b + g * 16u + q_col * 4u) : 0u;
    sx0 = ok0 ? iasx[(uint64_t) dt0 * in_ng + g] : 0.0f;
    sx1 = ok1 ? iasx[(uint64_t) dt1 * in_ng + g] : 0.0f;
    if constexpr (!N8) {
      x_hi = ok_hi ? *(const uint32_t*) (iaq + (uint64_t) t_hi * in_cols_b + g * 16u + q_col * 4u) : 0u;
      sx2 = ok2 ? iasx[(uint64_t) dt2 * in_ng + g] : 0.0f;
      sx3 = ok3 ? iasx[(uint64_t) dt3 * in_ng + g] : 0.0f;
    }
    if (q_col == 0u) {
      d0 = (float) (*(const _Float16*) (su + 256u + sc_off0));
      d1 = (float) (*(const _Float16*) (su + 256u + sc_off0 + 8u));
    }
  };

  float au[kE] = {};
  uint32_t w_lo = 0u, w_hi = 0u, x_lo = 0u, x_hi = 0u;
  float sx0 = 0.0f, sx1 = 0.0f, sx2 = 0.0f, sx3 = 0.0f, d0 = 0.0f, d1 = 0.0f;
  if (kw < in_ng) load_raw(kw, w_lo, w_hi, x_lo, x_hi, sx0, sx1, sx2, sx3, d0, d1);

  int buf = 0;
  for (uint32_t g0 = 0u; g0 < in_ng; g0 += 8u) {
    const uint32_t g = g0 + kw, gn = g + 8u;
    uint32_t nw_lo = 0u, nw_hi = 0u, nx_lo = 0u, nx_hi = 0u;
    float nsx0 = 0.0f, nsx1 = 0.0f, nsx2 = 0.0f, nsx3 = 0.0f, nd0 = 0.0f, nd1 = 0.0f;
    if (gn < in_ng) load_raw(gn, nw_lo, nw_hi, nx_lo, nx_hi, nsx0, nsx1, nsx2, nsx3, nd0, nd1);

    if (g < in_ng) {
      const W4A32 afu = {{i4_sext4(w_lo & 0x0F0F0F0Fu), i4_sext4(w_hi & 0x0F0F0F0Fu),
                          i4_sext4((w_lo >> 4) & 0x0F0F0F0Fu), i4_sext4((w_hi >> 4) & 0x0F0F0F0Fu)}};
      if constexpr (N8) {
        const osmos_i4 iu = w4a4_mma_s8_k32_n8(afu, w4a4_unpack_b32_n8(x_lo));
        sh.k.pu[buf][sub_t][kw][0][lane] = __fmul_rn((float) iu[0], sx0);
        sh.k.pu[buf][sub_t][kw][1][lane] = __fmul_rn((float) iu[1], sx1);
        sh.k.pu[buf][sub_t][kw][2][lane] = __fmul_rn((float) iu[2], sx0);
        sh.k.pu[buf][sub_t][kw][3][lane] = __fmul_rn((float) iu[3], sx1);
      } else {
        const osmos_i8 iu = w4a4_mma_s8_k32(afu, w4a4_unpack_b32(x_lo, x_hi));
        sh.k.pu[buf][sub_t][kw][0][lane] = __fmul_rn((float) iu[0], sx0);
        sh.k.pu[buf][sub_t][kw][1][lane] = __fmul_rn((float) iu[1], sx1);
        sh.k.pu[buf][sub_t][kw][2][lane] = __fmul_rn((float) iu[2], sx0);
        sh.k.pu[buf][sub_t][kw][3][lane] = __fmul_rn((float) iu[3], sx1);
        sh.k.pu[buf][sub_t][kw][4][lane] = __fmul_rn((float) iu[4], sx2);
        sh.k.pu[buf][sub_t][kw][5][lane] = __fmul_rn((float) iu[5], sx3);
        sh.k.pu[buf][sub_t][kw][6][lane] = __fmul_rn((float) iu[6], sx2);
        sh.k.pu[buf][sub_t][kw][7][lane] = __fmul_rn((float) iu[7], sx3);
      }
      if (q_col == 0u) {
        sh.k.du[buf][sub_t][kw][g_row] = d0;
        sh.k.du[buf][sub_t][kw][g_row + 8u] = d1;
      }
    }
    __syncthreads();
    if (kw == 0u) {
      const uint32_t lim = (in_ng - g0 < 8u) ? (in_ng - g0) : 8u;
      auto fold_one = [&](uint32_t s) __attribute__((always_inline)) {
        const float du0 = sh.k.du[buf][sub_t][s][g_row], du1 = sh.k.du[buf][sub_t][s][g_row + 8u];
        au[0] = fmaf(du0, sh.k.pu[buf][sub_t][s][0][lane], au[0]);
        au[1] = fmaf(du0, sh.k.pu[buf][sub_t][s][1][lane], au[1]);
        au[2] = fmaf(du1, sh.k.pu[buf][sub_t][s][2][lane], au[2]);
        au[3] = fmaf(du1, sh.k.pu[buf][sub_t][s][3][lane], au[3]);
        if constexpr (!N8) {
          au[4] = fmaf(du0, sh.k.pu[buf][sub_t][s][4][lane], au[4]);
          au[5] = fmaf(du0, sh.k.pu[buf][sub_t][s][5][lane], au[5]);
          au[6] = fmaf(du1, sh.k.pu[buf][sub_t][s][6][lane], au[6]);
          au[7] = fmaf(du1, sh.k.pu[buf][sub_t][s][7][lane], au[7]);
        }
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
  __syncthreads();
  if (kw == 0u) {
    const uint32_t r0 = sub_t * 16u + g_row;
    if (ok0) {
      sh.sw[dt0][r0] = crelu2_act(au[0], clamp_scale, inv_clamp, false, 1.0f);
      sh.sw[dt0][r0 + 8u] = crelu2_act(au[2], clamp_scale, inv_clamp, false, 1.0f);
    }
    if (ok1) {
      sh.sw[dt1][r0] = crelu2_act(au[1], clamp_scale, inv_clamp, false, 1.0f);
      sh.sw[dt1][r0 + 8u] = crelu2_act(au[3], clamp_scale, inv_clamp, false, 1.0f);
    }
    if constexpr (!N8) {
      if (ok2) {
        sh.sw[dt2][r0] = crelu2_act(au[4], clamp_scale, inv_clamp, false, 1.0f);
        sh.sw[dt2][r0 + 8u] = crelu2_act(au[6], clamp_scale, inv_clamp, false, 1.0f);
      }
      if (ok3) {
        sh.sw[dt3][r0] = crelu2_act(au[5], clamp_scale, inv_clamp, false, 1.0f);
        sh.sw[dt3][r0 + 8u] = crelu2_act(au[7], clamp_scale, inv_clamp, false, 1.0f);
      }
    }
  }
  __syncthreads();
  if (wave < n_tok) {
    const float v = rht32(sh.sw[wave][lane], lane, og * kGroup);
    float sx = 0.0f;
    quant_pack_wave_i4(v, lane, false, (uint32_t*) (oaq + (uint64_t) wave * out_cols_b + og * 16u), sx);
    if (lane == 0u) oasx[(uint64_t) wave * out_ng + og] = sx;
  }
}

template <bool N8>
__global__ __launch_bounds__(64) void w4a4_mat_crelu2_small_cuda(
    const uint8_t* __restrict__ wu, uint32_t in_ng, uint32_t out_ng, uint32_t n_tok, const uint8_t* __restrict__ iaq,
    const float* __restrict__ iasx, float clamp_scale, float inv_clamp, uint8_t* __restrict__ oaq,
    float* __restrict__ oasx) {
  constexpr int kE = N8 ? 4 : 8;
  __shared__ float sh_buf[N8 ? 8 : 16][32];
  const uint32_t og = blockIdx.x, tid = threadIdx.x, wave = tid >> 5, lane = tid & 31u;
  const uint32_t g_row = lane >> 2, q_col = lane & 3u;
  const uint32_t gtile = og * 2u + wave;
  const uint32_t in_cols_b = in_ng * 16u, out_cols_b = out_ng * 16u;
  const uint8_t* wup = wu + (uint64_t) gtile * in_ng * kSubTileBytes;
  const uint32_t sc_off0 = ((g_row & 1u) * 8u + (g_row >> 1)) * 2u;
  const uint32_t t_lo = g_row, t_hi = 8u + g_row;
  const bool ok_lo = t_lo < n_tok, ok_hi = !N8 && (t_hi < n_tok);
  const uint32_t dt0 = 2u * q_col, dt1 = dt0 + 1u, dt2 = 8u + dt0, dt3 = dt2 + 1u;
  const bool ok0 = dt0 < n_tok, ok1 = dt1 < n_tok, ok2 = !N8 && (dt2 < n_tok), ok3 = !N8 && (dt3 < n_tok);

  float au[kE] = {};
  auto step_g = [&](const uint8_t* sub, uint32_t g) __attribute__((always_inline)) {
    const W4A32 af = w4a4_load_a32(sub, g_row, q_col);
    const float d0 = (float) (*(const _Float16*) (sub + 256u + sc_off0));
    const float d1 = (float) (*(const _Float16*) (sub + 256u + sc_off0 + 8u));
    const uint32_t x_lo = ok_lo ? *(const uint32_t*) (iaq + (uint64_t) t_lo * in_cols_b + g * 16u + q_col * 4u) : 0u;
    const float sx0 = ok0 ? iasx[(uint64_t) dt0 * in_ng + g] : 0.0f;
    const float sx1 = ok1 ? iasx[(uint64_t) dt1 * in_ng + g] : 0.0f;
    if constexpr (N8) {
      const osmos_i4 id = w4a4_mma_s8_k32_n8(af, w4a4_unpack_b32_n8(x_lo));
      au[0] = sub_accum(au[0], d0, sx0, id[0]);
      au[1] = sub_accum(au[1], d0, sx1, id[1]);
      au[2] = sub_accum(au[2], d1, sx0, id[2]);
      au[3] = sub_accum(au[3], d1, sx1, id[3]);
    } else {
      const uint32_t x_hi = ok_hi ? *(const uint32_t*) (iaq + (uint64_t) t_hi * in_cols_b + g * 16u + q_col * 4u) : 0u;
      const osmos_i8 id = w4a4_mma_s8_k32(af, w4a4_unpack_b32(x_lo, x_hi));
      const float sx2 = ok2 ? iasx[(uint64_t) dt2 * in_ng + g] : 0.0f;
      const float sx3 = ok3 ? iasx[(uint64_t) dt3 * in_ng + g] : 0.0f;
      au[0] = sub_accum(au[0], d0, sx0, id[0]);
      au[1] = sub_accum(au[1], d0, sx1, id[1]);
      au[2] = sub_accum(au[2], d1, sx0, id[2]);
      au[3] = sub_accum(au[3], d1, sx1, id[3]);
      au[4] = sub_accum(au[4], d0, sx2, id[4]);
      au[5] = sub_accum(au[5], d0, sx3, id[5]);
      au[6] = sub_accum(au[6], d1, sx2, id[6]);
      au[7] = sub_accum(au[7], d1, sx3, id[7]);
    }
  };
  uint32_t g = 0u;
  for (; g + 2u <= in_ng; g += 2u) {
    const uint8_t* sub0 = wup + (uint64_t) g * kSubTileBytes;
    step_g(sub0, g);
    step_g(sub0 + kSubTileBytes, g + 1u);
  }
  if (g < in_ng) step_g(wup + (uint64_t) g * kSubTileBytes, g);

  const uint32_t r0 = wave * 16u + g_row;
  if (ok0) {
    sh_buf[dt0][r0] = crelu2_act(au[0], clamp_scale, inv_clamp, false, 1.0f);
    sh_buf[dt0][r0 + 8u] = crelu2_act(au[2], clamp_scale, inv_clamp, false, 1.0f);
  }
  if (ok1) {
    sh_buf[dt1][r0] = crelu2_act(au[1], clamp_scale, inv_clamp, false, 1.0f);
    sh_buf[dt1][r0 + 8u] = crelu2_act(au[3], clamp_scale, inv_clamp, false, 1.0f);
  }
  if constexpr (!N8) {
    if (ok2) {
      sh_buf[dt2][r0] = crelu2_act(au[4], clamp_scale, inv_clamp, false, 1.0f);
      sh_buf[dt2][r0 + 8u] = crelu2_act(au[6], clamp_scale, inv_clamp, false, 1.0f);
    }
    if (ok3) {
      sh_buf[dt3][r0] = crelu2_act(au[5], clamp_scale, inv_clamp, false, 1.0f);
      sh_buf[dt3][r0 + 8u] = crelu2_act(au[7], clamp_scale, inv_clamp, false, 1.0f);
    }
  }
  __syncthreads();
  const uint32_t col_base = og * kGroup;
  for (uint32_t lt = wave; lt < n_tok; lt += 2u) {
    const float v = rht32(sh_buf[lt][lane], lane, col_base);
    float sx = 0.0f;
    quant_pack_wave_i4(v, lane, false, (uint32_t*) (oaq + (uint64_t) lt * out_cols_b + og * 16u), sx);
    if (lane == 0u) oasx[(uint64_t) lt * out_ng + og] = sx;
  }
}

template <int RN, int CH, int SWIZ>
__global__ __launch_bounds__(256) void w4a4_mat_crelu2_wmma_cuda(
    const uint8_t* __restrict__ wu, uint32_t in_ng, uint32_t out_ng, uint32_t n_tok, const uint8_t* __restrict__ iaq,
    const float* __restrict__ iasx, float clamp_scale, float inv_clamp, uint8_t* __restrict__ oaq,
    float* __restrict__ oasx) {
  constexpr int BN = RN * 16;
  constexpr uint32_t kNVec = (uint32_t) (BN * CH + 255u) / 256u;
  constexpr uint32_t kNSx = (uint32_t) (BN * CH + 255u) / 256u;

  __shared__ union {
    struct {
      uint4 sB[2][CH][BN + 1];
      float sSx[2][CH][BN + 2];
    } k;
    float out[16][128];
  } sh;

  uint32_t bx = blockIdx.x, by = blockIdx.y;
  swizzle_cta<SWIZ>(bx, by);

  const uint32_t tid = threadIdx.x, wave = tid >> 5, lane = tid & 31u;
  const uint32_t g_row = lane >> 2, q_col = lane & 3u;
  const uint32_t gtile = bx * 8u + wave;
  const uint32_t n_tiles = out_ng * 2u;
  const uint32_t tok_cta = by * (uint32_t) BN;
  const uint32_t in_cols_b = in_ng * 16u, out_cols_b = out_ng * 16u;
  const bool full_n = tok_cta + (uint32_t) BN <= n_tok;
  const uint8_t* wup = (gtile < n_tiles) ? (wu + (uint64_t) gtile * in_ng * kSubTileBytes) : nullptr;
  const uint32_t sc_off0 = ((g_row & 1u) * 8u + (g_row >> 1)) * 2u;

  osmos_f8 au[RN] = {};
  const uint32_t n_stages = in_ng / (uint32_t) CH;

  if (n_stages > 0u) {
#pragma unroll
    for (uint32_t k = 0u; k < kNVec; k++) {
      const uint32_t idx = tid + k * 256u;
      if (idx < (uint32_t) (BN * CH)) {
        const uint32_t t_cta = idx / (uint32_t) CH, ch = idx % (uint32_t) CH, gt = tok_cta + t_cta;
        sh.k.sB[0][ch][t_cta] = (full_n || gt < n_tok) ? *(const uint4*) (iaq + (uint64_t) gt * in_cols_b + ch * 16u)
                                                       : make_uint4(0u, 0u, 0u, 0u);
      }
    }
#pragma unroll
    for (uint32_t k = 0u; k < kNSx; k++) {
      const uint32_t idx = tid + k * 256u;
      if (idx < (uint32_t) (BN * CH)) {
        const uint32_t t_cta = idx / (uint32_t) CH, ch = idx % (uint32_t) CH, gt = tok_cta + t_cta;
        sh.k.sSx[0][ch][t_cta] = (full_n || gt < n_tok) ? iasx[(uint64_t) gt * in_ng + ch] : 0.0f;
      }
    }
    __syncthreads();

    for (uint32_t st_i = 0u; st_i < n_stages; st_i++) {
      const int cur = (int) (st_i & 1u);
      const uint32_t g0 = st_i * (uint32_t) CH;

      W4A32 af_all[CH];
      float d0_all[CH], d1_all[CH];
      if (wup) {
        const uint8_t* sub0 = wup + (uint64_t) g0 * kSubTileBytes;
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
            const uint32_t t_cta = idx / (uint32_t) CH, ch = idx % (uint32_t) CH, gt = tok_cta + t_cta;
            p_xv[k] = (full_n || gt < n_tok) ? *(const uint4*) (iaq + (uint64_t) gt * in_cols_b + (ng0 + ch) * 16u)
                                             : make_uint4(0u, 0u, 0u, 0u);
          }
        }
#pragma unroll
        for (uint32_t k = 0u; k < kNSx; k++) {
          const uint32_t idx = tid + k * 256u;
          if (idx < (uint32_t) (BN * CH)) {
            const uint32_t t_cta = idx / (uint32_t) CH, ch = idx % (uint32_t) CH, gt = tok_cta + t_cta;
            p_sx[k] = (full_n || gt < n_tok) ? iasx[(uint64_t) gt * in_ng + ng0 + ch] : 0.0f;
          }
        }
      }

      if (wup) {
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
            au[rn][0] = sub_accum(au[rn][0], d0, sx01.x, id[0]);
            au[rn][1] = sub_accum(au[rn][1], d0, sx01.y, id[1]);
            au[rn][2] = sub_accum(au[rn][2], d1, sx01.x, id[2]);
            au[rn][3] = sub_accum(au[rn][3], d1, sx01.y, id[3]);
            au[rn][4] = sub_accum(au[rn][4], d0, sx23.x, id[4]);
            au[rn][5] = sub_accum(au[rn][5], d0, sx23.y, id[5]);
            au[rn][6] = sub_accum(au[rn][6], d1, sx23.x, id[6]);
            au[rn][7] = sub_accum(au[rn][7], d1, sx23.y, id[7]);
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

  if (wup) {
    for (uint32_t g = n_stages * (uint32_t) CH; g < in_ng; g++) {
      const uint8_t* sub = wup + (uint64_t) g * kSubTileBytes;
      const W4A32 af = w4a4_load_a32(sub, g_row, q_col);
      const float d0 = (float) (*(const _Float16*) (sub + 256u + sc_off0));
      const float d1 = (float) (*(const _Float16*) (sub + 256u + sc_off0 + 8u));
#pragma unroll
      for (int rn = 0; rn < RN; rn++) {
        const uint32_t tb0 = tok_cta + (uint32_t) rn * kTile;
        const uint32_t t_lo = tb0 + g_row, t_hi = tb0 + 8u + g_row;
        const uint32_t x_lo =
            (full_n || t_lo < n_tok) ? *(const uint32_t*) (iaq + (uint64_t) t_lo * in_cols_b + g * 16u + q_col * 4u) : 0u;
        const uint32_t x_hi =
            (full_n || t_hi < n_tok) ? *(const uint32_t*) (iaq + (uint64_t) t_hi * in_cols_b + g * 16u + q_col * 4u) : 0u;
        const osmos_i8 id = w4a4_mma_s8_k32(af, w4a4_unpack_b32(x_lo, x_hi));
        const uint32_t dt0 = tb0 + 2u * q_col, dt1 = dt0 + 1u, dt2 = tb0 + 8u + 2u * q_col, dt3 = dt2 + 1u;
        const float sx0 = (full_n || dt0 < n_tok) ? iasx[(uint64_t) dt0 * in_ng + g] : 0.0f;
        const float sx1 = (full_n || dt1 < n_tok) ? iasx[(uint64_t) dt1 * in_ng + g] : 0.0f;
        const float sx2 = (full_n || dt2 < n_tok) ? iasx[(uint64_t) dt2 * in_ng + g] : 0.0f;
        const float sx3 = (full_n || dt3 < n_tok) ? iasx[(uint64_t) dt3 * in_ng + g] : 0.0f;
        au[rn][0] = sub_accum(au[rn][0], d0, sx0, id[0]);
        au[rn][1] = sub_accum(au[rn][1], d0, sx1, id[1]);
        au[rn][2] = sub_accum(au[rn][2], d1, sx0, id[2]);
        au[rn][3] = sub_accum(au[rn][3], d1, sx1, id[3]);
        au[rn][4] = sub_accum(au[rn][4], d0, sx2, id[4]);
        au[rn][5] = sub_accum(au[rn][5], d0, sx3, id[5]);
        au[rn][6] = sub_accum(au[rn][6], d1, sx2, id[6]);
        au[rn][7] = sub_accum(au[rn][7], d1, sx3, id[7]);
      }
    }
  }

  __syncthreads();
#pragma unroll
  for (int rn = 0; rn < RN; rn++) {
    const uint32_t t0 = tok_cta + (uint32_t) rn * kTile;
    if (t0 >= n_tok) break;
    if (wup) {
      const uint32_t wr0 = wave * 16u + g_row;
      sh.out[2u * q_col][wr0] = crelu2_act(au[rn][0], clamp_scale, inv_clamp, false, 1.0f);
      sh.out[2u * q_col + 1u][wr0] = crelu2_act(au[rn][1], clamp_scale, inv_clamp, false, 1.0f);
      sh.out[2u * q_col][wr0 + 8u] = crelu2_act(au[rn][2], clamp_scale, inv_clamp, false, 1.0f);
      sh.out[2u * q_col + 1u][wr0 + 8u] = crelu2_act(au[rn][3], clamp_scale, inv_clamp, false, 1.0f);
      sh.out[8u + 2u * q_col][wr0] = crelu2_act(au[rn][4], clamp_scale, inv_clamp, false, 1.0f);
      sh.out[8u + 2u * q_col + 1u][wr0] = crelu2_act(au[rn][5], clamp_scale, inv_clamp, false, 1.0f);
      sh.out[8u + 2u * q_col][wr0 + 8u] = crelu2_act(au[rn][6], clamp_scale, inv_clamp, false, 1.0f);
      sh.out[8u + 2u * q_col + 1u][wr0 + 8u] = crelu2_act(au[rn][7], clamp_scale, inv_clamp, false, 1.0f);
    }
    __syncthreads();
#pragma unroll
    for (uint32_t tp = 0u; tp < 2u; tp++) {
      const uint32_t lt = tp * 8u + wave;
      const uint32_t gt = t0 + lt;
      if (full_n || gt < n_tok) {
#pragma unroll
        for (uint32_t gi = 0u; gi < 4u; gi++) {
          const uint32_t og = bx * 4u + gi;
          if (og < out_ng) {
            const float v = rht32(sh.out[lt][gi * 32u + lane], lane, og * kGroup);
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

template <bool Allow16>
__global__ __launch_bounds__(64) void w4a4_group_crelu2_small_cuda(
    const void* const* __restrict__ wu, const int32_t* __restrict__ cnt, const int32_t* __restrict__ xrow,
    const int32_t* __restrict__ xin, uint32_t in_ng, uint32_t out_ng, const uint8_t* __restrict__ iaq,
    const float* __restrict__ iasx, float clamp_scale, float inv_clamp, const float* __restrict__ scale,
    uint8_t* __restrict__ oaq, float* __restrict__ oasx, int32_t hi) {
  const uint32_t m = blockIdx.y;
  const int32_t cm_i = cnt[m];
  if (cm_i <= 0 || cm_i > hi) return;
  const uint32_t cm = (uint32_t) cm_i;

  __shared__ float sh_buf[Allow16 ? 16 : 8][32];

  const uint32_t og = blockIdx.x, tid = threadIdx.x, wave = tid >> 5, lane = tid & 31u;
  const uint32_t gtile = og * 2u + wave;
  const uint32_t base_row = (uint32_t) xrow[m];
  const uint32_t in_cols_b = in_ng * 16u, out_cols_b = out_ng * 16u;
  const uint8_t* wup = (const uint8_t*) wu[m] + (uint64_t) gtile * in_ng * kSubTileBytes;
  const uint32_t col_base = og * kGroup;
  const bool has_sc = scale != nullptr;

  if (cm == 1u) {
    const uint32_t lr = lane & 15u, hf = lane >> 4;
    const uint32_t in_tok = xin ? (uint32_t) xin[base_row] : base_row;
    const float au =
        tile_dot1(wup, in_ng, iaq + (uint64_t) in_tok * in_cols_b, iasx + (uint64_t) in_tok * in_ng, lr, hf);
    if (hf == 0u) {
      const float sc = has_sc ? scale[base_row] : 1.0f;
      sh_buf[0][wave * 16u + lr] = crelu2_act(au, clamp_scale, inv_clamp, has_sc, sc);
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
  const uint32_t r0 = wave * 16u + g_row;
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
    float au[4] = {};
    auto step_g = [&](const uint8_t* sub, uint32_t g) __attribute__((always_inline)) {
      const W4A32 af = w4a4_load_a32(sub, g_row, q_col);
      const float d0 = (float) (*(const _Float16*) (sub + 256u + sc_off0));
      const float d1 = (float) (*(const _Float16*) (sub + 256u + sc_off0 + 8u));
      const uint32_t x_lo = ok_lo ? *(const uint32_t*) (aq_lo + g * 16u) : 0u;
      const osmos_i4 id = w4a4_mma_s8_k32_n8(af, w4a4_unpack_b32_n8(x_lo));
      const float sx0 = ok0 ? sx_d0[g] : 0.0f;
      const float sx1 = ok1 ? sx_d1[g] : 0.0f;
      au[0] = sub_accum(au[0], d0, sx0, id[0]);
      au[1] = sub_accum(au[1], d0, sx1, id[1]);
      au[2] = sub_accum(au[2], d1, sx0, id[2]);
      au[3] = sub_accum(au[3], d1, sx1, id[3]);
    };
    uint32_t g = 0u;
    for (; g + 2u <= in_ng; g += 2u) {
      const uint8_t* sub0 = wup + (uint64_t) g * kSubTileBytes;
      step_g(sub0, g);
      step_g(sub0 + kSubTileBytes, g + 1u);
    }
    if (g < in_ng) step_g(wup + (uint64_t) g * kSubTileBytes, g);
    if (ok0) {
      const float sc0 = has_sc ? scale[base_row + dt0] : 1.0f;
      sh_buf[dt0][r0] = crelu2_act(au[0], clamp_scale, inv_clamp, has_sc, sc0);
      sh_buf[dt0][r0 + 8u] = crelu2_act(au[2], clamp_scale, inv_clamp, has_sc, sc0);
    }
    if (ok1) {
      const float sc1 = has_sc ? scale[base_row + dt1] : 1.0f;
      sh_buf[dt1][r0] = crelu2_act(au[1], clamp_scale, inv_clamp, has_sc, sc1);
      sh_buf[dt1][r0 + 8u] = crelu2_act(au[3], clamp_scale, inv_clamp, has_sc, sc1);
    }
    __syncthreads();
    for (uint32_t lt = wave; lt < cm; lt += 2u) {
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

    osmos_f8 au = {};
    auto step_g = [&](const uint8_t* sub, uint32_t g) __attribute__((always_inline)) {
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
      au[0] = sub_accum(au[0], d0, sx0, id[0]);
      au[1] = sub_accum(au[1], d0, sx1, id[1]);
      au[2] = sub_accum(au[2], d1, sx0, id[2]);
      au[3] = sub_accum(au[3], d1, sx1, id[3]);
      au[4] = sub_accum(au[4], d0, sx2, id[4]);
      au[5] = sub_accum(au[5], d0, sx3, id[5]);
      au[6] = sub_accum(au[6], d1, sx2, id[6]);
      au[7] = sub_accum(au[7], d1, sx3, id[7]);
    };
    uint32_t g = 0u;
    for (; g + 2u <= in_ng; g += 2u) {
      const uint8_t* sub0 = wup + (uint64_t) g * kSubTileBytes;
      step_g(sub0, g);
      step_g(sub0 + kSubTileBytes, g + 1u);
    }
    if (g < in_ng) step_g(wup + (uint64_t) g * kSubTileBytes, g);
    if (ok0) {
      const float sc0 = has_sc ? scale[base_row + dt0] : 1.0f;
      sh_buf[dt0][r0] = crelu2_act(au[0], clamp_scale, inv_clamp, has_sc, sc0);
      sh_buf[dt0][r0 + 8u] = crelu2_act(au[2], clamp_scale, inv_clamp, has_sc, sc0);
    }
    if (ok1) {
      const float sc1 = has_sc ? scale[base_row + dt1] : 1.0f;
      sh_buf[dt1][r0] = crelu2_act(au[1], clamp_scale, inv_clamp, has_sc, sc1);
      sh_buf[dt1][r0 + 8u] = crelu2_act(au[3], clamp_scale, inv_clamp, has_sc, sc1);
    }
    if (ok2) {
      const float sc2 = has_sc ? scale[base_row + dt2] : 1.0f;
      sh_buf[dt2][r0] = crelu2_act(au[4], clamp_scale, inv_clamp, has_sc, sc2);
      sh_buf[dt2][r0 + 8u] = crelu2_act(au[6], clamp_scale, inv_clamp, has_sc, sc2);
    }
    if (ok3) {
      const float sc3 = has_sc ? scale[base_row + dt3] : 1.0f;
      sh_buf[dt3][r0] = crelu2_act(au[5], clamp_scale, inv_clamp, has_sc, sc3);
      sh_buf[dt3][r0 + 8u] = crelu2_act(au[7], clamp_scale, inv_clamp, has_sc, sc3);
    }
    __syncthreads();
    for (uint32_t lt = wave; lt < cm; lt += 2u) {
      const uint32_t gt = base_row + lt;
      const float v = rht32(sh_buf[lt][lane], lane, col_base);
      float sx = 0.0f;
      quant_pack_wave_i4(v, lane, false, (uint32_t*) (oaq + (uint64_t) gt * out_cols_b + og * 16u), sx);
      if (lane == 0u) oasx[(uint64_t) gt * out_ng + og] = sx;
    }
  }
}

template <int RN, int CH>
__global__ __launch_bounds__(256) void w4a4_group_crelu2_blds_cuda(
    const void* const* __restrict__ wu, const int32_t* __restrict__ cnt, const int32_t* __restrict__ xrow,
    const int32_t* __restrict__ xin, uint32_t in_ng, uint32_t out_ng, const uint8_t* __restrict__ iaq,
    const float* __restrict__ iasx, float clamp_scale, float inv_clamp, const float* __restrict__ scale,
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
    float out[16][128];
  } sh;
  __shared__ uint32_t sIn[BN];

  const uint32_t tid = threadIdx.x, wave = tid >> 5, lane = tid & 31u;
  const uint32_t g_row = lane >> 2, q_col = lane & 3u;
  const uint32_t gtile = blockIdx.x * 8u + wave;
  const uint32_t n_tiles = out_ng * 2u;
  const uint32_t base_row = (uint32_t) xrow[m];
  const uint32_t in_cols_b = in_ng * 16u, out_cols_b = out_ng * 16u;
  const bool full_n = tok_cta + (uint32_t) BN <= cm;
  const uint8_t* wup = (gtile < n_tiles) ? ((const uint8_t*) wu[m] + (uint64_t) gtile * in_ng * kSubTileBytes) : nullptr;
  const uint32_t sc_off0 = ((g_row & 1u) * 8u + (g_row >> 1)) * 2u;

  if (tid < (uint32_t) BN) {
    const uint32_t lt = tok_cta + tid;
    sIn[tid] = (lt < cm) ? (xin ? (uint32_t) xin[base_row + lt] : (base_row + lt)) : 0u;
  }
  __syncthreads();

  osmos_f8 au[RN] = {};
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
      if (wup) {
        const uint8_t* sub0 = wup + (uint64_t) g0 * kSubTileBytes;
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

      if (wup) {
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
            au[rn][0] = sub_accum(au[rn][0], d0, sx01.x, id[0]);
            au[rn][1] = sub_accum(au[rn][1], d0, sx01.y, id[1]);
            au[rn][2] = sub_accum(au[rn][2], d1, sx01.x, id[2]);
            au[rn][3] = sub_accum(au[rn][3], d1, sx01.y, id[3]);
            au[rn][4] = sub_accum(au[rn][4], d0, sx23.x, id[4]);
            au[rn][5] = sub_accum(au[rn][5], d0, sx23.y, id[5]);
            au[rn][6] = sub_accum(au[rn][6], d1, sx23.x, id[6]);
            au[rn][7] = sub_accum(au[rn][7], d1, sx23.y, id[7]);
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

  if (wup) {
    for (uint32_t g = n_stages * (uint32_t) CH; g < in_ng; g++) {
      const uint8_t* sub = wup + (uint64_t) g * kSubTileBytes;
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
        au[rn][0] = sub_accum(au[rn][0], d0, sx0, id[0]);
        au[rn][1] = sub_accum(au[rn][1], d0, sx1, id[1]);
        au[rn][2] = sub_accum(au[rn][2], d1, sx0, id[2]);
        au[rn][3] = sub_accum(au[rn][3], d1, sx1, id[3]);
        au[rn][4] = sub_accum(au[rn][4], d0, sx2, id[4]);
        au[rn][5] = sub_accum(au[rn][5], d0, sx3, id[5]);
        au[rn][6] = sub_accum(au[rn][6], d1, sx2, id[6]);
        au[rn][7] = sub_accum(au[rn][7], d1, sx3, id[7]);
      }
    }
  }

  __syncthreads();
  const bool has_sc = scale != nullptr;
#pragma unroll
  for (int rn = 0; rn < RN; rn++) {
    const uint32_t t0 = tok_cta + (uint32_t) rn * kTile;
    if (t0 >= cm) break;
    if (wup) {
      const uint32_t wr0 = wave * 16u + g_row;
      const uint32_t lt0 = 2u * q_col, lt1 = lt0 + 1u, lt2 = 8u + lt0, lt3 = lt2 + 1u;
      const float sc0 = (has_sc && (full_n || t0 + lt0 < cm)) ? scale[base_row + t0 + lt0] : 1.0f;
      const float sc1 = (has_sc && (full_n || t0 + lt1 < cm)) ? scale[base_row + t0 + lt1] : 1.0f;
      const float sc2 = (has_sc && (full_n || t0 + lt2 < cm)) ? scale[base_row + t0 + lt2] : 1.0f;
      const float sc3 = (has_sc && (full_n || t0 + lt3 < cm)) ? scale[base_row + t0 + lt3] : 1.0f;
      sh.out[lt0][wr0] = crelu2_act(au[rn][0], clamp_scale, inv_clamp, has_sc, sc0);
      sh.out[lt1][wr0] = crelu2_act(au[rn][1], clamp_scale, inv_clamp, has_sc, sc1);
      sh.out[lt0][wr0 + 8u] = crelu2_act(au[rn][2], clamp_scale, inv_clamp, has_sc, sc0);
      sh.out[lt1][wr0 + 8u] = crelu2_act(au[rn][3], clamp_scale, inv_clamp, has_sc, sc1);
      sh.out[lt2][wr0] = crelu2_act(au[rn][4], clamp_scale, inv_clamp, has_sc, sc2);
      sh.out[lt3][wr0] = crelu2_act(au[rn][5], clamp_scale, inv_clamp, has_sc, sc3);
      sh.out[lt2][wr0 + 8u] = crelu2_act(au[rn][6], clamp_scale, inv_clamp, has_sc, sc2);
      sh.out[lt3][wr0 + 8u] = crelu2_act(au[rn][7], clamp_scale, inv_clamp, has_sc, sc3);
    }
    __syncthreads();
#pragma unroll
    for (uint32_t tp = 0u; tp < 2u; tp++) {
      const uint32_t lt = tp * 8u + wave;
      const uint32_t ct = t0 + lt;
      if (full_n || ct < cm) {
        const uint32_t gt = base_row + ct;
#pragma unroll
        for (uint32_t gi = 0u; gi < 4u; gi++) {
          const uint32_t og = blockIdx.x * 4u + gi;
          if (og < out_ng) {
            const float v = rht32(sh.out[lt][gi * 32u + lane], lane, og * kGroup);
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

bool w4a4_mat_crelu2(const void* wu, uint32_t rows, uint32_t cols, const W4a4Act* in_act, uint32_t n, float clamp_scale,
                     const W4a4Act* out_act, void* stream) {
  if (!wu || !a16(wu) || !rows || (rows % kGroup) || !cols || (cols % kGroup) || !n ||
      !launches::pos_finite(clamp_scale) || (n > 32u && (n + 63u) / 64u > launches::kMaxGridY) ||
      !in_act || !in_act->q || !in_act->sx || !a16(in_act->q) || in_act->cols != cols || n > in_act->cap_rows ||
      !out_act || !out_act->q || !out_act->sx || !a16(out_act->q) || out_act->cols != rows || n > out_act->cap_rows ||
      !apart(in_act->q, w4a4_act_q_bytes(in_act->cap_rows, cols), out_act->q, w4a4_act_q_bytes(out_act->cap_rows, rows)) ||
      !apart(in_act->sx, w4a4_act_sx_bytes(in_act->cap_rows, cols), out_act->sx,
             w4a4_act_sx_bytes(out_act->cap_rows, rows)))
    return false;
  const uint32_t in_ng = cols / kGroup, out_ng = rows / kGroup;
  const float inv_clamp = 1.0f / clamp_scale;
#if defined(__CUDACC__)
  if (n == 1u) {
    w4a4_mat_crelu2_decode1_cuda<<<dim3(out_ng), dim3(256), 0, st(stream)>>>(
        (const uint8_t*) wu, in_ng, in_act->q, in_act->sx, clamp_scale, inv_clamp, out_act->q, out_act->sx);
    return ok();
  }
  if (n == 2u && out_ng <= 512u && in_ng >= 16u) {
    w4a4_mat_crelu2_dot2_cuda_ks16<<<dim3(out_ng), dim3(512), 0, st(stream)>>>(
        (const uint8_t*) wu, in_ng, out_ng, in_act->q, in_act->sx, clamp_scale, inv_clamp, out_act->q, out_act->sx);
    return ok();
  }
  if (n <= 8u) {
    if (out_ng <= 512u && in_ng >= 8u) {
      w4a4_mat_crelu2_small_cuda_ks8<true><<<dim3(out_ng), dim3(512), 0, st(stream)>>>(
          (const uint8_t*) wu, in_ng, out_ng, n, in_act->q, in_act->sx, clamp_scale, inv_clamp, out_act->q, out_act->sx);
      return ok();
    }
    w4a4_mat_crelu2_small_cuda<true><<<dim3(out_ng), dim3(64), 0, st(stream)>>>(
        (const uint8_t*) wu, in_ng, out_ng, n, in_act->q, in_act->sx, clamp_scale, inv_clamp, out_act->q, out_act->sx);
    return ok();
  }
  if (n <= 16u) {
    if (out_ng <= 512u && in_ng >= 8u) {
      w4a4_mat_crelu2_small_cuda_ks8<false><<<dim3(out_ng), dim3(512), 0, st(stream)>>>(
          (const uint8_t*) wu, in_ng, out_ng, n, in_act->q, in_act->sx, clamp_scale, inv_clamp, out_act->q, out_act->sx);
      return ok();
    }
    w4a4_mat_crelu2_small_cuda<false><<<dim3(out_ng), dim3(64), 0, st(stream)>>>(
        (const uint8_t*) wu, in_ng, out_ng, n, in_act->q, in_act->sx, clamp_scale, inv_clamp, out_act->q, out_act->sx);
    return ok();
  }
  const uint32_t gx = (out_ng + 3u) / 4u;
  if (n <= 32u) {
    w4a4_mat_crelu2_wmma_cuda<2, 4, 8><<<dim3(gx, (n + 31u) / 32u), dim3(256), 0, st(stream)>>>(
        (const uint8_t*) wu, in_ng, out_ng, n, in_act->q, in_act->sx, clamp_scale, inv_clamp, out_act->q, out_act->sx);
    return ok();
  }
  w4a4_mat_crelu2_wmma_cuda<4, 4, 16><<<dim3(gx, (n + 63u) / 64u), dim3(256), 0, st(stream)>>>(
      (const uint8_t*) wu, in_ng, out_ng, n, in_act->q, in_act->sx, clamp_scale, inv_clamp, out_act->q, out_act->sx);
  return ok();
#else
  const uint32_t gx = (out_ng + 3u) / 4u;
  if (n == 1u) {
    w4a4_mat_crelu2_decode1<<<dim3(gx), dim3(256), 0, st(stream)>>>(
        (const uint8_t*) wu, in_ng, out_ng, in_act->q, in_act->sx, clamp_scale, inv_clamp, out_act->q, out_act->sx);
    return ok();
  }
  if (n <= 16u) {
    w4a4_mat_crelu2_small<<<dim3(gx), dim3(256), 0, st(stream)>>>(
        (const uint8_t*) wu, in_ng, out_ng, n, in_act->q, in_act->sx, clamp_scale, inv_clamp, out_act->q, out_act->sx);
    return ok();
  }
  if (n <= 32u) {
    w4a4_mat_crelu2_wmma<2, 4, 4><<<dim3(gx, (n + 31u) / 32u), dim3(256), 0, st(stream)>>>(
        (const uint8_t*) wu, in_ng, out_ng, n, in_act->q, in_act->sx, clamp_scale, inv_clamp, out_act->q, out_act->sx);
    return ok();
  }
  w4a4_mat_crelu2_wmma<4, 4, 4><<<dim3(gx, (n + 63u) / 64u), dim3(256), 0, st(stream)>>>(
      (const uint8_t*) wu, in_ng, out_ng, n, in_act->q, in_act->sx, clamp_scale, inv_clamp, out_act->q, out_act->sx);
  return ok();
#endif
}

bool w4a4_group_up_crelu2(const void* const* wu, const int32_t* cnt, const int32_t* xrow, const int32_t* xin,
                          uint32_t n_mat, uint32_t max_cnt, uint32_t rows, uint32_t cols, const W4a4Act* in_act,
                          float clamp_scale, const float* scale, const W4a4Act* out_act, void* stream) {
  if (!wu || !cnt || !xrow || !n_mat || n_mat > launches::kMaxGridY || !max_cnt || !rows || (rows % kGroup) || !cols ||
      (cols % kGroup) || !launches::pos_finite(clamp_scale) ||
      (max_cnt > (uint32_t) kCntMid && (max_cnt + 63u) / 64u > launches::kMaxGridY) ||
      !in_act || !in_act->q || !in_act->sx || !a16(in_act->q) ||
      !in_act->cap_rows || in_act->cols != cols || !out_act || !out_act->q || !out_act->sx || !a16(out_act->q) ||
      !out_act->cap_rows || out_act->cols != rows ||
      !apart(in_act->q, w4a4_act_q_bytes(in_act->cap_rows, cols), out_act->q, w4a4_act_q_bytes(out_act->cap_rows, rows)) ||
      !apart(in_act->sx, w4a4_act_sx_bytes(in_act->cap_rows, cols), out_act->sx,
             w4a4_act_sx_bytes(out_act->cap_rows, rows)))
    return false;
  const uint32_t in_ng = cols / kGroup, out_ng = rows / kGroup;
  const uint32_t gx = (out_ng + 3u) / 4u;
  const float inv_clamp = 1.0f / clamp_scale;
  const hipStream_t s = st(stream);
  if (max_cnt == 1u) {
    w4a4_group_crelu2_decode1_kernel<<<dim3(gx, n_mat), dim3(256), 0, s>>>(
        wu, cnt, xrow, xin, in_ng, out_ng, in_act->q, in_act->sx, clamp_scale, inv_clamp, scale, out_act->q,
        out_act->sx);
    return ok();
  }
#if defined(__CUDACC__)
  if (max_cnt <= 8u) {
    w4a4_group_crelu2_small_cuda<false><<<dim3(out_ng, n_mat), dim3(64), 0, s>>>(
        wu, cnt, xrow, xin, in_ng, out_ng, in_act->q, in_act->sx, clamp_scale, inv_clamp, scale, out_act->q,
        out_act->sx, (int32_t) max_cnt);
    return ok();
  }
  if (max_cnt <= (uint32_t) kCntSmall) {
    w4a4_group_crelu2_small_cuda<true><<<dim3(out_ng, n_mat), dim3(64), 0, s>>>(
        wu, cnt, xrow, xin, in_ng, out_ng, in_act->q, in_act->sx, clamp_scale, inv_clamp, scale, out_act->q,
        out_act->sx, (int32_t) max_cnt);
    return ok();
  }
  w4a4_group_crelu2_small_cuda<true><<<dim3(out_ng, n_mat), dim3(64), 0, s>>>(
      wu, cnt, xrow, xin, in_ng, out_ng, in_act->q, in_act->sx, clamp_scale, inv_clamp, scale, out_act->q, out_act->sx,
      kCntSmall);
  if (!ok()) return false;
  w4a4_group_crelu2_blds_cuda<2, 4><<<dim3(gx, 1u, n_mat), dim3(256), 0, s>>>(
      wu, cnt, xrow, xin, in_ng, out_ng, in_act->q, in_act->sx, clamp_scale, inv_clamp, scale, out_act->q, out_act->sx,
      kCntSmall + 1, kCntMid);
  if (!ok()) return false;
  if (max_cnt > (uint32_t) kCntMid) {
    w4a4_group_crelu2_blds_cuda<4, 4><<<dim3(gx, (max_cnt + 63u) / 64u, n_mat), dim3(256), 0, s>>>(
        wu, cnt, xrow, xin, in_ng, out_ng, in_act->q, in_act->sx, clamp_scale, inv_clamp, scale, out_act->q,
        out_act->sx, kCntMid + 1, INT_MAX);
    return ok();
  }
  return true;
#else
  if (max_cnt <= (uint32_t) kCntSmall) {
    w4a4_group_crelu2_small_kernel<<<dim3(gx, n_mat), dim3(256), 0, s>>>(
        wu, cnt, xrow, xin, in_ng, out_ng, in_act->q, in_act->sx, clamp_scale, inv_clamp, scale, out_act->q,
        out_act->sx, (int32_t) max_cnt);
    return ok();
  }
  w4a4_group_crelu2_small_kernel<<<dim3(gx, n_mat), dim3(256), 0, s>>>(
      wu, cnt, xrow, xin, in_ng, out_ng, in_act->q, in_act->sx, clamp_scale, inv_clamp, scale, out_act->q, out_act->sx,
      kCntSmall);
  if (!ok()) return false;
  w4a4_group_crelu2_blds_kernel<2, 4><<<dim3(gx, 1u, n_mat), dim3(256), 0, s>>>(
      wu, cnt, xrow, xin, in_ng, out_ng, in_act->q, in_act->sx, clamp_scale, inv_clamp, scale, out_act->q, out_act->sx,
      kCntSmall + 1, kCntMid);
  if (!ok()) return false;
  if (max_cnt > (uint32_t) kCntMid) {
    w4a4_group_crelu2_blds_kernel<4, 4><<<dim3(gx, (max_cnt + 63u) / 64u, n_mat), dim3(256), 0, s>>>(
        wu, cnt, xrow, xin, in_ng, out_ng, in_act->q, in_act->sx, clamp_scale, inv_clamp, scale, out_act->q,
        out_act->sx, kCntMid + 1, INT_MAX);
    return ok();
  }
  return true;
#endif
}

}  // extern "C"
