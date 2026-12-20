// Routed MoE 0-ULP M=1..4096 grouped W4A4 GEMM over resident W4H32 expert matrices (osmos/gpu/w4a4.h).
// Bit-identical to calling w4a4_mat per expert token (shared w4a4::dot16_i4 / osmos_wmma_i4 + w4a4::sub_accum).
#pragma clang fp contract(off)
#include <hip/hip_fp16.h>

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

// Shared 1-token burst-pipelined (8 groups in flight) dot16_i4 helper (0-ULP ascending g order).
__device__ inline float w4a4_tile_dot1(const uint8_t* wp, uint32_t ng, const uint8_t* aqp, const float* sxp, uint32_t r,
                                       uint32_t hf) {
  const uint32_t sc_off = 256u + ((r & 1u) * 8u + (r >> 1)) * 2u;
  float acc = 0.0f;
  uint32_t g0 = 0u;
  for (; g0 + 8u <= ng; g0 += 8u) {
    uint4 ww[4], xx[4];
    float dw[4], sx[4];
#pragma unroll
    for (uint32_t p = 0u; p < 4u; p++) {
      const uint32_t g = g0 + p * 2u + hf;
      const uint8_t* sub = wp + (uint64_t) g * kSubTileBytes;
      ww[p] = *(const uint4*) (sub + r * 16u);
      dw[p] = (float) (*(const _Float16*) (sub + sc_off));
      xx[p] = *(const uint4*) (aqp + g * 16u);
      sx[p] = sxp[g];
    }
#pragma unroll
    for (uint32_t p = 0u; p < 4u; p++) {
      const int32_t tot = dot16_i4(make_uint2(ww[p].x, ww[p].y), make_uint2(xx[p].x, xx[p].y)) +
                          dot16_i4(make_uint2(ww[p].z, ww[p].w), make_uint2(xx[p].z, xx[p].w));
      const float pv = __fmul_rn((float) tot, sx[p]);
      const float dw1 = osmos_shfl_xor_f(dw[p], 16), p1 = osmos_shfl_xor_f(pv, 16);
      if (hf == 0u) {
        acc = fmaf(dw[p], pv, acc);
        acc = fmaf(dw1, p1, acc);
      }
    }
  }
  for (; g0 < ng; g0 += 2u) {
    const uint32_t g = g0 + hf;
    float dw = 0.0f, p = 0.0f;
    if (g < ng) {
      const uint8_t* sub = wp + (uint64_t) g * kSubTileBytes;
      const uint4 ww = *(const uint4*) (sub + r * 16u);
      const uint4 xx = *(const uint4*) (aqp + g * 16u);
      const int32_t tot = dot16_i4(make_uint2(ww.x, ww.y), make_uint2(xx.x, xx.y)) +
                          dot16_i4(make_uint2(ww.z, ww.w), make_uint2(xx.z, xx.w));
      dw = (float) (*(const _Float16*) (sub + sc_off));
      p = __fmul_rn((float) tot, sxp[g]);
    }
    const float dw1 = osmos_shfl_xor_f(dw, 16), p1 = osmos_shfl_xor_f(p, 16);
    if (hf == 0u) {
      acc = fmaf(dw, p, acc);
      if (g0 + 1u < ng) acc = fmaf(dw1, p1, acc);
    }
  }
  return acc;
}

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
  const float acc = w4a4_tile_dot1(wp, ng, aq + (uint64_t) in_tok * cols_b, asx + (uint64_t) in_tok * ng, r, hf);
  if (hf == 0u) y[(uint64_t) out_row * ys + tile * kTile + r] = acc;
}

// max_cnt in 2..16 (verify / small-batch MoE): CTA-uniform cm==1 dot16_i4 fast path + CH=4 burst-pipelined iu4 WMMA.
__global__ __launch_bounds__(128) void w4a4_group_small_kernel(
    const void* const* __restrict__ w, const int32_t* __restrict__ cnt, const int32_t* __restrict__ xrow,
    const int32_t* __restrict__ xin, uint32_t n_tiles, uint32_t ng, const uint8_t* __restrict__ aq,
    const float* __restrict__ asx, float* __restrict__ y, uint32_t ys) {
  const uint32_t m = blockIdx.y;
  const int32_t cm = cnt[m];
  if (cm <= 0) return;
  const uint32_t wave = threadIdx.x >> 5, lane = threadIdx.x & 31u;
  const uint32_t hf = lane >> 4, lr = lane & 15u;
  const uint32_t tile = blockIdx.x * 4u + wave;
  if (tile >= n_tiles) return;

  const uint32_t base_row = (uint32_t) xrow[m];
  const uint32_t cols_b = ng * 16u;
  const uint8_t* wp = (const uint8_t*) w[m] + (uint64_t) tile * ng * kSubTileBytes;
  if (cm == 1) {
    const uint32_t in_tok = xin ? (uint32_t) xin[base_row] : base_row;
    const float acc = w4a4_tile_dot1(wp, ng, aq + (uint64_t) in_tok * cols_b, asx + (uint64_t) in_tok * ng, lr, hf);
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
    const float* __restrict__ asx, float* __restrict__ y, uint32_t ys) {
  static_assert(RN % 2 == 0, "RN even");
  constexpr int BN = RN * 16;
  constexpr uint32_t kNVec = (uint32_t) (BN * CH + 255u) / 256u;
  constexpr uint32_t kNSx = (uint32_t) (BN * CH + 255u) / 256u;

  const uint32_t m = blockIdx.z;
  const int32_t cm_i = cnt[m];
  const uint32_t tok_cta = blockIdx.y * (uint32_t) BN;
  if (cm_i <= 0 || tok_cta >= (uint32_t) cm_i) return;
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

// General n_tok = 1..4096 routing into chunked (up to W4A4_GROUP_CHUNK=64) w4a4_group tables (~16.3 KB LDS).
__global__ __launch_bounds__(1024) void w4a4_route_kernel(
    const int32_t* __restrict__ idx, const float* __restrict__ wtok, uint32_t n, uint32_t k, uint32_t E,
    uint32_t chunk, uint32_t max_ent, const void* const* __restrict__ tab, const float* __restrict__ scale_tab,
    int32_t* __restrict__ gidx, int32_t* __restrict__ sidx, float* __restrict__ wsel, float* __restrict__ su,
    float* __restrict__ a, int32_t* __restrict__ cnt, int32_t* __restrict__ xrow, const void** __restrict__ wptr,
    int32_t* __restrict__ fault, uint32_t* __restrict__ picks) {
  constexpr uint32_t kT = 1024u, kWaves = kT / 32u;
  __shared__ int32_t count[W4A4_ROUTE_MAX_EXPERTS], start[W4A4_ROUTE_MAX_EXPERTS], run[W4A4_ROUTE_MAX_EXPERTS];
  __shared__ uint32_t mask[W4A4_ROUTE_MAX_EXPERTS];
  __shared__ int32_t w_start[kWaves], w_ent[kWaves], bad, total;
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
  const int32_t ne_own = c_own ? (c_own + (int32_t) chunk - 1) / (int32_t) chunk : 0;
  int32_t s_inc = c_own, e_inc = ne_own;
  for (uint32_t d = 1u; d < 32u; d <<= 1) {
    const int32_t sa = osmos_shfl_up_i32(s_inc, (int) d), ea = osmos_shfl_up_i32(e_inc, (int) d);
    if (lane >= d) s_inc += sa, e_inc += ea;
  }
  if (lane == 31u) w_start[wave] = s_inc, w_ent[wave] = e_inc;
  __syncthreads();
  if (wave == 0u) {
    int32_t ws = w_start[lane], we = w_ent[lane];
    for (uint32_t d = 1u; d < 32u; d <<= 1) {
      const int32_t sa = osmos_shfl_up_i32(ws, (int) d), ea = osmos_shfl_up_i32(we, (int) d);
      if (lane >= d) ws += sa, we += ea;
    }
    w_start[lane] = ws, w_ent[lane] = we;
    if (lane == 31u) total = we;
  }
  __syncthreads();
  const int32_t ws_pre = wave ? w_start[wave - 1u] : 0;
  const int32_t we_pre = wave ? w_ent[wave - 1u] : 0;
  start[tid] = s_inc + ws_pre - c_own;
  const int32_t ent_at = e_inc + we_pre - ne_own;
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
    for (int32_t j = 0; j < ne_own; j++) {
      const int32_t rem = c_own - j * (int32_t) chunk;
      const uint32_t i = (uint32_t) (ent_at + j);
      cnt[i] = rem < (int32_t) chunk ? rem : (int32_t) chunk;
      xrow[i] = s0 + j * (int32_t) chunk;
      for (uint32_t q = 0u; q < 3u; q++) wptr[(uint64_t) q * max_ent + i] = tab[(uint64_t) q * E + tid];
    }
  }
  for (uint32_t i = (uint32_t) total + tid; i < max_ent; i += kT) cnt[i] = 0;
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

__global__ __launch_bounds__(256) void w4a4_group_gus_small_kernel(
    const void* const* __restrict__ wg, const void* const* __restrict__ wu, const int32_t* __restrict__ cnt,
    const int32_t* __restrict__ xrow, const int32_t* __restrict__ xin, uint32_t in_ng, uint32_t out_ng,
    const uint8_t* __restrict__ iaq, const float* __restrict__ iasx, float lim, const float* __restrict__ scale,
    uint8_t* __restrict__ oaq, float* __restrict__ oasx) {
  const uint32_t m = blockIdx.y;
  const int32_t cm_i = cnt[m];
  if (cm_i <= 0) return;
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
    uint8_t* __restrict__ oaq, float* __restrict__ oasx) {
  static_assert(RN % 2 == 0, "RN even");
  constexpr int BN = RN * 16;
  constexpr uint32_t kNVec = (uint32_t) (BN * CH + 255u) / 256u;
  constexpr uint32_t kNSx = (uint32_t) (BN * CH + 255u) / 256u;

  const uint32_t m = blockIdx.z;
  const int32_t cm_i = cnt[m];
  const uint32_t tok_cta = blockIdx.y * (uint32_t) BN;
  if (cm_i <= 0 || tok_cta >= (uint32_t) cm_i) return;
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

bool w4a4_group(const void* const* w, const int32_t* cnt, const int32_t* xrow, const int32_t* xin, uint32_t n_mat,
                uint32_t max_cnt, uint32_t rows, uint32_t cols, const W4a4Act* act, float* y, uint32_t ys,
                void* stream) {
  if (!w || !cnt || !xrow || !n_mat || n_mat > 65535u || !max_cnt || !rows || (rows % kTile) || !cols ||
      (cols % kGroup) || !act || !act->q || !act->sx || !a16(act->q) || !act->cap_rows || cols != act->cols || !y ||
      ys < rows)
    return false;
  const uint32_t n_tiles = rows / kTile, ng = cols / kGroup;
  if (max_cnt == 1u) {
    w4a4_group_decode1_kernel<<<dim3((n_tiles + 3u) / 4u, n_mat), dim3(128), 0, st(stream)>>>(
        w, cnt, xrow, xin, n_tiles, ng, act->q, act->sx, y, ys);
    return ok();
  }
  if (max_cnt <= 16u) {
    w4a4_group_small_kernel<<<dim3((n_tiles + 3u) / 4u, n_mat), dim3(128), 0, st(stream)>>>(
        w, cnt, xrow, xin, n_tiles, ng, act->q, act->sx, y, ys);
    return ok();
  }
  if (max_cnt <= 32u) {
    w4a4_group_blds_kernel<2, 4><<<dim3((n_tiles + 7u) / 8u, (max_cnt + 31u) / 32u, n_mat), dim3(256), 0, st(stream)>>>(
        w, cnt, xrow, xin, n_tiles, ng, act->q, act->sx, y, ys);
    return ok();
  }
  w4a4_group_blds_kernel<4, 4><<<dim3((n_tiles + 7u) / 8u, (max_cnt + 63u) / 64u, n_mat), dim3(256), 0, st(stream)>>>(
      w, cnt, xrow, xin, n_tiles, ng, act->q, act->sx, y, ys);
  return ok();
}

bool w4a4_group_gate_up_swiglu(const void* const* wg, const void* const* wu, const int32_t* cnt, const int32_t* xrow,
                               const int32_t* xin, uint32_t n_mat, uint32_t max_cnt, uint32_t rows, uint32_t cols,
                               const W4a4Act* in_act, float lim, const float* scale, const W4a4Act* out_act,
                               void* stream) {
  if (!wg || !wu || !cnt || !xrow || !n_mat || n_mat > 65535u || !max_cnt || !rows || (rows % kGroup) || !cols ||
      (cols % kGroup) || !in_act || !in_act->q || !in_act->sx || !a16(in_act->q) || !in_act->cap_rows ||
      in_act->cols != cols || !out_act || !out_act->q || !out_act->sx || !a16(out_act->q) || !out_act->cap_rows ||
      out_act->cols != rows ||
      !apart(in_act->q, w4a4_act_q_bytes(in_act->cap_rows, cols), out_act->q,
             w4a4_act_q_bytes(out_act->cap_rows, rows)) ||
      !apart(in_act->sx, w4a4_act_sx_bytes(in_act->cap_rows, cols), out_act->sx,
             w4a4_act_sx_bytes(out_act->cap_rows, rows)))
    return false;
  const uint32_t in_ng = cols / kGroup, out_ng = rows / kGroup;
  const uint32_t gx = (out_ng + 3u) / 4u;
  if (max_cnt == 1u) {
    w4a4_group_gus_decode1_kernel<<<dim3(gx, n_mat), dim3(256), 0, st(stream)>>>(
        wg, wu, cnt, xrow, xin, in_ng, out_ng, in_act->q, in_act->sx, lim, scale, out_act->q, out_act->sx);
    return ok();
  }
  if (max_cnt <= 16u) {
    w4a4_group_gus_small_kernel<<<dim3(gx, n_mat), dim3(256), 0, st(stream)>>>(
        wg, wu, cnt, xrow, xin, in_ng, out_ng, in_act->q, in_act->sx, lim, scale, out_act->q, out_act->sx);
    return ok();
  }
  w4a4_group_gus_blds_kernel<2, 4><<<dim3(gx, (max_cnt + 31u) / 32u, n_mat), dim3(256), 0, st(stream)>>>(
      wg, wu, cnt, xrow, xin, in_ng, out_ng, in_act->q, in_act->sx, lim, scale, out_act->q, out_act->sx);
  return ok();
}

}  // extern "C"
