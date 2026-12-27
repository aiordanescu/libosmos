// DFlash2's drafter kernels (q4x_dflash.hip) against host references on random inputs: the rope (rotate-half), the
// grouped dynamic convolution (its sums' order: the bits), the ring's rows, the windowed attention over the ring and
// the block (GQA, not causal; and causal inside the block, Qwen4's DFlash2: a place's own keys the places up to it), the top-k (ties to the lower id, NaNs never), the selector's greedy path (its scores'
// sums in order: the same picks). needs a GPU; skipped (77) without one.
#include <hip/hip_runtime.h>
#pragma clang fp contract(off) /* the references' sums as written: their bits the kernels' */

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "../../tools/bench/attn_core_call.h"

extern "C" {
#include "osmos/gpu/mm.h"
#include "osmos/gpu/mv.h"
#include "osmos/gpu/ops.h"
#include "osmos/gpu/q4x_ops.h"
#include "osmos/gpu/quant.h"
#include "osmos/model/qtype.h"
}

#define CHECK(x)                                                                 \
  do {                                                                           \
    if (!(x)) {                                                                  \
      std::fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #x); \
      std::_Exit(1);                                                             \
    }                                                                            \
  } while (0)

constexpr uint32_t HD = Q4X_DF_HEAD;
static uint32_t seed = 1017;
static float rnd() { return (seed = seed * 1664525u + 1013904223u, (float) ((seed >> 8) & 0xFFFF) / 32768.0f - 1.0f); }
static std::vector<float> rand_vec(size_t n) {
  std::vector<float> v(n);
  for (auto& x : v) x = rnd();
  return v;
}
template <typename T>
static T* dev_of(const std::vector<T>& h) {
  T* d;
  CHECK(hipMalloc(&d, h.size() * sizeof(T) + 4) == hipSuccess && hipMemcpy(d, h.data(), h.size() * sizeof(T), hipMemcpyHostToDevice) == hipSuccess);
  return d;
}
template <typename T>
static std::vector<T> host_of(const T* d, size_t n) {
  std::vector<T> h(n);
  CHECK(hipDeviceSynchronize() == hipSuccess && hipMemcpy(h.data(), d, n * sizeof(T), hipMemcpyDeviceToHost) == hipSuccess);
  return h;
}
static double max_rel(const std::vector<float>& a, const std::vector<float>& b) {
  double m = 0;
  for (size_t i = 0; i < a.size(); i++) m = std::fmax(m, std::fabs((double) a[i] - b[i]) / (std::fabs((double) b[i]) + 1e-3));
  return m;
}

static void rope() {
  const uint32_t n = 8, heads = 4, stride = heads * HD + 64;  // a token's row wider than its heads: the stride kept
  std::vector<float> x = rand_vec(n * stride), want = x;
  std::vector<int32_t> pos(n);
  for (uint32_t t = 0; t < n; t++) pos[t] = 1000 + 37 * (int32_t) t;
  for (uint32_t t = 0; t < n; t++)
    for (uint32_t h = 0; h < heads; h++)
      for (uint32_t i = 0; i < HD / 2; i++) {
        float* v = &want[t * stride + h * HD];
        const float a = (float) pos[t] * (float) (1.0 / std::pow(10000.0, 2.0 * i / HD));
        const float x1 = v[i], x2 = v[i + HD / 2];
        v[i] = x1 * std::cos(a) - x2 * std::sin(a), v[i + HD / 2] = x2 * std::cos(a) + x1 * std::sin(a);
      }
  float* dx = dev_of(x);
  int32_t* dp = dev_of(pos);
  CHECK(q4x_df_rope(dx, n, heads, stride, dp, 10000.0f, nullptr));
  const std::vector<float> got = host_of(dx, x.size());
  const double e = max_rel(got, want);
  std::printf("  rope: max rel error %.2e (rotate-half, %u heads of %u, the stride's tail untouched)\n", e, heads, HD);
  CHECK(e < 1e-3);
  for (uint32_t t = 0; t < n; t++)
    for (uint32_t i = heads * HD; i < stride; i++) CHECK(got[t * stride + i] == x[t * stride + i]);
  hipFree(dx), hipFree(dp);
}

static void conv() {
  const uint32_t n = 8, dim = 256, group = 16, groups = dim / group, stride = 2 * 2 * groups;
  const std::vector<float> x = rand_vec(n * dim), base = rand_vec(2 * dim), dyn = rand_vec(n * stride);
  for (int which = 0; which < 2; which++) {  // prepare's half of the projection, then finish's
    std::vector<float> want(n * dim);
    for (uint32_t t = 0; t < n; t++)
      for (uint32_t c = 0; c < dim; c++) {
        float z = 0;
        for (uint32_t off = 0; off < 2; off++) {
          const float v = t >= off ? x[(t - off) * dim + c] : 0.0f;
          z = z + base[off * dim + c] * v;
          z = z + dyn[t * stride + which * 2 * groups + off * groups + c / group] * v;
        }
        want[t * dim + c] = z;
      }
    float *dx = dev_of(x), *db = dev_of(base), *dd = dev_of(dyn), *dy;
    CHECK(hipMalloc(&dy, n * dim * 4) == hipSuccess);
    CHECK(q4x_df_conv(dx, n, dim, group, db, dd + which * 2 * groups, stride, dy, nullptr));
    CHECK(std::memcmp(host_of(dy, n * dim).data(), want.data(), n * dim * 4) == 0);
    hipFree(dx), hipFree(db), hipFree(dd), hipFree(dy);
  }
  // multi-lane causal reset: 4 independent blocks of n tokens in one q4x_df_conv_lanes launch == 4 single-lane calls
  {
    const uint32_t lanes = 4;
    const std::vector<float> x4 = rand_vec(lanes * n * dim), d4 = rand_vec(lanes * n * stride);
    float *dx = dev_of(x4), *db = dev_of(base), *dd = dev_of(d4), *dy_ref, *dy_got;
    CHECK(hipMalloc(&dy_ref, lanes * n * dim * 4) == hipSuccess &&
          hipMalloc(&dy_got, lanes * n * dim * 4) == hipSuccess);
    for (uint32_t l = 0; l < lanes; l++)
      CHECK(q4x_df_conv(dx + (size_t) l * n * dim, n, dim, group, db, dd + (size_t) l * n * stride + 2 * groups, stride,
                        dy_ref + (size_t) l * n * dim, nullptr));
    CHECK(q4x_df_conv_lanes(dx, lanes, n, dim, group, db, dd + 2 * groups, stride, dy_got, nullptr));
    CHECK(host_of(dy_ref, lanes * n * dim) == host_of(dy_got, lanes * n * dim));
    hipFree(dx), hipFree(db), hipFree(dd), hipFree(dy_ref), hipFree(dy_got);
  }
  std::printf("  conv: prepare's and finish's halves + 4-lane causal reset the reference's bits\n");
}

static void conv_fused() {
  const uint32_t block = 8, group = 64;
  const float eps = 1e-6f;
  // 1) q4x_df_conv_lanes_x16: lanes 1 (total=8 -> pad 8..15) and 5 (total=40 -> pad 40..47), y != NULL and y == NULL
  {
    const uint32_t dim = 2048, groups = dim / group, stride = 2 * 2 * groups;
    const std::vector<float> base = rand_vec(2 * dim);
    float* db = dev_of(base);
    for (uint32_t lanes : {1u, 5u}) {
      const uint32_t total = lanes * block;
      const uint32_t rows16 = (total + MM_TILE - 1u) / MM_TILE * MM_TILE;
      const size_t x16_u16 = (size_t) rows16 * dim;
      const std::vector<float> x = rand_vec((size_t) total * dim), dyn = rand_vec((size_t) total * stride);
      float *dx = dev_of(x), *dd = dev_of(dyn), *dy_ref, *dy_got;
      uint16_t *dx16_ref, *dx16_got;
      int32_t *dovf_ref, *dovf_got;
      CHECK(hipMalloc(&dy_ref, (size_t) total * dim * 4) == hipSuccess &&
            hipMalloc(&dy_got, (size_t) total * dim * 4) == hipSuccess &&
            hipMalloc(&dx16_ref, x16_u16 * 2) == hipSuccess && hipMalloc(&dx16_got, x16_u16 * 2) == hipSuccess &&
            hipMalloc(&dovf_ref, 4) == hipSuccess && hipMalloc(&dovf_got, 4) == hipSuccess);
      CHECK(hipMemset(dx16_ref, 0xAA, x16_u16 * 2) == hipSuccess && hipMemset(dx16_got, 0xAA, x16_u16 * 2) == hipSuccess &&
            hipMemset(dovf_ref, 0, 4) == hipSuccess && hipMemset(dovf_got, 0, 4) == hipSuccess);
      CHECK(q4x_df_conv_lanes(dx, lanes, block, dim, group, db, dd, stride, dy_ref, nullptr) &&
            mm_x16(dy_ref, dim, total, dim, dx16_ref, dovf_ref, nullptr));
      const Q4xX16 side = {dx16_got, dovf_got, dim, 0u};
      CHECK(q4x_df_conv_lanes_x16(dx, lanes, block, dim, group, db, dd, stride, dy_got, &side, nullptr));
      CHECK(host_of(dy_ref, (size_t) total * dim) == host_of(dy_got, (size_t) total * dim));
      CHECK(host_of(dx16_ref, x16_u16) == host_of(dx16_got, x16_u16));
      CHECK(host_of(dovf_ref, 1) == host_of(dovf_got, 1));
      // y == NULL still writes identical x16 including zeroed pad rows
      CHECK(hipMemset(dx16_got, 0x55, x16_u16 * 2) == hipSuccess && hipMemset(dovf_got, 0, 4) == hipSuccess);
      CHECK(q4x_df_conv_lanes_x16(dx, lanes, block, dim, group, db, dd, stride, nullptr, &side, nullptr));
      CHECK(host_of(dx16_ref, x16_u16) == host_of(dx16_got, x16_u16));
      // fail-closed guards
      if (lanes == 1) {
        const Q4xX16 bad_row0 = {dx16_got, dovf_got, dim, 16u};
        const Q4xX16 bad_cols = {dx16_got, dovf_got, dim - 16u, 0u};
        CHECK(!q4x_df_conv_lanes_x16(dx, lanes, block, dim, group, db, dd, stride, dy_got, &bad_row0, nullptr));
        CHECK(!q4x_df_conv_lanes_x16(dx, lanes, block, dim, group, db, dd, stride, dy_got, &bad_cols, nullptr));
        CHECK(!q4x_df_conv_lanes_x16(dx, lanes, block, dim, group + 1u, db, dd, stride, dy_got, &side, nullptr));
      }
      hipFree(dx), hipFree(dd), hipFree(dy_ref), hipFree(dy_got), hipFree(dx16_ref), hipFree(dx16_got),
          hipFree(dovf_ref), hipFree(dovf_got);
    }
    hipFree(db);
  }
  // 2) q4x_df_conv_add_rms_x16: narrow (2048) & wide (4096), lanes 1 & 5, skip_anchor false/true, w_next NULL/non-NULL
  for (uint32_t dim : {2048u, 4096u}) {
    const uint32_t groups = dim / group, stride = 2 * 2 * groups;
    const std::vector<float> base = rand_vec(2 * dim), wn = rand_vec(dim);
    float *db = dev_of(base), *dwn = dev_of(wn);
    for (uint32_t lanes : {1u, 5u}) {
      const uint32_t total = lanes * block, out_skip = lanes * (block - 1u);
      const uint32_t rows16_all = (total + MM_TILE - 1u) / MM_TILE * MM_TILE;
      const uint32_t rows16_skip = (out_skip + MM_TILE - 1u) / MM_TILE * MM_TILE;
      const std::vector<float> x = rand_vec((size_t) total * dim), h0 = rand_vec((size_t) total * dim);
      const std::vector<float> dyn = rand_vec((size_t) total * stride);
      float *dx = dev_of(x), *dd = dev_of(dyn), *dc;
      float *dh_ref = dev_of(h0), *dh_got = dev_of(h0), *dxn_ref, *dxn_got, *dcomp;
      uint16_t *dx16_ref, *dx16_got;
      int32_t *dovf_ref, *dovf_got;
      CHECK(hipMalloc(&dc, (size_t) total * dim * 4) == hipSuccess &&
            hipMalloc(&dxn_ref, (size_t) total * dim * 4) == hipSuccess &&
            hipMalloc(&dxn_got, (size_t) total * dim * 4) == hipSuccess &&
            hipMalloc(&dcomp, (size_t) out_skip * dim * 4) == hipSuccess &&
            hipMalloc(&dx16_ref, (size_t) rows16_all * dim * 2) == hipSuccess &&
            hipMalloc(&dx16_got, (size_t) rows16_all * dim * 2) == hipSuccess &&
            hipMalloc(&dovf_ref, 4) == hipSuccess && hipMalloc(&dovf_got, 4) == hipSuccess);
      // (a) skip_anchor = false, w_next != NULL, xn != NULL, side != NULL
      CHECK(hipMemset(dx16_ref, 0xAA, (size_t) rows16_all * dim * 2) == hipSuccess &&
            hipMemset(dx16_got, 0xAA, (size_t) rows16_all * dim * 2) == hipSuccess &&
            hipMemset(dovf_ref, 0, 4) == hipSuccess && hipMemset(dovf_got, 0, 4) == hipSuccess);
      CHECK(q4x_df_conv_lanes(dx, lanes, block, dim, group, db, dd + 2 * groups, stride, dc, nullptr) &&
            ops_rms_add_rms_x16(dh_ref, dc, nullptr, dwn, eps, dim, total, dxn_ref, dx16_ref, dovf_ref, nullptr));
      const Q4xX16 side = {dx16_got, dovf_got, dim, 0u};
      CHECK(q4x_df_conv_add_rms_x16(dx, lanes, block, dim, group, db, dd + 2 * groups, stride, dh_got, dwn, eps,
                                    dxn_got, &side, false, nullptr));
      CHECK(host_of(dh_ref, (size_t) total * dim) == host_of(dh_got, (size_t) total * dim));
      CHECK(host_of(dxn_ref, (size_t) total * dim) == host_of(dxn_got, (size_t) total * dim));
      CHECK(host_of(dx16_ref, (size_t) rows16_all * dim) == host_of(dx16_got, (size_t) rows16_all * dim));
      CHECK(host_of(dovf_ref, 1) == host_of(dovf_got, 1));
      // (b) skip_anchor = false, w_next == NULL (residual add only)
      CHECK(hipMemcpy(dh_got, h0.data(), h0.size() * 4, hipMemcpyHostToDevice) == hipSuccess);
      CHECK(q4x_df_conv_add_rms_x16(dx, lanes, block, dim, group, db, dd + 2 * groups, stride, dh_got, nullptr, eps,
                                    nullptr, nullptr, false, nullptr));
      CHECK(host_of(dh_ref, (size_t) total * dim) == host_of(dh_got, (size_t) total * dim));
      // (c) skip_anchor = true, w_next != NULL, xn != NULL, side != NULL: matches memcpy2d + ops_rms_x16 0-ULP
      CHECK(hipMemcpy(dh_got, h0.data(), h0.size() * 4, hipMemcpyHostToDevice) == hipSuccess &&
            hipMemset(dx16_ref, 0xAA, (size_t) rows16_skip * dim * 2) == hipSuccess &&
            hipMemset(dx16_got, 0xAA, (size_t) rows16_skip * dim * 2) == hipSuccess &&
            hipMemset(dovf_ref, 0, 4) == hipSuccess && hipMemset(dovf_got, 0, 4) == hipSuccess);
      CHECK(hipMemcpy2DAsync(dcomp, (size_t) (block - 1u) * dim * 4, dh_ref + dim, (size_t) block * dim * 4,
                             (size_t) (block - 1u) * dim * 4, lanes, hipMemcpyDeviceToDevice, nullptr) == hipSuccess &&
            ops_rms_x16(dcomp, dim, dim, dwn, eps, out_skip, dxn_ref, dim, dx16_ref, dovf_ref, nullptr));
      CHECK(q4x_df_conv_add_rms_x16(dx, lanes, block, dim, group, db, dd + 2 * groups, stride, dh_got, dwn, eps,
                                    dxn_got, &side, true, nullptr));
      CHECK(host_of(dh_ref, (size_t) total * dim) == host_of(dh_got, (size_t) total * dim));
      CHECK(host_of(dxn_ref, (size_t) out_skip * dim) == host_of(dxn_got, (size_t) out_skip * dim));
      CHECK(host_of(dx16_ref, (size_t) rows16_skip * dim) == host_of(dx16_got, (size_t) rows16_skip * dim));
      CHECK(host_of(dovf_ref, 1) == host_of(dovf_got, 1));
      // fail-closed guards
      if (dim == 2048u && lanes == 1u) {
        const Q4xX16 bad_row0 = {dx16_got, dovf_got, dim, 16u};
        const Q4xX16 bad_cols = {dx16_got, dovf_got, dim - 16u, 0u};
        CHECK(!q4x_df_conv_add_rms_x16(dx, lanes, block, dim, group, db, dd, stride, dh_got, nullptr, eps, nullptr,
                                       nullptr, true, nullptr));
        CHECK(!q4x_df_conv_add_rms_x16(dx, lanes, 1u, dim, group, db, dd, stride, dh_got, dwn, eps, dxn_got, &side,
                                       true, nullptr));
        CHECK(!q4x_df_conv_add_rms_x16(dx, lanes, block, dim, group, db, dd, stride, dh_got, dwn, eps, nullptr, nullptr,
                                       false, nullptr));
        CHECK(!q4x_df_conv_add_rms_x16(dx, lanes, block, dim, group, db, dd, stride, dh_got, dwn, eps, dxn_got,
                                       &bad_row0, false, nullptr));
        CHECK(!q4x_df_conv_add_rms_x16(dx, lanes, block, dim, group, db, dd, stride, dh_got, dwn, eps, dxn_got,
                                       &bad_cols, false, nullptr));
        CHECK(!q4x_df_conv_add_rms_x16(dx, lanes, block, OPS_RMS_ADD_MAX_DIM + 64u, group, db, dd, stride, dh_got, dwn,
                                       eps, dxn_got, nullptr, false, nullptr));
        CHECK(!q4x_df_conv_add_rms_x16(dx, lanes, block, dim, group, db, dd, stride, dh_got, dwn, -1.0f, dxn_got, &side,
                                       false, nullptr));
      }
      hipFree(dx), hipFree(dd), hipFree(dc), hipFree(dh_ref), hipFree(dh_got), hipFree(dxn_ref), hipFree(dxn_got),
          hipFree(dcomp), hipFree(dx16_ref), hipFree(dx16_got), hipFree(dovf_ref), hipFree(dovf_got);
    }
    hipFree(db), hipFree(dwn);
  }
  std::printf("  conv_fused: conv_lanes_x16 & conv_add_rms_x16 (narrow/wide, skip_anchor, pad rows) match unfused 0-ULP\n");
}

// heads over kvh (Qwen3.8's 4 a KV head; Qwen4's DFlash2 16 over 2: 8), causal or not; mutation: the causal kernel
// against the both-ways reference, and the reverse, must miss the bound
static void ring_attn(uint32_t heads, uint32_t kvh, bool causal) {
  const uint32_t ring = 64, window = 40, nq = 8, row = kvh * HD;
  const int32_t pos0 = 150, from = pos0 - (int32_t) ring;  // the ring full: positions 86 .. 149 in it
  // the context's keys and values, written into the ring at their positions (and some overwritten: wrapped)
  std::vector<float> kr(ring * row, NAN), vr(ring * row, NAN);
  float *dkr = dev_of(kr), *dvr = dev_of(vr);
  std::vector<float> kc = rand_vec((size_t) (pos0 - 50) * row), vc = rand_vec((size_t) (pos0 - 50) * row);
  float *dkc = dev_of(kc), *dvc = dev_of(vc);
  CHECK(q4x_df_ring(dkr, ring, dkc, pos0 - 50, row, 50, nullptr) && q4x_df_ring(dvr, ring, dvc, pos0 - 50, row, 50, nullptr));
  const std::vector<float> hk = host_of(dkr, ring * row), hv = host_of(dvr, ring * row);
  for (int32_t p = from; p < pos0; p++)
    CHECK(std::memcmp(&hk[(p % ring) * row], &kc[(size_t) (p - 50) * row], row * 4) == 0 &&
          std::memcmp(&hv[(p % ring) * row], &vc[(size_t) (p - 50) * row], row * 4) == 0);
  const std::vector<float> q = rand_vec(nq * heads * HD), kb = rand_vec(nq * row), vb = rand_vec(nq * row);
  std::vector<float> want(nq * heads * HD), other(nq * heads * HD);
  for (int pass = 0; pass < 2; pass++)  // want: the kernel's mode; other: the opposite's (the mutation)
  for (uint32_t i = 0; i < nq; i++)
    for (uint32_t h = 0; h < heads; h++) {
      const bool c = pass ? !causal : causal;
      const uint32_t g = h / (heads / kvh);
      const int32_t qp = pos0 + (int32_t) i;
      std::vector<std::pair<float, const float*>> keys;  // score, value row
      auto add = [&](const float* k, const float* v) {
        float s = 0;
        for (uint32_t d = 0; d < HD; d++) s += q[(i * heads + h) * HD + d] * k[d];
        keys.push_back({s / std::sqrt((float) HD), v});
      };
      for (int32_t p = from; p < pos0; p++)
        if (std::abs(qp - p) < (int32_t) window) add(&hk[(p % ring) * row + g * HD], &hv[(p % ring) * row + g * HD]);
      for (uint32_t j = 0; j < (c ? i + 1 : nq); j++) add(&kb[j * row + g * HD], &vb[j * row + g * HD]);
      float mx = -INFINITY, sum = 0;
      for (auto& k : keys) mx = std::fmax(mx, k.first);
      for (auto& k : keys) sum += std::exp(k.first - mx);
      for (uint32_t d = 0; d < HD; d++) {
        float o = 0;
        for (auto& k : keys) o += std::exp(k.first - mx) / sum * k.second[d];
        (pass ? other : want)[(i * heads + h) * HD + d] = o;
      }
    }
  float *dq = dev_of(q), *dkb = dev_of(kb), *dvb = dev_of(vb), *dout;
  CHECK(hipMalloc(&dout, want.size() * 4) == hipSuccess);
  CHECK(core_q4x_df_attn(dq, nq, pos0, dkb, dvb, dkr, dvr, ring, from, heads, kvh, window, dout, nullptr, causal));
  const std::vector<float> got = host_of(dout, want.size());
  const double e = max_rel(got, want), m = max_rel(got, other);
  std::printf("  ring and attention: the ring's rows at p %% %u (wrapped); attention max rel error %.2e (%u of %u heads,"
              " window %u, %s; the other mode's reference %.2e)\n", ring, e, heads, kvh, window,
              causal ? "causal in the block" : "not causal", m);
  CHECK(e < 1e-4);
  CHECK(m > 1e-2);  // the mask on (or off) changes the answer: the other mode's reference misses
  if (causal) {     // the last place sees every block place: its rows the both-ways' exactly as computed here
    const size_t last = (size_t) (nq - 1) * heads * HD;
    CHECK(max_rel(std::vector<float>(got.begin() + last, got.end()),
                  std::vector<float>(other.begin() + last, other.end())) < 1e-4);
  }
  CHECK(!core_q4x_df_attn(dq, nq, pos0, dkb, dvb, dkr, dvr, ring, from - 1, heads, kvh, window, dout, nullptr,
                          causal));  // past the ring
  if (causal) {  // causal on Inkling's MTP f16 ring (window == 0, non-DFlash): refused by the core
    CHECK(!attn_core_draft_call(true, dq, nq, pos0, dkb, dvb, dkr, dvr, ring, from, heads, kvh, 0, dout, nullptr,
                                true));
  }
  hipFree(dkr), hipFree(dvr), hipFree(dkc), hipFree(dvc), hipFree(dq), hipFree(dkb), hipFree(dvb), hipFree(dout);
}

static void topk() {
  const uint32_t rows = 5, vocab = 248320, k = 16;
  std::vector<float> lg = rand_vec(rows * vocab);
  for (uint32_t i = 0; i < 40; i++) lg[3 * vocab + 1000 + i * 3] = 7.0f;  // row 3: 40 ties at the top
  lg[2 * vocab + 5] = NAN, lg[2 * vocab + 6] = 9.0f;                      // row 2: a NaN beside the best
  float *dl = dev_of(lg), *dv;
  int32_t* di;
  CHECK(hipMalloc(&dv, rows * k * 4) == hipSuccess && hipMalloc(&di, rows * k * 4) == hipSuccess);
  CHECK(q4x_df_topk(dl, rows, vocab, k, dv, di, nullptr));
  const std::vector<float> v = host_of(dv, rows * k);
  const std::vector<int32_t> id = host_of(di, rows * k);
  for (uint32_t r = 0; r < rows; r++) {
    std::vector<int32_t> order;
    for (uint32_t i = 0; i < vocab; i++)
      if (!std::isnan(lg[r * vocab + i])) order.push_back((int32_t) i);
    std::partial_sort(order.begin(), order.begin() + k, order.end(), [&](int32_t a, int32_t b) {
      const float x = lg[r * vocab + a], y = lg[r * vocab + b];
      return x > y || (x == y && a < b);
    });
    for (uint32_t j = 0; j < k; j++) CHECK(id[r * k + j] == order[j] && v[r * k + j] == lg[r * vocab + order[j]]);
  }
  CHECK(id[3 * k] == 1000 && id[3 * k + 15] == 1045 && id[2 * k] == 6);
  // multi-block q4x_df_topk_fast vs q4x_df_topk (0-ULP) + q4x_top_sum_given_max vs q4x_top (0-ULP, softcap 0 & 30)
  {
    float *dv_f, *dp_ref, *dp_got;
    int32_t *di_f, *did_ref;
    void* scr;
    const uint64_t sb = std::max(q4x_df_topk_scratch(rows), q4x_top_scratch(rows));
    CHECK(hipMalloc(&dv_f, rows * k * 4) == hipSuccess && hipMalloc(&di_f, rows * k * 4) == hipSuccess &&
          hipMalloc(&dp_ref, rows * 4) == hipSuccess && hipMalloc(&dp_got, rows * 4) == hipSuccess &&
          hipMalloc(&did_ref, rows * 4) == hipSuccess && hipMalloc(&scr, sb) == hipSuccess);
    CHECK(q4x_df_topk_fast(dl, rows, vocab, k, dv_f, di_f, scr, nullptr));
    CHECK(host_of(dv_f, rows * k) == v && host_of(di_f, rows * k) == id);
    // clean logits without NaN row for exact 0-ULP softmax probability parity (plain & softcap=30)
    std::vector<float> lg2 = rand_vec(rows * vocab);
    for (auto& x : lg2) x *= 10.0f;
    float* dl2 = dev_of(lg2);
    CHECK(q4x_df_topk_fast(dl2, rows, vocab, k, dv_f, di_f, scr, nullptr));
    CHECK(q4x_top(dl2, vocab, rows, vocab, did_ref, dp_ref, nullptr));
    CHECK(q4x_top_sum_given_max(dl2, vocab, rows, vocab, dv_f, k, 0.0f, dp_got, scr, nullptr));
    CHECK(host_of(dp_ref, rows) == host_of(dp_got, rows));
    // softcap_after: q4x_top_sum_given_max(raw logits, raw max, cap=30) == ops_softcap(logits, 30) + q4x_top
    CHECK(q4x_top_sum_given_max(dl2, vocab, rows, vocab, dv_f, k, 30.0f, dp_got, scr, nullptr));
    const std::vector<float> p_cap_got = host_of(dp_got, rows);
    CHECK(ops_softcap(dl2, (uint64_t) rows * vocab, 30.0f, nullptr));
    CHECK(q4x_top(dl2, vocab, rows, vocab, did_ref, dp_ref, nullptr));
    CHECK(host_of(dp_ref, rows) == p_cap_got);
    // 0.36.2: all--INF logits on q4x_top_sum_given_max must match 0.0f across single-block & split-block (and never read uninitialized sc->bi)
    {
      std::vector<float> ninf((size_t) rows * vocab, -INFINITY), mv(rows, -INFINITY);
      float *dn = dev_of(ninf), *dm = dev_of(mv), *dp_one = nullptr, *dp_spl = nullptr;
      void* fresh_scr = nullptr;
      CHECK(hipMalloc(&dp_one, rows * 4) == hipSuccess && hipMalloc(&dp_spl, rows * 4) == hipSuccess &&
            hipMalloc(&fresh_scr, q4x_top_scratch(rows)) == hipSuccess);
      CHECK(q4x_top_sum_given_max(dn, vocab, rows, vocab, dm, 1, 0.0f, dp_one, nullptr, nullptr));
      CHECK(q4x_top_sum_given_max(dn, vocab, rows, vocab, dm, 1, 0.0f, dp_spl, fresh_scr, nullptr));
      const std::vector<float> p_one = host_of(dp_one, rows), p_spl = host_of(dp_spl, rows);
      for (uint32_t r = 0; r < rows; r++) CHECK(p_one[r] == 0.0f && p_spl[r] == 0.0f);
      hipFree(dn), hipFree(dm), hipFree(dp_one), hipFree(dp_spl), hipFree(fresh_scr);
    }
    hipFree(dl2), hipFree(dv_f), hipFree(di_f), hipFree(dp_ref), hipFree(dp_got), hipFree(did_ref), hipFree(scr);
  }
  CHECK(!q4x_df_topk(dl, rows, vocab, Q4X_DF_TOPK + 1, dv, di, nullptr));
  // adversarial edge cases: non-multiple-of-4 vocab (5003 -> tail + unaligned odd rows), k={1,7,16},
  // all-equal, all--INF, all-NaN, and strictly ascending rows (both q4x_df_topk and q4x_df_topk_fast)
  {
    const uint32_t ar = 5, av = 5003;
    std::vector<float> al((size_t) ar * av);
    for (uint32_t i = 0; i < av; i++) {
      al[(size_t) 0 * av + i] = 0.0f;                 // all equal -> 0..k-1
      al[(size_t) 1 * av + i] = -INFINITY;            // all -INF -> 0..k-1
      al[(size_t) 2 * av + i] = NAN;                  // all NaN -> (-INF, INT32_MAX)
      al[(size_t) 3 * av + i] = (float) i * 0.01f;    // strictly ascending -> av-1 .. av-k
      al[(size_t) 4 * av + i] = (i % 13 == 0) ? NAN : rnd();
    }
    float* dal = dev_of(al);
    float *adv, *adv_f;
    int32_t *adi, *adi_f;
    void* scr;
    CHECK(hipMalloc(&adv, ar * Q4X_DF_TOPK * 4) == hipSuccess && hipMalloc(&adv_f, ar * Q4X_DF_TOPK * 4) == hipSuccess &&
          hipMalloc(&adi, ar * Q4X_DF_TOPK * 4) == hipSuccess && hipMalloc(&adi_f, ar * Q4X_DF_TOPK * 4) == hipSuccess &&
          hipMalloc(&scr, q4x_df_topk_scratch(ar)) == hipSuccess);
    for (uint32_t ak : {1u, 7u, 16u}) {
      CHECK(q4x_df_topk(dal, ar, av, ak, adv, adi, nullptr));
      CHECK(q4x_df_topk_fast(dal, ar, av, ak, adv_f, adi_f, scr, nullptr));
      const std::vector<float> gv = host_of(adv, ar * ak), gvf = host_of(adv_f, ar * ak);
      const std::vector<int32_t> gi = host_of(adi, ar * ak), gif = host_of(adi_f, ar * ak);
      CHECK(gv == gvf && gi == gif);
      for (uint32_t j = 0; j < ak; j++) {
        CHECK(gi[0 * ak + j] == (int32_t) j && gv[0 * ak + j] == 0.0f);
        CHECK(gi[1 * ak + j] == (int32_t) j && gv[1 * ak + j] == -INFINITY);
        CHECK(gi[2 * ak + j] == INT32_MAX && gv[2 * ak + j] == -INFINITY);
        CHECK(gi[3 * ak + j] == (int32_t) (av - 1u - j) && gv[3 * ak + j] == al[(size_t) 3 * av + (av - 1u - j)]);
      }
      std::vector<int32_t> ord;
      for (uint32_t i = 0; i < av; i++)
        if (!std::isnan(al[(size_t) 4 * av + i])) ord.push_back((int32_t) i);
      std::partial_sort(ord.begin(), ord.begin() + ak, ord.end(), [&](int32_t a, int32_t b) {
        const float x = al[(size_t) 4 * av + a], y = al[(size_t) 4 * av + b];
        return x > y || (x == y && a < b);
      });
      for (uint32_t j = 0; j < ak; j++)
        CHECK(gi[4 * ak + j] == ord[j] && gv[4 * ak + j] == al[(size_t) 4 * av + ord[j]]);
    }
    hipFree(dal), hipFree(adv), hipFree(adv_f), hipFree(adi), hipFree(adi_f), hipFree(scr);
  }
  std::printf("  top-k: %u rows of %u, topk_fast & top_sum_given_max (0/30 softcap) + edge cases match bit for bit\n",
              rows, vocab);
  hipFree(dl), hipFree(dv), hipFree(di);
}

// a Q8_0 row of `rank` values: rank / 32 blocks of an f16 scale and 32 int8
static void q8_row(uint8_t* out, uint32_t rank, std::vector<float>& deq) {
  for (uint32_t b = 0; b < rank / 32; b++) {
    const float d = 0.01f + 0.02f * (rnd() + 1.0f);
    const _Float16 h = (_Float16) d;
    std::memcpy(out + b * 34, &h, 2);
    for (uint32_t i = 0; i < 32; i++) {
      const int8_t q = (int8_t) (rnd() * 127.0f);
      out[b * 34 + 2 + i] = (uint8_t) q;
      deq.push_back((float) h * (float) q);
    }
  }
}

static void softcap() {
  const uint32_t n = 4099;
  std::vector<float> x = rand_vec(n);
  for (uint32_t i = 0; i < n; i++) x[i] *= 40.0f;
  x[0] = 0.0f, x[1] = 300.0f, x[2] = -300.0f;
  const float cap = 30.0f;
  std::vector<float> want(n);
  for (uint32_t i = 0; i < n; i++) want[i] = cap * std::tanh(x[i] / cap);
  float* dx = dev_of(x);
  CHECK(ops_softcap(dx, n, cap, nullptr));
  const std::vector<float> got = host_of(dx, n);
  const double e = max_rel(got, want);
  CHECK(e < 1e-6);
  CHECK(!ops_softcap(dx, n, 0.0f, nullptr) && !ops_softcap(dx, n, -1.0f, nullptr));
  std::printf("  softcap: %u values cap=%.1f max rel error %.2e; non-positive refused\n", n, cap, e);
  hipFree(dx);
}

static void select() {
  const uint32_t rows = 7, k = 16, rank = 256, vocab = 4096, rb = rank / 32 * 34;
  std::vector<uint8_t> pred(vocab * rb), succ(vocab * rb);
  std::vector<float> dp, ds;
  for (uint32_t t = 0; t < vocab; t++) q8_row(&pred[t * rb], rank, dp), q8_row(&succ[t * rb], rank, ds);
  std::vector<float> val(rows * k), hp = rand_vec(rows * rank);
  std::vector<int32_t> idx(rows * k);
  for (uint32_t j = 0; j < rows; j++)
    for (uint32_t c = 0; c < k; c++) val[j * k + c] = 3.0f - 0.01f * (float) c, idx[j * k + c] = (int32_t) ((j * 131 + c * 17) % vocab);
  const int32_t anchor = 77;
  auto ref_path = [&](float cap) {
    std::vector<int32_t> want(rows);
    int32_t prev = anchor;
    for (uint32_t j = 0; j < rows; j++) {
      float best = -INFINITY;
      int32_t pick = -1;
      for (uint32_t c = 0; c < k; c++) {
        float s = 0;
        for (uint32_t r = 0; r < rank; r++) s += dp[(size_t) prev * rank + r] * hp[j * rank + r] * ds[(size_t) idx[j * k + c] * rank + r];
        s = val[j * k + c] + s;
        if (cap > 0.0f) s = cap * std::tanh(s / cap);
        if (s > best) best = s, pick = idx[j * k + c];
      }
      want[j] = prev = pick;
    }
    return want;
  };
  const std::vector<int32_t> want = ref_path(0.0f), want_cap = ref_path(30.0f);
  uint8_t *dpd = dev_of(pred), *dsc = dev_of(succ);
  float *dv = dev_of(val), *dh = dev_of(hp);
  int32_t *di = dev_of(idx), *dpath;
  CHECK(hipMalloc(&dpath, rows * 4) == hipSuccess);
  CHECK(q4x_df_select(dv, di, rows, k, dh, rank, dpd, dsc, vocab, anchor, 0.0f, dpath, nullptr));
  const std::vector<int32_t> got = host_of(dpath, rows);
  CHECK(std::memcmp(got.data(), want.data(), rows * 4) == 0);
  CHECK(q4x_df_select(dv, di, rows, k, dh, rank, dpd, dsc, vocab, anchor, 30.0f, dpath, nullptr));
  const std::vector<int32_t> got_cap = host_of(dpath, rows);
  CHECK(std::memcmp(got_cap.data(), want_cap.data(), rows * 4) == 0);
  // multi-lane q4x_df_select_lanes (4 lanes) bit-exact with 4 independent q4x_df_select calls
  {
    const uint32_t lanes = 4;
    std::vector<float> mval(lanes * rows * k), mhp = rand_vec(lanes * rows * rank);
    std::vector<int32_t> midx(lanes * rows * k), manch(lanes);
    for (uint32_t l = 0; l < lanes; l++) {
      manch[l] = (int32_t) ((77 + l * 313) % vocab);
      for (uint32_t j = 0; j < rows; j++)
        for (uint32_t c = 0; c < k; c++) {
          mval[(l * rows + j) * k + c] = 2.5f - 0.02f * (float) c + 0.1f * (float) l;
          midx[(l * rows + j) * k + c] = (int32_t) ((l * 97 + j * 131 + c * 17) % vocab);
        }
    }
    float *dmv = dev_of(mval), *dmh = dev_of(mhp);
    int32_t *dmi = dev_of(midx), *dma = dev_of(manch), *dmref, *dmgot;
    CHECK(hipMalloc(&dmref, lanes * rows * 4) == hipSuccess && hipMalloc(&dmgot, lanes * rows * 4) == hipSuccess);
    for (uint32_t l = 0; l < lanes; l++)
      CHECK(q4x_df_select(dmv + (size_t) l * rows * k, dmi + (size_t) l * rows * k, rows, k,
                          dmh + (size_t) l * rows * rank, rank, dpd, dsc, vocab, manch[l], 30.0f,
                          dmref + (size_t) l * rows, nullptr));
    CHECK(q4x_df_select_lanes(dmv, dmi, lanes, rows, k, dmh, rank, dpd, dsc, vocab, dma, 30.0f, dmgot, nullptr));
    CHECK(host_of(dmref, lanes * rows) == host_of(dmgot, lanes * rows));
    // Q4_K selector codebooks (rank = 256 and 512): 0-ULP exact against quant_dequant reference
    for (uint32_t qrank : {256u, 512u}) {
      const uint32_t qv = 64u, qrb = (qrank / QTYPE_Q4_K_VALUES) * QTYPE_Q4_K_BYTES;
      std::vector<uint8_t> qp((size_t) qv * qrb), qs((size_t) qv * qrb);
      auto fill_q4k = [&](std::vector<uint8_t>& buf) {
        for (size_t off = 0; off < buf.size(); off += QTYPE_Q4_K_BYTES) {
          const _Float16 d = (_Float16) (0.05f + 0.05f * std::fabs(rnd()));
          const _Float16 dmin = (_Float16) (0.03f + 0.04f * std::fabs(rnd()));
          std::memcpy(&buf[off], &d, 2);
          std::memcpy(&buf[off + 2], &dmin, 2);
          for (size_t i = 4; i < QTYPE_Q4_K_BYTES; i++) {
            seed = seed * 1664525u + 1013904223u;
            buf[off + i] = (uint8_t) ((seed >> 16) & 0xFFu);
          }
        }
      };
      fill_q4k(qp), fill_q4k(qs);
      uint8_t *dqp = dev_of(qp), *dqs = dev_of(qs);
      float *dfp, *dfs;
      CHECK(hipMalloc(&dfp, (size_t) qv * qrank * 4) == hipSuccess &&
            hipMalloc(&dfs, (size_t) qv * qrank * 4) == hipSuccess);
      CHECK(quant_dequant(QTYPE_Q4_K, dqp, (uint64_t) qv * qrank, dfp, nullptr) &&
            quant_dequant(QTYPE_Q4_K, dqs, (uint64_t) qv * qrank, dfs, nullptr));
      const std::vector<float> hfp = host_of(dfp, (size_t) qv * qrank), hfs = host_of(dfs, (size_t) qv * qrank);
      std::vector<float> qhp = rand_vec((size_t) lanes * rows * qrank);
      std::vector<int32_t> qidx((size_t) lanes * rows * k), qanch(lanes);
      for (uint32_t l = 0; l < lanes; l++) {
        qanch[l] = (int32_t) ((7 + l * 13) % qv);
        for (uint32_t j = 0; j < rows; j++)
          for (uint32_t c = 0; c < k; c++) qidx[(l * rows + j) * k + c] = (int32_t) ((l * 11 + j * 7 + c * 3) % qv);
      }
      float* dqhp = dev_of(qhp);
      int32_t *dqi = dev_of(qidx), *dqa = dev_of(qanch);
      for (float cap : {0.0f, 30.0f}) {
        std::vector<int32_t> qwant((size_t) lanes * rows);
        for (uint32_t l = 0; l < lanes; l++) {
          int32_t prev = qanch[l];
          for (uint32_t j = 0; j < rows; j++) {
            float best = -INFINITY;
            int32_t pick = -1;
            for (uint32_t c = 0; c < k; c++) {
              float s = 0.0f;
              const int32_t cand = qidx[(l * rows + j) * k + c];
              for (uint32_t r = 0; r < qrank; r++)
                s = s + (hfp[(size_t) prev * qrank + r] * qhp[(size_t) (l * rows + j) * qrank + r]) *
                            hfs[(size_t) cand * qrank + r];
              s = mval[(l * rows + j) * k + c] + s;
              if (cap > 0.0f) s = cap * std::tanh(s / cap);
              if (s > best) best = s, pick = cand;
            }
            qwant[(size_t) l * rows + j] = prev = pick;
          }
        }
        CHECK(q4x_df_select_lanes_typed(dmv, dqi, lanes, rows, k, dqhp, qrank, QTYPE_Q4_K, dqp, dqs, qv, dqa, cap,
                                        dmgot, nullptr));
        CHECK(host_of(dmgot, lanes * rows) == qwant);
      }
      CHECK(!q4x_df_select_lanes_typed(dmv, dqi, lanes, rows, k, dqhp, 128u, QTYPE_Q4_K, dqp, dqs, qv, dqa, 0.0f,
                                       dmgot, nullptr));
      hipFree(dqp), hipFree(dqs), hipFree(dfp), hipFree(dfs), hipFree(dqhp), hipFree(dqi), hipFree(dqa);
    }
    hipFree(dmv), hipFree(dmh), hipFree(dmi), hipFree(dma), hipFree(dmref), hipFree(dmgot);
  }
  // the score's val counted: candidate 5 lifted past every rank sum, its token each row's pick
  std::vector<float> lift = val;
  for (uint32_t j = 0; j < rows; j++) lift[j * k + 5] += 1000.0f;
  CHECK(hipMemcpy(dv, lift.data(), lift.size() * 4, hipMemcpyHostToDevice) == hipSuccess);
  CHECK(q4x_df_select(dv, di, rows, k, dh, rank, dpd, dsc, vocab, anchor, 0.0f, dpath, nullptr));
  const std::vector<int32_t> lifted = host_of(dpath, rows);
  for (uint32_t j = 0; j < rows; j++) CHECK(lifted[j] == idx[j * k + 5]);
  // a tie: candidates 3 and 9 of row 0 the same val and the same successor row (so the same score), both lifted
  // past the rest - the lower candidate, 3, picked
  std::vector<uint8_t> tied = succ;
  std::memcpy(&tied[(size_t) idx[9] * rb], &tied[(size_t) idx[3] * rb], rb);
  lift = val, lift[3] = lift[9] = 1000.0f;
  CHECK(hipMemcpy(dv, lift.data(), lift.size() * 4, hipMemcpyHostToDevice) == hipSuccess &&
        hipMemcpy(dsc, tied.data(), tied.size(), hipMemcpyHostToDevice) == hipSuccess);
  CHECK(q4x_df_select(dv, di, 1, k, dh, rank, dpd, dsc, vocab, anchor, 0.0f, dpath, nullptr));
  CHECK(host_of(dpath, 1)[0] == idx[3]);
  // out-of-range ids (e.g. INT32_MAX from an all-NaN topk row) and NaN scores never index pred/succ OOB: skipped, or -1
  std::vector<int32_t> bad_idx(rows * k, INT32_MAX);
  bad_idx[0] = -5, bad_idx[2] = idx[2];
  std::vector<float> bad_val(rows * k, 1.0f);
  bad_val[2] = 5.0f;
  CHECK(hipMemcpy(di, bad_idx.data(), bad_idx.size() * 4, hipMemcpyHostToDevice) == hipSuccess &&
        hipMemcpy(dv, bad_val.data(), bad_val.size() * 4, hipMemcpyHostToDevice) == hipSuccess);
  CHECK(q4x_df_select(dv, di, 2, k, dh, rank, dpd, dsc, vocab, anchor, 0.0f, dpath, nullptr));
  const std::vector<int32_t> bad_got = host_of(dpath, 2);
  CHECK(bad_got[0] == idx[2] && bad_got[1] == -1);
  // NaN val on all candidates of row 0: emits -1 across the chain
  std::fill(bad_val.begin(), bad_val.end(), NAN);
  CHECK(hipMemcpy(di, idx.data(), idx.size() * 4, hipMemcpyHostToDevice) == hipSuccess &&
        hipMemcpy(dv, bad_val.data(), bad_val.size() * 4, hipMemcpyHostToDevice) == hipSuccess);
  CHECK(q4x_df_select(dv, di, 2, k, dh, rank, dpd, dsc, vocab, anchor, 0.0f, dpath, nullptr));
  const std::vector<int32_t> nan_got = host_of(dpath, 2);
  CHECK(nan_got[0] == -1 && nan_got[1] == -1);
  CHECK(!q4x_df_select(dv, di, rows, Q4X_DF_TOPK + 1, dh, rank, dpd, dsc, vocab, anchor, 0.0f, dpath, nullptr));
  CHECK(!q4x_df_select(dv, di, rows, k, dh, rank, dpd, dsc, vocab, anchor, -1.0f, dpath, nullptr));
  CHECK(!q4x_df_select(dv, di, rows, k, dh, rank, dpd, dsc, 0, anchor, 0.0f, dpath, nullptr));
  CHECK(!q4x_df_select(dv, di, rows, k, dh, rank, dpd, dsc, vocab, (int32_t) vocab, 0.0f, dpath, nullptr));
  std::printf("  select: the greedy path through %u rows of %u candidates the reference's (%d %d %d ..; post_softcap 30 ok); its val"
              " counted; a tie the lower candidate\n", rows, k, got[0], got[1], got[2]);
  hipFree(dpd), hipFree(dsc), hipFree(dv), hipFree(dh), hipFree(di), hipFree(dpath);
}

static void ring_runs() {
  const uint32_t row = 512, n_runs = 18;  // crosses Q4X_DF_RING_RUNS (16)
  std::vector<uint32_t> rcap(n_runs), ns(n_runs);
  std::vector<int32_t> pos0(n_runs);
  uint32_t total = 0;
  for (uint32_t i = 0; i < n_runs; i++) {
    rcap[i] = 16 + (i % 5) * 8;
    ns[i] = i == 7 ? rcap[i] + 5 : 1 + (i * 3) % 9;  // run 7 wraps past ring capacity
    pos0[i] = (int32_t) (i * 19);
    total += ns[i];
  }
  const std::vector<float> k = rand_vec((size_t) total * row), v = rand_vec((size_t) total * row);
  float *dk = dev_of(k), *dv = dev_of(v);
  std::vector<float*> rk_ref(n_runs), rv_ref(n_runs), rk_got(n_runs), rv_got(n_runs);
  std::vector<Q4xDfRingRun> runs(n_runs);
  uint32_t t0 = 0;
  for (uint32_t i = 0; i < n_runs; i++) {
    const std::vector<float> init((size_t) rcap[i] * row, -9.0f);
    rk_ref[i] = dev_of(init), rv_ref[i] = dev_of(init);
    rk_got[i] = dev_of(init), rv_got[i] = dev_of(init);
    CHECK(q4x_df_ring(rk_ref[i], rcap[i], dk + (size_t) t0 * row, ns[i], row, pos0[i], nullptr));
    CHECK(q4x_df_ring(rv_ref[i], rcap[i], dv + (size_t) t0 * row, ns[i], row, pos0[i], nullptr));
    runs[i] = {rk_got[i], rv_got[i], rcap[i], t0, ns[i], pos0[i]};
    t0 += ns[i];
  }
  CHECK(q4x_df_ring_runs(runs.data(), n_runs, dk, dv, row, nullptr));
  for (uint32_t i = 0; i < n_runs; i++) {
    const std::vector<float> kr = host_of(rk_ref[i], (size_t) rcap[i] * row);
    const std::vector<float> kg = host_of(rk_got[i], (size_t) rcap[i] * row);
    const std::vector<float> vr = host_of(rv_ref[i], (size_t) rcap[i] * row);
    const std::vector<float> vg = host_of(rv_got[i], (size_t) rcap[i] * row);
    CHECK(std::memcmp(kr.data(), kg.data(), kr.size() * 4) == 0);
    CHECK(std::memcmp(vr.data(), vg.data(), vr.size() * 4) == 0);
    hipFree(rk_ref[i]), hipFree(rv_ref[i]), hipFree(rk_got[i]), hipFree(rv_got[i]);
  }
  Q4xDfRingRun bad = runs[0];
  bad.pos0 = -1;
  CHECK(!q4x_df_ring_runs(&bad, 1, dk, dv, row, nullptr));
  CHECK(!q4x_df_ring_runs(nullptr, 1, dk, dv, row, nullptr));
  hipFree(dk), hipFree(dv);
  std::printf("  ring_runs: %u lanes (incl. wrap & >16 chunk) match q4x_df_ring bit for bit\n", n_runs);
}

static void markov_pick() {
  for (uint32_t type : {(uint32_t) QTYPE_Q8_0, (uint32_t) QTYPE_BF16}) {
    for (uint32_t cols : {64u, 128u, 192u, 256u}) {
      const uint32_t rows = cols >= 128 ? 16384u : 7u;  // both large (>160 blocks) and tiny (<160 blocks)
      const uint32_t stride = rows * 3 + 17;            // strided logits like B * V
      const QTypeInfo* qi = qtype_info(type);
      const uint64_t rb = (uint64_t) (cols / qi->values) * qi->bytes;
      std::vector<uint8_t> hw((size_t) rows * rb);
      if (type == QTYPE_Q8_0) {
        std::vector<float> tmp;
        for (uint32_t r = 0; r < rows; r++) q8_row(&hw[(size_t) r * rb], cols, tmp);
      } else {
        for (uint32_t r = 0; r < rows; r++)
          for (uint32_t c = 0; c < cols; c++) {
            const float f = rnd() * 0.25f;
            uint32_t u;
            std::memcpy(&u, &f, 4);
            const uint16_t bf = (uint16_t) (u >> 16);
            std::memcpy(&hw[(size_t) r * rb + (size_t) c * 2], &bf, 2);
          }
      }
      uint8_t* dw = dev_of(hw);
      for (uint32_t nt : {1u, 2u, 4u, 7u, 8u}) {
        std::vector<float> hx = rand_vec((size_t) nt * cols);
        std::vector<float> hl = rand_vec((size_t) nt * stride);
        if (rows >= 100 && nt >= 4) {
          // tie on lane 1 (two identical rows of w + equal logits -> lower index wins)
          std::memcpy(&hw[(size_t) 77 * rb], &hw[(size_t) 19 * rb], rb);
          CHECK(hipMemcpy(dw, hw.data(), hw.size(), hipMemcpyHostToDevice) == hipSuccess);
          hl[(size_t) 1 * stride + 19] = hl[(size_t) 1 * stride + 77] = 1e6f;
          // NaN on lane 2 -> -1 for lane 2 only
          hl[(size_t) 2 * stride + 123] = NAN;
          // all -INFINITY on lane 3 -> row 0 wins
          for (uint32_t r = 0; r < rows; r++) hl[(size_t) 3 * stride + r] = -INFINITY;
        }
        float *dx = dev_of(hx), *dl_ref = dev_of(hl), *dl_got = dev_of(hl), *dmlog;
        int32_t *dout_ref, *dout_got;
        void *scr_ref, *scr_got;
        CHECK(hipMalloc(&dmlog, (size_t) nt * rows * 4) == hipSuccess &&
              hipMalloc(&dout_ref, (size_t) nt * 4) == hipSuccess &&
              hipMalloc(&dout_got, (size_t) nt * 4) == hipSuccess &&
              hipMalloc(&scr_ref, ops_argmax_scratch(nt)) == hipSuccess &&
              hipMalloc(&scr_got, q4x_df_markov_scratch(nt)) == hipSuccess);
        CHECK(q4x_df_markov_takes(type, cols, nt));
        CHECK(mv_strided(type, dw, rows, cols, dx, cols, nt, dmlog, rows, nullptr) &&
              ops_add_strided(dl_ref, stride, dmlog, rows, rows, nt, nullptr) &&
              ops_argmax(dl_ref, rows, nt, stride, dout_ref, scr_ref, nullptr));
        CHECK(q4x_df_markov_pick(type, dw, dx, dl_got, stride, rows, cols, nt, dout_got, scr_got, nullptr));
        const std::vector<int32_t> ref = host_of(dout_ref, nt), got = host_of(dout_got, nt);
        CHECK(std::memcmp(ref.data(), got.data(), (size_t) nt * 4) == 0);
        if (rows >= 100 && nt >= 4) CHECK(got[1] == 19 && got[2] == -1 && got[3] == 0);
        CHECK(q4x_df_markov_pick_finite(type, dw, dx, dl_got, stride, rows, cols, nt, dout_got, scr_got, nullptr));
        const std::vector<int32_t> got_fin = host_of(dout_got, nt);
        for (uint32_t t = 0; t < nt; t++) {
          const int32_t want = (rows >= 100 && nt >= 4 && t == 3) ? -1 : ref[t];
          CHECK(got_fin[t] == want);
        }
        if (rows >= 100 && nt >= 4) {
          hl[(size_t) 0 * stride + 5] = INFINITY;
          CHECK(hipMemcpy(dl_got, hl.data(), hl.size() * 4, hipMemcpyHostToDevice) == hipSuccess);
          CHECK(q4x_df_markov_pick_finite(type, dw, dx, dl_got, stride, rows, cols, nt, dout_got, scr_got, nullptr));
          const std::vector<int32_t> got_inf = host_of(dout_got, nt);
          CHECK(got_inf[0] == -1 && got_inf[1] == 19 && got_inf[2] == -1 && got_inf[3] == -1);
        }
        hipFree(dx), hipFree(dl_ref), hipFree(dl_got), hipFree(dmlog), hipFree(dout_ref), hipFree(dout_got),
            hipFree(scr_ref), hipFree(scr_got);
      }
      hipFree(dw);
    }
  }
  CHECK(!q4x_df_markov_takes(QTYPE_F32, 128, 1));
  CHECK(!q4x_df_markov_takes(QTYPE_Q8_0, 288, 1));
  CHECK(!q4x_df_markov_takes(QTYPE_Q8_0, 48, 1));
  CHECK(!q4x_df_markov_takes(QTYPE_Q8_0, 128, 0));
  CHECK(!q4x_df_markov_takes(QTYPE_Q8_0, 128, Q4X_DF_MARKOV_MAX_TOK + 1));
  std::printf("  markov_pick: Q8_0 & BF16 (cols 64/128/192/256, rows 7/16384, nt 1..8, tie/NaN/-inf) match mv+add+argmax bit for bit\n");
}

static void fused_qk_and_seed() {
  const uint32_t nt = 14, hq = 32, hk = 2, hd = Q4X_DF_HEAD, qs = hq * hd, ks = hk * hd;
  const float eps = 1e-6f, base = 5000000.0f;
  std::vector<float> hq0 = rand_vec((size_t) nt * qs), hk0 = rand_vec((size_t) nt * ks);
  std::vector<float> hv0 = rand_vec((size_t) nt * ks);
  std::vector<float> hwq = rand_vec(hd), hwk = rand_vec(hd);
  std::vector<int32_t> hpos(nt);
  for (uint32_t i = 0; i < nt; i++) hpos[i] = 100 + (int32_t) (i * 3);
  float *dq_ref = dev_of(hq0), *dk_ref = dev_of(hk0), *dq_got = dev_of(hq0), *dk_got = dev_of(hk0);
  float *dwq = dev_of(hwq), *dwk = dev_of(hwk), *dv = dev_of(hv0);
  int32_t* dpos = dev_of(hpos);
  CHECK(ops_rms(dq_ref, hd, hd, dwq, eps, nt * hq, dq_ref, hd, nullptr) &&
        q4x_df_rope(dq_ref, nt, hq, qs, dpos, base, nullptr) &&
        ops_rms(dk_ref, hd, hd, dwk, eps, nt * hk, dk_ref, hd, nullptr) &&
        q4x_df_rope(dk_ref, nt, hk, ks, dpos, base, nullptr));
  CHECK(q4x_df_qk_rms_rope(dq_got, dk_got, nt, hq, hk, qs, ks, dwq, dwk, eps, dpos, 0, base, nullptr));
  CHECK(host_of(dq_ref, (size_t) nt * qs) == host_of(dq_got, (size_t) nt * qs));
  CHECK(host_of(dk_ref, (size_t) nt * ks) == host_of(dk_got, (size_t) nt * ks));
  // no positions (pos NULL: pos0 + i, single-lane df_draft's) against the unfused ops over pos0 + i spelled out
  {
    const int32_t pos0 = 4093;
    std::vector<int32_t> cpos(nt);
    for (uint32_t i = 0; i < nt; i++) cpos[i] = pos0 + (int32_t) i;
    int32_t* dcpos = dev_of(cpos);
    float *dq_r = dev_of(hq0), *dk_r = dev_of(hk0), *dq_g = dev_of(hq0), *dk_g = dev_of(hk0);
    CHECK(ops_rms(dq_r, hd, hd, dwq, eps, nt * hq, dq_r, hd, nullptr) &&
          q4x_df_rope(dq_r, nt, hq, qs, dcpos, base, nullptr) &&
          ops_rms(dk_r, hd, hd, dwk, eps, nt * hk, dk_r, hd, nullptr) &&
          q4x_df_rope(dk_r, nt, hk, ks, dcpos, base, nullptr));
    CHECK(q4x_df_qk_rms_rope(dq_g, dk_g, nt, hq, hk, qs, ks, dwq, dwk, eps, nullptr, pos0, base, nullptr));
    CHECK(host_of(dq_r, (size_t) nt * qs) == host_of(dq_g, (size_t) nt * qs));
    CHECK(host_of(dk_r, (size_t) nt * ks) == host_of(dk_g, (size_t) nt * ks));
    hipFree(dcpos), hipFree(dq_r), hipFree(dk_r), hipFree(dq_g), hipFree(dk_g);
  }

  // fused k_rms_rope_ring_f16 vs ops_rms + q4x_df_rope + q4x_df_ring + (_Float16) cast across 2 lanes (incl. wrap)
  const uint32_t ring = 10, n0 = 4, n1 = 10;
  const int32_t p0 = 7, p1 = 15;
  std::vector<int32_t> spos(nt);
  for (uint32_t i = 0; i < n0; i++) spos[i] = p0 + (int32_t) i;
  for (uint32_t i = 0; i < n1; i++) spos[n0 + i] = p1 + (int32_t) i;
  int32_t* dspos = dev_of(spos);
  float *dk_s = dev_of(hk0), *rk0, *rv0, *rk1, *rv1;
  uint16_t *rk0_f16, *rv0_f16, *rk1_f16, *rv1_f16;
  CHECK(hipMalloc(&rk0, (size_t) ring * ks * 4) == hipSuccess && hipMalloc(&rv0, (size_t) ring * ks * 4) == hipSuccess &&
        hipMalloc(&rk1, (size_t) ring * ks * 4) == hipSuccess && hipMalloc(&rv1, (size_t) ring * ks * 4) == hipSuccess &&
        hipMalloc(&rk0_f16, (size_t) ring * ks * 2) == hipSuccess &&
        hipMalloc(&rv0_f16, (size_t) ring * ks * 2) == hipSuccess &&
        hipMalloc(&rk1_f16, (size_t) ring * ks * 2) == hipSuccess &&
        hipMalloc(&rv1_f16, (size_t) ring * ks * 2) == hipSuccess);
  CHECK(hipMemset(rk0, 0, (size_t) ring * ks * 4) == hipSuccess && hipMemset(rv0, 0, (size_t) ring * ks * 4) == hipSuccess &&
        hipMemset(rk1, 0, (size_t) ring * ks * 4) == hipSuccess && hipMemset(rv1, 0, (size_t) ring * ks * 4) == hipSuccess &&
        hipMemset(rk0_f16, 0, (size_t) ring * ks * 2) == hipSuccess &&
        hipMemset(rv0_f16, 0, (size_t) ring * ks * 2) == hipSuccess &&
        hipMemset(rk1_f16, 0, (size_t) ring * ks * 2) == hipSuccess &&
        hipMemset(rv1_f16, 0, (size_t) ring * ks * 2) == hipSuccess);
  CHECK(ops_rms(dk_s, hd, hd, dwk, eps, nt * hk, dk_s, hd, nullptr) &&
        q4x_df_rope(dk_s, nt, hk, ks, dspos, base, nullptr));
  Q4xDfRingRun rref[2] = {{rk0, rv0, ring, 0, n0, p0}, {rk1, rv1, ring, n0, n1, p1}};
  Q4xDfRingRun rgot[2] = {{(float*) rk0_f16, (float*) rv0_f16, ring, 0, n0, p0},
                          {(float*) rk1_f16, (float*) rv1_f16, ring, n0, n1, p1}};
  CHECK(q4x_df_ring_runs(rref, 2, dk_s, dv, ks, nullptr));
  float* dk_raw = dev_of(hk0);
  int32_t* dovf = dev_of(std::vector<int32_t>{0});
  CHECK(q4x_df_k_rms_rope_ring_f16(rgot, 2, dk_raw, dv, hk, ks, dwk, eps, base, dovf, nullptr));
  CHECK(host_of(dovf, 1)[0] == 0);
  auto chk_f16 = [&](const float* dref, const uint16_t* dgot) {
    const std::vector<float> a = host_of(dref, (size_t) ring * ks);
    const std::vector<uint16_t> b = host_of(dgot, (size_t) ring * ks);
    for (size_t i = 0; i < a.size(); i++) {
      _Float16 h = (_Float16) a[i];
      uint16_t u;
      std::memcpy(&u, &h, 2);
      CHECK(u == b[i]);
    }
  };
  chk_f16(rk0, rk0_f16), chk_f16(rv0, rv0_f16), chk_f16(rk1, rk1_f16), chk_f16(rv1, rv1_f16);
  {  // a value past f16's range (the last token's last V of lane 1): the flag set, as mm_x16's
    std::vector<float> hv_big = host_of(dv, (size_t) nt * ks);
    hv_big[(size_t) (nt - 1) * ks + ks - 1] = 1.0e5f;
    float* dv_big = dev_of(hv_big);
    CHECK(q4x_df_k_rms_rope_ring_f16(rgot, 2, dk_raw, dv_big, hk, ks, dwk, eps, base, dovf, nullptr));
    CHECK(host_of(dovf, 1)[0] == 1);
    hipFree(dv_big);
  }
  hipFree(dq_ref), hipFree(dk_ref), hipFree(dq_got), hipFree(dk_got), hipFree(dwq), hipFree(dwk), hipFree(dv),
      hipFree(dpos), hipFree(dspos), hipFree(dk_s), hipFree(dk_raw), hipFree(rk0), hipFree(rv0), hipFree(rk1),
      hipFree(rv1), hipFree(rk0_f16), hipFree(rv0_f16), hipFree(rk1_f16), hipFree(rv1_f16), hipFree(dovf);
  std::printf("  fused_qk_and_seed: qk_rms_rope & k_rms_rope_ring_f16 match unfused bit for bit\n");
}

int main() {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  std::printf("[test_q4x_dflash_ops_gpu] start\n");
  int ndev = 0;
  if (hipGetDeviceCount(&ndev) != hipSuccess || !ndev) return std::printf("[test_q4x_dflash_ops_gpu] skipped: no GPU\n"), 77;
  rope();
  conv();
  conv_fused();
  ring_attn(8, 2, false), ring_attn(8, 2, true);    // Qwen3.8 / Inkling-2: 4 a KV head; then causal
  ring_attn(16, 2, true), ring_attn(16, 2, false);  // Qwen4's DFlash2: 16 over 2
  ring_runs();
  topk();
  softcap();
  select();
  markov_pick();
  fused_qk_and_seed();
  std::printf("[test_q4x_dflash_ops_gpu] ok\n");
  return 0;
}
