// the vision transformer's steps (osmos/gpu/vit_ops.h) against double-precision references on seeded data: the patch
// embedding with its position taps, LayerNorm (its F32 and its tiled f16, a merger's 4 rows one), the MLP's bias and
// both GELUs, the residual (bit for bit), the qkv's rotary and tiles, the bidirectional attention at sizes that pad
// (n 64, 100, 333; heads of 72 and 64 dims) - and every step twice, the same bits. needs a GPU; 77 without.
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "x16.h"

extern "C" {
#include "osmos/gpu/mm.h"
#include "osmos/gpu/vit_ops.h"
#include "osmos/model/qtype.h"
}

#define CHECK(x)                                                                 \
  do {                                                                           \
    if (!(x)) {                                                                  \
      std::fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #x); \
      std::_Exit(1);                                                             \
    }                                                                            \
  } while (0)

static uint64_t g_seed = 0x9e3779b97f4a7c15ull;
static float noise(float scale) {  // uniform in [-scale, scale)
  g_seed = g_seed * 6364136223846793005ull + 1442695040888963407ull;
  return scale * ((float) (g_seed >> 40) / (float) (1ull << 24) * 2.0f - 1.0f);
}

template <typename T>
static T* dev(const std::vector<T>& h) {
  T* d = nullptr;
  CHECK(hipMalloc(&d, h.size() * sizeof(T) + 16) == hipSuccess);
  CHECK(hipMemcpy(d, h.data(), h.size() * sizeof(T), hipMemcpyHostToDevice) == hipSuccess);
  return d;
}
template <typename T>
static std::vector<T> host(const T* d, size_t n) {
  std::vector<T> h(n);
  CHECK(hipDeviceSynchronize() == hipSuccess);
  CHECK(hipMemcpy(h.data(), d, n * sizeof(T), hipMemcpyDeviceToHost) == hipSuccess);
  return h;
}
static void* zeros(size_t bytes) {
  void* d = nullptr;
  CHECK(hipMalloc(&d, bytes + 16) == hipSuccess && hipMemset(d, 0, bytes + 16) == hipSuccess);
  return d;
}
static uint32_t whole(uint32_t n, uint32_t m) { return (n + m - 1) / m * m; }
static float h2f(_Float16 h) { return (float) h; }

static void patch_embed() {
  const uint32_t n = 70, k = 48, dim = 80, side = 4;
  std::vector<float> px(n * k), w(dim * k), b(dim), pos(side * side * dim), wts(n * 4);
  std::vector<int32_t> taps(n * 4);
  for (auto& v : px) v = noise(1.0f);
  for (auto& v : w) v = noise(0.2f);
  for (auto& v : b) v = noise(0.5f);
  for (auto& v : pos) v = noise(1.0f);
  for (uint32_t i = 0; i < n * 4; i++) taps[i] = (int32_t) ((i * 7 + 3) % (side * side)), wts[i] = noise(0.5f) + 0.5f;
  float *dpx = dev(px), *dw = dev(w), *db = dev(b), *dpos = dev(pos), *dwt = dev(wts), *dh = (float*) zeros(n * dim * 4);
  int32_t* dt = dev(taps);
  CHECK(vit_patch_embed(dpx, n, k, dw, db, dim, dt, dwt, dpos, dh, nullptr));
  auto h1 = host(dh, n * dim);
  CHECK(vit_patch_embed(dpx, n, k, dw, db, dim, dt, dwt, dpos, dh, nullptr));
  auto h2 = host(dh, n * dim);
  CHECK(std::memcmp(h1.data(), h2.data(), n * dim * 4) == 0);
  double worst = 0;
  for (uint32_t t = 0; t < n; t++)
    for (uint32_t o = 0; o < dim; o++) {
      double s = b[o];
      for (uint32_t c = 0; c < k; c++) s += (double) w[o * k + c] * px[t * k + c];
      for (int j = 0; j < 4; j++) s += (double) pos[taps[4 * t + j] * dim + o] * wts[4 * t + j];
      worst = std::fmax(worst, std::fabs(s - h1[t * dim + o]) / (1.0 + std::fabs(s)));
    }
  CHECK(worst < 1e-5);
  std::printf("  patch embedding: %u x %u from %u, the taps' sum: within %.1e of double, twice the same bits\n", n, dim,
              k, worst);
  (void) hipFree(dpx), (void) hipFree(dw), (void) hipFree(db), (void) hipFree(dpos), (void) hipFree(dwt), (void) hipFree(dh), (void) hipFree(dt);
}

static void layernorm() {
  const uint32_t n = 36, dim = 96, group = 4;  // 9 merged rows: x16's tile of 16 rows, 7 of them pad
  std::vector<float> x(n * dim), w(dim), b(dim);
  for (uint32_t i = 0; i < n * dim; i++) x[i] = noise(3.0f) + (i % dim == 5 ? 40.0f : 0.0f);
  for (auto& v : w) v = noise(1.0f) + 1.0f;
  for (auto& v : b) v = noise(0.3f);
  const uint32_t xts = group * dim, rows16 = whole(n / group, 16);
  float *dx = dev(x), *dw = dev(w), *db = dev(b), *dy = (float*) zeros(n * dim * 4);
  _Float16* x16 = (_Float16*) zeros((size_t) rows16 * xts * 2);
  (void) hipMemset(x16, 0x7b, (size_t) rows16 * xts * 2);  // the pad rows must be written, not left
  int32_t* ovf = (int32_t*) zeros(4);
  CHECK(vit_layernorm(dx, n, dim, dw, db, 1e-6f, dy, x16, group, ovf, nullptr));
  auto y = host(dy, n * dim);
  auto xh = host(x16, (size_t) rows16 * xts);
  double worst = 0;
  for (uint32_t t = 0; t < n; t++) {
    double mean = 0, var = 0;
    for (uint32_t c = 0; c < dim; c++) mean += x[t * dim + c];
    mean /= dim;
    for (uint32_t c = 0; c < dim; c++) var += (x[t * dim + c] - mean) * (x[t * dim + c] - mean);
    var /= dim;
    for (uint32_t c = 0; c < dim; c++) {
      const double r = (x[t * dim + c] - mean) / std::sqrt(var + 1e-6) * w[c] + b[c];
      worst = std::fmax(worst, std::fabs(r - y[t * dim + c]));
      CHECK(h2f(xh[mm::x16_at(t / group, t % group * dim + c, xts)]) == (float) (_Float16) y[t * dim + c]);
    }
  }
  for (uint32_t r = n / group; r < rows16; r++)
    for (uint32_t c = 0; c < xts; c++) CHECK(h2f(xh[mm::x16_at(r, c, xts)]) == 0.0f);
  CHECK(worst < 2e-5 && host(ovf, 1)[0] == 0);
  std::printf("  layernorm: within %.1e of double; its f16 a merger's %u rows one, the pad rows zero\n", worst, group);
  (void) hipFree(dx), (void) hipFree(dw), (void) hipFree(db), (void) hipFree(dy), (void) hipFree(x16), (void) hipFree(ovf);
}

static void bias_act() {
  const uint32_t n = 21, cols = 40, xts = 48;
  std::vector<float> y(n * cols), b(cols);
  for (auto& v : y) v = noise(6.0f);
  for (auto& v : b) v = noise(1.0f);
  float *dy = dev(y), *db = dev(b);
  const uint32_t rows = whole(n, 16);
  _Float16 *x16 = (_Float16*) zeros((size_t) rows * xts * 2), *lo16 = (_Float16*) zeros((size_t) rows * xts * 2);
  int32_t* ovf = (int32_t*) zeros(4);
  for (int a = 0; a < 2; a++) {
    (void) hipMemset(x16, 0x7b, (size_t) rows * xts * 2);
    CHECK(vit_bias_act(dy, n, cols, cols, db, a ? VIT_GELU_ERF : VIT_GELU_TANH, x16, lo16, xts, ovf, nullptr));
    auto xh = host(x16, (size_t) rows * xts), xl = host(lo16, (size_t) rows * xts);
    for (uint32_t t = 0; t < rows; t++)
      for (uint32_t c = 0; c < xts; c++) {
        const float got = h2f(xh[mm::x16_at(t, c, xts)]);
        const double both = (double) got + h2f(xl[mm::x16_at(t, c, xts)]);
        if (t >= n || c >= cols) {
          CHECK(got == 0.0f);
          continue;
        }
        const double z = (double) y[t * cols + c] + b[c];
        const double r = a ? 0.5 * z * (1 + std::erf(z / std::sqrt(2.0)))
                           : 0.5 * z * (1 + std::tanh(std::sqrt(2.0 / M_PI) * (z + 0.044715 * z * z * z)));
        CHECK(std::fabs(got - r) <= 1e-3 * (1 + std::fabs(r)));  // f16's rounding
        CHECK(std::fabs(both - r) <= 2e-6 * (1 + std::fabs(r)));  // the two parts: the F32 value's
      }
  }
  CHECK(host(ovf, 1)[0] == 0);
  // Regression for gridDim.y > 65535 (e.g. Muse --vision-tokens 16384 -> 65536 ViT patches): n > 65535 must work
  {
    const uint32_t bn = 65552, bc = 16, bx = 16;
    std::vector<float> by((size_t) bn * bc, 0.0f), bb(bc, 0.25f);
    by[0] = 1.0f;
    by[(size_t) (bn - 1) * bc + (bc - 1)] = -1.5f;
    float *dby = dev(by), *dbb = dev(bb);
    _Float16 *bhi = (_Float16*) zeros((size_t) bn * bx * 2), *blo = (_Float16*) zeros((size_t) bn * bx * 2);
    CHECK(vit_bias_act(dby, bn, bc, bc, dbb, VIT_GELU_ERF, bhi, blo, bx, ovf, nullptr));
    auto bh = host(bhi, (size_t) bn * bx);
    const double z0 = 1.25, r0 = 0.5 * z0 * (1.0 + std::erf(z0 / std::sqrt(2.0)));
    const double z1 = -1.25, r1 = 0.5 * z1 * (1.0 + std::erf(z1 / std::sqrt(2.0)));
    CHECK(std::fabs(h2f(bh[mm::x16_at(0, 0, bx)]) - r0) <= 2e-3);
    CHECK(std::fabs(h2f(bh[mm::x16_at(bn - 1, bc - 1, bx)]) - r1) <= 2e-3);
    CHECK(host(ovf, 1)[0] == 0);
    (void) hipFree(dby), (void) hipFree(dbb), (void) hipFree(bhi), (void) hipFree(blo);
  }
  std::printf("  bias + GELU (tanh, erf, n=65552): within f16's rounding of double, its two parts within 2e-6, the pad zero\n");
  (void) hipFree(dy), (void) hipFree(db), (void) hipFree(x16), (void) hipFree(lo16), (void) hipFree(ovf);
}

static void residual() {
  const uint32_t n = 13, dim = 50;
  std::vector<float> h(n * dim), y(n * dim), y2(n * dim), b(dim);
  for (auto& v : h) v = noise(10.0f);
  for (auto& v : y) v = noise(3.0f);
  for (auto& v : y2) v = noise(0.01f);
  for (auto& v : b) v = noise(1.0f);
  float *dh = dev(h), *dy = dev(y), *dy2 = dev(y2), *db = dev(b);
  CHECK(vit_residual(dh, dy, dy2, db, nullptr, n, dim, nullptr));
  auto got = host(dh, n * dim);
  for (uint32_t i = 0; i < n * dim; i++) {
    volatile float sum = y[i] + y2[i];
    volatile float add = sum + b[i % dim];
    volatile float want = h[i] + add;
    CHECK(got[i] == want);
  }
  std::printf("  residual: h + ((y + y2) + b), bit for bit\n");
  (void) hipFree(dh), (void) hipFree(dy), (void) hipFree(dy2), (void) hipFree(db);
}

static std::vector<uint16_t> bf16_weights(uint32_t rows, uint32_t cols, float scale) {
  std::vector<uint16_t> w((size_t) rows * cols);
  for (auto& v : w) {
    const float f = noise(scale);
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    v = (uint16_t) (u >> 16);
  }
  return w;
}

static std::vector<_Float16> tiled_x16(uint32_t n, uint32_t cols, float scale, std::vector<_Float16>* lo_out) {
  const uint32_t rows = whole(n, 16);
  std::vector<_Float16> hi((size_t) rows * cols, (_Float16) 0.0f);
  if (lo_out) lo_out->assign((size_t) rows * cols, (_Float16) 0.0f);
  for (uint32_t t = 0; t < n; t++)
    for (uint32_t c = 0; c < cols; c++) {
      const float v = noise(scale);
      const _Float16 h = (_Float16) v;
      const uint64_t off = mm::x16_at(t, c, cols);
      hi[off] = h;
      if (lo_out) (*lo_out)[off] = (_Float16) (v - (float) h);
    }
  return hi;
}

static void fused_bf16() {
  // 1. vit_out_residual vs mm_tokens_x16 + vit_residual (n=13 partial tile, n=272 multi-BN block)
  for (uint32_t n : {13u, 272u}) {
    const uint32_t rows = 128, cols = 192;
    auto w = bf16_weights(rows, cols, 0.25f);
    auto x = tiled_x16(n, cols, 2.0f, nullptr);
    std::vector<float> h0((size_t) n * rows), b(rows);
    for (auto& v : h0) v = noise(5.0f);
    for (auto& v : b) v = noise(0.5f);
    uint16_t* dw = dev(w);
    _Float16* dx = dev(x);
    float *dh_ref = dev(h0), *dh_got = dev(h0), *db = dev(b), *dy = (float*) zeros((size_t) n * rows * 4);
    CHECK(mm_tokens_x16(QTYPE_BF16, dw, rows, dy, rows, nullptr, 0, nullptr, 0, cols, dx, n, nullptr));
    CHECK(vit_residual(dh_ref, dy, nullptr, db, nullptr, n, rows, nullptr));
    CHECK(vit_out_residual(dw, rows, cols, dx, n, db, dh_got, nullptr));
    auto r = host(dh_ref, (size_t) n * rows), g = host(dh_got, (size_t) n * rows);
    CHECK(std::memcmp(r.data(), g.data(), r.size() * 4) == 0);
    // also NULL bias
    float* dh_nb_ref = dev(h0);
    float* dh_nb_got = dev(h0);
    CHECK(vit_residual(dh_nb_ref, dy, nullptr, nullptr, nullptr, n, rows, nullptr));
    CHECK(vit_out_residual(dw, rows, cols, dx, n, nullptr, dh_nb_got, nullptr));
    auto rnb = host(dh_nb_ref, (size_t) n * rows), gnb = host(dh_nb_got, (size_t) n * rows);
    CHECK(std::memcmp(rnb.data(), gnb.data(), rnb.size() * 4) == 0);
    (void) hipFree(dw), (void) hipFree(dx), (void) hipFree(dh_ref), (void) hipFree(dh_got), (void) hipFree(db),
        (void) hipFree(dy), (void) hipFree(dh_nb_ref), (void) hipFree(dh_nb_got);
  }
  // 2. vit_up_bias_act vs mm_tokens_x16 + vit_bias_act (rows=144 padded to xts=256, both GELU modes)
  for (uint32_t n : {13u, 272u}) {
    const uint32_t rows = 144, cols = 128, xts = 256, npad = whole(n, 16);
    auto w = bf16_weights(rows, cols, 0.25f);
    auto x = tiled_x16(n, cols, 2.0f, nullptr);
    std::vector<float> b(rows);
    for (auto& v : b) v = noise(0.5f);
    uint16_t* dw = dev(w);
    _Float16* dx = dev(x);
    float *db = dev(b), *dy = (float*) zeros((size_t) n * rows * 4);
    const size_t ob = (size_t) npad * xts * 2;
    _Float16 *rhi = (_Float16*) zeros(ob), *rlo = (_Float16*) zeros(ob);
    _Float16 *ghi = (_Float16*) zeros(ob), *glo = (_Float16*) zeros(ob);
    int32_t *ov_r = (int32_t*) zeros(4), *ov_g = (int32_t*) zeros(4);
    CHECK(mm_tokens_x16(QTYPE_BF16, dw, rows, dy, rows, nullptr, 0, nullptr, 0, cols, dx, n, nullptr));
    for (int a = 0; a < 2; a++) {
      const VitAct act = a ? VIT_GELU_ERF : VIT_GELU_TANH;
      (void) hipMemset(rhi, 0x7b, ob), (void) hipMemset(rlo, 0x7b, ob);
      (void) hipMemset(ghi, 0x7b, ob), (void) hipMemset(glo, 0x7b, ob);
      CHECK(vit_bias_act(dy, n, rows, rows, db, act, rhi, rlo, xts, ov_r, nullptr));
      CHECK(vit_up_bias_act(dw, rows, cols, dx, n, db, act, ghi, glo, xts, ov_g, nullptr));
      auto rh = host(rhi, (size_t) npad * xts), gh = host(ghi, (size_t) npad * xts);
      auto rl = host(rlo, (size_t) npad * xts), gl = host(glo, (size_t) npad * xts);
      CHECK(std::memcmp(rh.data(), gh.data(), ob) == 0);
      CHECK(std::memcmp(rl.data(), gl.data(), ob) == 0);
      CHECK(host(ov_r, 1)[0] == 0 && host(ov_g, 1)[0] == 0);
    }
    (void) hipFree(dw), (void) hipFree(dx), (void) hipFree(db), (void) hipFree(dy), (void) hipFree(rhi),
        (void) hipFree(rlo), (void) hipFree(ghi), (void) hipFree(glo), (void) hipFree(ov_r), (void) hipFree(ov_g);
  }
  // 3. vit_down_residual vs two mm_tokens_x16 + vit_residual (Tuned<kBF16> Shape<128,8,8>: cols=2176 and Qwen3-VL's 4352)
  for (uint32_t cols : {2176u, 4352u}) {
    for (uint32_t n : {13u, 140u}) {
      const uint32_t rows = 128;
      auto w = bf16_weights(rows, cols, 0.1f);
      std::vector<_Float16> xlo;
      auto xhi = tiled_x16(n, cols, 2.0f, &xlo);
      std::vector<float> h0((size_t) n * rows), b(rows);
      for (auto& v : h0) v = noise(5.0f);
      for (auto& v : b) v = noise(0.5f);
      uint16_t* dw = dev(w);
      _Float16 *dxh = dev(xhi), *dxl = dev(xlo);
      float *dh_ref = dev(h0), *dh_got = dev(h0), *db = dev(b);
      float *dy1 = (float*) zeros((size_t) n * rows * 4), *dy2 = (float*) zeros((size_t) n * rows * 4);
      CHECK(mm_tokens_x16(QTYPE_BF16, dw, rows, dy1, rows, nullptr, 0, nullptr, 0, cols, dxh, n, nullptr));
      CHECK(mm_tokens_x16(QTYPE_BF16, dw, rows, dy2, rows, nullptr, 0, nullptr, 0, cols, dxl, n, nullptr));
      CHECK(vit_residual(dh_ref, dy1, dy2, db, nullptr, n, rows, nullptr));
      CHECK(vit_down_residual(dw, rows, cols, dxh, dxl, n, db, nullptr, dh_got, nullptr));
      auto r = host(dh_ref, (size_t) n * rows), g = host(dh_got, (size_t) n * rows);
      CHECK(std::memcmp(r.data(), g.data(), r.size() * 4) == 0);
      (void) hipFree(dw), (void) hipFree(dxh), (void) hipFree(dxl), (void) hipFree(dh_ref), (void) hipFree(dh_got),
          (void) hipFree(db), (void) hipFree(dy1), (void) hipFree(dy2);
    }
  }
  std::printf("  fused BF16 (out+res, up+gelu, down+res): bit for bit against mm_tokens_x16 + vit_residual/bias_act\n");
}

static void swiglu_scaled() {
  // Test per-token exact power-of-two scaling in vit_swiglu -> vit_down_residual & unfused vit_residual across:
  // - padded cols (cols=2000 -> xts=2176, Tuned<kBF16> Shape<128,8,8>), exact Pixtral width (6144), and wide fallback (>6144: 8192)
  // - normal rows (0-ULP with unscaled), boundary (65484.8 / 65504.5 / 65536), Pixtral L29 (65813 / 330k), 2.5M
  struct Case {
    uint32_t n, cols, xts, rows;
  } cases[] = {{19, 2000, 2176, 64}, {19, 6144, 6144, 64}, {13, 8192, 8192, 64}};
  for (const auto& cs : cases) {
    const uint32_t n = cs.n, cols = cs.cols, xts = cs.xts, rows = cs.rows, npad = whole(n, 16);
    std::vector<float> gv((size_t) n * cols), uv((size_t) n * cols), h0((size_t) n * rows), b(rows);
    for (auto& v : gv) v = noise(4.0f);
    for (auto& v : uv) v = noise(4.0f);
    for (auto& v : h0) v = noise(5.0f);
    for (auto& v : b) v = noise(0.5f);
    // Inject exact F16 subnormal/halfway-tie values on row 0 (catches AMDGPU v_fma_mixlo_f16 fusion vs v_cvt_f16_f32)
    for (uint32_t k = 0; k < 256 && k < cols; k++) {
      gv[k] = 64.0f;  // silu(64.0f) == 64.0f exact
      uv[k] = std::ldexp((float) (2u * k + 1u), -31) * ((k & 1u) ? -1.0f : 1.0f);  // (2k+1) * 2^-25
    }
    // Inject boundary & overflowing spikes on rows 5..11 (rows 0..4 and >=12 stay in f16 range)
    auto set_spike = [&](uint32_t t, uint32_t c, float g, float u) {
      if (t < n && c < cols) gv[(size_t) t * cols + c] = g, uv[(size_t) t * cols + c] = u;
    };
    set_spike(5, 17, 255.9f, 255.9f);     // ~65484.8 <= 65504 -> scale 1
    set_spike(6, 33, 256.0f, 256.0f);     // 65536.0 > 65504  -> scale 4
    set_spike(7, 51, 65504.5f, 1.0f);     // 65504.5 > 65504  -> scale 2 (e=142)
    set_spike(8, 123, 195.44f, 336.75f);  // 65813.23 (Pixtral L29 ch=5135) -> scale 4
    set_spike(9, 513, 952.4f, 346.4f);    // ~329911 (Pixtral theoretical max) -> scale 16
    set_spike(10, 777, 2000.0f, 1250.0f); // 2.5e6 -> scale 128
    set_spike(11, 999, 500.0f, -400.0f);  // -200000 -> scale 8

    auto w = bf16_weights(rows, xts, 0.05f);
    float *dg = dev(gv), *du = dev(uv), *db = dev(b);
    uint16_t* dw = dev(w);
    const size_t xbytes = (size_t) npad * xts * 2;
    _Float16 *xhi = (_Float16*) zeros(xbytes), *xlo = (_Float16*) zeros(xbytes);
    float* dscale = (float*) zeros((size_t) n * 4);
    int32_t* ovf = (int32_t*) zeros(4);

    // 1. Unscaled (row_scale == nullptr) MUST still refuse overflowing batch
    CHECK(vit_swiglu(dg, du, n, cols, xhi, xlo, xts, nullptr, ovf, nullptr));
    CHECK(host(ovf, 1)[0] != 0);

    // 2. Unscaled on pure in-range prefix (n=5) vs scaled (n=5) MUST be 0-ULP bit-exact
    const size_t xbytes5 = (size_t) whole(5, 16) * xts * 2;
    _Float16 *u_hi = (_Float16*) zeros(xbytes5), *u_lo = (_Float16*) zeros(xbytes5);
    _Float16 *s_hi = (_Float16*) zeros(xbytes5), *s_lo = (_Float16*) zeros(xbytes5);
    (void) hipMemset(ovf, 0, 4);
    CHECK(vit_swiglu(dg, du, 5, cols, u_hi, u_lo, xts, nullptr, ovf, nullptr));
    CHECK(host(ovf, 1)[0] == 0);
    CHECK(vit_swiglu(dg, du, 5, cols, s_hi, s_lo, xts, dscale, ovf, nullptr));
    CHECK(host(ovf, 1)[0] == 0);
    auto uh = host(u_hi, xbytes5 / 2), ul = host(u_lo, xbytes5 / 2);
    auto sh = host(s_hi, xbytes5 / 2), sl = host(s_lo, xbytes5 / 2);
    CHECK(std::memcmp(uh.data(), sh.data(), xbytes5) == 0 && std::memcmp(ul.data(), sl.data(), xbytes5) == 0);
    auto sc5 = host(dscale, 5);
    for (int t = 0; t < 5; t++) CHECK(sc5[t] == 1.0f);
    (void) hipFree(u_hi), (void) hipFree(u_lo), (void) hipFree(s_hi), (void) hipFree(s_lo);

    // 3. Scaled on full overflowing batch: zero overflow, exact pad zeros, exact power-of-2 scales, 0-ULP repeat
    (void) hipMemset(ovf, 0, 4);
    (void) hipMemset(xhi, 0x7b, xbytes), (void) hipMemset(xlo, 0x7b, xbytes);
    CHECK(vit_swiglu(dg, du, n, cols, xhi, xlo, xts, dscale, ovf, nullptr));
    CHECK(host(ovf, 1)[0] == 0);
    auto h1_hi = host(xhi, (size_t) npad * xts), h1_lo = host(xlo, (size_t) npad * xts);
    auto sc = host(dscale, n);
    CHECK(sc[5] == 1.0f && sc[6] == 4.0f && sc[7] == 2.0f && sc[8] == 4.0f && sc[9] == 16.0f && sc[10] == 128.0f &&
          sc[11] == 8.0f);
    for (uint32_t t = 0; t < npad; t++)
      for (uint32_t c = (t < n ? cols : 0); c < xts; c++) {
        const uint64_t off = mm::x16_at(t, c, xts);
        CHECK(h2f(h1_hi[off]) == 0.0f && h2f(h1_lo[off]) == 0.0f);
      }

    // 4. Fused vit_down_residual vs unfused mm_tokens_x16 + vit_residual (0-ULP bit-exact) and vs double reference
    float *dh_fused = dev(h0), *dh_fused2 = dev(h0), *dh_unfused = dev(h0);
    float *dy1 = (float*) zeros((size_t) n * rows * 4), *dy2 = (float*) zeros((size_t) n * rows * 4);
    CHECK(vit_down_residual(dw, rows, xts, xhi, xlo, n, db, dscale, dh_fused, nullptr));
    CHECK(vit_down_residual(dw, rows, xts, xhi, xlo, n, db, dscale, dh_fused2, nullptr));
    CHECK(mm_tokens_x16(QTYPE_BF16, dw, rows, dy1, rows, nullptr, 0, nullptr, 0, xts, xhi, n, nullptr));
    CHECK(mm_tokens_x16(QTYPE_BF16, dw, rows, dy2, rows, nullptr, 0, nullptr, 0, xts, xlo, n, nullptr));
    CHECK(vit_residual(dh_unfused, dy1, dy2, db, dscale, n, rows, nullptr));
    auto rf1 = host(dh_fused, (size_t) n * rows), rf2 = host(dh_fused2, (size_t) n * rows),
         ru = host(dh_unfused, (size_t) n * rows);
    CHECK(std::memcmp(rf1.data(), rf2.data(), rf1.size() * 4) == 0);
    CHECK(std::memcmp(rf1.data(), ru.data(), rf1.size() * 4) == 0);

    // Double-precision oracle over BF16 weights
    double worst_rel = 0.0, worst_bwd = 0.0;
    uint32_t wt = 0, wr = 0;
    double wgot = 0.0, wref = 0.0;
    for (uint32_t t = 0; t < n; t++) {
      std::vector<double> sw(cols);
      for (uint32_t c = 0; c < cols; c++) {
        const double g = gv[(size_t) t * cols + c], u = uv[(size_t) t * cols + c];
        sw[c] = (g / (1.0 + std::exp(-g))) * u;
      }
      for (uint32_t r = 0; r < rows; r++) {
        double acc = 0.0, sum_sq = 0.0;
        for (uint32_t c = 0; c < cols; c++) {
          const uint32_t u32 = (uint32_t) w[(size_t) r * xts + c] << 16;
          float wf = 0.0f;
          std::memcpy(&wf, &u32, 4);
          const double term = (double) wf * sw[c];
          acc += term;
          sum_sq += term * term;
        }
        const double ref = (double) h0[(size_t) t * rows + r] + acc + (double) b[r];
        const double got = (double) rf1[(size_t) t * rows + r];
        const double err = std::fabs(got - ref);
        const double rel = err / (1.0 + std::fabs(ref));
        const double bwd = err / (1.0 + std::fabs(ref) + std::sqrt(sum_sq));
        if (rel > worst_rel) worst_rel = rel, wt = t, wr = r, wgot = got, wref = ref;
        worst_bwd = std::fmax(worst_bwd, bwd);
      }
    }
    if (!(worst_rel < 1e-4 && worst_bwd < 1e-5)) {
      std::fprintf(stderr, "cols=%u xts=%u worst_rel=%.3e worst_bwd=%.3e at t=%u (sc=%.1f) r=%u got=%.9g ref=%.9g\n",
                   cols, xts, worst_rel, worst_bwd, wt, sc[wt], wr, wgot, wref);
    }
    CHECK(worst_rel < 1e-4 && worst_bwd < 1e-5);

    // 5. Adversarial non-finite values MUST STILL set *overflow with row_scale != nullptr
    const float bad_pairs[4][2] = {{NAN, 1.0f}, {INFINITY, 1.0f}, {-INFINITY, 1.0f}, {1e20f, 1e20f}};
    for (int bi = 0; bi < 4; bi++) {
      std::vector<float> bg = gv, bu = uv;
      bg[cols + 3] = bad_pairs[bi][0], bu[cols + 3] = bad_pairs[bi][1];
      float *dbg = dev(bg), *dbu = dev(bu);
      (void) hipMemset(ovf, 0, 4);
      CHECK(vit_swiglu(dbg, dbu, n, cols, xhi, xlo, xts, dscale, ovf, nullptr));
      CHECK(host(ovf, 1)[0] != 0);
      (void) hipFree(dbg), (void) hipFree(dbu);
    }
    (void) hipFree(dg), (void) hipFree(du), (void) hipFree(db), (void) hipFree(dw), (void) hipFree(xhi),
        (void) hipFree(xlo), (void) hipFree(dscale), (void) hipFree(ovf), (void) hipFree(dh_fused),
        (void) hipFree(dh_fused2), (void) hipFree(dh_unfused), (void) hipFree(dy1), (void) hipFree(dy2);
  }
  std::printf("  swiglu scaled (2000->2176, 6144, 8192): 0-ULP in-range & fused==unfused, <1e-5 bwd to 2.5e6, NaN/Inf refused\n");
}

static void norm_nonfinite() {
  // 1e20f^2 overflows F32 to +inf -> rsqrt(+inf) = 0 must set *overflow (never silently zero), for both rmsnorm & layernorm
  const uint32_t n = 4, dim = 64;
  std::vector<float> x(n * dim, 1.0f), w(dim, 1.0f), b(dim, 0.0f);
  float *dw = dev(w), *db = dev(b), *dy = (float*) zeros(n * dim * 4);
  _Float16* x16 = (_Float16*) zeros((size_t) whole(n, 16) * dim * 2);
  int32_t* ovf = (int32_t*) zeros(4);
  for (float badv : {1e20f, (float) NAN}) {
    std::vector<float> bx = x;
    bx[dim + 5] = badv;
    float* dx = dev(bx);
    (void) hipMemset(ovf, 0, 4);
    CHECK(vit_rmsnorm(dx, n, dim, dw, 1e-5f, dy, nullptr, 1, ovf, nullptr));
    CHECK(host(ovf, 1)[0] != 0);
    (void) hipMemset(ovf, 0, 4);
    CHECK(vit_rmsnorm(dx, n, dim, dw, 1e-5f, nullptr, x16, 1, ovf, nullptr));
    CHECK(host(ovf, 1)[0] != 0);
    (void) hipMemset(ovf, 0, 4);
    CHECK(vit_layernorm(dx, n, dim, dw, db, 1e-5f, dy, nullptr, 1, ovf, nullptr));
    CHECK(host(ovf, 1)[0] != 0);
    (void) hipMemset(ovf, 0, 4);
    CHECK(vit_layernorm(dx, n, dim, dw, db, 1e-5f, nullptr, x16, 1, ovf, nullptr));
    CHECK(host(ovf, 1)[0] != 0);
    (void) hipFree(dx);
  }
  (void) hipFree(dw), (void) hipFree(db), (void) hipFree(dy), (void) hipFree(x16), (void) hipFree(ovf);
  std::printf("  norm non-finite (rmsnorm, layernorm): 1e20^2 overflow and NaN refused\n");
}

// the rotary and the tiles, then the attention on them, against double over the same f16 operands
static void attention(uint32_t n, uint32_t heads, uint32_t hd, uint32_t gw) {
  const uint32_t dim = heads * hd, n_pad = whole(n, VIT_QUERIES), hdp = whole(hd, 16), quarter = hd / 4;
  const uint32_t gh = n / gw;
  CHECK(gh * gw == n);
  std::vector<float> qkv(n * 3 * dim), b(3 * dim), ct(64 * quarter), st(64 * quarter);
  for (auto& v : qkv) v = noise(2.0f);
  for (auto& v : b) v = noise(0.5f);
  for (uint32_t p = 0; p < 64; p++)
    for (uint32_t j = 0; j < quarter; j++) {
      const double a = p * std::pow(10000.0, -2.0 * j / (hd / 2));
      ct[p * quarter + j] = (float) std::cos(a), st[p * quarter + j] = (float) std::sin(a);
    }
  float *dq = dev(qkv), *db = dev(b), *dc = dev(ct), *ds = dev(st);
  const size_t hb = (size_t) n_pad * heads * hdp * 2;
  _Float16 *q16 = (_Float16*) zeros(2 * hb), *k16 = (_Float16*) zeros(2 * hb), *v16 = (_Float16*) zeros(hb);
  int32_t* ovf0 = (int32_t*) zeros(4);
  CHECK(vit_qkv_rope(dq, db, n, n_pad, heads, hd, gw, 2, dc, ds, q16, k16, v16, ovf0, nullptr));
  CHECK(host(ovf0, 1)[0] == 0);
  (void) hipFree(ovf0);
  auto qh = host(q16, hb), kh = host(k16, hb), vh = host(v16, hb / 2);
  auto both = [&](const std::vector<_Float16>& x, uint64_t i) { return (double) h2f(x[i]) + h2f(x[hb / 2 + i]); };
  const uint32_t RT = n_pad / 16, DT = hdp / 16;
  auto at = [&](uint32_t h, uint32_t t, uint32_t d) {
    return (((uint64_t) h * RT + t / 16) * DT + d / 16) * 256 + (t % 16) * 16 + d % 16;
  };
  auto at_v = [&](uint32_t h, uint32_t t, uint32_t d) {
    return (((uint64_t) h * RT + t / 16) * DT + d / 16) * 256 + (d % 16) * 16 + t % 16;
  };
  for (uint32_t h = 0; h < heads; h++)  // the rotary: each pair turned by its row's or column's angle
    for (uint32_t t = 0; t < n_pad; t++)
      for (uint32_t d = 0; d < hdp; d++) {
        float q = 0, k = 0, v = 0;
        if (t < n && d < hd) {
          const uint32_t blk = t / 4, in = t % 4, row = blk / (gw / 2) * 2 + in / 2, col = blk % (gw / 2) * 2 + in % 2;
          const uint32_t half = hd / 2, j = d % half, p = j < quarter ? row : col, jj = j < quarter ? j : j - quarter;
          const uint32_t a = h * hd + d, pa = h * hd + (d < half ? d + half : d - half);
          const double c = ct[p * quarter + jj], s = st[p * quarter + jj];
          const double q0 = (double) qkv[t * 3 * dim + a] + b[a], qp = (double) qkv[t * 3 * dim + pa] + b[pa];
          const double k0 = (double) qkv[t * 3 * dim + dim + a] + b[dim + a];
          const double kp = (double) qkv[t * 3 * dim + dim + pa] + b[dim + pa];
          q = (float) (d < half ? q0 * c - qp * s : q0 * c + qp * s);
          k = (float) (d < half ? k0 * c - kp * s : k0 * c + kp * s);
          v = qkv[t * 3 * dim + 2 * dim + a] + b[2 * dim + a];
        }
        CHECK(std::fabs(both(qh, at(h, t, d)) - q) <= 1e-5 * (1 + std::fabs(q)));  // the two parts: F32's value
        CHECK(std::fabs(both(kh, at(h, t, d)) - k) <= 1e-5 * (1 + std::fabs(k)));
        CHECK(std::fabs(h2f(vh[at_v(h, t, d)]) - v) <= 2e-3f * (1 + std::fabs(v)));
      }
  const uint32_t rows = whole(n, 16);
  _Float16* x16 = (_Float16*) zeros((size_t) rows * dim * 2);
  int32_t* ovf = (int32_t*) zeros(4);
  const float scale = 1.0f / std::sqrt((float) hd);
  (void) hipMemset(x16, 0x7b, (size_t) rows * dim * 2);
  CHECK(vit_attn(q16, k16, v16, n, n_pad, heads, hd, scale, x16, ovf, nullptr));
  auto o1 = host(x16, (size_t) rows * dim);
  CHECK(vit_attn(q16, k16, v16, n, n_pad, heads, hd, scale, x16, ovf, nullptr));
  auto o2 = host(x16, (size_t) rows * dim);
  CHECK(std::memcmp(o1.data(), o2.data(), o1.size() * 2) == 0 && host(ovf, 1)[0] == 0);
  double err2 = 0, ref2 = 0, worst = 0;
  std::vector<double> sc(n);
  for (uint32_t h = 0; h < heads; h++)
    for (uint32_t t = 0; t < rows; t++) {
      if (t >= n) {
        for (uint32_t d = 0; d < hd; d++) CHECK(h2f(o1[mm::x16_at(t, h * hd + d, dim)]) == 0.0f);
        continue;
      }
      double mx = -1e300, sum = 0;
      for (uint32_t s = 0; s < n; s++) {
        double dot = 0;
        for (uint32_t d = 0; d < hd; d++) dot += both(qh, at(h, t, d)) * both(kh, at(h, s, d));
        sc[s] = dot * scale, mx = std::fmax(mx, sc[s]);
      }
      for (uint32_t s = 0; s < n; s++) sc[s] = std::exp(sc[s] - mx), sum += sc[s];
      for (uint32_t d = 0; d < hd; d++) {
        double r = 0;
        for (uint32_t s = 0; s < n; s++) r += sc[s] / sum * h2f(vh[at_v(h, s, d)]);
        const double g = h2f(o1[mm::x16_at(t, h * hd + d, dim)]);
        err2 += (g - r) * (g - r), ref2 += r * r, worst = std::fmax(worst, std::fabs(g - r));
      }
    }
  const double rel = std::sqrt(err2 / ref2);
  CHECK(rel < 2e-3 && worst < 1e-2);
  std::printf("  attention n %u (pad %u), %u heads of %u: rms %.1e relative, worst %.1e; twice the same bits\n", n,
              n_pad, heads, hd, rel, worst);
  (void) hipFree(dq), (void) hipFree(db), (void) hipFree(dc), (void) hipFree(ds), (void) hipFree(q16), (void) hipFree(k16), (void) hipFree(v16), (void) hipFree(x16),
      (void) hipFree(ovf);
}

static void empty_window_and_guards() {
  // P1.8: empty window row (win_lo[r] >= win_hi[r]) must output 0.0f without 0/0 NaN or setting *overflow
  const uint32_t n = 64, n_pad = 64, heads = 2, hd = 64, dim = heads * hd;
  const size_t hb = (size_t) n_pad * heads * hd * 2;
  std::vector<_Float16> hq(hb, (_Float16) 0.5f), hk(hb, (_Float16) 0.5f), hv(hb / 2, (_Float16) 1.0f);
  std::vector<int32_t> lo(n, 0), hi(n, (int32_t) n);
  lo[0] = 8;
  hi[0] = 8;  // empty window on row 0
  _Float16 *dq = dev(hq), *dk = dev(hk), *dv = dev(hv), *x16 = (_Float16*) zeros((size_t) n_pad * dim * 2);
  int32_t *dlo = dev(lo), *dhi = dev(hi), *ovf = (int32_t*) zeros(4);
  CHECK(vit_attn_windows(dq, dk, dv, n, n_pad, heads, hd, 1.0f / std::sqrt((float) hd), dlo, dhi, x16, ovf, nullptr));
  auto o = host(x16, (size_t) n_pad * dim);
  CHECK(host(ovf, 1)[0] == 0);
  for (uint32_t h = 0; h < heads; h++)
    for (uint32_t d = 0; d < hd; d++) CHECK(h2f(o[mm::x16_at(0, h * hd + d, dim)]) == 0.0f);

  // P1.8: negative / NaN eps refused in vit_layernorm & vit_rmsnorm
  float* fx = (float*) zeros((size_t) n * dim * 4);
  CHECK(!vit_layernorm(fx, n, dim, fx, fx, -1.0f, fx, nullptr, 1, ovf, nullptr));
  CHECK(!vit_layernorm(fx, n, dim, fx, fx, NAN, fx, nullptr, 1, ovf, nullptr));
  CHECK(!vit_rmsnorm(fx, n, dim, fx, -1.0f, fx, nullptr, 1, ovf, nullptr));
  CHECK(!vit_rmsnorm(fx, n, dim, fx, NAN, fx, nullptr, 1, ovf, nullptr));
  (void) hipFree(dq), (void) hipFree(dk), (void) hipFree(dv), (void) hipFree(x16), (void) hipFree(dlo),
      (void) hipFree(dhi), (void) hipFree(ovf), (void) hipFree(fx);
  std::printf("  empty window attention (zero output, no overflow) & norm eps guards: ok\n");
}

int main() {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  std::printf("[test_vit_ops_gpu] start\n");
  int ndev = 0;
  if (hipGetDeviceCount(&ndev) != hipSuccess || !ndev) return std::printf("[test_vit_ops_gpu] skipped: no GPU\n"), 77;
  patch_embed();
  layernorm();
  bias_act();
  residual();
  fused_bf16();
  swiglu_scaled();
  norm_nonfinite();
  empty_window_and_guards();
  attention(64, 2, 72, 8);
  attention(100, 4, 72, 10);
  attention(336, 2, 72, 24);
  attention(120, 2, 64, 12);
  CHECK(!vit_attn(nullptr, nullptr, nullptr, 1, 64, 1, 72, 1.0f, nullptr, nullptr, nullptr));
  CHECK(!vit_qkv_rope(nullptr, nullptr, 10, 60, 1, 72, 2, 2, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                      nullptr));
  CHECK(!vit_out_residual(nullptr, 64, 64, nullptr, 1, nullptr, nullptr, nullptr));
  CHECK(!vit_up_bias_act(nullptr, 64, 64, nullptr, 1, nullptr, VIT_GELU_TANH, nullptr, nullptr, 64, nullptr, nullptr));
  CHECK(!vit_down_residual(nullptr, 64, 128, nullptr, nullptr, 1, nullptr, nullptr, nullptr, nullptr));
  std::printf("[test_vit_ops_gpu] ok\n");
  return 0;
}
