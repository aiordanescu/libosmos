// GPU unit tests for on-the-fly dense weight quantizers (Q8_0, Q5_K, tiled Q5_KR) and calibration accumulators.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <hip/hip_runtime.h>
#include "x16.h"

extern "C" {
#include "osmos/gpu/mv.h"
#include "osmos/gpu/quant.h"
#include "osmos/model/dense_quant.h"
}

static uint32_t g_rng = 0x9E3779B9u;
static float rand_sym() {
  g_rng ^= g_rng << 13;
  g_rng ^= g_rng >> 17;
  g_rng ^= g_rng << 5;
  return ((float) (g_rng & 0xFFFFu) / 32768.0f) - 1.0f;
}

static uint16_t f32_to_bf16(float x) {
  uint32_t u;
  std::memcpy(&u, &x, 4);
  u += 0x7FFFu + ((u >> 16) & 1u);
  return (uint16_t) (u >> 16);
}

static float bf16_to_f32(uint16_t b) {
  const uint32_t u = (uint32_t) b << 16;
  float x;
  std::memcpy(&x, &u, 4);
  return x;
}

#define CHECK(cond, msg)                                                           \
  do {                                                                             \
    if (!(cond)) {                                                                 \
      std::fprintf(stderr, "FAIL (%s:%d): %s\n", __FILE__, __LINE__, msg);         \
      std::exit(1);                                                                \
    }                                                                              \
  } while (0)

static void test_q8_pack() {
  const uint32_t rows = 32, cols = 512;
  const size_t n = (size_t) rows * cols;
  std::vector<uint16_t> h_bf16(n);
  std::vector<float> h_f32(n);
  for (size_t i = 0; i < n; i++) {
    const float v = rand_sym() * ((i % 37 == 0) ? 2.5f : 0.2f);
    h_bf16[i] = f32_to_bf16(v);
    h_f32[i] = bf16_to_f32(h_bf16[i]);
  }
  const size_t q8_bytes = (size_t) osmos_dq_bytes(QTYPE_Q8_0, rows, cols);
  void *d_bf16 = nullptr, *d_q8 = nullptr, *d_q8_2 = nullptr;
  float* d_dec = nullptr;
  CHECK(hipMalloc(&d_bf16, n * 2) == hipSuccess, "malloc bf16");
  CHECK(hipMalloc(&d_q8, q8_bytes) == hipSuccess, "malloc q8");
  CHECK(hipMalloc(&d_q8_2, q8_bytes) == hipSuccess, "malloc q8_2");
  CHECK(hipMalloc(&d_dec, n * sizeof(float)) == hipSuccess, "malloc dec");
  CHECK(hipMemcpy(d_bf16, h_bf16.data(), n * 2, hipMemcpyHostToDevice) == hipSuccess, "h2d bf16");

  CHECK(quant_pack_q8_0(QTYPE_BF16, d_bf16, rows, cols, d_q8, nullptr), "pack_q8_0 #1");
  CHECK(quant_pack_q8_0(QTYPE_BF16, d_bf16, rows, cols, d_q8_2, nullptr), "pack_q8_0 #2");
  CHECK(quant_dequant(QTYPE_Q8_0, d_q8, n, d_dec, nullptr), "dequant q8");
  CHECK(hipDeviceSynchronize() == hipSuccess, "sync q8");

  std::vector<uint8_t> b1(q8_bytes), b2(q8_bytes);
  std::vector<float> h_dec(n);
  CHECK(hipMemcpy(b1.data(), d_q8, q8_bytes, hipMemcpyDeviceToHost) == hipSuccess, "d2h b1");
  CHECK(hipMemcpy(b2.data(), d_q8_2, q8_bytes, hipMemcpyDeviceToHost) == hipSuccess, "d2h b2");
  CHECK(hipMemcpy(h_dec.data(), d_dec, n * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess, "d2h dec");
  CHECK(std::memcmp(b1.data(), b2.data(), q8_bytes) == 0, "Q8_0 0-ULP determinism");

  double mse = 0.0, ref_e = 0.0;
  for (size_t i = 0; i < n; i++) {
    const double d = (double) h_dec[i] - (double) h_f32[i];
    mse += d * d;
    ref_e += (double) h_f32[i] * (double) h_f32[i];
  }
  const double rel_rmse = std::sqrt(mse / ref_e);
  std::printf("  Q8_0 pack rel_rmse = %.6f\n", rel_rmse);
  CHECK(rel_rmse < 0.015, "Q8_0 relative RMSE < 1.5%");

  (void) hipFree(d_bf16);
  (void) hipFree(d_q8);
  (void) hipFree(d_q8_2);
  (void) hipFree(d_dec);
}

static void test_q5k_and_imatrix() {
  const uint32_t rows = 32, cols = 512;
  const size_t n = (size_t) rows * cols;
  std::vector<float> h_w(n), h_im(cols), h_x(cols);
  // Create strong channel anisotropy: channels 0..31 carry 50x higher activation energy than 32..511
  for (uint32_t c = 0; c < cols; c++) {
    const float scale = (c < 32u) ? 10.0f : 0.2f;
    h_x[c] = rand_sym() * scale;
    h_im[c] = scale * scale;
  }
  for (size_t i = 0; i < n; i++) h_w[i] = rand_sym() * ((i % 29 == 0) ? 3.0f : 0.25f);

  const size_t q5k_bytes = (size_t) osmos_dq_bytes(QTYPE_Q5_K, rows, cols);
  const size_t q5kr_bytes = (size_t) osmos_dq_bytes(OSMOS_DQ_TYPE_Q5_KR, rows, cols);

  float *d_w = nullptr, *d_im = nullptr, *d_x = nullptr;
  float *d_dec_u = nullptr, *d_dec_c = nullptr, *d_y_k = nullptr, *d_y_kr = nullptr;
  void *d_q5k_u = nullptr, *d_q5kr_u = nullptr, *d_q5kr_ref = nullptr, *d_q5k_c = nullptr, *d_q5kr_c = nullptr;
  CHECK(hipMalloc(&d_w, n * sizeof(float)) == hipSuccess, "malloc w");
  CHECK(hipMalloc(&d_im, cols * sizeof(float)) == hipSuccess, "malloc im");
  CHECK(hipMalloc(&d_x, cols * sizeof(float)) == hipSuccess, "malloc x");
  CHECK(hipMalloc(&d_dec_u, n * sizeof(float)) == hipSuccess, "malloc dec_u");
  CHECK(hipMalloc(&d_dec_c, n * sizeof(float)) == hipSuccess, "malloc dec_c");
  CHECK(hipMalloc(&d_y_k, rows * sizeof(float)) == hipSuccess, "malloc y_k");
  CHECK(hipMalloc(&d_y_kr, rows * sizeof(float)) == hipSuccess, "malloc y_kr");
  CHECK(hipMalloc(&d_q5k_u, q5k_bytes) == hipSuccess, "malloc q5k_u");
  CHECK(hipMalloc(&d_q5kr_u, q5kr_bytes) == hipSuccess, "malloc q5kr_u");
  CHECK(hipMalloc(&d_q5kr_ref, q5kr_bytes) == hipSuccess, "malloc q5kr_ref");
  CHECK(hipMalloc(&d_q5k_c, q5k_bytes) == hipSuccess, "malloc q5k_c");
  CHECK(hipMalloc(&d_q5kr_c, q5kr_bytes) == hipSuccess, "malloc q5kr_c");

  CHECK(hipMemcpy(d_w, h_w.data(), n * sizeof(float), hipMemcpyHostToDevice) == hipSuccess, "h2d w");
  CHECK(hipMemcpy(d_im, h_im.data(), cols * sizeof(float), hipMemcpyHostToDevice) == hipSuccess, "h2d im");
  CHECK(hipMemcpy(d_x, h_x.data(), cols * sizeof(float), hipMemcpyHostToDevice) == hipSuccess, "h2d x");

  // Uncalibrated Q5_K vs direct Q5_KR vs Q5_K + quant_repack_q5k: must be bit-for-bit identical!
  CHECK(quant_pack_q5k(QTYPE_F32, d_w, rows, cols, nullptr, d_q5k_u, nullptr), "pack_q5k uncalib");
  CHECK(quant_pack_q5kr(QTYPE_F32, d_w, rows, cols, nullptr, d_q5kr_u, nullptr), "pack_q5kr uncalib");
  CHECK(quant_repack_q5k(d_q5k_u, rows, cols, d_q5kr_ref, nullptr), "repack_q5k ref");
  CHECK(quant_dequant(QTYPE_Q5_K, d_q5k_u, n, d_dec_u, nullptr), "dequant uncalib");

  // Calibrated Q5_K and Q5_KR
  CHECK(quant_pack_q5k(QTYPE_F32, d_w, rows, cols, d_im, d_q5k_c, nullptr), "pack_q5k calib");
  CHECK(quant_pack_q5kr(QTYPE_F32, d_w, rows, cols, d_im, d_q5kr_c, nullptr), "pack_q5kr calib");
  CHECK(quant_dequant(QTYPE_Q5_K, d_q5k_c, n, d_dec_c, nullptr), "dequant calib");

  // Matvec parity between Q5_K and direct Q5_KR (0-ULP bit-identical!)
  CHECK(mv_run(QTYPE_Q5_K, d_q5k_c, rows, cols, d_x, 1, d_y_k, nullptr), "mv Q5_K");
  CHECK(mv_run(QUANT_Q5_KR, d_q5kr_c, rows, cols, d_x, 1, d_y_kr, nullptr), "mv Q5_KR");
  CHECK(hipDeviceSynchronize() == hipSuccess, "sync q5k");

  std::vector<uint8_t> h_kr(q5kr_bytes), h_kr_ref(q5kr_bytes);
  CHECK(hipMemcpy(h_kr.data(), d_q5kr_u, q5kr_bytes, hipMemcpyDeviceToHost) == hipSuccess, "d2h kr");
  CHECK(hipMemcpy(h_kr_ref.data(), d_q5kr_ref, q5kr_bytes, hipMemcpyDeviceToHost) == hipSuccess, "d2h kr_ref");
  CHECK(std::memcmp(h_kr.data(), h_kr_ref.data(), q5kr_bytes) == 0, "direct Q5_KR == pack_q5k + repack_q5k");

  std::vector<float> h_yk(rows), h_ykr(rows), h_du(n), h_dc(n);
  CHECK(hipMemcpy(h_yk.data(), d_y_k, rows * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess, "d2h yk");
  CHECK(hipMemcpy(h_ykr.data(), d_y_kr, rows * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess, "d2h ykr");
  CHECK(std::memcmp(h_yk.data(), h_ykr.data(), rows * sizeof(float)) == 0, "mv(Q5_K) == mv(Q5_KR) 0-ULP");

  CHECK(hipMemcpy(h_du.data(), d_dec_u, n * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess, "d2h du");
  CHECK(hipMemcpy(h_dc.data(), d_dec_c, n * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess, "d2h dc");

  // Verify imatrix lowers activation-weighted reconstruction MSE!
  double wmse_u = 0.0, wmse_c = 0.0, ref_w = 0.0;
  for (uint32_t r = 0; r < rows; r++) {
    for (uint32_t c = 0; c < cols; c++) {
      const size_t idx = (size_t) r * cols + c;
      const double im = h_im[c];
      const double eu = (double) h_du[idx] - (double) h_w[idx];
      const double ec = (double) h_dc[idx] - (double) h_w[idx];
      wmse_u += im * eu * eu;
      wmse_c += im * ec * ec;
      ref_w += im * (double) h_w[idx] * (double) h_w[idx];
    }
  }
  std::printf("  Q5_K weighted rel_rmse: uncalib=%.6f  calib=%.6f\n", std::sqrt(wmse_u / ref_w),
              std::sqrt(wmse_c / ref_w));
  CHECK(std::sqrt(wmse_u / ref_w) < 0.06, "Q5_K uncalib weighted RMSE reasonable");
  CHECK(wmse_c < wmse_u, "imatrix-calibrated Q5_K beats uncalibrated weighted MSE");

  (void) hipFree(d_w);
  (void) hipFree(d_im);
  (void) hipFree(d_x);
  (void) hipFree(d_dec_u);
  (void) hipFree(d_dec_c);
  (void) hipFree(d_y_k);
  (void) hipFree(d_y_kr);
  (void) hipFree(d_q5k_u);
  (void) hipFree(d_q5kr_u);
  (void) hipFree(d_q5kr_ref);
  (void) hipFree(d_q5k_c);
  (void) hipFree(d_q5kr_c);
}

static void test_calib_accum() {
  const uint32_t n = 19, cols = 64, xs = 80;
  std::vector<float> h_x((size_t) n * xs, 0.0f);
  const uint32_t n_pad = ((n + mm::kTile - 1u) / mm::kTile) * mm::kTile;
  std::vector<_Float16> h_x16((size_t) n_pad * cols, (_Float16) 0.0f);
  std::vector<float> ref_f32(cols, 0.0f), ref_x16(cols, 0.0f);
  for (uint32_t t = 0; t < n; t++) {
    for (uint32_t c = 0; c < cols; c++) {
      const float v = rand_sym() * 2.0f;
      h_x[(size_t) t * xs + c] = v;
      ref_f32[c] += v * v;
      const _Float16 hv = (_Float16) v;
      h_x16[mm::x16_at(t, c, cols)] = hv;
      const float fv = (float) hv;
      ref_x16[c] += fv * fv;
    }
  }
  float *d_x = nullptr, *d_s1 = nullptr, *d_s2 = nullptr;
  void* d_x16 = nullptr;
  CHECK(hipMalloc(&d_x, h_x.size() * sizeof(float)) == hipSuccess, "malloc x");
  CHECK(hipMalloc(&d_x16, h_x16.size() * sizeof(_Float16)) == hipSuccess, "malloc x16");
  CHECK(hipMalloc(&d_s1, cols * sizeof(float)) == hipSuccess, "malloc s1");
  CHECK(hipMalloc(&d_s2, cols * sizeof(float)) == hipSuccess, "malloc s2");
  CHECK(hipMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), hipMemcpyHostToDevice) == hipSuccess, "h2d x");
  CHECK(hipMemcpy(d_x16, h_x16.data(), h_x16.size() * sizeof(_Float16), hipMemcpyHostToDevice) == hipSuccess, "h2d x16");
  CHECK(hipMemset(d_s1, 0, cols * sizeof(float)) == hipSuccess, "zero s1");
  CHECK(hipMemset(d_s2, 0, cols * sizeof(float)) == hipSuccess, "zero s2");

  CHECK(quant_calib_accum_f32(d_x, xs, n, cols, d_s1, nullptr), "accum_f32");
  CHECK(quant_calib_accum_x16(d_x16, n, cols, d_s2, nullptr), "accum_x16");
  CHECK(hipDeviceSynchronize() == hipSuccess, "sync accum");

  std::vector<float> out1(cols), out2(cols);
  CHECK(hipMemcpy(out1.data(), d_s1, cols * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess, "d2h s1");
  CHECK(hipMemcpy(out2.data(), d_s2, cols * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess, "d2h s2");
  for (uint32_t c = 0; c < cols; c++) {
    CHECK(std::fabs(out1[c] - ref_f32[c]) <= 1e-5f * ref_f32[c] + 1e-6f, "accum_f32 accuracy");
    CHECK(std::fabs(out2[c] - ref_x16[c]) <= 1e-5f * ref_x16[c] + 1e-6f, "accum_x16 accuracy");
  }
  (void) hipFree(d_x);
  (void) hipFree(d_x16);
  (void) hipFree(d_s1);
  (void) hipFree(d_s2);
}

int main() {
  int ndev = 0;
  if (hipGetDeviceCount(&ndev) != hipSuccess || ndev <= 0) return 77;
  std::printf("[test_quant_pack_gpu] start\n");
  test_q8_pack();
  test_q5k_and_imatrix();
  test_calib_accum();
  std::printf("[test_quant_pack_gpu] ok\n");
  return 0;
}
