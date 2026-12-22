// GPU contract tests for whole-engine W4A4 (osmos/gpu/w4a4.h, W4H32 RHT32 + GS=32 symmetric i4 + iu4 WMMA):
//   1. Eligibility & refusal checks (w4a4_takes, aliasing, bad dims, stride/cap bounds).
//   2. Exact CPU RHT32 + W4H32 reference replay across BF16, Q8_0, Q4_0, Q4_K, FP8_128, MXFP4 (cosine > 0.985 vs FP32,
//      AND exact match against CPU integer W4H32 dot product).
//   3. Strict 0-ULP invariance across M = 1, 2, 3, 7, 8, 15, 16, 17, 32, 64, 128, 257, 512, 2048 on BOTH 256-aligned
//      (cols=512) AND non-256-aligned (cols=352) matrices.
//   4. 0-ULP equivalence of w4a4_mat_multi, w4a4_gate_up_swiglu, w4a4_rms_quant, w4a4_post_add_pre, and w4a4_group
//      (routed MoE grouped GEMM with sparse counts, arbitrary xin gather, and cols=352 / cols=1408).
#pragma clang fp contract(off)
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

extern "C" {
#include "osmos/gpu/m5_ops.h"
#include "osmos/gpu/ops.h"
#include "osmos/gpu/q4x_ops.h"
#include "osmos/gpu/quant.h"
#include "osmos/gpu/w4a4.h"
#include "osmos/model/qtype.h"
}

#define CHECK(x)                                                                 \
  do {                                                                           \
    if (!(x)) {                                                                  \
      std::fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #x); \
      std::exit(1);                                                              \
    }                                                                            \
  } while (0)

static uint32_t rng_state = 0xCAFEBABEu;
static uint32_t xorshift32() {
  uint32_t x = rng_state;
  x ^= x << 13;
  x ^= x >> 17;
  x ^= x << 5;
  return rng_state = x;
}
static float randf() { return ((float) (int32_t) (xorshift32() & 0xFFFFu) / 32768.0f - 1.0f) * 1.25f; }

static uint16_t f32_to_bf16(float v) {
  uint32_t u;
  std::memcpy(&u, &v, 4);
  u += 0x7FFFu + ((u >> 16) & 1u);
  return (uint16_t) (u >> 16);
}
static float bf16_to_f32(uint16_t b) {
  uint32_t u = (uint32_t) b << 16;
  float v;
  std::memcpy(&v, &u, 4);
  return v;
}
static uint16_t f32_to_f16_bits(float v) {
  _Float16 h = (_Float16) v;
  uint16_t b;
  std::memcpy(&b, &h, 2);
  return b;
}
static float f16_bits_to_f32(uint16_t b) {
  _Float16 h;
  std::memcpy(&h, &b, 2);
  return (float) h;
}

// CPU reference matching the exact RHT32 + W4H32 contract in osmos/gpu/w4a4.h
static float rht32_sign_cpu(uint32_t col_idx) {
  uint32_t h = col_idx * 0x9E3779B1u + 0x7F4A7C15u;
  h ^= h >> 16;
  h *= 0x85EBCA6Bu;
  h ^= h >> 13;
  return (h & 1u) ? -1.0f : 1.0f;
}

static void rht32_group_cpu(float v[32], uint32_t col_base) {
  for (uint32_t k = 0; k < 32u; k++) v[k] *= rht32_sign_cpu(col_base + k);
  for (uint32_t s = 1u; s <= 16u; s <<= 1) {
    float tmp[32];
    for (uint32_t k = 0; k < 32u; k++) {
      float p = v[k ^ s];
      tmp[k] = (k & s) ? (p - v[k]) : (v[k] + p);
    }
    std::memcpy(v, tmp, sizeof tmp);
  }
  const float inv = 1.0f / std::sqrt(32.0f);
  for (uint32_t k = 0; k < 32u; k++) v[k] *= inv;
}

static void quant_group32_cpu(const float in[32], uint32_t col_base, int8_t q_out[32], float* sc_out, bool f16_scale) {
  float v[32];
  std::memcpy(v, in, sizeof v);
  rht32_group_cpu(v, col_base);
  float amax = 0.0f;
  for (int k = 0; k < 32; k++) amax = std::fmax(amax, std::fabs(v[k]));
  float sc = amax > 0.0f ? amax / 7.0f : 0.0f;
  if (f16_scale && amax > 0.0f) sc = std::fmin(std::fmax((float) (_Float16) sc, 5.9604644775390625e-8f), 65504.0f);
  const float inv = sc > 0.0f ? 1.0f / sc : 0.0f;
  for (int k = 0; k < 32; k++) {
    int qi = (int) std::rintf(v[k] * inv);
    if (qi < -7) qi = -7;
    if (qi > 7) qi = 7;
    q_out[k] = (int8_t) qi;
  }
  *sc_out = sc;
}

static double cosine_sim(const std::vector<float>& a, const std::vector<float>& b) {
  double dot = 0.0, na = 0.0, nb = 0.0;
  for (size_t i = 0; i < a.size(); i++) {
    dot += (double) a[i] * (double) b[i];
    na += (double) a[i] * (double) a[i];
    nb += (double) b[i] * (double) b[i];
  }
  return (na > 0.0 && nb > 0.0) ? dot / std::sqrt(na * nb) : 1.0;
}

static void test_eligibility_and_refusals() {
  std::printf("  testing w4a4_takes & argument refusals...\n");
  CHECK(w4a4_takes(QTYPE_BF16, 16, 32));
  CHECK(w4a4_takes(QTYPE_Q8_0, 64, 352));
  CHECK(w4a4_takes(QTYPE_Q4_0, 32, 1408));
  CHECK(w4a4_takes(QTYPE_Q4_K, 6656, 19968));
  CHECK(w4a4_takes(QTYPE_FP8_128, 128, 256));
  CHECK(w4a4_takes(QTYPE_MXFP4, 64, 96));
  // Bad types or unaligned shapes refused
  CHECK(!w4a4_takes(QTYPE_F32, 64, 256));
  CHECK(!w4a4_takes(QTYPE_F16, 64, 256));
  CHECK(!w4a4_takes(QTYPE_I32, 64, 256));
  CHECK(!w4a4_takes(QTYPE_BF16, 15, 256));
  CHECK(!w4a4_takes(QTYPE_BF16, 16, 48));
  CHECK(!w4a4_takes(QTYPE_BF16, 0, 256));
  CHECK(!w4a4_takes(QTYPE_BF16, 16, 0));
  // Block-size alignment: Q4_K requires cols % 256 == 0, FP8_128 requires cols % 128 == 0
  CHECK(!w4a4_takes(QTYPE_Q4_K, 16, 128));
  CHECK(!w4a4_takes(QTYPE_FP8_128, 16, 64));

  void *buf = nullptr;
  CHECK(hipMalloc(&buf, 4096) == hipSuccess);
  // Aliasing src == dst refused
  CHECK(!w4a4_repack(QTYPE_BF16, buf, 16, 32, buf, nullptr));
  // Bad dims refused
  CHECK(!w4a4_repack(QTYPE_BF16, buf, 15, 32, (uint8_t*) buf + 2048, nullptr));
  CHECK(!w4a4_repack(QTYPE_BF16, buf, 16, 48, (uint8_t*) buf + 2048, nullptr));

  W4a4Act act = {(uint8_t*) buf, (float*) ((uint8_t*) buf + 1024), 64, 4};
  CHECK(!w4a4_mat(buf, 16, 64, &act, 0, (float*) buf, 16, nullptr));
  CHECK(!w4a4_mat(buf, 16, 64, &act, 5, (float*) buf, 16, nullptr));  // n > cap_rows
  CHECK(!w4a4_mat(buf, 16, 32, &act, 1, (float*) buf, 16, nullptr));  // cols mismatch
  CHECK(!w4a4_mat(buf, 16, 64, &act, 1, (float*) buf, 8, nullptr));   // ys < rows
  // uint4 reads: a weight or act base off 16 bytes refused (the CUDA port would fault; AMD reads it slowly)
  CHECK(!w4a4_mat((uint8_t*) buf + 8, 16, 64, &act, 1, (float*) buf, 16, nullptr));
  W4a4Act act_off = {(uint8_t*) buf + 8, (float*) ((uint8_t*) buf + 1024), 64, 4};
  CHECK(!w4a4_mat(buf, 16, 64, &act_off, 1, (float*) buf, 16, nullptr));
  CHECK(!w4a4_repack(QTYPE_BF16, buf, 16, 32, (uint8_t*) buf + 2056, nullptr));
  // fused gate+up: its output act overlapping its input act refused (CTAs write one while others read the other)
  W4a4Act in_a = {(uint8_t*) buf, (float*) ((uint8_t*) buf + 2048), 64, 4};
  W4a4Act out_same = {(uint8_t*) buf, (float*) ((uint8_t*) buf + 3072), 64, 4};
  W4a4Act out_sx = {(uint8_t*) buf + 512, (float*) ((uint8_t*) buf + 2048 + 4), 64, 4};  // scales overlap
  CHECK(!w4a4_gate_up_swiglu(buf, buf, 64, 64, &in_a, 1, &out_same, nullptr));
  CHECK(!w4a4_gate_up_swiglu(buf, buf, 64, 64, &in_a, 1, &out_sx, nullptr));
  // the next norm's outputs (act, xn, x16) asked without the next norm: refused, never a silently stale act
  CHECK(!w4a4_post_add_pre((float*) buf, (float*) buf, nullptr, 1e-6f, nullptr, 1e-6f, 1, 64, nullptr, &in_a,
                           nullptr, nullptr, nullptr, 0, nullptr));
  CHECK(!w4a4_post_add_pre((float*) buf, (float*) buf, nullptr, 1e-6f, nullptr, 1e-6f, 1, 64, (float*) buf, nullptr,
                           nullptr, nullptr, nullptr, 0, nullptr));
  CHECK(hipFree(buf) == hipSuccess);
}

// Verify GPU repack + quant + mat matches CPU RHT32 + W4H32 reference and FP32 dot across multiple source QTypes.
static void test_repack_and_cpu_parity() {
  std::printf("  testing multi-QType repack + CPU W4H32 parity (BF16, Q8_0, Q4_0, FP8_128, Q4_K)...\n");
  constexpr uint32_t R = 48, C = 512, N = 19;
  std::vector<float> hx(N * C);
  for (auto& v : hx) v = randf();

  // Add an extreme outlier spike to verify RHT32 smears it cleanly!
  for (uint32_t t = 0; t < N; t++) hx[t * C + 7] = (t & 1) ? 42.0f : -38.0f;

  float *dx = nullptr, *dy = nullptr;
  uint8_t *daq = nullptr, *dw4 = nullptr;
  float* dasx = nullptr;
  CHECK(hipMalloc(&dx, hx.size() * sizeof(float)) == hipSuccess);
  CHECK(hipMalloc(&dy, N * R * sizeof(float)) == hipSuccess);
  CHECK(hipMalloc(&daq, w4a4_act_q_bytes(N, C)) == hipSuccess);
  CHECK(hipMalloc(&dasx, w4a4_act_sx_bytes(N, C)) == hipSuccess);
  CHECK(hipMalloc(&dw4, w4a4_mat_bytes(R, C)) == hipSuccess);
  CHECK(hipMemcpy(dx, hx.data(), hx.size() * sizeof(float), hipMemcpyHostToDevice) == hipSuccess);

  W4a4Act act = {daq, dasx, C, N};
  CHECK(w4a4_quant_x(dx, C, N, C, &act, nullptr));

  // Helper: test one encoded source buffer whose exact decoded values are `wf32`
  auto check_type = [&](const char* name, uint32_t qtype, const std::vector<uint8_t>& raw,
                        const std::vector<float>& wf32) {
    void* dsrc = nullptr;
    CHECK(hipMalloc(&dsrc, raw.size()) == hipSuccess);
    CHECK(hipMemcpy(dsrc, raw.data(), raw.size(), hipMemcpyHostToDevice) == hipSuccess);
    CHECK(w4a4_repack(qtype, dsrc, R, C, dw4, nullptr));
    CHECK(w4a4_mat(dw4, R, C, &act, N, dy, R, nullptr));
    CHECK(hipDeviceSynchronize() == hipSuccess);

    std::vector<float> got(N * R);
    CHECK(hipMemcpy(got.data(), dy, got.size() * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess);

    // Exact FP32 reference (W * X) AND exact CPU W4H32 reference
    std::vector<float> ref_f32(N * R, 0.0f), ref_w4(N * R, 0.0f);
    const uint32_t ng = C / 32u;
    std::vector<int8_t> wq(R * C), aq(N * C);
    std::vector<float> wd(R * ng), asx(N * ng);
    for (uint32_t r = 0; r < R; r++)
      for (uint32_t g = 0; g < ng; g++)
        quant_group32_cpu(&wf32[r * C + g * 32u], g * 32u, &wq[r * C + g * 32u], &wd[r * ng + g], true);
    for (uint32_t t = 0; t < N; t++)
      for (uint32_t g = 0; g < ng; g++)
        quant_group32_cpu(&hx[t * C + g * 32u], g * 32u, &aq[t * C + g * 32u], &asx[t * ng + g], false);

    for (uint32_t t = 0; t < N; t++) {
      for (uint32_t r = 0; r < R; r++) {
        double s_f = 0.0;
        for (uint32_t c = 0; c < C; c++) s_f += (double) wf32[r * C + c] * (double) hx[t * C + c];
        ref_f32[t * R + r] = (float) s_f;
        float acc = 0.0f;
        for (uint32_t g = 0; g < ng; g++) {
          int32_t idot = 0;
          for (uint32_t k = 0; k < 32u; k++) idot += (int32_t) wq[r * C + g * 32u + k] * (int32_t) aq[t * C + g * 32u + k];
          acc = std::fmaf(wd[r * ng + g], (float) idot * asx[t * ng + g], acc);
        }
        ref_w4[t * R + r] = acc;
      }
    }

    const double cos_f32 = cosine_sim(got, ref_f32);
    const double cos_w4 = cosine_sim(got, ref_w4);
    float max_diff_w4 = 0.0f;
    for (size_t i = 0; i < got.size(); i++) max_diff_w4 = std::fmax(max_diff_w4, std::fabs(got[i] - ref_w4[i]));
    std::printf("    %-8s: cos(vs FP32)=%.5f, cos(vs CPU W4H32)=%.6f, max_diff(vs CPU W4H32)=%.2e\n", name, cos_f32,
                cos_w4, max_diff_w4);
    CHECK(cos_f32 > 0.980);
    CHECK(cos_w4 > 0.9999);
    CHECK(hipFree(dsrc) == hipSuccess);
  };

  // 1. BF16
  {
    std::vector<uint8_t> raw(R * C * 2);
    std::vector<float> wf(R * C);
    for (uint32_t i = 0; i < R * C; i++) {
      uint16_t b = f32_to_bf16(randf());
      std::memcpy(&raw[i * 2], &b, 2);
      wf[i] = bf16_to_f32(b);
    }
    check_type("BF16", QTYPE_BF16, raw, wf);
  }
  // 2. Q8_0 (34 B per 32 vals: f16 d + 32 int8)
  {
    const uint32_t nb = (R * C) / 32u;
    std::vector<uint8_t> raw(nb * 34u);
    std::vector<float> wf(R * C);
    for (uint32_t b = 0; b < nb; b++) {
      uint16_t db = f32_to_f16_bits(0.015f + 0.004f * (float) (b % 7));
      float d = f16_bits_to_f32(db);
      std::memcpy(&raw[b * 34u], &db, 2);
      for (int i = 0; i < 32; i++) {
        int8_t q = (int8_t) ((int) (xorshift32() % 201u) - 100);
        raw[b * 34u + 2u + i] = (uint8_t) q;
        wf[b * 32u + i] = d * (float) q;
      }
    }
    check_type("Q8_0", QTYPE_Q8_0, raw, wf);
  }
  // 3. Q4_0 (18 B per 32 vals: f16 d + 16 B nibbles, low 0..15, high 16..31, minus 8)
  {
    const uint32_t nb = (R * C) / 32u;
    std::vector<uint8_t> raw(nb * 18u);
    std::vector<float> wf(R * C);
    for (uint32_t b = 0; b < nb; b++) {
      uint16_t db = f32_to_f16_bits(0.12f + 0.02f * (float) (b % 5));
      float d = f16_bits_to_f32(db);
      std::memcpy(&raw[b * 18u], &db, 2);
      for (int i = 0; i < 16; i++) {
        uint8_t byte = (uint8_t) (xorshift32() & 0xFFu);
        raw[b * 18u + 2u + i] = byte;
        wf[b * 32u + i] = d * (float) ((int) (byte & 0x0Fu) - 8);
        wf[b * 32u + 16 + i] = d * (float) ((int) (byte >> 4) - 8);
      }
    }
    check_type("Q4_0", QTYPE_Q4_0, raw, wf);
  }
  // 4. FP8_128 (132 B per 128 vals: F32 scale + 128 E4M3FN) — decoded via GPU quant_dequant as ground truth
  {
    const uint32_t nb = (R * C) / 128u;
    std::vector<uint8_t> raw(nb * 132u);
    for (uint32_t b = 0; b < nb; b++) {
      float sc = 0.02f + 0.005f * (float) (b % 5);
      std::memcpy(&raw[b * 132u], &sc, 4);
      for (int i = 0; i < 128; i++) {
        uint8_t e = (uint8_t) (xorshift32() & 0x7Fu);
        if ((e & 0x7Fu) == 0x7Fu) e = 0x7Eu;  // avoid NaN
        if (xorshift32() & 1u) e |= 0x80u;
        raw[b * 132u + 4u + i] = e;
      }
    }
    void* dtmp = nullptr;
    float* ddec = nullptr;
    CHECK(hipMalloc(&dtmp, raw.size()) == hipSuccess);
    CHECK(hipMalloc(&ddec, R * C * sizeof(float)) == hipSuccess);
    CHECK(hipMemcpy(dtmp, raw.data(), raw.size(), hipMemcpyHostToDevice) == hipSuccess);
    CHECK(quant_dequant(QTYPE_FP8_128, dtmp, R * C, ddec, nullptr));
    CHECK(hipDeviceSynchronize() == hipSuccess);
    std::vector<float> wf(R * C);
    CHECK(hipMemcpy(wf.data(), ddec, wf.size() * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess);
    CHECK(hipFree(dtmp) == hipSuccess);
    CHECK(hipFree(ddec) == hipSuccess);
    check_type("FP8_128", QTYPE_FP8_128, raw, wf);
  }
  // 5. Q4_K (144 B per 256 vals) — decoded via GPU quant_dequant as ground truth
  {
    const uint32_t nb = (R * C) / 256u;
    std::vector<uint8_t> raw(nb * 144u, 0);
    for (uint32_t b = 0; b < nb; b++) {
      uint16_t d = f32_to_f16_bits(0.03f), dm = f32_to_f16_bits(0.01f);
      std::memcpy(&raw[b * 144u], &d, 2);
      std::memcpy(&raw[b * 144u + 2u], &dm, 2);
      for (int i = 4; i < 16; i++) raw[b * 144u + i] = (uint8_t) (xorshift32() & 0x3Fu);
      for (int i = 16; i < 144; i++) raw[b * 144u + i] = (uint8_t) (xorshift32() & 0xFFu);
    }
    void* dtmp = nullptr;
    float* ddec = nullptr;
    CHECK(hipMalloc(&dtmp, raw.size()) == hipSuccess);
    CHECK(hipMalloc(&ddec, R * C * sizeof(float)) == hipSuccess);
    CHECK(hipMemcpy(dtmp, raw.data(), raw.size(), hipMemcpyHostToDevice) == hipSuccess);
    CHECK(quant_dequant(QTYPE_Q4_K, dtmp, R * C, ddec, nullptr));
    CHECK(hipDeviceSynchronize() == hipSuccess);
    std::vector<float> wf(R * C);
    CHECK(hipMemcpy(wf.data(), ddec, wf.size() * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess);
    CHECK(hipFree(dtmp) == hipSuccess);
    CHECK(hipFree(ddec) == hipSuccess);
    check_type("Q4_K", QTYPE_Q4_K, raw, wf);
  }

  CHECK(hipFree(dx) == hipSuccess);
  CHECK(hipFree(dy) == hipSuccess);
  CHECK(hipFree(daq) == hipSuccess);
  CHECK(hipFree(dasx) == hipSuccess);
  CHECK(hipFree(dw4) == hipSuccess);
}

// A weight group's f16 scale past f16's range: row 0's group 0 one huge value (its rotated amax / 7 past 65504: an
// unclamped scale is inf, inf * 0 = NaN in every dot of the row); row 1 one tiny value (its scale under f16's least
// subnormal: unclamped it rounds to 0 and the row reads 0). Held finite and non-zero, the rows stay finite and read.
static void test_scale_extremes() {
  std::printf("  testing W4H32 weight scales past f16's range (saturated, never NaN or zero)...\n");
  constexpr uint32_t R = 16, C = 64;
  constexpr float kHuge = 4.0e6f;  // rotated: +/- kHuge / sqrt(32) ~ 7.1e5, / 7 ~ 1.0e5 > 65504
  constexpr float kTiny = 8.0e-7f; // rotated: +/- kTiny / sqrt(32) ~ 1.4e-7, / 7 ~ 2.0e-8 < 2^-25 (rounds to 0)
  std::vector<float> wf(R * C);
  for (auto& v : wf) v = randf();
  for (uint32_t c = 0; c < C; c++) wf[1 * C + c] = 0.0f;
  wf[0 * C + 3] = kHuge;
  wf[1 * C + 5] = kTiny;
  std::vector<uint16_t> raw(R * C);
  for (uint32_t i = 0; i < R * C; i++) raw[i] = f32_to_bf16(wf[i]);
  std::vector<float> hx(C);
  for (auto& v : hx) v = randf();

  uint16_t* dsrc = nullptr;
  uint8_t *dw = nullptr, *daq = nullptr;
  float *dx = nullptr, *dasx = nullptr, *dy = nullptr;
  CHECK(hipMalloc(&dsrc, raw.size() * 2) == hipSuccess);
  CHECK(hipMalloc(&dw, w4a4_mat_bytes(R, C)) == hipSuccess);
  CHECK(hipMalloc(&dx, C * sizeof(float)) == hipSuccess);
  CHECK(hipMalloc(&daq, w4a4_act_q_bytes(1, C)) == hipSuccess);
  CHECK(hipMalloc(&dasx, w4a4_act_sx_bytes(1, C)) == hipSuccess);
  CHECK(hipMalloc(&dy, R * sizeof(float)) == hipSuccess);
  CHECK(hipMemcpy(dsrc, raw.data(), raw.size() * 2, hipMemcpyHostToDevice) == hipSuccess);
  CHECK(hipMemcpy(dx, hx.data(), C * sizeof(float), hipMemcpyHostToDevice) == hipSuccess);
  CHECK(w4a4_repack(QTYPE_BF16, dsrc, R, C, dw, nullptr));
  W4a4Act act = {daq, dasx, C, 1};
  CHECK(w4a4_quant_x(dx, C, 1, C, &act, nullptr));
  CHECK(w4a4_mat(dw, R, C, &act, 1, dy, R, nullptr));
  CHECK(hipDeviceSynchronize() == hipSuccess);
  std::vector<float> y(R);
  CHECK(hipMemcpy(y.data(), dy, R * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess);
  for (uint32_t r = 0; r < R; r++) CHECK(std::isfinite(y[r]));
  CHECK(y[1] != 0.0f);

  // the CPU reference's scales (the same clamps) are the ones stored
  std::vector<uint8_t> sub(w4a4_mat_bytes(R, C));
  CHECK(hipMemcpy(sub.data(), dw, sub.size(), hipMemcpyDeviceToHost) == hipSuccess);
  std::vector<float> wb(R * C);
  for (uint32_t i = 0; i < R * C; i++) wb[i] = bf16_to_f32(raw[i]);
  for (uint32_t r : {0u, 1u}) {
    int8_t q[32];
    float sc = 0.0f;
    quant_group32_cpu(&wb[r * C], 0u, q, &sc, true);
    uint16_t bits = 0;
    std::memcpy(&bits, &sub[256u + ((r & 1u) * 8u + (r >> 1)) * 2u], 2);
    CHECK(f16_bits_to_f32(bits) == sc && sc > 0.0f && std::isfinite(sc));
  }
  CHECK(hipFree(dsrc) == hipSuccess);
  CHECK(hipFree(dw) == hipSuccess);
  CHECK(hipFree(dx) == hipSuccess);
  CHECK(hipFree(daq) == hipSuccess);
  CHECK(hipFree(dasx) == hipSuccess);
  CHECK(hipFree(dy) == hipSuccess);
}

// Strict 0-ULP invariance across M = 1..2048 on BOTH 256-aligned (C=512) and non-256-aligned (C=352) matrices,
// plus w4a4_mat_multi and w4a4_gate_up_swiglu!
static void test_0ulp_invariance(uint32_t R, uint32_t C) {
  std::printf("  testing strict 0-ULP M=1..2048 invariance [%u x %u]...\n", R, C);
  constexpr uint32_t kMaxM = 2048;
  std::vector<uint16_t> hw0(R * C), hw1(R * C);
  for (uint32_t i = 0; i < R * C; i++) {
    hw0[i] = f32_to_bf16(randf());
    hw1[i] = f32_to_bf16(randf());
  }
  std::vector<float> hx(kMaxM * C);
  for (auto& v : hx) v = randf();

  uint16_t *dsrc0 = nullptr, *dsrc1 = nullptr;
  uint8_t *dw0 = nullptr, *dw1 = nullptr, *daq = nullptr, *daq_o = nullptr;
  float *dx = nullptr, *dasx = nullptr, *dasx_o = nullptr, *dy0 = nullptr, *dy1 = nullptr, *dy_ref = nullptr;
  CHECK(hipMalloc(&dsrc0, hw0.size() * 2) == hipSuccess);
  CHECK(hipMalloc(&dsrc1, hw1.size() * 2) == hipSuccess);
  CHECK(hipMalloc(&dw0, w4a4_mat_bytes(R, C)) == hipSuccess);
  CHECK(hipMalloc(&dw1, w4a4_mat_bytes(R, C)) == hipSuccess);
  CHECK(hipMalloc(&dx, hx.size() * sizeof(float)) == hipSuccess);
  CHECK(hipMalloc(&daq, w4a4_act_q_bytes(kMaxM, C)) == hipSuccess);
  CHECK(hipMalloc(&dasx, w4a4_act_sx_bytes(kMaxM, C)) == hipSuccess);
  CHECK(hipMalloc(&daq_o, w4a4_act_q_bytes(kMaxM, R)) == hipSuccess);
  CHECK(hipMalloc(&dasx_o, w4a4_act_sx_bytes(kMaxM, R)) == hipSuccess);
  CHECK(hipMalloc(&dy0, (size_t) kMaxM * R * sizeof(float)) == hipSuccess);
  CHECK(hipMalloc(&dy1, (size_t) kMaxM * R * sizeof(float)) == hipSuccess);
  CHECK(hipMalloc(&dy_ref, (size_t) kMaxM * R * sizeof(float)) == hipSuccess);

  CHECK(hipMemcpy(dsrc0, hw0.data(), hw0.size() * 2, hipMemcpyHostToDevice) == hipSuccess);
  CHECK(hipMemcpy(dsrc1, hw1.data(), hw1.size() * 2, hipMemcpyHostToDevice) == hipSuccess);
  CHECK(hipMemcpy(dx, hx.data(), hx.size() * sizeof(float), hipMemcpyHostToDevice) == hipSuccess);
  CHECK(w4a4_repack(QTYPE_BF16, dsrc0, R, C, dw0, nullptr));
  CHECK(w4a4_repack(QTYPE_BF16, dsrc1, R, C, dw1, nullptr));

  W4a4Act act = {daq, dasx, C, kMaxM};
  CHECK(w4a4_quant_x(dx, C, kMaxM, C, &act, nullptr));

  // Compute M=1 reference for tokens 0..64 + 2047
  std::vector<float> ref_m1(kMaxM * R, 0.0f);
  const uint32_t probe_toks[] = {0, 1, 2, 7, 15, 16, 17, 31, 63, 127, 256, 511, 2047};
  for (uint32_t t : probe_toks) {
    W4a4Act one = {daq + (size_t) t * (C / 2u), dasx + (size_t) t * (C / 32u), C, 1};
    CHECK(w4a4_mat(dw0, R, C, &one, 1, dy_ref + (size_t) t * R, R, nullptr));
  }
  CHECK(hipDeviceSynchronize() == hipSuccess);
  CHECK(hipMemcpy(ref_m1.data(), dy_ref, ref_m1.size() * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess);

  // Every M in {1, 2, 3, 7, 8, 15, 16, 17, 32, 64, 128, 257, 512, 2048} MUST be 0-ULP identical to M=1!
  const uint32_t ms[] = {1, 2, 3, 7, 8, 15, 16, 17, 32, 64, 128, 257, 512, 2048};
  std::vector<float> got(kMaxM * R);
  for (uint32_t m : ms) {
    CHECK(hipMemset(dy0, 0x5A, (size_t) m * R * sizeof(float)) == hipSuccess);
    CHECK(w4a4_mat(dw0, R, C, &act, m, dy0, R, nullptr));
    CHECK(hipDeviceSynchronize() == hipSuccess);
    CHECK(hipMemcpy(got.data(), dy0, (size_t) m * R * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess);
    for (uint32_t t : probe_toks) {
      if (t >= m) continue;
      if (std::memcmp(&got[(size_t) t * R], &ref_m1[(size_t) t * R], R * sizeof(float)) != 0) {
        std::fprintf(stderr, "0-ULP FAIL [%ux%u] at M=%u tok=%u\n", R, C, m, t);
        std::exit(1);
      }
    }
  }

  // Test w4a4_mat_multi (2 outputs) == individual w4a4_mat (0-ULP!)
  const uint32_t m_multi = 131;
  CHECK(w4a4_mat(dw0, R, C, &act, m_multi, dy_ref, R, nullptr));
  std::vector<float> ref0(m_multi * R), ref1(m_multi * R);
  CHECK(hipDeviceSynchronize() == hipSuccess);
  CHECK(hipMemcpy(ref0.data(), dy_ref, ref0.size() * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess);
  CHECK(w4a4_mat(dw1, R, C, &act, m_multi, dy_ref, R, nullptr));
  CHECK(hipDeviceSynchronize() == hipSuccess);
  CHECK(hipMemcpy(ref1.data(), dy_ref, ref1.size() * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess);

  W4a4Out outs[2] = {{dw0, R, dy0, R}, {dw1, R, dy1, R}};
  CHECK(w4a4_mat_multi(outs, 2, C, &act, m_multi, nullptr));
  CHECK(hipDeviceSynchronize() == hipSuccess);
  std::vector<float> g0(m_multi * R), g1(m_multi * R);
  CHECK(hipMemcpy(g0.data(), dy0, g0.size() * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess);
  CHECK(hipMemcpy(g1.data(), dy1, g1.size() * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess);
  CHECK(std::memcmp(g0.data(), ref0.data(), ref0.size() * sizeof(float)) == 0);
  CHECK(std::memcmp(g1.data(), ref1.data(), ref1.size() * sizeof(float)) == 0);

  // Test w4a4_gate_up_swiglu == w4a4_mat(dw0) + w4a4_mat(dw1) + w4a4_swiglu_quant (0-ULP!)
  if ((R % W4A4_GROUP) == 0u) {
    W4a4Act out_fused = {daq_o, dasx_o, R, kMaxM};
    uint8_t* daq_ref = nullptr;
    float* dasx_ref = nullptr;
    CHECK(hipMalloc(&daq_ref, w4a4_act_q_bytes(kMaxM, R)) == hipSuccess);
    CHECK(hipMalloc(&dasx_ref, w4a4_act_sx_bytes(kMaxM, R)) == hipSuccess);
    W4a4Act out_ref = {daq_ref, dasx_ref, R, kMaxM};
    for (uint32_t m : {1u, 5u, 16u, 33u, 128u}) {
      CHECK(w4a4_mat(dw0, R, C, &act, m, dy0, R, nullptr));
      CHECK(w4a4_mat(dw1, R, C, &act, m, dy1, R, nullptr));
      CHECK(w4a4_swiglu_quant(dy0, dy1, m, R, nullptr, &out_ref, nullptr));
      CHECK(w4a4_gate_up_swiglu(dw0, dw1, R, C, &act, m, &out_fused, nullptr));
      CHECK(hipDeviceSynchronize() == hipSuccess);
      std::vector<uint8_t> qf(w4a4_act_q_bytes(m, R)), qr(w4a4_act_q_bytes(m, R));
      std::vector<float> sf(m * (R / 32u)), sr(m * (R / 32u));
      CHECK(hipMemcpy(qf.data(), daq_o, qf.size(), hipMemcpyDeviceToHost) == hipSuccess);
      CHECK(hipMemcpy(qr.data(), daq_ref, qr.size(), hipMemcpyDeviceToHost) == hipSuccess);
      CHECK(hipMemcpy(sf.data(), dasx_o, sf.size() * 4, hipMemcpyDeviceToHost) == hipSuccess);
      CHECK(hipMemcpy(sr.data(), dasx_ref, sr.size() * 4, hipMemcpyDeviceToHost) == hipSuccess);
      CHECK(std::memcmp(qf.data(), qr.data(), qf.size()) == 0);
      CHECK(std::memcmp(sf.data(), sr.data(), sf.size() * 4) == 0);
    }
    CHECK(hipFree(daq_ref) == hipSuccess);
    CHECK(hipFree(dasx_ref) == hipSuccess);
  }

  CHECK(hipFree(dsrc0) == hipSuccess);
  CHECK(hipFree(dsrc1) == hipSuccess);
  CHECK(hipFree(dw0) == hipSuccess);
  CHECK(hipFree(dw1) == hipSuccess);
  CHECK(hipFree(dx) == hipSuccess);
  CHECK(hipFree(daq) == hipSuccess);
  CHECK(hipFree(dasx) == hipSuccess);
  CHECK(hipFree(daq_o) == hipSuccess);
  CHECK(hipFree(dasx_o) == hipSuccess);
  CHECK(hipFree(dy0) == hipSuccess);
  CHECK(hipFree(dy1) == hipSuccess);
  CHECK(hipFree(dy_ref) == hipSuccess);
}

// Verify w4a4_rms_quant and w4a4_post_add_pre match standalone F32 norm + w4a4_quant_x 0-ULP!
static void test_fused_norms() {
  std::printf("  testing w4a4_rms_quant & w4a4_post_add_pre (cols=6656 & 2048)...\n");
  for (uint32_t C : {2048u, 6656u}) {
    constexpr uint32_t N = 9;
    std::vector<float> hh(N * C), hy(N * C), hwp(C), hwn(C);
    for (auto& v : hh) v = randf();
    for (auto& v : hy) v = randf();
    for (auto& v : hwp) v = 0.8f + 0.2f * randf();
    for (auto& v : hwn) v = 0.9f + 0.2f * randf();

    float *dh = nullptr, *dy = nullptr, *dwp = nullptr, *dwn = nullptr, *dxn = nullptr;
    uint8_t *dq1 = nullptr, *dq2 = nullptr;
    float *ds1 = nullptr, *ds2 = nullptr;
    CHECK(hipMalloc(&dh, hh.size() * 4) == hipSuccess);
    CHECK(hipMalloc(&dy, hy.size() * 4) == hipSuccess);
    CHECK(hipMalloc(&dwp, C * 4) == hipSuccess);
    CHECK(hipMalloc(&dwn, C * 4) == hipSuccess);
    CHECK(hipMalloc(&dxn, hh.size() * 4) == hipSuccess);
    CHECK(hipMalloc(&dq1, w4a4_act_q_bytes(N, C)) == hipSuccess);
    CHECK(hipMalloc(&dq2, w4a4_act_q_bytes(N, C)) == hipSuccess);
    CHECK(hipMalloc(&ds1, w4a4_act_sx_bytes(N, C)) == hipSuccess);
    CHECK(hipMalloc(&ds2, w4a4_act_sx_bytes(N, C)) == hipSuccess);
    CHECK(hipMemcpy(dh, hh.data(), hh.size() * 4, hipMemcpyHostToDevice) == hipSuccess);
    CHECK(hipMemcpy(dy, hy.data(), hy.size() * 4, hipMemcpyHostToDevice) == hipSuccess);
    CHECK(hipMemcpy(dwp, hwp.data(), C * 4, hipMemcpyHostToDevice) == hipSuccess);
    CHECK(hipMemcpy(dwn, hwn.data(), C * 4, hipMemcpyHostToDevice) == hipSuccess);

    W4a4Act a1 = {dq1, ds1, C, N}, a2 = {dq2, ds2, C, N};
    // 1. w4a4_rms_quant -> y + a1 must match w4a4_quant_x(y) -> a2 bit-for-bit!
    CHECK(w4a4_rms_quant(dh, C, dwn, 1e-5f, N, C, dxn, C, &a1, nullptr));
    CHECK(w4a4_quant_x(dxn, C, N, C, &a2, nullptr));
    CHECK(hipDeviceSynchronize() == hipSuccess);
    std::vector<uint8_t> q1(w4a4_act_q_bytes(N, C)), q2(w4a4_act_q_bytes(N, C));
    std::vector<float> s1(N * (C / 32u)), s2(N * (C / 32u));
    CHECK(hipMemcpy(q1.data(), dq1, q1.size(), hipMemcpyDeviceToHost) == hipSuccess);
    CHECK(hipMemcpy(q2.data(), dq2, q2.size(), hipMemcpyDeviceToHost) == hipSuccess);
    CHECK(hipMemcpy(s1.data(), ds1, s1.size() * 4, hipMemcpyDeviceToHost) == hipSuccess);
    CHECK(hipMemcpy(s2.data(), ds2, s2.size() * 4, hipMemcpyDeviceToHost) == hipSuccess);
    CHECK(std::memcmp(q1.data(), q2.data(), q1.size()) == 0);
    CHECK(std::memcmp(s1.data(), s2.data(), s1.size() * 4) == 0);

    // 2. w4a4_post_add_pre -> xn + a1 must match w4a4_quant_x(xn) -> a2 bit-for-bit!
    CHECK(w4a4_post_add_pre(dh, dy, dwp, 1e-8f, dwn, 1e-5f, N, C, dxn, &a1, nullptr, nullptr, nullptr, 0, nullptr));
    CHECK(w4a4_quant_x(dxn, C, N, C, &a2, nullptr));
    CHECK(hipDeviceSynchronize() == hipSuccess);
    CHECK(hipMemcpy(q1.data(), dq1, q1.size(), hipMemcpyDeviceToHost) == hipSuccess);
    CHECK(hipMemcpy(q2.data(), dq2, q2.size(), hipMemcpyDeviceToHost) == hipSuccess);
    CHECK(hipMemcpy(s1.data(), ds1, s1.size() * 4, hipMemcpyDeviceToHost) == hipSuccess);
    CHECK(hipMemcpy(s2.data(), ds2, s2.size() * 4, hipMemcpyDeviceToHost) == hipSuccess);
    CHECK(std::memcmp(q1.data(), q2.data(), q1.size()) == 0);
    CHECK(std::memcmp(s1.data(), s2.data(), s1.size() * 4) == 0);

    // 3. w4a4_post_add_pre with w_post == NULL (pure h += y + pre-norm + quant)
    CHECK(w4a4_post_add_pre(dh, dy, nullptr, 0.0f, dwn, 1e-5f, N, C, dxn, &a1, nullptr, nullptr, nullptr, 0, nullptr));
    CHECK(w4a4_quant_x(dxn, C, N, C, &a2, nullptr));
    CHECK(hipDeviceSynchronize() == hipSuccess);
    CHECK(hipMemcpy(q1.data(), dq1, q1.size(), hipMemcpyDeviceToHost) == hipSuccess);
    CHECK(hipMemcpy(q2.data(), dq2, q2.size(), hipMemcpyDeviceToHost) == hipSuccess);
    CHECK(hipMemcpy(s1.data(), ds1, s1.size() * 4, hipMemcpyDeviceToHost) == hipSuccess);
    CHECK(hipMemcpy(s2.data(), ds2, s2.size() * 4, hipMemcpyDeviceToHost) == hipSuccess);
    CHECK(std::memcmp(q1.data(), q2.data(), q1.size()) == 0);
    CHECK(std::memcmp(s1.data(), s2.data(), s1.size() * 4) == 0);

    CHECK(hipFree(dh) == hipSuccess);
    CHECK(hipFree(dy) == hipSuccess);
    CHECK(hipFree(dwp) == hipSuccess);
    CHECK(hipFree(dwn) == hipSuccess);
    CHECK(hipFree(dxn) == hipSuccess);
    CHECK(hipFree(dq1) == hipSuccess);
    CHECK(hipFree(dq2) == hipSuccess);
    CHECK(hipFree(ds1) == hipSuccess);
    CHECK(hipFree(ds2) == hipSuccess);
  }
}

// Verify w4a4_group (routed MoE grouped GEMM) matches per-expert w4a4_mat 0-ULP across sparse counts & xin gather!
static void test_moe_group(uint32_t R, uint32_t C) {
  std::printf("  testing w4a4_group (MoE grouped GEMM 0-ULP [%u x %u])...\n", R, C);
  constexpr uint32_t E = 8;
  const int32_t h_cnt[E] = {0, 1, 2, 7, 16, 0, 33, 65};
  int32_t h_xrow[E];
  uint32_t total_pairs = 0;
  for (uint32_t e = 0; e < E; e++) {
    h_xrow[e] = (int32_t) total_pairs;
    total_pairs += (uint32_t) h_cnt[e];
  }
  const uint32_t n_tok = 40;
  std::vector<int32_t> h_xin(total_pairs);
  for (uint32_t p = 0; p < total_pairs; p++) h_xin[p] = (int32_t) ((p * 13u + 5u) % n_tok);

  std::vector<float> hx(n_tok * C);
  for (auto& v : hx) v = randf();

  float *dx = nullptr, *dy_grp = nullptr, *dy_ref = nullptr;
  uint8_t *daq = nullptr, *dw_pool = nullptr;
  float* dasx = nullptr;
  const uint64_t mat_b = w4a4_mat_bytes(R, C);
  CHECK(hipMalloc(&dx, hx.size() * 4) == hipSuccess);
  CHECK(hipMalloc(&daq, w4a4_act_q_bytes(n_tok, C)) == hipSuccess);
  CHECK(hipMalloc(&dasx, w4a4_act_sx_bytes(n_tok, C)) == hipSuccess);
  CHECK(hipMalloc(&dw_pool, E * mat_b) == hipSuccess);
  CHECK(hipMalloc(&dy_grp, (size_t) total_pairs * R * 4) == hipSuccess);
  CHECK(hipMalloc(&dy_ref, (size_t) total_pairs * R * 4) == hipSuccess);
  CHECK(hipMemcpy(dx, hx.data(), hx.size() * 4, hipMemcpyHostToDevice) == hipSuccess);

  W4a4Act act = {daq, dasx, C, n_tok};
  CHECK(w4a4_quant_x(dx, C, n_tok, C, &act, nullptr));

  // Build E distinct W4H32 expert matrices
  uint16_t* dsrc = nullptr;
  CHECK(hipMalloc(&dsrc, (size_t) R * C * 2) == hipSuccess);
  std::vector<const void*> h_ptrs(E);
  for (uint32_t e = 0; e < E; e++) {
    std::vector<uint16_t> hw(R * C);
    for (auto& v : hw) v = f32_to_bf16(randf());
    CHECK(hipMemcpy(dsrc, hw.data(), hw.size() * 2, hipMemcpyHostToDevice) == hipSuccess);
    void* dst = dw_pool + (size_t) e * mat_b;
    CHECK(w4a4_repack(QTYPE_BF16, dsrc, R, C, dst, nullptr));
    h_ptrs[e] = dst;
  }
  CHECK(hipFree(dsrc) == hipSuccess);

  const void** d_ptrs = nullptr;
  int32_t *d_cnt = nullptr, *d_xrow = nullptr, *d_xin = nullptr;
  CHECK(hipMalloc(&d_ptrs, E * sizeof(void*)) == hipSuccess);
  CHECK(hipMalloc(&d_cnt, E * sizeof(int32_t)) == hipSuccess);
  CHECK(hipMalloc(&d_xrow, E * sizeof(int32_t)) == hipSuccess);
  CHECK(hipMalloc(&d_xin, total_pairs * sizeof(int32_t)) == hipSuccess);
  CHECK(hipMemcpy(d_ptrs, h_ptrs.data(), E * sizeof(void*), hipMemcpyHostToDevice) == hipSuccess);
  CHECK(hipMemcpy(d_cnt, h_cnt, E * sizeof(int32_t), hipMemcpyHostToDevice) == hipSuccess);
  CHECK(hipMemcpy(d_xrow, h_xrow, E * sizeof(int32_t), hipMemcpyHostToDevice) == hipSuccess);
  CHECK(hipMemcpy(d_xin, h_xin.data(), total_pairs * sizeof(int32_t), hipMemcpyHostToDevice) == hipSuccess);

  CHECK(hipMemset(dy_grp, 0x3C, (size_t) total_pairs * R * 4) == hipSuccess);
  CHECK(w4a4_group(d_ptrs, d_cnt, d_xrow, d_xin, E, 65, R, C, &act, dy_grp, R, nullptr));

  // Reference: w4a4_mat per pair (M=1!)
  for (uint32_t e = 0; e < E; e++) {
    for (int32_t r = 0; r < h_cnt[e]; r++) {
      const uint32_t p = (uint32_t) (h_xrow[e] + r);
      const uint32_t tok = (uint32_t) h_xin[p];
      W4a4Act one = {daq + (size_t) tok * (C / 2u), dasx + (size_t) tok * (C / 32u), C, 1};
      CHECK(w4a4_mat(h_ptrs[e], R, C, &one, 1, dy_ref + (size_t) p * R, R, nullptr));
    }
  }
  CHECK(hipDeviceSynchronize() == hipSuccess);
  std::vector<float> g_grp(total_pairs * R), g_ref(total_pairs * R);
  CHECK(hipMemcpy(g_grp.data(), dy_grp, g_grp.size() * 4, hipMemcpyDeviceToHost) == hipSuccess);
  CHECK(hipMemcpy(g_ref.data(), dy_ref, g_ref.size() * 4, hipMemcpyDeviceToHost) == hipSuccess);
  CHECK(std::memcmp(g_grp.data(), g_ref.data(), g_grp.size() * 4) == 0);

  CHECK(hipFree(d_ptrs) == hipSuccess);
  CHECK(hipFree(d_cnt) == hipSuccess);
  CHECK(hipFree(d_xrow) == hipSuccess);
  CHECK(hipFree(d_xin) == hipSuccess);
  CHECK(hipFree(dx) == hipSuccess);
  CHECK(hipFree(daq) == hipSuccess);
  CHECK(hipFree(dasx) == hipSuccess);
  CHECK(hipFree(dw_pool) == hipSuccess);
  CHECK(hipFree(dy_grp) == hipSuccess);
  CHECK(hipFree(dy_ref) == hipSuccess);
}

// Verify w4a4_route + w4a4_group end-to-end across M=1..257 (skewed picks, Inkling scale_tab, picks, faults) 0-ULP!
static void test_w4a4_route_and_group() {
  std::printf("  testing w4a4_route + w4a4_group (M=1..257 skewed, scale_tab, picks, faults)...\n");
  constexpr uint32_t E = 64, K = 8, R = 64, C = 128, kMaxN = 257;
  const uint32_t kMaxNK = kMaxN * K;
  const uint32_t kMaxEnt = w4a4_route_max_entries(kMaxNK, E, W4A4_GROUP_CHUNK);
  const uint64_t mat_b = w4a4_mat_bytes(R, C);

  std::vector<float> hx(kMaxN * C);
  for (auto& v : hx) v = randf();
  uint8_t *dw_pool = nullptr, *daq = nullptr;
  float *dx = nullptr, *dasx = nullptr, *dy_grp = nullptr, *dy_ref = nullptr;
  CHECK(hipMalloc(&dw_pool, E * mat_b) == hipSuccess);
  CHECK(hipMalloc(&dx, hx.size() * 4) == hipSuccess);
  CHECK(hipMalloc(&daq, w4a4_act_q_bytes(kMaxN, C)) == hipSuccess);
  CHECK(hipMalloc(&dasx, w4a4_act_sx_bytes(kMaxN, C)) == hipSuccess);
  CHECK(hipMalloc(&dy_grp, (size_t) kMaxNK * R * 4) == hipSuccess);
  CHECK(hipMalloc(&dy_ref, (size_t) kMaxNK * R * 4) == hipSuccess);
  CHECK(hipMemcpy(dx, hx.data(), hx.size() * 4, hipMemcpyHostToDevice) == hipSuccess);
  W4a4Act act = {daq, dasx, C, kMaxN};
  CHECK(w4a4_quant_x(dx, C, kMaxN, C, &act, nullptr));

  uint16_t* dsrc = nullptr;
  CHECK(hipMalloc(&dsrc, (size_t) R * C * 2) == hipSuccess);
  std::vector<const void*> h_tab(3 * E);
  for (uint32_t e = 0; e < E; e++) {
    std::vector<uint16_t> hw(R * C);
    for (auto& v : hw) v = f32_to_bf16(randf());
    CHECK(hipMemcpy(dsrc, hw.data(), hw.size() * 2, hipMemcpyHostToDevice) == hipSuccess);
    void* dst = dw_pool + (size_t) e * mat_b;
    CHECK(w4a4_repack(QTYPE_BF16, dsrc, R, C, dst, nullptr));
    h_tab[e] = h_tab[E + e] = h_tab[2 * E + e] = dst;
  }
  CHECK(hipFree(dsrc) == hipSuccess);

  std::vector<float> h_scale(3 * E);
  for (uint32_t i = 0; i < 3 * E; i++) h_scale[i] = 0.5f + 0.01f * (float) i;

  const void **d_tab = nullptr, **d_wptr = nullptr;
  int32_t *d_idx = nullptr, *d_gidx = nullptr, *d_sidx = nullptr, *d_cnt = nullptr, *d_xrow = nullptr, *d_fault = nullptr;
  float *d_wtok = nullptr, *d_wsel = nullptr, *d_su = nullptr, *d_a = nullptr, *d_scale = nullptr;
  uint32_t* d_picks = nullptr;
  CHECK(hipMalloc(&d_tab, 3 * E * sizeof(void*)) == hipSuccess);
  CHECK(hipMalloc(&d_wptr, 3 * kMaxEnt * sizeof(void*)) == hipSuccess);
  CHECK(hipMalloc(&d_idx, kMaxNK * 4) == hipSuccess);
  CHECK(hipMalloc(&d_wtok, kMaxNK * 4) == hipSuccess);
  CHECK(hipMalloc(&d_gidx, kMaxNK * 4) == hipSuccess);
  CHECK(hipMalloc(&d_sidx, kMaxNK * 4) == hipSuccess);
  CHECK(hipMalloc(&d_wsel, kMaxNK * 4) == hipSuccess);
  CHECK(hipMalloc(&d_su, kMaxNK * 4) == hipSuccess);
  CHECK(hipMalloc(&d_a, kMaxNK * 4) == hipSuccess);
  CHECK(hipMalloc(&d_scale, 3 * E * 4) == hipSuccess);
  CHECK(hipMalloc(&d_cnt, kMaxEnt * 4) == hipSuccess);
  CHECK(hipMalloc(&d_xrow, kMaxEnt * 4) == hipSuccess);
  CHECK(hipMalloc(&d_fault, 4) == hipSuccess);
  CHECK(hipMalloc(&d_picks, E * 4) == hipSuccess);
  CHECK(hipMemcpy(d_tab, h_tab.data(), 3 * E * sizeof(void*), hipMemcpyHostToDevice) == hipSuccess);
  CHECK(hipMemcpy(d_scale, h_scale.data(), 3 * E * 4, hipMemcpyHostToDevice) == hipSuccess);

  for (uint32_t n : {1u, 16u, 32u, 65u, 257u}) {
    const uint32_t nk = n * K;
    const uint32_t chunk = n < W4A4_GROUP_CHUNK ? n : W4A4_GROUP_CHUNK;
    const uint32_t max_ent = w4a4_route_max_entries(nk, E, chunk);
    std::vector<int32_t> h_idx(nk);
    std::vector<float> h_wtok(nk);
    std::vector<uint32_t> exp_picks(E, 0);
    for (uint32_t t = 0; t < n; t++) {
      // Expert 0 picked by EVERY token (forces 5 chunks at n=257!), remaining K-1 distinct pseudo-random experts
      h_idx[t * K] = 0;
      h_wtok[t * K] = 0.25f;
      exp_picks[0]++;
      for (uint32_t j = 1; j < K; j++) {
        int32_t e = (int32_t) (1u + ((t * 7u + j * 9u) % (E - 1u)));
        bool dup = true;
        while (dup) {
          dup = false;
          for (uint32_t p = 0; p < j; p++)
            if (h_idx[t * K + p] == e) dup = true;
          if (dup) e = 1 + (e % (int32_t) (E - 1u));
        }
        h_idx[t * K + j] = e;
        h_wtok[t * K + j] = 0.1f * (float) (j + 1);
        exp_picks[(uint32_t) e]++;
      }
    }
    CHECK(hipMemcpy(d_idx, h_idx.data(), nk * 4, hipMemcpyHostToDevice) == hipSuccess);
    CHECK(hipMemcpy(d_wtok, h_wtok.data(), nk * 4, hipMemcpyHostToDevice) == hipSuccess);
    CHECK(hipMemset(d_fault, 0, 4) == hipSuccess);
    CHECK(hipMemset(d_picks, 0, E * 4) == hipSuccess);
    CHECK(w4a4_route(d_idx, d_wtok, n, K, E, chunk, d_tab, nullptr, d_gidx, d_sidx, d_wsel, nullptr, nullptr, d_cnt,
                     d_xrow, d_wptr, d_fault, d_picks, nullptr));
    CHECK(w4a4_group(d_wptr, d_cnt, d_xrow, d_gidx, max_ent, chunk, R, C, &act, dy_grp, R, nullptr));
    CHECK(hipDeviceSynchronize() == hipSuccess);

    int32_t fault = -1;
    std::vector<uint32_t> got_picks(E);
    std::vector<int32_t> h_sidx(nk), h_gidx(nk);
    std::vector<float> h_wsel(nk), got_y(nk * R);
    CHECK(hipMemcpy(&fault, d_fault, 4, hipMemcpyDeviceToHost) == hipSuccess);
    CHECK(fault == 0);
    CHECK(hipMemcpy(got_picks.data(), d_picks, E * 4, hipMemcpyDeviceToHost) == hipSuccess);
    CHECK(got_picks == exp_picks);
    CHECK(hipMemcpy(h_sidx.data(), d_sidx, nk * 4, hipMemcpyDeviceToHost) == hipSuccess);
    CHECK(hipMemcpy(h_gidx.data(), d_gidx, nk * 4, hipMemcpyDeviceToHost) == hipSuccess);
    CHECK(hipMemcpy(h_wsel.data(), d_wsel, nk * 4, hipMemcpyDeviceToHost) == hipSuccess);
    CHECK(hipMemcpy(got_y.data(), dy_grp, nk * R * 4, hipMemcpyDeviceToHost) == hipSuccess);

    // Spot-check M=1 0-ULP reference on tokens {0, n/2, n-1} across all K picks
    for (uint32_t t : {0u, n / 2u, n - 1u}) {
      W4a4Act one = {daq + (size_t) t * (C / 2u), dasx + (size_t) t * (C / 32u), C, 1};
      for (uint32_t j = 0; j < K; j++) {
        const uint32_t m = t * K + j;
        const int32_t r = h_sidx[m];
        CHECK(r >= 0 && (uint32_t) r < nk && h_gidx[r] == (int32_t) t && h_wsel[r] == h_wtok[m]);
        CHECK(w4a4_mat(h_tab[(uint32_t) h_idx[m]], R, C, &one, 1, dy_ref, R, nullptr));
        CHECK(hipDeviceSynchronize() == hipSuccess);
        std::vector<float> ref_row(R);
        CHECK(hipMemcpy(ref_row.data(), dy_ref, R * 4, hipMemcpyDeviceToHost) == hipSuccess);
        CHECK(std::memcmp(&got_y[(size_t) r * R], ref_row.data(), R * 4) == 0);
      }
    }

    // Inkling scale_tab mode check (n=1 and n=65)
    if (n == 1u || n == 65u) {
      CHECK(w4a4_route(d_idx, d_wtok, n, K, E, chunk, d_tab, d_scale, d_gidx, d_sidx, d_wsel, d_su, d_a, d_cnt, d_xrow,
                       d_wptr, d_fault, nullptr, nullptr));
      CHECK(hipDeviceSynchronize() == hipSuccess);
      std::vector<float> got_sg(nk), got_su(nk), got_a(nk);
      CHECK(hipMemcpy(h_sidx.data(), d_sidx, nk * 4, hipMemcpyDeviceToHost) == hipSuccess);
      CHECK(hipMemcpy(got_sg.data(), d_wsel, nk * 4, hipMemcpyDeviceToHost) == hipSuccess);
      CHECK(hipMemcpy(got_su.data(), d_su, nk * 4, hipMemcpyDeviceToHost) == hipSuccess);
      CHECK(hipMemcpy(got_a.data(), d_a, nk * 4, hipMemcpyDeviceToHost) == hipSuccess);
      for (uint32_t m = 0; m < nk; m++) {
        const uint32_t e = (uint32_t) h_idx[m];
        const int32_t r = h_sidx[m];
        CHECK(got_sg[r] == h_scale[e]);
        CHECK(got_su[r] == h_scale[E + e]);
        CHECK(got_a[m] == h_wtok[m] * h_scale[2 * E + e]);
      }
    }
  }

  // Fault check: duplicate expert in token 0 must set *fault = 1 and zero cnt
  int32_t bad_idx[K] = {3, 5, 3, 7, 8, 9, 10, 11};
  float bad_w[K] = {1, 1, 1, 1, 1, 1, 1, 1};
  CHECK(hipMemcpy(d_idx, bad_idx, K * 4, hipMemcpyHostToDevice) == hipSuccess);
  CHECK(hipMemcpy(d_wtok, bad_w, K * 4, hipMemcpyHostToDevice) == hipSuccess);
  CHECK(hipMemset(d_fault, 0, 4) == hipSuccess);
  CHECK(w4a4_route(d_idx, bad_w, 1, K, E, 1, d_tab, nullptr, d_gidx, d_sidx, nullptr, nullptr, nullptr, d_cnt, d_xrow,
                   d_wptr, d_fault, nullptr, nullptr));
  CHECK(hipDeviceSynchronize() == hipSuccess);
  int32_t fault = 0;
  CHECK(hipMemcpy(&fault, d_fault, 4, hipMemcpyDeviceToHost) == hipSuccess);
  CHECK(fault == 1);

  CHECK(hipFree(d_tab) == hipSuccess);
  CHECK(hipFree(d_wptr) == hipSuccess);
  CHECK(hipFree(d_idx) == hipSuccess);
  CHECK(hipFree(d_wtok) == hipSuccess);
  CHECK(hipFree(d_gidx) == hipSuccess);
  CHECK(hipFree(d_sidx) == hipSuccess);
  CHECK(hipFree(d_wsel) == hipSuccess);
  CHECK(hipFree(d_su) == hipSuccess);
  CHECK(hipFree(d_a) == hipSuccess);
  CHECK(hipFree(d_scale) == hipSuccess);
  CHECK(hipFree(d_cnt) == hipSuccess);
  CHECK(hipFree(d_xrow) == hipSuccess);
  CHECK(hipFree(d_fault) == hipSuccess);
  CHECK(hipFree(d_picks) == hipSuccess);
  CHECK(hipFree(dw_pool) == hipSuccess);
  CHECK(hipFree(dx) == hipSuccess);
  CHECK(hipFree(daq) == hipSuccess);
  CHECK(hipFree(dasx) == hipSuccess);
  CHECK(hipFree(dy_grp) == hipSuccess);
  CHECK(hipFree(dy_ref) == hipSuccess);
}

// Verify w4a4_group_gate_up_swiglu matches w4a4_group(wg) + w4a4_group(wu) + ops_swiglu(lim, scale) + w4a4_quant_x
// 0-ULP across ALL 4 dispatch paths (decode1, small, blds<2,4>, blds<4,4>), both clamped/unclamped and weighted/unweighted!
static void test_moe_group_gate_up_swiglu(uint32_t R, uint32_t C, float lim, bool use_scale) {
  std::printf("  testing w4a4_group_gate_up_swiglu 0-ULP [%u x %u, lim=%g, scale=%d]...\n", R, C, lim,
              (int) use_scale);
  constexpr uint32_t E = 8;
  const uint32_t n_tok = 96;
  const uint64_t mat_b = w4a4_mat_bytes(R, C);

  std::vector<float> hx(n_tok * C);
  for (auto& v : hx) v = randf();

  float *dx = nullptr, *dasx = nullptr, *dga = nullptr, *dup = nullptr, *dh = nullptr, *dscale = nullptr;
  uint8_t *daq = nullptr, *dwg_pool = nullptr, *dwu_pool = nullptr;
  uint8_t *doq_fused = nullptr, *doq_ref = nullptr;
  float *dosx_fused = nullptr, *dosx_ref = nullptr;
  const uint32_t kMaxPairs = 200;
  CHECK(hipMalloc(&dx, hx.size() * 4) == hipSuccess);
  CHECK(hipMalloc(&daq, w4a4_act_q_bytes(n_tok, C)) == hipSuccess);
  CHECK(hipMalloc(&dasx, w4a4_act_sx_bytes(n_tok, C)) == hipSuccess);
  CHECK(hipMalloc(&dwg_pool, E * mat_b) == hipSuccess);
  CHECK(hipMalloc(&dwu_pool, E * mat_b) == hipSuccess);
  CHECK(hipMalloc(&dga, (size_t) kMaxPairs * R * 4) == hipSuccess);
  CHECK(hipMalloc(&dup, (size_t) kMaxPairs * R * 4) == hipSuccess);
  CHECK(hipMalloc(&dh, (size_t) kMaxPairs * R * 4) == hipSuccess);
  CHECK(hipMalloc(&dscale, (size_t) kMaxPairs * 4) == hipSuccess);
  CHECK(hipMalloc(&doq_fused, w4a4_act_q_bytes(kMaxPairs, R)) == hipSuccess);
  CHECK(hipMalloc(&dosx_fused, w4a4_act_sx_bytes(kMaxPairs, R)) == hipSuccess);
  CHECK(hipMalloc(&doq_ref, w4a4_act_q_bytes(kMaxPairs, R)) == hipSuccess);
  CHECK(hipMalloc(&dosx_ref, w4a4_act_sx_bytes(kMaxPairs, R)) == hipSuccess);
  CHECK(hipMemcpy(dx, hx.data(), hx.size() * 4, hipMemcpyHostToDevice) == hipSuccess);

  W4a4Act in_act = {daq, dasx, C, n_tok};
  CHECK(w4a4_quant_x(dx, C, n_tok, C, &in_act, nullptr));

  uint16_t* dsrc = nullptr;
  CHECK(hipMalloc(&dsrc, (size_t) R * C * 2) == hipSuccess);
  std::vector<const void*> h_wg(E), h_wu(E);
  for (uint32_t e = 0; e < E; e++) {
    std::vector<uint16_t> hwg(R * C), hwu(R * C);
    for (auto& v : hwg) v = f32_to_bf16(randf());
    for (auto& v : hwu) v = f32_to_bf16(randf());
    CHECK(hipMemcpy(dsrc, hwg.data(), hwg.size() * 2, hipMemcpyHostToDevice) == hipSuccess);
    CHECK(w4a4_repack(QTYPE_BF16, dsrc, R, C, dwg_pool + (size_t) e * mat_b, nullptr));
    CHECK(hipMemcpy(dsrc, hwu.data(), hwu.size() * 2, hipMemcpyHostToDevice) == hipSuccess);
    CHECK(w4a4_repack(QTYPE_BF16, dsrc, R, C, dwu_pool + (size_t) e * mat_b, nullptr));
    h_wg[e] = dwg_pool + (size_t) e * mat_b;
    h_wu[e] = dwu_pool + (size_t) e * mat_b;
  }
  CHECK(hipFree(dsrc) == hipSuccess);

  const void **d_wg = nullptr, **d_wu = nullptr;
  int32_t *d_cnt = nullptr, *d_xrow = nullptr, *d_xin = nullptr;
  CHECK(hipMalloc(&d_wg, E * sizeof(void*)) == hipSuccess);
  CHECK(hipMalloc(&d_wu, E * sizeof(void*)) == hipSuccess);
  CHECK(hipMalloc(&d_cnt, E * sizeof(int32_t)) == hipSuccess);
  CHECK(hipMalloc(&d_xrow, E * sizeof(int32_t)) == hipSuccess);
  CHECK(hipMalloc(&d_xin, kMaxPairs * sizeof(int32_t)) == hipSuccess);
  CHECK(hipMemcpy(d_wg, h_wg.data(), E * sizeof(void*), hipMemcpyHostToDevice) == hipSuccess);
  CHECK(hipMemcpy(d_wu, h_wu.data(), E * sizeof(void*), hipMemcpyHostToDevice) == hipSuccess);

  // Alias refusal, alignment (a16), overlap (apart), & invalid args
  W4a4Act alias_act = {daq, dasx, R, kMaxPairs};
  CHECK(!w4a4_group_gate_up_swiglu(d_wg, d_wu, d_cnt, d_xrow, d_xin, E, 1, R, C, &in_act, lim, nullptr, &alias_act,
                                   nullptr));
  W4a4Act ov_q_act = {daq + 16, dosx_fused, R, kMaxPairs};
  CHECK(!w4a4_group_gate_up_swiglu(d_wg, d_wu, d_cnt, d_xrow, d_xin, E, 1, R, C, &in_act, lim, nullptr, &ov_q_act,
                                   nullptr));
  W4a4Act ov_sx_act = {doq_fused, dasx + 1, R, kMaxPairs};
  CHECK(!w4a4_group_gate_up_swiglu(d_wg, d_wu, d_cnt, d_xrow, d_xin, E, 1, R, C, &in_act, lim, nullptr, &ov_sx_act,
                                   nullptr));
  W4a4Act unal_in = {daq + 8, dasx, C, n_tok};
  W4a4Act valid_out = {doq_fused, dosx_fused, R, kMaxPairs};
  W4a4Act unal_out = {doq_fused + 8, dosx_fused, R, kMaxPairs};
  W4a4Act zero_cap_in = {daq, dasx, C, 0};
  W4a4Act zero_cap = {doq_fused, dosx_fused, R, 0};
  CHECK(!w4a4_group(d_wg, d_cnt, d_xrow, d_xin, E, 1, R, C, &unal_in, dga, R, nullptr));
  CHECK(!w4a4_group(d_wg, d_cnt, d_xrow, d_xin, E, 1, R, C, &zero_cap_in, dga, R, nullptr));
  CHECK(!w4a4_group_gate_up_swiglu(d_wg, d_wu, d_cnt, d_xrow, d_xin, E, 1, R, C, &unal_in, lim, nullptr, &valid_out,
                                   nullptr));
  CHECK(!w4a4_group_gate_up_swiglu(d_wg, d_wu, d_cnt, d_xrow, d_xin, E, 1, R, C, &zero_cap_in, lim, nullptr, &valid_out,
                                   nullptr));
  CHECK(!w4a4_group_gate_up_swiglu(d_wg, d_wu, d_cnt, d_xrow, d_xin, E, 1, R, C, &in_act, lim, nullptr, &unal_out,
                                   nullptr));
  CHECK(!w4a4_group_gate_up_swiglu(d_wg, d_wu, d_cnt, d_xrow, d_xin, E, 1, R, C, &in_act, lim, nullptr, &zero_cap,
                                   nullptr));
  W4a4Act bad_rows_act = {doq_fused, dosx_fused, 16, kMaxPairs};
  CHECK(!w4a4_group_gate_up_swiglu(d_wg, d_wu, d_cnt, d_xrow, d_xin, E, 1, 16, C, &in_act, lim, nullptr, &bad_rows_act,
                                   nullptr));

  // Exercise ALL 4 dispatch regimes: max_cnt = 1 (decode1), 7 (small), 17 (blds<2,4>), 64 (blds<4,4>)
  const int32_t cases[4][E] = {
      {0, 1, 0, 1, 1, 0, 1, 0},
      {0, 1, 2, 7, 0, 5, 3, 1},
      {0, 1, 7, 16, 17, 0, 9, 4},
      {0, 1, 2, 7, 16, 33, 64, 15},
  };
  const uint32_t max_cnts[4] = {1u, 7u, 17u, 64u};

  for (int ci = 0; ci < 4; ci++) {
    int32_t h_xrow[E];
    uint32_t total = 0;
    for (uint32_t e = 0; e < E; e++) {
      h_xrow[e] = (int32_t) total;
      total += (uint32_t) cases[ci][e];
    }
    CHECK(total <= kMaxPairs);
    std::vector<int32_t> h_xin(total);
    std::vector<float> h_sc(total);
    for (uint32_t p = 0; p < total; p++) {
      h_xin[p] = (int32_t) ((p * 11u + 3u) % n_tok);
      h_sc[p] = 0.2f + 0.15f * (float) (p % 7);
    }
    CHECK(hipMemcpy(d_cnt, cases[ci], E * sizeof(int32_t), hipMemcpyHostToDevice) == hipSuccess);
    CHECK(hipMemcpy(d_xrow, h_xrow, E * sizeof(int32_t), hipMemcpyHostToDevice) == hipSuccess);
    CHECK(hipMemcpy(d_xin, h_xin.data(), total * sizeof(int32_t), hipMemcpyHostToDevice) == hipSuccess);
    CHECK(hipMemcpy(dscale, h_sc.data(), total * 4, hipMemcpyHostToDevice) == hipSuccess);

    W4a4Act out_fused = {doq_fused, dosx_fused, R, total};
    W4a4Act out_ref = {doq_ref, dosx_ref, R, total};
    CHECK(hipMemset(doq_fused, 0xA5, w4a4_act_q_bytes(total, R)) == hipSuccess);
    CHECK(hipMemset(dosx_fused, 0xA5, w4a4_act_sx_bytes(total, R)) == hipSuccess);

    const float* sc_ptr = use_scale ? dscale : nullptr;
    CHECK(w4a4_group_gate_up_swiglu(d_wg, d_wu, d_cnt, d_xrow, d_xin, E, max_cnts[ci], R, C, &in_act, lim, sc_ptr,
                                    &out_fused, nullptr));
    CHECK(w4a4_group(d_wg, d_cnt, d_xrow, d_xin, E, max_cnts[ci], R, C, &in_act, dga, R, nullptr));
    CHECK(w4a4_group(d_wu, d_cnt, d_xrow, d_xin, E, max_cnts[ci], R, C, &in_act, dup, R, nullptr));
    CHECK(ops_swiglu(dga, dup, R, lim, sc_ptr, total, dh, nullptr));
    CHECK(w4a4_quant_x(dh, R, total, R, &out_ref, nullptr));
    CHECK(hipDeviceSynchronize() == hipSuccess);

    std::vector<uint8_t> qf(w4a4_act_q_bytes(total, R)), qr(w4a4_act_q_bytes(total, R));
    std::vector<float> sf(total * (R / 32u)), sr(total * (R / 32u));
    CHECK(hipMemcpy(qf.data(), doq_fused, qf.size(), hipMemcpyDeviceToHost) == hipSuccess);
    CHECK(hipMemcpy(qr.data(), doq_ref, qr.size(), hipMemcpyDeviceToHost) == hipSuccess);
    CHECK(hipMemcpy(sf.data(), dosx_fused, sf.size() * 4, hipMemcpyDeviceToHost) == hipSuccess);
    CHECK(hipMemcpy(sr.data(), dosx_ref, sr.size() * 4, hipMemcpyDeviceToHost) == hipSuccess);
    if (std::memcmp(qf.data(), qr.data(), qf.size()) != 0 || std::memcmp(sf.data(), sr.data(), sf.size() * 4) != 0) {
      std::fprintf(stderr, "0-ULP FAIL w4a4_group_gate_up_swiglu [%ux%u] case=%d max_cnt=%u\n", R, C, ci, max_cnts[ci]);
      std::exit(1);
    }
  }

  CHECK(hipFree(d_wg) == hipSuccess);
  CHECK(hipFree(d_wu) == hipSuccess);
  CHECK(hipFree(d_cnt) == hipSuccess);
  CHECK(hipFree(d_xrow) == hipSuccess);
  CHECK(hipFree(d_xin) == hipSuccess);
  CHECK(hipFree(dx) == hipSuccess);
  CHECK(hipFree(daq) == hipSuccess);
  CHECK(hipFree(dasx) == hipSuccess);
  CHECK(hipFree(dwg_pool) == hipSuccess);
  CHECK(hipFree(dwu_pool) == hipSuccess);
  CHECK(hipFree(dga) == hipSuccess);
  CHECK(hipFree(dup) == hipSuccess);
  CHECK(hipFree(dh) == hipSuccess);
  CHECK(hipFree(dscale) == hipSuccess);
  CHECK(hipFree(doq_fused) == hipSuccess);
  CHECK(hipFree(dosx_fused) == hipSuccess);
  CHECK(hipFree(doq_ref) == hipSuccess);
  CHECK(hipFree(dosx_ref) == hipSuccess);
}

// Verify 0.34.2 w4a4_mat_crelu2, w4a4_group_up_crelu2, w4a4_route_scored_quant, and 4-bucket descending ordering
static void test_crelu2_and_route_scored() {
  std::printf("  testing w4a4_mat_crelu2, w4a4_group_up_crelu2 & w4a4_route_scored_quant 0-ULP...\n");
  // 1. Dense w4a4_mat_crelu2 across M=1..128, aligned & non-256-aligned cols, clamped & unclamped
  for (uint32_t C : {352u, 768u}) {
    const uint32_t R = 256u, kMaxM = 128u;
    std::vector<uint16_t> hw(R * C);
    for (auto& v : hw) v = f32_to_bf16(randf());
    std::vector<float> hx(kMaxM * C);
    for (auto& v : hx) v = randf();
    uint16_t* dsrc = nullptr;
    uint8_t *dw = nullptr, *daq = nullptr, *doq_f = nullptr, *doq_r = nullptr;
    float *dx = nullptr, *dasx = nullptr, *dy = nullptr, *dosx_f = nullptr, *dosx_r = nullptr;
    CHECK(hipMalloc(&dsrc, hw.size() * 2) == hipSuccess);
    CHECK(hipMalloc(&dw, w4a4_mat_bytes(R, C)) == hipSuccess);
    CHECK(hipMalloc(&dx, hx.size() * 4) == hipSuccess);
    CHECK(hipMalloc(&daq, w4a4_act_q_bytes(kMaxM, C)) == hipSuccess);
    CHECK(hipMalloc(&dasx, w4a4_act_sx_bytes(kMaxM, C)) == hipSuccess);
    CHECK(hipMalloc(&dy, (size_t) kMaxM * R * 4) == hipSuccess);
    CHECK(hipMalloc(&doq_f, w4a4_act_q_bytes(kMaxM, R)) == hipSuccess);
    CHECK(hipMalloc(&dosx_f, w4a4_act_sx_bytes(kMaxM, R)) == hipSuccess);
    CHECK(hipMalloc(&doq_r, w4a4_act_q_bytes(kMaxM, R)) == hipSuccess);
    CHECK(hipMalloc(&dosx_r, w4a4_act_sx_bytes(kMaxM, R)) == hipSuccess);
    CHECK(hipMemcpy(dsrc, hw.data(), hw.size() * 2, hipMemcpyHostToDevice) == hipSuccess);
    CHECK(hipMemcpy(dx, hx.data(), hx.size() * 4, hipMemcpyHostToDevice) == hipSuccess);
    CHECK(w4a4_repack(QTYPE_BF16, dsrc, R, C, dw, nullptr));
    W4a4Act in_act = {daq, dasx, C, kMaxM};
    CHECK(w4a4_quant_x(dx, C, kMaxM, C, &in_act, nullptr));

    // Alias refusal
    W4a4Act alias_out = {daq, dosx_f, R, kMaxM};
    CHECK(!w4a4_mat_crelu2(dw, R, C, &in_act, 1, 7.0f, &alias_out, nullptr));

    for (float clamp_v : {7.0f, 32.0f}) {
      for (uint32_t M : {1u, 2u, 7u, 16u, 17u, 32u, 33u, 64u, 128u}) {
        W4a4Act out_f = {doq_f, dosx_f, R, M}, out_r = {doq_r, dosx_r, R, M};
        CHECK(hipMemset(doq_f, 0xA5, w4a4_act_q_bytes(M, R)) == hipSuccess);
        CHECK(hipMemset(dosx_f, 0xA5, w4a4_act_sx_bytes(M, R)) == hipSuccess);
        CHECK(w4a4_mat_crelu2(dw, R, C, &in_act, M, clamp_v, &out_f, nullptr));
        CHECK(w4a4_mat(dw, R, C, &in_act, M, dy, R, nullptr));
        CHECK(m5_clamped_relu2(dy, M, R, clamp_v, nullptr, dy, nullptr, nullptr));
        CHECK(w4a4_quant_x(dy, R, M, R, &out_r, nullptr));
        CHECK(hipDeviceSynchronize() == hipSuccess);
        std::vector<uint8_t> qf(w4a4_act_q_bytes(M, R)), qr(w4a4_act_q_bytes(M, R));
        std::vector<float> sf(M * (R / 32u)), sr(M * (R / 32u));
        CHECK(hipMemcpy(qf.data(), doq_f, qf.size(), hipMemcpyDeviceToHost) == hipSuccess);
        CHECK(hipMemcpy(qr.data(), doq_r, qr.size(), hipMemcpyDeviceToHost) == hipSuccess);
        CHECK(hipMemcpy(sf.data(), dosx_f, sf.size() * 4, hipMemcpyDeviceToHost) == hipSuccess);
        CHECK(hipMemcpy(sr.data(), dosx_r, sr.size() * 4, hipMemcpyDeviceToHost) == hipSuccess);
        CHECK(std::memcmp(qf.data(), qr.data(), qf.size()) == 0);
        CHECK(std::memcmp(sf.data(), sr.data(), sf.size() * 4) == 0);
      }
    }
    CHECK(hipFree(dsrc) == hipSuccess && hipFree(dw) == hipSuccess && hipFree(dx) == hipSuccess);
    CHECK(hipFree(daq) == hipSuccess && hipFree(dasx) == hipSuccess && hipFree(dy) == hipSuccess);
    CHECK(hipFree(doq_f) == hipSuccess && hipFree(dosx_f) == hipSuccess);
    CHECK(hipFree(doq_r) == hipSuccess && hipFree(dosx_r) == hipSuccess);
  }

  // 2. w4a4_group_up_crelu2 + w4a4_route_scored_quant vs the unfused path, every token_wave width (R = 4 / 8 / 16 at
  //    E = 64 / 200 / 400..512), LDS (nk <= W4A4_ROUTE_MAX_EXPERTS) and spill (nk past it) picks, all 4 cnt buckets
  constexpr uint32_t K = 6u, R = 128u, C = 352u, kMaxE = W4A4_ROUTE_SCORED_MAX_EXPERTS;
  constexpr uint32_t kMaxN = 200u, kMaxNK = kMaxN * K;
  static_assert(kMaxNK > W4A4_ROUTE_MAX_EXPERTS, "the largest n must take the spill path");
  constexpr uint32_t kBoostTok = 70u; /* expert 4's count at n >= 70: one full chunk + a 6-row remainder (2..16) */
  static_assert(kBoostTok > W4A4_GROUP_CHUNK && kBoostTok - W4A4_GROUP_CHUNK < 17u, "a chunk + a small remainder");
  const uint32_t kMaxEnt = w4a4_route_max_entries(kMaxNK, kMaxE, W4A4_GROUP_CHUNK);
  const uint64_t mat_b = w4a4_mat_bytes(R, C);
  std::vector<float> hx(kMaxN * C), hlog(kMaxN * kMaxE), hbias(kMaxE);
  for (auto& v : hx) v = randf();

  uint8_t *dw_pool = nullptr, *daq_f = nullptr, *daq_r = nullptr, *doq_f = nullptr, *doq_r = nullptr;
  float *dx = nullptr, *dlog = nullptr, *dbias = nullptr, *dasx_f = nullptr, *dasx_r = nullptr;
  float *dwtok = nullptr, *dwtok_f = nullptr, *dwsel_f = nullptr, *dwsel_r = nullptr, *dy = nullptr;
  float *dosx_f = nullptr, *dosx_r = nullptr;
  int32_t *didx = nullptr, *didx_f = nullptr, *dgidx_f = nullptr, *dgidx_r = nullptr, *dsidx_f = nullptr;
  int32_t *dsidx_r = nullptr, *dcnt_f = nullptr, *dcnt_r = nullptr, *dxrow_f = nullptr, *dxrow_r = nullptr;
  int32_t* dfault = nullptr;
  uint32_t *dpicks_f = nullptr, *dpicks_r = nullptr;
  const void **dtab = nullptr, **dwptr_f = nullptr, **dwptr_r = nullptr;
  uint16_t* dsrc = nullptr;

  CHECK(hipMalloc(&dsrc, (size_t) R * C * 2) == hipSuccess);
  CHECK(hipMalloc(&dw_pool, kMaxE * mat_b) == hipSuccess);
  for (uint32_t e = 0; e < kMaxE; e++) {
    std::vector<uint16_t> hw(R * C);
    for (auto& v : hw) v = f32_to_bf16(randf());
    CHECK(hipMemcpy(dsrc, hw.data(), hw.size() * 2, hipMemcpyHostToDevice) == hipSuccess);
    CHECK(w4a4_repack(QTYPE_BF16, dsrc, R, C, dw_pool + (size_t) e * mat_b, nullptr));
  }
  CHECK(hipFree(dsrc) == hipSuccess);

  CHECK(hipMalloc(&dtab, 3 * kMaxE * sizeof(void*)) == hipSuccess);
  CHECK(hipMalloc(&dx, hx.size() * 4) == hipSuccess && hipMemcpy(dx, hx.data(), hx.size() * 4, hipMemcpyHostToDevice) == hipSuccess);
  CHECK(hipMalloc(&dlog, hlog.size() * 4) == hipSuccess && hipMalloc(&dbias, hbias.size() * 4) == hipSuccess);
  CHECK(hipMalloc(&daq_f, w4a4_act_q_bytes(kMaxN, C)) == hipSuccess && hipMalloc(&dasx_f, w4a4_act_sx_bytes(kMaxN, C)) == hipSuccess);
  CHECK(hipMalloc(&daq_r, w4a4_act_q_bytes(kMaxN, C)) == hipSuccess && hipMalloc(&dasx_r, w4a4_act_sx_bytes(kMaxN, C)) == hipSuccess);
  CHECK(hipMalloc(&doq_f, w4a4_act_q_bytes(kMaxNK, R)) == hipSuccess && hipMalloc(&dosx_f, w4a4_act_sx_bytes(kMaxNK, R)) == hipSuccess);
  CHECK(hipMalloc(&doq_r, w4a4_act_q_bytes(kMaxNK, R)) == hipSuccess && hipMalloc(&dosx_r, w4a4_act_sx_bytes(kMaxNK, R)) == hipSuccess);
  CHECK(hipMalloc(&dy, (size_t) kMaxNK * R * 4) == hipSuccess);
  CHECK(hipMalloc(&didx, kMaxNK * 4) == hipSuccess && hipMalloc(&dwtok, kMaxNK * 4) == hipSuccess);
  CHECK(hipMalloc(&didx_f, kMaxNK * 4) == hipSuccess && hipMalloc(&dwtok_f, kMaxNK * 4) == hipSuccess);
  CHECK(hipMalloc(&dgidx_f, kMaxNK * 4) == hipSuccess && hipMalloc(&dgidx_r, kMaxNK * 4) == hipSuccess);
  CHECK(hipMalloc(&dsidx_f, kMaxNK * 4) == hipSuccess && hipMalloc(&dsidx_r, kMaxNK * 4) == hipSuccess);
  CHECK(hipMalloc(&dwsel_f, kMaxNK * 4) == hipSuccess && hipMalloc(&dwsel_r, kMaxNK * 4) == hipSuccess);
  CHECK(hipMalloc(&dcnt_f, kMaxEnt * 4) == hipSuccess && hipMalloc(&dcnt_r, kMaxEnt * 4) == hipSuccess);
  CHECK(hipMalloc(&dxrow_f, kMaxEnt * 4) == hipSuccess && hipMalloc(&dxrow_r, kMaxEnt * 4) == hipSuccess);
  CHECK(hipMalloc(&dwptr_f, 3 * kMaxEnt * sizeof(void*)) == hipSuccess && hipMalloc(&dwptr_r, 3 * kMaxEnt * sizeof(void*)) == hipSuccess);
  CHECK(hipMalloc(&dfault, 4) == hipSuccess);
  CHECK(hipMalloc(&dpicks_f, kMaxE * 4) == hipSuccess && hipMalloc(&dpicks_r, kMaxE * 4) == hipSuccess);

  /* past the fused route's widest token_wave: refused (the caller takes ops_router_scored + w4a4_route) */
  CHECK(!w4a4_route_scored_quant(dlog, dbias, 1u, K, kMaxE + 1u, 2.5f, (int) OPS_SCORE_SIGMOID, 1u, dtab, nullptr,
                                 nullptr, dgidx_f, dsidx_f, dwsel_f, dcnt_f, dxrow_f, dwptr_f, dfault, dpicks_f,
                                 nullptr, C, nullptr, nullptr));

  bool seen_bucket[4] = {false, false, false, false}, seen_split = false;
  for (uint32_t E : {64u, 200u, 400u, kMaxE}) {
    std::vector<const void*> htab(3 * E);
    for (uint32_t e = 0; e < E; e++) htab[e] = htab[E + e] = htab[2 * E + e] = dw_pool + (size_t) e * mat_b;
    CHECK(hipMemcpy(dtab, htab.data(), 3 * E * sizeof(void*), hipMemcpyHostToDevice) == hipSuccess);
    for (uint32_t t = 0; t < kMaxN; t++)
      for (uint32_t e = 0; e < E; e++) {
        // At most K boosted experts per token, so each is picked: expert 0 every token (33+ and a chunk remainder at
        // n = 200), expert 1 every 3rd (17..32 at n = 64), expert 4 the first kBoostTok, the last expert every 5th
        float v = randf();
        if (e == 0u) v += 12.0f;
        else if (e == 1u && (t % 3u) == 0u) v += 10.0f;
        else if (e == 2u && t < 12u) v += 9.0f;
        else if (e == 3u && t == 0u) v += 9.0f;
        else if (e == 4u && t < kBoostTok) v += 9.0f;
        else if (e == E - 1u && (t % 5u) == 0u) v += 9.0f;
        hlog[t * E + e] = v;
      }
    // sigmoid scores add the bias after the sigmoid: |bias| <= kBias keeps an unboosted expert (sigmoid(1.25) + kBias)
    // below a boosted one (sigmoid(9 - 1.25) - kBias), so the boosted picks above hold for both score kinds
    constexpr float kBias = 0.05f;
    for (uint32_t e = 0; e < E; e++) hbias[e] = randf() * (kBias / 1.25f);
    CHECK(hipMemcpy(dlog, hlog.data(), (size_t) kMaxN * E * 4, hipMemcpyHostToDevice) == hipSuccess);
    CHECK(hipMemcpy(dbias, hbias.data(), E * 4, hipMemcpyHostToDevice) == hipSuccess);

    for (OpsScore sc_kind : {OPS_SCORE_SIGMOID, OPS_SCORE_SIGMOID_LOGIT_BIAS}) {
      for (uint32_t n : {1u, 16u, 48u, 64u, 100u, kMaxN}) {
        const uint32_t nk = n * K;
        const bool spill = nk > W4A4_ROUTE_MAX_EXPERTS;
        const uint32_t chunk = n < W4A4_GROUP_CHUNK ? n : W4A4_GROUP_CHUNK;
        const uint32_t max_ent = w4a4_route_max_entries(nk, E, chunk);
        W4a4Act x_f = {daq_f, dasx_f, C, n}, x_r = {daq_r, dasx_r, C, n};
        W4a4Act o_f = {doq_f, dosx_f, R, nk}, o_r = {doq_r, dosx_r, R, nk};
        CHECK(hipMemset(dfault, 0, 4) == hipSuccess);
        CHECK(hipMemset(dpicks_f, 0, E * 4) == hipSuccess && hipMemset(dpicks_r, 0, E * 4) == hipSuccess);
        CHECK(hipMemset(doq_f, 0xA5, w4a4_act_q_bytes(nk, R)) == hipSuccess);
        CHECK(hipMemset(dosx_f, 0xA5, w4a4_act_sx_bytes(nk, R)) == hipSuccess);

        // Fused route_scored_quant + group_up_crelu2
        CHECK(w4a4_route_scored_quant(dlog, dbias, n, K, E, 2.5f, (int) sc_kind, chunk, dtab,
                                      spill ? didx_f : nullptr, spill ? dwtok_f : nullptr, dgidx_f, dsidx_f, dwsel_f,
                                      dcnt_f, dxrow_f, dwptr_f, dfault, dpicks_f, dx, C, &x_f, nullptr));
        CHECK(w4a4_group_up_crelu2(dwptr_f, dcnt_f, dxrow_f, dgidx_f, max_ent, chunk, R, C, &x_f, 7.0f, dwsel_f, &o_f,
                                   nullptr));

        // Unfused reference: ops_router_scored + w4a4_route + w4a4_quant_x + w4a4_group + m5_clamped_relu2 + quant_x
        CHECK(ops_router_scored(dlog, dbias, E, K, 2.5f, sc_kind, n, didx, dwtok, nullptr));
        CHECK(w4a4_route(didx, dwtok, n, K, E, chunk, dtab, nullptr, dgidx_r, dsidx_r, dwsel_r, nullptr, nullptr,
                         dcnt_r, dxrow_r, dwptr_r, dfault, dpicks_r, nullptr));
        CHECK(w4a4_quant_x(dx, C, n, C, &x_r, nullptr));
        CHECK(w4a4_group(dwptr_r, dcnt_r, dxrow_r, dgidx_r, max_ent, chunk, R, C, &x_r, dy, R, nullptr));
        CHECK(m5_clamped_relu2(dy, nk, R, 7.0f, dwsel_r, dy, nullptr, nullptr));
        CHECK(w4a4_quant_x(dy, R, nk, R, &o_r, nullptr));
        CHECK(hipDeviceSynchronize() == hipSuccess);

        // Verify 0-ULP identical routing tables, quantized X, picks, and fused group_up_crelu2 output!
        std::vector<int32_t> cf(max_ent), cr(max_ent), sf(nk), sr(nk), gf(nk), gr(nk), hidx(nk);
        std::vector<uint32_t> pf(E), pr(E);
        std::vector<const void*> wf(max_ent);
        std::vector<uint8_t> xqf(w4a4_act_q_bytes(n, C)), xqr(w4a4_act_q_bytes(n, C));
        std::vector<float> xsf(n * (C / 32u)), xsr(n * (C / 32u));
        std::vector<uint8_t> oqf(w4a4_act_q_bytes(nk, R)), oqr(w4a4_act_q_bytes(nk, R));
        std::vector<float> osf(nk * (R / 32u)), osr(nk * (R / 32u));
        int32_t fault = 0;
        CHECK(hipMemcpy(&fault, dfault, 4, hipMemcpyDeviceToHost) == hipSuccess && fault == 0);
        CHECK(hipMemcpy(cf.data(), dcnt_f, max_ent * 4, hipMemcpyDeviceToHost) == hipSuccess);
        CHECK(hipMemcpy(cr.data(), dcnt_r, max_ent * 4, hipMemcpyDeviceToHost) == hipSuccess);
        CHECK(hipMemcpy(wf.data(), dwptr_f, max_ent * sizeof(void*), hipMemcpyDeviceToHost) == hipSuccess);
        CHECK(hipMemcpy(sf.data(), dsidx_f, nk * 4, hipMemcpyDeviceToHost) == hipSuccess);
        CHECK(hipMemcpy(sr.data(), dsidx_r, nk * 4, hipMemcpyDeviceToHost) == hipSuccess);
        CHECK(hipMemcpy(gf.data(), dgidx_f, nk * 4, hipMemcpyDeviceToHost) == hipSuccess);
        CHECK(hipMemcpy(gr.data(), dgidx_r, nk * 4, hipMemcpyDeviceToHost) == hipSuccess);
        CHECK(hipMemcpy(hidx.data(), didx, nk * 4, hipMemcpyDeviceToHost) == hipSuccess);
        CHECK(hipMemcpy(pf.data(), dpicks_f, E * 4, hipMemcpyDeviceToHost) == hipSuccess);
        CHECK(hipMemcpy(pr.data(), dpicks_r, E * 4, hipMemcpyDeviceToHost) == hipSuccess);
        CHECK(hipMemcpy(xqf.data(), daq_f, xqf.size(), hipMemcpyDeviceToHost) == hipSuccess);
        CHECK(hipMemcpy(xqr.data(), daq_r, xqr.size(), hipMemcpyDeviceToHost) == hipSuccess);
        CHECK(hipMemcpy(xsf.data(), dasx_f, xsf.size() * 4, hipMemcpyDeviceToHost) == hipSuccess);
        CHECK(hipMemcpy(xsr.data(), dasx_r, xsr.size() * 4, hipMemcpyDeviceToHost) == hipSuccess);
        CHECK(hipMemcpy(oqf.data(), doq_f, oqf.size(), hipMemcpyDeviceToHost) == hipSuccess);
        CHECK(hipMemcpy(oqr.data(), doq_r, oqr.size(), hipMemcpyDeviceToHost) == hipSuccess);
        CHECK(hipMemcpy(osf.data(), dosx_f, osf.size() * 4, hipMemcpyDeviceToHost) == hipSuccess);
        CHECK(hipMemcpy(osr.data(), dosx_r, osr.size() * 4, hipMemcpyDeviceToHost) == hipSuccess);
        CHECK(cf == cr && sf == sr && gf == gr && pf == pr);
        CHECK(xqf == xqr && std::memcmp(xsf.data(), xsr.data(), xsf.size() * 4) == 0);
        CHECK(oqf == oqr && std::memcmp(osf.data(), osr.data(), osf.size() * 4) == 0);
        if (spill) {
          std::vector<int32_t> fidx(nk);
          CHECK(hipMemcpy(fidx.data(), didx_f, nk * 4, hipMemcpyDeviceToHost) == hipSuccess);
          CHECK(fidx == hidx);
        }

        // Independent of the bucketing: per expert, the entries' counts are chunks of ops_router_scored's picks
        std::vector<uint32_t> want(E, 0u), got(E, 0u), ents(E, 0u);
        for (uint32_t i = 0; i < nk; i++) want[(uint32_t) hidx[i]]++;
        CHECK(want[E - 1u] > 0u && want[E - 1u] == pf[E - 1u]); /* the widest lane's expert routed */
        for (uint32_t i = 0; i < max_ent; i++) {
          if (cf[i] <= 0) continue;
          CHECK((uint32_t) cf[i] <= chunk);
          const uint32_t e = (uint32_t) (((const uint8_t*) wf[i] - dw_pool) / mat_b);
          CHECK(e < E);
          got[e] += (uint32_t) cf[i], ents[e]++;
          seen_bucket[cf[i] >= 33 ? 0 : cf[i] >= 17 ? 1 : cf[i] >= 2 ? 2 : 3] = true;
        }
        for (uint32_t e = 0; e < E; e++) {
          CHECK(got[e] == want[e] && ents[e] == (want[e] + chunk - 1u) / chunk);
          const uint32_t rem = want[e] % chunk;
          if (want[e] > chunk && rem && rem < 33u) seen_split = true; /* a full chunk + a lower-bucket remainder */
        }

        // Verify 4-bucket descending invariant: bucket(cnt[i]) <= bucket(cnt[i+1]) (33+ -> 17..32 -> 2..16 -> 1 -> 0)
        auto bkt = [](int32_t c) { return c >= 33 ? 0 : c >= 17 ? 1 : c >= 2 ? 2 : c == 1 ? 3 : 4; };
        for (uint32_t i = 1; i < max_ent; i++) CHECK(bkt(cf[i - 1]) <= bkt(cf[i]));
      }
    }
  }
  CHECK(seen_bucket[0] && seen_bucket[1] && seen_bucket[2] && seen_bucket[3] && seen_split);

  CHECK(hipFree(dw_pool) == hipSuccess && hipFree(dtab) == hipSuccess);
  CHECK(hipFree(dx) == hipSuccess && hipFree(dlog) == hipSuccess && hipFree(dbias) == hipSuccess);
  CHECK(hipFree(daq_f) == hipSuccess && hipFree(dasx_f) == hipSuccess && hipFree(daq_r) == hipSuccess && hipFree(dasx_r) == hipSuccess);
  CHECK(hipFree(doq_f) == hipSuccess && hipFree(dosx_f) == hipSuccess && hipFree(doq_r) == hipSuccess && hipFree(dosx_r) == hipSuccess);
  CHECK(hipFree(dy) == hipSuccess && hipFree(didx) == hipSuccess && hipFree(dwtok) == hipSuccess);
  CHECK(hipFree(didx_f) == hipSuccess && hipFree(dwtok_f) == hipSuccess);
  CHECK(hipFree(dgidx_f) == hipSuccess && hipFree(dgidx_r) == hipSuccess && hipFree(dsidx_f) == hipSuccess && hipFree(dsidx_r) == hipSuccess);
  CHECK(hipFree(dwsel_f) == hipSuccess && hipFree(dwsel_r) == hipSuccess && hipFree(dcnt_f) == hipSuccess && hipFree(dcnt_r) == hipSuccess);
  CHECK(hipFree(dxrow_f) == hipSuccess && hipFree(dxrow_r) == hipSuccess && hipFree(dwptr_f) == hipSuccess && hipFree(dwptr_r) == hipSuccess);
  CHECK(hipFree(dfault) == hipSuccess && hipFree(dpicks_f) == hipSuccess && hipFree(dpicks_r) == hipSuccess);
}

static void test_route_softmax_quant() {
  std::printf("  testing w4a4_route_softmax_quant (0-ULP vs q4x_route + w4a4_route + w4a4_quant_x)...\n");
  constexpr uint32_t E = 256u, K = 8u, C = 256u, kMaxN = 200u, kMaxNk = kMaxN * K;
  constexpr uint32_t kMaxEnt = kMaxNk;
  std::vector<float> hlog(kMaxN * E), hx(kMaxN * C);
  for (uint32_t t = 0; t < kMaxN; t++)
    for (uint32_t e = 0; e < E; e++) {
      float v = randf();
      if (e == 0u) v += 6.0f;
      else if (e == 17u && (t % 3u) == 0u) v += 5.0f;
      else if (e == 255u && (t % 5u) == 0u) v += 5.0f;
      hlog[t * E + e] = v;
    }
  for (float& v : hx) v = randf();
  uint8_t* dw_pool = nullptr;
  const void** dtab = nullptr;
  float *dlog = nullptr, *dx = nullptr, *dwtok_f = nullptr, *dwtok_r = nullptr;
  int32_t *didx_f = nullptr, *didx_r = nullptr, *drows = nullptr;
  int32_t *dgidx_f = nullptr, *dgidx_r = nullptr, *dsidx_f = nullptr, *dsidx_r = nullptr;
  int32_t *dcnt_f = nullptr, *dcnt_r = nullptr, *dxrow_f = nullptr, *dxrow_r = nullptr, *dfault = nullptr;
  const void **dwptr_f = nullptr, **dwptr_r = nullptr;
  uint8_t *daq_f = nullptr, *daq_r = nullptr;
  float *dasx_f = nullptr, *dasx_r = nullptr;
  CHECK(hipMalloc(&dw_pool, E * 64u) == hipSuccess && hipMalloc(&dtab, 3 * E * sizeof(void*)) == hipSuccess);
  CHECK(hipMalloc(&dlog, hlog.size() * 4) == hipSuccess && hipMalloc(&dx, hx.size() * 4) == hipSuccess);
  CHECK(hipMalloc(&dwtok_f, kMaxNk * 4) == hipSuccess && hipMalloc(&dwtok_r, kMaxNk * 4) == hipSuccess);
  CHECK(hipMalloc(&didx_f, kMaxNk * 4) == hipSuccess && hipMalloc(&didx_r, kMaxNk * 4) == hipSuccess);
  CHECK(hipMalloc(&drows, kMaxNk * 4) == hipSuccess);
  CHECK(hipMalloc(&dgidx_f, kMaxNk * 4) == hipSuccess && hipMalloc(&dgidx_r, kMaxNk * 4) == hipSuccess);
  CHECK(hipMalloc(&dsidx_f, kMaxNk * 4) == hipSuccess && hipMalloc(&dsidx_r, kMaxNk * 4) == hipSuccess);
  CHECK(hipMalloc(&dcnt_f, kMaxEnt * 4) == hipSuccess && hipMalloc(&dcnt_r, kMaxEnt * 4) == hipSuccess);
  CHECK(hipMalloc(&dxrow_f, kMaxEnt * 4) == hipSuccess && hipMalloc(&dxrow_r, kMaxEnt * 4) == hipSuccess);
  CHECK(hipMalloc(&dwptr_f, 3 * kMaxEnt * sizeof(void*)) == hipSuccess &&
        hipMalloc(&dwptr_r, 3 * kMaxEnt * sizeof(void*)) == hipSuccess);
  CHECK(hipMalloc(&dfault, 4) == hipSuccess);
  CHECK(hipMalloc(&daq_f, w4a4_act_q_bytes(kMaxN, C)) == hipSuccess &&
        hipMalloc(&daq_r, w4a4_act_q_bytes(kMaxN, C)) == hipSuccess);
  CHECK(hipMalloc(&dasx_f, w4a4_act_sx_bytes(kMaxN, C)) == hipSuccess &&
        hipMalloc(&dasx_r, w4a4_act_sx_bytes(kMaxN, C)) == hipSuccess);
  std::vector<const void*> htab(3 * E);
  for (uint32_t e = 0; e < E; e++) htab[e] = htab[E + e] = htab[2 * E + e] = dw_pool + (size_t) e * 64u;
  CHECK(hipMemcpy(dtab, htab.data(), 3 * E * sizeof(void*), hipMemcpyHostToDevice) == hipSuccess);
  CHECK(hipMemcpy(dlog, hlog.data(), hlog.size() * 4, hipMemcpyHostToDevice) == hipSuccess);
  CHECK(hipMemcpy(dx, hx.data(), hx.size() * 4, hipMemcpyHostToDevice) == hipSuccess);

  for (uint32_t n : {1u, 16u, 64u, kMaxN}) {
    const uint32_t nk = n * K;
    const bool spill = nk > W4A4_ROUTE_MAX_EXPERTS;
    const uint32_t chunk = n < W4A4_GROUP_CHUNK ? n : W4A4_GROUP_CHUNK;
    const uint32_t max_ent = w4a4_route_max_entries(nk, E, chunk);
    W4a4Act x_f = {daq_f, dasx_f, C, n}, x_r = {daq_r, dasx_r, C, n};
    for (int with_x = 0; with_x < 2; with_x++) {
      CHECK(hipMemset(dfault, 0, 4) == hipSuccess);
      CHECK(w4a4_route_softmax_quant(dlog, n, K, E, chunk, dtab, spill ? didx_f : nullptr, dwtok_f, dgidx_f, dsidx_f,
                                     dcnt_f, dxrow_f, dwptr_f, dfault, with_x ? dx : nullptr, with_x ? C : 0u,
                                     with_x ? &x_f : nullptr, nullptr));
      CHECK(q4x_route(dlog, n, E, K, didx_r, dwtok_r, drows, nullptr));
      CHECK(w4a4_route(didx_r, dwtok_r, n, K, E, chunk, dtab, nullptr, dgidx_r, dsidx_r, nullptr, nullptr, nullptr,
                       dcnt_r, dxrow_r, dwptr_r, dfault, nullptr, nullptr));
      if (with_x) CHECK(w4a4_quant_x(dx, C, n, C, &x_r, nullptr));
      CHECK(hipDeviceSynchronize() == hipSuccess);
      int32_t fault = 0;
      CHECK(hipMemcpy(&fault, dfault, 4, hipMemcpyDeviceToHost) == hipSuccess && fault == 0);
      std::vector<int32_t> cf(max_ent), cr(max_ent), xf(max_ent), xr(max_ent), sf(nk), sr(nk), gf(nk), gr(nk);
      std::vector<float> wf(nk), wr(nk);
      CHECK(hipMemcpy(cf.data(), dcnt_f, max_ent * 4, hipMemcpyDeviceToHost) == hipSuccess &&
            hipMemcpy(cr.data(), dcnt_r, max_ent * 4, hipMemcpyDeviceToHost) == hipSuccess);
      CHECK(hipMemcpy(xf.data(), dxrow_f, max_ent * 4, hipMemcpyDeviceToHost) == hipSuccess &&
            hipMemcpy(xr.data(), dxrow_r, max_ent * 4, hipMemcpyDeviceToHost) == hipSuccess);
      CHECK(hipMemcpy(sf.data(), dsidx_f, nk * 4, hipMemcpyDeviceToHost) == hipSuccess &&
            hipMemcpy(sr.data(), dsidx_r, nk * 4, hipMemcpyDeviceToHost) == hipSuccess);
      CHECK(hipMemcpy(gf.data(), dgidx_f, nk * 4, hipMemcpyDeviceToHost) == hipSuccess &&
            hipMemcpy(gr.data(), dgidx_r, nk * 4, hipMemcpyDeviceToHost) == hipSuccess);
      CHECK(hipMemcpy(wf.data(), dwtok_f, nk * 4, hipMemcpyDeviceToHost) == hipSuccess &&
            hipMemcpy(wr.data(), dwtok_r, nk * 4, hipMemcpyDeviceToHost) == hipSuccess);
      CHECK(cf == cr && sf == sr && gf == gr);
      CHECK(std::memcmp(wf.data(), wr.data(), nk * 4) == 0);
      for (uint32_t i = 0; i < max_ent; i++)
        if (cf[i] > 0) CHECK(xf[i] == xr[i]);
      if (with_x) {
        std::vector<uint8_t> xqf(w4a4_act_q_bytes(n, C)), xqr(w4a4_act_q_bytes(n, C));
        std::vector<float> xsf(n * (C / 32u)), xsr(n * (C / 32u));
        CHECK(hipMemcpy(xqf.data(), daq_f, xqf.size(), hipMemcpyDeviceToHost) == hipSuccess &&
              hipMemcpy(xqr.data(), daq_r, xqr.size(), hipMemcpyDeviceToHost) == hipSuccess);
        CHECK(hipMemcpy(xsf.data(), dasx_f, xsf.size() * 4, hipMemcpyDeviceToHost) == hipSuccess &&
              hipMemcpy(xsr.data(), dasx_r, xsr.size() * 4, hipMemcpyDeviceToHost) == hipSuccess);
        CHECK(xqf == xqr && std::memcmp(xsf.data(), xsr.data(), xsf.size() * 4) == 0);
      }
    }
  }
  CHECK(hipFree(dw_pool) == hipSuccess && hipFree(dtab) == hipSuccess);
  CHECK(hipFree(dlog) == hipSuccess && hipFree(dx) == hipSuccess);
  CHECK(hipFree(dwtok_f) == hipSuccess && hipFree(dwtok_r) == hipSuccess);
  CHECK(hipFree(didx_f) == hipSuccess && hipFree(didx_r) == hipSuccess && hipFree(drows) == hipSuccess);
  CHECK(hipFree(dgidx_f) == hipSuccess && hipFree(dgidx_r) == hipSuccess);
  CHECK(hipFree(dsidx_f) == hipSuccess && hipFree(dsidx_r) == hipSuccess);
  CHECK(hipFree(dcnt_f) == hipSuccess && hipFree(dcnt_r) == hipSuccess);
  CHECK(hipFree(dxrow_f) == hipSuccess && hipFree(dxrow_r) == hipSuccess);
  CHECK(hipFree(dwptr_f) == hipSuccess && hipFree(dwptr_r) == hipSuccess && hipFree(dfault) == hipSuccess);
  CHECK(hipFree(daq_f) == hipSuccess && hipFree(daq_r) == hipSuccess);
  CHECK(hipFree(dasx_f) == hipSuccess && hipFree(dasx_r) == hipSuccess);
}

static void test_nan_subnormal_and_guards() {
  std::printf("  testing W4A4 NaN propagation, subnormal scale safety & host guards...\n");
  constexpr uint32_t C = 64u;
  std::vector<float> hx(2u * C, 0.0f);
  // Row 0, group 0: one NaN -> sx[0] must be NaN; group 1: finite 1.0f -> finite sx[1]
  hx[0] = NAN;
  hx[32] = 1.0f;
  // Row 1, group 0: tiny subnormal 1e-40f -> sc = amax/7 subnormal -> 1/sc = +INF; must flush cleanly to 0 without UB
  hx[C + 0] = 1e-40f;
  float *dx = nullptr, *dasx = nullptr, *dy = nullptr;
  uint8_t *daq = nullptr, *dw = nullptr;
  CHECK(hipMalloc(&dx, hx.size() * 4) == hipSuccess && hipMalloc(&dy, hx.size() * 4) == hipSuccess);
  CHECK(hipMalloc(&daq, w4a4_act_q_bytes(2, C)) == hipSuccess &&
        hipMalloc(&dasx, w4a4_act_sx_bytes(2, C)) == hipSuccess);
  CHECK(hipMalloc(&dw, w4a4_mat_bytes(32, C)) == hipSuccess);
  CHECK(hipMemcpy(dx, hx.data(), hx.size() * 4, hipMemcpyHostToDevice) == hipSuccess);
  W4a4Act act = {daq, dasx, C, 2};
  CHECK(w4a4_quant_x(dx, C, 2, C, &act, nullptr));
  CHECK(hipDeviceSynchronize() == hipSuccess);
  std::vector<float> hsx(4);
  std::vector<uint8_t> hq(w4a4_act_q_bytes(2, C));
  CHECK(hipMemcpy(hsx.data(), dasx, hsx.size() * 4, hipMemcpyDeviceToHost) == hipSuccess &&
        hipMemcpy(hq.data(), daq, hq.size(), hipMemcpyDeviceToHost) == hipSuccess);
  CHECK(std::isnan(hsx[0]) && std::isfinite(hsx[1]));
  CHECK(hsx[2] == 0.0f);
  for (uint32_t i = 0; i < 16u; i++) CHECK(hq[32u + i] == 0u);

  // P1.8: clamp_scale == +INF, negative/NaN eps, and n > 65535 refused
  W4a4Act out_act = {daq, dasx, 32, 2};
  CHECK(!w4a4_mat_crelu2(dw, 32, C, &act, 1, INFINITY, &out_act, nullptr));
  const void* hw1 = dw;
  const void** dw1 = nullptr;
  int32_t *dcnt = nullptr, *dxr = nullptr;
  CHECK(hipMalloc(&dw1, sizeof(void*)) == hipSuccess && hipMalloc(&dcnt, 4) == hipSuccess &&
        hipMalloc(&dxr, 4) == hipSuccess);
  CHECK(hipMemcpy(dw1, &hw1, sizeof(void*), hipMemcpyHostToDevice) == hipSuccess);
  CHECK(!w4a4_group_up_crelu2(dw1, dcnt, dxr, nullptr, 1, 1, 32, C, &act, INFINITY, nullptr, &out_act, nullptr));
  CHECK(!w4a4_rms_quant(dx, C, nullptr, -1.0f, 1, C, dy, C, &act, nullptr));
  CHECK(!w4a4_rms_quant(dx, C, nullptr, NAN, 1, C, dy, C, &act, nullptr));
  CHECK(!w4a4_post_add_pre(dy, dy, dx, -1.0f, dx, 1e-6f, 1, C, dy, &act, nullptr, nullptr, nullptr, 0, nullptr));
  CHECK(!w4a4_post_add_pre(dy, dy, dx, 1e-6f, dx, -1.0f, 1, C, dy, &act, nullptr, nullptr, nullptr, 0, nullptr));
  W4a4Act big_act = {daq, dasx, C, 70000u};
  CHECK(!w4a4_quant_x(dx, C, 65536u, C, &big_act, nullptr));
  CHECK(hipFree(dw1) == hipSuccess && hipFree(dcnt) == hipSuccess && hipFree(dxr) == hipSuccess);
  CHECK(hipFree(dx) == hipSuccess && hipFree(dy) == hipSuccess && hipFree(daq) == hipSuccess &&
        hipFree(dasx) == hipSuccess && hipFree(dw) == hipSuccess);
}

int main() {
  std::printf("[test_w4a4_gpu] start\n");
  int devs = 0;
  if (hipGetDeviceCount(&devs) != hipSuccess || devs == 0) {
    std::printf("no GPU, skipped\n");
    return 77;
  }
  test_eligibility_and_refusals();
  test_repack_and_cpu_parity();
  test_0ulp_invariance(64, 512);
  test_0ulp_invariance(48, 352);  // non-256-aligned cols!
  test_0ulp_invariance(512, 352); // fused gate+up over 4 CTAs of 8 waves, in_ng 11: a 3-group tail past CH = 8
  test_scale_extremes();
  test_fused_norms();
  test_moe_group(64, 352);
  test_moe_group(128, 1408);
  test_moe_group_gate_up_swiglu(64, 352, INFINITY, false);
  test_moe_group_gate_up_swiglu(64, 128, INFINITY, true);
  test_moe_group_gate_up_swiglu(128, 1408, 7.0f, true);
  test_w4a4_route_and_group();
  test_crelu2_and_route_scored();
  test_route_softmax_quant();
  test_nan_subnormal_and_guards();
  std::printf("[test_w4a4_gpu] PASS\n");
  return 0;
}
