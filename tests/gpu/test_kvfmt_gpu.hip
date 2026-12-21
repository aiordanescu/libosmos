// the attention's state in the model's formats (osmos/gpu/kvfmt.h): rows rounded with their packed form beside them
// - the F32 the same bits as rounding alone, and the packed rows read back (ops_kv_unpack) the same bits again - for
// FP8 (the window), FP4 with an E4M3 scale a 16 (the compressed rows) and FP4 with a power of two a 32 (the indexer's
// keys); and FP8's rows rounded already (another's, the oracle's) packing to themselves. the values: normal ones, a
// block of zeros, -0, blocks under the scales' floors (subnormal codes, the E4M3 scale's own subnormals), large ones.
// needs a gfx1151; skipped (77) without one.
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "round.h"

extern "C" {
#include "osmos/gpu/kvfmt.h"
#include "osmos/gpu/ops.h"
}

#define CHECK(x)                                                                 \
  do {                                                                           \
    if (!(x)) {                                                                  \
      std::fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #x); \
      std::exit(1);                                                              \
    }                                                                            \
  } while (0)

constexpr uint32_t kRows = 257;  // a row of each kind below, many times over
static uint32_t rng = 1017;
static float uniform() {
  rng = rng * 1664525u + 1013904223u;
  return (float) ((rng >> 8) * (1.0 / (1 << 24)) * 2.0 - 1.0);
}

// row r's values: its kind r % 6 - normal, a zero block among normal, all -0 and +0, tiny (under the floors), mixed
// magnitudes across blocks, large (up to `large`: FP4 with an E4M3 scale holds a block's amax to 6 x 448 = 2,688)
static std::vector<float> values(uint32_t dim, uint32_t block, float large) {
  std::vector<float> v((size_t) kRows * dim);
  for (uint32_t r = 0; r < kRows; r++)
    for (uint32_t i = 0; i < dim; i++) {
      float x = uniform();
      switch (r % 6) {
        case 1: x = i / block == 1 ? 0.0f : x * 3.0f; break;
        case 2: x = i % 2 ? -0.0f : 0.0f; break;
        case 3: x *= 1e-7f; break;
        case 4: x *= std::ldexp(1.0f, (int) (i / block % (large > 1e4f ? 40 : 30)) - 20); break;
        case 5: x *= large; break;
        default: x *= 2.5f;
      }
      v[(size_t) r * dim + i] = x;
    }
  return v;
}

template <typename T> static T* dev(const std::vector<T>& h) {
  T* d = nullptr;
  CHECK(hipMalloc(&d, h.size() * sizeof(T)) == hipSuccess);
  CHECK(hipMemcpy(d, h.data(), h.size() * sizeof(T), hipMemcpyHostToDevice) == hipSuccess);
  return d;
}
template <typename T> static std::vector<T> host(const T* d, size_t n) {
  std::vector<T> h(n);
  CHECK(hipDeviceSynchronize() == hipSuccess);
  CHECK(hipMemcpy(h.data(), d, n * sizeof(T), hipMemcpyDeviceToHost) == hipSuccess);
  return h;
}

static size_t differ(const std::vector<float>& a, const std::vector<float>& b) {
  size_t bad = 0;
  for (size_t i = 0; i < a.size(); i++) bad += std::memcmp(&a[i], &b[i], 4) != 0;
  return bad;
}

// a format's round trip: round alone, round and pack, unpack - three times the same bits
static void trip(const char* name, KvFmt fmt, uint32_t dim) {
  const uint32_t block = kv_block(fmt);
  const std::vector<float> x = values(dim, block, fmt == KV_FP4_E4M3 ? 2000.0f : 3e4f);
  const uint64_t n = (uint64_t) kRows * dim, rb = kv_row_bytes(fmt, dim);
  float *a = dev(x), *b = dev(x), *c = nullptr;
  uint8_t* p = nullptr;
  CHECK(hipMalloc(&p, kRows * rb) == hipSuccess && hipMalloc(&c, n * 4) == hipSuccess);
  CHECK(hipMemset(p, 0xA5, kRows * rb) == hipSuccess && hipMemset(c, 0xA5, n * 4) == hipSuccess);
  if (fmt == KV_FP8)
    CHECK(ops_fp8_round(a, n, nullptr, 0, nullptr) && ops_fp8_round(b, n, p, dim, nullptr));
  else
    CHECK(ops_fp4_round(a, n, block, fmt == KV_FP4_E4M3, nullptr, 0, nullptr) &&
          ops_fp4_round(b, n, block, fmt == KV_FP4_E4M3, p, dim, nullptr));
  CHECK(ops_kv_unpack(fmt, p, kRows, dim, c, nullptr));
  const std::vector<float> ra = host(a, n), rb2 = host(b, n), rc = host(c, n);
  size_t bad = differ(ra, rb2);
  if (bad) std::printf("  %s: rounding beside the packing: %zu of %llu values differ\n", name, bad, (unsigned long long) n);
  CHECK(!bad);
  bad = differ(ra, rc);
  if (bad) {
    size_t i = 0;
    while (!std::memcmp(&ra[i], &rc[i], 4)) i++;
    std::printf("  %s: unpacked, %zu of %llu values differ; first at %zu (row %zu, kind %zu): %g, rounded %g\n", name,
                bad, (unsigned long long) n, i, i / dim, i / dim % 6, rc[i], ra[i]);
  }
  CHECK(!bad);
  if (fmt == KV_FP8) {  // FP8: a row rounded already rounds to itself, its packing too
    CHECK(ops_fp8_round(a, n, p, dim, nullptr) && ops_kv_unpack(fmt, p, kRows, dim, c, nullptr));
    CHECK(!differ(host(a, n), ra) && !differ(host(c, n), ra));
  }
  // every format: rounded values (another's: the probe's, the oracle's) packed as they are read back as themselves
  CHECK(hipMemset(p, 0xA5, kRows * rb) == hipSuccess && hipMemset(c, 0xA5, n * 4) == hipSuccess);
  CHECK(ops_kv_pack(fmt, a, kRows, dim, p, nullptr) && ops_kv_unpack(fmt, p, kRows, dim, c, nullptr));
  bad = differ(host(c, n), ra);
  if (bad) std::printf("  %s: rounded values packed as they are, %zu values differ\n", name, bad);
  CHECK(!bad);
  CHECK(hipFree(a) == hipSuccess && hipFree(b) == hipSuccess && hipFree(c) == hipSuccess && hipFree(p) == hipSuccess);
  std::printf("  %-12s %3u values a row, %llu bytes (F32 %u): %u rows rounded, packed and read back, the same bits;"
              " rounded rows packed as they are, themselves\n", name, dim, (unsigned long long) rb, dim * 4, kRows);
}

// Exhaustive GPU verification of bitwise rnd::e4m3, rnd::e4m3_code, and rnd::ue8m0_code vs reference frexpf/ldexpf/ilogbf
__global__ void verify_e4m3_exhaustive_kernel(uint32_t start, uint32_t count, uint32_t* errs) {
  const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= count) return;
  const uint32_t mag = start + idx;
  for (int neg = 0; neg < 2; neg++) {
    const uint32_t u = mag | (neg ? 0x80000000u : 0u);
    const float x = __uint_as_float(u);
    // Reference e4m3 (original ldexpf/frexpf/rintf implementation)
    float ref;
    if (mag >= 0x7f800000u) {
      ref = x;
    } else {
      const float a = fabsf(x);
      float q;
      if (a < ldexpf(1.0f, rnd::kFp8MinExp)) {
        const float step = ldexpf(1.0f, rnd::kFp8MinExp - rnd::kFp8Mant);
        q = rintf(a / step) * step;
      } else {
        int e;
        frexpf(a, &e);
        const float step = ldexpf(1.0f, e - 1 - rnd::kFp8Mant);
        q = rintf(a / step) * step;
      }
      ref = copysignf(q, x);
    }
    const float got = rnd::e4m3(x);
    if (__float_as_uint(got) != __float_as_uint(ref)) {
      atomicAdd(errs, 1u);
      return;
    }
    // Check e4m3_code on rounded values in [-448, 448]
    if (mag <= 0x43e00000u) {
      const float a = fabsf(ref);
      const uint32_t sign = __float_as_uint(ref) >> 31 << 7;
      uint32_t ref_c;
      if (a < ldexpf(1.0f, rnd::kFp8MinExp)) {
        ref_c = sign | (uint32_t) (a * ldexpf(1.0f, rnd::kFp8Mant - rnd::kFp8MinExp));
      } else {
        int e;
        const float m = frexpf(a, &e);
        ref_c = sign | (uint32_t) (e - 1 + rnd::kE4m3Bias) << rnd::kFp8Mant |
                (uint32_t) ((m * 2.0f - 1.0f) * (1 << rnd::kFp8Mant));
      }
      if (rnd::e4m3_code(ref) != ref_c) {
        atomicAdd(errs, 1u);
        return;
      }
    }
    // Check ue8m0_code across all bit patterns
    uint32_t ref_u;
    if (!isfinite(x) || x <= 0.0f) {
      ref_u = 0xffu;
    } else {
      const int e = ilogbf(x) + rnd::kUe8m0Bias;
      ref_u = e < 0 ? 0u : e > 0xfe ? 0xfeu : (uint32_t) e;
    }
    if (rnd::ue8m0_code(x) != ref_u) {
      atomicAdd(errs, 1u);
      return;
    }
  }
}

static void verify_fused_fp4() {
  // 1) ops_rms_rope_fp4 vs ops_rms + ops_rope + ops_fp4_round (both ikr: w!=NULL, block=32, dim=128 and lat: w==NULL, block=16, dim=512)
  const uint32_t n_tok = 37, rd = 64;
  std::vector<int32_t> hpos(n_tok);
  for (uint32_t t = 0; t < n_tok; t++) hpos[t] = (int32_t) (t * 7 + 3);
  std::vector<float> hfreq(rd / 2);
  for (uint32_t p = 0; p < rd / 2; p++) hfreq[p] = std::pow(160000.0f, -2.0f * (float) p / (float) rd);
  int32_t* dpos = dev(hpos);
  float* dfreq = dev(hfreq);

  for (int kind = 0; kind < 2; kind++) {
    const uint32_t dim = kind == 0 ? 128 : 512;
    const uint32_t blk = kind == 0 ? 32 : 16;
    const bool e4m3 = kind == 1;
    const KvFmt fmt = e4m3 ? KV_FP4_E4M3 : KV_FP4_POW2;
    const uint64_t rb = kv_row_bytes(fmt, dim);
    std::vector<float> hx((size_t) n_tok * dim), hw(dim);
    for (auto& v : hx) v = uniform() * 3.0f;
    for (auto& v : hw) v = 0.5f + std::fabs(uniform());
    hx[5] = -0.0f;
    hx[dim + 17] = NAN;  // test NaN propagation through fused kernel too
    float *dx_ref = dev(hx), *dx_src = dev(hx), *dw = dev(hw);
    uint8_t *dp_ref = nullptr, *dp_got = nullptr;
    CHECK(hipMalloc(&dp_ref, n_tok * rb) == hipSuccess && hipMalloc(&dp_got, n_tok * rb) == hipSuccess);
    CHECK(hipMemset(dp_ref, 0x5A, n_tok * rb) == hipSuccess && hipMemset(dp_got, 0xA5, n_tok * rb) == hipSuccess);
    if (kind == 0) CHECK(ops_rms(dx_ref, dim, dim, dw, 1e-6f, n_tok, dx_ref, dim, nullptr));
    CHECK(ops_rope(dx_ref, 1, dim, rd, dim, dfreq, dpos, false, n_tok, nullptr));
    CHECK(ops_fp4_round(dx_ref, (uint64_t) n_tok * dim, blk, e4m3, dp_ref, dim, nullptr));
    CHECK(ops_rms_rope_fp4(dx_src, dim, kind == 0 ? dw : nullptr, 1e-6f, rd, dfreq, dpos, blk, e4m3, n_tok, dp_got,
                           nullptr));
    auto r_ref = host(dp_ref, n_tok * rb), r_got = host(dp_got, n_tok * rb);
    CHECK(std::memcmp(r_ref.data(), r_got.data(), r_ref.size()) == 0);
    CHECK(hipFree(dx_ref) == hipSuccess && hipFree(dx_src) == hipSuccess && hipFree(dw) == hipSuccess &&
          hipFree(dp_ref) == hipSuccess && hipFree(dp_got) == hipSuccess);
  }

  // 2) ops_rope_fp4 vs ops_rope + ops_fp4_round (qix: 32 heads x 128 dim, n=1, 7, 32)
  for (uint32_t nt : {1u, 7u, 32u}) {
    const uint32_t nh = 32, ih = 128;
    std::vector<float> hx((size_t) nt * nh * ih);
    for (auto& v : hx) v = uniform() * 2.5f;
    hx[99] = NAN;
    float *dref = dev(hx), *dgot = dev(hx);
    CHECK(ops_rope(dref, nh, ih, rd, nh * ih, dfreq, dpos, false, nt, nullptr));
    CHECK(ops_fp4_round(dref, (uint64_t) nt * nh * ih, 32, false, nullptr, 0, nullptr));
    CHECK(ops_rope_fp4(dgot, nh, ih, rd, dfreq, dpos, nt, nullptr));
    auto href = host(dref, hx.size()), hgot = host(dgot, hx.size());
    for (size_t i = 0; i < href.size(); i++) {
      if (std::isnan(href[i])) CHECK(std::isnan(hgot[i]));
      else CHECK(std::memcmp(&href[i], &hgot[i], 4) == 0);
    }
    CHECK(hipFree(dref) == hipSuccess && hipFree(dgot) == hipSuccess);
  }
  CHECK(hipFree(dpos) == hipSuccess && hipFree(dfreq) == hipSuccess);
  std::printf("  fused FP4 kernels (ops_rms_rope_fp4, ops_rope_fp4): bit-exact vs separate ops\n");
}

// every E4M3 code's three decodes (round.h): e4m3_value_finite never NaN (0x7F/0xFF its normal neighbours' bits,
// +-480 - the sm_89+ hardware cvt makes them NaN, 2026-12-20), e4m3_value NaN exactly there, and ue4m3_value as ggml
// reads an NVFP4 scale (0x7F zero, 0xFF 480)
__global__ void e4m3_codes_kernel(float* fin, float* val, float* ue) {
  const uint32_t c = threadIdx.x;
  fin[c] = rnd::e4m3_value_finite(c);
  val[c] = rnd::e4m3_value(c);
  ue[c] = rnd::ue4m3_value(c);
}
static float e4m3_ref(uint32_t c) {  // the code's value by its definition: sign, exponent bias 7, 3 mantissa bits
  const uint32_t m = c & 7, e = (c >> 3) & 15;
  const float v = e ? std::ldexp(1.0f + m / 8.0f, (int) e - 7) : std::ldexp((float) m, -9);
  return c & 0x80 ? -v : v;
}
static void e4m3_codes() {
  float *fin = nullptr, *val = nullptr, *ue = nullptr;
  CHECK(hipMalloc(&fin, 256 * 4) == hipSuccess && hipMalloc(&val, 256 * 4) == hipSuccess &&
        hipMalloc(&ue, 256 * 4) == hipSuccess);
  e4m3_codes_kernel<<<1, 256>>>(fin, val, ue);
  std::vector<float> f = host(fin, 256), v = host(val, 256), u = host(ue, 256);
  for (uint32_t c = 0; c < 256; c++) {
    const float r = e4m3_ref(c);
    uint32_t fb, rb;
    std::memcpy(&fb, &f[c], 4), std::memcpy(&rb, &r, 4);
    CHECK(fb == rb);  // (bits: -0 kept)
    CHECK((c & 0x7F) == 0x7F ? std::isnan(v[c]) : std::memcmp(&v[c], &r, 4) == 0);
    CHECK(c == 0x7F ? u[c] == 0.0f : u[c] == e4m3_ref(c & 0x7F));
  }
  CHECK(f[0xFF] == -480.0f && u[0xFF] == 480.0f);
  CHECK(hipFree(fin) == hipSuccess && hipFree(val) == hipSuccess && hipFree(ue) == hipSuccess);
  std::printf("  E4M3 decodes: 256 codes, finite never NaN (0xFF scale 480), NaN only at 0x7F/0xFF\n");
}

int main() {
  std::printf("[test_kvfmt_gpu] start\n");
  int ndev = 0;
  if (hipGetDeviceCount(&ndev) != hipSuccess || !ndev) {
    std::printf("[test_kvfmt_gpu] skipped: no GPU\n");
    return 77;
  }
  CHECK(kv_row_bytes(KV_FP8, 512) == 528 && kv_row_bytes(KV_FP4_E4M3, 512) == 288 &&
        kv_row_bytes(KV_FP4_POW2, 128) == 68 && kv_row_bytes(KV_F32, 512) == 2048);
  float* x = nullptr;
  CHECK(hipMalloc(&x, 1024 * 4) == hipSuccess);
  CHECK(!ops_fp8_round(x, 1024, x, 48, nullptr) && !ops_fp4_round(x, 1024, 16, true, x, 40, nullptr) &&
        !ops_kv_unpack(KV_FP4_E4M3, x, 1, 40, x, nullptr) && !ops_kv_unpack(9, x, 1, 512, x, nullptr));
  CHECK(hipFree(x) == hipSuccess);
  std::printf("  refusals: a row not whole blocks, n not whole rows, an unknown format\n");
  e4m3_codes();
  trip("FP8", KV_FP8, 512);
  trip("FP4 E4M3/16", KV_FP4_E4M3, 512);
  trip("FP4 pow2/32", KV_FP4_POW2, 128);
  {  // NaN in FP8 and FP4 rounding must propagate NaN loudly, never silently clamp to finite -448*s / -6*s
    std::vector<float> hx(64, 1.0f);
    hx[5] = NAN;
    hx[37] = NAN;
    float* d8 = dev(hx);
    float* d4 = dev(hx);
    CHECK(ops_fp8_round(d8, 64, nullptr, 0, nullptr) && hipDeviceSynchronize() == hipSuccess);
    CHECK(ops_fp4_round(d4, 64, 16, true, nullptr, 0, nullptr) && hipDeviceSynchronize() == hipSuccess);
    auto r8 = host(d8, 64), r4 = host(d4, 64);
    CHECK(std::isnan(r8[5]) && std::isnan(r8[37]));
    CHECK(std::isnan(r4[5]) && std::isnan(r4[37]));
    CHECK(hipFree(d8) == hipSuccess && hipFree(d4) == hipSuccess);
    std::printf("  NaN propagation: FP8 and FP4 preserve NaN instead of clamping to finite bounds\n");
  }
  {  // Exhaustive verification of bitwise e4m3/e4m3_code/ue8m0_code across all 2^32 finite + inf F32 bit patterns
    uint32_t* derr = nullptr;
    CHECK(hipMalloc(&derr, 4) == hipSuccess && hipMemset(derr, 0, 4) == hipSuccess);
    const uint32_t step = 1u << 26;
    for (uint32_t start = 0; start <= 0x7f800000u; start += step) {
      const uint32_t rem = 0x7f800001u - start;
      const uint32_t cnt = rem < step ? rem : step;
      verify_e4m3_exhaustive_kernel<<<(cnt + 255) / 256, 256>>>(start, cnt, derr);
    }
    CHECK(hipDeviceSynchronize() == hipSuccess);
    uint32_t errs = 0;
    CHECK(hipMemcpy(&errs, derr, 4, hipMemcpyDeviceToHost) == hipSuccess && errs == 0);
    CHECK(hipFree(derr) == hipSuccess);
    std::printf("  exhaustive bitwise E4M3/UE8M0 check: 0 mismatches across all 2^32 finite/inf F32 values\n");
  }
  verify_fused_fp4();
  std::printf("[test_kvfmt_gpu] ok\n");
  return 0;
}
