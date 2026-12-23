// GPU tests for shared ops_project (rank 1..8, arbitrary cols & row strides, 0-ULP batch invariance)
// and OsmosAdapterGpu (upload, ledger accounting, runtime rank/strength/layer overrides).
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

extern "C" {
#include "osmos/gpu/ops.h"
#include "osmos/mem/ledger.h"
#include "osmos/model/adapter.h"
#include "osmos/run/adapter_gpu.h"
}

#define CHECK(x)                                                                 \
  do {                                                                           \
    if (!(x)) {                                                                  \
      std::fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #x); \
      std::exit(1);                                                              \
    }                                                                            \
  } while (0)

static float noise() { return (float) std::rand() / (float) RAND_MAX * 2.0f - 1.0f; }

static std::vector<float> make_ortho(uint32_t rank, uint32_t cols) {
  std::vector<double> tmp((size_t) rank * cols);
  std::vector<float> out((size_t) rank * cols);
  for (uint32_t k = 0; k < rank; k++) {
    for (uint32_t c = 0; c < cols; c++) tmp[(size_t) k * cols + c] = (double) noise();
    for (uint32_t j = 0; j < k; j++) {
      double d = 0.0;
      for (uint32_t c = 0; c < cols; c++) d += tmp[(size_t) j * cols + c] * tmp[(size_t) k * cols + c];
      for (uint32_t c = 0; c < cols; c++) tmp[(size_t) k * cols + c] -= d * tmp[(size_t) j * cols + c];
    }
    double ss = 0.0;
    for (uint32_t c = 0; c < cols; c++) ss += tmp[(size_t) k * cols + c] * tmp[(size_t) k * cols + c];
    const double inv = 1.0 / std::sqrt(ss);
    for (uint32_t c = 0; c < cols; c++) {
      tmp[(size_t) k * cols + c] *= inv;
      out[(size_t) k * cols + c] = (float) tmp[(size_t) k * cols + c];
    }
  }
  return out;
}

static void run_project(std::vector<float>& y, const float* du, float s, uint32_t n, uint32_t cols, uint32_t stride,
                        uint32_t rank) {
  float* dy = nullptr;
  CHECK(hipMalloc(&dy, y.size() * sizeof(float)) == hipSuccess);
  CHECK(hipMemcpy(dy, y.data(), y.size() * sizeof(float), hipMemcpyHostToDevice) == hipSuccess);
  CHECK(ops_project(dy, du, s, n, cols, stride, rank, nullptr) && hipDeviceSynchronize() == hipSuccess);
  CHECK(hipMemcpy(y.data(), dy, y.size() * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess &&
        hipFree(dy) == hipSuccess);
}

static void test_ops_project() {
  std::srand(360);
  // Cover non-multiple-of-256 (137), small (256), large > 7168 (8192), and Engram-like strided (5120 in 25600)
  struct Case {
    uint32_t cols, stride, rank;
    float s;
  };
  const Case cases[] = {
      {137, 137, 1, 1.1f},
      {256, 256, 4, 1.0f},
      {5120, 25600, 1, 2.0f},
      {6656, 6656, 2, 1.1f},
      {8192, 8192, 8, 1.0f},
      {300, 512, 5, 1.5f},
  };
  for (const Case& tc : cases) {
    const uint32_t n = 19;
    std::vector<float> u = make_ortho(tc.rank, tc.cols);
    std::vector<float> y((size_t) n * tc.stride);
    for (float& v : y) v = 8.0f * noise();
    float* du = nullptr;
    CHECK(hipMalloc(&du, u.size() * sizeof(float)) == hipSuccess);
    CHECK(hipMemcpy(du, u.data(), u.size() * sizeof(float), hipMemcpyHostToDevice) == hipSuccess);

    std::vector<float> got = y;
    run_project(got, du, tc.s, n, tc.cols, tc.stride, tc.rank);

    for (uint32_t t = 0; t < n; t++) {
      // Check against f64 host reference and check trailing stride padding untouched
      std::vector<double> dots(tc.rank, 0.0);
      for (uint32_t k = 0; k < tc.rank; k++)
        for (uint32_t c = 0; c < tc.cols; c++) dots[k] += (double) u[(size_t) k * tc.cols + c] * y[(size_t) t * tc.stride + c];
      for (uint32_t c = 0; c < tc.cols; c++) {
        double want = (double) y[(size_t) t * tc.stride + c];
        for (uint32_t k = 0; k < tc.rank; k++) want -= (double) tc.s * dots[k] * (double) u[(size_t) k * tc.cols + c];
        CHECK(std::fabs(want - (double) got[(size_t) t * tc.stride + c]) < 1e-4);
      }
      for (uint32_t c = tc.cols; c < tc.stride; c++)
        CHECK(got[(size_t) t * tc.stride + c] == y[(size_t) t * tc.stride + c]);

      // Exact 0-ULP batch invariance: row t in batch of 19 == row t alone (n=1)
      std::vector<float> one(y.begin() + (size_t) t * tc.stride, y.begin() + (size_t) (t + 1) * tc.stride);
      run_project(one, du, tc.s, 1, tc.cols, tc.stride, tc.rank);
      CHECK(!std::memcmp(one.data(), got.data() + (size_t) t * tc.stride, tc.stride * sizeof(float)));
    }
    // Fail-closed argument checks
    CHECK(!ops_project(nullptr, du, 1.0f, 1, tc.cols, tc.stride, 1, nullptr));
    CHECK(!ops_project(du, nullptr, 1.0f, 1, tc.cols, tc.stride, 1, nullptr));
    CHECK(!ops_project(du, du, NAN, 1, tc.cols, tc.stride, 1, nullptr));
    CHECK(!ops_project(du, du, 1.0f, 1, tc.cols, tc.cols - 1, 1, nullptr));
    CHECK(!ops_project(du, du, 1.0f, 1, tc.cols, tc.stride, 0, nullptr));
    CHECK(!ops_project(du, du, 1.0f, 1, tc.cols, tc.stride, OPS_PROJECT_MAX_RANK + 1, nullptr));
    CHECK(ops_project(du, du, 1.0f, 0, tc.cols, tc.stride, 1, nullptr));
    CHECK(hipFree(du) == hipSuccess);
  }
  std::printf("  ops_project: rank 1..8, non-256/8192/strided, host parity & 0-ULP batch invariance ok\n");
}

static void test_adapter_gpu_ledger_and_overrides() {
  const uint32_t D = 512, L = 4, R = 4;
  std::vector<float> basis = make_ortho(R, D);
  std::vector<int32_t> attn_b(L, 0), ffn_b(L, 0), eng_b(L, 0);
  OsmosAdapter ad{};
  ad.n_embd = (int) D, ad.n_layers = (int) L, ad.rank = R, ad.strength = 1.0f;
  ad.sites = OSMOS_ADAPTER_ATTN | OSMOS_ADAPTER_FFN | OSMOS_ADAPTER_ENGRAM;
  ad.layer_start = 0, ad.layer_end = (int) L, ad.n_blocks = 1, ad.embed_block = -1;
  ad.attn_block = attn_b.data(), ad.ffn_block = ffn_b.data(), ad.engram_block = eng_b.data();
  ad.rows = basis.data();

  OsmosLedger* ledger = ledger_create(16ull << 20, 0);
  CHECK(ledger);
  OsmosAdapterGpu gpu{};
  char err[OSMOS_ERR] = "";
  OsmosAdapterOverride ov{};
  ov.strength = 1.0f, ov.rank = 2, ov.layers = "1:3";
  CHECK(osmos_adapter_gpu_upload(&ad, &ov, ledger, &gpu, err));
  CHECK(gpu.bytes == 2ull * D * sizeof(float));
  CHECK(ledger_taken(ledger) == gpu.bytes);

  // Layer 0 skipped (no-op), layer 1 nulls first 2 directions and leaves directions 2..3 intact
  std::vector<float> y(D);
  for (uint32_t i = 0; i < D; i++)
    y[i] = 2.0f * basis[i] - 3.0f * basis[D + i] + 4.0f * basis[2 * D + i] + 5.0f * basis[3 * D + i];
  float* dy = nullptr;
  CHECK(hipMalloc(&dy, D * sizeof(float)) == hipSuccess);
  CHECK(hipMemcpy(dy, y.data(), D * sizeof(float), hipMemcpyHostToDevice) == hipSuccess);
  CHECK(osmos_adapter_gpu_apply(&gpu, OSMOS_SITE_ATTN, 0, dy, 1, D, nullptr) && hipDeviceSynchronize() == hipSuccess);
  std::vector<float> after0(D);
  CHECK(hipMemcpy(after0.data(), dy, D * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess);
  CHECK(!std::memcmp(after0.data(), y.data(), D * sizeof(float)));

  CHECK(osmos_adapter_gpu_apply(&gpu, OSMOS_SITE_ATTN, 1, dy, 1, D, nullptr) && hipDeviceSynchronize() == hipSuccess);
  std::vector<float> after1(D);
  CHECK(hipMemcpy(after1.data(), dy, D * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess);
  double d0 = 0, d1 = 0, d2 = 0, d3 = 0;
  for (uint32_t i = 0; i < D; i++) {
    d0 += (double) after1[i] * basis[i];
    d1 += (double) after1[i] * basis[D + i];
    d2 += (double) after1[i] * basis[2 * D + i];
    d3 += (double) after1[i] * basis[3 * D + i];
  }
  CHECK(std::fabs(d0) < 1e-4 && std::fabs(d1) < 1e-4 && std::fabs(d2 - 4.0) < 1e-3 && std::fabs(d3 - 5.0) < 1e-3);

  CHECK(hipFree(dy) == hipSuccess);
  osmos_adapter_gpu_free(&gpu, ledger);
  CHECK(ledger_taken(ledger) == 0);
  ledger_destroy(ledger);
  std::printf("  OsmosAdapterGpu: ledger accounting, rank override (2 of 4) & layer range 1:3 ok\n");
}

int main() {
  std::printf("[test_adapter_gpu] start\n");
  int devices = 0;
  if (hipGetDeviceCount(&devices) != hipSuccess || devices == 0) return std::printf("no GPU, skipped\n"), 77;
  test_ops_project();
  test_adapter_gpu_ledger_and_overrides();
  std::printf("[test_adapter_gpu] passed\n");
  return 0;
}
