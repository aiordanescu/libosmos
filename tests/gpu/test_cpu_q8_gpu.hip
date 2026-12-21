// the CPU lane's int8 experts (src/cpu/q8.c) against the GPU's (q8_round, q8_group_tok) on ds1017's experts - an
// IQ1_M, an IQ2_XXS and an IQ2_XS layer's gate and down, experts 7 and 300, 1 to 8 tokens: the rounding's bytes and
// scales and every output the same bits; the CPU's rows split in three, tokens alone, the same bits
#include <hip/hip_runtime.h>

#include <fcntl.h>
#include <unistd.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "test_model.h"

extern "C" {
#include "osmos/cpu/q8.h"
#include "osmos/gpu/mv.h"
#include "osmos/gpu/q8.h"
#include "osmos/model/gguf.h"
#include "osmos/model/qtype.h"
}

#define CHECK(x)                                                                 \
  do {                                                                           \
    if (!(x)) {                                                                  \
      std::fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #x); \
      std::_Exit(1);                                                             \
    }                                                                            \
  } while (0)

constexpr uint32_t kTok = MV_MAX_TOKENS, kBlock = 32;

static uint32_t rng = 1017;
static float uniform() {
  rng = rng * 1664525u + 1013904223u;
  return (float) (rng >> 8) / (float) (1u << 23) - 1.0f;
}

static void check(uint32_t type, uint32_t rows, uint32_t cols, const std::vector<uint8_t>& w, const char* name, int e);

static void expert(const Gguf* g, const char* name, int e) {
  const GgufTensor* t = gguf_tensor(g, name);
  CHECK(t && t->n_dims == 3);
  const uint32_t cols = (uint32_t) t->dims[0], rows = (uint32_t) t->dims[1];
  const uint64_t bytes = t->bytes / t->dims[2];
  std::vector<uint8_t> w(bytes);
  const int fd = open(g->paths[t->file], O_RDONLY);
  CHECK(fd >= 0 && pread(fd, w.data(), bytes, (off_t) (t->offset + (uint64_t) e * bytes)) == (ssize_t) bytes);
  close(fd);
  check(t->type, rows, cols, w, name, e);
}

// a type no model here holds (UD-IQ2_XXS's IQ3_XXS and Q2_K): random blocks, sane f16 scales at the type's places
static void synthetic(uint32_t type, uint32_t rows, uint32_t cols, const char* name) {
  const uint32_t bb = qtype_info(type)->bytes;
  std::vector<uint8_t> w((size_t) rows * (cols / qtype_info(type)->values) * bb);
  for (uint8_t& b : w) b = (uint8_t) (uniform() * 128.0f + 128.0f);
  for (size_t at = 0; at < w.size(); at += bb)
    if (type == QTYPE_MXFP4) {
      /* exercise normal & subnormal E8M0 exponents without NaN/Inf overflow */
      w[at] = (uint8_t) (at == 0 ? 0 : at == bb ? 1 : 112 + (at / bb) % 24);
    } else if (type == QTYPE_IQ1_M) {
      /* keep split 16-bit f16 scale across bytes 48..55 strictly finite (exponent in 0..14) */
      w[at + 55] = (uint8_t) ((w[at + 55] & 0x0Fu) | 0x30u);
    } else
      for (int o : type == QTYPE_Q2_K ? std::vector<int>{80, 82} : std::vector<int>{0}) {
        const _Float16 h = (_Float16) (std::fabs(uniform()) * 0.01f);
        std::memcpy(&w[at + o], &h, 2);
      }
  check(type, rows, cols, w, name, 0);
}

static void check(uint32_t type, uint32_t rows, uint32_t cols, const std::vector<uint8_t>& w, const char* name, int e) {
  const uint32_t nb = cols / kBlock;
  const uint64_t bytes = w.size();
  std::vector<float> x((size_t) kTok * cols), qd((size_t) kTok * nb), gqd(qd.size());
  for (float& v : x) v = uniform() * 3.0f;
  for (uint32_t i = 0; i < kBlock; i++) x[i] = 0.0f, x[cols + kBlock + i] = i == 5 ? -2.5f : 0.0f;
  std::vector<int8_t> q((size_t) kTok * cols), gq(q.size());
  std::vector<float> cpu((size_t) kTok * rows), gpu(cpu.size()), part(cpu.size());
  uint8_t *dw, **dp;
  float *dx, *dd, *dy;
  int8_t* dq;
  int32_t *dcnt, *dxrow;
  CHECK(hipMalloc(&dw, bytes) == hipSuccess && hipMalloc(&dp, sizeof(void*)) == hipSuccess &&
        hipMalloc(&dx, x.size() * 4) == hipSuccess && hipMalloc(&dq, q.size()) == hipSuccess &&
        hipMalloc(&dd, qd.size() * 4) == hipSuccess && hipMalloc(&dy, cpu.size() * 4) == hipSuccess &&
        hipMalloc(&dcnt, 4) == hipSuccess && hipMalloc(&dxrow, 4) == hipSuccess);
  const int32_t zero = 0;
  CHECK(hipMemcpy(dw, w.data(), bytes, hipMemcpyHostToDevice) == hipSuccess &&
        hipMemcpy(dp, &dw, sizeof dw, hipMemcpyHostToDevice) == hipSuccess &&
        hipMemcpy(dx, x.data(), x.size() * 4, hipMemcpyHostToDevice) == hipSuccess &&
        hipMemcpy(dxrow, &zero, 4, hipMemcpyHostToDevice) == hipSuccess);
  // the rounding: the GPU's bytes and scales
  CHECK(q8_round(dx, kTok, cols, cols, dq, dd, nullptr) && hipDeviceSynchronize() == hipSuccess);
  CHECK(hipMemcpy(gq.data(), dq, q.size(), hipMemcpyDeviceToHost) == hipSuccess &&
        hipMemcpy(gqd.data(), dd, qd.size() * 4, hipMemcpyDeviceToHost) == hipSuccess);
  CHECK(cpu_q8_round(x.data(), kTok, cols, cols, q.data(), qd.data()));
  CHECK(std::memcmp(gq.data(), q.data(), q.size()) == 0 && std::memcmp(gqd.data(), qd.data(), qd.size() * 4) == 0);
  // the rows: the CPU at all 8 tokens, the GPU at 1 .. 8 - token t's rows its own either way
  CHECK(cpu_q8_rows(type, w.data(), cols, 0, rows, q.data(), qd.data(), kTok, cpu.data(), rows));
  for (uint32_t n = 1; n <= kTok; n++) {
    const int32_t cnt = (int32_t) n;
    CHECK(hipMemcpy(dcnt, &cnt, 4, hipMemcpyHostToDevice) == hipSuccess);
    CHECK(q8_group_tok(type, (const void* const*) dp, dcnt, dxrow, nullptr, 1, n, rows, cols, dq, dd, dy, rows, nullptr) &&
          hipDeviceSynchronize() == hipSuccess);
    CHECK(hipMemcpy(gpu.data(), dy, (size_t) n * rows * 4, hipMemcpyDeviceToHost) == hipSuccess);
    CHECK(std::memcmp(gpu.data(), cpu.data(), (size_t) n * rows * 4) == 0);
  }
  const uint32_t a = rows / 3 + 5, b = rows - 7;  // the CPU's rows in three uneven parts, each token alone
  for (uint32_t tk = 0; tk < kTok; tk++)
    for (uint32_t r0 : {0u, a, b}) {
      const uint32_t r1 = r0 == 0 ? a : r0 == a ? b : rows;
      CHECK(cpu_q8_rows(type, w.data(), cols, r0, r1, &q[(size_t) tk * cols], &qd[(size_t) tk * nb], 1,
                        &part[(size_t) tk * rows], rows));
    }
  CHECK(std::memcmp(part.data(), cpu.data(), cpu.size() * 4) == 0);
  /* also verify the m == 2 fast path bit-exact against m == kTok / GPU */
  std::vector<float> m2((size_t) 2 * rows);
  CHECK(cpu_q8_rows(type, w.data(), cols, 0, rows, q.data(), qd.data(), 2, m2.data(), rows));
  CHECK(std::memcmp(m2.data(), cpu.data(), (size_t) 2 * rows * 4) == 0);
  CHECK(hipFree(dw) == hipSuccess && hipFree(dp) == hipSuccess && hipFree(dx) == hipSuccess &&
        hipFree(dq) == hipSuccess && hipFree(dd) == hipSuccess && hipFree(dy) == hipSuccess &&
        hipFree(dcnt) == hipSuccess && hipFree(dxrow) == hipSuccess);
  std::printf("  %-28s[%3d] type %2u %4u x %4u: the GPU's bytes and bits at 1 .. %u tokens; rows split the same\n",
              name, e, type, rows, cols, kTok);
}

int main() {
  std::printf("[test_cpu_q8_gpu] start\n");
  char path[512];
  const TestModel which = test_model(path, sizeof path);
  int ndev = 0;
  if (hipGetDeviceCount(&ndev) != hipSuccess || ndev == 0 || !cpu_q8_ready()) {
    std::printf("[test_cpu_q8_gpu] skipped: no GPU or no AVX-512 VNNI\n");
    return 77;
  }
  if (which != TestModel::kNone) {
    char err[OSMOS_ERR] = "";
    Gguf* g = test_open_model(path, which, err);
    CHECK(g);
    for (const char* name : which == TestModel::kUd ? kUdExperts : kGsqExperts)
      for (int e : {7, 300}) expert(g, name, e);
    gguf_destroy(g);
  }
  synthetic(QTYPE_IQ1_M, 512, 4096, "random IQ1_M");
  synthetic(QTYPE_IQ1_M, 512, 768, "random IQ1_M (M5 lat)");
  synthetic(QTYPE_IQ1_S, 512, 4096, "random IQ1_S");
  synthetic(QTYPE_IQ2_XXS, 512, 5120, "random IQ2_XXS (DS4 D)");
  synthetic(QTYPE_IQ2_XXS, 512, 2304, "random IQ2_XXS (DS4 ff)");
  synthetic(QTYPE_IQ2_XS, 512, 5120, "random IQ2_XS (DS4 D)");
  synthetic(QTYPE_IQ2_XS, 512, 2304, "random IQ2_XS (DS4 ff)");
  synthetic(QTYPE_IQ2_S, 512, 5120, "random IQ2_S (DS4 D)");
  synthetic(QTYPE_IQ2_S, 512, 2304, "random IQ2_S (DS4 ff)");
  synthetic(QTYPE_IQ3_XXS, 512, 4096, "random IQ3_XXS");
  synthetic(QTYPE_IQ3_XXS, 512, 2048, "random IQ3_XXS");
  synthetic(QTYPE_IQ3_S, 512, 4096, "random IQ3_S");  // GSQ-RCO's experts
  synthetic(QTYPE_IQ3_S, 512, 2048, "random IQ3_S");
  synthetic(QTYPE_Q2_K, 512, 4096, "random Q2_K");
  synthetic(QTYPE_Q2_K, 512, 2048, "random Q2_K");
  synthetic(QTYPE_MXFP4, 512, 768, "random MXFP4 (M5 lat)");
  synthetic(QTYPE_MXFP4, 512, 4096, "random MXFP4 (M5 ffe)");
  synthetic(QTYPE_MXFP4, 512, 2304, "random MXFP4 (DS4 ff)");
  synthetic(QTYPE_MXFP4, 512, 5120, "random MXFP4 (DS4 D)");
  std::printf("[test_cpu_q8_gpu] ok\n");
  return 0;
}
