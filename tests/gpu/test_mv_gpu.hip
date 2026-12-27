// the decode's matrix-vector products on ds1017's own matrices (an expert's slice as the pool cuts it): within the
// rounding bound of its order against a double-precision sum over the exact weights (quant_dequant, bit for bit
// gguf-py's); a token's y the same bits alone, among 8 or among 77 (schedule invariance) and every run
// (determinism); and the bandwidth, over enough copies of the matrix that the cache holds none (cycled through
// 512 MB). needs a gfx1151 and ~/models/ds1017; skipped (77) without them.
#include <hip/hip_runtime.h>

#include <fcntl.h>
#include <unistd.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <utility>
#include <vector>

#include "test_model.h"

extern "C" {
#include "osmos/gpu/mv.h"
#include "osmos/gpu/quant.h"
#include "osmos/model/gguf.h"
}

#define CHECK(x)                                                                 \
  do {                                                                           \
    if (!(x)) {                                                                  \
      std::fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #x); \
      std::exit(1);                                                              \
    }                                                                            \
  } while (0)

constexpr int kNt = MV_MAX_TOKENS;
constexpr int kWideNt = 77;  // a prompt's many tokens: past MV_MAX_TOKENS, its last tile part full
constexpr uint32_t kCheckRows = 1024;
constexpr uint64_t kCycleBytes = 512ull << 20;
constexpr int kTimed = 50;
constexpr double kU = 1.0 / (1 << 24);  // F32's unit roundoff
constexpr int kWave = 32, kTree = 5;     // mv.hip's lanes and their tree's depth

struct Shape {
  const char* tensor;
  int expert;  // -1: the whole tensor
};

static const Shape kShapes[] = {
  {"blk.0.attn_q_a.weight", -1},     {"blk.0.attn_kv.weight", -1},      {"blk.0.attn_q_b.weight", -1},
  {"blk.0.attn_output_b.weight", -1}, {"blk.0.ffn_gate_inp.weight", -1}, {"blk.0.hc_attn_fn.weight", -1},
  {"blk.0.ffn_gate_shexp.weight", -1}, {"blk.0.ffn_down_shexp.weight", -1}, {"blk.0.ffn_gate_exps.weight", 7},
  {"blk.0.ffn_down_exps.weight", 7}, {"blk.10.ffn_gate_exps.weight", 7}, {"blk.7.ffn_down_exps.weight", 7},
  {"blk.17.ffn_gate_exps.weight", 7}, {"blk.23.ffn_down_exps.weight", 7}, {"output.weight", -1},
};

static const Shape kUdShapes[] = {
  {"blk.0.attn_q_a.weight", -1},      {"blk.0.attn_kv.weight", -1},       {"blk.0.attn_q_b.weight", -1},
  {"blk.0.attn_output_b.weight", -1}, {"blk.0.ffn_gate_inp.weight", -1},  {"blk.0.hc_attn_fn.weight", -1},
  {"blk.0.ffn_gate_shexp.weight", -1}, {"blk.27.ffn_down_shexp.weight", -1}, {"blk.0.ffn_gate_exps.weight", 7},
  {"blk.0.ffn_down_exps.weight", 7},  {"blk.20.ffn_gate_exps.weight", 7}, {"blk.5.ffn_down_exps.weight", 7},
  {"blk.38.ffn_gate_exps.weight", 7}, {"blk.30.ffn_down_exps.weight", 7}, {"blk.20.ffn_down_exps.weight", 7},
  {"blk.29.ffn_down_exps.weight", 7}, {"output.weight", -1},
};

// Qwen3.8-Flash-Next's (UD-IQ3_XXS): an expert of each of its types (IQ3_XXS, IQ4_XS, Q2_0, IQ4_NL, IQ2_S) and the
// matrices a token reads (Q8_0, Q6_K, F32, BF16; the hyper-connections' 320-wide rank among them)
constexpr const char* kQwen = "%s/Models/qwen38/UD-IQ3_XXS/Qwen3.8-Flash-Next-UD-IQ3_XXS-00001-of-00004.gguf";
static const Shape kQwenShapes[] = {
  {"blk.14.ffn_gate_exps.weight", 7}, {"blk.47.ffn_gate_exps.weight", 7}, {"blk.8.ffn_down_exps.weight", 7},
  {"blk.0.ffn_down_exps.weight", 7},  {"blk.0.ffn_gate_exps.weight", 7},  {"blk.0.attn_qkv.weight", -1},
  {"blk.3.attn_q.weight", -1},        {"blk.0.ffn_gate_inp.weight", -1},  {"blk.3.indexer.q_proj.weight", -1},
  {"blk.0.hc_attn_down.weight", -1},  {"blk.0.hc_attn_up.weight", -1},    {"blk.0.ssm_alpha.weight", -1},
  {"output.weight", -1},
};

// Qwen4-35B-A3B's GSQ-RCO IQ3_XXS (ISTA-DASLab): an expert of each of its routed types - IQ3_S (gate / up, down),
// IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS - its first shard alone (gguf_header: the second is the n-gram table)
constexpr const char* kQwen4Gsq = "%s/Models/qwen4/GSQ-RCO/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf";
static const Shape kQwen4GsqShapes[] = {
  {"blk.7.ffn_gate_exps.weight", 7},   {"blk.39.ffn_up_exps.weight", 200}, {"blk.0.ffn_down_exps.weight", 7},
  {"blk.39.ffn_down_exps.weight", 255}, {"blk.1.ffn_gate_exps.weight", 7},  {"blk.0.ffn_gate_exps.weight", 7},
  {"blk.2.ffn_down_exps.weight", 7},   {"blk.3.ffn_gate_exps.weight", 7},  {"blk.8.ffn_down_exps.weight", 7},
};

// Qwen3.8-Flash-Next's UD-Q4_K_XL: its expert types (Q4_K gate / up, Q5_1 down; a few layers' gate Q5_K)
constexpr const char* kQwenQ4 = "%s/Models/qwen38/q4kxl-dl/UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf";
static const Shape kQwenQ4Shapes[] = {
  {"blk.0.ffn_gate_exps.weight", 7}, {"blk.30.ffn_gate_exps.weight", 300}, {"blk.47.ffn_up_exps.weight", 11},
  {"blk.0.ffn_down_exps.weight", 7}, {"blk.0.ffn_down_exps.weight", 300}, {"blk.2.ffn_gate_exps.weight", 7},
};

// Inkling-2-Small's reference (the original weights: /mnt/data/ink2/tools/ink2_ref_gguf.py), a shard alone: the first
// its dense matrices (BF16) and the NVFP4 experts of layers 0-4, the last the MXFP8 experts of 46-47 - each block's
// values (a tensor's own scale is its role's, not the matvec's)
constexpr const char* kInk1 = "%s/Models/inkling2/ref/ink2-ref-00001-of-00009.gguf";
static const Shape kInk1Shapes[] = {
  {"blk.0.ffn_gate_exps.weight", 7}, {"blk.0.ffn_down_exps.weight", 7}, {"blk.4.ffn_up_exps.weight", 300},
  {"blk.5.attn_q.weight", -1},       {"blk.0.attn_gate.weight", -1},    {"output.weight", -1},
};
constexpr const char* kInk9 = "%s/Models/inkling2/ref/ink2-ref-00009-of-00009.gguf";
static const Shape kInk9Shapes[] = {{"blk.46.ffn_gate_exps.weight", 7}, {"blk.47.ffn_down_exps.weight", 300}};

// osmos1.7b (LFM3-1.7B on the Q4_0 grid): every matrix Q4_0 - the FFN's, the convolution's, attention's (its gate 16
// rows) - and the BF16 tied head
constexpr const char* kVibes = "%s/Models/osmos1.7b/osmos1.7b-Q4_0.gguf";
constexpr const char* kVibesQat = "%s/Models/osmos1.7b/v-r20/osmos1.7b-Q4_0-QAT.gguf";
static const Shape kVibesShapes[] = {
  {"blk.0.ffn_gate.weight", -1},       {"blk.0.ffn_down.weight", -1}, {"blk.0.shortconv.in_proj.weight", -1},
  {"blk.0.shortconv.out_proj.weight", -1}, {"blk.2.attn_q.weight", -1},  {"blk.2.attn_k.weight", -1},
  {"blk.2.attn_gate.weight", -1},      {"blk.23.ffn_up.weight", -1},  {"token_embd.weight", -1},
};

static uint32_t rng = 1017;
static int tok_shapes = 0;
static float uniform() {
  rng = rng * 1664525u + 1013904223u;
  return (float) ((rng >> 8) * (1.0 / (1 << 24)) * 2.0 - 1.0);
}

// FNV-1a over y's bytes: a kernel's change that keeps every bit keeps this
static uint64_t fnv(const std::vector<float>& v) {
  uint64_t h = 1469598103934665603ull;
  const uint8_t* p = (const uint8_t*) v.data();
  for (size_t i = 0; i < v.size() * 4; i++) h = (h ^ p[i]) * 1099511628211ull;
  return h;
}

static void run(uint32_t type, const void* w, uint32_t rows, uint32_t cols, const float* x, uint32_t nt, float* y) {
  CHECK(mv_run(type, w, rows, cols, x, nt, y, nullptr));
}

static void shape(const Gguf* g, const Shape& s) {
  const GgufTensor* t = gguf_tensor(g, s.tensor);
  CHECK(t);
  const uint32_t cols = (uint32_t) t->dims[0], rows = (uint32_t) t->dims[1];
  const uint64_t bytes = s.expert < 0 ? t->bytes : t->bytes / t->dims[2];
  const uint64_t at = t->offset + (s.expert < 0 ? 0 : (uint64_t) s.expert * bytes);
  std::vector<uint8_t> host(bytes);
  const int fd = open(g->paths[t->file], O_RDONLY);
  CHECK(fd >= 0 && pread(fd, host.data(), bytes, (off_t) at) == (ssize_t) bytes);
  close(fd);

  const int copies = (int) (bytes >= kCycleBytes ? 1 : kCycleBytes / bytes);
  uint8_t* w = nullptr;
  CHECK(hipMalloc(&w, bytes * copies) == hipSuccess);
  for (int i = 0; i < copies; i++)
    CHECK(hipMemcpy(w + i * bytes, host.data(), bytes, hipMemcpyHostToDevice) == hipSuccess);
  std::vector<float> xh((size_t) kNt * cols);
  for (float& v : xh) v = uniform();
  float *x = nullptr, *y = nullptr, *y1 = nullptr;
  CHECK(hipMalloc(&x, xh.size() * 4) == hipSuccess && hipMalloc(&y, (size_t) kNt * rows * 4) == hipSuccess);
  CHECK(hipMalloc(&y1, (size_t) rows * 4) == hipSuccess);
  CHECK(hipMemcpy(x, xh.data(), xh.size() * 4, hipMemcpyHostToDevice) == hipSuccess);

  // 8 tokens, twice; then each alone: all the same bits
  std::vector<float> a((size_t) kNt * rows), b(a.size()), one(rows);
  run(t->type, w, rows, cols, x, kNt, y);
  CHECK(hipMemcpy(a.data(), y, a.size() * 4, hipMemcpyDeviceToHost) == hipSuccess);
  CHECK(hipMemset(y, 0x7F, a.size() * 4) == hipSuccess);
  run(t->type, w, rows, cols, x, kNt, y);
  CHECK(hipMemcpy(b.data(), y, b.size() * 4, hipMemcpyDeviceToHost) == hipSuccess);
  CHECK(std::memcmp(a.data(), b.data(), a.size() * 4) == 0);
  for (int k = 0; k < kNt; k++) {
    run(t->type, w, rows, cols, x + (size_t) k * cols, 1, y1);
    CHECK(hipMemcpy(one.data(), y1, rows * 4, hipMemcpyDeviceToHost) == hipSuccess);
    CHECK(std::memcmp(one.data(), a.data() + (size_t) k * rows, rows * 4) == 0);
  }

  // many tokens at once (mv_strided's wide tiles): each token the bits it takes alone
  std::vector<float> xw((size_t) kWideNt * cols), yw((size_t) kWideNt * rows);
  for (float& v : xw) v = uniform();
  float *xd = nullptr, *yd = nullptr;
  CHECK(hipMalloc(&xd, xw.size() * 4) == hipSuccess && hipMalloc(&yd, yw.size() * 4) == hipSuccess);
  CHECK(hipMemcpy(xd, xw.data(), xw.size() * 4, hipMemcpyHostToDevice) == hipSuccess);
  CHECK(mv_strided(t->type, w, rows, cols, xd, cols, kWideNt, yd, rows, nullptr));
  CHECK(hipMemcpy(yw.data(), yd, yw.size() * 4, hipMemcpyDeviceToHost) == hipSuccess);
  for (int k = 0; k < kWideNt; k++) {
    run(t->type, w, rows, cols, xd + (size_t) k * cols, 1, y1);
    CHECK(hipMemcpy(one.data(), y1, rows * 4, hipMemcpyDeviceToHost) == hipSuccess);
    CHECK(std::memcmp(one.data(), yw.data() + (size_t) k * rows, rows * 4) == 0);
  }
  CHECK(hipFree(xd) == hipSuccess && hipFree(yd) == hipSuccess);

  // matrices each over their own tokens (mv_group_tok): the same matrix as 8 entries of 1 .. 8 tokens (a verify's
  // experts), each row the bits its token takes alone
  if (t->type != 0 && t->type != 30) {  // (the experts' types: Q5_K UD-Q4_K_XL's too, Q6_K Hy4-flash Q4_K_M's down, and Q8_0)
    constexpr int kEntries = 8;
    std::vector<int32_t> cnt(kEntries), xrow(kEntries);
    int rows_n = 0;
    for (int e = 0; e < kEntries; e++) cnt[e] = e + 1, xrow[e] = rows_n, rows_n += e + 1;
    std::vector<float> xt((size_t) (rows_n + kNt) * cols), yt((size_t) rows_n * rows);
    for (float& v : xt) v = uniform();
    float *dx = nullptr, *dy = nullptr;
    int32_t *dc = nullptr, *dr = nullptr;
    const void** dw = nullptr;
    std::vector<const void*> tw(kEntries, w);
    CHECK(hipMalloc(&dx, xt.size() * 4) == hipSuccess && hipMalloc(&dy, yt.size() * 4) == hipSuccess);
    CHECK(hipMalloc(&dc, kEntries * 4) == hipSuccess && hipMalloc(&dr, kEntries * 4) == hipSuccess);
    CHECK(hipMalloc(&dw, kEntries * sizeof(void*)) == hipSuccess);
    CHECK(hipMemcpy(dx, xt.data(), xt.size() * 4, hipMemcpyHostToDevice) == hipSuccess);
    CHECK(hipMemcpy(dc, cnt.data(), kEntries * 4, hipMemcpyHostToDevice) == hipSuccess);
    CHECK(hipMemcpy(dr, xrow.data(), kEntries * 4, hipMemcpyHostToDevice) == hipSuccess);
    CHECK(hipMemcpy(dw, tw.data(), kEntries * sizeof(void*), hipMemcpyHostToDevice) == hipSuccess);
    for (int e = 0; e < kEntries; e++)  // a launch a count, as forward_lane launches them
      CHECK(mv_group_tok(t->type, dw + e, dc + e, dr + e, 1, (uint32_t) cnt[e], rows, cols, dx, cols, dy, rows,
                         nullptr));
    CHECK(hipMemcpy(yt.data(), dy, yt.size() * 4, hipMemcpyDeviceToHost) == hipSuccess);
    for (int r = 0; r < rows_n; r++) {
      run(t->type, w, rows, cols, dx + (size_t) r * cols, 1, y1);
      CHECK(hipMemcpy(one.data(), y1, rows * 4, hipMemcpyDeviceToHost) == hipSuccess);
      CHECK(std::memcmp(one.data(), &yt[(size_t) r * rows], rows * 4) == 0);
    }
    CHECK(hipFree(dx) == hipSuccess && hipFree(dy) == hipSuccess && hipFree(dc) == hipSuccess);
    CHECK(hipFree(dr) == hipSuccess && hipFree(dw) == hipSuccess);
    tok_shapes++;
  }

  // against a double sum over the exact weights, the first rows: |err| <= (terms a lane + tree + 1) u sum |w x|
  const uint32_t n = rows < kCheckRows ? rows : kCheckRows;
  std::vector<float> wf((size_t) n * cols);
  if (t->type == 0) {
    std::memcpy(wf.data(), host.data(), wf.size() * 4);
  } else {
    float* d = nullptr;
    CHECK(hipMalloc(&d, wf.size() * 4) == hipSuccess);
    CHECK(quant_dequant(t->type, w, (uint64_t) n * cols, d, nullptr) && hipDeviceSynchronize() == hipSuccess);
    CHECK(hipMemcpy(wf.data(), d, wf.size() * 4, hipMemcpyDeviceToHost) == hipSuccess);
    CHECK(hipFree(d) == hipSuccess);
  }
  const double depth = (double) ((cols / 8 + kWave - 1) / kWave * 8 + kTree + 1);
  double worst = 0;
  for (int k = 0; k < kNt; k++)
    for (uint32_t r = 0; r < n; r++) {
      double sum = 0, mag = 0;
      for (uint32_t c = 0; c < cols; c++) {
        const double p = (double) wf[(size_t) r * cols + c] * xh[(size_t) k * cols + c];
        sum += p, mag += std::fabs(p);
      }
      const double err = std::fabs(a[(size_t) k * rows + r] - sum), bound = depth * kU * mag;
      CHECK(std::isfinite(a[(size_t) k * rows + r]) && err <= bound);
      if (mag > 0 && err / (kU * mag) > worst) worst = err / (kU * mag);
    }

  // bandwidth: kTimed products, each on the next copy
  hipEvent_t e0, e1;
  CHECK(hipEventCreate(&e0) == hipSuccess && hipEventCreate(&e1) == hipSuccess);
  float ms[2] = {0, 0};
  const uint32_t nts[2] = {1, (uint32_t) kNt};
  for (int m = 0; m < 2; m++) {
    for (int i = 0; i < copies && i < kTimed; i++) run(t->type, w + i * bytes, rows, cols, x, nts[m], y);
    CHECK(hipEventRecord(e0, nullptr) == hipSuccess);
    for (int i = 0; i < kTimed; i++) run(t->type, w + (i % copies) * bytes, rows, cols, x, nts[m], y);
    CHECK(hipEventRecord(e1, nullptr) == hipSuccess && hipEventSynchronize(e1) == hipSuccess);
    CHECK(hipEventElapsedTime(&ms[m], e0, e1) == hipSuccess);
  }
  const double us1 = ms[0] * 1e3 / kTimed, us8 = ms[1] * 1e3 / kTimed;
  char name[80];
  std::snprintf(name, sizeof name, s.expert < 0 ? "%s" : "%s[%d]", s.tensor, s.expert);
  std::printf("  %-31s %6u x %-6u %7.2f MB  err <= %3.1f u|wx| (bound %3.0f)  y %016llx  1 tok %7.1f us %5.1f GB/s"
              "  8 tok %7.1f us %5.1f GB/s\n", name, cols, rows, bytes / 1e6, worst, depth, (unsigned long long) fnv(a),
              us1, bytes / us1 / 1e3, us8, bytes / us8 / 1e3);
  CHECK(hipEventDestroy(e0) == hipSuccess && hipEventDestroy(e1) == hipSuccess);
  CHECK(hipFree(w) == hipSuccess && hipFree(x) == hipSuccess && hipFree(y) == hipSuccess && hipFree(y1) == hipSuccess);
}

// 0.34.2 synthetic wide-tile 0-ULP parity for BF16, MXFP8, and Q8_0 across M=1..77 (covers NW=12/16/20/24/32!)
static void test_wide_synthetic() {
  constexpr uint32_t R = 192u, C = 768u, kMaxM = 77u;
  struct Case { uint32_t type; uint32_t bsz; const char* name; };
  const Case cases[] = {{30u, 64u, "BF16"}, {43u, 33u, "MXFP8"}, {8u, 34u, "Q8_0"}};
  std::vector<float> hx((size_t) kMaxM * C);
  for (float& v : hx) v = uniform();
  float *dx = nullptr, *dy = nullptr, *dy1 = nullptr;
  CHECK(hipMalloc(&dx, hx.size() * 4) == hipSuccess);
  CHECK(hipMalloc(&dy, (size_t) kMaxM * R * 4) == hipSuccess);
  CHECK(hipMalloc(&dy1, (size_t) kMaxM * R * 4) == hipSuccess);
  CHECK(hipMemcpy(dx, hx.data(), hx.size() * 4, hipMemcpyHostToDevice) == hipSuccess);

  for (const Case& cs : cases) {
    const uint64_t nb = (uint64_t) R * (C / 32u);
    std::vector<uint8_t> hw(nb * cs.bsz);
    for (size_t i = 0; i < hw.size(); i++) hw[i] = (uint8_t) ((i * 53u + 17u) ^ (i >> 4));
    if (cs.type == 30u) {
      for (uint64_t i = 0; i < (uint64_t) R * C; i++) {
        uint16_t b = (uint16_t) (((i & 1u) ? 0x8000u : 0u) | (0x3C00u + (i % 512u)));
        std::memcpy(hw.data() + i * 2u, &b, 2);
      }
    } else if (cs.type == 43u) {
      for (uint64_t b = 0; b < nb; b++) {
        uint8_t* p = hw.data() + b * 33u;
        p[0] = (uint8_t) (118u + (b % 9u));
        for (uint32_t j = 1; j < 33u; j++)
          if ((p[j] & 0x7Fu) == 0x7Fu) p[j] &= 0xFEu;
      }
    } else if (cs.type == 8u) {
      for (uint64_t b = 0; b < nb; b++) {
        uint16_t h = (uint16_t) (((b & 1u) ? 0x8000u : 0u) | (0x2400u + (b & 0x03FFu)));
        std::memcpy(hw.data() + b * 34u, &h, 2);
      }
    }
    uint8_t* dw = nullptr;
    CHECK(hipMalloc(&dw, hw.size()) == hipSuccess);
    CHECK(hipMemcpy(dw, hw.data(), hw.size(), hipMemcpyHostToDevice) == hipSuccess);
    for (uint32_t t = 0; t < kMaxM; t++)
      CHECK(mv_strided(cs.type, dw, R, C, dx + (size_t) t * C, C, 1, dy1 + (size_t) t * R, R, nullptr));
    CHECK(hipDeviceSynchronize() == hipSuccess);
    std::vector<float> ref((size_t) kMaxM * R);
    CHECK(hipMemcpy(ref.data(), dy1, ref.size() * 4, hipMemcpyDeviceToHost) == hipSuccess);

    for (uint32_t M : {2u, 4u, 8u, 9u, 12u, 16u, 17u, 20u, 24u, 25u, 32u, 33u, 40u, 48u, 64u, 77u}) {
      CHECK(mv_strided(cs.type, dw, R, C, dx, C, M, dy, R, nullptr));
      CHECK(hipDeviceSynchronize() == hipSuccess);
      std::vector<float> got((size_t) M * R);
      CHECK(hipMemcpy(got.data(), dy, got.size() * 4, hipMemcpyDeviceToHost) == hipSuccess);
      if (std::memcmp(got.data(), ref.data(), got.size() * 4) != 0) {
        std::fprintf(stderr, "0-ULP FAIL mv wide synthetic %s M=%u\n", cs.name, M);
        std::exit(1);
      }
    }
    if (cs.type == 30u) {  // also verify BF16 wide_dbl on non-multiple rows=77 + JointOut at M=37, 77
      constexpr uint32_t kOddR = 77u, kR0 = 29u, kR1 = kOddR - kR0;
      float *dj0 = nullptr, *dj1 = nullptr;
      CHECK(hipMalloc(&dj0, (size_t) kMaxM * kR0 * 4) == hipSuccess &&
            hipMalloc(&dj1, (size_t) kMaxM * kR1 * 4) == hipSuccess);
      const MvOut jo[2] = {{dj0, kR0, kR0}, {dj1, kR1, kR1}};
      for (uint32_t M : {37u, 77u}) {
        CHECK(mv_strided(cs.type, dw, kOddR, C, dx, C, M, dy, kOddR, nullptr));
        CHECK(mv_joint(cs.type, dw, C, dx, C, M, jo, 2u, nullptr));
        CHECK(hipDeviceSynchronize() == hipSuccess);
        std::vector<float> got((size_t) M * kOddR), g0((size_t) M * kR0), g1((size_t) M * kR1);
        CHECK(hipMemcpy(got.data(), dy, got.size() * 4, hipMemcpyDeviceToHost) == hipSuccess &&
              hipMemcpy(g0.data(), dj0, g0.size() * 4, hipMemcpyDeviceToHost) == hipSuccess &&
              hipMemcpy(g1.data(), dj1, g1.size() * 4, hipMemcpyDeviceToHost) == hipSuccess);
        for (uint32_t t = 0; t < M; t++) {
          CHECK(std::memcmp(&got[(size_t) t * kOddR], &ref[(size_t) t * R], kOddR * 4) == 0);
          CHECK(std::memcmp(&g0[(size_t) t * kR0], &ref[(size_t) t * R], kR0 * 4) == 0);
          CHECK(std::memcmp(&g1[(size_t) t * kR1], &ref[(size_t) t * R + kR0], kR1 * 4) == 0);
        }
      }
      CHECK(hipFree(dj0) == hipSuccess && hipFree(dj1) == hipSuccess);
    }
    CHECK(hipFree(dw) == hipSuccess);
  }
  CHECK(hipFree(dx) == hipSuccess && hipFree(dy) == hipSuccess && hipFree(dy1) == hipSuccess);
  std::printf("  synthetic BF16/MXFP8/Q8_0 wide tiles (M=1..77, NW=12/16/20/24/32) 0-ULP == solo\n");
}

// Synthetic 0-ULP parity for CUDA/HIP split_nt, q8_cols128, and narrow/wide MV dispatches (FP8_128, BF16, Q8_0,
// NT=1..8, PlainOut + JointOut, rows=1024/3072/6144, cols=128/1024/4096)
static void test_hy4_int4_mv_synthetic() {
  struct Cfg { uint32_t type; uint32_t rows; uint32_t cols; uint32_t bval; uint32_t bsz; const char* name; };
  const Cfg cfgs[] = {
    {60u, 3072u, 4096u, 128u, 132u, "FP8_128 wide"},
    {60u, 6144u, 1024u, 128u, 132u, "FP8_128 tall"},
    {30u, 3072u, 1536u,  32u,  64u, "BF16 3072x1536"},
    {30u, 1536u, 3072u,  32u,  64u, "BF16 1536x3072"},
    { 8u, 4096u,  128u,  32u,  34u, "Q8_0 cols128"},
    { 8u, 3072u, 4096u,  32u,  34u, "Q8_0 wide"},
    { 8u, 6144u, 1024u,  32u,  34u, "Q8_0 tall"},
  };
  constexpr uint32_t kMaxC = 4096u, kMaxR = 6144u;
  std::vector<float> hx((size_t) kNt * kMaxC);
  for (float& v : hx) v = uniform();
  float *dx = nullptr, *dy = nullptr, *dy1 = nullptr, *dj0 = nullptr, *dj1 = nullptr;
  CHECK(hipMalloc(&dx, hx.size() * 4) == hipSuccess);
  CHECK(hipMalloc(&dy, (size_t) kNt * kMaxR * 4) == hipSuccess);
  CHECK(hipMalloc(&dy1, (size_t) kNt * kMaxR * 4) == hipSuccess);
  CHECK(hipMalloc(&dj0, (size_t) kNt * kMaxR * 4) == hipSuccess);
  CHECK(hipMalloc(&dj1, (size_t) kNt * kMaxR * 4) == hipSuccess);
  CHECK(hipMemcpy(dx, hx.data(), hx.size() * 4, hipMemcpyHostToDevice) == hipSuccess);

  for (const Cfg& c : cfgs) {
    const uint64_t nb = (uint64_t) c.rows * (c.cols / c.bval);
    std::vector<uint8_t> hw(nb * c.bsz);
    for (size_t i = 0; i < hw.size(); i++) hw[i] = (uint8_t) ((i * 73u + 29u) ^ (i >> 5));
    if (c.type == 60u) {
      for (uint64_t b = 0; b < nb; b++) {
        uint8_t* p = hw.data() + b * 132u;
        uint32_t du = ((b & 1u) ? 0x80000000u : 0u) | (0x3B000000u + (uint32_t) ((b & 15u) << 20));
        std::memcpy(p, &du, 4);
        for (uint32_t j = 4; j < 132u; j++)
          if ((p[j] & 0x7Fu) == 0x7Fu) p[j] &= 0xFEu;
      }
    } else if (c.type == 30u) {
      for (uint64_t i = 0; i < (uint64_t) c.rows * c.cols; i++) {
        uint16_t b = (uint16_t) (((i & 1u) ? 0x8000u : 0u) | (0x3B80u + (i % 512u)));
        std::memcpy(hw.data() + i * 2u, &b, 2);
      }
    } else if (c.type == 8u) {
      for (uint64_t b = 0; b < nb; b++) {
        uint16_t h = (uint16_t) (((b & 1u) ? 0x8000u : 0u) | (0x2400u + (b & 0x03FFu)));
        std::memcpy(hw.data() + b * 34u, &h, 2);
      }
    }
    uint8_t* dw = nullptr;
    CHECK(hipMalloc(&dw, hw.size()) == hipSuccess);
    CHECK(hipMemcpy(dw, hw.data(), hw.size(), hipMemcpyHostToDevice) == hipSuccess);
    for (uint32_t t = 0; t < kNt; t++)
      CHECK(mv_strided(c.type, dw, c.rows, c.cols, dx + (size_t) t * c.cols, c.cols, 1,
                       dy1 + (size_t) t * c.rows, c.rows, nullptr));
    CHECK(hipDeviceSynchronize() == hipSuccess);
    std::vector<float> ref((size_t) kNt * c.rows);
    CHECK(hipMemcpy(ref.data(), dy1, ref.size() * 4, hipMemcpyDeviceToHost) == hipSuccess);

    const uint32_t r0 = c.rows / 3u, r1 = c.rows - r0;
    const MvOut jout[2] = {{dj0, r0, r0}, {dj1, r1, r1}};
    for (uint32_t M = 1u; M <= kNt; M++) {
      CHECK(mv_run(c.type, dw, c.rows, c.cols, dx, M, dy, nullptr));
      CHECK(mv_joint(c.type, dw, c.cols, dx, c.cols, M, jout, 2u, nullptr));
      CHECK(hipDeviceSynchronize() == hipSuccess);
      std::vector<float> got((size_t) M * c.rows), g0((size_t) M * r0), g1((size_t) M * r1);
      CHECK(hipMemcpy(got.data(), dy, got.size() * 4, hipMemcpyDeviceToHost) == hipSuccess);
      CHECK(hipMemcpy(g0.data(), dj0, g0.size() * 4, hipMemcpyDeviceToHost) == hipSuccess);
      CHECK(hipMemcpy(g1.data(), dj1, g1.size() * 4, hipMemcpyDeviceToHost) == hipSuccess);
      if (std::memcmp(got.data(), ref.data(), got.size() * 4) != 0) {
        std::fprintf(stderr, "0-ULP FAIL mv synthetic %s M=%u\n", c.name, M);
        std::exit(1);
      }
      for (uint32_t t = 0; t < M; t++) {
        if (std::memcmp(g0.data() + (size_t) t * r0, ref.data() + (size_t) t * c.rows, r0 * 4) != 0 ||
            std::memcmp(g1.data() + (size_t) t * r1, ref.data() + (size_t) t * c.rows + r0, r1 * 4) != 0) {
          std::fprintf(stderr, "0-ULP FAIL mv joint synthetic %s M=%u t=%u\n", c.name, M, t);
          std::exit(1);
        }
      }
    }
    CHECK(hipFree(dw) == hipSuccess);
  }
  CHECK(hipFree(dx) == hipSuccess && hipFree(dy) == hipSuccess && hipFree(dy1) == hipSuccess);
  CHECK(hipFree(dj0) == hipSuccess && hipFree(dj1) == hipSuccess);
  std::printf("  synthetic FP8_128/BF16/Q8_0 (NT=1..8, Plain+Joint, cols128+wide+tall) 0-ULP == solo\n");
}

int main() {
  std::printf("[test_mv_gpu] start\n");
  char path[512];
  const TestModel which = test_model(path, sizeof path);
  const Shape* shapes = which == TestModel::kUd ? kUdShapes : kShapes;
  const size_t n_shapes = which == TestModel::kUd ? sizeof kUdShapes / sizeof kUdShapes[0] : sizeof kShapes / sizeof kShapes[0];
  int ndev = 0;
  if (hipGetDeviceCount(&ndev) != hipSuccess || ndev == 0) {
    std::printf("[test_mv_gpu] skipped: no GPU\n");
    return 77;
  }
  CHECK(!mv_run(99, nullptr, 8, 256, nullptr, 1, nullptr, nullptr));
  CHECK(!mv_run(13, nullptr, 8, 100 * 8, nullptr, 1, nullptr, nullptr));  // 800 is not whole 256-value blocks
  CHECK(!mv_run(8, nullptr, 8, 256, nullptr, 0, nullptr, nullptr) && !mv_run(8, nullptr, 8, 256, nullptr, 9, nullptr,
                                                                                nullptr));
  std::printf("  refusals: unknown type, cols not whole blocks, 0 or 9 tokens\n");
  test_wide_synthetic();
  test_hy4_int4_mv_synthetic();
  char err[OSMOS_ERR] = "";
  Gguf* g = nullptr;
  if (which != TestModel::kNone) {
    g = test_open_model(path, which, err);
    CHECK(g);
    for (size_t i = 0; i < n_shapes; i++) shape(g, shapes[i]);
    gguf_destroy(g);
  } else {
    std::printf("  ds1017 / UD-IQ1_M: not on this machine, its shapes not checked\n");
  }
  char qwen[512];
  std::snprintf(qwen, sizeof qwen, kQwen, std::getenv("HOME") ? std::getenv("HOME") : "");
  if ((g = gguf_create(qwen, err))) {
    std::printf("  Qwen3.8-Flash-Next:\n");
    for (const Shape& s : kQwenShapes) shape(g, s);
    gguf_destroy(g);
  } else {
    std::printf("  Qwen3.8-Flash-Next: not on this machine, its shapes not checked\n");
  }
  std::snprintf(qwen, sizeof qwen, kQwenQ4, std::getenv("HOME") ? std::getenv("HOME") : "");
  if ((g = gguf_create(qwen, err))) {
    std::printf("  Qwen3.8-Flash-Next UD-Q4_K_XL:\n");
    for (const Shape& s : kQwenQ4Shapes) shape(g, s);
    gguf_destroy(g);
  } else {
    std::printf("  Qwen3.8-Flash-Next UD-Q4_K_XL: not on this machine, its shapes not checked\n");
  }
  std::snprintf(qwen, sizeof qwen, kQwen4Gsq, std::getenv("HOME") ? std::getenv("HOME") : "");
  if ((g = gguf_header(qwen, err))) {
    std::printf("  Qwen4-35B-A3B GSQ-RCO IQ3_XXS:\n");
    for (const Shape& s : kQwen4GsqShapes) shape(g, s);
    gguf_destroy(g);
  } else {
    std::printf("  Qwen4-35B-A3B GSQ-RCO IQ3_XXS: not on this machine, its shapes not checked\n");
  }
  std::snprintf(qwen, sizeof qwen, kVibes, std::getenv("HOME") ? std::getenv("HOME") : "");
  if (!(g = gguf_create(qwen, err))) {
    std::snprintf(qwen, sizeof qwen, kVibesQat, std::getenv("HOME") ? std::getenv("HOME") : "");
    g = gguf_create(qwen, err);
  }
  if (g) {
    std::printf("  osmos1.7b (Q4_0):\n");
    for (const Shape& s : kVibesShapes) shape(g, s);
    gguf_destroy(g);
  } else {
    std::printf("  osmos1.7b: not on this machine, its shapes not checked\n");
  }
  for (const auto& m : {std::make_pair(kInk1, std::make_pair(kInk1Shapes, sizeof kInk1Shapes / sizeof *kInk1Shapes)),
                        std::make_pair(kInk9, std::make_pair(kInk9Shapes, sizeof kInk9Shapes / sizeof *kInk9Shapes))}) {
    std::snprintf(qwen, sizeof qwen, m.first, std::getenv("HOME") ? std::getenv("HOME") : "");
    if ((g = gguf_create(qwen, err))) {
      std::printf("  Inkling-2-Small's reference, %s:\n", std::strrchr(qwen, '/') + 1);
      for (size_t i = 0; i < m.second.second; i++) shape(g, m.second.first[i]);
      gguf_destroy(g);
    } else {
      std::printf("  Inkling-2-Small's reference (%s): not on this machine, its shapes not checked\n",
                  std::strrchr(qwen, '/') + 1);
    }
  }
  if (tok_shapes == 0) {
    std::printf("[test_mv_gpu] skipped: no model files on this machine\n");
    return 77;
  }
  std::printf("  every shape: %d tokens at once (the wide tiles) the bits of each alone\n", kWideNt);
  std::printf("  %d shapes: matrices over their own 1 .. 8 tokens (mv_group_tok), each row the bits of its token "
              "alone\n", tok_shapes);
  {  // zero-size refusals: rows == 0 (incl. n_tok > MV_MAX_TOKENS narrow path) and cols == 0 must fail closed
    float* dummy = nullptr;
    CHECK(hipMalloc(&dummy, 256 * 4) == hipSuccess);
    CHECK(!mv_strided(0, dummy, 0, 256, dummy, 256, 16, dummy, 1, nullptr));
    CHECK(!mv_strided(0, dummy, 4, 0, dummy, 256, 1, dummy, 4, nullptr));
    CHECK(!mv_run(0, dummy, 0, 256, dummy, 1, dummy, nullptr));
    CHECK(!mv_run(0, dummy, 4, 0, dummy, 1, dummy, nullptr));
    CHECK(hipFree(dummy) == hipSuccess);
  }
  std::printf("[test_mv_gpu] ok\n");
  return 0;
}
