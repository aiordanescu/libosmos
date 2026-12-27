// the quantized weights' matmul (mm) on ds1017's own matrices: a token's outputs the same bits alone, among 16 and
// among 16 reordered (schedule invariance); within the rounding bound of its order against a double sum over the
// f16 weights and activations it reads; the f16 roundings' own cost against the exact weights and F32 activations;
// and the
// bandwidth at 1, 4 and 16 tokens beside the matvec's at 1 - and Qwen3.8's mixers' (a K split across blocks) where
// its shards are. needs a gfx1151 and ~/models/ds1017; skipped (77) without them.
#include <hip/hip_runtime.h>

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <utility>
#include <vector>

#include "test_model.h"

extern "C" {
#include "osmos/gpu/mm.h"
#include "osmos/gpu/q4x_ops.h"
#include "osmos/gpu/mv.h"
#include "osmos/gpu/ops.h"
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

constexpr int kT = MM_TILE;
constexpr int kBig = MM_MAX_TOKENS;  // a prompt's chunk: a token's bits the same in it
constexpr uint32_t kCheckRows = 512;
constexpr uint64_t kCycleBytes = 512ull << 20;
constexpr int kTimed = 30;
constexpr double kU = 1.0 / (1 << 24);

struct Shape {
  const char* tensor;
  int expert;
};

static const Shape kShapes[] = {
  {"blk.0.attn_q_a.weight", -1},         {"blk.0.attn_q_b.weight", -1},        {"blk.0.attn_output_b.weight", -1},
  {"blk.0.ffn_gate_shexp.weight", -1},   {"blk.0.ffn_down_shexp.weight", -1},  {"blk.0.ffn_gate_exps.weight", 7},
  {"blk.0.ffn_down_exps.weight", 7},     {"blk.10.ffn_gate_exps.weight", 7},   {"blk.17.ffn_gate_exps.weight", 7},
  {"output.weight", -1},
};

static const Shape kUdShapes[] = {
  {"blk.0.attn_q_a.weight", -1},        {"blk.0.attn_q_b.weight", -1},         {"blk.0.attn_output_b.weight", -1},
  {"blk.0.ffn_gate_shexp.weight", -1},  {"blk.27.ffn_down_shexp.weight", -1},  {"blk.0.ffn_gate_exps.weight", 7},
  {"blk.0.ffn_down_exps.weight", 7},    {"blk.20.ffn_gate_exps.weight", 7},    {"blk.38.ffn_gate_exps.weight", 7},
  {"blk.20.ffn_down_exps.weight", 7},   {"output.weight", -1},
};

// Qwen3.8's (when its first shard is here): the mixers' down - Q8_0 320 x 10240, its K split across blocks (mm.hip's
// split_parts) - and up (320 columns: the odd width's shape)
static const Shape kQwenShapes[] = {
    {"blk.0.hc_attn_down.weight", -1}, {"blk.0.hc_attn_up.weight", -1},
    // UD-IQ3_XXS's expert types: IQ3_XXS gate, IQ4_NL / Q2_0 down, IQ4_XS gate
    {"blk.0.ffn_gate_exps.weight", 7}, {"blk.0.ffn_down_exps.weight", 7}, {"blk.8.ffn_down_exps.weight", 7},
    {"blk.47.ffn_gate_exps.weight", 7}, {"blk.14.ffn_gate_exps.weight", 7}};
// DeepSeek UD-IQ2_XXS's expert types UD-IQ1_M lacks: Q2_K and IQ3_XXS downs
constexpr const char* kUdX2 = "%s/Models/ds1017/UD-IQ2_XXS/DeepSeek-V4.1-Flash-1017-UD-IQ2_XXS-00001-of-00006.gguf";
// Hy4-flash's Q8_0 rows short of kShortCols (1,024: q_b, the indexer's q_b; 1,536: the shared expert's down, the
// latent's up): a prompt's on the gemm at their Short shape - its bits the tile's at every count
constexpr const char* kHy4 = "%s/Models/hy4-flash/Hy4-flash-Q3_K-00001-of-00002.gguf";
static const Shape kHy4Shapes[] = {
  {"blk.5.attn_q_b.weight", -1},  {"blk.5.indexer.attn_q_b.weight", -1},  {"blk.5.ffn_down_shexp.weight", -1},
  {"blk.5.ffn_routed_up.weight", -1},
};

static const Shape kUdX2Shapes[] = {{"blk.0.ffn_down_exps.weight", 7}, {"blk.20.ffn_down_exps.weight", 7}};
// the reference's experts as deepseek-ai stores them (tools/convert/ds4_experts_mxfp4.py): MXFP4 gate / up and down,
// its first shard alone (gguf_header: layers 0-4)
constexpr const char* kRef = "%s/Models/ds1017/ref/ds41-experts-mxfp4-00001-of-00009.gguf";
static const Shape kRefShapes[] = {{"blk.0.ffn_gate_exps.weight", 7}, {"blk.0.ffn_down_exps.weight", 7},
                                   {"blk.4.ffn_up_exps.weight", 300}};
constexpr const char* kQwenFirst = "%s/Models/qwen38/UD-IQ3_XXS/Qwen3.8-Flash-Next-UD-IQ3_XXS-00001-of-00004.gguf";
// Qwen4-35B-A3B's GSQ-RCO IQ3_XXS (ISTA-DASLab): an expert of each of its routed types - IQ3_S (gate / up, down),
// IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS - its first shard alone (gguf_header: the second is the n-gram table)
constexpr const char* kQwen4Gsq = "%s/Models/qwen4/GSQ-RCO/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf";
static const Shape kQwen4GsqShapes[] = {
  {"blk.7.ffn_gate_exps.weight", 7},   {"blk.39.ffn_up_exps.weight", 200}, {"blk.0.ffn_down_exps.weight", 7},
  {"blk.39.ffn_down_exps.weight", 255}, {"blk.1.ffn_gate_exps.weight", 7},  {"blk.0.ffn_gate_exps.weight", 7},
  {"blk.2.ffn_down_exps.weight", 7},   {"blk.3.ffn_gate_exps.weight", 7},  {"blk.8.ffn_down_exps.weight", 7},
};
// UD-Q4_K_XL's expert types (Q4_K gate / up, Q5_1 down), from several layers
static const Shape kQwenQ4Shapes[] = {
    {"blk.0.ffn_gate_exps.weight", 7}, {"blk.30.ffn_gate_exps.weight", 300}, {"blk.47.ffn_up_exps.weight", 11},
    {"blk.0.ffn_down_exps.weight", 7}, {"blk.0.ffn_down_exps.weight", 300}, {"blk.2.ffn_gate_exps.weight", 7}};
constexpr const char* kQwenQ4 = "%s/Models/qwen38/q4kxl-dl/UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf";

// Inkling-2-Small's reference (the original weights: /mnt/data/ink2/tools/ink2_ref_gguf.py), a shard alone: the first
// its dense matrices (BF16) and the NVFP4 experts of layers 0-4, the last the MXFP8 experts of 46-47 - each block's
// values (a tensor's own scale is its role's, not the matvec's)
// osmos1.7b (LFM3-1.7B on the Q4_0 grid): a prompt's Q4_0 matrices - the FFN's, the convolution's in, attention's q
constexpr const char* kVibes = "%s/Models/osmos1.7b/osmos1.7b-Q4_0.gguf";
static const Shape kVibesShapes[] = {{"blk.0.ffn_gate.weight", -1}, {"blk.0.ffn_down.weight", -1},
                                     {"blk.0.shortconv.in_proj.weight", -1}, {"blk.2.attn_q.weight", -1}};
constexpr const char* kInk1 = "%s/Models/inkling2/ref/ink2-ref-00001-of-00009.gguf";
static const Shape kInk1Shapes[] = {
  {"blk.0.ffn_gate_exps.weight", 7}, {"blk.0.ffn_down_exps.weight", 7}, {"blk.4.ffn_up_exps.weight", 300},
  {"blk.5.attn_q.weight", -1},       {"blk.0.attn_gate.weight", -1},    {"output.weight", -1},
};
constexpr const char* kInk9 = "%s/Models/inkling2/ref/ink2-ref-00009-of-00009.gguf";
static const Shape kInk9Shapes[] = {{"blk.46.ffn_gate_exps.weight", 7}, {"blk.47.ffn_down_exps.weight", 300}};

static std::vector<float> host_of(const float* d, size_t n) {
  std::vector<float> h(n);
  CHECK(hipMemcpy(h.data(), d, n * 4, hipMemcpyDeviceToHost) == hipSuccess);
  return h;
}
static uint32_t rng = 1017;
static float uniform() {
  rng = rng * 1664525u + 1013904223u;
  return (float) ((rng >> 8) * (1.0 / (1 << 24)) * 2.0 - 1.0);
}

template <class K> static double time_us(K run) {
  hipEvent_t a, b;
  CHECK(hipEventCreate(&a) == hipSuccess && hipEventCreate(&b) == hipSuccess);
  for (int i = 0; i < kTimed; i++) run(i);  // the clocks up before the measure
  CHECK(hipEventRecord(a, nullptr) == hipSuccess);
  for (int i = 0; i < kTimed; i++) run(i);
  CHECK(hipEventRecord(b, nullptr) == hipSuccess && hipEventSynchronize(b) == hipSuccess);
  float ms;
  CHECK(hipEventElapsedTime(&ms, a, b) == hipSuccess);
  return ms * 1e3 / kTimed;
}

static void shape(const Gguf* g, const Shape& s) {
  const GgufTensor* t = gguf_tensor(g, s.tensor);
  CHECK(t && mm_known(t->type));
  const uint32_t cols = (uint32_t) t->dims[0], rows = (uint32_t) t->dims[1];
  const uint64_t bytes = s.expert < 0 ? t->bytes : t->bytes / t->dims[2];
  std::vector<uint8_t> host(bytes);
  const int fd = open(g->paths[t->file], O_RDONLY);
  CHECK(fd >= 0 && pread(fd, host.data(), bytes, (off_t) (t->offset + (s.expert < 0 ? 0 : s.expert * bytes))) ==
                       (ssize_t) bytes);
  close(fd);
  const int copies = (int) (bytes >= kCycleBytes ? 1 : kCycleBytes / bytes);
  uint8_t* w = nullptr;
  CHECK(hipMalloc(&w, bytes * copies) == hipSuccess);
  for (int i = 0; i < copies; i++)
    CHECK(hipMemcpy(w + i * bytes, host.data(), bytes, hipMemcpyHostToDevice) == hipSuccess);
  std::vector<float> xh((size_t) kT * cols), xr((size_t) kT * cols);
  for (float& v : xh) v = uniform();
  for (int tk = 0; tk < kT; tk++)  // reversed: token tk at row kT - 1 - tk
    std::memcpy(&xr[(size_t) (kT - 1 - tk) * cols], &xh[(size_t) tk * cols], cols * 4);
  float *x, *xrv, *y, *y1;
  void* x16;
  int32_t* over;
  CHECK(hipMalloc(&x, xh.size() * 4) == hipSuccess && hipMalloc(&xrv, xh.size() * 4) == hipSuccess);
  CHECK(hipMalloc(&y, (size_t) kT * rows * 4) == hipSuccess && hipMalloc(&y1, (size_t) kT * rows * 4) == hipSuccess);
  CHECK(hipMalloc(&x16, (size_t) kT * cols * 2) == hipSuccess);
  CHECK(hipMalloc(&over, 4) == hipSuccess && hipMemset(over, 0, 4) == hipSuccess);
  CHECK(hipMemcpy(x, xh.data(), xh.size() * 4, hipMemcpyHostToDevice) == hipSuccess);
  CHECK(hipMemcpy(xrv, xr.data(), xr.size() * 4, hipMemcpyHostToDevice) == hipSuccess);

  // 16 at once; reversed; each alone: the same bits
  std::vector<float> a((size_t) kT * rows), r(a.size()), one(rows);
  CHECK(mm_x16(x, cols, kT, cols, x16, over, nullptr) && mm_run(t->type, w, rows, cols, x16, kT, y, rows, nullptr));
  CHECK(hipMemcpy(a.data(), y, a.size() * 4, hipMemcpyDeviceToHost) == hipSuccess);
  CHECK(mm_x16(xrv, cols, kT, cols, x16, over, nullptr) && mm_run(t->type, w, rows, cols, x16, kT, y, rows, nullptr));
  CHECK(hipMemcpy(r.data(), y, r.size() * 4, hipMemcpyDeviceToHost) == hipSuccess);
  for (int tk = 0; tk < kT; tk++) {
    CHECK(std::memcmp(&a[(size_t) tk * rows], &r[(size_t) (kT - 1 - tk) * rows], rows * 4) == 0);
    CHECK(mm_x16(x + (size_t) tk * cols, cols, 1, cols, x16, over, nullptr) &&
          mm_run(t->type, w, rows, cols, x16, 1, y1, rows, nullptr));
    CHECK(hipMemcpy(one.data(), y1, rows * 4, hipMemcpyDeviceToHost) == hipSuccess);
    CHECK(std::memcmp(one.data(), &a[(size_t) tk * rows], rows * 4) == 0);
  }
  {  // kBig tokens, the first kT the same x: those tokens' rows the same bits as among 16 (and token 3 at 200, too)
    std::vector<float> big((size_t) kBig * cols);
    for (size_t i = 0; i < big.size(); i++) big[i] = uniform();
    std::memcpy(big.data(), xh.data(), xh.size() * 4);
    std::memcpy(&big[(size_t) 200 * cols], &xh[(size_t) 3 * cols], cols * 4);
    float *xb, *yb;
    void* x16b;
    CHECK(hipMalloc(&xb, big.size() * 4) == hipSuccess && hipMalloc(&yb, (size_t) kBig * rows * 4) == hipSuccess);
    CHECK(hipMalloc(&x16b, (size_t) kBig * cols * 2) == hipSuccess);
    CHECK(hipMemcpy(xb, big.data(), big.size() * 4, hipMemcpyHostToDevice) == hipSuccess);
    for (int nb : {kBig, 64, 33}) {
      CHECK(mm_x16(xb, cols, (uint32_t) std::max(nb, 201), cols, x16b, over, nullptr));
      CHECK(mm_run(t->type, w, rows, cols, x16b, (uint32_t) std::max(nb, 201), yb, rows, nullptr));
      std::vector<float> yh((size_t) std::max(nb, 201) * rows);
      CHECK(hipMemcpy(yh.data(), yb, yh.size() * 4, hipMemcpyDeviceToHost) == hipSuccess);
      CHECK(std::memcmp(yh.data(), a.data(), (size_t) kT * rows * 4) == 0);
      CHECK(std::memcmp(&yh[(size_t) 200 * rows], &a[(size_t) 3 * rows], rows * 4) == 0);
    }
    if (s.expert >= 0) {  // the experts' launch (mm_group: one matrix, its multi-tile plans - mm.hip's GroupPlan): the
                          // first n tokens' rows mm_run's bits at 1 .. 8 column tiles (1 - 16 tokens: the codebook types'
                          // group_tile_kernel among them), a partial tile and a partial block
      std::vector<float> yr((size_t) 201 * rows);  // x16b and yb: the last pass's 201 tokens, mm_run's
      CHECK(hipMemcpy(yr.data(), yb, yr.size() * 4, hipMemcpyDeviceToHost) == hipSuccess);
      const void** dw;
      int32_t* dc;
      uint32_t *dx, *dy;
      float* yg;
      CHECK(hipMalloc(&dw, sizeof(void*)) == hipSuccess && hipMalloc(&dc, 4) == hipSuccess &&
            hipMalloc(&dx, 4) == hipSuccess && hipMalloc(&dy, 4) == hipSuccess &&
            hipMalloc(&yg, (size_t) 128 * rows * 4) == hipSuccess);
      const void* wp = w;
      const uint32_t zero = 0;
      CHECK(hipMemcpy(dw, &wp, sizeof wp, hipMemcpyHostToDevice) == hipSuccess &&
            hipMemcpy(dx, &zero, 4, hipMemcpyHostToDevice) == hipSuccess &&
            hipMemcpy(dy, &zero, 4, hipMemcpyHostToDevice) == hipSuccess);
      for (int32_t n : {1, 2, 5, 16, 24, 37, 64, 100, 128}) {
        CHECK(hipMemcpy(dc, &n, 4, hipMemcpyHostToDevice) == hipSuccess && hipMemset(yg, 0xff, (size_t) 128 * rows * 4) == hipSuccess);
        CHECK(mm_group(t->type, dw, dc, 1, (uint32_t) n, rows, cols, x16b, dx, cols, yg, dy, rows, nullptr));
        CHECK(host_of(yg, (size_t) n * rows) == std::vector<float>(yr.begin(), yr.begin() + (size_t) n * rows));
        CHECK(hipMemset(yg, 0xff, (size_t) 128 * rows * 4) == hipSuccess);  // xoff NULL: x16 from 0, the same bits
        CHECK(mm_group(t->type, dw, dc, 1, (uint32_t) n, rows, cols, x16b, nullptr, cols, yg, dy, rows, nullptr));
        CHECK(host_of(yg, (size_t) n * rows) == std::vector<float>(yr.begin(), yr.begin() + (size_t) n * rows));
      }
      {  // an entry of no tokens (a caller's table: NULL weights) beside the matrix: never read, the matrix's bits
        const void** dw2;
        int32_t* dc2;
        uint32_t *dx2, *dy2;
        CHECK(hipMalloc(&dw2, 2 * sizeof(void*)) == hipSuccess && hipMalloc(&dc2, 8) == hipSuccess &&
              hipMalloc(&dx2, 8) == hipSuccess && hipMalloc(&dy2, 8) == hipSuccess);
        const void* wp2[2] = {nullptr, w};
        const uint32_t zeros[2] = {0, 0};
        CHECK(hipMemcpy(dw2, wp2, sizeof wp2, hipMemcpyHostToDevice) == hipSuccess &&
              hipMemcpy(dx2, zeros, 8, hipMemcpyHostToDevice) == hipSuccess &&
              hipMemcpy(dy2, zeros, 8, hipMemcpyHostToDevice) == hipSuccess);
        for (int32_t n : {1, 5}) {
          const int32_t c2[2] = {0, n};
          CHECK(hipMemcpy(dc2, c2, 8, hipMemcpyHostToDevice) == hipSuccess &&
                hipMemset(yg, 0xff, (size_t) 128 * rows * 4) == hipSuccess);
          CHECK(mm_group(t->type, dw2, dc2, 2, (uint32_t) n, rows, cols, x16b, dx2, cols, yg, dy2, rows, nullptr));
          CHECK(hipDeviceSynchronize() == hipSuccess);
          CHECK(host_of(yg, (size_t) n * rows) == std::vector<float>(yr.begin(), yr.begin() + (size_t) n * rows));
        }
        CHECK(hipFree(dw2) == hipSuccess && hipFree(dc2) == hipSuccess && hipFree(dx2) == hipSuccess &&
              hipFree(dy2) == hipSuccess);
      }
      CHECK(hipFree(dw) == hipSuccess && hipFree(dc) == hipSuccess && hipFree(dx) == hipSuccess &&
            hipFree(dy) == hipSuccess && hipFree(yg) == hipSuccess);
      std::printf("  %s: mm_group at 1 / 2 / 5 / 16 / 24 / 37 / 64 / 100 / 128 tokens (xoff NULL too), mm_run's bits; an empty NULL "
                  "entry beside it never read\n", s.tensor);
    }
    CHECK(hipFree(xb) == hipSuccess && hipFree(yb) == hipSuccess && hipFree(x16b) == hipSuccess);
  }
  if (rows > 2 * MM_TILE) {  // a pair in one launch (mm_run2): the matrix's first rows - 16 and its last rows - 32,
                            // each mm_run's bits (rows of their own lengths)
    const uint32_t r0 = rows - MM_TILE, r1 = rows - 2 * MM_TILE;
    const uint8_t* w1 = w + bytes / rows * 2 * MM_TILE;
    float* y2;
    CHECK(hipMalloc(&y2, (size_t) kT * r1 * 4) == hipSuccess);
    CHECK(mm_x16(x, cols, kT, cols, x16, over, nullptr) &&
          mm_run2(t->type, w, r0, y, rows, w1, r1, y2, r1, cols, x16, kT, nullptr));
    std::vector<float> p0(a.size()), p1((size_t) kT * r1);
    CHECK(hipMemcpy(p0.data(), y, p0.size() * 4, hipMemcpyDeviceToHost) == hipSuccess);
    CHECK(hipMemcpy(p1.data(), y2, p1.size() * 4, hipMemcpyDeviceToHost) == hipSuccess);
    for (int tk = 0; tk < kT; tk++) {
      CHECK(std::memcmp(&p0[(size_t) tk * rows], &a[(size_t) tk * rows], r0 * 4) == 0);
      CHECK(std::memcmp(&p1[(size_t) tk * r1], &a[(size_t) tk * rows + 2 * MM_TILE], r1 * 4) == 0);
    }
    if (t->type == 8) {  // mm_run_silu: mm_run then q4x_scale_silu's bits, y and the f16 written, at 1, 16 and 64 tokens
      constexpr float kScale = 0.25f;
      float *ys1, *ys2;
      void *xo1, *xo2;
      void* x16w;
      CHECK(hipMalloc(&ys1, (size_t) 64 * rows * 4) == hipSuccess && hipMalloc(&ys2, (size_t) 64 * rows * 4) == hipSuccess);
      CHECK(hipMalloc(&xo1, (size_t) 64 * rows * 2) == hipSuccess && hipMalloc(&xo2, (size_t) 64 * rows * 2) == hipSuccess);
      CHECK(hipMalloc(&x16w, (size_t) 64 * cols * 2) == hipSuccess);
      std::vector<float> xw((size_t) 64 * cols);
      for (float& v : xw) v = uniform();
      float* xd;
      CHECK(hipMalloc(&xd, xw.size() * 4) == hipSuccess &&
            hipMemcpy(xd, xw.data(), xw.size() * 4, hipMemcpyHostToDevice) == hipSuccess);
      for (uint32_t nt : {1u, 16u, 64u}) {
        CHECK(mm_x16(xd, cols, nt, cols, x16w, over, nullptr));
        CHECK(hipMemset(xo1, 0, (size_t) 64 * rows * 2) == hipSuccess && hipMemset(xo2, 0, (size_t) 64 * rows * 2) == hipSuccess);
        CHECK(mm_run_silu(t->type, w, rows, cols, x16w, nt, ys1, rows, kScale, xo1, over, nullptr));
        const Q4xX16 side = {xo2, over, rows, 0};
        CHECK(mm_run(t->type, w, rows, cols, x16w, nt, ys2, rows, nullptr) &&
              q4x_scale_silu(ys2, (uint64_t) nt * rows, kScale, &side, nullptr));
        CHECK(host_of(ys1, (size_t) nt * rows) == host_of(ys2, (size_t) nt * rows));
        std::vector<uint16_t> h1((size_t) 64 * rows), h2(h1.size());
        CHECK(hipMemcpy(h1.data(), xo1, h1.size() * 2, hipMemcpyDeviceToHost) == hipSuccess &&
              hipMemcpy(h2.data(), xo2, h2.size() * 2, hipMemcpyDeviceToHost) == hipSuccess);
        CHECK(h1 == h2);
      }
      CHECK(!mm_run_silu(t->type, w, rows, cols, x16w, 65, ys1, rows, kScale, xo1, over, nullptr));    // past 64
      CHECK(!mm_run_silu(t->type, w, rows, cols, x16w, 1, ys1, rows, kScale, x16w, over, nullptr));    // its own x16
      CHECK(!mm_run_silu(14, w, rows, cols, x16w, 1, ys1, rows, kScale, xo1, over, nullptr));           // no epilogue
      CHECK(hipFree(ys1) == hipSuccess && hipFree(ys2) == hipSuccess && hipFree(xo1) == hipSuccess &&
            hipFree(xo2) == hipSuccess && hipFree(x16w) == hipSuccess && hipFree(xd) == hipSuccess);
      std::printf("  %s: mm_run_silu the bits of mm_run then q4x_scale_silu (y and its f16), 1 / 16 / 64 tokens\n", s.tensor);
    }
    {  // the pair as an mm_batch (each its own x16: the same one here), at 1 and kT tokens: mm_run2's bits
      const MmPart parts[2] = {{w, r0, x16, y, rows}, {w1, r1, x16, y2, r1}};
      CHECK(mm_batch(t->type, cols, parts, 2, kT, nullptr));
      CHECK(host_of(y, (size_t) kT * rows) == p0 && host_of(y2, (size_t) kT * r1) == p1);
    }
    CHECK(!mm_run2(t->type, w, r0, y, rows, nullptr, r1, y2, r1, cols, x16, kT, nullptr));
    CHECK(!mm_run2(t->type, w, r0, y, rows, w1, r1, y2, r1 - 1, cols, x16, kT, nullptr));  // y1's rows too short
    CHECK(hipFree(y2) == hipSuccess);
  }
  double r_us = 0;
  if (t->type == 13) {  // Q5_K repacked (quant_repack_q5k): mm at 1 and 16 tokens and mv at 3, each Q5_K's bits
    const uint64_t rb = QUANT_Q5_KR_BYTES(rows, cols);
    uint8_t* wr = nullptr;
    CHECK(hipMalloc(&wr, rb * copies) == hipSuccess);
    for (int i = 0; i < copies; i++) CHECK(quant_repack_q5k(w + i * bytes, rows, cols, wr + i * rb, nullptr));
    CHECK(!quant_repack_q5k(w, rows + 8, cols, wr, nullptr) && !quant_repack_q5k(w, rows, cols, w, nullptr));
    std::vector<float> got(a.size()), ref(a.size());
    CHECK(mm_x16(x, cols, kT, cols, x16, over, nullptr) &&
          mm_run(QUANT_Q5_KR, wr, rows, cols, x16, kT, y, rows, nullptr));
    CHECK(hipMemcpy(got.data(), y, got.size() * 4, hipMemcpyDeviceToHost) == hipSuccess);
    CHECK(std::memcmp(got.data(), a.data(), a.size() * 4) == 0);
    CHECK(mm_x16(x + 5 * cols, cols, 1, cols, x16, over, nullptr) &&
          mm_run(QUANT_Q5_KR, wr, rows, cols, x16, 1, y1, rows, nullptr));
    CHECK(hipMemcpy(one.data(), y1, rows * 4, hipMemcpyDeviceToHost) == hipSuccess);
    CHECK(std::memcmp(one.data(), &a[(size_t) 5 * rows], rows * 4) == 0);
    {  // a prompt's step on the gemm (past 64 tokens; not at 64): its first 16 tokens' rows the 16's bits
      CHECK(mm_gemm(QUANT_Q5_KR, rows, cols, kBig) && mm_gemm(13, rows, cols, kBig) && !mm_gemm(QUANT_Q5_KR, rows, cols, 64));
      std::vector<float> big((size_t) kBig * cols);
      for (size_t i = 0; i < big.size(); i++) big[i] = uniform();
      std::memcpy(big.data(), xh.data(), xh.size() * 4);
      float *xb, *yb;
      void* x16b;
      CHECK(hipMalloc(&xb, big.size() * 4) == hipSuccess && hipMalloc(&yb, (size_t) kBig * rows * 4) == hipSuccess &&
            hipMalloc(&x16b, (size_t) kBig * cols * 2) == hipSuccess);
      CHECK(hipMemcpy(xb, big.data(), big.size() * 4, hipMemcpyHostToDevice) == hipSuccess);
      CHECK(mm_x16(xb, cols, kBig, cols, x16b, over, nullptr) &&
            mm_run(QUANT_Q5_KR, wr, rows, cols, x16b, kBig, yb, rows, nullptr));
      std::vector<float> yh((size_t) kT * rows);
      CHECK(hipMemcpy(yh.data(), yb, yh.size() * 4, hipMemcpyDeviceToHost) == hipSuccess);
      CHECK(std::memcmp(yh.data(), a.data(), yh.size() * 4) == 0);
      CHECK(hipFree(xb) == hipSuccess && hipFree(yb) == hipSuccess && hipFree(x16b) == hipSuccess);
    }
    CHECK(mv_strided(13, w, rows, cols, x, cols, 3, y, rows, nullptr) &&
          hipMemcpy(ref.data(), y, (size_t) 3 * rows * 4, hipMemcpyDeviceToHost) == hipSuccess);
    CHECK(mv_strided(QUANT_Q5_KR, wr, rows, cols, x, cols, 3, y, rows, nullptr) &&
          hipMemcpy(got.data(), y, (size_t) 3 * rows * 4, hipMemcpyDeviceToHost) == hipSuccess);
    CHECK(std::memcmp(got.data(), ref.data(), (size_t) 3 * rows * 4) == 0);
    void* x16t = nullptr;
    CHECK(hipMalloc(&x16t, (size_t) MM_TILE * cols * 2) == hipSuccess &&
          hipMemset(x16t, 0, (size_t) MM_TILE * cols * 2) == hipSuccess);
    r_us = time_us([&](int i) {
      CHECK(mm_run(QUANT_Q5_KR, wr + (i % copies) * rb, rows, cols, x16t, 1, y1, rows, nullptr));
    });
    CHECK(hipFree(x16t) == hipSuccess && hipFree(wr) == hipSuccess);
  }
  int32_t overflow = 0;
  CHECK(hipMemcpy(&overflow, over, 4, hipMemcpyDeviceToHost) == hipSuccess && overflow == 0);

  // against double over the exact weights: x as f16 (what mm reads; the bound), and x as F32 (the f16's cost)
  const uint32_t n = std::min(rows, kCheckRows);
  std::vector<float> wf((size_t) n * cols);
  float* d = nullptr;
  CHECK(hipMalloc(&d, wf.size() * 4) == hipSuccess);
  CHECK(quant_dequant(t->type, w, (uint64_t) n * cols, d, nullptr) && hipDeviceSynchronize() == hipSuccess);
  CHECK(hipMemcpy(wf.data(), d, wf.size() * 4, hipMemcpyDeviceToHost) == hipSuccess && hipFree(d) == hipSuccess);
  const double depth = (double) (cols / 16 + 16 + 4);
  double worst = 0, f16_rms = 0, ref_rms = 0;
  for (int tk = 0; tk < kT; tk++)
    for (uint32_t row = 0; row < n; row++) {
      double s16 = 0, s32 = 0, mag = 0;
      for (uint32_t c = 0; c < cols; c++) {
        const double wv = wf[(size_t) row * cols + c], xv = xh[(size_t) tk * cols + c];
        const double wv16 = (double) (float) (_Float16) wf[(size_t) row * cols + c];
        const double xv16 = (double) (float) (_Float16) xv;
        s16 += wv16 * xv16, s32 += wv * xv, mag += std::fabs(wv16 * xv16);
      }
      const double got = a[(size_t) tk * rows + row], err = std::fabs(got - s16);
      CHECK(std::isfinite(got) && err <= depth * kU * mag);
      if (mag > 0) worst = std::max(worst, err / (kU * mag));
      f16_rms += (got - s32) * (got - s32), ref_rms += s32 * s32;
    }

  // bandwidth: mm at 1, 4, 16 tokens; mv at 1
  const uint32_t ns[4] = {1, 4, (uint32_t) kT, (uint32_t) kBig};
  double us[4];
  void* x16t = nullptr;
  float* yt = nullptr;
  CHECK(hipMalloc(&x16t, (size_t) kBig * cols * 2) == hipSuccess &&
        hipMalloc(&yt, (size_t) kBig * rows * 4) == hipSuccess);
  CHECK(hipMemset(x16t, 0, (size_t) kBig * cols * 2) == hipSuccess);
  for (int k = 3; k >= 0; k--)
    us[k] = time_us([&](int i) {
      CHECK(mm_run(t->type, w + (i % copies) * bytes, rows, cols, x16t, ns[k], yt, rows, nullptr));
    });
  CHECK(hipFree(x16t) == hipSuccess && hipFree(yt) == hipSuccess);
  const double mv_us =
      time_us([&](int i) { CHECK(mv_run(t->type, w + (i % copies) * bytes, rows, cols, x, 1, y, nullptr)); });
  char name[80];
  std::snprintf(name, sizeof name, s.expert < 0 ? "%s" : "%s[%d]", s.tensor, s.expert);
  std::printf("  %-31s %5u x %-6u err <= %4.1f u|wx| (bound %4.0f), f16 %.1e rms | GB/s: mv 1 %5.1f, mm 1 %5.1f, "
              "4 %5.1f, 16 %5.1f (%.1f tokens a mv pass), 256 %5.1f (%.0f)", name, cols, rows, worst, depth,
              std::sqrt(f16_rms / ref_rms), bytes / mv_us / 1e3, bytes / us[0] / 1e3, bytes / us[1] / 1e3,
              bytes / us[2] / 1e3, kT * mv_us / us[2], bytes / us[3] / 1e3, kBig * mv_us / us[3]);
  if (r_us > 0) std::printf("; repacked mm 1 %5.1f (its bits Q5_K's)", bytes / r_us / 1e3);
  std::printf("\n");
  CHECK(hipFree(w) == hipSuccess && hipFree(x) == hipSuccess && hipFree(xrv) == hipSuccess);
  CHECK(hipFree(y) == hipSuccess && hipFree(y1) == hipSuccess);
  CHECK(hipFree(x16) == hipSuccess && hipFree(over) == hipSuccess);
}

// mm_x16_attn against the three calls it stands for (ops_rope's inverse, ops_fp8_round, mm_x16) on the attention's
// output shape: every f16 the same bits, the padding rows too. a block's values spread over 2^-12 .. 2^4 so its FP8
// scales differ, positions to 8K so the angles are large
static void attn_x16() {
  constexpr uint32_t kHeads = 64, kHd = 512, kRd = 64, kN = 37, kCols = kHeads * kHd;
  const uint32_t rows = (kN + MM_TILE - 1) / MM_TILE * MM_TILE;
  std::vector<float> xh((size_t) kN * kCols), fh(kRd / 2);
  for (float& v : xh) v = uniform() * std::ldexp(1.0f, (int) ((uniform() + 1) * 8) - 12);
  for (uint32_t i = 0; i < kRd / 2; i++) fh[i] = (float) std::pow(10000.0, -2.0 * i / kRd);
  std::vector<int32_t> ph(kN);
  for (uint32_t i = 0; i < kN; i++) ph[i] = (int32_t) (i * 223);
  float *x = nullptr, *fr = nullptr;
  int32_t *pos = nullptr, *ovf = nullptr;
  void *a = nullptr, *b = nullptr;
  const size_t xb = xh.size() * 4, hb = (size_t) rows * kCols * 2;
  CHECK(hipMalloc(&x, xb) == hipSuccess && hipMalloc(&fr, fh.size() * 4) == hipSuccess);
  CHECK(hipMalloc(&pos, kN * 4) == hipSuccess && hipMalloc(&ovf, 4) == hipSuccess);
  CHECK(hipMalloc(&a, hb) == hipSuccess && hipMalloc(&b, hb) == hipSuccess);
  CHECK(hipMemcpy(fr, fh.data(), fh.size() * 4, hipMemcpyHostToDevice) == hipSuccess);
  CHECK(hipMemcpy(pos, ph.data(), kN * 4, hipMemcpyHostToDevice) == hipSuccess && hipMemset(ovf, 0, 4) == hipSuccess);
  CHECK(hipMemset(a, 0x55, hb) == hipSuccess && hipMemset(b, 0x33, hb) == hipSuccess);
  CHECK(hipMemcpy(x, xh.data(), xb, hipMemcpyHostToDevice) == hipSuccess);
  CHECK(mm_x16_attn(x, kCols, kN, kCols, kHd, kRd, fr, pos, a, ovf, nullptr));
  CHECK(ops_rope(x, kHeads, kHd, kRd, kCols, fr, pos, true, kN, nullptr) &&
        ops_fp8_round(x, (uint64_t) kN * kCols, nullptr, 0, nullptr) && mm_x16(x, kCols, kN, kCols, b, ovf, nullptr));
  std::vector<uint8_t> ha(hb), hbv(hb);
  int32_t o = 1;
  CHECK(hipMemcpy(ha.data(), a, hb, hipMemcpyDeviceToHost) == hipSuccess);
  CHECK(hipMemcpy(hbv.data(), b, hb, hipMemcpyDeviceToHost) == hipSuccess);
  CHECK(hipMemcpy(&o, ovf, 4, hipMemcpyDeviceToHost) == hipSuccess && o == 0);
  CHECK(std::memcmp(ha.data(), hbv.data(), hb) == 0);
  CHECK(!mm_x16_attn(x, kCols, kN, kCols, kHd, kRd + 2, fr, pos, a, ovf, nullptr));  // the rope's part mid-block
  CHECK(hipFree(x) == hipSuccess && hipFree(fr) == hipSuccess && hipFree(pos) == hipSuccess);
  CHECK(hipFree(ovf) == hipSuccess && hipFree(a) == hipSuccess && hipFree(b) == hipSuccess);
  std::printf("  the attention's output to f16 (rope back, FP8, f16 at once): %u tokens x %u, the bits of the three"
              " calls\n", kN, kCols);
}

// BF16 (Inkling-2-Mini's dense weights: mm by name, not mm_known's table): at its columns (64: the short slab; 2,304
// and 4,608: 9 waves; 3,072: 8), a token's row the same bits at 1, 16, 65 and 2,048 tokens (the tile's and the
// gemm's), and within its order's rounding of a double sum over the f16 values it reads (a bf16 weight's f16, x's)
static void bf16_case() {
  constexpr uint32_t kRows = 64;
  const uint32_t counts[] = {1, 16, 65, (uint32_t) kBig};
  for (uint32_t cols : {64u, 256u, 512u, 2048u, 2304u, 3072u, 4096u, 4608u, 8192u}) {
    std::vector<uint16_t> wh((size_t) kRows * cols);
    for (auto& v : wh) {  // a bf16 of a value 2^-12 .. 2^-2, either sign; some below f16's normal range
      const float f = uniform() * std::ldexp(1.0f, (int) ((uniform() + 1) * 5) - 12) * (uniform() > 0.98f ? 1e-4f : 1.0f);
      uint32_t u;
      std::memcpy(&u, &f, 4);
      v = (uint16_t) (u >> 16);
    }
    std::vector<float> xh((size_t) kBig * cols);
    for (float& v : xh) v = uniform();
    void *w = nullptr, *x16 = nullptr;
    float *x = nullptr, *y = nullptr;
    int32_t* ovf = nullptr;
    CHECK(hipMalloc(&w, wh.size() * 2) == hipSuccess && hipMalloc(&x, xh.size() * 4) == hipSuccess &&
          hipMalloc(&y, (size_t) kBig * kRows * 4) == hipSuccess && hipMalloc(&x16, (size_t) kBig * cols * 2) == hipSuccess &&
          hipMalloc(&ovf, 4) == hipSuccess);
    CHECK(hipMemcpy(w, wh.data(), wh.size() * 2, hipMemcpyHostToDevice) == hipSuccess &&
          hipMemcpy(x, xh.data(), xh.size() * 4, hipMemcpyHostToDevice) == hipSuccess && hipMemset(ovf, 0, 4) == hipSuccess);
    std::vector<float> first;  // token 0's row at 1 token; token 13's at 16
    std::vector<float> t13;
    double worst = 0;
    for (uint32_t n : counts) {
      CHECK(mm_tokens(30, w, kRows, y, kRows, nullptr, 0, nullptr, 0, cols, x, cols, n, x16, ovf, false, nullptr));
      std::vector<float> yh((size_t) n * kRows);
      CHECK(hipMemcpy(yh.data(), y, yh.size() * 4, hipMemcpyDeviceToHost) == hipSuccess);
      if (n == 1) first.assign(yh.begin(), yh.begin() + kRows);
      else CHECK(std::memcmp(first.data(), yh.data(), kRows * 4) == 0);
      if (n == 16) t13.assign(yh.begin() + 13 * kRows, yh.begin() + 14 * kRows);
      else if (n > 16) CHECK(std::memcmp(t13.data(), yh.data() + 13 * kRows, kRows * 4) == 0);
      if (n == kBig)
        for (uint32_t t : {0u, 13u, 1000u, (uint32_t) kBig - 1})
          for (uint32_t r = 0; r < kRows; r++) {
            double ref = 0, mag = 0;
            for (uint32_t c = 0; c < cols; c++) {
              uint32_t u = (uint32_t) wh[(size_t) r * cols + c] << 16;
              float wf;
              std::memcpy(&wf, &u, 4);
              const double p = (double) (float) (_Float16) wf * (double) (float) (_Float16) xh[(size_t) t * cols + c];
              ref += p, mag += std::fabs(p);
            }
            const double e = std::fabs(yh[(size_t) t * kRows + r] - ref) / (mag * kU);
            worst = std::max(worst, e);
          }
    }
    CHECK(worst <= 2.0 * cols / 16);  // (an F32 sum of cols / 16 WMMA steps: a rounding a step at most)
    {  // mm_run_x16: mm_run then mm_x16 of its y - y and the f16 the same bytes - at 1, 3 and 16 tokens
      float* y2 = nullptr;
      void *xo1 = nullptr, *xo2 = nullptr;
      CHECK(hipMalloc(&y2, (size_t) 16 * kRows * 4) == hipSuccess && hipMalloc(&xo1, (size_t) 16 * kRows * 2) == hipSuccess &&
            hipMalloc(&xo2, (size_t) 16 * kRows * 2) == hipSuccess);
      for (uint32_t n : {1u, 3u, 16u}) {
        CHECK(mm_x16(x, cols, n, cols, x16, ovf, nullptr));
        CHECK(hipMemset(xo1, 0x55, (size_t) 16 * kRows * 2) == hipSuccess && hipMemset(xo2, 0x55, (size_t) 16 * kRows * 2) == hipSuccess);
        CHECK(mm_run_x16(30, w, kRows, cols, x16, n, y2, kRows, xo1, ovf, nullptr));
        CHECK(mm_run(30, w, kRows, cols, x16, n, y, kRows, nullptr) && mm_x16(y, kRows, n, kRows, xo2, ovf, nullptr));
        CHECK(host_of(y2, (size_t) n * kRows) == host_of(y, (size_t) n * kRows));
        std::vector<uint16_t> h1((size_t) 16 * kRows), h2(h1.size());
        CHECK(hipMemcpy(h1.data(), xo1, h1.size() * 2, hipMemcpyDeviceToHost) == hipSuccess &&
              hipMemcpy(h2.data(), xo2, h2.size() * 2, hipMemcpyDeviceToHost) == hipSuccess);
        CHECK(h1 == h2);
      }
      CHECK(!mm_run_x16(30, w, kRows, cols, x16, MM_SILU_MAX_TOKENS + 1, y2, kRows, xo1, ovf, nullptr));  // past its most
      CHECK(!mm_run_x16(30, w, kRows, cols, x16, 1, y2, kRows, x16, ovf, nullptr));                     // its own x16
      CHECK(hipFree(y2) == hipSuccess && hipFree(xo1) == hipSuccess && hipFree(xo2) == hipSuccess);
    }
    if (cols == 256u || cols == 8192u || cols == 2048u) {
      // mm_run_silu (BF16): mm_run then q4x_scale_silu's bits at 1, 16 and 64 tokens
      constexpr float kScale = 0.25f;
      float *ys1 = nullptr, *ys2 = nullptr;
      void *xo1 = nullptr, *xo2 = nullptr;
      CHECK(hipMalloc(&ys1, (size_t) 64 * kRows * 4) == hipSuccess && hipMalloc(&ys2, (size_t) 64 * kRows * 4) == hipSuccess &&
            hipMalloc(&xo1, (size_t) 64 * kRows * 2) == hipSuccess && hipMalloc(&xo2, (size_t) 64 * kRows * 2) == hipSuccess);
      for (uint32_t nt : {1u, 16u, 64u}) {
        CHECK(mm_x16(x, cols, nt, cols, x16, ovf, nullptr));
        CHECK(hipMemset(xo1, 0, (size_t) 64 * kRows * 2) == hipSuccess && hipMemset(xo2, 0, (size_t) 64 * kRows * 2) == hipSuccess);
        CHECK(mm_run_silu(30, w, kRows, cols, x16, nt, ys1, kRows, kScale, xo1, ovf, nullptr));
        const Q4xX16 side = {xo2, ovf, kRows, 0};
        CHECK(mm_run(30, w, kRows, cols, x16, nt, ys2, kRows, nullptr) &&
              q4x_scale_silu(ys2, (uint64_t) nt * kRows, kScale, &side, nullptr));
        CHECK(host_of(ys1, (size_t) nt * kRows) == host_of(ys2, (size_t) nt * kRows));
        std::vector<uint16_t> h1((size_t) 64 * kRows), h2(h1.size());
        CHECK(hipMemcpy(h1.data(), xo1, h1.size() * 2, hipMemcpyDeviceToHost) == hipSuccess &&
              hipMemcpy(h2.data(), xo2, h2.size() * 2, hipMemcpyDeviceToHost) == hipSuccess);
        CHECK(h1 == h2);
      }
      CHECK(hipFree(ys1) == hipSuccess && hipFree(ys2) == hipSuccess && hipFree(xo1) == hipSuccess && hipFree(xo2) == hipSuccess);
      // mm_run_gated_mean (BF16): hc = 4, dim = kRows / 4 = 16, at 1, 16, 64 and 160 tokens (tile + gemm)
      constexpr uint32_t kHc = 4, kDim = kRows / kHc;
      std::vector<float> xnh((size_t) 160 * kRows);
      for (float& v : xnh) v = uniform();
      float *dxn = nullptr, *go1 = nullptr, *go2 = nullptr, *gt = nullptr;
      void *mo1 = nullptr, *mo2 = nullptr;
      CHECK(hipMalloc(&dxn, xnh.size() * 4) == hipSuccess && hipMemcpy(dxn, xnh.data(), xnh.size() * 4, hipMemcpyHostToDevice) == hipSuccess);
      CHECK(hipMalloc(&go1, (size_t) 160 * kDim * 4) == hipSuccess && hipMalloc(&go2, (size_t) 160 * kDim * 4) == hipSuccess &&
            hipMalloc(&gt, (size_t) 160 * kRows * 4) == hipSuccess &&
            hipMalloc(&mo1, (size_t) 160 * kDim * 2) == hipSuccess && hipMalloc(&mo2, (size_t) 160 * kDim * 2) == hipSuccess);
      for (uint32_t nt : {1u, 16u, 64u, 160u}) {
        CHECK(mm_x16(x, cols, nt, cols, x16, ovf, nullptr));
        CHECK(hipMemset(mo1, 0, (size_t) 160 * kDim * 2) == hipSuccess && hipMemset(mo2, 0, (size_t) 160 * kDim * 2) == hipSuccess);
        CHECK(mm_run_gated_mean(30, w, kHc, kDim, cols, x16, nt, dxn, go1, mo1, 0, ovf, nullptr));
        const Q4xX16 side = {mo2, ovf, kDim, 0};
        CHECK(mm_run(30, w, kRows, cols, x16, nt, gt, kRows, nullptr) &&
              q4x_hc_gated_mean(dxn, gt, nt, kHc, kDim, go2, &side, nullptr));
        CHECK(host_of(go1, (size_t) nt * kDim) == host_of(go2, (size_t) nt * kDim));
        std::vector<uint16_t> h1((size_t) 160 * kDim), h2(h1.size());
        CHECK(hipMemcpy(h1.data(), mo1, h1.size() * 2, hipMemcpyDeviceToHost) == hipSuccess &&
              hipMemcpy(h2.data(), mo2, h2.size() * 2, hipMemcpyDeviceToHost) == hipSuccess);
        CHECK(h1 == h2);
      }
      CHECK(hipFree(dxn) == hipSuccess && hipFree(go1) == hipSuccess && hipFree(go2) == hipSuccess &&
            hipFree(gt) == hipSuccess && hipFree(mo1) == hipSuccess && hipFree(mo2) == hipSuccess);
    }
    std::printf("  BF16 %4u columns: a token's row the same bits at 1, 16, 65 and %d tokens; %.1f u|wx| from a double sum; "
                "mm_run_x16 mm_run then mm_x16's bytes\n",
                cols, kBig, worst);
    if (cols == 2048u || cols == 4096u || cols == 8192u) {
      // QUANT_BF16R (in-place and out-of-place quant_repack_bf16r): bit-exact across 1, 16, 65, 256 tokens and
      // mm_batch; also 0-ULP bit-exact to QTYPE_BF16 at 4096/8192 (2048 uses W=8 Tuned + GEMM vs QTYPE_BF16's W=4)
      uint8_t* wr = nullptr;
      float *yr1 = nullptr, *yr2 = nullptr;
      CHECK(hipMalloc(&wr, (size_t) kRows * cols * 2) == hipSuccess &&
            hipMalloc(&yr1, (size_t) 256 * kRows * 4) == hipSuccess &&
            hipMalloc(&yr2, (size_t) 256 * kRows * 4) == hipSuccess);
      CHECK(quant_repack_bf16r(w, kRows, cols, wr, nullptr));  // out-of-place
      std::vector<float> r_tok0;
      for (uint32_t nt : {1u, 16u, 65u, 256u}) {
        CHECK(mm_x16(x, cols, nt, cols, x16, ovf, nullptr));
        CHECK(mm_run(30, w, kRows, cols, x16, nt, yr1, kRows, nullptr));
        CHECK(mm_run(QUANT_BF16R, wr, kRows, cols, x16, nt, yr2, kRows, nullptr));
        const std::vector<float> v1 = host_of(yr1, (size_t) nt * kRows);
        const std::vector<float> v2 = host_of(yr2, (size_t) nt * kRows);
        if (cols == 2048u) {
          // prompt == decode bit-exactness for QUANT_BF16R across tile (1, 16) and GEMM (65, 256)
          std::vector<float> t0(v2.begin(), v2.begin() + kRows);
          if (r_tok0.empty()) r_tok0 = t0;
          else CHECK(t0 == r_tok0);
          for (size_t i = 0; i < v1.size(); i++) CHECK(std::fabs(v1[i] - v2[i]) <= 1e-4f);
        } else {
          CHECK(v1 == v2);
        }
      }
      // in-place repack produces exact same bytes as out-of-place
      uint8_t* wip = nullptr;
      CHECK(hipMalloc(&wip, (size_t) kRows * cols * 2) == hipSuccess &&
            hipMemcpy(wip, w, (size_t) kRows * cols * 2, hipMemcpyDeviceToDevice) == hipSuccess &&
            quant_repack_bf16r(wip, kRows, cols, wip, nullptr));
      std::vector<uint8_t> h1((size_t) kRows * cols * 2), h2(h1.size());
      CHECK(hipMemcpy(h1.data(), wr, h1.size(), hipMemcpyDeviceToHost) == hipSuccess &&
            hipMemcpy(h2.data(), wip, h2.size(), hipMemcpyDeviceToHost) == hipSuccess && h1 == h2);
      // mm_batch with QUANT_BF16R matches mm_run with QUANT_BF16R bit-for-bit
      CHECK(mm_x16(x, cols, 16, cols, x16, ovf, nullptr));
      const MmPart bp[2] = {{wr, kRows, x16, yr2, kRows}, {wip, kRows, x16, yr2 + 16 * kRows, kRows}};
      CHECK(mm_batch(QUANT_BF16R, cols, bp, 2, 16, nullptr));
      CHECK(mm_run(QUANT_BF16R, wr, kRows, cols, x16, 16, yr1, kRows, nullptr));
      const std::vector<float> ref16 = host_of(yr1, (size_t) 16 * kRows);
      CHECK(host_of(yr2, (size_t) 16 * kRows) == ref16 && host_of(yr2 + 16 * kRows, (size_t) 16 * kRows) == ref16);
      // refusals for non-power-of-2 or out-of-range cols / bad rows
      CHECK(!quant_repack_bf16r(w, 15, cols, wr, nullptr) && !quant_repack_bf16r(w, kRows, 1024, wr, nullptr) &&
            !quant_repack_bf16r(w, kRows, 2304, wr, nullptr) && !mm_fits(QUANT_BF16R, kRows, 2304));
      CHECK(hipFree(wr) == hipSuccess && hipFree(wip) == hipSuccess && hipFree(yr1) == hipSuccess &&
            hipFree(yr2) == hipSuccess);
      std::printf("  BF16R %3u columns: in-place & out-of-place repack bit-exact across 1/16/65/256 + mm_batch\n", cols);
    }
    CHECK(hipFree(w) == hipSuccess && hipFree(x) == hipSuccess && hipFree(y) == hipSuccess && hipFree(x16) == hipSuccess &&
          hipFree(ovf) == hipSuccess);
  }
}

// mm_batch (a decode's projections in one launch): three BF16 matrices of different rows, each on its own x16 -
// every part's rows the bits mm_run gives it alone at 1 .. 64 tokens (one launch) and past (each its own: the gemm's)
// at Inkling-2-Mini's widths; a part's rows not whole tiles, no parts or past MM_BATCH_MAX refused
static void batch_case() {
  constexpr uint32_t kParts = 3, kRows[kParts] = {96, 32, 64}, kN = 300;
  for (uint32_t cols : {64u, 2304u, 3072u}) {
    void* w[kParts];
    void* x16[kParts];
    float* y[kParts];
    float* yr;
    int32_t* ovf;
    for (uint32_t p = 0; p < kParts; p++) {
      std::vector<uint16_t> wh((size_t) kRows[p] * cols);
      for (auto& v : wh) {
        const float f = uniform() * 0.25f;
        uint32_t u;
        std::memcpy(&u, &f, 4);
        v = (uint16_t) (u >> 16);
      }
      std::vector<float> xh((size_t) kN * cols);
      for (float& v : xh) v = uniform();
      float* x;
      CHECK(hipMalloc(&w[p], wh.size() * 2) == hipSuccess && hipMalloc(&x, xh.size() * 4) == hipSuccess &&
            hipMalloc(&x16[p], (size_t) kN * cols * 2) == hipSuccess &&
            hipMalloc(&y[p], (size_t) kN * kRows[p] * 4) == hipSuccess);
      CHECK(hipMemcpy(w[p], wh.data(), wh.size() * 2, hipMemcpyHostToDevice) == hipSuccess &&
            hipMemcpy(x, xh.data(), xh.size() * 4, hipMemcpyHostToDevice) == hipSuccess);
      CHECK(hipMalloc(&ovf, 4) == hipSuccess && hipMemset(ovf, 0, 4) == hipSuccess);
      CHECK(mm_x16(x, cols, kN, cols, x16[p], ovf, nullptr));
      CHECK(hipFree(x) == hipSuccess && hipFree(ovf) == hipSuccess);
    }
    CHECK(hipMalloc(&yr, (size_t) kN * 96 * 4) == hipSuccess);
    int checked = 0;
    for (uint32_t n : {1u, 5u, 16u, 33u, 64u, 65u, kN}) {
      MmPart parts[kParts];
      for (uint32_t p = 0; p < kParts; p++) parts[p] = {w[p], kRows[p], x16[p], y[p], kRows[p]};
      CHECK(mm_batch(30, cols, parts, kParts, n, nullptr));
      for (uint32_t p = 0; p < kParts; p++) {
        CHECK(mm_run(30, w[p], kRows[p], cols, x16[p], n, yr, kRows[p], nullptr));
        const std::vector<float> got = host_of(y[p], (size_t) n * kRows[p]), want = host_of(yr, (size_t) n * kRows[p]);
        CHECK(std::memcmp(got.data(), want.data(), got.size() * 4) == 0 ||
              (std::printf("  %u columns, %u tokens: part %u not mm_run's bits\n", cols, n, p), false));
        checked++;
      }
    }
    MmPart bad[MM_BATCH_MAX + 1];
    for (auto& b : bad) b = {w[0], kRows[0], x16[0], y[0], kRows[0]};
    CHECK(!mm_batch(30, cols, bad, 0, 1, nullptr) && !mm_batch(30, cols, bad, MM_BATCH_MAX + 1, 1, nullptr));
    bad[1].rows = 40;  // not whole tiles
    CHECK(!mm_batch(30, cols, bad, 2, 1, nullptr));
    std::printf("  mm_batch BF16 %4u columns: %d parts (3 matrices, 1 .. %u tokens) each mm_run's bits; refusals\n",
                cols, checked, kN);
    for (uint32_t p = 0; p < kParts; p++)
      CHECK(hipFree(w[p]) == hipSuccess && hipFree(x16[p]) == hipSuccess && hipFree(y[p]) == hipSuccess);
    CHECK(hipFree(yr) == hipSuccess);
  }
}

// mm_group_swiglu (Q8_0 fused gate+up+SwiGLU+x16): bit-exact against mm_x16_rows + mm_group(gate) + mm_group(up) +
// ops_swiglu_x16_rows across CT=1,2,4 and group_gemm_swiglu (>64), with and without scale, finite lim & INFINITY,
// zeroed pad rows, and overflow detection.
static void group_swiglu_case() {
  constexpr uint32_t type = 8u, rows = 768u, cols = 2048u, nmat = 3u, n_x = 96u, max_nt = 160u;
  CHECK(mm_group_swiglu_ok(type, rows, cols));
  CHECK(!mm_group_swiglu_ok(type, rows + 8u, cols));  // non-tile rows refused
  const uint64_t bpr = (uint64_t) (cols / 32u) * 34u, mat_b = (uint64_t) rows * bpr;
  std::vector<uint8_t> wh(2u * nmat * mat_b);
  for (size_t i = 0; i < wh.size(); i++) wh[i] = (uint8_t) (i * 53u + 11u);
  for (uint64_t m = 0; m < 2u * nmat; m++)
    for (uint64_t r = 0; r < rows; r++)
      for (uint64_t b = 0; b < cols / 32u; b++) {
        uint8_t* p = wh.data() + m * mat_b + r * bpr + b * 34u;
        uint16_t h = (uint16_t) (((r + b + m) & 1u ? 0x8000u : 0u) | (0x1800u + ((r * 13u + b * 7u + m) & 0x03FFu)));
        std::memcpy(p, &h, 2);  // small finite f16 scales
      }
  std::vector<float> xh((size_t) n_x * cols);
  for (float& v : xh) v = uniform();
  uint8_t* wd = nullptr;
  float *xd = nullptr, *eg = nullptr, *eu = nullptr, *dsc = nullptr;
  void *x16 = nullptr, *xe_in = nullptr, *xe_ref = nullptr, *xe_got = nullptr;
  int32_t *ovf0 = nullptr, *ovf1 = nullptr, *dcnt = nullptr, *dgidx = nullptr, *dhidx = nullptr;
  uint32_t *dxo = nullptr, *dyo = nullptr;
  const void **dwg = nullptr, **dwu = nullptr;
  const uint32_t max_slots = nmat * ((max_nt + MM_TILE - 1u) / MM_TILE * MM_TILE);
  CHECK(hipMalloc(&wd, wh.size()) == hipSuccess && hipMemcpy(wd, wh.data(), wh.size(), hipMemcpyHostToDevice) == hipSuccess);
  CHECK(hipMalloc(&xd, xh.size() * 4) == hipSuccess && hipMemcpy(xd, xh.data(), xh.size() * 4, hipMemcpyHostToDevice) == hipSuccess);
  CHECK(hipMalloc(&x16, (size_t) n_x * cols * 2) == hipSuccess);
  CHECK(hipMalloc(&xe_in, (size_t) max_slots * cols * 2) == hipSuccess);
  CHECK(hipMalloc(&eg, (size_t) nmat * max_nt * rows * 4) == hipSuccess &&
        hipMalloc(&eu, (size_t) nmat * max_nt * rows * 4) == hipSuccess);
  CHECK(hipMalloc(&xe_ref, (size_t) max_slots * rows * 2) == hipSuccess &&
        hipMalloc(&xe_got, (size_t) max_slots * rows * 2) == hipSuccess);
  CHECK(hipMalloc(&dsc, (size_t) nmat * max_nt * 4) == hipSuccess);
  CHECK(hipMalloc(&ovf0, 4) == hipSuccess && hipMalloc(&ovf1, 4) == hipSuccess);
  CHECK(hipMalloc(&dwg, nmat * sizeof(void*)) == hipSuccess && hipMalloc(&dwu, nmat * sizeof(void*)) == hipSuccess);
  CHECK(hipMalloc(&dcnt, nmat * 4) == hipSuccess && hipMalloc(&dxo, nmat * 4) == hipSuccess &&
        hipMalloc(&dyo, nmat * 4) == hipSuccess);
  CHECK(hipMalloc(&dgidx, max_slots * 4) == hipSuccess && hipMalloc(&dhidx, max_slots * 4) == hipSuccess);
  std::vector<const void*> hwg(nmat), hwu(nmat);
  for (uint32_t m = 0; m < nmat; m++) hwg[m] = wd + m * mat_b, hwu[m] = wd + (nmat + m) * mat_b;
  CHECK(hipMemcpy(dwg, hwg.data(), nmat * sizeof(void*), hipMemcpyHostToDevice) == hipSuccess &&
        hipMemcpy(dwu, hwu.data(), nmat * sizeof(void*), hipMemcpyHostToDevice) == hipSuccess);
  CHECK(hipMemset(ovf0, 0, 4) == hipSuccess && mm_x16_whole(xd, cols, n_x, cols, x16, ovf0, nullptr));
  for (uint32_t nt : {1u, 5u, 16u, 23u, 32u, 49u, 64u, 65u, 100u, 128u, 160u}) {
    const uint32_t nt16 = (nt + MM_TILE - 1u) / MM_TILE * MM_TILE;
    const uint32_t slots = nmat * nt16, picks = nmat * nt;
    std::vector<int32_t> hcnt(nmat), hgidx(slots, -1), hhidx(slots, -1);
    std::vector<uint32_t> hxo(nmat), hyo(nmat);
    std::vector<float> hsc(picks);
    uint32_t p = 0;
    for (uint32_t m = 0; m < nmat; m++) {
      // Vary counts slightly across experts (including 0 on m==1 when nt==5 to test empty entry)
      const uint32_t c = (nt == 5u && m == 1u) ? 0u : (m == 2u && nt > 2u ? nt - 1u : nt);
      hcnt[m] = (int32_t) c;
      hxo[m] = m * nt16 * cols, hyo[m] = p * rows;
      for (uint32_t t = 0; t < c; t++) {
        hgidx[m * nt16 + t] = (int32_t) ((m * 17u + t * 7u) % n_x);
        hhidx[m * nt16 + t] = (int32_t) (p + t);
        hsc[p + t] = 0.25f + 0.5f * (float) ((p + t) % 5u);
      }
      p += c;
    }
    CHECK(hipMemcpy(dcnt, hcnt.data(), nmat * 4, hipMemcpyHostToDevice) == hipSuccess &&
          hipMemcpy(dxo, hxo.data(), nmat * 4, hipMemcpyHostToDevice) == hipSuccess &&
          hipMemcpy(dyo, hyo.data(), nmat * 4, hipMemcpyHostToDevice) == hipSuccess &&
          hipMemcpy(dgidx, hgidx.data(), slots * 4, hipMemcpyHostToDevice) == hipSuccess &&
          hipMemcpy(dhidx, hhidx.data(), slots * 4, hipMemcpyHostToDevice) == hipSuccess &&
          hipMemcpy(dsc, hsc.data(), picks * 4, hipMemcpyHostToDevice) == hipSuccess);
    for (int mode = 0; mode < 2; mode++) {
      const float* sc = mode == 0 ? dsc : nullptr;
      const float lim = mode == 0 ? INFINITY : 1.5f;
      CHECK(hipMemset(ovf0, 0, 4) == hipSuccess && hipMemset(ovf1, 0, 4) == hipSuccess);
      CHECK(hipMemset(xe_ref, 0xA5, (size_t) slots * rows * 2) == hipSuccess &&
            hipMemset(xe_got, 0x5A, (size_t) slots * rows * 2) == hipSuccess);
      CHECK(mm_x16_rows(xd, cols, dgidx, slots, cols, xe_in, ovf0, nullptr) &&
            mm_group(type, dwg, dcnt, nmat, nt, rows, cols, xe_in, dxo, cols, eg, dyo, rows, nullptr) &&
            mm_group(type, dwu, dcnt, nmat, nt, rows, cols, xe_in, dxo, cols, eu, dyo, rows, nullptr) &&
            ops_swiglu_x16_rows(eg, eu, rows, lim, sc, dhidx, slots, xe_ref, ovf0, nullptr));
      CHECK(mm_group_swiglu(type, dwg, dwu, dcnt, nmat, nt, rows, cols, x16, dxo, dgidx, sc, dyo, lim, xe_got, ovf1,
                            nullptr));
      CHECK(hipDeviceSynchronize() == hipSuccess);
      int32_t f0 = -1, f1 = -1;
      CHECK(hipMemcpy(&f0, ovf0, 4, hipMemcpyDeviceToHost) == hipSuccess &&
            hipMemcpy(&f1, ovf1, 4, hipMemcpyDeviceToHost) == hipSuccess && f0 == 0 && f1 == 0);
      std::vector<uint16_t> r16((size_t) slots * rows), g16((size_t) slots * rows);
      CHECK(hipMemcpy(r16.data(), xe_ref, r16.size() * 2, hipMemcpyDeviceToHost) == hipSuccess &&
            hipMemcpy(g16.data(), xe_got, g16.size() * 2, hipMemcpyDeviceToHost) == hipSuccess);
      for (uint32_t m = 0; m < nmat; m++) {
        if (!hcnt[m]) continue;  // empty expert's slots untouched (same as mm_group)
        const uint32_t mt16 = ((uint32_t) hcnt[m] + MM_TILE - 1u) / MM_TILE * MM_TILE;
        const size_t off = (size_t) m * nt16 * rows, len = (size_t) mt16 * rows;
        CHECK(std::memcmp(r16.data() + off, g16.data() + off, len * 2) == 0);
      }
    }
  }
  // Overflow detection: huge scale pushes SwiGLU output past f16 max -> overflow must be set on both CT and gemm paths
  for (uint32_t nt : {4u, 80u}) {
    const uint32_t nt16 = (nt + MM_TILE - 1u) / MM_TILE * MM_TILE;
    const int32_t hc = (int32_t) nt;
    const uint32_t zero = 0u;
    std::vector<int32_t> hg(nt16, 0);
    std::vector<float> hbig(nt, 1e9f);
    CHECK(hipMemcpy(dcnt, &hc, 4, hipMemcpyHostToDevice) == hipSuccess &&
          hipMemcpy(dxo, &zero, 4, hipMemcpyHostToDevice) == hipSuccess &&
          hipMemcpy(dyo, &zero, 4, hipMemcpyHostToDevice) == hipSuccess &&
          hipMemcpy(dgidx, hg.data(), nt16 * 4, hipMemcpyHostToDevice) == hipSuccess &&
          hipMemcpy(dsc, hbig.data(), nt * 4, hipMemcpyHostToDevice) == hipSuccess &&
          hipMemset(ovf1, 0, 4) == hipSuccess);
    CHECK(mm_group_swiglu(type, dwg, dwu, dcnt, 1u, nt, rows, cols, x16, dxo, dgidx, dsc, dyo, INFINITY, xe_got, ovf1,
                          nullptr));
    int32_t f1 = 0;
    CHECK(hipMemcpy(&f1, ovf1, 4, hipMemcpyDeviceToHost) == hipSuccess && f1 == 1);
  }
  for (void* p : {(void*) wd, (void*) xd, (void*) eg, (void*) eu, (void*) dsc, (void*) x16, (void*) xe_in,
                  (void*) xe_ref, (void*) xe_got, (void*) ovf0, (void*) ovf1, (void*) dcnt, (void*) dgidx,
                  (void*) dhidx, (void*) dxo, (void*) dyo, (void*) dwg, (void*) dwu})
    CHECK(hipFree(p) == hipSuccess);
  // Multi-type mm_group_swiglu (SL=128 FP8_128 & IQ3_XXS & MXFP4, SL=64 IQ4_XS & MXFP8, SL=32 Q4_K & Q5_K) + mm_gemm
  {
    CHECK(mm_gemm(12u, 128u, 2048u, 128u) && mm_gemm(23u, 128u, 2048u, 128u) && mm_gemm(43u, 128u, 2048u, 128u));
    struct SwCase { uint32_t type, bval, bsz, rows, cols; const char* name; };
    const SwCase sw_cases[] = {
        {60u, 128u, 132u, 128u, 512u, "FP8_128_short"},
        {60u, 128u, 132u, 128u, 2048u, "FP8_128"},
        {61u, 128u, 68u, 128u, 1536u, "Q4_128_hy4"},
        {61u, 128u, 68u, 128u, 2048u, "Q4_128"},
        {39u, 32u, 17u, 128u, 2048u, "MXFP4"},
        {43u, 32u, 33u, 128u, 2048u, "MXFP8"},
        {23u, 256u, 136u, 128u, 2048u, "IQ4_XS"},
        {18u, 256u, 98u, 128u, 2048u, "IQ3_XXS"},
        {12u, 256u, 144u, 128u, 1536u, "Q4_K_hy4"},
        {12u, 256u, 144u, 128u, 2048u, "Q4_K"},
        {11u, 256u, 110u, 128u, 1536u, "Q3_K_short"},
        {11u, 256u, 110u, 128u, 2048u, "Q3_K"},
        {13u, 256u, 176u, 128u, 2048u, "Q5_K"},
        {14u, 256u, 210u, 128u, 2048u, "Q6_K"},
        {10u, 256u, 84u, 128u, 2048u, "Q2_K"},
        {16u, 256u, 66u, 128u, 2048u, "IQ2_XXS"},
        {17u, 256u, 74u, 128u, 2048u, "IQ2_XS"},
        {29u, 256u, 56u, 128u, 2048u, "IQ1_M"},
        {19u, 256u, 50u, 128u, 2048u, "IQ1_S"},
    };
    constexpr uint32_t snmat = 2u, snx = 64u, smax_nt = 96u;
    for (const SwCase& sc : sw_cases) {
      CHECK(mm_group_swiglu_ok(sc.type, sc.rows, sc.cols));
      const uint64_t sbpr = (uint64_t) (sc.cols / sc.bval) * sc.bsz, smat = (uint64_t) sc.rows * sbpr;
      std::vector<uint8_t> swh(2u * snmat * smat);
      for (size_t i = 0; i < swh.size(); i++) swh[i] = (uint8_t) (i * 41u + 7u);
      for (uint64_t m = 0; m < 2u * snmat; m++)
        for (uint64_t r = 0; r < sc.rows; r++)
          for (uint64_t b = 0; b < sc.cols / sc.bval; b++) {
            uint8_t* p = swh.data() + m * smat + r * sbpr + b * sc.bsz;
            uint16_t h = (uint16_t) (((r + b + m) & 1u ? 0x8000u : 0u) | (0x1800u + ((r * 11u + b * 5u + m) & 0x03FFu)));
            if (sc.type == 60u) {
              const float fsc = ((r + b + m) % 2 ? -1.0f : 1.0f) * (0.002f + 0.004f * (float) ((r * 7 + b) % 9));
              std::memcpy(p, &fsc, 4);
              for (uint32_t j = 4; j < sc.bsz; j++)
                if ((p[j] & 0x7Fu) == 0x7Fu) p[j] &= 0xFEu;
            } else if (sc.type == 61u) {
              const float fsc = ((r + b + m) % 2 ? -1.0f : 1.0f) * (0.004f + 0.006f * (float) ((r * 5 + b) % 9));
              uint32_t bits;
              std::memcpy(&bits, &fsc, 4);
              if ((r + b) & 1u) bits &= 0xFFFF0000u;  // mix BF16-exact fast path & arbitrary F32 fallback
              std::memcpy(p, &bits, 4);
            } else if (sc.type == 39u) {
              p[0] = (uint8_t) ((r == 0 && b == 0) ? 103u : (115u + ((r * 7u + b + m) % 8u)));
            } else if (sc.type == 43u) {
              p[0] = (uint8_t) ((r == 0 && b == 0) ? 104u : (115u + ((r * 7u + b + m) % 8u)));
              for (uint32_t j = 1; j < sc.bsz; j++)
                if ((p[j] & 0x7Fu) == 0x7Fu) p[j] &= 0xFEu;
            } else if (sc.type == 12u || sc.type == 13u) {
              std::memcpy(p, &h, 2);
              std::memcpy(p + 2, &h, 2);
            } else if (sc.type == 11u) {
              std::memcpy(p + 108, &h, 2);
            } else if (sc.type == 14u) {
              std::memcpy(p + 208, &h, 2);
            } else if (sc.type == 10u) {
              std::memcpy(p + 80, &h, 2);
              std::memcpy(p + 82, &h, 2);
            } else if (sc.type == 29u) {
              /* IQ1_M stores f16 scale across top nibbles of the four 16-bit scale words at bytes 48..55 */
              const uint16_t s0 = (uint16_t) (((h & 0x000Fu) << 12) | ((r + b) & 0x0FFFu));
              const uint16_t s1 = (uint16_t) (((h & 0x00F0u) << 8) | ((r * 3 + b) & 0x0FFFu));
              const uint16_t s2 = (uint16_t) (((h & 0x0F00u) << 4) | ((r * 5 + b) & 0x0FFFu));
              const uint16_t s3 = (uint16_t) ((h & 0xF000u) | ((r * 7 + b) & 0x0FFFu));
              std::memcpy(p + 48, &s0, 2);
              std::memcpy(p + 50, &s1, 2);
              std::memcpy(p + 52, &s2, 2);
              std::memcpy(p + 54, &s3, 2);
            } else {
              std::memcpy(p, &h, 2);
            }
          }
      std::vector<float> sxh((size_t) snx * sc.cols);
      for (float& v : sxh) v = uniform() * 0.25f;
      const uint32_t smax_slots = snmat * ((smax_nt + MM_TILE - 1u) / MM_TILE * MM_TILE);
      uint8_t* swd = nullptr;
      float *sxd = nullptr, *seg = nullptr, *seu = nullptr;
      void *sx16 = nullptr, *sxe_in = nullptr, *sxe_ref = nullptr, *sxe_got = nullptr;
      int32_t *sov0 = nullptr, *sov1 = nullptr, *sdcnt = nullptr, *sdgidx = nullptr, *sdhidx = nullptr;
      uint32_t *sdxo = nullptr, *sdyo = nullptr;
      const void **sdwg = nullptr, **sdwu = nullptr;
      CHECK(hipMalloc(&swd, swh.size()) == hipSuccess && hipMemcpy(swd, swh.data(), swh.size(), hipMemcpyHostToDevice) == hipSuccess);
      CHECK(hipMalloc(&sxd, sxh.size() * 4) == hipSuccess && hipMemcpy(sxd, sxh.data(), sxh.size() * 4, hipMemcpyHostToDevice) == hipSuccess);
      CHECK(hipMalloc(&sx16, (size_t) snx * sc.cols * 2) == hipSuccess && hipMalloc(&sxe_in, (size_t) smax_slots * sc.cols * 2) == hipSuccess);
      CHECK(hipMalloc(&seg, (size_t) snmat * smax_nt * sc.rows * 4) == hipSuccess && hipMalloc(&seu, (size_t) snmat * smax_nt * sc.rows * 4) == hipSuccess);
      CHECK(hipMalloc(&sxe_ref, (size_t) smax_slots * sc.rows * 2) == hipSuccess && hipMalloc(&sxe_got, (size_t) smax_slots * sc.rows * 2) == hipSuccess);
      CHECK(hipMalloc(&sov0, 4) == hipSuccess && hipMalloc(&sov1, 4) == hipSuccess);
      CHECK(hipMalloc(&sdwg, snmat * sizeof(void*)) == hipSuccess && hipMalloc(&sdwu, snmat * sizeof(void*)) == hipSuccess);
      CHECK(hipMalloc(&sdcnt, snmat * 4) == hipSuccess && hipMalloc(&sdxo, snmat * 4) == hipSuccess && hipMalloc(&sdyo, snmat * 4) == hipSuccess);
      CHECK(hipMalloc(&sdgidx, smax_slots * 4) == hipSuccess && hipMalloc(&sdhidx, smax_slots * 4) == hipSuccess);
      std::vector<const void*> shwg(snmat), shwu(snmat);
      for (uint32_t m = 0; m < snmat; m++) shwg[m] = swd + m * smat, shwu[m] = swd + (snmat + m) * smat;
      CHECK(hipMemcpy(sdwg, shwg.data(), snmat * sizeof(void*), hipMemcpyHostToDevice) == hipSuccess &&
            hipMemcpy(sdwu, shwu.data(), snmat * sizeof(void*), hipMemcpyHostToDevice) == hipSuccess);
      CHECK(hipMemset(sov0, 0, 4) == hipSuccess && mm_x16_whole(sxd, sc.cols, snx, sc.cols, sx16, sov0, nullptr));
      for (uint32_t nt : {7u, 48u, 96u}) {
        const uint32_t nt16 = (nt + MM_TILE - 1u) / MM_TILE * MM_TILE, slots = snmat * nt16;
        std::vector<int32_t> hcnt(snmat, (int32_t) nt), hgidx(slots, -1), hhidx(slots, -1);
        std::vector<uint32_t> hxo(snmat), hyo(snmat);
        uint32_t p = 0;
        for (uint32_t m = 0; m < snmat; m++) {
          const uint32_t c = m == 1u ? nt - 1u : nt;
          hcnt[m] = (int32_t) c, hxo[m] = m * nt16 * sc.cols, hyo[m] = p * sc.rows;
          for (uint32_t t = 0; t < c; t++) hgidx[m * nt16 + t] = (int32_t) ((m * 13u + t * 5u) % snx), hhidx[m * nt16 + t] = (int32_t) (p + t);
          p += c;
        }
        CHECK(hipMemcpy(sdcnt, hcnt.data(), snmat * 4, hipMemcpyHostToDevice) == hipSuccess &&
              hipMemcpy(sdxo, hxo.data(), snmat * 4, hipMemcpyHostToDevice) == hipSuccess &&
              hipMemcpy(sdyo, hyo.data(), snmat * 4, hipMemcpyHostToDevice) == hipSuccess &&
              hipMemcpy(sdgidx, hgidx.data(), slots * 4, hipMemcpyHostToDevice) == hipSuccess &&
              hipMemcpy(sdhidx, hhidx.data(), slots * 4, hipMemcpyHostToDevice) == hipSuccess &&
              hipMemset(sov0, 0, 4) == hipSuccess && hipMemset(sov1, 0, 4) == hipSuccess &&
              hipMemset(sxe_ref, 0xA5, (size_t) slots * sc.rows * 2) == hipSuccess &&
              hipMemset(sxe_got, 0x5A, (size_t) slots * sc.rows * 2) == hipSuccess);
        CHECK(mm_x16_rows(sxd, sc.cols, sdgidx, slots, sc.cols, sxe_in, sov0, nullptr) &&
              mm_group(sc.type, sdwg, sdcnt, snmat, nt, sc.rows, sc.cols, sxe_in, sdxo, sc.cols, seg, sdyo, sc.rows, nullptr) &&
              mm_group(sc.type, sdwu, sdcnt, snmat, nt, sc.rows, sc.cols, sxe_in, sdxo, sc.cols, seu, sdyo, sc.rows, nullptr) &&
              ops_swiglu_x16_rows(seg, seu, sc.rows, INFINITY, nullptr, sdhidx, slots, sxe_ref, sov0, nullptr));
        CHECK(mm_group_swiglu(sc.type, sdwg, sdwu, sdcnt, snmat, nt, sc.rows, sc.cols, sx16, sdxo, sdgidx, nullptr, sdyo,
                              INFINITY, sxe_got, sov1, nullptr));
        CHECK(hipDeviceSynchronize() == hipSuccess);
        int32_t f0 = -1, f1 = -1;
        CHECK(hipMemcpy(&f0, sov0, 4, hipMemcpyDeviceToHost) == hipSuccess &&
              hipMemcpy(&f1, sov1, 4, hipMemcpyDeviceToHost) == hipSuccess && f0 == 0 && f1 == 0);
        std::vector<uint16_t> r16((size_t) slots * sc.rows), g16((size_t) slots * sc.rows);
        CHECK(hipMemcpy(r16.data(), sxe_ref, r16.size() * 2, hipMemcpyDeviceToHost) == hipSuccess &&
              hipMemcpy(g16.data(), sxe_got, g16.size() * 2, hipMemcpyDeviceToHost) == hipSuccess && r16 == g16);
        CHECK(hipMemset(sov1, 0, 4) == hipSuccess &&
              hipMemset(sxe_got, 0x5A, (size_t) slots * sc.rows * 2) == hipSuccess &&
              mm_group_swiglu_vram(sc.type, sdwg, sdwu, sdcnt, snmat, nt, sc.rows, sc.cols, sx16, sdxo, sdgidx,
                                   nullptr, sdyo, INFINITY, sxe_got, sov1, nullptr) &&
              hipDeviceSynchronize() == hipSuccess &&
              hipMemcpy(&f1, sov1, 4, hipMemcpyDeviceToHost) == hipSuccess && f1 == 0 &&
              hipMemcpy(g16.data(), sxe_got, g16.size() * 2, hipMemcpyDeviceToHost) == hipSuccess && r16 == g16);
      }
      for (void* p : {(void*) swd, (void*) sxd, (void*) seg, (void*) seu, (void*) sx16, (void*) sxe_in,
                      (void*) sxe_ref, (void*) sxe_got, (void*) sov0, (void*) sov1, (void*) sdcnt, (void*) sdgidx,
                      (void*) sdhidx, (void*) sdxo, (void*) sdyo, (void*) sdwg, (void*) sdwu})
        CHECK(hipFree(p) == hipSuccess);
      std::printf("  mm_group_swiglu %s %ux%u: bit-exact at 7/48/96 tokens\n", sc.name, sc.rows, sc.cols);
    }
  }
  std::printf("  mm_group_swiglu Q8_0 %ux%u: bit-exact (including pad rows & overflow) at 1..160 tokens\n", rows, cols);
}

// Synthetic Q5_KR dense GEMM (SP=4, NR=4) and fused SwiGLU (mm_tokens_swiglu_x16) across partition-tail widths
// (slabs=8, 24, 40, 64 -> SP=4 tails rem=1, 3, 1, 4): bit-exact against Q5_K mm_run & ops_swiglu_x16 at n=1..257.
static void q5kr_case() {
  constexpr uint32_t rows = 128u, max_n = 257u;
  const uint32_t max_n16 = (max_n + MM_TILE - 1u) / MM_TILE * MM_TILE;
  for (uint32_t cols : {256u, 768u, 1280u, 2048u}) {
    const uint64_t nb = (uint64_t) rows * (cols / 256u), b5 = nb * 176u, br = QUANT_Q5_KR_BYTES(rows, cols);
    std::vector<uint8_t> wg(b5), wu(b5);
    for (size_t i = 0; i < b5; i++) {
      wg[i] = (uint8_t) ((i * 73u + 19u) ^ (i >> 5));
      wu[i] = (uint8_t) ((i * 41u + 11u) ^ (i >> 4));
    }
    for (auto* w : {&wg, &wu})
      for (uint64_t b = 0; b < nb; b++)
        for (int off : {0, 2}) {
          uint16_t h;
          std::memcpy(&h, w->data() + b * 176u + off, 2);
          h = (uint16_t) ((h & 0x8000u) | (0x1C00u + (h & 0x0FFFu)));
          std::memcpy(w->data() + b * 176u + off, &h, 2);
        }
    std::vector<float> xh((size_t) max_n * cols);
    for (float& v : xh) v = uniform() * 0.25f;
    uint8_t *dg5 = nullptr, *du5 = nullptr, *dgr = nullptr, *dur = nullptr;
    float *xd = nullptr, *yg_ref = nullptr, *yu_ref = nullptr, *yg_got = nullptr;
    void *x16 = nullptr, *xe_ref = nullptr, *xe_got = nullptr;
    int32_t* ovf = nullptr;
    CHECK(hipMalloc(&dg5, b5) == hipSuccess && hipMalloc(&du5, b5) == hipSuccess &&
          hipMalloc(&dgr, br) == hipSuccess && hipMalloc(&dur, br) == hipSuccess &&
          hipMemcpy(dg5, wg.data(), b5, hipMemcpyHostToDevice) == hipSuccess &&
          hipMemcpy(du5, wu.data(), b5, hipMemcpyHostToDevice) == hipSuccess &&
          quant_repack_q5k(dg5, rows, cols, dgr, nullptr) && quant_repack_q5k(du5, rows, cols, dur, nullptr));
    CHECK(hipMalloc(&xd, xh.size() * 4) == hipSuccess &&
          hipMemcpy(xd, xh.data(), xh.size() * 4, hipMemcpyHostToDevice) == hipSuccess &&
          hipMalloc(&x16, (size_t) max_n16 * cols * 2) == hipSuccess &&
          hipMalloc(&yg_ref, (size_t) max_n * rows * 4) == hipSuccess &&
          hipMalloc(&yu_ref, (size_t) max_n * rows * 4) == hipSuccess &&
          hipMalloc(&yg_got, (size_t) max_n * rows * 4) == hipSuccess &&
          hipMalloc(&xe_ref, (size_t) max_n16 * rows * 2) == hipSuccess &&
          hipMalloc(&xe_got, (size_t) max_n16 * rows * 2) == hipSuccess &&
          hipMalloc(&ovf, 4) == hipSuccess && hipMemset(ovf, 0, 4) == hipSuccess);
    CHECK(mm_x16(xd, cols, 1u, cols, x16, ovf, nullptr) &&
          mm_run(13u, dg5, rows, cols, x16, 1u, yg_ref, rows, nullptr));
    const std::vector<float> tok0_ref = host_of(yg_ref, rows);
    for (uint32_t nt : {1u, 16u, 33u, 64u, 65u, 128u, max_n}) {
      const uint32_t nt16 = (nt + MM_TILE - 1u) / MM_TILE * MM_TILE;
      CHECK(mm_x16(xd, cols, nt, cols, x16, ovf, nullptr) &&
            hipMemset(yg_ref, 0xA5, (size_t) nt * rows * 4) == hipSuccess &&
            hipMemset(yg_got, 0x5A, (size_t) nt * rows * 4) == hipSuccess &&
            mm_run(13u, dg5, rows, cols, x16, nt, yg_ref, rows, nullptr) &&
            mm_run(QUANT_Q5_KR, dgr, rows, cols, x16, nt, yg_got, rows, nullptr));
      const std::vector<float> hr = host_of(yg_ref, (size_t) nt * rows), hg = host_of(yg_got, (size_t) nt * rows);
      CHECK(std::memcmp(hr.data(), hg.data(), hr.size() * 4) == 0 &&
            std::memcmp(hg.data(), tok0_ref.data(), rows * 4) == 0);
      CHECK(hipMemset(xe_ref, 0xA5, (size_t) nt16 * rows * 2) == hipSuccess &&
            hipMemset(xe_got, 0x5A, (size_t) nt16 * rows * 2) == hipSuccess &&
            mm_run(13u, du5, rows, cols, x16, nt, yu_ref, rows, nullptr) &&
            ops_swiglu_x16(yg_ref, yu_ref, rows, INFINITY, nullptr, nt, nullptr, xe_ref, ovf, nullptr) &&
            mm_tokens_swiglu_x16(QUANT_Q5_KR, dgr, dur, rows, cols, x16, nt, INFINITY, xe_got, ovf, nullptr));
      std::vector<uint16_t> sr((size_t) nt16 * rows), sg((size_t) nt16 * rows);
      CHECK(hipMemcpy(sr.data(), xe_ref, sr.size() * 2, hipMemcpyDeviceToHost) == hipSuccess &&
            hipMemcpy(sg.data(), xe_got, sg.size() * 2, hipMemcpyDeviceToHost) == hipSuccess && sr == sg);
    }
    for (void* p : {(void*) dg5, (void*) du5, (void*) dgr, (void*) dur, (void*) xd, x16, (void*) yg_ref,
                    (void*) yu_ref, (void*) yg_got, xe_ref, xe_got, (void*) ovf})
      CHECK(hipFree(p) == hipSuccess);
  }
  std::printf("  Q5_KR gemm + mm_tokens_swiglu_x16 (256/768/1280/2048 cols): bit-exact vs Q5_K at 1..257 tokens\n");
}

static void swiglu_nan_case() {
  // P1.2: NaN inputs with finite lim <= 65504 must propagate NaN and set overflow across vectorized & fused SwiGLU
  constexpr uint32_t N = 64u, cols = 256u, rows = 128u;
  constexpr float lim = 7.0f;
  std::vector<float> hg(N * cols, 1.0f), hu(N * cols, 1.0f);
  hg[3] = NAN;
  hu[cols + 7] = NAN;
  float *dg = nullptr, *du = nullptr, *dh = nullptr;
  int32_t *didx = nullptr, *dov = nullptr;
  void* dx16 = nullptr;
  CHECK(hipMalloc(&dg, hg.size() * 4) == hipSuccess && hipMalloc(&du, hu.size() * 4) == hipSuccess);
  CHECK(hipMalloc(&dh, hg.size() * 4) == hipSuccess && hipMalloc(&didx, N * 4) == hipSuccess);
  CHECK(hipMalloc(&dov, 4) == hipSuccess && hipMalloc(&dx16, (size_t) N * cols * 2) == hipSuccess);
  CHECK(hipMemcpy(dg, hg.data(), hg.size() * 4, hipMemcpyHostToDevice) == hipSuccess &&
        hipMemcpy(du, hu.data(), hu.size() * 4, hipMemcpyHostToDevice) == hipSuccess);
  std::vector<int32_t> hidx(N);
  for (uint32_t i = 0; i < N; i++) hidx[i] = (int32_t) i;
  CHECK(hipMemcpy(didx, hidx.data(), N * 4, hipMemcpyHostToDevice) == hipSuccess);

  // 1. ops_swiglu (vectorized swiglu4_kernel)
  CHECK(ops_swiglu(dg, du, cols, lim, nullptr, N, dh, nullptr));
  auto hh = host_of(dh, N * cols);
  CHECK(std::isnan(hh[3]) && std::isnan(hh[cols + 7]));

  // 2. ops_swiglu_x16_rows (swiglu_x16_rows_kernel)
  CHECK(hipMemset(dov, 0, 4) == hipSuccess);
  CHECK(ops_swiglu_x16_rows(dg, du, cols, lim, nullptr, didx, N, dx16, dov, nullptr));
  CHECK(hipDeviceSynchronize() == hipSuccess);
  int32_t ov = 0;
  CHECK(hipMemcpy(&ov, dov, 4, hipMemcpyDeviceToHost) == hipSuccess && ov != 0);

  // 3. mm_tokens_swiglu_x16 (gemm_swiglu_kernel) & mm_group_swiglu (group_swiglu_kernel + group_gemm_swiglu_kernel)
  const uint32_t max_nt = 80u, max_nt16 = (max_nt + MM_TILE - 1u) / MM_TILE * MM_TILE;
  std::vector<uint16_t> wbf((size_t) rows * cols, 0x3C00u);  // BF16 ~2^-7 -> small finite dot
  std::vector<uint16_t> wbf_nan = wbf;
  wbf_nan[0] = 0x7FC0u;  // BF16 quiet NaN
  std::vector<float> hx((size_t) max_nt * cols, 1.0f);
  uint16_t *dw_ok = nullptr, *dw_nan = nullptr;
  float* dx = nullptr;
  void *x16_in = nullptr, *xe16 = nullptr;
  CHECK(hipMalloc(&dw_ok, wbf.size() * 2) == hipSuccess && hipMalloc(&dw_nan, wbf_nan.size() * 2) == hipSuccess);
  CHECK(hipMalloc(&dx, hx.size() * 4) == hipSuccess && hipMalloc(&x16_in, (size_t) max_nt16 * cols * 2) == hipSuccess);
  CHECK(hipMalloc(&xe16, (size_t) max_nt16 * rows * 2) == hipSuccess);
  CHECK(hipMemcpy(dw_ok, wbf.data(), wbf.size() * 2, hipMemcpyHostToDevice) == hipSuccess &&
        hipMemcpy(dw_nan, wbf_nan.data(), wbf_nan.size() * 2, hipMemcpyHostToDevice) == hipSuccess &&
        hipMemcpy(dx, hx.data(), hx.size() * 4, hipMemcpyHostToDevice) == hipSuccess);
  CHECK(hipMemset(dov, 0, 4) == hipSuccess && mm_x16_whole(dx, cols, max_nt, cols, x16_in, dov, nullptr));
  // mm_tokens_swiglu_x16 (BF16, nt=80 -> gemm_swiglu_kernel)
  CHECK(hipMemset(dov, 0, 4) == hipSuccess);
  CHECK(mm_tokens_swiglu_x16(30u, dw_nan, dw_ok, rows, cols, x16_in, max_nt, lim, xe16, dov, nullptr));
  CHECK(hipDeviceSynchronize() == hipSuccess && hipMemcpy(&ov, dov, 4, hipMemcpyDeviceToHost) == hipSuccess && ov != 0);

  // mm_group_swiglu (Q8_0, nt=4 -> group_swiglu_kernel, nt=80 -> group_gemm_swiglu_kernel)
  const uint64_t bpr = (uint64_t) (cols / 32u) * 34u, mat_b = (uint64_t) rows * bpr;
  std::vector<uint8_t> wq8(mat_b, 0u);
  for (uint64_t r = 0; r < rows; r++)
    for (uint64_t b = 0; b < cols / 32u; b++) {
      uint16_t sc = 0x2000u;  // small positive f16
      std::memcpy(&wq8[r * bpr + b * 34u], &sc, 2);
      wq8[r * bpr + b * 34u + 2] = 1u;
    }
  std::vector<uint8_t> wq8_nan = wq8;
  uint16_t hnan = 0x7E00u;  // f16 quiet NaN scale
  std::memcpy(&wq8_nan[0], &hnan, 2);
  uint8_t *dq_ok = nullptr, *dq_nan = nullptr;
  const void **dwg = nullptr, **dwu = nullptr;
  int32_t *dcnt = nullptr, *dgidx = nullptr;
  uint32_t *dxo = nullptr, *dyo = nullptr;
  CHECK(hipMalloc(&dq_ok, mat_b) == hipSuccess && hipMalloc(&dq_nan, mat_b) == hipSuccess);
  CHECK(hipMemcpy(dq_ok, wq8.data(), mat_b, hipMemcpyHostToDevice) == hipSuccess &&
        hipMemcpy(dq_nan, wq8_nan.data(), mat_b, hipMemcpyHostToDevice) == hipSuccess);
  CHECK(hipMalloc(&dwg, sizeof(void*)) == hipSuccess && hipMalloc(&dwu, sizeof(void*)) == hipSuccess);
  const void *pg = dq_nan, *pu = dq_ok;
  CHECK(hipMemcpy(dwg, &pg, sizeof(void*), hipMemcpyHostToDevice) == hipSuccess &&
        hipMemcpy(dwu, &pu, sizeof(void*), hipMemcpyHostToDevice) == hipSuccess);
  CHECK(hipMalloc(&dcnt, 4) == hipSuccess && hipMalloc(&dxo, 4) == hipSuccess && hipMalloc(&dyo, 4) == hipSuccess &&
        hipMalloc(&dgidx, max_nt16 * 4) == hipSuccess);
  std::vector<int32_t> hgi(max_nt16, 0);
  const uint32_t zero = 0u;
  CHECK(hipMemcpy(dxo, &zero, 4, hipMemcpyHostToDevice) == hipSuccess &&
        hipMemcpy(dyo, &zero, 4, hipMemcpyHostToDevice) == hipSuccess &&
        hipMemcpy(dgidx, hgi.data(), max_nt16 * 4, hipMemcpyHostToDevice) == hipSuccess);
  for (uint32_t nt : {4u, 80u}) {
    const int32_t hc = (int32_t) nt;
    CHECK(hipMemcpy(dcnt, &hc, 4, hipMemcpyHostToDevice) == hipSuccess && hipMemset(dov, 0, 4) == hipSuccess);
    CHECK(mm_group_swiglu(8u, dwg, dwu, dcnt, 1u, nt, rows, cols, x16_in, dxo, dgidx, nullptr, dyo, lim, xe16, dov,
                          nullptr));
    CHECK(hipDeviceSynchronize() == hipSuccess && hipMemcpy(&ov, dov, 4, hipMemcpyDeviceToHost) == hipSuccess &&
          ov != 0);
  }
  // P1.8: negative / NaN eps refused in ops_rms
  CHECK(!ops_rms(dg, cols, cols, nullptr, -1.0f, 1, dh, cols, nullptr));
  CHECK(!ops_rms(dg, cols, cols, nullptr, NAN, 1, dh, cols, nullptr));

  for (void* p : {(void*) dg, (void*) du, (void*) dh, (void*) didx, (void*) dov, dx16, (void*) dw_ok, (void*) dw_nan,
                  (void*) dx, x16_in, xe16, (void*) dq_ok, (void*) dq_nan, (void*) dwg, (void*) dwu, (void*) dcnt,
                  (void*) dxo, (void*) dyo, (void*) dgidx})
    CHECK(hipFree(p) == hipSuccess);
  std::printf("  swiglu NaN propagation (ops_swiglu, x16_rows, mm_tokens_swiglu_x16, mm_group_swiglu) & ops_rms eps guards: ok\n");
}

int main() {
  std::printf("[test_mm_gpu] start\n");
  char path[512];
  const TestModel which = test_model(path, sizeof path);
  const Shape* shapes = which == TestModel::kUd ? kUdShapes : kShapes;
  const size_t n_shapes = which == TestModel::kUd ? sizeof kUdShapes / sizeof kUdShapes[0] : sizeof kShapes / sizeof kShapes[0];
  int ndev = 0;
  if (hipGetDeviceCount(&ndev) != hipSuccess || ndev == 0) {
    std::printf("[test_mm_gpu] skipped: no GPU\n");
    return 77;
  }
  CHECK(!mm_known(0) && !mm_known(30) && mm_known(29));
  CHECK(!mm_run(13, nullptr, 24, 256, nullptr, 1, nullptr, 24, nullptr));   // rows not 16s
  CHECK(!mm_run(13, nullptr, 32, 256, nullptr, MM_MAX_TOKENS + 1, nullptr, 32, nullptr));  // too many tokens
  std::printf("  refusals: F32 and BF16 (the matvec's), rows not a multiple of 16, %d tokens\n", MM_MAX_TOKENS + 1);
  // mm_group: Q8_0 odd width (192 cols: Hy4 k_b) and slabs < W (512 cols: Hy4 v_b) bit-exact vs mm_tokens; MXFP8's
  // the same (group_gemm's too: GroupPlan's kGemm), its blocks' E8M0 scales near 1
  for (const uint32_t type : {8u, 43u}) {
    const uint32_t bsz = type == 8u ? 34u : 33u;
    for (uint32_t cols : {192u, 512u}) {
      const uint32_t rows = cols == 192u ? 512u : 128u, nmat = 4u, ntok = 160u;
      const uint64_t mat = (uint64_t) rows * (cols / 32u * bsz);
      std::vector<uint8_t> wh(nmat * mat);
      for (size_t i = 0; i < wh.size(); i++) wh[i] = (uint8_t) ((i * 73u + 19u) & 0x3bu);  // (no E4M3 NaN: 0x7f)
      if (type == 43u)
        for (size_t b = 0; b < wh.size(); b += bsz) wh[b] = (uint8_t) (122u + b / bsz % 9u);  // 2^-5 .. 2^3
      std::vector<float> xh((size_t) nmat * ntok * cols);
      for (float& v : xh) v = uniform();
      uint8_t* wd = nullptr;
      float *xd = nullptr, *yg = nullptr, *yr = nullptr;
      void *x16g = nullptr, *x16r = nullptr;
      int32_t *ovf = nullptr, *dcnt = nullptr;
      const void** dw = nullptr;
      uint32_t *dxo = nullptr, *dyo = nullptr;
      CHECK(hipMalloc(&wd, wh.size()) == hipSuccess && hipMemcpy(wd, wh.data(), wh.size(), hipMemcpyHostToDevice) == hipSuccess);
      CHECK(hipMalloc(&xd, xh.size() * 4) == hipSuccess && hipMemcpy(xd, xh.data(), xh.size() * 4, hipMemcpyHostToDevice) == hipSuccess);
      CHECK(hipMalloc(&yg, (size_t) nmat * ntok * rows * 4) == hipSuccess && hipMalloc(&yr, (size_t) ntok * rows * 4) == hipSuccess);
      CHECK(hipMalloc(&x16g, (size_t) nmat * ntok * cols * 2) == hipSuccess && hipMalloc(&x16r, (size_t) ntok * cols * 2) == hipSuccess);
      CHECK(hipMalloc(&ovf, 4) == hipSuccess && hipMemset(ovf, 0, 4) == hipSuccess);
      CHECK(hipMalloc(&dw, nmat * sizeof(void*)) == hipSuccess && hipMalloc(&dcnt, nmat * 4) == hipSuccess &&
            hipMalloc(&dxo, nmat * 4) == hipSuccess && hipMalloc(&dyo, nmat * 4) == hipSuccess);
      std::vector<const void*> hw(nmat);
      std::vector<uint32_t> hxo(nmat), hyo(nmat);
      for (uint32_t m = 0; m < nmat; m++) hw[m] = wd + m * mat;
      CHECK(hipMemcpy(dw, hw.data(), nmat * sizeof(void*), hipMemcpyHostToDevice) == hipSuccess);
      for (uint32_t nt : {1u, 17u, 48u, 64u, 160u}) {
        const uint32_t nt16 = (nt + MM_TILE - 1) / MM_TILE * MM_TILE;
        std::vector<int32_t> hcnt(nmat, (int32_t) nt);
        for (uint32_t m = 0; m < nmat; m++) {
          hxo[m] = m * nt16 * cols, hyo[m] = m * nt * rows;
          CHECK(mm_x16(xd + (size_t) m * ntok * cols, cols, nt, cols, (uint16_t*) x16g + (size_t) hxo[m], ovf, nullptr));
        }
        CHECK(hipMemcpy(dcnt, hcnt.data(), nmat * 4, hipMemcpyHostToDevice) == hipSuccess &&
              hipMemcpy(dxo, hxo.data(), nmat * 4, hipMemcpyHostToDevice) == hipSuccess &&
              hipMemcpy(dyo, hyo.data(), nmat * 4, hipMemcpyHostToDevice) == hipSuccess);
        CHECK(mm_group(type, dw, dcnt, nmat, nt, rows, cols, x16g, dxo, cols, yg, dyo, rows, nullptr));
        for (uint32_t m = 0; m < nmat; m++) {
          CHECK(mm_tokens(type, hw[m], rows, yr, rows, nullptr, 0, nullptr, 0, cols, xd + (size_t) m * ntok * cols, cols,
                          nt, x16r, ovf, false, nullptr));
          const std::vector<float> got = host_of(yg + (size_t) hyo[m], (size_t) nt * rows),
                                   want = host_of(yr, (size_t) nt * rows);
          CHECK(std::memcmp(got.data(), want.data(), got.size() * 4) == 0);
        }
      }
      CHECK(hipFree(wd) == hipSuccess && hipFree(xd) == hipSuccess && hipFree(yg) == hipSuccess &&
            hipFree(yr) == hipSuccess && hipFree(x16g) == hipSuccess && hipFree(x16r) == hipSuccess &&
            hipFree(ovf) == hipSuccess && hipFree(dw) == hipSuccess && hipFree(dcnt) == hipSuccess &&
            hipFree(dxo) == hipSuccess && hipFree(dyo) == hipSuccess);
    }
    std::printf("  mm_group %s odd (192 cols) and slabs < W (512 cols): bit-exact vs mm_tokens at 1..160 tokens\n",
                type == 8u ? "Q8_0" : "MXFP8");
  }
  // synthetic Q5_K (13), Q6_K (14), IQ4_XS (23) mm_group (group_gemm at > 64 tokens, group_ct below): bit-exact vs
  // 1-token mm_group (and vs mm_tokens where Tuned == Short), plus Q5_K quant_dequant_f16 bit-exact vs (_Float16)dequant
  {
    struct KCase { uint32_t type, bval, bsz, rows, cols; bool eq_tok; const char* name; };
    const KCase cases[] = {
        {12u, 256u, 144u, 128u, 2048u, true, "Q4_K"},
        {13u, 256u, 176u, 128u, 512u, true, "Q5_K"},
        {13u, 256u, 176u, 128u, 2048u, true, "Q5_K"},
        {14u, 256u, 210u, 128u, 512u, false, "Q6_K"},
        {14u, 256u, 210u, 128u, 2048u, true, "Q6_K"},
        {23u, 256u, 136u, 128u, 2048u, true, "IQ4_XS"},
        {39u, 32u, 17u, 128u, 2048u, true, "MXFP4"},
        {43u, 32u, 33u, 128u, 2048u, true, "MXFP8"},
        {60u, 128u, 132u, 128u, 512u, true, "FP8_128"},
        {60u, 128u, 132u, 128u, 2048u, true, "FP8_128"},
        {61u, 128u, 68u, 128u, 1536u, true, "Q4_128"},
        {61u, 128u, 68u, 128u, 2048u, true, "Q4_128"},
    };
    constexpr uint32_t nmat = 3, ntok = 160;
    for (const KCase& kc : cases) {
      const uint64_t bpr = (uint64_t) kc.cols / kc.bval * kc.bsz, mat = (uint64_t) kc.rows * bpr;
      std::vector<uint8_t> wh(nmat * mat);
      for (size_t i = 0; i < wh.size(); i++) wh[i] = (uint8_t) (i * 73u + 19u);
      // sanitize scale bytes (avoid Inf/NaN while keeping edge values including negative & subnormal)
      for (uint64_t m = 0; m < nmat; m++)
        for (uint64_t r = 0; r < kc.rows; r++)
          for (uint64_t b = 0; b < kc.cols / kc.bval; b++) {
            uint8_t* p = wh.data() + m * mat + r * bpr + b * kc.bsz;
            auto clean = [](uint8_t* q) {
              uint16_t h;
              std::memcpy(&h, q, 2);
              if ((h & 0x7C00u) == 0x7C00u) h &= 0xFBFFu;
              std::memcpy(q, &h, 2);
            };
            if (kc.type == 12u || kc.type == 13u) { clean(p); clean(p + 2); }
            else if (kc.type == 14u) clean(p + 208);
            else if (kc.type == 39u) {
              p[0] = (uint8_t) ((r == 0 && b == 0) ? 103u : (r == 1 && b == 0) ? 134u : (115u + ((r * 7u + b + m) % 8u)));
            } else if (kc.type == 43u) {
              p[0] = (uint8_t) ((r == 0 && b == 0) ? 104u : (115u + ((r * 7u + b + m) % 8u)));
              for (uint32_t j = 1; j < kc.bsz; j++)
                if ((p[j] & 0x7Fu) == 0x7Fu) p[j] &= 0xFEu;
            } else if (kc.type == 60u) {
              const float sc = ((r + b) % 2 ? -1.0f : 1.0f) * (0.002f + 0.01f * (float) ((r * 7 + b) % 13));
              std::memcpy(p, &sc, 4);
              for (uint32_t j = 4; j < kc.bsz; j++)
                if ((p[j] & 0x7Fu) == 0x7Fu) p[j] &= 0xFEu;  // finite E4M3FN
            } else if (kc.type == 61u) {
              const float sc = ((r + b) % 2 ? -1.0f : 1.0f) * (0.004f + 0.008f * (float) ((r * 7 + b) % 13));
              uint32_t bits;
              std::memcpy(&bits, &sc, 4);
              if ((r + b) & 1u) bits &= 0xFFFF0000u;
              std::memcpy(p, &bits, 4);
            } else clean(p);
          }
      uint8_t* wd = nullptr;
      CHECK(hipMalloc(&wd, wh.size()) == hipSuccess && hipMemcpy(wd, wh.data(), wh.size(), hipMemcpyHostToDevice) == hipSuccess);
      if (((kc.type == 13u || kc.type == 60u) && kc.cols == 512u) || (kc.type == 61u && kc.cols == 1536u)) {
        const uint64_t nv = (uint64_t) kc.rows * kc.cols;
        float* df = nullptr;
        _Float16* dh = nullptr;
        CHECK(hipMalloc(&df, nv * 4) == hipSuccess && hipMalloc(&dh, nv * 2) == hipSuccess);
        CHECK(quant_dequant(kc.type, wd, nv, df, nullptr) && quant_dequant_f16(kc.type, wd, nv, dh, nullptr));
        const std::vector<float> vf = host_of(df, nv);
        std::vector<_Float16> vh(nv);
        CHECK(hipMemcpy(vh.data(), dh, nv * 2, hipMemcpyDeviceToHost) == hipSuccess);
        for (uint64_t i = 0; i < nv; i++) {
          const _Float16 want = (_Float16) vf[i];
          CHECK(std::memcmp(&vh[i], &want, 2) == 0);
        }
        CHECK(hipFree(df) == hipSuccess && hipFree(dh) == hipSuccess);
      }
      std::vector<float> xh((size_t) nmat * ntok * kc.cols);
      for (float& v : xh) v = uniform() * 0.25f;
      float *xd = nullptr, *yg = nullptr, *yr = nullptr;
      void *x16g = nullptr, *x16r = nullptr;
      int32_t *ovf = nullptr, *dcnt = nullptr;
      const void** dw = nullptr;
      uint32_t *dxo = nullptr, *dyo = nullptr;
      CHECK(hipMalloc(&xd, xh.size() * 4) == hipSuccess && hipMemcpy(xd, xh.data(), xh.size() * 4, hipMemcpyHostToDevice) == hipSuccess);
      CHECK(hipMalloc(&yg, (size_t) nmat * ntok * kc.rows * 4) == hipSuccess && hipMalloc(&yr, (size_t) ntok * kc.rows * 4) == hipSuccess);
      CHECK(hipMalloc(&x16g, (size_t) nmat * ntok * kc.cols * 2) == hipSuccess && hipMalloc(&x16r, (size_t) ntok * kc.cols * 2) == hipSuccess);
      CHECK(hipMalloc(&ovf, 4) == hipSuccess && hipMemset(ovf, 0, 4) == hipSuccess);
      CHECK(hipMalloc(&dw, nmat * sizeof(void*)) == hipSuccess && hipMalloc(&dcnt, nmat * 4) == hipSuccess &&
            hipMalloc(&dxo, nmat * 4) == hipSuccess && hipMalloc(&dyo, nmat * 4) == hipSuccess);
      std::vector<const void*> hw(nmat);
      std::vector<uint32_t> hxo(nmat), hyo(nmat);
      for (uint32_t m = 0; m < nmat; m++) hw[m] = wd + m * mat;
      CHECK(hipMemcpy(dw, hw.data(), nmat * sizeof(void*), hipMemcpyHostToDevice) == hipSuccess);
      // reference: 1-token mm_group per token (group_ct<T, 1>'s exact bits for every token)
      std::vector<float> ref_g((size_t) nmat * ntok * kc.rows);
      for (uint32_t m = 0; m < nmat; m++) {
        for (uint32_t t = 0; t < ntok; t++) {
          const int32_t one = 1;
          const uint32_t z = 0;
          const void* w1 = hw[m];
          CHECK(mm_x16(xd + ((size_t) m * ntok + t) * kc.cols, kc.cols, 1, kc.cols, x16r, ovf, nullptr));
          CHECK(hipMemcpy(dw, &w1, sizeof w1, hipMemcpyHostToDevice) == hipSuccess &&
                hipMemcpy(dcnt, &one, 4, hipMemcpyHostToDevice) == hipSuccess &&
                hipMemcpy(dxo, &z, 4, hipMemcpyHostToDevice) == hipSuccess &&
                hipMemcpy(dyo, &z, 4, hipMemcpyHostToDevice) == hipSuccess);
          CHECK(mm_group(kc.type, dw, dcnt, 1, 1, kc.rows, kc.cols, x16r, dxo, kc.cols, yr, dyo, kc.rows, nullptr));
          const std::vector<float> r1 = host_of(yr, kc.rows);
          std::memcpy(&ref_g[((size_t) m * ntok + t) * kc.rows], r1.data(), kc.rows * 4);
        }
      }
      CHECK(hipMemcpy(dw, hw.data(), nmat * sizeof(void*), hipMemcpyHostToDevice) == hipSuccess);
      for (uint32_t nt : {17u, 48u, 64u, 97u, 160u}) {
        const uint32_t nt16 = (nt + MM_TILE - 1) / MM_TILE * MM_TILE;
        std::vector<int32_t> hcnt(nmat, (int32_t) nt);
        for (uint32_t m = 0; m < nmat; m++) {
          hxo[m] = m * nt16 * kc.cols, hyo[m] = m * nt * kc.rows;
          CHECK(mm_x16(xd + (size_t) m * ntok * kc.cols, kc.cols, nt, kc.cols, (uint16_t*) x16g + (size_t) hxo[m], ovf, nullptr));
        }
        CHECK(hipMemcpy(dcnt, hcnt.data(), nmat * 4, hipMemcpyHostToDevice) == hipSuccess &&
              hipMemcpy(dxo, hxo.data(), nmat * 4, hipMemcpyHostToDevice) == hipSuccess &&
              hipMemcpy(dyo, hyo.data(), nmat * 4, hipMemcpyHostToDevice) == hipSuccess);
        CHECK(mm_group(kc.type, dw, dcnt, nmat, nt, kc.rows, kc.cols, x16g, dxo, kc.cols, yg, dyo, kc.rows, nullptr));
        for (uint32_t m = 0; m < nmat; m++) {
          const std::vector<float> got = host_of(yg + (size_t) hyo[m], (size_t) nt * kc.rows);
          CHECK(std::memcmp(got.data(), &ref_g[(size_t) m * ntok * kc.rows], got.size() * 4) == 0);
          if (kc.eq_tok) {
            CHECK(mm_tokens(kc.type, hw[m], kc.rows, yr, kc.rows, nullptr, 0, nullptr, 0, kc.cols,
                            xd + (size_t) m * ntok * kc.cols, kc.cols, nt, x16r, ovf, false, nullptr));
            const std::vector<float> want = host_of(yr, (size_t) nt * kc.rows);
            CHECK(std::memcmp(got.data(), want.data(), got.size() * 4) == 0);
          }
        }
        CHECK(hipMemset(yg, 0xff, (size_t) nmat * nt * kc.rows * 4) == hipSuccess);
        CHECK(mm_group_vram(kc.type, dw, dcnt, nmat, nt, kc.rows, kc.cols, x16g, dxo, kc.cols, yg, dyo, kc.rows, nullptr));
        for (uint32_t m = 0; m < nmat; m++) {
          const std::vector<float> got = host_of(yg + (size_t) hyo[m], (size_t) nt * kc.rows);
          CHECK(std::memcmp(got.data(), &ref_g[(size_t) m * ntok * kc.rows], got.size() * 4) == 0);
        }
        // xoff == NULL past one tile (group_rm, group_gemm past 64): every matrix reads x16 from 0, the bits of
        // explicit zero offsets
        const std::vector<uint32_t> zeros(nmat, 0u);
        CHECK(hipMemcpy(dxo, zeros.data(), nmat * 4, hipMemcpyHostToDevice) == hipSuccess);
        CHECK(mm_group(kc.type, dw, dcnt, nmat, nt, kc.rows, kc.cols, x16g, dxo, kc.cols, yg, dyo, kc.rows, nullptr));
        const std::vector<float> want0 = host_of(yg, (size_t) nmat * nt * kc.rows);
        CHECK(hipMemset(yg, 0xff, (size_t) nmat * nt * kc.rows * 4) == hipSuccess);
        CHECK(mm_group(kc.type, dw, dcnt, nmat, nt, kc.rows, kc.cols, x16g, nullptr, kc.cols, yg, dyo, kc.rows, nullptr));
        const std::vector<float> got0 = host_of(yg, (size_t) nmat * nt * kc.rows);
        CHECK(std::memcmp(got0.data(), want0.data(), got0.size() * 4) == 0);
      }
      if (kc.type == 60u) {
        // FP8_128: xoff == NULL (shared single-token x16) + mm_group_pair (Short W=4 at 512, Tuned W=8 at 2048)
        const void** dw1 = nullptr;
        float* yg1 = nullptr;
        CHECK(hipMalloc(&dw1, nmat * sizeof(void*)) == hipSuccess &&
              hipMalloc(&yg1, (size_t) nmat * ntok * kc.rows * 4) == hipSuccess);
        std::vector<const void*> hw1(nmat);
        for (uint32_t m = 0; m < nmat; m++) hw1[m] = hw[(m + 1) % nmat];
        CHECK(hipMemcpy(dw1, hw1.data(), nmat * sizeof(void*), hipMemcpyHostToDevice) == hipSuccess);
        // xoff == NULL with shared x16r (token 0 of xd) on both mm_group and mm_group_pair
        std::vector<int32_t> ones(nmat, 1);
        for (uint32_t m = 0; m < nmat; m++) hyo[m] = m * kc.rows;
        CHECK(mm_x16(xd, kc.cols, 1, kc.cols, x16r, ovf, nullptr));
        CHECK(hipMemcpy(dcnt, ones.data(), nmat * 4, hipMemcpyHostToDevice) == hipSuccess &&
              hipMemcpy(dyo, hyo.data(), nmat * 4, hipMemcpyHostToDevice) == hipSuccess);
        CHECK(hipMemset(yg, 0xff, (size_t) nmat * kc.rows * 4) == hipSuccess &&
              hipMemset(yg1, 0xff, (size_t) nmat * kc.rows * 4) == hipSuccess);
        CHECK(mm_group(kc.type, dw, dcnt, nmat, 1, kc.rows, kc.cols, x16r, nullptr, kc.cols, yg, dyo, kc.rows, nullptr));
        std::vector<float> ref_shared((size_t) nmat * kc.rows);
        for (uint32_t m = 0; m < nmat; m++) {
          CHECK(mm_tokens(kc.type, hw[m], kc.rows, yr, kc.rows, nullptr, 0, nullptr, 0, kc.cols, xd, kc.cols, 1, x16g,
                          ovf, false, nullptr));
          const std::vector<float> want = host_of(yr, kc.rows), got = host_of(yg + (size_t) hyo[m], kc.rows);
          CHECK(got == want);
          std::memcpy(&ref_shared[(size_t) m * kc.rows], want.data(), kc.rows * 4);
        }
        CHECK(hipMemset(yg, 0xff, (size_t) nmat * kc.rows * 4) == hipSuccess &&
              hipMemset(yg1, 0xff, (size_t) nmat * kc.rows * 4) == hipSuccess);
        CHECK(mm_group_pair(kc.type, dw, dw1, dcnt, nmat, 1, kc.rows, kc.cols, x16r, nullptr, kc.cols, yg, yg1, dyo,
                            kc.rows, nullptr));
        for (uint32_t m = 0; m < nmat; m++) {
          const std::vector<float> g0 = host_of(yg + (size_t) hyo[m], kc.rows),
                                   g1 = host_of(yg1 + (size_t) hyo[m], kc.rows);
          CHECK(std::memcmp(g0.data(), &ref_shared[(size_t) m * kc.rows], kc.rows * 4) == 0);
          CHECK(std::memcmp(g1.data(), &ref_shared[(size_t) ((m + 1) % nmat) * kc.rows], kc.rows * 4) == 0);
        }
        // mm_group_pair with xoff != NULL across CT=1 (1, 7, 16) and fallback (17)
        for (uint32_t nt : {1u, 7u, 16u, 17u}) {
          const uint32_t nt16 = (nt + MM_TILE - 1) / MM_TILE * MM_TILE;
          std::vector<int32_t> hcnt(nmat, (int32_t) nt);
          for (uint32_t m = 0; m < nmat; m++) {
            hxo[m] = m * nt16 * kc.cols, hyo[m] = m * nt * kc.rows;
            CHECK(mm_x16(xd + (size_t) m * ntok * kc.cols, kc.cols, nt, kc.cols, (uint16_t*) x16g + (size_t) hxo[m],
                         ovf, nullptr));
          }
          CHECK(hipMemcpy(dcnt, hcnt.data(), nmat * 4, hipMemcpyHostToDevice) == hipSuccess &&
                hipMemcpy(dxo, hxo.data(), nmat * 4, hipMemcpyHostToDevice) == hipSuccess &&
                hipMemcpy(dyo, hyo.data(), nmat * 4, hipMemcpyHostToDevice) == hipSuccess);
          CHECK(hipMemset(yg, 0xff, (size_t) nmat * nt * kc.rows * 4) == hipSuccess &&
                hipMemset(yg1, 0xff, (size_t) nmat * nt * kc.rows * 4) == hipSuccess);
          CHECK(mm_group_pair(kc.type, dw, dw1, dcnt, nmat, nt, kc.rows, kc.cols, x16g, dxo, kc.cols, yg, yg1, dyo,
                              kc.rows, nullptr));
          for (uint32_t m = 0; m < nmat; m++) {
            const std::vector<float> g0 = host_of(yg + (size_t) hyo[m], (size_t) nt * kc.rows),
                                     g1 = host_of(yg1 + (size_t) hyo[m], (size_t) nt * kc.rows);
            CHECK(std::memcmp(g0.data(), &ref_g[(size_t) m * ntok * kc.rows], g0.size() * 4) == 0);
            CHECK(mm_tokens(kc.type, hw1[m], kc.rows, yr, kc.rows, nullptr, 0, nullptr, 0, kc.cols,
                            xd + (size_t) m * ntok * kc.cols, kc.cols, nt, x16r, ovf, false, nullptr));
            const std::vector<float> want1 = host_of(yr, (size_t) nt * kc.rows);
            CHECK(g1 == want1);
          }
        }
        CHECK(hipFree(dw1) == hipSuccess && hipFree(yg1) == hipSuccess);
        std::printf("  mm_group_pair + xoff==NULL %s %ux%u: bit-exact at 1/7/16/17 tokens\n", kc.name, kc.rows, kc.cols);
      }
      CHECK(hipFree(wd) == hipSuccess && hipFree(xd) == hipSuccess && hipFree(yg) == hipSuccess &&
            hipFree(yr) == hipSuccess && hipFree(x16g) == hipSuccess && hipFree(x16r) == hipSuccess &&
            hipFree(ovf) == hipSuccess && hipFree(dw) == hipSuccess && hipFree(dcnt) == hipSuccess &&
            hipFree(dxo) == hipSuccess && hipFree(dyo) == hipSuccess);
      std::printf("  mm_group %s %ux%u: bit-exact at 17..160 tokens (xoff NULL too)\n", kc.name, kc.rows, kc.cols);
    }
  }
  {  // Synthetic 0-ULP parity for Q4_0 mm_run/mm_run2 (kernel_n8, CT=1..4, RawRun gemm) and Q8_0 mm_group (cols<=1024)
    constexpr uint32_t R = 256u, C = 512u, NMAX = 128u;
    const uint64_t mat_b = (uint64_t) R * (C / 32u) * 18u;
    std::vector<uint8_t> hw(2u * mat_b);
    for (uint64_t b = 0; b < 2u * R * (C / 32u); b++) {
      uint8_t* p = hw.data() + b * 18u;
      const uint16_t d = (uint16_t) (((b & 1u) ? 0x8000u : 0u) | (0x2400u + (b & 0x03FFu)));
      std::memcpy(p, &d, 2);
      for (int j = 2; j < 18; j++) p[j] = (uint8_t) ((b * 37u + (uint64_t) j * 13u) & 0xFFu);
    }
    std::vector<float> hx((size_t) NMAX * C);
    for (float& v : hx) v = uniform() * 0.5f;
    uint8_t* dw = nullptr;
    float *dx = nullptr, *yr0 = nullptr, *yr1 = nullptr, *yg0 = nullptr, *yg1 = nullptr;
    void* dx16 = nullptr;
    int32_t* dov = nullptr;
    CHECK(hipMalloc(&dw, hw.size()) == hipSuccess && hipMemcpy(dw, hw.data(), hw.size(), hipMemcpyHostToDevice) == hipSuccess);
    CHECK(hipMalloc(&dx, hx.size() * 4) == hipSuccess && hipMemcpy(dx, hx.data(), hx.size() * 4, hipMemcpyHostToDevice) == hipSuccess);
    CHECK(hipMalloc(&dx16, (size_t) NMAX * C * 2) == hipSuccess && hipMalloc(&dov, 4) == hipSuccess && hipMemset(dov, 0, 4) == hipSuccess);
    CHECK(hipMalloc(&yr0, (size_t) NMAX * R * 4) == hipSuccess && hipMalloc(&yr1, (size_t) NMAX * R * 4) == hipSuccess);
    CHECK(hipMalloc(&yg0, (size_t) NMAX * R * 4) == hipSuccess && hipMalloc(&yg1, (size_t) NMAX * R * 4) == hipSuccess);
    CHECK(mm_x16(dx, C, NMAX, C, dx16, dov, nullptr));
    // Reference: 16-token tiles via kernel<kQ4_0, Shape<128,4,8>, 1> (every token's bits independent of batch)
    for (uint32_t t0 = 0; t0 < NMAX; t0 += 16u) {
      CHECK(mm_tokens(2u, dw, R, yr0 + (size_t) t0 * R, R, dw + mat_b, R, yr1 + (size_t) t0 * R, R, C,
                      dx + (size_t) t0 * C, C, 16u, dx16, dov, false, nullptr));
    }
    CHECK(mm_x16(dx, C, NMAX, C, dx16, dov, nullptr));
    const std::vector<float> ref0 = host_of(yr0, (size_t) NMAX * R), ref1 = host_of(yr1, (size_t) NMAX * R);
    for (uint32_t nt : {1u, 4u, 7u, 8u, 16u, 32u, 64u, 80u, 128u}) {
      CHECK(hipMemset(yg0, 0x5A, (size_t) nt * R * 4) == hipSuccess && hipMemset(yg1, 0x5A, (size_t) nt * R * 4) == hipSuccess);
      CHECK(mm_run(2u, dw, R, C, dx16, nt, yg0, R, nullptr));
      CHECK(std::memcmp(host_of(yg0, (size_t) nt * R).data(), ref0.data(), (size_t) nt * R * 4) == 0);
      CHECK(mm_run2(2u, dw, R, yg0, R, dw + mat_b, R, yg1, R, C, dx16, nt, nullptr));
      CHECK(std::memcmp(host_of(yg0, (size_t) nt * R).data(), ref0.data(), (size_t) nt * R * 4) == 0);
      CHECK(std::memcmp(host_of(yg1, (size_t) nt * R).data(), ref1.data(), (size_t) nt * R * 4) == 0);
    }
    for (void* p : {(void*) dw, (void*) dx, (void*) dx16, (void*) dov, (void*) yr0, (void*) yr1, (void*) yg0, (void*) yg1})
      CHECK(hipFree(p) == hipSuccess);
    // Also exercise tall Q4_0 rows >= 8192 multi-stream DFly2.1 dispatch (N=8, 16, 32, 64)
    {
      constexpr uint32_t TR = 8192u, TC = 128u, TN = 64u;
      std::vector<uint8_t> thw((size_t) TR * (TC / 32u) * 18u);
      for (uint64_t b = 0; b < (uint64_t) TR * (TC / 32u); b++) {
        uint8_t* p = thw.data() + b * 18u;
        const uint16_t d = (uint16_t) (((b & 1u) ? 0x8000u : 0u) | (0x2400u + (b & 0x03FFu)));
        std::memcpy(p, &d, 2);
        for (int j = 2; j < 18; j++) p[j] = (uint8_t) ((b * 29u + (uint64_t) j * 17u) & 0xFFu);
      }
      std::vector<float> thx((size_t) TN * TC);
      for (float& v : thx) v = uniform() * 0.5f;
      uint8_t* tdw = nullptr;
      float *tdx = nullptr, *tyr = nullptr, *tyg = nullptr;
      void* tdx16 = nullptr;
      int32_t* tdov = nullptr;
      CHECK(hipMalloc(&tdw, thw.size()) == hipSuccess && hipMemcpy(tdw, thw.data(), thw.size(), hipMemcpyHostToDevice) == hipSuccess);
      CHECK(hipMalloc(&tdx, thx.size() * 4) == hipSuccess && hipMemcpy(tdx, thx.data(), thx.size() * 4, hipMemcpyHostToDevice) == hipSuccess);
      CHECK(hipMalloc(&tdx16, (size_t) TN * TC * 2) == hipSuccess && hipMalloc(&tdov, 4) == hipSuccess && hipMemset(tdov, 0, 4) == hipSuccess);
      CHECK(hipMalloc(&tyr, (size_t) TN * TR * 4) == hipSuccess && hipMalloc(&tyg, (size_t) TN * TR * 4) == hipSuccess);
      for (uint32_t t0 = 0; t0 < TN; t0 += 16u)
        CHECK(mm_tokens(2u, tdw, TR, tyr + (size_t) t0 * TR, TR, nullptr, 0, nullptr, 0, TC,
                        tdx + (size_t) t0 * TC, TC, 16u, tdx16, tdov, false, nullptr));
      CHECK(mm_x16(tdx, TC, TN, TC, tdx16, tdov, nullptr));
      const std::vector<float> tref = host_of(tyr, (size_t) TN * TR);
      for (uint32_t nt : {8u, 16u, 32u, 48u, 64u}) {
        CHECK(hipMemset(tyg, 0x5A, (size_t) nt * TR * 4) == hipSuccess);
        CHECK(mm_run(2u, tdw, TR, TC, tdx16, nt, tyg, TR, nullptr));
        CHECK(std::memcmp(host_of(tyg, (size_t) nt * TR).data(), tref.data(), (size_t) nt * TR * 4) == 0);
      }
      for (void* p : {(void*) tdw, (void*) tdx, (void*) tdx16, (void*) tdov, (void*) tyr, (void*) tyg})
        CHECK(hipFree(p) == hipSuccess);
    }
    std::printf("  Q4_0 mm_run/mm_run2 (1..128 tok + tall 8192x128 N=8..64): 0-ULP bit-exact\n");
  }
  attn_x16();
  bf16_case();
  batch_case();
  group_swiglu_case();
  swiglu_nan_case();
  q5kr_case();
  char err[OSMOS_ERR] = "";
  if (which != TestModel::kNone) {
    Gguf* g = test_open_model(path, which, err);
    CHECK(g);
    for (size_t i = 0; i < n_shapes; i++) shape(g, shapes[i]);
    gguf_destroy(g);
  } else {
    std::printf("  ds1017 / UD-IQ1_M's shapes skipped: not on this machine\n");
  }
  char qpath[512];
  std::snprintf(qpath, sizeof qpath, kQwenFirst, std::getenv("HOME") ? std::getenv("HOME") : "");
  if (Gguf* q = access(qpath, R_OK) ? nullptr : gguf_create(qpath, err)) {
    for (const Shape& sh : kQwenShapes) shape(q, sh);
    gguf_destroy(q);
  } else {
    std::printf("  Qwen3.8's shapes skipped: no %s\n", qpath);
  }
  std::snprintf(qpath, sizeof qpath, kQwenQ4, std::getenv("HOME") ? std::getenv("HOME") : "");
  if (Gguf* q = access(qpath, R_OK) ? nullptr : gguf_create(qpath, err)) {
    for (const Shape& sh : kQwenQ4Shapes) shape(q, sh);
    gguf_destroy(q);
  } else {
    std::printf("  Qwen3.8 UD-Q4_K_XL's shapes skipped: no %s\n", qpath);
  }
  std::snprintf(qpath, sizeof qpath, kQwen4Gsq, std::getenv("HOME") ? std::getenv("HOME") : "");
  if (Gguf* q = access(qpath, R_OK) ? nullptr : gguf_header(qpath, err)) {
    std::printf("  Qwen4-35B-A3B GSQ-RCO IQ3_XXS:\n");
    for (const Shape& sh : kQwen4GsqShapes) shape(q, sh);
    gguf_destroy(q);
  } else {
    std::printf("  Qwen4-35B-A3B GSQ-RCO's shapes skipped: no %s\n", qpath);
  }
  std::snprintf(qpath, sizeof qpath, kVibes, std::getenv("HOME") ? std::getenv("HOME") : "");
  if (Gguf* q = access(qpath, R_OK) ? nullptr : gguf_create(qpath, err)) {
    std::printf("  osmos1.7b (Q4_0):\n");
    for (const Shape& sh : kVibesShapes) shape(q, sh);
    gguf_destroy(q);
  } else {
    std::printf("  osmos1.7b's shapes skipped: no %s\n", qpath);
  }
  for (const auto& m : {std::make_pair(kInk1, std::make_pair(kInk1Shapes, sizeof kInk1Shapes / sizeof *kInk1Shapes)),
                        std::make_pair(kInk9, std::make_pair(kInk9Shapes, sizeof kInk9Shapes / sizeof *kInk9Shapes))}) {
    std::snprintf(qpath, sizeof qpath, m.first, std::getenv("HOME") ? std::getenv("HOME") : "");
    if (Gguf* q = access(qpath, R_OK) ? nullptr : gguf_create(qpath, err)) {
      std::printf("  Inkling-2-Small's reference, %s:\n", std::strrchr(qpath, '/') + 1);
      for (size_t i = 0; i < m.second.second; i++) shape(q, m.second.first[i]);
      gguf_destroy(q);
    } else {
      std::printf("  Inkling-2-Small's reference (%s): not on this machine, its shapes not checked\n",
                  std::strrchr(qpath, '/') + 1);
    }
  }
  std::snprintf(qpath, sizeof qpath, kUdX2, std::getenv("HOME") ? std::getenv("HOME") : "");
  if (Gguf* q = access(qpath, R_OK) ? nullptr : gguf_create(qpath, err)) {
    for (const Shape& sh : kUdX2Shapes) shape(q, sh);
    gguf_destroy(q);
  } else {
    std::printf("  DeepSeek UD-IQ2_XXS's shapes skipped: no %s\n", qpath);
  }
  std::snprintf(qpath, sizeof qpath, kHy4, std::getenv("HOME") ? std::getenv("HOME") : "");
  if (Gguf* q = access(qpath, R_OK) ? nullptr : gguf_create(qpath, err)) {
    std::printf("  Hy4-flash (Q8_0 short rows):\n");
    for (const Shape& sh : kHy4Shapes) shape(q, sh);
    gguf_destroy(q);
  } else {
    std::printf("  Hy4-flash's shapes skipped: no %s\n", qpath);
  }
  std::snprintf(qpath, sizeof qpath, kRef, std::getenv("HOME") ? std::getenv("HOME") : "");
  if (Gguf* q = access(qpath, R_OK) ? nullptr : gguf_header(qpath, err)) {
    for (const Shape& sh : kRefShapes) shape(q, sh);
    gguf_destroy(q);
  } else {
    std::printf("  the reference's MXFP4 shapes skipped: no %s\n", qpath);
  }
  std::printf("[test_mm_gpu] ok: every token the same bits alone, among 16, among 16 reversed, and among 33, 64 and "
              "%d (at its place and at another); a pair in one launch each its own bits; Q5_K repacked its bits\n",
              kBig);
  return 0;
}
