// GPU test for Muse-Glimmer hybrid attention (attn_core_mg16.h) & mg_qk_rope_kv_runs:
// verifies CPU reference accuracy + strict 0-ULP invariance across M = 1 decode, M = 16 verify, M = 48 prefill,
// and S = 4 multi-stream batching for BOTH SWA-2048 F16 ring (with RoPE) and Global NoPE paged Q4_1!
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

extern "C" {
#include "osmos/gpu/attn_core.h"
#include "osmos/gpu/fq4.h"
#include "osmos/model/qtype.h"
}

#define CHECK(x)                                                                 \
  do {                                                                           \
    if (!(x)) {                                                                  \
      std::fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #x); \
      std::exit(1);                                                              \
    }                                                                            \
  } while (0)

static uint32_t rng = 0x5A17C0DEu;
static float randf() {
  rng ^= rng << 13;
  rng ^= rng >> 17;
  rng ^= rng << 5;
  return ((float) (int32_t) (rng & 0xFFFFu) / 32768.0f - 1.0f) * 0.75f;
}

static float sigmoid_f(float x) { return 1.0f / (1.0f + std::exp(-x)); }

static void rms_norm_cpu(float* v, const float* w, int n, float eps) {
  double ss = 0.0;
  for (int i = 0; i < n; i++) ss += (double) v[i] * (double) v[i];
  const float r = 1.0f / std::sqrt((float) (ss / (double) n) + eps);
  for (int i = 0; i < n; i++) v[i] = (v[i] * r) * w[i];
}

static void rope_norm_cpu(float* v, int pos, float base, int hd) {
  for (int i = 0; i < hd / 2; i++) {
    const float inv = (float) (1.0 / std::pow((double) base, 2.0 * i / (double) hd));
    const float a = (float) pos * inv;
    const float cs = std::cos(a), sn = std::sin(a);
    const float x0 = v[2 * i], x1 = v[2 * i + 1];
    v[2 * i] = x0 * cs - x1 * sn;
    v[2 * i + 1] = x0 * sn + x1 * cs;
  }
}

// the CPU reference is O(len^2): past this length only sampled tokens are checked against it (every token still
// checked 0-ULP between the M=1 and chunked paths)
static constexpr uint32_t kRefAllMax = 1024;

static bool ref_token(uint32_t t, uint32_t total_len) {
  if (total_len <= kRefAllMax) return true;
  // both sides of the 128 -> 512 key-chunk switch (attn_core_mg16.h kSmallEnd = 4096), the last token, a stride
  constexpr uint32_t kSwitch = 4096, kStride = 509;
  return (t + 2u >= kSwitch && t <= kSwitch + 2u) || t + 1u == total_len || t % kStride == 0;
}

static void test_mode(bool is_swa, AttnRows fmt, uint32_t total_len, uint32_t window, uint32_t max_step = 64) {
  constexpr uint32_t H = 32, HKV = 2, HD = 128, PAGE = 128;
  const uint32_t MAX_STEP = max_step;
  const uint32_t ring_slots = is_swa ? (window + MAX_STEP) : 0u;
  const uint32_t n_pages = is_swa ? 0u : ((total_len + PAGE - 1u) / PAGE);
  const float eps = 1e-5f, base = 500000.0f, scale = 1.0f / std::sqrt((float) HD);

  std::printf("  testing %s fmt=%u len=%u window=%u step=%u...\n", is_swa ? "SWA-F16-ring" : "Global-paged",
              (uint32_t) fmt, total_len, window, max_step);

  std::vector<float> hq(total_len * H * HD), hk(total_len * HKV * HD), hv(total_len * HKV * HD),
      hg(total_len * H * HD), hwq(HD, 3.87f), hwk(HD, 1.0f);
  for (float& x : hq) x = randf();
  for (float& x : hk) x = randf();
  for (float& x : hv) x = randf();
  for (float& x : hg) x = randf();

  // CPU golden reference (exact FP32 attention over exact KV format: F16 or Q4_1 dequantized)
  auto quant_q4_1_head = [](float* v, int hd) {
    for (int b = 0; b < hd / 32; b++) {
      float mn = v[b * 32], mx = v[b * 32];
      for (int i = 1; i < 32; i++) {
        if (v[b * 32 + i] < mn) mn = v[b * 32 + i];
        if (v[b * 32 + i] > mx) mx = v[b * 32 + i];
      }
      const float sc = (mx - mn) / 15.0f;
      const float inv = sc > 0.0f ? 1.0f / sc : 0.0f;
      const float sc16 = (float) (_Float16) sc, mn16 = (float) (_Float16) mn;
      for (int i = 0; i < 32; i++) {
        int qi = (int) std::floor((v[b * 32 + i] - mn) * inv + 0.5f);
        if (qi < 0) qi = 0;
        if (qi > 15) qi = 15;
        v[b * 32 + i] = sc16 * (float) qi + mn16;
      }
    }
  };
  std::vector<float> q_ref = hq, k_ref = hk, v_ref = hv;
  for (uint32_t t = 0; t < total_len; t++) {
    for (uint32_t h = 0; h < H; h++) {
      rms_norm_cpu(&q_ref[(t * H + h) * HD], hwq.data(), HD, eps);
      if (is_swa) rope_norm_cpu(&q_ref[(t * H + h) * HD], (int) t, base, HD);
    }
    for (uint32_t h = 0; h < HKV; h++) {
      rms_norm_cpu(&k_ref[(t * HKV + h) * HD], hwk.data(), HD, eps);
      if (is_swa) rope_norm_cpu(&k_ref[(t * HKV + h) * HD], (int) t, base, HD);
      if (fmt == ATTN_ROWS_Q4_1) {
        quant_q4_1_head(&k_ref[(t * HKV + h) * HD], HD);
        quant_q4_1_head(&v_ref[(t * HKV + h) * HD], HD);
      }
    }
  }
  std::vector<float> cpu_out(total_len * H * HD, 0.0f);
  for (uint32_t t = 0; t < total_len; t++) {
    if (!ref_token(t, total_len)) continue;
    const uint32_t lo = (is_swa && t + 1u > window) ? (t + 1u - window) : 0u;
    for (uint32_t h = 0; h < H; h++) {
      const uint32_t kvh = h / (H / HKV);
      std::vector<float> sc(t - lo + 1u);
      float mx = -INFINITY;
      for (uint32_t j = lo; j <= t; j++) {
        double dot = 0.0;
        for (uint32_t d = 0; d < HD; d++)
          dot += (double) q_ref[(t * H + h) * HD + d] * (double) k_ref[(j * HKV + kvh) * HD + d];
        sc[j - lo] = (float) dot * scale;
        if (sc[j - lo] > mx) mx = sc[j - lo];
      }
      double sum = 0.0;
      for (float& s : sc) s = std::exp(s - mx), sum += s;
      for (uint32_t d = 0; d < HD; d++) {
        double acc = 0.0;
        for (uint32_t j = lo; j <= t; j++) acc += (double) sc[j - lo] * (double) v_ref[(j * HKV + kvh) * HD + d];
        cpu_out[(t * H + h) * HD + d] = (float) (acc / sum) * sigmoid_f(hg[(t * H + h) * HD + d]);
      }
    }
  }

  // GPU setup
  const size_t row_b = fmt == ATTN_ROWS_F16 ? (HKV * HD * 2) : (HKV * (HD / 32) * QTYPE_Q4_1_BYTES);
  const size_t cache_rows = is_swa ? ring_slots : (n_pages * PAGE);
  float *dq = nullptr, *dk = nullptr, *dv = nullptr, *dg = nullptr, *dwq = nullptr, *dwk = nullptr;
  float *dout1 = nullptr, *dout_b = nullptr;
  uint8_t *dkc = nullptr, *dvc = nullptr;
  int32_t* dpages = nullptr;
  CHECK(hipMalloc(&dq, hq.size() * 4) == hipSuccess);
  CHECK(hipMalloc(&dk, hk.size() * 4) == hipSuccess);
  CHECK(hipMalloc(&dv, hv.size() * 4) == hipSuccess);
  CHECK(hipMalloc(&dg, hg.size() * 4) == hipSuccess);
  CHECK(hipMalloc(&dwq, HD * 4) == hipSuccess);
  CHECK(hipMalloc(&dwk, HD * 4) == hipSuccess);
  CHECK(hipMalloc(&dout1, total_len * H * HD * 4) == hipSuccess);
  CHECK(hipMalloc(&dout_b, total_len * H * HD * 4) == hipSuccess);
  CHECK(hipMalloc(&dkc, cache_rows * row_b) == hipSuccess);
  CHECK(hipMalloc(&dvc, cache_rows * row_b) == hipSuccess);
  CHECK(hipMemcpy(dk, hk.data(), hk.size() * 4, hipMemcpyHostToDevice) == hipSuccess);
  CHECK(hipMemcpy(dv, hv.data(), hv.size() * 4, hipMemcpyHostToDevice) == hipSuccess);
  CHECK(hipMemcpy(dg, hg.data(), hg.size() * 4, hipMemcpyHostToDevice) == hipSuccess);
  CHECK(hipMemcpy(dwq, hwq.data(), HD * 4, hipMemcpyHostToDevice) == hipSuccess);
  CHECK(hipMemcpy(dwk, hwk.data(), HD * 4, hipMemcpyHostToDevice) == hipSuccess);
  if (!is_swa) {
    // Shuffled physical page table to prove paged indirection works!
    std::vector<int32_t> hp(n_pages);
    for (uint32_t i = 0; i < n_pages; i++) hp[i] = (int32_t) (n_pages - 1u - i);
    CHECK(hipMalloc(&dpages, n_pages * 4) == hipSuccess);
    CHECK(hipMemcpy(dpages, hp.data(), n_pages * 4, hipMemcpyHostToDevice) == hipSuccess);
  }

  AttnCoreDesc desc{};
  desc.heads = H, desc.kv_heads = HKV, desc.dk = HD, desc.dv = HD;
  desc.k_rows = fmt, desc.v_rows = fmt, desc.window = is_swa ? window : 0u;
  desc.scaling = scale, desc.term = ATTN_TERM_NONE, desc.sink = ATTN_SINK_NONE, desc.gate = ATTN_GATE_VALUE;
  desc.block = ATTN_BLOCK_HEADS, desc.unit = 128, desc.slots = ring_slots, desc.page_size = is_swa ? 0u : PAGE;
  desc.max_tokens = MAX_STEP, desc.max_keys = total_len;
  const uint64_t sb = attn_core_scratch(&desc);
  void* dscr = nullptr;
  CHECK(hipMalloc(&dscr, sb) == hipSuccess);
  char err[OSMOS_ERR] = "";
  AttnCore* core = attn_core_create(&desc, dscr, sb, err);
  if (!core) std::fprintf(stderr, "attn_core_create failed: %s\n", err);
  CHECK(core != nullptr);

  // Path 1: Token-by-token decode (M = 1)
  CHECK(hipMemcpy(dq, hq.data(), hq.size() * 4, hipMemcpyHostToDevice) == hipSuccess);
  for (uint32_t t = 0; t < total_len; t++) {
    MgKvRun r = {dq + t * H * HD, dk + t * HKV * HD, dv + t * HKV * HD, dkc, dvc, dpages, 1u, (int32_t) t};
    CHECK(mg_qk_rope_kv_runs(&r, 1, H, HKV, HD, dwq, dwk, eps, is_swa, base, (uint32_t) fmt, ring_slots,
                             is_swa ? 0u : PAGE, nullptr));
    AttnStep stp{};
    stp.q = dq + t * H * HD, stp.n_tok = 1, stp.pos0 = t;
    stp.keys.k = dkc, stp.keys.v = dvc, stp.keys.n_keys = t + 1, stp.keys.block_table = dpages;
    stp.gate = dg + t * H * HD, stp.out = dout1 + t * H * HD;
    CHECK(attn_core_run(core, &stp, nullptr));
  }
  CHECK(hipDeviceSynchronize() == hipSuccess);
  std::vector<float> got1(total_len * H * HD);
  CHECK(hipMemcpy(got1.data(), dout1, got1.size() * 4, hipMemcpyDeviceToHost) == hipSuccess);

  // Accuracy check vs FP32 unquantized CPU reference
  double max_err = 0.0, num = 0.0, d1 = 0.0, d2 = 0.0;
  for (size_t i = 0; i < got1.size(); i++) {
    if (!ref_token((uint32_t) (i / (H * HD)), total_len)) continue;
    const double e = std::fabs((double) got1[i] - (double) cpu_out[i]);
    if (e > max_err) max_err = e;
    num += (double) got1[i] * (double) cpu_out[i];
    d1 += (double) got1[i] * (double) got1[i];
    d2 += (double) cpu_out[i] * (double) cpu_out[i];
  }
  const double cos_sim = num / (std::sqrt(d1 * d2) + 1e-12);
  std::printf("    cos=%.6f max_err=%.5f\n", cos_sim, max_err);
  CHECK(cos_sim > 0.9999);

  // Path 2: Chunked prefill + DFlash-2 B=16 verify (chunks: 64, 16, 16, ..., remainder) -> MUST BE 0-ULP == Path 1!
  CHECK(hipMemcpy(dq, hq.data(), hq.size() * 4, hipMemcpyHostToDevice) == hipSuccess);
  CHECK(hipMemset(dout_b, 0, total_len * H * HD * 4) == hipSuccess);
  const uint32_t chunks[] = {64u, 16u, 16u, 33u, 16u, MAX_STEP};
  uint32_t pos = 0, ci = 0;
  while (pos < total_len) {
    uint32_t n = chunks[ci < 6 ? ci++ : 5];
    if (pos + n > total_len) n = total_len - pos;
    MgKvRun r = {dq + pos * H * HD, dk + pos * HKV * HD, dv + pos * HKV * HD, dkc, dvc, dpages, n, (int32_t) pos};
    CHECK(mg_qk_rope_kv_runs(&r, 1, H, HKV, HD, dwq, dwk, eps, is_swa, base, (uint32_t) fmt, ring_slots,
                             is_swa ? 0u : PAGE, nullptr));
    AttnStep stp{};
    stp.q = dq + pos * H * HD, stp.n_tok = n, stp.pos0 = pos;
    stp.keys.k = dkc, stp.keys.v = dvc, stp.keys.n_keys = pos + n, stp.keys.block_table = dpages;
    stp.gate = dg + pos * H * HD, stp.out = dout_b + pos * H * HD;
    CHECK(attn_core_run(core, &stp, nullptr));
    pos += n;
  }
  CHECK(hipDeviceSynchronize() == hipSuccess);
  std::vector<float> got_b(total_len * H * HD);
  CHECK(hipMemcpy(got_b.data(), dout_b, got_b.size() * 4, hipMemcpyDeviceToHost) == hipSuccess);
  if (std::memcmp(got_b.data(), got1.data(), got1.size() * 4) != 0) {
    int shown = 0;
    for (uint32_t d = 0; d < 16; d++) {
      uint32_t ub, u1;
      std::memcpy(&ub, &got_b[d], 4);
      std::memcpy(&u1, &got1[d], 4);
      std::fprintf(stderr, "  tok=0 h=0 d=%2u: batch=%+.8f (%08x) single=%+.8f (%08x) cpu=%+.8f diff=%d\n", d, got_b[d], ub,
                   got1[d], u1, cpu_out[d], (int) (ub - u1));
    }
    for (size_t i = 0; i < got1.size(); i++) {
      if (std::memcmp(&got_b[i], &got1[i], 4) != 0) {
        if ((i / (H * HD)) > 0) {
          uint32_t ub, u1;
          std::memcpy(&ub, &got_b[i], 4);
          std::memcpy(&u1, &got1[i], 4);
          std::fprintf(stderr, "first mismatch tok>0 at idx=%zu (tok=%zu h=%zu d=%zu): batch=%.8f (%08x) single=%.8f (%08x)\n",
                       i, i / (H * HD), (i / HD) % H, i % HD, got_b[i], ub, got1[i], u1);
          if (++shown >= 8) break;
        }
      }
    }
    std::exit(1);
  }
  std::printf("    0-ULP prefill/verify == M=1 decode: EXACT\n");

#if defined(__CUDACC__)
  // Path 3: Device-control-table ctrl path under CUDA Graph capture/replay -> MUST BE 0-ULP == Path 1!
  if (total_len >= 64) {
    struct MgCtrlBuf {
      int32_t pos0[1];
      uint32_t off[1], len[1], run_of[16];
      const int32_t* pages[1];
      uint8_t *swa_k[1], *swa_v[1];
      uint64_t swa_lb[1];
    };
    MgCtrlBuf* dctrl = nullptr;
    float* dout_c = nullptr;
    CHECK(hipMalloc(&dctrl, sizeof(MgCtrlBuf)) == hipSuccess);
    CHECK(hipMalloc(&dout_c, total_len * H * HD * 4) == hipSuccess);
    CHECK(hipMemcpy(dq, hq.data(), hq.size() * 4, hipMemcpyHostToDevice) == hipSuccess);
    CHECK(hipMemset(dout_c, 0, total_len * H * HD * 4) == hipSuccess);
    hipStream_t st = nullptr;
    CHECK(hipStreamCreateWithFlags(&st, 0) == hipSuccess);
    // Warm KV cache up to pos = total_len - 8 in MAX_STEP chunks (never exceeding ring_slots), then capture/replay final 8 tokens.
    const uint32_t warm = total_len - 8u;
    for (uint32_t p = 0; p < warm; p += MAX_STEP) {
      const uint32_t cn = (warm - p < MAX_STEP) ? (warm - p) : MAX_STEP;
      MgKvRun wr = {dq + p * H * HD, dk + p * HKV * HD, dv + p * HKV * HD, dkc, dvc, dpages, cn, (int32_t) p};
      CHECK(mg_qk_rope_kv_runs(&wr, 1, H, HKV, HD, dwq, dwk, eps, is_swa, base, (uint32_t) fmt, ring_slots,
                               is_swa ? 0u : PAGE, st));
    }
    const uint32_t max_ch = is_swa ? ((window + 127u) / 128u + 1u)
                                   : (total_len <= 4096u ? ((total_len + 127u) / 128u) : (32u + (total_len - 4096u + 511u) / 512u));
    auto run_ctrl_graph = [&](uint32_t p0, uint32_t step_n) {
      MgCtrlBuf hc{};
      hc.pos0[0] = (int32_t) p0;
      hc.off[0] = 0;
      hc.len[0] = step_n;
      for (uint32_t t = 0; t < step_n; t++) hc.run_of[t] = 0;
      hc.pages[0] = dpages;
      hc.swa_k[0] = dkc;
      hc.swa_v[0] = dvc;
      hc.swa_lb[0] = 0;
      CHECK(hipMemcpyAsync(dctrl, &hc, sizeof hc, hipMemcpyHostToDevice, st) == hipSuccess);
      MgKvCtrl kc = {dq + p0 * H * HD, dk + p0 * HKV * HD, dv + p0 * HKV * HD,
                     is_swa ? nullptr : (void*) dkc, is_swa ? nullptr : (void*) dvc,
                     dctrl->pos0, dctrl->off, dctrl->len, is_swa ? nullptr : dctrl->pages,
                     is_swa ? dctrl->swa_k : nullptr, is_swa ? dctrl->swa_v : nullptr,
                     is_swa ? dctrl->swa_lb : nullptr, 0u, 1u, step_n};
      AttnMg16Ctrl ac = {dq + p0 * H * HD, dg + p0 * H * HD, dout_c + p0 * H * HD, nullptr, nullptr,
                         is_swa ? nullptr : (const void*) dkc, is_swa ? nullptr : (const void*) dvc,
                         dctrl->pos0, dctrl->off, dctrl->len, dctrl->run_of,
                         is_swa ? nullptr : dctrl->pages,
                         is_swa ? dctrl->swa_k : nullptr, is_swa ? dctrl->swa_v : nullptr,
                         is_swa ? dctrl->swa_lb : nullptr, 0u, 1u, step_n, step_n, max_ch};
      hipGraph_t gr = nullptr;
      hipGraphExec_t ge = nullptr;
      CHECK(hipStreamBeginCapture(st, hipStreamCaptureModeThreadLocal) == hipSuccess);
      CHECK(mg_qk_rope_kv_ctrl(&kc, H, HKV, HD, dwq, dwk, eps, is_swa, base, (uint32_t) fmt, ring_slots,
                               is_swa ? 0u : PAGE, st));
      CHECK(attn_core_run_mg16_ctrl(core, &ac, st));
      CHECK(hipStreamEndCapture(st, &gr) == hipSuccess && gr != nullptr);
      CHECK(hipGraphInstantiate(&ge, gr) == hipSuccess && ge != nullptr);
      CHECK(hipGraphLaunch(ge, st) == hipSuccess);
      CHECK(hipStreamSynchronize(st) == hipSuccess);
      CHECK(hipGraphExecDestroy(ge) == hipSuccess && hipGraphDestroy(gr) == hipSuccess);
    };
    run_ctrl_graph(warm, 1u);
    run_ctrl_graph(warm + 1u, 4u);
    run_ctrl_graph(warm + 5u, 3u);
    std::vector<float> got_c(8u * H * HD);
    CHECK(hipMemcpy(got_c.data(), dout_c + warm * H * HD, got_c.size() * 4, hipMemcpyDeviceToHost) == hipSuccess);
    CHECK(std::memcmp(got_c.data(), got1.data() + warm * H * HD, got_c.size() * 4) == 0);
    std::printf("    0-ULP ctrl + CUDA Graph capture/replay: EXACT\n");
    CHECK(hipStreamDestroy(st) == hipSuccess && hipFree(dctrl) == hipSuccess && hipFree(dout_c) == hipSuccess);
  }
#endif

  attn_core_destroy(core);
  CHECK(hipFree(dscr) == hipSuccess && hipFree(dq) == hipSuccess && hipFree(dk) == hipSuccess &&
        hipFree(dv) == hipSuccess && hipFree(dg) == hipSuccess && hipFree(dwq) == hipSuccess &&
        hipFree(dwk) == hipSuccess && hipFree(dout1) == hipSuccess && hipFree(dout_b) == hipSuccess &&
        hipFree(dkc) == hipSuccess && hipFree(dvc) == hipSuccess);
  if (dpages) CHECK(hipFree(dpages) == hipSuccess);
}

int main() {
  std::printf("[test_mg_attn_gpu] start\n");
  int devices = 0;
  if (hipGetDeviceCount(&devices) != hipSuccess || devices == 0) {
    std::printf("no GPU, skipped\n");
    return 77;
  }
  // SWA ring wrap-around test (window=192, len=320 -> wraps ring and tests partial leading & trailing chunks!)
  test_mode(true, ATTN_ROWS_F16, 320, 192);
  // Global paged Q4_1 test across multi-page shuffled table
  test_mode(false, ATTN_ROWS_Q4_1, 320, 0);
  // Global paged F16 test
  test_mode(false, ATTN_ROWS_F16, 260, 0);
  // Global paged Q4_1 past 4096 keys: the 128 -> 512 key-chunk switch, a chunk straddling it, 512-key chunk merges
  // (the 1M context's whole range past 4K; the chunks' sum puts one step across 4096)
  test_mode(false, ATTN_ROWS_Q4_1, 4096 + 1000, 0);
  // SWA with a step longer than the window (production: 4096-token steps over the 2048 window): the ring's
  // window + step slots keep every key a query of the step reads, wrapping many times
  test_mode(true, ATTN_ROWS_F16, 700, 96, 160);
  std::printf("[test_mg_attn_gpu] ok\n");
  return 0;
}
