// 0-ULP parity test for Qwen4 device-control kernels (DeltaNet, QK-KV, QSA, Attention) under eager and CUDA Graph replay
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

extern "C" {
#include "osmos/gpu/attn_core.h"
#include "osmos/gpu/q4x_ops.h"
}

#define CHECK(c)                                                              \
  do {                                                                        \
    if (!(c)) {                                                               \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c);       \
      std::exit(1);                                                           \
    }                                                                         \
  } while (0)

static float rng_f(uint32_t& s, float amp = 1.0f) {
  s = s * 1664525u + 1013904223u;
  return (((float) (s >> 8) / 8388608.0f) - 1.0f) * amp;
}

template <typename T>
static T* dev_alloc(size_t n) {
  T* p = nullptr;
  CHECK(hipMalloc(&p, (n ? n : 1u) * sizeof(T)) == hipSuccess);
  CHECK(hipMemset(p, 0, (n ? n : 1u) * sizeof(T)) == hipSuccess);
  return p;
}

template <typename T>
static T* dev_from(const std::vector<T>& v) {
  T* p = dev_alloc<T>(v.size());
  if (!v.empty()) CHECK(hipMemcpy(p, v.data(), v.size() * sizeof(T), hipMemcpyHostToDevice) == hipSuccess);
  return p;
}

template <typename T>
static std::vector<T> host_of(const T* p, size_t n) {
  std::vector<T> out(n);
  if (n) CHECK(hipMemcpy(out.data(), p, n * sizeof(T), hipMemcpyDeviceToHost) == hipSuccess);
  return out;
}

static void check_exact(const char* name, const void* a, const void* b, size_t bytes) {
  if (std::memcmp(a, b, bytes) != 0) {
    const uint8_t *pa = (const uint8_t*) a, *pb = (const uint8_t*) b;
    for (size_t i = 0; i < bytes; i++)
      if (pa[i] != pb[i]) {
        std::fprintf(stderr, "FAIL %s: first byte diff at %zu (%02x vs %02x)\n", name, i, pa[i], pb[i]);
        break;
      }
    std::exit(1);
  }
}

static void test_deltanet_ctrl(uint32_t n_runs, const uint32_t* lens, bool prep_gates, bool graph_replay) {
  constexpr uint32_t kKh = 16, kVh = 32, kDim = Q4X_SSM_STATE, kTaps = 4, kSlots = 9;
  constexpr uint32_t kCh = (2u * kKh + kVh) * kDim, kIn = kVh * kDim, kQkr = 2u * kKh * kDim;
  constexpr float kEps = 1e-6f;
  uint32_t n_tok = 0, max_len = 0;
  std::vector<uint32_t> off(n_runs), len(n_runs), cur(n_runs);
  for (uint32_t r = 0; r < n_runs; r++) {
    off[r] = n_tok, len[r] = lens[r], cur[r] = (r * 3u + 1u) % kSlots;
    n_tok += lens[r];
    if (lens[r] > max_len) max_len = lens[r];
  }
  uint32_t seed = 0x12345u + n_runs * 17u + max_len * 31u + (prep_gates ? 7u : 0u);
  std::vector<float> h_qkv(n_tok * kCh), h_al(n_tok * kVh), h_be(n_tok * kVh), h_z(n_tok * kIn);
  std::vector<float> h_cw(kCh * kTaps), h_dt(kVh), h_a(kVh), h_nw(kDim);
  for (float& v : h_qkv) v = rng_f(seed, 0.5f);
  for (float& v : h_al) v = rng_f(seed, 0.4f);
  for (float& v : h_be) v = rng_f(seed, 0.5f);
  for (float& v : h_z) v = rng_f(seed, 0.5f);
  for (float& v : h_cw) v = rng_f(seed, 0.3f);
  for (float& v : h_dt) v = rng_f(seed, 0.2f);
  for (float& v : h_a) v = -std::fabs(rng_f(seed, 0.5f)) - 0.1f;
  for (float& v : h_nw) v = 1.0f + rng_f(seed, 0.2f);

  float *d_qkv = dev_from(h_qkv), *d_al = dev_from(h_al), *d_be = dev_from(h_be), *d_z = dev_from(h_z);
  float *d_cw = dev_from(h_cw), *d_dt = dev_from(h_dt), *d_a = dev_from(h_a), *d_nw = dev_from(h_nw);
  float *d_cv_r = dev_alloc<float>(n_tok * kCh), *d_qk_r = dev_alloc<float>(n_tok * kQkr);
  float *d_g_r = dev_alloc<float>(n_tok * kVh), *d_b_r = dev_alloc<float>(n_tok * kVh);
  float *d_fo_r = dev_alloc<float>(n_tok * kIn);
  float *d_cv_c = dev_alloc<float>(n_tok * kCh), *d_qk_c = dev_alloc<float>(n_tok * kQkr);
  float *d_g_c = dev_alloc<float>(n_tok * kVh), *d_b_c = dev_alloc<float>(n_tok * kVh);
  float *d_fo_c = dev_alloc<float>(n_tok * kIn);
  const uint64_t x16_n = ((uint64_t) (n_tok + 15u) / 16u * 16u) * kIn;
  uint16_t *d_x16_r = dev_alloc<uint16_t>(x16_n), *d_x16_c = dev_alloc<uint16_t>(x16_n);
  int32_t *d_ovf_r = dev_alloc<int32_t>(1), *d_ovf_c = dev_alloc<int32_t>(1);

  std::vector<float*> conv_r(n_runs), conv_c(n_runs), ssm_r(n_runs), ssm_c(n_runs);
  const size_t conv_sz = (size_t) kSlots * (kTaps - 1u) * kCh;
  const size_t ssm_sz = (size_t) kSlots * kVh * kDim * kDim;
  for (uint32_t r = 0; r < n_runs; r++) {
    std::vector<float> hc(conv_sz), hs(ssm_sz);
    for (float& v : hc) v = rng_f(seed, 0.2f);
    for (float& v : hs) v = rng_f(seed, 0.1f);
    conv_r[r] = dev_from(hc), conv_c[r] = dev_from(hc);
    ssm_r[r] = dev_from(hs), ssm_c[r] = dev_from(hs);
  }
  if (!prep_gates) {
    CHECK(q4x_ssm_gates(d_al, d_be, d_dt, d_a, n_tok, kVh, d_g_r, d_b_r, nullptr));
    CHECK(q4x_ssm_gates(d_al, d_be, d_dt, d_a, n_tok, kVh, d_g_c, d_b_c, nullptr));
  }

  hipStream_t st = nullptr;
  CHECK(hipStreamCreateWithFlags(&st, 0) == hipSuccess);
  uint32_t *d_off = dev_from(off), *d_len = dev_from(len), *d_cur = dev_from(cur);
  float** d_conv = dev_from(conv_c);
  float** d_ssm = dev_from(ssm_c);

  const Q4xX16 sd_r = {d_x16_r, d_ovf_r, kIn, 0u};
  const Q4xX16 sd_c = {d_x16_c, d_ovf_c, kIn, 0u};
  const Q4xSsmPrepCtrl pc = {d_qkv, prep_gates ? d_al : nullptr, prep_gates ? d_be : nullptr, d_cv_c, d_qk_c,
                             prep_gates ? d_g_c : nullptr, prep_gates ? d_b_c : nullptr, d_conv, d_off, d_len, d_cur,
                             n_runs, max_len == 1u};
  const Q4xDeltaFusedCtrl dc = {d_cv_c, d_g_c, d_b_c, d_z, d_qk_c, d_fo_c, d_ssm, d_off, d_len, d_cur,
                                n_runs, n_tok, max_len};

  const int steps = graph_replay ? 3 : 1;
#ifdef OSMOS_HAS_CUDA_GRAPHS
  hipGraphExec_t ge = nullptr;
  if (graph_replay) {
    CHECK(hipStreamBeginCapture(st, hipStreamCaptureModeThreadLocal) == hipSuccess);
    CHECK(q4x_ssm_prep_ctrl(&pc, kKh, kVh, kDim, kTaps, d_cw, prep_gates ? d_dt : nullptr, prep_gates ? d_a : nullptr,
                            kEps, kSlots, st));
    CHECK(q4x_delta_fused_ctrl(&dc, kKh, kVh, kDim, kEps, kSlots, d_nw, &sd_c, st));
    hipGraph_t gr = nullptr;
    CHECK(hipStreamEndCapture(st, &gr) == hipSuccess && gr != nullptr);
    CHECK(hipGraphInstantiate(&ge, gr) == hipSuccess && ge != nullptr);
    CHECK(hipGraphDestroy(gr) == hipSuccess);
  }
#endif

  for (int it = 0; it < steps; it++) {
    std::vector<Q4xSsmPrepRun> pr(n_runs);
    std::vector<Q4xDeltaNormRun> dr(n_runs);
    for (uint32_t r = 0; r < n_runs; r++) {
      const uint64_t t0 = off[r];
      pr[r] = {d_qkv + t0 * kCh, prep_gates ? d_al + t0 * kVh : nullptr, prep_gates ? d_be + t0 * kVh : nullptr,
               conv_r[r], d_cv_r + t0 * kCh, d_qk_r + t0 * kQkr, prep_gates ? d_g_r + t0 * kVh : nullptr,
               prep_gates ? d_b_r + t0 * kVh : nullptr, len[r], cur[r]};
      dr[r] = {d_cv_r + t0 * kCh, d_g_r + t0 * kVh, d_b_r + t0 * kVh, d_z + t0 * kIn, d_qk_r + t0 * kQkr,
               ssm_r[r], d_fo_r + t0 * kIn, len[r], cur[r], (uint32_t) t0};
    }
    CHECK(q4x_ssm_prep_runs(pr.data(), n_runs, kKh, kVh, kDim, kTaps, d_cw, prep_gates ? d_dt : nullptr,
                            prep_gates ? d_a : nullptr, kEps, kSlots, st));
    CHECK(q4x_delta_fused_runs(dr.data(), n_runs, kKh, kVh, kDim, kEps, kSlots, true, d_nw, &sd_r, st));

    CHECK(hipMemcpyAsync(d_cur, cur.data(), n_runs * 4u, hipMemcpyHostToDevice, st) == hipSuccess);
#ifdef OSMOS_HAS_CUDA_GRAPHS
    if (graph_replay) {
      CHECK(hipGraphLaunch(ge, st) == hipSuccess);
    } else
#endif
    {
      CHECK(q4x_ssm_prep_ctrl(&pc, kKh, kVh, kDim, kTaps, d_cw, prep_gates ? d_dt : nullptr, prep_gates ? d_a : nullptr,
                              kEps, kSlots, st));
      CHECK(q4x_delta_fused_ctrl(&dc, kKh, kVh, kDim, kEps, kSlots, d_nw, &sd_c, st));
    }
    CHECK(hipStreamSynchronize(st) == hipSuccess);

    auto fo_r = host_of(d_fo_r, n_tok * kIn), fo_c = host_of(d_fo_c, n_tok * kIn);
    auto x16_r = host_of(d_x16_r, x16_n), x16_c = host_of(d_x16_c, x16_n);
    check_exact("deltanet fo", fo_r.data(), fo_c.data(), fo_r.size() * 4u);
    check_exact("deltanet x16", x16_r.data(), x16_c.data(), x16_r.size() * 2u);
    for (uint32_t r = 0; r < n_runs; r++) {
      auto cr = host_of(conv_r[r], conv_sz), cc = host_of(conv_c[r], conv_sz);
      auto sr = host_of(ssm_r[r], ssm_sz), sc = host_of(ssm_c[r], ssm_sz);
      check_exact("deltanet conv ring", cr.data(), cc.data(), conv_sz * 4u);
      check_exact("deltanet ssm ring", sr.data(), sc.data(), ssm_sz * 4u);
      cur[r] = (cur[r] + len[r]) % kSlots;
    }
  }

#ifdef OSMOS_HAS_CUDA_GRAPHS
  if (ge) CHECK(hipGraphExecDestroy(ge) == hipSuccess);
#endif
  CHECK(hipStreamDestroy(st) == hipSuccess);
  for (uint32_t r = 0; r < n_runs; r++) {
    CHECK(hipFree(conv_r[r]) == hipSuccess && hipFree(conv_c[r]) == hipSuccess);
    CHECK(hipFree(ssm_r[r]) == hipSuccess && hipFree(ssm_c[r]) == hipSuccess);
  }
  CHECK(hipFree(d_qkv) == hipSuccess && hipFree(d_al) == hipSuccess && hipFree(d_be) == hipSuccess &&
        hipFree(d_z) == hipSuccess && hipFree(d_cw) == hipSuccess && hipFree(d_dt) == hipSuccess &&
        hipFree(d_a) == hipSuccess && hipFree(d_nw) == hipSuccess && hipFree(d_cv_r) == hipSuccess &&
        hipFree(d_qk_r) == hipSuccess && hipFree(d_g_r) == hipSuccess && hipFree(d_b_r) == hipSuccess &&
        hipFree(d_fo_r) == hipSuccess && hipFree(d_cv_c) == hipSuccess && hipFree(d_qk_c) == hipSuccess &&
        hipFree(d_g_c) == hipSuccess && hipFree(d_b_c) == hipSuccess && hipFree(d_fo_c) == hipSuccess &&
        hipFree(d_x16_r) == hipSuccess && hipFree(d_x16_c) == hipSuccess && hipFree(d_ovf_r) == hipSuccess &&
        hipFree(d_ovf_c) == hipSuccess && hipFree(d_off) == hipSuccess && hipFree(d_len) == hipSuccess &&
        hipFree(d_cur) == hipSuccess && hipFree(d_conv) == hipSuccess && hipFree(d_ssm) == hipSuccess);
}

static void test_attn_qsa_ctrl(uint32_t n_runs, const int32_t* pos0_in, const uint32_t* lens, bool any_sparse) {
  constexpr uint32_t kH = 16, kKv = 2, kHd = Q4X_HEAD_DIM, kIxH = 4, kIxD = Q4X_IX_DIM;
  constexpr uint32_t kRatio = 4, kBlocks = 64, kPage = 128, kRingRows = 11;
  constexpr uint32_t kMaxCtx = 2048, kPagesPerSeq = kMaxCtx / kPage;
  constexpr uint64_t kQ = (uint64_t) kH * kHd, kKvW = (uint64_t) kKv * kHd;
  constexpr float kEps = 1e-6f;
  const uint64_t kv_row = q4x_kv_row_bytes((uint32_t) kKvW);
  const uint32_t total_pages = n_runs * kPagesPerSeq;
  const uint64_t kv_slab_bytes = (uint64_t) total_pages * kPage * kv_row;
  const uint64_t ixk_slab_floats = (uint64_t) total_pages * (kPage / kRatio) * kIxD;

  Q4xRope rope{};
  CHECK(q4x_rope(64, 32, 1000000.0f, 32768, 32768, Q4X_THETA_GGML, &rope));

  uint32_t n_tok = 0, max_len = 0, max_nv = 0;
  std::vector<int32_t> pos0(n_runs);
  std::vector<uint32_t> off(n_runs), len(n_runs), nv_last(n_runs);
  std::vector<uint64_t> score_off(n_runs);
  std::vector<uint32_t> run_of, tok_in;
  uint64_t soff = 0;
  for (uint32_t r = 0; r < n_runs; r++) {
    pos0[r] = pos0_in[r], off[r] = n_tok, len[r] = lens[r];
    nv_last[r] = (uint32_t) (pos0[r] + (int32_t) len[r]) / kRatio;
    score_off[r] = soff;
    if (nv_last[r] > kBlocks) soff += (uint64_t) len[r] * nv_last[r];
    if (nv_last[r] > max_nv) max_nv = nv_last[r];
    if (len[r] > max_len) max_len = len[r];
    for (uint32_t t = 0; t < len[r]; t++) run_of.push_back(r), tok_in.push_back(t);
    n_tok += len[r];
  }

  uint32_t seed = 0x998877u + n_runs * 13u + (any_sparse ? 99u : 0u);
  std::vector<uint8_t> h_kc(kv_slab_bytes), h_vc(kv_slab_bytes);
  for (size_t i = 0; i < kv_slab_bytes; i++) h_kc[i] = (uint8_t) (i * 37u + 11u), h_vc[i] = (uint8_t) (i * 53u + 7u);
  // Write valid F16 scales at every 34-byte Q8_0 block header so dequant has no NaN/Inf.
  const uint16_t f16_small = 0x2c00u;  // 0.0625
  for (size_t i = 0; i < kv_slab_bytes; i += Q4X_KV_BLOCK_BYTES) {
    std::memcpy(&h_kc[i], &f16_small, 2);
    std::memcpy(&h_vc[i], &f16_small, 2);
  }
  std::vector<float> h_ixk(ixk_slab_floats);
  for (float& v : h_ixk) v = rng_f(seed, 0.25f);

  uint8_t *d_kc_r = dev_from(h_kc), *d_vc_r = dev_from(h_vc);
  uint8_t *d_kc_c = dev_from(h_kc), *d_vc_c = dev_from(h_vc);
  float *d_ixk_r = dev_from(h_ixk), *d_ixk_c = dev_from(h_ixk);

  std::vector<const int32_t*> d_pages(n_runs);
  std::vector<float*> ixr_r(n_runs), ixr_c(n_runs);
  for (uint32_t r = 0; r < n_runs; r++) {
    std::vector<int32_t> pg(kPagesPerSeq);
    for (uint32_t p = 0; p < kPagesPerSeq; p++) pg[p] = (int32_t) (r * kPagesPerSeq + (kPagesPerSeq - 1u - p));
    d_pages[r] = dev_from(pg);
    std::vector<float> h_ixr(kRingRows * kIxD);
    for (float& v : h_ixr) v = rng_f(seed, 0.3f);
    ixr_r[r] = dev_from(h_ixr), ixr_c[r] = dev_from(h_ixr);
  }

  std::vector<float> h_qf(n_tok * 2u * kQ), h_kr(n_tok * kKvW), h_vr(n_tok * kKvW);
  std::vector<float> h_ikr(n_tok * kIxD), h_iqr(n_tok * kIxH * kIxD);
  std::vector<float> h_qn(kHd), h_kn(kHd), h_ixkn(kIxD), h_ixqn(kIxD);
  for (float& v : h_qf) v = rng_f(seed, 0.4f);
  for (float& v : h_kr) v = rng_f(seed, 0.4f);
  for (float& v : h_vr) v = rng_f(seed, 0.4f);
  for (float& v : h_ikr) v = rng_f(seed, 0.4f);
  for (float& v : h_iqr) v = rng_f(seed, 0.4f);
  for (float& v : h_qn) v = 1.0f + rng_f(seed, 0.1f);
  for (float& v : h_kn) v = 1.0f + rng_f(seed, 0.1f);
  for (float& v : h_ixkn) v = 1.0f + rng_f(seed, 0.1f);
  for (float& v : h_ixqn) v = 1.0f + rng_f(seed, 0.1f);

  float *d_qf = dev_from(h_qf), *d_kr = dev_from(h_kr), *d_vr = dev_from(h_vr);
  float *d_ikr = dev_from(h_ikr), *d_iqr = dev_from(h_iqr);
  float *d_qn = dev_from(h_qn), *d_kn = dev_from(h_kn), *d_ixkn = dev_from(h_ixkn), *d_ixqn = dev_from(h_ixqn);
  float *d_q_r = dev_alloc<float>(n_tok * kQ), *d_gt_r = dev_alloc<float>(n_tok * kQ);
  float *d_q_c = dev_alloc<float>(n_tok * kQ), *d_gt_c = dev_alloc<float>(n_tok * kQ);
  float *d_iq_r = dev_alloc<float>(n_tok * kIxH * kIxD), *d_iq_c = dev_alloc<float>(n_tok * kIxH * kIxD);
  int32_t *d_sel_r = dev_alloc<int32_t>(n_tok * kBlocks), *d_np_r = dev_alloc<int32_t>(n_tok);
  int32_t *d_sel_c = dev_alloc<int32_t>(n_tok * kBlocks), *d_np_c = dev_alloc<int32_t>(n_tok);
  const uint64_t ix_scr_f = q4x_ix_scratch(kMaxCtx, kRatio);
  float *d_ixs_r = dev_alloc<float>(ix_scr_f), *d_ixs_c = dev_alloc<float>(ix_scr_f);
  float *d_out_r = dev_alloc<float>(n_tok * kQ), *d_out_c = dev_alloc<float>(n_tok * kQ);
  const uint64_t x16_n = ((uint64_t) (n_tok + 15u) / 16u * 16u) * kQ;
  uint16_t *d_x16_r = dev_alloc<uint16_t>(x16_n), *d_x16_c = dev_alloc<uint16_t>(x16_n);
  int32_t *d_ovf_r = dev_alloc<int32_t>(1), *d_ovf_c = dev_alloc<int32_t>(1);

  AttnCoreDesc ad{};
  ad.heads = kH, ad.kv_heads = kKv, ad.dk = kHd, ad.dv = kHd;
  ad.k_rows = ATTN_ROWS_Q8_0, ad.v_rows = ATTN_ROWS_Q8_0;
  ad.scaling = 1.0f / std::sqrt((float) kHd);
  ad.term = ATTN_TERM_NONE, ad.gate = ATTN_GATE_VALUE, ad.block = ATTN_BLOCK_HEADS;
  ad.ratio = kRatio, ad.unit = 128, ad.max_tokens = 64, ad.max_keys = kMaxCtx, ad.page_size = kPage;
  const uint64_t fa_bytes = attn_core_scratch(&ad);
  void* d_fa = dev_alloc<uint8_t>(fa_bytes);
  char err[OSMOS_ERR] = "";
  AttnCore* core = attn_core_create(&ad, d_fa, fa_bytes, err);
  CHECK(core != nullptr);

  hipStream_t st = nullptr;
  CHECK(hipStreamCreateWithFlags(&st, 0) == hipSuccess);

  // Reference eager path
  std::vector<Q4xQkKvRun> kr(n_runs);
  std::vector<Q4xIxPoolRun> pr(n_runs);
  std::vector<Q4xIxQRun> qr(n_runs);
  std::vector<Q4xIxPickRun> pkr(n_runs);
  std::vector<AttnStep> as(n_runs);
  const uint64_t dense_lim = (uint64_t) kBlocks * kRatio + kRatio - 1u;
  for (uint32_t r = 0; r < n_runs; r++) {
    const uint64_t t0 = off[r];
    kr[r] = {d_qf + t0 * 2u * kQ, d_kr + t0 * kKvW, d_vr + t0 * kKvW, d_q_r + t0 * kQ, d_gt_r + t0 * kQ, nullptr,
             d_kc_r, d_vc_r, len[r], pos0[r], d_pages[r], kPage, nullptr};
    pr[r] = {d_ikr + t0 * kIxD, ixr_r[r], d_ixk_r, len[r], pos0[r], d_pages[r], kPage, nullptr};
    qr[r] = {d_iqr + t0 * kIxH * kIxD, d_iq_r + t0 * kIxH * kIxD, len[r], pos0[r], nullptr};
    pkr[r] = {d_iq_r + t0 * kIxH * kIxD, d_ixk_r, d_sel_r + t0 * kBlocks, d_np_r + t0, len[r], pos0[r], d_pages[r], kPage};
    const bool sp = (uint64_t) pos0[r] + len[r] > dense_lim;
    as[r] = {};
    as[r].q = d_q_r + t0 * kQ, as[r].n_tok = len[r], as[r].pos0 = (uint32_t) pos0[r];
    as[r].keys.k = d_kc_r, as[r].keys.v = d_vc_r, as[r].keys.n_keys = (uint32_t) pos0[r] + len[r];
    as[r].keys.sel = sp ? d_sel_r + t0 * kBlocks : nullptr;
    as[r].keys.npick = sp ? d_np_r + t0 : nullptr;
    as[r].keys.stride = sp ? kBlocks : 0u;
    as[r].keys.block_table = d_pages[r];
    as[r].gate = d_gt_r + t0 * kQ, as[r].out = d_out_r + t0 * kQ;
    as[r].x16 = d_x16_r, as[r].overflow = d_ovf_r, as[r].x16_row0 = (uint32_t) t0;
  }
  CHECK(q4x_qk_kv_put_runs(kr.data(), n_runs, kH, kKv, kHd, &rope, d_qn, d_kn, kEps, st));
  CHECK(q4x_ix_pool_runs(pr.data(), n_runs, kRatio, kRingRows, &rope, d_ixkn, kEps, st));
  if (any_sparse) {
    CHECK(q4x_ix_q_runs(qr.data(), n_runs, kIxH, &rope, d_ixqn, kEps, st));
    CHECK(q4x_ix_pick_runs(pkr.data(), n_runs, kIxH, kRatio, kBlocks, d_ixs_r, ix_scr_f, st));
  }
  CHECK(attn_core_run_many(core, as.data(), n_runs, st));
  CHECK(hipStreamSynchronize(st) == hipSuccess);

  // Device-control path (captured in a CUDA Graph when supported)
  int32_t* d_pos0 = dev_from(pos0);
  uint32_t *d_off = dev_from(off), *d_len = dev_from(len), *d_nv = dev_from(nv_last);
  uint32_t *d_rof = dev_from(run_of), *d_tin = dev_from(tok_in);
  uint64_t* d_soff = dev_from(score_off);
  const int32_t** d_pgs = dev_from(d_pages);
  float** d_ixrs = dev_from(ixr_c);

  const uint32_t len_bucket = max_len == 1u ? 1u : (max_len <= 4u ? 4u : 8u);
  const uint32_t nv_cap = ((max_nv + 255u) & ~255u);
  const uint32_t max_ch = (uint32_t) ((dense_lim - 1u) / 128u + 1u);
  const Q4xQkKvCtrl qkc = {d_qf, d_kr, d_vr, d_q_c, d_gt_c, d_kc_c, d_vc_c, d_pos0, d_off, d_len, d_pgs,
                           kPage, n_runs, len_bucket};
  const Q4xIxPoolCtrl ixp = {d_ikr, d_ixk_c, d_ixrs, d_pos0, d_off, d_len, d_pgs, kPage, n_runs, len_bucket};
  const Q4xIxQCtrl ixq = {d_iqr, d_iq_c, d_pos0, d_off, d_len, n_runs, len_bucket};
  const Q4xIxPickCtrl ixpk = {d_iq_c, d_ixk_c, d_sel_c, d_np_c, d_pos0, d_off, d_len, d_nv, d_soff, d_pgs,
                              kPage, n_runs, n_tok, len_bucket, nv_cap ? nv_cap : 256u, false};
  const AttnQ4xCtrl ac = {d_q_c, d_gt_c, d_out_c, d_x16_c, d_ovf_c, d_kc_c, d_vc_c,
                          any_sparse ? d_sel_c : nullptr, any_sparse ? d_np_c : nullptr,
                          d_pos0, d_rof, d_tin, d_pgs, any_sparse ? kBlocks : 0u, n_tok, max_ch};

#ifdef OSMOS_HAS_CUDA_GRAPHS
  CHECK(hipStreamBeginCapture(st, hipStreamCaptureModeThreadLocal) == hipSuccess);
#endif
  CHECK(q4x_qk_kv_put_ctrl(&qkc, kH, kKv, kHd, &rope, d_qn, d_kn, kEps, st));
  CHECK(q4x_ix_pool_ctrl(&ixp, kRatio, kRingRows, &rope, d_ixkn, kEps, st));
  if (any_sparse) {
    CHECK(q4x_ix_q_ctrl(&ixq, kIxH, &rope, d_ixqn, kEps, st));
    CHECK(q4x_ix_pick_ctrl(&ixpk, kIxH, kRatio, kBlocks, d_ixs_c, ix_scr_f, st));
  }
  CHECK(attn_core_run_q4x_ctrl(core, &ac, st));
#ifdef OSMOS_HAS_CUDA_GRAPHS
  hipGraph_t gr = nullptr;
  hipGraphExec_t ge = nullptr;
  CHECK(hipStreamEndCapture(st, &gr) == hipSuccess && gr != nullptr);
  CHECK(hipGraphInstantiate(&ge, gr) == hipSuccess && ge != nullptr);
  CHECK(hipGraphDestroy(gr) == hipSuccess);
  CHECK(hipGraphLaunch(ge, st) == hipSuccess);
#endif
  CHECK(hipStreamSynchronize(st) == hipSuccess);

  check_exact("qk q", host_of(d_q_r, n_tok * kQ).data(), host_of(d_q_c, n_tok * kQ).data(), n_tok * kQ * 4u);
  check_exact("qk gate", host_of(d_gt_r, n_tok * kQ).data(), host_of(d_gt_c, n_tok * kQ).data(), n_tok * kQ * 4u);
  check_exact("kv kc", host_of(d_kc_r, kv_slab_bytes).data(), host_of(d_kc_c, kv_slab_bytes).data(), kv_slab_bytes);
  check_exact("kv vc", host_of(d_vc_r, kv_slab_bytes).data(), host_of(d_vc_c, kv_slab_bytes).data(), kv_slab_bytes);
  check_exact("ixk pooled", host_of(d_ixk_r, ixk_slab_floats).data(), host_of(d_ixk_c, ixk_slab_floats).data(),
              ixk_slab_floats * 4u);
  for (uint32_t r = 0; r < n_runs; r++)
    check_exact("ixr ring", host_of(ixr_r[r], kRingRows * kIxD).data(), host_of(ixr_c[r], kRingRows * kIxD).data(),
                kRingRows * kIxD * 4u);
  check_exact("attn out", host_of(d_out_r, n_tok * kQ).data(), host_of(d_out_c, n_tok * kQ).data(), n_tok * kQ * 4u);
  check_exact("attn x16", host_of(d_x16_r, x16_n).data(), host_of(d_x16_c, x16_n).data(), x16_n * 2u);

#ifdef OSMOS_HAS_CUDA_GRAPHS
  CHECK(hipGraphExecDestroy(ge) == hipSuccess);
#endif
  CHECK(hipStreamDestroy(st) == hipSuccess);
  attn_core_destroy(core);
  for (uint32_t r = 0; r < n_runs; r++) {
    CHECK(hipFree((void*) d_pages[r]) == hipSuccess);
    CHECK(hipFree(ixr_r[r]) == hipSuccess && hipFree(ixr_c[r]) == hipSuccess);
  }
  CHECK(hipFree(d_fa) == hipSuccess && hipFree(d_kc_r) == hipSuccess && hipFree(d_vc_r) == hipSuccess &&
        hipFree(d_kc_c) == hipSuccess && hipFree(d_vc_c) == hipSuccess && hipFree(d_ixk_r) == hipSuccess &&
        hipFree(d_ixk_c) == hipSuccess && hipFree(d_qf) == hipSuccess && hipFree(d_kr) == hipSuccess &&
        hipFree(d_vr) == hipSuccess && hipFree(d_ikr) == hipSuccess && hipFree(d_iqr) == hipSuccess &&
        hipFree(d_qn) == hipSuccess && hipFree(d_kn) == hipSuccess && hipFree(d_ixkn) == hipSuccess &&
        hipFree(d_ixqn) == hipSuccess && hipFree(d_q_r) == hipSuccess && hipFree(d_gt_r) == hipSuccess &&
        hipFree(d_q_c) == hipSuccess && hipFree(d_gt_c) == hipSuccess && hipFree(d_iq_r) == hipSuccess &&
        hipFree(d_iq_c) == hipSuccess && hipFree(d_sel_r) == hipSuccess && hipFree(d_np_r) == hipSuccess &&
        hipFree(d_sel_c) == hipSuccess && hipFree(d_np_c) == hipSuccess && hipFree(d_ixs_r) == hipSuccess &&
        hipFree(d_ixs_c) == hipSuccess && hipFree(d_out_r) == hipSuccess && hipFree(d_out_c) == hipSuccess &&
        hipFree(d_x16_r) == hipSuccess && hipFree(d_x16_c) == hipSuccess && hipFree(d_ovf_r) == hipSuccess &&
        hipFree(d_ovf_c) == hipSuccess && hipFree(d_pos0) == hipSuccess && hipFree(d_off) == hipSuccess &&
        hipFree(d_len) == hipSuccess && hipFree(d_nv) == hipSuccess && hipFree(d_rof) == hipSuccess &&
        hipFree(d_tin) == hipSuccess && hipFree(d_soff) == hipSuccess && hipFree(d_pgs) == hipSuccess &&
        hipFree(d_ixrs) == hipSuccess);
}

int main() {
  std::printf("[test_q4x_ctrl_gpu] start\n");
  int devices = 0;
  if (hipGetDeviceCount(&devices) != hipSuccess || devices == 0) {
    std::printf("no GPU, skipped\n");
    return 77;
  }
  // 1. DeltaNet ctrl parity: S=1 decode, S=4 decode, S=1 verify (SPLIT=8), S=2 verify (SPLIT=8), S=4 verify (SPLIT=1)
  const uint32_t l1[] = {1};
  const uint32_t l4_1[] = {1, 1, 1, 1};
  const uint32_t l1_5[] = {5};
  const uint32_t l2_v[] = {3, 6};
  const uint32_t l4_v[] = {1, 3, 5, 2};
  test_deltanet_ctrl(1, l1, true, true);
  test_deltanet_ctrl(4, l4_1, false, true);
  test_deltanet_ctrl(1, l1_5, true, true);
  test_deltanet_ctrl(2, l2_v, false, true);
  test_deltanet_ctrl(4, l4_v, true, true);
  std::printf("  deltanet ctrl + graph replay: 0-ULP EXACT\n");

  // 2. QK-KV + QSA + Attention ctrl parity: dense S=1, sparse S=1 decode, sparse S=4 verify, mixed dense+sparse S=4
  const int32_t p_dense[] = {120, 200};
  const uint32_t ld2[] = {1, 3};
  test_attn_qsa_ctrl(2, p_dense, ld2, false);

  const int32_t p_sp1[] = {1023};  // completes pooled block 255
  test_attn_qsa_ctrl(1, p_sp1, l1, true);

  const int32_t p_sp4[] = {511, 767, 1020, 1535};
  test_attn_qsa_ctrl(4, p_sp4, l4_v, true);

  const int32_t p_mix4[] = {100, 255, 600, 1200};  // mixed dense (pos<259) + sparse (pos>=259)
  test_attn_qsa_ctrl(4, p_mix4, l4_v, true);
  std::printf("  qk_kv + qsa + attn ctrl + graph capture: 0-ULP EXACT\n");

  std::printf("[test_q4x_ctrl_gpu] ok\n");
  return 0;
}
