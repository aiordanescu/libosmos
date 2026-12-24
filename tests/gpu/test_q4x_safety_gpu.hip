// Qwen4 (q4x) + shared dflash boundary safety, input validation, and SCOPE.md regression tests (H1-H11, K1-K8).
#include <hip/hip_runtime.h>
#include <unistd.h>

#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

extern "C" {
#include "osmos/dflash/dflash_core.h"
#include "osmos/err.h"
#include "osmos/gpu/mm.h"
#include "osmos/mem/kv_pool.h"
#include "osmos/gpu/ops.h"
#include "osmos/gpu/q4x_ops.h"
#include "osmos/gpu/quant.h"
#include "osmos/model/gguf.h"
#include "osmos/q4x/forward.h"
#include "osmos/q4x/weights.h"
#include "osmos/run/engine.h"
#include "../../src/q4x/q4x_impl.h"
void* oseq_impl(const OsmosSeq* s);
}

#define CHECK(x)                                                                 \
  do {                                                                           \
    if (!(x)) {                                                                  \
      std::fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #x); \
      std::exit(1);                                                              \
    }                                                                            \
  } while (0)

static void check_null_guards() {
  // H10 & H11h: NULL API guards must never crash
  CHECK(q4x_forward_recur_line(nullptr) != nullptr && q4x_forward_recur_line(nullptr)[0] == 0);
  CHECK(!q4x_vision(nullptr, nullptr));
  MropePos mp[2] = {};
  q4x_seq_positions(nullptr, 0, 2, mp);
  q4x_seq_positions(nullptr, 0, 2, nullptr);
  uint64_t a = 99, b = 99, c = 99, d = 99;
  double w = 99.0;
  q4x_forward_npu_stats(nullptr, &a, &b, &w, &c, &d);
  CHECK(a == 0 && b == 0 && w == 0.0 && c == 0 && d == 0);
  q4x_forward_npu_stats(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
  df_buffers_free(nullptr);
  std::printf("  H10/H11h NULL API guards: ok\n");
}

static void check_side_validation() {
  // K1: unvalidated Q4xX16 *side (cols==0, overflow==NULL, cols%16!=0) must be rejected before launching
  float* df = nullptr;
  void* dx16 = nullptr;
  int32_t* dovf = nullptr;
  CHECK(hipMalloc(&df, 4096 * sizeof(float)) == hipSuccess);
  CHECK(hipMalloc(&dx16, 4096 * 2) == hipSuccess);
  CHECK(hipMalloc(&dovf, sizeof(int32_t)) == hipSuccess);
  CHECK(hipMemset(df, 0, 4096 * sizeof(float)) == hipSuccess);
  CHECK(hipMemset(dovf, 0, sizeof(int32_t)) == hipSuccess);

  const Q4xX16 bad_cases[3] = {
      {dx16, dovf, 0, 0},     // cols == 0 (caused div0 / infinite loop)
      {dx16, nullptr, 64, 0}, // overflow == NULL
      {dx16, dovf, 20, 0},    // cols % 16 != 0
  };
  for (const Q4xX16& bad : bad_cases) {
    CHECK(!q4x_hc_norm(df, df, 1, 2, 32, 1e-6f, df, &bad, nullptr));
    CHECK(!q4x_scale_silu(df, 64, 0.5f, &bad, nullptr));
    CHECK(!q4x_hc_gated_mean(df, df, 1, 2, 32, df, &bad, nullptr));
    CHECK(!q4x_hc_combine_norm(df, df, df, 1, 2, 32, 0.5f, df, 1e-6f, df, &bad, nullptr));
    CHECK(!q4x_hc_norm_inject_t(df, df, df, 1, 2, 32, 0.5f, df, 1e-6f, df, &bad, 0, df, df, false, nullptr));
    CHECK(!q4x_gated_norm(df, df, df, 1, 1, 128, 1e-6f, df, &bad, nullptr));
    CHECK(!q4x_swiglu(df, df, 64, df, &bad, nullptr));
    Q4xDeltaNormRun dr = {df, df, df, df, df, df, df, 1, 0, 0};
    CHECK(!q4x_delta_fused_runs(&dr, 1, 1, 1, 128, 1e-6f, 2, true, df, &bad, nullptr));
  }
  CHECK(hipDeviceSynchronize() == hipSuccess);
  CHECK(hipFree(dovf) == hipSuccess);
  CHECK(hipFree(dx16) == hipSuccess);
  CHECK(hipFree(df) == hipSuccess);
  std::printf("  K1 Q4xX16 side validation: ok\n");
}

static void check_moe_tiles_fail_closed() {
  // K2: moe_tiles must fail-closed (zero cnt[] & set gidx[] = -1) on OOB expert ID even when t.fault == NULL
  const uint32_t n_tok = 2, k = 2, n = n_tok * k, n_exp = 8, dim = 64, ff = 64;
  Q4xExpertBounds bd{};
  q4x_expert_bounds(n, n_exp, &bd);
  int32_t *d_ids = nullptr, *d_cnt = nullptr, *d_gidx = nullptr, *d_hidx = nullptr, *d_where = nullptr,
          *d_off = nullptr;
  uint32_t *d_xg = nullptr, *d_yg = nullptr, *d_xd = nullptr, *d_yd = nullptr;
  const void** d_ptr = nullptr;
  void* dummy = nullptr;
  CHECK(hipMalloc(&d_ids, n * sizeof(int32_t)) == hipSuccess);
  CHECK(hipMalloc(&d_cnt, bd.entries * sizeof(int32_t)) == hipSuccess);
  CHECK(hipMalloc(&d_gidx, bd.slots * sizeof(int32_t)) == hipSuccess);
  CHECK(hipMalloc(&d_hidx, bd.slots * sizeof(int32_t)) == hipSuccess);
  CHECK(hipMalloc(&d_where, n * sizeof(int32_t)) == hipSuccess);
  CHECK(hipMalloc(&d_off, 3 * n_exp * sizeof(int32_t)) == hipSuccess);
  CHECK(hipMalloc(&d_xg, bd.entries * sizeof(uint32_t)) == hipSuccess);
  CHECK(hipMalloc(&d_yg, bd.entries * sizeof(uint32_t)) == hipSuccess);
  CHECK(hipMalloc(&d_xd, bd.entries * sizeof(uint32_t)) == hipSuccess);
  CHECK(hipMalloc(&d_yd, bd.entries * sizeof(uint32_t)) == hipSuccess);
  CHECK(hipMalloc(&d_ptr, Q4X_GROUP_TENSORS * bd.entries * sizeof(void*)) == hipSuccess);
  CHECK(hipMalloc(&dummy, 1024) == hipSuccess);

  // Mix one valid expert ID (0) with an OOB expert ID (999)
  const int32_t h_ids[4] = {0, 999, 1, -1};
  std::vector<int32_t> dirty_cnt(bd.entries, 77);
  std::vector<int32_t> dirty_gidx(bd.slots, 77);
  CHECK(hipMemcpy(d_ids, h_ids, sizeof(h_ids), hipMemcpyHostToDevice) == hipSuccess);
  CHECK(hipMemcpy(d_cnt, dirty_cnt.data(), bd.entries * sizeof(int32_t), hipMemcpyHostToDevice) == hipSuccess);
  CHECK(hipMemcpy(d_gidx, dirty_gidx.data(), bd.slots * sizeof(int32_t), hipMemcpyHostToDevice) == hipSuccess);

  Q4xExpertTiles et{};
  for (int i = 0; i < Q4X_GROUP_TENSORS; i++) {
    et.base[i] = dummy;
    et.bytes[i] = 64;
    et.ptr[i] = d_ptr + (uint64_t) i * bd.entries;
  }
  et.cnt = d_cnt, et.gidx = d_gidx, et.hidx = d_hidx, et.where = d_where, et.off = d_off;
  et.xg = d_xg, et.yg = d_yg, et.xd = d_xd, et.yd = d_yd;
  et.fault = nullptr;  // critical: NULL fault must still trigger fail_zero()!

  CHECK(q4x_expert_tiles(d_ids, n, k, n_exp, dim, ff, &et, nullptr));
  CHECK(hipDeviceSynchronize() == hipSuccess);

  std::vector<int32_t> out_cnt(bd.entries), out_gidx(bd.slots);
  CHECK(hipMemcpy(out_cnt.data(), d_cnt, bd.entries * sizeof(int32_t), hipMemcpyDeviceToHost) == hipSuccess);
  CHECK(hipMemcpy(out_gidx.data(), d_gidx, bd.slots * sizeof(int32_t), hipMemcpyDeviceToHost) == hipSuccess);
  for (int32_t v : out_cnt) CHECK(v == 0);
  for (int32_t v : out_gidx) CHECK(v == -1);

  CHECK(hipFree(dummy) == hipSuccess);
  CHECK(hipFree(d_ptr) == hipSuccess);
  CHECK(hipFree(d_yd) == hipSuccess);
  CHECK(hipFree(d_xd) == hipSuccess);
  CHECK(hipFree(d_yg) == hipSuccess);
  CHECK(hipFree(d_xg) == hipSuccess);
  CHECK(hipFree(d_off) == hipSuccess);
  CHECK(hipFree(d_where) == hipSuccess);
  CHECK(hipFree(d_hidx) == hipSuccess);
  CHECK(hipFree(d_gidx) == hipSuccess);
  CHECK(hipFree(d_cnt) == hipSuccess);
  CHECK(hipFree(d_ids) == hipSuccess);
  std::printf("  K2 moe_tiles fail-closed (fault == NULL): ok\n");
}

static void check_kernel_bounds_and_edge_cases() {
  float* df = nullptr;
  int32_t* di = nullptr;
  uint8_t* dk = nullptr;
  CHECK(hipMalloc(&df, 4096 * sizeof(float)) == hipSuccess);
  CHECK(hipMalloc(&di, 256 * sizeof(int32_t)) == hipSuccess);
  CHECK(hipMalloc(&dk, 4096) == hipSuccess);
  CHECK(hipMemset(df, 0, 4096 * sizeof(float)) == hipSuccess);
  CHECK(hipMemset(di, 0, 256 * sizeof(int32_t)) == hipSuccess);

  // K4: dim * 4 wrap in q4x_hc_norm_inject_t
  CHECK(!q4x_hc_norm_inject_t(df, df, df, 1, 2, 0x40000000u, 0.5f, df, 1e-6f, df, nullptr, 0, df, df, false, nullptr));

  // K4: q4x_df_conv missing !dim check
  CHECK(!q4x_df_conv(df, 1, 0, 16, df, df, 4, df, nullptr));

  // K4: q4x_df_topk missing vocab <= INT32_MAX check
  CHECK(!q4x_df_topk(df, 1, 0x80000001u, 4, df, di, nullptr));

  // K4 & K6: pos0 + n_tok overflow & +Inf base / post_softcap & bad rope axis
  Q4xRope rope{};
  CHECK(!q4x_rope(64, 32, (float) INFINITY, 1024, 1024, Q4X_THETA_GGML, &rope));
  CHECK(q4x_rope(64, 32, 10000.0f, 1024, 1024, Q4X_THETA_GGML, &rope));
  CHECK(!q4x_df_rope(df, 1, 1, 128, di, (float) INFINITY, nullptr));
  CHECK(!q4x_df_rope_from(df, 4, 1, 128, INT32_MAX - 1, 10000.0f, nullptr));
  CHECK(!q4x_df_select(df, di, 1, 4, df, 32, dk, dk, 16, 0, (float) INFINITY, di, nullptr));

  Q4xQkRun qkr = {df, df, df, nullptr, df, 4, INT32_MAX - 1, nullptr};
  CHECK(!q4x_qk_runs(&qkr, 1, 1, 1, Q4X_HEAD_DIM, &rope, nullptr, nullptr, 1e-6f, nullptr));

  Q4xRope bad_axis = rope;
  bad_axis.axis[0] = 3;  // OOB axis for mpos != NULL
  Q4xQkRun qkr_m = {df, df, df, nullptr, df, 1, 0, di};
  CHECK(!q4x_qk_runs(&qkr_m, 1, 1, 1, Q4X_HEAD_DIM, &bad_axis, nullptr, nullptr, 1e-6f, nullptr));

  Q4xIxQRun ixr = {df, df, 4, INT32_MAX - 1, nullptr};
  CHECK(!q4x_ix_q_runs(&ixr, 1, 1, &rope, df, 1e-6f, nullptr));

  // K7: q8_0_wave_store all-NaN parity with q8_0_block (both propagate NaN as f16 NaN scale, never swallowing NaN)
  {
    std::vector<float> nans(Q4X_HEAD_DIM, (float) NAN);
    CHECK(hipMemcpy(df, nans.data(), nans.size() * sizeof(float), hipMemcpyHostToDevice) == hipSuccess);
    uint8_t *kc_wave = nullptr, *kc_blk = nullptr;
    const size_t rb = q4x_kv_row_bytes(Q4X_HEAD_DIM);
    CHECK(hipMalloc(&kc_wave, rb) == hipSuccess);
    CHECK(hipMalloc(&kc_blk, rb) == hipSuccess);
    CHECK(hipMemset(kc_wave, 0xaa, rb) == hipSuccess);
    CHECK(hipMemset(kc_blk, 0xaa, rb) == hipSuccess);
    Q4xQkKvRun run = {nullptr, df, nullptr, nullptr, nullptr, nullptr, kc_wave, nullptr, 1, 0, nullptr, 0, nullptr};
    CHECK(q4x_qk_kv_put_runs(&run, 1, 0, 1, Q4X_HEAD_DIM, &rope, nullptr, nullptr, 0.0f, nullptr));
    CHECK(q4x_kv_put(df, nullptr, 1, Q4X_HEAD_DIM, kc_blk, nullptr, nullptr));
    CHECK(hipDeviceSynchronize() == hipSuccess);
    std::vector<uint8_t> hw(rb), hb(rb);
    CHECK(hipMemcpy(hw.data(), kc_wave, rb, hipMemcpyDeviceToHost) == hipSuccess);
    CHECK(hipMemcpy(hb.data(), kc_blk, rb, hipMemcpyDeviceToHost) == hipSuccess);
    // Check every Q8_0 block header (2-byte f16 scale d) is NaN and matches q8_0_block bit-for-bit
    for (uint32_t b = 0; b < Q4X_HEAD_DIM / Q4X_KV_BLOCK; b++) {
      const uint16_t dw = (uint16_t) hw[b * Q4X_KV_BLOCK_BYTES] | ((uint16_t) hw[b * Q4X_KV_BLOCK_BYTES + 1] << 8);
      const uint16_t db = (uint16_t) hb[b * Q4X_KV_BLOCK_BYTES] | ((uint16_t) hb[b * Q4X_KV_BLOCK_BYTES + 1] << 8);
      CHECK((dw & 0x7FFFu) > 0x7C00u && dw == db);
    }
    CHECK(hipFree(kc_blk) == hipSuccess);
    CHECK(hipFree(kc_wave) == hipSuccess);
  }

  // H11a: ops_embed with negative token ID (-1 from NaN argmax) must NOT GPU-fault and must zero the row
  {
    const uint32_t dim = 256;
    uint8_t* tbl = nullptr;
    float* out = nullptr;
    CHECK(hipMalloc(&tbl, 4 * (dim / 32) * 34) == hipSuccess);
    CHECK(hipMalloc(&out, dim * sizeof(float)) == hipSuccess);
    CHECK(hipMemset(tbl, 0, 4 * (dim / 32) * 34) == hipSuccess);
    std::vector<float> sentinel(dim, 42.0f);
    CHECK(hipMemcpy(out, sentinel.data(), dim * sizeof(float), hipMemcpyHostToDevice) == hipSuccess);
    const int32_t neg_id = -1;
    CHECK(hipMemcpy(di, &neg_id, sizeof(int32_t), hipMemcpyHostToDevice) == hipSuccess);
    CHECK(ops_embed(8 /* Q8_0 */, tbl, dim, di, 1, 1, out, nullptr));
    CHECK(hipDeviceSynchronize() == hipSuccess);
    std::vector<float> got(dim);
    CHECK(hipMemcpy(got.data(), out, dim * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess);
    for (float v : got) CHECK(v == 0.0f);
    CHECK(hipFree(out) == hipSuccess);
    CHECK(hipFree(tbl) == hipSuccess);
  }

  CHECK(hipFree(dk) == hipSuccess);
  CHECK(hipFree(di) == hipSuccess);
  CHECK(hipFree(df) == hipSuccess);
  std::printf("  K4/K6/K7/H11a kernel bounds, all-NaN Q8_0, and negative ops_embed: ok\n");
}

static void check_model_backed() {
  const char* home = std::getenv("HOME");
  if (!home) return;
  std::string model_path =
      std::string(home) + "/Models/qwen4/GSQ-RCO/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf";
  const std::string engram_path =
      std::string(home) + "/Models/qwen4-35b-a3b/engram/Qwen4-35B-A3B-engram-BF16.gguf_file";
  if (access(model_path.c_str(), R_OK))
    model_path = std::string(home) + "/Models/qwen4-35b-a3b/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf";
  if (access(model_path.c_str(), R_OK) || access(engram_path.c_str(), R_OK)) {
    std::printf("  model-backed checks skipped (no Qwen4 + Engram)\n");
    return;
  }
  char err[OSMOS_ERR] = "";
  Gguf* g = gguf_header(model_path.c_str(), err);
  CHECK(g);
  Gguf* tab = gguf_create(engram_path.c_str(), err);
  CHECK(tab);
  Q4xWeights* w = q4x_weights_create_with(g, tab, nullptr, err);
  CHECK(w);

  // H5: orphan recur.prompt_split with path == NULL refused
  {
    Q4xOptions o{};
    o.max_ctx = 512, o.max_tokens = 32, o.stream_ngram = true;
    o.recur.prompt_split = true;
    osmos_clear(err);
    CHECK(!q4x_forward_create_with(w, nullptr, &o, err) && std::strstr(err, "recur"));
  }
  // H6: specifying both kv_tokens and kv_bytes refused
  {
    Q4xOptions o{};
    o.max_ctx = 512, o.max_tokens = 32, o.stream_ngram = true;
    o.kv_tokens = 512, o.kv_bytes = 64ull << 20;
    osmos_clear(err);
    CHECK(!q4x_forward_create_with(w, nullptr, &o, err) && std::strstr(err, "kv"));
  }
  q4x_weights_destroy(w);
  gguf_destroy(tab);
  gguf_destroy(g);

  // H10: negative / NaN npu_share through Osmos engine must fail with "share", not silently default
  {
    OsmosFiles files = {model_path.c_str(), engram_path.c_str(), nullptr, nullptr};
    osmos_clear(err);
    OsmosModel* m = osmos_open(&files, err);
    CHECK(m);
    for (float bad_share : {-0.25f, (float) NAN}) {
      OsmosOptions o{};
      o.max_ctx = 512, o.max_tokens = 32, o.stream_ngram = true, o.budget = 0;
      o.npu = "/nonexistent_npu_dir", o.npu_share = bad_share;
      osmos_clear(err);
      CHECK(!osmos_create(m, &o, err) && std::strstr(err, "share"));
    }
    osmos_close(m);
  }
  std::printf("  H5/H6/H10 model-backed option validation: ok\n");
}

// q4x_mat_n over matrices of more than one type with b.x16 already holding x (ready: the DFlash2 core's fused conv
// leaves the f32 x stale): every matrix reads x16 - the same bits as from x itself
static void check_mat_n_mixed(Q4xForward* f) {
  const Gguf* g = f->w->model;
  const uint32_t D = (uint32_t)f->w->geo.n_embd, n = 8;
  const GgufTensor* t[3] = {};
  uint32_t rows[3] = {};
  int k = 0;
  for (uint64_t i = 0; i < g->n_tensors && k < 3; i++) {
    const GgufTensor* c = &g->tensors[i];
    const uint32_t r = (uint32_t)c->dims[1];
    if (c->n_dims != 2 || c->dims[0] != D || r > 4 * D || !q4x_dev(f, c) || !q4x_mm_takes(f, c, r, D, D, r)) continue;
    if (k == 1 && q4x_type(f, c) == q4x_type(f, t[0])) continue;
    t[k] = c, rows[k++] = r;
  }
  if (k < 3) {
    std::printf("  q4x_mat_n mixed types skipped (no three mm matrices of two types)\n");
    return;
  }
  std::vector<float> hx((size_t)n * D);
  for (size_t i = 0; i < hx.size(); i++) hx[i] = (float)((int)(i * 2654435761u % 2001) - 1000) / 1000.0f;
  float *x = nullptr, *stale = nullptr, *y[2][3] = {};
  CHECK(hipMalloc(&x, hx.size() * 4) == hipSuccess && hipMalloc(&stale, hx.size() * 4) == hipSuccess);
  CHECK(hipMemcpy(x, hx.data(), hx.size() * 4, hipMemcpyHostToDevice) == hipSuccess);
  CHECK(hipMemset(stale, 0x7f, hx.size() * 4) == hipSuccess);
  for (int r = 0; r < 2; r++)
    for (int i = 0; i < 3; i++) CHECK(hipMalloc(&y[r][i], (size_t)n * rows[i] * 4) == hipSuccess);
  CHECK(q4x_mat_n(f, t, rows, y[0], rows, 3, D, x, D, n, false));
  CHECK(mm_x16(x, D, n, D, f->b.x16, f->b.overflow, f->st));
  CHECK(q4x_mat_n(f, t, rows, y[1], rows, 3, D, stale, D, n, true));
  CHECK(hipDeviceSynchronize() == hipSuccess);
  for (int i = 0; i < 3; i++) {
    std::vector<float> a((size_t)n * rows[i]), b(a.size());
    CHECK(hipMemcpy(a.data(), y[0][i], a.size() * 4, hipMemcpyDeviceToHost) == hipSuccess);
    CHECK(hipMemcpy(b.data(), y[1][i], b.size() * 4, hipMemcpyDeviceToHost) == hipSuccess);
    CHECK(std::memcmp(a.data(), b.data(), a.size() * 4) == 0);
    CHECK(hipFree(y[0][i]) == hipSuccess && hipFree(y[1][i]) == hipSuccess);
  }
  CHECK(hipFree(x) == hipSuccess && hipFree(stale) == hipSuccess);
  std::printf("  q4x_mat_n ready over types %u/%u/%u (%s ..): the x16's bits, not the stale x's: ok\n",
              q4x_type(f, t[0]), q4x_type(f, t[1]), q4x_type(f, t[2]), t[0]->name);
}

// Q4X_DF_DRAFT_LANES sequences drafted in one pass (N = 16 x 8 rows: the fused SwiGLU, the shortlist head's rows
// lane-major) each the bits of its draft alone
static void check_draft_lanes(Osmos* e) {
  constexpr uint32_t L = Q4X_DF_DRAFT_LANES, P = 64;
  char err[OSMOS_ERR] = "";
  OsmosSeq* s[L] = {};
  int32_t y[L] = {};
  std::vector<int32_t> prompt(P);
  for (uint32_t l = 0; l < L; l++) {
    CHECK((s[l] = oseq_create(e, err)));
    for (uint32_t i = 0; i < P; i++) prompt[i] = (int32_t)(1000 + (i * 73 + l * 977) % 50000);
    std::vector<OsmosSeq*> sv(P, s[l]);
    CHECK(osmos_read(e, sv.data(), prompt.data(), P, err) && oseq_seed(s[l], 0, (int32_t)P, err));
    CHECK(osmos_greedy(e, P - 1, 1, &y[l], err));
  }
  int32_t d_all[L][OSMOS_MAX_BLOCK] = {}, d_one[OSMOS_MAX_BLOCK] = {};
  float c_all[L][OSMOS_MAX_BLOCK] = {}, c_one[OSMOS_MAX_BLOCK] = {};
  int n_all[L] = {}, n_one = 0, differ = 0;
  CHECK(oseq_draft_all(s, y, L, 0.0f, 0.0f, d_all, c_all, n_all, err));
  for (uint32_t l = 0; l < L; l++) {
    CHECK(oseq_draft_all(&s[l], &y[l], 1, 0.0f, 0.0f, &d_one, &c_one, &n_one, err));
    CHECK(n_one == n_all[l] && n_one == (int)osmos_block(e));
    CHECK(std::memcmp(d_one, d_all[l], (size_t)n_one * 4) == 0 && std::memcmp(c_one, c_all[l], (size_t)n_one * 4) == 0);
    differ += l && std::memcmp(c_all[l], c_all[0], (size_t)n_one * 4) != 0;
  }
  CHECK(differ);  // the lanes' contexts differ, so a lane reading another's rows shows
  for (uint32_t l = 0; l < L; l++) oseq_destroy(s[l]);
  std::printf("  %u lanes drafted together == each alone (0-ULP): ok\n", L);
}

static void check_dflash_mark_ring() {
  const char* home = std::getenv("HOME");
  if (!home) return;
  const char* mv = std::getenv("OSMOS_TEST_QWEN4");
  const char* ev = std::getenv("OSMOS_TEST_QWEN4_ENGRAM");
  const char* dv = std::getenv("OSMOS_TEST_QWEN4_DFLASH2");
  std::string model_path = mv ? mv : std::string(home) + "/Models/qwen4/GSQ-RCO/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf";
  std::string engram_path = ev ? ev : std::string(home) + "/Models/osmos/qwen4-35b-a3b/Qwen4-35B-A3B-engram-BF16.gguf_file";
  std::string df_path = dv ? dv : std::string(home) + "/Models/qwen4-35b-a3b/MTP/dflash-Qwen4-35B-A3B-Q8_0.gguf";
  const char* engram_use = engram_path.c_str();
  if (access(model_path.c_str(), R_OK) || access(engram_path.c_str(), R_OK)) {
    model_path = std::string(home) + "/Models/qwen4-35b-a3b/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf";
    engram_use = nullptr;
  }
  if (access(model_path.c_str(), R_OK) || access(df_path.c_str(), R_OK)) {
    std::printf("  DFlash2 mark_load ring preservation skipped (no Qwen4 + DFlash2)\n");
    return;
  }
  char err[OSMOS_ERR] = "";
  OsmosFiles files = {model_path.c_str(), engram_use, nullptr, nullptr};
  OsmosModel* m = osmos_open(&files, err);
  CHECK(m);
  OsmosOptions o{};
  o.max_ctx = 4096, o.max_tokens = 256, o.kv_tokens = 4096 + Q4X_DF_DRAFT_LANES * KV_PAGE_TOKENS, o.stream_ngram = true;
  o.budget = 24ull << 30;
  o.drafter = df_path.c_str();
  o.drafter_feature = "hc_mixed";
  Osmos* e = osmos_create(m, &o, err);
  if (!e) std::fprintf(stderr, "  dflash mark ring create: %s\n", err);
  CHECK(e && osmos_block(e) > 0);
  CHECK(osmos_seed_window(nullptr) == 0);
  CHECK(osmos_seed_window(e) == 2048);  // DFlash2's sliding window, not MTP's native_ctx (1M)
  OsmosSeq* s_ref = oseq_create(e, err);
  OsmosSeq* s_mk = oseq_create(e, err);
  CHECK(s_ref && s_mk);

  // Feed identical 128-token prompt into both sequences and seed [0, 128)
  const uint32_t P = 128;
  std::vector<int32_t> prompt(P);
  for (uint32_t i = 0; i < P; i++) prompt[i] = (int32_t)(1000 + (i * 73) % 50000);
  std::vector<OsmosSeq*> svec_ref(P, s_ref), svec_mk(P, s_mk);
  CHECK(osmos_read(e, svec_ref.data(), prompt.data(), P, err) && oseq_seed(s_ref, 0, (int32_t)P, err));
  int32_t y0 = -1;
  CHECK(osmos_greedy(e, P - 1, 1, &y0, err));
  CHECK(osmos_read(e, svec_mk.data(), prompt.data(), P, err) && oseq_seed(s_mk, 0, (int32_t)P, err));

  // Take mark at P=128 on s_mk, then advance & seed 16 tokens past the mark
  std::vector<uint8_t> mk(oseq_mark_bytes(s_mk));
  CHECK(!mk.empty() && oseq_mark_save(s_mk, mk.data(), mk.size(), err));
  int32_t cur = y0;
  for (int i = 0; i < 16; i++) {
    const int32_t at = oseq_position(s_mk);
    CHECK(osmos_batch(e, &s_mk, &cur, 1, err) && oseq_seed(s_mk, at, at + 1, err));
    CHECK(osmos_greedy(e, 0, 1, &cur, err));
  }
  CHECK(oseq_position(s_mk) == (int32_t)(P + 16));

  // Restore mark: corrupted payload byte MUST be refused by checksum, while intact mark restores cleanly
  {
    std::vector<uint8_t> mk_bad = mk;
    mk_bad[mk_bad.size() - 16] ^= 0x01u;
    osmos_clear(err);
    CHECK(!oseq_mark_load(s_mk, mk_bad.data(), mk_bad.size(), err) && err[0]);
  }
  CHECK(oseq_mark_load(s_mk, mk.data(), mk.size(), err));
  const Q4xSeq* q_mk = (const Q4xSeq*)oseq_impl(s_mk);
  CHECK(q_mk->df.lo == 0 && q_mk->df.pos == (int32_t)P && oseq_draft_ready(s_mk));

  int32_t d_ref[OSMOS_MAX_BLOCK] = {}, d_mk[OSMOS_MAX_BLOCK] = {}, d_wiped[OSMOS_MAX_BLOCK] = {};
  float c_ref[OSMOS_MAX_BLOCK] = {}, c_mk[OSMOS_MAX_BLOCK] = {}, c_wiped[OSMOS_MAX_BLOCK] = {};
  int n_ref = 0, n_mk = 0, n_wiped = 0;
  // Use 0.0 confidence floor so all 7 drafts & confidences are emitted and compared bit-for-bit
  CHECK(oseq_draft_all(&s_ref, &y0, 1, 0.0f, 0.0f, &d_ref, &c_ref, &n_ref, err));
  CHECK(oseq_draft_all(&s_mk, &y0, 1, 0.0f, 0.0f, &d_mk, &c_mk, &n_mk, err));
  CHECK(n_ref == (int)osmos_block(e) && n_mk == n_ref);
  CHECK(std::memcmp(d_ref, d_mk, (size_t)n_ref * sizeof(int32_t)) == 0);
  CHECK(std::memcmp(c_ref, c_mk, (size_t)n_ref * sizeof(float)) == 0);
  for (int i = 0; i < n_ref; i++) CHECK(d_ref[i] >= 0 && d_ref[i] < Q4X_DF_VOCAB);
  // High special-token anchor (>= Q4X_DF_VOCAB, e.g. </think> = 248069) must still index full selector table
  {
    const int32_t y_hi = 248069;
    int32_t d_hi[OSMOS_MAX_BLOCK] = {};
    float c_hi[OSMOS_MAX_BLOCK] = {};
    int n_hi = 0;
    CHECK(oseq_draft_all(&s_ref, &y_hi, 1, 0.0f, 0.0f, &d_hi, &c_hi, &n_hi, err));
    CHECK(n_hi == n_ref);
    for (int i = 0; i < n_hi; i++) CHECK(d_hi[i] >= 0 && d_hi[i] < Q4X_DF_VOCAB);
  }

  // Loading the same mark a second time (stale df_gen after prior rewind) must fail closed (reset ring)
  CHECK(oseq_mark_load(s_mk, mk.data(), mk.size(), err));
  CHECK(q_mk->df.lo == (int32_t)P && q_mk->df.pos == (int32_t)P);
  // Mutation check: with the ring wiped (no context), drafter confidences differ from the preserved-ring run
  CHECK(oseq_draft_all(&s_mk, &y0, 1, 0.0f, 0.0f, &d_wiped, &c_wiped, &n_wiped, err));
  CHECK(n_wiped == n_ref && std::memcmp(c_ref, c_wiped, (size_t)n_ref * sizeof(float)) != 0);

  // Explicit rollback past seeded tokens invalidates earlier marks taken before the rollback
  CHECK(oseq_reset(s_mk, err));
  std::vector<OsmosSeq*> svec64(64, s_mk);
  CHECK(osmos_read(e, svec64.data(), prompt.data(), 64, err) && oseq_seed(s_mk, 0, 64, err));
  CHECK(oseq_mark_save(s_mk, mk.data(), mk.size(), err));
  CHECK(oseq_rollback(s_mk, 4));
  std::vector<int32_t> alt(8, 2048);
  std::vector<OsmosSeq*> svec8(8, s_mk);
  CHECK(osmos_batch(e, svec8.data(), alt.data(), 8, err) && oseq_seed(s_mk, 60, 68, err));
  CHECK(oseq_mark_load(s_mk, mk.data(), mk.size(), err));
  CHECK(q_mk->df.lo == 64 && q_mk->df.pos == 64);

  // 0.37.1: osmos_can_mark_back + oseq_mark_save_back(1) with DFlash2 (P=128 > MROPE_RING)
  CHECK(osmos_can_mark_back(e));
  CHECK(oseq_reset(s_mk, err));
  CHECK(osmos_read(e, svec_mk.data(), prompt.data(), P, err) && oseq_seed(s_mk, 0, (int32_t)(P - 1), err));
  CHECK(oseq_mark_save_back(s_mk, 1u, mk.data(), mk.size(), err));
  CHECK(oseq_seed(s_mk, (int32_t)(P - 1), (int32_t)P, err));
  CHECK(oseq_draft_all(&s_mk, &y0, 1, 0.0f, 0.0f, &d_mk, &c_mk, &n_mk, err));
  CHECK(n_mk == n_ref && std::memcmp(d_ref, d_mk, (size_t)n_ref * 4) == 0 &&
        std::memcmp(c_ref, c_mk, (size_t)n_ref * 4) == 0);
  for (int i = 0; i < 4; i++) {
    const int32_t at = oseq_position(s_mk);
    CHECK(osmos_batch(e, &s_mk, &cur, 1, err) && oseq_seed(s_mk, at, at + 1, err));
  }
  CHECK(oseq_mark_load(s_mk, mk.data(), mk.size(), err) && oseq_position(s_mk) == (int32_t)(P - 1));
  CHECK(q_mk->df.lo == 0 && q_mk->df.pos == (int32_t)(P - 1) && oseq_draft_ready(s_mk));
  int32_t y_re = -1;
  CHECK(osmos_read(e, &s_mk, &prompt[P - 1], 1, err) && osmos_greedy(e, 0, 1, &y_re, err) && y_re == y0);
  CHECK(oseq_seed(s_mk, (int32_t)(P - 1), (int32_t)P, err));
  CHECK(oseq_draft_all(&s_mk, &y0, 1, 0.0f, 0.0f, &d_mk, &c_mk, &n_mk, err));
  CHECK(n_mk == n_ref && std::memcmp(d_ref, d_mk, (size_t)n_ref * 4) == 0 &&
        std::memcmp(c_ref, c_mk, (size_t)n_ref * 4) == 0);

  // Commit 4: DFlash2 upfront validation (lanes==0, dup seq, bad y keep counts untouched) + async overflow isolation
  {
    Q4xForward* qf = q_mk->f;
    Q4xSeq* qs0 = (Q4xSeq*)oseq_impl(s_ref);
    Q4xSeq* qs1 = q4x_seq_create(qf, err);
    CHECK(qs1);
    std::vector<int32_t> p1(P);
    for (uint32_t i = 0; i < P; i++) p1[i] = (int32_t)(5000 + (i * 131) % 40000);
    CHECK(q4x_seq_prompt(qs1, P) && q4x_batch(qf, qs1, p1.data(), P, 0, err) && q4x_dflash_seed(qf, qs1, 0, P, err));
    int32_t y1 = -1;
    CHECK(q4x_greedy(qf, P - 1, 1, &y1, err));
    const uint32_t block = (uint32_t)qf->df->geo.block - 1u;
    int32_t d1_ref[OSMOS_MAX_BLOCK] = {}, d_both[2][OSMOS_MAX_BLOCK] = {};
    float c1_ref[OSMOS_MAX_BLOCK] = {}, c_both[2][OSMOS_MAX_BLOCK] = {};
    int n1_ref = 0, cnt[2] = {77, 88};
    // Verify qs1 clean first (clears qs1->df_seed_gen)
    CHECK(q4x_dflash_draft_all(qf, &qs1, &y1, 1, block, 0.0f, 0.0f, d1_ref, c1_ref, block, &n1_ref, err));
    CHECK(n1_ref == (int)block && qs1->df.seed_gen == 0);
    // Upfront validation: lanes==0, dup seq, out-of-vocab y leave counts[] untouched
    Q4xSeq* dup[2] = {qs0, qs0};
    Q4xSeq* pair[2] = {qs0, qs1};
    int32_t ypair[2] = {y0, y1}, ybad[2] = {y0, -1};
    CHECK(!q4x_dflash_draft_all(qf, pair, ypair, 0, block, 0.0f, 0.0f, &d_both[0][0], &c_both[0][0], OSMOS_MAX_BLOCK, cnt, err));
    CHECK(cnt[0] == 77 && cnt[1] == 88);
    CHECK(!q4x_dflash_draft_all(qf, dup, ypair, 2, block, 0.0f, 0.0f, &d_both[0][0], &c_both[0][0], OSMOS_MAX_BLOCK, cnt, err));
    CHECK(cnt[0] == 77 && cnt[1] == 88);
    CHECK(!q4x_dflash_draft_all(qf, pair, ybad, 2, block, 0.0f, 0.0f, &d_both[0][0], &c_both[0][0], OSMOS_MAX_BLOCK, cnt, err));
    CHECK(cnt[0] == 77 && cnt[1] == 88);
    // Async seed overflow isolation: re-seed qs0 (unverified gen), simulate async seed overflow flag, draft [qs0, qs1]
    CHECK(q4x_seq_reset_to(qs0, err) && q4x_seq_prompt(qs0, P) && q4x_batch(qf, qs0, prompt.data(), P, 0, err) &&
          q4x_dflash_seed(qf, qs0, 0, P, err) && qs0->df.seed_gen > 0);
    *qf->df_pin_overflow = 1;
    CHECK(q4x_dflash_draft_all(qf, pair, ypair, 2, block, 0.0f, 0.0f, &d_both[0][0], &c_both[0][0], OSMOS_MAX_BLOCK, cnt, err));
    CHECK(cnt[0] == 0 && qs0->df.seed_gen == 0 && qs0->df.lo == (int32_t)P && qs0->df.pos == (int32_t)P);
    CHECK(cnt[1] == n1_ref && std::memcmp(d_both[1], d1_ref, (size_t)n1_ref * 4) == 0 &&
          std::memcmp(c_both[1], c1_ref, (size_t)n1_ref * 4) == 0);
    q4x_seq_destroy(qs1);
    std::printf("  Commit 4 DFlash2 upfront validation + async seed overflow isolation: ok (clean lane 0-ULP)\n");
  }

  check_mat_n_mixed(q_mk->f);
  oseq_destroy(s_mk);
  oseq_destroy(s_ref);
  check_draft_lanes(e);
  osmos_destroy(e);
  // Inline MTP keeps full native_ctx seed window; no drafter returns 0
  {
    OsmosOptions om{};
    om.max_ctx = 512, om.max_tokens = 32, om.kv_tokens = 512, om.stream_ngram = true, om.budget = 24ull << 30;
    om.drafter = "inline";
    Osmos* em = osmos_create(m, &om, err);
    CHECK(em && osmos_seed_window(em) == osmos_facts(m).native_ctx);
    osmos_destroy(em);
  }
  osmos_close(m);
  std::printf("  DFlash2 mark_load ring preservation, seed_window (2048 vs MTP 1M), & stale-lineage: ok (%d drafts 0-ULP identical)\n", n_ref);
}

static void check_commit4_q4x_invariants() {
  const char* home = std::getenv("HOME");
  if (!home) return;
  const std::string model_path =
      std::string(home) + "/Models/qwen4-35b-a3b/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf";
  if (access(model_path.c_str(), R_OK)) {
    std::printf("  Commit 4 Q4x compact logit_rows & MTP invariants skipped (no Qwen4 UD-Q4_K_M)\n");
    return;
  }
  char err[OSMOS_ERR] = "";
  Gguf* g = gguf_create(model_path.c_str(), err);
  CHECK(g);
  Q4xWeights* w = q4x_weights_create_with(g, nullptr, nullptr, err);
  CHECK(w);
  Q4xMtp* mtp = q4x_mtp_create(g, w, err);
  CHECK(mtp);

  // 1) Compact logit_rows (logit_rows = 8 < max_tokens = 600) + MTP multi-seq chunked seed_all (> MM_MAX_TOKENS) + overflow isolation
  Q4xOptions oc{};
  oc.max_ctx = 1024, oc.max_tokens = 600, oc.kv_tokens = 2048, oc.budget = 24ull << 30, oc.logit_rows = 8,
  oc.no_draft_depth = true;
  Q4xForward* fc = q4x_forward_create_with(w, mtp, &oc, err);
  CHECK(fc && fc->logit_rows == 8);
  Q4xSeq* s0 = q4x_seq_create(fc, err);
  Q4xSeq* s1 = q4x_seq_create(fc, err);
  CHECK(s0 && s1);
  std::vector<int32_t> p0(300), p1(300);
  for (uint32_t i = 0; i < 300; i++) p0[i] = (int32_t)(1000 + (i * 53) % 50000), p1[i] = (int32_t)(7000 + (i * 97) % 50000);

  // Refusals: kept > logit_rows and row0 != 0 fail closed BEFORE breaking sequence
  CHECK(!q4x_batch(fc, s0, p0.data(), 16, 0, err) && std::strstr(err, "logit_rows") && !s0->broken && q4x_seq_position(s0) == 0);
  CHECK(!q4x_batch(fc, s0, p0.data(), 4, 1, err) && std::strstr(err, "logit_rows") && !s0->broken && q4x_seq_position(s0) == 0);

  // Multi-seq step with total = 600 > MM_MAX_TOKENS (512), keeping 2 rows (<= 8): seed_all packs & chunks across 512
  CHECK(q4x_seq_prompt(s0, 300) && q4x_seq_prompt(s1, 300));
  std::vector<int32_t> both;
  both.insert(both.end(), p0.begin(), p0.end()), both.insert(both.end(), p1.begin(), p1.end());
  Q4xSeq* pair[2] = {s0, s1};
  const uint32_t lens[2] = {300, 300};
  CHECK(q4x_step(fc, pair, lens, 2, both.data(), 0, err));
  CHECK(!q4x_kept(fc, 0) && q4x_kept(fc, 299) && !q4x_kept(fc, 300) && q4x_kept(fc, 599));
  int32_t y0_c = -1, y1_c = -1;
  CHECK(q4x_greedy(fc, 299, 1, &y0_c, err) && q4x_greedy(fc, 599, 1, &y1_c, err));
  const int32_t froms[2] = {0, 0}, tos[2] = {300, 300};
  CHECK(q4x_mtp_seed_all(fc, pair, froms, tos, 2, err));
  int32_t d_bat[2][Q4X_MTP_BLOCK] = {};
  float c_bat[2][Q4X_MTP_BLOCK] = {};
  int n_bat[2] = {}, ypair[2] = {y0_c, y1_c};
  CHECK(q4x_mtp_draft_all(fc, pair, ypair, 2, Q4X_MTP_BLOCK, 0.0f, 0.0f, &d_bat[0][0], &c_bat[0][0], Q4X_MTP_BLOCK,
                          n_bat, err));
  CHECK(n_bat[0] == Q4X_MTP_BLOCK && n_bat[1] == Q4X_MTP_BLOCK && s0->mtp_seed_gen == 0 && s1->mtp_seed_gen == 0);

  // MTP async seed overflow isolation: re-seed s0 only, inject df_pin_overflow=1, draft [s0, s1] -> s0 gets 0, s1 0-ULP!
  CHECK(q4x_seq_reset_to(s0, err) && q4x_seq_prompt(s0, 300) && q4x_batch(fc, s0, p0.data(), 300, 0, err) &&
        q4x_mtp_seed(fc, s0, 0, 300, err) && s0->mtp_seed_gen > 0);
  *fc->df_pin_overflow = 1;
  int32_t d_iso[2][Q4X_MTP_BLOCK] = {};
  float c_iso[2][Q4X_MTP_BLOCK] = {};
  int n_iso[2] = {99, 99};
  CHECK(q4x_mtp_draft_all(fc, pair, ypair, 2, Q4X_MTP_BLOCK, 0.0f, 0.0f, &d_iso[0][0], &c_iso[0][0], Q4X_MTP_BLOCK,
                          n_iso, err));
  CHECK(n_iso[0] == 0 && s0->mtp_seed_gen == 0 && s0->pend_pos == -1);
  CHECK(n_iso[1] == Q4X_MTP_BLOCK && std::memcmp(d_iso[1], d_bat[1], Q4X_MTP_BLOCK * 4) == 0 &&
        std::memcmp(c_iso[1], c_bat[1], Q4X_MTP_BLOCK * 4) == 0);

  // Reference: individual non-compact forward (logit_rows = 0) and individual q4x_mtp_seed match 0-ULP
  q4x_seq_destroy(s0), q4x_seq_destroy(s1);
  q4x_forward_destroy(fc);
  Q4xOptions orf{};
  orf.max_ctx = 1024, orf.max_tokens = 300, orf.kv_tokens = 1024, orf.budget = 24ull << 30, orf.logit_rows = 0,
  orf.no_draft_depth = true;
  Q4xForward* fr = q4x_forward_create_with(w, mtp, &orf, err);
  CHECK(fr && fr->logit_rows == 300);
  Q4xSeq* r0 = q4x_seq_create(fr, err);
  CHECK(r0 && q4x_batch(fr, r0, p0.data(), 300, 0, err));
  int32_t y0_r = -1;
  CHECK(q4x_greedy(fr, 299, 1, &y0_r, err) && y0_r == y0_c);
  CHECK(q4x_mtp_seed(fr, r0, 0, 300, err));
  int32_t d0_r[Q4X_MTP_BLOCK] = {};
  float c0_r[Q4X_MTP_BLOCK] = {};
  CHECK(q4x_mtp_draft(fr, r0, y0_r, Q4X_MTP_BLOCK, 0.0f, 0.0f, d0_r, c0_r, err) == Q4X_MTP_BLOCK);
  CHECK(std::memcmp(d0_r, d_bat[0], Q4X_MTP_BLOCK * 4) == 0 && std::memcmp(c0_r, c_bat[0], Q4X_MTP_BLOCK * 4) == 0);
  q4x_seq_destroy(r0);
  q4x_forward_destroy(fr);
  q4x_mtp_destroy(mtp);
  q4x_weights_destroy(w);
  gguf_destroy(g);
  std::printf("  Commit 4 compact logit_rows (8 < 600), chunked MTP seed_all (600 > 512), & MTP overflow isolation: ok (0-ULP)\n");
}

static void check_prefill_v293_parity() {
  // 1) gated_norm2_kernel (row0=0, n_tok=35 odd & n_tok=34 even, y!=NULL & y==NULL) vs row0=1 scalar gated_norm_kernel
  {
    constexpr uint32_t H = 4, D = 128, C = H * D;
    for (uint32_t nt : {34u, 35u}) {
      const uint32_t pad = ((nt + 15u) / 16u) * 16u;
      std::vector<float> hx((size_t) nt * C), hz((size_t) nt * C), hw(D);
      for (size_t i = 0; i < hx.size(); i++) {
        hx[i] = 0.05f * std::sin((float) (i * 13 + 3));
        hz[i] = 0.25f * std::cos((float) (i * 7 + 1));
      }
      for (uint32_t i = 0; i < D; i++) hw[i] = 0.5f + 0.01f * (float) i;
      float *dx = nullptr, *dz = nullptr, *dw = nullptr, *dy0 = nullptr, *dy1 = nullptr;
      uint16_t *dx16_fast = nullptr, *dx16_ref = nullptr;
      int32_t *dov0 = nullptr, *dov1 = nullptr;
      CHECK(hipMalloc(&dx, hx.size() * 4) == hipSuccess && hipMalloc(&dz, hz.size() * 4) == hipSuccess &&
            hipMalloc(&dw, D * 4) == hipSuccess && hipMalloc(&dy0, hx.size() * 4) == hipSuccess &&
            hipMalloc(&dy1, hx.size() * 4) == hipSuccess);
      CHECK(hipMalloc(&dx16_fast, (size_t) pad * C * 2) == hipSuccess &&
            hipMalloc(&dx16_ref, (size_t) (pad + 16u) * C * 2) == hipSuccess &&
            hipMalloc(&dov0, 4) == hipSuccess && hipMalloc(&dov1, 4) == hipSuccess);
      CHECK(hipMemcpy(dx, hx.data(), hx.size() * 4, hipMemcpyHostToDevice) == hipSuccess &&
            hipMemcpy(dz, hz.data(), hz.size() * 4, hipMemcpyHostToDevice) == hipSuccess &&
            hipMemcpy(dw, hw.data(), D * 4, hipMemcpyHostToDevice) == hipSuccess);
      CHECK(hipMemset(dx16_fast, 0, (size_t) pad * C * 2) == hipSuccess &&
            hipMemset(dx16_ref, 0, (size_t) (pad + 16u) * C * 2) == hipSuccess &&
            hipMemset(dov0, 0, 4) == hipSuccess && hipMemset(dov1, 0, 4) == hipSuccess);
      const Q4xX16 s_fast = {dx16_fast, dov0, C, 0};
      const Q4xX16 s_ref = {dx16_ref, dov1, C, 1};  // odd row0 forces scalar gated_norm_kernel
      CHECK(q4x_gated_norm(dx, dw, dz, nt, H, D, 1e-6f, dy0, &s_fast, nullptr));
      CHECK(q4x_gated_norm(dx, dw, dz, nt, H, D, 1e-6f, dy1, &s_ref, nullptr));
      CHECK(hipDeviceSynchronize() == hipSuccess);
      std::vector<float> hy0(hx.size()), hy1(hx.size());
      std::vector<uint16_t> h16_fast((size_t) pad * C), h16_ref((size_t) (pad + 16u) * C);
      int32_t ov0 = -1, ov1 = -1;
      CHECK(hipMemcpy(hy0.data(), dy0, hx.size() * 4, hipMemcpyDeviceToHost) == hipSuccess &&
            hipMemcpy(hy1.data(), dy1, hx.size() * 4, hipMemcpyDeviceToHost) == hipSuccess &&
            hipMemcpy(h16_fast.data(), dx16_fast, h16_fast.size() * 2, hipMemcpyDeviceToHost) == hipSuccess &&
            hipMemcpy(h16_ref.data(), dx16_ref, h16_ref.size() * 2, hipMemcpyDeviceToHost) == hipSuccess &&
            hipMemcpy(&ov0, dov0, 4, hipMemcpyDeviceToHost) == hipSuccess &&
            hipMemcpy(&ov1, dov1, 4, hipMemcpyDeviceToHost) == hipSuccess);
      CHECK(ov0 == 0 && ov1 == 0 && std::memcmp(hy0.data(), hy1.data(), hx.size() * 4) == 0);
      auto x16_idx = [](uint32_t t, uint32_t c, uint32_t cols) -> size_t {
        return (size_t) (t / 16u) * 16u * cols + (size_t) (c / 16u) * 256u + (t % 16u) * 16u + (c % 16u);
      };
      for (uint32_t t = 0; t < nt; t++)
        for (uint32_t c = 0; c < C; c++)
          CHECK(h16_fast[x16_idx(t, c, C)] == h16_ref[x16_idx(t + 1u, c, C)]);
      // Also check y == NULL path & overflow detection
      CHECK(hipMemset(dx16_fast, 0, (size_t) pad * C * 2) == hipSuccess && hipMemset(dov0, 0, 4) == hipSuccess);
      CHECK(q4x_gated_norm(dx, dw, dz, nt, H, D, 1e-6f, nullptr, &s_fast, nullptr));
      CHECK(hipDeviceSynchronize() == hipSuccess);
      std::vector<uint16_t> h16_ny((size_t) pad * C);
      CHECK(hipMemcpy(h16_ny.data(), dx16_fast, h16_ny.size() * 2, hipMemcpyDeviceToHost) == hipSuccess);
      CHECK(std::memcmp(h16_ny.data(), h16_fast.data(), h16_fast.size() * 2) == 0);
      hw[7] = 1e6f;
      CHECK(hipMemcpy(dw, hw.data(), D * 4, hipMemcpyHostToDevice) == hipSuccess &&
            hipMemset(dov0, 0, 4) == hipSuccess);
      CHECK(q4x_gated_norm(dx, dw, dz, nt, H, D, 1e-6f, nullptr, &s_fast, nullptr));
      CHECK(hipDeviceSynchronize() == hipSuccess);
      CHECK(hipMemcpy(&ov0, dov0, 4, hipMemcpyDeviceToHost) == hipSuccess && ov0 == 1);
      CHECK(hipFree(dx) == hipSuccess && hipFree(dz) == hipSuccess && hipFree(dw) == hipSuccess &&
            hipFree(dy0) == hipSuccess && hipFree(dy1) == hipSuccess && hipFree(dx16_fast) == hipSuccess &&
            hipFree(dx16_ref) == hipSuccess && hipFree(dov0) == hipSuccess && hipFree(dov1) == hipSuccess);
    }
  }

  // 2) mm_tokens_swiglu_x16 coalesced hepi epilogue + PipeB=true low-grid gemm_kernel 0-ULP parity: Q8_0, and Q6_K
  //    (a dense swiglu type since 0.29.3: the q4x shared expert's, the DFlash core's, lfm3's)
  for (const uint32_t ty : {(uint32_t) QTYPE_Q8_0, (uint32_t) QTYPE_Q6_K}) {
    constexpr uint32_t R = 128, C = 256, N = 131, N16 = ((N + 15u) / 16u) * 16u;
    constexpr size_t kQ8Values = 32, kQ8Bytes = 34, kQ6Values = 256, kQ6Bytes = 210, kQ6Scales = 192, kQ6D = 208;
    const bool q8 = ty == QTYPE_Q8_0;
    const size_t bb = q8 ? kQ8Bytes : kQ6Bytes, blk_per_row = C / (q8 ? kQ8Values : kQ6Values);
    const size_t w_bytes = (size_t) R * blk_per_row * bb;
    std::vector<uint8_t> hwg(w_bytes), hwu(w_bytes);
    for (size_t r = 0; r < R * blk_per_row; r++) {
      uint8_t* pg = hwg.data() + r * bb;
      uint8_t* pu = hwu.data() + r * bb;
      // f16 scale = 0.0078125 (0x2000) and -0.0078125 (0xA000): Q8_0's at the block's start, Q6_K's at its end
      uint8_t* dg_at = q8 ? pg : pg + kQ6D;
      uint8_t* du_at = q8 ? pu : pu + kQ6D;
      dg_at[0] = 0x00, dg_at[1] = (r & 1) ? 0xA0 : 0x20;
      du_at[0] = 0x00, du_at[1] = (r & 2) ? 0xA0 : 0x20;
      if (q8) {
        for (int q = 0; q < 32; q++) {
          pg[2 + q] = (uint8_t) (int8_t) (((int) (r * 7 + q * 3) % 21) - 10);
          pu[2 + q] = (uint8_t) (int8_t) (((int) (r * 5 + q * 11) % 21) - 10);
        }
      } else {
        for (size_t q = 0; q < kQ6Scales; q++) {  // ql, qh: any bits
          pg[q] = (uint8_t) (r * 37 + q * 11);
          pu[q] = (uint8_t) (r * 23 + q * 7);
        }
        for (size_t q = kQ6Scales; q < kQ6D; q++) {  // the 16 int8 sub-block scales
          pg[q] = (uint8_t) (int8_t) (((int) (r * 3 + q) % 9) - 4);
          pu[q] = (uint8_t) (int8_t) (((int) (r * 5 + q) % 9) - 4);
        }
      }
    }
    std::vector<float> hx((size_t) N * C);
    for (size_t i = 0; i < hx.size(); i++) hx[i] = 0.1f * std::sin((float) (i * 19 + 5));
    uint8_t *dwg = nullptr, *dwu = nullptr;
    float *dx = nullptr, *dg = nullptr, *du = nullptr, *dg1 = nullptr;
    uint16_t *dx16 = nullptr, *dxe_fused = nullptr, *dxe_ref = nullptr;
    int32_t *dov0 = nullptr, *dov1 = nullptr;
    CHECK(hipMalloc(&dwg, w_bytes) == hipSuccess && hipMalloc(&dwu, w_bytes) == hipSuccess &&
          hipMalloc(&dx, hx.size() * 4) == hipSuccess && hipMalloc(&dg, (size_t) N * R * 4) == hipSuccess &&
          hipMalloc(&du, (size_t) N * R * 4) == hipSuccess && hipMalloc(&dg1, (size_t) N * R * 4) == hipSuccess &&
          hipMalloc(&dx16, (size_t) N16 * C * 2) == hipSuccess &&
          hipMalloc(&dxe_fused, (size_t) N16 * R * 2) == hipSuccess &&
          hipMalloc(&dxe_ref, (size_t) N16 * R * 2) == hipSuccess &&
          hipMalloc(&dov0, 4) == hipSuccess && hipMalloc(&dov1, 4) == hipSuccess);
    CHECK(hipMemcpy(dwg, hwg.data(), w_bytes, hipMemcpyHostToDevice) == hipSuccess &&
          hipMemcpy(dwu, hwu.data(), w_bytes, hipMemcpyHostToDevice) == hipSuccess &&
          hipMemcpy(dx, hx.data(), hx.size() * 4, hipMemcpyHostToDevice) == hipSuccess);
    CHECK(hipMemset(dxe_fused, 0x5A, (size_t) N16 * R * 2) == hipSuccess &&
          hipMemset(dxe_ref, 0xA5, (size_t) N16 * R * 2) == hipSuccess &&
          hipMemset(dov0, 0, 4) == hipSuccess && hipMemset(dov1, 0, 4) == hipSuccess);
    CHECK(mm_x16(dx, C, N, C, dx16, dov0, nullptr));
    CHECK(mm_swiglu_x16_ok(ty, R, C) && mm_swiglu_x16_ok(QTYPE_BF16, R, C));
    CHECK(mm_tokens_swiglu_x16(ty, dwg, dwu, R, C, dx16, N, INFINITY, dxe_fused, dov0, nullptr));
    // Reference: mm_run2 (low-grid PipeB=true, gx=2*gy=2*gz=1=4 <= 40) + q4x_swiglu
    CHECK(mm_run2(ty, dwg, R, dg, R, dwu, R, du, R, C, dx16, N, nullptr));
    const Q4xX16 sref = {dxe_ref, dov1, R, 0};
    CHECK(q4x_swiglu(dg, du, (uint64_t) N * R, nullptr, &sref, nullptr));
    CHECK(hipDeviceSynchronize() == hipSuccess);
    std::vector<uint16_t> hf((size_t) N16 * R), hr((size_t) N16 * R);
    std::vector<float> hg((size_t) N * R);
    int32_t ov0 = -1, ov1 = -1;
    CHECK(hipMemcpy(hf.data(), dxe_fused, hf.size() * 2, hipMemcpyDeviceToHost) == hipSuccess &&
          hipMemcpy(hr.data(), dxe_ref, hr.size() * 2, hipMemcpyDeviceToHost) == hipSuccess &&
          hipMemcpy(hg.data(), dg, hg.size() * 4, hipMemcpyDeviceToHost) == hipSuccess &&
          hipMemcpy(&ov0, dov0, 4, hipMemcpyDeviceToHost) == hipSuccess &&
          hipMemcpy(&ov1, dov1, 4, hipMemcpyDeviceToHost) == hipSuccess);
    CHECK(ov0 == 0 && ov1 == 0 && std::memcmp(hf.data(), hr.data(), hf.size() * 2) == 0);
    // Also verify low-grid PipeB=true mm_run2 matches n=1 mm_run token-by-token (0-ULP)
    uint16_t* dx16_one = nullptr;
    CHECK(hipMalloc(&dx16_one, (size_t) 16u * C * 2) == hipSuccess);
    for (uint32_t t : {0u, 17u, 64u, 130u}) {
      CHECK(mm_x16(dx + (size_t) t * C, C, 1, C, dx16_one, dov1, nullptr));
      CHECK(mm_run(ty, dwg, R, C, dx16_one, 1, dg1, R, nullptr));
      CHECK(hipDeviceSynchronize() == hipSuccess);
      std::vector<float> h1(R);
      CHECK(hipMemcpy(h1.data(), dg1, R * 4, hipMemcpyDeviceToHost) == hipSuccess);
      CHECK(std::memcmp(h1.data(), hg.data() + (size_t) t * R, R * 4) == 0);
    }
    CHECK(hipFree(dx16_one) == hipSuccess);
    CHECK(hipFree(dwg) == hipSuccess && hipFree(dwu) == hipSuccess && hipFree(dx) == hipSuccess &&
          hipFree(dg) == hipSuccess && hipFree(du) == hipSuccess && hipFree(dg1) == hipSuccess &&
          hipFree(dx16) == hipSuccess && hipFree(dxe_fused) == hipSuccess && hipFree(dxe_ref) == hipSuccess &&
          hipFree(dov0) == hipSuccess && hipFree(dov1) == hipSuccess);
  }

  // 3) mm_tokens_swiglu_x16 on QUANT_BF16R (C=2048 triggers row-rotation) 0-ULP vs mm_run2(QUANT_BF16R) + q4x_swiglu
  {
    constexpr uint32_t R = 128, C = 2048, N = 131, N16 = ((N + 15u) / 16u) * 16u;
    const size_t w_elems = (size_t) R * C;
    std::vector<uint16_t> hwg(w_elems), hwu(w_elems);
    auto to_bf16 = [](float v) -> uint16_t {
      uint32_t u = 0;
      std::memcpy(&u, &v, 4);
      return (uint16_t) (u >> 16);
    };
    for (size_t i = 0; i < w_elems; i++) {
      hwg[i] = to_bf16(0.02f * std::sin((float) (i * 11 + 3)));
      hwu[i] = to_bf16(0.02f * std::cos((float) (i * 17 + 7)));
    }
    std::vector<float> hx((size_t) N * C);
    for (size_t i = 0; i < hx.size(); i++) hx[i] = 0.08f * std::sin((float) (i * 23 + 1));
    uint16_t *dwg = nullptr, *dwu = nullptr, *dx16 = nullptr, *dxe_fused = nullptr, *dxe_ref = nullptr, *dxe_wrong = nullptr;
    float *dx = nullptr, *dg = nullptr, *du = nullptr;
    int32_t *dov0 = nullptr, *dov1 = nullptr;
    CHECK(hipMalloc(&dwg, w_elems * 2) == hipSuccess && hipMalloc(&dwu, w_elems * 2) == hipSuccess &&
          hipMalloc(&dx, hx.size() * 4) == hipSuccess && hipMalloc(&dg, (size_t) N * R * 4) == hipSuccess &&
          hipMalloc(&du, (size_t) N * R * 4) == hipSuccess && hipMalloc(&dx16, (size_t) N16 * C * 2) == hipSuccess &&
          hipMalloc(&dxe_fused, (size_t) N16 * R * 2) == hipSuccess &&
          hipMalloc(&dxe_ref, (size_t) N16 * R * 2) == hipSuccess &&
          hipMalloc(&dxe_wrong, (size_t) N16 * R * 2) == hipSuccess &&
          hipMalloc(&dov0, 4) == hipSuccess && hipMalloc(&dov1, 4) == hipSuccess);
    CHECK(hipMemcpy(dwg, hwg.data(), w_elems * 2, hipMemcpyHostToDevice) == hipSuccess &&
          hipMemcpy(dwu, hwu.data(), w_elems * 2, hipMemcpyHostToDevice) == hipSuccess &&
          hipMemcpy(dx, hx.data(), hx.size() * 4, hipMemcpyHostToDevice) == hipSuccess);
    CHECK(quant_repack_bf16r(dwg, R, C, dwg, nullptr) && quant_repack_bf16r(dwu, R, C, dwu, nullptr));
    CHECK(hipMemset(dxe_fused, 0x5A, (size_t) N16 * R * 2) == hipSuccess &&
          hipMemset(dxe_ref, 0xA5, (size_t) N16 * R * 2) == hipSuccess &&
          hipMemset(dxe_wrong, 0x3C, (size_t) N16 * R * 2) == hipSuccess &&
          hipMemset(dov0, 0, 4) == hipSuccess && hipMemset(dov1, 0, 4) == hipSuccess);
    CHECK(mm_x16(dx, C, N, C, dx16, dov0, nullptr));
    CHECK(mm_swiglu_x16_ok(QUANT_BF16R, R, C));
    CHECK(mm_tokens_swiglu_x16(QUANT_BF16R, dwg, dwu, R, C, dx16, N, INFINITY, dxe_fused, dov0, nullptr));
    CHECK(mm_run2(QUANT_BF16R, dwg, R, dg, R, dwu, R, du, R, C, dx16, N, nullptr));
    const Q4xX16 sref = {dxe_ref, dov1, R, 0};
    CHECK(q4x_swiglu(dg, du, (uint64_t) N * R, nullptr, &sref, nullptr));
    // Mutation check: reading BF16R weights as plain BF16 must differ
    CHECK(mm_tokens_swiglu_x16(QUANT_BF16, dwg, dwu, R, C, dx16, N, INFINITY, dxe_wrong, dov1, nullptr));
    CHECK(hipDeviceSynchronize() == hipSuccess);
    std::vector<uint16_t> hf((size_t) N16 * R), hr((size_t) N16 * R), hw_bad((size_t) N16 * R);
    int32_t ov0 = -1, ov1 = -1;
    CHECK(hipMemcpy(hf.data(), dxe_fused, hf.size() * 2, hipMemcpyDeviceToHost) == hipSuccess &&
          hipMemcpy(hr.data(), dxe_ref, hr.size() * 2, hipMemcpyDeviceToHost) == hipSuccess &&
          hipMemcpy(hw_bad.data(), dxe_wrong, hw_bad.size() * 2, hipMemcpyDeviceToHost) == hipSuccess &&
          hipMemcpy(&ov0, dov0, 4, hipMemcpyDeviceToHost) == hipSuccess &&
          hipMemcpy(&ov1, dov1, 4, hipMemcpyDeviceToHost) == hipSuccess);
    CHECK(ov0 == 0 && ov1 == 0 && std::memcmp(hf.data(), hr.data(), hf.size() * 2) == 0);
    CHECK(std::memcmp(hf.data(), hw_bad.data(), hf.size() * 2) != 0);
    CHECK(hipFree(dwg) == hipSuccess && hipFree(dwu) == hipSuccess && hipFree(dx) == hipSuccess &&
          hipFree(dg) == hipSuccess && hipFree(du) == hipSuccess && hipFree(dx16) == hipSuccess &&
          hipFree(dxe_fused) == hipSuccess && hipFree(dxe_ref) == hipSuccess && hipFree(dxe_wrong) == hipSuccess &&
          hipFree(dov0) == hipSuccess && hipFree(dov1) == hipSuccess);
  }
  std::printf("  v0.29.3 prefill parity (gated_norm2, gemm_swiglu hepi Q8_0+Q6_K+BF16R, low-grid PipeB): ok\n");
}

static void check_bf16r_moe_parity() {
  const char* home = std::getenv("HOME");
  if (!home) return;
  const std::string model_path = std::string(home) + "/Models/qwen4-35b-a3b-fp8/Qwen4-35B-A3B-FP8.gguf";
  std::string engram_path = std::string(home) + "/Models/osmos/qwen4-35b-a3b/Qwen4-35B-A3B-engram-BF16.gguf_file";
  if (access(engram_path.c_str(), R_OK))
    engram_path = std::string(home) + "/Models/qwen4-35b-a3b/engram/Qwen4-35B-A3B-engram-BF16.gguf_file";
  if (access(model_path.c_str(), R_OK) || access(engram_path.c_str(), R_OK)) {
    std::printf("  BF16R MoE shared+routed parity skipped (no Qwen4 FP8)\n");
    return;
  }
  char err[OSMOS_ERR] = "";
  Gguf* g = gguf_create(model_path.c_str(), err);
  CHECK(g);
  Gguf* tab = gguf_create(engram_path.c_str(), err);
  CHECK(tab);
  Q4xWeights* w = q4x_weights_create_with(g, tab, nullptr, err);
  CHECK(w);
  Q4xOptions o{};
  o.max_ctx = 256, o.max_tokens = 128, o.stream_ngram = true, o.budget = 64ull << 30;
  Q4xForward* f = q4x_forward_create_with(w, nullptr, &o, err);
  CHECK(f);
  const Q4xLayer* L = &w->layer[0];
  const uint32_t D = (uint32_t) w->geo.n_embd, N = 65;  // > Q4X_SIDE_STEP (64): triggers fused mm_tokens_swiglu_x16
  CHECK(f->bf16_mm && q4x_type(f, L->sh_gate) == QUANT_BF16R && q4x_type(f, L->sh_up) == QUANT_BF16R &&
        q4x_type(f, L->router) == QUANT_BF16R);
  q4x_forward_reading(f, true);  // force mm/mm_group on n=1 so n=1 and n=65 are 0-ULP comparable
  std::vector<float> hmix((size_t) N * D);
  for (size_t i = 0; i < hmix.size(); i++) hmix[i] = 0.05f * std::sin((float) (i * 13 + 7));
  CHECK(hipMemcpy(f->b.mixed, hmix.data(), hmix.size() * 4, hipMemcpyHostToDevice) == hipSuccess);
  CHECK(mm_x16(f->b.mixed, D, N, D, f->b.x16, f->b.overflow, nullptr));
  CHECK(q4x_moe_shared(f, L, N) && q4x_moe(f, L, N, nullptr) && hipDeviceSynchronize() == hipSuccess);
  std::vector<float> sh_bat((size_t) N * D), sl_bat(N), out_bat((size_t) N * D);
  CHECK(hipMemcpy(sh_bat.data(), f->b.sh, sh_bat.size() * 4, hipMemcpyDeviceToHost) == hipSuccess &&
        hipMemcpy(sl_bat.data(), f->b.sl, sl_bat.size() * 4, hipMemcpyDeviceToHost) == hipSuccess &&
        hipMemcpy(out_bat.data(), f->b.out, out_bat.size() * 4, hipMemcpyDeviceToHost) == hipSuccess);
  // Compare against n=1 (side-stream path) token-by-token on representative rows
  std::vector<float> sh1(D), out1(D);
  float sl1 = 0.0f;
  for (uint32_t t : {0u, 1u, 15u, 16u, 33u, 64u}) {
    CHECK(hipMemcpy(f->b.mixed, hmix.data() + (size_t) t * D, D * 4, hipMemcpyHostToDevice) == hipSuccess);
    CHECK(mm_x16(f->b.mixed, D, 1, D, f->b.x16, f->b.overflow, nullptr));
    CHECK(q4x_moe_shared(f, L, 1) && q4x_moe(f, L, 1, nullptr) && hipDeviceSynchronize() == hipSuccess);
    CHECK(hipMemcpy(sh1.data(), f->b.sh, D * 4, hipMemcpyDeviceToHost) == hipSuccess &&
          hipMemcpy(&sl1, f->b.sl, 4, hipMemcpyDeviceToHost) == hipSuccess &&
          hipMemcpy(out1.data(), f->b.out, D * 4, hipMemcpyDeviceToHost) == hipSuccess);
    CHECK(std::memcmp(sh1.data(), sh_bat.data() + (size_t) t * D, D * 4) == 0);
    CHECK(std::memcmp(&sl1, &sl_bat[t], 4) == 0);
    CHECK(std::memcmp(out1.data(), out_bat.data() + (size_t) t * D, D * 4) == 0);
  }
  // P1-1: result_norm probe modifying b->mixed in place MUST NOT be bypassed by stale x16_head
  {
    Q4xSeq* sp = q4x_seq_create(f, err);
    CHECK(sp);
    q4x_forward_reading(f, false);
    const int32_t tok = 1000;
    const uint32_t one = 1u;
    const uint32_t V = (uint32_t) w->geo.n_vocab;
    CHECK(q4x_step(f, &sp, &one, 1, &tok, 0, err));
    std::vector<float> base_lg(V), mod_lg(V);
    CHECK(hipMemcpy(base_lg.data(), q4x_logits(f), (size_t) V * 4, hipMemcpyDeviceToHost) == hipSuccess);
    CHECK(q4x_seq_reset(sp));
    struct ProbeCtx { bool hit; } pctx = {false};
    auto probe_cb = [](const char* step, int, int, void* dev, uint64_t n, bool, void* arg) {
      if (std::strcmp(step, "result_norm") == 0 && n > 0) {
        ((ProbeCtx*) arg)->hit = true;
        std::vector<float> tmp(n);
        CHECK(hipMemcpy(tmp.data(), dev, n * 4, hipMemcpyDeviceToHost) == hipSuccess);
        for (uint64_t i = 0; i < n; i++) tmp[i] += 1.0f;
        CHECK(hipMemcpy(dev, tmp.data(), n * 4, hipMemcpyHostToDevice) == hipSuccess);
      }
    };
    q4x_forward_probe(f, probe_cb, &pctx);
    CHECK(q4x_step(f, &sp, &one, 1, &tok, 0, err));
    q4x_forward_probe(f, nullptr, nullptr);
    CHECK(pctx.hit);
    CHECK(hipMemcpy(mod_lg.data(), q4x_logits(f), (size_t) V * 4, hipMemcpyDeviceToHost) == hipSuccess);
    CHECK(std::memcmp(base_lg.data(), mod_lg.data(), (size_t) V * 4) != 0);
    q4x_seq_destroy(sp);
    std::printf("  P1-1 result_norm probe teacher-forcing (x16_head bypassed): ok\n");
  }

  q4x_forward_destroy(f);
  q4x_weights_destroy(w);
  gguf_destroy(tab);
  gguf_destroy(g);
  std::printf("  BF16R MoE shared (fused n=65 vs side n=1) + routed parity: ok (0-ULP)\n");
}

int main() {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  std::printf("[test_q4x_safety_gpu] start\n");
  int ndev = 0;
  if (hipGetDeviceCount(&ndev) != hipSuccess || !ndev) {
    std::printf("[test_q4x_safety_gpu] skipped: no GPU\n");
    return 77;
  }
  check_null_guards();
  check_side_validation();
  check_moe_tiles_fail_closed();
  check_kernel_bounds_and_edge_cases();
  check_prefill_v293_parity();
  check_bf16r_moe_parity();
  check_model_backed();
  check_dflash_mark_ring();
  check_commit4_q4x_invariants();
  std::printf("[test_q4x_safety_gpu] ok\n");
  return 0;
}
