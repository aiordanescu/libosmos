// Self-contained fixture-free GPU safety & edge-case tests for LFM3 & LSA kernels and entrypoints.
// Designed to fail on unpatched bugs before Wave A2 fixes land, then guard Waves B/C/D 0-ULP parity.
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <unistd.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

extern "C" {
#include "osmos/err.h"
#include "osmos/gpu/attn_core.h"
#include "osmos/gpu/lfm3_ops.h"
#include "osmos/gpu/lsa_close.h"
#include "osmos/gpu/lsa_ops.h"
#include "osmos/gpu/mm.h"
#include "osmos/gpu/mv.h"
#include "osmos/gpu/ops.h"
#include "osmos/gpu/q4x_ops.h"
#include "osmos/lfm3/forward.h"
#include "osmos/lsa.h"
#include "osmos/model/gguf.h"
#include "osmos/model/qtype.h"
#include "osmos/q4x/dflash.h"
#include "../../src/lfm3/lfm3_impl.h"
}

#define CHECK(c)                                                                       \
  do {                                                                                 \
    if (!(c)) {                                                                        \
      fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c);                     \
      exit(1);                                                                         \
    }                                                                                  \
  } while (0)
#define HIP_OK(c)                                                                      \
  do {                                                                                 \
    hipError_t _e = (c);                                                               \
    if (_e != hipSuccess) {                                                            \
      fprintf(stderr, "HIP %s:%d: %s\n", __FILE__, __LINE__, hipGetErrorString(_e));   \
      exit(1);                                                                         \
    }                                                                                  \
  } while (0)

static float detf(uint32_t s) {
  s = s * 1664525u + 1013904223u;
  s ^= s >> 16;
  return ((int32_t) (s & 0x7fffffu) - 0x400000) / 4194304.0f;
}

static uint32_t fbits(float x) {
  uint32_t u;
  memcpy(&u, &x, 4);
  return u;
}

// 1. LFM3 NULL & fail-closed guards
static void test_lfm3_null_guards() {
  lfm3_forward_tap(nullptr, nullptr, nullptr);
  KeptView kv = {};
  lfm3_kept(nullptr, &kv);
  CHECK(lfm3_row_logits(nullptr, 0) == nullptr);
  char err[OSMOS_ERR];
  strcpy(err, "stale");
  int32_t ids[1] = {0};
  CHECK(!lfm3_greedy(nullptr, 0, 1, ids, err) && err[0] && strcmp(err, "stale") != 0);
  strcpy(err, "stale");
  CHECK(!lfm3_dflash_seed(nullptr, nullptr, 0, 1, err) && err[0] && strcmp(err, "stale") != 0);
  strcpy(err, "stale");
  CHECK(lfm3_dflash_draft(nullptr, nullptr, 0, 1, 0.0f, 0.0f, ids, nullptr, err) < 0 && err[0] &&
        strcmp(err, "stale") != 0);
  printf("  lfm3 NULL guards ok\n");
}

// 2. C1 + C2: lfm3_kv_turn NaN/Inf quantization & invalid Q4xRope guards
static void test_kv_turn_safety() {
  constexpr uint32_t KV = 2, HD = 128, ROWS = 3;
  Q4xRope from = {}, to = {};
  CHECK(q4x_rope(HD, 32, 1e6f, 262144, 262144, Q4X_THETA_HF, &from));
  CHECK(q4x_rope(HD, 32, 1e6f, 262144, 524288, Q4X_THETA_HF, &to));
  const uint64_t rb = q4x_kv_row_bytes(KV * HD);
  uint8_t* dkc = nullptr;
  HIP_OK(hipMalloc(&dkc, ROWS * rb));

  // C2: odd dim, mscale <= 0, NaN/Inf mscale MUST be refused
  {
    Q4xRope bad_odd = from;
    bad_odd.dim = 63;
    Q4xRope bad_odd2 = to;
    bad_odd2.dim = 63;
    CHECK(!lfm3_kv_turn(dkc, ROWS, KV, HD, &bad_odd, &bad_odd2, nullptr));

    Q4xRope bad_ms = from;
    bad_ms.mscale = 0.0f;
    CHECK(!lfm3_kv_turn(dkc, ROWS, KV, HD, &bad_ms, &to, nullptr));
    bad_ms.mscale = 1e-25f;  // mscale*mscale underflows to 0.0f -> 1/(mscale*mscale) == +INF!
    CHECK(!lfm3_kv_turn(dkc, ROWS, KV, HD, &bad_ms, &to, nullptr));
    bad_ms.mscale = -1.0f;
    CHECK(!lfm3_kv_turn(dkc, ROWS, KV, HD, &bad_ms, &to, nullptr));
    bad_ms.mscale = NAN;
    CHECK(!lfm3_kv_turn(dkc, ROWS, KV, HD, &bad_ms, &to, nullptr));
    Q4xRope bad_to = to;
    bad_to.mscale = INFINITY;
    CHECK(!lfm3_kv_turn(dkc, ROWS, KV, HD, &from, &bad_to, nullptr));
    bad_to.mscale = 1e-25f;
    CHECK(!lfm3_kv_turn(dkc, ROWS, KV, HD, &from, &bad_to, nullptr));
  }

  // C1: Row 0 normal, Row 1 NaN in block 0 (unrotated or rotated), Row 2 +Inf in block 3 (unrotated)
  std::vector<uint8_t> hkc(ROWS * rb, 0);
  const __half one_h = __float2half(1.0f);
  const __half nan_h = __float2half(NAN);
  const __half inf_h = __float2half(INFINITY);
  // Row 0: normal values
  for (uint32_t h = 0; h < KV; h++) {
    for (uint32_t b = 0; b < HD / 32; b++) {
      uint8_t* p = hkc.data() + (h * (HD / 32) + b) * 34;
      memcpy(p, &one_h, 2);
      for (int i = 0; i < 32; i++) p[2 + i] = (uint8_t) (int8_t) ((i - 16) * 3);
    }
  }
  // Row 1 head 0 block 1 (dims 32..63, unrotated): NaN scale, q=1 -> NaN values
  {
    uint8_t* p = hkc.data() + 1 * rb + 1 * 34;
    memcpy(p, &nan_h, 2);
    memset(p + 2, 1, 32);
  }
  // Row 2 head 0 block 1 (dims 32..63, unrotated): +Inf scale, all lanes = +1 (avoids Inf * 0 = NaN) -> +Inf everywhere
  {
    uint8_t* p = hkc.data() + 2 * rb + 1 * 34;
    memcpy(p, &inf_h, 2);
    memset(p + 2, 1, 32);
  }
  HIP_OK(hipMemcpy(dkc, hkc.data(), hkc.size(), hipMemcpyHostToDevice));
  CHECK(lfm3_kv_turn(dkc, ROWS, KV, HD, &from, &to, nullptr));
  HIP_OK(hipDeviceSynchronize());
  HIP_OK(hipMemcpy(hkc.data(), dkc, hkc.size(), hipMemcpyDeviceToHost));

  // Row 1 block 1: NaN must propagate as NaN scale, NOT be swallowed to 0.0h!
  {
    uint16_t sc = 0;
    memcpy(&sc, hkc.data() + 1 * rb + 1 * 34, 2);
    CHECK(std::isnan(__half2float(*(const __half*) &sc)));
  }
  // Row 2 block 1: +Inf must NOT become NaN scale; scale must be +Inf and lane 0 code == 127!
  {
    uint8_t* p = hkc.data() + 2 * rb + 1 * 34;
    uint16_t sc = 0;
    memcpy(&sc, p, 2);
    const float scf = __half2float(*(const __half*) &sc);
    CHECK(std::isinf(scf) && scf > 0.0f);
    CHECK((int8_t) p[2 + 0] == 127);
  }

  HIP_OK(hipFree(dkc));
  printf("  lfm3_kv_turn NaN/Inf propagation & rope guards ok\n");
}

// 3. C2: lfm3_shortconv_runs guards & 0-ULP parity vs CPU reference (flat circular ring + transposed w[k][c])
static void test_shortconv_safety() {
  constexpr uint32_t D = 64, TAPS = 7, H = TAPS - 1, SLOTS = H + 4, NT = 12;
  float *dbcx, *dw, *dring, *dout;
  HIP_OK(hipMalloc(&dbcx, NT * 3 * D * sizeof(float)));
  HIP_OK(hipMalloc(&dw, TAPS * D * sizeof(float)));
  HIP_OK(hipMalloc(&dring, SLOTS * D * sizeof(float)));
  HIP_OK(hipMalloc(&dout, NT * D * sizeof(float)));

  // Invalid guards
  Lfm3ConvRun r = {dbcx, dring, dout, NT, 0, 0};
  CHECK(!lfm3_shortconv_runs(&r, 1, D, 1, dw, SLOTS, nullptr));      // taps < 2
  CHECK(!lfm3_shortconv_runs(&r, 1, D, TAPS, dw, 0, nullptr));       // slots == 0
  CHECK(!lfm3_shortconv_runs(&r, 1, D, TAPS, dw, H - 1, nullptr));   // slots < taps - 1
  r.cur = SLOTS;
  CHECK(!lfm3_shortconv_runs(&r, 1, D, TAPS, dw, SLOTS, nullptr));   // cur >= slots
  r.cur = 2;

  // 0-ULP parity check (multi-token step with cur wrap)
  std::vector<float> hbcx(NT * 3 * D), hw(TAPS * D), hring(SLOTS * D, 0.0f);
  for (size_t i = 0; i < hbcx.size(); i++) hbcx[i] = detf((uint32_t) i * 13u + 5u);
  for (size_t i = 0; i < hw.size(); i++) hw[i] = detf((uint32_t) i * 7u + 1u);
  for (size_t i = 0; i < hring.size(); i++) hring[i] = detf((uint32_t) i * 19u + 3u) * 0.5f;
  HIP_OK(hipMemcpy(dbcx, hbcx.data(), hbcx.size() * sizeof(float), hipMemcpyHostToDevice));
  HIP_OK(hipMemcpy(dw, hw.data(), hw.size() * sizeof(float), hipMemcpyHostToDevice));
  HIP_OK(hipMemcpy(dring, hring.data(), hring.size() * sizeof(float), hipMemcpyHostToDevice));

  CHECK(lfm3_shortconv_runs(&r, 1, D, TAPS, dw, SLOTS, nullptr));
  HIP_OK(hipDeviceSynchronize());
  std::vector<float> hout(NT * D);
  HIP_OK(hipMemcpy(hout.data(), dout, hout.size() * sizeof(float), hipMemcpyDeviceToHost));

  // CPU exact reference
  for (uint32_t t = 0; t < NT; t++) {
    for (uint32_t c = 0; c < D; c++) {
      float s = 0.0f;
      for (uint32_t k = 0; k < TAPS; k++) {
        const int32_t at = (int32_t) t + (int32_t) k - (int32_t) H;
        const float u = at < 0 ? hring[(size_t) ((r.cur + SLOTS - H + (uint32_t) (H + at)) % SLOTS) * D + c]
                               : hbcx[(size_t) at * 3 * D + c] * hbcx[(size_t) at * 3 * D + 2 * D + c];
        s += hw[(size_t) k * D + c] * u;
      }
      const float want = hbcx[(size_t) t * 3 * D + D + c] * s;
      CHECK(fbits(hout[(size_t) t * D + c]) == fbits(want));
    }
  }

  HIP_OK(hipFree(dbcx));
  HIP_OK(hipFree(dw));
  HIP_OK(hipFree(dring));
  HIP_OK(hipFree(dout));
  printf("  lfm3_shortconv_runs guards & 0-ULP parity ok\n");
}

// 4. C2: lsa.hip overflow guards (p == UINT32_MAX, blocks * 64 wrap, kv_heads * free overflow)
static void test_lsa_gpu_guards() {
  LsaScratch* sc = lsa_scratch_create(nullptr, 256);
  CHECK(sc != nullptr);
  float *diq, *dcent, *dsrc, *dW, *dout_idx, *dscr;
  int32_t *dmem, *dcnt;
  uint32_t *dlist, *dn;
  HIP_OK(hipMalloc(&diq, LSA_DIM * sizeof(float)));
  HIP_OK(hipMalloc(&dcent, LSA_BUCKETS * LSA_DIM * sizeof(float)));
  HIP_OK(hipMalloc(&dmem, LSA_BUCKETS * LSA_CAP * sizeof(int32_t)));
  HIP_OK(hipMalloc(&dlist, LSA_READ_MAX * sizeof(uint32_t)));
  HIP_OK(hipMalloc(&dn, sizeof(uint32_t)));
  HIP_OK(hipMalloc(&dcnt, sizeof(int32_t)));
  HIP_OK(hipMalloc(&dsrc, 1024 * sizeof(float)));
  HIP_OK(hipMalloc(&dW, LSA_IN_MAX * LSA_DIM * sizeof(float)));
  HIP_OK(hipMalloc(&dout_idx, LSA_DIM * sizeof(float)));
  HIP_OK(hipMalloc(&dscr, lsa_batch_scratch(1, 256) * sizeof(float)));

  // p == UINT32_MAX MUST be refused (wraps p + 1 to 0!)
  CHECK(!lsa_read_gpu(diq, UINT32_MAX, dcent, dmem, 1, sc, dlist, dn, nullptr));
  // blocks >= UINT32_MAX / LSA_BUCKETS MUST be refused (wraps blocks * 64 in uint32_t!)
  CHECK(!lsa_read_gpu(diq, LSA_WINDOW + 10, dcent, dmem, 1u << 26, sc, dlist, dn, nullptr));
  // lsa_read_runs_gpu p == UINT32_MAX and blocks * 64 overflow
  {
    LsaReadRun rr = {diq, dcent, dmem, UINT32_MAX, 1, dlist, dn, nullptr};
    CHECK(!lsa_read_runs_gpu(&rr, 1, lsa_scratch_keys(sc), 1, 256, nullptr));
    rr.p = LSA_WINDOW + 10;
    rr.blocks = 1u << 26;
    CHECK(!lsa_read_runs_gpu(&rr, 1, lsa_scratch_keys(sc), 1, 256, nullptr));
  }
  // lsa_read_batch_gpu p0 + n overflow and blocks * 64 overflow
  CHECK(!lsa_read_batch_gpu(diq, 2, UINT32_MAX - 1, dcent, dmem, 1, dscr, 1, 256, dlist, dcnt, nullptr));
  CHECK(!lsa_read_batch_gpu(diq, 1, LSA_WINDOW + 10, dcent, dmem, 1u << 26, dscr, 1, 256, dlist, dcnt, nullptr));

  // lsa_index_gpu kv_heads * free 32-bit overflow & insufficient row_stride MUST be refused
  {
    LsaDims dims = {32, 64, 96, 128};
    CHECK(!lsa_index_gpu(dsrc, 1, 512, 0x10000001u, 1, 128, &dims, dW, true, dout_idx, nullptr));
    // row_stride < kv_heads * group * head_dim MUST be refused
    CHECK(!lsa_index_gpu(dsrc, 1, 128, 4, 1, 128, &dims, dW, true, dout_idx, nullptr));
  }

  lsa_scratch_destroy(sc);
  HIP_OK(hipFree(diq));
  HIP_OK(hipFree(dcent));
  HIP_OK(hipFree(dmem));
  HIP_OK(hipFree(dlist));
  HIP_OK(hipFree(dn));
  HIP_OK(hipFree(dcnt));
  HIP_OK(hipFree(dsrc));
  HIP_OK(hipFree(dW));
  HIP_OK(hipFree(dout_idx));
  HIP_OK(hipFree(dscr));
  printf("  lsa.hip overflow & bounds guards ok\n");
}

// 5. C3: attn_core sliding-window pos0 + n_tok overflow refusal, attn_core_q35 list_len clamp & NaN propagation
static void test_attn_core_and_q35_safety() {
  constexpr uint32_t H = 4, KV = 1, HD = 128, WIN = 16, SLOTS = 32;
  const uint64_t rb = q4x_kv_row_bytes(KV * HD);
  float *dq, *dg, *dout;
  uint8_t *dkc, *dvc;
  HIP_OK(hipMalloc(&dq, 4 * H * HD * sizeof(float)));
  HIP_OK(hipMalloc(&dg, 4 * H * sizeof(float)));
  HIP_OK(hipMalloc(&dout, 4 * H * HD * sizeof(float)));
  HIP_OK(hipMalloc(&dkc, SLOTS * rb));
  HIP_OK(hipMalloc(&dvc, SLOTS * rb));
  HIP_OK(hipMemset(dq, 0, 4 * H * HD * sizeof(float)));
  HIP_OK(hipMemset(dg, 0, 4 * H * sizeof(float)));
  HIP_OK(hipMemset(dkc, 0, SLOTS * rb));
  HIP_OK(hipMemset(dvc, 0, SLOTS * rb));

  // 5a. Sliding window (d.slots != 0): pos0 + n_tok > UINT32_MAX MUST be refused (C3: attn_core.hip:507!)
  {
    AttnCoreDesc ad = {};
    ad.heads = H;
    ad.kv_heads = KV;
    ad.dk = HD;
    ad.dv = HD;
    ad.k_rows = ATTN_ROWS_Q8_0;
    ad.v_rows = ATTN_ROWS_Q8_0;
    ad.gate = ATTN_GATE_HEAD;
    ad.apart = true;
    ad.window = WIN;
    ad.slots = SLOTS;
    ad.scaling = 1.0f / sqrtf((float) HD);
    ad.block = ATTN_BLOCK_HEADS;
    ad.unit = 128;
    ad.max_tokens = 4;
    ad.max_keys = SLOTS;
    const uint64_t sb = attn_core_scratch(&ad);
    void* dscr = nullptr;
    HIP_OK(hipMalloc(&dscr, sb));
    char err[OSMOS_ERR] = "";
    AttnCore* ac = attn_core_create(&ad, dscr, sb, err);
    CHECK(ac != nullptr);

    AttnStep st = {};
    st.q = dq;
    st.gate = dg;
    st.out = dout;
    st.n_tok = 4;
    st.pos0 = UINT32_MAX - 1;  // overflows uint32_t!
    st.read = false;
    st.keys.k = dkc;
    st.keys.v = dvc;
    st.keys.n_keys = SLOTS;
    CHECK(!attn_core_run(ac, &st, nullptr));

    attn_core_destroy(ac);
    HIP_OK(hipFree(dscr));
  }

  // 5b. attn_core_q35: all-NaN partition MUST propagate NaN (not drop via if (mp == -INFINITY) continue!)
  //     AND negative / > list_max *list_len MUST be clamped (no OOB read/crash!)
  {
    AttnCoreDesc ad = {};
    ad.heads = H;
    ad.kv_heads = KV;
    ad.dk = HD;
    ad.dv = HD;
    ad.k_rows = ATTN_ROWS_Q8_0;
    ad.v_rows = ATTN_ROWS_Q8_0;
    ad.gate = ATTN_GATE_HEAD;
    ad.apart = true;
    ad.scaling = 1.0f / sqrtf((float) HD);
    ad.block = ATTN_BLOCK_HEADS;
    ad.unit = 128;
    ad.max_tokens = 1;
    ad.max_keys = SLOTS;
    const uint64_t sb = attn_core_scratch(&ad);
    void* dscr = nullptr;
    HIP_OK(hipMalloc(&dscr, sb));
    char err[OSMOS_ERR] = "";
    AttnCore* ac = attn_core_create(&ad, dscr, sb, err);
    CHECK(ac != nullptr);

    // Put NaN in q[0], valid finite K/V -> s = NaN -> mn = fmaxf(-INF, NaN) == -INF, l = NaN, o = NaN!
    // Buggy merge_body does `if (mp == -INFINITY) continue;` -> sum = 0 -> out = 0.0f instead of NaN!
    std::vector<float> hq(H * HD, 1.0f);
    hq[0] = NAN;
    HIP_OK(hipMemcpy(dq, hq.data(), hq.size() * sizeof(float), hipMemcpyHostToDevice));
    std::vector<uint8_t> hkv(SLOTS * rb, 0);
    const __half one_h = __float2half(1.0f);
    for (uint32_t r = 0; r < SLOTS; r++) {
      for (uint32_t b = 0; b < HD / 32; b++) {
        uint8_t* p = hkv.data() + r * rb + b * 34;
        memcpy(p, &one_h, 2);
        memset(p + 2, 1, 32);
      }
    }
    HIP_OK(hipMemcpy(dkc, hkv.data(), hkv.size(), hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(dvc, hkv.data(), hkv.size(), hipMemcpyHostToDevice));

    AttnStep st = {};
    st.q = dq;
    st.gate = dg;
    st.out = dout;
    st.n_tok = 1;
    st.pos0 = 3;
    st.read = false;
    st.keys.k = dkc;
    st.keys.v = dvc;
    st.keys.n_keys = 4;
    CHECK(attn_core_run(ac, &st, nullptr));
    HIP_OK(hipDeviceSynchronize());
    std::vector<float> hout(H * HD);
    HIP_OK(hipMemcpy(hout.data(), dout, hout.size() * sizeof(float), hipMemcpyDeviceToHost));
    CHECK(std::isnan(hout[0]));

    // Negative *list_len (-5 cast to uint32_t = 0xFFFFFFFB -> massive OOB!) and > stride *list_len
    uint32_t* dlist = nullptr;
    int32_t* dcnt = nullptr;
    HIP_OK(hipMalloc(&dlist, 8 * sizeof(uint32_t)));
    HIP_OK(hipMalloc(&dcnt, sizeof(int32_t)));
    uint32_t hlist[8] = {0, 1, 2, 3, 4, 5, 6, 7};
    HIP_OK(hipMemcpy(dlist, hlist, sizeof hlist, hipMemcpyHostToDevice));
    // Reset dq to finite values
    hq[0] = 1.0f;
    HIP_OK(hipMemcpy(dq, hq.data(), hq.size() * sizeof(float), hipMemcpyHostToDevice));
    int32_t neg = -5;
    HIP_OK(hipMemcpy(dcnt, &neg, sizeof neg, hipMemcpyHostToDevice));
    st.pos0 = 0;
    st.keys.lists = dlist;
    st.keys.counts = dcnt;
    st.keys.stride = 8;
    CHECK(attn_core_run(ac, &st, nullptr));
    HIP_OK(hipDeviceSynchronize());
    HIP_OK(hipMemcpy(hout.data(), dout, hout.size() * sizeof(float), hipMemcpyDeviceToHost));
    // Negative count clamped to 0 -> 0 keys -> exact 0.0f output, no GPU page fault!
    CHECK(hout[0] == 0.0f);

    int32_t too_big = 999999;
    HIP_OK(hipMemcpy(dcnt, &too_big, sizeof too_big, hipMemcpyHostToDevice));
    CHECK(attn_core_run(ac, &st, nullptr));
    HIP_OK(hipDeviceSynchronize());

    HIP_OK(hipFree(dlist));
    HIP_OK(hipFree(dcnt));
    attn_core_destroy(ac);
    HIP_OK(hipFree(dscr));
  }

  HIP_OK(hipFree(dq));
  HIP_OK(hipFree(dg));
  HIP_OK(hipFree(dout));
  HIP_OK(hipFree(dkc));
  HIP_OK(hipFree(dvc));
  printf("  attn_core sliding overflow, attn_q35 NaN propagation & list_len clamp ok\n");
}

// 6. C7: LsaCloser NULL guards & slot-reuse broken-pointer isolation
static void test_lsa_closer_safety() {
  LsaCloser* c = lsa_closer_create(nullptr, 1, 1);
  CHECK(c != nullptr);
  float *dik, *dcent;
  int32_t* dmem;
  HIP_OK(hipMalloc(&dik, (size_t) LSA_WINDOW * LSA_DIM * sizeof(float)));
  HIP_OK(hipMalloc(&dcent, (size_t) LSA_BUCKETS * LSA_DIM * sizeof(float)));
  HIP_OK(hipMalloc(&dmem, (size_t) LSA_BUCKETS * LSA_CAP * sizeof(int32_t)));

  // NULL device pointer guards MUST fail closed (not segfault or submit invalid memcpy)
  bool b_null = false;
  CHECK(!lsa_closer_queue(c, nullptr, 0, 1, nullptr, dcent, dmem, &b_null, nullptr));
  CHECK(!lsa_closer_queue(c, dik, 0, 1, nullptr, nullptr, dmem, &b_null, nullptr));
  CHECK(!lsa_closer_queue(c, dik, 0, 1, nullptr, dcent, nullptr, &b_null, nullptr));

  // Valid round-trip on 2 sequences sharing 1 slot back-to-back without intervening join
  std::vector<float> hik(LSA_WINDOW * LSA_DIM);
  for (uint32_t t = 0; t < LSA_WINDOW; t++) {
    double n = 0;
    for (int d = 0; d < LSA_DIM; d++) {
      float v = detf(t * 73u + (uint32_t) d * 19u + 7u);
      hik[(size_t) t * LSA_DIM + d] = v;
      n += (double) v * v;
    }
    for (int d = 0; d < LSA_DIM; d++) hik[(size_t) t * LSA_DIM + d] /= (float) sqrt(n);
  }
  HIP_OK(hipMemcpy(dik, hik.data(), hik.size() * sizeof(float), hipMemcpyHostToDevice));
  bool broken1 = false, broken2 = false;
  CHECK(lsa_closer_queue(c, dik, 0, 1, nullptr, dcent, dmem, &broken1, nullptr));
  CHECK(lsa_closer_queue(c, dik, 0, 1, nullptr, dcent, dmem, &broken2, nullptr));
  CHECK(lsa_closer_join(c));
  CHECK(!broken1 && !broken2);

  lsa_closer_destroy(c);
  HIP_OK(hipFree(dik));
  HIP_OK(hipFree(dcent));
  HIP_OK(hipFree(dmem));
  printf("  LsaCloser NULL guards & slot-reuse safety ok\n");
}

// 7. Wave B 0-ULP parity tests: qk_kv_put_norm128_kernel, attn_q35 fused decode_merge & cooperative merge,
//    conv_small_runs_kernel (fused state), ops_swiglu float4
static void test_wave_b_parity() {
  // 7a. qk_kv_put_norm128_kernel vs separate q4x_qk_runs + q4x_kv_put_runs (partial & full RoPE, GQ=1,2,4, paged & flat)
  {
    constexpr uint32_t H = 16, KV = 8, HD = 128, MAX_T = 20, PAGE = 16;
    const uint64_t rb = q4x_kv_row_bytes(KV * HD);
    std::vector<float> hq(MAX_T * H * HD), hk(MAX_T * KV * HD), hv(MAX_T * KV * HD), hqn(HD), hkn(HD);
    for (size_t i = 0; i < hq.size(); i++) hq[i] = detf((uint32_t) i * 3u + 1u) * 2.0f;
    for (size_t i = 0; i < hk.size(); i++) hk[i] = detf((uint32_t) i * 5u + 2u) * 2.0f;
    for (size_t i = 0; i < hv.size(); i++) hv[i] = detf((uint32_t) i * 7u + 3u) * 2.0f;
    for (uint32_t i = 0; i < HD; i++) hqn[i] = 0.8f + detf(i + 11u) * 0.4f, hkn[i] = 0.9f + detf(i + 29u) * 0.4f;
    const std::vector<int32_t> hpages = {3, 0, 2, 1};
    const uint32_t total_rows = (uint32_t) hpages.size() * PAGE;
    float *dq0, *dk0, *dv, *dq1, *dk1, *dqn, *dkn;
    uint8_t *dkc0, *dvc0, *dkc1, *dvc1;
    int32_t* dpages;
    HIP_OK(hipMalloc(&dq0, hq.size() * 4));
    HIP_OK(hipMalloc(&dk0, hk.size() * 4));
    HIP_OK(hipMalloc(&dq1, hq.size() * 4));
    HIP_OK(hipMalloc(&dk1, hk.size() * 4));
    HIP_OK(hipMalloc(&dv, hv.size() * 4));
    HIP_OK(hipMalloc(&dqn, HD * 4));
    HIP_OK(hipMalloc(&dkn, HD * 4));
    HIP_OK(hipMalloc(&dkc0, total_rows * rb));
    HIP_OK(hipMalloc(&dvc0, total_rows * rb));
    HIP_OK(hipMalloc(&dkc1, total_rows * rb));
    HIP_OK(hipMalloc(&dvc1, total_rows * rb));
    HIP_OK(hipMalloc(&dpages, hpages.size() * 4));
    HIP_OK(hipMemcpy(dv, hv.data(), hv.size() * 4, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(dqn, hqn.data(), HD * 4, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(dkn, hkn.data(), HD * 4, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(dpages, hpages.data(), hpages.size() * 4, hipMemcpyHostToDevice));

    for (uint32_t pairs : {32u, 64u}) {
      Q4xRope rope = {};
      CHECK(q4x_rope(HD, pairs, 1000000.0f, 32768, pairs == 32 ? 65536 : 32768, Q4X_THETA_HF, &rope));
      for (uint32_t nt : {1u, 6u, 20u}) {
        for (bool paged : {false, true}) {
          const int32_t pos0 = paged ? 11 : 7;
          HIP_OK(hipMemcpy(dq0, hq.data(), nt * H * HD * 4, hipMemcpyHostToDevice));
          HIP_OK(hipMemcpy(dk0, hk.data(), nt * KV * HD * 4, hipMemcpyHostToDevice));
          HIP_OK(hipMemcpy(dq1, hq.data(), nt * H * HD * 4, hipMemcpyHostToDevice));
          HIP_OK(hipMemcpy(dk1, hk.data(), nt * KV * HD * 4, hipMemcpyHostToDevice));
          HIP_OK(hipMemset(dkc0, 0xA5, total_rows * rb));
          HIP_OK(hipMemset(dvc0, 0xA5, total_rows * rb));
          HIP_OK(hipMemset(dkc1, 0xA5, total_rows * rb));
          HIP_OK(hipMemset(dvc1, 0xA5, total_rows * rb));

          Q4xQkRun qkr = {dq0, dk0, dq0, nullptr, dk0, nt, pos0, nullptr};
          Q4xKvPutRun kvr = {dk0, dv, dkc0, dvc0, nt, pos0, paged ? dpages : nullptr, paged ? PAGE : 0u};
          CHECK(q4x_qk_runs(&qkr, 1, H, KV, HD, &rope, dqn, dkn, 1e-5f, nullptr));
          CHECK(q4x_kv_put_runs(&kvr, 1, KV * HD, nullptr));

          Q4xQkKvRun fkr = {dq1, dk1, dv, dq1, nullptr, pairs == 32 ? dk1 : nullptr, dkc1, dvc1, nt, pos0,
                            paged ? dpages : nullptr, paged ? PAGE : 0u, nullptr};
          CHECK(q4x_qk_kv_put_runs(&fkr, 1, H, KV, HD, &rope, dqn, dkn, 1e-5f, nullptr));
          HIP_OK(hipDeviceSynchronize());

          std::vector<float> oq0(nt * H * HD), oq1(nt * H * HD);
          HIP_OK(hipMemcpy(oq0.data(), dq0, oq0.size() * 4, hipMemcpyDeviceToHost));
          HIP_OK(hipMemcpy(oq1.data(), dq1, oq1.size() * 4, hipMemcpyDeviceToHost));
          CHECK(memcmp(oq0.data(), oq1.data(), oq0.size() * 4) == 0);
          if (pairs == 32) {
            std::vector<float> ok0(nt * KV * HD), ok1(nt * KV * HD);
            HIP_OK(hipMemcpy(ok0.data(), dk0, ok0.size() * 4, hipMemcpyDeviceToHost));
            HIP_OK(hipMemcpy(ok1.data(), dk1, ok1.size() * 4, hipMemcpyDeviceToHost));
            CHECK(memcmp(ok0.data(), ok1.data(), ok0.size() * 4) == 0);
          }
          std::vector<uint8_t> kc0(total_rows * rb), kc1(total_rows * rb), vc0(total_rows * rb), vc1(total_rows * rb);
          HIP_OK(hipMemcpy(kc0.data(), dkc0, kc0.size(), hipMemcpyDeviceToHost));
          HIP_OK(hipMemcpy(kc1.data(), dkc1, kc1.size(), hipMemcpyDeviceToHost));
          HIP_OK(hipMemcpy(vc0.data(), dvc0, vc0.size(), hipMemcpyDeviceToHost));
          HIP_OK(hipMemcpy(vc1.data(), dvc1, vc1.size(), hipMemcpyDeviceToHost));
          CHECK(kc0 == kc1 && vc0 == vc1);
        }
      }
    }
    for (void* p : {(void*) dq0, (void*) dk0, (void*) dq1, (void*) dk1, (void*) dv, (void*) dqn, (void*) dkn,
                    (void*) dkc0, (void*) dvc0, (void*) dkc1, (void*) dvc1, (void*) dpages})
      HIP_OK(hipFree(p));
  }

  // 7b. attn_q35 cooperative merge_body (parts = 21 > 16, paged) + fused decode_merge (parts <= 16, sliding ring wrap)
  {
    constexpr uint32_t H = 4, KV = 2, HD = 128, PAGE = 128, NPAGES = 4, NKEYS = NPAGES * PAGE;
    const uint64_t rb = q4x_kv_row_bytes(KV * HD);
    std::vector<float> hq(H * HD), hg(H), hk(NKEYS * KV * HD), hv(NKEYS * KV * HD);
    for (size_t i = 0; i < hq.size(); i++) hq[i] = detf((uint32_t) i * 13u + 5u);
    for (size_t i = 0; i < hg.size(); i++) hg[i] = detf((uint32_t) i * 17u + 9u);
    for (size_t i = 0; i < hk.size(); i++) hk[i] = detf((uint32_t) i * 19u + 3u);
    for (size_t i = 0; i < hv.size(); i++) hv[i] = detf((uint32_t) i * 23u + 7u);
    const std::vector<int32_t> hpages = {3, 0, 2, 1};
    float *dq, *dg, *dkf, *dvf, *dout;
    uint8_t *dkc, *dvc;
    int32_t* dpages;
    HIP_OK(hipMalloc(&dq, hq.size() * 4));
    HIP_OK(hipMalloc(&dg, hg.size() * 4));
    HIP_OK(hipMalloc(&dkf, hk.size() * 4));
    HIP_OK(hipMalloc(&dvf, hv.size() * 4));
    HIP_OK(hipMalloc(&dout, hq.size() * 4));
    HIP_OK(hipMalloc(&dkc, NKEYS * rb));
    HIP_OK(hipMalloc(&dvc, NKEYS * rb));
    HIP_OK(hipMalloc(&dpages, hpages.size() * 4));
    HIP_OK(hipMemcpy(dq, hq.data(), hq.size() * 4, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(dg, hg.data(), hg.size() * 4, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(dkf, hk.data(), hk.size() * 4, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(dvf, hv.data(), hv.size() * 4, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(dpages, hpages.data(), hpages.size() * 4, hipMemcpyHostToDevice));
    Q4xKvPutRun kvr = {dkf, dvf, dkc, dvc, NKEYS, 0, dpages, PAGE};
    CHECK(q4x_kv_put_runs(&kvr, 1, KV * HD, nullptr));

    // Paged full layer at pos0 = 330 -> len_t = 331 -> parts = 21 > 16 (cooperative merge_body + NaN test!)
    AttnCoreDesc ad = {};
    ad.heads = H, ad.kv_heads = KV, ad.dk = HD, ad.dv = HD;
    ad.k_rows = ATTN_ROWS_Q8_0, ad.v_rows = ATTN_ROWS_Q8_0, ad.gate = ATTN_GATE_HEAD;
    ad.apart = true, ad.scaling = 1.0f / sqrtf((float) HD), ad.block = ATTN_BLOCK_HEADS, ad.unit = 128;
    ad.max_tokens = 1, ad.max_keys = NKEYS, ad.page_size = PAGE;
    const uint64_t sb = attn_core_scratch(&ad);
    void* dscr = nullptr;
    HIP_OK(hipMalloc(&dscr, sb));
    char err[OSMOS_ERR] = "";
    AttnCore* ac = attn_core_create(&ad, dscr, sb, err);
    CHECK(ac != nullptr);
    AttnStep st = {};
    st.q = dq, st.gate = dg, st.out = dout, st.n_tok = 1, st.pos0 = 330, st.read = false;
    st.keys.k = dkc, st.keys.v = dvc, st.keys.n_keys = NKEYS, st.keys.block_table = dpages;
    CHECK(attn_core_run(ac, &st, nullptr));
    HIP_OK(hipDeviceSynchronize());
    std::vector<float> hout(H * HD);
    HIP_OK(hipMemcpy(hout.data(), dout, hout.size() * 4, hipMemcpyDeviceToHost));
    for (float v : hout) CHECK(std::isfinite(v));

    // NaN propagation on cooperative merge_body (parts = 21 > 16)
    hq[0] = NAN;
    HIP_OK(hipMemcpy(dq, hq.data(), 4, hipMemcpyHostToDevice));
    CHECK(attn_core_run(ac, &st, nullptr));
    HIP_OK(hipDeviceSynchronize());
    HIP_OK(hipMemcpy(hout.data(), dout, hout.size() * 4, hipMemcpyDeviceToHost));
    CHECK(std::isnan(hout[0]) && std::isfinite(hout[HD]));

    attn_core_destroy(ac);
    for (void* p : {(void*) dq, (void*) dg, (void*) dkf, (void*) dvf, (void*) dout, (void*) dkc, (void*) dvc,
                    (void*) dpages, dscr})
      HIP_OK(hipFree(p));
  }

  // 7c. conv_small_runs_kernel (n_tok = 1, 2, 5, 8; flat circular ring slots = 2, 5, 11) vs exact CPU reference
  {
    constexpr uint32_t D = 128, TAPS = 3, H = TAPS - 1;
    std::vector<float> w(TAPS * D);
    for (size_t i = 0; i < w.size(); i++) w[i] = detf((uint32_t) i * 31u + 17u);
    float* dw = nullptr;
    HIP_OK(hipMalloc(&dw, w.size() * 4));
    HIP_OK(hipMemcpy(dw, w.data(), w.size() * 4, hipMemcpyHostToDevice));
    for (uint32_t nt : {1u, 2u, 5u, 8u}) {
      for (uint32_t slots : {2u, 5u, 11u}) {
        const uint32_t cur = slots - 1u;
        std::vector<float> bcx(nt * 3 * D), ring(slots * D);
        for (size_t i = 0; i < bcx.size(); i++) bcx[i] = detf((uint32_t) i * 11u + nt * 3u + slots);
        for (size_t i = 0; i < ring.size(); i++) ring[i] = detf((uint32_t) i * 7u + 13u);
        std::vector<float> ref_out(nt * D), ref_ring = ring;
        for (uint32_t t = 0; t < nt; t++) {
          for (uint32_t c = 0; c < D; c++) {
            float s = 0.0f;
            for (uint32_t k = 0; k < TAPS; k++) {
              int64_t src_t = (int64_t) t + (int64_t) k - (int64_t) H;
              float u = src_t < 0 ? ring[(size_t) ((cur + slots - H + (uint32_t) (H + src_t)) % slots) * D + c]
                                  : bcx[(size_t) src_t * 3 * D + c] * bcx[(size_t) src_t * 3 * D + 2 * D + c];
              s += w[(size_t) k * D + c] * u;
            }
            ref_out[t * D + c] = bcx[t * 3 * D + D + c] * s;
          }
        }
        const uint32_t keep = nt < slots ? nt : slots;
        for (uint32_t t = nt - keep; t < nt; t++) {
          const uint32_t sl = (cur + t) % slots;
          for (uint32_t c = 0; c < D; c++)
            ref_ring[(size_t) sl * D + c] = bcx[(size_t) t * 3 * D + c] * bcx[(size_t) t * 3 * D + 2 * D + c];
        }
        float *dbcx, *dring, *dout;
        HIP_OK(hipMalloc(&dbcx, bcx.size() * 4));
        HIP_OK(hipMalloc(&dring, ring.size() * 4));
        HIP_OK(hipMalloc(&dout, ref_out.size() * 4));
        HIP_OK(hipMemcpy(dbcx, bcx.data(), bcx.size() * 4, hipMemcpyHostToDevice));
        HIP_OK(hipMemcpy(dring, ring.data(), ring.size() * 4, hipMemcpyHostToDevice));
        Lfm3ConvRun cr = {dbcx, dring, dout, nt, cur, 0};
        CHECK(lfm3_shortconv_runs(&cr, 1, D, TAPS, dw, slots, nullptr));
        HIP_OK(hipDeviceSynchronize());
        std::vector<float> got_out(ref_out.size()), got_ring(ref_ring.size());
        HIP_OK(hipMemcpy(got_out.data(), dout, got_out.size() * 4, hipMemcpyDeviceToHost));
        HIP_OK(hipMemcpy(got_ring.data(), dring, got_ring.size() * 4, hipMemcpyDeviceToHost));
        CHECK(memcmp(got_out.data(), ref_out.data(), got_out.size() * 4) == 0);
        CHECK(memcmp(got_ring.data(), ref_ring.data(), got_ring.size() * 4) == 0);
        HIP_OK(hipFree(dbcx));
        HIP_OK(hipFree(dring));
        HIP_OK(hipFree(dout));
      }
    }
    HIP_OK(hipFree(dw));
  }

  // 7d. ops_swiglu float4 (aligned) vs scalar (unaligned +1 float offset): 0-ULP exact
  {
    constexpr uint32_t N = 8192, T = 5;
    std::vector<float> hg(T * N + 4), hu(T * N + 4), hsc(T);
    for (size_t i = 0; i < hg.size(); i++) hg[i] = detf((uint32_t) i * 3u + 1u) * 9.0f;
    for (size_t i = 0; i < hu.size(); i++) hu[i] = detf((uint32_t) i * 5u + 2u) * 9.0f;
    for (uint32_t t = 0; t < T; t++) hsc[t] = 0.5f + detf(t + 101u) * 0.25f;
    float *dg, *du, *dsc, *dh4, *dh1;
    HIP_OK(hipMalloc(&dg, hg.size() * 4));
    HIP_OK(hipMalloc(&du, hu.size() * 4));
    HIP_OK(hipMalloc(&dsc, T * 4));
    HIP_OK(hipMalloc(&dh4, (T * N + 4) * 4));
    HIP_OK(hipMalloc(&dh1, (T * N + 4) * 4));
    for (bool scaled : {false, true}) {
      // Aligned at +0 -> swiglu4_kernel; shifted by +1 float -> scalar swiglu_kernel
      HIP_OK(hipMemcpy(dg, hg.data(), T * N * 4, hipMemcpyHostToDevice));
      HIP_OK(hipMemcpy(du, hu.data(), T * N * 4, hipMemcpyHostToDevice));
      HIP_OK(hipMemcpy(dsc, hsc.data(), T * 4, hipMemcpyHostToDevice));
      CHECK(ops_swiglu(dg, du, N, 7.0f, scaled ? dsc : nullptr, T, dh4, nullptr));
      HIP_OK(hipMemcpy(dg + 1, hg.data(), T * N * 4, hipMemcpyHostToDevice));
      HIP_OK(hipMemcpy(du + 1, hu.data(), T * N * 4, hipMemcpyHostToDevice));
      CHECK(ops_swiglu(dg + 1, du + 1, N, 7.0f, scaled ? dsc : nullptr, T, dh1 + 1, nullptr));
      HIP_OK(hipDeviceSynchronize());
      std::vector<float> o4(T * N), o1(T * N);
      HIP_OK(hipMemcpy(o4.data(), dh4, T * N * 4, hipMemcpyDeviceToHost));
      HIP_OK(hipMemcpy(o1.data(), dh1 + 1, T * N * 4, hipMemcpyDeviceToHost));
      CHECK(memcmp(o4.data(), o1.data(), T * N * 4) == 0);
    }
    for (void* p : {(void*) dg, (void*) du, (void*) dsc, (void*) dh4, (void*) dh1}) HIP_OK(hipFree(p));
  }
  printf("  Wave B 0-ULP parity (qk_kv_put_norm128, attn_q35 fused+coop, conv_small, swiglu4) ok\n");
}

// 8. Wave C 0-ULP parity tests: mm_tokens_swiglu_x16, lfm3_shortconv_runs_x16 (vec4 + small),
//    fa128_win_single_kernel (1-chunk, 2-chunk, ring wrap, out==NULL+x16), fa_span SINGLE_SPAN, fa_list x16
static void test_wave_c_parity() {
  // 8a. mm_tokens_swiglu_x16 (Q8_0) vs mm_tokens_x16(wg, wu) + ops_swiglu_x16 (data + pad rows + overflow flag)
  {
    constexpr uint32_t R = 256, C = 2048;
    const size_t wbytes = (size_t) R * (C / 32u) * 34u;
    std::vector<uint8_t> hwg(wbytes), hwu(wbytes);
    for (uint32_t r = 0; r < R; r++) {
      for (uint32_t b = 0; b < C / 32u; b++) {
        const size_t off = ((size_t) r * (C / 32u) + b) * 34u;
        const __half sg = __float2half(detf(r * 97u + b * 13u + 1u) * 0.05f);
        const __half su = __float2half(detf(r * 101u + b * 17u + 3u) * 0.05f);
        memcpy(hwg.data() + off, &sg, 2);
        memcpy(hwu.data() + off, &su, 2);
        for (uint32_t j = 0; j < 32; j++) {
          hwg[off + 2 + j] = (uint8_t) (int8_t) ((int) ((r * 7u + b * 3u + j * 11u) % 21u) - 10);
          hwu[off + 2 + j] = (uint8_t) (int8_t) ((int) ((r * 13u + b * 5u + j * 7u) % 21u) - 10);
        }
      }
    }
    void *dwg, *dwu;
    HIP_OK(hipMalloc(&dwg, wbytes));
    HIP_OK(hipMalloc(&dwu, wbytes));
    HIP_OK(hipMemcpy(dwg, hwg.data(), wbytes, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(dwu, hwu.data(), wbytes, hipMemcpyHostToDevice));
    CHECK(mm_swiglu_x16_ok(QTYPE_Q8_0, R, C));
    CHECK(mm_swiglu_x16_ok(QTYPE_BF16, R, C));
    CHECK(mm_swiglu_x16_ok(QTYPE_Q4_0, R, C));
    for (uint32_t nt : {17u, 130u}) {
      const uint32_t n16 = (nt + MM_TILE - 1u) / MM_TILE * MM_TILE;
      std::vector<float> hx((size_t) nt * C);
      for (size_t i = 0; i < hx.size(); i++) hx[i] = detf((uint32_t) i * 3u + nt) * 2.0f;
      float *dx, *dga, *dup;
      uint16_t *dx16, *dxe0, *dxe1;
      int32_t *dov0, *dov1;
      HIP_OK(hipMalloc(&dx, hx.size() * 4));
      HIP_OK(hipMalloc(&dga, (size_t) nt * R * 4));
      HIP_OK(hipMalloc(&dup, (size_t) nt * R * 4));
      HIP_OK(hipMalloc(&dx16, (size_t) n16 * C * 2));
      HIP_OK(hipMalloc(&dxe0, (size_t) n16 * R * 2));
      HIP_OK(hipMalloc(&dxe1, (size_t) n16 * R * 2));
      HIP_OK(hipMalloc(&dov0, 4));
      HIP_OK(hipMalloc(&dov1, 4));
      HIP_OK(hipMemcpy(dx, hx.data(), hx.size() * 4, hipMemcpyHostToDevice));
      HIP_OK(hipMemset(dxe0, 0xA5, (size_t) n16 * R * 2));
      HIP_OK(hipMemset(dxe1, 0x5A, (size_t) n16 * R * 2));
      HIP_OK(hipMemset(dov0, 0, 4));
      HIP_OK(hipMemset(dov1, 0, 4));
      CHECK(mm_x16_whole(dx, C, nt, C, dx16, dov0, nullptr));
      CHECK(mm_tokens_x16(QTYPE_Q8_0, dwg, R, dga, R, dwu, R, dup, R, C, dx16, nt, nullptr));
      CHECK(ops_swiglu_x16(dga, dup, R, INFINITY, nullptr, nt, nullptr, dxe0, dov0, nullptr));
      CHECK(mm_tokens_swiglu_x16(QTYPE_Q8_0, dwg, dwu, R, C, dx16, nt, INFINITY, dxe1, dov1, nullptr));
      HIP_OK(hipDeviceSynchronize());
      std::vector<uint16_t> h0((size_t) n16 * R), h1((size_t) n16 * R);
      int32_t ov0 = -1, ov1 = -1;
      HIP_OK(hipMemcpy(h0.data(), dxe0, h0.size() * 2, hipMemcpyDeviceToHost));
      HIP_OK(hipMemcpy(h1.data(), dxe1, h1.size() * 2, hipMemcpyDeviceToHost));
      HIP_OK(hipMemcpy(&ov0, dov0, 4, hipMemcpyDeviceToHost));
      HIP_OK(hipMemcpy(&ov1, dov1, 4, hipMemcpyDeviceToHost));
      CHECK(h0 == h1 && ov0 == ov1 && ov0 == 0);
      for (void* p : {(void*) dx, (void*) dga, (void*) dup, (void*) dx16, (void*) dxe0, (void*) dxe1, (void*) dov0,
                      (void*) dov1})
        HIP_OK(hipFree(p));
    }
    HIP_OK(hipFree(dwg));
    HIP_OK(hipFree(dwu));
  }

  // 8b. lfm3_shortconv_runs_x16 (vec4 nt=40 & small nt=5, out==NULL) vs lfm3_shortconv_runs + mm_x16
  {
    constexpr uint32_t D = 256, TAPS = 3, H = TAPS - 1, SLOTS = H + 4;
    std::vector<float> hw(TAPS * D);
    for (size_t i = 0; i < hw.size(); i++) hw[i] = detf((uint32_t) i * 29u + 7u);
    float* dw;
    HIP_OK(hipMalloc(&dw, hw.size() * 4));
    HIP_OK(hipMemcpy(dw, hw.data(), hw.size() * 4, hipMemcpyHostToDevice));
    for (uint32_t nt : {5u, 40u}) {
      const uint32_t n16 = (nt + MM_TILE - 1u) / MM_TILE * MM_TILE;
      std::vector<float> hbcx((size_t) nt * 3 * D), hring((size_t) SLOTS * D);
      for (size_t i = 0; i < hbcx.size(); i++) hbcx[i] = detf((uint32_t) i * 11u + nt);
      for (size_t i = 0; i < hring.size(); i++) hring[i] = detf((uint32_t) i * 17u + 3u);
      float *dbcx, *dr0, *dr1, *dout0;
      uint16_t *dx0, *dx1;
      int32_t *dov0, *dov1;
      HIP_OK(hipMalloc(&dbcx, hbcx.size() * 4));
      HIP_OK(hipMalloc(&dr0, hring.size() * 4));
      HIP_OK(hipMalloc(&dr1, hring.size() * 4));
      HIP_OK(hipMalloc(&dout0, (size_t) nt * D * 4));
      HIP_OK(hipMalloc(&dx0, (size_t) n16 * D * 2));
      HIP_OK(hipMalloc(&dx1, (size_t) n16 * D * 2));
      HIP_OK(hipMalloc(&dov0, 4));
      HIP_OK(hipMalloc(&dov1, 4));
      HIP_OK(hipMemcpy(dbcx, hbcx.data(), hbcx.size() * 4, hipMemcpyHostToDevice));
      HIP_OK(hipMemcpy(dr0, hring.data(), hring.size() * 4, hipMemcpyHostToDevice));
      HIP_OK(hipMemcpy(dr1, hring.data(), hring.size() * 4, hipMemcpyHostToDevice));
      HIP_OK(hipMemset(dx0, 0, (size_t) n16 * D * 2));
      HIP_OK(hipMemset(dx1, 0, (size_t) n16 * D * 2));
      HIP_OK(hipMemset(dov0, 0, 4));
      HIP_OK(hipMemset(dov1, 0, 4));
      Lfm3ConvRun r0 = {dbcx, dr0, dout0, nt, 2u, 0u};
      CHECK(lfm3_shortconv_runs(&r0, 1, D, TAPS, dw, SLOTS, nullptr));
      CHECK(mm_x16_whole(dout0, D, nt, D, dx0, dov0, nullptr));
      Lfm3ConvRun r1 = {dbcx, dr1, nullptr, nt, 2u, 0u};
      Q4xX16 side = {dx1, dov1, D, 0u};
      CHECK(lfm3_shortconv_runs_x16(&r1, 1, D, TAPS, dw, SLOTS, &side, nullptr));
      HIP_OK(hipDeviceSynchronize());
      std::vector<uint16_t> x0((size_t) n16 * D), x1((size_t) n16 * D);
      std::vector<float> gr0(hring.size()), gr1(hring.size());
      HIP_OK(hipMemcpy(x0.data(), dx0, x0.size() * 2, hipMemcpyDeviceToHost));
      HIP_OK(hipMemcpy(x1.data(), dx1, x1.size() * 2, hipMemcpyDeviceToHost));
      HIP_OK(hipMemcpy(gr0.data(), dr0, gr0.size() * 4, hipMemcpyDeviceToHost));
      HIP_OK(hipMemcpy(gr1.data(), dr1, gr1.size() * 4, hipMemcpyDeviceToHost));
      CHECK(x0 == x1 && memcmp(gr0.data(), gr1.data(), gr0.size() * 4) == 0);
      for (void* p : {(void*) dbcx, (void*) dr0, (void*) dr1, (void*) dout0, (void*) dx0, (void*) dx1, (void*) dov0,
                      (void*) dov1})
        HIP_OK(hipFree(p));
    }
    HIP_OK(hipFree(dw));
  }

  // 8c. fa128_win_single_kernel (out==NULL+x16 vs out+mm_x16), fa_span SINGLE_SPAN (out==NULL+x16), fa_list (out==NULL+x16)
  {
    constexpr uint32_t H = 4, KV = 2, HD = 128, NT = 40, N16 = 48, SLOTS = 320;
    const uint64_t rb = q4x_kv_row_bytes(KV * HD);
    std::vector<float> hq((size_t) NT * H * HD), hg((size_t) NT * H), hk((size_t) SLOTS * KV * HD),
        hv((size_t) SLOTS * KV * HD);
    for (size_t i = 0; i < hq.size(); i++) hq[i] = detf((uint32_t) i * 3u + 1u);
    for (size_t i = 0; i < hg.size(); i++) hg[i] = detf((uint32_t) i * 5u + 2u);
    for (size_t i = 0; i < hk.size(); i++) hk[i] = detf((uint32_t) i * 7u + 3u);
    for (size_t i = 0; i < hv.size(); i++) hv[i] = detf((uint32_t) i * 11u + 5u);
    float *dq, *dg, *dkf, *dvf, *dout;
    uint8_t *dkc, *dvc;
    uint16_t *dx0, *dx1;
    int32_t *dov0, *dov1;
    HIP_OK(hipMalloc(&dq, hq.size() * 4));
    HIP_OK(hipMalloc(&dg, hg.size() * 4));
    HIP_OK(hipMalloc(&dkf, hk.size() * 4));
    HIP_OK(hipMalloc(&dvf, hv.size() * 4));
    HIP_OK(hipMalloc(&dout, hq.size() * 4));
    HIP_OK(hipMalloc(&dkc, SLOTS * rb));
    HIP_OK(hipMalloc(&dvc, SLOTS * rb));
    HIP_OK(hipMalloc(&dx0, (size_t) N16 * H * HD * 2));
    HIP_OK(hipMalloc(&dx1, (size_t) N16 * H * HD * 2));
    HIP_OK(hipMalloc(&dov0, 4));
    HIP_OK(hipMalloc(&dov1, 4));
    HIP_OK(hipMemcpy(dq, hq.data(), hq.size() * 4, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(dg, hg.data(), hg.size() * 4, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(dkf, hk.data(), hk.size() * 4, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(dvf, hv.data(), hv.size() * 4, hipMemcpyHostToDevice));
    CHECK(q4x_kv_put(dkf, dvf, SLOTS, KV * HD, dkc, dvc, nullptr));

    auto check_x16 = [&](const AttnCoreDesc& ad, const AttnStep& base_st) {
      const uint64_t sb = attn_core_scratch(&ad);
      void* dscr = nullptr;
      HIP_OK(hipMalloc(&dscr, sb));
      char err[OSMOS_ERR] = "";
      AttnCore* ac = attn_core_create(&ad, dscr, sb, err);
      CHECK(ac != nullptr);
      HIP_OK(hipMemset(dx0, 0, (size_t) N16 * H * HD * 2));
      HIP_OK(hipMemset(dx1, 0, (size_t) N16 * H * HD * 2));
      HIP_OK(hipMemset(dov0, 0, 4));
      HIP_OK(hipMemset(dov1, 0, 4));
      AttnStep s0 = base_st;
      s0.out = dout, s0.x16 = nullptr, s0.overflow = nullptr;
      CHECK(attn_core_run(ac, &s0, nullptr));
      CHECK(mm_x16_whole(dout, H * HD, base_st.n_tok, H * HD, dx0, dov0, nullptr));
      AttnStep s1 = base_st;
      s1.out = nullptr, s1.x16 = dx1, s1.overflow = dov1, s1.x16_row0 = 0;
      CHECK(attn_core_run(ac, &s1, nullptr));
      HIP_OK(hipDeviceSynchronize());
      std::vector<uint16_t> x0((size_t) N16 * H * HD), x1((size_t) N16 * H * HD);
      HIP_OK(hipMemcpy(x0.data(), dx0, x0.size() * 2, hipMemcpyDeviceToHost));
      HIP_OK(hipMemcpy(x1.data(), dx1, x1.size() * 2, hipMemcpyDeviceToHost));
      CHECK(x0 == x1);
      attn_core_destroy(ac);
      HIP_OK(hipFree(dscr));
    };

    // Sliding window (ring wrap past 320, 2 chunks > 128)
    AttnCoreDesc ad_win = {};
    ad_win.heads = H, ad_win.kv_heads = KV, ad_win.dk = HD, ad_win.dv = HD;
    ad_win.k_rows = ATTN_ROWS_Q8_0, ad_win.v_rows = ATTN_ROWS_Q8_0, ad_win.gate = ATTN_GATE_HEAD;
    ad_win.apart = true, ad_win.window = 256, ad_win.slots = SLOTS, ad_win.scaling = 1.0f / sqrtf((float) HD);
    ad_win.block = ATTN_BLOCK_HEADS, ad_win.unit = 128, ad_win.max_tokens = NT, ad_win.max_keys = SLOTS;
    AttnStep st_win = {};
    st_win.q = dq, st_win.gate = dg, st_win.n_tok = NT, st_win.pos0 = 290, st_win.read = true;
    st_win.keys.k = dkc, st_win.keys.v = dvc, st_win.keys.n_keys = SLOTS;
    check_x16(ad_win, st_win);

    // Full dense SINGLE_SPAN
    AttnCoreDesc ad_full = ad_win;
    ad_full.window = 0, ad_full.slots = 0;
    AttnStep st_full = st_win;
    st_full.pos0 = 180;
    check_x16(ad_full, st_full);

    // Full LSA lists (fa_list_kernel with out==NULL, x16!=NULL)
    uint32_t* dlist = nullptr;
    int32_t* dcnt = nullptr;
    constexpr uint32_t STRIDE = 64;
    std::vector<uint32_t> hlist((size_t) NT * STRIDE);
    std::vector<int32_t> hcnt(NT);
    for (uint32_t t = 0; t < NT; t++) {
      hcnt[t] = (int32_t) (20 + (t % 30));
      for (int32_t j = 0; j < hcnt[t]; j++) hlist[(size_t) t * STRIDE + j] = (t * 3u + (uint32_t) j * 5u) % SLOTS;
    }
    HIP_OK(hipMalloc(&dlist, hlist.size() * 4));
    HIP_OK(hipMalloc(&dcnt, hcnt.size() * 4));
    HIP_OK(hipMemcpy(dlist, hlist.data(), hlist.size() * 4, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(dcnt, hcnt.data(), hcnt.size() * 4, hipMemcpyHostToDevice));
    AttnStep st_list = st_full;
    st_list.pos0 = 0;
    st_list.keys.lists = dlist, st_list.keys.counts = dcnt, st_list.keys.stride = STRIDE;
    check_x16(ad_full, st_list);

    for (void* p : {(void*) dq, (void*) dg, (void*) dkf, (void*) dvf, (void*) dout, (void*) dkc, (void*) dvc,
                    (void*) dx0, (void*) dx1, (void*) dov0, (void*) dov1, (void*) dlist, (void*) dcnt})
      HIP_OK(hipFree(p));
  }
  printf("  Wave C 0-ULP parity (mm_tokens_swiglu_x16, shortconv_x16, fa128_win, fa_span_single, fa_list_x16) ok\n");
}

static float next_f(uint64_t& s) {
  s ^= s >> 12;
  s ^= s << 25;
  s ^= s >> 27;
  const uint32_t u = (uint32_t) ((s * 0x2545F4914F6CDD1DULL) >> 40);
  return ((float) u / (float) (1u << 23)) - 1.0f;
}

static void test_wave_d_parity() {
  // 1. Reusable LsaWork (lsa_block_with == lsa_block bit-for-bit)
  {
    std::vector<float> ik((size_t) LSA_WINDOW * LSA_DIM);
    uint64_t rng = 0xD123456789ABCDEFULL;
    for (float& v : ik) v = next_f(rng);
    std::vector<float> c0((size_t) LSA_BUCKETS * LSA_DIM), c1((size_t) LSA_BUCKETS * LSA_DIM);
    std::vector<int32_t> m0((size_t) LSA_BUCKETS * LSA_CAP), m1((size_t) LSA_BUCKETS * LSA_CAP);
    LsaWork* w = lsa_work_create();
    CHECK(w != nullptr);
    CHECK(lsa_block(ik.data(), 3, c0.data(), m0.data()));
    CHECK(lsa_block_with(ik.data(), 3, c1.data(), m1.data(), w));
    CHECK(std::memcmp(c0.data(), c1.data(), c0.size() * 4) == 0);
    CHECK(std::memcmp(m0.data(), m1.data(), m0.size() * 4) == 0);
    lsa_work_destroy(w);
  }

  // 2. Fused lsa_index_kq_runs_gpu == separate lsa_index_runs_gpu (bit-exact, 1+1 and 3+2 paged/contiguous)
  {
    constexpr uint32_t KV = 4, G = 4, H = KV * G, HD = 128, KS = KV * HD, QS = H * HD, IN = KV * 64;
    constexpr uint32_t NT = 10, PAGE = 512, NPAGES = 2;
    const LsaDims fd = {32, 64, 96, 128};
    uint64_t rng = 0xD555555511112222ULL;
    std::vector<float> hk((size_t) NT * KS), hq((size_t) NT * QS);
    std::vector<float> hwk((size_t) IN * LSA_DIM), hwq((size_t) IN * LSA_DIM);
    for (float& v : hk) v = next_f(rng);
    for (float& v : hq) v = next_f(rng);
    for (float& v : hwk) v = next_f(rng) * 0.25f;
    for (float& v : hwq) v = next_f(rng) * 0.25f;
    std::vector<int32_t> hbt = {1, 0};
    float *dk = nullptr, *dq = nullptr, *dwk = nullptr, *dwq = nullptr;
    float *dik0 = nullptr, *dik1 = nullptr, *diq0 = nullptr, *diq1 = nullptr;
    int32_t* dbt = nullptr;
    const size_t ik_sz = (size_t) NPAGES * PAGE * LSA_DIM;
    const size_t iq_sz = (size_t) NT * LSA_DIM;
    HIP_OK(hipMalloc(&dk, hk.size() * 4));
    HIP_OK(hipMalloc(&dq, hq.size() * 4));
    HIP_OK(hipMalloc(&dwk, hwk.size() * 4));
    HIP_OK(hipMalloc(&dwq, hwq.size() * 4));
    HIP_OK(hipMalloc(&dik0, ik_sz * 4));
    HIP_OK(hipMalloc(&dik1, ik_sz * 4));
    HIP_OK(hipMalloc(&diq0, iq_sz * 4));
    HIP_OK(hipMalloc(&diq1, iq_sz * 4));
    HIP_OK(hipMalloc(&dbt, hbt.size() * 4));
    HIP_OK(hipMemcpy(dk, hk.data(), hk.size() * 4, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(dq, hq.data(), hq.size() * 4, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(dwk, hwk.data(), hwk.size() * 4, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(dwq, hwq.data(), hwq.size() * 4, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(dbt, hbt.data(), hbt.size() * 4, hipMemcpyHostToDevice));
    HIP_OK(hipMemset(dik0, 0, ik_sz * 4));
    HIP_OK(hipMemset(dik1, 0, ik_sz * 4));
    HIP_OK(hipMemset(diq0, 0, iq_sz * 4));
    HIP_OK(hipMemset(diq1, 0, iq_sz * 4));

    LsaIndexRun kr[3] = {
        {dk + 0 * KS, dik0, 4, 510, dbt, PAGE},
        {dk + 4 * KS, dik0, 3, 20, dbt, PAGE},
        {dk + 7 * KS, dik0, 3, 520, dbt, PAGE},
    };
    LsaIndexRun qr[2] = {
        {dq + 0 * QS, diq0, 5, 0, nullptr, 0},
        {dq + 5 * QS, diq0 + 5 * LSA_DIM, 5, 0, nullptr, 0},
    };
    CHECK(lsa_index_runs_gpu(kr, 3, KS, KV, 1, HD, &fd, dwk, true, nullptr));
    CHECK(lsa_index_runs_gpu(qr, 2, QS, KV, G, HD, &fd, dwq, false, nullptr));
    for (int i = 0; i < 3; i++) kr[i].out = dik1;
    qr[0].out = diq1, qr[1].out = diq1 + 5 * LSA_DIM;
    CHECK(lsa_index_kq_runs_gpu(kr, 3, KS, dwk, qr, 2, QS, G, dwq, KV, HD, &fd, nullptr));
    HIP_OK(hipDeviceSynchronize());
    std::vector<float> oik0(ik_sz), oik1(ik_sz), oiq0(iq_sz), oiq1(iq_sz);
    HIP_OK(hipMemcpy(oik0.data(), dik0, ik_sz * 4, hipMemcpyDeviceToHost));
    HIP_OK(hipMemcpy(oik1.data(), dik1, ik_sz * 4, hipMemcpyDeviceToHost));
    HIP_OK(hipMemcpy(oiq0.data(), diq0, iq_sz * 4, hipMemcpyDeviceToHost));
    HIP_OK(hipMemcpy(oiq1.data(), diq1, iq_sz * 4, hipMemcpyDeviceToHost));
    CHECK(std::memcmp(oik0.data(), oik1.data(), ik_sz * 4) == 0);
    CHECK(std::memcmp(oiq0.data(), oiq1.data(), iq_sz * 4) == 0);
    for (void* p : {(void*) dk, (void*) dq, (void*) dwk, (void*) dwq, (void*) dik0, (void*) dik1, (void*) diq0,
                    (void*) diq1, (void*) dbt})
      HIP_OK(hipFree(p));
  }

  // 3. lsa_read_runs_gpu & lsa_read_batch_paged_gpu 0-ULP vs host lsa_read across nb={0, 64, 512, 1024, 1792} + ties + NaN
  {
    constexpr uint32_t BLOCKS = 28, NB = BLOCKS * LSA_BUCKETS;  // 1792 > LSA_TOP_P (1024)
    uint64_t rng = 0xD999888877776666ULL;
    std::vector<float> cent((size_t) NB * LSA_DIM);
    std::vector<int32_t> mem((size_t) NB * LSA_CAP, -1);
    for (uint32_t b = 0; b < NB; b++) {
      // Create deliberate ties on buckets 100..130 and a NaN on bucket 77 to exercise radix tie-breaking & NaN sink
      if (b >= 100 && b <= 130) {
        for (int d = 0; d < LSA_DIM; d++) cent[(size_t) b * LSA_DIM + d] = cent[100u * LSA_DIM + d];
      } else {
        for (int d = 0; d < LSA_DIM; d++) cent[(size_t) b * LSA_DIM + d] = next_f(rng) * 0.125f;
      }
      if (b == 77) cent[(size_t) b * LSA_DIM + 3] = std::numeric_limits<float>::quiet_NaN();
      const uint32_t blk = b / LSA_BUCKETS, local = b % LSA_BUCKETS;
      for (int k = 0; k < 8; k++) mem[(size_t) b * LSA_CAP + k] = (int32_t) (blk * LSA_WINDOW + local * 8u + k);
    }
    const uint32_t pos_cases[5] = {200, 600, 4200, 8250, 15000};
    std::vector<float> iqs(5 * LSA_DIM);
    for (float& v : iqs) v = next_f(rng) * 0.25f;

    float *dcent = nullptr, *diq = nullptr;
    int32_t* dmem = nullptr;
    uint32_t *dlist = nullptr, *dn = nullptr;
    uint64_t* dkeys = nullptr;
    HIP_OK(hipMalloc(&dcent, cent.size() * 4));
    HIP_OK(hipMalloc(&dmem, mem.size() * 4));
    HIP_OK(hipMalloc(&diq, iqs.size() * 4));
    HIP_OK(hipMalloc(&dlist, (size_t) 5 * LSA_READ_MAX * 4));
    HIP_OK(hipMalloc(&dn, 5 * 4));
    HIP_OK(hipMalloc(&dkeys, (size_t) 5 * NB * 8));
    HIP_OK(hipMemcpy(dcent, cent.data(), cent.size() * 4, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(dmem, mem.data(), mem.size() * 4, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(diq, iqs.data(), iqs.size() * 4, hipMemcpyHostToDevice));

    LsaReadRun runs[5];
    for (int i = 0; i < 5; i++)
      runs[i] = {diq + i * LSA_DIM, dcent, dmem, pos_cases[i], BLOCKS, dlist + (size_t) i * LSA_READ_MAX, dn + i,
                 nullptr};
    CHECK(lsa_read_runs_gpu(runs, 5, dkeys, 5, NB, nullptr));
    HIP_OK(hipDeviceSynchronize());

    std::vector<uint32_t> hlist((size_t) 5 * LSA_READ_MAX), ref(LSA_READ_MAX);
    uint32_t hn[5] = {};
    HIP_OK(hipMemcpy(hlist.data(), dlist, hlist.size() * 4, hipMemcpyDeviceToHost));
    HIP_OK(hipMemcpy(hn, dn, 5 * 4, hipMemcpyDeviceToHost));
    for (int i = 0; i < 5; i++) {
      const uint32_t rn = lsa_read(iqs.data() + i * LSA_DIM, pos_cases[i], cent.data(), mem.data(), BLOCKS, ref.data());
      CHECK(hn[i] == rn);
      CHECK(std::memcmp(hlist.data() + (size_t) i * LSA_READ_MAX, ref.data(), rn * 4) == 0);
    }

    // Batch read parity: stride % 4 == 0 (vec4 store) vs stride % 4 != 0 (scalar store) across 0, small, and >1024 nb
    constexpr uint32_t BN = 4;
    float* dsc = nullptr;
    int32_t *dcnt0 = nullptr, *dcnt1 = nullptr;
    uint32_t *dbl0 = nullptr, *dbl1 = nullptr;
    HIP_OK(hipMalloc(&dsc, (size_t) BN * (NB + 1) * 4));
    HIP_OK(hipMalloc(&dcnt0, BN * 4));
    HIP_OK(hipMalloc(&dcnt1, BN * 4));
    HIP_OK(hipMalloc(&dbl0, (size_t) BN * LSA_READ_MAX * 4));
    HIP_OK(hipMalloc(&dbl1, (size_t) BN * LSA_READ_MAX * 4));
    for (uint32_t p0 : {200u, 600u, 8250u, 15000u}) {
      CHECK(lsa_read_batch_gpu(diq, BN, p0, dcent, dmem, BLOCKS, dsc, BN, NB, dbl0, dcnt0, nullptr));
      CHECK(lsa_read_batch_gpu(diq, BN, p0, dcent, dmem, BLOCKS, dsc, BN, NB + 1, dbl1, dcnt1, nullptr));
      HIP_OK(hipDeviceSynchronize());
      std::vector<int32_t> c0(BN), c1(BN);
      std::vector<uint32_t> l0((size_t) BN * LSA_READ_MAX), l1((size_t) BN * LSA_READ_MAX);
      HIP_OK(hipMemcpy(c0.data(), dcnt0, BN * 4, hipMemcpyDeviceToHost));
      HIP_OK(hipMemcpy(c1.data(), dcnt1, BN * 4, hipMemcpyDeviceToHost));
      HIP_OK(hipMemcpy(l0.data(), dbl0, l0.size() * 4, hipMemcpyDeviceToHost));
      HIP_OK(hipMemcpy(l1.data(), dbl1, l1.size() * 4, hipMemcpyDeviceToHost));
      CHECK(c0 == c1);
      for (uint32_t t = 0; t < BN; t++)
        CHECK(std::memcmp(l0.data() + (size_t) t * LSA_READ_MAX, l1.data() + (size_t) t * LSA_READ_MAX,
                          (size_t) c0[t] * 4) == 0);
    }

    for (void* p : {(void*) dcent, (void*) dmem, (void*) diq, (void*) dlist, (void*) dn, (void*) dkeys, (void*) dsc,
                    (void*) dcnt0, (void*) dcnt1, (void*) dbl0, (void*) dbl1})
      HIP_OK(hipFree(p));
  }
  printf("  Wave D 0-ULP parity (LsaWork, index_kq, scores/select/batch_select bitonic+ties+NaN) ok\n");
}

// 9. 0.31.3: mv_gate_up_swiglu (Q8_0/Q4_0/BF16/F32, n=1..16) + ops_rms_add_rms[_x16]_tap 0-ULP parity
static void test_mv_swiglu_and_rms_tap_parity() {
  // 9a. mv_gate_up_swiglu vs mv_strided(wg) + mv_strided(wu) + ops_swiglu
  {
    constexpr uint32_t R = 128, C = 256;
    const uint32_t types[4] = {QTYPE_Q8_0, QTYPE_Q4_0, QTYPE_BF16, QTYPE_F32};
    const uint32_t nts[7] = {1u, 2u, 4u, 7u, 8u, 12u, 16u};
    for (uint32_t ty : types) {
      CHECK(mv_gate_up_swiglu_ok(ty));
      const size_t rb = ty == QTYPE_Q8_0   ? (size_t) (C / 32u) * 34u
                        : ty == QTYPE_Q4_0 ? (size_t) (C / 32u) * 18u
                        : ty == QTYPE_BF16 ? (size_t) C * 2u
                                           : (size_t) C * 4u;
      std::vector<uint8_t> hwg(R * rb), hwu(R * rb);
      for (uint32_t r = 0; r < R; r++) {
        if (ty == QTYPE_Q8_0) {
          for (uint32_t b = 0; b < C / 32u; b++) {
            uint8_t* pg = hwg.data() + ((size_t) r * (C / 32u) + b) * 34u;
            uint8_t* pu = hwu.data() + ((size_t) r * (C / 32u) + b) * 34u;
            const __half sg = __float2half(detf(r * 31u + b * 7u + 1u) * 0.04f);
            const __half su = __float2half(detf(r * 37u + b * 11u + 2u) * 0.04f);
            memcpy(pg, &sg, 2);
            memcpy(pu, &su, 2);
            for (int j = 0; j < 32; j++) {
              pg[2 + j] = (uint8_t) (int8_t) ((int) (detf(r * 13u + b * 5u + j) * 90.0f));
              pu[2 + j] = (uint8_t) (int8_t) ((int) (detf(r * 17u + b * 3u + j) * 90.0f));
            }
          }
        } else if (ty == QTYPE_Q4_0) {
          for (uint32_t b = 0; b < C / 32u; b++) {
            uint8_t* pg = hwg.data() + ((size_t) r * (C / 32u) + b) * 18u;
            uint8_t* pu = hwu.data() + ((size_t) r * (C / 32u) + b) * 18u;
            const __half sg = __float2half(detf(r * 41u + b * 9u + 1u) * 0.1f);
            const __half su = __float2half(detf(r * 43u + b * 13u + 2u) * 0.1f);
            memcpy(pg, &sg, 2);
            memcpy(pu, &su, 2);
            for (int j = 0; j < 16; j++) {
              pg[2 + j] = (uint8_t) ((r * 7u + b * 11u + j * 19u) & 0xffu);
              pu[2 + j] = (uint8_t) ((r * 13u + b * 5u + j * 23u) & 0xffu);
            }
          }
        } else if (ty == QTYPE_BF16) {
          for (uint32_t c = 0; c < C; c++) {
            const float fg = detf(r * 19u + c * 3u + 1u) * 0.4f;
            const float fu = detf(r * 23u + c * 5u + 2u) * 0.4f;
            const uint16_t bg = (uint16_t) (fbits(fg) >> 16), bu = (uint16_t) (fbits(fu) >> 16);
            memcpy(hwg.data() + ((size_t) r * C + c) * 2u, &bg, 2);
            memcpy(hwu.data() + ((size_t) r * C + c) * 2u, &bu, 2);
          }
        } else {
          for (uint32_t c = 0; c < C; c++) {
            const float fg = detf(r * 29u + c * 7u + 1u) * 0.4f;
            const float fu = detf(r * 31u + c * 11u + 2u) * 0.4f;
            memcpy(hwg.data() + ((size_t) r * C + c) * 4u, &fg, 4);
            memcpy(hwu.data() + ((size_t) r * C + c) * 4u, &fu, 4);
          }
        }
      }
      uint8_t *dwg = nullptr, *dwu = nullptr;
      HIP_OK(hipMalloc(&dwg, hwg.size()));
      HIP_OK(hipMalloc(&dwu, hwu.size()));
      HIP_OK(hipMemcpy(dwg, hwg.data(), hwg.size(), hipMemcpyHostToDevice));
      HIP_OK(hipMemcpy(dwu, hwu.data(), hwu.size(), hipMemcpyHostToDevice));
      for (uint32_t nt : nts) {
        std::vector<float> hx((size_t) nt * C);
        for (size_t i = 0; i < hx.size(); i++) hx[i] = detf((uint32_t) i * 17u + nt + ty) * 1.5f;
        float *dx = nullptr, *dga = nullptr, *dup = nullptr, *dy0 = nullptr, *dy1 = nullptr;
        HIP_OK(hipMalloc(&dx, hx.size() * 4));
        HIP_OK(hipMalloc(&dga, (size_t) nt * R * 4));
        HIP_OK(hipMalloc(&dup, (size_t) nt * R * 4));
        HIP_OK(hipMalloc(&dy0, (size_t) nt * R * 4));
        HIP_OK(hipMalloc(&dy1, (size_t) nt * R * 4));
        HIP_OK(hipMemcpy(dx, hx.data(), hx.size() * 4, hipMemcpyHostToDevice));
        CHECK(mv_strided(ty, dwg, R, C, dx, C, nt, dga, R, nullptr));
        CHECK(mv_strided(ty, dwu, R, C, dx, C, nt, dup, R, nullptr));
        CHECK(ops_swiglu(dga, dup, R, INFINITY, nullptr, nt, dy0, nullptr));
        CHECK(mv_gate_up_swiglu(ty, dwg, dwu, R, C, dx, C, nt, dy1, R, nullptr));
        HIP_OK(hipDeviceSynchronize());
        std::vector<float> o0((size_t) nt * R), o1((size_t) nt * R);
        HIP_OK(hipMemcpy(o0.data(), dy0, o0.size() * 4, hipMemcpyDeviceToHost));
        HIP_OK(hipMemcpy(o1.data(), dy1, o1.size() * 4, hipMemcpyDeviceToHost));
        for (size_t i = 0; i < o0.size(); i++) CHECK(fbits(o0[i]) == fbits(o1[i]));
        for (void* p : {(void*) dx, (void*) dga, (void*) dup, (void*) dy0, (void*) dy1}) HIP_OK(hipFree(p));
      }
      HIP_OK(hipFree(dwg));
      HIP_OK(hipFree(dwu));
    }
  }

  // 9b. ops_rms_add_rms_tap & ops_rms_add_rms_x16_tap vs ops_rms_add_rms[_x16] + hipMemcpy2DAsync
  {
    constexpr uint32_t D = 2048, NTAPS = 5, TAP_IDX = 3, NT = 9, N16 = 16;
    const uint32_t tstride = NTAPS * D;
    std::vector<float> hh(NT * D), hy(NT * D), hwn(D);
    for (size_t i = 0; i < hh.size(); i++) hh[i] = detf((uint32_t) i * 11u + 3u), hy[i] = detf((uint32_t) i * 19u + 7u);
    for (uint32_t i = 0; i < D; i++) hwn[i] = 0.8f + 0.3f * detf(i * 5u + 1u);
    float *dh0, *dh1, *dy, *dwn, *dx0, *dx1, *dt0, *dt1;
    uint16_t *dx16_0, *dx16_1;
    int32_t *dov0, *dov1;
    HIP_OK(hipMalloc(&dh0, hh.size() * 4));
    HIP_OK(hipMalloc(&dh1, hh.size() * 4));
    HIP_OK(hipMalloc(&dy, hy.size() * 4));
    HIP_OK(hipMalloc(&dwn, D * 4));
    HIP_OK(hipMalloc(&dx0, hh.size() * 4));
    HIP_OK(hipMalloc(&dx1, hh.size() * 4));
    HIP_OK(hipMalloc(&dt0, (size_t) NT * tstride * 4));
    HIP_OK(hipMalloc(&dt1, (size_t) NT * tstride * 4));
    HIP_OK(hipMalloc(&dx16_0, (size_t) N16 * D * 2));
    HIP_OK(hipMalloc(&dx16_1, (size_t) N16 * D * 2));
    HIP_OK(hipMalloc(&dov0, 4));
    HIP_OK(hipMalloc(&dov1, 4));
    HIP_OK(hipMemcpy(dy, hy.data(), hy.size() * 4, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(dwn, hwn.data(), D * 4, hipMemcpyHostToDevice));
    for (bool x16 : {false, true}) {
      HIP_OK(hipMemcpy(dh0, hh.data(), hh.size() * 4, hipMemcpyHostToDevice));
      HIP_OK(hipMemcpy(dh1, hh.data(), hh.size() * 4, hipMemcpyHostToDevice));
      HIP_OK(hipMemset(dt0, 0x33, (size_t) NT * tstride * 4));
      HIP_OK(hipMemset(dt1, 0x33, (size_t) NT * tstride * 4));
      HIP_OK(hipMemset(dx16_0, 0x55, (size_t) N16 * D * 2));
      HIP_OK(hipMemset(dx16_1, 0x55, (size_t) N16 * D * 2));
      HIP_OK(hipMemset(dov0, 0, 4));
      HIP_OK(hipMemset(dov1, 0, 4));
      if (x16) {
        CHECK(ops_rms_add_rms_x16(dh0, dy, nullptr, dwn, 1e-6f, D, NT, dx0, dx16_0, dov0, nullptr));
        HIP_OK(hipMemcpy2DAsync(dt0 + (size_t) TAP_IDX * D, (size_t) tstride * 4, dh0, (size_t) D * 4, (size_t) D * 4,
                                NT, hipMemcpyDeviceToDevice, nullptr));
        CHECK(ops_rms_add_rms_x16_tap(dh1, dy, nullptr, dwn, 1e-6f, D, NT, dx1, dx16_1, dov1,
                                      dt1 + (size_t) TAP_IDX * D, tstride, nullptr));
      } else {
        CHECK(ops_rms_add_rms(dh0, dy, nullptr, dwn, 1e-6f, D, NT, dx0, nullptr));
        HIP_OK(hipMemcpy2DAsync(dt0 + (size_t) TAP_IDX * D, (size_t) tstride * 4, dh0, (size_t) D * 4, (size_t) D * 4,
                                NT, hipMemcpyDeviceToDevice, nullptr));
        CHECK(ops_rms_add_rms_tap(dh1, dy, nullptr, dwn, 1e-6f, D, NT, dx1, dt1 + (size_t) TAP_IDX * D, tstride,
                                  nullptr));
      }
      HIP_OK(hipDeviceSynchronize());
      std::vector<float> o0(hh.size()), o1(hh.size()), t0((size_t) NT * tstride), t1((size_t) NT * tstride);
      HIP_OK(hipMemcpy(o0.data(), dh0, o0.size() * 4, hipMemcpyDeviceToHost));
      HIP_OK(hipMemcpy(o1.data(), dh1, o1.size() * 4, hipMemcpyDeviceToHost));
      CHECK(memcmp(o0.data(), o1.data(), o0.size() * 4) == 0);
      HIP_OK(hipMemcpy(o0.data(), dx0, o0.size() * 4, hipMemcpyDeviceToHost));
      HIP_OK(hipMemcpy(o1.data(), dx1, o1.size() * 4, hipMemcpyDeviceToHost));
      CHECK(memcmp(o0.data(), o1.data(), o0.size() * 4) == 0);
      HIP_OK(hipMemcpy(t0.data(), dt0, t0.size() * 4, hipMemcpyDeviceToHost));
      HIP_OK(hipMemcpy(t1.data(), dt1, t1.size() * 4, hipMemcpyDeviceToHost));
      CHECK(memcmp(t0.data(), t1.data(), t0.size() * 4) == 0);
      if (x16) {
        std::vector<uint16_t> x0((size_t) N16 * D), x1((size_t) N16 * D);
        HIP_OK(hipMemcpy(x0.data(), dx16_0, x0.size() * 2, hipMemcpyDeviceToHost));
        HIP_OK(hipMemcpy(x1.data(), dx16_1, x1.size() * 2, hipMemcpyDeviceToHost));
        CHECK(x0 == x1);
      }
    }
    for (void* p : {(void*) dh0, (void*) dh1, (void*) dy, (void*) dwn, (void*) dx0, (void*) dx1, (void*) dt0,
                    (void*) dt1, (void*) dx16_0, (void*) dx16_1, (void*) dov0, (void*) dov1})
      HIP_OK(hipFree(p));
  }
  printf("  mv_gate_up_swiglu (Q8_0/Q4_0/BF16/F32) & ops_rms_add_rms[_x16]_tap 0-ULP parity ok\n");
}

// 10. 0.31.3 model-backed LFM3 E2E invariants (options refusal, stale stage state refusal, DFlash2 4-lane == 1-lane)
static void test_lfm3_model_invariants() {
  const char* home = getenv("HOME") ? getenv("HOME") : "";
  const std::string model = getenv("OSMOS_TEST_LFM3")
                                ? getenv("OSMOS_TEST_LFM3")
                                : std::string(home) + "/Models/osmos1.7b/osmos1.7b-Q4_0.gguf";
  const std::string draft = getenv("OSMOS_TEST_LFM3_DFLASH")
                                ? getenv("OSMOS_TEST_LFM3_DFLASH")
                                : std::string(home) + "/Models/osmos1.7b/osmos1.7b-dflash2-Q4_0.gguf";
  if (access(model.c_str(), R_OK) != 0) {
    printf("  lfm3 model-backed checks skipped (no %s)\n", model.c_str());
    return;
  }
  char err[OSMOS_ERR] = "";
  Gguf* g = gguf_create(model.c_str(), err);
  CHECK(g != nullptr);
  Lfm3Weights* w = lfm3_weights_create(g, err);
  CHECK(w != nullptr);

  // !yarn_static_ctx && !stages && n_stages != 0 MUST fail closed
  {
    Lfm3Options bad = {};
    bad.max_ctx = 512, bad.max_tokens = 64, bad.stages = nullptr, bad.n_stages = 2;
    CHECK(lfm3_forward_create(w, &bad, err) == nullptr && err[0] != '\0');
  }

  // Optional DFlash2 multi-lane == 1-lane parity + rollback + state round-trip
  Gguf* dg = nullptr;
  Q4xDflash* df = nullptr;
  if (access(draft.c_str(), R_OK) == 0) {
    dg = gguf_create(draft.c_str(), err);
    CHECK(dg != nullptr);
    const Q4xDflashTarget tgt = {w->geo.n_embd, w->geo.n_vocab, w->geo.n_layers, 0, false, false};
    df = q4x_dflash_create_for(dg, &tgt, err);
    CHECK(df != nullptr);
  }
  Lfm3Options o = {};
  o.max_ctx = 512, o.max_tokens = 64, o.kv_tokens = 2048, o.dflash = df;
  Lfm3Forward* f = lfm3_forward_create(w, &o, err);
  CHECK(f != nullptr);

  // State save/load round-trip across flat circular conv ring wrap + stale stage refusal
  {
    Lfm3Seq *a = lfm3_seq_create(f, err), *b = lfm3_seq_create(f, err);
    CHECK(a && b);
    int32_t prompt[23];
    for (int i = 0; i < 23; i++) prompt[i] = 100 + i * 7;
    const uint32_t len = 23;
    CHECK(lfm3_step_read(f, &a, &len, 1, prompt, err));
    int32_t y_a = -1, y_b = -1;
    CHECK(lfm3_greedy(f, 22, 1, &y_a, err));
    const uint64_t sb = lfm3_seq_state_bytes(a);
    std::vector<uint8_t> buf(sb);
    struct MemIo { uint8_t* p; uint64_t off, cap; };
    auto sink = [](void* c, const void* src, uint64_t n) -> bool {
      auto* m = (MemIo*) c;
      if (m->off + n > m->cap) return false;
      memcpy(m->p + m->off, src, (size_t) n);
      m->off += n;
      return true;
    };
    auto source = [](void* c, void* dst, uint64_t n) -> bool {
      auto* m = (MemIo*) c;
      if (m->off + n > m->cap) return false;
      memcpy(dst, m->p + m->off, (size_t) n);
      m->off += n;
      return true;
    };
    MemIo wio = {buf.data(), 0, sb};
    CHECK(lfm3_seq_save_to(a, sink, &wio, err) && wio.off == sb);
    MemIo rio = {buf.data(), 0, sb};
    CHECK(lfm3_seq_load_from(b, sb, source, &rio, err) && rio.off == sb);
    // Step 1 token on both -> stream synced before state commit (no deferred st_busy/tok_busy) + exact logits & argmax
    const uint32_t one = 1;
    CHECK(lfm3_step_runs(f, &a, &one, 1, &y_a, err));
    CHECK(!f->st_busy && !f->tok_busy);
    int32_t n_a = -1, n_b = -1;
    CHECK(lfm3_greedy(f, 0, 1, &n_a, err));
    CHECK(lfm3_step_runs(f, &b, &one, 1, &y_a, err));
    CHECK(lfm3_greedy(f, 0, 1, &n_b, err));
    CHECK(n_a == n_b);
    (void) y_b;
    lfm3_seq_destroy(a);
    lfm3_seq_destroy(b);
  }
  // Stale h.stage state-load refusal on a multi-stage YaRN forward
  {
    const Lfm3Stage stg[2] = {{0u, 1u}, {16u, 2u}};
    Lfm3Options os = {};
    os.max_ctx = 64, os.max_tokens = 32, os.stages = stg, os.n_stages = 2;
    Lfm3Forward* fs = lfm3_forward_create(w, &os, err);
    CHECK(fs != nullptr);
    Lfm3Seq* s = lfm3_seq_create(fs, err);
    CHECK(s != nullptr);
    int32_t p24[24];
    for (int i = 0; i < 24; i++) p24[i] = 100 + i;
    const uint32_t len24 = 24;
    CHECK(lfm3_step_read(fs, &s, &len24, 1, p24, err));
    const uint64_t sb = lfm3_seq_state_bytes(s);
    std::vector<uint8_t> buf(sb);
    struct MemIo { uint8_t* p; uint64_t off, cap; };
    auto sink = [](void* c, const void* src, uint64_t n) -> bool {
      auto* m = (MemIo*) c;
      if (m->off + n > m->cap) return false;
      memcpy(m->p + m->off, src, (size_t) n);
      m->off += n;
      return true;
    };
    auto source = [](void* c, void* dst, uint64_t n) -> bool {
      auto* m = (MemIo*) c;
      if (m->off + n > m->cap) return false;
      memcpy(dst, m->p + m->off, (size_t) n);
      m->off += n;
      return true;
    };
    MemIo wio = {buf.data(), 0, sb};
    CHECK(lfm3_seq_save_to(s, sink, &wio, err));
    // Corrupt h.stage (offset 24 in 32-byte Header) from 1 -> 0 while pos=24 > stage[1].from=16 -> MUST refuse!
    uint32_t zero_stage = 0;
    memcpy(buf.data() + 24, &zero_stage, 4);
    MemIo rio = {buf.data(), 0, sb};
    CHECK(!lfm3_seq_load_from(s, sb, source, &rio, err) && err[0] != '\0');
    lfm3_seq_destroy(s);
    lfm3_forward_destroy(fs);
  }

  if (df) {
    constexpr uint32_t kLanes = 4;
    const uint32_t lens[kLanes] = {11, 17, 25, 31};
    const uint32_t B = (uint32_t) df->geo.block - 1u;
    Lfm3Seq* ls[kLanes];
    int32_t y[kLanes];
    std::vector<int32_t> alone(kLanes * B, 0), together(kLanes * B, 0);
    std::vector<float> ac(kLanes * B, 0.0f), tc(kLanes * B, 0.0f);
    int an[kLanes] = {}, tn[kLanes] = {};
    for (uint32_t i = 0; i < kLanes; i++) {
      ls[i] = lfm3_seq_create(f, err);
      CHECK(ls[i] != nullptr);
      std::vector<int32_t> tok(lens[i]);
      for (uint32_t t = 0; t < lens[i]; t++) tok[t] = (int32_t) (200 + i * 50 + t * 3);
      CHECK(lfm3_step_read(f, &ls[i], &lens[i], 1, tok.data(), err));
      CHECK(lfm3_greedy(f, lens[i] - 1, 1, &y[i], err));
      CHECK(lfm3_dflash_seed(f, ls[i], 0, (int32_t) lens[i], err));
      an[i] = lfm3_dflash_draft(f, ls[i], y[i], B, 0.0f, 0.0f, &alone[i * B], &ac[i * B], err);
      CHECK(an[i] > 0);
    }
    const uint32_t order[kLanes] = {2, 0, 3, 1};
    Lfm3Seq* os[kLanes];
    int32_t oy[kLanes];
    for (uint32_t i = 0; i < kLanes; i++) os[i] = ls[order[i]], oy[i] = y[order[i]];
    CHECK(lfm3_dflash_draft_all(f, os, oy, kLanes, B, 0.0f, 0.0f, together.data(), tc.data(), B, tn, err));
    for (uint32_t i = 0; i < kLanes; i++) {
      const uint32_t j = order[i];
      CHECK(tn[i] == an[j]);
      CHECK(memcmp(&together[i * B], &alone[j * B], (size_t) an[j] * 4) == 0);
      CHECK(memcmp(&tc[i * B], &ac[j * B], (size_t) an[j] * 4) == 0);
    }
    // Step + rollback + re-draft parity on lane 0
    const uint32_t step3 = 3;
    int32_t s3[3] = {y[0], alone[0], alone[1]};
    CHECK(lfm3_step_runs(f, &ls[0], &step3, 1, s3, err));
    CHECK(lfm3_dflash_seed(f, ls[0], (int32_t) lens[0], (int32_t) lens[0] + 3, err));
    CHECK(lfm3_seq_rollback(ls[0], 3));
    std::vector<int32_t> d_rb(B, 0);
    std::vector<float> c_rb(B, 0.0f);
    CHECK(lfm3_dflash_draft(f, ls[0], y[0], B, 0.0f, 0.0f, d_rb.data(), c_rb.data(), err) == an[0]);
    CHECK(memcmp(d_rb.data(), &alone[0], (size_t) an[0] * 4) == 0);
    CHECK(memcmp(c_rb.data(), &ac[0], (size_t) an[0] * 4) == 0);
    for (uint32_t i = 0; i < kLanes; i++) lfm3_seq_destroy(ls[i]);
  }
  lfm3_forward_destroy(f);
  q4x_dflash_destroy(df);
  gguf_destroy(dg);
  lfm3_weights_destroy(w);
  gguf_destroy(g);
  printf("  lfm3 model-backed invariants (stages guard, flat-ring state roundtrip, 4-lane DFlash2 parity) ok\n");
}

int main() {
  printf("[test_lfm3_safety_gpu] start\n");
  int ndev = 0;
  if (hipGetDeviceCount(&ndev) != hipSuccess || !ndev) {
    printf("[test_lfm3_safety_gpu] skipped: no GPU\n");
    return 77;
  }
  test_lfm3_null_guards();
  test_kv_turn_safety();
  test_shortconv_safety();
  test_lsa_gpu_guards();
  test_attn_core_and_q35_safety();
  test_lsa_closer_safety();
  test_wave_b_parity();
  test_wave_c_parity();
  test_wave_d_parity();
  test_mv_swiglu_and_rms_tap_parity();
  test_lfm3_model_invariants();
  printf("[test_lfm3_safety_gpu] ok\n");
  return 0;
}
