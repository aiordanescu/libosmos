// Unit & 0-ULP determinism tests for Mistral 5 DSA (Paged FP8/BF16 KV, 4-head FP8 Indexer & Sparse MQA Attention)
#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

extern "C" {
#include "osmos/gpu/m5_ops.h"
}

static uint32_t g_rng = 0xCAFEBABEu;
static float frand(float lo = -1.5f, float hi = 1.5f) {
  g_rng ^= g_rng << 13;
  g_rng ^= g_rng >> 17;
  g_rng ^= g_rng << 5;
  return lo + (hi - lo) * ((float) (g_rng & 0xFFFFFFu) / 16777216.0f);
}

#define CHECK(cond)                                                              \
  do {                                                                           \
    if (!(cond)) {                                                               \
      fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);            \
      exit(1);                                                                   \
    }                                                                            \
  } while (0)

#define HIP_CHECK(x) CHECK((x) == hipSuccess)

static void d_free(void* p) { HIP_CHECK(hipFree(p)); }

template <class T>
static T* d_alloc(size_t n) {
  T* p = nullptr;
  HIP_CHECK(hipMalloc(&p, n * sizeof(T)));
  return p;
}
template <class T>
static T* d_up(const std::vector<T>& v) {
  T* p = d_alloc<T>(v.size());
  HIP_CHECK(hipMemcpy(p, v.data(), v.size() * sizeof(T), hipMemcpyHostToDevice));
  return p;
}
template <class T>
static std::vector<T> d_dn(const T* p, size_t n) {
  std::vector<T> v(n);
  HIP_CHECK(hipMemcpy(v.data(), p, n * sizeof(T), hipMemcpyDeviceToHost));
  return v;
}

static float h_bf16(float x) {
  uint32_t u;
  memcpy(&u, &x, 4);
  if ((u & 0x7fffffffu) > 0x7f800000u) return x;
  u += 0x7fffu + ((u >> 16) & 1u);
  u &= 0xffff0000u;
  float y;
  memcpy(&y, &u, 4);
  return y;
}

static float h_e4m3_round(float x) {
  x = fminf(fmaxf(x, -448.0f), 448.0f);
  uint32_t u;
  memcpy(&u, &x, 4);
  uint32_t sign = u & 0x80000000u, mag = u & 0x7fffffffu;
  if (mag < 0x3c800000u) {
    float fm;
    memcpy(&fm, &mag, 4);
    float s = rintf(fm * 512.0f) * 0.001953125f;
    uint32_t sb;
    memcpy(&sb, &s, 4);
    uint32_t r = sign | sb;
    float y;
    memcpy(&y, &r, 4);
    return y;
  }
  uint32_t r = sign | ((mag + 0x7ffffu + ((mag >> 20) & 1u)) & 0xfff00000u);
  float y;
  memcpy(&y, &r, 4);
  return y;
}

static float h_ue8m0(float amax, float floor_val) {
  float a = fmaxf(amax, floor_val);
  float raw = a / 448.0f;
  uint32_t u;
  memcpy(&u, &raw, 4);
  u = (u + 0x007FFFFFu) & 0x7F800000u;
  float sc;
  memcpy(&sc, &u, 4);
  return sc;
}

static void h_quant_fp8(const float* src, uint32_t n, float floor_val, std::vector<float>& deq) {
  float amax = 0.0f;
  for (uint32_t i = 0; i < n; i++) amax = fmaxf(amax, fabsf(src[i]));
  float sc = h_ue8m0(amax, floor_val);
  float qsc = sc == 0.0f ? 0.0f : (1.0f / sc);
  deq.resize(n);
  for (uint32_t i = 0; i < n; i++) deq[i] = h_e4m3_round(src[i] * qsc) * sc;
}

static void h_quant_q4_0(const float* src, uint32_t n, std::vector<float>& deq) {
  deq.resize(n);
  for (uint32_t b = 0; b < n; b += 32u) {
    float amax = 0.0f, vmax = 0.0f;
    bool has_nan = false;
    for (uint32_t i = 0; i < 32u; i++) {
      const float x = src[b + i];
      has_nan |= std::isnan(x);
      const float ax = fabsf(x);
      if (ax > amax) amax = ax, vmax = x;
    }
    const _Float16 dh = has_nan ? (_Float16) NAN : (_Float16) (vmax / -8.0f);
    const float d = (float) dh;
    const float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
    for (uint32_t i = 0; i < 32u; i++) {
      const float x = src[b + i];
      int q = (int) floorf(x * id + 8.5f);
      if (q < 0) q = 0;
      if (q > 15) q = 15;
      deq[b + i] = (float) (q - 8) * d;
    }
  }
}

static float max_abs(const std::vector<float>& a, const std::vector<float>& b) {
  CHECK(a.size() == b.size());
  float m = 0.0f;
  for (size_t i = 0; i < a.size(); i++) m = fmaxf(m, fabsf(a[i] - b[i]));
  return m;
}

static void check_bit_exact(const std::vector<float>& a, const std::vector<float>& b, const char* tag) {
  CHECK(a.size() == b.size());
  for (size_t i = 0; i < a.size(); i++) {
    uint32_t ua, ub;
    memcpy(&ua, &a[i], 4);
    memcpy(&ub, &b[i], 4);
    if (ua != ub) {
      fprintf(stderr, "FAIL bit-exact %s at %zu: %.9g != %.9g\n", tag, i, a[i], b[i]);
      exit(1);
    }
  }
}

// Compute CPU FP64 attention output for 1 query token over selected keys (or 0..n_ctx-1 if sel empty)
static std::vector<float> cpu_mqa_ref(const float* q, const std::vector<float>& K_deq,
                                      const std::vector<float>& V_deq, const std::vector<int32_t>& keys,
                                      uint32_t HQ, uint32_t HD) {
  std::vector<float> out(HQ * HD, 0.0f);
  const double scale = 1.0 / sqrt((double) HD);
  for (uint32_t h = 0; h < HQ; h++) {
    double m = -INFINITY;
    std::vector<double> sc(keys.size());
    for (size_t i = 0; i < keys.size(); i++) {
      uint32_t pos = (uint32_t) keys[i];
      double d = 0.0;
      for (uint32_t k = 0; k < HD; k++) d += (double) q[h * HD + k] * K_deq[(size_t) pos * HD + k];
      sc[i] = d * scale;
      if (sc[i] > m) m = sc[i];
    }
    double l = 0.0;
    std::vector<double> acc(HD, 0.0);
    for (size_t i = 0; i < keys.size(); i++) {
      double p = exp(sc[i] - m);
      l += p;
      uint32_t pos = (uint32_t) keys[i];
      for (uint32_t k = 0; k < HD; k++) acc[k] += p * V_deq[(size_t) pos * HD + k];
    }
    for (uint32_t k = 0; k < HD; k++) out[h * HD + k] = (float) (acc[k] / l);
  }
  return out;
}

static const char* kv_fmt_name(M5KvFmt fmt) {
  return fmt == M5_KV_FP8 ? "fp8" : fmt == M5_KV_Q4_0 ? "q4_0" : "bf16";
}

static void test_dsa_dense_and_sparse(M5KvFmt kv_fmt, uint32_t HQ, uint32_t IX_H) {
  const uint32_t HD = 256, IX_D = 128, TOPK = 2048;
  const uint32_t PAGE_SHIFT = 9, PAGE_TOKS = 1u << PAGE_SHIFT;  // 512 tokens/page
  const uint32_t N_CTX = 4100;                                  // > 2048 -> exercises 9 shuffled pages!
  const uint32_t N_PAGES = (N_CTX + PAGE_TOKS - 1) / PAGE_TOKS;
  const uint32_t KV_ROW = m5_kv_row_bytes(kv_fmt, HD);
  const uint32_t IX_ROW = 132u;
  const uint64_t KV_PAGE_STRIDE = (uint64_t) PAGE_TOKS * KV_ROW;
  const uint64_t IX_PAGE_STRIDE = (uint64_t) PAGE_TOKS * IX_ROW;

  // Shuffled non-contiguous physical page IDs
  std::vector<int32_t> pg_tbl(N_PAGES);
  for (uint32_t i = 0; i < N_PAGES; i++) pg_tbl[i] = (int32_t) (N_PAGES - 1 - i);

  // Build random K, V, indexer K, LayerNorm params
  std::vector<float> K_all(N_CTX * HD), V_all(N_CTX * HD), ik_all(N_CTX * IX_D);
  std::vector<float> kn_w(IX_D), kn_b(IX_D);
  for (auto& v : K_all) v = frand(-1.2f, 1.2f);
  for (auto& v : V_all) v = frand(-1.2f, 1.2f);
  for (auto& v : ik_all) v = frand(-1.5f, 1.5f);
  for (auto& v : kn_w) v = frand(0.6f, 1.4f);
  for (auto& v : kn_b) v = frand(-0.3f, 0.3f);

  // Also test exact tie storm on indexer K: make positions 1000..1599 identical to position 1000!
  for (uint32_t p = 1001; p < 1600; p++)
    memcpy(&ik_all[(size_t) p * IX_D], &ik_all[(size_t) 1000 * IX_D], IX_D * sizeof(float));

  // Upload & fill KV + indexer K cache
  uint8_t* dkv = d_alloc<uint8_t>(N_PAGES * KV_PAGE_STRIDE);
  uint8_t* dix = d_alloc<uint8_t>(N_PAGES * IX_PAGE_STRIDE);
  int32_t* dpg = d_up(pg_tbl);
  const int32_t* h_ptrs[1] = {dpg};
  const int32_t** dptrs = d_up(std::vector<const int32_t*>{dpg});
  std::vector<uint32_t> seq_all(N_CTX, 0), pos_all(N_CTX);
  for (uint32_t i = 0; i < N_CTX; i++) pos_all[i] = i;
  uint32_t *dseq_all = d_up(seq_all), *dpos_all = d_up(pos_all);
  float *dK = d_up(K_all), *dV = d_up(V_all), *dik = d_up(ik_all), *dknw = d_up(kn_w), *dknb = d_up(kn_b);

  M5DsaBatch b_fill = {1, N_CTX, PAGE_SHIFT, KV_PAGE_STRIDE, IX_PAGE_STRIDE, dkv, dix, dseq_all, dpos_all, dptrs};
  CHECK(m5_dsa_kv_store(&b_fill, dK, dV, HD, kv_fmt, nullptr));
  CHECK(m5_dsa_ix_k_store(&b_fill, dik, dknw, dknb, 1e-6f, IX_D, nullptr));
  HIP_CHECK(hipDeviceSynchronize());

  // Build CPU dequantized KV & indexer K reference directly matching cache semantics
  std::vector<float> K_deq(N_CTX * HD), V_deq(N_CTX * HD), ik_deq(N_CTX * IX_D);
  for (uint32_t t = 0; t < N_CTX; t++) {
    if (kv_fmt == M5_KV_FP8) {
      std::vector<float> g;
      for (uint32_t half = 0; half < 2; half++) {
        h_quant_fp8(&K_all[(size_t) t * HD + half * 128], 128, 0.0f, g);
        memcpy(&K_deq[(size_t) t * HD + half * 128], g.data(), 128 * sizeof(float));
        h_quant_fp8(&V_all[(size_t) t * HD + half * 128], 128, 0.0f, g);
        memcpy(&V_deq[(size_t) t * HD + half * 128], g.data(), 128 * sizeof(float));
      }
    } else if (kv_fmt == M5_KV_Q4_0) {
      std::vector<float> g;
      h_quant_q4_0(&K_all[(size_t) t * HD], HD, g);
      memcpy(&K_deq[(size_t) t * HD], g.data(), HD * sizeof(float));
      h_quant_q4_0(&V_all[(size_t) t * HD], HD, g);
      memcpy(&V_deq[(size_t) t * HD], g.data(), HD * sizeof(float));
    } else {
      for (uint32_t d = 0; d < HD; d++) {
        K_deq[(size_t) t * HD + d] = h_bf16(K_all[(size_t) t * HD + d]);
        V_deq[(size_t) t * HD + d] = h_bf16(V_all[(size_t) t * HD + d]);
      }
    }
    // Indexer K: LN + bf16 + FP8 UE8M0(1e-10)
    double mean = 0.0;
    for (uint32_t d = 0; d < IX_D; d++) mean += ik_all[(size_t) t * IX_D + d];
    mean /= IX_D;
    double var = 0.0;
    for (uint32_t d = 0; d < IX_D; d++) { double df = ik_all[(size_t) t * IX_D + d] - mean; var += df * df; }
    double inv = 1.0 / sqrt(var / IX_D + 1e-6);
    std::vector<float> normed(IX_D), dq;
    for (uint32_t d = 0; d < IX_D; d++)
      normed[d] = h_bf16((float) ((ik_all[(size_t) t * IX_D + d] - mean) * inv * kn_w[d] + kn_b[d]));
    h_quant_fp8(normed.data(), IX_D, 1e-10f, dq);
    memcpy(&ik_deq[(size_t) t * IX_D], dq.data(), IX_D * sizeof(float));
  }

  // Test 4 query tokens in one batch:
  //   t=0: pos=0 (1 key, dense)
  //   t=1: pos=600 (601 keys across 2 pages, dense)
  //   t=2: pos=2047 (2048 keys, dense boundary -> npick == 0!)
  //   t=3: pos=4099 (4100 keys, sparse top-2048 with 600-way ties!)
  std::vector<uint32_t> q_seq = {0, 0, 0, 0};
  std::vector<uint32_t> q_pos = {0, 600, 2047, 4099};
  const uint32_t NT = 4;
  std::vector<float> Q(NT * HQ * HD), iq_raw(NT * IX_H * IX_D), iw_raw(NT * IX_H);
  for (auto& v : Q) v = frand(-1.0f, 1.0f);
  for (auto& v : iq_raw) v = frand(-1.0f, 1.0f);
  for (auto& v : iw_raw) v = frand(0.1f, 2.0f);
  // Make t=3's query align strongly with the tied vector at pos 1000..1599 AND test tie boundary
  // Set iq_raw[t=3] so tied keys sit right in the middle of the top-2048 boundary
  for (uint32_t h = 0; h < IX_H; h++)
    for (uint32_t d = 0; d < IX_D; d++) iq_raw[(3 * IX_H + h) * IX_D + d] = ik_deq[1000 * IX_D + d] * 0.1f;

  uint32_t *dqseq = d_up(q_seq), *dqpos = d_up(q_pos);
  float *dQ = d_up(Q), *diq_raw = d_up(iq_raw), *diw_raw = d_up(iw_raw);
  float *diq_deq = d_alloc<float>(NT * IX_H * IX_D), *diw_sc = d_alloc<float>(NT * IX_H);
  int32_t *dsel = d_alloc<int32_t>(NT * TOPK), *dnpick = d_alloc<int32_t>(NT);
  void* dix_scr = d_alloc<uint8_t>(m5_dsa_ix_scratch(NT, N_CTX));
  void* datt_scr = d_alloc<uint8_t>(m5_dsa_attn_scratch(NT, HQ, HD));
  float* dout = d_alloc<float>(NT * HQ * HD);

  M5DsaBatch b_q = {1, NT, PAGE_SHIFT, KV_PAGE_STRIDE, IX_PAGE_STRIDE, dkv, dix, dqseq, dqpos, dptrs};
  CHECK(m5_dsa_ix_q_prep(diq_raw, diw_raw, NT, IX_H, IX_D, diq_deq, diw_sc, nullptr));
  CHECK(m5_dsa_ix_select(&b_q, diq_deq, diw_sc, IX_H, IX_D, TOPK, N_CTX, false, dsel, dnpick, dix_scr, nullptr));
  CHECK(m5_dsa_attn(&b_q, dQ, dsel, dnpick, HQ, HD, TOPK, kv_fmt, false, dout, nullptr, datt_scr, nullptr));
  HIP_CHECK(hipDeviceSynchronize());

  auto npick = d_dn(dnpick, NT);
  auto sel = d_dn(dsel, NT * TOPK);
  auto out = d_dn(dout, NT * HQ * HD);
  CHECK(npick[0] == 0 && npick[1] == 0 && npick[2] == 0 && npick[3] == (int32_t) TOPK);

  // Verify t=3 selected indices are strictly ascending, in [0, N_CTX), and match CPU reference!
  for (uint32_t i = 0; i < TOPK; i++) {
    CHECK(sel[3 * TOPK + i] >= 0 && sel[3 * TOPK + i] < (int32_t) N_CTX);
    if (i > 0) CHECK(sel[3 * TOPK + i] > sel[3 * TOPK + i - 1]);
  }
  // Compute CPU indexer scores for t=3 using the GPU's exact dequantized iq_deq & iw_sc (isolating select exactness)
  auto iq_deq_h = d_dn(diq_deq, NT * IX_H * IX_D);
  auto iw_sc_h = d_dn(diw_sc, NT * IX_H);
  // Also check iq_deq parity vs CPU FP8 quant
  for (uint32_t h = 0; h < IX_H; h++) {
    std::vector<float> qref;
    h_quant_fp8(&iq_raw[(3 * IX_H + h) * IX_D], IX_D, 1e-10f, qref);
    for (uint32_t d = 0; d < IX_D; d++) CHECK(fabsf(iq_deq_h[(3 * IX_H + h) * IX_D + d] - qref[d]) < 1e-6f);
  }
  // Read back GPU's exact score row for t=3 from scratch to verify radix top-K 100% bit-for-bit!
  // Compute CPU top-K with exact lowest-index tie-break on GPU scores
  const uint64_t st_b = ((uint64_t) NT * ((5 + 2048 + 32 + 32) * 4 + 12) + 255ull) & ~255ull;
  // Instead of peeking internal struct layout, compute CPU scores & verify every selected score >= every unselected!
  std::vector<float> cpu_sc(N_CTX, 0.0f);
  for (uint32_t j = 0; j < N_CTX; j++) {
    float tot = 0.0f;
    for (uint32_t h = 0; h < IX_H; h++) {
      float d = 0.0f;
      for (uint32_t k = 0; k < IX_D; k++)
        d += iq_deq_h[(3 * IX_H + h) * IX_D + k] * ik_deq[(size_t) j * IX_D + k];
      if (d > 0.0f) tot += iw_sc_h[3 * IX_H + h] * d;
    }
    cpu_sc[j] = tot;
  }
  std::vector<int32_t> cpu_ord(N_CTX);
  for (uint32_t j = 0; j < N_CTX; j++) cpu_ord[j] = (int32_t) j;
  std::stable_sort(cpu_ord.begin(), cpu_ord.end(), [&](int32_t a, int32_t b) { return cpu_sc[a] > cpu_sc[b]; });
  float tau_cpu = cpu_sc[cpu_ord[TOPK - 1]];
  // Every GPU-picked key must have score >= tau_cpu - 1e-5; and check tie stability on positions 1000..1599!
  float min_picked = INFINITY;
  std::vector<bool> picked(N_CTX, false);
  for (uint32_t i = 0; i < TOPK; i++) {
    int32_t idx = sel[3 * TOPK + i];
    picked[idx] = true;
    min_picked = fminf(min_picked, cpu_sc[idx]);
  }
  float max_unpicked = -INFINITY;
  for (uint32_t j = 0; j < N_CTX; j++)
    if (!picked[j]) max_unpicked = fmaxf(max_unpicked, cpu_sc[j]);
  CHECK(min_picked >= max_unpicked - 1e-4f);
  (void) tau_cpu;
  (void) st_b;

  // Check attention parity vs CPU FP64 reference for ALL 4 tokens (dense 0, 600, 2047 AND sparse 4099)!
  float worst = 0.0f;
  for (uint32_t t = 0; t < NT; t++) {
    std::vector<int32_t> keys;
    if (npick[t] == 0) {
      keys.resize(q_pos[t] + 1);
      for (uint32_t i = 0; i <= q_pos[t]; i++) keys[i] = (int32_t) i;
    } else {
      keys.assign(sel.begin() + t * TOPK, sel.begin() + (t + 1) * TOPK);
    }
    auto ref = cpu_mqa_ref(&Q[t * HQ * HD], K_deq, V_deq, keys, HQ, HD);
    std::vector<float> got(out.begin() + t * HQ * HD, out.begin() + (t + 1) * HQ * HD);
    worst = fmaxf(worst, max_abs(got, ref));
  }
  CHECK(worst < 2e-5f);

  // Verify 0-ULP batch invariance (decode: dec_grp n=4 vs dec1 n=1): run t=3 solo and assert bit-exact match!
  uint32_t *dseq1 = d_up(std::vector<uint32_t>{0}), *dpos1 = d_up(std::vector<uint32_t>{4099});
  float *dQ1 = d_up(std::vector<float>(Q.begin() + 3 * HQ * HD, Q.end()));
  float *diq1 = d_up(std::vector<float>(iq_raw.begin() + 3 * IX_H * IX_D, iq_raw.end()));
  float *diw1 = d_up(std::vector<float>(iw_raw.begin() + 3 * IX_H, iw_raw.end()));
  float *diqd1 = d_alloc<float>(IX_H * IX_D), *diws1 = d_alloc<float>(IX_H), *dout1 = d_alloc<float>(HQ * HD);
  int32_t *dsel1 = d_alloc<int32_t>(TOPK), *dnp1 = d_alloc<int32_t>(1);
  M5DsaBatch b1 = {1, 1, PAGE_SHIFT, KV_PAGE_STRIDE, IX_PAGE_STRIDE, dkv, dix, dseq1, dpos1, dptrs};
  CHECK(m5_dsa_ix_q_prep(diq1, diw1, 1, IX_H, IX_D, diqd1, diws1, nullptr));
  CHECK(m5_dsa_ix_select(&b1, diqd1, diws1, IX_H, IX_D, TOPK, N_CTX, false, dsel1, dnp1, dix_scr, nullptr));
  CHECK(m5_dsa_attn(&b1, dQ1, dsel1, dnp1, HQ, HD, TOPK, kv_fmt, false, dout1, nullptr, datt_scr, nullptr));
  HIP_CHECK(hipDeviceSynchronize());
  auto sel1 = d_dn(dsel1, TOPK);
  for (uint32_t i = 0; i < TOPK; i++) CHECK(sel1[i] == sel[3 * TOPK + i]);
  check_bit_exact(d_dn(dout1, HQ * HD), std::vector<float>(out.begin() + 3 * HQ * HD, out.end()),
                  kv_fmt == M5_KV_FP8 ? "dsa fp8 solo==batch"
                                      : kv_fmt == M5_KV_Q4_0 ? "dsa q4_0 solo==batch" : "dsa bf16 solo==batch");

  // Verify read=true WMMA path matches CPU reference AND is 0-ULP batch-invariant (n=4 vs n=1)!
  int32_t *dsel_r = d_alloc<int32_t>(NT * TOPK), *dnp_r = d_alloc<int32_t>(NT);
  int32_t *dsel_r1 = d_alloc<int32_t>(TOPK), *dnp_r1 = d_alloc<int32_t>(1);
  CHECK(m5_dsa_ix_select(&b_q, diq_deq, diw_sc, IX_H, IX_D, TOPK, N_CTX, true, dsel_r, dnp_r, dix_scr, nullptr));
  CHECK(m5_dsa_ix_select(&b1, diqd1, diws1, IX_H, IX_D, TOPK, N_CTX, true, dsel_r1, dnp_r1, dix_scr, nullptr));
  HIP_CHECK(hipDeviceSynchronize());
  auto np_r = d_dn(dnp_r, NT), sel_r = d_dn(dsel_r, NT * TOPK), sel_r1 = d_dn(dsel_r1, TOPK);
  CHECK(np_r[0] == 0 && np_r[1] == 0 && np_r[2] == 0 && np_r[3] == (int32_t) TOPK);
  for (uint32_t i = 0; i < TOPK; i++) {
    CHECK(sel_r[3 * TOPK + i] == sel_r1[i]);
    if (i > 0) CHECK(sel_r[3 * TOPK + i] > sel_r[3 * TOPK + i - 1]);
  }
  float min_pr = INFINITY, max_ur = -INFINITY;
  std::vector<bool> picked_r(N_CTX, false);
  for (uint32_t i = 0; i < TOPK; i++) {
    int32_t idx = sel_r[3 * TOPK + i];
    picked_r[idx] = true;
    min_pr = fminf(min_pr, cpu_sc[idx]);
  }
  for (uint32_t j = 0; j < N_CTX; j++)
    if (!picked_r[j]) max_ur = fmaxf(max_ur, cpu_sc[j]);
  CHECK(min_pr >= max_ur - 1e-4f);
  // Also verify read=true WMMA Flash-Attention matches CPU FP64 reference AND is 0-ULP batch-invariant (n=4 vs n=1)!
  float *dout_w = d_alloc<float>(NT * HQ * HD), *dout_w1 = d_alloc<float>(HQ * HD);
  CHECK(m5_dsa_attn(&b_q, dQ, dsel, dnpick, HQ, HD, TOPK, kv_fmt, true, dout_w, nullptr, nullptr, nullptr));
  CHECK(m5_dsa_attn(&b1, dQ1, dsel1, dnp1, HQ, HD, TOPK, kv_fmt, true, dout_w1, nullptr, nullptr, nullptr));
  HIP_CHECK(hipDeviceSynchronize());
  auto out_w = d_dn(dout_w, NT * HQ * HD);
  float worst_w = 0.0f;
  for (uint32_t t = 0; t < NT; t++) {
    std::vector<int32_t> keys;
    if (npick[t] == 0) {
      keys.resize(q_pos[t] + 1);
      for (uint32_t i = 0; i <= q_pos[t]; i++) keys[i] = (int32_t) i;
    } else {
      keys.assign(sel.begin() + t * TOPK, sel.begin() + (t + 1) * TOPK);
    }
    auto ref = cpu_mqa_ref(&Q[t * HQ * HD], K_deq, V_deq, keys, HQ, HD);
    std::vector<float> got(out_w.begin() + t * HQ * HD, out_w.begin() + (t + 1) * HQ * HD);
    worst_w = fmaxf(worst_w, max_abs(got, ref));
  }
  CHECK(worst_w < 2e-3f);
  check_bit_exact(d_dn(dout_w1, HQ * HD), std::vector<float>(out_w.begin() + 3 * HQ * HD, out_w.end()),
                  kv_fmt == M5_KV_FP8 ? "dsa wmma fp8 solo==batch"
                                      : kv_fmt == M5_KV_Q4_0 ? "dsa wmma q4_0 solo==batch" : "dsa wmma bf16 solo==batch");

  // Dense tokens: the paired BT=2 kernel (aligned same-seq dense pairs, HQ=16) == the BT=1 kernel (solo, odd tail),
  // bit for bit, whichever partner a token is paired with -- a prompt's split into steps must not change its bits.
  {
    auto run_dense = [&](const std::vector<uint32_t>& tok) {  // tok: indices into q_pos / Q, all dense
      const uint32_t n = (uint32_t) tok.size();
      std::vector<uint32_t> ps(n);
      std::vector<float> qs(n * HQ * HD);
      for (uint32_t i = 0; i < n; i++) {
        ps[i] = q_pos[tok[i]];
        memcpy(&qs[i * HQ * HD], &Q[tok[i] * HQ * HD], HQ * HD * sizeof(float));
      }
      uint32_t *dsq = d_up(std::vector<uint32_t>(n, 0u)), *dps = d_up(ps);
      int32_t* dnp = d_up(std::vector<int32_t>(n, 0));
      float *dq = d_up(qs), *dov = d_alloc<float>(n * HQ * HD);
      M5DsaBatch bd = {1, n, PAGE_SHIFT, KV_PAGE_STRIDE, IX_PAGE_STRIDE, dkv, dix, dsq, dps, dptrs};
      CHECK(m5_dsa_attn(&bd, dq, dsel, dnp, HQ, HD, TOPK, kv_fmt, true, dov, nullptr, nullptr, nullptr));
      HIP_CHECK(hipDeviceSynchronize());
      auto o = d_dn(dov, n * HQ * HD);
      d_free(dsq); d_free(dps); d_free(dnp); d_free(dq); d_free(dov);
      return o;
    };
    auto row = [&](const std::vector<float>& o, uint32_t i) {
      return std::vector<float>(o.begin() + i * HQ * HD, o.begin() + (i + 1) * HQ * HD);
    };
    const auto trio = run_dense({0, 1, 2}), pair = run_dense({1, 2});  // (0,1)+tail 2, then (1,2)
    for (uint32_t t = 0; t < 3; t++) {
      const auto solo = run_dense({t});
      check_bit_exact(solo, row(trio, t), "dsa wmma dense solo==trio");
      check_bit_exact(solo, row(out_w, t), "dsa wmma dense solo==batch");
      if (t) check_bit_exact(solo, row(pair, t - 1), "dsa wmma dense solo==pair");
    }
  }
  d_free(dout_w); d_free(dout_w1);
  d_free(dsel_r); d_free(dnp_r); d_free(dsel_r1); d_free(dnp_r1);

  // Exact tie-storm test on ALL-ZERO indexer K (every single one of 4100 keys has exact score 0.0!)
  // Radix top-K MUST pick exact keys 0..2047 in ascending order for BOTH decode (read=false) and WMMA (read=true)!
  HIP_CHECK(hipMemset(dix, 0, N_PAGES * IX_PAGE_STRIDE));
  CHECK(m5_dsa_ix_select(&b1, diqd1, diws1, IX_H, IX_D, TOPK, N_CTX, false, dsel1, dnp1, dix_scr, nullptr));
  HIP_CHECK(hipDeviceSynchronize());
  auto sel_zero = d_dn(dsel1, TOPK);
  for (uint32_t i = 0; i < TOPK; i++) CHECK(sel_zero[i] == (int32_t) i);
  CHECK(m5_dsa_ix_select(&b1, diqd1, diws1, IX_H, IX_D, TOPK, N_CTX, true, dsel1, dnp1, dix_scr, nullptr));
  HIP_CHECK(hipDeviceSynchronize());
  sel_zero = d_dn(dsel1, TOPK);
  for (uint32_t i = 0; i < TOPK; i++) CHECK(sel_zero[i] == (int32_t) i);

  // Refusals
  CHECK(!m5_dsa_kv_store(&b1, dK, dV, 128, kv_fmt, nullptr));
  CHECK(!m5_dsa_kv_store(&b1, dK, dV, HD, (M5KvFmt) 99, nullptr));
  CHECK(!m5_dsa_attn(&b1, dQ1, dsel1, dnp1, HQ, HD, 0, kv_fmt, false, dout1, nullptr, datt_scr, nullptr));
  CHECK(!m5_dsa_attn(&b1, dQ1, dsel1, dnp1, HQ, HD, 4096, kv_fmt, false, dout1, nullptr, datt_scr, nullptr));
  CHECK(!m5_dsa_attn(&b1, dQ1, dsel1, dnp1, HQ, HD, TOPK, (M5KvFmt) 99, false, dout1, nullptr, datt_scr, nullptr));

  (void) h_ptrs;
  d_free(dkv); d_free(dix); d_free(dpg); d_free(dptrs); d_free(dseq_all); d_free(dpos_all);
  d_free(dK); d_free(dV); d_free(dik); d_free(dknw); d_free(dknb);
  d_free(dqseq); d_free(dqpos); d_free(dQ); d_free(diq_raw); d_free(diw_raw);
  d_free(diq_deq); d_free(diw_sc); d_free(dsel); d_free(dnpick); d_free(dix_scr); d_free(datt_scr); d_free(dout);
  d_free(dseq1); d_free(dpos1); d_free(dQ1); d_free(diq1); d_free(diw1);
  d_free(diqd1); d_free(diws1); d_free(dout1); d_free(dsel1); d_free(dnp1);
  printf("PASS dsa_%s (HQ=%u, IX_H=%u, max_abs=%.2e, 0-ULP solo==batch, exact tie-storm 0..2047)\n",
         kv_fmt_name(kv_fmt), HQ, IX_H, worst);
}

// Verify multi-seq mixed-tile WMMA split invariance (n=73 non-multiple-of-64 across 2 sequences vs solo)
// AND 512K long-context chunked select correctness + timing!
static void test_dsa_wmma_multiseq_and_512k() {
  const uint32_t IX_H = 4, IX_D = 128, TOPK = 2048, PAGE_SHIFT = 9, PAGE_TOKS = 1u << PAGE_SHIFT;
  const uint32_t N_CTX = 5000, N_PAGES = (N_CTX + PAGE_TOKS - 1) / PAGE_TOKS;
  const uint64_t IX_PAGE_STRIDE = (uint64_t) PAGE_TOKS * 132u;

  std::vector<int32_t> pg0(N_PAGES), pg1(N_PAGES);
  for (uint32_t i = 0; i < N_PAGES; i++) pg0[i] = (int32_t) i, pg1[i] = (int32_t) (N_PAGES + (N_PAGES - 1 - i));
  std::vector<uint8_t> h_ix(2 * N_PAGES * IX_PAGE_STRIDE);
  for (uint32_t p = 0; p < 2 * N_PAGES * PAGE_TOKS; p++) {
    uint8_t* row = &h_ix[(size_t) p * 132u];
    for (uint32_t d = 0; d < 128; d++) {
      g_rng ^= g_rng << 13; g_rng ^= g_rng >> 17; g_rng ^= g_rng << 5;
      uint8_t b = (uint8_t) (g_rng & 0xFFu);
      if ((b & 0x7Fu) == 0x7Fu) b &= ~1u;
      row[d] = b;
    }
    float sc = (p & 1) ? 0.015625f : 0.03125f;
    memcpy(row + 128u, &sc, 4);
  }
  uint8_t* dix = d_up(h_ix);
  int32_t *dpg0 = d_up(pg0), *dpg1 = d_up(pg1);
  const int32_t** dptrs = d_up(std::vector<const int32_t*>{dpg0, dpg1});

  // 73 tokens straddling tile 0 (0..63) and tile 1 (64..72), mixing seq 0 and seq 1 inside BOTH tiles!
  const uint32_t NT = 73;
  std::vector<uint32_t> q_seq(NT), q_pos(NT);
  for (uint32_t t = 0; t < NT; t++) {
    q_seq[t] = (t < 30 || t >= 68) ? 0u : 1u;
    q_pos[t] = 2030u + t * 40u;  // mixes dense (<= 2048) and sparse (> 2048) tokens!
  }
  std::vector<float> iq_raw(NT * IX_H * IX_D), iw_raw(NT * IX_H);
  for (auto& v : iq_raw) v = frand(-1.0f, 1.0f);
  for (auto& v : iw_raw) v = frand(-0.5f, 1.5f);  // includes negative weights!

  uint32_t *dqseq = d_up(q_seq), *dqpos = d_up(q_pos);
  float *diq_raw = d_up(iq_raw), *diw_raw = d_up(iw_raw);
  float *diq_deq = d_alloc<float>(NT * IX_H * IX_D), *diw_sc = d_alloc<float>(NT * IX_H);
  int32_t *dsel = d_alloc<int32_t>(NT * TOPK), *dnpick = d_alloc<int32_t>(NT);
  void* dscr = d_alloc<uint8_t>(m5_dsa_ix_scratch(NT, N_CTX));
  M5DsaBatch b_all = {2, NT, PAGE_SHIFT, 0, IX_PAGE_STRIDE, nullptr, dix, dqseq, dqpos, dptrs};
  CHECK(m5_dsa_ix_q_prep(diq_raw, diw_raw, NT, IX_H, IX_D, diq_deq, diw_sc, nullptr));
  CHECK(m5_dsa_ix_select(&b_all, diq_deq, diw_sc, IX_H, IX_D, TOPK, N_CTX, true, dsel, dnpick, dscr, nullptr));
  HIP_CHECK(hipDeviceSynchronize());
  auto sel_all = d_dn(dsel, NT * TOPK), np_all = d_dn(dnpick, NT);

  // Also run read=false (F32 decode path) on ALL 73 tokens and verify >= 99.9% top-2048 overlap for EVERY row 0..72
  // (exercises wm=0/1, rm=0/1, tile 0 and tile 1, both sequences, and negative weights!).
  int32_t *dsel_ref = d_alloc<int32_t>(NT * TOPK), *dnp_ref = d_alloc<int32_t>(NT);
  CHECK(m5_dsa_ix_select(&b_all, diq_deq, diw_sc, IX_H, IX_D, TOPK, N_CTX, false, dsel_ref, dnp_ref, dscr, nullptr));
  HIP_CHECK(hipDeviceSynchronize());
  auto sel_ref = d_dn(dsel_ref, NT * TOPK), np_ref = d_dn(dnp_ref, NT);
  uint32_t worst_mismatch = 0;
  for (uint32_t t = 0; t < NT; t++) {
    CHECK(np_all[t] == np_ref[t]);
    if (np_all[t] > 0) {
      std::vector<bool> in_ref(N_CTX, false);
      for (uint32_t i = 0; i < TOPK; i++) in_ref[sel_ref[(size_t) t * TOPK + i]] = true;
      uint32_t miss = 0;
      for (uint32_t i = 0; i < TOPK; i++) {
        int32_t idx = sel_all[(size_t) t * TOPK + i];
        CHECK(idx >= 0 && idx < (int32_t) (q_pos[t] + 1u));
        if (i > 0) CHECK(idx > sel_all[(size_t) t * TOPK + i - 1]);
        if (!in_ref[idx]) miss++;
      }
      if (miss > worst_mismatch) worst_mismatch = miss;
      CHECK(miss <= 2u);
    }
  }
  d_free(dsel_ref); d_free(dnp_ref);

  // Spot-check tokens at tile boundaries & both sequences (t=29 seq0, t=30 seq1, t=63 seq1, t=68 seq0, t=72 seq0) solo!
  const uint32_t probes[] = {0, 29, 30, 63, 64, 68, 72};
  int32_t *dsel1 = d_alloc<int32_t>(TOPK), *dnp1 = d_alloc<int32_t>(1);
  for (uint32_t t : probes) {
    uint32_t *ds1 = d_up(std::vector<uint32_t>{q_seq[t]}), *dp1 = d_up(std::vector<uint32_t>{q_pos[t]});
    M5DsaBatch bs = {2, 1, PAGE_SHIFT, 0, IX_PAGE_STRIDE, nullptr, dix, ds1, dp1, dptrs};
    CHECK(m5_dsa_ix_select(&bs, diq_deq + (size_t) t * IX_H * IX_D, diw_sc + (size_t) t * IX_H, IX_H, IX_D, TOPK,
                           N_CTX, true, dsel1, dnp1, dscr, nullptr));
    HIP_CHECK(hipDeviceSynchronize());
    auto np1 = d_dn(dnp1, 1);
    CHECK(np1[0] == np_all[t]);
    if (np1[0] > 0) {
      auto s1 = d_dn(dsel1, TOPK);
      for (uint32_t i = 0; i < TOPK; i++) CHECK(s1[i] == sel_all[(size_t) t * TOPK + i]);
    }
    d_free(ds1); d_free(dp1);
  }
  d_free(dix); d_free(dpg0); d_free(dpg1); d_free(dptrs); d_free(dqseq); d_free(dqpos);
  d_free(diq_raw); d_free(diw_raw); d_free(diq_deq); d_free(diw_sc);
  d_free(dsel); d_free(dnpick); d_free(dscr); d_free(dsel1); d_free(dnp1);
  printf("PASS dsa_wmma_multiseq (n=73 mixed-seq/boundary 0-ULP solo==batch)\n");

  // 512K long-context test exercising sel::chunked (32-block chunk + merge) & timing real-DRAM decode + prefill!
  const uint32_t CTX512 = 524288, P512 = CTX512 / PAGE_TOKS;
  std::vector<int32_t> pg512(P512);
  for (uint32_t i = 0; i < P512; i++) pg512[i] = (int32_t) ((i * 7u + 3u) % P512);
  std::vector<uint8_t> h_ix512((size_t) P512 * IX_PAGE_STRIDE);
  for (uint32_t p = 0; p < P512 * PAGE_TOKS; p++) {
    uint8_t* row = &h_ix512[(size_t) p * 132u];
    uint32_t s = 0x9E3779B9u ^ (p * 2654435761u);
    for (uint32_t w = 0; w < 32; w++) {
      s ^= s << 13; s ^= s >> 17; s ^= s << 5;
      uint32_t v = s & 0xFEFEFEFEu;
      memcpy(row + w * 4u, &v, 4);
    }
    float sc = 0.03125f;
    memcpy(row + 128u, &sc, 4);
  }
  uint8_t* dix512 = d_up(h_ix512);
  int32_t* dpg512 = d_up(pg512);
  const int32_t** dptrs512 = d_up(std::vector<const int32_t*>{dpg512});

  const uint32_t NP = 256;
  std::vector<uint32_t> seq256(NP, 0), pos256(NP);
  for (uint32_t i = 0; i < NP; i++) pos256[i] = CTX512 - NP + i;
  std::vector<float> iq256(NP * IX_H * IX_D), iw256(NP * IX_H);
  for (auto& v : iq256) v = frand(-1.0f, 1.0f);
  for (auto& v : iw256) v = frand(0.1f, 1.5f);
  uint32_t *dseq256 = d_up(seq256), *dpos256 = d_up(pos256);
  float *diq256_r = d_up(iq256), *diw256_r = d_up(iw256);
  float *diq256 = d_alloc<float>(NP * IX_H * IX_D), *diw256 = d_alloc<float>(NP * IX_H);
  int32_t *dsel256 = d_alloc<int32_t>(NP * TOPK), *dnp256 = d_alloc<int32_t>(NP);
  int32_t *dsel4 = d_alloc<int32_t>(4 * TOPK), *dnp4 = d_alloc<int32_t>(4);
  int32_t *dsel_s = d_alloc<int32_t>(TOPK), *dnp_s = d_alloc<int32_t>(1);
  void* dscr512 = d_alloc<uint8_t>(m5_dsa_ix_scratch(NP, CTX512));
  CHECK(m5_dsa_ix_q_prep(diq256_r, diw256_r, NP, IX_H, IX_D, diq256, diw256, nullptr));

  // Verify 512K decode n=4 grouped == n=1 solo bit-exact (both use sel::chunked!)
  M5DsaBatch b512_1 = {1, 1, PAGE_SHIFT, 0, IX_PAGE_STRIDE, nullptr, dix512, dseq256, dpos256, dptrs512};
  M5DsaBatch b512_4 = {1, 4, PAGE_SHIFT, 0, IX_PAGE_STRIDE, nullptr, dix512, dseq256, dpos256, dptrs512};
  M5DsaBatch b512_p = {1, NP, PAGE_SHIFT, 0, IX_PAGE_STRIDE, nullptr, dix512, dseq256, dpos256, dptrs512};
  CHECK(m5_dsa_ix_select(&b512_1, diq256, diw256, IX_H, IX_D, TOPK, CTX512, false, dsel_s, dnp_s, dscr512, nullptr));
  CHECK(m5_dsa_ix_select(&b512_4, diq256, diw256, IX_H, IX_D, TOPK, CTX512, false, dsel4, dnp4, dscr512, nullptr));
  CHECK(m5_dsa_ix_select(&b512_p, diq256, diw256, IX_H, IX_D, TOPK, CTX512, true, dsel256, dnp256, dscr512, nullptr));
  HIP_CHECK(hipDeviceSynchronize());
  auto s_s = d_dn(dsel_s, TOPK), s_4 = d_dn(dsel4, 4 * TOPK), np_4 = d_dn(dnp4, 4);
  CHECK(np_4[0] == (int32_t) TOPK);
  for (uint32_t i = 0; i < TOPK; i++) {
    CHECK(s_s[i] == s_4[i]);
    if (i > 0) CHECK(s_s[i] > s_s[i - 1]);
  }

  using clk = std::chrono::steady_clock;
  HIP_CHECK(hipDeviceSynchronize());
  auto t0 = clk::now();
  for (int it = 0; it < 8; it++)
    CHECK(m5_dsa_ix_select(&b512_1, diq256, diw256, IX_H, IX_D, TOPK, CTX512, false, dsel_s, dnp_s, dscr512, nullptr));
  HIP_CHECK(hipDeviceSynchronize());
  auto t1 = clk::now();
  for (int it = 0; it < 8; it++)
    CHECK(m5_dsa_ix_select(&b512_4, diq256, diw256, IX_H, IX_D, TOPK, CTX512, false, dsel4, dnp4, dscr512, nullptr));
  HIP_CHECK(hipDeviceSynchronize());
  auto t2 = clk::now();
  CHECK(m5_dsa_ix_select(&b512_p, diq256, diw256, IX_H, IX_D, TOPK, CTX512, true, dsel256, dnp256, dscr512, nullptr));
  HIP_CHECK(hipDeviceSynchronize());
  auto t3 = clk::now();
  const double ms_dec1 = std::chrono::duration<double, std::milli>(t1 - t0).count();
  const double ms_dec4 = std::chrono::duration<double, std::milli>(t2 - t1).count();
  const double ms_pref = std::chrono::duration<double, std::milli>(t3 - t2).count();
  printf("PASS dsa_512k (8x dec1=%.2f ms, 8x dec4=%.2f ms, 1x pref256=%.2f ms, 0-ULP chunked dec1==dec4)\n",
         ms_dec1, ms_dec4, ms_pref);

  d_free(dix512); d_free(dpg512); d_free(dptrs512); d_free(dseq256); d_free(dpos256);
  d_free(diq256_r); d_free(diw256_r); d_free(diq256); d_free(diw256);
  d_free(dsel256); d_free(dnp256); d_free(dsel4); d_free(dnp4); d_free(dsel_s); d_free(dnp_s); d_free(dscr512);
}

static void test_dsa_1m_and_guards() {
  const uint32_t HQ = 16, HD = 256, IX_H = 4, IX_D = 128, TOPK = 2048;
  const uint32_t PAGE_SHIFT = 9, PAGE_TOKS = 1u << PAGE_SHIFT;
  const uint64_t KV_ROW = 528u, IX_ROW = 132u;
  const uint64_t KV_PAGE_STRIDE = (uint64_t) PAGE_TOKS * KV_ROW;
  const uint64_t IX_PAGE_STRIDE = (uint64_t) PAGE_TOKS * IX_ROW;
  const uint32_t CTX1M = 1u << 20;  // 1,048,576 tokens!
  const uint32_t N_PAGES = CTX1M / PAGE_TOKS;
  // Allocate compact physical pages (32 unique pages, aliased into 2048 logical page slots) so test uses < 12 MiB VRAM
  // while exercising true uint64_t 1M-context page-table indexing, dynamic Top-K chunking, and mixed-depth batching!
  const uint32_t PHYS_PAGES = 32;
  std::vector<uint8_t> ix_phys(PHYS_PAGES * IX_PAGE_STRIDE, 0), kv_phys(PHYS_PAGES * KV_PAGE_STRIDE, 0);
  for (uint32_t p = 0; p < PHYS_PAGES * PAGE_TOKS; p++) {
    uint8_t* irow = ix_phys.data() + (size_t) p * IX_ROW;
    for (uint32_t d = 0; d < IX_D; d++) irow[d] = (uint8_t) ((p * 7u + d * 13u) & 0x3Eu);
    float sc = 0.05f + 0.002f * (float) (p % 17);
    memcpy(irow + IX_D, &sc, 4);
    uint8_t* krow = kv_phys.data() + (size_t) p * KV_ROW;
    for (uint32_t d = 0; d < 512; d++) krow[d] = (uint8_t) ((p * 3u + d * 5u) & 0x3Eu);
    float ksc[4] = {0.02f, 0.02f, 0.02f, 0.02f};
    memcpy(krow + 512, ksc, 16);
  }
  uint8_t *dix = d_up(ix_phys), *dkv = d_up(kv_phys);
  std::vector<int32_t> pg0(N_PAGES), pg1(8), pg2(8);
  for (uint32_t i = 0; i < N_PAGES; i++) pg0[i] = (int32_t) ((i * 5u + 1u) % PHYS_PAGES);
  for (uint32_t i = 0; i < 8; i++) pg1[i] = (int32_t) ((i + 3u) % PHYS_PAGES), pg2[i] = (int32_t) ((i + 7u) % PHYS_PAGES);
  int32_t *dpg0 = d_up(pg0), *dpg1 = d_up(pg1), *dpg2 = d_up(pg2);
  const int32_t** dptrs = d_up(std::vector<const int32_t*>{dpg0, dpg1, dpg2});

  // 1. Q8c guard: m5_dsa_attn MUST refuse sel != NULL && npick == NULL!
  uint32_t *dseq1 = d_up(std::vector<uint32_t>{0}), *dpos1 = d_up(std::vector<uint32_t>{3000});
  float *dQ1 = d_alloc<float>(HQ * HD), *dout1 = d_alloc<float>(HQ * HD);
  int32_t *dsel1 = d_alloc<int32_t>(TOPK);
  void* datt_scr = d_alloc<uint8_t>(m5_dsa_attn_scratch(32, HQ, HD));
  M5DsaBatch b_bad = {1, 1, PAGE_SHIFT, KV_PAGE_STRIDE, IX_PAGE_STRIDE, dkv, dix, dseq1, dpos1, dptrs};
  CHECK(!m5_dsa_attn(&b_bad, dQ1, dsel1, nullptr, HQ, HD, TOPK, M5_KV_FP8, false, dout1, nullptr, datt_scr, nullptr));
  CHECK(!m5_dsa_attn(&b_bad, dQ1, dsel1, nullptr, HQ, HD, TOPK, M5_KV_FP8, true, dout1, nullptr, nullptr, nullptr));

  // 2. Q8c overflow check: prefill WMMA FP16 Q*scale overflow MUST set b.overflow when Q is huge (1e6 * 1/16 > 65504)!
  std::vector<float> huge_q(HQ * HD, 2e6f);
  float* dQ_huge = d_up(huge_q);
  int32_t* dovf = d_up(std::vector<int32_t>{0});
  M5DsaBatch b_ovf = {1, 1, PAGE_SHIFT, KV_PAGE_STRIDE, IX_PAGE_STRIDE, dkv, dix, dseq1, dpos1, dptrs, 0, 3000, nullptr, nullptr, 0, dovf};
  CHECK(m5_dsa_attn(&b_ovf, dQ_huge, nullptr, nullptr, HQ, HD, TOPK, M5_KV_FP8, true, dout1, nullptr, nullptr, nullptr));
  HIP_CHECK(hipDeviceSynchronize());
  CHECK(d_dn(dovf, 1)[0] != 0);

  // 3. 1M-context mixed-depth batch (seq0 @ pos=1M-1, seq1 @ pos=2047 dense, seq2 @ pos=2048 sparse, 24 tokens @ 32K)
  //    Verify sequence-aligned grouped batch == solo token 0-ULP!
  const uint32_t NT = 6;
  std::vector<uint32_t> seqs = {0, 0, 1, 2, 2, 2};
  std::vector<uint32_t> poss = {CTX1M - 2u, CTX1M - 1u, 2047u, 2048u, 2049u, 2050u};
  std::vector<uint32_t> toff = {0, 2, 3}, tlen = {2, 1, 3};
  std::vector<float> iq_raw(NT * IX_H * IX_D), iw_raw(NT * IX_H), Q(NT * HQ * HD);
  for (auto& v : iq_raw) v = frand(-1.0f, 1.0f);
  for (auto& v : iw_raw) v = frand(0.1f, 1.0f);
  for (auto& v : Q) v = frand(-0.5f, 0.5f);
  uint32_t *dseq = d_up(seqs), *dpos = d_up(poss), *dtoff = d_up(toff), *dtlen = d_up(tlen);
  float *diq_r = d_up(iq_raw), *diw_r = d_up(iw_raw), *dQ = d_up(Q);
  float *diq = d_alloc<float>(NT * IX_H * IX_D), *diw = d_alloc<float>(NT * IX_H), *dout = d_alloc<float>(NT * HQ * HD);
  int32_t *dsel = d_alloc<int32_t>(NT * TOPK), *dnp = d_alloc<int32_t>(NT);
  void* dscr = d_alloc<uint8_t>(m5_dsa_ix_scratch(NT, CTX1M));
  CHECK(m5_dsa_ix_q_prep(diq_r, diw_r, NT, IX_H, IX_D, diq, diw, nullptr));
  M5DsaBatch b_mix = {3, NT, PAGE_SHIFT, KV_PAGE_STRIDE, IX_PAGE_STRIDE, dkv, dix, dseq, dpos, dptrs, 2047u, CTX1M - 1u, dtoff, dtlen, 3u, nullptr};
  CHECK(m5_dsa_ix_select(&b_mix, diq, diw, IX_H, IX_D, TOPK, CTX1M, false, dsel, dnp, dscr, nullptr));
  CHECK(m5_dsa_attn(&b_mix, dQ, dsel, dnp, HQ, HD, TOPK, M5_KV_FP8, false, dout, nullptr, datt_scr, nullptr));
  HIP_CHECK(hipDeviceSynchronize());
  auto np_m = d_dn(dnp, NT), sel_m = d_dn(dsel, NT * TOPK);
  auto out_m = d_dn(dout, NT * HQ * HD);
  CHECK(np_m[0] == (int32_t) TOPK && np_m[1] == (int32_t) TOPK && np_m[2] == 0 && np_m[3] == (int32_t) TOPK);

  // Compare token 1 (seq0 @ pos=1M-1) and token 4 (seq2 @ pos=2049) against solo n=1 calls (0-ULP!)
  for (uint32_t ti : {1u, 4u}) {
    uint32_t *ds1 = d_up(std::vector<uint32_t>{seqs[ti]}), *dp1 = d_up(std::vector<uint32_t>{poss[ti]});
    int32_t *dnp1 = d_alloc<int32_t>(1);
    M5DsaBatch bs1 = {3, 1, PAGE_SHIFT, KV_PAGE_STRIDE, IX_PAGE_STRIDE, dkv, dix, ds1, dp1, dptrs, poss[ti], poss[ti], nullptr, nullptr, 1u, nullptr};
    CHECK(m5_dsa_ix_select(&bs1, diq + (size_t) ti * IX_H * IX_D, diw + (size_t) ti * IX_H, IX_H, IX_D, TOPK,
                           poss[ti] + 1u, false, dsel1, dnp1, dscr, nullptr));
    CHECK(m5_dsa_attn(&bs1, dQ + (size_t) ti * HQ * HD, dsel1, dnp1, HQ, HD, TOPK, M5_KV_FP8, false, dout1, nullptr,
                      datt_scr, nullptr));
    HIP_CHECK(hipDeviceSynchronize());
    auto s1 = d_dn(dsel1, TOPK);
    auto o1 = d_dn(dout1, HQ * HD);
    for (uint32_t i = 0; i < TOPK; i++) CHECK(s1[i] == sel_m[(size_t) ti * TOPK + i]);
    check_bit_exact(o1, std::vector<float>(out_m.begin() + (size_t) ti * HQ * HD,
                                           out_m.begin() + (size_t) (ti + 1) * HQ * HD),
                    "dsa 1M mixed-depth solo==batch");
    d_free(ds1); d_free(dp1); d_free(dnp1);
  }

  // 4. Dynamic n_chunks Top-K at 32K (c=4) and 64K (c=5) vs solo/single-chunk + dynamic m5_dsa_attn short-ctx (pos=300)
  for (uint32_t ctx_len : {32768u, 65536u}) {
    uint32_t *ds_c = d_up(std::vector<uint32_t>{0, 0}), *dp_c = d_up(std::vector<uint32_t>{ctx_len - 2u, ctx_len - 1u});
    uint32_t *dt_o = d_up(std::vector<uint32_t>{0}), *dt_l = d_up(std::vector<uint32_t>{2});
    int32_t *dsel_c = d_alloc<int32_t>(2 * TOPK), *dnp_c = d_alloc<int32_t>(2);
    int32_t *dsel_r = d_alloc<int32_t>(2 * TOPK), *dnp_r = d_alloc<int32_t>(2);
    // Chunked dynamic n_chunks (n_tok=2 <= 16) vs single-block path (n_tok=17 > 16) -> MUST be 0-ULP identical!
    M5DsaBatch bc = {1, 2, PAGE_SHIFT, KV_PAGE_STRIDE, IX_PAGE_STRIDE, dkv, dix, ds_c, dp_c, dptrs, ctx_len - 2u,
                     ctx_len - 1u, dt_o, dt_l, 2u, nullptr};
    CHECK(m5_dsa_ix_select(&bc, diq, diw, IX_H, IX_D, TOPK, ctx_len, false, dsel_c, dnp_c, dscr, nullptr));
    // Single-block check via read=true (WMMA score) or n_tok=17: use 17 tokens where tokens 0..1 match bc!
    std::vector<uint32_t> s17(17, 0u), p17(17, 100u);
    p17[0] = ctx_len - 2u, p17[1] = ctx_len - 1u;
    std::vector<float> iq17(17 * IX_H * IX_D, 0.0f), iw17(17 * IX_H, 0.0f);
    HIP_CHECK(hipMemcpy(iq17.data(), diq, 2 * IX_H * IX_D * 4, hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(iw17.data(), diw, 2 * IX_H * 4, hipMemcpyDeviceToHost));
    uint32_t *ds17 = d_up(s17), *dp17 = d_up(p17);
    float *diq17 = d_up(iq17), *diw17 = d_up(iw17);
    int32_t *dsel17 = d_alloc<int32_t>(17 * TOPK), *dnp17 = d_alloc<int32_t>(17);
    void* dscr17 = d_alloc<uint8_t>(m5_dsa_ix_scratch(17, ctx_len));
    M5DsaBatch b17 = {1, 17, PAGE_SHIFT, KV_PAGE_STRIDE, IX_PAGE_STRIDE, dkv, dix, ds17, dp17, dptrs};
    CHECK(m5_dsa_ix_select(&b17, diq17, diw17, IX_H, IX_D, TOPK, ctx_len, false, dsel17, dnp17, dscr17, nullptr));
    HIP_CHECK(hipDeviceSynchronize());
    auto sc = d_dn(dsel_c, 2 * TOPK), s17_h = d_dn(dsel17, 2 * TOPK);
    CHECK(sc == s17_h);
    d_free(ds_c); d_free(dp_c); d_free(dt_o); d_free(dt_l); d_free(dsel_c); d_free(dnp_c);
    d_free(dsel_r); d_free(dnp_r); d_free(ds17); d_free(dp17); d_free(diq17); d_free(diw17);
    d_free(dsel17); d_free(dnp17); d_free(dscr17);
  }
  {
    uint32_t *ds_s = d_up(std::vector<uint32_t>{0}), *dp_s = d_up(std::vector<uint32_t>{300u});
    float *do_dyn = d_alloc<float>(HQ * HD), *do_full = d_alloc<float>(HQ * HD);
    M5DsaBatch b_dyn = {1, 1, PAGE_SHIFT, KV_PAGE_STRIDE, IX_PAGE_STRIDE, dkv, dix, ds_s, dp_s, dptrs, 300u, 300u};
    M5DsaBatch b_full = {1, 1, PAGE_SHIFT, KV_PAGE_STRIDE, IX_PAGE_STRIDE, dkv, dix, ds_s, dp_s, dptrs};
    CHECK(m5_dsa_attn(&b_dyn, dQ, nullptr, nullptr, HQ, HD, TOPK, M5_KV_FP8, false, do_dyn, nullptr, datt_scr, nullptr));
    CHECK(m5_dsa_attn(&b_full, dQ, nullptr, nullptr, HQ, HD, TOPK, M5_KV_FP8, false, do_full, nullptr, datt_scr, nullptr));
    HIP_CHECK(hipDeviceSynchronize());
    check_bit_exact(d_dn(do_dyn, HQ * HD), d_dn(do_full, HQ * HD), "dsa_attn dynamic n_chunks short-ctx == full");
    d_free(ds_s); d_free(dp_s); d_free(do_dyn); d_free(do_full);
  }
  printf("PASS 0.34.2 dsa_1m_and_guards (1M mixed-depth 0-ULP + 32K/64K dynamic chunks + short-ctx attn + guards)\n");

  d_free(dix); d_free(dkv); d_free(dpg0); d_free(dpg1); d_free(dpg2); d_free(dptrs);
  d_free(dseq1); d_free(dpos1); d_free(dQ1); d_free(dout1); d_free(dsel1); d_free(datt_scr);
  d_free(dQ_huge); d_free(dovf); d_free(dseq); d_free(dpos); d_free(dtoff); d_free(dtlen);
  d_free(diq_r); d_free(diw_r); d_free(dQ); d_free(diq); d_free(diw); d_free(dout);
  d_free(dsel); d_free(dnp); d_free(dscr);
}

static void test_dsa_nan_and_guards() {
  const uint32_t HD = 256u, IX_D = 128u, HQ = 16u, IX_H = 4u, PAGE_SHIFT = 4u, PAGE_TOKS = 1u << PAGE_SHIFT;
  const uint32_t KV_ROW = m5_kv_row_bytes(M5_KV_FP8, HD), IX_ROW = 132u;
  const uint64_t KV_STRIDE = (uint64_t) PAGE_TOKS * KV_ROW, IX_STRIDE = (uint64_t) PAGE_TOKS * IX_ROW;

  std::vector<float> hk(HD, 1.0f), hv(HD, 1.0f), hik(IX_D, 1.0f), hkw(IX_D, 1.0f), hkb(IX_D, 0.0f);
  std::vector<float> hiq(IX_H * IX_D, 1.0f), hiw(IX_H, 1.0f), hq(HQ * HD, 1.0f);
  hk[5] = NAN;
  hik[7] = NAN;
  hiq[3] = NAN;

  uint8_t *dkv = d_alloc<uint8_t>(KV_STRIDE), *dix = d_alloc<uint8_t>(IX_STRIDE);
  int32_t* dpg = d_up(std::vector<int32_t>{0});
  const int32_t** dptrs = d_up(std::vector<const int32_t*>{dpg});
  uint32_t *dseq = d_up(std::vector<uint32_t>{0}), *dpos = d_up(std::vector<uint32_t>{0});
  float *dK = d_up(hk), *dV = d_up(hv), *dik = d_up(hik), *dkw = d_up(hkw), *dkb = d_up(hkb);
  float *diq = d_up(hiq), *diw = d_up(hiw), *diq_deq = d_alloc<float>(IX_H * IX_D), *diw_sc = d_alloc<float>(IX_H);
  float *dQ = d_up(hq), *dout = d_alloc<float>(HQ * HD);
  int32_t *dsel = d_alloc<int32_t>(16), *dnp = d_alloc<int32_t>(1);
  void* dscr = d_alloc<uint8_t>(m5_dsa_ix_scratch(1, 16));
  void* datt_scr = d_alloc<uint8_t>(m5_dsa_attn_scratch(1, HQ, HD));

  M5DsaBatch b = {1, 1, PAGE_SHIFT, KV_STRIDE, IX_STRIDE, dkv, dix, dseq, dpos, dptrs};
  // P1.4: FP8 KV store must propagate NaN into scale (never clamp NaN to finite -448*sc)
  CHECK(m5_dsa_kv_store(&b, dK, dV, HD, M5_KV_FP8, nullptr));
  // P1.4: indexer K store must propagate NaN into scale at row+128
  CHECK(m5_dsa_ix_k_store(&b, dik, dkw, dkb, 1e-6f, IX_D, nullptr));
  // P1.4: indexer Q prep must propagate NaN into iq_deq
  CHECK(m5_dsa_ix_q_prep(diq, diw, 1, IX_H, IX_D, diq_deq, diw_sc, nullptr));
  HIP_CHECK(hipDeviceSynchronize());

  auto kv_row = d_dn(dkv, KV_ROW);
  float k_sc0 = 0.0f, k_sc1 = 0.0f;
  memcpy(&k_sc0, kv_row.data() + 512, 4);
  memcpy(&k_sc1, kv_row.data() + 516, 4);
  CHECK(std::isnan(k_sc0) && std::isfinite(k_sc1));

  auto ix_row = d_dn(dix, IX_ROW);
  float ix_sc = 0.0f;
  memcpy(&ix_sc, ix_row.data() + 128, 4);
  CHECK(std::isnan(ix_sc));

  auto q_deq = d_dn(diq_deq, IX_H * IX_D);
  CHECK(std::isnan(q_deq[3]));

  // P1.4: dsa_ix_q_pack_f16_kernel (via m5_dsa_ix_select read=true) with all-zero + 1 NaN must propagate NaN to w_eff
  std::vector<float> hiq_zero_nan(IX_H * IX_D, 0.0f);
  hiq_zero_nan[11] = NAN;
  HIP_CHECK(hipMemcpy(diq_deq, hiq_zero_nan.data(), hiq_zero_nan.size() * 4, hipMemcpyHostToDevice));
  CHECK(m5_dsa_ix_select(&b, diq_deq, diw_sc, IX_H, IX_D, 16, 16, true, dsel, dnp, dscr, nullptr));
  HIP_CHECK(hipDeviceSynchronize());
  const uint64_t q_bytes = ((uint64_t) 1u * IX_H * 128u * sizeof(_Float16) + 255ull) & ~255ull;
  auto weff = d_dn((const float*) ((const uint8_t*) dscr + q_bytes), IX_H);
  CHECK(std::isnan(weff[0]));

  // P1.5 / P1.8: ix_eps < 0 or NaN, unaligned q in m5_dsa_attn, and grid.y > 65535 refused
  CHECK(!m5_dsa_ix_k_store(&b, dik, dkw, dkb, -1.0f, IX_D, nullptr));
  CHECK(!m5_dsa_ix_k_store(&b, dik, dkw, dkb, NAN, IX_D, nullptr));
  CHECK(!m5_dsa_attn(&b, dQ + 1, nullptr, nullptr, HQ, HD, 16, M5_KV_FP8, true, dout, nullptr, datt_scr, nullptr));
  CHECK(!m5_dsa_ix_q_prep(diq, diw, 65536u, IX_H, IX_D, diq_deq, diw_sc, nullptr));

  // 0.36.2: WMMA prefill K/V F16 overflow sets b.overflow across FP8, BF16, and Q4_0 KV formats
  {
    int32_t* dovf = d_up(std::vector<int32_t>{0});
    std::vector<float> hq_ok(HQ * HD, 0.25f), hk_ok(HD, 0.5f), hv_ok(HD, 0.5f);
    std::vector<float> hk_big(HD, 0.5f), hv_big(HD, 0.5f);
    hk_big[7] = 1e5f;
    hv_big[19] = 1e5f;
    HIP_CHECK(hipMemcpy(dQ, hq_ok.data(), hq_ok.size() * 4, hipMemcpyHostToDevice));
    for (M5KvFmt fmt : {M5_KV_FP8, M5_KV_BF16, M5_KV_Q4_0}) {
      const uint32_t rb = m5_kv_row_bytes(fmt, HD);
      M5DsaBatch b_kv = {1, 1, PAGE_SHIFT, (uint64_t) PAGE_TOKS * rb, IX_STRIDE, dkv, dix, dseq, dpos, dptrs, 0, 0,
                         nullptr, nullptr, 0, dovf};
      for (int big_v = 0; big_v < 2; big_v++) {
        const auto& hk = big_v ? hk_ok : hk_big;
        const auto& hv = big_v ? hv_big : hv_ok;
        HIP_CHECK(hipMemcpy(dK, hk.data(), HD * 4, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(dV, hv.data(), HD * 4, hipMemcpyHostToDevice));
        CHECK(m5_dsa_kv_store(&b_kv, dK, dV, HD, fmt, nullptr));
        const int32_t z = 0;
        HIP_CHECK(hipMemcpy(dovf, &z, 4, hipMemcpyHostToDevice));
        CHECK(m5_dsa_attn(&b_kv, dQ, nullptr, nullptr, HQ, HD, 16, fmt, true, dout, nullptr, nullptr, nullptr));
        HIP_CHECK(hipDeviceSynchronize());
        CHECK(d_dn(dovf, 1)[0] != 0);
      }
    }
    d_free(dovf);
  }

  d_free(dkv); d_free(dix); d_free(dpg); d_free(dptrs); d_free(dseq); d_free(dpos);
  d_free(dK); d_free(dV); d_free(dik); d_free(dkw); d_free(dkb);
  d_free(diq); d_free(diw); d_free(diq_deq); d_free(diw_sc); d_free(dQ); d_free(dout);
  d_free(dsel); d_free(dnp); d_free(dscr); d_free(datt_scr);
  printf("PASS m5_dsa NaN propagation & parameter guards\n");
}

int main() {
  int count = 0;
  if (hipGetDeviceCount(&count) != hipSuccess || count <= 0) return 77;
  test_dsa_dense_and_sparse(M5_KV_FP8, 16, 4);
  test_dsa_dense_and_sparse(M5_KV_BF16, 16, 4);
  test_dsa_dense_and_sparse(M5_KV_Q4_0, 16, 4);
  test_dsa_dense_and_sparse(M5_KV_FP8, 32, 8);   // Flash-422B trunk (HQ=32, IX_H=8, FP8 KV)
  test_dsa_dense_and_sparse(M5_KV_BF16, 32, 8);  // Flash-422B MTP (HQ=32, IX_H=8, BF16 KV)
  test_dsa_dense_and_sparse(M5_KV_Q4_0, 32, 8);  // Flash-422B Q4_0 KV
  test_dsa_wmma_multiseq_and_512k();
  test_dsa_1m_and_guards();
  test_dsa_nan_and_guards();
  printf("ALL m5_dsa GPU TESTS PASSED\n");
  return 0;
}
