// Multi-GPU 2-stage pipeline parity & lifecycle test (M5 causal micro-batch pipelined prefill + decode + rollback):
// skips cleanly with exit 77 when fewer than 2 GPUs are visible (e.g. CUDA_VISIBLE_DEVICES=0).
// On >= 2 GPUs, builds a self-contained 4-layer synthetic Mistral 5 GGUF (GDP+Dense, DSA+MoE on both stages),
// verifies 0-ULP bit-exact parity of 2-GPU pipelined prefill (n=2048 single-seq and 1100+948 cross-boundary multi-seq),
// subsequent graphed decode, and GDP ring-buffer rollback against single-GPU execution, plus 0 leaked ledger bytes.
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
#include "osmos/m5/forward.h"
#include "osmos/m5/weights.h"
#include "osmos/mem/ledger_hip.h"
#include "osmos/model/gguf.h"
#include "osmos/model/qtype.h"
}

#define CHECK(c)                                                                 \
  do {                                                                           \
    if (!(c)) {                                                                  \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c);          \
      std::_Exit(1);                                                             \
    }                                                                            \
  } while (0)

namespace {

struct GgufBuf {
  std::vector<uint8_t> b;
  void put(const void* p, size_t n) {
    const size_t off = b.size();
    b.resize(off + n);
    std::memcpy(b.data() + off, p, n);
  }
  void u32(uint32_t v) { put(&v, 4); }
  void u64(uint64_t v) { put(&v, 8); }
  void str(const char* s) {
    const size_t n = std::strlen(s);
    u64(n);
    put(s, n);
  }
  void pad(size_t align) {
    while (b.size() % align) b.push_back(0);
  }
  void kv_str(const char* k, const char* v) { str(k), u32(GGUF_STRING), str(v); }
  void kv_u32(const char* k, uint32_t v) { str(k), u32(GGUF_UINT32), u32(v); }
  void kv_f32(const char* k, float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, 4);
    str(k), u32(GGUF_FLOAT32), u32(u);
  }
  void kv_bool(const char* k, bool v) {
    uint8_t x = v ? 1u : 0u;
    str(k), u32(GGUF_BOOL), put(&x, 1);
  }
};

struct TensorSpec {
  std::string name;
  uint32_t type;
  uint32_t n_dims;
  uint64_t dims[4];
  uint64_t bytes;
};

static uint32_t next_rng(uint32_t& s) {
  s = s * 1664525u + 1013904223u;
  return s;
}

static float rng_f(uint32_t& s, float amp) {
  return (((float) (next_rng(s) >> 8) / 8388608.0f) - 1.0f) * amp;
}

static uint16_t f32_to_bf16(float f) {
  uint32_t u = 0;
  std::memcpy(&u, &f, 4);
  return (uint16_t) (u >> 16);
}

static void fill_tensor(uint8_t* dst, const TensorSpec& ts, uint32_t& seed) {
  if (ts.type == QTYPE_F32) {
    const size_t n = ts.bytes / 4;
    float* p = (float*) dst;
    const bool is_norm = ts.name.find("norm") != std::string::npos && ts.name.find("bias") == std::string::npos;
    for (size_t i = 0; i < n; i++) p[i] = is_norm ? (1.0f + rng_f(seed, 0.05f)) : rng_f(seed, 0.1f);
  } else if (ts.type == QTYPE_BF16) {
    const size_t n = ts.bytes / 2;
    uint16_t* p = (uint16_t*) dst;
    const float amp = ts.name == "token_embd.weight" ? 0.25f : 0.04f;
    for (size_t i = 0; i < n; i++) p[i] = f32_to_bf16(rng_f(seed, amp));
  } else if (ts.type == QTYPE_MXFP4) {
    // 17 bytes per 32-element block: byte 0 = E8M0 exponent (121 -> 2^-6 = 0.015625), bytes 1..16 = FP4 nibbles
    const size_t nb = ts.bytes / 17;
    for (size_t i = 0; i < nb; i++) {
      uint8_t* blk = dst + i * 17;
      blk[0] = 121u;
      for (size_t j = 1; j < 17; j++) blk[j] = (uint8_t) (next_rng(seed) >> 24);
    }
  } else {
    CHECK(false);
  }
}

static std::string write_synthetic_m5(const std::string& dir) {
  constexpr uint64_t D = 256, V = 256, S = 3, FF = 256;
  constexpr uint64_t HQ = M5_KERNEL_HEADS, HD = M5_KERNEL_HEAD_DIM;
  constexpr uint64_t IXH = 4, IXD = M5_KERNEL_IX_DIM;
  constexpr uint64_t GH = 4, GK = M5_KERNEL_GDP_K, GV = M5_KERNEL_GDP_V, GP = 3, GCONV = 4;
  constexpr uint64_t DCONV = GH * GK + GH * GP * GK + GH * GP * GV;
  constexpr uint64_t E = 8, K = 2, LAT = 256, FFE = 256;

  GgufBuf kvs;
  uint64_t nk = 0;
  kvs.kv_str("general.architecture", "mistral5"), nk++;
  kvs.kv_u32("mistral5.block_count", 4), nk++;
  kvs.kv_u32("mistral5.embedding_length", (uint32_t) D), nk++;
  kvs.kv_u32("mistral5.context_length", 4096), nk++;
  kvs.kv_u32("mistral5.vocab_size", (uint32_t) V), nk++;
  kvs.kv_f32("mistral5.attention.layer_norm_rms_epsilon", 1e-5f), nk++;
  kvs.kv_str("mistral5.block_mixer", "M*M*"), nk++;
  kvs.kv_str("mistral5.block_ffn", "-E-E"), nk++;
  kvs.kv_u32("mistral5.wide_residual.streams", (uint32_t) S), nk++;
  kvs.kv_f32("mistral5.wide_residual.max_forget", 0.5f), nk++;
  kvs.kv_u32("mistral5.attention.head_count", (uint32_t) HQ), nk++;
  kvs.kv_u32("mistral5.attention.head_count_kv", 1), nk++;
  kvs.kv_u32("mistral5.attention.key_length", (uint32_t) HD), nk++;
  kvs.kv_u32("mistral5.attention.value_length", (uint32_t) HD), nk++;
  kvs.kv_u32("mistral5.dsa.topk", 256), nk++;
  kvs.kv_u32("mistral5.dsa.head_count", (uint32_t) IXH), nk++;
  kvs.kv_u32("mistral5.dsa.head_dim", (uint32_t) IXD), nk++;
  kvs.kv_f32("mistral5.dsa.norm_eps", 1e-5f), nk++;
  kvs.kv_bool("mistral5.dsa.fp8_kv_cache", true), nk++;
  kvs.kv_u32("mistral5.gdp.qk_head_count", (uint32_t) GH), nk++;
  kvs.kv_u32("mistral5.gdp.v_head_count", (uint32_t) GH), nk++;
  kvs.kv_u32("mistral5.gdp.qk_head_dim", (uint32_t) GK), nk++;
  kvs.kv_u32("mistral5.gdp.v_head_dim", (uint32_t) GV), nk++;
  kvs.kv_u32("mistral5.gdp.conv_kernel", (uint32_t) GCONV), nk++;
  kvs.kv_u32("mistral5.gdp.num_householder", (uint32_t) GP), nk++;
  kvs.kv_u32("mistral5.feed_forward_length", (uint32_t) FF), nk++;
  kvs.kv_f32("mistral5.ffn.clamp_scale", 2.0f), nk++;
  kvs.kv_u32("mistral5.expert_count", (uint32_t) E), nk++;
  kvs.kv_u32("mistral5.expert_used_count", (uint32_t) K), nk++;
  kvs.kv_u32("mistral5.expert_feed_forward_length", (uint32_t) FFE), nk++;
  kvs.kv_u32("mistral5.expert_shared_count", 1), nk++;
  kvs.kv_u32("mistral5.expert_latent_dim", (uint32_t) LAT), nk++;
  kvs.kv_f32("mistral5.expert_weights_scale", 1.0f), nk++;
  kvs.kv_u32("mistral5.mtp.layer_count", 0), nk++;
  kvs.kv_u32("mistral5.mtp.depth", 0), nk++;
  kvs.kv_bool("mistral5.mtp.dsa.fp8_kv_cache", false), nk++;

  std::vector<TensorSpec> ts;
  auto add = [&](const std::string& name, uint32_t ty, uint32_t nd, uint64_t d0, uint64_t d1 = 0, uint64_t d2 = 0) {
    const uint64_t n = d0 * (nd > 1 ? d1 : 1) * (nd > 2 ? d2 : 1);
    ts.push_back(TensorSpec{name, ty, nd, {d0, d1, d2, 0}, gguf_bytes(ty, n)});
  };

  add("token_embd.weight", QTYPE_BF16, 2, D, V);
  add("output_norm.weight", QTYPE_F32, 1, D);
  add("output_res_read", QTYPE_F32, 1, S);
  add("output.weight", QTYPE_BF16, 2, D, V);

  for (int l = 0; l < 4; l++) {
    const std::string p = "blk." + std::to_string(l) + ".";
    add(p + "attn_norm.weight", QTYPE_F32, 1, D);
    add(p + "attn_res_read", QTYPE_F32, 1, S);
    add(p + "attn_res_write", QTYPE_F32, 1, S);
    add(p + "attn_res_ret", QTYPE_F32, 1, S);
    if ((l & 1) == 0) {
      add(p + "gdp_qkv.weight", QTYPE_BF16, 2, D, DCONV);
      add(p + "gdp_qkv_conv.weight", QTYPE_BF16, 2, GCONV, DCONV);
      add(p + "gdp_o_gate.weight", QTYPE_BF16, 2, D, GH * GV);
      add(p + "gdp_decay.weight", QTYPE_BF16, 2, D, GH);
      add(p + "gdp_beta.weight", QTYPE_BF16, 2, D, GH * GP);
      add(p + "gdp_a_log", QTYPE_F32, 1, GH);
      add(p + "gdp_dt_bias", QTYPE_F32, 1, GH);
      add(p + "gdp_o_norm.weight", QTYPE_F32, 1, GH * GV);
      add(p + "gdp_out.weight", QTYPE_BF16, 2, GH * GV, D);
      add(p + "ffn_norm.weight", QTYPE_F32, 1, D);
      add(p + "ffn_res_read", QTYPE_F32, 1, S);
      add(p + "ffn_res_write", QTYPE_F32, 1, S);
      add(p + "ffn_res_ret", QTYPE_F32, 1, S);
      add(p + "ffn_up.weight", QTYPE_BF16, 2, D, FF);
      add(p + "ffn_down.weight", QTYPE_BF16, 2, FF, D);
    } else {
      add(p + "attn_q.weight", QTYPE_BF16, 2, D, HQ * HD);
      add(p + "attn_k.weight", QTYPE_BF16, 2, D, HD);
      add(p + "attn_v.weight", QTYPE_BF16, 2, D, HD);
      add(p + "attn_output.weight", QTYPE_BF16, 2, HQ * HD, D);
      add(p + "idx_q_norm.weight", QTYPE_F32, 1, D);
      add(p + "idx_q_norm.bias", QTYPE_F32, 1, D);
      add(p + "idx_q.weight", QTYPE_BF16, 2, D, IXH * IXD);
      add(p + "idx_k.weight", QTYPE_BF16, 2, D, IXD);
      add(p + "idx_k_norm.weight", QTYPE_F32, 1, IXD);
      add(p + "idx_k_norm.bias", QTYPE_F32, 1, IXD);
      add(p + "idx_w.weight", QTYPE_BF16, 2, D, IXH);
      add(p + "ffn_norm.weight", QTYPE_F32, 1, D);
      add(p + "ffn_res_read", QTYPE_F32, 1, S);
      add(p + "ffn_res_write", QTYPE_F32, 1, S);
      add(p + "ffn_res_ret", QTYPE_F32, 1, S);
      add(p + "sc_moe_res_read", QTYPE_F32, 1, S);
      add(p + "sc_moe_norm.weight", QTYPE_F32, 1, D);
      add(p + "ffn_gate_inp.weight", QTYPE_BF16, 2, D, E);
      add(p + "exp_probs_b.bias", QTYPE_F32, 1, E);
      add(p + "ffn_lat_down.weight", QTYPE_BF16, 2, D, LAT);
      add(p + "ffn_lat_norm.weight", QTYPE_F32, 1, LAT);
      add(p + "ffn_lat_up.weight", QTYPE_BF16, 2, LAT, D);
      add(p + "ffn_up_exps.weight", QTYPE_MXFP4, 3, LAT, FFE, E);
      add(p + "ffn_down_exps.weight", QTYPE_MXFP4, 3, FFE, LAT, E);
      add(p + "ffn_up_shexp.weight", QTYPE_BF16, 2, D, FFE);
      add(p + "ffn_down_shexp.weight", QTYPE_BF16, 2, FFE, D);
    }
  }

  GgufBuf out;
  out.u32(0x46554747u);
  out.u32(3);
  out.u64(ts.size());
  out.u64(nk);
  out.put(kvs.b.data(), kvs.b.size());

  uint64_t off = 0;
  for (const auto& t : ts) {
    out.str(t.name.c_str());
    out.u32(t.n_dims);
    for (uint32_t d = 0; d < t.n_dims; d++) out.u64(t.dims[d]);
    out.u32(t.type);
    out.u64(off);
    off = (off + t.bytes + 31ull) & ~31ull;
  }
  out.pad(32);

  const size_t data_base = out.b.size();
  out.b.resize(data_base + off, 0);
  uint32_t seed = 0x3520BEEFu;
  uint64_t cur = 0;
  for (const auto& t : ts) {
    fill_tensor(out.b.data() + data_base + cur, t, seed);
    cur = (cur + t.bytes + 31ull) & ~31ull;
  }

  const std::string path = dir + "/m5_mgpu.gguf";
  FILE* fp = std::fopen(path.c_str(), "wb");
  CHECK(fp != nullptr);
  CHECK(std::fwrite(out.b.data(), 1, out.b.size(), fp) == out.b.size());
  CHECK(std::fclose(fp) == 0);
  return path;
}

static void check_logits_exact(const char* tag, const float* a, const float* b, uint32_t n) {
  CHECK(a && b);
  bool any_nonzero = false;
  for (uint32_t i = 0; i < n; i++) {
    CHECK(std::isfinite(a[i]) && std::isfinite(b[i]));
    if (a[i] != 0.0f) any_nonzero = true;
    uint32_t ua = 0, ub = 0;
    std::memcpy(&ua, &a[i], 4);
    std::memcpy(&ub, &b[i], 4);
    if (ua != ub) {
      std::fprintf(stderr, "FAIL %s: logit[%u] mismatch: 1-GPU=%.8g (0x%08x) vs 2-GPU=%.8g (0x%08x)\n", tag, i, a[i],
                   ua, b[i], ub);
      std::_Exit(1);
    }
  }
  CHECK(any_nonzero);
}

}  // namespace

int main() {
  int ng = 0;
  if (hipGetDeviceCount(&ng) != hipSuccess || ng < 2) {
    std::printf("[test_mgpu_pipe_gpu] skipped (%d GPUs visible, need >= 2)\n", ng);
    return 77;
  }

  std::printf("[test_mgpu_pipe_gpu] start (%d GPUs)\n", ng);
  char tmpl[] = "/tmp/osmos_mgpu_XXXXXX";
  CHECK(mkdtemp(tmpl) != nullptr);
  const std::string dir(tmpl);
  const std::string gguf_path = write_synthetic_m5(dir);

  char err[OSMOS_ERR] = "";
  Gguf* g = gguf_create(gguf_path.c_str(), err);
  CHECK(g != nullptr);
  M5Weights* w = m5_weights_create(g, err);
  if (!w) {
    std::fprintf(stderr, "m5_weights_create failed: %s\n", err);
    std::_Exit(1);
  }
  const uint32_t V = (uint32_t) w->geo.n_vocab;

  OsmosLedger* l1 = ledger_create(0, err);
  OsmosLedger* l2 = ledger_create(0, err);
  CHECK(l1 && l2);

  M5Options o1 = {};
  o1.max_ctx = 4096;
  o1.max_tokens = 2048;
  o1.logit_rows = 4;
  o1.lanes = 4;
  o1.ledger = l1;
  o1.n_devices = 1;
  o1.devices[0] = 0;

  M5Options o2 = o1;
  o2.ledger = l2;
  o2.n_devices = 2;
  o2.devices[0] = 0;
  o2.devices[1] = 1;

  M5Forward* f1 = m5_forward_create_with(w, &o1, err);
  if (!f1) {
    std::fprintf(stderr, "m5_forward_create_with(1-GPU) failed: %s\n", err);
    std::_Exit(1);
  }
  M5Forward* f2 = m5_forward_create_with(w, &o2, err);
  if (!f2) {
    std::fprintf(stderr, "m5_forward_create_with(2-GPU) failed: %s\n", err);
    std::_Exit(1);
  }

  // Test 1: Single-sequence 2048-token pipelined prefill -> graphed decode -> rollback -> re-decode
  {
    M5Seq* s1 = m5_seq_create(f1, err);
    M5Seq* s2 = m5_seq_create(f2, err);
    CHECK(s1 && s2);

    constexpr uint32_t kN = 2048;
    std::vector<int32_t> toks(kN);
    std::vector<uint8_t> keep(kN, 0);
    for (uint32_t i = 0; i < kN; i++) toks[i] = (int32_t) ((i * 37u + 11u) % V);
    keep[kN - 1] = 1;
    uint32_t len = kN;
    CHECK(m5_step(f1, &s1, &len, 1, toks.data(), (const bool*) keep.data(), err));
    CHECK(m5_step(f2, &s2, &len, 1, toks.data(), (const bool*) keep.data(), err));
    check_logits_exact("single_seq_2048_piped_prefill", m5_logits(f1, kN - 1), m5_logits(f2, kN - 1), V);

    // 4 consecutive decode steps (CUDA Graphs on both stages + GDP ring continuity)
    int32_t next_tok = 7;
    const bool keep1 = true;
    uint32_t len1 = 1;
    for (int d = 0; d < 4; d++) {
      CHECK(m5_step(f1, &s1, &len1, 1, &next_tok, &keep1, err));
      CHECK(m5_step(f2, &s2, &len1, 1, &next_tok, &keep1, err));
      check_logits_exact("single_seq_post_pipe_decode", m5_logits(f1, 0), m5_logits(f2, 0), V);
      next_tok = (next_tok * 13 + 5) % (int32_t) V;
    }

    // Rollback 2 tokens & re-decode 2 steps
    CHECK(m5_seq_rollback(s1, 2));
    CHECK(m5_seq_rollback(s2, 2));
    for (int d = 0; d < 2; d++) {
      int32_t rtok = (42 + d * 19) % (int32_t) V;
      CHECK(m5_step(f1, &s1, &len1, 1, &rtok, &keep1, err));
      CHECK(m5_step(f2, &s2, &len1, 1, &rtok, &keep1, err));
      check_logits_exact("single_seq_post_rollback_decode", m5_logits(f1, 0), m5_logits(f2, 0), V);
    }

    m5_seq_destroy(s1);
    m5_seq_destroy(s2);
    std::printf("  single-seq 2048 piped prefill + decode + rollback: 0-ULP ok\n");
  }

  // Test 2: Multi-sequence pipelined prefill crossing chunk boundary (1100 + 948 = 2048) + batched decode
  {
    M5Seq* s1[2] = {m5_seq_create(f1, err), m5_seq_create(f1, err)};
    M5Seq* s2[2] = {m5_seq_create(f2, err), m5_seq_create(f2, err)};
    CHECK(s1[0] && s1[1] && s2[0] && s2[1]);

    const uint32_t lens[2] = {1100, 948};
    constexpr uint32_t kN = 2048;
    std::vector<int32_t> toks(kN);
    std::vector<uint8_t> keep(kN, 0);
    for (uint32_t i = 0; i < kN; i++) toks[i] = (int32_t) ((i * 53u + 3u) % V);
    keep[lens[0] - 1] = 1;
    keep[kN - 1] = 1;
    CHECK(m5_step(f1, s1, lens, 2, toks.data(), (const bool*) keep.data(), err));
    CHECK(m5_step(f2, s2, lens, 2, toks.data(), (const bool*) keep.data(), err));
    check_logits_exact("multi_seq_A_piped_prefill", m5_logits(f1, lens[0] - 1), m5_logits(f2, lens[0] - 1), V);
    check_logits_exact("multi_seq_B_piped_prefill", m5_logits(f1, kN - 1), m5_logits(f2, kN - 1), V);

    const uint32_t dlens[2] = {1, 1};
    const int32_t dtoks[2] = {19, 83};
    const bool dkeep[2] = {true, true};
    CHECK(m5_step(f1, s1, dlens, 2, dtoks, dkeep, err));
    CHECK(m5_step(f2, s2, dlens, 2, dtoks, dkeep, err));
    check_logits_exact("multi_seq_A_post_pipe_decode", m5_logits(f1, 0), m5_logits(f2, 0), V);
    check_logits_exact("multi_seq_B_post_pipe_decode", m5_logits(f1, 1), m5_logits(f2, 1), V);

    m5_seq_destroy(s1[0]), m5_seq_destroy(s1[1]);
    m5_seq_destroy(s2[0]), m5_seq_destroy(s2[1]);
    std::printf("  multi-seq (1100+948) cross-boundary piped prefill + batched decode: 0-ULP ok\n");
  }

  m5_forward_destroy(f1);
  m5_forward_destroy(f2);
  CHECK(ledger_vram_taken(l1) == 0 && ledger_ram_taken(l1) == 0);
  CHECK(ledger_vram_taken(l2) == 0 && ledger_ram_taken(l2) == 0);
  ledger_destroy(l1);
  ledger_destroy(l2);
  m5_weights_destroy(w);
  gguf_destroy(g);
  (void) unlink(gguf_path.c_str());
  (void) rmdir(dir.c_str());
  std::printf("  lifecycle + OsmosLedger zero-leak check: ok\n");
  std::printf("[test_mgpu_pipe_gpu] ok\n");
  return 0;
}
