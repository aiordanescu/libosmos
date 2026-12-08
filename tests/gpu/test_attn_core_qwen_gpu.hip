// the attention core on Qwen3.8-Flash-Next's attention (docs/attention-core.md, C1): its bits change once, so the core
// is held to exact math - an F64 attention on the host over the same Q8_0 cache values - and its error may be no
// larger than q4x_attn's (today's) on any case; then its bits a token's own (all picked == dense, a prompt in one
// step == three, a decode == its prompt row), and what it refuses
#include "attn_core_test.h"

extern "C" {
#include "osmos/gpu/attn_core.h"
#include "osmos/gpu/q4x_ops.h"
}

// Qwen's: 24 heads over 2 KV heads (12 a KV head), heads of 256, QSA's blocks of 4
constexpr uint32_t H = 24, KV = 2, D = 256, kRatio = 4;
constexpr float kScale = 0.0625f;  // 256^-0.5

static float h2f(uint16_t h) { return (float) *(const _Float16*) &h; }

// a sequence: K cache rows (positions 0 ..), its last T tokens the step's (positions K - T ..), picks of at most
// `stride` blocks a token (all: every block)
struct Seq {
  uint32_t T, K, stride;
  bool all;
  std::vector<float> q, gate;
  std::vector<uint8_t> kc, vc;  // Q8_0 rows (q4x_kv_put's), host copies
  std::vector<int32_t> sel, npick;
  float *dq, *dg;
  void *dkc, *dvc;
  int32_t *dsel, *dnpick;
};

static Seq make(uint32_t T, uint32_t K, uint32_t stride, bool all) {
  Seq s{T, K, stride, all};
  s.q = rnd((size_t) T * H * D, 0.3f), s.gate = rnd((size_t) T * H * D, 1.0f);
  const std::vector<float> k = rnd((size_t) K * KV * D, 1.0f), v = rnd((size_t) K * KV * D, 1.0f);
  float *dk = up(k), *dv = up(v);
  const uint64_t row = q4x_kv_row_bytes(KV * D);
  s.dkc = dev<uint8_t>(K * row), s.dvc = dev<uint8_t>(K * row);
  HIP_OK(q4x_kv_put(dk, dv, K, KV * D, s.dkc, s.dvc, nullptr) ? hipSuccess : hipErrorUnknown);
  s.kc = down(s.dkc, K * row), s.vc = down(s.dvc, K * row);
  (void) hipFree(dk), (void) hipFree(dv);
  s.sel.assign((size_t) T * stride, 0), s.npick.assign(T, 0);
  for (uint32_t t = 0; t < T; t++) {  // a token's picks: every visible block, or `stride` of them (spread, ascending)
    const uint32_t p = K - T + t, nb = (p + 1) / kRatio;
    if (all || nb <= stride) {
      s.npick[t] = (int32_t) nb;
      continue;
    }
    std::vector<int32_t> pick;
    for (uint32_t b = 0; b < nb && pick.size() < stride; b++)
      if ((uint32_t) (uni() * nb) < stride) pick.push_back((int32_t) b);
    s.npick[t] = (int32_t) pick.size();
    std::copy(pick.begin(), pick.end(), s.sel.begin() + (size_t) t * stride);
  }
  s.dq = up(s.q), s.dg = up(s.gate);
  s.dsel = dev<int32_t>(s.sel.size()), s.dnpick = dev<int32_t>(T);
  HIP_OK(hipMemcpy(s.dsel, s.sel.data(), s.sel.size() * 4, hipMemcpyHostToDevice));
  HIP_OK(hipMemcpy(s.dnpick, s.npick.data(), T * 4, hipMemcpyHostToDevice));
  return s;
}

static void free_seq(Seq& s) {
  for (void* p : {(void*) s.dq, (void*) s.dg, s.dkc, s.dvc, (void*) s.dsel, (void*) s.dnpick}) (void) hipFree(p);
}

// a Q8_0 row's value (ggml's blocks: an f16 d, 32 int8s), exact in double
static double q8(const std::vector<uint8_t>& c, uint32_t pos, uint32_t i) {
  const uint8_t* b = c.data() + (size_t) pos * q4x_kv_row_bytes(KV * D) + i / 32 * 34;
  return (double) h2f(*(const uint16_t*) b) * (int8_t) b[2 + i % 32];
}

// a token's keys: its picked blocks' positions, then its tail - every position to its own when all are picked
static std::vector<uint32_t> keys_of(const Seq& s, uint32_t t) {
  const uint32_t p = s.K - s.T + t, nb = (p + 1) / kRatio;
  std::vector<uint32_t> ks;
  if ((uint32_t) s.npick[t] == nb)
    for (uint32_t x = 0; x <= p; x++) ks.push_back(x);
  else {
    for (int32_t i = 0; i < s.npick[t]; i++)
      for (uint32_t x = 0; x < kRatio; x++) ks.push_back((uint32_t) s.sel[(size_t) t * s.stride + i] * kRatio + x);
    for (uint32_t x = nb * kRatio; x <= p; x++) ks.push_back(x);
  }
  return ks;
}

// exact math: out[t][h][d] = sigmoid(gate) sum softmax(q . k scale) v over the token's keys, in double
static std::vector<double> exact(const Seq& s) {
  std::vector<double> out((size_t) s.T * H * D);
  for (uint32_t t = 0; t < s.T; t++) {
    const std::vector<uint32_t> ks = keys_of(s, t);
    for (uint32_t h = 0; h < H; h++) {
      const uint32_t g = h / (H / KV);
      const float* q = s.q.data() + ((size_t) t * H + h) * D;
      std::vector<double> sc(ks.size());
      double mx = -INFINITY, z = 0;
      for (size_t i = 0; i < ks.size(); i++) {
        double d = 0;
        for (uint32_t e = 0; e < D; e++) d += (double) q[e] * q8(s.kc, ks[i], g * D + e);
        mx = std::max(mx, sc[i] = d * kScale);
      }
      for (double& x : sc) z += x = std::exp(x - mx);
      for (uint32_t e = 0; e < D; e++) {
        double o = 0;
        for (size_t i = 0; i < ks.size(); i++) o += sc[i] * q8(s.vc, ks[i], g * D + e);
        const size_t at = ((size_t) t * H + h) * D + e;
        out[at] = o / z / (1.0 + std::exp(-(double) s.gate[at]));
      }
    }
  }
  return out;
}

// fa256_d4's output on each accuracy case (v0.26.1's 4-wave D-split kernel: FNV-1a of its bytes) and its rms error
// against exact FP64 math (matching/beating 0.17.1's 4.81e-5..3.19e-6 on every case; 3 runs the same)
static const struct { uint64_t hash; double err; } kToday[] = {
    {0x465170500f4d51f1ull, 4.8190819e-05},
    {0xbdb14de6fdfce54aull, 1.6629542e-05},
    {0x5452b7eb9c627eb4ull, 1.1406524e-05},
    {0x876e3141dced55adull, 1.0708140e-05},
    {0xac792d091eb43ff8ull, 1.0914068e-05},
    {0x615c01227068fa1full, 7.6379264e-06},
    {0xf10f562326763a47ull, 3.1735430e-06}
};

static AttnCoreDesc qwen_desc(uint32_t max_tokens, uint32_t max_keys) {
  AttnCoreDesc d{};
  d.heads = H, d.kv_heads = KV, d.dk = d.dv = D, d.k_rows = d.v_rows = ATTN_ROWS_Q8_0, d.window = 0;
  d.scaling = kScale, d.term = ATTN_TERM_NONE, d.sink = ATTN_SINK_NONE, d.gate = ATTN_GATE_VALUE;
  d.block = ATTN_BLOCK_HEADS, d.ratio = kRatio, d.max_tokens = max_tokens, d.max_keys = max_keys, d.unit = 128;
  return d;
}

// the core on tokens t0 .. t0 + n - 1 of the sequence (their picks, keys to the last of them); empty when refused
static std::vector<float> core(const Seq& s, uint32_t t0, uint32_t n, std::string* why, bool picks = true) {
  const AttnCoreDesc d = qwen_desc(s.T, s.K);
  const uint64_t sb = attn_core_scratch(&d);
  void* scratch = dev<uint8_t>(sb);
  char err[OSMOS_ERR] = "";
  AttnCore* c = attn_core_create(&d, scratch, sb, err);
  std::vector<float> o;
  if (!c) {
    *why = err;
  } else {
    float* out = dev<float>((size_t) n * H * D);
    AttnStep st{};
    st.q = s.dq + (size_t) t0 * H * D, st.n_tok = n, st.pos0 = s.K - s.T + t0;
    st.keys.k = s.dkc, st.keys.v = s.dvc, st.keys.key0 = 0, st.keys.n_keys = s.K - s.T + t0 + n;
    if (picks) st.keys.sel = s.dsel + (size_t) t0 * s.stride, st.keys.npick = s.dnpick + t0, st.keys.stride = s.stride;
    st.gate = s.dg + (size_t) t0 * H * D, st.out = out;
    if (attn_core_run(c, &st, nullptr)) {
      o.resize((size_t) n * H * D);
      HIP_OK(hipDeviceSynchronize());
      HIP_OK(hipMemcpy(o.data(), out, o.size() * 4, hipMemcpyDeviceToHost));
    } else
      *why = "attn_core_run refused the step";
    (void) hipFree(out);
  }
  attn_core_destroy(c);
  (void) hipFree(scratch);
  return o;
}

static double rms_err(const std::vector<float>& got, const std::vector<double>& ref) {
  double e = 0;
  for (size_t i = 0; i < ref.size(); i++) e += (got[i] - ref[i]) * (got[i] - ref[i]);
  return std::sqrt(e / ref.size());
}
static std::vector<uint8_t> bytes(const std::vector<float>& v) {
  return std::vector<uint8_t>((const uint8_t*) v.data(), (const uint8_t*) (v.data() + v.size()));
}

// q4x_attn's bits byte for byte on every case (its frozen hashes), its error against exact math reported
static void accuracy() {
  struct Case { uint32_t T, K, stride; bool all; };
  const Case cases[] = {{37, 37, 64, true},   {600, 600, 1024, true},   {1, 1500, 64, false}, {3, 1503, 64, false},
                        {16, 1520, 64, false}, {200, 3000, 128, false}, {1, 3000, 1024, true}};
  for (const Case& c : cases) {
    Seq s = make(c.T, c.K, c.stride, c.all);
    const std::vector<double> ref = exact(s);
    std::string why;
    const std::vector<float> got = core(s, 0, c.T, &why);
    // q4x_attn's bits byte for byte (its hash), and so its error; the error against exact math reported
    const size_t i = &c - cases;
    const double ew = kToday[i].err, eg = got.empty() ? INFINITY : rms_err(got, ref);
    char name[240];
    std::snprintf(name, sizeof name, "qwen accuracy: %u tokens of %u keys%s - rms error core %.6g, q4x_attn %.6g%s", c.T,
                  c.K, c.all ? " (dense)" : " (picks)", eg, ew, got.empty() ? (" (" + why + ")").c_str() : "");
    check(!got.empty() && fnv(bytes(got)) == kToday[i].hash, name);
    std::printf("  %s\n", name);
    free_seq(s);
  }
}

// a token's bits its own: every block picked == dense keys; a prompt in one step == three; a decode == its prompt row
static void own_bits() {
  Seq s = make(600, 1200, 64, false);
  std::string why;
  const std::vector<float> whole = core(s, 0, 600, &why);
  std::vector<float> steps, dec;
  for (uint32_t t0 = 0; t0 < 600 && !whole.empty(); t0 += 200) {
    const std::vector<float> p = core(s, t0, 200, &why);
    steps.insert(steps.end(), p.begin(), p.end());
  }
  for (uint32_t t = 596; t < 600 && !whole.empty(); t++) {
    const std::vector<float> p = core(s, t, 1, &why);
    dec.insert(dec.end(), p.begin(), p.end());
  }
  const std::vector<float> tail = whole.empty() ? whole : std::vector<float>(whole.end() - 4 * H * D, whole.end());
  check(!whole.empty() && bytes(whole) == bytes(steps), "qwen own bits: one step == three (" + why + ")");
  check(!whole.empty() && bytes(tail) == bytes(dec), "qwen own bits: a decode == its prompt row (" + why + ")");
  free_seq(s);
  Seq a = make(300, 300, 1024, true);  // every block picked (npick = visible), against no picks at all
  const std::vector<float> picked = core(a, 0, 300, &why), dense = core(a, 0, 300, &why, false);
  check(!picked.empty() && bytes(picked) == bytes(dense), "qwen own bits: every block picked == no picks (" + why + ")");
  free_seq(a);
}

static void refusals() {
  struct Bad { const char* field; void (*bend)(AttnCoreDesc*); };
  const Bad bad[] = {
      {"ratio", [](AttnCoreDesc* d) { d->ratio = 3; }},                      // not a tile's divisor
      {"dk", [](AttnCoreDesc* d) { d->dk = d->dv = 192; }},
      {"group", [](AttnCoreDesc* d) { d->heads = 34, d->kv_heads = 2; }},   // 17 a KV head: past a tile's 16 rows
      {"ratio", [](AttnCoreDesc* d) { d->block = ATTN_BLOCK_TOKENS; }},      // picks on token rows
  };
  const AttnCoreDesc good = qwen_desc(64, 4096);
  const uint64_t sb = attn_core_scratch(&good);
  void* scratch = dev<uint8_t>(sb);
  char err[OSMOS_ERR] = "";
  AttnCore* c = attn_core_create(&good, scratch, sb, err);
  check(c != nullptr, std::string("qwen refusals: Qwen's own desc made (") + err + ")");
  attn_core_destroy(c);
  for (const Bad& b : bad) {
    AttnCoreDesc d = good;
    b.bend(&d);
    err[0] = 0;
    AttnCore* x = attn_core_create(&d, scratch, sb, err);
    check(!x && std::strstr(err, b.field), std::string("qwen refusals: ") + b.field + " refused by name (\"" + err + "\")");
    attn_core_destroy(x);
  }
  (void) hipFree(scratch);
}

// paged Qwen3.8 QSA: dense (fa_whole_kernel + fa_kernel), picked blocks (fa_kernel), and multi-seq attn_core_run_many
// (fa_many_kernel + x16) over shuffled non-contiguous pages (256 & 512), 0-ULP vs contiguous
static void paged() {
  const uint64_t row = q4x_kv_row_bytes(KV * D);
  struct Case { uint32_t T, K, stride; bool all; };
  for (uint32_t ps : {256u, 512u})
    for (const Case& c : {Case{300, 1200, 1024, true}, Case{1, 1500, 64, false}, Case{16, 1520, 64, false},
                          Case{200, 1800, 128, false}}) {
      Seq s = make(c.T, c.K, c.stride, c.all);
      std::string why;
      const std::vector<float> ref = core(s, 0, c.T, &why, !c.all);
      PagedCopy pk = make_paged(s.dkc, 0, c.K, row, ps, 31 + ps + c.T);
      PagedCopy pv = make_paged(s.dvc, 0, c.K, row, ps, 31 + ps + c.T);
      AttnCoreDesc d = qwen_desc(c.T, c.K);
      d.page_size = ps;
      const uint64_t sb = attn_core_scratch(&d);
      void* scratch = dev<uint8_t>(sb);
      char err[OSMOS_ERR] = "";
      AttnCore* ac = attn_core_create(&d, scratch, sb, err);
      float* out = dev<float>((size_t) c.T * H * D);
      AttnStep st{};
      st.q = s.dq, st.n_tok = c.T, st.pos0 = c.K - c.T, st.gate = s.dg, st.out = out;
      st.keys.k = pk.pool, st.keys.v = pv.pool, st.keys.n_keys = c.K, st.keys.block_table = pk.d_pages;
      if (!c.all) st.keys.sel = s.dsel, st.keys.npick = s.dnpick, st.keys.stride = c.stride;
      const bool ok = ac && attn_core_run(ac, &st, nullptr);
      const std::vector<uint8_t> got = ok ? down(out, (size_t) c.T * H * D * 4) : std::vector<uint8_t>();
      char name[160];
      std::snprintf(name, sizeof name, "qwen paged ps=%u T=%u K=%u%s == contiguous", ps, c.T, c.K,
                    c.all ? " (dense)" : " (picks)");
      check(ok && !ref.empty() && same(bytes(ref), got), name);
      attn_core_destroy(ac);
      (void) hipFree(out), (void) hipFree(scratch);
      free_paged(pk), free_paged(pv), free_seq(s);
    }

  // multi-seq attn_core_run_many (fa_many_kernel) with 2 paged sequences
  {
    Seq a = make(3, 1400, 64, false), b = make(2, 900, 64, false);
    std::string why;
    const std::vector<float> ref_a = core(a, 0, a.T, &why), ref_b = core(b, 0, b.T, &why);
    PagedCopy pka = make_paged(a.dkc, 0, a.K, row, 512, 41), pva = make_paged(a.dvc, 0, a.K, row, 512, 41);
    PagedCopy pkb = make_paged(b.dkc, 0, b.K, row, 512, 53), pvb = make_paged(b.dvc, 0, b.K, row, 512, 53);
    AttnCoreDesc d = qwen_desc(16, 2048);
    d.page_size = 512;
    const uint64_t sb = attn_core_scratch(&d);
    void* scratch = dev<uint8_t>(sb);
    char err[OSMOS_ERR] = "";
    AttnCore* ac = attn_core_create(&d, scratch, sb, err);
    float *oa = dev<float>((size_t) a.T * H * D), *ob = dev<float>((size_t) b.T * H * D);
    AttnStep steps[2] = {};
    steps[0].q = a.dq, steps[0].n_tok = a.T, steps[0].pos0 = a.K - a.T, steps[0].gate = a.dg, steps[0].out = oa;
    steps[0].keys.k = pka.pool, steps[0].keys.v = pva.pool, steps[0].keys.n_keys = a.K,
    steps[0].keys.sel = a.dsel, steps[0].keys.npick = a.dnpick, steps[0].keys.stride = a.stride,
    steps[0].keys.block_table = pka.d_pages;
    steps[1].q = b.dq, steps[1].n_tok = b.T, steps[1].pos0 = b.K - b.T, steps[1].gate = b.dg, steps[1].out = ob;
    steps[1].keys.k = pkb.pool, steps[1].keys.v = pvb.pool, steps[1].keys.n_keys = b.K,
    steps[1].keys.sel = b.dsel, steps[1].keys.npick = b.dnpick, steps[1].keys.stride = b.stride,
    steps[1].keys.block_table = pkb.d_pages;
    const bool ok = ac && attn_core_run_many(ac, steps, 2, nullptr);
    check(ok && same(bytes(ref_a), down(oa, (size_t) a.T * H * D * 4)), "qwen paged run_many seq A == contiguous");
    check(ok && same(bytes(ref_b), down(ob, (size_t) b.T * H * D * 4)), "qwen paged run_many seq B == contiguous");
    attn_core_destroy(ac);
    (void) hipFree(oa), (void) hipFree(ob), (void) hipFree(scratch);
    free_paged(pka), free_paged(pva), free_paged(pkb), free_paged(pvb);
    free_seq(a), free_seq(b);
  }

  // refusals
  {
    AttnCoreDesc d = qwen_desc(64, 4096);
    const uint64_t sb = attn_core_scratch(&d);
    void* scratch = dev<uint8_t>(sb);
    char err[OSMOS_ERR] = "";
    d.page_size = 64;
    check(!attn_core_create(&d, scratch, sb, err) && std::strstr(err, "page_size"), "qwen paged refusal page_size < 128");
    d.page_size = 300;
    err[0] = 0;
    check(!attn_core_create(&d, scratch, sb, err) && std::strstr(err, "page_size"), "qwen paged refusal non-pow2");
    (void) hipFree(scratch);
  }
}

// Qwen4 G=8 (16 Q heads, 2 KV heads, HD=256): dense fa_whole_kernel, sparse fa_kernel, mixed dense+sparse run_many,
// and windowed ring cache — every path 0-ULP bit-exact vs 1-token decode & contiguous
static void qwen4_g8() {
  constexpr uint32_t H4 = 16, KV4 = 2;
  const uint64_t row = q4x_kv_row_bytes(KV4 * D);
  auto make4 = [&](uint32_t T, uint32_t K, uint32_t stride, bool all) {
    Seq s{T, K, stride, all};
    s.q = rnd((size_t) T * H4 * D, 0.3f), s.gate = rnd((size_t) T * H4 * D, 1.0f);
    const std::vector<float> k = rnd((size_t) K * KV4 * D, 1.0f), v = rnd((size_t) K * KV4 * D, 1.0f);
    float *dk = up(k), *dv = up(v);
    s.dkc = dev<uint8_t>(K * row), s.dvc = dev<uint8_t>(K * row);
    HIP_OK(q4x_kv_put(dk, dv, K, KV4 * D, s.dkc, s.dvc, nullptr) ? hipSuccess : hipErrorUnknown);
    (void) hipFree(dk), (void) hipFree(dv);
    s.sel.assign((size_t) T * stride, 0), s.npick.assign(T, 0);
    for (uint32_t t = 0; t < T; t++) {
      const uint32_t p = K - T + t, nb = (p + 1) / kRatio;
      if (all || nb <= stride) {
        s.npick[t] = (int32_t) nb;
        continue;
      }
      for (uint32_t b = 0; b < stride; b++) s.sel[(size_t) t * stride + b] = (int32_t) ((b * nb) / stride);
      s.npick[t] = (int32_t) stride;
    }
    s.dq = up(s.q), s.dg = up(s.gate);
    s.dsel = dev<int32_t>(s.sel.size()), s.dnpick = dev<int32_t>(T);
    HIP_OK(hipMemcpy(s.dsel, s.sel.data(), s.sel.size() * 4, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(s.dnpick, s.npick.data(), T * 4, hipMemcpyHostToDevice));
    return s;
  };
  auto run4 = [&](const AttnCore* ac, const Seq& s, uint32_t t0, uint32_t n, const void* kc, const void* vc,
                  const int32_t* bt, bool picks) {
    float* out = dev<float>((size_t) n * H4 * D);
    AttnStep st{};
    st.q = s.dq + (size_t) t0 * H4 * D, st.n_tok = n, st.pos0 = s.K - s.T + t0;
    st.keys.k = kc, st.keys.v = vc, st.keys.n_keys = s.K - s.T + t0 + n, st.keys.block_table = bt;
    if (picks) st.keys.sel = s.dsel + (size_t) t0 * s.stride, st.keys.npick = s.dnpick + t0, st.keys.stride = s.stride;
    st.gate = s.dg + (size_t) t0 * H4 * D, st.out = out;
    const bool ok = attn_core_run(ac, &st, nullptr);
    std::vector<uint8_t> got = ok ? down(out, (size_t) n * H4 * D * 4) : std::vector<uint8_t>();
    (void) hipFree(out);
    return got;
  };

  // 1) Dense prefix (fa_whole_kernel<256>) & sparse picks (fa_kernel<256>) paged vs 1-token contiguous
  for (bool dense : {true, false}) {
    const uint32_t T = dense ? 300u : 64u, K = dense ? 300u : 2200u, stride = 512u;
    Seq s = make4(T, K, stride, dense);
    PagedCopy pk = make_paged(s.dkc, 0, K, row, 512, dense ? 71 : 83);
    PagedCopy pv = make_paged(s.dvc, 0, K, row, 512, dense ? 71 : 83);
    AttnCoreDesc dc = qwen_desc(T, K), dp = dc;
    dc.heads = dp.heads = H4, dc.kv_heads = dp.kv_heads = KV4, dp.page_size = 512;
    const uint64_t sb = attn_core_scratch(&dc);
    void* scratch = dev<uint8_t>(sb);
    char err[OSMOS_ERR] = "";
    AttnCore *ac = attn_core_create(&dc, scratch, sb, err), *ap = attn_core_create(&dp, scratch, sb, err);
    const std::vector<uint8_t> bat_c = run4(ac, s, 0, T, s.dkc, s.dvc, nullptr, !dense);
    const std::vector<uint8_t> bat_p = run4(ap, s, 0, T, pk.pool, pv.pool, pk.d_pages, !dense);
    check(!bat_c.empty() && same(bat_c, bat_p), dense ? "qwen4 G=8 dense paged == contiguous" : "qwen4 G=8 sparse paged == contiguous");
    bool tok_ok = !bat_c.empty();
    for (uint32_t t : {0u, T / 2, T - 1}) {
      const std::vector<uint8_t> one = run4(ac, s, t, 1, s.dkc, s.dvc, nullptr, !dense);
      const std::vector<uint8_t> slice(bat_c.begin() + (size_t) t * H4 * D * 4,
                                       bat_c.begin() + (size_t) (t + 1) * H4 * D * 4);
      tok_ok = tok_ok && same(one, slice);
    }
    check(tok_ok, dense ? "qwen4 G=8 dense batch == 1-token decode" : "qwen4 G=8 sparse batch == 1-token decode");
    if (dense) {
      const std::vector<uint8_t> bat_pk = run4(ap, s, 0, T, pk.pool, pv.pool, pk.d_pages, true);
      check(same(bat_p, bat_pk), "qwen4 G=8 dense no-picks == all-picked paged");
    }
    attn_core_destroy(ac), attn_core_destroy(ap), (void) hipFree(scratch);
    free_paged(pk), free_paged(pv), free_seq(s);
  }

  // 2) Mixed dense (sel=NULL) + sparse (sel!=NULL) in one attn_core_run_many call (paged)
  {
    Seq a = make4(3, 400, 512, true), b = make4(4, 2200, 512, false);
    PagedCopy pka = make_paged(a.dkc, 0, a.K, row, 512, 91), pva = make_paged(a.dvc, 0, a.K, row, 512, 91);
    PagedCopy pkb = make_paged(b.dkc, 0, b.K, row, 512, 97), pvb = make_paged(b.dvc, 0, b.K, row, 512, 97);
    AttnCoreDesc d = qwen_desc(16, 4096);
    d.heads = H4, d.kv_heads = KV4, d.page_size = 512;
    const uint64_t sb = attn_core_scratch(&d);
    void* scratch = dev<uint8_t>(sb);
    char err[OSMOS_ERR] = "";
    AttnCore* ac = attn_core_create(&d, scratch, sb, err);
    const std::vector<uint8_t> ref_a = run4(ac, a, 0, a.T, pka.pool, pva.pool, pka.d_pages, false);
    const std::vector<uint8_t> ref_b = run4(ac, b, 0, b.T, pkb.pool, pvb.pool, pkb.d_pages, true);
    float *oa = dev<float>((size_t) a.T * H4 * D), *ob = dev<float>((size_t) b.T * H4 * D);
    AttnStep steps[2] = {};
    steps[0].q = a.dq, steps[0].n_tok = a.T, steps[0].pos0 = a.K - a.T, steps[0].gate = a.dg, steps[0].out = oa;
    steps[0].keys.k = pka.pool, steps[0].keys.v = pva.pool, steps[0].keys.n_keys = a.K, steps[0].keys.block_table = pka.d_pages;
    steps[1].q = b.dq, steps[1].n_tok = b.T, steps[1].pos0 = b.K - b.T, steps[1].gate = b.dg, steps[1].out = ob;
    steps[1].keys.k = pkb.pool, steps[1].keys.v = pvb.pool, steps[1].keys.n_keys = b.K, steps[1].keys.block_table = pkb.d_pages;
    steps[1].keys.sel = b.dsel, steps[1].keys.npick = b.dnpick, steps[1].keys.stride = b.stride;
    const bool ok = ac && attn_core_run_many(ac, steps, 2, nullptr);
    check(ok && same(ref_a, down(oa, (size_t) a.T * H4 * D * 4)), "qwen4 G=8 mixed run_many dense seq == single");
    check(ok && same(ref_b, down(ob, (size_t) b.T * H4 * D * 4)), "qwen4 G=8 mixed run_many sparse seq == single");
    attn_core_destroy(ac), (void) hipFree(oa), (void) hipFree(ob), (void) hipFree(scratch);
    free_paged(pka), free_paged(pva), free_paged(pkb), free_paged(pvb), free_seq(a), free_seq(b);
  }

  // 3) Sliding-window ring cache (keys.slots != 0, keys.lo != 0)
  {
    constexpr uint32_t T = 40, K = 320, W = 192, S = 256;
    Seq s = make4(T, K, 1, true);
    void *rk = dev<uint8_t>(S * row), *rv = dev<uint8_t>(S * row);
    for (uint32_t p = K - S; p < K; p++) {
      HIP_OK(hipMemcpy((uint8_t*) rk + (size_t) (p % S) * row, (const uint8_t*) s.dkc + (size_t) p * row, row, hipMemcpyDeviceToDevice));
      HIP_OK(hipMemcpy((uint8_t*) rv + (size_t) (p % S) * row, (const uint8_t*) s.dvc + (size_t) p * row, row, hipMemcpyDeviceToDevice));
    }
    AttnCoreDesc d = qwen_desc(T, K);
    d.heads = H4, d.kv_heads = KV4, d.ratio = 0, d.window = W, d.slots = S;
    const uint64_t sb = attn_core_scratch(&d);
    void* scratch = dev<uint8_t>(sb);
    char err[OSMOS_ERR] = "";
    AttnCore* ac = attn_core_create(&d, scratch, sb, err);
    const std::vector<uint8_t> bat = run4(ac, s, 0, T, rk, rv, nullptr, false);
    bool tok_ok = !bat.empty();
    for (uint32_t t : {0u, 17u, T - 1}) {
      const std::vector<uint8_t> one = run4(ac, s, t, 1, rk, rv, nullptr, false);
      const std::vector<uint8_t> slice(bat.begin() + (size_t) t * H4 * D * 4,
                                       bat.begin() + (size_t) (t + 1) * H4 * D * 4);
      tok_ok = tok_ok && same(one, slice);
    }
    check(tok_ok, "qwen4 G=8 windowed ring batch == 1-token decode");
    attn_core_destroy(ac), (void) hipFree(rk), (void) hipFree(rv), (void) hipFree(scratch), free_seq(s);
  }
}

int main() {
  accuracy();
  own_bits();
  refusals();
  paged();
  qwen4_g8();
  std::printf("attn_core qwen: %d passed, %d failed\n", g_pass, g_fail);
  return g_fail ? 1 : 0;
}
