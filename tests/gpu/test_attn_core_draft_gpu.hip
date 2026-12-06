// the attention core on the drafters' blocks (attn_core.h's ATTN_BLOCK_DRAFT; docs/attention-core.md C3): a block's
// queries against the ring's context and the block's own keys, not causal - each byte for byte its family's kernel as
// its caller called it: Inkling's MTP (an f16 ring: ink2_mtp_attn - 48 heads over 8, a block of 8, one span and many,
// a window over a ring that wraps) and Qwen's DFlash (an F32 ring: q4x_df_attn - 32 heads over 8, a block of 16, its
// window either way); and what it refuses
#include "attn_core_test.h"

extern "C" {
#include "osmos/gpu/attn_core.h"
#include "osmos/gpu/ink2_ops.h"
#include "osmos/gpu/q4x_ops.h"
}

static const uint32_t kD = 128;

struct Shape {
  const char* name;
  uint32_t H, KH, nq;
  bool f16;  // the ring's rows: f16 (Inkling's MTP) or F32 (Qwen's DFlash)
};
static const Shape kMtp = {"MTP", 48, 8, 8, true}, kDf = {"DFlash", 32, 8, 16, false};

struct Case {
  int32_t pos0, from;
  uint32_t ring, window;
};

static AttnCoreDesc desc(const Shape& sh, const Case& c) {
  AttnCoreDesc d{};
  d.heads = sh.H, d.kv_heads = sh.KH, d.dk = d.dv = kD, d.k_rows = d.v_rows = sh.f16 ? ATTN_ROWS_F16 : ATTN_ROWS_F32;
  d.window = c.window, d.slots = c.ring, d.scaling = 1.0f / std::sqrt((float) kD), d.term = ATTN_TERM_NONE;
  d.sink = ATTN_SINK_NONE, d.gate = ATTN_GATE_NONE, d.block = ATTN_BLOCK_DRAFT, d.max_tokens = sh.nq;
  d.max_keys = c.ring + sh.nq;
  return d;
}

// the case's out's bytes, through the core; empty when refused
static std::vector<uint8_t> run(const Shape& sh, const Case& c, std::string* why) {
  const uint32_t row = sh.KH * kD;
  float *q = up(rnd((size_t) sh.nq * sh.H * kD, 1.0f)), *kb = up(rnd((size_t) sh.nq * row, 1.0f)),
        *vb = up(rnd((size_t) sh.nq * row, 1.0f)), *out = dev<float>((size_t) sh.nq * sh.H * kD);
  const std::vector<float> kr = rnd((size_t) c.ring * row, 1.0f), vr = rnd((size_t) c.ring * row, 1.0f);
  void *dkr, *dvr;
  if (sh.f16) {
    std::vector<_Float16> k16(kr.size()), v16(vr.size());
    for (size_t i = 0; i < kr.size(); i++) k16[i] = (_Float16) kr[i], v16[i] = (_Float16) vr[i];
    dkr = dev<uint16_t>(k16.size()), dvr = dev<uint16_t>(v16.size());
    HIP_OK(hipMemcpy(dkr, k16.data(), k16.size() * 2, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(dvr, v16.data(), v16.size() * 2, hipMemcpyHostToDevice));
  } else {
    dkr = up(kr), dvr = up(vr);
  }
  const size_t ob = (size_t) sh.nq * sh.H * kD * 4;
  HIP_OK(hipMemset(out, 0x7f, ob));
  std::vector<uint8_t> o;
  const AttnCoreDesc d = desc(sh, c);
  const uint64_t sb = attn_core_scratch(&d);
  void* scratch = sb ? dev<uint8_t>(sb) : nullptr;
  char err[OSMOS_ERR] = "";
  AttnCore* core = attn_core_create(&d, scratch, sb, err);
  if (!core)
    *why = err;
  else {
    AttnStep st{};
    st.q = q, st.n_tok = sh.nq, st.pos0 = (uint32_t) c.pos0, st.out = out;
    st.keys.k = dkr, st.keys.v = dvr, st.keys.key0 = (uint32_t) c.from, st.keys.own_k = kb, st.keys.own_v = vb;
    if (attn_core_run(core, &st, nullptr)) o = down(out, ob); else *why = "attn_core_run refused the step";
  }
  attn_core_destroy(core);
  (void) hipFree(scratch);
  (void) hipFree(q), (void) hipFree(kb), (void) hipFree(vb), (void) hipFree(out), (void) hipFree(dkr), (void) hipFree(dvr);
  return o;
}

// each case's output as its family's kernel gave it (before the core took its code: FNV-1a of the bytes, the cases'
// order below, 3 runs the same)
static const uint64_t kWas[] = {
    0x432d279701b95d99ull, // MTP: 700 keys back, window 0
    0x8ef5a68b4213847aull, // MTP: 19963 keys back, window 0
    0x0789f47e7068970aull, // MTP: 1040 keys back, window 1031
    0x12cb5ae2c1b8c655ull, // DFlash: 300 keys back, window 4096
    0x17cde246af1b382dull, // DFlash: 2048 keys back, window 4096
    0xadac2199e2e79a70ull, // DFlash: 2000 keys back, window 700
};
static size_t g_case = 0;
static void compare(const std::string& what, const std::vector<uint8_t>& got, const std::string& why) {
  const size_t i = g_case++;
  check(!got.empty() && i < sizeof kWas / sizeof *kWas && fnv(got) == kWas[i], what + (got.empty() ? " (" + why + ")" : ""));
}

static void refusals() {
  const AttnCoreDesc d = desc(kMtp, {700, 0, 1024, 0});
  const uint64_t sb = attn_core_scratch(&d);
  void* scratch = dev<uint8_t>(sb);
  char err[OSMOS_ERR] = "";
  AttnCore* c = attn_core_create(&d, scratch, sb, err);
  check(c != nullptr, std::string("draft refusals: the MTP's desc made (") + err + ")");
  attn_core_destroy(c);
  struct Bad { const char* field; void (*bend)(AttnCoreDesc*); };
  const Bad bad[] = {
      {"dk", [](AttnCoreDesc* x) { x->dk = x->dv = 256; }},
      {"kv_heads", [](AttnCoreDesc* x) { x->heads = 50; }},
      {"max_tokens", [](AttnCoreDesc* x) { x->max_tokens = 9; }},  // 9 x 6 rows past the MTP's 48
      {"k_rows", [](AttnCoreDesc* x) { x->k_rows = x->v_rows = ATTN_ROWS_Q8_0; }},
      {"sink", [](AttnCoreDesc* x) { x->sink = ATTN_SINK_HEAD; }},
      {"slots", [](AttnCoreDesc* x) { x->slots = 0; }},
      {"window", [](AttnCoreDesc* x) { x->k_rows = x->v_rows = ATTN_ROWS_F32, x->window = 0; }},  // DFlash's: at least the block
  };
  for (const Bad& b : bad) {
    AttnCoreDesc x = d;
    b.bend(&x);
    err[0] = 0;
    AttnCore* y = attn_core_create(&x, scratch, sb, err);
    check(!y && std::strstr(err, b.field), std::string("draft refusals: ") + b.field + " refused by name (\"" + err + "\")");
    attn_core_destroy(y);
  }
  (void) hipFree(scratch);
}

// paged Inkling MTP full layer (slots=0, page_size=512): single attn_core_run (short & long context) and
// multi-seq attn_core_run_many, 0-ULP vs contiguous ring, plus paged refusals
static void paged() {
  const uint32_t row = kMtp.KH * kD;
  const uint64_t row_bytes = (uint64_t) row * sizeof(uint16_t);
  for (const Case& c : {Case{700, 0, 1024, 0}, Case{2400, 37, 4096, 0}}) {
    float *q = up(rnd((size_t) kMtp.nq * kMtp.H * kD, 1.0f)), *kb = up(rnd((size_t) kMtp.nq * row, 1.0f)),
          *vb = up(rnd((size_t) kMtp.nq * row, 1.0f)), *oc = dev<float>((size_t) kMtp.nq * kMtp.H * kD),
          *op = dev<float>((size_t) kMtp.nq * kMtp.H * kD);
    const std::vector<float> kr = rnd((size_t) c.ring * row, 1.0f), vr = rnd((size_t) c.ring * row, 1.0f);
    std::vector<_Float16> k16(kr.size()), v16(vr.size());
    for (size_t i = 0; i < kr.size(); i++) k16[i] = (_Float16) kr[i], v16[i] = (_Float16) vr[i];
    uint16_t *dkr = dev<uint16_t>(k16.size()), *dvr = dev<uint16_t>(v16.size());
    HIP_OK(hipMemcpy(dkr, k16.data(), k16.size() * 2, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(dvr, v16.data(), v16.size() * 2, hipMemcpyHostToDevice));
    PagedCopy pk = make_paged(dkr, 0, (uint32_t) c.pos0, row_bytes, 512, 211 + c.pos0);
    PagedCopy pv = make_paged(dvr, 0, (uint32_t) c.pos0, row_bytes, 512, 211 + c.pos0);
    AttnCoreDesc dc = desc(kMtp, c), dp = dc;
    dp.slots = 0, dp.page_size = 512;
    const uint64_t sb = attn_core_scratch(&dc) * 2;
    void* scratch = dev<uint8_t>(sb);
    char ec[OSMOS_ERR] = "", ep[OSMOS_ERR] = "";
    AttnCore *cc = attn_core_create(&dc, scratch, sb, ec), *cp = attn_core_create(&dp, scratch, sb, ep);
    const size_t ob = (size_t) kMtp.nq * kMtp.H * kD * 4;
    AttnStep st{};
    st.q = q, st.n_tok = kMtp.nq, st.pos0 = (uint32_t) c.pos0, st.out = oc;
    st.keys.k = dkr, st.keys.v = dvr, st.keys.key0 = (uint32_t) c.from, st.keys.own_k = kb, st.keys.own_v = vb;
    const bool okc = cc && attn_core_run(cc, &st, nullptr);
    const std::vector<uint8_t> ref = okc ? down(oc, ob) : std::vector<uint8_t>();
    st.keys.k = pk.pool, st.keys.v = pv.pool, st.keys.block_table = pk.d_pages, st.out = op;
    const bool okp = cp && attn_core_run(cp, &st, nullptr);
    const std::vector<uint8_t> got = okp ? down(op, ob) : std::vector<uint8_t>();
    check(okc && okp && same(ref, got),
          std::string("MTP paged pos0=") + std::to_string(c.pos0) + " == contiguous");
    // multi-seq attn_core_run_many with 2 copies (one at c.pos0, one shorter at 600)
    float* op2 = dev<float>((size_t) kMtp.nq * kMtp.H * kD);
    AttnStep st2 = st;
    st2.pos0 = 600, st2.keys.key0 = 0, st2.out = oc;
    st2.keys.k = dkr, st2.keys.v = dvr, st2.keys.block_table = nullptr;
    const bool okc2 = cc && attn_core_run(cc, &st2, nullptr);
    const std::vector<uint8_t> ref2 = okc2 ? down(oc, ob) : std::vector<uint8_t>();
    AttnStep many[2] = {st, st2};
    many[1].keys.k = pk.pool, many[1].keys.v = pv.pool, many[1].keys.block_table = pk.d_pages, many[1].out = op2;
    HIP_OK(hipMemset(op, 0x7f, ob));
    HIP_OK(hipMemset(op2, 0x7f, ob));
    const bool okm = cp && attn_core_run_many(cp, many, 2, nullptr);
    check(okm && same(ref, down(op, ob)) && same(ref2, down(op2, ob)),
          std::string("MTP paged run_many pos0=") + std::to_string(c.pos0));
    attn_core_destroy(cc), attn_core_destroy(cp);
    free_paged(pk), free_paged(pv);
    for (void* p : {(void*) q, (void*) kb, (void*) vb, (void*) oc, (void*) op, (void*) op2, (void*) dkr, (void*) dvr,
                    scratch})
      (void) hipFree(p);
  }
  // refusals: DFlash paged refused, MTP slots + page_size refused
  {
    AttnCoreDesc d = desc(kDf, {300, 0, 2048, 4096});
    d.slots = 0, d.page_size = 512;
    char err[OSMOS_ERR] = "";
    check(!attn_core_create(&d, nullptr, 0, err) && std::strstr(err, "page_size"), "DFlash paged refusal");
    AttnCoreDesc m = desc(kMtp, {700, 0, 1024, 0});
    m.page_size = 512;
    const uint64_t sb = attn_core_scratch(&m);
    void* scratch = dev<uint8_t>(sb);
    err[0] = 0;
    check(!attn_core_create(&m, scratch, sb, err) && std::strstr(err, "page_size"), "MTP slots + page_size refusal");
    (void) hipFree(scratch);
  }
}

// DSpark's GQA-16 f16 ring (attn_df16) over many lanes with the f16 side output: a block of 9 over 13 lanes is 117
// queries, the x16 padded to 128 rows - the merges' batch (64) fills on a pad row, so the last launch holds pads alone
// (0.25.2 launched its parts with an empty grid there: refused). each lane's out the bits of its own run, the pads 0
static void df16_x16_pads() {
  const uint32_t H = 32, KH = 2, B = 9, lanes = 13, ring = 4096, row = KH * kD, qc = H * kD;
  const uint32_t rows16 = (lanes * B + 15) / 16 * 16;
  AttnCoreDesc d{};
  d.heads = H, d.kv_heads = KH, d.dk = d.dv = kD, d.k_rows = d.v_rows = ATTN_ROWS_F16;
  d.window = ring, d.slots = ring, d.scaling = 1.0f / std::sqrt((float) kD), d.term = ATTN_TERM_NONE;
  d.sink = ATTN_SINK_NONE, d.gate = ATTN_GATE_NONE, d.block = ATTN_BLOCK_DRAFT, d.max_tokens = B;
  d.max_keys = ring + B;
  const std::vector<float> kr = rnd((size_t) ring * row, 1.0f), vr = rnd((size_t) ring * row, 1.0f);
  std::vector<_Float16> k16(kr.size()), v16(vr.size());
  for (size_t i = 0; i < kr.size(); i++) k16[i] = (_Float16) kr[i], v16[i] = (_Float16) vr[i];
  uint16_t *dkr = dev<uint16_t>(k16.size()), *dvr = dev<uint16_t>(v16.size());
  HIP_OK(hipMemcpy(dkr, k16.data(), k16.size() * 2, hipMemcpyHostToDevice));
  HIP_OK(hipMemcpy(dvr, v16.data(), v16.size() * 2, hipMemcpyHostToDevice));
  const uint64_t sb = attn_core_scratch(&d);
  void* scratch = dev<uint8_t>(sb);
  char err[OSMOS_ERR] = "";
  AttnCore* core = attn_core_create(&d, scratch, sb, err);
  check(core != nullptr, std::string("DSpark f16 ring core: ") + err);
  const size_t ob = (size_t) B * qc * 4, xb = (size_t) rows16 * qc * 2;
  _Float16* x16 = dev<_Float16>((size_t) rows16 * qc);
  int32_t* ovf = dev<int32_t>(1);
  HIP_OK(hipMemset(x16, 0x7f, xb));
  HIP_OK(hipMemset(ovf, 0, 4));
  std::vector<AttnStep> st(lanes);
  std::vector<float*> outs(lanes), refs(lanes);
  std::vector<void*> owned;
  for (uint32_t s = 0; s < lanes; s++) {
    float *q = up(rnd((size_t) B * qc, 1.0f)), *kb = up(rnd((size_t) B * row, 1.0f)), *vb = up(rnd((size_t) B * row, 1.0f));
    outs[s] = dev<float>((size_t) B * qc), refs[s] = dev<float>((size_t) B * qc);
    owned.insert(owned.end(), {(void*) q, (void*) kb, (void*) vb, (void*) outs[s], (void*) refs[s]});
    AttnStep& a = st[s];
    a = AttnStep{};
    a.q = q, a.n_tok = B, a.pos0 = 200 + 3 * s, a.out = refs[s];
    a.keys.k = dkr, a.keys.v = dvr, a.keys.key0 = a.pos0 - 150, a.keys.own_k = kb, a.keys.own_v = vb;
  }
  bool ok_ref = core != nullptr;
  for (uint32_t s = 0; ok_ref && s < lanes; s++) ok_ref = attn_core_run(core, &st[s], nullptr);
  for (uint32_t s = 0; s < lanes; s++) {
    st[s].out = outs[s], st[s].x16 = x16, st[s].overflow = ovf, st[s].x16_row0 = s * B;
    HIP_OK(hipMemset(outs[s], 0x7f, ob));
  }
  const bool ok = core && attn_core_run_many(core, st.data(), lanes, nullptr);
  HIP_OK(hipDeviceSynchronize());
  check(ok_ref && ok, "DSpark f16 ring: 13 lanes of 9 with x16 (the last merge launch pads alone) runs");
  bool eq = ok_ref && ok;
  for (uint32_t s = 0; eq && s < lanes; s++) eq = same(down(refs[s], ob), down(outs[s], ob));
  check(eq, "DSpark f16 ring: each lane's out its own run's bits among 13");
  // the pad rows' values are zero wherever mm_x16 tiles them: every f16 of rows past 117 in the tiled layout - check
  // the whole buffer holds no 0x7f7f filler (every row 0 .. 127 written)
  const std::vector<uint8_t> xh = down(x16, xb);
  bool filled = ok;
  for (size_t i = 0; filled && i + 1 < xh.size(); i += 2) filled = !(xh[i] == 0x7f && xh[i + 1] == 0x7f);
  check(filled, "DSpark f16 ring: the x16's 128 rows all written (11 pad rows)");
  attn_core_destroy(core);
  for (void* p : owned) (void) hipFree(p);
  for (void* p : {(void*) dkr, (void*) dvr, scratch, (void*) x16, (void*) ovf}) (void) hipFree(p);
}

int main() {
  // the MTP's (its test's): every context position in one span and past many, a local layer's window over a wrapping ring
  for (const Case& c : {Case{700, 0, 1024, 0}, Case{20000, 37, 20480, 0}, Case{3000, 1960, 1040, 1031}}) {
    std::string why;
    compare(std::string("MTP: ") + std::to_string(c.pos0 - c.from) + " keys back, window " + std::to_string(c.window),
            run(kMtp, c, &why), why);
  }
  // DFlash's: a short context, a ring that wraps (the context its whole), a window shorter than the context
  for (const Case& c : {Case{300, 0, 2048, 4096}, Case{9000, 9000 - 2048, 2048, 4096}, Case{5000, 3000, 2048, 700}}) {
    std::string why;
    compare(std::string("DFlash: ") + std::to_string(c.pos0 - c.from) + " keys back, window " + std::to_string(c.window),
            run(kDf, c, &why), why);
  }
  refusals();
  paged();
  df16_x16_pads();
  std::printf("attn_core draft: %d passed, %d failed\n", g_pass, g_fail);
  return g_fail ? 1 : 0;
}
