// the attention core on the reads-apart families (osmos1.7b, q35: attn_core.h's apart; docs/attention-core.md C2):
// each of their paths byte for byte their kernels' as their callers called them - a dense prompt (LFM3's spans, at 0
// and at depth), a sliding window over a ring, decodes and verifies, LSA's prompt lists, LSA's decode read - at
// osmos1.7b's shape (16 query heads over 4, heads of 128, a gate a head) and a q35-like one (heads of 256, a gate a
// value); and what it refuses
#include "attn_core_test.h"

extern "C" {
#include "osmos/gpu/attn_core.h"
#include "osmos/gpu/q4x_ops.h"
}

struct Shape {
  const char* name;
  uint32_t H, KV, D;
  bool head_gate;
};
static const Shape kLfm3 = {"osmos1.7b", 16, 4, 128, true}, kQ35 = {"q35", 16, 4, 256, false};

struct Cache {
  uint32_t K;
  void *kc, *vc;
};
static Cache cache(const Shape& sh, uint32_t K) {
  const std::vector<float> k = rnd((size_t) K * sh.KV * sh.D, 1.0f), v = rnd((size_t) K * sh.KV * sh.D, 1.0f);
  float *dk = up(k), *dv = up(v);
  const uint64_t row = q4x_kv_row_bytes(sh.KV * sh.D);
  Cache c{K, dev<uint8_t>(K * row), dev<uint8_t>(K * row)};
  HIP_OK(q4x_kv_put(dk, dv, K, sh.KV * sh.D, c.kc, c.vc, nullptr) ? hipSuccess : hipErrorUnknown);
  (void) hipFree(dk), (void) hipFree(dv);
  return c;
}

static AttnCoreDesc desc(const Shape& sh, uint32_t window, uint32_t slots, uint32_t max_tokens, uint32_t max_keys) {
  AttnCoreDesc d{};
  d.heads = sh.H, d.kv_heads = sh.KV, d.dk = d.dv = sh.D, d.k_rows = d.v_rows = ATTN_ROWS_Q8_0;
  d.window = window, d.slots = slots, d.scaling = 1.0f / std::sqrt((float) sh.D), d.term = ATTN_TERM_NONE;
  d.gate = sh.head_gate ? ATTN_GATE_HEAD : ATTN_GATE_VALUE, d.block = ATTN_BLOCK_HEADS, d.unit = 128, d.apart = true;
  d.max_tokens = max_tokens, d.max_keys = max_keys;
  return d;
}

// a step's inputs: q, the gate, an out
struct Step {
  uint32_t n;
  float *q, *gate, *out;
};
static Step step(const Shape& sh, uint32_t n) {
  return {n, up(rnd((size_t) n * sh.H * sh.D, 0.3f)), up(rnd((size_t) n * sh.H * (sh.head_gate ? 1 : sh.D), 1.0f)),
          dev<float>((size_t) n * sh.H * sh.D)};
}
static void free_step(Step& s) { (void) hipFree(s.q), (void) hipFree(s.gate), (void) hipFree(s.out); }

// the core's run of a step (keys as given), its out's bytes; empty when not made or refused
static std::vector<uint8_t> core(const Shape& sh, const AttnCoreDesc& d, const Step& s, AttnKeys keys, uint32_t pos0,
                                 bool read, std::string* why) {
  const uint64_t sb = attn_core_scratch(&d);
  void* scratch = dev<uint8_t>(sb);
  char err[OSMOS_ERR] = "";
  AttnCore* c = attn_core_create(&d, scratch, sb, err);
  std::vector<uint8_t> o;
  if (!c)
    *why = err;
  else {
    AttnStep st{};
    st.q = s.q, st.n_tok = s.n, st.pos0 = pos0, st.keys = keys, st.gate = s.gate, st.out = s.out, st.read = read;
    HIP_OK(hipMemset(s.out, 0x7f, (size_t) s.n * sh.H * sh.D * 4));
    if (attn_core_run(c, &st, nullptr))
      o = down(s.out, (size_t) s.n * sh.H * sh.D * 4);
    else
      *why = "attn_core_run refused the step";
  }
  attn_core_destroy(c);
  (void) hipFree(scratch);
  return o;
}

static std::vector<uint8_t> out_of(const Shape& sh, const Step& s) { return down(s.out, (size_t) s.n * sh.H * sh.D * 4); }

// each path's output as its kernel gave it as its caller called it (q4x_attn, q4x_attn_lists, q35_attn_decode,
// q35_attn_read - before the core took their code: FNV-1a of the bytes, the cases' order below, 3 runs the same)
static const uint64_t kWas[] = {
    0xdf93412d49c129cbull,
    0x7b890818cb32beabull,
    0x64c9c6043948eb3dull,
    0x6435c02484eb8cbeull,
    0xe28e4ccc78c99f56ull,
    0x919116513326ecccull,
    0xf930dfcf161b0b6bull,
    0x7b80e4c9f3a8f0f0ull,
    0x8bd88e31688307beull,
    0x622cfbb30dc88d16ull,
    0x0723d48e1d66956cull,  // v0.26.1 fa256_d4 (q35 HD=256 dense prompt 600@0)
    0x10114fc58f7e8032ull,  // v0.26.1 fa256_d4 (q35 HD=256 dense prompt 500@1000)
    0xd9f9596aa0ada68cull,  // v0.26.1 fa256_d4 (q35 HD=256 sliding prompt W=512)
    0x8222432ef8594b0aull,
    0xe32745355e3ba52eull,
    0xd7ed26f5d9242fb0ull,
    0x12b5967711146118ull,
    0x88dd1971bd5f4119ull,
    0x0badb720ff1aa837ull
};
static size_t g_case = 0;
static void compare(const char* what, const Shape& sh, const std::vector<uint8_t>& got, const std::string& why) {
  const size_t i = g_case++;
  check(!got.empty() && i < sizeof kWas / sizeof *kWas && fnv(got) == kWas[i],
        std::string(sh.name) + " " + what + (got.empty() ? " (" + why + ")" : ""));
}

// a dense prompt (a read): q4x_attn's, no shape's window (LFM3's spans at 128) - at 0 and at depth
static void dense_prompt(const Shape& sh) {
  for (auto [n, pos0] : {std::pair<uint32_t, uint32_t>{600, 0}, {500, 1000}}) {
    Cache c = cache(sh, pos0 + n);
    Step s = step(sh, n);
    std::string why;
    AttnKeys k{};
    k.k = c.kc, k.v = c.vc, k.n_keys = c.K;
    const std::vector<uint8_t> got = core(sh, desc(sh, 0, 0, n, c.K), s, k, pos0, true, &why);
    char name[96];
    std::snprintf(name, sizeof name, "dense prompt: %u tokens from %u", n, pos0);
    compare(name, sh, got, why);
    (void) hipFree(c.kc), (void) hipFree(c.vc), free_step(s);
  }
}

// a sliding layer's prompt and decode: a window of 512 over a ring of 2,048 rows (a position's row position % 2048)
static void sliding(const Shape& sh) {
  const uint32_t W = 512, slots = 2048, pos0 = 1200, n = 300;
  Cache c = cache(sh, slots);
  AttnKeys k{};
  k.k = c.kc, k.v = c.vc, k.n_keys = slots;
  std::string why;
  {  // the prompt (a read): q4x_attn under the shape
    Step s = step(sh, n);
    compare("sliding prompt: window 512, a ring of 2,048", sh, core(sh, desc(sh, W, slots, n, slots), s, k, pos0, true, &why), why);
    free_step(s);
  }
  for (uint32_t m : {1u, 3u}) {  // a decode and a verify (not a read): q35_attn_decode under the shape
    Step s = step(sh, m);
    compare(m == 1 ? "sliding decode" : "sliding verify of 3", sh,
            core(sh, desc(sh, W, slots, 16, slots), s, k, pos0 + n, false, &why), why);
    free_step(s);
  }
  (void) hipFree(c.kc), (void) hipFree(c.vc);
}

// a full layer's decodes and verifies (not reads): q35_attn_decode, every key to a token's own, in steps of its most
static void decodes(const Shape& sh) {
  for (auto [m, pos0] : {std::pair<uint32_t, uint32_t>{1, 2999}, {4, 1500}, {7, 900}}) {
    Cache c = cache(sh, pos0 + m);
    Step s = step(sh, m);
    std::string why;
    AttnKeys k{};
    k.k = c.kc, k.v = c.vc, k.n_keys = c.K;
    char name[96];
    std::snprintf(name, sizeof name, "decode: %u tokens from %u", m, pos0);
    compare(name, sh, core(sh, desc(sh, 0, 0, 16, c.K), s, k, pos0, false, &why), why);
    (void) hipFree(c.kc), (void) hipFree(c.vc), free_step(s);
  }
}

// LSA's lists: a prompt's (a read: q4x_attn_lists, heads of 128) and a decode's read (q35_attn_read, a token at a time)
static void lists(const Shape& sh) {
  const uint32_t K = 3000, n = 40, stride = 700;
  Cache c = cache(sh, K);
  std::vector<uint32_t> lst((size_t) n * stride);
  std::vector<int32_t> cnt(n);
  for (uint32_t t = 0; t < n; t++) {  // a token's list: its positions in any order, some of those to its own
    const uint32_t p = K - n + t, len = 100 + (uint32_t) (uni() * 600);
    cnt[t] = (int32_t) len;
    for (uint32_t i = 0; i < len; i++) lst[(size_t) t * stride + i] = (uint32_t) (uni() * (p + 1)) % (p + 1);
  }
  uint32_t* dl = dev<uint32_t>(lst.size());
  int32_t* dc = dev<int32_t>(n);
  HIP_OK(hipMemcpy(dl, lst.data(), lst.size() * 4, hipMemcpyHostToDevice));
  HIP_OK(hipMemcpy(dc, cnt.data(), n * 4, hipMemcpyHostToDevice));
  AttnKeys k{};
  k.k = c.kc, k.v = c.vc, k.n_keys = K, k.lists = dl, k.counts = dc, k.stride = stride;
  std::string why;
  if (sh.D == Q4X_QK_HEAD_NARROW) {  // the prompt's (q4x_attn_lists takes heads of 128)
    Step s = step(sh, n);
    compare("LSA prompt lists: 40 tokens", sh, core(sh, desc(sh, 0, 0, n, K), s, k, K - n, true, &why), why);
    free_step(s);
  }
  {  // the decode's read: its last token alone
    Step s = step(sh, 1);
    AttnKeys k1 = k;
    k1.lists = dl + (size_t) (n - 1) * stride, k1.counts = dc + (n - 1);
    compare("LSA decode read", sh, core(sh, desc(sh, 0, 0, 16, K), s, k1, K - 1, false, &why), why);
    free_step(s);
  }
  (void) hipFree(dl), (void) hipFree(dc), (void) hipFree(c.kc), (void) hipFree(c.vc);
}

static void refusals() {
  AttnCoreDesc d = desc(kLfm3, 0, 0, 16, 4096);
  const uint64_t sb = attn_core_scratch(&d);
  void* scratch = dev<uint8_t>(sb);
  char err[OSMOS_ERR] = "";
  AttnCore* c = attn_core_create(&d, scratch, sb, err);
  check(c != nullptr, std::string("apart refusals: osmos1.7b's desc made (") + err + ")");
  attn_core_destroy(c);
  struct Bad { const char* field; void (*bend)(AttnCoreDesc*); };
  const Bad bad[] = {
      {"group", [](AttnCoreDesc* x) { x->heads = 12, x->kv_heads = 4; }},  // 3 a KV head: no decode made
      {"slots", [](AttnCoreDesc* x) { x->window = 512, x->slots = 100; }},  // a ring short of its window
      {"gate", [](AttnCoreDesc* x) { x->gate = ATTN_GATE_NONE; }},
      {"dk", [](AttnCoreDesc* x) { x->dk = x->dv = 192; }},
  };
  for (const Bad& b : bad) {
    AttnCoreDesc x = d;
    b.bend(&x);
    err[0] = 0;
    AttnCore* y = attn_core_create(&x, scratch, sb, err);
    check(!y && std::strstr(err, b.field), std::string("apart refusals: ") + b.field + " refused by name (\"" + err + "\")");
    attn_core_destroy(y);
  }
  (void) hipFree(scratch);
}

// paged LFM3 & Q35: dense prompt (fa_span_kernel / fa_whole_kernel), decode/verify (attn_q35::decode_kernel),
// LSA prompt lists (fa_list_kernel), LSA decode read, and multi-seq attn_core_run_many (decode_many_kernel)
static void paged() {
  for (const Shape* sh : {&kLfm3, &kQ35}) {
    const uint64_t row = q4x_kv_row_bytes(sh->KV * sh->D);
    // 1. dense prompt (read=true) + decode/verify (read=false)
    {
      const uint32_t K = 1600, n = 400, pos0 = K - n;
      Cache c = cache(*sh, K);
      Step sp = step(*sh, n), sd = step(*sh, 4);
      PagedCopy pk = make_paged(c.kc, 0, K, row, 512, 61 + sh->D);
      PagedCopy pv = make_paged(c.vc, 0, K, row, 512, 61 + sh->D);
      std::string why;
      AttnKeys kc{};
      kc.k = c.kc, kc.v = c.vc, kc.n_keys = K;
      AttnKeys kp{};
      kp.k = pk.pool, kp.v = pv.pool, kp.n_keys = K, kp.block_table = pk.d_pages;
      AttnCoreDesc dc = desc(*sh, 0, 0, n, K), dp = dc;
      dp.page_size = 512;
      const std::vector<uint8_t> ref_p = core(*sh, dc, sp, kc, pos0, true, &why);
      const std::vector<uint8_t> got_p = core(*sh, dp, sp, kp, pos0, true, &why);
      check(!ref_p.empty() && same(ref_p, got_p), std::string(sh->name) + " paged dense prompt == contiguous");
      AttnCoreDesc ddc = desc(*sh, 0, 0, 16, K), ddp = ddc;
      ddp.page_size = 512;
      const std::vector<uint8_t> ref_d = core(*sh, ddc, sd, kc, K - 4, false, &why);
      const std::vector<uint8_t> got_d = core(*sh, ddp, sd, kp, K - 4, false, &why);
      check(!ref_d.empty() && same(ref_d, got_d), std::string(sh->name) + " paged decode/verify == contiguous");
      free_paged(pk), free_paged(pv), free_step(sp), free_step(sd);
      (void) hipFree(c.kc), (void) hipFree(c.vc);
    }
    // 2. LSA lists (prompt list for 128 + decode read + run_many mixed dense & LSA list)
    {
      const uint32_t K = 2200, n = 24, stride = 600;
      Cache c = cache(*sh, K);
      PagedCopy pk = make_paged(c.kc, 0, K, row, 512, 83 + sh->D);
      PagedCopy pv = make_paged(c.vc, 0, K, row, 512, 83 + sh->D);
      std::vector<uint32_t> lst((size_t) n * stride);
      std::vector<int32_t> cnt(n);
      for (uint32_t t = 0; t < n; t++) {
        const uint32_t p = K - n + t, len = 100 + (t * 23) % 450;
        cnt[t] = (int32_t) len;
        for (uint32_t i = 0; i < len; i++) lst[(size_t) t * stride + i] = (i * 37 + t * 13) % (p + 1);
      }
      uint32_t* dl = dev<uint32_t>(lst.size());
      int32_t* dc_cnt = dev<int32_t>(n);
      HIP_OK(hipMemcpy(dl, lst.data(), lst.size() * 4, hipMemcpyHostToDevice));
      HIP_OK(hipMemcpy(dc_cnt, cnt.data(), n * 4, hipMemcpyHostToDevice));
      AttnKeys kc{}, kp{};
      kc.k = c.kc, kc.v = c.vc, kc.n_keys = K, kc.lists = dl, kc.counts = dc_cnt, kc.stride = stride;
      kp = kc, kp.k = pk.pool, kp.v = pv.pool, kp.block_table = pk.d_pages;
      std::string why;
      if (sh->D == Q4X_QK_HEAD_NARROW) {
        Step s = step(*sh, n);
        AttnCoreDesc d0 = desc(*sh, 0, 0, n, K), d1 = d0;
        d1.page_size = 512;
        const std::vector<uint8_t> ref = core(*sh, d0, s, kc, K - n, true, &why);
        const std::vector<uint8_t> got = core(*sh, d1, s, kp, K - n, true, &why);
        check(!ref.empty() && same(ref, got), std::string(sh->name) + " paged LSA prompt lists == contiguous");
        free_step(s);
      }
      // decode_many_kernel: 2 steps (one LSA list, one dense decode)
      {
        Step s1 = step(*sh, 1), s2 = step(*sh, 2);
        AttnKeys kc1 = kc, kp1 = kp;
        kc1.lists = dl + (size_t) (n - 1) * stride, kc1.counts = dc_cnt + (n - 1);
        kp1.lists = kc1.lists, kp1.counts = kc1.counts;
        AttnKeys kc2{}, kp2{};
        kc2.k = c.kc, kc2.v = c.vc, kc2.n_keys = K;
        kp2.k = pk.pool, kp2.v = pv.pool, kp2.n_keys = K, kp2.block_table = pk.d_pages;
        AttnCoreDesc d0 = desc(*sh, 0, 0, 16, K), d1 = d0;
        d1.page_size = 512;
        const std::vector<uint8_t> ref1 = core(*sh, d0, s1, kc1, K - 1, false, &why);
        const std::vector<uint8_t> ref2 = core(*sh, d0, s2, kc2, K - 2, false, &why);
        const uint64_t sb = attn_core_scratch(&d1);
        void* scratch = dev<uint8_t>(sb);
        char err[OSMOS_ERR] = "";
        AttnCore* ac = attn_core_create(&d1, scratch, sb, err);
        AttnStep steps[2] = {};
        steps[0].q = s1.q, steps[0].n_tok = 1, steps[0].pos0 = K - 1, steps[0].keys = kp1, steps[0].gate = s1.gate,
        steps[0].out = s1.out;
        steps[1].q = s2.q, steps[1].n_tok = 2, steps[1].pos0 = K - 2, steps[1].keys = kp2, steps[1].gate = s2.gate,
        steps[1].out = s2.out;
        const bool ok = ac && attn_core_run_many(ac, steps, 2, nullptr);
        check(ok && same(ref1, out_of(*sh, s1)), std::string(sh->name) + " paged run_many LSA read == contiguous");
        check(ok && same(ref2, out_of(*sh, s2)), std::string(sh->name) + " paged run_many dense decode == contiguous");
        attn_core_destroy(ac);
        (void) hipFree(scratch);
        free_step(s1), free_step(s2);
      }
      free_paged(pk), free_paged(pv);
      (void) hipFree(dl), (void) hipFree(dc_cnt), (void) hipFree(c.kc), (void) hipFree(c.vc);
    }
  }
}

int main() {
  for (const Shape* sh : {&kLfm3, &kQ35}) {
    dense_prompt(*sh);
    sliding(*sh);
    decodes(*sh);
    lists(*sh);
  }
  refusals();
  paged();
  std::printf("attn_core apart: %d passed, %d failed\n", g_pass, g_fail);
  return g_fail ? 1 : 0;
}
