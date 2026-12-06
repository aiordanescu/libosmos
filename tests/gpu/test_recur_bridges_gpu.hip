// the q4x loop adapters' kernels (include/osmos/gpu/recur_bridge_ops.h, recur_ops.h) against their CPU
// reference (osmos/recur/ref.h) bit for bit, and against the references' own modules (tools/convert/recur_q4x_cases.py,
// ~/osmos-oracle/recur-cases) within F32's rounding: every case's adapter file opened, folded for its pass, uploaded
// and run. then the properties: a row's bits the same alone, batched across tile boundaries and in place; Prompt-Split
// rows their base bit for bit; a LoRA added onto y. a RECUR_BREAK=1 build fails here. skipped without a GPU or cases
#include <hip/hip_runtime.h>
#include <unistd.h>

#include <vector>

#include "../recur_cases.h"

extern "C" {
#include "osmos/gpu/recur_ops.h"
#include "osmos/gpu/recur_bridge_ops.h"
}

static int n_run, n_skipped;
constexpr uint32_t kBatch = 13; // rows of the batched run: past a tile (RECUR_TILE) and not a whole number of them

template <class T>
static T *dev(const T *host, size_t n)
{
  T *p = nullptr;
  RC_CHECK(hipMalloc(&p, n * sizeof(T) + 4) == hipSuccess);
  if (host)
    RC_CHECK(hipMemcpy(p, host, n * sizeof(T), hipMemcpyHostToDevice) == hipSuccess);
  return p;
}
static std::vector<float> host(const float *p, size_t n)
{
  std::vector<float> v(n);
  RC_CHECK(hipDeviceSynchronize() == hipSuccess && hipMemcpy(v.data(), p, n * 4, hipMemcpyDeviceToHost) == hipSuccess);
  return v;
}
static bool same(const float *a, const float *b, size_t n) { return !memcmp(a, b, n * 4); }
// the kernel's output against the CPU reference's, bit for bit (RECUR_TEST_ALL: counted, the run goes on)
static void bits(const char *name, bool ok)
{
  if (ok) return;
  printf("  %-36s the kernel's bits are not the reference's  FAILED\n", name);
  rc_failed++;
  RC_CHECK(getenv("RECUR_TEST_ALL"));
}

// rows `rows` of an [n][w] array, cycled to m rows
static std::vector<float> cycle(const float *v, uint32_t n, size_t w, uint32_t m)
{
  std::vector<float> o((size_t) m * w);
  for (uint32_t t = 0; t < m; t++) memcpy(o.data() + t * w, v + (t % n) * w, w * 4);
  return o;
}

// a bridge's device arguments: every host array of the fold uploaded
struct DevBridge {
  std::vector<void *> owned;
  float *up(const float *h, size_t n) {
    if (!h) return nullptr;
    float *p = dev(h, n);
    owned.push_back(p);
    return p;
  }
  ~DevBridge() {
    for (void *p : owned) hipFree(p);
  }
};

// runs the bridge on n rows (base, the others) into out; out == base: in place
typedef bool (*RunFn)(const void *args, const float *base, const float *const *other, uint32_t K, uint32_t n,
                      const int32_t *prompt, float *scratch, float *out);
static bool run_entry(const void *a, const float *b, const float *const *o, uint32_t, uint32_t n, const int32_t *,
                      float *s, float *out) {
  return recur_v3_entry((const RecurGatedDev *) a, b, o[0], n, s, out, nullptr);
}
static bool run_mixer(const void *a, const float *b, const float *const *o, uint32_t, uint32_t n, const int32_t *,
                      float *s, float *out) {
  return recur_v3_mixer((const RecurGatedDev *) a, b, o[0], n, s, out, nullptr);
}
static bool run_hist(const void *a, const float *b, const float *const *o, uint32_t K, uint32_t n,
                     const int32_t *prompt, float *s, float *out) {
  return recur_hist((const RecurHistDev *) a, b, o, K, n, prompt, s, out, nullptr);
}

// the op on the device for rows of base / others (host arrays of n rows of w), its output on the host
static std::vector<float> on_gpu(RunFn run, const void *args, const float *base, const std::vector<const float *> &other,
                                 uint32_t n, size_t w, const int32_t *prompt, bool in_place, uint32_t in, uint32_t rank,
                                 uint32_t hc, uint32_t d)
{
  float *db = dev(base, n * w);
  std::vector<float *> dothers;
  for (const float *o : other) dothers.push_back(dev(o, n * w));
  float *scratch = dev<float>(nullptr, recur_bridge_scratch(n, hc, d, in, rank));
  float *out = in_place ? db : dev<float>(nullptr, n * w);
  int32_t *dp = prompt ? dev(prompt, n) : nullptr;
  RC_CHECK(run(args, db, (const float *const *) dothers.data(), (uint32_t) other.size() + 1, n, dp, scratch, out));
  std::vector<float> v = host(out, n * w);
  hipFree(db), hipFree(scratch), hipFree(dp);
  if (!in_place) hipFree(out);
  for (float *p : dothers) hipFree(p);
  return v;
}

static void bridge_case(const RcCase *c, const RecurModel *g)
{
  RecurSpec *a = rc_open(c, g);
  const int bi = atoi(c->what);
  char err[OSMOS_ERR] = "";
  RecurBridgeHost w;
  RecurPassHost p;
  RC_CHECK(recur_fold_bridge(a, bi, &w, err) && recur_fold_pass(a, bi, c->T, c->p, &p, err));
  const bool hist = !strcmp(c->kind, "hist"), entry = !strcmp(c->kind, "v3_entry");
  const RecurBridge &b = a->bridge[bi];
  const size_t D = (size_t) a->hc * a->d;
  RcArray base = rc_array(c->name, hist ? "base" : entry ? "anchor" : "x"), out = rc_array(c->name, "out");
  RcArray mut = rc_array(c->name, "mut");
  std::vector<RcArray> others;
  const int n_other = hist ? c->p : 1;
  for (int j = 0; j < n_other; j++) {
    char nm[16];
    snprintf(nm, sizeof nm, "prev%d", j);
    others.push_back(rc_array(c->name, hist ? nm : entry ? "s" : "m"));
    RC_CHECK(others.back().v);
  }
  const uint32_t n = (uint32_t) base.ne[1];
  std::vector<const float *> ov;
  for (auto &o : others) ov.push_back(o.v);
  // the reference on the host, the kernel's args on the device
  std::vector<float> ref(base.n);
  DevBridge db;
  RecurGatedDev gh = rc_gated(a, bi, &w, &p), gd = gh;
  RecurHistDev hh, hd;
  const void *args;
  RunFn run;
  if (hist) {
    hh = rc_hist(a, bi, &w, &p), hd = hh;
    RC_CHECK(recur_ref_hist(&hh, base.v, ov.data(), (uint32_t) c->p + 1, n, nullptr, ref.data()));
    const size_t QW = (size_t) a->hc * a->d * RECUR_QUERY;
    hd.q_proj = db.up(w.q_proj, QW), hd.k_proj = db.up(w.k_proj, QW), hd.q_hor = db.up(p.q_hor, (size_t) a->hc * RECUR_QUERY);
    hd.bias = db.up(p.bias, (size_t) p.K * a->hc), hd.norm1 = db.up(w.norm1, D), hd.norm2 = db.up(w.norm2, D);
    hd.a = db.up(w.a, (size_t) b.in * b.rank), hd.b = db.up(w.b, (size_t) b.rank * D);
    hd.g1 = db.up(p.g1, D), hd.g2 = db.up(p.g2, D);
    args = &hd, run = run_hist;
  } else {
    RC_CHECK(entry ? recur_ref_v3_entry(&gh, base.v, ov[0], n, ref.data()) : recur_ref_v3_mixer(&gh, base.v, ov[0], n, ref.data()));
    gd.norm1 = db.up(w.norm1, D), gd.norm2 = db.up(w.norm2, D), gd.a = db.up(w.a, (size_t) b.in * b.rank);
    gd.b = db.up(w.b, (size_t) b.rank * D), gd.g1 = db.up(p.g1, D), gd.g2 = db.up(p.g2, D);
    args = &gd, run = entry ? run_entry : run_mixer;
  }
  const auto got = on_gpu(run, args, base.v, ov, n, D, nullptr, false, b.in, b.rank, a->hc, a->d);
  rc_held(c->name, got.data(), &out, &mut, base.v);
  bits(c->name, same(got.data(), ref.data(), base.n));
  // in place, alone and batched past a tile: the same bits a row
  RC_CHECK(same(on_gpu(run, args, base.v, ov, n, D, nullptr, true, b.in, b.rank, a->hc, a->d).data(), got.data(), base.n));
  for (uint32_t t = 0; t < n; t++) {
    std::vector<const float *> o1;
    for (const float *o : ov) o1.push_back(o + t * D);
    RC_CHECK(same(on_gpu(run, args, base.v + t * D, o1, 1, D, nullptr, false, b.in, b.rank, a->hc, a->d).data(),
                  got.data() + t * D, D));
  }
  std::vector<std::vector<float>> cyc;
  std::vector<const float *> oc;
  for (const float *o : ov) cyc.push_back(cycle(o, n, D, kBatch));
  for (auto &v : cyc) oc.push_back(v.data());
  const auto bc = cycle(base.v, n, D, kBatch);
  const auto big = on_gpu(run, args, bc.data(), oc, kBatch, D, nullptr, false, b.in, b.rank, a->hc, a->d);
  for (uint32_t t = 0; t < kBatch; t++) RC_CHECK(same(big.data() + t * D, got.data() + (t % n) * D, D));
  if (hist) { // Prompt-Split rows: their base, the others' bits unchanged
    std::vector<int32_t> pr(kBatch);
    for (uint32_t t = 0; t < kBatch; t++) pr[t] = t % 3 == 1;
    const auto split = on_gpu(run, args, bc.data(), oc, kBatch, D, pr.data(), false, b.in, b.rank, a->hc, a->d);
    for (uint32_t t = 0; t < kBatch; t++)
      RC_CHECK(same(split.data() + t * D, pr[t] ? bc.data() + t * D : big.data() + t * D, D));
  }
  printf("  %-36s the reference's bits; alone, in place, %u rows%s: the same\n", c->name, kBatch,
         hist ? ", Prompt-Split rows their base" : "");
  for (auto &o : others) free(o.v);
  free(base.v), free(out.v), free(mut.v);
  recur_bridge_host_free(&w), recur_pass_host_free(&p), recur_spec_close(a);
}

static void lora_case(const RcCase *c, const RecurModel *g)
{
  RecurSpec *a = rc_open(c, g);
  char err[OSMOS_ERR] = "";
  RecurLoraHost l;
  bool zero = true;
  RC_CHECK(recur_fold_lora(a, rc_lora(a, g, c->what), g, c->T, c->p, &l, &zero, err) && !zero);
  RcArray x = rc_array(c->name, "x"), out = rc_array(c->name, "out"), mut = rc_array(c->name, "mut");
  const uint32_t n = (uint32_t) x.ne[1];
  std::vector<float> y0(out.n), ref(out.n, 0.0f);
  for (size_t i = 0; i < y0.size(); i++) y0[i] = sinf((float) i) * 3.0f;
  RecurLoraDev h = {l.a, l.b, l.in, l.out, l.rank, 1, l.scale};
  RC_CHECK(recur_ref_lora_add(&h, x.v, l.in, n, ref.data(), l.out));
  RecurLoraDev d = h;
  d.a = dev(l.a, (size_t) l.in * l.rank), d.b = dev(l.b, (size_t) l.rank * l.out);
  float *dx = dev(x.v, x.n), *mid = dev<float>(nullptr, (size_t) n * l.rank);
  auto run = [&](const std::vector<float> &y_in, uint32_t rows, const float *xs) {
    float *dy = dev(y_in.data(), (size_t) rows * l.out);
    RC_CHECK(recur_lora_add(&d, xs, l.in, nullptr, rows, mid, dy, l.out, nullptr));
    auto v = host(dy, (size_t) rows * l.out);
    hipFree(dy);
    return v;
  };
  const auto got = run(std::vector<float>(out.n, 0.0f), n, dx);
  rc_held(c->name, got.data(), &out, &mut, nullptr);
  bits(c->name, same(got.data(), ref.data(), out.n));
  const auto onto = run(y0, n, dx);
  for (size_t i = 0; i < y0.size(); i++) RC_CHECK(onto[i] == y0[i] + got[i]);
  for (uint32_t t = 0; t < n; t++)
    RC_CHECK(same(run(std::vector<float>(l.out, 0.0f), 1, dx + (size_t) t * l.in).data(), got.data() + t * l.out, l.out));
  printf("  %-36s the reference's bits; alone the same; added onto y\n", c->name);
  hipFree((void *) d.a), hipFree((void *) d.b), hipFree(dx), hipFree(mid);
  free(x.v), free(out.v), free(mut.v);
  recur_lora_host_free(&l), recur_spec_close(a);
}

static void cd_case(const RcCase *c, const RecurModel *g)
{
  RcArray fin = rc_array(c->name, "fin"), rf = rc_array(c->name, "ref"), out = rc_array(c->name, "out");
  RcArray mut = rc_array(c->name, "mut");
  const uint32_t d = !strcmp(c->what, "stream") ? g->d : (uint32_t) fin.ne[0];
  std::vector<float> ref(fin.n);
  RC_CHECK(recur_ref_cd(fin.v, rf.v, c->omega, fin.n / d, d, ref.data()));
  float *df = dev(fin.v, fin.n), *dr = dev(rf.v, rf.n), *dout = dev<float>(nullptr, fin.n);
  RC_CHECK(recur_cd(df, dr, c->omega, fin.n / d, d, dout, nullptr));
  const auto got = host(dout, fin.n);
  rc_held(c->name, got.data(), &out, &mut, fin.v);
  bits(c->name, same(got.data(), ref.data(), fin.n));
  RC_CHECK(recur_cd(df, dr, c->omega, fin.n / d, d, df, nullptr));
  RC_CHECK(same(host(df, fin.n).data(), got.data(), fin.n));
  printf("  %-36s the reference's bits; in place the same\n", c->name);
  hipFree(df), hipFree(dr), hipFree(dout);
  free(fin.v), free(rf.v), free(out.v), free(mut.v);
}

int main()
{
  printf("[test_recur_bridges_gpu] start\n");
  int ndev = 0;
  if (hipGetDeviceCount(&ndev) != hipSuccess || !ndev) return printf("[test_recur_bridges_gpu] skipped: no GPU\n"), 77;
  char list[1100];
  snprintf(list, sizeof list, "%s/cases.txt", rc_dir());
  FILE *f = fopen(list, "r");
  if (!f) return printf("[test_recur_bridges_gpu] skipped: no cases (tools/convert/recur_q4x_cases.py --out %s)\n", rc_dir()), 77;
  const Q4xGeometry q = rc_qwen4();
  Q4xRecurModel qm;
  q4x_recur_model(&q, &qm);
  const RecurModel *g = &qm.m;
  RcCase c;
  while (rc_next(f, &c)) {
    if (strcmp(c.kind, "cd") && access(c.path, R_OK)) {
      printf("  %-36s skipped: no %s\n", c.name, c.path);
      n_skipped++;
      continue;
    }
    if (!strcmp(c.kind, "lora")) lora_case(&c, g);
    else if (!strcmp(c.kind, "cd")) cd_case(&c, g);
    else bridge_case(&c, g);
    n_run++;
  }
  fclose(f);
  { // refusals: nothing queued for what the kernels do not take
    float y[64] = {0};
    RecurGatedDev bad = {y, y, y, y, y, y, 4, 8, 12, false, false}; // a rank not a power of two
    RC_CHECK(!recur_v3_entry(&bad, y, y, 1, y, y, nullptr) && !recur_v3_mixer(&bad, y, y, 1, y, y, nullptr));
    bad.rank = 8;
    RC_CHECK(!recur_v3_entry(&bad, y, y, 0, y, y, nullptr));
    RecurHistDev hb = {y, y, y, y, y, y, y, y, y, y, 4, 8, 8};
    const float *pv[RECUR_CAND_MAX] = {y, y, y, y, y, y, y, y};
    RC_CHECK(!recur_hist(&hb, y, pv, RECUR_CAND_MAX + 1, 1, nullptr, y, y, nullptr));
    printf("  refused: a rank not a power of two, no rows, past %d candidates\n", RECUR_CAND_MAX);
  }
  RC_CHECK(n_run > 0);
  if (rc_failed) return printf("[test_recur_bridges_gpu] FAILED: %d failed checks over %d cases\n", rc_failed, n_run), 1;
  printf("[test_recur_bridges_gpu] ok: %d cases, %d skipped\n", n_run, n_skipped);
  return 0;
}
