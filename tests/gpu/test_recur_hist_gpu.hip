// the recur module's depth-attention runtime (src/recur/hip_recur_hist.c): Loop4-HC v3.0's real adapter
// (0xBakeer/Loop4-HC-v3.0-Qwen4-35B-A3B, Apache-2.0) made by recur_make on Qwen4-35B-A3B's shape and driven through
// its schedule over a stand-in forward (each layer a fixed fmaf of h, the same on every pass), against a host replay
// of the reference's loop (vllm_loop4hc's modeling_loop4hc_qwen4.py: the entry over the anchor and the passes' exits,
// each mixer over its layer's earlier outputs, LoopCD, Prompt-Split's masks) made of the CPU reference's ops
// (osmos/recur/ref.h) - bit for bit. T 2, 3 and 4; LoopCD off and on (its reference the first pass's exit); Uniform and Prompt-Split with every
// row a prompt's, none and some, a prompt row's bits the stock forward's and every other row moved. then: a row's bits the same alone and in a step past MM_MAX_TOKENS rows (the
// bridges' launches in pieces); the identity apart by mode and T, the same made twice; T 1 the stock forward.
// skipped (77) without a GPU or the adapter (OSMOS_TEST_RECUR, else ~/osmos-recur-adapters: loop4hc/)
#include <hip/hip_runtime.h>
#include <unistd.h>

#include <vector>

#include "../recur_cases.h"

extern "C" {
#include "osmos/gpu/mm.h"
#include "osmos/gpu/recur_bridge_ops.h"
#include "osmos/recur/recur.h"
}

constexpr uint32_t kRows = 5;
static uint32_t D;     // hc d: a row's floats
static int n_layers;
static char path[1200];
static Q4xRecurModel qm;

// layer l's stand-in: h = h a_l + c_l[i] (one fmaf, the same on both sides)
static float layer_a(int l) { return 0.875f + 0.0078125f * (float)(l % 16); }
static float layer_c(int l, uint64_t i) { return fmaf(0.001f, (float)((i * 37 + (uint64_t)l * 11) % 97), -0.048f); }

__global__ void layer_kernel(float *h, uint64_t n, uint32_t D, int l, float a)
{
  for (uint64_t i = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x; i < n; i += (uint64_t)gridDim.x * blockDim.x) {
    const uint64_t k = i % D;
    const float c = fmaf(0.001f, (float)((k * 37 + (uint64_t)l * 11) % 97), -0.048f);
    h[i] = fmaf(h[i], a, c);
  }
}
static void layer_host(std::vector<float> &h, int l)
{
  for (uint64_t i = 0; i < h.size(); i++)
    h[i] = fmaf(h[i], layer_a(l), layer_c(l, i % D));
}

static std::vector<float> rows_of(uint32_t n, uint32_t seed)
{
  std::vector<float> h((uint64_t)n * D);
  uint64_t s = 0x9e3779b97f4a7c15ull ^ seed;
  for (auto &v : h) {
    s = s * 6364136223846793005ull + 1442695040888963407ull;
    v = ((float)((s >> 40) & 0xffff) / 65536.0f - 0.5f) * 4.0f; // (-2, 2): a residual's scale
  }
  return h;
}

static Recur *made(uint32_t T, float omega, bool first, bool split, uint32_t rows)
{
  const RecurOptions o = {path, T, omega, first, split};
  const RecurBuild b = {rows, 1, rows, 0, nullptr};
  char err[OSMOS_ERR] = "";
  Recur *r = nullptr;
  if (!recur_make(&o, &qm.m, &b, &r, err))
    fprintf(stderr, "  recur_make: %s\n", err);
  RC_CHECK(r);
  return r;
}

// the module's forward: every visit, recur_in, the stand-in layer, recur_out
static std::vector<float> forward(Recur *r, const std::vector<float> &h0, uint32_t n, const uint8_t *prompt)
{
  float *h = nullptr;
  RC_CHECK(hipMalloc(&h, h0.size() * 4) == hipSuccess);
  RC_CHECK(hipMemcpy(h, h0.data(), h0.size() * 4, hipMemcpyHostToDevice) == hipSuccess);
  const RecurSchedule *s = recur_schedule_of(r);
  char err[OSMOS_ERR] = "";
  for (int i = 0; i < s->n_visits; i++) {
    const RecurVisit *v = &s->v[i];
    const RecurRows x = {h, nullptr, n, 0, prompt};
    RC_CHECK(recur_in(r, nullptr, v, &x, err));
    layer_kernel<<<256, 256>>>(h, (uint64_t)n * D, D, v->layer, layer_a(v->layer));
    RC_CHECK(recur_out(r, nullptr, v, &x, err));
  }
  std::vector<float> out(h0.size());
  RC_CHECK(hipDeviceSynchronize() == hipSuccess && hipMemcpy(out.data(), h, out.size() * 4, hipMemcpyDeviceToHost) == hipSuccess);
  RC_CHECK(hipFree(h) == hipSuccess);
  return out;
}

// the reference's loop on the host (modeling_loop4hc_qwen4.py's forward, its deferred-hc branch's order)
static std::vector<float> replay(const RecurSpec *a, int T, float omega, bool first, const uint8_t *prompt,
                                 const std::vector<float> &h0, uint32_t n)
{
  char err[OSMOS_ERR] = "";
  std::vector<RecurBridgeHost> w(a->n_bridges);
  std::vector<std::vector<RecurPassHost>> g(a->n_bridges, std::vector<RecurPassHost>(T));
  std::vector<std::vector<RecurHistDev>> dev(a->n_bridges, std::vector<RecurHistDev>(T));
  int entry = -1, mixer[RECUR_LAYERS_MAX];
  for (int l = 0; l < RECUR_LAYERS_MAX; l++) mixer[l] = -1;
  for (int b = 0; b < a->n_bridges; b++) {
    (a->bridge[b].kind == RECUR_ENTRY_HIST ? entry : mixer[a->bridge[b].layer]) = b;
    RC_CHECK(recur_fold_bridge(a, b, &w[b], err));
    for (int p = 1; p < T; p++) {
      RC_CHECK(recur_fold_pass(a, b, T, p, &g[b][p], err));
      dev[b][p] = rc_hist(a, b, &w[b], &g[b][p]);
    }
  }
  std::vector<int32_t> flags(n);
  for (uint32_t t = 0; t < n; t++) flags[t] = prompt && prompt[t];
  const int32_t *mask = prompt ? flags.data() : nullptr;
  std::vector<float> h = h0;
  for (int l = 0; l < a->core_start; l++) layer_host(h, l);
  const std::vector<float> anchor = h;
  std::vector<std::vector<float>> taps[RECUR_LAYERS_MAX];
  for (int l = a->core_start; l < a->core_end; l++) {
    layer_host(h, l);
    if (mixer[l] >= 0) taps[l].push_back(h);
  }
  std::vector<std::vector<float>> exits = {h};
  for (int p = 1; p < T; p++) {
    std::vector<const float *> prev;
    for (auto &e : exits) prev.push_back(e.data());
    std::vector<float> x(h.size()), y(h.size());
    RC_CHECK(recur_ref_hist(&dev[entry][p], anchor.data(), prev.data(), (uint32_t)p + 1, n, mask, x.data()));
    for (int l = a->core_start; l < a->core_end; l++) {
      layer_host(x, l);
      if (mixer[l] < 0) continue;
      std::vector<const float *> mine;
      for (auto &e : taps[l]) mine.push_back(e.data());
      RC_CHECK(recur_ref_hist(&dev[mixer[l]][p], x.data(), mine.data(), (uint32_t)p + 1, n, mask, y.data()));
      x = y;
      taps[l].push_back(x);
    }
    exits.push_back(x);
    h = x;
  }
  if (omega != 0.0f)
    RC_CHECK(recur_ref_cd(h.data(), exits[first ? 0 : T - 2].data(), omega, (uint64_t)n * a->hc, a->d, h.data()));
  for (uint32_t t = 0; t < n; t++) // (Prompt-Split: m0 + (m_prev - m0) gen_mask - a prompt row's pass 0's exit)
    if (mask && mask[t]) memcpy(&h[(uint64_t)t * D], &exits[0][(uint64_t)t * D], D * 4);
  for (int l = a->core_end; l < n_layers; l++) layer_host(h, l);
  for (int b = 0; b < a->n_bridges; b++) {
    recur_bridge_host_free(&w[b]);
    for (int p = 1; p < T; p++) recur_pass_host_free(&g[b][p]);
  }
  return h;
}

static bool same(const std::vector<float> &x, const std::vector<float> &y, uint64_t at, uint64_t n)
{
  if (!memcmp(x.data() + at, y.data() + at, n * 4))
    return true;
  uint64_t bad = 0, first = n;
  double worst = 0;
  for (uint64_t i = 0; i < n; i++)
    if (memcmp(&x[at + i], &y[at + i], 4)) {
      bad++, first = first < n ? first : i;
      const double d = fabs((double)x[at + i] - y[at + i]) / (fabs((double)y[at + i]) + 1e-30);
      worst = d > worst ? d : worst;
    }
  if (getenv("RECUR_TEST_DIFF"))
    fprintf(stderr, "  differ: %llu of %llu floats, the first at %llu (%.9g vs %.9g), worst rel %.3g\n",
            (unsigned long long)bad, (unsigned long long)n, (unsigned long long)first, x[at + first], y[at + first], worst);
  return false;
}

static void one(const RecurSpec *a, uint32_t T, float omega, bool first, bool split, const uint8_t *prompt,
                const char *rows)
{
  Recur *r = made(T, omega, first, split, kRows);
  const std::vector<float> h0 = rows_of(kRows, T * 7 + (uint32_t)(omega * 100));
  const std::vector<float> got = forward(r, h0, kRows, prompt), ref = replay(a, (int)T, omega, first, split ? prompt : nullptr, h0, kRows);
  RC_CHECK(same(got, ref, 0, got.size()));
  for (uint32_t t = 0; t < kRows; t++) { // each row alone: its bits
    const std::vector<float> one(h0.begin() + (uint64_t)t * D, h0.begin() + (uint64_t)(t + 1) * D);
    const std::vector<float> alone = forward(r, one, 1, prompt ? prompt + t : nullptr);
    RC_CHECK(!memcmp(alone.data(), got.data() + (uint64_t)t * D, D * 4));
  }
  // a stock forward's rows: a Prompt-Split prompt row's bits (its passes the first's again, its coda reading pass 0's
  // exit), every other row moved by the bridges
  std::vector<float> stock = h0;
  for (int l = 0; l < n_layers; l++) layer_host(stock, l);
  for (uint32_t t = 0; t < kRows; t++)
    RC_CHECK(same(stock, got, (uint64_t)t * D, D) == (split && prompt && prompt[t]));
  printf("  T %u, LoopCD %s, %-12s %-14s the reference loop's bits; each row alone the same\n", T,
         omega == 0.0f ? "off  " : first ? "first" : "prev ", split ? "Prompt-Split" : "Uniform", rows);
  recur_destroy(r);
}

int main()
{
  printf("[test_recur_hist_gpu] start\n");
  int dev_n = 0;
  if (hipGetDeviceCount(&dev_n) != hipSuccess || !dev_n) {
    printf("  no GPU: skipped\n");
    return 77;
  }
  snprintf(path, sizeof path, "%s/loop4hc/loop4hc_v30_qwen4_35b_zero_lora_fp32.safetensors", rc_real());
  if (access(path, R_OK)) {
    printf("  no Loop4-HC adapter at %s: skipped\n", path);
    return 77;
  }
  static const Q4xGeometry q = rc_qwen4();
  q4x_recur_model(&q, &qm);
  D = (uint32_t)(q.hc * q.n_embd), n_layers = q.n_layers;
  char err[OSMOS_ERR] = "";
  RecurSpec *a = recur_spec_open(path, &qm.m, err);
  RC_CHECK(a && a->format == RECUR_FMT_L4HC && a->prompt_split_ok);
  const uint8_t none[kRows] = {0, 0, 0, 0, 0}, all[kRows] = {1, 1, 1, 1, 1}, some[kRows] = {1, 0, 1, 1, 0};
  for (uint32_t T = 2; T <= 4; T++)
    one(a, T, 0.0f, true, false, nullptr, "");
  one(a, 3, 0.15f, true, false, nullptr, "");
  one(a, 3, 0.0f, true, false, some, "(flags unread)");
  for (uint32_t T = 2; T <= 4; T += 2)
    one(a, T, 0.0f, true, true, some, "some rows");
  one(a, 3, 0.0f, true, true, none, "no row");
  one(a, 3, 0.0f, true, true, all, "every row");
  one(a, 3, 0.15f, true, true, some, "some rows");
  one(a, 3, 0.15f, true, true, all, "every row");
  // a step past MM_MAX_TOKENS rows: the bridges' launches in pieces, each row's bits its own
  {
    const uint32_t n = MM_MAX_TOKENS + 3, tail = 6;
    std::vector<uint8_t> flags(n);
    for (uint32_t t = 0; t < n; t++) flags[t] = (t % 3) == 0;
    Recur *r = made(3, 0.15f, true, true, n);
    const std::vector<float> h0 = rows_of(n, 11), got = forward(r, h0, n, flags.data());
    const std::vector<float> last(h0.end() - (uint64_t)tail * D, h0.end());
    const std::vector<float> alone = forward(r, last, tail, flags.data() + n - tail);
    RC_CHECK(!memcmp(alone.data(), got.data() + (uint64_t)(n - tail) * D, (uint64_t)tail * D * 4));
    const std::vector<float> first8(h0.begin(), h0.begin() + 8 * (uint64_t)D);
    const std::vector<float> head = forward(r, first8, 8, flags.data());
    RC_CHECK(!memcmp(head.data(), got.data(), 8 * (uint64_t)D * 4));
    recur_destroy(r);
    printf("  %u rows (past MM_MAX_TOKENS): the first 8 and the last %u rows the bits of their own steps\n", n, tail);
  }
  // the identity: apart by mode and T, the same made twice; T 1 nothing made (Prompt-Split asked or not)
  {
    Recur *u = made(3, 0.0f, true, false, 4), *u2 = made(3, 0.0f, true, false, 4), *s = made(3, 0.0f, true, true, 4);
    Recur *t2 = made(2, 0.0f, true, true, 4);
    const uint64_t h = 0x1234;
    RC_CHECK(recur_identity(u, h) == recur_identity(u2, h) && recur_identity(u, h) != recur_identity(s, h) &&
             recur_identity(s, h) != recur_identity(t2, h) && recur_identity(u, h) != h);
    RC_CHECK(recur_device_bytes(s) > recur_device_bytes(t2) && recur_device_bytes(u) > 0);
    recur_destroy(u), recur_destroy(u2), recur_destroy(s), recur_destroy(t2);
    const RecurOptions o = {path, 1, 0.0f, false, true};
    const RecurBuild b = {4, 1, 4, 0, nullptr};
    Recur *one_pass = nullptr;
    RC_CHECK(recur_make(&o, &qm.m, &b, &one_pass, err) && !one_pass);
    // LoopCD against the pass before the last: refused (the reference's reads the first pass's exit)
    const RecurOptions prev = {path, 3, 0.15f, false, false};
    RC_CHECK(!recur_make(&prev, &qm.m, &b, &one_pass, err) && strstr(err, "first pass's exit"));
    printf("  identity: Uniform and Prompt-Split apart, T 2 and 3 apart, one config the same twice; T 1: no module;\n"
           "  LoopCD against the pass before the last refused (the reference's reads the first's)\n");
  }
  recur_spec_close(a);
  printf("[test_recur_hist_gpu] ok\n");
  return 0;
}
