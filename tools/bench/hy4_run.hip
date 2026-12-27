// hy4_run - Hy4-flash's forward timed (osmos/hy4/forward.h): a prompt of P ids (the oracle's wiki ids, or 1 .. P)
// in steps of S, then D greedy decode steps of one token - each phase's wall time and rate, and the decode's tokens'
// hash (two runs the same model the same ids) and its rows' logits' (FNV-1a 64 over their bytes: the prompt's cache's
// bits too). under rocprofv3 --kernel-trace --stats each kernel's share.
//
//   hy4_run <GGUF> [P=2048] [S=2048] [D=32]
//   IDS=path   the prompt's ids: a file of int32 (the first P), else 1000 + i * 7919 % 50000
//   DFLY=path  DFly2 (the release's model-00148-of-00148.safetensors): the decode in drafted rounds - the drafts and
//              the sampled token one decode step, the target's greedy picks keeping the leading drafts - its rate,
//              its drafts accepted a round; the tokens the plain decode's (the same hash). CUM=x: a round's drafts
//              kept while their probabilities' product is at least x (the engine's cum_min); DFLY_BF16=1: its
//              matrices read BF16, not Q8_0 (Hy4Options' dfly_q8 off)
//   HEAD_Q8=1  the head read as its Q8_0 copy (Hy4Options' head_q8)
//   BUDGET=GiB the build's budget (Hy4Options' budget: the routed experts streamed past it); else every one resident
//   LEDGER=1   use a discrete/unified OsmosLedger (enables VRAM Tier-0 + pinned RAM Tier-1 on discrete GPUs)
//   DEVICES=0,1 multi-GPU pipeline layer split (comma-separated GPU device ids; implies LEDGER=1 unless LEDGER=0)
//   PICKS=path optional [n_moe_layers * n_experts] uint64 pick counts to rank hot experts into VRAM/warm slots
//   PICKS_OUT=path write this run's cumulative [n_moe_layers * n_experts] uint64 pick counts to path
//   STATS=1    with DFLY: each draft reached (all before it accepted) - its acceptance by place and by probability
//   NLL=1      the prompt's every row kept: the mean NLL of each next id (teacher-forced), a cache's or a math's cost
//              over the whole text (KV_F32: the reference's F32 cache against the engine's Q8_0)
//   LOGP_OUT=path  with NLL: every scored row's log-probabilities written (F32 [rows][vocab]) - a reference
//   REF=path       with NLL: each scored row's KL(reference || run) over the whole vocabulary, and the top-1 agreement
//                  (a math change's distance from a reference run: MoE routing makes the NLL alone too noisy to judge)
//   DUMP=path      with NLL: a record a scored row (bench_common.h's BenchRec: kl, nll, top, ref_top - kl 0 and ref_top -1
//                  without REF) - tools/bench/kld_compare.py's; a mask's rows chosen from it afterwards
#include <algorithm>
#include <fcntl.h>
#include <hip/hip_runtime.h>
#include <unistd.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

extern "C" {
#include "osmos/hy4/forward.h"
#include "osmos/mem/ledger.h"
#include "osmos/mem/tier.h"
#include "osmos/model/gguf.h"
#include "osmos/run/gpu.h"
}

#include "bench_common.h"

#define CHECK(x)                                                           \
  do {                                                                     \
    if (!(x)) {                                                            \
      std::fprintf(stderr, "%s:%d: failed: %s\n", __FILE__, __LINE__, #x); \
      std::exit(1);                                                        \
    }                                                                      \
  } while (0)

static double now() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

int main(int argc, char** argv) {
  if (argc < 2) return std::fprintf(stderr, "usage: hy4_run <GGUF> [prompt=2048] [step=2048] [decode=32]\n"), 2;
  const uint32_t P = argc > 2 ? (uint32_t) atoi(argv[2]) : 2048, S = argc > 3 ? (uint32_t) atoi(argv[3]) : 2048;
  const uint32_t D = argc > 4 ? (uint32_t) atoi(argv[4]) : 32;
  char err[OSMOS_ERR] = "", gerr[OSMOS_ERR] = "";
  Gguf* g = gguf_create(argv[1], gerr);
  CHECK(g);
  Hy4Weights* w = hy4_weights_create(g, err);
  if (!w) std::fprintf(stderr, "%s\n", err);
  CHECK(w);
  std::vector<int> fds(g->n_files);
  for (int i = 0; i < g->n_files; i++) CHECK((fds[i] = open(g->paths[i], O_RDONLY)) >= 0);
  std::vector<int32_t> ids(P);
  for (uint32_t i = 0; i < P; i++) ids[i] = (int32_t) (1000 + i * 7919 % 50000);
  if (const char* ip = getenv("IDS")) {
    FILE* fi = std::fopen(ip, "rb");
    CHECK(fi && std::fread(ids.data(), 4, P, fi) == P);
    std::fclose(fi);
  }
  const char* dfly = getenv("DFLY");
  const double t0 = now();
  const bool nll_mode = getenv("NLL") != nullptr;
  const uint32_t ml = (uint32_t) (w->geo.n_layers - w->geo.n_dense);
  const size_t n_picks = (size_t) ml * (size_t) w->geo.n_experts;
  std::vector<uint64_t> picks_in;
  if (const char* pp = getenv("PICKS")) {
    picks_in.resize(n_picks);
    FILE* pf = std::fopen(pp, "rb");
    CHECK(pf && std::fread(picks_in.data(), 8, n_picks, pf) == n_picks && std::fgetc(pf) == EOF);
    std::fclose(pf);
  }
  int devs[OSMOS_MAX_GPUS] = {0};
  uint32_t n_devs = 0;
  bool is_auto = false;
  if (const char* ds = getenv("DEVICES")) {
    const int ng = gpu_device_count();
    if (!mem_parse_devices(ds, ng, devs, &n_devs, &is_auto, err)) {
      std::fprintf(stderr, "DEVICES=%s: %s\n", ds, err);
      return 1;
    }
    if (is_auto) {
      n_devs = (uint32_t) (ng < OSMOS_MAX_GPUS ? ng : OSMOS_MAX_GPUS);
      for (uint32_t d = 0; d < n_devs; d++) devs[d] = (int) d;
    }
    if (n_devs >= 1u) CHECK(hipSetDevice(devs[0]) == hipSuccess);
  }
  const bool use_ledger = getenv("LEDGER") ? atoi(getenv("LEDGER")) != 0 : n_devs >= 2u;
  OsmosLedger* ledger = use_ledger ? ledger_create(FIT_RAM_FREE, err) : nullptr;
  if (use_ledger) {
    if (!ledger) std::fprintf(stderr, "%s\n", err);
    CHECK(ledger);
  }
  Hy4Options o = {};
  o.max_tokens = S;
  o.max_ctx = P + D + 2 * HY4_DFLY_MAX_DRAFTS + HY4_MAX_BACK;
  o.logit_rows = nll_mode ? S : dfly ? (uint32_t) HY4_DFLY_MAX_DRAFTS + 1 : 1u;
  o.kv_f32 = getenv("KV_F32") != nullptr;
  o.head_q8 = getenv("HEAD_Q8") != nullptr;
  o.budget = getenv("BUDGET") ? (uint64_t) (atof(getenv("BUDGET")) * (1ull << 30)) : FIT_BUDGET_NOW;
  o.ledger = ledger;
  o.dfly = dfly;
  o.int4 = getenv("INT4") != nullptr;
  o.int4_dense = getenv("INT4_DENSE") != nullptr;
  o.dfly_q8 = !getenv("DFLY_BF16");
  o.picks = picks_in.empty() ? nullptr : picks_in.data();
  for (uint32_t d = 0; d < n_devs; d++) o.devices[d] = devs[d];
  o.n_devices = n_devs;
  Hy4Forward* f = hy4_forward_create(w, fds.data(), &o, err);
  if (!f) std::fprintf(stderr, "%s\n", err);
  CHECK(f);
  Hy4Seq* s = hy4_seq_create(f, err);
  CHECK(s);
  char dev_note[256] = "";
  hy4_forward_extra_mem(f, nullptr, nullptr, nullptr, dev_note, sizeof dev_note);
  std::printf("hy4_run: loaded in %.1f s (whole=%d, resident=%.1f%%, %.2f GiB%s%s); prompt %u in steps of %u, decode %u\n",
              now() - t0, (int) hy4_forward_whole(f), 100.0f * hy4_forward_resident_frac(f),
              (double) hy4_forward_bytes(f) / (1024.0 * 1024.0 * 1024.0), dev_note[0] ? ", " : "", dev_note, P, S, D);
  const double t1 = now();
  uint32_t n = 0;
  double nll = 0, kl = 0;
  uint64_t scored = 0, agree = 0;
  FILE* lout = getenv("LOGP_OUT") ? std::fopen(getenv("LOGP_OUT"), "wb") : nullptr;
  FILE* lref = getenv("REF") ? std::fopen(getenv("REF"), "rb") : nullptr;
  FILE* dump = getenv("DUMP") ? std::fopen(getenv("DUMP"), "wb") : nullptr;
  CHECK((!getenv("REF") || lref) && (!getenv("DUMP") || dump));
  std::vector<float> lp, rp;
  std::vector<double> kls;
  const uint32_t V = (uint32_t) w->geo.n_vocab;
  for (uint32_t at = 0; at < P; at += S) {
    n = P - at < S ? P - at : S;
    if (!hy4_step(f, s, ids.data() + at, n, nll_mode ? n : 1, err)) std::fprintf(stderr, "%s\n", err), std::exit(1);
    for (uint32_t r = 0; nll_mode && r < n && at + r + 1 < P; r++) {
      const float* x = hy4_logits(f) + (uint64_t) r * V;
      double m = -INFINITY, z = 0;
      for (uint32_t v = 0; v < V; v++) m = std::fmax(m, x[v]);
      for (uint32_t v = 0; v < V; v++) z += std::exp(x[v] - m);
      const double row_nll = -(x[ids[at + r + 1]] - m - std::log(z));
      nll += row_nll, scored++;
      BenchRec rec = {0.0f, (float) row_nll, 0, -1};
      if (lout || lref || dump) {
        const double lz = m + std::log(z);
        lp.resize(V);
        for (uint32_t v = 0; v < V; v++) lp[v] = (float) (x[v] - lz);
        if (lout) CHECK(std::fwrite(lp.data(), 4, V, lout) == V);
        if (lref) {
          rp.resize(V);
          CHECK(std::fread(rp.data(), 4, V, lref) == V);
          double k = 0;
          uint32_t ta = 0, tb = 0;
          for (uint32_t v = 0; v < V; v++) {
            const double pr = std::exp((double) rp[v]);
            k += pr * ((double) rp[v] - (double) lp[v]);
            ta = rp[v] > rp[ta] ? v : ta, tb = lp[v] > lp[tb] ? v : tb;
          }
          kl += k, kls.push_back(k), agree += ta == tb;
          rec.kl = (float) std::max(k, 0.0), rec.ref_top = (int32_t) ta;
        }
        uint32_t top = 0;
        for (uint32_t v = 1; v < V; v++) top = x[v] > x[top] ? v : top;
        rec.top = (int32_t) top;
        if (dump) CHECK(std::fwrite(&rec, sizeof rec, 1, dump) == 1);
      }
    }
  }
  if (nll_mode) std::printf("NLL: %.5f over %llu tokens (%s cache)\n", nll / scored, (unsigned long long) scored,
                            getenv("KV_F32") ? "F32" : "Q8_0");
  if (lout) std::fclose(lout);
  if (dump) CHECK(std::fclose(dump) == 0);
  if (lref) {
    std::sort(kls.begin(), kls.end());
    double sd = 0;
    for (double k : kls) sd += (k - kl / scored) * (k - kl / scored);
    std::printf("KL(ref || run): mean %.5f (se %.5f), median %.5f, p99 %.5f; top-1 agreement %.2f%%\n", kl / scored,
                std::sqrt(sd / scored / scored), kls[kls.size() / 2], kls[kls.size() * 99 / 100], 100.0 * agree / scored);
    std::fclose(lref);
  }
  const double t2 = now();
  int32_t next = 0;
  uint64_t hash = 1469598103934665603ull, lhash = hash;
  CHECK(hy4_greedy(f, n - 1, 1, &next, err));  /* the step's last row: its one kept */
  const double t3 = now();
  uint32_t rounds = 0, accepted = 0, drafted = 0;
  const uint32_t max_drafts = hy4_dfly_max_drafts(f);
  const bool stats = getenv("STATS") != nullptr;  // (each draft reached: its acceptance by place and by probability)
  uint32_t reach[HY4_DFLY_MAX_DRAFTS] = {}, hit[HY4_DFLY_MAX_DRAFTS] = {}, bin_n[10] = {}, bin_hit[10] = {};
  for (uint32_t d = 0; d < D;) {
    if (!dfly) {
      CHECK(hy4_step(f, s, &next, 1, 1, err) && hy4_greedy(f, 0, 1, &next, err));
      hash = (hash ^ (uint64_t) next) * 1099511628211ull, d++;
      const uint8_t* lb = (const uint8_t*) hy4_logits(f);  // (the row's logits' bytes: its prompt's cache's bits too)
      for (uint64_t i = 0; i < (uint64_t) V * 4; i++) lhash = (lhash ^ lb[i]) * 1099511628211ull;
      continue;
    }
    int32_t tok[1 + HY4_DFLY_MAX_DRAFTS], pick[1 + HY4_DFLY_MAX_DRAFTS];
    float conf[HY4_DFLY_MAX_DRAFTS];
    const int k = hy4_seq_draft(f, s, next, max_drafts, 0.0f, getenv("CUM") ? (float) atof(getenv("CUM")) : 0.0f,
                                tok + 1, conf, err);
    CHECK(k >= 0);
    tok[0] = next;
    const uint32_t len = 1 + (uint32_t) k;
    CHECK(hy4_step_runs(f, &s, &len, 1, tok, err) && hy4_greedy(f, 0, len, pick, err));
    int a = 0;
    while (a < k && tok[1 + a] == pick[a]) a++;
    for (int j = 0; stats && j < k && j <= a; j++) {  // draft j reached (every one before it accepted)
      const int b = conf[j] >= 1.0f ? 9 : (int) (conf[j] * 10);
      reach[j]++, hit[j] += j < a, bin_n[b]++, bin_hit[b] += j < a;
    }
    if (k > a) CHECK(hy4_seq_rollback(s, (uint32_t) (k - a)));
    for (int j = 0; j <= a && d < D; j++, d++) hash = (hash ^ (uint64_t) pick[j]) * 1099511628211ull;
    next = pick[a];
    rounds++, accepted += (uint32_t) a, drafted += (uint32_t) k;
  }
  const double t4 = now();
  for (uint32_t j = 0; stats && j < max_drafts; j++)
    std::printf("draft %u: reached %u, accepted %u (%.0f%%)\n", j + 1, reach[j], hit[j], 100.0 * hit[j] / (reach[j] ? reach[j] : 1));
  for (int b = 0; stats && b < 10; b++)
    if (bin_n[b]) std::printf("p %.1f-%.1f: %u reached, %.0f%% accepted\n", b / 10.0, (b + 1) / 10.0, bin_n[b], 100.0 * bin_hit[b] / bin_n[b]);
  if (dfly)
    std::printf("drafted: %u rounds, %u drafts, %u accepted (%.2f a round, %.0f%%)\n", rounds, drafted, accepted,
                (double) accepted / rounds, 100.0 * accepted / (drafted ? drafted : 1));
  std::printf("prompt: %u tokens in %.2f s (%.1f tok/s)\ndecode: %u tokens in %.2f s (%.2f tok/s, %.1f ms a token); "
              "ids hash %016llx\n", P, t2 - t1, P / (t2 - t1), D, t4 - t3, D / (t4 - t3), 1000 * (t4 - t3) / D,
              (unsigned long long) hash);
  if (!dfly) std::printf("logits hash %016llx (the plain decode's rows)\n", (unsigned long long) lhash);
  if (const char* po = getenv("PICKS_OUT")) {
    const uint64_t* pk = hy4_forward_picks(f);
    CHECK(pk != nullptr);
    FILE* pf = std::fopen(po, "wb");
    CHECK(pf && std::fwrite(pk, 8, n_picks, pf) == n_picks && std::fclose(pf) == 0);
    uint64_t total = 0;
    for (size_t i = 0; i < n_picks; i++) total += pk[i];
    std::printf("picks: %llu to %s\n", (unsigned long long) total, po);
  }
  hy4_seq_destroy(s);
  hy4_forward_destroy(f);
  if (ledger) {
    CHECK(ledger_taken(ledger) == 0);
    ledger_destroy(ledger);
  }
  hy4_weights_destroy(w);
  gguf_destroy(g);
  return 0;
}
