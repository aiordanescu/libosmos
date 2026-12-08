// tools/bench/recur_hc_bench.hip - the q4x bridges' kernels at Loop4-HC v3.0's shapes on Qwen4-35B-A3B (4 streams of
// 2048, rank 128, query 64): recur_hist's entry (two norms, input 2 hc d) and mixer (input hc d) over K candidates,
// and alesha-v3's gated entry and mixer (recur_v3_entry, recur_v3_mixer: the same low-rank product), timed a call at
// a time (hipEvents, after warm-up). a Loop4-HC T=3 step: the entry on passes 1 and 2 (K 2, 3) and 4 mixers on each
// (K 2, 3) - 10 recur_hist calls. --check: each call's bits against the CPU reference's (osmos/recur/ref.h) for every
// n timed up to --check-max rows (the reference is slow: a 2048-row check takes minutes)
//   recur_hc_bench [--n 1,2,4,2048] [--reps 50] [--check] [--check-max 64]
#include <hip/hip_runtime.h>

#include <vector>

#include "bench_common.h"

extern "C" {
#include "osmos/gpu/recur_bridge_ops.h"
#include "osmos/recur/ref.h"
}

#define CK(x)                                                         \
  do {                                                                \
    if (!(x)) {                                                       \
      fprintf(stderr, "recur_hc_bench: %s failed (line %d)\n", #x, __LINE__); \
      exit(1);                                                        \
    }                                                                 \
  } while (0)

static constexpr uint32_t HC = 4, Dd = 2048, D = HC * Dd, RANK = 128, Q = RECUR_QUERY, KMAX = 3;

static uint64_t rng = 0x9e3779b97f4a7c15ull;
static float uni(float scale) {
  rng = rng * 6364136223846793005ull + 1442695040888963407ull;
  return ((float) ((rng >> 40) & 0xffffff) / 16777216.0f - 0.5f) * 2.0f * scale;
}
static std::vector<float> fill(size_t n, float scale, float offset = 0.0f) {
  std::vector<float> v(n);
  for (auto& x : v) x = offset + uni(scale);
  return v;
}
static float* up(const std::vector<float>& h) {
  float* p = nullptr;
  CK(hipMalloc(&p, h.size() * 4) == hipSuccess);
  CK(hipMemcpy(p, h.data(), h.size() * 4, hipMemcpyHostToDevice) == hipSuccess);
  return p;
}

struct Host {  // one bridge's weights on the host (the reference's) and the device
  std::vector<float> q, k, qh, bias, n1, n2, a, b, g1, g2;
  RecurHistDev hh, hd;
};
static void make_hist(Host& w, bool entry) {
  const uint32_t in = entry ? 2 * D : D;
  w.q = fill((size_t) D * Q, 1.0f / 45.0f), w.k = fill((size_t) D * Q, 1.0f / 45.0f), w.qh = fill(HC * Q, 0.3f);
  w.bias = fill(8 * HC, 0.5f), w.n1 = fill(D, 0.1f, 1.0f), w.a = fill((size_t) in * RANK, 1.0f / 128.0f);
  w.b = fill((size_t) RANK * D, 1.0f / 11.0f), w.g1 = fill(D, 0.2f), w.g2 = fill(D, 0.2f);
  if (entry) w.n2 = fill(D, 0.1f, 1.0f);
  w.hh = {w.q.data(), w.k.data(), w.qh.data(), w.bias.data(), w.n1.data(), entry ? w.n2.data() : nullptr,
          w.a.data(),  w.b.data(), w.g1.data(), w.g2.data(), HC, Dd, RANK};
  w.hd = {up(w.q), up(w.k), up(w.qh), up(w.bias), up(w.n1), entry ? up(w.n2) : nullptr, up(w.a), up(w.b), up(w.g1),
          up(w.g2), HC, Dd, RANK};
}

static std::vector<uint32_t> parse_list(const char* s) {
  std::vector<uint32_t> v;
  for (const char* p = s; *p;) {
    v.push_back((uint32_t) strtoul(p, (char**) &p, 10));
    if (*p == ',') p++;
  }
  return v;
}

int main(int argc, char** argv) {
  std::vector<uint32_t> ns = {1, 2, 4, 2048};
  int reps = 50;
  bool check = false;
  uint32_t check_max = 64;
  for (int i = 1; i < argc; i++) {
    if (!strcmp(argv[i], "--n") && i + 1 < argc) ns = parse_list(argv[++i]);
    else if (!strcmp(argv[i], "--reps") && i + 1 < argc) reps = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--check")) check = true;
    else if (!strcmp(argv[i], "--check-max") && i + 1 < argc) check_max = (uint32_t) atoi(argv[++i]);
    else {
      fprintf(stderr, "usage: recur_hc_bench [--n 1,2,4,2048] [--reps 50] [--check] [--check-max 64]\n");
      return 2;
    }
  }
  int dev_n = 0;
  if (hipGetDeviceCount(&dev_n) != hipSuccess || dev_n < 1) {
    fprintf(stderr, "recur_hc_bench: no GPU\n");
    return 77;
  }
  uint32_t nmax = 0;
  for (uint32_t n : ns) nmax = n > nmax ? n : nmax;
  Host entry, mixer;
  make_hist(entry, true), make_hist(mixer, false);
  // alesha-v3's gated bridges at the same widths (entry: norms s and a, input 2 hc d; mixer: input hc d)
  RecurGatedDev ve = {entry.hd.norm1, entry.hd.norm2, entry.hd.a, entry.hd.b, entry.hd.g1, entry.hd.g2, HC, Dd, RANK,
                      true, true};
  RecurGatedDev vm = {mixer.hd.norm1, nullptr, mixer.hd.a, mixer.hd.b, mixer.hd.g1, mixer.hd.g2, HC, Dd, RANK, false, true};
  std::vector<std::vector<float>> rows;
  std::vector<float*> drows;
  for (uint32_t j = 0; j < KMAX; j++) rows.push_back(fill((size_t) nmax * D, 2.0f)), drows.push_back(up(rows.back()));
  float *scratch = nullptr, *out = nullptr;
  CK(hipMalloc(&scratch, recur_bridge_scratch(nmax, HC, Dd, 2 * D, RANK) * 4) == hipSuccess);
  CK(hipMalloc(&out, (size_t) nmax * D * 4) == hipSuccess);
  hipEvent_t e0, e1;
  CK(hipEventCreate(&e0) == hipSuccess && hipEventCreate(&e1) == hipSuccess);
  int bad = 0;
  printf("recur_hc_bench: hc %u d %u rank %u query %u; ms a call (median of %d)\n", HC, Dd, RANK, Q, reps);
  printf("%6s %10s %10s %10s %10s %10s %10s %12s\n", "n", "entry K2", "entry K3", "mixer K2", "mixer K3", "v3 entry",
         "v3 mixer", "L4HC T3 step");
  for (uint32_t n : ns) {
    double ms[6];
    for (int c = 0; c < 6; c++) {
      const bool hist = c < 4, is_entry = c == 0 || c == 1 || c == 4;
      const uint32_t K = c == 0 || c == 2 ? 2 : 3;
      const RecurHistDev* h = is_entry ? &entry.hd : &mixer.hd;
      const float* prev[2] = {drows[1], drows[2]};
      auto call = [&]() {
        if (hist) CK(recur_hist(h, drows[0], prev, K, n, nullptr, scratch, out, nullptr));
        else if (is_entry) CK(recur_v3_entry(&ve, drows[0], drows[1], n, scratch, out, nullptr));
        else CK(recur_v3_mixer(&vm, drows[0], drows[1], n, scratch, out, nullptr));
      };
      const int r = n >= 512 ? (reps < 10 ? reps : 10) : reps;
      for (int w = 0; w < 3; w++) call();
      std::vector<double> t;
      for (int k = 0; k < r; k++) {
        CK(hipEventRecord(e0, nullptr) == hipSuccess);
        call();
        CK(hipEventRecord(e1, nullptr) == hipSuccess && hipEventSynchronize(e1) == hipSuccess);
        float x = 0.0f;
        CK(hipEventElapsedTime(&x, e0, e1) == hipSuccess);
        t.push_back(x);
      }
      std::sort(t.begin(), t.end());
      ms[c] = bench_quantile(t, 0.5);
      if (check && hist && n <= check_max) {
        std::vector<float> got((size_t) n * D), ref((size_t) n * D);
        CK(hipMemcpy(got.data(), out, got.size() * 4, hipMemcpyDeviceToHost) == hipSuccess);
        const float* hp[2] = {rows[1].data(), rows[2].data()};
        const Host& w = is_entry ? entry : mixer;
        CK(recur_ref_hist(&w.hh, rows[0].data(), hp, K, n, nullptr, ref.data()));
        const bool same = !memcmp(got.data(), ref.data(), got.size() * 4);
        if (!same) {
          size_t at = 0;
          while (at < got.size() && !memcmp(&got[at], &ref[at], 4)) at++;
          printf("  CHECK n %u %s K %u: bits differ (first at %zu: %.9g vs %.9g)\n", n, is_entry ? "entry" : "mixer", K,
                 at, got[at], ref[at]);
          bad++;
        }
      }
      if (check && !hist && n <= check_max) {
        std::vector<float> got((size_t) n * D), ref((size_t) n * D);
        CK(hipMemcpy(got.data(), out, got.size() * 4, hipMemcpyDeviceToHost) == hipSuccess);
        RecurGatedDev g = is_entry ? ve : vm;
        const Host& w = is_entry ? entry : mixer;
        g.norm1 = w.n1.data(), g.norm2 = is_entry ? w.n2.data() : nullptr, g.a = w.a.data(), g.b = w.b.data();
        g.g1 = w.g1.data(), g.g2 = w.g2.data();
        CK(is_entry ? recur_ref_v3_entry(&g, rows[0].data(), rows[1].data(), n, ref.data())
                    : recur_ref_v3_mixer(&g, rows[0].data(), rows[1].data(), n, ref.data()));
        if (memcmp(got.data(), ref.data(), got.size() * 4)) {
          printf("  CHECK n %u v3 %s: bits differ\n", n, is_entry ? "entry" : "mixer");
          bad++;
        }
      }
    }
    const double step = ms[0] + ms[1] + 4 * (ms[2] + ms[3]);
    printf("%6u %10.4f %10.4f %10.4f %10.4f %10.4f %10.4f %12.3f\n", n, ms[0], ms[1], ms[2], ms[3], ms[4], ms[5], step);
  }
  if (check) printf("check: %s\n", bad ? "FAILED" : "every checked call's bits the reference's");
  return bad ? 1 : 0;
}
