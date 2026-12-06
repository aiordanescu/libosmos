// the recur module's R5-A ops (include/osmos/gpu/recur_ops.h; #93's test_recur_ops_gpu, moved) against the reference's
// own math (math_ops.py, run on the CPU in F32 by tools/convert/recur_cases.py, ~/osmos-oracle/recur-cases/r5a): the
// adapter's real weights at the model's sizes. F32 against F32, other summation orders: kExactRel - and each case's
// mutation (the formula a kernel must not compute) off by far more. against the C reference (osmos/recur/ref.h, the
// kernels' order): lora_add's and LoopCD's bits; the entry's within kExactRel (its tanhf each library's). then
// the properties: a token's bits the same alone or batched, in place or not, zero gates the anchor itself, the
// adapter added onto y (not over it)
#include <algorithm>
#include <cstdlib>
#include <cstring>

#include "q4x_ref.h"

extern "C" {
#include "osmos/gpu/recur_ops.h"
#include "osmos/recur/ref.h"
#include "osmos/gpu/mm.h"
}

static const char* kCases = "%s/osmos-oracle/recur-cases/r5a";

static Ref in(const char* c, const char* a) { return ref(std::string(c) + "/" + a, kCases); }

static bool same_bits(const std::vector<float>& a, const std::vector<float>& b) {
  return a.size() == b.size() && !std::memcmp(a.data(), b.data(), a.size() * sizeof(float));
}

// a formula's mutation off by a hundred times the tolerance at least: the case tells them apart (entry's swap moves
// only the small gm delta term: ~1.6e-3)
constexpr double kMutationRel = 100 * kExactRel;
static void mutation_fails(const char* what, const std::vector<float>& got, const Ref& mut) {
  double num = 0, den = 0;
  for (size_t i = 0; i < got.size(); i++) num += (got[i] - mut.v[i]) * (double) (got[i] - mut.v[i]), den += (double) mut.v[i] * mut.v[i];
  const double rel = std::sqrt(num / (den > 0 ? den : 1));
  std::printf("  %-34s mutation off by rel L2 %.2e\n", what, rel);
  CHECK(rel > kMutationRel);
}

static std::vector<float> entry_run(const Ref& anchor, const Ref& s, float* gs, float* gm, float* a, float* b,
                                    uint32_t hc, uint32_t d, uint32_t rank, uint32_t t0, uint32_t n, bool in_place) {
  const size_t row = (size_t) hc * d;
  float* da = dev_from(std::vector<float>(anchor.v.begin() + t0 * row, anchor.v.begin() + (t0 + n) * row));
  float* ds = dev_from(std::vector<float>(s.v.begin() + t0 * row, s.v.begin() + (t0 + n) * row));
  float* scratch = dev_alloc<float>(recur_entry_r5a_scratch((uint64_t) n * hc, rank));
  float* out = in_place ? ds : dev_alloc<float>(n * row);
  CHECK(recur_entry_r5a(da, ds, gs, gm, a, b, hc, d, rank, n, scratch, out, nullptr));
  auto v = host_of(out, n * row);
  hipFree(da), hipFree(ds), hipFree(scratch);
  if (!in_place) hipFree(out);
  return v;
}

static void entry_case(const char* c, bool mutation) {
  const Ref anchor = in(c, "anchor"), s = in(c, "s"), gs = in(c, "gs"), gm = in(c, "gm"), a = in(c, "a"), b = in(c, "b");
  const uint32_t d = (uint32_t) anchor.ne[0], hc = (uint32_t) anchor.ne[1], n = (uint32_t) anchor.ne[2];
  const uint32_t rank = (uint32_t) a.ne[0];
  float *dgs = dev_from(gs.v), *dgm = dev_from(gm.v), *dA = dev_from(a.v), *dB = dev_from(b.v);
  const auto got = entry_run(anchor, s, dgs, dgm, dA, dB, hc, d, rank, 0, n, false);
  held((std::string(c) + " (WorkspaceEntry)").c_str(), got, in(c, "out"), 1.0, kExactRel);
  std::vector<float> cpu(got.size());
  CHECK(recur_ref_entry_r5a(anchor.v.data(), s.v.data(), gs.v.data(), gm.v.data(), a.v.data(), b.v.data(), hc, d, rank,
                            n, cpu.data()));
  double num = 0, den = 0;  // the C reference: the same sums, tanhf each library's (an ulp a gate, cancellation aside)
  for (size_t i = 0; i < got.size(); i++) num += (got[i] - cpu[i]) * (double) (got[i] - cpu[i]), den += (double) cpu[i] * cpu[i];
  std::printf("  %-34s the C reference: rel L2 %.2e\n", c, std::sqrt(num / den));
  CHECK(std::sqrt(num / den) < kExactRel);
  if (mutation) mutation_fails("entry, the pair's halves swapped", got, in(c, "mut_swap"));
  CHECK(same_bits(entry_run(anchor, s, dgs, dgm, dA, dB, hc, d, rank, 0, n, true), got));
  std::vector<float> alone;
  for (uint32_t t = 0; t < n; t++) {
    const auto one = entry_run(anchor, s, dgs, dgm, dA, dB, hc, d, rank, t, 1, false);
    alone.insert(alone.end(), one.begin(), one.end());
  }
  CHECK(same_bits(alone, got));
  std::printf("  %-34s in place and token by token: the same bits\n", c);
  if (mutation) {  // zero gates: the anchor itself, bit for bit (the reference's short circuit, which the forward takes)
    float *z0 = dev_from(std::vector<float>(gs.v.size(), 0.0f)), *z1 = dev_from(std::vector<float>(gm.v.size(), 0.0f));
    CHECK(same_bits(entry_run(anchor, s, z0, z1, dA, dB, hc, d, rank, 0, n, false), anchor.v));
    std::printf("  %-34s zero gates: the anchor's bits\n", c);
    hipFree(z0), hipFree(z1);
  }
  hipFree(dgs), hipFree(dgm), hipFree(dA), hipFree(dB);
}

static void cd_case(const char* c, float omega, bool mutation) {
  const Ref fin = in(c, "fin"), ref_ = in(c, "ref");
  const uint32_t d = (uint32_t) fin.ne[0], rows = (uint32_t) fin.ne[1];
  float *df = dev_from(fin.v), *dr = dev_from(ref_.v), *out = dev_alloc<float>(fin.v.size());
  CHECK(recur_cd(df, dr, omega, rows, d, out, nullptr));
  const auto got = host_of(out, fin.v.size());
  held((std::string(c) + " (LoopCD-Hidden)").c_str(), got, in(c, "out"), 1.0, kExactRel);
  std::vector<float> cpu(got.size());
  CHECK(recur_ref_cd(fin.v.data(), ref_.v.data(), omega, rows, d, cpu.data()));
  CHECK(same_bits(cpu, got));
  std::printf("  %-34s the C reference's bits\n", c);
  if (mutation) mutation_fails("LoopCD, omega's sign flipped", got, in(c, "mut_sign"));
  CHECK(recur_cd(df, dr, omega, rows, d, df, nullptr));
  CHECK(same_bits(host_of(df, fin.v.size()), got));
  std::printf("  %-34s in place: the same bits\n", c);
  hipFree(df), hipFree(dr), hipFree(out);
}

static std::vector<float> lora_run(const RecurLoraDev& l, const std::vector<float>& x, bool x16, uint32_t t0, uint32_t n,
                                   const std::vector<float>& y0) {
  const uint32_t cols = l.groups * l.in, wide = l.groups * l.out;
  float* dx = dev_from(std::vector<float>(x.begin() + (size_t) t0 * cols, x.begin() + (size_t) (t0 + n) * cols));
  float* dy = dev_from(std::vector<float>(y0.begin() + (size_t) t0 * wide, y0.begin() + (size_t) (t0 + n) * wide));
  float* mid = dev_alloc<float>((size_t) n * l.groups * l.rank);
  void* d16 = nullptr;
  if (x16) {  // wo_a's input: mm_x16's tiles (the values f16 already: exact)
    int32_t* ov = dev_alloc<int32_t>(1);
    d16 = dev_alloc<uint16_t>((size_t) (n + MM_TILE - 1) / MM_TILE * MM_TILE * cols);
    CHECK(hipMemset(ov, 0, 4) == hipSuccess && mm_x16(dx, cols, n, cols, d16, ov, nullptr));
    int32_t flag = 1;
    CHECK(hipMemcpy(&flag, ov, 4, hipMemcpyDeviceToHost) == hipSuccess && flag == 0);
    hipFree(ov);
  }
  CHECK(recur_lora_add(&l, x16 ? nullptr : dx, cols, d16, n, mid, dy, wide, nullptr));
  auto v = host_of(dy, (size_t) n * wide);
  hipFree(dx), hipFree(dy), hipFree(mid), hipFree(d16);
  return v;
}

static void lora_case(const char* site, bool x16, uint32_t groups) {
  const std::string c = std::string("lora_") + site;
  const Ref x = in(c.c_str(), "x"), a = in(c.c_str(), "a"), b = in(c.c_str(), "b");
  const uint32_t rank = (uint32_t) a.ne[0], in_ = (uint32_t) a.ne[1], out = (uint32_t) b.ne[0];
  const uint32_t n = (uint32_t) x.ne[1];
  const RecurLoraDev l = {dev_from(a.v), dev_from(b.v), in_, out, rank, groups, 2.0f};
  const std::vector<float> zero((size_t) n * groups * out, 0.0f);
  const auto got = lora_run(l, x.v, x16, 0, n, zero);
  held((c + (x16 ? " (x16, grouped)" : "")).c_str(), got, in(c.c_str(), "delta"), 1.0, kExactRel);
  std::vector<float> xr = x.v, cpu = zero;  // the C reference on the values the kernel reads (x16: f16)
  if (x16)
    for (float& v : xr) v = (float) (_Float16) v;
  const RecurLoraDev host = {a.v.data(), b.v.data(), in_, out, rank, groups, 2.0f};
  CHECK(recur_ref_lora_add(&host, xr.data(), groups * in_, n, cpu.data(), groups * out));
  CHECK(same_bits(cpu, got));
  std::printf("  %-34s the C reference's bits\n", c.c_str());
  mutation_fails((c + ", scale 1").c_str(), got, in(c.c_str(), "mut_scale"));
  std::vector<float> alone;
  for (uint32_t t = 0; t < n; t++) {
    const auto one = lora_run(l, x.v, x16, t, 1, zero);
    alone.insert(alone.end(), one.begin(), one.end());
  }
  CHECK(same_bits(alone, got));
  // added onto y: y0 + delta, the delta's own bits (y = y + scale acc: with y0 0 that is the delta)
  std::vector<float> y0(zero.size());
  for (size_t i = 0; i < y0.size(); i++) y0[i] = std::sin((float) i) * 3.0f;
  const auto onto = lora_run(l, x.v, x16, 0, n, y0);
  for (size_t i = 0; i < y0.size(); i++) CHECK(onto[i] == y0[i] + got[i]);
  std::printf("  %-34s token by token the same bits; added onto y\n", c.c_str());
  hipFree((void*) l.a), hipFree((void*) l.b);
}

int main() {
  std::printf("[test_recur_ops_gpu] start\n");
  int ndev = 0;
  if (hipGetDeviceCount(&ndev) != hipSuccess || !ndev) return std::printf("[test_recur_ops_gpu] skipped: no GPU\n"), 77;
  Ref probe;
  if (!ref_read("entry/out", &probe, kCases))
    return std::printf("[test_recur_ops_gpu] skipped: no cases (tools/convert/recur_cases.py --out %s)\n", kCases),
           77;
  entry_case("entry", true);
  entry_case("entry_p2", false);
  cd_case("cd_0.3", 0.3f, true);
  cd_case("cd_0.5", 0.5f, false);
  for (const char* site : {"wq_a", "wkv", "wq_b", "wo_b", "w1", "w3", "w2"}) lora_case(site, false, 1);
  lora_case("wo_a", true, 8);
  {  // refusals: nothing queued for a shape the kernels do not take
    const RecurLoraDev bad = {(const float*) 16, (const float*) 16, 8, 8, 12, 1, 2.0f};  // a rank not a power of two
    float y[8];
    CHECK(!recur_lora_add(&bad, y, 8, nullptr, 1, y, y, 8, nullptr));
    CHECK(!recur_entry_r5a(y, y, y, y, y, y, 4, 8, 3, 1, y, y, nullptr));
    CHECK(!recur_cd(y, y, 0.3f, 0, 8, y, nullptr));
    std::printf("  refused: a rank not a power of two, no rows\n");
  }
  std::printf("[test_recur_ops_gpu] ok\n");
  return 0;
}
