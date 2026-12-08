// the recur module's R5-A ops (include/osmos/gpu/recur_ops.h; #93's test_recur_ops_gpu, moved) against the reference's
// own math (math_ops.py, run on the CPU in F32 by tools/convert/recur_cases.py, ~/osmos-oracle/recur-cases/r5a): the
// adapter's real weights at the model's sizes. F32 against F32, other summation orders: kExactRel - and each case's
// mutation (the formula a kernel must not compute) off by far more. against the C reference (osmos/recur/ref.h, the
// kernels' order): lora_add's and LoopCD's bits; the entry's within kExactRel (its tanhf each library's). then
// the properties: a token's bits the same alone or batched, in place or not, zero gates the anchor itself, the
// adapter added onto y (not over it)
#include <algorithm>
#include <cmath>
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

static float synth_rnd(unsigned* s) { return (float) ((*s = *s * 1103515245u + 12345u) >> 8 & 0xffff) / 32768.0f - 1.0f; }

// self-contained GPU vs C-ref parity (incl. non-default stream) and adversarial refusals: runs on any GPU without oracle files
static void self_contained_checks() {
  unsigned seed = 42;
  auto vec = [&](size_t n, float sc) {
    std::vector<float> v(n);
    for (float& f : v) f = synth_rnd(&seed) * sc;
    return v;
  };
  hipStream_t s2 = nullptr;
  CHECK(hipStreamCreate(&s2) == hipSuccess);
  // 1. recur_lora_add & recur_lora_add_cap across decode split, tight mid, tiled16 prefill, tail n/in/out, F32 & x16
  {
    struct Shape { uint32_t n, in, out, rank, groups, pad_x, pad_y; bool x16, cap; };
    const Shape cases[] = {
        {1,  128,   48,  16, 1, 0,  0, false, true},   // split decode TN=1, narrow_add
        {2,  128,   48,  16, 1, 7,  5, false, true},   // split decode TN=2, padded strides
        {3,   70,  100,  16, 1, 0,  0, false, true},   // split decode TN=3 (in TN=4), non-mult-16 in
        {4,  128,  128,  16, 8, 0,  0, true,  true},   // split decode TN=4, grouped x16
        {1,   64, 8448,  16, 1, 0,  0, false, true},   // split decode TN=1, wide out >= 8192
        {2,   64, 8448,  16, 1, 0,  0, false, true},   // split decode TN=2, wide out >= 8192
        {3,   64, 8448,  16, 1, 0,  0, false, true},   // split decode TN=4, wide out >= 8192
        {1,   64,   48,   8, 2, 0,  0, false, true},   // split decode rank=8 (pb=2)
        {1,   64,   48,   1, 1, 0,  0, false, true},   // split decode rank=1 (pb=16)
        {2,   64,   48,  64, 1, 0,  0, false, true},   // split decode rank=64 (parts=4)
        {1,   64,   48, 256, 1, 0,  0, false, true},   // rank=256 (parts=1 -> non-split fallback)
        {1,   64,   48,  16, 1, 0,  0, false, false},  // tight mid n=1
        {5,   64,   48,  16, 4, 0,  0, true,  false},  // tight mid n=5, grouped x16
        {8,   64,   48,  16, 1, 0,  0, false, true},   // prefill tiled16 exact n=8
        {15,  70,  100,  16, 1, 5,  3, false, false},  // prefill tiled16 tail n=15, tail in=70, padded strides
        {16, 128,  128,  16, 4, 0,  0, true,  true},   // prefill tiled16 exact n=16, coalesced x16
        {17, 128,  260,  16, 4, 0,  0, true,  false},  // prefill tiled16 tail n=17, coalesced x16
        {17,  12,   32,  16, 4, 0,  0, true,  false},  // prefill tiled16 unaligned in=12 (xts=48%16==0) x16 fallback
        {33, 256, 8448,  16, 1, 0,  0, false, true},   // prefill tiled16 n=33, wide out >= 8192
        {17,  70,   64,  32, 2, 0,  0, false, true},   // prefill rank!=16 fallback + tiled add TN=8
    };
    int32_t* ov = dev_alloc<int32_t>(1);
    for (const auto& c : cases) {
      const uint32_t xw = c.groups * c.in, yw = c.groups * c.out, xs = xw + c.pad_x, ys = yw + c.pad_y;
      const auto a = vec((size_t) c.groups * c.in * c.rank, 0.2f), b = vec((size_t) c.groups * c.rank * c.out, 0.2f);
      const auto x = vec((size_t) c.n * xs, 0.5f), y0 = vec((size_t) c.n * ys, 1.0f);
      float *da = dev_from(a), *db = dev_from(b), *dx = dev_from(x), *dy = dev_from(y0);
      const uint64_t cap = c.cap ? (uint64_t) c.n * c.groups * RECUR_RANK_MAX : (uint64_t) c.n * c.groups * c.rank;
      float* mid = dev_alloc<float>(cap);
      const RecurLoraDev dl = {da, db, c.in, c.out, c.rank, c.groups, 2.0f};
      const RecurLoraDev hl = {a.data(), b.data(), c.in, c.out, c.rank, c.groups, 2.0f};
      if (c.x16) {
        void* d16 = dev_alloc<uint16_t>((size_t) (c.n + MM_TILE - 1) / MM_TILE * MM_TILE * xw);
        CHECK(hipMemsetAsync(ov, 0, 4, s2) == hipSuccess && mm_x16(dx, xw, c.n, xs, d16, ov, s2));
        CHECK(c.cap ? recur_lora_add_cap(&dl, nullptr, 0, d16, c.n, mid, cap, dy, ys, s2)
                    : recur_lora_add(&dl, nullptr, 0, d16, c.n, mid, dy, ys, s2));
        CHECK(hipStreamSynchronize(s2) == hipSuccess);
        const auto got = host_of(dy, y0.size());
        std::vector<float> xr = x, cpu = y0;
        for (float& v : xr) v = (float) (_Float16) v;
        CHECK(recur_ref_lora_add(&hl, xr.data(), xs, c.n, cpu.data(), ys));
        CHECK(same_bits(cpu, got));
        (void) hipFree(d16);
      } else {
        CHECK(c.cap ? recur_lora_add_cap(&dl, dx, xs, nullptr, c.n, mid, cap, dy, ys, s2)
                    : recur_lora_add(&dl, dx, xs, nullptr, c.n, mid, dy, ys, s2));
        CHECK(hipStreamSynchronize(s2) == hipSuccess);
        const auto got = host_of(dy, y0.size());
        std::vector<float> cpu = y0;
        CHECK(recur_ref_lora_add(&hl, x.data(), xs, c.n, cpu.data(), ys));
        CHECK(same_bits(cpu, got));
      }
      (void) hipFree(da), (void) hipFree(db), (void) hipFree(dx), (void) hipFree(dy), (void) hipFree(mid);
    }
    (void) hipFree(ov);
  }
  // 2. recur_entry_r5a (rank=16 and tiled rank=128, rows<32 and rows>=32, odd/even d, in-place) and recur_cd on s2
  {
    struct EShape { uint32_t n, hc, d, rank; bool in_place; };
    const EShape ecases[] = {
        {1,  4, 128, 128, false},  // decode rank=128 rows=4 (<32), out_tiled<1>
        {3,  4,  70, 128, true},   // rank=128 rows=12 (<32), non-mult-32 d, in-place
        {5,  4, 128,  16, false},  // general rank=16 fallback, out_tiled<8> tail
        {9,  4, 128, 128, false},  // prefill rank=128 rows=36 (>=32), out_tiled<8> tail
        {17, 4,  70, 128, true},   // prefill rank=128 rows=68 (>=32), odd-ish d=70, in-place
    };
    for (const auto& c : ecases) {
      const size_t n_el = (size_t) c.n * c.hc * c.d;
      const auto an = vec(n_el, 2.0f), s = vec(n_el, 0.7f);
      const auto gs = vec((size_t) c.hc * c.d, 0.5f), gm = vec((size_t) c.hc * c.d, 0.3f);
      const auto ea = vec((size_t) 2 * c.d * c.rank, 0.1f), eb = vec((size_t) c.rank * c.d, 0.1f);
      float *dan = dev_from(an), *ds = dev_from(s), *dgs = dev_from(gs), *dgm = dev_from(gm);
      float *dea = dev_from(ea), *deb = dev_from(eb);
      float* dout = c.in_place ? ds : dev_alloc<float>(n_el);
      float* scr = dev_alloc<float>(recur_entry_r5a_scratch((uint64_t) c.n * c.hc, c.rank));
      CHECK(recur_entry_r5a(dan, ds, dgs, dgm, dea, deb, c.hc, c.d, c.rank, c.n, scr, dout, s2));
      CHECK(hipStreamSynchronize(s2) == hipSuccess);
      const auto got_e = host_of(dout, n_el);
      std::vector<float> cpu_e(n_el);
      CHECK(recur_ref_entry_r5a(an.data(), s.data(), gs.data(), gm.data(), ea.data(), eb.data(), c.hc, c.d, c.rank, c.n,
                                cpu_e.data()));
      double num = 0, den = 0;
      for (size_t i = 0; i < got_e.size(); i++)
        num += (double) (got_e[i] - cpu_e[i]) * (got_e[i] - cpu_e[i]), den += (double) cpu_e[i] * cpu_e[i];
      CHECK(std::sqrt(num / den) < kExactRel);
      // batch invariance: row 0 alone produces the exact same bits as row 0 in the batch (incl. tanhf)
      if (!c.in_place && c.n > 1) {
        float* dout1 = dev_alloc<float>((size_t) c.hc * c.d);
        CHECK(recur_entry_r5a(dan, ds, dgs, dgm, dea, deb, c.hc, c.d, c.rank, 1, scr, dout1, s2));
        CHECK(hipStreamSynchronize(s2) == hipSuccess);
        const auto got1 = host_of(dout1, (size_t) c.hc * c.d);
        CHECK(!std::memcmp(got1.data(), got_e.data(), got1.size() * sizeof(float)));
        (void) hipFree(dout1);
      }
      if (!c.in_place) {
        CHECK(recur_cd(dan, ds, 0.3f, (uint64_t) c.n * c.hc, c.d, dout, s2));
        CHECK(hipStreamSynchronize(s2) == hipSuccess);
        const auto got_cd = host_of(dout, n_el);
        std::vector<float> cpu_cd(n_el);
        CHECK(recur_ref_cd(an.data(), s.data(), 0.3f, (uint64_t) c.n * c.hc, c.d, cpu_cd.data()));
        CHECK(same_bits(cpu_cd, got_cd));
        (void) hipFree(dout);
      }
      (void) hipFree(dan), (void) hipFree(ds), (void) hipFree(dgs), (void) hipFree(dgm);
      (void) hipFree(dea), (void) hipFree(deb), (void) hipFree(scr);
    }
  }
  CHECK(hipStreamDestroy(s2) == hipSuccess);
  // 3. adversarial refusals: nothing queued for invalid shapes, non-finite scalars, overflows, or both x and x16 set
  {
    const RecurLoraDev bad_r = {(const float*) 16, (const float*) 16, 8, 8, 12, 1, 2.0f};
    const RecurLoraDev ok_l = {(const float*) 16, (const float*) 16, 16, 16, 8, 1, 2.0f};
    const RecurLoraDev nan_l = {(const float*) 16, (const float*) 16, 16, 16, 8, 1, NAN};
    const RecurLoraDev inf_l = {(const float*) 16, (const float*) 16, 16, 16, 8, 1, INFINITY};
    const RecurLoraDev ovf_l = {(const float*) 16, (const float*) 16, 1u << 20, 16, 8, 1u << 16, 2.0f};
    float y[16];
    CHECK(!recur_lora_add(&bad_r, y, 8, nullptr, 1, y, y, 8, nullptr));
    CHECK(!recur_lora_add_cap(&ok_l, y, 16, nullptr, 1, y, 7, y, 16, nullptr));  // mid_cap < n * groups * rank
    CHECK(!recur_lora_add(&ok_l, y, 0, y, 1, y, y, 16, nullptr));   // both x and x16 set (previously bypassed xs check!)
    CHECK(!recur_lora_add(&ok_l, y, 16, y, 1, y, y, 16, nullptr));  // both x and x16 mutually exclusive
    CHECK(!recur_lora_add(&nan_l, y, 16, nullptr, 1, y, y, 16, nullptr));
    CHECK(!recur_lora_add(&inf_l, y, 16, nullptr, 1, y, y, 16, nullptr));
    CHECK(!recur_lora_add(&ovf_l, y, UINT32_MAX, nullptr, 1, y, y, UINT32_MAX, nullptr));
    CHECK(!recur_lora_add(&ok_l, y, 16, nullptr, 65536, y, y, 16, nullptr));  // gridDim.y > 65535
    CHECK(!recur_entry_r5a(y, y, y, y, y, y, 4, 8, 3, 1, y, y, nullptr));
    CHECK(!recur_entry_r5a(y, y, y, y, y, y, 4, 8, 8, 16384, y, y, nullptr));        // n * hc = 65536 > 65535
    CHECK(!recur_entry_r5a(y, y, y, y, y, y, 1, (1u << 31), 8, 1, y, y, nullptr));   // 2 * d overflows u32
    CHECK(!recur_cd(y, y, 0.3f, 0, 8, y, nullptr));
    CHECK(!recur_cd(y, y, NAN, 1, 8, y, nullptr));
    CHECK(!recur_cd(y, y, INFINITY, 1, 8, y, nullptr));
    std::printf("  self-contained GPU vs C ref (incl. non-default stream) and adversarial refusals ok\n");
  }
}

int main() {
  std::printf("[test_recur_ops_gpu] start\n");
  int ndev = 0;
  if (hipGetDeviceCount(&ndev) != hipSuccess || !ndev) return std::printf("[test_recur_ops_gpu] skipped: no GPU\n"), 77;
  self_contained_checks();
  Ref probe;
  if (!ref_read("entry/out", &probe, kCases)) {
    std::printf("  oracle cases skipped (none at ~/osmos-oracle/recur-cases/r5a; tools/convert/recur_cases.py)\n[test_recur_ops_gpu] ok\n");
    return 0;
  }
  entry_case("entry", true);
  entry_case("entry_p2", false);
  cd_case("cd_0.3", 0.3f, true);
  cd_case("cd_0.5", 0.5f, false);
  for (const char* site : {"wq_a", "wkv", "wq_b", "wo_b", "w1", "w3", "w2"}) lora_case(site, false, 1);
  lora_case("wo_a", true, 8);
  std::printf("[test_recur_ops_gpu] ok\n");
  return 0;
}
