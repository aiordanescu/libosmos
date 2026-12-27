// A prompt's f16 paths against the F32 ones they stand in for, byte for byte: the queries' split, the rope's f16 rows,
// the per-head matrices' f16 and gated outputs, the attention's f16 sides - and the dense shapes a prompt's counts pick
// (FP8_128, BF16, F32) against each token alone. Every output sits before guard bytes that must hold.
#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

extern "C" {
#include "osmos/err.h"
#include "osmos/gpu/attn_core.h"
#include "osmos/gpu/hy4_ops.h"
#include "osmos/gpu/mm.h"
#include "osmos/gpu/mv.h"
#include "osmos/model/qtype.h"
}

#define CHECK(c) do { if (!(c)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); exit(1); } } while (0)
#define HIP_OK(c) do { hipError_t _e = (c); if (_e != hipSuccess) { \
  fprintf(stderr, "HIP %s:%d: %s\n", __FILE__, __LINE__, hipGetErrorString(_e)); exit(1); } } while (0)

namespace {
constexpr size_t kGuard = 256;
constexpr uint8_t kFill = 0xA5;

uint32_t mix(uint32_t s) {
  s = s * 1664525u + 1013904223u;
  s ^= s >> 15;
  s *= 0x2c1b3c6du;
  return s ^ (s >> 12);
}
float unit(uint32_t s) { return (float) (int32_t) (mix(s) & 0xffffffu) / 8388608.0f - 1.0f; }

// a device buffer, kFill to its guard's end; get() checks the guard
template <class T> struct Dev {
  T* p = nullptr;
  size_t n;
  explicit Dev(size_t n_) : n(n_) {
    HIP_OK(hipMalloc((void**) &p, n * sizeof(T) + kGuard));
    HIP_OK(hipMemset(p, kFill, n * sizeof(T) + kGuard));
  }
  explicit Dev(const std::vector<T>& h) : Dev(h.size()) { HIP_OK(hipMemcpy(p, h.data(), n * sizeof(T), hipMemcpyHostToDevice)); }
  Dev(const Dev&) = delete;
  ~Dev() { (void) hipFree(p); }
  std::vector<T> get() const {
    HIP_OK(hipDeviceSynchronize());
    std::vector<uint8_t> raw(n * sizeof(T) + kGuard);
    HIP_OK(hipMemcpy(raw.data(), p, raw.size(), hipMemcpyDeviceToHost));
    for (size_t i = n * sizeof(T); i < raw.size(); i++) CHECK(raw[i] == kFill);
    std::vector<T> h(n);
    memcpy(h.data(), raw.data(), n * sizeof(T));
    return h;
  }
};
struct Flag : Dev<int32_t> {
  Flag() : Dev(std::vector<int32_t>{0}) {}
  bool set() const { return get()[0] != 0; }
};

std::vector<float> floats(size_t n, uint32_t seed, float scale) {
  std::vector<float> v(n);
  for (size_t i = 0; i < n; i++) v[i] = scale * unit((uint32_t) i * 7u + seed);
  return v;
}
uint16_t half_bits(float x) {
  const _Float16 h = (_Float16) x;
  uint16_t u;
  memcpy(&u, &h, 2);
  return u;
}
std::vector<uint16_t> halves(const std::vector<float>& v) {
  std::vector<uint16_t> h(v.size());
  for (size_t i = 0; i < v.size(); i++) h[i] = half_bits(v[i]);
  return h;
}
template <class T> bool same(const std::vector<T>& a, const std::vector<T>& b) {
  return a.size() == b.size() && !memcmp(a.data(), b.data(), a.size() * sizeof(T));
}

// a matrix of one of the prompts' types: values about scale's size, no NaN codes
std::vector<uint8_t> matrix(uint32_t type, uint32_t rows, uint32_t cols, uint32_t seed, float scale) {
  const size_t n = (size_t) rows * cols;
  std::vector<uint8_t> w;
  if (type == QTYPE_F32) {
    const auto v = floats(n, seed, scale);
    w.resize(n * 4);
    memcpy(w.data(), v.data(), w.size());
  } else if (type == QTYPE_BF16 || type == MM_BF16_SPLIT) {
    const auto v = floats(n, seed, scale);
    w.resize(n * 2);
    for (size_t i = 0; i < n; i++) memcpy(&w[2 * i], (const uint8_t*) &v[i] + 2, 2);
  } else if (type == QTYPE_FP8_128) {
    w.resize(n / 128 * 132);
    for (size_t b = 0; b < n / 128; b++) {
      const float s = scale * (0.02f + 0.01f * unit((uint32_t) b + seed));
      memcpy(&w[b * 132], &s, 4);
      for (size_t i = 0; i < 128; i++) {  // exponents to 2^2: the largest codes would hide the rest
        const uint32_t r = mix((uint32_t) (b * 128 + i) + seed);
        w[b * 132 + 4 + i] = (uint8_t) ((r & 0x80u) | (r >> 8) % 0x48u);
      }
    }
  } else {
    CHECK(type == QTYPE_Q8_0);
    w.resize(n / 32 * 34);
    for (size_t b = 0; b < n / 32; b++) {
      const uint16_t s = half_bits(scale * (0.01f + 0.005f * unit((uint32_t) b + seed)));
      memcpy(&w[b * 34], &s, 2);
      for (size_t i = 0; i < 32; i++) w[b * 34 + 2 + i] = (uint8_t) mix((uint32_t) (b * 32 + i) + seed);
    }
  }
  return w;
}

// the build's AMD kernels take these; CUDA keeps the F32 paths (the calls refuse)
#if defined(__CUDACC__)
constexpr bool kTaken = false;
#else
constexpr bool kTaken = true;
#endif

constexpr uint32_t kGemmTokens = MM_BATCH_TOKENS;  // the gemm's counts past it
constexpr uint32_t tiled(uint32_t n) { return (n + MM_TILE - 1) / MM_TILE * MM_TILE; }

void test_heads_split() {
  constexpr uint32_t H = 8, HK = 256, NK = 192, C = 1024, R = H * HK;
  for (uint32_t type : {(uint32_t) QTYPE_FP8_128, (uint32_t) QTYPE_BF16, (uint32_t) MM_BF16_SPLIT})
    for (uint32_t n : {33u, 64u, 65u, 257u, 2048u})
      for (float big : {1.0f, 5e4f}) {
        const bool taken = kTaken && n > kGemmTokens;
        CHECK(mm_heads_split_ok(type, H, HK, NK, C, n) == taken);
        if (!taken) continue;
        Dev<uint8_t> w(matrix(type, R, C, 11u, big));
        Dev<float> x(floats((size_t) n * C, 5u, 1.0f)), y((size_t) n * R), rest((size_t) n * H * (HK - NK));
        Dev<uint16_t> x16((size_t) tiled(n) * C), k16((size_t) H * n * NK);
        Flag fx, f;
        CHECK(mm_x16_whole(x.p, C, n, C, x16.p, fx.p, nullptr));
        CHECK(mm_tokens_x16(type, w.p, R, y.p, R, nullptr, 0, nullptr, 0, C, x16.p, n, nullptr));
        CHECK(mm_heads_split(type, w.p, H, HK, NK, C, x16.p, n, k16.p, rest.p, f.p, nullptr));
        const auto hy = y.get(), hr = rest.get();
        const auto hk = k16.get();
        bool over = false;
        for (uint32_t t = 0; t < n; t++)
          for (uint32_t h = 0; h < H; h++)
            for (uint32_t i = 0; i < HK; i++) {
              const float v = hy[((size_t) t * H + h) * HK + i];
              if (i < NK) {
                CHECK(hk[((size_t) h * n + t) * NK + i] == half_bits(v));
                over |= std::isinf((float) (_Float16) v);
              } else
                CHECK(!memcmp(&hr[((size_t) t * H + h) * (HK - NK) + i - NK], &v, 4));
            }
        CHECK(over == (big > 1.0f) && f.set() == over && !fx.set());
      }
  CHECK(!mm_heads_split_ok(QTYPE_FP8_128, H, HK, HK, C, 2048) && !mm_heads_split_ok(QTYPE_FP8_128, H, HK, 100, C, 2048));
  printf("  mm_heads_split == the matmul, its keys part rounded (FP8_128, BF16; 65 .. 2048 tokens)\n");
}

void test_qrope16() {
  constexpr uint32_t H = 64, QK = 256, RD = 64, ROW = 576;
  for (uint32_t n : {1u, 7u, 300u}) {
    std::vector<int32_t> pos(n);
    for (uint32_t t = 0; t < n; t++) pos[t] = (int32_t) (t * 97u + 3u);
    std::vector<float> fr(RD / 2);
    for (uint32_t i = 0; i < RD / 2; i++) fr[i] = powf(1e4f, -2.0f * (float) i / (float) RD);
    Dev<float> q(floats((size_t) n * H * QK, 21u, 3.0f)), freqs(fr);
    Dev<int32_t> dp(pos);
    Dev<float> a((size_t) n * H * ROW);
    Dev<uint16_t> b((size_t) n * H * ROW);
    CHECK(hy4_mla_qrope(q.p, H, QK, ROW, RD, freqs.p, dp.p, n, a.p, nullptr));
    CHECK(hy4_mla_qrope16(q.p, H, QK, ROW, RD, freqs.p, dp.p, n, b.p, nullptr));
    const auto ha = a.get();
    const auto hb = b.get();
    for (size_t i = 0; i < ha.size(); i++)
      CHECK(hb[i] == (i % ROW < ROW - RD ? (uint16_t) (kFill * 0x101u) : half_bits(ha[i])));  // the keys part untouched
    CHECK(!hy4_mla_qrope16(q.p, H, QK, ROW, RD - 4, freqs.p, dp.p, n, b.p, nullptr));
  }
  printf("  hy4_mla_qrope16 == hy4_mla_qrope rounded, nothing else written\n");
}

// rows f16 and gated x16 against mm_x16_heads + mm_group (+ hy4_gate_mul_x16)
void test_group_put() {
  struct { uint32_t H, rows, cols; } shapes[] = {{32, 512, 192}, {64, 256, 512}};
  for (auto [H, R, C] : shapes)
    for (uint32_t n : {65u, 300u, 2048u})
      for (float big : {1.0f, 5e4f}) {
        CHECK(mm_group_put_ok(QTYPE_Q8_0, R, C, n) == kTaken && !mm_group_put_ok(QTYPE_Q8_0, R, C, kGemmTokens));
        if (!kTaken) continue;
        const uint32_t n16 = tiled(n), W = H * R;
        const auto hw = matrix(QTYPE_Q8_0, H * R, C, 31u, big);
        Dev<uint8_t> w(hw);
        std::vector<const void*> tab(H);
        std::vector<uint32_t> yo(H), xo(H), xr(H);
        for (uint32_t h = 0; h < H; h++)
          tab[h] = w.p + hw.size() / H * h, yo[h] = h * R, xo[h] = h * n16 * C, xr[h] = h * n * C;
        const auto hx = floats((size_t) n * H * C, 41u, 2.0f);  // [n][H][C]; the f16 rows a head's together
        std::vector<uint16_t> hrow(hx.size() + (size_t) (n16 - n) * C, 0x7e00);  // (read by whole tiles: NaN past the tokens)
        for (uint32_t t = 0; t < n; t++)
          for (uint32_t h = 0; h < H; h++)
            for (uint32_t c = 0; c < C; c++)
              hrow[((size_t) h * n + t) * C + c] = half_bits(hx[((size_t) t * H + h) * C + c]);
        Dev<const void*> dt(tab);
        Dev<uint32_t> dyo(yo), dxo(xo), dxr(xr);
        Dev<int32_t> cnt(std::vector<int32_t>(H, (int32_t) n));
        Dev<float> x(hx), y((size_t) n * W), gate(floats((size_t) n * W, 51u, 6.0f));
        Dev<uint16_t> x16((size_t) H * n16 * C), rows(hrow), y16((size_t) n * W), ga((size_t) n16 * W), gb((size_t) n16 * W);
        Flag fx, fa, fb;
        CHECK(mm_x16_heads(x.p, H * C, n, H, C, C, x16.p, fx.p, nullptr));
        CHECK(mm_group(QTYPE_Q8_0, dt.p, cnt.p, H, n, R, C, x16.p, dxo.p, C, y.p, dyo.p, W, nullptr));
        CHECK(hy4_gate_mul_x16(y.p, gate.p, W, n, nullptr, ga.p, fa.p, nullptr));
        CHECK(mm_group_rows_f16(QTYPE_Q8_0, dt.p, cnt.p, H, n, R, C, rows.p, dxr.p, C, y16.p, dyo.p, W, nullptr));
        CHECK(mm_group_rows_gate_x16(QTYPE_Q8_0, dt.p, cnt.p, H, n, R, C, rows.p, dxr.p, C, gate.p, dyo.p, W, gb.p, fb.p,
                                     nullptr));
        CHECK(same(y16.get(), halves(y.get())));
        CHECK(same(ga.get(), gb.get()));  // the last tile's rows past n too: zeros
        CHECK(fa.set() == (big > 1.0f) && fb.set() == fa.set() && !fx.set());
        CHECK(!mm_group_rows_gate_x16(QTYPE_Q8_0, dt.p, cnt.p, H, n, R, C, rows.p, dxr.p, C, gate.p, dyo.p, W, rows.p,
                                      fb.p, nullptr));  // in place refused
      }
  printf("  mm_group_rows_f16 / _gate_x16 == mm_group, rounded / gated (192, 512 wide; 65 .. 2048 tokens)\n");
}

// two sequences of one step: q16 / out16 against F32 in and out
void test_attention_f16() {
  constexpr uint32_t LAT = 512, RD = 64, ROW = LAT + RD, K = 300, PAGE = 32, N = 75;
  const uint32_t len[2] = {42, 33};
  for (uint32_t H : {16u, 32u, 64u})
    for (bool q8 : {false, true})
      for (bool paged : {false, true})
        for (float big : {1.0f, 1e6f}) {
          const uint64_t rb = hy4_mla_row_bytes(LAT, RD, q8);
          std::vector<float> fr(RD / 2), nw = floats(LAT, 13u, 0.3f);
          for (float& v : nw) v = (v + 0.8f) * big;
          for (uint32_t i = 0; i < RD / 2; i++) fr[i] = powf(1e4f, -2.0f * (float) i / (float) RD);
          std::vector<int32_t> pk(K), pq(N), pages((K + PAGE - 1) / PAGE);
          for (uint32_t i = 0; i < K; i++) pk[i] = (int32_t) i;
          for (uint32_t t = 0; t < N; t++) pq[t] = (int32_t) (K - 1 - (t < len[0] ? len[0] - 1 - t : N - 1 - t));
          for (size_t i = 0; i < pages.size(); i++) pages[i] = (int32_t) (pages.size() - 1 - i);
          Dev<float> kva(floats((size_t) K * ROW, 7u + H, 1.0f)), dnw(nw), dfr(fr), sink(floats(H, 31u, 0.5f));
          const auto hq = floats((size_t) N * H * ROW, 97u, 0.25f / big);
          Dev<float> q(hq), out((size_t) N * H * LAT), out_q((size_t) N * H * LAT);
          Dev<uint16_t> q16(halves(hq)), o16((size_t) H * N * LAT);
          Dev<int32_t> dpk(pk), dpq(pq), dpg(pages);
          Dev<uint8_t> cache(pages.size() * PAGE * rb);
          CHECK(paged ? hy4_mla_kv_paged(kva.p, dnw.p, LAT, RD, 1e-5f, dfr.p, dpk.p, K, cache.p, dpg.p, PAGE, q8, nullptr)
                      : hy4_mla_kv(kva.p, dnw.p, LAT, RD, 1e-5f, dfr.p, dpk.p, K, cache.p, 0, q8, nullptr));
          AttnCoreDesc d = {};
          d.heads = H, d.kv_heads = 1, d.dk = ROW, d.dv = LAT;
          d.k_rows = d.v_rows = q8 ? ATTN_ROWS_MLA_Q8 : ATTN_ROWS_MLA_F32;
          d.scaling = 1.0f / 16.0f, d.sink = ATTN_SINK_HEAD, d.block = ATTN_BLOCK_HEADS;
          d.unit = 32, d.apart = true, d.max_tokens = N, d.max_keys = 512, d.page_size = paged ? PAGE : 0;
          const uint64_t sb = attn_core_scratch(&d);
          Dev<uint8_t> scr(sb);
          char err[OSMOS_ERR] = "";
          AttnCore* core = attn_core_create(&d, scr.p, sb, err);
          CHECK(core);
          if (!attn_core_f16(core)) {
            CHECK(!kTaken);
            Flag f;
            AttnStep bad[2] = {};
            for (uint32_t r = 0, o = 0; r < 2; o += len[r++]) {
              bad[r].n_tok = len[r], bad[r].pos = dpq.p + o, bad[r].sink = sink.p, bad[r].read = false;
              bad[r].keys.k = bad[r].keys.v = cache.p, bad[r].keys.block_table = paged ? dpg.p : nullptr;
              bad[r].q16 = q16.p + (size_t) o * H * ROW;
              bad[r].out16 = o16.p, bad[r].out16_rows = N, bad[r].x16_row0 = o, bad[r].overflow = f.p;
            }
            CHECK(!attn_core_run(core, &bad[0], nullptr) && !attn_core_run_many(core, bad, 2, nullptr));
            bad[0].read = bad[1].read = true;
            CHECK(!attn_core_run(core, &bad[0], nullptr) && !attn_core_run_many(core, bad, 2, nullptr));
            attn_core_destroy(core);
            continue;
          }
          Flag f;
          AttnStep a[2] = {}, b[2] = {}, c[2] = {};
          for (uint32_t r = 0, o = 0; r < 2; o += len[r++]) {
            a[r].n_tok = len[r], a[r].pos = dpq.p + o, a[r].sink = sink.p, a[r].read = true;
            a[r].keys.k = a[r].keys.v = cache.p, a[r].keys.block_table = paged ? dpg.p : nullptr;
            c[r] = b[r] = a[r];
            a[r].q = q.p + (size_t) o * H * ROW, a[r].out = out.p + (size_t) o * H * LAT;
            b[r].q16 = q16.p + (size_t) o * H * ROW;
            b[r].out16 = o16.p, b[r].out16_rows = N, b[r].x16_row0 = o, b[r].overflow = f.p;
            c[r].q16 = b[r].q16, c[r].out = out_q.p + (size_t) o * H * LAT;  // f16 in, F32 out
          }
          CHECK(attn_core_run_many(core, a, 2, nullptr) && attn_core_run_many(core, b, 2, nullptr) &&
                attn_core_run_many(core, c, 2, nullptr));
          const auto hf = out.get();
          const auto h16 = o16.get();
          CHECK(same(hf, out_q.get()));
          bool over = false;
          for (uint32_t t = 0; t < N; t++)
            for (uint32_t h = 0; h < H; h++)
              for (uint32_t i = 0; i < LAT; i++) {
                const float v = hf[((size_t) t * H + h) * LAT + i];
                CHECK(h16[((size_t) h * N + t) * LAT + i] == half_bits(v));
                over |= !std::isfinite((float) (_Float16) v);  // (its keys past f16: no finite sum)
              }
          CHECK(over == (big > 1.0f) && f.set() == over);
          AttnStep bad = b[1];  // rows past the buffer's, no flag, or decode with f16 sides
          bad.out16_rows = N - 1;
          CHECK(!attn_core_run(core, &bad, nullptr));
          AttnStep pair[2] = {b[0], bad};
          CHECK(!attn_core_run_many(core, pair, 2, nullptr));
          bad = b[1], bad.overflow = nullptr;
          CHECK(!attn_core_run(core, &bad, nullptr));
          pair[1] = bad;
          CHECK(!attn_core_run_many(core, pair, 2, nullptr));
          bad = b[1], bad.read = false;
          CHECK(!attn_core_run(core, &bad, nullptr));
          pair[0] = bad, pair[1] = bad;
          CHECK(!attn_core_run_many(core, pair, 2, nullptr));
          attn_core_destroy(core);
        }
  printf("  the attention's f16 sides == its F32 ones rounded (16, 32, 64 heads; F32 / Q8 rows; paged; 2 sequences)\n");
}

// a token's row the same whatever the step's count: the prompts' dense shapes against 16 tokens at a time
void test_dense_counts() {
  struct { uint32_t type, rows, cols; } shapes[] = {{QTYPE_FP8_128, 1024, 3072}, {QTYPE_FP8_128, 576, 3072},
                                                   {QTYPE_FP8_128, 1536, 1536}, {QTYPE_BF16, 3072, 1536},
                                                   {MM_BF16_SPLIT, 3072, 1536}, {MM_BF16_SPLIT, 2048, 1024},
                                                   {QTYPE_BF16, 1024, 3072}};
  constexpr uint32_t N = 700;
  for (auto [type, R, C] : shapes) {
    Dev<uint8_t> w(matrix(type, R, C, 61u, 1.0f));
    Dev<float> x(floats((size_t) N * C, 71u, 1.0f)), ref((size_t) N * R);
    Dev<uint16_t> x16((size_t) tiled(N) * C);
    Flag f;
    for (uint32_t t = 0; t < N; t += 16) {
      const uint32_t m = N - t < 16 ? N - t : 16;
      CHECK(mm_tokens(type, w.p, R, ref.p + (size_t) t * R, R, nullptr, 0, nullptr, 0, C, x.p + (size_t) t * C, C, m,
                      x16.p, f.p, false, nullptr));
    }
    const auto hr = ref.get();
    for (uint32_t n : {33u, 64u, 65u, 129u, 256u, 257u, N}) {
      Dev<float> y((size_t) n * R);
      CHECK(mm_tokens(type, w.p, R, y.p, R, nullptr, 0, nullptr, 0, C, x.p, C, n, x16.p, f.p, false, nullptr));
      CHECK(!memcmp(y.get().data(), hr.data(), y.n * sizeof(float)));
    }
    CHECK(!f.set());
  }
  struct { uint32_t type, rows, cols; } wide[] = {{QTYPE_BF16, 3080, 1536}, {QTYPE_F32, 512, 3072}, {QTYPE_F32, 256, 4096},
                                                 {QTYPE_F32, 40, 512}};
  for (auto [type, R, C] : wide) {
    Dev<uint8_t> w(matrix(type, R, C, 81u, 1.0f));
    Dev<float> x(floats((size_t) N * C, 91u, 1.0f)), ref((size_t) N * R);
    for (uint32_t t = 0; t < N; t++)
      CHECK(mv_run(type, w.p, R, C, x.p + (size_t) t * C, 1, ref.p + (size_t) t * R, nullptr));
    const auto hr = ref.get();
    for (uint32_t n : {63u, 64u, 65u, 100u, 255u, 256u, 257u, N}) {
      Dev<float> y((size_t) n * R);
      CHECK(mv_strided(type, w.p, R, C, x.p, C, n, y.p, R, nullptr));
      CHECK(!memcmp(y.get().data(), hr.data(), y.n * sizeof(float)));
    }
  }
  printf("  a token's dense rows the same at every count (FP8_128, BF16, F32; 1 .. %u tokens)\n", N);
}
// BF16's own sums at Hy4's columns are the other families' (Mistral 5's gdp_out: 1,536 x 3,072): 0.37.2's bits, by hash;
// Hy4's MM_BF16_SPLIT apart from them
uint64_t bf16_hash(uint32_t type, uint32_t R, uint32_t C, uint32_t n) {
  Dev<uint8_t> w(matrix(QTYPE_BF16, R, C, 61u, 1.0f));
  Dev<float> x(floats((size_t) n * C, 71u, 1.0f)), y((size_t) n * R);
  Dev<uint16_t> x16((size_t) (n + 15) / 16 * 16 * C);
  Dev<int32_t> f(std::vector<int32_t>{0});
  CHECK(mm_tokens(type, w.p, R, y.p, R, nullptr, 0, nullptr, 0, C, x.p, C, n, x16.p, f.p, false, nullptr));
  const auto h = y.get();
  uint64_t v = 1469598103934665603ull;
  for (size_t i = 0; i < h.size() * 4; i++) v = (v ^ ((const uint8_t*) h.data())[i]) * 1099511628211ull;
  return v;
}
void test_bf16_bits() {
  struct { uint32_t R, C, n; uint64_t was; } at[] = {{3072, 1536, 16, 0x70e692bf7873f363ull}, {3072, 1536, 256, 0xada2952f5d8e806eull}, {2048, 1024, 256, 0x91a00eebfc5bae85ull}};
  for (auto [R, C, n, was] : at) {
    const uint64_t h = bf16_hash(QTYPE_BF16, R, C, n);
    if constexpr (kTaken) CHECK(h == was);
    CHECK(bf16_hash(MM_BF16_SPLIT, R, C, n) != h);
  }
  CHECK(bf16_hash(MM_BF16_SPLIT, 1024, 3072, 256) == bf16_hash(QTYPE_BF16, 1024, 3072, 256));
  printf("  BF16's sums at 1024 and 1536 columns 0.37.2's, MM_BF16_SPLIT's apart\n");
}
}  // namespace

int main() {
  int devs = 0;
  if (hipGetDeviceCount(&devs) != hipSuccess || !devs) return 77;
  test_heads_split();
  test_qrope16();
  test_group_put();
  test_attention_f16();
  test_dense_counts();
  test_bf16_bits();
  printf("test_hy4_f16_gpu: ALL PASS\n");
  return 0;
}
