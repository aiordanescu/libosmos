// the draft head's bands (osmos/gpu/bands.h): the picks against the host's argmax a band (ties, NaN, -inf, no row), the
// scores bit for bit the same rows of the full Q4_0 head's mv_strided for 1 .. 8 rows, the pick and its probability bit
// for bit q4x_top's on the same row. needs a gfx1151; skipped (77) without one.
#include <cmath>
#include <limits>
#include <random>

#include "q4x_ref.h"

extern "C" {
#include "osmos/gpu/bands.h"
#include "osmos/gpu/mv.h"
#include "osmos/gpu/q4x_ops.h"
#include "osmos/model/qtype.h"
}

constexpr uint32_t kV = 8192, kCols = 3072, kPrefix = 2048, kBands = (kV - kPrefix) / BANDS_IDS, kRows = 8;
constexpr uint32_t kDraft = kPrefix + kBands;
constexpr uint64_t kRowBytes = kCols / 32 * 18;

template <class T>
static T* up(const std::vector<T>& v) {
  T* d;
  CHECK(hipMalloc(&d, v.size() * sizeof(T)) == hipSuccess &&
        hipMemcpy(d, v.data(), v.size() * sizeof(T), hipMemcpyHostToDevice) == hipSuccess);
  return d;
}
template <class T>
static std::vector<T> down(const T* d, size_t n) {
  std::vector<T> v(n);
  CHECK(hipDeviceSynchronize() == hipSuccess && hipMemcpy(v.data(), d, n * sizeof(T), hipMemcpyDeviceToHost) == hipSuccess);
  return v;
}

static uint8_t host_pick(const float* l) {
  int best = 0;
  float v = -INFINITY;
  for (int i = 0; i < (int) BANDS_IDS; i++)
    if (l[i] > v) v = l[i], best = i;
  return (uint8_t) best;
}

int main() {
  int ndev = 0;
  if (hipGetDeviceCount(&ndev) != hipSuccess || !ndev) return std::printf("[test_bands_gpu] skipped: no GPU\n"), 77;
  CHECK(bands_count(kV, kPrefix) == kBands && bands_count(262144, 32768) == 7168);
  CHECK(bands_count(kV, kV) == 0 && bands_count(kV + 1, kPrefix) == 0 && bands_count(kPrefix, kV) == 0);
  std::mt19937 rng(11);
  std::normal_distribution<float> nd(0.0f, 3.0f);

  // the picks: random rows, and one of ties, NaN and -inf
  std::vector<float> l(kRows * kV);
  for (float& v : l) v = nd(rng);
  float* odd = l.data() + kV + kPrefix;
  for (uint32_t i = 0; i < 32; i++) odd[i] = 1.0f, odd[32 + i] = -INFINITY, odd[64 + i] = std::nanf(""), odd[96 + i] = (float) i;
  odd[96 + 31] = std::nanf("");
  float* dl = up(l);
  uint8_t* at = up(std::vector<uint8_t>(kRows * kBands, 0xFF));
  BandsPick pk[kRows];
  for (uint32_t r = 0; r < kRows; r++) pk[r] = {r == 5 ? nullptr : dl + r * kV, at + r * kBands};
  CHECK(bands_pick(pk, kRows, kV, kPrefix, nullptr));
  const std::vector<uint8_t> hat = down(at, kRows * kBands);
  for (uint32_t r = 0; r < kRows; r++)
    for (uint32_t b = 0; b < kBands; b++)
      CHECK(hat[r * kBands + b] == (r == 5 ? 0 : host_pick(l.data() + r * kV + kPrefix + b * BANDS_IDS)));
  CHECK(hat[kBands] == 0 && hat[kBands + 1] == 0 && hat[kBands + 2] == 0 && hat[kBands + 3] == 30);
  std::printf("  picks: %u rows of %u bands as the host's\n", kRows, kBands);

  // the scores: each row of the candidate head the full head's own bits, for 1 .. 8 rows beside each other
  std::vector<uint8_t> w(kV * kRowBytes);
  for (uint64_t b = 0; b < w.size(); b += 18) {
    const _Float16 d = (_Float16) (nd(rng) * 1e-3f);
    std::memcpy(w.data() + b, &d, 2);
    for (int i = 2; i < 18; i++) w[b + i] = (uint8_t) rng();
  }
  std::vector<float> x(kRows * kCols);
  for (float& v : x) v = nd(rng);
  uint8_t* dw = up(w);
  float* dx = up(x);
  float *full, *y;
  CHECK(hipMalloc(&full, kRows * kV * 4) == hipSuccess && hipMalloc(&y, kRows * kDraft * 4) == hipSuccess);
  CHECK(mv_strided(QTYPE_Q4_0, dw, kV, kCols, dx, kCols, kRows, full, kV, nullptr));
  const std::vector<float> hf = down(full, kRows * kV);
  const uint8_t* ats[kRows];
  for (uint32_t r = 0; r < kRows; r++) ats[r] = at + r * kBands;
  std::vector<float> hy;
  for (uint32_t n = 1; n <= kRows; n++) {
    CHECK(hipMemset(y, 0xFF, kRows * kDraft * 4) == hipSuccess);
    CHECK(mv_strided(QTYPE_Q4_0, dw, kPrefix, kCols, dx, kCols, n, y, kDraft, nullptr));
    CHECK(bands_score_q4(dw, kV, kCols, kPrefix, ats, dx, kCols, n, y + kPrefix, kDraft, nullptr));
    hy = down(y, kRows * kDraft);
    for (uint32_t t = 0; t < n; t++)
      for (uint32_t i = 0; i < kDraft; i++)
        CHECK(std::memcmp(&hy[t * kDraft + i], &hf[t * kV + BANDS_ID(i, kPrefix, hat.data() + t * kBands)], 4) == 0);
    for (uint32_t i = n * kDraft; i < kRows * kDraft; i++) CHECK(std::isnan(hy[i]));  // no row past n written
  }
  std::printf("  scores: %u entries a row the full head's bits, 1 .. %u rows\n", kDraft, kRows);

  // the pick of a draft row: q4x_top's bits, its entry turned into the token's id; one row's best forced into a band,
  // one into the last band, one a tie between the prefix and a band
  hy[1 * kDraft + kPrefix + 7] = 300.0f, hy[2 * kDraft + kDraft - 1] = 300.0f;
  hy[3 * kDraft + 5] = hy[3 * kDraft + kPrefix + 9] = 300.0f;
  CHECK(hipMemcpy(y, hy.data(), hy.size() * 4, hipMemcpyHostToDevice) == hipSuccess);
  int32_t* id = up(std::vector<int32_t>(2 * kRows, -7));
  float* p = up(std::vector<float>(2 * kRows, -7.0f));
  for (uint32_t n = 1; n <= kRows; n++) {
    CHECK(bands_top(y, kDraft, kV, kPrefix, ats, n, id, p, nullptr));
    CHECK(q4x_top(y, kDraft, n, kDraft, id + kRows, p + kRows, nullptr));
    const std::vector<int32_t> hi = down(id, 2 * kRows);
    const std::vector<float> hp = down(p, 2 * kRows);
    for (uint32_t t = 0; t < n; t++)
      CHECK(hi[t] == (int32_t) BANDS_ID((uint32_t) hi[kRows + t], kPrefix, hat.data() + t * kBands) &&
            std::memcmp(&hp[t], &hp[kRows + t], 4) == 0);
    if (n > 3) CHECK(hi[1] >= (int32_t) kPrefix && hi[2] >= (int32_t) (kV - BANDS_IDS) && hi[3] == 5);
  }
  std::printf("  picks of a draft row: q4x_top's bits, as token ids\n");

  // out-of-range band places (e.g. corrupt state payload with at[b] >= 32) must mask to [0, 31] without OOB GPU read
  {
    std::vector<uint8_t> dirty = hat;
    dirty[kBands - 1] = 0xFFu;
    dirty[0] = 35u;
    uint8_t* ddirty = up(dirty);
    const uint8_t* dat[1] = {ddirty};
    CHECK(mv_strided(QTYPE_Q4_0, dw, kPrefix, kCols, dx, kCols, 1, y, kDraft, nullptr));
    CHECK(bands_score_q4(dw, kV, kCols, kPrefix, dat, dx, kCols, 1, y + kPrefix, kDraft, nullptr));
    std::vector<float> yd = down(y, kDraft);
    CHECK(std::memcmp(&yd[kPrefix], &hf[kPrefix + (35u & 31u)], 4) == 0);
    CHECK(std::memcmp(&yd[kDraft - 1], &hf[kPrefix + (kBands - 1) * BANDS_IDS + (0xFFu & 31u)], 4) == 0);
    yd[kDraft - 1] = 400.0f;
    CHECK(hipMemcpy(y, yd.data(), kDraft * 4, hipMemcpyHostToDevice) == hipSuccess);
    CHECK(bands_top(y, kDraft, kV, kPrefix, dat, 1, id, p, nullptr));
    const std::vector<int32_t> id_d = down(id, 1);
    CHECK(id_d[0] == (int32_t) (kPrefix + (kBands - 1) * BANDS_IDS + 31u));
    CHECK(hipFree(ddirty) == hipSuccess);
  }
  std::printf("  dirty band places (at[b] >= 32): masked safely without OOB read\n");

  // refusals: nothing queued
  CHECK(!bands_pick(pk, 0, kV, kPrefix, nullptr) && !bands_pick(pk, BANDS_MAX_ROWS + 1, kV, kPrefix, nullptr));
  CHECK(!bands_pick(pk, 1, kV, kV, nullptr) && !bands_pick(nullptr, 1, kV, kPrefix, nullptr));
  CHECK(!bands_score_q4(dw, kV, kCols, kPrefix, ats, dx, kCols, 2, y, kBands - 1, nullptr));
  CHECK(!bands_score_q4(dw, kV, kCols + 8, kPrefix, ats, dx, kCols + 8, 1, y, kBands, nullptr));
  CHECK(!bands_top(y, kDraft - 1, kV, kPrefix, ats, 2, id, p, nullptr) && !bands_top(y, kDraft, kV, kPrefix, ats, 1, nullptr, p, nullptr));
  for (void* q : {(void*) dl, (void*) at, (void*) dw, (void*) dx, (void*) full, (void*) y, (void*) id, (void*) p}) CHECK(hipFree(q) == hipSuccess);
  std::printf("[test_bands_gpu] ok\n");
  return 0;
}
