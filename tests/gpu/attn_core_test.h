// the attention core's GPU tests' own helpers (test_attn_core_gpu, test_attn_core_qwen_gpu): checks counted, device
// buffers, byte comparisons, a hash, and the inputs' generator (an LCG: the same values on any library)
#pragma once
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#define HIP_OK(x)                                                                \
  do {                                                                           \
    if ((x) != hipSuccess) {                                                     \
      std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x);               \
      std::exit(1);                                                              \
    }                                                                            \
  } while (0)

static int g_fail = 0, g_pass = 0;
static void check(bool ok, const std::string& what) {
  if (ok)
    g_pass++;
  else
    g_fail++, std::printf("  FAIL %s\n", what.c_str());
}

template <class T>
static T* dev(size_t n) {
  T* p;
  HIP_OK(hipMalloc((void**) &p, n * sizeof(T) + 256));
  HIP_OK(hipMemset(p, 0, n * sizeof(T) + 256));
  return p;
}
static float* up(const std::vector<float>& v) {
  float* d = dev<float>(v.size());
  HIP_OK(hipMemcpy(d, v.data(), v.size() * 4, hipMemcpyHostToDevice));
  return d;
}
static std::vector<uint8_t> down(const void* p, size_t bytes) {
  std::vector<uint8_t> b(bytes);
  HIP_OK(hipDeviceSynchronize());
  HIP_OK(hipMemcpy(b.data(), p, bytes, hipMemcpyDeviceToHost));
  return b;
}
static bool same(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b) {
  return a.size() == b.size() && !std::memcmp(a.data(), b.data(), a.size());
}

// the inputs' own generator (an LCG, Box-Muller): the same values on any library, so the hashes below hold
static uint32_t g_rng = 1017;
static float uni() { return g_rng = g_rng * 1664525u + 1013904223u, ((float) (g_rng >> 8) + 0.5f) / 16777216.0f; }
static std::vector<float> rnd(size_t n, float s) {
  std::vector<float> v(n);
  for (auto& x : v) x = s * std::sqrt(-2.0f * std::log(uni())) * std::cos(6.2831853f * uni());
  return v;
}
// a buffer's FNV-1a (64-bit)
static inline uint64_t fnv(const std::vector<uint8_t>& b) {
  uint64_t h = 1469598103934665603ull;
  for (uint8_t c : b) h = (h ^ c) * 1099511628211ull;
  return h;
}

// repack a contiguous device cache (n_rows rows starting at absolute row row0, row_bytes each) into a shuffled
// non-contiguous physical page pool (with poisoned unused pages) + device block_table, for 0-ULP paged tests
struct PagedCopy {
  void* pool;
  int32_t* d_pages;
  std::vector<int32_t> h_pages;
};
static PagedCopy make_paged(const void* src_dev, uint32_t row0, uint32_t n_rows, uint64_t row_bytes,
                            uint32_t page_size, uint32_t seed = 1) {
  const uint32_t end_row = row0 + n_rows;
  const uint32_t n_lp = (end_row + page_size - 1) / page_size;
  const uint32_t pool_pages = n_lp + 3;  // extra poisoned gap pages
  std::vector<int32_t> perm(pool_pages);
  for (uint32_t i = 0; i < pool_pages; i++) perm[i] = (int32_t) (pool_pages - 1 - i);
  uint32_t s = 2654435761u * seed + 17u;
  for (uint32_t i = pool_pages; i > 1; i--) {
    s = s * 1664525u + 1013904223u;
    std::swap(perm[i - 1], perm[s % i]);
  }
  // ensure no logical page accidentally stays at identity when avoidable
  for (uint32_t i = 0; i < n_lp; i++)
    if (perm[i] == (int32_t) i) std::swap(perm[i], perm[(i + 1) % pool_pages]);
  std::vector<int32_t> h_pages(perm.begin(), perm.begin() + n_lp);
  const uint64_t page_bytes = (uint64_t) page_size * row_bytes;
  std::vector<uint8_t> src = down(src_dev, (size_t) n_rows * row_bytes);
  std::vector<uint8_t> dst((size_t) pool_pages * page_bytes, 0x5a);
  for (uint32_t r = 0; r < n_rows; r++) {
    const uint32_t ar = row0 + r;
    const uint64_t dst_off = ((uint64_t) (uint32_t) h_pages[ar / page_size] * page_size + ar % page_size) * row_bytes;
    std::memcpy(dst.data() + dst_off, src.data() + (size_t) r * row_bytes, row_bytes);
  }
  uint8_t* pool = dev<uint8_t>(dst.size());
  HIP_OK(hipMemcpy(pool, dst.data(), dst.size(), hipMemcpyHostToDevice));
  int32_t* dp = dev<int32_t>(n_lp);
  HIP_OK(hipMemcpy(dp, h_pages.data(), n_lp * sizeof(int32_t), hipMemcpyHostToDevice));
  return {pool, dp, h_pages};
}
static void free_paged(PagedCopy& p) { (void) hipFree(p.pool), (void) hipFree(p.d_pages); }

