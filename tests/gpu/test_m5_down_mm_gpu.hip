// Packed Nano down versus the file layout: every tile run, few and many matrices in the first, two experts, every E8M0
// scale.
#include <hip/hip_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "m5_down.h"
extern "C" {
#include "osmos/gpu/m5_down.h"
#include "osmos/gpu/mm.h"
#include "osmos/model/qtype.h"
}

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "%d: %s\n", __LINE__, #x); std::exit(1); } } while (0)

template <class T> static T* gpu(size_t n) {
  T* d = nullptr;
  CHECK(hipMalloc(&d, n * sizeof(T)) == hipSuccess);
  return d;
}
template <class T> static void upload(T* d, const std::vector<T>& h) {
  CHECK(hipMemcpy(d, h.data(), h.size() * sizeof(T), hipMemcpyHostToDevice) == hipSuccess);
}

int main() {
#if defined(__CUDACC__)
  return 77;
#else
  int devices = 0;
  if (hipGetDeviceCount(&devices) != hipSuccess || !devices) return 77;
  constexpr uint32_t rows = 768, cols = 4096, blocks = cols / m5down::kValues;  // Nano
  const uint32_t first[] = {0, 16, 18, 20};
  std::vector<int32_t> n = {1, 16, 13, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 17, 32, 33, 64, 65, 128};
  std::vector<uint32_t> xoff, yoff;
  uint32_t slots = 0, tokens = 0;
  for (int c : n) {
    xoff.push_back(slots * cols);
    yoff.push_back(tokens * rows);
    slots += (c + MM_TILE - 1) / MM_TILE * MM_TILE;
    tokens += c;
  }
  auto cnt = gpu<int32_t>(n.size());
  auto xo = gpu<uint32_t>(n.size()), yo = gpu<uint32_t>(n.size());
  upload(cnt, n), upload(xo, xoff), upload(yo, yoff);
  uint32_t seed = 123;
  auto draw = [&]() { return (seed = seed * 1664525u + 1013904223u) >> 8; };
  std::vector<_Float16> x(slots * cols);
  for (auto& v : x) v = (_Float16) ((draw() % 4096) / 4096.f);
  auto dx = gpu<_Float16>(x.size());
  upload(dx, x);
  const size_t expert = m5down::expert_bytes(rows, cols);
  std::vector<uint8_t> w(2 * expert);
  auto raw = gpu<uint8_t>(w.size()), packed = gpu<uint8_t>(w.size());
  // entry i's expert: neighbours differ, and each run's first entry differs from entry 0
  auto table = [&](const uint8_t* base) {
    std::vector<const void*> t(n.size());
    for (size_t i = 0; i < t.size(); i++) t[i] = base + ((i ^ i >> 4) & 1) * expert;
    return t;
  };
  auto tab = gpu<const void*>(n.size());
  std::vector<float> ref(tokens * rows), out(ref.size());
  auto y = gpu<float>(ref.size());
  const size_t bytes = ref.size() * sizeof(float);
  const uint32_t whole[] = {16, 2, 2, 2};
  CHECK(!m5_down_mm(tab, cnt, first, whole, 4, tokens, rows / 2, cols, dx, xo, y, yo, nullptr));
  for (bool extreme : {false, true}) {
    for (auto& v : w) v = (uint8_t) draw();
    for (uint32_t r = 0; r < 2 * rows; r++) {
      uint8_t* p = w.data() + r * blocks * m5down::kBytes;
      for (uint32_t i = 0; i < blocks; i++) p[i * m5down::kBytes] = 112 + draw() % 16;
      if (extreme) {
        p += (r % blocks) * m5down::kBytes;
        p[0] = (uint8_t) r;
        p[1] = 0x88;  // two code-8 zeros
      }
    }
    upload(raw, w);
    CHECK(m5_down_pack(raw, packed, rows, cols, nullptr));
    CHECK(m5_down_pack(raw + expert, packed + expert, rows, cols, nullptr));
    for (uint32_t few : {16u, 15u, 3u, 1u}) {
      const uint32_t count[] = {few, 2, 2, 2};
      upload(tab, table(raw));
      CHECK(hipMemset(y, 0xff, bytes) == hipSuccess);
      CHECK(mm_group_tile_runs(QTYPE_MXFP4, tab, cnt, first, count, 4, tokens, rows, cols, dx, xo, y, yo, nullptr));
      CHECK(hipMemcpy(ref.data(), y, bytes, hipMemcpyDeviceToHost) == hipSuccess);
      upload(tab, table(packed));
      CHECK(hipMemset(y, 0xff, bytes) == hipSuccess);
      CHECK(m5_down_mm(tab, cnt, first, count, 4, tokens, rows, cols, dx, xo, y, yo, nullptr));
      CHECK(hipMemcpy(out.data(), y, bytes, hipMemcpyDeviceToHost) == hipSuccess);
      std::printf("extreme %d, %u in the first run, %zu floats\n", extreme, few, out.size());
      CHECK(std::memcmp(ref.data(), out.data(), bytes) == 0);
    }
  }
  for (void* p : std::vector<void*>{cnt, xo, yo, dx, raw, packed, tab, y}) CHECK(hipFree(p) == hipSuccess);
  return 0;
#endif
}
