// mv_slabs (include/osmos/gpu/mv.h): the checks, a slab's arguments and the shapes
#if !defined(__CUDACC__)
#include "mv_slabs.h"
#else
#include <cstdint>
#endif

extern "C" {
#include "osmos/gpu/calib_tap.h"
#include "osmos/gpu/mv.h"
}

#if !defined(__CUDACC__)
namespace {

struct Shape {
  int r, u, ub;  // the long slab's rows a wave and chunks in flight, the BF16 slabs' chunks in flight
};
// gfx1151, NemoChonk Nano's slabs (18,432 or 4,608 rows beside 96 / 128 and 1,280, all of 3,072), weights cold: 7% to 18%
// under the separate launches at every token count. beside a long slab the BF16 ones want twice mv_joint's chunks
constexpr Shape shape(quant::Type t, int nt) {
  if (t == quant::kBF16) return nt == 1 ? Shape{1, 2, 8} : nt <= 4 ? Shape{1, 2, 4} : Shape{1, 1, 2};
  if (nt == 1) return {1, 2, 8};
  if (nt <= 4) return {1, nt == 2 || (nt == 3 && t == quant::kMXFP8) ? 4 : 2, 4};
  if (t == quant::kMXFP8 && nt <= 6) return {1, 2, 2};
  return {2, 1, 2};
}

template <quant::Type T, int NT = 1>
bool by_tokens(uint32_t n_tok, const slabs::Slab* s, hipStream_t st) {
  constexpr Shape k = shape(T, NT);
  if (n_tok == NT) return slabs::launch<T, NT, k.r, k.u, k.ub>(s[1], s[2], s[0], st);
  if constexpr (NT < MV_MAX_TOKENS) return by_tokens<T, NT + 1>(n_tok, s, st);
  return false;
}

}  // namespace
#endif

extern "C" bool mv_slabs_ok(const MvSlab* s, uint32_t n, uint32_t n_tok) {
#if defined(__CUDACC__)
  return (void) s, (void) n, (void) n_tok, false;
#else
  if (!s || n < 2 || n > MV_SLABS_MAX || !n_tok || n_tok > MV_MAX_TOKENS) return false;
  for (uint32_t i = 0; i < n; i++)
    if (!s[i].cols || s[i].cols % quant::kQ32) return false;
  for (uint32_t i = 1; i < n; i++)
    if (s[i].type != QTYPE_BF16) return false;
  if (__builtin_expect(g_osmos_calib_tap != nullptr, 0)) return false;  // it reads x a matrix at a time: mv_joint's
  return s[0].type == QTYPE_Q8_0 || s[0].type == QTYPE_MXFP8 || s[0].type == QTYPE_BF16;
#endif
}

extern "C" bool mv_slabs(const MvSlab* s, uint32_t n, uint32_t n_tok, void* stream) {
  if (!mv_slabs_ok(s, n, n_tok)) return false;
#if !defined(__CUDACC__)
  slabs::Slab k[MV_SLABS_MAX] = {};
  for (uint32_t i = 0; i < n; i++)
    if (!slabs::slab_of(s[i], n_tok, &k[i])) return false;
  const hipStream_t st = (hipStream_t) stream;
  if (s[0].type == QTYPE_BF16) return by_tokens<quant::kBF16>(n_tok, k, st);
  return s[0].type == QTYPE_Q8_0 ? by_tokens<quant::kQ8_0>(n_tok, k, st) : by_tokens<quant::kMXFP8>(n_tok, k, st);
#else
  return (void) stream, false;
#endif
}
