// the int8 lane's weight decoders and per-block integer dot/combine helpers (split from q8.h).
#pragma once
#include "lane.h"
#include "port.h"
#include "quant.h"

namespace q8 {

constexpr int kWave = 32;
constexpr int kWavesPerBlock = 8;
constexpr int kWords = LANE_Q8_VALUES / 4;  // a block's int8 x as 32-bit words
// a weight block's blocks of 32 (its values over 32), and a row's bytes
template <quant::Type T> constexpr int kBlocksPer = quant::Block<T>::values / LANE_Q8_VALUES;
template <quant::Type T> constexpr uint64_t row_bytes(uint32_t cols) {
  return (uint64_t) (cols / quant::Block<T>::values) * quant::Block<T>::bytes;
}
// a SIMD's waves the kernels ask for: 16 (gfx1151's 1536 VGPRs a SIMD at <= 96 a lane) when small; wider token
// batches need > 96 VGPRs for pipelined x loads and (gate_up's) dual decoded blocks, where forcing 16 causes scratch
// spills in the inner K loop (12 -> <= 128 VGPRs, 8 -> <= 192 VGPRs). the arithmetic and its order are unchanged
constexpr int kFullWaves = 16;

__device__ inline int dot4(int a, int b, int c) { return osmos_sudot4(a, b, c); }
__device__ inline uint64_t ld64(const uint8_t* p) {
  uint64_t v;
  __builtin_memcpy(&v, p, sizeof v);
  return v;
}

// a block's codes: w its 8 words (two a chunk); IQ1_M's chunk c a sign of its own (its grid + delta as 8 grid +- 1:
// 8 (grid . x) +- the chunk's x summed); a half h's 2s + 1; the 256-value block's scale d
struct Codes {
  int w[kWords];
  int delta[4];  // 0: none (the IQ2s), else +-1 (the IQ1s)
  int s21[2];    // a half's 2s + 1 (IQ3_XXS's 2 (2s + 1): its quarter as the eighth's; IQ3_S's 8 (2s + 1)); Q2_K's 8 sc
  float d;
  int m8[2];     // Q2_K's: a half's 8 m, against dmin
  float dmin;
  // the generic types' (kGeneric): a half's float scale, its codes' offset (the value code - off: off x's sum taken
  // off the dot) and its float minimum (m x's sum added)
  float dh[2];
  int off[2];
  float mh[2];
};

// the types whose block sum is block_sum's generic form: a half's dh (dot - off sx) + mh sx
template <quant::Type T>
constexpr bool kGeneric = T == quant::kQ4_0 || T == quant::kQ4_128 || T == quant::kQ5_1 || T == quant::kQ8_0 ||
                          T == quant::kQ5_K || T == quant::kQ6_K || T == quant::kIQ4_NL || T == quant::kIQ4_XS ||
                          T == quant::kMXFP4 || T == quant::kNVFP4 || T == quant::kQ2_0;

// a 16-entry int8 table in four registers (bytes 0 .. 15), and 4 bytes of 4-bit codes (one nibble each, at shift sh)
// through it as an int8 word: v_perm_b32 picks each code's byte from entries 0 .. 7 and from 8 .. 15, its top bit the
// half - registers, not a global load a code (32 a block: the matvec under the bandwidth it could stream)
struct Lut16 {
  uint32_t w[4];
};
constexpr Lut16 lut16(const int8_t (&v)[16]) {
  Lut16 t = {};
  for (int i = 0; i < 16; i++) t.w[i / 4] |= (uint32_t) (uint8_t) v[i] << (8 * (i % 4));
  return t;
}
constexpr Lut16 kIq4nlTab = lut16(quant::kIq4nlLut), kMxfp4Tab = lut16(quant::kMxfp4Lut);
__device__ inline int table4(uint32_t w, int sh, const Lut16& t) {
  const uint32_t n = (w >> sh) & 0x0F0F0F0Fu, sel = n & 0x07070707u;
#if defined(__CUDACC__)
  const uint32_t a = (sel & 0x00070007u) | ((sel & 0x07000700u) >> 4);
  const uint32_t p = a | (a >> 8);
  const uint32_t lo = __byte_perm(t.w[0], t.w[1], p), hi = __byte_perm(t.w[2], t.w[3], p);
#else
  const uint32_t lo = osmos_perm(t.w[1], t.w[0], sel), hi = osmos_perm(t.w[3], t.w[2], sel);
#endif
  const uint32_t m = ((n >> 3) & 0x01010101u) * 0xFFu;
  return (int) ((hi & m) | (lo & ~m));
}
__device__ inline void plain(Codes& c, float d0, float d1, int off, float m0 = 0.0f, float m1 = 0.0f) {
  for (int k = 0; k < 4; k++) c.delta[k] = 0;
  c.dh[0] = d0, c.dh[1] = d1, c.off[0] = c.off[1] = off, c.mh[0] = m0, c.mh[1] = m1;
}

// 4 unsigned grid bytes signed by 4 sign bits: (v ^ m) + b a byte, b in {0, 1}, m in {0, 0xFF}.
// 4-bit s4 -> byte flags via carry-free 24-bit multiply (s4 * 0x00204081) & 0x01010101, then v_perm_b32 -> {0, 0xFF}.
__device__ inline int signed4(uint32_t g, uint32_t s4) {
#if defined(__HIP__)
  const uint32_t b = __umul24(s4, 0x00204081u) & 0x01010101u;
  const uint32_t m = osmos_perm(0u, 0x0000FF00u, b);
#else
  const uint32_t b = (s4 * 0x00204081u) & 0x01010101u;
  const uint32_t m = b * 0xFFu;
#endif
  return (int) ((g ^ m) + b);
}

// 8 unsigned grid bytes signed by 8 sign bits, as two words of int8
__device__ inline void signed8(uint64_t grid, uint32_t signs, int& lo, int& hi) {
  lo = signed4((uint32_t) grid, signs & 0xFu);
  hi = signed4((uint32_t) (grid >> 32), (signs >> 4) & 0xFu);
}

template <quant::Type T> __device__ void codes(const uint8_t* b, int j, Codes& c);

template <> __device__ inline void codes<quant::kIQ2_XXS>(const uint8_t* b, int j, Codes& c) {
  const uint32_t q = quant::ld32(b + 2 + 8 * j);
  const uint32_t aux = quant::ld32(b + 6 + 8 * j);
  #pragma unroll
  for (int k = 0; k < 4; k++) {
    signed8(kIq2xxsGrid[(q >> (8 * k)) & 0xFFu], kKsigns[(aux >> (7 * k)) & 0x7F], c.w[2 * k], c.w[2 * k + 1]);
    c.delta[k] = 0;
  }
  c.s21[0] = c.s21[1] = 2 * (int) (aux >> 28) + 1;
  c.d = quant::f16(quant::ld16(b));
}

template <> __device__ inline void codes<quant::kIQ2_XS>(const uint8_t* b, int j, Codes& c) {
  const uint32_t q0 = quant::ld32(b + 2 + 8 * j), q1 = quant::ld32(b + 6 + 8 * j);
  #pragma unroll
  for (int k = 0; k < 4; k++) {
    const uint32_t q = ((k < 2 ? q0 : q1) >> (16 * (k & 1))) & 0xFFFFu;
    signed8(kIq2xsGrid[q & 511], kKsigns[q >> 9], c.w[2 * k], c.w[2 * k + 1]);
    c.delta[k] = 0;
  }
  const uint32_t s = b[66 + j];
  c.s21[0] = 2 * (int) (s & 0x0F) + 1, c.s21[1] = 2 * (int) (s >> 4) + 1;
  c.d = quant::f16(quant::ld16(b));
}

template <> __device__ inline void codes<quant::kIQ1_M>(const uint8_t* b, int j, Codes& c) {
#if defined(__CUDACC__)
  const uint64_t sc = __ldg((const uint64_t*) (b + 48));  // (a block is 56 bytes, every one 8-aligned)
  const uint32_t qs = __ldg((const uint32_t*) (b + 4 * j));
  const uint32_t qh = __ldg((const uint16_t*) (b + 32 + 2 * j));
#else
  const uint64_t sc = *(const uint64_t*) (b + 48);  // (a block is 56 bytes, every one 8-aligned)
  const uint32_t qs = quant::ld32(b + 4 * j);
  const uint32_t qh = quant::ld16(b + 32 + 2 * j);
#endif
  const uint32_t s0 = (uint32_t) sc & 0xFFFF, s1 = (uint32_t) (sc >> 16) & 0xFFFF;
  const uint32_t s2 = (uint32_t) (sc >> 32) & 0xFFFF, s3 = (uint32_t) (sc >> 48);
  #pragma unroll
  for (int k = 0; k < 4; k++) {
    const uint32_t h = (qh >> (4 * k)) & 0x0Fu;
    const uint64_t g = kIq1sGrid[((qs >> (8 * k)) & 0xFFu) | (h & 0x07u) << 8];
    c.w[2 * k] = (int) (uint32_t) g, c.w[2 * k + 1] = (int) (uint32_t) (g >> 32);
    c.delta[k] = h & 0x08u ? -1 : 1;
  }
  for (int h = 0; h < 2; h++) {
    const int kk = 4 * j + 2 * h;
    c.s21[h] = 2 * (int) ((sc >> (16 * (kk / 8) + 3 * ((kk / 2) % 4))) & 0x07) + 1;
  }
  c.d = quant::f16((s0 >> 12) | ((s1 >> 8) & 0x00F0) | ((s2 >> 4) & 0x0F00) | (s3 & 0xF000));
}

template <> __device__ inline void codes<quant::kIQ2_S>(const uint8_t* b, int j, Codes& c) {
  const uint32_t q = quant::ld32(b + 2 + 4 * j);
  const uint32_t sg = quant::ld32(b + 34 + 4 * j);
  const uint32_t qh = b[66 + j];
  #pragma unroll
  for (int k = 0; k < 4; k++) {
    signed8(kIq2sGrid[((q >> (8 * k)) & 0xFFu) | ((qh >> (2 * k)) & 0x03u) << 8], (sg >> (8 * k)) & 0xFFu,
            c.w[2 * k], c.w[2 * k + 1]);
    c.delta[k] = 0;
  }
  const uint32_t s = b[74 + j];
  c.s21[0] = 2 * (int) (s & 0x0F) + 1, c.s21[1] = 2 * (int) (s >> 4) + 1;
  c.d = quant::f16(quant::ld16(b));
}

// IQ3_XXS: a chunk's two grid entries (4 values each) signed, the 32's scale its quarter's - 2 (2s + 1) eighths
template <> __device__ inline void codes<quant::kIQ3_XXS>(const uint8_t* b, int j, Codes& c) {
  const uint32_t q0 = quant::ld32(b + 2 + 8 * j), q1 = quant::ld32(b + 6 + 8 * j);
  const uint32_t aux = quant::ld32(b + 2 + 64 + 4 * j);
  #pragma unroll
  for (int k = 0; k < 4; k++) {
    const uint32_t w = (k < 2 ? q0 : q1) >> (16 * (k & 1));
    const uint32_t s = kKsigns[(aux >> (7 * k)) & 0x7F];
    c.w[2 * k] = signed4(kIq3xxsGrid[w & 0xFFu], s & 0xFu);
    c.w[2 * k + 1] = signed4(kIq3xxsGrid[(w >> 8) & 0xFFu], s >> 4);
    c.delta[k] = 0;
  }
  c.s21[0] = c.s21[1] = 2 * (2 * (int) (aux >> 28) + 1);
  c.d = quant::f16(quant::ld16(b));
}

// IQ3_S: a chunk's two grid entries (9-bit indices) signed by its sign byte, the 32's scale (2s + 1) - 8 (2s + 1)
// eighths
template <> __device__ inline void codes<quant::kIQ3_S>(const uint8_t* b, int j, Codes& c) {
  const uint32_t qh = b[quant::kIq3sQh + j];
  const uint32_t q0 = quant::ld32(b + quant::kIq3sQs + 8 * j);
  const uint32_t q1 = quant::ld32(b + quant::kIq3sQs + 8 * j + 4);
  const uint32_t sg = quant::ld32(b + quant::kIq3sSigns + 4 * j);
  #pragma unroll
  for (int k = 0; k < 4; k++) {
    const uint32_t w = (k < 2 ? q0 : q1) >> (16 * (k & 1));
    const uint32_t h = qh >> (2 * k);
    const uint32_t s = (sg >> (8 * k)) & 0xFFu;
    c.w[2 * k] = signed4(kIq3sGrid[(w & 0xFFu) | (h & 1u) << 8], s & 0xFu);
    c.w[2 * k + 1] = signed4(kIq3sGrid[((w >> 8) & 0xFFu) | (h & 2u) << 7], s >> 4);
    c.delta[k] = 0;
  }
  c.s21[0] = c.s21[1] = 8 * quant::iq3s_s21(b, j);
  c.d = quant::f16(quant::ld16(b));
}

// Q2_K: the 32's 2-bit codes (bytes qs[32 (j / 4) ..] at shift 2 (j % 4)), its halves' sc and m (scale bytes 2j, 2j + 1)
template <> __device__ inline void codes<quant::kQ2_K>(const uint8_t* b, int j, Codes& c) {
  const uint8_t* qs = b + 16 + 32 * (j / 4);
  const int shift = 2 * (j % 4);
  for (int t = 0; t < kWords; t++) c.w[t] = (int) ((quant::ld32(qs + 4 * t) >> shift) & 0x03030303u);
  for (int k = 0; k < 4; k++) c.delta[k] = 0;
  for (int h = 0; h < 2; h++) c.s21[h] = 8 * (b[2 * j + h] & 0x0F), c.m8[h] = 8 * (b[2 * j + h] >> 4);
  c.d = quant::f16(quant::ld16(b + 80)), c.dmin = quant::f16(quant::ld16(b + 82));
}

// IQ1_M's codes with the 32's one scale and one delta sign (qh's u16 j)
template <> __device__ inline void codes<quant::kIQ1_S>(const uint8_t* b, int j, Codes& c) {
  const uint32_t qs = quant::ld32(b + 2 + 4 * j);
  const uint32_t h = quant::ld16(b + 34 + 2 * j);
  #pragma unroll
  for (int k = 0; k < 4; k++) {
    const uint64_t g = kIq1sGrid[((qs >> (8 * k)) & 0xFFu) | ((h >> (3 * k)) & 0x07u) << 8];
    c.w[2 * k] = (int) (uint32_t) g, c.w[2 * k + 1] = (int) (uint32_t) (g >> 32);
    c.delta[k] = h & 0x8000 ? -1 : 1;
  }
  c.s21[0] = c.s21[1] = 2 * (int) ((h >> 12) & 0x07) + 1;
  c.d = quant::f16(quant::ld16(b));
}

// Q4_K: the 32's 4-bit codes (sub-block j: qs[32 (j / 2) ..]'s low nibbles for an even j, high for an odd), its
// 6-bit scale and minimum (ggml's get_scale_min_k4) - Q2_K's form with one scale for both halves: (d sc) dot - (dmin m)
// x's sum, each as its eighths (8 sc, 8 m)
template <> __device__ inline void codes<quant::kQ4_K>(const uint8_t* b, int j, Codes& c) {
  const uint8_t* qs = b + 16 + 32 * (j / 2);
  const int shift = 4 * (j % 2);
  for (int t = 0; t < kWords / 2; t++) {
    const uint64_t w = (ld64(qs + 8 * t) >> shift) & 0x0F0F0F0F0F0F0F0Full;
    c.w[2 * t] = (int) (uint32_t) w, c.w[2 * t + 1] = (int) (uint32_t) (w >> 32);
  }
  for (int k = 0; k < 4; k++) c.delta[k] = 0;
  // 16-byte header [d, dmin, scales[12]] in one 128-bit load (Q4_K blocks are 144 B = 9 x 16 B)
  const uint4 h = *(const uint4*) b;
  const uint32_t sh = (uint32_t) ((j & 3) << 3);
  const int s = j < 4 ? (int) ((h.y >> sh) & 63u) : (int) (((h.w >> sh) & 0x0Fu) | (((h.y >> sh) >> 2) & 0x30u));
  const int m = j < 4 ? (int) ((h.z >> sh) & 63u) : (int) ((((h.w >> sh) >> 4) & 0x0Fu) | (((h.z >> sh) >> 2) & 0x30u));
  c.s21[0] = c.s21[1] = 8 * s, c.m8[0] = c.m8[1] = 8 * m;
  c.d = quant::f16(h.x & 0xFFFFu), c.dmin = quant::f16(h.x >> 16);
}

// Q3_K: the 32's 3-bit codes q | (hmask bit) << 2, unsigned (0 .. 7: the value's code + 4), each half its signed 6-bit
// scale (sc - 32) - the half's sum (codes . x) - 4 (x's sum), exact in integers (decode<kQ3_K>'s values: a code minus 4,
// or its high bit set none)
template <> __device__ inline void codes<quant::kQ3_K>(const uint8_t* b, int j, Codes& c) {
  const int n = j / 4, jj = j % 4, bit = 4 * n + jj;
  for (int h = 0; h < 2; h++) {
    const uint8_t* qs = b + 32 + 32 * n + 16 * h;
    const uint8_t* hm = b + 16 * h;
    for (int t = 0; t < 4; t++) {
      const uint32_t q2 = (quant::ld32(qs + 4 * t) >> (2 * jj)) & 0x03030303u;
      const uint32_t h1 = (quant::ld32(hm + 4 * t) >> bit) & 0x01010101u;
      c.w[4 * h + t] = (int) (q2 | h1 << 2);
    }
    const int g = 8 * n + 2 * jj + h, grp = g / 4, w = g % 4;
    const uint8_t* sc = b + 96;
    const int low = ((grp & 1 ? sc[4 + w] : sc[w]) >> (grp & 2 ? 4 : 0)) & 0x0F;
    c.s21[h] = 8 * ((low | ((sc[8 + w] >> (2 * grp)) & 0x03) << 4) - 32);
  }
  for (int k = 0; k < 4; k++) c.delta[k] = 0;
  c.d = quant::f16(quant::ld16(b + 108));
}

// the generic types (kGeneric): each a 32-value block j's codes as int8 words and its halves' float scales - the F32
// decoders' values (quant.h's decode<T>) as dh (code - off) + mh

// Q4_0: d (code - 8), codes 0 .. 15 - values 0 .. 15 the low nibbles of qs's 16 bytes, 16 .. 31 the high
template <> __device__ inline void codes<quant::kQ4_0>(const uint8_t* b, int, Codes& c) {
  for (int t = 0; t < 2; t++) {
    const uint64_t q = ld64(b + 2 + 8 * t);
    const uint32_t w0 = (uint32_t) q, w1 = (uint32_t) (q >> 32);
    c.w[2 * t] = (int) (w0 & 0x0F0F0F0Fu), c.w[4 + 2 * t] = (int) ((w0 >> 4) & 0x0F0F0F0Fu);
    c.w[2 * t + 1] = (int) (w1 & 0x0F0F0F0Fu), c.w[4 + 2 * t + 1] = (int) ((w1 >> 4) & 0x0F0F0F0Fu);
  }
  const float d = quant::f16(quant::ld16(b));
  plain(c, d, d, 8);
}
// Q4_128: d (code - 8) with 4 signed int8s unpacked directly in [-8..+7] (zero cross-byte carry -> kPlainZeroOff)
__device__ inline int q4_s8(uint32_t u) {
  return (int) (((u & 0x0F0F0F0Fu) + 0x78787878u) ^ 0x80808080u);
}
template <> __device__ inline void codes<quant::kQ4_128>(const uint8_t* b, int j, Codes& c) {
#if !defined(__CUDACC__)
  uint4 q;
  __builtin_memcpy(&q, b + 4 + 16 * j, sizeof q);
  c.w[0] = q4_s8(q.x), c.w[4] = q4_s8(q.x >> 4);
  c.w[1] = q4_s8(q.y), c.w[5] = q4_s8(q.y >> 4);
  c.w[2] = q4_s8(q.z), c.w[6] = q4_s8(q.z >> 4);
  c.w[3] = q4_s8(q.w), c.w[7] = q4_s8(q.w >> 4);
#else
  const uint32_t* qp = (const uint32_t*) (b + 4 + 16 * j);
#pragma unroll
  for (int t = 0; t < 4; t++) {
    const uint32_t w = __ldg(qp + t);
    c.w[t] = q4_s8(w), c.w[4 + t] = q4_s8(w >> 4);
  }
#endif
#if defined(__CUDACC__)
  const float d = __uint_as_float(__ldg((const uint32_t*) b));
#else
  const float d = __uint_as_float(*(const uint32_t*) b);
#endif
  plain(c, d, d, 0);
}
// IQ4_NL: d kvalues[code], Q4_0's layout - the table's int8 values the codes
template <> __device__ inline void codes<quant::kIQ4_NL>(const uint8_t* b, int, Codes& c) {
  for (int t = 0; t < 2; t++) {
    const uint64_t q = ld64(b + 2 + 8 * t);
    const uint32_t w0 = (uint32_t) q, w1 = (uint32_t) (q >> 32);
    c.w[2 * t] = table4(w0, 0, kIq4nlTab), c.w[4 + 2 * t] = table4(w0, 4, kIq4nlTab);
    c.w[2 * t + 1] = table4(w1, 0, kIq4nlTab), c.w[4 + 2 * t + 1] = table4(w1, 4, kIq4nlTab);
  }
  const float d = quant::f16(quant::ld16(b));
  plain(c, d, d, 0);
}
// MXFP4: 2^(e - 128) times E2M1 doubled (kMxfp4Values: integers), IQ4_NL's layout after its scale byte
template <> __device__ inline void codes<quant::kMXFP4>(const uint8_t* b, int, Codes& c) {
#if defined(__CUDACC__)
  uint32_t e;
  uint64_t qw0, qw1;
  quant::ldg_mxfp4_block(b, e, qw0, qw1);
  const uint32_t w0 = (uint32_t) qw0, w1 = (uint32_t) (qw0 >> 32);
  const uint32_t w2 = (uint32_t) qw1, w3 = (uint32_t) (qw1 >> 32);
  c.w[0] = table4(w0, 0, kMxfp4Tab), c.w[4] = table4(w0, 4, kMxfp4Tab);
  c.w[1] = table4(w1, 0, kMxfp4Tab), c.w[5] = table4(w1, 4, kMxfp4Tab);
  c.w[2] = table4(w2, 0, kMxfp4Tab), c.w[6] = table4(w2, 4, kMxfp4Tab);
  c.w[3] = table4(w3, 0, kMxfp4Tab), c.w[7] = table4(w3, 4, kMxfp4Tab);
  const float d = quant::e8m0_m128((uint8_t) e);
#else
  for (int t = 0; t < 2; t++) {
    const uint64_t q = ld64(b + 1 + 8 * t);
    const uint32_t w0 = (uint32_t) q, w1 = (uint32_t) (q >> 32);
    c.w[2 * t] = table4(w0, 0, kMxfp4Tab), c.w[4 + 2 * t] = table4(w0, 4, kMxfp4Tab);
    c.w[2 * t + 1] = table4(w1, 0, kMxfp4Tab), c.w[4 + 2 * t + 1] = table4(w1, 4, kMxfp4Tab);
  }
  const float d = quant::e8m0_m128(b[0]);
#endif
  plain(c, d, d, 0);
}
// Q8_0: d code, the codes the int8s themselves
template <> __device__ inline void codes<quant::kQ8_0>(const uint8_t* b, int, Codes& c) {
  for (int t = 0; t < kWords / 2; t++) {
    const uint64_t w = ld64(b + 2 + 8 * t);
    c.w[2 * t] = (int) (uint32_t) w, c.w[2 * t + 1] = (int) (uint32_t) (w >> 32);
  }
  const float d = quant::f16(quant::ld16(b));
  plain(c, d, d, 0);
}
// Q5_1: d q + m, q the 4 low bits (Q4_0's layout, from byte 8) and value i's fifth bit i of qh (bytes 4 .. 7)
template <> __device__ inline void codes<quant::kQ5_1>(const uint8_t* b, int, Codes& c) {
  const uint32_t qh = quant::ld32(b + 4);
  for (int t = 0; t < 4; t++) {
    const uint32_t w = quant::ld32(b + 8 + 4 * t);
    uint32_t h0 = 0, h1 = 0;
    for (int i = 0; i < 4; i++) h0 |= ((qh >> (4 * t + i)) & 1u) << (8 * i + 4), h1 |= ((qh >> (16 + 4 * t + i)) & 1u) << (8 * i + 4);
    c.w[t] = (int) ((w & 0x0F0F0F0Fu) | h0), c.w[4 + t] = (int) (((w >> 4) & 0x0F0F0F0Fu) | h1);
  }
  const float d = quant::f16(quant::ld16(b)), m = quant::f16(quant::ld16(b + 2));
  plain(c, d, d, 0, m, m);
}
// Q2_0: d (code - 1), 64 values: value i bits 2 (i % 4) of byte 2 + i / 4 - block j its bytes 2 + 8j ..
template <> __device__ inline void codes<quant::kQ2_0>(const uint8_t* b, int j, Codes& c) {
  const uint64_t qv = ld64(b + 2 + 8 * j);
  #pragma unroll
  for (int t = 0; t < kWords; t++) {
    const uint32_t v = (uint32_t) ((qv >> (8 * t)) & 0xFFu);
    c.w[t] = (int) ((v & 3u) | ((v >> 2) & 3u) << 8 | ((v >> 4) & 3u) << 16 | ((v >> 6) & 3u) << 24);
  }
  const float d = quant::f16(quant::ld16(b));
  plain(c, d, d, 1);
}
// NVFP4: 64 values, 4 UE4M3 scales (sub-block s, values 16s ..) then sub-block s's value i < 8 in byte 4 + 8s + i's
// low nibble, i + 8 its high one; E2M1 doubled times half the scale - block j its sub-blocks 2j and 2j + 1, a half each
template <> __device__ inline void codes<quant::kNVFP4>(const uint8_t* b, int j, Codes& c) {
  #pragma unroll
  for (int h = 0; h < 2; h++) {
    const uint8_t* q = b + 4 + 8 * (2 * j + h);
    #pragma unroll
    for (int t = 0; t < 2; t++) {
      uint32_t w;
      __builtin_memcpy(&w, q + 4 * t, 4);
      c.w[4 * h + t] = table4(w, 0, kMxfp4Tab), c.w[4 * h + 2 + t] = table4(w, 4, kMxfp4Tab);
    }
  }
  plain(c, rnd::ue4m3_value(b[2 * j]) * 0.5f, rnd::ue4m3_value(b[2 * j + 1]) * 0.5f, 0);
}
// Q5_K: (d sc) q - (dmin m), group j's 4 low bits qs[32 (j / 2) ..] (low nibbles even j, high odd) and its fifth
// qh's bit j; scales Q4_K's
template <> __device__ inline void codes<quant::kQ5_K>(const uint8_t* b, int j, Codes& c) {
  const uint8_t *qs = b + 48 + 32 * (j / 2), *qh = b + 16;
  const int shift = 4 * (j % 2);
  for (int t = 0; t < kWords / 2; t++) {
    const uint64_t w = ((ld64(qs + 8 * t) >> shift) & 0x0F0F0F0F0F0F0F0Full) |
                       (((ld64(qh + 8 * t) >> j) & 0x0101010101010101ull) << 4);
    c.w[2 * t] = (int) (uint32_t) w, c.w[2 * t + 1] = (int) (uint32_t) (w >> 32);
  }
  const uint8_t* sc = b + 4;
  const int s = j < 4 ? sc[j] & 63 : (sc[j + 4] & 0x0F) | ((sc[j - 4] >> 6) << 4);
  const int m = j < 4 ? sc[j + 4] & 63 : (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4);
  const float d = quant::f16(quant::ld16(b)) * (float) s, dm = quant::f16(quant::ld16(b + 2)) * (float) m;
  plain(c, d, d, 0, -dm, -dm);
}
// Q6_K: (d sc) (q - 32), q 4 bits of ql and 2 of qh; group j (h = j / 4, r = j % 4) its values l: ql[64 h + 32 (r % 2)
// + l] >> 4 (r / 2), qh[32 h + l] >> 2 r; a half's int8 scale sc[2j + half]
template <> __device__ inline void codes<quant::kQ6_K>(const uint8_t* b, int j, Codes& c) {
  const int h = j / 4, r = j % 4;
  const uint8_t *ql = b + 64 * h + 32 * (r % 2), *qh = b + 128 + 32 * h;
  for (int t = 0; t < kWords / 2; t++) {
    const uint64_t w = ((ld64(ql + 8 * t) >> (4 * (r / 2))) & 0x0F0F0F0F0F0F0F0Full) |
                       (((ld64(qh + 8 * t) >> (2 * r)) & 0x0303030303030303ull) << 4);
    c.w[2 * t] = (int) (uint32_t) w, c.w[2 * t + 1] = (int) (uint32_t) (w >> 32);
  }
  const int8_t* sc = (const int8_t*) (b + 192);
  const float d = quant::f16(quant::ld16(b + 208));
  plain(c, d * (float) sc[2 * j], d * (float) sc[2 * j + 1], 32);
}
// IQ4_XS: (d (ls - 32)) kvalues[code], group j's 6-bit ls, its codes IQ4_NL's layout in qs[16 j ..] (from byte 8)
template <> __device__ inline void codes<quant::kIQ4_XS>(const uint8_t* b, int j, Codes& c) {
  for (int t = 0; t < 2; t++) {
    const uint64_t q = ld64(b + 8 + 16 * j + 8 * t);
    const uint32_t w0 = (uint32_t) q, w1 = (uint32_t) (q >> 32);
    c.w[2 * t] = table4(w0, 0, kIq4nlTab), c.w[4 + 2 * t] = table4(w0, 4, kIq4nlTab);
    c.w[2 * t + 1] = table4(w1, 0, kIq4nlTab), c.w[4 + 2 * t + 1] = table4(w1, 4, kIq4nlTab);
  }
  const int ls = ((b[4 + j / 2] >> (4 * (j % 2))) & 0x0F) | ((quant::ld16(b + 2) >> (2 * j)) & 0x03) << 4;
  const float d = quant::f16(quant::ld16(b)) * (float) (ls - 32);
  plain(c, d, d, 0);
}

// a block's exact integers against x: g[h] its half h's codes' dot (16 values), q[k] x's quarter k's sum (8 values).
// every type's block sum is combine<T>'s float arithmetic on them
template <quant::Type T>
constexpr bool kPlainZeroOff = T == quant::kQ8_0 || T == quant::kQ4_128 || T == quant::kIQ4_NL || T == quant::kMXFP4 ||
                               T == quant::kNVFP4 || T == quant::kIQ4_XS;
template <quant::Type T>
constexpr bool kQuarters = (kGeneric<T> && !kPlainZeroOff<T>) || T == quant::kQ3_K || T == quant::kQ2_K ||
                           T == quant::kQ4_K || T == quant::kIQ1_M || T == quant::kIQ1_S;

// the block's sum before x's scale, from its integers: each half's, in the contract's order
template <quant::Type T>
__device__ inline float combine(const Codes& c, const int* g, const int* q) {
  if constexpr (T == quant::kMXFP4 || T == quant::kQ4_128) {
    // Shared scale across all 32 values (c.dh[0] == c.dh[1]) and |g[0] + g[1]| < 2^15 -> single F32 multiply.
    return c.dh[0] * (float) (g[0] + g[1]);
  }
  if constexpr (kPlainZeroOff<T>) {  // off == 0, mh == 0: dh * g (no quarter x sums)
    return c.dh[0] * (float) g[0] + c.dh[1] * (float) g[1];
  }
  if constexpr (kGeneric<T>) {  // each half: dh (its codes' dot - off x's sum) + mh x's sum
    float r = 0.0f;
    for (int h = 0; h < 2; h++) {
      const int sx = q[2 * h] + q[2 * h + 1];
      const float p = c.dh[h] * (float) (g[h] - c.off[h] * sx) + c.mh[h] * (float) sx;
      r = h ? r + p : p;
    }
    return r;
  }
  if constexpr (T == quant::kQ3_K) {  // each half: its codes' dot less 4 x's sum (the codes' + 4), its scale
    float r = 0.0f;
    for (int h = 0; h < 2; h++) {
      const float p = lane_q8_part(c.d, c.s21[h], g[h] - 4 * (q[2 * h] + q[2 * h + 1]));
      r = h ? r + p : p;
    }
    return r;
  }
  if constexpr (T == quant::kQ2_K || T == quant::kQ4_K) {  // each half: its codes' dot and x's sum (a minimum's)
    float r = 0.0f;
    for (int h = 0; h < 2; h++) {
      const int sx = q[2 * h] + q[2 * h + 1];
      r = h ? r + lane_q8_part_min(c.d, c.s21[1], g[1], c.dmin, c.m8[1], sx)
            : lane_q8_part_min(c.d, c.s21[0], g[0], c.dmin, c.m8[0], sx);
    }
    return r;
  }
  int isum[2];
  for (int h = 0; h < 2; h++) {
    if constexpr (T == quant::kIQ1_M || T == quant::kIQ1_S)  // 8 (grid . x) +- each quarter's x sum
      isum[h] = 8 * g[h] + c.delta[2 * h] * q[2 * h] + c.delta[2 * h + 1] * q[2 * h + 1];
    else
      isum[h] = g[h];
  }
  return lane_q8_part(c.d, c.s21[0], isum[0]) + lane_q8_part(c.d, c.s21[1], isum[1]);
}

// the block's sum against x's 8 words, before x's scale: its integers by v_dot4, then combine's
template <quant::Type T>
__device__ inline float block_sum(const Codes& c, const int* x, const int* q_in = nullptr) {
  int g[2], q[4] = {0, 0, 0, 0};
  for (int h = 0; h < 2; h++)
    g[h] = dot4(c.w[4 * h + 3], x[4 * h + 3],
                dot4(c.w[4 * h + 2], x[4 * h + 2], dot4(c.w[4 * h + 1], x[4 * h + 1], dot4(c.w[4 * h], x[4 * h], 0))));
  if constexpr (kQuarters<T>) {
    if (q_in) {
      for (int k = 0; k < 4; k++) q[k] = q_in[k];
    } else {
      for (int k = 0; k < 4; k++) q[k] = dot4(0x01010101, x[2 * k + 1], dot4(0x01010101, x[2 * k], 0));
    }
  }
  return combine<T>(c, g, q);
}

}  // namespace q8
