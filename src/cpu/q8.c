#include <immintrin.h>
#include <pthread.h>
#include <stdlib.h>
#include <string.h>

#include "lane.h"
#include "quant_grids.h"
#include "osmos/cpu/q8.h"

/* kernels/lane.h's contract on AVX-512 (the GPU's kernels/q8.h): 16 blocks of a row at a time - their codes decoded
   once as 8 vectors of 64 magnitudes and 64 signs, then for each token x negated where a code is, vpdpbusd's exact
   sums, each 16-value half's 4 of them added by an in-lane transpose, and lane.h's float steps a block a float lane.
   built -ffp-contract=off: the one fused product the fmadd the contract writes */

#define QK 256
#define PER (QK / LANE_Q8_VALUES) /* a 256-value block's blocks of 32 */
#define GROUP 16                  /* blocks a step of the float steps: a float vector's lanes */
#define PAIRS (GROUP / 2)         /* 64-byte vectors a group: two blocks each */
#define HALF_GROUP 0x00FF         /* the float lanes of a group's first 8 blocks (a row's last, when it ends there) */
/* a group's float lane e holds its block perm(e) = 8 (e / 8) + 2 (e % 4) + (e / 4) % 2: the transpose's order (a
   128-bit lane of the dots one half-block, a pair's 4 halves a vector's 4 lanes) */
#define SETR(...) _mm512_setr_epi32(__VA_ARGS__) /* (gcc's is a macro: the lists below expanded first) */
#define PERM 0, 2, 4, 6, 1, 3, 5, 7, 8, 10, 12, 14, 9, 11, 13, 15
#define PERM_INV 0, 4, 1, 5, 2, 6, 3, 7, 8, 12, 9, 13, 10, 14, 11, 15
/* the pairs' 2s + 1 bytes (pair k's at 4 k: block 2 k's two halves, then block 2 k + 1's) to the float lanes: lane
   e's half h is byte 2 perm(e) + h - 16 bytes of first halves, then 16 of second */
#define SCALE_BYTES 0x0C080400, 0x0E0A0602, 0x1C181410, 0x1E1A1612, 0x0D090501, 0x0F0B0703, 0x1D191511, 0x1F1B1713
#define INLINE __attribute__((always_inline)) inline
#define AVX512 __attribute__((target("avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx512vbmi,bmi2")))

static INLINE uint32_t ld16(const uint8_t *p)
{
  uint16_t v;
  memcpy(&v, p, sizeof v);
  return v;
}
static INLINE uint32_t ld32(const uint8_t *p)
{
  uint32_t v;
  memcpy(&v, p, sizeof v);
  return v;
}
static INLINE uint64_t ld64(const uint8_t *p)
{
  uint64_t v;
  memcpy(&v, p, sizeof v);
  return v;
}
static INLINE float f16(uint32_t bits)
{
  const uint16_t b = (uint16_t)bits;
  _Float16 h;
  memcpy(&h, &b, sizeof h);
  return (float)h;
}

/* two blocks' codes (64 values): magnitudes as bytes, the negative ones' mask; each half's 2s + 1 (block 0's two,
   block 1's two, a byte each) and the 256-value block's d */
#define NIBBLES 0x0F0F0F0Fu /* 4 fields of 4 bits to a byte each by pdep */
#define TRIPLES 0x07070707u /* of 3 bits */
#define ODD 0x01010101u     /* each byte's + 1 of 2s + 1 (2s + 1 <= 31: no carry) */
typedef struct
{
  __m512i mag;
  __mmask64 neg;
  uint32_t s21; /* a byte each: block 0's halves, then block 1's (Q2_K's 8 sc) */
  float d;
  uint32_t m8; /* Q2_K's: its halves' 8 m, as s21's bytes */
  float dmin;
} Pair;

/* IQ2_XXS's and IQ2_XS's 8 chunks: unsigned grid bytes; a sign byte each, kKsigns' - its 7-bit index and that
   index's parity as bit 7 (an even count of negatives) - computed from the 8 indices (56 bits), not looked up: each
   index to a byte by pdep, each byte's parity folded into its bit 0 (the shifts within a byte), then to bit 7 */
#define KSIGN_BYTES 0x7F7F7F7F7F7F7F7Full
#define KSIGN_LOW 0x0101010101010101ull
#define KSIGN_PARITY 7
AVX512 static INLINE void signed_grid(Pair *p, const uint64_t g[8], uint64_t idx56)
{
  const uint64_t m = _pdep_u64(idx56, KSIGN_BYTES);
  uint64_t x = m ^ (m >> 4);
  x ^= x >> 2;
  x ^= x >> 1;
  p->mag = _mm512_set_epi64((long long)g[7], (long long)g[6], (long long)g[5], (long long)g[4], (long long)g[3],
                            (long long)g[2], (long long)g[1], (long long)g[0]);
  p->neg = _cvtu64_mask64(m | (x & KSIGN_LOW) << KSIGN_PARITY);
}

#define IQ2_XXS_SIGNS 0x0FFFFFFFu /* an aux word's 4 sign indices; its top 4 bits s */
AVX512 static INLINE void pair_iq2_xxs(const uint8_t *b, int j, Pair *p)
{
  const uint8_t *q = b + 2 + 8 * j; /* a block 8 bytes: 4 grid indices, then the aux word */
  const uint32_t a0 = ld32(q + 4), a1 = ld32(q + 12);
  uint64_t g[8];
#pragma GCC unroll 4
  for (int c = 0; c < 4; c++)
    g[c] = kIq2xxsGrid[q[c]], g[4 + c] = kIq2xxsGrid[q[8 + c]];
  signed_grid(p, g, (uint64_t)(a0 & IQ2_XXS_SIGNS) | (uint64_t)(a1 & IQ2_XXS_SIGNS) << 28);
  p->s21 = 2 * ((a0 >> 28) * 0x0101u | (a1 >> 28) * 0x01010000u) + ODD;
  p->d = f16(ld16(b));
}

#define IQ2_XS_SIGNS 0xFE00FE00FE00FE00ull /* 4 words' top 7 bits: their sign indices; the low 9 the grid's */
#define IQ2_XS_GRID 511
AVX512 static INLINE void pair_iq2_xs(const uint8_t *b, int j, Pair *p)
{
  const uint64_t w0 = ld64(b + 2 + 8 * j), w1 = ld64(b + 10 + 8 * j); /* chunks 4 j .. 4 j + 7, a word each */
  uint64_t g[8];
#pragma GCC unroll 4
  for (int k = 0; k < 4; k++)
    g[k] = kIq2xsGrid[(w0 >> (16 * k)) & IQ2_XS_GRID], g[4 + k] = kIq2xsGrid[(w1 >> (16 * k)) & IQ2_XS_GRID];
  signed_grid(p, g, _pext_u64(w0, IQ2_XS_SIGNS) | _pext_u64(w1, IQ2_XS_SIGNS) << 28);
  p->s21 = 2 * _pdep_u32(ld16(b + 66 + j), NIBBLES) + ODD; /* a block's byte of two 4-bit s */
  p->d = f16(ld16(b));
}

/* codes 8 grid +- 1 (the grid's -1 / 0 / 1 bytes; a chunk's delta 1/8 as its +- 1): 8 grid by a shift, the bits
   carried from the byte below cleared. j even: the pair's 8 chunks' high nibbles one word, its 4 halves' 3-bit s at
   8 j + 3 h of the scale words */
#define IQ1_DELTA_BITS 0x88888888u /* each high nibble's bit 3: its chunk's delta negative */
AVX512 static INLINE void pair_iq1_m(const uint8_t *b, int j, Pair *p)
{
  const uint64_t sc = ld64(b + 48), qs = ld64(b + 4 * j);
  const uint32_t qh = ld32(b + 32 + 2 * j);
  uint64_t g[8];
#pragma GCC unroll 8
  for (int k = 0; k < 8; k++)
    g[k] = kIq1sGrid[((qs >> (8 * k)) & 0xFF) | ((qh >> (4 * k)) & 0x07) << 8];
  const __m512i gv = _mm512_set_epi64((long long)g[7], (long long)g[6], (long long)g[5], (long long)g[4],
                                      (long long)g[3], (long long)g[2], (long long)g[1], (long long)g[0]);
  const __m512i g8 = _mm512_and_si512(_mm512_slli_epi64(gv, 3), _mm512_set1_epi8((char)0xF8));
  const __m512i one = _mm512_set1_epi8(1);
  const __m512i w = _mm512_mask_blend_epi64((__mmask8)_pext_u32(qh, IQ1_DELTA_BITS), _mm512_add_epi8(g8, one),
                                            _mm512_sub_epi8(g8, one));
  p->mag = _mm512_abs_epi8(w), p->neg = _mm512_movepi8_mask(w);
  p->s21 = 2 * _pdep_u32((uint32_t)(sc >> (8 * j)), TRIPLES) + ODD;
  const uint32_t s0 = (uint32_t)sc & 0xFFFF, s1 = (uint32_t)(sc >> 16) & 0xFFFF;
  const uint32_t s2 = (uint32_t)(sc >> 32) & 0xFFFF, s3 = (uint32_t)(sc >> 48);
  p->d = f16((s0 >> 12) | ((s1 >> 8) & 0x00F0) | ((s2 >> 4) & 0x0F00) | (s3 & 0xF000));
}

/* IQ2_XS's codes from a grid of 1024 (an index's low 8 bits a byte, its high 2 in qh: 16 bits the pair's 8 chunks)
   and the signs stored: the pair's 8 sign bytes are its negatives' mask, bit 8 i + v chunk i's value v */
#define IQ2_S_TWO_BITS 0x03
AVX512 static INLINE void pair_iq2_s(const uint8_t *b, int j, Pair *p)
{
  const uint64_t qs = ld64(b + 2 + 4 * j);
  const uint32_t qh = ld16(b + 66 + j);
  uint64_t g[8];
#pragma GCC unroll 8
  for (int k = 0; k < 8; k++)
    g[k] = kIq2sGrid[((qs >> (8 * k)) & 0xFF) | ((qh >> (2 * k)) & IQ2_S_TWO_BITS) << 8];
  p->mag = _mm512_set_epi64((long long)g[7], (long long)g[6], (long long)g[5], (long long)g[4], (long long)g[3],
                            (long long)g[2], (long long)g[1], (long long)g[0]);
  p->neg = _cvtu64_mask64(ld64(b + 34 + 4 * j));
  p->s21 = 2 * _pdep_u32(ld16(b + 74 + j), NIBBLES) + ODD; /* a block's byte of two 4-bit s */
  p->d = f16(ld16(b));
}

/* IQ1_M's codes 8 grid +- 1 with a u16 for each block of 32: 3 high index bits a chunk, its one s (bits 12-14) for
   both halves, its one delta sign (bit 15) for its 4 chunks */
#define IQ1_S_SCALE_SHIFT 12
#define IQ1_S_NEG_DELTA 0x8000u
#define IQ1_S_BLOCK_CHUNKS 0x0F /* a block's 4 chunks of the pair's 8, as the blend's qwords */
AVX512 static INLINE void pair_iq1_s(const uint8_t *b, int j, Pair *p)
{
  const uint64_t qs = ld64(b + 2 + 4 * j);
  const uint32_t h0 = ld16(b + 34 + 2 * j), h1 = ld16(b + 36 + 2 * j);
  uint64_t g[8];
#pragma GCC unroll 4
  for (int k = 0; k < 4; k++)
    g[k] = kIq1sGrid[((qs >> (8 * k)) & 0xFF) | ((h0 >> (3 * k)) & 0x07) << 8],
    g[4 + k] = kIq1sGrid[((qs >> (8 * (4 + k))) & 0xFF) | ((h1 >> (3 * k)) & 0x07) << 8];
  const __m512i gv = _mm512_set_epi64((long long)g[7], (long long)g[6], (long long)g[5], (long long)g[4],
                                      (long long)g[3], (long long)g[2], (long long)g[1], (long long)g[0]);
  const __m512i g8 = _mm512_and_si512(_mm512_slli_epi64(gv, 3), _mm512_set1_epi8((char)0xF8));
  const __m512i one = _mm512_set1_epi8(1);
  const __mmask8 neg = (__mmask8)((h0 & IQ1_S_NEG_DELTA ? IQ1_S_BLOCK_CHUNKS : 0) |
                                  (h1 & IQ1_S_NEG_DELTA ? IQ1_S_BLOCK_CHUNKS << 4 : 0));
  const __m512i w = _mm512_mask_blend_epi64(neg, _mm512_add_epi8(g8, one), _mm512_sub_epi8(g8, one));
  p->mag = _mm512_abs_epi8(w), p->neg = _mm512_movepi8_mask(w);
  const uint32_t s0 = (h0 >> IQ1_S_SCALE_SHIFT) & 0x07, s1 = (h1 >> IQ1_S_SCALE_SHIFT) & 0x07;
  p->s21 = 2 * (s0 * 0x0101u | s1 * 0x01010000u) + ODD;
  p->d = f16(ld16(b));
}

/* IQ3_XXS's: a block's 4 chunks each two grid entries (4 unsigned bytes each), signed by kKsigns' 7-bit pattern of
   the block's word (its 4 patterns, then s); both halves 2 (2s + 1) - its quarter as the contract's eighth */
AVX512 static INLINE void pair_iq3_xxs(const uint8_t *b, int j, Pair *p)
{
  const uint8_t *q0 = b + 2 + 8 * j, *q1 = q0 + 8;
  const uint32_t a0 = ld32(b + 66 + 4 * j), a1 = ld32(b + 70 + 4 * j);
  uint64_t g[8];
#pragma GCC unroll 4
  for (int k = 0; k < 4; k++)
  {
    g[k] = (uint64_t)kIq3xxsGrid[q0[2 * k]] | (uint64_t)kIq3xxsGrid[q0[2 * k + 1]] << 32;
    g[4 + k] = (uint64_t)kIq3xxsGrid[q1[2 * k]] | (uint64_t)kIq3xxsGrid[q1[2 * k + 1]] << 32;
  }
  signed_grid(p, g, (uint64_t)(a0 & IQ2_XXS_SIGNS) | (uint64_t)(a1 & IQ2_XXS_SIGNS) << 28);
  p->s21 = (2 * (2 * (a0 >> 28) + 1)) * 0x0101u | (2 * (2 * (a1 >> 28) + 1)) * 0x01010000u;
  p->d = f16(ld16(b));
}

/* IQ3_S's: a block's 4 chunks each two grid entries (9-bit indices: qs's bytes, qh's bits 2c and 2c + 1 of the block's
   byte), signed by the chunk's sign byte; both halves 8 (2s + 1) - its whole as the contract's eighth (<= 248: a byte) */
#define IQ3_S_QH 66
#define IQ3_S_SIGNS 74
#define IQ3_S_SCALES 106
AVX512 static INLINE void pair_iq3_s(const uint8_t *b, int j, Pair *p)
{
  const uint8_t *q = b + 2 + 8 * j;
  const uint32_t qh = ld16(b + IQ3_S_QH + j);
  uint64_t g[8];
#pragma GCC unroll 8
  for (int k = 0; k < 8; k++)
    g[k] = (uint64_t)kIq3sGrid[q[2 * k] | ((qh >> (2 * k)) & 1u) << 8] |
           (uint64_t)kIq3sGrid[q[2 * k + 1] | ((qh >> (2 * k + 1)) & 1u) << 8] << 32;
  const uint32_t sc = b[IQ3_S_SCALES + (j >> 1)];
  const uint32_t s0 = sc & 0x0Fu, s1 = sc >> 4;
  p->mag = _mm512_set_epi64((long long)g[7], (long long)g[6], (long long)g[5], (long long)g[4], (long long)g[3],
                            (long long)g[2], (long long)g[1], (long long)g[0]);
  p->neg = _cvtu64_mask64(ld64(b + IQ3_S_SIGNS + 4 * j));
  p->s21 = (8u * (2u * s0 + 1u)) * 0x0101u | ((8u * (2u * s1 + 1u)) * 0x0101u << 16);
  p->d = f16(ld16(b));
}

/* Q2_K's: two blocks' 2-bit codes (the same 32 bytes of qs at shifts 2 (j % 4) and 2 (j % 4) + 2), no signs; each
   half's 8 sc and 8 m from its scale byte (bytes 2j .. 2j + 3: block j's halves, then j + 1's), d and dmin */
#define Q2_K_NIBBLES 0x0F0F0F0Fu
AVX512 static INLINE void pair_q2_k(const uint8_t *b, int j, Pair *p)
{
  const __m256i qs = _mm256_loadu_si256((const __m256i *)(b + 16 + 32 * (j / 4)));
  const __m256i three = _mm256_set1_epi8(3);
  const int sh = 2 * (j % 4);
  const __m256i lo = _mm256_and_si256(_mm256_srl_epi16(qs, _mm_cvtsi32_si128(sh)), three);
  const __m256i hi = _mm256_and_si256(_mm256_srl_epi16(qs, _mm_cvtsi32_si128(sh + 2)), three);
  p->mag = _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
  p->neg = 0;
  const uint32_t sc = ld32(b + 2 * j);
  p->s21 = (sc & Q2_K_NIBBLES) << 3, p->m8 = ((sc >> 4) & Q2_K_NIBBLES) << 3;
  p->d = f16(ld16(b + 80)), p->dmin = f16(ld16(b + 82));
}

/* the decoders by type: each row loop its own, the decoder inlined into it; a type with no arm aborts (ROWS_OF names
   only these) */
#define DECODE(type, b, j, p)                                                                                      \
  ((type) == QTYPE_IQ2_XXS  ? pair_iq2_xxs(b, j, p)                                                               \
   : (type) == QTYPE_IQ2_XS ? pair_iq2_xs(b, j, p)                                                                \
   : (type) == QTYPE_IQ1_M  ? pair_iq1_m(b, j, p)                                                                 \
   : (type) == QTYPE_IQ2_S  ? pair_iq2_s(b, j, p)                                                                 \
   : (type) == QTYPE_IQ1_S  ? pair_iq1_s(b, j, p)                                                                 \
   : (type) == QTYPE_IQ3_XXS ? pair_iq3_xxs(b, j, p)                                                              \
   : (type) == QTYPE_IQ3_S  ? pair_iq3_s(b, j, p)                                                                 \
   : (type) == QTYPE_Q2_K   ? pair_q2_k(b, j, p)                                                                  \
                            : abort())

/* 4 vectors of 16 int32 to one: lane L's 4 of input i summed into its element i (each 128-bit lane a half-block) */
AVX512 static __m512i hsum4(__m512i a, __m512i b, __m512i c, __m512i d)
{
  const __m512i ab = _mm512_add_epi32(_mm512_unpacklo_epi32(a, b), _mm512_unpackhi_epi32(a, b));
  const __m512i cd = _mm512_add_epi32(_mm512_unpacklo_epi32(c, d), _mm512_unpackhi_epi32(c, d));
  return _mm512_add_epi32(_mm512_unpacklo_epi64(ab, cd), _mm512_unpackhi_epi64(ab, cd));
}

#define SEL_HALF0 0x88 /* _mm512_shuffle_i32x4: 128-bit lanes 0, 2 of a, then of b - the blocks' first halves */
#define SEL_HALF1 0xDD /* lanes 1, 3: their second halves */

/* a group (n 8 or 16 blocks from block s0 of the row) times tokens' x into acc[t] (float lane e: block perm(e)) */
#define Q2K_XSUM_GROUPS 32
AVX512 static INLINE void group(uint32_t type, const uint8_t *row, uint32_t bytes, uint32_t s0, int n, const int8_t *q,
                                const float *d, uint32_t cols, uint32_t m, const __m512 *xsum0, const __m512 *xsum1,
                                __m512 *acc)
{
  const uint32_t nb = cols / LANE_Q8_VALUES;
  __m512i mag[PAIRS];
  __mmask64 neg[PAIRS];
  uint32_t s21[PAIRS] = {0}, m8[PAIRS] = {0};
  float sd[2] = {0}; /* the group's two 256-value blocks' d (float lanes 0 .. 7 the first's blocks, 8 .. 15 the next) */
  float smin[2] = {0}; /* Q2_K's dmin, likewise */
#pragma GCC unroll 8
  for (int k = 0; k < n / 2; k++)
  {
    const uint32_t s = s0 + 2 * (uint32_t)k;
    Pair p = {0};
    DECODE(type, row + (s / PER) * bytes, (int)(s % PER), &p);
    mag[k] = p.mag, neg[k] = p.neg, s21[k] = p.s21, sd[k / (PER / 2)] = p.d;
    if (type == QTYPE_Q2_K)
      m8[k] = p.m8, smin[k / (PER / 2)] = p.dmin;
  }
  /* each float lane's d (2s + 1) / 8 for its block's two halves, in lane.h's order: (d (2s + 1)) / 8 */
  const __m512i by = _mm512_permutexvar_epi8(
      SETR(SCALE_BYTES, 0, 0, 0, 0, 0, 0, 0, 0),
      _mm512_castsi256_si512(_mm256_setr_epi32((int)s21[0], (int)s21[1], (int)s21[2], (int)s21[3], (int)s21[4],
                                               (int)s21[5], (int)s21[6], (int)s21[7])));
  const __m512 eighth = _mm512_set1_ps(LANE_Q8_EIGHTH);
  const __m512 dvv = _mm512_mask_blend_ps((__mmask16)~HALF_GROUP, _mm512_set1_ps(sd[0]), _mm512_set1_ps(sd[1]));
  const __m512 s0f = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm512_castsi512_si128(by)));
  const __m512 s1f = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm512_extracti32x4_epi32(by, 1)));
  const __m512 ds0 = _mm512_mul_ps(_mm512_mul_ps(dvv, s0f), eighth);
  const __m512 ds1 = _mm512_mul_ps(_mm512_mul_ps(dvv, s1f), eighth);
  /* Q2_K's minimum: each half's (dmin 8 m) / 8 likewise, against x's sum (the contract's lane_q8_part_min) */
  __m512 dm0 = _mm512_setzero_ps(), dm1 = _mm512_setzero_ps();
  if (type == QTYPE_Q2_K)
  {
    const __m512i bm = _mm512_permutexvar_epi8(
        SETR(SCALE_BYTES, 0, 0, 0, 0, 0, 0, 0, 0),
        _mm512_castsi256_si512(_mm256_setr_epi32((int)m8[0], (int)m8[1], (int)m8[2], (int)m8[3], (int)m8[4],
                                                 (int)m8[5], (int)m8[6], (int)m8[7])));
    const __m512 mvv = _mm512_mask_blend_ps((__mmask16)~HALF_GROUP, _mm512_set1_ps(smin[0]), _mm512_set1_ps(smin[1]));
    dm0 = _mm512_mul_ps(_mm512_mul_ps(mvv, _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm512_castsi512_si128(bm)))), eighth);
    dm1 = _mm512_mul_ps(_mm512_mul_ps(mvv, _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm512_extracti32x4_epi32(bm, 1)))),
                        eighth);
  }
  const __m512i perm = SETR(PERM);
  const __mmask16 live = n == GROUP ? (__mmask16)0xFFFF : (__mmask16)HALF_GROUP;
  const __m512i zero = _mm512_setzero_si512();
  for (uint32_t t = 0; t < m; t++)
  {
    const int8_t *x = q + (uint64_t)t * cols + (uint64_t)s0 * LANE_Q8_VALUES;
    __m512i dot[PAIRS];
#pragma GCC unroll 8
    for (int k = 0; k < PAIRS; k++)
    {
      if (k < n / 2)
      {
        const __m512i xv = _mm512_loadu_si512(x + 64 * k);
        const __m512i xw = type == QTYPE_Q2_K ? xv : _mm512_mask_sub_epi8(xv, neg[k], zero, xv);
        dot[k] = _mm512_dpbusd_epi32(zero, mag[k], xw);
      }
      else
        dot[k] = zero;
    }
    const __m512i lo = hsum4(dot[0], dot[1], dot[2], dot[3]), hi = hsum4(dot[4], dot[5], dot[6], dot[7]);
    __m512 p0 = _mm512_mul_ps(ds0, _mm512_cvtepi32_ps(_mm512_shuffle_i32x4(lo, hi, SEL_HALF0)));
    __m512 p1 = _mm512_mul_ps(ds1, _mm512_cvtepi32_ps(_mm512_shuffle_i32x4(lo, hi, SEL_HALF1)));
    if (type == QTYPE_Q2_K) /* each half's x sum (codes all 1: vpdpbusd's), its minimum's part subtracted */
    {
      if (xsum0)
      {
        p0 = _mm512_sub_ps(p0, _mm512_mul_ps(dm0, xsum0[t]));
        p1 = _mm512_sub_ps(p1, _mm512_mul_ps(dm1, xsum1[t]));
      }
      else
      {
        const __m512i ones = _mm512_set1_epi8(1);
        __m512i sx[PAIRS];
#pragma GCC unroll 8
        for (int k = 0; k < PAIRS; k++)
          sx[k] = k < n / 2 ? _mm512_dpbusd_epi32(zero, ones, _mm512_loadu_si512(x + 64 * k)) : zero;
        const __m512i slo = hsum4(sx[0], sx[1], sx[2], sx[3]), shi = hsum4(sx[4], sx[5], sx[6], sx[7]);
        p0 = _mm512_sub_ps(p0, _mm512_mul_ps(dm0, _mm512_cvtepi32_ps(_mm512_shuffle_i32x4(slo, shi, SEL_HALF0))));
        p1 = _mm512_sub_ps(p1, _mm512_mul_ps(dm1, _mm512_cvtepi32_ps(_mm512_shuffle_i32x4(slo, shi, SEL_HALF1))));
      }
    }
    const __m512 xd = _mm512_permutexvar_ps(perm, _mm512_maskz_loadu_ps(live, d + (uint64_t)t * nb + s0));
    acc[t] = _mm512_mask3_fmadd_ps(xd, _mm512_add_ps(p0, p1), acc[t], live);
  }
}

/* the lanes' sums (float lane e of acc[v] lane 16 v + perm(e)) by the GPU's xor tree */
AVX512 static float tree(const __m512 *acc, int lanes)
{
  const __m512i inv = SETR(PERM_INV);
  float s[2 * GROUP];
  for (int v = 0; v < lanes / GROUP; v++)
    _mm512_storeu_ps(s + GROUP * v, _mm512_permutexvar_ps(inv, acc[v]));
  for (int o = lanes / 2; o > 0; o >>= 1) /* lane l's sum and its partner's: for the lanes below o, s[l] + s[l + o] */
    for (int l = 0; l < o; l++)
      s[l] = s[l] + s[l + o];
  return s[0];
}

#define LANE_GROUPS 2 /* LANE_Q8_LANES' widest, in groups */

AVX512 static INLINE void rows(uint32_t type, uint32_t bytes, const uint8_t *w, uint32_t cols, uint32_t r0, uint32_t r1,
                        const int8_t *q, const float *d, uint32_t m, float *y, uint32_t ys)
{
  const uint32_t nb = cols / LANE_Q8_VALUES, lanes = LANE_Q8_LANES(cols), row_bytes = (cols / QK) * bytes;
  const uint32_t ng = (nb + GROUP - 1) / GROUP, lg = lanes / GROUP;
  __m512 xsum0[Q2K_XSUM_GROUPS][CPU_Q8_TOKENS], xsum1[Q2K_XSUM_GROUPS][CPU_Q8_TOKENS];
  const bool have_xsum = type == QTYPE_Q2_K && ng <= Q2K_XSUM_GROUPS && r0 < r1;
  if (have_xsum)
  {
    const __m512i zero = _mm512_setzero_si512(), ones = _mm512_set1_epi8(1);
    for (uint32_t g = 0, s = 0; g < ng; g++, s += GROUP)
    {
      const int gn = nb - s >= GROUP ? GROUP : GROUP / 2;
      for (uint32_t t = 0; t < m; t++)
      {
        const int8_t *x = q + (uint64_t)t * cols + (uint64_t)s * LANE_Q8_VALUES;
        __m512i sx[PAIRS];
#pragma GCC unroll 8
        for (int k = 0; k < PAIRS; k++)
          sx[k] = k < gn / 2 ? _mm512_dpbusd_epi32(zero, ones, _mm512_loadu_si512(x + 64 * k)) : zero;
        const __m512i slo = hsum4(sx[0], sx[1], sx[2], sx[3]), shi = hsum4(sx[4], sx[5], sx[6], sx[7]);
        xsum0[g][t] = _mm512_cvtepi32_ps(_mm512_shuffle_i32x4(slo, shi, SEL_HALF0));
        xsum1[g][t] = _mm512_cvtepi32_ps(_mm512_shuffle_i32x4(slo, shi, SEL_HALF1));
      }
    }
  }
  for (uint32_t r = r0; r < r1; r++)
  {
    __m512 acc[LANE_GROUPS][CPU_Q8_TOKENS];
    for (uint32_t v = 0; v < lg; v++)
      for (uint32_t t = 0; t < m; t++)
        acc[v][t] = _mm512_setzero_ps();
    for (uint32_t g = 0, s = 0; s < nb; g++, s += GROUP) /* a group's blocks lanes (s % lanes) .. + 15 */
    {
      __m512 *a = acc[(s & (lanes - 1u)) / GROUP];
      const __m512 *xs0 = have_xsum ? xsum0[g] : NULL, *xs1 = have_xsum ? xsum1[g] : NULL;
      if (nb - s >= GROUP) /* the block count a constant: the group's loops unrolled, its codes in registers */
        group(type, w + (uint64_t)r * row_bytes, bytes, s, GROUP, q, d, cols, m, xs0, xs1, a);
      else
        group(type, w + (uint64_t)r * row_bytes, bytes, s, GROUP / 2, q, d, cols, m, xs0, xs1, a);
    }
    for (uint32_t t = 0; t < m; t++)
    {
      __m512 a[LANE_GROUPS] = {acc[0][t], lg > 1 ? acc[1][t] : acc[0][t]};
      y[(uint64_t)t * ys + r] = tree(a, (int)lanes);
    }
  }
}

static INLINE float block_d(uint32_t type, const uint8_t *b)
{
  if (type == QTYPE_Q2_K)
    return f16(ld16(b + 80));
  if (type == QTYPE_IQ1_M)
  {
    const uint64_t sc = ld64(b + 48);
    const uint32_t s0 = (uint32_t)sc & 0xFFFFu, s1 = (uint32_t)(sc >> 16) & 0xFFFFu;
    const uint32_t s2 = (uint32_t)(sc >> 32) & 0xFFFFu, s3 = (uint32_t)(sc >> 48);
    return f16((s0 >> 12) | ((s1 >> 8) & 0x00F0u) | ((s2 >> 4) & 0x0F00u) | (s3 & 0xF000u));
  }
  return f16(ld16(b));
}

/* in-register xor-tree reduction of 16 or 32 lanes (0-ULP bit-exact with tree()) */
AVX512 static INLINE float tree_reg(__m512 a0, __m512 a1, int lanes, __m512i inv)
{
  __m512 v = _mm512_permutexvar_ps(inv, a0);
  if (lanes > GROUP)
    v = _mm512_add_ps(v, _mm512_permutexvar_ps(inv, a1));
  const __m256 y = _mm256_add_ps(_mm512_castps512_ps256(v), _mm512_extractf32x8_ps(v, 1));
  const __m128 x = _mm_add_ps(_mm256_castps256_ps128(y), _mm256_extractf128_ps(y, 1));
  const __m128 x2 = _mm_add_ps(x, _mm_movehl_ps(x, x));
  return _mm_cvtss_f32(_mm_add_ss(x2, _mm_shuffle_ps(x2, x2, 1)));
}

/* Stream-decode single-token (m == 1) group: zero mag[8]/neg[8] stack spills, once-per-256-block d decode */
AVX512 static INLINE __m512 group_m1(uint32_t type, const uint8_t *b0, uint32_t bytes, int n, const int8_t *x,
                                     __m512 xd, const __m512 *xs0, const __m512 *xs1, __m512 acc,
                                     __m512i scale_perm, __m512 eighth, __m512i zero)
{
  const uint8_t *b1 = b0 + bytes;
  uint32_t s21[PAIRS] = {0}, m8[PAIRS] = {0};
  const float sd0 = block_d(type, b0), sd1 = n == GROUP ? block_d(type, b1) : 0.0f;
  const float sm0 = type == QTYPE_Q2_K ? f16(ld16(b0 + 82)) : 0.0f;
  const float sm1 = (type == QTYPE_Q2_K && n == GROUP) ? f16(ld16(b1 + 82)) : 0.0f;
  __m512i d0[4];
#pragma GCC unroll 4
  for (int k = 0; k < 4; k++)
  {
    Pair p = {0};
    DECODE(type, b0, 2 * k, &p);
    s21[k] = p.s21;
    if (type == QTYPE_Q2_K)
      m8[k] = p.m8;
    const __m512i xv = _mm512_loadu_si512(x + 64 * k);
    const __m512i xw = type == QTYPE_Q2_K ? xv : _mm512_mask_sub_epi8(xv, p.neg, zero, xv);
    d0[k] = _mm512_dpbusd_epi32(zero, p.mag, xw);
  }
  const __m512i lo = hsum4(d0[0], d0[1], d0[2], d0[3]);
  __m512i hi = zero;
  if (n == GROUP)
  {
    __m512i d1[4];
#pragma GCC unroll 4
    for (int k = 0; k < 4; k++)
    {
      Pair p = {0};
      DECODE(type, b1, 2 * k, &p);
      s21[4 + k] = p.s21;
      if (type == QTYPE_Q2_K)
        m8[4 + k] = p.m8;
      const __m512i xv = _mm512_loadu_si512(x + 256 + 64 * k);
      const __m512i xw = type == QTYPE_Q2_K ? xv : _mm512_mask_sub_epi8(xv, p.neg, zero, xv);
      d1[k] = _mm512_dpbusd_epi32(zero, p.mag, xw);
    }
    hi = hsum4(d1[0], d1[1], d1[2], d1[3]);
  }
  const __m512i by = _mm512_permutexvar_epi8(
      scale_perm,
      _mm512_castsi256_si512(_mm256_setr_epi32((int)s21[0], (int)s21[1], (int)s21[2], (int)s21[3], (int)s21[4],
                                               (int)s21[5], (int)s21[6], (int)s21[7])));
  const __m512 dvv = _mm512_mask_blend_ps((__mmask16)~HALF_GROUP, _mm512_set1_ps(sd0), _mm512_set1_ps(sd1));
  const __m512 ds0 = _mm512_mul_ps(_mm512_mul_ps(dvv, _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm512_castsi512_si128(by)))),
                                   eighth);
  const __m512 ds1 = _mm512_mul_ps(_mm512_mul_ps(dvv, _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm512_extracti32x4_epi32(by, 1)))),
                                   eighth);
  __m512 p0 = _mm512_mul_ps(ds0, _mm512_cvtepi32_ps(_mm512_shuffle_i32x4(lo, hi, SEL_HALF0)));
  __m512 p1 = _mm512_mul_ps(ds1, _mm512_cvtepi32_ps(_mm512_shuffle_i32x4(lo, hi, SEL_HALF1)));
  if (type == QTYPE_Q2_K)
  {
    const __m512i bm = _mm512_permutexvar_epi8(
        scale_perm,
        _mm512_castsi256_si512(_mm256_setr_epi32((int)m8[0], (int)m8[1], (int)m8[2], (int)m8[3], (int)m8[4],
                                                 (int)m8[5], (int)m8[6], (int)m8[7])));
    const __m512 mvv = _mm512_mask_blend_ps((__mmask16)~HALF_GROUP, _mm512_set1_ps(sm0), _mm512_set1_ps(sm1));
    const __m512 dm0 = _mm512_mul_ps(_mm512_mul_ps(mvv, _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm512_castsi512_si128(bm)))),
                                     eighth);
    const __m512 dm1 = _mm512_mul_ps(_mm512_mul_ps(mvv, _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm512_extracti32x4_epi32(bm, 1)))),
                                     eighth);
    if (xs0)
    {
      p0 = _mm512_sub_ps(p0, _mm512_mul_ps(dm0, *xs0));
      p1 = _mm512_sub_ps(p1, _mm512_mul_ps(dm1, *xs1));
    }
    else
    {
      const __m512i ones = _mm512_set1_epi8(1);
      __m512i sx[PAIRS];
#pragma GCC unroll 8
      for (int k = 0; k < PAIRS; k++)
        sx[k] = k < n / 2 ? _mm512_dpbusd_epi32(zero, ones, _mm512_loadu_si512(x + 64 * k)) : zero;
      const __m512i slo = hsum4(sx[0], sx[1], sx[2], sx[3]), shi = hsum4(sx[4], sx[5], sx[6], sx[7]);
      p0 = _mm512_sub_ps(p0, _mm512_mul_ps(dm0, _mm512_cvtepi32_ps(_mm512_shuffle_i32x4(slo, shi, SEL_HALF0))));
      p1 = _mm512_sub_ps(p1, _mm512_mul_ps(dm1, _mm512_cvtepi32_ps(_mm512_shuffle_i32x4(slo, shi, SEL_HALF1))));
    }
  }
  const __mmask16 live = n == GROUP ? (__mmask16)0xFFFF : (__mmask16)HALF_GROUP;
  return _mm512_mask3_fmadd_ps(xd, _mm512_add_ps(p0, p1), acc, live);
}

/* Stream-decode two-token (m == 2) group: decodes weights once for both tokens, zero mag[8]/neg[8] spills */
AVX512 static INLINE void group_m2(uint32_t type, const uint8_t *b0, uint32_t bytes, int n, const int8_t *x0,
                                   const int8_t *x1, __m512 xd0, __m512 xd1, const __m512 *xs0, const __m512 *xs1,
                                   __m512 *acc0, __m512 *acc1, __m512i scale_perm, __m512 eighth, __m512i zero)
{
  const uint8_t *b1 = b0 + bytes;
  uint32_t s21[PAIRS] = {0}, m8[PAIRS] = {0};
  const float sd0 = block_d(type, b0), sd1 = n == GROUP ? block_d(type, b1) : 0.0f;
  const float sm0 = type == QTYPE_Q2_K ? f16(ld16(b0 + 82)) : 0.0f;
  const float sm1 = (type == QTYPE_Q2_K && n == GROUP) ? f16(ld16(b1 + 82)) : 0.0f;
  __m512i a0[4], a1[4];
#pragma GCC unroll 4
  for (int k = 0; k < 4; k++)
  {
    Pair p = {0};
    DECODE(type, b0, 2 * k, &p);
    s21[k] = p.s21;
    if (type == QTYPE_Q2_K)
      m8[k] = p.m8;
    const __m512i xv0 = _mm512_loadu_si512(x0 + 64 * k);
    const __m512i xv1 = _mm512_loadu_si512(x1 + 64 * k);
    const __m512i xw0 = type == QTYPE_Q2_K ? xv0 : _mm512_mask_sub_epi8(xv0, p.neg, zero, xv0);
    const __m512i xw1 = type == QTYPE_Q2_K ? xv1 : _mm512_mask_sub_epi8(xv1, p.neg, zero, xv1);
    a0[k] = _mm512_dpbusd_epi32(zero, p.mag, xw0);
    a1[k] = _mm512_dpbusd_epi32(zero, p.mag, xw1);
  }
  const __m512i lo0 = hsum4(a0[0], a0[1], a0[2], a0[3]);
  const __m512i lo1 = hsum4(a1[0], a1[1], a1[2], a1[3]);
  __m512i hi0 = zero, hi1 = zero;
  if (n == GROUP)
  {
    __m512i c0[4], c1[4];
#pragma GCC unroll 4
    for (int k = 0; k < 4; k++)
    {
      Pair p = {0};
      DECODE(type, b1, 2 * k, &p);
      s21[4 + k] = p.s21;
      if (type == QTYPE_Q2_K)
        m8[4 + k] = p.m8;
      const __m512i xv0 = _mm512_loadu_si512(x0 + 256 + 64 * k);
      const __m512i xv1 = _mm512_loadu_si512(x1 + 256 + 64 * k);
      const __m512i xw0 = type == QTYPE_Q2_K ? xv0 : _mm512_mask_sub_epi8(xv0, p.neg, zero, xv0);
      const __m512i xw1 = type == QTYPE_Q2_K ? xv1 : _mm512_mask_sub_epi8(xv1, p.neg, zero, xv1);
      c0[k] = _mm512_dpbusd_epi32(zero, p.mag, xw0);
      c1[k] = _mm512_dpbusd_epi32(zero, p.mag, xw1);
    }
    hi0 = hsum4(c0[0], c0[1], c0[2], c0[3]);
    hi1 = hsum4(c1[0], c1[1], c1[2], c1[3]);
  }
  const __m512i by = _mm512_permutexvar_epi8(
      scale_perm,
      _mm512_castsi256_si512(_mm256_setr_epi32((int)s21[0], (int)s21[1], (int)s21[2], (int)s21[3], (int)s21[4],
                                               (int)s21[5], (int)s21[6], (int)s21[7])));
  const __m512 dvv = _mm512_mask_blend_ps((__mmask16)~HALF_GROUP, _mm512_set1_ps(sd0), _mm512_set1_ps(sd1));
  const __m512 ds0 = _mm512_mul_ps(_mm512_mul_ps(dvv, _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm512_castsi512_si128(by)))),
                                   eighth);
  const __m512 ds1 = _mm512_mul_ps(_mm512_mul_ps(dvv, _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm512_extracti32x4_epi32(by, 1)))),
                                   eighth);
  __m512 p00 = _mm512_mul_ps(ds0, _mm512_cvtepi32_ps(_mm512_shuffle_i32x4(lo0, hi0, SEL_HALF0)));
  __m512 p01 = _mm512_mul_ps(ds1, _mm512_cvtepi32_ps(_mm512_shuffle_i32x4(lo0, hi0, SEL_HALF1)));
  __m512 p10 = _mm512_mul_ps(ds0, _mm512_cvtepi32_ps(_mm512_shuffle_i32x4(lo1, hi1, SEL_HALF0)));
  __m512 p11 = _mm512_mul_ps(ds1, _mm512_cvtepi32_ps(_mm512_shuffle_i32x4(lo1, hi1, SEL_HALF1)));
  if (type == QTYPE_Q2_K)
  {
    const __m512i bm = _mm512_permutexvar_epi8(
        scale_perm,
        _mm512_castsi256_si512(_mm256_setr_epi32((int)m8[0], (int)m8[1], (int)m8[2], (int)m8[3], (int)m8[4],
                                                 (int)m8[5], (int)m8[6], (int)m8[7])));
    const __m512 mvv = _mm512_mask_blend_ps((__mmask16)~HALF_GROUP, _mm512_set1_ps(sm0), _mm512_set1_ps(sm1));
    const __m512 dm0 = _mm512_mul_ps(_mm512_mul_ps(mvv, _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm512_castsi512_si128(bm)))),
                                     eighth);
    const __m512 dm1 = _mm512_mul_ps(_mm512_mul_ps(mvv, _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm512_extracti32x4_epi32(bm, 1)))),
                                     eighth);
    if (xs0)
    {
      p00 = _mm512_sub_ps(p00, _mm512_mul_ps(dm0, xs0[0]));
      p01 = _mm512_sub_ps(p01, _mm512_mul_ps(dm1, xs1[0]));
      p10 = _mm512_sub_ps(p10, _mm512_mul_ps(dm0, xs0[1]));
      p11 = _mm512_sub_ps(p11, _mm512_mul_ps(dm1, xs1[1]));
    }
    else
    {
      const __m512i ones = _mm512_set1_epi8(1);
      __m512i sx0[PAIRS], sx1[PAIRS];
#pragma GCC unroll 8
      for (int k = 0; k < PAIRS; k++)
      {
        sx0[k] = k < n / 2 ? _mm512_dpbusd_epi32(zero, ones, _mm512_loadu_si512(x0 + 64 * k)) : zero;
        sx1[k] = k < n / 2 ? _mm512_dpbusd_epi32(zero, ones, _mm512_loadu_si512(x1 + 64 * k)) : zero;
      }
      const __m512i slo0 = hsum4(sx0[0], sx0[1], sx0[2], sx0[3]), shi0 = hsum4(sx0[4], sx0[5], sx0[6], sx0[7]);
      const __m512i slo1 = hsum4(sx1[0], sx1[1], sx1[2], sx1[3]), shi1 = hsum4(sx1[4], sx1[5], sx1[6], sx1[7]);
      p00 = _mm512_sub_ps(p00, _mm512_mul_ps(dm0, _mm512_cvtepi32_ps(_mm512_shuffle_i32x4(slo0, shi0, SEL_HALF0))));
      p01 = _mm512_sub_ps(p01, _mm512_mul_ps(dm1, _mm512_cvtepi32_ps(_mm512_shuffle_i32x4(slo0, shi0, SEL_HALF1))));
      p10 = _mm512_sub_ps(p10, _mm512_mul_ps(dm0, _mm512_cvtepi32_ps(_mm512_shuffle_i32x4(slo1, shi1, SEL_HALF0))));
      p11 = _mm512_sub_ps(p11, _mm512_mul_ps(dm1, _mm512_cvtepi32_ps(_mm512_shuffle_i32x4(slo1, shi1, SEL_HALF1))));
    }
  }
  const __mmask16 live = n == GROUP ? (__mmask16)0xFFFF : (__mmask16)HALF_GROUP;
  *acc0 = _mm512_mask3_fmadd_ps(xd0, _mm512_add_ps(p00, p01), *acc0, live);
  *acc1 = _mm512_mask3_fmadd_ps(xd1, _mm512_add_ps(p10, p11), *acc1, live);
}

AVX512 static INLINE void rows_m1(uint32_t type, uint32_t bytes, const uint8_t *w, uint32_t cols, uint32_t r0,
                                  uint32_t r1, const int8_t *q, const float *d, float *y)
{
  const uint32_t nb = cols / LANE_Q8_VALUES, lanes = LANE_Q8_LANES(cols), row_bytes = (cols / QK) * bytes;
  const uint32_t ng = (nb + GROUP - 1) / GROUP, lg = lanes / GROUP;
  const __m512i perm = SETR(PERM), inv = SETR(PERM_INV);
  const __m512i scale_perm = SETR(SCALE_BYTES, 0, 0, 0, 0, 0, 0, 0, 0);
  const __m512 eighth = _mm512_set1_ps(LANE_Q8_EIGHTH);
  const __m512i zero = _mm512_setzero_si512();
  __m512 xd_cache[Q2K_XSUM_GROUPS], xsum0[Q2K_XSUM_GROUPS], xsum1[Q2K_XSUM_GROUPS];
  const bool have_xd = ng <= Q2K_XSUM_GROUPS && r0 < r1;
  const bool have_xsum = type == QTYPE_Q2_K && have_xd;
  if (have_xd)
  {
    const __m512i ones = _mm512_set1_epi8(1);
    for (uint32_t g = 0, s = 0; g < ng; g++, s += GROUP)
    {
      const int gn = nb - s >= GROUP ? GROUP : GROUP / 2;
      const __mmask16 live = gn == GROUP ? (__mmask16)0xFFFF : (__mmask16)HALF_GROUP;
      xd_cache[g] = _mm512_permutexvar_ps(perm, _mm512_maskz_loadu_ps(live, d + s));
      if (have_xsum)
      {
        const int8_t *x = q + (uint64_t)s * LANE_Q8_VALUES;
        __m512i sx[PAIRS];
#pragma GCC unroll 8
        for (int k = 0; k < PAIRS; k++)
          sx[k] = k < gn / 2 ? _mm512_dpbusd_epi32(zero, ones, _mm512_loadu_si512(x + 64 * k)) : zero;
        const __m512i slo = hsum4(sx[0], sx[1], sx[2], sx[3]), shi = hsum4(sx[4], sx[5], sx[6], sx[7]);
        xsum0[g] = _mm512_cvtepi32_ps(_mm512_shuffle_i32x4(slo, shi, SEL_HALF0));
        xsum1[g] = _mm512_cvtepi32_ps(_mm512_shuffle_i32x4(slo, shi, SEL_HALF1));
      }
    }
  }
  const uint32_t nb_full = nb & ~(uint32_t)(GROUP - 1);
  for (uint32_t r = r0; r < r1; r++)
  {
    const uint8_t *row = w + (uint64_t)r * row_bytes;
    if (r + 1 < r1)
      _mm_prefetch((const char *)(row + row_bytes), _MM_HINT_T0);
    __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();
    uint32_t g = 0, s = 0;
    for (; s < nb_full; g++, s += GROUP)
    {
      const uint8_t *b0 = row + (uint64_t)(s / PER) * bytes;
      const int8_t *x = q + (uint64_t)s * LANE_Q8_VALUES;
      const __m512 xd = have_xd ? xd_cache[g] : _mm512_permutexvar_ps(perm, _mm512_loadu_ps(d + s));
      const __m512 *xs0 = have_xsum ? &xsum0[g] : NULL, *xs1 = have_xsum ? &xsum1[g] : NULL;
      const bool use0 = (lg == 1u) || ((g & 1u) == 0u);
      const __m512 res = group_m1(type, b0, bytes, GROUP, x, xd, xs0, xs1, use0 ? acc0 : acc1, scale_perm, eighth, zero);
      if (use0)
        acc0 = res;
      else
        acc1 = res;
    }
    if (s < nb)
    {
      const uint8_t *b0 = row + (uint64_t)(s / PER) * bytes;
      const int8_t *x = q + (uint64_t)s * LANE_Q8_VALUES;
      const __m512 xd =
          have_xd ? xd_cache[g] : _mm512_permutexvar_ps(perm, _mm512_maskz_loadu_ps((__mmask16)HALF_GROUP, d + s));
      const __m512 *xs0 = have_xsum ? &xsum0[g] : NULL, *xs1 = have_xsum ? &xsum1[g] : NULL;
      const bool use0 = (lg == 1u) || ((g & 1u) == 0u);
      const __m512 res =
          group_m1(type, b0, bytes, GROUP / 2, x, xd, xs0, xs1, use0 ? acc0 : acc1, scale_perm, eighth, zero);
      if (use0)
        acc0 = res;
      else
        acc1 = res;
    }
    y[r] = tree_reg(acc0, acc1, (int)lanes, inv);
  }
}

AVX512 static INLINE void rows_m2(uint32_t type, uint32_t bytes, const uint8_t *w, uint32_t cols, uint32_t r0,
                                  uint32_t r1, const int8_t *q, const float *d, float *y, uint32_t ys)
{
  const uint32_t nb = cols / LANE_Q8_VALUES, lanes = LANE_Q8_LANES(cols), row_bytes = (cols / QK) * bytes;
  const uint32_t ng = (nb + GROUP - 1) / GROUP, lg = lanes / GROUP;
  const __m512i perm = SETR(PERM), inv = SETR(PERM_INV);
  const __m512i scale_perm = SETR(SCALE_BYTES, 0, 0, 0, 0, 0, 0, 0, 0);
  const __m512 eighth = _mm512_set1_ps(LANE_Q8_EIGHTH);
  const __m512i zero = _mm512_setzero_si512();
  const int8_t *q1 = q + cols;
  const float *d1 = d + nb;
  __m512 xd_cache[Q2K_XSUM_GROUPS][2], xsum0[Q2K_XSUM_GROUPS][2], xsum1[Q2K_XSUM_GROUPS][2];
  const bool have_xd = ng <= Q2K_XSUM_GROUPS && r0 < r1;
  const bool have_xsum = type == QTYPE_Q2_K && have_xd;
  if (have_xd)
  {
    const __m512i ones = _mm512_set1_epi8(1);
    for (uint32_t g = 0, s = 0; g < ng; g++, s += GROUP)
    {
      const int gn = nb - s >= GROUP ? GROUP : GROUP / 2;
      const __mmask16 live = gn == GROUP ? (__mmask16)0xFFFF : (__mmask16)HALF_GROUP;
      xd_cache[g][0] = _mm512_permutexvar_ps(perm, _mm512_maskz_loadu_ps(live, d + s));
      xd_cache[g][1] = _mm512_permutexvar_ps(perm, _mm512_maskz_loadu_ps(live, d1 + s));
      if (have_xsum)
      {
        for (uint32_t t = 0; t < 2; t++)
        {
          const int8_t *x = q + (uint64_t)t * cols + (uint64_t)s * LANE_Q8_VALUES;
          __m512i sx[PAIRS];
#pragma GCC unroll 8
          for (int k = 0; k < PAIRS; k++)
            sx[k] = k < gn / 2 ? _mm512_dpbusd_epi32(zero, ones, _mm512_loadu_si512(x + 64 * k)) : zero;
          const __m512i slo = hsum4(sx[0], sx[1], sx[2], sx[3]), shi = hsum4(sx[4], sx[5], sx[6], sx[7]);
          xsum0[g][t] = _mm512_cvtepi32_ps(_mm512_shuffle_i32x4(slo, shi, SEL_HALF0));
          xsum1[g][t] = _mm512_cvtepi32_ps(_mm512_shuffle_i32x4(slo, shi, SEL_HALF1));
        }
      }
    }
  }
  const uint32_t nb_full = nb & ~(uint32_t)(GROUP - 1);
  for (uint32_t r = r0; r < r1; r++)
  {
    const uint8_t *row = w + (uint64_t)r * row_bytes;
    if (r + 1 < r1)
      _mm_prefetch((const char *)(row + row_bytes), _MM_HINT_T0);
    __m512 a00 = _mm512_setzero_ps(), a01 = _mm512_setzero_ps();
    __m512 a10 = _mm512_setzero_ps(), a11 = _mm512_setzero_ps();
    uint32_t g = 0, s = 0;
    for (; s < nb_full; g++, s += GROUP)
    {
      const uint8_t *b0 = row + (uint64_t)(s / PER) * bytes;
      const int8_t *x0 = q + (uint64_t)s * LANE_Q8_VALUES, *x1 = q1 + (uint64_t)s * LANE_Q8_VALUES;
      const __m512 xd0 = have_xd ? xd_cache[g][0] : _mm512_permutexvar_ps(perm, _mm512_loadu_ps(d + s));
      const __m512 xd1 = have_xd ? xd_cache[g][1] : _mm512_permutexvar_ps(perm, _mm512_loadu_ps(d1 + s));
      const __m512 *xs0 = have_xsum ? xsum0[g] : NULL, *xs1 = have_xsum ? xsum1[g] : NULL;
      const bool use0 = (lg == 1u) || ((g & 1u) == 0u);
      __m512 r0v = use0 ? a00 : a01, r1v = use0 ? a10 : a11;
      group_m2(type, b0, bytes, GROUP, x0, x1, xd0, xd1, xs0, xs1, &r0v, &r1v, scale_perm, eighth, zero);
      if (use0)
        a00 = r0v, a10 = r1v;
      else
        a01 = r0v, a11 = r1v;
    }
    if (s < nb)
    {
      const uint8_t *b0 = row + (uint64_t)(s / PER) * bytes;
      const int8_t *x0 = q + (uint64_t)s * LANE_Q8_VALUES, *x1 = q1 + (uint64_t)s * LANE_Q8_VALUES;
      const __m512 xd0 =
          have_xd ? xd_cache[g][0] : _mm512_permutexvar_ps(perm, _mm512_maskz_loadu_ps((__mmask16)HALF_GROUP, d + s));
      const __m512 xd1 =
          have_xd ? xd_cache[g][1] : _mm512_permutexvar_ps(perm, _mm512_maskz_loadu_ps((__mmask16)HALF_GROUP, d1 + s));
      const __m512 *xs0 = have_xsum ? xsum0[g] : NULL, *xs1 = have_xsum ? xsum1[g] : NULL;
      const bool use0 = (lg == 1u) || ((g & 1u) == 0u);
      __m512 r0v = use0 ? a00 : a01, r1v = use0 ? a10 : a11;
      group_m2(type, b0, bytes, GROUP / 2, x0, x1, xd0, xd1, xs0, xs1, &r0v, &r1v, scale_perm, eighth, zero);
      if (use0)
        a00 = r0v, a10 = r1v;
      else
        a01 = r0v, a11 = r1v;
    }
    y[r] = tree_reg(a00, a01, (int)lanes, inv);
    y[ys + r] = tree_reg(a10, a11, (int)lanes, inv);
  }
}

#define ROWS_OF(name, type)                                                                                      \
  AVX512 __attribute__((noinline)) static void name##_m1(const uint8_t *w, uint32_t cols, uint32_t r0, uint32_t r1, \
                                                         const int8_t *q, const float *d, float *y)              \
  {                                                                                                              \
    rows_m1(QTYPE_##type, QTYPE_##type##_BYTES, w, cols, r0, r1, q, d, y);                                       \
  }                                                                                                              \
  AVX512 __attribute__((noinline)) static void name##_m2(const uint8_t *w, uint32_t cols, uint32_t r0, uint32_t r1, \
                                                         const int8_t *q, const float *d, float *y, uint32_t ys) \
  {                                                                                                              \
    rows_m2(QTYPE_##type, QTYPE_##type##_BYTES, w, cols, r0, r1, q, d, y, ys);                                   \
  }                                                                                                              \
  AVX512 __attribute__((noinline)) static void name##_mn(const uint8_t *w, uint32_t cols, uint32_t r0, uint32_t r1, \
                                                         const int8_t *q, const float *d, uint32_t m, float *y,  \
                                                         uint32_t ys)                                            \
  {                                                                                                              \
    rows(QTYPE_##type, QTYPE_##type##_BYTES, w, cols, r0, r1, q, d, m, y, ys);                                   \
  }                                                                                                              \
  AVX512 static void name(const uint8_t *w, uint32_t cols, uint32_t r0, uint32_t r1, const int8_t *q, const float *d, \
                          uint32_t m, float *y, uint32_t ys)                                                     \
  {                                                                                                              \
    if (m == 1u)                                                                                                 \
      name##_m1(w, cols, r0, r1, q, d, y);                                                                       \
    else if (m == 2u)                                                                                            \
      name##_m2(w, cols, r0, r1, q, d, y, ys);                                                                   \
    else                                                                                                         \
      name##_mn(w, cols, r0, r1, q, d, m, y, ys);                                                                \
  }
ROWS_OF(rows_iq2_xxs, IQ2_XXS)
ROWS_OF(rows_iq2_xs, IQ2_XS)
ROWS_OF(rows_iq1_m, IQ1_M)
ROWS_OF(rows_iq2_s, IQ2_S)
ROWS_OF(rows_iq1_s, IQ1_S)
ROWS_OF(rows_iq3_xxs, IQ3_XXS)
ROWS_OF(rows_iq3_s, IQ3_S)
ROWS_OF(rows_q2_k, Q2_K)

static float e8m0_m128(uint32_t e)
{
  const uint32_t bits = e >= 2u ? ((e - 1u) << 23) : (1u << (21u + e));
  float f;
  memcpy(&f, &bits, sizeof f);
  return f;
}

AVX512 static INLINE void group_mxfp4(const uint8_t *row, uint32_t s0, int n, const int8_t *q, const float *d,
                                      uint32_t cols, uint32_t m, __m512 *acc)
{
  const uint32_t nb = cols / LANE_Q8_VALUES;
  const __m128i m15 = _mm_set1_epi8(0x0F);
  const __m512i lut_mag =
      _mm512_broadcast_i32x4(_mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, 1, 2, 3, 4, 6, 8, 12));
  const __m512i sign_bit = _mm512_set1_epi8(8);
  __m512i mag[PAIRS];
  __mmask64 neg[PAIRS];
  float sc[GROUP] = {0};
#pragma GCC unroll 8
  for (int k = 0; k < n / 2; k++)
  {
    const uint8_t *b0 = row + (uint64_t)(s0 + 2 * (uint32_t)k) * QTYPE_MXFP4_BYTES;
    const uint8_t *b1 = b0 + QTYPE_MXFP4_BYTES;
    sc[2 * k] = e8m0_m128(b0[0]);
    sc[2 * k + 1] = e8m0_m128(b1[0]);
    const __m128i r0 = _mm_loadu_si128((const __m128i *)(b0 + 1));
    const __m128i r1 = _mm_loadu_si128((const __m128i *)(b1 + 1));
    const __m256i p0 =
        _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_and_si128(r0, m15)),
                                _mm_and_si128(_mm_srli_epi16(r0, 4), m15), 1);
    const __m256i p1 =
        _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_and_si128(r1, m15)),
                                _mm_and_si128(_mm_srli_epi16(r1, 4), m15), 1);
    const __m512i nib = _mm512_inserti64x4(_mm512_castsi256_si512(p0), p1, 1);
    mag[k] = _mm512_shuffle_epi8(lut_mag, nib);
    neg[k] = _mm512_test_epi8_mask(nib, sign_bit);
  }
  const __m512i perm = SETR(PERM);
  const __m512 ds = _mm512_permutexvar_ps(perm, _mm512_loadu_ps(sc));
  const __mmask16 live = n == GROUP ? (__mmask16)0xFFFF : (__mmask16)HALF_GROUP;
  const __m512i zero = _mm512_setzero_si512();
  for (uint32_t t = 0; t < m; t++)
  {
    const int8_t *x = q + (uint64_t)t * cols + (uint64_t)s0 * LANE_Q8_VALUES;
    __m512i dot[PAIRS];
#pragma GCC unroll 8
    for (int k = 0; k < PAIRS; k++)
    {
      if (k < n / 2)
      {
        const __m512i xv = _mm512_loadu_si512(x + 64 * k);
        const __m512i xw = _mm512_mask_sub_epi8(xv, neg[k], zero, xv);
        dot[k] = _mm512_dpbusd_epi32(zero, mag[k], xw);
      }
      else
        dot[k] = zero;
    }
    const __m512i lo = hsum4(dot[0], dot[1], dot[2], dot[3]), hi = hsum4(dot[4], dot[5], dot[6], dot[7]);
    const __m512 p0 = _mm512_mul_ps(ds, _mm512_cvtepi32_ps(_mm512_shuffle_i32x4(lo, hi, SEL_HALF0)));
    const __m512 p1 = _mm512_mul_ps(ds, _mm512_cvtepi32_ps(_mm512_shuffle_i32x4(lo, hi, SEL_HALF1)));
    const __m512 xd = _mm512_permutexvar_ps(perm, _mm512_maskz_loadu_ps(live, d + (uint64_t)t * nb + s0));
    acc[t] = _mm512_mask3_fmadd_ps(xd, _mm512_add_ps(p0, p1), acc[t], live);
  }
}

AVX512 static INLINE __m512 e8m0_vec16(uint64_t sc_lo, uint64_t sc_hi)
{
  const __m512i ev = _mm512_cvtepu8_epi32(_mm_set_epi64x((long long)sc_hi, (long long)sc_lo));
  const __mmask16 ge2 = _mm512_cmpge_epu32_mask(ev, _mm512_set1_epi32(2));
  const __m512i hi = _mm512_slli_epi32(_mm512_sub_epi32(ev, _mm512_set1_epi32(1)), 23);
  const __m512i lo = _mm512_sllv_epi32(_mm512_set1_epi32(1), _mm512_add_epi32(ev, _mm512_set1_epi32(21)));
  return _mm512_castsi512_ps(_mm512_mask_blend_epi32(ge2, lo, hi));
}

AVX512 static INLINE __m512i mxfp4_pair_dot(const uint8_t *b0, const int8_t *x, __m128i m15, __m512i lut_mag,
                                            __m512i sign_bit, __m512i zero)
{
  const __m128i r0 = _mm_loadu_si128((const __m128i *)(b0 + 1));
  const __m128i r1 = _mm_loadu_si128((const __m128i *)(b0 + 1 + QTYPE_MXFP4_BYTES));
  const __m256i p0 = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_and_si128(r0, m15)),
                                             _mm_and_si128(_mm_srli_epi16(r0, 4), m15), 1);
  const __m256i p1 = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_and_si128(r1, m15)),
                                             _mm_and_si128(_mm_srli_epi16(r1, 4), m15), 1);
  const __m512i nib = _mm512_inserti64x4(_mm512_castsi256_si512(p0), p1, 1);
  const __m512i mag = _mm512_shuffle_epi8(lut_mag, nib);
  const __mmask64 neg = _mm512_test_epi8_mask(nib, sign_bit);
  const __m512i xv = _mm512_loadu_si512(x);
  const __m512i xw = _mm512_mask_sub_epi8(xv, neg, zero, xv);
  return _mm512_dpbusd_epi32(zero, mag, xw);
}

/* Single-token MXFP4 group: decodes and dots one pair at a time in registers (zero mag/neg/acc stack spills) */
AVX512 static INLINE __m512 group_mxfp4_m1(const uint8_t *b, int n, const int8_t *x, const float *d, __m512 acc,
                                           __m128i m15, __m512i lut_mag, __m512i sign_bit, __m512i zero, __m512i perm)
{
  const __m512i d0 = mxfp4_pair_dot(b + 0 * QTYPE_MXFP4_BYTES, x + 0, m15, lut_mag, sign_bit, zero);
  const __m512i d1 = mxfp4_pair_dot(b + 2 * QTYPE_MXFP4_BYTES, x + 64, m15, lut_mag, sign_bit, zero);
  const __m512i d2 = mxfp4_pair_dot(b + 4 * QTYPE_MXFP4_BYTES, x + 128, m15, lut_mag, sign_bit, zero);
  const __m512i d3 = mxfp4_pair_dot(b + 6 * QTYPE_MXFP4_BYTES, x + 192, m15, lut_mag, sign_bit, zero);
  const __m512i lo = hsum4(d0, d1, d2, d3);
  const uint64_t sc_lo = (uint64_t)b[0 * QTYPE_MXFP4_BYTES] | ((uint64_t)b[1 * QTYPE_MXFP4_BYTES] << 8) |
                         ((uint64_t)b[2 * QTYPE_MXFP4_BYTES] << 16) | ((uint64_t)b[3 * QTYPE_MXFP4_BYTES] << 24) |
                         ((uint64_t)b[4 * QTYPE_MXFP4_BYTES] << 32) | ((uint64_t)b[5 * QTYPE_MXFP4_BYTES] << 40) |
                         ((uint64_t)b[6 * QTYPE_MXFP4_BYTES] << 48) | ((uint64_t)b[7 * QTYPE_MXFP4_BYTES] << 56);
  __m512i hi = zero;
  uint64_t sc_hi = 0;
  if (n == GROUP)
  {
    const __m512i d4 = mxfp4_pair_dot(b + 8 * QTYPE_MXFP4_BYTES, x + 256, m15, lut_mag, sign_bit, zero);
    const __m512i d5 = mxfp4_pair_dot(b + 10 * QTYPE_MXFP4_BYTES, x + 320, m15, lut_mag, sign_bit, zero);
    const __m512i d6 = mxfp4_pair_dot(b + 12 * QTYPE_MXFP4_BYTES, x + 384, m15, lut_mag, sign_bit, zero);
    const __m512i d7 = mxfp4_pair_dot(b + 14 * QTYPE_MXFP4_BYTES, x + 448, m15, lut_mag, sign_bit, zero);
    hi = hsum4(d4, d5, d6, d7);
    sc_hi = (uint64_t)b[8 * QTYPE_MXFP4_BYTES] | ((uint64_t)b[9 * QTYPE_MXFP4_BYTES] << 8) |
            ((uint64_t)b[10 * QTYPE_MXFP4_BYTES] << 16) | ((uint64_t)b[11 * QTYPE_MXFP4_BYTES] << 24) |
            ((uint64_t)b[12 * QTYPE_MXFP4_BYTES] << 32) | ((uint64_t)b[13 * QTYPE_MXFP4_BYTES] << 40) |
            ((uint64_t)b[14 * QTYPE_MXFP4_BYTES] << 48) | ((uint64_t)b[15 * QTYPE_MXFP4_BYTES] << 56);
  }
  const __mmask16 live = n == GROUP ? (__mmask16)0xFFFF : (__mmask16)HALF_GROUP;
  const __m512 ds = _mm512_permutexvar_ps(perm, e8m0_vec16(sc_lo, sc_hi));
  const __m512 p0 = _mm512_mul_ps(ds, _mm512_cvtepi32_ps(_mm512_shuffle_i32x4(lo, hi, SEL_HALF0)));
  const __m512 p1 = _mm512_mul_ps(ds, _mm512_cvtepi32_ps(_mm512_shuffle_i32x4(lo, hi, SEL_HALF1)));
  const __m512 xd = _mm512_permutexvar_ps(perm, _mm512_maskz_loadu_ps(live, d));
  return _mm512_mask3_fmadd_ps(xd, _mm512_add_ps(p0, p1), acc, live);
}

AVX512 static void rows_mxfp4_m1(const uint8_t *w, uint32_t cols, uint32_t r0, uint32_t r1, const int8_t *q,
                                 const float *d, float *y)
{
  const uint32_t nb = cols / LANE_Q8_VALUES, lanes = LANE_Q8_LANES(cols);
  const uint32_t row_bytes = nb * QTYPE_MXFP4_BYTES;
  const __m128i m15 = _mm_set1_epi8(0x0F);
  const __m512i lut_mag =
      _mm512_broadcast_i32x4(_mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, 1, 2, 3, 4, 6, 8, 12));
  const __m512i sign_bit = _mm512_set1_epi8(8);
  const __m512i zero = _mm512_setzero_si512();
  const __m512i perm = SETR(PERM);
  if (lanes == GROUP)
  {
    for (uint32_t r = r0; r < r1; r++)
    {
      const uint8_t *row = w + (uint64_t)r * row_bytes;
      if (r + 2 < r1)
      {
        const uint8_t *pf = row + 2ull * row_bytes;
        _mm_prefetch((const char *)pf, _MM_HINT_T0);
        _mm_prefetch((const char *)(pf + 128), _MM_HINT_T0);
        _mm_prefetch((const char *)(pf + 256), _MM_HINT_T0);
      }
      __m512 acc0 = _mm512_setzero_ps();
      uint32_t s = 0;
      for (; s + GROUP <= nb; s += GROUP)
        acc0 = group_mxfp4_m1(row + (uint64_t)s * QTYPE_MXFP4_BYTES, GROUP, q + (uint64_t)s * LANE_Q8_VALUES, d + s,
                              acc0, m15, lut_mag, sign_bit, zero, perm);
      if (s < nb)
        acc0 = group_mxfp4_m1(row + (uint64_t)s * QTYPE_MXFP4_BYTES, GROUP / 2, q + (uint64_t)s * LANE_Q8_VALUES, d + s,
                              acc0, m15, lut_mag, sign_bit, zero, perm);
      const __m512 a[LANE_GROUPS] = {acc0, acc0};
      y[r] = tree(a, GROUP);
    }
    return;
  }
  for (uint32_t r = r0; r < r1; r++)
  {
    const uint8_t *row = w + (uint64_t)r * row_bytes;
    __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();
    uint32_t s = 0;
    for (; s + 2u * GROUP <= nb; s += 2u * GROUP)
    {
      const uint8_t *b0 = row + (uint64_t)s * QTYPE_MXFP4_BYTES;
      _mm_prefetch((const char *)(b0 + 544), _MM_HINT_T0);
      _mm_prefetch((const char *)(b0 + 672), _MM_HINT_T0);
      _mm_prefetch((const char *)(b0 + 800), _MM_HINT_T0);
      acc0 = group_mxfp4_m1(b0, GROUP, q + (uint64_t)s * LANE_Q8_VALUES, d + s, acc0, m15, lut_mag, sign_bit, zero,
                            perm);
      acc1 = group_mxfp4_m1(b0 + GROUP * QTYPE_MXFP4_BYTES, GROUP, q + (uint64_t)(s + GROUP) * LANE_Q8_VALUES,
                            d + s + GROUP, acc1, m15, lut_mag, sign_bit, zero, perm);
    }
    for (; s < nb; s += GROUP)
    {
      const int gn = nb - s >= GROUP ? GROUP : GROUP / 2;
      if ((s & (2u * GROUP - 1u)) == 0u)
        acc0 = group_mxfp4_m1(row + (uint64_t)s * QTYPE_MXFP4_BYTES, gn, q + (uint64_t)s * LANE_Q8_VALUES, d + s, acc0,
                              m15, lut_mag, sign_bit, zero, perm);
      else
        acc1 = group_mxfp4_m1(row + (uint64_t)s * QTYPE_MXFP4_BYTES, gn, q + (uint64_t)s * LANE_Q8_VALUES, d + s, acc1,
                              m15, lut_mag, sign_bit, zero, perm);
    }
    const __m512 a[LANE_GROUPS] = {acc0, acc1};
    y[r] = tree(a, 2 * GROUP);
  }
}

AVX512 static INLINE void mxfp4_pair_dot2(const uint8_t *b0, const int8_t *x0, const int8_t *x1, __m128i m15,
                                          __m512i lut_mag, __m512i sign_bit, __m512i zero, __m512i *o0, __m512i *o1)
{
  const __m128i r0 = _mm_loadu_si128((const __m128i *)(b0 + 1));
  const __m128i r1 = _mm_loadu_si128((const __m128i *)(b0 + 1 + QTYPE_MXFP4_BYTES));
  const __m256i p0 = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_and_si128(r0, m15)),
                                             _mm_and_si128(_mm_srli_epi16(r0, 4), m15), 1);
  const __m256i p1 = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_and_si128(r1, m15)),
                                             _mm_and_si128(_mm_srli_epi16(r1, 4), m15), 1);
  const __m512i nib = _mm512_inserti64x4(_mm512_castsi256_si512(p0), p1, 1);
  const __m512i mag = _mm512_shuffle_epi8(lut_mag, nib);
  const __mmask64 neg = _mm512_test_epi8_mask(nib, sign_bit);
  const __m512i xv0 = _mm512_loadu_si512(x0), xv1 = _mm512_loadu_si512(x1);
  *o0 = _mm512_dpbusd_epi32(zero, mag, _mm512_mask_sub_epi8(xv0, neg, zero, xv0));
  *o1 = _mm512_dpbusd_epi32(zero, mag, _mm512_mask_sub_epi8(xv1, neg, zero, xv1));
}

AVX512 static INLINE void group_mxfp4_m2(const uint8_t *b, int n, const int8_t *x0, const int8_t *x1, const float *d0p,
                                         const float *d1p, __m512 *acc0, __m512 *acc1, __m128i m15, __m512i lut_mag,
                                         __m512i sign_bit, __m512i zero, __m512i perm)
{
  __m512i a0, a1, a2, a3, b0v, b1v, b2v, b3v;
  mxfp4_pair_dot2(b + 0 * QTYPE_MXFP4_BYTES, x0 + 0, x1 + 0, m15, lut_mag, sign_bit, zero, &a0, &b0v);
  mxfp4_pair_dot2(b + 2 * QTYPE_MXFP4_BYTES, x0 + 64, x1 + 64, m15, lut_mag, sign_bit, zero, &a1, &b1v);
  mxfp4_pair_dot2(b + 4 * QTYPE_MXFP4_BYTES, x0 + 128, x1 + 128, m15, lut_mag, sign_bit, zero, &a2, &b2v);
  mxfp4_pair_dot2(b + 6 * QTYPE_MXFP4_BYTES, x0 + 192, x1 + 192, m15, lut_mag, sign_bit, zero, &a3, &b3v);
  const __m512i lo0 = hsum4(a0, a1, a2, a3), lo1 = hsum4(b0v, b1v, b2v, b3v);
  const uint64_t sc_lo = (uint64_t)b[0 * QTYPE_MXFP4_BYTES] | ((uint64_t)b[1 * QTYPE_MXFP4_BYTES] << 8) |
                         ((uint64_t)b[2 * QTYPE_MXFP4_BYTES] << 16) | ((uint64_t)b[3 * QTYPE_MXFP4_BYTES] << 24) |
                         ((uint64_t)b[4 * QTYPE_MXFP4_BYTES] << 32) | ((uint64_t)b[5 * QTYPE_MXFP4_BYTES] << 40) |
                         ((uint64_t)b[6 * QTYPE_MXFP4_BYTES] << 48) | ((uint64_t)b[7 * QTYPE_MXFP4_BYTES] << 56);
  __m512i hi0 = zero, hi1 = zero;
  uint64_t sc_hi = 0;
  if (n == GROUP)
  {
    mxfp4_pair_dot2(b + 8 * QTYPE_MXFP4_BYTES, x0 + 256, x1 + 256, m15, lut_mag, sign_bit, zero, &a0, &b0v);
    mxfp4_pair_dot2(b + 10 * QTYPE_MXFP4_BYTES, x0 + 320, x1 + 320, m15, lut_mag, sign_bit, zero, &a1, &b1v);
    mxfp4_pair_dot2(b + 12 * QTYPE_MXFP4_BYTES, x0 + 384, x1 + 384, m15, lut_mag, sign_bit, zero, &a2, &b2v);
    mxfp4_pair_dot2(b + 14 * QTYPE_MXFP4_BYTES, x0 + 448, x1 + 448, m15, lut_mag, sign_bit, zero, &a3, &b3v);
    hi0 = hsum4(a0, a1, a2, a3), hi1 = hsum4(b0v, b1v, b2v, b3v);
    sc_hi = (uint64_t)b[8 * QTYPE_MXFP4_BYTES] | ((uint64_t)b[9 * QTYPE_MXFP4_BYTES] << 8) |
            ((uint64_t)b[10 * QTYPE_MXFP4_BYTES] << 16) | ((uint64_t)b[11 * QTYPE_MXFP4_BYTES] << 24) |
            ((uint64_t)b[12 * QTYPE_MXFP4_BYTES] << 32) | ((uint64_t)b[13 * QTYPE_MXFP4_BYTES] << 40) |
            ((uint64_t)b[14 * QTYPE_MXFP4_BYTES] << 48) | ((uint64_t)b[15 * QTYPE_MXFP4_BYTES] << 56);
  }
  const __mmask16 live = n == GROUP ? (__mmask16)0xFFFF : (__mmask16)HALF_GROUP;
  const __m512 ds = _mm512_permutexvar_ps(perm, e8m0_vec16(sc_lo, sc_hi));
  const __m512 p00 = _mm512_mul_ps(ds, _mm512_cvtepi32_ps(_mm512_shuffle_i32x4(lo0, hi0, SEL_HALF0)));
  const __m512 p01 = _mm512_mul_ps(ds, _mm512_cvtepi32_ps(_mm512_shuffle_i32x4(lo0, hi0, SEL_HALF1)));
  const __m512 xd0 = _mm512_permutexvar_ps(perm, _mm512_maskz_loadu_ps(live, d0p));
  *acc0 = _mm512_mask3_fmadd_ps(xd0, _mm512_add_ps(p00, p01), *acc0, live);
  const __m512 p10 = _mm512_mul_ps(ds, _mm512_cvtepi32_ps(_mm512_shuffle_i32x4(lo1, hi1, SEL_HALF0)));
  const __m512 p11 = _mm512_mul_ps(ds, _mm512_cvtepi32_ps(_mm512_shuffle_i32x4(lo1, hi1, SEL_HALF1)));
  const __m512 xd1 = _mm512_permutexvar_ps(perm, _mm512_maskz_loadu_ps(live, d1p));
  *acc1 = _mm512_mask3_fmadd_ps(xd1, _mm512_add_ps(p10, p11), *acc1, live);
}

AVX512 static void rows_mxfp4_m2(const uint8_t *w, uint32_t cols, uint32_t r0, uint32_t r1, const int8_t *q,
                                 const float *d, float *y, uint32_t ys)
{
  const uint32_t nb = cols / LANE_Q8_VALUES, lanes = LANE_Q8_LANES(cols);
  const uint32_t row_bytes = nb * QTYPE_MXFP4_BYTES;
  const int8_t *q1 = q + cols;
  const float *d1 = d + nb;
  const __m128i m15 = _mm_set1_epi8(0x0F);
  const __m512i lut_mag =
      _mm512_broadcast_i32x4(_mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, 1, 2, 3, 4, 6, 8, 12));
  const __m512i sign_bit = _mm512_set1_epi8(8);
  const __m512i zero = _mm512_setzero_si512();
  const __m512i perm = SETR(PERM);
  if (lanes == GROUP)
  {
    for (uint32_t r = r0; r < r1; r++)
    {
      const uint8_t *row = w + (uint64_t)r * row_bytes;
      if (r + 2 < r1)
      {
        const uint8_t *pf = row + 2ull * row_bytes;
        _mm_prefetch((const char *)pf, _MM_HINT_T0);
        _mm_prefetch((const char *)(pf + 128), _MM_HINT_T0);
      }
      __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps();
      uint32_t s = 0;
      for (; s + GROUP <= nb; s += GROUP)
        group_mxfp4_m2(row + (uint64_t)s * QTYPE_MXFP4_BYTES, GROUP, q + (uint64_t)s * LANE_Q8_VALUES,
                       q1 + (uint64_t)s * LANE_Q8_VALUES, d + s, d1 + s, &a0, &a1, m15, lut_mag, sign_bit, zero, perm);
      if (s < nb)
        group_mxfp4_m2(row + (uint64_t)s * QTYPE_MXFP4_BYTES, GROUP / 2, q + (uint64_t)s * LANE_Q8_VALUES,
                       q1 + (uint64_t)s * LANE_Q8_VALUES, d + s, d1 + s, &a0, &a1, m15, lut_mag, sign_bit, zero, perm);
      const __m512 t0[LANE_GROUPS] = {a0, a0}, t1[LANE_GROUPS] = {a1, a1};
      y[r] = tree(t0, GROUP), y[(uint64_t)ys + r] = tree(t1, GROUP);
    }
    return;
  }
  for (uint32_t r = r0; r < r1; r++)
  {
    const uint8_t *row = w + (uint64_t)r * row_bytes;
    __m512 a00 = _mm512_setzero_ps(), a01 = _mm512_setzero_ps();
    __m512 a10 = _mm512_setzero_ps(), a11 = _mm512_setzero_ps();
    uint32_t s = 0;
    for (; s + 2u * GROUP <= nb; s += 2u * GROUP)
    {
      const uint8_t *b0 = row + (uint64_t)s * QTYPE_MXFP4_BYTES;
      _mm_prefetch((const char *)(b0 + 544), _MM_HINT_T0);
      _mm_prefetch((const char *)(b0 + 672), _MM_HINT_T0);
      group_mxfp4_m2(b0, GROUP, q + (uint64_t)s * LANE_Q8_VALUES, q1 + (uint64_t)s * LANE_Q8_VALUES, d + s, d1 + s,
                     &a00, &a01, m15, lut_mag, sign_bit, zero, perm);
      group_mxfp4_m2(b0 + GROUP * QTYPE_MXFP4_BYTES, GROUP, q + (uint64_t)(s + GROUP) * LANE_Q8_VALUES,
                     q1 + (uint64_t)(s + GROUP) * LANE_Q8_VALUES, d + s + GROUP, d1 + s + GROUP, &a10, &a11, m15,
                     lut_mag, sign_bit, zero, perm);
    }
    for (; s < nb; s += GROUP)
    {
      const int gn = nb - s >= GROUP ? GROUP : GROUP / 2;
      if ((s & (2u * GROUP - 1u)) == 0u)
        group_mxfp4_m2(row + (uint64_t)s * QTYPE_MXFP4_BYTES, gn, q + (uint64_t)s * LANE_Q8_VALUES,
                       q1 + (uint64_t)s * LANE_Q8_VALUES, d + s, d1 + s, &a00, &a01, m15, lut_mag, sign_bit, zero, perm);
      else
        group_mxfp4_m2(row + (uint64_t)s * QTYPE_MXFP4_BYTES, gn, q + (uint64_t)s * LANE_Q8_VALUES,
                       q1 + (uint64_t)s * LANE_Q8_VALUES, d + s, d1 + s, &a10, &a11, m15, lut_mag, sign_bit, zero, perm);
    }
    const __m512 t0[LANE_GROUPS] = {a00, a10}, t1[LANE_GROUPS] = {a01, a11};
    y[r] = tree(t0, 2 * GROUP), y[(uint64_t)ys + r] = tree(t1, 2 * GROUP);
  }
}

AVX512 static void rows_mxfp4(const uint8_t *w, uint32_t cols, uint32_t r0, uint32_t r1, const int8_t *q,
                              const float *d, uint32_t m, float *y, uint32_t ys)
{
  if (m == 1u)
  {
    rows_mxfp4_m1(w, cols, r0, r1, q, d, y);
    return;
  }
  if (m == 2u)
  {
    rows_mxfp4_m2(w, cols, r0, r1, q, d, y, ys);
    return;
  }
  const uint32_t nb = cols / LANE_Q8_VALUES, lanes = LANE_Q8_LANES(cols);
  const uint32_t row_bytes = nb * QTYPE_MXFP4_BYTES, lg = lanes / GROUP;
  for (uint32_t r = r0; r < r1; r++)
  {
    __m512 acc[LANE_GROUPS][CPU_Q8_TOKENS];
    for (uint32_t v = 0; v < lg; v++)
      for (uint32_t t = 0; t < m; t++)
        acc[v][t] = _mm512_setzero_ps();
    for (uint32_t s = 0; s < nb; s += GROUP)
    {
      __m512 *a = acc[(s & (lanes - 1u)) / GROUP];
      if (nb - s >= GROUP)
        group_mxfp4(w + (uint64_t)r * row_bytes, s, GROUP, q, d, cols, m, a);
      else
        group_mxfp4(w + (uint64_t)r * row_bytes, s, GROUP / 2, q, d, cols, m, a);
    }
    for (uint32_t t = 0; t < m; t++)
    {
      __m512 a[LANE_GROUPS] = {acc[0][t], lg > 1 ? acc[1][t] : acc[0][t]};
      y[(uint64_t)t * ys + r] = tree(a, (int)lanes);
    }
  }
}

typedef void (*rows_fn)(const uint8_t *w, uint32_t cols, uint32_t r0, uint32_t r1, const int8_t *q, const float *d,
                        uint32_t m, float *y, uint32_t ys);

static bool g_cpu_q8_ok;
static void cpu_q8_probe(void)
{
  __builtin_cpu_init();
  g_cpu_q8_ok = __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") &&
                __builtin_cpu_supports("avx512vl") && __builtin_cpu_supports("avx512dq") &&
                __builtin_cpu_supports("avx512vnni") && __builtin_cpu_supports("avx512vbmi") &&
                __builtin_cpu_supports("bmi2");
}

bool cpu_q8_ready(void)
{
  static pthread_once_t once = PTHREAD_ONCE_INIT;
  pthread_once(&once, cpu_q8_probe);
  return g_cpu_q8_ok;
}

bool cpu_q8_rows(uint32_t type, const void *w, uint32_t cols, uint32_t r0, uint32_t r1, const int8_t *q, const float *d,
                 uint32_t n, float *y, uint32_t ys)
{
  rows_fn fn;
  switch (type)
  {
  case QTYPE_IQ2_XXS: fn = rows_iq2_xxs; break;
  case QTYPE_IQ2_XS: fn = rows_iq2_xs; break;
  case QTYPE_IQ1_M: fn = rows_iq1_m; break;
  case QTYPE_IQ2_S: fn = rows_iq2_s; break;
  case QTYPE_IQ1_S: fn = rows_iq1_s; break;
  case QTYPE_IQ3_XXS: fn = rows_iq3_xxs; break;
  case QTYPE_IQ3_S: fn = rows_iq3_s; break;
  case QTYPE_Q2_K: fn = rows_q2_k; break;
  case QTYPE_MXFP4: fn = rows_mxfp4; break;
  default: return false;
  }
  if (!w || !q || !d || !y || !n || !cols || cols % QK || r1 < r0 || (n > 1 && r1 > r0 && ys < r1) || !cpu_q8_ready())
    return false;
  for (uint32_t t0 = 0; t0 < n; t0 += CPU_Q8_TOKENS) /* each token's sums its own: any grouping the same bits */
  {
    const uint32_t m = n - t0 < CPU_Q8_TOKENS ? n - t0 : CPU_Q8_TOKENS, nb = cols / LANE_Q8_VALUES;
    fn((const uint8_t *)w, cols, r0, r1, q + (uint64_t)t0 * cols, d + (uint64_t)t0 * nb, m,
         y + (uint64_t)t0 * ys, ys);
  }
  return true;
}

/* a block a time: its largest magnitude (max is exact in any order), x times 127 / it rounded to even, as rintf */
AVX512 static void round_rows(const float *x, uint32_t rows, uint32_t cols, uint32_t xs, int8_t *q, float *d)
{
  const uint32_t nb = cols / LANE_Q8_VALUES;
  for (uint32_t r = 0; r < rows; r++)
    for (uint32_t s = 0; s < nb; s++)
    {
      const float *xb = x + (uint64_t)r * xs + (uint64_t)s * LANE_Q8_VALUES;
      const __m512 a = _mm512_loadu_ps(xb), b = _mm512_loadu_ps(xb + GROUP);
      int8_t *qb = q + (uint64_t)r * cols + (uint64_t)s * LANE_Q8_VALUES;
      if (_mm512_cmp_ps_mask(a, a, _CMP_UNORD_Q) | _mm512_cmp_ps_mask(b, b, _CMP_UNORD_Q))
      {
        memset(qb, 0, LANE_Q8_VALUES);
        d[(uint64_t)r * nb + s] = NAN;
        continue;
      }
      const float amax = _mm512_reduce_max_ps(_mm512_max_ps(_mm512_abs_ps(a), _mm512_abs_ps(b)));
      const __m512 inv = _mm512_set1_ps(lane_q8_inv(amax));
      const int rn = _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC;
      __m512i qa = _mm512_cvt_roundps_epi32(_mm512_mul_ps(a, inv), rn);
      __m512i qb_v = _mm512_cvt_roundps_epi32(_mm512_mul_ps(b, inv), rn);
      if (!isfinite(amax))
      {
        const __m512 pinf = _mm512_set1_ps(INFINITY), ninf = _mm512_set1_ps(-INFINITY);
        const __m512i p127 = _mm512_set1_epi32(127), n127 = _mm512_set1_epi32(-127);
        qa = _mm512_mask_blend_epi32(_mm512_cmp_ps_mask(a, pinf, _CMP_EQ_OQ), qa, p127);
        qa = _mm512_mask_blend_epi32(_mm512_cmp_ps_mask(a, ninf, _CMP_EQ_OQ), qa, n127);
        qb_v = _mm512_mask_blend_epi32(_mm512_cmp_ps_mask(b, pinf, _CMP_EQ_OQ), qb_v, p127);
        qb_v = _mm512_mask_blend_epi32(_mm512_cmp_ps_mask(b, ninf, _CMP_EQ_OQ), qb_v, n127);
      }
      _mm_storeu_si128((__m128i *)qb, _mm512_cvtepi32_epi8(qa));
      _mm_storeu_si128((__m128i *)(qb + GROUP), _mm512_cvtepi32_epi8(qb_v));
      d[(uint64_t)r * nb + s] = lane_q8_scale(amax);
    }
}

bool cpu_q8_round(const float *x, uint32_t rows, uint32_t cols, uint32_t xs, int8_t *q, float *d)
{
  if (!x || !q || !d || !rows || !cols || cols % LANE_Q8_VALUES || xs < cols || !cpu_q8_ready())
    return false;
  round_rows(x, rows, cols, xs, q, d);
  return true;
}
