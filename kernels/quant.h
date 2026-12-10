// the weights' types, decoded on the GPU: 8 values at a time, chunk k of a block (values 8k .. 8k + 7), each value
// the bits gguf-py's dequantize gives (the oracle's weights; tests/gpu/test_quant_gpu.hip). most products here are
// exact in F32 (an f16 scale's 11 bits times small integers: Q5_K's d * sc * q is 22 bits), so their order cannot
// change a bit; Q6_K's (25 bits) and the last subtract are rounded once each, as numpy rounds them. the products are
// __fmul_rn / __fsub_rn all the same, so no contraction into an FMA changes that when a decoder changes.
#pragma once
#include <hip/hip_fp16.h>
#include "port.h"
#include <hip/hip_runtime.h>

#include <cstdint>

#include "quant_grids.h"
#include "round.h"
#include "osmos/model/qtype.h"

namespace quant {

// the table's ids (osmos/model/qtype.h)
enum Type : uint32_t {
  kF32 = QTYPE_F32, kQ8_0 = QTYPE_Q8_0, kQ5_K = QTYPE_Q5_K, kQ6_K = QTYPE_Q6_K, kIQ2_XXS = QTYPE_IQ2_XXS,
  kIQ2_XS = QTYPE_IQ2_XS, kIQ1_S = QTYPE_IQ1_S, kIQ4_NL = QTYPE_IQ4_NL, kIQ2_S = QTYPE_IQ2_S, kIQ1_M = QTYPE_IQ1_M,
  kBF16 = QTYPE_BF16, kMXFP4 = QTYPE_MXFP4, kMXFP8 = QTYPE_MXFP8, kFP8_128 = QTYPE_FP8_128, kIQ3_XXS = QTYPE_IQ3_XXS,
  kIQ3_S = QTYPE_IQ3_S,
  kIQ4_XS = QTYPE_IQ4_XS, kQ4_0 = QTYPE_Q4_0, kQ2_0 = QTYPE_Q2_0, kQ2_K = QTYPE_Q2_K, kQ4_K = QTYPE_Q4_K,
  kQ3_K = QTYPE_Q3_K, kQ5_1 = QTYPE_Q5_1, kNVFP4 = QTYPE_NVFP4, kF8_E4M3 = QTYPE_F8_E4M3,
  kQ5_KR = 0x100 | kQ5_K,  // Q5_K repacked a 16-row tile at a time (below; not a GGUF's: the forward's, at load)
  kBF16R = 0x100 | kBF16,  // BF16 row-rotated (row r left by (r & 15) * 128 vals): mm's, breaks 4/8/16 KB channel camping
};

constexpr int kChunk = 8;
constexpr int kQK = 256;  // a K-quant's or an IQ type's values a block
constexpr int kQ128 = 128;  // FP8_128's values a block
constexpr int kQ32 = 32;  // Q8_0's, IQ4_NL's and Q4_0's
constexpr int kQ64 = 64;  // Q2_0's and NVFP4's
constexpr float kIq1Delta = 0.125f;

template <Type T> struct Block;
#define QUANT_BLOCK(name) \
  template <> struct Block<k##name> { static constexpr int values = QTYPE_##name##_VALUES, bytes = QTYPE_##name##_BYTES; };
QUANT_BLOCK(Q8_0) QUANT_BLOCK(Q5_K) QUANT_BLOCK(Q6_K) QUANT_BLOCK(IQ2_XXS) QUANT_BLOCK(IQ2_XS) QUANT_BLOCK(IQ4_NL)
QUANT_BLOCK(IQ1_M) QUANT_BLOCK(MXFP4) QUANT_BLOCK(MXFP8) QUANT_BLOCK(FP8_128) QUANT_BLOCK(IQ1_S) QUANT_BLOCK(IQ2_S)
QUANT_BLOCK(IQ3_XXS) QUANT_BLOCK(IQ4_XS) QUANT_BLOCK(Q4_0) QUANT_BLOCK(Q2_0) QUANT_BLOCK(Q2_K) QUANT_BLOCK(Q3_K)
QUANT_BLOCK(Q4_K) QUANT_BLOCK(Q5_1) QUANT_BLOCK(NVFP4) QUANT_BLOCK(IQ3_S)
#undef QUANT_BLOCK
template <> struct Block<kQ5_KR> { static constexpr int values = kQK, bytes = 180; };  // a row's share of a tile's
// no block: a chunk of the table's one-value "blocks"
template <> struct Block<kF32> { static constexpr int values = kChunk, bytes = QTYPE_F32_BYTES * kChunk; };
template <> struct Block<kBF16> { static constexpr int values = kChunk, bytes = QTYPE_BF16_BYTES * kChunk; };
template <> struct Block<kBF16R> { static constexpr int values = kChunk, bytes = QTYPE_BF16_BYTES * kChunk; };
template <> struct Block<kF8_E4M3> { static constexpr int values = kChunk, bytes = QTYPE_F8_E4M3_BYTES * kChunk; };
static_assert(QTYPE_F32_VALUES == 1 && QTYPE_BF16_VALUES == 1 && QTYPE_F8_E4M3_VALUES == 1,
              "F32, BF16 and F8_E4M3 decode a value at a time");
static_assert(Block<kQ8_0>::values == kQ32 && Block<kIQ4_NL>::values == kQ32 && Block<kMXFP4>::values == kQ32 &&
                  Block<kMXFP8>::values == kQ32 && Block<kFP8_128>::values == kQ128 &&
                  Block<kQ5_K>::values == kQK && Block<kQ6_K>::values == kQK && Block<kIQ1_M>::values == kQK &&
                  Block<kIQ2_XXS>::values == kQK && Block<kIQ2_XS>::values == kQK && Block<kIQ1_S>::values == kQK &&
                  Block<kIQ2_S>::values == kQK && Block<kIQ3_XXS>::values == kQK && Block<kIQ3_S>::values == kQK &&
                  Block<kIQ4_XS>::values == kQK && Block<kQ4_0>::values == kQ32 && Block<kQ2_0>::values == kQ64 && Block<kQ2_K>::values == kQK && Block<kQ3_K>::values == kQK &&
                  Block<kQ4_K>::values == kQK && Block<kQ5_1>::values == kQ32 && Block<kNVFP4>::values == kQ64,
              "the decoders' block lengths");

// every block's size is even (34, 18, 66, 74, 210 ... bytes; MXFP4's and MXFP8's odd: byte loads only) and every row
// starts even: 16-bit loads, never wider
__device__ inline uint32_t ld16(const uint8_t* p) { return *(const uint16_t*) p; }
__device__ inline uint32_t ld32(const uint8_t* p) { return ld16(p) | ld16(p + 2) << 16; }
__device__ inline uint32_t ld32_u(const uint8_t* p) {
  return (uint32_t) p[0] | (uint32_t) p[1] << 8 | (uint32_t) p[2] << 16 | (uint32_t) p[3] << 24;
}
__device__ inline float f16(uint32_t bits) { return __half2float(__ushort_as_half((unsigned short) bits)); }
__device__ inline float mul(float a, float b) { return __fmul_rn(a, b); }

template <Type T> __device__ void decode(const uint8_t* b, int k, float* v);

// d * x (wide 64-bit load of the 8 int8 codes: 0-ULP identical to byte loads)
template <> __device__ inline void decode<kQ8_0>(const uint8_t* b, int k, float* v) {
  const float d = f16(ld16(b));
  uint64_t q;
  __builtin_memcpy(&q, b + 2 + k * kChunk, sizeof q);
  const int8_t* qs = (const int8_t*) &q;
  for (int j = 0; j < kChunk; j++) v[j] = mul((float) qs[j], d);
}

// (d * sc) * q - (dmin * m); 8 groups of 32, q 4 low bits from qs and a fifth from qh. a block is 176 bytes and
// every one 16-aligned (a tensor's data 32-aligned, its rows whole blocks): wide loads
template <> __device__ inline void decode<kQ5_K>(const uint8_t* b, int k, float* v) {
  const int g = k / 4, l0 = (k % 4) * kChunk;
  const uint32_t dd = *(const uint32_t*) b;
  const uint32_t s0 = *(const uint32_t*) (b + 4), s1 = *(const uint32_t*) (b + 8), s2 = *(const uint32_t*) (b + 12);
  auto byte = [&](int i) { return (int) (((i < 4 ? s0 : i < 8 ? s1 : s2) >> (8 * (i % 4))) & 0xFF); };
  const int s = g < 4 ? byte(g) & 0x3F : (byte(g + 4) & 0x0F) | ((byte(g - 4) >> 2) & 0x30);
  const int m = g < 4 ? byte(g + 4) & 0x3F : (byte(g + 4) >> 4) | ((byte(g) >> 2) & 0x30);
  const float d = mul(f16(dd & 0xFFFF), (float) s), dm = mul(f16(dd >> 16), (float) m);
  const uint64_t qh = *(const uint64_t*) (b + 16 + l0);
  const uint64_t qs = *(const uint64_t*) (b + 48 + (g / 2) * 32 + l0);
  for (int j = 0; j < kChunk; j++) {
    const int q = (int) ((qs >> (8 * j + 4 * (g % 2))) & 0x0F) | (int) (((qh >> (8 * j + g)) & 1) << 4);
    v[j] = __fsub_rn(mul(d, (float) q), dm);
  }
}

// (d * sc) * q - (dmin * m); Q5_K's scales and layout without the fifth bit: 8 groups of 32, q the low (even group)
// or high (odd) nibbles of qs's 32 bytes a pair of groups. 144 bytes a block, every one 16-aligned: wide loads
template <> __device__ inline void decode<kQ4_K>(const uint8_t* b, int k, float* v) {
  const int g = k / 4, l0 = (k % 4) * kChunk;
  const uint32_t dd = *(const uint32_t*) b;
  const uint32_t s0 = *(const uint32_t*) (b + 4), s1 = *(const uint32_t*) (b + 8), s2 = *(const uint32_t*) (b + 12);
  auto byte = [&](int i) { return (int) (((i < 4 ? s0 : i < 8 ? s1 : s2) >> (8 * (i % 4))) & 0xFF); };
  const int s = g < 4 ? byte(g) & 0x3F : (byte(g + 4) & 0x0F) | ((byte(g - 4) >> 2) & 0x30);
  const int m = g < 4 ? byte(g + 4) & 0x3F : (byte(g + 4) >> 4) | ((byte(g) >> 2) & 0x30);
  const float d = mul(f16(dd & 0xFFFF), (float) s), dm = mul(f16(dd >> 16), (float) m);
  const uint64_t qs = *(const uint64_t*) (b + 16 + (g / 2) * 32 + l0);
  for (int j = 0; j < kChunk; j++) v[j] = __fsub_rn(mul(d, (float) ((qs >> (8 * j + 4 * (g % 2))) & 0x0F)), dm);
}

// d * q + m; 32 values, q the low (values 0 .. 15) or high (16 .. 31) nibbles of qs's 16 bytes and a fifth bit,
// value i's bit i of qh. 24 bytes a block, every one 8-aligned
template <> __device__ inline void decode<kQ5_1>(const uint8_t* b, int k, float* v) {
  const float d = f16(ld16(b)), m = f16(ld16(b + 2));
  const uint32_t qh = ld32(b + 4) >> (k * kChunk);
  const uint64_t qs = *(const uint64_t*) (b + 8 + (k % 2) * kChunk);
  for (int j = 0; j < kChunk; j++) {
    const int q = (int) ((qs >> (8 * j + 4 * (k / 2))) & 0x0F) | (int) (((qh >> j) & 1) << 4);
    v[j] = __fadd_rn(mul(d, (float) q), m);
  }
}

// Q5_K repacked (kQ5_KR): rows in tiles of 16 (the matmul's), a tile's block of 256 columns kQ5rTile bytes - the
// 16 rows' d and dmin (kQ5rHead: 4 B a row), then a segment a sub-block g of 32 columns (kQ5rSeg): the 32 slots of
// 16 values (slot half * 16 + r: row r's chunks 4g + half and 4g + 2 + half - a lane's two chunks of mm's one-token
// step) as 8 B of low nibbles (value i at nibble i) at slot * 8, their fifth bits (bit i) as 2 B at 256 + slot * 2,
// then each row's 6-bit (s, m) as 2 B at 320 + r * 2. 16 x 180 bytes a tile's block (+2.3%): a wave's loads of a step
// side by side, the scales unpacked once. the same (d * sc) * q - dmin * m: decode<kQ5_K>'s bits
constexpr int kQ5rRows = 16, kQ5rHead = kQ5rRows * 4, kQ5rSeg = 352, kQ5rTile = kQ5rRows * 180;
constexpr int kQ5rQh = 256, kQ5rSm = 320;
static_assert(kQ5rHead + 8 * kQ5rSeg == kQ5rTile, "a tile's block: its head and 8 segments");

// where a row's chunk c is - a block's bytes and the chunk in it (decode<T>'s b and k), in two halves: the row's base
// (a matvec keeps one a row) and its chunk's place from it. Q5_KR's base its tile's, the chunk its block's in it at
// (row % 16) * 32 + c's chunk in the block; any other type's the row's start and its block's
template <Type T>
__device__ inline const uint8_t* row_base(const uint8_t* w, uint32_t row, uint32_t cols) {
  using B = Block<T>;
  const uint64_t nb = cols / B::values;
  if constexpr (T == kQ5_KR) return w + (uint64_t) (row / kQ5rRows) * nb * kQ5rTile;
  else return w + (uint64_t) row * nb * B::bytes;
}

template <Type T>
__device__ inline const uint8_t* chunk_at(const uint8_t* base, uint32_t row, uint32_t c, int* k) {
  using B = Block<T>;
  constexpr int per = B::values / kChunk;
  if constexpr (T == kQ5_KR) {
    *k = (int) (row % kQ5rRows) * per + (int) (c % per);
    return base + (uint64_t) (c / per) * kQ5rTile;
  } else {
    (void) row;
    *k = (int) (c % per);
    return base + (uint64_t) (c / per) * B::bytes;
  }
}

template <Type T>
__device__ inline const uint8_t* at(const uint8_t* w, uint32_t row, uint32_t cols, uint32_t c, int* k) {
  if constexpr (T == kBF16R) {
    *k = 0;
    const uint32_t cpr = cols / kChunk;
    const uint32_t c_rot = (c + ((row & 15u) << 4)) & (cpr - 1u);
    return w + ((uint64_t) row * cpr + c_rot) * Block<kBF16R>::bytes;
  }
  return chunk_at<T>(row_base<T>(w, row, cols), row, c, k);
}

template <> __device__ inline void decode<kQ5_KR>(const uint8_t* b, int k, float* v) {
  const int r = k / 32, c = k % 32, g = c / 4, half = c % 2, gg = (c % 4) / 2, slot = half * kQ5rRows + r;
  const uint8_t* seg = b + kQ5rHead + g * kQ5rSeg;
  const uint32_t dd = *(const uint32_t*) (b + r * 4);
  const uint32_t qs = (uint32_t) (*(const uint64_t*) (seg + slot * 8) >> (32 * gg));
  const uint32_t qh = ld16(seg + kQ5rQh + slot * 2) >> (8 * gg), sm = ld16(seg + kQ5rSm + r * 2);
  const float d = mul(f16(dd & 0xFFFF), (float) (sm & 0xFF)), dm = mul(f16(dd >> 16), (float) (sm >> 8));
  for (int j = 0; j < kChunk; j++) {
    const int q = (int) ((qs >> (4 * j)) & 0x0F) | (int) (((qh >> j) & 1) << 4);
    v[j] = __fsub_rn(mul(d, (float) q), dm);
  }
}

// (d * sc) * (q - 32); 16 scales of 16, q 4 bits from ql and 2 from qh
template <> __device__ inline void decode<kQ6_K>(const uint8_t* b, int k, float* v) {
  const uint8_t* ql = b;
  const uint8_t* qh = b + 128;
  const int8_t* sc = (const int8_t*) (b + 192);
  const float d0 = f16(ld16(b + 208));
  const int g = k / 4, h = g / 4, r = g % 4, l0 = (k % 4) * kChunk;
  const float d = mul(d0, (float) sc[(g * 32 + l0) / 16]);
  for (int j = 0; j < kChunk; j++) {
    const int l = l0 + j;
    const int lo = (ql[h * 64 + (r % 2) * 32 + l] >> (4 * (r / 2))) & 0x0F;
    const int hi = (qh[h * 32 + l] >> (2 * r)) & 0x03;
    v[j] = mul(d, (float) ((lo | hi << 4) - 32));
  }
}

// (d * (0.5 + s) * 0.25) * grid * sign; 8 groups of 32, each two words: 4 grid bytes, then 4 7-bit signs and s
template <> __device__ inline void decode<kIQ2_XXS>(const uint8_t* b, int k, float* v) {
  const uint8_t* q = b + 2 + (k / 4) * 8;
  const uint32_t aux = ld32(q + 4);
  const float db = mul(mul(f16(ld16(b)), 0.5f + (float) (aux >> 28)), 0.25f);
  const uint64_t grid = kIq2xxsGrid[q[k % 4]];
  const uint8_t signs = kKsigns[(aux >> (7 * (k % 4))) & 0x7F];
  for (int j = 0; j < kChunk; j++) {
    const float x = mul(db, (float) (uint8_t) (grid >> (8 * j)));
    v[j] = (signs >> j) & 1 ? -x : x;
  }
}

// as IQ2_XXS, a 16-bit word a chunk: 9 grid bits, 7 sign bits; a 4-bit scale every two chunks
template <> __device__ inline void decode<kIQ2_XS>(const uint8_t* b, int k, float* v) {
  const uint32_t q = ld16(b + 2 + 2 * k);
  const int s = (b[66 + k / 4] >> (4 * ((k / 2) % 2))) & 0x0F;
  const float db = mul(mul(f16(ld16(b)), 0.5f + (float) s), 0.25f);
  const uint64_t grid = kIq2xsGrid[q & 511];
  const uint8_t signs = kKsigns[q >> 9];
  for (int j = 0; j < kChunk; j++) {
    const float x = mul(db, (float) (uint8_t) (grid >> (8 * j)));
    v[j] = (signs >> j) & 1 ? -x : x;
  }
}

// d * kvalues[q]; values 0-15 the low nibbles, 16-31 the high
template <> __device__ inline void decode<kIQ4_NL>(const uint8_t* b, int k, float* v) {
  const float d = f16(ld16(b));
  const uint8_t* qs = b + 2 + (k % 2) * kChunk;
  for (int j = 0; j < kChunk; j++) v[j] = mul(d, (float) kIq4nlValues[(qs[j] >> (4 * (k / 2))) & 0x0F]);
}

// (d * (0.5 + s) * 0.5) * grid * sign; 8 groups of 32: 8 grid bytes (4 values each), and after the 64 a word a
// group - 4 7-bit signs, then s
template <> __device__ inline void decode<kIQ3_XXS>(const uint8_t* b, int k, float* v) {
  const uint8_t* q = b + 2 + (k / 4) * 8 + (k % 4) * 2;
  const uint32_t aux = ld32(b + 2 + 64 + (k / 4) * 4);
  const float db = mul(mul(f16(ld16(b)), 0.5f + (float) (aux >> 28)), 0.5f);
  const uint8_t signs = kKsigns[(aux >> (7 * (k % 4))) & 0x7F];
  for (int j = 0; j < kChunk; j++) {
    const float x = mul(db, (float) (uint8_t) (kIq3xxsGrid[q[j / 4]] >> (8 * (j % 4))));
    v[j] = (signs >> j) & 1 ? -x : x;
  }
}

// IQ3_S: (d * (2s + 1)) * grid * sign, every product exact in F32 (an f16's 11 bits, an odd 1 .. 31, a grid value 1 ..
// 15: 20 bits). 8 groups of 32: d, qs (64 low index bytes, two a chunk), qh (a byte a group: chunk c's two ninth bits at
// 2c, 2c + 1), signs (a byte a chunk), scales (a nibble a group)
constexpr int kIq3sQs = 2, kIq3sQh = 66, kIq3sSigns = 74, kIq3sScales = 106;
__device__ inline uint64_t iq3s_grid(const uint8_t* b, int k) {
  const uint32_t qh = b[kIq3sQh + k / 4] >> (2 * (k % 4));
  const uint32_t w = ld16(b + kIq3sQs + 2 * k);
  return (uint64_t) kIq3sGrid[(w & 0xFFu) | (qh & 1u) << 8] | (uint64_t) kIq3sGrid[(w >> 8) | (qh & 2u) << 7] << 32;
}
__device__ inline int iq3s_s21(const uint8_t* b, int g) { return 2 * ((b[kIq3sScales + g / 2] >> (4 * (g % 2))) & 0x0F) + 1; }
template <> __device__ inline void decode<kIQ3_S>(const uint8_t* b, int k, float* v) {
  const float db = mul(f16(ld16(b)), (float) iq3s_s21(b, k / 4));
  const uint64_t grid = iq3s_grid(b, k);
  const uint8_t signs = b[kIq3sSigns + k];
  for (int j = 0; j < kChunk; j++) {
    const float x = mul(db, (float) (uint8_t) (grid >> (8 * j)));
    v[j] = (signs >> j) & 1 ? -x : x;
  }
}

// (d * (ls - 32)) * IQ4_NL's value; 8 groups of 32, each a 6-bit ls (its low 4 bits a nibble of bytes 4 .. 7, its
// high 2 of the 16-bit word at 2), its values IQ4_NL's layout in 16 bytes
template <> __device__ inline void decode<kIQ4_XS>(const uint8_t* b, int k, float* v) {
  const int g = k / 4, j0 = (k % 4) * kChunk;
  const int ls = ((b[4 + g / 2] >> (4 * (g % 2))) & 0x0F) | ((ld16(b + 2) >> (2 * g)) & 0x03) << 4;
  const float dl = mul(f16(ld16(b)), (float) (ls - 32));
  const uint8_t* qs = b + 8 + 16 * g + j0 % 16;
  for (int j = 0; j < kChunk; j++) v[j] = mul(dl, (float) kIq4nlValues[(qs[j] >> (4 * (j0 / 16))) & 0x0F]);
}

// d * (code - 8): IQ4_NL's layout (values 0-15 the low nibbles, 16-31 the high), the code itself for its table - an
// f16 times a 4-bit integer, exact in F32 (ggml's dequantize_row_q4_0)
template <> __device__ inline void decode<kQ4_0>(const uint8_t* b, int k, float* v) {
  const float d = f16(ld16(b));
  const uint8_t* qs = b + 2 + (k % 2) * kChunk;
  for (int j = 0; j < kChunk; j++) v[j] = mul(d, (float) ((int) ((qs[j] >> (4 * (k / 2))) & 0x0F) - 8));
}

// d * (code - 1): 64 values, an f16 then 2-bit codes, value i bits 2 (i % 4) of byte i / 4
template <> __device__ inline void decode<kQ2_0>(const uint8_t* b, int k, float* v) {
  const float d = f16(ld16(b));
  const uint8_t* qs = b + 2 + 2 * k;
  for (int j = 0; j < kChunk; j++) v[j] = mul(d, (float) (((qs[j / 4] >> (2 * (j % 4))) & 0x03) - 1));
}

// (d * sc) * q - (dmin * m); 16 groups of 16, each a byte of scales (sc its low nibble, m its high), q 2 bits:
// value i's of byte qs[32 (i / 128) + i % 32] at shift 2 ((i % 128) / 32). bytes: scales (16), qs (64), d, dmin.
// the products exact in F32 (an f16 times 4 bits, times 2): the subtract alone rounds, as numpy's
template <> __device__ inline void decode<kQ2_K>(const uint8_t* b, int k, float* v) {
  const int g = k / 2, l0 = (k % 4) * kChunk, shift = 2 * ((k % 16) / 4);
  const uint8_t* qs = b + 16 + 32 * (k / 16) + l0;
  const float dl = mul(f16(ld16(b + 80)), (float) (b[g] & 0x0F));
  const float ml = mul(f16(ld16(b + 82)), (float) (b[g] >> 4));
  for (int j = 0; j < kChunk; j++) v[j] = __fsub_rn(mul(dl, (float) ((qs[j] >> shift) & 0x03)), ml);
}

// ggml's dequantize_row_q3_K: 16 groups of 16, value i = d * (sc - 32) * (q - (hm ? 0 : 4)) - q 2 bits of byte
// qs[32 (i / 128) + i % 32] at shift 2 ((i % 128) / 32), its high bit hmask[i % 32]'s bit 4 (i / 128) + (i % 128) / 32
// set (else 4 off); sc the group's 6 bits (low 4 a nibble of scales[0..7], high 2 of scales[8..11]). bytes: hmask
// (32), qs (64), scales (12), d. every product exact in F32 (an f16 times 6 bits times 3): the order changes no bit
template <> __device__ inline void decode<kQ3_K>(const uint8_t* b, int k, float* v) {
  const int i0 = k * kChunk, n = i0 / 128, r = i0 % 128, j = r / 32, sub = (r % 32) / 16, l0 = r % 16;
  const int g = 8 * n + 2 * j + sub, grp = g / 4, w = g % 4;
  const uint8_t* sc = b + 96;
  const int low = (grp & 1 ? sc[4 + w] : sc[w]) >> (grp & 2 ? 4 : 0) & 0x0F;
  const int sc6 = low | ((sc[8 + w] >> (2 * grp)) & 0x03) << 4;
  const float dl = mul(f16(ld16(b + 108)), (float) (sc6 - 32));
  const uint8_t* qs = b + 32 + 32 * n + 16 * sub + l0;
  const uint8_t* hm = b + 16 * sub + l0;
  const int bit = 4 * n + j;
  for (int jj = 0; jj < kChunk; jj++)
    v[jj] = mul(dl, (float) (((qs[jj] >> (2 * j)) & 0x03) - ((hm[jj] >> bit) & 1 ? 0 : 4)));
}

// DSpark's experts: an E8M0 scale e (2^(e - 128), exact at every e: the low ones subnormal), then E2M1 codes as
// IQ4_NL lays them out (value j < 16 byte j's low nibble, 16 + j its high), worth E2M1 doubled {0, 1, 2, 3, 4, 6, 8,
// 12} and their negatives
template <> __device__ inline void decode<kMXFP4>(const uint8_t* b, int k, float* v) {
  const float d = ldexpf(1.0f, (int) b[0] - 128);
  const uint8_t* qs = b + 1 + (k % 2) * kChunk;
  for (int j = 0; j < kChunk; j++) v[j] = mul(d, (float) kMxfp4Values[(qs[j] >> (4 * (k / 2))) & 0x0F]);
}

// NVFP4 (ggml 40): 4 UE4M3 scales (sub-block s: values 16s .. 16s + 15), then 32 bytes - sub-block s's value j in byte
// 4 + 8s + j's low nibble, value j + 8 its high one; ggml's dequantize_row_nvfp4: E2M1 doubled (kMxfp4Values) times
// half the scale, the scale's sign bit not read and the code 0x7F zero (rnd::ue4m3_value). every product exact (an
// E2M1 code's 2 bits by a scale's 4: 6 significant bits). a tensor's own scale is not the block's: applied by the role
// that reads it (one a tensor, or one an expert)
template <> __device__ inline void decode<kNVFP4>(const uint8_t* b, int k, float* v) {
  const float d = mul(rnd::ue4m3_value(b[k / 2]), 0.5f);
  const uint8_t* qs = b + 4 + (k / 2) * kChunk;
  for (int j = 0; j < kChunk; j++) v[j] = mul(d, (float) kMxfp4Values[(qs[j] >> (4 * (k % 2))) & 0x0F]);
}

// unsloth's Engram tables: an E8M0 scale e (2^(e - 127)), then 32 E4M3 codes, value j byte 1 + j (a code 0x7F / 0xFF
// NaN, as torch's float8_e4m3fn); each product exact (4 significant bits, the smallest 2^-136: no rounding)
template <> __device__ inline void decode<kMXFP8>(const uint8_t* b, int k, float* v) {
  const float d = ldexpf(1.0f, (int) b[0] - 127);
  for (int j = 0; j < kChunk; j++) v[j] = mul(d, rnd::e4m3_value(b[1 + k * kChunk + j]));
}

// FP8_128 (id 60): 128 values, 4-byte F32 scale then 128 E4M3FN codes (132 bytes, 4-byte aligned): lossless 1x128
// block-scaled FP8 matching PyTorch float8_e4m3fn * float32 weight_scale_inv
template <> __device__ inline void decode<kFP8_128>(const uint8_t* b, int k, float* v) {
  const float d = __uint_as_float(*(const uint32_t*) b);
  const uint32_t q0 = *(const uint32_t*) (b + 4 + k * kChunk);
  const uint32_t q1 = *(const uint32_t*) (b + 8 + k * kChunk);
  for (int j = 0; j < 4; j++) v[j] = mul(d, rnd::e4m3_value((uint8_t) (q0 >> (8 * j))));
  for (int j = 0; j < 4; j++) v[4 + j] = mul(d, rnd::e4m3_value((uint8_t) (q1 >> (8 * j))));
}

// (d * (2s + 1)) * (grid + delta); d an f16 in the top nibbles of the four scale words, a 3-bit s each 16 values
// IQ2_XS's sums with a grid of 1024 and the signs stored: d, qs (32 index bytes), signs (32), qh (2 high index bits
// for each 8), scales (a nibble for each 16)
template <> __device__ inline void decode<kIQ2_S>(const uint8_t* b, int k, float* v) {
  const int s = (b[74 + k / 4] >> (4 * ((k / 2) % 2))) & 0x0F;
  const float db = mul(mul(f16(ld16(b)), 0.5f + (float) s), 0.25f);
  const uint64_t grid = kIq2sGrid[b[2 + k] | ((b[66 + k / 4] >> (2 * (k % 4))) & 0x03) << 8];
  const uint8_t signs = b[34 + k];
  for (int j = 0; j < kChunk; j++) {
    const float x = mul(db, (float) (uint8_t) (grid >> (8 * j)));
    v[j] = (signs >> j) & 1 ? -x : x;
  }
}
// IQ1_M's grid with one scale and delta for each 32: d, qs (32 low index bytes), qh (a u16 for each 32: 3 high index
// bits for each 8, the scale in bits 12-14, the delta's sign in bit 15)
template <> __device__ inline void decode<kIQ1_S>(const uint8_t* b, int k, float* v) {
  const uint32_t h = ld16(b + 34 + 2 * (k / 4));
  const float dl = mul(f16(ld16(b)), (float) (2 * ((h >> 12) & 0x07) + 1));
  const float delta = h & 0x8000 ? -kIq1Delta : kIq1Delta;
  const uint64_t grid = kIq1sGrid[b[2 + k] | ((h >> (3 * (k % 4))) & 0x07) << 8];
  for (int j = 0; j < kChunk; j++) v[j] = mul(dl, (float) (int8_t) (grid >> (8 * j)) + delta);
}
template <> __device__ inline void decode<kIQ1_M>(const uint8_t* b, int k, float* v) {
  const uint8_t* qs = b;
  const uint8_t* qh = b + 32;
  const uint64_t sc = *(const uint64_t*) (b + 48);  // a block is 56 bytes, every one 8-aligned
  const uint32_t s0 = (uint32_t) sc & 0xFFFF, s1 = (uint32_t) (sc >> 16) & 0xFFFF;
  const uint32_t s2 = (uint32_t) (sc >> 32) & 0xFFFF, s3 = (uint32_t) (sc >> 48);
  const float d = f16((s0 >> 12) | ((s1 >> 8) & 0x00F0) | ((s2 >> 4) & 0x0F00) | (s3 & 0xF000));
  const int s = (int) ((sc >> (16 * (k / 8) + 3 * ((k / 2) % 4))) & 0x07);
  const float dl = mul(d, (float) (2 * s + 1));
  const uint32_t h = (qh[k / 2] >> (4 * (k % 2))) & 0x0F;
  const float delta = h & 0x08 ? -kIq1Delta : kIq1Delta;
  const uint64_t grid = kIq1sGrid[qs[k] | (h & 0x07) << 8];
  for (int j = 0; j < kChunk; j++) v[j] = mul(dl, (float) (int8_t) (grid >> (8 * j)) + delta);
}

// upstream's F8_E4M3: a byte a value, no scale (a code 0x7F / 0xFF NaN, as torch's float8_e4m3fn); exact
template <> __device__ inline void decode<kF8_E4M3>(const uint8_t* b, int k, float* v) {
  for (int j = 0; j < kChunk; j++) v[j] = rnd::e4m3_value(b[k * kChunk + j]);
}

// the top half of an F32; 8 values a chunk like the others
template <> __device__ inline void decode<kBF16>(const uint8_t* b, int k, float* v) {
  for (int j = 0; j < kChunk; j++) v[j] = __uint_as_float(ld16(b + 2 * (k * kChunk + j)) << 16);
}
template <> __device__ inline void decode<kBF16R>(const uint8_t* b, int k, float* v) { decode<kBF16>(b, k, v); }

template <> __device__ inline void decode<kF32>(const uint8_t* b, int k, float* v) {
  for (int j = 0; j < kChunk; j++) v[j] = __uint_as_float(ld32(b + 4 * (k * kChunk + j)));
}

// a chunk as the f16s the matmul's WMMA reads: each value decode<T>'s, rounded to f16 (nearest, ties to even) - the
// same bits by either path below
typedef _Float16 h8 __attribute__((ext_vector_type(8)));
typedef uint32_t u4 __attribute__((ext_vector_type(4)));

// the F32 value first, then f16: the compiler would fuse decode's last product and the rounding into one
// v_fma_mixlo_f16 (a * b + 0, rounded once to f16), which is a value of its own - +0 for a -0, and for Q6_K's 25-bit
// products not round(round(x)). the empty asm keeps them two; not volatile, so the schedule around it stays free
template <Type T>
__device__ inline h8 decode_h(const uint8_t* b, int k) {
  float v[kChunk];
  decode<T>(b, k, v);
  h8 h;
  for (int j = 0; j < kChunk; j++) {
    osmos_keep(v[j]);
    h[j] = (_Float16) v[j];
  }
  return h;
}

// NVFP4 as f16, decode<kNVFP4>'s bits with fewer operations: E2M1's doubled values (0, 1, 2, 3, 4, 6, 8, 12) are
// f16s whose low byte is 0 - a chunk's 8 codes' high bytes from an 8-entry table by permutes, a negative code's sign
// or'd (but a zero's: the table's -0 code is +0), then the halves times the scale as f16 pairs. every product is exact
// in f16 (6 significant bits; |x| 2^-10 .. 2688) as decode's is in F32, so the same value rounded once: its bits
constexpr uint32_t kNvfp4HiLo = 0x42403C00u, kNvfp4HiHi = 0x4A484644u;  // 0, 1, 2, 3 | 4, 6, 8, 12: f16 high bytes
__device__ inline uint32_t nvfp4_high_bytes(uint32_t codes) {  // 4 bytes' low nibbles as their values' f16 high bytes
  const uint32_t mag = codes & 0x07070707u, nonzero = (mag + 0x7F7F7F7Fu) & 0x80808080u;
  return osmos_perm(kNvfp4HiHi, kNvfp4HiLo, mag) | ((codes & 0x08080808u) << 4 & nonzero);
}
// a chunk's raw words (its 16 values' scale byte, the two words of their 8 code bytes) and their decode apart: the
// loads where the caller has them (mm's one-tile NVFP4: a block's words whole) - decode_h is the two in turn
struct Nvfp4Raw {
  uint32_t s, q0, q1;
  int k;
};
__device__ inline h8 nvfp4_h(const Nvfp4Raw& r) {
  typedef _Float16 h2v __attribute__((ext_vector_type(2)));
  const _Float16 d = (_Float16) mul(rnd::ue4m3_value((uint8_t) r.s), 0.5f);  // exact: a 4-bit scale's half
  const h2v dd = {d, d};
  const uint32_t sh = 4 * (r.k % 2);
  u4 out;
  for (int w = 0; w < 2; w++) {
    const uint32_t hb = nvfp4_high_bytes((w ? r.q1 : r.q0) >> sh);
    const uint32_t p01 = osmos_perm(0, hb, 0x010C000Cu), p23 = osmos_perm(0, hb, 0x030C020Cu);  // (0, hb_i) halves
    out[2 * w] = __builtin_bit_cast(uint32_t, __builtin_bit_cast(h2v, p01) * dd);
    out[2 * w + 1] = __builtin_bit_cast(uint32_t, __builtin_bit_cast(h2v, p23) * dd);
  }
  return __builtin_bit_cast(h8, out);
}
template <> __device__ inline h8 decode_h<kNVFP4>(const uint8_t* b, int k) {
  const uint8_t* qs = b + 4 + (k / 2) * kChunk;
  return nvfp4_h(Nvfp4Raw{b[k / 2], ld32(qs), ld32(qs + 4), k});
}

// MXFP8 as f16, decode<kMXFP8>'s bits with fewer operations: an E4M3 code's 7 low bits shifted 7 into an f16 (its
// sign at 15) are its value times 2^-8 exactly, a subnormal code an f16 subnormal; times the block's scale as an f16,
// 2^(e - 119), one product rounded once - decode's exact F32 product rounded to f16, the same bits. a chunk with a
// NaN code (0x7F, 0xFF), or a scale not a normal f16 (e outside 105 .. 134), the generic's
template <> __device__ inline h8 decode_h<kMXFP8>(const uint8_t* b, int k) {
  const uint8_t* qs = b + 1 + k * kChunk;
  const uint32_t q0 = ld32_u(qs), q1 = ld32_u(qs + 4), e = b[0];
  const uint32_t nan = (((q0 & 0x7F7F7F7Fu) + 0x01010101u) | ((q1 & 0x7F7F7F7Fu) + 0x01010101u)) & 0x80808080u;
  if (nan || e < 105 || e > 134) {
    float v[kChunk];
    decode<kMXFP8>(b, k, v);
    h8 h;
    for (int j = 0; j < kChunk; j++) {
      osmos_keep(v[j]);
      h[j] = (_Float16) v[j];
    }
    return h;
  }
  typedef _Float16 h2v __attribute__((ext_vector_type(2)));
  const _Float16 d = __builtin_bit_cast(_Float16, (uint16_t) ((e - 104) << 10));
  const h2v dd = {d, d};
  u4 out;
  for (int w = 0; w < 2; w++) {
    const uint32_t q = w ? q1 : q0;
    for (int p = 0; p < 2; p++) {
      const uint32_t u = osmos_perm(0, q, p ? 0x0C030C02u : 0x0C010C00u);  // two codes, each its lane's low byte
      const uint32_t h = ((u << 8) & 0x80008000u) | ((u << 7) & 0x3F803F80u);
      out[2 * w + p] = __builtin_bit_cast(uint32_t, __builtin_bit_cast(h2v, h) * dd);
    }
  }
  return __builtin_bit_cast(h8, out);
}

// FP8_128 as f16, decode<kFP8_128>'s bits with branchless E4M3 -> f16*2^-8 -> F32 conversion: every finite E4M3 code
// (normal or subnormal) shifted 7 into an f16 is exact value * 2^-8; multiplying by d * 2^8 (exponent + 8, exact for
// normal d with exponent in [-111, +111]) produces the exact F32 product d * e4m3_value(c) bit-for-bit, then rounds
// once to f16. NaN codes (0x7F, 0xFF) or extreme/subnormal/Inf/NaN scales fall back to generic decode<kFP8_128>
__device__ inline h8 fp8_128_chunk_h(const uint8_t* b, int k, uint32_t du, uint32_t exp_d, float d256) {
  const uint32_t q0 = *(const uint32_t*) (b + 4 + k * kChunk);
  const uint32_t q1 = *(const uint32_t*) (b + 8 + k * kChunk);
  const uint32_t nan = (((q0 & 0x7F7F7F7Fu) + 0x01010101u) | ((q1 & 0x7F7F7F7Fu) + 0x01010101u)) & 0x80808080u;
  if (nan || exp_d < 16u || exp_d > 238u) {
    float v[kChunk];
    decode<kFP8_128>(b, k, v);
    h8 h;
    for (int j = 0; j < kChunk; j++) {
      osmos_keep(v[j]);
      h[j] = (_Float16) v[j];
    }
    return h;
  }
  (void) du;
  h8 out;
#pragma unroll
  for (int w = 0; w < 2; w++) {
    const uint32_t q = w ? q1 : q0;
#pragma unroll
    for (int p = 0; p < 2; p++) {
      const uint32_t u = osmos_perm(0, q, p ? 0x0C030C02u : 0x0C010C00u);
      const uint32_t hp = ((u << 8) & 0x80008000u) | ((u << 7) & 0x3F803F80u);
      float x0 = mul(d256, __half2float(__ushort_as_half((unsigned short) (hp & 0xFFFFu))));
      float x1 = mul(d256, __half2float(__ushort_as_half((unsigned short) (hp >> 16))));
      osmos_keep(x0);
      osmos_keep(x1);
      out[4 * w + 2 * p] = (_Float16) x0;
      out[4 * w + 2 * p + 1] = (_Float16) x1;
    }
  }
  return out;
}

template <> __device__ inline h8 decode_h<kFP8_128>(const uint8_t* b, int k) {
  const uint32_t du = *(const uint32_t*) b;
  const uint32_t exp_d = (du >> 23) & 0xFFu;
  return fp8_128_chunk_h(b, k, du, exp_d, __uint_as_float(du + (8u << 23)));
}

// Q8_0 as f16, decode<kQ8_0>'s bits with packed f16 dequant (0-ULP exact across all 2^24 (f16, int8) pairs)
template <> __device__ inline h8 decode_h<kQ8_0>(const uint8_t* b, int k) {
  const uint32_t d2 = osmos_f16_splat((uint16_t) ld16(b));
  uint64_t q;
  __builtin_memcpy(&q, b + 2 + k * kChunk, sizeof q);
  u4 out;
  uint32_t lo0, hi0, lo1, hi1;
  osmos_q8_dequant4_u32((uint32_t) q, d2, lo0, hi0);
  osmos_q8_dequant4_u32((uint32_t) (q >> 32), d2, lo1, hi1);
  out[0] = lo0, out[1] = hi0, out[2] = lo1, out[3] = hi1;
  return __builtin_bit_cast(h8, out);
}

// BF16 as f16, decode<kBF16>'s bits with one 128-bit coalesced vector load instead of 8 scalar 16-bit loads
template <> __device__ inline h8 decode_h<kBF16>(const uint8_t* b, int k) {
  const uint4 w = *(const uint4*) (b + 16 * k);
  const uint32_t u[4] = {w.x, w.y, w.z, w.w};
  h8 h;
#pragma unroll
  for (int i = 0; i < 4; i++) {
    float f0 = __uint_as_float((u[i] & 0xFFFFu) << 16);
    float f1 = __uint_as_float(u[i] & 0xFFFF0000u);
    osmos_keep(f0);
    osmos_keep(f1);
    h[2 * i] = (_Float16) f0;
    h[2 * i + 1] = (_Float16) f1;
  }
  return h;
}
template <> __device__ inline h8 decode_h<kBF16R>(const uint8_t* b, int k) { return decode_h<kBF16>(b, k); }

// Q5_K as f16, decode<kQ5_K>'s bits with fewer operations: (d sc) q exact in F32 (11-bit f16 x 6-bit scale x 5-bit
// code = 22 bits <= 24), so one fma rounds identically to mul + fsub; branchless scale unpack matching decode_h<kQ4_K>
template <> __device__ inline h8 decode_h<kQ5_K>(const uint8_t* b, int k) {
  const int g = k / 4, l0 = (k % 4) * kChunk, h = 8 * (g % 4);
  const uint32_t dd = *(const uint32_t*) b;
  const uint32_t a0 = *(const uint32_t*) (b + 4) >> h, a1 = *(const uint32_t*) (b + 8) >> h,
                 a2 = *(const uint32_t*) (b + 12) >> h;
  const uint32_t s = g < 4 ? a0 & 0x3F : (a2 & 0x0F) | ((a0 >> 2) & 0x30);
  const uint32_t m = g < 4 ? a1 & 0x3F : ((a2 >> 4) & 0x0F) | ((a1 >> 2) & 0x30);
  const float d = mul(f16(dd & 0xFFFF), (float) s), ndm = -mul(f16(dd >> 16), (float) m);
  const uint64_t qh = *(const uint64_t*) (b + 16 + l0);
  const uint64_t qs = *(const uint64_t*) (b + 48 + (g / 2) * 32 + l0);
  const uint32_t sh = 4 * (g % 2);
  const uint32_t q[2] = {(((uint32_t) qs >> sh) & 0x0F0F0F0Fu) | ((((uint32_t) qh >> g) & 0x01010101u) << 4),
                         (((uint32_t) (qs >> 32) >> sh) & 0x0F0F0F0Fu) | ((((uint32_t) (qh >> 32) >> g) & 0x01010101u) << 4)};
  h8 r;
  for (int j = 0; j < kChunk; j++) {
    float v = __fmaf_rn(d, (float) ((q[j / 4] >> (8 * (j % 4))) & 0xFF), ndm);
    osmos_keep(v);  // decode_h's: F32, then f16 - not one fused v_fma_mixlo_f16
    r[j] = (_Float16) v;
  }
  return r;
}

// Q4_K as f16, decode<kQ4_K>'s bits with fewer operations: (d sc) q exact in F32 (an f16's 11 bits times a 6-bit
// scale times a 4-bit code: 21 bits), so one fma rounds as the product then the difference did; a chunk's 8 codes
// masked 4 at a time (each a byte, converted as one); the 6-bit scales from 3 words shifted by the group's byte
template <> __device__ inline h8 decode_h<kQ4_K>(const uint8_t* b, int k) {
  const int g = k / 4, l0 = (k % 4) * kChunk, h = 8 * (g % 4);
  const uint32_t dd = *(const uint32_t*) b;
  const uint32_t a0 = *(const uint32_t*) (b + 4) >> h, a1 = *(const uint32_t*) (b + 8) >> h,
                 a2 = *(const uint32_t*) (b + 12) >> h;
  const uint32_t s = g < 4 ? a0 & 0x3F : (a2 & 0x0F) | ((a0 >> 2) & 0x30);
  const uint32_t m = g < 4 ? a1 & 0x3F : ((a2 >> 4) & 0x0F) | ((a1 >> 2) & 0x30);
  const float d = mul(f16(dd & 0xFFFF), (float) s), ndm = -mul(f16(dd >> 16), (float) m);
  const uint64_t qs = *(const uint64_t*) (b + 16 + (g / 2) * 32 + l0);
  const uint32_t sh = 4 * (g % 2);
  const uint32_t q[2] = {((uint32_t) qs >> sh) & 0x0F0F0F0Fu, ((uint32_t) (qs >> 32) >> sh) & 0x0F0F0F0Fu};
  h8 r;
  for (int j = 0; j < kChunk; j++) {
    float v = __fmaf_rn(d, (float) ((q[j / 4] >> (8 * (j % 4))) & 0xFF), ndm);
    osmos_keep(v);  // decode_h's: F32, then f16 - not one fused v_fma_mixlo_f16
    r[j] = (_Float16) v;
  }
  return r;
}

// IQ4_NL's 16 values (kIq4nlValues) as 4 words of bytes: v_perm_b32 picks 4 at once (a code's low 3 bits the byte of
// a pair of words, its fourth bit which pair) - the same int8s, so the same products
constexpr int8_t kIq4nlList[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
constexpr uint32_t iq4nl_word(int w) {
  return (uint32_t) (uint8_t) kIq4nlList[4 * w] | (uint32_t) (uint8_t) kIq4nlList[4 * w + 1] << 8 |
         (uint32_t) (uint8_t) kIq4nlList[4 * w + 2] << 16 | (uint32_t) (uint8_t) kIq4nlList[4 * w + 3] << 24;
}
__device__ inline uint32_t iq4nl_bytes(uint32_t n) {  // n: 4 codes 0 .. 15, a byte each
  const uint32_t sel = n & 0x07070707u, hi = ((n >> 3) & 0x01010101u) * 0xFFu;
  const uint32_t lo8 = osmos_perm(iq4nl_word(1), iq4nl_word(0), sel);
  const uint32_t hi8 = osmos_perm(iq4nl_word(3), iq4nl_word(2), sel);
  return (lo8 & ~hi) | (hi8 & hi);
}
// 8 values d * a signed byte each (2 words of them), as decode_h rounds them: the product, then f16
__device__ inline h8 scaled_bytes_h(uint32_t w0, uint32_t w1, float d) {
  h8 h;
  for (int j = 0; j < kChunk; j++) {
    float x = mul(d, (float) (int8_t) (((j < 4 ? w0 : w1) >> (8 * (j % 4))) & 0xFF));
    osmos_keep(x);
    h[j] = (_Float16) x;
  }
  return h;
}

template <> __device__ inline h8 decode_h<kIQ4_NL>(const uint8_t* b, int k) {
  const float d = f16(ld16(b));
  const uint8_t* qs = b + 2 + (k % 2) * kChunk;
  const uint32_t sh = 4 * (k / 2);
  return scaled_bytes_h(iq4nl_bytes((ld32(qs) >> sh) & 0x0F0F0F0Fu), iq4nl_bytes((ld32(qs + 4) >> sh) & 0x0F0F0F0Fu), d);
}

template <> __device__ inline h8 decode_h<kIQ4_XS>(const uint8_t* b, int k) {
  const int g = k / 4, j0 = (k % 4) * kChunk;
  const int ls = ((b[4 + g / 2] >> (4 * (g % 2))) & 0x0F) | ((ld16(b + 2) >> (2 * g)) & 0x03) << 4;
  const float dl = mul(f16(ld16(b)), (float) (ls - 32));
  const uint64_t q = *(const uint64_t*) (b + 8 + 16 * g + j0 % 16);
  const uint32_t sh = 4 * (j0 / 16);
  return scaled_bytes_h(iq4nl_bytes(((uint32_t) q >> sh) & 0x0F0F0F0Fu), iq4nl_bytes(((uint32_t) (q >> 32) >> sh) & 0x0F0F0F0Fu), dl);
}

// kKsigns' 128 patterns as f16 sign bits: pattern i's value j negative - bit 15 of half j. kKsigns[i] is i with an
// eighth bit that makes its ones even (built here from that rule)
struct SignMasks {
  uint32_t m[128][kChunk / 2];
};
constexpr SignMasks make_sign_masks() {
  SignMasks t{};
  for (int i = 0; i < 128; i++) {
    int ones = 0;
    for (int b = 0; b < 7; b++) ones += (i >> b) & 1;
    const int s = i | (ones & 1) << 7;
    for (int p = 0; p < kChunk / 2; p++)
      t.m[i][p] = (uint32_t) ((s >> (2 * p)) & 1) << 15 | (uint32_t) ((s >> (2 * p + 1)) & 1) << 31;
  }
  return t;
}
static __constant__ SignMasks kSignMasks = make_sign_masks();

// IQ2's values as f16: each |value| rounded (db * grid, exact in F32, then to f16), its sign then one xor a pair -
// rounding to nearest is symmetric, so round(-x) = -round(x): decode<T>'s bits, and per value a compare and a select
// fewer
// the magnitude |db| grid rounded (never -0: the fused product and rounding the same bits), then the sign - db's
// and the pattern's - one xor: a -0 scale's values -0 as gguf-py's (a product fused with its rounding gives +0), with
// no barrier between them
__device__ inline h8 iq2_h(uint64_t grid, float db, uint32_t pattern) {
  h8 h;
  const float a = __builtin_fabsf(db);
  for (int j = 0; j < kChunk; j++) h[j] = (_Float16) mul(a, (float) (uint8_t) (grid >> (8 * j)));
  const uint32_t ds = __float_as_uint(db) >> 31 ? 0x80008000u : 0u;
  const u4 m = *(const u4*) kSignMasks.m[pattern] ^ (u4){ds, ds, ds, ds};
  return __builtin_bit_cast(h8, __builtin_bit_cast(u4, h) ^ m);
}

// any 8 sign bits as f16 sign masks: byte i's bit j negative - bit 15 of half j (IQ2_S's explicit signs)
struct SignMasks8 {
  uint32_t m[256][kChunk / 2];
};
constexpr SignMasks8 make_sign_masks8() {
  SignMasks8 t{};
  for (int i = 0; i < 256; i++)
    for (int p = 0; p < kChunk / 2; p++)
      t.m[i][p] = (uint32_t) ((i >> (2 * p)) & 1) << 15 | (uint32_t) ((i >> (2 * p + 1)) & 1) << 31;
  return t;
}
static __constant__ SignMasks8 kSignMasks8 = make_sign_masks8();

// the grid's |values| a chunk rounded to f16, then the signs (db's and the chunk's) one xor a pair (iq2_h's, any mask):
// a = |db| >= +0 so a * grid never produces -0, allowing fused v_fma_mixlo_f16 / v_fma_mixhi_f16 with 0-ULP exact bits
__device__ inline h8 grid_h_abs(uint32_t g0, uint32_t g1, float a, uint32_t ds, const uint32_t* mask) {
  h8 h;
  #pragma unroll
  for (int j = 0; j < 4; j++) h[j] = (_Float16) mul(a, (float) ((g0 >> (8 * j)) & 0xFFu));
  #pragma unroll
  for (int j = 0; j < 4; j++) h[4 + j] = (_Float16) mul(a, (float) ((g1 >> (8 * j)) & 0xFFu));
  const u4 m = *(const u4*) mask ^ (u4){ds, ds, ds, ds};
  return __builtin_bit_cast(h8, __builtin_bit_cast(u4, h) ^ m);
}

__device__ inline h8 grid_h(uint64_t grid, float db, const uint32_t* mask) {
  const float a = __builtin_fabsf(db);
  const uint32_t ds = __float_as_uint(db) >> 31 ? 0x80008000u : 0u;
  return grid_h_abs((uint32_t) grid, (uint32_t) (grid >> 32), a, ds, mask);
}

// Qwen3.8's IQ3_XXS and IQ2_S as f16 the same way: decode<T>'s bits (a sign's rounding symmetric), the selects gone
template <> __device__ inline h8 decode_h<kIQ3_XXS>(const uint8_t* b, int k) {
  const uint8_t* q = b + 2 + (k / 4) * 8 + (k % 4) * 2;
  const uint32_t aux = ld32(b + 2 + 64 + (k / 4) * 4);
  const float db = mul(mul(f16(ld16(b)), 0.5f + (float) (aux >> 28)), 0.5f);
  const uint64_t grid = (uint64_t) kIq3xxsGrid[q[0]] | (uint64_t) kIq3xxsGrid[q[1]] << 32;
  return grid_h(grid, db, kSignMasks.m[(aux >> (7 * (k % 4))) & 0x7F]);
}

template <> __device__ inline h8 decode_h<kIQ3_S>(const uint8_t* b, int k) {
  const float db = mul(f16(ld16(b)), (float) iq3s_s21(b, k / 4));
  return grid_h(iq3s_grid(b, k), db, kSignMasks8.m[b[kIq3sSigns + k]]);
}

template <> __device__ inline h8 decode_h<kIQ2_S>(const uint8_t* b, int k) {
  const int s = (b[74 + k / 4] >> (4 * ((k / 2) % 2))) & 0x0F;
  const float db = mul(mul(f16(ld16(b)), 0.5f + (float) s), 0.25f);
  const uint64_t grid = kIq2sGrid[b[2 + k] | ((b[66 + k / 4] >> (2 * (k % 4))) & 0x03) << 8];
  return grid_h(grid, db, kSignMasks8.m[b[34 + k]]);
}

// N chunks k .. k + N - 1 of one block as f16 (decode_h's each): one at a time, but Q4_K's group's scales once
// (N chunks of one 32-value group: k a multiple of N, k % 4 + N <= 4)
template <Type T, int N>
__device__ inline void decode_hn(const uint8_t* b, int k, h8* out) {
  if constexpr (T == kQ5_K && N > 1) {
    static_assert(N == 2 || N == 4, "a run within one group");
    const int g = k / 4, l0 = (k % 4) * kChunk, h = 8 * (g % 4);
    const uint32_t dd = *(const uint32_t*) b;
    const uint32_t a0 = *(const uint32_t*) (b + 4) >> h, a1 = *(const uint32_t*) (b + 8) >> h,
                   a2 = *(const uint32_t*) (b + 12) >> h;
    const uint32_t s = g < 4 ? a0 & 0x3F : (a2 & 0x0F) | ((a0 >> 2) & 0x30);
    const uint32_t m = g < 4 ? a1 & 0x3F : ((a2 >> 4) & 0x0F) | ((a1 >> 2) & 0x30);
    const float d = mul(f16(dd & 0xFFFF), (float) s), ndm = -mul(f16(dd >> 16), (float) m);
    const uint32_t sh = 4 * (g % 2);
    uint32_t q[2 * N];
    #pragma unroll
    for (int i = 0; i < N / 2; i++) {
      const uint4 w = *(const uint4*) (b + 48 + (g / 2) * 32 + l0 + 16 * i);
      const uint4 hb = *(const uint4*) (b + 16 + l0 + 16 * i);
      q[4 * i + 0] = ((w.x >> sh) & 0x0F0F0F0Fu) | (((hb.x >> g) & 0x01010101u) << 4);
      q[4 * i + 1] = ((w.y >> sh) & 0x0F0F0F0Fu) | (((hb.y >> g) & 0x01010101u) << 4);
      q[4 * i + 2] = ((w.z >> sh) & 0x0F0F0F0Fu) | (((hb.z >> g) & 0x01010101u) << 4);
      q[4 * i + 3] = ((w.w >> sh) & 0x0F0F0F0Fu) | (((hb.w >> g) & 0x01010101u) << 4);
    }
    #pragma unroll
    for (int i = 0; i < N; i++)
      #pragma unroll
      for (int j = 0; j < kChunk; j++) {
        float v = __fmaf_rn(d, (float) ((q[2 * i + j / 4] >> (8 * (j % 4))) & 0xFF), ndm);
        osmos_keep(v);  // decode_h's: F32, then f16
        out[i][j] = (_Float16) v;
      }
  } else if constexpr (T == kQ4_K && N > 1) {
    static_assert(N == 2 || N == 4, "a run within one group");
    const int g = k / 4, l0 = (k % 4) * kChunk, h = 8 * (g % 4);
    const uint32_t dd = *(const uint32_t*) b;
    const uint32_t a0 = *(const uint32_t*) (b + 4) >> h, a1 = *(const uint32_t*) (b + 8) >> h,
                   a2 = *(const uint32_t*) (b + 12) >> h;
    const uint32_t s = g < 4 ? a0 & 0x3F : (a2 & 0x0F) | ((a0 >> 2) & 0x30);
    const uint32_t m = g < 4 ? a1 & 0x3F : ((a2 >> 4) & 0x0F) | ((a1 >> 2) & 0x30);
    const float d = mul(f16(dd & 0xFFFF), (float) s), ndm = -mul(f16(dd >> 16), (float) m);
    const uint32_t sh = 4 * (g % 2);
    uint32_t q[2 * N];
    #pragma unroll
    for (int i = 0; i < N / 2; i++) {
      const uint4 w = *(const uint4*) (b + 16 + (g / 2) * 32 + l0 + 16 * i);
      q[4 * i] = (w.x >> sh) & 0x0F0F0F0Fu, q[4 * i + 1] = (w.y >> sh) & 0x0F0F0F0Fu;
      q[4 * i + 2] = (w.z >> sh) & 0x0F0F0F0Fu, q[4 * i + 3] = (w.w >> sh) & 0x0F0F0F0Fu;
    }
    #pragma unroll
    for (int i = 0; i < N; i++)
      #pragma unroll
      for (int j = 0; j < kChunk; j++) {
        float v = __fmaf_rn(d, (float) ((q[2 * i + j / 4] >> (8 * (j % 4))) & 0xFF), ndm);
        osmos_keep(v);  // decode_h's: F32, then f16
        out[i][j] = (_Float16) v;
      }
  } else if constexpr (T == kIQ3_XXS && N > 1) {  // a group's scale word and its block's d once
    static_assert(N == 2 || N == 4, "a run within one group");
    const uint32_t aux = ld32(b + 2 + 64 + (k / 4) * 4);
    const float db = mul(mul(f16(ld16(b)), 0.5f + (float) (aux >> 28)), 0.5f);
    const float a = __builtin_fabsf(db);
    const uint32_t ds = __float_as_uint(db) >> 31 ? 0x80008000u : 0u;
    const uint8_t* q = b + 2 + (k / 4) * 8 + (k % 4) * 2;
    uint32_t qw[N / 2];
    #pragma unroll
    for (int i = 0; i < N / 2; i++) qw[i] = ld32(q + 4 * i);
    #pragma unroll
    for (int i = 0; i < N; i++) {
      const uint32_t w = qw[i / 2] >> (16 * (i % 2));
      out[i] = grid_h_abs(kIq3xxsGrid[w & 0xFFu], kIq3xxsGrid[(w >> 8) & 0xFFu], a, ds,
                          kSignMasks.m[(aux >> (7 * ((k + i) % 4))) & 0x7F]);
    }
  } else if constexpr (T == kIQ3_S && N > 1) {  // the group's scale, high bits, indices, and signs once
    static_assert(N == 2 || N == 4, "a run within one group");
    const float db = mul(f16(ld16(b)), (float) iq3s_s21(b, k / 4));
    const float a = __builtin_fabsf(db);
    const uint32_t ds = __float_as_uint(db) >> 31 ? 0x80008000u : 0u;
    const uint32_t qh = b[kIq3sQh + k / 4] >> (2 * (k % 4));
    const uint8_t* q = b + kIq3sQs + 2 * k;
    uint32_t qw[N / 2];
    #pragma unroll
    for (int i = 0; i < N / 2; i++) qw[i] = ld32(q + 4 * i);
    const uint32_t sg = N == 4 ? ld32(b + kIq3sSigns + k) : ld16(b + kIq3sSigns + k);
    #pragma unroll
    for (int i = 0; i < N; i++) {
      const uint32_t w = qw[i / 2] >> (16 * (i % 2));
      const uint32_t h = qh >> (2 * i);
      out[i] = grid_h_abs(kIq3sGrid[(w & 0xFFu) | (h & 1u) << 8], kIq3sGrid[((w >> 8) & 0xFFu) | (h & 2u) << 7], a, ds,
                          kSignMasks8.m[(sg >> (8 * i)) & 0xFFu]);
    }
  } else if constexpr (T == kIQ2_S && N > 1) {  // the group's d, scales, high bits, indices, and signs once
    static_assert(N == 2 || N == 4, "a run within one group");
    const float d = f16(ld16(b));
    const uint32_t sc = b[74 + k / 4];
    const uint32_t ds = __float_as_uint(d) >> 31 ? 0x80008000u : 0u;
    const uint32_t qh = b[66 + k / 4] >> (2 * (k % 4));
    const uint32_t qs = N == 4 ? ld32(b + 2 + k) : ld16(b + 2 + k);
    const uint32_t sg = N == 4 ? ld32(b + 34 + k) : ld16(b + 34 + k);
    const float a0 = __builtin_fabsf(mul(mul(d, 0.5f + (float) ((sc >> (4 * ((k / 2) % 2))) & 0x0F)), 0.25f));
    const float a1 = N == 4 ? __builtin_fabsf(mul(mul(d, 0.5f + (float) (sc >> 4)), 0.25f)) : a0;
    #pragma unroll
    for (int i = 0; i < N; i++) {
      const uint64_t grid = kIq2sGrid[((qs >> (8 * i)) & 0xFFu) | ((qh >> (2 * i)) & 0x03u) << 8];
      out[i] = grid_h_abs((uint32_t) grid, (uint32_t) (grid >> 32), i < 2 ? a0 : a1, ds,
                          kSignMasks8.m[(sg >> (8 * i)) & 0xFFu]);
    }
  } else if constexpr (T == kIQ2_XXS && N > 1) {  // a group's d, aux word, and index bytes once
    static_assert(N == 2 || N == 4, "a run within one group");
    const uint8_t* q = b + 2 + (k / 4) * 8;
    const uint32_t qw = ld32(q), aux = ld32(q + 4);
    const float db = mul(mul(f16(ld16(b)), 0.5f + (float) (aux >> 28)), 0.25f);
    const float a = __builtin_fabsf(db);
    const uint32_t ds = __float_as_uint(db) >> 31 ? 0x80008000u : 0u;
    #pragma unroll
    for (int i = 0; i < N; i++) {
      const uint64_t grid = kIq2xxsGrid[(qw >> (8 * ((k + i) % 4))) & 0xFFu];
      out[i] = grid_h_abs((uint32_t) grid, (uint32_t) (grid >> 32), a, ds,
                          kSignMasks.m[(aux >> (7 * ((k + i) % 4))) & 0x7F]);
    }
  } else if constexpr (T == kIQ2_XS && N > 1) {  // the group's d, scales, and index words once
    static_assert(N == 2 || N == 4, "a run within one group");
    const float d = f16(ld16(b));
    const uint32_t sc = b[66 + k / 4];
    const uint32_t ds = __float_as_uint(d) >> 31 ? 0x80008000u : 0u;
    const float a0 = __builtin_fabsf(mul(mul(d, 0.5f + (float) ((sc >> (4 * ((k / 2) % 2))) & 0x0F)), 0.25f));
    const float a1 = N == 4 ? __builtin_fabsf(mul(mul(d, 0.5f + (float) (sc >> 4)), 0.25f)) : a0;
    uint32_t qw[N / 2];
    #pragma unroll
    for (int i = 0; i < N / 2; i++) qw[i] = ld32(b + 2 + 2 * k + 4 * i);
    #pragma unroll
    for (int i = 0; i < N; i++) {
      const uint32_t q = (qw[i / 2] >> (16 * (i % 2))) & 0xFFFFu;
      const uint64_t grid = kIq2xsGrid[q & 511];
      out[i] = grid_h_abs((uint32_t) grid, (uint32_t) (grid >> 32), i < 2 ? a0 : a1, ds, kSignMasks.m[q >> 9]);
    }
  } else if constexpr (T == kIQ4_NL && N > 1) {  // the block's d and its 16 code bytes once
    static_assert(N == 2 || N == 4, "a run within one block");
    const float d = f16(ld16(b));
    uint32_t w[4];
    #pragma unroll
    for (int i = 0; i < 4; i++) w[i] = ld32(b + 2 + 4 * i);
#pragma unroll
    for (int i = 0; i < N; i++) {  // k even: chunk k + i's bytes w[2 (i % 2)] on, its nibble (k + i) / 2's
      const uint32_t sh = 4 * (uint32_t) ((k + i) / 2);
      out[i] = scaled_bytes_h(iq4nl_bytes((w[2 * (i % 2)] >> sh) & 0x0F0F0F0Fu),
                              iq4nl_bytes((w[2 * (i % 2) + 1] >> sh) & 0x0F0F0F0Fu), d);
    }
  } else if constexpr (T == kIQ4_XS && N > 1) {  // the group's scale and its 16 code bytes once
    static_assert(N == 2 || N == 4, "a run within one group");
    const int g = k / 4;
    const int ls = ((b[4 + g / 2] >> (4 * (g % 2))) & 0x0F) | ((ld16(b + 2) >> (2 * g)) & 0x03) << 4;
    const float dl = mul(f16(ld16(b)), (float) (ls - 32));
    // two 8-byte loads: a block is 136 bytes, so its codes are 8-byte aligned, a 16-byte load every other block not
    const uint2 lo = *(const uint2*) (b + 8 + 16 * g), hi = *(const uint2*) (b + 16 + 16 * g);
    const uint32_t w[4] = {lo.x, lo.y, hi.x, hi.y};
#pragma unroll
    for (int i = 0; i < N; i++) {  // k even: chunk k + i's bytes w[2 (i % 2)] on, its nibble ((k + i) % 4) / 2's
      const uint32_t sh = 4 * (uint32_t) (((k + i) % 4) / 2);
      out[i] = scaled_bytes_h(iq4nl_bytes((w[2 * (i % 2)] >> sh) & 0x0F0F0F0Fu),
                              iq4nl_bytes((w[2 * (i % 2) + 1] >> sh) & 0x0F0F0F0Fu), dl);
    }
  } else if constexpr (T == kFP8_128 && N > 1) {  // a 128-value block's F32 scale loaded once for N chunks
    static_assert(N == 2 || N == 4, "a run within one block");
    const uint32_t du = *(const uint32_t*) b;
    const uint32_t exp_d = (du >> 23) & 0xFFu;
    const float d256 = __uint_as_float(du + (8u << 23));
#pragma unroll
    for (int i = 0; i < N; i++) out[i] = fp8_128_chunk_h(b, k + i, du, exp_d, d256);
  } else if constexpr (T == kQ8_0 && N > 1) {  // a 32-value block's f16 scale loaded once for N chunks
    static_assert(N == 2 || N == 4, "a run within one block");
    const uint32_t d2 = osmos_f16_splat((uint16_t) ld16(b));
    uint32_t qw[2 * N];
    __builtin_memcpy(qw, b + 2 + k * kChunk, sizeof qw);
#pragma unroll
    for (int i = 0; i < N; i++) {
      u4 o;
      uint32_t lo0, hi0, lo1, hi1;
      osmos_q8_dequant4_u32(qw[2 * i], d2, lo0, hi0);
      osmos_q8_dequant4_u32(qw[2 * i + 1], d2, lo1, hi1);
      o[0] = lo0, o[1] = hi0, o[2] = lo1, o[3] = hi1;
      out[i] = __builtin_bit_cast(h8, o);
    }
  } else {
    #pragma unroll
    for (int i = 0; i < N; i++) out[i] = decode_h<T>(b, k + i);
  }
}


// IQ1's values as f16: a value is dl (g + delta), g of {-1, 0, 1}, so a chunk holds three values alone - each the
// exact F32 product (g + delta: k/8, 4 bits; dl: an f16 times an odd 1..15, 15 bits) rounded once, as decode<T> rounds
// it. the three made once, then each value's f16 bits copied by byte permutes: a grid byte c (0x00, 0x01, 0xFF) gives
// its half's byte offset (c << 1) & 6 - 0: g 0 (s1's low half), 2: g 1 (s1's high), 6: g -1 (s0's high) - a pair's
// selector one permute and an or, its halves a second permute. decode<T>'s bits, fewer VALU a value. IQ1_M the same
// math, but no model here holds it (no reference to check): it keeps the generic path until one is checked
struct Iq1Halves {
  uint32_t s0, s1;  // the permutes' sources: s0 = hm << 16, s1 = hz | hp << 16
};
__device__ inline Iq1Halves iq1_halves(float dl, float delta) {
  float z = mul(dl, 0.0f + delta), p = mul(dl, 1.0f + delta), m = mul(dl, -1.0f + delta);
  osmos_keep3(z, p, m);  // decode_h's: each product, then f16 - not a fused v_fma_mixlo_f16
  const _Float16 hz = (_Float16) z, hp = (_Float16) p, hm = (_Float16) m;
  return {(uint32_t) __builtin_bit_cast(uint16_t, hm) << 16,
          (uint32_t) __builtin_bit_cast(uint16_t, hz) | (uint32_t) __builtin_bit_cast(uint16_t, hp) << 16};
}
// a chunk's 8 f16s picked from the halves by permutes: each grid byte's value index as a byte offset 0, 2, 4 (IQ1's
// grid bytes hold it in bits 0-1: << 1; IQ2's magnitude byte 8 / 25 / 43 in bits 4-5 after its sign: >> 3)
template <bool IQ1> __device__ inline u4 grid_pick(uint64_t grid, Iq1Halves v) {
  u4 out;
  for (int w = 0; w < 2; w++) {
    const uint32_t g = (uint32_t) (grid >> (32 * w));
    const uint32_t base = (IQ1 ? g << 1 : g >> 3) & 0x06060606u; /* the 4 values' byte offsets */
    /* a pair's selector: its two offsets each twice (bytes 0, 0, 1, 1 of base), the high byte of each half +1 */
    const uint32_t sel0 = osmos_perm(0, base, 0x01010000u) | 0x01000100u;
    const uint32_t sel1 = osmos_perm(0, base, 0x03030202u) | 0x01000100u;
    out[2 * w] = osmos_perm(v.s0, v.s1, sel0), out[2 * w + 1] = osmos_perm(v.s0, v.s1, sel1);
  }
  return out;
}
__device__ inline h8 iq1_pick(uint64_t grid, Iq1Halves v) { return __builtin_bit_cast(h8, grid_pick<true>(grid, v)); }
__device__ inline h8 iq1_h(uint64_t grid, float dl, float delta) { return iq1_pick(grid, iq1_halves(dl, delta)); }

// IQ1_S's 32-value group (4 chunks) from its fields - the block's d, the group's qh word h, its 4 qs bytes - each
// chunk decode_h's, the group's three f16s made once (mm.h's one-tile kernel, its fields read by wide loads)
__device__ inline void iq1s_group_h(uint32_t d, uint32_t h, uint32_t qs, h8* out) {
  const float dl = mul(f16(d & 0xFFFF), (float) (2 * ((h >> 12) & 0x07) + 1));
  const Iq1Halves v = iq1_halves(dl, h & 0x8000 ? -kIq1Delta : kIq1Delta);
#pragma unroll
  for (int j = 0; j < 4; j++) out[j] = iq1_pick(kIq1sGrid[((qs >> (8 * j)) & 0xFF) | ((h >> (3 * j)) & 0x07) << 8], v);
}

// the IQ2 grids' |values| are 8, 25 and 43 alone: a scale's three f16 products made once, a chunk's halves picked by
// permutes (grid_pick's, a byte's offset (c >> 3) & 6: 0 for 8, 2 for 25, 4 for 43) - each value the product's f16,
// grid_h's and iq2_h's bits (the product exact in F32: 16 bits by 6)
__device__ inline Iq1Halves iq2_mags(float db) {
  float x = mul(db, 8.0f), y = mul(db, 25.0f), z = mul(db, 43.0f);
  osmos_keep3(x, y, z);  // grid_h's: the product, then f16 - not a fused v_fma_mixlo_f16 (a -0's +0)
  const _Float16 a = (_Float16) x, b = (_Float16) y, c = (_Float16) z;
  return {(uint32_t) __builtin_bit_cast(uint16_t, c),
          (uint32_t) __builtin_bit_cast(uint16_t, a) | (uint32_t) __builtin_bit_cast(uint16_t, b) << 16};
}
__device__ inline u4 iq2_pick(uint64_t grid, Iq1Halves v) { return grid_pick<false>(grid, v); }

// IQ2_XXS's group g from its fields - the block's d, the group's 8 bytes (4 grid indices, then aux: 4 7-bit signs
// and the scale) - iq2_h's each chunk: |db|'s products, the signs' masks and db's sign one xor
__device__ inline void iq2xxs_group_h(uint32_t d, uint32_t q, uint32_t aux, h8* out) {
  const float db = mul(mul(f16(d & 0xFFFF), 0.5f + (float) (aux >> 28)), 0.25f);
  const Iq1Halves v = iq2_mags(__builtin_fabsf(db));
  const uint32_t ds = __float_as_uint(db) >> 31 ? 0x80008000u : 0u;
#pragma unroll
  for (int j = 0; j < 4; j++) {
    const u4 m = *(const u4*) kSignMasks.m[(aux >> (7 * j)) & 0x7F] ^ (u4){ds, ds, ds, ds};
    out[j] = __builtin_bit_cast(h8, iq2_pick(kIq2xxsGrid[(q >> (8 * j)) & 0xFF], v) ^ m);
  }
}

// IQ2_S's group g from its fields - d, the group's 4 grid bytes, 4 sign bytes, its qh byte (2 high index bits a
// chunk) and scale byte (a nibble each 16 values) - grid_h's each chunk
__device__ inline void iq2s_group_h(uint32_t d, uint32_t qs, uint32_t signs, uint32_t qh, uint32_t sc, h8* out) {
  const float d0 = f16(d & 0xFFFF);
  const Iq1Halves v0 = iq2_mags(mul(mul(d0, 0.5f + (float) (sc & 0x0F)), 0.25f));
  const Iq1Halves v1 = iq2_mags(mul(mul(d0, 0.5f + (float) ((sc >> 4) & 0x0F)), 0.25f));
#pragma unroll
  for (int j = 0; j < 4; j++) {
    const uint64_t grid = kIq2sGrid[((qs >> (8 * j)) & 0xFF) | ((qh >> (2 * j)) & 0x03) << 8];
    out[j] = __builtin_bit_cast(h8, iq2_pick(grid, j < 2 ? v0 : v1) ^ *(const u4*) kSignMasks8.m[(signs >> (8 * j)) & 0xFF]);
  }
}


template <> __device__ inline h8 decode_h<kIQ1_S>(const uint8_t* b, int k) {
  const uint32_t h = ld16(b + 34 + 2 * (k / 4));
  const float dl = mul(f16(ld16(b)), (float) (2 * ((h >> 12) & 0x07) + 1));
  const float delta = h & 0x8000 ? -kIq1Delta : kIq1Delta;
  return iq1_h(kIq1sGrid[b[2 + k] | ((h >> (3 * (k % 4))) & 0x07) << 8], dl, delta);
}

template <> __device__ inline h8 decode_h<kIQ2_XXS>(const uint8_t* b, int k) {
  const uint8_t* q = b + 2 + (k / 4) * 8;
  const uint32_t aux = ld32(q + 4);
  const float db = mul(mul(f16(ld16(b)), 0.5f + (float) (aux >> 28)), 0.25f);
  return iq2_h(kIq2xxsGrid[q[k % 4]], db, (aux >> (7 * (k % 4))) & 0x7F);
}

template <> __device__ inline h8 decode_h<kIQ2_XS>(const uint8_t* b, int k) {
  const uint32_t q = ld16(b + 2 + 2 * k);
  const int s = (b[66 + k / 4] >> (4 * ((k / 2) % 2))) & 0x0F;
  const float db = mul(mul(f16(ld16(b)), 0.5f + (float) s), 0.25f);
  return iq2_h(kIq2xsGrid[q & 511], db, q >> 9);
}

}  // namespace quant
