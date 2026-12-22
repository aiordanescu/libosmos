// DS4 packed-int8 dot4 indexer scoring kernels (ops_index_score_dot4*)
#include <cmath>
#include <cstdint>

#include <hip/hip_runtime.h>
#include "port.h"

#include "attn_common.h"
#include "kvload.h"
#include "launch.h"
#include "paged.h"

extern "C" {
#include "osmos/gpu/kvfmt.h"
#include "osmos/gpu/ops.h"
}

namespace {

using attn_ops::dispatch_run_batch;
using attn_ops::IndexBatch;
using attn_ops::IndexItem;
using attn_ops::kIxHeads;
using attn_ops::kWave;
using attn_ops::visible;
using launches::ok;
using launches::st;
using paged::ctz_u32;
using paged::is_pow2;
using paged::phys_row;

// the indexer's scores on the packed int8 dots (ops_index_score_dot4), ops_index_score's bits. q and the keys
// FP4 (a key E2M1 codes under a UE8M0 power of two a 32; q ops_fp4_round's F32 on that grid): a block's 32 values
// each I 2^E, I an integer of -12 .. 12 (a key's E its scale's - 1; q's the block's largest |value|'s exponent - 3,
// every value checked to be I 2^E), so a head's block dot an integer (|sum| <= 32 x 144: 8 v_dot4_i32_iu8 of 4 int8
// codes a word) times 2^(Eq + Ek) - a quarter of the fused kernel's LDS reads a product. index_score_kernel's own
// sum (d ascending, a multiply then an add in F32) is exact when the blocks whose q and key both hold a nonzero code
// have Eq + Ek within 9 of each other (a partial sum under 2^24 of the smallest one's unit) and every E within +-55
// (no product or sum leaves the normal range): then this sum, the blocks' integers times their powers added in F32
// (exact too), is its bits. an element outside those (a q block off the grid, a NaN scale, the spread past 9: rare,
// the keys RMS-normed) is summed index_score_kernel's way (counted into fallbacks). then relu x w and the heads'
// 32-lane xor tree, as there. a block 4 tokens x 32 heads by NT tiles of 64 rows, q staged once; a thread 2 tokens x
// heads j, j + 8, j + 16, j + 24 by 4 rows - the tree's first two levels its own adds, the last three lane shuffles
// (j a lane's low 3 bits)
constexpr int kDHd = 128, kDB = kDHd / 32, kDW = kDHd / 4, kDTok = 4, kDRows = 64;
constexpr int kDThreads = 256, kDSpread = 9, kDEmin = -55, kDEmax = 55;
constexpr int kDTiles = 8;     // a block's row tiles: 8 (512 rows)
constexpr int kDTilesOne = 2;  // the one-token tile's: 2 (512 rows a block)
bool g_dot4_four = false;      // (tests, ixbench) a one-token step on the 4-token tile
typedef float f4 __attribute__((ext_vector_type(4)));
typedef int i4 __attribute__((ext_vector_type(4)));

// 4 E2M1 codes (a byte each, low nibbles) as int8 2 x their values (0 1 2 3 4 6 8 12, signed): two byte permutes, a
// table each sign
__device__ inline uint32_t e2m1_int4(uint32_t x) {
  const uint32_t sel = x & 0x07070707u, neg = ((x >> 3) & 0x01010101u) * 0xFFu;
  const uint32_t p = osmos_perm(0x0C080604u, 0x03020100u, sel);
  const uint32_t n = osmos_perm(0xF4F8FAFCu, 0xFDFEFF00u, sel);
  return (p & ~neg) | (n & neg);
}
__device__ inline float pow2(int e) { return __uint_as_float((uint32_t) (e + 127) << 23); }  // e within +-126

// an element's exact-sum test: no bad scale, its both-coded blocks' Eq + Ek within kDSpread (g: 4 int8 E's a word,
// INT8_MIN a block with no nonzero code)
__device__ inline bool dot4_exact(uint32_t gq, uint32_t gk) {
  int lo = INT32_MAX, hi = INT32_MIN;
  for (int b = 0; b < kDB; b++) {
    const int eq = (int8_t) (gq >> (8 * b)), ek = (int8_t) (gk >> (8 * b));
    if (eq != INT8_MIN && ek != INT8_MIN) lo = min(lo, eq + ek), hi = max(hi, eq + ek);
  }
  return lo > hi || hi - lo <= kDSpread;
}

__device__ inline int dot4_span(uint32_t g) {  // a slot's (row's) coded blocks' E's spread
  int lo = INT32_MAX, hi = INT32_MIN;
  for (int b = 0; b < kDB; b++) {
    const int e = (int8_t) (g >> (8 * b));
    if (e != INT8_MIN) lo = min(lo, e), hi = max(hi, e);
  }
  return lo > hi ? 0 : hi - lo;
}

// TOK a block's tokens: 4, or 1 (decode's step: its tiles 256 rows - a thread's two groups rows g * 128 +
// tp * 64 + tx * 4 .. where the 4-token tile has them its 2 tokens: at one token that tile 3/4 idle). GATHER (masked
// layers past 16K): scores only the kept blocks' rows listed per token (TOK == 1, NT == 1). every element summed the
// same way, so the same bits
template <int NT, int TOK, bool GATHER = false>
__device__ inline void index_score_dot4_body(
    const float* __restrict__ q, const uint8_t* __restrict__ keys, const float* __restrict__ w,
    const int32_t* __restrict__ pos, uint32_t ratio, uint32_t heads, uint32_t n_tok, float* __restrict__ score,
    uint32_t stride, uint32_t* __restrict__ fallbacks, const int32_t* __restrict__ block_table = nullptr,
    uint32_t page_shift = 0, const uint32_t* __restrict__ list = nullptr, const uint32_t* __restrict__ n_list = nullptr,
    uint32_t list_stride = 0, uint32_t block = 1) {
  static_assert(!GATHER || (TOK == 1 && NT == 1), "GATHER uses 1-token 256-row blocks");
  constexpr int kRowBytes = kDHd / 2 + kDB;  // 68
  constexpr bool ONE = TOK == 1;
  constexpr int M = TOK * kIxHeads, ROWS = ONE ? 4 * kDRows : kDRows, H = ROWS / kDRows;
  // the codes 4 a word, word 2i the values 8i, 8i + 2, 8i + 4, 8i + 6 and word 2i + 1 the odd ones (a key byte's
  // low nibbles, its high: any order of d the same integer): q's word x of slot (token tt, head h) at
  // [x][(tt * 8 + h % 8) * 4 + h / 8] - a thread's 4 heads of a token one int4; the keys' at [x][row]
  __shared__ __attribute__((aligned(16))) int32_t qs[kDW][M];
  __shared__ __attribute__((aligned(16))) int32_t ks[kDW][ROWS];
  __shared__ __attribute__((aligned(16))) float sq[kDB][M], sk[kDB][ROWS];  // 2^E (a block with no code: 1)
  __shared__ uint32_t gq[M];                                                // the E's (dot4_exact's)
  __shared__ __attribute__((aligned(4))) int8_t gk[ROWS][kDB];
  __shared__ uint8_t bq[M];
  __shared__ __attribute__((aligned(4))) uint8_t bk[ROWS][kDB];  // a scale outside the bounds (NaN's, any block)
  const uint32_t tid = threadIdx.x, t0 = blockIdx.y * TOK;
  uint32_t n_hi = 0;  // the most rows a token of the tile sees
  for (uint32_t t = t0; t < t0 + TOK && t < n_tok; t++) n_hi = max(n_hi, visible(pos, t, ratio));
  const uint32_t* lt = GATHER ? list + (uint64_t) t0 * list_stride : nullptr;
  const uint32_t nl = GATHER && t0 < n_tok ? n_list[t0] : 0u;
  const uint32_t total = GATHER ? nl * block : n_hi;
  const uint32_t r00 = blockIdx.x * NT * ROWS;
  if (r00 >= total) return;
  const auto row_of = [&](uint32_t idx) -> uint32_t {
    if constexpr (GATHER) {
      const uint32_t e = idx / block;
      const uint32_t r = e < nl ? lt[e] * block + idx % block : UINT32_MAX;
      return r < n_hi ? r : UINT32_MAX;
    } else {
      return idx < n_hi ? idx : UINT32_MAX;
    }
  };
  // the keys' staging: thread tid row tid % 64's block tid / 64 (ONE: and rows + 64, + 128, + 192) - its 16 bytes of
  // codes and its scale
  const uint32_t sr = tid % kDRows, sb = tid / kDRows;
  uint32_t kraw[H][4], kscale[H];
  const auto fetch = [&](uint32_t r0) {
#pragma unroll
    for (int g = 0; g < H; g++) {
      const uint32_t r = row_of(r0 + g * kDRows + sr);
      if (r != UINT32_MAX) {
        const uint64_t pr = phys_row(r, block_table, page_shift);
        const uint32_t* p = (const uint32_t*) (keys + pr * kRowBytes + sb * 16);
#pragma unroll
        for (int i = 0; i < 4; i++) kraw[g][i] = p[i];
        kscale[g] = keys[pr * kRowBytes + kDHd / 2 + sb];
      } else {
#pragma unroll
        for (int i = 0; i < 4; i++) kraw[g][i] = 0;
        kscale[g] = 127;
      }
    }
  };
  fetch(r00);
  if (tid < (uint32_t) M) bq[tid] = 0;
  __syncthreads();
  // q's: two (slot, block)s a thread - 32 values, their largest |value| the exponent, each value checked I 2^E
  for (uint32_t p = tid; p < (uint32_t) (M * kDB); p += kDThreads) {
    const uint32_t s = p % M, b = p / M, tt = s / kIxHeads, h = s % kIxHeads, t = t0 + tt;
    const uint32_t at = (tt * 8 + h % 8) * 4 + h / 8;
    f4 v[8];
    if (t < n_tok && h < heads) {
      const f4* src = (const f4*) (q + ((uint64_t) t * heads + h) * kDHd + b * 32);
#pragma unroll
      for (int i = 0; i < 8; i++) v[i] = src[i];
    } else {
#pragma unroll
      for (int i = 0; i < 8; i++) v[i] = f4{};
    }
    float m = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; i++) {
      m = fmaxf(m, fabsf(v[i][0]));
      m = fmaxf(m, fabsf(v[i][1]));
      m = fmaxf(m, fabsf(v[i][2]));
      m = fmaxf(m, fabsf(v[i][3]));
    }
    const uint32_t mx = (__float_as_uint(m) >> 23) & 0xFF;
    const int E = (int) mx - 127 - 3;
    bool bad = m != 0.0f && (mx == 0 || mx == 0xFF || E < kDEmin || E > kDEmax);
    const bool coded = m != 0.0f && !bad;
    const float inv = coded ? pow2(-E) : 0.0f, sc = coded ? pow2(E) : 1.0f;
    // Pack 32 values directly into 8 words without dynamic array indexing (zero local-memory stack spills on CUDA):
    // pair p in 0..3 covers d = 8p..8p+7; word 2p holds even d (0,2,4,6), word 2p+1 holds odd d (1,3,5,7).
    int32_t word[8];
#pragma unroll
    for (int p2 = 0; p2 < 4; p2++) {
      const f4 va = v[2 * p2], vb = v[2 * p2 + 1];
      const float xs[8] = {va[0], va[1], va[2], va[3], vb[0], vb[1], vb[2], vb[3]};
      int32_t we = 0, wo = 0;
#pragma unroll
      for (int k = 0; k < 4; k++) {
        const float xe = xs[2 * k], xo = xs[2 * k + 1];
        const int Ie = (int) (xe * inv), Io = (int) (xo * inv);
        bad |= coded && ((float) Ie * sc != xe || Ie > 12 || Ie < -12);
        bad |= coded && ((float) Io * sc != xo || Io > 12 || Io < -12);
        bad |= !coded && (xe != xe || xo != xo);
        we |= (int32_t) ((uint32_t) (Ie & 0xFF) << (8 * k));
        wo |= (int32_t) ((uint32_t) (Io & 0xFF) << (8 * k));
      }
      word[2 * p2] = we;
      word[2 * p2 + 1] = wo;
    }
#pragma unroll
    for (int i = 0; i < 8; i++) qs[b * 8 + i][at] = bad ? 0 : word[i];
    sq[b][at] = bad ? 1.0f : sc;
    reinterpret_cast<int8_t*>(&gq[at])[b] = coded && !bad ? (int8_t) E : (int8_t) INT8_MIN;
    if (bad) bq[at] = 1;
  }
  const int lane = (int) (tid % kWave), wave = (int) (tid / kWave), j = lane % 8;
  const int tp = wave / 4, tx = (wave % 4) * 4 + lane / 8;  // tokens 2 tp, 2 tp + 1; rows tx * 4 .. (ONE: token 0,
  // its groups' rows rg[0], rg[1] ..)
  const int qa = ONE ? j * 4 : (2 * tp * 8 + j) * 4, qb = ONE ? qa : ((2 * tp + 1) * 8 + j) * 4;  // its int4s of q
  const int rg[2] = {ONE ? tp * kDRows + tx * 4 : tx * 4, ONE ? 2 * kDRows + tp * kDRows + tx * 4 : tx * 4};
  const bool live = ONE || t0 + 2 * tp < n_tok;
  int qsp = 0;  // the thread's slots' spread (and a bad scale), the tiles' own
  bool q_bad = false;
  __syncthreads();
  for (int tt = 0; tt < (ONE ? 1 : 2); tt++)
    for (int a = 0; a < 4; a++) {
      const int at = (tt ? qb : qa) + a;
      qsp = max(qsp, dot4_span(gq[at])), q_bad |= bq[at] != 0;
    }
  // Hoist loop-invariant weights wv and per-token visible bounds out of the NT tile loop
  float wv[2][4];
  uint32_t vis_t[2];
#pragma unroll
  for (int tt = 0; tt < 2; tt++) {
    const uint32_t t = ONE ? t0 : t0 + 2 * tp + tt;
    vis_t[tt] = t < n_tok ? visible(pos, t, ratio) : 0u;
#pragma unroll
    for (int a = 0; a < 4; a++) {
      const uint32_t h = j + 8 * a;
      wv[tt][a] = t < n_tok && h < heads ? w[(uint64_t) t * heads + h] : 0.0f;
    }
  }
  for (int n = 0; n < NT; n++) {
    const uint32_t r0 = r00 + n * ROWS;
    if (r0 >= total) break;
    if (n) __syncthreads();        // the last tile's reads done
#pragma unroll
    for (int g = 0; g < H; g++) {  // the keys' codes and E
      const uint32_t rr = g * kDRows + sr;
      bool any = false;
#pragma unroll
      for (int i = 0; i < 4; i++) any |= (kraw[g][i] & 0x77777777u) != 0;
      const int E = (int) kscale[g] - 127 - 1;
#pragma unroll
      for (int i = 0; i < 4; i++) {
        ks[sb * 8 + 2 * i][rr] = (int32_t) e2m1_int4(kraw[g][i] & 0x0F0F0F0Fu);
        ks[sb * 8 + 2 * i + 1][rr] = (int32_t) e2m1_int4((kraw[g][i] >> 4) & 0x0F0F0F0Fu);
      }
      const bool bad = kscale[g] == 0xFF || (any && (E < kDEmin || E > kDEmax));
      sk[sb][rr] = any && !bad ? pow2(E) : 1.0f;
      gk[rr][sb] = any && !bad ? (int8_t) E : (int8_t) INT8_MIN;
      bk[rr][sb] = bad;
    }
    __syncthreads();
    if (n + 1 < NT) fetch(r0 + ROWS);  // the next tile's keys in flight
    if (!live) continue;               // its tokens past the step's: nothing of theirs written, so none computed
    float acc[2][4][4] = {};           // [token (ONE: group)][head j + 8a][row]
#pragma unroll
    for (int b = 0; b < kDB; b++) {
      int ia[2][4][4] = {};
#pragma unroll
      for (int x = 0; x < 8; x++) {
        const int wd = b * 8 + x;
        const i4 a0 = *(const i4*) &qs[wd][qa], a1 = *(const i4*) &qs[wd][qb], kb = *(const i4*) &ks[wd][rg[0]];
        const i4 kb1 = ONE ? *(const i4*) &ks[wd][rg[1]] : kb;
#pragma unroll
        for (int a = 0; a < 4; a++) {
#pragma unroll
          for (int c = 0; c < 4; c++) {
            ia[0][a][c] = osmos_sudot4(a0[a], kb[c], ia[0][a][c]);
            ia[1][a][c] = osmos_sudot4(a1[a], kb1[c], ia[1][a][c]);
          }
        }
      }
      const f4 s0 = *(const f4*) &sq[b][qa], s1 = *(const f4*) &sq[b][qb], sc = *(const f4*) &sk[b][rg[0]];
      const f4 sc1 = ONE ? *(const f4*) &sk[b][rg[1]] : sc;
#pragma unroll
      for (int a = 0; a < 4; a++) {
#pragma unroll
        for (int c = 0; c < 4; c++) {  // an exact product, so the fma the multiply-then-add's bits
          acc[0][a][c] = __fmaf_rn((float) ia[0][a][c], s0[a] * sc[c], acc[0][a][c]);
          acc[1][a][c] = __fmaf_rn((float) ia[1][a][c], s1[a] * sc1[c], acc[1][a][c]);
        }
      }
    }
    // the guard: the thread's slots' and rows' spreads summed under kDSpread, else each element's own test
    int ksp = 0;
    bool any_bad = q_bad;
#pragma unroll
    for (int g = 0; g < (ONE ? 2 : 1); g++)
#pragma unroll
      for (int c = 0; c < 4; c++)
        ksp = max(ksp, dot4_span(*(const uint32_t*) gk[rg[g] + c])), any_bad |= *(const uint32_t*) bk[rg[g] + c] != 0;
    if (__builtin_expect(any_bad || qsp + ksp > kDSpread, 0)) {
#pragma unroll
      for (int tt = 0; tt < 2; tt++)
#pragma unroll
        for (int a = 0; a < 4; a++)
#pragma unroll
          for (int c = 0; c < 4; c++) {
            const int at = (tt ? qb : qa) + a, rc = rg[tt] + c;
            const uint32_t t = ONE ? t0 : t0 + 2 * tp + tt, h = j + 8 * a, r = row_of(r0 + rc);
            if (t >= n_tok || h >= heads || r == UINT32_MAX) continue;
            if (!bq[at] && !*(const uint32_t*) bk[rc] && dot4_exact(gq[at], *(const uint32_t*) gk[rc])) continue;
            const float* qr = q + ((uint64_t) t * heads + h) * kDHd;  // index_score_kernel's sum
            const uint8_t* kr = keys + phys_row(r, block_table, page_shift) * kRowBytes;
            float sum = 0.0f;
            for (uint32_t d = 0; d < (uint32_t) kDHd; d += 4) {
              const f4 kv4 = kv::load4(KV_FP4_POW2, kr, kDHd, d);
              for (int x = 0; x < 4; x++) sum = __fadd_rn(sum, __fmul_rn(qr[d + x], kv4[x]));
            }
            acc[tt][a][c] = sum;
            if (fallbacks) atomicAdd(fallbacks, 1u);
          }
    }
    // relu x w, then the heads' tree: + 16 and + 8 here (heads j + 8a), + 4, + 2, + 1 across the lanes
#pragma unroll
    for (int tt = 0; tt < 2; tt++) {
      const uint32_t t = ONE ? t0 : t0 + 2 * tp + tt;
#pragma unroll
      for (int c = 0; c < 4; c++) {
        float v[4];
#pragma unroll
        for (int a = 0; a < 4; a++) {
          const uint32_t h = j + 8 * a;
          const float sd = acc[tt][a][c];
          v[a] = t < n_tok && h < heads ? (sd < 0.0f ? 0.0f : sd) * wv[tt][a] : 0.0f;
        }
        float z = (v[0] + v[2]) + (v[1] + v[3]);
        for (int off = 4; off > 0; off >>= 1) z = z + __shfl_xor(z, off, kWave);
        if constexpr (GATHER) {
          const uint32_t r = row_of(r0 + rg[tt] + c);
          if (j == 0 && t < n_tok && r != UINT32_MAX && r < stride) score[(uint64_t) t * stride + r] = z;
        } else {
          const uint32_t r = r0 + rg[tt] + c;
          if (j == 0 && t < n_tok && r < vis_t[tt] && r < stride) score[(uint64_t) t * stride + r] = z;
        }
      }
    }
  }
}

template <int NT, int TOK>
__global__ __launch_bounds__(kDThreads) void index_score_dot4_kernel(
    const float* __restrict__ q, const uint8_t* __restrict__ keys, const float* __restrict__ w,
    const int32_t* __restrict__ pos, uint32_t ratio, uint32_t heads, uint32_t n_tok, float* __restrict__ score,
    uint32_t stride, uint32_t* __restrict__ fallbacks, const int32_t* __restrict__ block_table = nullptr,
    uint32_t page_shift = 0) {
  index_score_dot4_body<NT, TOK>(q, keys, w, pos, ratio, heads, n_tok, score, stride, fallbacks, block_table,
                                 page_shift);
}

__global__ __launch_bounds__(kDThreads) void index_score_rows_dot4_kernel(
    const float* __restrict__ q, const uint8_t* __restrict__ keys, const float* __restrict__ w,
    const int32_t* __restrict__ pos, uint32_t ratio, const uint32_t* __restrict__ list,
    const uint32_t* __restrict__ n_list, uint32_t list_stride, uint32_t block, uint32_t heads, uint32_t n_tok,
    float* __restrict__ score, uint32_t stride, const int32_t* __restrict__ block_table, uint32_t page_shift) {
  index_score_dot4_body<1, 1, true>(q, keys, w, pos, ratio, heads, n_tok, score, stride, nullptr, block_table,
                                    page_shift, list, n_list, list_stride, block);
}

template <uint32_t N>
__device__ inline IndexItem pick_index_item(const IndexBatch<N>& b, uint32_t idx) {
  IndexItem out = b.r[0];
#pragma unroll
  for (uint32_t i = 1; i < N; i++)
    if (idx == i) out = b.r[i];
  return out;
}

template <int NT, int TOK, uint32_t N>
__global__ __launch_bounds__(kDThreads) void index_score_dot4_runs_kernel(
    IndexBatch<N> b, uint32_t ratio, uint32_t heads, uint32_t stride, uint32_t* __restrict__ fallbacks) {
  const IndexItem item = pick_index_item(b, blockIdx.z);
  const OpsIndexRun& run = item.r;
  if (blockIdx.y * TOK >= run.n_tok) return;
  index_score_dot4_body<NT, TOK>(run.q, (const uint8_t*) run.keys, run.w, run.pos, ratio, heads, run.n_tok, run.score,
                                 stride, fallbacks, run.block_table, item.page_shift);
}

template <uint32_t N>
__global__ __launch_bounds__(kDThreads) void index_score_rows_dot4_runs_kernel(
    IndexBatch<N> b, uint32_t ratio, uint32_t list_stride, uint32_t block, uint32_t heads, uint32_t stride) {
  const IndexItem item = pick_index_item(b, blockIdx.z);
  const OpsIndexRun& run = item.r;
  if (blockIdx.y >= run.n_tok) return;
  index_score_dot4_body<1, 1, true>(run.q, (const uint8_t*) run.keys, run.w, run.pos, ratio, heads, run.n_tok,
                                    run.score, stride, nullptr, run.block_table, item.page_shift, run.list, run.n_list,
                                    list_stride, block);
}

}  // namespace

namespace attn_ops {

bool index_score_rows_dot4_paged(const float* q, const void* keys, const float* w, const int32_t* pos, uint32_t ratio,
                                 const uint32_t* list, const uint32_t* n_list, uint32_t list_stride, uint32_t block,
                                 uint32_t heads, uint32_t n_tok, float* score, uint32_t stride,
                                 const int32_t* block_table, uint32_t page_rows, void* stream) {
  if (!n_tok || n_tok > launches::kMaxGridY) return false;
  const uint32_t shift = block_table ? ctz_u32(page_rows) : 0u;
  constexpr uint32_t span = 4 * kDRows;
  const uint32_t tiles = (uint32_t) (((uint64_t) list_stride * block + span - 1) / span);
  index_score_rows_dot4_kernel<<<dim3(tiles, n_tok), kDThreads, 0, st(stream)>>>(
      q, (const uint8_t*) keys, w, pos, ratio, list, n_list, list_stride, block, heads, n_tok, score, stride,
      block_table, shift);
  return ok();
}

bool index_score_rows_dot4_runs(const OpsIndexRun* runs, uint32_t n_runs, uint32_t ratio, uint32_t list_stride,
                                uint32_t block, uint32_t heads, uint32_t stride, void* stream) {
  constexpr uint32_t span = 4 * kDRows;
  const uint32_t tiles = (uint32_t) (((uint64_t) list_stride * block + span - 1) / span);
  const hipStream_t ss = st(stream);
  for (uint32_t a = 0; a < n_runs; a += OPS_RUNS_MAX) {
    const uint32_t c = n_runs - a < OPS_RUNS_MAX ? n_runs - a : OPS_RUNS_MAX;
    uint32_t max_tok = 0;
    for (uint32_t i = 0; i < c; i++)
      if (runs[a + i].n_tok > max_tok) max_tok = runs[a + i].n_tok;
    if (!max_tok || max_tok > launches::kMaxGridY) return false;
    const bool r = dispatch_run_batch(c, [&](auto NTag) {
      constexpr uint32_t N = decltype(NTag)::value;
      IndexBatch<N> b{};
      for (uint32_t i = 0; i < c; i++)
        b.r[i] = {runs[a + i], runs[a + i].block_table ? ctz_u32(runs[a + i].page_rows) : 0u};
      index_score_rows_dot4_runs_kernel<N>
          <<<dim3(tiles, max_tok, c), kDThreads, 0, ss>>>(b, ratio, list_stride, block, heads, stride);
      return ok();
    });
    if (!r) return false;
  }
  return true;
}

}  // namespace attn_ops

extern "C" void ops_index_score_dot4_four(bool on) { g_dot4_four = on; }

extern "C" bool ops_index_score_dot4_paged(const float* q, const void* keys, const float* w, const int32_t* pos,
                                           uint32_t ratio, uint32_t max_n, uint32_t heads, uint32_t head_dim,
                                           uint32_t n_tok, float* score, uint32_t stride, uint32_t* fallbacks,
                                           const int32_t* block_table, uint32_t page_rows, void* stream) {
  if (!q || !keys || !w || !pos || !score || !ratio || !max_n || max_n > stride || !heads || heads > (uint32_t) kWave ||
      head_dim != (uint32_t) kDHd || !n_tok || ((uint64_t) n_tok + kDTok - 1u) / kDTok > launches::kMaxGridY ||
      (block_table && !is_pow2(page_rows)))
    return false;
  const uint32_t shift = block_table ? ctz_u32(page_rows) : 0u;
  if (n_tok == 1 && !g_dot4_four) {  // decode's step: 1-tile blocks up to 8K for 2x CU occupancy on S=1
    if (max_n <= 8192) {
      constexpr int span = 1 * 4 * kDRows;
      index_score_dot4_kernel<1, 1><<<dim3((uint32_t) (((uint64_t) max_n + span - 1u) / span), 1), kDThreads, 0,
                                      st(stream)>>>(
          q, (const uint8_t*) keys, w, pos, ratio, heads, n_tok, score, stride, fallbacks, block_table, shift);
      return ok();
    }
    constexpr int span = kDTilesOne * 4 * kDRows;
    index_score_dot4_kernel<kDTilesOne, 1><<<dim3((uint32_t) (((uint64_t) max_n + span - 1u) / span), 1), kDThreads, 0,
                                             st(stream)>>>(
        q, (const uint8_t*) keys, w, pos, ratio, heads, n_tok, score, stride, fallbacks, block_table, shift);
    return ok();
  }
  constexpr int span = kDTiles * kDRows;
  index_score_dot4_kernel<kDTiles, kDTok>
      <<<dim3((uint32_t) (((uint64_t) max_n + span - 1u) / span), (uint32_t) (((uint64_t) n_tok + kDTok - 1u) / kDTok)),
         kDThreads, 0, st(stream)>>>(q, (const uint8_t*) keys, w, pos, ratio, heads, n_tok, score, stride, fallbacks,
                                     block_table, shift);
  return ok();
}

extern "C" bool ops_index_score_dot4(const float* q, const void* keys, const float* w, const int32_t* pos,
                                     uint32_t ratio, uint32_t max_n, uint32_t heads, uint32_t head_dim, uint32_t n_tok,
                                     float* score, uint32_t stride, uint32_t* fallbacks, void* stream) {
  return ops_index_score_dot4_paged(q, keys, w, pos, ratio, max_n, heads, head_dim, n_tok, score, stride, fallbacks,
                                    nullptr, 0, stream);
}

extern "C" bool ops_index_score_dot4_runs(const OpsIndexRun* runs, uint32_t n_runs, uint32_t ratio, uint32_t heads,
                                          uint32_t head_dim, uint32_t stride, uint32_t* fallbacks, void* stream) {
  if (!runs || !n_runs || !ratio || !heads || heads > (uint32_t) kWave || head_dim != (uint32_t) kDHd) return false;
  uint32_t live = 0, last_live = 0;
  for (uint32_t i = 0; i < n_runs; i++) {
    if (!runs[i].q || !runs[i].keys || !runs[i].w || !runs[i].pos || !runs[i].score || !runs[i].n_tok ||
        ((uint64_t) runs[i].n_tok + kDTok - 1u) / kDTok > launches::kMaxGridY || runs[i].max_n > stride ||
        (runs[i].block_table && !is_pow2(runs[i].page_rows)))
      return false;
    if (runs[i].max_n) live++, last_live = i;
  }
  if (!live) return true;
  if (live == 1) {
    const OpsIndexRun& r = runs[last_live];
    return ops_index_score_dot4_paged(r.q, r.keys, r.w, r.pos, ratio, r.max_n, heads, head_dim, r.n_tok, r.score,
                                      stride, fallbacks, r.block_table, r.page_rows, stream);
  }
  const hipStream_t ss = st(stream);
  OpsIndexRun buf[OPS_RUNS_MAX];
  uint32_t m = 0, max_tok = 0, max_n = 0;
  auto flush = [&]() -> bool {
    if (!m) return true;
    const bool r = dispatch_run_batch(m, [&](auto NTag) {
      constexpr uint32_t N = decltype(NTag)::value;
      IndexBatch<N> b{};
      for (uint32_t i = 0; i < m; i++) b.r[i] = {buf[i], buf[i].block_table ? ctz_u32(buf[i].page_rows) : 0u};
      if (max_tok == 1 && !g_dot4_four) {
        if (max_n <= 4096) {
          constexpr uint32_t span = 1 * 4 * kDRows;
          index_score_dot4_runs_kernel<1, 1, N>
              <<<dim3((uint32_t) (((uint64_t) max_n + span - 1u) / span), 1, m), kDThreads, 0, ss>>>(
                  b, ratio, heads, stride, fallbacks);
        } else {
          constexpr uint32_t span = kDTilesOne * 4 * kDRows;
          index_score_dot4_runs_kernel<kDTilesOne, 1, N>
              <<<dim3((uint32_t) (((uint64_t) max_n + span - 1u) / span), 1, m), kDThreads, 0, ss>>>(
                  b, ratio, heads, stride, fallbacks);
        }
      } else {
        constexpr uint32_t span = kDTiles * kDRows;
        index_score_dot4_runs_kernel<kDTiles, kDTok, N>
            <<<dim3((uint32_t) (((uint64_t) max_n + span - 1u) / span),
                    (uint32_t) (((uint64_t) max_tok + kDTok - 1u) / kDTok), m),
               kDThreads, 0, ss>>>(b, ratio, heads, stride, fallbacks);
      }
      return ok();
    });
    m = 0, max_tok = 0, max_n = 0;
    return r;
  };
  for (uint32_t i = 0; i < n_runs; i++) {
    if (!runs[i].max_n) continue;
    if (m == OPS_RUNS_MAX && !flush()) return false;
    buf[m++] = runs[i];
    if (runs[i].n_tok > max_tok) max_tok = runs[i].n_tok;
    if (runs[i].max_n > max_n) max_n = runs[i].max_n;
  }
  return flush();
}
