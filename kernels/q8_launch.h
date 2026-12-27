// the int8 lane's launchers shared by q8.hip (the matvec) and q8_experts.hip (the driver)
#pragma once
#include <hip/hip_runtime.h>

#include <cstdint>

#include "q8.h"

extern "C" {
#include "osmos/gpu/q8.h"
}

// every type the lane takes: q8.h's codes<T> (the table's QTYPE_Q8 rows: test_qtype_gpu holds the two equal)
#define Q8_TYPES(X)                                                                                                    \
  X(kIQ2_XXS) X(kIQ2_XS) X(kIQ1_M) X(kIQ1_S) X(kIQ2_S) X(kIQ3_XXS) X(kIQ3_S) X(kQ2_K) X(kQ3_K) X(kQ4_K) X(kQ4_0)       \
      X(kQ4_128) X(kQ5_1) X(kQ8_0) X(kQ5_K) X(kQ6_K) X(kIQ4_NL) X(kIQ4_XS) X(kMXFP4) X(kNVFP4) X(kQ2_0)

namespace q8 {

// L=16 / L=32 single-launch multi-count fused gate+up+LDS-round (collapses up to 11 launches and skips e->h DRAM)
template <quant::Type T>
constexpr bool kFused16 = T == quant::kQ8_0 || T == quant::kQ4_K || T == quant::kQ3_K || T == quant::kQ2_K ||
                          T == quant::kQ4_128 || T == quant::kIQ4_XS || T == quant::kIQ3_S || T == quant::kIQ3_XXS ||
                          T == quant::kIQ2_S || T == quant::kIQ2_XXS || T == quant::kIQ2_XS || T == quant::kIQ1_M ||
                          T == quant::kIQ1_S || T == quant::kMXFP4 || T == quant::kNVFP4 || T == quant::kQ2_0;

template <quant::Type T>
constexpr bool kFused32 = kFused16<T>;

// Single source of truth for L=16 / L=32 fused-round eligibility across q8.hip and q8_experts.hip
inline bool is_fused_type(uint32_t type) {
  return type == quant::kQ8_0 || type == quant::kQ4_K || type == quant::kQ3_K || type == quant::kQ2_K ||
         type == quant::kQ4_128 || type == quant::kIQ4_XS || type == quant::kIQ3_S || type == quant::kIQ3_XXS ||
         type == quant::kIQ2_S || type == quant::kIQ2_XXS || type == quant::kIQ2_XS || type == quant::kIQ1_M ||
         type == quant::kIQ1_S || type == quant::kMXFP4 || type == quant::kNVFP4 || type == quant::kQ2_0;
}

inline bool l16_round_fused(uint32_t gate_type, uint32_t up_type, uint32_t d, uint32_t ff, int act) {
  return gate_type == up_type && (act == Q8_ACT_LANE || act == Q8_ACT_INK2) && is_fused_type(gate_type) &&
         LANE_Q8_LANES(d) == 16 && ff && !(ff % LANE_Q8_VALUES);
}

inline bool l32_round_fused(uint32_t gate_type, uint32_t up_type, uint32_t d, uint32_t ff, int act) {
  return gate_type == up_type && (act == Q8_ACT_LANE || act == Q8_ACT_INK2) && is_fused_type(gate_type) &&
         LANE_Q8_LANES(d) == 32 && ff && !(ff % LANE_Q8_VALUES);
}

// a fused gate + up's tables and its activation (q8.h's activate); when hq/hqd are non-NULL (l16/l32 fused),
// gate_up rounds each 32-row block directly into hq/hqd in LDS (skipping h)
struct GateUp {
  const void* const *wg, *const *wu;
  const int32_t *cnt, *xrow, *xin;
  uint32_t n, rows, cols;
  const int8_t* q;
  const float* d;
  int act;
  ActArgs args;
  float* h;
  uint32_t hs;
  int8_t* hq;
  float* hqd;
};

// the matvec: at most Q8_MAX_TOKENS rows an entry - a launch at max_cnt, or exact (a table in any order; by_count: by
// count, the most first, its counts' sum at most n - a launch a range of counts over the entries that can hold it,
// capped at max_entries when non-zero)
bool group(uint32_t type, const void* const* w, const int32_t* cnt, const int32_t* xrow, const int32_t* xin, uint32_t n,
           uint32_t max_cnt, uint32_t rows, uint32_t cols, const int8_t* q, const float* d, float* y, uint32_t ys,
           bool exact, bool by_count, uint32_t max_entries, hipStream_t s);
bool gate_up(uint32_t type, const GateUp& g, uint32_t max_cnt, bool exact, bool by_count, uint32_t max_entries,
             hipStream_t s);
bool round_entries(const float* x, const int32_t* xrow, const int32_t* cnt, uint32_t n_ent, uint32_t max_cnt,
                   uint32_t cols, uint32_t xs, int8_t* q, float* d, hipStream_t s);

}  // namespace q8
