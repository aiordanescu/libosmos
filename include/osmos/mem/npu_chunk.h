/* Shared NPU chunking & tail-slot staging helpers (used by hip_ds4_npu.c and hip_q4x_npu.c).
   Header-only in include/osmos/mem/ so both ROCm and CUDA (cuda.mk filters out src/npu/%) compile cleanly. */
#pragma once

#include <stdbool.h>
#include <stdint.h>

#include "osmos/gpu/npu_pack.h"

static inline bool npu_chunk_take(uint32_t valid, uint32_t tail_cap, uint32_t *tails)
{
  if (valid >= NPU_TOKENS)
    return true;
  if (*tails >= tail_cap)
    return false;
  (*tails)++;
  return true;
}

/* count how many parts from `off` fit into one NPU launch chunk bounded by max_n and tail_cap */
static inline uint32_t npu_chunk_from_valid(const uint32_t *valid, uint32_t off, uint32_t parts, uint32_t max_n,
                                            uint32_t tail_cap)
{
  uint32_t n = 0, tails = 0;
  while (off + n < parts && n < max_n && npu_chunk_take(valid[off + n], tail_cap, &tails))
    n++;
  return n;
}

static inline uint32_t npu_chunk_from_parts(const NpuPart *sel, uint32_t off, uint32_t parts, uint32_t max_n,
                                            uint32_t tail_cap)
{
  uint32_t n = 0, tails = 0;
  while (off + n < parts && n < max_n && npu_chunk_take(sel[off + n].valid, tail_cap, &tails))
    n++;
  return n;
}

/* route a part's outputs either straight into dst0/dst1 (full NPU_TOKENS) or into a tail staging slot + NpuTailCopy */
static inline void npu_stage_output(bool gu, uint32_t valid, uint32_t cols, float *dst0, float *dst1, float *tail_c0,
                                    float *tail_c1, NpuTailCopy *tails, uint32_t *n_tails, void **c0, void **c1)
{
  if (valid == NPU_TOKENS)
  {
    *c0 = dst0;
    *c1 = gu ? dst1 : dst0;
    return;
  }
  const uint32_t slot = (*n_tails)++;
  float *s0 = tail_c0 + (uint64_t)slot * NPU_TOKENS * cols;
  float *s1 = gu ? tail_c1 + (uint64_t)slot * NPU_TOKENS * cols : NULL;
  *c0 = s0;
  *c1 = gu ? s1 : s0;
  tails[slot] = (NpuTailCopy){s0, s1, dst0, dst1, valid};
}
