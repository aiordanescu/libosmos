#ifndef M5_DOWN_H
#define M5_DOWN_H

#include "osmos/gpu/m5_fuse.h"
#include <stdbool.h>
#include <stdint.h>

/* the routed experts' down weights (MXFP4) as decode reads them: kernels/m5_down.h's planes, the same bytes as the
   file's blocks, moved */

/* one expert's blocks at src to planes at dst (no overlap; the same size), queued on stream. rows a multiple of
   64, cols of 256; false, nothing queued, for anything else */
bool m5_down_pack(const void *src, void *dst, uint32_t rows, uint32_t cols, void *stream);

/* mm_group_tile_runs for Nano's packed MXFP4 down experts (768 x 4096), with its tile runs and its bits.
   AMD only. false on an unsupported shape or a launch error. */
bool m5_down_mm(const void *const *ptr, const int32_t *cnt, const uint32_t *first, const uint32_t *count,
                uint32_t n_runs, uint32_t limit, uint32_t rows, uint32_t cols, const void *x16, const uint32_t *xo,
                float *y, const uint32_t *yo, void *stream);

/* Nano's MXFP4 planes (768 x 4096), ungathered int8 inputs. q8_group_by_count's bits, beside the same wide
   residual as m5_experts_down_wide when wide is present. n_tok = 0 without it. false on CUDA. */
bool m5_down_mv(const M5Experts *e, float *y, uint32_t ys, const M5Wide *wide, uint32_t n_tok, void *stream);

#endif
