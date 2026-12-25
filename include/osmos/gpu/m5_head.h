#ifndef OSMOS_GPU_M5_HEAD_H
#define OSMOS_GPU_M5_HEAD_H

#include <stdbool.h>
#include <stdint.h>

/* the exact scores a reader needs of a tall Q8_0 or BF16 head, the rest bounded out through a Q4_0 copy
   (kernels/m5_head.hip; DESIGN.md, "Nano's head: the scores that could matter") */
#define M5_HEAD_SEEDS 256u     /* slices of the ids, each with one exact score behind the cutoff */
#define M5_HEAD_BLOCK 32u      /* values a block of the second bound: Q4_0's own block, 96 bytes an id at 3072 */
#define M5_HEAD_MAX_COLS 3072u /* the bound's rounding allowance is counted for rows this long (m5_head.hip) */
#define M5_HEAD_MAX_ROWS 24u   /* max deferred kept rows per step (covers S=8 drafted verify via single-pass Q4_0) */
/* the widest margin screening beats the full head at for 8 rows together (at 5.3 by 0.57 ms, at 7 it loses 0.21;
   DESIGN.md) - past the stack's own 5.3, temperature 1 and min_p 0.005 */
#define M5_HEAD_MARGIN_MAX 6.0f

bool m5_head_shape(uint32_t type, uint32_t V, uint32_t cols);
uint64_t m5_head_bound_bytes(uint32_t V, uint32_t cols);
bool m5_head_bounds(uint32_t type, const void *w, const void *q4, uint32_t V, uint32_t cols, void *bounds, void *stream);
uint64_t m5_head_scratch(uint32_t rows);
bool m5_head_screen(uint32_t type, const void *w, const void *bounds, uint32_t V, uint32_t cols, const float *x,
                    uint32_t rows, float margin, float *y, void *scratch, uint32_t *kept, uint8_t *best, void *stream);

/*
m5_head_shape
  whether a head of this type and shape is screened: Q8_0 or BF16, V ids in whole slices and blocks (a multiple of 8192),
  cols whole waves of chunks (a multiple of 256) up to M5_HEAD_MAX_COLS.

m5_head_bound_bytes, m5_head_bounds
  the bounds of W's rows against q4's, W's Q4_0 copy of any rounding, row for row (gpu_q4_rows): how far a score
  through the copy can be from the row's own over an input of norm 1, whole and by blocks of M5_HEAD_BLOCK values,
  both sums' F32 rounding in it. queued on stream; made once a matrix.

m5_head_scratch, m5_head_screen
  y [rows][V], mv_strided's scores of x [rows][cols] through q4 (1 .. M5_HEAD_MAX_ROWS rows), rewritten in place: an id
  whose bound is within margin of the row's greatest score has mv_strided's own exact score, its bits - whatever the
  rows beside it - and every other id -inf. so every score at most margin under the greatest is there; a NaN score is never
  dropped (an input or a row that is not finite is not bounded: its ids are all scored). kept, or NULL: [rows] the
  ids scored added to it. best, or NULL: [rows][V / 32] the place in every 32 ids of q4's greatest score, as
  bands_pick picks (osmos/gpu/bands.h), before it is written over. false: nothing or part of it queued - an argument missing, a margin under 0 or NaN, a shape
  not m5_head_shape's, a launch refused.
*/

#endif
