#ifndef OSMOS_GPU_BANDS_H
#define OSMOS_GPU_BANDS_H

#include <stdbool.h>
#include <stdint.h>

#define BANDS_IDS 32u      /* ids in a band: one wave reads one band */
#define BANDS_MAX_ROWS 64u /* rows a launch takes (M5_MAX_RUNS; a round's kept rows are fewer) */

typedef struct BandsPick
{
  const float *logits; /* [V] the row the picks come from; NULL: every band's first id */
  uint8_t *at;         /* [bands] out: the picked id's place in its band, 0 .. BANDS_IDS - 1 */
} BandsPick;

/* bands past `prefix` in a vocabulary of V, 0 when (V - prefix) is not whole bands */
static inline uint32_t bands_count(uint32_t V, uint32_t prefix)
{
  return prefix < V && (V - prefix) % BANDS_IDS == 0u ? (V - prefix) / BANDS_IDS : 0u;
}

/* the id of entry i of a draft row: the prefix's ids, then one a band */
#define BANDS_ID(i, prefix, at) \
  ((i) < (prefix) ? (i) : (prefix) + ((i) - (prefix)) * BANDS_IDS + ((uint32_t)(at)[(i) - (prefix)] & (BANDS_IDS - 1u)))

bool bands_pick(const BandsPick *rows, uint32_t n, uint32_t V, uint32_t prefix, void *stream);
bool bands_score_q4(const void *w, uint32_t V, uint32_t cols, uint32_t prefix, const uint8_t *const *at, const float *x,
                    uint32_t xs, uint32_t n, float *y, uint32_t ys, void *stream);
bool bands_top(const float *y, uint32_t ys, uint32_t V, uint32_t prefix, const uint8_t *const *at, uint32_t n,
               int32_t *id, float *p, void *stream);

#endif

/*
bands
  a drafter's short vocabulary: the first `prefix` ids, and past them one id of every band of BANDS_IDS, the one an
  earlier row of the target liked best. a draft row is prefix + bands scores: y[0 .. prefix) the prefix's (mv.h's),
  y[prefix + b] band b's id's. nothing here decides an output token: the target verifies every draft.

bands_pick
  for each of n rows (<= BANDS_MAX_ROWS), at[b] = the place of the greatest logit of band b (the lowest among equals; a
  NaN never picked unless the band is all NaN, then 0). a row of logits NULL: zeros. queued on `stream`, not waited for.

bands_score_q4
  y[t * ys + b] = row prefix + b * BANDS_IDS + at[t][b] of the Q4_0 matrix w [V][cols] times x + t * xs: the bits
  mv_run gives that row, whatever n. `at` a host array of n device pointers.

bands_top
  each draft row's greatest entry (the lowest among equals) as its token id, and its softmax probability over the row's
  prefix + bands entries: q4x_top's bits on the same row. `id`, `p` [n] on the device.

each false, nothing queued: a NULL, n 0 or past BANDS_MAX_ROWS, a prefix that leaves no whole bands, a misaligned or
short stride, a launch refused.
*/
