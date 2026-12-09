#ifndef OSMOS_MODEL_MROPE_H
#define OSMOS_MODEL_MROPE_H

#include <stdbool.h>
#include <stdint.h>

#define MROPE_AXES 3  /* a rotary position's: t, h, w */
#define MROPE_RING 32 /* a sequence's last cells' positions kept: a pooled block's members before its position and a
                         rollback's reach (a family's block - 1 + its most back: refused past it, mrope_fits) */

/* a sequence's last cells' rotary positions: cell c's at[c % MROPE_RING] (the MROPE_RING cells below its position) */
typedef struct MropeRing
{
  int32_t at[MROPE_RING][MROPE_AXES];
} MropeRing;

/* an image's merged grid: its rows in (t, h, w) raster order; 0, 0, 0 none (1-D: each row at a text position) */
typedef struct MropeGrid
{
  uint32_t t, h, w;
} MropeGrid;

/* a run's image rows: its tokens at .. at + n - 1, the image's rows from .. from + n - 1 */
typedef struct MropeSpan
{
  uint32_t at, n, from;
  MropeGrid grid;
} MropeSpan;

typedef int32_t MropePos[MROPE_AXES];

uint64_t mrope_rows(MropeGrid g);
bool mrope_fits(uint32_t block, uint32_t back);
int32_t mrope_text(const MropeRing *r, int32_t pos);
const char *mrope_run(const MropeRing *r, int32_t pos, uint32_t back, uint32_t n, const MropeSpan *sp, uint32_t k,
                      MropePos *out);
bool mrope_plain(const MropePos *p, int32_t c0, uint32_t n);
void mrope_keep(MropeRing *r, int32_t c0, const MropePos *p, uint32_t n);
void mrope_cells(const MropeRing *r, int32_t c0, uint32_t n, MropePos *out);
bool mrope_imrope(const int sections[4], uint32_t pairs, uint8_t *axis);

#endif

/*
mrope - a sequence's rotary positions with images in it (the vision contract: DESIGN.md, "image input")
  a text token's position is the one after the cell before it: 0 at cell 0, else the cell before's greatest axis + 1
  (all three axes that number - 1-D RoPE's, text's (c, c, c) while no image came before). an image's row r of a grid
  (t, h, w) is its origin + (r / (h w), r / w % h, r % w), the origin the text position at its first row - Qwen-VL's
  get_rope_index and llama.cpp's mtmd (pos_t p, pos_h p + y, pos_w p + x): the text after it goes on at the origin +
  max(t, h, w). a span continuing an image a step before cut (from > 0) takes its origin from the cell before it, that
  image's row from - 1. a cell's positions are a pure function of the cells before it, so a sequence keeps its last
  MROPE_RING alone: a load, a mark and a rollback leave them what they were at that position.

mrope_rows
  a grid's rows (t h w), 0 for none.

mrope_fits
  whether a ring holds what a family reads behind its position: a block's members before it (block - 1) past a
  rollback's back.

mrope_text
  the text position at cell pos (its cell before pos - 1 the ring's).

mrope_run
  a run's cells' positions: out[i] cell pos - back + i, i < back + n - the back cells below pos the ring's, then the
  run's n, each a text token's or a span's row's. sp: k spans, ascending, apart, within the run. NULL, or why: back
  past pos or the ring, a span out of order or past the run, its rows past its grid's, a continuation at cell 0 or not
  after its image's row from - 1.

mrope_plain
  whether cells c0 .. c0 + n - 1 are each at (c, c, c): text's alone (a family's text path, no table).

mrope_keep
  cells c0 .. c0 + n - 1 into the ring (the last MROPE_RING of them).

mrope_cells
  the ring's cells c0 .. c0 + n - 1 into out (each within its last MROPE_RING).

mrope_imrope
  llama.cpp's interleaved M-RoPE (IMROPE: Qwen3-VL's apply_interleaved_mrope): pair i's axis - sector i mod the
  sections' sum, h where sector % 3 == 1 below 3 sections[1], w where 2 below 3 sections[2], t where 0 below 3
  sections[0]. false when a pair falls to the fourth (its e axis: no family's image rows carry one).
*/
