#ifndef ROUTE_H
#define ROUTE_H

#include <stdbool.h>
#include <stdint.h>

#include "osmos/gpu/ops.h"

/* a decode's expert tables on the GPU, any family's (route_tok below) */
#define ROUTE_MAX_EXPERTS 1024
#define ROUTE_MAX_K 64
#define ROUTE_MAX_CHUNK 16 /* an entry's most rows (Q8_MAX_TOKENS an int8 decode's) */
/* exact upper bound on route_tok's non-zero entries: at most nk, and each entry past one per expert needs `chunk` picks */
static inline uint32_t route_tok_max_entries(uint32_t nk, uint32_t n_exp, uint32_t chunk)
{
  if (!n_exp || !chunk || nk <= n_exp)
    return nk;
  return n_exp + (nk - n_exp) / chunk;
}
bool route_tok(const int32_t *idx, const float *wtok, uint32_t n_tok, uint32_t k, uint32_t n_exp, uint32_t chunk,
               const void *const *tab, int32_t *gidx, int32_t *sidx, float *wsel, int32_t *cnt, int32_t *xrow,
               const void **wptr, int32_t *fault, void *stream);
/* ops_router_scored + route_tok in one launch: scores logits+bias per token (each wave a token: exact router.h bits),
   writes idx/wtok, and builds the route_tok tables in the same block */
bool route_tok_scored(const float *logits, const float *bias, uint32_t n_tok, uint32_t k, uint32_t n_exp, float scale,
                      OpsScore score, uint32_t chunk, const void *const *tab, int32_t *idx, float *wtok, int32_t *gidx,
                      int32_t *sidx, float *wsel, int32_t *cnt, int32_t *xrow, const void **wptr, int32_t *fault,
                      void *stream);
/* route_tok_scored with optional per-expert pick counts accumulated into picks[0 .. n_exp) (NULL: skipped) */
bool route_tok_scored_picks(const float *logits, const float *bias, uint32_t n_tok, uint32_t k, uint32_t n_exp,
                            float scale, OpsScore score, uint32_t chunk, const void *const *tab, int32_t *idx,
                            float *wtok, int32_t *gidx, int32_t *sidx, float *wsel, int32_t *cnt, int32_t *xrow,
                            const void **wptr, int32_t *fault, uint32_t *picks, void *stream);

#endif

/*
route_tok
  a decode's routed picks (idx/wtok: n_tok x k, each token's k experts distinct, < n_exp) as the expert matvecs' tables,
  no host between: the picks by expert ascending, an expert's tokens ascending - row r's token gidx[r] and weight
  wsel[r], pick m's row sidx[m]; the entries (each expert's rows in chunks of `chunk`, its full ones then the rest)
  cnt, xrow (its first row) and wptr (3 tables, n_tok x k apart: tab[i n_exp + e] - the membrane's addresses of expert
  e's gate, up, down, a device table [3][n_exp]) by count, the most first, experts ascending within one (0.18.1: an
  entry of more than c rows among the first n_tok x k / (c + 1) - q8_experts' by_count launches), then count 0 to
  n_tok x k (skipped entries).
  a pick out of range or twice in a token: *fault = 1 (the tables then not used). false, nothing queued, for k 0 or past
  ROUTE_MAX_K, n_exp past ROUTE_MAX_EXPERTS, chunk 0 or past ROUTE_MAX_CHUNK, n_tok 0.
  the tables q8_experts (osmos/gpu/q8.h, exact) and mv_group_tok read as they are.
*/
