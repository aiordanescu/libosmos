/* prompt piece reading, image span substitution with reusable scratch buffers, and mark-stop splits (serve.h) */
#include <stdlib.h>
#include <string.h>

#include "osmos/err.h"
#include "serve.h"

bool conv_piece_has_images(const Gen *g, uint32_t at, uint32_t k)
{
  for (uint32_t i = 0; i < g->n_img; i++)
  {
    const GenImage *m = &g->img[i];
    const uint32_t a = m->at > at ? m->at : at;
    const uint32_t e = m->at + m->im.rows < at + k ? m->at + m->im.rows : at + k;
    if (a < e)
      return true;
  }
  return false;
}

static uint32_t grow_cap(uint32_t cur, uint32_t need)
{
  uint32_t cap = cur ? cur : 256u;
  while (cap < need)
    cap = cap > UINT32_MAX / 2u ? need : cap * 2u;
  return cap;
}

static bool read_piece(Conv *c, const Server *sv, const Gen *g, uint32_t k, uint32_t n, bool seed)
{
  if (!k)
    return true;
  if (k > c->read_seqs_cap)
  {
    const uint32_t old_cap = c->read_seqs_cap, ncap = grow_cap(old_cap, k);
    OsmosSeq **nseq = realloc(c->read_seqs, (size_t)ncap * sizeof *nseq);
    if (!nseq)
      return osmos_fail(c->err, "out of memory"), false;
    if (!old_cap || nseq[0] != c->s)
      nseq[0] = NULL; /* force full refill below */
    else
      for (uint32_t i = old_cap; i < ncap; i++)
        nseq[i] = c->s;
    c->read_seqs = nseq, c->read_seqs_cap = ncap;
  }
  if (c->read_seqs[0] != c->s)
  {
    for (uint32_t i = 0; i < c->read_seqs_cap; i++)
      c->read_seqs[i] = c->s;
  }
  const int32_t *p = g->ids;
  const uint32_t at = c->held.n;
  bool ok;
  if (g->n_img && conv_piece_has_images(g, at, k))
  {
    if (k > c->read_toks_cap)
    {
      const uint32_t ncap = grow_cap(c->read_toks_cap, k);
      int32_t *nt = realloc(c->read_toks, (size_t)ncap * sizeof *nt);
      if (!nt)
        return osmos_fail(c->err, "out of memory"), false;
      c->read_toks = nt, c->read_toks_cap = ncap;
    }
    if (g->n_img > c->read_spans_cap)
    {
      const uint32_t ncap = grow_cap(c->read_spans_cap, g->n_img);
      OsmosSpan *ns = realloc(c->read_spans, (size_t)ncap * sizeof *ns);
      if (!ns)
        return osmos_fail(c->err, "out of memory"), false;
      c->read_spans = ns, c->read_spans_cap = ncap;
    }
    memcpy(c->read_toks, p + at, (size_t)k * sizeof *c->read_toks);
    uint32_t ns = 0;
    for (uint32_t i = 0; i < g->n_img; i++)
    {
      const GenImage *m = &g->img[i];
      const uint32_t a = m->at > at ? m->at : at;
      const uint32_t e = m->at + m->im.rows < at + k ? m->at + m->im.rows : at + k;
      if (a >= e)
        continue;
      for (uint32_t t = a; t < e; t++)
        c->read_toks[t - at] = m->pad;
      c->read_spans[ns++] = (OsmosSpan){a - at, e - a, a - m->at, &m->im};
    }
    ok = osmos_read_spans(sv->e, c->read_seqs, c->read_toks, k, c->read_spans, ns, c->err);
  }
  else
    ok = osmos_read(sv->e, c->read_seqs, p + at, k, c->err);
  if (ok && !ids_push_n(&c->held, p + at, k))
    return osmos_fail(c->err, "out of memory"), false;
  if (!ok)
    return false;
  c->prompt_len = c->held.n;
  const uint32_t back = sv->window ? sv->window + 1 : 0;
  const uint32_t lo = n > back && n - back > at ? n - back : at;
  return !seed || lo >= at + k || oseq_seed(c->s, (int32_t)lo, (int32_t)(at + k), c->err);
}

uint32_t conv_prompt_end(const Conv *c, uint32_t n, uint32_t mark)
{
  if (n <= 1)
    return n;
  uint32_t end = mark > c->held.n && mark < n - 1 ? mark : n;
  if (c->share > c->held.n && c->share < n - 1 && c->share < end)
    end = c->share;
  return end;
}

bool conv_prompt(Conv *c, const Server *sv, uint32_t n, uint32_t mark)
{
  const uint32_t end = conv_prompt_end(c, n, mark);
  if (oseq_prompt(c->s, end))
    return true;
  if (c->share && end == c->share)
  {
    c->share = 0; /* opportunistic shared-start stop inside a skipped reach: drop it before restarting */
    if (oseq_prompt(c->s, conv_prompt_end(c, n, mark)))
      return true;
  }
  c->via = "none"; /* too near a point taken part-way through a longer read (conv_read_point): read whole */
  if (!conv_restart(c, sv))
    return false;
  return oseq_prompt(c->s, conv_prompt_end(c, n, mark)) ||
         osmos_fail(c->err, "the prompt's end not past the conversation's");
}

/* a long read's progress, for a cancel to go back to: the state as the read left it, no stop made for it */
static void conv_read_point(Conv *c, uint32_t n)
{
  const uint32_t a = c->prompt.n > c->user.n ? c->prompt.n : c->user.n, last = c->read.n > a ? c->read.n : a;
  if (c->read_every && c->held.n < n - 1 && c->held.n >= last + c->read_every)
    conv_take_point(c, &c->read, "read's");
}

bool conv_read(Conv *c, const Server *sv, const Gen *g, uint32_t k, uint32_t n, uint32_t mark, bool seed,
               uint32_t *row)
{
  if (!k)
    return osmos_fail(c->err, "empty prompt read"), false;
  const bool apart = osmos_reads_apart(sv->e);
  const bool cache = !(c->no_cache || sv->no_cache_prompt);
  if (mark && mark < n - 1 && mark == c->prompt.n && mark != c->user.n)
  {
    const Point t = c->user;
    c->user = c->prompt, c->prompt = t, c->prompt.n = 0;
  }
  if (apart && cache && n > 1 && c->held.n == n - 1 && c->prompt.n != n - 1)
    conv_take_point(c, &c->prompt, "prompt's");
  const uint32_t end = c->held.n + k;
  uint32_t len = 0, at_end;
  /* the stops on the way, nearest first: the start shared with a kept conversation, the mark (either may be the other),
     then the token before the prompt's last */
  while ((at_end = conv_prompt_end(c, n, mark)) < n && at_end <= end)
  {
    len = at_end - c->held.n;
    if (!read_piece(c, sv, g, len, at_end, seed))
      return false;
    if (at_end == mark)
      conv_take_point(c, &c->user, "last user turn's");
    if (at_end == c->share)
      conv_keep_start(c, sv);
    if (!oseq_prompt(c->s, conv_prompt_end(c, n, mark)))
      return osmos_fail(c->err, "the prompt's end not past its mark"), false;
  }
  const bool need_prompt = apart && cache && n > 1 && n - 1 > c->held.n && n - 1 <= end;
  if (need_prompt && end == n && osmos_can_mark_back(sv->e))
  {
    const uint32_t at0 = c->held.n;
    len = end - at0;
    if (!read_piece(c, sv, g, len, at_end, false))
      return false;
    const uint32_t back = sv->window ? sv->window + 1 : 0;
    const uint32_t lo = at_end > back && at_end - back > at0 ? at_end - back : at0;
    if (seed && lo < n - 1 && !oseq_seed(c->s, (int32_t)lo, (int32_t)(n - 1), c->err))
      return false;
    conv_take_point_back(c, &c->prompt, 1, "prompt's");
    if (seed && lo < n && !oseq_seed(c->s, (int32_t)(n - 1), (int32_t)n, c->err))
      return false;
  }
  else
  {
    if (need_prompt)
    {
      len = n - 1 - c->held.n;
      if (!read_piece(c, sv, g, len, at_end, seed))
        return false;
      conv_take_point(c, &c->prompt, "prompt's");
    }
    if (c->held.n < end)
    {
      len = end - c->held.n;
      if (!read_piece(c, sv, g, len, at_end, seed))
        return false;
    }
  }
  *row = len - 1;
  if (cache)
    conv_read_point(c, n);
  return true;
}

static bool batch_phase(Conv **cs, const Gen *const *gs, const uint32_t *lens, uint32_t nb, const Server *sv,
                        bool record_rows, const bool *mark_back, uint32_t *row_out, char err[OSMOS_ERR])
{
  uint32_t total = 0;
  for (uint32_t i = 0; i < nb; i++)
    total += lens[i];
  if (!total)
    return true;
  Conv *scr = cs[0];
  if (total > scr->read_seqs_cap)
  {
    const uint32_t ncap = grow_cap(scr->read_seqs_cap, total);
    OsmosSeq **nseq = realloc(scr->read_seqs, (size_t)ncap * sizeof *nseq);
    if (!nseq)
      return osmos_fail(err, "out of memory"), false;
    nseq[0] = NULL; /* invalidate single-lane cache before further allocations can fail */
    scr->read_seqs = nseq, scr->read_seqs_cap = ncap;
  }
  if (total > scr->read_toks_cap)
  {
    const uint32_t ncap = grow_cap(scr->read_toks_cap, total);
    int32_t *nt = realloc(scr->read_toks, (size_t)ncap * sizeof *nt);
    if (!nt)
      return osmos_fail(err, "out of memory"), false;
    scr->read_toks = nt, scr->read_toks_cap = ncap;
  }
  uint32_t at0[OSMOS_MAX_RUNS], off = 0;
  for (uint32_t i = 0; i < nb; i++)
  {
    at0[i] = cs[i]->held.n;
    const uint32_t k = lens[i];
    if (!k)
      continue;
    for (uint32_t t = 0; t < k; t++)
      scr->read_seqs[off + t] = cs[i]->s;
    memcpy(scr->read_toks + off, gs[i]->ids + at0[i], (size_t)k * sizeof *scr->read_toks);
    if (record_rows && at0[i] + k == gs[i]->n)
      row_out[i] = off + k - 1;
    off += k;
  }
  const bool ok = osmos_read(sv->e, scr->read_seqs, scr->read_toks, total, err);
  /* invalidate single-lane seqs[] cache on scr so a later solo read_piece() refills every entry */
  scr->read_seqs[0] = NULL;
  if (!ok)
    return false;
  OsmosSeq *seed1_s[OSMOS_MAX_RUNS], *seed2_s[OSMOS_MAX_RUNS];
  int32_t seed1_lo[OSMOS_MAX_RUNS], seed1_hi[OSMOS_MAX_RUNS];
  int32_t seed2_lo[OSMOS_MAX_RUNS], seed2_hi[OSMOS_MAX_RUNS];
  uint32_t ns1 = 0, ns2 = 0;
  const uint32_t back = sv->window ? sv->window + 1 : 0;
  for (uint32_t i = 0; i < nb; i++)
  {
    const uint32_t k = lens[i];
    if (!k)
      continue;
    const uint32_t stop = conv_prompt_end(cs[i], gs[i]->n, gs[i]->mark);
    if (!ids_push_n(&cs[i]->held, gs[i]->ids + at0[i], k))
      return osmos_fail(err, "out of memory"), false;
    cs[i]->prompt_len = cs[i]->held.n;
    const uint32_t lo = stop > back && stop - back > at0[i] ? stop - back : at0[i];
    if (gs[i]->spec)
    {
      const bool mb = mark_back && mark_back[i];
      const uint32_t hi1 = mb ? gs[i]->n - 1 : at0[i] + k;
      if (lo < hi1)
        seed1_s[ns1] = cs[i]->s, seed1_lo[ns1] = (int32_t)lo, seed1_hi[ns1] = (int32_t)hi1, ns1++;
      if (mb && lo < gs[i]->n)
        seed2_s[ns2] = cs[i]->s, seed2_lo[ns2] = (int32_t)(gs[i]->n - 1), seed2_hi[ns2] = (int32_t)gs[i]->n, ns2++;
    }
  }
  if (ns1 && !oseq_seed_all(seed1_s, seed1_lo, seed1_hi, ns1, err))
    return false;
  if (mark_back)
    for (uint32_t i = 0; i < nb; i++)
      if (mark_back[i])
        conv_take_point_back(cs[i], &cs[i]->prompt, 1, "prompt's");
  return !ns2 || oseq_seed_all(seed2_s, seed2_lo, seed2_hi, ns2, err);
}

bool conv_read_batch(Conv **cs, const Gen *const *gs, const uint32_t *ks, uint32_t nb, const Server *sv,
                     uint32_t *row_out, char err[OSMOS_ERR])
{
  if (!nb || nb > OSMOS_MAX_RUNS)
    return osmos_fail(err, "invalid batch prefill lane count"), false;
  for (uint32_t i = 0; i < nb; i++)
    row_out[i] = UINT32_MAX;
  if (!osmos_reads_apart(sv->e))
    return batch_phase(cs, gs, ks, nb, sv, true, NULL, row_out, err);
  bool cache[OSMOS_MAX_RUNS] = {false}, mark_back[OSMOS_MAX_RUNS] = {false};
  bool any_mark_split = false;
  for (uint32_t i = 0; i < nb; i++)
  {
    const uint32_t held = cs[i]->held.n, n = gs[i]->n, end = held + ks[i];
    cache[i] = !(cs[i]->no_cache || sv->no_cache_prompt);
    if (cache[i] && n > 1 && held == n - 1 && cs[i]->prompt.n != n - 1)
      conv_take_point(cs[i], &cs[i]->prompt, "prompt's");
    if (cache[i] && end == n && n > 1 && held < n - 1)
      mark_back[i] = true, any_mark_split = true;
  }
  if (!any_mark_split || osmos_can_mark_back(sv->e))
  {
    if (!batch_phase(cs, gs, ks, nb, sv, true, any_mark_split ? mark_back : NULL, row_out, err))
      return false;
    for (uint32_t i = 0; i < nb; i++)
      if (cache[i])
        conv_read_point(cs[i], gs[i]->n);
    return true;
  }
  uint32_t k1[OSMOS_MAX_RUNS] = {0}, k2[OSMOS_MAX_RUNS] = {0};
  for (uint32_t i = 0; i < nb; i++)
  {
    const uint32_t held = cs[i]->held.n, n = gs[i]->n, end = held + ks[i];
    if (end == n && n > 1)
    {
      k1[i] = held < n - 1 ? (n - 1) - held : 0;
      k2[i] = 1;
    }
    else if (end == n && n == 1)
      k2[i] = 1;
    else
      k1[i] = ks[i];
  }
  if (!batch_phase(cs, gs, k1, nb, sv, false, NULL, row_out, err))
    return false;
  for (uint32_t i = 0; i < nb; i++)
    if (cache[i] && k2[i] && gs[i]->n > 1 && cs[i]->held.n == gs[i]->n - 1 && cs[i]->prompt.n != gs[i]->n - 1)
      conv_take_point(cs[i], &cs[i]->prompt, "prompt's");
  for (uint32_t i = 0; i < nb; i++)
    if (cache[i])
      conv_read_point(cs[i], gs[i]->n);
  return batch_phase(cs, gs, k2, nb, sv, true, NULL, row_out, err);
}
