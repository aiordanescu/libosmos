/* decode round execution: osmos_batch with KV-full draft-strip before Tier 4 eviction,
   0-ULP rejected-draft-safe sampling/verify, and drafter seeding (skipping ending reads_apart lanes) */
#include <stdio.h>
#include <string.h>

#include "multi.h"
#include "osmos/err.h"
#include "osmos/run/draft.h"

#define MAX_LANES OSMOS_MAX_LANES

typedef struct Entry
{
  Lane *ln;
  int off, k; /* its tokens in the step: off .. off + k (its token, then its k drafts) */
  int32_t pos;
} Entry;

typedef struct Settle
{
  int acc, keep;
  const char *end;
} Settle;

static void repack_batch(Entry *in, int nin, int32_t *toks, OsmosSeq **seqs, int *total_out)
{
  int total = 0;
  for (int j = 0; j < nin; j++)
  {
    const int len = in[j].k + 1;
    if (in[j].off != total)
      memmove(toks + total, toks + in[j].off, (size_t)len * sizeof *toks);
    in[j].off = total;
    for (int i = 0; i < len; i++)
      seqs[total + i] = in[j].ln->c->s;
    total += len;
  }
  *total_out = total;
}

/* run osmos_batch; on osmos_kv_full reclaim idle -> preempt reading -> strip optional drafts (k=0) -> Tier 4 victim */
static bool run_batch(Multi *m, Entry *in, int *nin_p, int32_t *toks, OsmosSeq **seqs, int *total_p)
{
  Server *sv = m->sv;
  char err[OSMOS_ERR] = "";
  for (;;)
  {
    if (osmos_batch(sv->e, seqs, toks, (uint32_t)*total_p, err))
      return true;
    if (osmos_kv_full(sv->e))
    {
      if (multi_reclaim_any(m, true, 0))
        continue;
      if (m->fatal)
        return false;
      /* drop optional speculative drafts across all lanes BEFORE killing any healthy ANSWERING lane */
      bool had_drafts = false;
      for (int j = 0; j < *nin_p; j++)
        if (in[j].k > 0)
          in[j].k = 0, had_drafts = true;
      if (had_drafts)
      {
        repack_batch(in, *nin_p, toks, seqs, total_p);
        continue;
      }
      int v = 0;
      for (int j = 1; j < *nin_p; j++)
        if (in[j].ln->used > in[v].ln->used)
          v = j;
      multi_refuse_kv_full(m, in[v].ln, -1);
      if (m->fatal)
        return false;
      for (int j = v; j + 1 < *nin_p; j++)
        in[j] = in[j + 1];
      (*nin_p)--;
      if (!*nin_p)
        return false;
      repack_batch(in, *nin_p, toks, seqs, total_p);
      continue;
    }
    for (int j = 0; j < *nin_p; j++)
    {
      snprintf(in[j].ln->c->err, sizeof in[j].ln->c->err, "%s", err);
      lane_fail(m, in[j].ln);
      if (m->fatal)
        break;
    }
    return false;
  }
}

bool multi_same_samp_params(const OsmosSampling *a, const OsmosSampling *b)
{
  return a->temperature == b->temperature && a->top_p == b->top_p && a->top_k == b->top_k && a->min_p == b->min_p;
}

/* sample/argmax a lane's rows 0..k; on multi-row failure (e.g. NaN/+inf in a rejected draft row), fall back row-by-row
   and stop at the first draft mismatch so rejected rows never poison a healthy lane (spec=1 == spec=0 0-ULP) */
static bool sample_lane_rows(Multi *m, const Entry *e, const int32_t *toks, int32_t *picks, bool batch_done)
{
  Server *sv = m->sv;
  Lane *ln = e->ln;
  const bool sampled = osmos_sampled(&ln->g.samp);
  bool batch_ok = batch_done;
  if (!batch_ok)
    batch_ok = sampled ? osmos_sample_batch(sv->e, (uint32_t)e->off, (uint32_t)e->k + 1, &ln->g.samp,
                                            (uint64_t)ln->c->held.n + 1, picks + e->off, ln->c->err)
                       : osmos_greedy(sv->e, (uint32_t)e->off, (uint32_t)e->k + 1, picks + e->off, ln->c->err);
  if (!batch_ok && e->k == 0)
    return false;
  for (int i = 0; i <= e->k; i++)
  {
    if (!batch_ok)
    {
      osmos_clear(ln->c->err);
      const bool rok = sampled ? osmos_sample_batch(sv->e, (uint32_t)(e->off + i), 1, &ln->g.samp,
                                                    (uint64_t)ln->c->held.n + 1 + (uint64_t)i, &picks[e->off + i],
                                                    ln->c->err)
                               : osmos_greedy(sv->e, (uint32_t)(e->off + i), 1, &picks[e->off + i], ln->c->err);
      if (!rok)
        return false;
    }
    if (!server_answer(sv, &ln->g.samp, &ln->c->held, toks + e->off, (uint32_t)i + 1, (uint32_t)(e->off + i),
                       &picks[e->off + i], ln->c->err))
      return false;
    if (i < e->k && picks[e->off + i] != toks[e->off + i + 1])
      break;
  }
  return true;
}

static bool settle_prepare(Multi *m, const Entry *e, const int32_t *toks, const int32_t *picks, Settle *st,
                           bool *emitted)
{
  Lane *ln = e->ln;
  const int32_t *dr = toks + e->off + 1, *pk = picks + e->off;
  int acc = 0;
  while (acc < e->k && pk[acc] == dr[acc])
    acc++;
  ln->drafted += e->k, ln->accepted += acc;
  int printed = 1;
  const char *end = NULL;
  for (int i = 1; i <= acc && !end; i++, printed++)
  {
    const int32_t x = toks[e->off + i];
    emit_tok_q(m, ln, x), ln->produced++, *emitted = true;
    end = server_eos(m->sv, x) ? "stop" : ln->produced >= ln->limit ? "length" : NULL;
  }
  int keep = end ? printed - 1 : acc + 1;
  if (end && e->k + 1 - keep == 1 && !oseq_reach(ln->c->s))
    keep++;
  if (!oseq_rollback(ln->c->s, (uint32_t)(e->k + 1 - keep)))
  {
    osmos_fail(ln->c->err, "rollback failed");
    lane_fail(m, ln);
    return false;
  }
  *st = (Settle){acc, keep, end};
  return true;
}

static void settle_finish(Multi *m, const Entry *e, const Settle *st, const int32_t *toks, const int32_t *picks,
                          bool *emitted)
{
  Lane *ln = e->ln;
  if (!ids_push_n(&ln->c->held, toks + e->off, (uint32_t)st->keep))
  {
    osmos_fail(ln->c->err, "out of memory");
    lane_fail(m, ln);
    return;
  }
  ln->t = picks[e->off + st->acc];
  if (st->end)
    lane_finish_q(m, ln, st->end), *emitted = true;
  else
    (void)multi_emit_pending(m, ln), *emitted = true;
}

void round_all(Multi *m)
{
  Server *sv = m->sv;
  OsmosSeq *seqs[MAX_LANES * (OSMOS_MAX_BLOCK + 1)];
  int32_t toks[MAX_LANES * (OSMOS_MAX_BLOCK + 1)], picks[MAX_LANES * (OSMOS_MAX_BLOCK + 1)];
  int32_t dr[MAX_LANES][OSMOS_MAX_BLOCK];
  float cf[MAX_LANES][OSMOS_MAX_BLOCK];
  Lane *go[MAX_LANES];
  int kd[MAX_LANES], cap[MAX_LANES], take[MAX_LANES];
  Entry in[MAX_LANES];
  int nin = 0, total = 0;
  uint32_t need1 = 0;

  round_ensure_decode_pages(m);
  if (m->fatal || m->stdout_closed)
    return;
  const int n = round_plan_lanes(m, go, dr, cf, kd, &need1);
  if (!n || m->fatal || m->stdout_closed)
    return;
  for (int j = 0; j < n; j++)
    cap[j] = go[j]->g.spec ? round_lane_cap(m, go[j], kd[j]) : 0;
  const uint32_t slack = (int)sv->round_tokens > n ? sv->round_tokens - (uint32_t)n : 0;
  draft_rank_alloc((uint32_t)n, kd, cap, cf[0], OSMOS_MAX_BLOCK, slack, take);
  round_trim_draft_pages(m, go, n, need1, cf, take);

  /* Stable-group lanes by sampling params (greedy first, then identical sampled groups, preserving relative lane
     order) so alternating greedy/sampled batches coalesce to the minimum number of GPU sampling launches */
  int order[MAX_LANES], n_ord = 0;
  bool placed[MAX_LANES] = {false};
  for (int j = 0; j < n; j++)
    if (!osmos_sampled(&go[j]->g.samp))
      order[n_ord++] = j, placed[j] = true;
  for (int j = 0; j < n; j++)
  {
    if (placed[j])
      continue;
    order[n_ord++] = j, placed[j] = true;
    for (int q = j + 1; q < n; q++)
      if (!placed[q] && multi_same_samp_params(&go[j]->g.samp, &go[q]->g.samp))
        order[n_ord++] = q, placed[q] = true;
  }
  for (int o = 0; o < n_ord; o++)
  {
    const int j = order[o];
    Lane *ln = go[j];
    const int k = take[j];
    in[nin++] = (Entry){ln, total, k, oseq_position(ln->c->s)};
    toks[total] = ln->t;
    if (k > 0)
      memcpy(toks + total + 1, dr[j], (size_t)k * sizeof *toks);
    for (int i = 0; i <= k; i++)
      seqs[total + i] = ln->c->s;
    total += k + 1;
  }
  if (!total || !run_batch(m, in, &nin, toks, seqs, &total))
    return;

  bool failed[MAX_LANES] = {false}, picked[MAX_LANES] = {false};
  /* coalesce every contiguous run of greedy lanes OR same-parameter sampled lanes into one GPU launch + host sync */
  for (int j = 0; j < nin;)
  {
    const bool sampled = osmos_sampled(&in[j].ln->g.samp);
    int end = j + 1;
    if (!sampled)
    {
      while (end < nin && !osmos_sampled(&in[end].ln->g.samp))
        end++;
      const uint32_t row0 = (uint32_t)in[j].off;
      const uint32_t rows = (uint32_t)(in[end - 1].off + in[end - 1].k + 1 - in[j].off);
      char gerr[OSMOS_ERR] = "";
      if (osmos_greedy(sv->e, row0, rows, picks + row0, gerr))
        for (int q = j; q < end; q++)
          picked[q] = true;
    }
    else
    {
      while (end < nin && osmos_sampled(&in[end].ln->g.samp) &&
             multi_same_samp_params(&in[j].ln->g.samp, &in[end].ln->g.samp))
        end++;
      if (end - j > 1)
      {
        uint64_t rseeds[MAX_LANES * (OSMOS_MAX_BLOCK + 1)], rpos[MAX_LANES * (OSMOS_MAX_BLOCK + 1)];
        const uint32_t row0 = (uint32_t)in[j].off;
        uint32_t nr = 0;
        for (int q = j; q < end; q++)
        {
          const uint64_t seed = in[q].ln->g.samp.seed, base = (uint64_t)in[q].ln->c->held.n + 1;
          for (int i = 0; i <= in[q].k; i++)
            rseeds[nr] = seed, rpos[nr] = base + (uint64_t)i, nr++;
        }
        char serr[OSMOS_ERR] = "";
        if (osmos_sample_rows(sv->e, row0, nr, &in[j].ln->g.samp, rseeds, rpos, picks + row0, serr))
          for (int q = j; q < end; q++)
            picked[q] = true;
      }
    }
    j = end;
  }
  for (int j = 0; j < nin; j++)
    if (!sample_lane_rows(m, &in[j], toks, picks, picked[j]))
    {
      failed[j] = true, lane_fail(m, in[j].ln);
      if (m->fatal)
        return;
    }

  const bool apart = osmos_reads_apart(sv->e);
  Settle st[MAX_LANES];
  OsmosSeq *seed_s[MAX_LANES];
  int32_t seed_from[MAX_LANES], seed_to[MAX_LANES];
  int seed_j[MAX_LANES], ns = 0;
  bool mid_emit = false;
  for (int j = 0; j < nin; j++)
  {
    Lane *ln = in[j].ln;
    if (failed[j] || !ln->g.spec)
      continue;
    if (!settle_prepare(m, &in[j], toks, picks, &st[j], &mid_emit))
    {
      failed[j] = true;
      if (m->fatal)
        return;
      continue;
    }
    /* 0-ULP perf win: skip drafter seeding on finishing lanes when osmos_reads_apart discards decoded state */
    const int32_t next_t = picks[in[j].off + st[j].acc];
    const bool will_end = st[j].end != NULL || server_eos(sv, next_t) || ln->produced + 1 >= ln->limit ||
                          (uint32_t)oseq_position(ln->c->s) + 1 >= sv->max_ctx;
    if (st[j].keep > 0 && !(will_end && apart))
      seed_j[ns] = j, seed_s[ns] = ln->c->s, seed_from[ns] = in[j].pos, seed_to[ns] = in[j].pos + st[j].keep, ns++;
  }
  if (mid_emit && !multi_flush(m))
    ns = 0; /* stdout gone: no seeding, but every lane's settle still finished below - its held tokens its KV's, as
               the slots' set-aside at the end reads them */
  char serr[OSMOS_ERR] = "";
  if (ns && !oseq_seed_all(seed_s, seed_from, seed_to, (uint32_t)ns, serr))
    for (int q = 0; q < ns; q++)
    {
      const int j = seed_j[q];
      if (!oseq_seed(seed_s[q], seed_from[q], seed_to[q], in[j].ln->c->err))
      {
        lane_fail(m, in[j].ln), failed[j] = true;
        if (m->fatal)
          return;
      }
    }
  bool end_emit = false;
  for (int j = 0; j < nin; j++)
  {
    Lane *ln = in[j].ln;
    if (failed[j])
      continue;
    if (ln->g.spec)
      settle_finish(m, &in[j], &st[j], toks, picks, &end_emit);
    else if (!ids_push(&ln->c->held, toks[in[j].off]))
      osmos_fail(ln->c->err, "out of memory"), lane_fail(m, ln);
    else
    {
      ln->t = picks[in[j].off];
      (void)multi_emit_pending(m, ln), end_emit = true;
    }
    if (m->fatal)
      return;
  }
  if (end_emit)
    (void)multi_flush(m);
}
