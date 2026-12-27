/* pure-host safety, concurrency, 0-ULP determinism, fit-hint, vision-rows, and CLI tests for tools/serve/ */
#define _DEFAULT_SOURCE
#include <assert.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <signal.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <time.h>
#include <unistd.h>

#include "cli.h"
#include "fit_hint.h"
#include "multi.h"
#include "osmos/gpu/w4a4.h"
#include "osmos/err.h"
#include "osmos/mem/kv_pool.h"
#include "osmos/run/engine.h"
#include "osmos/run/fit.h"
#include "osmos/run/gpu.h"

/* ---- Mock GPU / Osmos / OsmosSeq engine for pure-host multi.c + round.c testing ---- */

struct Osmos
{
  bool apart;
  bool discrete; /* its own VRAM (osmos_discrete); false: a unified APU */
  uint32_t block;
  uint32_t kv_pages;
  uint32_t kv_page_tokens;
  uint32_t kv_used;
  bool kv_full;
  uint64_t budget;
  uint64_t room;
  /* fault/scenario injection */
  bool fail_draft_kv_full;
  bool fail_draft_dead_gpu;
  bool fail_reset_dead_gpu;
  bool fail_batch_kv_full_if_drafted;
  bool fail_batch_dead_gpu;
  bool inject_rejected_draft_nan;
  bool cut_stdout_on_drafted_batch; /* the first drafted batch points stdout at /dev/full: the round's flush fails */
  uint32_t pass_batch_reads;        /* multi-run reads let through before fail_batch_reads_kv_full starts */
  uint32_t fail_batch_reads_kv_full; /* then this many multi-run reads refused KV-full (a pool full no plan foresaw) */
  uint32_t read_delay_us;           /* optional mock prefill piece latency so stdin_reader queues sibling GENs */
  int32_t next_tok;
  int32_t draft_toks[OSMOS_MAX_BLOCK];
  int draft_cnt;
  /* optional scripted output & except tracking for thinking-budget tests */
  uint32_t vocab;
  const int32_t *script;
  uint32_t script_n, script_i;
  const int32_t *pos_script; /* if non-NULL, indexed by (last_row_pos[row] - pos_script_base) */
  uint32_t pos_script_n;
  int32_t pos_script_base;
  int32_t last_row_pos[OSMOS_MAX_LANES * (OSMOS_MAX_BLOCK + 1)];
  const int32_t *except_script;
  uint32_t except_script_n, except_script_i;
  uint32_t except_calls;
  int32_t last_except[SERVE_MAX_EOS + 1];
  uint32_t last_n_except;
  uint32_t max_batch_n;
  /* last batch bookkeeping */
  uint32_t last_n;
  bool last_was_batch;
  int32_t last_row_tok[OSMOS_MAX_LANES * (OSMOS_MAX_BLOCK + 1)];
  uint32_t seed_calls;
  uint32_t seed_all_calls;
  uint32_t read_calls;
  uint32_t max_read_runs;
  uint32_t max_read_n;
  uint32_t draft_calls;
  uint32_t greedy_calls;
  uint32_t sample_calls;
  uint32_t sample_rows_calls;
  bool saw_coalesced_3;
  uint64_t last_seeds[OSMOS_MAX_LANES * (OSMOS_MAX_BLOCK + 1)];
  uint64_t last_pos[OSMOS_MAX_LANES * (OSMOS_MAX_BLOCK + 1)];
  uint32_t last_sample_rows;
};

static bool g_mock_gpu_alive = true;

/* engine_create wrapped (the Makefile's --wrap): a setup failure injected on demand */
Engine *__real_engine_create(void (*idle_fn)(void *arg), void *idle_arg, int idle_ms);
static bool g_fail_engine_create;
Engine *__wrap_engine_create(void (*idle_fn)(void *arg), void *idle_arg, int idle_ms)
{
  return g_fail_engine_create ? NULL : __real_engine_create(idle_fn, idle_arg, idle_ms);
}

struct OsmosSeq
{
  Osmos *e;
  int32_t pos;
  uint32_t pages;
  uint32_t reach;
};

bool gpu_alive(void) { return g_mock_gpu_alive; }
bool gpu_sleep_on_waits(void) { return true; }
bool gpu_identity(char *out, size_t cap) { return snprintf(out, cap, "mock-gpu|gfx1151|107374182400") > 0; }
bool osmos_reads_apart(const Osmos *e) { return e && e->apart; }
bool osmos_can_mark_back(const Osmos *e) { return (void)e, false; }
bool osmos_whole(const Osmos *e) { return (void)e, true; }
bool osmos_discrete(const Osmos *e) { return e && e->discrete; }
uint32_t osmos_block(const Osmos *e) { return e ? e->block : 0; }
uint32_t osmos_round_tokens(const Osmos *e) { return (void)e, 64; }
uint32_t osmos_seed_window(const Osmos *e) { return (void)e, 0; }
bool osmos_kv_full(const Osmos *e) { return e && e->kv_full; }
bool osmos_sampled(const OsmosSampling *s) { return s && s->temperature > 0.0f; }

void osmos_stats(const Osmos *e, OsmosStats *s)
{
  memset(s, 0, sizeof *s);
  if (e)
    s->budget = e->budget, s->kv_pages = e->kv_pages, s->kv_used = e->kv_used, s->kv_page_tokens = e->kv_page_tokens;
}

struct OsmosModel
{
  OsmosFacts facts;
};

static struct
{
  uint32_t calls;
  uint64_t budgets[16];
  bool refuse_zero_int4;
  bool refuse_lanes; /* oseq_create refused (the room the experts left too small for a lane) */
  uint32_t lanes_made;
  uint64_t dense_bytes;
  uint64_t total_room;
} g_build_mock;

OsmosFacts osmos_facts(const OsmosModel *m)
{
  const OsmosFacts none = {0};
  return m ? m->facts : none;
}

bool osmos_machine_room(uint64_t ram_kept, uint64_t *bytes)
{
  (void)ram_kept;
  if (bytes)
    *bytes = g_build_mock.total_room;
  return true;
}

bool osmos_room(const Osmos *e, uint64_t *bytes)
{
  if (bytes)
    *bytes = e ? e->room : 0;
  return e != NULL;
}

Osmos *osmos_create(const OsmosModel *m, const OsmosOptions *o, char err[OSMOS_ERR])
{
  if (g_build_mock.calls < 16)
    g_build_mock.budgets[g_build_mock.calls] = o->budget;
  g_build_mock.calls++;
  if (m->facts.streams && o->int4 && !o->int4_dense && g_build_mock.refuse_zero_int4 && o->budget == 0)
    return osmos_fail(err, "--int4: budget leaves 0.00 GiB"), NULL;
  if (!m->facts.streams && o->budget != 0)
    return osmos_fail(err, "an option it does not take: budget"), NULL;
  Osmos *e = calloc(1, sizeof *e);
  if (!e)
    return osmos_fail(err, "out of memory"), NULL;
  e->kv_pages = 8, e->kv_page_tokens = 512;
  const uint64_t built = o->budget > g_build_mock.dense_bytes && o->budget != FIT_BUDGET_NOW
                             ? o->budget
                             : g_build_mock.dense_bytes;
  e->budget = built;
  e->room = g_build_mock.total_room > built ? g_build_mock.total_room - built : 0;
  return e;
}

void osmos_destroy(Osmos *e) { free(e); }

static uint32_t g_seq_reach = OSMOS_MAX_BLOCK; /* a sequence's rollback reach (Muse's: its ring slack, thousands) */

OsmosSeq *oseq_create(Osmos *e, char err[OSMOS_ERR])
{
  if (g_build_mock.refuse_lanes)
    return osmos_fail(err, "mockfam: a GPU allocation refused"), NULL;
  g_build_mock.lanes_made++;
  OsmosSeq *s = calloc(1, sizeof *s);
  if (s)
    s->e = e, s->reach = g_seq_reach;
  return s;
}

void oseq_destroy(OsmosSeq *s)
{
  if (!s)
    return;
  if (s->e && s->e->kv_used >= s->pages)
    s->e->kv_used -= s->pages;
  free(s);
}

static bool mock_reserve(OsmosSeq *s, uint64_t target_toks, char err[OSMOS_ERR])
{
  Osmos *e = s->e;
  if (!e->kv_pages)
    return true;
  const uint32_t want = kv_pages_for(target_toks, e->kv_page_tokens);
  if (want <= s->pages)
    return true;
  const uint32_t add = want - s->pages;
  if (e->kv_used + add > e->kv_pages)
  {
    e->kv_full = true;
    return osmos_fail(err, "KV cache pool full");
  }
  e->kv_used += add, s->pages = want;
  return true;
}

static void mock_trim(OsmosSeq *s)
{
  Osmos *e = s->e;
  if (!e->kv_pages)
    return;
  const uint32_t keep = kv_pages_for((uint64_t)s->pos, e->kv_page_tokens);
  if (keep < s->pages)
  {
    e->kv_used -= s->pages - keep;
    s->pages = keep;
  }
}

bool oseq_reset(OsmosSeq *s, char err[OSMOS_ERR])
{
  if (s && s->e && s->e->fail_reset_dead_gpu)
  {
    g_mock_gpu_alive = false;
    return osmos_fail(err, "injected GPU hang on reset");
  }
  if (s->e)
    s->e->kv_used -= s->pages;
  s->pos = 0, s->pages = 0;
  return true;
}

bool oseq_prompt(OsmosSeq *s, uint32_t end) { return s && (int32_t)end > s->pos; }

bool oseq_rollback(OsmosSeq *s, uint32_t n)
{
  if (!s || n > (uint32_t)s->pos)
    return false;
  s->pos -= (int32_t)n;
  mock_trim(s);
  return true;
}

uint32_t oseq_reach(const OsmosSeq *s) { return s ? s->reach : 0; }
int32_t oseq_position(const OsmosSeq *s) { return s ? s->pos : -1; }
uint32_t oseq_pages(const OsmosSeq *s) { return s ? s->pages : 0; }
uint64_t oseq_state_bytes(const OsmosSeq *s) { return (void)s, sizeof(int32_t); }
uint64_t oseq_mark_bytes(const OsmosSeq *s) { return (void)s, sizeof(int32_t); }
uint64_t oseq_mark_bytes_back(const OsmosSeq *s, uint32_t back) { return (void)back, oseq_mark_bytes(s); }

bool oseq_mark_save(const OsmosSeq *s, void *out, uint64_t bytes, char err[OSMOS_ERR])
{
  (void)err;
  if (bytes < sizeof(int32_t))
    return false;
  memcpy(out, &s->pos, sizeof(int32_t));
  return true;
}

bool oseq_mark_save_back(const OsmosSeq *s, uint32_t back, void *out, uint64_t bytes, char err[OSMOS_ERR])
{
  if (!back)
    return oseq_mark_save(s, out, bytes, err);
  if (!s || bytes < sizeof(int32_t) || (int32_t)back >= s->pos)
    return osmos_fail(err, "mark_save_back out of range");
  const int32_t pos = s->pos - (int32_t)back;
  memcpy(out, &pos, sizeof(int32_t));
  return true;
}

bool oseq_mark_load(OsmosSeq *s, const void *in, uint64_t bytes, char err[OSMOS_ERR])
{
  if (bytes < sizeof(int32_t))
    return false;
  int32_t p = 0;
  memcpy(&p, in, sizeof p);
  if (!mock_reserve(s, (uint64_t)p, err))
    return false;
  s->pos = p;
  mock_trim(s);
  return true;
}

bool oseq_save(const OsmosSeq *s, void *out, uint64_t bytes, char err[OSMOS_ERR]) { return oseq_mark_save(s, out, bytes, err); }
bool oseq_save_to(const OsmosSeq *s, StateSink sink, void *ctx, char err[OSMOS_ERR]) { (void)err; return sink(ctx, &s->pos, sizeof(int32_t)); }
bool oseq_load_from(OsmosSeq *s, uint64_t bytes, StateSource src, void *ctx, char err[OSMOS_ERR])
{
  int32_t p = 0;
  if (bytes != sizeof p || !src(ctx, &p, sizeof p))
    return false;
  return oseq_mark_load(s, &p, sizeof p, err);
}

bool osmos_read(Osmos *e, OsmosSeq *const *seqs, const int32_t *tokens, uint32_t n, char err[OSMOS_ERR])
{
  (void)tokens;
  e->kv_full = false;
  OsmosSeq *rs[OSMOS_MAX_RUNS];
  uint32_t rl[OSMOS_MAX_RUNS], nr = 0;
  for (uint32_t i = 0; i < n;)
  {
    uint32_t j = i + 1;
    while (j < n && seqs[j] == seqs[i])
      j++;
    assert(nr < OSMOS_MAX_RUNS);
    rs[nr] = seqs[i], rl[nr] = j - i, nr++;
    i = j;
  }
  if (nr > 1 && e->pass_batch_reads)
    e->pass_batch_reads--;
  else if (nr > 1 && e->fail_batch_reads_kv_full)
  {
    e->fail_batch_reads_kv_full--;
    e->kv_full = true;
    return osmos_fail(err, "KV cache pool full");
  }
  uint32_t saved_pages[OSMOS_MAX_RUNS];
  const uint32_t saved_used = e->kv_used;
  for (uint32_t r = 0; r < nr; r++)
    saved_pages[r] = rs[r]->pages;
  for (uint32_t r = 0; r < nr; r++)
    if (!mock_reserve(rs[r], (uint64_t)rs[r]->pos + rl[r], err))
    {
      for (uint32_t q = 0; q < r; q++)
        rs[q]->pages = saved_pages[q];
      e->kv_used = saved_used;
      return false;
    }
  if (e->read_delay_us)
  {
    struct timespec ts = {e->read_delay_us / 1000000u, (long)(e->read_delay_us % 1000000u) * 1000L};
    while (nanosleep(&ts, &ts) < 0 && errno == EINTR)
      ;
  }
  for (uint32_t r = 0; r < nr; r++)
    rs[r]->pos += (int32_t)rl[r];
  if (nr == 1 && n > 0 && n <= OSMOS_MAX_LANES * (OSMOS_MAX_BLOCK + 1))
    e->last_row_pos[n - 1] = rs[0]->pos;
  e->last_n = n;
  e->last_was_batch = false;
  e->read_calls++;
  if (nr > e->max_read_runs)
    e->max_read_runs = nr;
  if (n > e->max_read_n)
    e->max_read_n = n;
  return true;
}

bool osmos_read_spans(Osmos *e, OsmosSeq *const *seqs, const int32_t *tokens, uint32_t n, const OsmosSpan *spans,
                      uint32_t n_spans, char err[OSMOS_ERR])
{
  (void)spans, (void)n_spans;
  return osmos_read(e, seqs, tokens, n, err);
}

bool osmos_batch(Osmos *e, OsmosSeq *const *seqs, const int32_t *tokens, uint32_t n, char err[OSMOS_ERR])
{
  e->kv_full = false;
  for (uint32_t i = 1; e->cut_stdout_on_drafted_batch && i < n; i++)
    if (seqs[i] == seqs[i - 1])
    {
      const int full = open("/dev/full", O_WRONLY);
      assert(full >= 0 && dup2(full, STDOUT_FILENO) >= 0);
      close(full), e->cut_stdout_on_drafted_batch = false;
    }
  if (e->fail_batch_dead_gpu)
  {
    g_mock_gpu_alive = false;
    return osmos_fail(err, "injected GPU hang");
  }
  if (e->fail_batch_kv_full_if_drafted)
  {
    /* detect if any sequence has >1 token (drafts attached) */
    for (uint32_t i = 1; i < n; i++)
      if (seqs[i] == seqs[i - 1])
      {
        e->kv_full = true;
        return osmos_fail(err, "KV cache pool full (drafted batch)");
      }
  }
  /* count per-sequence additions */
  for (uint32_t i = 0; i < n;)
  {
    uint32_t j = i + 1;
    while (j < n && seqs[j] == seqs[i])
      j++;
    if (!mock_reserve(seqs[i], (uint64_t)seqs[i]->pos + (j - i), err))
      return false;
    i = j;
  }
  for (uint32_t i = 0; i < n; i++)
    seqs[i]->pos++, e->last_row_tok[i] = tokens[i], e->last_row_pos[i] = seqs[i]->pos;
  e->last_n = n;
  if (n > e->max_batch_n)
    e->max_batch_n = n;
  e->last_was_batch = true;
  return true;
}

static bool mock_pick_rows(Osmos *e, uint32_t row0, uint32_t rows, int32_t *ids, char err[OSMOS_ERR])
{
  for (uint32_t i = 0; i < rows; i++)
  {
    const uint32_t r = row0 + i;
    if (e->inject_rejected_draft_nan && e->last_was_batch && r == 1)
      return osmos_fail(err, "injected NaN on rejected draft row 1");
    if (e->pos_script)
    {
      const int32_t idx = e->last_row_pos[r] - e->pos_script_base;
      ids[i] = (idx >= 0 && (uint32_t)idx < e->pos_script_n) ? e->pos_script[idx] : e->next_tok;
    }
    else if (e->script && e->script_i < e->script_n)
      ids[i] = e->script[e->script_i++];
    else
      ids[i] = e->next_tok;
  }
  return true;
}

bool osmos_greedy(Osmos *e, uint32_t row0, uint32_t rows, int32_t *ids, char err[OSMOS_ERR])
{
  e->greedy_calls++;
  return mock_pick_rows(e, row0, rows, ids, err);
}

bool osmos_sample_batch(Osmos *e, uint32_t row0, uint32_t rows, const OsmosSampling *s, uint64_t pos0, int32_t *ids,
                        char err[OSMOS_ERR])
{
  (void)s, (void)pos0;
  e->sample_calls++;
  return mock_pick_rows(e, row0, rows, ids, err);
}

bool osmos_sample_rows(Osmos *e, uint32_t row0, uint32_t rows, const OsmosSampling *s, const uint64_t *seeds,
                       const uint64_t *pos, int32_t *ids, char err[OSMOS_ERR])
{
  (void)s;
  e->sample_rows_calls++;
  e->last_sample_rows = rows;
  if (rows <= OSMOS_MAX_LANES * (OSMOS_MAX_BLOCK + 1))
  {
    memcpy(e->last_seeds, seeds, rows * sizeof *seeds);
    memcpy(e->last_pos, pos, rows * sizeof *pos);
  }
  if (rows == 3 && seeds[0] == 11 && seeds[1] == 22 && seeds[2] == 33 && pos[0] >= 4 && pos[1] >= 4 && pos[2] >= 4)
    e->saw_coalesced_3 = true;
  return mock_pick_rows(e, row0, rows, ids, err);
}

bool osmos_sample_except(Osmos *e, uint32_t row, const OsmosSampling *s, uint64_t position, const int32_t *except,
                         uint32_t n, int32_t *id, char err[OSMOS_ERR])
{
  (void)row, (void)s, (void)position, (void)err;
  if (e)
  {
    e->except_calls++;
    e->last_n_except = n <= SERVE_MAX_EOS + 1 ? n : SERVE_MAX_EOS + 1;
    if (except && e->last_n_except)
      memcpy(e->last_except, except, e->last_n_except * sizeof *except);
    if (e->except_script && e->except_script_i < e->except_script_n)
    {
      *id = e->except_script[e->except_script_i++];
      return true;
    }
  }
  *id = 2;
  return true;
}

bool oseq_draft_ready(const OsmosSeq *s) { return s && s->e && s->e->block > 0; }

bool oseq_seed(OsmosSeq *s, int32_t from, int32_t to, char err[OSMOS_ERR])
{
  (void)from, (void)to, (void)err;
  if (s && s->e)
    s->e->seed_calls++;
  return true;
}

bool oseq_seed_all(OsmosSeq *const *s, const int32_t *from, const int32_t *to, uint32_t n, char err[OSMOS_ERR])
{
  (void)from, (void)to, (void)err;
  if (n && s[0] && s[0]->e)
    s[0]->e->seed_calls += n, s[0]->e->seed_all_calls += n;
  return true;
}

int oseq_draft(OsmosSeq *s, int32_t y, float conf_min, float cum_min, int32_t drafts[OSMOS_MAX_BLOCK],
               float conf[OSMOS_MAX_BLOCK], char err[OSMOS_ERR])
{
  (void)y, (void)conf_min, (void)cum_min;
  Osmos *e = s->e;
  e->kv_full = false;
  e->draft_calls++;
  if (e->fail_draft_dead_gpu)
  {
    g_mock_gpu_alive = false;
    osmos_fail(err, "injected GPU hang (draft)");
    return -1;
  }
  if (e->fail_draft_kv_full)
  {
    e->kv_full = true;
    osmos_fail(err, "KV cache pool full (draft)");
    return -1;
  }
  for (int i = 0; i < e->draft_cnt; i++)
    drafts[i] = e->draft_toks[i], conf[i] = 0.99f;
  return e->draft_cnt;
}

bool oseq_draft_all(OsmosSeq *const *s, const int32_t *y, uint32_t n, float conf_min, float cum_min,
                    int32_t (*drafts)[OSMOS_MAX_BLOCK], float (*conf)[OSMOS_MAX_BLOCK], int *counts,
                    char err[OSMOS_ERR])
{
  for (uint32_t i = 0; i < n; i++)
  {
    counts[i] = oseq_draft(s[i], y[i], conf_min, cum_min, drafts[i], conf[i], err);
    if (counts[i] < 0)
      return false;
  }
  return true;
}

/* ---- Temp directory helper with recursive cleanup ---- */

static void rm_rf(const char *path)
{
  DIR *d = opendir(path);
  if (!d)
  {
    (void)unlink(path);
    return;
  }
  char sub[PATH_MAX];
  for (struct dirent *de; (de = readdir(d));)
  {
    if (!strcmp(de->d_name, ".") || !strcmp(de->d_name, ".."))
      continue;
    snprintf(sub, sizeof sub, "%s/%s", path, de->d_name);
    struct stat st;
    if (lstat(sub, &st) == 0 && S_ISDIR(st.st_mode))
      rm_rf(sub);
    else
      (void)unlink(sub);
  }
  closedir(d);
  (void)rmdir(path);
}

/* ---- 1) CLI parser tests (S14, D6) ---- */

static void test_cli(void)
{
  ServeArgs a;
  char err[OSMOS_ERR] = "";
  char *ok1[] = {"osmos-serve", "--model=/tmp/m.gguf", "--drafter=inline", "--max-context=64k", "--max-tokens=4k",
                 "--parallel=4", "--eos=1,2", "--fit-cache=/tmp/fc", "--answer-after=#42", "--fill=0"};
  assert(serve_cli_parse((int)(sizeof ok1 / sizeof *ok1), ok1, &a, err));
  assert(!strcmp(a.model, "/tmp/m.gguf") && !strcmp(a.dspark, "inline"));
  assert(a.max_ctx == 65536 && a.max_tokens == 4096 && a.lanes == 4 && a.framed);
  assert(a.n_eos == 2 && a.eos[0] == 1 && a.eos[1] == 2 && !strcmp(a.fit_cache, "/tmp/fc") && a.ram_kept == 0);
  char *ok2[] = {"osmos-serve", "--model=/tmp/m.gguf", "--drafter=/tmp/df.gguf", "--drafter-feature=hc_mixed"};
  assert(serve_cli_parse((int)(sizeof ok2 / sizeof *ok2), ok2, &a, err) && !strcmp(a.drafter_feature, "hc_mixed"));
  char *ok3[] = {"osmos-serve", "--model", "/tmp/m.gguf", "--drafter-feature", "mean"};
  assert(serve_cli_parse((int)(sizeof ok3 / sizeof *ok3), ok3, &a, err) && !strcmp(a.drafter_feature, "mean"));
  char *ok4[] = {"osmos-serve", "--model", "/tmp/m.gguf", "--int4"};
  assert(serve_cli_parse((int)(sizeof ok4 / sizeof *ok4), ok4, &a, err) && a.int4 && !a.no_int8);
  char *ok5[] = {"osmos-serve", "--model", "/tmp/m.gguf", "--int4-dense"};
  assert(serve_cli_parse((int)(sizeof ok5 / sizeof *ok5), ok5, &a, err) && a.int4_dense && !a.int4 && !a.sf.shared);
  char *ok6[] = {"osmos-serve", "--model", "/tmp/m.gguf", "--slot-shared"};
  assert(serve_cli_parse((int)(sizeof ok6 / sizeof *ok6), ok6, &a, err) && a.sf.shared);
  assert(w4a4_mat_bytes(16, 32) == W4A4_SUBTILE_BYTES && w4a4_mat_bytes(6656, 19968) == (6656ull / 16) * (19968ull / 32) * 288ull);
  assert(w4a4_mat_bytes(15, 32) == 0 && w4a4_mat_bytes(16, 48) == 0 && w4a4_mat_bytes(0, 32) == 0);
  assert(w4a4_act_q_bytes(4, 96) == 4 * 48 && w4a4_act_sx_bytes(4, 96) == 4 * 3 * sizeof(float));
  assert(w4a4_act_q_bytes(4, 48) == 0 && w4a4_act_sx_bytes(0, 32) == 0);

  /* empty string, float narrowing, hex/whitespace, cross-flag violations */
  char *bad_cases[][8] = {
      {"osmos-serve", "--model=", NULL},
      {"osmos-serve", "--model", "/tmp/m.gguf", "--draft-cum", "1e-50", NULL},
      {"osmos-serve", "--model", "/tmp/m.gguf", "--recur", "/r", "--recur-passes", "2", "--recur-cd=1e-50"},
      {"osmos-serve", "--model", "/tmp/m.gguf", "--npu", "/n", "--npu-share", "0.99999999", NULL},
      {"osmos-serve", "--model", "/tmp/m.gguf", "--npu", "/n", "--npu-share", "1e-50", NULL},
      {"osmos-serve", "--model", "/tmp/m.gguf", "--recur", "/r", "--recur-passes", "9", NULL},
      {"osmos-serve", "--model", "/tmp/m.gguf", "--keep", "16", NULL},
      {"osmos-serve", "--model", "/tmp/m.gguf", "--answer-after", "#bad", NULL},
      {"osmos-serve", "--model", "/tmp/m.gguf", "--parallel", "8", "--max-tokens", "4", NULL},
      {"osmos-serve", "--model", "/tmp/m.gguf", "--fill", "0x8", NULL},
      {"osmos-serve", "--model", "/tmp/m.gguf", "--fill", " 8", NULL},
      {"osmos-serve", "--model", "/tmp/m.gguf", "--fill", "1e9", NULL},
      {"osmos-serve", "--model", "/tmp/m.gguf", "--budget", "1e-12", NULL},
      {"osmos-serve", "--model", "/tmp/m.gguf", "--kv-gb", "1e-12", NULL},
      {"osmos-serve", "--model", "/tmp/m.gguf", "--drafter-feature", "stream_mean", NULL},
      {"osmos-serve", "--model", "/tmp/m.gguf", "--drafter-feature=", NULL},
      {"osmos-serve", "--model", "/tmp/m.gguf", "--int4", "--no-int8", NULL},
      {"osmos-serve", "--model", "/tmp/m.gguf", "--int4-dense", "--no-int8", NULL},
      {"osmos-serve", "--model", "/tmp/m.gguf", "--int4", "--int4-dense", NULL},
      {"osmos-serve", "--model", "/tmp/m.gguf", "--stream-ngram", "--no-stream-ngram", NULL},
  };
  for (size_t i = 0; i < sizeof bad_cases / sizeof *bad_cases; i++)
  {
    int argc = 0;
    while (argc < 8 && bad_cases[i][argc])
      argc++;
    err[0] = '\0';
    assert(!serve_cli_parse(argc, bad_cases[i], &a, err) && err[0]);
  }
  /* 0.35.2: --help documents --draft-max 0..16 matching OSMOS_MAX_BLOCK (not stale 0..8) */
  {
    char hbuf[8192] = "";
    FILE *hf = fmemopen(hbuf, sizeof hbuf - 1, "w");
    assert(hf);
    serve_cli_print_help(hf);
    fclose(hf);
    assert(strstr(hbuf, "--draft-max") && strstr(hbuf, "(0..16;") && !strstr(hbuf, "(0..8;"));
    assert(strstr(hbuf, "--slot-shared"));
  }
  printf("  cli: --flag=value, k/m suffixes, narrowing, empty values, cross-flag rules ok\n");
}

/* ---- 2) Fit-hint cache hygiene tests (S11, D2 Option A) ---- */

static void test_fit_hint(void)
{
  char root[] = "/tmp/osmos-serve-test-fit-XXXXXX";
  assert(mkdtemp(root));
  char cache[PATH_MAX], model[PATH_MAX], model_dot[PATH_MAX], r5a[PATH_MAX], r5a_core[PATH_MAX], r5a_w[PATH_MAX];
  snprintf(cache, sizeof cache, "%s/cache", root);
  snprintf(model, sizeof model, "%s/model.gguf", root);
  snprintf(model_dot, sizeof model_dot, "%s/./model.gguf", root);
  snprintf(r5a, sizeof r5a, "%s/r5a", root);
  snprintf(r5a_core, sizeof r5a_core, "%s/r5a/core", root);
  snprintf(r5a_w, sizeof r5a_w, "%s/r5a/core/adapter.safetensors", root);
  FILE *f = fopen(model, "wb");
  assert(f && fwrite("GGUF", 1, 4, f) == 4 && fclose(f) == 0);
  assert(mkdir(r5a, 0700) == 0 && mkdir(r5a_core, 0700) == 0);
  f = fopen(r5a_w, "wb");
  assert(f && fwrite("abcd", 1, 4, f) == 4 && fclose(f) == 0);

  OsmosFiles f1 = {.model = model}, f1_dot = {.model = model_dot};
  OsmosOptions o = {.max_ctx = 4096, .max_tokens = 2048, .recur = r5a, .recur_passes = 2};
  char p1[PATH_MAX], p2[PATH_MAX], p3[PATH_MAX], p4[PATH_MAX];

  /* realpath canonicalization produces identical key */
  assert(serve_fit_hint_path(p1, sizeof p1, cache, "GPU-A|gfx1151|128G", &f1, &o, 2, NULL, 0));
  assert(serve_fit_hint_path(p2, sizeof p2, cache, "GPU-A|gfx1151|128G", &f1_dot, &o, 2, NULL, 0));
  assert(!strcmp(p1, p2));
  assert(strncmp(p1, cache, strlen(cache)) == 0);

  /* GPU identity change produces distinct key */
  assert(serve_fit_hint_path(p3, sizeof p3, cache, "GPU-B|gfx1100|24G", &f1, &o, 2, NULL, 0));
  assert(strcmp(p1, p3) != 0);

  /* --int4 toggle produces distinct fit-hint key */
  OsmosOptions o_i4 = o;
  o_i4.int4 = true;
  assert(serve_fit_hint_path(p3, sizeof p3, cache, "GPU-A|gfx1151|128G", &f1, &o_i4, 2, NULL, 0));
  assert(strcmp(p1, p3) != 0);
  /* --int4-dense (source-precision experts: other bytes) its own key apart from --int4's */
  char p_dense[PATH_MAX];
  OsmosOptions o_i4d = o_i4;
  o_i4d.int4_dense = true;
  assert(serve_fit_hint_path(p_dense, sizeof p_dense, cache, "GPU-A|gfx1151|128G", &f1, &o_i4d, 2, NULL, 0));
  assert(strcmp(p3, p_dense) != 0 && strcmp(p1, p_dense) != 0);

  /* --cpu-threads change produces distinct fit-hint key (P2-5) */
  {
    char p_cpu[PATH_MAX];
    OsmosOptions o_cpu = o;
    o_cpu.cpu_threads = 8;
    assert(serve_fit_hint_path(p_cpu, sizeof p_cpu, cache, "GPU-A|gfx1151|128G", &f1, &o_cpu, 2, NULL, 0));
    assert(strcmp(p1, p_cpu) != 0);
  }

  /* R5-A core/ subdir content change produces distinct key */
  f = fopen(r5a_w, "wb");
  assert(f && fwrite("abcdefgh", 1, 8, f) == 8 && fclose(f) == 0);
  assert(serve_fit_hint_path(p4, sizeof p4, cache, "GPU-A|gfx1151|128G", &f1, &o, 2, NULL, 0));
  assert(strcmp(p1, p4) != 0);

  /* durable v2 write + read round-trip */
  const FitHint w = {80ull << 30, 60ull << 30, 90ull << 30, 2ull << 30, false};
  FitHint r = {0};
  assert(serve_fit_hint_write(p1, &w));
  assert(serve_fit_hint_read(p1, &r));
  assert(r.dense_room == w.dense_room && r.budget == w.budget && r.start_room == w.start_room && r.room == w.room &&
         !r.capped);

  /* corrupted hint (bad checksum or dense_room==0) is rejected and unlinked */
  f = fopen(p1, "wb");
  assert(f && fputs("v2 0 1000 1000 100 0 0000000000000000\n", f) >= 0 && fclose(f) == 0);
  assert(!serve_fit_hint_read(p1, &r));
  assert(access(p1, F_OK) != 0);

  /* symlink rejected (O_NOFOLLOW) */
  char sym_target[PATH_MAX];
  snprintf(sym_target, sizeof sym_target, "%s/target", root);
  f = fopen(sym_target, "wb");
  assert(f && fputs("v2 1 1 1 1 0 0000000000000000\n", f) >= 0 && fclose(f) == 0);
  assert(symlink(sym_target, p1) == 0);
  assert(!serve_fit_hint_read(p1, &r));
  assert(access(sym_target, F_OK) == 0);
  (void)unlink(p1);

  /* stale .tmp (>1h) swept on serve_fit_hint_path, fresh .tmp preserved */
  char stale_tmp[PATH_MAX], fresh_tmp[PATH_MAX];
  snprintf(stale_tmp, sizeof stale_tmp, "%s/cache/osmos-fit-deadbeef.tmp", root);
  snprintf(fresh_tmp, sizeof fresh_tmp, "%s/cache/osmos-fit-cafebabe.tmp", root);
  f = fopen(stale_tmp, "wb");
  assert(f && fclose(f) == 0);
  f = fopen(fresh_tmp, "wb");
  assert(f && fclose(f) == 0);
  const struct timeval old[2] = {{time(NULL) - 7200, 0}, {time(NULL) - 7200, 0}};
  assert(utimes(stale_tmp, old) == 0);
  assert(serve_fit_hint_path(p1, sizeof p1, cache, "GPU-A|gfx1151|128G", &f1, &o, 2, NULL, 0));
  assert(access(stale_tmp, F_OK) != 0 && access(fresh_tmp, F_OK) == 0);

  /* a cache folder others may write is refused (a planted hint's budget never tried); ours, 0700, taken */
  char open_dir[PATH_MAX];
  snprintf(open_dir, sizeof open_dir, "%s/open", root);
  assert(mkdir(open_dir, 0700) == 0);
  const mode_t shared[] = {0777, 0770, 0702};
  for (size_t i = 0; i < sizeof shared / sizeof *shared; i++)
  {
    assert(chmod(open_dir, shared[i]) == 0);
    assert(!serve_fit_hint_path(p2, sizeof p2, open_dir, "GPU-A|gfx1151|128G", &f1, &o, 2, NULL, 0));
  }
  assert(chmod(open_dir, 0700) == 0);
  assert(serve_fit_hint_path(p2, sizeof p2, open_dir, "GPU-A|gfx1151|128G", &f1, &o, 2, NULL, 0));

  /* 0.31.3: trailing-slash symlink cache dir rejected; serve_vision_id fails closed on unreadable dir */
  char sym_dir[PATH_MAX], sym_dir_slash[PATH_MAX];
  snprintf(sym_dir, sizeof sym_dir, "%s/sym_cache", root);
  assert(symlink(open_dir, sym_dir) == 0);
  snprintf(sym_dir_slash, sizeof sym_dir_slash, "%s/sym_cache/", root);
  assert(!serve_fit_hint_path(p2, sizeof p2, sym_dir_slash, "GPU-A|gfx1151|128G", &f1, &o, 2, NULL, 0));
  uint64_t vid = 123;
  assert(serve_vision_id(NULL, 0, NULL, &vid) && vid == 0);
  if (geteuid() != 0)
  {
    char locked_dir[PATH_MAX];
    snprintf(locked_dir, sizeof locked_dir, "%s/locked_rows", root);
    assert(mkdir(locked_dir, 0700) == 0 && chmod(locked_dir, 0000) == 0);
    assert(!serve_vision_id(NULL, 0, locked_dir, &vid));
    assert(chmod(locked_dir, 0700) == 0);
  }

  rm_rf(root);
  printf("  fit_hint: XDG cache, realpath, GPU/R5-A key, v2 checksum, corrupt/symlink/stale-tmp, folder modes, vision_id ok\n");
}

/* ---- 3) Images .rows overflow/fstat DoS & refcounted zero-copy duplicate test (S12) ---- */

static void test_images_rows(void)
{
  char root[] = "/tmp/osmos-serve-test-img-XXXXXX";
  assert(mkdtemp(root));
  char err[OSMOS_ERR] = "";
  ImageSource bad_src = {0};
  assert(!images_rows_dir(&bad_src, "/tmp/does-not-exist-osmos-rows-dir", err) && err[0]);

  Images imgs = {0};
  imgs.cap_max = 16;
  assert(images_rows_dir(&imgs.src, root, err));

  /* crafted 28-byte .rows claiming huge rows (fstat mismatch rejects before malloc) */
  char bad_rows[PATH_MAX];
  snprintf(bad_rows, sizeof bad_rows, "%s/0000000000000001.rows", root);
  uint32_t bad_h[7] = {0x5752534fu, 1u, 1u, 100000u, 10000u, 1000000000u, 4u};
  FILE *f = fopen(bad_rows, "wb");
  assert(f && fwrite(bad_h, sizeof bad_h, 1, f) == 1 && fclose(f) == 0);
  OsmosImage im = {0};
  assert(!images_give(&imgs, 1, 1ull, "/unused", 4, &im, err) && err[0]);

  /* valid .rows + duplicate image in one GEN shares refcounted ServeRows without copy */
  char ok_rows[PATH_MAX];
  snprintf(ok_rows, sizeof ok_rows, "%s/0000000000000002.rows", root);
  uint32_t ok_h[7] = {0x5752534fu, 1u, 1u, 2u, 1u, 2u, 4u};
  float data[8] = {1, 2, 3, 4, 5, 6, 7, 8};
  f = fopen(ok_rows, "wb");
  assert(f && fwrite(ok_h, sizeof ok_h, 1, f) == 1 && fwrite(data, sizeof data, 1, f) == 1 && fclose(f) == 0);
  assert(images_give(&imgs, 7, 2ull, "/unused", 4, &im, err));
  assert(im.rows == 2 && im.embd == 4);

  char line[] = "GEN 4 rid=7 img=1:0000000000000002,4:0000000000000002 5,9,9,6,9,9,8";
  Gen g = {0};
  char why[256] = "";
  assert(gen_parse(line, &g, why, sizeof why));
  assert(images_take(&imgs, 7, &g, err));
  assert(g.n_img == 2 && g.img[0].rows == g.img[1].rows && g.img[0].rows_ref == g.img[1].rows_ref);
  assert(imgs.n == 0 && imgs.bytes == 0);
  gen_free(&g);

  /* P1-5: staged image byte cap + orphan eviction (other rids evicted oldest-first; single rid past cap fails closed) */
  /* a request's images at the default token cap: as many at Muse's 4096 as 0.36.0 staged at 1024 (19 of 6656 wide) */
  _Static_assert(SERVE_IMG_BYTES_MAX / (4096ull * 6656 * sizeof(float)) >= (512ull << 20) / (1024ull * 6656 * sizeof(float)),
                 "Muse's default images staged");
  imgs.bytes_max = 64; /* 2 images of 2*4*4 = 32 bytes each */
  assert(images_give(&imgs, 10, 2ull, "/unused", 4, &im, err) && imgs.n == 1 && imgs.bytes == 32);
  assert(images_give(&imgs, 11, 2ull, "/unused", 4, &im, err) && imgs.n == 2 && imgs.bytes == 64);
  /* staging rid=12 must evict oldest orphan rid=10, keeping rid=11 and rid=12 within 64 bytes */
  assert(images_give(&imgs, 12, 2ull, "/unused", 4, &im, err) && imgs.n == 2 && imgs.bytes == 64);
  char ok_rows3[PATH_MAX];
  snprintf(ok_rows3, sizeof ok_rows3, "%s/0000000000000003.rows", root);
  f = fopen(ok_rows3, "wb");
  assert(f && fwrite(ok_h, sizeof ok_h, 1, f) == 1 && fwrite(data, sizeof data, 1, f) == 1 && fclose(f) == 0);
  char ok_rows4[PATH_MAX];
  snprintf(ok_rows4, sizeof ok_rows4, "%s/0000000000000004.rows", root);
  f = fopen(ok_rows4, "wb");
  assert(f && fwrite(ok_h, sizeof ok_h, 1, f) == 1 && fwrite(data, sizeof data, 1, f) == 1 && fclose(f) == 0);
  /* single rid=12 staging a 2nd image evicts rid=11; staging a 3rd image for rid=12 alone exceeds 64B and fails closed */
  assert(images_give(&imgs, 12, 3ull, "/unused", 4, &im, err) && imgs.n == 2 && imgs.bytes == 64);
  assert(!images_give(&imgs, 12, 4ull, "/unused", 4, &im, err) && imgs.n == 2 && imgs.bytes == 64);
  images_drop_all(&imgs);
  assert(imgs.n == 0 && imgs.bytes == 0);
  images_destroy(&imgs);
  rm_rf(root);
  printf("  images: upfront dir check, .rows fstat/overflow guard, byte cap + orphan eviction, zero-copy duplicate ok\n");
}

/* ---- 4) Full multithreaded serve_multi_fd() + round.c tests under ASan/TSan (S2, S4, S5, S6, S9, S10) ---- */

typedef struct PipeDriver
{
  int in_wfd;
  int out_rfd;
  const char *in_bytes;
  size_t in_len;
  const char *after_marker; /* optional: write `after_bytes` once `after_marker` appears in stdout */
  const char *after_bytes;
  int want_dones;
  int want_errs;
  char *out_buf;
  size_t out_len;
} PipeDriver;

static int count_line_prefix(const char *s, size_t n, const char *pfx)
{
  const size_t pl = strlen(pfx);
  int cnt = 0;
  size_t i = 0;
  while (i < n)
  {
    const char *nl = memchr(s + i, '\n', n - i);
    if (!nl)
      break;
    const size_t ll = (size_t)(nl - (s + i));
    if (ll >= pl && memcmp(s + i, pfx, pl) == 0)
      cnt++;
    i = (size_t)(nl - s) + 1;
  }
  return cnt;
}

/* the whole of s; a server that has already exited reads no more, and that ends it */
static void pipe_send(int fd, const char *s, size_t n)
{
  while (n)
  {
    const ssize_t w = write(fd, s, n);
    if (w > 0)
      s += w, n -= (size_t)w;
    else if (w < 0 && errno != EAGAIN && errno != EINTR)
    {
      assert(errno == EPIPE);
      return;
    }
  }
}

static void *pipe_driver_thread(void *arg)
{
  PipeDriver *d = arg;
  /* write initial batch of commands (may block on pipe if backpressure kicks in, so keep reads interleaved via poll) */
  size_t woff = 0, cap = 4096;
  d->out_buf = malloc(cap);
  assert(d->out_buf);
  d->out_buf[0] = '\0';
  d->out_len = 0;
  bool quit_sent = false, after_sent = false;
  const int fl = fcntl(d->in_wfd, F_GETFL, 0);
  assert(fl >= 0 && fcntl(d->in_wfd, F_SETFL, fl | O_NONBLOCK) == 0);
  for (;;)
  {
    if (woff < d->in_len)
    {
      const ssize_t w = write(d->in_wfd, d->in_bytes + woff, d->in_len - woff);
      if (w > 0)
        woff += (size_t)w;
    }
    else if (!after_sent && d->after_marker && d->after_bytes && strstr(d->out_buf, d->after_marker))
    {
      pipe_send(d->in_wfd, d->after_bytes, strlen(d->after_bytes));
      after_sent = true;
    }
    else if (!quit_sent && (!d->after_marker || after_sent) &&
             count_line_prefix(d->out_buf, d->out_len, "DONE ") >= d->want_dones &&
             count_line_prefix(d->out_buf, d->out_len, "ERR ") >= d->want_errs)
    {
      pipe_send(d->in_wfd, "QUIT\n", 5);
      quit_sent = true;
      close(d->in_wfd), d->in_wfd = -1;
    }
    if (d->out_len + 4096 > cap)
    {
      cap *= 2;
      d->out_buf = realloc(d->out_buf, cap);
      assert(d->out_buf);
    }
    const ssize_t r = read(d->out_rfd, d->out_buf + d->out_len, cap - d->out_len - 1);
    if (r < 0 && errno == EINTR)
      continue;
    if (r <= 0)
      break;
    d->out_len += (size_t)r;
    d->out_buf[d->out_len] = '\0';
  }
  if (d->in_wfd >= 0)
    close(d->in_wfd), d->in_wfd = -1;
  close(d->out_rfd), d->out_rfd = -1;
  return NULL;
}

static Slots *g_session_slots;      /* the store run_session's lanes share (NULL: none) */
static bool g_session_slot_shared; /* opt-in --slot-shared for run_session */
static bool g_session_no_cache;    /* opt-in --no-cache-prompt for run_session */

static char *run_session_after(Osmos *eng, int lanes, bool framed, const char *rows_dir, const char *in_bytes,
                               size_t in_len, const char *after_marker, const char *after_bytes, int want_dones,
                               int want_errs, int *rc_out, uint32_t *leftover_imgs)
{
  Server sv = {0};
  sv.e = eng, sv.max_ctx = 4096, sv.max_tokens = 1024, sv.round_tokens = 64, sv.vocab = eng->vocab;
  sv.whole = true, sv.discrete = eng->discrete, sv.kv_pages = eng->kv_pages, sv.kv_page_tokens = eng->kv_page_tokens;
  sv.eos[0] = 1, sv.n_eos = 1, sv.embd = 4, sv.slots = g_session_slots, sv.slot_shared = g_session_slot_shared;
  sv.no_cache_prompt = g_session_no_cache;
  if (rows_dir)
  {
    char ierr[OSMOS_ERR] = "";
    sv.img.cap_max = 16;
    assert(images_rows_dir(&sv.img.src, rows_dir, ierr));
  }

  Conv *conv = calloc((size_t)lanes, sizeof *conv);
  assert(conv);
  for (int i = 0; i < lanes; i++)
    assert(conv_create(&conv[i], &sv));

  int in_pipe[2], out_pipe[2];
  assert(pipe(in_pipe) == 0 && pipe(out_pipe) == 0);
  /* pre-fill kernel pipe buffer synchronously so short multi-line batches are already readable at t=0 */
  const int wfl = fcntl(in_pipe[1], F_GETFL, 0);
  assert(wfl >= 0 && fcntl(in_pipe[1], F_SETFL, wfl | O_NONBLOCK) == 0);
  size_t pre = 0;
  while (pre < in_len)
  {
    const ssize_t w = write(in_pipe[1], in_bytes + pre, in_len - pre);
    if (w > 0)
      pre += (size_t)w;
    else if (w < 0 && errno == EINTR)
      continue;
    else
      break;
  }

  fflush(stdout);
  const int saved_out = dup(STDOUT_FILENO);
  assert(saved_out >= 0 && dup2(out_pipe[1], STDOUT_FILENO) >= 0);
  close(out_pipe[1]);

  PipeDriver drv = {in_pipe[1], out_pipe[0], in_bytes + pre, in_len - pre, after_marker, after_bytes, want_dones,
                    want_errs,  NULL,        0};
  pthread_t dth;
  assert(pthread_create(&dth, NULL, pipe_driver_thread, &drv) == 0);

  const int rc = serve_multi_fd(&sv, conv, lanes, framed, in_pipe[0], false);
  fflush(stdout);
  assert(dup2(saved_out, STDOUT_FILENO) >= 0);
  close(saved_out), close(in_pipe[0]);
  pthread_join(dth, NULL);
  if (rc_out)
    *rc_out = rc;
  if (leftover_imgs)
    *leftover_imgs = sv.img.n;

  for (int i = 0; i < lanes; i++)
    conv_destroy(&conv[i]);
  free(conv);
  images_destroy(&sv.img);
  return drv.out_buf;
}

static char *run_session_ex(Osmos *eng, int lanes, bool framed, const char *rows_dir, const char *in_bytes,
                            size_t in_len, int want_dones, int want_errs, int *rc_out, uint32_t *leftover_imgs)
{
  return run_session_after(eng, lanes, framed, rows_dir, in_bytes, in_len, NULL, NULL, want_dones, want_errs, rc_out,
                           leftover_imgs);
}

static char *run_session(Osmos *eng, int lanes, bool framed, const char *in_bytes, size_t in_len, int want_dones,
                         int want_errs, int *rc_out)
{
  return run_session_ex(eng, lanes, framed, NULL, in_bytes, in_len, want_dones, want_errs, rc_out, NULL);
}

/* two lanes admitted together, their prompts alike for the first 300 tokens: the second stops there beside the first's
   read (never in one batch past it), the start is kept once, and a third prompt takes it back */
static void test_shared_start_lanes(void)
{
  char err[OSMOS_ERR] = "";
  SlotsOptions so = {NULL, 4, 1 << 20, 0, 16, 0, 42, false};
  g_session_slots = slots_create(&so, err);
  assert(g_session_slots);
  Osmos eng = {.apart = true, .block = 0, .kv_pages = 16, .kv_page_tokens = 512, .next_tok = 1};
  char buf[8192];
  size_t n = 0;
  int32_t start[300];
  for (int rid = 1; rid <= 2; rid++)
  {
    n += (size_t)snprintf(buf + n, sizeof buf - n, "GEN 1 rid=%d ", rid);
    for (int t = 0; t < 400; t++)
    {
      const int32_t id = t < 300 ? 5 + t : 1000 * rid + t;
      if (t < 300)
        start[t] = id;
      n += (size_t)snprintf(buf + n, sizeof buf - n, "%s%d", t ? "," : "", id);
    }
    n += (size_t)snprintf(buf + n, sizeof buf - n, "\n");
  }
  /* opt-in default (slot_shared = false): neither lane stops to keep the shared prefix */
  int rc = -1;
  g_session_slot_shared = false;
  char *out_off = run_session(&eng, 2, true, buf, n, 2, 0, &rc);
  assert(rc == 0 && strstr(out_off, "DONE 1 ") && strstr(out_off, "DONE 2 "));
  assert(count_line_prefix(out_off, strlen(out_off), "NOTE conv: 300 tokens shared with another conversation") == 0);
  uint32_t len = 0;
  assert(slots_find(g_session_slots, start, 300, 299, &len) < 0);
  free(out_off);

  /* opt-in enabled (--slot-shared): second stops at 300 beside the first, kept once */
  rc = -1;
  g_session_slot_shared = true;
  char *out_s = run_session(&eng, 2, true, buf, n, 2, 0, &rc);
  assert(rc == 0 && strstr(out_s, "DONE 1 ") && strstr(out_s, "DONE 2 "));
  assert(count_line_prefix(out_s, strlen(out_s), "NOTE conv: 300 tokens shared with another conversation") == 1);
  assert(slots_find(g_session_slots, start, 300, 299, &len) >= 0 && len == 300);
  free(out_s);
  slots_destroy(g_session_slots);
  g_session_slots = NULL, g_session_slot_shared = false;
}

static void test_multi_and_round(void)
{
  /* A) S2 spoofed \x01ERR + S9 unframed IMG rid=5 + framed NUL IMG rid=77 + backpressure burst */
  {
    Osmos eng = {.apart = true, .block = 0, .kv_pages = 8, .kv_page_tokens = 512, .next_tok = 1};
    char buf[8192];
    size_t n = 0;
    /* S2: attempt to spoof ERR 99 via \x01ERR */
    n += (size_t)snprintf(buf + n, sizeof buf - n, "\x01" "ERR 99 spoofed\n");
    /* S9: NUL byte inside framed IMG rid=77 must emit framed ERR 77 */
    memcpy(buf + n, "IMG rid=77 0123456789abcdef /tmp/x\0y\n", 37), n += 37;
    /* S4: burst 80 GEN requests (> SERVE_LINE_Q_MAX=64) to exercise condvar backpressure */
    for (int i = 1; i <= 80; i++)
      n += (size_t)snprintf(buf + n, sizeof buf - n, "GEN 1 rid=%d 5,6,7\n", i);

    int rc = -1;
    char *out_s = run_session(&eng, 2, true, buf, n, 80, 2, &rc);
    assert(rc == 0);
    assert(strstr(out_s, "READY 4096 stop multi=2\n") != NULL);
    assert(strstr(out_s, "\nERR 99 spoofed") == NULL); /* S2: spoofing blocked */
    assert(strstr(out_s, "ERR unsupported command '?ERR 99 spoofed'") != NULL);
    assert(strstr(out_s, "ERR 77 NUL byte in command line") != NULL); /* S9: framed IMG error carries rid */
    assert(strstr(out_s, "DONE 80 1 3 ") != NULL);
    assert(strstr(out_s, " inf ") == NULL && strstr(out_s, " nan ") == NULL);
    free(out_s);

    /* unframed IMG rid=5 must emit unframed ERR (not ERR 5) */
    const char *u_in = "IMG rid=5 0123456789abcdef /tmp/x\n";
    out_s = run_session(&eng, 1, false, u_in, strlen(u_in), 0, 1, &rc);
    assert(rc == 0);
    assert(strstr(out_s, "ERR 5 ") == NULL && strstr(out_s, "ERR IMG's rid=") != NULL);
    free(out_s);
  }

  /* B) S10: two 512-token boundary prompts on 2-page KV pool must queue lane 2, never Tier-4 kill */
  {
    Osmos eng = {.apart = true, .block = 0, .kv_pages = 2, .kv_page_tokens = 512, .next_tok = 1};
    char p512[4096] = "";
    size_t pn = 0;
    for (int i = 0; i < 512; i++)
      pn += (size_t)snprintf(p512 + pn, sizeof p512 - pn, "%s%d", i ? "," : "", (i % 9) + 2);
    char *in_s = malloc(12000);
    assert(in_s);
    const int w = snprintf(in_s, 12000, "GEN 2 rid=1 %s\nGEN 2 rid=2 %s\n", p512, p512);
    int rc = -1;
    char *out_s = run_session(&eng, 2, true, in_s, (size_t)w, 2, 0, &rc);
    assert(rc == 0);
    assert(strstr(out_s, "KV cache pool full") == NULL);
    assert(strstr(out_s, "DONE 1 ") != NULL && strstr(out_s, "DONE 2 ") != NULL);
    free(in_s), free(out_s);
  }

  /* C) S5: rejected draft row NaN must NOT kill lane (spec=1 == spec=0 0-ULP);
        0.31.3: final-token draft cap skips drafter pass when only 1 token remains (GEN 2);
        and finishing reads_apart lane skips oseq_seed_all! */
  {
    /* final-token cap: GEN 2 produces token 1 at prefill, leaving 1 token (anchor alone suffices -> 0 draft calls) */
    Osmos eng2 = {.apart = true,
                  .block = 2,
                  .kv_pages = 8,
                  .kv_page_tokens = 512,
                  .next_tok = 99,
                  .draft_toks = {10, 20},
                  .draft_cnt = 2};
    const char *in_g2 = "GEN 2 rid=1 spec=1 5,6,7\n";
    int rc = -1;
    char *out_s = run_session(&eng2, 1, true, in_g2, strlen(in_g2), 1, 0, &rc);
    assert(rc == 0 && strstr(out_s, "ERR ") == NULL && strstr(out_s, "DONE 1 2 3 ") != NULL && eng2.draft_calls == 0);
    free(out_s);

    Osmos eng = {.apart = true,
                 .block = 2,
                 .kv_pages = 8,
                 .kv_page_tokens = 512,
                 .inject_rejected_draft_nan = true,
                 .next_tok = 99, /* mismatches draft 10 on row 0; row 1 injects NaN */
                 .draft_toks = {10, 20},
                 .draft_cnt = 2};
    const char *in_s = "GEN 3 rid=1 spec=1 5,6,7\n";
    out_s = run_session(&eng, 1, true, in_s, strlen(in_s), 1, 0, &rc);
    assert(rc == 0 && eng.draft_calls == 1);
    assert(strstr(out_s, "ERR ") == NULL);
    assert(strstr(out_s, "T 1 99\n") != NULL);
    assert(strstr(out_s, "DONE 1 3 3 ") != NULL);
    free(out_s);

    /* verify reads_apart finishing lane skips decode oseq_seed_all, while !apart skips redundant n-1 prompt split */
    Osmos eng_apart = {.apart = true,
                       .block = 2,
                       .kv_pages = 8,
                       .kv_page_tokens = 512,
                       .next_tok = 7,
                       .draft_toks = {7, 8},
                       .draft_cnt = 1};
    out_s = run_session(&eng_apart, 1, true, in_s, strlen(in_s), 1, 0, &rc);
    assert(rc == 0 && strstr(out_s, "DONE 1 3 3 ") != NULL && eng_apart.draft_calls == 1);
    assert(eng_apart.read_calls == 2 && eng_apart.seed_all_calls == 0);
    free(out_s);

    Osmos eng_same = eng_apart;
    eng_same.apart = false, eng_same.seed_calls = 0, eng_same.seed_all_calls = 0, eng_same.read_calls = 0,
    eng_same.draft_calls = 0;
    out_s = run_session(&eng_same, 1, true, in_s, strlen(in_s), 1, 0, &rc);
    assert(rc == 0 && strstr(out_s, "DONE 1 3 3 ") != NULL && eng_same.draft_calls == 1);
    assert(eng_same.read_calls == 1 && eng_same.seed_all_calls == 1);
    free(out_s);
  }

  /* D) S6 (draft kv_full degrades to k=0) & S10 (batch kv_full strips drafts before Tier 4 eviction) */
  {
    Osmos eng_df = {.apart = true,
                    .block = 2,
                    .kv_pages = 8,
                    .kv_page_tokens = 512,
                    .fail_draft_kv_full = true,
                    .next_tok = 7,
                    .draft_toks = {7, 8},
                    .draft_cnt = 2};
    const char *in_s = "GEN 3 rid=1 spec=1 5,6,7\n";
    int rc = -1;
    char *out_s = run_session(&eng_df, 1, true, in_s, strlen(in_s), 1, 0, &rc);
    assert(rc == 0 && strstr(out_s, "ERR ") == NULL && strstr(out_s, "DONE 1 3 3 ") != NULL);
    free(out_s);

    Osmos eng_bf = {.apart = true,
                    .block = 2,
                    .kv_pages = 8,
                    .kv_page_tokens = 512,
                    .fail_batch_kv_full_if_drafted = true,
                    .next_tok = 7,
                    .draft_toks = {7, 8},
                    .draft_cnt = 2};
    out_s = run_session(&eng_bf, 1, true, in_s, strlen(in_s), 1, 0, &rc);
    assert(rc == 0 && strstr(out_s, "ERR ") == NULL && strstr(out_s, "DONE 1 3 3 ") != NULL);
    free(out_s);
  }

  /* E) SRPT prefill scheduler: equal multi-chunk cold prompts finish sequentially (no round-robin TTFT penalty),
        shorter prompts still jump ahead of long prompts, and oldest READING lane is never starved */
  {
    /* build 4 distinct 2500-token prompts (3 pieces each at max_tokens=1024) */
    char *p2500[4];
    size_t cap = 4 * 12000;
    char *in_s = malloc(cap);
    assert(in_s);
    size_t off = 0;
    for (int r = 0; r < 4; r++)
    {
      p2500[r] = malloc(12000);
      assert(p2500[r]);
      size_t pn = (size_t)snprintf(p2500[r], 12000, "%d", 100 + r);
      for (int i = 1; i < 2500; i++)
        pn += (size_t)snprintf(p2500[r] + pn, 12000 - pn, ",%d", (i % 9) + 2);
      off += (size_t)snprintf(in_s + off, cap - off, "GEN 1 rid=%d %s\n", r + 1, p2500[r]);
    }
    Osmos eng = {.apart = true, .block = 0, .kv_pages = 32, .kv_page_tokens = 512, .read_delay_us = 5000, .next_tok = 1};
    int rc = -1;
    char *out_s = run_session(&eng, 4, true, in_s, off, 4, 0, &rc);
    assert(rc == 0 && strstr(out_s, "ERR ") == NULL);
    /* verify each lane completes its full 2500-token prompt before the next lane begins its 1st piece */
    const char *p1_end = strstr(out_s, "PP 1 2500 2500 ");
    const char *p2_beg = strstr(out_s, "PP 2 1024 2500 ");
    const char *p2_end = strstr(out_s, "PP 2 2500 2500 ");
    const char *p3_beg = strstr(out_s, "PP 3 1024 2500 ");
    const char *p3_end = strstr(out_s, "PP 3 2500 2500 ");
    const char *p4_beg = strstr(out_s, "PP 4 1024 2500 ");
    assert(p1_end && p2_beg && p2_end && p3_beg && p3_end && p4_beg);
    assert(p1_end < p2_beg && p2_end < p3_beg && p3_end < p4_beg);
    free(out_s), free(in_s);
    for (int r = 0; r < 4; r++)
      free(p2500[r]);

    /* short-ahead-of-long + bounded deferral: 1 long (3500 tok) + 6 short (500 tok) on 7 lanes */
    char *p3500 = malloc(18000), *p500 = malloc(3000), *mix = malloc(48000);
    assert(p3500 && p500 && mix);
    size_t l35 = (size_t)snprintf(p3500, 18000, "200");
    for (int i = 1; i < 3500; i++)
      l35 += (size_t)snprintf(p3500 + l35, 18000 - l35, ",%d", (i % 9) + 2);
    size_t mo = (size_t)snprintf(mix, 48000, "GEN 1 rid=1 %s\n", p3500);
    for (int r = 2; r <= 7; r++)
    {
      size_t l5 = (size_t)snprintf(p500, 3000, "%d", 300 + r);
      for (int i = 1; i < 500; i++)
        l5 += (size_t)snprintf(p500 + l5, 3000 - l5, ",%d", (i % 9) + 2);
      mo += (size_t)snprintf(mix + mo, 48000 - mo, "GEN 1 rid=%d %s\n", r, p500);
    }
    Osmos eng2 = {.apart = true, .block = 0, .kv_pages = 32, .kv_page_tokens = 512, .read_delay_us = 5000, .next_tok = 1};
    out_s = run_session(&eng2, 7, true, mix, mo, 7, 0, &rc);
    assert(rc == 0 && strstr(out_s, "ERR ") == NULL);
    /* verify short lanes finish before rid=1's final piece AND rid=1 is never starved past 4 consecutive deferrals */
    const char *long_done = strstr(out_s, "PP 1 3500 3500 ");
    const char *s2_done = strstr(out_s, "PP 2 500 500 ");
    assert(long_done && s2_done && s2_done < long_done);
    int consec_other = 0, max_consec_other = 0;
    bool long_finished = false;
    for (const char *p = out_s; *p;)
    {
      if (!strncmp(p, "PP ", 3))
      {
        long long rid = 0;
        unsigned got = 0, tot = 0;
        if (sscanf(p, "PP %lld %u %u", &rid, &got, &tot) == 3 && !long_finished)
        {
          if (rid == 1)
          {
            consec_other = 0;
            if (got == tot)
              long_finished = true;
          }
          else if (++consec_other > max_consec_other)
            max_consec_other = consec_other;
        }
      }
      const char *nl = strchr(p, '\n');
      p = nl ? nl + 1 : p + strlen(p);
    }
    assert(long_finished && max_consec_other <= 4);
    free(out_s), free(mix), free(p500), free(p3500);
  }

  /* F) 0.31.3: unframed STOP garbage ERR, LINE_ERR staged-IMG drop, mixed greedy+sampled coalescing, dead-GPU FATAL */
  {
    /* F1: unframed STOP with arguments emits ERR */
    Osmos eng = {.apart = true, .block = 0, .kv_pages = 8, .kv_page_tokens = 512, .next_tok = 1};
    const char *u_stop = "STOP garbage\n";
    int rc = -1;
    char *out_s = run_session(&eng, 1, false, u_stop, strlen(u_stop), 0, 1, &rc);
    assert(rc == 0 && strstr(out_s, "ERR STOP takes no arguments in unframed mode") != NULL);
    free(out_s);

    /* F2: framed LINE_ERR (NUL byte) drops staged IMG for that rid (zero leaked staged images) */
    char root[] = "/tmp/osmos-serve-test-lineerr-XXXXXX";
    assert(mkdtemp(root));
    char ok_rows[PATH_MAX];
    snprintf(ok_rows, sizeof ok_rows, "%s/0000000000000002.rows", root);
    uint32_t ok_h[7] = {0x5752534fu, 1u, 1u, 2u, 1u, 2u, 4u};
    float data[8] = {1, 2, 3, 4, 5, 6, 7, 8};
    FILE *f = fopen(ok_rows, "wb");
    assert(f && fwrite(ok_h, sizeof ok_h, 1, f) == 1 && fwrite(data, sizeof data, 1, f) == 1 && fclose(f) == 0);
    char img_nul[256];
    size_t n = (size_t)snprintf(img_nul, sizeof img_nul, "IMG rid=7 0000000000000002 /unused\n");
    memcpy(img_nul + n, "GEN 4 rid=7 5,6\0x\n", 18), n += 18;
    /* follow with text-only GEN rid=7: would fail with "staged images unused" if LINE_ERR had leaked the staged IMG */
    n += (size_t)snprintf(img_nul + n, sizeof img_nul - n, "GEN 1 rid=7 5,6,7\n");
    uint32_t leftover = 99;
    out_s = run_session_ex(&eng, 1, true, root, img_nul, n, 1, 1, &rc, &leftover);
    assert(rc == 0 && leftover == 0 && strstr(out_s, "IMG 7 0000000000000002 1 2 1\n") != NULL &&
           strstr(out_s, "ERR 7 NUL byte in command line") != NULL && strstr(out_s, "DONE 7 1 3 ") != NULL);
    free(out_s);
    rm_rf(root);

    /* F3: mixed greedy + sampled batch coalesces contiguous greedy runs into one osmos_greedy call per run */
    Osmos eng_mix = {.apart = true, .block = 0, .kv_pages = 16, .kv_page_tokens = 512, .read_delay_us = 5000, .next_tok = 7};
    const char *mix_in =
        "GEN 20 rid=1 5,6,7\nGEN 20 rid=2 8,9,10\nGEN 20 rid=3 11,12,13\nGEN 20 rid=4 temp=0.7 14,15,16\n";
    out_s = run_session(&eng_mix, 4, true, mix_in, strlen(mix_in), 4, 0, &rc);
    assert(rc == 0 && strstr(out_s, "ERR ") == NULL);
    /* 1 prefill sampled call (rid=4; rid=1..3 coalesce into 1 osmos_greedy call on Phase 2!) + 19 sampled decode rounds
       = 20 sample_calls; 3 greedy lanes x 20 (prefill + 19 decode) coalesce into <= 25 greedy_calls */
    assert(eng_mix.sample_calls <= 23 && eng_mix.greedy_calls <= 25);
    free(out_s);

    /* F4: conv_failed with dead GPU returns clean FATAL + rc == 1 (no exit(1), full SCOPE teardown) */
    Osmos eng_dead = {.apart = true,
                      .block = 0,
                      .kv_pages = 8,
                      .kv_page_tokens = 512,
                      .fail_batch_dead_gpu = true,
                      .next_tok = 7};
    const char *dead_in = "GEN 3 rid=1 5,6,7\n";
    g_mock_gpu_alive = true;
    /* want_dones=1 prevents premature QUIT before FATAL closes stdout */
    out_s = run_session(&eng_dead, 1, true, dead_in, strlen(dead_in), 1, 0, &rc);
    g_mock_gpu_alive = true;
    assert(rc == 1 && strstr(out_s, "FATAL ") != NULL);
    free(out_s);

    /* F5: multi-lane sampled coalescing: 3 lanes with identical (temp, top_p, top_k, min_p) & distinct seeds coalesce
       into 1 osmos_sample_rows launch per decode round while a 4th lane with a different temp stays separate */
    Osmos eng_samp = {.apart = true, .block = 0, .kv_pages = 16, .kv_page_tokens = 512, .read_delay_us = 5000, .next_tok = 7};
    const char *samp_in =
        "GEN 20 rid=1 temp=1.0 min_p=0.005 seed=11 5,6,7\n"
        "GEN 20 rid=2 temp=1.0 min_p=0.005 seed=22 8,9,10\n"
        "GEN 20 rid=3 temp=1.0 min_p=0.005 seed=33 11,12,13\n"
        "GEN 20 rid=4 temp=0.7 min_p=0.005 seed=44 14,15,16\n";
    out_s = run_session(&eng_samp, 4, true, samp_in, strlen(samp_in), 4, 0, &rc);
    assert(rc == 0 && strstr(out_s, "ERR ") == NULL);
    /* 4 prefill calls + 19 decode rounds for rid=4 = 23 osmos_sample_batch calls (NOT 4 + 4*19 = 80!),
       and ~19 coalesced osmos_sample_rows calls covering rid=1..3 with exact per-lane seeds & positions */
    assert(eng_samp.sample_rows_calls >= 15 && eng_samp.sample_rows_calls <= 22);
    assert(eng_samp.sample_calls <= 30 && eng_samp.saw_coalesced_3);
    free(out_s);

    /* F6: coalesced osmos_sample_rows hitting NaN on a rejected draft row falls back per-lane/per-row without failing
       (rid=1 has GEN 6 so it always holds k=2 -> row 1 is strictly rid=1's rejected draft while rid=2 is active) */
    Osmos eng_nan = {.apart = true,
                     .block = 2,
                     .kv_pages = 16,
                     .kv_page_tokens = 512,
                     .inject_rejected_draft_nan = true,
                     .next_tok = 7,
                     .draft_toks = {99, 98},
                     .draft_cnt = 2};
    const char *nan_in =
        "GEN 6 rid=1 spec=1 temp=1.0 seed=11 5,6,7\n"
        "GEN 3 rid=2 spec=1 temp=1.0 seed=22 8,9,10\n";
    out_s = run_session(&eng_nan, 2, true, nan_in, strlen(nan_in), 2, 0, &rc);
    assert(rc == 0 && strstr(out_s, "ERR ") == NULL && eng_nan.sample_rows_calls >= 1);
    free(out_s);

    /* G) 0.34.3: multi-lane batched prefill (!apart 1 call, apart 2 calls), wait-queue backfill,
          draft-page safety (no idle eviction for optional draft pages), and serve_auto_kv_tokens */
    {
      /* G1: 4 concurrent 100-token prompts batch into 1 osmos_read on !apart and 2 on apart
             (rid=10 is shorter and carries mark=1 so it always runs solo first with read_delay_us=25000
              while stdin_reader parses rid=1..4; 4*100 <= 512 so all 4 fit even alongside n_ans == 1) */
      char *p100 = malloc(1024), *in4 = malloc(8192);
      assert(p100 && in4);
      size_t off = (size_t)snprintf(in4, 8192, "GEN 1 rid=10 mark=1 5,6,7\n");
      for (int r = 1; r <= 4; r++)
      {
        size_t pn = (size_t)snprintf(p100, 1024, "%d", 500 + r);
        for (int i = 1; i < 100; i++)
          pn += (size_t)snprintf(p100 + pn, 1024 - pn, ",%d", (i % 9) + 2);
        off += (size_t)snprintf(in4 + off, 8192 - off, "GEN 2 rid=%d %s\n", r, p100);
      }
      Osmos eng_b1 = {.apart = false, .block = 0, .kv_pages = 16, .kv_page_tokens = 512, .read_delay_us = 25000, .next_tok = 7};
      out_s = run_session(&eng_b1, 5, true, in4, off, 5, 0, &rc);
      assert(rc == 0 && strstr(out_s, "ERR ") == NULL && eng_b1.max_read_runs == 4 && eng_b1.read_calls == 3);
      free(out_s);

      Osmos eng_b2 = {.apart = true, .block = 0, .kv_pages = 16, .kv_page_tokens = 512, .read_delay_us = 25000, .next_tok = 7};
      out_s = run_session(&eng_b2, 5, true, in4, off, 5, 0, &rc);
      assert(rc == 0 && strstr(out_s, "ERR ") == NULL && eng_b2.max_read_runs == 4 && eng_b2.read_calls == 5);
      free(out_s);

      /* G1b: a batch read refused KV-full with no lane answering reclaims without preempting its own members (a
              preempted member's ids are gone - the retry read them from NULL); it drops to one lane, which may */
      Osmos eng_b3 = {.apart = true, .block = 0, .kv_pages = 16, .kv_page_tokens = 512, .read_delay_us = 25000,
                      .next_tok = 7, .pass_batch_reads = 1, .fail_batch_reads_kv_full = 2};
      out_s = run_session(&eng_b3, 5, true, in4, off, 5, 0, &rc);
      assert(rc == 0 && strstr(out_s, "ERR ") == NULL && !eng_b3.fail_batch_reads_kv_full);
      free(out_s);
      free(p100), free(in4);

      /* G2: adaptive SERVE_INTERLEAVE_CHUNK_PAGES interleaving chunking when n_ans > 0 on resident model
             (kv_page_tokens=128 -> 4*128 = 512-tok chunks instead of 1024-tok max_tokens) */
      char *p1500 = malloc(8192), *in_il = malloc(10240);
      assert(p1500 && in_il);
      size_t pn = (size_t)snprintf(p1500, 8192, "600");
      for (int i = 1; i < 1500; i++)
        pn += (size_t)snprintf(p1500 + pn, 8192 - pn, ",%d", (i % 9) + 2);
      /* rid=1 finishes 3-token prompt immediately and enters ANSWERING for 10 tokens; rid=2 reads 1500 tokens */
      const int ilw = snprintf(in_il, 10240, "GEN 10 rid=1 5,6,7\nGEN 1 rid=2 %s\n", p1500);
      Osmos eng_il = {.apart = false, .block = 0, .kv_pages = 32, .kv_page_tokens = 128, .read_delay_us = 15000, .next_tok = 7};
      out_s = run_session(&eng_il, 2, true, in_il, (size_t)ilw, 2, 0, &rc);
      assert(rc == 0 && strstr(out_s, "ERR ") == NULL);
      /* rid=2 interleaved with ANSWERING rid=1 -> SERVE_INTERLEAVE_CHUNK_PAGES*128 = 512-tok chunks */
      assert(strstr(out_s, "PP 2 512 1500 ") != NULL);
      free(out_s), free(p1500), free(in_il);

      /* G3: wait-queue backfill: rid=1 occupies 1 page (ANSWERING), rid=2 needs 3 pages (queued on 3-page pool),
             rid=3 needs 1 page -> rid=3 backfills ahead of rid=2 and finishes BEFORE rid=2 starts */
      char *p1200 = malloc(8192), *in_bf = malloc(10240);
      assert(p1200 && in_bf);
      pn = (size_t)snprintf(p1200, 8192, "700");
      for (int i = 1; i < 1200; i++)
        pn += (size_t)snprintf(p1200 + pn, 8192 - pn, ",%d", (i % 9) + 2);
      const int bfw = snprintf(in_bf, 10240, "GEN 8 rid=1 5,6,7\nGEN 1 rid=2 %s\nGEN 1 rid=3 8,9,10\n", p1200);
      Osmos eng_bf2 = {.apart = false, .block = 0, .kv_pages = 3, .kv_page_tokens = 512, .read_delay_us = 15000, .next_tok = 7};
      out_s = run_session(&eng_bf2, 2, true, in_bf, (size_t)bfw, 3, 0, &rc);
      assert(rc == 0 && strstr(out_s, "ERR ") == NULL);
      const char *d3 = strstr(out_s, "DONE 3 1 3 ");
      const char *p2 = strstr(out_s, "PP 2 ");
      assert(d3 && p2 && d3 < p2);
      free(out_s), free(p1200), free(in_bf);

      /* G4: serve_auto_kv_tokens sizing invariants */
      const uint64_t GiB = 1ull << 30, MiB = 1ull << 20;
      /* 1 lane stays at 1 * max_ctx */
      assert(serve_auto_kv_tokens(65536, 1, 100 * GiB, 20 * GiB, 10 * MiB, 0, true) == 65536);
      /* 4 lanes resident with ample room grows to full 4 * 65536 = 262144 */
      assert(serve_auto_kv_tokens(65536, 4, 100 * GiB, 20 * GiB, 10 * MiB, 0, true) == 262144);
      /* 4 lanes streamed (model > room) stays at 1 * max_ctx */
      assert(serve_auto_kv_tokens(65536, 4, 100 * GiB, 160 * GiB, 10 * MiB, 0, true) == 65536);
      /* explicit small budget on streaming model stays at 1 * max_ctx */
      assert(serve_auto_kv_tokens(65536, 4, 100 * GiB, 20 * GiB, 10 * MiB, 10 * GiB, true) == 65536);
      /* 4 lanes at 1M ctx with large KV page caps at half surplus (never exhausts RAM) */
      const uint32_t k1m = serve_auto_kv_tokens(1048576, 4, 100 * GiB, 20 * GiB, 10 * MiB, 0, true);
      assert(k1m > 1048576 && k1m < 4u * 1048576u);

      /* G5: Phase-2 partial-chunk multi-lane prefill batching (discrete GPUs; a unified APU never packs one):
         - resident (whole=true): primary >= 64 tok (200 tok) piggybacks 824 tok of a 1500-tok sibling into one
           1024-tok batch (max_read_runs == 2, max_read_n == 1024), saving a full weight sweep on both !apart & apart
         - streamed (whole=false): even a tiny 16-tok primary piggybacks 1008 tok of a 1500-tok sibling (streamed
           sweeps pay full weight I/O regardless of token count)
         - mark safety: a sibling with mark=500 is never packed past its mark boundary */
      {
        char *p200 = malloc(1024), *p1500b = malloc(8192), *in_pc = malloc(12288);
        assert(p200 && p1500b && in_pc);
        size_t n200 = (size_t)snprintf(p200, 1024, "800");
        for (int i = 1; i < 200; i++)
          n200 += (size_t)snprintf(p200 + n200, 1024 - n200, ",%d", (i % 9) + 2);
        size_t n1500 = (size_t)snprintf(p1500b, 8192, "900");
        for (int i = 1; i < 1500; i++)
          n1500 += (size_t)snprintf(p1500b + n1500, 8192 - n1500, ",%d", (i % 9) + 2);
        /* rid=10 (mark=1, 3 tok) runs solo first while stdin_reader parses rid=1 (200 tok) & rid=2 (1500 tok) */
        const int w1 = snprintf(in_pc, 12288, "GEN 1 rid=10 mark=1 5,6,7\nGEN 2 rid=1 %s\nGEN 2 rid=2 %s\n", p200,
                                p1500b);
        Osmos eng_pc1 = {.apart = false, .discrete = true, .kv_pages = 32, .kv_page_tokens = 512, .read_delay_us = 25000, .next_tok = 7};
        out_s = run_session(&eng_pc1, 3, true, in_pc, (size_t)w1, 3, 0, &rc);
        assert(rc == 0 && strstr(out_s, "ERR ") == NULL && eng_pc1.max_read_runs == 2 && eng_pc1.max_read_n == 1024);
        assert(strstr(out_s, "DONE 1 2 200 ") != NULL && strstr(out_s, "DONE 2 2 1500 ") != NULL);
        free(out_s);

        Osmos eng_pc2 = {.apart = true, .discrete = true, .kv_pages = 32, .kv_page_tokens = 512, .read_delay_us = 25000, .next_tok = 7};
        out_s = run_session(&eng_pc2, 3, true, in_pc, (size_t)w1, 3, 0, &rc);
        assert(rc == 0 && strstr(out_s, "ERR ") == NULL && eng_pc2.max_read_runs == 2 && eng_pc2.max_read_n == 1023);
        assert(strstr(out_s, "DONE 1 2 200 ") != NULL && strstr(out_s, "DONE 2 2 1500 ") != NULL);
        free(out_s);

        /* unified APU: the 200-tok turn is read alone, never behind a piece of the 1500-tok prompt */
        Osmos eng_apu = {.kv_pages = 32, .kv_page_tokens = 512, .read_delay_us = 25000, .next_tok = 7};
        out_s = run_session(&eng_apu, 3, true, in_pc, (size_t)w1, 3, 0, &rc);
        assert(rc == 0 && strstr(out_s, "ERR ") == NULL && eng_apu.max_read_runs == 1);
        assert(strstr(out_s, "DONE 1 2 200 ") != NULL && strstr(out_s, "DONE 2 2 1500 ") != NULL);
        free(out_s);

        /* streamed (!whole): even 16-tok rid=1 piggybacks 1008 tok of rid=2 (1500 tok) */
        const int w2 = snprintf(in_pc, 12288,
                                "GEN 1 rid=10 mark=1 5,6,7\nGEN 2 rid=1 1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16\nGEN 2 rid=2 %s\n",
                                p1500b);
        for (int disc = 0; disc < 2; disc++) /* unified APU, then discrete */
        {
          Osmos eng_pc3 = {.discrete = disc != 0, .kv_pages = 32, .kv_page_tokens = 512, .read_delay_us = 25000, .next_tok = 7};
          Server sv3 = {0};
          sv3.e = &eng_pc3, sv3.max_ctx = 4096, sv3.max_tokens = 1024, sv3.round_tokens = 64;
          sv3.whole = false, sv3.discrete = eng_pc3.discrete, sv3.kv_pages = eng_pc3.kv_pages, sv3.kv_page_tokens = eng_pc3.kv_page_tokens;
          sv3.eos[0] = 1, sv3.n_eos = 1, sv3.embd = 4;
          Conv c3[3] = {{0}};
          for (int i = 0; i < 3; i++)
            assert(conv_create(&c3[i], &sv3));
          int inp3[2], outp3[2];
          assert(pipe(inp3) == 0 && pipe(outp3) == 0);
          fflush(stdout);
          const int saved3 = dup(STDOUT_FILENO);
          assert(saved3 >= 0 && dup2(outp3[1], STDOUT_FILENO) >= 0);
          close(outp3[1]);
          PipeDriver drv3 = {.in_wfd = inp3[1],
                             .out_rfd = outp3[0],
                             .in_bytes = in_pc,
                             .in_len = (size_t)w2,
                             .want_dones = 3};
          pthread_t th3;
          assert(pthread_create(&th3, NULL, pipe_driver_thread, &drv3) == 0);
          const int rc3 = serve_multi_fd(&sv3, c3, 3, true, inp3[0], false);
          fflush(stdout);
          assert(dup2(saved3, STDOUT_FILENO) >= 0);
          close(saved3), close(inp3[0]);
          pthread_join(th3, NULL);
          assert(rc3 == 0 && strstr(drv3.out_buf, "ERR ") == NULL && eng_pc3.max_read_n == 1024 &&
                 eng_pc3.max_read_runs == (disc ? 2u : 1u));
          assert(strstr(drv3.out_buf, "DONE 1 2 16 ") != NULL && strstr(drv3.out_buf, "DONE 2 2 1500 ") != NULL);
          free(drv3.out_buf);
          for (int i = 0; i < 3; i++)
            conv_destroy(&c3[i]);
          images_destroy(&sv3.img);
        }

        /* mark safety: sibling rid=2 has mark=500 -> partial chunk must not cross mark=500 */
        const int w3 = snprintf(in_pc, 12288, "GEN 1 rid=10 mark=1 5,6,7\nGEN 2 rid=1 %s\nGEN 2 rid=2 mark=500 %s\n",
                                p200, p1500b);
        Osmos eng_pc4 = {.apart = false, .discrete = true, .kv_pages = 32, .kv_page_tokens = 512, .read_delay_us = 25000, .next_tok = 7};
        out_s = run_session(&eng_pc4, 3, true, in_pc, (size_t)w3, 3, 0, &rc);
        assert(rc == 0 && strstr(out_s, "ERR ") == NULL && eng_pc4.max_read_runs == 2 &&
               strstr(out_s, "PP 2 499 1500 ") != NULL);
        assert(strstr(out_s, "DONE 1 2 200 ") != NULL && strstr(out_s, "DONE 2 2 1500 ") != NULL);
        free(out_s);
        free(p200), free(p1500b), free(in_pc);
      }
    }

    /* H) 0.35.2 hardening: FATAL-is-terminal (stop_lanes & round_plan_lanes), alternating greedy/sampled coalescing,
          draft page-boundary clamping, and confidence-ordered round_trim_draft_pages */
    {
      /* H1 (P0-2a): stop_lanes FATAL-is-terminal: send STOP once lane 0 is actively READING (after first PP 1) and
         fail oseq_reset with dead GPU -> zero DONE lines after FATAL */
      Osmos eng_sf = {.apart = true,
                      .block = 0,
                      .kv_pages = 16,
                      .kv_page_tokens = 512,
                      .read_delay_us = 30000,
                      .next_tok = 7};
      char *p1500 = malloc(8192), *sf_in = malloc(32768);
      assert(p1500 && sf_in);
      size_t pn = (size_t)snprintf(p1500, 8192, "800");
      for (int i = 1; i < 1500; i++)
        pn += (size_t)snprintf(p1500 + pn, 8192 - pn, ",%d", (i % 9) + 2);
      const int sfw = snprintf(sf_in, 32768, "GEN 5 rid=1 %s\nGEN 5 rid=2 %s\nGEN 5 rid=3 %s\n",
                               p1500, p1500, p1500);
      eng_sf.fail_reset_dead_gpu = true;
      g_mock_gpu_alive = true;
      out_s = run_session_after(&eng_sf, 2, true, NULL, sf_in, (size_t)sfw, "PP 1 1024 1500 ", "STOP\n", 3, 0, &rc, NULL);
      g_mock_gpu_alive = true;
      const char *fat = strstr(out_s, "FATAL ");
      assert(rc == SERVE_FATAL && fat != NULL);
      assert(strstr(fat, "\nDONE ") == NULL && strstr(fat, "\nERR ") == NULL);
      free(out_s), free(p1500), free(sf_in);

      /* H2 (P0-2b): round_plan_lanes FATAL-is-terminal: 2 spec=1 lanes hitting dead GPU during draft emit zero ERR after FATAL */
      Osmos eng_dfat = {.apart = true,
                        .block = 2,
                        .kv_pages = 16,
                        .kv_page_tokens = 512,
                        .fail_draft_dead_gpu = true,
                        .read_delay_us = 5000,
                        .next_tok = 7,
                        .draft_toks = {7, 8},
                        .draft_cnt = 2};
      const char *dfat_in = "GEN 4 rid=1 spec=1 5,6,7\nGEN 4 rid=2 spec=1 8,9,10\n";
      g_mock_gpu_alive = true;
      out_s = run_session(&eng_dfat, 2, true, dfat_in, strlen(dfat_in), 2, 0, &rc);
      g_mock_gpu_alive = true;
      fat = strstr(out_s, "FATAL ");
      assert(rc == SERVE_FATAL && fat != NULL);
      assert(strstr(fat, "\nERR ") == NULL && strstr(fat, "\nDONE ") == NULL);
      free(out_s);

      /* H3 (P2-3): alternating greedy / sampled lanes coalesce into 1 greedy + 1 sample_rows per decode round */
      Osmos eng_alt = {.apart = true, .block = 0, .kv_pages = 16, .kv_page_tokens = 512, .read_delay_us = 5000, .next_tok = 7};
      const char *alt_in =
          "GEN 20 rid=1 5,6,7\n"
          "GEN 20 rid=2 temp=0.7 seed=11 8,9,10\n"
          "GEN 20 rid=3 11,12,13\n"
          "GEN 20 rid=4 temp=0.7 seed=22 14,15,16\n";
      out_s = run_session(&eng_alt, 4, true, alt_in, strlen(alt_in), 4, 0, &rc);
      assert(rc == 0 && strstr(out_s, "ERR ") == NULL);
      /* 19 decode rounds: 2 greedy lanes coalesced (~19 greedy_calls, not 38) + 2 sampled lanes coalesced (>=15 sample_rows_calls) */
      assert(eng_alt.greedy_calls <= 24 && eng_alt.sample_rows_calls >= 15);
      free(out_s);

      /* H4 (P2-4a): near KV page boundary with 0 spare pages (warm IDLE lane holds page 2), lane clamps cap_j to
         remaining tokens in page 1 instead of dropping drafts to 0 (pos=509, pt=512, GEN 5 -> 2 intra-page drafts) */
      char *p509 = malloc(4096), *pb_in = malloc(9000);
      assert(p509 && pb_in);
      pn = (size_t)snprintf(p509, 4096, "900");
      for (int i = 1; i < 509; i++)
        pn += (size_t)snprintf(p509 + pn, 4096 - pn, ",%d", (i % 9) + 2);
      /* rid=1 fills lane 0 with 1 page and finishes (becomes warm IDLE holding 1 page); rid=2 runs on lane 1 with 0 free pages */
      assert(snprintf(pb_in, 9000, "GEN 1 rid=1 5,6,7\nGEN 5 rid=2 spec=1 %s\n", p509) > 18);
      Osmos eng_pb = {.apart = false,
                      .block = 4,
                      .kv_pages = 2, /* 1 page held by warm IDLE rid=1 + 1 page held by rid=2 -> 0 free pages on Round 1 */
                      .kv_page_tokens = 512,
                      .next_tok = 7,
                      .draft_toks = {7, 7},
                      .draft_cnt = 2};
      out_s = run_session_after(&eng_pb, 2, true, NULL, "GEN 1 rid=1 5,6,7\n", 18, "DONE 1 ",
                                pb_in + 18, 2, 0, &rc, NULL);
      assert(rc == 0 && strstr(out_s, "ERR ") == NULL && eng_pb.draft_calls >= 1);
      free(out_s), free(p509), free(pb_in);

      /* H5 (P2-4b): round_trim_draft_pages trims lower-confidence lane first (never raw lane-index bias) */
      {
        Osmos eng_tr = {.apart = false, .block = 4, .kv_pages = 3, .kv_page_tokens = 512, .kv_used = 2};
        Server sv_tr = {.e = &eng_tr, .kv_pages = 3, .kv_page_tokens = 512};
        OsmosSeq s0 = {.e = &eng_tr, .pos = 510, .pages = 1}, s1 = {.e = &eng_tr, .pos = 510, .pages = 1};
        Conv c0 = {.s = &s0}, c1 = {.s = &s1};
        Lane lanes_tr[2] = {{.c = &c0, .st = ANSWERING}, {.c = &c1, .st = ANSWERING}};
        Multi m_tr = {.sv = &sv_tr, .lane = lanes_tr, .n = 2, .kv_pages = 3, .kv_page_tokens = 512};
        Lane *go[2] = {&lanes_tr[0], &lanes_tr[1]};
        /* Both lanes want 2 drafts (crossing 512 -> 1 extra page each, 2 extra total, spare = 1).
           Lane 0 has low confidence (0.50*0.50=0.25); Lane 1 has high confidence (0.95*0.95=0.9025).
           Must trim Lane 0 down to 1 intra-page draft and let Lane 1 keep its extra page (2 drafts)! */
        float cf[2][OSMOS_MAX_BLOCK] = {{0.50f, 0.50f}, {0.95f, 0.95f}};
        int take[2] = {2, 2};
        round_trim_draft_pages(&m_tr, go, 2, 0, cf, take);
        assert(take[0] == 1 && take[1] == 2);
      }

      /* H6 (P2-6): preempted READING lane preserves original t0 across preemption */
      {
        Osmos eng_pr = {.apart = false, .kv_pages = 4, .kv_page_tokens = 512};
        Server sv_pr = {.e = &eng_pr, .kv_pages = 4, .kv_page_tokens = 512};
        OsmosSeq sp = {.e = &eng_pr, .pos = 100, .pages = 1};
        Conv cp = {.s = &sp};
        Lane ln_pr = {.c = &cp, .st = READING, .used = 2, .t0 = 12345.5};
        ln_pr.g.rid = 99;
        Multi m_pr = {.sv = &sv_pr, .lane = &ln_pr, .n = 1, .kv_pages = 4, .kv_page_tokens = 512};
        assert(multi_preempt_reading(&m_pr, 0));
        assert(m_pr.nwait == 1 && multi_wait_t0_at(&m_pr, 0) == 12345.5);
        double got_t0 = 0.0;
        Gen pg = multi_wait_pop_front_t0(&m_pr, &got_t0);
        assert(pg.rid == 99 && got_t0 == 12345.5 && m_pr.nwait == 0 && m_pr.wait_bytes == 0);
        free(m_pr.wait);
      }
    }
  }
  printf("  multi/round: S2/S4/S5/S6/S9/S10, 0-ULP draft-cap/seed-skip, greedy coalescing, fatal exit & SRPT ok\n");
}

/* ---- 5) signals and setup failure: SIGTERM never cuts a protocol line in or out, a failed setup leaves fd 0 ---- */

typedef struct SigDriver
{
  int in_wfd, out_rfd;
  char out[65536];
  size_t n;
} SigDriver;

static void *sig_driver_thread(void *arg)
{
  SigDriver *d = arg;
  bool sent = false;
  for (;;)
  {
    const ssize_t r = read(d->out_rfd, d->out + d->n, sizeof d->out - 1 - d->n);
    if (r < 0 && errno == EINTR)
      continue;
    if (r <= 0)
      break;
    d->n += (size_t)r, d->out[d->n] = '\0';
    if (!sent && strstr(d->out, "READY "))
    {
      /* a GEN's first bytes, no newline yet: the reader holds them when SIGTERM arrives */
      const char part[] = "GEN 4 rid=1 5,6";
      assert(write(d->in_wfd, part, sizeof part - 1) == (ssize_t)(sizeof part - 1));
      usleep(300 * 1000);
      assert(kill(getpid(), SIGTERM) == 0);
      sent = true;
    }
  }
  close(d->in_wfd), close(d->out_rfd);
  return NULL;
}

static void test_signals_and_setup(void)
{
  /* the handler restarts an interrupted write (SA_RESTART): a T / DONE to a slow client never cut by EINTR */
  {
    int pf[2];
    assert(pipe(pf) == 0);
    StdinReader r;
    assert(stdin_reader_init(&r, pf[0], true));
    struct sigaction cur;
    assert(sigaction(SIGTERM, NULL, &cur) == 0 && (cur.sa_flags & SA_RESTART));
    assert(sigaction(SIGINT, NULL, &cur) == 0 && (cur.sa_flags & SA_RESTART));
    stdin_reader_join_and_destroy(&r);
    close(pf[0]), close(pf[1]);
  }
  /* SIGTERM mid-line: the partial GEN dropped, not run with the ids so far */
  {
    Osmos eng = {.apart = true, .block = 0, .kv_pages = 8, .kv_page_tokens = 512, .next_tok = 1};
    Server sv = {0};
    sv.e = &eng, sv.max_ctx = 4096, sv.max_tokens = 1024, sv.round_tokens = 64;
    sv.whole = true, sv.kv_pages = eng.kv_pages, sv.kv_page_tokens = eng.kv_page_tokens;
    sv.eos[0] = 1, sv.n_eos = 1, sv.embd = 4;
    Conv conv;
    assert(conv_create(&conv, &sv));
    int in_pipe[2], out_pipe[2];
    assert(pipe(in_pipe) == 0 && pipe(out_pipe) == 0);
    fflush(stdout);
    const int saved_out = dup(STDOUT_FILENO);
    assert(saved_out >= 0 && dup2(out_pipe[1], STDOUT_FILENO) >= 0);
    close(out_pipe[1]);
    SigDriver *d = calloc(1, sizeof *d);
    assert(d);
    d->in_wfd = in_pipe[1], d->out_rfd = out_pipe[0];
    pthread_t th;
    assert(pthread_create(&th, NULL, sig_driver_thread, d) == 0);
    const int rc = serve_multi_fd(&sv, &conv, 1, true, in_pipe[0], true);
    fflush(stdout);
    assert(dup2(saved_out, STDOUT_FILENO) >= 0);
    close(saved_out), close(in_pipe[0]);
    pthread_join(th, NULL);
    if (strstr(d->out, " 1 ") || strstr(d->out, "ERR"))
      fprintf(stderr, "  a cut GEN ran: %s\n", d->out);
    assert(rc == 0 && strstr(d->out, "READY ") && !strstr(d->out, " 1 ") && !strstr(d->out, "ERR"));
    struct sigaction cur;
    assert(sigaction(SIGTERM, NULL, &cur) == 0 && cur.sa_handler == SIG_DFL); /* the handler gone with the reader */
    free(d), conv_destroy(&conv), images_destroy(&sv.img);
  }
  /* a setup failure before the reader exists: fd 0 left open (its zeroed wake fds were stdin's) */
  {
    if (fcntl(STDIN_FILENO, F_GETFD) < 0)
      assert(open("/dev/null", O_RDONLY) == STDIN_FILENO);
    Osmos eng = {.apart = true, .kv_pages = 8, .kv_page_tokens = 512};
    Server sv = {0};
    sv.e = &eng, sv.max_ctx = 4096, sv.max_tokens = 1024, sv.round_tokens = 64, sv.kv_pages = 8, sv.kv_page_tokens = 512;
    Conv conv = {0};
    int pf[2];
    assert(pipe(pf) == 0);
    g_fail_engine_create = true;
    const int rc = serve_multi_fd(&sv, &conv, 1, true, pf[0], false);
    g_fail_engine_create = false;
    assert(rc == 2 && fcntl(STDIN_FILENO, F_GETFD) >= 0);
    close(pf[0]), close(pf[1]);
  }
  printf("  signals: SA_RESTART, a mid-line SIGTERM drops the cut line; a failed setup leaves fd 0 ok\n");
}

/* stdout cut mid-round (osmos-api gone) after a lane's drafts were accepted: the round's settle still finishes, so the
   lane's held tokens are its sequence's (what main's slot set-aside reads), and the end is SERVE_CUT, not fatal */
static void test_cut_mid_round(void)
{
  Osmos eng = {.apart = true,
               .block = 2,
               .kv_pages = 8,
               .kv_page_tokens = 512,
               .cut_stdout_on_drafted_batch = true,
               .next_tok = 7,
               .draft_toks = {7, 7},
               .draft_cnt = 2};
  Server sv = {0};
  sv.e = &eng, sv.max_ctx = 4096, sv.max_tokens = 1024, sv.round_tokens = 64;
  sv.whole = true, sv.kv_pages = eng.kv_pages, sv.kv_page_tokens = eng.kv_page_tokens;
  sv.eos[0] = 1, sv.n_eos = 1, sv.embd = 4;
  Conv conv = {0};
  assert(conv_create(&conv, &sv));
  int in_pipe[2], out_pipe[2];
  assert(pipe(in_pipe) == 0 && pipe(out_pipe) == 0);
  fflush(stdout);
  const int saved_out = dup(STDOUT_FILENO);
  assert(saved_out >= 0 && dup2(out_pipe[1], STDOUT_FILENO) >= 0);
  close(out_pipe[1]);
  const char in_s[] = "GEN 64 rid=1 spec=1 5,6,7\n";
  PipeDriver drv = {in_pipe[1], out_pipe[0], in_s, sizeof in_s - 1, NULL, NULL, 1, 0, NULL, 0};
  pthread_t dth;
  assert(pthread_create(&dth, NULL, pipe_driver_thread, &drv) == 0);
  const int rc = serve_multi_fd(&sv, &conv, 1, true, in_pipe[0], false);
  clearerr(stdout);
  assert(dup2(saved_out, STDOUT_FILENO) >= 0);
  close(saved_out), close(in_pipe[0]);
  pthread_join(dth, NULL);
  if (rc != SERVE_CUT || conv.held.n != (uint32_t)oseq_position(conv.s))
    fprintf(stderr, "  rc %d, held %u, position %d\n", rc, conv.held.n, oseq_position(conv.s));
  assert(rc == SERVE_CUT && !eng.cut_stdout_on_drafted_batch && eng.draft_calls >= 1);
  assert(conv.held.n == (uint32_t)oseq_position(conv.s) && conv.held.n > 3);
  printf("  stdout cut mid-round: the settle finished (held %u = position), SERVE_CUT\n", conv.held.n);
  free(drv.out_buf), conv_destroy(&conv), images_destroy(&sv.img);
}

static void test_serve_build_int4(void)
{
  const uint64_t GiB = 1ull << 30;
  OsmosModel moe = {.facts = {.streams = true}};
  OsmosModel dense = {.facts = {.streams = false}};
  char err[OSMOS_ERR] = "";

  /* 1. MoE + --int4 + --budget auto (0): never probes budget=0; builds once with FIT_BUDGET_NOW */
  memset(&g_build_mock, 0, sizeof g_build_mock);
  g_build_mock.refuse_zero_int4 = true;
  g_build_mock.dense_bytes = 10 * GiB;
  g_build_mock.total_room = 80 * GiB;
  {
    Server sv = {.max_ctx = 4096, .max_tokens = 512, .ram_kept = FIT_RAM_FREE};
    Conv conv = {0};
    const OsmosOptions o = {.max_ctx = 4096, .max_tokens = 512, .budget = 0, .int4 = true, .int4_dense = false};
    assert(serve_build(&sv, &conv, 1, &moe, o, err));
    assert(g_build_mock.calls == 1 && g_build_mock.budgets[0] == FIT_BUDGET_NOW);
    serve_unbuild(&sv, &conv, 1);
  }

  /* 2. MoE + --int4 + explicit --budget: passes explicit budget once */
  memset(&g_build_mock, 0, sizeof g_build_mock);
  g_build_mock.refuse_zero_int4 = true;
  g_build_mock.dense_bytes = 10 * GiB;
  g_build_mock.total_room = 80 * GiB;
  {
    Server sv = {.max_ctx = 4096, .max_tokens = 512, .ram_kept = FIT_RAM_FREE};
    Conv conv = {0};
    const OsmosOptions o = {.max_ctx = 4096, .max_tokens = 512, .budget = 24 * GiB, .int4 = true, .int4_dense = false};
    assert(serve_build(&sv, &conv, 1, &moe, o, err));
    assert(g_build_mock.calls == 1 && g_build_mock.budgets[0] == 24 * GiB);
    serve_unbuild(&sv, &conv, 1);
  }

  /* 3. Dense model + --int4 + --budget auto (0): keeps budget=0 (dense families refuse non-zero budget) */
  memset(&g_build_mock, 0, sizeof g_build_mock);
  g_build_mock.dense_bytes = 10 * GiB;
  g_build_mock.total_room = 80 * GiB;
  {
    Server sv = {.max_ctx = 4096, .max_tokens = 512, .ram_kept = FIT_RAM_FREE};
    Conv conv = {0};
    const OsmosOptions o = {.max_ctx = 4096, .max_tokens = 512, .budget = 0, .int4 = true, .int4_dense = false};
    assert(serve_build(&sv, &conv, 1, &dense, o, err));
    assert(g_build_mock.calls == 1 && g_build_mock.budgets[0] == 0);
    serve_unbuild(&sv, &conv, 1);
  }

  /* 4. MoE + --int4-dense + --budget auto (0): runs auto-sizing starting from budget=0 */
  memset(&g_build_mock, 0, sizeof g_build_mock);
  g_build_mock.dense_bytes = 10 * GiB;
  g_build_mock.total_room = 80 * GiB;
  {
    Server sv = {.max_ctx = 4096, .max_tokens = 512, .ram_kept = FIT_RAM_FREE};
    Conv conv = {0};
    const OsmosOptions o = {.max_ctx = 4096, .max_tokens = 512, .budget = 0, .int4 = true, .int4_dense = true};
    assert(serve_build(&sv, &conv, 1, &moe, o, err));
    assert(g_build_mock.calls >= 2 && g_build_mock.budgets[0] == 0);
    serve_unbuild(&sv, &conv, 1);
  }
  /* 5. MoE + --int4 + --budget auto: the experts leave no room for the lanes - refused as --int4's (the room the
     experts left named, --int4-dense offered), never a bare allocation failure, and never a second build */
  memset(&g_build_mock, 0, sizeof g_build_mock);
  g_build_mock.refuse_zero_int4 = true;
  g_build_mock.refuse_lanes = true;
  g_build_mock.dense_bytes = 79 * GiB;
  g_build_mock.total_room = 80 * GiB;
  {
    Server sv = {.max_ctx = 4096, .max_tokens = 512, .ram_kept = FIT_RAM_FREE};
    Conv conv[2] = {{0}};
    const OsmosOptions o = {.max_ctx = 4096, .max_tokens = 512, .budget = 0, .int4 = true, .int4_dense = false};
    err[0] = 0;
    assert(!serve_build(&sv, conv, 2, &moe, o, err));
    assert(g_build_mock.calls == 1 && sv.e == NULL);
    assert(strstr(err, "--int4") && strstr(err, "1.00 GiB") && strstr(err, "2 lanes") && strstr(err, "--int4-dense") &&
           strstr(err, "a GPU allocation refused"));
  }
  memset(&g_build_mock, 0, sizeof g_build_mock);
  printf("  serve_build --int4/--int4-dense auto-budget (MoE FIT_BUDGET_NOW, dense 0, --int4-dense sized, lanes "
         "refused as --int4's) ok\n");
}

static uint32_t reused_of(const char *out, int rid)
{
  char pfx[32];
  snprintf(pfx, sizeof pfx, "DONE %d ", rid);
  const char *d = strstr(out, pfx);
  uint32_t reused = UINT32_MAX;
  assert(d && sscanf(d, "DONE %*d %*d %*u %*f %*f %*s %*d %*d %u", &reused) == 1);
  return reused;
}

/* two conversations with the same 300 tokens at their start, on two lanes, a rollback's reach past the rest of either:
   the second must not cost the first what it holds - its next turn reads its new tokens alone, with Slots or without */
static void test_deep_reach_lanes(void)
{
  char err[OSMOS_ERR] = "";
  for (int kept = 0; kept < 2; kept++)
  {
    SlotsOptions so = {NULL, 4, 1 << 20, 0, 16, 0, 42, false};
    g_session_slots = kept ? slots_create(&so, err) : NULL;
    assert(!kept || g_session_slots);
    g_seq_reach = 2048;
    Osmos eng = {.kv_pages = 16, .kv_page_tokens = 512, .next_tok = 7};
    char first[4096], rest[8192];
    size_t nf = 0, nr = 0;
    nf += (size_t)snprintf(first, sizeof first, "GEN 1 rid=1 ");
    for (int t = 0; t < 400; t++)
      nf += (size_t)snprintf(first + nf, sizeof first - nf, "%s%d", t ? "," : "", t < 300 ? 5 + t : 1000 + t);
    nf += (size_t)snprintf(first + nf, sizeof first - nf, "\n");
    for (int rid = 2; rid <= 3; rid++) /* the second conversation, then the first's next turn */
    {
      nr += (size_t)snprintf(rest + nr, sizeof rest - nr, "GEN 1 rid=%d ", rid);
      for (int t = 0; t < (rid == 2 ? 400 : 410); t++)
        nr += (size_t)snprintf(rest + nr, sizeof rest - nr, "%s%d", t ? "," : "",
                               t < 300 ? 5 + t : (rid == 2 ? 2000 : 1000) + t);
      nr += (size_t)snprintf(rest + nr, sizeof rest - nr, "\n");
    }
    int rc = -1;
    char *o = run_session_after(&eng, 2, true, NULL, first, nf, "DONE 1 ", rest, 3, 0, &rc, NULL);
    assert(rc == 0 && reused_of(o, 1) == 0);
    assert(reused_of(o, 2) == (kept ? 300u : 0u)); /* kept first: the start is reused; not kept: the empty lane */
    assert(reused_of(o, 3) == 400);
    free(o);
    slots_destroy(g_session_slots);
    g_session_slots = NULL, g_seq_reach = OSMOS_MAX_BLOCK;
  }
}

static void test_cli_dense_quant(void)
{
  ServeArgs a;
  char err[OSMOS_ERR] = "";
  char *ok_q8[] = {"osmos-serve", "--model", "m.gguf", "--q8-dense"};
  assert(serve_cli_parse(4, ok_q8, &a, err) && a.q8_dense && !a.q5k_dense && !a.calib);
  char *ok_q5[] = {"osmos-serve", "--model", "m.gguf", "--q5k-dense", "--calib", "im.gguf"};
  assert(serve_cli_parse(6, ok_q5, &a, err) && a.q5k_dense && !a.q8_dense && a.calib && !strcmp(a.calib, "im.gguf"));
  char *both[] = {"osmos-serve", "--model", "m.gguf", "--q8-dense", "--q5k-dense"};
  assert(!serve_cli_parse(5, both, &a, err) && strstr(err, "cannot be combined"));
  char *calib_only[] = {"osmos-serve", "--model", "m.gguf", "--calib", "im.gguf"};
  assert(!serve_cli_parse(5, calib_only, &a, err) && strstr(err, "--calib requires"));

  /* fit_hint path must change when dense_quant or calib changes */
  char dir[] = "/tmp/osmos-dq-fit-XXXXXX";
  assert(mkdtemp(dir) != NULL);
  char mf[PATH_MAX], cf[PATH_MAX], p0[PATH_MAX], p1[PATH_MAX], p2[PATH_MAX], p3[PATH_MAX];
  snprintf(mf, sizeof mf, "%s/m.gguf", dir);
  snprintf(cf, sizeof cf, "%s/c.gguf", dir);
  FILE *f = fopen(mf, "wb");
  assert(f && fwrite("x", 1, 1, f) == 1 && fclose(f) == 0);
  f = fopen(cf, "wb");
  assert(f && fwrite("y", 1, 1, f) == 1 && fclose(f) == 0);
  OsmosFiles files = {.model = mf};
  OsmosOptions o = {.max_ctx = 4096, .max_tokens = 2048};
  assert(serve_fit_hint_path(p0, sizeof p0, dir, "gpu0", &files, &o, 1, NULL, 0));
  o.dense_quant = OSMOS_DQ_Q8;
  assert(serve_fit_hint_path(p1, sizeof p1, dir, "gpu0", &files, &o, 1, NULL, 0));
  o.dense_quant = OSMOS_DQ_Q5K;
  assert(serve_fit_hint_path(p2, sizeof p2, dir, "gpu0", &files, &o, 1, NULL, 0));
  o.calib = cf;
  assert(serve_fit_hint_path(p3, sizeof p3, dir, "gpu0", &files, &o, 1, NULL, 0));
  assert(strcmp(p0, p1) != 0 && strcmp(p1, p2) != 0 && strcmp(p2, p3) != 0);
  unlink(mf);
  unlink(cf);
  rmdir(dir);
}

static void test_adapter_cli_overrides(void)
{
  ServeArgs a;
  char err[OSMOS_ERR] = "";
  char *ok_argv[] = {"osmos-serve",     "--model",  "/m.gguf", "--adapter",        "/a.gguf",
                     "--adapter-strength", "1.25",  "--adapter-rank", "3",         "--adapter-layers",
                     "4:28"};
  assert(serve_cli_parse((int)(sizeof ok_argv / sizeof *ok_argv), ok_argv, &a, err));
  assert(a.adapter_strength == 1.25f && a.adapter_rank == 3u && !strcmp(a.adapter_layers, "4:28"));
  char *no_ad[] = {"osmos-serve", "--model", "/m.gguf", "--adapter-rank", "2"};
  assert(!serve_cli_parse(5, no_ad, &a, err) && strstr(err, "--adapter"));
  char *bad_str[] = {"osmos-serve", "--model", "/m.gguf", "--adapter", "/a.gguf", "--adapter-strength", "2.5"};
  assert(!serve_cli_parse(7, bad_str, &a, err));
  char *bad_rank[] = {"osmos-serve", "--model", "/m.gguf", "--adapter", "/a.gguf", "--adapter-rank", "9"};
  assert(!serve_cli_parse(7, bad_rank, &a, err));
  char *bad_lay[] = {"osmos-serve", "--model", "/m.gguf", "--adapter", "/a.gguf", "--adapter-layers", "10:5"};
  assert(!serve_cli_parse(7, bad_lay, &a, err));
}

static void test_no_cache_prompt(void)
{
  ServeArgs a;
  char err[OSMOS_ERR] = "";
  char *nc_argv[] = {"osmos-serve", "--model", "/m.gguf", "--no-cache-prompt"};
  assert(serve_cli_parse(4, nc_argv, &a, err) && a.no_cache_prompt);

  /* 1) per-request cache=0 on a 1-lane deep-reach engine (Muse-Glimmer warmup -> 4K scenario) and with Slots:
        rid=1 warms the lane, rid=2 (cache=0) starts completely cold (reused=0) and is not saved to Slots,
        rid=3 (normal, same prompt as rid=2) cannot reuse rid=2's uncacheable state */
  {
    SlotsOptions so = {NULL, 4, 1 << 20, 0, 16, 0, 42, false};
    g_session_slots = slots_create(&so, err);
    assert(g_session_slots);
    g_seq_reach = 2048;
    Osmos eng = {.kv_pages = 16, .kv_page_tokens = 512, .next_tok = 7};
    char first[4096], rest[8192];
    size_t nf = 0, nr = 0;
    nf += (size_t)snprintf(first, sizeof first, "GEN 1 rid=1 ");
    for (int t = 0; t < 200; t++)
      nf += (size_t)snprintf(first + nf, sizeof first - nf, "%s%d", t ? "," : "", t < 138 ? 5 + t : 1000 + t);
    nf += (size_t)snprintf(first + nf, sizeof first - nf, "\n");
    nr += (size_t)snprintf(rest + nr, sizeof rest - nr, "GEN 1 rid=2 cache=0 ");
    for (int t = 0; t < 200; t++)
      nr += (size_t)snprintf(rest + nr, sizeof rest - nr, "%s%d", t ? "," : "", t < 138 ? 5 + t : 2000 + t);
    nr += (size_t)snprintf(rest + nr, sizeof rest - nr, "\nGEN 1 rid=3 ");
    for (int t = 0; t < 200; t++)
      nr += (size_t)snprintf(rest + nr, sizeof rest - nr, "%s%d", t ? "," : "", t < 138 ? 5 + t : 2000 + t);
    nr += (size_t)snprintf(rest + nr, sizeof rest - nr, "\n");
    int rc = -1;
    char *o = run_session_after(&eng, 1, true, NULL, first, nf, "DONE 1 ", rest, 3, 0, &rc, NULL);
    assert(rc == 0 && reused_of(o, 1) == 0 && reused_of(o, 2) == 0 && reused_of(o, 3) == 0);
    /* rid=1 (normal, 200 prompt + 1 decoded tok=7) was still saved to Slots when evicted by rid=2;
       rid=2 (cache=0) was NOT saved to Slots */
    uint32_t slen = 0;
    int32_t p1[201], p2[201];
    for (int t = 0; t < 200; t++)
      p1[t] = t < 138 ? 5 + t : 1000 + t, p2[t] = t < 138 ? 5 + t : 2000 + t;
    p1[200] = 7, p2[200] = 7;
    assert(slots_find(g_session_slots, p1, 201, 0, &slen) >= 0 && slen >= 200);
    assert(slots_find(g_session_slots, p2, 201, 0, &slen) < 0);
    free(o);
    slots_destroy(g_session_slots);
    g_session_slots = NULL, g_seq_reach = OSMOS_MAX_BLOCK;
  }

  /* 2) server-wide --no-cache-prompt forces reused=0 on all requests even on identical prompts */
  {
    g_session_no_cache = true;
    g_seq_reach = 2048;
    Osmos eng = {.kv_pages = 16, .kv_page_tokens = 512, .next_tok = 7};
    const char *in = "GEN 1 rid=1 5,6,7,8,9,10\nGEN 1 rid=2 5,6,7,8,9,10\n";
    int rc = -1;
    char *o = run_session_after(&eng, 1, true, NULL, in, strlen(in), NULL, NULL, 2, 0, &rc, NULL);
    assert(rc == 0 && reused_of(o, 1) == 0 && reused_of(o, 2) == 0);
    free(o);
    g_session_no_cache = false, g_seq_reach = OSMOS_MAX_BLOCK;
  }
  printf("  no-cache-prompt (CLI, GEN cache=0, server-wide --no-cache-prompt) ok\n");
}

static void test_auto_stream_ngram(void)
{
  ServeArgs a;
  char err[OSMOS_ERR] = "";
  char *res_argv[] = {"osmos-serve", "--model", "/m.gguf", "--no-stream-ngram"};
  assert(serve_cli_parse(4, res_argv, &a, err) && a.no_stream_ngram && !a.stream_ngram);

  const uint64_t GiB = 1ull << 30;
  const uint64_t eng = 39u * GiB;
  const uint64_t kv1m = 13u * GiB;
  const uint64_t kv256k = 3u * GiB;
  const uint64_t lane1 = 600ull << 20;
  const uint64_t lane8 = 8u * lane1;
  const uint64_t lane16 = 16u * lane1;

  /* no engram -> never stream */
  assert(!serve_auto_stream_ngram(24u * GiB, 24u * GiB, 20u * GiB, 0, kv1m, lane1, 0, false));
  /* 128 GiB Strix Halo (~113 GiB room): FP8 1M ctx @ 8 or 16 lanes & INT4/Q4 all stay resident */
  assert(!serve_auto_stream_ngram(113u * GiB, 113u * GiB, 77u * GiB, eng, kv1m, lane8, 0, false));
  assert(!serve_auto_stream_ngram(113u * GiB, 113u * GiB, 77u * GiB, eng, kv1m, lane16, 0, false));
  assert(!serve_auto_stream_ngram(113u * GiB, 113u * GiB, 61u * GiB, eng, kv1m, lane16, 0, false));
  /* 96 GiB Blackwell (~95 GiB room): Q4/INT4 @ 8 lanes resident; FP8 @ 1 lane resident; FP8 @ 8 lanes 1M auto-streams,
     while FP8 @ 8 lanes 256K stays resident */
  assert(!serve_auto_stream_ngram(95u * GiB, 95u * GiB, 61u * GiB, eng, kv1m, lane8, 0, false));
  assert(!serve_auto_stream_ngram(95u * GiB, 95u * GiB, 77u * GiB, eng, kv1m, lane1, 0, false));
  assert(serve_auto_stream_ngram(95u * GiB, 95u * GiB, 77u * GiB, eng, kv1m, lane8, 0, false));
  assert(!serve_auto_stream_ngram(95u * GiB, 95u * GiB, 77u * GiB, eng, kv256k, lane8, 0, false));
  /* <= 64 GiB systems (64 GiB Strix Halo ~55 GiB, 48 GiB, 32 GiB 5090): always auto-stream */
  assert(serve_auto_stream_ngram(55u * GiB, 55u * GiB, 56u * GiB, eng, kv1m, lane1, 0, false));
  assert(serve_auto_stream_ngram(31u * GiB, 31u * GiB, 56u * GiB, eng, kv1m, lane1, 0, false));
  /* Multi-GPU: 2x 32 GiB (gpu0=31 GiB < 39+12) auto-streams; 2x 96 GiB (gpu0=95 GiB, tot=190 GiB) stays resident */
  assert(serve_auto_stream_ngram(31u * GiB, 120u * GiB, 77u * GiB, eng, kv1m, lane8, 0, true));
  assert(!serve_auto_stream_ngram(95u * GiB, 190u * GiB, 77u * GiB, eng, kv1m, lane16, 0, true));
  /* Explicit small --budget below total weights forces streaming */
  assert(serve_auto_stream_ngram(113u * GiB, 113u * GiB, 77u * GiB, eng, kv1m, lane1, 40u * GiB, false));
  /* Overflow / zero room fail closed to streaming */
  assert(serve_auto_stream_ngram(0, 0, 77u * GiB, eng, kv1m, lane1, 0, false));
  assert(serve_auto_stream_ngram(UINT64_MAX, UINT64_MAX, UINT64_MAX - 10, eng, kv1m, lane1, 0, false));
  printf("  auto stream_ngram (CLI --no-stream-ngram + deterministic VRAM policy) ok\n");
}

static void extract_toks(const char *out, long long rid, int32_t *dst, int *n_out, int cap)
{
  *n_out = 0;
  char pfx[32];
  const int pl = snprintf(pfx, sizeof pfx, "T %lld ", rid);
  for (const char *p = out; p && *p;)
  {
    const char *nl = strchr(p, '\n');
    const size_t len = nl ? (size_t)(nl - p) : strlen(p);
    if (len > (size_t)pl && !memcmp(p, pfx, (size_t)pl) && *n_out < cap)
      dst[(*n_out)++] = (int32_t)strtol(p + pl, NULL, 10);
    p = nl ? nl + 1 : NULL;
  }
}

static void test_thinking_budget(void)
{
  /* 1) Prompt-opened budget=3, multi-token force=99,100: emits 3 think toks, forces 99,100 in one batch,
        calls osmos_sample_except banning EOS (1), then emits answer + EOS */
  {
    const int32_t sc[] = {10, 11, 12, 77, 1};
    const int32_t ex[] = {76};
    Osmos eng = {.kv_pages = 8, .kv_page_tokens = 512, .script = sc, .script_n = 5, .except_script = ex, .except_script_n = 1};
    const char *in = "GEN 16 rid=1 think_budget=3 think_close=99 think_force=99,100 5,6,7\n";
    int rc = -1;
    char *o = run_session(&eng, 1, true, in, strlen(in), 1, 0, &rc);
    int32_t got[32];
    int ng = 0;
    extract_toks(o, 1, got, &ng, 32);
    const int32_t want[] = {10, 11, 12, 99, 100, 76, 77, 1};
    assert(rc == 0 && ng == 8 && memcmp(got, want, sizeof want) == 0);
    assert(eng.except_calls == 1 && eng.last_n_except == 1 && eng.last_except[0] == 1);
    assert(eng.max_batch_n == 3); /* [12, 99, 100] in one osmos_batch */
    free(o);
  }

  /* 2) Tightest budget=1 right from prefill's first token */
  {
    const int32_t sc[] = {10, 1};
    const int32_t ex[] = {80};
    Osmos eng = {.kv_pages = 8, .kv_page_tokens = 512, .script = sc, .script_n = 2, .except_script = ex, .except_script_n = 1};
    const char *in = "GEN 16 rid=1 think_budget=1 think_close=99 think_force=99 5,6,7\n";
    int rc = -1;
    char *o = run_session(&eng, 1, true, in, strlen(in), 1, 0, &rc);
    int32_t got[16];
    int ng = 0;
    extract_toks(o, 1, got, &ng, 16);
    const int32_t want[] = {10, 99, 80, 1};
    assert(rc == 0 && ng == 4 && memcmp(got, want, sizeof want) == 0);
    free(o);
  }

  /* 3) Natural close on exact boundary (token 3 == think_close): must NOT inject think_force */
  {
    const int32_t sc[] = {10, 11, 99, 80, 1};
    Osmos eng = {.kv_pages = 8, .kv_page_tokens = 512, .script = sc, .script_n = 5};
    const char *in = "GEN 16 rid=1 think_budget=3 think_close=99 think_force=99,100 5,6,7\n";
    int rc = -1;
    char *o = run_session(&eng, 1, true, in, strlen(in), 1, 0, &rc);
    int32_t got[16];
    int ng = 0;
    extract_toks(o, 1, got, &ng, 16);
    const int32_t want[] = {10, 11, 99, 80, 1};
    assert(rc == 0 && ng == 5 && memcmp(got, want, sizeof want) == 0 && eng.except_calls == 0);
    free(o);
  }

  /* 4) Speculative THINK_WAIT -> THINK_IN -> THINK_FORCE mid-draft rollback + think_ban + think_multi=1 + force2:
        prefill emits 10 (open[0]); draft block proposes [11, 20, 21, 22, 23]; target accepts all;
        budget=2 cuts at 21 (rolls back 22,23, never emits them!), forces [50,51,52] banning think_ban=11 & EOS=1,
        emits 60, then model re-enters open [10,11] (with 11 drafted!) -> immediately forces force2 [50,51,53]
        with 0 extra think toks! */
  {
    /* indexed by generated token position 0..14 (prompt length = 3):
       0:10, 1:11, 2:20, 3:21, 4:22, 5:23, 6:24, 7:(ex->60), 8:10, 9:11, 10:20, 11:21, 12:(f2), 13:(ex->88), 14:1 */
    const int32_t psc[] = {10, 11, 20, 21, 22, 23, 24, 99, 10, 11, 20, 21, 99, 99, 1};
    const int32_t ex[] = {60, 88};
    Osmos eng = {.kv_pages = 8,
                 .kv_page_tokens = 512,
                 .block = 5,
                 .draft_cnt = 5,
                 .draft_toks = {11, 20, 21, 22, 23},
                 .pos_script = psc,
                 .pos_script_n = 15,
                 .pos_script_base = 3,
                 .except_script = ex,
                 .except_script_n = 2};
    const char *in = "GEN 32 rid=1 spec=1 think_budget=2 think_close=50 think_open=10,11 "
                     "think_force=50,51,52 think_ban=11 think_multi=1 think_force2=50,51,53 5,6,7\n";
    int rc = -1;
    char *o = run_session(&eng, 1, true, in, strlen(in), 1, 0, &rc);
    int32_t got[32];
    int ng = 0;
    extract_toks(o, 1, got, &ng, 32);
    const int32_t want[] = {10, 11, 20, 21, 50, 51, 52, 60, 10, 11, 50, 51, 53, 88, 1};
    assert(rc == 0 && ng == 15 && memcmp(got, want, sizeof want) == 0);
    assert(eng.except_calls == 2 && eng.seed_calls > 0);
    /* second force (force2) bans EOS=1 only, not think_ban=11 */
    assert(eng.last_n_except == 1 && eng.last_except[0] == 1);
    free(o);
  }

  /* 5) KV-full draft-strip to k=0 during multi-token think_force=50,51,52: degrades smoothly to 1 tok/round */
  {
    const int32_t sc[] = {10, 11, 1};
    const int32_t ex[] = {80};
    Osmos eng = {.kv_pages = 8,
                 .kv_page_tokens = 512,
                 .fail_batch_kv_full_if_drafted = true,
                 .script = sc,
                 .script_n = 3,
                 .except_script = ex,
                 .except_script_n = 1};
    const char *in = "GEN 16 rid=1 think_budget=2 think_close=50 think_force=50,51,52 5,6,7\n";
    int rc = -1;
    char *o = run_session(&eng, 1, true, in, strlen(in), 1, 0, &rc);
    int32_t got[16];
    int ng = 0;
    extract_toks(o, 1, got, &ng, 16);
    const int32_t want[] = {10, 11, 50, 51, 52, 80, 1};
    assert(rc == 0 && ng == 7 && memcmp(got, want, sizeof want) == 0);
    assert(eng.except_calls == 1);
    free(o);
  }

  /* 6) limit boundary mid-think_force: max_new=4, budget=2, force=50,51,52 -> emits 4 tokens & stops length */
  {
    const int32_t sc[] = {10, 11, 12};
    Osmos eng = {.kv_pages = 8, .kv_page_tokens = 512, .script = sc, .script_n = 3};
    const char *in = "GEN 4 rid=1 think_budget=2 think_close=50 think_force=50,51,52 5,6,7\n";
    int rc = -1;
    char *o = run_session(&eng, 1, true, in, strlen(in), 1, 0, &rc);
    int32_t got[16];
    int ng = 0;
    extract_toks(o, 1, got, &ng, 16);
    const int32_t want[] = {10, 11, 50, 51};
    assert(rc == 0 && ng == 4 && memcmp(got, want, sizeof want) == 0);
    assert(strstr(o, "DONE 1 4 3 ") && strstr(o, " length "));
    free(o);
  }

  /* 7) Vocab upper-bound validation rejects out-of-range think_* IDs and EOS inside think_force */
  {
    Osmos eng = {.kv_pages = 8, .kv_page_tokens = 512, .vocab = 100, .next_tok = 1};
    const char *in = "GEN 8 rid=1 think_budget=2 think_close=50 think_force=150 5,6,7\n";
    int rc = -1;
    char *o = run_session(&eng, 1, true, in, strlen(in), 0, 1, &rc);
    assert(rc == 0 && strstr(o, "ERR 1 think_* token id past the vocabulary") != NULL);
    free(o);
    const char *in_eos = "GEN 8 rid=1 think_budget=2 think_close=50 think_force=50,1 5,6,7\n";
    o = run_session(&eng, 1, true, in_eos, strlen(in_eos), 0, 1, &rc);
    assert(rc == 0 && strstr(o, "ERR 1 ") != NULL);
    free(o);
  }

  /* 8) Large think_budget > INT_MAX+1 in round_lane_cap must not wrap negative or bypass draft cap */
  {
    const int32_t psc[] = {10, 11, 12, 13, 14, 1};
    Osmos eng = {.kv_pages = 8,
                 .kv_page_tokens = 512,
                 .block = 4,
                 .draft_cnt = 4,
                 .draft_toks = {11, 12, 13, 14},
                 .pos_script = psc,
                 .pos_script_n = 6,
                 .pos_script_base = 3};
    const char *in = "GEN 16 rid=1 spec=1 think_budget=2147483649 think_close=50 think_force=50 5,6,7\n";
    int rc = -1;
    char *o = run_session(&eng, 1, true, in, strlen(in), 1, 0, &rc);
    int32_t got[16];
    int ng = 0;
    extract_toks(o, 1, got, &ng, 16);
    const int32_t want[] = {10, 11, 12, 13, 14, 1};
    assert(rc == 0 && ng == 6 && memcmp(got, want, sizeof want) == 0);
    free(o);
  }

  /* 9) think_multi=1 keeps enforcing budget on a 3rd thinking block via think_force2 */
  {
    const int32_t sc[] = {10, 20, 10, 10, 1};
    const int32_t ex[] = {60, 70, 80};
    Osmos eng = {.kv_pages = 8,
                 .kv_page_tokens = 512,
                 .script = sc,
                 .script_n = 5,
                 .except_script = ex,
                 .except_script_n = 3};
    const char *in = "GEN 32 rid=1 think_budget=1 think_close=50 think_open=10 "
                     "think_force=50,51 think_multi=1 think_force2=50,52 5,6,7\n";
    int rc = -1;
    char *o = run_session(&eng, 1, true, in, strlen(in), 1, 0, &rc);
    int32_t got[32];
    int ng = 0;
    extract_toks(o, 1, got, &ng, 32);
    const int32_t want[] = {10, 20, 50, 51, 60, 10, 50, 52, 70, 10, 50, 52, 80, 1};
    assert(rc == 0 && ng == 14 && memcmp(got, want, sizeof want) == 0 && eng.except_calls == 3);
    free(o);
  }
  printf("  thinking budget (prompt-open, budget=1, exact-close, spec cut+rollback, ban+multi+force2+3rd, kv-strip, limit, large-budget, vocab+eos) ok\n");
}

int main(void)
{
  signal(SIGPIPE, SIG_IGN); /* as osmos-serve does */
  printf("[test_serve_safety] start\n");
  test_cut_mid_round();
  test_serve_build_int4();
  test_cli();
  test_cli_dense_quant();
  test_adapter_cli_overrides();
  test_no_cache_prompt();
  test_auto_stream_ngram();
  test_thinking_budget();
  test_fit_hint();
  test_images_rows();
  test_multi_and_round();
  test_shared_start_lanes();
  test_deep_reach_lanes();
  test_signals_and_setup();
  printf("[test_serve_safety] ok\n");
  return 0;
}
