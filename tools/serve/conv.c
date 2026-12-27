/* a conversation: lifecycle, mark points, set-aside to Slots, prefix reach and continuation (serve.h) */
#include <stdlib.h>
#include <string.h>

#include "osmos/err.h"
#include "osmos/run/gpu.h"
#include "serve.h"

bool conv_create(Conv *c, const Server *sv)
{
  memset(c, 0, sizeof *c);
  c->read_every = osmos_reads_apart(sv->e) ? SERVE_READ_POINT : 0;
  return (c->s = oseq_create(sv->e, c->err)) != NULL;
}

void conv_destroy(Conv *c)
{
  oseq_destroy(c->s);
  free(c->held.v), free(c->prompt.buf), free(c->user.buf), free(c->read.buf);
  free(c->read_seqs), free(c->read_toks), free(c->read_spans);
  memset(c, 0, sizeof *c);
}

bool conv_restart(Conv *c, const Server *sv)
{
  (void)sv;
  c->held.n = 0, c->prompt.n = 0, c->user.n = 0, c->read.n = 0, c->prompt_len = 0, c->share = 0, c->no_cache = false;
  return oseq_reset(c->s, c->err);
}

void conv_take_point_back(Conv *c, Point *pt, uint32_t back, const char *what)
{
  pt->n = 0;
  if (back && back >= c->held.n)
    return;
  const uint64_t bytes = back ? oseq_mark_bytes_back(c->s, back) : oseq_mark_bytes(c->s);
  if (bytes > pt->cap)
  {
    void *q = realloc(pt->buf, bytes);
    if (!q)
    {
      out("NOTE a conversation's %s point (%.2f GiB) not kept: no memory for it\n", what,
          (double)bytes / SERVE_GIB);
      return;
    }
    pt->buf = q, pt->cap = bytes;
  }
  char err[OSMOS_ERR] = "";
  const bool ok = back ? oseq_mark_save_back(c->s, back, pt->buf, bytes, err)
                       : oseq_mark_save(c->s, pt->buf, bytes, err);
  if (ok)
    pt->bytes = bytes, pt->n = c->held.n - back;
  else
    out("NOTE a conversation's %s point not kept (%s)\n", what, err);
}

void conv_take_point(Conv *c, Point *pt, const char *what) { conv_take_point_back(c, pt, 0, what); }

static void drop_past(Conv *c, uint32_t n)
{
  if (c->prompt.n > n)
    c->prompt.n = 0;
  if (c->user.n > n)
    c->user.n = 0;
  if (c->read.n > n)
    c->read.n = 0;
}

static bool go_back(Conv *c, const Server *sv, Point *pt, bool *loaded)
{
  if (loaded)
    *loaded = false;
  if (oseq_mark_load(c->s, pt->buf, pt->bytes, c->err))
  {
    c->held.n = pt->n, c->prompt_len = pt->n;
    drop_past(c, pt->n);
    if (loaded)
      *loaded = true;
    return true;
  }
  out("NOTE a conversation's point not loaded back (%s): read again from its start\n", c->err);
  return conv_restart(c, sv);
}

bool conv_cancel_read(Conv *c, const Server *sv)
{
  c->share = 0;
  if (!osmos_reads_apart(sv->e))
  {
    if ((uint32_t)oseq_position(c->s) == c->held.n)
      return true;
    return conv_restart(c, sv);
  }
  const uint32_t a = c->prompt.n && c->prompt.n <= c->held.n ? c->prompt.n : 0;
  const uint32_t b = c->user.n && c->user.n <= c->held.n ? c->user.n : 0;
  const uint32_t r = c->read.n && c->read.n <= c->held.n ? c->read.n : 0;
  if (!a && !b && !r)
    return conv_restart(c, sv);
  if (r > a && r > b)
    return go_back(c, sv, &c->read, NULL); /* the points under it kept: a prompt edited before resending needs them */
  if (a > b)
    return go_back(c, sv, &c->prompt, NULL);
  const bool ok = go_back(c, sv, &c->user, NULL);
  if (ok)
    c->prompt.n = 0; /* stale prompt point below user must not pull a later turn back past it */
  return ok;
}

bool conv_failed(Conv *c, const Server *sv, char fatal_why[OSMOS_ERR])
{
  const bool alive = gpu_alive();
  if (alive && conv_restart(c, sv))
    return true;
  osmos_fail(fatal_why, "%s",
             alive ? (c->err[0] ? c->err : "a conversation could not be restarted after an error")
                   : "the GPU's state lost after an error: the engine cannot continue");
  return false;
}

static bool conv_save(void *ctx, StateSink sink, void *sink_ctx)
{
  Conv *c = ctx;
  return oseq_save_to(c->s, sink, sink_ctx, c->err);
}

static bool conv_load(void *ctx, uint64_t bytes, StateSource src, void *src_ctx)
{
  Conv *c = ctx;
  return oseq_load_from(c->s, bytes, src, src_ctx, c->err);
}

/* the sequence as it stands, its held tokens all of prompt math, to the store: whether it is kept there */
static bool put_aside(Conv *c, const Server *sv)
{
  if (!c->held.n || !slots_keeps(sv->slots, c->held.n) || slots_touch(sv->slots, c->held.v, c->held.n))
    return false;
  const uint64_t ev0 = slots_evictions(sv->slots), bytes = oseq_state_bytes(c->s);
  char serr[OSMOS_ERR] = "";
  bool kept = false, ok;
  void *st = slots_room(sv->slots, bytes, serr) ? malloc(bytes) : NULL;
  c->err[0] = '\0';
  if (st)
  {
    if (oseq_save(c->s, st, bytes, c->err))
      ok = slots_put(sv->slots, c->held.v, c->held.n, st, bytes, &kept, serr);
    else
      free(st), ok = false;
  }
  else
  {
    serr[0] = '\0';
    ok = slots_put_stream(sv->slots, c->held.v, c->held.n, bytes, conv_save, c, &kept, serr);
  }
  if (!ok)
    out("NOTE slots: a conversation of %u tokens not set aside (%s%s)\n", c->held.n, c->err, serr);
  else if (slots_evictions(sv->slots) > ev0)
    out("NOTE slots: evicted %llu conversation(s) to make room (ram=%u dir=%u)\n",
        (unsigned long long)(slots_evictions(sv->slots) - ev0), slots_in_ram(sv->slots), slots_in_dir(sv->slots));
  return ok && kept;
}

/* the read at c->share: the start kept, unless another lane kept it first (put_aside touches recency if present).
   one not kept is noted and the prompt reads on either way */
void conv_keep_start(Conv *c, const Server *sv)
{
  if (sv->slots && put_aside(c, sv))
    out("NOTE conv: %u tokens shared with another conversation, kept as a start\n", c->held.n);
  c->share = 0, c->err[0] = '\0';
}

void conv_set_aside(Conv *c, const Server *sv)
{
  if (!sv->slots || !c->held.n || c->no_cache || sv->no_cache_prompt)
    return;
  /* a cancelled read's point is all of prompt math: kept whole, not from an earlier point (conv_prompt has the
     engine refuse an end too near it) */
  if (osmos_reads_apart(sv->e) && !(c->read.n && c->read.n == c->held.n))
  {
    if (c->prompt.n && c->held.n > c->prompt.n)
    {
      if (!slots_keeps(sv->slots, c->prompt.n) || slots_touch(sv->slots, c->held.v, c->prompt.n))
        return;
      bool loaded = false;
      if (!go_back(c, sv, &c->prompt, &loaded) || !loaded)
        return;
    }
    else if (c->held.n > c->prompt_len)
    {
      if (!c->user.n || c->user.n > c->prompt_len || !slots_keeps(sv->slots, c->user.n) ||
          slots_touch(sv->slots, c->held.v, c->user.n))
        return;
      bool loaded = false;
      if (!go_back(c, sv, &c->user, &loaded) || !loaded)
        return;
    }
  }
  put_aside(c, sv);
}

static uint32_t common(const Ids *a, const int32_t *p, uint32_t n)
{
  uint32_t k = 0;
  while (k < a->n && k < n && a->v[k] == p[k])
    k++;
  return k;
}

static Point *furthest_point(Conv *c, uint32_t k)
{
  const uint32_t a = c->prompt.n <= k ? c->prompt.n : 0;
  const uint32_t b = c->user.n <= k ? c->user.n : 0;
  if (!a && !b)
    return NULL;
  return a >= b ? &c->prompt : &c->user;
}

bool conv_drops_prompt(const Conv *c, uint32_t k)
{
  const uint32_t cut = c->held.n > k ? c->held.n - k : 0;
  return cut > OSMOS_MAX_BLOCK && cut <= oseq_reach(c->s) && k + 1 < c->prompt_len;
}

uint32_t conv_reach(const Conv *c, const Server *sv, const int32_t *p, uint32_t n)
{
  if (c->no_cache || sv->no_cache_prompt)
    return 0;
  uint32_t held_n = c->held.n;
  if (osmos_reads_apart(sv->e) && c->held.n > c->prompt_len)
    held_n = c->prompt.n ? c->prompt.n : (c->user.n <= c->prompt_len ? c->user.n : 0);
  const Ids held = {c->held.v, held_n, 0};
  const uint32_t k = common(&held, p, n - 1);
  const uint32_t reach = held.n == c->held.n ? oseq_reach(c->s) : 0;
  if (k == held.n || held.n - k <= reach)
    return k;
  const uint32_t a = c->prompt.n <= k ? c->prompt.n : 0, b = c->user.n <= k ? c->user.n : 0;
  return a >= b ? a : b;
}

/* no conversation continues here past held.n: where this prompt leaves one that starts as it does (a client's system
   prompt and tools, again after its history is compacted or in its next chat), when that start is worth its own slot */
static void share_at(Conv *c, const Server *sv, uint32_t k, uint32_t n)
{
  if (sv->slots && sv->slot_shared && n > 1 && k > c->held.n && k > c->share && k < n - 1 &&
      slots_keeps(sv->slots, k - c->held.n))
    c->share = k;
}

static void share_from(Conv *c, const Server *sv, const int32_t *p, uint32_t n, uint32_t with_held)
{
  c->share = 0;
  if (!sv->slots || !sv->slot_shared || n <= 1)
    return;
  share_at(c, sv, with_held, n);
  share_at(c, sv, slots_shared(sv->slots, p, n - 1), n);
}

/* the same against a conversation another lane holds or reads (its m tokens q), which the store has not seen */
void conv_share_with(Conv *c, const Server *sv, const int32_t *q, uint32_t m, const int32_t *p, uint32_t n)
{
  if (!sv->slots || !sv->slot_shared || n <= 1)
    return;
  const Ids other = {.v = (int32_t *)q, .n = m};
  share_at(c, sv, common(&other, p, n - 1), n);
}

bool conv_continue_match(Conv *c, const Server *sv, const int32_t *p, uint32_t n, bool have_slot, int64_t slot_id,
                         uint32_t slot_len)
{
  c->share = 0;
  /* Resolve effective local prefix without mutating GPU state (avoids wasted oseq_mark_load on --no-slots switches
     and double oseq_mark_load when branching to c->user) */
  const bool apart = osmos_reads_apart(sv->e);
  /* a prompt that agrees past the lane's own prompt goes on into its reply: its next turn, no start two share */
  uint32_t k_share = (!c->no_cache && n > 1) ? common(&c->held, p, n - 1) : 0;
  if (k_share > c->prompt_len)
    k_share = 0;
  const bool need_back = apart && c->held.n > c->prompt_len;
  uint32_t held_n = c->no_cache ? 0 : c->held.n;
  Point *back_pt = NULL;
  if (held_n && need_back)
  {
    if (c->prompt.n)
      back_pt = &c->prompt, held_n = c->prompt.n;
    else if (c->user.n && c->user.n <= c->prompt_len)
      back_pt = &c->user, held_n = c->user.n;
    else
      held_n = 0;
  }
  const Ids held_view = {c->held.v, held_n, 0};
  const uint32_t k = common(&held_view, p, n - 1);
  enum { LOC_NONE, LOC_HELD, LOC_ROLL, LOC_POINT } loc = LOC_NONE;
  Point *pt = NULL;
  uint32_t local = 0;
  if (c->no_cache)
    ;
  else if (k == held_n && k)
  {
    if (back_pt)
      loc = LOC_POINT, pt = back_pt, local = held_n;
    else
      loc = LOC_HELD, local = k;
  }
  else if (!need_back && k && held_n - k <= oseq_reach(c->s))
    loc = LOC_ROLL, local = k;
  else if ((pt = furthest_point(c, k)) != NULL)
    loc = LOC_POINT, local = pt->n;

  uint32_t found_len = have_slot ? slot_len : 0;
  int64_t better_id = -1;
  if (sv->slots)
  {
    if (have_slot)
      better_id = (slot_id >= 0 && slot_len > local) ? slot_id : -1;
    else
      better_id = slots_find(sv->slots, p, n - 1, local, &found_len);
  }
  if (better_id < 0 && loc != LOC_NONE)
  {
    if (loc == LOC_HELD)
      return share_from(c, sv, p, n, k_share), c->via = "held", true;
    if (loc == LOC_ROLL && conv_drops_prompt(c, k))
      conv_set_aside(c, sv);
    if (loc == LOC_ROLL && oseq_rollback(c->s, c->held.n - k))
    {
      c->via = "rollback";
      c->held.n = k;
      if (c->prompt_len > k)
        c->prompt_len = k;
      drop_past(c, k);
      share_from(c, sv, p, n, k_share);
      return true;
    }
    if (loc == LOC_POINT)
    {
      const char *via = pt == &c->prompt ? "prompt-point" : "user-point";
      bool loaded = false;
      if (!go_back(c, sv, pt, &loaded))
        return false;
      if (loaded)
        return share_from(c, sv, p, n, k_share), c->via = via, true;
    }
  }
  const uint32_t prev_held = c->held.n, prev_prompt = c->prompt.n, prev_user = c->user.n;
  if (sv->slots && better_id >= 0)
    slots_pin(sv->slots, better_id);
  conv_set_aside(c, sv);
  int64_t id = -1;
  uint32_t len = 0;
  if (sv->slots)
  {
    if (better_id >= 0)
      id = slots_pinned(sv->slots), len = found_len;
    slots_pin(sv->slots, -1);
    if (id < 0 && local > 0)
      id = slots_find(sv->slots, p, n - 1, 0, &len);
  }
  c->via = "none";
  if (!conv_restart(c, sv))
    return false;
  if (id < 0)
  {
    if (prev_held || (sv->slots && (slots_in_ram(sv->slots) || slots_in_dir(sv->slots))))
      out("NOTE conv: full prefill (%u tokens, prev_held=%u common=%u prompt_pt=%u user_pt=%u slots=%u/%u)\n", n,
          prev_held, k, prev_prompt, prev_user, sv->slots ? slots_in_ram(sv->slots) : 0u,
          sv->slots ? slots_in_dir(sv->slots) : 0u);
    share_from(c, sv, p, n, k_share);
    return true;
  }
  c->via = "slot";
  char serr[OSMOS_ERR] = "";
  c->err[0] = '\0';
  if (!slots_read_stream(sv->slots, id, conv_load, c, serr))
  {
    out("NOTE slots: a kept conversation of %u tokens not taken back (%s%s)\n", len, serr, c->err);
    if (!conv_restart(c, sv))
      return false;
    return c->via = "none", share_from(c, sv, p, n, k_share), true;
  }
  if (!ids_push_n(&c->held, p, len))
    return osmos_fail(c->err, "out of memory (a kept conversation's tokens)"), false;
  c->prompt_len = len;
  if (apart)
    conv_take_point(c, &c->prompt, "prompt's");
  share_from(c, sv, p, n, k_share);
  return true;
}

bool conv_continue(Conv *c, const Server *sv, const int32_t *p, uint32_t n)
{
  return conv_continue_match(c, sv, p, n, false, -1, 0);
}
