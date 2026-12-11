/* the recur module's runtime (osmos/recur/recur.h; #93's src/ds4/hip_ds4_loop.c, made the module's): the adapter on
   the GPU (F32), the sub-batches' anchors and LoopCD references, the visits' bridges and LoRAs - each a family's
   forward calls at its visits. without an adapter or at T = 1 nothing here is made: the family runs its stock layers */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <hip/hip_runtime_api.h>

#include "osmos/gpu/bufs.h"
#include "osmos/gpu/recur_ops.h"
#include "osmos/model/fnv.h"
#include "osmos/recur/fold.h"
#include "osmos/model/tensor.h"
#include "osmos/recur/recur.h"
#include "osmos/err.h"
#include "recur_gated.h"
#include "recur_hist.h"

typedef struct EntryDev
{
  float *gs, *gm, *a, *b;
  bool zero; /* gs and gm 0 everywhere: the anchor itself (the reference's short circuit) */
} EntryDev;

struct Recur
{
  RecurSchedule sch;
  GpuBufs bufs;
  RecurFormat format;
  int T, trained;
  uint32_t hc, d, aux, subs, entry_rank;
  uint32_t cd_width; /* LoopCD's RMS row: d (a stream's: R5-A, per_stream) or hc d (a token's: alesha-v3's global) */
  float omega;
  RecurLoraDev lora[RECUR_LAYERS_MAX][RECUR_SITES_MAX]; /* R5-A's (a NULL: the site not adapted on the layer) */
  RecurV3Loras *v3;                                    /* alesha-v3's, a layer's [site][pass] (NULL: R5-A's) */
  EntryDev entry[RECUR_SLOTS_MAX];
  float **anchor, **anchor_aux, **ref_h; /* a sub-batch's own: the prelude's end (h, aux), LoopCD's reference */
  float **exit;                          /* a sub-batch's own: the core's exit of the pass before (a mixer's source) */
  float *scratch;                        /* the entry's (recur_entry_r5a_scratch of a sub-batch's rows) */
  float *mid, *mid2; /* a site's x a (a step's every row: the shared expert's run them all), on the default stream and
                        on the family's other (alesha-v3's) */
  uint64_t mid_cap;  /* each one's capacity in floats (allows split-parts decode when >= n*groups*256) */
  RecurGated *gated;                     /* alesha-v3's bridges (n_gated); entry_at, mixer_at[layer]: theirs, or -1 */
  int n_gated, entry_at;
  int16_t mixer_at[RECUR_LAYERS_MAX];
  float *bscratch;                       /* their launches' (recur_gated_scratch) */
  RecurHist *hist;                       /* the depth-attention bridges and their history (Loop4-HC), or NULL */
  uint8_t *prompt_rows;                  /* Prompt-Split's: a build's rows of 1 (a read step's every row a prompt's) */
  uint64_t identity;
  char line[512];                        /* recur_line's */
  const char *unused_as;                 /* recur_unused's: the adapter's tensors accepted unused (static), or NULL */
};

static bool alloc(Recur *r, void *p, uint64_t bytes) { return gpu_bufs_one(&r->bufs, r->bufs.ledger, p, bytes); }

static bool copy(void *dst, const void *src, uint64_t bytes)
{
  return hipMemcpyAsync(dst, src, bytes, hipMemcpyDeviceToDevice, NULL) == hipSuccess;
}

/* t's values, F32, into dev (n of them, the shape the loader checked); zero: whether every one is 0 */
static bool put_f32(const RecurTensor *t, float *dev, uint64_t n, bool *zero, char *err)
{
  uint64_t got = 0;
  float *v = tensor_f32(t->file, t->t, &got);
  bool ok = v && got == n;
  if (ok && zero)
    for (uint64_t i = 0; i < n && *zero; i++)
      *zero = v[i] == 0.0f;
  ok = ok && hipMemcpy(dev, v, n * sizeof *v, hipMemcpyHostToDevice) == hipSuccess;
  free(v);
  return ok || osmos_fail(err, "recur: %s could not be read to the GPU", t->t->name);
}

static bool put_lora(Recur *r, const RecurModel *m, const RecurLora *lo, char *err)
{
  const RecurSite *site = &m->site[lo->site];
  const uint64_t rk = lo->rank, na = (uint64_t)site->in * rk, nb = rk * site->out, F = sizeof(float);
  RecurLoraDev *d = &r->lora[lo->layer][lo->site]; /* (the buffers recorded at d's own fields: freed through them) */
  *d = (RecurLoraDev){NULL, NULL, site->in, site->out, lo->rank, lo->groups, lo->scale};
  if (!alloc(r, &d->a, lo->groups * na * F) || !alloc(r, &d->b, lo->groups * nb * F))
    return osmos_fail(err, "recur: GPU memory refused (the adapters)");
  float *a = (float *)d->a, *b = (float *)d->b;
  for (uint32_t k = 0; k < lo->groups; k++)
    if (!put_f32(&lo->a[k], a + k * na, na, NULL, err) || !put_f32(&lo->b[k], b + k * nb, nb, NULL, err))
      return false;
  return true;
}

static bool put_entry(Recur *r, const RecurBridge *br, int q, char *err)
{
  const uint64_t hc = r->hc, D = r->d, rk = br->rank, F = sizeof(float);
  const RecurTensor *p = br->part[q];
  EntryDev *d = &r->entry[q];
  bool zs = true, zm = true;
  if (!alloc(r, &d->gs, hc * D * F) || !alloc(r, &d->gm, hc * D * F) || !alloc(r, &d->a, 2 * D * rk * F) ||
      !alloc(r, &d->b, rk * D * F))
    return osmos_fail(err, "recur: GPU memory refused (the entries)");
  if (!put_f32(&p[RECUR_R5A_GS], d->gs, hc * D, &zs, err) || !put_f32(&p[RECUR_R5A_GM], d->gm, hc * D, &zm, err) ||
      !put_f32(&p[RECUR_R5A_A], d->a, 2 * D * rk, NULL, err) || !put_f32(&p[RECUR_R5A_B], d->b, rk * D, NULL, err))
    return false;
  d->zero = zs && zm;
  return true;
}

#define RECUR_PROMPT_SPLIT_TAG 0x5350u /* "PS": a Prompt-Split build's identity apart from its Uniform one */

/* the format's tag, T, LoopCD's reference and omega, the trained passes, the adapter's files: #93's hash, in its order;
   then Prompt-Split when on (R5-A has none: its identity #93's) */
static uint64_t identity(const RecurSpec *s, const RecurOptions *o)
{
  const float cd = o->cd == 0.0f ? 0.0f : o->cd;
  const bool cd_first = cd != 0.0f && o->cd_first;
  uint32_t omega;
  memcpy(&omega, &cd, sizeof omega);
  uint64_t h = fnv_u64(s->tag | (uint64_t)o->passes << 8 | (uint64_t)cd_first, FNV_SEED);
  h = fnv_u64((uint64_t)omega << 32 | (uint32_t)s->trained, h);
  for (int i = 0; i < s->n_ident; i++)
  {
    char p[RECUR_PATH_MAX];
    const int n = snprintf(p, sizeof p, "%s/%s", s->dir, s->ident[i]);
    h = n > 0 && n < (int)sizeof p ? fnv_file(p, h) : fnv_u64(0, h);
  }
  return o->prompt_split ? fnv_u64(RECUR_PROMPT_SPLIT_TAG, h) : h;
}

static bool make(Recur *r, const RecurSpec *s, const RecurModel *m, const RecurOptions *o, const RecurBuild *b,
                 char *err)
{
  r->format = s->format, r->T = (int)o->passes, r->trained = s->trained, r->hc = m->hc, r->d = m->d;
  r->aux = b->aux, r->subs = b->subs, r->omega = o->cd;
  r->cd_width = s->format != RECUR_FMT_R5A && s->cd.rms == RECUR_CD_RMS_GLOBAL ? m->hc * m->d : m->d;
  if (s->cd.thinking_only && o->cd != 0.0f) /* (xupremix's: its rows would need to know they are thinking) */
    return osmos_fail(err, "recur: loop_cd_thinking (LoopCD on thinking tokens alone): not run by this build - "
                           "LoopCD off (omega 0) runs the adapter");
  if (!recur_schedule(s, m->n_layers, o->passes, o->cd, o->cd_first, o->prompt_split, &r->sch, err))
    return false;
  uint64_t widest = 0, max_groups = 0; /* a LoRA's groups x rank at most: the middle product's row */
  int skipped = 0;                      /* alesha-v3's LoRAs all zero at every pass (never uploaded) */
  for (int i = 0; i < s->n_lora; i++)
    max_groups = s->lora[i].groups > max_groups ? s->lora[i].groups : max_groups;
  if (s->format == RECUR_FMT_V3) /* alesha-v3's: folded a pass, all-zero ones skipped */
  {
    uint32_t w = 0;
    if (!(r->v3 = calloc(RECUR_LAYERS_MAX, sizeof *r->v3)))
      return osmos_fail(err, "out of memory");
    if (!recur_v3_loras_put(&r->bufs, s, m, (int)o->passes, r->v3, &w, &skipped, err))
      return false;
    widest = w;
  }
  bool exits = false;
  for (int i = 0; i < s->n_lora; i++)
  {
    if (s->format != RECUR_FMT_R5A)
      break;
    if (!put_lora(r, m, &s->lora[i], err))
      return false;
    const uint64_t gr = (uint64_t)s->lora[i].groups * s->lora[i].rank;
    widest = gr > widest ? gr : widest;
  }
  int entries = 0; /* (R5-A's entry: one a build) */
  for (int i = 0; i < s->n_bridges; i++)
    entries += s->bridge[i].kind == RECUR_ENTRY_R5A;
  if (entries > 1)
    return osmos_fail(err, "recur: %d R5-A entries (at most 1 in this build)", entries);
  r->entry_at = -1;
  memset(r->mixer_at, 0xff, sizeof r->mixer_at);
  if (s->format == RECUR_FMT_V3 && !(r->gated = calloc((size_t)s->n_bridges, sizeof *r->gated)))
    return osmos_fail(err, "out of memory");
  for (int i = 0; i < s->n_bridges; i++)
  {
    const RecurBridgeKind k = s->bridge[i].kind;
    if (k == RECUR_ENTRY_GATED || k == RECUR_MIXER_GATED) /* alesha-v3's: folded and uploaded */
    {
      if (!recur_gated_put(&r->bufs, s, i, (int)o->passes, &r->gated[r->n_gated], err))
        return false;
      if (k == RECUR_ENTRY_GATED)
        r->entry_at = r->n_gated;
      else
        r->mixer_at[s->bridge[i].layer] = (int16_t)r->n_gated;
      r->n_gated++;
      continue;
    }
    if (k == RECUR_ENTRY_HIST || k == RECUR_MIXER_HIST) /* (Loop4-HC's depth-attention bridges: recur_hist_make's) */
      continue;
    r->entry_rank = s->bridge[i].rank;
    for (int q = 0; q < s->bridge[i].n_slots; q++)
      if (!put_entry(r, &s->bridge[i], q, err))
        return false;
  }
  if (!recur_hist_make(s, o->passes, o->prompt_split, b, &r->bufs, &r->hist, err))
    return false;
  if (o->prompt_split && !(r->prompt_rows = malloc(b->rows)))
    return osmos_fail(err, "out of memory");
  if (r->prompt_rows)
    memset(r->prompt_rows, 1, b->rows);
  for (int v = 0; v < r->sch.n_visits && !r->hist; v++) /* (Loop4-HC's exits: its history's) */
    exits = exits || (r->sch.v[v].out & RECUR_OUT_EXIT);
  const uint64_t B = b->rows, hc = m->hc, D = m->d, F = sizeof(float);
  r->anchor = calloc(b->subs, sizeof *r->anchor), r->anchor_aux = calloc(b->subs, sizeof *r->anchor_aux);
  r->ref_h = calloc(b->subs, sizeof *r->ref_h), r->exit = calloc(b->subs, sizeof *r->exit);
  if (!r->anchor || !r->anchor_aux || !r->ref_h || !r->exit)
    return osmos_fail(err, "out of memory");
  const uint64_t min_split = 4ull * max_groups * RECUR_RANK_MAX;
  r->mid_cap = widest ? (uint64_t)b->max_tokens * widest : 0;
  if (widest && r->mid_cap < min_split)
    r->mid_cap = min_split;
  bool ok = (!r->entry_rank || alloc(r, &r->scratch, recur_entry_r5a_scratch(B * hc, r->entry_rank) * F)) &&
            (!r->n_gated || alloc(r, &r->bscratch, recur_gated_scratch(s) * F)) &&
            (!r->mid_cap || alloc(r, &r->mid, r->mid_cap * F)) &&
            (!r->mid_cap || s->format == RECUR_FMT_R5A || alloc(r, &r->mid2, r->mid_cap * F));
  for (uint32_t k = 0; ok && k < b->subs; k++)
    ok = alloc(r, &r->anchor[k], B * hc * D * F) && (!b->aux || alloc(r, &r->anchor_aux[k], B * b->aux * F)) &&
         (o->cd == 0.0f || alloc(r, &r->ref_h[k], B * hc * D * F)) &&
         (!exits || alloc(r, &r->exit[k], B * hc * D * F));
  r->identity = identity(s, o);
  if (!ok)
    return osmos_fail(err, "recur: GPU memory refused (the anchors)");
  static const char *const kFmt[] = {[RECUR_FMT_R5A] = "R5-A", [RECUR_FMT_V3] = "alesha-v3", [RECUR_FMT_L4HC] = "Loop4-HC"};
  char unused[96] = "";
  r->unused_as = s->n_unused ? (s->unused_as ? s->unused_as : "by name") : NULL;
  if (s->n_unused)
    snprintf(unused, sizeof unused, ", %d tensors unused (%s)", s->n_unused, s->unused_as ? s->unused_as : "by name");
  snprintf(r->line, sizeof r->line, "%.64s (%s): core [%d, %d), T %d (trained %d)%s, %d bridges, %d LoRAs (%d all "
           "zero, skipped)%s, %.1f MiB", s->ident[0], kFmt[s->format], s->core_start, s->core_end, r->T, s->trained,
           r->prompt_rows ? ", Prompt-Split" : "", s->n_bridges, s->n_lora, skipped, unused,
           (double)r->bufs.bytes / (1 << 20));
  return true;
}

bool recur_make(const RecurOptions *o, const RecurModel *m, const RecurBuild *b, Recur **out, char err[OSMOS_ERR])
{
  *out = NULL;
  if (!o->path && !o->passes && o->cd == 0.0f && !o->cd_first)
    return true;
  if (!o->path)
    return osmos_fail(err, "recur: passes or LoopCD options without an adapter");
  if (o->passes < 1 || o->passes > RECUR_PASSES_MAX)
    return osmos_fail(err, "recur: passes %u (1 .. %d)", o->passes, RECUR_PASSES_MAX);
  if (!isfinite(o->cd))
    return osmos_fail(err, "recur: LoopCD's omega not finite");
  if (!b->rows || !b->subs || !b->max_tokens)
    return osmos_fail(err, "recur: a build of no rows");
  RecurSpec *s = recur_spec_open(o->path, m, err);
  if (!s)
    return false;
  if (o->prompt_split && !s->prompt_split_ok) /* (at T = 1 too: an option the format has not is refused, not dropped) */
  {
    osmos_fail(err, "recur: Prompt-Split: not %s's (Loop4-HC's alone)", s->version);
    recur_spec_close(s);
    return false;
  }
  if (s->format == RECUR_FMT_L4HC && o->cd != 0.0f && !o->cd_first) /* (vllm_loop4hc's apply_loop_cd_hidden: m0) */
  {
    osmos_fail(err, "recur: Loop4-HC's LoopCD reads the first pass's exit, not the one before the last (cd_ref first)");
    recur_spec_close(s);
    return false;
  }
  bool ok = true;
  if (o->passes > 1) /* (T = 1: the adapter checked, nothing made - the stock forward) */
  {
    Recur *r = calloc(1, sizeof *r);
    if (!r)
      ok = osmos_fail(err, "out of memory");
    else
    {
      r->bufs.ledger = b->ledger;
      if (!(ok = make(r, s, m, o, b, err)))
        recur_destroy(r);
      else
        *out = r;
    }
  }
  recur_spec_close(s); /* (its tensors on the GPU now, or none wanted) */
  return ok;
}

void recur_destroy(Recur *r)
{
  if (!r)
    return;
  gpu_bufs_free(&r->bufs); /* (before the pointers it writes NULL to: the history's among them) */
  recur_hist_destroy(r->hist);
  free(r->prompt_rows);
  free(r->anchor), free(r->anchor_aux), free(r->ref_h), free(r->exit), free(r->gated), free(r->v3);
  free(r);
}

const RecurSchedule *recur_schedule_of(const Recur *r) { return r ? &r->sch : NULL; }

bool recur_in(Recur *r, const RecurHooks *k, const RecurVisit *v, const RecurRows *x, char err[OSMOS_ERR])
{
  if (!r || !x->n || !v->in)
    return true;
  if (k && k->flush && !k->flush(k->fam, err))
    return false;
  const uint64_t n = x->n, hc = r->hc, D = r->d, F = sizeof(float);
  const uint32_t sub = x->sub;
  bool ok = true;
  if ((v->in & RECUR_IN_ENTRY) && r->entry_at >= 0) /* alesha-v3's: the last pass's exit and the anchor */
    ok = recur_gated_entry(&r->gated[r->entry_at], v->pass, r->anchor[sub], x->h, x->n, r->bscratch);
  else if ((v->in & RECUR_IN_ENTRY) && r->hist) /* Loop4-HC's: the depth attention over the anchor and the exits */
  {
    if (!recur_hist_entry(r->hist, r->anchor[sub], v->pass, x, err))
      return false;
    ok = !r->aux || copy(x->aux, r->anchor_aux[sub], n * r->aux * F);
  }
  else if (v->in & RECUR_IN_ENTRY) /* the pass's slot (the last trained past them), the anchor's aux */
  {
    const EntryDev *e = &r->entry[(v->pass < r->trained ? v->pass : r->trained - 1) - 1];
    ok = (e->zero ? copy(x->h, r->anchor[sub], n * hc * D * F)
                  : recur_entry_r5a(r->anchor[sub], x->h, e->gs, e->gm, e->a, e->b, r->hc, r->d, r->entry_rank,
                                    x->n, r->scratch, x->h, NULL)) &&
         (!r->aux || copy(x->aux, r->anchor_aux[sub], n * r->aux * F));
  }
  if ((v->in & RECUR_IN_MIXER) && r->mixer_at[v->layer] >= 0) /* alesha-v3's: from the pass before's core exit */
    ok = ok && recur_gated_mixer(&r->gated[r->mixer_at[v->layer]], v->pass, x->h, r->exit[sub], x->n, r->bscratch);
  if (v->in & RECUR_IN_CD) /* LoopCD-Hidden: the last pass's exit against its reference, before the coda */
    ok = ok && recur_cd(x->h, r->ref_h[sub], r->omega, n * hc * D / r->cd_width, r->cd_width, x->h, NULL);
  if (!ok)
    return osmos_fail(err, "a GPU call failed (the recur module's entry)");
  return !(v->in & RECUR_IN_SPLIT) || recur_hist_split(r->hist, x, err); /* (after LoopCD: the prompt rows' exit 0) */
}

bool recur_out(Recur *r, const RecurHooks *k, const RecurVisit *v, const RecurRows *x, char err[OSMOS_ERR])
{
  if (!r || !x->n || !v->out)
    return true;
  if (k && k->flush && !k->flush(k->fam, err)) /* (h read whole) */
    return false;
  const uint64_t n = x->n, hc = r->hc, D = r->d, F = sizeof(float);
  bool ok = true;
  if (v->out & RECUR_OUT_ANCHOR) /* the prelude's streams, and the family's state beside them */
    ok = copy(r->anchor[x->sub], x->h, n * hc * D * F) &&
         (!r->aux || copy(r->anchor_aux[x->sub], x->aux, n * r->aux * F));
  if (!ok)
    return osmos_fail(err, "a GPU call failed (the recur module's anchor)");
  if (!recur_hist_out(r->hist, v, x, err)) /* a mixer after the layer, then its output kept (before LoopCD's ref) */
    return false;
  if (v->out & RECUR_OUT_CD_REF) /* LoopCD's reference: the pass before the last's exit, or the first's */
    ok = ok && copy(r->ref_h[x->sub], x->h, n * hc * D * F);
  if ((v->out & RECUR_OUT_EXIT) && !r->hist) /* the core's exit: the next pass's mixers' (Loop4-HC's: its history) */
    ok = ok && copy(r->exit[x->sub], x->h, n * hc * D * F);
  return ok || osmos_fail(err, "a GPU call failed (the recur module's anchor)");
}

/* the visit's LoRA of site on the device, or NULL: alesha-v3's a pass's (a coda LoRA's at pass 0), R5-A's one */
static const RecurLoraDev *lora_of(const Recur *r, const RecurVisit *v, uint32_t site)
{
  if (!r || !v->lora || site >= RECUR_SITES_MAX)
    return NULL;
  const RecurLoraDev *d = r->v3 ? &r->v3[v->layer][site][v->pass] : &r->lora[v->layer][site];
  return d->a ? d : NULL;
}

bool recur_lora_on(const Recur *r, const RecurVisit *v, uint32_t site) { return lora_of(r, v, site) != NULL; }

bool recur_lora_at(const Recur *r, const RecurVisit *v, uint32_t site, const RecurX *x, uint32_t n, float *y,
                   uint32_t ys, void *stream)
{
  const RecurLoraDev *d = lora_of(r, v, site);
  return !d || !n ||
         recur_lora_add_cap(d, x->x, x->xs, x->x16, n, stream && r->mid2 ? r->mid2 : r->mid, r->mid_cap, y, ys, stream);
}

bool recur_lora(const Recur *r, const RecurVisit *v, uint32_t site, const RecurX *x, uint32_t n, float *y, uint32_t ys)
{
  return recur_lora_at(r, v, site, x, n, y, ys, NULL);
}

uint64_t recur_identity(const Recur *r, uint64_t h) { return r ? fnv_u64(r->identity, h) : h; }

uint64_t recur_device_bytes(const Recur *r) { return r ? r->bufs.bytes : 0; }

bool recur_prompt_split(const Recur *r) { return r && r->prompt_rows; }

const uint8_t *recur_prompt_rows(const Recur *r) { return r ? r->prompt_rows : NULL; }

const char *recur_line(const Recur *r) { return r ? r->line : ""; }

const char *recur_unused(const Recur *r) { return r ? r->unused_as : NULL; }
