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
#include "osmos/model/tensor.h"
#include "osmos/recur/recur.h"
#include "osmos/err.h"

typedef struct EntryDev
{
  float *gs, *gm, *a, *b;
  bool zero; /* gs and gm 0 everywhere: the anchor itself (the reference's short circuit) */
} EntryDev;

struct Recur
{
  RecurSchedule sch;
  GpuBufs bufs;
  int T, trained;
  uint32_t hc, d, aux, subs, entry_rank;
  float omega;
  RecurLoraDev lora[RECUR_LAYERS_MAX][RECUR_SITES_MAX]; /* a NULL: the site not adapted on the layer */
  EntryDev entry[RECUR_SLOTS_MAX];
  float **anchor, **anchor_aux, **ref_h; /* a sub-batch's own: the prelude's end (h, aux), LoopCD's reference */
  float *scratch;                        /* the entry's (recur_entry_r5a_scratch of a sub-batch's rows) */
  float *mid;                            /* a site's x a (a step's every row: the shared expert's run them all) */
  uint64_t mid_cap;                      /* mid's capacity in floats (allows split-parts decode when >= n*groups*256) */
  uint64_t identity;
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

/* the format's tag, T, LoopCD's reference and omega, the trained passes, the adapter's files: #93's hash, in its order */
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
  return h;
}

static bool make(Recur *r, const RecurSpec *s, const RecurModel *m, const RecurOptions *o, const RecurBuild *b,
                 char *err)
{
  r->T = (int)o->passes, r->trained = s->trained, r->hc = m->hc, r->d = m->d, r->aux = b->aux, r->subs = b->subs;
  r->omega = o->cd;
  if (!recur_schedule(s, m->n_layers, o->passes, o->cd, o->cd_first, &r->sch, err))
    return false;
  uint64_t widest = 0, max_groups = 0; /* a LoRA's groups x rank at most: the middle product's row */
  for (int i = 0; i < s->n_lora; i++)
  {
    if (!put_lora(r, m, &s->lora[i], err))
      return false;
    const uint64_t gr = (uint64_t)s->lora[i].groups * s->lora[i].rank;
    widest = gr > widest ? gr : widest;
    max_groups = s->lora[i].groups > max_groups ? s->lora[i].groups : max_groups;
  }
  if (s->n_bridges > 1)
    return osmos_fail(err, "recur: %d bridges (at most 1 in this build)", s->n_bridges);
  for (int i = 0; i < s->n_bridges; i++) /* (R5-A's entry: the one kind the schedule lets through) */
  {
    r->entry_rank = s->bridge[i].rank;
    for (int q = 0; q < s->bridge[i].n_slots; q++)
      if (!put_entry(r, &s->bridge[i], q, err))
        return false;
  }
  const uint64_t B = b->rows, hc = m->hc, D = m->d, F = sizeof(float);
  r->anchor = calloc(b->subs, sizeof *r->anchor), r->anchor_aux = calloc(b->subs, sizeof *r->anchor_aux);
  r->ref_h = calloc(b->subs, sizeof *r->ref_h);
  if (!r->anchor || !r->anchor_aux || !r->ref_h)
    return osmos_fail(err, "out of memory");
  const uint64_t min_split = 4ull * max_groups * RECUR_RANK_MAX;
  r->mid_cap = widest ? (uint64_t)b->max_tokens * widest : 0;
  if (widest && r->mid_cap < min_split)
    r->mid_cap = min_split;
  bool ok = (!s->n_bridges || alloc(r, &r->scratch, recur_entry_r5a_scratch(B * hc, r->entry_rank) * F)) &&
            (!r->mid_cap || alloc(r, &r->mid, r->mid_cap * F));
  for (uint32_t k = 0; ok && k < b->subs; k++)
    ok = alloc(r, &r->anchor[k], B * hc * D * F) && (!b->aux || alloc(r, &r->anchor_aux[k], B * b->aux * F)) &&
         (o->cd == 0.0f || alloc(r, &r->ref_h[k], B * hc * D * F));
  r->identity = identity(s, o);
  return ok || osmos_fail(err, "recur: GPU memory refused (the anchors)");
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
  gpu_bufs_free(&r->bufs);
  free(r->anchor), free(r->anchor_aux), free(r->ref_h);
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
  if (v->in & RECUR_IN_ENTRY) /* the pass's slot (the last trained past them), the anchor's aux */
  {
    const EntryDev *e = &r->entry[(v->pass < r->trained ? v->pass : r->trained - 1) - 1];
    ok = (e->zero ? copy(x->h, r->anchor[sub], n * hc * D * F)
                  : recur_entry_r5a(r->anchor[sub], x->h, e->gs, e->gm, e->a, e->b, r->hc, r->d, r->entry_rank,
                                    x->n, r->scratch, x->h, NULL)) &&
         (!r->aux || copy(x->aux, r->anchor_aux[sub], n * r->aux * F));
  }
  if (v->in & RECUR_IN_CD) /* LoopCD-Hidden: the last pass's exit against its reference, before the coda */
    ok = ok && recur_cd(x->h, r->ref_h[sub], r->omega, n * hc, r->d, x->h, NULL);
  return ok || osmos_fail(err, "a GPU call failed (the recur module's entry)");
}

bool recur_out(Recur *r, const RecurHooks *k, const RecurVisit *v, const RecurRows *x, char err[OSMOS_ERR])
{
  (void)k;
  if (!r || !x->n || !v->out)
    return true;
  const uint64_t n = x->n, hc = r->hc, D = r->d, F = sizeof(float);
  bool ok = true;
  if (v->out & RECUR_OUT_ANCHOR) /* the prelude's streams, and the family's state beside them */
    ok = copy(r->anchor[x->sub], x->h, n * hc * D * F) &&
         (!r->aux || copy(r->anchor_aux[x->sub], x->aux, n * r->aux * F));
  if (v->out & RECUR_OUT_CD_REF) /* LoopCD's reference: the pass before the last's exit, or the first's */
    ok = ok && copy(r->ref_h[x->sub], x->h, n * hc * D * F);
  return ok || osmos_fail(err, "a GPU call failed (the recur module's anchor)");
}

bool recur_lora_on(const Recur *r, const RecurVisit *v, uint32_t site)
{
  return r && v->lora && site < RECUR_SITES_MAX && r->lora[v->layer][site].a;
}

bool recur_lora_at(const Recur *r, const RecurVisit *v, uint32_t site, const RecurX *x, uint32_t n, float *y,
                   uint32_t ys, void *stream)
{
  return !recur_lora_on(r, v, site) || !n ||
         recur_lora_add_cap(&r->lora[v->layer][site], x->x, x->xs, x->x16, n, r->mid, r->mid_cap, y, ys, stream);
}

bool recur_lora(const Recur *r, const RecurVisit *v, uint32_t site, const RecurX *x, uint32_t n, float *y, uint32_t ys)
{
  return recur_lora_at(r, v, site, x, n, y, ys, NULL);
}

uint64_t recur_identity(const Recur *r, uint64_t h) { return r ? fnv_u64(r->identity, h) : h; }

uint64_t recur_device_bytes(const Recur *r) { return r ? r->bufs.bytes : 0; }
