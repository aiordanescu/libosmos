/* the R5-A loop in DeepSeek's forward (DESIGN.md, "the R5-A loop"): the prelude once, the core T times, the coda -
   the reference's schedule (jasontitus/dsv41-loop-eval, MIT: vllm_loop/DESIGN.md), the adapter sliderforthewin's
   Looped-DeepSeek-V4.1-Flash (osmos/ds4/loop.h reads it). a pass p >= 1 enters the core through the WorkspaceEntry
   (the anchor, the streams after the prelude, and the last pass's), its pre mix the anchor's; its core layers
   adapted (LoRA, F32), each its own window ring; the coda adapted when T > 1, entered after LoopCD-Hidden when omega
   is not 0. without a loop (or at T = 1) nothing here is made: every visit is a layer's one, its ring its own, no
   site adapted - the stock forward's launches, bit for bit */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ds4_impl.h"
#include "osmos/model/fnv.h"
#include "osmos/model/tensor.h"
#include "osmos/err.h"

#define LOOP_PATH_MAX 4096
#define LOOP_IDENTITY 0x4c4f4f5035410000ull /* "LOOP5A": a looped forward's states another's */

typedef struct LoopEntryDev
{
  float *gs, *gm, *a, *b;
  bool zero; /* gs and gm 0 everywhere: the anchor itself (the reference's short circuit) */
} LoopEntryDev;

typedef struct FwdLoop
{
  int T, start, end, trained; /* the passes run, the core [start, end), the passes the entries were trained for */
  uint32_t entry_rank;
  float omega;
  Ds4LoopRef ref;
  bool adapted[WEIGHTS_MAX_LAYERS];
  Ds4LoraDev lora[WEIGHTS_MAX_LAYERS][DS4_LORA_SITES];
  LoopEntryDev entry[DS4_LOOP_PASSES_MAX];
  /* a sub-batch's own: the anchor's streams and pre mix (the prelude's end), LoopCD's reference streams */
  float *anchor[FWD_MAX_SUBS], *anchor_pre[FWD_MAX_SUBS], *ref_h[FWD_MAX_SUBS];
  float *scratch; /* the entry's (ds4_loop_entry_scratch of a sub-batch's rows) */
  float *mid;     /* a site's x a (a step's every row: the shared expert's run them all) */
  uint64_t identity;
} FwdLoop;

/* t's values, F32, into dev (n of them, the shape loop.h checked); zero: whether every one is 0 */
static bool put_f32(const Gguf *file, const GgufTensor *t, float *dev, uint64_t n, bool *zero, char *err)
{
  uint64_t got = 0;
  float *v = tensor_f32(file, t, &got);
  bool ok = v && got == n;
  if (ok && zero)
    for (uint64_t i = 0; i < n && *zero; i++)
      *zero = v[i] == 0.0f;
  ok = ok && fwd_put(dev, v, n * sizeof *v);
  free(v);
  return ok || osmos_fail(err, "loop: %s could not be read to the GPU", t->name);
}

static bool put_site(Forward *f, const Ds4Loop *ad, int l, Ds4LoraSite s, char *err)
{
  uint32_t in, out, groups;
  if (!ds4_lora_dims(f->g, s, &in, &out, &groups))
    return osmos_fail(err, "loop: a site the model does not have");
  const uint64_t r = (uint64_t)ad->rank, na = (uint64_t)in * r, nb = r * out;
  Ds4LoraDev *d = &f->loop->lora[l][s];
  if (!fwd_alloc(&f->bufs, &d->a, groups * na * sizeof(float)) ||
      !fwd_alloc(&f->bufs, &d->b, groups * nb * sizeof(float)))
    return osmos_fail(err, "loop: GPU memory refused (the adapters)");
  const Ds4Lora *src = &ad->layer[l].site[s];
  for (uint32_t k = 0; k < groups; k++)
    if (!put_f32(ad->layer[l].file, src->a[k], (float *)d->a + k * na, na, NULL, err) ||
        !put_f32(ad->layer[l].file, src->b[k], (float *)d->b + k * nb, nb, NULL, err))
      return false;
  d->in = in, d->out = out, d->rank = (uint32_t)r, d->groups = groups, d->scale = ad->scale;
  return true;
}

static bool put_entry(Forward *f, const Ds4Loop *ad, int q, char *err)
{
  const uint64_t hc = f->g->hc, D = f->g->n_embd, r = (uint64_t)ad->entry_rank, F = sizeof(float);
  const Ds4LoopEntry *e = &ad->entry[q];
  LoopEntryDev *d = &f->loop->entry[q];
  bool zs = true, zm = true;
  const bool ok = fwd_alloc(&f->bufs, &d->gs, hc * D * F) && fwd_alloc(&f->bufs, &d->gm, hc * D * F) &&
                  fwd_alloc(&f->bufs, &d->a, 2 * D * r * F) && fwd_alloc(&f->bufs, &d->b, r * D * F);
  if (!ok)
    return osmos_fail(err, "loop: GPU memory refused (the entries)");
  d->zero = put_f32(ad->entry_file, e->gs, d->gs, hc * D, &zs, err) &&
            put_f32(ad->entry_file, e->gm, d->gm, hc * D, &zm, err) &&
            put_f32(ad->entry_file, e->a, d->a, 2 * D * r, NULL, err) &&
            put_f32(ad->entry_file, e->b, d->b, r * D, NULL, err);
  if (!d->zero) /* (a read refused: err says which) */
    return false;
  d->zero = zs && zm;
  return true;
}

/* the adapter's files and the loop's knobs: a looped forward's states are not the stock one's, nor another loop's */
static uint64_t identity(const Ds4LoopOptions *o, const Ds4Loop *ad)
{
  static const char *const file[] = {"loop.json", "entry.safetensors", "core/adapter.safetensors",
                                     "core/adapter_config.json", "coda/adapter.safetensors",
                                     "coda/adapter_config.json"};
  uint32_t omega;
  memcpy(&omega, &o->cd_omega, sizeof omega);
  uint64_t h = fnv_u64(LOOP_IDENTITY | (uint64_t)o->passes << 8 | (uint64_t)o->cd_ref, FNV_SEED);
  h = fnv_u64((uint64_t)omega << 32 | (uint32_t)ad->passes, h);
  for (size_t i = 0; i < sizeof file / sizeof *file; i++)
  {
    char p[LOOP_PATH_MAX];
    const int n = snprintf(p, sizeof p, "%s/%s", o->dir, file[i]);
    h = n > 0 && n < (int)sizeof p ? fnv_file(p, h) : fnv_u64(0, h);
  }
  return h;
}

static bool make(Forward *f, const Ds4LoopOptions *o, const Ds4Loop *ad, char *err)
{
  const Geometry *g = f->g;
  FwdLoop *lp = f->loop;
  lp->T = (int)o->passes, lp->start = ad->core_start, lp->end = ad->core_end, lp->trained = ad->passes;
  lp->entry_rank = (uint32_t)ad->entry_rank, lp->omega = o->cd_omega, lp->ref = o->cd_ref;
  const int core = lp->end - lp->start;
  f->n_visits = ds4_loop_visits(f->n_layers, lp->start, lp->end, lp->T);
  f->n_rings = f->n_visits; /* a core layer's pass p >= 1 its own ring: ds4_loop_slot's */
  if (f->dec >= 0) /* the decoder skip's reach: the loop's visits past dec read their windows too */
    f->reach += (uint32_t)((lp->T - 1) * core) * (uint32_t)(g->window - 1);
  for (int l = lp->start; l < g->n_layers; l++)
  {
    lp->adapted[l] = ad->layer[l].file != NULL;
    for (int s = 0; lp->adapted[l] && s < DS4_LORA_SITES; s++)
      if (!put_site(f, ad, l, (Ds4LoraSite)s, err))
        return false;
  }
  for (int q = 1; q < ad->passes; q++)
    if (!put_entry(f, ad, q, err))
      return false;
  const uint64_t B = f->step, hc = g->hc, D = g->n_embd, F = sizeof(float);
  bool ok = fwd_alloc(&f->bufs, &lp->scratch, ds4_loop_entry_scratch(B * hc, lp->entry_rank) * F) &&
            fwd_alloc(&f->bufs, &lp->mid, (uint64_t)f->max_tokens * g->o_groups * (uint64_t)ad->rank * F);
  for (uint32_t k = 0; ok && k < f->n_subs; k++)
    ok = fwd_alloc(&f->bufs, &lp->anchor[k], B * hc * D * F) && fwd_alloc(&f->bufs, &lp->anchor_pre[k], B * hc * F) &&
         (lp->omega == 0.0f || fwd_alloc(&f->bufs, &lp->ref_h[k], B * hc * D * F));
  lp->identity = identity(o, ad);
  return ok || osmos_fail(err, "loop: GPU memory refused (the anchors)");
}

bool fwd_loop_make(Forward *f, const Ds4LoopOptions *o, char *err)
{
  if (!o->dir && !o->passes)
    return true;
  if (!o->dir)
    return osmos_fail(err, "loop: passes without an adapter's directory");
  if (o->passes < 1 || o->passes > DS4_LOOP_PASSES_MAX)
    return osmos_fail(err, "loop: passes %u (1 .. %d)", o->passes, DS4_LOOP_PASSES_MAX);
  if (!isfinite(o->cd_omega) || (o->cd_ref != DS4_LOOP_REF_PREV && o->cd_ref != DS4_LOOP_REF_FIRST))
    return osmos_fail(err, "loop: LoopCD's omega not finite, or a reference neither prev nor first");
  if (f->n_layers != f->g->n_layers)
    return osmos_fail(err, "loop: a forward of every layer (its core and coda among them)");
  if (f->n_tap)
    return osmos_fail(err, "loop: no drafter (its taps a layer's one visit; a looped core visits it T times)");
  Ds4Loop *ad = ds4_loop_create(o->dir, f->g, err);
  if (!ad)
    return false;
  bool ok = true;
  if (f->dec >= ad->core_start)
    ok = osmos_fail(err, "loop: the decoder's first layer %d in or past the core (%d)", f->dec, ad->core_start);
  else if (o->passes > 1) /* (T = 1: the adapter checked, nothing made - the stock forward) */
    ok = (f->loop = calloc(1, sizeof *f->loop)) ? make(f, o, ad, err) : osmos_fail(err, "out of memory");
  ds4_loop_destroy(ad); /* (its tensors on the GPU now, or none wanted) */
  return ok;
}

void fwd_loop_destroy(Forward *f)
{
  free(f->loop); /* (its GPU memory the forward's: f->bufs) */
  f->loop = NULL;
}

/* visit v's layer and pass (osmos/ds4/loop.h's schedule; without a loop the layer v, pass 0) */
static int layer_of(const Forward *f, int v, int *pass)
{
  const FwdLoop *lp = f->loop;
  return lp ? ds4_loop_visit(f->n_layers, lp->start, lp->end, lp->T, v, pass) : (*pass = 0, v);
}

int fwd_visit(Forward *f, int v, int *pass)
{
  const FwdLoop *lp = f->loop;
  int p, np;
  const int l = layer_of(f, v, &p);
  f->next = v + 1 < f->n_visits ? layer_of(f, v + 1, &np) : f->n_layers;
  f->ring = lp ? ds4_loop_slot(f->n_layers, lp->start, lp->end, l, p) : l;
  f->lora = lp && lp->adapted[l] && (p > 0 || l >= lp->end) ? lp->lora[l] : NULL;
  *pass = p;
  return l;
}

bool fwd_loop_edge(const Forward *f, int l)
{
  return f->loop && l == f->loop->end - 1;
}

bool fwd_loop_in(Forward *f, int l, int pass, char *err)
{
  FwdLoop *lp = f->loop;
  if (!lp || !f->n)
    return true;
  Scratch *b = &f->b;
  const uint32_t hc = f->g->hc, D = f->g->n_embd, n = f->n, k = f->cur;
  const uint64_t F = sizeof(float);
  bool ok = true;
  if (l == lp->start && pass > 0) /* the WorkspaceEntry: its pass's slot (the last trained past them), the anchor's pre */
  {
    const LoopEntryDev *e = &lp->entry[pass < lp->trained ? pass : lp->trained - 1];
    ok = (e->zero ? fwd_copy(b->h, lp->anchor[k], (uint64_t)n * hc * D * F)
                  : ds4_loop_entry(lp->anchor[k], b->h, e->gs, e->gm, e->a, e->b, hc, D, lp->entry_rank, n,
                                   lp->scratch, b->h, NULL)) &&
         fwd_copy(b->f_pre, lp->anchor_pre[k], (uint64_t)n * hc * F);
    fwd_probe(f, "loop_entry", l, f->at, b->h, (uint64_t)n * hc * D, false);
  }
  if (l == lp->end && lp->omega != 0.0f) /* LoopCD-Hidden: s_{T-1} against its reference, before the coda */
  {
    ok = ok && ds4_loop_cd(b->h, lp->ref_h[k], lp->omega, (uint64_t)n * hc, D, b->h, NULL);
    fwd_probe(f, "loop_cd", l, f->at, b->h, (uint64_t)n * hc * D, false);
  }
  return ok || osmos_fail(err, "a GPU call failed (the loop's entry)");
}

bool fwd_loop_out(Forward *f, int l, int pass, char *err)
{
  FwdLoop *lp = f->loop;
  if (!lp || !f->n)
    return true;
  Scratch *b = &f->b;
  const uint64_t hc = f->g->hc, D = f->g->n_embd, n = f->n, F = sizeof(float);
  const uint32_t k = f->cur;
  bool ok = true;
  if (l == lp->start - 1) /* the anchor: the prelude's streams, and the pre mix its last layer left */
    ok = fwd_copy(lp->anchor[k], b->h, n * hc * D * F) && fwd_copy(lp->anchor_pre[k], b->f_pre, n * hc * F);
  if (l == lp->end - 1 && lp->omega != 0.0f && pass == (lp->ref == DS4_LOOP_REF_FIRST ? 0 : lp->T - 2))
    ok = ok && fwd_copy(lp->ref_h[k], b->h, n * hc * D * F); /* LoopCD's reference: s_{T-2}, or s_0 */
  return ok || osmos_fail(err, "a GPU call failed (the loop's anchor)");
}

bool fwd_lora(Forward *f, Ds4LoraSite site, const float *x, uint32_t xs, const void *x16, uint32_t n, float *y,
              uint32_t ys)
{
  return !f->lora || !f->lora[site].a || !n ||
         ds4_lora_add(&f->lora[site], x, xs, x16, n, f->loop->mid, y, ys, NULL);
}

uint64_t fwd_loop_identity(const Forward *f, uint64_t h)
{
  return f->loop ? fnv_u64(f->loop->identity, h) : h;
}
