/* alesha-v3's gated bridges on the GPU (recur_gated.h): each bridge's weights folded once (norms, A and B transposed
   into the kernels' layouts), its gates folded a pass (base + pass[slot] + rem[slot], tanh by its form), uploaded
   through the module's ledger; the entry and the mixers run a launch of RECUR_BRIDGE_ROWS rows at a time
   (recur_v3_entry, recur_v3_mixer: a row's sums its own, so the launches' sizes change no bit) */
#include <string.h>

#include <hip/hip_runtime_api.h>

#include "osmos/err.h"
#include "osmos/recur/fold.h"
#include "recur_gated.h"

/* n floats of host memory onto the device, into *dev: bufs records dev itself (its teardown frees through it and
   NULLs it), so dev is a field of memory that outlives the record - never a local */
static bool up(GpuBufs *bufs, const float *host, uint64_t n, const float **dev)
{
  void *p = NULL;
  return host && gpu_bufs_one(bufs, bufs->ledger, (void *)dev, n * sizeof(float)) && (p = (void *)*dev) &&
         hipMemcpy(p, host, n * sizeof(float), hipMemcpyHostToDevice) == hipSuccess;
}

bool recur_gated_put(GpuBufs *bufs, const RecurSpec *s, int b, int T, RecurGated *out, char *err)
{
  const RecurBridge *br = &s->bridge[b];
  const uint64_t D = (uint64_t)s->hc * s->d;
  memset(out, 0, sizeof *out);
  out->kind = br->kind, out->layer = br->layer, out->in = br->in;
  RecurBridgeHost w;
  if (!recur_fold_bridge(s, b, &w, err))
    return false;
  const bool ok = up(bufs, w.norm1, D, &out->norm1) && (!w.norm2 || up(bufs, w.norm2, D, &out->norm2)) &&
                  up(bufs, w.a, (uint64_t)br->in * br->rank, &out->a) &&
                  up(bufs, w.b, (uint64_t)br->rank * D, &out->b);
  recur_bridge_host_free(&w);
  if (!ok)
    return osmos_fail(err, "recur: GPU memory refused (the bridge at layer %d)", br->layer);
  for (int p = 1; p < T; p++)
  {
    RecurPassHost g;
    if (!recur_fold_pass(s, b, T, p, &g, err))
      return false;
    bool zero = true;
    for (uint64_t i = 0; i < D && zero; i++)
      zero = g.g1[i] == 0.0f && g.g2[i] == 0.0f;
    const bool put = zero || (up(bufs, g.g1, D, &out->g1[p]) && up(bufs, g.g2, D, &out->g2[p]));
    recur_pass_host_free(&g);
    if (!put)
      return osmos_fail(err, "recur: GPU memory refused (the bridge at layer %d's gates)", br->layer);
    out->zero[p] = zero;
    out->pass[p] = (RecurGatedDev){out->norm1, out->norm2, out->a,   out->b,        out->g1[p],   out->g2[p],
                                   s->hc,      s->d,       br->rank, br->s_hat_rms, br->delta_rms};
  }
  return true;
}

uint64_t recur_gated_scratch(const RecurSpec *s)
{
  uint64_t most = 0;
  for (int b = 0; b < s->n_bridges; b++)
    if (s->bridge[b].kind == RECUR_ENTRY_GATED || s->bridge[b].kind == RECUR_MIXER_GATED)
    {
      const uint64_t n = recur_bridge_scratch(RECUR_BRIDGE_ROWS, s->hc, s->d, s->bridge[b].in, s->bridge[b].rank);
      most = n > most ? n : most;
    }
  return most;
}

bool recur_gated_entry(const RecurGated *g, int p, const float *anchor, float *h, uint32_t n, float *scratch)
{
  const uint64_t D = (uint64_t)g->pass[p].hc * g->pass[p].d;
  if (g->zero[p]) /* the anchor itself */
    return hipMemcpyAsync(h, anchor, (uint64_t)n * D * sizeof(float), hipMemcpyDeviceToDevice, NULL) == hipSuccess;
  bool ok = true;
  for (uint32_t t0 = 0; ok && t0 < n; t0 += RECUR_BRIDGE_ROWS)
  {
    const uint32_t m = n - t0 < RECUR_BRIDGE_ROWS ? n - t0 : RECUR_BRIDGE_ROWS;
    ok = recur_v3_entry(&g->pass[p], anchor + t0 * D, h + t0 * D, m, scratch, h + t0 * D, NULL);
  }
  return ok;
}

bool recur_gated_mixer(const RecurGated *g, int p, float *h, const float *exit, uint32_t n, float *scratch)
{
  const uint64_t D = (uint64_t)g->pass[p].hc * g->pass[p].d;
  bool ok = true;
  for (uint32_t t0 = 0; !g->zero[p] && ok && t0 < n; t0 += RECUR_BRIDGE_ROWS) /* (zero gates: h itself) */
  {
    const uint32_t m = n - t0 < RECUR_BRIDGE_ROWS ? n - t0 : RECUR_BRIDGE_ROWS;
    ok = recur_v3_mixer(&g->pass[p], h + t0 * D, exit + t0 * D, m, scratch, h + t0 * D, NULL);
  }
  return ok;
}

bool recur_v3_loras_put(GpuBufs *bufs, const RecurSpec *s, const RecurModel *m, int T, RecurV3Loras *out,
                        uint32_t *widest, int *skipped, char *err)
{
  *widest = 0, *skipped = 0;
  for (int i = 0; i < s->n_lora; i++)
  {
    const RecurLora *l = &s->lora[i];
    for (int p = l->coda ? 0 : 1; p < (l->coda ? 1 : T); p++)
    {
      RecurLoraHost h;
      bool zero = false;
      if (!recur_fold_lora(s, i, m, l->coda ? 0 : T, p, &h, &zero, err))
        return false;
      if (zero)
      {
        ++*skipped;
        continue;
      }
      RecurLoraDev *d = &out[l->layer][l->site][p]; /* (its a and b the record's: out outlives it) */
      *d = (RecurLoraDev){NULL, NULL, h.in, h.out, h.rank, 1, h.scale};
      const bool put = up(bufs, h.a, (uint64_t)h.in * h.rank, &d->a) && up(bufs, h.b, (uint64_t)h.rank * h.out, &d->b);
      *widest = h.rank > *widest ? h.rank : *widest;
      recur_lora_host_free(&h);
      if (!put)
        return osmos_fail(err, "recur: GPU memory refused (the LoRA on layer %d, %s)", l->layer, m->site[l->site].name);
    }
  }
  return true;
}
