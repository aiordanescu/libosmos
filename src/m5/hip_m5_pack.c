/* the experts' down weights turned in place at load, for the kernels of osmos/gpu/m5_down.h (DESIGN.md, "Nano's
   experts' down"). one decision a stage, f->down_planes: every reader of them asks it */
#include "m5_impl.h"
#include "osmos/gpu/q8.h"
#include "osmos/model/expert_units.h"

/* whether this build's experts go in planes once they are all in memory: asked before the load (their pages) */
bool m5_takes_planes(const M5Forward *f, const ExpertTensors *t)
{
  const M5Geometry *g = &f->w->geo;
  /* m5_merges: AMD, unified memory, so no CPU offload either. 768 x 4096: the kernels' shape */
  if (!m5_merges(f) || f->n_stages != 1u || !f->q8 || f->int4 || g->latent_dim != 768 || g->ff_exp != 4096)
    return false;
  for (uint32_t l = 0; l < f->n_moe_slots; l++)
    if (!q8_takes(t[l].up->type) || t[l].down->type != QTYPE_MXFP4)
      return false; /* (a float up takes its down through mv_group_tok too) */
  return true;
}

/* every live expert's down, through one expert's bytes of scratch. f->whole: nothing reads them from the file again, or
   moves them. a failure leaves a mix of layouts, so the load fails with it */
bool m5_pack_down(M5Forward *f, char *err)
{
  const M5Geometry *g = &f->w->geo;
  const uint32_t E = (uint32_t)g->n_experts, rows = (uint32_t)g->latent_dim, cols = (uint32_t)g->ff_exp;
  const size_t bytes = gguf_bytes(QTYPE_MXFP4, (uint64_t)rows * cols);
  void *tmp = NULL;
  if (!ledger_check(f->ledger, ledger_malloc(f->ledger, &tmp, bytes), err, "m5: down pack scratch"))
    return false;
  bool ok = true;
  for (uint32_t l = 0; ok && l < f->n_moe_slots; l++)
    for (uint32_t e = 0; ok && e < E; e++)
    {
      void *w = (void *)f->h_tab[((size_t)l * 3u + 1u) * E + e]; /* (part 2: the same pointer) */
      if (!w && membrane_pruned(f->ex.mem, l * E + e))
        continue;
      if (!m5_down_pack(w, tmp, rows, cols, f->st) ||
          hipMemcpyAsync(w, tmp, bytes, hipMemcpyDeviceToDevice, (hipStream_t)f->st) != hipSuccess)
        ok = osmos_fail(err, "m5: could not pack the down weights of slot %u expert %u", l, e);
    }
  if (hipStreamSynchronize((hipStream_t)f->st) != hipSuccess)
    ok = osmos_fail(err, "m5: the down weights' pack failed on the GPU");
  if (ledger_free(f->ledger, tmp) != hipSuccess)
    ok = osmos_fail(err, "m5: could not free the down pack scratch");
  return f->down_planes = ok;
}
