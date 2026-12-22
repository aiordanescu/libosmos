/* a pruned build's experts (forward.h's keep): which each layer keeps, and its router's bias masking the rest */
#include <math.h>
#include <stdlib.h>

#include <hip/hip_runtime_api.h>

#include "ds4_impl.h"
#include "osmos/mem/experts.h"

bool fwd_keep_check(const Weights *w, uint32_t keep, const uint64_t *picks, char *err)
{
  const uint32_t E = (uint32_t)w->geo.n_experts, K = (uint32_t)w->geo.n_used;
  if (!keep)
    return true;
  if (!picks)
    return osmos_fail(err, "keep: no picks to rank the experts by (a pack's osmos-picks.bin)");
  if (keep < K)
    return osmos_fail(err, "keep: %u a layer is under the %u experts a token takes", keep, K);
  if (keep > E)
    return osmos_fail(err, "keep: %u a layer is past a layer's %u experts", keep, E);
  return true;
}

bool fwd_keep(Forward *f, uint32_t keep, const uint64_t *picks, char *err)
{
  const uint32_t L = (uint32_t)f->n_layers, E = (uint32_t)f->g->n_experts;
  f->keep = keep >= E ? 0 : keep;
  if (!f->keep)
    return true;
  return ((f->live = malloc((size_t)L * E * sizeof *f->live)) || osmos_fail(err, "out of memory (the live experts)")) &&
         (experts_keep(L, E, picks, f->keep, f->live) || osmos_fail(err, "keep: the live experts' ranking"));
}

/* each layer's pruned experts' bias -INFINITY: ops_router's top k (score + bias) never takes one, the k it takes
   weighted by their scores alone as before - the guess's router (the same bias) too */
bool fwd_keep_routers(Forward *f, char *err)
{
  const uint32_t E = (uint32_t)f->g->n_experts;
  if (!f->keep)
    return true;
  float *bias = malloc(E * sizeof *bias);
  bool ok = bias || osmos_fail(err, "out of memory (a router's bias)");
  const int l_hi = (!f->is_last && f->layer_hi < f->n_layers) ? f->layer_hi + 1 : f->layer_hi;
  for (int l = f->layer_lo; ok && l < l_hi; l++)
  {
    float *d = (float *)fwd_dev(f, f->w->layer[l].router_bias);
    ok = hipMemcpy(bias, d, E * sizeof *bias, hipMemcpyDeviceToHost) == hipSuccess;
    for (uint32_t e = 0; ok && e < E; e++)
      if (!f->live[(size_t)l * E + e])
        bias[e] = -INFINITY;
    ok = (ok && hipMemcpy(d, bias, E * sizeof *bias, hipMemcpyHostToDevice) == hipSuccess) ||
         osmos_fail(err, "keep: a router's bias could not be masked (a GPU copy failed)");
  }
  free(bias);
  return ok;
}

uint32_t forward_keep(const Forward *f) { return f ? f->keep : 0; }
