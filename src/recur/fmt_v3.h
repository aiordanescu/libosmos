/* alesha-v3's sidecar as read (fmt_v3.c), for its tensors' map (fmt_v3_map.c) */
#ifndef OSMOS_RECUR_FMT_V3_H
#define OSMOS_RECUR_FMT_V3_H

#include "recur_impl.h"

#define V3_UNSET (-1) /* a key the sidecar does not give */

typedef struct V3Cfg
{
  int core_start, core_end, trained, coda_layers;
  int64_t max_passes, max_trained;  /* max_trained_passes (or T_max / t_max), V3_UNSET: none */
  int64_t entry_rank, mixer_rank, lora_rank, coda_rank, router_rank, coda_router_rank, num_tensors;
  int lora_moe_router;              /* V3_UNSET, 0, 1 */
  float alpha;
  bool mixers_given, mixer_on[RECUR_CORE_MAX];
  bool s_hat_rms, delta_rms;
  RecurCd cd;
} V3Cfg;

bool recur_v3_sidecar(const Json *root, const RecurModel *m, const char *file, V3Cfg *c, char *err);
bool recur_v3_map(RecurSpec *s, const RecurModel *m, const V3Cfg *c, const char *file, char *err);

#endif
