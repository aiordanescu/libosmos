/* the R5-A loop's adapter reader, inside src/ds4: what loop.c (the config files) and loop_map.c (the tensors) share */
#pragma once

#include <stdio.h>

#include "osmos/ds4/loop.h"
#include "osmos/model/gguf.h"

#define PATH_MAX_LEN 4096

/* dir/name into out, refused (why said) when it does not fit */
static inline bool loop_join(char out[PATH_MAX_LEN], const char *dir, const char *name, char *err)
{
  const int n = snprintf(out, PATH_MAX_LEN, "%s/%s", dir, name);
  return (n >= 0 && n < PATH_MAX_LEN) || osmos_fail(err, "%s/%s: a path past %d bytes", dir, name, PATH_MAX_LEN - 1);
}

/* a site's target name in loop.json and adapter_config.json (wq_a .. shexp_w2) */
const char *loop_site_target(Ds4LoraSite site);
/* a safetensors file of the directory, opened: NULL, why in err */
Gguf *loop_open_st(const char *dir, const char *name, char *err);
/* entry.safetensors (lp->entry_file) into lp->entry: entry.p<q>.{gs,gm,a,b} for q 1 .. passes - 1, nothing else */
bool loop_map_entry(Ds4Loop *lp, const Geometry *g, const char *file, char *err);
/* a part's adapter.safetensors mapped into lp->layer: every site of each of its layers, nothing else */
bool loop_map_adapter(Ds4Loop *lp, const Geometry *g, const Gguf *f, const bool *layers, const char *file, char *err);
