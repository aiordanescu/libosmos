/* an adapter's format told by a fixed rule list, its loader, the checks every format shares (osmos/recur/spec.h) */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#include "recur_impl.h"

#define RECUR_RULES "a directory holding loop.json (R5-A), or a .safetensors checkpoint whose .json beside it says " \
                    "\"version\": 3 (alesha-v3) or \"version\": \"loop4-hc-...\" (Loop4-HC)"

int recur_site_of(const RecurModel *m, const char *name)
{
  for (uint32_t i = 0; m && i < m->n_sites; i++)
    if (!strcmp(m->site[i].name, name))
      return (int)i;
  return -1;
}

bool recur_core_fits(const RecurSpec *s, const RecurModel *m, const char *file, char *err)
{
  if (s->core_start < 1 || s->core_end <= s->core_start || s->core_end > m->n_layers)
    return osmos_fail(err, "%s/%s: core: [%d, %d) not inside the model's %d layers past the first", s->dir, file,
                      s->core_start, s->core_end, m->n_layers);
  char why[OSMOS_ERR] = "";
  if (m->repeatable && !m->repeatable(m->fam, s->core_start, s->core_end, why))
    return osmos_fail(err, "%s/%s: core: %s", s->dir, file, why);
  return true;
}

/* a checkpoint file's sidecar format (alesha-v3, Loop4-HC): named, not read by this build */
static bool sidecar(const char *path, char *err)
{
  const size_t n = strlen(path), ext = strlen(".safetensors");
  if (n >= RECUR_PATH_MAX)
    return osmos_fail(err, "%s: a path past %d bytes", path, RECUR_PATH_MAX - 1);
  if (n <= ext || strcmp(path + n - ext, ".safetensors"))
    return osmos_fail(err, "%s: not an adapter this build knows (%s)", path, RECUR_RULES);
  char dir[RECUR_PATH_MAX], name[RECUR_PATH_MAX];
  const char *slash = strrchr(path, '/');
  snprintf(dir, sizeof dir, "%.*s", slash ? (int)(slash - path) : 1, slash ? path : ".");
  snprintf(name, sizeof name, "%.*s.json", (int)(n - ext - (slash ? (size_t)(slash + 1 - path) : 0)),
           slash ? slash + 1 : path);
  Json *j = recur_read_json(dir, name, err);
  if (!j)
    return false;
  const Json *v = json_get(j, "version");
  const bool v3 = v && v->type == JSON_INT && !strcmp(v->s, "3");
  const bool hc = v && v->type == JSON_STRING && !strncmp(v->s, "loop4-hc", 8);
  json_free(j);
  if (v3 || hc)
    return osmos_fail(err, "%s: %s - not a format this build reads (R5-A's alone)", path,
                      v3 ? "alesha-v3 (version 3)" : "Loop4-HC");
  return osmos_fail(err, "%s/%s: version: not one this build knows (%s)", dir, name, RECUR_RULES);
}

RecurSpec *recur_spec_open(const char *path, const RecurModel *m, char err[OSMOS_ERR])
{
  if (!path || !m || !m->n_layers || m->n_layers > RECUR_LAYERS_MAX || m->n_sites > RECUR_SITES_MAX)
    return osmos_fail(err, "recur: no adapter, or no model it can run on"), NULL;
  struct stat st;
  if (stat(path, &st))
    return osmos_fail(err, "%s: not there", path), NULL;
  if (!S_ISDIR(st.st_mode))
    return sidecar(path, err), NULL;
  char loop[RECUR_PATH_MAX];
  if (!recur_join(loop, path, "loop.json", err))
    return NULL;
  if (stat(loop, &st))
    return osmos_fail(err, "%s: not an adapter this build knows (%s)", path, RECUR_RULES), NULL;
  RecurSpec *s = calloc(1, sizeof *s);
  if (!s)
    return osmos_fail(err, "out of memory"), NULL;
  if (snprintf(s->dir, sizeof s->dir, "%s", path) >= (int)sizeof s->dir)
    return osmos_fail(err, "%s: a path past %d bytes", path, RECUR_PATH_MAX - 1), recur_spec_close(s), NULL;
  if (!recur_r5a_read(s, m, err))
    return recur_spec_close(s), NULL;
  return s;
}

void recur_spec_close(RecurSpec *s)
{
  if (!s)
    return;
  for (int i = 0; i < s->n_files; i++)
    gguf_destroy(s->file[i]);
  free(s->lora);
  free(s);
}
