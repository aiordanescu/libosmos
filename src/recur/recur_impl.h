/* the q4x loaders' shared pieces (src/recur/fmt_*.c): a sidecar's keys allowlisted, read by type and range, and the
   adapter's file opened beside it */
#ifndef OSMOS_RECUR_IMPL_H
#define OSMOS_RECUR_IMPL_H

#include <stddef.h>

#include "osmos/recur/adapter.h"
#include "osmos/text/json.h"

/* how a format treats a sidecar key: read and used, checked against the model or the tensors, informational (safe to
   skip: why says it), or refused whatever its value (a known option this build does not implement) */
typedef enum RecurKeyRole
{
  RECUR_KEY_USED,
  RECUR_KEY_CHECKED,
  RECUR_KEY_INFO,
  RECUR_KEY_REFUSED,
} RecurKeyRole;

typedef struct RecurKey
{
  const char *name;
  RecurKeyRole role;
  const char *why;
} RecurKey;

/* every key of obj one of keys[] (or of more[], when given): false naming the first that is not, or a refused one,
   with where it was */
bool recur_keys_allowed(const Json *obj, const RecurKey *keys, size_t n, const RecurKey *more, size_t n_more,
                        const char *file, const char *where, char *err);
/* a number key of obj, if there (*have false and true when absent; refused when not a finite number) */
bool recur_jnum(const Json *obj, const char *key, bool *have, double *v, const char *file, char *err);
/* an integer key in lo .. hi, if there */
bool recur_jint(const Json *obj, const char *key, bool *have, int64_t lo, int64_t hi, int64_t *v, const char *file,
                char *err);
bool recur_jbool(const Json *obj, const char *key, bool *have, bool *v, const char *file, char *err);
/* a string key, one of the alternatives (alts NULL-terminated): its index */
bool recur_jpick(const Json *obj, const char *key, bool *have, const char *const *alts, int *v, const char *file,
                 char *err);
/* the .json beside a .safetensors (its stem's), whole: NULL, why in err, for none or not a JSON object */
Json *recur_sidecar(const char *st_path, char out_path[1024], char *err);
/* the adapter shell: the file opened (st_create), paths kept */
RecurAdapter *recur_adapter_new(const char *st_path, const char *sidecar, RecurFormat f, char *err);
/* a tensor's dims (ggml's order: the row's values first) as torch's shape is written: [d1][d0] etc. */
bool recur_shape(const GgufTensor *t, uint32_t n_dims, const uint64_t *torch_shape);
/* "[a, b, c]" of a tensor's torch shape, for errors */
const char *recur_shape_str(const GgufTensor *t, char buf[64]);
/* a decimal index without sign or leading zero at *p, advanced past it; false if none or past max */
bool recur_index(const char **p, int max, int *v);

#endif
