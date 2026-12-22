/* the recur module's loaders, inside src/recur: what the format readers (fmt_*.c), the key and file helpers (json.c)
   and recur_spec_open (spec.c) share */
#pragma once

#include "osmos/recur/spec.h"
#include <stddef.h>

#include "osmos/text/json.h"

#define RECUR_CONFIG_BYTES_MAX (1u << 20) /* a config file at most (R5-A's loop.json, adapter_config.json: under 2 KB) */

/* dir/name into out, refused (why said) when it does not fit */
bool recur_join(char out[RECUR_PATH_MAX], const char *dir, const char *name, char *err);
/* a JSON object file of the directory, whole: NULL, why in err, for none or not an object of at most 1 MiB */
Json *recur_read_json(const char *dir, const char *name, char *err);
/* every key of o one of `known` (NULL-ended): a key no list names refused by name, the format said */
bool recur_keys(const Json *o, const char *const *known, const char *file, const char *format, char *err);
/* an integer key in lo .. hi; a finite number key */
bool recur_jint(const Json *o, const char *key, int64_t lo, int64_t hi, int64_t *v, const char *file, char *err);
bool recur_jnum(const Json *o, const char *key, double *v, const char *file, char *err);
/* an array of ascending distinct layers within lo .. hi - 1: into list[0..cap-1] (*n written), or marked in on[] */
bool recur_jlayers_list(const Json *x, int lo, int hi, bool allow_empty, const char *what, int *list, int cap, int *n,
                        const char *file, const char *key, char *err);
bool recur_jlayers(const Json *x, int lo, int hi, bool *on, int *n, const char *file, const char *key, char *err);
/* a safetensors file of the directory, opened and kept by the spec (closed with it): NULL, why in err */
Gguf *recur_open_st(RecurSpec *s, const char *dir, const char *name, char *err);
/* a tensor's dims (the row first in ggml's order) [rows][cols], F32 or BF16 */
bool recur_shaped(const GgufTensor *t, uint64_t rows, uint64_t cols, const char *file, char *err);
/* the checks every format's core shares: inside the model's layers past the first, repeatable (the family's rule) */
bool recur_core_fits(const RecurSpec *s, const RecurModel *m, const char *file, char *err);

/* fmt_r5a.c: an R5-A directory (loop.json, entry.safetensors, core/, coda/) into s */
bool recur_r5a_read(RecurSpec *s, const RecurModel *m, char *err);
/* fmt_r5a_map.c: the entries' tensors into s's bridge; a part's adapter tensors into s's LoRAs (layers[] its layers,
   each of them every one of R5-A's sites); R5-A's target names and the model's site of each */
bool recur_r5a_entry(RecurSpec *s, const Gguf *f, int rank, const char *file, char *err);
bool recur_r5a_adapter(RecurSpec *s, const RecurModel *m, const Gguf *f, const bool *layers, bool coda, int rank,
                       float scale, const char *file, char *err);
bool recur_r5a_targets(const Json *x, const char *file, const char *key, char *err);
bool recur_r5a_sites(const RecurModel *m, const char *file, char *err);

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

/* keys.c: every key of obj one of keys[] (or of more[], when given): false naming the first that is not, or a refused
   one, with where it was */
bool recur_keys_allowed(const Json *obj, const RecurKey *keys, size_t n, const RecurKey *more, size_t n_more,
                        const char *file, const char *where, char *err);
/* a key of obj if it is there (*have false, and true, when absent or null): a finite number, an integer in lo .. hi,
   true or false, one of the strings alts (NULL-ended: its index) */
bool recur_key_num(const Json *obj, const char *key, bool *have, double *v, const char *file, char *err);
bool recur_key_int(const Json *obj, const char *key, bool *have, int64_t lo, int64_t hi, int64_t *v, const char *file,
                   char *err);
bool recur_key_bool(const Json *obj, const char *key, bool *have, bool *v, const char *file, char *err);
bool recur_key_pick(const Json *obj, const char *key, bool *have, const char *const *alts, int *v, const char *file,
                    char *err);
/* a checkpoint's .safetensors path split into s's dir and the file's name, its sidecar's name (the stem's .json) beside
   it; the sidecar read whole (NULL, why in err) */
Json *recur_sidecar(RecurSpec *s, const char *st_path, char name[RECUR_PATH_MAX], char side[RECUR_PATH_MAX], char *err);
/* a tensor's dims (ggml's order: the row's values first) as torch's shape is written ([d1][d0] etc.), F32 or BF16 */
bool recur_shape(const GgufTensor *t, uint32_t n_dims, const uint64_t *torch_shape);
/* "[a, b, c]" of a shape (rev: reverse order, as GGUF dims -> torch), for errors */
const char *recur_dims_str(const uint64_t *dims, uint32_t nd, bool rev, char buf[64]);
const char *recur_shape_str(const GgufTensor *t, char buf[64]);
/* a decimal index without sign or leading zero at *p, advanced past it; false if none or past max */
bool recur_index(const char **p, int max, int *v);

/* fmt_v3.c, fmt_v3_map.c: an alesha-v3 checkpoint (st_path and its parsed sidecar) into s; fmt_l4hc.c: Loop4-HC */
bool recur_v3_read(RecurSpec *s, const RecurModel *m, const char *st_path, const Json *root, const char *name,
                   const char *side, char *err);
bool recur_l4hc_read(RecurSpec *s, const RecurModel *m, const char *st_path, const Json *root, const char *name,
                     const char *side, char *err);
