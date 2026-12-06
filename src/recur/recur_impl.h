/* the recur module's loaders, inside src/recur: what the format readers (fmt_*.c), the key and file helpers (json.c)
   and recur_spec_open (spec.c) share */
#pragma once

#include "osmos/recur/spec.h"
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
/* an array of ascending distinct layers within lo .. hi - 1, into on[] (its count *n) */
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
