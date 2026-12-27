#pragma once
/* prompt defusing, rendering, tokenization, prefix-cache mark computation, and retry-ring hashing (prompt.c) */
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "api.h"

int32_t *prompt_ids(Api *a, const Request *rq, size_t *n, bool *oom_out, char err[OSMOS_ERR]);
int32_t *prompt_build(Api *a, const Request *rq, size_t *n, unsigned *mark_out, bool *oom_out, char err[OSMOS_ERR]);
unsigned prompt_next_mark(Api *a, const Request *rq, const int32_t *ids, size_t n);
uint64_t prompt_hash_ids(const int32_t *ids, size_t n, const Sampling *s, uint32_t think_budget, const GenImg *spans,
                         size_t n_spans);
unsigned prompt_record(Api *a, uint64_t hash, size_t n);
