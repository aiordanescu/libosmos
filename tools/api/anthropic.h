#pragma once
/* Anthropic Messages API translation and endpoints (anthropic_req.c, anthropic.c):
   POST /v1/messages (streaming SSE + non-streaming JSON) and POST /v1/messages/count_tokens */
#include <stdbool.h>
#include <stddef.h>

#include "api.h"

/* Translate an Anthropic Messages API JSON body into a validated internal Request (feeding the normalized OpenAI-shape
   tree through request_read_with so all 9 dialects, loop detection, and fill_orphans work identically). */
bool anthropic_request_read_with(const Json *body, const Dialect *d, bool fill_orphans, bool preserve_default,
                                 bool preserve_set, double temperature, double top_p, unsigned top_k, double min_p,
                                 size_t tree_budget, bool count_only, Request *r, char err[OSMOS_ERR]);
