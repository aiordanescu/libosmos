/* Shared content-part classification across osmos-api (tools/api/image.c) and chat renderers (src/text/chat_*.c):
   keeps image extraction and placeholder emission on a single contract so requests can never drift or mismatch */
#pragma once

#include <stdbool.h>
#include <string.h>

#include "osmos/text/json.h"

static inline bool chat_part_jstr(const Json *v, const char *lit)
{
  const size_t n = strlen(lit);
  return v && v->type == JSON_STRING && v->len == n && memcmp(v->s, lit, n) == 0;
}

static inline bool chat_part_has_nonnull(const Json *o, const char *k)
{
  const Json *v = json_get(o, k);
  return v && v->type != JSON_NULL;
}

/* True iff content part object p is an image part:
   - explicit type in {"image", "image_url", "input_image"}, OR
   - no type (absent or JSON_NULL) and a non-null "image" or "image_url" key.
   An explicit non-image type (e.g. {"type": "text", "text": "hi", "image_url": ...}) is NOT an image part. */
static inline bool chat_part_is_image(const Json *p)
{
  if (!p || p->type != JSON_OBJECT)
    return false;
  const Json *t = json_get(p, "type");
  if (t && t->type != JSON_NULL)
    return chat_part_jstr(t, "image") || chat_part_jstr(t, "image_url") || chat_part_jstr(t, "input_image");
  return chat_part_has_nonnull(p, "image") || chat_part_has_nonnull(p, "image_url");
}

/* True iff content part object p has explicit text type ("text" or "input_text"). */
static inline bool chat_part_is_text(const Json *p)
{
  if (!p || p->type != JSON_OBJECT)
    return false;
  const Json *t = json_get(p, "type");
  return chat_part_jstr(t, "text") || chat_part_jstr(t, "input_text");
}
