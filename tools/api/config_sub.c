/* Nested osmos.json section validators: slots, recur, served_name, ignore_fields, vision (config_impl.h) */
#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "config_impl.h"
#include "osmos/recur/spec.h"
#include "request.h"

#define SLOT_GB_MIN 0.001
#define SLOT_MIN_MAX 1e9
#define SLOT_DAYS_MAX 1e5
#define SLOT_NUM_MAX 1e6

bool config_slots(Config *c, const char *cfg_dir, const Json *v, char *err)
{
  if (v->type != JSON_OBJECT)
    return config_fail(err, "an object (keep, shared, dir, cap, gb, ram_gb, min, days)", "slots");
  for (size_t i = 0; i < v->n; i++)
  {
    if (config_key_has_nul(v, i, err))
      return false;
    const char *k = v->key[i];
    const Json *x = v->item[i];
    double d = 0;
    if (!strcmp(k, "keep"))
    {
      if (x->type != JSON_TRUE && x->type != JSON_FALSE)
        return config_fail(err, "true or false", "slots.keep");
      c->slots_off = x->type == JSON_FALSE;
      continue;
    }
    if (!strcmp(k, "shared"))
    {
      if (x->type != JSON_TRUE && x->type != JSON_FALSE)
        return config_fail(err, "true or false", "slots.shared");
      c->slot_shared = x->type == JSON_TRUE;
      continue;
    }
    if (!strcmp(k, "dir"))
    {
      if (!config_path_val(x, cfg_dir, c->slot_dir, sizeof c->slot_dir, false, "slots.dir", err))
        return false;
      continue;
    }
    double *at = !strcmp(k, "cap")      ? &c->slot_cap
                 : !strcmp(k, "gb")     ? &c->slot_gb
                 : !strcmp(k, "ram_gb") ? &c->slot_ram_gb
                 : !strcmp(k, "min")    ? &c->slot_min
                 : !strcmp(k, "days")   ? &c->slot_days
                                        : NULL;
    char name[48];
    snprintf(name, sizeof name, "slots.%.32s", k);
    if (!at)
      return config_fail(err, "a key slots does not take (keep, shared, dir, cap, gb, ram_gb, min, days)", name);
    const bool count = !strcmp(k, "cap") || !strcmp(k, "min");
    const bool zero_ok = !strcmp(k, "ram_gb") || !strcmp(k, "days");
    const double lo = !strcmp(k, "gb") ? SLOT_GB_MIN : zero_ok ? 0.0 : 1.0;
    const double hi = !strcmp(k, "min") ? SLOT_MIN_MAX : !strcmp(k, "days") ? SLOT_DAYS_MAX : SLOT_NUM_MAX;
    if (zero_ok)
    {
      if (!json_num_f64(x, &d))
        return config_fail(err, "a number, 0 or more", name);
      if (!(d >= lo) || d > hi)
        return config_fail(err, "a number in range", name);
      if (!strcmp(k, "ram_gb"))
        c->slot_ram_gb_set = true;
      else
        c->slot_days_set = true;
    }
    else if ((count && x->type != JSON_INT) || !config_num_val(x, &d, name, err) || !(d >= lo) || d > hi)
      return config_fail(err, count ? "a whole count in range" : "a number in range", name);
    *at = d;
  }
  return true;
}

bool config_recur(Config *c, const char *cfg_dir, const Json *v, char *err)
{
  if (v->type != JSON_OBJECT)
    return config_fail(err, "an object (path, passes, cd, cd_ref, prompt_split)", "recur");
  for (size_t i = 0; i < v->n; i++)
  {
    if (config_key_has_nul(v, i, err))
      return false;
    const char *k = v->key[i];
    const Json *x = v->item[i];
    char name[48];
    snprintf(name, sizeof name, "recur.%.32s", k);
    if (!strcmp(k, "path"))
    {
      if (!config_path_val(x, cfg_dir, c->recur, sizeof c->recur, false, "recur.path", err))
        return false;
    }
    else if (!strcmp(k, "passes"))
    {
      long long p = 0;
      if (!json_num_i64(x, 1, RECUR_PASSES_MAX, &p))
        return osmos_fail(err, "osmos.json: recur.passes: a whole count of the core's passes, 1 to %d",
                          RECUR_PASSES_MAX);
      c->recur_passes = (unsigned)p;
    }
    else if (!strcmp(k, "cd"))
    {
      if (!json_num_f64(x, &c->recur_cd) || fabs(c->recur_cd) > (double)FLT_MAX)
        return config_fail(err, "a finite number (LoopCD-Hidden's omega; 0 off)", "recur.cd");
    }
    else if (!strcmp(k, "cd_ref"))
    {
      if (x->type != JSON_STRING || (!json_eq(x->s, x->len, "prev") && !json_eq(x->s, x->len, "first")))
        return config_fail(err, "\"prev\" or \"first\"", "recur.cd_ref");
      c->recur_cd_first = json_eq(x->s, x->len, "first");
    }
    else if (!strcmp(k, "prompt_split"))
    {
      if (x->type != JSON_TRUE && x->type != JSON_FALSE)
        return config_fail(err, "true or false (Prompt-Split: Loop4-HC's)", "recur.prompt_split");
      c->recur_prompt_split = x->type == JSON_TRUE;
    }
    else
      return config_fail(err, "a key recur does not take (path, passes, cd, cd_ref, prompt_split)", name);
  }
  return c->recur[0] && c->recur_passes ? true : config_fail(err, "path and passes are needed", "recur");
}

bool config_served_name(Config *c, const Json *v, char *err)
{
  if (v->type != JSON_STRING || !v->len || v->len >= sizeof c->served_name || json_has_nul(v))
    return config_fail(err, "a model id (1 to 127 characters)", "served_name");
  for (size_t i = 0; i < v->len; i++)
    if (v->s[i] <= ' ' || v->s[i] > '~' || v->s[i] == '"' || v->s[i] == '\\')
      return config_fail(err, "a model id of printable ASCII, no space, quote or backslash", "served_name");
  memcpy(c->served_name, v->s, v->len + 1);
  return true;
}

bool config_ignore_fields(Config *c, const Json *v, char *err)
{
  if (v->type != JSON_ARRAY || !v->n || v->n > API_IGNORE_MAX)
    return config_fail(err,
                       "a list of 1 to 32 request field names, or [\"*\"] (every field osmos-api does not know)",
                       "ignore_fields");
  memset(&c->ignore, 0, sizeof c->ignore);
  for (size_t i = 0; i < v->n; i++)
  {
    const Json *x = v->item[i];
    if (x->type != JSON_STRING || !x->len || x->len >= API_IGNORE_NAME || json_has_nul(x))
      return config_fail(err, "each a field name (1 to 63 characters) or \"*\"", "ignore_fields");
    if (x->len == 1 && x->s[0] == '*')
    {
      c->ignore.any = true;
      continue;
    }
    for (size_t k = 0; k < x->len; k++)
    {
      const char ch = x->s[k];
      if (!((ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') || (ch >= '0' && ch <= '9') || ch == '_' ||
            ch == '-' || ch == '.'))
        return config_fail(err, "each a field name of letters, digits, '_', '-' or '.', or \"*\"", "ignore_fields");
    }
    if (request_field_known(x->s) && !request_field_passive(x->s))
      return config_fail(err, "a known field osmos-api handles (cannot be ignored by name)", "ignore_fields");
    memcpy(c->ignore.name[c->ignore.n++], x->s, x->len + 1);
  }
  return true;
}

bool config_vision(Config *c, const char *cfg_dir, const Json *v, char *err)
{
  if (v->type != JSON_OBJECT)
    return config_fail(err, "an object (mmproj or rows, tokens, max_images, max_bytes, max_pixels, fetch_urls)",
                       "vision");
  for (size_t i = 0; i < v->n; i++)
  {
    if (config_key_has_nul(v, i, err))
      return false;
    const char *k = v->key[i];
    const Json *x = v->item[i];
    char name[48];
    snprintf(name, sizeof name, "vision.%.32s", k);
    if (!strcmp(k, "rows"))
    {
      if (!config_path_val(x, cfg_dir, c->vision_rows, sizeof c->vision_rows, false, name, err))
        return false;
      continue;
    }
    if (!strcmp(k, "mmproj"))
    {
      if (!config_path_val(x, cfg_dir, c->vision_mmproj, sizeof c->vision_mmproj, false, name, err))
        return false;
      continue;
    }
    if (!strcmp(k, "tokens"))
    {
      long long t = 0;
      if (!json_num_i64(x, API_VISION_TOKENS_MIN, API_VISION_TOKENS_MAX, &t))
        return osmos_fail(err, "osmos.json: %s: an image's merged rows at most, %u to %u", name, API_VISION_TOKENS_MIN,
                          API_VISION_TOKENS_MAX);
      c->vision_tokens = (unsigned)t;
      continue;
    }
    if (!strcmp(k, "fetch_urls"))
    {
      if (x->type != JSON_FALSE)
        return config_fail(err, "false (image URLs are not fetched here: send data: URLs)", name);
      continue;
    }
    double *at = !strcmp(k, "max_images")   ? &c->vision_max_images
                 : !strcmp(k, "max_bytes")  ? &c->vision_max_bytes
                 : !strcmp(k, "max_pixels") ? &c->vision_max_pixels
                                            : NULL;
    if (!at)
      return config_fail(err,
                         "a key vision does not take (mmproj, rows, tokens, max_images, max_bytes, max_pixels, fetch_urls)",
                         name);
    const long long cap = !strcmp(k, "max_images")   ? (long long)GEN_IMAGES_MAX
                          : !strcmp(k, "max_bytes")  ? (long long)API_BODY_MAX_CAP
                                                     : (long long)API_IMAGE_PIXELS;
    long long val = 0;
    if (!json_num_i64(x, 1, cap, &val))
      return osmos_fail(err, "osmos.json: %s: a whole count from 1 to %lld", name, cap);
    *at = (double)val;
  }
  if (!c->vision_rows[0] == !c->vision_mmproj[0])
    return config_fail(err,
                       "one image source: mmproj (the model's projector, encoded here) or rows (an encoder's rows by "
                       "each image's hash)",
                       "vision");
  if (c->vision_tokens && !c->vision_mmproj[0])
    return config_fail(err, "the encoder's (mmproj): rows kept come at their own size", "vision.tokens");
  return true;
}
