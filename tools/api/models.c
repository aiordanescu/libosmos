/* GET/HEAD /v1/models and GET/HEAD /v1/models/<id>: pack model metadata, quantization report, vision capabilities,
   context length, KV pool, parallel lanes, and default sampling */
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "api.h"
#include "api_util.h"
#include "osmos/model/gguf.h"

void api_models_read(Api *a, const char *model, const char *engram, const char *overlay)
{
  char err[OSMOS_ERR] = "";
  Gguf *e = engram[0] ? gguf_header(engram, err) : NULL;
  Gguf *m = (!engram[0] || e) ? gguf_open_model(model, e != NULL, err) : NULL;
  Gguf *o = m && overlay[0] ? gguf_create(overlay, err) : NULL;
  a->has_quant = m && (!engram[0] || e) && (!overlay[0] || o) && quant_report_with(m, e, o, &a->quant, err);
  gguf_destroy(o), gguf_destroy(m), gguf_destroy(e);
  if (!a->has_quant)
    fprintf(stderr, "osmos-api: no quantization report (GET /v1/models leaves it out): %s\n", err);
}

static void write_bpw(JsonBuf *b, const QuantPart *p)
{
  char t[48];
  snprintf(t, sizeof t, "\"bpw\": %.2f", quant_bpw(p));
  json_puts(b, t);
}

static void write_model_obj(Api *a, JsonBuf *b)
{
  char t[160];
  EngineSnapshot snap;
  engine_snapshot(&a->engine, &snap);
  const unsigned ctx = snap.max_ctx;
  const bool ready = snap.ready;
  const uint64_t kvt = snap.kv_tokens;
  json_puts(b, "{\"id\": ");
  json_dump_string(b, a->model, strlen(a->model));
  snprintf(t, sizeof t, ", \"object\": \"model\", \"created\": %lld, \"owned_by\": \"osmos\"", a->started);
  json_puts(b, t);
  if (a->has_quant)
    json_puts(b, ", \"quantization\": "), json_dump_string(b, a->quant.weights.types, strlen(a->quant.weights.types));
  if (a->vision.on)
    json_puts(b, ", \"architecture\": {\"input_modalities\": [\"text\", \"image\"], "
                 "\"output_modalities\": [\"text\"]}");
  if (ready)
    snprintf(t, sizeof t, ", \"context_length\": %u", ctx), json_puts(b, t);
  json_puts(b, ready ? ", \"osmos\": {\"ready\": true, \"pack\": " : ", \"osmos\": {\"ready\": false, \"pack\": ");
  json_dump_string(b, a->pack, strlen(a->pack));
  if (a->has_quant)
    json_puts(b, ", "), write_bpw(b, &a->quant.weights);
  if (a->has_quant && a->quant.has_file_type)
    snprintf(t, sizeof t, ", \"file_type\": %u", a->quant.file_type), json_puts(b, t);
  if (a->has_quant && a->quant.engram.values)
  {
    json_puts(b, ", \"engram\": {\"quantization\": ");
    json_dump_string(b, a->quant.engram.types, strlen(a->quant.engram.types));
    json_puts(b, ", "), write_bpw(b, &a->quant.engram), json_puts(b, "}");
  }
  if (a->recur[0])
  {
    json_puts(b, ", \"recur\": {\"adapter\": "), json_dump_string(b, a->recur, strlen(a->recur));
    snprintf(t, sizeof t, ", \"passes\": %u, \"prompt_split\": %s}", a->recur_passes,
             a->recur_prompt_split ? "true" : "false");
    json_puts(b, t);
  }
  if (a->vision.on)
  {
    snprintf(t, sizeof t, ", \"vision\": {\"max_images\": %u, \"max_pixels\": %llu", a->vision.max_images,
             (unsigned long long)a->vision.max_pixels);
    json_puts(b, t);
    if (a->vision.tokens)
      snprintf(t, sizeof t, ", \"tokens\": %u", a->vision.tokens), json_puts(b, t);
    json_puts(b, "}");
  }
  if (kvt)
    snprintf(t, sizeof t, ", \"kv_tokens\": %" PRIu64, kvt), json_puts(b, t);
  snprintf(t, sizeof t, ", \"parallel\": %u, \"temperature\": %.9g, \"top_p\": %.9g, \"top_k\": %u, \"min_p\": %.9g}}",
           a->parallel ? a->parallel : 1u, a->temperature, a->top_p, a->top_k, a->min_p);
  json_puts(b, t);
}

void api_models(Api *a, Http *h, bool head_only)
{
  JsonBuf b = {0};
  json_puts(&b, "{\"object\": \"list\", \"data\": [");
  write_model_obj(a, &b);
  json_puts(&b, "]}");
  http_send_buf(h, "application/json", &b, head_only);
}

/* a path segment percent-decoded (%2F a '/', as a client encodes org/model); false: a malformed escape or a NUL */
static bool url_decode(const char *in, char *out, size_t cap)
{
  size_t n = 0;
  for (; *in; in++)
  {
    int c = (unsigned char)*in;
    if (c == '%')
    {
      int v = 0;
      for (int k = 1; k <= 2; k++)
      {
        const int d = api_hex_val((unsigned char)in[k]);
        if (d < 0)
          return false;
        v = v * 16 + d;
      }
      if (!v)
        return false;
      c = v, in += 2;
    }
    if (n + 1 >= cap)
      return false;
    out[n++] = (char)c;
  }
  out[n] = 0;
  return true;
}

void api_model_one(Api *a, Http *h, const char *raw_id, bool head_only)
{
  char id[512];
  const bool decoded = url_decode(raw_id, id, sizeof id);
  if (!decoded || strcmp(id, a->model) != 0)
  {
    char msg[320];
    snprintf(msg, sizeof msg, "model '%.96s' not found (this server serves '%s')", decoded ? id : raw_id, a->model);
    http_error_code(h, 404, msg, "model", "model_not_found");
    return;
  }
  JsonBuf b = {0};
  write_model_obj(a, &b);
  http_send_buf(h, "application/json", &b, head_only);
}
