/* GET /v1/models: the pack's one model - its id, what its weights are as stored (issue #88: a client tells a Q4 pack
   from an FP8 one), once the engine is up its context, and with vision on the image input it takes (OpenRouter's
   architecture.input_modalities, and osmos' caps: a client tells a server that reads pictures from one that
   does not) */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "api.h"
#include "osmos/model/gguf.h"

/* the model's headers and the overlay's, read for the report, then let go: osmos-serve opens the model itself. a
   report not read (a shard or the overlay missing, an overlay that does not fit) is said and its fields left out -
   unknown, as before 0.22.1; the engine refuses such a model on its own */
void api_models_read(Api *a, const char *model, const char *engram, const char *overlay)
{
  char err[OSMOS_ERR] = "";
  Gguf *e = engram[0] ? gguf_create(engram, err) : NULL;
  Gguf *m = (!engram[0] || e) ? gguf_create(model, err) : NULL;
  if (!m && e)
  {
    /* with an external Engram table, a 2-shard model's table shard (-00002-of-00002) may be absent */
    char herr[OSMOS_ERR] = "";
    Gguf *h = gguf_header(model, herr);
    const GgufKv *sc = h ? gguf_kv(h, "split.count") : NULL;
    int64_t count = 0;
    if (h && (!sc || (gguf_int(sc, 0, &count) && count <= 2)))
      m = h, osmos_clear(err);
    else
      gguf_destroy(h);
  }
  Gguf *o = m && overlay[0] ? gguf_create(overlay, err) : NULL;
  a->has_quant = m && (!engram[0] || e) && (!overlay[0] || o) && quant_report_with(m, e, o, &a->quant, err);
  gguf_destroy(o), gguf_destroy(m), gguf_destroy(e);
  if (!a->has_quant)
    fprintf(stderr, "osmos-api: no quantization report (GET /v1/models leaves it out): %s\n", err);
}

/* a part's bits a value as llama.cpp prints a model's BPW: two places */
static void bpw(JsonBuf *b, const QuantPart *p)
{
  char t[48];
  snprintf(t, sizeof t, "\"bpw\": %.2f", quant_bpw(p));
  json_puts(b, t);
}

void api_models(Api *a, Http *h)
{
  JsonBuf b = {0};
  char t[96];
  unsigned ctx = 0;
  const bool ready = engine_ready(&a->engine, &ctx); /* listed while loading, said so - and the context once known */
  json_puts(&b, "{\"object\": \"list\", \"data\": [{\"id\": ");
  json_dump_string(&b, a->model, strlen(a->model));
  snprintf(t, sizeof t, ", \"object\": \"model\", \"created\": %lld, \"owned_by\": \"osmos\"", a->started);
  json_puts(&b, t);
  if (a->has_quant)
    json_puts(&b, ", \"quantization\": "), json_dump_string(&b, a->quant.weights.types, strlen(a->quant.weights.types));
  if (a->vision.on)
    json_puts(&b, ", \"architecture\": {\"input_modalities\": [\"text\", \"image\"], "
                  "\"output_modalities\": [\"text\"]}");
  if (ready)
    snprintf(t, sizeof t, ", \"context_length\": %u", ctx), json_puts(&b, t);
  json_puts(&b, ready ? ", \"osmos\": {\"ready\": true, \"pack\": " : ", \"osmos\": {\"ready\": false, \"pack\": ");
  json_dump_string(&b, a->pack, strlen(a->pack));
  if (a->has_quant)
    json_puts(&b, ", "), bpw(&b, &a->quant.weights);
  if (a->has_quant && a->quant.has_file_type)
    snprintf(t, sizeof t, ", \"file_type\": %u", a->quant.file_type), json_puts(&b, t);
  if (a->has_quant && a->quant.engram.values)
  {
    json_puts(&b, ", \"engram\": {\"quantization\": ");
    json_dump_string(&b, a->quant.engram.types, strlen(a->quant.engram.types));
    json_puts(&b, ", "), bpw(&b, &a->quant.engram), json_puts(&b, "}");
  }
  if (a->recur[0]) /* the looped adapter it runs (osmos.json's recur) */
  {
    json_puts(&b, ", \"recur\": {\"adapter\": "), json_dump_string(&b, a->recur, strlen(a->recur));
    snprintf(t, sizeof t, ", \"passes\": %u, \"prompt_split\": %s}", a->recur_passes,
             a->recur_prompt_split ? "true" : "false");
    json_puts(&b, t);
  }
  if (a->vision.on)
  {
    snprintf(t, sizeof t, ", \"vision\": {\"max_images\": %u, \"max_pixels\": %llu", a->vision.max_images,
             (unsigned long long)a->vision.max_pixels);
    json_puts(&b, t);
    if (a->vision.tokens)
      snprintf(t, sizeof t, ", \"tokens\": %u", a->vision.tokens), json_puts(&b, t);
    json_puts(&b, "}");
  }
  json_puts(&b, "}}]}");
  if (!b.oom)
    http_send(h, 200, "application/json", b.p, b.n);
  else
    http_error(h, 500, "out of memory");
  free(b.p);
}
