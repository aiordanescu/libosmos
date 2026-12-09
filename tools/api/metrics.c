/* Prometheus text exposition (0.0.4) for GET /metrics: lifetime engine counters and running-request gauge
   using vLLM-compatible metric names so existing monitors scrape osmos-api directly (Issue #85) */
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "api.h"

#define PROM_TYPE "text/plain; version=0.0.4; charset=utf-8"

/* escape a Prometheus label value (backslash, double quote, newline) into JsonBuf */
static void prom_label(JsonBuf *b, const char *s)
{
  json_puts(b, "\"");
  for (const char *p = s; *p; p++)
  {
    if (*p == '\\')
      json_puts(b, "\\\\");
    else if (*p == '"')
      json_puts(b, "\\\"");
    else if (*p == '\n')
      json_puts(b, "\\n");
    else
      json_put(b, p, 1);
  }
  json_puts(b, "\"");
}

static void prom_u64(JsonBuf *b, const char *name, const char *help, const char *type, const char *model, uint64_t val)
{
  char num[64];
  snprintf(num, sizeof num, " %" PRIu64 "\n", val);
  json_puts(b, "# HELP "), json_puts(b, name), json_puts(b, " "), json_puts(b, help), json_puts(b, "\n");
  json_puts(b, "# TYPE "), json_puts(b, name), json_puts(b, " "), json_puts(b, type), json_puts(b, "\n");
  json_puts(b, name), json_puts(b, "{model_name="), prom_label(b, model), json_puts(b, "}"), json_puts(b, num);
}

static void prom_f64(JsonBuf *b, const char *name, const char *help, const char *type, const char *model, double val)
{
  char num[64];
  snprintf(num, sizeof num, " %.6f\n", val);
  json_puts(b, "# HELP "), json_puts(b, name), json_puts(b, " "), json_puts(b, help), json_puts(b, "\n");
  json_puts(b, "# TYPE "), json_puts(b, name), json_puts(b, " "), json_puts(b, type), json_puts(b, "\n");
  json_puts(b, name), json_puts(b, "{model_name="), prom_label(b, model), json_puts(b, "}"), json_puts(b, num);
}

void api_metrics(Api *a, Http *h)
{
  EngineMetrics m;
  engine_metrics(&a->engine, &m);
  JsonBuf b = {0};
  prom_u64(&b, "vllm:request_prefill_kv_computed_tokens_sum",
           "Total computed prompt tokens (excluding cached prefix hits).", "counter", a->model,
           m.prompt_tokens_computed);
  prom_f64(&b, "vllm:request_prefill_time_seconds_sum", "Total time spent in prompt prefill in seconds.", "counter",
           a->model, m.prompt_seconds);
  prom_u64(&b, "vllm:request_generation_tokens_sum", "Total generated output tokens.", "counter", a->model,
           m.generation_tokens);
  prom_f64(&b, "vllm:request_decode_time_seconds_sum", "Total time spent in token generation in seconds.", "counter",
           a->model, m.decode_seconds);
  prom_u64(&b, "vllm:prompt_tokens_cached_total", "Total prompt tokens served from prefix cache.", "counter", a->model,
           m.prompt_tokens_cached);
  json_puts(&b, "# HELP vllm:request_success_total Total completed requests by finish reason.\n"
                "# TYPE vllm:request_success_total counter\n");
  static const char *const reasons[METRIC_FINISH_COUNT] = {"stop", "length", "cancel", "error"};
  for (int i = 0; i < METRIC_FINISH_COUNT; i++)
  {
    char tail[64];
    snprintf(tail, sizeof tail, ",finished_reason=\"%s\"} %" PRIu64 "\n", reasons[i], m.requests[i]);
    json_puts(&b, "vllm:request_success_total{model_name="), prom_label(&b, a->model), json_puts(&b, tail);
  }
  prom_u64(&b, "vllm:num_requests_running", "Number of requests currently running on the engine.", "gauge", a->model,
           m.running);
  json_puts(&b, "# HELP osmos_prompt_reuse_total Total prefilled requests by KV cache reuse source.\n"
                "# TYPE osmos_prompt_reuse_total counter\n");
  static const char *const vias[METRIC_VIA_COUNT] = {"held", "rollback", "prompt-point", "user-point", "slot", "none"};
  for (int i = 0; i < METRIC_VIA_COUNT; i++)
  {
    char tail[64];
    snprintf(tail, sizeof tail, ",via=\"%s\"} %" PRIu64 "\n", vias[i], m.prompt_reuse[i]);
    json_puts(&b, "osmos_prompt_reuse_total{model_name="), prom_label(&b, a->model), json_puts(&b, tail);
  }
  prom_u64(&b, "osmos_loop_stuck_total", "Total requests flagged stuck by osmos-api loop detection.", "counter",
           a->model, m.loop_stuck);
  if (a->recur[0]) /* the looped adapter it runs (the recur module), its passes: 1 a server */
  {
    char tail[64];
    json_puts(&b, "# HELP osmos_recur_info The recurrent-depth adapter this server runs, its passes and mode.\n"
                  "# TYPE osmos_recur_info gauge\nosmos_recur_info{model_name=");
    prom_label(&b, a->model), json_puts(&b, ",adapter="), prom_label(&b, a->recur);
    snprintf(tail, sizeof tail, ",passes=\"%u\",mode=\"%s\"} 1\n", a->recur_passes,
             a->recur_prompt_split ? "prompt_split" : "uniform");
    json_puts(&b, tail);
  }
  if (b.oom)
    http_error(h, 500, "out of memory");
  else
    http_send(h, 200, PROM_TYPE, b.p, b.n);
  free(b.p);
}
