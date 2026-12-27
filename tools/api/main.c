/* osmos-api root wiring: config, dialect/tokenizer, vision dir, port file, engine lifecycle, and server_run */
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include "api.h"
#include "api_util.h"
#include "cli.h"
#include "config.h"
#include "dialect.h"
#include "osmos/err.h"
#include "osmos/mem/kv_pool.h"
#include "osmos/model/adapter.h"
#include "osmos/model/dense_quant.h"
#include "osmos/model/gguf.h"
#include "osmos/version.h"
#include "osmos/text/cascade_limits.h"
#include "reply.h"
#include "server.h"

/* atomic port file write via O_CREAT|O_EXCL (mkostemp, mode 0600, refuses symlinks) + fsync + rename */
static bool write_port_file(const char *path, int port, char err[OSMOS_ERR])
{
  char tmp[PATH_MAX];
  if (snprintf(tmp, sizeof tmp, "%s.tmp.XXXXXX", path) >= (int)sizeof tmp)
    return osmos_fail(err, "--port-file path too long");
  const int fd = mkostemp(tmp, O_CLOEXEC);
  if (fd < 0)
    return osmos_fail(err, "--port-file %s: %s", path, strerror(errno));
  char buf[32];
  const int len = snprintf(buf, sizeof buf, "%d\n", port);
  bool ok = len > 0 && (size_t)len < sizeof buf;
  for (size_t at = 0; ok && at < (size_t)len;)
  {
    const ssize_t k = write(fd, buf + at, (size_t)len - at);
    if (k < 0 && errno == EINTR)
      continue;
    if (k <= 0)
      ok = false;
    else
      at += (size_t)k;
  }
  if (ok && fsync(fd) != 0 && errno != EINVAL && errno != EROFS)
    ok = false;
  int se = ok ? 0 : errno;
  if (close(fd) != 0 && ok)
    ok = false, se = errno;
  if (ok && rename(tmp, path) != 0)
    ok = false, se = errno;
  if (!ok)
  {
    (void)unlink(tmp);
    return osmos_fail(err, "--port-file %s: %s", path, strerror(se));
  }
  return true;
}

static bool vision_of(Api *a, const Config *c, bool create_dir, char err[OSMOS_ERR])
{
  ApiVision *v = &a->vision;
  v->pad = a->d->image_pad ? tokenizer_find(a->tok, a->d->image_pad) : -1;
  if (!c->vision_rows[0] && !c->vision_mmproj[0])
    return true;
  if (v->pad < 0)
    return osmos_fail(err, "osmos.json: vision: this model's chat takes no images (no image placeholder)");
  v->on = true;
  snprintf(v->rows, sizeof v->rows, "%s", c->vision_mmproj[0] ? c->vision_mmproj : c->vision_rows);
  const MmprojKind vkind = !strcmp(a->d->arch, "muse-glimmer") ? MMPROJ_KIND_MUSE
                           : !strcmp(a->d->arch, "mistral5")   ? MMPROJ_KIND_PIXTRAL
                                                               : MMPROJ_KIND_QWEN3VL;
  const unsigned def_tok = osmos_vision_default_tokens_for_kind(vkind);
  v->tokens = c->vision_mmproj[0] ? (c->vision_tokens ? c->vision_tokens : def_tok) : 0;
  v->max_images = c->vision_max_images > 0 && c->vision_max_images < GEN_IMAGES_MAX ? (unsigned)c->vision_max_images
                                                                                    : GEN_IMAGES_MAX;
  if (c->vision_max_bytes > (double)a->body_max)
    fprintf(stderr, "osmos-api: vision.max_bytes (%.0f) exceeds body_max (%zu); clamping to %zu\n", c->vision_max_bytes,
            a->body_max, a->body_max);
  v->max_bytes = c->vision_max_bytes > 0 && c->vision_max_bytes < (double)a->body_max ? (size_t)c->vision_max_bytes
                                                                                      : a->body_max;
  v->max_pixels = c->vision_max_pixels > 0 && c->vision_max_pixels < (double)API_IMAGE_PIXELS
                      ? (uint64_t)c->vision_max_pixels
                      : API_IMAGE_PIXELS;
  if (!create_dir)
    return true;
  const char *tmp = getenv("TMPDIR");
  snprintf(v->dir, sizeof v->dir, "%s/osmos-api-images-XXXXXX", tmp && *tmp ? tmp : "/tmp");
  if (!mkdtemp(v->dir))
    return v->dir[0] = 0, osmos_fail(err, "vision: the images' directory not made under %s", tmp && *tmp ? tmp : "/tmp");
  return true;
}

static void init_api_sync(Api *a)
{
  a->wake_rfd = a->wake_wfd = -1;
  a->engine.in_fd = a->engine.out_fd = -1;
  pthread_mutex_init(&a->seen_mu, NULL);
  pthread_mutex_init(&a->ignore_log.mu, NULL);
  pthread_mutex_init(&a->conn_mu, NULL);
  api_cond_init_monotonic(&a->conn_cv);
}

static bool apply_cli_overrides(const ApiCli *cli, Config *c, Api *api)
{
  if (cli->ctx_arg)
  {
    const unsigned ctx = cli_parse_ctx(cli->ctx_arg);
    if (!ctx)
      return cli_die("--ctx takes a length from 4096 to 1048576: N, Nk or Nm (524288, 512k, 1m)"), false;
    fprintf(stderr, "osmos-api: context %u (--ctx; the pack's %u)\n", ctx, c->max_context);
    c->max_context = ctx;
  }
  if (cli->kv_tok_arg && cli->kv_gb_arg)
    return cli_die("--kv-tokens and --kv-gb cannot both be given"), false;
  if (cli->kv_tok_arg)
  {
    uint32_t kv = 0;
    if (!kv_tokens_parse(cli->kv_tok_arg, &kv))
      return cli_die("--kv-tokens takes auto or a token count from 512 to 4294967295: N, Nk or Nm"), false;
    c->kv_tokens = kv, c->kv_gb = 0;
  }
  if (cli->kv_gb_arg)
  {
    char *end = NULL;
    const double gb = strtod(cli->kv_gb_arg, &end);
    if (end == cli->kv_gb_arg || *end || !(gb > 0) || gb > 1e6)
      return cli_die("--kv-gb takes a positive number of GiB"), false;
    c->kv_gb = gb, c->kv_tokens = 0;
  }
  if (cli->body_mb_arg)
  {
    char *e = NULL;
    errno = 0;
    const long mb = strtol(cli->body_mb_arg, &e, 10);
    if (errno || e == cli->body_mb_arg || *e || mb < 1 || mb > (long)(API_BODY_MAX_CAP >> 20))
      return cli_die("--max-body-mb takes an integer from 1 to 128"), false;
    c->max_body_mb = (unsigned)mb;
  }
  api->body_max = c->max_body_mb ? ((size_t)c->max_body_mb << 20) : API_BODY_MAX;
  api->tree_max = api_tree_budget(api->body_max);
  if (cli->ka_arg)
  {
    char *e = NULL;
    errno = 0;
    const long v = strtol(cli->ka_arg, &e, 10);
    if (errno || e == cli->ka_arg || *e || v < API_KEEPALIVE_MIN_MS || v > API_KEEPALIVE_MAX_MS)
      return cli_die("--keepalive-ms: a whole number of milliseconds, 100 to 600000"), false;
    api->keepalive_ms = (uint32_t)v;
  }
  if (cli->no_cache_prompt)
    c->no_cache_prompt = true;
  return true;
}

static void init_model_meta(Api *api, const Config *c)
{
  api->fill_orphans = c->fill_orphans;
  api->temperature = c->temperature, api->top_p = c->top_p, api->top_k = c->top_k, api->min_p = c->min_p;
  api->parallel = c->parallel;
  api->started = (long long)time(NULL);
  reply_make_boot_tag(api->boot_tag);
  if (c->served_name[0])
    snprintf(api->model, sizeof api->model, "%s", c->served_name);
  else
    snprintf(api->model, sizeof api->model, "osmos-%s", c->pack);
  api->ignore = c->ignore;
  snprintf(api->pack, sizeof api->pack, "%s", c->pack);
  if (c->recur[0])
  {
    size_t n = strlen(c->recur);
    while (n > 1 && c->recur[n - 1] == '/')
      n--;
    size_t at = n;
    while (at && c->recur[at - 1] != '/')
      at--;
    snprintf(api->recur, sizeof api->recur, "%.*s", (int)(n - at), c->recur + at);
    api->recur_passes = c->recur_passes, api->recur_prompt_split = c->recur_prompt_split;
  }
}

int main(int argc, char **argv)
{
  Api api;
  memset(&api, 0, sizeof api);
  init_api_sync(&api);
  int rc = 1, lfd = -1;
  bool engine_up = false, port_written = false;
  ApiCli cli;
  if (!cli_parse(argc, argv, &cli))
    goto cleanup;
  for (int i = 0; i < cli.n_allow; i++)
    api.allow[api.n_allow++] = cli.allow[i];
  for (int i = 0; i < cli.n_allow_hosts; i++)
    api.allow_hosts[api.n_allow_hosts++] = cli.allow_hosts[i];
  if (cli.has_api_key)
    memcpy(api.api_key, cli.api_key, sizeof api.api_key);
  api_scrub(cli.api_key, sizeof cli.api_key);
  if (cli.want_help)
  {
    fputs(kApiUsage, stdout), rc = 0;
    goto cleanup;
  }
  if (cli.want_version)
  {
    printf("osmos %s\n", OSMOS_VERSION), rc = 0;
    goto cleanup;
  }
  if (cli.want_tokenize)
  {
    rc = cli.model_path ? cli_tokenize(cli.model_path) : cli_die("usage: osmos-api --tokenize --model <first shard>");
    goto cleanup;
  }
  if (!cli.cfg_path)
  {
    fputs(kApiUsage, stderr), rc = 1;
    goto cleanup;
  }
  const int port = cli.port_arg ? cli_parse_port(cli.port_arg) : API_PORT;
  if (port < 0)
  {
    rc = cli_die("--port takes an integer from 0 to 65535 (0 assigns a free port)");
    goto cleanup;
  }
  char err[OSMOS_ERR] = "", self[PATH_MAX], engine[PATH_MAX];
  const ssize_t sn = readlink("/proc/self/exe", self, sizeof self - 1);
  self[sn > 0 ? sn : 0] = 0;
  char *slash = strrchr(self, '/');
  snprintf(engine, sizeof engine, "%.*s/osmos-serve", slash ? (int)(slash - self) : 1, slash ? self : ".");
  const char *eng_bin = cli.engine_arg ? cli.engine_arg : engine;
  Config c;
  if (!config_read(cli.cfg_path, &c, err))
  {
    rc = cli_die(err);
    goto cleanup;
  }
  init_model_meta(&api, &c);
  if (!apply_cli_overrides(&cli, &c, &api))
    goto cleanup;
  osmos_clear(err);
  Gguf *g = gguf_header(c.model, err);
  const char *arch = gguf_arch(g);
  char model_arch[64] = "";
  int model_embd = 0, model_layers = 0;
  if (arch)
    snprintf(model_arch, sizeof model_arch, "%s", arch);
  if (g && arch)
  {
    char k[128];
    int64_t v = 0;
    snprintf(k, sizeof k, "%s.embedding_length", arch);
    if (gguf_int(gguf_kv(g, k), 0, &v) && v > 0 && v <= INT_MAX)
      model_embd = (int)v;
    snprintf(k, sizeof k, "%s.block_count", arch);
    if (gguf_int(gguf_kv(g, k), 0, &v) && v > 0 && v <= INT_MAX)
    {
      int64_t nl = v, nextn = 0;
      if (!strcmp(arch, "qwen4exp") || !strcmp(arch, "hy_v4_flash"))
      {
        snprintf(k, sizeof k, "%s.nextn_predict_layers", arch);
        if (gguf_int(gguf_kv(g, k), 0, &nextn) && nextn > 0 && nextn < nl)
          nl -= nextn;
      }
      else if (!strcmp(arch, "inkling2"))
      {
        int64_t passes = 0, ls = 0, le = 0;
        if (gguf_int(gguf_kv(g, "inkling2.num_loops"), 0, &passes) && passes >= 2 &&
            gguf_int(gguf_kv(g, "inkling2.loop.core_start"), 0, &ls) &&
            gguf_int(gguf_kv(g, "inkling2.loop.core_end"), 0, &le) && le > ls)
        {
          const int64_t more = (passes - 1) * (le - ls);
          if (more > 0 && more < nl)
            nl -= more;
        }
      }
      model_layers = (int)nl;
    }
  }
  const GgufKv *tmpl = g ? gguf_kv(g, "tokenizer.chat_template") : NULL;
  const GgufKv *pre = g ? gguf_kv(g, "tokenizer.ggml.pre") : NULL;
  api.d = arch ? dialect_resolve(arch, pre && pre->type == GGUF_STRING ? pre->v.s : NULL,
                                 tmpl && tmpl->type == GGUF_STRING ? tmpl->v.s : NULL, &api.dialect_store)
               : NULL;
  if (api.d && !strcmp(api.d->arch, "nemotron_h_moe") && !cli.engine_arg)
  {
    snprintf(engine, sizeof engine, "%.*s/osmos-serve-cascade3", slash ? (int)(slash - self) : 1, slash ? self : ".");
    if (c.parallel != 1 || c.max_context > CASCADE_MAX_CONTEXT || c.drafter[0])
    {
      gguf_destroy(g);
      rc = cli_die("Cascade 3 needs parallel=1, max_context<=1048576 and no drafter");
      goto cleanup;
    }
  }
  api.tok = g && api.d ? tokenizer_create(g, err) : NULL;
  api.preserve_set = c.preserve_set;
  api.preserve_thinking = c.preserve_set ? c.preserve_thinking : (api.d && api.d->preserves);
  if (g && !api.d)
    snprintf(err, sizeof err,
             "the model: no chat dialect for its architecture %.64s "
             "(deepseek41, qwen4exp, lfm3, minicpm5_moe, inkling2, inkling2_loop, hy_v4_flash, mistral5, muse-glimmer, nemotron_h_moe)",
             arch ? arch : "(none)");
  gguf_destroy(g);
  if (!api.tok)
  {
    rc = cli_die(err);
    goto cleanup;
  }
  api.eos = tokenizer_find(api.tok, api.d->eos);
  if (api.eos < 0)
  {
    snprintf(err, sizeof err, "the tokenizer has no %s", api.d->eos);
    rc = cli_die(err);
    goto cleanup;
  }
  api.eos2 = api.d->eos2 ? tokenizer_find(api.tok, api.d->eos2) : -1;
  if (api.eos2 == api.eos)
    api.eos2 = -1;
  if (c.reasoning_effort[0])
  {
    char probe[256];
    JsonBuf pj = {0};
    json_puts(&pj, "{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"reasoning_effort\":");
    json_dump_string(&pj, c.reasoning_effort, strlen(c.reasoning_effort));
    json_puts(&pj, "}");
    Json *jb = !pj.oom ? json_parse(pj.p, pj.n, err) : NULL;
    free(pj.p);
    Request prq = {0};
    const bool eok = jb && request_read_with(jb, api.d, false, api.preserve_thinking, api.preserve_set, 0.0, 1.0, 0,
                                             0.0, API_TREE_MAX, NULL, NULL, &prq, err);
    const bool valid_eff = eok && prq.mode == CHAT_THINKING &&
                           (prq.level[0] || prq.effort > 0 || prq.effort_value != NULL);
    if (valid_eff) /* canonical dialect form across level (Qwen/M5/Muse/Hy4), numeric (DS4), and JSON (Ink2) */
    {
      api.has_default_effort = true;
      if (prq.level[0])
        snprintf(api.reasoning_effort, sizeof api.reasoning_effort, "%s", prq.level);
      api.default_effort = prq.effort;
      api.default_effort_value = prq.effort_value;
      prq.effort_value = NULL;
    }
    request_free(&prq);
    json_free(jb);
    if (!valid_eff)
    {
      snprintf(probe, sizeof probe, "osmos.json: reasoning_effort: %s",
               err[0] ? err : "must be a valid thinking reasoning_effort for this model");
      rc = cli_die(probe);
      goto cleanup;
    }
  }
  if (!vision_of(&api, &c, !cli.want_check, err))
  {
    rc = cli_die(err);
    goto cleanup;
  }
  if (c.calib[0] && !osmos_calib_check_file(c.calib, api.d->arch, err))
  {
    rc = cli_die(err);
    goto cleanup;
  }
  osmos_clear(err);
  char *args[CONFIG_ARGS_MAX];
  if (!config_argv(&c, eng_bin, api.eos, api.eos2, api.d->answer_after, args, err))
  {
    rc = cli_die(err);
    goto cleanup;
  }
  if (access(eng_bin, X_OK) != 0)
  {
    snprintf(err, sizeof err, "engine binary '%.128s' is not executable (%.64s; pass --engine <path>)", eng_bin,
             strerror(errno));
    rc = cli_die(err);
    goto cleanup;
  }
  if (!server_valid_host(cli.host, err))
  {
    rc = cli_die(err);
    goto cleanup;
  }
  if (cli.want_check)
  {
    const OsmosAdapterOverride aov = {(float)c.adapter_strength, c.adapter_rank,
                                      c.adapter_layers[0] ? c.adapter_layers : NULL};
    if (c.adapter[0] &&
        !osmos_adapter_check_file_with(c.adapter, model_arch[0] ? model_arch : NULL, model_embd, model_layers, &aov,
                                       err))
    {
      rc = cli_die(err);
      goto cleanup;
    }
    printf("ok: model=%s pack=%s dialect=%s ctx=%u parallel=%u max_body_mb=%zu vision=%s recur=%s dense_quant=%s engine=%s\n",
           api.model, api.pack, api.d->arch, c.max_context, c.parallel, api.body_max >> 20,
           api.vision.on ? "on" : "off", api.recur[0] ? api.recur : "off", osmos_dq_name(c.dense_quant), eng_bin);
    rc = 0;
    goto cleanup;
  }
  api_models_read(&api, c.model, c.engram, c.overlay);
  int wp[2] = {-1, -1};
  if (pipe2(wp, O_NONBLOCK | O_CLOEXEC) != 0)
  {
    snprintf(err, sizeof err, "wakeup pipe: %s", strerror(errno));
    rc = cli_die(err);
    goto cleanup;
  }
  api.wake_rfd = wp[0], api.wake_wfd = wp[1];
  api.max_conns = c.parallel > 1 ? (int)c.parallel + API_CONNS : API_CONNS;
  if (api.max_conns > API_CONNS_MAX)
    api.max_conns = API_CONNS_MAX;
  osmos_clear(err);
  lfd = server_listen(cli.host, port, api.max_conns, &api.port_bound, &api.loopback, api.host_bound, err);
  if (lfd < 0)
  {
    rc = cli_die(err);
    goto cleanup;
  }
  if (cli.port_file && !write_port_file(cli.port_file, api.port_bound, err))
  {
    rc = cli_die(err);
    goto cleanup;
  }
  port_written = cli.port_file != NULL;
  osmos_clear(err);
  if (!engine_start(&api.engine, args, c.drafter[0] != 0, api.wake_wfd, err))
  {
    rc = cli_die(err);
    goto cleanup;
  }
  engine_up = true;
  fprintf(stderr,
          "osmos-api: http://%s:%d | model=%s pack=%s dialect=%s ctx=%u parallel=%u max_body=%zuMiB%s%s (the engine loading)\n",
          api.host_bound, api.port_bound, api.model, api.pack, api.d->arch, c.max_context, c.parallel,
          api.body_max >> 20, api.vision.on ? " vision=on" : "", api.api_key[0] ? " auth=key" : "");
  if (!api.loopback && !api.api_key[0])
    fprintf(stderr,
            "osmos-api: WARNING: listening on non-loopback address %s without --api-key (unauthenticated access)\n",
            api.host_bound);
  rc = server_run(&api, lfd);
  lfd = -1; /* closed by server_run */

cleanup:
  if (port_written) /* (gone with the server: never a port no one listens on) */
    (void)unlink(cli.port_file);
  if (lfd >= 0)
    close(lfd);
  if (engine_up)
    engine_destroy(&api.engine);
  api_vision_cleanup(&api.vision);
  json_free(api.default_effort_value);
  if (api.tok)
    tokenizer_destroy(api.tok);
  if (api.wake_rfd >= 0)
    close(api.wake_rfd);
  if (api.wake_wfd >= 0)
    close(api.wake_wfd);
  api_scrub(api.api_key, sizeof api.api_key);
  pthread_mutex_destroy(&api.seen_mu);
  pthread_mutex_destroy(&api.ignore_log.mu);
  pthread_mutex_destroy(&api.conn_mu);
  pthread_cond_destroy(&api.conn_cv);
  return rc;
}
