/* API safety, correctness, security & performance unit tests (linked into bin/test_api_safety; runs under
   make tests, make asan, and make tsan) */
#define _GNU_SOURCE
#include <assert.h>
#include <errno.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <pthread.h>
#include <signal.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include "answer.h"
#include "anthropic.h"
#include "api.h"
#include "api_util.h"
#include "cli.h"
#include "config.h"
#include "dialect.h"
#include "image.h"
#include "loop.h"
#include "osmos/model/gguf.h"
#include "prompt.h"
#include "prompt_impl.h"
#include "reply.h"
#include "request.h"
#include "server.h"

#define CHECK(x)                                                               \
  do                                                                           \
  {                                                                            \
    if (!(x))                                                                  \
    {                                                                          \
      fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #x);    \
      exit(1);                                                                 \
    }                                                                          \
  } while (0)

/* A1: reply_message() UAF + double-free when parser allocates out before returning false (e.g. calls.oom) */
static bool fake_oom_parse(const Dialect *d, const Request *r, const char *text, const char *shape, size_t n,
                           JsonBuf *out, char *err)
{
  (void)d, (void)r, (void)text, (void)shape, (void)n;
  json_puts(out, "{\"role\":\"assistant\",\"content\":\"partial\"}");
  osmos_fail(err, "simulated parser oom");
  return false;
}

static void test_a1_reply_message_oom_no_uaf(void)
{
  static const char *const no_refused[] = {NULL};
  Dialect d = {0};
  d.eos = "<eos>", d.think_end = "</think>", d.calls_open = "<calls>", d.refused = no_refused;
  d.parse = fake_oom_parse;
  Answer s = {0};
  s.d = &d;
  json_puts(&s.text, "hello<eos>");
  json_puts(&s.shape, "hello<eos>");
  Request rq = {0};
  rq.mode = CHAT_PLAIN;
  bool parsed = true;
  char err[OSMOS_ERR] = "";
  Json *m = reply_message(&s, &rq, "t-", 7, &parsed, err);
  CHECK(!parsed);
  CHECK(m != NULL);
  const Json *content = json_get(m, "content");
  CHECK(content && content->type == JSON_STRING && !strcmp(content->s, "hello"));
  json_free(m);
  answer_free(&s);
  printf("  A1 reply_message OOM no UAF/double-free ok\n");
}

/* A4: http_linger(fd, false) must be bounded even if peer streams bytes continuously */
typedef struct PumpArg
{
  int fd;
  atomic_bool stop;
} PumpArg;

static void *pump_thread(void *arg)
{
  PumpArg *p = arg;
  char buf[16384];
  memset(buf, 'A', sizeof buf);
  while (!atomic_load(&p->stop))
  {
    ssize_t k = send(p->fd, buf, sizeof buf, MSG_NOSIGNAL | MSG_DONTWAIT);
    if (k <= 0)
      usleep(1000);
  }
  return NULL;
}

static void test_a4_linger_nonblock_bounded(void)
{
  int sv[2];
  CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);
  PumpArg pa = {sv[1], false};
  pthread_t th;
  CHECK(pthread_create(&th, NULL, pump_thread, &pa) == 0);
  usleep(20 * 1000); /* fill socket buffer */
  struct timespec t0, t1;
  clock_gettime(CLOCK_MONOTONIC, &t0);
  http_linger(sv[0], false);
  clock_gettime(CLOCK_MONOTONIC, &t1);
  atomic_store(&pa.stop, true);
  close(sv[0]);
  pthread_join(th, NULL);
  close(sv[1]);
  const double ms = (double)(t1.tv_sec - t0.tv_sec) * 1e3 + (double)(t1.tv_nsec - t0.tv_nsec) * 1e-6;
  CHECK(ms < 500.0);
  printf("  A4 http_linger(false) bounded (%.2f ms) ok\n", ms);
}

/* A8: HTTP header syntax, Expect: 100-continue (417 / HTTP/1.0), and Origin sentinel */
static int send_req_and_read_head(const char *raw, Http *h, HttpHead *rd, char err[OSMOS_ERR], char *peer_out,
                                  size_t peer_cap)
{
  int sv[2];
  CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);
  const size_t n = strlen(raw);
  CHECK(send(sv[1], raw, n, 0) == (ssize_t)n);
  shutdown(sv[1], SHUT_WR);
  memset(h, 0, sizeof *h);
  h->fd = sv[0];
  memset(rd, 0, sizeof *rd);
  const int st = http_read_head(h, rd, err);
  if (peer_out && peer_cap)
  {
    ssize_t k = recv(sv[1], peer_out, peer_cap - 1, MSG_DONTWAIT);
    peer_out[k > 0 ? k : 0] = '\0';
  }
  close(sv[0]);
  close(sv[1]);
  return st;
}

static void test_a8_http_head_hardening(void)
{
  Http h;
  HttpHead rd;
  char err[OSMOS_ERR], peer[256];

  CHECK(send_req_and_read_head("GET /health HTTP/1.1\r\nHost: localhost\r\n folded: 1\r\n\r\n", &h, &rd, err, NULL, 0) == 400);
  http_head_free(&rd);
  CHECK(send_req_and_read_head("GET /health HTTP/1.1\r\nHost : localhost\r\n\r\n", &h, &rd, err, NULL, 0) == 400);
  http_head_free(&rd);
  CHECK(send_req_and_read_head("GET /health HTTP/1.1\r\nBadHeaderNoColon\r\n\r\n", &h, &rd, err, NULL, 0) == 400);
  http_head_free(&rd);

  CHECK(send_req_and_read_head("POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: 2\r\n"
                               "Expect: not-100-continue\r\n\r\n{}",
                               &h, &rd, err, NULL, 0) == 417);
  http_head_free(&rd);

  CHECK(send_req_and_read_head("POST /v1/chat/completions HTTP/1.0\r\nHost: localhost\r\nContent-Length: 2\r\n"
                               "Expect: 100-continue\r\n\r\n",
                               &h, &rd, err, peer, sizeof peer) == 0);
  CHECK(!rd.cont);
  http_head_free(&rd);

  CHECK(send_req_and_read_head("GET /health HTTP/1.1\r\nHost: localhost\r\nOrigin:\r\n\r\n", &h, &rd, err, NULL, 0) == 0);
  CHECK(strcmp(h.origin, "?") != 0);
  CHECK(h.origin_invalid);
  http_head_free(&rd);

  printf("  A8 HTTP header syntax, 417 Expect, HTTP/1.0 & Origin sentinel ok\n");
}

/* A9: config_read NUL, duplicate keys, directory auto-resolve, upfront validation & drafted budget fallback */
static void test_a9_config_hardening(void)
{
  char dir[] = "/tmp/osmos-api-safety-XXXXXX";
  CHECK(mkdtemp(dir) != NULL);
  char path[PATH_MAX], err[OSMOS_ERR];
  Config c;

  CHECK(!config_read(dir, &c, err));
  CHECK(strstr(err, "not a JSON object") == NULL);

  snprintf(path, sizeof path, "%s/nul.json", dir);
  FILE *f = fopen(path, "w");
  CHECK(f != NULL);
  fputs("{\"pack\":\"test\",\"model\":\"\\u0000/a\",\"max_context\":4096}", f);
  fclose(f);
  CHECK(!config_read(path, &c, err));
  unlink(path);

  snprintf(path, sizeof path, "%s/dup.json", dir);
  f = fopen(path, "w");
  CHECK(f != NULL);
  fputs("{\"pack\":\"a\",\"pack\":\"b\",\"model\":\"/m\",\"max_context\":4096}", f);
  fclose(f);
  CHECK(!config_read(path, &c, err));
  unlink(path);

  snprintf(path, sizeof path, "%s/keep.json", dir);
  f = fopen(path, "w");
  CHECK(f != NULL);
  fputs("{\"pack\":\"a\",\"model\":\"/m\",\"max_context\":4096,\"keep\":16}", f);
  fclose(f);
  CHECK(!config_read(path, &c, err));
  unlink(path);

  snprintf(path, sizeof path, "%s/rec.json", dir);
  f = fopen(path, "w");
  CHECK(f != NULL);
  fputs("{\"pack\":\"a\",\"model\":\"/m\",\"max_context\":4096,\"recur\":{\"path\":\"/r\",\"passes\":99}}", f);
  fclose(f);
  CHECK(!config_read(path, &c, err));
  unlink(path);

  snprintf(path, sizeof path, "%s/osmos.json", dir);
  f = fopen(path, "w");
  CHECK(f != NULL);
  fputs("{\"pack\":\"p\",\"model\":\"/m.gguf\",\"drafter\":\"/d.gguf\",\"budget_gib\":12,\"max_context\":\"64k\","
        "\"kv_tokens\":\"16k\",\"max_body_mb\":64}",
        f);
  fclose(f);
  CHECK(config_read(dir, &c, err));
  CHECK(c.max_context == 65536u && c.kv_tokens == 16384u);
  char *argv[CONFIG_ARGS_MAX];
  CHECK(config_argv(&c, "/bin/true", 1, -1, NULL, argv, err));
  bool saw_budget_12 = false;
  for (int i = 0; argv[i]; i++)
    if (!strcmp(argv[i], "--budget") && argv[i + 1] && !strcmp(argv[i + 1], "12"))
      saw_budget_12 = true;
  CHECK(saw_budget_12);
  /* secondary eos2 forwarded as comma-separated --eos id1,id2 (and deduplicated when eos2 == eos) */
  CHECK(config_argv(&c, "/bin/true", 200008, 200001, NULL, argv, err));
  bool saw_eos2 = false;
  for (int i = 0; argv[i]; i++)
    if (!strcmp(argv[i], "--eos") && argv[i + 1] && !strcmp(argv[i + 1], "200008,200001"))
      saw_eos2 = true;
  CHECK(saw_eos2);
  CHECK(config_argv(&c, "/bin/true", 200008, 200008, NULL, argv, err));
  bool saw_eos1 = false;
  for (int i = 0; argv[i]; i++)
    if (!strcmp(argv[i], "--eos") && argv[i + 1] && !strcmp(argv[i + 1], "200008"))
      saw_eos1 = true;
  CHECK(saw_eos1);
  /* optional osmos.json reasoning_effort default */
  f = fopen(path, "w");
  CHECK(f != NULL);
  fputs("{\"pack\":\"p\",\"model\":\"/m.gguf\",\"max_context\":4096,\"reasoning_effort\":\"high\"}", f);
  fclose(f);
  CHECK(config_read(dir, &c, err) && !strcmp(c.reasoning_effort, "high"));
  unlink(path);
  rmdir(dir);
  printf("  A9 config_read NUL, duplicate, dir-resolve, k/m suffixes & drafted budget fallback ok\n");
}

/* A9 + 0.31.3: request validation (NUL, thinking.type allowlist, preserve_thinking fail-closed, DS unconditional checks) */
static void test_a9_request_hardening(void)
{
  char err[OSMOS_ERR] = "";
  const Dialect *dq = dialect_of("qwen4exp", "qwen4", NULL);
  const Dialect *dd = dialect_of("deepseek41", NULL, NULL);
  const Dialect *dl = dialect_of("lfm3", NULL, NULL);
  const Dialect *di = dialect_of("inkling2", NULL, NULL);
  const Dialect *dm = dialect_of("minicpm5_moe", NULL, NULL);
  CHECK(dq && dd && dl && di && dm);
  Request r;

  /* Embedded NUL in reasoning_effort must be refused */
  const char *nul_eff = "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"reasoning_effort\":\"high\\u0000x\"}";
  Json *j = json_parse(nul_eff, strlen(nul_eff), err);
  CHECK(j != NULL && !request_read(j, dq, false, true, 0.0, 1.0, 0, NULL, &r, err));
  json_free(j);

  /* DeepSeek messages[0].tools must be validated unconditionally even when top-level tools is present */
  const char *ds_bad_tools =
      "{\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"ok\"}}],"
      "\"messages\":[{\"role\":\"system\",\"content\":\"s\",\"tools\":\"evil\"},{\"role\":\"user\",\"content\":\"hi\"}]}";
  j = json_parse(ds_bad_tools, strlen(ds_bad_tools), err);
  CHECK(j != NULL && !request_read(j, dd, false, true, 0.0, 1.0, 0, NULL, &r, err));
  json_free(j);

  /* DeepSeek messages[1].response_format must be refused even when top-level response_format is present */
  const char *ds_bad_rf =
      "{\"response_format\":{\"type\":\"json_object\"},"
      "\"messages\":[{\"role\":\"system\",\"content\":\"s\"},{\"role\":\"user\",\"content\":\"hi\",\"response_format\":\"evil\"}]}";
  j = json_parse(ds_bad_rf, strlen(ds_bad_rf), err);
  CHECK(j != NULL && !request_read(j, dd, false, true, 0.0, 1.0, 0, NULL, &r, err));
  json_free(j);

  /* Unknown subkey in stream_options must be refused */
  const char *bad_so = "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"stream_options\":{\"bogus\":true}}";
  j = json_parse(bad_so, strlen(bad_so), err);
  CHECK(j != NULL && !request_read(j, dq, false, true, 0.0, 1.0, 0, NULL, &r, err));
  json_free(j);

  /* max_tokens validated even when max_completion_tokens is also provided */
  const char *bad_mt =
      "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"max_tokens\":-5,\"max_completion_tokens\":10}";
  j = json_parse(bad_mt, strlen(bad_mt), err);
  CHECK(j != NULL && !request_read(j, dq, false, true, 0.0, 1.0, 0, NULL, &r, err));
  json_free(j);

  /* 0.31.3: thinking.type allowlisted strictly to {"enabled", "disabled"} */
  const char *th_ok = "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"thinking\":{\"type\":\"enabled\"}}";
  j = json_parse(th_ok, strlen(th_ok), err);
  CHECK(j != NULL && request_read(j, dq, false, true, 0.0, 1.0, 0, NULL, &r, err) && r.mode == CHAT_THINKING);
  request_free(&r), json_free(j);

  const char *th_bad = "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"thinking\":{\"type\":\"off\"}}";
  j = json_parse(th_bad, strlen(th_bad), err);
  CHECK(j != NULL && !request_read(j, dq, false, true, 0.0, 1.0, 0, NULL, &r, err));
  json_free(j);

  /* 0.31.3: thinking.type vs enable_thinking conflict refused */
  const char *th_conflict =
      "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"thinking\":{\"type\":\"enabled\"},"
      "\"chat_template_kwargs\":{\"enable_thinking\":false}}";
  j = json_parse(th_conflict, strlen(th_conflict), err);
  CHECK(j != NULL && !request_read(j, dd, false, true, 0.0, 1.0, 0, NULL, &r, err));
  json_free(j);

  /* 0.31.3: preserve_thinking works on LFM3, refused on DS/Ink2/MC5 */
  const char *pt_alias =
      "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"chat_template_kwargs\":{\"preserved_thinking\":true}}";
  j = json_parse(pt_alias, strlen(pt_alias), err);
  CHECK(j != NULL);
  CHECK(request_read(j, dl, false, false, 0.0, 1.0, 0, NULL, &r, err));
  CHECK(r.preserve == true && r.preserve_given == true);
  request_free(&r);
  CHECK(!request_read(j, dd, false, false, 0.0, 1.0, 0, NULL, &r, err));
  CHECK(!request_read(j, di, false, false, 0.0, 1.0, 0, NULL, &r, err));
  CHECK(!request_read(j, dm, false, false, 0.0, 1.0, 0, NULL, &r, err));
  json_free(j);

  /* 0.31.3: invalid types on model/user/metadata/parallel_tool_calls refused */
  const char *bad_types[] = {
      "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"model\":123}",
      "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"user\":true}",
      "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"metadata\":\"str\"}",
      "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"parallel_tool_calls\":\"no\"}",
  };
  for (size_t i = 0; i < sizeof bad_types / sizeof *bad_types; i++)
  {
    j = json_parse(bad_types[i], strlen(bad_types[i]), err);
    CHECK(j != NULL && !request_read(j, dq, false, true, 0.0, 1.0, 0, NULL, &r, err));
    json_free(j);
  }

  /* Unknown field refusal hints ignore_fields */
  const char *unk = "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"bogus_field\":1}";
  j = json_parse(unk, strlen(unk), err);
  CHECK(j != NULL && !request_read(j, dq, false, true, 0.0, 1.0, 0, NULL, &r, err));
  CHECK(strstr(err, "ignore_fields") != NULL);
  json_free(j);

  printf("  A9+0.31.3 request validation (thinking.type, preserve fail-closed, DS tools/rf, types) ok\n");
}

/* A10: image.c JSON_NULL, base64 whitespace, RFC 2397 data: params, role:"tool" images */
static void test_a10_image_ergonomics(void)
{
  static const char b64_png_nl[] =
      "iVBORw0KGgoAAAANSUhEUgAAAAEAAAAB\n"
      "CAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC";
  ApiVision cfg = {0};
  cfg.on = true, cfg.max_images = 4, cfg.max_bytes = 65536, cfg.max_pixels = API_IMAGE_PIXELS;
  char err[OSMOS_ERR] = "";

  ApiVision off = {0};
  const char *null_img =
      "[{\"role\":\"user\",\"content\":[{\"type\":\"text\",\"text\":\"hi\",\"image_url\":null,\"image\":null}]}]";
  Json *msgs = json_parse(null_img, strlen(null_img), err);
  CHECK(msgs != NULL);
  ApiImages im = {0};
  CHECK(api_images_read(&off, msgs, &im, err));
  CHECK(im.n == 0);
  api_images_free(&im);
  json_free(msgs);

  JsonBuf jb = {0};
  json_puts(&jb, "[{\"role\":\"tool\",\"content\":[{\"type\":\"image_url\",\"image_url\":{\"url\":");
  char url[256];
  snprintf(url, sizeof url, "DATA:IMAGE/PNG;charset=utf-8;base64,%s", b64_png_nl);
  json_dump_string(&jb, url, strlen(url));
  json_puts(&jb, "}}]}]");
  msgs = json_parse(jb.p, jb.n, err);
  free(jb.p);
  CHECK(msgs != NULL);
  CHECK(api_images_read(&cfg, msgs, &im, err));
  CHECK(im.n == 1 && im.v[0].width == 1 && im.v[0].height == 1);
  api_images_free(&im);
  json_free(msgs);

  printf("  A10 image JSON_NULL, base64 whitespace, RFC 2397 data: params & tool-role image ok\n");
}

/* A10 + 0.31.3: loop_read 10k-call O(N log N) perf, mixed-ID result_of fix, embedded NUL IDs & LoopFillView */
static void test_a10_loop_hardening(void)
{
  char err[OSMOS_ERR] = "";
  const char *plain_chat =
      "[{\"role\":\"user\",\"content\":\"hi 1\"},{\"role\":\"assistant\",\"content\":\"reply 1\"},"
      "{\"role\":\"user\",\"content\":\"hi 2\"},{\"role\":\"assistant\",\"content\":\"reply 2\"},"
      "{\"role\":\"user\",\"content\":\"hi 3\"},{\"role\":\"assistant\",\"content\":\"reply 3\"},"
      "{\"role\":\"user\",\"content\":\"hi 4\"},{\"role\":\"assistant\",\"content\":\"reply 4\"},"
      "{\"role\":\"user\",\"content\":\"hi 5\"}]";
  Json *msgs = json_parse(plain_chat, strlen(plain_chat), err);
  CHECK(msgs != NULL);
  Loop l;
  loop_read(msgs, &l);
  CHECK(!l.stuck);
  json_free(msgs);

  /* 0.31.3: 10,000 tool calls + 10,000 reversed results must finish fast (O(N log N), not O(N^2)) */
  JsonBuf jb = {0};
  json_puts(&jb, "[{\"role\":\"user\",\"content\":\"go\"},{\"role\":\"assistant\",\"content\":\"\",\"tool_calls\":[");
  const int N = 10000;
  for (int i = 0; i < N; i++)
  {
    char it[128];
    snprintf(it, sizeof it, "%s{\"id\":\"c%d\",\"type\":\"function\",\"function\":{\"name\":\"f\",\"arguments\":\"{}\"}}",
             i ? "," : "", i);
    json_puts(&jb, it);
  }
  json_puts(&jb, "]}");
  for (int i = N - 1; i >= 0; i--)
  {
    char it[96];
    snprintf(it, sizeof it, ",{\"role\":\"tool\",\"tool_call_id\":\"c%d\",\"content\":\"ok\"}", i);
    json_puts(&jb, it);
  }
  json_puts(&jb, "]");
  msgs = json_parse_within(jb.p, jb.n, API_TREE_MAX, NULL, err);
  free(jb.p);
  CHECK(msgs != NULL);
  const int64_t t0 = api_now_ms();
  loop_read(msgs, &l);
  const int64_t dt = api_now_ms() - t0;
  CHECK(l.n_orphan_calls == 0 && l.n_orphan_results == 0);
  CHECK(dt < 500);
  json_free(msgs);

  /* 0.31.3: mixed-ID result matching: Call 0 has no id, Call 1 has id "c1"; Tool 0 has tool_call_id "c1" ("r1"),
     Tool 1 has no tool_call_id ("r0_a" vs "r0_b"). Call 0 must NOT steal Tool 0 ("r1"), so the two turns differ! */
  const char *mixed =
      "[{\"role\":\"user\",\"content\":\"go\"},"
      "{\"role\":\"assistant\",\"content\":\"\",\"tool_calls\":["
      "{\"type\":\"function\",\"function\":{\"name\":\"f0\",\"arguments\":\"{}\"}},"
      "{\"id\":\"c1\",\"type\":\"function\",\"function\":{\"name\":\"f1\",\"arguments\":\"{}\"}}]},"
      "{\"role\":\"tool\",\"tool_call_id\":\"c1\",\"content\":\"r1\"},"
      "{\"role\":\"tool\",\"content\":\"r0_a\"},"
      "{\"role\":\"assistant\",\"content\":\"\",\"tool_calls\":["
      "{\"type\":\"function\",\"function\":{\"name\":\"f0\",\"arguments\":\"{}\"}},"
      "{\"id\":\"c1\",\"type\":\"function\",\"function\":{\"name\":\"f1\",\"arguments\":\"{}\"}}]},"
      "{\"role\":\"tool\",\"tool_call_id\":\"c1\",\"content\":\"r1\"},"
      "{\"role\":\"tool\",\"content\":\"r0_b\"}]";
  msgs = json_parse(mixed, strlen(mixed), err);
  CHECK(msgs != NULL);
  loop_read(msgs, &l);
  CHECK(l.n_orphan_calls == 0 && l.n_orphan_results == 0);
  CHECK(l.unchanged_repeats == 1); /* turn 1 had r0_a, turn 2 had r0_b -> NOT unchanged! */
  json_free(msgs);

  /* 0.31.3: embedded NUL IDs are distinct (length-safe compare) */
  const char *nul_ids =
      "[{\"role\":\"user\",\"content\":\"go\"},"
      "{\"role\":\"assistant\",\"content\":\"\",\"tool_calls\":["
      "{\"id\":\"a\\u0000x\",\"type\":\"function\",\"function\":{\"name\":\"f\",\"arguments\":\"{}\"}},"
      "{\"id\":\"a\\u0000y\",\"type\":\"function\",\"function\":{\"name\":\"f\",\"arguments\":\"{}\"}}]},"
      "{\"role\":\"tool\",\"tool_call_id\":\"a\\u0000y\",\"content\":\"ok\"}]";
  msgs = json_parse(nul_ids, strlen(nul_ids), err);
  CHECK(msgs != NULL);
  loop_read(msgs, &l);
  CHECK(l.n_orphan_calls == 1 && l.n_orphan_results == 0);
  json_free(msgs);

  /* 0.31.3: LoopFillView inserts synthetic orphan without serializing/mutating original body */
  const char *orph_body =
      "{\"messages\":[{\"role\":\"user\",\"content\":\"go\"},"
      "{\"role\":\"assistant\",\"content\":\"\",\"tool_calls\":["
      "{\"id\":\"miss1\",\"type\":\"function\",\"function\":{\"name\":\"f\",\"arguments\":\"{}\"}}]}]}";
  Json *body = json_parse(orph_body, strlen(orph_body), err);
  CHECK(body != NULL);
  LoopFillView fv;
  CHECK(loop_fill_view_create(body, API_TREE_MAX, &fv, err));
  const Json *fms = json_get(&fv.body, "messages");
  CHECK(fms && fms->type == JSON_ARRAY && fms->n == 3);
  CHECK(!strcmp(json_str(fms->item[2], "role"), "tool"));
  CHECK(!strcmp(json_str(fms->item[2], "tool_call_id"), "miss1"));
  loop_fill_view_destroy(&fv);
  json_free(body);

  printf("  A10+0.31.3 loop 10k-call O(N log N) (%lld ms), mixed-ID, NUL-ID & LoopFillView ok\n", (long long)dt);
}

/* A10 + 0.31.3: answer_advance linear whitespace, held prefix, lazy COW shape & marks[] bounds guard */
static void test_a10_answer_hardening(void)
{
  const Dialect *dm = dialect_of("minicpm5_moe", NULL, NULL);
  CHECK(dm != NULL);
  int sv[2];
  CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);
  Answer s = {0};
  s.fd = sv[0], s.stream = true, s.d = dm, s.phase = PHASE_CONTENT, s.begun = true;
  json_puts(&s.text, "x");
  s.sent = 1; /* s.shape.p intentionally NULL: tests lazy COW path too! */
  const int64_t t0 = api_now_ms();
  for (int i = 0; i < 2000; i++)
  {
    json_puts(&s.text, "                ");
    answer_advance(&s);
  }
  const int64_t dt = api_now_ms() - t0;
  CHECK(s.shape.p == NULL); /* remained zero-copy! */
  answer_free(&s);
  close(sv[0]);
  close(sv[1]);
  CHECK(dt < 100);

  /* Held marker prefix before whitespace */
  CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);
  s = (Answer){.fd = sv[0], .stream = false, .d = dm, .phase = PHASE_CONTENT, .begun = true};
  const char *pieces[] = {"x", " <", " "};
  for (size_t i = 0; i < sizeof pieces / sizeof *pieces; i++)
  {
    json_puts(&s.text, pieces[i]);
    answer_advance(&s);
  }
  CHECK(s.sent == strlen("x <"));
  answer_free(&s);
  close(sv[0]);
  close(sv[1]);

  /* 0.31.3: Defense-in-depth marks[] cap guard (synthetic dialect with > DIALECT_REFUSED_MAX refused entries) */
  const char *many_ref[DIALECT_REFUSED_MAX + 6];
  for (int i = 0; i < DIALECT_REFUSED_MAX + 5; i++)
    many_ref[i] = "<|extra|>";
  many_ref[DIALECT_REFUSED_MAX + 5] = NULL;
  Dialect over = *dm;
  over.refused = many_ref;
  s = (Answer){.fd = -1, .stream = false, .d = &over, .phase = PHASE_CONTENT, .begun = true};
  json_puts(&s.text, "hello world");
  answer_advance(&s);
  CHECK(s.mc.nm <= 3 + DIALECT_REFUSED_MAX);
  answer_free(&s);

  /* 0.32.0: a cut whose last bytes only begin an m5 block header ("[", "[THI") flushes them as text, as m5chat_loose
     reads them; a whole [TOOL_CALLS] / </s> header still ends the stream */
  const Dialect *dm5 = dialect_of("mistral5", "tekken-num3", NULL);
  CHECK(dm5 != NULL);
  static const struct
  {
    const char *text;
    size_t sent;
  } cut[] = {{"[", 1}, {"[THI", 4}, {"[TOOL_CA", 8}, {"[THINK]r[/THINK][", 17}, {"[TOOL_CALLS]f", 0}};
  for (size_t i = 0; i < sizeof cut / sizeof *cut; i++)
  {
    s = (Answer){.fd = -1, .stream = false, .d = dm5, .phase = PHASE_CONTENT, .boundary = true};
    json_puts(&s.text, cut[i].text);
    answer_advance(&s);
    answer_flush(&s);
    if (s.sent != cut[i].sent)
      fprintf(stderr, "m5 cut %zu (%s): sent %zu, want %zu\n", i, cut[i].text, s.sent, cut[i].sent);
    CHECK(s.sent == cut[i].sent);
    answer_free(&s);
  }

  /* 0.34.2 Q3+Q5+Q8b: mistral5 preserves thinking, streaming truncation never leaks [TOOL_CALLS] tail after content,
     and banned tokens ([THINK] second block, [TOOL_CALLS] in [THINK], [ARGS], [CALL_ID]) stop before streaming */
  CHECK(dm5->preserves == true);
  static const struct
  {
    const char *text;
    size_t want_sent;
  } m5_trunc[] = {
      {"hello [TOOL_CALLS]fn[ARGS]{\"x\": 1", 6},
      {"[THINK]plan[/THINK]hello [TOOL_CALLS]fn[ARGS]{\"x\": 1", 25},
      {"[THINK]plan[/THINK][TOOL_CALLS]fn[ARGS]{\"x\": 1", 19},
  };
  for (size_t i = 0; i < sizeof m5_trunc / sizeof *m5_trunc; i++)
  {
    s = (Answer){.fd = -1, .stream = false, .d = dm5, .phase = PHASE_CONTENT, .boundary = true};
    json_puts(&s.text, m5_trunc[i].text);
    answer_advance(&s);
    answer_flush(&s);
    if (s.sent != m5_trunc[i].want_sent)
      fprintf(stderr, "m5 trunc %zu (%s): sent %zu, want %zu\n", i, m5_trunc[i].text, s.sent, m5_trunc[i].want_sent);
    CHECK(s.sent == m5_trunc[i].want_sent);
    answer_free(&s);
  }
  static const struct
  {
    const char *text;
    size_t want_sent;
  } m5_ban[] = {
      {"[THINK]a[TOOL_CALLS]f[/THINK]b</s>", 8},
      {"[THINK]a[/THINK][THINK]b[/THINK]c</s>", 16},
      {"hello [ARGS]bad</s>", 6},
      {"hello [CALL_ID]bad</s>", 6},
      {"[THINK]a[THINK]b[/THINK]c</s>", 8},
  };
  for (size_t i = 0; i < sizeof m5_ban / sizeof *m5_ban; i++)
  {
    s = (Answer){.fd = -1, .stream = false, .d = dm5, .phase = PHASE_CONTENT, .boundary = true};
    json_puts(&s.text, m5_ban[i].text);
    answer_advance(&s);
    if (s.phase != PHASE_DONE || s.sent != m5_ban[i].want_sent)
      fprintf(stderr, "m5 ban %zu (%s): phase=%d sent=%zu, want DONE/%zu\n", i, m5_ban[i].text, (int)s.phase, s.sent,
              m5_ban[i].want_sent);
    CHECK(s.phase == PHASE_DONE && s.sent == m5_ban[i].want_sent);
    answer_free(&s);
  }

  printf("  A10+0.31.3 answer_advance linear (%lld ms), held prefix, COW shape & marks[] cap guard ok\n", (long long)dt);
}

/* 0.31.3: constant-time auth_ok & cli_parse argv --api-key scrubbing */
static void test_0313_auth_and_argv_scrub(void)
{
  Api a = {0};
  Http h = {0};
  CHECK(server_auth_ok(&a, &h)); /* empty key = disabled */
  snprintf(a.api_key, sizeof a.api_key, "s3cr3t-token-value");
  CHECK(!server_auth_ok(&a, &h));
  snprintf(h.auth, sizeof h.auth, "Bearer s3cr3t");
  CHECK(!server_auth_ok(&a, &h)); /* shorter */
  snprintf(h.auth, sizeof h.auth, "Bearer s3cr3t-token-value-extra");
  CHECK(!server_auth_ok(&a, &h)); /* longer */
  snprintf(h.auth, sizeof h.auth, "Basic s3cr3t-token-value");
  CHECK(!server_auth_ok(&a, &h));
  snprintf(h.auth, sizeof h.auth, "bearer s3cr3t-token-value");
  CHECK(server_auth_ok(&a, &h));

  /* argv scrubbing for both "--api-key VAL" and "--api-key=VAL" */
  char arg0[] = "osmos-api", arg1[] = "--api-key", arg2[] = "top-secret-1", arg3[] = "--api-key=top-secret-2";
  char *argv[] = {arg0, arg1, arg2, arg3, NULL};
  ApiCli cli;
  CHECK(cli_parse(4, argv, &cli));
  CHECK(cli.has_api_key && !strcmp(cli.api_key, "top-secret-2"));
  CHECK(arg2[0] == '\0');            /* first key scrubbed */
  CHECK(!strcmp(arg3, "--api-key=")); /* second key value scrubbed */
  printf("  0.31.3 constant-time auth_ok & argv --api-key scrubbing ok\n");
}

/* 0.31.3: pre-routing method/route refusal BEFORE http_read_body (no 100 Continue, no 128 MiB body reads) */
static void run_route_probe_opt(Api *a, const char *req, bool close_wr, char *resp, size_t resp_cap)
{
  int sv[2];
  CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);
  const size_t n = strlen(req);
  CHECK(send(sv[1], req, n, 0) == (ssize_t)n);
  if (close_wr)
    shutdown(sv[1], SHUT_WR);
  /* when !close_wr, do NOT close sv[1] yet so if server tried to read a 10MB body it would stall/send 100 Continue */
  Http h = {.fd = sv[0], .body_max = API_BODY_MAX};
  server_handle_conn(a, &h);
  free(h.body);
  shutdown(sv[0], SHUT_WR);
  size_t got = 0;
  for (;;)
  {
    const ssize_t k = recv(sv[1], resp + got, resp_cap - 1 - got, 0);
    if (k <= 0)
      break;
    got += (size_t)k;
    if (got + 1 >= resp_cap)
      break;
  }
  resp[got] = 0;
  close(sv[0]);
  close(sv[1]);
}

static void run_route_probe(Api *a, const char *req, char *resp, size_t resp_cap)
{
  run_route_probe_opt(a, req, false, resp, resp_cap);
}

static void run_route_probe_eof(Api *a, const char *req, char *resp, size_t resp_cap)
{
  run_route_probe_opt(a, req, true, resp, resp_cap);
}

static void test_0313_preroute_and_dead_engine(void)
{
  Api a = {0};
  a.loopback = true, a.port_bound = 8091;
  snprintf(a.host_bound, sizeof a.host_bound, "127.0.0.1");
  pthread_mutex_init(&a.engine.mu, NULL);
  pthread_mutex_init(&a.engine.wmu, NULL);
  a.engine.in_fd = a.engine.out_fd = -1;
  a.engine.dead = true; /* dead engine! */

  char resp[2048];
  /* 1. Unknown route with Expect: 100-continue and huge Content-Length -> immediate 404, NO 100 Continue */
  run_route_probe(&a,
                  "POST /nope HTTP/1.1\r\nHost: localhost:8091\r\nContent-Length: 10000000\r\n"
                  "Expect: 100-continue\r\n\r\n",
                  resp, sizeof resp);
  CHECK(strstr(resp, "404 Not Found") != NULL);
  CHECK(strstr(resp, "100 Continue") == NULL);

  /* 2. Wrong method on /v1/chat/completions with Expect: 100-continue -> immediate 405, NO 100 Continue */
  run_route_probe(&a,
                  "PUT /v1/chat/completions HTTP/1.1\r\nHost: localhost:8091\r\nContent-Length: 10000000\r\n"
                  "Expect: 100-continue\r\n\r\n",
                  resp, sizeof resp);
  CHECK(strstr(resp, "405 Method Not Allowed") != NULL);
  CHECK(strstr(resp, "Allow: POST") != NULL);
  CHECK(strstr(resp, "100 Continue") == NULL);

  /* 3. GET /v1/models with non-zero Content-Length -> immediate 400 without reading body */
  run_route_probe(&a, "GET /v1/models HTTP/1.1\r\nHost: localhost:8091\r\nContent-Length: 1000000\r\n\r\n", resp,
                  sizeof resp);
  CHECK(strstr(resp, "400 Bad Request") != NULL);

  /* 4. Dead engine on /v1/chat/completions -> HTTP 500 (NOT 503 loading!) */
  /* Build a tiny valid request? Need a dialect + tok for prompt_build, tested below with synthetic GGUF */
  engine_destroy(&a.engine);
  printf("  0.31.3 pre-route 404/405/400 rejection without 100-Continue or body alloc ok\n");
}

/* Minimal synthetic GGUF writer for hermetic tokenizer + prompt/defuse/mark/dead-engine C tests */
static void put_u32(FILE *f, uint32_t v) { CHECK(fwrite(&v, 4, 1, f) == 1); }
static void put_u64(FILE *f, uint64_t v) { CHECK(fwrite(&v, 8, 1, f) == 1); }
static void put_str(FILE *f, const char *s)
{
  const uint64_t n = strlen(s);
  put_u64(f, n);
  if (n)
    CHECK(fwrite(s, 1, (size_t)n, f) == n);
}

static Tokenizer *make_synth_ds_tokenizer(void)
{
  char path[] = "/tmp/osmos-api-tok-XXXXXX";
  const int fd = mkstemp(path);
  CHECK(fd >= 0);
  FILE *f = fdopen(fd, "wb");
  CHECK(f != NULL);
  /* 256 byte-level GPT-2 tokens + DS4 special tokens */
  static const char *const kSpecs[] = {
      "<｜begin▁of▁sentence｜>", "<｜end▁of▁sentence｜>", "<｜User｜>",   "<｜Assistant｜>",
      "<think>",                  "</think>",                "<｜DSML｜ calls>", "</｜DSML｜ calls>",
  };
  const int n_spec = (int)(sizeof kSpecs / sizeof *kSpecs);
  const int n_tok = 257 + n_spec;
  /* GPT-2 byte-to-unicode mapping (same as src/text/bpe.c) */
  char byte_tok[256][4];
  int next_cp = 256;
  for (int b = 0; b < 256; b++)
  {
    const bool direct = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
    const int cp = direct ? b : next_cp++;
    if (cp < 0x80)
      byte_tok[b][0] = (char)cp, byte_tok[b][1] = 0;
    else
      byte_tok[b][0] = (char)(0xC0 | (cp >> 6)), byte_tok[b][1] = (char)(0x80 | (cp & 0x3F)), byte_tok[b][2] = 0;
  }
  CHECK(fwrite("GGUF", 1, 4, f) == 4);
  put_u32(f, 3); /* version */
  put_u64(f, 0); /* n_tensors */
  put_u64(f, 6); /* n_kv */
  /* 1. general.architecture */
  put_str(f, "general.architecture"), put_u32(f, 8), put_str(f, "deepseek41");
  /* 2. tokenizer.ggml.model */
  put_str(f, "tokenizer.ggml.model"), put_u32(f, 8), put_str(f, "gpt2");
  /* 3. tokenizer.ggml.pre */
  put_str(f, "tokenizer.ggml.pre"), put_u32(f, 8), put_str(f, "deepseek-v3");
  /* 4. tokenizer.ggml.tokens */
  put_str(f, "tokenizer.ggml.tokens"), put_u32(f, 9), put_u32(f, 8), put_u64(f, (uint64_t)n_tok);
  for (int b = 0; b < 256; b++)
    put_str(f, byte_tok[b]);
  put_str(f, "ab");
  for (int s = 0; s < n_spec; s++)
    put_str(f, kSpecs[s]);
  /* 5. tokenizer.ggml.token_type */
  put_str(f, "tokenizer.ggml.token_type"), put_u32(f, 9), put_u32(f, 5), put_u64(f, (uint64_t)n_tok);
  for (int b = 0; b < 257; b++)
    put_u32(f, 1); /* NORMAL */
  for (int s = 0; s < n_spec; s++)
    put_u32(f, 3); /* CONTROL */
  /* 6. tokenizer.ggml.merges (at least 1 merge required) */
  put_str(f, "tokenizer.ggml.merges"), put_u32(f, 9), put_u32(f, 8), put_u64(f, 1);
  put_str(f, "a b");
  fclose(f);

  char err[OSMOS_ERR] = "";
  Gguf *g = gguf_header(path, err);
  unlink(path);
  CHECK(g != NULL);
  Tokenizer *t = tokenizer_create(g, err);
  gguf_destroy(g);
  CHECK(t != NULL);
  return t;
}

/* 0.31.3: shared defuse budget, SeamWin multi-part, fast prompt_build mark == prompt_next_mark, COW shape, dead -> 500 */
static void test_0313_prompt_defuse_mark_and_cow(void)
{
  Tokenizer *tok = make_synth_ds_tokenizer();
  Api a = {0};
  a.tok = tok;
  a.d = dialect_of("deepseek41", NULL, NULL);
  a.body_max = API_BODY_MAX;
  a.tree_max = API_TREE_MAX;
  a.loopback = true, a.port_bound = 8091;
  snprintf(a.host_bound, sizeof a.host_bound, "127.0.0.1");
  pthread_mutex_init(&a.engine.mu, NULL);
  pthread_mutex_init(&a.engine.wmu, NULL);
  a.engine.in_fd = a.engine.out_fd = -1;
  a.engine.dead = true;
  char err[OSMOS_ERR] = "";

  /* 1. Shared defuse() budget: 12 calls of ~8KB tiny-value JSON strings + "<think>" exceed 64KB total budget */
  JsonBuf big_arg = {0};
  json_puts(&big_arg, "{\"x\":\"<think>\",\"a\":[");
  for (int i = 0; i < 120; i++)
    json_puts(&big_arg, i ? ",0" : "0");
  json_puts(&big_arg, "]}");
  JsonBuf req_b = {0};
  json_puts(&req_b, "{\"messages\":[{\"role\":\"user\",\"content\":\"go\"},{\"role\":\"assistant\",\"content\":\"\",\"tool_calls\":[");
  for (int c = 0; c < 12; c++)
  {
    char head[128];
    snprintf(head, sizeof head, "%s{\"id\":\"c%d\",\"type\":\"function\",\"function\":{\"name\":\"f\",\"arguments\":",
             c ? "," : "", c);
    json_puts(&req_b, head);
    json_dump_string(&req_b, big_arg.p, big_arg.n);
    json_puts(&req_b, "}}");
  }
  json_puts(&req_b, "]}]}");
  free(big_arg.p);
  Json *jb = json_parse(req_b.p, req_b.n, err);
  free(req_b.p);
  CHECK(jb != NULL);
  Request rq;
  CHECK(request_read_with(jb, a.d, false, false, false, 0.0, 1.0, 0, 0.0, 64u << 10, NULL, NULL, &rq, err));
  json_free(jb);
  size_t pn = 0;
  bool oom = false;
  int32_t *ids = prompt_ids(&a, &rq, &pn, &oom, err);
  CHECK(ids == NULL && !oom && strstr(err, "memory budget") != NULL);
  request_free(&rq);

  /* 2. SeamWin: normal multi-part array does NOT trigger defuse; split special token across 1200B seam DOES */
  const char *benign_mp = "[{\"role\":\"user\",\"content\":[{\"type\":\"text\",\"text\":\"hello \"},{\"type\":\"text\",\"text\":\"world\"}]}]";
  Json *bm = json_parse(benign_mp, strlen(benign_mp), err);
  CHECK(bm != NULL && !prompt_needs_defuse(bm, tok, false, false));
  json_free(bm);

  JsonBuf split_mp = {0};
  json_puts(&split_mp, "[{\"role\":\"user\",\"content\":[{\"type\":\"text\",\"text\":\"");
  for (int i = 0; i < 1200; i++)
    json_put(&split_mp, "a", 1);
  json_puts(&split_mp, "<th\"},{\"type\":\"text\",\"text\":\"ink>\"}]}]");
  Json *sm = json_parse(split_mp.p, split_mp.n, err);
  free(split_mp.p);
  CHECK(sm != NULL && prompt_needs_defuse(sm, tok, false, false));
  json_free(sm);

  /* a window filled to the byte, then a short leaf that overflows it, then the rest: "<th" + "i" + "nk>" still seen */
  const size_t win = 2u * TOKENIZER_PIECE_MAX, head = strlen("<th");
  JsonBuf split3 = {0};
  json_puts(&split3, "[{\"role\":\"user\",\"content\":[{\"type\":\"text\",\"text\":\"");
  for (size_t i = 0; i < win - head; i++)
    json_put(&split3, "a", 1);
  json_puts(&split3, "<th\"},{\"type\":\"text\",\"text\":\"i\"},{\"type\":\"text\",\"text\":\"nk>\"}]}]");
  Json *s3 = json_parse(split3.p, split3.n, err);
  free(split3.p);
  CHECK(s3 != NULL && prompt_needs_defuse(s3, tok, false, false));
  json_free(s3);

  /* 3. Fast byte-diff prompt_build mark == naive full-retokenize prompt_next_mark on >2.5KB conversation */
  JsonBuf conv = {0};
  json_puts(&conv, "{\"messages\":[{\"role\":\"user\",\"content\":\"");
  for (int i = 0; i < 2000; i++)
    json_put(&conv, "x", 1);
  json_puts(&conv, "\"},{\"role\":\"assistant\",\"reasoning_content\":\"deep thought here\",\"content\":\"ans1\"},"
                   "{\"role\":\"user\",\"content\":\"follow up\"},"
                   "{\"role\":\"assistant\",\"reasoning_content\":\"more thought\",\"content\":\"ans2\"}]}");
  jb = json_parse(conv.p, conv.n, err);
  free(conv.p);
  CHECK(jb != NULL);
  CHECK(request_read(jb, a.d, false, false, 0.0, 1.0, 0, NULL, &rq, err));
  json_free(jb);
  unsigned fast_mark = 0;
  ids = prompt_build(&a, &rq, &pn, &fast_mark, &oom, err);
  CHECK(ids != NULL && pn > 2000);
  const unsigned naive_mark = prompt_next_mark(&a, &rq, ids, pn);
  CHECK(fast_mark > 0 && fast_mark == naive_mark);
  free(ids);
  request_free(&rq);

  /* 4. Lazy COW s->shape in answer_take + tok_lens recording */
  Answer ans = {.d = a.d, .phase = PHASE_CONTENT};
  const int32_t hi_id = tokenizer_find(tok, "a");
  CHECK(hi_id >= 0);
  CHECK(answer_take(&ans, tok, hi_id));
  CHECK(ans.shape.p == NULL && ans.tok_n == 1 && ans.tok_lens[0] == 1);
  const char *forged = "<think>";
  for (size_t i = 0; forged[i]; i++)
  {
    char one[2] = {forged[i], 0};
    const int32_t cid = tokenizer_find(tok, one);
    CHECK(cid >= 0 && answer_take(&ans, tok, cid));
  }
  CHECK(ans.shape.p != NULL && ans.shape.n == ans.text.n);
  CHECK(memcmp(ans.shape.p + 1, "<think>", 7) != 0); /* defused in shape */
  /* 5. min_p and mistral5 dialect request validation */
  {
    const Dialect *dm5 = dialect_of("mistral5", "tekken-num3", NULL);
    CHECK(dm5 != NULL && !strcmp(dm5->arch, "mistral5") && !strcmp(dm5->eos, "</s>") && dm5->header != NULL);
    const char *m5_ok = "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"reasoning_effort\":\"max\","
                        "\"temperature\":1.0,\"top_p\":1.0,\"min_p\":0.005}";
    Json *jm = json_parse(m5_ok, strlen(m5_ok), err);
    Request rm;
    CHECK(jm && request_read_with(jm, dm5, false, false, false, 1.0, 1.0, 0, 0.02, API_TREE_MAX, NULL, NULL, &rm, err));
    CHECK(!strcmp(rm.level, "max") && rm.min_p > 0.0049 && rm.min_p < 0.0051 && rm.mode == CHAT_THINKING);
    request_free(&rm), json_free(jm);

    const char *m5_def = "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}";
    jm = json_parse(m5_def, strlen(m5_def), err);
    CHECK(jm && request_read_with(jm, dm5, false, false, false, 1.0, 1.0, 0, 0.005, API_TREE_MAX, NULL, NULL, &rm, err));
    CHECK(rm.min_p > 0.0049 && rm.min_p < 0.0051);
    request_free(&rm), json_free(jm);

    const char *m5_bad_minp = "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"min_p\":1.5}";
    jm = json_parse(m5_bad_minp, strlen(m5_bad_minp), err);
    CHECK(jm && !request_read(jm, dm5, false, false, 1.0, 1.0, 0, NULL, &rm, err));
    json_free(jm);

    /* OpenAI's words map as Qwen4's do: medium (a client's default) -> high, minimal -> low; others refused */
    static const char *const m5_map[][2] = {{"medium", "high"}, {"minimal", "low"}, {"low", "low"}, {"high", "high"}};
    for (size_t k = 0; k < sizeof m5_map / sizeof *m5_map; k++)
    {
      char body[160];
      snprintf(body, sizeof body, "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"reasoning_effort\":\"%s\"}",
               m5_map[k][0]);
      jm = json_parse(body, strlen(body), err);
      CHECK(jm && request_read(jm, dm5, false, false, 1.0, 1.0, 0, NULL, &rm, err));
      CHECK(!strcmp(rm.level, m5_map[k][1]) && rm.mode == CHAT_THINKING);
      request_free(&rm), json_free(jm);
    }
    const char *m5_bad_eff = "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"reasoning_effort\":\"xhigh\"}";
    jm = json_parse(m5_bad_eff, strlen(m5_bad_eff), err);
    CHECK(jm && !request_read(jm, dm5, false, false, 1.0, 1.0, 0, NULL, &rm, err));
    json_free(jm);

    const char *m5_conflict = "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"reasoning_effort\":\"none\","
                              "\"chat_template_kwargs\":{\"enable_thinking\":true}}";
    jm = json_parse(m5_conflict, strlen(m5_conflict), err);
    CHECK(jm && !request_read(jm, dm5, false, false, 1.0, 1.0, 0, NULL, &rm, err));
    json_free(jm);
  }
  /* 6. muse-glimmer ATEM Harmony dialect request/render/parse validation */
  {
    const Dialect *dmg = dialect_of("muse-glimmer", "llama-bpe", NULL);
    CHECK(dmg != NULL && !strcmp(dmg->arch, "muse-glimmer") && !strcmp(dmg->eos, "<|eot|>") &&
          dmg->header != NULL && dmg->block_end != NULL && dmg->has_format &&
          dmg->image_pad && !strcmp(dmg->image_pad, "<|patch|>"));
    const char *mg_ok =
        "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"reasoning_effort\":\"medium\","
        "\"response_format\":{\"type\":\"json_schema\",\"json_schema\":{\"name\":\"r\","
        "\"schema\":{\"type\":\"object\",\"properties\":{\"a\":{\"type\":\"integer\"}}}}}}";
    Json *jm = json_parse(mg_ok, strlen(mg_ok), err);
    Request rm;
    CHECK(jm && request_read(jm, dmg, false, false, 1.0, 1.0, 0, NULL, &rm, err));
    CHECK(!strcmp(rm.level, "medium") && rm.response_format != NULL);
    JsonBuf prompt = {0};
    CHECK(dmg->render(dmg, &rm, &prompt, err));
    CHECK(strstr(prompt.p, "Reasoning strength: 32.") != NULL);
    CHECK(strstr(prompt.p, "adhere to the following json schema:") != NULL);
    free(prompt.p);
    const char *comp = " to=self<|message|>Plan.<|eom|><|start|>assistant to=user<|message|>{\"a\":1}<|eot|>";
    JsonBuf parsed = {0};
    CHECK(dmg->parse(dmg, &rm, comp, comp, strlen(comp), &parsed, err));
    CHECK(strstr(parsed.p, "\"reasoning_content\": \"Plan.\"") != NULL &&
          strstr(parsed.p, "\"content\": \"{\\\"a\\\":1}\"") != NULL);
    free(parsed.p), request_free(&rm), json_free(jm);

    const char *mg_bad_eff = "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"reasoning_effort\":\"none\"}";
    jm = json_parse(mg_bad_eff, strlen(mg_bad_eff), err);
    CHECK(jm && !request_read(jm, dmg, false, false, 1.0, 1.0, 0, NULL, &rm, err));
    json_free(jm);
    const char *mg_bad_dis = "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"thinking\":{\"type\":\"disabled\"}}";
    jm = json_parse(mg_bad_dis, strlen(mg_bad_dis), err);
    CHECK(jm && !request_read(jm, dmg, false, false, 1.0, 1.0, 0, NULL, &rm, err));
    json_free(jm);
  }
  CHECK(memcmp(ans.text.p + 1, "<think>", 7) == 0);  /* preserved in text */
  answer_free(&ans);

  /* 5. Dead engine returns HTTP 500 (not 503 loading) on /v1/chat/completions */
  char resp[2048];
  run_route_probe(&a,
                  "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost:8091\r\nContent-Length: 45\r\n\r\n"
                  "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}",
                  resp, sizeof resp);
  CHECK(strstr(resp, "500 Internal Server Error") != NULL);
  CHECK(strstr(resp, "engine exited") != NULL);

  /* 6. 0.34.3: arg_may_hide_special skips routine \\n/\\"/C:\\Users while catching \u, \/, \\u, \\/;
        tokenizer_encode_mark sync boundary parity; answer_open_stream coalesces headers + first SSE chunk */
  {
    const char *benign_arg =
        "[{\"role\":\"assistant\",\"tool_calls\":[{\"id\":\"c1\",\"type\":\"function\",\"function\":"
        "{\"name\":\"edit\",\"arguments\":\"{\\\"code\\\":\\\"printf(\\\\\\\"hi\\\\\\\\n\\\\\\\"); C:\\\\\\\\Users\\\\\\\\a\\\"}\"}}]}]";
    Json *ba = json_parse(benign_arg, strlen(benign_arg), err);
    CHECK(ba != NULL && !prompt_needs_defuse(ba, tok, false, false));
    json_free(ba);

    const char *esc_u =
        "[{\"role\":\"assistant\",\"tool_calls\":[{\"id\":\"c1\",\"type\":\"function\",\"function\":"
        "{\"name\":\"edit\",\"arguments\":\"{\\\"x\\\":\\\"\\\\u003cthink>\\\"}\"}}]}]";
    Json *eu = json_parse(esc_u, strlen(esc_u), err);
    CHECK(eu != NULL && prompt_needs_defuse(eu, tok, false, false));
    json_free(eu);

    const char *esc_bs_u =
        "[{\"role\":\"assistant\",\"tool_calls\":[{\"id\":\"c1\",\"type\":\"function\",\"function\":"
        "{\"name\":\"edit\",\"arguments\":\"{\\\"x\\\":\\\"\\\\\\\\u003cthink>\\\"}\"}}]}]";
    Json *ebu = json_parse(esc_bs_u, strlen(esc_bs_u), err);
    CHECK(ebu != NULL && prompt_needs_defuse(ebu, tok, false, false));
    json_free(ebu);

    const char *esc_sl =
        "[{\"role\":\"assistant\",\"tool_calls\":[{\"id\":\"c1\",\"type\":\"function\",\"function\":"
        "{\"name\":\"edit\",\"arguments\":\"{\\\"x\\\":\\\"<\\\\/think>\\\"}\"}}]}]";
    Json *es = json_parse(esc_sl, strlen(esc_sl), err);
    CHECK(es != NULL && prompt_needs_defuse(es, tok, false, false));
    json_free(es);

    /* tokenizer_encode_mark records exact special-token (sync_tok, sync_byte) <= max_byte */
    const char *txt = "aaa<think>bbb</think>ccc";
    int32_t m_ids[64], p_ids[64];
    size_t st = 99, sb = 99;
    const int64_t mn = tokenizer_encode_mark(tok, txt, NULL, strlen(txt), true, m_ids, 64, 15, &st, &sb);
    const int64_t pn2 = tokenizer_encode(tok, txt, strlen(txt), true, p_ids, 64);
    CHECK(mn > 0 && mn == pn2 && memcmp(m_ids, p_ids, (size_t)mn * sizeof *m_ids) == 0);
    CHECK(sb == 10 && st == 4); /* "aaa"(3) + "<think>"(1) ends at byte 10 <= 15 */

    /* answer_open_stream coalesces HTTP 200 SSE headers and initial assistant role chunk */
    int sp[2];
    CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sp) == 0);
    Http hh = {.fd = sp[0]};
    Answer sa = {.fd = sp[0], .http = &hh, .stream = true, .model = "test-model", .d = a.d, .created = 1};
    snprintf(sa.id, sizeof sa.id, "chatcmpl-test-1");
    CHECK(answer_open_stream(&sa, "X-Test: 1\r\n") && sa.wrote_any && !sa.gone);
    close(sp[0]);
    char sbuf[1024] = {0};
    const ssize_t sr = recv(sp[1], sbuf, sizeof sbuf - 1, 0);
    close(sp[1]);
    CHECK(sr > 0 && strstr(sbuf, "HTTP/1.1 200 OK\r\n") != NULL && strstr(sbuf, "X-Test: 1\r\n") != NULL &&
          strstr(sbuf, "\"role\": \"assistant\"") != NULL);
    answer_free(&sa);
  }

  engine_destroy(&a.engine);
  tokenizer_destroy(tok);
  printf("  0.31.3 shared defuse budget, SeamWin, fast mark parity, COW shape & dead->500 ok\n");
}

/* 0.31.3: wedged engine pipe + engine_quit no deadlock (ASan + TSan) & engine_mark_error reclassification */
typedef struct GenThreadArg
{
  Engine *e;
  Run *r;
  int32_t *ids;
  size_t n;
} GenThreadArg;

static void *gen_writer_thread(void *arg)
{
  GenThreadArg *g = arg;
  engine_gen(g->e, g->r, g->ids, g->n, 10, 0, false, NULL, NULL, NULL, 0);
  return NULL;
}

static void test_0313_engine_wedged_quit_and_metrics(void)
{
  Engine e;
  char err[OSMOS_ERR] = "";
  /* Child prints READY 4096 and sleeps without reading stdin (simulates wedged osmos-serve) */
  char *argv[] = {"/bin/sh", "-c", "printf 'READY 4096\\n'; exec sleep 30", NULL};
  CHECK(engine_start(&e, argv, false, -1, err));
  for (int i = 0; i < 200 && !engine_ready(&e, NULL); i++)
    usleep(10 * 1000);
  CHECK(engine_ready(&e, NULL));

  Run *r = engine_open(&e, err);
  CHECK(r != NULL);
  /* 300k tokens -> ~2.1 MB GEN line, exceeds 1 MB pipe buffer so engine_gen blocks in engine_send_msg */
  const size_t ntok = 300000;
  int32_t *ids = malloc(ntok * sizeof *ids);
  CHECK(ids != NULL);
  for (size_t i = 0; i < ntok; i++)
    ids[i] = 123456;
  GenThreadArg ga = {&e, r, ids, ntok};
  pthread_t wt;
  CHECK(pthread_create(&wt, NULL, gen_writer_thread, &ga) == 0);
  usleep(80 * 1000); /* let writer fill pipe and block under wmu */

  /* Forced quit (wait_s=0) must NOT deadlock behind wmu; must finish promptly */
  const _Atomic int stops = 2;
  const int64_t t0 = api_now_ms();
  const bool clean = engine_quit(&e, 0, &stops);
  const int64_t dt = api_now_ms() - t0;
  CHECK(!clean);
  CHECK(dt < 2000);
  pthread_join(wt, NULL);
  free(ids);

  /* Also verify engine_mark_error reclassifies stop/cancel -> error accurately */
  EngineSnapshot snap;
  engine_snapshot(&e, &snap);
  CHECK(snap.dead);
  engine_mark_error(&e, r);
  engine_snapshot(&e, &snap);
  CHECK(snap.metrics.requests[METRIC_ERROR] >= 1);
  engine_release(&e, r);
  engine_destroy(&e);
  printf("  0.31.3 wedged engine pipe + forced engine_quit no deadlock (%lld ms) ok\n", (long long)dt);
}

/* 0.31.3: joinable server_run shutdown with active stalled client socket (ASan + TSan clean, zero UAF) */
typedef struct ServerThreadArg
{
  Api *a;
  int lfd;
  int rc;
} ServerThreadArg;

static void *server_thread_fn(void *arg)
{
  ServerThreadArg *s = arg;
  s->rc = server_run(s->a, s->lfd);
  return NULL;
}

static void test_0313_server_joinable_shutdown(void)
{
  Api a;
  memset(&a, 0, sizeof a);
  a.body_max = API_BODY_MAX, a.tree_max = API_TREE_MAX, a.max_conns = 8;
  a.wake_rfd = a.wake_wfd = -1;
  pthread_mutex_init(&a.seen_mu, NULL);
  pthread_mutex_init(&a.ignore_log.mu, NULL);
  pthread_mutex_init(&a.conn_mu, NULL);
  api_cond_init_monotonic(&a.conn_cv);
  int wp[2];
  CHECK(pipe2(wp, O_NONBLOCK | O_CLOEXEC) == 0);
  a.wake_rfd = wp[0], a.wake_wfd = wp[1];

  char err[OSMOS_ERR] = "";
  const int lfd = server_listen("127.0.0.1", 0, 8, &a.port_bound, &a.loopback, a.host_bound, err);
  CHECK(lfd >= 0 && a.port_bound > 0);

  /* Fake engine prints READY, waits 0.25s, then exits to trigger server_run shutdown while a client is active */
  char *argv[] = {"/bin/sh", "-c", "printf 'READY 4096\\n'; sleep 0.25", NULL};
  CHECK(engine_start(&a.engine, argv, false, a.wake_wfd, err));
  for (int i = 0; i < 200 && !engine_ready(&a.engine, NULL); i++)
    usleep(10 * 1000);
  CHECK(engine_ready(&a.engine, NULL));

  ServerThreadArg sa = {&a, lfd, 0};
  pthread_t st;
  CHECK(pthread_create(&st, NULL, server_thread_fn, &sa) == 0);

  /* Connect a client that sends partial headers and stalls — worker will be active when engine dies */
  const int cfd = socket(AF_INET, SOCK_STREAM, 0);
  CHECK(cfd >= 0);
  struct sockaddr_in addr = {.sin_family = AF_INET, .sin_port = htons((uint16_t)a.port_bound),
                             .sin_addr.s_addr = htonl(INADDR_LOOPBACK)};
  CHECK(connect(cfd, (struct sockaddr *)&addr, sizeof addr) == 0);
  CHECK(send(cfd, "GET /health HTTP/1.1\r\n", 22, MSG_NOSIGNAL) == 22);

  /* Wait for server_run to see engine death, shutdown active socket, join worker, and exit cleanly */
  pthread_join(st, NULL);
  CHECK(sa.rc == 1);
  CHECK(a.conns == 0);
  close(cfd);

  /* Immediately tear down all Api sync primitives — ASan/TSan would fire immediately if worker were still running! */
  engine_destroy(&a.engine);
  close(a.wake_rfd), close(a.wake_wfd);
  pthread_mutex_destroy(&a.seen_mu);
  pthread_mutex_destroy(&a.ignore_log.mu);
  pthread_mutex_destroy(&a.conn_mu);
  pthread_cond_destroy(&a.conn_cv);
  printf("  0.31.3 joinable server_run shutdown with active stalled client (zero UAF/race) ok\n");
}

/* Minimal synthetic GGUF tokenizer builder with arbitrary arch/pre/control tokens for 0.35.2 hardening tests */
static Tokenizer *make_synth_tokenizer(const char *arch, const char *pre, const char *const *specs, int n_spec)
{
  char path[] = "/tmp/osmos-api-tok-XXXXXX";
  const int fd = mkstemp(path);
  CHECK(fd >= 0);
  FILE *f = fdopen(fd, "wb");
  CHECK(f != NULL);
  const int n_tok = 257 + n_spec;
  char byte_tok[256][4];
  int next_cp = 256;
  for (int b = 0; b < 256; b++)
  {
    const bool direct = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
    const int cp = direct ? b : next_cp++;
    if (cp < 0x80)
      byte_tok[b][0] = (char)cp, byte_tok[b][1] = 0;
    else
      byte_tok[b][0] = (char)(0xC0 | (cp >> 6)), byte_tok[b][1] = (char)(0x80 | (cp & 0x3F)), byte_tok[b][2] = 0;
  }
  CHECK(fwrite("GGUF", 1, 4, f) == 4);
  put_u32(f, 3);
  put_u64(f, 0);
  put_u64(f, 6);
  put_str(f, "general.architecture"), put_u32(f, 8), put_str(f, arch);
  put_str(f, "tokenizer.ggml.model"), put_u32(f, 8), put_str(f, "gpt2");
  put_str(f, "tokenizer.ggml.pre"), put_u32(f, 8), put_str(f, pre);
  put_str(f, "tokenizer.ggml.tokens"), put_u32(f, 9), put_u32(f, 8), put_u64(f, (uint64_t)n_tok);
  for (int b = 0; b < 256; b++)
    put_str(f, byte_tok[b]);
  put_str(f, "ab");
  for (int s = 0; s < n_spec; s++)
    put_str(f, specs[s]);
  put_str(f, "tokenizer.ggml.token_type"), put_u32(f, 9), put_u32(f, 5), put_u64(f, (uint64_t)n_tok);
  for (int b = 0; b < 257; b++)
    put_u32(f, 1);
  for (int s = 0; s < n_spec; s++)
    put_u32(f, 3);
  put_str(f, "tokenizer.ggml.merges"), put_u32(f, 9), put_u32(f, 8), put_u64(f, 1);
  put_str(f, "a b");
  fclose(f);
  char err[OSMOS_ERR] = "";
  Gguf *g = gguf_header(path, err);
  unlink(path);
  CHECK(g != NULL);
  Tokenizer *t = tokenizer_create(g, err);
  gguf_destroy(g);
  CHECK(t != NULL);
  return t;
}

static size_t read_vmsize_kb(void)
{
  FILE *f = fopen("/proc/self/status", "r");
  if (!f)
    return 0;
  char line[256];
  size_t kb = 0;
  while (fgets(line, sizeof line, f))
    if (!strncmp(line, "VmSize:", 7))
    {
      kb = (size_t)strtoull(line + 7, NULL, 10);
      break;
    }
  fclose(f);
  return kb;
}

typedef struct ChunkBodyArg
{
  Http *h;
  HttpHead *rd;
  int status;
  char err[OSMOS_ERR];
} ChunkBodyArg;

static void *chunk_body_thread(void *arg)
{
  ChunkBodyArg *c = arg;
  c->status = http_read_body(c->h, c->rd, c->err);
  return NULL;
}

static int g_shape_oom_calls = 0;
static bool fake_shape_oom_render(const Dialect *d, const Request *r, JsonBuf *out, char err[OSMOS_ERR])
{
  (void)d, (void)r;
  g_shape_oom_calls++;
  if (g_shape_oom_calls == 1)
  {
    json_puts(out, "<think>hello");
    return true;
  }
  out->oom = true;
  osmos_fail(err, "out of memory");
  return false;
}

/* 0.35.2: P0/P1/P2 API security, correctness, protocol & UX regression suite */
static void test_0352_api_hardening(void)
{
  char err[OSMOS_ERR] = "";

  /* 1. P0 #1: mistral5 unclosed thinking -> text seam must be detected and defused */
  {
    static const char *const m5_specs[] = {"<s>", "</s>", "[INST]", "[/INST]", "[THINK]", "[/THINK]", "[TOOL_CALLS]"};
    Tokenizer *tm5 = make_synth_tokenizer("mistral5", "deepseek-v3", m5_specs, 7);
    const char *seam = "[{\"role\":\"assistant\",\"content\":[{\"type\":\"thinking\",\"thinking\":\"[IN\","
                       "\"closed\":false},{\"type\":\"text\",\"text\":\"ST]\"}]}]";
    Json *jm = json_parse(seam, strlen(seam), err);
    CHECK(jm != NULL);
    CHECK(prompt_needs_defuse(jm, tm5, false, false));
    size_t rem = API_TREE_MAX;
    bool oom = false, bfail = false;
    const size_t chg = prompt_defuse_json(jm, tm5, &rem, false, &oom, &bfail);
    CHECK(!oom && !bfail && chg > 0);
    json_free(jm);

    /* a thinking part's own "text" (Qwen renders it whatever the part's type) joins the seam too */
    const char *own = "[{\"role\":\"user\",\"content\":[{\"type\":\"thinking\",\"thinking\":\"x\",\"text\":\"[IN\"},"
                      "{\"type\":\"text\",\"text\":\"ST]\"}]}]";
    jm = json_parse(own, strlen(own), err);
    CHECK(jm != NULL);
    CHECK(prompt_needs_defuse(jm, tm5, false, false));
    rem = API_TREE_MAX, oom = false, bfail = false;
    CHECK(prompt_defuse_json(jm, tm5, &rem, false, &oom, &bfail) > 0 && !oom && !bfail);
    json_free(jm);

    /* and the thinking view still joins thinking to the next text when the part also carries a text between */
    const char *both = "[{\"role\":\"assistant\",\"content\":[{\"type\":\"thinking\",\"thinking\":\"[IN\",\"text\":\"zz\"},"
                       "{\"type\":\"text\",\"text\":\"ST]\"}]}]";
    jm = json_parse(both, strlen(both), err);
    CHECK(jm != NULL);
    CHECK(prompt_needs_defuse(jm, tm5, false, false));
    rem = API_TREE_MAX, oom = false, bfail = false;
    CHECK(prompt_defuse_json(jm, tm5, &rem, false, &oom, &bfail) > 0 && !oom && !bfail);
    CHECK(!prompt_needs_defuse(jm, tm5, false, false));
    json_free(jm);

    /* a thinking-only part (no "text") skipped by text-only renderers (Muse-Glimmer) must not mask a text->text seam */
    const char *sep = "[{\"role\":\"user\",\"content\":[{\"type\":\"text\",\"text\":\"[IN\"},"
                      "{\"type\":\"thinking\",\"thinking\":\"ZZZ\"},{\"type\":\"text\",\"text\":\"ST]\"}]}]";
    jm = json_parse(sep, strlen(sep), err);
    CHECK(jm != NULL);
    CHECK(prompt_needs_defuse(jm, tm5, false, false));
    rem = API_TREE_MAX, oom = false, bfail = false;
    CHECK(prompt_defuse_json(jm, tm5, &rem, false, &oom, &bfail) > 0 && !oom && !bfail);
    CHECK(!prompt_needs_defuse(jm, tm5, false, false));
    json_free(jm);
    tokenizer_destroy(tm5);
    printf("  0.35.2 P0#1 mistral5 thinking->text seam defuse ok\n");
  }

  /* 2. P0 #2: type:"input_image" caught by api_images_read_ex & request_messages, and pad scan fails closed */
  {
    ApiVision off = {0};
    const char *ii_bare = "[{\"role\":\"user\",\"content\":[{\"type\":\"input_image\"}]}]";
    Json *ms = json_parse(ii_bare, strlen(ii_bare), err);
    CHECK(ms != NULL);
    ApiImages im = {0};
    CHECK(!api_images_read(&off, ms, &im, err));
    json_free(ms);

    const char *ii_null = "[{\"role\":\"user\",\"content\":[{\"type\":\"input_image\",\"image_url\":null}]}]";
    ms = json_parse(ii_null, strlen(ii_null), err);
    CHECK(ms != NULL);
    Json *canon = NULL;
    CHECK(request_messages(ms, API_TREE_MAX, &canon, err));
    const Json *part0 = json_get(canon->item[0], "content")->item[0];
    CHECK(json_get(part0, "image_url") != NULL); /* null media key NOT stripped on input_image */
    CHECK(!api_images_read(&off, canon, &im, err));
    json_free(canon), json_free(ms);

    /* Defense-in-depth: muse-glimmer api_chat rejects input_image with 400 invalid_image */
    static const char *const mg_specs[] = {"<|start|>", "<|message|>", "<|eom|>", "<|eot|>", "<|image_start|>",
                                           "<|patch|>", "<|image_end|>"};
    Tokenizer *tmg = make_synth_tokenizer("muse-glimmer", "deepseek-v3", mg_specs, 7);
    Api a = {0};
    a.tok = tmg;
    a.d = dialect_of("muse-glimmer", "llama-bpe", NULL);
    a.vision.pad = tokenizer_find(tmg, "<|patch|>");
    CHECK(a.vision.pad >= 0);
    a.body_max = API_BODY_MAX, a.tree_max = API_TREE_MAX;
    a.loopback = true, a.port_bound = 8091;
    snprintf(a.host_bound, sizeof a.host_bound, "127.0.0.1");
    pthread_mutex_init(&a.engine.mu, NULL);
    pthread_mutex_init(&a.engine.wmu, NULL);
    a.engine.in_fd = a.engine.out_fd = -1;
    a.engine.ready = true, a.engine.max_ctx = 4096;
    char resp[2048];
    const char *ii_body = "{\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"input_image\"}]}]}";
    char req[512];
    snprintf(req, sizeof req,
             "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost:8091\r\nContent-Length: %zu\r\n\r\n%s",
             strlen(ii_body), ii_body);
    run_route_probe(&a, req, resp, sizeof resp);
    CHECK(strstr(resp, "400 Bad Request") != NULL);
    CHECK(strstr(resp, "invalid_image") != NULL);
    engine_destroy(&a.engine);
    tokenizer_destroy(tmg);
    printf("  0.35.2 P0#2 input_image validation & pad defense-in-depth ok\n");
  }

  /* 3. P0 #3: chunked header claiming 128 MiB with 0 payload bytes must NOT upfront-allocate 128 MiB */
  {
    int sv[2];
    CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);
    const char *raw = "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: chunked\r\n\r\n"
                      "8000000\r\n";
    CHECK(send(sv[1], raw, strlen(raw), 0) == (ssize_t)strlen(raw));
    Http h = {.fd = sv[0], .body_max = API_BODY_MAX_CAP};
    HttpHead rd = {0};
    CHECK(http_read_head(&h, &rd, err) == 0);
    const size_t vm_before = read_vmsize_kb();
    ChunkBodyArg cb = {.h = &h, .rd = &rd};
    pthread_t th;
    CHECK(pthread_create(&th, NULL, chunk_body_thread, &cb) == 0);
    usleep(60 * 1000);
    const size_t vm_during = read_vmsize_kb();
    shutdown(sv[1], SHUT_WR);
    pthread_join(th, NULL);
    close(sv[0]), close(sv[1]);
    free(h.body);
    CHECK(cb.status == 400);
    CHECK(vm_during <= vm_before + (32u << 10)); /* < 32 MiB growth, NOT 128 MiB upfront reservation! */
    printf("  0.35.2 P0#3 chunked incremental allocation (VmSize delta=%zu KiB) ok\n",
           vm_during > vm_before ? vm_during - vm_before : 0u);
  }

  /* 4. P0 #4: malformed IMG line from engine fails closed immediately instead of hanging */
  {
    osmos_clear(err);
    Engine e;
    char *argv[] = {"/bin/sh", "-c",
                    "printf 'READY 4096\\n'; read line; printf 'IMG 1 0123456789abcdef bad\\n'; sleep 3", NULL};
    CHECK(engine_start(&e, argv, false, -1, err));
    for (int i = 0; i < 200 && !engine_ready(&e, NULL); i++)
      usleep(10 * 1000);
    CHECK(engine_ready(&e, NULL));
    Run *r = engine_open(&e, err);
    CHECK(r != NULL);
    unsigned grid[3] = {0};
    bool srv_err = false;
    const int64_t t0 = api_now_ms();
    const bool ok = engine_image(&e, r, 0x0123456789abcdefULL, "/tmp/fake.png", grid, &srv_err, err);
    const int64_t dt = api_now_ms() - t0;
    CHECK(!ok && srv_err && strstr(err, "malformed IMG") != NULL);
    CHECK(dt < 1000);
    engine_release(&e, r);
    (void)engine_quit(&e, 0, NULL);
    engine_destroy(&e);
    printf("  0.35.2 P0#4 malformed IMG fail-closed (%lld ms) ok\n", (long long)dt);
  }

  /* 5. P1 #6: HEAD error responses send Content-Length and 0 body bytes on wire */
  {
    Api a = {0};
    a.loopback = true, a.port_bound = 8091;
    snprintf(a.host_bound, sizeof a.host_bound, "127.0.0.1");
    snprintf(a.model, sizeof a.model, "osmos-test");
    snprintf(a.api_key, sizeof a.api_key, "secret-key");
    pthread_mutex_init(&a.engine.mu, NULL);
    pthread_mutex_init(&a.engine.wmu, NULL);
    a.engine.in_fd = a.engine.out_fd = -1;
    a.engine.ready = true, a.engine.max_ctx = 4096;
    static const struct
    {
      const char *req;
      const char *want;
    } head_cases[] = {
        {"HEAD /v1/models HTTP/1.1\r\nHost: localhost:8091\r\n\r\n", "401 Unauthorized"},
        {"HEAD /v1/models HTTP/1.1\r\nHost: evil.example\r\n\r\n", "403 Forbidden"},
        {"HEAD /v1/models/wrong HTTP/1.1\r\nHost: localhost:8091\r\nAuthorization: Bearer secret-key\r\n\r\n",
         "404 Not Found"},
        {"HEAD /v1/chat/completions HTTP/1.1\r\nHost: localhost:8091\r\nAuthorization: Bearer secret-key\r\n\r\n",
         "405 Method Not Allowed"},
    };
    for (size_t i = 0; i < sizeof head_cases / sizeof *head_cases; i++)
    {
      char resp[2048];
      run_route_probe(&a, head_cases[i].req, resp, sizeof resp);
      CHECK(strstr(resp, head_cases[i].want) != NULL);
      const char *sep = strstr(resp, "\r\n\r\n");
      CHECK(sep != NULL && sep[4] == '\0'); /* 0 body bytes on wire! */
    }
    engine_destroy(&a.engine);
    printf("  0.35.2 P1#6 HEAD 401/403/404/405 zero-body responses ok\n");
  }

  /* 6. P1 #8: OOM during defused shape render sets *oom_out = true */
  {
    osmos_clear(err);
    Tokenizer *tok = make_synth_ds_tokenizer();
    Dialect d = *dialect_of("deepseek41", NULL, NULL);
    d.render = fake_shape_oom_render;
    Api a = {0};
    a.tok = tok, a.d = &d, a.body_max = API_BODY_MAX, a.tree_max = API_TREE_MAX;
    const char *body = "{\"messages\":[{\"role\":\"user\",\"content\":\"say <think> now\"}]}";
    Json *j = json_parse(body, strlen(body), err);
    Request rq;
    CHECK(j && request_read(j, &d, false, false, 0.0, 1.0, 0, NULL, &rq, err));
    json_free(j);
    g_shape_oom_calls = 0;
    size_t pn = 0;
    bool oom = false;
    int32_t *ids = prompt_ids(&a, &rq, &pn, &oom, err);
    CHECK(ids == NULL && oom && strstr(err, "out of memory") != NULL);
    request_free(&rq);
    tokenizer_destroy(tok);
    printf("  0.35.2 P1#8 defused shape render OOM -> HTTP 500 ok\n");
  }

  /* 7. P1 #9: uniform thinking/reasoning_effort conflict enforcement across all dialects + upfront qwen validation */
  {
    DialectStore hy_store;
    const char *hy_tmpl =
        "{%- set HYTK = ':opensource' -%}{%- if reasoning_effort not in ['no_think', 'high', 'max'] -%}{%- endif -%}";
    const Dialect *dhy = dialect_resolve("hy_v4_flash", NULL, hy_tmpl, &hy_store);
    CHECK(dhy != NULL);
    const Dialect *ds[] = {
        dialect_of("deepseek41", NULL, NULL),
        dialect_of("qwen4exp", "qwen2", NULL),
        dialect_of("qwen4exp", "qwen4", NULL),
        dialect_of("inkling2", NULL, NULL),
        dialect_of("lfm3", NULL, NULL),
        dialect_of("minicpm5_moe", NULL, NULL),
        dialect_of("mistral5", "tekken-num3", NULL),
        dialect_of("muse-glimmer", "llama-bpe", NULL),
        dhy,
    };
    const char *c1 = "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"reasoning_effort\":\"none\","
                     "\"chat_template_kwargs\":{\"enable_thinking\":true}}";
    const char *c2 = "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"reasoning_effort\":\"high\","
                     "\"thinking\":{\"type\":\"disabled\"}}";
    for (size_t i = 0; i < sizeof ds / sizeof *ds; i++)
    {
      CHECK(ds[i] != NULL);
      Request r;
      osmos_clear(err);
      Json *j1 = json_parse(c1, strlen(c1), err);
      CHECK(j1 && !request_read(j1, ds[i], false, false, 0.0, 1.0, 0, NULL, &r, err));
      CHECK(strstr(err, "conflict") != NULL);
      json_free(j1);
      osmos_clear(err);
      Json *j2 = json_parse(c2, strlen(c2), err);
      CHECK(j2 && !request_read(j2, ds[i], false, false, 0.0, 1.0, 0, NULL, &r, err));
      CHECK(strstr(err, "conflict") != NULL);
      json_free(j2);
    }
    /* Hy4 no_think conflicts with thinking enabled */
    {
      osmos_clear(err);
      const char *hy_c = "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"reasoning_effort\":\"no_think\","
                         "\"thinking\":{\"type\":\"enabled\"}}";
      Json *jh = json_parse(hy_c, strlen(hy_c), err);
      Request rh;
      CHECK(jh && !request_read(jh, dhy, false, false, 0.0, 1.0, 0, NULL, &rh, err));
      CHECK(strstr(err, "conflict") != NULL);
      json_free(jh);
    }
    /* 0.38.1: Hy4 aliases standard OpenAI efforts (minimal/low/medium/xhigh/max) onto template efforts */
    {
      DialectStore hy41_store;
      const char *hy41_tmpl =
          "{%- set HYTK = ':opensource' -%}{%- if reasoning_effort not in ['no_think', 'high'] -%}{%- endif -%}";
      const Dialect *dhy41 = dialect_resolve("hy_v4_flash", NULL, hy41_tmpl, &hy41_store);
      CHECK(dhy41 != NULL);
      const char *const std_effs[] = {"minimal", "low", "medium", "high", "xhigh", "max"};
      for (size_t k = 0; k < sizeof std_effs / sizeof *std_effs; k++)
      {
        char jb[160];
        snprintf(jb, sizeof jb, "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"reasoning_effort\":\"%s\"}",
                 std_effs[k]);
        Json *j = json_parse(jb, strlen(jb), err);
        Request r41, r40;
        CHECK(j && request_read(j, dhy41, false, false, 0.0, 1.0, 0, NULL, &r41, err));
        CHECK(r41.mode == CHAT_THINKING && !strcmp(r41.level, "high"));
        CHECK(request_read(j, dhy, false, false, 0.0, 1.0, 0, NULL, &r40, err));
        const char *want40 = (!strcmp(std_effs[k], "xhigh") || !strcmp(std_effs[k], "max")) ? "max" : "high";
        CHECK(r40.mode == CHAT_THINKING && !strcmp(r40.level, want40));
        request_free(&r41), request_free(&r40), json_free(j);
      }
      const char *hy_bad = "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"reasoning_effort\":\"bogus\"}";
      Json *jbad = json_parse(hy_bad, strlen(hy_bad), err);
      Request rbad;
      CHECK(jbad && !request_read(jbad, dhy41, false, false, 0.0, 1.0, 0, NULL, &rbad, err));
      json_free(jbad);
    }
    /* Inkling2 numeric 0 conflicts with thinking enabled */
    osmos_clear(err);
    const char *ink_c = "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"reasoning_effort\":0,"
                        "\"thinking\":{\"type\":\"enabled\"}}";
    Json *ji = json_parse(ink_c, strlen(ink_c), err);
    Request ri;
    CHECK(ji && !request_read(ji, ds[3], false, false, 0.0, 1.0, 0, NULL, &ri, err));
    CHECK(strstr(err, "conflict") != NULL);
    json_free(ji);
    /* Qwen3.8 & Qwen4 validate invalid effort upfront in request_read */
    const char *qbad = "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"reasoning_effort\":\"max\"}";
    for (int qi = 1; qi <= 2; qi++)
    {
      osmos_clear(err);
      Json *jq = json_parse(qbad, strlen(qbad), err);
      Request rq;
      CHECK(jq && !request_read(jq, ds[qi], false, false, 0.0, 1.0, 0, NULL, &rq, err));
      CHECK(strstr(err, "reasoning effort") != NULL);
      json_free(jq);
    }
    printf("  0.35.2 P1#9 uniform thinking/reasoning_effort conflict enforcement ok\n");
  }

  /* 8. P1 #10: engine "wait queue full" maps to HTTP 503 + Retry-After */
  {
    Tokenizer *tok = make_synth_ds_tokenizer();
    Api a = {0};
    a.tok = tok, a.d = dialect_of("deepseek41", NULL, NULL);
    a.body_max = API_BODY_MAX, a.tree_max = API_TREE_MAX;
    a.loopback = true, a.port_bound = 8091;
    snprintf(a.host_bound, sizeof a.host_bound, "127.0.0.1");
    pthread_mutex_init(&a.seen_mu, NULL);
    pthread_mutex_init(&a.ignore_log.mu, NULL);
    pthread_mutex_init(&a.conn_mu, NULL);
    char *argv[] = {"/bin/sh", "-c", "printf 'READY 4096\\n'; read line; printf 'ERR 1 wait queue full\\n'; sleep 1",
                    NULL};
    CHECK(engine_start(&a.engine, argv, false, -1, err));
    for (int i = 0; i < 200 && !engine_ready(&a.engine, NULL); i++)
      usleep(10 * 1000);
    CHECK(engine_ready(&a.engine, NULL));
    char resp[2048];
    run_route_probe(&a,
                    "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost:8091\r\nContent-Length: 45\r\n\r\n"
                    "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}",
                    resp, sizeof resp);
    CHECK(strstr(resp, "503 Service Unavailable") != NULL);
    CHECK(strstr(resp, "Retry-After:") != NULL);
    (void)engine_quit(&a.engine, 0, NULL);
    engine_destroy(&a.engine);
    pthread_mutex_destroy(&a.seen_mu);
    pthread_mutex_destroy(&a.ignore_log.mu);
    pthread_mutex_destroy(&a.conn_mu);
    tokenizer_destroy(tok);
    printf("  0.35.2 P1#10 wait queue full -> HTTP 503 + Retry-After ok\n");
  }

  /* 9. P1 #12: config rejects kv_q8+kv_q4 and oversized vision caps; engine_destroy is self-contained */
  {
    char dir[] = "/tmp/osmos-api-0352-XXXXXX";
    CHECK(mkdtemp(dir) != NULL);
    char path[PATH_MAX];
    Config c;
    snprintf(path, sizeof path, "%s/kvboth.json", dir);
    FILE *f = fopen(path, "w");
    CHECK(f != NULL);
    fputs("{\"pack\":\"a\",\"model\":\"/m\",\"max_context\":4096,\"kv_q8\":true,\"kv_q4\":true}", f);
    fclose(f);
    CHECK(!config_read(path, &c, err));
    unlink(path);

    snprintf(path, sizeof path, "%s/vcap.json", dir);
    f = fopen(path, "w");
    CHECK(f != NULL);
    fputs("{\"pack\":\"a\",\"model\":\"/m\",\"max_context\":4096,\"vision\":{\"rows\":\"/r\",\"max_images\":999}}", f);
    fclose(f);
    CHECK(!config_read(path, &c, err));
    unlink(path);
    rmdir(dir);

    /* engine_destroy() without engine_quit() must cleanly kill/reap child and join reader thread */
    Engine e;
    char *argv[] = {"/bin/sh", "-c", "printf 'READY 4096\\n'; exec sleep 30", NULL};
    CHECK(engine_start(&e, argv, false, -1, err));
    const pid_t pid = e.pid;
    CHECK(pid > 0);
    for (int i = 0; i < 200 && !engine_ready(&e, NULL); i++)
      usleep(10 * 1000);
    CHECK(engine_ready(&e, NULL));
    engine_destroy(&e);
    CHECK(kill(pid, 0) < 0 && errno == ESRCH);
    /* P1 #11: block-shaped reply_reasoning_tokens strips trailing EOS (<|eot|>) */
    {
      const Dialect *dmg = dialect_of("muse-glimmer", "llama-bpe", NULL);
      CHECK(dmg != NULL);
      Answer sa = {.d = dmg};
      json_puts(&sa.text, " to=self<|message|>Plan.<|eot|>");
      uint16_t lens[3] = {19, 5, 7}; /* " to=self<|message|>" (19), "Plan." (5), "<|eot|>" (7) */
      sa.tok_lens = lens, sa.tok_n = 3;
      Request rq = {.mode = CHAT_THINKING};
      CHECK(reply_reasoning_tokens(&sa, &rq) == 1);
      sa.tok_lens = NULL, sa.tok_n = 0;
      answer_free(&sa);
      printf("  0.35.2 P1#11 muse-glimmer block-shaped reply_reasoning_tokens strips EOS ok\n");
    }

    /* P1 #10 (IMG staging saturation -> HTTP 503 + Retry-After) */
    {
      static const char b64_1x1[] =
          "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC";
      static const char *const mg_specs[] = {"<|start|>", "<|message|>", "<|eom|>", "<|eot|>", "<|image_start|>",
                                             "<|patch|>", "<|image_end|>"};
      Tokenizer *tmg = make_synth_tokenizer("muse-glimmer", "deepseek-v3", mg_specs, 7);
      char vdir[] = "/tmp/osmos-api-vbusy-XXXXXX";
      CHECK(mkdtemp(vdir) != NULL);
      Api a = {0};
      a.tok = tmg, a.d = dialect_of("muse-glimmer", "llama-bpe", NULL);
      a.vision.on = true, a.vision.pad = tokenizer_find(tmg, "<|patch|>"), a.vision.max_images = 4;
      a.vision.max_bytes = 65536, a.vision.max_pixels = API_IMAGE_PIXELS;
      snprintf(a.vision.dir, sizeof a.vision.dir, "%s", vdir);
      a.body_max = API_BODY_MAX, a.tree_max = API_TREE_MAX;
      a.loopback = true, a.port_bound = 8091;
      snprintf(a.host_bound, sizeof a.host_bound, "127.0.0.1");
      pthread_mutex_init(&a.seen_mu, NULL);
      pthread_mutex_init(&a.ignore_log.mu, NULL);
      pthread_mutex_init(&a.conn_mu, NULL);
      char *argv[] = {
          "/bin/sh", "-c",
          "printf 'READY 4096\\n'; read line; "
          "printf 'ERR 1 IMG: staged image limit reached (64 a request, 512.00 MiB total)\\n'; sleep 1",
          NULL};
      CHECK(engine_start(&a.engine, argv, false, -1, err));
      for (int i = 0; i < 200 && !engine_ready(&a.engine, NULL); i++)
        usleep(10 * 1000);
      CHECK(engine_ready(&a.engine, NULL));
      char body[512], req[768], resp[2048];
      snprintf(body, sizeof body,
               "{\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"image_url\","
               "\"image_url\":{\"url\":\"data:image/png;base64,%s\"}}]}]}",
               b64_1x1);
      snprintf(req, sizeof req,
               "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost:8091\r\nContent-Length: %zu\r\n\r\n%s",
               strlen(body), body);
      run_route_probe(&a, req, resp, sizeof resp);
      CHECK(strstr(resp, "503 Service Unavailable") != NULL);
      CHECK(strstr(resp, "Retry-After:") != NULL);
      (void)engine_quit(&a.engine, 0, NULL);
      engine_destroy(&a.engine);
      api_vision_cleanup(&a.vision);
      pthread_mutex_destroy(&a.seen_mu);
      pthread_mutex_destroy(&a.ignore_log.mu);
      pthread_mutex_destroy(&a.conn_mu);
      tokenizer_destroy(tmg);
      printf("  0.35.2 P1#10 staged IMG saturation -> HTTP 503 + Retry-After ok\n");
    }

    /* P0 #5: engine_stop returns false cleanly when stdin pipe is closed/unwritable */
    {
      Engine e;
      char *argv[] = {"/bin/sh", "-c", "printf 'READY 4096\\n'; exec sleep 5", NULL};
      CHECK(engine_start(&e, argv, false, -1, err));
      for (int i = 0; i < 200 && !engine_ready(&e, NULL); i++)
        usleep(10 * 1000);
      CHECK(engine_ready(&e, NULL));
      Run *r = engine_open(&e, err);
      CHECK(r != NULL);
      pthread_mutex_lock(&e.wmu);
      close(e.in_fd), e.in_fd = -1;
      pthread_mutex_unlock(&e.wmu);
      CHECK(!engine_stop(&e, r));
      engine_release(&e, r);
      engine_destroy(&e);
      printf("  0.35.2 P0#5 engine_stop failure returns false cleanly ok\n");
    }

    /* P1 #12 (--check host validation) & P2 #6 (loop_read_with tree_budget) */
    {
      osmos_clear(err);
      CHECK(server_valid_host("localhost", err));
      CHECK(server_valid_host("127.0.0.1", err));
      CHECK(server_valid_host("[::1]", err));
      CHECK(!server_valid_host("not-an-ip.invalid", err));
      osmos_clear(err);

      const char *same_reordered =
          "[{\"role\":\"user\",\"content\":\"go\"},"
          "{\"role\":\"assistant\",\"content\":\"\",\"tool_calls\":[{\"id\":\"c1\",\"type\":\"function\","
          "\"function\":{\"name\":\"f\",\"arguments\":\"{\\\"b\\\":1,\\\"a\\\":2}\"}}]},"
          "{\"role\":\"tool\",\"tool_call_id\":\"c1\",\"content\":\"ok\"},"
          "{\"role\":\"assistant\",\"content\":\"\",\"tool_calls\":[{\"id\":\"c2\",\"type\":\"function\","
          "\"function\":{\"name\":\"f\",\"arguments\":\"{\\\"a\\\":2,\\\"b\\\":1}\"}}]},"
          "{\"role\":\"tool\",\"tool_call_id\":\"c2\",\"content\":\"ok\"}]";
      Json *ms = json_parse(same_reordered, strlen(same_reordered), err);
      CHECK(ms != NULL);
      Loop l_tight, l_ok;
      loop_read_with(ms, true, 16, &l_tight); /* budget too small to parse/canonicalize -> raw strings differ */
      loop_read_with(ms, true, API_TREE_MAX, &l_ok); /* canonicalized -> identical unchanged repeat */
      CHECK(l_tight.unchanged_repeats == 1 && l_ok.unchanged_repeats == 2);
      json_free(ms);
      printf("  0.35.2 P1#12 server_valid_host & P2#6 loop_read_with tree_budget ok\n");
    }

    printf("  0.35.2 P1#12 config kv_q8+kv_q4/vision caps & self-contained engine_destroy ok\n");
  }
}

/* 0.35.5: Mistral 5 loose tool-call call_* IDs, leading-whitespace streaming parity, and call_id loop matching */
static void test_0355_m5_api_hardening(void)
{
  char err[OSMOS_ERR] = "";
  const Dialect *dm5 = dialect_of("mistral5", "tekken-num3", NULL);
  CHECK(dm5 != NULL);

  /* 1. reply_message assigns call_* IDs to completed tool calls returned from m5chat_loose (truncation path) */
  {
    Answer s = {0};
    s.d = dm5;
    const char *raw = "\n[THINK]plan[/THINK]ok[TOOL_CALLS] read_file [ARGS]{\"p\":\"a\"}"
                      "[TOOL_CALLS]edit[ARGS]{\"p\":\"trunc";
    json_puts(&s.text, raw);
    Request rq = {.mode = CHAT_THINKING};
    bool parsed = true;
    Json *m = reply_message(&s, &rq, "t-", 42, &parsed, err);
    CHECK(!parsed && m != NULL);
    CHECK(!strcmp(json_str(m, "reasoning_content"), "plan"));
    CHECK(!strcmp(json_str(m, "content"), "ok"));
    const Json *tcs = json_get(m, "tool_calls");
    CHECK(tcs && tcs->n == 1);
    CHECK(!strcmp(json_str(tcs->item[0], "id"), "call_t-42_0"));
    CHECK(!strcmp(json_str(json_get(tcs->item[0], "function"), "name"), "read_file"));
    json_free(m), answer_free(&s);
  }

  /* 2. answer_advance / answer_flush parity on leading whitespace before [THINK]/[TOOL_CALLS] vs plain text & cuts */
  static const struct
  {
    const char *text;
    size_t want_sent;
  } m5_ws[] = {
      {" \n[THINK]plan[/THINK]ans</s>", 24},
      {" \n[TOOL_CALLS]f[ARGS]{}", 0},
      {"  hello</s>", 7},
      {" \n[THI", 6},
      {"  \n", 3},
  };
  for (size_t i = 0; i < sizeof m5_ws / sizeof *m5_ws; i++)
  {
    Answer s = {.fd = -1, .stream = false, .d = dm5, .phase = PHASE_CONTENT, .boundary = true};
    json_puts(&s.text, m5_ws[i].text);
    answer_advance(&s);
    answer_flush(&s);
    if (s.sent != m5_ws[i].want_sent)
      fprintf(stderr, "m5 ws %zu (%s): sent %zu, want %zu\n", i, m5_ws[i].text, s.sent, m5_ws[i].want_sent);
    CHECK(s.sent == m5_ws[i].want_sent);
    answer_free(&s);
  }

  /* 3. loop_read & LoopFillView honor Mistral's "call_id" alias alongside "tool_call_id" (including out-of-order) */
  {
    const char *req_s =
        "{\"messages\":[{\"role\":\"user\",\"content\":\"go\"},"
        "{\"role\":\"assistant\",\"content\":\"\",\"tool_calls\":["
        "{\"id\":\"c1\",\"type\":\"function\",\"function\":{\"name\":\"f1\",\"arguments\":\"{}\"}},"
        "{\"id\":\"c2\",\"type\":\"function\",\"function\":{\"name\":\"f2\",\"arguments\":\"{}\"}}]},"
        "{\"role\":\"tool\",\"call_id\":\"c2\",\"content\":\"r2\"},"
        "{\"role\":\"tool\",\"call_id\":\"c1\",\"content\":\"r1\"}]}";
    Json *body = json_parse(req_s, strlen(req_s), err);
    CHECK(body != NULL);
    const Json *ms = json_get(body, "messages");
    Loop l;
    loop_read(ms, &l);
    CHECK(l.n_orphan_calls == 0 && l.n_orphan_results == 0);
    LoopFillView fv;
    CHECK(loop_fill_view_create(body, API_TREE_MAX, &fv, err));
    CHECK(json_get(&fv.body, "messages")->n == 4); /* no spurious synthetic orphan inserted */
    loop_fill_view_destroy(&fv);
    json_free(body);
  }
  printf("  0.35.5 Mistral 5 loose call_* IDs, whitespace header parity & call_id loop matching ok\n");
}

static void test_0370_dense_quant_config(void)
{
  char dir[] = "/tmp/osmos-dq-api-XXXXXX";
  CHECK(mkdtemp(dir) != NULL);
  char cfgp[PATH_MAX], err[OSMOS_ERR] = "";
  snprintf(cfgp, sizeof cfgp, "%s/osmos.json", dir);
  const struct
  {
    const char *json;
    bool ok;
    OsmosDenseQuant want;
    const char *want_flag;
  } cases[] = {
      {"{\"pack\":\"p\",\"model\":\"m.gguf\",\"max_context\":4096,\"dense_quant\":\"q8\"}", true, OSMOS_DQ_Q8,
       "--q8-dense"},
      {"{\"pack\":\"p\",\"model\":\"m.gguf\",\"max_context\":4096,\"dense_quant\":\"q5k\",\"calib\":\"im.gguf\"}", true,
       OSMOS_DQ_Q5K, "--q5k-dense"},
      {"{\"pack\":\"p\",\"model\":\"m.gguf\",\"max_context\":4096,\"dense_quant\":\"q4\"}", false, OSMOS_DQ_NONE, NULL},
      {"{\"pack\":\"p\",\"model\":\"m.gguf\",\"max_context\":4096,\"calib\":\"im.gguf\"}", false, OSMOS_DQ_NONE, NULL},
  };
  for (size_t i = 0; i < sizeof cases / sizeof *cases; i++)
  {
    FILE *fp = fopen(cfgp, "wb");
    CHECK(fp && fwrite(cases[i].json, 1, strlen(cases[i].json), fp) == strlen(cases[i].json) && fclose(fp) == 0);
    Config c;
    const bool r = config_read(cfgp, &c, err);
    CHECK(r == cases[i].ok);
    if (r)
    {
      CHECK(c.dense_quant == cases[i].want);
      char *argv[CONFIG_ARGS_MAX];
      CHECK(config_argv(&c, "/bin/true", 2, -1, NULL, argv, err));
      bool found_flag = false, found_calib = false;
      for (int k = 0; argv[k]; k++)
      {
        if (!strcmp(argv[k], cases[i].want_flag))
          found_flag = true;
        if (!strcmp(argv[k], "--calib") && argv[k + 1] && strstr(argv[k + 1], "im.gguf"))
          found_calib = true;
      }
      CHECK(found_flag);
      CHECK(found_calib == (c.calib[0] != '\0'));
    }
  }
  unlink(cfgp);
  rmdir(dir);
  printf("  0.36.0 dense_quant & calib config/argv validation ok\n");
}

static void test_0360_parser_and_api_sweep(void)
{
  char err[OSMOS_ERR] = "";

  /* 1. Muse <|end_of_text|> (eos2) parity: trailing '<' not dropped before eos2, flush strips eos2, reasoning_tokens
     excludes eos2 */
  {
    const Dialect *dmg = dialect_of("muse-glimmer", NULL, NULL);
    CHECK(dmg != NULL && dmg->eos2 != NULL && !strcmp(dmg->eos2, "<|end_of_text|>"));
    const char *txt = " to=user<|message|>hello <<|end_of_text|>";
    Answer s = {.fd = -1, .stream = false, .d = dmg, .phase = PHASE_REASONING, .boundary = true};
    json_puts(&s.text, txt);
    answer_advance(&s);
    CHECK(s.phase == PHASE_DONE && s.sent == strlen(" to=user<|message|>hello <"));
    answer_flush(&s);
    CHECK(s.sent == strlen(" to=user<|message|>hello <")); /* <|end_of_text|> NOT flushed */
    answer_free(&s);

    const char *rtxt = " to=self<|message|>think<|end_of_text|>";
    Answer sr = {.fd = -1, .stream = false, .d = dmg, .phase = PHASE_REASONING, .boundary = true};
    uint16_t lens[3] = {(uint16_t)strlen(" to=self<|message|>"), 5, (uint16_t)strlen("<|end_of_text|>")};
    sr.tok_lens = malloc(sizeof lens);
    CHECK(sr.tok_lens != NULL);
    memcpy(sr.tok_lens, lens, sizeof lens);
    sr.tok_n = 3, sr.tok_cap = 3;
    json_puts(&sr.text, rtxt);
    Request rq = {.mode = CHAT_THINKING};
    CHECK(reply_reasoning_tokens(&sr, &rq) == 1); /* only "think", NOT <|end_of_text|> */
    answer_free(&sr);
  }

  /* 2. Truncated parallel tool calls across Qwen/DeepSeek/MC5/Ink2/Muse: call_* IDs assigned + stream flush cuts
     cleanly before calls_open without leaking trailing whitespace or raw markup */
  {
    const Dialect *dq = dialect_of("qwen4exp", "qwen4", NULL);
    const Dialect *dds = dialect_of("deepseek41", NULL, NULL);
    const Dialect *dmc = dialect_of("minicpm5_moe", NULL, NULL);
    CHECK(dq && dds && dmc);
    const struct
    {
      const Dialect *d;
      const char *raw;
      const char *want_c;
      const char *want_fn;
      size_t want_sent;
    } cases[] = {
        {dq, "plan</think>\nHi  \n<tool_call>\n<function=f>\n</function>\n</tool_call>\n<tool_call>\n<function=cut", "Hi",
         "f", 15},
        {dds, "plan</think>Hi\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"f\">\n</｜DSML｜ invoke>\n<｜DSML｜ invoke name=\"cut",
         "Hi", "f", 14},
        {dmc, "plan</think>\nHi  \n<function name=\"f\"></function>\n<function name=\"cut", "Hi", "f", 15},
    };
    for (size_t i = 0; i < sizeof cases / sizeof *cases; i++)
    {
      Answer s = {.fd = -1, .stream = false, .d = cases[i].d, .phase = PHASE_REASONING};
      json_puts(&s.text, cases[i].raw);
      answer_advance(&s);
      answer_flush(&s);
      CHECK(s.sent == cases[i].want_sent);
      Request rq = {.mode = CHAT_THINKING};
      bool parsed = true;
      Json *m = reply_message(&s, &rq, "t-", 7, &parsed, err);
      CHECK(!parsed && m != NULL);
      CHECK(!strcmp(json_str(m, "content"), cases[i].want_c));
      const Json *tcs = json_get(m, "tool_calls");
      CHECK(tcs && tcs->n == 1 && !strcmp(json_str(tcs->item[0], "id"), "call_t-7_0") &&
            !strcmp(json_str(json_get(tcs->item[0], "function"), "name"), cases[i].want_fn));
      json_free(m), answer_free(&s);
    }
  }

  /* 3. fill_orphans on ID-less orphaned tool call synthesizes matching id + name: both Mistral 5 & Muse render 200 */
  {
    const char *idless =
        "{\"messages\":[{\"role\":\"user\",\"content\":\"weather\"},"
        "{\"role\":\"assistant\",\"content\":\"\",\"tool_calls\":[{\"type\":\"function\","
        "\"function\":{\"name\":\"get_weather\",\"arguments\":\"{}\"}}]},"
        "{\"role\":\"user\",\"content\":\"next\"}]}";
    Json *body = json_parse(idless, strlen(idless), err);
    CHECK(body != NULL);
    LoopFillView fv;
    CHECK(loop_fill_view_create(body, API_TREE_MAX, &fv, err));
    const Json *fms = json_get(&fv.body, "messages");
    CHECK(fms && fms->n == 4);
    const char *syn_id = json_str(fms->item[2], "tool_call_id");
    CHECK(syn_id && syn_id[0] && !strcmp(json_str(fms->item[2], "name"), "get_weather"));
    CHECK(!strcmp(json_str(json_get(fms->item[1], "tool_calls")->item[0], "id"), syn_id));
    /* Original body was NOT mutated */
    CHECK(json_get(json_get(json_get(body, "messages")->item[1], "tool_calls")->item[0], "id") == NULL);

    const Dialect *ds[] = {dialect_of("mistral5", "tekken-num3", NULL), dialect_of("muse-glimmer", NULL, NULL)};
    for (size_t i = 0; i < 2; i++)
    {
      Request rq;
      CHECK(request_read(&fv.body, ds[i], false, true, 0, 1, 0, NULL, &rq, err));
      JsonBuf out = {0};
      CHECK(ds[i]->render(ds[i], &rq, &out, err) && out.n > 0);
      free(out.p), request_free(&rq);
    }
    loop_fill_view_destroy(&fv), json_free(body);
  }

  /* 4. Out-of-order multimodal tool results preserve image order via Dialect.msg_order on Mistral 5 & Qwen 4 */
  {
    /* Minimal 1x1 and 2x1 PNGs with distinct bytes & hashes */
    static const char png1[] =
        "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC";
    static const char png2[] =
        "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAIAAAABCAIAAAB7QOjdAAAAEElEQVR4nGP4z8DAwMDAwAAABQAB/U5P3QAAAABJRU5ErkJggg==";
    char req[2048];
    snprintf(req, sizeof req,
             "[{\"role\":\"user\",\"content\":\"compare\"},"
             "{\"role\":\"assistant\",\"content\":\"\",\"tool_calls\":["
             "{\"id\":\"c1\",\"type\":\"function\",\"function\":{\"name\":\"f\",\"arguments\":{}}},"
             "{\"id\":\"c2\",\"type\":\"function\",\"function\":{\"name\":\"g\",\"arguments\":{}}}]},"
             "{\"role\":\"tool\",\"tool_call_id\":\"c2\",\"content\":[{\"type\":\"image_url\",\"image_url\":{\"url\":\"%s\"}}]},"
             "{\"role\":\"tool\",\"tool_call_id\":\"c1\",\"content\":[{\"type\":\"image_url\",\"image_url\":{\"url\":\"%s\"}}]}]",
             png2, png1);
    Json *ms = json_parse(req, strlen(req), err);
    CHECK(ms != NULL);
    ApiVision cfg = {.on = true, .max_images = 8, .max_bytes = 1 << 20, .max_pixels = 65536};
    const Dialect *ds[] = {dialect_of("mistral5", "tekken-num3", NULL), dialect_of("qwen4exp", "qwen4", NULL)};
    for (size_t i = 0; i < 2; i++)
    {
      CHECK(ds[i] && ds[i]->msg_order);
      size_t ord[4] = {0};
      CHECK(ds[i]->msg_order(ms, ord, err));
      ApiImages im = {0};
      bool oom = false;
      CHECK(api_images_read_ordered(&cfg, ms, ord, &im, &oom, err) && im.n == 2);
      CHECK(im.v[0].width == 1 && im.v[1].width == 2); /* c1 (1x1) first, c2 (2x1) second */
      api_images_free(&im);
    }
    json_free(ms);
  }

  /* 5. loop_read honors "id" tool-result alias (matching Qwen4/Hy4) & request_messages strips audio/audio_url: null */
  {
    const char *id_alias =
        "[{\"role\":\"user\",\"content\":\"go\"},"
        "{\"role\":\"assistant\",\"content\":\"\",\"tool_calls\":[{\"id\":\"c1\",\"function\":{\"name\":\"f\",\"arguments\":\"{}\"}}]},"
        "{\"role\":\"tool\",\"id\":\"c1\",\"content\":\"ok\"}]";
    Json *ms = json_parse(id_alias, strlen(id_alias), err);
    Loop l;
    loop_read(ms, &l);
    CHECK(l.n_orphan_calls == 0 && l.n_orphan_results == 0);
    json_free(ms);

    const char *aud_null =
        "[{\"role\":\"user\",\"content\":[{\"type\":\"text\",\"text\":\"hi\",\"audio\":null,\"audio_url\":null}]}]";
    ms = json_parse(aud_null, strlen(aud_null), err);
    Json *canon = NULL;
    CHECK(request_messages(ms, API_TREE_MAX, &canon, err) && canon != NULL);
    const Json *part = json_get(canon->item[0], "content")->item[0];
    CHECK(json_get(part, "audio") == NULL && json_get(part, "audio_url") == NULL);
    json_free(canon), json_free(ms);
  }

  printf("  0.36.0 Muse eos2, multi-dialect loose/flush, ID-less fill_orphans, image reorder & audio-null ok\n");
}

/* 0.36.2: dialect refused-cap headroom, shared content-part contract, eos2 error strip, Q4/MC5 eos2 */
static void test_0362_dialect_and_part_contracts(void)
{
  char err[OSMOS_ERR] = "";

  /* 1. Every static dialect resolves with headroom <= DIALECT_REFUSED_MAX */
  static const struct
  {
    const char *arch, *pre, *want_eos2;
  } dialects[] = {
      {"deepseek41", NULL, NULL},
      {"qwen4exp", NULL, NULL},
      {"qwen4exp", "qwen4", "<|endoftext|>"},
      {"lfm3", NULL, NULL},
      {"minicpm5_moe", NULL, "</s>"},
      {"inkling2", NULL, NULL},
      {"inkling2_loop", NULL, NULL},
      {"mistral5", "tekken-num3", NULL},
      {"muse-glimmer", "llama-bpe", "<|end_of_text|>"},
  };
  for (size_t i = 0; i < sizeof dialects / sizeof *dialects; i++)
  {
    const Dialect *d = dialect_of(dialects[i].arch, dialects[i].pre, NULL);
    CHECK(d != NULL);
    size_t nref = 0;
    while (d->refused && d->refused[nref])
      nref++;
    CHECK(nref > 0 && nref <= DIALECT_REFUSED_MAX);
    if (dialects[i].want_eos2)
      CHECK(d->eos2 && !strcmp(d->eos2, dialects[i].want_eos2));
    else
      CHECK(d->eos2 == NULL);
  }

  /* 2. Shared chat_part_is_image contract: typed text with extra image_url key is NOT an image;
        input_image and untyped {image_url:...} ARE images */
  {
    const char *png1 =
        "data:image/png;base64,"
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==";
    char req[1024];
    snprintf(req, sizeof req,
             "[{\"role\":\"user\",\"content\":["
             "{\"type\":\"text\",\"text\":\"hi\",\"image_url\":{\"url\":\"bad\"}},"
             "{\"type\":\"input_text\",\"text\":\" more\"},"
             "{\"type\":\"input_image\",\"image_url\":{\"url\":\"%s\"}},"
             "{\"image_url\":{\"url\":\"%s\"}}]}]",
             png1, png1);
    Json *ms = json_parse(req, strlen(req), err);
    CHECK(ms != NULL);
    ApiVision cfg = {.on = true, .max_images = 8, .max_bytes = 1 << 20, .max_pixels = 65536};
    ApiImages im = {0};
    bool oom = false;
    CHECK(api_images_read_ex(&cfg, ms, &im, &oom, err) && im.n == 2);
    api_images_free(&im);
    json_free(ms);
  }

  /* 3. api_error_json strips both primary eos and alternate eos2 */
  {
    JsonBuf comp = {0}, out = {0};
    json_puts(&comp, "bad call</s>");
    api_error_json(&out, 500, "parse failed", NULL, NULL, &comp, "<|im_end|>", "</s>");
    CHECK(!out.oom && strstr(out.p, "\"completion\": \"bad call\"") != NULL && !strstr(out.p, "</s>"));
    free(comp.p), free(out.p);

    comp = (JsonBuf){0}, out = (JsonBuf){0};
    json_puts(&comp, "bad call<|endoftext|>");
    api_error_json(&out, 500, "parse failed", NULL, NULL, &comp, "<|im_end|>", "<|endoftext|>");
    CHECK(!out.oom && strstr(out.p, "\"completion\": \"bad call\"") != NULL && !strstr(out.p, "<|endoftext|>"));
    free(comp.p), free(out.p);
  }

  /* 4. Request.effort_given tracks explicit vs omitted reasoning_effort for DS4 and Inkling-2 */
  {
    const Dialect *dds = dialect_of("deepseek41", NULL, NULL);
    const Dialect *dink = dialect_of("inkling2", NULL, NULL);
    CHECK(dds && dink);
    const char *om = "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}";
    const char *ex = "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"reasoning_effort\":\"high\"}";
    Json *jom = json_parse(om, strlen(om), err), *jex = json_parse(ex, strlen(ex), err);
    Request r;
    CHECK(request_read(jom, dds, false, false, 1.0, 1.0, 0, NULL, &r, err) && !r.effort_given && r.effort == 75);
    request_free(&r);
    CHECK(request_read(jex, dds, false, false, 1.0, 1.0, 0, NULL, &r, err) && r.effort_given && r.effort == 75);
    request_free(&r);
    CHECK(request_read(jom, dink, false, false, 1.0, 1.0, 0, NULL, &r, err) && !r.effort_given && !r.effort_value);
    request_free(&r);
    CHECK(request_read(jex, dink, false, false, 1.0, 1.0, 0, NULL, &r, err) && r.effort_given && r.effort_value);
    request_free(&r);
    json_free(jom), json_free(jex);
  }

  printf("  0.36.2 dialect headroom, shared content-part contract, eos2 error strip & effort_given ok\n");
}

static void test_0362_openai_compat_and_http(void)
{
  char err[OSMOS_ERR] = "";
  const Dialect *dq = dialect_of("qwen4exp", NULL, NULL);
  const Dialect *dds = dialect_of("deepseek41", NULL, NULL);
  CHECK(dq && dds);
  Request r;

  /* 1. Standard OpenAI fields: service_tier, modalities, safety_identifier, prompt_cache_key, include_obfuscation */
  const char *ok_reqs[] = {
      "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"service_tier\":\"auto\",\"modalities\":[\"text\"],"
      "\"safety_identifier\":\"u_123\",\"prompt_cache_key\":\"k_1\","
      "\"stream\":true,\"stream_options\":{\"include_usage\":true,\"include_obfuscation\":false}}",
      "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"service_tier\":\"default\",\"modalities\":null,"
      "\"safety_identifier\":null,\"prompt_cache_key\":null,"
      "\"stream_options\":{\"include_obfuscation\":null}}",
      "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"reasoning\":{\"effort\":\"low\"}}",
      "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"reasoning\":{\"effort\":\"none\"}}",
  };
  for (size_t i = 0; i < sizeof ok_reqs / sizeof *ok_reqs; i++)
  {
    Json *j = json_parse(ok_reqs[i], strlen(ok_reqs[i]), err);
    CHECK(j != NULL && request_read(j, dq, false, true, 0.0, 1.0, 0, NULL, &r, err));
    if (i == 2)
      CHECK(r.mode == CHAT_THINKING && !strcmp(r.level, "low"));
    if (i == 3)
      CHECK(r.mode == CHAT_PLAIN);
    request_free(&r);
    json_free(j);
  }
  /* reasoning.effort maps to DeepSeek numeric effort too */
  {
    const char *s = "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"reasoning\":{\"effort\":\"low\"}}";
    Json *j = json_parse(s, strlen(s), err);
    CHECK(j != NULL && request_read(j, dds, false, false, 1.0, 1.0, 0, NULL, &r, err));
    CHECK(r.mode == CHAT_THINKING && r.effort_given && r.effort == 50);
    request_free(&r);
    json_free(j);
  }

  /* 2. Fail-closed refusals on unsupported values/keys/conflicts */
  const char *bad_reqs[] = {
      "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"service_tier\":\"flex\"}",
      "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"service_tier\":\"priority\"}",
      "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"service_tier\":1}",
      "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"modalities\":[\"text\",\"audio\"]}",
      "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"modalities\":[]}",
      "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"modalities\":\"text\"}",
      "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"safety_identifier\":42}",
      "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"prompt_cache_key\":true}",
      "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"stream_options\":{\"include_obfuscation\":true}}",
      "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"reasoning\":\"high\"}",
      "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"reasoning\":{\"effort\":\"high\",\"max_tokens\":100}}",
      "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"reasoning\":{\"summary\":\"auto\"}}",
      "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"reasoning_effort\":\"low\",\"reasoning\":{\"effort\":\"high\"}}",
      "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"thinking\":{\"type\":\"disabled\"},\"reasoning\":{\"effort\":\"high\"}}",
  };
  for (size_t i = 0; i < sizeof bad_reqs / sizeof *bad_reqs; i++)
  {
    Json *j = json_parse(bad_reqs[i], strlen(bad_reqs[i]), err);
    CHECK(j != NULL && !request_read(j, dq, false, true, 0.0, 1.0, 0, NULL, &r, err));
    json_free(j);
  }

  /* 3. Passive vs enforced field classification for ignore_fields upgrade safety */
  CHECK(request_field_known("prompt_cache_key") && request_field_passive("prompt_cache_key"));
  CHECK(request_field_known("safety_identifier") && request_field_passive("safety_identifier"));
  CHECK(request_field_known("service_tier") && request_field_passive("service_tier"));
  CHECK(request_field_known("modalities") && request_field_passive("modalities"));
  CHECK(request_field_known("reasoning") && request_field_passive("reasoning"));

  /* 4. OpenAI 4-key error JSON envelope (always emits param and code, null when absent) */
  {
    JsonBuf out = {0};
    api_error_json(&out, 400, "bad input", NULL, NULL, NULL, NULL, NULL);
    CHECK(!out.oom);
    Json *j = json_parse(out.p, out.n, err);
    CHECK(j != NULL);
    const Json *e = json_get(j, "error");
    CHECK(e && json_get(e, "message") && json_get(e, "type") && json_get(e, "param")->type == JSON_NULL &&
          json_get(e, "code")->type == JSON_NULL);
    json_free(j), free(out.p);

    Json *oom_j = json_parse(API_OOM_ERROR_BODY, sizeof API_OOM_ERROR_BODY - 1, err);
    CHECK(oom_j != NULL);
    const Json *oe = json_get(oom_j, "error");
    CHECK(oe && json_get(oe, "param")->type == JSON_NULL && json_get(oe, "code")->type == JSON_NULL);
    json_free(oom_j);
  }

  /* 5. RFC 9110 §11.6.2 Authorization: Bearer with multiple spaces */
  {
    Api a = {0};
    snprintf(a.api_key, sizeof a.api_key, "sk-test-key");
    Http h = {0};
    snprintf(h.auth, sizeof h.auth, "Bearer   sk-test-key");
    CHECK(server_auth_ok(&a, &h));
    snprintf(h.auth, sizeof h.auth, "Bearer   wrong-key");
    CHECK(!server_auth_ok(&a, &h));
  }

  /* 6. X-Request-Id parsing: valid echoed, whitespace/oversized ignored */
  {
    Http h = {0};
    HttpHead rd = {0};
    const char *raw = "GET /health HTTP/1.1\r\nHost: localhost\r\nX-Request-Id: client-req_42.a\r\n\r\n";
    CHECK(send_req_and_read_head(raw, &h, &rd, err, NULL, 0) == 0 && !strcmp(h.req_id, "client-req_42.a"));
    http_head_free(&rd);

    const char *bad_rid = "GET /health HTTP/1.1\r\nHost: localhost\r\nX-Request-Id: bad id with space\r\n\r\n";
    CHECK(send_req_and_read_head(bad_rid, &h, &rd, err, NULL, 0) == 0 && h.req_id[0] == '\0');
    http_head_free(&rd);
  }

  /* 7. POST /health with a non-zero body returns 405 (not 400), consistent with /v1/models and /metrics */
  {
    Api a = {0};
    snprintf(a.boot_tag, sizeof a.boot_tag, "tst-");
    int sv[2];
    CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);
    const char *req = "POST /health HTTP/1.1\r\nHost: localhost\r\nContent-Length: 2\r\n\r\nhi";
    CHECK(write(sv[1], req, strlen(req)) == (ssize_t)strlen(req));
    shutdown(sv[1], SHUT_WR);
    Http h = {.fd = sv[0]};
    server_handle_conn(&a, &h);
    close(sv[0]);
    char resp[1024] = "";
    const ssize_t rn = read(sv[1], resp, sizeof resp - 1);
    close(sv[1]);
    CHECK(rn > 0 && strstr(resp, "HTTP/1.1 405") && strstr(resp, "X-Request-Id: req-tst-"));
  }

  printf("  0.36.2 OpenAI compat (fields, reasoning, error schema, Bearer SP, X-Request-Id) ok\n");
}

static void test_0370_adapter_config(void)
{
  char dir[] = "/tmp/osmos-api-ad-XXXXXX";
  CHECK(mkdtemp(dir) != NULL);
  char path[PATH_MAX], err[OSMOS_ERR];
  Config c;

  snprintf(path, sizeof path, "%s/ok.json", dir);
  FILE *f = fopen(path, "w");
  CHECK(f != NULL);
  fputs("{\"pack\":\"p\",\"model\":\"/m.gguf\",\"max_context\":4096,\"adapter\":\"/a.gguf\","
        "\"adapter_strength\":1.5,\"adapter_rank\":2,\"adapter_layers\":\"4:20\"}",
        f);
  fclose(f);
  CHECK(config_read(path, &c, err));
  CHECK(c.adapter_strength == 1.5 && c.adapter_rank == 2u && !strcmp(c.adapter_layers, "4:20"));
  char *argv[CONFIG_ARGS_MAX];
  CHECK(config_argv(&c, "/bin/true", 1, -1, NULL, argv, err));
  bool saw_s = false, saw_r = false, saw_l = false;
  for (int i = 0; argv[i]; i++)
  {
    if (!strcmp(argv[i], "--adapter-strength") && argv[i + 1] && !strcmp(argv[i + 1], "1.5"))
      saw_s = true;
    if (!strcmp(argv[i], "--adapter-rank") && argv[i + 1] && !strcmp(argv[i + 1], "2"))
      saw_r = true;
    if (!strcmp(argv[i], "--adapter-layers") && argv[i + 1] && !strcmp(argv[i + 1], "4:20"))
      saw_l = true;
  }
  CHECK(saw_s && saw_r && saw_l);
  unlink(path);

  const char *bad[] = {
      "{\"pack\":\"p\",\"model\":\"/m.gguf\",\"max_context\":4096,\"adapter_rank\":2}",
      "{\"pack\":\"p\",\"model\":\"/m.gguf\",\"max_context\":4096,\"adapter\":\"/a\",\"adapter_strength\":2.5}",
      "{\"pack\":\"p\",\"model\":\"/m.gguf\",\"max_context\":4096,\"adapter\":\"/a\",\"adapter_rank\":9}",
      "{\"pack\":\"p\",\"model\":\"/m.gguf\",\"max_context\":4096,\"adapter\":\"/a\",\"adapter_layers\":\"8:8\"}",
  };
  for (size_t i = 0; i < sizeof bad / sizeof *bad; i++)
  {
    snprintf(path, sizeof path, "%s/bad%zu.json", dir, i);
    f = fopen(path, "w");
    CHECK(f != NULL);
    fputs(bad[i], f);
    fclose(f);
    CHECK(!config_read(path, &c, err));
    unlink(path);
  }
  rmdir(dir);
  printf("  0.37.0 adapter config overrides & argv forwarding ok\n");
}

static void test_0371_cache_prompt(void)
{
  char err[OSMOS_ERR] = "";
  const Dialect *dq = dialect_of("qwen4exp", NULL, NULL);
  CHECK(dq != NULL);
  Request r;

  /* 1. Per-request cache_prompt: false / true / null / bad type */
  const char *f_json = "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"cache_prompt\":false}";
  Json *j = json_parse(f_json, strlen(f_json), err);
  CHECK(j != NULL && request_read(j, dq, false, true, 0.0, 1.0, 0, NULL, &r, err) && r.no_cache);
  request_free(&r), json_free(j);

  const char *t_json = "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"cache_prompt\":true}";
  j = json_parse(t_json, strlen(t_json), err);
  CHECK(j != NULL && request_read(j, dq, false, true, 0.0, 1.0, 0, NULL, &r, err) && !r.no_cache);
  request_free(&r), json_free(j);

  const char *n_json = "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"cache_prompt\":null}";
  j = json_parse(n_json, strlen(n_json), err);
  CHECK(j != NULL && request_read(j, dq, false, true, 0.0, 1.0, 0, NULL, &r, err) && !r.no_cache);
  request_free(&r), json_free(j);

  const char *bad_json = "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"cache_prompt\":\"no\"}";
  j = json_parse(bad_json, strlen(bad_json), err);
  CHECK(j != NULL && !request_read(j, dq, false, true, 0.0, 1.0, 0, NULL, &r, err) && strstr(err, "cache_prompt"));
  json_free(j);

  /* 2. osmos.json cache_prompt: false -> --no-cache-prompt in config_argv; CLI --no-cache-prompt */
  char dir[] = "/tmp/osmos-api-cp-XXXXXX";
  CHECK(mkdtemp(dir) != NULL);
  char path[PATH_MAX];
  snprintf(path, sizeof path, "%s/cp.json", dir);
  FILE *f = fopen(path, "w");
  CHECK(f != NULL);
  fputs("{\"pack\":\"p\",\"model\":\"/m.gguf\",\"max_context\":4096,\"cache_prompt\":false}", f);
  fclose(f);
  Config c;
  CHECK(config_read(path, &c, err) && c.no_cache_prompt);
  char *argv[CONFIG_ARGS_MAX];
  CHECK(config_argv(&c, "/bin/true", 1, -1, NULL, argv, err));
  bool saw_nc = false;
  for (int i = 0; argv[i]; i++)
    if (!strcmp(argv[i], "--no-cache-prompt"))
      saw_nc = true;
  CHECK(saw_nc);
  unlink(path), rmdir(dir);

  ApiCli cli;
  char *cli_argv[] = {"osmos-api", "--config", "/tmp/c.json", "--no-cache-prompt"};
  CHECK(cli_parse(4, cli_argv, &cli) && cli.no_cache_prompt);
  printf("  0.37.1 cache_prompt request, config, CLI & argv forwarding ok\n");
}

static void test_allow_host_and_x_api_key(void)
{
  /* 1. server_valid_allow_host matrix */
  const char *good[] = {"llm.example.com",     "api-1.tail1234.ts.net", "host.docker.internal", "10.0.0.5",
                        "llm.example.com:8443", "[::1]",                "[fd00::1]",            "[fd00::1]:8091",
                        "mybox",                "a.b:1",                "a.b:65535"};
  for (size_t i = 0; i < sizeof good / sizeof *good; i++)
    CHECK(server_valid_allow_host(good[i]));

  char over256[260];
  memset(over256, 'a', 256), over256[256] = 0;
  const char *bad[] = {NULL,
                       "",
                       "*",
                       "*.example.com",
                       "foo*",
                       "http://llm.example.com",
                       "https://llm.example.com",
                       "llm.example.com/",
                       "llm.example.com/v1",
                       "llm.example.com?a=1",
                       "llm.example.com#x",
                       "user@llm.example.com",
                       "llm.example.com:0",
                       "llm.example.com:080",
                       "llm.example.com:65536",
                       "llm.example.com:",
                       "llm.example.com:-1",
                       "llm.example.com:+80",
                       "llm.example.com:abc",
                       "a,b",
                       "a b",
                       "a\r\nb",
                       ".",
                       "..",
                       ".example.com",
                       "example.com.",
                       "a..b",
                       "-bad",
                       "bad-",
                       "fd00::1",
                       "::1",
                       "[]",
                       "[:::1]",
                       "[fd00::1",
                       "[fe80::1%eth0]",
                       "[fd00::1]:0",
                       "[fd00::1]:65536",
                       over256};
  for (size_t i = 0; i < sizeof bad / sizeof *bad; i++)
    CHECK(!server_valid_allow_host(bad[i]));

  /* 2. cli_parse repeatable --allow-host, cap at 16, and --api-key scrub on invalid --allow-host */
  {
    ApiCli cli;
    char *av[] = {"osmos-api", "--allow-host", "llm.example.com", "--allow-host=pin.lan:8443",
                  "--allow-host", "[fd00::1]"};
    CHECK(cli_parse(6, av, &cli) && cli.n_allow_hosts == 3);
    CHECK(!strcmp(cli.allow_hosts[0], "llm.example.com"));
    CHECK(!strcmp(cli.allow_hosts[1], "pin.lan:8443"));
    CHECK(!strcmp(cli.allow_hosts[2], "[fd00::1]"));

    char secret[] = "top-secret-key";
    char *bad_av[] = {"osmos-api", "--api-key", secret, "--allow-host", "*.evil.com"};
    CHECK(!cli_parse(5, bad_av, &cli));
    CHECK(secret[0] == '\0'); /* scrubbed on error */

    char *cap_av[1 + (API_HOSTS_MAX + 1) * 2];
    cap_av[0] = "osmos-api";
    for (int i = 0; i < API_HOSTS_MAX + 1; i++)
      cap_av[1 + 2 * i] = "--allow-host", cap_av[2 + 2 * i] = "a.lan";
    CHECK(cli_parse(1 + API_HOSTS_MAX * 2, cap_av, &cli) && cli.n_allow_hosts == API_HOSTS_MAX);
    CHECK(!cli_parse(1 + (API_HOSTS_MAX + 1) * 2, cap_av, &cli));
  }

  /* 3. Route-level Host enforcement (loopback + non-loopback) & x-api-key auth */
  Api a = {0};
  a.loopback = true, a.port_bound = 8091;
  snprintf(a.host_bound, sizeof a.host_bound, "127.0.0.1");
  snprintf(a.model, sizeof a.model, "m");
  snprintf(a.api_key, sizeof a.api_key, "sk-test-secret-123");
  a.allow_hosts[0] = "llm.example.com";
  a.allow_hosts[1] = "pin.example.com:8443";
  a.allow_hosts[2] = "[fd00::1]";
  a.allow_hosts[3] = "[fd00::2]:9000";
  a.n_allow_hosts = 4;
  a.allow[0] = "https://ui.example.com";
  a.n_allow = 1;
  pthread_mutex_init(&a.engine.mu, NULL);
  pthread_mutex_init(&a.engine.wmu, NULL);
  a.engine.in_fd = a.engine.out_fd = -1;
  a.engine.ready = true;

  char resp[2048];
  /* Bare allowed host: case-insensitive, any valid port or omitted; suffix/subdomain/bad port refused */
  run_route_probe_eof(&a, "GET /health HTTP/1.1\r\nHost: llm.example.com\r\n\r\n", resp, sizeof resp);
  CHECK(strstr(resp, "200 OK") != NULL);
  run_route_probe_eof(&a, "GET /health HTTP/1.1\r\nHost: LLM.EXAMPLE.COM:443\r\n\r\n", resp, sizeof resp);
  CHECK(strstr(resp, "200 OK") != NULL);
  run_route_probe_eof(&a, "GET /health HTTP/1.1\r\nHost: llm.example.com.evil.com\r\n\r\n", resp, sizeof resp);
  CHECK(strstr(resp, "403 Forbidden") != NULL);
  run_route_probe_eof(&a, "GET /health HTTP/1.1\r\nHost: sub.llm.example.com\r\n\r\n", resp, sizeof resp);
  CHECK(strstr(resp, "403 Forbidden") != NULL);
  run_route_probe_eof(&a, "GET /health HTTP/1.1\r\nHost: llm.example.com:0\r\n\r\n", resp, sizeof resp);
  CHECK(strstr(resp, "403 Forbidden") != NULL);
  run_route_probe_eof(&a, "GET /health HTTP/1.1\r\nHost: llm.example.com:65536\r\n\r\n", resp, sizeof resp);
  CHECK(strstr(resp, "403 Forbidden") != NULL);
  run_route_probe_eof(&a, "GET /health HTTP/1.1\r\nHost: llm.example.com:\r\n\r\n", resp, sizeof resp);
  CHECK(strstr(resp, "403 Forbidden") != NULL);

  /* Pinned host:port: exact port only (case-insensitive host) */
  run_route_probe_eof(&a, "GET /health HTTP/1.1\r\nHost: PIN.EXAMPLE.COM:8443\r\n\r\n", resp, sizeof resp);
  CHECK(strstr(resp, "200 OK") != NULL);
  run_route_probe_eof(&a, "GET /health HTTP/1.1\r\nHost: pin.example.com\r\n\r\n", resp, sizeof resp);
  CHECK(strstr(resp, "403 Forbidden") != NULL);
  run_route_probe_eof(&a, "GET /health HTTP/1.1\r\nHost: pin.example.com:8091\r\n\r\n", resp, sizeof resp);
  CHECK(strstr(resp, "403 Forbidden") != NULL);

  /* Bracketed IPv6 bare vs pinned */
  run_route_probe_eof(&a, "GET /health HTTP/1.1\r\nHost: [FD00::1]\r\n\r\n", resp, sizeof resp);
  CHECK(strstr(resp, "200 OK") != NULL);
  run_route_probe_eof(&a, "GET /health HTTP/1.1\r\nHost: [fd00::1]:443\r\n\r\n", resp, sizeof resp);
  CHECK(strstr(resp, "200 OK") != NULL);
  run_route_probe_eof(&a, "GET /health HTTP/1.1\r\nHost: fd00::1\r\n\r\n", resp, sizeof resp);
  CHECK(strstr(resp, "403 Forbidden") != NULL);
  run_route_probe_eof(&a, "GET /health HTTP/1.1\r\nHost: [fd00::2]:9000\r\n\r\n", resp, sizeof resp);
  CHECK(strstr(resp, "200 OK") != NULL);
  run_route_probe_eof(&a, "GET /health HTTP/1.1\r\nHost: [fd00::2]\r\n\r\n", resp, sizeof resp);
  CHECK(strstr(resp, "403 Forbidden") != NULL);

  /* Loopback still works; disallowed Host with allowed Origin on OPTIONS still returns 403 */
  run_route_probe_eof(&a, "GET /health HTTP/1.1\r\nHost: localhost:8091\r\n\r\n", resp, sizeof resp);
  CHECK(strstr(resp, "200 OK") != NULL);
  run_route_probe_eof(&a,
                      "OPTIONS /v1/models HTTP/1.1\r\nHost: evil.example\r\nOrigin: https://ui.example.com\r\n\r\n",
                      resp, sizeof resp);
  CHECK(strstr(resp, "403 Forbidden") != NULL);

  /* Non-loopback with --allow-host enforces allowlist (never adds 0.0.0.0); without --allow-host allows any */
  a.loopback = false;
  snprintf(a.host_bound, sizeof a.host_bound, "0.0.0.0");
  run_route_probe_eof(&a, "GET /health HTTP/1.1\r\nHost: llm.example.com\r\n\r\n", resp, sizeof resp);
  CHECK(strstr(resp, "200 OK") != NULL);
  run_route_probe_eof(&a, "GET /health HTTP/1.1\r\nHost: 0.0.0.0:8091\r\n\r\n", resp, sizeof resp);
  CHECK(strstr(resp, "403 Forbidden") != NULL);
  run_route_probe_eof(&a, "GET /health HTTP/1.1\r\nHost: evil.example\r\n\r\n", resp, sizeof resp);
  CHECK(strstr(resp, "403 Forbidden") != NULL);
  a.n_allow_hosts = 0;
  run_route_probe_eof(&a, "GET /health HTTP/1.1\r\nHost: anything.example\r\n\r\n", resp, sizeof resp);
  CHECK(strstr(resp, "200 OK") != NULL);
  a.loopback = true;

  /* 4. x-api-key auth (case-insensitive header, constant-time, dup/empty/overlong, dual-header smuggling) */
  run_route_probe_eof(&a, "GET /v1/models HTTP/1.1\r\nHost: localhost\r\nx-api-key: sk-test-secret-123\r\n\r\n", resp,
                      sizeof resp);
  CHECK(strstr(resp, "200 OK") != NULL);
  run_route_probe_eof(&a, "GET /v1/models HTTP/1.1\r\nHost: localhost\r\nX-Api-Key: sk-test-secret-123\r\n\r\n", resp,
                      sizeof resp);
  CHECK(strstr(resp, "200 OK") != NULL);
  run_route_probe_eof(&a, "GET /v1/models HTTP/1.1\r\nHost: localhost\r\nx-api-key: Bearer sk-test-secret-123\r\n\r\n",
                      resp, sizeof resp);
  CHECK(strstr(resp, "401 Unauthorized") != NULL && strstr(resp, "WWW-Authenticate: Bearer") != NULL);
  run_route_probe_eof(&a, "GET /v1/models HTTP/1.1\r\nHost: localhost\r\nx-api-key: wrong\r\n\r\n", resp, sizeof resp);
  CHECK(strstr(resp, "401 Unauthorized") != NULL);
  run_route_probe_eof(&a, "GET /v1/models HTTP/1.1\r\nHost: localhost\r\nx-api-key:\r\n\r\n", resp, sizeof resp);
  CHECK(strstr(resp, "401 Unauthorized") != NULL);
  /* Duplicate x-api-key -> 401 even when both match */
  run_route_probe_eof(&a,
                      "GET /v1/models HTTP/1.1\r\nHost: localhost\r\nx-api-key: sk-test-secret-123\r\n"
                      "x-api-key: sk-test-secret-123\r\n\r\n",
                      resp, sizeof resp);
  CHECK(strstr(resp, "401 Unauthorized") != NULL);
  /* Both valid -> 200; mismatched companion or duplicate companion -> 401 */
  run_route_probe_eof(&a,
                      "GET /v1/models HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer sk-test-secret-123\r\n"
                      "x-api-key: sk-test-secret-123\r\n\r\n",
                      resp, sizeof resp);
  CHECK(strstr(resp, "200 OK") != NULL);
  run_route_probe_eof(&a,
                      "GET /v1/models HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer sk-test-secret-123\r\n"
                      "x-api-key: wrong\r\n\r\n",
                      resp, sizeof resp);
  CHECK(strstr(resp, "401 Unauthorized") != NULL);
  run_route_probe_eof(&a,
                      "GET /v1/models HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer wrong\r\n"
                      "x-api-key: sk-test-secret-123\r\n\r\n",
                      resp, sizeof resp);
  CHECK(strstr(resp, "401 Unauthorized") != NULL);
  run_route_probe_eof(&a,
                      "GET /v1/models HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer sk-test-secret-123\r\n"
                      "x-api-key:\r\n\r\n",
                      resp, sizeof resp);
  CHECK(strstr(resp, "401 Unauthorized") != NULL);
  /* Auth disabled: dummy x-api-key passes */
  a.api_key[0] = 0;
  run_route_probe_eof(&a, "GET /v1/models HTTP/1.1\r\nHost: localhost\r\nx-api-key: anything\r\n\r\n", resp,
                      sizeof resp);
  CHECK(strstr(resp, "200 OK") != NULL);
  pthread_mutex_destroy(&a.engine.mu);
  pthread_mutex_destroy(&a.engine.wmu);
  printf("  --allow-host validation/matching & x-api-key constant-time auth ok\n");
}

static void test_thinking_budget_request(void)
{
  const Dialect *ds = dialect_of("deepseek41", NULL, NULL);
  const Dialect *muse = dialect_of("muse-glimmer", NULL, NULL);
  assert(ds && muse);
  char err[OSMOS_ERR] = "";
  Request rq;
  const char *ok_cases[] = {
      "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"reasoning_budget_tokens\":256}",
      "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"thinking\":{\"type\":\"enabled\",\"budget_tokens\":128}}",
      "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"thinking\":{\"budget_tokens\":64}}",
      "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"reasoning_budget_tokens\":null}",
  };
  const unsigned want_b[] = {256, 128, 64, 0};
  for (size_t i = 0; i < sizeof ok_cases / sizeof *ok_cases; i++)
  {
    Json *b = json_parse(ok_cases[i], strlen(ok_cases[i]), err);
    assert(b && request_read(b, ds, false, false, 0, 1, 0, NULL, &rq, err));
    assert(rq.reasoning_budget_tokens == want_b[i] && rq.mode == CHAT_THINKING);
    request_free(&rq), json_free(b);
  }
  /* Muse-Glimmer accepts reasoning_budget_tokens alongside reasoning_effort */
  {
    const char *s = "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"reasoning_effort\":\"low\","
                    "\"reasoning_budget_tokens\":512}";
    Json *b = json_parse(s, strlen(s), err);
    assert(b && request_read(b, muse, false, false, 0, 1, 0, NULL, &rq, err));
    assert(rq.reasoning_budget_tokens == 512 && !strcmp(rq.level, "low"));
    request_free(&rq), json_free(b);
  }
  /* Fail-closed invalid & conflicting budget combinations */
  const char *bad_cases[] = {
      "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"reasoning_budget_tokens\":0}",
      "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"reasoning_budget_tokens\":-10}",
      "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"reasoning_budget_tokens\":1.5}",
      "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"reasoning_budget_tokens\":\"100\"}",
      "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"thinking\":{\"type\":\"enabled\",\"budget_tokens\":0}}",
      "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"thinking\":{\"type\":\"disabled\",\"budget_tokens\":100}}",
      "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"reasoning_effort\":\"none\",\"reasoning_budget_tokens\":64}",
      "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"chat_template_kwargs\":{\"enable_thinking\":false},\"reasoning_budget_tokens\":64}",
      "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"reasoning_budget_tokens\":64,\"thinking\":{\"type\":\"enabled\",\"budget_tokens\":64}}",
  };
  for (size_t i = 0; i < sizeof bad_cases / sizeof *bad_cases; i++)
  {
    Json *b = json_parse(bad_cases[i], strlen(bad_cases[i]), err);
    assert(b && !request_read(b, ds, false, false, 0, 1, 0, NULL, &rq, err) && err[0]);
    json_free(b);
  }
  /* prompt_hash_ids differentiates distinct budgets */
  const int32_t ids[] = {1, 2, 3};
  const Sampling samp = {0, 1, 0, 0, 0};
  const uint64_t h0 = prompt_hash_ids(ids, 3, &samp, 0, NULL, 0);
  const uint64_t h1 = prompt_hash_ids(ids, 3, &samp, 64, NULL, 0);
  const uint64_t h2 = prompt_hash_ids(ids, 3, &samp, 128, NULL, 0);
  assert(h0 != h1 && h1 != h2 && h0 != h2);
  printf("  thinking budget request validation & prompt hash ok\n");
}

static void test_anthropic_api(void)
{
  const Dialect *ds = dialect_of("deepseek41", NULL, NULL);
  const Dialect *muse = dialect_of("muse-glimmer", NULL, NULL);
  const Dialect *q4 = dialect_of("qwen4exp", "qwen4", NULL);
  assert(ds && muse && q4);
  char err[OSMOS_ERR] = "";
  Request rq;

  /* 1) System blocks + multi-turn assistant thinking/redacted_thinking/tool_use + user tool_result (first!) + text */
  {
    const char *s =
        "{"
        "\"model\":\"claude-sonnet-4-6\","
        "\"max_tokens\":256,"
        "\"system\":[{\"type\":\"text\",\"text\":\"Rule A.\",\"cache_control\":{\"type\":\"ephemeral\"}},"
        "            {\"type\":\"text\",\"text\":\"Rule B.\"}],"
        "\"thinking\":{\"type\":\"enabled\",\"budget_tokens\":64},"
        "\"output_config\":{\"effort\":\"max\"},"
        "\"metadata\":{\"user_id\":\"u1\"},"
        "\"service_tier\":\"auto\","
        "\"tools\":["
        "  {\"name\":\"read_file\",\"description\":\"Read\",\"input_schema\":{\"type\":\"object\",\"properties\":{\"p\":{\"type\":\"string\"}}},\"cache_control\":{\"type\":\"ephemeral\"}},"
        "  {\"type\":\"web_search_20250305\",\"name\":\"web_search\"}"
        "],"
        "\"messages\":["
        "  {\"role\":\"user\",\"content\":\"open main.c\"},"
        "  {\"role\":\"assistant\",\"content\":["
        "    {\"type\":\"thinking\",\"thinking\":\"let me inspect\",\"signature\":\"sig123\"},"
        "    {\"type\":\"redacted_thinking\",\"data\":\"opaque\"},"
        "    {\"type\":\"text\",\"text\":\"Reading file.\"},"
        "    {\"type\":\"tool_use\",\"id\":\"toolu_1\",\"name\":\"read_file\",\"input\":{\"p\":\"main.c\"}}"
        "  ]},"
        "  {\"role\":\"user\",\"content\":["
        "    {\"type\":\"text\",\"text\":\"Also check foo.h\"},"
        "    {\"type\":\"tool_result\",\"tool_use_id\":\"toolu_1\",\"is_error\":true,\"content\":\"not found\"}"
        "  ]}"
        "]}";
    Json *b = json_parse(s, strlen(s), err);
    assert(b && anthropic_request_read_with(b, q4, false, true, false, 0, 1, 0, 0, API_TREE_MAX, false, &rq, err));
    assert(rq.mode == CHAT_THINKING && rq.reasoning_budget_tokens == 64 && rq.max_tokens == 256);
    assert(!strcmp(rq.level, "xhigh")); /* max -> xhigh on Qwen4 */
    assert(rq.tools && rq.tools->type == JSON_ARRAY && rq.tools->n == 1); /* server tool skipped */
    /* Messages order: system, user, assistant, tool (FIRST!), user (SECOND!) */
    assert(rq.messages && rq.messages->n == 5);
    assert(!strcmp(json_str(rq.messages->item[0], "role"), "system"));
    assert(!strcmp(json_str(rq.messages->item[0], "content"), "Rule A.\n\nRule B."));
    assert(!strcmp(json_str(rq.messages->item[2], "reasoning_content"), "let me inspect"));
    assert(!strcmp(json_str(rq.messages->item[3], "role"), "tool"));
    assert(!strcmp(json_str(rq.messages->item[3], "tool_call_id"), "toolu_1"));
    assert(!strcmp(json_str(rq.messages->item[3], "content"), "Error: not found"));
    assert(!strcmp(json_str(rq.messages->item[4], "role"), "user"));
    assert(!strcmp(json_str(rq.messages->item[4], "content"), "Also check foo.h"));
    request_free(&rq), json_free(b);
  }

  /* 2) Omitted thinking: CHAT_PLAIN on DeepSeek/Qwen, CHAT_THINKING (level="low") on Muse-Glimmer */
  {
    const char *s = "{\"model\":\"claude-haiku-4-5\",\"max_tokens\":1,\"messages\":[{\"role\":\"user\",\"content\":\"ok\"}]}";
    Json *b = json_parse(s, strlen(s), err);
    assert(b && anthropic_request_read_with(b, ds, false, false, false, 0, 1, 0, 0, API_TREE_MAX, false, &rq, err));
    assert(rq.mode == CHAT_PLAIN && rq.reasoning_budget_tokens == 0);
    request_free(&rq);
    assert(anthropic_request_read_with(b, muse, false, false, false, 0, 1, 0, 0, API_TREE_MAX, false, &rq, err));
    assert(rq.mode == CHAT_THINKING && !strcmp(rq.level, "low"));
    request_free(&rq), json_free(b);
  }

  /* 3) tool_choice: none drops tools; count_tokens allows omitted max_tokens */
  {
    const char *s =
        "{\"model\":\"claude-sonnet-4-6\","
        "\"tools\":[{\"name\":\"f\",\"input_schema\":{\"type\":\"object\"}}],"
        "\"tool_choice\":{\"type\":\"none\"},"
        "\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}";
    Json *b = json_parse(s, strlen(s), err);
    assert(b && !anthropic_request_read_with(b, ds, false, false, false, 0, 1, 0, 0, API_TREE_MAX, false, &rq, err));
    assert(anthropic_request_read_with(b, ds, false, false, false, 0, 1, 0, 0, API_TREE_MAX, true, &rq, err));
    assert(rq.tools == NULL);
    request_free(&rq), json_free(b);
  }

  /* 4) Image inside tool_result translates to data: URL image_url part */
  {
    const char *s =
        "{\"model\":\"claude-sonnet-4-6\",\"max_tokens\":32,\"messages\":["
        "  {\"role\":\"user\",\"content\":\"see\"},"
        "  {\"role\":\"assistant\",\"content\":[{\"type\":\"tool_use\",\"id\":\"t1\",\"name\":\"shot\",\"input\":{}}]},"
        "  {\"role\":\"user\",\"content\":[{\"type\":\"tool_result\",\"tool_use_id\":\"t1\",\"content\":["
        "    {\"type\":\"text\",\"text\":\"captured\"},"
        "    {\"type\":\"image\",\"source\":{\"type\":\"base64\",\"media_type\":\"image/png\",\"data\":\"AAAA\"}}"
        "  ]}]}"
        "]}";
    Json *b = json_parse(s, strlen(s), err);
    assert(b && anthropic_request_read_with(b, q4, false, false, false, 0, 1, 0, 0, API_TREE_MAX, false, &rq, err));
    const Json *tm = rq.messages->item[2];
    const Json *tc = json_get(tm, "content");
    assert(tc && tc->type == JSON_ARRAY && tc->n == 2);
    assert(!strcmp(json_str(json_get(tc->item[1], "image_url"), "url"), "data:image/png;base64,AAAA"));
    request_free(&rq), json_free(b);
  }

  /* 4b) What Claude Code sends: role:"system" turns inside messages (string or text blocks, their place kept so the
     prompt before them stays the same), an effort-only one (no content: nothing rendered), and ToolSearch's
     tool_reference results; the same words whether the client sends the turn as a string or as blocks */
  {
    const char *fmt =
        "{\"model\":\"m\",\"max_tokens\":64,\"system\":\"Top.\",\"messages\":["
        "  {\"role\":\"user\",\"content\":\"hi\"},"
        "  {\"role\":\"system\",\"content\":%s},"
        "  {\"role\":\"system\",\"content\":[],\"output_config\":{\"effort\":\"low\"}},"
        "  {\"role\":\"assistant\",\"content\":[{\"type\":\"tool_use\",\"id\":\"t1\",\"name\":\"ToolSearch\",\"input\":{}}]},"
        "  {\"role\":\"user\",\"content\":[{\"type\":\"tool_result\",\"tool_use_id\":\"t1\",\"content\":["
        "    {\"type\":\"tool_reference\",\"tool_name\":\"WebFetch\"},{\"type\":\"tool_reference\",\"tool_name\":\"Edit\"}]}]}"
        "]}";
    const char *turns[] = {"\"Env.\"", "[{\"type\":\"text\",\"text\":\"Env.\",\"cache_control\":{\"type\":\"ephemeral\"}}]"};
    for (size_t t = 0; t < sizeof turns / sizeof *turns; t++)
    {
      char s[2048];
      snprintf(s, sizeof s, fmt, turns[t]);
      Json *b = json_parse(s, strlen(s), err);
      assert(b && anthropic_request_read_with(b, q4, false, false, false, 0, 1, 0, 0, API_TREE_MAX, false, &rq, err));
      assert(rq.messages->n == 5); /* system, user, the turn, assistant, tool */
      assert(!strcmp(json_str(rq.messages->item[1], "content"), "hi"));
      assert(!strcmp(json_str(rq.messages->item[2], "role"), "user"));
      assert(!strcmp(json_str(rq.messages->item[2], "content"), "<system-reminder>\nEnv.\n</system-reminder>"));
      assert(!strcmp(json_str(rq.messages->item[4], "content"), "Tool loaded: WebFetch\nTool loaded: Edit"));
      request_free(&rq), json_free(b);
    }
  }

  /* 4c) every effort word of the API (xhigh is Claude Code's --effort xhigh) reads on every dialect */
  {
    static const char *const words[] = {"low", "medium", "high", "xhigh", "max"};
    static const struct { const char *arch, *pre; } archs[] = {
        {"deepseek41", NULL}, {"qwen4exp", "qwen2"}, {"qwen4exp", "qwen4"}, {"lfm3", NULL}, {"minicpm5_moe", NULL},
        {"inkling2", NULL}, {"inkling2_loop", NULL}, {"mistral5", "tekken-num3"}, {"muse-glimmer", NULL}};
    for (size_t i = 0; i < sizeof archs / sizeof *archs; i++)
      for (size_t w = 0; w < sizeof words / sizeof *words; w++)
      {
        const Dialect *d = dialect_of(archs[i].arch, archs[i].pre, NULL);
        char s[256];
        snprintf(s, sizeof s,
                 "{\"model\":\"m\",\"max_tokens\":64,\"thinking\":{\"type\":\"adaptive\"},\"output_config\":{\"effort\":\"%s\"},"
                 "\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}", words[w]);
        Json *b = json_parse(s, strlen(s), err);
        const bool ok = d && b && anthropic_request_read_with(b, d, false, false, false, 0, 1, 0, 0, API_TREE_MAX, false, &rq, err);
        if (!ok)
          fprintf(stderr, "effort %s on %s: %s\n", words[w], archs[i].arch, err);
        assert(ok && rq.mode == CHAT_THINKING);
        request_free(&rq), json_free(b);
      }
  }

  /* 5) Fail-closed invalid inputs + tight budget OOM/budget-hit leak/double-free check */
  const char *bad_cases[] = {
      "{\"max_tokens\":10,\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}", /* missing model */
      "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}", /* missing max_tokens */
      "{\"model\":\"m\",\"max_tokens\":64,\"thinking\":{\"type\":\"enabled\",\"budget_tokens\":64},\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}",
      "{\"model\":\"m\",\"max_tokens\":64,\"thinking\":{\"type\":\"disabled\",\"budget_tokens\":10},\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}",
      "{\"model\":\"m\",\"max_tokens\":64,\"stop_sequences\":[\"END\"],\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}",
      "{\"model\":\"m\",\"max_tokens\":64,\"tool_choice\":{\"type\":\"any\"},\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}",
      "{\"model\":\"m\",\"max_tokens\":64,\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"image\",\"source\":{\"type\":\"url\",\"url\":\"https://x/y.png\"}}]}]}",
      "{\"model\":\"m\",\"max_tokens\":64,\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"image\",\"source\":{\"type\":\"base64\",\"media_type\":\"bad type\",\"data\":\"AA\"}}]}]}",
      "{\"model\":\"m\",\"max_tokens\":64,\"messages\":[{\"role\":\"user\",\"content\":\"hi\"},{\"role\":\"system\",\"content\":[{\"type\":\"tool_removal\"}]}]}",
      "{\"model\":\"m\",\"max_tokens\":64,\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"tool_result\",\"tool_use_id\":\"t\",\"content\":[{\"type\":\"tool_reference\"}]}]}]}",
      "{\"model\":\"m\",\"max_tokens\":64,\"output_config\":{\"effort\":\"huge\"},\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}",
      "{\"model\":\"m\",\"max_tokens\":64,\"output_config\":{\"format\":{\"type\":\"json_schema\"}},\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}",
  };
  for (size_t i = 0; i < sizeof bad_cases / sizeof *bad_cases; i++)
  {
    Json *b = json_parse(bad_cases[i], strlen(bad_cases[i]), err);
    assert(b && !anthropic_request_read_with(b, ds, false, false, false, 0, 1, 0, 0, API_TREE_MAX, false, &rq, err) && err[0]);
    json_free(b);
  }
  /* Sweep tiny tree_budgets on a rich payload to prove zero leaks/double-frees on every partial allocation failure */
  {
    const char *rich =
        "{\"model\":\"m\",\"max_tokens\":128,\"system\":[{\"type\":\"text\",\"text\":\"sys\"}],"
        "\"tools\":[{\"name\":\"f\",\"description\":\"d\",\"input_schema\":{\"type\":\"object\"}}],"
        "\"thinking\":{\"type\":\"enabled\",\"budget_tokens\":16},"
        "\"messages\":[{\"role\":\"user\",\"content\":\"a\"},{\"role\":\"system\",\"content\":\"env\"},"
        "{\"role\":\"user\",\"content\":[{\"type\":\"text\",\"text\":\"hi\"},"
        "{\"type\":\"image\",\"source\":{\"type\":\"base64\",\"media_type\":\"image/png\",\"data\":\"AAAA\"}}]},"
        "{\"role\":\"assistant\",\"content\":[{\"type\":\"thinking\",\"thinking\":\"t\"},"
        "{\"type\":\"tool_use\",\"id\":\"c1\",\"name\":\"f\",\"input\":{\"x\":1}}]},"
        "{\"role\":\"user\",\"content\":[{\"type\":\"tool_result\",\"tool_use_id\":\"c1\",\"content\":\"ok\"}]}]}";
    Json *b = json_parse(rich, strlen(rich), err);
    assert(b);
    for (size_t lim = 64; lim <= 4096; lim += 64)
    {
      if (anthropic_request_read_with(b, q4, false, false, false, 0, 1, 0, 0, lim, false, &rq, err))
        request_free(&rq);
    }
    json_free(b);
  }

  /* 6) Route-level Anthropic error envelopes on 401/403/404/405/413 */
  {
    Api a;
    memset(&a, 0, sizeof a);
    a.loopback = true;
    a.body_max = 1024;
    snprintf(a.api_key, sizeof a.api_key, "anth-secret");
    char resp[4096];
    run_route_probe_eof(&a, "POST /v1/messages HTTP/1.1\r\nHost: localhost\r\nx-api-key: wrong\r\nContent-Length: 2\r\n\r\n{}",
                        resp, sizeof resp);
    assert(strstr(resp, "401 ") && strstr(resp, "\"type\": \"error\"") && strstr(resp, "\"authentication_error\""));
    run_route_probe_eof(&a, "POST /v1/messages HTTP/1.1\r\nHost: evil.example\r\nx-api-key: anth-secret\r\nContent-Length: 2\r\n\r\n{}",
                        resp, sizeof resp);
    assert(strstr(resp, "403 ") && strstr(resp, "\"type\": \"error\"") && strstr(resp, "\"permission_error\""));
    run_route_probe_eof(&a, "GET /v1/messages HTTP/1.1\r\nHost: localhost\r\nx-api-key: anth-secret\r\n\r\n",
                        resp, sizeof resp);
    assert(strstr(resp, "405 ") && strstr(resp, "Allow: POST") && strstr(resp, "\"type\": \"error\""));
    run_route_probe_eof(&a, "POST /v1/messages HTTP/1.1\r\nHost: localhost\r\nx-api-key: anth-secret\r\nContent-Length: 999999999\r\n\r\n",
                        resp, sizeof resp);
    assert(strstr(resp, "413 ") && strstr(resp, "\"type\": \"error\"") && strstr(resp, "\"request_too_large\""));
    run_route_probe_eof(&a, "POST /v1/messages/unknown HTTP/1.1\r\nHost: localhost\r\nx-api-key: anth-secret\r\nContent-Length: 2\r\n\r\n{}",
                        resp, sizeof resp);
    assert(strstr(resp, "404 ") && strstr(resp, "\"type\": \"error\"") && strstr(resp, "\"not_found_error\""));
  }
  /* 7) Prompt-opened thinking detection prevents stray </think> on pre-closed assistant continuations */
  {
    Tokenizer *tok = make_synth_ds_tokenizer();
    const int32_t id_open = tokenizer_find(tok, "<think>");
    const int32_t id_close = tokenizer_find(tok, "</think>");
    assert(id_open >= 0 && id_close >= 0);
    const int32_t opened_ids[] = {10, 11, id_open};
    const int32_t opened_nl_ids[] = {10, 11, id_open, 12};
    const int32_t prefill_ids[] = {10, id_open, 20, id_close, 30, 31};
    const int32_t sys_only_ids[] = {10, 11, 12};
    assert(dialect_prompt_opened_think(ds, tok, opened_ids, 3));
    assert(dialect_prompt_opened_think(ds, tok, opened_nl_ids, 4));
    assert(!dialect_prompt_opened_think(ds, tok, prefill_ids, 6));
    assert(!dialect_prompt_opened_think(ds, tok, sys_only_ids, 3));
    tokenizer_destroy(tok);
  }
  printf("  Anthropic /v1/messages translation, budget-oom safety, prompt-open & error envelopes ok\n");
}

int main(void)
{
  printf("[test_api_safety] start\n");
  test_a1_reply_message_oom_no_uaf();
  test_a4_linger_nonblock_bounded();
  test_a8_http_head_hardening();
  test_a9_config_hardening();
  test_a9_request_hardening();
  test_a10_image_ergonomics();
  test_a10_loop_hardening();
  test_a10_answer_hardening();
  test_0313_auth_and_argv_scrub();
  test_0313_preroute_and_dead_engine();
  test_0313_prompt_defuse_mark_and_cow();
  test_0313_engine_wedged_quit_and_metrics();
  test_0313_server_joinable_shutdown();
  test_0352_api_hardening();
  test_0355_m5_api_hardening();
  test_0370_dense_quant_config();
  test_0360_parser_and_api_sweep();
  test_0362_dialect_and_part_contracts();
  test_0362_openai_compat_and_http();
  test_0370_adapter_config();
  test_0371_cache_prompt();
  test_allow_host_and_x_api_key();
  test_thinking_budget_request();
  test_anthropic_api();
  printf("[test_api_safety] ok\n");
  return 0;
}
