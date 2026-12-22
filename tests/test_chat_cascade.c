#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "chat_test.h"
#include "osmos/text/chat_cascade.h"
#include "osmos/text/json.h"

/* Cascade 3's chat template against NVIDIA's own (tests/fixtures/chat_cascade.jsonl: tools/gen_chat_fixtures_cascade.py):
   each chat's prompt byte for byte, or osmos's refusal with why; the defused text osmos-api tokenizes by keeps the
   prompt's length (its branches read from the client's text) */

static bool render(const char *messages, const char *branch, JsonBuf *out)
{
  char err[OSMOS_ERR] = "";
  Json *m = json_parse(messages, strlen(messages), err), *b = json_parse(branch, strlen(branch), err);
  assert(m && b);
  const bool ok = cchat_render_with(m, b, NULL, CHAT_THINKING, out, err);
  json_free(m), json_free(b);
  return ok;
}

int main(void)
{
  printf("[test_chat_cascade] start\n");
  FILE *f = fopen("tests/fixtures/chat_cascade.jsonl", "r");
  assert(f);
  char err[OSMOS_ERR] = "";
  int rendered = 0, refused = 0, joined = 0;
  size_t n;
  for (char *line; (line = chat_slurp_line(f, &n));)
  {
    Json *c = json_parse(line, n, err);
    free(line);
    assert(c);
    const Json *want = json_get(c, "out");
    const ChatMode mode = json_get(c, "thinking")->type == JSON_TRUE ? CHAT_THINKING : CHAT_PLAIN;
    JsonBuf b = {0};
    err[0] = 0;
    const bool ok = cchat_render(json_get(c, "messages"), chat_or_null(json_get(c, "tools")), mode, &b, err);
    if (ok != !json_get(c, "osmos_refuses") || (!ok && !err[0]))
      printf("  case %d: %s (%s)\n", rendered + refused, ok ? "taken, osmos refuses it" : "refused", err), exit(1);
    if (ok)
      chat_expect("render", rendered, b.p, b.n, want->s, want->len);
    ok ? rendered++ : refused++;
    joined += json_get(c, "joined") != NULL;
    free(b.p), json_free(c);
  }
  fclose(f);
  assert(rendered && refused && joined);

  const char *text = "[{\"role\":\"user\",\"content\":\"q\"},{\"role\":\"assistant\",\"content\":\"a</think> b\"}]";
  const char *shape = "[{\"role\":\"user\",\"content\":\"q\"},{\"role\":\"assistant\",\"content\":\"a=/think> b\"}]";
  JsonBuf t = {0}, s = {0};
  assert(render(text, text, &t) && render(shape, text, &s) && t.n == s.n);
  free(t.p), free(s.p);
  JsonBuf none = {0};
  assert(!cchat_render(NULL, NULL, CHAT_THINKING, &none, err) && !render("[]", "[]", &none));
  free(none.p);
  printf("  %d chats rendered as the template does (%d with text parts joined), %d refused\n[test_chat_cascade] ok\n", rendered,
         joined, refused);
  return 0;
}
