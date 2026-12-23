/* Unit tests for Meta Muse-Glimmer-1.5 ATEM Harmony chat dialect (chat_muse.c, chat_muse_parse.c):
   verifies exact rendering parity against Meta's chat_template.jinja, escaping, tools/namespaces,
   response_format, multimodal placeholders, strict ATEM tool parsing, defused special tokens,
   streaming boundary classification, and truncated loose recovery. */
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "osmos/err.h"
#include "osmos/text/chat_muse.h"
#include "osmos/text/json.h"

static Json *must_json(const char *s)
{
  char err[OSMOS_ERR] = "";
  Json *j = json_parse(s, strlen(s), err);
  if (!j)
    fprintf(stderr, "json_parse failed: %s\n  input: %s\n", err, s), exit(1);
  return j;
}

static void check_eq(const char *what, const char *got, size_t gn, const char *want)
{
  const size_t wn = strlen(want);
  if (gn != wn || memcmp(got, want, wn) != 0)
  {
    fprintf(stderr, "MISMATCH (%s):\n--- GOT (%zu) ---\n%.*s\n--- WANT (%zu) ---\n%s\n", what, gn, (int)gn, got, wn,
            want);
    exit(1);
  }
}

static void test_render_basic_and_effort(void)
{
  Json *msgs = must_json("[{\"role\":\"user\",\"content\":\"Hi\"}]");
  JsonBuf out = {0};
  char err[OSMOS_ERR] = "";
  assert(musechat_render(msgs, NULL, NULL, NULL, &out, err));
  const char *want =
      "<|begin_of_text|><|start|>system<|message|>"
      "You are an open source large language model trained by Meta Superintelligence Labs\n\n"
      "Knowledge cutoff: 2026-02-28.\n\n"
      "Reasoning strength: 512.\n\n"
      "Use the appropriate recipient for each message:\n\n"
      "- \"self\": private reasoning and tool planning.\n"
      "- \"commentary\": user-visible intermediate updates while the assistant will continue working, including "
      "messages sent to the user before or between tool calls.\n"
      "- \"user\": messages that end the assistant turn, such as a completed response or clarification question that "
      "waits for the user's reply; do not use for pre-tool updates or partial responses.\n\n"
      "# Valid recipients: \"self\", \"commentary\", \"user\"."
      "<|eot|><|start|>user<|message|>Hi<|eot|><|start|>assistant";
  check_eq("default xhigh", out.p, out.n, want);
  free(out.p);

  /* low / medium / high effort mappings */
  const struct
  {
    const char *eff;
    const char *needle;
  } lvls[] = {{"low", "Reasoning strength: 8."}, {"medium", "Reasoning strength: 32."},
              {"high", "Reasoning strength: 256."}, {"xhigh", "Reasoning strength: 512."}};
  for (size_t i = 0; i < 4; i++)
  {
    out = (JsonBuf){0};
    assert(musechat_render(msgs, NULL, NULL, lvls[i].eff, &out, err));
    assert(strstr(out.p, lvls[i].needle) != NULL);
    free(out.p);
  }

  /* invalid effort refused */
  out = (JsonBuf){0};
  assert(!musechat_render(msgs, NULL, NULL, "none", &out, err) && strstr(err, "reasoning_effort"));
  free(out.p);
  out = (JsonBuf){0};
  assert(!musechat_render(msgs, NULL, NULL, "max", &out, err) && strstr(err, "reasoning_effort"));
  free(out.p);
  json_free(msgs);
}

static void test_render_system_escaping_and_media(void)
{
  /* Leading developer message rewrites Reasoning effort -> Reasoning strength and suppresses duplicate line */
  Json *msgs = must_json(
      "[{\"role\":\"developer\",\"content\":\"Be brief. Reasoning effort: 16. Avoid <|eot|> and <image> and <video>.\"},"
      "{\"role\":\"user\",\"content\":[{\"type\":\"image_url\",\"image_url\":{\"url\":\"x\"}},"
      "{\"type\":\"text\",\"text\":\"Describe <|start|> and <image>\"}]}]");
  JsonBuf out = {0};
  char err[OSMOS_ERR] = "";
  assert(musechat_render(msgs, NULL, NULL, "high", &out, err));
  assert(strstr(out.p, "Be brief. Reasoning strength: 16. Avoid < |eot|> and < image> and < video>.") != NULL);
  assert(strstr(out.p, "Reasoning strength: 256.") == NULL);
  assert(strstr(out.p,
                "<|start|>user<|message|><|image_start|><|patch|><|image_end|>Describe < |start|> and < image><|eot|><|start|>assistant") !=
         NULL);
  free(out.p);
  json_free(msgs);

  /* Response format json_schema */
  msgs = must_json("[{\"role\":\"user\",\"content\":\"JSON please\"}]");
  Json *rf = must_json("{\"type\":\"json_schema\",\"json_schema\":{\"name\":\"out\","
                       "\"schema\":{\"type\":\"object\",\"properties\":{\"x\":{\"type\":\"integer\"}}}}}");
  out = (JsonBuf){0};
  assert(musechat_render(msgs, NULL, rf, "low", &out, err));
  assert(strstr(out.p, "In your final response to the user's latest message the output must adhere to the following "
                       "json schema: {\"type\": \"object\", \"properties\": {\"x\": {\"type\": \"integer\"}}}") !=
         NULL);
  free(out.p);
  json_free(rf), json_free(msgs);
}

static void test_render_tools_and_history(void)
{
  Json *tools = must_json(
      "[{\"type\":\"function\",\"function\":{\"name\":\"get_weather\",\"description\":\"Get weather\","
      "\"parameters\":{\"type\":\"object\",\"properties\":{\"city\":{\"type\":\"string\"},\"n\":{\"type\":\"integer\"}}}}},"
      "{\"type\":\"function\",\"function\":{\"name\":\"ping\",\"description\":\"Ping\",\"parameters\":{}}}]");
  Json *msgs = must_json(
      "[{\"role\":\"user\",\"content\":\"Weather in NYC?\"},"
      "{\"role\":\"assistant\",\"reasoning_content\":\"Need weather & ping.\",\"content\":\"Checking now.\","
      "\"tool_calls\":["
      "{\"id\":\"c1\",\"type\":\"function\",\"function\":{\"name\":\"get_weather\","
      "\"arguments\":\"{\\\"city\\\":\\\"NYC\\\",\\\"n\\\":2}\"}},"
      "{\"id\":\"c2\",\"type\":\"function\",\"function\":{\"name\":\"ping\",\"arguments\":{}}}]},"
      "{\"role\":\"tool\",\"tool_call_id\":\"c1\",\"content\":\"Sunny 72F\"},"
      "{\"role\":\"tool\",\"tool_call_id\":\"c2\",\"content\":\"pong\"}]");
  JsonBuf out = {0};
  char err[OSMOS_ERR] = "";
  assert(musechat_render(msgs, tools, NULL, "medium", &out, err));

  /* additionalProperties: false auto-inserted */
  assert(strstr(out.p, "\"additionalProperties\": false}") != NULL);
  assert(strstr(out.p, "{\"type\": \"object\", \"properties\": {}, \"additionalProperties\": false}") != NULL);
  assert(strstr(out.p, "# Valid recipients: \"self\", \"commentary\", \"[func_name] (e.g., get_weather)\", \"user\".") !=
         NULL);
  /* Assistant reasoning + commentary + 2 ATEM calls (eom between calls, eot after last) */
  assert(strstr(out.p, "<|start|>assistant to=self<|message|>Need weather & ping.<|eom|>"
                       "<|start|>assistant to=commentary<|message|>Checking now.<|eom|>"
                       "<|start|>assistant to=get_weather<|message|><atem:function_calls>\n"
                       "<atem:invoke name=\"get_weather\">\n"
                       "<atem:parameter name=\"city\">NYC</atem:parameter>\n"
                       "<atem:parameter name=\"n\">2</atem:parameter>\n"
                       "</atem:invoke>\n</atem:function_calls><|eom|>"
                       "<|start|>assistant to=ping<|message|><atem:function_calls>\n"
                       "<atem:invoke name=\"ping\">\n"
                       "</atem:invoke>\n</atem:function_calls><|eot|>") != NULL);
  /* Tool responses resolved via tool_call_id -> function name */
  assert(strstr(out.p, "<|start|>tool get_weather<|message|><tool_output name=\"get_weather\">\n"
                       "Sunny 72F\n</tool_output><|eot|>"
                       "<|start|>tool ping<|message|><tool_output name=\"ping\">\n"
                       "pong\n</tool_output><|eot|><|start|>assistant") != NULL);
  free(out.p);
  json_free(msgs), json_free(tools);

  /* Tool message missing both name and tool_call_id refused */
  msgs = must_json("[{\"role\":\"tool\",\"content\":\"x\"}]");
  out = (JsonBuf){0};
  assert(!musechat_render(msgs, NULL, NULL, NULL, &out, err) && err[0]);
  free(out.p);
  json_free(msgs);
}

static void test_parse_blocks_and_atem(void)
{
  Json *tools = must_json(
      "[{\"type\":\"function\",\"function\":{\"name\":\"search\",\"parameters\":{\"type\":\"object\","
      "\"properties\":{\"q\":{\"type\":\"string\"},\"limit\":{\"type\":\"integer\"},\"exact\":{\"type\":\"boolean\"},"
      "\"tags\":{\"type\":\"array\"},\"code\":{\"type\":\"string\"}}}}}]");

  /* 1. Reasoning + final user answer */
  const char *c1 = " to=self<|message|>Let me think.<|eom|><|start|>assistant to=user<|message|>Paris.<|eot|>";
  JsonBuf out = {0};
  char err[OSMOS_ERR] = "";
  assert(musechat_parse(c1, strlen(c1), NULL, &out, err));
  Json *j = must_json(out.p);
  assert(!strcmp(json_str(j, "reasoning_content"), "Let me think."));
  assert(!strcmp(json_str(j, "content"), "Paris."));
  assert(json_get(j, "tool_calls")->n == 0);
  json_free(j), free(out.p);

  /* 2. Reasoning + commentary + parallel ATEM calls with raw XML chars, preserved spaces, and schema types */
  const char *c2 =
      " to=self<|message|>Plan calls.<|eom|>"
      "<|start|>assistant to=commentary<|message|>Searching...<|eom|>"
      "<|start|>assistant to=search<|message|><atem:function_calls>\n"
      "<atem:invoke name=\"search\">\n"
      "<atem:parameter name=\"q\">  padded \"123\"  </atem:parameter>\n"
      "<atem:parameter name=\"limit\">5</atem:parameter>\n"
      "<atem:parameter name=\"exact\">true</atem:parameter>\n"
      "<atem:parameter name=\"tags\">[\"a\", \"b\"]</atem:parameter>\n"
      "<atem:parameter name=\"code\">if a < b && c > d:\n    return \"ok\"</atem:parameter>\n"
      "</atem:invoke>\n</atem:function_calls><|eom|>"
      "<|start|>assistant to=search<|message|><atem:function_calls>\n"
      "<atem:invoke name=\"search\">\n"
      "<atem:parameter name=\"q\">second</atem:parameter>\n"
      "</atem:invoke>\n</atem:function_calls><|eot|>";
  out = (JsonBuf){0};
  assert(musechat_parse(c2, strlen(c2), tools, &out, err));
  j = must_json(out.p);
  assert(!strcmp(json_str(j, "reasoning_content"), "Plan calls."));
  assert(!strcmp(json_str(j, "content"), "Searching..."));
  const Json *tcs = json_get(j, "tool_calls");
  assert(tcs && tcs->n == 2);
  const Json *fn0 = json_get(tcs->item[0], "function");
  assert(!strcmp(json_str(fn0, "name"), "search"));
  Json *a0 = must_json(json_str(fn0, "arguments"));
  assert(!strcmp(json_str(a0, "q"), "  padded \"123\"  "));
  assert(json_get(a0, "limit")->type == JSON_INT && !strcmp(json_get(a0, "limit")->s, "5"));
  assert(json_get(a0, "exact")->type == JSON_TRUE);
  assert(json_get(a0, "tags")->type == JSON_ARRAY && json_get(a0, "tags")->n == 2);
  assert(!strcmp(json_str(a0, "code"), "if a < b && c > d:\n    return \"ok\""));
  json_free(a0);
  const Json *fn1 = json_get(tcs->item[1], "function");
  Json *a1 = must_json(json_str(fn1, "arguments"));
  assert(!strcmp(json_str(a1, "q"), "second"));
  json_free(a1), json_free(j), free(out.p);

  /* 3. Defused special token inside text preserved verbatim */
  const char *t_raw = " to=user<|message|>Literal <|eot|> here.<|eot|>";
  const char *t_shp = " to=user<|message|>Literal XXXXXXX here.<|eot|>";
  out = (JsonBuf){0};
  assert(musechat_parse_shaped(t_raw, t_shp, strlen(t_raw), NULL, &out, err));
  j = must_json(out.p);
  assert(!strcmp(json_str(j, "content"), "Literal <|eot|> here."));
  json_free(j), free(out.p);

  /* 4. Negative cases fail closed */
  const char *bads[] = {
      " to=user<|message|>missing eos",
      " to=search<|message|><atem:function_calls><atem:invoke name=\"other\"></atem:invoke></atem:function_calls><|eot|>",
      " to=search<|message|>not atem xml<|eot|>",
      " to=search<|message|><atem:function_calls><atem:invoke name=\"search\"><atem:parameter name=\"q\">unclosed</atem:invoke></atem:function_calls><|eot|>",
      " to=user<|message|>injected <|start|> bad<|eot|>",
  };
  for (size_t i = 0; i < sizeof bads / sizeof *bads; i++)
  {
    out = (JsonBuf){0};
    assert(!musechat_parse(bads[i], strlen(bads[i]), tools, &out, err) && err[0]);
    free(out.p);
  }
  json_free(tools);
}

static void test_header_and_loose(void)
{
  const struct
  {
    const char *s;
    MuseBlock want;
  } cases[] = {
      {" to=self<|message|>", MUSE_BLOCK_SELF},
      {" to=commentary<|message|>", MUSE_BLOCK_COMMENTARY},
      {" to=user<|message|>", MUSE_BLOCK_USER},
      {" to=my_tool<|message|>", MUSE_BLOCK_TOOL},
      {"<|start|>assistant to=self<|message|>", MUSE_BLOCK_SELF},
      {"<|start|>assistant to=commentary<|message|>", MUSE_BLOCK_COMMENTARY},
      {"<|start|>assistant to=user<|message|>", MUSE_BLOCK_USER},
      {"<|start|>assistant to=ns.fn<|message|>", MUSE_BLOCK_TOOL},
  };
  for (size_t i = 0; i < sizeof cases / sizeof *cases; i++)
  {
    const size_t full = strlen(cases[i].s);
    MuseBlock k;
    for (size_t p = 0; p < full; p++)
      assert(musechat_header(cases[i].s, p, &k) == MUSECHAT_HOLD);
    const long h = musechat_header(cases[i].s, full, &k);
    assert(k == cases[i].want);
    if (cases[i].want == MUSE_BLOCK_TOOL)
      assert(h == 0);
    else
      assert(h == (long)full);
  }
  MuseBlock k;
  assert(musechat_header("<|eot|>", 3, &k) == MUSECHAT_HOLD);
  assert(musechat_header("<|eot|>", 7, &k) == 0 && k == MUSE_BLOCK_END);
  assert(musechat_header("<|end_of_text|>", 5, &k) == MUSECHAT_HOLD);
  assert(musechat_header("<|end_of_text|>", 15, &k) == 0 && k == MUSE_BLOCK_END);

  /* Loose recovery on truncated completion */
  const char *trunc = " to=self<|message|>Thinking...<|eom|><|start|>assistant to=user<|message|>Partial ans";
  JsonBuf out = {0};
  musechat_loose(trunc, trunc, strlen(trunc), &out);
  Json *j = must_json(out.p);
  assert(!strcmp(json_str(j, "reasoning_content"), "Thinking..."));
  assert(!strcmp(json_str(j, "content"), "Partial ans"));
  json_free(j), free(out.p);
}

/* osmos-api's shape render: every string's special token defused ('<' -> '=', tokenizer_defuse's flip) and rendered
   with the client's own strings as its branch. The template's escapes must land on the text render's bytes: one
   length, differing only at each defused '<' (else the API refuses any request whose strings hold a special token) */
static char *defuse_specials(const char *src, size_t *n_flipped)
{
  static const char *const specials[] = {"<|start|>", "<|eot|>", "<|eom|>", "<|patch|>", "<|message|>", NULL};
  char *d = strdup(src);
  *n_flipped = 0;
  for (int k = 0; specials[k]; k++)
    for (char *at = strstr(d, specials[k]); at; at = strstr(at + 1, specials[k]))
      *at = '=', (*n_flipped)++;
  return d;
}

static void test_shape_render_aligned(void)
{
  const char *msgs_src =
      "[{\"role\":\"system\",\"content\":\"sys <|start|>x\"},"
      "{\"role\":\"user\",\"content\":[{\"type\":\"text\",\"text\":\"a <|eot|>b\"},{\"type\":\"text\",\"text\":\"<\"},"
      "{\"type\":\"text\",\"text\":\"|eom|> c\"}],\"render_timestamp\":true,\"timestamp\":\"t<|eot|>\"},"
      "{\"role\":\"assistant\",\"reasoning_content\":\"r <|message|>\",\"content\":\"k <|start|>\","
      "\"tool_calls\":[{\"id\":\"c1\",\"type\":\"function\",\"function\":{\"name\":\"f<|eom|>\","
      "\"arguments\":{\"q<|eot|>\":\"v <|start|> w\",\"o\":{\"n\":\"<|patch|>\"}}}}]},"
      "{\"role\":\"tool\",\"tool_call_id\":\"c1\",\"content\":\"out <|eot|>\"},"
      "{\"role\":\"user\",\"content\":\"go <|patch|>\"}]";
  const char *tools_src =
      "[{\"type\":\"function\",\"function\":{\"name\":\"f<|eom|>\",\"description\":\"d <|start|>\","
      "\"parameters\":{\"type\":\"object\",\"properties\":{\"q<|eot|>\":{\"type\":\"string\",\"description\":\"<|eom|>\"}}}}},"
      "{\"type\":\"namespace\",\"name\":\"ns<|eot|>\",\"description\":\"n <|start|>\",\"defer_loading\":true,"
      "\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"g<|eom|>\",\"description\":\"gd\"}}]},"
      "{\"type\":\"namespace\",\"name\":\"a<|eot|>\",\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"h\"}}]}]";
  size_t fm = 0, ft = 0;
  char *msgs_def = defuse_specials(msgs_src, &fm), *tools_def = defuse_specials(tools_src, &ft);
  /* the API defuses a content array's parts joined: the seam's "<" + "|eom|>" flips the first part's '<' */
  char *seam = strstr(msgs_def, "\"text\":\"<\"");
  assert(seam);
  seam[8] = '=';
  Json *m = must_json(msgs_src), *t = must_json(tools_src), *md = must_json(msgs_def), *td = must_json(tools_def);
  JsonBuf text = {0}, shape = {0}, blind = {0};
  char err[OSMOS_ERR] = "";
  assert(musechat_render(m, t, NULL, NULL, &text, err));
  assert(musechat_render_with(md, m, td, t, NULL, NULL, NULL, &shape, err));
  assert(shape.n == text.n);
  size_t diff = 0;
  for (size_t i = 0; i < text.n; i++)
    if (text.p[i] != shape.p[i])
      assert(text.p[i] == '<' && shape.p[i] == '='), diff++;
  assert(diff > 0 && fm && ft);
  /* every kind of string keeps its defused byte, escaped at the text's place: content, a part, the timestamp, the
     reasoning, a call's header and argument, a tool's output, description, schema, and a namespace's recipient */
  static const char *const kept[] = {"sys = |start|>x", "a = |eot|>b", "[t= |eot|>] ", "r = |message|>",
                                     "to=f= |eom|>", "<|start|>tool f= |eom|>", "v = |start|> w",
                                     "\"n\": \"= |patch|>\"", "out = |eot|>", "d = |start|>",
                                     "\"description\": \"= |eom|>\"", "\"ns= |eot|>.*\"", "k = |start|>",
                                     "go = |patch|>", NULL};
  for (int k = 0; kept[k]; k++)
    if (!strstr(shape.p, kept[k]))
      fprintf(stderr, "shape lacks %s\n%.*s\n", kept[k], (int)shape.n, shape.p), exit(1);
  /* the strings' tokens are text in the render, escaped: only the renderer's own frame says <|start|> */
  assert(strstr(text.p, "sys < |start|>x") && strstr(text.p, "a < |eot|>b") && strstr(text.p, "go < |patch|>"));
  /* the seam ("<" + "|eom|>" across two parts) is not escaped by either render: the shape alone tells it is text */
  assert(strstr(text.p, "<|eom|> c") && strstr(shape.p, "=|eom|> c"));
  /* without the branch the escapes follow the defused text: a different length (the API's refusal) */
  assert(musechat_render_with(md, md, td, td, NULL, NULL, NULL, &blind, err));
  assert(blind.n != text.n);
  free(text.p), free(shape.p), free(blind.p);
  json_free(m), json_free(t), json_free(md), json_free(td), free(msgs_def), free(tools_def);
}

/* a video part: no vision placeholder the model reads (as Qwen's): refused, never a bare <|video|> */
static void test_video_refused(void)
{
  Json *m = must_json("[{\"role\":\"user\",\"content\":[{\"type\":\"video_url\",\"video_url\":{\"url\":\"x\"}},"
                      "{\"type\":\"text\",\"text\":\"hi\"}]}]");
  JsonBuf out = {0};
  char err[OSMOS_ERR] = "";
  assert(!musechat_render(m, NULL, NULL, NULL, &out, err) && strstr(err, "a video"));
  free(out.p), json_free(m);
}

/* a turn is [self] [commentary] call...call: a said or reasoning block past a call is refused (the stream stops at
   the first call), calls past a call parse */
static void test_parse_block_after_call(void)
{
  const char *call = "<|start|>assistant to=search<|message|><atem:function_calls>\n<atem:invoke name=\"search\">\n"
                     "<atem:parameter name=\"q\">z</atem:parameter>\n</atem:invoke>\n</atem:function_calls>";
  const char *tails[] = {"<|eom|><|start|>assistant to=user<|message|>B<|eot|>",
                         "<|eom|><|start|>assistant to=commentary<|message|>B<|eot|>",
                         "<|eom|><|start|>assistant to=self<|message|>R<|eot|>"};
  char buf[1024];
  char err[OSMOS_ERR] = "";
  for (size_t i = 0; i < 3; i++)
  {
    snprintf(buf, sizeof buf, " to=commentary<|message|>A<|eom|>%s%s", call, tails[i]);
    JsonBuf out = {0};
    assert(!musechat_parse(buf, strlen(buf), NULL, &out, err) && strstr(err, "past a tool call"));
    free(out.p);
  }
  snprintf(buf, sizeof buf, " to=commentary<|message|>A<|eom|>%s<|eom|>%s<|eot|>", call, call);
  JsonBuf out = {0};
  assert(musechat_parse(buf, strlen(buf), NULL, &out, err));
  Json *j = must_json(out.p);
  const Json *tcs = json_get(j, "tool_calls");
  assert(!strcmp(json_str(j, "content"), "A") && tcs && tcs->n == 2);
  json_free(j), free(out.p);
}

int main(void)
{
  printf("[test_chat_muse] start\n");
  test_render_basic_and_effort();
  test_render_system_escaping_and_media();
  test_render_tools_and_history();
  test_parse_blocks_and_atem();
  test_header_and_loose();
  test_shape_render_aligned();
  test_video_refused();
  test_parse_block_after_call();
  /* 0.35.2: defused recipient, mismatched reasoning NULL safety, NUL-safe namespace recipients,
     duplicate/unclosed ATEM parameter rejection */
  {
    char err[OSMOS_ERR] = "";
    /* 1. assistant recipient must emit defused m field guided by bm */
    Json *mr = must_json("[{\"role\":\"user\",\"content\":\"q\"},{\"role\":\"assistant\",\"recipient\":\"r<|eot|>\",\"content\":\"x\"}]");
    Json *md = must_json("[{\"role\":\"user\",\"content\":\"q\"},{\"role\":\"assistant\",\"recipient\":\"r=|eot|>\",\"content\":\"x\"}]");
    JsonBuf rt = {0}, rs = {0};
    assert(musechat_render(mr, NULL, NULL, NULL, &rt, err));
    assert(musechat_render_with(md, mr, NULL, NULL, NULL, NULL, NULL, &rs, err));
    assert(rs.n == rt.n && strstr(rs.p, "to=r= |eot|>") && !strstr(rs.p, "to=r< |eot|>"));
    free(rt.p), free(rs.p), json_free(mr), json_free(md);

    /* 1b. response_format defusal guided by bresponse_format keeps equal length and defused byte */
    Json *um = must_json("[{\"role\":\"user\",\"content\":\"q\"}]");
    Json *rfr = must_json("{\"type\":\"json_schema\",\"json_schema\":{\"schema\":{\"description\":\"<|eot|>\"}}}");
    Json *rfd = must_json("{\"type\":\"json_schema\",\"json_schema\":{\"schema\":{\"description\":\"=|eot|>\"}}}");
    JsonBuf rft = {0}, rfs = {0};
    assert(musechat_render(um, NULL, rfr, NULL, &rft, err));
    assert(musechat_render_with(um, um, NULL, NULL, rfd, rfr, NULL, &rfs, err));
    assert(rfs.n == rft.n && strstr(rfs.p, "= |eot|>") && !strstr(rfs.p, "< |eot|>"));
    free(rft.p), free(rfs.p), json_free(um), json_free(rfr), json_free(rfd);

    /* 2. m lacking reasoning_content while bm has it must NOT crash */
    Json *m_no_r = must_json("[{\"role\":\"user\",\"content\":\"q\"},{\"role\":\"assistant\",\"content\":\"hi\"}]");
    Json *b_with_r = must_json("[{\"role\":\"user\",\"content\":\"q\"},{\"role\":\"assistant\",\"reasoning_content\":\"think\",\"content\":\"hi\"}]");
    JsonBuf nr = {0};
    assert(musechat_render_with(m_no_r, b_with_r, NULL, NULL, NULL, NULL, NULL, &nr, err));
    free(nr.p), json_free(m_no_r), json_free(b_with_r);

    /* 3. embedded NUL in namespace tool names must keep ".*" suffix and both distinct recipients */
    Json *m1 = must_json("[{\"role\":\"user\",\"content\":\"q\"}]");
    Json *tn = must_json("[{\"type\":\"namespace\",\"name\":\"ns\\u0000a\",\"tools\":[]},"
                         "{\"type\":\"namespace\",\"name\":\"ns\\u0000b\",\"tools\":[]}]");
    JsonBuf tb = {0};
    assert(musechat_render(m1, tn, NULL, NULL, &tb, err));
    const char want_a[] = "\"ns\0a.*\"", want_b[] = "\"ns\0b.*\"";
    assert(memmem(tb.p, tb.n, want_a, sizeof want_a - 1) && memmem(tb.p, tb.n, want_b, sizeof want_b - 1));
    free(tb.p), json_free(m1), json_free(tn);

    /* 4. duplicate ATEM parameter key and raw '>' bleed inside parameter name must be refused */
    const char *dup_p = " to=f<|message|><atem:function_calls>\n<atem:invoke name=\"f\">\n"
                        "<atem:parameter name=\"x\">1</atem:parameter>\n"
                        "<atem:parameter name=\"x\">2</atem:parameter>\n"
                        "</atem:invoke>\n</atem:function_calls><|eot|>";
    const char *bleed_p = " to=f<|message|><atem:function_calls>\n<atem:invoke name=\"f\">\n"
                          "<atem:parameter name=\"a>v</atem:parameter><atem:parameter name=\"b\">v2</atem:parameter>\n"
                          "</atem:invoke>\n</atem:function_calls><|eot|>";
    JsonBuf pb = {0};
    assert(!musechat_parse(dup_p, strlen(dup_p), NULL, &pb, err) && err[0]);
    free(pb.p);
    pb = (JsonBuf){0};
    assert(!musechat_parse(bleed_p, strlen(bleed_p), NULL, &pb, err) && err[0]);
    free(pb.p);
  }
  /* 0.36.0: ATEM to=tool recipient, </atem:invoke> inside parameter value, musechat_loose_with completed call
     preservation, and call_id alias resolution */
  {
    char err[OSMOS_ERR] = "";
    Json *tools = must_json(
        "[{\"type\":\"function\",\"function\":{\"name\":\"search\",\"parameters\":{\"type\":\"object\","
        "\"properties\":{\"q\":{\"type\":\"string\"},\"n\":{\"type\":\"integer\"}}}}}]");

    /* 1. to=tool recipient (documented in Muse system prompt) + literal </atem:invoke> inside parameter */
    const char *to_tool =
        " to=tool<|message|><atem:function_calls>\n"
        "<atem:invoke name=\"search\">\n"
        "<atem:parameter name=\"q\">keep </atem:invoke> literal</atem:parameter>\n"
        "<atem:parameter name=\"n\">7</atem:parameter>\n"
        "</atem:invoke>\n</atem:function_calls><|eot|>";
    JsonBuf out = {0};
    assert(musechat_parse(to_tool, strlen(to_tool), tools, &out, err));
    Json *j = must_json(out.p);
    const Json *tcs = json_get(j, "tool_calls");
    assert(tcs && tcs->n == 1);
    const Json *fn = json_get(tcs->item[0], "function");
    assert(!strcmp(json_str(fn, "name"), "search"));
    Json *args = must_json(json_str(fn, "arguments"));
    assert(!strcmp(json_str(args, "q"), "keep </atem:invoke> literal"));
    assert(json_get(args, "n")->type == JSON_INT && !strcmp(json_get(args, "n")->s, "7"));
    json_free(args), json_free(j), free(out.p);

    /* 2. musechat_loose_with preserves completed call #1 (schema-typed) when parallel call #2 is truncated */
    const char *trunc_tc =
        " to=self<|message|>plan<|eom|>"
        "<|start|>assistant to=commentary<|message|>working<|eom|>"
        "<|start|>assistant to=search<|message|><atem:function_calls>\n"
        "<atem:invoke name=\"search\">\n"
        "<atem:parameter name=\"q\">ok</atem:parameter>\n"
        "<atem:parameter name=\"n\">3</atem:parameter>\n"
        "</atem:invoke>\n</atem:function_calls><|eom|>"
        "<|start|>assistant to=search<|message|><atem:function_calls>\n"
        "<atem:invoke name=\"search\"><atem:parameter name=\"q\">cut_off";
    out = (JsonBuf){0};
    musechat_loose_with(trunc_tc, trunc_tc, strlen(trunc_tc), tools, &out);
    assert(!out.oom);
    j = must_json(out.p);
    assert(!strcmp(json_str(j, "reasoning_content"), "plan"));
    assert(!strcmp(json_str(j, "content"), "working"));
    tcs = json_get(j, "tool_calls");
    assert(tcs && tcs->n == 1);
    fn = json_get(tcs->item[0], "function");
    assert(!strcmp(json_str(fn, "name"), "search"));
    args = must_json(json_str(fn, "arguments"));
    assert(!strcmp(json_str(args, "q"), "ok") && json_get(args, "n")->type == JSON_INT &&
           !strcmp(json_get(args, "n")->s, "3"));
    json_free(args), json_free(j), free(out.p);

    /* 3. tool message using call_id alias resolves function name */
    Json *cid_msgs = must_json(
        "[{\"role\":\"user\",\"content\":\"q\"},"
        "{\"role\":\"assistant\",\"content\":\"\",\"tool_calls\":[{\"id\":\"c1\",\"type\":\"function\","
        "\"function\":{\"name\":\"search\",\"arguments\":{}}}]},"
        "{\"role\":\"tool\",\"call_id\":\"c1\",\"content\":\"found\"}]");
    out = (JsonBuf){0};
    assert(musechat_render(cid_msgs, tools, NULL, NULL, &out, err));
    assert(strstr(out.p, "<|start|>tool search<|message|><tool_output name=\"search\">\nfound\n</tool_output><|eot|>") !=
           NULL);
    free(out.p), json_free(cid_msgs), json_free(tools);

    /* 4. omitted-type image_url / image parts emit <|patch|> (parity with tools/api/image.c) */
    Json *img_msgs = must_json(
        "[{\"role\":\"user\",\"content\":[{\"image_url\":{\"url\":\"data:image/png;base64,AA==\"}},"
        "{\"type\":\"text\",\"text\":\"read\"}]}]");
    out = (JsonBuf){0};
    assert(musechat_render(img_msgs, NULL, NULL, "low", &out, err));
    assert(strstr(out.p, "<|start|>user<|message|>" MUSECHAT_IMAGE "read<|eot|>") != NULL);
    free(out.p), json_free(img_msgs);
  }
  printf("[test_chat_muse] ok\n");
  return 0;
}
