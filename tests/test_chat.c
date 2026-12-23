#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "chat_test.h"
#include "osmos/text/chat.h"
#include "osmos/text/json.h"

/* the chat encoding against DeepSeek's own (tests/fixtures/chat.jsonl: its encoding.py over the cases
   tools/gen_chat_fixtures.py lists) - each chat's prompt byte for byte, each completion's parse the same message (its
   JSON as Python writes it) or refused where the reference raises; and refusals. */

/* a turn's next turn repeats its prompt but the generation prompt's last token (0.7.5: what the server keeps a
   conversation at): for every shape - thinking or not, tools or not, the answer with or without reasoning, a user's or
   a tool's turn next - the next render starts with this one less its final <think> / </think>; with tools (reasoning
   kept) with all of it */
static void next_turn_prefix(void)
{
  char err[OSMOS_ERR] = "", cerr[OSMOS_ERR] = "";
  const char *tools = ", \"tools\": [{\"type\": \"function\", \"function\": {\"name\": \"read_file\", "
                      "\"parameters\": {\"type\": \"object\", \"properties\": {\"path\": {\"type\": \"string\"}}}}}]";
  const char *answers[] = {
      "{\"role\": \"assistant\", \"content\": \"two\", \"reasoning_content\": \"one plus one\"}",
      "{\"role\": \"assistant\", \"content\": \"two\"}",
      "{\"role\": \"assistant\", \"content\": \"\", \"reasoning_content\": \"look\", \"tool_calls\": [{\"id\": \"c1\", "
      "\"type\": \"function\", \"function\": {\"name\": \"read_file\", \"arguments\": \"{\\\"path\\\": \\\"a\\\"}\"}}]}"};
  int shapes = 0;
  for (int think = 0; think < 2; think++)
    for (int tl = 0; tl < 2; tl++)
      for (int an = 0; an < 3; an++)
        for (int loop = 0; loop < 2; loop++) /* the history before: a plain turn, or a tool call and its result */
        {
          if (an == 2 && !tl)
            continue;
          char before[2048], after[4096];
          snprintf(before, sizeof before,
                   "[{\"role\": \"system\", \"content\": \"be brief\"%s}, {\"role\": \"user\", \"content\": \"q1\"}%s]",
                   tl ? tools : "", loop ? (", {\"role\": \"assistant\", \"content\": \"\", \"reasoning_content\": \"r0\", "
                                            "\"tool_calls\": [{\"id\": \"c0\", \"type\": \"function\", \"function\": {\"name\": "
                                            "\"read_file\", \"arguments\": \"{}\"}}]}, {\"role\": \"tool\", \"tool_call_id\": \"c0\", "
                                            "\"content\": \"r\"}") : "");
          snprintf(after, sizeof after, "%.*s, %s, %s]", (int)strlen(before) - 1, before, answers[an],
                   an == 2 ? "{\"role\": \"tool\", \"tool_call_id\": \"c1\", \"content\": \"file a\"}"
                           : "{\"role\": \"user\", \"content\": \"q2\"}");
          Json *m0 = json_parse(before, strlen(before), err), *m1 = json_parse(after, strlen(after), err);
          JsonBuf b0 = {0}, b1 = {0};
          const ChatMode mode = think ? CHAT_THINKING : CHAT_PLAIN;
          assert(m0 && m1 && chat_render(m0, mode, 75, &b0, cerr) && chat_render(m1, mode, 75, &b1, cerr));
          const size_t tail = b0.n >= 8 && !memcmp(b0.p + b0.n - 8, "</think>", 8) ? 8
                              : b0.n >= 7 && !memcmp(b0.p + b0.n - 7, "<think>", 7) ? 7 : 0;
          assert(tail); /* the generation prompt's last token */
          /* thinking without tools over an answer after the last user (a tool loop's): a new user turn drops that
             reasoning (_drop_thinking_messages), so the next prompt repeats this one to the last user's text alone */
          const bool dropped = think && !tl && loop && an != 2;
          const char *q1 = memmem(b0.p, b0.n, "q1", 2);
          const size_t keep = dropped ? (size_t)(q1 - b0.p) + 2 : b0.n - tail;
          if (b1.n < keep || memcmp(b0.p, b1.p, keep) || (dropped && !memcmp(b0.p, b1.p, b0.n - tail)))
            printf("  think %d tools %d answer %d loop %d: the next turn leaves this one's prompt\n", think, tl, an, loop),
                exit(1);
          shapes++;
          free(b0.p), free(b1.p), json_free(m0), json_free(m1);
        }
  printf("  %d shapes: a turn's next turn repeats its prompt but the generation prompt's last token (thinking without "
         "tools over a tool loop: to the last user's text)\n", shapes);
}

int main(void)
{
  printf("[test_chat] start\n");
  FILE *f = fopen("tests/fixtures/chat.jsonl", "r");
  assert(f);
  char err[OSMOS_ERR] = "", cerr[OSMOS_ERR] = "";
  int renders = 0, parses = 0, refusals = 0;
  size_t n;
  for (char *line; (line = chat_slurp_line(f, &n)); free(line))
  {
    Json *c = json_parse(line, n, err);
    assert(c);
    const ChatMode mode = strcmp(json_str(c, "thinking"), "thinking") == 0 ? CHAT_THINKING : CHAT_PLAIN;
    JsonBuf b = {0};
    if (strcmp(json_str(c, "kind"), "render") == 0)
    {
      const int effort = chat_effort(json_get(c, "effort"), cerr);
      assert(effort > 0);
      if (!chat_render(json_get(c, "messages"), mode, effort, &b, cerr))
        printf("  case %d refused: %s\n", renders, cerr), exit(1);
      const Json *want = json_get(c, "out");
      chat_expect("render", renders, b.p, b.n, want->s, want->len);
      renders++;
    }
    else if (strcmp(json_str(c, "kind"), "render_refuse") == 0) /* the reference's encoding raises on the chat */
    {
      const int effort = chat_effort(json_get(c, "effort"), cerr);
      if (chat_render(json_get(c, "messages"), mode, effort, &b, cerr))
        printf("  render refusal %d rendered: %.*s\n", refusals, (int)b.n, b.p), exit(1);
      printf("  refused as the reference's encoding does: %s\n", cerr);
      refusals++;
    }
    else if (strcmp(json_str(c, "kind"), "refuse") == 0) /* the reference raises on it: so must the port */
    {
      const Json *text = json_get(c, "text");
      if (chat_parse(text->s, text->len, mode, &b, cerr))
        printf("  refusal %d parsed: %.*s\n", refusals, (int)b.n, b.p), exit(1);
      printf("  refused as the reference does: %s\n", cerr);
      refusals++;
    }
    else
    {
      const Json *text = json_get(c, "text");
      if (!chat_parse(text->s, text->len, mode, &b, cerr))
        printf("  parse %d refused: %s\n", parses, cerr), exit(1);
      Json *got = json_parse(b.p, b.n, err);
      assert(got);
      JsonBuf g = {0}, w = {0};
      json_dump(&g, got), json_dump(&w, json_get(c, "out"));
      chat_expect("parse", parses, g.p, g.n, w.p, w.n);
      free(g.p), free(w.p), json_free(got);
      parses++;
    }
    free(b.p);
    json_free(c);
  }
  fclose(f);
  /* refusals: an image, an unknown role, an effort out of range, a completion with no EOS */
  const char *bad[] = {
      "[{\"role\": \"user\", \"content\": [{\"type\": \"image_url\", \"image_url\": {\"url\": \"x\"}}]}]",
                       "[{\"role\": \"wizard\", \"content\": \"x\"}]", "[{\"role\": \"user\", \"content\": null}]"};
  for (size_t i = 0; i < sizeof bad / sizeof *bad; i++)
  {
    Json *m = json_parse(bad[i], strlen(bad[i]), err);
    JsonBuf b = {0};
    assert(m && !chat_render(m, CHAT_THINKING, 75, &b, cerr) && cerr[0]);
    printf("  refused: %s\n", cerr);
    free(b.p), json_free(m);
  }
  /* a string's text whole past a NUL (\u0000), as encoding.py keeps it - in every place a client's text lands: a user's
     string and its parts, a system's parts, a tool's result parts, an assistant's reasoning (0.7.1: cut at the NUL) */
  const char nul[] = "[{\"role\": \"system\", \"content\": [{\"type\": \"text\", \"text\": \"s1\\u0000t1\"}]},"
                     "{\"role\": \"user\", \"content\": \"u2\\u0000v2\"},"
                     "{\"role\": \"user\", \"content\": [{\"type\": \"text\", \"text\": \"u3\\u0000v3\"}]},"
                     "{\"role\": \"tool\", \"tool_call_id\": \"c\", \"content\": [{\"type\": \"text\", \"text\": "
                     "\"r4\\u0000s4\"}]},"
                     "{\"role\": \"assistant\", \"content\": \"ok\", \"reasoning_content\": \"p5\\u0000q5\"}]";
  Json *nm = json_parse(nul, strlen(nul), err);
  JsonBuf nb = {0};
  assert(nm && chat_render(nm, CHAT_THINKING, 75, &nb, cerr));
  for (int k = 1; k <= 5; k++)
  {
    const char *const ab[] = {"s1", "u2", "u3", "r4", "p5"}, *const cd[] = {"t1", "v2", "v3", "s4", "q5"};
    char want[8];
    const size_t wn = (size_t)snprintf(want, sizeof want, "%s#%s", ab[k - 1], cd[k - 1]);
    want[2] = 0; /* the NUL between */
    assert(memmem(nb.p, nb.n, want, wn));
  }
  free(nb.p), json_free(nm);
  printf("  a string's text whole past a NUL: system and user parts, a user's string, a tool's parts, reasoning\n");
  Json *e = json_parse("101", 3, err);
  assert(chat_effort(e, cerr) == -1), json_free(e);
  JsonBuf b = {0};
  assert(!chat_parse("no eos", 6, CHAT_PLAIN, &b, cerr));
  assert(!chat_parse("no eos", 6, CHAT_PLAIN, &b, NULL)); /* NULL err allowed (osmos/err.h) */
  assert(!chat_parse("x<｜end▁of▁sentence｜>", 25, CHAT_THINKING, &b, cerr)); /* thinking: no </think> */
  { /* DSML tool call truncated before EOS must be refused */
    const char *no_eos_tc = "<｜DSML｜function_calls><｜DSML｜invoke name=\"f\"></｜DSML｜invoke></｜DSML｜function_calls>";
    assert(!chat_parse(no_eos_tc, strlen(no_eos_tc), CHAT_PLAIN, &b, cerr));
  }
  /* 0.31.3: distinct-heap chat_parse_shaped with real defused bytes, string="false" JSON check, empty ns, NUL role */
  {
    /* distinct heap allocations with defused special text in content ('<' -> '=') */
    const char *rt = "say <think> hi<｜end▁of▁sentence｜>";
    const char *rs = "say =think> hi<｜end▁of▁sentence｜>";
    const size_t rlen = strlen(rt);
    char *ht = malloc(rlen + 1), *hs = malloc(rlen + 1);
    assert(ht && hs);
    memcpy(ht, rt, rlen + 1), memcpy(hs, rs, rlen + 1);
    JsonBuf sb = {0};
    assert(chat_parse_shaped(ht, hs, rlen, CHAT_PLAIN, &sb, cerr) && strstr(sb.p, "say <think> hi"));
    free(sb.p), free(ht), free(hs);

    /* invalid JSON inside string="false" parameter must be refused */
    const char *bad_json_p =
        "\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"f\">\n"
        "<｜DSML｜ parameter name=\"x\" string=\"false\">not_json</｜DSML｜ parameter>\n"
        "</｜DSML｜ invoke>\n</｜DSML｜ calls><｜end▁of▁sentence｜>";
    JsonBuf pb = {0};
    assert(!chat_parse(bad_json_p, strlen(bad_json_p), CHAT_PLAIN, &pb, cerr) && cerr[0]);
    free(pb.p);

    /* empty namespace "::f" and empty name "ns::" refused */
    const char *bad_ns =
        "\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"::f\">\n</｜DSML｜ invoke>\n</｜DSML｜ calls><｜end▁of▁sentence｜>";
    pb = (JsonBuf){0};
    assert(!chat_parse(bad_ns, strlen(bad_ns), CHAT_PLAIN, &pb, cerr) && cerr[0]);
    free(pb.p);

    /* embedded NUL in role and non-array tool_calls refused */
    const char *adv[] = {
        "[{\"role\":\"user\\u0000evil\",\"content\":\"x\"}]",
        "[{\"role\":\"user\",\"content\":\"x\"},{\"role\":\"assistant\",\"content\":\"\",\"tool_calls\":123}]",
    };
    for (size_t i = 0; i < 2; i++)
    {
      Json *m = json_parse(adv[i], strlen(adv[i]), err);
      JsonBuf ab = {0};
      assert(m && !chat_render(m, CHAT_PLAIN, 75, &ab, cerr) && cerr[0]);
      free(ab.p), json_free(m);
    }
    /* chat_render_with uses branch for tool_call_id ordering */
    const char *orig_s = "[{\"role\":\"user\",\"content\":\"q\"},{\"role\":\"assistant\",\"content\":\"\","
                         "\"tool_calls\":[{\"id\":\"a\",\"function\":{\"name\":\"f\",\"arguments\":\"{}\"}},"
                         "{\"id\":\"b\",\"function\":{\"name\":\"g\",\"arguments\":\"{}\"}}]},"
                         "{\"role\":\"tool\",\"tool_call_id\":\"b\",\"content\":\"2\"},"
                         "{\"role\":\"tool\",\"tool_call_id\":\"a\",\"content\":\"1\"}]";
    Json *mo = json_parse(orig_s, strlen(orig_s), err);
    JsonBuf b1 = {0}, b2 = {0};
    assert(mo && chat_render(mo, CHAT_PLAIN, 75, &b1, cerr) && chat_render_with(mo, mo, CHAT_PLAIN, 75, &b2, cerr));
    assert(b1.n == b2.n && memcmp(b1.p, b2.p, b1.n) == 0);
    free(b1.p), free(b2.p), json_free(mo);
  }
  /* 0.35.2: DSML refused specials/image inside tool calls, DSML name/key markup guards, branch placeholder,
     invalid user content type, and NUL-safe BLK_OTHER type */
  {
    /* special token (<think>) or CHAT_IMAGE inside DSML call name or param must be refused */
    const char *bad_dsml[] = {
        "\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"f\">\n"
        "<｜DSML｜ parameter name=\"x\" string=\"true\"><think></｜DSML｜ parameter>\n"
        "</｜DSML｜ invoke>\n</｜DSML｜ calls><｜end▁of▁sentence｜>",
        "\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"f\">\n"
        "<｜DSML｜ parameter name=\"x\" string=\"true\"><｜deepseek_image｜></｜DSML｜ parameter>\n"
        "</｜DSML｜ invoke>\n</｜DSML｜ calls><｜end▁of▁sentence｜>",
        "\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"f<think>\">\n</｜DSML｜ invoke>\n"
        "</｜DSML｜ calls><｜end▁of▁sentence｜>",
    };
    for (size_t i = 0; i < sizeof bad_dsml / sizeof *bad_dsml; i++)
    {
      JsonBuf pb = {0};
      assert(!chat_parse(bad_dsml[i], strlen(bad_dsml[i]), CHAT_PLAIN, &pb, cerr) && cerr[0]);
      free(pb.p);
    }
    /* DSML markup injection in call function name or argument key refused at render */
    const char *bad_render[] = {
        "[{\"role\":\"user\",\"content\":\"q\"},{\"role\":\"assistant\",\"content\":\"\",\"tool_calls\":[{\"function\":"
        "{\"name\":\"f\\\" bad\",\"arguments\":{}}}]}]",
        "[{\"role\":\"user\",\"content\":\"q\"},{\"role\":\"assistant\",\"content\":\"\",\"tool_calls\":[{\"function\":"
        "{\"name\":\"f\",\"arguments\":{\"k\\\" string=\\\"false\\\">x\":\"v\"}}}]}]",
        "[{\"role\":\"user\",\"content\":123}]",
    };
    for (size_t i = 0; i < sizeof bad_render / sizeof *bad_render; i++)
    {
      Json *m = json_parse(bad_render[i], strlen(bad_render[i]), err);
      JsonBuf rb = {0};
      assert(m && !chat_render(m, CHAT_PLAIN, 75, &rb, cerr) && cerr[0]);
      free(rb.p), json_free(m);
    }
    /* chat_render_with checks branch (un-defused) for CHAT_IMAGE placeholder */
    const char *raw_img = "[{\"role\":\"user\",\"content\":\"hi <｜deepseek_image｜>\"}]";
    const char *def_img = "[{\"role\":\"user\",\"content\":\"hi =｜deepseek_image｜>\"}]";
    Json *mr = json_parse(raw_img, strlen(raw_img), err), *md = json_parse(def_img, strlen(def_img), err);
    JsonBuf ib = {0};
    assert(mr && md && !chat_render_with(md, mr, CHAT_PLAIN, 75, &ib, cerr) && cerr[0]);
    free(ib.p), json_free(mr), json_free(md);
    /* BLK_OTHER preserves embedded NUL in type */
    const char *other_nul = "[{\"role\":\"user\",\"content\":[{\"type\":\"foo\\u0000bar\"}]}]";
    Json *mo = json_parse(other_nul, strlen(other_nul), err);
    JsonBuf ob = {0};
    assert(mo && chat_render(mo, CHAT_PLAIN, 75, &ob, cerr));
    const char want_oth[] = "[Unsupported foo\0bar]";
    assert(memmem(ob.p, ob.n, want_oth, sizeof want_oth - 1) != NULL);
    free(ob.p), json_free(mo);
  }
  /* 0.36.0: DSML param key validation (chat_dsml_attr_ok), chat_loose completed call preservation, call_id alias */
  {
    const char *bad_keys[] = {
        "\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"f\">\n"
        "<｜DSML｜ parameter name=\"\" string=\"true\">v</｜DSML｜ parameter>\n"
        "</｜DSML｜ invoke>\n</｜DSML｜ calls><｜end▁of▁sentence｜>",
        "\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"f\">\n"
        "<｜DSML｜ parameter name=\"a<b\" string=\"true\">v</｜DSML｜ parameter>\n"
        "</｜DSML｜ invoke>\n</｜DSML｜ calls><｜end▁of▁sentence｜>",
        "\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"f\">\n"
        "<｜DSML｜ parameter name=\"a\nb\" string=\"true\">v</｜DSML｜ parameter>\n"
        "</｜DSML｜ invoke>\n</｜DSML｜ calls><｜end▁of▁sentence｜>",
    };
    for (size_t i = 0; i < sizeof bad_keys / sizeof *bad_keys; i++)
    {
      JsonBuf pb = {0};
      assert(!chat_parse(bad_keys[i], strlen(bad_keys[i]), CHAT_PLAIN, &pb, cerr) && cerr[0]);
      free(pb.p);
    }

    const char *trunc =
        "plan</think>Running\n\n<｜DSML｜ calls>\n"
        "<｜DSML｜ invoke name=\"ns::get_weather\">\n"
        "<｜DSML｜ parameter name=\"city\" string=\"true\">Paris</｜DSML｜ parameter>\n"
        "<｜DSML｜ parameter name=\"days\" string=\"false\">2</｜DSML｜ parameter>\n"
        "</｜DSML｜ invoke>\n"
        "<｜DSML｜ invoke name=\"run\">\n"
        "<｜DSML｜ parameter name=\"cmd\" string=\"true\">cut_off";
    JsonBuf lb = {0};
    chat_loose(trunc, trunc, strlen(trunc), CHAT_THINKING, &lb);
    assert(!lb.oom);
    Json *lj = json_parse(lb.p, lb.n, err);
    assert(lj && !strcmp(json_str(lj, "reasoning_content"), "plan") && !strcmp(json_str(lj, "content"), "Running"));
    const Json *tcs = json_get(lj, "tool_calls");
    assert(tcs && tcs->n == 1 && !strcmp(json_str(json_get(tcs->item[0], "function"), "name"), "get_weather") &&
           !strcmp(json_str(tcs->item[0], "namespace"), "ns"));
    json_free(lj), free(lb.p);

    const char *cid_s =
        "[{\"role\":\"user\",\"content\":\"q\"},{\"role\":\"assistant\",\"content\":\"\","
        "\"tool_calls\":[{\"id\":\"a\",\"function\":{\"name\":\"f\",\"arguments\":\"{}\"}},"
        "{\"id\":\"b\",\"function\":{\"name\":\"g\",\"arguments\":\"{}\"}}]},"
        "{\"role\":\"tool\",\"call_id\":\"b\",\"content\":\"2\"},"
        "{\"role\":\"tool\",\"call_id\":\"a\",\"content\":\"1\"}]";
    Json *mc = json_parse(cid_s, strlen(cid_s), err);
    JsonBuf cb = {0};
    assert(mc && chat_render(mc, CHAT_PLAIN, 75, &cb, cerr));
    const char *p1 = strstr(cb.p, ">1<"), *p2 = strstr(cb.p, ">2<");
    assert(p1 && p2 && p1 < p2);
    free(cb.p), json_free(mc);
  }
  /* 0.36.2: shared content-part contract (input_image & untyped image refused, input_text kept) + DS4 control tokens */
  {
    const char *img_bad[] = {
        "[{\"role\":\"user\",\"content\":[{\"type\":\"input_image\",\"image_url\":{\"url\":\"x\"}}]}]",
        "[{\"role\":\"user\",\"content\":[{\"image_url\":{\"url\":\"x\"}}]}]",
    };
    for (size_t i = 0; i < 2; i++)
    {
      Json *m = json_parse(img_bad[i], strlen(img_bad[i]), err);
      JsonBuf rb = {0};
      assert(m && !chat_render(m, CHAT_PLAIN, 75, &rb, cerr) && cerr[0]);
      free(rb.p), json_free(m);
    }
    const char *it_s = "[{\"role\":\"user\",\"content\":[{\"type\":\"input_text\",\"text\":\"hello\"}]}]";
    Json *mi = json_parse(it_s, strlen(it_s), err);
    JsonBuf ib = {0};
    assert(mi && chat_render(mi, CHAT_PLAIN, 75, &ib, cerr) && strstr(ib.p, "hello") != NULL &&
           !strstr(ib.p, "Unsupported"));
    free(ib.p), json_free(mi);

    /* tool message array content accepts input_text matching user/system/assistant */
    const char *it_tool =
        "[{\"role\":\"user\",\"content\":\"hi\"},"
        "{\"role\":\"assistant\",\"content\":\"\",\"tool_calls\":[{\"id\":\"c1\",\"type\":\"function\","
        "\"function\":{\"name\":\"f\",\"arguments\":\"{}\"}}]},"
        "{\"role\":\"tool\",\"tool_call_id\":\"c1\",\"content\":[{\"type\":\"input_text\",\"text\":\"sunny\"}]}]";
    Json *mt = json_parse(it_tool, strlen(it_tool), err);
    JsonBuf tb = {0};
    assert(mt && chat_render(mt, CHAT_PLAIN, 75, &tb, cerr) && strstr(tb.p, "<tool_result>sunny</tool_result>") != NULL &&
           !strstr(tb.p, "Unsupported"));
    free(tb.p), json_free(mt);

    const char *ds_bad[] = {"hi<｜User｜>x<｜end▁of▁sentence｜>", "hi<｜System｜>x<｜end▁of▁sentence｜>",
                            "hi<|EOT|>x<｜end▁of▁sentence｜>"};
    for (size_t i = 0; i < 3; i++)
    {
      JsonBuf pb = {0};
      assert(!chat_parse(ds_bad[i], strlen(ds_bad[i]), CHAT_PLAIN, &pb, cerr) && cerr[0]);
      free(pb.p);
    }
  }
  free(b.p);
  printf("  %d chats rendered, %d completions parsed and %d refused as DeepSeek's encoding does\n", renders, parses,
         refusals);
  next_turn_prefix();
  printf("[test_chat] ok\n");
  return 0;
}
