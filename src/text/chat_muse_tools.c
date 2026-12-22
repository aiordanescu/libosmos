/* Meta Muse-Glimmer-1.5 ATEM escaping, tool schema definitions, valid recipients, and ATEM invocation renderer */
#include <stdlib.h>
#include <string.h>

#include "chat_common.h"
#include "chat_muse_impl.h"
#include "osmos/err.h"
#include "osmos/text/chat_muse.h"

/* where the template's esc() puts its space: after the '<' of "<|", "<image>" or "<video>" (the pattern's length, or 0) */
static size_t esc_at(const char *g, size_t n, size_t i)
{
  if (g[i] != '<')
    return 0;
  if (i + 2 <= n && g[i + 1] == '|')
    return 2;
  if (i + 7 <= n && (!memcmp(g + i, "<image>", 7) || !memcmp(g + i, "<video>", 7)))
    return 7;
  return 0;
}

/* esc() of s with the spaces placed where guide g (s's branch: the client's own text) has the patterns: osmos-api's
   shape render (strings' special tokens defused, '<' -> '=') then escapes at the same bytes as the text render, so the
   two stay the same length and differ only where a string's special token was defused */
void muse_esc_g(JsonBuf *out, const char *s, size_t n, const char *g, size_t gn)
{
  if (!g || gn != n)
    g = s;
  size_t run = 0;
  for (size_t i = 0; i < n;)
  {
    const size_t k = esc_at(g, n, i);
    if (!k)
    {
      i++;
      continue;
    }
    json_put(out, s + run, i + 1 - run), json_puts(out, " ");
    run = i + 1, i += k;
  }
  json_put(out, s + run, n - run);
}

void muse_esc(JsonBuf *out, const char *s, size_t n) { muse_esc_g(out, s, n, NULL, 0); }

void muse_esc_header_g(JsonBuf *out, const char *s, size_t n, const char *g, size_t gn)
{
  JsonBuf tmp = {0};
  muse_esc_g(&tmp, s, n, g, gn);
  for (size_t i = 0; i < tmp.n; i++)
  {
    const char c = (tmp.p[i] == '\r' || tmp.p[i] == '\n') ? ' ' : tmp.p[i];
    json_put(out, &c, 1);
  }
  out->oom |= tmp.oom;
  free(tmp.p);
}

void muse_esc_header(JsonBuf *out, const char *s, size_t n) { muse_esc_header_g(out, s, n, NULL, 0); }

static const char *attr_entity(char c)
{
  switch (c)
  {
  case '&': return "&amp;";
  case '"': return "&quot;";
  case '\'': return "&#39;";
  case '<': return "&lt;";
  case '>': return "&gt;";
  default: return NULL;
  }
}

/* esc_attr: entities chosen from the guide's bytes (a defused '<' is still "&lt;": no '<' is left to start a token) */
void muse_esc_attr_g(JsonBuf *out, const char *s, size_t n, const char *g, size_t gn)
{
  if (!g || gn != n)
    g = s, gn = n;
  JsonBuf tmp = {0}, tg = {0};
  muse_esc_header_g(&tmp, s, n, g, gn);
  muse_esc_header_g(&tg, g, gn, g, gn);
  const bool same = tg.n == tmp.n;
  for (size_t i = 0; i < tmp.n; i++)
  {
    const char *e = attr_entity(same ? tg.p[i] : tmp.p[i]);
    if (e)
      json_puts(out, e);
    else
      json_put(out, tmp.p + i, 1);
  }
  out->oom |= tmp.oom | tg.oom;
  free(tmp.p), free(tg.p);
}

void muse_esc_attr(JsonBuf *out, const char *s, size_t n) { muse_esc_attr_g(out, s, n, NULL, 0); }

const char *muse_guide(const Json *v, const Json *bv)
{
  return v && bv && v->type == JSON_STRING && bv->type == JSON_STRING && bv->len == v->len ? bv->s : NULL;
}

/* esc() of v's JSON with the guide bv's JSON (the same length when bv is v's branch) */
void muse_esc_dump_g(JsonBuf *out, const Json *v, const Json *bv)
{
  JsonBuf a = {0}, b = {0};
  json_dump(&a, v);
  if (bv && bv != v)
    json_dump(&b, bv);
  muse_esc_g(out, a.p ? a.p : "", a.n, b.p, b.n);
  out->oom |= a.oom | b.oom;
  free(a.p), free(b.p);
}

static void esc_json_str(JsonBuf *out, const char *s, size_t n, const char *g)
{
  JsonBuf tmp = {0}, tg = {0};
  json_dump_string(&tmp, s, n);
  if (g)
    json_dump_string(&tg, g, n);
  muse_esc_g(out, tmp.p ? tmp.p : "", tmp.n, tg.p, tg.n);
  out->oom |= tmp.oom | tg.oom;
  free(tmp.p), free(tg.p);
}

/* bv when it is v's branch twin (the same JSON type), else v: the guide falls back to the string itself */
static const Json *twin(const Json *v, const Json *bv) { return v && bv && bv->type == v->type ? bv : v; }

static bool fn_line(JsonBuf *out, const char *name, size_t name_n, const char *gname, const Json *fn, const Json *bfn,
                    bool deferred, char err[OSMOS_ERR])
{
  const Json *dv = json_get(fn, "description"), *bdv = json_get(twin(fn, bfn), "description");
  if (dv && dv->type != JSON_NULL && dv->type != JSON_STRING)
    return osmos_fail(err, "tool description must be a string");
  const char *desc = (dv && dv->type == JSON_STRING) ? dv->s : "";
  const size_t desc_n = (dv && dv->type == JSON_STRING) ? dv->len : 0;
  const char *gdesc = muse_guide(dv, bdv);
  json_puts(out, "\n{\"name\": ");
  esc_json_str(out, name, name_n, gname);
  json_puts(out, ", \"description\": ");
  if (deferred)
  {
    JsonBuf d = {0}, gd = {0};
    static const char tail[] = " [deferred: use tool_search to load full schema]";
    if (desc_n)
      json_put(&d, desc, desc_n), json_put(&gd, gdesc ? gdesc : desc, desc_n);
    json_puts(&d, tail), json_puts(&gd, tail);
    esc_json_str(out, d.p, d.n, gd.n == d.n ? gd.p : NULL);
    out->oom |= d.oom | gd.oom;
    free(d.p), free(gd.p);
    json_puts(out, ", \"defer_loading\": true}");
    return !out->oom || osmos_fail(err, "out of memory");
  }
  esc_json_str(out, desc, desc_n, gdesc);
  json_puts(out, ", \"parameters\": ");
  const Json *p = json_get(fn, "parameters"), *bp = twin(p, json_get(twin(fn, bfn), "parameters"));
  if (!p || p->type == JSON_NULL || (p->type == JSON_OBJECT && !p->n))
    json_puts(out, "{\"type\": \"object\", \"properties\": {}, \"additionalProperties\": false}");
  else
  {
    JsonBuf pb = {0}, gb = {0};
    json_dump(&pb, p);
    json_dump(&gb, bp);
    if (p->type == JSON_OBJECT && !json_get(p, "additionalProperties") && pb.n > 0 && pb.p[pb.n - 1] == '}')
    {
      pb.n--, gb.n -= gb.n > 0;
      json_puts(&pb, ", \"additionalProperties\": false}"), json_puts(&gb, ", \"additionalProperties\": false}");
    }
    muse_esc_g(out, pb.p ? pb.p : "", pb.n, gb.p, gb.n);
    out->oom |= pb.oom | gb.oom;
    free(pb.p), free(gb.p);
  }
  json_puts(out, "}");
  return !out->oom || osmos_fail(err, "out of memory");
}

static bool bool_true(const Json *v) { return v && v->type == JSON_TRUE; }

bool muse_render_tool_defs(JsonBuf *out, const Json *tools, const Json *btools, char err[OSMOS_ERR])
{
  const bool bt_ok = btools && btools->type == JSON_ARRAY && btools->n == tools->n;
  json_puts(out,
            "In this environment you have access to a set of tools you can use to answer the user's question.\n\n"
            "You can invoke a function by writing a \"<atem:function_calls>\" block like the following:\n"
            "<atem:function_calls>\n<atem:invoke name=\"$FUNCTION_NAME\">\n"
            "<atem:parameter name=\"$PARAMETER_NAME\">$PARAMETER_VALUE</atem:parameter>\n...\n"
            "</atem:invoke>\n</atem:function_calls>\n\n"
            "String and scalar parameters should be specified as is, while lists and objects should use JSON format. "
            "Note that spaces for string values are not stripped. The output is not expected to be valid XML and is "
            "parsed with regular expressions.\n"
            "Here are the functions available in JSONSchema format:\n");
  JsonBuf meta = {0}, fns = {0};
  bool loose = false, ok = true;
  for (size_t i = 0; ok && i < tools->n; i++)
  {
    const Json *t = tools->item[i], *bt = twin(t, bt_ok ? btools->item[i] : NULL);
    if (!t || t->type != JSON_OBJECT)
    {
      ok = osmos_fail(err, "each tool must be an object");
      break;
    }
    if (is_jstr(json_get(t, "type"), "namespace"))
    {
      const Json *nm = json_get(t, "name");
      if (!nm || nm->type != JSON_STRING || !nm->len)
      {
        ok = osmos_fail(err, "namespace tool missing name");
        break;
      }
      const char *gnm = muse_guide(nm, json_get(bt, "name"));
      const bool ns_def = bool_true(json_get(t, "defer_loading"));
      const Json *dv = json_get(t, "description");
      const char *gds = muse_guide(dv, json_get(bt, "description"));
      const char *ds = (dv && dv->type == JSON_STRING) ? dv->s : "";
      const size_t dn = (dv && dv->type == JSON_STRING) ? dv->len : 0;
      const Json *mem = json_get(t, "tools");
      bool has_t = false, has_f = false;
      for (size_t j = 0; mem && mem->type == JSON_ARRAY && j < mem->n; j++)
      {
        const Json *mfn = chat_fn_obj(mem->item[j]);
        const Json *dl = json_get(mfn, "defer_loading");
        has_t |= (!dl || dl->type != JSON_FALSE);
        has_f |= (dl && dl->type == JSON_FALSE);
      }
      json_puts(&meta, "\n{\"name\": ");
      esc_json_str(&meta, nm->s, nm->len, gnm);
      json_puts(&meta, ", \"description\": ");
      JsonBuf nd = {0}, gd = {0};
      if (dn)
        json_put(&nd, ds, dn), json_put(&gd, gds ? gds : ds, dn);
      if (ns_def)
      {
        const char *tail = dn ? " [deferred: use tool_search to discover functions]"
                              : "[deferred: use tool_search to discover functions]";
        json_puts(&nd, tail), json_puts(&gd, tail);
      }
      esc_json_str(&meta, nd.p, nd.n, gd.n == nd.n ? gd.p : NULL);
      meta.oom |= nd.oom | gd.oom;
      free(nd.p), free(gd.p);
      json_puts(&meta, ns_def ? ", \"has_deferred_functions\": true}" : "}");
      const Json *bmem = twin(mem, json_get(bt, "tools"));
      for (size_t j = 0; ok && mem && mem->type == JSON_ARRAY && j < mem->n; j++)
      {
        const Json *mf = json_get(mem->item[j], "function");
        const Json *mfn = (mf && mf->type == JSON_OBJECT) ? mf : mem->item[j];
        const Json *bitem = twin(mem->item[j], bmem != mem && bmem->n == mem->n ? bmem->item[j] : NULL);
        const Json *bmf = json_get(bitem, "function");
        const Json *bmfn = twin(mfn, (mf && mf->type == JSON_OBJECT) ? bmf : bitem);
        const Json *mn = json_get(mfn, "name");
        if (!mn || mn->type != JSON_STRING || !mn->len)
        {
          ok = osmos_fail(err, "namespace member tool missing name");
          break;
        }
        const Json *dl = json_get(mfn, "defer_loading");
        const bool eager = has_t && has_f && dl && dl->type == JSON_FALSE;
        if (!ns_def || eager)
        {
          const char *gmn = muse_guide(mn, json_get(bmfn, "name"));
          JsonBuf qn = {0}, qg = {0};
          json_put(&qn, nm->s, nm->len), json_puts(&qn, "."), json_put(&qn, mn->s, mn->len);
          json_put(&qg, gnm ? gnm : nm->s, nm->len), json_puts(&qg, "."), json_put(&qg, gmn ? gmn : mn->s, mn->len);
          if (qn.oom || qg.oom)
            out->oom = true, ok = osmos_fail(err, "out of memory");
          else
            ok = fn_line(&fns, qn.p, qn.n, qg.n == qn.n ? qg.p : NULL, mfn, bmfn, ns_def ? !eager : bool_true(dl), err);
          free(qn.p), free(qg.p);
        }
      }
    }
    else
    {
      const Json *fv = json_get(t, "function");
      const Json *fn = (fv && fv->type == JSON_OBJECT) ? fv : t;
      const Json *bfn = twin(fn, (fv && fv->type == JSON_OBJECT) ? json_get(bt, "function") : bt);
      const Json *nm = json_get(fn, "name");
      if (!nm || nm->type != JSON_STRING || !nm->len)
      {
        ok = osmos_fail(err, "tool function missing name");
        break;
      }
      if (!loose)
        json_puts(&meta, "\n{\"name\": \"\", \"description\": \"\"}"), loose = true;
      ok = fn_line(&fns, nm->s, nm->len, muse_guide(nm, json_get(bfn, "name")), fn, bfn,
                   bool_true(json_get(fn, "defer_loading")), err);
    }
  }
  if (ok)
  {
    json_puts(out, "// Tool metadata");
    if (meta.n)
      json_put(out, meta.p, meta.n);
    json_puts(out, "\n// Function schemas");
    if (fns.n)
      json_put(out, fns.p, fns.n);
    json_puts(out,
              "\n\nHere are examples of how to call functions in the tool set. To make parallel tool calls, emit each "
              "call as its own message (one tool call per message) in consecutive messages, as shown below:\n"
              "(If the tool namespace is not specified, invoke the function directly as `example_function_name_1` "
              "rather than `example_tool_name_1.example_function_name_1`)\n\n"
              "to=example_tool_name_1.example_function_name_1\n\n"
              "<atem:function_calls>\n<atem:invoke name=\"example_tool_name_1.example_function_name_1\">\n"
              "<atem:parameter name=\"example_parameter_1\">value_1</atem:parameter>\n"
              "</atem:invoke>\n</atem:function_calls>\n\n"
              "to=example_tool_name_2.example_function_name_2\n\n"
              "<atem:function_calls>\n<atem:invoke name=\"example_tool_name_2.example_function_name_2\">\n"
              "<atem:parameter name=\"example_parameter_2\">This is the value for the second parameter\nthat can span\n"
              "\"multiple\" lines\n</atem:parameter>\n"
              "<atem:parameter name=\"example_parameter_3\">value_3</atem:parameter>\n"
              "</atem:invoke>\n</atem:function_calls>\n\n"
              "Tool Use Constraints:\n"
              "You can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them "
              "across separate messages in the same assistant turn, one per message.");
  }
  out->oom |= meta.oom | fns.oom;
  free(meta.p), free(fns.p);
  return ok && (!out->oom || osmos_fail(err, "out of memory"));
}

typedef struct MuseName
{
  char *s, *g; /* the name as rendered and its guide (the client's own text: the sort and de-duplication key) */
  size_t len, glen;
} MuseName;

static int cmp_bytes(const char *a, size_t al, const char *b, size_t bl)
{
  const size_t n = al < bl ? al : bl;
  const int c = n ? memcmp(a, b, n) : 0;
  return c ? c : (al > bl) - (al < bl);
}

static int cmp_name(const void *a, const void *b)
{
  const MuseName *x = a, *y = b;
  const int c = cmp_bytes(x->g, x->glen, y->g, y->glen);
  return c ? c : cmp_bytes(x->s, x->len, y->s, y->len);
}

static bool push_name(MuseName *names, size_t *nn, const char *pre, const Json *nm, const Json *bnm, const char *post)
{
  const char *g = muse_guide(nm, bnm);
  JsonBuf b = {0}, gb = {0};
  json_puts(&b, pre), json_put(&b, nm->s, nm->len), json_puts(&b, post);
  json_puts(&gb, pre), json_put(&gb, g ? g : nm->s, nm->len), json_puts(&gb, post);
  if (b.oom || gb.oom)
    return free(b.p), free(gb.p), false;
  names[*nn] = (MuseName){b.p, gb.p, b.n, gb.n}, (*nn)++;
  return true;
}

bool muse_render_recipients(JsonBuf *out, const Json *tools, const Json *btools, char err[OSMOS_ERR])
{
  json_puts(out,
            "Use the appropriate recipient for each message:\n\n"
            "- \"self\": private reasoning and tool planning.\n"
            "- \"commentary\": user-visible intermediate updates while the assistant will continue working, including "
            "messages sent to the user before or between tool calls.\n");
  MuseName *names = NULL;
  size_t nn = 0;
  bool ok = true;
  if (tools && tools->type == JSON_ARRAY && tools->n)
  {
    names = calloc(tools->n, sizeof *names);
    if (!names)
      return osmos_fail(err, "out of memory");
    const bool bt_ok = btools && btools->type == JSON_ARRAY && btools->n == tools->n;
    bool has_first = false;
    for (size_t i = 0; ok && i < tools->n; i++)
    {
      const Json *t = tools->item[i], *bt = twin(t, bt_ok ? btools->item[i] : NULL);
      if (is_jstr(json_get(t, "type"), "namespace"))
        ok = push_name(names, &nn, "", json_get(t, "name"), json_get(bt, "name"), ".*");
      else if (!has_first)
      {
        const Json *fv = json_get(t, "function");
        const bool wrapped = fv && fv->type == JSON_OBJECT;
        const Json *bfn = twin(wrapped ? fv : t, wrapped ? json_get(bt, "function") : bt);
        ok = push_name(names, &nn, "[func_name] (e.g., ", json_get(wrapped ? fv : t, "name"), json_get(bfn, "name"), ")");
        has_first = true;
      }
    }
    if (ok && nn > 1)
      qsort(names, nn, sizeof *names, cmp_name);
    json_puts(out, "- \"tool\" or \"[tool name]\": the name of the tool to call.\n");
  }
  if (ok)
  {
    json_puts(out,
              "- \"user\": messages that end the assistant turn, such as a completed response or clarification "
              "question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n\n"
              "# Valid recipients: \"self\", \"commentary\"");
    for (size_t i = 0; i < nn; i++)
    {
      if (i && cmp_bytes(names[i].g, names[i].glen, names[i - 1].g, names[i - 1].glen) == 0)
        continue;
      json_puts(out, ", \"");
      muse_esc_header_g(out, names[i].s, names[i].len, names[i].g, names[i].glen);
      json_puts(out, "\"");
    }
    json_puts(out, ", \"user\".");
  }
  for (size_t i = 0; i < nn; i++)
    free(names[i].s), free(names[i].g);
  free(names);
  return ok ? (!out->oom || osmos_fail(err, "out of memory")) : osmos_fail(err, "out of memory");
}

/* a call's arguments object: a JSON string parsed (within the args budget) into *owned, an object as is */
static const Json *call_args(const Json *av, Json **owned)
{
  *owned = NULL;
  if (av && av->type == JSON_STRING)
  {
    char jerr[OSMOS_ERR] = "";
    return *owned = json_parse_within(av->s, av->len, CHAT_ARGS_BUDGET, NULL, jerr);
  }
  return av;
}

bool muse_render_atem(JsonBuf *out, const Json *tc, const Json *btc, char err[OSMOS_ERR])
{
  const Json *fn = json_get(tc, "function");
  const Json *nm = fn && fn->type == JSON_OBJECT ? json_get(fn, "name") : NULL;
  if (!nm || nm->type != JSON_STRING || !nm->len)
    return osmos_fail(err, "tool call missing function name");
  const Json *bfn = twin(fn, json_get(btc, "function"));
  Json *parsed = NULL, *bparsed = NULL;
  const Json *args = call_args(json_get(fn, "arguments"), &parsed);
  if (!args || args->type != JSON_OBJECT)
    return json_free(parsed), osmos_fail(err, "tool call arguments must be a JSON object");
  const Json *bargs = bfn != fn ? call_args(json_get(bfn, "arguments"), &bparsed) : NULL;
  if (!bargs || bargs->type != JSON_OBJECT || bargs->n != args->n)
    bargs = args;

  json_puts(out, MUSECHAT_CALLS_OPEN "\n" MUSECHAT_INVOKE_OPEN);
  muse_esc_attr_g(out, nm->s, nm->len, muse_guide(nm, json_get(bfn, "name")), nm->len);
  json_puts(out, "\">\n");
  for (size_t i = 0; i < args->n; i++)
  {
    json_puts(out, MUSECHAT_PARAM_OPEN);
    const bool bk = bargs->klen[i] == args->klen[i];
    muse_esc_attr_g(out, args->key[i], args->klen[i], bk ? bargs->key[i] : NULL, args->klen[i]);
    json_puts(out, "\">");
    const Json *v = args->item[i], *bv = twin(v, bargs->item[i]);
    if (v->type == JSON_TRUE)
      json_puts(out, "true");
    else if (v->type == JSON_FALSE)
      json_puts(out, "false");
    else if (v->type == JSON_NULL)
      json_puts(out, "null");
    else if (v->type == JSON_STRING)
      muse_esc_g(out, v->s, v->len, muse_guide(v, bv), v->len);
    else
      muse_esc_dump_g(out, v, bv);
    json_puts(out, MUSECHAT_PARAM_CLOSE "\n");
  }
  json_puts(out, MUSECHAT_INVOKE_CLOSE "\n" MUSECHAT_CALLS_CLOSE);
  json_free(parsed), json_free(bparsed);
  return !out->oom || osmos_fail(err, "out of memory");
}
