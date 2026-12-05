/* ds4_loop_create (osmos/ds4/loop.h): a small adapter written here, every role mapped - then each way one is broken,
   refused by name; then the R5-A's own files (~/Models/looped-dsv41, or OSMOS_TEST_LOOP: its root and every
   checkpoint under checkpoints/) at DeepSeek-V4.1-Flash's geometry, when on this machine: every tensor mapped, the
   adapters on the core and on the coda layers the checkpoint's own loop.json lists (v41-000060: 36-37 of 36-39) */
#include <assert.h>
#include <stdarg.h>
#include <dirent.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "osmos/ds4/loop.h"
#include "osmos/model/tensor.h"
#include "osmos/text/json.h"

static char root[] = "/tmp/test_ds4_loop_XXXXXX";

/* the small model: 8 layers, sources at 1 (the candidate blocks') and 3 (ratio 1), Engram at 2, the core 4 .. 5, the
   coda 6 .. 7 */
static Geometry small_geo(void)
{
  Geometry g = {0};
  g.n_layers = 8, g.n_embd = 32, g.hc = 2, g.q_lora = 16, g.head_dim = 16, g.n_heads = 2, g.o_groups = 2,
  g.o_lora = 8, g.expert_ff = 24, g.cand_source = 1;
  for (int l = 0; l < g.n_layers; l++)
    g.compress[l] = l ? 1 : 0, g.kv_from[l] = l ? (l < 3 ? 1 : 3) : -1;
  g.kv_source[1] = g.kv_source[3] = true;
  g.engram[2] = true;
  return g;
}

/* DeepSeek-V4.1-Flash-1017 (the inventory's: .research/ds4-forward-inventory.md) */
static Geometry ds4_geo(void)
{
  Geometry g = {0};
  g.n_layers = 40, g.n_embd = 5120, g.hc = 4, g.q_lora = 1280, g.head_dim = 512, g.n_heads = 64, g.o_groups = 8,
  g.o_lora = 1024, g.expert_ff = 2304, g.cand_source = 20;
  for (int l = 0; l < g.n_layers; l++)
  {
    g.compress[l] = l < 2 ? 0 : l < 20 ? 2 : 1;
    g.kv_from[l] = l < 2 ? -1 : l < 8 ? 2 : l < 14 ? 8 : l < 20 ? 14 : 20;
  }
  g.kv_source[2] = g.kv_source[8] = g.kv_source[14] = g.kv_source[20] = true;
  g.engram[1] = g.engram[14] = true;
  return g;
}

/* a path into out, asserted whole */
static void pathf(char *out, size_t cap, const char *fmt, ...)
{
  va_list ap;
  va_start(ap, fmt);
  const int n = vsnprintf(out, cap, fmt, ap);
  va_end(ap);
  assert(n > 0 && (size_t)n < cap);
}

typedef struct
{
  char name[96];
  const char *dtype;
  uint64_t rows, cols;
} T;

/* a safetensors file of the tensors (zeros) */
static void st_write(const char *path, const T *t, int n)
{
  char *h = malloc(1 << 20);
  size_t at = 0;
  uint64_t off = 0;
  at += (size_t)sprintf(h + at, "{");
  for (int i = 0; i < n; i++)
  {
    const uint64_t bytes = t[i].rows * t[i].cols * (strcmp(t[i].dtype, "F32") ? 2 : 4);
    at += (size_t)sprintf(h + at, "%s\"%s\":{\"dtype\":\"%s\",\"shape\":[%llu,%llu],\"data_offsets\":[%llu,%llu]}",
                          i ? "," : "", t[i].name, t[i].dtype, (unsigned long long)t[i].rows,
                          (unsigned long long)t[i].cols, (unsigned long long)off, (unsigned long long)(off + bytes));
    off += bytes;
  }
  at += (size_t)sprintf(h + at, "}");
  FILE *f = fopen(path, "wb");
  assert(f);
  uint8_t len8[8];
  for (int i = 0; i < 8; i++)
    len8[i] = (uint8_t)((uint64_t)at >> (8 * i));
  assert(fwrite(len8, 1, 8, f) == 8 && fwrite(h, 1, at, f) == at);
  for (uint64_t i = 0; i < off; i++)
    fputc(0, f);
  fclose(f);
  free(h);
}

static void text_write(const char *path, const char *s)
{
  FILE *f = fopen(path, "wb");
  assert(f && fputs(s, f) >= 0);
  fclose(f);
}

/* the small adapter's parts, each breakable: what a case changes */
typedef struct
{
  const char *drop;          /* a tensor left out */
  const char *extra;         /* a tensor no role takes */
  const char *wide;          /* a tensor one column wider */
  const char *f16;           /* a tensor as F16 */
  const char *loop_json;     /* loop.json in place of the good one */
  const char *core_config;   /* core/adapter_config.json in place of the good one */
  bool short_coda;           /* the coda's adapter on layer 6 alone (layer 7 the stock one) */
} Case;

static const char *kTargets = "[\"wq_a\",\"wkv\",\"wq_b\",\"wo_a\",\"wo_b\",\"shexp_w1\",\"shexp_w3\",\"shexp_w2\"]";

static void layer_tensors(const Geometry *g, int l, int rank, T *t, int *n)
{
  static const char *path[DS4_LORA_SITES] = {"attn.linears.wq_a", "attn.linears.wkv", "attn.linears.wq_b",
                                             "attn.linears.wo_a", "attn.linears.wo_b", "ffn.shared_experts.w1",
                                             "ffn.shared_experts.w3", "ffn.shared_experts.w2"};
  for (int s = 0; s < DS4_LORA_SITES; s++)
  {
    uint32_t in, out, groups;
    assert(ds4_lora_dims(g, (Ds4LoraSite)s, &in, &out, &groups));
    for (uint32_t k = 0; k < groups; k++)
    {
      char grp[16] = "";
      if (groups > 1)
        snprintf(grp, sizeof grp, ".g%u", k);
      T a = {"", "F32", in, (uint64_t)rank}, b = {"", "F32", (uint64_t)rank, out};
      snprintf(a.name, sizeof a.name, "blocks.%d.%s%s.lora_a", l, path[s], grp);
      snprintf(b.name, sizeof b.name, "blocks.%d.%s%s.lora_b", l, path[s], grp);
      t[(*n)++] = a, t[(*n)++] = b;
    }
  }
}

/* t[] past the case's changes, into dir/name */
static void st_case(const Case *c, const char *dir, const char *name, const char *tag, T *t, int n)
{
  int m = 0;
  for (int i = 0; i < n; i++)
  {
    if (c->drop && !strcmp(t[i].name, c->drop))
      continue;
    if (c->wide && !strcmp(t[i].name, c->wide))
      t[i].cols++;
    if (c->f16 && !strcmp(t[i].name, c->f16))
      t[i].dtype = "F16";
    t[m++] = t[i];
  }
  if (c->extra && !strncmp(c->extra, tag, 4)) /* (the extra's file: "<tag>/<name>") */
    t[m++] = (T){"", "F32", 1, 1}, snprintf(t[m - 1].name, sizeof t[m - 1].name, "%s", c->extra + 5);
  char path[1024];
  pathf(path, sizeof path, "%s/%s", dir, name);
  st_write(path, t, m);
}

static const char *kLoop = "{\"format\":\"sushi-dsv41-loop-v1\",\"core\":[4,6],\"coda\":[6,7],\"passes\":3,"
                           "\"entry_rank\":4,\"hidden\":32,\"hc_mult\":2,\"lora_rank\":2,\"lora_scale\":2.0,"
                           "\"lora_round\":\"trainer\",\"control\":false,\"adapters\":{\"core\":{\"layers\":[4,5],"
                           "\"targets\":%s},\"coda\":{\"layers\":[6,7],\"targets\":%s}}}";
static const char *kConfig = "{\"rank\":2,\"alpha\":4.0,\"adapter_layers\":%s,\"expert_adapter_layers\":[],"
                             "\"targets\":%s,\"wo_a_groups\":2}";
/* v41-000060's shape: the coda's adapter on fewer layers than follow the core, its count and the plain delta said */
static const char *kLoopShort = "{\"format\":\"sushi-dsv41-loop-v1\",\"core\":[4,6],\"coda\":[6],\"passes\":3,"
                                "\"entry_rank\":4,\"hidden\":32,\"hc_mult\":2,\"lora_rank\":2,\"lora_scale\":2.0,"
                                "\"lora_round\":\"trainer\",\"control\":false,\"delta_rms_match\":false,"
                                "\"adapters\":{\"core\":{\"layers\":[4,5],\"targets\":%s},\"coda\":{\"layers\":[6],"
                                "\"targets\":%s}},\"coda_lora_layers\":1}";

static void write_case(const Case *c)
{
  const Geometry g = small_geo();
  char p[1024], s[2048];
  pathf(p, sizeof p, "%s/loop.json", root);
  snprintf(s, sizeof s, c->loop_json ? c->loop_json : kLoop, kTargets, kTargets);
  text_write(p, s);
  static T t[512];
  int n = 0;
  for (int q = 1; q < 3; q++)
  {
    const struct { const char *part; uint64_t rows, cols; } e[] = {{"gs", 2, 32}, {"gm", 2, 32}, {"a", 64, 4}, {"b", 4, 32}};
    for (int k = 0; k < 4; k++)
    {
      t[n] = (T){"", "F32", e[k].rows, e[k].cols};
      snprintf(t[n++].name, sizeof t[0].name, "entry.p%d.%s", q, e[k].part);
    }
  }
  st_case(c, root, "entry.safetensors", "entr", t, n);
  const int coda_end = c->short_coda ? 7 : 8;
  const char *part[2] = {"core", "coda"}, *layers[2] = {"[4,5]", c->short_coda ? "[6]" : "[6,7]"};
  for (int k = 0; k < 2; k++)
  {
    char dir[1024];
    pathf(dir, sizeof dir, "%s/%s", root, part[k]);
    mkdir(dir, 0755);
    pathf(p, sizeof p, "%s/adapter_config.json", dir);
    snprintf(s, sizeof s, k == 0 && c->core_config ? c->core_config : kConfig, layers[k], kTargets);
    text_write(p, s);
    n = 0;
    for (int l = 4 + 2 * k; l < (k ? coda_end : 6); l++)
      layer_tensors(&g, l, 2, t, &n);
    st_case(c, dir, "adapter.safetensors", part[k], t, n);
  }
}

static void refused(const char *what, const Case *c, const char *says)
{
  write_case(c);
  const Geometry g = small_geo();
  char err[OSMOS_ERR] = "";
  Ds4Loop *lp = ds4_loop_create(root, &g, err);
  if (lp || !strstr(err, says))
    fprintf(stderr, "  %s: %s\n", what, lp ? "accepted" : err);
  assert(!lp && strstr(err, says));
  printf("    %-42s -> %s\n", what, strstr(err, ": ") ? strstr(err, ": ") + 2 : err);
}

/* every role of an adapter filled: an entry per trained pass after the first, every site of every adapted layer */
static int roles(const Ds4Loop *lp, const Geometry *g)
{
  int n = 0;
  for (int q = 1; q < lp->passes; q++)
    n += 4 * (lp->entry[q].gs && lp->entry[q].gm && lp->entry[q].a && lp->entry[q].b);
  for (int l = 0; l < g->n_layers; l++)
    for (int s = 0; lp->layer[l].file && s < DS4_LORA_SITES; s++)
    {
      uint32_t in, out, groups;
      assert(ds4_lora_dims(g, (Ds4LoraSite)s, &in, &out, &groups));
      for (uint32_t k = 0; k < groups; k++)
        n += (lp->layer[l].site[s].a[k] != NULL) + (lp->layer[l].site[s].b[k] != NULL);
    }
  return n;
}

/* a tensor's values as the forward reads them to the GPU (tensor_f32: hip_ds4_loop.c's put_f32) - n of them, each
   finite; whether one is not 0 */
static bool values(const Gguf *file, const GgufTensor *t, uint64_t n)
{
  uint64_t got = 0;
  float *v = tensor_f32(file, t, &got);
  assert(v && got == n);
  bool any = false;
  for (uint64_t i = 0; i < n; i++)
    assert(isfinite(v[i])), any |= v[i] != 0.0f;
  free(v);
  return any;
}

/* a checkpoint's own coda (its loop.json's "coda", read here, not by the loader): its layers into on[], their count */
static int coda_of(const char *dir, bool on[WEIGHTS_MAX_LAYERS])
{
  enum { kText = 1 << 16 };
  char path[1024 + 256], jerr[OSMOS_ERR] = "", *text = malloc(kText);
  pathf(path, sizeof path, "%s/loop.json", dir);
  FILE *f = fopen(path, "rb");
  assert(f && text);
  const size_t len = fread(text, 1, kText, f);
  fclose(f);
  Json *j = len < kText ? json_parse(text, len, jerr) : NULL;
  free(text);
  const Json *c = j ? json_get(j, "coda") : NULL;
  assert(c && c->type == JSON_ARRAY);
  const int n = (int)c->n;
  for (int i = 0; i < n; i++)
  {
    const int l = c->item[i]->type == JSON_INT ? atoi(c->item[i]->s) : -1;
    assert(l >= 0 && l < WEIGHTS_MAX_LAYERS && !on[l]);
    on[l] = true;
  }
  json_free(j);
  return n;
}

static int real(const char *dir)
{
  const Geometry g = ds4_geo();
  char err[OSMOS_ERR] = "";
  Ds4Loop *lp = ds4_loop_create(dir, &g, err);
  if (!lp)
    fprintf(stderr, "  %s: %s\n", dir, err);
  assert(lp);
  bool coda[WEIGHTS_MAX_LAYERS] = {false};
  const int n_coda = coda_of(dir, coda);
  const uint64_t files = lp->entry_file->n_tensors + lp->core_file->n_tensors + lp->coda_file->n_tensors;
  const int n = roles(lp, &g);
  char listed[64] = "";
  for (int l = 0, at = 0; l < g.n_layers; l++)
    if (coda[l])
      at += snprintf(listed + at, sizeof listed - (size_t)at, "%s%d", at ? ", " : "", l);
  printf("  %s: core [%d, %d), coda adapters on %s, %d trained passes, ranks %d / %d, scale %g: %llu tensors (entry "
         "%zu, core %zu, coda %zu), %d roles filled, 0 unmapped\n",
         dir, lp->core_start, lp->core_end, listed, lp->passes, lp->entry_rank, lp->rank, lp->scale,
         (unsigned long long)files, lp->entry_file->n_tensors, lp->core_file->n_tensors, lp->coda_file->n_tensors, n);
  fflush(stdout);
  assert((uint64_t)n == files); /* each tensor one role, each role one tensor */
  assert(lp->core_start == 24 && lp->core_end == 36 && lp->rank == 16 && lp->scale == 2.0f);
  /* an adapter on the core's every layer and on the coda layers the checkpoint lists, on no other */
  for (int l = 0; l < g.n_layers; l++)
    assert(lp->layer[l].file == (l < 24 ? NULL : l < 36 ? lp->core_file : coda[l] ? lp->coda_file : NULL));
  /* a layer's tensors: lora_a and lora_b a site, wo_a's a group (30) - the coda's file its listed layers' alone */
  const uint64_t per_layer = 2 * (uint64_t)(DS4_LORA_SITES - 1 + g.o_groups);
  assert(n_coda >= 1 && lp->entry_file->n_tensors == 4 * (uint64_t)(lp->passes - 1) &&
         lp->core_file->n_tensors == (uint64_t)(lp->core_end - lp->core_start) * per_layer &&
         lp->coda_file->n_tensors == (uint64_t)n_coda * per_layer);
  /* every value read as the forward reads it: the entries' gates not 0 (a trained entry, not the anchor's copy) */
  const uint64_t hc = g.hc, D = g.n_embd, er = (uint64_t)lp->entry_rank, r = (uint64_t)lp->rank;
  for (int q = 1; q < lp->passes; q++)
  {
    const Ds4LoopEntry *e = &lp->entry[q];
    assert(values(lp->entry_file, e->gs, hc * D) | values(lp->entry_file, e->gm, hc * D));
    (void)values(lp->entry_file, e->a, 2 * D * er), (void)values(lp->entry_file, e->b, er * D);
  }
  for (int l = 24; l < 40; l++)
    for (int s = 0; lp->layer[l].file && s < DS4_LORA_SITES; s++)
    {
      uint32_t in, out, groups;
      assert(ds4_lora_dims(&g, (Ds4LoraSite)s, &in, &out, &groups));
      for (uint32_t k = 0; k < groups; k++)
        (void)values(lp->layer[l].file, lp->layer[l].site[s].a[k], in * r),
            (void)values(lp->layer[l].file, lp->layer[l].site[s].b[k], r * out);
    }
  ds4_loop_destroy(lp);
  return 1;
}

/* the visits (ds4_loop_visit): T 1 the stock order; at DeepSeek's 40 layers and core [24, 36) each T's order the
   reference's - the prelude, the core T times, the coda - and each visit's ring slot its own (no two share one) */
enum
{
  kLayers = 40,
  kCoreStart = 24,
  kCoreEnd = 36,
  kCore = kCoreEnd - kCoreStart
};
static void schedule(void)
{
  int pass;
  assert(ds4_loop_visits(kLayers, kCoreStart, kCoreEnd, 1) == kLayers);
  for (int v = 0; v < kLayers; v++)
    assert(ds4_loop_visit(kLayers, kCoreStart, kCoreEnd, 1, v, &pass) == v && pass == 0);
  for (int T = 2; T <= DS4_LOOP_PASSES_MAX; T++)
  {
    const int n = ds4_loop_visits(kLayers, kCoreStart, kCoreEnd, T);
    assert(n == kLayers + (T - 1) * kCore);
    bool slot[kLayers + (DS4_LOOP_PASSES_MAX - 1) * kCore] = {false};
    int v = 0;
    for (int l = 0; l < kCoreEnd; l++, v++) /* the prelude, the core's pass 0 */
      assert(ds4_loop_visit(kLayers, kCoreStart, kCoreEnd, T, v, &pass) == l && pass == 0);
    for (int p = 1; p < T; p++)
      for (int l = kCoreStart; l < kCoreEnd; l++, v++)
        assert(ds4_loop_visit(kLayers, kCoreStart, kCoreEnd, T, v, &pass) == l && pass == p);
    for (int l = kCoreEnd; l < kLayers; l++, v++) /* the coda */
      assert(ds4_loop_visit(kLayers, kCoreStart, kCoreEnd, T, v, &pass) == l && pass == 0);
    assert(v == n);
    for (v = 0; v < n; v++)
    {
      const int l = ds4_loop_visit(kLayers, kCoreStart, kCoreEnd, T, v, &pass);
      const int s = ds4_loop_slot(kLayers, kCoreStart, kCoreEnd, l, pass);
      assert(s >= 0 && s < n && !slot[s]);
      slot[s] = true;
    }
  }
  printf("  the visits: T 1 the stock order; T 2 .. %d the prelude, the core T times, the coda - each its own ring\n",
         DS4_LOOP_PASSES_MAX);
}

int main(void)
{
  printf("[test_ds4_loop] start\n");
  assert(mkdtemp(root));
  const Case good = {0};
  write_case(&good);
  const Geometry g = small_geo();
  char err[OSMOS_ERR] = "";
  Ds4Loop *lp = ds4_loop_create(root, &g, err);
  if (!lp)
    fprintf(stderr, "  %s\n", err);
  assert(lp && lp->core_start == 4 && lp->core_end == 6 && lp->passes == 3 && lp->entry_rank == 4 && lp->rank == 2 &&
         lp->scale == 2.0f);
  const uint64_t files = lp->entry_file->n_tensors + lp->core_file->n_tensors + lp->coda_file->n_tensors;
  assert((uint64_t)roles(lp, &g) == files && files == 8 + 4 * 2 * (7 + 2));
  for (int l = 0; l < g.n_layers; l++)
    assert(lp->layer[l].file == (l < 4 ? NULL : l < 6 ? lp->core_file : lp->coda_file));
  ds4_loop_destroy(lp);
  printf("  the small adapter: %llu tensors, each its one role (2 entries, 4 layers of 8 sites, wo_a in 2 groups)\n",
         (unsigned long long)files);

  const Case shorter = {.loop_json = kLoopShort, .short_coda = true};
  write_case(&shorter);
  lp = ds4_loop_create(root, &g, err);
  if (!lp)
    fprintf(stderr, "  %s\n", err);
  assert(lp && lp->layer[6].file == lp->coda_file && !lp->layer[7].file &&
         lp->coda_file->n_tensors == 2 * (7 + 2) && roles(lp, &g) == 8 + 3 * 2 * (7 + 2));
  ds4_loop_destroy(lp);
  printf("  a coda adapted on layer 6 alone (coda_lora_layers 1, delta_rms_match false): layer 7 the stock one\n");

  printf("  each way it is broken, refused:\n");
  refused("a tensor missing", &(Case){.drop = "blocks.5.attn.linears.wo_a.g1.lora_b"}, "lora_a and lora_b needed");
  refused("an entry missing", &(Case){.drop = "entry.p2.gm"}, "gs, gm, a and b needed");
  refused("a tensor no role takes", &(Case){.extra = "core/blocks.4.attn.linears.wq_c.lora_a"},
          "not a site this build adapts");
  refused("a layer outside the part", &(Case){.extra = "core/blocks.6.attn.linears.wq_a.lora_a"},
          "not a tensor of this part's layers");
  refused("a group past wo_a's", &(Case){.extra = "core/blocks.4.attn.linears.wo_a.g2.lora_a"}, "a group g0 .. g1");
  refused("an entry past the trained passes", &(Case){.extra = "entr/entry.p3.gs"}, "not a tensor of the loop's entries");
  refused("a tensor of another shape", &(Case){.wide = "blocks.6.ffn.shared_experts.w2.lora_b"}, "expected");
  refused("a tensor of another type (F16)", &(Case){.f16 = "blocks.4.attn.linears.wq_b.lora_a"},
          "a dtype this build does not read");
  char bad[2048];
  const struct
  {
    const char *what, *from, *to, *says;
  } edits[] = {
      {"another format", "sushi-dsv41-loop-v1", "sushi-dsv41-loop-v2", "format"},
      {"one trained pass", "\"passes\":3", "\"passes\":1", "passes"},
      {"another hidden size", "\"hidden\":32", "\"hidden\":64", "hidden"},
      {"a rank not a power of two", "\"entry_rank\":4", "\"entry_rank\":3", "powers of two"},
      {"control (adapters on pass 0)", "\"control\":false", "\"control\":true", "control"},
      {"another rounding", "\"trainer\"", "\"bf16\"", "lora_round"},
      {"a core holding a KV source", "\"core\":[4,6]", "\"core\":[3,6]", "keeps state of its own"},
      {"a core holding Engram", "\"core\":[4,6]", "\"core\":[2,6]", "keeps state of its own"},
      {"a core past the candidate source", "\"core\":[4,6]", "\"core\":[1,6]", "candidate blocks"},
      {"a coda not its adapters'", "\"coda\":[6,7]", "\"coda\":[6]", "coda"},
      {"an RMS-matched delta", "\"control\":false", "\"control\":false,\"delta_rms_match\":true",
       "delta_rms_match"},
      {"delta_rms_match not a boolean", "\"control\":false", "\"control\":false,\"delta_rms_match\":0",
       "delta_rms_match"},
      {"coda_lora_layers not the coda's count", "\"control\":false", "\"control\":false,\"coda_lora_layers\":1",
       "coda_lora_layers"},
      {"coda_lora_layers not a count", "\"control\":false", "\"control\":false,\"coda_lora_layers\":\"2\"",
       "coda_lora_layers"},
      {"a target unknown", "\"targets\":%s},\"coda", "\"targets\":[\"wq_a\",\"wkv\",\"wq_b\",\"wo_a\",\"wo_b\","
                                                    "\"shexp_w1\",\"shexp_w3\",\"router\"]},\"coda", "router"},
  };
  for (size_t i = 0; i < sizeof edits / sizeof *edits; i++)
  {
    const char *at = strstr(kLoop, edits[i].from);
    assert(at);
    snprintf(bad, sizeof bad, "%.*s%s%s", (int)(at - kLoop), kLoop, edits[i].to, at + strlen(edits[i].from));
    refused(edits[i].what, &(Case){.loop_json = bad}, edits[i].says);
  }
  refused("an adapter's rank not loop.json's", &(Case){.core_config = "{\"rank\":4,\"alpha\":8.0,\"adapter_layers\":%s,"
                                                                       "\"targets\":%s,\"wo_a_groups\":2}"},
          "lora_rank");
  refused("an adapter's scale not loop.json's", &(Case){.core_config = "{\"rank\":2,\"alpha\":2.0,\"adapter_layers\":%s,"
                                                                        "\"targets\":%s,\"wo_a_groups\":2}"},
          "lora_scale");
  refused("routed experts adapted", &(Case){.core_config = "{\"rank\":2,\"alpha\":4.0,\"adapter_layers\":%s,"
                                                            "\"expert_adapter_layers\":[4],\"targets\":%s,"
                                                            "\"wo_a_groups\":2}"},
          "routed experts");

  schedule();

  char home[1024], path[1024];
  pathf(home, sizeof home, "%s/Models/looped-dsv41", getenv("HOME") ? getenv("HOME") : "");
  const char *dir = getenv("OSMOS_TEST_LOOP") ? getenv("OSMOS_TEST_LOOP") : home;
  pathf(path, sizeof path, "%s/loop.json", dir);
  if (access(path, R_OK))
    printf("  the R5-A's files: skipped (none at %s; OSMOS_TEST_LOOP=<its root>)\n", dir);
  else
  {
    int n = real(dir);
    pathf(path, sizeof path, "%s/checkpoints", dir);
    DIR *d = opendir(path);
    for (struct dirent *e; d && (e = readdir(d));)
    {
      char sub[1024 + 256];
      pathf(sub, sizeof sub, "%s/%s/loop.json", path, e->d_name);
      if (e->d_name[0] != '.' && !access(sub, R_OK))
        pathf(sub, sizeof sub, "%s/%s", path, e->d_name), n += real(sub);
    }
    if (d)
      closedir(d);
    printf("  the R5-A's files: %d adapters, every tensor mapped, every value read finite\n", n);
  }
  printf("[test_ds4_loop] ok\n");
  return 0;
}
