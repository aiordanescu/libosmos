/* recur_spec_open (osmos/recur/spec.h) on R5-A's format (#93's tests/test_ds4_loop.c, moved): a small adapter written
   here at a small DeepSeek's sites (osmos/ds4/recur.h), every role mapped - then each way one is broken, refused by
   name, a key no allowlist names among them, and the format rules' refusals; then the R5-A's own files
   (~/Models/looped-dsv41, or OSMOS_TEST_LOOP: its root and every checkpoint under checkpoints/) at
   DeepSeek-V4.1-Flash's geometry, when on this machine: every tensor mapped, the adapters on the core and on the
   coda layers the checkpoint's own loop.json lists (v41-000060: 36-37 of 36-39) */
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

#include "osmos/ds4/recur.h"
#include "osmos/recur/spec.h"
#include "osmos/model/tensor.h"
#include "osmos/text/json.h"

static char root[] = "/tmp/test_recur_r5a_XXXXXX";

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
  const char *coda_config;   /* coda/adapter_config.json in place of the good one */
  bool short_coda;           /* the coda's adapter on layer 6 alone (layer 7 the stock one) */
} Case;

static const char *kTargets = "[\"wq_a\",\"wkv\",\"wq_b\",\"wo_a\",\"wo_b\",\"shexp_w1\",\"shexp_w3\",\"shexp_w2\"]";

static void layer_tensors(const Geometry *g, int l, int rank, T *t, int *n)
{
  Ds4RecurModel dm;
  ds4_recur_model(g, -1, &dm);
  static const char *path[DS4_SITES] = {"attn.linears.wq_a", "attn.linears.wkv", "attn.linears.wq_b",
                                             "attn.linears.wo_a", "attn.linears.wo_b", "ffn.shared_experts.w1",
                                             "ffn.shared_experts.w3", "ffn.shared_experts.w2"};
  for (int s = 0; s < DS4_SITES; s++)
  {
    const uint32_t in = dm.site[s].in, out = dm.site[s].out, groups = dm.site[s].groups;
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
    const char *cfg = k == 0 && c->core_config ? c->core_config : k == 1 && c->coda_config ? c->coda_config : kConfig;
    snprintf(s, sizeof s, cfg, layers[k], kTargets);
    text_write(p, s);
    n = 0;
    for (int l = 4 + 2 * k; l < (k ? coda_end : 6); l++)
      layer_tensors(&g, l, 2, t, &n);
    st_case(c, dir, "adapter.safetensors", part[k], t, n);
  }
}

static RecurSpec *open_at(const char *path, const Geometry *g, char *err)
{
  Ds4RecurModel dm;
  ds4_recur_model(g, -1, &dm);
  return recur_spec_open(path, &dm.m, err);
}

static void refused_at(const char *what, const char *path, const char *says)
{
  const Geometry g = small_geo();
  char err[OSMOS_ERR] = "";
  RecurSpec *s = open_at(path, &g, err);
  if (s || !strstr(err, says))
    fprintf(stderr, "  %s: %s\n", what, s ? "accepted" : err);
  assert(!s && strstr(err, says));
  printf("    %-42s -> %s\n", what, strstr(err, ": ") ? strstr(err, ": ") + 2 : err);
}

static void refused(const char *what, const Case *c, const char *says)
{
  write_case(c);
  refused_at(what, root, says);
}

/* every role of an adapter filled: an entry per trained pass after the first, every site of every adapted layer */
static int roles(const RecurSpec *s)
{
  int n = 0;
  assert(s->n_bridges == 1 && s->bridge[0].kind == RECUR_ENTRY_R5A && s->bridge[0].n_slots == s->trained - 1);
  for (int q = 0; q < s->bridge[0].n_slots; q++)
    for (int p = 0; p < RECUR_R5A_PARTS; p++)
      n += s->bridge[0].part[q][p].t != NULL;
  for (int i = 0; i < s->n_lora; i++)
    for (uint32_t k = 0; k < s->lora[i].groups; k++)
      n += (s->lora[i].a[k].t != NULL) + (s->lora[i].b[k].t != NULL);
  return n;
}

/* a layer's LoRAs: DS4_SITES of them, the layer's, in the sites' order, core or coda */
static void layer_loras(const RecurSpec *s, int l, bool coda)
{
  int n = 0;
  for (int i = 0; i < s->n_lora; i++)
    if (s->lora[i].layer == l)
      assert(s->lora[i].site == (uint32_t)n++ && s->lora[i].coda == coda);
  assert(n == (s->adapted[l] ? DS4_SITES : 0));
}

/* a tensor's values as the upload reads them to the GPU (tensor_f32: hip_recur.c's) - n of them, each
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
static int coda_of(const char *dir, bool on[RECUR_LAYERS_MAX])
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
    assert(l >= 0 && l < RECUR_LAYERS_MAX && !on[l]);
    on[l] = true;
  }
  json_free(j);
  return n;
}

static int real(const char *dir)
{
  const Geometry g = ds4_geo();
  char err[OSMOS_ERR] = "";
  RecurSpec *s = open_at(dir, &g, err);
  if (!s)
    fprintf(stderr, "  %s: %s\n", dir, err);
  assert(s && s->n_files == 3 && s->format == RECUR_FMT_R5A);
  bool coda[RECUR_LAYERS_MAX] = {false};
  const int n_coda = coda_of(dir, coda);
  const Gguf *entry = s->file[0], *core = s->file[1], *cf = s->file[2];
  const uint64_t files = entry->n_tensors + core->n_tensors + cf->n_tensors;
  const int n = roles(s);
  char listed[64] = "";
  for (int l = 0, at = 0; l < g.n_layers; l++)
    if (coda[l])
      at += snprintf(listed + at, sizeof listed - (size_t)at, "%s%d", at ? ", " : "", l);
  printf("  %s: core [%d, %d), coda adapters on %s, %d trained passes, ranks %u / %u, scale %g: %llu tensors (entry "
         "%zu, core %zu, coda %zu), %d roles filled, 0 unmapped\n",
         dir, s->core_start, s->core_end, listed, s->trained, s->bridge[0].rank, s->lora[0].rank, s->lora[0].scale,
         (unsigned long long)files, entry->n_tensors, core->n_tensors, cf->n_tensors, n);
  fflush(stdout);
  assert((uint64_t)n == files); /* each tensor one role, each role one tensor */
  assert(s->core_start == 24 && s->core_end == 36 && s->lora[0].rank == 16 && s->lora[0].scale == 2.0f);
  /* an adapter on the core's every layer and on the coda layers the checkpoint lists, on no other */
  for (int l = 0; l < g.n_layers; l++)
  {
    assert(s->adapted[l] == (l >= 24 && (l < 36 || coda[l])));
    layer_loras(s, l, l >= 36);
  }
  /* a layer's tensors: lora_a and lora_b a site, wo_a's a group (30) - the coda's file its listed layers' alone */
  const uint64_t per_layer = 2 * (uint64_t)(DS4_SITES - 1 + g.o_groups);
  assert(n_coda >= 1 && entry->n_tensors == 4 * (uint64_t)(s->trained - 1) &&
         core->n_tensors == (uint64_t)(s->core_end - s->core_start) * per_layer &&
         cf->n_tensors == (uint64_t)n_coda * per_layer);
  /* every value read as the upload reads it: the entries' gates not 0 (a trained entry, not the anchor's copy) */
  const uint64_t hc = g.hc, D = g.n_embd, er = s->bridge[0].rank;
  for (int q = 0; q < s->bridge[0].n_slots; q++)
  {
    const RecurTensor *e = s->bridge[0].part[q];
    assert(values(e[RECUR_R5A_GS].file, e[RECUR_R5A_GS].t, hc * D) |
           values(e[RECUR_R5A_GM].file, e[RECUR_R5A_GM].t, hc * D));
    (void)values(e[RECUR_R5A_A].file, e[RECUR_R5A_A].t, 2 * D * er),
        (void)values(e[RECUR_R5A_B].file, e[RECUR_R5A_B].t, er * D);
  }
  Ds4RecurModel dm;
  ds4_recur_model(&g, -1, &dm);
  for (int i = 0; i < s->n_lora; i++)
  {
    const RecurLora *lo = &s->lora[i];
    const RecurSite *site = &dm.site[lo->site];
    for (uint32_t k = 0; k < lo->groups; k++)
      (void)values(lo->a[k].file, lo->a[k].t, (uint64_t)site->in * lo->rank),
          (void)values(lo->b[k].file, lo->b[k].t, (uint64_t)lo->rank * site->out);
  }
  recur_spec_close(s);
  return 1;
}

/* a checkpoint file with a sidecar .json of the given text (the other formats' shape), its path into out */
static void sidecar(char *out, size_t cap, const char *name, const char *json)
{
  char p[1024];
  pathf(out, cap, "%s/%s.safetensors", root, name);
  st_write(out, &(T){"x", "F32", 1, 1}, 1);
  pathf(p, sizeof p, "%s/%s.json", root, name);
  text_write(p, json);
}

int main(void)
{
  printf("[test_recur_r5a] start\n");
  assert(mkdtemp(root));
  const Case good = {0};
  write_case(&good);
  const Geometry g = small_geo();
  char err[OSMOS_ERR] = "";
  RecurSpec *s = open_at(root, &g, err);
  if (!s)
    fprintf(stderr, "  %s\n", err);
  assert(s && s->core_start == 4 && s->core_end == 6 && s->trained == 3 && s->bridge[0].rank == 4 &&
         s->lora[0].rank == 2 && s->lora[0].scale == 2.0f && s->hc == 2 && s->d == 32 && s->format == RECUR_FMT_R5A &&
         !strcmp(s->version, "sushi-dsv41-loop-v1") && s->n_ident == 6 && s->cd.omega == 0.0f);
  uint64_t files = s->file[0]->n_tensors + s->file[1]->n_tensors + s->file[2]->n_tensors;
  assert((uint64_t)roles(s) == files && files == 8 + 4 * 2 * (7 + 2));
  for (int l = 0; l < g.n_layers; l++)
    assert(s->adapted[l] == (l >= 4)), layer_loras(s, l, l >= 6);
  recur_spec_close(s);
  printf("  the small adapter: %llu tensors, each its one role (2 entries, 4 layers of 8 sites, wo_a in 2 groups)\n",
         (unsigned long long)files);

  const Case shorter = {.loop_json = kLoopShort, .short_coda = true};
  write_case(&shorter);
  s = open_at(root, &g, err);
  if (!s)
    fprintf(stderr, "  %s\n", err);
  assert(s && s->adapted[6] && !s->adapted[7] && s->file[2]->n_tensors == 2 * (7 + 2) && roles(s) == 8 + 3 * 2 * (7 + 2));
  recur_spec_close(s);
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

  /* a key no allowlist names, in each of the format's objects */
  const char *keyed[][3] = {
      {"a key loop.json does not know", "\"control\":false", "\"control\":false,\"zero_gate\":{}"},
      {"a key a part does not know", "\"layers\":[4,5],", "\"layers\":[4,5],\"dropout\":0.1,"},
      {"a third part", "}}}", "},\"mid\":{}}}"},
  };
  for (size_t i = 0; i < sizeof keyed / sizeof *keyed; i++)
  {
    const char *at = strstr(kLoop, keyed[i][1]);
    assert(at);
    snprintf(bad, sizeof bad, "%.*s%s%s", (int)(at - kLoop), kLoop, keyed[i][2], at + strlen(keyed[i][1]));
    refused(keyed[i][0], &(Case){.loop_json = bad}, i == 2 ? "adapters" : i ? "dropout" : "zero_gate");
  }
  refused("a key adapter_config.json does not know", &(Case){.coda_config = "{\"rank\":2,\"alpha\":4.0,"
                                                                             "\"adapter_layers\":%s,\"targets\":%s,"
                                                                             "\"wo_a_groups\":2,\"lora_dropout\":0}"},
          "lora_dropout: not a key this build reads");
  refused("loop.json cut short", &(Case){.loop_json = "{\"format\":\"sushi-dsv41-loop-v1\",\"core\":[4,"},
          "not a JSON object");
  {
    char *exact = malloc((1u << 20) + 1), p[1024], body[2048];
    assert(exact);
    const int n = snprintf(body, sizeof body, kLoop, kTargets, kTargets);
    assert(n > 0 && (size_t)n < sizeof body);
    memset(exact, ' ', 1u << 20);
    memcpy(exact, body, (size_t)n);
    exact[1u << 20] = 0;
    write_case(&good);
    pathf(p, sizeof p, "%s/loop.json", root);
    text_write(p, exact);
    free(exact);
    RecurSpec *ok_exact = open_at(root, &g, err);
    if (!ok_exact)
      fprintf(stderr, "  exact 1 MiB loop.json refused: %s\n", err);
    assert(ok_exact);
    recur_spec_close(ok_exact);
    printf("    %-42s -> accepted\n", "loop.json of exact 1 MiB");
  }
  {
    char *big = malloc((1u << 20) + 64), p[1024];
    assert(big);
    memset(big, ' ', (1u << 20) + 32);
    memcpy(big, "{\"format\":\"sushi-dsv41-loop-v1\"", strlen("{\"format\":\"sushi-dsv41-loop-v1\""));
    big[(1u << 20) + 32] = '}', big[(1u << 20) + 33] = 0;
    write_case(&good);
    pathf(p, sizeof p, "%s/loop.json", root);
    text_write(p, big);
    free(big);
    refused_at("loop.json past 1 MiB", root, "at most 1 MiB");
  }
  /* strict integer parsing in tensor names (no leading '+' or whitespace accepted by sscanf %d) */
  refused("signed block index in tensor name", &(Case){.extra = "core/blocks.+4.attn.linears.wq_a.lora_a"},
          "not a tensor of this part's layers");
  refused("whitespace block index in tensor name", &(Case){.extra = "core/blocks. 4.attn.linears.wq_a.lora_a"},
          "not a tensor of this part's layers");
  refused("signed entry pass in tensor name", &(Case){.extra = "entr/entry.p+1.gs"},
          "not a tensor of the loop's entries");
  refused("signed group index in tensor name", &(Case){.extra = "core/blocks.4.attn.linears.wo_a.g+0.lora_a"},
          "a group g0 .. g1");
  /* DS4 repeatable-core guards: 1-layer core refused (membrane holds per layer), non-ix_source start refused when an
     ix_source runs inside the core */
  {
    const char *at = strstr(kLoop, "\"core\":[4,6]");
    assert(at);
    snprintf(bad, sizeof bad, "%.*s\"core\":[4,5]%s", (int)(at - kLoop), kLoop, at + strlen("\"core\":[4,6]"));
    refused("a 1-layer core on DS4", &(Case){.loop_json = bad}, "1-layer");
  }
  {
    Geometry gix = small_geo();
    gix.ix_source[5] = true; /* layer 5 overwrites b->sel, layer 4 does not recompute it */
    write_case(&good);
    osmos_clear(err);
    RecurSpec *bad_ix = open_at(root, &gix, err);
    assert(!bad_ix && strstr(err, "indexer"));
    printf("    %-42s -> %s\n", "core starting past its ix_source", strstr(err, ": ") ? strstr(err, ": ") + 2 : err);
    gix.ix_source[4] = true; /* layer 4 recomputes b->sel each pass: accepted */
    osmos_clear(err);
    RecurSpec *ok_ix = open_at(root, &gix, err);
    assert(ok_ix);
    recur_spec_close(ok_ix);
  }
  printf("  the format rules:\n");
  char path[1024];
  pathf(path, sizeof path, "%s/nothing", root);
  refused_at("nothing at the path", path, "not there");
  pathf(path, sizeof path, "%s/core", root);
  refused_at("a directory without loop.json", path, "not an adapter this build knows");
  sidecar(path, sizeof path, "ckpt", "{\"version\": 3, \"arch\": \"qwen4_exp\"}");
  refused_at("alesha-v3's checkpoint", path, "alesha-v3");
  sidecar(path, sizeof path, "l4hc", "{\"version\": \"loop4-hc-v3.0-zero-lora\"}");
  refused_at("Loop4-HC's checkpoint", path, "Loop4-HC");
  sidecar(path, sizeof path, "other", "{\"version\": 7}");
  refused_at("a checkpoint of another version", path, "not one this build knows");

  char home[1024];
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
  printf("[test_recur_r5a] ok\n");
  return 0;
}
