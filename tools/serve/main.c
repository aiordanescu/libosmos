/* osmos-serve: the engine over stdin / stdout in maya's DeepSeek serve protocol (its src/ds4/ds4_main.cpp), so its
   harnesses drive this engine as they drive maya's (DESIGN.md, "serving").

     osmos-serve --model <first shard> [--engram <gguf>] [--picks <file>] [--dspark <dir>] [--max-context N]
                     [--budget GiB|auto] [--fill GiB] [--max-tokens N] [--eos id,id] [--parallel N] [--no-guess]
                     [--stream-ngram] [--kv-q8] [--no-int8] [--overlay <gguf>] [--lsa <maps>] [--answer-after <text>]
                     [--profile] [--rope-stages <from:factor,...>] [--npu <dir> [--npu-share S]] [--stats]
                     [--no-fit-hint] [--draft-max N] [--keep N] [--no-draft-depth] [--drafter-feature mean|hc_mixed]
                     [--vision <mmproj> [--vision-tokens N] | --vision-rows <dir>]
                     [--recur <path> --recur-passes T [--recur-cd omega] [--recur-cd-ref prev|first]
                      [--recur-prompt-split]]
                     [--no-slots | --slot-cap N --slot-dir <dir> --slot-gb GB --slot-min N --slot-ram-gb GB
                      --slot-days D] [--serve]
     osmos-serve --version

   in:  GEN <max_new> [rid=<r>] [spec=<0|1>] [mark=<n>] [temp=<t>] [top_p=<p>] [top_k=<k>] [seed=<s>]
            [img=<at>:<hash>,...] <id,id,...>
        IMG [rid=<r>] <hash> <path>   STOP [<rid>]   QUIT
   out: READY <max_ctx> stop[ multi=N] / IMG [<rid>] <hash> <t> <h> <w> / T [<rid>] <token> / PP [<rid>] <done> <total> <ms> <tok/s> <reused> /
        DONE [<rid>] <produced> <prompt> <prompt_ms> <decode_ms> <finish> <accepted> <drafted> <reused> 0 0 /
        ERR [<rid>] <reason> / NOTE <text> (before READY, `NOTE reads apart: ...` where the family's prompt and decode
        are two maths: a next turn then reuses its prompt's point, its earlier answer read again)

   one conversation or --parallel N at once (multi.c, round.c: --parallel GEN needs rid=, every line carries it).
   with --dspark a GEN drafts unless it says spec=0 (maya's default: as the engine was started).
   --budget auto (the default) sizes to this machine in whole builds, its first step the last start's budget for the
   same flags, model and version (a hint beside the model, .osmos-fit-<hash>: build.c); --no-fit-hint sizes from cold.
   --no-guess: no experts guessed a layer ahead (OsmosOptions' no_guess - a model whose misses are few).
   --overlay: a GGUF whose tensors stand in for the model's of their names (an abliteration patch: weights.h).
   --lsa: latent sparse attention's maps (LFM3's: osmos1.7b-lsa-maps.safetensors) - a decode's full layers read them.
   --stream-ngram: Qwen's n-gram table (per_layer_token_embd) read from its file each step, not held in GPU memory
   (Q4xOptions' stream_ngram: the same bits); DeepSeek's Engram always is.
   --kv-q8: Inkling's full layers' cached values Q8, as its keys, not Q5 (OsmosOptions' kv_q8: 17 KiB a token of
   Mini's cache, not 14 - another output; a pack with the room's choice); the other families refuse it.
   --no-int8: the routed experts' int8 decode off - each family's f16 / F32 path at every step (OsmosOptions'
   no_int8: a pack's "int8": false, where its drafted decode measured slower: Inkling-2-Mini's NVFP4).
   --no-draft-depth: Qwen's MTP head drafts a round under the floors alone, not while each draft pays for its row and
   its head step (OsmosOptions' no_draft_depth: an A/B's; the others refuse it).
   --npu: the NPU's kernels' directory, the NPU beside the GPU; --npu-share its share of a layer's pairs (0 to 1).
   --profile: a measurement's build - a step's sections timed (each after a synchronize: the bits the same), their
   totals on stderr at the engine's destroy (OsmosOptions' profile: Inkling's; the others refuse it).
   --drafter-feature: a DFlash2 drafter's taps' feature where its file records none (OsmosOptions' drafter_feature:
   a pack's setting for the published Qwen4 Q8_0, llama.cpp's layout, whose checkpoint was trained on hc_mixed); a
   file that states another, another drafter or another family refuses it.
   --rope-stages: osmos1.7b's YaRN stages, "from:factor,..." (OsmosOptions' rope_stages: a table tried without a build;
   malformed, or another family's, refused).
   --draft-max: a lane's most drafts a round (0, the default: its drafter's block) - the verify's rows a lane; the
   drafter's block drafted whole either way, the answer's bits the same.
   --recur, --recur-passes: a recurrent-depth ("looped") adapter (the recur module: an R5-A directory such as a
   Looped-DeepSeek-V4.1-Flash checkpoint, or an alesha-v3 checkpoint's .safetensors such as Looped-Qwen4-35B-A3B's,
   its sidecar .json beside it) and the core's passes T (1 .. 8; 1: the stock model's bits, the adapter checked) -
   together; --recur-cd: LoopCD-Hidden's omega (0, the default: off), --recur-cd-ref its reference, prev (s_{T-2},
   the default) or first (s_0); --recur-prompt-split: Prompt-Split (Loop4-HC's: a prompt read with every pass's
   bridges off, the coda reading the first pass's exit, the answer's tokens bridged - the engine then reads apart).
   OsmosOptions' recur: DeepSeek-V4.1's family and Qwen4's / Qwen3.8's take it, the others refuse it (DESIGN.md, "the
   recur module").
   --budget: GiB of experts and dense weights in GPU memory, or auto (the default): sized to this GPU (build.c).
   --fill: GiB of the system's RAM kept free - 8 by default (FIT_RAM_FREE: room for an editor, a browser, language
   servers and the agent harness beside the model), 0 or more: auto's sizing fills past it, and saved conversations'
   RAM stops at it. more than the machine can keep free beside the smallest build: refused, not started. the output's
   bits the same at every value: only what stays in memory moves.
   --answer-after: the reasoning's end token's text (</think>), or #<id>: no --eos token is taken while the turn's
   answer past it is whitespace alone - the row's best other token is (osmos/text/answer.h; osmos-api passes its
   dialect's text; tools/serve/answer_test.py an id).
   conversations are kept (--no-slots: not): --slot-cap (4) in RAM, past it --slot-dir (<the model's folder>/slots)
   under --slot-gb (16), --slot-min (1024) tokens at least, RAM's room the available above --fill's (--slot-ram-gb
   lowers it; past it a state streams to the folder in pieces), --slot-days (7) - osmos.json's slots object.
   --keep: a pruned build (OsmosOptions' keep: DeepSeek's, with --picks; the others refuse it) - each layer's N
   most-picked experts the router's alone and the only ones read (osmos/run/engine.h's keep) - one model for a given
   N, on any machine. the build's NOTE says how many a layer it kept. the default every expert.
   --stats: the forward's read counters on stderr at exit (the reads it waited on, their time; the guess's).
   --vision: images taken (OsmosOptions' vision: a family that takes none refuses it, by name), each encoded on the GPU
   by the native encoder (vision.c, src/vision) from the model's projector, <mmproj> (its mmproj-BF16.gguf: rows the
   model's width, or refused) - read once here, before the build, in a ledger of its own (the build sized around it);
   --vision-tokens its merged rows an image at most (1024 by default, 64 .. 16384: smart_resize's max_pixels, 32 x 32
   pixels a row; a larger image resized down to it, as Qwen's processor does). --vision-rows instead: an encoder's
   rows kept in <dir>/<hash>.rows (images.c: the oracle's - llama.cpp mtmd's rows, the tests'). IMG gives a request's
   image (its bytes' 64-bit FNV-1a: its identity - --vision refuses bytes that are not their hash's) and answers its
   grid; the GEN's img= says where each image's rows lie in its prompt (as many placeholder tokens as the grid's
   rows). a conversation keeps an image row by its image's hash (gen_key), so a repeated picture is a prefix hit and
   another of its size is not.
   --serve: maya's, taken and ignored. maya's penalty and thinking keys are refused, named */
#define _GNU_SOURCE
#include <dirent.h>
#include <errno.h>
#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#include "serve.h"
#include "osmos/mem/kv_pool.h"
#include "osmos/model/fnv.h"
#include "osmos/run/fit.h"
#include "osmos/model/gguf.h"
#include "osmos/run/gpu.h"
#include "osmos/text/tokenizer.h"
#include "osmos/version.h"
#include "osmos/err.h"

static const char kUsage[] =
    "usage: osmos-serve --model <first shard> [--engram <gguf>] [--picks <file>] [--dspark <dir>]\n"
    "       [--max-context N] [--budget GiB|auto] [--fill GiB] [--max-tokens N] [--eos id,id] [--parallel N]\n"
    "       [--kv-tokens N|auto | --kv-gb GiB] [--no-guess] [--stream-ngram] [--kv-q8] [--no-int8]\n"
    "       [--npu <dir> [--npu-share F]] [--overlay <gguf>] [--lsa <maps>] [--answer-after <text|#id>]\n"
    "       [--profile] [--rope-stages <from:factor,...>] [--no-fit-hint] [--draft-max N] [--draft-cum F]\n"
    "       [--keep N] [--no-draft-depth] [--drafter-feature mean|hc_mixed]\n"
    "       [--vision <mmproj> [--vision-tokens N] | --vision-rows <dir>]\n"
    "       [--recur <path> --recur-passes T [--recur-cd omega] [--recur-cd-ref prev|first] [--recur-prompt-split]]\n"
    "       [--no-slots | --slot-dir <dir> --slot-cap N --slot-gb GB --slot-ram-gb GB --slot-min N --slot-days D]\n"
    "       [--stats] [--serve] [--version] [--help]\n";

/* a flag's number whole (a decimal and nothing after it, finite) in [lo, hi], or dflt when NULL */
static bool parse_num(const char *s, double dflt, double lo, double hi, double *v)
{
  if (!s)
    return *v = dflt, true;
  char *end = NULL;
  errno = 0;
  const double x = strtod(s, &end);
  if (end == s || *end || errno || !isfinite(x) || !(x >= lo && x <= hi))
    return false;
  *v = x;
  return true;
}

/* a flag's unsigned whole integer in [lo, hi], or dflt when NULL (digits alone, no wrap) */
static bool parse_u32(const char *s, uint32_t dflt, uint32_t lo, uint32_t hi, uint32_t *v)
{
  if (!s)
    return *v = dflt, true;
  if (*s < '0' || *s > '9')
    return false;
  char *end = NULL;
  errno = 0;
  const unsigned long long x = strtoull(s, &end, 10);
  if (errno || end == s || *end || x < lo || x > hi)
    return false;
  *v = (uint32_t)x;
  return true;
}

/* parse comma-separated non-negative int32 token IDs into sv->eos (1 .. SERVE_MAX_EOS) */
static bool parse_eos(const char *s, int32_t eos[SERVE_MAX_EOS], int *n_eos)
{
  *n_eos = 0;
  if (!s || !*s)
    return false;
  const char *p = s;
  for (;;)
  {
    if (*n_eos >= SERVE_MAX_EOS || *p < '0' || *p > '9')
      return false;
    char *end = NULL;
    errno = 0;
    const unsigned long long x = strtoull(p, &end, 10);
    if (errno || end == p || x > INT32_MAX || (*end && *end != ','))
      return false;
    eos[(*n_eos)++] = (int32_t)x;
    if (!*end)
      return true;
    p = end + 1;
  }
}

/* the slots' options (--slot-*): their defaults the slots' own measures */
typedef struct SlotFlags
{
  const char *dir; /* NULL: the model's folder's slots/ */
  double cap, gb, ram_gb, min, days;
} SlotFlags;

/* --fill's GiB as bytes: a number and nothing after it, 0 or more and finite (more than any machine's: the most) */
static bool fill_of(const char *s, uint64_t *bytes)
{
  char *end = NULL;
  const double gib = strtod(s, &end);
  if (!*s || end == s || *end || !(gib >= 0) || gib > 1e15)
    return false;
  const double b = gib * (double)(1ull << 30);
  *bytes = b >= 18e18 ? UINT64_MAX : (uint64_t)b;
  return true;
}

static int die(const char *what)
{
  fprintf(stderr, "osmos-serve: %s\n", what);
  return 2;
}

/* identity: the slots' (the model's, osmos_identity - and with images, their source's: vision_id below) */
static bool open_slots(Server *sv, const char *model, const SlotFlags *sf, uint64_t identity, char err[OSMOS_ERR])
{
  char dflt[4096];
  const char *slash = strrchr(model, '/');
  snprintf(dflt, sizeof dflt, "%.*s/slots", slash ? (int)(slash - model) : 1, slash ? model : ".");
  const char *dir = sf->dir ? sf->dir : dflt;
  const uint64_t avail = fit_ram_available(), room = avail > sv->ram_kept ? avail - sv->ram_kept : 0;
  const double cap_gb = sf->ram_gb; /* lower only: the room above --fill's is the most */
  const uint64_t ram = cap_gb >= 0 && (uint64_t)(cap_gb * (double)(1ull << 30)) < room ? (uint64_t)(cap_gb * (double)(1ull << 30)) : room;
  const SlotsOptions so = {dir, (uint32_t)sf->cap, ram, sf->gb, (uint32_t)sf->min, sf->days, identity};
  char serr[OSMOS_ERR] = "";
  if (!(sv->slots = slots_create(&so, serr)))
    return osmos_fail(err, "%s", serr);
  out("NOTE slots: %u conversations kept from an earlier run (%s); RAM for them %.2f GiB (%.2f available, %.0f kept "
      "free)\n", slots_in_dir(sv->slots), dir, ram / (double)(1ull << 30), avail / (double)(1ull << 30),
      sv->ram_kept / (double)(1ull << 30));
  return true;
}

/* --answer-after's rule, from the model's own tokenizer (the token of its text, its blank tokens) */
static bool answer_of(Server *sv, const char *model, const char *after, char err[OSMOS_ERR])
{
  char gerr[OSMOS_ERR] = "", terr[OSMOS_ERR] = "", aerr[OSMOS_ERR] = "";
  Gguf *g = gguf_header(model, gerr);
  Tokenizer *t = g ? tokenizer_create(g, terr) : NULL;
  int32_t id = -1;
  if (after[0] == '#')
  {
    uint32_t v = 0;
    id = parse_u32(after + 1, 0, 0, INT32_MAX, &v) ? (int32_t)v : -1;
  }
  else if (t)
    id = tokenizer_find(t, after);
  const bool ok = t && answer_rule_create(&sv->answer, t, id, aerr);
  if (!ok)
    osmos_fail(err, "--answer-after: %s", !g ? gerr : !t ? terr : aerr);
  else
    out("NOTE answer-after %d\n", sv->answer.after);
  tokenizer_destroy(t), gguf_destroy(g);
  return ok;
}

static uint64_t hint_mix(uint64_t h, const void *p, size_t n)
{
  const uint8_t *b = p;
  for (size_t i = 0; i < n; i++)
    h = (h ^ b[i]) * 1099511628211ull;
  return h;
}

static uint64_t hint_str(uint64_t h, const char *s)
{
  return hint_mix(h, s ? s : "", s ? strlen(s) + 1 : 1);
}

static int cmp_strp(const void *a, const void *b)
{
  return strcmp(*(const char *const *)a, *(const char *const *)b);
}

/* hash a file's full stat identity (size, dev, ino, mtime sec+nsec); for a directory, its sorted regular entries too */
static uint64_t hint_path_stat(uint64_t h, const char *path)
{
  if (!path || !path[0])
    return h;
  h = fnv_file(path, h);
  struct stat st;
  if (stat(path, &st) != 0 || !S_ISDIR(st.st_mode))
    return h;
  DIR *d = opendir(path);
  if (!d)
    return h;
  char **names = NULL;
  size_t n = 0, cap = 0;
  for (struct dirent *de; (de = readdir(d));)
  {
    if (de->d_name[0] == '.')
      continue;
    if (n == cap)
    {
      const size_t nc = cap ? cap * 2 : 16;
      char **p = realloc(names, nc * sizeof *p);
      if (!p)
        break;
      names = p, cap = nc;
    }
    if (!(names[n] = strdup(de->d_name)))
      break;
    n++;
  }
  closedir(d);
  if (n > 1)
    qsort(names, n, sizeof *names, cmp_strp);
  char sub[4096];
  for (size_t i = 0; i < n; i++)
  {
    const int w = snprintf(sub, sizeof sub, "%s/%s", path, names[i]);
    if (w > 0 && (size_t)w < sizeof sub)
      h = fnv_file(sub, h);
    free(names[i]);
  }
  free(names);
  return h;
}

/* hash sibling shards (-00002-of-NNNNN.gguf .. -NNNNN-of-NNNNN.gguf) when model follows llama.cpp shard naming */
static uint64_t hint_model_shards(uint64_t h, const char *first)
{
  h = hint_path_stat(h, first);
  const char *tag = strstr(first, "-00001-of-");
  if (!tag)
    return h;
  char *end = NULL;
  const unsigned long total = strtoul(tag + 10, &end, 10);
  if (!end || end == tag + 10 || total < 2 || total > 1000)
    return h;
  const size_t pre = (size_t)(tag - first);
  const int digits = (int)(end - (tag + 10));
  char sib[4096];
  for (unsigned long i = 2; i <= total; i++)
  {
    const int w = snprintf(sib, sizeof sib, "%.*s-%05lu-of-%0*lu%s", (int)pre, first, i, digits, total, end);
    if (w > 0 && (size_t)w < sizeof sib)
      h = fnv_file(sib, h);
  }
  return h;
}

/* the sized build's hint's file (build.c): beside the model, named by build-affecting options alone (version, full
   file metadata of all shards and aux files, model/aux paths, lanes, and build OsmosOptions - never argv[0] or
   runtime-only flags like --eos or --slot-*) */
/* a slot's image rows are its image source's: the projector (its file's stat) and its token cap, or the rows
   directory - another source's rows never reused. none (text alone): 0, the slots' identity the model's as before */
static uint64_t vision_id(const char *mmproj, uint32_t tokens, const char *rows)
{
  if (!mmproj && !rows)
    return 0;
  const char *path = mmproj ? mmproj : rows;
  uint64_t h = hint_path_stat(hint_str(hint_str(FNV_SEED, mmproj ? "mmproj" : "rows"), path), path);
  return mmproj ? hint_mix(h, &tokens, sizeof tokens) : h;
}

static void fit_hint_path(Server *sv, const OsmosFiles *files, const OsmosOptions *o, int lanes, const char *mmproj,
                          uint32_t vision_tokens)
{
  struct stat st;
  if (stat(files->model, &st))
    return;
  uint64_t h = FNV_SEED;
  h = hint_str(h, OSMOS_VERSION);
  h = hint_model_shards(h, files->model);
  h = hint_str(h, files->model);
  h = hint_str(h, files->table);
  h = hint_path_stat(h, files->table);
  h = hint_str(h, files->overlay);
  h = hint_path_stat(h, files->overlay);
  h = hint_str(h, files->lsa);
  h = hint_path_stat(h, files->lsa);
  h = hint_str(h, o->picks);
  h = hint_path_stat(h, o->picks);
  h = hint_str(h, o->drafter);
  if (o->drafter && strcmp(o->drafter, "inline") != 0)
    h = hint_path_stat(h, o->drafter);
  h = hint_str(h, o->npu);
  h = hint_path_stat(h, o->npu);
  h = hint_str(h, o->rope_stages);
  uint32_t share_bits = 0;
  memcpy(&share_bits, &o->npu_share, sizeof share_bits);
  const uint64_t nums[] = {(uint64_t)lanes,     o->max_ctx,     o->max_tokens, o->fill,
                           o->kv_tokens,        o->kv_bytes,    share_bits,    (uint64_t)o->no_guess,
                           (uint64_t)o->stream_ngram, (uint64_t)o->kv_q8, (uint64_t)o->profile, (uint64_t)o->no_int8,
                           o->keep, (uint64_t)o->vision};
  h = hint_mix(h, nums, sizeof nums);
  if (o->recur) /* a looped adapter is GPU memory beside the build's (none: the hint's name as before) */
  {
    const float cd = o->recur_cd == 0.0f ? 0.0f : o->recur_cd;
    const bool cd_first = cd != 0.0f && o->recur_cd_first;
    uint32_t cd_bits = 0;
    memcpy(&cd_bits, &cd, sizeof cd_bits);
    const uint64_t recur_nums[] = {o->recur_passes, cd_bits, (uint64_t)cd_first};
    h = hint_mix(hint_path_stat(hint_str(h, o->recur), o->recur), recur_nums, sizeof recur_nums);
    const size_t rl = strlen(o->recur);
    if (rl > 12 && !strcmp(o->recur + rl - 12, ".safetensors"))
    {
      char sidecar[4096];
      const int sw = snprintf(sidecar, sizeof sidecar, "%.*s.json", (int)(rl - 12), o->recur);
      if (sw > 0 && (size_t)sw < sizeof sidecar)
        h = fnv_file(sidecar, h);
    }
    if (o->recur_prompt_split) /* (its own builds: a hint apart from the Uniform one's) */
    {
      const uint64_t split[] = {1};
      h = hint_mix(h, split, sizeof split);
    }
  }
  if (mmproj) /* (the encoder's memory beside the build: another room) */
    h = hint_mix(hint_path_stat(hint_str(h, mmproj), mmproj), &vision_tokens, sizeof vision_tokens);
  const char *slash = strrchr(files->model, '/');
  const int w = snprintf(sv->fit_hint, sizeof sv->fit_hint, "%.*s/.osmos-fit-%016llx",
                         slash ? (int)(slash - files->model) : 1, slash ? files->model : ".", (unsigned long long)h);
  if (w <= 0 || (size_t)w >= sizeof sv->fit_hint)
    sv->fit_hint[0] = '\0';
}

int main(int argc, char **argv)
{
  bool want_version = false, want_help = false;
  bool no_guess = false, stream_ngram = false, kv_q8 = false, no_int8 = false, profile = false, stats = false,
       no_slots = false, no_fit_hint = false, no_draft_depth = false, recur_prompt_split = false;
  const char *model = NULL, *engram = NULL, *picks = NULL, *dspark = NULL, *overlay = NULL, *lsa = NULL;
  const char *max_ctx_arg = NULL, *max_tok_arg = NULL, *budget_arg = NULL, *fill_arg = NULL, *par_arg = NULL;
  const char *kv_tok_arg = NULL, *kv_gb_arg = NULL, *eos_arg = NULL, *answer_after = NULL;
  const char *npu_arg = NULL, *share_arg = NULL, *rope_stages = NULL, *drafter_feature = NULL;
  const char *draft_max_arg = NULL, *draft_cum_arg = NULL;
  const char *recur = NULL, *recur_passes_arg = NULL, *recur_cd_arg = NULL, *cd_ref = NULL;
  const char *slot_dir = NULL, *slot_cap_arg = NULL, *slot_gb_arg = NULL, *slot_ram_arg = NULL, *slot_min_arg = NULL,
             *slot_days_arg = NULL, *keep_arg = NULL, *vision_rows = NULL, *mmproj = NULL, *vision_tok_arg = NULL;
  for (int i = 1; i < argc; i++)
  {
    const char *a = argv[i];
    if (!strcmp(a, "--help") || !strcmp(a, "-h"))
      want_help = true;
    else if (!strcmp(a, "--version"))
      want_version = true;
    else if (!strcmp(a, "--no-guess"))
      no_guess = true;
    else if (!strcmp(a, "--stream-ngram"))
      stream_ngram = true;
    else if (!strcmp(a, "--kv-q8"))
      kv_q8 = true;
    else if (!strcmp(a, "--no-int8"))
      no_int8 = true;
    else if (!strcmp(a, "--no-draft-depth"))
      no_draft_depth = true;
    else if (!strcmp(a, "--profile"))
      profile = true;
    else if (!strcmp(a, "--stats"))
      stats = true;
    else if (!strcmp(a, "--no-slots"))
      no_slots = true;
    else if (!strcmp(a, "--no-fit-hint"))
      no_fit_hint = true;
    else if (!strcmp(a, "--recur-prompt-split"))
      recur_prompt_split = true;
    else if (!strcmp(a, "--serve"))
      ; /* maya compatibility: accepted and ignored */
    else if (!strcmp(a, "--model") || !strcmp(a, "--engram") || !strcmp(a, "--picks") || !strcmp(a, "--dspark") ||
             !strcmp(a, "--overlay") || !strcmp(a, "--lsa") || !strcmp(a, "--max-context") ||
             !strcmp(a, "--max-tokens") || !strcmp(a, "--budget") || !strcmp(a, "--fill") || !strcmp(a, "--parallel") ||
             !strcmp(a, "--kv-tokens") || !strcmp(a, "--kv-gb") || !strcmp(a, "--eos") ||
             !strcmp(a, "--answer-after") || !strcmp(a, "--npu") || !strcmp(a, "--npu-share") ||
             !strcmp(a, "--rope-stages") || !strcmp(a, "--draft-max") || !strcmp(a, "--draft-cum") ||
             !strcmp(a, "--recur") || !strcmp(a, "--recur-passes") || !strcmp(a, "--recur-cd") ||
             !strcmp(a, "--recur-cd-ref") ||
             !strcmp(a, "--slot-dir") || !strcmp(a, "--slot-cap") || !strcmp(a, "--slot-gb") ||
             !strcmp(a, "--slot-ram-gb") || !strcmp(a, "--slot-min") || !strcmp(a, "--slot-days") ||
             !strcmp(a, "--keep") || !strcmp(a, "--vision-rows") || !strcmp(a, "--vision") ||
             !strcmp(a, "--vision-tokens") || !strcmp(a, "--drafter-feature"))
    {
      if (i + 1 >= argc)
      {
        char why[128];
        snprintf(why, sizeof why, "%s requires a value", a);
        return die(why);
      }
      const char *v = argv[++i];
      if (!strcmp(a, "--model")) model = v;
      else if (!strcmp(a, "--engram")) engram = v;
      else if (!strcmp(a, "--picks")) picks = v;
      else if (!strcmp(a, "--dspark")) dspark = v;
      else if (!strcmp(a, "--overlay")) overlay = v;
      else if (!strcmp(a, "--lsa")) lsa = v;
      else if (!strcmp(a, "--max-context")) max_ctx_arg = v;
      else if (!strcmp(a, "--max-tokens")) max_tok_arg = v;
      else if (!strcmp(a, "--budget")) budget_arg = v;
      else if (!strcmp(a, "--fill")) fill_arg = v;
      else if (!strcmp(a, "--parallel")) par_arg = v;
      else if (!strcmp(a, "--kv-tokens")) kv_tok_arg = v;
      else if (!strcmp(a, "--kv-gb")) kv_gb_arg = v;
      else if (!strcmp(a, "--eos")) eos_arg = v;
      else if (!strcmp(a, "--answer-after")) answer_after = v;
      else if (!strcmp(a, "--npu")) npu_arg = v;
      else if (!strcmp(a, "--npu-share")) share_arg = v;
      else if (!strcmp(a, "--rope-stages")) rope_stages = v;
      else if (!strcmp(a, "--drafter-feature")) drafter_feature = v;
      else if (!strcmp(a, "--draft-max")) draft_max_arg = v;
      else if (!strcmp(a, "--draft-cum")) draft_cum_arg = v;
      else if (!strcmp(a, "--recur")) recur = v;
      else if (!strcmp(a, "--recur-passes")) recur_passes_arg = v;
      else if (!strcmp(a, "--recur-cd")) recur_cd_arg = v;
      else if (!strcmp(a, "--recur-cd-ref")) cd_ref = v;
      else if (!strcmp(a, "--slot-dir")) slot_dir = v;
      else if (!strcmp(a, "--slot-cap")) slot_cap_arg = v;
      else if (!strcmp(a, "--slot-gb")) slot_gb_arg = v;
      else if (!strcmp(a, "--slot-ram-gb")) slot_ram_arg = v;
      else if (!strcmp(a, "--slot-min")) slot_min_arg = v;
      else if (!strcmp(a, "--slot-days")) slot_days_arg = v;
      else if (!strcmp(a, "--keep")) keep_arg = v;
      else if (!strcmp(a, "--vision-rows")) vision_rows = v;
      else if (!strcmp(a, "--vision")) mmproj = v;
      else if (!strcmp(a, "--vision-tokens")) vision_tok_arg = v;
    }
    else
    {
      char why[160];
      snprintf(why, sizeof why, "unknown flag %.64s (try --help)", a);
      return die(why);
    }
  }
  if (want_help)
    return fputs(kUsage, stdout), 0;
  if (want_version)
    return printf("osmos %s\n", OSMOS_VERSION), 0;
  if (!model)
    return fputs(kUsage, stderr), 2;
  SlotFlags sf = {slot_dir, 0, 0, 0, 0, 0}; /* (read first: a bad one refused before a build) */
  if (!parse_num(slot_cap_arg, 4, 1, 1e6, &sf.cap) || !parse_num(slot_gb_arg, 16, 0.001, 1e6, &sf.gb) ||
      !parse_num(slot_ram_arg, -1, 0, 1e6, &sf.ram_gb) ||
      !parse_num(slot_min_arg, 1024, 1, 1e9, &sf.min) || !parse_num(slot_days_arg, 7, 0, 1e5, &sf.days) ||
      sf.cap != (double)(uint32_t)sf.cap || sf.min != (double)(uint32_t)sf.min)
    return die("--slot-cap / --slot-min whole counts, --slot-gb / --slot-ram-gb / --slot-days numbers, each in its range");
  Server sv = {0};
  if (!parse_u32(max_ctx_arg, 1048576, 1, 16777216, &sv.max_ctx))
    return die("--max-context takes a whole integer from 1 to 16777216");
  if (!parse_u32(max_tok_arg, 2048, 1, 16777216, &sv.max_tokens))
    return die("--max-tokens takes a step of 1 to 16777216 tokens");
  double draft_max = 0, draft_cum = 0;
  if (!parse_num(draft_max_arg, 0, 0, OSMOS_MAX_BLOCK, &draft_max) || draft_max != (double)(uint32_t)draft_max)
    return die("--draft-max takes a whole count of drafts, 0 (the drafter's block) .. OSMOS_MAX_BLOCK");
  if (!parse_num(draft_cum_arg, 0, 0, 1.0, &draft_cum))
    return die("--draft-cum takes a cumulative confidence floor in [0, 1] (0: engine default)");
  uint32_t keep = 0; /* every expert */
  if (keep_arg && !parse_u32(keep_arg, 0, 1, UINT32_MAX, &keep))
    return die("--keep takes a whole count of experts a layer, 1 or more");
  if (keep && !picks)
    return die("--keep needs --picks: the experts ranked by their picks (a pack's osmos-picks.bin)");
  /* a looped adapter: its path and passes together, LoopCD's knobs only with them (their ranges the engine's) */
  uint32_t recur_passes = 0;
  double recur_cd = 0;
  if (!parse_u32(recur_passes_arg, 0, 1, UINT32_MAX, &recur_passes))
    return die("--recur-passes takes a whole count of the core's passes, 1 or more");
  if (!parse_num(recur_cd_arg, 0, -FLT_MAX, FLT_MAX, &recur_cd))
    return die("--recur-cd takes LoopCD-Hidden's omega, a number (0: off)");
  if (!recur != !recur_passes)
    return die("--recur and --recur-passes go together: the adapter's path and the core's passes");
  if (!recur && (recur_cd_arg || cd_ref || recur_prompt_split))
    return die("--recur-cd, --recur-cd-ref and --recur-prompt-split are nothing without --recur");
  if (cd_ref && strcmp(cd_ref, "prev") && strcmp(cd_ref, "first"))
    return die("--recur-cd-ref takes prev or first");
  if (mmproj && vision_rows)
    return die("--vision and --vision-rows: one image source (the encoder, or its rows kept)");
  uint32_t vision_tokens = 1024; /* (Talus's cap: ~0.4 s an image on gfx1151, 1.2 GB in the encoder's ledger) */
  if (!parse_u32(vision_tok_arg, 1024, 64, 16384, &vision_tokens))
    return die("--vision-tokens takes an image's merged rows at most, 64 to 16384");
  if (vision_tok_arg && !mmproj)
    return die("--vision-tokens is nothing without --vision (the projector)");
  const bool vision = mmproj || vision_rows;
  sv.draft_max = (uint32_t)draft_max;
  sv.draft_cum = (float)draft_cum;
  double budget = 0; /* 0: sized to this GPU (build.c) */
  uint64_t budget_bytes = 0;
  if (budget_arg && strcmp(budget_arg, "auto"))
  {
    if (!parse_num(budget_arg, 0, 0, 1e6, &budget) || !(budget > 0) ||
        !(budget_bytes = (uint64_t)(budget * (double)(1ull << 30))))
      return die("--budget takes a positive finite GiB (at least 1 byte) or auto");
  }
  if (fill_arg && !fill_of(fill_arg, &sv.ram_kept))
    return die("--fill takes GiB of RAM to keep free, 0 or more");
  if (!fill_arg)
    sv.ram_kept = FIT_RAM_FREE;
  uint32_t lanes_u = 1;
  if (!parse_u32(par_arg, 1, 1, OSMOS_MAX_LANES, &lanes_u))
    return die("--parallel takes 1 to 64 (OSMOS_MAX_LANES)");
  const int lanes = (int)lanes_u;
  uint32_t kv_tok = 0;
  if (kv_tok_arg && !kv_tokens_parse(kv_tok_arg, &kv_tok))
    return die("--kv-tokens takes auto or a token count from 512 to 4294967295: N, Nk or Nm");
  double kv_gb = 0;
  uint64_t kv_bytes = 0;
  if (kv_gb_arg)
  {
    if (!parse_num(kv_gb_arg, 0, 0, 1e6, &kv_gb) || !(kv_gb > 0) ||
        !(kv_bytes = (uint64_t)(kv_gb * (double)(1ull << 30))))
      return die("--kv-gb takes a positive number of GiB (at least 1 byte)");
  }
  if (kv_tok_arg && kv_gb_arg)
    return die("--kv-tokens and --kv-gb cannot both be given");
  if (!parse_eos(eos_arg ? eos_arg : "1", sv.eos, &sv.n_eos))
    return die("--eos takes 1 to 16 comma-separated non-negative token IDs");
  double share_d = 0;
  if (share_arg && (!parse_num(share_arg, 0, 0, 1, &share_d) || !(share_d > 0 && share_d < 1)))
    return die("--npu-share takes a share between 0 and 1");
  if (share_arg && !npu_arg)
    return die("--npu-share is nothing without --npu (the NPU's kernels' directory)");
  const float npu_share = (float)share_d;
  if (!gpu_sleep_on_waits()) /* before the first kernel: after one it does not take (osmos/run/gpu.h) */
    return die("the GPU could not be set to sleep on waits (hipSetDeviceFlags)");
  char err[OSMOS_ERR] = "";
  if (answer_after && !answer_of(&sv, model, answer_after, err))
    return die(err);
  const OsmosFiles files = {model, engram, overlay, lsa};
  int rc = 2;
  Conv *conv = NULL;
  OsmosModel *m = osmos_open(&files, err);
  if (!m)
  {
    rc = die(err);
    goto cleanup;
  }
  const OsmosFacts fx = osmos_facts(m);
  if (keep && !fx.keeps)
  {
    snprintf(err, sizeof err, "%s: an option it does not take: keep (DeepSeek's)", fx.family);
    rc = die(err);
    goto cleanup;
  }
  if (keep && fx.experts && (keep < fx.experts_used || keep > fx.experts))
  {
    snprintf(err, sizeof err, "--keep %u: a layer keeps %u to %u experts (%s's: a token takes %u)", keep, fx.experts_used,
             fx.experts, fx.family, fx.experts_used);
    rc = die(err);
    goto cleanup;
  }
  if (vision && !fx.vision)
  {
    snprintf(err, sizeof err, "%s: an option it does not take: vision (image rows)", fx.family);
    rc = die(err);
    goto cleanup;
  }
  if (vision_rows && !images_rows_dir(&sv.img.src, vision_rows, err))
  {
    rc = die(err);
    goto cleanup;
  }
  uint64_t enc_held = 0; /* the encoder first: the build's sizing reads the room it left */
  if (mmproj && !images_encoder(&sv.img.src, mmproj, vision_tokens, sv.ram_kept, fx.embd, &enc_held, err))
  {
    rc = die(err);
    goto cleanup;
  }
  sv.embd = fx.embd;
  sv.round_tokens = fx.round_tokens;
  sv.window = fx.seed_window;
  /* Option A default: shared pool holds max_ctx tokens (at least one page per lane for small --max-context) */
  const uint64_t min_auto = (uint64_t)lanes * KV_PAGE_TOKENS;
  const uint32_t auto_kv = (uint64_t)sv.max_ctx >= min_auto ? sv.max_ctx : (uint32_t)min_auto;
  const OsmosOptions o = {.max_ctx = sv.max_ctx,
                          .max_tokens = sv.max_tokens,
                          .budget = budget_bytes,
                          .picks = picks,
                          .no_guess = no_guess,
                          .drafter = dspark,
                          .drafter_feature = drafter_feature,
                          .fill_set = true,
                          .fill = sv.ram_kept,
                          .stream_ngram = stream_ngram,
                          .npu = npu_arg,
                          .npu_share = npu_share,
                          .kv_q8 = kv_q8,
                          .profile = profile,
                          .rope_stages = rope_stages,
                          .no_int8 = no_int8,
                          .kv_tokens = kv_bytes ? 0u : (kv_tok ? kv_tok : auto_kv),
                          .kv_bytes = kv_bytes,
                          .keep = keep == fx.experts ? 0u : keep,
                          .no_draft_depth = no_draft_depth,
                          .recur = recur,
                          .recur_passes = recur_passes,
                          .recur_cd = (float)recur_cd,
                          .recur_cd_first = cd_ref && !strcmp(cd_ref, "first"),
                          .recur_prompt_split = recur_prompt_split,
                          .vision = vision};
  if (!no_fit_hint)
    fit_hint_path(&sv, &files, &o, lanes, mmproj, mmproj ? vision_tokens : 0);
  conv = calloc((size_t)lanes, sizeof *conv);
  if (!conv)
  {
    rc = die("out of memory");
    goto cleanup;
  }
  if (!serve_build(&sv, conv, lanes, m, o, err))
  {
    rc = die(err);
    goto cleanup;
  }
  sv.whole = osmos_whole(sv.e);
  sv.round_tokens = osmos_round_tokens(sv.e);
  {
    OsmosStats kst;
    osmos_stats(sv.e, &kst);
    if (kst.keep)
      out("NOTE keep: %u of %u experts a layer (the rest never routed to, never read)\n", kst.keep, kst.keep_of);
    if (kst.kv_pages)
      out("NOTE kv-pool: %u pages (%llu tokens, %.2f GiB; page=%u)\n", kst.kv_pages,
          (unsigned long long)kst.kv_pages * kst.kv_page_tokens, (double)kst.kv_bytes / (double)(1ull << 30),
          kst.kv_page_tokens);
    if (kst.recur[0]) /* (the looped adapter's load line: what it runs, what it holds unused) */
      out("NOTE recur: %s\n", kst.recur);
  }
  if (vision_rows)
    out("NOTE vision: image rows %u wide, from %s\n", sv.embd, vision_rows);
  if (mmproj)
    out("NOTE vision: the encoder from %s, rows %u wide, %u an image at most, %.2f GiB in its ledger\n", mmproj,
        sv.embd, vision_tokens, (double)enc_held / (double)(1ull << 30));
  if (osmos_reads_apart(sv.e)) /* (a client's - a test's - what a next turn reuses: its prompt's point, not its answer) */
    out("NOTE reads apart: a turn's earlier answer is read again from its prompt's point, never continued on\n");
  const uint64_t vid = vision_id(mmproj, vision_tokens, vision_rows), mid = osmos_identity(sv.e);
  if (!no_slots && !open_slots(&sv, model, &sf, vid ? hint_mix(mid, &vid, sizeof vid) : mid, err))
  {
    rc = die(err);
    goto cleanup;
  }
  rc = serve_multi(&sv, conv, lanes, par_arg != NULL);
  if (sv.slots) /* the end: every conversation set aside, RAM's written to the folder */
  {
    char serr[OSMOS_ERR] = "";
    for (int i = 0; i < lanes; i++)
      conv_set_aside(&conv[i], &sv);
    if (!slots_flush(sv.slots, serr))
      out("NOTE slots: %s\n", serr);
    slots_destroy(sv.slots);
  }
  if (stats && sv.e) /* the engine's counters at the end (a bench's: where its time waits) */
  {
    OsmosStats st;
    osmos_stats(sv.e, &st);
    fprintf(stderr, "STATS waited %llu reads not guessed (%.0f ms), %llu guessed (%.0f ms); streamed picks %llu, guessed "
                    "%llu, the guess read %llu; kv_pool %u/%u pages (%.2f GiB)\n",
            (unsigned long long)st.waits[0], st.wait_ns[0] / 1e6, (unsigned long long)st.waits[1], st.wait_ns[1] / 1e6,
            (unsigned long long)st.streamed, (unsigned long long)st.guessed, (unsigned long long)st.guess_read,
            st.kv_used, st.kv_pages, (double)st.kv_bytes / (double)(1ull << 30));
  }
cleanup:
  if (conv)
    serve_unbuild(&sv, conv, lanes), free(conv);
  osmos_close(m);
  answer_rule_destroy(&sv.answer);
  images_destroy(&sv.img);
  return rc;
}
