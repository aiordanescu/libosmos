/* pure-host CLI option parser and upfront validator for osmos-serve (cli.h) */
#include <errno.h>
#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "cli.h"
#include "osmos/cpu/lane.h"
#include "osmos/err.h"
#include "osmos/mem/kv_pool.h"
#include "osmos/model/adapter.h"
#include "osmos/recur/spec.h"
#include "osmos/run/fit.h"

#define SERVE_MAX_CTX_DEFAULT 1048576u
#define SERVE_MAX_TOK_DEFAULT 2048u
#define SERVE_CTX_LIMIT 16777216u
#define SERVE_VISION_TOK_MIN 64u
#define SERVE_VISION_TOK_MAX 16384u
#define SERVE_GIB_MAX 1e6
#define SERVE_SLOT_CAP_DEFAULT 4u
#define SERVE_SLOT_CAP_MAX 1000000u
#define SERVE_SLOT_MIN_DEFAULT 1024u
#define SERVE_SLOT_MIN_MAX 1000000000u
#define SERVE_SLOT_GB_DEFAULT 16.0
#define SERVE_SLOT_GB_MIN 0.001
#define SERVE_SLOT_DAYS_DEFAULT 7.0
#define SERVE_SLOT_DAYS_MAX 100000.0

static bool starts_num(const char *s)
{
  if (!s || !*s)
    return false;
  if (*s == '-' || *s == '+')
    s++;
  if (s[0] == '0' && (s[1] == 'x' || s[1] == 'X'))
    return false;
  return (*s >= '0' && *s <= '9') || (*s == '.' && s[1] >= '0' && s[1] <= '9');
}

bool serve_parse_num(const char *s, double dflt, double lo, double hi, double *v)
{
  if (!s)
    return *v = dflt, true;
  if (!starts_num(s))
    return false;
  char *end = NULL;
  errno = 0;
  const double x = strtod(s, &end);
  if (end == s || *end || errno || !isfinite(x) || !(x >= lo && x <= hi))
    return false;
  *v = x;
  return true;
}

bool serve_parse_u32(const char *s, uint32_t dflt, uint32_t lo, uint32_t hi, uint32_t *v)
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

bool serve_parse_scaled_u32(const char *s, uint32_t dflt, uint32_t lo, uint32_t hi, uint32_t *v)
{
  if (!s)
    return *v = dflt, true;
  if (*s < '0' || *s > '9')
    return false;
  char *end = NULL;
  errno = 0;
  unsigned long long x = strtoull(s, &end, 10);
  if (errno || end == s)
    return false;
  unsigned long long mul = 1;
  if (*end == 'k' || *end == 'K')
    mul = 1024ull, end++;
  else if (*end == 'm' || *end == 'M')
    mul = 1048576ull, end++;
  if (*end || x > ULLONG_MAX / mul)
    return false;
  x *= mul;
  if (x < lo || x > hi)
    return false;
  *v = (uint32_t)x;
  return true;
}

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

static bool parse_gib_bytes(const char *s, bool allow_zero, uint64_t *bytes)
{
  double gib = 0;
  if (!serve_parse_num(s, 0, 0, SERVE_GIB_MAX, &gib))
    return false;
  if (!allow_zero && !(gib > 0.0))
    return false;
  if (!allow_zero && gib * SERVE_GIB < 1.0)
    return false;
  *bytes = serve_gib_to_bytes(gib);
  return true;
}

typedef struct ValOpt
{
  const char *name;
  const char **dst;
} ValOpt;

typedef struct FlagOpt
{
  const char *name;
  bool *dst;
} FlagOpt;

void serve_cli_print_help(FILE *out)
{
  fputs("usage: osmos-serve --model <first shard> [options]\n\n"
        "Model & weights:\n"
        "  --model <gguf>             First GGUF shard (required)\n"
        "  --engram <gguf>            External Engram table GGUF\n"
        "  --picks <file>             Expert pick rankings (osmos-picks.bin)\n"
        "  --dspark, --drafter <path> Drafter path or 'inline' (MTP/DFly2/DFlash2)\n"
        "  --overlay <gguf>           Tensor overlay GGUF (e.g. abliteration patch)\n"
        "  --adapter <gguf>           Residual-direction adapter, applied at runtime\n"
        "  --adapter-strength F       Override adapter projection strength in (0, 2]\n"
        "  --adapter-rank K           Override adapter rank (1..file_rank, up to 8)\n"
        "  --adapter-layers lo:hi     Override adapter active layer range [lo, hi)\n"
        "  --lsa <maps>               Latent sparse attention maps (LFM3)\n"
        "  --keep N                   Keep top N experts/layer (requires --picks)\n"
        "  --stream-ngram             Force streaming Qwen n-gram table from SSD (default: auto-resident when VRAM fits)\n"
        "  --no-stream-ngram          Require Qwen n-gram table resident in VRAM (disable SSD fallback)\n"
        "  --no-guess                 Disable one-layer-ahead expert prefetch\n"
        "  --no-int8                  Disable int8 routed-expert decode path\n"
        "  --int4                     Opt-in whole-engine W4A4 execution (RHT32 + iu4 WMMA); a MoE's routed\n"
        "                             experts too, refused when they do not fit\n"
        "  --int4-dense               --int4 with the routed experts kept in source precision\n"
        "  --q8-dense                 On-the-fly GPU Q8_0 quantization of eligible dense projections (all families)\n"
        "  --q5k-dense                On-the-fly GPU Q5_KR quantization of eligible dense projections (all families)\n"
        "  --calib <imatrix.gguf>     Optional activation calibration GGUF imatrix (requires --q8-dense/--q5k-dense)\n"
        "  --rope-stages <f:s,...>    YaRN RoPE stages (from:factor,...)\n\n"
        "Context, batching & memory:\n"
        "  --max-context N[k|m]       Max sequence context (default 1048576, 1..16777216)\n"
        "  --max-tokens N[k|m]        Max tokens per prefill step (default 2048, 1..16777216)\n"
        "  --parallel N               Concurrent conversation lanes (1..64; enables framed protocol)\n"
        "  --budget GiB|auto          GPU weight budget (default auto)\n"
        "  --fill GiB                 System RAM kept free (default 8 GiB, >= 0)\n"
        "  --kv-tokens N[k|m]|auto    Shared GPU KV cache pool size in tokens (>= 512)\n"
        "  --kv-gb GiB                Shared GPU KV cache pool cap in GiB\n"
        "  --kv-q8                    Use Q8 KV values (Inkling)\n"
        "  --kv-q4                    Use planar Q4_0 KV cache (Mistral 5: 288 B/tok, 3.69 GiB @ 1M ctx)\n"
        "  --devices <auto|0,1,...>   GPU device list for multi-GPU layer split (DeepSeek, Mistral 5, Qwen4 & Hy4)\n"
        "  --cpu-threads N            CPU offload threads for RAM-resident routed experts (0..64, 0=off)\n"
        "  --fit-cache <dir>          Override auto-fit hint cache directory\n"
        "  --no-fit-hint              Ignore/skip cached auto-fit hint\n\n"
        "Drafting, decoding & vision:\n"
        "  --eos id[,id...]           Stop token IDs (default 1, up to 16)\n"
        "  --answer-after <text|#id>  Suppress EOS until non-whitespace after token\n"
        "  --draft-max N              Max drafts per lane per round (0..16; 0=drafter block)\n"
        "  --draft-cum F              Cumulative draft confidence floor in [0, 1] (0=default)\n"
        "  --no-draft-depth           Disable adaptive draft depth gating\n"
        "  --drafter-feature <feat>   DFlash2 tap feature when absent in GGUF (mean|hc_mixed)\n"
        "  --vision <mmproj>          Native GPU vision projector GGUF\n"
        "  --vision-tokens N          Max merged vision patches per image (default 4096 Qwen & Muse / 3025 Pixtral,\n"
        "                             64..16384; Pixtral adds one break row per patch row)\n"
        "  --vision-rows <dir>        Pre-encoded .rows directory (mutually exclusive with --vision)\n\n"
        "Recurrence & NPU:\n"
        "  --recur <path>             Looped adapter path (R5-A dir or .safetensors)\n"
        "  --recur-passes T           Core passes T (1..8; requires --recur)\n"
        "  --recur-cd omega           LoopCD-Hidden omega (0=off)\n"
        "  --recur-cd-ref prev|first  LoopCD reference state (default prev)\n"
        "  --recur-prompt-split       Enable Prompt-Split recurrence\n"
        "  --npu <dir>                NPU kernels directory\n"
        "  --npu-share F              NPU share of layer pairs in (0, 1)\n\n"
        "Conversation slots & diagnostics:\n"
        "  --no-slots                 Disable RAM/disk conversation prefix cache\n"
        "  --no-cache-prompt          Disable in-lane and slot prompt prefix reuse\n"
        "  --slot-shared              Checkpoint shared prefixes across chats/compactions (opt-in)\n"
        "  --slot-dir <dir>           Slot directory (default <model dir>/slots)\n"
        "  --slot-cap N               Max conversations in RAM (default 4)\n"
        "  --slot-gb GB               Max folder size in GiB (default 16)\n"
        "  --slot-ram-gb GB           Optional RAM cap in GiB\n"
        "  --slot-min N               Minimum tokens to cache (default 1024)\n"
        "  --slot-days D              Expire unused disk slots after D days (default 7, 0=never)\n"
        "  --stats                    Print read/KV counters to stderr at exit\n"
        "  --profile                  Print per-section timing on stderr at exit\n"
        "  --serve                    Accepted for protocol compatibility\n"
        "  --version, --help          Print version or this help\n",
        out);
}

bool serve_cli_parse(int argc, char **argv, ServeArgs *a, char err[OSMOS_ERR])
{
  osmos_clear(err);
  memset(a, 0, sizeof *a);
  const char *max_ctx_s = NULL, *max_tok_s = NULL, *budget_s = NULL, *fill_s = NULL, *par_s = NULL;
  const char *kv_tok_s = NULL, *kv_gb_s = NULL, *eos_s = NULL, *share_s = NULL;
  const char *draft_max_s = NULL, *draft_cum_s = NULL, *keep_s = NULL, *vision_tok_s = NULL;
  const char *recur_passes_s = NULL, *recur_cd_s = NULL, *cd_ref = NULL;
  const char *slot_cap_s = NULL, *slot_gb_s = NULL, *slot_ram_s = NULL, *slot_min_s = NULL, *slot_days_s = NULL;
  const char *cpu_threads_s = NULL, *ad_str_s = NULL, *ad_rank_s = NULL;
  bool dummy_serve = false;

  const FlagOpt flags[] = {
      {"--help", &a->want_help},
      {"-h", &a->want_help},
      {"--version", &a->want_version},
      {"--no-guess", &a->no_guess},
      {"--stream-ngram", &a->stream_ngram},
      {"--no-stream-ngram", &a->no_stream_ngram},
      {"--kv-q8", &a->kv_q8},
      {"--kv-q4", &a->kv_q4},
      {"--no-int8", &a->no_int8},
      {"--int4", &a->int4},
      {"--int4-dense", &a->int4_dense},
      {"--q8-dense", &a->q8_dense},
      {"--q5k-dense", &a->q5k_dense},
      {"--no-draft-depth", &a->no_draft_depth},
      {"--profile", &a->profile},
      {"--stats", &a->stats},
      {"--no-slots", &a->no_slots},
      {"--no-cache-prompt", &a->no_cache_prompt},
      {"--slot-shared", &a->sf.shared},
      {"--no-fit-hint", &a->no_fit_hint},
      {"--recur-prompt-split", &a->recur_prompt_split},
      {"--serve", &dummy_serve},
  };
  const ValOpt vals[] = {
      {"--model", &a->model},           {"--engram", &a->engram},
      {"--picks", &a->picks},           {"--dspark", &a->dspark},
      {"--drafter", &a->dspark},        {"--overlay", &a->overlay},
      {"--adapter", &a->adapter},       {"--adapter-strength", &ad_str_s},
      {"--adapter-rank", &ad_rank_s},   {"--adapter-layers", &a->adapter_layers},
      {"--lsa", &a->lsa},               {"--max-context", &max_ctx_s},
      {"--max-tokens", &max_tok_s},     {"--budget", &budget_s},
      {"--fill", &fill_s},              {"--parallel", &par_s},
      {"--kv-tokens", &kv_tok_s},       {"--kv-gb", &kv_gb_s},
      {"--eos", &eos_s},                {"--answer-after", &a->answer_after},
      {"--npu", &a->npu},               {"--npu-share", &share_s},
      {"--rope-stages", &a->rope_stages}, {"--draft-max", &draft_max_s},
      {"--draft-cum", &draft_cum_s},    {"--recur", &a->recur},
      {"--recur-passes", &recur_passes_s}, {"--recur-cd", &recur_cd_s},
      {"--recur-cd-ref", &cd_ref},      {"--slot-dir", &a->sf.dir},
      {"--slot-cap", &slot_cap_s},      {"--slot-gb", &slot_gb_s},
      {"--slot-ram-gb", &slot_ram_s},   {"--slot-min", &slot_min_s},
      {"--slot-days", &slot_days_s},    {"--keep", &keep_s},
      {"--vision-rows", &a->vision_rows}, {"--vision", &a->mmproj},
      {"--vision-tokens", &vision_tok_s}, {"--fit-cache", &a->fit_cache},
      {"--drafter-feature", &a->drafter_feature}, {"--devices", &a->devices},
      {"--cpu-threads", &cpu_threads_s}, {"--calib", &a->calib},
  };

  for (int i = 1; i < argc; i++)
  {
    const char *arg = argv[i];
    bool matched = false;
    for (size_t k = 0; k < sizeof flags / sizeof *flags; k++)
      if (!strcmp(arg, flags[k].name))
      {
        *flags[k].dst = true, matched = true;
        break;
      }
    if (matched)
      continue;
    for (size_t k = 0; k < sizeof vals / sizeof *vals; k++)
    {
      const size_t n = strlen(vals[k].name);
      const char *v = NULL;
      if (!strcmp(arg, vals[k].name))
      {
        if (i + 1 >= argc)
          return osmos_fail(err, "%s requires a value", vals[k].name);
        v = argv[++i];
      }
      else if (!strncmp(arg, vals[k].name, n) && arg[n] == '=')
        v = arg + n + 1;
      else
        continue;
      if (!*v)
        return osmos_fail(err, "%s cannot be empty", vals[k].name);
      *vals[k].dst = v, matched = true;
      break;
    }
    if (!matched)
      return osmos_fail(err, "unknown flag '%.64s' (try --help)", arg);
  }
  if (a->want_help || a->want_version)
    return true;
  if (!a->model)
    return osmos_fail(err, "--model is required (try --help)");
  if (a->int4 && a->int4_dense)
    return osmos_fail(err, "--int4 and --int4-dense cannot be combined (--int4-dense is --int4 with source experts)");
  if ((a->int4 || a->int4_dense) && a->no_int8)
    return osmos_fail(err, "--int4 and --no-int8 cannot be combined");
  if (a->q8_dense && a->q5k_dense)
    return osmos_fail(err, "--q8-dense and --q5k-dense cannot be combined");
  if (a->calib && !a->q8_dense && !a->q5k_dense)
    return osmos_fail(err, "--calib requires --q8-dense or --q5k-dense");
  if (!serve_parse_u32(slot_cap_s, SERVE_SLOT_CAP_DEFAULT, 1, SERVE_SLOT_CAP_MAX, &a->sf.cap))
    return osmos_fail(err, "--slot-cap '%s': whole integer in 1..%u", slot_cap_s, SERVE_SLOT_CAP_MAX);
  if (!serve_parse_num(slot_gb_s, SERVE_SLOT_GB_DEFAULT, SERVE_SLOT_GB_MIN, SERVE_GIB_MAX, &a->sf.gb))
    return osmos_fail(err, "--slot-gb '%s': number in %.3f..%.0f", slot_gb_s, SERVE_SLOT_GB_MIN, SERVE_GIB_MAX);
  if (!serve_parse_num(slot_ram_s, -1.0, 0.0, SERVE_GIB_MAX, &a->sf.ram_gb))
    return osmos_fail(err, "--slot-ram-gb '%s': number in 0..%.0f", slot_ram_s, SERVE_GIB_MAX);
  if (!serve_parse_u32(slot_min_s, SERVE_SLOT_MIN_DEFAULT, 1, SERVE_SLOT_MIN_MAX, &a->sf.min))
    return osmos_fail(err, "--slot-min '%s': whole integer in 1..%u", slot_min_s, SERVE_SLOT_MIN_MAX);
  if (!serve_parse_num(slot_days_s, SERVE_SLOT_DAYS_DEFAULT, 0.0, SERVE_SLOT_DAYS_MAX, &a->sf.days))
    return osmos_fail(err, "--slot-days '%s': number in 0..%.0f", slot_days_s, SERVE_SLOT_DAYS_MAX);
  if (!serve_parse_scaled_u32(max_ctx_s, SERVE_MAX_CTX_DEFAULT, 1, SERVE_CTX_LIMIT, &a->max_ctx))
    return osmos_fail(err, "--max-context '%s': integer (or Nk/Nm) in 1..%u", max_ctx_s, SERVE_CTX_LIMIT);
  if (!serve_parse_scaled_u32(max_tok_s, SERVE_MAX_TOK_DEFAULT, 1, SERVE_CTX_LIMIT, &a->max_tokens))
    return osmos_fail(err, "--max-tokens '%s': integer (or Nk/Nm) in 1..%u", max_tok_s, SERVE_CTX_LIMIT);
  if (!serve_parse_u32(draft_max_s, 0, 0, OSMOS_MAX_BLOCK, &a->draft_max))
    return osmos_fail(err, "--draft-max '%s': whole count in 0..%u", draft_max_s, (unsigned)OSMOS_MAX_BLOCK);
  if (a->drafter_feature && strcmp(a->drafter_feature, "mean") && strcmp(a->drafter_feature, "hc_mixed"))
    return osmos_fail(err, "--drafter-feature '%s': expected 'mean' or 'hc_mixed'", a->drafter_feature);
  double dc = 0.0;
  if (!serve_parse_num(draft_cum_s, 0.0, 0.0, 1.0, &dc) || (dc > 0.0 && (float)dc < FLT_MIN))
    return osmos_fail(err, "--draft-cum '%s': cumulative confidence floor in [0, 1] (0: default)", draft_cum_s);
  a->draft_cum = (float)dc;
  if (keep_s && !serve_parse_u32(keep_s, 0, 1, UINT32_MAX, &a->keep))
    return osmos_fail(err, "--keep '%s': whole count of experts/layer >= 1", keep_s);
  if (a->keep && !a->picks)
    return osmos_fail(err, "--keep requires --picks (expert pick rankings file)");
  if ((ad_str_s || ad_rank_s || a->adapter_layers) && !a->adapter)
    return osmos_fail(err, "--adapter-strength, --adapter-rank and --adapter-layers require --adapter");
  double ad_str = 0.0;
  if (ad_str_s && (!serve_parse_num(ad_str_s, 0.0, 0.0, OSMOS_ADAPTER_STRENGTH_MAX, &ad_str) || !(ad_str >= (double)FLT_MIN)))
    return osmos_fail(err, "--adapter-strength '%s': number strictly in (0, %g]", ad_str_s,
                      (double)OSMOS_ADAPTER_STRENGTH_MAX);
  a->adapter_strength = (float)ad_str;
  if (ad_rank_s && !serve_parse_u32(ad_rank_s, 0, 1, OSMOS_ADAPTER_MAX_RANK, &a->adapter_rank))
    return osmos_fail(err, "--adapter-rank '%s': integer in 1..%u", ad_rank_s, (unsigned)OSMOS_ADAPTER_MAX_RANK);
  if (a->adapter_layers)
  {
    int alo = 0, ahi = 0;
    if (!osmos_adapter_parse_layers(a->adapter_layers, INT_MAX, &alo, &ahi, err))
      return false;
  }
  if (!serve_parse_u32(recur_passes_s, 0, 1, RECUR_PASSES_MAX, &a->recur_passes))
    return osmos_fail(err, "--recur-passes '%s': whole integer in 1..%u", recur_passes_s, (unsigned)RECUR_PASSES_MAX);
  double rcd = 0.0;
  if (!serve_parse_num(recur_cd_s, 0.0, -FLT_MAX, FLT_MAX, &rcd) || (rcd != 0.0 && fabsf((float)rcd) < FLT_MIN))
    return osmos_fail(err, "--recur-cd '%s': finite LoopCD omega (0: off)", recur_cd_s);
  a->recur_cd = (float)rcd;
  if (!a->recur != !a->recur_passes)
    return osmos_fail(err, "--recur and --recur-passes must be given together");
  if (!a->recur && (recur_cd_s || cd_ref || a->recur_prompt_split))
    return osmos_fail(err, "--recur-cd, --recur-cd-ref and --recur-prompt-split require --recur");
  if (cd_ref && strcmp(cd_ref, "prev") && strcmp(cd_ref, "first"))
    return osmos_fail(err, "--recur-cd-ref '%s': expected 'prev' or 'first'", cd_ref);
  a->recur_cd_first = cd_ref && !strcmp(cd_ref, "first");
  if (a->stream_ngram && a->no_stream_ngram)
    return osmos_fail(err, "--stream-ngram and --no-stream-ngram are mutually exclusive");
  if (a->mmproj && a->vision_rows)
    return osmos_fail(err, "--vision and --vision-rows are mutually exclusive");
  a->vision_tokens = 0;
  if (vision_tok_s && !serve_parse_u32(vision_tok_s, 0, SERVE_VISION_TOK_MIN, SERVE_VISION_TOK_MAX, &a->vision_tokens))
    return osmos_fail(err, "--vision-tokens '%s': integer in %u..%u", vision_tok_s, SERVE_VISION_TOK_MIN,
                      SERVE_VISION_TOK_MAX);
  if (vision_tok_s && !a->mmproj)
    return osmos_fail(err, "--vision-tokens requires --vision");
  if (budget_s && strcmp(budget_s, "auto") && !parse_gib_bytes(budget_s, false, &a->budget_bytes))
    return osmos_fail(err, "--budget '%s': positive finite GiB (at least 1 byte) or 'auto'", budget_s);
  if (fill_s)
  {
    if (!parse_gib_bytes(fill_s, true, &a->ram_kept))
      return osmos_fail(err, "--fill '%s': GiB of RAM to keep free in 0..%.0f", fill_s, SERVE_GIB_MAX);
  }
  else
    a->ram_kept = FIT_RAM_FREE;
  uint32_t lanes_u = 1;
  if (!serve_parse_u32(par_s, 1, 1, OSMOS_MAX_LANES, &lanes_u))
    return osmos_fail(err, "--parallel '%s': integer in 1..%u", par_s, (unsigned)OSMOS_MAX_LANES);
  const uint32_t step_cap = a->max_tokens < a->max_ctx ? a->max_tokens : a->max_ctx;
  if (lanes_u > step_cap)
    return osmos_fail(err, "--parallel %u exceeds min(--max-tokens, --max-context) (%u)", lanes_u, step_cap);
  a->lanes = (int)lanes_u;
  a->framed = par_s != NULL;
  uint32_t cpu_u = 0;
  if (!serve_parse_u32(cpu_threads_s, 0, 0, CPU_LANE_THREADS_MAX, &cpu_u))
    return osmos_fail(err, "--cpu-threads '%s': integer in 0..%u", cpu_threads_s, (unsigned)CPU_LANE_THREADS_MAX);
  a->cpu_threads = (int)cpu_u;
  if (kv_tok_s && !kv_tokens_parse(kv_tok_s, &a->kv_tokens))
    return osmos_fail(err, "--kv-tokens '%s': 'auto' or N/Nk/Nm in %u..4294967295", kv_tok_s, (unsigned)KV_PAGE_TOKENS);
  if (kv_gb_s && !parse_gib_bytes(kv_gb_s, false, &a->kv_bytes))
    return osmos_fail(err, "--kv-gb '%s': positive GiB (at least 1 byte)", kv_gb_s);
  if (kv_tok_s && kv_gb_s)
    return osmos_fail(err, "--kv-tokens and --kv-gb cannot both be given");
  if (!parse_eos(eos_s ? eos_s : "1", a->eos, &a->n_eos))
    return osmos_fail(err, "--eos '%s': 1..%d comma-separated non-negative token IDs", eos_s ? eos_s : "",
                      SERVE_MAX_EOS);
  double share_d = 0.0;
  if (share_s && (!serve_parse_num(share_s, 0.0, 0.0, 1.0, &share_d) || !((float)share_d > 0.0f && (float)share_d < 1.0f)))
    return osmos_fail(err, "--npu-share '%s': share strictly in (0, 1)", share_s);
  if (share_s && !a->npu)
    return osmos_fail(err, "--npu-share requires --npu");
  a->npu_share = (float)share_d;
  if (a->answer_after && a->answer_after[0] == '#')
  {
    uint32_t id = 0;
    if (!serve_parse_u32(a->answer_after + 1, 0, 0, INT32_MAX, &id))
      return osmos_fail(err, "--answer-after '%s': #id must be a non-negative token ID", a->answer_after);
  }
  return true;
}
