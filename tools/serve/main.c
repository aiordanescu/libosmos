/* osmos-serve: the engine over stdin / stdout in maya's DeepSeek serve protocol (DESIGN.md, "serving").
   CLI parsing & validation: cli.c; auto-fit hint cache: fit_hint.c; engine build: build.c;
   event loop & KV scheduler: multi.c, stdin_reader.c, kv_sched.c, round_plan.c, round.c.

   in:  GEN <max_new> [rid=<r>] [spec=<0|1>] [mark=<n>] [temp=<t>] [top_p=<p>] [top_k=<k>] [seed=<s>]
            [img=<at>:<hash>,...] <id,id,...>
        IMG [rid=<r>] <hash> <path>   STOP [<rid>]   QUIT
   out: READY <max_ctx> stop[ multi=N] / IMG [<rid>] <hash> <t> <h> <w> / T [<rid>] <token> /
        PP [<rid>] <done> <total> <ms> <tok/s> <reused> <via> /
        DONE [<rid>] <produced> <prompt> <prompt_ms> <decode_ms> <finish> <accepted> <drafted> <reused> 0 0 /
        ERR [<rid>] <reason> / FATAL <reason> / NOTE <text> */
#define _DEFAULT_SOURCE
#include <limits.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "cli.h"
#include "fit_hint.h"
#include "osmos/err.h"
#include "osmos/mem/kv_pool.h"
#include "osmos/mem/tier.h"
#include "osmos/model/fnv.h"
#include "osmos/model/gguf.h"
#include "osmos/run/fit.h"
#include "osmos/run/gpu.h"
#include "osmos/text/tokenizer.h"
#include "osmos/version.h"
#include "serve.h"

#define SERVE_STDOUT_BUF 65536u

static int die(const char *what)
{
  fprintf(stderr, "osmos-serve: %s\n", what);
  return 2;
}

static bool open_slots(Server *sv, const char *model, const SlotFlags *sf, uint64_t identity, char err[OSMOS_ERR])
{
  char dflt[SERVE_PATH_CAP];
  const char *dir = sf->dir;
  if (!dir)
  {
    const char *slash = strrchr(model, '/');
    const int w = snprintf(dflt, sizeof dflt, "%.*s/slots", slash ? (int)(slash - model) : 1, slash ? model : ".");
    if (w <= 0 || (size_t)w >= sizeof dflt)
      return osmos_fail(err, "slots: default slot directory path is too long");
    dir = dflt;
  }
  const uint64_t kept = sv->vision_reserve <= UINT64_MAX - sv->ram_kept ? sv->ram_kept + sv->vision_reserve : UINT64_MAX;
  const uint64_t avail = fit_ram_available(), room = avail > kept ? avail - kept : 0;
  const double cap_gb = sf->ram_gb;
  const uint64_t cap_b = cap_gb >= 0.0 ? serve_gib_to_bytes(cap_gb) : UINT64_MAX;
  const uint64_t ram = cap_gb >= 0.0 && cap_b < room ? cap_b : room;
  const SlotsOptions so = {dir, sf->cap, ram, sf->gb, sf->min, sf->days, identity, true};
  char serr[OSMOS_ERR] = "";
  if (!(sv->slots = slots_create(&so, serr)))
    return osmos_fail(err, "%s", serr);
  out("NOTE slots: %u conversations kept from an earlier run (%s); RAM for them %.2f GiB (%.2f available, %.0f kept "
      "free)\n",
      slots_in_dir(sv->slots), dir, ram / SERVE_GIB, avail / SERVE_GIB, sv->ram_kept / SERVE_GIB);
  return true;
}

static bool answer_of(Server *sv, const char *model, const char *after, char err[OSMOS_ERR])
{
  char gerr[OSMOS_ERR] = "", terr[OSMOS_ERR] = "", aerr[OSMOS_ERR] = "";
  Gguf *g = gguf_header(model, gerr);
  Tokenizer *t = g ? tokenizer_create(g, terr) : NULL;
  int32_t id = -1;
  if (after[0] == '#')
  {
    uint32_t v = 0;
    id = serve_parse_u32(after + 1, 0, 0, INT32_MAX, &v) ? (int32_t)v : -1;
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

static uint64_t sat_add_u64(uint64_t a, uint64_t b) { return a <= UINT64_MAX - b ? a + b : UINT64_MAX; }

/* Free GPU VRAM available for KV pool auto-sizing. On unified APUs (Strix Halo), falls back to osmos_machine_room
   (min of GPU free and host RAM past ram_kept + enc_reserve). On discrete GPUs, resolves --devices before checking
   integrated, sums the selected GPU(s)' free VRAM, and reserves per-lane state + enc_reserve + discrete scratch. */
static uint64_t kv_vram_room(const char *devices, uint64_t ram_kept, uint64_t enc_reserve, int lanes,
                             uint64_t lane_state_bytes, uint64_t weight_est)
{
  const int ng = gpu_device_count();
  if (ng <= 0)
    return 0;
  int devs[OSMOS_MAX_GPUS] = {0};
  uint32_t nd = 0;
  bool is_auto = false;
  char derr[OSMOS_ERR] = "";
  const bool has_devs = devices && devices[0] && mem_parse_devices(devices, ng, devs, &nd, &is_auto, derr);
  int primary = 0;
  if (has_devs && nd > 0)
    primary = devs[0];
  else if (has_devs && is_auto)
  {
    double best_bw = -1.0;
    for (int d = 0; d < ng; d++)
    {
      GpuDeviceInfo di;
      if (gpu_device_info(d, &di) && di.bw_gbps > best_bw)
        best_bw = di.bw_gbps, primary = d;
    }
  }
  GpuDeviceInfo info;
  if (!gpu_device_info(primary, &info) || info.integrated)
  {
    uint64_t room = 0;
    return osmos_machine_room(sat_add_u64(ram_kept, enc_reserve), &room) ? room : 0;
  }
  const uint64_t nl = (uint64_t)(lanes > 0 ? lanes : 1);
  const uint64_t lane_res = lane_state_bytes && nl > UINT64_MAX / lane_state_bytes ? UINT64_MAX : nl * lane_state_bytes;
  uint64_t tot = info.free_bytes;
  if (has_devs)
  {
    /* auto: the GPUs the engine will pick (same rule, gpu_auto_devices, with weights + lane/vision + 2 GiB margin)
       - not every GPU in the machine, which sized the pool for VRAM the engine never uses */
    const uint64_t need = sat_add_u64(sat_add_u64(weight_est, lane_res), sat_add_u64(enc_reserve, 2u * FIT_HEADROOM));
    if (is_auto && !gpu_auto_devices(need, devs, OSMOS_MAX_GPUS, &nd))
      nd = 0;
    uint64_t sum = 0;
    for (uint32_t i = 0; i < nd; i++)
    {
      if (!gpu_device_info(devs[i], &info))
        continue;
      sum = sat_add_u64(sum, info.free_bytes);
    }
    if (sum > 0)
      tot = sum;
  }
  const uint64_t reserve = sat_add_u64(sat_add_u64(lane_res, enc_reserve), FIT_HEADROOM);
  return tot > reserve ? tot - reserve : 0;
}

/* Static hardware memory room (deterministic across restarts, independent of transient OS page cache) on GPU 0 and
   across selected GPUs for Qwen4's auto resident-vs-streamed Engram placement. */
static void engram_hw_room(const char *devices, uint64_t ram_kept, uint64_t enc_reserve, uint64_t weight_est,
                           uint64_t lane_state_total, uint64_t *gpu0_room, uint64_t *total_room, bool *multi_gpu)
{
  *gpu0_room = 0, *total_room = 0, *multi_gpu = false;
  const int ng = gpu_device_count();
  if (ng <= 0)
    return;
  int devs[OSMOS_MAX_GPUS] = {0};
  uint32_t nd = 0;
  bool is_auto = false;
  char derr[OSMOS_ERR] = "";
  const bool has_devs = devices && devices[0] && mem_parse_devices(devices, ng, devs, &nd, &is_auto, derr);
  int primary = 0;
  if (has_devs && nd > 0)
    primary = devs[0];
  else if (has_devs && is_auto)
  {
    double best_bw = -1.0;
    for (int d = 0; d < ng; d++)
    {
      GpuDeviceInfo di;
      if (gpu_device_info(d, &di) && di.bw_gbps > best_bw)
        best_bw = di.bw_gbps, primary = d;
    }
  }
  GpuDeviceInfo info;
  if (!gpu_device_info(primary, &info))
    return;
  if (info.integrated)
  {
    const long pages = sysconf(_SC_PHYS_PAGES), psz = sysconf(_SC_PAGESIZE);
    const uint64_t phys = (pages > 0 && psz > 0) ? (uint64_t)pages * (uint64_t)psz : 0;
    const uint64_t kept = sat_add_u64(ram_kept, enc_reserve);
    const uint64_t ram_cap = phys > kept ? phys - kept : 0;
    const uint64_t cap = (info.total_bytes && info.total_bytes < ram_cap) ? info.total_bytes : ram_cap;
    *gpu0_room = cap, *total_room = cap, *multi_gpu = false;
    return;
  }
  uint64_t g0 = info.total_bytes > enc_reserve ? info.total_bytes - enc_reserve : 0;
  uint64_t tot = g0;
  uint32_t used_nd = 1;
  if (has_devs)
  {
    const uint64_t need = sat_add_u64(sat_add_u64(weight_est, lane_state_total), sat_add_u64(enc_reserve, 2u * FIT_HEADROOM));
    if (is_auto && !gpu_auto_devices(need, devs, OSMOS_MAX_GPUS, &nd))
      nd = 0;
    if (nd > 0)
    {
      uint64_t sum = 0;
      for (uint32_t i = 0; i < nd; i++)
      {
        GpuDeviceInfo di;
        if (!gpu_device_info(devs[i], &di))
          continue;
        if (i == 0)
          g0 = di.total_bytes > enc_reserve ? di.total_bytes - enc_reserve : 0;
        sum = sat_add_u64(sum, di.total_bytes);
      }
      if (sum > enc_reserve)
        tot = sum - enc_reserve, used_nd = nd;
    }
  }
  *gpu0_room = g0, *total_room = tot, *multi_gpu = used_nd > 1u;
}

int main(int argc, char **argv)
{
  /* setvbuf BEFORE any stdio output (C11 7.21.5.6); ignore SIGPIPE so closed stdout never aborts slot flush */
  (void)setvbuf(stdout, NULL, _IOFBF, SERVE_STDOUT_BUF);
  signal(SIGPIPE, SIG_IGN);

  ServeArgs a;
  char err[OSMOS_ERR] = "";
  if (!serve_cli_parse(argc, argv, &a, err))
    return die(err);
  if (a.want_help)
    return serve_cli_print_help(stdout), out_flush(), 0;
  if (a.want_version)
    return printf("osmos %s\n", OSMOS_VERSION), out_flush(), 0;

  Server sv = {0};
  sv.max_ctx = a.max_ctx, sv.max_tokens = a.max_tokens, sv.slot_shared = a.sf.shared;
  sv.draft_max = a.draft_max, sv.draft_cum = a.draft_cum, sv.ram_kept = a.ram_kept;
  memcpy(sv.eos, a.eos, sizeof sv.eos), sv.n_eos = a.n_eos;

  const OsmosFiles files = {a.model, a.engram, a.overlay, a.lsa, a.adapter};
  int rc = 2;
  Conv *conv = NULL;
  OsmosModel *m = osmos_open(&files, err);
  if (!m)
  {
    rc = die(err);
    goto cleanup;
  }
  const OsmosFacts fx = osmos_facts(m);
  const bool vision = a.mmproj || a.vision_rows;
  if (a.keep && !fx.keeps)
  {
    snprintf(err, sizeof err, "%s: an option it does not take: keep (DeepSeek's)", fx.family);
    rc = die(err);
    goto cleanup;
  }
  if (a.keep && fx.experts && (a.keep < fx.experts_used || a.keep > fx.experts))
  {
    snprintf(err, sizeof err, "--keep %u: a layer keeps %u to %u experts (%s's: a token takes %u)", a.keep,
             fx.experts_used, fx.experts, fx.family, fx.experts_used);
    rc = die(err);
    goto cleanup;
  }
  if (vision && !fx.vision)
  {
    snprintf(err, sizeof err, "%s: an option it does not take: vision (image rows)", fx.family);
    rc = die(err);
    goto cleanup;
  }
  if (a.answer_after && !answer_of(&sv, a.model, a.answer_after, err))
  {
    rc = die(err);
    goto cleanup;
  }
  if (a.vision_rows && !images_rows_dir(&sv.img.src, a.vision_rows, err))
  {
    rc = die(err);
    goto cleanup;
  }
  /* init GPU after validating CLI flags, model files, facts, and --answer-after */
  if (!gpu_sleep_on_waits())
  {
    rc = die("the GPU could not be set to sleep on waits (hipSetDeviceFlags)");
    goto cleanup;
  }
  uint64_t enc_reserve = 0;
  if (a.mmproj && !images_encoder(&sv.img.src, a.mmproj, &a.vision_tokens, sv.ram_kept, fx.embd, &enc_reserve, err))
  {
    rc = die(err);
    goto cleanup;
  }
  sv.vision_reserve = enc_reserve;
  sv.embd = fx.embd, sv.round_tokens = fx.round_tokens, sv.window = fx.seed_window;
  sv.read_batch_cap = fx.read_batch_cap;
  const uint64_t build_fill = sat_add_u64(sv.ram_kept, enc_reserve);
  const uint64_t kv_page_b = (a.kv_q4 && fx.kv_q4_page_bytes) ? fx.kv_q4_page_bytes : fx.kv_page_bytes;
  uint64_t weight_est = (a.int4 && !a.int4_dense && fx.int4_bytes) ? fx.int4_bytes : fx.model_bytes;
  bool stream_ngram = a.stream_ngram;
  if (!a.stream_ngram && !a.no_stream_ngram && fx.engram_bytes)
  {
    const uint64_t nl = (uint64_t)(a.lanes > 0 ? a.lanes : 1);
    const uint64_t lane_tot =
        fx.lane_state_bytes && nl > UINT64_MAX / fx.lane_state_bytes ? UINT64_MAX : nl * fx.lane_state_bytes;
    uint64_t base_kv = 0;
    if (a.kv_bytes)
      base_kv = a.kv_bytes;
    else if (kv_page_b)
    {
      const uint64_t min_tok = nl * KV_PAGE_TOKENS;
      const uint64_t kv_tok = a.kv_tokens ? a.kv_tokens : (sv.max_ctx >= min_tok ? sv.max_ctx : min_tok);
      const uint64_t pages = kv_pages_for(kv_tok, KV_PAGE_TOKENS);
      base_kv = pages > UINT64_MAX / kv_page_b ? UINT64_MAX : pages * kv_page_b;
    }
    uint64_t gpu0_room = 0, total_room = 0;
    bool multi_gpu = false;
    engram_hw_room(a.devices, sv.ram_kept, enc_reserve, weight_est, lane_tot, &gpu0_room, &total_room, &multi_gpu);
    stream_ngram = serve_auto_stream_ngram(gpu0_room, total_room, weight_est, fx.engram_bytes, base_kv, lane_tot,
                                           a.budget_bytes, multi_gpu);
    if (stream_ngram)
      out("NOTE engram: %.2f GiB table streamed from SSD (auto: %.2f GiB room; pass --no-stream-ngram to require "
          "resident)\n",
          (double)fx.engram_bytes / SERVE_GIB, (double)(multi_gpu ? gpu0_room : total_room) / SERVE_GIB);
    else
      out("NOTE engram: %.2f GiB table resident in VRAM (auto: %.2f GiB room; pass --stream-ngram to stream from "
          "SSD)\n",
          (double)fx.engram_bytes / SERVE_GIB, (double)total_room / SERVE_GIB);
  }
  if (stream_ngram)
  {
    uint64_t eng_b = fx.engram_bytes;
    if (!eng_b && a.engram)
    {
      struct stat st;
      if (stat(a.engram, &st) == 0 && st.st_size > 0)
        eng_b = (uint64_t)st.st_size;
    }
    if (eng_b && eng_b < weight_est)
      weight_est -= eng_b;
  }
  const uint64_t start_room =
      (!a.kv_bytes && !a.kv_tokens && a.lanes > 1)
          ? kv_vram_room(a.devices, sv.ram_kept, enc_reserve, a.lanes, fx.lane_state_bytes, weight_est)
          : 0;
  const uint32_t auto_kv = serve_auto_kv_tokens(sv.max_ctx, a.lanes, start_room, weight_est, kv_page_b,
                                                a.budget_bytes, fx.streams);
  const OsmosOptions o = {.max_ctx = sv.max_ctx,
                          .max_tokens = sv.max_tokens,
                          .budget = a.budget_bytes,
                          .picks = a.picks,
                          .no_guess = a.no_guess,
                          .drafter = a.dspark,
                          .drafter_feature = a.drafter_feature,
                          .fill_set = true,
                          .fill = build_fill,
                          .stream_ngram = stream_ngram,
                          .npu = a.npu,
                          .npu_share = a.npu_share,
                          .kv_q8 = a.kv_q8,
                          .kv_q4 = a.kv_q4,
                          .devices = a.devices,
                          .cpu_threads = a.cpu_threads,
                          .profile = a.profile,
                          .rope_stages = a.rope_stages,
                          .no_int8 = a.no_int8,
                          .int4 = a.int4 || a.int4_dense,
                          .int4_dense = a.int4_dense,
                          .dense_quant = a.q5k_dense ? OSMOS_DQ_Q5K : (a.q8_dense ? OSMOS_DQ_Q8 : OSMOS_DQ_NONE),
                          .calib = a.calib,
                          .kv_tokens = a.kv_bytes ? 0u : (a.kv_tokens ? a.kv_tokens : auto_kv),
                          .kv_bytes = a.kv_bytes,
                          .keep = a.keep == fx.experts ? 0u : a.keep,
                          .no_draft_depth = a.no_draft_depth,
                          .recur = a.recur,
                          .recur_passes = a.recur_passes,
                          .recur_cd = a.recur_cd,
                          .recur_cd_first = a.recur_cd_first,
                          .recur_prompt_split = a.recur_prompt_split,
                          .vision = vision,
                          .adapter_strength = a.adapter_strength,
                          .adapter_rank = a.adapter_rank,
                          .adapter_layers = a.adapter_layers};
  if (!a.no_fit_hint && !o.budget && fx.streams && !(o.int4 && !o.int4_dense) && !(o.devices && o.devices[0]))
  {
    char gpu_id[256] = "";
    (void)gpu_identity(gpu_id, sizeof gpu_id);
    (void)serve_fit_hint_path(sv.fit_hint, sizeof sv.fit_hint, a.fit_cache, gpu_id, &files, &o, a.lanes, a.mmproj,
                              a.mmproj ? a.vision_tokens : 0);
  }
  if (!(conv = calloc((size_t)a.lanes, sizeof *conv)))
  {
    rc = die("out of memory");
    goto cleanup;
  }
  if (!serve_build(&sv, conv, a.lanes, m, o, err))
  {
    rc = die(err);
    goto cleanup;
  }
  sv.whole = osmos_whole(sv.e), sv.discrete = osmos_discrete(sv.e);
  sv.no_cache_prompt = a.no_cache_prompt;
  sv.round_tokens = osmos_round_tokens(sv.e);
  sv.window = osmos_seed_window(sv.e);
  if ((uint32_t)a.lanes > sv.round_tokens)
  {
    snprintf(err, sizeof err, "--parallel %d exceeds round token capacity (%u)", a.lanes, sv.round_tokens);
    rc = die(err);
    goto cleanup;
  }
  {
    OsmosStats kst;
    osmos_stats(sv.e, &kst);
    sv.resident_frac = kst.resident_frac;
    if (kst.keep)
      out("NOTE keep: %u of %u experts a layer (the rest never routed to, never read)\n", kst.keep, kst.keep_of);
    if (kst.kv_pages)
      out("NOTE kv-pool: %u pages (%llu tokens, %.2f GiB; page=%u)\n", kst.kv_pages,
          (unsigned long long)kst.kv_pages * kst.kv_page_tokens, (double)kst.kv_bytes / SERVE_GIB,
          kst.kv_page_tokens);
    if (kst.vram_held || kst.ram_held)
      out("NOTE memory: %.2f GiB VRAM + %.2f GiB pinned RAM (whole=%s)\n",
          (double)kst.vram_held / SERVE_GIB, (double)kst.ram_held / SERVE_GIB,
          sv.whole ? "yes" : "no");
    if (kst.devices_note[0])
      out("NOTE devices: %s\n", kst.devices_note);
    if (kst.recur[0])
      out("NOTE recur: %s\n", kst.recur);
    if (kst.dense_quant[0])
      out("NOTE dense-quant: %s\n", kst.dense_quant);
    if (kst.adapter[0])
      out("NOTE adapter: %s\n", kst.adapter);
  }
  if (a.vision_rows)
    out("NOTE vision: image rows %u wide, from %s\n", sv.embd, a.vision_rows);
  if (a.mmproj)
    out("NOTE vision: the encoder from %s, rows %u wide, %u an image at most, lazy (%.2f GiB on first image)\n",
        a.mmproj, sv.embd, a.vision_tokens, (double)enc_reserve / SERVE_GIB);
  if (osmos_reads_apart(sv.e))
    out("NOTE reads apart: a turn's earlier answer is read again from its prompt's point, never continued on\n");
  uint64_t vid = 0;
  if (!serve_vision_id(a.mmproj, a.vision_tokens, a.vision_rows, &vid))
  {
    rc = die("vision source identity could not be read");
    goto cleanup;
  }
  const uint64_t mid = osmos_identity(sv.e);
  if (!a.no_slots && !a.no_cache_prompt && !open_slots(&sv, a.model, &a.sf, vid ? fnv(&vid, sizeof vid, mid) : mid, err))
  {
    rc = die(err);
    goto cleanup;
  }
  rc = serve_multi(&sv, conv, a.lanes, a.framed);
  if (sv.slots)
  {
    char serr[OSMOS_ERR] = "";
    if (rc != SERVE_FATAL && gpu_alive()) /* a cut stdout or stdin (osmos-api gone) still keeps every conversation */
      for (int i = 0; i < a.lanes; i++)
        conv_set_aside(&conv[i], &sv);
    if (!slots_flush(sv.slots, serr))
      out("NOTE slots: %s\n", serr);
    slots_destroy(sv.slots);
  }
  if (a.stats && sv.e)
  {
    OsmosStats st;
    osmos_stats(sv.e, &st);
    fprintf(stderr,
            "STATS waited %llu reads not guessed (%.0f ms), %llu guessed (%.0f ms); streamed picks %llu, guessed "
            "%llu, the guess read %llu; kv_pool %u/%u pages (%.2f GiB)\n",
            (unsigned long long)st.waits[0], st.wait_ns[0] / 1e6, (unsigned long long)st.waits[1], st.wait_ns[1] / 1e6,
            (unsigned long long)st.streamed, (unsigned long long)st.guessed, (unsigned long long)st.guess_read,
            st.kv_used, st.kv_pages, (double)st.kv_bytes / SERVE_GIB);
  }
cleanup:
  if (conv)
    serve_unbuild(&sv, conv, a.lanes), free(conv);
  osmos_close(m);
  answer_rule_destroy(&sv.answer);
  images_destroy(&sv.img);
  return rc;
}
