/* osmos-vision: the vision encoder alone (src/vision), for parity and speed - an image's rows, each stage's taps, the
   time it took, and whether repeated runs gave the same bits.

     osmos-vision --mmproj <gguf> [--min-pixels N] [--max-pixels N] [--max-source-pixels N] [--reps R] [--taps]
                  [--out PREFIX] IMAGE...
     osmos-vision --mmproj <gguf> --patches <f32 file> --grid GHxGW [--reps R] [--taps] [--out PREFIX]

   an image: decoded, resized and patched as osmos_vision_encode does, then encoded R times (default 3). --patches:
   patches already made (an oracle's: gh gw rows of 3 patch^2 F32 in the merger's order). with --out, PREFIX<i>.rows
   .f32 (the rows), .patches.f32 and .rgb (the resized image) for an image, and with --taps .embed .block0 .blockL
   .postln (.f32 each). a JSON line an input on stdout: its sizes, prep_ms (decode, resize, patches), gpu_ms (each
   run's), the rows' FNV-1a, same (every run's rows the same bits); first the ledger's count of the encoder */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "osmos/model/fnv.h"
#include "osmos/run/fit.h"
#include "osmos/vision/image.h"
#include "osmos/vision/muse.h"
#include "osmos/vision/pixtral.h"
#include "osmos/vision/qwen3vl.h"
#include "osmos/vision/vision.h"

#define REPS_MAX 64
#define SOURCE_PIXELS (1ull << 28) /* --max-source-pixels' default: 268M pixels, 768 MiB of RGB */

static double now_ms(void)
{
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return ts.tv_sec * 1e3 + ts.tv_nsec / 1e6;
}

static uint8_t *slurp(const char *path, size_t *len)
{
  FILE *f = fopen(path, "rb");
  if (!f)
    return NULL;
  uint8_t *b = NULL;
  if (fseek(f, 0, SEEK_END) == 0)
  {
    const long n = ftell(f);
    if (n >= 0 && fseek(f, 0, SEEK_SET) == 0 && (b = malloc((size_t)n + 1)) && fread(b, 1, (size_t)n, f) != (size_t)n)
      free(b), b = NULL;
    *len = (size_t)n;
  }
  fclose(f);
  return b;
}

static int dump(const char *prefix, int i, const char *what, const void *p, size_t bytes)
{
  if (!prefix || !p)
    return 0;
  char path[4096];
  snprintf(path, sizeof path, "%s%d.%s", prefix, i, what);
  FILE *f = fopen(path, "wb");
  const int bad = !f || fwrite(p, 1, bytes, f) != bytes;
  if (f)
    fclose(f);
  if (bad)
    fprintf(stderr, "osmos-vision: %s not written\n", path);
  return bad;
}

typedef struct Args
{
  OsmosVisionOpts o;
  int reps;
  int taps;
  const char *out, *patches;
  uint32_t gh, gw;
  uint32_t layers; /* --taps-all's: the projector's blocks, each block's output written (.blocks.f32) */
} Args;

/* one input's runs: rows each time, the first kept; taps on the first */
static int run(OsmosVision *v, const Args *a, int i, const char *name, const float *patches, uint32_t gh, uint32_t gw,
               double prep_ms, uint32_t iw, uint32_t ih)
{
  uint32_t patch, merge, ev;
  float mean[3], std[3];
  osmos_vision_shape(v, &patch, &merge, &ev, mean, std);
  const size_t stage = (size_t)gh * gw * ev * sizeof(float);
  OsmosVisionTaps t = {0};
  if (a->taps)
    t = (OsmosVisionTaps){malloc(stage), malloc(stage), malloc(stage), malloc(stage),
                          a->taps > 1 ? malloc(stage * a->layers) : NULL};
  char err[OSMOS_ERR] = "";
  OsmosVisionEmbeds first = {0};
  double ms[REPS_MAX];
  uint64_t h0 = 0;
  int same = 1;
  for (int r = 0; r < a->reps; r++)
  {
    OsmosVisionEmbeds e = {0};
    const double t0 = now_ms();
    if (!osmos_vision_encode_patches(v, patches, gh, gw, r == 0 && a->taps ? &t : NULL, &e, err))
    {
      printf("{\"input\": \"%s\", \"error\": \"%s\"}\n", name, err);
      free(t.embed), free(t.block_first), free(t.block_last), free(t.post_ln), free(t.blocks);
      osmos_vision_embeds_free(&first);
      return 1;
    }
    ms[r] = now_ms() - t0;
    const uint64_t h = fnv(e.rows, (uint64_t)e.n_tokens * e.n_embd * sizeof(float), FNV_SEED);
    if (r == 0)
      first = e, h0 = h;
    else
      same &= h == h0, osmos_vision_embeds_free(&e);
  }
  int bad = dump(a->out, i, "rows.f32", first.rows, (size_t)first.n_tokens * first.n_embd * sizeof(float));
  bad |= dump(a->out, i, "embed.f32", t.embed, stage) | dump(a->out, i, "block0.f32", t.block_first, stage) |
         dump(a->out, i, "blockL.f32", t.block_last, stage) | dump(a->out, i, "postln.f32", t.post_ln, stage) |
         dump(a->out, i, "blocks.f32", t.blocks, stage * a->layers);
  printf("{\"input\": \"%s\", \"width\": %u, \"height\": %u, \"gh\": %u, \"gw\": %u, \"n_tokens\": %u, \"n_embd\": %u, "
         "\"grid\": [%u, %u, %u], \"prep_ms\": %.3f, \"gpu_ms\": [",
         name, iw, ih, gh, gw, first.n_tokens, first.n_embd, first.t, first.h, first.w, prep_ms);
  for (int r = 0; r < a->reps; r++)
    printf("%s%.3f", r ? ", " : "", ms[r]);
  printf("], \"fnv\": \"%016llx\", \"same\": %s}\n", (unsigned long long)h0, same ? "true" : "false");
  free(t.embed), free(t.block_first), free(t.block_last), free(t.post_ln), free(t.blocks);
  osmos_vision_embeds_free(&first);
  return bad || !same;
}

static int image(OsmosVision *v, const Args *a, int i, const char *path)
{
  uint32_t patch, merge, ev, pos_side = 0, image_size = 0;
  float mean[3], std[3];
  osmos_vision_shape(v, &patch, &merge, &ev, mean, std);
  osmos_vision_meta(v, &pos_side, &image_size);
  const MmprojKind kind = osmos_vision_kind(v);
  char err[OSMOS_ERR] = "";
  size_t len = 0;
  uint8_t *bytes = slurp(path, &len);
  if (!bytes)
    return printf("{\"input\": \"%s\", \"error\": \"not read\"}\n", path), 1;
  const double t0 = now_ms();
  VisionImage *im = vision_image_decode(bytes, len, a->o.max_source_pixels, err), *sized = NULL;
  uint32_t h = 0, w = 0;
  float *px = NULL;
  int32_t *psp = NULL;
  const uint32_t factor = patch * merge;
  int ok = im &&
           (kind == MMPROJ_KIND_PIXTRAL
                ? pixtral_resize(im->height, im->width, factor, image_size, a->o.max_pixels, &h, &w, err)
            : kind == MMPROJ_KIND_MUSE
                ? muse_resize(im->height, im->width, factor, a->o.max_pixels, &h, &w, err)
                : qwen3vl_smart_resize(im->height, im->width, factor, a->o.min_pixels, a->o.max_pixels, &h, &w, err)) &&
           (sized = kind == MMPROJ_KIND_MUSE ? vision_image_resize_lanczos(im, w, h, err)
                                             : vision_image_resize(im, w, h, err)) &&
           (px = malloc((size_t)h * w * 3 * sizeof(float)));
  if (ok && kind == MMPROJ_KIND_MUSE)
  {
    const uint32_t gh = h / patch, gw = w / patch;
    ok = (psp = malloc((size_t)gh * gw * sizeof *psp)) != NULL;
    if (ok)
    {
      muse_sp_perm(gh, gw, pos_side, psp, NULL, NULL, NULL, NULL, NULL);
      ok = muse_patches(sized, patch, psp, mean, std, px, err);
    }
  }
  else if (ok)
    ok = qwen3vl_patches(sized, patch, merge, mean, std, px, err);
  const double prep = now_ms() - t0;
  int rc = 1;
  if (!ok)
    printf("{\"input\": \"%s\", \"error\": \"%s\"}\n", path, err[0] ? err : "out of memory");
  else
  {
    rc = dump(a->out, i, "patches.f32", px, (size_t)h * w * 3 * sizeof(float)) |
         dump(a->out, i, "rgb", sized->rgb, (size_t)h * w * 3);
    rc |= run(v, a, i, path, px, h / patch, w / patch, prep, im->width, im->height);
  }
  free(psp), free(px), free(bytes);
  vision_image_destroy(sized), vision_image_destroy(im);
  return rc;
}

int main(int argc, char **argv)
{
  Args a = {{NULL, 0, 0, 0, false}, 3, 0, NULL, NULL, 0, 0, 0};
  int first = argc;
  for (int i = 1; i < argc; i++)
  {
    const char *k = argv[i], *val = i + 1 < argc ? argv[i + 1] : NULL;
    if (!strcmp(k, "--mmproj") && val)
      a.o.mmproj = val, i++;
    else if (!strcmp(k, "--min-pixels") && val)
      a.o.min_pixels = strtoull(val, NULL, 10), i++;
    else if (!strcmp(k, "--max-pixels") && val)
      a.o.max_pixels = strtoull(val, NULL, 10), i++;
    else if (!strcmp(k, "--max-source-pixels") && val)
      a.o.max_source_pixels = strtoull(val, NULL, 10), i++;
    else if (!strcmp(k, "--reps") && val)
      a.reps = atoi(val), i++;
    else if (!strcmp(k, "--out") && val)
      a.out = val, i++;
    else if (!strcmp(k, "--patches") && val)
      a.patches = val, i++;
    else if (!strcmp(k, "--grid") && val && sscanf(val, "%ux%u", &a.gh, &a.gw) == 2)
      i++;
    else if (!strcmp(k, "--taps"))
      a.taps = 1;
    else if (!strcmp(k, "--taps-all") && val)
      a.taps = 2, a.layers = (uint32_t)atoi(val), i++;
    else if (k[0] == '-')
      return fprintf(stderr, "osmos-vision: %s: not an option (see tools/vision/main.c)\n", k), 2;
    else
    {
      first = i;
      break;
    }
  }
  if (!a.o.mmproj || a.reps < 1 || a.reps > REPS_MAX || (!a.patches && first == argc) || (a.patches && !a.gh))
    return fprintf(stderr, "osmos-vision: --mmproj, and images or --patches with --grid (reps 1 .. %d)\n", REPS_MAX), 2;
  if (!a.o.max_source_pixels)
    a.o.max_source_pixels = SOURCE_PIXELS;
  char err[OSMOS_ERR] = "";
  OsmosLedger *l = ledger_create(FIT_RAM_FREE, err);
  if (!a.o.min_pixels || !a.o.max_pixels)
  {
    /* Probe projector header lazily so non-Qwen patch sizes (e.g. Muse/Pixtral 14*2=28) get valid native pixel bounds */
    const OsmosVisionOpts probe = {a.o.mmproj, 1, 1024ull * 28 * 28, a.o.max_source_pixels, true};
    OsmosVision *pv = l ? osmos_vision_create(&probe, l, err) : NULL;
    if (!pv)
      return fprintf(stderr, "osmos-vision: %s\n", err), ledger_destroy(l), 1;
    uint32_t patch = 0, merge = 0, ev = 0;
    float mean[3], std[3];
    osmos_vision_shape(pv, &patch, &merge, &ev, mean, std);
    const MmprojKind kind = osmos_vision_kind(pv);
    const uint64_t tok_px = (uint64_t)(patch * merge) * (patch * merge);
    const uint64_t def_max =
        kind == MMPROJ_KIND_QWEN3VL ? OSMOS_VISION_QWEN_MAX_PIXELS : (uint64_t)osmos_vision_default_tokens(pv) * tok_px;
    const uint64_t def_min = kind == MMPROJ_KIND_QWEN3VL ? OSMOS_VISION_QWEN_MIN_PIXELS : tok_px;
    if (!a.o.max_pixels)
      a.o.max_pixels = def_max;
    if (!a.o.min_pixels)
      a.o.min_pixels = def_min <= a.o.max_pixels ? def_min : a.o.max_pixels;
    osmos_vision_destroy(pv);
  }
  const double t0 = now_ms();
  OsmosVision *v = l ? osmos_vision_create(&a.o, l, err) : NULL;
  if (!v)
    return fprintf(stderr, "osmos-vision: %s\n", err), ledger_destroy(l), 1;
  printf("{\"mmproj\": \"%s\", \"n_embd\": %u, \"ledger_bytes\": %llu, \"create_ms\": %.1f, \"max_pixels\": %llu}\n",
         a.o.mmproj, osmos_vision_n_embd(v), (unsigned long long)ledger_taken(l), now_ms() - t0,
         (unsigned long long)a.o.max_pixels);
  int rc = 0;
  if (a.patches)
  {
    size_t len = 0;
    uint8_t *px = slurp(a.patches, &len);
    uint32_t patch, merge, ev;
    float mean[3], std[3];
    osmos_vision_shape(v, &patch, &merge, &ev, mean, std);
    const size_t want = (size_t)a.gh * a.gw * 3 * patch * patch * sizeof(float);
    rc = px && len == want ? run(v, &a, 0, a.patches, (const float *)px, a.gh, a.gw, 0.0, 0, 0)
                           : (printf("{\"input\": \"%s\", \"error\": \"not read, or not %zu bytes\"}\n", a.patches, want), 1);
    free(px);
  }
  for (int i = first; i < argc; i++)
    rc |= image(v, &a, i - first, argv[i]);
  osmos_vision_destroy(v);
  const uint64_t left = ledger_taken(l);
  ledger_destroy(l);
  if (left)
    fprintf(stderr, "osmos-vision: the ledger holds %llu bytes after the encoder is gone\n", (unsigned long long)left);
  return rc || left;
}
