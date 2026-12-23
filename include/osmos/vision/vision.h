#ifndef OSMOS_VISION_VISION_H
#define OSMOS_VISION_VISION_H
/* the vision encoder (src/vision): an image's bytes to the language model's embedding rows - decoded, resized and
   patched on the CPU as the model's image processor does, then the ViT and its merger on the GPU from the projector's
   GGUF (mmproj), every byte through the caller's ledger. qwen3vl (Qwen4-35B-A3B's, Qwen3.8-Flash-Next's) the first
   projector it runs. its output is the vision contract's input: F32 rows, one a merged token, and the merged grid
   (t, h, w) their M-RoPE positions span */
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "osmos/err.h"
#include "osmos/mem/ledger.h"
#include "osmos/vision/mmproj.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Qwen's preprocessor_config (both models): smart_resize's bounds, shortest_edge and longest_edge */
#define OSMOS_VISION_PIXELS_VERSION 3u /* a file's pixels to patches, in a saved state's identity: raised when they change (2: PNG
                                          alpha over white, Muse's Lanczos-3 and grid; 3: JPEG EXIF orientation) */
#define OSMOS_VISION_MIN_TOKENS 64u
#define OSMOS_VISION_DEFAULT_TOKENS_QWEN3VL 4096u
#define OSMOS_VISION_DEFAULT_TOKENS_PIXTRAL 3025u /* native image_size=1540 -> 55 x 55 merged patches */
#define OSMOS_VISION_DEFAULT_TOKENS_MUSE 4096u
#define OSMOS_VISION_QWEN_MIN_PIXELS 65536ull
#define OSMOS_VISION_QWEN_MAX_PIXELS 16777216ull

static inline uint32_t osmos_vision_default_tokens_for_kind(MmprojKind kind)
{
  return kind == MMPROJ_KIND_PIXTRAL ? OSMOS_VISION_DEFAULT_TOKENS_PIXTRAL
         : kind == MMPROJ_KIND_MUSE  ? OSMOS_VISION_DEFAULT_TOKENS_MUSE
                                     : OSMOS_VISION_DEFAULT_TOKENS_QWEN3VL;
}

typedef struct OsmosVisionOpts
{
  const char *mmproj;          /* the projector's GGUF */
  uint64_t min_pixels;         /* the resized image's pixels at least (smart_resize's) */
  uint64_t max_pixels;         /* ... at most: the scratch is sized to it at create */
  uint64_t max_source_pixels;  /* an image's own pixels at most: one past them refused before it is decoded */
  bool lazy;                   /* true: check mmproj & shapes at create; upload GPU weights/scratch on first encode */
} OsmosVisionOpts;

typedef struct OsmosVisionEmbeds
{
  uint32_t n_tokens, n_embd; /* rows, each the language model's width (the projector's projection_dim) */
  uint32_t t, h, w;          /* the merged grid: n_tokens = t h w, the rows in its raster order */
  float *rows;               /* [n_tokens][n_embd] */
} OsmosVisionEmbeds;

typedef struct OsmosVision OsmosVision;

/* the encoder: the projector read and checked, its weights and the scratch for max_pixels in GPU memory through
   ledger (borrowed: the engine's, or the caller's own; NULL counts nothing). when o->lazy is set, GPU upload and
   scratch allocation wait until the first valid encode. NULL, why said */
OsmosVision *osmos_vision_create(const OsmosVisionOpts *o, OsmosLedger *ledger, char err[OSMOS_ERR]);
void osmos_vision_destroy(OsmosVision *v);
/* the rows' width */
uint32_t osmos_vision_n_embd(const OsmosVision *v);
/* exact GPU + pinned byte footprint once materialized (known at create, even when lazy) */
uint64_t osmos_vision_bytes(const OsmosVision *v);
/* true once GPU weights and scratch are resident */
bool osmos_vision_loaded(const OsmosVision *v);

/* an image (PNG or JPEG bytes) to its rows (out's rows malloc'd: osmos_vision_embeds_free). false, why said: the
   format, the size, a corrupt file, an activation past f16's range (a refusal, never rows without the picture) */
bool osmos_vision_encode(OsmosVision *v, const uint8_t *bytes, size_t len, OsmosVisionEmbeds *out,
                         char err[OSMOS_ERR]);
void osmos_vision_embeds_free(OsmosVisionEmbeds *e);

/* the parity seam (tests, tools/vision): patches already made (qwen3vl_patches': gh x gw rows in the merger's order)
   to rows, each stage's F32 copied out where taps asks (NULL pointers: not) */
typedef struct OsmosVisionTaps
{
  float *embed;      /* [n][n_embd_v]: the patch embedding plus the learned positions */
  float *block_first; /* [n][n_embd_v]: after the first block */
  float *block_last;  /* [n][n_embd_v]: after the last block */
  float *post_ln;    /* [n][n_embd_v]: the merger's norm */
  float *blocks;     /* [n_layer][n][n_embd_v]: after each block */
} OsmosVisionTaps;
bool osmos_vision_encode_patches(OsmosVision *v, const float *patches, uint32_t gh, uint32_t gw,
                                 const OsmosVisionTaps *taps, OsmosVisionEmbeds *out, char err[OSMOS_ERR]);
/* the projector's own shape, for a caller making patches: a patch's side, the merge, the ViT's width, the pixels'
   normalization (mean[3], std[3]) */
void osmos_vision_shape(const OsmosVision *v, uint32_t *patch, uint32_t *merge, uint32_t *n_embd_v, float *mean,
                        float *std);
/* the projector's architecture kind (Qwen3-VL / Pixtral / Muse-Glimmer) */
MmprojKind osmos_vision_kind(const OsmosVision *v);
/* projector's native default merged-token budget per image (4096 for Qwen3-VL / Muse-Glimmer, 3025 for Pixtral) */
uint32_t osmos_vision_default_tokens(const OsmosVision *v);
/* extra projector metadata for standalone tools (position-table side / sparse window size; native image_size) */
void osmos_vision_meta(const OsmosVision *v, uint32_t *pos_side, uint32_t *image_size);

#ifdef __cplusplus
}
#endif

#endif

/*
osmos_vision_create
  the projector (osmos/vision/mmproj.h: qwen3vl_merger, BF16) to GPU memory as the encoder reads it: each block's
  matrices BF16 as stored (ffn_down's rows zero-padded to a whole 128-value slab: mm's), the patch embedding's two
  temporal slices summed once (an image is its frame twice), the rest F32. the scratch for max_pixels / patch^2
  patches beside it; nothing is allocated by an encode.

osmos_vision_encode
  decode (osmos/vision/image.h), smart_resize within [min_pixels, max_pixels], the processor's bicubic resize, the
  patches; then on the GPU: the patch embedding and the learned positions, n_layer blocks (LayerNorm, qkv, the 2-D
  rotary, bidirectional attention, out, LayerNorm, up, GELU (tanh), down), the merger (LayerNorm, merge x merge
  patches a row, fc1, GELU (erf), fc2). deterministic: the same bytes give the same rows, bit for bit.
*/
