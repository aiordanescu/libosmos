/* vision stub for CUDA builds before v0.35.1 vision port: fails closed with clear diagnostic */
#include <stdlib.h>

#include "osmos/err.h"
#include "osmos/vision/vision.h"

OsmosVision *osmos_vision_create(const OsmosVisionOpts *o, OsmosLedger *ledger, char err[OSMOS_ERR])
{
  (void)o, (void)ledger;
  osmos_fail(err, "vision: CUDA vision encoder is not built in this release (scheduled for v0.35.1)");
  return NULL;
}

void osmos_vision_destroy(OsmosVision *v) { (void)v; }
uint32_t osmos_vision_n_embd(const OsmosVision *v) { return (void)v, 0u; }
uint64_t osmos_vision_bytes(const OsmosVision *v) { return (void)v, 0ull; }
bool osmos_vision_loaded(const OsmosVision *v) { return (void)v, false; }

bool osmos_vision_encode(OsmosVision *v, const uint8_t *bytes, size_t len, OsmosVisionEmbeds *out, char err[OSMOS_ERR])
{
  (void)v, (void)bytes, (void)len, (void)out;
  return osmos_fail(err, "vision: CUDA vision encoder is not built in this release"), false;
}

void osmos_vision_embeds_free(OsmosVisionEmbeds *e)
{
  if (!e)
    return;
  free(e->rows);
  e->rows = NULL, e->n_tokens = 0, e->n_embd = 0;
}

bool osmos_vision_encode_patches(OsmosVision *v, const float *patches, uint32_t gh, uint32_t gw,
                                 const OsmosVisionTaps *taps, OsmosVisionEmbeds *out, char err[OSMOS_ERR])
{
  (void)v, (void)patches, (void)gh, (void)gw, (void)taps, (void)out;
  return osmos_fail(err, "vision: CUDA vision encoder is not built in this release"), false;
}

void osmos_vision_shape(const OsmosVision *v, uint32_t *patch, uint32_t *merge, uint32_t *n_embd_v, float *mean,
                        float *std)
{
  (void)v;
  if (patch)
    *patch = 0;
  if (merge)
    *merge = 0;
  if (n_embd_v)
    *n_embd_v = 0;
  for (int i = 0; i < 3; i++)
  {
    if (mean)
      mean[i] = 0.0f;
    if (std)
      std[i] = 1.0f;
  }
}

MmprojKind osmos_vision_kind(const OsmosVision *v) { return (void)v, MMPROJ_KIND_QWEN3VL; }
uint32_t osmos_vision_default_tokens(const OsmosVision *v) { return (void)v, OSMOS_VISION_DEFAULT_TOKENS_QWEN3VL; }

void osmos_vision_meta(const OsmosVision *v, uint32_t *pos_side, uint32_t *image_size)
{
  (void)v;
  if (pos_side)
    *pos_side = 0u;
  if (image_size)
    *image_size = 0u;
}
