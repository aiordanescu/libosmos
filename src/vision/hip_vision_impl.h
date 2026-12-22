#ifndef OSMOS_HIP_VISION_IMPL_H
#define OSMOS_HIP_VISION_IMPL_H
/* private shared state between src/vision/hip_vision.c and src/vision/hip_vision_muse.c */
#include <stdbool.h>
#include <stdint.h>

#include <hip/hip_runtime_api.h>

#include "osmos/err.h"
#include "osmos/gpu/bufs.h"
#include "osmos/mem/ledger.h"
#include "osmos/vision/mmproj.h"
#include "osmos/vision/vision.h"

#define VISION_F sizeof(float)
#define VISION_SLAB 128u /* mm's widest slab: BF16 ffn_down rows padded to it */

typedef struct VitLayer
{
  float *ln1_w, *ln1_b, *qkv_b, *q_b, *k_b, *v_b, *out_b, *ln2_w, *ln2_b, *up_b, *down_b;
  void *qkv_w, *q_w, *k_w, *v_w, *out_w, *gate_w, *up_w, *down_w;
  uint32_t q_type, k_type, v_type, out_type, up_type, down_type;
  uint32_t down_cols;
} VitLayer;

struct OsmosVision
{
  OsmosVisionOpts o;
  MmprojShape s;
  OsmosLedger *ledger;
  GpuBufs bufs;
  hipStream_t stream;
  Mmproj *m;           /* kept validated until GPU upload finishes (lazy); NULL once resident */
  int *fds;            /* O_RDONLY | O_CLOEXEC fds opened at create (anti-TOCTOU); closed on upload/destroy */
  int n_fds;
  uint64_t need_bytes; /* exact GPU + pinned footprint when materialized (including GPU_BUFS_PAD) */
  bool ready;
  uint32_t ffp, max_n, max_pos; /* n_ff padded to SLAB; patches at most; rotary positions at most */
  VitLayer *layer;
  float *patch_w, *patch_b, *pos, *pre_w, *pre_b, *post_w, *post_b, *fc1_b, *fc2_b;
  void *merger_w, *fc1_w, *fc1b_w, *fc2_w;
  uint32_t fc1_type, fc1b_type, fc2_type;
  float *img_break_h, *img_end_h; /* Pixtral host-side F32 separator rows [proj_dim] */
  float *h, *t, *a, *px, *wts, *cos_t, *sin_t, *out, *row_scale;
  int32_t *taps, *muse_idx, *overflow; /* muse_idx: 5 * max_n i32s [rpos_w|rpos_h|win_lo|win_hi|inv_perm] */
  void *x16, *x16_lo, *q16, *k16, *vt16;
  uint8_t *pin; /* pinned: an image's inputs up, its rows down */
  uint64_t pin_bytes;
};

static inline uint32_t vision_whole(uint32_t n, uint32_t m) { return (n + m - 1u) / m * m; }

bool vision_upload(OsmosVision *v, const int *fds, const GgufTensor *t, void *p, void *tmp, char *err);
bool vision_upload_down(OsmosVision *v, const int *fds, const GgufTensor *t, void *p, uint8_t *tmp, char *err);
bool vision_upload_patch(OsmosVision *v, const Mmproj *m, const int *fds, float *tmp, char *err);
bool vision_tap(OsmosVision *v, float *host, const float *dev, uint64_t bytes, char *err);
bool vision_layer_taps(OsmosVision *v, const OsmosVisionTaps *taps, uint32_t i, uint32_t n, char *err);

/* Muse-Glimmer-1.5 GPU hooks (src/vision/hip_vision_muse.c) */
bool vision_muse_shapes(const OsmosVision *v, const Mmproj *m, char *err);
uint64_t vision_muse_weight_bytes(const OsmosVision *v, const Mmproj *m);
bool vision_muse_upload(OsmosVision *v, const Mmproj *m, const int *fds, uint8_t *tmp, char *err);
bool vision_muse_encode(OsmosVision *v, uint32_t gh, uint32_t gw, const OsmosVisionTaps *taps, char *err);

#endif
