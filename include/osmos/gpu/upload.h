#ifndef OSMOS_GPU_UPLOAD_H
#define OSMOS_GPU_UPLOAD_H

/* a model's tensor read into GPU memory of its own (the families that hold their weights whole: q4x, q35) */

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "osmos/err.h"
#include "osmos/mem/ledger_hip.h"
#include "osmos/model/dense_quant.h"
#include "osmos/model/gguf.h"

/* default pinned H2D upload chunk size shared across engine families */
#define GPU_READ_PIECE (64ull << 20)

/* t's bytes into a new device allocation (*dev; a 0-byte tensor one byte), read from its file through the pinned
   host buffer pin (piece bytes) a piece at a time: NULL, or which step failed (for the caller's message; *dev then
   holds whatever was allocated, for the caller's free). every allocation here through l (osmos/mem/ledger.h: the
   caller's build's; NULL counts nothing) - a refusal its ("refused by the ledger: ...") */
const char *gpu_read_tensor(OsmosLedger *l, const Gguf *g, const GgufTensor *t, void *pin, uint64_t piece, void **dev);

/* every tensor of g a skip does not pass over (NULL: every one) into GPU memory of its own, its pointer at its index
   in a new table (*dev, n_tensors long; a skipped one NULL), read piece bytes at a time through one pinned buffer -
   the families' upload. false with why ("NAME: not read into GPU memory (WHY)", or out of
   memory) in err (OSMOS_ERR bytes: osmos/err.h); *dev then holds what was read, for gpu_free_table */
typedef bool (*gpu_upload_skip)(const GgufTensor *t, void *arg);
bool gpu_upload_table(OsmosLedger *l, const Gguf *g, uint64_t piece, gpu_upload_skip skip, void *arg, void ***dev,
                      char *err);

typedef struct GpuDqStats
{
  uint32_t n_q5k;
  uint32_t n_q8;
  uint32_t calib_hits;
  int64_t delta_bytes;
} GpuDqStats;

/* Optional policy returning target quantized type (QTYPE_Q8_0, QTYPE_Q5_K, OSMOS_DQ_TYPE_Q5_KR), or 0 to keep raw. */
typedef uint32_t (*gpu_dq_policy)(const GgufTensor *t, void *arg);

/* Stream-upload every non-skipped tensor of `g` into GPU memory; tensors selected by `dq_policy` are quantized
   chunk-by-chunk on GPU via a single staging buffer (zero BF16 VRAM spike) with optional `calib` importance weights.
   When `dq_policy` is NULL, allocates zero staging memory and behaves identically to gpu_upload_table. */
bool gpu_upload_table_dq(OsmosLedger *l, const Gguf *g, uint64_t piece, gpu_upload_skip skip, void *arg,
                         gpu_dq_policy dq_policy, void *dq_arg, const OsmosCalib *calib, void *stream, void ***dev,
                         uint32_t **dq_type_out, GpuDqStats *stats, char *err);

/* Single-tensor chunked disk-to-GPU quantized upload using caller-provided pinned + device staging buffers. */
const char *gpu_read_tensor_dq(OsmosLedger *l, const Gguf *g, const GgufTensor *t, uint32_t target_type,
                               const float *imatrix, void *pin, void *stage, uint64_t piece, void *stream, void **dev);
const char *gpu_read_tensor_dq_fd(OsmosLedger *l, int fd, const GgufTensor *t, uint32_t target_type,
                                  const float *imatrix, float **d_im_buf, uint32_t *d_im_cap, void *pin, void *stage,
                                  uint64_t piece, void *stream, void **dev);

/* Effective resident byte size of `t` given `dq_type` (0 = original t->type). */
uint64_t gpu_tensor_bytes_dq(const GgufTensor *t, uint32_t dq_type);

/* a table's tensors freed (a shared one - shared[i], NULL none - left: its bytes another buffer's), then the table */
void gpu_free_table(OsmosLedger *l, const Gguf *g, void **dev, const bool *shared);
/* the bytes a table holds (each tensor read, a shared one - shared[i] - not its): a build's count of its upload */
uint64_t gpu_table_bytes(const Gguf *g, void *const *dev, const bool *shared);
uint64_t gpu_table_bytes_dq(const Gguf *g, void *const *dev, const bool *shared, const uint32_t *dq_type);

struct GpuBufs;
/* concatenate k resident tensors of g into one new GpuBufs allocation (*slot_out): copies each dev[i] into the
   combined buffer, frees each original dev[i] via l, repoints dev[i] into the buffer, and marks in_joint[i].
   returns the combined buffer, or NULL on allocation/copy failure */
void *gpu_joint_concat(struct GpuBufs *bufs, OsmosLedger *l, const Gguf *g, void **dev, bool *in_joint,
                       const GgufTensor *const *t, int k, void **slot_out);
/* Like gpu_joint_concat, honoring effective byte sizes from optional `dq_type` (refuses QUANT_Q5_KR slices). */
void *gpu_joint_concat_dq(struct GpuBufs *bufs, OsmosLedger *l, const Gguf *g, void **dev, bool *in_joint,
                          const uint32_t *dq_type, const GgufTensor *const *t, int k, void **slot_out);

/* a head's Q8_0 copy: V rows of D values (type, row_bytes apart on the device) dequantized and quantized again by
   ggml's Q8_0 (q4x_kv_put: blocks of 32, d = amax / 127) 4,096 rows at a time, into a new allocation *out - Qwen3.5's
   and LFM3's head. false (*out NULL) where the GPU refused or a launch failed; *out l's (freed
   with ledger_free) */
bool gpu_q8_rows(OsmosLedger *l, uint32_t type, const void *src, uint64_t row_bytes, uint32_t V, uint32_t D, void **out);
/* a drafter head's Q4_0 copy: V rows of D values (multiple of 32) quantized as quant_pack_q4_0, 4,096 rows at a time */
bool gpu_q4_rows(OsmosLedger *l, uint32_t type, const void *src, uint64_t row_bytes, uint32_t V, uint32_t D, void **out);

/* host-quantize an F32 matrix [rows][cols] to ggml Q8_0 (32-val blocks) on CPU threads and upload into GpuBufs */
bool gpu_q8_up(struct GpuBufs *b, const float *x, uint64_t rows, uint32_t cols, void **dev);
/* chunked disk-to-GPU quantize of a 2-D BF16 or F32 GGUF tensor to Q8_0 or Q4_0 into GpuBufs (~50 MiB peak host RAM) */
bool gpu_head_quant_up(struct GpuBufs *b, const Gguf *g, const GgufTensor *t, bool q4, void **dev);

/* true iff t belongs to g and mask[t - g->tensors] is non-zero */
static inline bool gpu_tensor_flagged(const Gguf *g, const uint8_t *mask, const GgufTensor *t)
{
  return g && mask && t && t >= g->tensors && (size_t)(t - g->tensors) < g->n_tensors &&
         mask[t - g->tensors] != 0;
}

/* in-place W4H32 repack of one resident 2-D tensor (uses stream + gpu_stream_drain, never hipDeviceSynchronize):
   skips cleanly (returns true) when t is NULL, already flagged, not in g, not resident, or not accepted by w4a4_takes.
   on success swaps dev[idx], sets w4_mask[idx] = 1, and accumulates (new_bytes - old_bytes) into *delta_bytes */
bool gpu_repack_w4a4_one(OsmosLedger *l, const Gguf *g, void **dev, uint8_t *w4_mask, const GgufTensor *t,
                         int64_t *delta_bytes, void *stream, char err[OSMOS_ERR]);
/* repack every tensor i of g with want[i] (and !skip_mask[i] when skip_mask != NULL) to W4H32 */
bool gpu_repack_w4a4_table(OsmosLedger *l, const Gguf *g, void **dev, const bool *want, const uint8_t *skip_mask,
                           uint8_t *w4_mask, int64_t *delta_bytes, void *stream, char err[OSMOS_ERR]);

/* in-place Q5_K -> QUANT_Q5_KR repack of one resident 2-D tensor (stream + gpu_stream_drain):
   skips cleanly when t is NULL, not Q5_K, not resident, or shape not 16x256-aligned */
bool gpu_repack_q5k_one(OsmosLedger *l, const Gguf *g, void **dev, const GgufTensor *t, int64_t *delta_bytes,
                        void *stream, char err[OSMOS_ERR]);
/* repack every resident 2-D Q5_K tensor i of g (filtered by optional want[i] and !skip_mask[i]) to QUANT_Q5_KR */
bool gpu_repack_q5k_table(OsmosLedger *l, const Gguf *g, void **dev, const bool *want, const bool *skip_mask,
                          int64_t *delta_bytes, void *stream, char err[OSMOS_ERR]);

#endif
