#ifndef OSMOS_GPU_JOINT_H
#define OSMOS_GPU_JOINT_H

/* Shared multi-output matrix joint concat & runner (src/mem/hip_joint.c):
   groups resident tensors sharing one input x by quantization type (concatenating non-W4A4 groups via
   gpu_joint_concat and keeping W4A4 members pointer-only for w4a4_mat_multi) across HY4 and MC5 */

#include <stdbool.h>
#include <stdint.h>

#include "osmos/gpu/bufs.h"
#include "osmos/gpu/w4a4.h"
#include "osmos/mem/ledger.h"
#include "osmos/model/gguf.h"

#ifdef __cplusplus
extern "C" {
#endif

#define GPU_JOINT_MAX 6u

typedef struct GpuJoint
{
  uint32_t n_runs, total;
  struct
  {
    uint32_t type, rows, off;
    bool is_w4;
    const void *w;
    uint32_t n_mem;
    uint8_t mem[GPU_JOINT_MAX];
    uint32_t m_rows[GPU_JOINT_MAX];
    const void *m_w[GPU_JOINT_MAX]; /* per-member weights for W4A4 runs (zero concat copy) */
  } run[GPU_JOINT_MAX];
  uint32_t off[GPU_JOINT_MAX];
} GpuJoint;

/* Group k <= GPU_JOINT_MAX tensors by type (w4_mask optional: NULL means no W4A4 tensors), concatenating
   non-W4A4 runs of >= 2 tensors into slot_arr[(*n_slots)++] via gpu_joint_concat. */
bool gpu_joint_build(GpuBufs *bufs, OsmosLedger *l, const Gguf *g, void **dev, bool *in_joint, const uint8_t *w4_mask,
                     const GgufTensor *const *ts, const uint32_t *rows, uint32_t k, GpuJoint *out, void **slot_arr,
                     uint32_t *n_slots);
/* Like gpu_joint_build, honoring dynamic quantized effective types in optional `dq_type` (keeps QUANT_Q5_KR runs
   unconcatenated as 1-member runs so tiled Q5_KR layouts remain intact). */
bool gpu_joint_build_dq(GpuBufs *bufs, OsmosLedger *l, const Gguf *g, void **dev, bool *in_joint,
                        const uint8_t *w4_mask, const uint32_t *dq_type, const GgufTensor *const *ts,
                        const uint32_t *rows, uint32_t k, GpuJoint *out, void **slot_arr, uint32_t *n_slots);

/* Run joint on 1 token into one contiguous flat output buffer `out` (member b lands at out + j->off[b]) */
bool gpu_joint_flat(const GpuJoint *j, const W4a4Act *w4_act, uint32_t cols, const float *x, float *out, void *stream);

/* Run joint on n tokens into per-member destination buffers dsts[mem[k]] */
bool gpu_joint_run(const GpuJoint *j, const W4a4Act *w4_act, uint32_t cols, const float *x, uint32_t n,
                   float *const *dsts, void *stream);

#ifdef __cplusplus
}
#endif

#endif
