#ifndef OSMOS_GPU_CALIB_TAP_H
#define OSMOS_GPU_CALIB_TAP_H

/* Engine-wide zero-overhead activation calibration tap hooked into mm.hip / mv.hip.
   Records exact per-column squared input activation sums (in_sum2[cols] and token count) for every
   registered 2-D resident weight matrix, writing standard llama.cpp-compatible GGUF v3 imatrix files. */

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "osmos/err.h"
#include "osmos/mem/ledger_hip.h"
#include "osmos/model/gguf.h"

typedef struct OsmosCalibTap OsmosCalibTap;

/* Active tap pointer (NULL during normal inference; checked behind __builtin_expect(..., 0)). */
extern OsmosCalibTap *g_osmos_calib_tap;

OsmosCalibTap *calib_tap_create(OsmosLedger *ledger, char err[OSMOS_ERR]);
bool calib_tap_add_tensor(OsmosCalibTap *tap, const char *name, const void *dev_ptr, uint32_t cols,
                          char err[OSMOS_ERR]);
bool calib_tap_add_table(OsmosCalibTap *tap, const Gguf *g, void *const *dev, char err[OSMOS_ERR]);
bool calib_tap_finalize(OsmosCalibTap *tap, char err[OSMOS_ERR]);
void calib_tap_destroy(OsmosCalibTap *tap);

/* Kernel-side observers (called only when g_osmos_calib_tap != NULL). */
void calib_tap_observe_f32(OsmosCalibTap *tap, const void *w, const float *x, uint32_t xs, uint32_t n, uint32_t cols,
                           void *stream);
void calib_tap_observe_x16(OsmosCalibTap *tap, const void *w, const void *x16, uint32_t n, uint32_t cols, void *stream);

/* Drain GPU, copy accumulated sum_x2 vectors to host, and write a llama.cpp-compatible GGUF v3 imatrix file. */
bool calib_tap_write(const OsmosCalibTap *tap, const char *path, const char *arch, uint32_t samples,
                     size_t *n_written_out, char err[OSMOS_ERR]);

#endif
