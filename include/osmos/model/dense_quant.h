#ifndef OSMOS_MODEL_DENSE_QUANT_H
#define OSMOS_MODEL_DENSE_QUANT_H

/* Engine-wide dynamic dense quantization (--q8-dense / --q5k-dense) and activation calibration (--calib / imatrix).
   Supports both native Osmos calibration files and standard llama.cpp GGUF imatrix files (<name>.in_sum2 + .counts). */

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "osmos/err.h"
#include "osmos/model/qtype.h"

#define OSMOS_DQ_TYPE_Q5_KR (0x100u | QTYPE_Q5_K)
#define OSMOS_DQ_Q5_KR_BYTES_A_BLOCK 180u

typedef enum OsmosDenseQuant
{
  OSMOS_DQ_NONE = 0,
  OSMOS_DQ_Q8 = 1,
  OSMOS_DQ_Q5K = 2,
} OsmosDenseQuant;

typedef struct OsmosCalibEntry
{
  char *name;     /* GGUF weight tensor name, e.g. "blk.0.attn_q.weight" */
  uint32_t cols;  /* input dimension ne[0] */
  float *weights; /* normalized positive per-channel importance [cols] = max(in_sum2/count, floor) */
} OsmosCalibEntry;

typedef struct OsmosCalib
{
  char arch[64];            /* general.architecture if present, else "" */
  uint32_t samples;         /* imatrix.chunk_count / calibration sample count */
  uint64_t identity;        /* deterministic FNV-1a over sorted (name, cols, weights) */
  OsmosCalibEntry *entries; /* sorted by name */
  size_t n_entries;
} OsmosCalib;

/* Raw write entry for osmos_calib_write (in_sum2[0..cols-1] accumulated squared activations over `count` tokens). */
typedef struct OsmosCalibWriteEntry
{
  const char *name;
  uint32_t cols;
  float count;
  const float *in_sum2;
} OsmosCalibWriteEntry;

/* Parse "q8" or "q5k" (case-sensitive canonical config strings). Returns false on any other string. */
bool osmos_dq_parse(const char *s, OsmosDenseQuant *out);
const char *osmos_dq_name(OsmosDenseQuant mode);

/* Target quantized type for a 2-D dense matrix [rows, cols] of `src_type`, or 0 to keep source precision.
   Never up-quantizes or re-quantizes weights already at or below the target bpw. */
uint32_t osmos_dq_target_type(OsmosDenseQuant mode, uint32_t src_type, uint64_t rows, uint64_t cols);

/* Whether `mode` may quantize the projections most sensitive to rounding: the K/V writers of every family, and
   Mistral 5's DSA output and shared experts. Q8_0 may; Q5_K leaves them in source precision. */
bool osmos_dq_takes_sensitive(OsmosDenseQuant mode);

/* Exact byte size of a matrix [rows, cols] in `target_type` (QTYPE_Q8_0, QTYPE_Q5_K, OSMOS_DQ_TYPE_Q5_KR), or 0. */
uint64_t osmos_dq_bytes(uint32_t target_type, uint64_t rows, uint64_t cols);

/* Format a concise status note for OsmosStats.dense_quant. */
void osmos_dq_note(OsmosDenseQuant mode, uint32_t n_q5k, uint32_t n_q8, int64_t delta_bytes, uint32_t calib_hits,
                   bool has_calib, char *out, size_t cap);

/* Load and validate a GGUF imatrix calibration file (osmos-calib.gguf or llama.cpp imatrix.gguf). */
OsmosCalib *osmos_calib_open(const char *path, const char *expected_arch, char err[OSMOS_ERR]);
void osmos_calib_destroy(OsmosCalib *c);

/* Fast header-only validation for osmos-api --check (checks format, arch if present, and tensor shapes). */
bool osmos_calib_check_file(const char *path, const char *expected_arch, char err[OSMOS_ERR]);

/* Look up per-column importance vector [cols] for tensor `name`, or NULL if absent / dim mismatch. */
const float *osmos_calib_lookup(const OsmosCalib *c, const char *name, uint32_t cols);

/* Atomically write a deterministic llama.cpp-compatible GGUF v3 imatrix file. */
bool osmos_calib_write(const char *path, const char *arch, uint32_t samples, const OsmosCalibWriteEntry *entries,
                       size_t n_entries, char err[OSMOS_ERR]);

#endif
