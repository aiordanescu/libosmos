/* Unit tests for engine-wide dynamic dense quantization policy and GGUF imatrix loader/writer. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "osmos/err.h"
#include "osmos/model/dense_quant.h"

#define CHECK(x)                                                               \
  do                                                                           \
  {                                                                            \
    if (!(x))                                                                  \
    {                                                                          \
      fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #x);    \
      return 1;                                                                \
    }                                                                          \
  } while (0)

int main(void)
{
  printf("[test_dense_quant] start\n");

  /* 1. Parsing and naming */
  OsmosDenseQuant m = OSMOS_DQ_NONE;
  CHECK(osmos_dq_parse("q8", &m) && m == OSMOS_DQ_Q8 && !strcmp(osmos_dq_name(m), "q8"));
  CHECK(osmos_dq_parse("q5k", &m) && m == OSMOS_DQ_Q5K && !strcmp(osmos_dq_name(m), "q5k"));
  CHECK(!osmos_dq_parse("q4", &m) && !osmos_dq_parse("", &m) && !osmos_dq_parse(NULL, &m));
  CHECK(!strcmp(osmos_dq_name(OSMOS_DQ_NONE), "none"));

  /* 2. Target-type policy matrix (never up-quantizes; falls back to Q8_0 on non-256-aligned BF16 under Q5K) */
  CHECK(osmos_dq_target_type(OSMOS_DQ_NONE, QTYPE_BF16, 256, 256) == 0);
  CHECK(osmos_dq_target_type(OSMOS_DQ_Q8, QTYPE_BF16, 256, 256) == QTYPE_Q8_0);
  CHECK(osmos_dq_target_type(OSMOS_DQ_Q8, QTYPE_F32, 32, 64) == QTYPE_Q8_0);
  CHECK(osmos_dq_target_type(OSMOS_DQ_Q8, QTYPE_Q8_0, 256, 256) == 0);
  CHECK(osmos_dq_target_type(OSMOS_DQ_Q8, QTYPE_MXFP8, 256, 256) == 0);
  CHECK(osmos_dq_target_type(OSMOS_DQ_Q8, QTYPE_Q4_K, 256, 256) == 0);

  CHECK(osmos_dq_target_type(OSMOS_DQ_Q5K, QTYPE_BF16, 256, 256) == OSMOS_DQ_TYPE_Q5_KR);
  CHECK(osmos_dq_target_type(OSMOS_DQ_Q5K, QTYPE_Q8_0, 64, 512) == OSMOS_DQ_TYPE_Q5_KR);
  CHECK(osmos_dq_target_type(OSMOS_DQ_Q5K, QTYPE_Q6_K, 16, 256) == OSMOS_DQ_TYPE_Q5_KR);
  CHECK(osmos_dq_target_type(OSMOS_DQ_Q5K, QTYPE_MXFP8, 32, 256) == OSMOS_DQ_TYPE_Q5_KR);
  CHECK(osmos_dq_target_type(OSMOS_DQ_Q5K, QTYPE_FP8_128, 32, 256) == OSMOS_DQ_TYPE_Q5_KR);
  /* Non-256 cols or non-16 rows: BF16 falls back to Q8_0, Q8_0 stays untouched */
  CHECK(osmos_dq_target_type(OSMOS_DQ_Q5K, QTYPE_BF16, 12, 256) == QTYPE_Q8_0);
  CHECK(osmos_dq_target_type(OSMOS_DQ_Q5K, QTYPE_BF16, 32, 128) == QTYPE_Q8_0);
  CHECK(osmos_dq_target_type(OSMOS_DQ_Q5K, QTYPE_Q8_0, 12, 256) == 0);
  CHECK(osmos_dq_target_type(OSMOS_DQ_Q5K, QTYPE_Q5_K, 256, 256) == 0);
  CHECK(osmos_dq_target_type(OSMOS_DQ_Q5K, QTYPE_Q4_K, 256, 256) == 0);

  /* 3. Byte sizing */
  CHECK(osmos_dq_bytes(QTYPE_Q8_0, 64, 128) == 64u * 4u * 34u);
  CHECK(osmos_dq_bytes(QTYPE_Q5_K, 64, 512) == 64u * 2u * 176u);
  CHECK(osmos_dq_bytes(OSMOS_DQ_TYPE_Q5_KR, 64, 512) == 64u * 2u * 180u);
  CHECK(osmos_dq_bytes(OSMOS_DQ_TYPE_Q5_KR, 15, 512) == 0);

  /* 4. Calib write + read + lookup + floor + determinism + arch check */
  char err[OSMOS_ERR] = "";
  const char *p1 = "/tmp/osmos_test_calib_1.gguf";
  const char *p2 = "/tmp/osmos_test_calib_2.gguf";
  float a[64], b[32];
  for (int i = 0; i < 64; i++)
    a[i] = i == 0 ? 0.0f : (float)(i * 2);
  for (int i = 0; i < 32; i++)
    b[i] = 10.0f + (float)i;
  const OsmosCalibWriteEntry we[2] = {
      {"blk.1.ffn_down.weight", 32, 4.0f, b},
      {"blk.0.attn_q.weight", 64, 8.0f, a},
  };
  CHECK(osmos_calib_write(p1, "mistral5", 16, we, 2, err));
  /* Reversed input order produces identical bytes & identity */
  const OsmosCalibWriteEntry we_rev[2] = {we[1], we[0]};
  CHECK(osmos_calib_write(p2, "mistral5", 16, we_rev, 2, err));

  CHECK(osmos_calib_check_file(p1, "mistral5", err));
  CHECK(osmos_calib_check_file(p1, NULL, err));
  CHECK(!osmos_calib_check_file(p1, "deepseek41", err));

  OsmosCalib *c1 = osmos_calib_open(p1, "mistral5", err);
  OsmosCalib *c2 = osmos_calib_open(p2, "mistral5", err);
  CHECK(c1 && c2);
  CHECK(c1->identity == c2->identity && c1->n_entries == 2 && c1->samples == 16);
  CHECK(!strcmp(c1->arch, "mistral5"));

  const float *wa = osmos_calib_lookup(c1, "blk.0.attn_q.weight", 64);
  const float *wb = osmos_calib_lookup(c1, "blk.1.ffn_down.weight", 32);
  CHECK(wa && wb);
  CHECK(wa[0] > 0.0f); /* zero channel floored strictly positive */
  /* Mean-normalized weights preserve exact channel ratios (scale-invariant in Q5_K while preventing FP32 underflow) */
  CHECK(fabsf(wa[2] / wa[1] - 2.0f) < 1e-5f);
  CHECK(fabsf(wb[1] / wb[0] - 1.1f) < 1e-5f);
  double mean_b = 0.0;
  for (int i = 0; i < 32; i++)
    mean_b += wb[i];
  CHECK(fabs(mean_b / 32.0 - 1.0) < 1e-5);
  CHECK(!osmos_calib_lookup(c1, "blk.0.attn_q.weight", 32)); /* wrong cols */
  CHECK(!osmos_calib_lookup(c1, "blk.9.attn_q.weight", 64)); /* missing */

  /* Wrong arch refused */
  CHECK(!osmos_calib_open(p1, "deepseek41", err));

  /* Negative / NaN refused on write */
  float bad_v[4] = {1.0f, -1.0f, 2.0f, 3.0f};
  const OsmosCalibWriteEntry bad_e = {"blk.0.x.weight", 4, 1.0f, bad_v};
  CHECK(!osmos_calib_write(p2, "mistral5", 1, &bad_e, 1, err));

  char note[128];
  osmos_dq_note(OSMOS_DQ_Q5K, 120, 4, -(int64_t)(2ull << 30), 120, true, note, sizeof note);
  CHECK(strstr(note, "Q5_KR") && strstr(note, "120 Q5_KR") && strstr(note, "calib 120/124"));

  osmos_calib_destroy(c1);
  osmos_calib_destroy(c2);
  unlink(p1);
  unlink(p2);

  printf("[test_dense_quant] ok\n");
  return 0;
}
