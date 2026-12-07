// Qwen3.8-Flash-Next's forward against its golden outputs: test_recur_q4x_golden's workloads and properties on the
// other qwen4exp model (48 layers, D 2560, 48 value heads over 16 key heads; core [16, 32) for its adapters). the
// golden file (~/osmos-oracle/recur-q38-golden/golden.txt, or OSMOS_RECUR_GOLDEN's dir) is the stock model's, written
// by the build before the q4x forward took the module; a stock build, an adapter at T = 1 (alesha-pro's, Jason
// Titus's) and gate 0 at T = 2 and 3 give its bits. needs a gfx1151 and Qwen3.8-Flash-Next (OSMOS_TEST_QWEN38: its
// first shard, default ~/Models/qwen38/UD-IQ3_XXS/Qwen3.8-Flash-Next-UD-IQ3_XXS-00001-of-00004.gguf); 77 without it.
#define RECUR_GOLDEN_Q38 1
#include "test_recur_q4x_golden.hip"
