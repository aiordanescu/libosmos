// NemoChonk's fused decode launches against the separate ones they replace, bit for bit (DESIGN.md, "the decode step's
// launches"): 1 .. 8 rows, 1 .. 4 sequences, the stack's types, guard values around every output. No model needed.
#include "m5_fuse_common.h"
#include "m5_fuse_experts.h"
#include "m5_fuse_scan.h"

int main() {
  int nd = 0;
  if (hipGetDeviceCount(&nd) != hipSuccess || nd < 1) return printf("SKIP: no GPU\n"), 77;
#if defined(__CUDACC__)
  return printf("SKIP: the fused launches are gfx1151's\n"), 77;
#endif
  test_slabs();
  test_scan();
  test_experts();
  printf("test_m5_fuse_gpu: OK\n");
  return 0;
}
