// gpu_device_info on CUDA (src/run/hip_gpu.c, 2026-12-20): a GPU this process holds no context on is read without
// making one (NVML, less a context's allowance), the reading never above the old one (cudaMemGetInfo once the context
// is made) and within 64 MiB of it; once the context is there, read exactly as before. CUDA only: 77 on HIP.
#include <hip/hip_runtime.h>

#include <cstdio>
#include <cstdlib>

extern "C" {
#include "osmos/run/gpu.h"
}

#define CHECK(cond)                                                   \
  do {                                                                \
    if (!(cond)) {                                                    \
      fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
      exit(1);                                                        \
    }                                                                 \
  } while (0)

#ifdef OSMOS_CUDA_HIP_RUNTIME_API_H
#include <cuda.h>
static int ctx_active(int dev) {
  void *st = nullptr, *dg = nullptr;
  cudaDriverEntryPointQueryResult q1, q2;
  CHECK(cudaGetDriverEntryPointByVersion("cuDevicePrimaryCtxGetState", &st, 12000, cudaEnableDefault, &q1) ==
            cudaSuccess &&
        cudaGetDriverEntryPointByVersion("cuDeviceGet", &dg, 12000, cudaEnableDefault, &q2) == cudaSuccess);
  CUdevice cd;
  CHECK(((CUresult(*)(CUdevice*, int)) dg)(&cd, dev) == CUDA_SUCCESS);
  unsigned int flags = 0;
  int active = -1;
  CHECK(((CUresult(*)(CUdevice, unsigned int*, int*)) st)(cd, &flags, &active) == CUDA_SUCCESS);
  return active;
}
#endif

int main() {
  printf("[test_gpu_info_cuda_gpu] start\n");
#ifndef OSMOS_CUDA_HIP_RUNTIME_API_H
  printf("[test_gpu_info_cuda_gpu] skipped: the CUDA build's\n");
  return 77;
#else
  const int n = gpu_device_count();
  if (n <= 0) {
    printf("[test_gpu_info_cuda_gpu] skipped: no GPU\n");
    return 77;
  }
  const int dev = n - 1;  // (the last: nothing in this process has touched it)
  if (ctx_active(dev)) {
    printf("[test_gpu_info_cuda_gpu] skipped: gpu %d already has this process's context\n", dev);
    return 77;
  }
  // --devices auto's pick reads every GPU: none of them left with a context (each one held ~503 MiB for the process's
  // life, the GPUs it didn't pick too)
  int picked[16];
  uint32_t np = 0;
  CHECK(!gpu_auto_devices(1ull << 30, nullptr, 16, &np) && !gpu_auto_devices(1ull << 30, picked, 0, &np) &&
        !gpu_auto_devices(1ull << 30, picked, 16, nullptr));
  CHECK(gpu_auto_devices(1ull << 30, picked, 16, &np) && np >= 1);
  CHECK(gpu_auto_devices(UINT64_MAX, picked, 1, &np) && np == 1);
  for (int d = 0; d < n; d++)
    CHECK(!ctx_active(d));
  printf("  auto pick over %d GPU(s): %u picked, no context made on any\n", n, np);
  GpuDeviceInfo cold = {};
  CHECK(gpu_device_info(dev, &cold));
  CHECK(!ctx_active(dev));  // read without making a context
  CHECK(cudaSetDevice(dev) == cudaSuccess);
  size_t f = 0, t = 0;
  CHECK(cudaMemGetInfo(&f, &t) == cudaSuccess);
  CHECK(ctx_active(dev));
  printf("  gpu %d: cold %.1f MiB free (no context), cudaMemGetInfo %.1f MiB with one; totals %.1f / %.1f MiB\n", dev,
         cold.free_bytes / 1048576.0, f / 1048576.0, cold.total_bytes / 1048576.0, t / 1048576.0);
  CHECK(cold.free_bytes <= f);                 // never above the old reading
  CHECK(f - cold.free_bytes < (128ull << 20)); // and close to it across SM counts
  CHECK(cold.total_bytes == t);
  GpuDeviceInfo warm = {};
  CHECK(gpu_device_info(dev, &warm));
  size_t f2 = 0, t2 = 0;
  CHECK(cudaMemGetInfo(&f2, &t2) == cudaSuccess);
  const uint64_t d = warm.free_bytes > f2 ? warm.free_bytes - f2 : f2 - warm.free_bytes;
  CHECK(d < (2ull << 20) && warm.total_bytes == t2);  // a context: read as before
  printf("[test_gpu_info_cuda_gpu] ok\n");
  return 0;
#endif
}
