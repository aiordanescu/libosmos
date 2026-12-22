#include <stdio.h>
#include <string.h>
#include <time.h>

#include <hip/hip_runtime_api.h>

#include "osmos/run/fit.h"
#include "osmos/run/gpu.h"

int gpu_device_count(void)
{
  int n = 0;
  return hipGetDeviceCount(&n) == hipSuccess && n > 0 ? n : 0;
}

#ifdef OSMOS_CUDA_HIP_RUNTIME_API_H
/* the CUDA build (the shim's <hip/hip_runtime_api.h> is cuda_runtime_api.h): a GPU's free memory without making a
   context on it. NVML (the driver's libnvidia-ml, dlopen'd: no link dependency) reads it as the driver sees it; the
   GPU matched by PCI bus id (CUDA's and NVML's orders differ under CUDA_VISIBLE_DEVICES / FASTEST_FIRST). Only for a
   GPU with no primary context yet (cuDevicePrimaryCtxGetState): one with a context is read as before, exactly. NVML's
   free then counts the context this process will make on the GPU when it uses it, which cudaMemGetInfo's never did -
   so a context's allowance off it: 2026-12-20 on 2x RTX 5090 (170 SMs) a context took 503 and 517 MiB and NVML's
   free after one equals cudaMemGetInfo's to the MiB; the allowance 200 MiB + 2 MiB an SM (540 MiB on a 5090) covers
   both 503 and 517 MiB contexts without over-penalizing smaller-SM GPUs, so the reading is never above the old one. false (the caller reads it the old way): no NVML, no driver entry point, a GPU
   with a context, or any call failing */
#include <dlfcn.h>
#include <pthread.h>

#include <cuda.h>
#include <nvml.h>

static struct
{
  pthread_once_t once;
  bool ok;
  nvmlReturn_t (*by_bus)(const char *, nvmlDevice_t *);
  nvmlReturn_t (*mem)(nvmlDevice_t, nvmlMemory_v2_t *);
  CUresult (*ctx_state)(CUdevice, unsigned int *, int *);
  CUresult (*dev_get)(CUdevice *, int);
} g_nv = {.once = PTHREAD_ONCE_INIT};

static void nv_open(void)
{
  void *h = dlopen("libnvidia-ml.so.1", RTLD_NOW | RTLD_LOCAL);
  if (!h)
    return;
  nvmlReturn_t (*init)(void) = (nvmlReturn_t(*)(void))dlsym(h, "nvmlInit_v2");
  g_nv.by_bus = (nvmlReturn_t(*)(const char *, nvmlDevice_t *))dlsym(h, "nvmlDeviceGetHandleByPciBusId_v2");
  g_nv.mem = (nvmlReturn_t(*)(nvmlDevice_t, nvmlMemory_v2_t *))dlsym(h, "nvmlDeviceGetMemoryInfo_v2");
  void *st = NULL, *dg = NULL;
  enum cudaDriverEntryPointQueryResult q1, q2;
  if (!init || !g_nv.by_bus || !g_nv.mem || init() != NVML_SUCCESS ||
      cudaGetDriverEntryPointByVersion("cuDevicePrimaryCtxGetState", &st, 12000, cudaEnableDefault, &q1) != cudaSuccess ||
      cudaGetDriverEntryPointByVersion("cuDeviceGet", &dg, 12000, cudaEnableDefault, &q2) != cudaSuccess ||
      q1 != cudaDriverEntryPointSuccess || q2 != cudaDriverEntryPointSuccess || !st || !dg)
    return; /* (NVML left loaded: the process's life, as its handles) */
  g_nv.ctx_state = (CUresult(*)(CUdevice, unsigned int *, int *))st;
  g_nv.dev_get = (CUresult(*)(CUdevice *, int))dg;
  g_nv.ok = true;
}

static bool cuda_free_without_context(int dev, uint64_t *free_b, uint64_t *total_b)
{
  (void)pthread_once(&g_nv.once, nv_open);
  if (!g_nv.ok)
    return false;
  CUdevice cd;
  unsigned int flags = 0;
  int active = 1;
  if (g_nv.dev_get(&cd, dev) != CUDA_SUCCESS || g_nv.ctx_state(cd, &flags, &active) != CUDA_SUCCESS || active)
    return false; /* (a context already: cudaMemGetInfo makes nothing new) */
  char bus[32];
  nvmlDevice_t nd;
  nvmlMemory_v2_t m = {.version = nvmlMemory_v2};
  int sms = 0;
  if (cudaDeviceGetPCIBusId(bus, (int)sizeof bus, dev) != cudaSuccess || g_nv.by_bus(bus, &nd) != NVML_SUCCESS ||
      g_nv.mem(nd, &m) != NVML_SUCCESS || cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess)
    return false;
  const uint64_t ctx = (200ull << 20) + (uint64_t)(sms > 0 ? sms : 0) * (2ull << 20);
  *free_b = m.free > ctx ? m.free - ctx : 0;
  *total_b = m.total > m.reserved ? m.total - m.reserved : m.total; /* (v2's total counts the driver's reserve;
                                                                     cudaMemGetInfo's, read before, doesn't) */
  return true;
}
#endif

bool gpu_device_info(int dev, GpuDeviceInfo *out)
{
  if (!out || dev < 0)
    return false;
  const int n = gpu_device_count();
  if (dev >= n)
    return false;
  memset(out, 0, sizeof *out);
  out->id = dev;
  int integrated = 0, mem_khz = 0, bus_bits = 0;
#ifndef OSMOS_CUDA_HIP_RUNTIME_API_H
  /* HIP: fail-safe to unified/integrated if the attribute query fails so an APU never double-counts RAM+VRAM */
  out->integrated = true;
#endif
  if (hipDeviceGetAttribute(&integrated, hipDeviceAttributeIntegrated, dev) == hipSuccess)
    out->integrated = integrated != 0;
  (void)hipDeviceGetAttribute(&mem_khz, hipDeviceAttributeMemoryClockRate, dev);
  (void)hipDeviceGetAttribute(&bus_bits, hipDeviceAttributeMemoryBusWidth, dev);
  hipDeviceProp_t prop;
  if (hipGetDeviceProperties(&prop, dev) == hipSuccess)
  {
    snprintf(out->name, sizeof out->name, "%.*s", (int)(sizeof out->name - 1), prop.name);
    out->total_bytes = (uint64_t)prop.totalGlobalMem;
  }
  else
    snprintf(out->name, sizeof out->name, "gpu%d", dev);
  /* DDR effective rate = 2 * mem_clock_khz (kHz) * bus_width (bits) / 8 / 1e6 -> GB/s */
  if (mem_khz > 0 && bus_bits > 0)
    out->bw_gbps = 2.0 * (double)mem_khz * ((double)bus_bits / 8.0) / 1e6;
  else
    out->bw_gbps = out->integrated ? 256.0 : 500.0;

#ifdef OSMOS_CUDA_HIP_RUNTIME_API_H
  /* CUDA: a GPU this process holds no context on is read through NVML, not made current - cudaSetDevice makes its
     primary context (~503 MiB on a 5090), kept for the process's life on a GPU --devices auto may never pick */
  {
    uint64_t nv_free = 0, nv_total = 0;
    if (cuda_free_without_context(dev, &nv_free, &nv_total))
    {
      out->free_bytes = nv_free;
      if (nv_total)
        out->total_bytes = nv_total;
      return true;
    }
  }
#endif
  int prev = 0;
  const bool had_prev = hipGetDevice(&prev) == hipSuccess;
  if (!had_prev || prev != dev)
  {
    if (hipSetDevice(dev) != hipSuccess)
      return false;
  }
  size_t free_b = 0, total_b = 0;
  const bool got_mem = hipMemGetInfo(&free_b, &total_b) == hipSuccess;
  if (had_prev && prev != dev)
    (void)hipSetDevice(prev);
  if (!got_mem)
    return false;
  out->free_bytes = (uint64_t)free_b;
  if (total_b)
    out->total_bytes = (uint64_t)total_b;
  return true;
}

#define GPU_SCAN_MAX 32 /* max visible devices inspected by gpu_auto_devices() */

bool gpu_auto_devices(uint64_t need, int *out, uint32_t cap, uint32_t *n)
{
  if (!out || !n || !cap)
    return false;
  GpuDeviceInfo infos[GPU_SCAN_MAX];
  int order[GPU_SCAN_MAX];
  int n_ok = 0;
  const int ng = gpu_device_count();
  *n = 0;
  for (int d = 0; d < ng && n_ok < GPU_SCAN_MAX; d++)
    if (gpu_device_info(d, &infos[n_ok]))
      order[n_ok] = n_ok, n_ok++;
  if (!n_ok)
    return false;
  for (int i = 0; i < n_ok; i++)
    for (int j = i + 1; j < n_ok; j++)
    {
      const GpuDeviceInfo *a = &infos[order[i]], *b = &infos[order[j]];
      if (b->bw_gbps > a->bw_gbps || (b->bw_gbps == a->bw_gbps && b->id < a->id))
      {
        const int tmp = order[i];
        order[i] = order[j], order[j] = tmp;
      }
    }
  uint64_t got = 0;
  for (int i = 0; i < n_ok && *n < cap; i++)
  {
    const GpuDeviceInfo *inf = &infos[order[i]];
    out[(*n)++] = inf->id;
    got += inf->free_bytes > FIT_HEADROOM ? inf->free_bytes - FIT_HEADROOM : 0;
    if (got >= need)
      break;
  }
  return true;
}

/* a sleeping wait: polled for its first 50 us (a short wait - an LSA window's copy back - woken no later than the
   runtime's blocking sync woke it), then a backoff from 50 us doubling to 250 us (test_sleep_gpu: ~1% of a core on a
   300 ms wait, a wake at most 250 us late) */
#define GPU_WAIT_SPIN_NS 50000L
#define GPU_WAIT_MIN_NS 50000L
#define GPU_WAIT_MAX_NS 250000L

bool gpu_sleep_on_waits(void) { return hipSetDeviceFlags(hipDeviceScheduleBlockingSync) == hipSuccess; }

bool gpu_alive(void) { return hipDeviceSynchronize() == hipSuccess; }

bool gpu_identity(char *out, size_t cap)
{
  if (!out || !cap)
    return false;
  out[0] = '\0';
  int dev = 0;
  if (hipGetDevice(&dev) != hipSuccess)
    return false;
#ifdef __HIP_PLATFORM_AMD__
  hipDeviceProp_t p;
  if (hipGetDeviceProperties(&p, dev) == hipSuccess)
  {
    const int w = snprintf(out, cap, "%s|%s|%llu", p.name, p.gcnArchName, (unsigned long long)p.totalGlobalMem);
    return w > 0 && (size_t)w < cap;
  }
#endif
  size_t free_b = 0, total_b = 0;
  if (hipMemGetInfo(&free_b, &total_b) != hipSuccess)
    return false;
  const int w = snprintf(out, cap, "dev%d|%llu", dev, (unsigned long long)total_b);
  return w > 0 && (size_t)w < cap;
}

void *gpu_event_create(void)
{
  hipEvent_t ev = NULL;
  return hipEventCreateWithFlags(&ev, hipEventDisableTiming) == hipSuccess ? (void *)ev : NULL;
}

void gpu_event_destroy(void *ev)
{
  if (ev)
    hipEventDestroy((hipEvent_t)ev);
}

static hipError_t event_query(void *h) { return hipEventQuery((hipEvent_t)h); }
static hipError_t stream_query(void *h) { return hipStreamQuery((hipStream_t)h); }

/* poll query(h) until it is no longer not-ready: spin, or the first GPU_WAIT_SPIN_NS spun then the backoff */
static bool poll(hipError_t (*query)(void *), void *h, bool spin)
{
  hipError_t e;
  if (spin)
  {
    while ((e = query(h)) == hipErrorNotReady)
    {
#if defined(__x86_64__) || defined(__i386__)
      __builtin_ia32_pause();
#endif
    }
    return e == hipSuccess;
  }
  struct timespec t0, t;
  clock_gettime(CLOCK_MONOTONIC, &t0);
  do
  {
    if ((e = query(h)) != hipErrorNotReady)
      return e == hipSuccess;
    clock_gettime(CLOCK_MONOTONIC, &t);
  } while ((t.tv_sec - t0.tv_sec) * 1000000000L + (t.tv_nsec - t0.tv_nsec) < GPU_WAIT_SPIN_NS);
  long ns = GPU_WAIT_MIN_NS;
  while ((e = query(h)) == hipErrorNotReady)
  {
    struct timespec ts = {0, ns};
    nanosleep(&ts, NULL);
    if (ns < GPU_WAIT_MAX_NS)
      ns = ns * 2 < GPU_WAIT_MAX_NS ? ns * 2 : GPU_WAIT_MAX_NS;
  }
  return e == hipSuccess;
}

bool gpu_event_wait(void *ev, bool spin) { return ev && poll(event_query, ev, spin); }

bool gpu_stream_wait(void *ev, void *stream, bool spin)
{
  if (!ev)
    return gpu_stream_drain(stream);
  if (hipEventRecord((hipEvent_t)ev, (hipStream_t)stream) != hipSuccess)
    return false;
  return gpu_event_wait(ev, spin);
}

/* the stream polled itself - no event recorded (a record per wait measured 2% of osmos1.7b's decode: kept_greedy's
   pick a step) */
bool gpu_stream_drain(void *stream) { return poll(stream_query, stream, false); }
