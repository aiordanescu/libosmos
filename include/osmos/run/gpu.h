#ifndef GPU_H
#define GPU_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

typedef struct GpuDeviceInfo
{
  int id;
  bool integrated;      /* true on unified APU (Strix Halo), false on discrete GPU */
  uint64_t total_bytes; /* total device VRAM */
  uint64_t free_bytes;  /* current free device VRAM */
  double bw_gbps;       /* peak memory bandwidth in GB/s (higher = faster tier) */
  char name[64];
} GpuDeviceInfo;

int gpu_device_count(void);
bool gpu_device_info(int dev, GpuDeviceInfo *out);
/* --devices auto's pick: the GPUs by bandwidth (ties the lower id first), taken until their free VRAM past
   FIT_HEADROOM covers need -> out[0..*n) (at most cap); false when none could be read. One rule for every engine and
   for osmos-serve's KV sizing, so the pool is sized for the GPUs the engine will use */
bool gpu_auto_devices(uint64_t need, int *out, uint32_t cap, uint32_t *n);
bool gpu_sleep_on_waits(void);
bool gpu_alive(void);
bool gpu_identity(char *out, size_t cap);
void *gpu_event_create(void);
void gpu_event_destroy(void *ev);
bool gpu_event_wait(void *ev, bool spin);
bool gpu_stream_wait(void *ev, void *stream, bool spin);
bool gpu_stream_drain(void *stream);

#endif

/*
gpu_sleep_on_waits
  the process's waits for the GPU sleep: the device scheduled blocking-sync, so hipEventSynchronize,
  hipStreamSynchronize and hipDeviceSynchronize put the waiting thread to sleep until the GPU passes them instead of
  spinning a core the GPU shares its package's power with (an event's own blocking-sync flag is not honoured - the
  device's is). call it before the process's first kernel: it takes after an allocation, not after a kernel has run.
  false: the runtime refused.

gpu_alive
  the GPU still usable after a failed call: every stream's work done, the device reporting no error - false after a
  sticky one (a kernel's fault: every later call fails the same way, so the process can only exit). not
  hipGetLastError's, whose last error may be a refused launch the caller has already reported.

gpu_event_wait / gpu_stream_wait / gpu_stream_drain
  wait for a recorded event (gpu_stream_wait: record ev on stream first), or for every earlier command of a stream
  (gpu_stream_drain: hipStreamQuery polled, no event recorded - hipStreamSynchronize's wait). spin: busy-poll (short
  decode waits). !spin: poll for 50 us, then with a bounded nanosleep backoff (~1-3% of a core) - never
  the runtime's blocking sync, whose KFD wait can lose its wakeup with other HIP processes on the GPU and sleep on
  past an idle queue for minutes. the engine's every stream and event wait is one of these; hipDeviceSynchronize
  (no event to poll) is left to a failed step's drain, profiling and load-time work.
*/
