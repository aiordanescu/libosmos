/* GPU Graph capture & replay compatibility (CUDA Graphs + ROCm HIP Graphs). */
#pragma once
#include <hip/hip_runtime_api.h>

#ifndef OSMOS_HAS_CUDA_GRAPHS
#define OSMOS_HAS_CUDA_GRAPHS 1
#endif

static inline hipError_t osmos_graph_instantiate(hipGraphExec_t *exec, hipGraph_t graph)
{
#ifdef __HIP_PLATFORM_AMD__
  return hipGraphInstantiate(exec, graph, NULL, NULL, 0);
#else
  return hipGraphInstantiate(exec, graph);
#endif
}
