#pragma once
extern "C"
{
#include "osmos/model/gguf.h"
#include "osmos/text/cascade_limits.h"
}
#include <string>

// Single-file Cascade 3 mixed GGUF. All dimensions are in GGUF order.
// Validate the complete schedule before allocating device memory.
constexpr char schedule[] = "MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME";
constexpr int hidden = 2688, vocab = 131072, inner = 4096, groups = 8, state = 128;
constexpr int channels = inner + 2 * groups * state, heads = 64, projection = inner + channels + heads;
constexpr int experts = 128, active = 6, width = 1856, shared_width = 3712;
constexpr int kv = 256, head_dim = 128, taps = 4, eos = 11;
constexpr int mamba_blocks = 23, attention_blocks = 6;
constexpr int limit = CASCADE_MAX_CONTEXT;
constexpr int max_chunk = 512; // prompt rows a forward reads: past it the experts' weights are no longer the cost
void validate(const Gguf *model);
