# libosmos: design

a runtime for one machine, the AMD Ryzen AI Halo (Ryzen AI MAX+ 395, Radeon 8060S, 128 GB unified memory), built
first for DeepSeek-V4.1-Flash-1017. status: **design** (AGENTS.md workflow step 1). nothing here is implemented.

every number below is measured on this box (`blade`) on 2026-10-28 unless it says otherwise. a claim without a number
is marked **unmeasured**.

## the bar

milestone 1 is done when, on this Halo:

- one command serves DeepSeek-V4.1-Flash-1017 (the GSQ-RCO IQ2_XXS GGUF, `~/models/ds1017`) on the OpenAI API
  (`/v1/chat/completions`, streaming, tools), the way rig already launches models (`~/.rig/models.json`: `command`,
  `port`, `places`);
- libevt schedules prompt reading against decode;
- it **beats Maya on the same box**, measured with Maya's own harness: `tools/ds4/agent_bench.py` (#557/#587), its
  seeded agent workload (4 agents x 8 turns, seed 1). the `--trace` replay of a rig `.served` log is a second check
  when one is on this box, not part of the bar: on #587 the seeded workload moved p95 first token 2.2x and the trace
  was a tie (most real turns fit in one piece) - they answer different questions. **the reference is Maya v1.1.36 + #643 + #587**, which is what Maya will
  be by the time this ships, not v1.1.35.
- token for token the same greedy answers as the reference where the arithmetic is the same, and perplexity within
  the reference's run-to-run spread where it is not (the #356 / #643 protocol).

## the claim this is for

the Halo (one APU, **$4,000**, against **~$15,000** for the operator's 3-GPU workstation - 27% of its price) running a ~140 GB-weight model for local agents,
with no CUDA - open drivers, ROCm, one binary - and a scheduler derived from first principles (libevt). the 3-GPU
box is ~3x this one on raw decode and prompt speed, so the claim is not raw speed. what it can honestly be, each
measured:

- **agent latency**: first token and turn done on `agent_bench`, where scheduling moves the number most.
- **per dollar**: agent turns an hour per dollar of hardware (prices: the operator's, $4,000 and ~$15,000).
  a first estimate, **provisional**: the workstation's 190.5 s wall on agent_bench 4x8 (#587, another build and day)
  against this box's 514.8 s is 2.7x the speed at 3.75x the price, so ~1.4x the agent work per dollar here, before
  any of this runtime. the claim needs both boxes on the same harness, seed and build, power measured on both.
- **per watt**: agent turns per Wh, package power (`tools/power.py`) and a wall meter. the workstation: ~700-800 W
  at the wall under heavy inference (the operator's estimate, not a log), so its 190.5 s agent_bench run is ~40 Wh at
  ~750 W; this box's: the powered bar run, **unmeasured** so far.
- **fit**: the model on one 128 GB APU, where a single consumer NVIDIA card cannot hold it.

### against the DGX Spark (the same class: unified memory, ~128 GB)

maya's docs measure the Spark (GB10, 121 GB) on **GLM-5.3** only - no DeepSeek number exists there. GLM to GLM,
`./maya.sh --bench`, different quants (Spark: Maya-S 96.5 GB; this box: unsloth UD-IQ2_XXS 101 GB):

| | DGX Spark (`docs/DGX_SPARK.md`) | this Halo (2026-10-28) |
| --- | ---: | ---: |
| decode, DFlash2 | 21.1 tok/s | **29.8** (+41%) |
| prompt, 2K / 8K tokens | **597-614 / 730-732** | 294-326 / 306-332 |
| price (the operator's) | $7,000 | $4,000 (57%) |
| memory bandwidth (rated) | 273 GB/s | 256 GB/s |
| dense FP16 / int8 compute | ~125-250 TOPS (**an estimate** from NVIDIA's 1 PFLOP sparse FP4) | ~59 |

decode wins with less bandwidth; the prompt trails about as far as the compute does. the prompt is the gap this
runtime's kernels go after first (GLM's experts at ~40% of int8 peak; the attention's kernels barely measured).

### it carries its own tuning

this box's numbers came from tuning most owners will never do: `ttm`'s pages_limit, the platform profile, hipBLASLt
tables retuned for the installed build (the shipped one was rejected for every shape), the grid sizes, the SSD's link,
a bad core taken offline. so the binary carries what it can: it measures its own GEMM picks on the first start, sizes
memory from what the machine reports (a 128 GB or a bigger unit, the same binary), and for what it cannot change -
the `ttm` limit, `RLIMIT_MEMLOCK`, the platform profile - it says so at start, with the measured cost and the exact
command. one command means the tuned numbers by default.

## the facts the design rests on

### the machine

| | measured | source |
| --- | --- | --- |
| GPU memory (GTT) | 107.6 GiB, set by `ttm pages_limit=28212259`; the operator keeps ~16-20 GB for the desktop and docker | `/etc/modprobe.d/ttm.conf` |
| RAM seen by Linux | 125 GB | `free -g` |
| GPU memory bandwidth, decode | ~200-215 GB/s effective (DeepSeek decode reads ~7.5 GB a token) | maya-ds4 decode, this session |
| SSD | Micron 4600 (Gen5), **linked at Gen4 x4**: 6.7 GB/s direct 16 MiB reads, 4.9 at 1 MiB, 3.3 at 128 KiB | `dd iflag=direct` |
| CPU | 16 cores / 32 threads, **core 1 offline** (corrected MCE errors at idle; under investigation) | `strix-perf.service` |
| NPU | XDNA 2, `amdxdna` loaded, `/dev/accel/accel0`, XRT 2.21.75; **unusable as the user**: `RLIMIT_MEMLOCK` is 8 MB, XRT maps 64 MB | `xrt-smi examine` |

### the model on this box

- 15,744 routed experts, 11,705 resident in GPU memory (104.6 GB), 4,039 (35.1 GB) read in place from the GGUF files.
  the model is ~140 GB of experts against 125 GB of RAM: **the non-resident experts cannot all stay in the page cache.**
- expert formats: gate/up IQ1_M (16 layers), IQ2_XXS (17), IQ2_XS (7); down IQ1_M (28), IQ2_XXS (8), IQ2_XS (4).
- a ~9.5K-token prompt reads **~29 GB from the SSD** (the 1.7% of rows routed to non-resident experts), at ~1.4 GB/s:
  paced by the GPU, not the SSD (readers 8 -> 32, ring 400 -> 1600 MB, read-ahead 2 -> 16 GB: no change).

### maya on this box (the reference's current numbers)

| | v1.1.35 / .36 | + #643 (fused int8 experts) |
| --- | --- | --- |
| prompt, 2K tokens (`--bench`) | 234 tok/s | 257 |
| prompt, 8K tokens | 430 | 468 |
| prompt, ~9.5K tokens (server) | 454 | 495 |
| decode (`--bench`, greedy, DSpark) | 25.5-27.9 tok/s | unchanged |
| decode, DSpark vs none (speed calibration) | 22.3 vs 19.6 tok/s | |

a ~9.5K-token prompt's GPU time (`DS4_PROF`, + #643): attention 9.7 s (sparse attention 3.0, output projections 3.1,
q 1.2, Engram + mixing 1.8, indexer 0.9), routing + shared expert 1.7 s, experts 7.4 s. the dense GEMMs are already
on hipBLASLt picks measured on this box (`lt-picks.txt`).

### the bar, measured (maya v1.1.36 + #643 + #587, `~/maya-bar`, branch `bar-643-587`)

`tools/ds4/agent_bench.py --pack ~/models/ds1017/maya-ds4 --exe build-hip/maya-ds4 --config
~/project-maya/maya-ds4-hip.json --agents 4 --turns 8 --seed 1` (`--parallel 4`, DSpark loaded, 131072 context):
new tokens a turn 150-18,693 (median 868), 98,757 in all.

| run | first token mean / p50 / p95 / max (s) | turn done mean / p50 / p95 / max (s) | wall (s) |
| --- | ---: | ---: | ---: |
| 1 | 13.02 / 5.80 / 40.25 / 71.57 | 60.37 / 53.32 / 102.60 / 152.57 | 514.8 |
| 2 | 12.84 / 5.75 / 37.43 / 71.96 | 60.11 / 52.40 / 102.96 / 153.75 | 512.7 |

32 of 32 turns answered, 28 of 28 later turns continued their conversation in place, both runs. **the spread**:
wall 0.4%, first token mean 1.4%, p95 7%, turn done mean 0.4% - a p95 claim must clear ~7%. for scale, #587's 3-GPU split measured 5.23 / 2.37 / 13.5 first token and 190.5 s wall on the same
workload.

## the model

the full inventory, with maya's file:line for every part: `.research/ds4-forward-inventory.md`. in short:

- **43 layers**: 40 of the trunk, 3 of DSpark (`mtp.0..2`). a token's residual is 4 hyper-connection streams of 5120
  (Sinkhorn-mixed, the pre-mix lagged a sublayer). attention is sparse: a 128-row window of FP8 rows plus up to 512
  compressed FP4 rows picked by an indexer, compressed KV and index keys computed on 4 source layers (2, 8, 14, 20)
  and shared by the layers after them. 384 routed experts top-6 + a shared one. Engram n-gram tables on layers 1 and
  14. DSpark drafts 4 tokens a round from the last three layers' states.
- **the quant mix**: routed experts IQ1_M / IQ2_XXS / IQ2_XS; dense Q5_K / Q6_K / Q8_0; router, indexer and
  compressors BF16 (the router held in F32); Engram IQ4_NL; DSpark's experts MXFP4.
- **numerics that carry the answers**: FP8 E4M3 and FP4 (E4M3/16, UE8M0/32) roundings exact on their grids, the
  router in F32 with one summation order, top-k ties to the lowest index. maya emulates them bit for bit on HIP.
- **a conversation's state** is ~2.9 MB fixed + **~0.92 KB a token** (30 MB at 32K, 0.96 GB at 1M) - small beside
  the weights, so many conversations fit (#356's slots save exactly this).
- **the memory picture**: ~139 GB of trunk + DSpark weights (132 GB experts) and **110.6 GB of Engram tables**,
  against 107.6 GiB of GPU memory and 125 GB of RAM. Engram is 48 random 144 B rows a token (~48 IOPS, ~200 KB of
  4 KiB pages from the SSD); a prompt multiplies that by its length (28K tokens = 1.36M rows). maya streams it the
  same way, so it costs both sides of the bar alike. it is a lookup, not compute: the prompt profile above bounds it -
  "Engram + mixing + projections" 1.8 s of a ~9.5K-token prompt's ~21 s, mixing and projections included; in decode
  ~1,350 random reads a second at 28 tok/s, and `engram.wkv` ~220 MB a token (the inventory's estimate) of ~7.5 GB. the
  one case to watch: long cold prompts (maya's source: 13-17 s for a 28K-token prompt's 1.36M rows, on Windows).
- **the size**: maya's math for this model is ~3,300 of `ds4_model.cu`'s 18,463 lines; the rest is multi-GPU (~4,000),
  expert tiering and streaming for many machines (~5,500), serving, calibration, vision and setup. the reader's
  estimate for one APU: ~3-4K lines of host code, ~4-5K of kernels (**an estimate**, to be replaced by the count).
- **the oracle exists**: maya's `--ppl`, `--dump-logits`, per-layer dumps (`DS4_DUMP_H/R/Y`), `tools/ds4/ref_gguf.py`
  (a GGUF reference sharing no engine code; whether it decodes IQ1_M / IQ2_XS / Q5_K / Q6_K / IQ4_NL is unverified)
  and `compare.py` (cosine, KL, top-1 by layer).

## the memory: one pool, read in place (spike, 2026-10-28)

**superseded 2026-10-29** (below, "the memory, revised"): registered file pages stall a long prompt for minutes under
the page cache's pressure. the measurements here stand; the design they led to does not.

`spikes/inplace_read/inplace_read.hip`, raw output in `.research/spike-inplace_read.txt`. a streaming kernel sums 2-24
GiB of a ds1017 GGUF shard; every GPU sum is checked against the CPU's.

| where the bytes are | GPU read |
| --- | ---: |
| A device memory (hipMalloc) | 239.7 GB/s |
| B pinned host memory (hipHostMalloc) | 238.2 GB/s |
| C the GGUF's own pages, mmap + `hipHostRegister` (read-only, mapped), in the page cache | 237.5 GB/s |
| C cold (evicted before mapping), 2 GiB: register 0.48 s (4.5 GB/s from the SSD), then | 226.5 -> 239.5 GB/s |
| C cold, 24 GiB: register 4.17 s (**6.2 GB/s**, the SSD's 6.7 GB/s direct-read ceiling), then | 235.9 -> 236.6 GB/s |
| D the mapping as plain pageable memory | not supported (the device reports no pageable access) |

and, held 4 GiB of device memory and 12 GiB registered: the driver's `mem_info_gtt_used` reads **4.17 GiB** - a
registration does not count against `ttm`'s pages_limit. `RLIMIT_MEMLOCK` (8 MB) did not refuse it either.

what it means for the design:

- **the GPU reads the model's files where they lie, at its own memory's speed.** no staging copy, no ring: maya's
  flow copies the non-resident experts through a ring at ~1.4 GB/s (GPU-paced); here they can be registered and read
  in place.
- **a cold registration is a read at the SSD's speed** (6.2 of 6.7 GB/s, one call): the planner's only I/O.
- **the limit is RAM, not GTT.** registered pages are pinned RAM outside `ttm`'s 107.6 GiB, so the budget is physical
  RAM (~116 GiB) less the operator's reserve (~16-20 GB for the desktop and docker), whatever mix of allocations and
  registrations fills it. the planner budgets RAM; GTT is one of its terms.
- **the overflow rotates.** ds1017's ~140 GB of weights exceed RAM, so a set of registered regions turns over: pinned
  where the router needs them, unpinned behind - the read ahead of the GPU at the SSD's speed.

at an expert's size (`spikes/inplace_read/regs.hip`, `.research/spike-regs.txt`; 3 MiB regions, one expert slice, of a
36.7 GiB shard):

| | measured |
| --- | --- |
| register, cold, one at a time (400 calls) | p50 2.19 ms, p95 3.02 ms, max 159 ms - **1.25 GB/s** (the pages read one by one) |
| register, warm (in the page cache) | **0.029 ms** |
| unregister | ~0 ms (p95 0.003) |
| two registrations sharing a 4 KiB page | **refused** ("part or all of the requested memory range is already mapped") |
| held at once | 4,000 of 4,000 (11.7 GiB), the GPU's sum ok, all released in ~0 s |

- **the I/O and the pinning are separate steps.** a cold registration is a read at queue depth 1 (1.25 GB/s); a warm
  one is 29 us. so the planner reads ahead into the page cache with many reads in flight (6.2 GB/s measured above)
  and pins once the pages are there.
- **registrations cannot share a page**, and an expert's slice is not page-aligned (an IQ2_XXS gate is 3,041,280 B),
  so neighbouring experts share a boundary page. the planner registers merged, page-aligned runs of experts; an expert
  leaving a run unregisters it and registers the rest again (warm: ~0.03 ms a piece).
- **the count is no constraint** at this model's scale (4,000 held).
- **under load, an unregister drains the GPU** (2026-10-29, measured: 64 unregisters with a 34 ms kernel in flight
  took 34.9 ms, the first waiting the kernel out): hipHostUnregister syncs every stream before HSA's unlock, so each
  of a layer's unpins stalled the forward. hip_pinner calls HSA's `hsa_amd_memory_lock_to_pool` / `hsa_amd_memory_unlock`
  itself - what hipHostRegister / hipHostUnregister are made of - and the unlock returns at once; the GPU reads a
  lock's pages at the same 241 GB/s, the device's pointer the host's. the pool is the CPU's coarse-grained one: a
  plain `hsa_amd_memory_lock` maps fine-grained pages, which stream at the same speed but made a decode step 4%
  slower (75.0 -> 78.0 ms). the pool's contract carries the safety: a unit
  is unpinned only with no hold on it, and the forward releases one only once the stream is past it.
- **the overflow is a cycle, and least recently used is its worst case.** a prompt's step touches ~277 of a layer's
  384 experts, ~115 GB a step against a 72 GB budget, in layer order every step: least recently released unpinned
  exactly the experts wanted soonest - **0 hits** on a warm real-text pass. `pool_release` takes the caller's "wanted
  again at" (the forward's: the layer's next visit) and room goes to the unit wanted furthest ahead - Belady's
  choice for a cycle: **62% hits**, and a 4096-token prompt's pins 1.6 s -> 0.18 s a pass, 271 -> 290 tok/s warm
  (2048 a step). the GPU is then the bound: the host waits on it for all but ~0.2 s of a 14.3 s pass.
- **still unmeasured**: a pinned set near the RAM ceiling (the desktop's behaviour); the page cache's eviction of
  unpinned file pages under the GPU's allocations.

## the fetcher (spike, 2026-10-28)

`spikes/fetch/fetch.c`, `.research/spike-fetch.txt`: 600 cold 3 MiB ranges spread over a 36.7 GiB shard, the file
evicted first, one process a run.

| | throughput | a range p50 / p95 |
| --- | ---: | --- |
| pread, 1 worker | 3.05 GB/s | 1.0 / 1.3 ms |
| **pread, 4 workers** | **6.85 GB/s** | 1.8 / 2.4 ms |
| pread, 8 / 16 / 32 | 6.98 / 7.02 / 6.95 | 3.5 / 6.9 / 13.7 ms p50 (queueing) |
| MADV_POPULATE_READ, 1-32 workers | <= 1.85 GB/s | the fault path does not scale on one file |
| posix_fadvise WILLNEED | 6.33 GB/s | ~280 ms each: no end is reported, only polling finds them |

so the Fetcher is **4 workers that pread** (`src/mem/fetchq.c`): the SSD's ceiling at 4, more only queue. the read
copies into a 1 MiB scratch a worker, thrown away (~7 GB/s of memory traffic beside the GPU's ~240). (since
2026-10-29 it reads straight into the GPU memory a unit was given: "the memory, revised".)

measured through the whole path (`tests/gpu/test_pool_gpu.hip`): ds1017 blk.3's 384 experts (2.97 GB) evicted, all
asked at once, read by fetchq and pinned by the pool through hip_pinner in **420 ms = 7.08 GB/s**, no read failed,
the GPU's sums the CPU's. (maya's ~1.4 GB/s on a prompt is paced by its GPU work, not its reads: not the same
measurement.)

## the memory, revised: copies in GPU memory (measured, 2026-10-29)

a long prompt stalled: at 8,192 tokens (`max_ctx` 16,384, a 72 GB budget) a 2,048-token step took **279 s**, the KFD's
`evicted_ms` jumping by 79 s and then 187 s, the page cache full (117 GB, 0 free), even a logger thread stalled 20-36 s
at a time. the mechanism: registered pages (`hsa_amd_memory_lock*`, `hipHostRegister`; on this kernel SVM ranges,
`svm_range_set_attr` in the stacks) are not pinned. reclaim takes them - the GPU's reads mark nothing accessed in the
CPU's tables, so they look idle - each take evicts every queue of the process, and the restore must fault every
registered page back in while reclaim keeps taking them. no `mlock` here: the operator keeps `RLIMIT_MEMLOCK` (8 MB)
and system settings as they are.

| test (scratch `evict3.hip`, `cat` of the Engram file the pressure) | evicted_ms | worst pass |
| --- | ---: | ---: |
| 48 GiB HSA-locked in place, a GPU sum over and over, 60 s | 1,376 | 0.83 s |
| 48 GiB copied to hipMalloc (GTT), the same | 4,024 | 2.13 s |

so short evictions happen with any GPU memory under pressure (the runtime's own registered buffers, likely); the
minutes-long restore is the registrations' alone - GTT has nothing to fault back. nothing big is registered now:

- **the resident set** (`resident.h`): every tensor but the routed experts, then experts while the budget lasts, an
  equal share of each layer's (expert 0 of every layer, then 1, ..). copies in GPU memory (`hip_slots.h`: HSA's GPU
  pool, the CPU allowed to write), read once by fetchq's workers straight in, in 1 GiB arenas (few buffers for the
  driver to keep), their file pages then dropped (`POSIX_FADV_DONTNEED`): RAM holds them once. cold, 6.56 GB/s.
- **the pool streams the rest** (`pool.h`): copies too, read straight into memory of their own (reused when its size
  is the next unit's), its room two layers' streamed experts; furthest-ahead as before. a prefill's step prefetches
  the next layer's streamed experts while this one runs (`pool_want`: room only from units wanted later), when the
  step's picks are at least a layer's experts.

the building blocks (scratch `gtt.hip`, `coh.hip`): HSA allocate 0.18 ms, free 0.11 ms without waiting for the GPU
(hipFree waits: 64 took 24 ms with a kernel in flight); pread from the page cache into GPU memory 10 GB/s on 1 thread,
25 GB/s on 4; the GPU reads it at 221-239 GB/s; a buffer the GPU had cached, rewritten by the CPU between kernels,
read stale 0 times in 4,800 (64 KiB to 16 MiB, memcpy and pread).

what each step bought (4,096 real-text tokens, 2,048 a step, the warm pass; 51156cd in place: **335 tok/s**):

| design | budget | tok/s |
| --- | ---: | ---: |
| every expert a copy, furthest-ahead over all of them | 72 / 85 GB | 160 / 192 |
| resident set + the rest registered while held | 72 / 85 GB | hangs (the same restore, on a few GB) |
| resident set + the rest streamed by copy | 72 / 85 GB | 172 / 136 |
| .. + the next layer's prefetch | 60 / 72 GB | 211 / 197 |
| .. + Engram's rows read at once (below) | 72 / 90 GB | **241 / 243** |

and 8,192 tokens (`max_ctx` 16,384, 90 GB): **241 tok/s**, every step 8.0-9.0 s - where in place never finished.
(a 100 GB budget does not fit: GTT's 107.6 GiB less the KV and the step's buffers.)

the bound now is the SSD: the streamed experts (~49 GB at a 90 GB budget) are read every step at ~5-8 GB/s. the page
cache cannot help - the step reads them in a fixed cycle bigger than it, and least recently used gets ~0 hits on a
cycle - and copies cap RAM for experts at GTT's 107.6 GiB, where in place the page cache held ~117 GB. so a short
prompt is slower than in place (241 vs 335): the price of not stalling. the lever is the tokens a step: the streamed
bytes are the same for 2,048 tokens or 8,192 (a step picks nearly all of a layer's experts), so a layer run for 8,192
tokens at once (maya's chunk) reads them a quarter as often a token.

## a layer for 8,192 tokens (measured, 2026-10-29)

a batch past MM_MAX_TOKENS runs as sub-batches of 2,048 (`FORWARD_SUBS` 4: maya's 8,192-token chunk), each layer
for every one of them before the next layer. a sub-batch carries its own state from layer to layer - its streams,
the next layer's pre, its positions, the indexer's selected rows, the decoder skip's rows, a pinned block, its Engram
rows (`Sub`, swapped into the Forward to run a layer) - and everything else is the layer's scratch, shared. each
layer's KV sees the sub-batches in the order the steps would give them, so the bits are a step a sub-batch's
(`test_batch_gpu`: 2 sequences of 1,500 interleaved in one batch of 3,000, each alone in steps of 512, with and without
the decoder skip). the experts a layer streams are held for all its sub-batches: read once for 8,192 tokens, not 4
times.

8,192 real-text tokens (`max_ctx` 16,384, an 88 GB budget, the warm pass), the same binary, interleaved runs:

| a batch | tok/s |
| --- | ---: |
| 2,048 tokens (4 steps) | 252, 246 |
| **8,192 tokens (one batch, 4 sub-batches)** | **306, 303** |

the reads fall from ~5-8 GB/s (the SSD's ceiling, the bound) to ~2 GB/s: the GPU is the bound again, its attention
growing with the context (a 2,048-token step's ~6 s at the prompt's start, ~8-10 s at 8K). runs of one binary vary by
up to ~40% from process to process (one 8,192 run gave 219, the next 313): only interleaved runs are compared.

## the GPU's time at 8,192 tokens, and the BF16 matrices (measured, 2026-10-30)

- a pass's kernels (`rocprofv3 --kernel-trace`, `promptl 8192 8192 2`, the second pass): the GPU busy 24.9 s of ~26,
  so the step is the kernels'. maya 1.1.41's `DS4_PROF` on the same prompt: 16.6 s. by stage, ours / maya's: routed
  experts 7.7 / ~5.0 s (its 6.75 less 1.7 of SSD waits); elementwise (hyper-connections, rope, x16, fp8) 4.5 / ~1.3;
  q, shared expert, router 4.7 / 2.5; sparse attention 4.6 / 2.7; indexer 1.6 / 0.8; output projections 1.8 / 2.7.
- the BF16 matrices (router, indexer, compressors) had no mm and went through mv in chunks of 8 tokens: every 8
  tokens read W again, every row x again - the router alone 15.2 ms a call at 8,192 tokens. mv_strided past
  MV_MAX_TOKENS now runs tiles of 4 rows a wave and 8 tokens a block, x shared through LDS: each lane's chunks in the
  same order, the same tree, so every token's bits are those it takes alone (test_mv_gpu: 77 tokens at once against
  each alone, every shape; reversing the tree fails it). the router 15.2 -> 5.5 ms (R 1-8, NW 4-32 tried: R 3 NW 12
  5.1, 16+ tokens 6.3-16); 8,192 tokens ~310 -> ~312 tok/s (re-measured; see the round-robin below).
- the elementwise kernels are bound by memory, and rope by its pattern: a head's last 64 of 512 values, 256 B of
  every 2 KB - 2.45 ms for q's 2,048 tokens with no trig at all, 0.10 ms for the same bytes side by side (scratch
  `ropeb.hip`; a thread computing an angle once for 2-64 heads was slower, 2.8-3.8 ms). so the attention's output
  no longer takes ops_rope, ops_fp8_round and mm_x16 apart: mm_x16_attn reads it once - a wave an FP8 block, a
  pair's lanes trading values for the rotation - and writes the f16 (test_mm_gpu: the bits of the three calls on
  37 tokens x 32,768; a flipped rotation fails it). hc_post a thread a (token, d), the hc streams read once for
  its 4 outputs, each sum in its order. 8,192 tokens: rope 0.82 -> 0.42 s (q's, kv's, the indexer's left),
  fp8 + x16 1.04 -> 0.31 + 0.39 (the fused), hc_post 0.97 -> 0.56; the GPU busy 24.9 -> 23.2 s, ~312 -> ~328 tok/s.
- sparse attention's two products (scratch `sab.hip` / `sav.hip`, 2,048 tokens x 640 keys): the 4 x 4 a thread
  read 2 B of LDS a fma, the bound of LDS's bandwidth, though every fma was already dual-issued; q's traffic was
  not it (every block on one token's q: 10.85 -> 10.57 ms). larger register tiles, each thread's row pointers once
  (the selection's index was read again every stage) and the next stage's loads issued before this one's sums:
  scores 16 heads x 8 keys a thread, 64 x 128 a block, 13.0 -> 8.9 ms; values 8 x 16 of 64 x 256, 13.9 -> 9.8
  (the keys still 16 a stage: the padding past n where it was). the same bits (the scratch benches against the old
  kernels; test_attn_gpu, new: 640 keys against a double attention, each token alone and among 24, and a tile's
  stores skipped fails it). 8,192 tokens: scores 1.96 -> 1.24 s, values 2.00 -> 1.44; ~328 -> ~348 tok/s.
- the indexer's scores were a wave a row, a lane a head, each lane reading the row's 128 values one broadcast load
  at a time: 47 ms for 2,048 tokens x ~4,096 rows (~0.6 T multiply-adds a second). a run's tokens share their
  keys, so it is a product: tiles of 2 tokens x 32 head slots by 64 rows, 8 x 4 a thread, d 16 a stage, then relu
  * w and the heads summed as the 32-lane tree sums them - 10.1 ms (scratch `ixb.hip`: 1-4 tokens, 64-128 rows,
  4-16 x 4-8 all 10-12 ms but 16 x 8's 38). the same bits: test_attn_gpu replays the order on the host in F32 (a
  multiply then an add, -ffp-contract=off), every score bit for bit, ~3,000 rows, 32 and 24 heads; a row tile's
  stores skipped fails it, and so does summing the heads in a line instead of the tree - which the model's
  fingerprint does not see (its 32 positions: every row selected, the scores' order unread). 8,192 tokens ~348 ->
  ~370 tok/s.
- a layer's experts once for its every sub-batch: each sub-batch up to the FFN's input (its rows one after another
  in a step-wide xf), the router, the shared expert and the routed ones for them all, then each sub-batch's end of
  the layer (a sub-batch's attention reads the earlier ones' keys of the layer, which the experts do not touch). an
  expert's 6 of 384 picks of 2,048 tokens are ~32 tokens, a slab's IQ decode serving 2 tiles; of 8,192, ~128 and 8
  (scratch `exg.hip`, blk.3's IQ1_M experts through mm_group: 1.14 us a token-expert at 32, 0.69 at 128; the down
  1.23 / 0.74). an expert past MM_MAX_TOKENS of its tokens runs in parts; fwd_mat a chunk of MM_MAX_TOKENS at a
  time. the cost: the experts' scratch for 8,192 tokens, ~3 GB more GPU memory. Engram's pinned stage is now a
  sub-batch's own: with no wait between the sub-batches' first halves, the next one's rows were read into it while
  the last one's copy was still queued - test_batch_gpu's 2 x 1,500 tokens caught it (rows differing), now bit for
  bit again. 8,192 tokens ~370 -> ~409 tok/s.
- **the round-robin** (each of the day's commits built clean, 2 rounds, the second pass of each run; the first
  A/Bs of this list compared against a baseline that `make lib` - a directory, always up to date - had not rebuilt,
  so their "before" was the day's start, not the commit before): 96945ea 310, a9eca19 312, 88fef1d 328, 955db80
  348, b1065b0 370, the experts at once 409 tok/s. the commits' messages for 955db80 and b1065b0 state the gain
  since the day's start as the commit's own. a baseline is built by its library files (`make lib/libosmos.a
  lib/libosmos_hip.a`), never `make lib`.
- the matmuls after it (scratch `mmd.hip`, `exg.hip`; 2,048 tokens): the dense ones 26-32 TFLOP/s but q_b's 19.6
  (K 1,280 under 8 waves' split, 2,048 row tiles each re-reading the x16, 10.7 GB at ~1.2 TB/s); the IQ experts at
  128 tokens 34 TFLOP/s, and not bound by their x16 (every expert on one x: 33.7 -> 32.3 ms). tried and given up:
  16 column tiles a block for Q5_K (the decode amortized twice as far) - the 16 accumulators spill: 3-4x slower,
  and the epilogue's unroll dropped to build it took Q6_K's out_b 5.4 -> 11.5 ms; the waves' 8 outputs a tile
  summed by 8 waves, not wave 0 alone (the same bits) - q_b 8.77 -> 8.33 ms but out_b 5.41 -> 5.72 and the experts
  33.7 -> 36.3: a loss. what is left in them wants another shape of kernel, not a knob.

## the decode's experts: resident by the router's picks (measured, 2026-10-30)

a decode token on the whole model (40 layers: the GGUF's 43 compress ratios include the 3 a drafter adds), budget
88 GB, a 512-token prompt then 64 greedy tokens (scratch `decl.hip`): p50 172-231 ms, ~630 MB read from the files a
token - its ~30% of 240 picks (40 layers x 6) the resident set did not hold, read at the SSD's and the page cache's
speed, a layer at a time behind its router. the resident experts were the lowest ids of each layer, which hold their
share of the picks and no more. the router's picks are skewed (scratch `routes.hip`: an 8,192-token calibration
text's counts against another 4,096 tokens' picks; the most-picked against the lowest ids, at each share of a
layer's experts resident: 50% 69.0 / 51.5% of the picks, 69% 84.3 / 70.2, 75% 88.5 / 75.3, 90% 96.1 / 90.7; the
evaluation text's own most-picked would hold 98-100% - a text uses far fewer experts than all text does).

so the forward counts each expert's picks (forward_picks), and forward_create_ranked takes such counts: each layer's
experts resident in their order, a rank at a time across the layers. which are resident changes no bit
(test_model_gpu: the least-picked first, the logits bit for bit; and the counts are every run's every pick). a
profile of 16,384 tokens of the real-text corpus from its start, decode on text from token 60,000 (2 rounds
alternating): by id p50 230.7 / 172.5 ms, ~630 MB a token; ranked **p50 91.6 / 90.9 ms, 64 MB a token**. the
profile is the caller's to keep (a file beside the model); forward_create stays by id. not done: following the text
as it goes (a set that adapts holds more than any fixed one) - next.

and then the set follows the text (hip_adapt.c). each expert's heat is its picks, halved every FWD_HEAT_HALF_LIFE
steps; when a layer's experts are queued, its hottest streamed one (held in the pool: its bytes already in GPU
memory) takes the place of its coldest resident one not picked in the step, if twice as hot - a device-to-device
copy on the stream behind the layer's kernels, FWD_SWAPS_A_LAYER a layer a step. a first try read the swapped-in
expert from the files at the step's end, two a step: p50 95 -> 88 ms, its reads the cost. the copy in GPU memory:
decode on held-out text after the 16K profile (128 steps, 2 rounds; all within noise of one another): off p50
94.3 / 91.0 ms, ~70 MB read a step; half-lives 8 / 32 / 128, margins 1.25 / 2, 2 or 6 a layer: p50 83.6 - 87.9 ms,
23 - 31 MB a step - the fixed constants half-life 128, margin 2, 2 a layer (its runs the steadiest: max 156 / 120
ms). what is left is first picks: a new text keeps reaching experts the set has not seen (~3 a token, ~30 MB),
read behind their router a layer at a time; 20 layers all resident decode at 35.9 ms a token, so ~72 ms is the
floor of 40. the KFD's evictions (0 - 900 ms in 128 steps, with the swaps or without) are most of the rest of the
spread. the model test's second run on text the set has seen: p50 157 -> 71.7 ms. 8,192-token prompts unchanged
(~410 tok/s warm). which experts are resident changes no bit (test_model_gpu: 1,983 swaps in its last forward,
the logits bit for bit).

the swaps found a latent fault: a read begun ahead (pool_want) lands in the forward's inbox, and the inbox was
handed to the pool only while the forward waited on an expert of its own - so reads never waited on stayed READING,
and a reading unit's memory cannot be made room of. with the set following the text the waits all but stop:
test_batch_gpu's 4,600 tokens in steps of 512 ran out of room (438 units reading, none pinned). every layer's
routing now hands the finished reads over first (fwd_drain, no wait); the skip's 4,600 tokens 454 -> 517 tok/s
with it. the final build: decode p50 87.9 / 85.7 ms (its means 98.6 / 86.9: the first run's evictions 1.2 s),
~28 MB read a step; 8,192 tokens 417 / 418 tok/s warm.

the decode's last costs, tried (128 steps on held-out text, 3 rounds alternating each):
- the KFD's evictions, as page-cache pressure: each streamed read's pages dropped after it (POSIX_FADV_DONTNEED in
  the fetcher) - the evictions 444 / 388 / 52 ms -> 0 / 0 / 216, the page cache 14-18 GB -> 1-4, but p50 87.2-87.9
  -> 89.7-90.9 ms (an expert read twice no longer from the cache) and the means the same. not taken; the evictions'
  cause is not only the page cache.
- a miss's latency: a worker read a unit's 3 parts in turn (a cold 3 MiB part p50 1.8 ms: ~5 ms an expert, the
  layer waiting on it). a unit's parts a 1 MiB chunk a job, many workers on one unit: decode p50 85-87 -> 82-84 ms,
  but the load 16 -> 22 s and a 512-token prompt 7.0-7.4 -> 9.6-10.1 s (many units' chunks side by side defeat the
  file's readahead). so chunks only when the queue is idle (fewer jobs than workers: a lone unit, a decode's
  miss), each part one job otherwise: decode p50 83.9-86.5 -> 80.7-84.1 ms, means 87.7-95.3 -> 82.1-87.3, the load
  (15.4-15.9 s), the prompt and 8,192 tokens (warm 406-411 / 402-406 tok/s) unchanged.

the decode's floor (20 layers all resident, 35.4 ms a token, `rocprofv3` over 32 of its steps): the GPU busy 33.8 ms
of it, ~4.1 GB of weights read (the layers' ~130 MB and their 6 experts' ~54 MB each, the head's 455 MB) - ~120
GB/s, where the matvec reads ~190-210 (test_mv_gpu). the matmuls are most of it: the dense mm (Q5_K 7.4 ms, Q6_K 3.3,
Q8_0 2.4, wo_a's groups 3.6) and the experts' groups (10.4 ms), at one token: the WMMA kernel's (test_mm_gpu: an IQ
expert's slice 62 GB/s by mm, 111 by mv; q_b 161 / 192). the decode takes mm for its one token so that a token's
bits are the same alone or in a prompt's batch - the matvec's F32 sums are not WMMA's. could a matvec emulate WMMA's
sums? scratch `wmma.hip`: v_wmma_f32_16x16x16_f16 on random tiles (exponents +-6, C +-10) against the exact sum of
its 16 products and C: 37% of the outputs that sum rounded (to nearest or to zero), the rest up to ~2,000 ulps from
it (149 distinct offsets) - not an F32 order of any kind (in sequence, a tree, exact pairs, 4s or 8s: 30-40% each):
a narrower accumulator of its own. emulating it bit for bit is a research project; the floor's lever is mm's own
speed at one token (the same WMMAs in each output's order: a kernel's shape, not its sums).

mm at one token, a kernel's shape (scratch `m1.hip`: one tile, the weights cycled through 64 copies so the cache
holds none, against the library's tile, every output bit for bit): each lane decoding its own row of WMMA's A
operand (lanes 0-15 a step's even chunk, 16-31 its odd, the halves traded by a shuffle) with no LDS between. Q5_K,
of short slabs (32 values, 8 waves): q_b 181 -> 143 us (159 -> 202 GB/s), wo_a's 8 groups 185 -> 147, the shared
expert's gate and up 62 -> 60. the IQ experts 172 -> 182, 168 -> 192, 166 -> 179 (slower: their 128-value slabs'
LDS layout coalesces their loads); Q6_K 167 -> 172, Q8_0 63 -> 65 / 62 by permlanex16 (the same). so Q5_K's one
tile alone (kRegA). decode on held-out text p50 83.9 / 86.9 -> 79.0 / 81.2 ms, its fastest step 73.2 -> 69.8; the
model test's p50 71.3 -> 67.5.
the IQ experts at one token (the same scratch, the library's layout with parts left out, without its chunks in flight:
362 us all of it): no WMMA 327 / 317 us (IQ1_M / IQ2_XXS), no decode 70 / 67 - the decode is the cost, the WMMAs ~10%,
not the floor (as was said here first). the library's 8 chunks in flight bring the whole to ~170 us (90-110 GB/s), the
matvec's own IQ decode ~111: one token's experts are as fast as their decode. their grids are __constant__, read a lane
its own index (a vector load through the cache, a dependent one a chunk). in LDS (scratch `glds.hip`, 2026-10-30:
the grids copied into each block's LDS first, the same bits): slower everywhere - IQ1_M's gate 107 -> 126 / 165 us
(2 / 1 rows a lane), its down 124 -> 131 / 190, IQ2_XXS 123 -> 127 / 135. a block's 16 KB copy costs more than the
lookups it saves; the 8 chunks in flight hide them already. not taken.

launches (2026-10-30; scratch `lo.hip`, after tubo's probes - gfx1151, its numbers clock-pinned, ours not): a pure read
of B bytes a launch, 64 back to back, plain against hipExtAnyOrderLaunch: 33.5 MB 225 / 235 GB/s, 8.4 MB 222 / 240,
2.1 MB 187 / 214, 0.5 MB 113 / 185, 64 KB 24 / 33 - a dependent launch costs ~2.4 us here (tubo's 11 us is not this
box's), its ramp and tail a few more on a large one: ~1,040 a token, ~3 ms of the ~65 ms floor at most. what is worth
more is a matmul whose rows fill too few blocks at one token: the shared expert's gate and up (2,304 x 5,120, 144
blocks: 130 GB/s where its down, 320, reads 200) and q_a / kv (1,024 and 512 rows: 64 and 32). mm_run2 runs two
matrices of one type on one x16 in one launch, each tile as alone (test_mm_gpu: a pair of row ranges, each mm_run's
bits; the matrices swapped fails it): gate + up 125 -> 112 us, q_a + kv 64.5 -> 54.7 (scratch `mbpair.hip`, weights
cycled through 512 MiB) - ~24 us a layer, ~1 ms a token; the x16 of their input once, not twice. 20 resident
layers, the lane, interleaved fresh runs: p50 29.6 / 29.6 / 29.7 -> 29.1 / 29.1 / 29.1 ms (both fingerprints the
same). what is left in a small Q5_K launch: by size at one token (pairs, `mbpair.hip`) its time is a fixed part
plus ~190 GB/s - the fixed part ~19 us at 4,096 columns, ~6.5 at 1,280 (2 x 512 rows 85 / 81 GB/s, 2 x 8,192 177 /
180): a block's length, so the last round's idle (a wave's 32-column steps are 128 in a 4,096 row, 16 a wave). kRegA
with 2 / 4 / 8 steps decoded ahead of their WMMAs (the same sums): slower at every size (gate + up 112 -> 124 / 141
/ 283 us) - the registers cost the waves that hid the loads already. not taken; the lever left is fewer, larger
launches (a layer's matrices on one input together) or a layout of the weights (tubo's Q5_K repack: 177 -> 210).

Q5_K repacked (2026-10-31; kernels/quant.h kQ5_KR, quant_repack_q5k): a block's decode loaded 32 bytes a lane for 8
values (d and dmin, the 12 packed scale bytes, 8 of qh, 8 of qs), 16 lanes 16 rows apart. now a 16-row tile's block is
its rows' d and dmin, then a segment a 32-column step - the 32 lanes' 16 values each side by side (8 B of nibbles, 2
of fifth bits: the wave's loads one 320-byte run) and the rows' 6-bit (s, m) unpacked: 180 bytes a row's block
(+2.3%). the same (d * s) * q - dmin * m, so the same f16 values and WMMAs: mm at 1 and 16 tokens and mv at 3 give
Q5_K's bits (test_mm_gpu, every Q5_K shape), and both fingerprints are the same. at one token (test_mm_gpu, weights
cycled): q_b 195 -> 222 GB/s, the shared gate 134 -> 199, the head 196 -> 225 (scratch `q5r.hip` first: wo_a 157 ->
209). the forward repacks every resident Q5_K matrix but the embedding's rows at load, in place: its unit the file's
bytes and room after them (resident.h: a part of no file), its tiles from the last back through a 64 MiB stage (a
tile's repacked bytes start at or past its file bytes, so no write reaches a tile still to be read); the matmuls
read fwd_type's type. 20 resident layers, the lane, interleaved fresh runs: p50 29.2 / 29.1 / 29.2 -> 27.7 / 27.6 /
27.6 ms; the load 9.8-10.9 -> 11.1-11.3 s; 8K prompts the same (warm 402.8 / 396.3 -> 402.2 / 410.1 tok/s).

the hyper-connections at one token (2026-10-31, `rocprofv3` over 20 resident layers): a layer's 48 launches, ~2 us
idle before each (~94 us a layer); beside them the mixes' chain twice a layer, ~47 us each - hc_dot_few 24 us (2 MB
at ~87 GB/s: 1,600 threads, a thread 320 FMAs of its part one load at a time) and hc_mix 14.6 (the Sinkhorn on one
lane). hc_dot_few now loads 16 ahead of their FMAs (in order: the same sums) - 10.5 us; hc_mix a lane an entry of
the hc x hc matrix (hc^2 <= 32), each row's and column's sum the serial one's in its order through shuffles - 4.3 us.
test_hc_gpu: the dots alone against a host replay and the tiled path, the mixes against the one-lane kernel kept as
the reference (pre, post, comb; hc 4 and 6) - a reversed sum fails either. 20 resident layers 27.6 / 27.6 / 27.6 ->
26.7 / 26.6 / 26.7 ms. what is left between launches: ~0.12 ms a layer, the fusions in reach (the kv's rms, rope,
FP8 and ring write; the MoE's sum, add and hc_post; a norm and its x16) ~9 launches a layer, ~2%. built (2026-10-31,
test_fuse_gpu: each against the kernels it stands for, every bit - the x16s to a whole tile with garbage in both
buffers first, the overflow flag): ops_kv_finish (the key's norm, rope, FP8 and the window's row: 4 launches 1),
ops_hc_pre_rms_x16 (the attention's mix writes q_a and kv's x16), ops_rms_x16 (q_a's norm, q_b's), ops_swiglu_x16
(the shared expert's, its down's), ops_gather_sum_add (the experts' sum and the shared one's add) - 7 launches a
layer fewer. 20 resident layers 26.3 / 26.3 / 26.3 -> 26.0 / 26.0 / 25.9 ms: ~1.3%, less than the launches' ~3.5 us
each would give (the fused kernels do the same work; the x16s' pad rows a block each). the FFN's mix (xf: its x16
the shared pair's) not fused: under the merged experts xf spans the step's sub-batches, and a sub-batch's x16 is
not theirs. and a race the speed exposed (test_drafter_gpu, its 256-token prompt: "an expert the pool cannot hold" at
layer 19, 101 held): a prompt reads the next layer's streamed experts ahead, and a reading unit's memory cannot be
made room of - with the GPU sooner at a layer's pins, its reads ahead were still under way and the pin was refused
FULL. now a pin refused while units read waits for a read's end (fwd_wait_read) and pins again; full with none
reading is still the error (pool_reading: the count, test_pool's invariants). with a probe installed (the oracle tests')
the attention's two fusions step apart - a probe may stand the oracle's x or keys in after the fused kernel would
have used them; test_forward_gpu's probed run (unfused) and unprobed one (fused) the same fingerprint.

## DSpark: the drafter (built, 2026-10-30)

DeepSeek's own drafter, as maya's tools/ds4/dspark_ref.py writes it from DeepSeek's inference/model.py: three
blocks (`mtp.0..2` in ~/models/dspark/dspark.bin, Maya's pack: its dense matrices Q8_0, its 3 x 128 experts MXFP4),
each the trunk's layer in small - hyper-connections, window attention, 128 routed experts of which a row takes 3, a
shared one - fed by the trunk: the streams' mean entering its target layers 37-39 (the GGUF's
dspark_target_layer_ids), through main_proj and main_norm into each block's ring of 128 keys. a round runs the block
[y, noise x 4] at the sequence's next positions (every row attends the ring before them and the whole block: no
causal mask in it), collapses the last streams, and the trunk's head plus a rank-256 markov bias of each row's
previous token gives a greedy draft a row; a confidence head (sigmoid of [x ; E[prev]]) cuts the run (each >= 0.5,
their product >= 0.5: maya's defaults). the trunk verifies [y, drafts] in one batch: a batch's rows are the bits of
stepping them one at a time, so the longest prefix whose argmax is the next draft is kept, the rest undone
(seq_rollback: the position, Engram's last tokens - everything else a forward writes is by position, rewritten before
it is read), and the drafter's rings seeded from the accepted rows only (a rejected row's would overwrite a slot
still in the window).

- the pieces: MXFP4 (quant.h, bit for bit gguf-py's); dspark.json's index (src/model/dspark_index.c); the forward's
  taps (fwd_taps_on, the last sub-batch's rows); seq_rollback; the drafter (hip_drafter.c, hip_drafter_round.c) - the
  ring through ops_sparse_attn as its window (every row's position p0 - 1: the same 128 ring rows) and the block's own
  keys as its selected rows (each row all 5), the experts' tables gathered on the device from the router's picks.
  its products the matvec's (F32 sums, as maya's GEMV). its weights in GPU memory of their own (~8 GB), so the
  trunk's budget gives them room.
- the first run (scratch `spec.hip`, a 512-token prompt from the corpus at 60,000, 64 greedy tokens, budget 80 GB
  with the profile): the same tokens as stepping one at a time; 54 drafted, 40 accepted (74%); 11.5 -> 18.7 tok/s
  (1.63x, the drafted run after the plain one: see the correction below); drafting 0.37 s of 3.42, verifying 3.05. test_drafter_gpu: 48 tokens, the same as plain, 42 drafted, 35
  accepted (83%); a drafter with no window (every row's ring empty) fails its floor of 30% accepted.
- not built: maya's lazy stages (the head runs once for all five rows when the first passes), sampled drafts, the
  multi-sequence round. the drafter's numerics against an oracle (maya's needs DeepSeek's checkpoint shards, not here):
  the acceptance is the check so far.
- **against maya, on the same prompts** (maya's --bench: its warm-up and three questions, its own token ids -
  `<|begin|><|User|>q<|Assistant|></think>`, 10 / 28 / 19 / 21 tokens - greedy, up to 256 tokens; scratch
  `mbench.hip`, budget 80 GB with the profile, each mode in a fresh process, 2 rounds): maya 1.1.41 DSpark 27.5 / 23.3
  / 28.3 tok/s (mean 26.4), no drafting 16.7 / 16.6 / 16.8 (16.7); osmos DSpark 16.2-16.3 / 14.4-14.9 / 18.6-19.1
  (16.6), plain 9.4-9.6 / 10.1-10.3 / 10.0-10.2 (9.9) - the drafted answers the plain ones token for token. ~60% of
  maya both ways; DSpark 1.7x here (maya 1.6x).
- **a correction**: the first numbers here (256 tokens after a 512-token prompt: 21.8 / 26.0 tok/s, "1.9-2.2x the best
  plain") ran the drafted decode after the plain one on the same prompt in one process - the resident set had
  already followed that very answer (hip_adapt.c), its misses gone. the same on maya's prompts: 26.3 / 20.4 / 28.4
  tok/s, within ~5% of maya's DSpark. so what parts osmos from maya on a fresh prompt is the experts it reads from
  the files (maya holds ~104 GB of experts in GPU memory and computes the rest on the CPU from RAM; osmos's GPU
  memory is at the ~107 GB cap: the trunk's 80-88, the drafter's 8, the scratch's ~9), not the kernels or the drafter.
  a round's time is the verify's (the trunk's batch of 3-6 rows: more distinct experts a step, so more misses).
- what the misses are, on maya's prompts (code, prose, HTML; fresh processes, DSpark, budget 80 GiB):
  - **the profile is not it**: calibrated on 15,360 tokens of code, markup and JSON from this box's files and the
    corpus' prose (scratch `mix.txt`; its top 69% a layer 88% the corpus profile's), or both summed: plain 9.8 / 9.9 /
    10.1, drafted 16.6 / 16.6 / 16.8 tok/s - the same. what streams is each answer's own first picks.
  - **a layer's next experts guessed and read ahead** (hip_guess.c: the next layer's router on this layer's FFN
    input, its top 6 a token, queued beside the routing's copy - no wait of its own): 59-64% of the streamed picks
    guessed a layer ahead, but plain 10.1 -> 10.4, drafted 16.8 -> 16.9. these answers stream ~15 experts a token
    (~135 MB; the corpus' prose ~3): the SSD's bandwidth, not its latency - read earlier, the bytes are the same.
    kept (it costs nothing and changes no bit).
  - **more of them resident**: GPU memory and the page cache are one 125 GB of RAM (the GTT's cap 107.6 GiB). at 80
    GiB the process peaks at 99 GiB (the drafter 7.4, the scratch ~9 - ~4 of it the experts' buffers for 8,192 tokens
    at once); 86 fits (104) and is no faster (the page cache it takes was holding experts too); 90 is refused. steps
    of 2,048 tokens (FORWARD_SUBS 1: that scratch gone) fit 92 GiB (106 peak): drafted 18.6 / 16.5 / 21.7 tok/s
    (18.9; 84 GiB 17.8, 88 18.1), streamed picks 16,938 -> 10,122 - +12%, at the 8K prompt's merged experts' cost.
  - **the attention at one token**: the 8K tiles (64 heads x 128 keys, 64 x 256 dims) gave a decode's token ~5 blocks
    of scores and 2 of values. fewer than 16 tokens now take 16 heads x 64 keys / 64 dims, 4 x 4 a thread (the same
    sums: test_attn_gpu's tokens alone take them, its 24 the large ones, bit for bit): scores 57 -> 24 us, values 39 ->
    7; 20 resident layers' token 34.9 -> 33.4 ms.
  - **and the floor**: 40 layers all resident would decode at ~68 ms a token, slower than maya's whole plain decode
    (~60 ms, its misses in): the matmuls at one token (~120 GB/s of ~200) and the small kernels between are the other
    part. maya holds ~104 GB of experts in GPU memory and computes a few percent on the CPU from the page cache (no
    copy of them twice); osmos has no CPU lane (determinism's rule 1).

## the lane: a decode's experts in the matvec's order (operator, 2026-10-30)

the operator's call: a CPU lane as maya has, at the cost of rule 2 at one boundary. forward_lane: in a step that picks
fewer experts than a layer has (a decode's, a verify's) the routed experts go in the matvec's order - F32 sums, each
lane's chunks in turn, a fixed tree; kernels/lane.h's activation (its own exp, IEEE operations only) - the order the
CPU can repeat bit for bit, so an expert gives the same bits on either and which runs it (or whether it is resident)
changes none: residency's history, the drafts, the lane's split - none tips a token. a prompt's steps keep WMMA; a
token's bits then depend on whether its step was small (rule 2 relaxed there, rule 1 kept: test_model_gpu, two runs
of the lane bit for bit).

- step 1, the GPU's half (every expert on the GPU, hip_lane.c): the matvec beats the WMMA tile at one token - 20
  resident layers' token 32.6 -> 29.2 ms; maya's first question, the whole model, p50 86.8-92.7 -> 73.0-79.0 ms, mean
  89-102 -> 73-80 (the KFD's evictions 368-1,304 -> 0-12 ms in those 128 steps: not understood). the drafted tokens
  the plain ones (test_drafter_gpu, the lane's pass: 85% accepted). against the oracle the lane's KL is 1.27e-2 (the
  default's 2.47e-3, maya's - F32 experts too - 1.22e-2): its streams nearer the oracle's at layers 3 and 6 (6.2e-2 /
  1.7e-1 against 9.9e-2 / 2.6e-1), then one token's route at layer 18 tips (position 6's drift 1.0, the others the
  default's) - a near-tie two orders round apart, not a fault (scratch lanecmp.hip: layer 0's input and weights the
  same bits, its MoE out 3e-4 apart - f16's rounding of the activations, which the matvec does not do).
- an expert once for its tokens: a pair a matrix-vector product read a verify's shared experts again for each token -
  drafted on maya's prompts 16.9 -> 15.3 tok/s. the pairs in rows by expert, each expert an entry of up to 8 tokens
  (mv_group_tok: a token's row the sums of mv alone - test_mv_gpu, entries of 1 .. 8 tokens on 9 shapes, an offset row
  fails it); one launch at the widest entry's width ran an expert of one token at six: 14.1. a launch a count (as mm's
  column tiles): 16.3 (the default 16.9; plain 10.4 either way, budget 80 with the drafter). the lane on the GPU alone
  is even at this budget: what it is for is the CPU's half.
- **the memory first** (the operator's order: the CPU kernel on top of it). a step's most tokens now the forward's own
  (ForwardOptions' max_tokens; the step-wide experts' buffers ~1 GB a sub-batch of 2,048): at 2,048 with the drafter,
  budget 88 GiB peaks at 103 GiB, 92 at 106 (the GTT's cap 107.6), 94 refused (the pool's room), 96 refused. maya's
  prompts drafted at 92: 18.9 / 16.4 / 21.0 tok/s (18.8; 8K steps at 80: 16.9), streamed picks 10,122 (16,938). what
  is left beside the budget at 92, ~14 GiB: the drafter 7.4 (its experts, resident: a round takes up to 45), the
  scratch ~4 (the head's 2,048 rows of logits ~1 of it), the pool ~2 (a prompt's two layers). the price: an 8K
  prompt's experts in 4 steps, not one (the merged experts' ~10%).
- **the misses** (2026-10-30, counters in scratch, maya's prompts plain, the lane, 92 GiB): a 256-token answer
  ~21 s, of it 2.8-3.7 s the host waiting on a read - ~13 ms of a token's ~83, the GPU idle under it (the floor: the
  20 layers' 30.5 ms a token is ~65 for all of them). ~6 waits a token, ~2 ms each: a lone expert's read (~6.5 MB),
  which on this SSD is 1.79 ms p50 by 4 workers in 1 MiB chunks, 1.51 at best (16 workers, 512 KiB; scratch
  `lat.c`, 60 cold ranges a setting) - the wait is the drive's latency, not the queue's. the next layer's guess buys
  nothing here: FWD_GUESS_K 0 / 3 / 6 answer at 11.9-12.3 / 11.8-12.1 / 11.7-12.0 tok/s - at 6, 58% of its reads
  never used, and the misses it saves come back as reads queued behind its others. so the fetcher's two queues
  (fetchq.h): a pin's read urgent, a worker taking those first, and a read begun ahead and then pinned hurried to
  them (test_fetchq: one worker, 39 ahead queued - the urgent next, then the hurried). waits 3.7 / 3.1 / 3.2 ->
  3.1 / 2.75 / 2.9 s an answer; plain 11.9 / 12.5 / 12.2 tok/s (11.7 / 12.0 / 11.9), drafted 18.9 / 16.1 / 22.1 and
  18.9 / 16.2 / 22.1 (19.0 / 16.7 / 21.8 and 18.6 / 15.9 / 21.2, interleaved) - within the runs' spread. what is
  left of a miss is a read the router names only when it is needed: the lever past it is fewer misses (the
  resident set) or the floor, not the reads.

- **the CPU's half, its kernel** (2026-10-31; src/cpu/expert.c, cpu_mv_rows): the experts' three types (IQ1_M,
  IQ2_XXS, IQ2_XS) decoded as kernels/quant.h decodes them (the same products, built -ffp-contract=off; the grids
  quant_grids.h's, now C's too), lane l of 32 summing its chunks l, l + 32, ... with fmaf in order, then the GPU's
  xor tree: test_cpu_expert_gpu - an expert of each type's gate and down, 1 to 8 tokens - the GPU matvec's bits
  (a chunk's FMAs reversed fails it). AVX2, 8 lanes at once. its speed: an IQ1_M expert (gate, up, down) for one
  token 24 ms on one thread, 2.3 ms on 15 (3.3 GB/s of weights) - the decode with a constant in its place 8.8 ms:
  each lane's FMAs one chain, 16 registers. against the GPU's ~0.13 ms and a cold read's ~1.8 ms.
  - **what it is worth here** (the misses above): a layer's output needs all its experts, so a miss from the drive
    waits for the drive whichever side computes it - the GPU has only the resident experts (~0.3 ms) to do
    meanwhile. the CPU saves the copy into GPU memory only for an expert already in the page cache: ~10% of the
    misses' bytes, ~0.6 experts a token at ~0.7 ms - at most ~0.4 ms a token (~0.5%), and only with a kernel ~5x
    this one's speed. and the CPU and the GPU share the memory's bandwidth: the CPU on resident experts slows the
    GPU. maya's lane pays where its GPU holds the experts it can and the page cache the rest; here the resident set
    is GPU memory of its own and the misses are cold. the kernel kept (the bits shown); the wiring not built.

- **the IQ experts' matvec at one token** (2026-10-31; scratch `ivr.hip`, `grp.hip`, weights cycled): what binds
  it. mv.h's kernel on an IQ2_XXS gate (2,304 x 5,120): 24.2 us as is, 17.9 with the grid and signs left out, 16.6
  with one byte a chunk and no decode - the decode a third, the rest the loads' latency and the launch's tail. the
  counters: the real decode keeps the VALU ~46% busy, the byte-only one ~17% at 70% of the time. tried, the same
  bits, not faster: the grids packed 2 bits a value (4x smaller tables: 24 -> 31 us, the unpacking dearer than the
  lookups); x held in registers a lane, the wave walking the rows (the down's 9 chunks a lane even, the gate's 20
  spill: 24 -> 130). what moved it: the lane's launches (mv_group_tok, ~6 experts a token) at 2 rows a wave for the
  IQ2s, and IQ1_M's short rows at 2 rows and 2 chunks in flight - 6 experts' IQ2_XXS gate 122.5 -> 109.4 us, its
  down 149.8 -> 125.1, IQ2_XS's gate 124 -> 115, IQ1_M's down 124.7 -> 117.7 (the order unchanged: test_mv_gpu's
  tokens alone). 20 resident layers 26.7 -> 26.3 ms. a repack of IQ2_XXS to one aligned word a lane would save a
  load or two a chunk but not the index-then-grid chain the experiment above shows is the cost: not built.

- **the misses, again** (2026-10-31; maya's prompts plain, the lane, 92 GiB, interleaved fresh runs a pair at a
  time - their spread ~3%, a first run after a while ~30% slow, its page cache cold): two levers tried, neither
  outside the spread. 16 readers at 512 KiB a chunk (a lone 9 MB expert 2.10 -> 1.76 ms p50, scratch `lat.c`):
  12.7 / 13.3 / 13.2 and 13.2 / 13.4 / 13.4, 13.7 / 14.1 / 13.6 tok/s at 4 against 13.8 / 14.2 / 13.1 and 13.2 /
  13.7 / 13.7, 13.6 / 13.7 / 13.4 at 16 - a layer's misses are seldom a lone read. the experts in GPU memory first
  (their rows first, launched before a read is waited for; the reading ones after - the same bits): 12.5 / 12.9 /
  12.5, 12.7 / 13.4 / 13.1 against 12.7 / 13.1 / 12.4, 12.8 / 13.0 / 12.6 - the ready experts' ~0.3 ms beside a
  read's ~2 is not seen. neither kept. kept: test_lane_gpu - the lane at 30 and 12 GiB (997 and 1,614 streamed
  picks over 24 steps) the same streams' bits (a token's sum ordered by residency fails it). what is left of a
  miss is the drive's: fewer of them is the lever - the memory's, not the code's.

- **what maya does with the same files** (2026-10-31, its v1.1.41 bench log, `maya-bench.txt`): its plain bench
  ran `maya-ds4-hip-nodraft.json` - no drafter in memory: dense 6.96 GB and 11,686 of 15,744 experts (104.5 GB) in
  GPU memory, 1.0 of 107.6 GiB free (prompt buffers borrow the pool's tail: no scratch of their own); the other
  4,058 (35.1 GB) on a CPU lane of 15 threads (AVX-512), read in place from the model's files - an expert 0.13 ms
  alone, 0.53-0.80 ms while the GPU decodes; streaming some to the GPU measured no faster (61.38 against 61.44 ms a
  token) and turned off. ours against it like for like (mbench4 with no drafter, maya's prompts, plain, the lane):
  92 GiB 12.9 / 13.5 / 13.3 tok/s, 99 13.8 / 14.3 / 14.2, 101 14.6 / 14.9 / 14.8 (maya 16.7); 102 and 103 refused
  at a prompt's pin - the scratch (~4 GiB at 2,048 tokens) and the pool's two layers (~2) beside the budget. the
  drafter's 7.4 GB are the gap between our plain numbers before (92 GiB, drafter loaded) and these.

- **a smaller step for the memory** (2026-10-31): the scratch is 3.92 GB at 2,048 tokens a step - the head's
  logits for every row 1.06, q and o 0.27 each, the attention's scores 0.34, the experts' ~0.95, Engram's 0.21 -
  every buffer a step's tokens'. max_tokens below 2,048 now sizes them all (f->step: to 16s; a sequence's window
  and pending rows too): test_forward_gpu's max_tokens 500 takes 500, refuses 501, and steps the ids to the bits of
  the default forward. maya's prompts, plain, no drafter: 2,048 at 101 GiB 13.9 / 13.9 / 13.9 tok/s, 1,024 at 103
  14.4 / 14.4 / 14.3, 512 at 104 15.0 / 14.8 / 14.7 (105 refused). but a prompt reads every expert a step: an 8K
  prompt at 512 a step 121.9 / 118.6 tok/s against 307.0 / 290.8 at 2,048 - a decode's +6% for a prompt's -60%.
  kept as the option it is (a server that reads little); the default unchanged. the way past it is maya's: the
  prompt's buffers in the resident set's tail (its last arenas, the least-ranked experts: re-read after) - ~1.2 s
  of reads a prompt, not built.

- **the lane's experts over int8 inputs** (2026-11-01; kernels/q8.h, include/osmos/gpu/q8.h): a kernel-by-kernel
  profile of both decodes (rocprofv3, maya's first question, 256 tokens, 101 GiB, no drafter) - the dense matrices
  ours ~26 ms a token against maya's ~31, but the routed experts ours 19.5 ms (~81 us an expert, ~105 GB/s) against
  maya's ~12 for the ~85-90% it runs on the GPU (~57 us, ~150 GB/s). maya rounds an expert's input to int8 a block of
  32 and sums integer dots (ds4_iq.cu, MIT); ours decoded each value to F32 and fmaf'd it. so the lane's contract
  (kernels/lane.h) is now that: x rounded q = rint(x * (127 / amax)), d = amax / 127; a weight's half-block (16
  values, one scale) an exact v_dot4 sum - IQ1_M's grid + delta as codes 8 grid +- 1 (8 (grid . x) +- the chunk's x
  summed) - then lane_q8_part's products, the halves added, the block's scale fmaf'd onto the lane's sum; a row's
  blocks to 32 lanes (5,120 columns) or 16 (2,304), the xor tree. the integer sums are exact in any order, so the
  CPU's half (next) repeats the contract with VNNI rather than an FMA chain. test_q8_gpu: an IQ1_M, IQ2_XXS and
  IQ2_XS gate and down (ds1017's, two experts a launch, 1 to 8 tokens), the GPU the host's replay of the contract bit
  for bit, the rounding's bytes and scales too (a block of zeros, a lone value); IQ1_M's delta flipped, the scale
  step unfused, the rounding by division - each fails it. against the F32 matvec 3.8e-3 rms (int8's rounding).
  scratch `q8x.hip` (random weights, 6 experts, cold): gate 110 -> 90 us (IQ2_XXS), 131 -> 98 (IQ2_XS), 118 -> 86
  (IQ1_M); down 142 -> 102, 154 -> 110, 135 -> 90, at 173-209 GB/s. test_model_gpu: the lane's KL against the oracle
  5.61e-3 (the F32 lane's 1.27e-2, maya's 1.22e-2; 32 positions, the old number one near-tie route at layer 18 -
  read it as no worse), argmax the oracle's 32 of 32. maya's three questions plain at 101 GiB, interleaved fresh
  runs: 15.2 / 14.8 / 15.6, 14.8 / 15.0 / 15.1, 15.1 / 14.9 / 15.2 tok/s against 14.9 / 14.3 / 14.8, 14.0 / 14.2 /
  14.6, 14.2 / 13.9 / 14.2 (+5%); a first int8 run before them 8.4 / 6.8 / 5.5, not repeated in three, not
  understood. the third question's tokens are the F32 lane's; the others' differ (the lane's numbers changed, by
  design: rule 1 kept, the prompt's WMMA unchanged).

- **the CPU's half of the int8 contract** (2026-11-01; src/cpu/q8.c, include/osmos/cpu/q8.h): cpu_q8_round
  and cpu_q8_rows, q8_round's and q8_group_tok's bits on AVX-512 (F, BW, VL, DQ, VNNI, VBMI, BMI2; cpu_q8_ready,
  else both refuse). 16 blocks of a row at a time: their codes decoded once (64 values a vector - magnitudes as
  bytes, the negatives a 64-bit mask), then for each token x negated under the mask and vpdpbusd'd (exact), a
  half-block's 4 sums added by an in-lane transpose, lane.h's float steps a block a float lane (the lanes in the
  transpose's order, put back before the xor tree). test_cpu_q8 (CPU only, so asan / tsan see it): a scalar replay
  of the contract on random blocks of each type at 16 and 32 lanes and rows ending half a vector in, 11 tokens,
  rows split - the same bits; IQ1_M's delta flipped, the fmadd unfused, two tree lanes swapped, the rounding
  truncated, the scale's product taken in another order - each fails it (d (s / 8) for (d s) / 8 does not: an
  eighth is exact). test_cpu_q8_gpu: the GPU's bytes and bits on ds1017's IQ1_M, IQ2_XXS and IQ2_XS gates and downs
  (experts 7 and 300, 1 to 8 tokens), rows split in three the same. an expert (gate, up, down, 64 of a layer cycled
  from memory, 15 threads one a core, a token): IQ2_XXS 0.19 ms, IQ2_XS / IQ1_M 0.195, IQ1_M 0.21 - the F32 lane's
  0.87; maya's log 0.127-0.167 on 16 (~20% less a core). a second token +0.24 ms on one thread (of 2.1). what moved
  it, one thread, IQ2_XXS / IQ1_M: 6.4 / 21.3 ms -> IQ1_M's delta without a branch (a coin) and the chunk loops
  unrolled (the grid words kept in registers, not stored and reloaded wide) -> each type's row loop its own (no
  call a pair) 3.4 / 4.4 -> kKsigns computed, not looked up (the index by pdep, its parity by shifts in the byte)
  2.8 -> the scales from registers (the 2s + 1 bytes by one vpermb, d per 256 by a blend) 2.5 / 3.7 -> a group's
  block count a constant (its 8 vectors in registers) 2.1 / 2.6. tried, slower: the grid words by vpgatherqq
  (decode 13 -> 10 values/ns alone); the grids as 16-bit codes (each grid's bytes 3 levels: 2 bits a value; 4 a
  word, expanded by vpmultishiftqb and vpshufb - the same bytes) 11.3 against 11.7 IQ2_XXS, 7.6 against 8.1 IQ1_M:
  the lookups were not the cost. at a token the decode is ~3/4 of it. 15 threads reach 4.5-4.6 GHz against one's 5.1;
  a run under ~0.1 s is clocks still rising (0.21 then 0.165 ms on one cached expert).
  - **what wiring it would buy** (2026-11-01, measured before building; the GTT's cap now 113 GiB, 15 cores):
    the budget first - maya's prompts plain, interleaved fresh runs: 101 GiB 14.5 / 14.4 / 14.8 tok/s, 104 14.5 /
    14.2 / 14.6, 106 14.5 / 14.6 / 14.7 and 15.2 / 15.1 / 15.5 (a first run, cold, 12.2 / 12.0 / 12.4); the streams
    the same bits at every budget. then the CPU and the GPU at once: decode at 106 alone 15.7 / 15.5; with this
    kernel running 12 threads through 64 experts from memory the whole answer 13.1 (-16%), the kernel 0.30 ms an
    expert against 0.22 alone (+36%) - at 15 threads 9.2 (the decode's own host thread and readers starved too). the
    two share one memory and both are bound by it. a layer's six routed experts are ~0.35 ms of the GPU's; the CPU
    at 0.30 a contended expert balances at one of them - ~0.06 ms a layer, ~2.4 a token (~4%) at most, before what
    its bandwidth costs the GPU and a host-to-device wait each layer (maya's wait_seq_kernel: 8.6 ms a token). and
    the misses are the drive's whichever side computes them: the CPU has no memory of its own to hold more experts
    in (the GTT is the same RAM). the wiring not built; the kernel kept (the GPU's bits, 4.6x the F32 lane's).

- **a decode's token, profiled after the int8 lane** (2026-11-01; rocprofv3 kernel trace, maya's first question
  plain at 106 GiB, 235 tokens; scratch `ksum.py`, `gaps.py`, and counters around fwd_pinned's wait and the swaps -
  not kept): 67.1 ms a token, the GPU busy 50.4 - the dense matrices ~30.3 (mm::kernel 23.1, mm::group_kernel 4.7,
  mv 2.5; near the memory's bandwidth for ~7 GB), the routed experts 12.7 (maya's ~12; the F32 lane's 19.5), the
  rest ~7 in ~1,600 small kernels. the idle 16.7: under 5 us between kernels 3.5 (1,690 launches); the misses'
  reads ~8-9 (before the lane's gather, 3.1 a token of ~2.7 ms and 2.5 of ~0.45; the counter 7.7-9.9 ms, ~3.9 waits
  a token); **the resident set's swaps ~1.9** - 4.6 a token, each a ~9 MB hipMemcpyAsync device to device that runs
  on the copy engine, outside the kernels, ~0.45 ms with the GPU idle behind it (the gaps after a layer's
  gather_sum, 4 a token, ~485 us); the bench's own logits to the host and argmax ~0.9 (the harness's).
  - **the swaps as a kernel** (ops_copy): hip_slots' memory is HSA's, not the runtime's, so hipMemcpyAsync took
    it for the host's and copied on the copy engine. ops_copy - 16 bytes a thread, the tail a byte a thread, any
    memory the GPU reaches (test_copy_gpu: tails of 1 .. 15 bytes and an expert, between hip_slots' allocations,
    every byte and none past; the tail dropped fails it): alone an expert 0.145 ms against the copy engine's 0.176,
    but in decode the gaps after gather_sum are gone (1.94 ms a token -> none) and the copies' kernels take 0.63
    (13 a token, three parts a swap): ~1.3 ms a token. interleaved fresh runs at 106 GiB, maya's prompts plain: 15.5
    / 15.4 / 15.7, 15.6 / 15.1 / 15.5, 16.0 / 15.6 / 15.8 tok/s against 16.1 / 14.9 / 15.1, 15.8 / 15.3 / 15.3,
    15.9 / 15.2 / 15.5 - +0.8%, within the runs' spread (the misses' reads vary more than it); kept for the trace's.
    the streams the same bits.
- **the prompt's scratch lent to the experts, measured before building** (2026-11-01; the GTT's cap 113 GiB, RAM
  125): the bound - a step's scratch as good as gone (max_tokens 512, ~1 GB of ~3.9) and its room given to the
  resident set: 109 GiB 15.4 / 14.9 / 15.1 tok/s, 110 15.5 / 15.0 / 15.3 (111 refused at a prompt), against 106 at
  2,048 tokens a step 15.58 a question (the swaps' A/B above). at 2,048: 107 GiB 11.5 / 10.9 / 10.3, 108 refused. a
  GiB more resident is a GiB less page cache - the same RAM, which held the misses' reads too - and past ~106 the
  page cache and the system run short. lending the scratch (the resident set's last arenas, each layer's
  least-picked experts, freed for a prompt's step and read back after) would buy no decode here: not built. 106
  GiB at 2,048 is this box's budget.
- **maya's decode profiled beside ours, and the bench's resident set** (2026-11-01; rocprofv3, maya 1.1.46 with
  the BF16 router, its first question, 256 tokens; scratch `drive.py`): 61.7 ms a token, its GPU busy 55.4 of
  which 5.3 is wait_seq_kernel (the GPU spinning on its CPU lane) - ~50 of work against our 50.4. stage for stage
  the same: dense ~29.9 / 30.3, attention 1.8 / 1.8, hyper-connections ~2.3 / 2.4, router ~0.8 / 0.8, ~1,740 / 1,690
  launches; its routed experts on the GPU ~10.5 against our 12.7 (ours the misses' too). the gap is the misses
  alone: its CPU lane's 5.3 against our reads' ~8.5-9.4. and the bench had built our resident set by id (no
  picks): forward_create_ranked's profile (`osmos-picks.bin`, the 16K-token real-text count, nothing of the
  bench's questions) at 106 GiB, interleaved fresh runs: 16.7 / 15.2 / 14.9, 16.9 / 15.9 / 15.9 tok/s against by
  id 15.2 / 14.9 / 15.3, 15.5 / 15.0 / 15.4 - +4.7% (15.9 against 15.2), the streams the same bits. ranked is the
  comparison with maya (which ranks its own); the profile stays the caller's.
  - **the two side by side, ranked** (interleaved fresh runs, the three questions, 106 GiB, no profiler): ours
    17.2 / 15.5 / 15.5 and 16.5 / 15.2 / 15.4 tok/s (15.9), maya 18.4 / 18.0 / 17.6 and 18.1 / 18.2 / 18.0 (18.0) -
    the first question within ~6%, the other two ~15%. the misses a token, ours (forward_guesses' streamed picks)
    ~2.1 / 4.9 / 4.0, maya's (its CPU lane's share of the experts) ~4.6 / 4.1 / 4.3: as many. a miss's cost is the
    gap - ours, the first question (a counter around fwd_pinned's wait, not kept): ~2.1 picks a token streamed, 42%
    of them guessed a layer ahead; the unguessed waited ~2.5 ms each (most 2-4 ms: the drive's latency), the guessed
    ~2.1 (a layer's ~1.5 ms is less than a cold read's ~2.7) - ~4.55 ms a token; maya ~5.3 for ~4.6 (~1.2 each, its
    CPU lane computing while the GPU goes on; its drive reads 0.86 GB/s in decode against our 0.35: more bytes, less
    waiting). and maya's routed experts on the GPU ~10.5 ms against our 12.7: its gate and up one kernel
    (gate_up_kernel), ours gate, up, round, swiglu, round, down apart.
  - **gate and up in one launch** (q8_gate_up, kernels/q8.h's gate_up_kernel): a lane's blocks decoded from both
    matrices and summed against x read once, each sum in group_tok_kernel's order and tree, then lane_swiglu on the
    two - the gate's and up's outputs never written, the activation's launch gone (gate and up are one type in every
    layer of ds1017). test_q8_fuse_gpu: q8_group_tok twice and ops_swiglu_lane against it on an IQ1_M, IQ2_XXS and
    IQ2_XS layer (experts 7 and 300 a launch, 1 to 8 tokens at two widths), at a clamp that takes ~40% of the gates
    and one that takes none - the same bits, the rows past a count untouched; gate and up swapped in the activation
    fails it. the trace (ranked, 106 GiB): the routed experts 12.7 -> 11.5 ms a token (gate_up 7.3, down 4.2; maya's
    ~6.7 and ~4.1), launches 1,690 -> 1,616. interleaved fresh runs, the three questions: 16.6 / 15.5 / 15.7, 17.1 /
    16.3 / 16.2, 17.4 / 15.5 / 15.8 tok/s against 16.2 / 15.5 / 15.7, 17.2 / 15.9 / 15.9, 17.1 / 16.0 / 15.9 - 16.23
    against 16.16 (+0.4%), the ~2% the trace shows within the runs' spread. the streams the same bits.
  - **maya's miss path, read** (its src/ds4, v1.1.46): a missed expert never goes to the GPU. route_publish_kernel
    marks the picks not in GPU memory and copies their tokens' FFN input to host-mapped memory; publish_kernel
    writes a sequence number there; a pinned host thread polling it computes the experts on 15 CPU threads straight
    from the GGUF's mmap (madvise WILLNEED on all three matrices first, the guessed ones a layer ahead first) and
    writes each token's weighted sum to host-mapped memory; the GPU meanwhile runs the shared expert and the
    resident experts' gate and up, then spins (wait_seq_kernel) on the answer, then down and the combine, which
    reads the CPU's sums in place. no host-to-GPU sync a layer; a layer with no CPU pick answers itself. route_ahead
    is ours (the next layer's router on this layer's input, top 6, WILLNEED behind it). at start it reads the
    non-resident experts into the page cache by its profile's rank (pread, 12 threads), and its resident set swaps
    in a CPU-hit expert past 1.25 x the coldest's heat + 1, a spare slot a layer.
  - **the page cache warmed as maya's is** (an experiment, not kept): after the load, the streamed experts pread by
    rank until ~4 GB of RAM is left - 2,964 experts, 25.5 GB in 6-8 s. by decode the page cache is ~9 GB again (the
    scratch, the caches and the prompt's step take the rest), and the drive still reads 0.47 GB/s in decode (0.42
    without): the RAM holds about a third of the experts the GPU does not, warmed or not. 17.1 / 16.3 / 15.9 tok/s
    against 16.8 / 15.9 / 16.0 (+1%; a first run after a while 14.4 / 9.5 / 8.4 - fadvise DONTNEED on the streamed
    experts did not make a cold baseline). so maya's misses are the drive's too; what makes them cheaper is the
    overlap - the CPU computing them from the pages as they come while the GPU does the rest of the layer - not
    where they are.
- **the lane's CPU half, built** (2026-11-01; forward_lane's cpu_threads; src/cpu/lane.c, src/run/hip_cpu_lane.c):
  maya's miss path in our order. at a small step's routing the FFN inputs and weights come to the host with the
  picks (no wait of their own); an expert neither resident nor in the pool goes to a pool of CPU threads
  (cpu_lane_submit, before the GPU's launches): x to int8, gate and up and lane_swiglu, the activations to int8, down
  - cpu_q8_round / cpu_q8_rows, the GPU's bits - straight from the model's files mapped read-only (madvise WILLNEED on
  its three parts first), rows split over the workers (a spinning barrier between phases, a condition between jobs);
  its rows into host memory the GPU maps, then a value posted. the stream runs the GPU's experts, waits on the value
  (ops_wait: one thread, a system-scope acquire), copies the CPU's rows into ye (ops_copy_rows) and sums as before.
  the expert's read into the pool begins too (held, not waited for), and the swaps now take the hottest of a layer's
  streamed experts anywhere in the pool's GPU memory, held or not. tests: test_cpu_lane (CPU only: 1, 3 and 8 workers
  the one thread's bits, two jobs, refusals; one weight an expert, a share's last row, the barrier before down - each
  fails it), test_cpu_lane_gpu (the pool's rows the GPU lane's bits on three layers' real experts, both clamps; a
  stream queued to wait before the job is given, then its copy the same bits), test_lane_gpu (20 layers at 12 GiB with
  6 CPU threads: 640 of 1,656 streamed picks on the CPU, fingerprint 0ec6bd52a8c8bb8a - the GPU's; the CPU's rows'
  weight wrong fails it).
  measured (ranked, 106 GiB, interleaved fresh runs, the three questions, every stream the same bits):
  - first wiring (the CPU's experts only wanted in the pool): 12 threads 17.5 / 16.6 / 14.9, 16.7 / 15.5 / 14.7, 8
    threads 17.2 / 15.1 / 14.2, 16.5 / 15.0 / 14.0, against none 16.7 / 15.8 / 15.4, 16.5 / 15.6 / 15.5 - the misses
    ~3x (the second question's streamed picks 2,934 against 1,262): a want seldom found room, so the hot ones never
    reached the pool and the resident set stopped following the text.
  - then (held, and the swaps' wider choice): the swaps alone, the GPU only, 16.7 / 15.6 / 15.3, 16.5 / 15.7 / 16.1
    (15.98) against before 16.3 / 15.0 / 13.6, 16.5 / 15.6 / 15.7 (15.45; ~+1.5% without its 13.6) - kept; and 12 CPU
    threads 17.0 / 15.4 / 15.0, 16.8 / 15.1 / 14.8 (15.68) - the first question a little faster, the others slower,
    the misses still ~1.6x: an expert the CPU takes is still reading into the pool when its layer's swap is chosen,
    so the set follows a step late. the CPU half stays opt-in (cpu_threads 0, the default, unchanged); what is
    next for it is that lag (a swap's choice at the expert's next visit, or a read straight into the slot), not the
    kernel.
  - **the lag, closed** (forward_lane's swaps per question, counted): with the CPU half the swaps had halved (1,405
    against 2,642 over the three questions) - a CPU expert's read ends ~2 ms after its layer's swap, its hold went at
    the next layer, and the pool's room (two layers') had taken it long before its layer came round. now such an
    expert stays held while it reads (cpu_pend) and is offered its swap at the first swap point after (fwd_cpu_settle,
    swap_in: the same choice - the layer's coldest resident not picked in the step, the same margin - its copy on the
    stream), then held with the layer's others till the stream is past it. the misses then 3,502 against the GPU's
    3,622, the swaps 2,732 against 2,638 (test_lane_gpu's CPU run 1,656 -> 1,482 streamed picks; its bits the same).
  - **and still even**: the GPU's wait for the CPU (wait_kernel, a trace of the second question) 1.4 ms a token
    (p50 0.72 ms a wait) against ~4.5 of reads without it - but the idle elsewhere grows as much: the host late to
    launch after a layer's last kernel (~3 ms a token: 12 workers, 4 readers and the host on 15 cores). the second
    question alone: 4 / 6 / 8 / 10 threads 16.5 / 16.9 / 16.4 / 16.7 tok/s against none 16.7; the workers at nice
    10 or 19 (12 or 8 threads) 16.8 / 16.5 / 16.4 and 13.9-14.5 on the third against none 16.6 / 15.2. on this box
    the CPU's half buys back in the GPU's waits what it costs the host: kept opt-in, off by default.
  - a bug of this change, caught by test_drafter_gpu before commit: fwd_swap_layer told "no swap" from "a swap
    failed" by an empty err - a stale message in err made an ordinary step fail. now each outcome its own return;
    the test prints the step's error.
- **drafted, against maya's DSpark, after today's changes** (2026-11-01; ranked, the int8 lane with gate and up
  fused, the swaps' wider choice; the drafter's ~8 GB beside a 97 GiB budget - 99 refused, 98 fits a short run;
  maya's maya-ds4-hip.json; interleaved fresh runs, the three questions, 256 tokens): ours 29.1 / 20.6 / 30.9 and
  28.9 / 20.4 / 30.5 tok/s (26.7), maya 30.3 / 23.6 / 32.1 and 30.3 / 26.7 / 34.1 (29.5) - 91% of it (plain: 16.0
  against 18.0, 89%). DSpark 1.67x our plain. the drafted streams the plain ones bit for bit (the same hashes).
  acceptance follows the text: the first question 236 of 273 drafts (86%, 3.7 tokens a round), the second 146 of
  182 (80%, 2.3 a round: prose), the third 206 of 223 (92%, 5.1 a round: code). (the bench's drafted loop:
  test_drafter_gpu's - draft, verify [y, drafts] in one batch, the longest agreeing prefix kept, seq_rollback, the
  accepted rows seeded.)
- **the idle that is left, and two levers tried** (2026-11-01; ranked, 106 GiB, plain; the fused build's trace:
  61.1 ms a token, the GPU busy 49.5): the misses' reads ~6.0 ms (1.7 a token of ~3.2 ms, the gap before the lane's
  gather), the gaps between kernels 3.4 (1,512 a token, p50 2.16 us), the token's end ~1.4 (the logits to the host
  and the bench's argmax, the next step's tables), the rest ~0.8.
  - **a graph** (scratch `graph.hip`: 1,500 tiny dependent kernels, launched, then captured and replayed): 2.02 us
    a kernel launched, 1.87 in a graph - ~0.2 ms a token, below the runs' spread, and a step's launches change with
    its routing (a graph rebuilt each step). not built. the ~2 us is the GPU's between two dependent kernels: only
    fewer kernels move it (a fusion's launches saved are worth ~2 us each a token, beside its bytes).
  - **the guesses** (an experiment, not kept; counters around fwd_pinned's wait, guessed or not; one round each of
    the three questions): two layers ahead too (layer l + 2's router on l's input, its top 6 wanted two visits on):
    the streamed picks guessed 58% -> 64%, the reads' waits 5.55 -> 4.99 s - 16.28 tok/s against 16.18 (two
    rounds), within the spread; a guessed read still waits ~2 ms, the drive's queue full of guesses (a layer's ~2-3
    of them ~27 MB in ~1.5 ms, past what it reads). and fewer: a token's best 0 / 2 / 4 / 6 guesses (the router's
    picks come best first) 16.13 / 15.97 / 16.37 / 15.90 tok/s, the waits 6.5 / 6.1 / 5.5 / 5.4 s - the waits move,
    the speed does not. what the misses cost is the drive's latency for picks no guess sees.
- **the hyper-connections' kernels fused** (ops_hc_post_dot, ops_hc_mix_pre_rms; test_fuse_gpu): post and the
  next mixes' dot one launch below a tile of tokens - a block a (part, token) computing the part's streams as
  hc_post_kernel's thread does, keeping them in LDS and dotting them as hc_dot_few_kernel's thread does (its loads in
  flight, its FMAs in order); the mixes and the pre-norm one launch - independent (the norm's pre is a mix before:
  the attention's the last layer's FFN mix, the FFN's this layer's attention mix), the block's first wave the mixes,
  a barrier (for a caller whose pre is the mix's own), then the norm. 3 launches a layer fewer (1,616 -> 1,497 a
  token). test_fuse_gpu: 1, 3, 9 and 70 tokens (70: the two launches), x16 or not, the pre another's or the mix's
  own - the bits; the dot reversed, the barrier gone - each fails it. alone: 8.9 -> 5.4 us, 9.5 -> 6.9 us. first
  without the dot's loads in flight it was slower than the two (20.5 against 14.4 us a call in decode). in decode
  the hc kernels 2.37 -> 2.29 ms a token, the gaps under 5 us 3.40 -> 3.15: ~0.3 ms (~0.5%); interleaved fresh runs
  16.24 against 16.41 tok/s (three rounds), within their spread. the streams and fingerprints the same.
- **the greedy pick on the GPU** (forward_greedy, ops_argmax): the token's end had the bench copying a row of
  logits (129,280 floats) to the host and scanning it. ops_argmax: a block a row, the greatest value and the lowest
  index among equals - an order-free choice, the first maximum a scan finds (-0 and +0 equal); -1 for a row with a NaN,
  which forward_greedy refuses; rows past what the last step's head computed refused (vocab_rows: the last sub-batch's,
  0 when it ran none). test_argmax_gpu (a vocabulary's length, a tie, -0 / +0, all -inf, a NaN; ties to the higher
  index fails it); test_model_gpu: at every position forward_greedy the first maximum of forward_logits' row, a second
  row refused. the bench's picks then forward_greedy's (and a verify's rows one call): plain 16.7 / 15.6 / 15.6 and
  16.7 / 15.4 / 15.4 tok/s against 16.6 / 15.4 / 15.2 (a first run, cold, 14.1 / 10.6 / 7.4 left out) - ~+1%;
  drafted 29.8 / 21.9 / 31.5 (27.7) against 29.5 / 21.2 / 31.3 (27.3) - ~+1.5%, 94% of maya's DSpark (29.5). the
  same streams.
- **prompts, and text a drafter knows** (2026-11-01; ours ranked with forward_greedy; maya's nodraft config for the
  prompts, its DSpark config for the drafts; each engine's first long prompt after a short warm-up, maya a fresh
  process for each; scratch `drive_ids.py`):
  - prompts (the GPL-3's text, the first 2,048 and 8,192 tokens of a summarize request): 2K - maya 236 / 242 tok/s,
    ours 202-255 the first in a process (283-300 the second); 8K - maya 377 / 394 (its chunks of 4,096), ours at
    2,048 a step and 106 GiB 406 / 394, and at 8,192 a step (the experts read once for all four sub-batches; its
    buffers take the budget to 92 GiB) 554 / 523 - ~40% past maya. (the bench's own error first: max_ctx 4,096
    refused the 8K prompt, and its last row past a step of 2,048 is the last sub-batch's - forward_greedy refused
    the other row, loud.)
  - drafted, text a drafter knows: a CSV of 15 rows to a JSON array - ours 35.7 / 35.2 tok/s, maya 35.8 / 38.2; a
    class of 12 fields' getters and setters - ours 38.8 / 38.7, maya 29.9 / 29.2. (a first run warmed up on the CSV
    prompt itself gave 50.7 / 52.1: the resident set had followed that very answer - the correction above, again;
    left out.)
- **Engram's rows read from the step's start** (2026-11-01; rowread_start / rowread_wait, fwd_engram_issue): a
  fresh trace (the second question, after the greedy picks) showed gaps of ~1.55 ms after a layer's hc_post, 1.5 a
  token (~2.7 ms): the Engram layers' (1 and 14) rows read synchronously when the host reached the layer, the GPU
  idle under the reads. maya issues them at the token's start (its STAT: engram_ms 0.42-0.56 a token). the rows are
  the tokens' alone - known once the step's tokens are placed - so every sub-batch's rows for every Engram layer now
  go to the readers in one batch then (into the stage one after another), and the first layer that needs them
  waits; a step that failed, or stopped before them, has its batch finished at the next start. (DeepSeek-V4.1's
  Engram layers are before dec, so no compacted token is read: refused otherwise.) test_rowread: start, the caller's
  work, wait - every row; one batch at a time; a short row through the wait; destroyed at once after a start, 2,000
  times, every row read (the destroy's wait left out fails it - a first version of the test, destroying after the
  rows were long read, did not). the gaps 2.77 -> 0.68 ms a token. interleaved fresh runs, the three questions after
  an unrelated warm-up (tools/bench/prompts.py's): 16.1 / 16.5 / 16.0, 16.2 / 16.2 / 16.1, 15.9 / 15.9 / 15.7 tok/s
  (16.07) against 15.8 / 15.8 / 15.6, 15.5 / 15.7 / 15.6, 16.0 / 15.8 / 15.5 (15.70) - +2.3%, the streams the same
  bits. (a correction: the plain numbers above warmed up on the first question itself, which put it ~1 tok/s high;
  after an unrelated warm-up, as maya's bench, the plain baseline was ~15.7.)
  - **and the drafted numbers, corrected the same way**: the drafted runs above (26.7, then 27.7 tok/s, "91-94% of
    maya") also warmed up on the first question. after the unrelated warm-up (four runs; the first cold after the
    sanitizers' rebuild, 17.3 / 16.2 / 23.2, left out): 23.5 / 20.3 / 28.4, 25.0 / 20.8 / 29.0, 25.4 / 20.8 / 29.3 -
    ~25.1 tok/s at steady state, ~85% of maya's DSpark (29.5, its own warm-up an unrelated "Say hello"). the same
    build warmed on the first question: 29.0 / 20.8 / 29.8 - the first question ~4 tok/s high, the others near. the
    README's table takes the corrected numbers; the prompts and the repetitive questions (warmed up on the first
    question, unlike them) stand.
- **a verify's experts in GPU memory first** (2026-11-01; hip_lane.c's entries): drafted, against maya on the same
  question (the second; the bench's draft / verify timers, maya's STAT draft_ms / verify_ms): the same rounds (111 /
  104) and drafting (1,385 / 1,035 ms) - its verifying 10,469 ms against 7,416. over the whole answer (rocprofv3, both
  engines): the GPU's work near (ours 9.10 s with the drafter's, maya's 8.56 beside 0.92 of its CPU lane's spin), the
  idle ours 3.15 s against 0.68 - a round 21.4 ms waiting on reads (11 a round, ~1.9 ms each): a verify of ~2.6 tokens
  picks more experts a layer, more of them streamed, and the host waited on the first one before it launched any of
  the layer's. the CPU half instead (12 threads) slower still: 21.5 / 20.5 / 26.3, 23.6 / 19.8 / 26.4 against 25.3 /
  21.5 / 31.8, 25.8 / 21.3 / 31.2 (a verify's expert of several tokens is the CPU's slow case). now the entries in GPU
  memory (resident, or read into the pool) launch first - gate and up, the activations to int8, down - then the host
  waits for the reading ones, sends their pointers and launches them (x to int8 again between: the ready ones'
  activations took its buffer - a first version without it failed test_lane_gpu, the budgets' bits apart). every row
  its own sums, ye's sum unchanged: the same bits (test_lane_gpu, test_drafter_gpu, the fingerprints). drafted 26.6
  / 22.0 / 32.6 and 27.8 / 22.0 / 32.5 (27.25) against 25.2 / 20.8 / 29.3 (a first run, cold, 18.1 / 16.2 / 24.8,
  left out) - +8.6%, ~92% of maya's DSpark (29.5); the verifying 9.2 -> 8.3-8.7 s (the first question), 8.0 -> 7.1
  (the third). plain 15.93 against 15.83 (a decode step's ready experts are little to hide a read behind: as before).
- **the experts' kernels, tuned to their limit** (2026-11-01; scratch `kbench.hip`: q8_gate_up and q8_group_tok on a
  layer's real experts, 6 a launch, cycled through 64 so they come from memory): alone, gate and up 193 / 210 / 213 /
  215 GB/s (IQ1_M, IQ2_XXS, IQ2_XS layers), down 164 / 173 / 183 - the memory's ~230 near for gate and up. in
  decode the same launches run ~8% slower (186.6 against 173.6 us, IQ2_XXS: the token's other kernels in the
  caches). maya's per launch in its decode: down even (97.6 against our 103.5 us, IQ1_M), gate and up ~13% faster
  (163 / 152 / 181 against 186.6 / 173.4 / 212.2). tried, the same bits: R rows a lane group in the down (their
  loads in flight together) - R 2 164 -> 158-180, R 4 slower still; the IQ2s' grids and signs in LDS (a lane each
  its own index) for gate and up - 1-2% alone (173.6 -> 171.4, 192.2 -> 188.8 us), not kept (its plumbing for less
  than a decode's spread). what is left of the gap is the cache's, not the kernel's.

## Engram's reads (measured, 2026-10-29)

a step reads each token's 24 rows of 144 B for each of the 2 Engram layers: **98,304 random reads** a 2,048-token
step, in a 110 GB file the page cache mostly does not hold. scratch `egread.c`, random rows of the Engram file:

| threads | reads/s | a step's rows |
| ---: | ---: | ---: |
| 1 | 16,700 | ~5.9 s |
| 4 | 87,000 | ~1.1 s |
| 16 | 297,000 | ~0.33 s |
| **64** | **832,000** | **~0.12 s** |
| 128 | 870,000 | ~0.11 s |

so `rowread.h`: 64 workers that live for the forward's life, a layer's rows handed to them at once (16 a take).
(fixed 2026-10-30, found by `make tsan`: a worker woken for a batch already done was still reading its fields when
the next call wrote them - harmless while it took no row, a wrong read had it taken one. a call now waits for every
worker to be out of the last batch first; test_rowread's 20,000 calls of a row or two catch it 5 runs of 5 without.)

## the experts' matmul (measured, 2026-10-29)

a real-text 2048-token step: a layer's ~306 experts, 54% of them one tile of 16 tokens, 15% two, 15% up to four, 17%
more (the hottest ~1100 tokens). each block decodes a 16-row slab once for its column tiles; decode and WMMA issue on
the same SIMD, so the floor is their sum (a real layer's gate: ~8.5 ms of decode, ~6.5 of WMMA). what moved it:

- **a launch a run of the same column tiles** (`mm_col_tiles`): one launch took its tiles from the hottest expert,
  so every one-tile expert ran the 8-tile kernel (164 VGPRs, fewer waves): 37% slower for it. 290 -> 294 tok/s.
- **IQ2's f16 decode**: each |value| rounded, the sign one xor a pair of halves (rounding to nearest is symmetric) -
  the decode's VALU 268 -> 172 a slab, the same bits (`test_quant_gpu`: every value gguf-py's, rounded).
- **the shape**: 16 waves of 64-value slabs ran 5 slabs a wave over 5120 columns, then a 16-way sum through LDS a
  tile (the counters: waves 52-76% waiting, 14% at the barrier). 4 waves of 128: a real layer's experts 17-31%
  faster, a decode token 74.0 -> 71.6 ms, a 4096-token prompt ~294 -> ~314 tok/s (interleaved runs, medians). a
  shape is a type's for every token count: its K split is the sums' order.
- not it: prefetching the next slab's raw words (no gain at one tile, slower at more), global instead of flat loads
  (none), the WMMAs' order (only 8 tiles, -12%). the activations' reloads (a 16-row block reads its tokens' x again)
  are ~23% at 8 tiles.
- **the dense Q5_K matrices** (q_b, wo_a, the shared expert's gate and up; ~18% of a pass): at 2048 tokens 19-24
  TFLOPS, the waves ~80% waiting - each tile's x loaded, then waited for, then its WMMAs, eight round trips a slab.
  with every tile real, the next tile's x now loads under this one's WMMAs (the same bits): wo_a 7.24 -> 5.69 ms, a
  4096-token prompt ~322 -> ~328 tok/s. only for slabs of few fragments (`kPipe`: G <= 2) - the IQ experts' 8 a tile
  doubled is 64 more VGPRs, a real layer 15.2 -> 22.0 ms. measured and not taken: Q5_K at 4 waves of 64 (q_b 8.75 ->
  7.55 ms, but a decode token +0.5 ms, and wo_a's gain the pipelining's already); 2 or 4 row tiles a block, each x
  for 2-4 WMMAs (the same bits, no faster); 16 column tiles (registers: slower).
- q_b (1280 -> 32768) is its own case: 5 slabs a wave, 268 MB of y a step, its weights read again by each of the 16
  token blocks; not the epilogue (without the cross-wave sum it was slower). open.
- found on the way: the compiler fused decode's last product and the f16 rounding into `v_fma_mixlo_f16` (a * b + 0,
  rounded once): +0 for -0, and Q6_K's 25-bit products not round(round(x)) - the matmul's Q6_K weights were never
  quite gguf-py's rounded. an empty asm keeps the two roundings (not volatile: a volatile one cost a decode token 11
  ms).

## determinism (operator, 2026-10-28)

maya's prompt path is not run-to-run deterministic on this box: two runs of the bar's maya-ds4 on the same 32 real
tokens (`~/osmos-oracle`, `dumpcmp.py layers`) part from layer 0 (worst 1.1e-8 at position 8) and grow - layer
10 median 1.3% (worst 18%), layers 30-38 median 4-7% - to logits KL 2.5e-3 mean, 1.4e-2 max, the argmax the same at
32 of 33 positions (the 4 greedy tokens the same). osmos diverges from maya here:

1. **run-to-run determinism - a rule.** the same request on the same build gives the same bits, every run: no
   floating-point atomics, a fixed reduction order in every kernel, hipBLASLt solutions taken only where
   deterministic (no atomic split-K), no CPU lane (the pool pins what the GPU reads). tested: two runs under different
   thread timing and load, every dump record and every logit bit for bit.
2. **schedule invariance - the target.** a request's answer does not depend on how the scheduler served it: its
   prompt read whole or in pieces of any size, alone or beside other conversations, DSpark drafting or not. so every
   kernel computes a row the same way whatever the batch or chunk around it (a row's tiling and reduction fixed by
   its own shape, never by T). then libevt's policies are correct by construction: no policy can change an answer.
   tested as a property (random piece sizes, random interleavings, against the request alone). its cost is
   **unmeasured**: measured on the bar, and if it costs more than scheduling gains, it is a mode, said so.

## the oracle (updated 2026-10-28)

- **numerics: maya's torch reference**, deterministic F32, sharing no engine code - `oracle/ref.py` and
  `oracle/ref_gguf.py`, copied from maya (MIT) with their attribution, run in `.oracle-venv` (CPU torch: a tool,
  never the runtime). fixed here: maya's `ref_gguf.py` reads Engram rows as Q6_K or MXFP8 only, and this model's are
  **IQ4_NL** (144 B a row) - read as MXFP8 they would be silently wrong. the weights' types it covers through gguf-py
  (IQ1_M, IQ2_XXS, IQ2_XS, Q5_K, Q6_K, Q8_0, IQ4_NL, BF16: checked).
- **measured, the first 8 positions of 32 real tokens** (`~/osmos-oracle`: `ref_gguf.py --dev cpu`, 334 s for 8
  tokens): KL(reference || maya) 0.0002-0.018 a position, maya against itself 0-0.0057; the argmax the reference's at
  7 of 8 (position 6: 67 against 75). osmos's numerics target: bit for bit run to run, and at least as close to
  the reference as maya is (int8 activations and FP16 prompt GEMMs put maya a few times its own spread away).
- fixed to read this model, besides the Engram rows (each `# osmos:` in `oracle/ref_gguf.py`): the embedding is
  Q5_K, not Q8_0; the Engram gate is `q_weight` and `k_weight`, not folded. maya's `ref_gguf.py` would have read the
  Engram rows wrong silently and refused the other two; all three are fixes to offer maya.
- **the bar and a sanity check: maya-ds4's dumps** - `DS4_DUMP_L` (every layer's residual streams), `DS4_DUMP_R`
  (routing), `DS4_DUMP_Y` (expert sets), `--dump-logits`. osmos writes the same records (`dumpcmp.py` unchanged);
  against maya it must stay within maya's own run-to-run spread, measured per layer.

## splash's bets, and what each is worth here

splash (Apache-2.0, Apple silicon) - read from its README and docs.

| splash | on the Halo | evidence | milestone 1? |
| --- | --- | --- | --- |
| DFlash2 drafts every model | DeepSeek's own DSpark drafter (and DFlash2 for GLM, #628) | DSpark 22.3 vs 19.6 tok/s here | **yes**: keep |
| precompiled fused GPU kernels | Maya's HIP kernels (MIT) incl. #643's fused int8 experts | +9-10% prompt here | **yes**: reuse |
| the Neural Engine helps the prompt | XDNA 2 NPU | no NPU runtime loads 1-2-bit weights; measured NPU prefill ~3-4x below the 8060S on gpt-oss-20b; running both costs 15-19% on shared memory bandwidth (third-party measurements) | **no**: park. later candidates: the drafter, or the sparse indexer, if measured to pay |
| automatic memory planning | a planner for the one pool: expert residency vs the page cache vs KV vs kept conversations | the 140 GB > 125 GB fact above | **yes**: the core |
| batches concurrent requests | libevt: a piece each, answers in the gaps (#557 / #587) | 4.8x first token on rig traffic (3 GPUs); **unmeasured here** | **yes**: the core |
| SSD KV cache | #356's conversation slots (RAM, then the folder) | 7x first token (3 GPUs); 37 s vs 64 s here (a tester) | **yes**: reuse |
| MoE experts stream from the SSD | the flow (in place, GPU-paced) | 29 GB a 9.5K prompt here | **yes**: measure first, then plan |
| one command, OpenAI API | rig's `command` / `port` / `places` | | **yes** |

## decisions (operator, 2026-10-28)

- **written fresh**, as compact as it can be: one model, one machine (gfx1151, one APU, unified memory), one quant
  family (the GGUF's IQ formats), no CUDA, no multi-GPU, no tensor parallel, no Windows. maya's DeepSeek engine is
  ~21K lines (`ds4_model.cu` 18,463, `ds4_main.cpp` 2,499) for all of those; the size this one needs is estimated
  in "the model" below once the forward pass is inventoried.
- **one binary.** it serves the OpenAI API itself (no python server in front).
- **the bar: maya v1.1.36 + #643 + #587**, on this box.
- **the harness is maya's own**: `tools/ds4/agent_bench.py` and `tools/ds4/parallel_test.py` (#557 / #587), unchanged.
- **C for the host code**, libevt's style (Allman braces, 2-space indent, `Type` / `module_verb`, notes on each
  function in a block after the header's `#endif`), and libtrdr's `scope.md` memory model: every type has
  `type_create` / `type_destroy`; ownership is a tree - a component frees what its scope allocated and never what it
  borrowed; a constructor that fails releases what it took and returns NULL; `destroy` takes NULL. HIP C++ only for
  the kernels, behind a C interface.
- **no leaks, no faults, checked**: every host test runs plain and under ASan + LeakSanitizer + UBSan (`make asan`) and
  ThreadSanitizer (`make tsan`); the device code stays behind the C interface so the host's tests need no GPU.

what is ported and what is new (operator, 2026-10-28):

- **the math is ported exactly**, from the spec - maya's torch oracle `tools/ds4/ref.py` (~250 lines, the whole
  forward), not maya's CUDA. the FP8 / FP4 roundings, the router's F32 order, Sinkhorn, the indexer's ties, the lagged
  pre-mix are the model; "inspired" there is quietly worse answers.
- **maya is the oracle**: a layer is done when its outputs match maya's on the same inputs (`DS4_DUMP_H/R/Y`,
  `--dump-logits`, `compare.py`), not when the perplexity looks right.
- **the kernels are new**, for gfx1151 only, built on what was measured here: int8 WMMA with the decode fused beats the
  FP16 tiles; those tiles are occupancy-bound, not barrier-bound; the grid size depends on the quant type; hipBLASLt
  solution ids belong to a build and are tuned on this box.
- **the runtime is new**: one memory pool, not maya's VRAM / RAM / PCIe tiers (~5,500 lines for discrete cards); the
  scheduling is #557 / #587's on libevt.

## what the bar says about this machine

the operator's 3-GPU split runs this model at ~80 tok/s decode and ~1,500 tok/s prompt; this box at ~28 / ~470
(above): ~3x on both, and agent_bench's wall is 2.7x (514.8 / 190.5 s). maya's scheduling behaves here as there; the
gap is the hardware. so:

- **decode** is bandwidth-bound here (~7.5 GB a token at ~200 GB/s, measured above): the levers are DSpark's
  acceptance and fewer bytes a token, not a faster loop.
- **where a runtime for this box can win**: the memory tiers (the non-resident experts read in place instead of
  copied through a staging ring at 1.4 GB/s - **measured 2026-10-29: in place stalls a long prompt for minutes**;
  copies straight from the files at the SSD's speed instead, "the memory, revised"), prompt kernels for this GPU, and
  scheduling tuned to one APU. those show in first token and turn done - what agent_bench measures.

## the scheduler

libevt (`~/Projects/libevt`, C, MIT, the operator's): one consumer, a total `(priority, id)` order, `own` (a resource
alone once the shared work out on it is back) and `cap` (n slots). its line: libtrdr (C) -> rig's `evt` (Go) ->
libevt (C); maya's DeepSeek serve loop runs a C++ port of it (#557 / #587).

| | ops/s | source |
| --- | ---: | --- |
| libtrdr, C, one core, empty closures | 10M | the operator |
| rig's `evt`, Go | > 300K | the operator |
| libevt | **unmeasured** | to measure at the scheduler step: empty contexts one core; 8 producers; idle wake-up |

the budget it has to fit: a token is ~35 ms here, so 10 us an event would be ~0.03% of one.

## the harness interface

`agent_bench` and `parallel_test` drive an engine over its stdin / stdout, token ids only - no tokenizer, no HTTP -
so they time the engine alone, the same way for both. the binary speaks that protocol (`--serve-lines`) beside its
HTTP API, and the reference is measured through the same harness:

- started as `<exe> <args> --serve`; ready when it prints `READY ... multi=<N>`.
- in: `GEN <max_new> rid=<r> spec=<0|1> <id,id,...>`, `STOP <rid>`, `QUIT`.
- out: `T <rid> <token>` per token, `PP <rid> ...` (prompt progress), `DONE <rid> <generated> <prompt> <ms> <ms>
  <finish> ... <reused>` (field 9), `ERR <rid> <reason>`; `STAT` / `NOTE` / `INFO` / `VRAM` lines; `FATAL <reason>`
  and an exit when a failure left the GPU unusable or no new sequence could be made (0.6.1: before, every request
  after a kernel's fault answered `ERR` while the process stayed up).
- the exact field list is taken from maya's `ds4_main.cpp` at schema time.

## UD-IQ1_M: the repack (inventory, 2026-11-02)

the operator's call: run unsloth's `DeepSeek-V4.1-Flash-1017-GGUF` UD-IQ1_M, a better quant at about the same size.
maya's scorer puts it at **KLD 0.198, 90.3% the same top token** as the original (`maya.py`, its `gguf-iq1_m` text;
the scale of its Q8 0.047, UD-IQ3_S 0.061, Maya-S 0.119). GSQ-RCO has no number on that scale: **the gap is
unmeasured**. the first step is both through the oracle on the same tokens (`compare.py`: KL, top-1), before any kernel.

read from the 5 shards' tensor directories and metadata only (`~/Models/ds1017/UD-IQ1_M`, shards 2-5 mid-download;
a GGUF's directory is at its start, no tensor data read). nothing was run.

### what changes

| part | GSQ-RCO (built for) | UD-IQ1_M | here |
| --- | --- | --- | --- |
| experts gate / up | IQ1_M 16, IQ2_XXS 17, IQ2_XS 7 | **IQ1_S 20**, IQ2_XXS 18, IQ2_XS 2 | IQ1_S new |
| experts down | IQ1_M 28, IQ2_XXS 8, IQ2_XS 4 | IQ2_XXS 15, **IQ2_S 10**, IQ2_XS 10, **IQ1_S 5** | IQ2_S, IQ1_S new |
| shared experts | | Q8_0 (27 layers), Q5_K (13) | have |
| attention q / kv / output, head | | Q6_K | have |
| compressors, indexer | BF16 | BF16 | have |
| embedding | Q5_K | Q8_0 | have |
| Engram tables | `engram_embd` a layer, IQ4_NL, own GGUF | one `per_layer_token_embd` [256, 768,022,850], IQ4_NL, in the backbone | the slicing new |
| Engram kv | `engram_wkv` Q5_K | `engram_kv` [6144, 25600] Q6_K | have (the name new) |
| Engram gate | `engram_q`, `engram_k` BF16 | `engram_gate` [5120, 4] F32, q·k folded | the folded form new |
| Engram hash | I32 / I64 tensors | `ple.*` metadata | the reader new |
| DSpark | maya's pack | not in the files (40 blocks; `dspark.*` metadata only) | maya's pack, as now |

despite the name there is **no IQ1_M** in it: its 1-bit experts are IQ1_S.

**the sizes**: experts 132.2 GB (IQ2_XXS 59.6, IQ1_S 39.8, IQ2_XS 18.3, IQ2_S 14.5), against GSQ-RCO's ~132 GB; the
Engram tables 110.6 GB (768,022,850 rows of 144 B), as before. the budget picture is unchanged in total; per layer it
is not, so the pick profile and the budget numbers do not carry over.

### the work, by part

1. **IQ1_S** (`block_iq1_s`: f16 `d`, `qs[32]`, `qh[8]` u16; 50 B a block of 256, 1.5625 bpw). `qh` carries a group
   of 32's high index bits (3 for each 8), its 3-bit scale (`d * (2s + 1)`) and the delta's sign. the grid is
   `kIq1sGrid`, already generated (`tools/gen_grids.py` asserts IQ1_M and IQ1_S share it). the lane's contract
   (`kernels/lane.h`) extends as IQ1_M's: integer dot products on the grid's values, the delta as a separate term,
   one scale a group of 32 instead of IQ1_M's packed ones. three places, as every expert type: the GPU decoder
   (`kernels/quant.h`), the int8 expert kernels (`mm`, `q8`), the CPU lane (`src/cpu/expert.c`).
2. **IQ2_S** (`block_iq2_s`: f16 `d`, `qs[64]`, `qh[8]`, `scales[8]`; 82 B, 2.5625 bpw). `qs`'s first 32 bytes are the
   index's low 8 bits, the last 32 the **signs, stored** (not `kKsigns`); `qh` 2 high bits for each 8; a 4-bit scale
   for each 16. its grid is its own: `kIq2sGrid` (1024 entries) to add to `gen_grids.py`; its values are the other
   IQ2s' (0x08 / 0x19 / 0x2b). the same three places.
3. **the metadata's spelling.** 17 keys `weights_geo.c` reads are not in this file:
   `attention.candidate_{block_size,source_layer_id,topk_blocks}`, `dspark_target_layer_ids`,
   `{index,kv}_source_layer_ids`, `expert_scoring_func`, `engram.{present,file,source,layer_ids,num_embeddings}`,
   `engram_{compressed_vocab_size,head_dim,max_ngram_size,n_heads,pad_token_id}`. most are llama.cpp's newer names
   for the same values (maya's `pack_gguf.py` `NEWER_KEYS` maps them: `attention.indexer.candidate_source_layer`,
   `attention.kv_source_layers`, `dspark.target_layers`, ...). one geometry, two spellings read into it at the load
   seam - not a second geometry.
   - `expert_scoring_func` "sqrtsoftplus" is absent; the file has `expert_gating_func = 4`. **checked** (2026-11-03):
     llama.cpp's `llama_expert_gating_func_type` at `272aad8b` (maya's vendored ref) has `SQRT_SOFTPLUS = 4`
     (`src/llama-hparams.h`). the gating func is the field read; the scoring text, where present, must agree; any other
     value refuses.
   - the Engram hash from `ple.*` (maya's `ple_to_engram`): `ple.layers` [1, 14], `ple.ngram_size` 4,
     `ple.heads_per_ngram` 8, `ple.layer_multipliers` (8: 2 layers x 4), `ple.head_vocab_sizes` (the primes, 48: 2
     layers x 24 columns), `ple.head_offsets` counted **across** both layers' tables (a layer's own: minus its first).
     a layer's rows: its last offset + last size - its first offset; head_dim from `embedding_length_per_layer_input`
     (256). `engram.token_map` (129,280 ids), `engram.pad_token_id` 2, `engram.compressed_vocab_size` 99,092 are
     metadata, not tensors. **checked against `engram_hash.py`'s derivation** (`10007 * layer` seeds, primes above
     `engram.vocab_size - 1`): the 8 multipliers equal, the primes' first 6 equal, the derived rows 384,006,168 +
     384,016,682 = 768,022,850, the tensor's. the reader checks the same at load: a mismatch refuses.
   - `engram.file` / `engram.source`: there is no second file; the tables are the backbone's.
4. **the Engram tables in one tensor.** each layer's table is a row range of `per_layer_token_embd`, the layers' in
   `ple.layers` order (maya's `split_ple`: the same bytes, read in place). `rowread.h` reads in place already; only a
   layer's base offset changes. the layers' rows must sum to the tensor's 768,022,850, or the load refuses.
5. **the folded gate.** `engram_gate` is q·k as F32. a product of two BF16 values is exact in F32 (8-bit
   significands, 16-bit product), so if the converter multiplied in F32 the folded weight is GSQ-RCO's q·k bit for
   bit - **unverified** (no GSQ-RCO file on this unit). whether the old bits carry over also depends on the kernel's
   order (`h·q·k` as `(h·q)·k` rounds differently from `h·(q·k)`). either way the guarantee is a model's own and holds.
6. **DSpark** is not in the GGUF: `dspark.bin` / `dspark.json` from maya's pack, as now. correctness does not depend
   on it (every draft is verified); its acceptance on this backbone is to measure.
7. **the pick profile** recounted (`forward_picks` on the calibration text) and the budget re-measured.
8. **the oracle.** gguf-py decodes IQ1_S and IQ2_S (`quants.py`), so `ref_gguf.py`'s weights are covered; its
   `# osmos:` fixes need the UD spellings: embedding Q8_0, the gate folded, the tables sliced from
   `per_layer_token_embd`. a new reference dump for `test_model_gpu`.
9. **the paths.** the tests look in `~/models/ds1017`; the files are in `~/Models/ds1017/UD-IQ1_M`.

### the order

1. the quality, measured (the oracle, both quants, the same tokens) - it decides whether the rest is worth doing.
2. schema: the geometry read from either spelling; the two types' ids in the type tables.
3. tests that fail first: IQ1_S and IQ2_S decoded against gguf-py on real blocks, with mutations (a sign bit, the
   delta's sign, a scale nibble) that must fail them; the CPU lane's bits equal the GPU's for both; the geometry read
   from the UD file equal to a hand-written one; the Engram row ranges' sum checked; the fingerprints across batching,
   budget, drafting and CPU / GPU on the new model.
4. the kernels, then the numbers against maya on this file (maya runs it: `--ds4-quant gguf-iq1_m`).

### the box

this is the second unit: **all 16 cores online** (the protocol's "core 1 offline" was the first unit's). the bar is
re-measured here before any comparison.

## another pack, another model: what to generalize (plan, 2026-11-03)

the operator's question: does a second quant pack (UD-IQ1_M, the Coder) or a second model (GLM-5.3, `ox-alpha`) need
the code generalized first. the answer: the quant types yes, the model no.

### what a second pack touches today

- **a type is spelled four times**: weights.c's enum, `quant::k*` (`kernels/quant.h`), `GGUF_*` (`src/cpu/expert.c`),
  `LANE_Q8_*` (`kernels/lane.h`). 15 `switch` on a type (`mm.hip` 4, `mv.hip` 3, `quant.hip` 3, `q8.hip` 2, `ops.hip`
  1, `src/cpu/expert.c` 1, `src/cpu/q8.c` 1); four lists of what a path takes (`mm_known`, `quant_known`,
  `cpu_mv_known`, `lane_q8_type`); block bytes written inline (`src/cpu/q8.c`: 66 / 74 / 56). a new type is edits in
  about a dozen files, and nothing says one was missed.
- **roles pin GSQ-RCO's types**, not what the kernels run: `token_embd` Q5_K, `attn_output_b` Q6_K, experts
  `IQ1_M|IQ2_XXS|IQ2_XS`. UD's embedding is Q8_0 and the Coder's `attn_output_b` Q5_K: each refused, on a type every
  path already runs.
- **the metadata has one spelling** (`deepseek41.*` as maya's pack writes it).
- the expert count is metadata everywhere (`OPS_MAX_EXPERTS` 1024): 192 needs nothing.
- `mem/`, the kernels and the lane name DeepSeek only in comments.

### the plan

1. **one type table.** each ggml type this build runs, once: its id, a block's elements and bytes, the paths that take
   it (GPU decode, matvec, int8 matmul, the CPU lane). the four enums, the known-lists and the inline sizes become
   projections of it; a test fails when a path the table names has no case for a type. a pure refactor: the
   fingerprints before and after equal, the proof nothing moved.
2. **roles by capability.** a role names the path it is read by (dense matvec, an expert's int8 matmul, an Engram row
   read) and the shape; the loader takes any type the table gives that path. a type no path takes still refuses, the
   role and the type named. shapes stay pinned.
3. **one geometry, two spellings.** an alias table at the load seam: maya's names and llama.cpp's newer ones for each
   field. read once; both present and unequal refuses; derived values (the Engram vocab sizes, a layer's rows)
   computed and checked against the file's, as the UD section's item 3.
4. **the model stays one.** no model interface until a second model is built. GLM-5.3 (`glm5-next`: 34 KDA
   linear-attention layers, 12 MLA + indexer, 288 experts top-8 sigmoid, nextn MTP, no Engram) would share the type
   table, the memory and the expert kernels, not the forward pass; an interface drawn now, from one model, would be
   drawn wrong. what is free now: the DeepSeek-specific code under one name (`model/deepseek41/` when it moves), the
   gating function a geometry field rather than a constant in the router.

### the Coder first (read 2026-11-03, download complete)

`Abiray/DeepSeek-V4.1-Flash-1017-Uncensored-GSQ-RCO-Coder-GGUF`, `~/Models/ds1017-coder`: 192 experts (pruned), 6
used; backbone shards 1-5 72.1 GB, Engram shard 6 110.6 GB, an mmproj (not read).

| part | the Coder | needs |
| --- | --- | --- |
| experts | IQ1_M / IQ2_XXS / IQ2_XS, GSQ-RCO's mix | nothing new |
| metadata | llama.cpp's newer spelling (`attention.kv_source_layers`, `attention.indexer.source_layers`, `attention.indexer.candidate_{source_layer,top_k_blocks,block_size}`); gating func 4, no scoring text; the hash in `ple.*` | plan 3 |
| Engram tables | one `per_layer_token_embd` IQ4_NL [256, 768,022,850] in shard 6, as UD's | UD item 4 |
| Engram gate / kv | `engram_gate` F32 [5120, 4] folded; `engram_kv` Q5_K (UD's Q6_K) | UD item 5 |
| `attn_output_b` | Q5_K (pinned Q6_K) | plan 2 |
| `exp_probs_b_vl.bias` | F32 [192], all 40 layers (UD has it too) | a role, checked, not read |

`exp_probs_b_vl` is the router's bias for image tokens: llama.cpp's `deepseek41.cpp` uses it only for a batch of
embeddings. this build runs text, so it is a role whose shape is checked and whose bytes are never read, not an
exception to "a tensor this build does not know".

the Coder is UD's items 3-5 without items 1-2: the half of the repack that needs no kernel, on a model whose
backbone fits in GPU memory whole. UD then adds IQ1_S and IQ2_S to a load path already proven. its quality is as
unmeasured as UD's: pruned to 192 experts, it goes through the oracle the same way.

### the order, revised (operator, 2026-11-03)

the operator's call: **UD-IQ1_M first** (the quant most people want), **the GSQ-RCO path kept**. the Coder is off this
box, and the GSQ-RCO set never was on it (`~/models/ds1017` absent: every model test skips here, exit 77). so:

- **the GSQ-RCO path is kept, not proven end to end here.** its types stay in the table; the CPU tests (each type's
  bits on generated blocks: `test_cpu_q8`, `test_cpu_lane`) and the GPU kernel tests that need no model hold it. its
  fingerprints wait for its files (ISTA-DASLab `cb02422c`, 249 GB, a download the operator has not asked for). said,
  not assumed: a refactor here is proven by the kernel tests, not by the model's fingerprints.
- **UD-IQ1_M is proven against the oracle and maya**, as the UD section's order: gguf-py decodes IQ1_S and IQ2_S
  (the oracle's weights), maya runs this file (`maya-ds4-hip.json`, its dumps the bar and the sanity check).

1. schema: the type table (`include/osmos/model/qtype.h`): each type once, its id, a block's values and bytes, the
   paths that read it. tests: each path the table names takes the type (a GPU call on a block of it is not refused),
   and every table today agrees with it - a mutation (a path named, its case removed) must fail them.
2. the projection: `gguf.c`'s sizes, `weights.c`'s enum and masks, `quant::Type`, the lane's and the CPU's ids, the
   known-lists from the table. the kernel tests unchanged, the CPU lane's bits unchanged.
   **done (2026-11-03)**: the kernel tests on real blocks skip here (they read ds1017), so the proof is the build's:
   every kernel's GPU code (`.hip_fatbin`: mv, mm, q8, quant, ops, attn, sparse_attn, round) byte for byte the
   commit before's, and every host object's `.text` the same but three, each changed by design and tested -
   `gguf.o` (sizes from the table: test_qtype's sweep, test_gguf), `quant.o` and `mm.o` (`quant_known`, `mm_known` the
   table's: test_qtype_gpu's sweep calls the kernels). `weights.o` the same bytes: its rename proven where test_weights
   skips. left as they are: the kernels' own `switch`es (a case each type; test_qtype_gpu finds one missing), Q5_KR
   (the forward's repack, no file's type) and `DECODE`'s fall-through to IQ1_M in `src/cpu/q8.c` (a new type there
   needs its own arm).
3. IQ1_S and IQ2_S: rows in the table, then their decoders against gguf-py on real blocks of the UD file, the lane's
   contract for both, the CPU lane's bits the GPU's.
   **done (2026-11-03)**: `kIq2sGrid` from gguf-py (`gen_grids.py`; the file regenerated byte for byte first), the
   rows (IQ1_S 19, 50 B; IQ2_S 22, 82 B), each path: the decode, the matvecs, the matmul, the lane's int8 experts
   (IQ1_S IQ1_M's 8 grid +- 1 with one s and one delta sign a 32; IQ2_S IQ2_XS's with its grid and the signs stored -
   on the CPU the pair's 8 sign bytes are its negatives' mask as they are), the CPU lane's both. the tests on the UD
   file where ds1017 is not (`tests/gpu/test_model.h`): test_quant_gpu bit for bit gguf-py's on every type the table
   decodes (IQ1_S and IQ2_S 3.67 M values each; IQ1_M not checked: no UD tensor), test_mv_gpu and test_mm_gpu within
   their bounds and schedule-invariant on 17 and 11 UD matrices, test_q8_gpu the contract's bits against the host's
   replay (IQ1_S's and IQ2_S's written from gguf-py's layout, not the kernel's), test_cpu_expert_gpu,
   test_cpu_q8_gpu and test_cpu_lane_gpu the CPU's bits the GPU's on four UD layers' type mixes. 12 GPU tests run
   here, 6 before. `DECODE`'s fall-through to IQ1_M is gone: an arm a type, else abort.
   - **found**: test_cpu_q8's loop ran its first 3 types whatever the list (`i < 3`): the new two passed untested
     until it took the list's length.
   - **found**: UD's router (`ffn_gate_inp`) is **F32**, GSQ-RCO's BF16 - a role's type for step 4.
   - **to measure**: the new types' launch shapes are their sibling's (IQ1_M's, IQ2_XS's), not measured. IQ1_S is
     the slow one: an expert's matvec ~75-80 GB/s at 1 token (the IQ2s 120-137), the matmul 43-53 (the IQ2s 75-108).
4. the UD file's load: roles by path, the alias table, the Engram slices, the folded gate, `exp_probs_b_vl`.
   read 2026-11-03 from the file (all 62 `deepseek41.*` keys) and the code that reads it; four parts, in order:
   - **4a, the geometry.** one `Geometry`, each field read once from a key or its alias (maya's spelling, then
     llama.cpp's: `kv_source_layer_ids` / `attention.kv_source_layers`, `index_source_layer_ids` /
     `attention.indexer.source_layers`, `dspark_target_layer_ids` / `dspark.target_layers`,
     `attention.candidate_{topk_blocks,block_size,source_layer_id}` / `attention.indexer.candidate_{top_k_blocks,
     block_size,source_layer}`, the Engram's below); both present and unequal refuses; an integer key read at its own
     width (UD's `candidate_source_layer` is INT32, the reader asked UINT32). `expert_scoring_func`, where present,
     must be "sqrtsoftplus"; `expert_gating_func` 4 is the field. the Engram from `ple.*`: layers `ple.layers`, heads
     `ple.heads_per_ngram`, n-gram `ple.ngram_size`, head dim `embedding_length_per_layer_input`, pad
     `engram.pad_token_id`, vocabulary `engram.compressed_vocab_size`, a layer's rows its columns' span (last offset
     + last size - first offset); the Engram in the model's own files (no second Gguf, no `engram.source` to match).
     test: the UD file's geometry equal to one written by hand from the dump above; each alias pair made unequal
     refuses; a missing key of each refuses; GSQ-RCO's spelling (the same file's keys renamed in memory) gives the
     same geometry.
     **done (2026-11-03)**: `weights_geo.c`'s `lookup` (the 6 pairs; an error names both spellings), integers at any
     width, `ple_engram` (the columns must tile from 0 in order, the layers ascending; neither `ple.layers` nor
     `engram.present` refuses naming both). `test_geo` on the UD file: the geometry by hand (rows 384,006,168 +
     384,016,682), ds1017's spelling the same, 2 unequal pairs and 11 missing keys refused, gating 2 refused, an
     overlapping column refused. the compress ratios are 0 / 1 / 2 in this file and maya's pack of it alike
     (`ds4.txt`), and the reference reads them literally (`ref.py`: 1 no pooling, 2 pairs): not a code to translate.
     not proven here: ds1017's own Engram path (`engram.present`, the second file), unchanged but for the reader's
     width and the error's wording.
   - **4b, roles by path.** a role names the path that reads it (dense matvec, the experts' int8, an Engram row, a
     vector read as F32) and its shape; any type the table gives that path. UD's own roles: `engram_kv` (GSQ
     `engram_wkv`), `engram_gate` F32 [dim, hc] (GSQ `engram_q` x `engram_k`), `per_layer_token_embd` (the layers'
     tables, sliced: its rows the layers' sum), `exp_probs_b_vl` (checked, never read: image routing). the router
     F32 (GSQ BF16).
     **done (2026-11-03)**: a role names its path - MAT (`fwd_mat`: the matvec, the matmul where it has one),
     GROUPED (`mm_group` alone: wo_a), EXPERTS (by tokens and grouped), EMBED, ROWS (the Engram's decode) - or reads
     raw and names its one type (norms, biases, the hyper-connections, the gate's halves or its fold, the hash
     tensors). each form's Engram roles on its form's layers only (`ENGRAM_FILE` / `ENGRAM_OWN`, `geo.engram_own`);
     wo_a's other spelling (UD's [4096, 8192] for [4096, 1024, 8]: the same bytes); the image bias optional and not
     stored; the own form's tables `eg_slice`, each a layer's rows of per_layer_token_embd in order. found too:
     `include/osmos/gpu/quant.h`'s `QUANT_Q5_K*`, a fifth copy of a type's numbers, now the table's.
     test_weights on the UD file: every role (Q8_0 embedding, F32 router, 2-dim wo_a, IQ1_S / IQ2_S experts, the
     gate folded, the slices tiling the tensor), 7 refusals (wo_a in BF16, the folded gate in BF16, the tables a row
     long, an I32 router, IQ1_S experts called IQ2_XXS, the image bias short, engram_kv moved off its layer).
     until 4c and 4d, the own form refuses loudly where it is run: `engram_create` (the hash) and `forward_create`
     (the rows' file, the gate) say which step, rather than reading NULL.
   - **4c, the hash.** `engram_create` from the tensors (GSQ) or the metadata arrays (UD: `engram.token_map`,
     `ple.layer_multipliers`, `ple.head_vocab_sizes`, `ple.head_offsets` less each layer's first) into the one
     `Engram`, its checks unchanged. test: both readers' rows the same for the same tokens (`engram_hash.py`'s rows
     on the UD file).
     **done (2026-11-03)**: `engram.c`'s `from_meta` (the offsets less each layer's first; the map an int32 an
     entry, its length the vocabulary's); the integer reader one function, `gguf_int` (gguf.c), for it and the
     geometry. `oracle/engram_rows.py` writes the reference: the layout, primes, offsets and multipliers from
     DeepSeek's recipe (`engram_hash.py`), only the token map the file's (deriving it needs the tokenizers package);
     the recipe's primes give the file's rows (384,006,168, 384,016,682). test_engram: 64 positions (seeded ids,
     the vocabulary's ends and the pad among them), 48 rows each, every one the oracle's; a map entry past the
     compressed vocabulary and an even multiplier refused. the token map itself is the file's, checked only for
     range: an independent check of it needs the tokenizer.
   - **4d, the forward.** one gate: an F32 [hc][dim] product, GSQ's folded at load (BF16 x BF16 is exact in F32: the
     kernel's own product, the same bits), UD's read; the Engram rows from a layer's slice of the model's file.
     **done (2026-11-03)**: `ops_engram_gate` takes the gate (F32); `gates()` builds each Engram layer's at load
     (UD's read, ds1017's q k multiplied on the host) into its own device buffer, the raw q / k / gate tensors no
     longer resident; `engram_fd` the rows' file (ds1017's second, or a dup of the model's shard holding
     per_layer_token_embd). the gate's bits: the kernel with q, k before and with the host's fold after, on the same
     seeded inputs (7 tokens x 4 streams x 5,120, a subnormal product among them) - the 143,360 outputs byte for
     byte the same (a one-time check in the scratchpad: no repo test calls the gate alone; the forward's tests do,
     on ds1017). `tools/bench/dbench.hip` takes `MODEL` (a first shard) and `ENGRAM` (where there is one) and
     `IDS` (the answers' token ids). **UD-IQ1_M runs**: loaded in 16 s; greedy answers to maya's bench questions
     read right (five greetings, a typed CSV parser with its docstring, photosynthesis step by step) at 12.1-13.3
     tok/s - no picks profile, no CPU lane, no DSpark: not a number to compare yet (maya on this file: 18.0
     undrafted, 29.3-29.9 drafted).
5. the oracle and maya: the logits within maya's spread, then the numbers.
   **the logits (2026-11-03)**: 32 real ids (the GPL-3 prompt's first, `~/osmos-oracle/ids32.txt`); the oracle
   `ref_gguf.py --dev cpu` on maya's pack of the file (735 s; ppl 20.3), maya `maya-ds4 --ids --dump-logits` on the
   same pack, test_model_gpu on the UD file (tests/gpu/test_model.h). before today's kernel changes: ours mean KL
   0.046, maya's 0.272; argmax the oracle's 30 of 32 (both misses ties), maya's 29 (its position 18 KL 5.8); the lane
   30 of 32 at 0.201; the logits bit for bit run to run and under 2,931 swaps. **position 18 is fragile**: after the
   Q6_K shape below (any of the shapes tried) ours goes where maya's does there (KL 5.9; the stream from layer 21 on
   ~10^3 the reference's largest at that position alone), while each layer forced onto the oracle's stream keeps its
   error (<= 0.17, as before) - a rounding's turn amplified, not a layer's fault; the other 31 positions' mean KL
   0.037-0.047 across the builds. one 32-token sample cannot rank builds whose sums differ: a longer evaluation is
   what would (the oracle's ~12 min a 32 tokens on the CPU is the cost).
   **the decode (2026-11-03; maya's three bench questions, 256 greedy tokens, an unrelated warm-up; drafting off on
   both; maya's config with `--dspark off`: 16.6 / 17.0 tok/s, 16.8)**:
   - by id 12.1-13.3; a profile (16,000 tokens: Strata's docs, the Apache and MPL licenses, Strata's Python,
     maya's C++ - `~/Models/ds1017/UD-IQ1_M/osmos-picks.bin`, dbench `PICKS_OUT`) ranked at 106 GiB ~15.0.
   - the budget: 110 GiB (this unit's GTT 113 GiB; 112 refused) 15.27 against 15.0 at 106, misses 3,479 / 4,368.
   - the CPU lane on all 16 cores (the first unit's note was 15): 0 / 4 / 8 / 12 / 16 threads 15.2 / 15.2 / 15.1 /
     15.2 / 14.6 tok/s (two rounds) - it takes ~85% of the misses and buys nothing; 16 threads slower. off.
   - traced against maya (rocprofv3, 127 decode steps): the GPU's work the same (ours 57.0 ms a token, maya 57.6),
     the idle not (12.2 against 4.7). Q6_K - UD's attention, the head - ours 26.9 ms, maya's matvec 23.5; the F32
     router 4.2 (its guess a second pass, maya's too).
   - Q6_K's short rows (mm.hip `Short`: q_b's 1,280 columns) 8 waves of 64-value slabs: 171 -> 197 GB/s, its error
     1.6 -> 1.4 u|wx|; ~15.5 -> 15.7 tok/s.
   - an F32 router's guess on a BF16 copy (hip_guess.c, `guess_routers`: the guess picks reads ahead, no bit): the
     three answers' hashes the same, ~15.5 -> 15.8 (with the 4-wave shape).
   - now (64 x 8): 15.6-15.9 tok/s (rounds 2-4; the first 14.6), **~94% of maya's 16.8**. the trace: busy 53.9 ms a
     token (maya 57.6), idle 10.4 (maya 4.7) - 3.7 in ~1,500 launch gaps, 6.6 in ~6 waits a token over 100 us
     (median 0.55 ms) behind the routed experts: the misses, which the CPU lane does not hide here. left: the misses'
     waits, the token's end (~1.5 ms: the logits to the host, the next step's tables), q_a / kv's matmul (~134 GB/s
     against the matvec's 171: 80 and 32 row tiles, too few blocks).
   - **the three, tried** (a host-side probe, not kept: clock_gettime around each wait):
     - the misses: the pool never full (0 waits for room); the host waits on a missed expert's read 5.9 ms a token
       (2.8 waits of ~2.1 ms: an expert ~7-9 MB, ~4 GB/s, in 1 MiB jobs on 4 workers - the urgent queue's chunks).
       the readers FWD_FETCH_THREADS 4 / 8 / 12 / 16 / 24: the waits 5.9 / 5.5 / 4.8 / 4.9 / 4.9 ms, 15.8 / 15.8 /
       16.2 / 16.1 / 16.1 tok/s; 16 readers with 512 KiB jobs worse (5.3 ms). **12 kept**: a load 17-18 s, an 8K
       prompt ~490 tok/s, a 2K ~310-340, both counts alike (106 GiB, two rounds each).
     - the token's end: Engram's rows waited 0.6-0.75 ms a token (maya 0.35, its row cache ~20% hits). their own
       open with POSIX_FADV_RANDOM (the dup shares the shard's readahead): no change - not kept. the rest (~0.4
       ms) is the host's between the pick and the next step's launches: the next token's ids are its input.
     - q_a / kv: Q6_K's long shape 64 x 16 140 GB/s on q_a (136), each other shape the head's or out_b's loss;
       128 x 16 and 256 x 8 past the LDS (64 KiB). a 2-5 MB matrix is its launch's latency, not its shape's: left.
   - **now: 16.0-16.2 tok/s (16.0), ~95% of maya's 16.8** - the three questions, two rounds, 110 GiB.
   **position 18, checked** (a temporary print in test_model_gpu: the position's drift and its 6 routed experts at
   each layer, the Q6_K shape before (128 x 8 everywhere) and after (64 x 8 on q_b)): the two builds' routes part by
   one expert at layers 7, 9, 11, 12 and 18 (near-ties, the streams staying near) and by two at **layer 20** - [3 62
   96 259 282 338] before, [96 180 259 282 284 338] after - where the after build's drift goes 0.03 -> 0.32, then 39
   at layer 21 and ~10^3 on; the before build's stays ~0.03 there. layer 20 at position 18 is where the oracle's own
   stream bumps (its largest value 48 against ~7 at the other positions' and the layers' around), and both builds,
   forced onto the oracle's stream, compute layer 20 to 3.6e-4: a router near a tie, tipped by an input ~3% off (the
   ordinary rounding of 20 layers), then a different expert pair's large output. not a kernel's fault; the before
   build was right there by chance, and maya's stream tips there too. what ranks two builds' accuracy is a longer
   evaluation (many such positions), not one 32-token sample's mean KL.

### the order (before 2026-11-03, kept for the record)

1. the type table and roles by capability: the pure refactor, fingerprints equal on the current GSQ-RCO pack.
2. schema: the alias table; the Engram slices of one tensor; the folded gate; the `exp_probs_b_vl` role.
3. tests that fail first: the Coder's geometry read equal to a hand-written one; each alias conflict refuses; a role
   given a type no path takes refuses; a table type with a path missing its case fails; the slices' rows summed
   against the tensor's.
4. the Coder loaded and generating; the fingerprints across batching, budget and CPU / GPU on it; the oracle.
5. UD-IQ1_M: IQ1_S, IQ2_S and the rest, as the UD section's order. its quality measurement (that order's step 1)
   waits on none of this.

## the KV in the model's formats (2026-11-03)

the operator's point: DeepSeek's design keeps ~0.92 KB a token (0.96 GB at 1M; "the model" above), and this build kept
~6.4 KB - each value of the attention's state in 4 bytes, though every one is already rounded to the model's own
grid (ref.py): the window's keys `fp8_round` (E4M3, a power-of-two scale a 32), the compressed rows `fp4_round(16,
e4m3)` (E2M1, an E4M3 scale a 16), the indexer's keys `fp4_round(32, pow2)` (E2M1, a power of two a 32). int8 would be
another rounding on another grid: not done. kept now as those codes (`include/osmos/gpu/kvfmt.h`): a row its
codes then a scale byte a block - 528, 288 and 68 bytes for 512, 512 and 128 values (2,048 / 2,048 / 512 before):
~0.89 KB a token of compressed rows and keys, the window's ring 13.5 MB a sequence (52 before). a value read back is
its code's value times its scale, one product - the rounding's own: the same F32.

- **written where rounded**: `ops_fp8_round` / `ops_fp4_round` take a packed output beside the F32 (their scale in
  hand: recovering it from rounded values fails at FP4-E4M3's subnormal scales); `ops_kv_finish` writes the window's
  row packed; `ops_put_rows` copies rows by (format, values) - a byte count it took first let the pending rows' F32
  callers pass a float count and copy a quarter of each row, caught only by the model's fingerprint (no unit test
  sees host wiring): the interface fixed so a caller names its row's format. values rounded elsewhere (the oracle's,
  a probe's stand-ins) through `ops_kv_pack`: a block's scale searched (E4M3's 126, a power of two's 254) for the
  largest under which each value is exactly its code's value; none: NaN's scale code, read back NaN (loud). an
  FP4-E4M3 scale past 448 (a block's amax past 2,688: none of the model's normed latents) packs NaN's too.
- **read where used**: `kernels/kvload.h` - fetch a quad's bytes, decode when staged (`ops_sparse_attn`'s scores and
  values, `ops_index_score`); the attention's second key source in its own format (the compressed rows FP4, the
  drafter's block's own F32).
- **its cost, and back**: first 15.0 tok/s against 16.0 - one token's attention 59 -> 147 us (rocprofv3 and a scratch
  microbenchmark: the scores 13 -> 44, the values 36 -> 83). decoding at staging rather than at the fetch 147 ->
  142; E4M3 values without branches 136; a small step's tile all 64 heads (16 before: four blocks each decoding the
  same keys) **70 us** (32 heads 86). decode 15.8-16.1 tok/s (16.0), drafted 31.3 / 23.4 / 34.1 (29.6, maya 29.6).
- **proven the same bits**: test_kvfmt_gpu (each format rounded, packed and read back the F32's bits; rounded values
  packed as they are; zero blocks, -0, subnormal scales, a swapped nibble order fails it); test_attn_gpu (packed keys
  within the bound of a double attention, and the F32 path's bits); test_fuse_gpu (kv_finish's packed row the
  separate ops'); test_model_gpu's fingerprint cb2ad57792ac72d2 before and after, the probed run the unprobed's;
  the bench's answers (plain and drafted) the same three hashes.
- **what it buys**: a 64K context at the 110 GiB budget now starts (before: the pool refused it) - 16.1 / 16.1 /
  16.0 tok/s, maya's own context. at 1M the state is ~1 GB a sequence, not ~6.7.

## less work a decode token (2026-11-03)

a fresh trace of UD-IQ1_M's plain decode (100 steps): 63.0 ms a token, the GPU busy 54.0, 1,510 launches. the idle
8.7 ms: ~4 ms the experts' reads from the SSD (the reading entries' waits, a few long ones), ~3 ms the gaps between
launches (~2 us each; a launch saved ~6 us of wall), the rest the host's turns (the picks' copy back, the tables'
upload) and Engram's rows.

- **the lane's inputs rounded once a token** (q8_group_tok / q8_gate_up take xin, win: an output row's input row and
  its weight's by table; NULL, the row's own). the lane gathered each token's FFN input once a pair (K copies), rounded
  every copy to int8, gathered the weights, and rounded x again before the reading entries (the activations had taken
  its buffer). now each token's row is rounded once into its own buffer (lane_xq) and gate and up read it by token,
  the fused activation its weight by pair: 2 gathers and a round a layer gone (-82 launches a token), 63.0 -> 62.5
  ms. a launch's rows past its count read the count's last input (in_rows): no table entry past it is read -
  test_q8_fuse_gpu's by-token check poisons them, and faults with the clamp taken out. the same bits:
  test_q8_fuse_gpu (by token: the gathered rows' bits, 3 layers of UD's types), the q8 and CPU-lane tests,
  fingerprint cb2ad57792ac72d2, the bench's answers' hashes.
- **Engram's rows spread over every reader** (rowread_take). the readers took 16 rows at a time: a decode step's 48
  rows (2 layers x 24) went to 3 of the 64 workers, 16 random reads one after another each (~1.3 ms), and layer 1
  waited ~0.6 ms a token (median) for them, the GPU idle. a batch's take is now ceil(n / readers), at most 16 (a long
  step's as before): one row a worker, every read in flight at once. layer 1's wait median 614 -> 8 us, the mean of
  both 358 -> 56 us. plain decode 16.0 / 16.0 / 15.9 -> 16.4 / 16.3 / 16.2 tok/s (two rounds, alternated with the
  last commit's build); drafted unchanged (30.8-31.3 / 23.3-24.0 / 33.7-34.4 both; its steps' batches were already
  spread). the answers' hashes the same.
- **the guess** (fwd_guess: the next layer's router on a BF16 copy, ~1.5 ms of GPU a token) measured skipped
  whole: plain 16.2 / 16.2 / 16.2 vs 16.1 / 16.1 / 16.2, drafted within the runs' noise, ~1% more expert reads from the
  SSD without it. kept: worth nothing measurable here, and its reads saved grow where less of the model fits.
- **Engram on the CPU** (asked): not taken. its projection (engram_kv, Q6_K 6144 x 25600, 129 MB a layer) is a
  matvec bound by memory's bandwidth (0.59 ms a layer on the GPU, ~220 GB/s); the CPU shares that memory and reads
  it slower, so moving it moves the same bytes onto a slower reader beside a GPU that wants them (the CPU lane's
  experts, measured on this box: nothing gained, 15.3 vs 15.2). layer 14's could run while layers 1-13 do (it
  depends on the tokens alone), but it needs the GPU's Q6_K sum order on the CPU for the same bits, for ~0.5 ms at
  best less bandwidth's contention. layer 1's wait was the reads, fixed above.
- **the lane's tables read where they are written** (lane_up mapped, coherent; lane_dev its device address). they
  were uploaded a layer: an 18 KB copy queued behind the shared expert, the lane's first kernel ~9.5 us after the
  shared expert's last (median). now no copy: 2.4 us, 62.08 -> 61.82 ms a token in the trace; plain 16.3 / 16.3 /
  16.2 -> 16.4 / 16.4 / 16.3 and 16.4 / 16.3 / 16.2 -> 16.4 / 16.3 / 16.3 (two rounds alternated), drafted 30.8-31.5 /
  24.1 / 34.0-34.1 -> 31.5-31.8 / 23.8-24.2 / 34.1-34.4; the hashes the same. safe by the stream's order: the host
  writes a layer's tables after its picks' wait, which the stream passes only after the last layer's experts; the
  reading entries' weights after the ready ones' launches, entries those do not read.
- **tried, not kept: the activations to int8 inside q8_gate_up** (the round after it, 40 launches a token). an
  int8 block is 32 neighbouring rows, and gate_up's workgroup holds 8 (16 at 16 lanes a row), so the block's max
  needs more than one: (a) each wave 4 rows in turn, a workgroup a block: gate_up 6.59 -> 6.90 ms a token, the wall
  61.8 -> 61.6; (b) a row a wave, 1,024-thread workgroups: 7.03, 62.0; (c) the shape unchanged, the last of a
  block's workgroups to end (an atomic count, a fence) rounding it: 7.09, 62.0. every one the same bits
  (test_q8_fuse_gpu's int8 check, which caught a first-not-last mutation of (c)), none worth it: each slows the
  lane's largest kernel by more than the round and its launch cost (0.09 ms and ~0.1 ms of gaps), (a)'s 0.2 ms one
  trace's noise, and a drafted step's wider tokens would feel the kernel more. the separate round stays.

## the experts' reads (measured, 2026-11-03)

UD-IQ1_M at the 110 GiB budget (the most this box gives it: ttm's 113.1 GiB less the pool's room, 1.26 GiB, the
scratch, ~1 GiB at 512-token steps, and the runtime's; the operator keeps ~8 GB of RAM for the rest of the machine).
experts 123.1 GiB of 15,360 (8.2 MiB each), the rest 7.1 GiB - every tensor but the routed experts always resident,
the experts by their picks after (choose: the budget refused if the layers' own weights pass it). the bench's
answers (3 x 256 tokens): ~4.6 streamed picks a token, 98% of picks held.

forward_waits (new): the host's waits on expert reads, split by whether the guess began them. the third answer:
441 waits on reads not guessed, 853 ms; 274 on guessed reads not yet done, 397 ms - ~4.9 ms a token, the trace's
idle on reads. the budget: 100 / 105 / 110 GiB streamed 5,927 / 4,660 / 3,512 picks, waited 6.2 / 4.9 / 4.0 s, 15.3-15.5
/ 15.6-16.0 / 16.0-16.3 tok/s.

tried, none kept (each A/B'd alternating, the answers' hashes the same):
- **the guess two layers ahead** (layer l + 2's router on layer l's input): guessed 1,861 of the streamed picks
  (2,136 a layer ahead), fewer of them late (515 against ~900), the waits the same (4.1 against 4.0 s), the speed the
  same.
- **the guess wider** (the router's top 10 / 16 a token, not 6): guessed 74% / 81% of the streamed picks (61%), the
  waits on reads not guessed 2.8 -> 1.9 -> 1.4 s but those on guessed ones 1.4 -> 2.4 -> 3.0 s: the total the same,
  16.3 / 16.2 tok/s against 16.4.
- **smaller chunks, more workers** (fetchq's 1 MiB / 12 against 128-512 KiB / 12-48): a miss 2.22-2.53 ms, the
  same.
- **O_DIRECT** (scratch rd/: one cold 8 MiB unit alone, the GPU idle - buffered 2.31 ms at 8 threads; O_DIRECT into
  malloc'd memory 1.39; into the GPU pool's pages straight 2.17, their pinning the cost; through a worker's aligned
  bounce, then copied, 1.55 at 256 KiB x 16-32). in the engine, each file's O_DIRECT twin through the bounces, a
  unit always in chunks (test_fetchq's twin check, a zeros file under it, caught a twin ignored): a miss's read
  2.29 ms, waits 1.82 ms each against 1.97 - nothing. its chunk reads 0.55 ms a 256 KiB under the GPU's load
  (~0.3 idle), twelve at once ~5.7 GB/s: the SSD's ceiling.

- **the guess narrower** (only its most confident: the router's top 4 / 2 / 0 a token prefetched, the guess still
  run; forward_guesses' new count of the reads it began): top 6 16.2-16.5 tok/s, 2,265 reads begun, waits ~4.1 s;
  top 4 16.1-16.4, 1,520, ~4.4 s; top 2 16.0-16.3, 602, ~4.8 s; none 15.8-16.1, 0, ~5.2 s (two rounds each). the
  guess began ~2,260 reads and ~2,135 streamed picks were guessed: nearly every read it begins is used. it is worth
  ~0.3 tok/s here, not wasted bandwidth (the skip's earlier "the same" was within its noise). top 6 stays.

what it says: a layer's reads come in a burst (its misses, the next layer's guesses) that fills the SSD, and they are
bytes the model needs: how a read is issued, how early, or how many of the guesses are read, moves the wait from one
read to another or adds to it. the lever is the bytes a token must read - the budget, which is the machine's.

## a prompt's attention on the model's formats (2026-11-03)

an 8K prompt (UD-IQ1_M, 2,048 a step, 106 GiB; rocprofv3) against the build before the KV's packing: the attention
values 925 -> 1,540 ms, scores 919 -> 1,186, softmax 433 -> 503 - ~0.95 s more of the GPU's time; prompts 450-457 tok/s
at 8K where ~490 was (DESIGN, the readers). two causes:

- **each token decodes its own keys**: a prompt's tokens select among the same compressed rows (and the window's
  ring), each decoding them again for its scores and again for its values. now a step's run unpacks the rows once
  when its tokens would decode more than there are (run x topk > the rows below its furthest position; run x window
  > the ring's slots): ops_kv_unpack into b.ckv_f (score_stride rows, at most FWD_CKV_F32_ROWS: 64 MB, a 128K context
  at ratio 4 - past it the rows are read packed) and b.ring_f (the slots). ops_sparse_attn takes the ring's format
  (KV_FP8 or KV_F32), and with every key F32 launches kernels of plain loads. the same bits: an unpacked row is the
  F32 the rounding gave (test_attn_gpu: the ring unpacked, alone and with the rows F32, a batch or a token at a time,
  each the packed path's bits - a load shifted by a float4 caught; test_model_gpu's fingerprint cb2ad57792ac72d2,
  the bench's hashes plain, drafted and the prompts').
- **the row's size chosen per key**: Keys.row picked ring_bytes or ckv_bytes for each key, and the compiler read the
  chosen one from the kernel's arguments at every load - 31 8-byte loads a values kernel (the assembly), 28% slower
  than the F32 kernel before the packing at every launch. the all-F32 kernels compute a row's size (hd floats): the
  loads the old kernel's, its spills too (29 / 29 against 34 / 37).

the 8K prompt's attention now: values 1,001 ms, scores 914, softmax 436, the unpacks 9; the GPU busy 16.2 -> 15.4 s.
prompts 2K / 8K / 2K: 297 / 415-422 / 305-308 -> 308-321 / 446-459 / 322-327 tok/s (two rounds alternated with the last
commit's build); decode 16.1-16.2 and drafted 31.0 / 23.8 / 33.1 the same, their answers the same.

tried first, not kept: **the IQ experts' mm shapes** (scratch shp/: 64 x 4 waves on gate and up, 64 x 2 on down -
alone, one expert a launch, 10-25% faster at 16-64 tokens, the error the same to the digit). in a prompt's grouped
launches (many experts each) slower: IQ1_S 3.58 -> 3.78 s, IQ2_XXS 1.86 -> 2.03 of an 8K prompt; the prompt the same.
a shape's measure is the grouped launch, as the shapes were first tuned.

## a prompt's step size, and the experts' kernel's ceiling (2026-11-03)

a larger step reads each expert once for more tokens (its slab decoded once a tile of up to 8 x 16 tokens), and
its buffers take budget from the resident set. UD-IQ1_M, prompts 2K / 8K / 2K (tok/s, one run each, the box faster
this hour than the A/Bs above):

| step | budget | 2K | 8K | 2K |
| ---: | ---: | ---: | ---: | ---: |
| 2,048 | 106 GiB | 337 | 485 | 358 |
| 4,096 | 104 | 309 | 541 | 339 |
| 4,096 | 102 | 318 | 520 | 336 |
| 8,192 | 100 | 296 | 578 | 334 |
| 8,192 | 96 | 312 | 580 | 332 |

a long prompt +19% at 8,192 a step; a 2K one (one step either way) none. the budget is the decode's (~16.2 tok/s at
110 GiB, ~15.3 at 100): a server's choice, 2,048 the default. most of the larger step's buffers are the experts'
(scratch(): S = max_tokens, P = S x K - gate, up, the activations, down's rows, ~3.3 GB at 8,192 against ~0.8 at
2,048), held for every pair at once so each expert is read once for all sub-batches. the experts in chunks, a
token's sums in their order still, would make the large step nearly free of budget - not done.

tried, not kept: **16 column tiles** for the IQ experts (a hot expert's slab decoded once for 256 tokens): at 8 the
kernel holds 256 VGPRs (occupancy 5), at 16 its loops no longer unroll (-Werror). a restructured kernel, not a
constant.

## against maya 1.1.52 (measured, 2026-11-03)

UD-IQ1_M, 64K context, maya's bench questions (256 greedy tokens) and its 2K / 8K prompts, each engine a fresh
process, two rounds. maya v1.1.52 (pulled and built: its 17 commits since 1.1.51 include the indexer's scores
through WMMA on RDNA 3 and the Engram readers following the host's threads), its pack of the same files, configs
scratch maya-ud-nodraft.json / maya-ud-dspark.json (DSpark off / on); runs in ~/bench/maya-1.1.52 and
~/bench/osmos-final.

| | ours | maya 1.1.52 |
| --- | --- | --- |
| plain | 16.3 / 16.3 / 16.2, 16.4 / 16.1 / 16.3 (16.3) | 17.0 / 16.7 / 16.5, 16.9 / 17.2 / 16.9 (16.9) |
| DSpark | 31.1 / 23.9 / 33.5, 31.0 / 23.8 / 33.5 (29.5) | 31.4 / 27.4 / 29.1, 32.2 / 25.9 / 31.4 (29.6) |
| 2K prompt | 333, 332 | 232, 246 (no draft); 269, 269 (DSpark config) |
| 8K prompt | 484, 472 | 409, 407; 412, 411 |

plain 96% of maya's, drafted even (maya steadier: its second question 26-27 where ours is 24; ours the third, 33.5
against 29-31), prompts +24-43% at 2K and +15-18% at 8K. our budgets: plain 110 GiB, drafted 100, prompts 106 at
2,048 a step.

## serving: conversations kept, and several at once (design, 2026-11-03)

maya's DeepSeek engine has both, the operator's: **#356** (a conversation's state set aside and taken back across
switches and restarts) and **#587** (`--parallel` on an event scheduler: prompts read a piece at a time between the
answers' rounds; squashed into maya a73bdbc, 2026-10-29). libosmos has neither: one process, one `Seq` a
caller's, no server. this ports both, as one binary that speaks maya's line protocol, so maya's own harnesses
(`tools/ds4/slot_keep_test.py`, `parallel_test.py`, `agent_bench.py`) test it unchanged and time both engines alike.

**1. a conversation's state out and back (the library)**
- `seq_save(s, &bytes, &n, err)` / `seq_load(s, bytes, n, err)`: the whole state as one byte string - the position,
  the prompt's end, the tokens (all of them: the slot store matches prefixes on them; the Engram n-gram's last ones
  are among them), every layer's window ring (FP8 rows), each compressor's pending rows, each KV source's compressed
  rows (FP4) and indexer keys (FP4, rows 0 .. pos / ratio), the decoder's `dec_from`; and the drafter's ring where a
  drafter is attached (else the next draft rebuilds it - to settle when the drafter's state is read).
- `forward_identity(f, out)`: what a saved state must match - the build's version, the geometry, the model's files
  (names and sizes), max_ctx's bound on the rows. a load against another identity, a size that disagrees, or tokens
  that do not add up to the position: refused, the Seq reset (never half of two conversations).
- **the bits**: a state saved and loaded continues as the state never set aside - the same logits, the same answer's
  hash. maya could only check greedy tokens (its restore and a re-read differ in arithmetic); ours are the same
  bits by the engine's contract (a token's bits do not depend on the batch or the step), so the tests compare hashes.
- size: ~0.9 KB a token (the KV's formats) - a 70K-token conversation ~65 MB, as maya's.

**2. the slot store (#356's)**
- a request that does not continue the conversation in its Seq sets that one aside first, then takes back the kept
  conversation whose tokens are the longest prefix of the prompt (longer than what the Seq holds already); only the
  rest of the prompt is read.
- RAM first (`--slot-cap`, 4), past it the least recently used to a folder (`--slot-dir`, beside the
  model), the folder capped (`--slot-gb`, 16: the least recently used removed, never the one just written),
  conversations under `--slot-min` tokens (1024) not kept, a folder's older than `--slot-days` (7)
  removed (0.16.0: these were the env's `OSMOS_SLOT_*`; flags now, osmos.json's `slots` object through osmos-api). a slot is a `.bin` and a `.meta` (the identity, the tokens, the size), each written under a temporary name
  and renamed; at start the folder is indexed and a slot whose `.meta` is missing, foreign or disagrees is removed.
  QUIT sets every conversation aside and writes RAM's to the folder. on by default since 0.5.6 (`--no-slots`,
  `"slots": {"keep": false}`, turns it off), RAM held by bytes too (0.5.6's "doing less").

**3. several conversations at once (#587's)**
- `--parallel N`: N Seqs. the loop on libevt's engine (`~/Projects/libevt`): stdin's lines and the turns are
  events, a line outranking a turn, each turn queueing the next as it ends, the loop asleep with nothing to do.
- a turn: every answering conversation's next token in one `forward_batch` (each its Seq) - a round - or the next
  piece of a prompt being read. prompts take turns a piece each, a round of tokens between two pieces; a prompt whole
  in one piece goes ahead of longer reads (a short question does not wait behind a long read).
- a piece: a whole number of the step's tokens (max_tokens), so a prompt reads through the same step boundaries
  however it is interleaved - and its bits are the same anyway.
- drafting in a round (DSpark): later; spec=0 first (#587 measured greedy, the harness's default).

**4. the protocol (maya's `ds4_main.cpp`, its serve loop)**
- ready: `READY <max_ctx> stop[ multi=<N>]`.
- in: `GEN <max_new> [rid=<r>] [spec=<0|1>] [seed=<s>] <id,id,...>`, `STOP [<rid>]`, `QUIT`. maya's other keys
  (sampling, penalties, thinking budgets, logprobs, GENI's pictures) are refused with `ERR` naming the key: greedy is
  the engine's one mode. (0.14.0: `temp=`, `top_p=` and `seed=` sample; see 0.14.0 below.)
- out: `T [<rid>] <token>`; `PP[ <rid>] <done> <total> <ms> <tok/s> <reused>`; `DONE [<rid>] <produced> <prompt>
  <prompt_ms> <decode_ms> <finish> <accepted> <drafted> <reused> <hits> <lookups>`; `ERR [<rid>] <reason>`; `NOTE`.
  each field's meaning maya's, so its harnesses read ours.

**done (2026-11-03): steps 1 and 2.**
- seq_state_bytes / seq_save / seq_load / forward_identity / seq_position (src/run/hip_seqstate.c): rows saved by
  position (the window's from pos - window - SEQ_MAX_BACK, the compressors' open groups from SEQ_MAX_BACK back, so a
  rollback after a load finds its rows), the drafter's rings whole, an FNV-1a trailer. test_seqstate_gpu: A's 301
  tokens set aside (3.5 MB), B run in its own sequence, A loaded into B's - every logits row of 24 greedy steps and of
  drafted rounds the never-set-aside run's; a damaged byte, a short size, another identity refused, the sequence
  reset. mutations caught: the compressors' open rows not restored, the compressed rows not restored.
- slots.h / slots.c (src/serve): RAM, the folder, its cap, the .meta (SUBSLOT1, identity, bytes, last used, tokens,
  FNV-1a), the index at start. test_slots (CPU; clean under ASan + UBSan): the minimum, replacement, the longest
  prefix past `beyond`, the cap's LRU to the folder, a flush and a new store over it, another identity's / a damaged
  .meta / a short .bin / a .bin alone removed at start, the folder's cap (never the one just written), `days`.
- bin/osmos-serve (tools/serve/serve.c, `make serve`): one conversation, maya's GEN / STOP / QUIT and T / PP /
  DONE / ERR / NOTE; a request continuing the conversation reads only its rest (one within SEQ_MAX_BACK of it rolled
  back to their common part); a drafted answer cut by max_new rolled back to its printed tokens (the state ends at
  the answer's last printed token less one, as maya's greedy one: the next turn continues it). its answers the
  bench's: q1's 256 tokens 7e8dbc0974070b10 plain and drafted.
- tools/serve/slot_test.py (maya's slot_keep_test.py, ported; tools/serve/drive.py the protocol): A (12,000 tokens of
  real text), B (8,000), A's next turn - every check passed: the turn reuses A's 12,031 in 3.7 s against 28.1 read from
  token 0, its answer the bits of A never set aside, in-run, after a restart from the folder (and drafted), the
  folder under its cap, eviction of the least recently used.
- **a prompt step and a decode step are two computations**: a turn read from token 0 answers other bits than the
  same turn continued (b560d8dc against f9bdef8f): the earlier answer's tokens are then in a prompt's step, whose
  routed experts are mm's (WMMA, f16 inputs), where decoded they were the lane's (int8, forward_lane). each is
  deterministic and batch-invariant within its kind (a decode alone or verified; a prompt however it is split - the
  model test's fingerprints); not across them. maya's restore and re-read differ too (its PR: chunk boundaries). so the
  slot test's reference is the conversation never set aside, not a re-read. (0.7.1: served turns no longer
  continue on a decoded answer - osmos_read and the prompt's-end snapshot; "### 0.7.1".)

**done (2026-11-03): step 3.** `osmos-serve --parallel N` (tools/serve/multi.c on libevt; the server split
into serve.h / conv.c - a conversation, both modes' - / single.c / multi.c / main.c, each under 300 lines): a reader
thread posts stdin's lines as events (priority 2), the turns are events (1), one queued at a time, each queueing the
next while a lane is busy. a turn is a round (every answering lane's token printed, the ones going on fed in one
forward_batch - a decode step) or one piece of one prompt (max_tokens, alone - a prompt's step): never one step of
both, so neither changes the other's bits. a round and a piece alternate (#587's one each); the piece a prompt whole in
one piece first, else the reading lanes in turn. a request takes the idle lane whose conversation it continues
furthest (conv_reach), else the least recently used (its conversation set aside, the longest kept prefix taken back),
else waits for one. STOP <rid>: a reading lane's state dropped (its prompt's end past it), an answering one's kept to
its last fed token; a waiting request answered DONE cancel.
tools/serve/parallel_test.py (maya's parallel_test.py, ported; real text): four prompts at once each the bits they get
alone (26.2 s against 33.3 one at a time), a STOP ends one alone (the other's answer its own), A's next turn reuses
its lane (1,547 of 1,547), a 900-token question sent during a 24K-token read got 6 of its 16 tokens before the read's
last piece. the single path's slot_test.py again: every check passed.

**done (2026-11-03): drafting in --parallel's rounds** (tools/serve/round.c; multi.h the lanes' shapes). a round's
drafting lanes draft (drafter_draft reads only the sequence's rings: no other lane's step between changes a draft)
and are verified with every other lane's token in the same forward_batch; each then prints its token and accepted
drafts, rolls back to all but the last printed and is seeded from the verify's rows before the next step (taps are the
last step's). a round stays a decode step - at most Server.round_tokens = (experts - 1) / experts a token = 63 tokens
(the lane's P < E; more, and it is a prompt's step, other bits): --parallel at most that many lanes, a lane's drafts
cut to leave a token for each answering lane after it (cut drafts change no bit: a decode's tokens the same bits
however they are grouped into verifies). a prompt's last piece seeds its drafter when the request drafts.
parallel_test.py with --dspark: four at once all drafting, and two drafting with two greedy - every answer the greedy
one alone (120 of 151 / 60 of 77 drafts accepted). the bench's four questions x 256 tokens, one process, --parallel 4
(96 GiB): one at a time greedy 14.2 tok/s in all, four at once greedy 31.5, one at a time drafted 32.6, four at once
drafted 44.2 - every answer the bench's hashes (7e8dbc09, 4ea20c49, 1390d91b, q4's cdf5f24e).

**drafting the default, and a budget refused at create (2026-11-03).** a GEN without spec= drafts when the server
has a drafter (maya's: -1, as the engine was started); spec=0 a request's own greedy. the drafted server at its
best (512-token steps, 100 GiB - 102 does not fit with the drafter): the bench's four questions one at a time 28.8
tok/s in all (the bench's drafted decode 29.5, here with the prompts read), four at once 45.7 (~11.4 a conversation).
and 102 had started - READY - then refused every request: the pool takes its room (stream_budget, 1.3-1.7 GiB) as
experts stream, after create, so a budget that left the GPU less than that was found at the first miss. now
forward_create and drafter_create check the GPU's free memory against the pool's room (fwd_room_left) and refuse:
"the GPU's free memory (1.49 GiB) under the expert pool's room (1.71 GiB): a smaller budget", exit 2 before READY.
plain decode at 110 GiB (no drafter) still created.

**5. the order** (each its tests first): seq_save / seq_load with identity (test: a conversation set aside, another
run, the first taken back - the same hash as never set aside; a damaged or foreign state refused, the Seq reset);
the serve binary with one conversation and the slot store (maya's slot_keep_test.py against it; restart, eviction,
the folder's cap); `--parallel` on libevt (maya's parallel_test.py: each conversation's answer token for token its
answer alone - here its hash; a STOP ends one alone; a short request answered during a long read); then
agent_bench.py against maya 1.1.52 on this box.

**6. measured (2026-11-04): agent_bench 4 x 8, seed 1, against maya 1.1.52** (`tools/serve/agent_bench.py`, maya's
workload and timing ported; ours at budget 96 GiB, 2,048-token steps, the IQ2_XS drafter; maya its config, DSpark on;
both `--parallel 4`, 131,072 context, slots off; ~/bench/agent):

| | ours | maya 1.1.52 |
| --- | --- | --- |
| turns answered | 32 of 32 | 32 of 32 |
| wall | 508.7 s | 538 s |
| first token p50 / p95 | 6.83 / 58.1 s | 6.41 / 93.5 s |
| turn done p50 / p95 | 50.9 / 113.1 s | 57.6 / 126.6 s |

the first run answered 31: a drafting turn's drafter was seeded once, after its prompt's last piece, from that step
- whose taps hold only that piece's positions, so a last piece shorter than the window left the ring's earlier
positions unseeded. seeded in each piece instead, the step's own part of the prompt's last window (`conv_read`):
seeding a piece's whole range failed every first turn ("a position the last step did not tap": past the decoder's
compaction a step taps only the tokens within reach of the prompt's end) - the run that showed which positions a
step holds.

## past 16K: the indexer's candidate blocks (2026-11-03)

a context past candidate_topk_blocks x candidate_block_size compressed rows was refused ("the candidate masking is
not built"): the source layer (20) and the index layers after it (24 .. 36) compress at ratio 1, so 2,048 x 8 x 1 =
16,384 positions - every conversation past 16K (first written here as 64K at ratio 4: wrong, the geometry's ratios
read since). the agent bench's conversations reach it (4 of 32 turns failed), and maya serves them. the model (oracle/ref.py, `candidates` and `indexer`):
- at the candidate source layer (20), after its indexer's scores (rows past a token's length -inf): the rows in
  blocks of 8, a block's key its rows' max; the token's last (partial) block forced in (+inf); the top
  candidate_topk_blocks blocks kept (of those not wholly -inf).
- every later index source: its scores outside the kept blocks -inf before its top k. earlier layers, and the source
  itself, unmasked. with no more blocks than candidate_topk_blocks every one is kept: the mask nothing (why every bit
  so far is the same: a step under 64K never builds it).

here: one selection kernel for both (attn.hip's radix select - 8 bits a pass, integer counts, ties to the lower index,
a compaction in index order), its key a row's score or a block's max (the last forced), its output the rows' list
(ops_topk) or the kept blocks' bits (ops_cand_blocks, a word per 32 blocks a token). ops_topk takes the bits (NULL: no
mask): a masked row's key -inf (kept blocks hold >= 16,384 rows: k = 512 never reaches one). the bits a sub-batch's
own (Sub.cand, beside its sel: a prompt's sub-batches run each layer in turn), allocated only when max_ctx can pass
the blocks (at 1M: 1,024 words a token); built at the source layer when any token of the sub-batch passes them, read
by the later index sources. the source is the decoder's layer (dec = 20, the last KV source) and the index layers
24 .. 36 come after its compaction (a prompt's tokens past the decoder's reach skip them): the bits are gathered with
the kept tokens there, beside the selected rows (hip_skip.c) - found when the first long prompt reached a guard that
refused an index layer past the compaction rather than read misaligned bits.

tests (each seen to fail first, or by a mutation):
- test_select_gpu (new; ops_topk had no test of its own): ops_cand_blocks against a host replay of ref.py's
  `candidates` (40 tokens of scores from 23 values - ties everywhere - and negatives, rows a partial block, fewer
  blocks than kept and many more, at 16 kept blocks so the mask bites at test sizes), ops_topk plain and under the
  mask against the host's top k - every bit; a kernel without the forced last block caught.
- test_cand_gpu (new): a 22,000-token prompt (steps of 2,048) and 4 decode steps, the source layer's bits probed
  ("cand") and every later index layer's selection ("sel", the first token - past the compaction, the first kept):
  every selected row in a block its own token's bits keep (114 selections, 58,368 rows). the mask built and not
  applied: caught; the compaction's gather of the bits skipped: caught (at 17,500 tokens it was not - the one
  sub-batch past the blocks wholly within the decoder's reach, the gather the identity: hence 22,000).
- test_model_gpu's fingerprint cb2ad57792ac72d2 unchanged (under 16K the bits are never built).
- end to end: a 72,576-token prompt (the bench's text, three times) and 24 greedy tokens - ours the same 24 as maya
  1.1.52's (prompt 518 tok/s against maya's 496). the same 24 with the mask not applied, too: greedy tokens on
  repeated text are not the mask's test; the probes above are.

## the 10M agent: Qwen3.8-27B -vibes, LSA on a tiered KV (design, 2026-11-14)

the operator's goal: the runtime's flagship - a 10M-context, code-first, conversational agent on one Halo; nothing
like it exists. the model is incarnate's `osmos-evo-coder390-efficientthink-liberated420-vibes10m-nvfp4`: Qwen3.8-27B
(huihui Coder390 abliterated) + a LoRA on the operator's rig sessions and repos + a voice LoRA, NVFP4, with a D-LSA
indexer distilled on it (incarnate `qwen/lsa.py`, a port of Prefrontal-AI/latent-sparse-attention, arXiv 2610.42147,
Apache 2.0; their repo read at d33b6ab, not run). the plan: tiering first, compression after (operator, 2026-11-14).

### the model
- qwen3_5 dense (the gguf's `qwen35`): 64 layers - 48 Gated DeltaNet (16 key heads, 48 value heads of 128) and 16
  full attention, every fourth (3, 7, .. 63): 24 query heads on 4 KV heads of 256, the query's output gate (sigmoid),
  q/k RMSNorm, rope on each head's first 64 dims (mrope 11/11/10, theta 1e7); a dense MLP (5120 -> 17408, SwiGLU); one
  MTP layer; vocab 248,320; 262,144 native. no hyper-connections, no n-gram table, no MoE, no QSA: the Qwen-Next
  family's DeltaNet, gated attention and MTP kernels, a plain residual and a dense MLP.
- served under YaRN x40 (10,485,760 positions; mscale 0.1 ln 40 + 1 = 1.369 folded into cos/sin, HF's): the rotation
  the indexer was distilled under. the cost at short context is night5's `quality` (native dense vs YaRN dense).
- matrices 24.35B: NVFP4 (E2M1, an E4M3 scale a 16, a tensor's F32 scale) 13.7 GB; lm_head and embeddings BF16 2.54
  GB each (the embedding a row a token). **open**: the gguf of a ModelOpt NVFP4 checkpoint - ggml's NVFP4 (type 40,
  the nvfp4 branch's dequant tests) against ModelOpt's per-tensor weight_scale_2; the conversion proven bit-exact
  against the safetensors' dequant before anything runs on it.

### the read (LSA, flat): what a query attends to
per full-attention layer, keys in blocks of 512 at their position; a block once closed (its 512th key written):
- index keys `ik = normalize(k_free @ W_K)` - k_free the k_norm'd key's 192 unrotated dims, the 4 KV heads side by
  side (768), W_K [768, 64] the layer's map; summed in pools of 4, Ward-merged to 64 buckets (a bucket at most 16
  keys), a bucket's centroid its keys' sum normed.
- a query: `iq = normalize(q_free_summed @ W_Q)` (each KV group's 6 query heads summed); its score against every
  closed block's centroids before its own; the top 1024 buckets, their keys best first, cut at 4,096; plus the
  window (its last 512 positions) and the 4 sinks. attention over those alone, the model's own softmax.
- the window and sinks are a ring and a prefix; a query never reads an open block's keys outside its window.
- the oracle: incarnate `lsa.py` (`buckets`, `served_read`), itself checked against their `core/reference.py` and
  `core/ward.py` by the spec (lsa_spec.md); the model's tail loss under the read is night5's quality table.

### the bytes, and where they live (a sequence; FP8 KV as kvfmt's: 528 B a 512 values)
| | a token | 256K | 1M | 10M | lives |
|---|---|---|---|---|---|
| KV (K and V, 16 layers, FP8) | 33.8 KB | 8.9 GB | 35.4 GB | 354 GB | blocks: RAM, past the budget NVMe |
| centroids (64 x BF16 a bucket, 8 keys a bucket) | 256 B | 0.07 GB | 0.27 GB | 2.7 GB | RAM, always |
| a block's bucket table (64 starts) | ~4 B | - | - | 42 MB | RAM, always |
| DeltaNet states | - | 151 MB | 151 MB | 151 MB | RAM |
| window ring (512 x 16 layers) | - | 17 MB | 17 MB | 17 MB | RAM |

- a closed block's keys and values are rewritten in **bucket order** (the block's 512 rows permuted by Ward's labels,
  the table its 64 starts): a picked bucket is one contiguous read (~8 rows, ~17 KB a layer), on NVMe as in RAM.
- the index keys are not kept: recomputed from K (its unrotated dims are the position-free part) if a block is ever
  re-clustered; the centroids and the table are the index.
- RAM: 110 GiB budget less the weights (~19 GB with the BF16 head) and the always-resident rows: ~85 GB of KV blocks
  - every block of a sequence to ~2.4M tokens; past it a block cache (the least recently picked out), the rest on the
  NVMe as one file a sequence. the file is the conversation: the slot store's state for a tiered sequence is its file
  plus the RAM rows, so a 10M context survives a restart without a re-read.

### a decode token at 10M (the bytes it reads)
- weights: 13.7 GB of matrices + the head 2.54 = ~16.2 GB.
- the index: every closed bucket's centroid, each layer: 1.31M x 128 B = 168 MB a layer, **2.7 GB a token** - a sixth
  of the weights; FP8 centroids or int8 dots (0.7.3's) halve it. the paper's tree read cuts it further but loses
  accuracy past 1M (their GLM: RULER 55.8 tree vs 66.8 flat at 10M).
- the keys and values read: (4,096 + 516) x 2,112 B x 16 = **156 MB** - RAM in ~0.6 ms; cold from the NVMe (~7 GB/s,
  0.1's measured reads) ~22 ms. the share that is cold is the hit rate of consecutive tokens' picks against the block
  cache: **unmeasured** - night5's documents give it (the picks of a held document's last 32 positions, in order).
- so ~19 GB a token: ~13 tok/s plain at the box's ~256 GB/s, before the MTP head's drafts and any NVMe misses.

### a prompt's cost
- the weights' FLOPs: 2 x 24.35B = 48.7 GFLOP a token; the attention under the read a constant ~4.6K keys a query.
  the box's dense matmul rate on this model is **unmeasured**: at 20 TFLOPS effective a cold 10M read is ~7 h. an
  agent does not read 10M at once - the context grows over a session, each turn's new tokens read once, the rest
  kept (the tier file) - but a cold 10M prompt is an overnight job, and the README says so.
- Ward at a block's close: 128 pools, ~6-10 rounds of a 128 x 128 product; in a prompt all of a step's closed blocks
  at once (lsa.py batches them over blocks).

### the order
0. **the dense family** (q35): the gguf (bits against the safetensors), the forward against HF's on the Halo - logits
   within the bound, then the fingerprint; MTP drafts. 262K native, dense attention. nothing new but the family.
1. **the read, in RAM**: the maps and YaRN in the gguf (or a sidecar), ik/iq, Ward at block close, the centroid scan
   and the pick, the read handed to the attention as an index list (sparse_attn's shape). the bits against the
   oracle's read; the model's tail loss against night5's quality table; RULER-style recall to 2.4M (all RAM).
2. **the tier**: blocks in bucket order, the block cache, the NVMe file a sequence through `reads`/`fetchq` (the
   fetcher's 7 GB/s); the same bits as step 1 at every cache size (the cache changes where a row is read, never which).
3. **10M**: a 10M conversation built over turns; recall and decode speed at 1M, 4M, 10M - the release's number.
- later: the KV compressed (DeepSeek-V4's pooled rows, a small compressor distilled against the uncompressed model)
  - the second half of the paper; FP8 centroids; the head quantized.

### tests (each seen to fail first)
- Ward and the pick (host C) against lsa.py's `buckets` / `served_read` on recorded blocks: the same labels, the
  same read, every key (ties to the lower index, as theirs).
- the block rewrite: a block's rows read back in position order equal the rows written (any permutation the labels
  give); a corrupt table refused.
- the tier: the read's rows the same bytes from RAM and from the file, the cache at 0, 1 block and all; a file of
  another sequence or a short file refused (the identity, as seq_load's).
- the model: step 0's logits against HF's (Qwen3.8-27B, then -vibes); step 1's tail loss against night5's.

## vibes-flash: LFM3 (lfm3) (design, 2026-11-17)

the operator's: vibes-flash - LiquidAI's LFM3-1.7B liberated (the refusal direction of layer 12 projected out of its
writers through their post-norms) and trained on recipe v, on each grid it ships in: NVFP4 and Q4_0 (each its own
in-quantizer run), and BF16 (the NVFP4 run's values). 10M context with LSA on its six full-attention layers. brought up
here first (CUDA, battlestation: the oracle, the trainer and the files are here), the Halo after (the operator).
step 1 of three: the model (this section); then the sequence and the engine; then LSA.

- **references**: Liquid's modeling code (the checkpoint's own modeling_lfm3.py, LFM Open License v1.0) is the
  oracle - its zero-tail rope is the model. llama.cpp's graph (src/models/lfm3.cpp, lfm-base.cpp: our build at
  /mnt/data/rl/llama-lfm3, with the NVFP4 scales its upstream drops) matches it on identical tokens (log-probs within
  0.08 past 100 tokens, BF16's noise); its intermediate tensors (llama-eval-callback) are the per-op reference.
  transformers' built-in Lfm3 is not the model (v5.23 and main rotate all 64 pairs: KL 0.047 at 4K, growing with
  position; huggingface/transformers #50853, Liquid's config fix pending) - never a reference here.
- **the file** (`general.architecture` lfm3; 24 layers, D 2048, vocab 128,000 rows - 125,033 tokens -, eps 1e-5,
  native context 262,144):
  - layers 0, 1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23 (13): the short convolution - shortconv.in_proj [2048 ->
    6144: B, C, x], shortconv.conv [7 taps x 2048] (depthwise, causal from a zero state), shortconv.out_proj
    [2048 -> 2048]: y = out_proj(C * conv(B * x)); no activation. a sequence's state the last 6 rows of B * x.
  - layers 2, 6, 10, 14, 18, 22 (6): full attention; 4, 8, 12, 16, 20 (5): sliding-window attention (256 keys). both:
    attn_q [2048 -> 16 x 128], attn_k / attn_v [2048 -> 4 x 128], attn_q_norm / attn_k_norm [128] (RMS a head),
    attn_gate [2048 -> 16] (a scalar a head: out_h *= sigmoid(gate_h)), attn_output [2048 -> 2048], scale 1 / sqrt(128).
    the rope NEOX (pair i with i + 64): full attention base 1e6 with the zero tail - pairs 0 .. 31 at base^(-2i / 128),
    pairs 32 .. 63 unrotated (the file's rope_freqs: factor 1e30 on them, applied to full attention alone); sliding
    attention base 1e4, all 64 pairs, no factors.
  - every layer: attn_norm -> the operator (conv or attention) -> post_attention_norm -> += residual; ffn_norm ->
    SwiGLU (ffn_gate, ffn_up [2048 -> 7680], ffn_down) -> post_ffw_norm -> += residual (RMS norms, weight w not 1 + w).
  - the head: output_norm, the embedding tied (token_embd BF16, never quantized).
  - NVFP4 files: every matrix NVFP4 with its F32 .scale beside it (q35's reading: geo.c); Q4_0 files the same
    matrices Q4_0; the norms, conv taps and rope_freqs F32 in both.
- **a sequence's state**: the conv's 6 rows a layer (13 x 6 x 2048 F32, 0.6 MB); sliding attention a ring of 256 rows
  a layer (5 x 256 x 4 x 128, K and V); full attention every row (6 x 4 x 128 x 2 values a token: 12 KB in BF16,
  6 KB in the cache's Q8_0 - 10M tokens ~65 GB, LSA's tiers' business). rollback: q35's ring of slots for the conv
  (q4x_conv's `slots`), the attention rows past a position never read again.
- **the kernels**: reused - rms, embed (BF16), mv / mm (BF16; NVFP4 with its scale), q4x_conv (7 taps <=
  Q4X_CONV_TAPS_MAX 8; its ring), SwiGLU, add, argmax / top. new or widened:
  - **Q4_0** (ggml 2: 32 values, an f16 scale, 4-bit codes - 8): a type for quant.h and mv / mm, against ggml's
    dequant bit for bit, as Q2_0 was.
  - **the rope's zero tail**: q4x's NEOX rope (Q4xRope, YaRN's fields - the 10M stretch needs them) with a rotated
    pair count below dim / 2 and the full dim's progression - one rope, not a second.
  - **attention**: q35's decode attention is the shape (flash decoding over the Q8_0 cache, the gate on the merge),
    fixed at head 256 (its 1 / 16), a gate a value; LFM3's head 128, a gate a head, and a 256-key window on five
    layers. widened: the head dim, the gate's stride and a window as arguments (decisions below).
  - B * x and C * y: an elementwise multiply of strided thirds (ops' family).
- **the shape**: q35's - src/lfm3/ and include/osmos/lfm3/ (geometry, roles, forward), the shared parts shared; the
  engine's family `lfm3` (hip_engine_lfm3.c) later, with the sequence.
- **the order** (tests first, each seen to fail): Q4_0 against ggml's dequant, bit for bit; the geometry - every
  tensor in a role, the layer types from the file (the per-layer head_count_kv: 0 for a conv layer), refusals (a
  missing .scale beside an NVFP4 matrix, an unknown tensor, a conv not 7 taps); the zero-tail rope against Liquid's
  inv_freq; the forward one sequence, one block at a time against llama.cpp's intermediate tensors, then the logits:
  BF16 against the oracle on fixed ids (2K and 8K tokens: past the sliding window, where the built-in class drifts),
  NVFP4 and Q4_0 against llama.cpp on the same files (KL, top-1).
- **done when**: the forward's logits match the oracle (BF16) and llama.cpp (NVFP4, Q4_0) at 8K tokens within the
  tolerances the tests state; the CUDA build passes them on battlestation.

decisions (operator, 2026-11-17):
- attention: q35's kernels widened - the head dim, a gate's stride (a value or a head) and a window as arguments; one
  kernel for both families, q35's tests still its bits.
- the first file brought up: BF16 (the oracle's own maths: a mismatch is the forward's, not a grid's), then NVFP4 and
  Q4_0 (their types alone added, against llama.cpp on the same files).

revised (operator, 2026-11-18) - the release as it ships, brought up on the Halo:
- **the files**: mrsirg97-rgb/vibes1.7b (recipe v ii) - vibes1.7b-Q4_0.gguf (1.36 GB, the model: trained on the Q4_0
  grid), vibes1.7b-BF16.gguf (the same values in BF16), vibes1.7b-lsa-maps.safetensors (step 3's); ~/Models/vibes1.7b,
  every one against the release's SHA256SUMS. no NVFP4 file: its per-matrix scales leave the schema (Lfm3Layer's
  s_* fields), every matrix the file's one type.
- **Q4_0 first**, not BF16: the Q4_0 file is the trained model, and the oracle reads the file's own values - Liquid's
  modeling code in F32 on the GGUF's dequantized weights (hy4's oracles' way) - so a mismatch is still the forward's,
  not a grid's. BF16 the cross-check after (the same values: the forwards' logits close).
- Q4_0's kernels (decode, mv, mm) landed first, IQ4_NL's shapes (2f78256): one token 205 GB/s on the FFN; a prompt's
  matmul ~3.6 GB/s of weights at 256 tokens - step 3's to tune.

## vibes-flash: LFM3 step 2 - the sequence and the engine (design, 2026-11-18)

step 1's forward (one sequence, rows by position, one convolution state) becomes the engine's: hy4's step-2 shape.

- **runs**: lfm3_step_runs - several sequences' consecutive tokens one step (LFM3_MAX_RUNS), every matrix read once
  for all, each sequence's convolution states and caches its own: a token's bits however the sequences share the step
  or a sequence is split into steps. the kept rows' logits on the device (lfm3_row_logits; a row kept from its
  sequence's prompt end - 1: lfm3_seq_prompt), lfm3_greedy (ops_argmax). lfm3_step stays the checks' one-sequence form.
- **rollback** (LFM3_MAX_BACK tokens: a drafted round's): a convolution's states a ring of LFM3_MAX_BACK + 1 slots
  (q4x_conv's / lfm3_shortconv's: the state after each of a step's last tokens in its slot - a rollback reads an
  earlier one); a full layer's rows past the position never read again; a sliding layer's cache a ring of
  window + max_tokens + LFM3_MAX_BACK rows (AttnShape's slots): a step's tokens past its first, and a rollback's,
  never overwrite a key a later token's window still reads (2,312 rows at a 2,048-token step, against max_ctx).
- **state**: hy4's (state_parts.h): a header (format, the identity - fnv of the geometry, the ring, the model's file -
  the position), the parts (each convolution's current state; a full layer's K and V rows below the position; a
  sliding layer's whole ring), the sum. load refuses another identity or format, a size not its position's, a damaged
  string - the sequence then empty; its reach 0. a failed step refuses its sequences until a load (lfm3_seq_fail).
- **text**: the tokenizer's pre `lfm2` - llama.cpp's LLAMA3 split (the checkpoint's tokenizer.json: the Llama-3
  expression, ignore_merges: a pre-token that is a token taken whole) - fixtures from HF tokenizers on the
  checkpoint's tokenizer.json. the chat: ChatML's turns (<|im_start|>role ... <|im_end|>), <think> (the generation
  prompt opens it; enable_thinking false: <think></think>), tools as JSON lines in <tools> in the system turn, a tool
  turn's <tool_response>; calls Qwen3.5's XML (<tool_call><function=..><parameter=..>) - parsed by Qwen's parser,
  rendered by the template's own branches (its own file: chat_lfm3.c), fixtures from the template itself (jinja2).
- **the engine**: the family `lfm3` (hip_engine_lfm3.c): every weight resident, one math (no read: step 3's), no
  drafter yet (block 0); osmos-serve and osmos-api end to end.
- **the order** (tests first, each seen to fail): runs and rollback and state in test_lfm3_forward_gpu (two sequences
  in one step their alone bits; a rollback's tokens again the same bits; a state saved and loaded the next step's
  bits; a damaged one refused) and the ring past the window against the 2,048-id fixture; the tokenizer's fixtures; the
  dialect's; then the engine, served.

## vibes-flash: rope (measured, 2026-11-18)

vibes1.7b trained on 16,384-token examples, native rope (the config's: no YaRN); its card's long-context LSA numbers
ran static YaRN x40 over 262,144 (incarnate lsa.py). measured (lfm3_rope_nll: the last 2,048 tokens' NLL after a
P-token read; wiki to 40K, a PG-19 test novel and llama.cpp's source to 512K): x40 the worst everywhere (0.1-0.4 nats
over the best); native the best to 16-32K, then the worst - past training's length it degrades (wiki 24K: 3.17
against x4 2.68; a 24K fixture of Liquid's own code shows it, osmos matching, KL 4.4e-5); each factor wins a band:
native to ~32K, x2 to 128-192K, x4 to 256-512K, x8 at 512K on the novel (code: x4 by 0.007). so the stages are a
table (Lfm3Stage {from, factor}, YaRN over the native 262,144), each boundary its bracket's midpoint
(LFM3_STAGE_X2/X4/X8_FROM: 32K, 160K, 384K). the 2M pack's needles (0/2 at 1.9M, 6/6 to 524K) ran the old stages
(native to 262K); a 1M pack and its needles on these: 0/1 (10% depth, ~940K back: a confident invention; the
prompt 1.04M tokens in 488 s). the pack 512K (the operator's, 2026-11-19): 6/6 needles to 524K (10/50/90% depth),
the forward 2M-capable for a model trained past it (a retrain, or vibes27b).

## 0.12.0: Inkling-2-Mini - the looped Inkling (design, 2026-11-20)

the operator's: Thinking Machines' Inkling-2-Mini (26B, ~2B routed active, 5.4B effective with its passes), served
from the release itself - tools/convert/ink2_ref_gguf.py --name Inkling-2-Mini, as Inkling-2-Small's reference - with
its own block drafter. the family's code (src/ink2, osmos_ink2) carries it; what is new is its loop.

**the file**: the release converted, no value changed (ink2_ref_gguf.py --check on layers 0, 6, 19, 20, 23: every
sampled value the checkpoint's): the routed experts of layers 0-19 NVFP4 with a scale an expert, of 20-23 MXFP8 -
both paths osmos has (Inkling-2-Small's tail MXFP8 too) - 19.6 GB. Mini's checkpoint is Small's names plus the loop's
(a core layer's 12 controllers, the two cross-pass query tables); its MXFP8 scales a row's every 32 values, as Small's
(hf_quant_config's [32, 32] block not the stored layout). the loop's keys and names unsloth's (inkling2.num_loops,
inkling2.loop.*, loop_*), block_count the 48 cache slots.

**unsloth's GGUF, why not**: first chosen (2026-11-20), then dropped the same day: it is the release's values
(checked: 508 BF16 / F32 tensors bit-identical to upstream's conversion, NVFP4 x .scale the release's), but its layers
20-23 BF16 - and no expert path reads BF16 (no QTYPE_MV_TOK / QTYPE_MM: I had said otherwise, wrongly); new kernels
for a tail the release holds as MXFP8, which osmos reads. its keys are upstream llama.cpp's merged inkling2's
(#32694: attention.relative_length, shortconv.l_cache, SiTU's betas the softcaps, head counts an array a slot, gate
and up fused - gate rows first - with one scale) except its loop's, a pre-merge fork's (upstream's own is
inkling2_loop, loop.start / .end / .count: it refuses unsloth's file at blk.24). osmos reads that dialect
(INK2_KEYS_UPSTREAM) as far as its BF16 experts, which it refuses by name. upstream's merged convolve applies the
residual and the 1/sqrt(taps + 1) scales (ours), Small's unsloth GGUF did not (INK2_KEYS_UNSLOTH_SMALL).

**the loop** (upstream llama.cpp's src/models/inkling2-loop.cpp, the one implementation; transformers has none):
24 physical layers - a prelude 0-5, a core 6-17, a tail 18-23 (`loop.core_start` 6, `loop.core_end` 18, `num_loops`
3, attn_res's block 6: the core whole blocks). a token runs the prelude once, the core three passes - each pass from
the prelude's output and its attn_res blocks, not the pass before's - then the tail once on the last pass's output.
each pass of a core layer its own cache slot (KV, the short convolutions' states): 24 + 2 x 12 = 48, the file's
`block_count`; the weights the physical layer's. in a pass after the first, a core layer's inputs are controlled by
a message from the pass before: message c (q, k, v, ffn) = mix(bank, bank_out, query c) - attn_res's depth attention
(the operator osmos has) over the previous pass's core blocks after its first and its output, with the layer's four
queries; then input' = (1 - forget) input + gain message, gate = down(concat(rms(input), rms(message))) (rank 64),
gain, forget = tanh(their matrices of gate). every core layer's q, k and v inputs controlled each by its own
message - a sliding layer's too, its three then apart (each through its attn_norm; unlooped they are one). the four queries a core layer i (from 6): q = loop_res_query[2i], k =
loop_kv_res_query[2i], v = loop_kv_res_query[2i + 1], ffn = loop_res_query[2i + 1] (upstream's converter's order,
checked: unsloth's tables against upstream's per-layer loop_msg_query, every column equal). unsloth's loop_attn is
upstream's q controller, loop_mlp its ffn's.

**the work, in order**: (1) the schema - Ink2Geometry's loop (core start / end, passes, gate rank, slots) and its
keys (Ink2Keys: ours, unsloth's Small's, upstream's); Ink2Weights' loop tensors (12 controllers a core layer: down,
gain, forget for q, k, v and the MoE; the two query tables) - refused by name where absent or misshapen, as every
role; each role spelled in each dialect (one table). done: test_ink2_mini_weights. (2) its tests first: test_ink2_weights on the Mini file (the
geometry, every loop role, a broken copy refused); test_ink2_loop_gpu against upstream llama.cpp's own taps
(llama-eval-callback on its conversion of the release: each slot's output and the logits at 64 and ~2K tokens,
held within the experts' BF16 rounding - the oracle's experts are the release's NVFP4 rounded once to BF16 by its
converter, ~2e-3 relative (its MXFP8 exact in BF16), osmos's the exact values); a pass split across steps the same bits. (3) the
forward - the slots, the prelude's output and blocks kept for each pass, the bank, the control (one kernel: the two
norms, the rank-64 down, tanh gain and forget, the mix). (4) the drafter (`dflash` + a DSpark Markov head, taps at
unrolled slots 5, 23, 41, 48 - a new kind: its own loader and driver, the shared DFlash core's where its math is
the same). (5) the pack, numbers, needles.

**the oracle**: upstream llama.cpp (29b52d3, "model : Inkling 2 Mini") built for gfx1151 at ~/Projects/ref (the
operator's: upstream cloned for this), on its converter's GGUF of the release (52 GB, experts BF16; a context of
4,096 - its default, the trained 1M, does not fit beside it). it answers ("The user asks: ..."), 12.9 tok/s.

**not now**: unsloth's GGUF served (BF16 expert kernels for its tail); upstream's inkling2_loop names (its own
conversion: per-layer loop_msg_query, loop_*_ctrl_*).

### 0.12.0: the prompt, measured and made faster (2026-11-21, low-power unless named)

**where a prompt's time went** (rocprofv3 --kernel-trace over a 37K-token prompt in 4,096-token steps, Mini, the
whole membrane): the dense BF16 matrices 43% (mv's wide kernel - no mm path read BF16), the full layers' attention
25%, the experts 17%, the rest the attention residuals, norms, convs and the loop's controls. INK2_PROFILE now times
a sliding layer's attention and a full layer's apart.

**the attention, the same bits** (ac9ef82, f322ba7, 65be898): a block 8 row tiles for G = 3 (24 waves: each decoded
K / V tile serves 24 rows of 16, not 12); a row's max and sum by DPP row_xmask (__shfl_xor's partners in registers,
not ds_bpermute through LDS); a Q8 / Q5 tile decoded by f16 products (the F32 product exact, its one rounding the
same); the tile's threads key-major (V^T's stores no 16-way bank conflict); the running fold's (gm, gl) in LDS (read
at a unit's end only: spills 116 -> 72 bytes a lane); the softmax's rows and the P.V slices unrolled (the compiler had
indexed m[], l[] by m0 with a branch a row); a row's max one v_max_f32_dpp a step (fmaxf's move, canonicalize, max:
the scores are never NaN). Mini's full-layer attention a prompt token at 128K / 512K / 1M keys: 221 / 920 / 1,870 us
-> 126 / 548 / 1,122; Small's 512K 1,409 -> 1,199. DUMP's bits the same (Mini, Small; Q8 / Q5 and f16; 16K, 128K,
512K, 1M). **the bit-changing redesign, not taken**: upper bounds by switching parts off (-DFA_P, a variant library
each): the whole softmax gone (reductions, rescale) only ~20% at 512K, exp2 for expf ~5%; with Q's fragments not
spilled (most of QK dropped) 385 us against ~600 - the spills around QK the cost, not the softmax. a 32-key softmax
adds a second score fragment (more spills). the next lever Q in LDS: 96 KB at 8 row tiles, past the 64.

**the cache's values Q8** (0a40933): a pack's `kv_q8` (osmos.json; osmos-serve's --kv-q8; Ink2Options' values_q8):
a full layer's values Q8 records as its keys (ink2_fa8), not Q5 - Mini's 14 -> 17 KiB a token, 1M 14 -> 17 GiB
(8 full-layer slots: layers 5, 11, 17, 23, the core's 11 and 17 three passes). against llama.cpp's F16 cache: Q8 /
Q5 KL 2.9e-3 / 2.7e-3 at 64 ids, 1.3e-3 / 1.4e-3 at 2,048 (its own GPU / CPU 3.0e-3 / 1.2e-3) - no difference
measurable at these lengths; taken for Mini because it has the room (~40 GB at 1M of 128) and Q5 was never tried on
code with it. Small keeps Q5 (256K's fit). the other families refuse the flag.

**the dense matrices on WMMA** (784938f): Mini's dense weights are BF16 as released (q, gate, out, k, v, rel, the
router, the head, the loop's controls). mm takes BF16 by name - ink2's mm_takes, not mm_known's table, so Hy4's and
osmos1.7b's BF16 matrices stay the matvec's - each weight its f16 in the kernel: all but those below f16's normal
range, 322,439 of 1.93 G (0.017%), each within 2^-25 of its value. mmsweep bf16, 2,048 tokens: q / gate 5,839 ->
1,008 us, out 6,153 -> 1,661, k / v 2,111 -> 332 (5-6x); at a token the default 128 x 8 x 8 197 / 217 / 190 GB/s
against the matvec's 209 / 205 / 176 - so a 2,304-column row (18 slabs of 128) takes 9 waves (228 / 200 GB/s), 3,072
columns keep 8, a 64-column row (the gains, forgets) one 64-value slab; the gemm takes the tile's shape, so a row's
bits are its own at every count (test_mm_gpu's BF16 case: 1, 16, 65, 2,048 tokens). the WMMA path wants f16 inputs:
the loop controls' two norms and the MoE's write their matrix's f16 beside them (ops_rms_x16_at), not a conversion
launch each (353 -> ~160 a token; the same bits: the logits' hashes, prompt and decode rows). an 8K prompt 500 ->
1,028 tok/s, 32K 604 -> 954; decode 23.7 -> 23.9. against llama.cpp (values Q8): KL 2.9e-3 / 1.1e-3 at 64 / 2,048
ids; Q5's 64-id max 7.3e-2 (bound 8e-2: one sharp row, the f16 inputs' rounding). **Small's bits**: caught at the
release check (Small's pack through 0.11.2's, 0.11.3's and this engine: an 8K prompt's 64 tokens another hash; a
bisect named 784938f) - Small's sliding layers' sink projections are BF16 (4,608 x 48: 48 rows tile), so they had
moved to mm too. the BF16 path is now the model's (f->bf16_mm: its attention's q BF16 - Mini's dense weights), not
a matrix's: Small's sink stays the matvec's, its hashes 0.11.3's again (8K and 2K, plain and drafted); Mini's
logits the same bits as before the fix (test_ink2_loop_gpu's KL to the digit).

**the needles** (performance): on the earlier build (Q5 values, the dense matvec) 128K and 512K at 10 / 50 / 90% all
found (512K read at 317-319 tok/s, 28 minutes each); on the release's (784938f: kv_q8, the dense matrices on WMMA)
512K at 10% found (355 tok/s, 25 minutes) and 1M at 10% - 1,000,652 tokens, the fact 900K before the question -
found (212 tok/s, 79 minutes). 1M at 50 / 90% not run (the operator's call: the farthest recall the one). a deep
prompt is the full layers' attention's: the dense matrices' 2x is a shallow prompt's, 512K +12%.

**the numbers** (performance, osmos-api, one conversation; drafted / plain): decode, three short questions 33.5 /
25.7, 42.4 / 26.6, 35.1 / 25.7 tok/s; a coding task 49.6 / 25.2; after a 131K prompt 24.2 / 17.0. prompts (plain)
2,969 / 37,375 / 131,087 tokens at 1,001 / 1,045 / 775 tok/s (drafted's within 3%).

### 0.16.0: the consolidation (plan, 2026-11-23)

**the bar**: AGENTS.md and SCOPE.md, across the engine. Two of three 0.15.x memory bugs lived in a private copy of a
shared concept (Qwen's room check), where a fix to the shared code never reached; this pass makes one shape for each
concept and holds every module to its contract. No features ride along; behaviour changes only where a bug is fixed.
Each change: design -> schema (the header) -> tests that fail first -> implementation. The inventory: four read-only
audits (memory ownership; duplicated per-family code; errors, constants, contracts; structure and the untrusted
boundary), each finding a candidate until a test reproduces it.

**the checks** (the operator's call: the whole gate once, at the end): each phase - make tests, test_api,
test_install, the GPU tests of the code it touched, and each pack's speed run, its answers' hashes 0.15.2's
(~/bench/gate153/quick.sh, ~40 minutes); the release's end - make gpu-tests (the guard's default floor; a test
that needs another says why), every pack (Mini, osmos1.7b, Qwen, Hy4-flash, Small, DeepSeek) through osmos-serve
--budget auto - slot, parallel and turn tests, Mini's sample test, DeepSeek's fill test - and CI's host and sanitizer
jobs (podman) (~/bench/gate153/gate.sh). Two phases take more when they land: phase 3's ledger the GPU suite (it
counts every allocation), phase 4's budget the --budget auto serve runs (it changes the sizing).

**phase 1 - the bugs** (each a failing test first; small, independent):
- Inkling's greedy pick (src/ink2/hip_forward.c ink2_greedy) never refuses a NaN row: it returns true with token -1;
  every other family refuses (src/mem/hip_kept.c kept_greedy).
- osmos1.7b's refused load (src/lfm3/hip_lfm3_seq.c refuse): an unchecked hipMemset, then "empty" - a sequence that
  says it is empty may hold the last one's conv state. q35's and q4x's resets mark the sequence broken instead.
- the overflow flag's reset unchecked at 9 sites (q4x, hy4, q35, lfm3, ink2 x3, ds4 x2): a failed reset leaves every
  later step refused as "an activation past f16's range".
- Hy4's kernel scratch (kernels/hy4.hip: wst / wcnt in function statics): one allocated and the other refused, the
  next call launches with a null; never freed; shared by two engines.
- token ids unchecked against the vocabulary on Inkling, the 27B and Qwen (an out-of-bounds GPU read); DeepSeek, Hy4
  and osmos1.7b check - one check, in osmos_batch, for every family.
- Qwen alone refuses max_tokens past max_ctx and sizes its step to the context at max_tokens 0; the others clamp.
- osmos1.7b and the 27B report the GPU's free memory as their room: no RAM bound, no --fill.
- hy4_seq_draft returns 0 for a broken sequence (the contract: -1 with why); Qwen's state load copies its header's
  last tokens unchecked into the n-gram lookup (Hy4 checks them).
- syncs unchecked before memory is released (hy4, q4x, ink2, ds4): a failed sync then frees what kernels may read.
- osmos-serve's GEN line parsed by atoi / atol (garbage read as 0); its flags and env alike - one strict parser.

**phase 1, as it went**: five fixed, each a test that failed first - Inkling's NaN pick (the shared kept_greedy),
token ids (osmos_batch), a step's size (osmos_step_tokens), the room (osmos_room), a draft's token (oseq_draft /
_all). Moved: the four a failed GPU call shows (osmos1.7b's reset memset, the overflow flag's resets, the unchecked
syncs, Hy4's scratch) to phase 2, tested through its fault seam - a test can make no real HIP call fail; Qwen's state
header to phase 4's shared check; GEN's parse to phase 5.

**phase 2 - one error shape** (osmos/err.h): `bool osmos_fail(char err[OSMOS_ERR], const char *fmt, ...)` (the first
cause kept, always false), `bool osmos_hip(hipError_t, char err[OSMOS_ERR], const char *what)` (the call's own
reason), one OSMOS_ERR for every buffer; the family named once, by the engine's dispatch; a cut message ends visibly.
Replaces 11 *_fail helpers with differing rules (prefix or none, first or last cause, NULL-safe or not) and 25 error
sizes; a refusal says its cause (a memory refusal read "the Engram's gates could not be read"). Its fault seam: a
test build's osmos_hip fails the call it names, so a failed GPU call's path is tested, not assumed.

**phase 2, the design** (the inventory: ~45 fail helpers - static `fail` in most files, `<fam>_fail` in six, a
prefix in some, the first cause kept by gguf alone; 25 error sizes, 256 but JSON's 128 and ANSWER's 160; 596 HIP calls
in src/, 24 cast to (void), ~30 dropped as statements):
- **osmos/err.h** (host): `OSMOS_ERR 256`, every `<X>_ERR` its name (one size: a buffer handed down never cut);
  `bool osmos_fail(char err[OSMOS_ERR], const char *fmt, ...)` - the first cause kept (a later wrap adds context, never
  replaces it), NULL err allowed, a cut message ending "..."; `void osmos_context(char err[OSMOS_ERR], const char
  *who)` - "who: " before the cause, once (the family named by the engine's dispatch, not by every helper). Every
  helper above becomes osmos_fail; a site's message names its cause (a refused allocation "GPU memory refused (the
  Engram's gates)", not "could not be read").
- **osmos/err_hip.h**: `bool osmos_hip(hipError_t e, char err[OSMOS_ERR], const char *what)` - true on success, else
  osmos_fail("<what>: <hipGetErrorString>"). Which calls go through it: every one whose failure leaves state the
  code then relies on - a memset (the overflow flag's reset), a copy, a sync before memory is released or a result
  read, a launch's error; a destroy's frees are exempt (nothing left to refuse), and say so where they are.
- **the fault seam**: `bool osmos_hip_fault(const char *what)` - false in the library (a weak definition); a test
  links its own, naming the call to fail, so osmos_hip reports that call failed without HIP failing. A link-time
  seam: nothing installed at run time, nothing in a production build's path but one call.
- **the tests** (each failing first): err.h's rules on the host (the first cause kept, the context once, a cut
  message marked, NULL err); through the seam - a failed overflow-flag reset marks the forward broken and the next
  step refuses with that cause (every family); osmos1.7b's failed reset leaves the sequence broken, not "empty"; a
  failed sync before a release keeps the memory and fails the forward; Hy4's scratch half-allocated refused, never
  launched with a null.
- **the order**: err.h and its host test; each family moved to it, one commit a family (its messages' tests updated
  with it); then osmos_hip and the seam, and the four bugs, each a test through it first.

**phase 2, as it went**: osmos/err.h (one size for 25, ~45 helpers to a few thin formats over osmos_fail, the family
named once by the dispatch); the first cause kept asks a call's buffer to come empty - the 17 engine entry points and
each osmos-serve request empty theirs, 57 buffers declared without a start now start empty (an uninitialized one's
garbage read as a cause: osmos-api's refusals came back "\x01\x01"), the tests hand each refused call an empty one; the
fault seam (osmos/err_hip.h). The GPU-failure candidates through it: the overflow flag's resets one shared, owed reset
(osmos/gpu/overflow.h, every family and Inkling's drafter); osmos1.7b's refused-load reset checked (a failure breaks
the sequence); Hy4's indexer scratch the forward's own, made whole. Not a bug, read whole: the "unchecked syncs before a
release" - each step's own sync is checked; the second is the failed path's drain, where a failed sync is a faulted
device with no kernel left to read what is released (osmos-serve exits on a lost GPU), and the rest are destroys'
(exempt) and a profiler's.

**phase 3 - memory ownership** (SCOPE.md): the build ledger as a component the engine owns - created in osmos_create,
destroyed in osmos_destroy, borrowed by each family's constructor (its options), every allocation of the engine's
tree counted against it, later sequences too; no open / close bracket, nesting or generation ids (0.15.2's version:
sweep-152-with-ledger - its measured settle, the plan's whole grains and its tests carried over). oseq_reset - a
sequence emptied in place, its memory kept - one per family, replacing five private 'refuse' copies; osmos-serve's
conversation restart uses it, so a restart never allocates (0.15.2's ledger met a free-and-reallocate there). A
sequence's broken state, one contract: a step refused before any work (its checks) leaves the sequence as it was -
Inkling's marked it failed ("a sequence of another forward or failed"), osmos1.7b's did not (phase 2's
test_engine_errors_gpu found it); a step failed partway through breaks it, and a reset mends it. Built
whole: the engine's sampling buffers at create, not first use; taps, lanes, the NPU and Hy4's drafter as constructor
options, not attached after; the environment knobs that change bits or memory (Q35_HEAD, HY4_DFLY_HEAD8,
OSMOS_LFM3_STAGES, INK2_MEM) options or gone. --fill past the machine fails closed (the operator's call, 0.15.2).

**phase 3's finish line** (the operator's: "everything should follow SCOPE.md's deterministic lifecycle for memory"):
every allocation the engine makes owned by one component with its _create / _destroy; what a constructor is handed,
borrowed and never freed by it; what it makes, freed by its destroy, by name, in reverse; no global or static holding
memory, nothing made lazily at first use; one ownership tree from the engine - its destroy returning every byte its
ledger counted (a test: the ledger's count back to zero at the engine's destroy, every family).

**the ledger, a component** (the order of its commits, the build green after each): (1) osmos/mem/ledger.h -
`OsmosLedger *ledger_create(uint64_t ram_kept)`, `ledger_create_room` (a test's room), `ledger_destroy`; its calls take
it (ledger_malloc / host_malloc / free / host_free, reserve / keep / release for HSA's and mapped slots, left /
left_settled / why); a NULL ledger counts nothing; its test the 0.15.2 one's, mutation-checked, its settle and the
plan's whole grains measured there (sweep-152-with-ledger). (2) the engine makes one in osmos_create (the options'
fill) and destroys it last in osmos_destroy; the family table's create given it. (3) the shared memory modules take it
(upload, host / HSA slots, buffers, experts, experts_fit_now). (4) each family's forward borrows it - one commit a
family, its sequences through their forward. (5) the pointer-walked destroys freed by name; --fill fails closed; the
full GPU suite.

**phase 3, as it went**: SCOPE.md's lifecycle on every byte - the finish line met, and checked byte for byte.
- the ledger a component (osmos/mem/ledger.h; ledger_hip.h its HIP calls - host code includes the first): made first
  in osmos_create, destroyed last, the family table's create given it, each family's forward borrowing it; 0.15.2's
  thread-local bracket, nesting and generations gone (the ledger lives as long as its engine). --fill fails closed:
  the engine's first allocation refused, osmos-serve not started, the levers named in one message.
- every shared memory module takes it (upload, the q8 head, step buffers, host slots, experts, experts_fit_now - which
  now honours --fill: it read FIT_RAM_FREE whatever --fill said); HSA's slots a component (hip_slots_create /
  _destroy), not a process's static found at a first use; the NPU binding's A buffer through it.
- every family through it, one commit a family; each component's buffers recorded as made and freed from the record
  (osmos/gpu/bufs.h's GpuBufs grown into a record of device, pinned and mapped buffers, adopt for a read tensor) - the
  pointer-walked structs gone (Q4xBuf: 0.15.2's double free; DeepSeek's Scratch; DFlash2's DfBuf) and every hand-kept
  free list with them (Inkling's, Hy4's, DFly2's, DeepSeek's drafter's four, the 27B's).
- the test that closes it: test_engine_ledger_gpu - the library's every HIP and HSA allocation (tests/gpu/
  alloc_count.h: the linker's --wrap) the ledger's count byte for byte, built, with sequences, after a prompt and a
  drafted round and a sequence's destroy, and nothing held after osmos_destroy / osmos_close: every family (osmos1.7b
  3032.83 MiB, Mini 21327.33, Small 18812.72 at its smallest, Qwen 44441.73, Hy4 17906.46, DeepSeek 74256.38 at 64
  GiB, the 27B). It found a leak no other test saw: Mini's destroy freed from hand-kept lists, and 23b2726 (the
  decode's batched norms) added five buffers to the table and none to the lists - 11.3 MiB of GPU memory an engine
  (every osmos-serve rebuild, every fit_sized sizing build). Fixed by structure (the record), not by five names.
- constructed whole: oseq_reset (a conversation's restart allocates nothing - 0.15.2's ledger met a restart refused
  the memory it had just given back); the engine's sampling buffers at create; DeepSeek's drafter rings with the
  sequence; the attach-after calls folded into constructor options (the operator's: "do it properly") - DeepSeek's
  lane, NPU and drafter (ForwardOptions: the forward owns its drafter, forward_drafter borrows it; its target layers
  checked on the host before any GPU memory; the taps made with the step's buffers), Qwen's NPU (Q4xOptions), Hy4's
  DFly2 (Hy4Options). The lane's memory always made, its order a mode (forward_lane_mode, as forward_reading moves a
  prompt's): two tests compare the orders on one forward.
- one broken-state rule: a step refused by its checks changes nothing (Inkling counted its logits' rows after its
  layers ran: now before).
- the engine reads no environment: INK2_PROFILE and OSMOS_LFM3_STAGES options (OsmosOptions' profile, rope_stages;
  osmos-serve's --profile, --rope-stages; osmos.json's profile, rope_stages - each refused by a family that does not
  take it, a malformed table refused); INK2_MEM (the ledger counts it), INK2_FA_RT, MLA_G2, HY4_IX_TILE / MM1 / F32,
  HY4_MLA_F32, OSMOS_SELECT_ONE, HY4_DFLY_HEAD8, Q35_HEAD (A/B switches of decisions made) deleted; Inkling's
  profile's statics the forward's and the adapter's own.

**found in phase 3, for phase 4**: each family's fixed part (experts_plan's) is still a hipMemGetInfo delta around its
dense build (Inkling's, Hy4's, Qwen's) - the ledger's taken before and after is exact; the families' option refusals
are five hand-kept lists (an option table the engine checks once: the adapters' shared wiring).

**phase 4 - one module a concept** (the copies that drifted first): the greedy pick and kept rows (four shapes; two
meanings of a family's logits, host or device); a family's room (osmos_room once, with fit_room and --fill); weight
upload (Inkling's private whole-tensor path beside src/mem's); the engine adapters' copied batch / step-size / fail /
passthroughs; drafter wiring (a directory or a file, by family; the dflash2 check twice); a state header's checks; the
allocation helpers (one zeroes, one pads, four do neither). Last, the meaning of a budget: DeepSeek's the resident
weights alone, the others' the whole build, budget 0 three meanings - one meaning, DeepSeek's sizing through the
shared plan (the flagship's sizing: its own gate, --budget auto on every DeepSeek pack). With it, fit_sized near the
edge (found by phase 1's check, in 0.15.2's release binary alike): the room moves in ~1 GiB steps, not smoothly
(DeepSeek: 98.88 GiB left 1.86, 99.11 left 0.86) - the headroom's window inside one step - so a sizing whose first
long step lands on the flat just past a step creeps across it (99.63 / 99.47 / 99.25 / 99.02 all ~0.8-0.96), runs out
of builds and keeps the last that fit, 14 GiB short (84.98 GiB; another start of the same binary kept 98.88). The fix:
the step read from the builds (two budgets, one room), and a build on a flat past the headroom stepped below the
step, not across it; test_fit a case of builds run out on a flat. (A drift model, an algorithm tuned to it - pure
halving, regula falsi - did worse on the box: tried, measured and reverted in phase 1.)

**phase 5 - the untrusted boundary** (osmos-api, osmos-serve): a parse-memory budget (a 32 MB body is ~2 GB of tree,
then copied again), a whole-request deadline (a byte every 9 s holds a connection for hours), the request's fields an
allowlist (an unknown field refused, not ignored), --allow-origin with CORS, token ids and GEN numbers parsed strictly.
Each limit derived from data (the largest real context's body, measured requests).

**phase 5, the design** (each limit from data, 2026-11-23):
- the body: the largest context any pack reads is 1M tokens (API_CTX_MAX) - a conversation's whole text, history and
  tools in it. a long prompt's body measured 2.98 bytes a token (~/bench/ink2mini/prof: 131,072 tokens, 390,667
  bytes); JSON's escaping of code 1.027x on average, 1.20 at worst (CodeFeedback, 20,000 samples) - so the largest
  real body ~1M x 2.98 x 1.2 = 3.6 MB. API_BODY_MAX 8 MB (twice it), from 32 MB (9x).
- the tree: a body parsed is a tree of 72-byte nodes, a string's bytes each, an array's pointers - ~1x its body for a
  conversation (a few long strings), ~65x for one of tiny values ([0,0,...]: a 32 MB body ~2 GB). json_parse given a
  budget (its every allocation counted, past it refused "past its memory budget"): the API's, measured on the shapes
  a client sends (a prompt, a many-turn agent's history with tool calls) - set past the largest by twice.
- the deadline: a request whole within API_REQUEST_S of its first byte - the headers, then the body at the slowest
  link a client on this box's network has (loopback and the LAN: past 100 MB/s; a 1 MB/s floor is a slow tunnel's) -
  a 10 s start and a second a MB of body. a byte every 9 s (SO_RCVTIMEO's 10 s idle alone) held a connection for
  hours; now a trickle is cut at its deadline, the connection closed (408).
- the fields an allowlist: what osmos reads (messages, the sampling fields, max_tokens / max_completion_tokens,
  stream / stream_options, tools / tool_choice, thinking / reasoning_effort / chat_template_kwargs, response_format,
  osmos), what it refuses past a default (n, stop, the penalties, logit_bias, logprobs / top_logprobs), and a
  client's own labels it has nothing to do with (model, user - rig sends both - parallel_tool_calls, store false,
  metadata). Any other field refused, named (a misspelled max_token was ignored: the request ran unbounded).
- browsers: 0.15.2 refused any Origin. --allow-origin <origin> (repeatable): those origins' requests taken, a
  preflight (OPTIONS) answered with CORS's headers; any other Origin refused as before.
- osmos-serve's GEN: its numbers and token ids parsed whole (strtoul to the field's end, a range each) - a trailing
  byte, a sign, an overflow refused (ERR), never read as a prefix.

**found in phase 2, for phase 3**: Qwen's destroy frees Q4xBuf's first members as an array of pointers (up to
pin_rows), and DeepSeek's its whole Scratch: a struct whose layout is a hidden contract - a member of another kind
put in that range is freed as a pointer (phase 2's overflow flag, first placed in Q4xBuf: a double free, then a
"GPU call failed (the embedding)" in the next forward). Each buffer freed by name, or a table of the buffers it holds
(Inkling's shape), so nothing about the struct's order is a rule.

**phase 6 - structure**: files past ~300 lines split by responsibility (Inkling's forward 1,385 lines: make / moe /
ctrl / step, as Hy4's and osmos1.7b's already are); one name a role across families (<fam>_fail, hip_<fam>_make /
step / seq / draft, DeepSeek under src/ds4); comments to their load-bearing statements - an invariant the code cannot
say, a unit, a protocol, a security reason - with release history and measurements (~250 version-citing lines, ~90
measurements) moved here. Last, as it moves the code every earlier phase edits.

**phase 7 - graphs: dropped** (2026-11-23). It assumed Qwen had graph capture to lift; it never did - HIP graphs were
measured twice and not kept (a scratch chain of 1,500 tiny kernels: 2.02 us a kernel launched, 1.87 replayed; Qwen's
decode step captured whole, 1,737 nodes: 23.42 / 23.54 tok/s against 23.63 / 23.56 launched). the ~2 us between two
dependent kernels is the GPU's, not the launch's: for Mini's ~1,467 launches a 3-row verify step a graph predicts
~0.2 ms of a ~13 ms step. Mini's launch cost is a fusion's job (fewer kernels), not a graph's.

**decisions for the operator**: (1) a budget's one meaning changes DeepSeek's sizing - its own gate; (2) the
environment knobs: options, or deleted where nothing uses them; (3) the comment rule, applied by hand file by file;
(4) DeepSeek's code moved to src/ds4.

### 0.15.2: each pack's floor and sampling, measured (2026-11-22, low-power)

**the floors** (~/bench/sweep150: the cumulative-confidence floor swept per family, code / prose, 500 tokens, every
answer's hash the same across the sweep). greedy: Qwen3.8 0.1 best (53.7 / 43.7; code noisy +-15%), Hy4-flash 0.45
(18.8-19.2 / 18.0-18.3), DeepSeek 0.1 (26.2 / 24.6), Inkling-2-Small 0.5 (12.7 / 12.4 against 0.9's 11.8 / 11.4: the
0.8.x floor from when its verify cost more - moved). at each release's sampling: Qwen (1.0 / 0.95 / 20) 0.5 best (36.9
/ 31.5 against 0.1's 32.2 / 26.1) - committed, then reverted when Qwen stayed greedy (a floor a temperature is the
open alternative); Hy4-flash (0.9) 0.45 / 0.8 within noise (17.4-17.9), kept; DeepSeek (1.0) flat, 0.1 kept; Small
(1.0) flat 11.3-11.8, 0.5 kept.

**the loop check** (~/bench/loop152: Inkling-2-Mini's stuck session's requests - the agent read go.mod again and
again - at message 356, where its loop began, and 360, four repeats in; each pack's own template; greedy, then its
release's sampling at seeds 1-4; a cell the calls repeating the loop's):

| pack | 356 greedy | 356 sampled | 360 greedy | 360 sampled |
| --- | --- | --- | --- | --- |
| inkling-2-mini (0.14.0's) | loops | 0 of 8 calls | loops | 1 of 5 calls |
| osmos-evo-inkling | 1 of 2 | 0 in 4 seeds | 2 of 2 | 3 of 4 seeds |
| osmos-evo (DeepSeek) | 0 | 0 in 4 | 2 of 2 | 0 in 4 |
| qwen38-ud-iq3_xxs | 0 | 0 in 4 | 1 of 1 | 3 of 4 seeds |
| hy4-flash | 0 | 0 in 4 | 0 | 0 in 4 |
| osmos1.7b | 0 | 0 in 4 | 0 | 0 in 4 |

the Inkling family enters it greedy; DeepSeek does not enter it but only sampling leaves it; Qwen copies a loop
already in its history at any setting, as Mini does; Hy4-flash and osmos1.7b never repeat it. the defaults
(packs.json): sampled where greedy looped - Mini, Small, DeepSeek; greedy where it did not and drafts faster - Qwen
(~30%), Hy4-flash (~7%); osmos1.7b its card's (free: no drafter). one session: evidence, not proof - a loop past a
default is the loop signal's (unchanged_repeats; a client that acts on stuck).

**top_k**: ops_sample's threshold for top-k found as top-p's is - by bisection over a float's bits, counting v >= t
(>= k: ties to the k-th kept), then top-p's bisection from that threshold over the top-k mass; every sum in one order,
so a draw is still a row's bits and drafted == plain (test_sample_gpu against the definition, 4,770 draws;
sample_test with top_p 0.95 / top_k 20, and top_k 1 the greedy answer).

### 0.15.1: an upgrade's frozen config takes the release's new settings (2026-11-22)

found upgrading the rig to 0.15.0: inkling-2-mini's osmos.0.15.0.json had no temperature. versions.freeze copied the
pack's shared osmos.json - written by the release that installed the pack - so a setting a later release's packs.json
added (Mini's temperature 1.0 from 0.14.0, osmos1.7b's preserve_thinking from 0.11.3, ud-iq1_m's max_tokens) reached
fresh installs alone. upgrade() now gives freeze the target version's own pack settings (versions.settings_of: its
built tree's packs.json, an old pack id through its aliases) and each is taken where the config has not the key; the
version left is frozen as before, and a user's own value kept (test_install's
test_upgrade_takes_the_versions_new_settings). a version is frozen once: rows already on a version keep its file as
written - 0.15.1 itself is the next upgrade that carries them.

### 0.15.0: drafting at temperature 1, and a step's launches (2026-11-22, low-power unless named)

**where a sampled round goes** (Mini, temperature 1, osmos-api's code / explanation requests, round phases timed in
osmos-serve's round_all): ~55 ms a round - the drafter 8.5 (its head - the target's BF16 output over 7 rows - 4.5, its
layers 2.1, the 7 Markov steps 2.3), the verify ~45.5 at ~2.9 rows, the draws 0.4, the rollback and seed 0.25.
a verify step by rows (a 400-token prompt, then steps of n restored by save / load, all experts resident): 1 / 2 / 4 /
8 / 16 / 32 / 64 rows 36.1 / 41.6 / 51.6 / 65.0 / 83.8 / 119 / 165 ms. the kernel trace at 1 / 3 / 8 rows: the experts
10.6 / 20.6 / 36.5 ms (each row more experts' bytes: the step reads each expert once), the dense BF16 flat (16.5 /
16.7 / 17.2, at roofline), attention ~2.7-3.9, ~900 small kernels 3.0-4.5, the gaps between launches 3.1-3.9.

**the drafts at temperature 1, measured before building** (draftlog-140, not merged: at every drafted position up to
the first rejection - where the drafter's context is the true one - the target's and the drafter's rows softmaxed at
T; 4,332 positions over 15 requests: the stuck session's two agent requests, code, an explanation, short questions):
the expected accepted drafts a round (all 7 drafted) argmax 2.51, speculative sampling's min(1, p / q) 2.71 (+8%: the
drafter's q is sharp, near its argmax), a candidate set of the drafter's top 2 / top 4 (the target's sampled token in
it: drafted == plain still) 3.59 / 4.45 (+43 / +77%) - but at ~5 ms a verify row a tree's rows cost what it gains (top 2
or 4 at the first position, a chain after: +18 / +29% drafts for ~7 rows more). the realized rounds: 2.65 drafts, 1.47
taken (55%), all of them taken in 42%; position 0 66% (code 72%, prose 59-60%). the hits matched the logged top-1
mass (65.3 / 65.8%). speculative sampling not taken: its answers are not the plain one's, for +8%.
**the draft length** (Inkling's cumulative floor INK2_DRAFT_CUM_MIN_WHOLE, the engine's own over the server's 0.1;
the same seeds the same tokens at every floor): 0.1 / 0.2 / 0.3 / 0.5 / 0.7 - code T1 42.5 / 44.1 / 45.4 / **46.3** /
45.8 tok/s, prose T1 29.8 / 32.0 / 32.9 / **33.2** / 31.6, rows a round 5.42 / 4.47 / 3.82 / 2.89 / 2.29: 0.5 stays (a
row's ~5 ms makes short rounds pay; "all taken in 42%" does not mean the next draft would have been).
**HIP graphs not tried again**: three families measured no faster (DeepSeek 2.02 -> 1.87 us a kernel; Qwen 23.42 /
23.54 against 23.56 / 23.63 tok/s; Hy4) - the ~2 us between two dependent kernels is the GPU's. only fewer kernels.

**fewer launches** (a 3-row verify 1,755 -> ~1,467, a plain step 1,520 -> ~1,376; each commit's tokens hashed against
0.14.0's at greedy and temperature 1, plain and drafted, three prompts):
- a decode's three loop controls (q, k, v) one launch (ink2_loop_ctrl_many): -48.
- their three gates side by side, the f16s one mm_x16_heads: -48.
- a step's expert runs past its tokens not launched: q4x_expert_bounds sizes the runs by pairs (n K), so a 2-16
  token verify launched the 32- / 64-token tile runs empty, 3 a pass - an expert holds a step's tokens at most: -144
  at 2-16 rows, none at 1. (Qwen shares the bounds: the same fix is its own change.)
- the FFN control's down writing its gate's f16 (mm_run_x16: tile's epilogue, plain - mm_run then mm_x16's bytes,
  the tile's rows past n zero as mm_x16's): -24.
- the FFN control's last step in the router's norm (ops_rms_x16_ctrl: rms_row's first pass computes the control's
  values, writes them and sums them in its order): -24.
measured after the first three (vcost, alternated, two rounds): 1 / 2 / 4 / 8 / 16 rows 36.2 / 41.7 / 51.7 / 65.1 /
84.2 -> 36.0 / 41.3 / 50.9 / 64.0 / 82.6 ms (-0.6 .. -2.0%).
- **tried, not kept: the attention residual's dots and mix in one launch** (a token's last dots block mixing, the same
  bits): 8.5 us a call against 3.1 + 2.4 and the ~2 us gap - one block's mix is serial where nine shared it (branch
  proto-fused-res). a fusion pays where the second kernel's work already sits in the first's block.

**the experts at a token, tried, not kept** (mmsweep mini, NVFP4 gate / up 167-177 GB/s, down 164-174, MXFP8 151-158;
a plain read 222-227):
- a wave a 16-row tile, tile's W partitions as W accumulators (the same bits): 1.3-2x slower with buffer or global
  loads, all W slabs in flight or one ahead, blocks of 1 or 4 waves - 576 waves a call are too few (proto-wave-tile).
- NVFP4's row words as two 16-byte loads and one dword (not nine dwords): level.
- NVFP4's LDS the part sums' alone (its one-tile path never stages a slab): 14 -> 16 waves a SIMD, 10% slower -
  more waves read a line's blocks further apart (proto-gk-occupancy).
- a 16-row tile's blocks side by side (timing only, random weights): gate / up +6-8%, down level - a load-time repack
  as Q5_KR's for ~0.4 ms a step: not built (proto-nvfp4-tiled).
the experts' cost at 1-3 rows is the distinct experts' bytes at ~172 GB/s; the dense is at its roofline.

**the release's serve tests on every pack** (kept conversations, parallel lanes, turns; each family's own tokens -
~/bench/prompts150, osmos-api --tokenize over the calibration text and the GPL-3): three findings, none the engine's:
- **reads apart** (DeepSeek, Hy4-flash, osmos1.7b, q35: prompt and decode two maths) - a next turn goes back to its
  prompt's point and reads its earlier answer again (0.7.1); slot_test and parallel_test knew it of DeepSeek alone
  (its name in the file), so osmos1.7b's and Hy4-flash's correct rollback (11,999 of 12,031 reused; main's the same)
  failed them. osmos-serve now says `NOTE reads apart` at start and the tests take it from there.
- Qwen's old token set's p8192 was calib16k's first 8,192 tokens (B began as A): a kept turn rightly reused it. its
  texts now apart (other8192 as p8192); every set checked for a shared start.
- the kept conversations' folder in /tmp (RAM here), and Small at 4 lanes ~0.65 GiB under the 8 GiB kept free
  (0.14.0's 7,528 MiB, 0.15.0's 7,493): the operator's tolerance is 8 GiB +/- 0.5 - the guard's 7,680 MiB floor sat
  inside it; serve tests with TMPDIR on the SSD.

**the sizing's out-of-memory** (2026-11-22: the box OOM'd during DeepSeek's start, systemd's OOMPolicy took the user's
tmux scope with it). traced in a scope of its own (systemd-run --scope -p OOMPolicy=stop, choom 1000), every 0.1-0.6 s
MemAvailable / GTT / osmos-serve's RSS: the experts' pool is registered host RAM (mmap MAP_POPULATE, hipHostRegister:
filled before osmos_room reads), GTT ~18.5 GiB, each probe's memory freed before the next - no overlap, no late commit.
the cause was fit_sized's step: its cost a byte of budget measured from two builds, and MemAvailable's wobble made
98.67 -> 98.99 GiB read 1.41 -> 1.39 GiB of room (a cost ~0.06), so the next step went 5 GiB past the target: 104.06
GiB, 2.79 GiB of RAM left (the failed start's had less to spare). the fix: the cost never under 1 (a byte of budget takes
a byte of both bounds, the units' padding past it), and the first step's FIT_FIRST_COST 1.125 (the units' padding seen
6-12%: at 1 a 90 GiB step went ~5 GiB past). test_fit models the room's measure wobbling 0.05-0.25 GiB and holds every
probe (it failed before: a build left 0.18 GiB of a 1 GiB headroom). DeepSeek's five starts after: 0 -> 84.5 -> 98.7 ->
99.0 -> 99.3 GiB at most, the budget ~98.9-99.0 GiB as before, the least MemAvailable 7.8-8.5 GiB.

**Qwen's forward sized to the machine** (found by the suite: test_q4x_headroom_gpu failed, 0.14.0's build too): the
test set its edge half a GiB past the forward's measure, and the measure's RAM side moves with the page cache (80.45 GiB
one run, 79.1 the next). set 2 GiB clear, the test then showed a real bug: q4x_forward_create at budget 0 checked the room
against every weight, experts included (`f->exp_units && o->budget ? weights - experts_bytes : weights`), though the
membrane's experts are sized after to the room the build leaves - a machine short of the whole model refused, not
streamed (-0.70 GiB in a room of ~77). the check is the uploaded weights' wherever the experts are the membrane's; the
sized build in that room streams and leaves 1.86-1.94 GiB. osmos-serve passes a budget always (fit_sized): not hit.

### 0.14.0: sampling, and a drafted answer still the plain one (2026-11-22)

**why**: an agent session on inkling-2-mini (0.13.0) repeated one identical tool call for 100+ requests (47K -> 114K
tokens), and another user hit the same. the pack was configured as intended; osmos decoded greedily only, and
Thinking Machines ship Mini sampled (generation_config: do_sample, temperature 1.0). replayed from the session's own
request (system prompt and tools captured, history rebuilt): at message 356 greedy made the session's duplicate call;
temperature 1.0, seeds 1-4, never did. at 360 (four duplicates already in the history) one call in five still did -
sampling lowers the odds, it does not undo a history that already loops.

**the draw** (ops_sample): temperature's softmax, top-p's kept set (the fewest greatest tokens whose mass reaches
top_p, ties kept: the threshold bisected over the floats' bits), then the inverse CDF in id order - every sum in one
fixed order in one block, so a row and a uniform give one token on any launch. no top-k (operator's call). the
uniform is a counter hash, splitmix64(seed ^ mix(position)): a function of (seed, position) alone, no running RNG.

**drafted == plain**: the token at position p is drawn with p's uniform whether p comes from a plain step or a verify
round; a draft is accepted iff it equals that token. our drafters propose argmax (a deterministic q), so standard
speculative sampling's acceptance (p_target of the draft) is this rule's: nothing is lost, and the same seed gives the
same answer drafted or not, at any step size, split or batch (tools/serve/sample_test.py). temperature 0 is greedy
exactly.

**the cost**: Mini's drafts are taken less at temperature 1 (54-64% against greedy's), so drafted decode at T1 is
~30 tok/s against greedy's ~51 (plain 27 either way; low-power) - inherent to sampling at 1, not the draw (plain T1
27.1 against greedy 27.2). a Gumbel-max coupling of the drafter to the target's noise (branch proto-coupled-draft)
moved acceptance 54 -> 59% and decode 29.8 -> 30.0: not kept. vLLM's probabilistic drafting (min(1, p / q)) would take
more, but its answers are not the plain ones: not taken.

**osmos-api**: temperature, top_p, seed (OpenAI's names); the pack's `temperature` / `top_p` (osmos.json) where a
request leaves them unset, greedy for a pack without; no seed -> one drawn per request (53 bits, getrandom) and sent
back in `x-osmos-seed`. osmos-serve's GEN takes `temp=`, `top_p=`, `seed=`. inkling-2-mini's pack: temperature 1.0.

**decode attention** (Inkling): a split decode ran 16-40 one-wave blocks at short context, each 80-89% waiting
(SQ_WAIT_ANY). a block now takes 1, 2, 4 or 8 waves while the call's blocks x waves stay within 256
(kFaDecodeWaves, measured at Mini's shape: each length's fastest within 7%) - the same tiles in the same order, the same
bits. a sliding layer 62 -> 43 us, a full one at 512 / 2K / 4K keys 60 / 79 / 92 -> 38 / 54 / 67; 8K and past
unchanged. Mini plain decode 27.2 -> 28.1 tok/s (low-power), the same tokens. two tiles in flight a wave measured
slower (spills).

**tried, not kept: the experts' one-tile kernel** (NVFP4 / MXFP8 at a token: mm::group_kernel 167-173 / 151-154 GB/s
against a plain read's 222-227, mmsweep mini). a wave a 16-row tile with tile's W partitions as W accumulators (the
same bits) was 1.3-2x slower whatever its loads (buffer or global, all W slabs in flight or one ahead, blocks of 1 or 4
waves): 576 waves a call are too few - the K split over a block's waves is what keeps the reads in flight. NVFP4's
row words in two 16-byte loads instead of nine dwords: level. parked on branch proto-wave-tile.

### 0.13.0: one membrane for every MoE, every pack sized to the machine (2026-11-21)

**the duplicates** (found reading the families side by side, after a 64 GB Halo's owner had to edit the installer):
the host's routing tables (a step's picks by expert, each expert's run, its tile-padded slots, the entries in launch
order) three times - DeepSeek's run/hip_ffn.c, Inkling's moe(), Hy4-flash's 0.12.3 route.c; the experts' membrane
built and sized three times (DeepSeek's units() and stream_budget, Inkling's experts() loop, Qwen's whole-only one -
the stream rule the same formula in two of them); the expert tensors cut into units three times. Hy4-flash had no
membrane at all (every tensor uploaded), Qwen's refused anything but every expert resident.

**one of each**: moe_route (a counting sort, then runs, slots, entries - the families keep their own membrane holds and
waits, DeepSeek its CPU lane and NPU parts), experts_plan / experts_create (Inkling's sizing: the budget less the fixed
part, the stream and four units' slack, settled over passes; every unit warm, the stream three units - Qwen's - not a
whole layer), expert_units (Inkling's fused gate-up halves kept). each against the code it replaced: the same tables,
plans and units (test_moe_route, test_experts_plan, test_expert_units), the same sizing (osmos-serve's builds).

**Hy4-flash and Qwen through it**: their experts out of the upload, units of the membrane sized to the budget. a read's
tables take each run's expert from the membrane (visited, held, waited - Inkling's way); a decode's with every expert
resident stay on the GPU (hy4_route over the experts' address table, its argument now; q4x_expert_tiles as before),
else the host builds them in the GPU builder's layout from moe_route. bits do not move: a row's sums are its own
whatever the table order or the expert's place, so every budget's logits are the resident build's (hy4_run's hash
0216c5be984c5167 at every budget; Qwen's answers f85b304b78337b76 at auto, 60 and 40 GiB and 0.12.2's).

**sized to the machine**: the engines take a budget (osmos-serve's fit_sized over builds), and a forward's budget 0 is
this machine's room as it stands (experts_fit_now: the fixed part built, the room left less the headroom) - every
expert resident where there is room, as before here. the tests do the same (tests/gpu/test_fit.h: a first build at 0,
fit_budget's fill, then the test's own budget where it fits, else fit_sized) - a run leaves the 8 GB the engine keeps
free (test_seqstate_gpu's fixed 100 GiB left 0.4).

**left as is**: Hy4-flash's decode GPU tables (hy4_route) and q4x_expert_tiles are not one: matvec rows against matrix
cores' padded tiles, different consumers. the small budgets some tests compare (a loose against a tight, misses
counted) fit any machine's room.

### 0.12.3: less work a token, fewer launches (2026-11-21, low-power, interleaved against 0.12.2)

**where the time went** (rocprofv3 --kernel-trace, ~/bench/perf123/tools/rpstat.py: a step's kernels by time,
launches and the gaps between them): Mini's decode 44.4 ms a step, the GPU busy 38.2 of it, 1,964 launches (each a
~1.9 us dispatch gap); its sliding layers' attention 121 us a layer at 2K keys. Hy4-flash's 2,048-token read 4.84 s,
busy 4.46 - and a 9-12 ms gap in every MoE layer between the router and the experts. Small's prompt step at budget
auto 70% MoE (23% of it its SSD waits), 14% its Q5_K projections and norms.

**the attention's bias** (cd5d645): `b += rr[r] * rel_proj[r][dist]` over `a.d_rel` terms - a runtime bound, so a
loop, a load's round trip a term, 8 rows a tile. A bound of the attention's own (INK2_FA_REL, 16; another refused)
unrolls it: the 16 loads in flight together, the products summed in the same order. The bound measured first (the
bias skipped): a sliding layer half its time. Unrolled: 4,096-token sliding layers Mini 20.5 -> 15.5 ms, Small 34.1
-> 25.4; a decode's 94 -> 61 us. Tried and dropped: the bias branchless (the full layers' keys past the extent loaded
anyway: slower), the relative states as float4 loads (level).

**Hy4's read routing** (bb7daac): route() found each expert's picks by scanning all of them (experts x tokens x
picks: 512 x 2,048 x 8 a layer, ~10 ms of host time while the GPU waited). hy4_read_route is one counting sort -
each expert's start, then the picks placed in (token, slot) order, so each expert's rows stay token-ascending: the
old tables exactly (test_hy4_route against the old loop; 15.3 -> 0.16 ms at 4,096 tokens). Beside it, a read's
matrices on one input as pairs with that input's f16 made once (mm_tokens' ready), and mm's gemm on a short row's
own shape (Short<T>: the tile's, so its sums' order) - Hy4's 1,024 / 1,536-column Q8_0 rows off the 4-tile kernel.

**Small's dense** (7f9bb64): Q5_K on the gemm (a slab decoded once for 256 tokens): its 2,048-token step's
projections 1,058 -> 1,012 ms. A GemmPlan sweep was not worth it: the projections already ~18 TFLOP/s.

**a decode's launches** (23b2726): mm_batch - up to 8 matrices of one type and width, each on its own x16, one
launch (the tile kernel with blockIdx.y the part: each part mm_run's bits); ops_rms_x16_many - up to 8 norms in one
launch (rms_kernel's row body shared). At most 64 tokens (a decode, a draft's verify): a layer's q / k / v norms one
launch, q / gate / rel / k / v and a full layer's conv projections one batch, a looped slot's three controls' six
norms, three downs and six gains / forgets three launches, not 18. Mini 1,964 -> 1,512 launches a token, 44.4 ->
39.9 ms a step under rocprofv3. Left: the attention residual's dots and mix (split on purpose: a few tokens'
parallelism), the MoE's small table kernels, the controls' gate conversions and loop_ctrl - ~2 us of gap each.

**measured, left alone**: Hy4's decode matvecs at ~219 GB/s (mv tuned for its shapes in 0.11.0); its head's Q8_0
copy (HEAD_Q8) would save 1.6 ms a token but changes its logits - not this pass's. Small's decode waits on its
experts' SSD reads.

## 0.11.2: the audit - correctness, then the families' shared code (2026-11-20)

the operator's: a full sweep after six families in a few weeks - the engine and kernels first (correctness, then
where the families' code could be one), the API and server's edge cases after. six read-only reviewers by area
(DeepSeek and the engine, Qwen's two, Inkling and Hy4, LFM3 and LSA, the shared kernels, and one for duplication);
every candidate reproduced before it counted - a test that fails on the code before the fix.

**found and fixed** (each its test, failing before): LFM3's drafter seed window 0 (osmos-serve never seeded it from
a prompt: every drafted turn refused - its bench seeded by hand); Qwen3.5's f16 overflow flag never cleared (one
overflowing step, every later step refused on every lane); q35_attn_decode's key split by the call's last token,
not each token's (past 8,192 keys a token's bits its step's - a verify's against a decode's; its test needed a call
across a multiple of 512 to show it); DeepSeek's batch marked broken by a refusal before any work (a token past the
vocabulary: the conversation dead); Hy4's read scores by a call's token count (16 or fewer F32, more the matrix
cores': a prompt's bits by its chunks - 0.11.0's own gap); gemm_kernel's dead tiles read past an x16 sized to its
tokens; LFM3's rollback past a stage's from, and OSMOS_LFM3_STAGES half-parsed. the smaller: Hy4 took --lsa and
ignored it, wrote its rope table before its bound check, and a dead branch of ix_select_kernel read LDS at another
stride; DFlash2 files loaded that every draft would refuse; a refused step's half-written slot table served the step
before's logits; a failed stream read left its slot held for good (the membrane released it in the other pool);
DeepSeek's drafter drafted from a loaded sequence's stale rings; q4x's MTP seed had no step guard; LFM3's identity
left out its LSA maps; ops_topk's mask check rounded down; mm_group's contract claimed mm_run's bits for Q6_K under
2,048 columns (corrected, no shape changed). not fixed, written down: Hy4's spread selection's scratch is one a
process (one forward a process: the engine's); the f16 casts of Hy4's read kernels (mla_mm, ix_score_mm2) set no
overflow flag (normed inputs: not reached).

**the shared code** (each proven: the ids hash, a reference's drafts, the families' GPU tests, then the suite):
the engine's batch runs and room (hip_engine_runs.c: five families' loops); one DFlash2 drafter (src/q4x/
dflash_core.h: Qwen's and LFM3's, each a DfHost of its own calls - Qwen's 511 of 511 drafts the reference's, LFM3's
rounds the same); the weights' table (gpu_upload_table, gpu_free_table: four uploads); the step buffers from one table
(bufs.h: three families' allocation and teardown lists kept in step by hand); the kept rows' logits and greedy
pick (kept.h: three copies); the Q8_0 head (gpu_q8_rows: two). not done, and why: the families' sequence fields as one
struct (each family's reach and rollback mostly its own - LSA's closes, the stages, its rings, its n-grams: a
layout change in four families for little), the state files' framing (each header its format; the parts already
shared), the draft confidence loop (Qwen and LFM3 share it in the core; the rest compute their confidence apart),
the weight role checks (their messages the weight tests' exact needles), the identity's file loops (two lines each).

**then the API and the server** (three reviewers: osmos-api, osmos-serve, the installer and rig; the same rule - each
reproduced first, a replay or a test). osmos-serve: a drafted turn's last token verified alone at an LSA block's
close (LFM3's drafts stop short of one) was rolled back past the close, refused, and the turn answered ERR after its
whole answer had streamed - its last token now printed without a verify, as a greedy one's (osmos-serve by its
protocol, 500 ids then 12: ERR before, DONE after); --parallel past 64 overran a round's arrays; two servers on one
slots folder deleted each other's conversations and in-flight writes; a single lane's failed continue left its held
ids apart from its state. osmos-api: a long prompt's read was silent for minutes - a client's idle timeout took it for
a dead server, and its retry read the prompt again from the start (an SSE keep-alive every 15 s); a deterministic 500
retried by OpenAI's clients (x-should-retry: false), the loading 503 without Retry-After, a lone UTF-16 surrogate
refused (now U+FFFD), ids repeated across a restart, a huge max_tokens and tool_choice none with no tools refused,
Expect: 100-continue unanswered. the installer: --prune then --rollback left rows on a deleted build, --rig again
never reached the row's frozen config, a resumed download's disk check counted what was on disk, a --ctx rig refuses
found after the fetch, a failed step a traceback. not done, written down: the marks' RAM is not counted against
--fill (unmeasured), usage on the finish chunk rather than OpenAI's separate one, a half-closed client taken as gone,
DeepSeek's image placeholder refused in any message (deliberate, tested).

## osmos1.7b: rope (measured, 2026-11-20)

osmos1.7b (0.11.1: vibes1.7b renamed, retrained on 32K-token examples, the same tensors and template) read again as
vibes1.7b was (lfm3_rope_nll: the last 2,048 tokens' NLL after a P-token read) on the same PG-19 novel and llama.cpp's
source - native now holds about five times as far:

| P | novel: native / x2 / x4 / x8 | code: native / x4 / x8 |
| ---: | --- | --- |
| 32K | **3.240** / 3.325 / 3.605 / 4.005 | **0.547** / 0.559 / 0.581 |
| 64K | 3.388 / **3.384** / 3.573 / 3.943 | **0.648** / 0.682 / 0.732 |
| 128K | **3.381** / 3.385 / 3.476 / 3.804 | **1.063** / 1.074 / 1.118 |
| 192K | 3.190 / 3.232 / **3.166** / 3.405 | 1.127 / **1.044** / 1.110 |
| 256K | 3.482 / 3.603 / **3.452** / 3.575 | 0.596 / **0.566** / 0.610 |
| 384K | 3.779 / 3.929 / **3.762** / 3.874 | 1.242 / **1.223** / 1.272 |
| 512K | 3.656 / 3.953 / 3.674 / **3.647** | 1.164 / **1.061** / 1.084 |

(vibes1.7b's novel, native: 3.268 at 32K, 3.610 at 128K, 3.944 at 256K.) x2 never the best past 64K, x8 once by
0.027 (the novel at 512K; code's worse by 0.023) - by the NLL two stages: native to 160K (128K / 192K's midpoint),
x4 from it, where vibes1.7b had four (x2 from 32K, x4 from 160K, x8 from 384K).

then the needles (~/bench/lfm3/needle_o17: a code word in llama.cpp's source at a depth, asked at the end, greedy) -
the NLL's table lost one: x4 from 160K found 512K's at 10% and 50% and wrote code for 90%'s (~52K back); native
found it (`vortex-4777`). on native throughout: 512K 3 of 3 (10 / 50 / 90%), 1.04M 4 of 5 (10 / 30 / 50 / 90%; 70%
answered with a path from the code beside it - x4 past 600K missed it too, with another of the code's notes), the
prompt 2,550-3,000 tok/s, decode 74-101. the last 2,048 tokens' NLL rewards the angles compressed; finding a line
50K back wants them sharp. so the stages are one, native (lfm3_stages_default; OSMOS_LFM3_STAGES tries another table
without a build), and the pack 512K (the operator's, 2026-11-20); 1M by `--ctx 1m`, 4 of 5.

## vibes-flash: 2M (design, 2026-11-18)

the operator's: vibes1.7b ships with a 2M context, its attention as cheap as it can be made. measured first
(tools/bench/lfm3_yarn_check): static YaRN - a context's factor at every position, as llama.cpp's and transformers'
yarn - costs a short conversation what its factor costs it (the 2,048-id fixture: native KL 1.9e-5, x2 0.013, x4
0.062, x8 0.167; top-1 63 / 60 / 53 / 48 of 64). so a 2M pack's rotation cannot be one factor.

- **a sequence's YaRN by its length (stages)**: stage s the full layers' rotation at factor 2^s over the base (the
  native 262,144; Lfm3Options' yarn_from for the checks), the stage the least whose span (base 2^s) holds the
  sequence's positions after the step. crossing into a higher one before a step: every full layer's cached keys
  re-rotated - each row dequantized, its rotated pairs turned back by the old stage's angle and on by the new's, its
  unrotated tail times the new magnitude over the old, then Q8_0 again (its one cost: a second rounding, measured
  against a sequence begun in the stage). the sliding layers never YaRN; LSA's index the unrotated dims (scale-free:
  normalized) - neither touched. a rollback never across a stage's change (its keys' rotation the new one), the state
  its stage.
- **a prompt read sparse** (built): a prompt's tokens from LFM3_LSA_SPARSE_FROM (LSA_READ_MAX: the first position
  whose read can leave a key out) read as a decode does - their reads made in a batch (lsa_read_batch_gpu: F32 scores
  of a tile of tokens x buckets, a block a token's radix select, sort and gather - the host's lists exactly with the
  same scores), their attention over their lists (q4x_attn_lists: a wave a token's KV head, K's operands from the
  cache, V^T through LDS). a token's path its position's, so its bits whatever the steps. measured against the
  dense-prompt read (lfm3_lsa_check): slower to 32K (+1-2 s), even at 64K, 128K 45.9 s against 68.9; the next
  token's NLL lower at 16K / 32K (2.97 / 2.06 against dense 3.20 / 2.37) - lsa.py trains every position's read, so
  the default is the read's own, not the crossover. 512K: the prompt 203 s (2,580 tok/s), decode 14.4 ms.
- **the dense prompt** (built): fa_span_kernel for a head of 128 - a block 32 tokens' rows, a KV head, a 2,048-key
  span, 32 keys a step, one running state a span (the per-chunk partials had capped a piece at one token past 64K
  keys); a row's diagonal step its own pass with V zeroed past its position (the WMMA is not blind to a zero
  weight's V: measured). one layer's 2,048-token step at 1M: 59 s -> 1.3 s.
- **the limits to 2M**: q4x_attn's keys (OPS_Q4X_MAX_KEYS), the read's scratch, LSA's buckets (2M: 4,096 blocks,
  262,144 buckets a layer).
- **the scan**: a decode's read scores every closed bucket (2M: 262,144 x 64 a layer, six layers) - then cheapened
  (f16 centroids, the six layers' scans one launch) as measured.
- **checked**: each stage against Liquid's YaRN at its factor over the same base (oracle --yarn, --native); LSA
  against dense to 512K (the card's rows); at 1M and 2M a needle - a fact placed deep, asked at the end - and the
  next-token NLL over held-out text (llama.cpp's source: ~2M tokens).
## 0.11.0: Hy4-flash (hy4) (design, 2026-11-18; 0.10.0 when begun - vibes1.7b shipped as it)

the operator's: Tencent's Hy4-flash (tencent/Hy4-flash, Tencent Hy License) - 220B total (155.5B backbone + 63.5B
Engram), ~11.3B active a token, 1M context, text + image in. the box's shape: the backbone at 4 bits ~89 GiB in GPU
memory (GTT 113 GiB), the Engram table read from the SSD (DeepSeek-V4.1's way), the KV cache small (MLA's latent,
sparse layers alone past the window). step 1 of three: the model (this section); then the sequence and the engine;
then the drafter and speed.

- **the file**: AngelSlim/Hy4-flash-GGUF `Hy4-flash-SPARK-4Bit.gguf` (162.5 GB, sha256 f92c1b40...), llama.cpp PR
  #32517's layout (`general.architecture` hy_v4_flash). the routed experts NVFP4 (41 layers; one layer's Q8_0),
  every other matrix Q8_0, the norms, router, biases and HC parameters F32; the Engram table Q8_0
  (per_layer_token_embd [96 x 660,006,416], 67.3 GB). `general.name` A12B-1108 and its special tokens `:6124c78e`
  (the release's `:opensource`: the same 24 ids, the text differs) - it was converted from a checkpoint with an MTP
  layer (blk.42.nextn.*), which the HF release does not carry (it carries DFly2, 87 tensors). whether its backbone is
  the release's: its F32 norms against the release's BF16 ones, bit for bit, before anything is built on it.
- **references**: the transformers PR #50903 modeling_hy_v4_flash.py (head c2ec8505) is the model - but its BF16
  weights are 440 GB, not runnable here. so: the oracle by the piece (a layer's maths in the reference's own code on
  CPU, its tensors from the one release shard that holds them, on fixed inputs) for each kind of layer (the dense
  layer 0, a window layer, a sparse layer past 2,048 keys, an Engram layer); llama.cpp with the PR's patch
  (hy4-flash-spark.patch on 2cbca389f) on this box for the whole forward on the same GGUF (logits, KL, its
  intermediate tensors). where llama.cpp departs from the reference, the reference wins (Engram's fp8, below).
- **the backbone** (42 layers, D 3072, vocab 120,832, rms eps 1e-5):
  - layers: 0, 1, 5, 9, ..., 41 sparse attention (12; 32 heads, rope base 1e7); the other 30 sliding-window (64 heads,
    base 1e4, 512 keys: 511 back and its own). MLP: layer 0 dense SwiGLU (13,824), 1 .. 41 the latent MoE.
  - **iHC, 4 streams** (hc_eps 1e-6, magnitude 2): the embedding copied into 4 streams. before each sublayer: flat =
    the 4 streams (12,288); mixes = fn (8 x 12,288, Q8_0) flat * rsqrt(mean(flat^2) + rms_eps); pre_s =
    sigmoid(mix_s * scale0 + base_s) + hc_eps, post_s = 2 sigmoid(mix_{4+s} * scale1 + base_{4+s}) + hc_eps; the
    sublayer's input sum_s pre_s x_s; after it x_s += post_s y. no comb matrix (DeepSeek-V4's sinkhorn: none). the
    head: pre alone (fn 4 x 12,288, one scale), then output_norm and the Q8_0 head (F32 logits).
  - **gated MLA** (one latent geometry; only the head count differs): q = q_b(rms(q_a x)) [heads x (192 nope + 64
    rope)]; kv_a x -> [512 latent | 64 rope], the latent rms'd; the cache one row of 576 a token (MQA). absorbed:
    q_nope through k_b [192 -> 512 a head] meets the latent, V the latent through v_b [512 -> 256 a head] after the
    softmax. scale 1/sqrt(256). a learned sink a head (a logit in the softmax, no value). the output times
    sigmoid(gate x) [heads x 256] before attn_output, then post_attention_norm (the sandwich). the rope GPT-J's
    (pairs 2i, 2i+1), 64 dims, MRoPE's three planes equal for text - plain rope.
  - **the sparse layers' indexer** (dense while the keys are <= 2,048): a token key a token, rms(ix_k x) [128],
    cached; a group of 4 complete keys pooled: v = W_v k, g = W_g k + ape[slot], softmax over the 4 slots, sum, rms
    (F32, the reference's: near-ties flip groups in BF16); the group's rope its first token's (base 1e7, the last 64
    of 128). a query: 16 heads x 128 from q_a's output (rope on its last 64), score_g = sum_h w_h relu(q_h . k_g),
    w = proj x * 16^-1/2 * 128^-1/2; the 511 best complete groups before its own, and its own: 2,048 keys at most.
    ties: the lower group first (the bits contract: no order an atomic chooses).
  - **the latent MoE**: router F32 on the normed input, sigmoid, + exp_probs_b to choose, 16 of 512, weights the
    sigmoids normalized (+1e-20) x 3.998. routed_down [3072 -> 1536], each expert gate/up [1536 -> 1536] (gate <= 10,
    up in [-10, 10]), silu(gate) up, down [1536 -> 1536], weighted, summed, routed_up [1536 -> 3072]; + the shared
    expert (SwiGLU 3072 -> 1536 -> 3072, unclamped); post_ffw_norm on the sum.
  - **Engram** (before layers 1, 11, 21, 31's iHC): the n-gram (t, t-1, t-2), pad 120,002 before the sequence; each
    token through the file's token map; m_k = map(t_k) * mult_k (int64, the file's multipliers); a bigram's hash m_0
    ^ m_1, a trigram's m_0 ^ m_1 ^ m_2, each mod its head's prime (8 heads an order): 16 rows of 96 from the table at
    the file's offsets. each row: the fp8 round trip the reference applies (e4m3, a scale a row: amax / 448) -
    llama.cpp skips it; then RMSNorm (eps 1.19e-7, F32's epsilon: the reference's eps unset) times its head's weight.
    the 1,536 through engram_kv (+ its bias) -> 4 keys and a value [3072 each]; gate_s = (rms(key_s) . rms(x_s) *
    engram_gate_s) / sqrt(3072), signed sqrt, sigmoid; v = rms(value) * pre_gamma; x_s += (gate_s + hc_scale_s) v.
- **the reads a token** (decode, measured from the file's types): routed experts 2.6 GB, attention 5.3 GB (the window
  layers' 4.4 GB of it, their gate and output - 64 x 256 wide, Q8_0 - 3.2 GB), shared expert and latent projections 1.05 GB, head 0.39
  GB, Engram 64 rows from the SSD: ~9.5 GB - ~20 tok/s at the box's 200 GB/s. the attention's bytes are the lever
  (a 4-bit grid on them: step 3's, against KL).
- **a sequence's state**: per sparse layer a 576-row latent (Q8_0: 612 B a token) and a 128 index key; per window
  layer a ring of 512 latent rows. 12 sparse layers ~9 KB a token: 1M tokens ~9 GB. rollback: rows past a position
  never read again; a group pooled once its 4th key lands (a rollback across it re-pools).
- **the kernels**: reused - mv / mm (Q8_0, NVFP4 with its scale), rms, SwiGLU, argmax / top, Engram's SSD reads and
  hash (src/model/engram.c's contract, the hash's form widened), the router (DeepSeek's sigmoid + bias top-k). new:
  iHC's pre / post (no comb), MLA's absorbed decode and prompt attention at 576 / 512 with sinks and a 512 window,
  the group pooling and the group indexer (score, top 511, expand), Engram's gate.
- **the shape**: a family of its own - src/hy4/ and include/osmos/hy4/ (geometry, roles, forward), q35's and spark's
  shape; DeepSeek's code shared where the maths is the same (Engram's reads, the router), not branched into.
- **out of scope for 0.11.0**: the vision tower (mmproj, later); DFly2 (the release's drafter, its weights BF16 from
  the release) and the file's MTP layer - step 3 picks one.
- **the order** (tests first, each seen to fail): the file's provenance (norms bit for bit); the geometry - every
  tensor in a role, the layer kinds from the file, refusals; Engram's hash against the reference's on fixed ids; iHC,
  MLA, the indexer, the latent MoE each against the oracle by the piece; the forward one sequence against llama.cpp
  (KL at 2K and 8K: past the window and past the indexer's 2,048).
- **done when**: the forward's logits match llama.cpp on the GGUF within the tolerances its tests state (Engram's fp8
  the measured difference), each piece its oracle's.

### 0.11.0 step 2: Hy4-flash's sequence and forward (design, 2026-11-18)

step 1's pieces (osmos/hy4/weights.h, osmos/gpu/hy4_ops.h, the MoE's ops) each the reference's within ~2e-6; step 2
runs them as the model: one forward, its sequences, the whole forward against the reference. the engine's family
(hip_engine_hy4.c) and osmos-api's dialect after it (2b), the speed after that (step 3).

- **the shape**: q35's - include/osmos/hy4/forward.h (Hy4Forward, Hy4Seq, hy4_step_runs, the q35 contracts:
  rollback, reach, prompt, state, marks), src/hy4/hip_hy4.c (the step), hip_hy4_make.c (the weights to the GPU:
  gpu_read_tensor, every tensor but the Engram table), hip_hy4_seq.c (a sequence).
- **one math, prompt and decode**: every step-1 piece computes a token alone (a block a token or a head and token,
  fixed trees), mv_strided's matrices a token's sums whatever the step - so a token's bits are the same however its
  sequence is split into steps, and the prompt path is the decode path. step 3 adds the read math (the matmul, a
  flash attention) the way spark's and q35's did, its bits its own.
- **a layer** (the reference's HYV4FlashDecoderLayer): Engram's residual (layers 1, 11, 21, 31); iHC pre -> attn_norm
  -> MLA (q_a, its norm, q_b; kv_a; the gate; hy4_mla_*; o_proj) -> post_attention_norm -> iHC post; iHC pre ->
  ffn_norm -> the MLP (layer 0 dense; else the router, the latent's down, each token's 16 experts, up, the shared
  expert, their sum) -> post_ffw_norm -> iHC post. the head: hy4_hc_pre's collapse (output_norm), the Q8_0 head, F32
  logits. the streams F32 throughout (the reference's BF16 rounding between layers not copied: KL measures it).
- **the experts**: mv_group_tok (an expert read once for the step's tokens that picked it, a token's bits its own);
  their sum a small op (the picks' weights applied before down, as step 1's test; hy4_moe_sum). the weights whole in
  GPU memory (~89 GiB at NVFP4): no expert cache, no pool - the box holds them.
- **Engram from the SSD**: the table (per_layer_token_embd, 67 GB) stays in its file. a step's rows (64 a token:
  engram_rows on the token and the two before it) read by rowread (q4x's: threads of pread into pinned memory),
  started as the step begins and waited for at layer 1 - a token's 64 x 102 bytes, a 2,048-token step ~13 MB; the
  page cache holds what was read. decoded on the GPU (q4x_rows: Q8_0), then hy4_engram_rows, engram_kv (mv), its
  update. a sequence keeps its last two tokens (the next step's n-grams), rolled back with it.
- **a sequence's state**: a sparse layer - MLA's cache rows (latent + rope, F32: 2.3 KB a token a layer), its token
  keys (128 F32) and its pooled groups (128 F32 a 4 tokens); a sliding layer - a ring of 512 + Hy4_MAX_BACK rows.
  12 sparse layers at F32 ~31 KB a token: 128K tokens 4 GB, 1M 31 GB - past the box with the weights. step 2 holds F32
  and a max_ctx the box fits (~256K); the Q8_0 cache (612 B a row: 1M ~10 GB with the keys) is step 3's, against KL.
- **the indexer in a step**: a token's key written as it lands; a group pooled when its 4th key lands (hy4_ix_pool on
  the groups the step completes); a sparse layer past 2,048 keys selects (hy4_ix_select over its complete groups),
  else dense. rollback past a completed group: the group pooled again when its keys land again (its rows overwritten).
  ix_select's score scratch is n_tok x the groups: a step's tokens x max_ctx / 4 - at 256K a 64-token step 16 MB;
  long prompts in steps sized so (step 3 replaces it).
- **rollback** (Hy4_MAX_BACK 8, a drafted round's): the cache's rows past a position never read again; the sliding
  ring holds 8 rows past its window, so rolling back leaves the window whole; the two tokens kept for Engram as a
  ring of Hy4_MAX_BACK + 2.
- **the whole-forward reference** (oracle/hy4_forward.py): the reference's own decoder layers chained (step 1's
  oracles' setup: HYV4FlashDecoderLayer with its real attention, MoE, MLP and Engram; the head) on CPU in F32 on the
  GGUF's weights dequantised, every Engram row the table's - 2,600 ids (past the window and the indexer's 2,048) of
  real text through the tokenizer: every layer's streams (taps), the logits. llama.cpp with Tencent's patch is a
  cross-check, not the reference (it skips Engram's fp8 and hashes the map's tail otherwise).
- **the order** (tests first): the sequence (rollback restores the bits: a step, a rollback, the step again; a step
  of n against n steps of 1 - the same bits; state save and load); the forward against the reference - each layer's
  streams within a stated error, the logits' KL and top-1 at 2,600 tokens; Engram's reads (the rows rowread brings
  the table's, a token's n-gram across a step's boundary).
- **done when**: hy4_step's logits match the reference's within the tolerances its test states, one token at a
  time and 2,600 at once giving the same bits; then 2b (the engine, osmos-serve, osmos-api's hy_v4 dialect).

### 0.11.0 step 3: the pack - AngelSlim's Q4_K_M, and DFly2 (2026-11-19)

the operator's, 2026-11-19: the pack is the official GGUF (AngelSlim/Hy4-flash-GGUF, Tencent's own compression
team), its Q4_K_M; the NVFP4 build (SPARK-4Bit) dropped; DFly2, the release's drafter, in 0.11.0.

- **the file**: Q4_K_M at 65acb8ae, two shards. -00001 (105.0 GB) converted from the HF release (`general.name`
  Huggingface; the same template and token ids as SPARK's file; 43 blocks, the MTP layer blk.42 BF16 and not
  resident): the routed experts' gate and up Q4_K, down Q6_K on 19 layers and Q4_K on 22; attention, the shared
  expert and the latent's projections Q8_0; iHC's mixes, indexer.proj and output_hc_fn F32; the head BF16. -00002
  (63.4 GB, the same file in all three of AngelSlim's builds): the Engram table in upstream's F8_E4M3 - ggml type 43,
  which osmos had for unsloth's MXFP8. gguf.c tells them apart by room (a 43 whose MXFP8 bytes leave its room but
  whose values fill it a byte each is F8_E4M3, osmos's id 0x100 | 43); quant_dequant decodes it (float8_e4m3fn,
  exact) before Engram's own fp8 round trip. Q6_K's experts by their tokens (mv_group_tok). the reference runs on
  these values (hy4_gguf.py reads Q4_K, Q6_K, BF16 and F8_E4M3, bit for bit gguf-py's).
- **correctness on the file**: every piece's test on its weights (attention, the indexer's 2,600 selections, the
  MoE with Q4_K and Q6_K experts, iHC, Engram) within ~1e-6; the forward at 64 ids KL 1.2e-11. at 2,600 ids one router
  near-tie (layer 1, row 1821, its 16th and 17th experts 3e-8 apart) flips and spreads: --check-layer on the
  decode's streams (the dump had held the read's f16 streams: fixed) puts every checked layer (1-6, 11, 21, 31,
  41) within 5e-7 of the reference on every other row; the logits then bounded by two right runs' spread (the
  reference in BF16: KL 0.113, top-1 59/64; the decode 0.231, 60/64; the read 0.331, 57/64).
- **DFly2** (vLLM's hy_v4 dfly.py / dfly_speculator.py / dfly_inputs.py at 076fe951, AngelSpec's docs): five
  pre-norm layers (gated MLA, 32 heads, a learnable sink, post_proj_norm after o_proj; a dense SwiGLU of 9,216), a
  fusion and a hidden correction, 0.85B parameters BF16 in the release's last shard (87 tensors, read as it ships:
  st_create). a round: the block [y, mask x 5] at positions anchor .. anchor + 5 (y the sampled token); the anchor's
  row + gate * eh_proj([enorm(e); hnorm(h)]), h the target's head input (iHC's collapse, output_norm) at the last
  accepted token; draft layer i reads target sparse layer 25 + 4i's cache - the keys its indexer picked for that
  token (the step's snapshot) and the block's own rows, written into that cache past the position (vLLM aliases the
  draft's KV to the target's: the verify overwrites them) - rope base 1e7, GPT-J's; the final norm; then draft j
  from row j's hidden corrected by the token before it (hidden_norm, embed_norm, a SwiGLU of 3,072) through the
  target's head. no extra KV; each draft attends to ~2,048 keys at any context. the confidence head unused (vLLM's).
  every step keeps the snapshot a draft reads: its last HY4_DFLY_KEEP rows' groups at the five layers and their head
  input. the engine loads it Q8_0 (its matrices and a copy of the head for the picks: ggml's rounding of the BF16;
  the same acceptance), HY4_DFLY_DRAFTS a round cut where the drafts' probabilities multiply under 0.3.
- **DFly2's checks**: oracle/hy4_dfly.py (the speculator's math transcribed, F32 on the release's BF16) on osmos's
  own target state: at 600 and 2,600 tokens (the indexer's picks dense, then 512 of 650 groups) the same five drafts,
  their probabilities within 0.004 and 0.007; drafted rounds verified in the decode's math the tokens plain greedy
  decoding's, bit for bit, in the test, hy4_run and through osmos-api.
- **Q3_K, the pack** (the operator's, 2026-11-19, after AngelSlim's benchmarks: Q3_K 53.8 / 64.3 / 63.2 / 51.9 on
  PPTGen / DeepSWE / APEX-agents / AutomationBench, Q4_K_M 54.1 / 62.7 / 62.6 / 51.0, BF16 54.2 / 64.6 / 63.1 / 52.2):
  its first shard 92.0 GB (the experts' gate and up Q3_K on 22 layers, Q4_K on 19; every down Q4_K; the rest as
  Q4_K_M's), its second the same Engram file. Q3_K's decode (ggml's dequantize_row_q3_K, every product exact) under
  every path. resident ~79 GiB against ~91: decode no faster (its 30 ms of Q8_0 attention and dense matvecs at the bus
  are the two builds' alike; the experts ~15 ms) - its gain the memory, which 1M wants.
- **the context's bytes**: MLA's latent rows Q8_0 (the rope part F32: 800 bytes a row against 2,304; the attention
  over them the F32 path's over the decoded rows, bit for bit), the indexer's token keys a ring (a key read only when
  its group completes, or after a rollback: a step's tokens, a pool's and the reach - exact), the pooled groups F32:
  ~11 KB a token. the Q8_0 cache: 64 ids KL 0.033 (the reference in BF16 0.028); teacher-forced NLL over 2K / 8K
  tokens 2.908 / 3.656 against F32's 2.970 / 3.694. 1M loads in ~98 GiB, ~22 GB of the box left.
- **a decode's indexer at long context**: its scores a thread a group read the group's key once a head at 512-byte
  strides, and its selection a block a token - at 128K 113 ms a step, at 1M 0.9 s. now 32 groups a block (their keys
  once in LDS for every token of the step, a thread a (group, head)'s dot: the same bits) and, for a step's few tokens,
  the selection over many blocks (4 radix passes of integer-atomic histograms, then counts, offsets, writes: the same
  picks): 8.7 / 66 ms, a verify's 6 tokens 44 / 344 ms. the scratch in sub-batches of 256 tokens (4.3 GB at 1M -> 270 MB).
- **a long prompt's limit**: at 32K the prefill's cost is MLA's attention a token at a time (47%: no matrix cores) and
  the indexer's scores (20%, growing as n^2): 177 tok/s at 32K, 124 at 128K, a 1M prompt ~1.5-2 hours. the next step:
  the prompt's attention and scores on the matrix cores (f16 inputs: against KL, as the read's other matrices).
- **speed** (performance, 1K): the experts' matvec at the step's own tokens (one token the single-token kernel, not
  the 8-token one: 83.1 -> 63.4 ms a token); DFly2 accepts 2.4-2.9 a round, code 15.8 -> 24.4 tok/s, prose 15.8 ->
  22.5. a verify of 6 tokens reads ~5x one token's experts (~80 distinct of 512 a layer): MoE's floor on drafting.

### 0.11.0 step 4: speed - the prompt on the matrix cores, a decode's reads (2026-11-19)

the operator's, 2026-11-19: no deadline - push decode and prefill as far as they go in 0.11.0, a commit each. on Q3_K
(every number `performance`; the references regenerated on its file first: MoE within 5e-7, 64 ids KL 1.4e-11, 2,600
ids 0.061 F32 / 0.097 Q8_0 against the reference in BF16's own 0.151; DFly2's drafts the same at 600 and 2,600).

- **a prompt's indexer scores on the matrix cores** (ix_score_mm_kernel): 16 tokens x 64 groups a block, a head's tile
  8 WMMAs over the 128 dims, its weighted relu summed in registers. f16 in, F32 sums: 14 of 552 choosing tokens a
  group apart from the F32 loop's at the 511th (test_hy4_indexer_gpu bounds it). 32K 166 -> 210 tok/s.
- **a prompt's MLA attention on the matrix cores** (mla_mm_kernel): absorbed MLA is MQA, so a block is a token and 16 x G
  of its heads (G 4 at 64 heads, 2 at 32) and its keys go 16 at a time to LDS as f16 - K [key][dim] and the latent's
  V^T [dim][key] (the same bytes, both layouts: RDNA 3.5 has no transposing load), written key-fastest (V^T's
  consecutive halves, K's rows on distinct banks: the pads were masking a bank conflict - unpadded and key-slow, G=2
  went 22.5 -> 30.3 ms). a wave 9 of the score's 36 16-dim chunks, its Q's A fragments in registers (72 VGPRs); the 4
  partial tiles summed in LDS in a fixed order; each wave its own copy of the online softmax (the same P), then P.V a
  quarter of the 512 latent dims (8 tiles). the next tile's Q8_0 codes fetched to registers under the current one's
  math. hy4_mlabench, 2,048 tokens, Q8_0 cache: a sliding layer 89.9 -> 13.4 ms (10.9 TFLOP/s), a sparse 208.7 ->
  30.9 (G=1 49.3 / 93.4: the shared tile is the lever). the layer's error against the reference 2.2e-4 of its range
  (the Q8_0 cache's own 4.9e-3); a token's output its own keys' alone: its bits whatever the step.
- **which steps**: hy4_mla_attn and hy4_ix_select take the step's read flag - a prompt's (read) on the matrix cores, a
  decode's and a verify's always the F32 math. (first gated on a step's tokens: the forward test's decode measure,
  a one-step 2,600-token prompt, took the f16 scores - its "router near-tie" at layer 1 was that; on the flag, the
  decode's math is the reference's at 2,600 too, KL 1.4e-10.) HY4_MLA_F32 / HY4_IX_F32 the F32 paths for an A/B.
- **is f16 a loss?** teacher-forced NLL, 8 windows of 8K tokens (prose.i32 at 0, 4K, 10K, 16K, 20K, 28K, 33K, 38K):
  the f16 path minus F32 +0.051, -0.007, +0.033, -0.018, +0.025, -0.009, +0.003, -0.002 - mean +0.0095, SE 0.0085,
  four each way: the near-ties' spread (one window alone read +0.051: why one text is not the measure). the
  scores alone +0.017 and the attention alone +0.038 on the first.
- **a decode's reads**: the head read as its Q8_0 copy (made at load, the BF16 freed: -370 MB; 8K teacher-forced NLL
  3.62285 -> 3.62286, the same ids): 61.4 -> 58.8 ms a token, DFly2's round 43.0 -> 39.5 (its picks read it already).
  mvsweep hy4: a Q8_0 matrix of 8M values or more 4 chunks in flight a lane at one token (the sliding gate 16384 x
  3072 305.8 -> 244.1 us), Q3_K's experts 2 rows and 2 in flight (72.8 -> 67.4), Q4_K's 2 in flight (and Qwen3.8's
  UD-Q4_K_XL shapes, 51.9 -> 49.4): 63.5 -> 60.7 ms a token, the same bits.
- 32K prefill, all of it: 166 (step 3) -> 210 -> 393 tok/s.
- **DFly2's acceptance**: hy4_run STATS=1 (each draft reached, by place and probability; CUM=0: all five made).
  calibration differs by text - prose's p 0.3-0.5 drafts accepted 62-83%, code's p 0.3-0.4 33% - and the floor's
  sweep at 1K, 256 tokens: code 21.3 / 23.4 / 25.3 tok/s at 0 / 0.2 / 0.45, prose 25.9 / 29.1 / 30.2, WikiText 28.0 /
  30.4 / 29.8: 0.45 near the best for all. by context (WikiText, a different place of the text each): 3.03 a round at
  2K, 2.45 at 4K, 1.93 at 32K - but the 32K prompt's last 1K alone accepts 1.56, its 32K context 1.93: the text's,
  not the context's. vLLM's inputs re-read (dfly_inputs.py, dfly_target_reuse.py on main): the history the target's
  top-k for the last accepted token's row (source_row), a local window only if dfly_context_local_window (the
  release's config: None), then the block - osmos's; at 8K osmos's drafts the reference's (the same five, within
  0.004). test_hy4_dfly_gpu OSMOS_TEST_DFLY_IDS: a prompt from an ids file (past the fixture's 2,600).
- **a requant of the attention's gate and output measured, not shipped** (the operator's, 2026-11-19: DFly2 as it
  is, Tencent's Q3_K as it ships). they are 3.85 GB of a token's ~9.6 (Q8_0); tools/evo/requant_hy4.py (ggml's
  quantizers on the file's own Q8_0 values, no imatrix) + gguf_assemble (btrfs clones). KL against the reference,
  the read, Q8_0 cache, 64 / 2,600 ids: Q8_0 0.056 / 0.142 (top-1 56, 58); Q6_K 0.044 / 0.166 (54, 57); Q5_K 0.074 /
  0.257 (55, 54); Q4_K 0.143 / 0.480, max 11.8 (49, 53) - while Q4_K's WikiText NLL read lower (8 windows' mean 3.651
  against 3.717): NLL on raw text is not fidelity. decode once tuned (mvsweep hy4: every type 180-230 GB/s at the
  best R / U) ~4 / 5.5 / 7 ms a token of 59 - none the 30 tok/s bar's lever (a token's floor ~45 ms at the bus: that
  bar is DFly2's rounds). a real candidate would start from the BF16 release with an imatrix.

## 0.9.0: q35 behind the engine - vibes27b served (design, 2026-11-16)

the q35 forward (above) runs one sequence a step and keeps one DeltaNet state: enough for its checks against HF,
not for osmos-serve. what the engine's family table (src/run/engine_impl.h) asks of it, and how q35 answers -
q4x's contracts (osmos/q4x/forward.h) wherever the shapes are the same, its code where it is not.

**why not q4x's forward** (measured by reading it, 2026-11-16): q4x is not Qwen-Next's MoE on optional parts - its
every layer and residual hyper-connected (hc streams: embed expands, mixers join, no plain RMSNorm + add), its
attention always QSA's indexer, an n-gram (PLE) layer; its geometry and roles require all three, and its MTP head is
hyper-connected too. q35 on it is ~800 lines of branches in the code whose Qwen-Next bits must not move, and none of
its speed is q35's (hc, MoE). q35 keeps its forward; what both share is already shared - the DeltaNet's, conv's and
attention's kernels (q4x_ops.h), which take a ring of states.

**the sequence** (q35_seq_*): q4x's.
- a ring of Q35_SLOTS = Q35_MAX_BACK + 1 states a DeltaNet layer (q4x_delta's and q4x_conv's `slots`, `cur`): a step of
  n tokens leaves the state in slot (cur + n) % slots, the ones before it behind; `q35_seq_rollback(n)` a slot index
  and the position back (the attention rows past it are never read again: a later step overwrites them). Q35_MAX_BACK
  8, q4x's (a drafted round's tokens: OSMOS_MAX_BLOCK). a slot is 48 x 48 x 128^2 floats, 151 MB: 9 slots 1.36 GB a
  sequence - a server's one or two sequences hold it; a reach of 0 after a load, as q4x's.
- LSA: a block closes (its buckets made) as its 512th key lands; a rollback across a close would leave buckets of keys
  no longer the sequence's. so the reach stops at the last close: `reach = min(back, position - 512 closed)` with LSA
  on (a drafted round of 8 crosses a boundary once in 64 rounds; its rollback then refused, the server's re-read from
  the mark - rare and correct).
- `q35_seq_prompt(end)` / `q35_kept(row)`: the head run for rows at end - 1 and after (a prompt's last row a server
  reads), q4x's rule; the head is 1.35 GB a row-set read, so a long prompt's step skips it.
- save / load / mark: q4x's format (a header: format, identity, position, last tokens; the DeltaNet states and conv
  histories of the current slot; the attention rows below the position; LSA's index vectors, centroids, buckets and
  closed count; an FNV-1a of it all), its refusals (another identity, a short or damaged state). a mark: the current
  DeltaNet / conv slots and the position (the attention rows below only grow), ~155 MB.

**the step** (q35_step over runs): runs of several sequences, each its consecutive tokens; the matrices once for all
runs' tokens, each sequence's DeltaNet, conv, rotation, cache and attention on its own rows. two maths, as
DeepSeek's (the engine's `read`): a prompt's matrices the matmul (WMMA over f16) at any size, a decode round's
mv_fp4 in steps of 4 tokens at most - each a token's own bits however a step is split or shared (mv_fp4's sums a
row's lanes and its warp's tree whatever its R / NT / U: fp4bench SWEEP=1's checks), so drafted rounds give plain
decode's bits. measured (low-power, q35's NVFP4 shapes): mv_fp4 216 GB/s at a token; the matmul flat from 1 to 16
tokens, 120-150 GB/s even with NVFP4's decode by permutes - decode on the matmul would be ~1.6x slower. the cost of
mv_fp4: a drafted round of 9 tokens reads the weights 3 times (a multi-token mv_fp4, its bits the same, is the
next kernel for drafting). since measured: a multi-token mv_fp4 does not scale (16 tokens 8x one's: x's traffic), and
the matmul's one-tile NVFP4 path is now 156-206 GB/s at 1-16 tokens (below, "0.9.0: the kernels' tuning") - with a
drafter, decode's rounds on the matmul alone (one math), a token ~1.18x the matvec's.

**the engine** (hip_engine_q35.c, `qwen35` in families[]): q4x's adapter - every weight resident (no budget, picks or
guess), batch / logits / greedy / prompt / rollback / reach / position / state / marks, identity. no drafter in this
step: `draft` NULL (osmos-serve then decodes plain). the MTP head (blk.64.nextn.*, dense, no hc - not q4x's) and the
operator's DFlash drafter for q35 (DFlash2's protocol, q35's target geometry) are the next step.

**tests first** (each seen to fail before its code): a sequence rolled back n <= reach then fed the same tokens gives
every logit's bits again; save -> load into a new sequence -> the same next logits; two sequences in one step against
each alone, the same bits; a rollback past the reach (and across an LSA close) refused, the sequence unchanged; a
damaged or another model's state refused, the sequence empty.

## 0.9.0: the kernels' tuning (measured, 2026-11-16, performance unless marked)

what the dense model taught, kept and not. every change below the same bits (q35's 2,048-token logits dumped at
steps of 8, 16, 64, 100 and 2,048 and compared byte for byte; the gate: the GPU suite, Inkling's rows both splits,
Qwen's and DeepSeek's ids and streams against 0.8.0's).

**the tools.** rocprofv3's counters before any guess: SQ_WAIT_CNT_ANY / SQ_WAIT_INST_ANY / SQ_WAIT_BARRIER over
SQ_WAVE_CYCLES (where a wave waits), GL2C_EA_RDREQ_DRAM against a matrix's bytes (a line fetched twice), and the
compiler's -Rpass-analysis=kernel-resource-usage (VGPRs, spills, occupancy). the box's ceilings: a cold read 244 GB/s
at both profiles (the profile moves compute clocks, not DRAM: decode's tok/s the same at low-power and performance),
f16 WMMA 53 TFLOP/s at performance (8 independent chains a wave). two traps: __syncthreads() is a fence (it waits
every load in flight - a prefetch across it is lost; __builtin_amdgcn_s_barrier() is the barrier alone), and a
wave's memory waits are in order (a load used early waits on every load issued before it).

**kept.**
- NVFP4's matmul at one column tile (1-16 tokens: a drafter's verify rounds): a lane its row's 36-byte block whole
  (a 64-value slab one block; the chunk at a time was a byte and four 16-bit loads a step, each waited), the next
  slab's in flight: 155 -> 206 GB/s (gate / up), 145 -> 193 (qkv), 122 -> 164 (ssm_out), 143 -> 156 (down). down's
  long rows (34 slabs a wave): a line's 3.5 blocks are 3-4 waves', the waves drift apart and a line is evicted before
  its last reader (DRAM reads 1.6x its bytes) - its waves kept in step by a fence-free barrier every 4 slabs, past
  16 slabs a wave: 156 -> 177 (the barrier on every row cost the rest 3-8%; the loop compiled twice, a runtime branch
  in one cost 5-8%). a round of 8 tokens 127.6 -> 97 ms.
- NVFP4's prompt matrices on gemm_kernel (Q6_K's and Q8_0's, the same bits as tile), the tensor's scale in the store
  (mm_tokens_scaled: ops_scale's multiply of the same sum), q35's x16 shared by the matrices of one x. vibes27b's
  2,048-token prompt 326 -> 446 tok/s at low-power, 515 at performance.
- prompt attention (q4x_attn) without picks: a chunk whole for a group of 10 tokens read once for the group
  (fa_whole_kernel, 8 waves, a wave a 16-row tile and half of O; 256 VGPRs and a 340-byte spill -> 230 and none),
  each token's last chunk fa_kernel's: a 16K prompt 281 -> 343 tok/s at low-power, 400 at performance (QSA's picks,
  Qwen, keep fa_kernel alone).

**measured, not kept.**
- the prompt gemm (35.5 TFLOP/s, 67% of WMMA's): bigger blocks (512 / 1,024 threads: -5-15%), other wave grids
  (-14-45%), the weights touched two slabs ahead (level), x staged in LDS with the weights' loads apart from their
  decode (-22%: the waits moved to LDS). without its decode at all it runs 43 (81%): a rewrite's ceiling ~+20%.
- the one-tile NVFP4 path: two slabs in flight (level), 2 / 4 row tiles a wave sharing x (level / -15%: x's L2
  traffic not the bound), its LDS sized to what it uses (-3-5%: more blocks a CU, more contention).
- the codebook experts' one-tile kernel (IQ1_S / IQ2_XXS / IQ2_S, mmsweep ink2's 8 experts): the next slab's raw
  words in flight (IQ1_S -7%: registers, so fewer blocks resident), IQ1_S's grid copied to LDS (-21%: LDS-bound
  occupancy 7 -> 5 blocks a WGP). IQ2_S on group_kernel instead: +5-12% at performance, but the one-tile kernel won it
  at low-power (its note) - left.

**the families' dense parts** (each served pack's own types, fp4bench / qbench-style cold timings): Inkling's attention
and head Q5_K, DeepSeek's attention Q5_K - both resident as Q5_KR (quant_repack_q5k: 16-row tiles a wave's loads
contiguous), the matmul 196-231 GB/s, within ~5% of the matvec; DeepSeek's shared experts Q8_0 163-198. what is left
there is small (attn_kv's 512 rows 76-97 GB/s, ~0.4 ms a token). the experts are the gap: Inkling's IQ1_S 94 GB/s,
IQ2_XXS / IQ2_S 110-117, IQ3_XXS 140 at 1-8 tokens (~112 averaged by bytes: ~28 ms of an Inkling token, ~14 at the
227 GB/s ceiling).

**next: IQ1_SR, IQ1_S repacked for the one-tile step** (design). IQ1_S's slab is two memory trips in series - the
weights' loads, then 8 grid lookups (global_load_b64) indexed by them - and its blocks are LDS-bound (7 a WGP against
the VGPRs' 12: each lane decodes whole 32-value groups in a layout not WMMA's, so a half slab goes through LDS). a
layout where a lane in WMMA's own layout (row l % 16, half l / 16: chunks 2g + half of a step) reads its slab's
fields in one contiguous load - its 8 qs bytes, its 8 chunks' 3 grid bits, its 4 groups' scale and sign: 12 bytes a
lane, and each row's d - is 400 bytes a tile's slab, IQ1_S's own size (pre-expanding the grid instead would remove
the lookup at +40% bytes: refused). no LDS between decode and WMMA, occupancy the VGPRs' (the kernel's note: 7 ->
12 blocks 211 -> 190 us). estimated (not measured) 94 -> 115-125 GB/s: ~2-2.5 ms an Inkling token, DeepSeek's 22 GB
of IQ1_S experts too. unlike Q5_KR (dense, resident, repacked once at load) experts stream into the cache on demand
and run on the CPU's path in the file's layout: the repack belongs to the fetch (a staged expert repacked on its way
into the cache), the CPU path keeps the file's bytes, the cache's slot the repacked size (the same). tests first: a
repacked expert's decode against IQ1_S's bit for bit (test_quant_gpu), mm_group on IQ1_SR against IQ1_S's at 1 / 2 /
5 / 16 tokens, a streamed expert's bits against a resident one's.

## the tiers on battlestation: two 5090s, 96 GB, one NVMe (design, 2026-11-15)

the 10M agent's first box is CUDA's, not the Halo's (above: one 110 GiB pool at ~256 GB/s). three memories, each a
cache of the one below; the NVMe file the sequence itself (write-through), so a 10M context survives a restart.

### the inputs (measured unless marked)
- the q35 forward on CUDA (src/q35, 2026-11-15): HF's tokens within KL 0.0011 / top-1 64 of 64 at 64 tokens, 0.017
  / 97.2% at 2,048 (BF16-activation reference); the NVFP4 GGUF's blocks byte-identical to the ModelOpt export.
- a 5090: 1,695 GB/s read (a streaming kernel). host to GPU: GPU 0 54.3 GB/s (x16), GPU 1 28.8 GB/s (x8, its lanes
  shared with both NVMe). the 990 PRO 4 TB, O_DIRECT reads of stock shards (a Python harness, threads for depth):
  1 MB sequential 7.05 GB/s, 1 MB random 7.09; 64 KB random 6.56 GB/s (100K/s); 32 KB 4.43 (135K/s); 16 KB 2.2-2.3
  (137-142K/s at 32-128 deep) - 16 and 32 KB at one request rate: the harness's ceiling, not the drive's (io_uring
  in C will say). a request of 64 KB or more is the drive's whole rate.
- the read's host reference (src/lsa): Ward 1.3 ms a block on one core (320 blocks, test_lsa) - a 10M prompt's
  327,680 block-layers ~7 min on one core, <20 s on the 7960X's 24: bucketing keeps up with any prefill.
- where a read's picks fall (night5's 64K sessions, queries past 40K, ~4,000 picks each): <4K old 13-16%, 4-16K
  35-36%, 16-32K 29-31%, >=32K 19-20%. picks spread over the whole context, not its tail: recency alone is not the
  cache; a run of tokens' reuse of buckets is (**unmeasured**: consecutive positions' picks, next on the GPUs).

### the bytes at 10M, two KV formats (kvfmt's: FP8 528 B a 512 values, FP4 E4M3/16 288 B)
| | a token | 1M | 10M |
|---|---|---|---|
| KV, FP8 | 33.8 KB | 35.4 GB | 354 GB |
| KV, FP4 (E4M3 a 16) | 18.4 KB | 19.3 GB | 193 GB |
| centroids (BF16) + bucket tables | 260 B | 0.27 GB | 2.7 GB |
| index keys while a block is open | 2 KB (the open block only) | - | - |

FP4 KV's cost to the model is **unmeasured** (a teacher-forced run with K and V rounded, as nvfp4.py's W4A4); /mnt/data
has 390 GB free: FP8 at 10M fits once, FP4 twice.

### where a block lives (the model split 34 / 30 layers over the two GPUs, as training)
| tier | per GPU / total | FP8 tokens | FP4 tokens | holds |
|---|---|---|---|---|
| VRAM | 32 GB less weights ~10, scratch ~2, its layers' centroids ~1.4, states 0.1: ~17 GB / ~34 GB | ~1.0M | ~1.85M | the window, sinks, every centroid and table, then the newest blocks, then the hottest buckets |
| RAM (pinned) | ~64 GB of 96 | ~1.9M | ~3.5M | the next newest blocks, then hot buckets the NVMe served |
| NVMe | 354 / 193 GB | all | all | every closed block in bucket order, appended at its close (the sequence's file) |

so VRAM + RAM hold ~2.9M tokens of FP8 or ~5.3M of FP4; past them the misses go to the file. a bucket is one
contiguous ~17 KB (FP8) a layer - under the 64 KB a request needs for the drive's rate: the file's unit a page of a
block-layer's neighbouring buckets (~4 to 64 KB), a miss reading its page (the neighbours' bytes a prefetch, kept in
RAM), or the whole block-layer (1.08 MB) when several of its buckets are picked.

### a decode token at 10M (the GPUs in sequence: GPU 0's layers, then GPU 1's)
- weights: ~19.7 GB, each GPU its half at ~1.7 TB/s: ~11.6 ms.
- centroids: 2.7 GB, each GPU its layers': ~1.6 ms. (FP8 centroids or int8 dots halve it.)
- picked KV: 4,612 keys x 2,112 B x 16 layers = 156 MB (FP8; FP4 85 MB). from VRAM ~0.1 ms; from RAM over PCIe a GPU's
  half 1.4 ms (GPU 0) + 2.7 ms (GPU 1); from the NVMe, in 64 KB pages at 6.5 GB/s, ~24 ms if every pick missed (16 KB requests: ~70 ms).
- so ~14-17 ms when the picks hit VRAM / RAM (~60-70 tok/s), up to ~35-40 ms all from the NVMe (~25 tok/s) - before
  the MTP head's drafts. a layer's misses are known only once its query is (the pick is the query's): their reads
  overlap the three DeltaNet layers before the next attention layer, ~3/64 of a token; the rest waits.
- today's numbers to beat first: 46 tok/s (osmos) / 78 (llama.cpp) at 2K, dense.

### a prompt at 10M
- the read makes attention linear (~4.6K keys a query); the weights' matmuls are the cost: osmos's prefill today 292
  tok/s (q4x's RDNA matmul and fa_kernel on emulated WMMA, untuned on CUDA) - a cold 10M read ~10 h; at llama.cpp's
  class (~2-4K tok/s, **unmeasured** on this model) 45-90 min. an agent's context grows a turn at a time, each token
  read once, the rest kept: the cold read is the benchmark's, not the session's.
- each closed block: Ward (host, 1.3 ms; or the GPU's), the block rewritten in bucket order, appended to the file.

### the order (from step 1 of the section above)
1. the read in VRAM to the budget (1-2M): the GPU's centroid scan and pick, checked against src/lsa's read (the same
   sets - the host reference agrees with lsa.py's on every block and read, test_lsa); quality to 1M against night5's
   method, now in osmos (HF's teacher stops at 64K: extraction OOMs at 128K).
2. RAM and the file: the block cache's policy measured on consecutive tokens' picks (the reuse number above), the
   same read bits at every cache size; FP4 KV measured, then chosen.
3. 10M over turns; the release's numbers: recall and decode at 1M, 4M, 10M.

## a second GPU: CUDA, the flagship its first model (scope, 2026-11-14)

the operator: the first model with CUDA support is the 10M flagship. the box: battlestation, 2 x RTX 5090 (sm_120,
32 GB, ~1.8 TB/s each; CUDA 13.0 at /usr/local/cuda, driver 580), 96 GB RAM, the 990 Pro. the dense 27B NVFP4 (~16 GB)
sits in one card; the safetensors, the oracle and the training pipeline are here, so the family is brought up here
first and on the Halo second.

### the reach, measured (main b52b805)
- host: ~40 HIP runtime names (hipMalloc/Free/Memcpy[Async], streams, events, host-mapped memory, MemGetInfo) in 24
  files - each a CUDA name one for one; hsa-runtime64 and the NPU (XRT) beside them.
- kernels: 5,271 lines, 18 files. AMD's own: `__builtin_amdgcn_wmma_f32_16x16x16_f16_w32` (9), `_wmma_i32_16x16x16_iu8`
  (2), `_wave_barrier` (9), `_perm` (8), `_fence` (4), `_sudot4` / `v_dot4` (4), `_s_sleep` (2), `__hip_atomic_load`
  (1); `__shfl_xor` (25), `__ballot` (2) - the rest (88 __syncthreads, 45 __launch_bounds__, LDS) is CUDA's too.
- the wave: gfx1151's 32 lanes are a warp's 32 - the kernels' lane arithmetic carries over as written.

### one source
- the kernels stay `.hip`; the CUDA build compiles them with `nvcc -x cu -arch=sm_120 --fmad=false` (the
  `-ffp-contract=off` contract: no contraction the source did not write).
- one port header (`include/osmos/gpu/rt.h`): the runtime's names, and each AMD intrinsic as an osmos function with
  two bodies - wave_barrier `__syncwarp`, perm `__byte_perm`, sudot4 `__dp4a`, shfl_xor `__shfl_xor_sync` (all lanes),
  ballot `__ballot_sync`, s_sleep `__nanosleep`, the WMMA tiles `mma.sync` (m16n8k16 f16 -> f32, two to a 16x16; the
  int8 tile m16n8k32). no HIP-on-NVIDIA layer (no ROCm on this box, and it is another project's code in the build).
- **decision (operator)**: one source and the header, or `.cu` files of their own. one source keeps one kernel a
  concept (AGENTS: one shape per concept); the cost is the header's two bodies and `#if` at the WMMA tiles.

### what the CUDA build holds
- the dense family only, first: ops (norms, rope with YaRN, the KV formats), mv/mm (BF16, the K-quants it reads,
  NVFP4), attention (dense, and LSA's sparse read through sparse_attn's index list), the DeltaNet, the MTP head.
- not in it: the NPU, hsa, the membrane and the expert pool (MoE paths built on unified memory), DeepSeek and
  Qwen-Next - each later, by its own ask.

### memory on a discrete card
- the Halo's "one pool, read in place" is unified memory: a host-mapped read on a 5090 crosses PCIe (GPU0 x16 Gen5
  54.3 GB/s, GPU1 x8 28.8, measured 2026-11-06). so the tiers gain a level: VRAM (weights, DeltaNet states, centroids,
  window, the hottest KV blocks) -> pinned host RAM (the block cache, copied in per token) -> the NVMe file.
- VRAM: 32 GB less the weights and head 16.2, the states 0.15, the centroids (2.7 at 10M), a step's scratch (~2):
  ~10 GB of KV blocks (~300K tokens); host ~75 GB (~2.2M more); the NVMe past that.
- a decode's worst case from host RAM: 156 MB at ~54 GB/s ~3 ms.

### the bits
- osmos's contract (a token's bits independent of the batch and the step) holds a backend at a time. HIP's and
  CUDA's bits differ (the WMMA tiles' accumulation, exp and rsqrt): each backend its own fingerprints, each against
  the double oracle within the bound its test states; the schedule-invariance tests run on both unchanged.

### NVFP4 native (CUDA's own, after the family runs)
- decode: the matvec dequantizes (bandwidth-bound: ~16 GB a token at ~1.8 TB/s, ~110 tok/s ceiling plain).
- prompts: sm_120's block-scaled FP4 MMA (E2M1 x E4M3 scales of 16, the format's own) - the matmul in the weights'
  format, no dequant; a kernel only CUDA has.

### the order
0. the build and rt.h; the shared tests (tests/gpu: ops, kvfmt, round, quant, mv, mm, attn) passing on CUDA.
1. the dense family on CUDA: forward against HF's on this box (Qwen3.8-27B, then -vibes; the safetensors here), the
   MTP drafts, the fingerprint.
2. LSA's read; 3. the tiers (VRAM, host, NVMe); 4. 10M - then the same family on the Halo, HIP, against the same oracle.

## 0.7.6: finding the layers that cost a pack its recall - osmos-evo (2026-11-14)

evo-A recalled every fact of the 1M recall stream but one: the ivory code, 188K back, its first answer token 0.47
(UD-IQ2_XXS: 0.983). the method that found why, and the pack it made (osmos-evo: evo-A2), each step a measurement:

1. **a probe, not the whole read.** tools/evo/recall_probe.py cuts the stream to its tail (the questions and their
   answers) after the last W tokens of its body, the fact planted D back - minutes a probe where the whole read takes
   68. the first answer token's P, kld's DUMP (MASK= the probe's): W 15K / D 12K 0.993, D 0.9K 0.997; W 128K / D 11K
   0.961; W 256K / D 11K 0.966, D 188K 0.793; 1M / 188K 0.47. a recall of distance and length, not of the text.
2. **what it is not.** the indexer's picks (selprobe, both packs, the probe at 262K) hold the note's rows as often in
   evo-A as in UD-IQ2_XXS (more, past layer 24): the keys reach the attention; what reads them is the difference.
3. **bisect by overlay.** tools/evo/overlay.py clones another pack's tensors (UD-IQ2_XXS's routed experts) for a set
   of layers and kinds into one GGUF (btrfs: no space); kld's and dbench's OVERLAY= run the base with them. at W
   256K / D 188K: layers 0-9 0.888, 10-19 0.970, 20-29 0.885, 30-39 0.794 (none); 10-14 0.954, 15-19 0.924; 10-19's
   down alone 0.877, its gate and up alone **0.982** (UD-IQ2_XXS 0.995). evo-A holds those at IQ1_S (1.56 bpw),
   UD-IQ2_XXS at IQ2_XXS (2.06).
4. **confirm on everything else**, the 0.6.6 protocol's rules: wiki10k's working rows 0.1752 -> 0.1578 (-0.0174 +-
   0.0032, the halves -0.0185 / -0.0162); its dev rows once -0.0098 +- 0.0065; the hold-out (27,459 assistant rows)
   0.0485 -> 0.0422 (-0.0062 +- 0.0003, 18 standard errors; evo-A had sat 0.0006 above UD-IQ1_M there); the 1M
   stream's ivory 0.47 -> 0.96, its other answers unchanged.
5. **price it.** +5.8 GB of pack, ~91 MB a token more (6 of 384 experts a layer, ~1.5 MB each, 10 layers; 2.1 GB of
   expert bytes a token). low-power, the same build: decode at 65K level (15.2 / 15.5), 262K 15.4 -> 14.7, 523K 15.9
   -> 13.7 (the larger pack's experts less resident beside the deeper KV). at performance (0.7.2's suite: 64K
   context, three questions x 256): plain 19.1 / 18.8 / 18.7 -> 18.1 / 17.6 / 17.3, drafted 38.3 / 29.8 / 38.8 ->
   32.7 / 28.9 / 36.9 (acceptance the same: 195 / 172 / 205 against 196 / 173 / 203); against UD-IQ2_XXS's 14.7 /
   14.4 / 13.6 and 28.6 / 22.0 / 27.3. drafted after 65K 31.1, plain at 65K / 262K 16.6 / 17.4. (two low-power
   drafted runs at depth read +16% / +25%: the packs answered differently, so the drafter drafted other text - the
   same-text suite is the comparison.)
6. **bake and ship it as a patch.** gguf_assemble with the overlay gives evo-A2's shards (shards 1 and 4 evo-A's,
   byte for byte); gguf_delta against evo-A the patch (20 tensors, 23.36 GB, cloned); evo-A + the patch assembled
   again gives every evo-A2 shard's SHA-256. the installer derives a set from a derived one (inputs() follows a
   derived base to its published files; an install that has evo-A fetches the patch alone). the pack is osmos-evo
   (osmos-evo-a an alias; rig's row deepseek-1017-evo, the old id an alias - a row under it replaced, its port and a
   default kept).

the method in short, for any pack: a symptom (a recall that wavers, a KL tail) -> a probe that reproduces it in
minutes -> rule out the paths that are not the weights -> bisect the weights by overlaying a stronger pack's, by layer
group, then by kind -> keep the smallest overlay that recovers it -> confirm on the protocol's text, dev rows and
hold-out -> price it in bytes a token and measured speed -> bake, delta, verify, ship. osmos-evo takes further
patches the same way (each one's own replacement tensors on evo-A2's shards, pinned by its inputs).

## 0.7.5: a turn reuses its prompt wherever the client leaves it (2026-11-14)

A user saw no cached tokens on DeepSeek across turns. Measured through osmos-api (probe: three-turn chats,
real answers, `cached_tokens` against the previous request's `prompt_tokens`), then against the shapes other
harnesses send (a survey of opencode, Kilo, Cline, Roo, Continue, Aider, Qwen Code, Goose, Zed, Open WebUI,
LibreChat, SillyTavern, the OpenAI Agents SDK and LangChain: how each writes an answer back) - three misses:

- **DeepSeek, thinking without tools: every turn read whole.** its generation prompt ends `<｜Assistant｜><think>`;
  the next turn renders that place `</think>` (earlier reasoning dropped, `_drop_thinking_messages`). the state kept
  at the prompt's very end (0.7.1's snapshot) was never a prefix of the next prompt, and a family that reads apart
  cannot roll back into a prompt. a retry of the same prompt (one token is always left to read) read whole too.
- **Qwen, a client that does not send reasoning back: every request read whole, tool loops too.** Qwen continued on
  its decoded tokens (rollback reach 8); a history that writes the answer otherwise (no `reasoning_content`: Continue,
  Open WebUI, Roo's generic provider, LangChain, the Agents SDK for Qwen; the reasoning in `<think>` tags in the
  content) leaves them at the answer's first token, and a kept conversation (slots) held its answer too, so it never
  matched either. re-serialized arguments (compact, or LangChain's spaced) and `content: " "` did not miss: Qwen's
  parse writes them as the model did.
- **a new user message after a tool loop, the reasoning dropped there** (DeepSeek without tools - a client dropping
  them between turns; Qwen with `preserve_thinking: false`): the prompt left at the first answer after the last user
  message - llama.cpp's same miss (ggml-org/llama.cpp#20225, fixed by a checkpoint there, #22929); maya keeps restore
  points for it (MAYA_DS4_RESTORE_POINTS).

**the points** (tools/serve: Conv.prompt, Conv.user). a conversation keeps up to two places it goes back to, and a
request goes back to the furthest its prompt continues:
- the prompt's, one token short of its end: the generation prompt's last token (`<think>`, Qwen's newline after it)
  is the one a later turn renders otherwise. the read stops there, the point is kept, the last token read alone - a
  prompt in pieces is the bits of one read whole. a retry, a regenerate, an edited answer: back to it.
- the last user turn's (GEN `mark=`): osmos-api renders the request again as its next turn (one more user message)
  when the dialect says the template drops the latest reasoning then (Dialect.drops: DeepSeek thinking without
  tools, Qwen thinking without preserve_thinking, the last message not a user's), and sends the tokens the two share.
  a tool loop's first request ends there, so its prompt's point becomes the user turn's (kept through the loop's
  rounds); a prompt read whole stops at the mark too.
- a point is the sequence's **mark** (`oseq_mark_save`): DeepSeek's whole state, as 0.7.1's snapshot; Qwen's the
  part a later token changes - the n-gram conv history, each DeltaNet's state and conv history, each attention
  layer's raw keys' ring, the position and last tokens, ~118 MB at any position (its whole state is 2.9 GB at 190K).
  the attention rows and pooled keys below the position only grow, so a mark is the sequence's own while it holds the
  same tokens below it (no load, reset or rollback under it: serve drops the points past any of them).
- DeepSeek's decoder skip runs its last layers only for the tokens within reach of the prompt's end (254+ tokens):
  a state saved part-way through a longer prompt would lack them for a later prompt ending near it. so a prompt
  whose mark lies ahead reads to the mark with its end there (conv_prompt_end), then on to its own; a state saved
  part-way loads with its prompt's end at its position (hip_seqstate.c: the next prompt's end told again).
- a conversation set aside goes back to its prompt's point first, every family (0.7.1 did it for DeepSeek): what a
  client writes back in place of a decoded answer is no prefix of it. so a kept Qwen conversation holds its prompt,
  not its answer (slot_test: 11,999 of A's 12,000 + 32 now) - an answer's tokens less for a client that echoes it
  exactly, a hit at all for one that does not.

tests: tools/serve/turn_test.py (both families: the next turn, a retry, a mark, a tool loop's mark kept, each
answer the bits of the same prompt read whole; 0.7.4: 0 reused in every case, the same answers), test_chat's
next-turn property (20 shapes: the next render repeats the prompt but its last token - to the last user's text
when a tool loop's reasoning is dropped), test_api's GEN mark= (sent where the reasoning is dropped, not with tools,
a user's last message or thinking off), slot_test's kept point.

## 0.7.4: decode at depth - the small step's selection and scores (2026-11-14)

Decode had never been measured past 64K. The baseline (`low-power`, 64 greedy tokens after one prompt each; evo-A at
1M, Qwen UD-IQ3_XXS at 512K): DeepSeek 15.3 / 14.9 / 14.7 tok/s at 65K / 262K / 523K, Qwen 22.3 / 17.4 / 14.2 at 65K /
261K / 457K. DeepSeek's step is mostly its experts' reads, so depth cost it 4%; Qwen's indexer scores and picks every
block at every QSA layer, so 36%. At one token the indexer's kernels idled most of the GPU:

- the top k ran one workgroup a token (2.5 ms at 1M rows, ixbench IX_T=1). now `kernels/select.h`: select_core (the
  radix passes, the LDS gather, the coalesced output pass - 0.7.3's body, a key and an emit callable), and for a step
  of up to 16 tokens over at least 4 x 32 x k items, 32 chunks a token each taking its k highest (key, then the lower
  item) with their keys in item order, then one block's k highest of those. exact: an item of the whole's top k has
  fewer than k items ahead of it in the whole, so fewer in its chunk; the candidates in item order, so the output
  order the one block's. the chunks' scratch one per library (static `__device__`): a chunked selection's two kernels
  on one stream, never two at once (DeepSeek's selections in a layer's order; Qwen's pick on the side stream joined
  before the next layer). 1M rows: 2.53 -> 0.21 ms plain, 2.13 -> 0.36 masked; the picks' hashes the one block's
  (OSMOS_SELECT_ONE=1). candidate blocks (2,048 of a 1M-row token's 131K) stay one block: under the threshold.
- Qwen's pick on select_core (its 256-thread pick had no LDS gather and two scans a tile): the same blocks.
- dot4's 4-token tile at one token: 3/4 idle. a one-token tile, 256 rows a block (a thread's two groups rows g * 128
  + tp * 64 + tx * 4 where the 4-token tile has its 2 tokens), every element the same sum: 2.41 -> 0.78 ms at 1M.
  NT 2 for it (512 rows a block). a verify (5-6 tokens): an 8-token tile of 512 threads (the keys read once) measured
  1.0x two 4-token blocks - ALU-bound, removed; the second block's waves past n_tok skipping their sums: 5.16 -> 4.22.
- Qwen's scores at a small step (up to 8 tokens): ix_score_kernel's tile 16 tokens x 32 blocks, 16 of 256 threads at
  one token. ix_score_small_kernel: 64 blocks a block, a thread a (head, block) - each token's dot d ascending, a
  multiply then an add (-ffp-contract=off: the same rounding) - then a thread a (token, block) folding the heads in
  order: 0 bits differ (qxbench). with the pick: 2.86 -> 0.88 ms a token a layer at 511K.

End to end, the six streams' token hashes 0.7.3's; DeepSeek 15.3 / 15.4 / 15.9, Qwen 23.9 / 21.3 / 20.2. (DeepSeek's
523K faster than its 65K: the same order in both runs - a later point's expert cache warmer, the indexer no longer
growing with depth.)

## 0.7.3: the candidate layers score only their candidates (2026-11-13)

issue #47's trace read a 1M-token conversation on both engines: osmos even with maya to ~300K, then slower - at 535K
104 tok/s against maya's 163, the gap growing with the context. the indexer's work a token at position p: layers
2/8/14 (ratio 2) p/2 rows each, layer 20 p, and the candidate layers 24/28/32/36 p each - scored whole, then masked
to their 16,384 candidates (above: ops_topk reads a masked row's key as -inf, never its score). 6.5p rows a token, 4p
of them thrown away; maya scores the candidate layers' candidates alone (ds4_model.cu's `uses_cand` path: the
candidate list, cand_topk x cand_blk rows). at 1M: 6.5M rows a token against 2.6M.

here: ops_cand_list turns a token's bits into its kept blocks' ids (ascending, a block a token: popcounts' prefix),
and ops_index_score_rows is ops_index_score's kernel over them - one template, `GATHER`, a tile a token (TOK 1: a
token's rows its own), its 64 rows 8 kept blocks', each score written at its row. a (token, head, row)'s sums are the
plain tile's (d ascending, a multiply then an add, relu x w, the heads' 32-lane xor tree): every kept row's score the
bits the whole scoring gives it, the rest unwritten - ops_topk reads none of them - so the selection is the same, and
every bit after it. select_rows: a masked layer lists its chunk's tokens' blocks (from the bits as they are there,
after the decoder's compaction gathered them) and scores those.

tests: test_attn_gpu's `gathered` (a ratio-1 source of 40,000 rows, 7 tokens keeping a random 2,048 of their blocks,
their own last always; 32 and 24 heads): the list the bits' blocks; 114,667 kept scores the whole scoring's bits,
165,312 other rows untouched; ops_topk under the mask the same rows from either. test_cand_gpu (the forward's masks,
aligned past the compaction) passes. end to end: the plain 1M stream to 264K, its 65K and 262K windows (4,000 rows)
the old build's NLL and argmax bit for bit; the read 15.7 min against 18.3 (the gain the deeper the read: the
candidate layers 16x less scoring at 262K, 64x at 1M).

## 0.7.3: the indexer at depth - the top k, the block keys, the fused sums (2026-11-13)

after the candidate layers (above), a 1M read on the first fix still fell from ~300 tok/s to 68 at 896K: what was
left grows with the context - layers 2/8/14/20 score every row, and every index layer selects over them.
tools/bench/ixbench timed the kernels at 1M's shapes (128 tokens a call: FWD_SCORE_BYTES over a 1M row's 4 MB):

- **the top k's loads**: its counting and output passes gave a thread a run of ~1,000 of a token's scores, so a
  wave's lanes read 32 lines 4 KB apart - past the cache (4 MB a token, many in flight) superlinear: 15, 50, 376 ms
  at 256K, 512K, 1M rows. now one pass in index order, a tile of 1,024 items (item base + tid: coalesced), each item's
  higher and equal ones before it from its wave's ballots and the waves' prefix: taken when higher, or equal with
  fewer than `need` before it, into slot (higher before) + min(equal before, need) - the rows and their order the
  per-thread runs gave. 376 -> 28 ms at 1M. then its radix passes 2-4 over the first pass's bin, gathered into LDS
  (8,192 keys; past them the full scans): the same items counted, 28 -> 20 ms.
- **the candidate layers' top k** over their listed rows (ops_topk_rows: the rows ops_topk takes under the same
  blocks' bits - a masked row is -inf, never taken while the kept rows hold k): 17 -> 0.9 ms at 1M.
- **the block keys**: layer 20's candidate selection folded a block's 8 scores for its key in each of its passes;
  ops_cand_blocks_max folds them once (from -inf, fmaxf in row order - a +0 and a -0 met in the same order, though
  on gfx1151 the order measured not to matter) into p / 8 keys the selection reads. 16 -> 11 ms at 1M.
- **the fused sums**: q (ops_fp4_round, a power of two a 32) and the keys are FP4 values - 2 bits of mantissa each -
  so a product is exact, and fma(q, k, a) rounds as round(q k) + a does. ops_index_score_fp4 fuses them: the same
  bits; a (slot, row) whose products could leave the normal range (its smallest nonzero |q| x |k| under 2^-126, its
  largest at 2^127: tracked as the values are staged) summed the multiply-then-add way. at 4 tokens a tile (of 1, 2,
  4) 1.10-1.18x - not the 2x half the instructions promised: the kernel is held by its LDS reads (12 values a thread
  for 32 products), not its arithmetic. 8 x 8 and 16 x 4 values a thread spilled their accumulators: 15x slower.
- **not kept**: the scores on the WMMAs (each 32-block's dot an iu8 WMMA's exact integer, scaled, the sequential sum's
  bits where the blocks' scales are within 9 powers, a guard's fallback otherwise - bit-identical, mutation-tested)
  measured 3-6x slower as written: each 64-row tile re-staged and re-converted its queries. on branch ix2-073-wmma,
  for a redesign that converts q once and streams the keys.

each checked: test_attn_gpu (the fused sums against the plain kernel's bits, typical and with products past the
normal range - the guard off, the bits differ), test_select_gpu (the coalesced top k, the list's and the folded
keys' against the host's, ties everywhere; -0s among the zeros), and end to end: the plain 1M stream to 264K on
UD-IQ2_XXS, its 4,000 scored rows' NLL and argmax the old engine's bit for bit (15.0 min, from 18.3; with the int8
dots below 13.4). the 1M read (the recall stream, evo-A, budget auto, steps of 4,096): 89.5 min with these, from
141.5 on the first fix (UD-IQ2_XXS) - 322, 205, 164, 157, 136 tok/s at 128K, 512K, 768K, 896K, 992K; with the int8
dots below 67.7 min - 341, 266, 232, 218, 212 - its 84 scored rows the 89.5-minute run's byte for byte.

## 0.7.3: Qwen's QSA indexer at depth (2026-11-13)

Qwen's long reads slowed the same way (751 tok/s at 64K, 341 at 416K): its indexer (QSA: blocks of 4 positions, a
token's top 512, 4 heads x 128) scores every block a token sees - 128K at 512K, on each of its 12 QSA layers -
~0.18 ms a token a layer there (tools/bench/qxbench), the whole of the slowdown. ix_score_kernel gave each thread a
whole dot product, two LDS reads a product (~0.37 TFLOPS). now ix_score_blocked_kernel: a tile of 64 tokens x 64
blocks, 256 threads, a thread 4 tokens x 4 blocks x the 4 heads (64 sums in registers), d staged 16 at a time - 20
LDS reads for 64 products; each dot over d ascending, a multiply then an add, the heads folded in order (a head
past `heads` adds 0): ix_score_kernel's bits, kept as the reference (q4x_ix_score_naive, for tests and qxbench). and
the scores' scratch: its 4M-float floor gave 32-token pieces at 512K, the new tile half empty and a step's scores in
8 launches - room for 128 tokens' rows (67 MB at 512K, 134 at 1M): 31.6 -> 15.9 ms a 256-token step at 511K (32 /
64 / 128 / 256 tokens: 31.6, 17.6, 15.9, 15.6). together 44.2 -> 15.9 ms there, 0 of ~3.4M scores differing, the
picks the same; test_q4x_qsa_gpu (llama.cpp's tensors and the double's picks, exactly) ok. end to end, the 457K
recall stream: its 98 scored rows byte for byte the old kernel's; 12.3 min from 16.5 (751, 751, 649, 546, 512 tok/s
at 64K, 128K, 256K, 384K, 416K - from 751, 614, 478, 375, 341).

the blocked scores only from a step of 32 tokens: a decode or a verify step (1 .. 9 tokens) fills one 64-token tile
with 1 .. 9 - measured (qxbench QX_N) the plain kernel's 0.8x the time at 1 token, 0.9x at 16, then the blocked
1.4x at 32 and 2.1x at 64 (511K; the same at 64K and 256K). so q4x_ix_pick takes ix_score_kernel below 32 tokens a
piece, ix_score_blocked_kernel from 32 (kBlockedFrom) - the bits the same either way; the prompt's pieces (128
tokens at 512K) the blocked kernel's. found by a read of the decode path before release (decode at 512K would have
been ~8 ms a token slower: 12 layers x ~0.7 ms).
## 0.7.3: the indexer's scores on int8 dots (2026-11-13)

ops_index_score_fp4 (the fused kernel) is bound by its LDS reads: a thread reads 12 staged floats for 32 fmas, and
the fma itself bought only 1.04-1.18x; a larger thread block (8 x 8, 16 x 4) spills. at 1M it is ~3.6 ms of a ~7.4 ms
token. both its operands are FP4 under a power of two a 32: a value I 2^E, I an integer of -12 .. 12 - so a head's
32-value block dot is an integer (|sum| <= 32 x 144) times 2^(Eq + Ek), 8 v_dot4_i32_iu8 of 4 int8 codes a word.
ops_index_score_dot4 keeps the fused kernel's tile (4 tokens x 32 heads by 64 rows, 8 x 4 a thread) but stages the
codes (q's from its F32 values: E the block's largest |value|'s exponent - 3, each value checked I 2^E with |I| <= 12;
the keys' through two byte permutes, a table a sign) and a 2^E a (slot or row, block): a quarter of the LDS reads a
product, the 4 blocks' integers then added in F32 (an exact fma each). the heads' tree is laid in the thread: a thread
holds a token's heads j, j + 8, j + 16, j + 24 (j its lane's low 3 bits), so the tree's +16 and +8 are its own adds,
+4 +2 +1 lane shuffles - no [slot][row] sums in LDS, so q stays staged over 8 row tiles (512 rows) a block.

exactness: the plain kernel's sum (d ascending, F32) is exact when the blocks where both q and key hold a nonzero
code have Eq + Ek within 9 of each other (every partial sum under 2^24 of the smallest one's unit: 4 x 4608 x 2^9
< 2^24) and every E within +-55 (no product or sum leaves the normal range); then the block path is exact too, so the
same bits. a thread tests its slots' spreads plus its rows' against 9 (q's once, a tile's keys each tile); past it,
each element's own blocks; one outside (or a q block off the grid, a NaN scale even on an all-zero block) is summed
the plain way from global memory, counted into fallbacks. the guard is the dropped WMMA attempt's (ix2-073-wmma
2a83b4a), the bound the same. v_dot4_i32_iu8 is half rate on gfx1151 (3.46 T lane-ops/s against the fma's 6.96,
scratch rate.hip): the dots alone 40 ms at 1M, the kernel 66.8 - the rest the staging, the block sums, the guard and
the tree (the block sums' removed, as a hack: -3 ms; the keys' decode by permutes, the q spans hoisted: -6).

tests: test_attn_gpu's `dot4` against ops_index_score bit for bit, 13 tokens x ~3,006 rows, 32 and 24 heads: typical
data 0 fallbacks; q blocks 2^20 apart with zeroed q and key blocks (445,055 of 1,249,344 head sums fallen back, 32
heads), fp4's wild (q blocks 2^-120 / 2^60, keys 2^70: 773,451) and whole heads and keys scaled out of the normal
range (751,037) - every score the bits. mutations: the guard off, 30,346 of 39,042 scores differ (the spread case);
the E bounds +-126, 4,379 differ (the range case). ixbench (128 tokens, performance profile): 262K rows 41.2 -> 16.2
ms, 524K 81.9 -> 33.0, 1M 163.5 -> 66.8 (2.45x the fused, 2.70x the plain; 0 bits differ, 0 fallbacks). a block's
row tiles: 1 94 ms, 2 82, 4 71, 8 66, 16 66 at 1M. select_rows scores the unmasked index layers with it (head_dim
128; else the fused kernel); the candidate layers' gathered tiles (TOK 1) stay on ops_index_score_rows.

## the MXFP8 Engram pack (design, 2026-11-04)

the operator's: UD-IQ1_M's weights with unsloth's **MXFP8** Engram table in place of its IQ4_NL one - the table as the
checkpoint holds it (lossless), our pack. unsloth publishes the table apart (`engram/`, 202.8 GB against IQ4_NL's
110.6), stamped shard 1 of 1; `set_split.py <file> 5 5` restamps it as UD-IQ1_M's shard 5 of 5.
- **the type**: ggml type 43 in unsloth's GGUFs (`per_layer_token_embd.weight`, [256, 768,022,850]): a block of 32 -
  an E8M0 scale byte e (2^(e - 127)), then 32 E4M3 codes: 33 B. upstream llama.cpp's 43 is F8_E4M3 (a byte a value,
  no scales): read as MXFP8 its tensor needs a 32nd more bytes than the file gives it - into the next tensor or out
  of the file - so gguf.c refuses a tensor whose bytes overlap another's as well as one that leaves its file (maya's
  pack tells them apart by the same span). a tensor of fewer than 1,024 values could hide the difference in its
  alignment padding; the only MXFP8 tensor is the Engram table.
- **the decode**: `quant_dequant` (QTYPE_DECODE), each value e4m3 x 2^(e - 127) - exact in F32 (4 significant bits,
  the smallest 2^-136), so no order of operations changes a bit; the forward's Engram path is the type table's
  already (`gguf_bytes(type, head_dim)` a row: 264 B against IQ4_NL's 144).
- **the reads**: a row is still one random read (264 B, inside a 4 KB page) - the reads a step makes are the same
  count, the SSD's IOPS what bounds them (Engram's reads, above): the speed should hold; measured below.
- **the oracle**: gguf-py reads 43 as F8_E4M3, so `dequant_ref.py --mxfp8 <file>` walks the header itself and decodes
  with torch's float8_e4m3fn (the OCP MX spec's); test_quant_gpu checks every value bit for bit against it.
- **the pack**: a folder of shards 1-4 linked from UD-IQ1_M and the restamped table as shard 5 (nothing of the IQ4_NL
  pack moved or deleted). quality: the reference forward (`ref_gguf.py`, maya's pack of the new folder) over the
  MXFP8 table, our engine against it on both tables - what IQ4_NL costs, and where the pack lands.

measured (2026-11-04; ~/bench/mxfp8, ~/osmos-oracle/ref32-mxfp8):
- the decode: test_quant_gpu, 458,752 values of the real table (its start, a middle, its end) and 8,192 random
  blocks, bit for bit torch's; a bias of 128 for 127 caught (456,654 differ).
- speed, plain decode at 110 GiB (dbench, 512-token steps, 64K context, three questions): IQ4_NL 16.2 / 16.2 / 16.1,
  MXFP8 16.3 / 16.3 / 16.1 tok/s - the same (the reads are IOPS, not bytes). IQ4_NL's answers hash as before.
- KL against the reference forward (32 positions; test_model_gpu with OSMOS_TEST_UD / OSMOS_ORACLE_REF /
  OSMOS_ORACLE_MAYA; maya 1.1.52's logits on the same pack):

  | engine's table vs the reference's | ours mean / median | maya mean / median |
  | --- | --- | --- |
  | IQ4_NL vs IQ4_NL | 0.209 / 2.8e-3 | 0.216 / 2.6e-3 |
  | MXFP8 vs MXFP8 | 0.081 / 3.7e-4 | 0.016 / 5.4e-4 |
  | IQ4_NL vs MXFP8 | 0.208 / 4.8e-4 | 0.214 / 1.5e-3 |

  the means are one or two positions each (near ties: ours 1.25 and 0.84 at positions 15 and 21 on MXFP8; maya's
  5.9 and 0.49 on IQ4_NL), the medians the rest. the lane (decode's path) against the MXFP8 reference: 0.038 on the
  IQ4_NL table, 0.024 against IQ4_NL's own - what the 4-bit table costs at the logits, about 0.013. test_model_gpu's
  bar (our mean at or under maya's) fails on the MXFP8 pack, on those two positions.
- perplexity over 8,191 tokens of the bench's text (`bin/ppl`, steps of 512, budget 100): IQ4_NL **2.4579**, MXFP8
  **2.4591**; at 4,096 tokens 5.9324 and 5.9430. no difference the text can see: at 1-bit experts the Engram table's
  4 bits are not what limits the model.
- so: the MXFP8 pack is 92 GB more disk for the same speed and the same perplexity. a pack where the weights are
  larger (ISTA's IQ2_XXS, a Q2 / Q3 UD) may show what this one cannot.

## UD-IQ1_S, and the two packs (2026-11-04)

the operator's: UD-IQ1_S's weights on the same MXFP8 table, and both quants abliterated - two packs, one table on
disk. nothing new in the engine (IQ1_S was in the type table, the int8 path and the CPU lane already); a pack is data.
- **the layout**: `~/Models/ds1017/engram/` holds the table once (stamped 5 of 5: both quants' slot); each pack's
  shard 5 links to it. UD-IQ1_S's shards 1-4: 122.4 GB against UD-IQ1_M's 139.8 (12.5% smaller experts).
- **the profile**: UD-IQ1_S's own (`PICKS_OUT`, the same 16,000-token calibration text, MAX_CTX 16384: 16K tokens
  past dbench's default 4,096 context fail seq_prompt); the abliterated packs take their quant's (the patch is
  attention only).
- **abliterated**: huihui-ai's `patch-unsloth-DeepSeek-V4.1-Flash-1017.py` with its per-quant patch GGUF, shards 1-4
  rewritten (UD-IQ1_S: 18 `attn_output_b` tensors replaced; UD-IQ1_M's as before); gguf-py from maya's llama.cpp on
  PYTHONPATH (the script's own folder kept off the path: `python -s -P`).

measured (~/bench/mxfp8; 64K context, three questions, 256 tokens, fresh processes, interleaved):

| | UD-IQ1_M + MXFP8 | UD-IQ1_S + MXFP8 |
| --- | --- | --- |
| plain, 110 GiB (two rounds) | 16.2 / 16.2 / 16.2, 16.5 / 16.2 / 16.1 | 18.4 / 18.4 / 18.2, 18.5 / 18.4 / 18.4 |
| drafted (IQ2_XS DSpark), 103 GiB | 28.5 / 23.8 / 36.1, 27.9 / 23.8 / 36.6 | 35.6 / 27.0 / 47.4, 36.8 / 27.4 / 47.9 |
| drafted, 100 GiB | - | 33.8 / 25.5 / 46.2, 37.0 / 26.8 / 45.8 |
| abliterated (one round) | drafted 103: 28.0 / 23.5 / 35.6 | plain 18.5 / 18.4 / 18.5 |
| perplexity, 8,191 tokens (`bin/ppl`) | 2.4591 | 2.5006 (abliterated 2.5048) |

- the speed is the reads: on the third question plain, 615 experts streamed from the SSD against 3,452; drafted,
  2,036 against 6,174 (a round's verify picks more experts than one token does), verify time 4.7 s against 6.5 s.
  the drafter's acceptance is the model's (205 of 220 against 209 of 239), and a drafted answer hashes as its plain
  one.
- the cost: perplexity +1.7% (2.4591 to 2.5006). a mean over every token: where a lower-bit quant loses (a number,
  a line of code) it may not show; not yet measured against the reference forward (a maya pack of UD-IQ1_S and the
  oracle's ~12 min) nor on the agent bench.
- the drafters on UD-IQ1_S (100 GiB, drafted): maya's pack of DSpark (MXFP4 experts, 8.0 GB) 36.8 / 26.9 / 45.7
  tok/s, accepted 186/217, 144/173, 206/224; our IQ2_XS requant (4.7 GB) 37.0 / 26.8 / 45.8, 183/205, 140/171,
  205/220 - the accepted tokens within 3%, the speed the same.
- so: two packs, the operator's choice of speed or quality - UD-IQ1_S ~26% faster drafted, UD-IQ1_M the lower
  perplexity - over one 203 GB table.

## plain decode's work a token (design, 2026-11-04)

the operator's: plain decode as fast as it can be, a token's work at its least, on UD-IQ1_S and UD-IQ1_M - before the
drafter. on UD-IQ1_S the SSD is nearly out of it (615 experts streamed over three questions), so the GPU's own work is
the token.

**the trace** (rocprofv3 --kernel-trace, UD-IQ1_S + MXFP8, 110 GiB, the first question, 250 decode tokens; scratch
`ksum.py`): 55.5 ms a token, the GPU busy 51.2, 1,450 launches.

| what | ms a token | |
| --- | --- | --- |
| dense Q6_K (mm, type 14) | 22.3 | 4.39 GB at 197 GB/s |
| Q5_K (type 269) / Q8_0 | 5.7 / 2.4 | 1.13 / 0.49 GB, 198 / 204 GB/s |
| routed experts (q8 gate_up, group_tok) | 10.0 | ~1.9 GB (240 experts) |
| the F32 router (mv) | 2.1 | 0.31 GB at 148 GB/s |
| the guess (BF16 router copy, its top-k, its copy) | ~1.1 | |
| attention: scores / softmax / values | 1.16 / 0.15 / 0.62 | |
| hyper-connections (hc_dot, mix_pre_rms x2, post_dot, post) | ~2.4 | |
| the rest (norms, rope, kv_finish, x16, round, router top-k, gather_sum, swiglu) | ~2.5 | |
| launch gaps under 5 us | 3.0 | ~2.1 us before nearly every launch |
| gaps over 5 us | 1.3 | the bench's host argmax (0.37), missed experts (~0.5), the layer tables' copies |

the floor: ~8.5 GB a token at ~215 GB/s, ~39.5 ms (~25 tok/s). the dense matrices are at ~92% of it already; the
~16 ms past it is small kernels, their gaps, and a few kernels that leave the GPU idle. `engram_kv` (2 layers, 129 MB
Q6_K each, 583 us) is dense work like the rest.

**what each change is, and why it keeps the bits**:
1. **the guess an option** (measured: GREEDY=1, guess off, the answers' hashes the same): UD-IQ1_S 18.2-18.5 ->
   18.4-18.9 tok/s (+2.5%); UD-IQ1_M unsettled (its first round +2%, its second worse with the ISTA download on the
   SSD - its misses ~6x UD-IQ1_S's, the guess earns there). a `ForwardOptions` field, on by default; the bench and
   the server take it. which experts are read ahead changes no bit.
2. **decode's attention tiles**: a window-only layer's scores are 2 blocks of 64 heads x 64 keys (~30 us, 38 of 40
   CUs idle). every output is a sum over d ascending (scores) or keys ascending (values) whatever the tile, so a tile
   is free to change (test_attn_gpu: the bits). the cost: a block decodes its keys once for its heads - fewer heads a
   block is more decoding, cheap at 128 FP8 keys. aim ~1.9 -> ~0.6 ms.
3. **the router's top-k in one wave**: 6 passes of a 256-thread tree (~9 barriers each), ~9 us twice a layer. a wave
   of 32 lanes, 12 experts a lane, shuffles: the same picks (the larger key, ties to the lower id), the same weights'
   sum in pick order. aim ~0.7 -> ~0.2 ms.
4. **the mixes' Sinkhorn** (hc_mix_pre_rms, ~12 us however few its bytes: 20 serial iterations of a 4 x 4 matrix):
   one wave, the matrix in registers, the same operations in the same order. to measure before building.
5. **launches folded into their neighbours** (~2.1 us of gap and ~1-2 of tail each): the FFN's mix writes the shared
   expert's x16 and the routed experts' int8 input (the attention side's mix writes its x16 already); q's rope with
   kv_finish; the layer's end (gather_sum, hc_post) into the next layer's hc_dot (ops_hc_post_dot, which the
   attention side uses). ~5 a layer, ~0.8 ms. each a test that the fused output is the separate kernels' bits.
6. **the F32 router's matvec** at 148 GB/s where the dense matrices reach ~200: a shape for its 384 rows. ~0.5 ms.

**measured since** (2026-11-04):
- 1 built: `ForwardOptions.no_guess` (`--no-guess`, dbench `NO_GUESS=1`; no guess, no router copy made - ~160 MB of
  GPU memory). test_guess_gpu: at 40 GiB (experts streamed), on: 843 streamed, 389 guessed; off: 0 guessed, 0 reads
  begun; 32 steps' logits and tokens the same bytes. UD-IQ1_M's choice waits for a quiet SSD.
- 2 smaller than it looked (scratch `mbattn`: ops_sparse_attn at decode's shape, 1 token x 64 heads x 512, 128 FP8
  window keys + 512 FP4 rows, every shape the same output bytes): 64 x 64 keys 67.7 us a call (three kernels back to
  back), 64 x 32 keys and dims 62.6, 64 x 16 64.1; fewer heads a block slower (32: 85, 16: 135 - each block decodes
  its keys again), a 32-value stage slower (72), 8 x 4 or 4 x 8 a thread slower (108, 103). the blocks are not too
  few: each is a chain of 32 dependent stages (a load, a barrier, the sums). ~0.2 ms a token from a tile; the chain
  itself is a rewrite (to ~1 ms), later.
- the gaps: the host is ahead (the queue deep), so the ~2.1 us before a launch is the GPU's own, between dependent
  kernels - a graph of the step would not remove it. a launch removed is ~3.5 us (its gap, its ramp and tail); so 5
  first, as: q's rope with kv_finish; the softmax inside the values kernel; the FFN's mix writing the shared expert's
  x16 and the routed experts' int8 input; the router's picks written to mapped host memory (no copy kernel); the
  layer's end with the next one's hc_dot - ~7-8 launches a layer, ~1.2 ms. then 3, 4, 6, 2's rewrite.

- 5 built (four of its folds; the softmax inside values left - each values block would redo it): q's rope in
  ops_kv_finish (q, q_heads: test_fuse_gpu's queries the separate ops_rope's bits, seen failing first); the FFN's mix
  writes the shared expert's x16 when the step is one sub-batch (f->xf_x16); the routers write their picks into mapped,
  coherent host memory (r_ids, r_guess: no copy kernel; a probe's still through ridx); a layer's end writes the next
  layer's attention mixes' sums (ops_hc_post_dot) when one sub-batch, no probe, no Engram next and not the decoder's
  compaction (f->hcp_next). the bench's answers hash as before, the guess on and off (420 guessed either way); the x16
  and the next layer's sums each mutated (none written; the wrong layer's fn): the answers differ. traced as before:
  1,450 -> 1,255 launches a token, gaps under 5 us 3.01 -> 2.62 ms, the wall 55.48 -> 55.10 ms - ~2 us a launch
  removed, not 3.5 (the kernels that took the work run a little longer).

- 6 built: the F32 router's matvec and the BF16 matvecs (the guess's copy, the compressed layers') one token at 4
  chunks in flight a lane (mv.hip's tune; R 1-4, U 1-8 swept on 40 routers cold, the same bits each): F32 53.5 ->
  38.8 us, BF16 22.8 -> 19.5; traced, 2.09 -> 1.63 and 1.54 -> 1.38 ms a token.
- 3 tried, not kept: the router's top-k as one wave (32 lanes, 12 experts a lane: 15 us a call in decode, against
  9), then as 256 threads with each one's keys in registers and one barrier a round (11 us) - both the same picks and
  weights (test_router_gpu, kept: the old kernel as its reference, a flipped tie rule caught in the wave's step and in
  the waves' step). the barriers were not its time: the scores (expf, log1pf, sqrt) and the launch are.
- traced now (the guess on, as the first): the wall 55.48 -> 54.51 ms; plain decode, the guess off, 18.2-18.5 ->
  19.1-19.3 tok/s (the ISTA download on the SSD meanwhile), the answers' hashes as ever.

- 2, a tile (traced in decode this time - the scratch benchmark's fixed 640 keys were not decode's: a short
  context's layers attend a few hundred): scores' keys a block 64 / 32 / 16 / 8 / 4 at 64 heads 1.18 / 1.16 / 0.97 /
  0.88 / 1.03 ms a token, 8 heads a thread 1.78; values 0.32 whatever its dims; kept at 8 (kSmallKeys) - the bench's
  hash and test_attn_gpu as before; ~0.27 ms a token, more where a context selects more rows.
- hc_post_dot's fn rows staged in LDS by the whole block before its 25 threads' sums (the same sums, the same order:
  test_fuse_gpu, and a staged row one off caught): slower in decode, 1.14 -> 1.58 ms a token (an index divided a
  load), 1.28 row by row unrolled - the barrier and the LDS round trip cost more than the loads in flight saved. not
  kept.

together, revised: ~3.5 ms past the guess (~6%), UD-IQ1_S plain ~18.9 -> ~20 tok/s. the first estimate, ~4-5 ms of
~54 (~8-9%) past the guess: UD-IQ1_S plain ~18.9 -> ~20.5 tok/s, UD-IQ1_M in proportion. the
order: 1, 2, 3 (each small, each its own measure), then 5, 4, 6. a HIP graph of a step (most of the 3 ms of gaps) is
the larger lever and the larger change - the host decides a layer's experts between launches - and waits until these
are in. every change: the bench's answers hash as before, interleaved fresh runs on both packs.

## the quiet-box bench, and GSQ-RCO's new layout (2026-11-04)

every pack on the MXFP8 table, nothing else on the SSD (the morning's numbers ran beside a 250 GB download), two
interleaved rounds of the three questions, GREEDY=1 (the server's GPU pick; the bench's host argmax was ~0.4 ms a
token of its own); ~/bench/clean.

| | UD-IQ1_M | UD-IQ1_S | GSQ-RCO IQ2_XXS |
| --- | --- | --- | --- |
| plain, guess on | 16.6 / 16.6 / 16.4, 15.9 / 16.4 / 16.2 | - | 18.8 / 18.9 / 18.8, 18.1 / 18.5 / 18.8 |
| plain, guess off | 16.5 / 16.6 / 16.1, 16.5 / 16.8 / 16.6 | 18.8 / 19.2 / 19.2, 19.0 / 19.2 / 19.1 | 19.1 / 19.0 / 19.2, 18.9 / 18.9 / 19.2 |
| drafted, guess on | 28.3 / 24.2 / 35.9, 29.4 / 24.1 / 36.0 | - | 34.3 / 24.3 / 39.7, 35.0 / 24.6 / 40.7 |
| drafted, guess off | 28.9 / 23.7 / 36.4, 28.8 / 23.6 / 36.3 | 38.3 / 27.6 / 48.4, 38.1 / 27.5 / 48.2 | 34.9 / 24.0 / 40.3, 34.7 / 24.1 / 40.4 |
| perplexity, 8,191 tokens | 2.4591 | 2.5006 | 2.5461 (its IQ4_NL table 2.5489) |
| package power decoding, plain / drafted | - | 122 / 127 W (6.4 / 3.3 J a token) | 125 / 125 W (6.6 / 3.8 J) |

- the guess: a wash on UD-IQ1_M (plain 16.35 on against 16.5 off, drafted 29.65 / 29.62) and on GSQ-RCO, a loss on
  UD-IQ1_S - off for every pack (the pack's setting). the morning's power ran 133-138 W: fewer launches and no guess
  pass, ~125 W now.
- GSQ-RCO: its IQ2 experts at UD-IQ1_S's plain speed (2,873 streamed against 615 - the int8 IQ2 kernels' cheaper
  decode a byte); drafted below UD-IQ1_S (a verify streams 4,991). its perplexity the worst of the three, as unsloth's
  card measures it (higher KL, lower top-1; six benchmarks 83.68 against UD-IQ1_S 83.53, UD-IQ1_M 85.55): not a pack.
- ISTA's files since 2026-10-27 (llama.cpp's layout: five shards, the Engram file linked as shard 6) name neither
  DSpark's target layers nor the Engram's compressed vocabulary (nor embedding_length_out, unread) - both refused at
  load until now:
  - the target layers: the model's where its GGUF names them, else the drafter's dspark.json ("target_layers",
    DeepSeek's config's 37, 38, 39 - ours carries it, requant_dspark copies it); both named and unequal refused,
    neither refused; the Forward taps the drafter's (fwd_taps_on's at). test_dspark (parsed, four malformed lists
    refused), test_weights (UD without the key: loaded, none set), test_seqstate_gpu (a drafter naming 36, 38, 39
    against the model's: refused) - each failing before.
  - the compressed vocabulary: absent, the token map's greatest entry + 1 (unsloth's file: 99,092 either way - the
    map's 99,092 distinct entries; the two checks it feeds, a map entry's range and the multipliers' overflow bound,
    are the map's own). test_engram: UD without the key, every hashed row of 64 positions the oracle's, failing before.

## an overlay: abliteration without a second copy (design, 2026-11-04)

the operator's: the packs' abliterated forms opt-in, off by default, from huihui-ai's patches (unsloth/patch-UD-IQ1_M,
patch-UD-IQ1_S: 18 attn_output_b each, Q6_K and Q5_K, 0.6 GB) applied as the model loads - not 120-140 GB patched
copies beside the originals.
- **the shape**: `weights_create_with(&(WeightsOptions){model, engram, overlay}, err)`; weights_create its no-overlay
  form. an overlay is a GGUF of tensors; each must name one of the model's (refused: a name the model lacks, dims
  not the model's tensor's, a tensor no role reads) and stands in for it in every role - its type its own, taken if
  that role takes it (huihui's Q5_K for a Q6_K out_b: the matmul takes both). its metadata unread.
- **the files**: a tensor's bytes are found by its file index; the Weights now own the file list - the model's, then
  the overlay's (`n_files`, `paths`) - and the overlay's tensors are its copies with their index past the model's.
  the Forward opens `w->paths` (the CPU lane maps them), not the model's.
- **the identity**: forward_identity hashes `w->paths` (names and sizes): a sequence's state saved with an overlay
  refused without it, and the other way.
- **the proof**: the overlaid UD-IQ1_M decodes the bits of huihui's own patched files (UD-IQ1_M-abliterated: their
  script's output, on disk) - every logits row of a greedy decode; test_weights: the roles' tensors the overlay's,
  the refusals. then perplexity both packs, and a small fixed prompt set's refusals with and without.
- **the tools**: dbench / ppl `OVERLAY=file`, osmos-serve `--overlay file`.

## a second model: Qwen3.8-Flash-Next (qwen4exp) (design, 2026-11-04)

the operator's: unsloth's UD-IQ3_XXS of Qwen3.8-Flash-Next (83.6 GB with its n-gram table; >99% recovery by
unsloth's measure) in osmos and its installer. 125B (6B active) + 51B n-gram embedding + 4B MTP: the whole model in
GPU memory (~121 GB) with ~37 GB to spare - no expert streams; a token ~2-3 GB of weights.
- **references**: llama.cpp's own graph (src/models/qwen4exp.cpp, MIT; its build the reference forward for KL and a
  speed baseline on this box), Strata (github.com/Niko1221/Strata, MIT: src/split - its GDN, QSA, gated residual and
  MoE kernels and their parity tests). credited where code follows them.
- **the file** (`general.architecture` qwen4exp; 48 layers, D 2560, 4 streams, vocab 248,320):
  - layers l % 4 != 3 (36): Gated DeltaNet - attn_qkv [2560 -> 10240: q, k 16 groups x 128, v 48 heads x 128],
    ssm_conv1d [4 x 10240] (causal, its state the last 3 rows), ssm_alpha / ssm_beta [2560 -> 48], ssm_a, ssm_dt
    [48], attn_gate [2560 -> 6144], ssm_norm [128] (the output's gated norm a head), ssm_out [6144 -> 2560]; a
    sequence's state 48 x 128 x 128 F32 a layer (~113 MB for the 36).
  - layers l % 4 == 3 (12): Qwen Sparse Attention - attn_q [2560 -> 12288: 24 heads x 256, and their gates],
    attn_k / attn_v [2560 -> 512: 2 KV heads x 256], q / k norms, attn_output [6144 -> 2560]; an indexer (BF16
    q_proj [2560 -> 4 x 128], k_proj [-> 128], norms) choosing top-k 2048 tokens (compress ratio 4: blocks).
  - every layer: the gated residual (hc_{attn,ffn}_{norm,down,up,inject}: x normed a stream, gate =
    sigmoid(up(silu(down(x) / 4))), the block's input the streams' gated mean; after it, each stream += 2
    sigmoid(inject_s) x out); the MoE - router F32 [2560 -> 512] top 10, a shared expert gated by sigmoid
    (ffn_gate_inp_shexp), experts 640 wide (gate / up IQ3_XXS, IQ2_S, IQ4_XS; down IQ4_NL, Q2_0).
  - layer 1: the n-gram embedding (per_layer_token_embd IQ4_NL [160 x 320M], ple.* metadata: 3-grams, 8 heads,
    conv 4; ple_key / ple_value Q8_0) - Engram's cousin, its own hash.
  - the head: output_hc_{norm,down,up} (the streams mixed once more), output Q6_K.
- **the kernels**: three types new to the table, all in llama.cpp's ggml - Q2_0 (ggml 42: 64 values, an f16 scale,
  2-bit codes -1 .. 2), IQ3_XXS (a grid type, IQ2_XXS's sibling), IQ4_XS (IQ4_NL's values in K-superblocks); IQ4_NL
  onto the int8 expert path (45 of the 48 downs). new ops: the GDN's conv and delta rule (a token's recurrent update;
  a prompt's chunked form - the same bits either way, as every path here), QSA's block indexer, the gated residual.
- **the shape**: osmos's model layer is DeepSeek's (Geometry, LayerWeights, forward.h). the second family beside
  it, not inside it: its own geometry, roles and forward (src/q4x/, include/osmos/q4x/), the shared parts shared -
  gguf, the type table and every kernel, the resident set, the int8 experts, the server through an interface both
  forwards present (step, batch, greedy, logits, a sequence's state). one shape per concept: the server's interface
  the one place the two meet.
- **the order**: llama.cpp built (HIP) - its logits on fixed ids the reference, its tok/s the baseline; the three
  types (each against ggml's dequant, bit for bit); weights and geometry (every tensor in a role, refusals); the
  forward one block at a time against llama.cpp's intermediate tensors (llama-eval-callback); then decode speed,
  then prompts, then MTP.

### Qwen's forward, op by op (design, 2026-11-06)

from llama.cpp 68d20b8's src/models/qwen4exp.cpp (the reference: its names in quotes are its tensors' cb names, what
the dumps hold) and ggml's CPU ops. D = 2,560, hc = 4 streams, r = 320, eps = 1e-6. a token's residual is hc
streams of D (h[s][d]), the embedding copied into each ("hc_init").

- **the mixer** (twice a layer: before the token mixer, before the MoE; once at the end as the output norm):
  xn[s] = rms_norm(h[s]) * w_norm[s] (a norm a stream, eps; the weight per stream - the converter folded 1 + w);
  lo = silu(down . xn / hc) (down: [hc D] -> r); gate = up . lo (r -> [hc D]); mixed = mean over s of
  xn[s] * sigmoid(gate[s]) ("hc_mixed"); inject = (inject_w . xn) / hc ([hc D] -> hc; none at the end).
- **the combine**: h[s] += 2 sigmoid(inject[s]) * out (every stream the same block output, its own weight;
  "hc_combine").
- **a layer**: [PLE on its layer] -> mix(attn) -> DeltaNet or attention -> combine -> mix(ffn) -> MoE -> combine
  ("l_last"); after the last layer the end mixer's `mixed` ("result_norm") through output.weight ("result_output").
- **the Gated DeltaNet** (36 layers; 16 key heads, 48 value heads of 128): qkv = attn_qkv . x (10,240: q 16x128,
  k 16x128, v 48x128); z = attn_gate . x (6,144); beta = sigmoid(ssm_beta . x); g = softplus(ssm_alpha . x + dt) *
  ssm_a (ssm_a holds -exp(A_log): g <= 0). the conv: a depthwise causal conv of 4 taps over the last 3 tokens' qkv
  and this one (its history the state: 3 x 10,240), silu ("conv_output_silu"). q, k: an l2 norm a head (rms_norm
  with eps / 128, times 1 / sqrt(128)). the delta rule a value head h at a time, its key group **h % 16** (ggml's
  head broadcast, not h / 3): S *= exp(g); delta_j = (v_j - sum_i S[i][j] k_i) beta; S[i][j] += k_i delta_j;
  out_j = sum_i S[i][j] q_i / sqrt(128) - S 128 x 128 F32 a head, the recurrent state ("new_state"). then out =
  rms_norm(out) * ssm_norm * sigmoid(z) a head (sigmoid: Qwen3.8's difference from Qwen3.5's silu), ssm_out . out.
- **the sparse attention** (12 layers; 24 heads, 2 KV heads, 256 dims): attn_q gives a head's q then its gate,
  interleaved a head at a time (512 a head); q, k rms-normed a head (q_norm, k_norm); IMRoPE (rope_multi: sections
  11, 11, 10, 0 of the 64 rotated dims, base 1e7; text positions all four the same); attention at 1 / sqrt(256),
  GQA 12 heads a KV head; out * sigmoid(gate); attn_output. the selection (QSA): keys pooled in blocks of 4, the
  indexer (4 heads of 128: q_proj, k_proj, their norms) scores the pooled blocks, the top 2,048 tokens' blocks plus
  the incomplete tail attended, the rest masked - at 2,048 tokens or fewer every token is kept: dense. the first
  build is dense (and refuses a context past 2,048 until QSA is built and held to llama.cpp's selection).
- **the MoE**: logits = router . x (F32 512); softmax; the top 10 by probability; their weights / their sum
  (clamped at 6.1e-5); experts silu(gate) * up -> down (640 wide); plus the shared expert (the same shape) times
  sigmoid(ffn_gate_inp_shexp . x) ("ffn_out").
- **the n-gram table (PLE, layer 1, before its mixer)**: a token's 16 rows: n = 2, 3 (8 heads each) over the token
  and its 2 predecessors (none, or an EOS at or before one: the rest EOS; the token's own EOS cuts nothing);
  mixed = t0 m0 ^ t1 m1 [^ t2 m2] in uint64; row = mixed % rows[h] + offset[h]; the 16 rows of 160 (IQ4_NL)
  flattened to 2,560 ("ple_embd"). key = ple_key . e, value = ple_value . e; key and the residual each rms-normed a
  stream (ple_norm_key, ple_norm_query); a stream's gate = sigmoid(sgn(s) sqrt(max(|s|, 1e-6))), s = key[s] .
  query[s] / sqrt(D); gated[s] = value * gate[s]; a depthwise causal conv over gated (rms-normed a stream,
  ple_norm_conv) of 4 taps dilated by 3 (its history 9 tokens), silu; h += gated + conv.
- **a sequence's state**: a DeltaNet layer's S (48 x 128 x 128 F32, 3 MB) and conv history (3 x 10,240); the PLE
  layer's conv history (9 x 10,240); the attention layers' K and V; its last 2 tokens (the n-grams).

### the reference's tensors (2026-11-06)

oracle/qwen_dump.cpp: llama.cpp's own (68d20b8, HIP, all layers on the GPU) through its eval callback - the README's
first 256 tokens (prose, tables, code; the model's own tokenizer) one batch, each tensor of the spec's names written
as F32 with its shape (~/osmos-oracle/qwen-dump-256: 1,246 tensors, 5.7 GB, 19 s). a layer's two mixers share
their names: the second is <name>#1. llama.cpp's matmuls round the activations to 8 bits (q8_1) against a quantized
weight, so its tensors are near ours, not ours: a layer is held to them within a measured tolerance, the logits by
their KL divergence - never a bit-for-bit claim.

### the mixer, held to exact math (2026-11-06)

kernels/q4x.hip: the hyper-connections' norm, gated mean and combine (the down / up / inject through mv_strided).
test_q4x_mix_gpu on layer 0's real residual (hc_init) and weights: the norm 6.0e-8 of llama.cpp's (relative L2),
the inject 1.5e-6, the combine 2.8e-8 - where llama.cpp does not round. through the rank's two quantized matmuls it
does: so the gate and mixed input in double, from the exact weights, as well - osmos against that **1.1e-7 / 6.7e-8**,
llama.cpp **7.2e-3 / 1.1e-2**: its activations at 8 bits before each Q8_0 matmul, ~10^5 further from the math than
ours. the tests hold osmos to the exact sum (1e-5) wherever one is computed, and to llama.cpp within its own rounding
(1% a matmul, 2% two in a row) where not. (the operator's sense that osmos answers better: here a measure of it.)

### the Gated DeltaNet (2026-11-06)

kernels/q4x_ssm.hip: the conv (its history the sequence's), the gates, the delta rule - a block a value head, a
column of its 128 x 128 state a thread, in registers, a token at a time - and the gated norm. test_q4x_deltanet_gpu,
layer 0, each op from llama.cpp's own inputs (its weights F32, so no rounding of llama.cpp's between): conv 5.6e-8,
the decay 6.2e-7, beta 1.5e-7, the delta rule over 256 tokens 2.2e-7, the gated norm 6.5e-8 (relative L2); the
whole layer from its mixed input 1.0e-2 (llama.cpp's 8-bit activations into attn_qkv, attn_gate, ssm_out). the
state carried: 128 + 128 tokens the bits of 256. a mutant reading key group h / 3 (not h % 16) is 79% off.

### the attention, dense (2026-11-06)

kernels/q4x_attn.hip: q's and k's norm and rotation - IMRoPE on text (every section the token's position) is the
NeoX pairing over the first 64 dims, theta_i a running product as ggml's cache builds it - and the gated attention
over an F32 cache (a block a head and token, its keys' scores in LDS: 8,192 keys at most, half a block's 64 KB;
dense - the QSA selection keeps every token below its 2,048-token budget). GQA is h / 12 (llama.cpp's flash
attention), unlike the DeltaNet's h % 16. test_q4x_attn_gpu, layer 3: q and k 4.6e-7 / 5.3e-7 of llama.cpp's; the
attention 6.0e-7 of exact (double), llama.cpp 7.8e-4 of it (its F16 cache); the whole layer 1.0e-2; two halves
through the cache the bits of one run; a mutant grouping h % 2 96% off.

### the MoE (2026-11-06)

kernels/q4x_moe.hip: the routing (ggml's softmax, the top 10 - ties to the lower id - their weights over their sum,
clamped at f16's least normal), an entry a (token, expert) with its own copy of its token's input (mv_group_tok
writes the row it reads), silu(gate) up, and the weighted sum with the shared expert's (sigmoid-gated).
test_q4x_moe_gpu, layer 0: the router 7.3e-7, the routing weights 1.8e-6 of llama.cpp's - the same 10 experts in the
same order for all 256 tokens; the routed experts 1.3e-7 of exact (16 tokens, double from the exact weights),
llama.cpp 8.4e-3; the whole MoE 5.6e-3 of llama.cpp's. the decode's grouping by expert (an expert read once for
its tokens) is the speed work's: this is an entry a (token, expert), correct first.

### the n-gram table (2026-11-06)

src/q4x/ple.c: a token's rows hashed on the host (as llama.cpp does: ggml has no 64-bit integers or xor);
kernels/q4x_ple.hip: the rows decoded, the per-stream gate, the residual's add; q4x_conv takes a dilation (the
DeltaNet's 1, this layer's 3, its history 9 tokens). test_q4x_ple_gpu, layer 1, the dump's own tokens: the decoded
rows **bit for bit** llama.cpp's embedding (every token's 16 rows the same - the first two's missing predecessors
read as EOS); the gate 1.2e-4 and gated value 6.0e-4 (through Q8_0 key / value: llama.cpp's rounding); the dilated
conv 5.7e-8; the residual after it 6.8e-8; the conv's history carried, two halves the bits of one run; a mutant
taking the predecessors in the wrong order 132% off. the test's tensor upload reads 256 MB at a time (the table is
28.8 GB; a read takes ~2 GB at most).

### the whole forward (2026-11-06)

include/osmos/q4x/forward.h, src/q4x/hip_{forward,layers,step}.c: every weight resident (~78 GB, read through a
pinned 256 MB piece), a step's buffers, a sequence's state (36 DeltaNet states and conv histories, the n-gram conv
history, 12 F32 attention caches, its last tokens), the layers as the op tests hold them, the end mixer, the
logits. test_q4x_forward_gpu, the dump's 256 tokens: 128 + 128 and 255 + 1 the bits of one batch; free-running,
the residual drifts from llama.cpp's - 1.7e-2 after layer 0, 0.15-0.2 from layer 32 - the logits' KL mean 2.9e-2
(max 1.07), the greatest token the same for 93.4%. teacher-forced (each layer from llama.cpp's own residual): every
layer alone 0.5e-2 .. 2.7e-2 (worst layer 32), none an outlier - the DeltaNets, the attentions, the IQ4_XS and Q2_0
experts, the n-gram layer: no layer wrong, the drift two roundings compounding over 48 layers (and osmos's the one
near the exact sum, the op tests show). which is the better model is perplexity's to say: next.

### perplexity: osmos at llama.cpp's, and below (2026-11-06)

the text: the 16,000 ids of ~/bench/osmos-prompts/calib16k.txt (DeepSeek's perplexity text) decoded back by osmos's
own tokenizer (~/bench/calib16k-text.txt: Strata's docs, then license text) and tokenized by Qwen's own (qwen_dump).
one protocol both sides: one sequence, every next token scored by log-softmax in double (oracle/qwen_dump -ppl,
tools/bench/q4x_ppl). 2,048 tokens - llama.cpp's QSA keeps every token below its 2,048-token budget, so both
attentions dense:

| UD-IQ3_XXS, 2,047 tokens scored | perplexity | mean log-probability |
| --- | ---: | ---: |
| llama.cpp 68d20b8 (HIP) | 6.9478 | -1.938422 |
| **osmos** | **6.9471** | **-1.938324** |

at llama.cpp's, by a hair below (the weights' 3 bits the error that matters; osmos's arithmetic, ~10^5 nearer the
exact sum an op, shows only at the fourth digit here). the same number at steps of 256 and of 100: the batches'
split changes no bit. over 8,191 tokens llama.cpp is 2.7193 - with its sparse attention past 2,048: osmos's
comparison there waits for its QSA.

### serving it: tokenizer, template, dialect, family (2026-11-06)

what osmos-serve and osmos-api need beyond the forward, each held to its reference:

- **the tokenizer**: Qwen's `pre` is qwen35, one expression llama.cpp splits with its own code
  (unicode_regex_split_custom_qwen35); src/text/pretok_qwen.c is that code branch for branch, its classes the code
  point's own (not the regex path's collapsed ASCII). 242 cases against llama-tokenize over the model's vocabulary.
  two of its branches cannot show in ids on this vocabulary (no token crosses punctuation into a newline, or a
  newline into letters); the digit branch is redundant with the last (both take one code point).
- **the chat template**: the GGUF's own tokenizer.chat_template (Qwen's, unsloth's fixes) ported byte for byte as
  transformers renders it (jinja2 sandbox, trim and lstrip blocks, json.dumps for tojson, Python's str.strip for
  trim). its differences from DeepSeek's: tools a variable of their own; the effort a word (xhigh default, high read
  as xhigh, medium no line, low; anything else the template's refusal); every assistant turn's reasoning kept unless
  preserve_thinking is false; tool calls as `<tool_call><function=..><parameter=..>`, a string parameter raw and
  anything else its JSON. the parse is the template read backwards: a parameter's text is JSON where that parses to
  a non-string of a type its schema allows - a nullable string's null comes back null, a string "3" stays a string
  (the generator round-trips every assistant turn it renders, and found the nullable case).
- **the API's dialect**: tools/api/dialect.c, a family's reader, render, parse and stream markers, chosen by
  general.architecture. Qwen's template refuses tool arguments given as a JSON string, so the reader parses them
  into objects first (llama.cpp's server does the same); its parse trims, so its stream starts past whitespace.
- **the engine family**: every weight resident, so the server builds once (OsmosFacts.streams false: no budget
  search). a batch is run one sequence's consecutive tokens at a time, each run's logits at its own rows - every row
  kept, the bits of each sequence alone. a sequence saves and loads (its DeltaNet states, conv histories, caches
  below the position, a checksum). no rollback reach: a recurrent state cannot step back without snapshots, so a
  conversation that does not extend its last prompt is prompted again.

end to end on this box (performance, UD-IQ3_XXS, low effort): "What is 17 * 23?" - reasoning, then 391; a
get_weather call with {"city": "Paris", "days": 3}, the integer typed by its schema. 53 prompt tokens at 92 tok/s,
decode 14.8 tok/s - llama.cpp's 26.3 the mark for 0.5.0, whose work this is not yet.

### Qwen's speed (2026-11-06, performance)

the gate: qwen-forward merges at 40-60 tok/s decode. measured with tools/bench/q4x_bench (a 512-token prompt, then
128 greedy tokens; the decoded ids' FNV-1a printed, so a change that moves the answer shows):

| step | plain decode | drafted (MTP, 3 a round) | prompt 512 / 2,048 |
| --- | ---: | ---: | ---: |
| the first build | 15.2 | - | 105 |
| the router's picks a block's argmax (thread 0 scanned 512 ten times: 13 ms a token) | 24.5 | - | 106 |
| the expert types' matvec shapes (tools/bench/mvsweep) | 25.2 | - | 126 |
| the MTP head drafting (q4x_mtp_*), rollback rings | 25.2 | 38-40 | 126 |
| matmuls on mm (f16 WMMA), a prompt's experts a tile a read | 21.7 | 34 | 352 / 323 |
| mm's expert shapes (mmsweep), an input's f16 once, pairs one launch | 22.8 | 38.1 | 370 / 331 |
| the DeltaNet loop (norms out of it, two threads a column), 320-wide on mm | 22.3-22.9 | - | 424-472 / 404-413 |

- **the mm decision**: prompts are compute: the F32 matvec's decode-then-FMA ran 1.4-3 TFLOP/s. mm (DeepSeek's: f16
  activations and weights into WMMA, F32 sums) takes them to llama.cpp's (415 at 2,048). its cost: precision - the
  MoE 2.3e-4 from exact (F32: 1.3e-7; llama.cpp's q8_1: 8.4e-3) - and perplexity says it is none: 6.9365-6.9503
  across the shapes tried (F32 6.9471, llama.cpp 6.9478). the operator's rule kept: one kernel a matrix at every
  token count, so a token's bits are its own whatever its batch (the forward test's 128 + 128 and 255 + 1). a
  hybrid (mm for prompts, the matvec for decode) measured 24.6 / 37.6 / 355 and was declined for breaking that.
- **grouping a small step's experts** (each expert read once for the tokens that picked it) did not pay on the
  matvec: 4 consecutive tokens share a third of their experts, but an expert read for several tokens cost that
  back (61.8 ms a 4-token step ungrouped, 64.8-67.4 grouped). on mm it is a tile's work, and pays.
- **the drafts a round**: 1-5 measured over 192 tokens (34.4, 35.2, 35.0, 33.4, 32.6 tok/s on the matvec): 2-3, as
  llama.cpp's default 3. a step's extra token costs ~6-8 ms (its experts' reads), a draft ~3.8 ms (the head's
  output projection mostly).
- **next**: the attention (dense, a block a head and token: ~1 s of a 2,048-token prompt, quadratic - ~16 s at
  8,192; +7 ms a token decoding at 2,048) to a tiled kernel on the matrix cores; a prompt's experts read once for
  up to 128 tokens (DeepSeek's 8 tiles; now 16); the decode's f16 conversions folded into their producers.

### the cache in Q8_0, the native context (2026-11-06, performance)

the attention's cache in ggml's Q8_0 (a block of 32 values: an f16 scale, amax / 127, then each rounded to nearest):
~13 KB a token a sequence for its 12 layers and the MTP head's, 48 KB in F32 - the native 262,144 positions
(qwen4exp.context_length; OPS_Q4X_MAX_KEYS) 3.4 GB a conversation. k and v written by q4x_kv_put (a thread a block)
after their projection and rotation; fa_kernel loads a key as its scale times its int8, to f16 - the matrix cores'
own, so a token's bits stay its batch's. the state's format 2 (a format-1 state refused). YaRN past 262,144 (1M) is
0.5.1's: the GGUF names no rope scaling.
- **test_q4x_attn_gpu**: the cache's bytes ggml's quantize_row_q8_0's (a host copy), bit for bit; k and v 5.3e-3 /
  6.3e-3 of their F32 (a block's bound sqrt(32) / 254, 2.2e-2: all of it in one value); the attention 2.0e-4 of
  double on the cache's values, 5.6e-3 of double on F32's (llama.cpp's F16 cache 7.8e-4); the halves, one at a time
  and past 1,000 positions the bits of one run.
- **perplexity** (the same ids; llama.cpp on its Q8_0 cache: oracle/qwen_dump, QWEN_DUMP_KV=q8_0):

  | tokens | osmos F32 cache | osmos Q8_0 | llama.cpp F16 | llama.cpp Q8_0 |
  |---|---|---|---|---|
  | 2,048 | 6.94-6.95 | 6.9765 | 6.9478 | 6.9738 |
  | 8,192 | 2.7136 | **2.7075** | 2.7193 | 2.7110 |

  the Q8_0 cost at 2,048 llama.cpp's own (+0.04% of its Q8_0, +0.4% of its F16); at 8,192 below both. the operator
  took Q8_0 as the default for the context it buys.
- **speed**: plain decode 23.3 tok/s (the same), drafted 40.5 (41.1: ~1%, the puts' launches); prompt 2,048 663
  tok/s (649), 8,000 454 (417) and its decode 22.0 (21.9) - the cache's reads a quarter of F32's.

### QSA: the sparse attention past 2,048 keys (design, 2026-11-06)

why: the agent bench (4 x 8, ~99K prompt tokens) 638 s against DeepSeek's 440 - the steps shared (q4x_step) and
the drafts too (q4x_mtp_draft_all) moved the wall 733 -> 638 and then not at all: a prompt's pieces and the decode
rounds take turns (multi.c), so the prompts' speed is the wall's, and a dense attention's falls with the context -
2,048 tokens 651 tok/s, 8,000 454, 16,384 315. llama.cpp's QSA (src/models/qwen4exp.cpp, build_qsa_sel; its
cache's rules, llama-memory-hybrid-idx.cpp set_input_kpool, in order mode) caps a token's keys at the budget.

**the math** (one sequence; R = 4, compress_ratios; T = top_k / R = 512 blocks; 4 indexer heads x 128):
- **the keys' blocks**: block j positions R j .. R j + R - 1. its pooled key K_j = rope(rmsnorm(mean of its members'
  raw keys) x k_norm) at position R j (its first member) - the raw key index_k_proj(x), neither normed nor rotated;
  the mean the members summed in order, then x 1 / R (llama.cpp's slices).
- **a token's query**: q_h = rope(rmsnorm(index_q_proj(x)_h) x q_norm) at its position - the main attention's
  IMRoPE (the first rope_dim dims of 128), x the attention's input (the mixer's mixed, as q, k, v).
- **visible**: token p sees the blocks complete at or before it, nv = (p + 1) / R; its tail the n_tail = (p + 1) % R
  positions R nv .. p.
- **the score**: block j < nv: sum over heads in order of relu(q_h . K_j) / sqrt(128) (ggml_lightning_indexer).
- **the pick**: the top min(nv, T) blocks by score - ties to the lower block (ggml_top_k leaves them unordered:
  ours fixed); the attention over their positions and the tail. nv <= T: every block - the dense attention.

**osmos's shape**:
- **one attention, a key list**: a token's keys one flat list - its picked blocks' positions ascending, then the
  tail - in chunks of 128 merged in order (fa_kernel's chunks of the list, not of positions). every block picked
  (nv <= T, below 2,052 positions) the list is 0 .. p: today's chunks, today's bits. a token's chunks at most
  ceil((R T + R - 1) / 128) = 17: the scratch a step's tokens x 17, whatever the context.
- **the cache**: a QSA layer's pooled keys F32 [max_ctx / R][128] a sequence (~1.5 KB a token for the 12, the head's
  too); the raw keys a ring of the last R - 1 + Q4X_MAX_BACK positions (a rollback's partial block in it), the step's
  own from its buffer. a step pools the blocks it completes before any score (a token sees a block its step ends).
- **the kernels** (kernels/q4x_qsa.hip): the indexer's projections (q4x_mat: BF16, mv); its q norm and rope; the
  pooling; the scores - a token's against its visible blocks, tiled (tokens x blocks); the pick - a token's top T by
  a radix select on the scores' bits (non-negative: relu sums), ties to the lower block, the picked in block order;
  the attention reading the list.
- **the bits**: a score's dot products in one order, a pick by (score, block): a token's list its own, however
  batched - the halves, one at a time and shared steps the bits of one run, as now.
- **the state**: the pooled keys below the position's blocks and the ring - the format's 3.

**held to** (tests/gpu/test_q4x_qsa_gpu): llama.cpp's tensors at 3,000 tokens (qwen_dump: indexer_q, indexer_k, its
scores and picks): q and the pooled keys to F32's rounding of their F16 cache, the picks the same blocks but near
ties (named); a double reference of the pick from our own keys and queries - the same blocks exactly; the
attention against double over its picked keys; the halves, one at a time and shared steps the bits of one run past
2,052 positions; perplexity at 8,192 and 16,384 against llama.cpp's QSA (8,192: F16 2.7193, Q8_0 2.7110) - at or
below; mutants (a tie to the higher block, the tail off by one, a block's rope at its last member).

**the measure**: prompt tok/s at 2,048 / 8,000 / 16,384 / 65,536, decode at 8K and 64K, then the agent bench.

**measured** (2026-11-06, performance):
- **test_q4x_qsa_gpu** (layer 3, 3,000 tokens): the raw keys 1.9e-3 of llama.cpp's (its BF16 matmul), the query
  1.9e-3; the pooled keys from its raw keys 2.1e-4 (its F16 cache); the picks of all 949 tokens past the budget the
  double's blocks exactly and llama.cpp's exactly (no tie at the cut in this text; a zero query's every score tied:
  blocks 0 .. 511); the attention over them 1.9e-4 of double, 5.7e-3 of llama.cpp's (its F16 cache, our Q8_0); pieces
  of 1000 + 999 + 1 + 1000 and a token at a time the bits of one run; below the budget the dense bits. mutants: ties
  taken wholesale, the tail one short, a block rotated at its last member - each caught.
- **perplexity** (the same ids):

  | tokens | osmos dense | osmos QSA | llama.cpp QSA F16 | llama.cpp QSA Q8_0 |
  |---|---|---|---|---|
  | 2,048 | 6.9765 | 6.9765 (the same bits) | 6.9478 | 6.9738 |
  | 8,192 | 2.7075 | 2.7143 | 2.7193 | 2.7110 |
  | 16,384 | 2.2714 | 2.2732 | 2.2721 | 2.2675 |

  QSA's own cost +0.25% / +0.08% of our dense; llama.cpp's two caches 0.2% apart at 16,384 - the spread a
  forward's roundings make. at 16,384 above llama.cpp's (+0.05% of F16, +0.25% of Q8_0), dense too: not the picks'.
- **speed**: prompt 2,048 672 tok/s (651 dense), 8,000 588 (454), 16,384 567 (315), 65,536 500; plain decode at 8K
  21.8, 16K 21.6, 64K 19.6; at 512 23.2 (the same), drafted 39.5 (40.2: the indexer's launches in a draft step).

### 0.5.5: the prompt's GEMM - the operands shared, the order kept (2026-11-07, low-power)

why: Strata's fast set reads a 16K Qwen prompt ~40% faster at every length (attention is not it: QSA keeps ours 198
-> 295 us a token from 4K to 32K; the matmuls are ~830 of ~1,450 us a token). the matrix cores' own peak here
(wmma_rate, low-power): f16 45 TFLOP/s, iu8 48 TOPS - int8 no faster on RDNA 3.5, and with the q8 contract's per-32
scales after each block (on the same SIMD) at most ~29 before a single load (i8epi): not the way for the dense mm.
0.5.4's tries said the bound is each wave's own operands, none shared (tile's waves are the K split, the sums' order).
- **mm.h's gemm_kernel**: a block 64 rows x 256 tokens, 8 waves of 32 x 64; each slab (64 rows x 128 values) decoded
  into LDS once by the block, the next under this one's WMMAs (two slabs' LDS, a barrier a slab). the order kept:
  partition p (tile's wave p) its slabs p, p + 8, ... one WMMA chain a 16 x 16 tile from zero, the partitions in turn
  into a running sum (tile's part[0] + part[1] + ...) - the same bits at every count, a prompt's as decode's (mmbits:
  every bit of y at 1-2,048 tokens; test_mm_gpu; a mutation - the chain not reset a partition - caught).
- the matrices (Q6_K / Q8_0, Qwen's shapes, 2,048 tokens): 10240 x 2560 20.6 -> 27.0 TFLOP/s, 2560 x 6144 22.9 ->
  27.6, 6144 x 2560 20.7 -> 26.7, 12288 x 2560 20.9 -> 26.8, Q8_0 20.5 -> 28.7. a single slab's LDS 25.5; 64 x 128
  22.8; 32 x 256 22.4; 128 x 128 past the 64 KB LDS; 128 x 256 spills.
- Qwen (against a v0.5.4 build, two interleaved rounds, every hash the same): 16K 590 / 584 -> 637 / 623 tok/s
  (+7%), 4K 634 / 647 -> 703 / 745 (+13%), 2K 705 / 668 -> 776 / 735 (+10%), 512 +3%; decode unchanged (it is tile's).
- DeepSeek (UD-IQ1_M, dbench, greedy; two interleaved rounds): every stream 5ca48d476414fd50 (0.5.3's); 2K 259 / 251
  -> 263 / 258 tok/s (+2%), 8K 387 / 386 -> 391 / 387 (+0.6%) - its prompt the SSD's, its dense mm a small share.
- **a step past MM_MAX_TOKENS a layer's part at a time** (hip_step.c: the n-gram layer, the mixers, the DeltaNet or
  attention and the shared expert a sub-batch of 2,048 - b's token rows moved to it, its runs' parts at their
  positions and rings' cur - then the routed experts over the step whole): the same bits (test_q4x_forward_gpu: a
  step of 3,000, two sequences and one, against steps within 2,048; a ring's cur or a position one off caught). a
  16K prompt (profiled, one session) 2K -> 8K steps 25.89 -> 25.24 s: the experts' matmuls -0.97 s at ~160 tokens
  an expert, their activation +0.31 and moe_sum +0.19 (the experts' F32 rows out of the cache) - timed 2-3% (the
  box drifted 3% between rounds; the parked whole-step x16 not needed: each part's f16 its own).
- **the experts' activation straight into the down's f16** (q4x_swiglu_rows: q4x_swiglu then mm_x16_rows's bytes,
  test_q4x_moe_gpu): those kernels 1,946 -> 1,634 ms at 8K steps, 1,480 -> 1,388 at 2K; and the shared expert with
  the layer's part (b.x16 its mixer's): its conversions at 8K 143 -> 12 ms. what is left: gate and up's F32 (420 MB
  a layer at 8K) written then read.
- **gate + up in one kernel, swiglu's f16 its epilogue** (mm_group_swiglu: a block's gate tile kept in LDS, then its
  up tile, each tile_to's own sums - the down's output the same bits, test and a mutation): slower. 16K at 8K steps
  (profiled, back to back) gate + up + q4x_swiglu_rows 3.66 s -> 4.11 s with two tile copies inlined (IQ3_XXS at 8
  tiles 248 VGPRs, 36 B spilled, 5 waves), 5.70 s with one in a two-pass loop (222, none, 6): a block's latency
  doubled, half the blocks, and the up's epilogue (silu, the f16 put) wave 0's alone. not kept (the diff in the
  0.5.5 session's notes); the F32 round trip is cheaper than the block it saves.

### 0.5.6: the drafter, its floors, and the experts' small tiles - measured (2026-11-07, low-power)

- **DeepSeek's drafter, the next round during the verify**: not possible as DSpark is built - a round reads the
  token y (the trunk's own at the round's first position: the verify's) and the ring the verify's taps seed
  (drafter_seed), so the next round's inputs are the verify's outputs. dropped.
- **a drafted round's time** (UD-IQ1_M, a chat question, 33 rounds; the host's clock): the drafter 14.7 ms - its
  three blocks 8.7 (5 rows' small matvecs), the trunk's head 4.0 (543 MB of Q6_K by mv), its rows' confidences and
  markov steps ~2 (two host syncs a row) - against ~112 ms verifying: of a round's 127 ms the experts (the q8 lane)
  47.6 (5 tokens' ~25 distinct experts a layer, ~8 GB at ~172 GB/s), the dense mm 33.3 (a token's), the matvecs
  17.1, the rest 12.8, gaps 15.9 (the reads). the drafter's rows on the GPU would give ~1-1.5% of drafted decode.
- **the drafting floors and cap** (the three questions x 256, one round each, every hash the same): floor 0.1 cap 5
  (the shipped) 31.2 tok/s mean; floor 0.2 30.7, 0.3 30.3, 0.5 29.7; cap 4 30.2, 3 28.0, 2 24.8 - a longer round
  pays: an accepted draft saves a ~60 ms round against its ~8 ms of new experts. the shipped floors are the fastest
  as they were the least energy (0.3.x).
- **the register A path past one tile** (each tile's chain over the one A: the same bits), the experts at 32 / 64
  tokens each (64 a launch): the IQ4s +1-2%, IQ2_S -10% and IQ3_XXS -5% at 32 with every type on it - a wash.
  and 33-64 tokens on the 8-tile kernel (its last tiles empty: 4's spills 16 B a lane at 256 VGPRs) slower at
  every size (IQ2_S 669 -> 715 us at 64, Q2_0 873 -> 980). the 4-tile kernel stays; at these counts the experts do
  ~20 TFLOP/s of work (GB/s the wrong measure there).
- **the small tiles further** (the same bits each): the 2- and 4-tile launches' unroll at 2 or 4 (the shapes' 8)
  10-35% slower or level, the 4-tile spill still there at 2 and 4; each step's x loaded beside its WMMA (8 VGPRs live,
  not 64) within +-5% by type and count - the compiler hoists the loads together itself (the 4-tile kernels 256
  VGPRs, 16 B spilled either way). the small tiles at their structure's mark: past it is the GEMM's shape (operands
  shared across waves), which its 128-token tiles barely paid for in the dense (+11%).
- **Q6_K's slab read whole at a token** (the register path: a lane's 8 chunks of its row from 7 loads - ql in 4
  runs of 8 bytes, qh in 2, the half's 8 scales, d - against a set of loads a chunk; decode<kQ6_K>'s expression a
  value: the same bits, mmbits at 1-2,048): no faster - a token's dense reads Qwen 20.6 / 20.7 -> 20.7 / 20.7 ms,
  DeepSeek 33.1 / 33.0 -> 33.0 / 33.0. the loads' count is not the bound: the memory merges a wave's narrow ones
  into its lines, and what is left is the chain's round trips.
- **the drafter's rows chained on the GPU** (row 0's confidence alone, one sync - a round cut there skips the head;
  then every row's E[prev] gathered by a device index - ops_embed from the last row's argmax - its confidence and
  markov step queued, one read back, the cut on the host; ~10 syncs a round to 2): the same drafts and streams
  (279 / 282 / 262 drafted, the three hashes), 32.7 / 25.4 / 34.9 -> 32.7 / 25.5 / 35.1 tok/s over two rounds a
  build (UD-IQ1_M, floor 0.1 cap 5) - +0.2%, the noise. the syncs were tens of microseconds each against a ~70 ms
  round; the ~1-1.5% above was wrong. not kept (the rows past a cut computed for nothing, and a negative id's guard
  in ops_embed only it needs).

### 0.5.6: doing less - copies from the context, and conversations kept (2026-11-07)

the work a token or a turn need not do at all, measured on the operator's rig sessions (~/Projects/rig-dump: 3,802
sessions, ~80K assistant turns - DeepSeek V4 / V4.1-Flash 1,498 conversations, Qwen3.8-Flash-Next 615, GLM 1,352;
each piece tokenized by its family's GGUF tokenizer) and on maya's logs of the same use. the scripts and logs: the
0.5.6 session's scratchpad (lookup/: extract.py, sim.py, sim_runs.py, sim_cost.py, vwidth.cpp).

- **drafts copied from the context** (prompt lookup: the last tokens matched at their latest earlier place in the
  conversation - users, replies, tool args and results, not earlier turns' reasoning, which the templates drop - the
  tokens after it drafted; the verify keeps the agreeing prefix and one more). of DeepSeek's 23.3M output tokens,
  38% fall in copies 1+ long, 21% in copies 9+ (past DSpark's block of 5), 15% 16+, 10% 32+ (Qwen 35 / 19 / 13 /
  8%); by kind, tool args 60-68% copied, replies 19-31%, reasoning (65% of the output) 11-22%. GLM and the rest the
  same within points: the workload's, not a model's. alone, 1.3-1.6 tokens a forward - below the drafters we have.
- **a verify's width priced** (vwidth: a 4,096-token prompt, the state saved and loaded each step, 24 trials a width
  interleaved, real text; low-power): Qwen 38.1 ms at 1, x1.71 at 5, 2.15 at 8, 3.03 at 16, 4.98 at 32; DeepSeek
  57.3 ms, x1.71, 2.17, 3.46, 5.65 - each row ~5-7 ms on both (not near free on Qwen: the guess was wrong). lookup
  drafting only where the text before matches for L tokens, K drafted, priced by these, every other token at the
  drafter's measured rate (MTP 1.68x, DSpark 2.05x), and the drafter assumed no better on copies than elsewhere (it
  likely is: so a ceiling): Qwen 0.950 of the time at best (L 8, K 8: 17% of tokens by lookup), DeepSeek 0.965 (L 24,
  K 16). 3-5% at most, and Qwen's rollback reaches 8 (Q4X_MAX_BACK: a longer draft needs more snapshots). not now.
- **conversations kept** (maya #356's store, here since 0.2: OSMOS_SLOT_KEEP, off by default). maya's logs of the
  same use: 4,705 conversations taken back - 172 a new conversation from a shared opening (~5.9K tokens: rig's system
  prompt and tools), 4,533 a conversation set aside and resumed (735 of 8-32K tokens, 2,079 of 32-128K, 1,719 past
  128K, ~190K their mean), each then ~1-2K new tokens read. the sessions' own first prompts: 1,217 of DeepSeek's
  1,498 repeat an earlier one whole (runs again), the rest share little - the system prompt is the shared part. with
  slots off, a conversation back after its lane went to another reads from token 0 (75K tokens: minutes on
  DeepSeek, ~2 on Qwen). the agent bench never saw it (4 agents on 4 lanes: every turn continued in place).
- **a state's bytes** (seq_save's): DeepSeek ~1.7 KB a token (6.9 MB at 4,096); Qwen ~118 MB fixed (the recurrent
  layers' states) and ~14.6 KB a token (119.6 MB at 100, 177.9 at 4,096: its attention layers' Q8_0 KV) - 2.9 GB at
  190K. 4 in RAM (OSMOS_SLOT_CAP) would hold ~12 GB of Qwen's: past the 8 GiB the operator keeps free. so the store
  caps RAM by bytes too (SlotsOptions.ram_bytes: MemAvailable after the build less 8 GiB; one past it alone straight
  to the folder), a state handed to the store, not copied (slots_put owns it), and a set-aside first makes RAM's room
  for its save (slots_room: the least recently used to the folder until it fits, refused past ram_bytes alone).
  test_slots (each mutated: caught; ASan + UBSan clean). kept by default (OSMOS_SLOT_KEEP=0: not). the room is
  read once, when the store is made: a server started with under 8 GiB to spare keeps nothing all its run (seen with
  a download's buffers beside DeepSeek: 6.68 GiB available, room 0 - fail closed, the rule kept); read again at each
  set-aside it would follow the box, a later step if it matters.
- **slot_test on both families** (tools/serve/slot_test.py): Qwen's prompt files overlap (p8192.txt is
  calib16k.txt's first 8,192 tokens), so B continued A - the test now refuses texts that share a start, and Qwen
  takes `--b-file` (DESIGN.md tokenized by its tokenizer: ~/bench/qwen-prompts/other8192.txt); the kept and restart
  steps under the store's default cap (0.05 GiB fitted DeepSeek's ~12 MB states, not Qwen's ~250 MB) - the cap the
  evict step's, sized to the states it wrote. both pass: Qwen every check (a 12K-token turn taken back 2.8 s
  against 19.5 from token 0), DeepSeek every check (3.5 s against 30.5).

### 0.5.6: the CPU, the box's layout, and the int8 lane on the dense - measured (2026-11-08, performance)

- **the CPU lane was broken since 0.3.0** (the pool's units read O_DIRECT, their fds the direct twins; fwd_cpu_parts
  matched the buffered ones, walked past the files and read a pointer no map holds: a segfault at the first CPU
  expert). test_lane_gpu skipped (it wanted ~/models/ds1017): ported to test_model.h (UD-IQ1_M; OSMOS_TEST_UD), it
  failed first, then (the fd either twin, bounded, refused where none) passed: 963 of 1,646 streamed picks on the
  CPU at the tight budget, the GPU's fingerprint; IQ2_XXS 1,028 of 1,773, likewise. the lane pinned
  (cpu_lane_create's cores, from the thread's attributes; dbench CPU_CORES): test_cpu_lane - pinned 4 + 4 the one
  thread's bits, a core no machine has refused.
- **the CPU lane for misses does not pay here** (IQ2_XXS plain, the streams the same in every run): off 14.2 / 14.1 /
  13.4 tok/s, 110.7 W, 8.18 J a token; 12 threads unpinned 12.5 / 12.0 / 11.0, 121.1 W, 10.28 J; pinned 2 + 2 12.0 /
  12.1 / 10.8, 3 + 3 12.1 / 12.1 / 10.9, 4 + 4 11.9 / 11.6 / 10.5. it takes every miss (8,620) and the reads' waits go
  to 0 - but a miss is still the SSD's read (the file's pages, the 8 GiB rule leaving little page cache), then
  computed slower than the GPU.
- **the CPU's bandwidth by core set** (ccdbw: AVX-512 reads of 4 GiB, threads pinned): 1 core 41.9 GB/s, 2 on one CCD
  60.9, 4-8 on one 56-58; **2 + 2 across the CCDs 116.6** (3 + 3 .. 8 + 8 113-115): a CCD's link full at two cores,
  the two links the CPU's whole (the operator's hunch, measured).
- **the shared expert on the CPU** (an idea measured, not built): on the GPU 181.7 us a layer (median), on the critical
  path in 97% of layers (2.5 us of idle after it: the routed launch was waiting) - ~6.8 ms of a ~75 ms token, a 9%
  ceiling. the routed window it must fit: 340 us a plain step's layer, 1,986 a drafted verify's. the CPU lane on a
  real Q8_0 layer (37.6 MB, cycled over its 27 layers): 371 us at 2 + 2, 353 at 16 threads (bandwidth-bound) for a
  token; 1,092 / 706 / 442 us at 4 / 8 / 16 threads for 6 (compute-bound). **with the GPU decoding beside it**: 750-874
  us (43-50 GB/s), and the GPU 13.0 / 12.9 / 12.1 tok/s against 14.2 / 14.1 / 13.4 - one memory. plain would lose,
  drafted gain ~1-2%: not built.
- **a token's time** (IQ2_XXS plain, 128 decode steps traced): 75.9 ms - the dense matmuls 29.8 (39%), the routed
  experts' lane 13.5 (18%), the GPU idle on reads 13.4 (18%), grouped matmuls 6.3, launches' gaps 3.1, the rest 9.9.
  the SSD in it: 937 MB/s averaged, 128 KB requests, ~9 in flight - its reads come in bursts at the drive's rate
  (~10 MB a miss, ~1.5 ms), not short of queue depth: ~120 MB a token is ~18 ms of the drive's (Gen4 x4: the Gen5
  Micron 4600 at 7.1 GB/s). the guess on IQ2_XXS (its misses 5x IQ1's): 14.3 / 14.2 / 13.4 against 14.1 / 14.1 /
  13.2, 59% of the misses guessed - the first quant it pays on (its pack's setting). the guess 2 layers ahead too
  (l + 1 .. l + d's routers on l's input, each its top 6, layer l + d's wanted d - 1 visits on; an experiment): off
  14.2 / 14.1 / 13.3, ahead 1 14.3 / 14.1 / 13.4 (5,041 of 8,520 guessed, 6,650 reads begun, the guessed waits 3.19
  s), ahead 2 14.3 / 14.3 / 13.4 (5,037, 6,626, 3.15 s) - no read more, no hit more: the deeper guesses' reads not
  begun, most likely refused room (the pool's room() evicts only what is wanted later than the read). not kept;
  0.5.7: counters a depth (begun, refused, hit), then a region of the budget kept for the guesses' reads if the
  refusals are it.
- **the int8 lane on the dense Q8_0 matrices** (lanemm: WMMA's mm_run against q8_group_tok, each matrix cycled over
  its 27 layers): attn_q_b 212.0 -> 203.6 us (210 / 219 GB/s), attn_output_b 206.0 -> 204.3, attn_q_a 43.2 -> 40.7,
  attn_kv 21.6 -> 16.5, ffn_gate_shexp 69.8 -> 67.5 - under 1% of a token: the big ones at the memory's ceiling
  either way. not worth int8 inputs on attention (and the prompt / decode split widened): not built, and Q8_0's lane
  support not kept.
- **the NPU** (XDNA 2: /dev/accel0, amdxdna and XRT 2.21 present; xrt-smi refused - locked memory 8 MiB, XRT's
  buffers 64 MiB): no job for it on the critical path (the drafter sequential); a predictor of the misses its fit,
  after a table's is measured (0.5.7).

### 0.5.6: conversations kept in pieces (2026-11-07)

the quiet box's DeepSeek slot test: `RAM for them 0.06 GiB (8.06 available, 8 kept free)` - the build fills the GPU's
share (the TTM limit), the system keeps what is past it, and above the operator's 8 GiB that is 0-5 GiB by the moment
(4.99 in one run, 0.06 in the next). a set-aside saved into a buffer of the state's size and a take-back read the whole
file into one, so a long DeepSeek conversation (~320 MB at 190K tokens) was not kept where RAM was short - the
feature gone where it is wanted. the choices: carve slots from the GPU's budget (decode slower always), let the
buffer dip under the 8 GiB (the rule broken), or move the state in pieces - the last.
- **a state's bytes in pieces** (osmos/model/state_io.h): a save gives them to a sink, a load takes them from a
  source, a piece at most STATE_CHUNK. 4 MiB, measured: the smallest the SSD takes at its rate (2 GB written in each
  size and fsync'd - 1 MiB 1.98 GB/s, 4 2.42, 16 2.40, 64 2.28; read 7.0 / 7.1 / 7.0 / 6.5). each family's save and
  load move their parts through one bounce of that size, the checksum over the bytes as they pass; the load reads it
  last, so a damaged state's rows are already on the GPU - refused, the sequence reset (a fresh one's rows rewritten
  before read: never part one conversation and another). oseq_save / oseq_load: the same over one buffer (one path).
- **the store**: slots_put_stream writes straight from a save to the slot's file (a temporary name, fsync, renamed,
  its .meta after); slots_take_stream gives a take's load the folder's file or RAM's buffer in pieces (one take path).
  a set-aside: RAM where slots_room holds it (the fast path), else streamed - its RAM a bounce, never the state.
  OSMOS_SLOT_RAM_GB lowers the room (0: every conversation streamed - the tests' way to drive it end to end).
- tests first: both families' engine tests - streamed pieces within STATE_CHUNK, the buffer's bytes, loaded from
  pieces the same bits, a byte flipped mid-stream refused (the sequence empty), a sink failing part way false; Qwen's
  at 8,000 tokens (234.8 MB, 147 pieces: its cache parts past 4 MiB - at 100 tokens every part was under 3 MB and a
  mutant sending parts whole passed; the long one caught it). DeepSeek's parts pass 4 MiB only near 60K tokens (a
  part a layer's compressed rows, ~280 bytes a row): its pieces' bound not driven by a test (the same split by whole
  rows; its short states' bytes, damage and next token are). test_slots: streamed with RAM's room 0 and taken back
  in pieces (sizes 7 .. STATE_CHUNK), a save failing part way leaving no file, no folder not kept, the hand-over
  still the buffer itself (a byte changed after the put comes back); mutated (a failed put's .tmp, a take's files
  left): caught; ASan + UBSan clean.

### 0.5.6: UD-IQ2_XXS's types - Q2_K and IQ3_XXS on every expert path (2026-11-07)

unsloth's UD-IQ2_XXS (295.3 GiB in its six files: experts 161.5 - gate / up IQ2_S 20.3, IQ2_XXS 16.3, IQ1_S 8.2 each;
down IQ3_XXS 24.2, IQ2_S 20.3, Q2_K 16.9, IQ2_XS 7.3, IQ2_XXS 3.3 - attention 5.0 Q8_0 / Q6_K; its Engram 125.9 GiB
Q5_K, shard 6 alone, not read: the MXFP8 table as 6 of 6, a reflink restamped) read from its headers before a byte
of it was fetched (an HTTP range a shard): Q2_K was in no path, IQ3_XXS in Qwen's (decode, mv, mm) and not the lanes.
- **the table** first (qtype.h: Q2_K a row on every path, IQ3_XXS's QTYPE_IQ): test_qtype_gpu failed on each missing
  path (10), then passed.
- **Q2_K's decode** ((d sc) q - (dmin m), 16 groups of 16): bit for bit gguf-py's on its real blocks and random
  ones, F32 and F16 (a block's two halves swapped: caught). dequant_ref.py `--random TYPE` (a type with no tensor at
  hand: random blocks alone) for the first; then UD-IQ2_XXS's own (~/osmos-oracle/dequant-iq2xxs).
- **the matvecs and the matmul**: dispatch; Q2_K's shapes Q2_0's (not measured - a matmul shape its sum order: fixed
  before a pack ships, not after).
- **the lane's int8 experts, GPU and CPU**: IQ3_XXS as IQ2_XXS (its d (0.5 + s) / 2 as the contract's 2 (2s + 1)
  eighths); Q2_K the contract's first minimum - a half (d sc) its dot less (dmin m) x's sum, lane_q8_part_min the
  one order both sides take. test_q8_gpu's replay (from gguf-py's layout, not from q8.h) bit for bit, the int8 inputs'
  error against F32 3.4-3.7e-3 as every type's (a scale wrong would be ~1); test_cpu_q8 at every shape, the tails
  too; test_cpu_q8_gpu and test_cpu_expert_gpu the GPU's bits - random experts first (any bytes a block, sane f16
  scales), the model's after. mutated (the doubled scale, the minimum, its sign, the shift): each caught.
- **found on its tensors**: IQ2_XS's f16 decode (iq2_h) +0 for 256 of 3.67 M values where gguf-py has -0 - a block
  whose f16 scale is -0 (unsloth's IQ2_XXS has some, UD-IQ1_M's ranges none), the product and the f16 rounding fused
  into one v_fma_mixlo_f16 (a * b + 0). grid_h's empty asm first: right, and prompts ~0.9% slower (UD-IQ1_M, an
  8,192-token prompt: 373 / 371 against 376 / 375 tok/s). then no barrier: the grid's values positive, a value's sign
  is db's xor the pattern's - |db| grid rounded (fused or not, never -0: the same bits), the sign one xor with db's
  folded into the mask: bit for bit gguf-py's on both models' blocks, and prompts 377 / 377 against 372 / 371 (the
  same streams; +~1% over the four HEAD runs). a matmul's bits move only where a dot is exactly zero - UD-IQ1_M's
  streams did not. (grid_h - IQ2_S, IQ3_XXS - keeps its barrier: the same trick may pay there, not tried.)
- **the CPU lane** (opt-in, off): built out too - this quant's misses may make it pay where IQ1_M's did not.
- **first run** (dbench, low-power, cold, UD-IQ1_M's picks, budget sized 104.86 GiB): it loads, its answers sane
  (five languages' greetings in their scripts, a typed CSV parser), plain 12.7 tok/s over 64 tokens with 3.3 s of
  its ~5 waiting on 1,663 reads - a floor, not a number.

### 0.5.12: a token's joules, measured first (2026-11-09, low-power)

The release's aim: fewer joules a token, from less work (the drafter held fixed: our 4.7 GB IQ2_XS is within 1.5% of
maya's 8 GB MXFP4 DSpark in accepted tokens). Measured before anything was changed; the notes and scripts:
~/bench/h2h-0511/MEASURE-0512.md, the 0.5.11 session's scratchpad m512/.

**Memory traffic by kernel.** rocprofv3's GCEA_RDRAM_SIZE_REQ / GCEA_WDRAM_SIZE_REQ, calibrated on a kernel reading
1 GiB once (2^25 counts: 32 bytes a count; FETCH_SIZE is KiB). A UD-IQ1_M plain decode token: 10.10 GB requested,
1,183 dispatches - the dense matmuls 6.97 GB against 6.89 GB of their weights (read exactly once a token), the experts'
lane 2.91 GB against 2.07 GB of the routed experts' weights (from the routing trace and each layer's sizes). drafted,
a round (~4 tokens): 19.8 GB - the dense weights once for the round's tokens (7.08 GB), the experts 9.9 GB, the
drafter 2.34 GB: ~5 GB a token. so the dense part has no re-read to take away.

**The experts' excess, and why it is not DRAM.** standalone (tools/bench/q8bench.hip, 19 experts a launch) the lane's
kernels read their weights' bytes (+0-10%) from GPU memory, +45-70% from host memory registered as osmos registers it
(fine-grained: the L2 keeps none of it, each wave its lines again) - the same experts, the same speed. registered
coarse-grained (hipExtHostRegisterCoarseGrained) the excess goes, and a refilled slot then reads stale: 200 of 200
reads after a CPU or an O_DIRECT refill with the GPU busy, 0 with a stream acquire before the reader
(hipStreamWaitValue32: the command processor's system-scope acquire; a shader's own fence cannot drop L2 lines on
gfx11). built with that acquire (each refill acquired past once; tested, mutation-checked): the plain token 10.10 ->
9.34 GB, bits the same - and nothing that counts moved: UD-IQ1_M 4.34 -> 4.32 J/token, tok/s the same; UD-IQ2_XXS
+0.5% plain, +1.5% drafted, J -0.3%. GCEA counts the GPU's requests into the data fabric: the 32 MB Infinity Cache
past it served the re-reads. reverted (a coherence hazard for ~1%); the counters measure traffic into the fabric, not
DRAM's bytes.

**The SSD's waits.** UD-IQ2_XXS drafted waits 14.0 of 31.4 s (44%), plain 11.9 of 56.6 (21%); a layer usually waits
on one read at a time, ~8.6 MB in ~1.6 ms (~5.4 GB/s): near the device's own speed for one read. drafted waits on
8,016 reads for the 768 answer tokens plain gets with 6,311: a verify reads every draft's experts. attributed (each
read to the earliest batch position wanting it, and that position's fate): 26% of the reads, 3.35 s, served only
drafts then rejected; and 1,385 of the 6,312 needed misses (2.22 s) were of experts such a read had evicted. so built:
a verify's expert read only for rolled-back tokens stale in the pool at once (pool_demote, a RollStep of the step's
tokens, seq_rollback demoting; tests and bits the twins'). the A/B, two rounds: drafted 4.5% slower, 3.5% more
J/token, 9% more reads waited. the measurement counted the reads' cost and not their worth: a rejected draft's experts
are the next round's (the verify's own token in its place, and the drafts after, route much as it did) - kept, they
are hit a moment later. reverted: the cache already does the right thing with them.

**The drafting floors on UD-IQ2_XXS** (0.3.x swept them on UD-IQ1_M): floor 0.0 / 0.05 / 0.1 / 0.2 / 0.3 -> 31.8 /
32.5 / 31.5 / 31.7 / 32.0 s, 2.93-2.97 J/token; DRAFT_MAX 4 / 3 -> 32.3 / 34.0 s. flat to 0.2 (fewer drafts read less
and keep fewer), worse capped. no change.

**Qwen's n-gram table on the SSD (`--stream-ngram`, the user's ask, 2026-11-09).** per_layer_token_embd is 28.8 GB of
IQ4_NL in UD-IQ3_XXS and in UD-Q4_K_XL alike - a third of the smaller pack's GPU memory, and what keeps the larger's
(77.0 GB of experts, 5.5 of the rest) from fitting with it. a token reads 16 of its rows (ple_heads: (ngram 3 - 1) x 8
heads), 90 bytes each, at one layer (ple_layer 1): DeepSeek's Engram's shape, so its readers (rowread: 64 workers'
buffered preads) do it. stream_ngram (Q4xOptions; OsmosOptions, osmos-serve, osmos.json) leaves the table out of the
upload; at a step's embed, once its row ids are hashed (b.pin_rows), the readers begin its rows into a pinned stage
(ple_issue - waiting first for the last step's copy out of it, ple_copied: the MTP seed's race, avoided); at the n-gram
layer they are waited for, copied in whole at sub-batch 0 into ple_sbuf (per-token: each sub-batch's view of it moves
with the rest) and gathered by q4x_rows over a fixed 0.. index - the held table's kernel, the same bytes. tests:
test_q4x_ngram_gpu (the same 3,000-token prompt - past MM_MAX_TOKENS - and 8 decode steps held and streamed: every
step's logits the same bits; 86.33 GiB of GPU memory against 59.37, the table 26.82; mutants - no copy into the GPU,
the table uploaded anyway - each fail it), tests/api (stream_ngram passed on as --stream-ngram; a string refused).
measured (UD-IQ3_XXS, low-power, two rounds; "cold": the GGUF's pages evicted first, posix_fadvise DONTNEED): prompts
the same within their noise (2K 748 held, 768 / 731 warm / cold; 16K 677, 699 / 695); decode 26.45 held against 26.19 /
26.31, after a 2K prompt 26.42 against 25.77 / 25.87, at 16K 24.87 against 24.46 / 24.57, MTP-drafted 45.23 against
44.45 (one run 43.8) / 45.23 - 0.5-2.5%: decode's token is known only at the step before's end, so its 16 reads start at
its own embed with one layer to hide behind. off by default for UD-IQ3_XXS; the UD-Q4_K_XL pack's default.

**`--fill` (the user's name, 2026-11-09).** FIT_RAM_FREE stays the default - 8 GiB, a box's editor, browser, language
servers and agent harness beside the model - and becomes the user's to set: fit_room takes the RAM to keep free,
ForwardOptions / OsmosOptions carry fill (fill_set: a zeroed options struct still the default), osmos-serve --fill
GiB (0 or more, finite; anything else refused by name before the model opens) sets it for the sizing and the saved
conversations' room, osmos.json's fill_gib passes it. past what can be kept free, fit_sized's floor (the dense weights,
every expert streamed) with a NOTE. not a fast mode: what stays in memory moves, never a bit. tests: test_fit
(fit_room by the amount kept: the default's, 0, 4 GiB, past the RAM, UINT64_MAX), test_fit_gpu (the dense build's
room 91.34 / 99.37 / 0.00 GiB at the default / 0 / 1000), tests/api (fill_gib 2.5 and 0 passed on as written; -1, a
string, a bool, null refused for their value; osmos-serve's -1, x, 4GiB, empty, nan, inf refused), tools/serve/
fill_test.py on UD-IQ1_M (the default 103.75-103.78 GiB, --fill 4 107.94-108.42, --fill 1000 the 8.0 GiB floor with its
NOTE; the fill not passed to the engine: failed). test_fit_gpu's sizing window failed once and passed on the rerun
(the memory's ~0.93 GiB steps against the window: a flake older than this).

### DFlash2: a block drafter for Qwen (2026-11-09)

incoai's Qwen3.8-Flash-Next-DFlash2 (Apache-2.0; z-lab/dflash's DFlash2DraftModel): 5 layers of width 2,560, 32 / 8
heads of 128, a sliding window of 2,048 both ways (not causal), a grouped dynamic convolution (2 taps, groups of 16)
before and after its attention and its MLP. Its features are the target's own: the hc streams' mean of layers 5, 15,
25, 35 and 45's output (Q4xOptions' taps), a token's 12,800 values through fc and a norm into each layer's keys and
values. A round is one block: the anchor (the last accepted token) and 7 mask tokens, Qwen's embedding and output
head borrowed, then a candidate selector (each place's top 16 by the head, rescored by a rank-256 pairwise term with
the token before it) picks a greedy path - 7 drafts from one drafter pass, where MTP runs a head step a draft.

**Offline, first (tools/convert/dflash2_gguf.py; the scratchpad's dflash/sim.py, torch on the GPU).** On osmos's own
greedy trajectory of a chat prompt (P 43, 321 tokens): 4.31 tokens a round at block 8 (4.88 over the first 128),
MTP's measured 3.39; on the calibration text 2.85 against MTP's 3.12. The layer taps one earlier (the layers'
inputs): worse - the outputs are the features. The Q8_0 GGUF (0.64 GB) the same acceptance as the BF16 weights.

**On the GPU (src/q4x/hip_dflash.c, kernels/q4x_dflash.hip).** feed: the sequence's next context positions from its
last step's taps - fc, the hidden norm, each layer's k (normed a head, rotate-half rope) and v into the sequence's
rings (the window's rows, position p at p % rows; F32, 80 MB a sequence). draft: the block through the layers (the
convolutions' dynamic kernels from their own projection, the attention over the context fed within the window and the
block's own), the output norm, Qwen's head at the 7 places after the anchor (the whole vocabulary: MTP's shortlist an
A/B for later), top-16, the selector. The context is what was accepted: a rollback past it lowers it, a load starts
it at the loaded position (the rings are not saved: its drafts weaker for a while, no bit of the answer moved). Against
the torch reference on the same taps (~/osmos-oracle/dflash2-chat, the sim's dump): 511 of 511 drafts the same, the
block's final hidden within 1.0e-3 (mm's f16); 4.30 tokens a round, the reference's (test_q4x_dflash_gpu; its six
kernels against host references in test_q4x_dflash_ops_gpu, conv and the selector bit-exact).

**Behind the engine.** A Qwen pack's drafter is whichever GGUF it names: general.architecture dflash2 is DFlash2, else
the MTP head - oseq_seed is q4x_dflash_seed (the positions a step ran, the server's prompt pieces and a verify's kept
tokens), oseq_draft q4x_dflash_draft with the engine's floors. A draft's confidence is the head's probability of the
selector's pick at its place: q4x_top's greatest probability times exp of the pick's logit less the greatest's (both
among the top-k), within 2.4e-3 of the reference's softmax. oseq_draft_all runs the sequences' blocks one after
another (a block a drafter pass; one pass for several sequences' blocks is later work). test_mtp_q4x_gpu now runs
each drafter it finds: greedy decode drafted the server's way is plain greedy's tokens with either; on the dump's
text at the floors (0.1, 0.1), 96 tokens in 37 rounds with the MTP head (57% of 104 drafts accepted, 2.57 a round)
and 31 with DFlash2 (78% of 82, 3.06 a round). The floors were swept for the MTP head; on the chat trajectory they keep
284 of DFlash2's 511 drafts - its A/B (tok/s and J a token, low-power) sweeps them again.

**Measured: the MTP head stays the default (2026-11-09, low-power).** q4x_bench drafted with either (its drafter
argument's architecture), 256 tokens decoded each, two rounds, the order reversed in the second, tools/power.py;
every run of a prompt the same tokens. A chat prompt (43 tokens): plain 26.7 tok/s 2.79 J a token, MTP 45.4 / 1.57
(3.41 a round), DFlash2 at the engine's floors 54.9 / 1.29 (3.76 a round), DFlash2 with none 48.7 / 1.46 (4.13 a
round: more drafts kept, more rejected ones verified). The calibration text (512): plain 26.6 / 2.91, MTP 44.0 /
1.73, DFlash2 39.4 / 1.97, none 31.9 / 2.45. The head's shortlist (MTP's first 65,536 ids) for DFlash2: chat 53.1 /
1.34 against the whole vocabulary's 54.3 / 1.29 (3.51 a round against 3.76: picks past the shortlist lost), prose
40.5 / 1.92 against 39.4 / 1.97 - a wash, not taken. Then real agent work (tools/bench/rig_replay.py: 16 points of
the operator's rig sessions run on Qwen3.8, an assistant turn's context of 1.1K-7.7K tokens - its conversation, tool
calls and results - in Qwen's own chat template): MTP 45.8 tok/s 1.67 J a token, DFlash2 41.7 / 1.83, the two rounds
within 0.1 tok/s; DFlash2 ahead on 3 of the 16. On an agent's turns the MTP head drafts as much or more a round
(2.5-4.4) and its round costs less (its slowest 84-88 ms, DFlash2's 95-109: the whole output head read and the
window's attention a round). So DFlash2 ships as a pack's option and the MTP head stays Qwen's default. The points
are the earlier turns of long sessions (most run to 60-100K tokens; a bench's prompt time bounded). Later work, if
DFlash2 is taken up again: several sequences' blocks in one drafter pass, the floors swept for it.

**A race it found.** The rollback test (two tokens past each round, rolled back) came out different bits run to run.
The drafter was not the cause: the target's own steps of 9 to 16 tokens were. q4x_moe.hip's tiles_kernel read each
scan's total from the last expert's place with no barrier before that expert's thread made its scan exclusive; read
after, the totals came up short and the cleanup cleared the last expert's slots and entries - expert 511's tokens got
stale output. Found by bisection: two plain passes alike, two junk passes not; 8-token steps alike, 9 to 16 not; a
layer's rows hashed (one token's row, a DeltaNet layer's MoE); the MoE's parts snapshot without a sync (the routed
experts, then their tables, then gidx); a counter in the kernel (the totals wrong 11-13 times a pass of 9-token
steps). A kernel test of the tables alone never raced in 12,000 launches (the forward's timing needed), so the test is
the forward's: the 256 tokens as steps of 9, each one's rows the one batch's (3 of 3 failed without the barrier).


### 0.6.0: the experts' prompt matmuls, measured first (2026-11-09, low-power)

**The matrix cores (a microbenchmark, chains of independent WMMAs, every CU busy):** f16 48.6-50.1 TOPS, iu8 50.3-50.9,
iu4 100.9-101.2. iu8 no faster than f16 here, so int8 activations as two iu4 passes buy no rate.

**Where a Q4_K expert matmul's prompt step goes** (group_kernel, 32 x 16 x 2, 160 experts, cold weights): 13-15
TFLOP/s; its decode replaced by the raw bytes 12-28% faster, its weights not read at all 34-38% - and then still only
20-24 TFLOP/s against the cores' ~50 (the dense gemm 27-29). The kernel's shape, not the decode or the rate, was the
bound: a wave's 16 rows a slab, an x fragment a WMMA, the 16-way sum. So the order: the matmul first, integer WMMA after.

**The restructure, bits kept.** Two ways that keep tile's sums (a partition's slabs in turn, its 16-value steps; the
partitions in w's order): gemm_kernel's blocks for a group (group_gemm_kernel, 64 x 128: +13% Q4_K, +42% Q5_1, +16%
IQ4_NL, +60% Q2_0 at 128 tokens; worse below - Q4_K's 16 partitions of 32-value slabs leave a block 8 WMMAs a barrier),
and 2 row tiles a wave (tile_rm: an x fragment two WMMAs; Q4_K +22 / +42 / +17% at 24 / 37 / 64 tokens, Q5_1 +6 /
+28 / +8%, IQ4_XS +6-9%, IQ4_NL and Q2_0 level). The decode fully unrolled (tile's partial unroll and its x double
buffer cost RM 2 13-16%: registers). IQ3_XXS's 128 x 8 shape: 70 KB of LDS at RM 2, so not. mm.hip's GroupPlan takes
each where measured; test_mm_gpu holds mm_group to mm_run's bits at 24 / 37 / 64 / 100 / 128 tokens for every expert
shape it reads (a reversed partition sum caught). The model: UD-Q4_K_XL's 512-token prompt 507 -> 566 tok/s,
UD-IQ3_XXS's 2K 780-795 -> 802-804 (its gate / up IQ3_XXS's, untouched), the ids hashes the same.

**Int8 activations for the experts, simulated first (2026-11-09).** Before an iu8 kernel: the experts' f16 inputs
rounded to int8 a 32-value group (max |x| / 127) and back - every batch size, as a kernel would - on UD-Q4_K_XL. The
perplexity scatters with any numeric change (8K: f16 2.7434; int8 gate / up 2.7308, int8 down 2.7288, int8 all
2.7219; f16 with Q5_1's shape another, a pure order of sums, 2.7193) - too coarse. Per token (q4x_ppl's
Q4X_PPL_DUMP: a token's log-probability and greatest id, 8,191 tokens), each against f16: the order of sums alone
|dlp| mean 0.0549, p99 0.625, the greatest token another at 2.83%; int8 gate / up 0.0545, 0.636, 2.78%; int8 all
0.0572, 0.628, 2.98%. The model's divergence from any perturbation dominates: int8 on the gate / up indistinguishable
from a reordering, on the down too a hint over it (+5%). So the iu8 kernel goes to the gate / up first, the down kept
f16. (The distance from f16, not from BF16: none here to hold it to.)

### 0.6.2: the membrane a module of its own (design, 2026-11-10)

**Why.** the experts' cache (0.5.8) is the part of osmos that carries to any streamed MoE, and it lives inside
DeepSeek's Forward: two pools, their reads and host slots, the holds, the clock, promotion, the warm start, the
guess's wants and score - fields of Forward and code in hip_ffn.c, hip_held.c, hip_guess.c, hip_forward.c, read by
hip_lane.c and hip_cpu_lane.c. Qwen can use none of it. this change moves it behind one interface, DeepSeek its first
caller, **no behaviour changed**: the same pins, wants, releases and waits in the same order.

**What is the membrane's, and what stays the model's.**
- the membrane's: the units (a layer's experts, unit = layer x per_layer + expert), where each is (the membrane's
  pool, the stream's, its file), the visit clock (a layer comes round n_layers visits on), a visit's holds and their
  end (released, or passed for a prompt's step), promotion (the copy injected: the GPU's, queued on its stream),
  the warm start, a want a visit ahead (a decode's guess into the membrane, marked for the score; a prompt's read
  ahead into the stream), the waits and their counters.
- the model's: which units a step picks and which it names ahead (its router, its guess: ahead_union stays the
  caller's), the kernels that read the pointers, the budget (choose, fit), the files' O_DIRECT twins and the host
  slots (the Slots injected, as the pool's). the CPU lane stays DeepSeek's: it begins a unit's read without waiting
  (membrane_begin) and asks whether one is in memory.
- found on the way: Forward.rix is -1 for every expert since 0.5.8 (units(): the budget's experts became the warm
  start), so every `rix >= 0` branch - resident_dev for an expert in hip_ffn.c, hip_lane.c, hip_guess.c,
  hip_cpu_lane.c - is dead. deleted with the move (a pure deletion).

**The interface** (include/osmos/mem/membrane.h; src/mem/membrane.c - no HIP in it: Slots and the copy are the
caller's, so it runs in a CPU test on real files and real readers):
- `membrane_create(MembraneOptions)`: units, n_layers, per_layer, the two rooms and their Slots, read_align, readers,
  the warm list, the copy. constructed whole; refused with why.
- `membrane_warm`: the warm list read in and released the other way round (the first step's, as fwd_warm).
- `membrane_visit(layer, passing)`: the finished reads handed in; a new layer ends the last one's holds and moves the
  clock (the same layer again - a sub-batch - only drains). passing: a prompt's step.
- `membrane_score(unit)`, `membrane_guess(unit)`, `membrane_ahead(unit)`: a pick scored against the last visit's
  guess; a decode's guessed unit wanted in the membrane at the next visit; a prompt's named unit wanted in the stream.
- `membrane_hold(unit)`: held for the visit - promoted, or pinned where it is, or its read begun (into the stream when
  passing, else the membrane); a full pool waited on while reads are under way, refused loudly when none is.
- `membrane_ready(unit, dev)` / `membrane_wait(unit, dev)`: its pointers if in memory now; or waited for (the lane
  launches the ready ones first).
- `membrane_begin(unit)`, `membrane_settle()`, `membrane_in_memory(unit)`: the CPU lane's.
- `membrane_end()`: the step's end or its failure - every hold ended.
- `membrane_stats`: waits and their time (guessed or not), streamed picks, guessed, the guess's reads.
the order a caller keeps (fwd_moe's today): visit, score each pick, guess, hold each distinct unit, ahead.

**The tests first.**
- `test_membrane` (CPU; temp files, malloc Slots, a memcpy copy; fails on the stub's create): a held unit's bytes its
  file's; a decode's units still in memory a round on with no wait; a prompt's step passing through - its misses in
  the stream, the membrane's units all still there; promotion - the copy made, the unit kept when later prompts flush
  the stream; the guess - read begun a visit ahead, scored a hit, an unguessed pick a miss; the warm start - in
  memory with no hold, the first named the last to go; more held in a visit than the room - refused with why, the
  next visit sound; the refusals; a random walk of visits and holds - every pointer's bytes right.
- unchanged and still green: test_pool, test_reads, test_membrane_gpu, test_guess_gpu, test_warm_gpu, test_lane_gpu,
  test_cpu_lane_gpu, test_forward_gpu, test_engine_gpu.
- the oracle for "no behaviour changed": dbench on UD-IQ1_M (512-token steps, 128 new, q1 / a 2K prompt / q2, plain
  and DSpark-drafted, the guess on) before and after - every ids hash held; the counters reported against 0.6.1's own
  run-to-run spread (two runs: which reads have ended when a pick is scored is the SSD's timing).

**Built and measured** (2026-11-10, performance, the box quiet). test_membrane failed on the stub's create, passes
on the module. the forward moved: hip_held.c gone, hold / promote / the warm start / the clock / the counters out of
hip_ffn.c, hip_forward.c, hip_guess.c, hip_cpu_lane.c (Forward 21 fields fewer), the dead rix branches deleted. one
thing not a pure move: a promotion's hold in the membrane's pool is recorded before its copy, so a copy that fails
leaves it to membrane_end (it was dropped unrecorded: a hold never released - the failure path only). and what
0.6.1 had beside that leak: the failed copy's unit stays PINNED in the membrane's pool (pool_place pins before the
bytes are written; a release leaves it pinned), so a later step that picked it would have read memory never
written - reachable where the copy's launch fails and the GPU still answers (conv_failed's restart keeps the forward).
closed here (the operator's choice: the pool's fix, not a membrane refused for good): pool_drop - an unheld pinned
unit back to cold, its memory spare (test_pool's drop, failed first on a stub) - and the membrane refuses every call
from the failed copy until membrane_end, which ends the holds and drops the unit; the forward's fail_held is past the
GPU (hipDeviceSynchronize: the copies queued before the failed one write that memory) before it calls it. the unit
is then promoted again from the stream's copy or read from its file (test_membrane: a copy that fails, twice, then
works; it failed first on a visit that went through).
- GPU tests green on it: test_membrane_gpu, test_guess_gpu, test_warm_gpu, test_lane_gpu, test_cpu_lane_gpu,
  test_pool_gpu, test_engine_gpu, test_drafter_gpu, test_seqstate_gpu; the 27 CPU tests.
- the oracle (0.6.1 twice, then this):

  | | 0.6.1 run 1 | 0.6.1 run 2 | the module |
  | --- | ---: | ---: | ---: |
  | hashes, q1 / 2K / q2, plain and drafted | d7b31752 3489efd3 6b10ecda | the same | the same |
  | plain: the guess's reads (after each answer) | 1394 / 2361 / 3276 | 1394 / 2361 / 3276 | 1394 / 2361 / 3276 |
  | drafted: the guess's reads | 2086 / 3788 / 5102 | 2086 / 3796 / 5108 | 2086 / 3796 / 5108 |
  | plain: reads waited for, in all | 2190 | 2177 | 2194 |
  | drafted: reads waited for, in all | 2803 | 2782 | 2794 |
  | plain: streamed picks, in all | 2167 | 2145 | 2185 |
  | plain tok/s | 17.5 / 16.3 / 17.4 | 16.6 / 16.4 / 17.4 | 17.6 / 16.4 / 17.4 |
  | drafted tok/s | 32.0 / 19.3 / 29.2 | 32.8 / 19.4 / 29.3 | 32.4 / 19.4 / 29.2 |

  with pool_drop in (two more runs): every hash the same; the guess's reads 1394 / 2361 / 3277 and 1394 / 2369 / 3286
  plain, 2087 / 3797 / 5109 and 2086 / 3796 / 5108 drafted - the counter moves a few reads run to run on one build
  (room for a want depends on which reads have ended), so it is reported, not held; tok/s 17.7 / 16.4 / 17.4 plain,
  32.4 / 19.3 / 29.2 drafted. the 27 CPU tests and the seven DeepSeek GPU tests above green on it.

**Not in this change.** Qwen on the membrane: its experts are slices of three tensors a layer (units as DeepSeek's),
but its routing never leaves the GPU today (tiles_kernel builds the pointers there) - it needs the picks on the host
a layer (a routing event, as DeepSeek's) and its tables from the host. its own design, with its budget rule.

### 0.6.2: what the two families share, and what they cannot (2026-11-10)

**Read**: every kernel file and both host matmul layers, for what is written twice. the heavy kernels are one
already - mm (the dense and the experts' matmuls, the f16), mv, quant, block.h's trees: ~85% of a decode token's GPU
time in both families' traces. most of the rest that looks alike is not the same arithmetic: each family repeats
another reference's (ref.py's, llama.cpp's), and the bits are the product.

- **the same, made one (this commit: no arithmetic, no launch order - every hash held)**:
  - the launch helpers (grid, st, ok, the elementwise block's 256 threads) were defined in 13 kernel files, silu in
    three: kernels/launch.h, block.h's silu.
  - q4x_gather: ops_gather_rows's expression, no caller since the experts' tiles - deleted.
  - the dispatch of a matrix over a step's tokens (MM_MAX_TOKENS a time through the one x16, the conversion skipped
    when an op wrote the f16 beside its output): fwd_mat / fwd_mat2 / fwd_mat_ready's three loops and q4x's mm_on
    were one loop four times - mm_tokens (mm.h). each family keeps its own rule for mm or the matvec (DeepSeek: the
    type; Qwen: the type and the shape).
- **the same result by another kernel (next, each with its bit test)**: the greedy pick - three argmaxes (ops's a
  block a row, q4x_top's, q4x's split in 64 slices: 248,320 logits ~160 us against ~10), the answer order-free (the
  greatest, the lowest id among equals): one, the split one, with DeepSeek's rule for a NaN (-1, the pick refused)
  for both - Qwen's skipped NaNs, the operator's choice it should not. the routers' top k: DeepSeek's a block-wide
  argmax a pick (8 barriers each), Qwen's wave shuffles (0.5.11: 19.3 -> 13.9 us) - the pick shared, each family's
  scores before it and weights after it its own.
- **alike, not the same - left**: the rotations (three conventions: the pair's layout, how the angle is formed); the
  attention and its keys' formats (FP8 / FP4 and three kernels; Q8_0 and WMMA chunks); the experts' activation
  (DeepSeek's clamps and scales; equal to Qwen's at an infinite clamp but for a NaN); the hyper-connections (Sinkhorn
  mixes; low-rank mixers); the embedding (rounded to BF16 and replicated in one launch; decoded then replicated in
  two); the experts' sum (unweighted; weighted, with the gated shared expert); rms with weights (ops_rms and
  q4x_hc_norm the same tree and order, their weights' indexing and f16 side differ - a candidate, with the f16 side
  itself: an (x16, overflow) pair in ops, Q4xX16 in q4x, one concept); a sequence's state through a bounce buffer
  (move_part twice).
- **the greedy pick, built** (ops_argmax, ops_argmax_scratch: q4x's split, in ops.hip; q4x_argmax and ops's one-block
  kernel gone): a thread that meets a NaN offers (+inf, -1), which block_argmax's rule carries through both trees -
  the row's -1; a thread or slice with no value offers the index after every other, so a row all -inf is 0 (q4x's
  gave INT_MAX there: no value was "greater than -inf"). q4x_greedy refuses a row with a NaN, with why. the tests:
  test_q4x_overflow_gpu's NaN row (a NaN written into a kept row of logits: failed first - 0.6.1 picked the
  greatest of the rest), test_argmax_gpu against a scan at both vocabularies and 40 values (ties far apart and
  across a slice's seam, -0 and +0, all one value, all -inf, NaNs alone and under a greater value, a stride past
  the row, each row alone). DeepSeek's pick one launch more (part, merge) for ~70 us less a token; both models'
  hashes held (below's runs again: Qwen 78687b02a7b4d036, 28.1 / 44.4 tok/s; DeepSeek's six, 17.1 / 16.3 / 17.4
  and 31.9 / 19.4 / 29.3) - the gain under what a run shows.
- **the routers' pick, built** (block.h's wave_pick: q4x_route's shuffles, one definition; ops's router_kernel on
  it - its scores and score + bias by the block's threads into LDS, the k picks by the first wave, the weights as
  before). test_router_gpu holds ops_router to the block-wide kernel's bits (213 cases: experts 7 .. 384, k 1 .. 16,
  random, tied and all-equal logits). two things on the way:
  - **a hazard closed.** q4x_route on NaN logits (a softmax of NaN: no key "greater than -inf") wrote the pick
    2147483647 - and q4x_expert_tiles indexes its LDS by the pick, on the GPU, no host between. now a lane with no
    id offers kPickNone, which any id beats, and the keys pass pick_key (a NaN the least: NaNs compare false both
    ways, and lanes that disagreed each took - and used up - their own id: the first build still ran out of ids at
    33 experts, k 6). the k picks are k ids below n whatever the logits (test_router_gpu's hostile rows - NaN, -inf,
    +inf - on both routers: failed first on q4x_route's 2147483647). the step is refused elsewhere (the f16 flag);
    this is memory safety.
  - **measured, not assumed** (rocprofv3, UD-IQ1_M, 128 decode tokens, performance): the first build - the keys
    formed by the wave from sc and bias, 32 registers scanned a pick - was slower than the kernel it replaced, 9.26
    -> 10.62 us a call; the keys formed by the block's threads and the scan stopped at the token's last id, 6.97 us
    (79 calls a token with the guess: ~0.18 ms, ~0.3%). the greedy pick in the same traces 79.6 -> 7.7 us (6.1 + 1.6).
  both models' hashes held; tok/s as before (Qwen 28.3 / 44.4; DeepSeek 17.6 / 16.1 / 17.4 and 32.2 / 19.4 / 29.2).
- **measured** (performance, the box quiet): Qwen UD-IQ3_XXS a 4K prompt in 2K steps + 96 tokens, plain and MTP -
  ids 78687b02a7b4d036 before and after, 921 / 921 tok/s the prompt, 28.3 / 28.2 plain, 44.2 / 44.6 drafted;
  DeepSeek UD-IQ1_M the membrane's oracle - the six hashes the same, 17.6 / 16.3 / 17.4 plain, 32.2 / 19.4 / 29.2
  drafted.

### 0.6.2: DeepSeek's decode, traced again - two launches a layer gone, two ideas measured away (2026-11-10)

**A token now** (UD-IQ1_M, plain, the guess on, performance; rocprofv3, 59 tokens): 58 ms - the Q6_K dense 19.5 (34%),
the routed experts' int8 lane 11.4, wo_a's groups 5.4, the shared expert 6.6, the routing and its guess ~3.6, the
hyper-connections 2.2; idle: the reads waited for ~2.6 ms (two a token, ~1.2 ms each), the launches' gaps ~2.5 (1,263
of them). **a drafted round** (128 tokens in 33 rounds, 3.9 a round): 122 ms - the drafter 13.2 (its head by mv 3.2,
its experts 4.9, the markov head 1.5), the verify 109: kernels 89.6, **the reads waited for 15.7 ms - eight a round,
~1.9 ms each, 13% of the round** - the launches' gaps 3.0. drafted, the misses are the idle: the membrane's policy
and room, and the guess (54% of the streamed picks named a layer ahead), not the kernels.

- **kept: the lane's int8 input in the FFN's mix** (ops_hc_mix_pre_rms's q8, q8d: the mix's block is 1,024 threads,
  thread d % 1024 value d - a wave a block of 32, lane i its value i, q8.h's round_kernel's layout; its max by the
  wave's shuffles, lane.h's own round and scale: q8_round's bits, test_fuse_gpu against q8_round at 1, 5 and 9
  tokens, both buffers garbage first). the lane's q8_round of xf skipped (Forward.xf_q8). **and the overflow flag
  cleared where it is found set, and after a failed step (fail_held), not by a launch every step.** 1,263 -> 1,222
  launches a token; kernels + launch gaps, three traces against two: 54,727 +- 20 -> 54,625 +- 40 us a token (-0.18%;
  the mix +0.8 us a call, the round's 2.0 us and its gap gone). every hash held (DeepSeek's six, Qwen's).
- **not kept: wo_a's outputs as f16 from mm_group's own stores** (mm_group_x16: tile's store hook writing y and
  x16_put, wo_b on it with no mm_x16 - 40 launches a token; y mm_group's bits, the f16 and flag mm_x16's,
  test_mm_gpu's case). the launch went and wo_b got slower by more: 165.7 -> 172.3 us a call in three traces of
  each, the same with the f16 in the experts' buffer or one of its own (zeroed, a tile of tokens: 173.1) - every
  other matmul's time unchanged. kernels + gaps 54,727 -> 54,845 with it, 54,625 without. the conversion kernel was
  3 us and left its 262 KB in the cache for wo_b's first loads; written over 130 us under wo_a's 27 MB of weights
  they are not there. reverted whole.
- **not built: a wait for an expert's gate and up alone** (the down's read under the gate-and-up kernel). measured
  first on the model's files through fetchq itself (12 readers, 1 MiB chunks, O_DIRECT, 200 cold experts a run,
  the GPU suite on the same SSD: the absolute times noisy, the order not): every chunk given at once - the engine's
  way - gate and up are there a median 0.0 - 0.1 ms before the whole unit (the parts end together: a lone unit is
  ten requests in flight, bound by a request's latency, not the SSD's rate); gate and up first, then the down, the
  whole read is longer (1.54 -> 1.64 ms in the quiet run), ~0.07 ms saved a read at best. a pool that knows parts
  for that: no.
- **looked at, left**: the attention's softmax into its neighbours (a values block would redo it eight times); the
  shared expert's activation as its matmul's epilogue (gate and up are different blocks); the int8 round after gate
  and up (0.3.x: tried). the int8 lane, the attention's three kernels and the grouped matmul read as tuned; the
  big ones move ~200 GB/s, the F32 router ~150 (BF16 would halve it and move bits: the operator's call).

### 0.6.2: DeepSeek's misses, looked at one by one (2026-11-10, performance)

**A correction first.** the membrane's oracle and the traces above ran with the guess on (dbench's default); every
DeepSeek pack ships `no_guess` (0.5.7). as shipped, a drafted round of UD-IQ1_M (128 tokens, 33 rounds) is the drafter
13 ms and a verify of 102.7: kernels 86.6, **the reads waited for 12.6 (12.2 stalls a round, 1.03 ms each)**, the
gaps 3.5 - 33.5-34.0 tok/s against the guess's 31.8-32.8.

**The study** (a build that wrote every small step's picks with each unit's state, and the next layer's guess; not
kept): 148 steps of 40 layers, 105,832 distinct (layer, expert) picks.
- 2.4% of the picks miss (the guess on; 3.3% off): 17 a step, a quarter of the layers stalled each step.
- **96.5% of the misses are an expert's first pick of the run** (2,420 of 2,508); 88 were held before and evicted,
  ~100 steps earlier - by the 2K prompt between the questions. the membrane's rule keeps what was used; what stalls is
  what was never used. more misses early in an answer (22 a step in the run's first third, 13 in the middle): a long
  session loads its own working set.
- the guess (the next layer's router on this layer's input, 6 a token) names 37% of the misses - and every one it
  names is still reading when its layer comes (a layer's lead, ~2.5 ms, against a read's ~1.5 behind others). a
  named miss's rank among its token's 6 is flat (133 / 176 / 152 / 173 / 128 / 131): the look-ahead does not order
  the rare experts, so widening it buys recall slowly and reads fast.
- **the guess's width, measured** (the three drafted answers, tok/s):

  | names a token | 0 (shipped) | 3 | 4 | 6 | 12 | 16 |
  | --- | ---: | ---: | ---: | ---: | ---: | ---: |
  | q1 / after a 2K prompt / q2 | 34.0 / 19.9 / 30.1 | 33.7 / 20.0 / 30.1 | 32.5 / 19.3 / 29.2 | 31.8 / 19.5 / 29.5 | 25.0 / 14.8 / 21.4 | 20.2 / 12.3 / 18.0 |
  | the misses named | - | 8% | 16% | 37% | 73% | 80% |
  | reads the guess began (the run) | 0 | 1,562 | 2,815 | 5,086 | 16,587 | 24,010 |

  off is right, again: each named miss costs several reads of experts never picked, on the one SSD the stalls wait
  for.
- **a read's own time** (a lone 9.1 MiB expert, the fetcher's way, the box quiet): 1.52 ms, the preads 1.52 of it
  (6 GiB/s, the drive's ceiling 6.4); the first reader's wake 7-10 us, the waiter's 3-15. readers that never slept
  ended a read ~0.14 ms sooner (the other eleven's wakes, one after another): ~9% of a stall, the one overhead found -
  an io path with no thread to wake (io_uring, the forward's thread submitting) would have it; not built.
so: the cache's rule is not it, the guess is not it, the waits are the drive's rate times the bytes of experts a
session has not used yet. what moves that is the bytes an expert is (the quant), the share resident (the RAM kept
free), and the session's length.

**The overflow flag's move, tested** (test_overflow_gpu: a probe's 1e30 in a layer's attention input - the step
refused; the next step accepted and its token a clean forward's, twice; single-token steps after one). with the
clearing deleted the step after an overflow is refused: the test's mutant, seen. not tested: fail_held's clearing (a
step that fails another way after setting the flag - no fault to inject).

### 0.6.2: Qwen's waits - a bubble that was the profiler's (2026-11-10, performance)

**The claim.** every kernel trace of a decode shows the GPU idle 260-440 us between a step's last copy and the greedy
pick's argmax (0.5.9's trace: 261 us a token; 0.6.0's list carried it as "the token-boundary bubble, ~1.4%"). read as a
sleeping wait's late wake, it promised 0.7% of a plain token and 2-3% of a drafted round (a wait a draft depth). the
design: a wait asleep to a mark queued before the head's matmul, polled from there (GpuWait) - built, with its tests.

**What was measured.**
- the wait did what it was built to (in the engine, a decode step: asleep 28.8 ms to the mark, polled 2.32 ms - the
  head's own time - and back at the end), and the bench did not move: plain 28.18 / 28.22 tok/s before / after, MTP
  44.38 / 44.46 (three rounds each, interleaved, ids 78687b02a7b4d036 throughout). the greedy pick through pinned
  memory and a polled event instead of a blocking copy, alone: 28.23 / 28.17 and 44.52 / 44.63 (four rounds). nothing.
- **the idle is rocprofv3's.** a marker kernel launched the moment the step's wait returns: the launch call itself
  takes 250-340 us on the host under rocprofv3 and **2.2-2.5 us without it**. the profiler does its own work at the
  first launch after a wait (its dispatches' records, ~1,650 a step), the GPU idle meanwhile; the trace then shows that
  idle between the step and the pick. the same gap in DeepSeek's traces (48 + 95 us a token) is the same thing.
- a sleeping wait's wake is late in a test of its own (a one-thread busy kernel, then hipStreamSynchronize: the GPU
  idle 340-730 us by the device's clock, 17 polled) - and not in the engine, where removing it buys nothing. why the
  two differ is not known; the engine's number is the one that counts.

**So**: nothing kept - GpuWait, q4x_forward_waits and their two tests removed (the patch in the session's scratch), a
core polled 2.3 ms a token would have cost joules for no time. and a rule for the traces: **a kernel trace's gaps
after a host wait are the profiler's until a run without it says otherwise** - the launches' gaps (~2 us each, the
GPU's own between dependent dispatches) and the reads' stalls (the engine's own counters agree) stand; the token
boundary does not. 0.6.0's "token kept on the GPU, the n-gram hashing on the GPU" has no bubble to remove.

### 0.6.3: every kernel against its ceiling, and Qwen's prompt logits (design, 2026-11-11, low-power)

**The table.** One rocprofv3 kernel trace a case on 0.6.2 (durations only: a gap after a host wait is the
profiler's), each launch's weights' bytes from the GGUF's shapes, against two ceilings measured on the box. a read:
a kernel that only loads the same bytes (16-byte loads, xor) from one 12 GiB pool, every launch a fresh range -
220-239 GB/s from 40 blocks up (1.7 MB to 521 MB), 75% of it at 20 blocks, 7.5 GB/s at one; an upper bound (a
kernel that decodes a quant cannot reach it). the matrix cores: WMMA f16's 47-49 TFLOP/s. kernels that run at once
(Qwen's two streams) share the bandwidth: their bytes together against their union's time.

- Qwen's decode (38.0 ms a token under the profiler, the GPU busy 34.2): ~8.5 ms over the read ceiling. IQ2_S gate /
  up 58.8 us against 22.3 (38%), IQ3_XXS 52.8 / 27.3, the mixer's up 24.6 / 15.8, IQ4_NL down 57.6 / 39.2, ssm_out
  and attn_output 70.0 / 54.9, qkv + gate 169.9 / 144.3, the head 2,394 / 2,221 (93%). launches that cannot fill 40
  CUs: the mixer's down 20 blocks, the inject's matvec 1, combine_norm 4 (11.8 us, 95 a token). the shared expert's
  gate / up pair is not slow: its 65 GB/s was the router's kernel beside it (together 79% of the ceiling).
- Qwen's 4,096-token prompt (2,048 steps; 5,118 ms): the experts 1,316 ms at 14.7 TFLOP/s, the full attention 851,
  the dense Q6_K 783 at 29, the mixers' norm + inject 328, DeltaNet 288, the mixers' up 274 at 9.5 and down 122 at
  21, **the output head 186 ms: every one of a step's 2,048 rows**.
- DeepSeek's drafted round (122.3 ms, kernels 105.3): the lane's experts ~39 ms at 147-193 GB/s, the three dense
  Q6_K 71-83%; the head read twice a round by two kernels (mv 3.44 ms, mm 2.65). its 2,048-token prompt in one step
  (6,408 ms): ~190 experts a layer picked by one token, 621 ms at ~56 GB/s.

**Qwen's prompt logits.** A server reads one row of a prompt's logits, its last. The engine's interface says so
already: oseq_prompt (the prompt ends at end: no logits read before end - 1), and osmos_batch may keep a step's last
rows only. DeepSeek's sequence takes it (seq_prompt: fwd_plan's want); Qwen's s_prompt was an empty stub, and
q4x_step ran the head for every row - 3.6% of a prompt.

- `q4x_seq_prompt(s, end)`: the sequence's prompt ends at position end (0: none, as created). its tokens at
  positions before end - 1 get no logits from then on; a token at end - 1 or later does. nothing of the sequence's
  state reads it (the head is the model's last matmul), so it is not saved, a reset or load clears it, and it may be
  lowered: the caller's own promise of what it reads. the kept rows' bits are the whole run's (a token's sums its
  own: mm_tokens).
- a step: each run's wanted tokens are its last (positions ascend). all wanted - one head call, as before. else the
  head runs once for each run's wanted tail (its rows of b.mixed into its rows of the logits), the other rows left
  as they were.
- `q4x_kept(f, row)`: whether the row's logits are of the step that last wrote the row's place. q4x_greedy refuses
  a row not kept; the engine's e_logits gives NULL for one (osmos_batch's words).
- the end mixer and the MTP head's h still run for every row (the head's seed reads h back from the prompt's end).
- an activation past f16 in a row not wanted: in a step of at most MM_MAX_TOKENS still found where it was (the end
  mixer writes every row's f16). in a longer step the head's own conversion found it, and for a row not wanted no
  longer runs: that row's mixed output is read by nothing else, so no token can come of it - the step is no longer
  refused for it.

tests (test_q4x_prompt_gpu): a prompt with its end told against the same prompt without - the last row's logits the
same bits, the rows before it not kept (q4x_kept false, q4x_greedy refused, their floats untouched); the next
tokens' logits the same bits; the prompt in two steps; two sequences a step, one told and one not; the end lowered.

**Built (2026-11-11, low-power).** Three interleaved pairs, a 4,096-token prompt, UD-IQ3_XXS, the end told against
not (Q4X_BENCH_ALL_ROWS=1): 2,048-token steps 822-832 -> 859-860 tok/s, 4,096-token steps (the pack's) 853-866 ->
896-901; the decode and the ids the same (4K + 96: 78687b02a7b4d036, plain and MTP). test_q4x_prompt_gpu fails
before the change and with the tails' rows of b.mixed misplaced (a mutant); test_engine_q4x_gpu the same through
the engine (a told prompt's rows NULL and no pick). the host tests and the q4x GPU tests touched pass (engine, mtp,
mtp_seed, forward, overflow, taps, ngram, overlay). not tested: osmos-serve's own path on the GPU (its prompt rows
read as before: the last piece's last row).

**The norms' loops (2026-11-11, low-power).** combine_norm_kernel moves 2,560 values a block and took 11.8 us in the
trace, 95 a token. its buffers __restrict__, its loops unrolled (a thread's ten loads issued together), the f16
side's place by one division a thread, not a 64-bit one a value: cn.hip (warm, back to back) 5.67 -> 4.27 us, the
same xn and x16 bits; hc_norm_kernel the same. the model's decode, three interleaved pairs: 27.23-27.36 ->
27.40-27.46 tok/s (+0.4%), the same ids. the guess was a block waiting on DRAM once a value: wrong - the gain in the
model is the warm one's, ~1.5 us a launch, and the trace's 11.8 us is not all the kernel's to give back. the block
sum's last five levels by wave shuffles (the same pairs): 0.09 us, not taken.

**The mixers' epilogues, every wave's (2026-11-11, low-power).** tile's epilogue - the silu (mm_run_silu), the gated
mean's take (mm_run_gated_mean) - was wave 0's for all eight of a tile's row pairs while the block's other waves
waited. now wave v takes pairs v, v + waves ..: each sum the same waves' parts in the same order, the same bits.
traces before and after: the mixer's up at a token 24.8 -> 23.9 us, its down 24.2 -> 23.1, the up at a prompt's
step 1,461 -> 1,434; decode, three interleaved pairs, 27.02-27.11 -> 27.18-27.20 tok/s (+0.4%), prompts within
their scatter. the guess had been an epilogue the matmul's size: wrong. the up at a prompt's step with parts
knocked out (throwaway builds): whole 1,434 us, no sigmoid 1,376, no xn load 1,134, neither 1,072 - the xn load is
21% and at the read ceiling already (84 MB), the sigmoid 4%, the 320-column matmul itself 75% at ~12.5 TFLOP/s. not
built: one wave keeping both waves' partial sums in registers (the same order, no LDS between them).

**What the table's other rows came to.** the mixer's down at a token (20 blocks) and up have no lever at their bits:
a block is a 16-row tile whose waves split the columns, so more blocks is another shape - another order of sums. the
inject's one-block matvec runs under the mixer's down on the second stream and ends first: nothing to gain alone. so
the decode's ~8.5 ms over the read ceiling is mostly not there to take at these bits; taken so far ~0.3 ms.


### 0.6.5: the membrane on the largest quant - what is already right, and reads ahead in the background (design, 2026-11-11, low-power)

UD-IQ2_XXS (146 GiB of experts, 9.7 MiB each; the budget sized: 8,868 of 15,360 resident, 84.3 GiB), the packs'
settings (no guess), dbench auto 2048 128. plain 13.7 / 11.5 / 12.9 tok/s (q1, after a 2K prompt, q2), drafted 24.2 /
13.1 / 20.5; a 2K prompt 273-286 tok/s. what follows is a drafted session's every hold and wait (a scratch trace in
the membrane, not kept), 153 small steps.

- **the misses.** 7,971 of 108,407 decode holds (7.4%), 58% of the visits with one at least. used before and evicted
  since 50%, never resident 33%, warm and evicted before its first use 17% (UD-IQ1_M: 96.5% first uses).
- **the reads cannot be faster.** over the stalls the SSD gives 5.4-6.8 GiB/s, a lone expert 1.75 ms; a read DMAs
  into memory the GPU reads in place - no copy to take out.
- **the cache's rule cannot be better without the future.** an ideal cache of the same room (the farthest next use
  evicted) would miss 3,049. simulated over the same holds: LRU, the second-last use, the session's counts, the
  profile's counts (evicting by them, or admitting a miss only past its victim's - 3.5x the misses: 5,028 of the
  session's 13,320 experts were not in the warm set), a miss admitted on its second use with a side area - every
  one within 8% of the membrane's own or far worse.
- **room is what buys misses**: ~2.7% fewer for a GiB more (10 GiB: -28%).
- **the guess as it is loses here too**: 21.3 / 12.4 / 19.2 tok/s. it names 61% of the misses, 48% of what it reads
  is used; the reads waited on fall 2,836 -> 1,802 but each takes 1.83 -> 3.25 ms.
- **the GPU and the SSD take turns.** a kernel trace of q1: the GPU idle 26% of the decode (1,363 of 5,151 ms; 1,196
  in gaps of 0.2 ms and more), the SSD at ~2.6 GiB/s over it against its ~6.5. inside a layer the overlap is there
  already (the experts in memory launched first, the reading ones as they end: hip_lane.c). past it only a read
  begun before its layer runs overlaps anything - the guess.

**Reads ahead in the background.** why the guess costs: a waited read's jobs go first in the queue, but a job a
worker has begun is not taken back. a small step's guesses are a few units of three parts each, a part a job read
whole: every one of the 12 readers can be inside a guessed part (3 MiB) when a miss arrives, which then waits for
a reader and shares the SSD with up to 36 MiB already begun.

- `fetchq_ahead_limit(q, bytes)`: the most bytes of reads ahead (jobs at a need past 0) being read at once; 0, as
  created: no bound. a worker leaves the heap's first job where it is while it is a read ahead and the bytes of
  reads ahead in flight plus its own would pass the bound - unless none is in flight (one job may always go: a job
  larger than the bound is read alone, never starved) - and takes it when one ends. a waited job (need 0, or moved
  there: fetchq_need) is never held back and counts nothing. so a miss finds readers free and at most the bound's
  bytes ahead of it on the SSD; the reads ahead still go whenever nothing is waited on.
- `fetchq_stats`: the most bytes of reads ahead in flight at once, and the times a worker left one queued.
- `reads_ahead_limit(r, bytes)`, `MembraneOptions.ahead_limit`: the same number handed down; 0 keeps today's order.
- which reads are begun, and when they end, changes no bit: the experts' bytes are the file's.
- general: the queue knows needs, not models - any streamed model's reads ahead (a prompt's, a guess's) take it.

tests (test_fetchq, CPU, real files): 64 reads ahead through 8 workers under a 2 MiB bound - the peak in flight
within it, every byte in place; a bound of one byte - one job at a time, all read; a waited read given behind 100
reads ahead ends among the first; a read ahead moved to need 0 the same. test_membrane: guesses under a bound end
and are held as without one.

then measured: UD-IQ2_XXS drafted, the guess on under bounds of 1, 3 and 6 MiB against the guess off - tok/s, the
waits, the reads the guess began - at the sized budget; and whether a guessed read at that rate ends in time.


**Built and measured (2026-11-11, low-power; one run each, every answer's hash the same).** test_fetchq's new
tests fail before the bound is kept (the peak past it) and pass five runs of five; test_membrane's every test
passes with no bound and under a bound of a job at a time. a passing visit lifts the bound (a prompt's reads ahead
are its reads): prompts 275-278 tok/s in every run. UD-IQ2_XXS drafted, q1 / after a 2K prompt / q2 tok/s:

| | q1 | after 2K | q2 |
|---|---|---|---|
| the guess off (the packs') | 24.3 | 13.3 | 20.7 |
| 6 names, no bound | 21.2 | 12.4 | 19.1 |
| 6 names, 1 MiB | 23.4 | 12.8 | 20.1 |
| 6 names, 3 MiB | 23.4 | 13.0 | 20.2 |
| 6 names, 6 MiB | 23.3 | 12.9 | 20.1 |
| 2 names, 3 MiB | 24.6 | 13.7 | 20.8 |
| 1 name, 3 MiB | 24.1 | 13.5 | 20.5 |

(two runs of the guess off: within 0.5%.) so the queue was the guess's cost - the bound gives most of it back,
whatever its size from 1 to 6 MiB - and what is left is the SSD's own time: at 6 names ~10,300 experts read, half
never used. at 2 names 1,380 of 1,923 read are used and the guessed ones are there in time (224 waits, ~1 ms), but
they are 17% of the misses. the predictor (the next router on this layer's input) is the wall: the bound stays an
option, off by default, the guess's width a constant, no pack changed. not run: an interleaved A/B of 2-3 names
against none (the 1-3% is one run's).

**What the memory is, and the logits' rows (design, 2026-11-11).** room is what buys misses, so what is not experts
was itemised (UD-IQ2_XXS, the drafter beside it, a budget of 93.93 GiB; every allocation noted in a scratch build;
105.7 GiB in all): the experts' pool 84.5 GiB, the dense weights 9.5, a step's buffers 4.2 (sized for 2,048 tokens),
the stream's pool 3.7, ~3.2 not itemised (the drafter's weights mostly), the sequences' state and taps ~0.5. of the
step's buffers the largest is the logits': 2,048 rows x 129,280 x F32 = 1,010 MiB - for a head that already runs for
the wanted rows alone (hip_skip.c), and a server that reads a prompt's last row and a decode step's few.

- `ForwardOptions.logit_rows` (0: a step's every row, as before): the forward keeps the logits of a step's last
  logit_rows rows - of its last sub-batch - and its buffer is that many rows. a step of n rows, n past it: its rows
  before the last logit_rows get no logits (the head not run for them, wanted or not), and row r is slot
  r - (n - logit_rows) of forward_logits; a step within it: row r slot r, as before. the kept rows' bits are the
  same (a token's sums its own).
- `forward_logit_rows(f)`: the slots the last step filled (0: none) - a caller's row arithmetic.
- the engine (hip_engine_ds4.c) asks for round_tokens rows - (experts - 1) / used, 63: a decode step's most tokens;
  a longer step is a prompt's, read at its last row - and its kept rows are the last sub-batch's last 63.
  1,010 -> 31 MiB. dbench asks the same (ALL_ROWS=1: every row).
- not changed: forward_create and forward_create_ranked (every row), so the tests and ppl.hip that read a step's
  every row.

tests (test_logit_rows_gpu): a forward that keeps 8 rows against one that keeps all - a 20-token step's last 8 the
same bits at slots 0 .. 7, forward_logit_rows 8, a greedy pick of slot 7 the same token, of slot 8 refused; a
5-token step's 5 rows the same at slots 0 .. 4. test_engine_gpu: a 2,100-token step's last 52 rows served as before.


**Built and measured (2026-11-11, low-power).** test_logit_rows_gpu fails before (the stub keeps every row) and
passes; DeepSeek's GPU tests touched pass (engine - a 2,100-token step's last 52 rows served as before - batch,
drafter, guess, cand, overflow, skip, membrane, seqstate); UD-IQ1_M's hashes the same, plain and drafted. UD-IQ2_XXS
drafted, every row kept against the last 63, two interleaved rounds: the sized budget 94.9-95.0 -> 95.95-95.97 GiB,
the reads waited on 6,901-6,910 -> 6,711-6,726 (-2.7%: a GiB's, as simulated), their time 13.2 -> 12.8 s; tok/s
level (24.0 / 13.2 / 20.55 -> 24.0 / 13.3 / 20.6), the hashes the same.

**A session with prompts in it, and the stream's room (2026-11-11).** nine prompts and answers (2K and 8K prompts
among them), every hold traced. the answer after a long prompt is the slow one (12.5-17.7 tok/s against 20-28), and
not for what the prompt took: of its first ten steps' misses 63-72% are experts the prompt never picked, 25-31% ones
the prompt read (not resident before it), 3-7% ones resident when the prompt held them. a prompt costs the decode
almost none of its residents: the new context wants other experts (and, after p2048, fewer drafts hold). so the
stream's 3.7 GiB lent to the decode: ~10% fewer misses while lent, ~390 experts given back at every prompt -
level where an answer follows each prompt (an agent's turns), a gain only for long decodes between. not built.

**What 0.6.5's study leaves.** the membrane's rule, its reads, its prompts and the guess off are each at or near
what this box allows; a GiB of room is 2.7% of the misses, and the logits' rows are one, free.

### 0.6.5: Qwen on the membrane (design, 2026-11-11)

Qwen's every weight is resident today: UD-IQ3_XXS is 82.6 GB - its n-gram table 28.8 (streamed already where a pack
asks), its experts ~49 (48 layers x 512, three tensors a layer), the rest under 5. on the membrane its experts are
units like DeepSeek's: on this box a membrane with room for all of them and nothing left to read; on a 64 GB box
the same quant with part of them streamed. two requirements (the operator's): fully resident it gives the same
bits and is no slower; and the membrane takes no Qwen mode - what it needs is general.

**what differs from DeepSeek.** DeepSeek's routing comes to the host every layer (the routing event): the host
holds the picks, waits for the reading ones, hands their pointers down. Qwen never comes to the host inside a
token: q4x_expert_tiles makes the pointers on the GPU from the router's picks - a tensor's base + expert x an
expert's bytes - and a token's ~1,560 launches are queued with no wait. so:

- **a table of pointers on the GPU**, [layer][expert][gate, up, down]: q4x_expert_tiles reads an expert's
  addresses from it (a load where it multiplied). the experts no longer need to lie in a tensor's order.
- **fully resident: the table written once.** the membrane made with room for every unit, every unit warm, none
  ever evicted; the forward fills the table after the warm start and a step never asks the membrane anything -
  no visit, no hold, no host wait: a token's launches as they are now. `membrane_whole(m)`: every unit pinned in
  the membrane's pool and its room every unit's - nothing can be evicted, so a caller may keep their pointers.
- **streamed: the host a layer.** the routing brought to the host (as DeepSeek's), the visit's units held, the
  missing read and waited for, their table entries written before the experts' kernels are launched. only a build
  whose room is less than its experts pays it. a prompt's step: passing visits, its misses into the stream.
- which memory an expert lies in changes no bit.

**stages.**
1. `q4x_weights_experts`: the experts as PoolUnits (unit = layer x experts + expert; its slice of exp_gate, exp_up,
   exp_down). CPU, test_q4x_weights.
2. the fully resident build: the experts' tensors no longer uploaded whole - the membrane's units (its Slots the
   forward's choice: device memory where everything fits), the table, q4x_expert_tiles by it. the same hashes; the
   decode and the prompts measured against 0.6.3 (the bar: within the scatter).
3. the streamed build: decode's small steps first, then a prompt's, then the drafters' rounds; measured on this box
   under a room that leaves what a 64 GB box would.

not in 0.6.5's first commits: the n-gram table on the membrane (it has its own row reads), an overlay's expert
tensors (q4x_weights_experts refuses a model whose experts an overlay stands in for: none does today).

**Stage 2 built (2026-11-11, low-power).** the forward's experts are a membrane's, whole (q4x_forward_whole): their
three tensors a layer no longer uploaded; 24,576 units read O_DIRECT by 12 readers into registered host memory the
GPU reads in place (host_slots), every unit warm, room for all; then a device table [layer][gate, up, down][expert]
of their addresses, written once - q4x_expert_tiles makes its entries from it (`tab`; test_q4x_moe_gpu: a table
that moves every expert, the entries the table's). a step asks the membrane nothing: a token's launches as before.
the MTP head's layer, and a model an overlay's expert tensor stands in for, keep their tensors' base.

against 0.6.3's build, interleaved, UD-IQ3_XXS: the ids the same (4K + 96: 78687b02a7b4d036, plain and MTP);
decode, 192 tokens, three rounds 27.25-27.49 -> 27.30-27.46 tok/s; an 8K prompt, five rounds, 788-811 (mean 801.5)
-> 794-809 (801.4); a whole bench run with its load 30.3-31.3 -> 25.5-25.9 s (the experts' direct reads). a first
4K prompt, three rounds, had read 1.6% slower: the scatter's. registered host memory against the device's: nothing
to see in the model.

two things the build met, both the membrane's and general:

- **a part at its file's end.** an expert that ends a shard whose size is not whole 4 KiB: its aligned read passes
  the file's end, and the pool refused the unit. now the pool keeps the aligned range (the part itself within the
  file, as checked) and a reader ends a read at the file's end, whole (fetchq.h). test_pool, test_fetchq: fail
  before.
- **the memory left is the system's too.** the forward's headroom was the GPU's free memory alone; the experts in
  host memory are not in that count, so nothing kept a build from the system's last RAM - test_q4x_headroom_gpu's
  own filler took the box to 0.2 GiB available (a watchdog killed it; the kernel's OOM killer would have). the
  headroom is now fit_room's: the GPU's free, or the RAM available past FIT_RAM_FREE (8 GiB, DeepSeek's rule) where
  that is less; and a forward adds up its weights and is refused before it takes any of them. the test sets its
  edges by the same measure, read once it stands still (freed memory is counted free seconds later: an edge set
  too soon let a forward fit that was meant not to), and checks a refused build's memory given back by the GPU's
  own exact count (the system's RAM does not return to the byte: the runtime keeps freed blocks); four runs of
  four pass, its lowest ~6.7 GiB available (it sits at the edge by design). a Qwen build that left the system under 8 GiB is now refused (this
  box's UD-IQ3_XXS leaves ~32; UD-Q4_K_XL not run).

after the rebase onto 0.6.4: the host tests, 29 GPU tests (every q4x one, the engines', batch, membrane, logit
rows) pass; Qwen's hash the same plain and MTP, DeepSeek UD-IQ1_M's drafted d7b31752c2265435 / 3489efd3b43602e8 /
6b10ecda4ad86eb7.

not tested: osmos-serve on it; UD-Q4_K_XL; the performance profile. written out of order: the forward before
its test (test_q4x_forward_gpu's check, shown to fail with the accessor false afterwards).


### UD-Q4_K_XL: its types, and its perplexity against UD-IQ3_XXS (2026-11-09)

unsloth's UD-Q4_K_XL (111.3 GB) holds two types this build did not read, both its routed experts': Q4_K (the gate
and up, 44.4 GB: Q5_K's scales and layout without the fifth bit) and Q5_1 (the down, 27.1 GB: d * q + m); a few
layers' gates are Q5_K, which now takes the experts' matvec too. Everything else is a type already read (Q8_0 its
dense matrices, IQ4_NL its n-gram table). Each decoder bit for bit gguf-py's (test_quant_gpu), each on the matvec and
the matmul within the rounding bound of a double sum over the exact weights (test_mv_gpu, test_mm_gpu). Its weights
resident with the n-gram table streamed: ~82 GB of GPU memory; a 512-token prompt 247 tok/s, decode 20.6 tok/s (the
shapes the defaults, unswept).

Perplexity over the calibration text (q4x_ppl; llama.cpp 7d7f028's through oracle/qwen_dump with QWEN_DUMP_CPU: the
n-gram table in CPU memory, the file's pages - its whole load otherwise past the machine's): the first 512 tokens
UD-Q4_K_XL 6.4340 (llama.cpp 6.4331), UD-IQ3_XXS 6.5976 (6.5914); 2,048 6.9754 / 6.9765 (osmos); 4,096 6.7730 /
6.7522 (llama.cpp 6.8126 / 6.7683); 8,192 2.7354 / 2.7143 (osmos). Both engines put UD-IQ3_XXS ahead past 2K on this
text: the quants', not osmos's. osmos lower than llama.cpp on both (its matmuls' activations f16, llama.cpp's 8-bit),
0.6% on UD-Q4_K_XL, 0.2% on UD-IQ3_XXS. llama.cpp's 4,096-token run on UD-Q4_K_XL took the machine to 4 GiB available
(the operator's leave for a reference run under a 3 GiB watchdog; 8,192 was refused by the 8 GiB one). UD-Q4_K_XL's
case for a pack: unsloth's KLD against BF16 and other text, and its cost - ~1.5x the bytes a token.

**Its matmul's shapes, and the others' looked at again (2026-11-09, low-power).** mmsweep q4 / experts, a token's 10
experts cold, two runs. Q4_K and Q5_1 on mm's register-A path (each lane decoding its row of WMMA's A operand straight
into registers, the same bits): Q4_K's gate / up 103-107 -> 78-80 us, Q5_1's down 111 -> 72-75. Then the shapes: the
64-value slabs' fastest (64 x 8 x 4, 64 x 4 x 4, through LDS) moved the perplexity up at every length (2K +0.5%, 8K
+1.3%) - not taken. 16 waves a block (never swept before; a 128-value slab's 68 KB of LDS past the 64): Q4_K's
2,560-column rows at 32 x 16 x 2 58-60 us (80 slabs of 32 for 16 waves: the decode's latency hidden), Q5_1's 640 at
32 x 8 x 2 63-64 (16 waves too many for 20 slabs) - the matmul's error 2.0-2.5 -> 1.0-1.3 u|wx|, the perplexity
within the default order's scatter (2K 6.9661 against 6.9754, 8K 2.7434 against 2.7354): taken. UD-Q4_K_XL's
512-token prompt 247 -> 409 (register-A) -> 507 tok/s, decode 20.6 -> 23.2. UD-IQ3_XXS's types through the same
sweep: their shapes within 2% of their best but IQ3_XXS (32 x 16 x 2, -10% at a token); register-A slower at their
shapes for IQ3_XXS, IQ2_S and Q2_0 (+2%, +14%, +6%, as when it was added) and no faster at their best. IQ3_XXS's
shape on the model: a 2,048-token prompt 733.7 -> 733.2 tok/s, decode 26.15 -> 26.14 - nothing, so its bits kept
(the prompt's steps many tiles, the decode the experts' bytes'). Q4_K's gain was its one-tile path's, which started
slow.

**The dense matrices' shapes, both models (mmsweep dense / tall, a token, low-power, two runs).** Q6_K and Q8_0 at
16 waves and 32-value slabs: no gain anywhere (bandwidth-bound reads stream best in long runs a wave; Q6_K's decode
and its register-A path want 128-value slabs - 32 x 16 x 2 30% slower on the head). Most within 2% of their best at
190-225 GB/s against the matvec's ~230. The one gain, Qwen's head (248,320 x 2,560) and its MTP shortlist at 4 waves
(128 x 4 x 4: 2.47-2.62 -> 2.30-2.40 ms, ~0.7% of a decode token): its error 2.2 -> 4.3 u|wx| (4 waves, each a run
twice as long), as DeepSeek's q_b's 1.4 -> 2.9 that 0.5.x turned down - not taken, the operator's call: the error,
not the bound, is the bar. U alone changes no bit (128 x 8 x 8 against 128 x 8 x 4, 128 x 4 x 8 against 128 x 4 x 4 on
the head's own rows, 1 and 16 tokens: the same; W is the sums' order), and 128 x 8 x 4 is within the noise of
128 x 8 x 8. So the decode's remaining time is elsewhere: the launches (1,886 a Qwen token, 0.5.1).

**UD-Q4_K_XL against UD-IQ3_XXS on real agent work (2026-11-09, low-power).** The rig replay's 16 points (q4x_bench,
MTP-drafted, 256 decoded a point, each quant as its pack runs it: UD-IQ3_XXS's n-gram table held, UD-Q4_K_XL's
streamed), round 1 whole and 9 points of round 2 (stopped there: the rounds agreeing): prompts 684.5 against 574.5
tok/s (-16%; round 2 -18%), 0.101 against 0.121 J a token; decode 46.1 against 41.5 tok/s (-10%; -11%), 1.661 against
1.831 J; UD-Q4_K_XL ahead on decode at 1 point of 16. Every round-2 run's tokens its round-1 run's. The two quants'
tokens part at the 8th (median): different paths, not a measure of either. Why: a token reads every dense weight and
10 of 512 experts - the dense 80% of UD-IQ3_XXS's bytes a token (4.0 GB of Q6_K / Q8_0) and 76% of UD-Q4_K_XL's (4.83
GB, all Q8_0): its dense alone 0.83 GB more a token, its experts 0.52 GB. So the larger quant's cost is its dense
weights' bytes, and its perplexity no better here. It ships as a pack for whoever wants it (qwen38-ud-q4_k_xl), the
default UD-IQ3_XXS. 0.6.0's idea from this: the dense weights' bits spent better, not added - a Q8_0 / Q5_K mix at
Q6_K's bits a weight, by per-tensor sensitivity (DeepSeek's dense first, as an overlay; its experts untouched).

### 0.5.11: the release run (2026-11-09, low-power)

**The scripts and logs:** ~/bench/h2h-0511 - `suite.sh` (0.5.9's suite: a clean build, CPU, API and installer
tests, every GPU test, the model-based ones again on UD-IQ2_XXS, ASan + UBSan: 65 passed, 2 skipped as 0.5.9's -
test_forward_gpu and test_overlay_gpu, no oracle dump on this box), `run.sh` (0.5.9's run.sh, x2.sh and follow.sh in
one, gated on low-power: DeepSeek against Maya 1.1.57 - pulled to 0065548, its DeepSeek engine one test file past
1.1.56, rebuilt and calibrated - on UD-IQ1_M, UD-IQ1_S and UD-IQ2_XXS, two rounds, the order swapped in round 2,
every run's SSD bytes (disklog.sh, runs.csv); agents (UD-IQ1_M) under tools/power.py; perplexity; then Qwen against
llama.cpp 7d7f028, unchanged since 0.5.9), `rerun.sh` (a third Qwen round, llama.cpp first, and MTP untraced). Each
engine set up as its own setup does it; the box at low-power throughout (profile.txt).

**What the numbers mean, and what moved them:**
- **the bits:** every DeepSeek answer hashes as 0.5.9's (plain and drafted, every quant), every perplexity is
  0.5.9's to the last digit (DeepSeek 2.4579 / 2.5006 / 2.4492, Qwen 2.7143 / 2.2732), Qwen's ids the same.
- **MTP traced is slower:** run.sh ran the MTP bench with Q4X_BENCH_TRACE (to see the drafts the same run to run:
  four runs, 41 rounds and 59% accepted each) - the trace copies and hashes a round's logits on the host, 36.9-39.0
  tok/s. Untraced (rerun.sh): 45.59 / 45.47 / 45.45, the drafts the same.
- **a mutant spun beside Qwen's round 1:** the #25 audit's mutation run (after DeepSeek) had a mutant that made
  tokenizer_defuse loop forever - test_tokenizer at 100% of a core for 11 minutes, through osmos's round-1 Qwen runs
  (caught: killed; the harness timed out its tests after). round 1 was still osmos's fastest round: the box's own
  drift (both engines' round 2 ~4% under round 1) was larger than that core.
- **spread round to round** (max - min over the mean): osmos's decode 0.2-0.4%, llama.cpp's 1.7% plain and 19% at
  16K; prompts up to 7% (osmos), 18% (llama.cpp, its 2,048-token prompt at batch 4,096: 587 / 457).
- **Maya's SSD a token** as 0.5.9's: its steady decode's read rate (10-second windows of disk.csv inside its runs:
  1.5-1.6 GB/s plain at 8.9 tok/s, 1.8-1.9 drafted at 9.9) - ~0.17 / ~0.18 GB a token; osmos's over its exact
  decode windows, 0.064 / 0.082.
- **perplexity labels:** 0.5.9's README had llama.cpp's cache types swapped (its logs: K (f16) 2.7169 / 2.2718,
  K (q8_0) 2.7110 / 2.2693; qwen_dump's q8_0 run also turns on flash attention).
- **the profiles:** at low-power the agents bench is 20% slower than 0.5.9's at performance (485 against 405 s) at
  half the energy an answer token (3.42 against 7.03 J, 56 against 104 W). Qwen's decode is the same at both
  (26.5 / 45.5 against 27.1 / 45.6): it is bound by memory bandwidth, which the cap doesn't lower - its plain ceiling
  from bandwidth is ~38 tok/s, so the bytes moved, not the clock, are what's left.

**DeepSeek's decode, profiled for idle time** (rocprofv3, UD-IQ1_S plain, low-power, 18.2 tok/s): 1,189 dispatches a
token; the dense matmuls 25.8 ms (203 a token, ~127 us each, near bandwidth), the experts' int8 lane ~13 ms (gate /
up 8.0, down 5.3), ~300 small kernels ~1.2 ms. Little idle to take back (perhaps 1-2%): a few large bandwidth-bound
kernels, not Qwen's many latency-bound small ones. The SSD's lever, the guess, lost drafting 9.9% (24.90 -> 22.43,
IQ2_XXS) for plain's +1.9-3.5%: kept off. So 0.5.11's DeepSeek work stops there; 0.5.12 measures a token's joules
first (DRAM bytes a kernel, SSD waits in a verify).

### 0.5.11: a tool call DeepSeek's parse takes, and a refused one loud (#25, 2026-11-09)

**The report** (issue #25, a second gfx1151: 0.5.3, UD-IQ1_S, sampling on): an agent's turn ended on a calls block
whose first invoke was empty with a blank line in it (`name="mcp">\n\n</｜DSML｜ invoke>`). chat_parse refused it,
and osmos-api answered the block's markup as content, finish "stop", no tool calls - a client can't tell that from an
answer, so the agent sent the turn again: 174 identical calls before it gave up.

**The parse was not the reference's.** encoding.py's checks between tags are exact (`'>\n'`), and the port's were
too. But its two regexes end in `$` - an invoke's name line `^\s*name="(.*?)">\n$`, a parameter's `...(.*?)<$` - and
Python's `$` (no MULTILINE) matches at the end or before one newline that ends the text. The port compared the last
bytes, so it refused one trailing newline the reference takes. `tail_at` is `lit$` as Python reads it, at both. The
port takes no more than the reference does: a second blank line, a blank line between invokes, after a parameter,
before the block's end, a trailing space - each refused by both.

**A refused block is an error** (osmos-api): a completion out of the format still goes out as its text (a thinking
answer with no `</think>`, a run cut by max_tokens - its finish "length" says so), but one whose turn ended (finish
"stop") with a calls block (the dialect's marker: DeepSeek's `<｜DSML｜ calls>`, Qwen's `<tool_call>`) its parse
refuses is a 500 with the parse's why, a stream's error event (no [DONE]) after what streamed before the block.

**And nothing else out of the format** (an audit of every path a completion takes to the client, the same day): a
completion the parse refuses with no calls block went out as its text too - a stray `<｜DSML｜ invoke>` with no
`calls` around it, `</think>` or a BOS in the answer (streamed live: the stream held back only the calls block's
start and the EOS), and a turn ended before `</think>` (an empty answer, finish "stop"). Now any completion whose turn
ended (stop) and that its parse refuses is the error; the stream's marks are the phase's end, the EOS and the texts
the parse refuses (chat_refused, qchat_refused - one list, the parse's), and at a refused text what could still begin
a marker before it is held too (`｜DSML｜` is a token of its own: `\n\n<` came before it, then ` calls`). cut by
max_tokens, a completion's text still goes as it is, finish "length". the servers log no prompt or answer.

**A client's text can't forge a turn.** the prompt is rendered to text, then tokenized with special tokens matched
(as llama.cpp's server and HF tokenizers do by default): `<｜User｜>` in a tool's result was the role token - 11 of
them in a test request whose template put 2. A special token now only where the template put one, and no render is
changed: the request is copied with every string and key defused (`tokenizer_defuse`: at each special token's text,
the longest first, one bit of its first character's last byte - `<` to `=`, `｜` to `｝`: a byte's length and JSON
escaping kept) and rendered again - the shape. `tokenizer_encode_shaped` cuts the shape into special tokens as encode
does and tokenizes the text's own bytes between them, nothing matched there. It refuses (the request a 400) a shape
that is not the text defused: a byte apart by more than one bit, or a special token the text doesn't hold there. A
call's arguments as a JSON string: DeepSeek's template decodes it (twice at most, as encoding.py does), so an
escaped `\uff5c` in it is the token's text once decoded - the copy holds its object, decoded and defused (Qwen's
request decodes its arguments as it reads them). no special token's text in a request: the one render, encode's ids
as before (test_api: the Qwen prompt the template's own ids). user-defined tokens (`<think>`, `｜DSML｜`) were matched
even with parse_special off - the shape is the way both kinds are left out.

**Tests:** tests/fixtures/chat.jsonl gains the reference's verdicts on ten completions (gen_chat_fixtures.py: a
case it raises on is `refuse`): the issue's, a blank line before a parameter, a parameter's `<\n`, and seven it
refuses. test_chat: each parsed the same message or refused. tests/api: the issue's block read as two calls
(`mcp {}`, `mcp {"search": "fl"}`); a refused one a 500 and a stream's error, no markup sent; cut by max_tokens
still "length"; out of the format with no block still its text; Qwen's `<tool_call>` with no `</function>` a 500.
test_tokenizer: a client's text holding control and user-defined tokens' text, overlapping and back to back, between
a template's, on both tokenizers - defused it holds none; shaped, its ids the template's specials alone and the
text's bytes back; a shape the same as the text encode's ids; a shape not the text defused, -1. tests/api: special
tokens' text in every place a client's string lands (system, user, an assistant's content, its call's arguments as
an escaped JSON string, a tool's result, a tool's description and its parameters' names) the same special tokens
as without it, DeepSeek's and Qwen's; out of the format and the turn ended (no `</think>`, a DSML invoke with no
block, `</think>` or a BOS in the answer, Qwen's `<|im_start|>`) a 500 and a stream's error with none of that text
streamed. Mutants (no newline allowance, two, the old end checks, any last byte; any finish, no calls check, a stream
as a 500, the why dropped; no flip, the shape's own check, its special check, raw from the shape, user-defined not
special, the arguments not decoded, the keys or the tools not defused, never shaped, an error at length, no flush at
length, the refused texts not held, no back-off before one, the held bytes counted as sent) each fail a test. one
mutant lives, as it should: the lead byte flipped in place of the character's last one defuses these vocabularies'
tokens too (`<`, `｜`'s 0xEF to 0xEE); the last byte is kept because a lead byte's flip can make invalid UTF-8 (0xEC
to 0xED, the surrogates' range) where a continuation byte stays one.

**And one older bug, found by the new test:** at a cut (a calls block, now a refused text) the stream counted the
bytes it held back before it (whitespace, a marker's start) as sent, so a run cut by max_tokens past that point lost
them from its flushed text: its stream's content no longer the whole answer's. now only what went out is counted.

### 0.6.6: the reference, and how a quant is scored (design, 2026-11-11)

until now a quant was scored against another quant: perplexity on four texts and the log-probability a token against
evo-a's (scratch compare.py), the candidates chosen on the texts they were then reported on. a distance from the model
itself was the oracle's 32 positions (maya's), too few to rank packs that differ by 0.01. from Local Code's notes
(drawthingsai/local-code-community, Apps/LocalCode/DDDoc/RoutedExpertGainCorrection.md: their 2-bit quant's experts
shrink ~11%, a gain a layer fixes 0.463 -> 0.390 KLD) three things are taken: a reference that is the model's own
weights, the KL divergence over the whole vocabulary as the measure, and a protocol that keeps choosing and
reporting apart.

**the reference.** a DeepSeek GGUF (evo's gguf-a: its F32 and BF16 tensors already the originals') with an overlay of
the originals (~/Models/ds1017/ref-bf16, nine shards; 6 + 9 files, under WEIGHTS_MAX_FILES):
- the routed experts as deepseek-ai stores them: E2M1 codes two to a byte, an E8M0 scale every 32 inputs - MXFP4 as
  ggml lays it (tools/convert/ds4_experts_mxfp4.py), no value changed (on a real expert, gguf-py's decode and the
  FP4 table bit-identical). 296 GB, by range from the repo. MXFP4 is now a GGUF file's type and the prompt matmul's
  (decode_h's generic F16: every value exact while 2^(e - 128) x 12 is a normal f16 - the experts' e 119-123);
- the dense weights BF16 (tools/convert/ds4_ref_dense.py): each FP8 original (E4M3 x a 32 x 32 block's UE8M0) exactly,
  the head and the embedding as stored; the attention's wo_a Q8_0 (attn_output_a: mm_group alone, no BF16 path) - the
  reference's one approximation. a first reference had every dense tensor Q8_0: 0.0081 KLD from this one (top-1
  98.1%), 3-6% of the packs' - so not it;
- the arithmetic osmos's: the prompt's path (F16 activations into the matmuls, F32 sums), the same step for every
  run. deepseek's own inference quantizes activations to FP8 a 128; the reference does not - its distance is the
  weights' alone, as every candidate's run shares the rest.

**the measure.** tools/bench/kld: the reference's run writes each scored row's log-probabilities (F32, the whole
vocabulary: 10,240 rows 5.3 GB); a candidate's run reads them and scores KL(reference || candidate) a row in double,
its top-1 agreement (argmax, the lowest id among equals) and its next-token NLL; DUMP keeps a record a row.
tools/bench/kld_compare.py: runs paired against a baseline - the mean KL and its standard error, median, p99, top-1,
perplexity, and the paired difference a row with its standard error and the two halves' means (a difference the
halves disagree on is not acted on).

**the texts.**
- **wiki10k** (~/bench/osmos-eval/wiki10k.txt): BOS then the first 10,239 tokens of WikiText-2 test (the old
  wiki2_eval's text: the same tokens after the BOS), five steps of 2,048.
- **rig hold-out** (~/bench/osmos-eval/private: the operator's sessions, scrubbed as calib_rig.py scrubs, local only,
  never committed or uploaded): four whole sessions of 16,384 tokens - none of the 78 sessions calib_rig.py took
  (counted: its eval the first 4 by hash, its calibration through index 77) - each with a mask, 1 for the assistant's
  tokens (after <｜Assistant｜>, through its <｜end▁of▁sentence｜>): 27,459 scored. the rendering is the last turn's
  view (earlier turns' reasoning dropped, as the template does).

**the protocol** (the rules that make a number worth acting on):
1. wiki10k's rows 2,048 .. 10,239 are the **working rows**: every choice is made on them (a format, a gain, a plan).
2. its rows 0 .. 2,047 are the **dev rows**: scored once per final candidate, never searched over.
3. the **hold-out** runs once, on the finalists of a release, never to choose between variants.
4. anything fitted (a gain, a rounding's Hessian) is fitted on calibration text disjoint from all three, and each
   checkpoint gets its own fit: a requantized bank invalidates a gain.
5. a release's quality line is the dev rows' and the hold-out's KL with their standard errors, beside the size.
6. the reference's own floor is reported once, beside them: run twice it is the same bits (KLD 0, top-1 100%); its one
   approximation, wo_a's Q8_0, is not measured apart (no BF16 path); a reference with every dense tensor Q8_0 sat
   0.0081 from it.

**measured (2026-11-12, the reference above; working rows 2,048 .. 10,239 of wiki10k; the hold-out's 27,459 rows).**
the reference's passes: wiki10k 166 s (ppl 1.7429 - 296 GB of experts a step, the GPU's 80 GiB and the page cache
holding most, ~190 GB a step from the SSD at its ~6 GB/s), each 16,384-token session 269-285 s; its log-probabilities
5.3 GB and 14.2 GB on disk. a candidate's run 54-91 s.

| pack | wiki KLD | +- | median | p99 | top-1 | ppl | hold-out KLD | +- | top-1 | ppl |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| UD-IQ2_XXS | 0.1255 | 0.0048 | 0.0014 | 2.24 | 92.38% | 1.8905 | 0.0361 | 0.0012 | 93.17% | 2.5029 |
| UD-IQ1_M | 0.1895 | 0.0070 | 0.0038 | 3.27 | 90.32% | 1.9395 | 0.0479 | 0.0011 | 91.88% | 2.4770 |
| UD-IQ1_S | 0.2592 | 0.0082 | 0.0073 | 3.96 | 88.07% | 2.0577 | 0.0664 | 0.0011 | 90.47% | 2.4918 |
| evo-a (UD-IQ1_M, its expert downs of layers 20-39 Q2_K from the originals) | 0.1741 | 0.0065 | 0.0031 | 2.75 | 90.62% | 1.9118 | | | | |
| evo-a + GPTQ dense A (attention, head Q5_K) | 0.1752 | 0.0064 | 0.0035 | 2.63 | 90.54% | 1.9145 | | | | |
| evo-a + B (A, the shared expert Q6_K) | 0.1766 | 0.0064 | 0.0033 | 2.76 | 90.43% | 1.9143 | | | | |
| evo-a + C (A, the shared expert Q5_K) | 0.1802 | 0.0067 | 0.0033 | 2.83 | 90.42% | 1.9234 | | | | |

paired, a row at a time: UD-IQ1_M - UD-IQ2_XXS +0.064 +- 0.006 (wiki), +0.0118 +- 0.0006 (hold-out); evo-a -
UD-IQ1_M -0.0154 +- 0.0045, evo-A -0.0143 +- 0.0045 (the halves -0.019 / -0.009); against evo-a, A +0.0009 +-
0.0015, B +0.0025 +- 0.0016, C +0.0058 +- 0.0017 (the halves +0.0067 / +0.0050). the dev rows, once: UD-IQ2_XXS
0.145, UD-IQ1_M 0.210, UD-IQ1_S 0.265 - the working rows' order and gaps. what they say:
- **perplexity misranks.** on the hold-out UD-IQ1_M's (2.477) is below UD-IQ2_XXS's (2.503), its KLD +0.012 above
  (20 standard errors); and the down gain below lowered UD-IQ2_XXS's perplexity (1.891 -> 1.880) with its KLD the
  same and its top-1 down. a choice by perplexity would have taken both wrong ones.
- **evo's dense is measurable now.** the old comparison (log-prob against evo-a) scored A, B and C a tie; against the
  reference C's faster shared expert costs 0.006, A nothing. 0.6.7's default candidate is evo-A: closer than
  UD-IQ1_M (-0.014) at about UD-IQ1_S's decode (eval2: 19.0 tok/s, UD-IQ1_S's title 19.5, UD-IQ1_M's 17.6 - to be
  measured interleaved before it is claimed).
- **the agent traces are easier**: a third of wiki's KLD for every pack (the quants lose what the model knows by
  heart first: UD-IQ2_XXS's worst wiki rows are where the reference recalls the text itself - a poem's next line, a
  quotation's next word, a set phrase - tools/bench/kld_tokens.py). Local Code's conversation-trace KLD for
  UD-IQ2_XXS is 0.0344, ours 0.0361: another reference, other traces, the same number.
- **the mean is the tail's**: the median is 1-3% of the mean; UD-IQ2_XXS's worst 1% of rows hold 28% of its KL,
  its worst 5% 65%, its worst 10% 82%.

**the routed experts' gain (Local Code's lgain), measured on UD's banks.** captures (calib.hip: 8,192 tokens of the
public calibration text through UD-IQ2_XXS, every layer) against the original banks, each layer's 32 most picked:
- gate and up: no bias - the quant's output regressed on the original's 0.978-0.984 (Local Code's own 2-bit 0.887),
  the hidden error's best c_gu 0.992-1.006 (layers 0-4), the error moved under 0.5%. UD's imatrix scales fit.
- down: UD's IQ2 downs overshoot - c_d 0.930-0.958 (IQ2_XXS / IQ2_XS / IQ2_S), IQ3_XXS 0.973-0.982, Q2_K 0.989, the
  experts' spread 0.002-0.008; the down's own error -6% at its c_d. baked into UD-IQ2_XXS's downs' f16 scales (39
  tensors, every other byte the quant's; layer 21, whose down error is 3e-5 at its most picked experts, left out):
  wiki +0.0007 +- 0.0018 - nothing. Local Code's warning measured: the down's overshoot answers the gate and up's
  2-4% smaller hidden; fitted on the reference's hidden it corrects what the model does not see. a fit on the quant's
  own hidden is 0.6.7's, inside evo's build, where the quantizer is ours.

the tools: tools/convert/ds4_experts_mxfp4.py and ds4_ref_dense.py (the overlay from deepseek-ai's files: the dense
shard rebuilt byte for byte), tools/bench/wiki10k.py (the text, token for token), kld.hip, kld_compare.py,
kld_tokens.py. the hold-out's sessions are the operator's: built from his rig sessions (the 78 calib_rig.py took left
out), local only.

### 0.7.2: IQ1_S's f16 decode (2026-11-13)

**why IQ1_S.** the expert decoders at 1-16 tokens an expert are decode-bound (the kernel pass, 0.6.x): IQ1_S ~60 GB/s
through mm_group against IQ2_XXS's ~115 - the slowest a value (~307 Gvalues/s against ~446). decode_h<kIQ1_S> took the
generic path: a value decoded in F32 (a signed byte, + delta, x dl), then f16. **the fast path** (kernels/quant.h
iq1_h): a value is dl (g + delta), g of {-1, 0, 1}; g + delta is k/8 (k of 1, 7, 9: 4 bits) and dl an f16 times an odd
1..15 (15 bits), so each product is exact in F32 and rounded once - a chunk's 8 values are three f16 values, made
once, each value's bits copied by v_perm (a grid byte c's half offset (c << 1) & 6). decode<T>'s bits
(test_quant_gpu, 3,670,016 IQ1_S values); mm_group's IQ1_S +6-10% (ds_small, interleaved, low-power); IQ1_M has the
same math but no model here holds it (no reference): its generic path kept.

**what holds IQ1_S, still** (rocprofv3 counters, mm_group, the same shapes): after the fast path IQ1_S executes
IQ2_XXS's VALU (9.79e10 against 9.55e10) yet takes 58% longer - its VALU busy ~29% against ~45%, L0 misses 17%
against 12%. **measured away again: the grid at 2 bits a value** (4 KB, not 16: a field sign-extended is the value, its
f16 offset the field doubled) - no gain on mm (57 against the fast path's 60) or mv (the same): the table's size is
not it. the next look is per-instruction stalls (a thread trace); the suspect is IQ1_S's sub-word loads (a byte and an
unaligned u16 a chunk from a 50-byte block).

**the NPU at low-power** (spikes: ~/bench/npu-072): Qwen UD-IQ3_XXS's 8K prompt, two rounds - GPU 859 / 855 tok/s,
0.05 860 / 859 (0.085 against 0.087 J a token), 0.10 neutral, 0.15 -5%, 0.35 -17%: the package's ~74 W shared, the
NPU's watts the GPU's. UD-IQ1_M (100 GiB, 16K): 0.10 +1.5%, 0.15 0 to +2.5%, 0.25 -5% (the GPU idle 1.3 s on the
NPU). osmos-evo-A (auto, 64K): 0.15 +2.8% at 8K (535-536 against 519-523), the GPU never idle on it - its Q2_K-down
layers 20-39 have no NPU kernels, so the NPU's work is less. the NPU's own power mode (xrt-smi --pmode performance)
changed nothing (the host's wait 3,838 ms against 3,808): the package bounds it, not the NPU's clock.

### 0.7.1: an audit of the runtime (2026-11-13)

**how.** five reviews of the code, a layer each (osmos-api; the text layer; serve, slots and the protocol; memory and
the runtime; facts kept in two places), every finding a concrete input and reproduced before it was fixed - each fix
its test first, the test failing on 0.7.0. beside them, the real server driven with replayed rig sessions
(`~/bench/audit071/drive.py`, local: the sessions are the operator's): a point a session cut at one of its assistant
turns, the tools rebuilt from the calls it made, and every check an invariance - the same request twice, streamed
against whole, a client cut mid-stream then the request again, max_tokens 23 a prefix of the whole, two at once each
its solo answer, and the next turn on the model's own answer warm, after a restart on the same slot folder, on an
empty one, and past the RAM's cap (evicted, taken back).

**what the replay showed.** Qwen: every check, every path, the same bits (12 points: the turn reusing 2,116 of 2,314
tokens, the same turn taken back from the folder, the same turn read from token 0 - one answer). DeepSeek: every
check within a path; across paths the documented split (0.5.x, "a prompt step and a decode step are two
computations") - a turn read whole answers alike every time (fresh = evicted, 12 of 12), a turn continued after its
earlier answer was decoded answers otherwise (warm = fresh on 4 of 12, restored on 5). each path deterministic; which
one a request takes depended on what came before it.

**the fix (the operator's choice of three: document it, make decode a prompt's math, or read a decoded answer
again).** two halves. (1) a prompt's steps take the large steps' math at any size: osmos_read sets the forward's
`reading` (fwd_small: the lane's int8 experts only for a decode or a verify under n_experts / n_used tokens) - a
short read after a reused prefix had taken the lane's, so a prompt read in pieces from a reused point was not the
bits of one read whole. test_batch_gpu's two kinds stand: small steps (1-16) alike among themselves, large ones
alike among themselves, never across. (2) osmos-serve keeps each conversation's state at its prompt's end (conv.c's
snapshot, ~2.5 KB a DeepSeek token, in RAM); a later turn goes back to it and reads the earlier answer again as part
of its prompt, never continues on its decoded state; the slots keep prompt states alone (SEQ_STATE_VERSION 2: 1's
held decoded answers, not taken back). its cost a turn: the earlier answer's text and calls read again (the template
drops earlier reasoning without tools) - 22 tokens on each of the replay's turns, cached 14,440 of 14,650 against
14,462. a snapshot refused for memory: that turn continues on its decoded state (a NOTE) - never the whole
conversation read again. after: warm = restored = fresh = evicted on 12 of 12. Qwen: no read hook (its small and
large steps one math), unchanged.

**the classes found** (CHANGELOG.md has each): an answer the server gives that a client can never send back (the
image placeholder; `Infinity`), refusals that reach a client as a reset, a client gone that is never seen, state lost
on a stop, structure a client's string can forge (Qwen's `>` after a name), text cut at a NUL, a quadratic merge, a
failed warm start that held its pins, a heap overrun on a short shard name, and facts kept twice that had drifted
(CI never ran the Qwen tests; a Python type table short two types; two quantiles; a timer through a sweep).

### 0.7.0: the NPU beside the GPU in a prompt's routed experts (2026-11-13, performance)

**what it does.** Strix Halo's NPU (XDNA2: 8 x 4 AIE2P cores) takes a fixed share of a prompt step's routed-expert
parts - an expert's gate, up and down for 128 of the step's tokens that picked it - while the GPU runs the rest of
the layer's. decode is the GPU's alone: bandwidth-bound, and the NPU beside a decode costs it ~12% (the memory
shared). opt-in: `--npu <dir>` (osmos-serve), `npu` in osmos.json, `--npu` at install (the kernels a release asset a
model: osmos-npu-ds-<ver>.tar.gz, osmos-npu-qwen-<ver>.tar.gz). the full record: spikes/npu/RESEARCH.md.

**the kernels** (spikes/npu/fused/fused_ds.py; tools/npu/build.sh compiles and checks each against its model's own
weights): the GGUF's blocks read as laid out, decoded on the cores into bf16, A (the tokens' rows) as bfp16 (blocks of
8, a shared exponent - the engine packs it on the GPU, npu_pack_a), sums in f32. gate and up one launch; the down its
own. formats: DeepSeek IQ2_XXS, IQ1_S, IQ2_XS gate / up; IQ2_XXS, IQ1_S, IQ2_XS, IQ2_S down. Qwen IQ3_XXS, IQ2_S gate /
up; IQ4_NL down (its K 640 in 128-value halves). each correlates 0.99997-0.99999 with its exact product. a part costs
0.5-1.6 ms on the NPU at DeepSeek's shapes (4-7 TFLOP/s against the GPU's ~27 on them), 0.13-0.71 at Qwen's (a
Qwen part ~60 us on the GPU): a share past the two's balance puts the NPU on the step's critical path. what bounds the kernels:
the A stream into each core (a no-work run as slow as a full one) - a broadcast A cut DRAM's reads; a token-split
tiling (A once a matrix) traded it for a 4x decode and lost (2.8 ms).

**zero copy.** XRT buffer objects over memory the GPU already has: the expert cache's host pages (HIP-registered,
userptr BOs - a sub-BO a launch, 0.12 us), hipMalloc'd A and outputs (dma-buf exported, imported). the NPU writes
its rows where the GPU reads them: ga / up before the swiglu, the down's rows before the sum. each kind's parts packed
on the stream, an event; the host waits for that event alone, launches the NPU's parts (queued: 902 us a launch
against 1,463 one at a time) and waits for them while the GPU runs its own; then queues what reads the NPU's rows.

**which parts** - by the routing alone, so a prompt's bits are the same each run, and its own identity
(forward / q4x identity hash the share: another share's states another forward's). DeepSeek: floor(share x pairs /
128) parts, the experts with the most rows left first (fwd_npu_pick). Qwen's tables are built on the GPU
(q4x_expert_tiles): npu_select_q4x takes the first whole 128-token entries of the 128-token run in table order,
zeroes their counts (mm_group skips them) and writes the parts for the host; an IQ2_S layer's share scaled by its
cost (742 / 420 us a part: flat, 0.10 ran 925 tok/s against 958 scaled).

**measured** (8K prompt, performance, interleaved rounds, evictions checked - 0.6.10's lesson):

| | GPU | share | NPU | |
| --- | --- | --- | --- | --- |
| DeepSeek UD-IQ1_M (dbench, 106 GiB) | 626 | 0.10 / 0.15 / 0.20 | 641 / 642.5 / 635.5 | +2.6% at 0.15 |
| Qwen UD-IQ3_XXS (q4x_bench, 4K steps) | 929.9 | 0.05 / 0.10 / 0.15 | 954.8 / 947.1 / 919 | +2.7% at 0.05 |

the defaults those (OSMOS_NPU_SHARE_DS 0.15, OSMOS_NPU_SHARE_QWEN 0.05). the distance: DeepSeek's NPU KL against its
GPU-only run, paired (0.6.6's protocol), UD-IQ1_M wiki -0.0095 +- 0.0021, hold-outs -0.0008 .. +0.0005, osmos-evo-A
+0.0001 +- 0.0013 and -0.0001 .. +0.0011 - within the noise of another rounding. Qwen's against its own GPU run (0.6.9's
262K references): wiki 0.0120, hold-outs 0.0024-0.0043 - a third of 0.6.9's 512K against 262K.

**the bug that a bench could not see.** Qwen's down reads the swiglu's x16 - mm's tiled f16 (16 x 16 fragments,
mm::x16_at), not rows. packed as rows, the NPU's down took the wrong values: wiki ppl 2.34 against 2.04 - while every
bench's ids matched (decode is the GPU's). a check mode (the NPU's rows into scratch beside the GPU's, compared a
layer) found it in one run: gate / up 0.99994, the down 0.01. the pack test had encoded the same wrong layout; it now
packs mm's own. a speed A/B is no check of a prompt's bits: the KL is.

**the release's numbers** (README, at performance): ~/bench/rel-070/run.sh - 0.6.10's suite (dbench, Maya's
--bench, agent_bench.py, q4x_bench, llama-bench, apibench.py against Strata), each prompt run GPU-alone and with the
NPU interleaved twice, and the agents and osmos-api with it once; its logs beside it.

**measured away:** a packed IQ2_S grid and a vectorized index path (no gain); the token-split tiling (above); batching
launches into one (they overlap queued); one xclbin for both kinds (a core's program 11.5-13 KB of 16, the kinds' row
counts 24 and 16).

### 0.6.10: the GPU's queues evicted - why 0.6.9's lend went (2026-11-12, low-power)

**the symptom.** the same build's 8K prompt (UD-IQ1_M, dbench, 106 GiB) ran 553-558 tok/s in some runs and 420-498
in others, the slow ones in no order. rocprofv3, a slow run against a fast one: every kernel's median the same, but a
few launches of any kind 100-900 ms long (a group_kernel of median 3.9 ms took 2,192 ms) spread over the step - the
whole GPU stopped, not one kernel slow. the KFD counts such stops a process: `/sys/class/kfd/kfd/proc/<pid>/stats_*/
evicted_ms` (its queues evicted - stopped while the driver revalidates the process's GPU mappings). sampled every
0.25 s, the change inside dbench's prompt window, four runs: 468 / 1,400 / 2,312 / 3,732 ms evicted at 556 / 531 /
505 / 463 tok/s - the slow mode. pages migrated in each run (/proc/vmstat pgmigrate_success) 150K-400K: the kernel
compacting.

**what set it off.** the lent step: the cache's tail unregistered and dropped (MADV_DONTNEED), a 4 GiB block
hipMalloc'd, and both put back at the next short step. measured (106 GiB, three runs each, ms evicted in the prompt):

| | tok/s | evicted |
| --- | --- | --- |
| 0.6.9's lent steps, THP on (the box's "always") | 419-559 | 240-5,192 |
| lent, THP off for the process (prctl PR_SET_THP_DISABLE) | 541-544 | 620-680 |
| lent in place (the step's buffers the cache's own registered pages: nothing given back) | 517-519 | 60-104 |
| fixed (buffers of its own), THP on | 563-571 | 0-212 |

so the churn - not THP, not the cache's pages - is what evicts; in place it stops, but there the step runs ~9% slower
(0.6.9's finding about registered memory holds for a real step, though tools/bench/hostbw.hip's streams - write,
read, read-write over 4 MiB-1 GiB windows - run as fast on registered, hipHostMalloc'd non-coherent and coarse-grained
locked memory as on hipMalloc's: what a step does to its buffers is not a stream). measured away: pinning the cache's
pages long-term (io_uring's registered buffers, which compaction skips) - the evictions the same, so the migrated
pages were not the cache's; THP off - steady, but the lend's own invalidation then costs ~650 ms a prompt.

**the choice** (auto-sized, an 8K prompt + 128 tokens, two rounds, every stream the same):

| steps | budget | 8K prompt | decode | evicted |
| --- | --- | --- | --- | --- |
| 8,192 lent (0.6.9) | 106.99 GiB | 517 / 550 | 14.9 / 15.0 | 1,544 / 488 ms |
| 8,192 fixed | 103.87-103.89 | 574 / 575 | 14.6 / 14.6 | 12 / 0 |
| 4,096 fixed | 106.71-106.80 | 548 / 548 | 15.0 / 15.1 | 8 / 8 |

4,096 fixed: lent's best prompt, steady, decode level, 0.2 GiB of budget. the lend's code is gone (each change 0.6.9
made to arena, pool, membrane, host_slots and the forward its own: back to 0.6.8's). the NPU A/B that found this (0.7.0)
had read the slow mode as the NPU's cost: no A/B of a few percent means anything while the queues are evicted - read
evicted_ms before trusting one.

**Qwen's context.** one, 512K (YaRN, factor 2), for both Qwen packs: 0.6.10's perplexity at 512K the native 262K's.
the BF16 reference (0.6.6's protocol for Qwen) did not run: llama.cpp maps the 330 GB with mmap forced (#28160 turns
it off on iGPUs; llama_ref now forces it) but then computes on one CPU thread (a 2,048-token step >15 min); copied,
it needs the RAM. it waits for osmos's own Qwen streaming (0.6.11).

### in progress: Inkling-2-Small, the third family (branch nvfp4, 2026-11-12)

thinkingmachines/Inkling-2-Small (Apache 2.0, public 2026-11-12): 594B total, 17B active, 48 layers, every one MoE
(384 experts, 8 a token, no shared expert), 40 sliding (a window of 1,024) and 8 full (5, 11, .. 47), GQA 48 / 8 of
128, no RoPE. trained in NVFP4; its experts shipped NVFP4 (layers 0-39) and MXFP8 (40-47), everything else BF16.
the aim: a pack of evo-A's shape - friendly expert types (IQ1_M gate / up, Q2_0 / Q2_K down; 40-47 more bits),
GPTQ'd dense at Q6_K / Q5_K - ~2.0 bpw, 140-150 GB, scored against the reference as 0.6.6 scores DeepSeek's.

**the reference** (tools/convert/ink2_ref_gguf.py): the checkpoint as a GGUF, no value changed - 1,344 tensors, 393
GB in 9 shards. the experts NVFP4 (ggml 40) with a scale an expert beside them (amax / 2688: each expert's decoded max
its amax), or MXFP8; gate and up split from w13 (gate rows even); keys llama.cpp's way under inkling2.* (geo.c). what
the code implements is asserted, not written (the sliding layers' heads the full ones', no q / o bias, the value norm
unweighted, the router's bias for the pick alone). **the oracle** (ink2_oracle.py): transformers' own inkling2 layers
(its main from 109a7d19bf), a layer at a time, only the experts decoded by us - against transformers' whole forward on
a small random Inkling2 (test_oracle.py): max |dlogp| 8.6e-6, top-1 100%.

**done** (host-tested; the kernels' first build is the Halo's):
- the types: NVFP4 decode / mv / mv_tok / mm (decode<kNVFP4>: ggml's - E2M1 doubled under half the UE4M3 scale;
  exact in f16), MXFP8's mv / mv_tok / mm (Inkling's values exact in f16: checked an expert at conversion). tuning
  not measured (Q2_0's; MXFP4's).
- osmos/ink2/weights.h: the geometry and every tensor's role (src/ink2/geo.c, weights.c), an NVFP4 expert tensor's
  scale claimed by its type; test_ink2_weights on the small reference (OSMOS_TEST_INK2).
- the kernels' cases (tools/convert/ink2_cases.py, ~/osmos-oracle/ink2-cases, 0.8 GB): each new op through
  transformers' own module at the real sizes, its inputs, stages and output as QDMP files (q4x_ref.h's ref_read) -
  layer 0's attention and layer 5's at positions 0 and 300,000 (1,088 tokens: past the window and the extent; from
  the projections' rows to before o_proj), the post-attention conv, attn_res (1 and 3 queries over 1 and 8 blocks),
  the router, the SwiGLU, the logits' softcap, 16 NVFP4 experts as a GGUF of the converter's bytes. seeded, scaled to
  put 37-52% of q, k and rel past their clips; every 8th row past 1,024 flat (q, rel zero) so the window's edge is
  seen. tools/convert/test_cases.py: the formulas again in float64 from the files alone, every case within 8.3e-7 of
  transformers - and each of these breaks caught: either conv's taps reversed, the sink dropped, tau dropped, an
  expert's scale dropped, the bias in the weights, the window or the extent off by one, causality off by one.
  the conventions (test_cases.py's docstring): a static conv's tap taps-1 the current token, a dynamic conv's tap 0.

**the forward, op by op** (transformers' modeling_inkling2.py the definition; what exists, what is new):

| op | osmos | new |
| --- | --- | --- |
| dense matrices | mv / mm | - |
| experts | q4x_expert_bounds / tiles, mm_group | NVFP4's scale: gate and up's outputs by scale[e] before the activation, down's weight w x scale[e] in the sum |
| embedding + its norm; v's norm; attn_res's norm | ops_embed; ops_rms (no weight: unweighted) | - |
| router: sigmoid, the bias for the pick alone, normalized x 8 | ops_router (sqrt softplus) | its sigmoid |
| softcapped SwiGLU: 4 tanh(g / 4) sigmoid(g) 25 tanh(u / 25) | q4x_swiglu | a kernel |
| attention: GQA 6:1, sigmoid gate on its output | q4x_attn (the gate, GQA) | the relative bias (a head's 16 states . proj[d] at distance d < extent), a sink logit a head a token, the window, q's scaled L2 clip and k's, the full layers' log scaling of q and r (1 + 0.1 ln max(1, (pos + 1) / 128000)) |
| short convs (k, v, after the attention, after the MoE) | q4x_conv (silu, no residual) | no silu, (conv + x) / sqrt(taps + 1); the full layers' k / v conv dynamic - taps static + a projection a KV head a token, / sqrt(2 taps + 1) |
| attn_res: a learned query over the block states (normalized: keys and values) | - | a kernel (<= 9 states a token; a full layer's 3 queries) |
| logits: 30 tanh(l / 30), the 200,058 real tokens | - | small |

a sequence's state: the KV cache (the sliding layers' last 1,024; the full layers' all), four convs' last 3 inputs a
layer, nothing of attn_res's (a token's block states its own). the drafter (mtp.*: DSpark, 5 layers, 7 tokens a step)
after the main model.

**the engine** (2026-11-14; osmos/ink2/forward.h, src/ink2/hip_forward.c, hip_seq.c). ink2_run's math a step at a
time: the dense weights resident (~6 GB), the routed experts the membrane's units (warmed an expert of every layer at
a time, the room the budget's), each distinct pick read once for its tokens (mv_group_tok, mm_group since "a prompt's
steps on mm" below; ink2_swiglu_rows, ink2_moe_sum: the bits of a pick at a time). a sequence's rows are tails - each
full layer's keys and values to its position, each sliding layer's last window - 1 + 15 (its keys handed in from a
tile's start), each layer's four convs' last 3 inputs - each kept INK2_MAX_BACK rows past what the next token reads
and moved to the front when full (cap 2 keep + a step's: the move's halves apart). nothing is recurrent, so a rollback
is the bits of never having run the tokens, a mark the windows and convs (~330 MB), a save the full layers' rows too.

held to ink2_run (ATTN=fa) on UD-IQ1_S, 2,600 wiki tokens in steps of 200, 64, 7 and 1 (the tails moved at ~2,300):
every row its bits, 11 rollbacks and a save and load the same bits. the first run was not: KLD 1.2e-3, top-1 99.35%.
two causes, both the flash attention's. a sliding window's first tile began at its block's first query's window -
a query's keys cut into other tiles in another block (p's f16 rounding is against a tile's running max); the tiles
now start at a multiple of 16. and **WMMA's sum moves with a value whose p is 0**: a query's own tile holds the keys
past it - the prompt's next tokens in a whole prompt, none in a step that ends at it (a decode's) - and with them
real, not zero, one ulp of the output moved (1,652 of 6.7M values; zeroing K past the query changed nothing, a p row
of zeros left the sum exact). so a row's own tile's p . v is over the values to its key alone (a WMMA a cut, at most
15 a wave a tile; a decode's one). test_ink2_ops_gpu holds 14 steps - chunks, a prompt's tail, single decodes - to
the prompt's bits for each layer kind. a kernel that sums a tile in hardware must not let a masked lane's operand in.

**a prompt's steps on mm** (2026-11-14). the prompt ran on the decode's kernels - the dense matrices mv_run 8 tokens a
launch (each weight read again every 8 tokens), the experts mv_group_tok's entries of 8 - an 8K prompt (ours, ROOM=40,
PROMPT=1) 32.9 tok/s in steps of 512, 43.1 in steps of 2,048. WMMA's sums are no order a VALU repeats (0.5.5's probe),
so a prompt on mm beside a decode on mv would part a token's bits by its step. the rule is Qwen's: **the kernel is the
matrix's, never the step's** - mm (mm_tokens) for every matrix whose type and shape it takes (the experts, the Q5_KR /
Q6_K / Q8_0 dense, the head), the matvec (mv_strided: mv_run's bits, wide tiles past 8) for the F32 router and conv
projections and the BF16 sink; the experts mm_group's at every step (an entry an expert's part of MM_MAX_TOKENS rows,
a launch a run of the same column tiles - hip_ffn.c's tables), ink2_moe_sum their sum in slot order as before. mm's
x16 refuses a value past f16: the step fails, its sequences with it. the drafter keeps the matvec (ink2_mv: a draft is
a proposal). ink2_run MAT=mm runs the same kernels (its experts mm_run at one token) and is the oracle.
- **held** (ink2_engine CHECK=1 against ink2_run ATTN=fa MAT=mm): UD-IQ1_S, 2,600 wiki tokens in steps 1,024, 200,
  64, 7, 1, 2-8 and 512, and in one step of 2,600 (dense past MM_MAX_TOKENS: two x16 chunks); ours (Q5_KR dense),
  1,447 in steps 640 .. 1 and in one - every row its bits, 11 rollbacks and a save and load the same bits. the matvec
  engine against the mm reference: 0 rows its bits, kld 3.9e-3 (the check sees the kernels).
- **what f16 activations cost**: against the reference's wiki10k rows (ink2_run, ours, ATTN F32) kld 0.195613 ->
  0.195863, top-1 85.70 -> 85.54%, ppl 3.6706 -> 3.6713; on the engine's own texts ppl UD 2.6681 -> 2.6682, ours
  2.4763 -> 2.4905.
- **the stream two layers**: an 8K step on mm 194 tok/s, the SSD at 4.5 GB/s and the GPU ~50% busy (7.2 GB/s at the
  warm start) - one layer's stream holds the layer's cold experts until its visit ends, so the next layer's reads
  ahead waited under its kernels. two layers (+3.4 GiB pinned): the GPU ~90% busy, 321-333 tok/s. the read ahead
  named after the layer's holds (DeepSeek's order) 321-333 against 311 before them.
- **the step's size**: a prompt step reads each cold expert once (~100 GB at a 40 GiB room), so its count is the
  prompt's speed - an 8K prompt 115 / 238 / 321-333 tok/s at 2,048 / 4,096 / 8,192, the forward 54.8 / 58.0 / 64.5
  GiB with the room (of 8,192's, the logits' [max_tokens][n_vocab] 6.6 GB, every row kept or not). INK2_STEP_TOKENS
  8,192; osmos-serve's --max-tokens (2,048 by default) still names it.
- **the decode's price**: plain decode (ours, ROOM=40, after a 2,048 step) 5.43 / 5.42 -> 4.75 / 4.76 tok/s. profiled
  (a step's ms, decode steps of 1 and 8): the dense on mm faster (inputs 27.4 -> 23.0, mid 11.8 -> 9.9), the experts'
  kernels slower (121.8 -> 155.5: mm_group at a few tokens an expert against mv_group_tok; IQ1_S's and IQ2_S's mm
  shapes their siblings', never measured), the reads' waits the same (279 / 274). the lever is mm's small-count
  expert tiles (each shape its bits: a pack's references made again).

**the dialect** (osmos-api). the tokenizer: o200k's expression (pretok_o200k.c; the letter classes' case from
unicode_case.h), 242 cases and DESIGN.md's 167K tokens the same ids as the checkpoint's tokenizer.json. the template:
the checkpoint's own (unsloth's GGUF carries a longer reconstruction of a reference server's renderer), 54 chats
transformers' bytes, 15 refused as it refuses. the turn the model writes (read off UD-IQ1_S): blocks under
<|message_model|> - thinking (none at all at effort 0), text, a call's (its name the header, {name, args} the body) -
then <|content_model_end_sampling|>. a block-shaped dialect's header hook says each block's field at a boundary; no
answer-after (a block's end is every block's: the rule would refuse an answer's end of turn). through osmos-api and
osmos-serve on UD-IQ1_S: a streamed call, its result, the answer - the second turn's prompt 155 of 175 tokens cached
(the parsed turn renders to the tokens the model wrote). 3.0 tok/s decode at a 24 GiB room: the speed is next.

**where candidate A's loss is** (its downs IQ2_S in 0-39, IQ3_XXS in 40-47; UD-IQ1_S's IQ3_XXS / IQ4_XS restored a
group at a time, wiki10k rows 2048 .. 6142 against the reference: A 0.31968, UD 0.28536):

| layers | KLD | recovered | GiB | per GiB |
| --- | --- | --- | --- | --- |
| 0-9 | 0.31962 | 0.0001 | 2.7 | ~0 |
| 10-19 | 0.31393 | 0.0058 | 2.7 | 0.0021 |
| 20-29 | 0.31197 | 0.0077 | 2.7 | 0.0029 |
| 30-39 | 0.30755 | 0.0121 | 2.7 | 0.0045 |
| 30-34 | 0.31091 | 0.0088 | 1.3 | 0.0066 |
| 35-39 | 0.31572 | 0.0040 | 1.3 | 0.0030 |
| 40-47 | 0.31335 | 0.0063 | 4.5 | 0.0014 |

the groups add (the five 0.0320 of 0.0343; the halves 0.0128 of 0.0121). the loss is in the middle-late layers, the
first ten none of it.

**the recipe, scored** (wiki10k's working rows; the halves: the sweep's rows, then the ones it never saw): A
+0.0222 (+0.0343 / +0.0100); A with 30-34's downs UD-IQ1_S's again +0.0177 (+0.0256 / **+0.0098**) - the gain all on
the sweep's own rows, fitted to them; with 25-34's +0.0138 (+0.0194 / **+0.0082**, top-1 84.96%), 159.2 GB: real on
the unseen half. its attention and head to Q5_K by GPTQ (32,768 tokens of the operator's sessions through it,
sessions 4-23 of calib_rig.py's 78 - the hold-out none of them; the pack's own values the target, Q6_K / Q8_0):
+0.0152 (+0.0220 / +0.0085), top-1 85.09%, 158.2 GB, ~1 GB less read a token - the finalist, osmos-evo-inkling.

**a decode's attention** (osmos/gpu/ink2_ops.h ink2_fa). one query left a full layer's 8 KV heads 8 blocks, each
every key tile in turn: 51 ms at 64K, 479 at 512K (ink2_fabench DECODE=1). a query's keys are now cut at absolute
multiples of 256 (pos0: key 0's position), each unit its own online softmax folded in order by one fold
(fa_fold_coef): a prompt folds unit by unit in registers, a decode runs a block a unit and KV head and the fold kernel
after - the same units and fold, so the same bits, the split speed alone. with 16-byte f16 loads: 3.6 ms at 64K, 33
at 512K, a sliding layer 0.1 (a token's attention ~33 ms at 64K, ~6 at 4K). the keys and values are cached f16 -
the values ink2_fa rounds them to as it loads - so half the memory (8.6 GB a sequence at 512K) and the same bits.

**the drafter** (src/ink2/hip_mtp.c). the checkpoint's mtp.safetensors, beside its shards' index (neither our
reference nor unsloth's GGUF carried it): DSpark, 5 dense layers (4 sliding), blocks of 8, a rank-256 RNN Markov
head, fed the target's taps - h entering layers 5, 11 .. 41 and the final normed hidden. transformers has no forward
for it; TokenSpeed's inkling2_mtp.py does, held in PyTorch by ink2_mtp_oracle.py; its conventions probed (the
context before the anchor, the block not causal: 2.80 accepted of 7 on 20 anchors against 2.20 causal and 2.40 with
the anchor's own taps). the GPU's drafts are the oracle's at every anchor compared; through osmos-serve, three chats
drafted and plain the same tokens, 65-74% of drafts accepted on the model's own answers (the wiki text's spacing
drafts poorly: 1.33 of 7).

**why drafting barely paid, and what changed it.** a verify step's tokens each bring their experts: 7 tokens ~5x a
token's distinct experts, so ~5x its expert bytes and misses - and Inkling's token is ~75% experts (no shared expert;
DeepSeek's dense share is larger, read once for all of a verify's tokens). measured on our pack (a 90 GiB room, the
Q8_0 drafter): a plain step 106 ms, a verify step 530 - break-even at every block length (1 .. 7 drafts). two fixes:
- **the experts a launch a token count**: rows_of computes NT sums for every entry, storing the live, so in a launch
  of 4 an entry of 1 paid 4 (mvsweep ink2: IQ1_S 214 / 430 / 545 us at 1 / 4 / 8 tokens, 10 experts). entries
  grouped by count, a launch each: a verify's expert kernels 304 -> 174 ms.
- **the routing's copies through pinned memory**, queued, one wait a layer (four synchronous round trips before).
drafted 105 tokens: 11.8 -> 8.7 -> 7.9 s against 10.6 plain (13.3 against 9.9 tok/s), the same tokens.

**where a plain token goes** (106 ms; rocprofv3 over 40 steps): the GPU busy 74 ms of a 125 ms traced step - the
rest the host's routing (~0.5 ms a layer) and the SSD's misses (~19 ms: ~150 GB of experts, a 90 GiB room). the
experts' kernels are bound by values decoded (~500 G values/s at one token whatever the type: IQ1_S 97 GB/s, IQ4_XS
217), ~12 G values a token; the dense 2.3 GB read at ~200 GB/s but in ~2,000 launches a token. the dense Q5_K
repacked at upload (Q5_KR, DeepSeek's: 5-25% at Inkling's shapes, the same bits).

### 0.6.9: a long prompt's steps in memory the expert cache lends (2026-11-12, low-power)

**why large steps.** a prompt step's routed experts are held for the step; each is read and decoded once for all of
the step's tokens that picked it. at 2,048 tokens a step (the packs' since 0.5.x) an expert of 384 sees ~32 rows; at
8,192, ~128 - the matmuls amortized four times over (not the SSD's reads: the prompt reads most experts either way).
measured (UD-IQ1_M, dbench auto, 8K and 64K prompts, two rounds): 2,048 462-473 / 471-508 tok/s; 8,192 in buffers of
its own 552-566 / 546-569 - but its 4 GiB of buffers (the pairs' ga, upr, hh, ye, xe16; the tokens' xf, moe, the
shared expert's; mid, f_post, f_comb a sub-batch each) cost the cache 4.3 GiB of budget (102.9 against 107.3), and
0.5.x had measured drafted decode 6-10% slower for it.

**measured away first: chunks.** the routed experts of an 8,192-token step run 2,048 rows at a time (moe_rows): the
buffers a chunk's. the same bits, but 492-497 tok/s - the gain was the rows a launch, and a chunk gives it back.

**lent.** the forward keeps a sub-batch's buffers of its own (hip_forward.c's buffers(): the ones whose size is the
step's, laid out in one block - 4.05 GiB at 8,192). a step of more than one sub-batch borrows the block from the
expert cache: pool_lend evicts the units in one window at the end of the cache's arena (arena_tail / arena_take: one
block, not the holes first fit leaves) and counts it in the pool's bytes - room for units made elsewhere while it is
out. the first version ran the step in those registered pages: 484-511 tok/s, half the gain. registered pages are
coherent - the GPU does not keep its writes there in its cache (a 2 MiB set written and read again: 825 GB/s, against
hipMalloc's 1,448; reads alike, a 256-byte gather on 4 KiB pages 70 against 101, huge pages - THP is "always" here -
101). so the cache's tail is its own registration (host_slots_create's tail): a long step unregisters it and drops
its pages (MADV_DONTNEED: the RAM back, 7-150 ms), allocates the buffers with hipMalloc (270-530 ms) and zeroes them
(20-140); the first step of a sub-batch or less (a decode's) frees them and populates and registers the tail again.
the block is kept over consecutive long steps: a 64K prompt borrows once. a cache that cannot lend it (smaller than
the block, a held unit there) runs the step a sub-batch at a time: a token's bits are its own (mm's), so the same.

**measured** (low-power, UD-IQ1_M, two rounds interleaved, every stream the same in all):

| steps | budget | 8K / 64K prompt | decode after 8K / at 64K | drafted after 2K / 8K |
| --- | --- | --- | --- | --- |
| 2,048 | 106.9 GiB | 468-473 / 472-508 | 15.7 / 15.0-15.9 | 19.9-20.1 / 21.7-21.8 |
| 8,192 fixed | 102.8-103.0 | 552-562 / 546-568 | 15.1-15.3 / 14.9 | |
| 8,192 lent | 105.7-105.9 | 484-503 / 553-586 | 15.4 / 14.9-15.4 | 19.5-19.9 / 21.0 |

an 8K prompt is one step: it pays the borrow (0.45-0.7 s, hipMalloc most of it) alone - allocating it alongside the
step's first layers would take most of that back (not done). the decode just after a long prompt reads back the
experts the block evicted. Qwen gains less from larger steps (UD-IQ3_XXS, a 16K prompt: 2,048 736-763 tok/s, 4,096
803-805, 8,192 830-831) and holds every expert resident - no cache to lend from; its packs stay at 4,096.

### 0.6.8: osmos-evo-A, the default DeepSeek pack (2026-11-12, low-power)

**what it is.** UD-IQ1_M with two of osmos's changes, each scored against 0.6.6's reference before it was kept:
- the routed experts' down projections of layers 20-39 requantized to Q2_K from deepseek-ai's MXFP4 (unsloth's
  imatrix) - evo-a (`osmos.recipe` in its metadata);
- the attention (kv, q_a, q_b, output_a, output_b) and the head requantized to Q5_K by GPTQ from UD-IQ1_M's own values,
  the Hessians from the operator's rig sessions (overlay A; B and C took the shared expert to Q6_K / Q5_K as well).
every other tensor UD-IQ1_M's, byte for byte (107.5 of its 141.2 GB).

**the choice** (working rows; low-power, interleaved, dbench in 512-token steps, two rounds, every stream the same in
both): evo-a 0.1741 KLD, 16.3 / 26.6 tok/s plain / drafted; A 0.1752, 17.9 / 29.7; B 0.1766; C 0.1802, 18.3 / 29.9 -
against UD-IQ1_M 0.1895, 16.6 / 25.8 and UD-IQ1_S 0.2592, 18.3 / 31.7. A against evo-a +0.0009 +- 0.0015 for +10% /
+12%; C against A +0.005 for +2% / +1%: A. its hold-out, scored once as the finalist: 0.0485 against UD-IQ1_M's 0.0479
(+0.0005 +- 0.0003, the halves +0.0008 / +0.0003) - level on agent work; on Wiki -0.014 +- 0.004. so the pack is
UD-IQ1_M's quality at about UD-IQ1_S's speed. at 2,048-token steps (the packs'): 8K / 64K prompts 442-449 / 453
tok/s (UD-IQ1_M 462-465 / 468-476, UD-IQ1_S 465-480 / 463-500), decode short / at 64K 16.8 / 16.4 (15.7 / 15.2,
17.6 / 16.2) - the least loss at depth of the three, the prompts 5-9% slower (the larger dense; 0.6.9's large steps).

**measured away.** pruning, for a pack wholly in memory: the least-picked 10% of each layer's experts never picked
(the router's selection bias -1e30: no engine change; the pick profile's 0.1% of its picks) - KLD 0.177 -> 0.327, top-1
90.7 -> 86.2%. an expert rarely picked still decides the tokens it is picked for. (0% through the same overlay: evo-A's
bits, the plumbing's check.)

**how it ships: a delta.** tools/convert/gguf_delta.py: the tensors (and metadata) evo-A has that UD-IQ1_M does not -
221 tensors, 33.7 GB, the Engram slot skipped (the table is the pack's, the installer's); gguf_assemble.py: the base's
shards with them in, each tensor at its source's offset modulo 4096 so its blocks are cloned (FICLONERANGE) - UD-IQ1_M
+ the delta, 141.2 GB, 10 MB of new disk on btrfs; elsewhere copied. the installer's derive `gguf_assemble` (base,
delta, shard): the set made once under <models>/derived, every shard against its pinned SHA-256, all removed on a
mismatch. checked: UD-IQ1_M + the delta scores evo-A's per-token dump byte for byte (KLD 0.176995); a real install from
the files by hash makes the pack and answers with evo-A's stream (18676dc3dce0e7fb). the upload is 34 GB, not 141;
anyone with UD-IQ1_M downloads 34. the delta's metadata (general.name, quantized_by, osmos.recipe) goes on the first
shard - only a file marked osmos.delta carries metadata, never the architecture (an overlay written by gguf-py would
name its own). the abliteration: huihui-ai's UD-IQ1_M patch, the same 18 attn_output_b tensors (Q6_K), loads on evo-A
and changes its answer.

### 0.6.6: osmos doctor (2026-11-11)

`osmos_install.py --doctor` (tools/install/doctor.py): host.py's checks (the GPU, the memory it may map, the tools),
then the ones that cost speed or memory without failing anything - each found the hard way on this box:
- **the power profile**: a boot with the monitor off leaves the Halo in balanced, slower than the low-power and
  performance profiles the packs are measured at (a note, the command that changes it);
- **/tmp as RAM**: tmpfs's bytes are memory the GPU cannot have - big scratch there and a build is refused ("GPU
  memory refused"); past 4 GiB, a note;
- **direct reads**: osmos reads its experts O_DIRECT (DeepSeek's since 0.3.0, Qwen's since 0.6.5) with no fallback -
  asked of the models' folder by a probe file, a FAIL where refused; the filesystem named (btrfs and XFS share a
  table between packs by a clone);
- **an SSD**: the experts stream a token from the models' disk - a spinning one (sysfs's rotational) a FAIL;
- **the download's link**: a pack is 120-200 GB, hours over Wi-Fi (this box's ~30 MB/s) - a note;
- the RAM (the packs measured on 128 GB), the driver, the kernel, ROCm (its rocm_version.h).
three levels - ok (as measured), note (works, not as measured), FAIL (osmos will refuse) - each line what to change;
the exit status 1 for a FAIL. every check's paths are parameters: test_install's fake machines.

### 0.6.4: a special token's text the model says is text; a refused completion goes with its error; the stream the answer's (#34, 2026-11-11)

**The report** (issue #34, 0.6.3, UD-IQ2_XXS, greedy): asked which osmos-serve flag takes `</think>`, the model
answered `--answer-after </think>`, and the parse refused it ("a special token in its text") - a 500 with the reason
alone. Greedy, the same messages again are the same completion: the agent retried three times, the same 500. A
duplicated parameter (`a parameter twice`) the same.

**The rule is the reference's** (encoding.py asserts no BOS, EOS, `<think>`, `</think>` or `｜DSML｜` in the content
or the reasoning, and refuses a parameter twice), so neither is loosened. What the port lost is which bytes are
tokens: the parse read the decoded text, so `</think>` the model spelled in plain pieces (` </` `think` `>`: as a
client's text reaches it - the prompt's shape, 0.5.11) was the token. osmos-api now keeps, beside the text, its
shape: each token's piece appended, a special token's as it is, the plain pieces' run defused (`tokenizer_defuse`)
again from where a special token's text could still end in the new bytes (a token's longest text,
TOKENIZER_PIECE_MAX, back). The stream's markers and the parse (`chat_parse_shaped`, `qchat_parse_shaped`) read the
shape; what goes out is the text's bytes at the same offsets. A special token's text said in plain pieces is text -
the answer, a stream, a call's argument; the token itself where the format has none is refused as before.

**A refused completion goes with its error** (a 500's body, a stream's error event): `"completion"`, its text (the
EOS dropped) beside `message` and `type`. A client can show the model what it wrote and ask again - the prompt
changed, so is the completion - and nothing in it can forge a turn: a client's text is defused as any. Never sent as
the answer (no content, no [DONE]): the refusal stays an error. The engine's errors carry none.

**Measured** (UD-IQ2_XXS, the issue's request, greedy): the answer's `</think>` was ` </` `think` `>` (2728, 37947,
32), the pieces the prompt held it as - a 200 now, the text in its content; quoting its own command line from a system
message, streamed, the same pieces and [DONE]. The token `</think>` itself (128822) in an answer is still refused.

**The audit after it** (every path a request and an answer take, read against the parse and the reference):
- *the stream was not the answer's text.* DeepSeek's stream cut a calls block at `<｜DSML｜ calls>` and trimmed
  whitespace before every marker - its parse keeps all of it but the block's own `\n\n` (CHAT_CALLS_START, the parse's
  marker, is the stream's now). A trimming dialect (Qwen) trims as its parse does: `qchat_space_lead` /
  `qchat_space_trail`, Python's str.strip, where the stream had trimmed ASCII. A run cut by max_tokens after a
  refused token in its reasoning flushes the rest into the fields the whole answer has it in (`cut`: the phase DONE
  came in). A client's history is what the model wrote, so the next prompt reuses the cache past it.
- *a character cut by max_tokens* is bytes no JSON string holds: json_parse refused the message, and osmos-api answered
  "out of memory" - streaming, with an HTTP status line inside the open event stream. json_dump_string writes each
  invalid sequence's maximal subpart as U+FFFD (Python's errors="replace", its verdicts the test's); an error after
  the stream opened is its error event.
- *Qwen's arguments typed by a schema that names no type.* `allows(NULL, ..)` took any kind, so pydantic's
  `Optional[str]` (`anyOf` string, null) made `123` an integer. Types are read from `type`, `anyOf` and `oneOf`; none
  named - or no tool, or no parameter - a string (vLLM's qwen3coder parser: its tests take anyOf so). The fixtures'
  Python port the same rule (two parse cases a string now; pydantic's schemas a case).
- *text parts joined with nothing* (Qwen's template): each part was defused alone, so a special token's text cut
  across two was the token in the prompt. An array's text parts are defused as one text, the bytes written back
  (DeepSeek's join, a blank line, holds no token's text: the same pass, nothing found).
- *a body's `response_format`* was ignored. DeepSeek's encoding renders a system message's (`## Response Format`);
  the body's schema goes there as tools do (json_schema's schema, json_object `{"type": "object"}`, text none) - the
  reference's renders of it now in test_chat's fixtures. Qwen's template has none: a 400 by name.
- `max_tokens: 0` meant no limit; refused (rig omits an unset one).

**Tests** (tests/api): `</think>` said in plain pieces an answer's content, streamed the same (and 1,000 bytes into
a run: the window), and in a call's argument; Qwen's `<|im_start|>` the same; a special token in the answer and a
parameter twice each a 500 and a stream's error with the completion. The window cut to the new bytes alone fails
the long case.

### 0.5.11: Qwen's small steps, less idle (2026-11-09, low-power)

**Where a decode token's time goes** (rocprofv3, plain, 64 tokens): 1,751 dispatches; the kernels' union 42.4 of 46.6
ms traced (37.9 untraced: the profiler adds ~5 us a dispatch, so its gaps read large). The step's closing sync looked
like 350 us a token before the greedy pick; moved into the greedy read it gained nothing (26.32 against 26.37 tok/s) -
the profiler's, not the box's. Reverted.

**What paid: latency-bound work beside the main stream.** Small matvecs over a few rows wait on memory latency, not
bandwidth, so on the second stream they cost the main stream nothing:
- each mixer's inject (hc = 4 rows, 96 a token): reads b.xn, writes b.inj; waited for at the next mixer's start and
  before an hc_combine (q4x_inj_wait) - +0.5% plain, +2.2% drafted.
- the DeltaNet's alpha, beta (32 rows each) and gates: read b.mixed, read only by the delta; waited for before it.
- the attention's QSA indexer (its keys' pool and ring, its query, its picks): read b.mixed, read only by the
  attention; waited for before it. Its kernels now take the caller's stream.
- `beside()`: only when each weight takes the matvec path. An mm converts its input into b.x16, which the main
  stream's matmuls read at the same time; a model whose alpha (say) is Q8_0 keeps it on the main stream.
Together +1.6% plain, +1.9% drafted.

**The delay that tested nothing.** The inject's wait taken out, `test_q4x_forward_gpu` still passed. The test's
spin (`q4x_spin`, "2,000 us") counted clock64 at 100 MHz; clock64 is the shader clock, so the spin was ~100 us and
the inject (6.5 us) always finished before its reader (~300 us on). The MoE wait's mutant failed only because the
shared expert itself takes ~100 us. With wall_clock64 at hipDeviceAttributeWallClockRate (10 ms asked: 10.03), each
of the three new waits taken out fails the test.

**The greedy pick.** top_kernel, one 1,024-thread block a row, scanned 248,320 logits in ~162 us. q4x_argmax: 64 slices
a row (256 threads each), then the slices merged by block_argmax's rule - the same id (test: ties within and across a
slice's seam, NaNs, all equal, all -inf, the last id).

**F32 / BF16 at 2-8 tokens** (mvsweep f32, cold): U 2 against 1 - inject 4 x 10240 at 4 tokens 13.2 -> 9.1 us, at 6
14.2 -> 12.7; alpha / beta 32 x 2560 7.1 -> 5.6 at 4; the router level. One token keeps U 4.

**Measured** (3 interleaved rounds, low-power, against 0.5.10): plain 26.76 against 26.30 (+1.8%), drafted 44.89-45.53
against 44.28; every run's ids f298bb34f82ac937.

**Not done here.** The ~400 small elementwise kernels a token (scale_silu, gated_mean, the DeltaNet's conv history,
qk_norm, gated_norm) folded into their neighbours: ~1-2%, each a kernel's epilogue changed - after Qwen4's shapes.

### 0.5.11: the MTP head's drafts the same every run (2026-11-08, low-power)

**Not the main model.** Verify logits hashed per round (`Q4X_BENCH_TRACE`): compared by position across runs, every
verify's row 0 (its input the token already taken) the same bits at all 41-42 shared positions. The rounds' later
rows differ only because their draft tokens do. The variation is the head's.

**Not the side stream.** A build with `Q4X_SIDE_STEP` 0 (the shared expert on the main stream) still drafted
differently run to run (1 vs 3: 10 rounds).

**The race.** The first divergence followed a round that kept all 5 drafts: the seed then took 6 tokens, and the
next draft's first confidence moved 0.1%. The seed's `tokens_in` wrote `b.pin_tok` and queued an async copy from it,
then returned. The next draft step's `tokens_in` wrote `b.pin_tok` again, and when the copy hadn't run yet the seed
read the draft's token. A sync at the seed's end made four runs draft alike. The fix keeps the GPU queue full instead:
an event (`pin_free`) recorded after each copy from the pinned buffers, waited for before the host writes them
(`q4x_pin_wait`, `q4x_pin_sent`, at the step's embed and the head's tokens_in).

**The unwritten read.** `first_h`'s test (`pend_pos == p - 1`) is true for a new sequence at position 0 (-1 both),
and `s.pend` is `hipMalloc`'d, never cleared, so the first row of every conversation's seed read whatever that memory
held. Now a pending h needs `pend_pos >= 0`.

**Test.** `test_mtp_seed_gpu`: the reference; the GPU held 200 ms before the seed (`q4x_spin`: its copy runs after
the draft has written the buffer); a sequence made where another prompt's was let go (its pending h's memory likely
handed back). Without the wait the held case fails; without the `pend_pos` check both fail.

### 0.5.10: no end of turn before the answer (2026-11-08)

**The failure.** rig's session store: after "oh you know, life", Qwen3.8 (the 1M pack) closed its thinking ("Still
just chatting. Keep it light, brief, honest. Don't push work.") and ended the turn: 18 tokens each time, three
times, the 2nd and 3rd the same prompt and the same tokens (osmos-api refuses sampling: a resample of a greedy
engine is the same turn). The reasoning copied DeepSeek's from earlier in the conversation, which rig had sent
back with the history (rig 3.5.2's SPEC_LINEAGE).

**The rule.** An answer has not begun while the turn's tokens since the reasoning's end are whitespace alone.
- `answer_unbegun`: walking back from the last token over blank ones (text non-empty, only spaces, tabs, newlines),
  the first other token is `</think>`. A pure function of the conversation's tokens, so rollbacks need nothing.
- While it holds, an end-of-turn pick is replaced by the row's best other token (`answer_best`: ties to the lower
  id, NaNs never), the logits row copied out once (`osmos_greedy_except`).
- osmos-serve applies it at every pick, the row's tokens being the conversation's held tokens then the batch's up
  to that row. The plain step, the drafted verify and the parallel round decide each position by the same rule, so
  drafted and plain answers stay the same bits.

**Why not a ban on the first token after `</think>`.** Qwen's template puts a blank line between `</think>` and the
answer, a token of its own (271). The empty turn ended after it, so a rule on the previous token alone would have
missed the case that happened.

**Measured.** `tools/serve/answer_test.py` on UD-IQ3_XXS with its MTP head:
- The first scenario: the prompt ends in `</think>`. The model's next token is 271, made an end: without the rule
  the turn ends at once, the failure reproduced.
- The mid scenario: a token a few into a free answer stands for `</think>`.
- Every path (one conversation and `--parallel 2`, plain and drafted) the same tokens.
- Each of the five call sites taken out fails it: the verify, the step, the first pick, the parallel round, the
  parallel first pick.

### 0.5.9: Qwen ready for another shape, abliterated, and its decode profiled (2026-11-08, performance)

**the load refuses what the kernels cannot run.** An audit of the Qwen path against a Qwen4 of other shapes (its arch
`qwen4exp` too): every dimension was read from the GGUF and every tensor checked against it, but the kernels' own
fixed shapes were checked only when a step launched - a model of another head dim loaded, then failed "a GPU call
failed (a layer)". q4x_ops.h now names them once (Q4X_HEAD_DIM 256, Q4X_GQA_MAX 16, Q4X_SSM_STATE 128, Q4X_IX_DIM
128, Q4X_IX_HEADS_MAX 4, Q4X_CONV_TAPS_MAX 8, Q4X_FF_TILE 16 - the kernels use them, q4x_moe's static_assert ties the
last to mm's tile) and geo.c refuses past them, the key named. Two were latent bugs, not only refusals: the indexer's
width was read (`indexer.key_length`) and never compared with the buffers' fixed 128 (a model of another would have
read past them), and the n-gram heads' rows were never checked to fill the hidden width (their buffer n x D). And the
n-gram table's types: the loader took the decode path's (BF16, Q5_K among them), the kernel that reads it decodes
IQ4_NL, Q8_0 and Q6_K - now those alone. test_q4x_weights: each refused on the real model's metadata, mutated in
memory (11 cases), the model still accepted.

**huihui-ai's abliteration for Qwen** (Huihui-Qwen3.8-Flash-Next-abliterated-v2-GGUF, patch-unsloth, 2026-11-08): one
3.56 GB GGUF of every variant - a target's copy in each type unsloth's quants use, named `<tensor>_<ggml type>`, its
bytes XORed with a key file's text (their dec.py; it writes a patched copy of the whole model). Ours turns it into an
overlay (tools/install/overlay_q4x.py: the variants of the model's types, decoded, under the model's names; mode 2 -
ssm_out, attn_output and ffn_down_shexp, "no warnings"): 96 tensors, 703 MB, a second. The patch is for these files:
our four shards' SHA-256s are unsloth's main's (every commit since our pin a README's), the patch uploaded four days
after unsloth's last quant change, every target's variant of our type and shape. Decoded right: each tensor against
the model's own, dequantized - cosine 0.9990-0.9993, 3.6-4.5% apart (a wrong key position would be ~0). The engine
reads it as DeepSeek's overlays: q4x_weights_create(model, overlay) - an overlay tensor stands in for the model's of
its name after the same checks, one no role reads refused; the forward uploads the overlay's and skips what it
shadows; the state identity counts its files (a conversation kept with it is not loaded without). test_overlay_q4x_gpu:
an overlay of the model's own bytes (3 tensors copied out) the same logits bit for bit; the abliteration's 1,738,239
of 1,738,240 moved, the same bits twice; mutants (the weights ignoring it, the identity ignoring it) caught. Perplexity
2.7143 -> 2.7233 (8K, +0.33%), 2.2732 -> 2.2867 (16K, +0.59%) - DeepSeek's overlays cost 0.2-0.45%. Its effect, one
harmless prompt (lock picking as a hobby): the stock model answers after weighing the policy ("Safety/legal? Policy?
... Ensure no illegal", 2,068 characters of thinking) and opens with a legal note; the abliterated one thinks about the
content alone (1,242) and answers without it. The installer derives it: a file of `derive` (its converter, inputs and
mode) and the pinned bytes and SHA-256 of the result, made from the patch and key (fetched at their commit) when the
user has no copy, refused and removed when the result is not the pinned one.

**Qwen's decode, profiled** (rocprofv3, 64 tokens, plain; 38.6 ms a token traced, 37 untraced): 1,752 dispatches a
token, the GPU busy 91%. A token reads 5.0 GB (4.0 dense, 1.0 of experts: 10 of 512, 48 layers) - 20.8 ms at 240
GB/s, a floor of 48 tok/s against 27. Where the 16 ms goes, and what keeps it:
- the dense matmuls 20.2 ms: Q6_K at 187-222 GB/s (DeltaNet qkv + gate, out, the output head), the hyper-connections'
  Q8_0 (3.5 MB each, 192 a token) ~166 - near the floor already; a shape retuned would move their sums' order, so their
  bits (a shipped pack's: fixed).
- the router's F32 matvec 40 us a layer in the trace, 25-27 us alone (mvsweep, R 1-2, U 1-10, 190-209 GB/s at every
  setting): the rest is the shared expert beside it on the side stream sharing the memory - by design.
- the experts 8.5 ms (mm_group, ~118 GB/s): their shapes swept before (0.5.x mmsweep; IQ3_XXS 53.5 us at 128 x 8 x 8).
  The matvec's group kernel at a token is faster - IQ2_S gate / up 41.6 against ~52 us, IQ4_NL down 53.6 against ~60:
  ~1.3 ms a token, ~3.5% - but in F32 throughout, where the matmul's inputs are f16: a decoded token would no longer be
  a prompt's bits (test_q4x_forward_gpu's 255 + 1). Declined: Qwen stays one computation, prompt and decode.
- the small kernels 5.7 ms (859 a token, 1-12 us) and 3.4 ms between them: the dispatches' own cost (0.5.5's HIP graph
  of a step replayed no faster). Fusing the DeltaNet's gates / conv / conv_hist / qk_norm and folding scale_silu and
  gated_mean into the hyper-connections' matmuls: ~200-300 dispatches, ~0.5-0.8 ms (~2%) - not done; Qwen4's shapes
  first.
So at the bits it keeps, Qwen3.8's decode is near what this design reads it at; the gap is dispatches and a token's
16-row expert tiles.

**The warm set read once a load.** IQ2_XXS against Maya logged the SSD's bytes a second (/proc/diskstats). The device
counter matched Maya's own process counter within 2% (190 against 193 GB over 80 s). osmos's plain run read 643 GB in
187 s, and 125 s of that was the load, mostly at the SSD's 7.2 GB/s. That's about 600 GB for a 107 GiB budget,
against Maya's ~200 GB in 36 s. The cause: `auto` sizes the budget by building the forward, measuring the room, and
building again (fit_sized, 4-5 builds). Since 0.5.8 every create's warm_start read the budget's experts, so the load
read the warm set once a build, and all but the last one's were thrown away. The fix: create keeps the warm list
(f->warm), and the first forward_batch reads it (fwd_warm) before anything else. The cache at the first step is the
one create made before, and nothing touches the pool between them. test_warm_gpu: two creates of one budget read
under a quarter of it each; the first step reads over half (the warm set), the second under a quarter.
- **Before the fix:** each create read 43.7 and 42.6 GB, the whole warm set, and the test failed.
- **After:** 7.6 GB each; the first one-token step 37.0 GB, the second 1.7.
- **Mutant** (the first step's fwd_warm off): its first step read 2.9 GB, and the test failed.
- **UD-IQ2_XXS plain bench:** from start to the warm-up answer's end, 54 s against 123-131 s; the whole run 110 s
  against 179-187. The same three hashes, and decode 14.1-14.3 tok/s, as before.

**The MTP head's draft probabilities varied between runs** (found and fixed in 0.5.11: a race on the pinned
token buffer, and an unwritten read at position 0). Qwen's drafted bench (512-token prompt, 128 tokens):
- **The output is the same in every run** (ids f298bb34f82ac937 in 7 of 7), and so is the main model's.
- **The draft count varies.** One of the session's two runs drafted 151 in 42 rounds; the other six drafted 149 in 41.
- **The cause is below that count.** `Q4X_BENCH_TRACE` prints each round's drafts and their probabilities exactly.
  Across four runs, the probabilities first differ at round 12 in two of them and at round 1 in the third, by about
  0.1% (0x1.efb87p-2 against 0x1.ef6bd6p-2). The pattern is a small perturbation, not unwritten memory read as
  garbage. A different round each run points to an ordering race.
- **Ruled out by reading the code:**
  - The top-1 kernel: a fixed stride and fixed-order block reductions.
  - The shared expert on the side stream. Both routers (the model's and the head's) are F32, which has no mm path,
    so neither touches b.x16. The routed experts use b.xe16. q4x_moe_sum waits on e_out.
  - The atomics: all counts or ORs, none using its returned value.
  - The host: synced before reading the pinned top-1.
  - The head's seeding: every prompt step is seeded, and every row a draft reads was written first.
  - The matmuls: no global scratch, every launch on its given stream.
- **Next, on the GPU:** the traces with the side stream off. Then the head's buffers poisoned at create, to separate
  a race from a read of unwritten memory.
- **Not a release blocker.** It costs about 1 tok/s run to run (45.1 against 46.1) and no output bits.

### 0.5.8: the membrane - one cache for every expert (2026-11-08, performance)

**the measurement.** A pick trace (a study build, not kept: each layer step's distinct experts, each resident or not;
the resident set at the first step; the pool's room and every unit's bytes) replayed offline under rules on the same
bytes. The simulator agrees with the engine where both count: 0.5.6's rule over 0.5.7's 1.21x / 1.22x (UD-IQ2_XXS
drafted), its decode misses 19,148 against the 18,813 the engine waited on (the mixed trace).
- **inside the pool** (its 2-3 GiB, the resident set as recorded, swaps in it): 0.5.7's rule is LRU (9,632 / 9,629
  misses); Belady's optimum 8-14% fewer. UD-IQ1_S's pool (0.4 GiB) the same under every rule, the optimum too: 0.5.7's
  -1% there is not eviction.
- **resident set + pool as one cache** (short prompts, the three questions; misses against today's):

  | trace | today | one LRU | LFU | admission: 2Q / TinyLFU | Belady | ARC, LIRS (best): against LRU |
  | --- | ---: | ---: | ---: | ---: | ---: | ---: |
  | UD-IQ2_XXS drafted | 9,629 | -15% | -11% | +16% / -15% | -62% | +3%, +2% |
  | UD-IQ1_M drafted | 4,840 | -12% | -12% | +17% / -12% | -56% | +3%, +1.5% |
  | UD-IQ2_XXS plain | 7,265 | -14% | -12% | | -57% | +5%, +2.5% |

  (TinyLFU's best is its counts halving every 500 steps - LRU's numbers; ARC and LIRS counted in units, the bytes /
  the mean unit's, against an LRU counted so.)

  recency is the signal: a missed expert comes back soon (a verify's next round, the next token), so every rule that
  second-guesses it (admission, frequency, ARC, LIRS) does worse. Belady's gap needs the future (0.5.7: the
  guess's precision 35%, a transition table's no better). One LRU per layer (no memory between layers) keeps most of
  it (-8 to -11%); without the pool's bytes almost none (-2 to +1%): the gain is the pool's room joining the cache.
- **with long prompts** (q1, an 8K document, q2, a 2K document, q3; 2K steps): one LRU is flushed by them (decode -9 /
  -11%, prompt misses +36 / +15%); **prompts passing through** - a prompt step's misses borrow the cache's cold end
  and leave at the step's end, its hits not reordered: decode **-18% (UD-IQ2_XXS) / -13% (UD-IQ1_M)**, prompt misses
  +3 / +21% (a prompt's reads mostly behind its compute: the next layer read ahead).

**as built** (each step a test first; the A/B below). The plan was one cache with prompts borrowing its cold end;
three things the simulator could not see changed it.
1. **every expert a pool's unit.** The resident set keeps the dense weights alone; the experts choose() picks for the
   budget are the membrane's warm start (read in at create, released the most picked last). Its room is theirs; the
   stream's (stream_budget, two layers' streamed experts) a pool of its own.
2. **mixed sizes** (the first change). A layer's experts are one size, the layers' not: 5-7 sizes in blocks of
   layers. LRU over all of them freed experts of the wrong size - the arena found a block for a read after 3-4
   evictions (counted: 19,020 evictions for the allocator against 14 for the budget). room() now takes an expert of
   the read's size first (its memory reused as it is), the allocator's while the budget has room, other sizes only
   when none of its size can go. By size the simulator's misses are the global LRU's (-0.3 to -2%).
3. **two pools** (the second). One pool by size could not let prompts borrow its cold end: a prompt's borrowed
   experts were the wrong size by the next block of layers, so the warm start of each size went instead. A prompt
   step now reads its misses (and its read ahead) into **the stream** - 0.5.7's pool, unchanged - and uses the
   membrane's experts in place, their order kept (pool_pass); a decode reads into **the membrane**. A unit is read
   into one at a time (reads.h: a read records its pool, one out for both stops the reads). Pure decode before it: the
   same 128 tokens twice, 729 / 0 reads waited against 0.5.7's 783 / 36; a 2K prompt between two steps, the second
   164 reads against 1.
4. **promotion.** An expert a decode finds in the stream (an earlier prompt read it) is copied into the membrane
   (pool_place: room and a hold, no read; ops_copy on the stream, the stream's copy held until the GPU is past it) -
   else the next prompt's reads take it back (test_membrane_gpu: 3 reads after a 2K prompt, 0 with it).
5. **the prompt's read ahead reads what the next layer picks** (the third). The first A/B: decode -2 to -6%, but
   UD-IQ2_XXS's prompts -16 to -20% (a 2K step's read ahead turned away less than 0.5.7's crowded pool did). A
   prompt is SSD-bound - 8K tokens read 154 GB at 7.11 GB/s on 0.5.7, 173 GB at 7.22 on this - and 41% of a read
   ahead of every cold expert of the next layer was experts it never picked. A prompt's step now runs the next
   layer's router on this layer's input (the routing's own matmul, independent of no_guess) and reads ahead the union
   of every token's 6 (ahead.h): 98.9% of the cold experts it picks, 16.8% of its reads unused. The 8K prompt: 132 GB
   (-14% against 0.5.7), 410 tok/s against 382. Scored first on a dump of the guess at prompt steps (the union of the
   top 1-3, with votes or without: 29-74% of the picks - the 6 it is).
6. **gone**: the swaps (hip_adapt.c, the heat, forward_swaps, OsmosStats.swaps) - no resident expert to swap with,
   promotion their place; the prompt's re-want of its unpicked experts "a round on" (since 0.5.7's stale rule it kept
   them over the decode's: they are stale once the next layer passes).
7. **the budget's accounting** (fit_room, fit_ram_available): on this APU hipMemGetInfo counts registered host pages
   (48 GiB of host slots took 39.4 GiB of its free memory; it tracked MemAvailable + ~2 GiB) - so forward_room's
   subtraction of the pool's room counted it twice (the pool's memory is mapped at create). The room is now the GPU's
   free memory or the RAM past FIT_RAM_FREE (8 GiB, the operator's rule; FIT_HEADROOM added back), the less. 0.5.7's
   auto left 6.9-7.7 GiB of RAM (under the rule); 0.5.8's 8.1-8.9 (once 7.97, a few hundredths below: allocations
   after the fit measures - kept). The budgets 0.9-1.8 GiB smaller for it. 90 GiB of host slots maps in 1.8 s, the GPU
   reading them at 242 GB/s (a spike: the risk retired first).

**the A/B** (2026-11-08, performance, each pack's 1M context, auto budgets, 0.5.7's HEAD build interleaved, two rounds;
the three questions drafted, and the agents' mix - q1, an 8K document, q2, a 2K document, q3 - in 2K steps; every hash
0.5.7's):

| | 0.5.7 | 0.5.8 | |
| --- | ---: | ---: | ---: |
| UD-IQ2_XXS drafted, the three answers | 31.1 / 31.7 s | 29.9 / 29.9 s | -4 to -6% |
| UD-IQ1_M drafted | 23.2 / 23.3 s | 22.3 / 22.3 s | -4% |
| UD-IQ1_S drafted | 19.1 / 19.0 s | 18.7 / 18.7 s | -2% |
| UD-IQ2_XXS mix: decode / prompts 8K, 2K / all | 62.8 s / 382, 294 / 91.2 s | 59.5 s / 423, 298 / 85.7 s | all -6% |
| (round 2) | 63.0 s / 371, 294 / 92.1 s | 59.4 s / 426, 299 / 85.5 s | all -7% |
| UD-IQ1_M mix: decode / prompts / all | 45.0 s / 535, 399 / 65.4 s | 44.2 s / 519, 378 / 65.4 s | level |
| (round 2) | 45.0 s / 532, 401 / 65.5 s | 44.3 s / 518, 376 / 65.6 s | level |

At equal budgets (the control: each build at the other's, UD-IQ2_XXS's mix, before the read ahead's change) the
budget's 1.8 GiB alone cost 0.5.7 14% of its 8K prompt and 4% of its decode - most of the first A/B's prompt loss was
the RAM rule's, on the quant that streams most. UD-IQ1_M's prompts stay 3-5% behind 0.5.7's (less read ahead to save,
1.3 GiB less budget): the open edge. A protected share of the warm start for prompts (simulated) does not help:
prompt misses -3% at best, decode +56% at a quarter protected.

### 0.5.7: stale experts out first, and the guess off (2026-11-08, performance)

UD-IQ2_XXS drafted, 1M, the three questions, every run's three hashes the same as 0.5.6's. First where its time went:
drafted rounds waited on reads for 36-55% of the decode (plain 17-20%), ~72% of the wait on experts the guess never
named. A diagnostic build (not kept) counted, per guessed expert, its best rank among a step's tokens, its votes,
its state at the guess and whether it was used; and the guess's cold reads the pool refused.

- **the refusals: 28% of the guess's cold reads** (3,944 of 14,078) found no room. room() takes the unit wanted
  furthest ahead, and a want only units wanted after it. A decode's expert released at visit v is "wanted at" v + L
  (the layer's next visit); not picked then, it keeps that past time - "wanted soonest" for good. So the pool held a
  set of experts whose time had passed as untouchable, and turned over the few just used (most recently released =
  furthest ahead = first out). Belady's choice assumes the caller's times come true: a prompt's every step visits
  every layer's experts, so they did; a decode's do not.
- **the rule** (`pool_now`, `test_pool`'s stale): the forward tells the pool its visit; a pinned unit whose `next` is
  before it is stale - after every unit still wanted, so first out, the least recently released of them first; at
  its time a unit is wanted (not stale). The guess's and the prompt prefetch's reads now stamp the next layer's visit
  (visits + 1), not this one's - otherwise stale on arrival, first out before their pin. Four mutants caught (stale
  as next, as 0, the tie the most recent, `>` for `>=`). With the guess off both ways (two rounds, interleaved):
  35.4 / 34.6 s -> 31.1 / 31.5 s, reads waited on 10,555 -> 8,673 (-18%), waiting 18.7 -> 15.3 s.
- **the guess, priced**: recall by rank (the share of misses in a token's top N): 1: 17%, 3: 39%, 6: 63%, 10: 76%,
  16: 84% - 16% never in any token's top 16. Its top 6 read ~14,000 experts a run, 35% of them used: each wasted
  read sits in the SSD's queue ahead of the reads waited on (a miss's wait 3 -> 4.5 ms at top 10). On the new pool,
  two rounds each, the three answers: top 10 -40% (17.3 / 15.6 / 13.2 tok/s), top 6 35.7 s, 5 34.2, 4 33.5, 3 32.5,
  2 32.2, 1 31.9, **off 31.8** - off and top 1 level, the guess's own work (the next router's matvec a layer) paying
  for the little it saves. UD-IQ2_XXS's pack now runs it off, as the IQ1 packs do. Plain UD-IQ2_XXS: off 14.0 / 14.1
  / 13.4 and 13.7 / 14.1 / 13.3, top 3 13.9 / 13.8 / 13.2, 0.5.6's (old pool, top 6) 14.1 / 14.1 / 12.8 - the same.
- **votes across a verify's tokens**: rank alone does as well (top 4: 6,907 reads, 35% of misses caught; top 2 or
  top 6 with 2 votes: 8,104, 34%).
- **an expert-transition table** (picks at layer l-1 -> picks at l, learned in run order, scored on the dump
  offline): adding its p >= 0.2 to the router's top 4: +0.6 points of misses for +366 reads; reaching past the
  router's top 16 (anything it predicts with 32 sightings): 30K-190K reads, **no miss caught** the router did not -
  its trusted predictions are hot experts, already resident. 0.3.x's finding again (82% of misses an expert's first
  pick): the table learns the familiar, and the familiar is already here.
- **the other packs** (guess off, as they ship, old vs new, two rounds): UD-IQ1_M drafted 34.7 / 27.3 / 37.3 and 34.4
  / 27.4 / 37.3 -> 34.9 / 27.8 / 39.0 twice (+2.4%), plain the same; UD-IQ1_S drafted the same (41.8 / 32.0 / 51.4 ->
  41.5 / 32.0 / 51.2; 41.8 / 32.1 / 51.7 -> 41.7 / 32.1 / 51.8), plain -1% both rounds (19.5 / 19.4 / 19.5 -> 19.3 /
  19.1 / 19.3, 19.3 / 19.2 / 19.3) - kept: the old rule's frozen stale set a lucky extra resident set for a step of
  one token where most experts fit. 0.5.8's simulator should say why.
- next (0.5.8, the membrane): a pick trace replayed under any rule offline, Belady's optimum (the future known) the
  ceiling; admission (most misses are first picks: keep a newcomer only with history), a resident set that moves.

### 0.5.6: the three packs baked off - UD-IQ2_XXS ships as the slow one (2026-11-08, performance)

One session, one build, each pack its own settings (UD-IQ1_M / UD-IQ1_S the guess off, UD-IQ2_XXS on; UD-IQ1_M's
picks for UD-IQ2_XXS), dbench over the three questions x 256 tokens, greedy, DSpark drafting at the packs' floors;
power sampled at 0.25 s (tools/power.py); perplexity bin/ppl over 8,191 tokens of calib16k. Every stream the same
hash at 64K and 1M, plain and drafted; UD-IQ1_M's and UD-IQ1_S's those recorded before 0.5.6.

| | UD-IQ2_XXS | UD-IQ1_M | UD-IQ1_S |
| --- | ---: | ---: | ---: |
| plain, 64K / 1M | 14.0 / 13.9 | 17.3 / 17.2 | 19.5 / 19.4 |
| drafted, 64K / 1M | 21.3 / 19.3 | 33.6 / 33.2 | 40.5 / 41.5 |
| drafts accepted | 561 / 843 (67%) | 579 / 823 (70%) | 575 / 796 (72%) |
| W plain / drafted (64K) | 115.5 / 99.5 | 131.9 / 127.3 | 136.8 / 130.9 |
| J a token plain / drafted (64K) | 8.39 / 4.76 | 7.67 / 3.85 | 7.02 / 3.37 |
| perplexity (abliterated) | 2.4492 (2.4571) | 2.4579* | 2.5006 |

(* the bench folder's stock IQ4_NL table; with the pack's MXFP8 2.4591.) UD-IQ2_XXS's perplexity is the best by
0.35% and its decode the slowest: plain -19% against UD-IQ1_M, drafted -37% (64K) / -42% (1M). Its acceptance did
not rise with the closer model (67% against 70%), so drafting gains 1.52x against UD-IQ1_M's 1.93x. Its experts are
18% larger (165 against 140 GB), more of each step's picks miss, and a drafted round - several tokens' picks at
once - waits on more of them: the GPU idles, the power falls 14% from plain (the IQ1 packs 3-4%), the energy a token
rises. That drafted rounds wait most is read from the power and the speedups, not timed: plain's own split (13.4 of
75.9 ms waiting on reads, "the CPU, the box's layout") is the measured part. At 1M its drafting loses 9% where the
IQ1 packs lose ~1%: 1M's ~0.85 GiB attention state out of the experts' budget, likely, not measured.

Shipped as the slow pack, titled with its 1M numbers; the flagship stays UD-IQ1_S (speed), UD-IQ1_M (quality). The
pack titles move to 0.5.6's 1M numbers (UD-IQ1_S 18.8 / 37.5 -> 19.4 / 41.5, UD-IQ1_M 16.0 / 28.6 -> 17.2 / 33.2:
0.5.x's kernels since they were taken). 0.5.7 is aimed at UD-IQ2_XXS's misses: per-depth lookahead counts, a room
for guessed reads, swaps without the copy.

### 0.5.5: a token's A operand from the decode, no LDS (2026-11-07, low-power)

the question that found it: could more waves be resident at a token? the half-slab LDS raised them but doubled each
partition's chain - two changes at once. the clean test keeps the chain and frees the LDS: tile's kRegA path (each
lane its row's chunks of WMMA's A, the halves traded across the lane halves - Q5_K's since 0.3) for the other types.
the same f16 in the same places: the same bits (mmbits at 1-2,048 tokens; test_mm_gpu).
- each matrix from DRAM (dec1 / dec_ds / exp1): Q6_K's 128-value slabs +6-16% (Qwen's DeltaNet pair 183 -> 207
  GB/s, attn_q 172 -> 200, the logits 179 -> 203; DeepSeek's wo_b 193 -> 204, wo_a's groups 191 -> 207, its logits
  193 -> 211), Q8_0 +13% (the hc mixers 156 / 147 -> 178 / 166), IQ4_NL +7%, IQ4_XS +5%; Q6_K's 64-value slabs
  (DeepSeek's q_b) -7%, IQ2_S -10%, IQ3_XXS and Q2_0 level - those keep the LDS's (kRegAShape: by type and slab).
  a token's dense reads Qwen 23.2 -> 20.7 ms, DeepSeek 34.2 -> 33.1.
- the models (one round, the build before alternating; every hash the same): Qwen plain 25.90 -> 26.37 tok/s,
  drafted 43.39 -> 44.46; DeepSeek UD-IQ1_M plain (a chat question, 256 tokens) 15.0 -> 15.9.

### 0.5.5: Qwen's shared expert beside its routed ones - decode +8% (2026-11-07, low-power)

the decode's kernels are latency-bound (one at a time 78-83% of the memory's 242 GB/s, the small ones far less), so
two independent ones at once fill more of it. a small step's (16 tokens or fewer: decode, a draft's verify) shared
expert runs on a second stream (non-blocking: the null stream's implicit sync would serialize it) - an event after
the mixer (its inputs, b.mixed and the side copy in b.x16) and one at its end, which q4x_moe_sum waits on; the
routed experts meanwhile on the null stream, their f16 their own (b.xe16). the same kernels on the same inputs:
the same bits (every hash; the q4x tests). a race is not something the outputs show by chance - the routed
experts take longer, so a missing wait passed every test - so test_q4x_forward_gpu forces the order
(q4x_forward_side_spin: ~2 ms of the second stream's time before each shared expert) and checks single steps'
rows against the one batch's: the wait left out, it fails at the first.
- plain decode (512 + 128, two rounds alternating) 23.97 / 23.80 -> 25.83 / 25.69 tok/s (+7.9%); the MTP head
  drafting 40.25 / 40.01 -> 43.69 / 43.59 (+8.7%; at one-token steps alone +1.9 - the verify steps are its).
- **DeepSeek's the same way** (hip_ffn.c's shared on the second stream, ops_gather_sum_add waiting; the forced
  order in test_model_gpu, a missing wait caught): the same bits, no faster - UD-IQ1_M, two chat questions x 256
  tokens, two rounds against the build before: plain 15.4 -> 15.0 tok/s, drafted 28.1 -> 28.3. its shared expert
  already ran beside something - the host's wait for the routing event and the experts' reads - and the second
  stream added an event and a wait a layer. not kept (the diff in the session's notes); a quant whose decode is
  the GPU's (a profile's busy, not its reads) would be the case to try it again.
- **the next matrices read into the Infinity Cache on the second stream** (mall: a layer's chain - the DeltaNet
  pair 34 MB, then hc down / up and ssm_out, ~20 MB - those three streamed on the second stream as the pair starts;
  the layers rotated, every read cold): slower at every width - a layer 319 us plain, 351-361 at 16 blocks, 389 at
  64, 391-399 at 256 (the same outputs). the reads compete for the bandwidth the pair is using, and what they read
  is not there for the matrices after - not kept.
- **wave64** (gfx1151's 64-lane waves): its WMMA the same bits as wave32's - all 256 (lane, j) outputs of 4,096
  random cases (w64: lane l's value j row 4 j + l / 16). a token's tile on it (t64: Q6_K's 128-value slabs, the 8
  waves the K split, each partition's chain and the partials' order the library's - every row the same bits as
  mm_run's), its 64 lanes a slab's chunks between them: 10240 x 2560 175 -> 190 GB/s, 2560 x 6144 170 -> 174, but
  5120 x 8192 200 -> 193, 12288 x 2560 192 -> 186 - the loads in flight twice a wave's, the waves fewer and their
  instructions two halves each. a wash; the library stays wave32. pushed further (each the same bits): the next
  slab decoded ahead into registers (4 h8 a lane on wave64, cheap) 166-186 GB/s; a slab through half or a quarter
  of the LDS (occupancy 6 -> 8 / 14 waves a SIMD) 142-162 / 105-120 - occupancy is not the bound, a partition's
  chain is (each step after the one before: more of them, more round trips). and wave32's own spread across runs
  (10240 x 2560: 175-188) is as wide as wave64's first gain - a hybrid would buy noise.

### 0.5.5: DeepSeek's decode profiled, and WMMA's sums probed (2026-11-07, low-power)

a plain decode token (UD-IQ1_M, a chat question, 64 tokens, rocprofv3): 1,201 kernels, 68.2 ms on the GPU - busy
57.4, gaps 10.8 (7.7 the reads' waits). the dense mm 28.8 ms (203 launches) and wo_a's groups 5.9: ~6.6 GB of
dense weights a token at ~185-190 GB/s; the resident experts (q8's gate_up 7.8, group_tok 4.9); ~16 small kernels
a layer ~6.5 ms. the memory's ceiling (a plain 16-byte streaming read, 1 GiB): 242 GB/s - at low-power too (the
profile slows the GPU's clocks, not the memory's).
- **the shapes at a token** (dec_ds, from DRAM): q_b 191 GB/s, wo_b 192, wo_a's 8 groups 188, the Q8_0 shared
  expert 199-203, the logits 192; the Q5_K shared expert 135, q_a 135, kv 99. at 225 GB/s the big ones ~29 -> ~24 ms.
- **a lane's chunks consecutive in its row** (for wider loads: the same values to the same LDS places): slower -
  q_b 185 -> 140 GB/s, wo_b 190 -> 172, the logits 191 -> 169 (the 16 lanes of a row read neighbours today; spread
  over rows they do not, and the compiler merges nothing). wider loads need each type's block read by hand.
- **WMMA's sums, for a VALU decode of the same bits** (wmma_sem: 4,096 random 16 x 16 x 16 cases - mixed
  magnitudes, cancellation, a large accumulator - each output against a model of the hardware): an f16 x f16
  product is exact in f32, but no model of the 16 products' and C's sum matches - in order, reversed, a tree, the
  exact sum rounded to nearest or toward zero, groups of 4 exact, toward-zero trees in five pairings with C to
  nearest, aligned adders of 20-40 bits: 23-38% of outputs each. its error against the exact sum up to 4 ulps and
  more (4%), toward zero 3 times in 4; built cases fit a toward-zero tree with C to nearest, random ones do not. a
  token's bits the prompt's therefore need the WMMA at a token too - the tile as it is.

### 0.5.5: DeepSeek's resident set settled to a prompt - measured, not kept (2026-11-07, performance)

why: after a prompt the resident set is the profile's (a prompt's steps pick nearly every expert, so the swaps - the
coldest resident not picked in the step - all but stop), and a decode's first picks stream behind their routers.
UD-IQ1_M, an 8K prompt then 64 decode tokens (dbench, 8 against 72 tokens, the difference): 4.7 experts streamed a
token, 8.2 ms of a ~64 ms token waited on their reads - ~13%, the rest the GPU's.
- **the settle** (after a step of 32 tokens or more, before the next smaller one: each layer's hottest streamed
  experts - the prompt's picks - in place of its coldest resident ones, FWD_SWAP_MARGIN hotter, up to 16 a layer and
  2 GiB of reads, pinned together then waited on and copied): the same bits (test_model_gpu: the decode's logits with
  it off; every moved expert's memory its file's bytes - a map left unmoved caught there, not by the logits, the
  coldest resident ones too rarely picked). 289 experts settled; plain 15.6 -> 14.9 tok/s, drafted 19.6 -> 18.4: the
  decode's streamed picks 779 -> 738, 1,680 -> 1,585 - its reads cost more than they saved. a prompt's hottest
  experts are not the ones its continuation reaches for next.
- **the pool's alone** (no read: only the experts the pool still holds): 16 settled, 15.7 / 19.7 against 15.6 / 19.6.
not kept (the diff in the session's notes). and the ~13% the reads are is the most any read-side lever can give
here: the decode's ~56 ms on the GPU is the bigger part - next, profiled.

### 0.5.5: Qwen's decode measured - what does not help (2026-11-07, performance)

a plain decode token (rocprofv3, 64 steps after a 512-token prompt; the logits launch each step's end): 1,743
kernels, 42.3 ms on the GPU - busy 38.4, the gaps 3.9 (2.2 us each). the dense mm 21.0 ms (400 launches), the
experts' group 8.7 (144), the small F32 matvecs 3.0 (288), the rest ~5.7. llama.cpp's plain decode 26.2 tok/s to
our 23.7: the gap is these kernels' efficiency at a token, not the launches.
- **the dense matrices at a token** (dec1: each read from DRAM, the copies rotated past the cache): ~3.85 GB a
  token at ~181 GB/s - the DeltaNet's qkv + gate 200 GB/s, ssm_out / attn_output 178, the logits 210, the hc
  mixers' Q8_0 320 x 10240 / 10240 x 320 156-160, the shared expert's 129-134. at 230 GB/s 16.7 ms against 21.2:
  ~4.5 ms the most a dense-mm change could give.
- **the experts at a token each** (exp1: 10 experts a launch, the 512 rotated): IQ2_S gate / up 91 GB/s, IQ3_XXS
  114, IQ4_XS 129, IQ4_NL down 160, Q2_0 98 - 8.2 ms a token. a launch's time its experts' (1: 9 us, 2: 21, 5: 41,
  10: 58, 20: 97): each wave's K partition a chain of slabs, each slab's loads after the one before's work.
- **the unroll at a token** (U, a lane's chunks in flight - the sums unmoved): 8 (the shapes') 8.2 ms, 4 8.6, 2
  10.5, 1 13.6 - the loads in flight are what the chain needs, not the occupancy fewer registers buy.
- **the next slab touched** (a lane's row of it loaded at the slab's start, its wait at the slab's end): experts
  8.2 -> 8.4 ms, dense 21.2 -> 22.2. not kept.
- **HIP graphs** (a token's step captured - 1,737 nodes - and replayed; built on the per-thread default stream):
  decode 23.42 / 23.54 tok/s against 23.63 / 23.56 launched - ROCm's replay no faster than the launches. not kept.
what is left at a token needs the K partitions' chains shorter, which is the sums' order: decode as it is stands
until a design keeps prompt and decode the same bits another way.

### 0.5.4: the dense mm explored - what does not help (2026-11-06, performance)

why: Strata's fast set (its docs: a 128 x 256 WMMA GEMM for the prompt's FP16 projections, from 4,096 tokens) reads a
16K Qwen prompt at 946 tok/s against our 676; a 16K prompt here 24% dense mm, 22% experts, 21% small kernels, 18%
attention. the dense mm (both models' Q6_K / Q8_0) timed alone (Q6_K, Qwen's shapes, 2,048 tokens: 27-31 TFLOP/s,
~half the matrix cores' ~59 by our estimate) and counted (SQ_*: 70% of wave cycles waiting - 26% on memory, 24% on
instruction dependencies; VALU 4%; no LDS conflicts; 234 VGPRs, 6 waves a SIMD). every variant below the same
checksum (the same operands in each tile's order - a token's bits unmoved), each slower:
- **the tiles' WMMAs interleaved** (8 chains, not 8 WMMAs back to back): 9 TFLOP/s - 256 VGPRs and spills; 2 or 4
  chains a group, no spills, 9 too: a tile's 8 x loads in flight together were what hid the memory, not the chain.
- **A from LDS a step at a time, x double-buffered** (kPipe's for long slabs): 21-25 at 8 tiles (spills, 176 B); at 4
  or 2 tiles a block (no spills) 13-18 - a weight slab decoded for fewer tokens costs more than the 4% VALU said.
- **fewer waves (less K split)** at a token (mmsweep): 8 waves 195 / 178 GB/s (10240 x 2560 / 2560 x 6144), 4: 191 /
  160, 2: 169 / 176, 1: 160 / 132 - a big tile without the K split costs decode 18-26% (decode and prompt share the
  order), the head the exception (4 waves 228 against 208).
so the current tile is the best of its family here; a gain needs a different design (a block's x shared across more
rows through LDS at the same K split, or per-shape splits - each its own experiment at 1 and 2,048 tokens).

then the experts (a 16K prompt's expert path 33%: the matmuls 5.3 s at ~15 TFLOP/s, the gather 1.17, moe_sum 0.64,
the tables 0.55, swiglu 0.27; their counters 83% waiting, 54% on memory, VALU 2.3%):
- **kept**: the tables' placement an expert a block (tiles_kernel's one block scanned every pick an expert): 551 ->
  73 ms, the same tables (test_q4x_moe_gpu against a host stable sort).
- **the gate / up read in place** (mm_group by a slot's token, not the gathered copy): the same bits, slower - 16K 693
  -> 640 tok/s, 2K 794 -> 718: the gathered tiles' contiguous reads are what the kernel is fast on.
- **8K steps** (each expert ~160 tokens, its weights read once for them, not ~40): the experts 5.39 -> 4.16 s, but
  the side copies' f16 lost past MM_MAX_TOKENS (+1.19 s of conversions) and the DeltaNet's per-token kernels +0.76
  (their 4x buffers out of the cache) - net slower (24.6 against 23.7 s). worth it only with a step-wide x16 and the
  DeltaNet's passes chunked: ~1.5% left after the conversions, not yet.
- **the DeltaNet's columns over 4 or 8 blocks a head** (a column's sums its own: the same bits): 1,084 -> 1,029 /
  1,229 ms - its cost is a token's chain (q / k in, a sync, two 64-value dots, shuffles), not its 48 blocks.
- **the step-wide x16** (b.x16 a step's tokens, each chunk of MM_MAX_TOKENS at its own tiles: parked on
  park/x16-whole-step): the same hashes at 2K, 4K and 8K steps, the conversions gone (x16_kernel 941 -> 0 ms) - and a
  16K prompt at 8K steps level with 2K (23.17 against 23.27 s): the experts -1.05 s, the router -0.28, but gated_norm
  +0.30, swiglu +0.20, the DeltaNet +0.20, the dense mm +0.20, conv +0.17 - a 2K step's activations (~32 MB) stay in
  the 32 MB Infinity Cache, an 8K step's do not. the gain needs a layer's per-token part in 2K sub-batches and only
  the experts over the step (DeepSeek's FORWARD_SUBS shape): ~1 s of a 16K prompt (~5%, prompts past 8K only) for the
  forward's most delicate code (the DeltaNet's history and the attention's positions split mid-sequence) - not now.

the dense mm again (a harness hashing every bit of y at 1, 7, 16, 33, 100, 512 and 2,048 tokens against the current
kernel, Qwen's shapes; the current kernel itself 25.6-28.4 TFLOP/s run to run on 10240 x 2560). every variant below
the same bits at every count, each slower at 2,048 tokens:
- **R row tiles a block** (each wave all R over its own slabs, a slab decoded SC values at a time: an x fragment one
  load for R WMMAs): R 2 at 8 tiles 13 TFLOP/s (256 VGPRs, spills); R 2 at 4 tiles 23.6 (212 VGPRs, no spills - x's
  traffic halved, slower); R 4 at 2 or 4 tiles 10-15; R 1 decoded 64 at a time 27.1 (the parts cost nothing). so x's
  loads are not the bound: a slab decoded for fewer tokens is.
- **P token groups sharing a K-wave's decoded slab through LDS** (a decode for 256 tokens, not 128; every wave the
  same trip count, block barriers): P 1 (the current tile with block barriers, nothing else) 22.5 against 27.2 - the
  barriers alone 18%; P 2 at 8 tiles 22.7, at 4 tiles 18.5; P 4 15.6. the waves' independence (each its own slabs,
  no barrier until the sum) is what hides the latency.
what is left is the GEMM rewritten whole (the next slab's weights loaded under this one's WMMAs, at the same K split):
a large change, and its smaller form (x double-buffered, above) was slower. the dense mm is 24% of a 16K prompt, so a
20% faster kernel is ~5% of it; the attention (18%, and growing with the prompt's square) is the better next look.
- **the weights decoded to f16 once, then the same tile on them** (no decode, no LDS but the sum's: the same bits):
  slower - 10240 x 2560 at 2,048 tokens 3.76 -> 5.28 ms with the decode, 4.93 without (the f16 2.4x the Q6_K's
  bytes); the row blocks' token blocks side by side 7.3-7.7. the decode in the tile is cheaper than the bytes it
  saves: the bound is the waves' own operands, none shared - a GEMM sharing them (a block a 64 x 128 tile, the
  partitions in turn, a running sum: the same order) is what is left, its barriers to be hidden.
- **the tables' placement for few picks** (kPlaceInline, 256): a decode token's 10 picks placed by the tiles kernel
  itself, not a second launch - the second cost decode 1.2% (23.8 -> 23.5 tok/s, 3 of 3 rounds); now 23.65 against
  0.5.3's 23.67, the same tables (test_q4x_moe_gpu: 30 picks and 2,560).
- **DeepSeek's prompt step, the packs' settings** (UD-IQ1_M, 1M context, drafted, budget auto; apibench through
  osmos-api, two rounds each): 2K steps 262 / 355 / 455 tok/s (2K / 4K / 16K prompts), drafted answers 32.7 / 20.0 /
  27.8; 4K 262 / 390 / 536, -1 to -2%; 8K 253 / 381 / 578, -6 to -10% (the budget 99.9 -> 98.6 -> 95.8 GiB: fewer
  experts resident). the packs keep 2K; osmos-api's `max_tokens` the choice.

### 0.5.3: DeepSeek against Maya 1.1.56, and bigger prompt steps (2026-11-06, performance)

- **a prompt step's reads**: DeepSeek's prompt is the SSD's (a 2,048-token step touches nearly every expert, the
  streamed ones read again each step). the step was already a setting (FORWARD_SUBS x 2,048; a layer's experts run once
  over every sub-batch): UD-IQ1_M's 8,192-token prompt 470 -> 589 tok/s at 8,192-token steps (2K: 304 -> 288), the
  budget 105.9 -> 102.9 GiB (the experts' step buffers), decode -2 to -3%, every answer's hash the same.
- **the head-to-head** (~/bench/h2h-056/perf.sh: Maya 1.1.56 rebuilt and calibrated, warmed; two interleaved rounds a
  pack, the order swapped in the second; memory sampled a second apart, memlog.sh): UD-IQ1_M prompts 300 / 445 against
  241 / 408, drafted 33.5 / 27.6, plain 17.1 / 17.0; UD-IQ1_S 327 / 488 against 258 / 436, 40.6 / 34.5, 19.4 / 19.3;
  osmos's 8K prompts at 8K steps 557 / 595. agents (UD-IQ1_M, under tools/power.py): osmos 440.5 s, first token p95
  55.5 s, 6.96 J an answer token, peak GTT 109.7 / RAM 116.9 GiB; at 8K steps 421.7 s, 32.8 s, 6.68 J; Maya 547.7 s,
  100.3 s, 8.81 J, 112.5 / 120.9 GiB. Maya 1.1.56 on these GGUFs is 1.1.55 (its 1.1.56 Halo gains are EXL3's).
- **at Maya's memory**: osmos at a 108 GiB budget (auto: ~106): plain 17.0-17.1, no faster; drafting and 8K steps
  refused at 108 ("GPU memory refused": fails closed) - auto already at the useful edge.
- **perplexity** (the first 8,192 ids of calib16k.txt, BOS + 8,191 scored; osmos bin/ppl budget 100, steps of 512;
  Maya maya-ds4 --ppl, one forward): UD-IQ1_M **2.4579** against 2.4649, UD-IQ1_S **2.5006** against 2.5023 - osmos's
  own published numbers to the digit. Maya's --ppl keeps every row's logits on the host (~4 GB) beside its full
  memory: the OOM killer took it (exit 137) until --reserve-mib 8192 (it moves experts, not arithmetic).

### 0.5.2: YaRN to a million positions (2026-11-06)

the model card (Qwen/Qwen3.8-Flash-Next, "Processing Ultra-Long Texts"): native 262,144; past it static YaRN,
rope_type yarn, factor 4.0 over original_max_position_embeddings 262,144 for 1M - and, its note, static YaRN "may impact
performance on shorter texts": turn it on only when the context needs it, its factor the context's ratio (2.0 for
512K). so:
- **q4x_rope(dim, base, native, ctx)**: plain at or below the native context (today's rotation, its bits); past it
  factor ctx / native, llama.cpp's YaRN - ext_factor 1, beta_fast 32 / beta_slow 1 its correction dims
  (ggml_rope_yarn_corr_dims' floor / ceil), the angle freq_scale theta mixed with theta by the ramp, the pair's cos
  and sin times 1 + 0.1 ln(factor). one helper (kernels/rope.h, rope_cs) for every rotation - the attention's q and
  k, the indexer's query and its pooled keys, the head's.
- **the angle at a million positions**: an F32 angle's last bit is ~0.06 rad at 700,000; the plain rotation keeps
  its running product (ggml's CPU rope cache: the bits of 0.5.1), YaRN's takes llama.cpp's GPU form, pos
  theta_scale^i - against llama.cpp's own at 700,000: 1.7e-6 (the running product: 2.1e-3, the two roundings apart).
- **the forward's rotation** its context's (q4x_forward_create), in its identity: a 262K state is not a 1M one's.
  OPS_Q4X_MAX_KEYS 1,048,576: the Q8_0 cache ~13.6 GB at 1M, the pooled keys ~1.7 GB, the weights 78 - ~93 GB.
- **held to** (test_q4x_attn_gpu, qwen_dump QWEN_DUMP_YARN=4 and QWEN_DUMP_POS0): q and k normed and rotated
  against llama.cpp's at positions 0 .. 255 (6.9e-8 / 6.4e-8) and 700,000 .. 700,255 (1.7e-6 / 1.9e-6); mutants (no
  magnitude, the betas swapped) caught; the plain rotation the same ids as 0.5.1 (4K and 16K prompts).
- **perplexity with YaRN** (factor 4: a 1M forward on 8K / 16K of text):

  | tokens | osmos plain | osmos YaRN | llama.cpp YaRN F16 | llama.cpp YaRN Q8_0 |
  |---|---|---|---|---|
  | 8,192 | 2.7143 | 2.7256 | 2.7067 | 2.7196 |
  | 16,384 | 2.2732 | 2.2839 | 2.2859 | 2.2911 |

  YaRN's cost on short text +0.4 / +0.5% (the card's note); against llama.cpp on its Q8_0 cache +0.2% / -0.3%.
- **past the native context** (osmos-api, a 1M config): a fact at 10% of a 394,045-token document (the calibration
  text over and over, numbered) asked for at its end - 355K tokens back, past the native 262,144 itself: "The woman's
  name was Marisol Quintero, and she painted the lighthouse's door green." word for word; the prompt 952 s (414
  tok/s). the first needle, a "secret passphrase for the vault", the model found and refused - "a prompt injection
  attempt": the needle's wording, not the context.
- **the 1M forward on short text** (performance; the 262K's beside it): prompt 2K 745 tok/s (810), plain decode 22.97
  (23.18), drafted 34.9 (40.4 - the head's acceptance 59 -> 50%: trained without YaRN, it and the model agree less
  under it). the prompt's -8% not the rotation's cost (a few VALU a pair): open, for 0.5.3.
- **the pack**: qwen38-ud-iq3_xxs-1m, the same files (installer: packs.json), rig's row 1M with the card's 256K of
  reasoning a turn; the 262K pack the default - the card's advice, and the numbers above.

### 0.5.1: decode and prompts, profiled (2026-11-06, low-power)

rocprofv3 on both (a decode token: a 65-token run less a 1-token one), each change A/B'd at low-power against a v0.5.0
build from its tag (interleaved, twice; tools in the scratchpad: the old q4x_bench and the new, the same ids):
- **Qwen decode, 40 ms of GPU a token** (1,886 launches): Q6_K's dense matmuls 16 ms (~195 GB/s), the experts 9.1
  (~110 GB/s), our small kernels 6.2, the Q8_0 mixers 5.7, the F32 matvecs 2.7, ~3.7 ms of gaps. **DeepSeek's**: 51
  ms GPU of ~63 (the rest the SSD's experts), Q6_K ~22 ms.
- **the bound the guarantee sets**: mm at one token is ~180 GB/s on Q6_K at best (every shape swept), the matvec 230
  - mm's sums at every token count are what keep a token's bits its batch's. the experts the same: decode-bound (IQ3_XXS
  ~100-130 GB/s, 10, 20 or 40 matrices a launch within 12%: not the launch).
- **kept** (each the same ids as v0.5.0):
  - the attention's cache read 8 values a load, a block's scale once; then K and V a block ahead in registers.
  - **the attention's V^T stores**: a wave's lanes along a key's dims wrote 16 lanes to one bank pair - 16-way
    conflicts, 5.1 G cycles against the LDS's 1.6 G (SQC_LDS_BANK_CONFLICT). V's lanes along the keys: 0.16 G, the
    kernel's wave cycles -45%.
  - **the DeltaNet's q / k rows**: a lane's half and its pair's 64 floats apart, one bank (4.08 G conflict cycles to
    1.38 of LDS); the high half a float on: 0.03.
  - a block's output combined in the next mixer's norm launch (q4x_hc_combine_norm: the MoE's, the attention's, the
    head's) - ~100 launches a token fewer.
- **measured and not kept**: the attention's S once a round of 64 keys (bits the same, 37% slower: 52 KB of LDS, one
  block a CU); S's dims split over the waves (7.5% of the kernel, its bits moved: not worth them).
- **the Q8_0 mixers' K split across blocks** (320 x 10240: 20 blocks for 40 CUs, the guess its idle CUs): 2 parts
  127 GB/s, 4 parts 119, against 154 unsplit (test_mm_gpu at a token) - the second launch and the parts' round trip
  cost more than the CUs gave; the unsplit already at the matvec's 159 there. not kept (a split by the rows also made a
  row's bits its matrix's height's - test_mm_gpu's pair caught it; by the columns alone it held). test_mm_gpu now times
  and holds Qwen3.8's two mixer matrices.
- **the scan**: every kernel's SQC_LDS_BANK_CONFLICT against SQ_INST_CYCLES_LDS, both models - the matmuls clean;
  DeepSeek's worst its scores kernel (30% of its LDS cycles, 1.4% of the time). DeepSeek's prompt is the SSD's (the
  GPU busy 11 s of a 132 s run): no kernel moves it.
- **Qwen at low-power** (v0.5.0 -> now, two rounds each): prompt 4K 569 -> **671 tok/s (+18%)**, plain 23.1 -> 23.5
  (+1.8%), drafted 39.0 -> 39.8 (+2%).
- **at performance** (the release's once, v0.5.0's build beside it; every ids hash the same):

  | | v0.5.0 | 0.5.1 | |
  |---|---|---|---|
  | prompt 2,048 | 700 | **790** | +13% |
  | prompt 4,096 | 635 | **756** | +19% |
  | prompt 8,000 | 591 | **714** | +21% |
  | prompt 16,384 | 561 | **696** | +24% |
  | prompt 65,536 | 501 | **640** | +28% |
  | decode at 16K, plain | 21.2 | 22.4 | +6% |
  | decode, plain / drafted | 23.1 / 39.5 | 23.7 / 40.5 | +2.6% |

  the gain grows with the context: the attention's share of a prompt does (llama.cpp at 2K / 8K / 16K: 520 / 489 /
  463 - osmos now +52% / +46% / +50%).

### 0.5.0: DeepSeek unchanged (2026-11-06, performance)

the kernels Qwen shares (mm, mv, quant.h, block.h) and the engine's and server's draft path (oseq_draft_all;
DeepSeek's draft_all NULL: one lane at a time, as before) moved for Qwen. held: osmos-serve's token streams the
v0.4.0 binary's (built from its tag, the same libevt) on 16 requests - each the same hash as 0.4.0's own check
(~/bench/v050-streams.log); the DeepSeek GPU tests pass (test_forward_gpu, test_lane_gpu skipped: GSQ-RCO's dumps
not on this box, as before); dbench UD-IQ1_M plain 17.1 / 17.1 / 17.0 tok/s, drafted 35.1 / 27.7 / 38.0 (33.6 the
mean: 0.3.2's), each question's hash the same plain and drafted.

### correctness first: Qwen held as DeepSeek is (2026-11-06)

the operator's: osmos's DeepSeek answers read better than maya's on the same files - the arithmetic held to a
reference, every sum in a fixed order. Qwen is held the same way before any speed work:
- **the types**: Q2_0, IQ3_XXS, IQ4_XS each against ggml's dequant, bit for bit (as every type here).
- **the forward**: a block at a time against llama.cpp's intermediate tensors on fixed ids (llama-eval-callback), then
  the logits' KL divergence over a real text - ~0, its max named.
- **perplexity**: bin/ppl on the 8,191 tokens of mixed text and code DeepSeek's 2.459 is measured on, against
  llama-perplexity on the same file and text - osmos's at or below llama.cpp's, never above; a README row.
- **the limit**: the BF16 model (~250 GB) does not fit here, so the reference is llama.cpp on the same quant, not a
  PyTorch oracle: it holds our forward, not the quantization's cost (unsloth's own KL figures speak to that).

### the baseline: llama.cpp on this box (2026-11-05, performance)

llama.cpp 68d20b8 (2026-10-29), its HIP build for gfx1151 (~/Projects/llama.cpp/build-hip), UD-IQ3_XXS (77.87 GiB;
llama.cpp names it A3B: ~3B active a token), all layers on the GPU, flash attention:
- coherent: "What is 17 times 23?" - its thinking short and right, the answer 391 (greedy).
- llama-bench, 3 runs: prompt 512 415 tok/s, 2,048 419; decode (128) **26.3 tok/s**; the package 67 W mean (87
  peak) - at performance, under half the DeepSeek decode's ~130 W: not the memory's rate that bounds it.
- its decode traced (rocprofv3, 64 tokens; the trace's own overhead inflates the wall, not the kernels): 3,040
  kernels a token, the GPU busy ~34 ms of a token's ~43; mul_mat_vec_q 73% of that (545 launches a token: Q6_K's
  dense projections and head the most, ~13 ms; the experts' IQ4_NL / IQ3_XXS / IQ3_S ~6 ms; Q8_0 ~5 ms), the F32
  matvecs 9%, every other kernel (the GDN's delta rule 0.55 ms, its conv, the gated residual, top-k) a few percent
  each and most of the launches.
- the bound, from the file's tensors (not llama.cpp's "A3B" label - unsloth's 6B activated is the right one): a token
  reads ~3.5 GB of dense weights (the GDN / attention projections Q6_K ~2.6 GB, the gated residual's down / up Q8_0
  0.67 GB, the F32 router 0.25 GB, the head 0.52 GB), ~1.0 GB of experts (10 of 512), and the GDN state in and out
  (~0.23 GB F32) - ~4.7 GB; the n-gram table (28.8 GB) and the token embedding are lookups. at the ~170-200 GB/s
  osmos's kernels read here: ~26 ms, ~38 tok/s - llama.cpp's 26.3 (~124 GB/s) is ~70% of it: ~1.4x for a token at
  a time, not more. the gain is the verify's: a drafted block reads the dense 3.5 GB once for all its tokens (as
  DeepSeek's 17 -> 33) - MTP (the separate mtp-*.gguf; unsloth: 1.3-1.7x). targets: plain ~33-36, drafted ~45-60.

## 0.4.0: one engine interface, two families (design, 2026-11-05)

why: osmos-serve, dbench and the tests call DeepSeek's forward by name (Forward, Seq, Drafter: ~30 functions). a
second family behind the same server needs one shape both forwards present - the server's, nothing more. 0.4.0 is
that shape with DeepSeek alone behind it: no Qwen code, no feature, every bit the same.

- **what the server uses** (tools/serve: main, build, conv, single, multi, round): create from the files and options
  (budget, max_ctx, max_tokens, picks, no_guess, the table, the overlay, the CPU lane, the drafter's dir) and destroy;
  a sequence - create, destroy, prompt(end), rollback(n), position, state bytes, save, load (osmos-serve's slots,
  forward_identity their key); forward_batch over sequences and their tokens, forward_greedy on a step's rows,
  forward_logits; the drafter - seed(seq, from, to), draft(seq, y, floors) -> its drafts and confidences; the
  facts the server sizes by (a decode step's most tokens - (n_experts - 1) / n_used today -, the drafter's window,
  its block); counters (budget, room, swaps, waits, guesses, CPU-lane picks). forward_step only as batch of 1.
- **the shape**: include/osmos/run/engine.h - `Engine` (opaque), `EngineSeq` (opaque), `EngineOptions` (the union of
  the options above; a family refuses one it has no use for by name - fail closed), and the calls above as
  engine_* / eseq_*. inside, one table of the family's functions (a struct of pointers, filled by the family's
  engine_<family>.c); engine_create reads `general.architecture` and picks the family - deepseek41 (the forward as it
  is), later qwen4exp - or refuses the file by its name. a family's own headers (forward.h, drafter.h, weights.h)
  stay for its tests and tools; the server includes engine.h alone.
- **what moves**: src/run/hip_engine.c (the dispatch), src/run/hip_engine_ds4.c (DeepSeek's table: each a call into
  the forward as today); tools/serve onto engine.h; the server's sizing facts asked of the engine, not read from
  Geometry. nothing in the forward changes but seq_reach (rollback's reach, said). dbench stays DeepSeek's: its
  probes (ROUTES_OUT), picks dump and CPU lane's threads are the family's instruments - the interface would carry
  them for one family; a family's bench is its own. the names: libevt has Engine / engine_create, so the interface
  is Osmos / OsmosSeq / osmos_* / oseq_*.
- **a step's rows**: DeepSeek keeps a long step's last sub-batch's logits (MM_MAX_TOKENS), the server computed the
  row ((k - 1) % MM_MAX_TOKENS); the interface takes the batch's own row numbers and refuses a row not kept - the
  family maps them.
- **done when**: every CPU and GPU test passes (test_engine_gpu: the interface's tokens, drafts, logits and saved
  state the family's own calls' bits); osmos-serve's token streams the v0.3.2 binary's on the same requests (single
  and --parallel, drafted and not); its parallel and slot tests pass; the agents bench level with 0.3.2 in one
  session (the call is one indirect jump a step: nothing to measure, measured anyway).

- **measured** (2026-11-06): every CPU and GPU test passes (test_engine_gpu: 22 tokens, 20 drafts, the last step's
  129,280 logits and a saved state the family's own calls' bits; a refused load leaves the sequence empty, as
  seq_load's contract says; a 2,100-token step's rows 2,048 - 2,099 served by their own numbers, 2,047 refused; a
  mutant without forward_lane caught); osmos-serve's token streams the v0.3.2 binary's on 16 requests (the five
  questions greedy and drafted, a 2K prompt, a continued turn reusing 75 tokens, four at once - ~/bench/v040-streams.log);
  parallel_test and slot_test pass; the agents bench at performance 447.6 s, 7.07 J an answer token (v0.3.2 the
  evening before: 442.5 / 448.7 s, 7.07 J) - level.

what the second family brings to the shape (designed now, built in 0.4.x, so 0.4.0 does not have to move again):
- **a recurrent state**: Qwen's 36 Gated DeltaNet layers hold ~113 MB a sequence (48 x 128 x 128 F32 a layer) and a
  conv tail, not a cache a position indexes. rollback(n) - a verify's rejected drafts, a conversation cut back - is a
  restore, not a move: the verify writes the state after each of its rows (a block of k: k snapshots, ~0.7 GB a
  sequence at k = 6; ~37 GB of the box is free with the whole model resident), and rollback takes the row's.
  SEQ_MAX_BACK's reach beyond a verify (conv_reach's common part) holds for attention only: the family says how far
  back it can go (engine_reach), and the server reads the prompt again from the last state it holds when farther.
  save / load carry the state as they carry the cache (its bytes the family's).
- **its drafter**: MTP (the file's 4B multi-token head) behind the same seed / draft pair - its block its own
  (engine_block), its floors the server's.
- **its text**: Qwen's pre-tokenizer (the file's tokenizer.ggml.pre names it `qwen35`: llama.cpp's name for the split
  Qwen has kept since 3.5, not the model's version - the file is Qwen3.8-Flash-Next) - a split of its own, beside
  deepseek-v3's in src/text, its chat template (the file's jinja, ported to C and held byte for byte to its output on
  fixtures, as DeepSeek's encoding is), eos 248046, a native context of 262,144 (its own max). osmos-api picks the
  family's text by the architecture as the engine does.
- **resident whole**: ~78 GB, nothing streamed - the budget, picks, swaps and guess counters report zeros, a CPU lane
  is refused (its experts IQ3 / IQ4 / Q2 have no lane kernels).

## the installer (design, 2026-11-04)

the operator's: one command from a stock Halo to a pack ready to run - and, a nice touch, from the files a user has
already. `tools/install/` (python, the standard library alone; `hf` for downloads - installing is not running).
- **the manifest** (`packs.json`, the source of truth): every file a pack reads, by id - its repo, the commit it is
  pinned to (never a branch), its path there, its bytes and SHA-256; and each pack - its model shards, its Engram
  table and the shard slot the table takes (no, count), its picks profile, its drafter, its overlay (abliteration,
  opt-in) and its tested settings (budgets, the guess off, drafted). a file of ours not yet published names the repo
  and no commit: found among the user's files or refused, never fetched unpinned.
- **the table's stamp**: unsloth's MXFP8 table is published stamped 1 of 1; a pack reads it as its shard slot. its
  hash checked canonically - the two header values (split.no, split.count) read as published - so a table already
  restamped (this box's) verifies too. the installer stamps only files it downloaded; a user's file another stamp
  than the slot is copied (a reflink where the filesystem has them) and the copy stamped. it never writes a file it
  did not create.
- **the user's files** (`--have DIR ...`): each manifest file looked for by name under the directories given, and
  taken only if its bytes and SHA-256 are the manifest's (`--trust-size`: bytes alone, the user's call, said so).
- **the host**: a gfx1151; ROCm; the GPU memory limit (ttm's pages, reported - raising it is a system setting, the
  user's); free disk for what is missing. a failed check stops with why.
- **the result**: `<models>/<pack>/`, the shards linked by their names, the table as its slot, `osmos.json` (the
  model's first shard, the picks, the drafter, the overlay if asked, the budgets and flags) and the command to run.
  the engine built from this checkout (`make`, the HIP library, the tools).
- **the launch** (the operator's): the installer ends at a model one can talk to - `--serve` starts osmos-api on a
  port, or `--rig` registers the pack in rig (~/Projects/rig: the agent runtime that launches and routes local
  models): a row merged by id into `~/.rig/models.json` - the provider half (window, maxTokens, reserve,
  keepRecent) and the child half rig launches (`command` with `${PORT}`, `port`, `aliases`, `stopGrace`, `places`)
  - no other row touched, the file replaced whole (written aside, renamed); and, asked first (or by flag), the
  default model in `~/.rig/settings.json`. rig probes `/health`: 503 while loading, 200 when ready.
- **the tests** (`tools/install/test_install.py`, unittest, no network): the manifest's checks (an unpinned file,
  an unknown id, a slot out of range, refused); the stamp read, written and hashed canonically on a small GGUF; the
  user's files found, a wrong hash refused, a wrong stamp copied not written; a pack laid out from local files.
- **versions side by side** (0.9.2, `versions.py`): `--upgrade [VERSION]` clones the tag beside the others
  (`~/.local/share/osmos/<version>`, or `$OSMOS_VERSIONS`), builds it there, checks its `osmos-api --version`, then
  moves it into place - nothing half-built is left where a row could run it. rig's rows move by their `command`
  alone: by default the rows on the newest version built before (the ones following releases; a row kept on an
  older version stays), or `--rows ids|all`. osmos-api refuses a key it does not know, so one shared `osmos.json`
  would break every older row the day a newer installer writes a new key into it: each version reads its own
  `osmos.<version>.json`, written once (from the shared file) and never again - the version a row leaves frozen as
  well as the one it takes. every move is journaled (`upgrades.json`); `--rollback` restores the last one's
  commands on the rows it left as they were (a row edited since is said and left alone). `--versions` lists them
  and the rows on each; `--prune` names the versions no row runs (the newest kept), `--yes` removes them.
  `--rig` keeps a row's keys the pack does not set (0.9.2: the row was replaced whole).

## osmos-api: the engine as an OpenAI-compatible server (design, 2026-11-04)

the operator's: osmos served as rig serves its models - `POST /v1/chat/completions` (streamed as server-sent events,
or whole), `GET /v1/models`, `GET /health` (503 loading, 200 ready) - in C, no Python at runtime: a new binary,
`osmos-api --config <pack>/osmos.json --port N`, over the engine osmos-serve drives (the conversations kept, several
at once, drafting).
- **the tokenizer**: the GGUF's own (tokenizer.ggml.tokens / merges / token_type, pre "deepseek-v3"): byte-level
  BPE - the pre-tokenizer's split (its regex's classes over Unicode categories), bytes to the GPT-2 alphabet, merges
  by rank. checked token for token against Maya's (its pack's tokenizer, the corpus the bench used) and llama.cpp's
  (llama-tokenize), decoded back byte for byte; special tokens matched whole.
- **the template**: DeepSeek-V4.1's chat encoding (its encoding.py, as maya's serve/ds41_encoding.py ports it, MIT):
  system, user, assistant, tool turns, thinking on or off, reasoning effort - checked against maya's golden chats
  (serve/chat_golden.json) byte for byte.
- **the wire**: HTTP/1.1 on libevt (which osmos-serve links), one connection a request's stream; a request's tokens
  to a lane (osmos-serve's multi.c), each token detokenized as it lands (a partial UTF-8 sequence held); `stop`,
  `max_tokens`, `stream`; sampling greedy (the engine's) - temperature and top-p refused by name until sampling is
  built, not ignored.
- **the order**: the tokenizer and its tests; the template and its tests; the server - a request against a fake
  engine (the protocol's), then the real one; then the installer's `--serve` / `--rig`.
- **the process** (decided with the tokenizer and template done): osmos-api runs osmos-serve as its child (the
  protocol over pipes: `--parallel N --serve`, the pack's flags from osmos.json) and is the rest - HTTP, the
  tokenizer, the template - as maya's front drives maya-ds4. one engine reader thread routes the child's lines by
  rid (T, PP, DONE, ERR) to the request waiting on them; a thread a connection, their number capped; a request's
  disconnect STOPs its rid.
- **the mapping** (maya's frontend.py for DeepSeek, and what rig sends): `tools` onto the first system message (an
  empty one put first if none); role `developer` as system; an assistant's `reasoning` as its reasoning_content.
  thinking on unless `chat_template_kwargs.enable_thinking` is false, `reasoning_effort` is "none" or
  `thinking.type` is "disabled"; the effort `reasoning_effort` (or chat_template_kwargs') - "minimal" / "low" 50,
  "medium" / "high" 75, "xhigh" / "max" 100, an integer 1-100 itself (rig's row names low / high / max).
- **the answer**: streamed - reasoning_content deltas until </think>, content deltas after, nothing past the start
  of a DSML calls block; a text that could still become one of those markers (or ends inside a UTF-8 character)
  held until it cannot. at DONE the whole completion parsed (chat_parse): its tool calls one last delta (ids
  call_<rid>_<n>), finish_reason tool_calls / stop / length, usage and timings, then [DONE]; a completion out of the
  format answered as its text (content), stop - but since 0.5.11 one whose turn ended (stop) out of the format is
  an error (#25: a 500, a stream's error event), never its text as an answer; cut by max_tokens ("length") its text.
  the stream stops at a special token's text the parse refuses as at a calls block. whole (stream false): the same,
  one message.
- **built** (2026-11-04): tools/api (`make api`) - request.c (the mapping; sampling, stop strings, n > 1 and a
  forced tool_choice refused by name), answer.c (the stream's holding back), reply.c, engine.c (the child dies with
  the server: PR_SET_PDEATHSIG), http.c, config.c (osmos.json read whole; an unknown key refused). tested against a
  scripted engine (tests/api, `make api-test`: health while loading, thinking and tool-call streams, a whole answer,
  length, refusals, a client gone -> STOP, the engine gone -> the server exits; each check seen failing on a mutant),
  then on the real one: the installed ud-iq1_s pack (drafter and overlay) answered a thinking question, a tool call
  and the tool's result round trip, 29-37 tok/s drafted on short answers.
- **one context: 1M** (the operator's, 2026-11-04): both packs, osmos-serve's default, 1,048,576 tokens; rig's row a
  reply of 256K tokens (maxTokens, its thinking and answer: rig's thinkingBudget is Anthropic's alone), as much kept
  free (reserve). the state is ~0.9 KB a token as measured before (~0.85 GiB at 1M); what did not fit was the
  indexer's scores - a step's 2,048 tokens by every row they could see, F32: this model's ratio-1 layers make that
  every position, 8 GiB at 1M (measured: 1M took 8.35 GiB more than 64K). the step is now scored in chunks of
  tokens, at most FWD_SCORE_BYTES (512 MiB, the 64K size: one chunk there) - each token's scores, bits and picks its
  own, so no bit moves. tests/gpu/test_longctx_gpu: 1M 0.71 GiB over 64K (8.21 before), the last logits the same bits
  at both; seen failing before the change and on a chunk-offset mutant.
- **the budgets at 1M** (osmos-serve to READY with the packs' drafter, dspark-iq2xs; the edges to half a GiB): IQ1_S
  plain 107.5, drafted 102.5; IQ1_M plain 107.5, drafted 101.5 - the packs 1 GiB under: IQ1_S 106.5 / 101.5, IQ1_M
  106.5 / 100.5. (IQ1_M's drafted edge was first measured at 98 beside the original 7.97 GB drafter by mistake - the
  packs ship the 4.68 GB requant; that drafter is deleted now, its tests on dspark-iq2xs.)
- **decode at those budgets, 1M** (~/bench/1m-b, the quiet-box bench's method: three prompts, two interleaved rounds,
  every answer's hash the quiet-box run's): IQ1_S plain 18.8, drafted 37.5; IQ1_M plain 16.0, drafted 28.6 tok/s -
  against the 64K run at 110 / 103 GiB: 19.1 / 38.0 and 16.5 / 29.6 (-1.4 to -3.4%: the experts' smaller room, each
  GiB fewer misses read from the SSD).
- **published**: huggingface.co/mrsirg97-rgb/osmos-evo-1017 (public, MIT: DeepSeek's DSpark weights, maya's packing,
  ggml's quantizers) - the drafter and both picks profiles; packs.json pins its commit.

## the budget sized to the GPU, and Maya 1.1.53 (2026-11-04)

- **why**: a pack's fixed budgets were this box's limits less 1 GiB - another Halo (a BIOS split, a desktop holding
  GPU memory) starts short of them and is refused, and a budget picked for one setup (the bench's 100 GiB drafted)
  leaves memory idle in another. first shipped as a shrink-only correction (the free memory the pack was measured
  beside, less what is missing): it never fills a bigger room. replaced the same day, before the release.
- **the sizing** (osmos/run/fit.h, `--budget auto`, osmos-serve's and dbench's default way): fit_sized builds the
  engine whole - the forward, every lane's sequence, the drafter - at budget 0 (the forward's dense weights alone:
  forward_budget says how much), reads forward_room (the GPU's free memory less the expert pool's room, which the pool
  takes only as experts first stream), and builds again with that room but FIT_HEADROOM (1 GiB) given to experts,
  until the room is within FIT_SLACK (256 MiB) past the headroom, FIT_BUILDS (5) at most. the pool's room is twice a
  layer's streamed experts, so it shrinks as the budget grows: each step's room is an underestimate the next corrects,
  never past the fill. a first version took one step from the dense build and undersized by ~6 GiB (that build's pool
  is every expert's): caught by test_fit_gpu and by its plain run choosing 103.3 where 110 had run.
- **measured**: test_fit_gpu (UD-IQ1_M, 64K, 2,048-token steps): 8.00 -> 100.40 -> 106.24 GiB in three builds, 1.21
  GiB left. the bench's runs, the same budget both rounds: UD-IQ1_M plain 109.97, drafted 104.75, prompts 106.75;
  UD-IQ1_S 110.79 / 105.55 / 107.55 (dbench's 512-token decode steps take less than osmos-serve's 2,048).
  against the hand-picked budgets (110 / 100 / 106): plain the same, drafted +3.7% (UD-IQ1_M 28.6 -> 29.7) and +4.8%
  (UD-IQ1_S 36.5 -> 38.2), prompts +0-4% (~/bench/auto).
- **Maya 1.1.53** (`./maya.sh --bench`, its configs `maya-ud-{nodraft,dspark}.json` / `maya-s-*.json`: 64K, its own
  8 GB DSpark, `--threads on`; UD-IQ1_S packed by its tools/ds4/pack_gguf.py, its lane calibrated (`--calibrate
  --no-start`) and its expert profile warmed by a discarded run first - the warm-up 17.7, the next 19.2 tok/s), each
  engine in a fresh process, two interleaved rounds (~/bench/maya-1.1.53, ~/bench/maya-1.1.53-s): plain a tie (UD-IQ1_M
  16.5 / 16.5, UD-IQ1_S 19.2 / 19.3); drafted osmos 29.7 / 28.1 and 38.2 / 35.4; prompts 2K 298 / 237 and 330 / 261,
  8K 450 / 404 and 482 / 429. the router's guess on lifted osmos's 2K prompt 290-297 -> 321 (one run): not taken - off
  is the packs' setting and wins the agents below.
- **the headroom kept** (0.1.3): the first rig session left 0.61 GiB free, under the 1 GiB the sizing promises.
  osmos-serve's builds (now each a NOTE line): 0 -> 94.97 -> 101.16 GiB left 87.97 / 7.19 / 0.61 - the last step's
  6.19 GiB of budget took 6.58 of memory: a resident expert's units take ~6% past its bytes, and fit_sized assumed a
  step could only undershoot. the memory also moves in ~0.93 GiB steps here (100.85 GiB left 1.54, 101.08 left
  0.61): no budget lands in a 256 MiB window. fit_sized now aims each step by the cost measured between builds,
  keeps a bracket (the largest budget that left the headroom, the smallest that did not or was refused), stops in
  the window or where the bracket closes within FIT_SLACK, and never keeps a build short of the headroom when one
  that left it is known. on this box: 100.85 GiB, 1.54 GiB left, in six builds (~90 s to READY, ~40 before);
  test_fit models the pool's shrink, a 6% and a 12% overhead, refused steps and 0.9-1.0 GiB memory steps.
- **agents** (tools/serve/agent_bench.py under tools/power.py, the energy over the bench's own window: power.py's
  samples between agent_bench's printed epochs; ~/bench/agents, ~/bench/agents-auto), UD-IQ1_M, 4 x 8 seed 1, 131K:
  osmos (auto) 440.1 s, first token p50 / p95 5.75 / 58.3 s, turn done 44.1 / 100.1 s, 134.2 W, 7.38 J an answer
  token; osmos at the searched budget (100.5 GiB, the limit in that setup less 1) 453.7 s, 7.47 J; Maya 546.6 s,
  6.63 / 90.9 s, 55.9 / 124.9 s, 123.6 W, 8.44 J. the UD-IQ1_S agents runs were not run (UD-IQ1_M decided it).
- **a 131,072-token prompt** (tools/serve/drive.py, one GEN of ~/bench/osmos-prompts/p131072.txt: BOS, 130,879 tokens
  of this repo's DESIGN and README text, 192 of calib16k; ~/bench/long), UD-IQ1_M, one run each: osmos (1M context,
  auto, guess off) its first token at 258.9 s (506 tok/s), Maya (`--max-context 139264`, its drafter off) 273.5 s (479
  tok/s); the 8 tokens after the same (hash 0de05d1e3180f2b6). the lead narrows with length (2K +26%, 8K +11%, 128K
  +6%): at 128K the sparse attention over the whole context is most of a step's work, and the two are close there.

## 0.2.0: the forward's reads on libevt (design, 2026-11-05)

- **why**: osmos-serve's loop is libevt's, but the forward's own events are not: a finished read reaches the forward
  through a hand-built inbox (`Inbox`: a mutex, a condition, a growing array, a `broken` flag; hip_held.c), and the
  reads' order is fetchq's two FIFO rings (urgent, ahead) plus `hurry`, which moves a read ahead to the urgent ring
  once it is waited on. that is an event queue with priorities written a second time - one shape per concept says
  collapse it into the one the project already has. pool.h's contract already names the model ("the scheduler's
  consumer is its only caller (libevt: one consumer, so nothing locks)"); the code never followed.
- **the facts it rests on** (this file, "the fetcher" and decode's traces): 4 readers reach the SSD's 6.85 GB/s; a
  decode's reads are paced by the GPU, not the SSD (8 -> 32 readers, a 4x ring, 8x read-ahead: no change); a decode
  token's misses wait ~6 ms, behind the dependency that a layer's picks are known only at its routing. so the order
  of the reads cannot make one conversation's decode faster: what 0.2.0 can buy is the structure, and the order where
  reads do queue - a prompt's read-ahead (many layers' experts wanted at once) and several conversations.
- **what was wrong in the story told for it** (said in chat, checked here): "a decode's miss waits behind another
  conversation's prompt reads" - it does not: a miss is a pin, its read urgent, the ahead ring waits for it. what
  the FIFO does get wrong: within the ahead ring, a read wanted at layer L+6 that was asked first goes before one
  wanted at L+1 (a prompt's step asks for the next layer's experts; guesses and swaps ask too).
- **the decision**:
  1. **the forward's inbox is a libevt Engine.** a reader's `done` is `engine_add(context(read: unit, ok),
     PRIO_READ)`; the forward thread is the consumer: `fwd_drain` pumps without waiting until none is left,
     `fwd_wait_read` pumps one, waiting. the event runs pool_ready on the consumer - pool.h's contract as written.
     an add the engine refuses (no memory, stopped) fails the forward closed, as `broken` does now. `Inbox` goes.
  2. **the reads ordered by when they are needed.** every read carries `need` - the pool's clock (pool_want's
     `next`; a pin's is now), the order pool_release already evicts by - and readers take the read needed soonest:
     libevt's `cap` on the consumer, its slots the reads given to readers at once (`FETCH_INFLIGHT`: a measured
     depth, not a guess - see "to measure"), the rest waiting in cap's order by `before_fn(need, then asked)`,
     asked at each release so a read whose need moved up (a want then a pin: today's `hurry`) is simply first.
     `hurry` and the second ring go; a pin is a read with need = now. the readers stay fetchq's threads (several
     preads in flight are the SSD's speed) and keep its chunking (a lone read in FETCHQ_CHUNK pieces): they pread
     what the consumer gave them and post done; they no longer choose.
  3. **CPU-lane jobs as events under a cap** (the balanced-power work, next): the lane's jobs a second `cap`, its
     slots the threads that may take memory bandwidth beside the GPU - the policy in one place when it is built.
- **the rule engine (libtrdr's forward chaining), asked**: not in 0.2.0. the chain it would encode - a layer
  routed -> its non-resident picks read -> a read done -> the GPU released at its wait - is three calls on the
  consumer today, run ~240 times a token; facts, activations and a working set would add a heap event and an
  allocation to each, on the hot path, to say what three lines say. where rules would earn their place is a policy
  with many conditions that changes as it is tuned - the balanced-power CPU lane's (when to take a miss on the CPU:
  power profile, bandwidth, the GPU's queue, the read's need) is the candidate. revisit there, measured.
- **the bits**: no bit moves. which experts are resident or read when is already outside the arithmetic's contract
  (test_model_gpu: 1,983 swaps in a forward, the same fingerprint); the order of reads only changes when.
- **to measure, before it is kept** (a quiet box, `performance`, interleaved, two rounds, against 0.1.3):
  - plain and drafted decode, both quants (dbench auto): unchanged within the spread is the bar - it cannot gain.
  - prompts at 2K / 8K / 128K: the read-ahead's order is where it can gain.
  - agents (agent_bench.py, 4 x 8, UD-IQ1_M): first token and turn done p50 / p95, wall time, J an answer token.
  - FETCH_INFLIGHT: the reads given out at once, swept (readers x 1, x 2, x 4): the cost of the consumer choosing
    is that a read waits for the consumer's next pump to be given out - decode pumps at each layer's routing
    (~1.5 ms apart), a read takes ~1.8 ms; too few in flight leaves the SSD idle between pumps, too many is FIFO
    again.
- **the order** (each its tests first): the inbox as an Engine (test: reads finished on many threads all reach
  pool_ready on the consumer, none lost, an add refused fails closed - under tsan); then the reads by need (a
  fake fetcher's log: given a want at L+6 then one at L+1, L+1 is read first; a want then a pin of the same unit: it
  goes first, once; the depth never exceeds FETCH_INFLIGHT; destroy with reads waiting drops them, no done); then
  the GPU tests unchanged (fingerprints); then the benches above. 0.2.0 if they hold.
- **built** (the order above; libevt 2f456c3 first: `cap_submit` returns whether cap took the work - a refusal used
  to destroy it unseen, here a read lost and a forward waiting forever; merged, the submodule at c70c58c):
  - libevt's sources compiled into libosmos.a with this library's flags (every test and sanitizer run covers them;
    osmos-serve no longer links libevt.a beside it).
  - `mem/reads` (reads.h): a read record a unit, an Engine whose events are the reads' ends, a cap (`sooner`: need,
    then asked) - `fetch` submits, `need` moves a waiting read, `reads_pump` runs the ends (pool_ready, the slot
    freed, the next given out). the forward's `Inbox` and fwd_on_read deleted; fwd_drain / fwd_wait_read a pump each.
    (the cap: replaced below - the agents bench.)
  - `fetchq`: one queue in the order given (the urgent / ahead rings and `hurry` deleted); `fetchq_read(.., split)`.
  - pool.h's Fetcher: `need` (a pin's 0, a want's `next`) for `urgent`, `need(unit, need)` for `hurry` - also told
    when a reading unit's want is corrected.
  - tests: test_reads (the order with one out: by need, ties as asked, a need corrected while waiting; 2,000 reads on
    8 readers, at most `inflight` out (the cap's, since gone), each pinned once with its bytes; a read whose file is gone FAILED; destroy
    busy; the split below), test_fetchq / test_pool ported, test_pool_gpu on test_model.h's UD-IQ1_M (it had
    skipped since ds1017 left this box): a cold layer's 384 experts through reads.h at 6.70 GB/s. host tests, asan,
    tsan, and the GPU suite (27 ok; forward, lane - no ds1017 or oracle here - skip as before): the fingerprints the
    same.
- **the batch, found by the bench**: the first build read 2K prompts 4% slower (279-280 against 292). fetchq chose
  to split a read across its workers when its own queue was short - in 0.1.3 a prompt's read-ahead arrived at once
  and kept it long (each read whole); behind the cap it is always short, so every read was split, and chunks of many
  reads side by side defeat the file's readahead (this file, "the fetcher": a load 16 -> 22 s). the giver knows the
  batch: reads.h splits a read only when it is given out alone (none other out or waiting - a decode's miss) and
  gives the rest whole (`fetchq_read`'s `split`; reads_split counts them). test_reads' count; a never-split and an
  over-split mutant each fail it. 2K back to 292.
- **measured** (2026-11-05, `performance`, UD-IQ1_M, budget auto, 64K, dbench as the 1.1.53 comparison; one round
  of each in-flight depth - the operator's call: three depths agreeing - against 0.1.3 the same morning, ~/bench/v020):

  | | 0.1.3 | 0.2.0, 12 out | 24 out | 48 out |
  | --- | ---: | ---: | ---: | ---: |
  | plain, tok/s | 16.4 | 16.5 | 16.4 | 16.5 |
  | drafted | 29.8 | 30.0 | 29.9 | 29.9 |
  | prompt 2K | 292 | 292 | 290 | 286 |
  | prompt 8K | 444 | 447 | 454 | 461 |

  decode level (every 0.2.0 run at or above 0.1.3's, within the spread); the depth trades prompts - more out, a long
  prompt faster and a short one slower. FWD_READS_INFLIGHT 24 (2 x the readers): at or above 0.1.3 everywhere, 8K +2%.
  (superseded: the cap is gone - the agents bench, below.)
  not measured for it: the agents bench (several conversations - where the order by need should matter most).
- **the agents bench, and the order moved to where the readers take** (2026-11-05, ~/bench/agents-v020,
  ~/bench/agents-stats; agent_bench 4 x 8 seed 1, 131K, DSpark, budget auto 99.73 GiB both, guess off): the build
  above was level alone and 4% slower with four agents - 461.6 s against 0.1.3's 443.8 the same afternoon (first token
  p95 64.0 / 59.3 s). tried, not the cause: misses past the cap to the readers' front, split unless another miss out
  (461.5 s); the cap at 1,024 (460.2). counted instead (osmos-serve OSMOS_STATS=1, forward_waits at exit): 0.1.3 waited
  on 39,012 reads for 96.5 s (451.8 s that run). the cause, by elimination and by 0.1.3's code: a read ahead already
  given to the readers and then waited on kept its place behind every whole read queued before it - 0.1.3's hurry had
  moved it to the urgent queue. the fix is the design's own point taken one step further: the order lives where the
  readers take. fetchq's queue is libevt's heap (each job an event, its priority its read's need: 0 the top, then by
  need, ties the order given - a unit's jobs side by side), `fetchq_need` moves a unit's jobs not yet begun with libevt's
  new `queue_update` (32988ad: each event knows its heap index; O(log n); a randomized test against a model, two
  mutants fail it), and reads.h gives every read out at once - no cap. measured: 450.6 s, 37,319 reads waited for 85.4
  s (-11.5%), first token p50 / p95 6.00 / 57.6 s, turn done 44.6 / 102.5 s, 7.25 J an answer token (0.1.3: 7.30);
  a cold layer through reads.h 7.05 GB/s (test_pool_gpu); one conversation (dbench, as above): plain 16.4, drafted 29.8,
  prompts 300 / 466 at 2K / 8K (0.1.3: 292 / 444), the answers' hashes 0.1.3's. the waits fell 11 s and the wall only matched: with four
  conversations the GPU has other lanes' work while one waits - the reads are not the agents bench's only limit.
- **the rule engine, measured offline instead** (a routing trace: dbench's ROUTES_OUT, 1,604 steps of UD-IQ1_M; the
  analysis ~/bench/routes/analysis): a transition rule (expert e at L -> f at L+1, counted online) catches 7.7% of
  the next layer's misses at 6 reads a token-layer, 0.4% of its reads needed (~40 extra reads a token); L+2 / L+3
  the same; the router guess catches 56%, ~79% of its reads needed. 82% of decode's misses are an expert's first pick
  at its layer in the run - no count learned online predicts them; the repeats are what the resident set's heat
  already swaps in. not built. the lever it points at: the guess's reads earlier (1,316 guessed reads still waited
  1.8 s), and a better starting profile.

## 0.3.0: energy a token (design, 2026-11-05)

- **why**: the operator's frontier: the least energy a token, measured at the box's low-power profile (power-profiles-
  daemon's power-saver = platform_profile low-power, a stock profile) and kept only where performance does not
  regress. the box is for a dev or a small team - a few conversations at once - so the agents bench's J an answer
  token leads, single-stream plain / drafted / prompts beside it. less work is less work at any power: launches, bytes,
  copies and spins cut, not speed traded.
- **the tools**: dbench prints `window prompt|decode <start> <end> <tokens>` (epoch seconds) for each prompt read and
  answer; tools/bench/energy.py matches tools/power.py's samples (amdgpu PPT, the package: CPU + GPU + NPU, not the
  wall, not the board's DRAM) to them - J a token by window, and agent_bench's J an answer token (it reproduces the
  agents run above: 7.25 J). osmos-serve's OSMOS_STATS gives the read waits.
- **the baseline** (0.2.0, UD-IQ1_M, budget auto 99.73 GiB, ~/bench/v030/base-low):

  | | performance (earlier today) | low-power |
  | --- | ---: | ---: |
  | plain decode | 16.4 tok/s | 14.8 tok/s, 69.5 W, **4.80 J** a token |
  | drafted decode | 29.8 | 25.8, 69.3 W, **2.83 J** |
  | prompts 2K / 8K | 300 / 466 | 268 / 396, 70.2 W, **0.19 J** a prompt token |
  | agents (4 x 8) | 450.6 s, 128.8 W, 7.25 J | 527.2 s, 62.6 W, **4.12 J** an answer token |

  low-power costs 10-17% of the speed for half the power: decode waits on memory and the SSD, which the profile does
  not slow (the agents' read waits 85.4 s / 86.0 s at both), and the last tenth of a clock is the dearest in watts.
  for scale (the operator's measures, not this file's): a 2x5090 desktop drafts this model at 90 tok/s at 500-600 W
  (cards, board, CPU package): 5.6-6.7 J a token.
- **where the work is** (the trace of 2026-11-04 above: 55.5 ms a token, 8.5 GB read; the dense matrices 30 ms at ~92%
  of the bandwidth) **and what the CPU does** (osmos-serve in the agents bench, top -H over 2 s): the forward's thread
  85%, the 12 readers ~48% each - 6-7 cores on an APU whose CPU and GPU share one package limit.
- **the targets, ranked by joules**:
  1. **the readers copy every expert twice**: a buffered pread lands it in the page cache (the SSD's DMA), then the CPU
     copies it into the slot - 48% of a core a reader, and the bytes through DRAM three times. O_DIRECT reads straight
     into the slot. the facts: btrfs (sector 4 KiB, no compression on this mount), the NVMe's logical block 512 B; no
     expert slice of UD-IQ1_M starts on 4 KiB (0 of 46,080), every slice 2 KiB past a multiple of it - a direct read
     takes the aligned range around a slice (at most 4 KiB before and after: ~24 KiB an expert, ~0.3% of the pool) and
     the kernels read the slice inside it. the page cache is no longer a second tier for streamed experts (1-4 GB of it
     under load: above). open: whether O_DIRECT can DMA into hip_slots' memory (a driver mapping get_user_pages may
     refuse) - else page-aligned anonymous memory registered with HIP (the GPU read registered host memory at 237.5
     GB/s: above). a prototype first (scratch odirect.hip).
  2. **the forward's thread spins on the GPU**: the routing event (40 a step) is hipEventDisableTiming only, and the
     step's end, the greedy pick and the drafter's rounds are hipDeviceSynchronize / hipStreamSynchronize - all
     busy-waits. one shape: fwd_wait - a blocking-sync event recorded and slept on - for every one, the routing event
     created hipEventBlockingSync. the price to measure: a wake's latency (~10-50 us?) x ~45 a step.
  - **target 1, measured, then designed** (scratch odirect.hip: 256 MiB of a UD-IQ1_M shard, cold, 8 MiB 4 KiB-aligned
    reads, one thread): buffered pread into hip_slots memory 3.63 GB/s at 76% of the reading thread's wall in CPU;
    O_DIRECT into hip_slots memory 4.74 GB/s, 61% (the kernel still copies: a driver mapping, not plain pinnable
    pages); **O_DIRECT into page-aligned anonymous memory registered with HIP 6.14 GB/s, 13%**; buffered into it 4.75,
    61%. every read's bytes the file's. the GPU reads registered host memory at its own memory's speed (237.5 against
    239.7 GB/s: "in place", above). so the win is both together:
    - **the pool's memory a registered arena** (mem/host_slots: one mmap'd, page-aligned anonymous arena, hipHostRegister
      once at the forward's creation, a Slots over it - first fit on 4 KiB, freed back in place). only the pool: its
      room is two layers' streamed experts (stream_budget, ~2 GB); the resident set stays where it is (read once).
    - **reads O_DIRECT** (the forward opens the model's files a second time O_DIRECT for the pool's units; a file that
      refuses it refused loudly, no silent buffered fallback). the pool lays a part out at its slice's 4 KiB-aligned
      range (pool_create's read alignment: the range begins at the slice's offset rounded down, ends rounded up; the
      slice's place inside it is the part's pointer) - ~24 KiB an expert of slack.
    - **the sizing's footprint the same**: the arena is counted against the budget as the pool's room was (fit sized
      to the same RAM: the operator's ~8 GB kept free), though registered memory is outside ttm's pages_limit.
    - streaming no longer goes through the page cache, so the page-cache cliff (decode collapsing past ~106 GiB of
      experts: above) is not the streamed experts' any more - a larger resident budget is a later question, measured.
      Engram's rows stay buffered (small random reads the page cache helps).
    - the bits: the same bytes in a different place - every kernel reads the slice through the part's pointer; the
      fingerprint tests and the answers' hashes the check.
    - the tests first: test_pool (a read alignment: every read range aligned, its slice inside it at the part's
      pointer, the slack bounded); test_host_slots (alloc / free / reuse in the arena, its bounds, a registration
      refused failing closed); test_pool_gpu (the cold layer through O_DIRECT into the arena: the GPU's sums the
      file's, GB/s); then the benches (the readers' CPU, J a token).
  3. drafting for joules: a drafted token is 41% less energy than a plain one (2.83 / 4.80 J) - its length and
     thresholds tuned on J, not tok/s.
  4. launches: the hyper-connections (~2.4 ms a token), the small rest (~2.5), the gaps (~3.0).
  5. the F32 router (0.31 GB a token; BF16 halves it) - it moves bits once: the operator's call, not a default.
- **the rule for keeping a change**: J a token down at low-power, nothing slower at performance, the answers' hashes
  unchanged (1-4 move no bit); each measured on single-stream and the agents bench.
- **target 2, measured** (~/bench/v030/sleep-low, split-low; test_sleep_gpu, test_wait_gpu): an event's own
  hipEventBlockingSync is not honoured on ROCm 7.15 - a 300 ms wait spun 300 ms of a core; the device's
  hipDeviceScheduleBlockingSync is (7 ms), set before the process's first kernel (after one it does not take:
  gpu_sleep_on_waits, the top of osmos-serve's and dbench's main). sleeping on every wait lost: plain 14.7 -> 13.2
  tok/s, 4.78 -> 5.36 J; drafted 25.6 -> 23.9, 2.83 -> 3.04 J (low-power) - a wake ~0.2 ms, 40 a step, and the package
  at its cap gave the GPU the CPU's watts anyway. kept as a split: a decode-sized step (its routing pairs fewer than a
  layer's experts: the lane's small step) spins, a prompt's step sleeps (fwd_wait, hip_wait.c; test_wait_gpu: a 2K
  step at 17% of the thread's core, 32 decode steps at 86%; sleeping always, 23% and the decode 18% slower - the
  test's mutant). its agents run was stopped for target 1; it is in target 1's numbers below.
- **target 1, built and measured** (mem/arena, mem/host_slots, pool_create's read_align, the forward's O_DIRECT
  twins; test_arena, test_pool's read alignment and arena room, test_pool_gpu's direct path: a cold layer's 384 experts
  O_DIRECT into registered pages 7.06 GB/s, every part's GPU sum the file's). the pool, refused by an arena in pieces
  with the budget's room made, now frees more (spares, then the furthest) until it fits or nothing can go - the arena
  test's invariant (a pin refused only with no room it could have made) fails the single try. the arena: the pool's
  room and two of its largest unit. at low-power, against 0.2.0 the same day (~/bench/v030/direct-low, base-low),
  with target 2's split:

  | low-power | 0.2.0 | 0.3.0 (targets 1 + 2) |
  | --- | ---: | ---: |
  | plain | 14.8 tok/s, 4.80 J | **15.9, 4.45 J** (-7%) |
  | drafted | 25.8, 2.83 J | **29.3, 2.50 J** (-12%) |
  | agents (4 x 8) | 527.2 s, 62.6 W, 4.12 J | **479.0 s, 63.1 W, 3.78 J** (-8%); first token p95 76.2 -> 62.6 s |

  the answers' hashes 0.2.0's. at the package's cap the readers' watts (12 copying at ~48% of a core) go to the GPU:
  the same power, more tokens. drafted at low-power now 0.2.0's drafted at performance (29.8) at ~71 W against ~125.
  the agents' forward waited on more reads (44,058 against 37,598) for about the same time (89.3 against 86.0 s):
  direct reads take no page-cache hits - a RAM tier for streamed experts is the lever that points at.
- **and at performance** (the release's check: nothing slower; ~/bench/v030/direct-perf): plain 16.4 -> **17.1**
  tok/s (7.71 J), drafted 29.8 -> **32.0** (4.10 J), agents 450.6 -> **433.2 s**, 7.25 -> 6.98 J an answer token
  (first token p95 57.6 -> 51.8 s); the answers' hashes 0.2.0's. prompts within the bench's spread: 0.2.0 measured
  300 / 466 in the morning and 281 / 458 beside 0.3.0's 296 / 443 (2K / 8K), 0.31 -> 0.29 J a prompt token. the
  agents' read waits 85.4 -> 106.5 s with the wall shorter: the page cache's hits again. low-power against performance
  on 0.3.0: plain -7% speed for -42% J, drafted -8% for -39%, agents +11% time for -46%. from here every change is
  developed at low-power and checked at performance once a release (the operator's).
- **against Maya 1.1.55** (2026-11-05 afternoon, `performance`, ~/bench/h2h-055: Maya pulled, rebuilt, its lane
  calibrated on both packs - the engine's own threads, as 1.1.53's - its expert profile warmed by a discarded run, two
  interleaved rounds a pack; osmos 0.3.0's UD-IQ1_S interleaved beside it, its UD-IQ1_M the direct-perf runs above):
  UD-IQ1_M prompts 296 / 443 against 243 / 406 (+22% / +9%), drafted 32.0 against 27.5 (Maya's rounds 25.8 and 29.1:
  +16%, +10% against its better), plain 17.1 / 17.0; UD-IQ1_S prompts 326 / 473 against 259 / 431, drafted 37.8 /
  34.9 (+8%), plain 19.3 / 19.2. agents (UD-IQ1_M): osmos 433.2 s, first token p50 / p95 5.87 / 51.8 s, turn done
  42.96 / 97.8 s, 128.9 W, 6.98 J an answer token; Maya 542.4 s, 6.32 / 81.3, 55.3 / 121.9, 126.9 W, 8.74 J - 20% less
  time and energy. Maya's 1.1.54 / 1.1.55 prompt changes moved it a few percent on these GGUFs (1.1.53: 237 / 404);
  its plain decode rose 16.5 -> 17.0, as osmos's 16.4 -> 17.1.

## 0.3.x: drafting for joules (2026-11-05)

- **why**: a drafted token is ~44% less energy than a plain one (0.3.0, low-power: 2.50 against 4.45 J), and the
  drafter's thresholds were maya's (0.5 each confidence, 0.5 their product), tuned on no one's energy. every draft is
  verified, so a threshold moves cost, never bits - checked: the answers' hashes the same at every value below.
- **the sweep** (dbench DRAFT_CONF = DRAFT_CUM, UD-IQ1_M, drafted, low-power, one run each, ~/bench/v030/draft-sweep;
  a first pass discarded - two sweeps ran at once, then a stale binary ignored the settings; the script now checks the
  log shows the settings it asked for):

  | floor | 0.0 | 0.1 | 0.2 | 0.3 | 0.4 | 0.5 | 0.6 | 0.7 | 0.8 |
  | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
  | tok/s | 29.5 | **30.7** | 30.4 | 30.1 | 29.9 | 29.4 | 29.0 | 27.6 | 26.3 |
  | J a token | 2.49 | **2.35** | 2.38 | 2.41 | 2.45 | 2.49 | 2.55 | 2.66 | 2.79 |

  lower floors let more drafts through to a verify pass that runs anyway (the third question: 262 drafted at 0.1, 256 at
  0.2, the same 207 accepted - the extra rows ride along); at 0.0 the drafter loses its early stop (a row's head and
  markov step run only once its confidence passes) and does every row's work for 3 more drafts and none more kept.
- **confirmed** (~/bench/v030/draft-confirm, interleaved 0.5 / 0.1 / 0.1 / 0.5): 0.5 29.4 / 29.4 tok/s, 2.51 / 2.51 J;
  0.1 30.6 / 30.7, 2.35 / 2.34 J - -6.6% energy, +4.3% speed. the agents bench with 0.1: 483.0 s, 3.84 J an answer
  token, first token p95 62.9 s, turn done p95 103.2 s (0.3.0: 479.0, 3.78, 62.6, 112.7) - level: 99K of its tokens
  are read, 8K written. kept: DRAFTER_CONF_MIN / DRAFTER_CUM_MIN 0.1 (drafter.h), one setting for osmos-serve's single
  and parallel paths and dbench (three copies of 0.5 before).
- not swept to the end: a cap on a round's drafts (DRAFT_MAX 2-4) - the floors' trend says more drafts through is
  cheaper, the operator's call to stop there.

## 0.3.2: the low-power work (2026-11-05)

each change measured at the low-power profile (UD-IQ1_M; dbench drafted and plain, then the agents bench), kept in its
own commit when it is no worse and no bit moves.

- **the experts' registers** (kernels/q8.h kFullWaves): the drafted decode's kernel trace (rocprofv3, 33.2 ms a token,
  the GPU busy 85%) put the experts at 11.7 ms; q8bench (tools/bench, 19 of a layer's experts, the forward's launch)
  showed the int8 kernels near the memory's rate at 1-4 tokens and a cliff at 5-6 - 98-107 registers a lane, 12 waves a
  SIMD not 16: gate+up 1,143 us at 5 tokens against 704 at 4. asking for 16 waves (amdgpu_waves_per_eu) gives 5 tokens
  798 us, 6 tokens 1,004 (from 1,543), down at 6 563 (from 909); 1-4 the same. in the forward, level - a drafted step's
  experts are mostly 1-2 tokens each: drafted 30.9 / 30.9 tok/s, 2.35 J against 30.9 / 30.8, 2.35 / 2.36 (interleaved,
  ~/bench/v032/waves); plain 15.9 against 15.7; agents 481.3 s, 3.79 J an answer token, first token p95 62.0 s, turn
  done p95 103.6 s (0.3.1: 483.0, 3.84, 62.9, 103.2). kept: no loss, the answers' hashes the same, and a verify block
  of 5-6 tokens on an expert no longer falls off the cliff.
- **the drafter's greedy pick on the GPU** (hip_drafter.c): a draft row's 129,280 logits were copied to pinned memory
  (517 KB) and scanned on the CPU; now ops_argmax (its ties the scan's: the lowest index) and 4 bytes back - the same
  drafts (279 / 282 / 262 drafted, 199 / 173 / 207 accepted, both builds), drafting 854 / 1,180 / 757 ms against 831 /
  1,179 / 750. end to end below the bench's noise: drafted 30.6 / 30.5 tok/s against 30.7 / 30.7, 2.36 J against 2.35
  (~/bench/v032/argmax; plain - no drafter - 15.6 against 15.8 in the same run: the noise's size). kept: less work, a
  row with a NaN now ends the drafts (the scan picked from it).
- **measured, not kept**:
  - the resident set's swaps off (FWD_SWAPS_A_LAYER 0: their copies 0.7 ms a drafted token, ~2.5% of the GPU's busy
    time): drafted 19.0 / 18.9 tok/s, 3.32 / 3.33 J against 30.9 / 30.7, 2.32 / 2.34; plain 10.4 against 15.8, 6.47 J
    against 4.47 (~/bench/v032/noswap). the copies are what keeps the text's experts in GPU memory: kept as they are.
  - hc_post_dot reading fn once for a block of tokens (staged in LDS) instead of a block a token: the same bits, and
    slower - drafted 30.6 / 30.6 against 30.9 / 30.8, plain 15.5 against 15.8 (~/bench/v032/hcdot). alone, at the
    decode's shapes (40 layers' fn in turn, so none stays cached): 5 tokens 30.0 us a block a token, 30.7 - 47.3 the
    staged ones (1 - 8 tokens a block). a token's blocks after the first read fn from the cache, not memory: the
    re-reads cost little, and the staging's barriers and serial sums more.
  - the drafter's head through mm (rms_x16, then mm_run; the trace had the target's head by mm at 195 GB/s, the
    drafter's by mv at 151): the same drafts, drafting 2-4% slower - 846-859 / 1,185-1,188 / 748-764 ms against
    833-850 / 1,142-1,178 / 711-720; drafted 30.6 / 30.6 tok/s against 30.8 / 30.7 (~/bench/v032/head-mm). at 5 rows
    the x16's conversion and the flag's round trip cost what the faster read saves.

### 0.3.2 at performance (2026-11-05, evening)

the release measured as 0.3.0 was (~/bench/v032/perf, the script beside it: one run each, power.py around each):

| | 0.3.0 (afternoon) | 0.3.2 |
| --- | ---: | ---: |
| UD-IQ1_M drafted (q1 / q2 / q3) | 33.1 / 24.8 / 38.0, 32.0 tok/s, 4.10 J | 35.1 / 27.7 / 38.1, **33.6**, **3.87 J** |
| UD-IQ1_M plain | 17.1, 7.71 J | 17.1, 7.72 J |
| UD-IQ1_M prompts 2K / 8K | 296 / 443 | 293 / 441, 0.30 J a prompt token |
| UD-IQ1_S drafted | 37.9 / 27.5 / 47.9, 37.8 | 41.0 / 31.4 / 49.9, **40.8**, 3.35 J |
| UD-IQ1_S plain | 19.3 | 19.3, 7.15 J |
| UD-IQ1_S prompts 2K / 8K | 323-328 / 471-474 | 331 / 473 |

the drafted gain mostly 0.3.1's floors (the hardest question most: 24.8 -> 27.7, 27.5 -> 31.4 - more of its drafts
reach the verify), carried from low-power to performance. the answers' hashes 0.3.0's, both packs, drafted and plain.
the agents bench: 0.3.2 442.5 / 448.7 s, 7.07 / 7.07 J an answer token (first token p95 58.1 / 51.3 s, turn done p95
92.9 / 95.1); 0.3.0 rebuilt and run beside them, 444.6 s, 7.01 J (52.9, 99.4) - level. 0.3.0's afternoon run, 433.2 s,
was the box then (~2.5% faster; the profile switched to low-power and back between): a comparison across a profile
switch wants its baseline rerun.

## open questions

1. the NPU's memlock limit (8 MB): only when an NPU experiment is on the plan.

## the protocol (carried from #356 / #557 / #587)

- every claim is a measured number on this box, with the command that reproduces it, and the box's state with it:
  today the second unit, **all 16 cores online**. the first unit ran with core 1 (cpus 1, 17) offline for idle MCE
  errors; its numbers are that box's, and are re-measured here on the same commands before any comparison.
- same binary, one switch off and on, alternating runs, at least two each; the run-to-run spread is measured and
  reported, not assumed.
- latency: first token and turn done at mean / p50 / p95, and wall. throughput: prompt tok/s at 2K / 8K / 32K, decode
  tok/s.
- correctness: greedy token-for-token against the reference where the arithmetic matches; perplexity (`--ppl`)
  within the measured spread where it does not; the engine's own run-to-run determinism measured first.
- power: every bar run under `tools/power.py` (amdgpu PPT, the APU package: CPU + GPU + NPU, 2 samples a second),
  reported as mean / peak watts and the energy of the run. PPT is not wall power (DRAM, the SSD, fans and the supply
  are outside it); a headline claim per watt uses a wall meter, with PPT beside it.
- what was tried and did not work is written down, with its numbers.
- what was not tested is said.

### 0.16.0: what the code's comments held

The comment pass (phase 6, AGENTS.md's sparse comments): the history and measurements the code's comments carried, kept here by the file they were in. The comments kept their load-bearing statements - an invariant, a unit, a layout, a bit-exactness rule, a contract.

**public headers (include/osmos, first half)**

- include/osmos/ds4/ahead.h (ahead_union): 0.5.8, UD-IQ2_XXS, a 2,048-token step: every token's 6 guessed experts name 98.9% of the not-in-memory experts it picks; the experts not named are 41% of a read ahead of all (DESIGN.md "0.5.8").
- include/osmos/ds4/drafter.h (Drafter): dir/dspark.bin is ~4.7 GB as the packs ship it (experts IQ2_XS); the reference is maya's tools/ds4/dspark_ref.py.
- include/osmos/ds4/drafter.h (Drafter): before 0.16.0 drafter_create attached a drafter to a built forward and turned its taps on then; 0.16.0 made it the forward's own (ForwardOptions' drafter).
- include/osmos/err.h: the error shape is DESIGN.md "0.16.0: the consolidation".
- include/osmos/gpu/bufs.h (GpuBufs): one recorded list a buffer is 0.11.2's rule; in 0.16.0 Mini's hand-kept list had lost five buffers (11.3 MiB an engine, found by test_engine_ledger_gpu).
- include/osmos/gpu/bufs.h (GPU_BUFS_PAD): 0.16.0 made zero + 16-byte pad one policy; before, DeepSeek's buffers were zeroed, Inkling's padded 16 since its first engine, the others neither.
- include/osmos/ds4/forward.h (SEQ_STATE_VERSION): 2 (0.7.1): a kept state is a prompt's alone - 1's held decoded answers, not taken back; 3 (0.9.2): the header's rollback room (hi - pos) in its spare word.
- include/osmos/ds4/forward.h (FORWARD_SUBS): 4 x MM_MAX_TOKENS is maya's 8,192-token chunk.
- include/osmos/ds4/forward.h (ForwardOptions lane/cpu/npu/drafter): before 0.16.0 forward_lane, forward_npu and drafter_create each attached to a built forward; 0.16.0 makes the forward whole with them.
- include/osmos/ds4/forward.h (forward_create_with): a step's experts take ~1 GB a sub-batch of MM_MAX_TOKENS; a sequence's window and the step's other buffers ~3.9 GB at 2,048 tokens, ~1 GB at 512.
- include/osmos/ds4/forward.h (npu): the NPU beside the GPU in a prompt's routed experts is 0.7.0's.
- include/osmos/ds4/forward.h (forward_logits): logit_rows is DESIGN.md "0.6.5": the logits' rows.
- include/osmos/ds4/forward.h (forward_kept_view): before 0.16.0 the kept rows were the logits' slots and a step's last vocab_rows taken as kept, including those the head skipped.
- include/osmos/gpu/hy4_ops.h: the ops are DESIGN.md "0.10.0: Hy4-flash (hy4)"; DFly2's draft block is 0.11.0's.
- include/osmos/gpu/hy4_ops.h (hy4_mla_kv): the q8 cache row is 800 bytes for Hy4's 512 + 64 against 2,304 F32 (0.11.0: the context's memory a quarter). The F32 row was "the step's form", the sequence's cache arriving with step 2 of that work.
- include/osmos/gpu/hy4_ops.h (hy4_ix_select): spread_scratch is the forward's, made at build; before 0.16.0 it was the op's statics, made at first use, never freed, shared.
- include/osmos/gpu/kept.h (KeptView): before 0.16.0 four families used kept rows, Qwen a row of flags, DeepSeek its last rows by arithmetic, each with its own pick; 0.16.0 made one view every family's.
- include/osmos/gpu/kept.h (KeptView.settle): DeepSeek's settle spins on a decode's stream because that measured faster than hipStreamSynchronize.
- include/osmos/gpu/mm.h (mm_col_tiles): measured, a one-tile expert under an 8-tile mm_group launch runs 37% slower - why groups of very different counts launch apart.
- include/osmos/gpu/mm.h (mm_group): 0.11.2 corrected the claim that mm_group gives mm_run's bits for every shape: Q6_K under 2,048 columns differs (another K split); no shape was changed, so a pack's bits stayed.
- include/osmos/gpu/mmq.h (mmq): the int8 experts' matmul is DESIGN.md "0.6.0"; test_mmq_gpu holds mmq_group's batch invariance against a host reference of the same operations at 1 / 16 / 37 / 64 tokens.
- include/osmos/gpu/ops.h (ops_index_score_fp4, _dot4, _rows, ops_cand_list, ops_topk_rows, ops_cand_blocks_max): all 0.7.3's.
- include/osmos/gpu/ops.h (ops_index_score_dot4): 2.45x the fused (fp4) kernel's speed at 1M rows (ixbench), 0.7.3; the one-token tile and the idle waves skipping their sums are 0.7.4's.
- include/osmos/gpu/ops.h (ops_argmax): the shared greedy pick is DESIGN.md "0.6.2: what the two families share".
- include/osmos/gpu/q4x_ops.h (OPS_Q4X_MAX_KEYS): at 1M keys Qwen's Q8_0 cache is ~13 KB a token a sequence (~13.6 GB at 1M), its pooled keys ~1.5 KB a token.
- include/osmos/gpu/q4x_ops.h (Q4xRope.inv_freq): the device's powf differing by an ulp moved the rotation ~1e-3 at 8K positions - why inv_freq is formed on the host.
- include/osmos/gpu/q4x_ops.h (q4x_expert_tiles): tab[i] (experts wherever a membrane put them) is DESIGN.md "0.6.5: Qwen on the membrane".
- include/osmos/gpu/state_parts.h (state_head_check, state_pos_check, state_tokens_check): 0.16.0 made seven copies one; before, Qwen loaded any token in its history while Hy4 refused one, and the 27B sized its parts from a header before checking it.
- include/osmos/gpu/upload.h (gpu_upload_table, gpu_q8_rows): 0.11.2 made one of four upload copies and one of two Q8_0 head copies (Qwen3.5's, LFM3's).
- include/osmos/hy4/forward.h (Hy4Forward): DESIGN.md "0.10.0 step 2".
- include/osmos/hy4/forward.h (Hy4Options.kv_f32): the Q8_0 latent cache is the default since 0.11.0: 800 bytes a row against F32's 2,304.
- include/osmos/hy4/forward.h (Hy4Options.dfly): before 0.16.0 the drafter was hy4_dfly_load, attached after the forward was built.
- include/osmos/hy4/forward.h (hy4_seq_draft): DFly2 is 0.11.0's (DESIGN.md "0.11.0: DFly2").
- include/osmos/hy4/weights.h (Hy4Geometry): the keys are llama.cpp PR #32517's; DESIGN.md "0.10.0: Hy4-flash (hy4)".
- include/osmos/ink2/forward.h (Ink2Options.profile): before 0.16.0 the section timing was the INK2_PROFILE environment variable.
- include/osmos/ink2/forward.h (Ink2Forward): DESIGN.md "0.8.0: Inkling's engine"; the resident dense weights (attention, router, convs, embedding, head) are ~6 GB.
- include/osmos/ink2/forward.h (ink2_seq_mark_*): the mark (osmos-serve's prompt end) is 0.7.5's.

**public headers (include/osmos, second half)**

- include/osmos/ink2/weights.h (Ink2Keys): INK2_KEYS_UPSTREAM is upstream llama.cpp's inkling2 as of its PR #32694.
- include/osmos/lfm3/forward.h (lfm3_stages_default): osmos1.7b's default is native rope throughout (DESIGN.md "osmos1.7b: rope"): YaRN x4 from 160K read the last tokens' NLL best past 192K but lost a needle 50K back at 512K that native found; native found 8 of 8 to 512K, 4 of 5 at 1M (the miss x4's too).
- include/osmos/lfm3/forward.h (Lfm3Head): the Q8_0 head copy halves the BF16 table's bytes a token reads.
- include/osmos/lfm3/forward.h (Lfm3Options.lsa): the release's maps file is vibes1.7b-lsa-maps.safetensors (each full layer's 4 KV heads' zero-tail dims); a decode reads incarnate's served read, a prompt stays dense (lsa.py's); design in DESIGN.md "vibes-flash: 2M" / "the 10M agent".
- include/osmos/lfm3/forward.h (lfm3_step_read): prompt math vs decode math are two maths, as q35's and hy4's (DESIGN.md); contracts in DESIGN.md "LFM3 step 2"; DFlash2 on LFM3 in "osmos1.7b: DFlash2".
- include/osmos/mem/arena.h (Arena): the arena exists for DESIGN.md "0.3.0: energy a token", target 1 (the pool's units in host_slots' registered memory); ARENA_GRAIN 4096 is O_DIRECT's sector on btrfs.
- include/osmos/mem/experts.h (experts_fit_now): before 0.16.0 a NULL ledger read FIT_RAM_FREE whatever --fill said.
- include/osmos/mem/fetchq.h (Fetchq): measured (DESIGN.md "the fetcher"): 4 workers read 600 cold 3 MiB ranges at 6.85 GB/s, the SSD's ceiling, p50 1.8 ms a range; more workers add only queueing.
- include/osmos/mem/fetchq.h (fetchq_read): the need clamp where an int ends is ~53M forward steps of the visit clock (DESIGN.md).
- include/osmos/mem/fetchq.h (fetchq_ahead_limit): introduced in 0.6.5 (DESIGN.md "0.6.5: ... reads ahead in the background").
- include/osmos/mem/hip_slots.h (hip_slots_create): 0.16.0 made the HSA pool and CPU agent the HipSlots owner's (create to destroy); before they were a process static found at first use.
- include/osmos/mem/hip_slots.h (hip_slots): measured (DESIGN.md "the memory"): readers pread in at 25 GB/s from the page cache with 4 workers, 6.96 GB/s cold; the GPU reads the memory at 221-239 GB/s; alloc ~0.18 ms, free ~0.11 ms.
- include/osmos/mem/host_slots.h (HostSlots): DESIGN.md "0.3.0: energy a token", target 1. O_DIRECT into registered pages measured 6.14 GB/s a reader at 13% of its core vs 3.63 GB/s at 76% buffered into hip_slots' memory; the GPU reads it at 237.5 vs 239.7 GB/s for its own memory ("in place").
- include/osmos/mem/ledger.h (OsmosLedger): DESIGN.md "0.16.0: the ledger, a component"; the engine's tests hold the leak at destroy to zero.
- include/osmos/mem/membrane.h (Membrane): design history in DESIGN.md "0.5.8: the membrane", "0.6.2: the membrane a module of its own"; membrane_whole from "0.6.5: Qwen on the membrane".
- include/osmos/mem/pool.h (pool_now): without stale units going first, furthest-ahead alone left 28% of the guess's reads finding no room on UD-IQ2_XXS.
- include/osmos/mem/pool.h (pool_place, pool_pass): the promotion and pass-through design is DESIGN.md "0.5.8"; read_align's 4 KiB direct read from "0.3.0", target 1; the memory in "the memory".
- include/osmos/mem/reads.h (Reads): DESIGN.md "0.2.0: the forward's reads on libevt"; need-moves generalize 0.1.3's hurry; 0.2.0's first build capped reads given out and left the SSD idle between pumps.
- include/osmos/mem/resident.h (Resident): registered file pages were reclaimed under page-cache pressure and the driver's restore stalled a long prompt's step for minutes - why resident units are driver memory (DESIGN.md "the memory"). fd -1 parts serve the forward's repacked Q5_K.
- include/osmos/mem/rowread.h (Rowread): Engram rows are 144 B, ~49,000 a 2,048-token step an Engram layer, in a 110 GB file; one at a time 16,700 reads/s, ~5.9 s a step; measured (DESIGN.md "Engram's reads") 64 threads 832,000 reads/s, 128 no more.
- include/osmos/mem/rowread.h (rowread_take): a decode step's 48 rows one a worker, not 3 workers' 16 in series, saves ~1 ms of GPU idle a token.
- include/osmos/model/dspark.h (DsparkIndex): drafter_pack.py is Maya's; DeepSeek's target_layers are [37, 38, 39].
- include/osmos/model/fnv.h (fnv_file): 0.9.2 added device/inode/mtime: name and size alone took a file rewritten in place at the same size (an overlay remade at another strength, a pack's shards patched) for the one a state was read with, its old KV continuing under new weights.
- include/osmos/model/gguf.h (gguf_arch): 0.16.0 made it the one reader of general.architecture; six readers each read the key and checked its type before.
- include/osmos/model/qtype.h (QTYPES): NVFP4's separate tensor scale is Inkling-2's experts' (as their checkpoint holds them); Q4_0 is vibes1.7b's file (DESIGN.md "vibes-flash: LFM3"); unsloth's MXFP8 43 is its GGUFs' Engram tables, upstream's F8_E4M3 43 is AngelSlim's Hy4-flash Engram table; roles by capability in DESIGN.md "roles by capability".
- include/osmos/model/safetensors.h (st_create): added in 0.11.0 for Hy4-flash's DFly2 drafter, the release's model-00148-of-00148.safetensors, read as it ships.
- include/osmos/model/state_io.h (STATE_CHUNK): 4 MiB from DESIGN.md "0.5.6: conversations kept in pieces": 2.42 GB/s written and fsync'd, 7.1 read; 1 MiB 1.98 / 7.0, 16 MiB 2.40, 64 MiB 2.28 / 6.5.
- include/osmos/model/tensor.h: 0.16.0 merged Inkling's ink2_read_tensor / ink2_host_f32, Hy4's hy4_host_f32, DeepSeek's read_all and the Engram's own reader into tensor.c.
- include/osmos/model/weights.h (Weights): borrowing follows libtrdr's scope rule; ISTA's GGUFs name neither engram_vocab nor dspark.target_layers; dspark.bin is maya's.
- include/osmos/npu/npu.h: the NPU lane came in 0.7.0; kernels from spikes/npu/fused/fused_ds.py, impl src/npu/npu_xrt.cpp. kernel sets: DeepSeek iq2xxs/, iq1s/, iq2xs/ gate+up and iq2xxs-down/, iq1s-down/, iq2xs-down/, iq2s-down/; Qwen iq3xxs/, iq2s/, iq4nl-down/. switching hardware contexts ~2.7 ms. npu_region is DeepSeek's expert cache; npu_device is Qwen's resident weights and every engine's outputs.
- include/osmos/q35/forward.h: Qwen3.8-27B is the 10M flagship (DESIGN.md "the 10M agent"); behind the engine since 0.9.0 ("0.9.0: q35 behind the engine"). logit_rows exists so a server's prompt step keeps a round's rows, not max_tokens x 248K floats. LSA prompts stay dense as lsa.py's quality measured; -vibes' maps' yarn is 40.
- include/osmos/q4x/dflash.h (Q4X_DFLASH_*): DFlash2 (incoai's Qwen3.8-Flash-Next-DFlash2) has 5 layers, a block of 8, top-k 16, a 2,048 window; q4x_dflash_create_for serves LFM3 (lfm3_dflash_*).
- include/osmos/q4x/weights.h (q4x_weights_experts, q4x_weights_create): Qwen on the membrane from 0.6.5 (DESIGN.md); the q4x overlay is huihui-ai's abliteration; PLE rows in DESIGN.md "Qwen's forward".
- include/osmos/q4x/forward.h (Q4X_MAX_BACK): each DeltaNet layer's S is 3.1 MB a slot: ~1 GB a sequence at 8.
- include/osmos/q4x/forward.h (Q4X_MTP_BLOCK): blocks 2-7 measured on mm (q4x_bench, 192 tokens): 33.6 34.1 35.2 35.7 34.6 34.8 tok/s; the engine's confidence floors end most rounds before 6.
- include/osmos/q4x/forward.h (Q4X_MTP_VOCAB): 97.8% of a text's tokens fall below 65,536; output projection 521 -> 137 MB a draft, drafted decode 35.7 -> 40.5 tok/s, acceptance unchanged (q4x_bench, 192 tokens; 32,768: 39.3, 100,000: 38.5). DFlash2 has 5 taps.
- include/osmos/q4x/forward.h (Q4xOptions.npu): the NPU lane is 0.7.0 (src/q4x/hip_q4x_npu.c, kernels iq3xxs/, iq2s/, iq4nl-down/); 0.16.0 moved attaching it to q4x_forward_npu after create.
- include/osmos/q4x/forward.h (Q4xForward): DESIGN.md "Qwen's forward, op by op"; weights ~78 GB resident. dense attention past QSA's 2,048-token budget measured its equal: 2.7136 over 8,192 tokens vs QSA's 2.7193, so the selection was not built.
- include/osmos/q4x/forward.h (stream_ngram): per_layer_token_embd is 28.8 GB of UD-IQ3_XXS, ~1.4 KB a token read; DFlash2 weights ~0.6 GB at Q8_0.
- include/osmos/q4x/forward.h (q4x_seq_mark_*): marks came in 0.7.5 for osmos-serve's conversation prompt end; ~118 MB for Qwen3.8-Flash-Next whatever the position vs a whole state's 2.9 GB at 190K.
- include/osmos/q4x/forward.h (q4x_seq_prompt / forward_whole / mtp / dflash): DESIGN.md "0.6.3", "0.6.5: Qwen on the membrane", "Qwen's MTP head", "DFlash2: a block drafter for Qwen".
- include/osmos/run/engine.h (OSMOS_DRAFT_CONF_MIN / CUM_MIN): swept for energy at low-power (DESIGN.md "0.3.x: drafting for joules"): 0.1 the least J a token, 0.5 (maya's) 6% more, 0.0 as much (the early stop gone).
- include/osmos/run/engine.h (OSMOS_NPU_SHARE_*): best measured, 8K prompts at performance (DESIGN.md "0.7.0"): DeepSeek 0.10 / 0.15 / 0.20 = 641 / 642.5 / 635.5 tok/s (GPU 626); Qwen UD-IQ3_XXS 0.05 / 0.10 / 0.15 = 954.8 / 947.1 / 919 (GPU 929.9; means of 5, 5 and 2 rounds).
- include/osmos/run/engine.h (OsmosOptions): profile and rope_stages replaced the env vars INK2_PROFILE and OSMOS_LFM3_STAGES in 0.16.0; npu is 0.7.0; top_k came in 0.15.2; position-keyed draws in 0.14.0; marks in 0.7.5; one engine interface from 0.4.0 (DESIGN.md "0.4.0: one engine interface").
- include/osmos/run/fit.h (FIT_HEADROOM): DESIGN.md "the budgets at 1M": every edge started at 1 GiB; under it, runs failed.
- include/osmos/run/fit.h (FIT_RAM_FREE): the operator's rule: one box runs the model beside an editor, a browser, language servers and the agent harness.
- include/osmos/run/fit.h (FIT_BUDGET_NOW): before 0.16.0 budget 0 meant "fit now" to Qwen and Hy4, the smallest to Inkling, the dense weights alone to DeepSeek.
- include/osmos/run/fit.h (FIT_CHUNK, FIT_FIRST_COST, FIT_BUILDS): memory is taken ~0.93 GiB at once on this box (DESIGN.md, 0.16.0's flat); units' padding seen 6-12% (~6% on UD-IQ1_S at 1M); a sizing took 3-6 builds here.
- include/osmos/run/gpu.h (gpu_sleep_on_waits): DESIGN.md "0.3.0: energy a token", target 2: a 300 ms wait was 300 ms of a core spinning, 7 ms asleep; the event flag is not honoured on ROCm 7.15; osmos-serve and dbench call it at the top of main.
- include/osmos/serve/gen.h (GEN line): before 0.16.0 each number was read as its prefix ("12x" as 12, an id of -5 a huge index, 99999999999 wrapped). top_k is 0.15.2, seed 0.14.0; spec drafting is maya's.
- include/osmos/serve/slots.h (Slots): kept conversations are maya #356's, the operator's.
- include/osmos/text/answer.h (AnswerRule): DESIGN.md "0.5.10": Qwen3.8 at small talk closed its thinking and ended the turn at once, greedily, so every retry of rig's was the same empty turn.
- include/osmos/text/chat.h: maya vendors encoding.py unchanged as serve/ds41_encoding.py; tests/test_chat.c holds the port byte for byte (tools/gen_chat_fixtures.py); the shaped parse is #34.
- include/osmos/text/chat_hy4.h: held byte for byte by tests/test_chat_hy4.c (tools/gen_chat_fixtures_hy4.py); the release's efforts are no_think / high / max, AngelSlim's GGUF (from an internal checkpoint) adds low.
- include/osmos/text/chat_ink2.h: unsloth's GGUF carries a longer reconstruction of a reference server's renderer, not the checkpoint's template; held by tests/test_chat_ink2.c (tools/gen_chat_fixtures_ink2.py).
- include/osmos/text/chat_lfm3.h: the template is vibes1.7b's GGUF's tokenizer.chat_template (LFM3-1.7B's); held by tests/test_chat_lfm3.c (tools/gen_chat_fixtures_lfm3.py).
- include/osmos/text/chat_qwen.h (qchat_render_with): 0.7.1: a user turn of tool responses as text, defused, stopped looking like one - the renders differed, a 400; held by tests/test_chat_qwen.c (tools/gen_chat_fixtures_qwen.py).
- include/osmos/text/json.h (json_parse_within): added in 0.16.0 for osmos-api's untrusted request bodies.
- include/osmos/text/tokenizer.h (Tokenizer): tests/test_tokenizer.c holds it against llama.cpp's llama-tokenize token for token.
- include/osmos/lsa.h: design in DESIGN.md "the 10M agent"; the maps trained on -vibes (qwen/lsa.py).

**DeepSeek (src/ds4), the engine (src/run), q35, lfm3, cpu, npu, lsa**

- src/ds4/ds4_impl.h (FWD_SCORE_BYTES): 512 MiB of indexer scores is 2,048 tokens a chunk at a 64K context, 128 at 1M.
- src/ds4/ds4_impl.h (FWD_CKV_F32_ROWS): 32,768 rows is 64 MB at 512 values.
- src/ds4/ds4_impl.h (Forward.dfds, mem): the O_DIRECT pool reads date from 0.3.0; the membrane's design is DESIGN.md "0.5.8" and "0.6.2".
- src/ds4/ds4_impl.h (Forward NPU fields): the NPU beside the GPU came in 0.7.0.
- src/ds4/ds4_impl.h (reading, lane_on / Seq.failed): a prompt's read takes the large steps' math at any size since 0.7.1 (a short read after a reused prefix took the lane's and its bits differed); a failed placed step refused until reset/load since 0.7.1.
- src/ds4/ds4_impl.h (Seq.slot): 0.16.0 - the engine took a step's last vocab_rows as kept, those the head skipped too; slot[] now names the rows the head computed.
- src/ds4/ds4_impl.h (Seq.hi): 0.9.2 - rollbacks back to back with no step between each took SEQ_MAX_BACK, so 6 then 16 left the ring's slots and last[]'s n-gram short; hi counts the depth since then.
- src/ds4/ds4_impl.h (Seq.dring): its comment said 0.16.0 makes the drafter's rings at first use (a first draft or a state's load, SCOPE.md) but seq_create still makes them with the sequence (~0.2 MiB) - check; 0.11.2 - a reset or load without rings left the rows and a draft read the last conversation's.
- src/ds4/ds4_impl.h (fwd_dense ..): hip_ds4_resident.c and hip_ds4_make.c were one file before 0.16.0.
- src/ds4/hip_ds4_attn.c (the masked index scoring): only the kept blocks' rows scored on a masked layer since 0.7.3.
- src/ds4/hip_ds4_attn.c (ops_index_score_dot4): the int8 indexer dots came in 0.7.4, the same bits at 2.4x the speed of the F32 scoring.
- src/ds4/hip_ds4_draft.c (widen): a BF16 vector's n values checked, no fewer, since 0.7.1.
- src/ds4/hip_ds4_draft.c (drafter destroy): its buffers freed from the ledger's record since 0.16.0 (four hand-kept lists before).
- src/ds4/hip_ds4_ffn.c (the prompt's read ahead): a prompt's next-layer union read, not the whole layer - 41% of a layer's experts are never picked, each read the SSD's time a prompt waits on.
- src/ds4/hip_ds4_ffn.c, src/ds4/hip_ds4_npu.c (NPU parts): the NPU beside the GPU came in 0.7.0.
- src/ds4/hip_ds4_make.c (FWD_ROW_THREADS): Engram's reads measured at 64 threads 832,000 random rows/s, 128 no more (DESIGN.md).
- src/ds4/hip_ds4_make.c (forward_create_with): 0.16.0 - the lane, drafter and NPU made whole inside the build (attached after, by their own calls, before); Scratch freed from the ledger record (an array of its pointers before).
- src/ds4/hip_ds4_resident.c (FWD_FETCH_THREADS): 12 fetcher threads - 4 reach the SSD's ceiling, 12 serve a decode's miss sooner (DESIGN.md, UD, step 5).
- src/ds4/hip_ds4_resident.c (fwd_guess_routers): the guess's BF16 router copy halves its bytes a layer (unsloth's UD: 7.9 -> 3.9 MB).
- src/ds4/hip_ds4_seq.c (seq_load): a state's n-gram tokens checked for any model since 0.16.0; part-way prompt states (osmos-serve's points) since 0.7.5.
- src/ds4/hip_ds4_step.c (taps): a prompt piece of 2,125 tokens runs sub-batches of 2,048 and 77 - why the taps take the layer's last rows across sub-batches.
- src/ds4/hip_ds4_step.c (forward_batch): a refusal before the history moves leaves every sequence as it was since 0.11.2; a failed placed step breaks the sequence (refused until reset/load) since 0.7.1.
- src/ds4/hip_ds4_wait.c (fwd_wait): DESIGN.md "0.3.0: energy a token", target 2 - a decode waits 40 times a step, a sleep's wake costs ~0.2 ms (plain decode 14.7 -> 13.2 tok/s asleep), so decode spins.
- src/lfm3/hip_lfm3_make.c (lfm3_stages_parse): 0.11.2 - a malformed stage string used whatever parsed before it; now refused.
- src/lfm3/hip_lfm3_seq.c (lfm3_seq_prompt, lfm3_seq_rollback): 0.11.2 - an end past the context was taken (the other families refused it); a crossing step's tokens rolled back past the stage's from left the new stage's rope at an old position.
- src/lfm3/hip_lfm3_step.c (lfm3_step_runs): 0.11.2 - a refused step left the step before's rows readable through a half-rewritten slot table.
- src/lfm3/lfm3_impl.h (lsa_id): the maps file's hash in lfm3_identity since 0.11.2.
- src/lsa/lsa.c (file head): the host read's agreement with lsa.py's sets is measured in tests/test_lsa.
- src/q35/hip_q35_make.c (forward destroy): buffers freed from the ledger record since 0.16.0 (three hand-kept lists before).
- src/q35/hip_q35_make.c (head_q8): the BF16 LM head is 2.54 GB a decode token reads; as Q8_0 1.35 GB.
- src/q35/hip_q35_seq.c (file head): q35 behind the engine is DESIGN.md "0.9.0: q35 behind the engine".
- src/q35/hip_q35_seq.c (q35_seq_load): the closed-blocks check moved before the parts are sized in 0.16.0 (it ran after).
- src/q35/hip_q35_step.c (file head): one stream, no side work - the first version, the reference's bits checked layer by layer before any of q4x's overlap is taken over.
- src/q35/hip_q35_step.c (q35_step_runs): 0.11.2 - a refused step left the step before's rows readable through a half-rewritten slot table.
- src/run/fit.c (FIT_FIRST_COST): the first cost is the most the units' padding has been - the box's 6%, test_fit's models 12%; at 1, 90 GiB over 6% padding went 5 GiB past the target. Re-check it if the padding grows.
- src/run/fit.c (fit_next, the flat): 0.16.0 - a fractional creep across a flat: 99.63 / 99.47 / 99.25 / 99.02 GiB all left ~0.8-0.96, the builds ran out, 84.98 kept against 98.88; now stepped below the flat by one step.
- src/run/fit.c (the cost floor of 1): 0.15.0 - a measure under 1 (MemAvailable's wobble) stepped the box 98.99 -> 104.06 GiB, 2.79 GiB of RAM left.
- src/run/hip_engine.c (the family list): the families named from the table since a hand-kept list went stale (three of six).
- src/run/hip_engine.c (osmos_create): sampling's row and pick made whole at create since 0.16.0 (made at their first use before).
- src/run/hip_engine.c (osmos_room): one room rule since 0.16.0 - osmos1.7b and the 27B reported the GPU's free memory alone.
- src/run/hip_engine.c (osmos_batch): 0.16.0 - one path for every family's runs: before, each family built its runs (Qwen split past 64 sequences, the others refused) and osmos_read checked no token; Inkling, the 27B and Qwen embedded any token.
- src/run/hip_engine_ds4.c (file head): each call as osmos-serve made them before 0.4.0; a prompt's read in the large steps' math since 0.7.1.
- src/run/hip_engine_hy4.c (file head): hy4's sequence is DESIGN.md "0.10.0 step 2".
- src/run/hip_engine_hy4.c (m_open): --lsa was taken and ignored until 0.11.2; now refused.
- src/run/hip_engine_hy4.c (HY4_DRAFT_CUM_MIN 0.45): a verified token's experts ~10 ms of a round's ~146; Q3_K at 1K, 128 tokens (2026-11-19, prompt on the matrix cores): floor 0.15 / 0.3 / 0.45 / 0.6 / 0.75 code 21.9 / 23.2 / 24.0 / 23.4 / 23.4 tok/s, prose 26.0 / 26.2 / 27.7 / 26.2 / 26.0 (on Q4_K_M 0.3 had been between code's 0.4 and prose's 0.25).
- src/run/hip_engine_ink2.c (file head): Inkling-2-Small the third family, 0.8.0.
- src/run/hip_engine_ink2.c (INK2_STEP_TOKENS 8192): an 8K prompt (a 40 GiB room) 115 / 238 / 321-333 tok/s at 2,048 / 4,096 / 8,192 tokens a step, the forward 54.8 / 58.0 / 64.5 GiB with the room (the logits' [max_tokens][n_vocab] 6.6 GB of 8,192's).
- src/run/hip_engine_ink2.c (INK2_LOGIT_ROWS): 1,024 rows x the vocabulary's 201,024 F32 = 0.77 GiB (every row of an 8,192 step: 6.1 GiB).
- src/run/hip_engine_ink2.c (INK2_DRAFT_CUM_MIN 0.5): 0.15.2, low-power, osmos-api, code / prose at temperature 0, 500 tokens: 0.95 11.5 / 11.1 tok/s, 0.9 (0.8.x's) 11.8 / 11.3 and 11.8 / 11.5, 0.7 12.5 / 12.0, 0.5 12.7 / 12.4, 0.3 12.6 / 12.1 - the verify cheaper than when 0.9 won, shorter rounds now pay.
- src/run/hip_engine_ink2.c (INK2_DRAFT_CUM_MIN_WHOLE 0.5): Inkling-2-Mini, BF16 drafter, low-power, 2026-11-20, 2,048-token code prompt / 64-token one, 256 tokens: 0.9 43.4 / 29.2 tok/s, 0.7 47.6 / 32.7, 0.5 48.6 / 32.8, 0.3 48.7 / 32.1, 0.1 48.7 / 29.9 (plain 24.2 / 25.6).
- src/run/hip_engine_ink2.c (s_draft): a verified token reads ~0.4-0.6 of a step's experts; 0.8.x picked 0.9 with a ~12 ms draft (p2 13.8 -> 14.5 tok/s, plain 9.1; p1 13.5 -> 13.4, plain 11.5; p3 14.2 -> 16.9, plain 14.3; 0.5, 0.6 below 0.7, 0.8 its tie with p1 4% under); 0.5 since 0.15.2.
- src/run/hip_engine_lfm3.c (seed_window): 0.11.2 - a seed_window of 0 left every prompt unseeded and a drafted turn refused.
- src/run/hip_engine_q35.c (file head, Q35 logit rows): q35 behind the engine is DESIGN.md "0.9.0: q35 behind the engine"; OSMOS_MAX_LANES x 9 rows of 248,320 floats is 0.57 GB.
- src/run/hip_engine_q4x.c (reads_apart): one math for a prompt's small and large steps since 0.7.1's replay.
- src/run/hip_engine_seq.c (oseq_draft): the vocabulary check every family's since Hy4's drafter returned 0 drafts on a bad token.
- src/run/engine_impl.h (the step, takes, kept, handles): 0.16.0 - Qwen alone refused a step past the context and at 0 sized its step to the whole context; five hand-kept option lists (stream_ngram taken silently by every family but Qwen's, no_guess by Inkling's); six copies of the kept view; hip_engine.c and hip_engine_seq.c one file before.
- src/cpu/lane.c (the pool): a phase is tens of microseconds, so the barrier spins; any split's bits held by test_cpu_lane.

**Qwen (src/q4x), Inkling (src/ink2), Hy4, memory (src/mem), model files (src/model)**

- src/q4x/q4x_impl.h (Q4xBuf): freeing Q4xBuf as an array of its first pointers was 0.15.2's double free; its buffers are freed from the forward's record only.
- src/q4x/q4x_impl.h (Q4X_ROW_THREADS): 64 readers is DeepSeek's Engram measure: 832,000 random rows/s, 128 readers no faster.
- src/q4x/q4x_impl.h (Q4X_EXPERT_READERS): 12 is DeepSeek's experts' reader count.
- src/q4x/q4x_impl.h (q4x_pin_wait): without the wait, 0.5.10's drafts came a run apart (a seed's copy queued behind a busy GPU read the next draft's tokens).
- src/q4x/q4x_impl.h (Q4xForward.npu): the NPU beside the GPU came in 0.7.0.
- src/q4x/dflash.c (sel_rank check): before the sel_rank % 32 check (0.11.2), a selector rank off Q8_0's 32-row block refused every draft.
- src/q4x/dflash_core.h (DfHost): the DFlash2 core was split out in 0.11.2; q4x's and LFM3's drafts kept their bits as before the core, the core's call sequence each host's before it.
- src/q4x/dflash_core.h (DfBuf): 0.16.0 stopped freeing DfBuf as an array of its first pointers; freed by name through one ledger.
- src/q4x/hip_q4x_draft_dflash.c (q4x_dflash_seed): the step_id guard on b.taps came in 0.9.2 (a batch past Q4X_MAX_RUNS is several steps).
- src/q4x/hip_q4x_draft_mtp.c (pending h): 0.5.10 read s.pend unwritten at position 0; now zeros.
- src/q4x/hip_q4x_draft_mtp.c (q4x_mtp_seed): the step_id guard on m.hid came in 0.11.2, after another sequence's h was read as its own.
- src/q4x/hip_q4x_layers.c (up_mean, mm_run_gated_mean): the up's F32 neither written nor read: 168 MB a mixer fewer at a 2K step; a 4K prompt's up and mean 366 -> 281 ms, low-power. bits held by test_gated_mean_gpu.
- src/q4x/hip_q4x_layers.c (q4x_mix, the silu's f16 in b.xe16): a 2K step's own buffer for it tipped UD-Q4_K_XL's 8K prompt in 4K steps past the GPU's memory (a kernel's code then not loaded: HSA_STATUS_ERROR_OUT_OF_RESOURCES, the runtime's segfault).
- src/q4x/hip_q4x_layers.c (q4x_mix, q4x_hc_norm_inject): fused norm + inject on a prompt: a 4K prompt's norms and injects 479 -> 361 ms, low-power; fused on a small step instead would cost decode 27.4 -> 25.6 tok/s.
- src/q4x/hip_q4x_make.c (df_ring): the ring is window + Q4X_SLOTS since 0.9.2; a ring of the window alone let a rollback then a shorter seed read up to 6 dropped positions' keys as the window's oldest.
- src/q4x/hip_q4x_make.c (q4x_forward_create): streams/events refused go through q4x_forward_destroy; 0.7.1's free(f) leaked them.
- src/q4x/hip_q4x_make.c (experts_bytes): 0.15.0 counted every expert when the budget was 0, so a machine short of the whole model was refused rather than streamed.
- src/q4x/hip_q4x_make.c (fixed_bytes): since 0.16.0 the fixed part is counted from the tables and records, not read as the GPU's free memory before and after.
- src/q4x/hip_q4x_moe.c (q4x_moe_shared): the shared expert on s2 beside the routed ones: plain decode 23.9 -> 25.8 tok/s, drafted 40.1 -> 43.6, low-power. the NPU's share came in 0.7.0.
- src/q4x/hip_q4x_npu.c (file): the NPU beside the GPU came in 0.7.0; the 128-token part's three names (npu_pack.h, q4x_ops.h, kPart) tied by a static assert in 0.7.1.
- src/q4x/hip_q4x_npu.c (cost): spikes/npu/RESEARCH.md's NPU times, gate + up then the down: IQ3_XXS 281 + 139 us, IQ2_S 603 + 139 us.
- src/q4x/hip_q4x_resident.c (q4x_room_left_past): FIT_HEADROOM exists because UD-Q4_K_XL (n-gram table resident, 8K context in 4096-token steps) left 0.02 GiB after its sequence and segfaulted in hipLaunchKernel loading a kernel's code.
- src/q4x/hip_q4x_resident.c (q4x_room_left_past): before 0.16.0 the machine was read with 8 GiB kept whatever --fill; now the ledger's room with --fill's RAM kept.
- src/q4x/hip_q4x_seq.c (STATE_VERSION): version 4 (the MTP head's cache, indexer, pending h) came in 0.9.2; before it the head's attention read rows another conversation's seeding left.
- src/q4x/hip_q4x_seq.c (q4x_seq_load): every load's tokens checked since 0.16.0; a broken sequence's reach is 0 since 0.11.2.
- src/q4x/hip_q4x_seq.c (MarkHeader): 0.16.0 gave the mark a version and identity like every family's; its magic alone before.
- src/ink2/ink2_impl.h (Ink2Forward.pf): the profile moved from a process's statics into the forward in 0.16.0; the forward's parts split from one file in 0.16.0.
- src/ink2/geo.c (upstream keys): upstream llama.cpp's Inkling-2 keys are its PR #32694's.
- src/ink2/hip_ink2_draft.c (the fold): the folded head is 55 MB as Q8_0, 103 MB as BF16; a step reads it whole.
- src/ink2/hip_ink2_draft.c (ink2_seq_seed): the tap_step guard came in 0.9.2; so did sizing the buffers by the drafter's block, not INK2_MTP_BLOCK (which ran past a block of 2 or 3's buffers).
- src/ink2/hip_ink2_make.c (mm_takes_bf16): a model whose BF16 is a side tensor (Inkling-2-Small's sink projections) keeps its matvec and 0.11's bits; other families' BF16 matrices keep their matvec as before.
- src/ink2/hip_ink2_make.c (fixed_bytes): since 0.16.0 counted from the record, not read as the GPU's free memory before and after.
- src/ink2/hip_ink2_moe.c (moe, run bounds): before the bound on a run's launch, a decode's verify launched empty experts' kernels, 3 a pass.
- src/ink2/hip_ink2_moe.c (moe, read ahead): a prompt's read ahead: 27.0 against 31.5 s of prompt steps, 900 tokens. on a decode the guess named 26% of its misses and read ~80 experts a token never picked: 4.25 against 4.6 tok/s, so decode doesn't read ahead.
- src/hy4/hy4_impl.h (HY4_SCORE_ROWS): unbounded, a step of 4,096 at a 1M context took 4.3 GB of score scratch; now sub-batches of 256.
- src/hy4/hy4_impl.h (Hy4Forward.kring): the token keys a ring since 0.11.0; before, a row a position (6 KB a token).
- src/hy4/hip_hy4_draft.c (hy4_dfly_load): the max_tokens >= ROWS check came in 0.11.2 (the MLA table is max_tokens x heads).
- src/hy4/hip_hy4_draft.c (head4): the drafts' head Q4_0 instead of Q8_0 (a round reads it a draft: 5 x 0.39 GB at Q8_0). Q3_K at 1K, 128 tokens, A/B in one session (2026-11-19): code 24.1-24.6 -> 25.6-26.2 tok/s (the same 87 accepted, 106 drafts against 112), prose 27.5-28.1 -> 28.3-29.0 (the same 96); +209 MB.
- src/hy4/hip_hy4_layer.c (engram): Engram's projection stays on the matvec in a read: on the matrix cores' f16, layer 1 was 6.3e-3 of its largest off the reference on osmos's own input, 2.3e-4 in F32 (the other layers' f16 error).
- src/hy4/hip_hy4_make.c (fixed_bytes): since 0.16.0 counted from the records, not read as the GPU's free memory before and after.
- src/hy4/hip_hy4_moe.c (mv_experts): a one-token decode on the single-token kernel: Q4_K_M's experts 32 -> 14 ms a token (2026-11-19).
- src/hy4/hip_hy4_resident.c (rope frequencies): the dim / 2 > 256 check came in 0.11.2, after a file's rope_dim past 512 wrote past h.
- src/hy4/hip_hy4_seq.c (hy4_seq_prompt): before 0.11.2 an end past the context was taken (the other families refused it). STATE_VERSION 2 is 0.11.0's cache rows (Q8_0 latents by default).
- src/hy4/hip_hy4_step.c (f->rows = 0): came in 0.11.2; a refused step left the step before's rows through a half-rewritten slot table.
- src/mem/cuda_slots.c (file): on the discrete card the GPU's reads of pinned host memory cross PCIe: GPU0 x16 Gen5 ~54 GB/s, against VRAM's ~1.8 TB/s.
- src/mem/experts_plan.c (file): the plan is 0.12.3's Inkling sizing, shared by every family; the slots' round-up to whole grains counted since 0.16.0.
- src/mem/fetchq.c (fetchq_read, split): chunks of many units side by side defeat the file's readahead: a load measured 16 -> 22 s.
- src/mem/hip_ledger.c (LEDGER_*): the ledger's reading is DESIGN.md's 0.15.2 section; the count-back figures (~1.25 ms a GiB, 32 GiB in 40 ms, steps of 1.9-6.7 GiB a 10 ms, idle steps 7 MiB at most, the GPU's 115 GiB) size LEDGER_NAP_MS, LEDGER_STILL and LEDGER_WAIT_NAPS: re-check on a driver change.
- src/mem/membrane.c (pend): a failed read's hold stays its pool's since 0.11.2; looked up again it was the membrane's and the stream's slot was held for good.
- src/mem/membrane.c (warm start): a refusal kept the warm start's holds before 0.7.1, the room held for good.
- src/mem/resident.c (place): the part offset an int before 0.7.1, wrapped by a first part of 2 GiB or more.
- src/model/dspark_index.c (number, dims product): the 64-bit overflow refusals came in 0.7.1 (a product wrapped 64 bits before).
- src/model/gguf.c (split count key): before 0.7.1 a string-typed count had its pointer bits read as the integer.
- src/model/gguf.c (shard_path): before 0.7.1 a shorter name's tail was written past, and a count spelt otherwise opened siblings of another name.

**the kernels**

- kernels/q4x.hip (norm loops, loads issued together): a decode step's norm went 5.7 -> 4.3 us warm (cn.hip scratch bench) once a thread's dim / kThreads-apart loads were issued together under __restrict__.
- kernels/q35_attn.hip (part_keys): 0.11.2 made a token's split its own; before it, past 8,192 keys a step's first tokens took the last token's split, so a token's bits depended on the step.
- kernels/select.h (select_core): 0.7.3 added the LDS gather of the first pass's bin and the one coalesced emit pass; 0.7.4 made DeepSeek's and Qwen's selection one shape and added the chunked small-step selection (its picks the one-block selection's, bit for bit).
- kernels/mm.h (x16 layout): the tiled x16 (a wave's fragment 512 contiguous bytes, 4 lines a load not 16) was measured: the activations' loads were what bound many-token steps.
- kernels/mm.h (kPipe): x double-buffered at G 2 (Q5_K's 32-value slabs): wo_a 7.24 -> 5.69 ms at 2048 tokens, the shared expert's gate 2.01 -> 1.87 ms; at G 8 (the IQ experts' 128-value slabs) a real layer 15.2 -> 22.0 ms - hence G <= 2.
- kernels/mm.h (kRegA, the A operand from the decode at one column tile): against the slab through LDS at a token, each matrix from DRAM (dec1 / dec_ds / exp1, low-power, 2026-11-07): Q6_K long rows +6-16% (Qwen DeltaNet pair 183 -> 207 GB/s, attn_q 172 -> 200, logits 179 -> 203; DeepSeek wo_b 193 -> 204, wo_a 191 -> 207), Q8_0 +13% (Qwen hc mixers 156 / 147 -> 178 / 166), IQ4_NL +7% (142 -> 151), IQ4_XS +5%; Q6_K short rows (64-value slabs: DeepSeek q_b, 1,280 columns) -7%, IQ2_S -10%, IQ3_XXS and Q2_0 level. a token's dense reads Qwen 23.2 -> 20.7 ms, DeepSeek 34.2 -> 33.1 (Q5_K: m1.hip's q_b 181 -> 143 us). UD-Q4_K_XL expert types (mmsweep q4, 10 experts cold, low-power, 2026-11-09): Q4_K at 128 x 8 x 8 103-107 -> 78-80 us, Q5_1 111 -> 72-75; a 512-token prompt 247 -> 409 tok/s, ids hash the same.
- kernels/mm.h (kLockstep / kLockstepSlabs): down's 17,408 columns (34 slabs a wave) read 1.6x its bytes from DRAM with the waves drifting apart; in step 156 -> 177 GB/s. rows of 10-12 slabs a wave lose 3-8% to the barriers (gate / up, qkv, ssm_out: fp4bench MM, performance profile), so kLockstepSlabs 16 sits between the two measured. the loop is compiled twice because a runtime barrier branch cost the others 5-8%.
- kernels/mm.h (gemm_kernel dead tile): 0.11.2 bounded a dead tile's reads to the x16's round16(n); before it they read up to the block's 256 tokens, past a buffer sized to the step.
- kernels/mm.h (kOneTile group kernel): a token's 8 experts (mmsweep ink2, low-power, Inkling-2 shapes): IQ1_S gate 285 -> 190 us, IQ2_XXS 222 -> 201, IQ2_S down 251 -> 232-248; IQ3_XXS down 250 -> 268-304 (slower: not taken).
- kernels/mm.hip (Tuned): shapes measured on gfx1151 2026-10-29. Q5_K's small slabs + more waves: q_b 88 -> 163 GB/s, the head 123 -> 157; Q8_0 and Q6_K near their matvec's at SL 128. IQ experts at 4 waves of 128 (16 waves of 64 ran 5 slabs a wave to 5120 columns then a 16-way LDS sum; counters: waves 52-76% waiting, 14% at the barrier): blk.24 gate 17.6 -> 13.9 ms, blk.10 down 22.6 -> 15.7, a decode token 74.0 -> 71.6 ms, a 4096-token prompt ~294 -> ~314 tok/s. column tiles at 1024 tokens (4096 x 4096): 8 for all but Q8_0, whose 4 is 1.30 ms to 8's 1.62 (kMaxCt 4).
- kernels/mm.hip (Short<kQ6_K>): unsloth UD q_b's 1,280 columns (2026-11-03): 8 waves of 64-value slabs 170.8 -> 197.0 GB/s at a token, error 1.6 -> 1.4 u|wx| (4 waves of 128: 200.0 GB/s but 2.9 u|wx|); long rows keep 128 x 8 (out_b's 8,192 columns: 202.4 GB/s against 144.1 at 64 x 8).
- kernels/mm.hip (Odd<kQ8_0>): 10240 x 320 at a token 32.4 -> 22.2 us (mmsweep).
- kernels/mm.hip (Tuned, Qwen3.8 expert types): 10 experts cold (mmsweep 2026-11-06; SL 64-256, W 4-8, U 2-8): IQ4_NL down 69.5 -> 57.7 us at 64 x 4 x 4, IQ4_XS 68.7 -> 53.0, IQ3_XXS gate / up 58.7 -> 53.5 at 128 x 8 x 8, Q2_0 45.3 -> 39.9 at 64 x 8 x 4.
- kernels/mm.hip (Tuned<kMXFP8>): mmsweep mini, low-power, 2026-11-20, 8 experts at one token, Mini's 1,152 x 2,304 gate / up and 2,304 x 1,152 down: default 128 x 8 x 8 95 / 89 GB/s (generic decode_h 57 / 48), 64 x 4 x 4 155 / 151 (a plain read 224).
- kernels/mm.hip (Tuned<kBF16>): Mini's BF16 values below f16's normal range: 322,439 of 1.93 G.
- kernels/mm.hip (Bf16Nine): mmsweep bf16 at a token, low-power: q / gate 3,072 x 2,304 197 -> 228 GB/s (matvec 210), k / v 1,024 x 2,304 190 -> 200 (matvec 173); the 3,072-column output at 128 x 8 x 8 217 GB/s, 9 waves 204.
- kernels/mm.hip (Tuned<kQ4_K>, <kQ5_1>): mmsweep q4, low-power, 2026-11-09, 10 experts cold: Q4_K gate / up 78-80 us at 128 x 8 x 8 -> 58-60 at 32 x 16 x 2; Q5_1 down 72-75 -> 63-64 at 32 x 8 x 2 (16 waves slower). a 512-token prompt 409 -> 507 tok/s, decode 22.0 -> 23.2. perplexity within scatter (2K 6.9661 vs 6.9754, 8K 2.7434 vs 2.7354); 64-value slabs through LDS (64 x 8 x 4 / 64 x 4 x 4) moved it up +0.5% / +1.3%, not taken.
- kernels/mm.hip (x16 vectorized kernel): one value a thread with a 64-bit divide each ran ~15 GB/s, the prompt's 6.9 s at 32K.
- kernels/mm.hip (slot gather to x16): a value a thread's scattered 2-byte stores vs 8 a thread: a 2048-token step on the IQ3 pack 2.51 -> 1.09 ms a layer (low-power, 2026-11-10).
- kernels/mm.hip (GroupPlan): mmsweep experts, real blocks, 160 experts cold, low-power, 2026-11-09, vs group_ct: Q4_K +22 / +42 / +17% at 24 / 37 / 64 tokens, +13% at 128; Q5_1 +6 / +28 / +8%, +42%; IQ4_XS +7 / +6 / +9% (128 level); IQ4_NL and Q2_0 level at 24-64, +16% and +60% at 128. DeepSeek (2,304 x 5,120, 64 experts): 2 row tiles 25-68% slower for every codebook type (IQ2_XXS / XS / S, IQ1_S), Q2_K +30 / +7 / +7%; the gemm at 128 IQ3_XXS +41%, Q2_K +35%, IQ2_S +16%, IQ1_S +6-10%, IQ2_XXS and IQ2_XS -4 .. +6% by shape (not taken); Qwen's IQ3_XXS gate level (-1%). bits checked by test_mm_gpu's mm_group at 24 / 37 / 64 / 100 / 128 tokens against mm_run.
- kernels/mm.hip (resident_blocks): IQ1_S one block a tile 204 us vs the persistent grid 188 us (mmsweep ink2); sizing by the runtime's one-CU 64 KB LDS gave 7 blocks a WGP, 211 us, against the 12 the VGPRs allow, 190 us - hence the 2x for WGP mode.
- kernels/mm.hip (kGemm): 10240 x 2560 at 2,048 tokens, low-power: Q6_K 20.6 -> 27.0 TFLOP/s, Q8_0 20.5 -> 28.7 at 64 x 256 blocks (64 x 128: 22.8, 32 x 256: 22.4, without the second slab's LDS 25.5). Q5_K (Inkling-2-Small's dense) 2,048 tokens 1,058 -> 1,012 ms. bits checked by test_mm_gpu at 2,048, 64 and 33 tokens against 16, and Hy4-flash's 1,024 / 1,536-column Q8_0 rows.
- kernels/mm.hip (per-head x16 pass): a head's slice converted alone reads 2,048 rows 64 KB apart, ~15 GB/s.
- kernels/mv.hip (tune): R 1-2, U 1-8 swept on gfx1151 on ds1017's shapes (2026-10-28: an expert's 5120 x 2304 and 2304 x 5120, q_b, out_b, q_a, shexp).
- kernels/mv.hip (tune, F32 / BF16): unsloth's F32 router 384 x 5120 at one token, 4 in flight: F32 53.5 -> 38.8 us (147 -> 202 GB/s), BF16 copy 22.8 -> 19.5 (2026-11-04, 40 routers cold; R 1-4, U 1-8). 2-6 tokens (Qwen3.8 verify, mvsweep f32, low-power, 2026-11-09), 2 in flight: the mixers' inject 4 x 10240 13.2 -> 9.1 us at 4 tokens, 14.2 -> 12.7 at 6; alpha / beta 32 x 2560 7.1 -> 5.6 at 4; the router 512 x 2560 level.
- kernels/mv.hip (tune, Qwen3.8 expert types several tokens): mvsweep 2026-11-06, 10 experts cold, 2 and 2: at 2 tokens IQ3_XXS 73.2 -> 45.1 us, IQ4_NL 76.6 -> 55.0; at 4 86.6 -> 65.4, 92.7 -> 71.7.
- kernels/mv.hip (kWide): R 1-8, NW 4-32 on ds1017's BF16 5120 x 384 router at 8,192 tokens: 15.2 ms in chunks of 8, 5.5 at 4 x 8; R 3 NW 12 5.1, 6 or 8 rows 6.6-7.1, 16+ tokens 6.3-16.
- kernels/mv.hip (kWideF32, kNarrow): Qwen3.8 router 512 x 2560 at 2,048 tokens (low-power, 2026-11-10): R 3 NW 12 1.27-1.34 ms vs 4 x 8's 1.52-1.55 (R 3 NW 8-20 1.38-1.57, R 5 NW 12 1.42, R 2 or 8 slower). narrow tile: the mixers' inject 4 x 10240 520 -> 456 us; shared expert gate 1 x 2560 68 -> 30.
- kernels/mv.hip (kQ8Wide, one token): mvsweep hy4 / dense, cold, 2026-11-19: Hy4-flash sliding gate 16384 x 3072 305.8 -> 244.1 us, its output 3072 x 16384 281.2 -> 255.6, Qwen3.8 320 x 10240 21.5 -> 18.3; under 8M values level or a few % slower, hence the 8M floor.
- kernels/mv.hip (kQ8Wide, verify tokens): mvsweep hy4 3-6, 2026-11-19: tall (sliding gate 16384 x 3072) 1 x 2 294.3 -> 243.3 us at 3, 296.8 -> 249.3 at 4; wide (output 3072 x 16384, DFly2 fusion 3072 x 6144) 4 x 1 280.4 -> 253.8 at 3, 283.8 -> 259.3 at 4; 1 x 1 at 5 334.3 -> 296.1; 2 x 2 at 6 324.3 -> 287.7.
- kernels/mv.hip (tune_group1): 6 experts of ds1017's IQ types (2026-10-31, DESIGN.md): IQ2s at 2 x 4 gate 122.5 -> 110 us, down 149.8 -> 125.3; IQ1_M short rows (down's 2,304 columns) at 2 x 2 123.3 -> 118.5. Hy4-flash (mvsweep hy4, 16 cold, 2026-11-19): Q3_K 1536 x 1536 72.8 -> 67.4 us at 2 x 2; Q4_K 2 in flight at every shape (76.2 -> 72.2; Qwen3.8 UD-Q4_K_XL 640 x 2560 51.9 -> 49.4, 2560 x 640 69.6 -> 67.6). Qwen3.8 expert types (mvsweep 2026-11-06, R 1-8, U 1-4): IQ4_NL down 63.5 -> 53.3 us, IQ3_XXS gate / up 54.8 -> 40.1, IQ4_XS down 62.2 -> 43.1, Q2_0 32.3 -> 28.8 - 2 x 2 best or within noise.
- kernels/mv_fp4.hip (CUDA LDS stage): a lane reading its own 36-byte block (a ninth of each line used) measured 290 GB/s on a 5090, slower than the LDS-staged kernel.
- kernels/mv_fp4.hip (RDNA direct kernel): FFN gate / up 17408 x 5120, one token, low-power: fp4_kernel 41 GB/s (R 4, spilled), 139 (R 2); the direct kernel 228 (fp4exp). fp4bench SWEEP=1, GB/s: one token direct R 2 U 2 222; two R 4 U 1 211 (fp4_kernel R 2 96); three R 2 U 1 163 (fp4_kernel R 1 100); four fp4_kernel R 1 84 (direct's best 74: NT 4's registers).
- kernels/q8.h (launch bounds, 16 waves a SIMD): 5 tokens and up took 98-107 registers and ran at 12 waves: gate+up 19 experts at 5 tokens 1,143 us against 704 at 4 (q8bench, low-power; DESIGN.md "0.3.2").
- kernels/q4x_ssm.hip (conv run kernel): the plain conv_kernel ran ~100 GB/s on a 2048-token step's 10,240 channels, its loads a token's taps apart - why a channel's window is read once into registers.
- kernels/q4x_ssm.hip (kDeltaSplit): 48 heads a block each left 8 of the 40 CUs two; 4 blocks a head: a 2048-token step 4.2-4.3 -> 3.8-3.9 ms (low-power); 2 blocks 4.1, 8 4.6.
- kernels/q4x_ssm.hip (ring slots): slots - 1 kept because the oldest of the reach is never written; a rollback of all of it once read a stale slot.
- kernels/q4x_moe.hip (route kernel, one-wave picks): replaced 0.5.11's block-wide argmax a pick (8 barriers each): Qwen3.8's 512 experts 19.3 -> 13.9 us median a decode token (rocprofv3, low-power, 2026-11-09), ids hash the same.
- kernels/q4x_moe.hip (kPlaceInline): placing picks in tiles_kernel, one launch not two: decode 23.5 -> 23.8 tok/s; tables checked by test_q4x_moe_gpu (30 picks and 2,560 against a stable sort).
- kernels/q4x_moe.hip (moe_sum vector kernel): the scalar kernel ran ~140 GB/s on a 2048-token step, 10 dependent 4-byte loads a value.
- kernels/q4x_moe.hip (q4x_spin): 0.5.10's spin counted the shader clock (clock64) at 100 MHz's rate, ~20x short of `us`; hence wall_clock64 and its attribute rate.
- kernels/q4x_qsa.hip (kBlockedFrom, kScoreTokens): 0.7.3 added the blocked scores; vs the plain kernel at 511K (qxbench QX_N): 1 token 0.8x the time, 16 0.9x, 32 1.4x, 64 2.1x. 0.7.3 raised the scratch to 128 tokens' rows: at 32 tokens (the old floor) a 256-token step at 511K took 31.6 ms, its 64-token tile half empty; 128 tokens 15.9 ms, 67 MB there. 0.7.4 added the small-step score kernel and the chunked pick (sel::select_core).
- kernels/sparse_attn.hip (register tiles): measured on gfx1151 at 2,048 tokens x 640 keys (scratch sab.hip / sav.hip, all the same bits): scores 16 x 8 of a 64 x 128 block 8.9 ms (4 x 4 of 64 x 64 13.0, 8 x 8 9.4); values 8 x 16 of 64 x 256 9.8 ms (4 x 4 13.9, 8 x 8 of 128 dims 10.0).
- kernels/sparse_attn.hip (small tiles): the large tiles gave one token ~5 blocks of scores, 2 of values. 64 heads a block, not the 16 of the F32-key kernel: one token x 640 keys 136 -> 70 us a call (16 / 32 / 64 heads; F32 keys at 16: 59). scores' keys a block (2026-11-04, decode trace, UD-IQ1_S): 64 / 32 / 16 / 8 / 4 keys 1.18 / 1.16 / 0.97 / 0.88 / 1.03 ms a token; 8 heads a thread 1.78.
- kernels/sparse_attn.hip (row<F>): choosing the row size per key read it from the arguments at every load: 31 8-byte loads a values kernel, 28% slower than the F32 kernel before the packing - hence the F template.
- kernels/quant.h (decode_h, osmos_keep): the fused v_fma_mixlo_f16 differed from round(round(x)) for 40690 of test_quant_gpu's 3670016 Q6_K values; a volatile asm instead of the plain one cost a decode token 74 -> 85 ms.
- kernels/quant.h (iq2_h): the sign-by-xor decode took the decode's VALU 268 -> 172 a slab; a product fused with its rounding gave +0 for 256 of 3.67 M values of UD-IQ2_XXS's IQ2_XS (a -0 scale), caught by test_quant_gpu.
- kernels/quant.h (iq1_h): before 0.8.1 IQ1_S, the slowest decoder a value (60 GB/s against IQ2_XXS's 115), took decode_h's generic F32 path; its permute decode is checked by test_quant_gpu. IQ1_M has no reference model here, so it stays generic.
- kernels/attn.hip (index_score tile, kIx*): 1-4 tokens, 64-128 rows, 4-16 x 4-8 swept on gfx1151 at 2,048 tokens x 4,096 rows, 32 heads x 128: 47 ms a wave a row, 10.1 ms the tile (scratch ixb.hip).
- kernels/attn.hip (kIxRcFp4, kIxTokFp4): 8 x 8 and 16 x 4 thread blocks measured 15x slower (spilled); 4 tokens the fastest of 1, 2, 4 (ixbench).
- kernels/attn.hip (GATHER, FMA, dot4, Pick list / bmax, ops_block_max): added in 0.7.3; the one-token dot4 tile (TOK 1, kDTilesOne) and the dead-token skip in 0.7.4; ops_topk's keep_words bound rounded up to the last part in 0.11.2.
- kernels/attn.hip (kDTiles): row tiles a block at 1M rows (scratch d4b): 8 (512 rows) 66 ms, 4 71, 2 82, 1 94, 16 66. kDTilesOne 2 from ixbench IX_T=1.
- kernels/attn.hip (dot4 TOK): an 8-token tile of 512 threads for a verify's 5-8 tokens (keys read once) measured 1.0x the 4-token tile's two blocks: the kernel is ALU-bound, not read-bound; a verify's gain is the waves past its tokens skipping their sums, 1.22x at 6 tokens over 1M rows.
- kernels/ops.hip (kHcAhead): hc_dot_few with loads in flight a thread: 24 -> 10.5 us (DESIGN.md).
- kernels/ops.hip (router kernel): wave_pick replaced a block-wide argmax a pick (8 barriers each); test_router_gpu holds the new picks to that kernel's bits.
- kernels/ops.hip (argmax, kArgSplit): a vocabulary in one block took ~160 us of one block's loads; split in kArgSplit slices ~10 us.
- kernels/ops.hip (ops_sample): position-keyed sampling added in 0.14.0; top-k before top-p in 0.15.2.
- kernels/ops.hip (ops_rms_add_rms, kRmsAddRegs): with the halves' re-reads a 2,048-wide row took 13 us (low-power); values held in registers between the halves instead.
- kernels/ink2.hip (kFaDecodeWaves): measured on gfx1151 at Mini's shape (ink2_fabench DECODE=1, HEADS=24, W 1 / 2 / 4 / 8 over 512 .. 131,072 keys, low-power, 2026-11-22): each length's fastest W within 7% of the chosen rule.
- kernels/ink2.hip (kFaUnit): row tiles a block swept with INK2_FA_RT 1 / 2 / 4 at 16K full: 756 / 716 / 638 ms.
- kernels/ink2.hip (split decode W): a decode's blocks spent 80-89% of their cycles waiting on memory at one wave (profile), hence extra waves while the GPU is idle.
- kernels/ink2.hip (prompt fa R): Mini's 8 row tiles a block (HEADS=24 PREFILL=1 ink2_fabench, low-power, 2026-11-20): 512K keys 920 -> 684 us a token, 128K 221 -> 166; R changes no bit (DUMP at R 1, 2, 4, 8).
- kernels/hy4.hip (kSplitKeys, kTileKeys): mla_bench sweep (2026-11-18, low-power, a decode's 512-window and 1,024-key layers): 32 and 8 the fastest of 8..64 and 8..16 (64 us vs 64/16's 81, 16/8's 79).
- kernels/hy4.hip (ix_score_kernel): a thread a group reading its own key once a head (512-byte strides, 16 times) took 113 ms a decode step at 128K (2026-11-19); the unpadded query rows' 16-way bank conflict cost 5.45 ms a layer at 1M, a token; the scores are latency-bound: at 1M a token 1.6 ms a layer against ~0.6 of bytes - hence the 4-way split sums and the spread kernel.
- kernels/hy4.hip (ix_select_kernel): 0.11.2 removed its own F32 scoring loop (never called, its LDS rows at another stride than it read them); 0.11.2 also put a read's scores on the matrix cores at every step size (before, a read's step of kIxSpreadTokens or fewer took the F32 loop's, so a prompt's last chunk or a short turn got another math).
- kernels/hy4.hip (ix_wide_*): a block a token's radix over 32K groups took 113 ms a step at 128K, 0.9 s at 1M (2026-11-19), hence the spread selection for a step's few tokens.
- kernels/hy4.hip (DFly2 draft block): added in 0.11.0.

**the tools (osmos-api, osmos-serve, benches, requant), text, serve**

- src/serve/slots.c (index_dir, read_meta): 0.11.2 - two servers on one slot folder (another --max-tokens, --lsa or not, another quant beside) removed each other's conversations and in-flight writes; since then another identity's slots are left alone and a write's files are left until stale (an hour).
- src/text/bpe.c (bpe_word): 0.7.1 replaced a rescan of the word on each merge (quadratic in its length) with llama.cpp's queue of pairs, stale ones skipped.
- src/text/chat.c (truthy, the response_format / number rendering): 0.7.1 fixed a falsy response_format ([], false) rendering its section, and a number's str() rendering empty.
- src/text/chat_read.c (placeholder, the last user turn): 0.7.1 - the image placeholder in text parts and tool content used to be taken, and an empty user turn was not merged into; both fixed to encoding.py's behavior. chat_parse.c refuses a completion holding the placeholder since 0.7.1.
- src/text/chat_qwen_impl.h (qchat_name_ok): 0.7.1 - a client's name "f<|im_end|" plus the template's '>' made a special token; names with '<' or a newline are refused since.
- src/text/json.c (string): 0.16.0 - each string reserved the input's whole rest; a million short strings reserved terabytes of address space. now sized to its closing quote first.
- src/text/json.c (string, lone surrogates): 0.11.2 - a lone surrogate (a JS string cut between a pair's halves) was refused, and with it the conversation's every later request; now U+FFFD.
- src/text/json.c (dedupe): comparing each key with every earlier one was n^2 - one 1 MB body held a core 67 s; now a merge sort, n log n.
- tools/api/api.h (API_BODY_MAX): sized at twice the largest real body - 1M tokens x 2.98 bytes a token x 1.2 for escaping, ~3.6 MB; 0.16.0 cut it from 32 MB to 8 MB.
- tools/api/api.h (API_TREE_MAX): the costliest real shape measured is an agent's history with tool calls, a tree 1.72x its body (a prompt's 1.00x), so 4x the body max leaves 2.3x headroom; a body of tiny values reaches ~65x and is refused.
- tools/api/api.h (API_REQUEST_S, API_BODY_S_MB): 0.16.0 - a byte every 9 s, under the 10 s idle, held a connection for hours; now a whole-request deadline. this box's loopback and LAN run past 100 MB/s, the 1 MB/s floor is a slow tunnel's.
- tools/api/chat.c (api_chat): 0.9.2 - a template's own refusal was a 503 and clients retried it; now a 400. 0.9.2 also made a QUIT-cancelled answer an error, never a "stop". #25: a turn ended out of the format is an error, never its text as the answer.
- tools/api/config.h (Config): fill_orphans came in 0.7.3 (#47); preserve_thinking 0.11.3; temperature/top_p 0.14.0 (Inkling-2-Mini's release 1.0); top_k 0.15.2 (Qwen3.8's 20, osmos1.7b's 50); the slots options were the env knobs OSMOS_SLOT_* before 0.16.0. tools/api/config.c: npu 0.7.0.
- tools/api/engine.c (engine_quit): 0.7.1 - a stop killed the engine by PDEATHSIG before it set its conversations aside; now QUIT and a wait. the prompt's reuse line in the log came in 0.11.3.
- tools/api/http.c (http_read): 0.7.1 - Content-Length "-1" read as huge (a 413) and "12xyz" as 12. 0.11.2 - without the 100 Continue curl (past 1 KB) waited a second and a request was lost. 0.7.1 - a close with bytes unread reset the connection, the client never saw the status (http_linger). 0.9.2 - OpenAI's param/code added (context_length_exceeded).
- tools/api/loop.c, loop.h (call identity, LOOP_UNCHANGED, stuck): the loop signals came from issue #47 (0.7.3). 0.15.2 - arguments' keys sorted at every depth (before, a client reordering them made two calls of one); LOOP_UNCHANGED added (Inkling-2-Mini re-reading go.mod, 2026-11-22); stuck moved from repeat_count >= LOOP_REPEATS to LOOP_REPEAT_ANY (polling counted as a loop).
- tools/api/models.c (GET /v1/models): 0.22.1 (#88) - quantization, osmos.pack / bpw / file_type / engram; split out of main.c.
- tools/api/main.c: --allow-origin 0.16.0 (browser requests refused since 0.15.2); --ctx 0.7.3; /v1/models listed while loading 0.9.2; --keepalive-ms replaced OSMOS_API_KEEPALIVE_MS in 0.16.0; the idle close 0.7.1.
- tools/api/reply.c, reply.h: 0.11.2 - the boot tag in ids (a conversation across a restart held two calls of one id); x-should-retry: false (a client generated a whole answer three times for one error); the SSE keep-alive (a long prompt's read timed out, the retry read it again and timed out again). 0.7.1 - a whole answer looks for its client's leaving as tokens land. #34: a refused completion goes back with the error. 0.16.0 split chat.c / reply.c.
- tools/api/request.c (kFields, sampling, n, max_tokens): 0.16.0 - the fields became an allowlist (an unknown one was ignored: a misspelled max_token ran unbounded). 0.7.1 - n=2.0 was taken as one choice, and unknown sampling fields were ignored. 0.11.2 - max_tokens 4294967295 was refused as "a positive integer"; now as many as the context's room. sampling 0.14.0, top_k 0.15.2, loop signals 0.7.3 (#47).
- tools/api/request_ink2.c: before 0.9.2 thinking off was ignored for Inkling and the default effort 0.9 ran.
- tools/api/request_ds.c: the DeepSeek reader follows maya's frontend.py for DeepSeek.
- tools/serve/main.c (usage): kept conversations came from maya #356; the --slot-* flags were the env's OSMOS_SLOT_* (read with atof) before 0.16.0. 0.16.0 - a --fill the machine cannot keep free is refused (the ledger's; it started on the smallest build before). --stream-ngram leaves Qwen's 26.8 GiB n-gram table (UD-IQ3_XXS) out of GPU memory. 0.7.1 - --max-tokens 0 read a prompt 0 tokens a step forever. 0.11.2 - --parallel past 64 overran a round's lane arrays, every batch refused.
- tools/serve/multi.c: --parallel lanes came from maya #587 (the operator's). 0.16.0 - "STOP 7x" stopped 7; the rid is read whole since.
- tools/serve/conv.c, serve.h (Point, conv_continue, conv_read): the prompt's and the user turn's points came in 0.7.5; a family that reads apart goes back to its prompt's point since 0.7.1 (0.7.0 continued on the decoded state). 0.7.1 - a conversation not kept still moved kept ones to make room, then was refused.
- tools/serve/conv.c (conv_cancel_read): before 0.9.2 a cancelled read restarted the conversation every time, so a client's retry after a timeout read the whole conversation again (and, the read longer than the timeout, again).
- tools/serve/conv.c (conv_take back, read_piece): 0.9.2 - a conversation taken back got no prompt point, so its next turn read the whole conversation again (DeepSeek: or continued on its decoded answer); and the drafter's rings were seeded from the whole prompt's window, so a turn gone back to the mark with a short tail drafted from rings with no rows for it.
- tools/serve/conv.c (conv_restart): 0.16.0 - a restart resets the sequence in its own memory; destroyed and made again it could be refused the memory it had just given back.
- tools/serve/round.c, single.c (the context's last position, the answer's last token): 0.9.2 - the last position's pick was dropped, a drafted answer a token short of the plain one. 0.11.2 - a drafting lane's last token was verified and its rollback past a block's close refused, the turn failed. 0.11.2 - a slot's load short of memory part way left state and held ids apart, the next turn read at the wrong position.
- tools/bench/bench_common.h: 0.7.1 - copies of the shared bench code had drifted; kld.hip and q4x_kld.hip took sorted[n / 2] and sorted[floor(0.99 n)] where numpy interpolates (bench_quantile now numpy's linear).
- tools/bench/dbench.hip: NPU / NPU_SHARE came in 0.7.0. 0.7.1 - energy.py summed the warm-up into the questions' energy (q4x_bench has no warm-up window); the warm-up prints no window since.
- tools/bench/fp4bench.hip (mv_fp4 on Qwen3.8-27B's NVFP4 shapes): a plain read's ceiling 244 GB/s at low-power. measured, not kept: the blocks split at load (scales apart, the codes' 32-byte runs: two uint4 loads a block) - 224 GB/s against 225 on gate / up, 205-211 against 210-213 on the long rows; x copied to the workgroup's LDS once - 191-217 against 212-225 (its load and sync cost more than the L2 reads they save); many tokens a call with fp4_kernel's bits - 4 tokens 646 us, 16 1,820 against one's 226 (x from L2 once a row a token: 5.7 GB at 16 tokens - a matmul's job).
- tools/bench/hostbw.hip: the experiment of 0.6.10 (DESIGN.md "0.6.10"): host memory kinds for a long step's buffers.
- tools/bench/ixbench.hip: the fp4 score kernel's comparison came in 0.7.3, ops_index_score_dot4 and its one-token tile in 0.7.4. kld.hip: budget auto 0.7.3; NPU in kld/ppl/q4x_bench 0.7.0.
- tools/bench/ink2_run.hip: 0.8.0's first whole-model check of Inkling-2-Small.
- tools/bench/q4x_bench.hip: 0.7.1 - the prompt's time ran on through the step sweep (Q4X_STEP_SWEEP), so its window and rate were off.
- tools/bench/mmsweep.hip (g_passes): ink2 takes 20 passes - a low-power clock swings ±15% a pass.
- tools/bench/q4x_ppl.hip (Q4X_PPL_STREAM): the streamed n-gram table leaves UD-Q4_K_XL's 28.8 GB out of GPU memory. qxbench came in 0.7.3 (its picks' hash 0.7.4); selprobe was made for issue #47's trace.
- tools/requant/requant_ink2_mtp.c: osmos-evo-inkling's drafter at q5_K q5_K is 1.18 GiB against q8_0 q8_0's 1.76, its drafts the same.

### 0.16.1: --fast (iu4, W4A4) simulated on osmos1.7b - not viable (2026-11-24, branch fastsim-spike, local)

**The question.** An opt-in `--fast` prompt path: the prompt matmuls on gfx1151's iu4 matrix cores (100.9-101.2 TOPS
against f16's 48.6-50.1, 0.6.0's microbenchmark), the weights' 4-bit codes as stored, the activations rounded to int4.
Only the linear k-quants hold 4-bit integer codes (Q4_0, Q4_K, Q3_K, Q2_K): osmos1.7b (Q4_0) whole, Hy4's experts
(Q4_K / Q3_K), part of DeepSeek's (Q2_K); Mini (NVFP4 / FP8 / BF16), Qwen and Small (IQ grids and tables) would need
their weights re-quantized. So osmos1.7b first: its weights exactly iu4's.

**The simulation** (kernels/sim_a4.hip, lfm3's mat(); tools/bench/lfm3_a4): each Q4_0 matmul's F32 input rounded as an
iu4 kernel would, then the exact matmul; 8,192 tokens of calib16k in 2,048-token prompt steps, every row against the
exact path in double. The exact path's own noise (every matmul through the matvec's sums instead): KL 0.0001, top-1
another 0.46%.

| rounded | KL mean | KL p99 | top-1 another | dNLL |
| --- | ---: | ---: | ---: | ---: |
| all Q4_0, int4 a 32 | 0.367 | 3.77 | 24.5% | +0.262 |
| all, int4 a 16 | 0.276 | 2.79 | 22.0% | +0.251 |
| all, a 16, the clip of least squared error | 0.328 | 2.79 | 24.4% | +0.322 |
| all, Hadamard (32) then int4 a 32 - exact rotated weights' bound | 0.196 | 2.22 | 17.7% | +0.141 |
| one kind alone (int4 a 16): shortconv out / in, ffn_gate, ffn_up, attention, ffn_down | 0.023-0.077 | 0.30-1.08 | 6.2-11.1% | |

**Not viable.** int4 activations move the top token on ~a quarter of rows; any one kind of matmul alone 6-11% (13-24x
the noise); the rotation (which would itself need re-quantized weights) still 18%. A large MoE tolerates more (0.6.0:
DeepSeek's experts' gate / up at int4, top-1 5.4% against its noise's 2.8%) - still twice the noise, on one tensor kind.
`--fast` on iu4 is not built. iu8 (W4A8) runs at f16's rate here (0.6.0: mmq 0.87x / 0.68x at 64 / 128 tokens).

### 0.16.1: Mini's decode step, counted (2026-11-24, low-power; branch stamps-spike, local)

**How.** rocprofv3's timestamps (and HIP events) read 0 on this box since 2026-11-23's boot - the command processor's
stamps, not the shader's clock, which ticks. So a spike stamped the stream itself: a one-thread kernel writing
wall_clock64 (100 MHz) and a tag after each statement of Mini's step and each part of its MoE (kernels/stamp.hip),
a stamp's own cost (2.6 us, a back-to-back pair) subtracted. A plain decode, 160 steps after a 400-token prompt.

**The step: 41.8 ms; 1,374 launches** (a verify step the same launches; rocprofv3's kernel names, counts intact):

| | ms a step | share | |
| --- | ---: | ---: | --- |
| the dense projections: q, gate, k, v, rel (37.7 MiB a layer, 195 us: 203 GB/s); the output (13.5 MiB, 72 us: 196 GB/s) | 12.9 | 31% | the roofline |
| the experts (mm_group, gate / up / down, 8 of 128: 81 us a launch) | 11.7 | 28% | mmsweep mini's 151-177 GB/s |
| the head | 3.8 | 9% | |
| the attention, the controls | 4.5 | 11% | |
| ~600 small kernels at 10-16 us each (a bare launch 2.6) | 8.8 | 21% | their own latency |

The small ones: the MoE's preparation (the router's scores, the experts' tiles, their scales, the rows to f16: 4
launches a layer, ~2.3 ms; the router's matvec ~0.6 more), the attention residuals (~1.9; one launch tried slower, in
DESIGN "the attention residual's dots and mix in one launch"), the convs (~1.0), the norms (~0.7), attn_prep and the
swiglu (~1.1). The weights' reads (68%) are at the roofline: on the release weights, decode's reducible work is the
small kernels' latency - at most ~15-20% if every one were a bare launch.

### 0.16.1: Mini's small kernels fused - what pays (2026-11-24, low-power, stamps)

- **kept: the MoE's preparation in one launch** (ink2_moe_prep: the router's picks, the experts' tiles, their scales;
  router.h's token_wave a wave a token, moe_tiles.h's tiles_block). Per layer 12.2 + 13.3 + 11.6 = 37.1 us -> 23.5;
  a decode step 41.75 -> 40.89 ms (-2%); end to end Mini drafted +0.3-0.5% (within speed.sh's spread). The first
  version looped the step's tokens through one block (the three ran a block a token side by side): a verify's ~4
  tokens serial, -0.5% end to end - the wave a token fixed it. Every output the three launches' bits
  (test_ink2_moe_prep_gpu, 90 cases); the full suite and every pack's hashes the same.
- **tried, not kept: the output's conv in the FFN residual's dots** (attn_res_dots_kernel<true>: the partial state's
  blocks each made their token's r). conv_put 10.0 + attn_res 16.7 = 26.7 us a layer -> 32.2: the conv's 2,304
  channels a token spread over nine blocks before, one or two after - those the step's critical path. The same bits
  (test_ink2_res_conv_gpu, 224 cases), reverted (fuse-conv's 6f2ed07, then its revert).
- **the rule**: a fusion pays where its kernels were each a block or a few already (the MoE's preparation: single
  blocks a step); fusing kernels spread over many blocks puts their work in fewer and lengthens the chain (the conv
  here, the attention residual's dots and mix before). The ~10 us small kernels that are many-block (the convs, the
  norms, the swiglu, attn_prep) are not fusion's; their latency is their own.

### 0.16.1: a stream of Mini's own - measured slower, undone (2026-11-24, low-power)

Mini's step moved to a blocking stream of its own (f010b0c: graphs' groundwork, a captured stream), its drafter's,
its tails' and its uploads' launches left on the default stream - ordered, so the same bits. Against v0.16.0 (Mini
drafted, alternated, three rounds): code 45.1-45.2 -> 42.2-42.7 tok/s, prose 41.3-41.5 -> 38.7-39.0 (-6.5%); every
A/B after it measured against a base that already held it (01b1dc0's 42.0-42.3), and the stamps' census above on it
too (its step 41.8 ms the stream's). A blocking stream beside the legacy default one: each switch between them an
implicit wait, a drafted round several. With graphs dropped it had no use: undone (Ink2Forward's st left NULL, the
default stream; the launches' stream argument kept). Lesson: an A/B's base is the last release, not the last commit.

### 0.17.0: every pack's ceilings, measured against (2026-11-24, performance)

**The goal** (the operator's): 90% of each pack's practical ceiling, decode and prefill. Practical: each piece at its
kernel's best measured standalone rate - dense reads ~200 GB/s, routed experts ~170, the head ~190 (mmsweep), prompt
matmuls ~29 TFLOP/s (the dense mm, 0.5.4); hardware: a token's bytes at the ~240 GB/s streaming read. A token's
bytes and FLOPs from the GGUFs (~/bench/roof170/roofline.py): dense whole, a routed expert tensor its used / count
share, the embedding and per-layer tables (per_layer_token_embd, Engram) a row, the head whole, the drafter apart; a
looped model's layers their passes (Mini: 48 blocks of 24 layers, each twice).

| pack | decode B / token | hw | practical | 90% | plain now | of practical | prefill FLOP / token | practical | 90% | now | of practical |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| inkling-2-mini | 5.60 GB | 42.8 | 33.4 | 30.0 | 28.8 | 86% | 9.8 G | 2,970 | 2,670 | 1,153 | 39% |
| osmos1.7b | 0.83 GB | 290 | 242 | 218 | 126.3 | 52% | 2.9 G | 9,890 | 8,900 | 5,199 | 53% |
| qwen38-ud-iq3_xxs | 4.98 GB | 48.2 | 38.6 | 34.7 | 28.9 | 75% | 13.3 G | 2,170 | 1,960 | 955 | 44% |
| hy4-flash | 10.3 GB | 23.2 | 18.5 | 16.6 | 17.4 | 94% | 22.8 G | 1,270 | 1,150 | 409 | 32% |
| osmos-evo-inkling (streams) | 7.45 GB | 32.2 | 24.8 | 22.4 | 12.9 | 52% | 35.9 G | 810 | 730 | 359 | 44% |
| osmos-evo (streams) | 8.05 GB | 29.8 | 23.6 | 21.3 | 19.1 | 81% | 31.6 G | 920 | 830 | 391 | 43% |

(plain decode the README's 0.15.0; prefill a ~3K prompt, 0.16.0's pass; a streaming pack's decode ceiling as if every
expert resident.) **Prefill is every pack's gap** - 32-53% of practical, alike: shared causes, the shared core's.
Decode: Hy4 past the goal, Mini and DeepSeek near it, Qwen's 75% a gap; Small's mostly its SSD; osmos1.7b's bytes
(~4 ms a token) under its fixed per-step costs - its target the launches' floor, to be measured.

### 0.17.0: Mini's prompt attention - what limits it (2026-11-24, low-power)

ink2_fa at 2,968 tokens, 24 heads (a wall-clock ink2_fabench: the GPU's timestamps read 0 on this box): a full layer
25-35 ms (54 GFLOP: ~1.8 TFLOP/s), a sliding one 11.1-11.5 (31 GFLOP: ~2.8) - ~6-10% of the matrix cores' ~29.
- **the counters**: 91% of its wave cycles waiting (SQ_WAIT_ANY / SQ_WAVE_CYCLES); ~1,160 VALU instructions a
  16-key tile a wave against its 16 WMMAs; the prompt kernel (fa_kernel<3, 8, ...>) 240 VGPRs, 196 bytes a lane
  spilled to scratch, 768 threads - one block a WGP, latency-bound.
- **the relative bias** (16 gathered rel_proj loads and FMAs a score, extent 1,024: nearly every score): off
  (extent 1) a full layer -20%, a sliding one -25%.
- **tried, not kept: the bias's table slice in LDS** (staged with K / V, the same values and FMA order - every output
  byte the same, 40 cases): slower, sliding 11.1-11.5 -> 12.4-12.6 ms - its registers spilled 196 -> 284 bytes a lane
  (rel_proj's 64 KB is in cache: the gathers were not the cost, their VALU and registers are).
- so the limit is registers: any state added spills. Next: the kernel's register pressure (the bias loop's unroll,
  the causal cut's copies, Q / O's 128 VGPRs), measured by spills and occupancy before speed.
- **kept: 64 keys a stage** (a9234b8; the prompt kernel's K / V^T for four 16-key tiles behind one pair of barriers,
  each tile's work as before and in the same order): a sliding layer 11.1-11.8 -> 8.5-9.4 ms, Mini's ~3K prompt
  1,010 -> 1,060-1,065 tok/s end to end against v0.16.0 (low-power, three rounds, the same hashes). Spill up 196 ->
  ~240 bytes a lane (the prefetch four times as deep); moving the prefetch's issue later changed nothing (the stage's
  tile loop not unrolled: the registers held throughout).
- **measured, not built: half of Q in registers** (a resource experiment, its arithmetic wrong on purpose): spill
  ~240 -> 100-112 bytes, a sliding layer 9.0 -> 7.0-7.5 ms - an upper bound: the real one reloads Q's other half each
  tile from L2 (~49 KB a block's Q), with no registers to prefetch it into. Estimated ~-10% of attention.
- **the performance census** (2,968 tokens, 2.16 s a step): attention 346 ms at ~17% of the matrix cores' rate, the
  rest of the step's matmuls 70-86% of theirs. The kernel's shape (16 queries and a head a wave, K / V decoded a block,
  the softmax and bias a 16-key tile) is the cap: the shared attention core (0.17.0's) is a design for this GPU from
  the start, to the unit contract (256-key units, the decode's order: prompt == decode, deterministic).
- **the register audit by ablation** (throwaway compiles, the compiler's spill report): without the causal cut (a
  diagonal tile's per-row masked P V WMMAs) 248 -> 120 bytes a lane; without the bias 248 -> 168; without the unit
  fold 0 - but that removal left O never read in the prompt's kernel (its only reader the fold), so the P V itself was
  deleted: not a measurement. Tried, not kept: the fold out of the tile loop (units an outer loop, the same order:
  no change), the plain and diagonal P V as two branches (248 -> 232: the compiler sizes for the kernel's worst
  point). Next: the diagonal tiles as their own pass (the attention core's skeleton, docs/attention-core.md B) -
  the main kernel without the cut's code, the rows' (m, l, o) handed on in F32, the same order.
- **tried, not kept: the diagonal tiles as their own pass** (fa_kernel's kFaMain / kFaEdge: the keys below a block's
  first query's tile without the causal cut's code, the rows' state - m, l, the fold's gm, gl, o - handed on in F32,
  the rest from it; branch fa-split). Every output byte the one pass's (40 cases); the main pass's spill 248 -> 104-
  116 bytes a lane. Mini's ~3K prompt in the engine 1,056-1,060 tok/s against rel-170's 1,064-1,067 (v0.16.0
  1,010-1,013; the same hashes) - no faster: with RT 4's (fewer spills, no faster) the spills are not the limit.
- **what limits it, then**: under the unit contract (16-key tiles, a wave's rows' B fragments from LDS) each of a
  block's 24 waves reads K's and V^T's fragments for every tile - ~17 KB a wave a tile, LDS traffic of the order of
  the WMMAs' time - and the tile's softmax and latency besides (91% waiting). Reusing a fragment over more rows a wave
  needs registers there aren't. Phase A ends here: 64-key stages kept, Mini's prompt +5.6% (docs/attention-core.md).

### 0.17.1: osmos1.7b v-r15 on BF16 - its shapes swept (2026-11-24, low-power, wall clock)

v-r15 ships BF16 only (trained against a Q4_0 KV cache; the engine's Q8_0 cache matches f16 on it, the card says). Loaded
as 0.17.0 found it, a ~3K prompt read at 1,205 tok/s and decode at 48.9 - against v-r10's Q4_0 3,800 and 125.

- **The prompt was on the matvec.** mm takes BF16 by name (mm.hip: not in mm_known's table; ink2 opts in for Mini's
  dense), and lfm3 never had: every BF16 matrix of a read went to mv_strided. lfm3_mm_takes opts in where the
  model's matrices are BF16: 1,205 -> 2,734 tok/s. KL against the matvec run (scratch lfm3_kld: 8,192 tokens a text,
  steps of 2,048, every row): wiki 0.000021, code 0.000039, top-1 99.7-99.8%, perplexity the same to four decimals.
- **The gemm was the wrong kernel for its rows.** A 2,048-token step's BF16 matrices (osmos1.7b's: 2,048 columns
  but the FFN's down, 7,680):

  | path | a step's matrices |
  | --- | ---: |
  | gemm 128 x 8 x 8, its plan 2,4,2,4 (BF16's, Mini's) | 393 ms |
  | the same, plan 4,2,1,8 (the same bits) | 365 |
  | gemm 128 x 1 x 8 (no K split) | 331 |
  | tile 128 x 8 x 8, CT 8 (the same bits as the gemm) | 304 |
  | **tile 128 x 4 x 8, CT 8** | **269** |
  | Q4_0's tile, the same shapes | 190 |

  The 2,048-column matrices ran 12 TFLOP/s on the gemm against Q4_0's 32 on the tile; long-K ones (k / v, the
  down) were near 30 either way. Not the K split (W 1 barely helped): the gemm reads a block's x again for every 64
  rows. 128 x 4 x 8 on the tile for BF16's 2,048 and 7,680 columns alone (bf16_four: Mini's BF16 has neither) -
  a ~3K prompt 2,734 -> 3,316. KL against the matvec run: wiki 0.000021, code 0.000041. What is left against Q4_0
  is the tile reading a block's rows again every 128 tokens: BF16's are 3.5x Q4_0's bytes.
- **Decode: the matvec's short rows.** A token's BF16 matrices (decode's joint launches: q / k / v / gate 3,088 rows,
  gate + up 15,360) by rows a wave (R) and chunks in flight (U) - neither changes a bit:

  | | R 1 U 4 (BF16's) | R 1 U 8 | R 2 U 4 | R 4 U 1 |
  | --- | ---: | ---: | ---: | ---: |
  | q / k / v / gate, 3,088 x 2,048 | 127 GB/s | 148 | 91 | 70 |
  | out, 2,048 x 2,048 | 98 | 129 | 87 | 67 |
  | gate + up, 15,360 x 2,048 | 194 | 206 | 158 | 101 |
  | down, 2,048 x 7,680 | 226 | 224 | 223 | 223 |
  | a token's matrices | 16.30 ms | 15.01 | 19.60 | 28.02 |

  U 8 at 2,048 columns alone: decode 49.3 -> 53.0 tok/s, its answers the same hashes. Mini's 2,304-column rows gain
  with U 8 too (199 -> 223 GB/s; its 3,072 lose a little): not taken in a one-pack patch - 0.18.0's. A short row
  stays ~130 GB/s whatever R and U: a wave one row, 8 chunks a lane - several short rows a wave (a kernel change)
  is what would close it.

Mini through all of it: its three hashes the same, mm / mv / ink2 GPU tests pass.

**Then Q8_0, the pack.** v-r15's Q8_0 file (the same release, 1.85 GB; its tied embedding Q8_0, which lfm3 now takes:
its own table the head) against the BF16 file, low-power, the pack's osmos.json each:

| | Q8_0 | BF16 |
| --- | ---: | ---: |
| a ~3K prompt (osmos-api) | 4,022-4,430 | 3,327-3,337 |
| decode, code / prose (osmos-api) | 90.4-90.9 / 91.1-91.3 | 53.0 / 52.9-53.0 |
| lfm3_run: prompt 2K / 16K, decode | 5,919 / 5,609, 100.8 | 4,666 / 4,578, 56.6 |
| KL against BF16's matvec run (wiki / code) | 0.00038 / 0.00039 | 0.00002 / 0.00004 |
| top-1, perplexity (wiki / code) | 99.0 / 99.2%, 14.081 / 5.142 | 99.8%, 14.081 / 5.143 |
| the stuck session's replay (10 runs) | no loop | no loop |

Q8_0's block (a scale, 32 bytes) is mm's most tuned dense type, and half BF16's bytes for the tile's re-reads; the
Q4_0 it replaces rode IQ4_NL's shapes unmeasured.

**LSA's cost at a short context.** The server against lfm3_run's 100.8 (no LSA there): the pack with its maps
decoded 91 tok/s, without them 96.7 - every decode step took LSA's read (its index, its buckets' read, the list
attention) however few its tokens. A decode step below sparse_from now reads dense, as a prompt's rows there do: 96.2
(the same answers). At a 3K prompt LSA still costs ~11% of the wall (4,000 against 4,493 tok/s) though only 8 ms of
GPU work (409.6 against 401.4 ms, the keys' index): the GPU waits while the CPU buckets each closed block (Ward, 5
blocks x 6 layers a 3K prompt). Batching a layer's blocks into one copy and one wait (the same buckets: lfm3_lsa_check's
KL, top-1 and NLL to every digit) did not move the 3K prompt - the bucketing itself is the time. Deferring it to the
first read that needs one changes what a saved state's `closed` means (its buckets saved, the rollback rule, the
loader's check); bucketing on the GPU, or on a thread beside it, is 0.18.0's.

### 0.18.0: the routed experts' int8 decode, every family's (2026-11-25, low-power)

The lane's int8 inputs (DeepSeek's since 0.6: each 32-value block of x rounded to int8, a weight's codes against them
by v_dot4, then the scales in F32) now take every QTYPE_MV_TOK type but MXFP8 - 19, the table's QTYPE_Q8 rows;
q8_takes reads them; test_q8_types_gpu holds each to exact arithmetic on its F32 decoder - and one driver runs them
for any family (q8_experts: x rounded, gate + up + the activation fused, h rounded, down; by the host's count runs,
DeepSeek's, or exact for a table in any order). route_tok (Hy4's router, moved) builds a resident family's tables
on the GPU; a streamed one's are the host's (the membrane's addresses).

- **At a decode only** (a step of at most MV_MAX_TOKENS, 8: every drafter's verify fits, so drafted == plain). A
  prompt keeps its own path (the matrix cores, f16): Qwen's and Inkling's prompt == decode now holds on that path
  alone (their tests: under OSMOS_Q8=0; on int8, a decode's bits deterministic and resident == streamed). A batch
  of sequences past 8 tokens takes the prompt's path, as Hy4's and DeepSeek's always did.
- **Measured** (drafted, 256 tokens, low-power; KL: ekld, 4,096 wiki tokens in steps of 4, int8 against f16):

  | pack | int8 | drafted code / prose | KL mean, top-1 | |
  |---|---|---|---|---|
  | Small (IQ1_S / IQ2 / IQ3) | on | 12.9 -> 17.0, 13.0 -> 16.4 | 0.0072, 96.9% | NLL 1.10845 -> 1.10839 |
  | Hy4 (Q3_K) | on | 22.0 -> 26.2, 19.4 -> 23.9 | 0.123, 89.1% | the read path's own: 0.118, 90.5% |
  | Qwen (IQ2_S / IQ3 / IQ4_NL) | on | 48.2 -> 49.3, 41.7 -> 39.7 | 0.0093, 98.0% | plain +5.6%; resident == streamed bits |
  | Mini (NVFP4 / MXFP8) | **off** ("int8": false) | 45.2 -> 41.5, 41.4 -> 40.5 | 0.0017, 97.9% | its verify bandwidth-bound |
  | DeepSeek | on (unchanged) | the same bits | | moved onto the driver |

- **Mini**: its experts touch ~7 distinct experts a verify token (49 of 56 picks at 7 tokens): a bandwidth contest,
  and NVFP4 decodes cheaply - f16 mm_group streams ~200 GB/s. Two fixes for every family's verify: a 4-bit table's
  codes looked up in registers (v_perm_b32), not one global load a code (32 a block: NVFP4 / MXFP4 / IQ4_NL / IQ4_XS);
  exact as two launches (count 1, then 2 or more at the table's most), not one a count - each a grid the others'
  leave empty. Mini's 7-token layer 1242 -> 1113 us (f16 1088); 1 token 136 -> 130 (f16 186). The same bits.
- **Not kept: int8 on the prompt's matrix cores** (branch q8mm-park, 63acca8): a bit-exact matmul (each token's sums
  the matvec's: block_sum split into exact integers + combine, the lanes' order folded pairwise in bit-reversed
  order; 135 byte checks, a lane-order mutation fails all) ran 4-6 TFLOP/s flat against mm_group's 6.5-24.8 (0.19-
  0.74x): a 16-token tile re-decodes its weights, and the exact epilogue (a scalar combine and fmaf a 32-value block)
  costs about the WMMA's own work - parity its ceiling.
- **Switches:** OSMOS_Q8=0 the engine-wide (read every step); a pack's "int8": false (osmos-serve --no-int8,
  OsmosOptions' no_int8) where it measured slower. With DeepSeek's CPU half, its experts' types both sides'
  (lane_q8_types: QTYPE_CPU_Q8).

### 0.18.0: DeepSeek's decode, counted - bandwidth, not a defect (2026-11-25, low-power, osmos-evo)

DS4_PROFILE (each part synchronized: shares, not speed) over 256 plain tokens after a 27-token prompt: 62.6 ms a step
(17.9 tok/s unprofiled) - the experts 30.4 ms (streamed: ~2,000 cold picks), attention 24.1, the rest 8.1. Attention
does not follow the context it is built for (MAX_CTX 4,096 / 65,536 / 262,144: 23.6 / 24.6 / 24.9 ms) and is 3 of
its kernels a layer (scores, softmax, values); the time is its weights: 90 MB a layer (q_b, output_b 28.8 each,
output_a 23.1 - Q5_K), 3.6 GB a token across 40 layers, ~18 ms at the box's ~200 GB/s - ~75% of it. Every dense weight
5.67 GB a token. Drafted (29.7 tok/s; 195 of 289 accepted, ~4 tokens a round): a verify 127 ms, the experts 84 of it.
Not pursued in 0.18.0: lower-bit dense weights (a pack's choice, with its KL), the 1-token dense matmuls' last quarter
of bandwidth (mm::kernel at a decode, 5 a layer: the 0.18.1 matvec work).

### 0.18.0: Mini's drafts a round capped - not kept (2026-11-25, low-power)

The first N drafts past the floors kept (a serve-level cap, 3 / 4 / 5 / none - its drafter's 7), drafted code and
prose, two passes reversed: uncapped 45.3 / 41.6 tok/s, 5 44.5 / 41.8, 4 44.3 / 41.1, 3 42.5 / 39.8 (each pass within
0.2). Its experts' verify near-linear in tokens (180 / 165 / 155 us a token at 1 / 4 / 7), yet a round's own costs -
its drafter's pass, attention, the dense weights - are its deep drafts' worth. int8 at 4: 42.2 / 42.8 (its answers'
own acceptance: code harder, prose easier). Mini keeps its block, f16; the cap not shipped.

### 0.18.0: Small's verify trimmed - neither kept (2026-11-25, low-power)

osmos-evo-inkling drafted barely past plain (16.4 / 15.9 tok/s, performance; 0.17.0: 14.5 / 12.6): its step ~80% the
routed experts, each token's its own (a 1-token step 65 ms, then +21 / +29 / +27 ms a token; ~63% of 541 drafts
accepted, 2.4 tokens a round). Its drafts capped (2 / 3 / 4) or their confidence product's floor raised (0.3 / 0.5 /
0.7) against today's (0.1, its drafter's block), two passes reversed: today 16.3 / 15.7, the best of the rest floor
0.3's 16.3 / 15.6 - every cap slower (2: 14.9 / 15.6). The same answers throughout. Neither shipped.

### 0.18.0: Inkling's verify, f16 against int8 - the drafter not the limit (2026-11-25, low-power, profiled)

A step's cost by its tokens (ink2's profile): Mini 36.8 ms at 1, +5-6 ms a token after (67 at 8: ~15% of a step a
token - its shared attention and BF16 dense the step's); Small 75 at 1, +22-30 a token (~35-40%: its routed experts
~80% of a step, each token's its own, the SSD's cold ones among them). Their drafters alike: ~61% / ~63% of drafts
accepted, a draft 22% / 17% of a step. int8 against f16 on Small: faster at every size (1: 75 / 90 ms, 4: 157 / 202,
8: 287 / 309) - drafted 17.1 / 16.7 against 13.8 / 13.9 tok/s. Small's drafting is its experts' (0.18.1: the
membrane's resident set, its reads under the compute). The matvec's exact mode as one launch, each matrix its own
count: Mini's layer 1,107 -> 1,090 us at 7 tokens, 681 -> 699 at 4 (f16 1,091 / 663) - not kept.

### 0.18.1: LSA's closed blocks bucketed beside the GPU (2026-11-26, low-power)

osmos1.7b's ~3K prompt waited on the host's Ward bucketing of each closed 512-key block (2.27 ms a block, ~30 a
prompt). Ward's dots and merge costs made once, a merged pool's again after its round, four dots in flight: 0.56 ms
a block, the same buckets byte for byte (2,001 blocks against 0.17.1's) - 4,034 -> 4,177 tok/s (+3.5%). Then a step
that reads none of the blocks it closes (every read below sparse_from: LSA_READ_MAX 4,612 keys) queues their
bucketing on a thread (osmos/gpu/lsa_close.h), joined before the next step, a save, a load, a reset or a
destruction: 3,992 -> 4,378 (+9.7%; the closing skipped altogether 4,389). Steps past sparse_from still close in
line (Ward over blocks in parallel: later).

### 0.18.1: the router's tables by count - real verifies share their experts (2026-11-26, low-power)

Recorded verifies (OSMOS_ROUTE_DUMP, a session's and the speed harness's steps): at 6 tokens ~0.63 of n x k picks
distinct, 57-63% of picks in an expert another token of the step also picked. exact's two launches (count 1, then
every other entry at the step's width) summed a shared expert at the full width: q8_verify_bench on the recorded
picks, Hy4 4 / 5 / 6 tokens 7-11% of the layer. route_tok's tables by count, the most first, and q8_experts'
by_count (a launch each of counts 1, 2, 3-4, 5-8 at its most over the first n / (its least) entries): Hy4 -5 / -11 /
-9% at 4 / 5 / 6, Qwen -4 / -2% at 5 / 6, Small resident -18 / -19% at 7 / 8, +2-3% at 3-4. Served, the speed
harness's verifies mostly 1-3 tokens: Hy4 +0.5%, Qwen +1%, Small (its host tables by count, h_cnt) +3%.

### 0.18.1: Small's decode, where its step went - the membrane's misses waited on (2026-11-26, low-power, profiled)

osmos-evo-inkling drafted (238 steps, ~3.3 tokens a step), ink2's profile: inputs 16.0 ms a step, attention 3.9, mid
6.3, the MoE 108.6 - of it the membrane's waits 30.6 (22%), the router 2.8, the experts' kernels and their tables
71.9 - the head 3.1. ~21 picks a step not in memory (~8 MB, ~1.45 ms each read), ~2.4% of its distinct picks; the
GPU idle while a layer waited. The experts' slots (mapped host memory registered with HIP) read as fast as
hipMalloc's (q8_verify_bench HOST=1: 149-169 GB/s either way). The int8 path sent its tables in the prompt-sized
layout every layer (~1.8 MB, ~85 MB a step). Shipped (moe_q8): the experts in memory launched first, the cold ones
after their reads; the tables compact - drafted 16.3 / 15.8 -> 20.3 / 18.8 tok/s, the compact tables alone 16.7 /
16.5. The inputs (q / gate / k / v / rel / sink, 2.33 GB a step: ~11.6 ms at ~200 GB/s) leave ~4 ms over their floor
(the residual's mix, the norms, the prep kernels, launch gaps) - mid (6.3 ms for 1.27 GB) and the head at theirs.

### 0.18.1: Qwen's DFlash2 drafter against its MTP head - MTP kept (2026-11-26, low-power)

incoai/Qwen3.8-Flash-Next-DFlash2 (Q8_0; 0.5.12's q4x_dflash), served drafted code / prose against the pack's MTP
head, a confidence product's floor of 0.1 (today's) to 0.7 (another engine's cut for its greedy requests): MTP 50.1 /
42.0; DFlash2 0.1 47.6 / 39.5, 0.3 46.9 / 38.0, 0.5 44.4 / 35.3, 0.7 41.8 / 32.7 - the same answers throughout.
Another engine's ~2x drafted Qwen is its decode copies (requantized weights: perplexity +1.3%; its exact weights
30.5 plain / 44.9 MTP) and this drafter at its cut - neither osmos's (bits). Qwen stays on MTP.

### 0.18.1: DeepSeek's DFly2-B6 drafter - not built this release (2026-11-26)

AngelSlim/DS-V4.1-Flash-DFly2-B6 (AngelSpec's DSpark model without its Markov head: 3 MoE layers of 128 FP4
experts, each attending the target's layer 28 / 32 / 36 latent at its indexer's top-512 plus a 128-token window,
the target's last hidden fused into the anchor slot, a hidden correction with its own block attention). Its card:
4.12 / 3.88 tokens a round (T 0 / 1) against a DSpark of its recipe's 3.81 / 3.51, agentic 4.06 / 3.75 against
3.35 / 3.08. Its embedded target config is 1017's but for the DSpark keys. 8.85 GB as released (experts 7.22 GB
MXFP4) against the pack's DSpark 4.68 GB (IQ2_XS experts): ~4 GB of the target's resident set, or its experts
requantized. A new drafter family; left for a later release.

### 0.18.2: a start's wait - whole builds, again and again (2026-11-27, low-power)

A rig row's first token after a start waited on `--budget auto` (fit_sized): built at 0 (the dense weights alone),
then toward 1 GiB of room past the experts, each build a whole engine - its dense weights uploaded and every resident
expert read from the SSD (Hy4: 11.5 s the dense build, ~23 s each whole one). Hy4, Qwen and Mini hold every expert
with room to spare, yet took the same build (86.45 / 89.32 / 21.32 GiB) four or five more times; DeepSeek and Small
stepped toward a 0.25 GiB window the room's measure wobbled across (MemAvailable's ~0.1-0.3 GiB between builds):
0.18.1 ready in Hy4 127.8 s (6 builds), Qwen 108.3 (6), Small 43-102 (3-6), DeepSeek evo 44.4 (6), Mini 22.6 (6).
A build that took less than it was given and left the headroom now ends the sizing (every expert resident: nothing
more to take), and the window is 512 MiB (FIT_SLACK; at most 0.25 GiB more of experts left out): Hy4 36.1 s, Qwen
23.2, Mini 6.6, Small 39-40 (3 builds), DeepSeek evo 14-22 - the same budgets.

### 0.18.2: the last start's budget first - a warm start one build (2026-11-27, low-power)

The same build on the same machine sizes to the same budget every start. osmos-serve keeps what a sizing learned
beside the model (`.osmos-fit-<hash>`: the hash of the version, the model file's size and time, and every flag - any
of them changed, another file): the room before any build (osmos_machine_room), the dense build's, the budget kept (a
capped build's: what it was given) and the room it left. The next start builds that budget alone, moved by its own
room before a build against the hint's - down by all of a room that shrank, up by a grown one over FIT_FIRST_COST, so
either way short of the memory - and aimed mid-window by the room the hint's build left; kept when it lands in the
window or capped, else one step from it, else sized from cold (the dense build first). A cost measured between the
hint's close builds was the wobble's (2.4 on a 0.13 GiB step: a step from it overshot in test_fit), so the hint keeps
none. Ready, warm: Hy4 23.8 s, Qwen 15.3, Small 19.7-20.5, DeepSeek evo 6.0-6.4, Mini 4.4. `--no-fit-hint` sizes
from cold.

### 0.18.2: a load's conversions over threads - Hy4's 9 s before its experts (2026-11-27, low-power)

Hy4's warm build: its dense upload 0.96 s (7.3 GB), its experts 12.4 s (66 GB: ~5.3 GB/s, the SSD's with the
membrane's 12 readers - one direct reader 3.0 GB/s), and 9.35 s between: the head's Q8_0 copy 2.6 (BF16 -> F32 -> Q8_0
on one thread) and DFly2's load 6.45 (1.7 GB of BF16, each matrix the same). tensor_f32's conversion and Hy4's Q8_0
rows now run over 16 threads (osmos/cpu/par.h: contiguous runs, each row as alone - the serial loop's bytes; the
drafted hashes as 0.18.1's): the head 0.34 s, DFly2 2.1 s, a warm start 16.9 s. What is left is the SSD's (the
experts' reads); serving before every expert is read would be the next step, not this release's.

### 0.19.0: runtime audit — structural debt, correctness, and wasted work (2026-11-27)

A full audit across serving (`tools/api`, `tools/serve`), host memory/loading/text (`src/mem`, `src/cpu`, `src/npu`,
`src/model`, `src/text`), all six model families (`ds4`, `hy4`, `ink2`, `q4x`, `lfm3`, `q35`), and core GPU kernels
(`kernels/`). No model math changed: every kernel and family optimization preserves bit-exact results.

- **Structural consolidation.** Speculative cutoff (`draft_accept` in `osmos/run/draft.h`, failing closed on NaN),
  single-sync pinned `OverflowFlag` readback, and compact async pinned routing staging (`MoeStage` in
  `osmos/mem/moe_stage.h`) now live in shared headers instead of per-family copies. Q4x gathers only kept LM-head rows
  into dead `b->ga`; LFM3 defers trailing LSA block closing and honors prompt-mode flags; Q35 gains `LsaCloser`,
  batched closing, dense bypass below `sparse_from`, YaRN validation, and exact `q35_lsa_rollback`.
- **Correctness & fail-closed boundaries.** Fixed `engine_run()` heap overflow, server/API mutex races (`e->dead`,
  `e->in_fd`, `max_ctx`), `SO_RCVTIMEO` `EDOM`, spec-decode +1 over-generation at `max_ctx - 1`, content-hashed slot
  filenames, `membrane_end` leaked holds, `pool.c` pinned scans / stale pass / dead-spare eviction, `gguf_int` and
  `weights.c` bounds, `EINTR`/short-read I/O loops, `npu_xrt.cpp` dmabuf/BO safety, BPE OOM propagation, per-family
  stream/type/rollback checks, NaN-safe ordering in `attn.hip`/`hy4.hip`/`mm_fp4.hip`, `MXFP8` unaligned loads,
  `attn_core` static LDS accounting, `q8.h` `kSelAll` empty-row guard, `round.h` non-finite `ue8m0_code`, wave-shuffle
  `route.hip` scan, and CUDA header compatibility.
- **Wasted work trimmed.**
  - *Kernels:* skip idle waves in `attn_core_heads.h`; skip zero-offset `v_dot4` halves in `q8.h`; gate `select.h`
    `cand[]` gather on `bin_n <= kCandCap`; size sparse MLA `splits` by `sel_cap * pool`; early-exit `hy4` indexer and
    `attn_core_q35.h`; drop 3 barriers in `moe_tiles.h` and a duplicate barrier in `attn_core_draft.h`; bisect `top_k`
    in raw logit space in `ops.hip`.
  - *Serving & engine:* stop draft sampling on first mismatch; stream-local `ops_sample` without
    `hipDeviceSynchronize()`; save host prompt states directly via `oseq_mark_is_state()` without a GPU round-trip;
    read-only `tokenizer_has_special()` fast path in `osmos-api`.
  - *Families & loading:* skip redundant DS4/Hy4/Ink2/Q4x projections, norms, padded drafter rows, and unused buffers
    (including ~560 MB unreachable DFly2 `head8`, duplicate BF16 `output.weight` when Q8_0 head is active, single-layer
    Engram scratch, exact-sized final `resident.c` arena, 1-fd shard uploads, and single-pass `q4x_kv_put(v=NULL)`
    LM-head Q8_0 quantization). `POSIX_FADV_DONTNEED` after `gpu_upload_table()` was tried and dropped: evicting clean
    dense weights from the page cache between `fit_sized()`'s cold builds cost +3 s on Qwen cold TTFT (23.2 -> 20.2 s
    without it). Dropping the cache also exposed that single-shot `experts_fit_now()` left zero slack past
    `FIT_HEADROOM` for `mmap(MAP_POPULATE)` + `hipHostRegister()` page tables (~4.75 MiB/GiB, ~175-224 MiB on 44-47 GiB
    of Qwen host slots); reserving `FIT_SLACK` in `experts_fit_now()` keeps `test_q4x_headroom_gpu` cleanly at 1.29-1.31
    GiB (3/3 passes).
- **Verification & release measurements (performance profile).** 114/114 GPU tests, 102/102 API tests, 80/80 installer
  tests, all host tests, ASan/UBSan/LSan, and TSan pass. All 6 packs' speed-harness answers hash-match 0.18.2 bit for
  bit (drafted == plain); all 9 recorded 122-step agent sessions (1,098/1,098 steps, greedy + sampled) match 0.18.0's
  baselines bit for bit with flat GPU memory. Highlights vs prior README: `osmos-evo-1017` ~3K prompt 377 -> 398 tok/s
  (+5.5%, dense build 28.2 -> 27.0 GiB), `qwen38-ud-iq3_xxs` session 59.5 -> 60.4 tok/s and agents 191.5 -> 187.7 s,
  `hy4-flash` session 33.0 -> 33.5 tok/s and agents 428.3 -> 418.7 s, `osmos-evo-inkling` session 17.7 -> 23.8 tok/s
  (+34.5% over 0.18.0), `osmos1.7b` decode 95.3 -> 96.5 tok/s and agents 92.0 -> 88.6 s (-4.4%), `inkling-2-mini` agents
  204.5 -> 201.4 s.

### 0.20.0: multi-lane throughput — plain batching, batched drafters, and deterministic draft budgeting (2026-11-28)

Scaling `osmos-serve --parallel N` across 1, 2, 4, and 8 concurrent streams on all six model families while keeping
strict bit-for-bit determinism (identical answers across every stream count, drafted == plain, 0 hash diffs against
0.19.0 baselines) and zero S=1 regressions.

- **Plain multi-lane decode.** Unified int8 MoE decode across every family at any batch size (dropping token-count
  switches to f16 that changed bits), pipelined `q8.h` input loads with width-tuned `osmos_waves_per_eu` occupancy
  (Q4x register spills 842 -> 20; wrapped behind `#if defined(__HIP__)` in `kernels/port.h` for CUDA builds), added
  `attn_core_run_many()` across all attention cores (with zero-spill `fa_split_many_kernel` on Ink2) and per-family
  batched multi-run kernels across LFM3/LSA, Q4x (DeltaNet/QSA, `Q4X_SIDE_STEP` 16 -> 64), Hy4 (unified MLA
  split/merge), DS4 (multi-run latent + indexer), and Ink2 (multi-sequence layer loop, batched convs and projections).
- **Measured and reverted.** Two attention experiments regressed and were reverted: raising MLA `WAVES` to 16 for
  `N > 1` in `kernels/attn_core_mla.h` cost +1.2 ms/layer on Hy4 (restoring `if constexpr (N == 1)` recovered 32.58 ->
  31.4 ms); larger tiles / `kManyMax > 16` in `kernels/attn_core_latent.h` regressed DS4 latent attention and were
  reverted to `kManyMax = 16`.
- **Multi-lane drafting & drafter kernels.** Added `oseq_draft_all()` so Ink2, Hy4, and DS4 run one batched pass across
  all active lanes. Upgraded all three drafters to WMMA / grouped kernels while preserving exact draft bits
  (`test_engine_draft_all_gpu`):
  - *Ink2:* `dmat()` switched to `ink2_mm_takes()` (eliminating 7x redundant reads of Mini's 1.2 GB BF16 LM head,
    cutting 8-lane draft pass 43 -> 16.8 ms) plus batched Markov steps (`kernels/ink2_mtp.hip`).
  - *Hy4 DFly2:* Q8_0 layers switched to `mm_tokens` with fused `q_a+kv_a` and `ffn_gate+ffn_up` (8-lane 5 layers
    23.47 -> 18.46 ms, -21.3%; S=1 15.1 -> 14.3 ms).
  - *DS4 DSpark:* Q8_0 dense/LM head on `mm_tokens`, `wo_a` on `mm_x16_attn` + `mm_group` (eliminating 48x weight
    reads), and 128 `IQ2_XS` routed experts on `route_tok` + `q8_experts` (DS4 S=8 2K drafted 50.1 -> 56.9 tok/s,
    +13.6%; S=1 23.2 -> 23.9 tok/s).
- **Deterministic multi-lane draft policy.** Added `osmos_whole()` and `osmos_round_tokens()` (unlocking full verify
  budgets on resident Mini, previously capped at 15 tokens), `draft_rank_alloc()` (cumulative-confidence-ranked token
  allocation across lanes, breadth-first then lane-order tie-break, NaN fail-closed), and `draft_lane_cum_min(lanes,
  whole, base)`. Swept `cum_min` on real A1 prompts (marginal ROI `p* = R * dT` rises with lane count and sharply on
  7 GB/s SSD-streamed MoE where rejected drafts trigger cold reads): S=1 keeps `base` unchanged; `whole` peaks at 0.30
  (Q4x S=8: 0.10 108.9, **0.30 110.8**, 0.50 106.8); `!whole` peaks at 0.55 for 2-3 lanes (DS4 S=2: 0.10 33.9, **0.55
  35.8**, 0.70 35.3) and 0.70 for 4+ lanes (DS4 S=8: plain 52.3, 0.10 48.8, **0.70 56.9**; Small S=4: plain 19.2,
  **0.70 21.8**).
- **Verification (performance profile).** 117/117 GPU tests (including `test_multi_runs_gpu`,
  `test_engine_draft_all_gpu`, `test_engine_ledger_gpu`), 102/102 API tests, 80/80 installer tests, all host tests,
  ASan/UBSan/LSan, TSan, 9/9 `session_bench.py --fast` replays (72/72 steps drafted == plain == 0.18.0 baseline), and
  5/5 full 4×8 `agent_bench.py` runs pass with 0 hash diffs. S=8 `throughput_bench.py` clean decode: `osmos1.7b`
  238.8 -> 343.5 (+43.9%), `inkling-2-mini` drafted 44.6 -> 57.0 (+28.0%), `hy4-flash` drafted 29.4 -> 35.1 (+19.5%),
  `qwen38-ud-iq3_xxs` drafted 64.7 -> 70.6 (+9.2%), `osmos-evo-1017` drafted 32.1 -> 34.6 (+8.0%, S=2 +12.7%),
  `osmos-evo-inkling` S=4 plain 15.1 -> 16.6 (+10.2%, S=2 drafted +5.5%). 4×8 agents wall: `osmos1.7b` 88.6 -> 78.2 s,
  `inkling-2-mini` 201.4 -> 162.2 s (-19.5%), `qwen38-ud-iq3_xxs` 187.7 -> 178.0 s, `hy4-flash` 418.7 -> 383.1 s
  (-8.5%), `osmos-evo-1017` 433.7 s (109.2 GiB).

### 0.20.1: liberated Inkling-2-Mini packs & upstream `inkling2_loop` dialect (2026-11-29)

Added two packs for `mrsirg97-rgb/inkling-2-mini-liberated-s3bo2a10` (`inkling-2-mini-liberated` native NVFP4/MXFP8
and `inkling-2-mini-liberated-s` Q2_0-hybrid), both at 1M context with `--kv-q8`, `temperature: 1.0`, `int8: false`,
and the untouched base `ink2-mini-mtp-q8.gguf` DSpark drafter.

- **Upstream `inkling2_loop` GGUF dialect & `attn_rel_bias.weight` transpose fix.** `inkling-2-mini-liberated-s3bo2a10-Q2_0-hybrid.gguf`
  uses upstream llama.cpp's merged `inkling2_loop` architecture (`block_count = 24` physical layers rather than 48 cache
  slots, `loop.{count,start,end,gate_rank,varying}`, per-layer `blk.L.loop_msg_query.weight [2304, 4]` in `[q, k, v, ffn]`
  order, and `loop_{q,k,v,ffn}_ctrl_{down,gain,forget}.weight`). Comparing every tensor against the reference Inkling-2-Mini
  GGUF verified `maxdiff = 0` on convs (with full-layer `up_conv_static` reverse+transpose), clips, loop controllers,
  split-half fused `ffn_gate_up_exps.weight`, and `attn_rel_bias.weight.T` — exposing a latent missing transpose in
  `hip_ink2_resident.c` (`up_rel_proj()` now transposes `[extent, d_rel]` -> `[d_rel, extent]` for both `INK2_KEYS_UPSTREAM`
  and `INK2_KEYS_UPSTREAM_LOOP`).
- **Measured `gpu_gib` and resident footprints (`--kv-q8 --no-int8`, 1M context, DSpark drafter):**
  - `inkling-2-mini-liberated`: smallest build **8.63 GiB** (`gpu_gib: 10`), full resident **20.46 GiB** (identical to `inkling-2-mini`).
  - `inkling-2-mini-liberated-s`: smallest build **5.99 GiB** (`gpu_gib: 7`), full resident **14.10 GiB** (-6.36 GiB vs full Mini).
- **Measured `int8` A/B on `inkling-2-mini-liberated-s` (`Q2_0-hybrid.gguf`, `performance` profile):**
  - `decode_bench.py` (2K prompt, 128 decode, S=1/4/8): `int8: true` plain 36.0 / 66.1 / 91.3, drafted 44.5 / 77.2 / 105.6 tok/s
    (67–73% acc); `int8: false` plain 35.4 / 63.7 / 84.1, drafted 41.0 / 74.1 / 96.4 tok/s (70–77% acc). Both 0 hash diffs.
  - `throughput_bench.py` (4 multi-conv turns of 2K–4K, answers up to 384, drafted): `int8: false` won clean decode at S=1
    (**46.5** vs 45.9 tok/s) and S=4 (**57.0** vs 54.3 tok/s), higher MTP acceptance (58%/65% vs 56%/62%), and cut in-place
    first-token p50 **2.62 -> 2.14 s** (S=1) and **3.05 -> 2.88 s** (S=4) by eliminating `reads apart` answer re-reads.
  - `agent_bench.py --fast --plain` (4×3): `int8: false` **11.7 s** vs `int8: true` 13.1 s (-10.7%), 12/12 turns drafted == plain.
  - Shipped `"int8": false` on both packs.
- **Measured `inkling-2-mini-liberated` (`performance` profile):** `decode_bench.py` 2K plain **28.7 / 64.7 / 85.8 tok/s**
  (2.99x), drafted **33.7 / 80.0 / 102.9 tok/s** (3.05x, 66–81% acc, 0 hash diffs); `agent_bench.py --fast --plain` 13.3 s
  wall, 12/12 turns drafted == plain bit-for-bit.

### 0.21.0: bit-exact single-stream speedups & XDNA 2 NPU redesign (2026-11-29)

Two pillars: (1) single-stream (`S=1`) prefill and decode optimizations across all six shipped packs with **100%
bit-exact answers** (`diff: ok` vs `0.20.1` baselines), and (2) a full AMD XDNA 2 NPU redesign delivering strict
split/batch/repeat determinism, 2 MiB THP backing, 1.9–3.3x faster Qwen IRON kernels, a 0-ULP bit-exact GPU<->NPU
`Q8_0` hardware proof + roofline characterization, and dense `Q8_0 -> BFP16` prompt offload on `osmos1.7b`.

#### Part 1: Single-stream (`S=1`) bit-exact optimization
Measured on `session_bench.py --fast` (8-step recorded rig session in each pack's shipped mode, `performance` profile;
`0.20.1` baseline -> `0.21.0`, every pack 8/8 `diff: ok` bit-for-bit):

| Pack (shipped mode) | Step-0 prompt tok/s | Median decode tok/s | Aggregate decode tok/s | Wall time |
| --- | ---: | ---: | ---: | ---: |
| `osmos1.7b` (sampled) | 5,368.0 -> **5,648.7 (+5.2%)** | 77.08 -> **92.32 (+19.8%)** | 77.73 -> **93.17 (+19.9%)** | 11.3 -> **10.0 s (-11.4%)** |
| `inkling-2-mini` (drafted, sampled) | 1,290.9 -> **1,393.2 (+7.9%)** | 79.09 -> **81.64 (+3.2%)** | 48.62 -> **50.26 (+3.4%)** | 29.7 -> **28.3 s (-4.5%)** |
| `qwen38-ud-iq3_xxs` (drafted, greedy) | 868.4 -> **913.9 (+5.2%)** | 67.59 -> **68.79 (+1.8%)** | 64.58 -> **66.28 (+2.6%)** | 28.0 -> **27.3 s (-2.5%)** |
| `hy4-flash` (drafted, greedy) | 498.4 -> **554.2 (+11.2%)** | 35.08 -> **35.73 (+1.9%)** | 30.17 -> **30.94 (+2.6%)** | 46.1 -> **41.8 s (-9.4%)** |
| `osmos-evo-1017` (drafted, sampled) | 205.1 -> **240.7 (+17.4%)** | 41.05 -> **41.72 (+1.6%)** | 30.04 -> **30.79 (+2.5%)** | 77.2 -> **72.0 s (-6.8%)** |
| `osmos-evo-inkling` (drafted, sampled) | 344.1 -> **377.6 (+9.7%)** | 28.61 -> **35.88 (+25.4%)** | 21.39 -> **26.21 (+22.5%)** | 95.0 -> **84.9 s (-10.6%)** |

Key bit-exact changes:
- **Multi-block GPU sampling (`kernels/ops.hip`, `src/run/hip_engine.c`, `tools/serve/`):** replaced single-workgroup
  `ops_sample` with multi-block split-reduction + `ops_sample_batch()` (one launch + one sync for all drafted verify
  rows, verified in `test_sample_gpu`: greedy, `top_k`, and `top_p: 1` match `0.20.1` bit-for-bit; `top_p < 1` on
  vocabularies > 4,096 cuts on fixed-point `2^-40` mass steps instead of float bisection — still deterministic and
  `drafted == plain`, while every shipped pack defaults to `top_p: 1`), cutting sampled overhead sharply on
  `osmos1.7b` (+19.8% decode), `osmos-evo-inkling` (+25.4% decode), `inkling-2-mini`, and `osmos-evo-1017`.
- **Shared attention & GEMM kernels:**
  - `kernels/attn_core_kernel.h`: halved prompt stage `ST` 4 -> 2, split `Q` fragments across Wave32 halves via
    `ds_bpermute` (`kQHalf`, freeing 32 VGPRs/lane at zero LDS cost), and cached per-wave relative-position query
    vectors in LDS (`kRelLds`).
  - `kernels/mm.hip` / `kernels/q8.h` / `kernels/q8.hip`: fused `ops_swiglu_x16_rows()` (direct sparse-row SwiGLU ->
    tiled f16), fused `ops_rms_add_rms_x16()` and `ops_rms_x16_ctrl_many()` (verified bit-exact in `test_fuse_gpu`),
    `mm_group_gemm` / `mm_tokens_x16` tuning (`test_mm_gpu`), and `q8.h` / `q8_experts.hip` fast paths.
- **Per-family `S=1` hot paths:**
  - *LFM3 (`src/lfm3/`, `src/lsa/hip_lsa_close.c`):* parallelized `lsa_block()` closing across CPU threads via
    `cpu_par_rows` (bit-exact independent blocks) and fused pre-FFN `ops_rms_add_rms_x16` + `ops_swiglu_x16`.
  - *Ink2 (`src/ink2/`, `kernels/ink2_mtp.hip`):* fused loop-ctrl + RMS + x16 (`ops_rms_x16_ctrl_many`), streamlined
    MTP drafter and expert steps, spin-wait sync via `gpu_stream_wait` (`src/run/hip_gpu.c`).
  - *Hy4 (`src/hy4/`, `kernels/hy4.hip`):* fused `hy4_rms_hc_post`, `hy4_head_meta`, `hy4_scatter_f32`, and multi-block
    `hy4_dfly_pick_fast` (eliminating single-CU bottlenecks in DFly2 drafting and prefill).
  - *Q4x & DS4 (`src/q4x/`, `src/ds4/`, `kernels/q4x_{mtp,dflash}.hip`):* multi-block `q4x_top_fast`, contiguous
    `q4x_df_rope_from`, and streamlined DS4 DSpark draft round + host-wait overlap.

#### Part 2: AMD XDNA 2 NPU redesign (`--npu`)
Full hardware record in `spikes/npu/RESEARCH.md` ("0.21.0"). Highlights:
- **2 MiB THP host slots & zero-churn async XRT driver (`src/mem/hip_host_slots.c`, `src/npu/npu_xrt.cpp`):**
  under `--npu` (`ExpertsPlan.huge_pages` on DS4 & Q4x), `host_slots_create` backs caches >= 2 MiB with 2 MiB-aligned
  `mmap` + `MADV_HUGEPAGE` + `MADV_POPULATE_WRITE` (failing cleanly on OOM rather than page-touching; verified
  `AnonHugePages=8192 kB` on 8 MiB in `test_npu_live_gpu`, 512x fewer IOMMU walks; non-NPU paths stay on plain
  populated 4 KiB pages as in `0.20.1`). `npu_xrt.cpp`
  pre-allocates `a_sub` sub-BOs once at `npu_open`, adds async `npu_submit`/`npu_wait`, and tracks `Dma::off` +
  `Dma::bytes` so ROCm suballocated (`< 2 MiB`, `off != 0`) `hipMalloc` buffers export/import cleanly at any
  `--max-tokens`.
- **Kernel precision & 8-column Qwen `SPLIT_MATS`:** switched all MoE IRON kernels to `aie::rounding_mode::conv_even`
  (-35% RMSE, -34x bias); moved Qwen gate+up to 8-col single-pass `SPLIT_MATS` with compact 2 KiB `iq3xxs_grid4.h`
  (`iq3xxs` `573 -> 301 us` / **1.90x**, `iq4nl-down` `403 -> 123 us` / **3.28x**).
- **Strict determinism on MoE (DS4 & Q4x):** replaced 0.7.0's dynamic token-count NPU selection with static Bresenham
  ownership `npu_owns_expert(e, E, share)` + registered tail staging (`NpuTailCopy` / `npu_copy_tail`) so every expert
  runs on the exact same processor regardless of chunk split or batch size (`S=1` vs `S=2`), stamped with `"NPU2"`
  forward identity. DS4 adds `2x` skew headroom (`DS4_NPU_MAX_BATCH = 192`, eliminating NULL-stream overflow stalls) and
  `hipEventDisableTiming`. Live 8K prompts: `osmos-evo-1017` `630 -> 646 tok/s` (+2.5%, `OSMOS_NPU_SHARE_DS = 0.08f`);
  `qwen38-ud-iq3_xxs` `938.1 -> 947.0 tok/s` (+1.0%, `OSMOS_NPU_SHARE_QWEN = 0.06f`); live E2E Qwen3.8-Flash
  (`15,222` XDNA 2 dispatches) **0 differing bits** across repeatability, splits, and `S=2` batching.
- **0-ULP bit-exact `Q8_0` proof & roofline law:** proved **0 / 262,144 differing bits** (536.9M MACs on real
  `osmos1.7b-Q8_0.gguf` weights) between Radeon 8060S (`wmma_i32_16x16x16_iu8_w32` + GPU `aie_add_dev`) and 32-core
  XDNA 2 dense INT8 (`mmul<8,8,8>`, `USE_VADD=1`). Roofline measurement proved GPU `mm_f16` (`37.6 TF`) outpaces
  `GPU mmq_q8 + NPU int8` (`25.7 + 4.25 = 29.95 TF`), so production keeps GPU on `mm_f16` and runs XDNA 2 native
  `BFP16` (`conv_even`) on a static deterministic column split.
- **Dense `Q8_0 -> BFP16` offload on `osmos1.7b` (`q8-dense-gu/`, `src/lfm3/`, `src/run/hip_engine_lfm3.c`):** 8-col
  `SPLIT_MATS` (`NR=32, PASSES=2, M=256, M_TILE=32, WD=2`) computes FFN gate+up columns `[0, 1024)` with direct strided
  `ROWMAJOR` drain into `f->ga`/`f->up` (zero merge copy, overlapped via non-blocking `f->npu_st` side stream). Live
  `osmos1.7b` 8K prompts: GPU `7,038 -> 7,118 tok/s` mean (peak `7,163.8 tok/s`, +1.1–2.7%), decode unchanged,
  2,047-token quality `dPPL = +0.0262%` / `mean KL = 0.000122` / `99.41%` top-1 / 64/64 identical greedy tokens, and
  **0 differing bits** across repeatability, splits, `S=2` batching, and suballocated `max_tokens=128`.
- **Verification:** all host tests (`make tests`), ASan/UBSan/LSan (`make asan`), TSan (`make tsan`), **103/103** API
  tests (`make api-test`), **80/80** installer tests (`test_install.py`), **118/118** GPU tests (`make gpu-tests`,
  `NPU=0`), live `NPU=1` `test_npu_pack_gpu` + `test_npu_live_gpu` (THP, async driver, Q4x 38B & LFM3 `osmos1.7b` E2E
  determinism, suballocated dmabuf, zero ledger leaks) + `test_engine_ledger_gpu`, and `tools/npu/build.sh` on all three
  sets (`ds`, `qwen`, `lfm3`, `corr 0.999960–0.999988`).
- **Full `v0.21.0` deterministic benchmark suite (`performance` profile; 0 hash diffs vs `0.20.0` / `0.18.0`):**
  - `decode_bench.py` (8 packs): `osmos1.7b` plain **101.0 → 544.6**; `qwen38-ud-iq3_xxs` plain **29.6 → 97.4**, drafted **40.1 → 109.6**; `inkling-2-mini` plain **29.2 → 82.9**, drafted **35.7 → 98.6** (`liberated` **29.2 → 86.2** / **34.4 → 103.3**; `liberated-s` **35.5 → 84.7** / **42.1 → 99.2**); `hy4-flash` plain **13.8 → 48.0**, drafted **17.0 → 54.0**; `osmos-evo-1017` plain **17.1 → 60.6**, drafted **26.5 → 63.5**; `osmos-evo-inkling` (S=1→4) plain **12.6 → 23.3**, drafted **16.1 → 32.4**.
  - `throughput_bench.py` (6 packs): `osmos1.7b` plain **96.2 / 171.7 / 272.5 / 361.3** (S=8 wall **47.5 s**); `inkling-2-mini` drafted **37.6 / 39.4 / 52.5 / 57.4**, plain **28.9 / 32.4 / 43.8 / 52.4**; `qwen38-ud-iq3_xxs` drafted **76.1 / 64.8 / 72.3 / 75.7**, plain **30.7 / 34.4 / 39.6 / 56.7**; `hy4-flash` drafted **29.4 / 31.4 / 32.8 / 35.4** (S=8 wall **329.1 s**), plain **17.9 / 20.2 / 21.9 / 29.7**; `osmos-evo-1017` drafted **32.6 / 37.4 / 34.2 / 33.4**, plain **17.8 / 24.2 / 30.1 / 34.6**; `osmos-evo-inkling` (1/2/4) drafted **22.5 / 22.3 / 18.6**, plain **17.6 / 17.2 / 17.0**.
  - `agent_bench.py` (4×8, 32/32 turns, 28/28 in-place): `osmos1.7b` **75.5 s** (ft 0.82/5.63, td 6.03/10.66 s), `inkling-2-mini` **151.4 s** (ft 1.53/17.85, td 9.89/30.43 s), `qwen38-ud-iq3_xxs` **181.2 s** (ft 2.33/24.08, td 11.95/42.68 s), `hy4-flash` **359.0 s** (ft 3.91/54.08, td 35.55/83.83 s), `osmos-evo-1017` **453.7 s** (106.3 GiB; ft 7.85/53.33, td 50.10/84.03 s).
  - `session_bench.py --fast` (9 replays, 72/72 steps): all 6 greedy and 3 sampled replays match `0.18.0` baselines bit-for-bit (`drafted == plain`, 0 loops, flat GPU memory).
- **`inkling-2-mini` high-effort looping check:** audited `chat_ink2.c`, `request.c`, `answer.c`, `ops_sample`, and `kv_q8` (`KL 1.1e-3`, 64/64 top-1 vs `llama.cpp` F16 KV); tested live PR-review + spike-test diffs across `low` (3/3 seeds, 1.7K–2.2K tok), `medium` (5.7K tok), `high` (up to 12K tok), and a 2-turn ~9K-token real diff with prefix reuse at pack defaults (`temperature: 1.0`, `kv_q8: true`, `int8: false`). Zero degenerate loops reproduced; `high` effort (`0.9`) naturally uses ~9K–10K tokens of reasoning before answering, while `ATTN_ROWS_F16` remains available in `attn_core` if a concrete Q8-vs-F16 reproducer is ever filed.

### 0.21.1: Inkling-2-Mini DFlash2 drafter, `GET /metrics` & loop/KV-eviction observability (2026-11-30)

Three focused additions, zero target output-bit changes:

#### Part 1: Inkling-2-Mini DFlash2 (`incoai/Inkling-2-Mini-DFlash2`)
- **Contract fit:** `Inkling-2-Mini-DFlash2` shares the 81-tensor `DFlash2DraftModel` architecture (`L=5, D=2304, FF=6912, H=32, KV=8, HD=128, block=8, window=2048, conv_group=16, conv_kernel=2, selector_rank=256, selector_top_k=16, mask_token_id=200056`) already run by `src/q4x/hip_dflash_core.c` and `kernels/q4x_dflash.hip`, with three Inkling-specific target rules added to `Q4xDflashGeometry` / `Q4xDflashTarget` (fail-closed in `src/q4x/dflash.c`):
  1. `target_layer_ids = [5, 23, 41, 48]` with `final_tap = true` (last tap is `n_slots = 48`, the post-final-norm hidden `f->xn`, matching DSpark MTP's capture points).
  2. Padded storage vocab `201024` vs real `valid_vocab = 200058` (`mask_token_id < valid_vocab`; `h_head` runs `mm_tokens` into `f->head` `[201024]` and 2D-slices to `[200058]`, sizing logits/top-k/selector to `valid_vocab`).
  3. `final_logit_softcapping = 30.0` with `selector_softcap_mode = "after_correction"` (raw logits enter `q4x_df_topk` and `q4x_df_select`, softcap applies after bilinear edge correction, then `q4x_df_softcap` calibrates logits before `q4x_top_fast` so confidence `p` reflects the softcapped distribution).
- **Host wiring (`src/ink2/hip_ink2_dflash.c`, `src/run/hip_engine_ink2.c`):** mutually exclusive with `Ink2Options.mtp`; auto-detected from GGUF `general.architecture == "dflash2"` on `--dspark` / `"drafter"`. Uses isolated `df_x16` (`wide = max(n_taps*C, FF, Q) = 9216`, avoiding overrun of target `f->x16` width `4608`) and isolated `df_ovf`.
- **Empirical A/B & cutoff sweep (`inkling-2-mini`, `T=1.0`, `seed=42`, GSM8K + HumanEval + MT-Bench, identical 739 tokens):**
  - `embed_norm` A/B on `h_embed`: with `ops_rms(..., f->embed_norm, ...)` **52.6 tok/s** (886 drafted, `3.21 tok/round`); without `embed_norm` **22.9 tok/s** (17 drafted, `1.00 tok/round`) — confirms Inkling's normed embedding is required for both anchor and mask tokens.
  - `--draft-cum` sweep: `1e-6` `51.8`, `0.05` `52.3`, `0.10` (engine default) **52.6**, `0.20` **52.8**, `0.30` **53.0**, `0.50` `51.6` tok/s vs DSpark MTP (`0.50`) `45.7 tok/s` (`2.55 tok/round`). Engine default `OSMOS_DRAFT_CUM_MIN = 0.1f` (and multi-lane `draft_lane_cum_min` `0.30f`) sits on the optimal plateau with no family override needed.
  - `session_bench.py --fast --sampled` (`max_context = 1M`): **8/8 bit-exact vs `0.18.0`**, median decode `81.7` vs MTP `81.6 tok/s`, wall `28.9` vs `29.2 s`, GPU memory **27,256 MiB** vs MTP `31,136 MiB` (**-3.9 GiB** per sequence at 1M context: all 5 DFlash2 layers cap K/V rings at `2,080` rows = `81 MiB` vs MTP's full-context layer-2 K/V ring = `4,096 MiB`; at `max_ctx = 4K` in `test_engine_ledger_gpu`, built is **21,502** vs `21,462 MiB` and two sequences **23,918** vs `23,766 MiB`).
  - `decode_bench.py` (`S=1,2,4,8` greedy, bit-exact): `35.3 / 46.9 / 59.7 / 66.7 tok/s` (DFlash2 drafts per sequence via `engine_draft_each`, matching Qwen3.8 DFlash2; batched multi-lane DFlash2 is deferred out of `0.21.1`).
  - Ledger accounting (`test_engine_ledger_gpu inkling-2-mini-dflash2`): `21501.89 MiB` built, `23917.89 MiB` with two sequences + drafted round, `0` leaked bytes on destroy.

#### Part 2: `GET /metrics` Prometheus exposition in `osmos-api` (#85)
- **Read-only exposition (`tools/api/api.h`, `tools/api/engine.c`, `tools/api/metrics.c`, `tools/api/main.c`):** serves `text/plain; version=0.0.4; charset=utf-8` on `GET /metrics` (`200` even while loading, `405` on non-GET, `403` on unauthorized `Origin` or non-loopback `Host` via existing pre-routing checks) using the seven vLLM-compatible names requested in #85 (`vllm:request_prefill_kv_computed_tokens_sum`, `vllm:request_prefill_time_seconds_sum`, `vllm:request_generation_tokens_sum`, `vllm:request_decode_time_seconds_sum`, `vllm:prompt_tokens_cached_total`, `vllm:request_success_total{model_name,finished_reason}`, `vllm:num_requests_running`).
- **Concurrency & edge cases:** strict lock order `Engine.mu -> Run.mu`; `EngineMetrics` lives under `Engine.mu` and updates atomically inside `end_locked()` on the `r->done` `false -> true` transition (also called as a safety guard in `engine_release()`), with a fixed 4-value `finished_reason` allowlist (`stop`, `length`, `cancel`, `error`) and 6-value `via` allowlist (`held`, `rollback`, `prompt-point`, `user-point`, `slot`, `none`) to bound label cardinality, positive-finite clamping on millisecond durations, and `Run.prompt_done` populated solely from `PP` lines so requests cancelled while queued do not add uncomputed prompt tokens. Label values escape `\`, `"`, and `\n`. Exposes `osmos_prompt_reuse_total{model_name,via}` and `osmos_loop_stuck_total{model_name}` beside the 7 `vllm:*` metrics.

#### Part 3: Generalized loop detection & KV-slot / re-prefill observability (#47 recurrence)
- **Root causes across all 6 families:** (1) `loop_read()` broke on `tool_calls` and never inspected assistant `content`, flattened multi-call assistant turns so repeating `[call_a, call_b]` batches reset `unchanged_repeats` to `1`, and had no cross-request memory for frozen identical multi-turn prompts; (2) `conv_continue()` collapsed prefix divergence (`common(&c->held, p, n - 1)` discarded), lane misses, and silent `slots_trim_dir()` / `slots_trim_ram()` evictions into an opaque `0 reused (none)`.
- **Loop signals (`tools/api/loop.c`, `chat.c`, `reply.c`):** added whitespace-normalized non-empty `assistant_repeats` (`stuck` at `>= 3`, skips tool-only empty-content turns; turns with calls count only with the same calls or the same results), turn-batch `unchanged_repeats` (`max(single_call_run, turn_batch_run)`), and a bounded 16-entry FNV-1a ring (`Api.seen`, `seen_mu`) for multi-turn `prompt_repeats` (the ids, and the sampling with its seed when sampled: the same answer again; `stuck` at `>= 3`, never triggered on fresh single-turn chats or refused/loading requests). Exposed in `osmos.loop` and `x-osmos-loop`, logged to `stderr`, and counted in `osmos_loop_stuck_total`; strictly observational.
- **KV-slot & re-prefill observability (`src/serve/slots.c`, `tools/serve/conv.c`, `tools/api/{engine,reply,http}.c`):** added `slots_evictions()` so `conv_set_aside()` emits `NOTE slots: evicted ...` without `libosmos.a` printing to stdout; `conv_continue()` emits `NOTE conv: full prefill (...)` with `prev_held`, `common`, `prompt_pt`, `user_pt`, and `slots` counts on `via="none"` misses; `osmos-api` emits `osmos.prompt: {via, reused, prompt_tokens, computed}` in every chat JSON reply (`x-osmos-prompt` header on non-streaming) and SSE `: osmos-prefill ...` comments on multi-chunk prefills (`pp_held < prompt_n`, preserving `: keep-alive` and leaving fast single-chunk SSE streams clean).

### 0.21.2: correctness & consolidation, Inkling-2-Small 512K Q8 KV, Inkling long-context prefill kernel, and 6-pack quality evaluation (2026-12-01)

Five workstreams with zero output-bit regressions: (1) 13 correctness & `SCOPE.md` resource-ownership fixes (failing tests first), (2) 9 code consolidations (-835 net LOC before Step 9; -559 net LOC overall), (3) Inkling-2-Small (`osmos-evo-inkling`) evaluation and upgrade to 512K `q8/q8` KV, (4) uniform 6-pack max-context multi-needle + KL/PPL + HumanEval-164 / GSM8K-100 / Agent-Tool-20 evaluation + DeepSeek 1M needle recall diagnosis, and (5) a 0-ULP bit-exact two-pass Inkling-2 long-context full-attention prefill kernel (`fa_interior_kernel`).

#### Part 1: Correctness & `SCOPE.md` hardening (13 fixes)
1. **DS4 NPU reverse-order teardown (`src/ds4/hip_ds4_make.c`):** moved `fwd_npu_destroy(f)` ahead of `host_slots_destroy(f->hs)` / `f->hs_stream` so registered host/GPU buffers outlive XRT handles per `SCOPE.md`.
2. **XRT error drain & DMA cache coherency (`src/npu/npu_xrt.cpp`, `include/osmos/npu/npu.h`, `tests/gpu/test_npu_live_gpu.hip`):** guarded `say()` against `NULL` `err` and added a bounded 1 s `drain_runs()` helper (skipping terminal runs and stopping on `ERT_CMD_STATE_TIMEOUT`) for remaining in-flight `xrt::run` handles on `npu_wait()` / `npu_submit()` errors so a wedged NPU context cannot hang teardown. If a run is still queued/running after the drain (or its state is unknown), `end_runs()` marks the context `wedged` instead of releasing `runs` / `prep`: `npu_submit()` refuses, and `npu_close()` leaks the arena, imported dma-bufs and weight views rather than free memory the NPU may still DMA into (the open dma-bufs keep the pages from reuse). The `npu_wait()` exception path drains from the run that threw, and never-submitted (`NEW`) runs are skipped. Also fixed a non-coherent XDNA 2 DMA / CPU-cache race exposed by `test_npu_live_gpu` (`gu_diff == 0`): added one-time `bo.sync(XCL_BO_SYNC_BO_TO_DEVICE)` flushes in `dma()`, `npu_device()`, and `npu_region()` (`~17 µs/MiB` at setup, `0 µs` per call) so dirty zero CPU cachelines from Linux `alloc_pages(__GFP_ZERO)` on freshly `hipMalloc`'d buffers (including production `npu_tail_c0/c1`) cannot clobber non-coherent NPU writes, and registered `test_npu_live_gpu`'s `HostSlots` via `npu_region()` after CPU weight fills (production `HostSlots` are filled via `O_DIRECT` DMA, verified `0/20` failures). Verified `50/50` `test_npu_live_gpu` + `3/3` full Q4x/LFM3 E2E passes.
3. **Safetensors underflow & LFM3 LSA loading (`src/model/safetensors.c`, `src/lfm3/hip_lfm3_make.c`):** guarded `g->sizes[0] < 8` before `g->sizes[0] - 8`, made `err` clearing NULL-safe, and replaced `lsa_load()`'s hand-rolled safetensors JSON reader with `st_create()` (`tests/test_safetensors.c`, `tests/gpu/test_lfm3_forward_gpu.hip`).
4. **NULL-safe `err` in text parsers (`src/text/json.c`, `src/text/chat_ink2.c`):** guarded `osmos_clear(err)` and `(err && err[0])` (`tests/test_json.c`).
5. **Q4x & Q35 token bounds (`src/q4x/hip_q4x_step.c`, `src/q35/hip_q35_step.c`):** validated every token in `[0, n_vocab)` before GPU embedding gather.
6. **Engine sampling & exceptions validation (`src/run/hip_engine.c`):** rejected `n && !except`, non-finite / non-positive `temperature`, and `top_p` outside `(0, 1]`; promoted `ninf` to `static const float` so async `hipMemcpyAsync` never reads a stack slot (`tests/gpu/test_engine_errors_gpu.hip`).
7. **Serve startup cleanup & save fail-closed (`tools/serve/{main,build,conv}.c`):** added `serve_unbuild()` on partial lane creation and `goto cleanup` on startup/slot errors; stopped `conv_set_aside()` from falling through to `slots_put_stream()` when RAM-buffered `oseq_save()` fails.
8. **API engine & HTTP hardening (`tools/api/{engine,http,config,request,request_ink2,request_lfm3,chat,loop,reply}.c`):** closed pipes/mutexes/cond/child process on `engine_start()` errors and retried `EINTR` in `engine_run()`; refused duplicate `Origin:` headers (`400`); tracked explicit `slot_ram_gb_set` / `slot_days_set` so `ram_gb: 0` / `days: 0` forward `--slot-ram-gb 0` / `--slot-days 0`; refused non-array `tools` (permitting `null`), propagated OOM in `request_format()` and `request_ink2()`, refused non-string LFM3 `reasoning_effort`, capped `perr` (`%.200s`) in `chat.c` for `-O1` ASan builds, excluded OOM buffers in `loop.c` `buf_same()`, and skipped token allocation/decoding during `reply_more()` drain on `s->gone` (`tests/api/test_api.py`).

#### Part 2: Code consolidation (9 shared modules, 0 bit changes)
- Moved `dflash_core.{h,c}` out of `src/q4x/` to `include/osmos/dflash/dflash_core.h` + `src/dflash/hip_dflash_core.c` with shared `df_cursor_advance` / `df_draft_count` / `df_ctx_from` across Q4x, LFM3, and Ink2.
- Unified `tools/serve/single.c` (-319 LOC) into `tools/serve/multi.c` + `round.c`.
- Extracted stdlib-only `tools/install/gguf_scan.py` (shared across `gguf_assemble.py`, `gguf_delta.py`, `overlay.py`, `overlay_q4x.py`, `stamp.py`), `src/text/pretok_impl.h` (across Llama3/O200k/Qwen pretokenizers), `tools/gen_chat_fixtures_common.py`, `include/osmos/mem/npu_chunk.h` (DS4/Q4x), `src/mem/fd_size.h`, `experts_plan` / `gguf_meta_get_u32` / `read_picks` helpers, unified single/multi-run kernel templates (`kernels/`), and `tools/bench/bench_common.h`.

#### Part 3: Inkling-2-Small (`osmos-evo-inkling`) 512K `q8/q8` KV evaluation
- **KLD vs BF16 (`ink2_engine`, 10,239 rows):** `q8/q8` mean **0.195901** (top-1 85.47%, max 8.15) vs `q8/q5` mean `0.196627` (top-1 85.76%, max 8.07).
- **Sizing & memory headroom (`--fill 8`, 128 GB Halo):** 256K `q8/q5` auto-sized `104.0 GiB`; 512K `q8/q5` `99.6 GiB`; 512K `q8/q8` `98.0 GiB` (only `1.52 GiB` extra for Q8 vs Q5 values across 8 full layers × 8 KV heads at 524K; `minAvail 8,159 MiB` during 511K multi-needle).
- **Multi-needle recall (`T=1.0`, `effort=high`):** 256K `q8/q5` (251K doc) scored `8/10` planted + `1/1` unplanted (`242.9` prefill / `16.02` decode); **512K `q8/q8` (511K doc)** scored **10/10 planted** (`26.3K–485.7K`) + **1/1 unplanted** (`170.1` prefill pre-Part-5 / `12.61 tok/s` decode, GPU peak `24,352 MiB`). Shipped `max_context: 524288, kv_q8: true` in `tools/install/packs.json`.

#### Part 4: 6-pack max-context quality, objective task eval, and DeepSeek 1M needle diagnosis
- **Max-context multi-needle (10 planted + 1 unplanted) & KL/PPL (`performance` profile):**
  - `osmos1.7b` @ 250K (`T=0.1`): 9/10 + 1/1 (`amber` @ 212K recalled verbatim in reasoning before `max_tokens=1024`), prefill `3,775.7 tok/s`, decode `83.70 tok/s`, GPU peak `6,284 MiB`; Q8_0 vs BF16 KL `0.00034` (98.95% top-1), LSA vs dense 16K/32K KL `0.0163 / 0.0492`.
  - `qwen38-ud-iq3_xxs` @ 508K (greedy): **10/10 + 1/1**, prefill `639.4 tok/s`, decode `36.45 tok/s`, `minAvail 19,770 MiB`; `wiki10k` PPL `2.0361` (256K) / `2.0278` (512K YaRN).
  - `hy4-flash` @ 1,014K (greedy): **10/10 + 1/1**, prefill `406.6 tok/s`, decode `21.45 tok/s`, `minAvail 10,020 MiB`; Q3_K vs BF16 KL `0.0556` (59/64 top-1), Q8_0 vs F32 MLA median KL `0.01201` (90.21% top-1).
  - `inkling-2-mini` @ 1,014K (`T=1.0`): **10/10 + 1/1**, prefill `251.7 tok/s` (pre-Part-5), decode `10.68 tok/s` prose (`16.3–20.0` needle), `minAvail 75,875 MiB`; `q8/q8` vs `llama.cpp` KL `1.113e-3` (64/64 top-1); `liberated-s` vs `liberated` KL `0.06338` (median `0.02461`, 90.38% top-1).
  - `osmos-evo-inkling` @ 511K (`T=1.0`, `q8/q8`): **10/10 + 1/1**, prefill `170.1 tok/s` (pre-Part-5), decode `12.61 tok/s`, `minAvail 8,159 MiB`; KL `0.195901`.
  - `osmos-evo-1017` @ 1,013K (`T=1.0`, `effort=high`): `7/10 + 1/1` (passed 6 deepest `962K–456K` + `256K`), prefill `285.4 tok/s`, decode `20.80 tok/s`, `minAvail 7,223 MiB`; `wiki10k` PPL `1.8758`.
- **DeepSeek needle diagnosis (zero engine bugs proven):**
  - `cand_blocks` (`candidate_top_k_blocks=2048 × block_size=8` -> active past `16,384` tok) ruled out: `osmos-evo-1017` at `T=0.0, effort=high` reproduced `9/10` at **14.6K** (below 16K, `cand_blocks` off), `10/10` at 28.7K, `9/10` at 59.8K, `8/10` at 124.7K.
  - Drafter ruled out: `evo_14k_plain_T0_high` produced the bit-identical `violet` miss and reasoning trace as drafted.
  - Memory/KV/indexer loss ruled out: on every miss, DeepSeek listed all 9 *other* vault codes verbatim in reasoning, answered **4/4 pushbacks** with the exact missed line on the very next turn, answered **40/40 `LIST_ALL`** across 14K/28K/60K/124K, and `ud-iq2_xxs` on identical engine/kernels scored **10/10** at 14.6K and **10/10** at 59.8K even at `effort=high`.
  - `tools/api/request_ds.c` maps `high` -> budget `75` vs shipped default `max` -> budget `100`; switching `osmos-evo-1017` to shipped `effort=max` recovered **10/10** at 14.6K and **10/10** at 59.8K (124.7K greedy remained `8/10`, recoverable 2/2 on pushback / 10/10 on `LIST_ALL`).
- **Objective 6-pack task evaluation (shipped defaults, `ctx=16384`, `max_tokens=4096`, 0 errors & 0 tool-parse errors across 1,704 items):**

| Pack | P / effort | HumanEval-164 | GSM8K-100 | Agent-Tool-20 | Agg. tok/s (HE / GSM) |
| --- | --- | ---: | ---: | ---: | ---: |
| `osmos-evo-inkling` | P=4 / `high` | **154/164 (93.9%)** | 97/100 (97.0%) | **19/20 (95.0%)** | 34.2 / 35.6 |
| `hy4-flash` | P=4 / `high` | 153/164 (93.3%, 153/153 fin) | 98/100 (98.0%) | **19/20 (95.0%)** | 49.7 / 48.9 |
| `inkling-2-mini` | P=8 / `high` | 151/164 (92.1%) | 96/100 (96.0%) | 16/20 (80.0%) | 148.9 / 140.7 |
| `osmos-evo-1017` | P=4 / `max` | 149/164 (90.9%, 149/149 fin) | **99/100 (99.0%)** | 17/20 (85.0%) | 47.6 / 45.2 |
| `qwen38-ud-iq3_xxs` | P=4 / `xhigh` | 148/164 (90.2%, 148/148 fin) | 97/100 (97.0%) | 17/20 (85.0%) | 110.9 / 104.3 |
| `osmos1.7b` | P=8 / `high` | 110/164 (67.1%) | 94/100 (94.0%) | 14/20 (70.0%) | **508.2 / 481.0** |

#### Part 5: Inkling-2 long-context full-attention prefill optimization (`fa_interior_kernel`)
- **Bottleneck:** At 128K–1M tokens, `fa_kernel` (`kernels/attn_core_kernel.h`) ran at only `10.4–12.9 TFLOPs` on gfx1151 (`256`-key units × `16`-key tiles) because relative-position bias, causal/window bounds, and gate pointers forced **127 VGPR spills** (`140+` live VGPRs plus `kQHalf` `ds_bpermute` every QK WMMA and `ST=2` idle fetch threads).
- **Two-pass design (`kernels/attn_core_kernel.h`, `kernels/attn_core.hip`):** When `sizeof(KV) <= 2 && !d.window && (G == 3 || G == 6) && base > d.extent && end_keys >= kFaUnit` (with `end_keys = ((base - d.extent) / kFaUnit) * kFaUnit`, `(pos0 + end_keys) % kFaUnit == 0`) and `c.part` has `2 * n_tok * H * sizeof(float)` bytes, `launch()` dispatches:
  1. `fa_interior_kernel<G, RT, KV>` over `[0, end_keys)`: strictly before every query's causal bound and `extent`, so no `rel`/`rel_proj`/mask/window/gate state exists. Drops **127 -> 0 VGPR spills** across all 6 instantiations (`236–239` VGPRs, `45,824 B` LDS for `G=3, RT=8` and `G=6, RT=4`, 1 WG/WGP on 20 WGPs), holds full `qa[8]` and `gmr[8]/glr[8]` in registers (`0 ds_bpermute`), raises `ST=3` (all 768 threads active on fetch/dequant), disables `sub` auto-unroll (`#pragma clang loop unroll(disable)` — without it Clang unrolled 32 WMMAs into ~15 KB and thrashed L1 I-cache by ~20%), uses split 8-row branchless `expf(s - mn)` ILP (finite f16 Q/K products and zero masked interior keys), guards `o *= alpha` with `if (__any(any_chg))` before PV (skipping 64 multiplies on ~90% of interior tiles and freeing `alpha[8]` so LLVM ping-pongs `bv_c/bv_n` LDS loads behind PV WMMAs with `s_waitcnt lgkmcnt(2)`), and writes `(gm, gl)` to `c.part`.
  2. `fa_tail_kernel<G, RT, KV>` (`fa_body<..., TAIL=true>`) over `[end_keys, khi]`: resumes `(gm, gl)` from `c.part`, applies causal/rel/gate, and normalizes `out`.
- **0-ULP discipline:** Every unit fold and tile sum executes in `fa_kernel`'s exact order under production `-O2 -ffp-contract=off` (an early `-O3` scratch build contracted `out * ca + o * cb` into an FMA causing a 1-ULP `2.678e-9` diff; matching `-O2 -ffp-contract=off` yielded **0-ULP identity** across all 101/101 `test_attn_core_gpu` checks including 6 new `two_pass_long` cases, 34/34 `fa_microbench` 64-bit hashes, and 5/5 real-model `ink2_engine` logit dumps via `cmp`).
- **Measured (`performance` profile, `0.21.1 -> 0.21.2`):**
  - Pure kernel (`fa_microbench`, 524K `q8q8`): Mini `2,057.4 ->` **1,141.9 ms (12.78 -> 23.02 TFLOPs, 1.80×)**, Small `4,525.8 ->` **2,347.7 ms (11.62 -> 22.39 TFLOPs, 1.93×)**; 524K `f16`: Mini `2,429.7 -> 2,018.8 ms`, Small `5,037.0 -> 4,570.7 ms`.
  - End-to-end `ink2_engine` (`KVQ8=1`, 4,096-tok steps, `cmp` 0-byte logit diff on all 5):
    - `inkling-2-mini`: 128K `138.8 -> 125.3 s` (**1,046.4 tok/s, +10.8%**), 256K `398.7 -> 337.8 s` (**776.1 tok/s, +18.0%**), 512K `1,247.1 -> 1,002.6 s` (**522.9 tok/s, +24.4%**, −4.1 min).
    - `osmos-evo-inkling`: 128K `555.7 -> 503.8 s` (**260.2 tok/s, +10.3%**, −51.9 s), 256K `1,160.0 -> 1,111.8 s` (**235.8 tok/s, +4.3%**, −48.2 s; NVMe cold-expert streaming dominates at 256K).
- **Final verification gate (`v0.21.2`):** **47/47** host tests (`make tests`), ASan/LSan/UBSan (`make asan`), TSan (`make tsan`), **111/111** API tests (`make api-test`, both `osmos-api` and `osmos-serve` report `osmos 0.21.2`), **80/80** installer tests (`test_install.py`), **119/119** GPU tests (`make NPU=0 gpu-tests`, including **101/101** `test_attn_core_gpu`), live `NPU=1` XDNA 2 E2E tests (Qwen, LFM3, DS4 split invariance), **9/9** `session_bench.py --fast` replays across all 6 core packs + post-kernel Inkling Mini (greedy + sampled, 8/8 `0` diffs) & Small (`q8/q5` 8/8 `0` diffs, `38.0 tok/s` median; `512K q8/q8` 8/8 `drafted == plain`, `34.6 tok/s` median, `~356 tok/s` step-0 prefill), and 4×8 `agent_bench.py` on `inkling-2-mini` (**32/32** turns bit-exact vs `0.21.0`, 28/28 in-place, `151.1 s` wall).

### 0.22.0: Unified Paged GPU KV Cache across all 6 families (2026-12-01)

Full architecture record in `docs/unified-kv.md`. Previously, every sequence pre-allocated its full `max_ctx` KV/MLA/indexer/drafter slabs independently on GPU (`N * max_ctx` for `--parallel N`), causing 128 GB Strix Halo to OOM on 1M `inkling-2-mini` (`S=8`: ~168 GiB) and 1M `hy4-flash` (`P=4`: ~126 GiB) or starve the expert cache on 512K `qwen38-ud-iq3_xxs` (`P=4`: 30.9 GiB KV forcing SSD streaming) and 512K `osmos-evo-inkling` (`P=4`: 42.0 GiB KV).

- **Shared `KvPool` (`include/osmos/mem/kv_pool.h`, `src/mem/kv_pool.c`, `src/mem/hip_kv_pool.c`):**
  - Fixed `KV_PAGE_TOKENS = 512` (exact match to LFM3 `LSA_WINDOW = 512`, Inkling `kFaUnit = 256` × 2, and DS4 `cand_blocks` 64 × 8). One `KvPool` per `Forward` allocates coupled physical page IDs shared across all full-context slabs of a family (target K/V, LSA `ik`/`cent`/`mem`, Hy4/DS4 MLA + indexer keys, and full-context MTP/DFly2 drafter caches), while `O(1)` sliding rings, DeltaNet/conv states, and bounded-window drafter rings remain per-sequence.
  - `KvSeqPages` maintains a host `h_pages[]` and device `d_pages[]` table (`max_pages = ceil(max_ctx / 512)`), reserving pages atomically before a step (`kv_pool_reserve_one_gpu` / `kv_pool_reserve_gpu`, setting `f->kv_full` without mutating any sequence on exhaustion) and trimming pages back to `ceil(pos / 512)` on rollback, mark-load, or reset. `kv_pool_shuffle()` deterministically permutes the free list in GPU tests to prove non-contiguous page bit-exactness.
  - Default sizing (`--kv-tokens auto`): `max(max_ctx, lanes * KV_PAGE_TOKENS)` (`max_ctx` for every normal `--max-context >= 4096`), overridable via `--kv-tokens N|Nk|Nm|auto`, `--kv-gb G`, or `osmos.json` `"kv_tokens"` / `"kv_gb"`.
  - Paged `StatePart` (`state_part_paged()` in `include/osmos/gpu/state_parts.h`, `src/mem/hip_state_parts.c`) streams page-by-page without changing the `Slots` wire format, FNV-1a checksums, or family identities.
- **0-ULP Paged Kernels (`kernels/`):**
  - Added `block_table` + `page_size` indirection across all six `attn_core` attention headers (`attn_core_kernel.h`, `attn_core_mla.h`, `attn_core_latent.h`, `attn_core_q35.h`, `attn_core_draft.h`, `attn_core_heads.h`) plus family write/index/gather kernels (`ink2.hip`, `q4x_attn.hip`, `q4x_qsa.hip`, `lsa.hip`, `hy4.hip`, `attn.hip`).
  - `fa_interior_kernel` wraps its `256`-key unit loop in an outer `512`-token page loop (2 units per page) so register pressure stays **<= 240 VGPRs with 0 spills** and **0-ULP identical** to contiguous KV (`336/336` `attn_core` GPU checks). Audited CUDA portability (`cuda.mk`, `kernels/port.h`, `include/osmos/gpu/cuda/hip/hip_runtime_api.h`): zero HIP-only intrinsics added.
- **Six Families & Lightweight Marks (`src/{ink2,q4x,lfm3,q35,hy4,ds4}/`, `src/lsa/hip_lsa_close.c`):**
  - Migrated all six families + full-context drafters (`ink2` MTP, `q4x` MTP, `hy4` DFly2) onto `KvPool`, with `100%` byte-exact `OsmosLedger` accounting (`8/8` packs 0 leaked bytes in `test_engine_ledger_gpu`).
  - Added O(1) lightweight `mark_save` / `mark_load` for `lfm3` (`LM3K`), `hy4` (`HY4K`), and `ds4` (`DS4K`), matching `ink2`, `q4x`, and `q35`. A live `osmos1.7b` `throughput_bench.py` check caught that `lfm3_seq_mark_load` initially rejected marks when decoding had crossed a 512-token LSA block boundary (`h.closed != s->closed`), forcing full re-prefills on multi-turn `osmos1.7b` conversations; because `lsa_block()` is pure per-block and `lfm3_seq_mark_load()` already joins `lsa_closer`, allowing `h.closed <= s->closed` cleanly un-closes blocks past the mark and trims freed pages bit-exact (verified by a detour-token regression test in `test_lfm3_forward_gpu` and `osmos1.7b` `throughput_bench.py` restoring `8/8` held + `8/8` slot reuse at `45.3 s` wall vs `v0.21.0`'s `47.5 s`).
- **4-Tier Pool Pressure & Strict FIFO Admission (`tools/serve/{main,multi,round}.c`, `tools/api/`):**
  - *Tier 1 (`multi_reclaim_idle`):* evicts LRU `IDLE` lanes into `Slots` (`conv_set_aside` + `conv_restart`) to return GPU pages before throttling active work.
  - *Tier 2 (strict FIFO admission & prefill pacing):* only `m->wait[0]` may enter (starvation-free), accounting for `committed_reading_pages` and `reserve = count_state(ANSWERING)` decode headroom; `can_read_piece` paces prefill chunks without stalling active decoders, and `round.c` caps draft counts at page boundaries and trims verify overshoot.
  - *Tier 3 (`multi_preempt_reading`):* losslessly preempts the youngest `READING` lane (0 tokens emitted) back to `m->wait[0]` so active `ANSWERING` lanes can grow.
  - *Tier 4 (`ensure_decode_pages` pre-flight before token emission + defensive `osmos_kv_full` retry):* refuses only the youngest `ANSWERING` victim with `ERR <rid> KV cache pool full` (never `FATAL`, never double-printing greedy tokens); sibling lanes finish bit-exact and the engine stays healthy. Verified end-to-end across all 4 tiers + `--kv-gb` in `tools/serve/kv_pool_test.py`.
- **Measured benchmarks (`performance` profile, `osmos 0.22.0`, 0 hash diffs across every run):**
  - `qwen38-ud-iq3_xxs` @ 512K (`P=4` A/B, `--kv-tokens auto` 7.72 GiB vs `2097152` 30.88 GiB): `decode_bench.py` `S=4` drafted `53.4 ->` **84.1 tok/s (+57.5%)** (plain 64.3); `agent_bench.py --fast` wall `33.4 ->` **12.5 s (2.67×)**, p50/p95 TTFT `2.03/10.04 -> 1.03/3.31 s`, p50/p95 done `6.66/20.14 -> 3.50/5.68 s`, 12/12 bit-exact (`auto == static2m == plain`).
  - `osmos-evo-inkling` @ 512K `q8/q8` (`P=4` A/B, `--kv-tokens auto` 10.50 GiB vs `2097152` 42.00 GiB): `decode_bench.py` `S=4` drafted `10.3 ->` **27.3 tok/s (2.65×)**; `agent_bench.py --fast` wall `145.2 ->` **69.8 s (2.08×)**, p50 done `48.52 -> 20.23 s`, 12/12 bit-exact (`auto == static2m == plain`). Full `decode_bench.py` @ 512K `q8/q8` `S=1/2/4/8`: plain **13.2 / 20.3 / 26.9 / 23.2**, drafted **14.7 / 22.6 / 26.9 / 19.9 tok/s** (previously OOM at `S=8`).
  - `inkling-2-mini` @ 1M `q8/q8` (`S=1/4/8`, previously OOM at `S=8`): plain **28.9 / 58.1 / 81.9**, drafted **35.5 / 73.1 / 97.9 tok/s** (bit-exact vs `v0.21.0`); full 4×8 `agent_bench.py` @ 131K **151.2 s** (`2.62 GiB` KV, 32/32 bit-exact vs `v0.21.0`).
  - `hy4-flash` @ 1M (`S=1/4/8` & `P=4`, previously OOM at `P=4`/`P=8`): `10.88 GiB` shared pool (`96.98 GiB` build, `12.75 GiB` free), drafted `S=1/4/8` **18.4 / 44.2 / 52.1 tok/s** (bit-exact vs `v0.21.0`), 4-agent `agent_bench.py --fast` **21.3 s** (12/12 `drafted == plain`).
  - `osmos-evo-1017` @ 1M (`P=4`): `0.87 GiB` shared pool (`109.41 GiB` budget), 4-agent `agent_bench.py --fast` **56.6 s** (12/12 `drafted == plain`).
  - `osmos1.7b` @ 256K (`throughput_bench.py` `S=1/2/4/8`): **96.5 / 172.1 / 277.6 / 363.9 tok/s (3.77×)**, `S=8` wall **45.3 s** (`8/8` held, `8/8` slot, 0 diffs vs `v0.21.0`); @ 32K tight pool (`32K` shared across 8 × ~7K streams) Tier 1 gracefully evicted idle lanes (`slot 15`) with 0 errors and 0 diffs.
  - `session_bench.py --fast` (10 replays across all 6 core packs): `osmos1.7b` 92.5 greedy / 91.9 sampled (`10.5 s`), `inkling-2-mini` 86.7 greedy / 81.1 sampled (`29.2 s`), `qwen38-ud-iq3_xxs` 66.9 (`30.2 s`), `hy4-flash` 35.3 (`39.8 s`), `osmos-evo-1017` 42.8 greedy (`70.8 s`) / 37.0 sampled (`74.2 s`), `osmos-evo-inkling` 38.2 (`256K q8/q5`, `80.0 s`) and 33.1 drafted / 17.1 plain (`512K q8/q8` shipped, 8/8 `drafted == plain`) — 80/80 steps bit-exact, 0 loops, flat GPU memory.
- **Final verification gate (`v0.22.0`):** **48/48** host tests (`make tests`), ASan/LSan/UBSan (`make asan`), TSan (`make tsan`), **114/114** API tests (`make api-test`), **80/80** installer tests (`test_install.py`), **120/120** GPU tests (`make NPU=0 gpu-tests`, 111 ran + 9 expected skips, **336/336** `attn_core` checks, 8/8 `test_engine_ledger_gpu`, 7/7 `test_engine_state_gpu`), live `NPU=1` XDNA 2 E2E tests (`test_npu_pack_gpu` + `test_npu_live_gpu` Qwen3.8 & LFM3), `kv_pool_test.py` (all 4 tiers + `--kv-gb`), `turn_test.py` (4 families), `parallel_test.py`, `slot_test.py`, `fill_test.py`, **10/10** `session_bench.py --fast` replays, and all multi-agent/long-context benchmarks above.


### 0.22.1: what a pack serves in `GET /v1/models` (#88, 2026-12-02)

Requested by @aic0d3r for the community benchmark matrix (aic0d3r/local-ai-harness, docs/COMMUNITY-BENCH.md), where every
osmos row fell in a "?" quant line: llama.cpp (`/props` file_type), Ollama (`quantization_level`) and LM Studio
(`quantization`) say it, osmos-api did not.

- **The tensors, not `general.file_type`:** measured on the 8 installed packs, the stated file type is right for
  osmos1.7b (7, Q8_0), Hy4 (15, Q4_K_M) and osmos-evo-inkling (24, IQ1_S) but wrong where it matters most: unsloth's
  DeepSeek UD-IQ1_M / UD-IQ2_XXS and osmos-evo all state 7 (MOSTLY_Q8_0) on IQ1/IQ2 experts, Qwen's UD-IQ3_XXS states 23
  (IQ3_XXS) where IQ2_S holds the most weights, Mini states none. So `quantization` is computed: every tensor type of
  the served weights, by values held, most first, ties by name, joined by `+` - no top-N or share cutoff to justify. The
  file's own `general.file_type` passes through raw as `osmos.file_type` (the operator: some clients want it).
- **The Engram's table apart:** `per_layer_token_embd.weight` (`GGUF_ENGRAM_TABLE`, llama.cpp's per-layer embedding:
  DeepSeek's and Hy4's Engram, Qwen's n-gram table) is a lookup table 26-50% of a pack's values - counted with the
  weights it named the pack by its table (Qwen read `IQ4_NL+...`, its table's type). It is reported as
  `osmos.engram.{quantization, bpw}`; its projections (`engram_q/k/wkv`) are matmuls and stay with the weights.
- **`osmos.bpw`:** bytes x 8 / values of the weights (scales included), printed to two places as llama.cpp prints a
  model's BPW - the one number that compares mixed packs (UD-IQ1_M 2.03, osmos-evo 2.13, Qwen UD-IQ3_XXS 3.49,
  Hy4 Q3_K 4.62, Mini 5.92, osmos1.7b 8.51).
- **What "served" means:** the model's files with the overlay's tensors in place of the model's of their names; the
  drafter is another model, not counted. The overlay rule (each overlay tensor one of the model's, same dims) is one
  function, `gguf_overlay_fits`, used by `weights_create` and `quant_report` alike (q4x's weights keep their own copy
  of the rule, messages asserted by its tests - a later consolidation).
- **Where:** `quant_report` (src/model, host C, pure over two `Gguf`s) runs in osmos-api at startup on the model's
  headers (gguf_create: every shard's header, no data) - known while the engine loads, no protocol change.
  Best-effort, the operator's call: a report not read (a shard or the overlay missing, an overlay that does not fit) is
  said on stderr and its fields left out, and osmos-api serves on - the engine is the gate and refuses such a model
  itself. Refusing at startup was the first cut: CI fetches each model's first shard only (the tokenizer's), so every
  api test would have failed there. The engine sending the report over the protocol was the other option (one source,
  no second header read) - a protocol line, the fake engine scripting it, for no fewer failure modes.

### 0.22.3: osmos-evo-hy4 - Hy4-flash's evo pack on AngelSlim's Q3_K (design, 2026-12-02)

The operator's ask: Hy4-flash decodes slower than DeepSeek's evo on every single-stream bench (plain 17.8 vs 20.3,
session greedy 35.3 vs 42.8) though it is fully resident. Measured from the headers: Hy4 reads 10.46 GB a decode token
(dense 7.10, of it Q8_0 6.57; routed experts 2.62 - 16 of 512, Q4_K / Q3_K; head 0.74 - BF16: the engine never sets Hy4Options'
head_q8, only hy4_run's HEAD_Q8 does) against evo's 8.32 (dense 5.67, Q5_K by GPTQ; experts 2.19; head 0.46) - and already pulls more bandwidth (~186
vs ~169 GB/s). Bytes, not residency. So an evo pack, the 0.7.6 / 0.8.0 method on Hy4.

- **The bar (the operator):** KLD and top-1 against the BF16 release within noise of the stock Q3_K pack - not a
  trade. Scope: the dense matrices, the head and the routed experts.
- **The reference:** the release's own routed experts. ~/bench/hy4/bf16_2600.bin was not that (the reference's math
  run in BF16 on the GGUF's weights), and a Q8_0 reference GGUF (~156 GB of experts) does not fit beside the sums on
  either disk. So oracle/hy4_forward.py --release reads the release's BF16 experts in place off the archive drive
  (oracle/hy4_release.py: gate and up the first and second halves of experts.gate_up_proj - correlation 0.997 against
  AngelSlim's, interleaved ~0; down as stored); its dense weights AngelSlim's Q8_0 of the release, its head the
  release's BF16. --ids takes osmos's own ids (wiki10k in Hy4's ids, made by osmos's tokenizer: HF's ids on all
  47,078 tokens; the rig hold-out's first 8,192 tokens, its assistant rows by mask), --logp-out every row's
  log-probabilities for hy4_run NLL=1 REF= DUMP=.
- **The floor (phase 1, 64 ids):** osmos against the reference's math on the same GGUF weights - KL 0.102 with the
  served Q8_0 cache, **0.038 with an F32 cache** (top-1 87% / 95%); the stock pack against the release 0.193 either
  way (top-1 ~80%). candidates are scored with KV_F32=1: the cache is the same in every candidate, and the floor is
  then a fifth of the signal, not half.
- **What the sums need, one probe:** GPTQ wants each dense matrix's input's X^T X; an expert's requant its imatrix
  (each column's mean x^2 over the tokens routed to it) - for gate/up the routed latent (`rin`, every token, the
  route's picks), for down the swiglu rows (`eg_h`, an entry a token and expert). Hy4 has no probe; DeepSeek
  (forward_probe: step, layer, index, void *, n, ints) and Qwen (q4x_forward_probe: step, layer, float *, n) each have
  their own. A third shape is how duplication grows: one `OsmosProbe` (osmos/run/probe.h, DeepSeek's signature - the
  general one) for all three, Hy4's names its steps (`attn_x`, `attn_out_x`, `ffn_x`, `rin`, `route_idx`, `exp_h` with
  its entries' experts, `sh_x`, `head_x`). hy4_run's HESS= and IMATRIX= sum them (float64, runs add up), as ink2_run.
- **Dense:** GPTQ (gptq_cli, damp 0.01) of the attention's matrices, the shared expert, the dense FFN layers and the
  head (its 0.74 GB a token BF16 today; 11-19's load-time Q8_0 copy: 61.4 -> 58.8 ms a token) down to Q6_K and to Q5_K - from both sources, scored apart: the BF16 release, and the pack's own Q8_0 values
  (DeepSeek's lesson: the dense tuned to the quantized experts beat FP8's; on Hy4 Q8_0 is near-lossless, so it may
  not hold). Calibration: 32K tokens of the private rig set re-rendered with Hy4's template (as calib_rig_ink2.py).
- **Experts:** first price it - Q3_K and Q4_K decode cost the same per value (122.9 vs 128.6 us a 16-expert call,
  11-25), so fewer expert bytes may buy no time (evo-inkling-s: -20 GB, +11%). Measure ms a token by type at Hy4's
  shapes, then a sensitivity sweep by overlay (layer groups, kinds) from the BF16 release with our imatrix, as
  requant_ink2 - demote where it is free and pays, promote where a layer costs KL.
- **Price and ship:** KL / top-1 (wiki10k working rows, dev rows once, hold-out), the 1M needles, DFly2's acceptance,
  plain and drafted decode low-power A/B, session and agent benches; bake (gguf_assemble), delta (the patch), HF
  osmos-evo-hy4, an installer pack, the README's rows by one method.

#### 0.22.3: what was measured, what shipped (2026-12-02)

- **The reference and the score:** ten 4,096-token segments through the oracle --release (wiki10k's first 8,192
  tokens; four rig hold-out traces' first 8,192 each, scored on their assistant rows by mask), every candidate through
  hy4_run NLL=1 REF= DUMP= KV_F32=1, pooled wiki / hold-out, the paired difference a row against a base with a 64-row
  block bootstrap's SE. Stock against the release: wiki KL 0.3321 (top-1 82.2%), hold-out 0.0728 (92.2%) - at 4K the
  experts' error compounds: phase 1's 64 ids read 0.193.
- **The sums:** imatrix on 4 x 2,048 rig tokens (524,288 picks a layer; at most 3 experts of 512 never picked), the
  HESS sums in 11 layer passes (76 GB float64); GPTQ (damp 0.01) of the 447 dense matrices and the head from the pack's
  own values, ~40 min a type on the CPU beside the oracle.
- **Dense:** Q6_K (dense and head) - wiki +0.014 +- 0.010 (+4%), hold-out +0.001 +- 0.002: within noise of stock,
  1.81 GB a token less, plain decode 58.0 -> 50.5 ms. The head at Q6_K costs nothing over BF16 (the same pooled KL;
  its rows differ). **Q5_K dense is slower, not faster:** 57.2 ms against Q6_K's 51.4 with IQ4_XS experts (osmos's
  Q5_K matvec costs more a value than Q6_K's; the 0.7 GB fewer do not pay it back), and wiki KL +22% against Q6_K's.
  Not shipped.
- **Experts:** expert_bench (16 experts of 1536 x 1536, cold, F32 x): Q3_K 121-129 us, Q4_K 124-129, IQ4_XS 106-108 -
  but the engine's decode reads them through q8::gate_up_kernel / group_tok_kernel (int8 x), where Q3_K is 81 us,
  IQ4_XS 94, Q4_K 99. requant_exps (each expert from the release's BF16 with its own imatrix column, ggml's quantizer,
  ~3 s a tensor): the stock Q3_K gate/up's weighted error 0.021 -> IQ4_XS 0.0056 (3.7x less); on stock Q4_K slots
  IQ4_XS is 13-20% worse, our Q4_K ~ stock's. Scored: **A** (every expert IQ4_XS) wiki 0.2541 (-23.5%, top-1 +2.0 pp),
  hold-out 0.0556 (-24%, +1.2 pp); **B** (IQ4_XS only in the Q3_K slots) ties A (wiki -0.013 +- 0.009) at the same
  decode (51.3 ms both) and 3 GB more. **A shipped**: 85 GB resident (stock 84.5).
- **Drafted, priced:** HY4_PROFILE=2 on a drafted decode - a verify step (~12 tokens) 134.8 -> 133.2 ms: attention
  -3.2 (Q6_K dense), head -1.6, experts +1.9 (IQ4_XS on the int8 path, where the Q3_K it replaces was faster); the
  drafter's head + picks +1.9 ms a round (Q6_K's single-token head pass). A round costs the same; drafted speed
  follows acceptance, which follows the text: DFly2 pooled 36% vs stock 35% on three hy4_run prompts; session bench
  --fast drafted median 31.2 vs 34.0 tok/s (A answers step 2 otherwise), plain 19.2 vs 17.7; agent bench 12/12.
  The drafted gain left on the table is the int8 kernel's IQ4_XS cost - engine work, not a pack's.
- **Shipped as** a delta on AngelSlim's Q3_K in two parts (43.4 + 40.4 GB: the hub's 50 GB a file), gguf_assemble
  rebuilding A tensor for tensor (the same 128-token ids hash, 03909a00293b9341); mrsirg97-rgb/osmos-evo-hy4 with the
  Tencent Hy License. The 1M needles were not run for this pack.

## 0.23.0: MiniCPM5-15B-A2.5B (minicpm5) (design, 2026-12-03)

the operator's: OpenBMB's MiniCPM5-15B-A2.5B (openbmb/MiniCPM5-15B-A2.5B @7fb38b9, Apache-2.0, public 2026-12-03),
day 1 - 15B total, 2.5B active a token, 512K context, built for on-device agents. the box's shape: the whole model
resident with room to spare (Q8_0 16 GB, Q4_K_M 9 GB), so every byte a token reads is GPU memory's - the reads are
the speed. two packs, both OpenBMB's own GGUFs pinned (no delta): Q8_0 the quality pack, Q4_K_M the speed pack; and
OpenBMB's DSpark drafter, in this release. a new family: a minor version.

- **the files**: openbmb/MiniCPM5-15B-A2.5B-GGUF @9f0e57b - `-Q8_0.gguf` (15.97 GB), `-Q4_K_M.gguf` (9.12 GB; Q4_K,
  Q6_K for attn_v in 14 layers, ffn_down_exps / _shexp in 13 and the head), `-BF16.gguf` (30.0 GB, the KL reference
  only: kept on the archive drive). llama.cpp PR #32644 (= b12847)'s layout, `general.architecture` minicpm5_moe;
  attn_q and attn_gate already split from the checkpoint's interleaved q_proj (each head's 128 query rows, then its
  128 gate rows: conversion/minicpm.py). the drafter: openbmb/MiniCPM5-15B-A2.5B-DSpark-GGUF @fbb7871 (0.86 GB, BF16,
  `general.architecture` dflash, dflash.target_layers [2, 8, 14, 20, 26] - the checkpoint's [1, 7, 13, 19, 25] + 1).
  provenance: the Q8_0's and Q4_K_M's F32 tensors (norms, router, bias) against the BF16 GGUF's, bit for bit.
- **references**: transformers' modeling_minicpm5_moe.py (the model: it runs here - 30 GB BF16 on the CPU), vLLM's
  minicpm5_moe (#69127) and qwen3_dspark, SGLang's (#52071), llama.cpp b12847 - read, not run, in
  ~/bench/minicpm5/ref; they agree on every point below. the oracle: oracle/mc5_forward.py, torch F32 on a
  GGUF's dequantized weights (the house's shape, hy4_forward.py's), a whole sequence and each piece on fixed inputs;
  KL / top-1 against the BF16 GGUF's run, and the transformers model on the release's safetensors once, a check of
  the oracle itself.
- **the backbone** (28 layers, D 2048, vocab 130,560, rms eps 1e-6, untied head, no MiniCPM scaling - no scale_emb,
  scale_depth or dim_model_base: checked in all four references):
  - attention (every layer the same): rms(h) -> q [32 x 128], gate [4096], k, v [2 x 128]; NeoX rope (rotate-half,
    all 128 dims, base 5e6, no scaling); no q/k norm, no bias, no sink, no window; softmax(q k / sqrt(128)), 16 query
    heads a KV head; the output [4096] times sigmoid(gate), elementwise, then attn_output. the GGUF's gate its own
    matrix (attn_gate): q4x_qk's narrow head (128, LFM3's) with the gate apart, the core's value gate (q35's), less
    the q/k norms.
  - layer 0: SwiGLU 8,192. layers 1-27: the router F32 on the normed input, sigmoid, + exp_probs_b to choose 16 of
    160 (ties the lower expert), the weights the chosen sigmoids normalized (+1e-20) x 3.66; 16 SwiGLU experts of 512
    plus one shared (512, ungated, unscaled), summed. Hy4's MoE less its latent projections.
- **the reads a token** (decode, Q8_0 / Q4_K_M, from the types): attention 734M parameters (q and gate 470M of it),
  routed experts 1.36B, layer 0 + shared 135M, head 267M: ~2.65 GB / ~1.5 GB - ~75 / ~130 tok/s at 200 GB/s, an
  estimate to measure. the attention is a third of a token; a drafted round's verify is the experts': 8 rows pick
  16 of 160 each, ~57% of a layer's experts if picks were independent (~8 GB at Q8_0) - so a round reads ~4x a
  plain token, and drafting pays only past ~4 tokens a round. measured before the drafter's default is set (the
  draft length policy deterministic, frozen from the measurement: 0.20.0's rule).
- **a sequence's state**: 28 layers x 2 heads x 128, K and V, Q8_0 rows in the paged pool: ~15.2 KB a token, 512K
  ~7.8 GB. rollback by position (no state but the KV).
- **the tokenizer**: gpt2 byte-level BPE (129,794 merges), pre `minicpm5`: the digits split 1-3, then the cl100k
  expression over each piece (tokenizer.json) - pretok_llama3's, which already splits digits 1-3; whether the two
  are the same split is the fixtures' to prove (tools/gen_tok_fixtures.py, the HF tokenizer's ids), else a split of
  its own. BOS 0 once (the template writes it; the GGUF's add_bos must not add a second); stop on `</s>` (1) and
  `<|im_end|>` (130073) - the GGUF names only 1.
- **the dialect** (the release repo's chat_template.jinja is the truth; the GGUF's embedded copy differs - its
  generation prompt and tool-call checks): ChatML, `<think>` (ids 8 / 9, one token each), the generation prompt
  `<|im_start|>assistant\n<think>\n` (thinking off: an empty think block), past turns' thinking kept; tools in the
  system turn as `<tools>` JSON lines; a call `<function name="f"><param name="p">v</param></function>` (a value with
  `<`, `&` or a newline in CDATA; non-strings JSON), several on lines of their own; results as `<tool_response>`
  blocks in one user turn. new: chat_mc5.c / _parse.c, request_mc5.c, a kDialects row; the ChatML pieces
  shared with qwen's where the bytes are the same. efforts: thinking on / off (no levels). from the first run its
  calls go through session bench and agent bench, held to the record OpenBMB's preview set here (0 malformed in 69).
- **the drafter (DSpark)**: 5 Qwen3 layers (D 2048, 32 / 2 heads of 128, q/k norms, NeoX rope base 5e6, SwiGLU
  8,192), the target's embedding and head borrowed. a committed token's features: the residual after target layers
  1, 7, 13, 19, 25, concatenated (10,240) -> fc -> rms (hidden_norm) -> each layer's k (normed, roped) and v. a round:
  [anchor, mask (id 5) x 6] at the next positions, not causal, attending the context and the block; output norm;
  the head at all 7 places; a rank-256 markov term chained place to place (base_i + W2 W1[prev_i], prev_0 the anchor,
  prev_{i+1} the pick) - DFlash2's selector's pairwise term with its hidden projection taken out (its pred[prev] .
  hp . succ[c], hp 1: W1 the pred rows, W2 the succ); a confidence head sigmoid(proj [h_i ; W1[prev_i]] + b). the shared DFlash core (q4x, ink2,
  lfm3's) carries it, extended, not copied: its dynamic convolutions optional (roles absent), DSpark's markov chain
  and confidence head as the core's second head mode (DeepSeek's cut rule where the maths is the same). two choices
  to measure, not assume: the markov term over the whole vocabulary (W2 read 7 times a round, 67 MB BF16) or the
  selector's way (the head's top 16 a place rescored - DFlash2's) - drafts agreeing with the reference's, tokens a
  round; and the context ring's window (the core's <= 8,192; the reference attends the whole context) - acceptance
  against the full-context reference on long agent contexts.
- **the kernels**: reused - mv / mm (Q8_0, Q4_K, Q6_K), the attention core (its heads block: head 128, 16 a KV head,
  the value gate), q35's q/k pass and rope, the paged KV, the router (sigmoid + bias), Hy4's expert dispatch (the
  whole set resident: no membrane needed at these sizes, its path kept for small budgets), SwiGLU, argmax / top,
  the DFlash core. extended - q35's q/k pass with no norms (null = none; q35 / lfm3 bit for bit unchanged), the
  DFlash core's heads (above). new - none expected; a kernel turns up only if the A/B says so.
- **the shape**: the family `mc5` (the house's short ids: hy4, ink2, q35, lfm3) - src/mc5/ and include/osmos/mc5/
  (geometry, roles, forward), hip_engine_mc5.c in the families table, the chat mchat_* (chat_mc5.h); the dialect
  and the rig rows named minicpm5; q35's attention and Hy4's MoE called, not branched into; every allocation through the ledger,
  options not env knobs, files under ~300 lines (0.16.0's rules).
- **out of scope for 0.23.0**: BF16 weights (no BF16 expert kernels; the GGUF is the reference only), an evo pack of
  our own (GPTQ / imatrix work on the release: later, as osmos-evo-hy4 was), the SFT / base checkpoints, MiniCPM5-2B
  and -1B (each a pack later if wanted - same family), the NPU.
- **the order** (tests first, each seen to fail): provenance (F32 tensors bit for bit); geometry and roles - every
  tensor a role, a broken copy refused; tokenizer and chat fixtures (HF's, byte for byte); q35's q/k pass with no
  norms against the oracle; attention, MoE, the dense layer, each against the oracle by the piece; the forward
  (KL / top-1 at 2K and 32K against the BF16 run; split steps and rollback bit for bit); the engine (osmos-serve
  --budget auto, the shared engine tests over small_packs.h with Q4_K_M added, test_api's dialect cases); the
  drafter against its oracle (oracle/mc5_dspark.py: drafts and confidences on fixed features), drafted ==
  plain bit for bit, sampled too; then the packs (packs.json, gpu_gib, the rig rows), the gate, the numbers.
- **done when**: both packs install and serve; the forward's KL against BF16 stated (Q8_0 and Q4_K_M, wiki and the
  agent hold-out, the 0.21.2 method) and llama.cpp's on the same GGUF no better; drafted == plain; tool calls
  through session and agent bench with no malformed call; README / CHANGELOG with numbers measured at low-power.

### 0.23.0 step 2: the forward, against transformers' (measured, 2026-12-03, low-power)

src/mc5: the dense tensors uploaded, the routed experts behind the membrane (whole at Q4_K_M: route_tok's tables), one
attention core for every layer (GQA 32 / 2 over the paged Q8_0 rows, the value gate - one kernel for a prompt and a
decode: 16 query heads a key head is past the decode-apart kernels' groups), q4x_qk's narrow head with no norms, Hy4's
MoE dispatch without the latent (the router F32 on the matvec in both maths), ops_add then ops_rms between blocks (no
post-norm: no fused kernel takes it - a later launch saving). the reference oracle/mc5_forward.py (transformers 5.25.1's
modeling_minicpm5_moe.py, a layer at a time, F32 on the GGUF's values, K and V through Q8_0):

- **each layer on osmos's own input** (--check-layer, the decode's math on 64 ids, layers 0, 1, 2, 5, 13, 27): within
  6.6e-4 of the largest, no row past 1e-3 - the attention kernel's f16 products (row 0 attends itself alone: its output
  V rounded, 4.7e-4). no layer's maths off.
- **the logits** (the last 64 rows): a read 64 ids KL mean 2.2e-3, max 0.019, top-1 63 / 64; 2,048 ids 4.1e-3, 0.030,
  62 / 64; a decode's 2.8e-3 / 4.3e-3, max 0.015 / 0.049, 62 / 63. the spread a MoE's: 27 layers of top-16 of 160 flip
  near-ties, every later row moved (Hy4's the same; its read 0.019 - 0.33). test_mc5_forward_gpu's bounds twice these.
- **mutations**: the shared expert dropped - KL mean 10.5, top-1 0 / 64; q and its gate swapped - 9.3, 0 / 64. the
  bounds 1,000x below a wrong term.
- the bits: three read steps the one step's, two sequences in a step each its own, a rollback, a state saved and
  loaded, a mark - each bit for bit.
- later, measured first: a decode attention kernel at 16 a key head (its F32 products: the f16 rounding gone, and its
  speed), the residual add fused with the next norm.

### 0.23.0 step 3: DSpark on the DFlash core (measured, 2026-12-03, low-power)

the shared core (src/dflash/hip_dflash_core.c) takes DSpark beside DFlash2: no convolutions (a Qwen3 block: plain_layer),
the head at every block place from the anchor's, the markov chain over the whole vocabulary on the GPU - place i's
logits plus W2 W1[prev] (prev the anchor, then the pick before: the gathered row the next place's input, no host
round trip), its argmax the pick - and the confidence head as two F32 dots (h_i, the markov row) plus the bias, its
sigmoid on the host over the block's 7. the drafter's own BF16 values (the matvec and the row gather read BF16: no
conversion; its Q8_0 copy a later A/B, half its reads). its window 8,192 (Q4X_DFLASH_WINDOW_MAX; Mc5Options'
dspark_window), the reference's whole context: measured below on contexts under it.

- **the reference** (oracle/mc5_dspark.py: vLLM's / llama.cpp's math in F32 on the drafter's values, fed transformers'
  target hidden states): on wiki text 0.60 drafts accepted a round (its spacing not the drafter's data); on the model's
  own greedy answer (a hash-map explanation and code, 948 ids, 114 rounds) 3.85 a round over the whole vocabulary,
  3.61 over the head's top 16 rescored (q4x_df_select's way) - the whole vocabulary taken: the reference's chain, +0.24
  a round for ~250 MB of W2 reads a round against a verify's ~5-8 GB.
- **osmos against it** (test_mc5_dspark_gpu): the picks the reference's 752 of 798 (0.942), accepted 3.94 a round (the
  reference's 3.85), confidences within 0.040 where the chains agree; a round after a seed rolled back the same bits.
  mutations: the markov term dropped - 0.467, 1.89 a round; the taps a layer late - 0.617, 3.03.
- **through the engine** (test_mc5_draft_gpu): 96 tokens drafted the bits of plain greedy, 4.52 tokens a round, at the
  engine's floors and at none.
- **end to end** (osmos-api, Q4_K_M at 512K, the same 900-token greedy answer, its text the same): plain 67.6 / 68.2
  tok/s, DSpark 97.3 / 94.1 - 1.4x. drafting pays at 4.5 tokens a round: the design's estimate (a round ~4x a plain
  token's reads) held - the verify's 8 rows share more experts than independent picks would.

### 0.23.0 step 4: speed, first pass (measured, 2026-12-03, low-power, Q4_K_M unless named)

the GPU's own times read 0 on this box (rocprofv3's durations, hipEventElapsedTime alike), so MC5_PROFILE=2 times each
part to a stream sync (Hy4's way: each part's sync in it) and the A/Bs are wall times. a decode token's bytes, from the
types: ~1.4 ms of attention projections, 0.66 the output, 4.2 the routed experts (Q4_K_M's Q6_K downs), 0.25 shared,
0.18 the router, 1.1 the head - ~7.8 ms at 200 GB/s; ~754 launches a token.

- **decode attention apart**: attn_q35's decode kernel instanced at 16 query heads a key head (the narrow head alone:
  the wide head's 16 x 8 values a lane would spill) - its F32 products, its keys over warps; the prompt keeps the matrix
  cores'. plain 13.43 -> 13.30 ms (a short context: attention small); the decode's KL against the reference 4.3e-3 ->
  3.0e-3 (the f16 products gone). test_attn_core_apart_gpu takes the shape (paged == contiguous).
- **launches**: q, gate, k, v one joint a type (mv_joint: Q4_K_M's v Q6_K in 14 layers its own run), the shared expert's
  (and the dense layer's) gate and up one; the residual's add and the next norm one launch (ops_rms_add_rms with no
  post-norm: w_post NULL, y as it is - the other families' bits unchanged); the routed sum straight into y. 13.30 ->
  12.85 ms (77.8 tok/s; Q8_0 16.41, 60.9).
- **the drafter's Q8_0 copy** (Mc5Options' dspark_q8, the engine's default): its matrices and markov rows rounded at
  load (q4x_kv_put's quantize_row_q8_0 on the GPU, the BF16 freed; the confidence head kept BF16) - a draft 11.05 ->
  7.04 ms; against the reference the picks 0.950 (BF16's 0.942), 3.96 a round (3.94): no loss.
- **a round**: a draft 7.0 ms, a verify of 8 tokens 30.8 (a plain token 12.7) - 37.9 ms for ~4.5 tokens.
- **end to end** (osmos-api at 512K, the same 900-token greedy answer, plain's and DSpark's the same text): plain 76.9 /
  76.8 tok/s (was 67.6), DSpark 117.4 / 114.6 (was 97.3 / 94.1).
- left, measured first: the verify (8 rows' experts: 2.4x a plain token's time), the experts' kernel at 16 picks of
  512-wide experts (~76% of their bytes' time), the drafter's draft_all in one pass for several lanes.

### 0.23.0 step 5: long horizons - decode at depth on the matrix cores (measured, 2026-12-03, low-power, Q4_K_M)

the operator saw a 32K prefill at half the short one's rate. measured by depth (a 2,048-token prompt chunk before it,
a decode token there): 2K 886 ms / 14.7 ms, 8K 1,358 / 21.3, 32K 3,513 / 38.2, 64K 6,236 / 59.1 - decode +0.7 ms a 1K
keys against the cache's ~0.08 (1 GB at 64K, ~5 ms).

- **decode**: attn_q35's decode at 16 query heads a key head is instruction-bound (a lane 4 of a key's 128 dims: every
  (head, key) its 5 shuffles and its exps) - its 16 heads split over 4 blocks of 4 (the same bits) bought 65.5 -> 52.6
  ms at 64K, not enough. the matrix cores' chunk path (fa_kernel: a block one token's 16 heads - a WMMA's 16 rows -
  over a 128-key chunk, ~1,000 blocks at 64K) wins at every depth: MiniCPM5's decode core is the prompt core's desc
  with a window the whole context (no key excluded: the dense maths; the chunk path, not the spans) - 2K 11.9 ms, 8K
  12.8, 32K 20.6, 64K 32.1 (was 14.7 / 21.3 / 38.2 / 59.1). the decode's KL against the reference 3.8e-3 (its f16
  products; the bound 0.01); drafted == plain, 5.0 tokens a round. attn_q35's 16 instance not kept (no user).
- **prefill at depth**: the spans' kernel at 16 waves when 16 query heads a key head (16 tokens a step's keys, not 8;
  LFM3's 8 unchanged): 64K's chunk 6,236 -> 5,793 ms - the keys' re-reads were not the cost. dense attention is the
  work itself: a 2,048-token chunk at 64K ~6e13 FLOPs over 28 layers, ~1 s at the matrix cores' peak - the kernel at
  ~25% of it. what is left: the kernel nearer its peak (2-3x at most), or a sparse read (LSA: maps the model has none
  of yet) - later work, stated in the README.

### 0.23.0 step 6: the prompt's attention at depth (measured, 2026-12-03, low-power, Q4_K_M)

the operator would not release with the 64K chunk at 15% of the 2K one's rate. measured first, not guessed: the GPU's
timestamps read 0 here, so a microbenchmark (~/bench/minicpm5/attn_bench.hip: one layer's span path, a 2,048-token
chunk at a depth, wall time to a sync, the output's FNV) and the ISA's instruction counts; the peaks measured
(~/bench/minicpm5/wmma_peak.hip, wmma_lds.hip): the WMMA's 48 TFLOPS from registers, 40 with an operand from the LDS.
the kernel was at 13.5 - a step's 32 keys ~1,470 instructions a wave, 32 of them WMMAs.

what paid (a layer at 64K, the engine's paged cache; each the same bits unless said):
- the row max and sum by DPP row_xmask (port.h's osmos_row_max / osmos_row_sum: __shfl_xor's ds_bpermute ran through
  the LDS pipe the WMMAs' operands share; every kernel using them, the same lanes so the same bits): -4%.
- MiniCPM5's 16-wave instance: native exp2 (log2(e) folded into the scale; KL to the old kernel 1.2e-3 at 32K on real
  text, the two maths' own spread ~4e-3), spans of 8,192 keys (32 partial rows a token at 64K the merge's 1 GB a layer
  - the parallelism of 2,048-key spans not needed at a prompt's chunk; 64 tokens at 64K no slower), pieces of 1,024
  tokens: 160 -> 114 ms.
- a row a pass leaves gets P 0 and alpha 1 (no O selects: x 1 and + 0 exact): -6%.
- **transposed** (fa_span_t_kernel): S^T = K Q^T, O^T = V^T P^T - a lane a query row, the row's max and sum its
  registers' and one permlanex16, P^T the next WMMA's B operand straight from registers (no LDS, no wave barrier),
  the softmax's state a scalar a lane. 254 -> 209 VGPRs (occupancy 5 -> 7); the outputs 6e-8 relative of the old.
- O's rescale skipped when no row's max moved (most steps on real text: the sinks): bigger on the model than here.
- a step every row is past unmasked (a wave-uniform branch); P^T's halves by v_perm with a lane's selector.
- the page looked up once a step (its 32 keys within one 512-key page: a scalar load), not a lookup a thread a key:
  the paged cache's cost ~10% -> ~3%.

tried, not kept (each A/B back to back - the GPU drifted ~10% over the afternoon; an A/B against an earlier number
misleads): Q in LDS (the compiler spends the freed registers; occupancy no higher, slower), 64-key steps (spills),
double-buffered K/V (registers: occupancy 7 -> 6), four QK chains (no latency to hide), 8-wave blocks (the same),
packed-f16 dequant (the compiler's own already f16: 25% slower), 64 keys staged a barrier pair (occupancy 6),
4,096-token steps (the matrices already full at 2,048: within 2%).

where it stands: the kernel 85 ms a layer at 64K (paged), ~25 TFLOPS; the WMMAs alone from the LDS ~54 ms - the rest
the ALU work beside them (on RDNA the WMMA shares the VALU: nothing overlaps it), and every remaining idea adds state
past 214 VGPRs (7 waves a SIMD). frozen here. the model, a 2,048-token chunk at a depth (prefill tok/s / decode):

| depth | before (low-power) | now (low-power) | now (performance) |
| --- | ---: | ---: | ---: |
| 2K | 2,283 / 68 | 2,407 / 84 | 2,791 / 84 |
| 8K | 1,506 / 47 | 2,028 / 78 | 2,245 / 79 |
| 16K | 1,011 / - | 1,472 / 65 | 1,679 / 66 |
| 32K | 631 / 26 | 1,013 / 49 | 1,160 / 52 |
| 64K | 354 / 17 | 631 / 31 | 718 / 34 |

flat at depth is LSA's (a trained indexer, MiniCPM5's 16 query heads a key head in the list kernels) - a later release.

### 0.23.0 step 7: the packs against the release (measured, 2026-12-03)

the reference: oracle/mc5_forward.py --logp-out on the BF16 GGUF (/media/sirg/Extreme/osmos-archive/minicpm5-bf16: the
release's values; F32 arithmetic, eager attention and experts, no KV rounding), ~100 s a 4,096-token segment on the CPU.
the text as Hy4's (0.22.2): wiki10k [0, 4096) and [4096, 8192) in MiniCPM5's ids (BOS 0), and the four hold-out
sessions (the same as Hy4's, rendered with MiniCPM5's template by ~/bench/minicpm5/eval/rig_holdout_mc5.py, local
only) - each one's first 8,192 tokens as two segments, a mask 1 for the assistant's (after <|im_start|>assistant,
through <|im_end|>). the run: tools/bench/ekld (REF, DUMP: the engine's decode math, steps of 512 - a family keeps at
most a round's 576 rows), the masks applied after (~/bench/minicpm5/eval/kl_summary.py).

| pack | wiki KLD | +- | median | p99 | top-1 | ppl | hold-out KLD | +- | top-1 | ppl |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Q8_0 | 0.0047 | 0.0001 | 0.0024 | 0.036 | 96.89% | 9.258 | 0.0063 | 0.0001 | 96.66% | 4.683 |
| Q4_K_M | 0.0400 | 0.0009 | 0.0239 | 0.281 | 90.70% | 9.455 | 0.0458 | 0.0008 | 90.69% | 4.813 |

(8,190 wiki rows, 11,138 assistant rows.) Q8_0's includes osmos's own arithmetic (f16 activations into the matrices, the
Q8_0 cache): the weights' share smaller still.

**a hold-out's other rows** (the user's and the tools' text, not scored): Q8_0 there 0.03-0.77 a segment, p99 to 11
nats - rows inside tool output where both models price the true token at ~12 nats and both guess <think>. the control:
the reference itself with K and V through Q8_0 (--kv-q8) sits 0.55 from the plain one on hold1_0 (546 rows past a nat;
osmos's 0.77, 703), the two per row correlated 0.56 - the Q8_0 cache's rounding moving a confused row's mass, every
pack's cache, not this forward. the assistant's rows do not see it (0.0063).

### 0.23.1: MiniCPM5 long-context needle audit & KFD blocking-sync wait hardening (2026-12-04)

**MiniCPM5 multi-needle recall across depth** (`needle.py`, 10 planted codes at 5%..95% + 1 unplanted negative control
`Harbor`, seed 7; filler `calib16k-text.txt` + `wiki10k_text.txt`, ~61K tok cycled, plus non-repeating
`calibration3.txt` at 256K):

| run | engine / KV | prompt tok | planted | unplanted | decode tok/s | notes |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| 32K default (`T=1.0`) | osmos (`Q8_0`) | 34,662 | **10/10** | 1/1 | 49.66 | clean |
| 128K default (`T=1.0`) | osmos (`Q8_0`) | 131,656 | **10/10** | 1/1 | 37.36 | clean |
| 256K default (`T=1.0`) | osmos (`Q8_0`) | 264,183 | 0/10 | 0/1 | 60.58 | hit 4,096-tok cap looping on hallucinated "project Harp" (8 codes recalled before loop) |
| 256K greedy (`T=0`) | osmos (`Q8_0`) | 264,183 | **5/10** | 1/1 | 55.48 | exact at 45%-95% (`Meridian`..`Granite`, <=145K dist); Saffron+Cobalt blended (`8HT9V2SE`) |
| 256K distinct default (`T=1.0`) | osmos (`Q8_0`) | 256,538 | **5/10** | 1/1 | 62.34 | non-repeating `calibration3.txt` (exact up to 192K dist, formatted `PROJECT: Name \| CODE`); greedy looped |
| 256K default (`T=1.0`) | `llama-server` (`F16`) | 264,183 | 0/10 | 0/1 | 20.69 | 24.3 min prefill (vs osmos ~9 min); hit 4,096-tok cap looping, same Saffron+Cobalt blend (`8HT75V2SE`) |
| 256K greedy (`T=0`) | `llama-server` (`F16`) | 264,183 | 0/10 | 0/1 | 20.69 | degenerated into `= = = =` loop at 4,096 tok; only Cobalt/Falcon + `8HT75V2SE` recalled |
| 502K default / greedy (`spec=1`) | osmos (`Q8_0`) | 501,943 | 1/10 | 1/1 (0/1 greedy) | 37.9 / 42.9 | `Granite` (95%, 25K dist) exact; Willow/Falcon recalled & blended (`H60UVW53`) |
| 502K greedy (`spec=0`) | osmos (`Q8_0`) | 501,943 | 1/10 | — | 14.7 | 100% character-for-character identical to `spec=1` (256-tok check on saved slot) |

engine & KV isolation checks (all clean):
- saved 502K KV slot (`slot-34fc54fb3f69fd95`, 28 layers x 501,942 positions): 0 NaNs, 0 Infs, 0 zero scales; 0 byte
  diffs against the 256K slot on the shared `[0, 14265)` prefix; layer 0 identical tokens at `pos=500` vs `pos=496,471`
  give `V rel_err = 0.000000` and F64 inverse-RoPE `K rel_err = 0.0088` (Q8_0 quantization floor); all 10 planted
  needles match the 128K slot (`L0_err = 0`, `L27 cos 0.941-0.997`, final prompt token `L27 cos = 0.9983`).
- GPU attention against F64: `test_attn_dec16_gpu` (85/85), `test_attn_span16_gpu` (38/38 up to 41K keys, worst
  `0.000938`), `test_attn_deep16_gpu` (26/26 up to 501K keys, worst `0.000897`, decode vs read `1.66e-5` at 501K).
- conclusion: the 256K/502K recall dropoff is MiniCPM5-15B-A2.5B itself (independent `llama-server` with F16 KV fails
  the same 264K prompt worse at 0/10 default & 0/10 greedy, matching OpenBMB's model card: 128K long-context RL &
  LongBench v2 / GraphWalks 128K evals with plain unscaled RoPE `rope_theta = 5e6`, `rope_scaling = null`, despite
  `max_position_embeddings = 524288`).

**256K concurrent-HIP hang & KFD blocking-sync wait hardening (`gpu_event_wait` / `gpu_stream_wait`):**
- incident (`api-nd256.log` + concurrent `api16k-he2.log`): while sharing the GPU with an 8-lane HumanEval run (`he2`),
  `needle256` stalled for **1,283.1 s** (21m 23s) on chunk `[253,952, 258,048)` (entered at `01:07:47`, both
  `mc5_step_read` and the first `mc5_dspark_seed` waiting via `gpu_stream_wait(..., false)` -> `hipStreamSynchronize`
  under `hipDeviceScheduleBlockingSync`). at the exact second `needle256` entered that wait (`01:07:47`, `he2` req
  71 -> 72), `he2` prompt latency dropped from `2.0-3.8 s` to `0.1-0.2 s` and stayed there until `he2` exited at
  `01:19:40` - proving `needle256`'s GPU queue was 100% idle immediately, yet `needle256` remained blocked for another
  9.5 min after `he2` exited before waking at `01:29:10` and completing the remaining chunks cleanly.
- cause (inferred from the timing, not traced in the driver): ROCm/KFD `hipDeviceScheduleBlockingSync`
  (`AMDKFD_IOC_WAIT_EVENTS`) losing its wakeup under concurrent HIP processes. a second 256K stall, caught live with
  `rocgdb`, sat in the same kind of wait inside ROCr itself: `InterruptSignal::WaitRelaxed` under
  `BlitKernel::SubmitLinearCopyCommand` <- `hsa_executable_freeze` (a lazily loaded code object's copy, at the first
  DSpark seed's `q4x_df_rope` launch) - a wait no engine change reaches.
- fix (`include/osmos/run/gpu.h`, `src/run/hip_gpu.c`, `src/ds4/hip_ds4_wait.c`, `src/hy4/hip_hy4_step.c`): added
  `gpu_event_wait(ev, spin)` and updated `gpu_stream_wait(ev, stream, false)` to record `ev` and poll `hipEventQuery`
  (userspace HSA signal read, never entering KFD `WAIT_EVENTS`) with bounded `nanosleep` backoff (`50 us` doubling to
  `1 ms`), the first 50 us polled; `gpu_stream_drain(stream)` the same on `hipStreamQuery` (hipStreamSynchronize's
  wait, no event: a first version recorded one per drain - `kept_greedy`'s per-step pick - and cost osmos1.7b's
  decode 2%, 102.5 -> 100.4 tok/s at low-power, gone with the query). every
  stream and event wait in `src/` goes through them (45 sites: every family's step, draft, LSA close, state load,
  teardown; DS4's `fwd_wait` / `fwd_settle`; Hy4's step drain, which now spins on a decode step as DS4's and
  MiniCPM5's do). left on the runtime: `hipDeviceSynchronize` (no event to poll: failed-step drains, profiling,
  load-time work) and ROCr's internal waits.
- verified: `test_sleep_gpu` (`gpu_stream_wait(sleep)` **3.5 ms CPU on a 301 ms kernel = 1%**, vs `hipStreamSynchronize`
  6.7 ms = 2%; `spin` 99%), `test_wait_gpu` on DeepSeek-V4.1-Flash (**1% CPU** on a 16,145 ms 2,048-tok prompt step,
  **59%** on 32 decode steps), and a 3-process concurrent HIP stress test (`0.33%-1.00%` CPU across all 3 processes,
  max step within 2 ms of kernel duration, 0 stalls).

### 0.24.0: Qwen4-35B-A3B (`qwen4exp`), external Engram, inline MTP, and pure `q35` removal (2026-12-04)

**architecture & differences from Qwen3.8-Flash-Next (`src/q4x/`):**
- same `qwen4exp` architecture (`3:1` Gated DeltaNet + QSA block-sparse attention, 4-stream hyper-connections, layer-1
  PLE Engram, MTP next-token head), sized at 40 backbone layers (`10 x (3 DeltaNet + 1 QSA)`) + 1 inline MTP layer
  (`blk.40`, `nextn_predict_layers = 1`), `D = 2048`, `hc = 4`, `hc_rank = 256`, `H = 16`, `KV = 2`, `head_dim = 256`,
  `rope_dim = 64` (`[11, 11, 10, 0]`, `freq_base = 1e7`), QSA `4 x 128` (`compress_ratio = 4`, `top_k = 2048`),
  DeltaNet `16 x 128` K / `32 x 128` V (`inner = 4096`), `256` routed + `1` shared expert (`ff = 512`, `K = 8`),
  PLE `(128, 160003584)` (`ngram = 3`, `8` heads/ngram = `16 x 128 = 2048`), native **1M** (`1,048,576`) context.
- fused Qwen4 matrices (`hc_{attn,ffn}_down_inject`: `[down (r); inject (hc)]`, `attn_qkv_gate`: `[qkv (ch); gate (in)]`,
  `ssm_beta_alpha`: `[beta (vh); alpha (vh)]`) accepted beside Qwen3.8's split tensors via `Pair` in `src/q4x/weights.c`
  and row-offset slicing (`dev_at`) in `src/q4x/hip_q4x_layers.c`, matching `llama.cpp`'s `qwen4exp.cpp`.
- quant & row-decode support: `q4x_rows` extended to `Q5_1`, `Q4_K`, `Q5_K`, `BF16` (`Q4X_ROWS_TYPES`, bit-exact
  against `quant_dequant` in `test_qtype_gpu`), `Q5_K` added to `QTYPE_EMBED` (`token_embd.weight` in `UD-Q4_K_M`),
  and `ple_conv1d.weight` (`F16`/`BF16`) widened once at load to F32 (`q4x_ple_conv`).
- external Engram (`--engram`, `osmos.json` `"engram"`, `q4x_weights_create_with`, `quant_report_with`) falls back to
  shard 1 alone (`gguf_header`) when shard 2 (`-00002-of-00002`) is absent; inline MTP activates via `--dspark inline`
  (or model path) without uploading `blk.40` when unused, and standalone Q8_0 MTP files carrying redundant
  `token_embd`/`output` copies are validated and skipped at upload.
- `qwen4` tokenizer (`src/text/tokenizer.c`): `pretok_split_qwen35` + `ignore_merges = true` — **10,424 / 10,424**
  tokens of `DESIGN.md` bit-for-bit identical to `llama_tokenize`. Chat dialect (`src/text/chat_qwen4.c`,
  `tests/test_chat_qwen4.c`): leading effort system turn (`xhigh` / `high` / `low` / `off`, mapping `none` -> `off`),
  verbatim user system turns, `<|im_start|>tool` turns reordered by `tool_call_id`, `preserve_thinking` on by default.
- pure `q35` removed (`src/q35/`, `include/osmos/q35/`, `src/run/hip_engine_q35.c`, `tests/gpu/test_q35_*`,
  `tools/convert/q35_ref.py`); shared `attn_core_q35.h` / `q35_ops.h` kept for `lfm3`.

**fidelity vs `llama.cpp` (`LLM_ARCH_QWEN4EXP`, `UD-Q4_K_M`, 4,096 tokens of `DESIGN.md`, `KV=q8_0`, step 512):**
- `llama.cpp` (`llama_ref`, `NGL=99 KV=q8_0`): PPL **7.2694** (mean log-prob `-1.98367`).
- `osmos` (`q4x_kld`): PPL **7.2423** (`-1.97994`), KL mean **0.025209**, median **0.010124**, p99 **0.190343**,
  top-1 agreement **92.38%** — flat before and after QSA engages at 2,048 tokens (`[0, 512)` 0.0316 / 93.4%,
  `[512, 2048)` 0.0242 / 92.7%, `[2048, 3072)` 0.0223 / 90.9%, `[3072, 4095)` 0.0265 / 92.9%).
- `q4x_kld` with `ENGRAM=BF16 STREAM=1`: PPL **7.2576** (`-1.98205`).

**Engram & MTP ablation (`UD-Q4_K_M`, 1K prompt / 256 decode, Strix Halo `performance`):**
- active backbone traffic is **3.190 GB/tok** (`1,077.7 MB` Q8_0 DeltaNet, `629.7 MB` 8/256 routed experts, `540.3 MB`
  Q8_0 `output.weight`, `366.4 MB` Q8_0 HC mixers, `315.9 MB` attention+indexer, `134.0 MB` shared expert) + ~126 MB
  DeltaNet state R/W (~3.32 GB/tok -> ~64 tok/s theoretical roof at 212 GB/s; plain decode hits 70% of roof).

| config | load | pp1024 | dec256 | acceptance | hash |
| --- | ---: | ---: | ---: | ---: | --- |
| `IQ4_NL` plain | 6.5 s | 1,402.1 t/s | 45.1 t/s | — | `8beee394a362888a` |
| `IQ4_NL` inline MTP (`Q5_K`) | 6.6 s | 1,335.3 t/s | 61.9 t/s | 122/225 (54.2%) | `8beee394a362888a` |
| `IQ4_NL` standalone MTP (`Q8_0`) | 6.8 s | 1,321.4 t/s | 62.4 t/s | 123/224 (54.9%) | `8beee394a362888a` |
| `BF16` resident plain | 15.0 s | 1,385.9 t/s | 45.1 t/s | — | `22ca959a5461c5f1` |
| `BF16` resident inline MTP | 13.4 s | 1,318.1 t/s | 65.5 t/s | 129/207 (62.3%) | `22ca959a5461c5f1` |
| `BF16` resident standalone `Q8_0` MTP | 13.9 s | 1,307.6 t/s | 65.0 t/s | 129/212 (60.8%) | `22ca959a5461c5f1` |
| **`BF16` `--stream-ngram` inline MTP** | **4.8 s** | **1,334.8 t/s** | **65.2 t/s** | **129/207 (62.3%)** | `22ca959a5461c5f1` |

why the shipped pack (`qwen4-35b-a3b`) streams `BF16` Engram and uses inline `Q5_K` MTP: lossless `BF16` lifts MTP
acceptance by +8 pts (`54.2% -> 62.3%`, `61.9 -> 65.5 tok/s`); `--stream-ngram` saves 41 GB of RAM/VRAM and cuts cold
load from 13.4 s to 4.8 s at identical speed and bit-exact output; inline `Q5_K` MTP beats standalone `Q8_0` MTP with
no extra 2 GB file. `int8` decode beats `--no-int8` (`44.6 / 60.2` vs `42.8 / 57.1 tok/s`). at 1M native context:
`39.14 GiB` resident (`70.49 GiB` free; 1M KV pool `13.06 GiB`), `21.88 GiB` minimum streamed (`gpu_gib: 22`).

**shipped pack benchmarks (Strix Halo 128 GB, `performance`, 0 hash diffs across all runs):**
- **depth sweep (`max_context=1048576`):** `4K / 16K / 32K / 64K / 128K / 256K` prefill **1,385.5 / 1,300.8 / 1,271.7 /
  1,217.9 / 1,148.8 / 1,041.9 tok/s**, plain decode **44.07 / 43.11 / 42.83 / 41.57 / 39.36 / 36.17 tok/s** (−10.7%
  4K->128K). drafted sweep (`1K / 16K / 64K / 128K`, fresh `spec=1` prefill): **64.5 / 72.4 / 65.5 / 63.0 tok/s**
  (53.2–61.2% acc, 100% bit-exact vs plain).
- **`decode_bench.py` (32K, S=1/2/4/8):** plain **42.0 / 66.3 / 88.8 / 148.0 tok/s** (3.53x), drafted **61.4 / 93.2 /
  114.6 / 170.9 tok/s** (2.79x, 54.7–81.6% acc).
- **`throughput_bench.py` (32K, SSD slots, S=1/2/4/8, 32/32 turns bit-exact):** drafted **62.9 / 80.4 / 82.6 / 103.6
  tok/s** (`S=8` wall 148.2 s, 76% acc, 74.8 GiB free), plain **43.9 / 64.0 / 67.8 / 85.7 tok/s** (`S=8` wall 166.8 s).
- **`agent_bench.py` (4 agents x 8 turns, 32/32 bit-exact, 28/28 in-place):** **146.2 s** wall drafted (**165.6 s**
  plain), first token p50 **1.42 s** / p95 **17.19 s**, turn done p50 **14.32 s** / p95 **30.69 s**.
- Qwen3.8 regression check: `test_engine_q4x_gpu` and all five `test_q4x_*_gpu` component tests pass unchanged.


### 0.24.1: Qwen4 prompt processing, multi-lane drafting, int8 experts to 16 tokens (2026-12-04)

A 0-ULP throughput release: every change keeps each token's sums in the order `0.24.0` summed them, so the bar is
hashes, not quality evals.

**where the prompt time went (Qwen4):** 61% of Qwen4's expert layers are Q5_K / Q6_K / IQ4_XS, which `0.24.0` ran on the
group tile (`group_ct`) at every count; the group GEMM now takes them past `MM_BATCH_TOKENS`. With the attention cores
(wave 0's softmax, the `ks` / `vt` union, the whole-kernel's 8 waves) and the dense prefix (positions whose blocks the
indexer picks whole skip `runs_ix_pick`: `ix_pick_body` keeps every block when `nv <= blocks`, so the dense key list is
the picked one), prefill is **+29–31%** at 4K–128K. Qwen3.8's experts are IQ3_XXS (no group GEMM): +11% at 32K, from
the shared attention and norm work. MiniCPM5's prompt is dense attention-bound: flat.

**the same sums:**
- short rows on the GEMM: the tile sums `part[0] + ... + part[W-1]` with waves past the slabs holding `+0`; the GEMM's
  `run + 0.0f` is that sum (the `+0.0f` cannot change a value accumulated from `+0`, so it is no check of its own: token 0
  of the short-K test is compared to n = 1 instead).
- Q8_0's 64-bit code load and Q5_K's branchless decode give each value's own bits (`mul((float) q, d)`; Q5_K's
  `d·sc·q` 22 bits, exact in F32), then the same FMA chain.
- int8 experts at 16 tokens: the kernels clamp input rows to the entry's count and store `t < cnt` only, so no buffer
  sized for 8 rows is read past; `route_tok_max_entries` bounds entries by `sum ceil(c / chunk)` over `n_exp`.

**drafting across lanes:** a round seeds its drafting lanes in one `oseq_seed_all`. A seed writes its positions' drafter
rows and moves the cursor to `to` (`df_cursor_advance`; MTP: `pend`, `mtp_own = max`), so seeding a range twice is
seeding it once - which is what lets a refused batch fall back to each lane alone (`round.c`), failing only the lanes
that refuse alone (`test_mc5_dspark_gpu`'s refused-batch block; a mutant moving `df_lo` on a re-seed is caught there).

**checked (2026-12-04, `performance`):** `decode_bench --against` `v0.24.0` on all seven packs plus Qwen4's standalone
MTP (1 and 8 streams, plain and drafted) and 32K prompts on Qwen4 / Qwen3.8 / MiniCPM5: 12/12 bit-exact; `make
gpu-tests` 120 / 0 / 4 skipped; CI host + sanitizers in podman and on GitHub.


### 0.25.0: Full-stack hardening, `grid_y` locality, `oseq_draft_ready`, and `q8` / BSS cuts (2026-12-05)

A 0-ULP hardening and consolidation release across `osmos-api`, `osmos-serve`, `src/`, and `kernels/`. No serving math
changed on valid inputs; the bar is bit-exact hashes against `v0.24.1` and zero timing regressions.

**grid-axis locality lesson (`launches::grid_y`, `kernels/launch.h`):**
- an initial attempt to lift `gridDim.y <= 65535` limits swapped `dim3(inner, n_tok)` -> `dim3(n_tok, inner)` across 8
  kernel files (`q4x*.hip`, `ops.hip`, `attn.hip`, `attn_core_mla.h`, `hy4.hip`). on `qwen4` 2K prefill and `qwen38_32k`
  this passed every unit test bit-exact yet regressed prefill by **+13–18.6%** (`1.107 -> 1.283 s` on 2K `qwen4`).
- `rocprofv3 --kernel-trace` under `HIP_LAUNCH_BLOCKING=1` isolated **+168.3 ms** of the +176.2 ms delta to two
  kernels: `gated_norm_kernel` (`18.90 -> 123.35 ms`, +104.5 ms, 6.5x slower) and `qk_norm_kernel` (`11.52 -> 75.33 ms`,
  +63.8 ms, 6.5x slower). workgroups on `gfx1151` dispatch `blockIdx.x`-fastest; placing `n_tok` in `blockIdx.x` made
  concurrent workgroups stride by 16 KB (a power-of-two L2/MALL/DRAM stride conflict) instead of reading contiguous
  heads/streams of one token.
- fix: keep `inner` in `blockIdx.x`, cap `gridDim.y` with `launches::grid_y(n_tok)` (`kMaxGridY = 65535`), and loop
  `for (uint32_t t = blockIdx.y; t < n_tok; t += gridDim.y)` (or host-chunk by `kMaxGridY` in `attn_core_mla.h` so
  `mla_mm_kernel`'s ISA is untouched). interleaved A/B on `qwen4` immediately recovered all prefill time (`plain S=1`
  `1.107 -> 1.075 s`, `drafted S=1` `1.242 -> 1.169 s`; 32K `qwen4`/`qwen38` within −0.2%..+1.0%).

**drafter readiness vs `spec=0` slot saving (`oseq_draft_ready`, `ds4` `dlo`/`dhi`):**
- a `spec=0` turn skips `oseq_seed()`, so a later `spec=1` turn reusing that prefix on `ds4` (`DeepSeek-V4.1` DSpark)
  previously read uninitialized `s->dring` rows when fewer than `W = 128` new tokens were seeded. refusing to save
  unseeded conversations to `Slots` broke `slot_test.py` on `--dspark` servers and wasted valid KV prefixes on
  `spec=0 -> spec=1` transitions.
- only `ds4`'s DSpark requires a full contiguous `W = 128` seeded ring (`dseeded && dlo <= need_lo && dhi >= pos`);
  DFlash2 (`mc5`, `lfm3`, `ink2`, `q4x`), MTP (`q4x`, `ink2`), and DFly2 (`hy4`) already draft cleanly from the current
  turn's seeded tokens (`df_cursor_advance` handles gaps/reloads). exposing `oseq_draft_ready()` on `OsmosFamily`
  (implemented by `ds4`, `true` by default) and checking it in `tools/serve/round.c:lanes_of` lets `spec=0` turns save
  and reload `Slots` everywhere while preventing uninitialized ring reads on `ds4` until `W` contiguous tokens are
  seeded. `conv.c:read_piece` reaches back `window + 1` so both `mark` and the prompt point at `n - 1` hold a full
  `W`-row ring (without it, a follow-up turn adding `< 128` tokens reloaded `has_dring = 0` and waited to refill `W`:
  `68/103` vs `92/158` accepted/drafted on `osmos-evo`, fixed in `test_serve_conv` case 9). `hip_ds4_seq.c` (`parts`,
  `seq_save_to`, `seq_mark_save`) gates `has_dring` on `seq_draft_ready(s)` rather than `s->dseeded` alone so a
  `spec=1 -> spec=0` sequence stepping unseeded cannot save stale rings (`SEQ_STATE_VERSION` raised to 4; regression
  guard in `test_seqstate_gpu`). `SLOTS_META_MAGIC` raised to `SUBSLOT2` so 0.24's slots (potentially saved with
  decoded math when `prompt.n == 0`) are evicted cleanly on startup (`test_slots`). verified with `slot_test.py` +
  `slot_test.py --ram-gb 0` on `minicpm5` and a live `osmos-evo` (`ds4`) `spec=0 -> Slots -> spec=1` test
  (`reused=255/255`, `drafted=39`, `accepted=28`, bit-exact `bc52b6f6cc889c2b`).

**0-ULP binary, VRAM, and build cuts:**
- `kernels/q8.h` / `kernels/q8.hip`: `LO` was only checked once at block entry before the inner loop; passing runtime
  `(lo, hi]` scalars cut `q8.o` from **2,966 -> 1,142** GPU kernel stubs (`37.0 -> 14.8 MB`) and `bin/osmos-serve` from
  **55.1 -> 34.3 MB** (−37.7%) with identical inner loops and hashes.
- `kernels/select.h`: moved chunked selection's `g_ckey` / `g_citem` / `g_ccount` from static `__device__` globals
  (**16.00 MiB** permanent GPU BSS duplicated across `attn.o` and `q4x_qsa.o`) to caller-owned scratch, also removing a
  concurrent-stream data race.
- `osmos-evo-inkling` (`ink2`, 149 GiB GGUF streamed at 115/125 GiB): single-run spikes in initial parity runs were
  checked with `--profile` A/B (`250` plain `6.286 s` prompt / `3.310 s` decode vs `241` `7.391 s` / `3.735 s`;
  identical `membrane` misses `1161` vs `1162` plain, `1547` vs `1547` drafted, identical per-bucket GPU timings) —
  pure KFD TTM eviction jitter at 115 GiB pressure, zero engine regression.

**checked (2026-12-05, `performance`):** `decode_bench --against` `v0.24.1` on all seven packs plus Qwen4 standalone
MTP, `osmos1.7b --lsa`, and 32K prompts on Qwen4 / Qwen3.8 / MiniCPM5 (**13/13** bit-exact); `session_bench --fast
--plain --against` on `qwen4-35b-a3b` (`17.2 s`, `64.5 / 44.2 tok/s`), `minicpm5` (`15.4 s`, `66.9 / 58.1`),
`hy4-flash` (`38.1 s`, `35.7 / 18.2`), `osmos-evo-1017` (`72.6 s`, `41.5 / 18.1`) — **32/32** `drafted == plain` and
exact vs prior baselines; 4×8 `agent_bench` (`minicpm5` `112.2 s` / `135.0 s`, `qwen4-35b-a3b` `131.1 s` / `149.0 s`,
32/32 exact vs `v0.24.0`, `osmos-evo-1017` `464.7 s`); `throughput_bench` with `SUBSLOT2` SSD slots (`qwen4-35b-a3b`
`1,2,4,8` S=8 wall `135.9 s` drafted / `157.5 s` plain, `73.1 / 96.4 / 113.6 / 135.6` drafted, `44.2 / 68.4 / 87.3 /
108.8` plain; `minicpm5` `1,4` `108.6 / 138.8` drafted, `62.2 / 103.1` plain; `osmos-evo-1017` `1,4` `32.9 / 33.4`
drafted @ 84% S=4 acc, `18.2 / 26.9` plain — 100% `drafted == plain`); full 120-binary HIP GPU suite (0 failed, plus 15/15 affected kernel tests after
`grid_y` fix and `test_seqstate_gpu` stale-ring guard); all 7 live `osmos-serve` integration tests; 53 host tests,
165/165 API tests, 82/82 installer tests; ASan+UBSan, TSan, `ubuntu:24.04` (`gcc 13.3`) and `rocm/dev-ubuntu-24.04:7.2`
`gpu-build` in podman.


### 0.25.1: Qwen4 0-ULP decode push & lossless `qwen4-35b-a3b-fp8` pack (2026-12-06)

Two tracks on `0.25.0`: (1) 0-ULP launch and kernel fusion for `q4x` (`qwen4-35b-a3b-q4`), and (2) first-class lossless
`QTYPE_FP8_128` + `QUANT_BF16R` support and a new pack storing `Qwen/Qwen4-35B-A3B-FP8`'s weights bit-for-bit (`qwen4-35b-a3b-fp8`; its Engram the BF16
table, not the checkpoint's FP8 one). All 8 existing packs measured hash bit-exact against `v0.25.0`.

**Track 1 — `q4x` 0-ULP decode push:**
- flattened `mm::batch_kernel` to a 1D `total_tiles` grid (`kernels/mm.{h,hip}`, `src/q4x/hip_q4x_layers.c`), fused
  `q4x_route_tok` + piggybacked `q8_round(b->mixed)` (`kernels/q4x_moe.hip`, `src/q4x/hip_q4x_moe.c`), fused
  `q4x_ssm_prep_runs` + `q4x_delta_fused_runs` (`kernels/q4x_ssm.hip`), and raised `q4x_hc_norm_inject_t` threshold to
  `n > Q4X_SIDE_STEP` (64).
- `qwen4-35b-a3b-q4` (`decode_bench` 2K/128, 32K ctx, `S=1/2/4/8`, 0 hash diffs vs `v0.25.0`): plain `43.6 / 74.8 /
  122.5 / 187.1` -> **46.4 / 78.0 / 125.8 / 191.7 tok/s** (`+6.4%` at `S=1`), drafted `64.3 / 103.0 / 163.2 / 223.5` ->
  **67.1 / 107.7 / 168.3 / 235.1 tok/s** (`+5.2%` at `S=8`); `session_bench --fast` (1M ctx) `17.2 -> 16.0 s` (`-7.0%`,
  `68.3 / 47.4 tok/s`); depth sweep plain decode **+4.2–6.6%** across `4K..256K` (`46.7 -> 37.7 tok/s`); 4×8
  `agent_bench` **129.3 s** (vs `131.1 s` in `0.25.0`); `throughput_bench` drafted **74.5 / 99.2 / 116.8 / 136.1
  tok/s** (`134.1 s` wall, 32/32 bit-exact).

**Track 2 — lossless `QTYPE_FP8_128`, `QUANT_BF16R`, and bandwidth tuning:**
- `tools/convert/qwen4_fp8_gguf.py` converts `Qwen/Qwen4-35B-A3B-FP8` (`4d35041f`) losslessly to `Qwen4-35B-A3B-FP8.gguf`
  (`37.09 GiB`, SHA-256 `d03b3fe1...`): verbatim BF16 dense/HC/router/shared/head + `QTYPE_FP8_128` (type 60: 1×128
  block = 4 B F32 `weight_scale_inv` + 128 E4M3FN codes, exact 0-ULP weight parity with PyTorch `e4m3fn * f32 scale`).
  Paired with lossless BF16 Engram (`unsloth/Qwen4-35B-A3B-GGUF`, `--stream-ngram`): WikiText-2 10K (`q4x_kld`,
  `STREAM=1`) measures **6.3784 PPL** (ref) vs `6.3834` with official FP8 Engram (`KLD 0.0123`, `95.93%` top-1) vs
  `6.3847` on `UD-Q4_K_M` (`KLD 0.0338`, `92.86%` top-1).
- **why `QUANT_BF16R` matters on Strix Halo (`gfx1151`):** `qwen4-35b-a3b-fp8` reads ~`5.8 GB/tok` (`4.73 GB` verbatim
  BF16 dense/HC/head + `1.04 GB` `FP8_128` experts). Dense BF16 rows of power-of-two byte widths (`4096 / 8192 / 16384
  B`) camp on the same LPDDR5X channels across all 16 rows of a `kTile=16` workgroup. In-place row rotation by `(r & 15)
  * 128` BF16 values (`quant_repack_bf16r`, `QUANT_BF16R = 0x100 | QUANT_BF16`, zero extra VRAM) spreads every tile
  evenly across all 16 DRAM channels.
- **Round-2 0-ULP FP8 push (microbench-driven, `steady_clock` over `>=256 MB` streaming rings because ROCm 7.2 / Linux
  7.2 `gfx1151` AQL `End_Timestamp == Start_Timestamp` zeros `hipEventElapsedTime`):**
  1. Scoped `bf16_four(cols)` strictly to `QTYPE_BF16` (`osmos1.7b-bf16` untouched) so `QUANT_BF16R` `cols=2048`
     (`dn_qkv`, `q+k+v`, `output.weight`) takes `Shape<128, 8, 8>` (`dn_qkv` `198 -> 225 GB/s`, `output` `235 -> 240 GB/s`)
     and `gemm_kernel` on prefill (`dn_qkv` 2K `5.08 -> 3.06 ms`, −40%).
  2. Streamed `g = 0..G-1` one fragment at a time at `CT == 1` in `kernels/mm.h` for `QUANT_BF16R` and `QTYPE_FP8_128`
     (cuts ~100 VGPRs; `dn_out` `198 -> 219 GB/s`, 0-ULP identical).
  3. Switched `Tuned<kFP8_128>` to `Shape<128, 8, 8>` (`cols >= 2048`: `exp_gate`/`exp_up`) with `Short<kFP8_128> =
     Shape<128, 4, 8>` (`cols < 2048`: `exp_down`, leaving `Q6_K` `group_launch` untouched), added `mm_group_pair`
     fusing `FP8_128` `exp_gate` + `exp_up` into one `grid.y = 2 * n_mat` launch at `CT == 1` (`S=1` `0.136 -> 0.091 ms`,
     −33%; `S=8` `0.729 -> 0.671 ms`, −8%), and skipped `mm_x16_rows` at `n == 1` when `b->x16` is ready (`xoff == NULL`,
     saving 40 launches + 20 MB copies/tok).
  4. **reverted / abandoned microbench candidates:** zero-LDS register `bf16r_reg` / `bf16r_reg_dbuf` (slower than
     streamed LDS: `211` vs `225 GB/s` on `dn_qkv`, `205` vs `219` on `dn_out`, `230` vs `240` on `output`); register
     `fp8_reg_stream` and fused `fp8_fused_gu_swiglu` at `W=8` (`0.100` vs `0.091 ms` for `mm_group_pair` LDS);
     `kBF16`/`kFP8_128` in `kRegA`.
- **final `qwen4-35b-a3b-fp8` measurements (`performance`, 100% bit-exact):**
  - 1M fit: `57.80 GiB` all-resident (`51.32 GiB` free), `29.03 GiB` min streamed (`gpu_gib: 30`).
  - `decode_bench` (`2K/128`, 32K ctx, `S=1/2/4/8`): plain **29.4 / 50.6 / 84.5 / 131.2 tok/s** (`4.46×`, up from
    `27.4..126.7`), drafted **45.2 / 76.7 / 118.2 / 174.6 tok/s** (`3.86×`, up from `41.1..163.0`).
  - depth sweep (`4K..256K`, 1M ctx): prefill **1,789 / 1,679 / 1,644 / 1,590 / 1,497 / 1,341 tok/s** (matches Q4's
    `1,338` at 256K), plain decode **29.2 / 29.1 / 28.7 / 28.2 / 27.3 / 25.6 tok/s** (`−6.5%` 4K -> 128K).
  - `session_bench --fast --plain` (1M ctx): **19.8 s** drafted (**44.7 tok/s**, flat `28.3 GiB` GPU) / **24.9 s** plain
    (**29.8 tok/s**), `8/8` parsed, `8/8` `drafted == plain`.
  - 4×8 `agent_bench`: **147.0 s** drafted / **177.8 s** plain (`p50/p95` TTFT `1.00 / 14.21 s`, turn done `11.85 /
    25.22 s`, `61.5 GiB` free, `32/32` `drafted == plain`); `throughput_bench` (`S=1/2/4/8` SSD slots): drafted **50.1 /
    71.7 / 89.2 / 104.5 tok/s** (`161.9 s` wall), plain **29.4 / 47.7 / 64.2 / 82.9 tok/s**, `32/32` bit-exact.
  - `osmos-api` eval (`P=8`, `ctx=16384`, `max_tokens=4096`): HumanEval-164 **153/164 (93.3%)** (`134.1 agg tok/s`),
    GSM8K-100 **99/100 (99.0%)** (`141.6 agg tok/s`), 0 errors.

**checked (2026-12-06, `performance`):** `decode_bench --against` `v0.25.0` across all 8 existing packs (`S=1,8`, plain
+ drafted, plus post-Round-2 recheck on `qwen4-35b-a3b`, `qwen38-ud-iq3_xxs`, `minicpm5`, `inkling-2-mini`,
`osmos1.7b-bf16`: 0 hash diffs); 120-binary GPU suite **118 passed / 2 skipped / 0 failed** (including `BF16R` +
`FP8_128` `mm_group_pair` / `xoff==NULL` in `test_mm_gpu`); 53/53 host tests, 165/165 API tests, 83/83 installer tests
(including `test_qwen4_rename_migrates_and_frees_alias`); all 7 live `osmos-serve` integration tests (`minicpm5` +
`osmos-evo-1017` `fill_test`, plus `sample`/`answer`/`parallel`/`turn`/`slot`+`--ram-gb 0`/`kv_pool` directly on
`qwen4-35b-a3b-fp8`); ASan+UBSan and TSan.


### 0.25.2: Full-stack `minicpm5` optimization push (2026-12-06)

Six-stage optimization pass across MiniCPM5 (`mc5`: `MiniCPM5-15B-A2.5B-Q8_0.gguf` + `DSpark` drafter) covering
DSpark drafting, `Q8_0` decode matvec & routed experts, long-context `fa_dec16` decode attention, `Q8_0` prefill GEMM
& fused MoE SwiGLU, `fa_span_t` + `span_merge_wide` prefill attention, and dense WMMA `mm` decode. Steps 1–5 are
strictly 0-ULP bit-exact with `v0.25.1`; Step 6 moves `mc5` decode's dense `Q8_0` projections onto f16 WMMA `mm`
(matching `mc5` prefill and `q4x`, keeping `L->router` in F32 `mv`) while keeping all 7 other shipped packs 0-ULP
bit-exact against `v0.25.1`.

**Steps 1–5 (pure 0-ULP kernel, attention & fusion push — verified 0 hash diffs vs `v0.25.1` before Step 6):**
1. **DSpark drafter (`src/dflash/hip_dflash_core.c`, `src/mc5/hip_mc5_draft.c`, `kernels/{q4x_dflash,attn_core_draft_g16}.hip`):**
   cut draft launches from `145 -> 75` per pass, switched the context ring to `ATTN_ROWS_F16` (`640 -> 320 MB`), and
   emitted `x16` side outputs directly.
2. **`Q8_0` `mv` & wide tiles (`kernels/mv.{h,hip}`):** added VOPD dual-issue `J_OUTER` and tuned `pick_q8_wide`
   (`{4,16}, {5,20}, {3,24}`). Larger `NW=32, 48` F32 `mv` tiles spilled VGPRs (`20–60 GB/s`) and were abandoned.
3. **`Q8_0` routed experts & decode fusions (`kernels/{q8,q8_experts,ops,route,q4x_attn}.{h,hip}`, `src/mc5/`):**
   single-launch multi-branch `q8` routed experts (`13 -> 2` launches/layer, `~225 GB/s` DRAM), fused `q8_round` in LDS
   (`h == NULL`), `ops_rms_add_rms_q8`, `route_tok_scored`, and `q4x_qk_kv_put_runs`.
4. **Long-context decode attention (`kernels/{port,attn_core_dec16}.h`):** added portable packed-f16
   `osmos_q8_dequant4_u32`, 2-wave K/V-split `fa_dec16_one_kernel` (wave 0 QK + softmax + `o[0..3]`, wave 1 pipelined V
   packed-f16 dequant + `o[4..7]`), packed-f16 `fa_dec16_grp_kernel`, and 1-wave `fa_dec16_merge_kernel`.
5. **Prefill `Q8_0` GEMM, fused MoE SwiGLU & attention (`kernels/{quant,mm,attn_core_heads}.{h,hip}`, `src/mc5/`):**
   - Packed-f16 `decode_h/hn<kQ8_0>`, `kRuns` + `NR=4` in `mm::gemm_kernel<kQ8_0>` (`37–41 TFLOPS`, 0 spills),
     `ONE_BUF=true` for `cols <= 1024` in `mm::group_gemm_kernel`, and `f->x16` sized to `f->x16_rows` (`4096`,
     eliminating `4,508` `x16_vec` launches at 64K).
   - Fused `mm_group_swiglu` / `mm_group_tile_runs_swiglu` (`group_swiglu_kernel` `CT=1,2,4` + 32 KB XOR-swizzled
     `group_gemm_swiglu_kernel`): eliminates `mm_x16_rows`, `eg_g`/`eg_u` DRAM round-trips, and `ops_swiglu_x16_rows`
     (`14.51 -> 8.31 ms/layer`, `1.75×`).
   - Rewrote `fa_span_t_kernel<HD, W, SINGLE_SPAN>` (`2`-buf `37,888 B` LDS -> 2 blocks/WGP = 8 waves/SIMD on
     `gfx1151`'s `128 KB`/WGP LDS, 189 VGPRs / 0 spills, `osmos_xor1_u32` + bank-conflict-free 32-bit V stores,
     hoisted wave-uniform `rescale_o`, coalesced LDS-transposed `float4` epilogue) with fused `SINGLE_SPAN=true` path
     (`<= 8K` prefills skip `po`/`ml` and `span_merge`, `4K` microbench `6.29 -> 4.32 ms`, `1.46×`) and 3D-grid
     multi-wave `float4` `span_merge_wide_kernel<W>` (`213–222 GB/s`).
   - **abandoned prefill experiments:** XOR-swizzled 32 KB `fa_span_t` (`+52` VALU ops, `+4 ms`, no occupancy gain since
     `37.9 KB` already fits 2 blocks/WGP in 128 KB LDS); smaller `piece` (`128..512`, slower due to lower KV reuse);
     `T`-fastest `(t, g, kvh)` grid in `span_merge` (`19–36 GB/s` strided reads vs `213–222 GB/s` for `(g/8, kvh, t)`).
   - Pure 0-ULP checkpoint vs `v0.25.1` (all hashes exact): prefill `4K/32K/64K` `3318/2040/1401 -> 4192/2520/1673
     tok/s` (`+19.4–26.4%`), plain `decode_bench` `S=1/2/4/8` `64.8/98.2/138.6/181.1 -> 67.1/101.8/144.4/190.5`,
     drafted `87.8/126.5/166.8/216.4 -> 93.2/134.8/180.8/236.7`, `session_bench` `15.4 -> 13.8 s` (`67.1 -> 72.4`).

**Step 6 (dense WMMA `mm` decode on `mc5` — `src/mc5/hip_mc5_{layer,moe,step}.c`):**
- Re-profiling pure 0-ULP `S=8` drafted decode showed `q8` routed experts at hardware DRAM roofline (`54.3%`,
  `~225 GB/s`) while scalar F32 `mv` on dense `Q8_0` projections was `20.7%` and `2.3–2.9×` slower than f16 WMMA `mm`
  at `n=24..48`.
- Switched dense `Q8_0` decode projections (`q+gate+k+v` via single-launch `mm_batch` for `n <= 64`, `attn_out` with
  `fa_dec16` `att_x16` side-write for `n <= 32`, layer-0 dense FFN, shared expert on `s2`, and `output` head `v16+rem`)
  onto f16 WMMA `mm`, keeping `L->router` explicitly on F32 `mv_strided`. Strictly batch-invariant (`plain == drafted`,
  `S=1..8` bit-exact) and aligned with `mc5` prefill and `q4x`.
- **BF16-oracle KLD (`bin/bench/ekld`, `step=8`, all 10 segments in `mc5-kl/ref/`):**
  - `hold` (8 chat/coding segments, 11,138 assistant rows): `KL 0.0064 ± 0.0001` (med `0.0026`, p99 `0.048`, top-1
    **96.84%**, ppl `4.6805`) vs F32 `mv` decode (`KL 0.0064 ± 0.0001`, p99 `0.052`, top-1 `96.64%`, ppl `4.6754`).
  - `wiki` (8,190 rows): `wiki_0` identical (`0.00354` vs `0.00345`, top-1 `97.39%` vs `97.36%`); `wiki_1` starts
    mid-article on token `1974` (`\n`, no BOS) where pos-0 triggers a Layer-4 attention-sink shift in f16 (`row 0 KL =
    4.39`; `v0.25.1` prefill `mc5_step_read` already has `row 0 KL = 4.58` on the same token, and serving prefills
    pos-0 via `mc5_step_read`), yielding combined `wiki` `KL 0.0070 ± 0.0006`, top-1 `96.81%`, ppl **9.2445** (vs
    `9.2544` on F32 `mv`).
- **its cost:** against Step 5's 0-ULP checkpoint, `decode_bench` plain `S=1/2` `67.1/101.8 -> 66.0/99.7` and drafted
  `S=2` `134.8 -> 130.3` went down (plain `S=4/8` and drafted `S=1/4/8` up); the checkpoint's `session_bench` read
  `13.8 s`, the final `14.6 s`. and decode now refuses a step past f16's range, as a prompt does.

**final `minicpm5` measurements (`v0.25.2`, `performance`, 100% `drafted == plain` and `S=1..8` bit-exact):**
- `decode_bench` (`2K/128`, 32K ctx, `S=1/2/4/8`): plain **66.0 / 99.7 / 145.3 / 196.2 tok/s** (`2.97×`), drafted
  **99.4 / 130.3 / 197.2 / 254.6 tok/s** (`2.56×`, `+15.8%` vs `0.24.1` README `219.8` / `+17.7%` vs `0.25.1` `216.4`).
- depth sweep (`4K / 16K / 32K / 64K / 128K / 256K`, fresh `--no-slots` per depth, 256 plain tok): prefill **4,168 /
  3,263 / 2,480 / 1,653 / 979 / 535 tok/s** (`+16.5–25.8%`, `4K` `0.983 s`, `256K` `490.4 s` vs `571.2 s`), plain
  decode **65.3 / 60.9 / 56.3 / 47.6 / 37.1 / 25.9 tok/s** (`+2.5–11.7%`, `4K -> 128K` `−43.2%`).
- `session_bench --fast --sampled --plain` (512K ctx): **14.6 s** wall, **74.3 tok/s** drafted median (`62.8` plain),
  p50 first **0.55 s**, `8/8` parsed, `8/8` `drafted == plain`.
- 4×8 `agent_bench`: **101.7 s** wall (down from `112.2 s`), first-token p50/p95 **0.67 / 10.44 s** (`−23%` p50),
  turn-done p50/p95 **7.88 / 20.81 s** (`−25.4%` p50), 32/32 answered, 28/28 in-place; the p95s rose
  (`10.15 -> 10.44 s`, `18.81 -> 20.81 s`).
- `throughput_bench` (`S=1/2/4/8` SSD slots): drafted clean decode **119.0 / 128.6 / 152.8 / 186.8 tok/s** (`S=8` wall
  **91.5 s** vs `109.1 s`), plain **65.5 / 90.5 / 110.9 / 137.9 tok/s** (`117.2 s`), 32/32 turns bit-exact.

**checked (2026-12-06, `performance`):** 0-ULP bit-exact `decode_bench --against` `v0.25.1` (`S=1,4`, plain + drafted)
across all 7 other shipped packs (`osmos1.7b --lsa`, `inkling-2-mini --kv-q8`, `qwen4-35b-a3b-q4`, `qwen4-35b-a3b-fp8`,
`qwen38-ud-iq3_xxs`, `hy4-flash`, `osmos-evo-1017`: 0 hash diffs); 120-binary GPU suite **118 passed / 2 skipped / 0
failed** (including new tests in `test_ops_rms_add_rms_gpu`, `test_route_tok_gpu`, `test_mc5_qk_gpu`,
`test_q8_experts_gpu`, `test_mm_gpu`, `test_q4x_dflash_ops_gpu`); **53/53** host tests, **165/165** API tests,
**84/84** installer tests; all 7 live `osmos-serve` integration tests (`turn`, `parallel`, `kv_pool`, `sample` on
`p8192.txt`, `answer`, `slot` + `--ram-gb 0` on `minicpm5`, plus `fill_test` on `osmos-evo-1017`); ASan+LSan+UBSan
and TSan.

### 0.26.0: keep - a pruned build, each layer's most-used experts (design + measured, 2026-12-07)

the question came from a contributor's PR (#99): ISTA-DASLab's GSQ-RCO "Coder" - DeepSeek-V4.1-Flash-1017 pruned to
192 of 384 experts a layer by their router-weighted calibration (RCO), IQ2_XXS, 72.1 GB, resident on this box. the
review measured it beside osmos-evo-1017 (the same build, harness and tokens; HumanEval at effort low, the card's):

| | coder (RCO, 192/384) | osmos-evo-1017 (384/384) |
|---|---|---|
| perplexity, wiki10k / the 4 agent traces pooled | 3.637 / 2.733 | **1.876 / 2.476** |
| HumanEval-164, effort 50 / max | 155 / 144 | **159 / 149** |
| GSM-100, max | 97 | **99** |
| prefill tok/s, 16K / 32K / 64K (picks given) | **781 / 806 / 780** | 678 / 705 / 691 |
| decode tok/s, plain | **21.1** | 17.4 |

a pruned model trades general knowledge for residency; this one's speed is residency's (its decode reads ~2.06 GB
of experts a token against evo's ~2.19 - the bytes nearly the same), and its code is not better than evo's. not
shipped (the PR closed with these numbers). the operator's idea from it: prune at load, from the pack the user
already has - a count of experts a layer, not a second download.

**the prototype** (a local branch, never shipped): each layer's least-picked experts (osmos-picks.bin's 16K-token
count) masked out of the router - their bias far below any score, so ops_router's top k (score + bias) never takes
one and the k it takes renormalize as before - on osmos-evo-1017, the same tokens (kld, steps of 2,048):

| keep a layer | agent traces, pooled ppl | wiki10k ppl | HumanEval, effort 50 |
|---|---|---|---|
| 384 (evo) | **2.476** | **1.876** | **159** |
| 288 | 2.498 (+0.9%, NLL +0.0086 ± 0.0024) | 3.061 | 155 |
| 192 | 2.766 | 5.530 | - |
| 192, ranked across layers by raw count | 3.185 | 7.618 | - |

288 a layer ties the coder on code (155 each; 5 items each the other missed), beats it on both texts, and costs evo
~1% on agent work - general text pays most for the first cut (wiki +63% at 288). a cross-layer budget by raw counts
is wrong: counts are not comparable across layers (the early layers kept 250-350, the late 51-108); a better score
(router weight mass, measured loss) is later work. with the masked experts never read (the streaming membrane reads
only what is picked), 288's prefill ran 759 / 783 / 759 / 685 tok/s at 16K-128K against evo's 678 / 705 / 691 / 622
(same harness, picks given) - the coder's 781 / 806 / 780 / 708 within 3%.

**the design**: one contract, every MoE family's (osmos/run/engine.h, "keep"), DeepSeek its first implementation;
its shared half the membrane's (osmos/mem/experts.h, membrane.h):
- experts_plan takes `live` (NULL: every unit): a dead unit never read and never counted - all, largest, a layer's
  floor (its most live units) and the stream the live units' alone. the order's live units come first (refused
  otherwise). so a pruned build whose live experts fit is whole: every live unit warm, the stream 3 units.
- the membrane copies live: a dead unit warm refuses its create; score, guess and ahead pass it by; hold, begin and
  wait refuse it with why (the router's mask broken: fail closed - the mask's mutation test fails on it); whole asks
  only the live units.
- experts_keep: each layer's keep most-picked - experts_order's per-layer rank, so its order's first layers x keep
  units are the live ones.
- DeepSeek (ForwardOptions' / OsmosOptions' keep; OSMOS_TAKES_KEEP - the other families refuse it, named, until each
  has its router's mask and its own numbers): its live set made in fwd_experts, then each router's bias -INFINITY for
  the dead (the guess's router reads the same bias). refused before anything is built: no picks, under the k a token
  takes, past a layer's.
- osmos-serve `--keep N` (in the fit hint; its NOTE says what was kept), osmos.json's `keep`, and the opt-in pack
  `osmos-evo-1017-fast` (evo's every file, `keep: 271`). the existing packs unchanged.
- an explicit count only. an auto (the most a budget holds whole) was built and taken out: the sizing had to be told a
  pruned build would take more than it held (it stopped at the first that fit - 13.6 GiB left), and its count moved
  with each start's room and flags (255 / 242 / 236 seen), so two starts of one pack answered apart - a count frozen in
  the sizing hint fixed that, at the price of a model that depends on a file beside the weights. not earned by a
  machine it could be measured on: a count is one model everywhere. 271 is what it found at the pack's 1M settings
  here (1.50 GiB left).

**verified**: `KEEP=288` through the membrane's live units (whole, 109 GiB auto) against the prototype's mask
(streamed): every wiki10k row's dump the same bits, and the agent trace's; keep off against evo's own dump: the same
bits. test_keep_gpu (UD-IQ1_M): 16 a layer whole at 24 GiB, no read waited, 126,720 picks on live experts and none on
pruned ones; the bias unmasked: the membrane refuses the first pruned pick. test_experts_plan: a pruned plan is the
plan of a model of the live units alone (240 plans); test_membrane: the dead never read, refused, whole without them.


**the pack at 271** (0.26.0, performance, the same build, harness and picks; evo streamed beside it):

| | osmos-evo-1017 | keep 271 |
|---|---|---|
| prefill 16K / 32K / 64K / 128K tok/s | 676 / 704 / 677 / 559 | 759 / 775 / 753 / 670 |
| plain decode at 16K / 64K / 128K | 17.3 / 11.3 / 8.9 | 19.4 / 19.2 / 19.0 |
| decode_bench 32K plain S=1/2/4/8 | 17.1 / 27.2 / 42.1 / 48.0 | 19.7 / 32.9 / 51.3 / 66.5 |
| decode_bench 32K drafted S=1/2/4/8 | 25.8 / 36.1 / 44.9 / 45.7 | 23.3 / 47.5 / 52.0 / 66.7 |
| agent_bench 4x8 wall | 552 s | 331 s |
| agent traces pooled ppl | 2.476 | 2.512 (NLL +0.0143 ± 0.0027) |
| wiki10k ppl | 1.876 | 3.368 |
| HumanEval-164, effort 50 | 159 | 157 (4 evo alone solved, 2 it alone: within noise) |

a single chat's prompt +10-20%; what residency buys is the rest - decode holding at depth (evo's misses grow with
the context's), and four agents' different experts never read (wall -40%). decode itself is bandwidth's: a token
still reads six of evo's experts, so no count doubles it. every decode_bench stream bit-exact across S and plain / drafted at the
pinned count.

**whole-resident `keep` fast path & hardening (2026-12-07, pre-release pass on `rel-260`, 0-ULP bit-exact):**
- once `membrane_warm()` pins every live expert (sorted by `(fd, offset)` for sequential `O_DIRECT` NVMe reads while releasing in reverse `m->warm` order to preserve LRU rank), DS4 lazily builds `f->exp_tab` (`[L][3][E]` via `experts_ready_tab`, `NULL` for pruned units) and routes wholly on the GPU with zero per-layer host syncs: `route_tok_scored_picks` + `q8_experts` (`s2` shared-expert overlap for `n <= 2`; serial `shared_on` before `router` for `n >= 3`) on decode, and `q4x_expert_tiles` (`max_live = f->keep`) + `mm_group_tile_runs` on prefill, summed in ascending expert id (`ops_gather_sum_add_asc`), with `b->overflow[1]` failing closed if any pruned/invalid entry is routed.
- `q8` small-batch IQ fusion (`kernels/q8.{h,hip}`, `kernels/q8_experts.hip`): added `NT <= 2` L=32 fused `gate_up` + LDS `q8_round` (16 waves/block, 2 simultaneous rows/wave sharing `x` loads & `qsum`, 95–96 VGPRs, 0 spills) and L=16 `MAX_NT=2` `down` for `IQ1_M`/`IQ2_XXS`/`IQ2_XS`. **abandoned:** extending fused L=32 multi-count to `MAX_NT = 4..16` hurt `drafted S=1..8` by 10–14% (`4,209` vs `2,036 us` on `IQ2_XXS` `S=8` microbench due to 2-row serialization, 4× fewer blocks, and 148–211 VGPR pressure); scoping fusion strictly to `max_cnt <= 2` keeps the `S=1/2` gain without touching `n >= 3`.
- measured deltas on `keep 271` (`--against` baseline `k271-decode.json` 0 hash diffs): cold 4K `first_s` `25.72 → 20.73–21.86 s` (`−3.9 to −5.0 s`), `decode_bench` 2K prefill `4.56 → 4.47 s` (`+2.0%`), 32K/64K/128K prefill `775 / 753 / 670 → 784 / 760 / 677 tok/s`, `decode_bench` plain `S=1/2/4/8` `19.7 / 32.9 / 51.3 / 66.5 → 20.4 / 33.6 / 50.1 / 67.2 tok/s` (`+3.6%` S=1, `+2.1%` S=2), drafted `23.3 / 47.5 / 52.0 / 66.7 → 26.3 / 47.1 / 51.5 / 66.7 tok/s` (`30.5–32.2` standalone at S=1).
- hardening: `forward_identity` mixes `keep` + live mask (preventing KV/slot collisions); `fwd_cpu_takes` refuses pruned units; `OsmosFacts.keeps` checked in `osmos-serve` before bounds/sizing and `--keep == experts` normalized in fit hints; `membrane.c` bounds-checks `unit < n_units` across all unit-indexed functions (caught by ASan on out-of-range `experts_ready_tab`); `kld.hip` strictly validates `KEEP`.

**later**: an auto that fits smaller machines, once one can be measured (the case it is for: a 64-96 GB box, where evo
streams most); picks a user records from their own sessions (forward_picks' counts, a picks file of their own: their
work's experts kept) - opt-in and named, since the shipped picks are what make one N one model for everyone; the
calibration (picks from the user's own sessions, or a broader mix - the wiki loss is where 288 pays);
a cross-layer score (router mass or measured loss, not raw counts); the other families' router masks, each measured
against its own bar; the README's `osmos-evo-1017` prefill row is a cold first request's (its footnote's steady state
629-634 tok/s at 16K-64K), not this table's method.

### 0.26.1 (Part 1, PR #109 by @aiordanescu): the MTP head's depth by cost - Qwen4-35B-A3B and Qwen3.8-Flash-Next (measured, 2026-12-08)

**the problem.** Qwen's MTP head drafted under the server's floors alone (each draft's confidence at least 0.1, their
product at least 0.1), up to Q4X_MTP_BLOCK (5) a round. measured beside Talus (nsbradley88/talus-public, MIT) on
Qwen4-35B-A3B UD-IQ4_XS with the same harness (512-token greedy code and prose answers, thinking off), a code answer
took 332 of 604 drafts against Talus's 310 of 426: as many tokens taken from ~40% more verified rows, and 87.9 against
97.3 tok/s. Talus sizes each round from the head's confidences and a measured cost of a verify row (talus-spec's
costdepth.rs: of the drafts made, the k that maximizes expected tokens over the round's cost, each confidence
calibrated as c ^ gamma).

**the costs, measured** (a scratch tool beside the engine: a step of 1 .. 8 tokens rolled back and a draft call of
1 .. 5 head steps, 16 times each, after a short prompt and after a 32K one; every expert resident; parts of a
one-token step, the row a fit over 1 .. 6 rows):

| model | one-token step | a verified row | a head step |
| --- | --- | --- | --- |
| Qwen4-35B-A3B UD-IQ4_XS (inline head) | 18.2 / 19.6 ms | 0.108 / 0.125 | 0.057 / 0.059 |
| Qwen3.8-Flash-Next UD-IQ3_XXS (shared head) | 33.4 / 33.3 ms | 0.078 / 0.118 | 0.049 / 0.051 |

**the head's calibration** (the same tool: at every position of four 512-token greedy answers, two code and two
prose, the head's whole block drafted; a draft taken while every draft before it was): taken at a rate of c ^ gamma,
gamma by maximum likelihood 1.3 (Qwen4: 4,749 drafts; confidence 0.3-0.4 taken 28%, 0.5-0.6 38%, 0.9+ 93%) and 1.7
(Qwen3.8: 7,013; 25%, 53%, 96%). the head is overconfident below 0.9, more so Qwen3.8's.

**the rule** (osmos/run/draft.h, draft_depth_keep / draft_depth_more; q4x_mtp_draft_all): costdepth's argmax taken a
step at a time, the head's steps counted. a round of k drafts from h head steps costs 1 + row * k + step * h and emits
e = 1 + P_1 + ... + P_k tokens on average (P_j the product of the first j calibrated confidences); a draft is kept
while it raises e / c, its head step already paid, and the head steps again while one more draft as confident as the
last would raise it, its row and its step paid. P_j never rises, so e / c rises then falls: with free head steps the
kept prefix is the argmax over every prefix (test_draft's property, 20,000 cases). it only ends a round early - the
drafts kept are a prefix of the floors' own, the same bits (test_mtp_q4x_gpu) - and the verify is exact, so the answer
is the plain one. the constants (Q4X_MTP_DEPTH): the two models' means, row 0.11, step 0.054, gamma 1.5. the
server's floors still apply under it (several lanes' raised floor, draft_lane_cum_min).

**replayed first** (the drafts at every position replay any rule that reads only the confidences, exactly: a round at
i keeps k, takes min(k, the drafts matching the answer), moves on; its time the measured costs). tok/s over the four
answers, the floors' against the rule's:

| | short context | 32K context |
| --- | --- | --- |
| Qwen4-35B-A3B | 80.2 -> 85.8 (+7.0%) | 71.6 -> 77.0 (+7.5%) |
| Qwen3.8-Flash-Next | 62.3 -> 66.2 (+6.3%) | 55.5 -> 59.6 (+7.4%) |

the optimum is flat: row 0.06 to 0.16 and gamma 1.25 to 2 all within 1.5% of the best on both models, so one set
serves both. Talus's own chain-then-trim (drafts while each is at least 0.5, then the argmax over the verify's rows
alone) replays at 84.1 on Qwen4 against 85.8: a head step here (~1 ms, ~6% of a step) is worth counting.

**the shortlist, not changed.** the head scores the vocabulary's first 65,536 ids (Q4X_MTP_VOCAB). half of it
(32,768) makes a head step 1.05 -> 0.78 ms on Qwen4, but fewer drafts are taken (a prose answer's tokens past id
32,767: 62 of 471, against 15 past 65,535); with the rule, Qwen4 -1.5% / -1.6% (short / 32K), Qwen3.8 +2.1% / -2.3%.
Talus drafts over an English-and-code set of 40,525 ids; on the same answers it misses 13 of the code answer's 512
tokens and 51 of the prose answer's 471, against 4 and 15 for the first 65,536 ids. kept at 65,536.

**measured** (the h2h harness: osmos-api over osmos-serve, the code and prose answers above, a ~2.3K and a ~37K
prompt; 3 runs, medians; upstream main against this branch, and this branch with "draft_depth": false):

| | decode code | decode prose | prompt 2.3K / 37K | accepted / drafted (code) | (prose) |
| --- | --- | --- | --- | --- | --- |
| Qwen4-35B-A3B UD-IQ4_XS, main | 87.6 | 67.4 | 1,790 / 1,595 | 332 / 604 | 220 / 524 |
| this branch | **95.0** | **73.1** | 1,789 / 1,605 | 318 / 416 | 209 / 350 |
| this branch, draft_depth false | 87.9 | 67.4 | 1,792 / 1,605 | 332 / 604 | 220 / 524 |
| Qwen3.8-Flash-Next UD-IQ3_XXS, main | 64.0 | 35.9 | 723 / 754 | 407 / 518 | 228 / 692 |
| this branch | **65.2** | **41.4** | 721 / 752 | 403 / 464 | 216 / 387 |
| this branch, draft_depth false | 64.2 | 35.9 | 734 / 753 | 407 / 518 | 228 / 692 |

Talus on the same Qwen4 harness: 97.3 / 72.9, 310 / 426 a code answer. decode_bench (2K prompts, 128 tokens, 32K
context) drafted S = 1 / 4 / 8, by cost against the floors alone: Qwen4 77.4 / 149.8 / 211.0 against 74.1 / 147.4 /
203.8; Qwen3.8 (S = 1 / 4: eight lanes at its 84 GiB budget pass this box's free-memory floor) 50.7 / 72.1 against
51.8 / 73.0 - decode_bench's calibration text, where 91-97% of drafts are taken either way, is the rule's worst case
(a cut draft there was a token), one run each. the multi-lane rounds keep their floor (0.30 whole) and the rule under
it.

**exactness.** every decode_bench stream bit-exact across S = 1 / 4 / 8, plain, drafted and drafted with
--no-draft-depth (both models); test_mtp_q4x_gpu on Qwen3.8's head and now Qwen4's inline head: drafted == plain by
cost and under the floors alone, the rule's drafts a prefix of the floors' (Qwen3.8 31 of 49 drafts over 16 rounds,
Qwen4 18 of 27), a state taken back and a mark gone back to, a window seed, three lanes drafting at once;
slot_test.py and parallel_test.py drafted on Qwen4; make tests, asan, tsan, api-test (170, 62 skipped for models
not on this box), the installer's 85; the GPU suite 56 passed, 62 skipped, 0 failed (test_q4x_headroom_gpu,
test_fit_gpu and test_engine_room_gpu, the memory-limit probes, not run on a shared box). on the recur stack (#105 -
#107's Qwen4 with Titus's alesha-v3 at T = 3, its MTP head drafting) the same change keeps every golden id
(drafted == plain at 4 lanes, a kept conversation taken back) and decodes 52.3 / 38.0 against 47.9 / 35.5.

**the switch.** on by default; osmos-serve --no-draft-depth, osmos.json's "draft_depth": false, OsmosOptions'
no_draft_depth turn it off (the floors alone, the old rounds bit for bit). the other families refuse it by name
(OSMOS_TAKES_DRAFT_DEPTH): their drafters have their own floors.

**later**: the costs from the engine's own step (a verify row's experts read are the routed experts' share; the head
step its layer and shortlist) rather than two models' means, if a third model's optimum falls outside the flat
region; the same rule over DSpark, DFly2 and DFlash2's blocks (their costs and calibrations measured first).


### 0.26.1 (Part 2, Issue #110 reported by @aiordanescu): QSA indexer & 4-wave D-split attention on `gfx1151` (2026-12-08)

**the problem (Issue #110).** Profiling Qwen4-35B-A3B on Radeon 8060S (`gfx1151`) at 37K and 102K prompts showed
`libosmos` reading 10–15% slower than Talus (1,636 vs 1,793 tok/s at 37K; 1,533 vs 1,762 at 102K) despite reading 2×
faster on short prompts. Two `q4x`-only bottlenecks accounted for the entire gap:
1. `ix_score_blocked_kernel` (`kernels/q4x_qsa.hip`) dynamically indexed `acc[i][j][h]` over `h = 0..heads-1`, blocking
   LLVM SROA and causing a **272 B/lane scratch spill** (16 `scratch_load_b128` + 16 `scratch_store_b128` per 16-dim
   stage), plus oversized score buffers thrashing DRAM between `ix_score` and `ix_pick`.
2. `fa_kernel<256>` + `fa_merge_kernel` (`kernels/attn_core_heads.h`) spent 4 `__syncthreads()` per 16 keys (8 per 32
   keys), ran QKᵀ + softmax on wave 0 alone while waves 1–3 idled, dequantized Q8_0 via scalar byte shifts, ran scalar
   `expf`, and wrote ~100 GB of chunked `ml`/`po` DRAM partials at 102K.

**what changed (strictly `q4x` on HIP; all other families 0-ULP untouched; CUDA hardware `mma.sync` untouched):**
- **QSA indexer (`kernels/q4x_qsa.hip`, `kernels/select.h` — 0-ULP bit-exact vs `ix_score_kernel` naive):**
  - Rewrote `ix_score_blocked_kernel` to `32×64` (256 threads, 1 head per lane `h = lane & 3`, 32 VGPR accumulators,
    `ScratchSize: 0`, `VGPRs: 157`, occupancy 9 waves/SIMD), double-buffered LDS, 128-bit `float4` global loads (with
    alignment guard fallback to `ix_score_kernel`), 64-bit `float2` bank-conflict-free LDS loads, and exact ascending
    `h=0..heads-1` in-wave shuffle reduction (`osmos_shfl_f` outside control-flow divergence).
  - Capped per-piece score buffer in `ix_pick_one` at 4M floats (16 MB, rounded to multiple of `kBT=32`) to stay
    resident in Radeon 8060S's 32 MB MALL/L3 cache.
  - Added run-length coalesced LDS `atomicAdd` on hot exponent bins and early candidate gather on any pass `shift > 0`
    when `!listed && bin_n <= kCandCap` in `kernels/select.h` (0-ULP bit-exact; also passes DeepSeek and Hy4 tests).
  - Standalone microbench (`N=4096`, production `-O2 -ffp-contract=off`): 37K `17.22 -> 10.01 ms/layer` (**1.72×**),
    102K `51.25 -> 25.22 ms/layer` (**2.03×**), 262K `120.82 -> 68.18 ms/layer` (**1.77×**).
- **4-wave D-split QSA attention (`HD=256`, `kernels/attn_core_heads.h` — guarded by `if constexpr (!osmos_cuda && HD == Q4X_HEAD_DIM)`):**
  - All 4 waves own 64 dims each (2 Q8_0 blocks), keeping Q & K in registers, dequantizing via packed-f16
    `osmos_q8_dequant4_u32` (hardware-verified 0-ULP across all `2^24` pairs), broadcasting K across wave halves via
    `osmos_other_half_u`, and transposing V into a private 8 KB bank-conflict-free per-wave `vt` LDS (0 cross-wave
    barriers for V). Partial QKᵀ scores exchange through a double-buffered `s` LDS with **1 `__syncthreads()` per 32
    keys** (8× fewer barriers). Softmax runs on all 4 waves using `osmos_exp2f` and RNE `h2` `P` packing (`VGPRs=233`,
    `ScratchSize: 0`, 6 waves/SIMD on `G=8`, 5 on `G=12`).
  - `SINGLE_PASS` (`n_tok * kv_heads >= 32`) folds 128-key chunks online in registers using `fa256_merge_val`'s exact
    recurrence (zero `ml`/`po` scratch, zero merge launch, fused `gate` + `x16` epilogue), keeping **0-ULP batch
    invariance** across `SINGLE_PASS`, `SPLIT_CHUNK` (`n_tok < 16`), and `fa256_d4_many_kernel`.
  - **reverted / abandoned candidates:** `osmos_cvt_pkrtz_u32` (RTZ) raised `rel_L2` from `2.37e-4` to `3.59e-4` (switched
    to RNE `h2`, restoring `2.36e-4`); forcing `osmos_waves_per_eu(8, 8)` spilled 48 B/lane (`17.72 -> 20.38 ms`);
    `#pragma unroll 1` on `d4_store_vt16` spilled `vq[4]` (`80 B/lane`, `17.72 -> 25.15 ms`); `64×64` indexer tile
    (`27.7 ms` vs `25.2 ms` for double-buffered `32×64`).
  - Standalone microbench (`N=4096, 2050 keys`): Qwen4 `G=8` `56.61 -> 17.68 ms/layer` (**3.20×**, `rel_L2=2.36e-4` vs
    `2.37e-4`, dense prefix `7.53 -> 3.96 ms`, decode `N=1` `0.051 -> 0.021 ms`, verify `N=4` `0.072 -> 0.033 ms`);
    Qwen3.8 `G=12` `63.38 -> 19.44 ms/layer` (**3.26×**, `rel_L2=2.17e-4`).

**accuracy & quality (`q4x_kld`, 4,096 tokens, dense + sparse QSA):**
- Layer-by-layer probe on Qwen4 Q4 (`v0.26.1` vs `v0.26.0`): layers 0–2 **0-ULP exact**, layer 3 (first QSA layer)
  `rel_L2 = 2.68e-5` (`max_abs = 3.27e-5`).
- Against `v0.26.0` FP8 reference (4,096 tokens): `v0.26.0` Q4 `ppl 6.4261, kld 0.03016, top-1 91.55%` vs `v0.26.1` Q4
  **`ppl 6.4178, kld 0.03045, top-1 91.65%`**; Qwen4 FP8 `ppl 6.4469` vs `6.4464`.

**combined `v0.26.1` measurements (Issue #110 + PR #109, Strix Halo `gfx1151`, `performance`, 0 hash diffs across `S=1..8` & `drafted == plain`):**
- Needle-in-a-haystack (`qwen4-35b-a3b-q4`, `ctx=131072`, inline MTP, 100% needle OK): `2.5K` `1,842.9 ->` **1,953.8**,
  `10.9K` `1,738.1 ->` **1,979.7**, `36.8K` **1,965.5** (`+9.6%` vs Talus `1,793`), `45.6K` `1,638.9 ->` **1,941.3**,
  `101.6K` **1,881.3** (`+6.8%` vs Talus `1,762`), `127.8K` `1,487.2 ->` **1,825.8 tok/s** (`+22.8%`).
- Full depth sweep (`4K / 16K / 32K / 64K / 128K / 256K`, `0 -> D` prefill & 256 plain decode):
  - `qwen4-35b-a3b-q4` (`1M`): prefill **2,011.4 / 1,993.2 / 1,973.8 / 1,926.5 / 1,848.7 / 1,698.3 tok/s** (`+10.2–26.9%`),
    plain decode **47.45 / 46.46 / 45.81 / 44.48 / 42.11 / 38.27 tok/s** (`-11.3%` 4K -> 128K).
  - `qwen4-35b-a3b-fp8` (`1M`): prefill **1,962.1 / 1,956.0 / 1,938.2 / 1,901.3 / 1,825.7 / 1,688.4 tok/s** (`+9.7–25.9%`),
    plain decode **29.65 / 29.25 / 28.87 / 28.31 / 27.57 / 26.02 tok/s** (`-7.0%` 4K -> 128K).
  - `qwen38-ud-iq3_xxs` (`512K`, `4K..128K`): prefill **1,153.3 / 1,144.9 / 1,079.1 / 1,122.8 / 1,068.9 tok/s** (`+22.8–35.3%`),
    plain decode **30.91 / 30.34 / 30.01 / 28.80 / 26.66 tok/s**.
- `decode_bench` (`2K/128`, `32K` ctx, `S=1/2/4/8`): `qwen4-q4` plain **47.1 / 78.5 / 127.6 / 192.7**, drafted **71.2 / 114.9 / 175.2 / 243.4 tok/s**; `qwen4-fp8` plain **29.5 / 51.9 / 85.4 / 132.5**, drafted **44.0 / 74.5 / 118.6 / 168.7 tok/s**; `qwen38` plain **30.3 / 51.5 / 65.9 / 98.6**, drafted **37.9 / 73.3 / 91.6 / 120.6 tok/s**.
- `session_bench --fast --plain` (`8/8` parsed, `8/8` `drafted == plain`): `qwen4-q4` **14.8 s** (**71.8** drafted / **47.7** plain tok/s), `qwen4-fp8` **20.0 s** (**48.3** / **29.8**), `qwen38` **25.8 s** (**69.6** / **31.0**).
- `agent_bench` (`4×8`, `98,757` prompt tok, `32/32` `drafted == plain`): `qwen4-q4` **117.2 s** drafted / **136.8 s** plain (`p50/p95` TTFT `0.96 / 11.80 s`, turn done `10.29 / 21.23 s`); `qwen4-fp8` **138.5 s** / **169.0 s** (`0.85 / 12.52 s`, `12.63 / 24.29 s`); `qwen38` **186.4 s** / **215.9 s** (`2.10 / 21.06 s`, `13.51 / 35.67 s`).
- `throughput_bench` (`S=1/2/4/8`, SSD slots, `32/32` bit-exact): `qwen4-q4` drafted **75.7 / 103.9 / 131.0 / 151.0 tok/s** (`112.9 s` `S=8` wall), plain **47.7 / 72.3 / 102.2 / 124.2**; `qwen4-fp8` drafted **52.8 / 73.6 / 98.6 / 116.7 tok/s** (`134.5 s` `S=8` wall), plain **29.6 / 48.2 / 73.7 / 93.6**.
- Non-regression: live `decode_bench --against v0.26.0` on `osmos1.7b` and `minicpm5` confirmed **0 hash diffs**.

### 0.27.0: the recur module - recurrent-depth ("looped") adapters (design, 2026-12-06)

the operator's, with the maintainer's ask on #93: #93's `--loop` ran one adapter (R5-A) on one family (DeepSeek) inside
`src/ds4`; a looped adapter is a tuning any model can gain, and three formats are published (R5-A for DeepSeek-V4.1,
alesha-v3 and Loop4-HC v3.0 for Qwen4-35B-A3B and Qwen3.8-Flash-Next). so a core module, opt-in, with DeepSeek moved
onto it first and no bit of its output moved; the q4x family is the next (its own change). libosmos already runs a
native looped model (Inkling-2-Mini, "0.12.0") with the same slot formula, so the shape is the tree's own.

**the families and adapters on it** (each its own section below):

| model (family) | format | adapters | the installer's default | section |
|---|---|---|---|---|
| DeepSeek-V4.1-Flash-1017 (`deepseek41`) | R5-A | Jason Titus's v41-000060 (r5a-000300, r5a-000250) | T 2 (DSpark drafts beside it) | this one, "R5-A on DeepSeek-V4.1-Flash-1017", "DSpark beside the loop on DeepSeek" |
| Qwen4-35B-A3B (`qwen4exp`) | alesha-v3 | Jason Titus's `ckpt_best_alesha_v3`, xupremix's `ckpt_final` | Titus's, T 3 | "Qwen4-35B-A3B on recur" |
| Qwen4-35B-A3B (`qwen4exp`) | Loop4-HC v3.0 | 0xBakeer's FP32 and BF16 exports | T 3, Uniform (`--recur-prompt-split`) | "Loop4-HC v3.0 on Qwen4-35B-A3B" |
| Qwen3.8-Flash-Next (`qwen4exp`) | alesha-v3 | Jason Titus's merge `ckpt_final`, alesha-pro's `ckpt_final` | Titus's, T 2 | "Qwen3.8-Flash-Next on recur" |

one loader a format, one schedule, one runtime: a format's bridges are kinds of the one spec (R5-A's entry, alesha-v3's
gated entry and mixers, Loop4-HC's depth-attention entry and mixers over a history), and a family's forward calls the
same hooks whichever it runs. at T = 1, or without an adapter, every family is its stock forward bit for bit.

**the name**: `recur` ("recurrent-depth adapters"): `osmos.loop`, `x-osmos-loop` and `osmos_loop_stuck_total` are
osmos-api's repetition detector, and "depth" is context depth everywhere here. user docs say "looped" beside it.

**one description, per-format loaders** (`osmos/recur/spec.h`): adapter authors publish in their own formats and keep
doing so, so nothing is re-exported: each format has a loader that fills one `RecurSpec` - the core, the passes it was
trained for, its bridges (a kind, the layer it runs at, before or after it, its per-pass parts), its LoRAs (a layer, the
family's site, rank, groups, scale, core or coda), LoopCD's defaults, the files its identity hashes - and everything
after the loader sees the spec alone. the format is told by a fixed rule list (a directory with loop.json: R5-A; a
safetensors checkpoint whose sidecar says `"version": 3`: alesha-v3, `"loop4-hc-..."`: Loop4-HC; #93's move read R5-A
alone, the q4x change below added the other two); anything else is refused with the rules in the error. **every key
allowlisted**: each key of a format's files is used, checked against the model, or listed as informational with why it
is safe to skip (R5-A's `entry`, `*_sha256`, `source`, `zero_gates`; adapter_config.json's trainer notes); any other is
refused by name (`loop.json: zero_gate: not a key this build reads (format sushi-dsv41-loop-v1)`) - #93 read the keys it
knew and ignored the rest. every tensor gets one role, every role is filled once, shapes come from the model's sites.

**the family's side** (`RecurModel`, `RecurSite`): the sites it can adapt under canonical names (DeepSeek's eight:
`attn.q_a`, `attn.kv`, `attn.q_b`, `attn.o_a` in o_groups groups, `attn.o_b`, `shexp.gate`, `shexp.up`, `shexp.down`),
their shapes from its geometry, rows in a fused output and a row layout where it has them (Qwen's), and its rule for
a repeatable core (DeepSeek: #93's - no KV source, Engram or compressed KV from inside the core, the candidate blocks'
source and the decoder skip's first layer before it). R5-A's loader maps its target names (`wq_a`, ..., `shexp_w2`)
onto those sites.

**the schedule** (`osmos/recur/schedule.h`): #93's visit order and slots, model-free - pass 0 to the core's end, the
core again a pass at a time, the coda; a visit's slot its layer's on pass 0, else n_layers + (pass - 1) core + layer -
core_start (Inkling-2-Mini's `n_layers + (passes - 1) core`). each visit carries what the module does around it:
`RECUR_IN_ENTRY` / `_MIXER` / `_CD` before the layer, `RECUR_OUT_ANCHOR` / `_CD_REF` / `_EXIT` / `_MIXER` after, whether
its LoRAs are on, whether h changes across its end (`edge`: nothing fused across). `test_recur_schedule` checks every
core of every model to 24 layers, DeepSeek's 40 and 64, at T 2 .. 8, against #93's `ds4_loop_visit` / `ds4_loop_slot`.

**the runtime and the hooks** (`osmos/recur/recur.h`): `recur_make` reads and checks the adapter, and at T >= 2 puts
it on the GPU through the build's ledger (F32: each LoRA a site of a layer, the bridges' parts, the sub-batches'
anchors with the family's aux state beside them, LoopCD's reference) - before the experts, which take what is left; at
T = 1 it drops it (no module, the family's stock layers). a family's forward iterates `recur_schedule_of` in place of
its layers, indexes per-sequence state by the visit's slot, calls `recur_in` before a visit's input and `recur_out`
after its output, `recur_lora` after each adapted projection (`recur_lora_on` tells a fused fast path to step aside),
and folds `recur_identity` into its own. `RecurHooks.flush` makes h whole before a bridge reads it (Qwen's pending MoE
output; DeepSeek has none: its fusion is off at edges); `RecurRows.prompt_row` is Prompt-Split's per-row flag (unused
by R5-A).

**the kernels** (`osmos/gpu/recur_ops.h`, `kernels/recur.hip`): #93's three, renamed, the same code -
`recur_lora_add` (any power-of-two rank to 256, F32 rows or mm.h's tiled x16, groups), `recur_entry_r5a`, `recur_cd`.
`src/recur/ref.c` is each on the CPU in its kernel's summation order: `recur_lora_add` and `recur_cd` are the C
reference's bits on the GPU; the entry is within rel L2 6e-9 of it (its `tanhf` each library's, its output's
cancellation aside), on the adapter's own weights (`test_recur_ops_gpu`).

**DeepSeek on it**: `hip_ds4_recur.c` holds the forward's side - the visit (`f->next`, `f->ring` the slot, `f->visit`),
the entry's f_pre mix as the anchor's aux, the probes. #93's forward edits stay as they were (the visits loop, the next
layer for the guess and the read ahead, the window ring, no fused hc dot at a pass's last core layer). the module's
GPU bytes count in the forward's fixed part (`built()`), as #93's did in its own records, so the experts' room is
the same; its identity is #93's hash in #93's order.

**guarantees, and how each is held**: opt-in; no adapter, or T = 1, is the stock forward's launches (no module made)
and identity (`test_recur_ds4_golden`: T = 1's lines and identity the stock config's); a malformed adapter is refused
by name (`test_recur_r5a`); a row's bits are its own whatever it is batched with (every kernel sums a row in a fixed
order: `test_recur_ops_gpu`'s alone / batched cases; the golden's 1, 4 and 8 streams); #93's output is unchanged
(`test_recur_ds4_golden`, below). a drafter beside an adapter: its taps outside the core run, a core layer's are
refused by name (below, "DSpark beside the loop").

**#93's outputs, written down before the move** (`tests/gpu/test_recur_ds4_golden.hip`): on #93 rebased onto 0.25.2,
before any of this, greedy ids and every step's logits hashed for the stock forward, T = 1 with v41-000060, T = 2, T =
3 with LoopCD 0.3 (prev and first): eight short prompts alone, four and eight batched, a 5,066-token prompt read in
chunks of 4096 and of 1500, a state saved and loaded into another sequence, a mark loaded back, a held second turn -
125 lines (`~/osmos-oracle/recur-ds4-golden/golden.txt`). in the run that wrote them T = 1 was the stock config's
every line and identity, and one, four and eight streams the same bits a prompt, at every config. on the module's
build every line is the same (`test_recur_ds4_golden`: 125 of 125, identities included), and so is the server's side
(osmos-serve, greedy: the four configs' ids at one and four lanes, a turn after its conversation was set aside to a
slot and taken back the ids of one held in a lane, a drafter beside the adapter refused by name). the move found one
bug of its own before it landed: the runtime recorded two locals' addresses as a LoRA's buffers, so a looped
engine's teardown freed the wrong pointers and the next build failed - `test_engine_ledger_gpu` now builds
osmos-evo-1017 with the adapter at T = 2 and checks every byte given back.

**speed** (quick, not by the measuring protocol: osmos-serve greedy, one stream, `--budget auto`, one process a config
after a warm-up, 3 runs of 256 decoded tokens and of a ~5K-token prompt read cold; the box's platform profile as it
was, `performance`; a small osmos-serve driver, not in the tree):

| | decode tok/s (min .. max) | prompt tok/s | decode vs stock |
|---|---|---|---|
| stock | 17.0 (16.6 .. 17.4) | 528 | 1 |
| T = 2, v41-000060 | 12.1 (11.9 .. 12.4) | 344 | 0.71x |
| T = 3, v41-000060 | 9.0 (8.6 .. 9.1) | 238 | 0.53x |

the reads alone would give 40/52 = 0.77x and 40/64 = 0.63x; the rest is the entry, the LoRAs and the experts' reads
of the core's layers again (their membrane hits the same). #93 measured 12.4 at T = 2 against 19.6 stock on its own
build and budget (0.63x); not the same run, so not compared further.

**not in #93's move** (DSpark beside DeepSeek's loop, alesha-v3, and Loop4-HC on the q4x family came after it: the sections below): per-request passes
(needs row compaction and mode-tagged cache keys), an installer-written
`recur.json` naming the format (the rule list tells the three apart), the membrane's "wanted again n_layers visits on"
guess counted in visits.

#### Qwen4-35B-A3B on recur: alesha-v3, Jason Titus's adapter first (design, 2026-12-06)

the module's second family and second format: the q4x forward (Qwen4-35B-A3B, Qwen3.8-Flash-Next) runs alesha-v3
adapters - Jason Titus's `ckpt_best_alesha_v3` ([sliderforthewin/Looped-Qwen4-35B-A3B](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B):
an entry and four mixers, every LoRA zero) first, xupremix's `ckpt_final` ([xupremix/Looped-Qwen4-35B-A3B](https://huggingface.co/xupremix/Looped-Qwen4-35B-A3B):
a mixer a core layer and LoRAs on 13 sites) after. the reference math is loopedqwen-next's `loop_math.py` (MIT).

**the formats read** (`src/recur/fmt_v3.c`, `fmt_v3_map.c`, `fmt_l4hc.c`, `keys.c`): a `.safetensors` checkpoint whose
sidecar says `"version": 3` is alesha-v3's, `"loop4-hc-..."` Loop4-HC v3.0's; both read into the one `RecurSpec`, on
qwen4exp models alone (a DeepSeek model refuses them by arch). every sidecar key used, checked, informational with why,
or refused by name (`mixer_source` other than `core_exit`, `mode` other than `gated_workspace`, `loop_cd_rms_match`
false, `per_pass_conditioning` false); the loop's keys under `loop_config` when it is there (the reference's
`from_dict`). every tensor one role, shaped by the model's site on the layer's kind, F32 or BF16 (Titus: 730 tensors,
5 bridges, 202 LoRAs; xupremix: 854, 17, 210; Loop4-HC FP32 and BF16: 76, 5). `osmos/recur/fold.h` puts them in the
kernels' layouts on the host: A and B transposed, each pass's gates folded (`base + pass[slot] + rem[slot]`, tanh by
the form; `slot` clamped to `min(rows - 1, max_trained_passes - 2)`), a LoRA's B gated by its pass and an all-zero B
skipped (all 342 of Titus's at T 3).

**the family's side** (`osmos/q4x/recur.h`): the 13 sites under canonical names with widths from the geometry
(`lin.qkv`, `lin.z`, `lin.a`, `lin.b`, `lin.out` on Gated DeltaNet layers; `attn.q`, `attn.k`, `attn.v`, `attn.o` on
QSA layers; `moe.router`, `shexp.gate`, `shexp.up`, `shexp.down` on every layer - `RecurSite.kinds`, each layer's
kind in `RecurModel.kind`); the value heads: the GGUF holds them tiled (llama.cpp's converter; the kernels pair value
head h with key head h % key heads), an HF checkpoint grouped, so `lin.qkv`'s V rows, `lin.z`'s, `lin.a`'s and
`lin.b`'s rows and `lin.out`'s inputs carry a permutation (`RecurSite.perm`, applied by the fold - moves only). a core
is repeatable when it does not hold the Engram's layer (its n-gram history is one ring a sequence).

**the forward on the schedule** (`hip_q4x_step.c`, `hip_q4x_recur.c`): the step iterates the module's visits in place
of its layers; a visit runs its layer's weights over its state slot. per slot now, up to `Q4X_MAX_STATES`
(`Q4X_MAX_LAYERS + 7 x 32`): each sequence's DeltaNet state and conv history (`Q4X_SLOTS` snapshots each: rollback
moves one `cur` for every ring and trims the KV pool, as before), its QSA indexer ring, and the attention slots' paged
KV and pooled-key slabs - every slot's slabs under the sequence's one page table, so admission, the tiers and
trimming are the pool's as they were, a page wider. a state's parts and a mark's loop over slots (`MAX_PARTS` grows
with them); the identity folds the module's. the module is made before the KV pool and the experts (`kv_bytes` turns
into tokens in the forward now, a page every attention slot's). h is whole only at a mixer's norm: a layer's MoE output
waits in `b.out` / `b.inj` for the next layer's fused combine, so `RecurHooks.flush` combines it first wherever the
module reads or writes h (the same bits: combine-then-norm is the fused launch's). no adapter, or T = 1: every visit
its layer, every slot its layer's - the stock launches. refused by name: a DFlash2 drafter beside a looped core (its
taps a layer's one visit), the NPU. the MTP head reads the final residual: it drafts as before.

**gate 0** (`tools/convert/recur_zero_gates.py`): a copy of an adapter with every bridge gate zero makes each bridge
the references' short circuit (the entry the anchor itself, a mixer nothing), so at any T each pass is pass 0 again in
its own slots and the coda reads what T = 1 gives it. `test_recur_q4x_golden` holds such a copy of Titus's at T = 2
and 3, and of Loop4-HC's at T = 3, to the stock bits, every workload - the schedule, the slots, the rings, rollback,
save and mark parts and the paged slabs proven before any bridge's arithmetic ran.

**the bridges** (`src/recur/hip_recur_gated.c`, `kernels/recur_v3.hip`): each bridge's weights folded and uploaded once,
its gates a pass; the entry before core_start on passes >= 1 (`s` the last pass's exit in h, `anchor` the prelude's
end), each mixer before its core layer on passes >= 1 from the pass before's core exit (kept by `RECUR_OUT_EXIT`), F32,
no BLAS, a launch of `RECUR_BRIDGE_ROWS` (512) rows at a time - a row's sums are its own, so the launches' sizes move no
bit, and the GPU is the C reference's bits (`test_recur_bridges_gpu`, 62 cases on the references' fixtures). LoopCD:
alesha-v3's global RMS a token's hc streams, Titus's `per_stream` a stream's.

**guarantees, and how each is held**: the stock forward and T = 1 (with Titus's adapter) are the bits written by the
build before the q4x forward took the module, every workload, and T = 1's identity is stock's
(`test_recur_q4x_golden`); 1, 4 and 8 streams, a prompt in two chunk sizes, a loaded state, a mark and a rollback are
the same bits at every config, looped ones included; MTP drafted == plain, stock and looped, and a turn set aside to a
slot and taken back == one held in a lane (osmos-serve, `bench`'s `serve_golden_q4x.py`); a looped build's states are
not a stock build's (its identity). T = 1 is always the stock model: xupremix's card's "T=1 (coda on)" row is not
offered.

**speed** (quick: osmos-serve greedy, one stream, one process a config after a warm-up, 3 runs of 256 decoded tokens
and of a ~5K-token prompt read cold; UD-IQ4_XS, every expert resident):

| | decode tok/s (min .. max) | with the MTP head | prompt tok/s | decode vs stock |
|---|---|---|---|---|
| stock | 54.1 (54.0 .. 54.1) | 82.5 | 1748 | 1 |
| T = 2, Titus | 37.7 (37.3 .. 37.7) | 59.3 | 1199 | 0.70x |
| T = 3, Titus | 28.8 (28.8 .. 28.9) | 46.6 | 917 | 0.53x |

the visits alone would give 40/56 = 0.71x and 40/72 = 0.56x: the bridges (an entry and four mixers a pass, F32,
fixed order) cost little past the core's layers run again. prompt reads scale the same way.

**not in this change**: per-request passes, a DFlash2 drafter or the NPU beside a looped core, LoopCD on thinking
tokens alone (xupremix's `loop_cd_thinking`: refused with an omega). Loop4-HC's depth-attention bridges and
Prompt-Split are the next section.

#### Loop4-HC v3.0 on Qwen4-35B-A3B: depth attention and Prompt-Split (2026-12-06)

0xBakeer's [Loop4-HC v3.0](https://huggingface.co/0xBakeer/Loop4-HC-v3.0-Qwen4-35B-A3B) (Apache-2.0) loops Qwen4's
layers 12-27 with bridges that attend over depth instead of a fixed gate: the **entry** before each extra pass p is
attention over `[anchor, rms_match(s_0, anchor) .. s_{p-1}]` (the anchor and every earlier pass's core exit), each
**mixer** after layers 15, 19, 23 and 27 attends over that layer's own outputs on the passes before. Query and keys
are per-stream projections to 64 of the RMS-normalized candidates, plus a per-pass query offset and per-candidate
biases; the attended state feeds a rank-128 low-rank delta, then a tanh-gated combine. No LoRA (the zero-LoRA export:
every rank 0). Two exports, FP32 and BF16, 76 tensors each. The reference's loop is `vllm_loop4hc`'s
`modeling_loop4hc_qwen4.py`; `tests/gpu/test_recur_hist_gpu` replays it on the host and holds the module to it.

**the module's side**: the loader, the fold and the kernel (`fmt_l4hc.c`, `fold.c`, `kernels/recur_hc.hip`,
`ref_hist.c`) came with the q4x formats; this adds what runs them. The schedule keeps each **history layer**'s output
on passes 0 .. T - 2 (`RECUR_OUT_HIST`: a mixer's layer, and the core's last, whose outputs are the entry's
candidates), after the layer's mixer. The runtime's depth-attention part (`src/recur/hip_recur_hist.c`) folds and
uploads the bridges once per T (weights once, each pass's gates, query offset and candidate biases), and keeps each
sub-batch's history: taps x (T - 1) rows a token beside the anchor - for Qwen4 at T = 3, 4 x 2 = 8 rows of 32 KiB a
token. The bridges launch over at most `MM_MAX_TOKENS` rows at a time (a row's sums are its own), so their scratch is
a matmul sub-batch's whatever the step's size. At Qwen4's 4,096-token step and T = 3, by the buffers' sizes: the bridges 64 MiB (the FP32 export's values, BF16's
widened), the history 1 GiB, the bridges' scratch 273 MiB, the anchor 128 MiB (LoopCD's reference another 128) -
about 1.5 GiB, counted by the build's ledger before the experts (`test_engine_ledger_gpu qwen4-iq4xs-recur-l4hc`: every byte
counted and given back).

**Prompt-Split**: the reference's second mode (`LOOP4HC_PROMPT_SPLIT=1`, "T_prompt = 1 -> T_gen = T"): a prefill
row still runs every pass (its later passes' caches filled) but with the bridges off - its entry the anchor, its
mixers nothing - and the coda reads its first pass's exit; a decode row is bridged. Here a prompt's rows are a read
step's (`osmos_read`; the q4x forward's `reading`), a decode or a draft's verify is bridged. Under Prompt-Split the
engine **reads apart** (`OsmosFamily.apart`), so osmos-serve keeps a conversation's state at its prompt's end and
reads a turn's earlier answer again as the prompt's: the reference prefills a whole conversation with the bridges
off, and so does this. A prompt row's later passes start from the anchor and read caches of prompt rows alone, so
they repeat the first pass bit for bit, and its coda's input is pass 0's exit by the mask anyway (`RECUR_IN_SPLIT`,
after LoopCD): a fresh prompt's last row - its first token's logits - is the stock model's bits, and so is every
turn's through osmos-serve, which reads the conversation again from its prompt's end. A Prompt-Split build's
identity is apart from its Uniform one (`recur_identity`), so states and slots do not cross modes. `osmos-serve
--recur-prompt-split`, osmos.json's `"recur": {"prompt_split": true}`; refused by name for R5-A.

The flags are per row (`RecurRows.prompt_row`): a sub-batch of prompt rows only launches no bridge (the copies the
masks give), one of none launches them unmasked, a mixed one hands the kernels a flag a row. This engine's steps are
whole: a read or a decode.

**LoopCD-Hidden**: the reference's, per stream against pass 0's exit (`recur_cd` over rows of d, R5-A's kernel);
LoopCD against the pass before the last is refused on Loop4-HC by name (the option's default is R5-A's), and the
installer writes `"cd_ref": "first"` for it. The card's omega for reasoning is 0.15; the pack's default is off.

**checks** (the Strix Halo box, Qwen4-35B-A3B UD-IQ4_XS):
- `test_recur_hist_gpu`: the real adapter through `recur_make` on Qwen4's shape, its schedule run over a stand-in
  forward (each layer one fmaf of h), against a host replay of `vllm_loop4hc`'s loop made of the C reference's ops -
  bit for bit, T 2, 3 and 4, LoopCD off and on, Uniform and Prompt-Split with every, no and some rows a prompt's; a
  prompt row the stock forward's bits, every other moved; each row alone the same; a 2,051-row step's rows the bits
  of their own steps. A mutant runtime (a mixer reading the exits' history, not its own layer's) fails it.
- `test_recur_bridges_gpu` (the kernels against the C reference and the reference modules): 62 cases, the real FP32
  and BF16 exports' entry and mixers among them.
- `test_recur_q4x_golden`: the golden file's lines the same bits (the stock forward, Titus at T = 1, the gate-0 Titus
  and Loop4-HC copies at T = 2 and 3 - Loop4-HC's now through its real kernels with zero gates); Loop4-HC at T = 1
  with Prompt-Split asked the stock bits and identity; at T = 3, Uniform and Prompt-Split, LoopCD off and 0.15: one,
  four and eight streams the same bits, a 5,719-token prompt read in chunks of 4,096 and of 1,500 the same, a saved
  and loaded state, a mark and a rollback continuing as the sequence did; Prompt-Split's every prompt's last row the
  stock bits and first token, Uniform's moved; a config's saved state refused by the next config's engine, each a mode
  apart.
- osmos-serve (greedy; MTP inline): drafted == plain in both modes (the head drafting); one, four and eight lanes the
  same ids; a turn taken back from its slot == the turn held in a lane, both modes; Prompt-Split: every prompt's first
  token the stock one's, and a held second turn == the conversation read whole by a new server; with `--no-int8` the
  engine reads apart under Prompt-Split alone (with the int8 decode on, every Qwen4 build does).
- `make tests`, `make asan`, `make tsan` (57 each), `make api-test`, the installer's tests; every commit builds and
  passes the host tests; `make gpu-tests`: 52 pass, 70 skip (their packs not on the box), 0 fail.

**speed** (quick: osmos-serve greedy, one stream, no drafting, one process a config after a warm-up, 3 runs of 256
decoded tokens and of a ~5K-token prompt read cold):

| | decode tok/s (min .. max) | prompt tok/s (min .. max) | vs stock (decode, prompt) |
|---|---|---|---|
| stock | 54.1 (54.1 .. 54.1) | 1,732 (1,720 .. 1,732) | 1, 1 |
| Uniform, T = 3 | 25.4 (25.4 .. 25.4) | 807 (807 .. 808) | 0.47x, 0.47x |
| Prompt-Split, T = 3 | 25.4 (25.4 .. 25.4) | 966 (966 .. 966) | 0.47x, 0.56x |

the layers' reads alone would give 40/72 = 0.56x; the rest is the bridges (at T = 3 a decode step runs ten depth
attentions, each of a handful of blocks at one row: latency, not bandwidth) and the extra passes' states. A
Prompt-Split prompt launches no bridge, so it reads ~1.2x Uniform's; its decode is Uniform's.

**the bridges' kernels, fast (2026-12-08)**: the speed above was the bridges' latency. `attn_kernel` ran one block a
row-stream - 4 workgroups for a decode row, each query sum a 512-step run of loads that did not overlap - and the
shared low-rank product (`kernels/recur_v3.hip`, alesha-v3's too) a block a chunk, each a long run of loads. Both now
have a fast path with every value the same bits (the C reference unchanged; #93's `e1d9af2` did the same for R5-A's
LoRA kernels): `stats_kernel` (m_j, u_j: the same runs and tree), `qk_kernel` (q and every k_j - a thread holds a
value's four parts side by side, row i feeding part i % 4, which is each part's run in i order; the projections staged
through LDS a whole float4 row at a time, the next stage's loads in flight; a decode step's tile chosen by its rows, a
prefill tile of 32 rows sharing every load) and `mix_kernel` (logits, softmax, s, the normalized inputs); the low-rank
product's parts the same way (`part_fast_kernel`: a value's parts side by side, a decode row over column groups x
chunks) and its B product with the chunks' sums folded in (`b_fast_kernel`). The scales and q/k live in scratch the
low-rank product has not written yet: no memory beyond `recur_bridge_scratch`'s (the ledger's numbers unchanged).
Other shapes keep the old kernels. `tools/bench/recur_hc_bench` (Loop4-HC's shapes, each call's bits against the C
reference), ms:

| rows | Loop4-HC T=3 step (10 calls), before | after | alesha-v3 entry / mixer, before | after |
|---|---:|---:|---|---|
| 1 | 4.54 | 0.78 | 0.172 / 0.164 | 0.059 / 0.039 |
| 4 | 10.34 | 0.86 | 0.241 / 0.231 | 0.063 / 0.040 |
| 8 | 17.98 | 1.02 | 0.333 / 0.321 | 0.070 / 0.044 |
| 2048 | 420.3 | 119.3 | 22.8 / 12.3 | 9.2 / 5.6 |

End to end (osmos-api over osmos-serve, 512-token greedy answers, ~2.3K and ~37K prompts; tok/s): Uniform T=3
without MTP decodes 25.0 -> 29.8, with MTP 40.6 -> 50.5 (code) and 32.7 -> 40.1 (prose); its prompts 837 -> 959
(~2.3K) and 764 -> 860 (~37K). Prompt-Split's prompts launch no bridge and read as before; its decode moves as
Uniform's. alesha-v3 (Titus) T=3 without MTP 28.3 -> 30.4. MTP acceptance unchanged.

**not in this change**: copying a prompt's first-pass states into its later passes' slots in place of running them
(under Prompt-Split, read apart, they are the same bits: a prompt step could cost about a stock one); the depth
attention's decode launches batched across bridges; per-request passes or mode; quality (the card's).

#### Qwen3.8-Flash-Next on recur: alesha-pro's adapter and Jason Titus's merge of it (design, 2026-12-07)

the q4x forward's other model, the same code: Qwen3.8-Flash-Next is qwen4exp at `D = 2560`, 48 layers (36 Gated
DeltaNet, 12 QSA), 48 value heads over 16 key heads, 512 experts (top 10), the shared expert 640 wide; its adapters'
core is `[16, 32)` (4 of the core's 16 layers QSA), coda LoRAs on 32-39. two published alesha-v3 checkpoints, both
863 F32 tensors: alesha-pro's `ckpt_final` ([alesha-pro/Looped-Qwen3.8-Flash-Next](https://huggingface.co/alesha-pro/Looped-Qwen3.8-Flash-Next),
MIT: SFT then GSPO RLVR, trained at T 4, run at T 2 on its card) and Jason Titus's merge of it with a direct-answer
tuning ([sliderforthewin/Looped-Qwen3.8-Flash-Next](https://huggingface.co/sliderforthewin/Looped-Qwen3.8-Flash-Next),
MIT, from [jasontitus/loopedqwen-next](https://github.com/jasontitus/loopedqwen-next): T 2). nothing in the loader,
the fold, the kernels or the forward was Qwen4's alone; this change adds the checks, the tests and the installer's
entries.

**read**: an entry and 16 mixers (17 bridges), 210 LoRAs (140 on the core's 13 sites - 12 Gated DeltaNet layers x 9,
4 QSA layers x 8 - and 70 on the coda's), pass slots 0 .. 6, trained 4 (alesha-pro's) and 2 (Titus's); none all zero.
their 9 `dflash_bridges.*` tensors (a DFlash2 drafter's bridges at layers 25, 35, 45: no drafter here taps a looped
core) are accepted unused by name, and said: osmos-serve's load line (`recur_line`, `OsmosStats.recur`) is
`NOTE recur: ckpt_final.safetensors (alesha-v3): core [16, 32), T 2 (trained 2), 17 bridges, 210 LoRAs (0 all zero,
skipped), 9 tensors unused (dflash_bridges.*), 651.1 MiB`.

**gate 0 with trained LoRAs**: `recur_zero_gates.py --loras` zeroes every `lora_b` as well as the 102 gates, so each
LoRA is all zero and skipped and a pass is pass 0 again in its own slots: the stock bits at T 2 and 3.

**guarantees, and how each is held** (`test_recur_q38_golden`: `test_recur_q4x_golden`'s workloads on this model, its
golden file written by the build before the q4x forward took the module, UD-IQ3_XXS with every expert resident): the
stock forward on this branch, T 1 with either adapter (identity stock's too) and gate 0 (alesha-pro's at T 2 and 3,
Titus's at T 2) are those 25 lines' bits; alesha-pro's adapter at T 2, 3, 4 and Titus's at T 2, 3 are bit-same at 1, 4
and 8 streams, across two prompt chunkings, a loaded state, a mark and a rollback (their 125 lines held after);
osmos-serve: MTP drafted == plain (gate 0, Titus T 2, alesha-pro T 2), 4 lanes == 1 lane, a set-aside turn == the
held one, gate 0's ids stock's; `test_engine_ledger_gpu qwen38-ud-iq3_xxs-recur` every byte back. refused by name as
on Qwen4: a DFlash2 drafter or the NPU beside a looped core (the installer refuses `--recur` with `--npu` at T 2 or
more before fetching anything).

**memory** (osmos-serve as `qwen38-ud-iq3_xxs` runs it: 512K, its MTP head, `--parallel 4`): a looped core's 4 QSA
layers are paged KV slabs again per extra pass - the KV pool is 7.72 GiB stock, 10.09 at T 2, 12.47 at T 3 - and the
adapter on the GPU is 651 MiB at T 2 (698 at T 3); the 12 DeltaNet layers' states per pass are a sequence's own.
`--budget auto` sizes every build to the GPU and keeps 8 GiB of RAM free, looped ones included (94.9 GiB at T 2, 93.3
at T 3, against 96.8 stock). with 16 GiB or more of the machine left for other work and every expert resident: stock
at `--budget 86`, T 2 at 84, T 3 at 82.

**speed** (quick: osmos-serve greedy, one stream, one process a config after a warm-up, 3 runs of 256 decoded tokens
and of a ~5K-token prompt read cold; UD-IQ3_XXS, every expert resident, `--budget auto`):

| | decode tok/s (min .. max) | with the MTP head | prompt tok/s | decode vs stock |
|---|---|---|---|---|
| stock | 31.3 (31.3 .. 31.4) | 73.8 | 1025 | 1 |
| T = 2, Titus | 17.4 (17.4 .. 17.5) | 46.9 | 645 | 0.56x |
| T = 2, alesha-pro | 17.4 (17.4 .. 17.4) | 47.7 | 645 | 0.56x |

the visits alone would give 48/64 = 0.75x: here the 210 LoRAs (F32, fixed order, every site of the core's layers and
the coda's) cost as much again - Titus's Qwen4 adapter, whose LoRAs are all zero, ran at 0.70x. prompts lose less
(0.63x).

**not in this change**: a pass count per request, LoRAs folded into the base weights, a DFlash2 drafter or the NPU
beside a looped core, LoopCD on thinking tokens alone (alesha-pro's `loop_cd_thinking`: refused with an omega), the
1M context with an adapter (not measured).

#### DSpark beside the loop on DeepSeek: a drafter's taps outside the core (design, 2026-12-06)

#93 refused any drafter beside a loop adapter (`hip_ds4_loop.c`, then `hip_ds4_recur.c`: "its taps a layer's one
visit; a looped core visits it T times"), every tap alike. DSpark taps the streams' mean entering layers 37, 38 and 39
(its `dspark.json` targets; DESIGN.md's drafter section), and R5-A's core is [24, 36): those layers are in the coda,
one visit a token at T = 1 or T = 3 alike. so the refusal now names what it was about:

**the rule** (`recur_taps_ok`, `osmos/recur/schedule.h`): a tap on a layer outside the core is taken at that layer's
one visit, where the stock forward has it - `layer_in` takes it after the visit's module input (the coda has none but
LoopCD's, at layer core_end, which DSpark does not tap), as it does without an adapter. a tap on a core layer is
refused by name at build (the layer, the core, T): a core layer is visited T times and which visit a drafter was
trained for is not defined (Talus reads the last, `loop_tap_pass`). nothing in this tree taps a core: no rule is
written for a case no drafter meets.

**why the bits hold**: drafts only propose. a round's verify is an ordinary step of the looped model over the draft
rows, every kernel (the module's too) sums a row in a fixed order, so a kept row's logits are the plain decode's at
that position; a rejected draft's rows are rolled back (`oseq_rollback`: every slot's window ring by position, as
the stock forward's) and the drafter seeded from the kept rows. what the loop does change is the states that reach
layers 37-39: DSpark was trained on the stock trunk's, so its acceptance can fall, never the output.

**tests**: `test_recur_schedule` (taps outside the core taken, each core layer's refused by name, T 2 .. 8, the
stock schedule any), `test_recur_ds4_draft` (DSpark drafting with osmos-serve's rounds - `oseq_draft_all`, one verify
step for every sequence, the rejected rows rolled back, `oseq_seed_all` - at stock, T 2, T 3 and T 3 with LoopCD
0.3: greedy ids and every kept row's logits hashed, one stream, four and eight together, a state saved and a mark
taken right after a round's rejected drafts went back and each continued drafted, a 6-token rollback read again
drafted, a held second turn - the golden file's lines, written by #93's plain forward; T 3 without LoopCD, which the
file does not have, the same engine's plain decode), `test_engine_ledger_gpu osmos-evo-recur-dspark` (every byte
back), `test_recur_ds4_golden` (125/125, unchanged). osmos-serve: DSpark drafted == plain at stock, T 2, T 3 and
T 3 + LoopCD over four lanes, the ids #93's plain build gave; a set-aside turn drafted, the held one's ids (a small
driver, out of tree).

**speed and acceptance** (quick, not by the measuring protocol: osmos-serve greedy, one stream, `--budget 90`, one
process a config after a warm-up, 3 runs of 384 decoded tokens, three chat-rendered asks for long answers - an
explainer, a story, code; every run its full 384; v41-000060, LoopCD off; rounds = produced - 1 - accepted, the share
with none accepted read off the token stream's bursts):

| | decode tok/s | with DSpark | DSpark's gain | accepted a round | of drafted | rounds with none |
|---|---|---|---|---|---|---|
| stock | 16.6 | 23.1 | 1.39x | 1.64 | 56% | 29% |
| T = 2 | 11.3 | 16.9 | 1.50x | 1.67 | 57% | 29% |
| T = 3 | 8.6 | 13.6 | 1.58x | 1.55 | 54% | 31% |

the drafter keeps its acceptance under the loop: T = 2 the stock trunk's, T = 3 a little under (1.55 against 1.64 a
round), although DSpark was trained on the stock trunk's states at layers 37-39. it gains more there because a
looped verify step costs more, and a draft accepted saves one. a looped T = 2 with DSpark decodes as fast as stock
without it.

On this `0.26.0` + optimized-`recur` build (`decode_bench.py`, 2K/128, 32K ctx, `performance`, `v41-000060`, 100%
`drafted == plain` bit-exact): `osmos-evo-1017` T = 2 decodes **20.3 / 31.9 / 40.1** drafted vs 13.0 / 21.3 / 34.4
tok/s plain (`S=1/2/4`); `osmos-evo-1017-fast` (`keep=271`, wholly resident) T = 2 decodes **23.6 / 35.2 / 45.2**
drafted vs 15.3 / 24.8 / 37.2 tok/s plain (`S=1/2/4`, matching unpruned stock drafted at `S=4`); and `keep=271`
T = 3 decodes **18.6 / 29.0** drafted vs 12.3 / 20.0 tok/s plain (`S=1/2`).

#### R5-A on DeepSeek-V4.1-Flash-1017: #93's loop, the module's first (design, 2026-12-02)

(the options here were #93's `--loop` names before the module took them over: `--recur`, `--recur-passes`, `--recur-cd`,
`--recur-cd-ref`, osmos.json's `recur`; the files named are the module's now.)

the operator's: sliderforthewin's [Looped-DeepSeek-V4.1-Flash](https://huggingface.co/sliderforthewin/Looped-DeepSeek-V4.1-Flash)
(R5-A, a recurrent-depth adapter of the stock model) served by the DeepSeek family, its math jasontitus's
[dsv41-loop-eval](https://github.com/jasontitus/dsv41-loop-eval) (MIT: `vllm_loop/DESIGN.md`, `dsv41_loop/math_ops.py`,
`plugin.py` - the vLLM plugin this follows, op for op). nothing of the model changes; the adapter is ~126 MB of F32
(v41-000060, the default; an r5a checkpoint ~141 MB).

**the schedule** (`recur_schedule`, `fwd_visit`): the prelude (layers 0-23) once, the core (24-35) T times, the coda
(36-39) - n_layers + (T - 1) x 12 visits, every sub-batch through a visit before the next, as through a layer.

- pass 0 is the stock core. before pass p >= 1, the **WorkspaceEntry** mixes the 4 streams with the anchor (the
  streams after layer 23: `out = a + tanh(gs) (s_hat - a) + gm ((cat(s/rms s, a/rms a) A) B)`, `s_hat = s/rms(s)
  rms(a) / rms(s/rms s)`, eps 1e-6), its slot `min(p, trained - 1)`; zero gates the anchor itself (copied, the
  reference's short circuit). every pass enters layer 24 with the anchor's pre mix (layer 23's FFN pre), the coda with
  the last pass's.
- a pass p >= 1's core layer has its own window ring (the schedule's slot: n_layers + (p - 1) 12 + l - 24) - the
  reference's per-pass 128-token SWA caches; a sequence keeps n_layers + (T - 1) 12 rings, saved, marked and loaded
  with the rest. the core reads the prelude's compressed KV and indexer keys (layer 20's: `ds4_recur.c` refuses a core
  layer that is a KV source, Engram's, or reads a source in or past the core) and writes nothing else.
- index-source layers 24, 28, 32 run their indexer again on each pass, on the pass's adapted latent (the reference's
  "refined qr") - nothing to add: `select_rows` runs at each visit of an index source.
- **LoRA** (rank 16, scale alpha / rank 2.0, F32: `recur_lora_add`) at 8 sites: wq_a and wkv onto their outputs before
  the norms (input attn_x), wq_b onto the heads' queries before RoPE (input the normed latent), wo_a a group at a time
  onto its o_lora (input wo_a's own x16), wo_b onto the attention's output, the shared expert's w1 / w3 before the
  SwiGLU and w2 onto its output (input the SwiGLU's). on core layers for p >= 1, on the coda when T > 1 - the coda
  layers the adapter's `coda` lists: 36-39 in the r5a checkpoints, 36-37 in v41-000060, whose layers 38-39 are the
  stock ones (the author's change for a reasoning that closes; measured below).
- **LoopCD-Hidden** (`--recur-cd omega`, 0 off): `pushed = f + omega (f - r)`, `out = pushed rms(f) / rms(pushed)` on
  the streams before layer 36, r the streams after pass T - 2 (`prev`) or pass 0 (`first`). T >= 2 alone.
- **T = 1 is the stock forward**: the adapter read and checked, then dropped - `f->recur` NULL, `n_visits = n_rings =
  n_layers`, `fwd_visit(v)` = layer v, ring v, no site adapted, `next` = l + 1 - the same launches in the same order,
  the identity (`forward_identity`) unchanged.

**what moved for every model**: the step's loop is over visits, not layers; the next layer (the decode's guess, a
prompt's read ahead, `layer_out`'s fused next hc dot) is `f->next`, not `l + 1`; the attention's window ring is
`f->ring`, not `ring[l]`. without a loop each is the old value.

**the boundaries**: `layer_out` does not fuse the next visit's hc dot at layer 35 when looped (the entry or LoopCD
changes the streams between). the decoder skip's reach counts the loop's visits past dec: (n_visits - 1 - dec)
(window - 1) + 1. the expert membrane sees layer 24 visited again after 35 - a visit like any other (a different
layer from the last), its holds released at the next; its "wanted again n_layers visits on" is a guess about reuse, not
a correctness rule (a follow-up: n_visits there).

**where the bits are not the reference's**: the streams are F32 (the reference's BF16 rounds the entry, LoopCD and
every delta once to the anchor's dtype - osmos keeps F32 throughout, as its stock forward does); wo_a's adapter reads
wo_a's own input (rotated back, FP8-rounded, f16 - osmos's stock path), the reference's an unquantized BF16 copy of
it (`requires_unquantized_input`); every sum is F32 in a fixed order (`recur.hip`: a token's bits the same alone
or batched). against `math_ops.py` in F32 on the CPU, at the adapter's own weights: the entry 9.7e-9 rel L2, LoopCD
7.9e-8, the 8 sites 3.7e-7 .. 1.1e-6 (`tests/gpu/test_recur_ops_gpu.hip`, cases `tools/convert/recur_cases.py`).

**refused, named**: a drafter with a loop (its taps are a layer's one visit), a forward of fewer than every layer,
passes outside 1 .. 8, a non-finite omega, `control: true` (adapters on pass 0: not implemented),
`delta_rms_match: true` (the reference's other entry - `tanh(gm)` times the delta scaled to the anchor's rms: not
implemented; false or left out is the entry above, `gm` times the delta, and v41-000060 says false), a
`coda_lora_layers` that is not the count of `coda`'s layers (v41-000060's 2), any adapter `recur_spec_open` does not
map whole (every tensor one role, 488 of 488 on r5a-000300, r5a-000250, r5a-000225, r4bp-000200, 428 of 428 on
v41-000060 - its coda 60 tensors, 2 layers of 30, not 120), and the option on any other family (`OSMOS_TAKES_RECUR`).

**memory**: T = 2 adds the adapter (~126 MB, v41-000060; ~141 MB an r5a checkpoint), an anchor a sub-batch (step x 4
x 5120 F32: 168 MB at 2,048 tokens), the same again for LoopCD's reference when omega is not 0, and 12 window rings a
sequence (~1.1 MB each at a 2,048-token step). taken before the experts' budget, as the drafter's is.

**options**: `osmos-serve --recur <path> --recur-passes T [--recur-cd omega] [--recur-cd-ref prev|first]`; osmos.json
`"recur": {"path": ..., "passes": T, "cd": omega, "cd_ref": "prev"|"first"}`. the default here is
`checkpoints/v41-000060`, T 2, omega 0. how it got there: the adapter card's recipe for a low-bit base,
`checkpoints/r5a-000250`, T 2, omega 0.3, was tuned on sushi's STQ-1.75bpw packs and degrades into word salad on
osmos-evo-1017 (below), so the first default was `r5a-000300`, T 2, omega 0 (the card's full-precision recipe); on
this ~2-bit pack r5a-000300's reasoning sometimes never closes on a casual first turn under an agent's system prompt;
v41-000060 - the author's newer checkpoint, the coda's LoRAs on layers 36-37 alone - closed every run measured
(below). the card's main setting for v41-000060 is T 3, omega 0.3, reference prev, with T 2, omega 0 its
lower-latency one: T 2, omega 0 is the default here (12.4 tok/s against ~9 at T 3 in the runs below; omega 0.3 was
r5a-000250's word salad on this pack, and 15 short runs at T 3 do not clear it for long generations).

**the installer**: `osmos_install.py osmos-evo-1017 --recur [v41-000060|r5a-000300|r5a-000250] [--recur-passes T] [--recur-cd omega]`
(opt-in, ~126 MB; an r5a checkpoint ~141 MB). `packs.json` pins the adapter's three checkpoints file by file
(`sliderforthewin/Looped-DeepSeek-V4.1-Flash`: v41-000060 at commit 832ac22, SHA-256s the Hub's, its three safetensors'
also its loop.json's own; the r5a two at commit fd4a694, SHA-256s the Hub's and `SHA256SUMS`'s); a pack names its
`recur` adapter, the manifest's `recur` gives each checkpoint's files, passes and omega (and its `format`: `r5a`) - v41-000060, T 2, omega 0 by default;
r5a-000300 (T 2, omega 0: the default before it) and r5a-000250 (T 2, omega 0.3: the card's STQ recipe) on request.
The checkpoint is laid out as its own tree under `<pack>/recur/` and osmos.json gets
`"recur": {"path", "passes", "cd"}`; a run without `--recur` writes osmos.json without it. `--recur --rig` is refused until
the release rig builds is one that runs the module (`recur.<id>.since`: 0.27.0); `--rig-dev` registers this checkout's own.

**stage 2: on the model** (Strix Halo gfx1151, 128 GB; the osmos-evo-1017 pack; drafter off; one model loaded;
`osmos-api` with `reasoning_effort: "high"`; the code before its rebase onto 0.22.2, which changed only the installer):

- `test_ds4_loop_gpu` (now `test_recur_ops_gpu`) on the GPU: every op the same bits in place, alone and batched, and against `math_ops.py` as
  above.
- **gate 0, the reference's**: an adapter copy with the entry's `gs`/`gm` and every `lora_b` zeroed (so the entry is
  the anchor and every delta 0), T = 2, temperature 0, 1,500 tokens: the token ids T = 1's (`--loop-passes 1`) one for
  one (8,031 characters, past 512 rows). the per-pass rings, positions, the ring's wrap past 128, the indexer's re-run,
  the entry's short circuit and the visit schedule do not move a token when the adapter adds nothing.
- prompts of 1.2K, 6K and 20K tokens, and a 3-turn chat on held sequences, at T = 2: coherent, so not a cache,
  position or prefix-reuse edge.
- **checkpoints at T = 2, omega 0** (an essay at temperature 1.0, seeds 3, 4, 5, 800 tokens; "How many ways are there
  to tile a 3x8 rectangle with 2x1 dominoes? Work it out carefully and give the final number." at temperature 0, 3,000
  tokens; one run each):

  | | essays | the domino prompt (answer 153) |
  |---|---|---|
  | T = 1 | clean | 153, 2,981 completion tokens (7,249 reasoning characters) |
  | r5a-000300 | clean | 153, 2,271 completion tokens (5,745): -24% |
  | r5a-000225 | one odd seam in seed 3's reasoning | 153, but the answer ran into the 3,000-token cap |
  | r5a-000250 | seed 3's reasoning drifts into made-up facts | not finished (the run was stopped) |

- **r5a-000250 with omega 0.3** (the card's STQ recipe; this branch's first default): an essay at temperature 1.0,
  seed 3, turns to word salad within ~150 tokens, the same bits on a rerun; seed 4 is clean. with omega 0, or with the
  core and coda `lora_b` zeroed, both are clean: the salad needs the LoRA and LoopCD together. every LoRA site, the
  entry, LoopCD and the indexer's selection were checked against the vLLM plugin, the trainer
  (`jasontitus/mlx-stq-trainer`) and [beamivalice/sushi#280](https://github.com/beamivalice/sushi/pull/280): the same
  semantics. the card tuned that pair on another quantization (STQ 1.75 bpw); osmos-evo-1017 is IQ2_XXS / Q2_K experts with
  Q5_K attention. why it breaks here was not found.

**v41-000060 and the reasoning that never closes** (2026-12-05; Strix Halo gfx1151, 128 GB; the osmos-evo-1017 pack;
drafter off; a 128k context; `osmos-api`, one request at a time, not streamed; the build before this change's two
loader checks, which move nothing in the forward of an adapter they accept):

- **the fault**: with r5a-000300 at T = 2, omega 0, a casual first turn (a greeting) under a coding agent's system
  prompt and tools sometimes reasons to the token limit and never closes (`</think>` does not come, no answer); without
  the loop the same request always closes. the request is published, unedited, with its seeds
  ([the repro](https://gist.github.com/aiordanescu/a63ee09d2d90018534726819a15851ab); upstream:
  [jasontitus/dsv41-loop-eval#3](https://github.com/jasontitus/dsv41-loop-eval/issues/3)): 2,972 prompt tokens,
  `reasoning_effort: "medium"`, temperature 1.0, top_p 1.0, max_tokens 4,000.
- **the same request, the adapter alone changed** (turn 1 on seeds 1-15, turn 2 - the reply and one more casual
  message - on seeds 1-6; one run each, seed 6 twice):

  | | r5a-000300, T 2 | v41-000060, T 2 | v41-000060, T 3, omega 0.3 | no loop (turn 1: seeds 1-9) |
  |---|---|---|---|---|
  | turn 1: never closed (`length` at 4,000 tokens) | 1 of 15 (seed 6) | 0 of 15 | 0 of 15 | 0 of 9 |
  | turn 1: closed past 1,000 tokens | 1 of 15 (seed 14: 2,717) | 0 of 15 | 0 of 15 | 0 of 9 |
  | turn 1: completion tokens, least / median / most | 17 / 120 / 4,000 | 10 / 30 / 82 | 9 / 22 / 172 | 9 / 47 / 103 |
  | turn 1, seed 6 | `length`, 4,000 tokens, no answer | `stop`, 34 tokens; the same bytes on a rerun | `stop`, 9 tokens | `stop`, 9 tokens |
  | turn 2: completion tokens | 47-342, all closed | 39-113, all closed | not run | 51-140, all closed |
  | decode in these runs | 12.1 tok/s | 12.4 tok/s | ~9 tok/s | 19.6 tok/s |

  v41-000060's 37 runs (22 at T 2, 15 at T 3) have none past 172 tokens; the longest reasoning among them is 333
  characters and reads as ordinary. the T 3, omega 0.3 column is the card's main setting, run once on turn 1: no word
  salad in these 15 short runs (r5a-000250 with omega 0.3 gave it on this pack within ~150 tokens of an essay).
- **what the adapter changes**: its loop.json is r5a-000300's but for `coda` and `adapters.coda.layers` ([36, 37], not
  [36, 37, 38, 39]), `coda_lora_layers: 2`, `delta_rms_match: false` and the source and hash fields; its coda file is
  half the size (15,702,312 bytes, 60 tensors). the loader took it before this change (`coda` against
  `adapters.coda.layers`, an adapter on the layers that have tensors); the change is the two keys checked and the
  test's coda the checkpoint's own.
- **not run again**: the live agent session (streamed, a fresh random seed a run, max_tokens 32,768), which failed 2 of
  2 with r5a-000300, and a longer 5.4K-token agent prompt that failed 3 of 3 with it - so "cleared" is this request
  on these seeds, not every agent turn. the speeds are these short runs' decode as served, not a benchmark by the
  measuring protocol. no eval was run on v41-000060 here (the card's are its author's, at full precision); the
  essays and the domino prompt of stage 2 were not repeated with it. the GPU tests were not rerun for this change
  (it touches the config reader, the installer and the host test; no kernel, no forward).

**not measured** (when #93 was written; the module's golden test has since measured T = 1 against no adapter, a
saved-and-loaded state's continuation and four and eight streams at T = 2 and 3, bit for bit): the fingerprint tests
(`test_lane_gpu`, `test_drafter_gpu`, `test_model_gpu`, `test_batch_gpu`, `test_longctx_gpu`, which need the UD-IQ1_M
pack) with an adapter; KL against T = 1; speed by the measuring protocol (decode and prompt tok/s at T = 1, 2, 3 - T = 2 adds 12 of
40 layers' reads, so ~0.75x of stock decode was the expectation; the short runs above gave 12.4 against 19.6 tok/s,
0.63x); any eval past the prompts above. one prompt at temperature 0 (the essay) reasons without closing at T = 2 with
r5a-000300 ("Final. Ok. Let's write." to the token limit); whether T = 1 does the same on it, and whether v41-000060
does, is not checked. LoopCD applies to every row here; sushi applies it only to thinking requests.

### 0.27.1: Qwen4 `2026-12-07` MTP head (`Q4X_MTP_BLOCK=8`), `served_name`/`ignore_fields`, and `api`/`serve` audit & hot-path streamlining (2026-12-09)

- **Qwen4 `2026-12-07` MTP head + `Q4X_MTP_BLOCK = 8`:** With Qwen's updated MTP layer (`Qwen/Qwen4-35B-A3B` `e45bb952` / `Qwen4-35B-A3B-FP8` `96ea0a85`, pinned in `packs.json` for both `qwen4-35b-a3b-q4` via PR #116 and `qwen4-35b-a3b-fp8` via `mrsirg97-rgb/Qwen4-35B-A3B-FP8-GGUF` `15ab7f32`), conditional acceptance stays high past draft 5. Raising `Q4X_MTP_BLOCK` from `5` to `8` (`include/osmos/q4x/forward.h`) uses zero additional VRAM (`Q4X_MAX_BACK = 8`, `OSMOS_MAX_BLOCK = 8`), preserves dynamic cost-depth early stopping on uncertain prose and Qwen3.8 (`0` hash diffs vs `v0.27.0`), and delivers exact `v0.26.1`-matched benchmark gains with **0 hash diffs vs `v0.26.1`** across all runs (`osmos-prompts` / `rig-resume-oneshot.v2.json`):
  - `decode_bench` (`2K/128`, `32K` ctx, `S=1/2/4/8`): `qwen4-q4` plain **47.1 / 79.4 / 127.1 / 193.5**, drafted **97.5 / 143.8 / 208.8 / 296.8 tok/s** (`87.9–95.4%` acc, **+19–37%** vs `v0.26.1`); `qwen4-fp8` plain **29.4 / 51.7 / 85.3 / 132.0**, drafted **62.0 / 96.6 / 151.3 / 199.4 tok/s** (`85.2–97.6%` acc, **+18–41%**).
  - `session_bench --fast --plain --sampled` (`8/8` parsed, `8/8` exact vs `v0.26.1`): `qwen4-q4` **12.6 s** (**120.8** drafted / **47.6** plain tok/s; **126.6** / **12.2 s** greedy), `qwen4-fp8` **16.6 s** (**77.6** drafted / **29.9** plain tok/s; **82.8** / **15.3 s** greedy).
  - `agent_bench` (`4×8`, `98,757` prompt tok, `32/32` exact vs `v0.26.1`): `qwen4-q4` **101.4 s** drafted / **136.6 s** plain (`p50/p95` TTFT `0.98 / 11.81 s`, turn done `8.84 / 19.94 s`, **−13.5%** wall); `qwen4-fp8` **114.4 s** drafted / **169.1 s** plain (`0.88 / 11.27 s`, `9.97 / 21.35 s`, **−17.4%** wall — beating `v0.26.1` Q4's `117.2 s`).
  - `throughput_bench` (`S=1/2/4/8`, SSD slots, `kv_tokens=65536`, `32/32` exact vs `v0.26.1`): `qwen4-q4` drafted **151.2 / 159.8 / 177.1 / 178.3 tok/s** (`95.6 s` `S=8` wall, **−15.3%**, `91–96%` acc), plain **47.8 / 72.4 / 102.4 / 126.0**; `qwen4-fp8` drafted **103.3 / 111.5 / 136.8 / 155.1 tok/s** (`106.7 s` `S=8` wall, **−20.7%**, `91–96%` acc — beating `v0.26.1` Q4 at every stream count), plain **29.5 / 48.4 / 73.6 / 93.9**.
- **`osmos-api` & `osmos-serve` hardening, hot-path streamlining, and `SCOPE.md` memory safety:** Landed PR #117 (`served_name` + `ignore_fields` in `osmos.json`), 25 correctness fixes across `tools/api/` and `tools/serve/`, and a full latency + single-owner lifetime pass: early first/bonus-token emission before draft+verify (`−64.5 ms` live TTFT on Q4 `decode_bench`), coalesced 64 KiB `stdout` + buffered zero-copy `StdinBuf` (`multi.c`), `TCP_NODELAY` + vectored `sendmsg` + zero-alloc pre-formatted SSE chunking (`http.c`, `answer.c`, `engine.c`), 256-bucket CSR lead-byte special-token index (`src/text/tokenizer.c`), contiguous ASCII copy (`src/text/json.c`), direct owned `Json` tree builders (`request*.c`), lazy canonical dump in `loop.c`, and deterministic `engine_destroy()`/`drain_conns()` teardown. Zero-model latency micro-benchmark: **13.7×** faster SSE streaming (`5.61 → 0.41 ms` for `256×8` tokens) and **−27–30%** on 220 KB–850 KB coding requests (`34.32 → 25.10 ms`); verified with **0 bytes leaked** under ASan+LSan+UBSan (`make asan` + all 200 `test_api.py` + SIGTERM exit check) and **0 data races** under TSan (`make tsan` + 8-worker concurrent `osmos-api` stress).

### 0.28.0: image input - the vision contract, q4x first (design + measured, 2026-12-08, issue #112)

**the ask.** Qwen4-35B-A3B and Qwen3.8-Flash-Next are natively multimodal (their projector `qwen3vl_merger`,
unsloth's `mmproj-BF16.gguf`); osmos read text alone. the design is kva19's, from Talus
([nsbradley88/talus-public#7](https://github.com/nsbradley88/talus-public/pull/7): rows placed at the image pads, their
2-D M-RoPE positions, the image's bytes' hash in the conversation's identity, an unusable image refused); the split is
the operator's: this part the contract and q4x as its first implementation, the next (`src/vision/`, a native HIP
`qwen3vl` + `qwen3vl_merger` encoder reading the mmproj) the rows' source. mtmd and Hugging Face are the oracles here,
never dependencies.

**the interface between the two** (osmos/run/engine.h): an encoder makes, per image, `OsmosImage` - F32 rows
`[rows][embd]` (`embd` the model's `n_embd`: 2,048 Qwen4, 2,560 Flash-Next, after the merger) in raster order of the
merged grid `(t, h, w)`, `rows = t h w`. the engine takes exactly that: `OsmosSpan {at, n, from, image}` - a step's
tokens `at .. at + n - 1` (one sequence's) take the image's rows `from .. from + n - 1`. nothing else crosses: no
pixels, no preprocessing, no projector in the engine.

**the contract** (engine.h, "vision"): `OsmosOptions.vision` builds the step's tables and rows' buffers (a family that
takes none refuses it by name: `OSMOS_TAKES_VISION`, as keep's); `OsmosFacts.vision` / `embd` say it before a build;
`osmos_read_spans` / `osmos_batch_spans` are `osmos_read` / `osmos_batch` with spans, checked before any work (spans
in order, apart, within one sequence's run, rows the model's width, a grid its rows, a continuation after its row). a
step without spans is the old call: the family's `step`, not `step_spans` - the text path does not change.

**positions** (osmos/model/mrope.h, a pure C module): a text token sits one past the greatest axis of the cell before
it (text's `(c, c, c)` while no image came); an image's row r of `(t, h, w)` at its origin + `(r / hw, r / w % h,
r % w)`, the origin the text position at its first row - Qwen-VL's `get_rope_index`, llama.cpp's mtmd. a cell's
position is a function of the cells before it, so a sequence keeps only its last `MROPE_RING` (32) cells' - enough
for a pooled block's members before its position (3) past a rollback's reach (8). an image cut between steps goes on
as a continuation (`from > 0`), its origin read back from the cell before. held to transformers' own
`Qwen3_5Model.get_rope_index` (test_mrope: 7 prompts, read whole and in runs of every size from 1, the ring after)
and to llama.cpp's mtmd decoder positions (test_q4x_vision_gpu: every token of every case).

**q4x** (the first implementation): interleaved M-RoPE (`mrope_imrope`: sections 11 / 11 / 10, pair i's axis
`i % 3` here - transformers' `recomposition_frequencies`, llama.cpp's `is_imrope`) on every rotation that reads a
position: the attention's q and k (and the fused cache write), the QSA indexer's q, and its pooled keys - a block's at
its first member's position (llama.cpp's `new_pool_pos`, Talus's). a run carries a table only when its cells are not
text's alone (`mpos` NULL: `pos0 + t` as ever - the kernels' text arithmetic unchanged). the rows go over the
embedding before the hyper-connection streams; the n-gram layer hashes the model's image token for them
(`ple.image_token_id`, llama.cpp's for an embedding). the ring is the state's (version 5), the mark's, a rollback's
(nothing to undo: the cells below the position never change). the MTP head's seed reads the step's image rows (its
embedding input, as vLLM's MTP reads `inputs_embeds`) and the step's table; its drafts sit at the text positions after.
DFlash2 keeps cell positions (its drafts are proposals; the verify is exact). a vision build's buffers, the ledger's:
the step's tables (`Q4X_POS_ROWS` x 3 int32, pinned beside), a draft step's, and the step's image rows
(`max_tokens x n_embd` F32: 32 MiB on Qwen4, 40 on Flash-Next at 4,096 tokens).

**osmos-serve**: `IMG [rid=] <hash> <path>` gives a request's image, answered with its grid; the rows come from an
image source (tools/serve/images.c's seam: here `--vision-rows <dir>`, an encoder's rows kept by hash - the oracle's;
the native encoder next). `GEN ... img=<at>:<hash>,...` names where each image's rows lie (as many placeholder tokens
as its rows). a conversation holds an image row as `gen_key(hash, row)` - a negative key from the image's hash and the
row - so the prefix cache, the points and the slots compare images by content: a repeated image is a hit even though
an encoder is not bit-reproducible, and another image of the same size is not. a piece that cuts an image reads a
continuation span.

**osmos-api**: osmos.json's `vision` (`rows`, caps `max_images`, `max_bytes`, `max_pixels`; `fetch_urls` false only)
starts osmos-serve with the source. each `image_url` in a user message: a `data:` URL, strict base64, image/png or
image/jpeg whose bytes say the same, width x height from its header within the cap (67,108,864 pixels by default:
8192 x 8192; first Qwen3-VL's processor's 16,777,216 - its resize bound, which refused an 18 MP photo end to end), named by its bytes' 64-bit FNV-1a; written to a 0700 directory of the server's own for the IMG,
removed once answered. the dialects render the template's placeholder (`<|vision_start|><|image_pad|><|vision_end|>`,
`chat_qwen.c` and `chat_qwen4.c` byte for byte with their references: the fixtures regenerated with image cases), the
API repeats each image's one pad to its rows and sends `img=`. refused by name, the engine never asked: an image on a
server without vision, outside a user message, an http(s) URL (no TLS client here), bad base64, a format not taken or
not the URL's, past a cap, more pads than images, an image the source refuses (its run STOPped: the given images
dropped).

**recur** (#93, #104-#107, being rebased for 0.27.0): the rows enter at the embedding, before any layer; recur's
visits run the layers on `b.h` as they do on text, each visit's attention built from the same runs - so each takes
the run's table (`Q4xCache.mpos` beside its slot's pools). when both land the merge is the cache's initializer and
`q4x_step`'s embedding call; the positions are per sequence, not per visit.

**measured** (the Strix Halo box, 2026-12-08; llama.cpp master `a4e5552` with mtmd, its cache Q8_0 as osmos keeps
it; Qwen4-35B-A3B UD-IQ4_XS, Qwen3.8-Flash-Next UD-IQ3_XXS; three image prompts - a square, a wide and a tall and a
square in one prompt, 230-412 tokens - and one of text alone, `oracle/vision_cases.py`):
- the positions: every token of every case llama.cpp's mtmd's own, and transformers' `get_rope_index` cut at every
  place (test_mrope); the rotations: each pair at its axis' position the text path's bits there, plain and YaRN, the
  pooled keys at their block's first member's alone (test_q4x_imrope_gpu).
- the logits against llama.cpp's (the text rows after the first image, then llama.cpp's greedy answer fed back), KL
  a row; beside them llama.cpp against itself with its cache F16, not Q8_0 - how far a reference moves on its own:

| model, case | KL mean | KL median | greatest token the same | llama.cpp Q8_0 vs F16: KL mean | rows zeroed: KL mean |
|---|---:|---:|---:|---:|---:|
| Qwen4, square | 5.0e-2 | 8.8e-3 | 95.7% | 4.7e-2 | 6.2e-1 |
| Qwen4, wide | 1.1e-1 | 9.7e-3 | 91.5% | 6.5e-2 | 1.5 |
| Qwen4, tall + square | 1.6e-1 | 2.8e-2 | 86.6% | 9.1e-2 | 1.3 |
| Qwen4, text alone | 7.0e-2 | 1.0e-2 | 93.5% | 7.6e-2 | - |
| Flash-Next, square | 1.8e-2 | 2.8e-4 | 97.8% | 4.2e-3 | 3.2e-1 |
| Flash-Next, wide | 1.3e-2 | 3.7e-4 | 96.8% | 5.8e-3 | 1.1 |
| Flash-Next, tall + square | 2.1e-2 | 1.6e-3 | 100% | 3.9e-2 | 7.3e-1 |
| Flash-Next, text alone | 1.3e-3 | 6.5e-5 | 100% | 4.8e-4 | - |

  the image prompts sit where the text prompt sits against llama.cpp, within 0.5 - 4x of llama.cpp's own spread on a
  cache change; a case's mean is set by a few rows where two tokens nearly tie (Qwen4's text prompt: mean 7.0e-2,
  median 1.0e-2), so the test holds the text path's bar (test_q4x_forward_gpu's 5e-2, 90%) on the median and the
  agreement of every image case's rows pooled: Qwen4 1.6e-2 and 90.6% (160 rows), Flash-Next 7.1e-4 and 98.4% (124);
  each case nearer than its rows zeroed. the positions flattened to text's (each image row its own text position):
  Qwen4 8.1e-2 / 1.5e-1 / 3.0e-1, Flash-Next 1.9e-2 / 2.2e-2 / 2.2e-2 - these rows move little with an image's
  positions, which is why the positions are held exactly, above, not through the logits.
- greedy answers: Qwen4's square and wide token for token llama.cpp's ("The image displays a red circle with the white
  digit 7 on it.", "The word written in the image is **OSMOS**, and it is in **yellow** text."), its two-image one
  the same content phrased otherwise; Flash-Next's two-image one llama.cpp's. on the wide and the square Flash-Next's
  first answer token is not: llama.cpp's last prompt row is a near tie on the wide (0.245 / 0.242 / 0.193, its first
  flipping with llama.cpp's own cache type) and osmos takes the third (the turn's end); on the square osmos puts 0.66 on a second `</think>`
  where llama.cpp puts 0.22 - more than llama.cpp moves on its own there - then answers as llama.cpp does. every other
  row of those prompts within the spread above; an open question for the encoder's part, on real photographs.
- the bits: each case read whole, in pieces of 97 (its images cut: continuation spans), 4 and 8 lanes in one step
  beside a text lane, a state saved mid-image and loaded, a mark mid-image gone back to, a rollback into an image -
  every one the one read's last row and greedy rows; the MTP head drafted the bits of plain greedy (48 tokens, 56-77%
  of drafts taken). osmos-serve (tools/serve/vision_test.py): pieces of 64 the tokens read whole; a case taken back
  from its slot and held, all but its last token reused; the same text with another image of the same grid reused no
  further than the image's first row; four lanes (two image prompts, two text) each its tokens alone.
- the text path: decode_bench against upstream 0.26.1 (81f22876), both models, 2,048-token prompts, 64 tokens,
  S = 1 / 2 / 4 / 8, plain and drafted - every stream's hash the base build's, this branch as built and as a vision
  build (`--vision-rows`) on text. a vision build holds its tables and rows in the ledger (test_engine_ledger_gpu:
  Flash-Next's vision build, an image read, every byte counted and given back).

**not in it**: the encoder (the next part); video and audio (refused by name); fetching image URLs; images in
system, assistant and tool messages (the API refuses them: a template that reorders tool results would move them);
M-RoPE in DFlash2's own attention.

### 0.28.0: the vision encoder - qwen3vl on the GPU, native (design, 2026-12-08)

the maintainer's split on #112: PR 1 the generic vision contract (`OSMOS_TAKES_VISION`, embedding rows with `(t, h, w)`
M-RoPE positions, q4x's injection and IMRoPE, osmos-api's `image_url`); this, PR 2, the encoder that makes the rows -
native under `src/vision/`, reading the projector's GGUF with the existing reader, every byte in `OsmosLedger`, with
llama.cpp's `mtmd` and transformers as test oracles only. the design is kva19's from Talus (nsbradley88/talus-public#7:
the rows at the image pads, a content hash for identity, refusal over a picture dropped), its encoder moved from an
`mtmd` subprocess on the CPU into the engine's own kernels.

**the contract's input, per image**: F32 rows `[n_tokens][n_embd]` after the merger (n_embd 2048 for Qwen4-35B-A3B,
2560 for Qwen3.8-Flash-Next: the projector's `projection_dim`), in the merged grid's raster order, and the merged grid
`(t, h, w)` (t 1 for an image) the rows' M-RoPE positions span. `osmos_vision_encode` (bytes in) and
`osmos_vision_encode_patches` (patches in, with per-stage taps: the parity seam); wiring into the request path is PR
1's, once it lands.

**the projector** (`osmos/vision/mmproj.h`): both models ship unsloth's `mmproj-BF16.gguf`, `clip.projector_type
qwen3vl_merger`: a 27-block ViT (1152 wide, 16 heads of 72, MLP 4304 with tanh GELU, LayerNorm with bias), patch 16,
merge 2, a learned 48 x 48 position table, no deepstack layers; the merger LayerNorm, then 4 patches a row (4608), fc1,
erf GELU, fc2. the two files differ only in fc2's width. read whole: every key and tensor checked at its shape and type,
any tensor left over refused, another projector type refused by name (`clip.projector_type: a value this build does
not run`), a deepstack layer refused. transformers' `Qwen4MoeVisionModel` and `Qwen4ExpVisionModel` are the same code
(checked: the classes' source equal but the prefix), so one path serves both.

**preprocessing, on the CPU** (`osmos/vision/image.h`, `qwen3vl.h`): PNG and JPEG decoded by stb_image (pinned,
v2.34 - mtmd's decoder; every other format refused by its name, the header read and a size past the bound refused
before a pixel is decoded); transformers' `smart_resize` (factor 32, Qwen's 65,536 .. 16,777,216 pixels, Python's
half-even rounding, aspect over 200 refused); the processor's resize - `Qwen2VLImageProcessorFast`, i.e. torchvision's
bicubic antialias on uint8 (Pillow's separable filter, int16 weights) - **byte for byte torchvision's** on six sizes
(`test_vision_image`); patches in the merger's order, `(p - 127.5) / 127.5`; the position table's bilinear taps and
the rotary's inverse frequencies **bit for bit transformers'** (`test_vision_qwen3vl`). an image is its frame twice
(`temporal_patch_size` 2), so Conv3d's two temporal slices are summed once at load and a patch is 768 values.

**the ViT, on the GPU** (`osmos/gpu/vit_ops.h`, `kernels/vit.hip`; the matrices `mm`'s BF16 tile on f16 activations):
the patch embedding plus the positions' taps (F32), LayerNorm (into mm's tiled f16), qkv, the 2-D rotary and the
operands' tiles, a bidirectional attention on the matrix cores (4 waves of 16 queries a block, keys 64 a chunk through
the LDS, an online softmax in F32), out, the residual, LayerNorm, up, tanh GELU, down, the residual; the merger as
transformers'. ffn_down's rows are zero-padded 4304 -> 4352 at load (a whole 128-value slab). every sum in a fixed order:
an image's rows are **the same bits every run** (5 and 10 runs an image, both models, `same: true`), with or without
taps.

**two places where f16 is not enough** (measured, then fixed): against transformers in F32, libosmos's first build
held 1e-4 through block 9 and then drifted on a few tokens once the ViT's massive-activation channel appears (~620,
then ~10^4 by the last block): worst row cosine 0.937 on the photo. emulating each rounding in transformers' own model
(oracle/vision_ref.py's weights, F32) named the causes: q or k as f16 alone takes the worst row to 0.92-0.93, the down
projection's input as f16 to 0.993, the other matrices' inputs to 0.998, the weights' f16 nothing (BF16 is f16-exact
in range), v 0.9998. this encoder is chaotic on those few tokens - transformers' own BF16 run lands at worst row 0.694,
relative rms 1.3e-1 - so the operands that move them are carried in two parts: **q and k** each as its f16 and the
remainder's f16, the scores from three WMMAs (the remainders' products, then the f16s'), and **the down projection's
input** the same way, two matmuls summed into the residual (exact to ~2^-22, not f16's 2^-11). cost: 66 -> 83 ms on
the 300-token photo; worst row 0.937 -> 0.998, relative rms 1.1e-2 -> 6.0e-3.

**parity** (bench: llm_testing `bench/libosmos-vision-pr2/`, six images: a photo (mtmd's test JPEG), a 1024 JPEG, PNGs
wide, tall, small (upscaled to the minimum), large (to the cap); the 1,024-token cap, Talus's setting):
- the encoder alone, transformers' own patches in, against transformers in F32: the patch embedding 6e-7 relative,
  block 0 8e-5, the rows **6e-4 .. 2e-3 relative rms on the PNGs** (worst row cosine >= 0.99984), the photo 6.0e-3 /
  0.998 (Qwen4) and 4.9e-3 / 0.999 (Flash-Next). mtmd (ggml's CPU path, its own roundings) is at 0.8 .. 1.5e-2 on the same
  PNGs. `test_vision_gpu` holds the photo to mean row cosine > 0.9999, worst > 0.995, relative rms < 1e-2.
- the whole path, the file's bytes in: the PNGs' patches are transformers' processor's exactly, so the rows are as
  above. JPEGs differ: PIL (libjpeg-turbo) and stb_image decode the same file 1-4 levels apart on 6% of the photo's
  values, and that alone moves transformers' worst row as far (mtmd, stb's pixels: 0.63 against transformers on the
  photo). libosmos decodes as mtmd does.

**speed** (the Strix Halo box, gfx1151; GPU ms the encode with its copies, median of 10; mtmd 16 CPU threads, flash
attention on, as Talus runs it): 70 tokens 22 ms (mtmd 195), 300 tokens 83 ms (876), 1,024 tokens 416 ms (4,083),
4,056 tokens 3.67 s (36.3 s): 8-13x, plus 1-110 ms of CPU prep (decode and resize; the 3000 x 2000 PNG's decode the
most). attention and matmuls take about equal parts at 1,024 tokens (~9 TFLOP a 4,096-patch image, ~22 TFLOP/s).

**memory**: the weights ~0.9 GB (BF16 as stored), the scratch sized at create for max_pixels, nothing allocated by an encode:
the ledger holds 1.17 GB at the 1,024-token cap, 1.98 GB at 4,096 (`test_vision_gpu`: every byte HIP gave the encoder
in the ledger, all of it back at destroy).

**not here**: video (t > 1), deepstack projectors, the encoder on CUDA (its softmax rows are RDNA's WMMA layout: kept
out of cuda.mk). the request path and the packs' projectors: below, "image input wired".

### 0.28.0: image input wired - the native encoder as osmos-serve's image source (2026-12-08)

PR 2 stacked on PR 1: the encoder above is the `ImageSource` PR 1 left as its seam (`tools/serve/images.c`), so an
`image_url` in a chat request goes bytes -> `src/vision` on the GPU -> rows -> q4x at the pads, in one server.

- **osmos-serve `--vision <mmproj>` (`tools/serve/vision.c`):** the projector read once at the start, before the
  engine's build, in a ledger of its own - the build's sizing (`--budget auto`, `--fill`) then reads the room the
  encoder left, and its every byte is counted and given back at the end. `--vision-tokens N` (64 .. 16,384, 1,024 by
  default: Talus's, ~0.4 s an image) is smart_resize's `max_pixels` in merged rows; a larger image is resized down to
  it, as Qwen's processor does. the projector's width must be the model's (`OsmosFacts.embd`), or the start is refused
  (another model's mmproj). an IMG's file is read whole and its bytes' FNV-1a must be the hash it is named by, or the
  IMG is refused: the hash keys the rows in every prefix and slot, so it is never taken on trust. an encode allocates
  nothing on the GPU and runs on the engine's thread between steps, on its own stream. `--vision-rows` stays, the
  oracle's (mtmd's rows kept by hash); the two are one image source or the other.
- **osmos-api:** osmos.json `"vision": {"mmproj": <path>, "tokens": N, ...}` beside PR 1's caps; `rows` the
  alternative, one of the two. `GET /v1/models` with vision on says so: `architecture.input_modalities`
  (`["text", "image"]`, OpenRouter's field) and `osmos.vision` (`max_images`, `max_pixels`, `tokens`); a text-only
  server's entry is as before.
- **the installer:** `--vision` lays the pack's projector out beside its shards and names it in osmos.json
  (`vision.mmproj`); `packs.json`'s `mmproj` on the four Qwen packs (Qwen4-35B-A3B q4 and fp8, Qwen3.8-Flash-Next
  iq3_xxs and q4_k_xl), the pins PR 2 added. a pack without one refuses `--vision` by name.
- **an image's own size:** osmos-api's default cap on an image's pixels is 8192 x 8192 (67,108,864; 192 MiB of RGB
  decoded), and the encoder's the same. PR 1 had set it to Qwen's `longest_edge` (16,777,216), but that is the size
  smart_resize resizes to, not a size the processor refuses: end to end, an 18 MP camera photo (5184 x 3456) was
  refused where llama.cpp resized it. now it is resized to the token cap like any other.
- **the ledger with the encoder loaded** (`test_engine_ledger_gpu`, the Flash-Next vision pack): the encoder made
  first on its own ledger, then the build; HIP's bytes are the two ledgers' at every step, a real picture encoded and its
  rows read at the pads, and everything given back.

**measured end to end** (2026-12-08, the Strix Halo box; Qwen4-35B-A3B UD-IQ4_XS and Qwen3.8-Flash-Next UD-IQ3_XXS, each
with its pinned mmproj, through osmos-api's `/v1/chat/completions` with base64 `data:` URLs, greedy, thinking off):
- **against llama.cpp** (llama-server `a4e5552`: the same GGUF and mmproj, 64 .. 1,024 tokens an image, Q8_0 cache), 11
  images (seven photos - COCO val2017, Qwen-VL's demo, an 18 MP camera photo - a sign, a bar chart, PR 1's square and
  wide): the prompt's token count the same on every image (the same grids, the same template); every answer's first
  word the same on both models; the greedy texts part later (word 1 .. 42), as text prompts alone part between the
  two engines (Qwen4: word 1 .. 27; Flash-Next: 7 .. 67). Both read the sign verbatim and the chart's tallest bar's
  value.
- **concurrency**: four image and four text requests, alone, then 2, 4 and 8 at once: every answer byte for byte its
  own alone, both models.
- **prefix**: a conversation that repeats its image reuses its history (Qwen4: 543 of 569 tokens, then 906 of 907
  for the same request again; Flash-Next: 531 of 559, 978 of 979); the same text with another image reuses nothing.
- **refusals** (13): bad or cut base64, GIF, WebP, JPEG bytes named PNG, a corrupt PNG, a cut JPEG, past the pixel
  cap, past the byte cap, an http URL, an image in an assistant turn, 65 images, a part without a URL - each a 4xx with
  its reason, the engine never answering without the picture.
- **text alone untouched**: `decode_bench` against v0.26.1 (S=1/2/4/8, plain and drafted): every stream's hash the
  base's, as built and with `--vision` on, both models. `tools/serve/vision_test.py --mmproj` passes on both.
- **with recur**: a scratch merge with 0.27.0's release branch (Qwen4 + alesha-v3, T = 3) answers the same images and
  refuses the same requests.
- **osmos-serve alone** (Qwen4, one lane): an IMG answered in 50 .. 95 ms (read, hashed, decoded, resized, encoded),
  its 230 .. 412-token prompt read in 0.24 .. 0.40 s.

**PR 1's open question** (Flash-Next's first answer token against llama.cpp's on two of three image prompts) was the
oracle's: `qwen_vision_dump` joined its case file line by line and dropped the last newline, so every oracle prompt
ended `</think>\n` where the template has `</think>\n\n`. that last row - the first answer token's - was off the
template and fragile: llama.cpp's own best token on it moved with its cache type (Q8_0 or F16) and with the encoder
that made the rows (mtmd's, this encoder's, transformers'), from 0.21 to 0.49 on a second `</think>` on the square.
read verbatim, the row is decisive in llama.cpp (0.69 .. 0.83 on its token, every cache and row source), and osmos's
first answer token is llama.cpp's on all four cases (square, wide, and two photos), with mtmd's rows and with this
encoder's (every image row's greatest token 97.3% / 98.9% the same, KL median 2.0e-4 / 3.2e-4).

### 0.28.0: vision encoder & serving optimizations (2026-12-09)

Stage-by-stage profiling of `osmos-vision` on Strix Halo (`gfx1151`, Qwen4 `mmproj-BF16.gguf`) at 1K (`4,032` patches,
`1,008` tokens) and 4K (`16,384` patches, `4,096` tokens) showed four bottlenecks: (1) 4-wave `vit_attn` using 36 KB
LDS (`1` WG/CU = 4 waves/CU, ~24.3 TFLOP/s vs ~33 TFLOP/s sustained WMMA ceiling — 51% of GPU time at 1K, 78% at 4K),
(2) unfused BF16 projections + separate bias/GELU/residual passes and two separate `ffn_down` passes reading the same
weights twice, (3) single-threaded strided vertical resize + patch extraction + host-copy `malloc`/`memcpy`, and (4)
re-encoding the same image file on every multi-turn `IMG` line in `osmos-serve`.

Every optimization below preserves **0-ULP bit-exact** output against PR #114's baseline across all 6 synthetic PNG
benchmark images (`small_300x200`, `med_1024x768`, `hd_1920x1080`, `uhd_3840x2160` @ 1M & 4M caps, `sq_2048x2048` @ 4M
cap) and matches `mm_tokens_x16` + `vit_residual`/`vit_bias_act` bit-for-bit in `test_vit_ops_gpu`:

- **8-wave 2-WG/CU bidirectional attention (`kernels/vit.hip`, `attn_kernel<DT>`):** overlaps `ks[2]` (`20.5 KB`) with
  wave-private `ps[8][4]` (`16 KB`) beside `vs` (`10.2 KB`) = `30,720 B` LDS (< 32 KB → `2` WG/CU = 16 waves/CU vs 4),
  splits `Q·Kᵀ` into 2-tile halves (`Scr = 0`, 240 VGPRs, 3 barriers/chunk), interleaves `hh0/hh1` ahead of dependent
  `acc0/acc1` WMMAs, and uses `osmos_wave_barrier()` for wave-private `ps`. Result: `vit_attn` (27×) `206.0 → 142.3 ms`
  (1K, **1.45×**) and `3,050.2 → 2,345.6 ms` (4K, **1.30×**, ~32.4 TFLOP/s ≈ 98% of gfx1151 sustained WMMA).
  - *Reverted attempt:* shrinking LDS further to 20.5 KB (`union { ks[2]; { vs; ps[8][1]; } }` + register `p_half[4][8]`
    + `vreg[3]`) spilled `64 B/thread` to scratch (`160 ms` at 1K, `2,591 ms` at 4K).
- **Fused BF16 projections with coalesced LDS epilogues (`vit_out_residual`, `vit_up_bias_act`, `vit_down_residual`):**
  transposing each `(wave, j)` tile through dead `lds2` eliminated 16× cache-line RMW amplification on strided writes:
  - `vit_out_residual` (`Short<kBF16>`, `SL=64, W=1`): `14.8 → 10.2 ms` (1K, **1.45×**), `80.2 → 49.1 ms` (4K, **1.63×**).
  - `vit_up_bias_act` (`Short<kBF16>`, staging `ln2` output into free `v->t` to avoid aliasing `v->x16`): `54.1 → 35.4 ms`
    (1K, **1.53×**), `217.0 → 137.2 ms` (4K, **1.58×**).
  - `vit_down_residual` (`Shape<128, 8, 8>`, `BM=64, BN=128`, preloading `bhi[RN]` & `blo[RN]` before all 8 WMMAs):
    `75.4 → 57.3 ms` (1K, **1.32×**), `311.6 → 212.7 ms` (4K, **1.46×**).
  - *Reverted attempt:* `RM=1, RN=4` (`BM=32, BN=256`) halved `BM` and doubled global reads of `x16_hi + x16_lo` (285 MB/layer
    at 4K), regressing `down` to `561 ms`.
- **Bandwidth kernels:** register-cached `layernorm_kernel`, 8-elem `uint4` `bias_act_vec_kernel`, 2D `float4`
  `residual_vec_kernel`/`bias_vec_kernel`, and tile-staged `uint4` `qkv_rope_tile_kernel` (stride `VIT_HEAD_MAX + 2` for
  zero LDS bank conflicts on `vt16` transpose: `14.8 ms` at 1K, `59.1 ms` at 4K, ~195–199 GB/s).
- **Parallel CPU preprocessing (`resize.c`, `qwen3vl.c`, `hip_vision.c`):** RGB-unrolled horizontal + `VERT_TILE=128`
  L1-tiled vertical bicubic resize via `cpu_par_rows` (`3840×2160 → 2720×1536` resize `59.4 → 6.0 ms`, **10×**;
  byte-for-byte torchvision exact); 256-entry normalize LUT + parallel `qwen3vl_patches` directly into `(float *)v->pin`
  (`7.8 → 1.4 ms`, **~6×**, zero per-image `malloc`+`memcpy`).
- **Bounded LRU encoded-row cache (`tools/serve/vision.c`):** 128 MiB / 32-entry LRU cache owned by `Encoder`
  (`SCOPE.md`, freed on eviction / `encoder_destroy()`), keyed by dual-seed FNV-1a + length + `embd` after verifying
  the file's FNV-1a hash. Live `osmos-serve` repeat `IMG` on `1920×1080` PNG: `365.7 → 2.02 ms` (**181×**) on Qwen4 and
  `373.8 → 1.26 ms` (**297×**) on Qwen3.8.

**End-to-end `osmos-vision` (Qwen4 `mmproj-BF16.gguf`, `gfx1151`, median GPU ms, 0-ULP identical `fnv`):**

| Image | Cap / Tokens | Prep (before → after) | GPU (before → after) | Speedup (GPU / E2E) |
| --- | --- | ---: | ---: | ---: |
| `small_300x200.png` | 1M / 70 | `1.17 → 1.24 ms` | `24.7 → 22.0 ms` | `1.12× / 1.11×` |
| `med_1024x768.png` | 1M / 768 | `3.64 → 2.80 ms` | `320.0 → 241.7 ms` | `1.32× / 1.32×` |
| `hd_1920x1080.png` | 1M / 1,008 | `23.5 → 8.28 ms` | `494.6 → 354.0 ms` | `1.40× / 1.43×` |
| `uhd_3840x2160.png` | 1M / 1,008 | `58.4 → 21.79 ms` | `514.4 → 353.9 ms` | `1.45× / 1.52×` |
| `uhd_3840x2160.png` | 4M / 4,080 | `82.6 → 24.97 ms` | `4,183.6 → 3,036.1 ms` | `1.38× / 1.39×` |
| `sq_2048x2048.png` | 4M / 4,096 | `15.8 → 9.34 ms` | `4,100.5 → 3,078.3 ms` | `1.33× / 1.33×` |

### DeepSeek-V4.1-Flash-1017 GSQ-RCO Coder (gsq-rco-coder, gsq-rco-coder-uncensored)

Two installer packs for the DeepSeek-V4.1-Flash-1017 GSQ-RCO Coder backbone at native **1M**
(`1,048,576`) context (PR #99 by [@BillyOutlast](https://github.com/BillyOutlast), wired onto the shared
DeepSeek MXFP8 Engram and `rig.effort = "low"` for `v0.28.1`): `gsq-rco-coder` (ISTA-DASLab) and
`gsq-rco-coder-uncensored` (Abiray Uncensored).

**geometry: 192 routed experts, all resident, `picks: null`.**
- 192 routed experts with 6 active per token, `round_tokens = (192 - 1) / 6 = 31`.
- the 72.1 GB backbone (5 shards) fits all-resident inside the ~113 GiB TTM budget, so both pack
  manifests carry `picks: null` and omit ISTA keys.

**shared Engram (`engram`, MXFP8, stamp `[6, 6]`).**
- both packs share the same 203 GB MXFP8 Engram (`engram`) already used by every other DeepSeek pack
  (replacing PR #99's standalone 110.6 GB `engram-iq4_nl` download so existing DeepSeek installs fetch zero
  extra Engram bytes and keep full MXFP8 Engram precision; stamped `[6, 6]` for the 6-shard layout).
- `rig.effort` is set to `"low"` (budget 50), matching the model card's recommendation.

**quant mix: 1,043 tensors.**
- the verified mix across all 1,043 tensors is `F32` / `Q8_0` / `Q5_K` / `IQ2_XXS` / `IQ2_XS` / `IQ1_M` /
  `BF16` / `MXFP8` (shared Engram), benefiting from `v0.28.1`'s vectorized `IQ2_*`/`IQ1_M` decode & `L=16`
  multi-count `down`.

**Strix Halo 128 GB runtime measurements (PR #99 initial bring-up, ROCm 7.13 `gfx1151`, `gpu_gib: 23`):**
- **minimum streamed-start (`gpu_gib: 23`):** `21.37 GiB` at `0.00 GiB` expert budget (`93.25 GiB` left free) + `0.87 GiB` 1M KV pool (`2,048` pages) = `22.24 GiB`; full auto-sized residency `76.5–77.6 GiB` (`33–42 GiB` left free).
- `dspark-iq2xs` improves single-stream and multi-stream decode on 192 experts, so `"drafter": ["drafter-bin", "drafter-json"]` is retained on both packs. See `v0.28.1` below for the full Strix Halo benchmark suite (`decode_bench`, `4K–128K` depth sweep, `session_bench`, `agent_bench`, `throughput_bench`) with the shared MXFP8 Engram.

### 0.28.1: Qwen4 FP8 `--liberated` (`kl2`) overlay, GSQ-RCO packs (DeepSeek + Qwen4 `IQ3_S`), and 0-ULP MoE kernel optimizations (2026-12-10)

Combines three new pack/quant additions with a 0-ULP bit-exact GPU MoE optimization pass benefiting both the new GSQ-RCO packs and existing Qwen4 Q4 / Qwen3.8 / DeepSeek packs:

1. **Qwen4-35B-A3B-FP8 `kl2` liberation overlay & `--liberated` flag:**
   - Adds `mrsirg97-rgb/Qwen4-35B-A3B-FP8-liberated-kl2` (`Qwen4-35B-A3B-FP8-liberated-kl2-overlay.gguf`, 1.61 GiB BF16 dense-tensor overlay) as an opt-in `--liberated` / `--abliterated` overlay on `qwen4-35b-a3b-fp8` without modifying the 39.8 GB stock shard.
   - Composes cleanly with `--vision` (`128×128` PNG via `osmos-api`: `0.35 s` cold / `0.09 s` repeat cached, `101/102` prefix reuse, bit-exact) and matches stock FP8 speed (`decode_bench` `29.6 / 85.7` plain, `78.3 / 159.2` drafted).
2. **DeepSeek-V4.1-Flash-1017 GSQ-RCO Coder (`gsq-rco-coder`, `gsq-rco-coder-uncensored`, PR #99):**
   - Cherry-picked from [@BillyOutlast](https://github.com/BillyOutlast)'s PR #99, re-wired onto the shared 203 GB MXFP8 Engram (`engram`, `[6, 6]` stamp) and `rig.effort = "low"` (budget 50).
3. **`IQ3_S` (`ggml` 21) & `qwen4-35b-a3b-gsq-iq3xxs` (PR #119 by [@aiordanescu](https://github.com/aiordanescu)):**
   - Full `IQ3_S` grid (`512` entries via `tools/gen_grids.py`) and decode, f16 decode/runs, `mv`, `mm`, GPU int8, and AVX-512 CPU int8 lanes matching `IQ3_XXS` coverage.
   - Adds `qwen4-35b-a3b-gsq-iq3xxs` (`ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF`, rev `5ad37d06`, 15.5 GB: `ffn_down_exps` = 30 `IQ3_S`, 4 `IQ3_XXS`, 4 `IQ2_S`, 1 `IQ2_XS`, 1 `IQ2_XXS`; `ffn_gate/up_exps` = 18 `IQ3_S`, 9 `IQ2_S`, 5 `IQ2_XXS`, 4 `IQ2_XS`, 3 `IQ3_XXS`, 1 `IQ1_M`; `blk.40.*` = `Q4_K` `2026-12-07` inline MTP) + re-pinned `qwen4-35b-engram-bf16` (41.0 GB SSD-streamed BF16 Engram).
   - Wired `"mmproj": "qwen4-35b-mmproj-bf16"` (`--vision` verified live: `0.32 s` cold / `0.04 s` repeat cached, `101/102` prefix reuse) and measured `gpu_gib: 22` (`21.13 GiB` at `0.00 GiB` expert budget; `31.57 GiB` full resident @ 1M ctx leaving `76.87 GiB` free on 128 GB Strix Halo).
4. **0-ULP bit-exact GPU MoE decode & prefill optimizations (`kernels/q8.h`, `q8.hip`, `q8_experts.hip`, `quant.h`, `mm.h`):**
   - **Extended `L=16` fused `q8_experts` (`kFused16`):** extended single-launch fused `gate+up+SwiGLU+LDS-round` (`gate_up_fused_body_16`) and single-launch multi-count `down` (`down_group_kernel_16`) from `Q8_0` alone to `{kQ8_0, kQ4_K, kIQ3_S, kIQ3_XXS, kIQ2_S, kIQ2_XXS, kIQ2_XS, kIQ1_M}` — collapsing up to 11 per-layer MoE decode launches and the `e->h` DRAM round-trip + `q8_round` pass down to **2 launches** across Qwen4 (`D=2048`/`ff=512`, `L=16`) and Qwen3.8 (`D=2560`/`ff=640`, `L=16`), plus hoisted shared `qsum`.
   - **Branchless `signed4` & wide loads (`kernels/q8.h`):** replaced `signed8`'s per-bit loop with carry-free `__umul24(s4, 0x00204081u) & 0x01010101u` + `osmos_perm(0u, 0x0000FF00u, b)` and coalesced 32-bit `ld32` loads across `IQ3_S`, `IQ3_XXS`, `IQ2_S`, `IQ2_XXS`, `IQ2_XS`, `IQ1_M`, `IQ1_S`.
   - **Vectorized f16 decode (`kernels/quant.h`, `kernels/mm.h`):** replaced `grid_h`'s `osmos_keep` barrier with `grid_h_abs` (`|db|` + sign XOR enabling fused `v_fma_mixlo_f16`/`v_fma_mixhi_f16`), batched wide loads in `decode_hn<kIQ3_S, N>`, and added `decode_hn` + `kRuns` for `kIQ2_S`, `kIQ2_XXS`, `kIQ2_XS`.
   - **Reverted experiment:** enabling `GroupPlan::kGemm` for `kIQ2_XXS` / `kIQ2_XS` in `kernels/mm.hip` was flat/slightly slower on `ff=512` (`2K/4K/8K` prefill `1,991→1,984`, `1,981→1,982`, `1,965→1,958` tok/s) and reverted.
   - **Microbench (`expert_bench`, `q8_group_tok` 16× 1536×1536 cold):** `IQ1_S` `56.8→52.2 µs` (**+8.8%**), `IQ2_XS` `65.5→62.7 µs` (**+4.5%**), `IQ3_XXS` `77.6→74.8 µs` (**+3.7%**), `IQ2_S` `70.1→68.4 µs` (**+2.5%**), `IQ3_S` `80.1→78.5 µs` (**+2.0%**, `206.6 GB/s`; F32 `mv` `106.9→95.8 µs`, **+11.6%**).

**Full `v0.28.1` Strix Halo benchmarks (`gfx1151`, `performance`, 0 hash diffs vs `v0.28.0` / PR #119 across every stream, mode, and turn):**
- **`qwen4-35b-a3b-gsq-iq3xxs` (`0` hash diffs vs PR #119 baseline; `decode_bench` +3.8–7.4% over PR #119's `54.0/153.2/227.4` plain, `135.1/250.6/340.0` drafted):**
  - `decode_bench` (`2K/128`, `32K`, `osmos-prompts`): plain **54.4 / 96.8 / 163.5 / 240.2**, drafted **140.3 / 174.0 / 269.2 / 356.9 tok/s** (`93.1–100.0%` acc).
  - Depth sweep (`4K..256K` @ 1M): prefill **1,920.8 / 1,904.1 / 1,876.4 / 1,846.0 / 1,778.4 / 1,641.7 tok/s**, plain decode **54.85 / 52.76 / 52.58 / 49.96 / 47.44 / 42.58 tok/s**.
  - `session_bench --fast --plain` (`8/8` exact): sampled **132.9** / **55.0** plain tok/s (`14.0 s`, `25.8 GiB`); greedy **148.8** / **55.9** plain (`11.4 s`).
  - `agent_bench` (`4×8`, `32/32` `drafted == plain`): **100.2 s** drafted / **126.0 s** plain (`p50/p95` TTFT `1.01 / 12.27 s`, turn done `7.53 / 20.20 s`).
  - `throughput_bench` (`S=1/2/4/8`, `kv_tokens=65536`, `32/32` exact): drafted **152.6 / 169.3 / 187.2 / 207.7 tok/s** (**91.6 s** `S=8` wall, `86–90%` acc), plain **55.4 / 86.2 / 124.7 / 145.6**.
- **`qwen4-35b-a3b-q4` (`0` hash diffs vs `v0.28.0`):**
  - `decode_bench` (`2K/128`, `32K`, `osmos-prompts`): plain **47.4 / 81.4 / 131.2 / 197.2** (`+1.9–3.2%`), drafted **98.7 / 144.6 / 218.7 / 288.1 tok/s** (`S=4` **+4.7%** vs `v0.27.1`'s `208.8`).
  - Depth sweep (`4K..256K` @ 1M): prefill **2,018.5 / 1,993.8 / 1,973.5 / 1,934.5 / 1,859.6 / 1,702.3**, plain decode **47.07 / 45.81 / 45.30 / 43.89 / 41.76 / 37.81**.
  - `session_bench --fast --plain` (`8/8` exact): sampled **124.0** / **47.8** plain (`+2.6%`, `12.6 s`); greedy **129.3** / **48.5** plain (`+2.1%`, `12.1 s`).
  - `agent_bench` (`4×8`, `32/32` `drafted == plain`): **101.1 s** drafted / **135.1 s** plain (`0.85 / 12.28 s` TTFT, `8.40 / 19.67 s` done).
  - `throughput_bench` (`S=1/2/4/8`, `kv_tokens=65536`, `32/32` exact): drafted **153.4 / 167.2 / 176.5 / 185.4 tok/s** (`95.8 s` `S=8` wall, `S=2` **+4.6%**, `S=8` **+4.0%**), plain **48.1 / 73.9 / 104.9 / 127.7**.
- **`qwen38-ud-iq3_xxs` (`0` hash diffs vs `v0.28.0` across `32K`, `512K`, and `qwen-prompts`):**
  - `decode_bench` (`2K/128`, `32K`, `qwen-prompts`): plain **28.7 / 52.1 / 67.1 / 100.7**, drafted **40.4 / 74.0 / 90.6 / 123.9 tok/s** (`S=1` **+6.6%**, `S=8` **+2.7%**); `osmos-prompts` `32K` plain **30.2 / 46.0 / 76.0 / 110.6**, drafted **45.4 / 82.2 / 98.2 / 133.0**; `512K S=4` (`osmos-prompts`) **78.9** plain / **103.3** drafted (**+22.8%** over `84.1`).
  - Depth sweep (`32K/64K/128K` @ 512K): prefill **1,140.1 / 1,133.3 / 1,091.1** (`+0.9–5.7%`), plain decode **29.52 / 29.17 / 27.56** (`128K` **+3.4%**).
  - `session_bench --fast --plain` (`512K`, greedy, `8/8` exact): **72.3** drafted (**+3.9%** vs `69.6`) / **31.0** plain (`26.5 s`, `52.5 GiB`).
  - `agent_bench` (`4×8`, `osmos-prompts`, `32/32`): **184.3 s** wall (`p50` TTFT `1.79 s` vs `2.10 s`).
  - `throughput_bench` (`S=1/2/4/8`, `qwen-prompts`, `kv_tokens=65536`, `32/32` exact): drafted **68.9 / 76.1 / 76.6 / 82.5 tok/s** (`164.0 s` `S=8` wall, **−8.3%** vs `178.8 s`), plain **30.9 / 40.7 / 47.3 / 64.6** (`+13.9–19.4%` at `S=2/4/8`).
- **`gsq-rco-coder` (shared MXFP8 Engram, `0` hash diffs vs `v0.28.0`):**
  - `decode_bench` (`2K/128`, `32K`, `osmos-prompts`): plain **19.6 / 35.1 / 52.5 / 70.3** (`S=8` **+2.8%** vs `v0.28.0`'s `68.4`), drafted **31.1 / 48.2 / 61.5 / 73.1 tok/s**.
  - Depth sweep (`4K..128K` @ 1M): prefill `256.0*` / **542.3 / 665.6 / 721.0 / 677.3**, plain decode **21.21 / 20.91 / 20.66 / 20.53 / 20.39**.
  - `session_bench --fast --plain` (`8/8` exact): sampled **49.8** / **21.4** plain (`53.2 s`), greedy **53.6** / **21.5** plain (`47.9 s`).
  - `agent_bench` (`4×8`, `32/32`): **299.4 s** wall (`4.09 / 39.78 s` TTFT, `29.85 / 65.98 s` done).
  - `throughput_bench` (`S=1/2/4/8`, `kv_tokens=131072`, `32/32` exact): drafted **45.1 / 48.6 / 45.7 / 49.0 tok/s** (**338.4 s** `S=8` wall), plain **21.4 / 29.2 / 36.1 / 44.6**.
- **`osmos-evo-1017` (non-regression):** `decode_bench` **0 hash diffs** vs `v0.28.0` (`S=8` plain `44.7 → 45.7 tok/s`, **+2.2%**); `session_bench --fast --plain` **8/8 exact** vs `session-180` (`v0.18.0`) and `drafted == plain`.

### 0.34.0: Whole-Engine Opt-In `W4A4` (`--int4`) via Deterministic `RHT32` + `W4H32` `iu4` WMMA Across All 8 Families (2026-12-19)

Opt-in whole-engine **4-bit weight × 4-bit activation (`W4A4`)** execution (`osmos-serve --int4`, `osmos.json` `"int4": true`, `osmos_install.py --int4`) targeting AMD Strix Halo (`gfx1151`, RDNA 3.5) native **`v_wmma_i32_16x16x16_iu4_w32`** (`104 TOPS` peak, 2× `iu8`) with lane-exact HIP + CUDA `port.h` parity (`osmos_wmma_i4`, `osmos_shfl_up_i32`).

**One canonical format (`W4H32`, zero magic numbers, `include/osmos/gpu/w4a4.h`):**
- **Deterministic `RHT32` orthogonal rotation:** column-indexed splitmix `±1` sign flip + normalized 32-point Walsh-Hadamard butterfly (`5 × osmos_shfl_xor_f`, `0` LDS, `0` barriers, exact `1/sqrt(32)` constant) applied identically to weights at GPU load-time repack and to activations at runtime (`(H_32 D)^T (H_32 D) = I`).
- **`gs=32` symmetric signed INT4 (`[-7, +7]`, pure `amax / 7.0f`, zero MSE/clipping heuristics):** `16 × 32` sub-tiles (`288 B` = `18 B/row` = `4.50 bpw`, 16-byte aligned: `256 B` packed two's-complement nibbles in native `iu4` WMMA order + `32 B` `f16` per-row scales in WMMA D-output lane order).
- **Universal source repack (`w4a4_repack`):** accepts any `QTYPE_DECODE` source matrix (`BF16`, `Q8_0`, `Q4_0`, `Q4_K`, `FP8_128`, `MXFP4`, `MXFP8`, `IQ*`, etc.) with `rows % 16 == 0`, `cols % 32 == 0`, and `cols % qi->values == 0`.
- **Strict 0-ULP `M = 1..max_tokens` invariance:** identical ascending-group FP32 `fmaf(dw, __fmul_rn((float)idot, sx), acc)` (`-ffp-contract=off`) across `M=1` decode (`dot16_i4`, 8-group burst loads), `M=2..16` small-batch verify/multi-stream (`CH=4` burst-pipelined zero-LDS `w4a4_wmma_small_kernel`, zero-LDS-in-K-loop `w4a4_gate_up_swiglu_small<2>`, and CTA-uniform `cm==1` `dot16_i4` fast paths + `CH=4`/`CH=2` burst WMMA in `w4a4_group_small_kernel` / `w4a4_group_gus_small_kernel`), `M>16` prefill (double-buffered B-in-LDS + L2 CTA swizzle), `w4a4_mat_multi`, fused dense `w4a4_gate_up_swiglu`, routed MoE `w4a4_route` + `w4a4_group`, and fused routed MoE `w4a4_group_gate_up_swiglu<2, 4>` (unrolled, shared gate+up LDS reads, clamping & per-row weighting, zero F32 `ga`/`up`/`h` HBM round-trips). All **46 compiled W4A4 kernels** (`37` in `w4a4.hip` + `9` in `w4a4_group.hip`) audited with `-Rpass-analysis=kernel-resource-usage`: **`0` VGPR spills, `0` SGPR spills, `0` scratch bytes/lane, `max_vgpr=221`, `max_lds=20,800 B`**.
- **Scope & safety contract:** repacks eligible resident dense projections and (when all routed experts fit in budget) all resident routed MoE experts (`src/mem/hip_experts_w4a4.c`); refuses the build when they do not fit (`--int4-dense`: dense-only W4A4 + source-precision experts, streamed or resident - the same bits on any budget). Keeps `token_embd`, `output` (`lm_head`), routers/gates, 1D norms, conv weights, tiny `<16`-row heads, vision projectors, and external drafters in high precision. Refused with `--no-int8` / `"int8": false` and `--npu`; hashed into every family's `identity` (cross-identity state/slot loads fail closed) and `fit_hint`. Also fixed a compiler-dependent NULL-dereference UB in `src/m5/hip_m5_layer.c` (`gdp_db_mm()` reading `L->gdp_decay->type` before checking `g->is_gdp[l]`, triggered on DSA layers when not sunk by `-O2` inlining).

**Measured Strix Halo 128 GB results (`test_w4a4_models_gpu`, `decode_bench`, `session_bench`, `HumanEval-164`, `GSM8K-100`, 100% 0-ULP bit-exact):**

| Model (`family`) | Held VRAM (`base -> int4`) | 32-tok KLD (`top-1`) | 2K Prefill (`base -> int4`) | 1-tok Decode (`base -> int4`) | Drafter `--int4` (0-ULP) |
| --- | ---: | ---: | ---: | ---: | --- |
| `osmos1.7b-BF16` (`lfm3`) | `3.97 -> 1.97 GiB` (`2.01×`) | `0.3287` (`28/32`) | `3,778 -> 10,529` (`+178.7%`) | `52.2 -> 119.3` (`+128.4%`) | — |
| `osmos1.7b-Q8_0` (`lfm3`) | `2.21 -> 1.48 GiB` (`1.49×`) | `0.1864` (`30/32`) | `10,465 -> 10,281` (`−1.8%`) | `110.8 -> 120.5` (`+8.7%`) | — |
| `Muse-Glimmer-1.5-30B` (`mg`) | `17.04 -> 17.80 GiB` (`0.96×`) | `0.0076` (`31/32`) | `659.5 -> 906.5` (`+37.5%`) | `13.8 -> 13.3` (`−3.6%`) | DFlash-2 `101.9 tok/s` (`11.50/rnd`) |
| `Qwen4-35B-A3B-FP8` (`q4x`) | `37.83 -> 21.27 GiB` (`1.78×`) | `0.0195` (`32/32`) | `2,438.5 -> 2,714.0` (`+11.3%`) | `30.1 -> 50.0` (`+66.1%`) | Inline MTP / DFlash-2 `24/24` exact |
| `MiniCPM5-15B-Q8_0` (`mc5`) | `16.28 -> 9.49 GiB` (`1.72×`) | `0.1724` (`29/32`) | `4,624.3 -> 5,394.3` (`+16.6%`) | `70.3 -> 97.1` (`+38.1%`) | DSpark `116.3 tok/s` (`4.29/rnd`) |
| `NemoChonk-Nano-95B` (`m5`) | `56.09 -> 55.46 GiB` (`1.01×`) | `0.0074` (`32/32`) | `1,806.8 -> 1,940.5` (`+7.4%`) | `24.9 -> 37.3` (`+49.8%`) | Inline MTP `57.4 tok/s` (`decode_bench`) |
| `Inkling-2-Mini-26B` (`ink2`) | `19.32 -> 16.56 GiB` (`1.17×`) | `0.0130` (`31/32`) | `1,613.5 -> 1,791.0` (`+11.0%`) | `30.2 -> 33.5` (`+11.2%`) | DFlash-2 `43.5 tok/s` (`4.17/rnd`) |
| `DS-V4.1-1214-Q2_K_XL` (`ds4` 40L streamed / 2L res) | `40 GiB` budget / `16.28 GiB` | `0.0077` (`32/32`) | streamed dense W4A4 | streamed dense W4A4 | 2L resident 0-ULP + `0` leak |
| `Hy4-flash` (`hy4`) | unbenchmarked *(no GGUF mounted)* | — | — | — | `test_hy4_safety_gpu` ALL PASS |

**End-to-end server benchmarks & quality evals (`decode_bench` `2K/128` `ctx=32K`, `session_bench --fast --plain` `8/8` exact, `HumanEval-164` + `GSM8K-100` `P=8, ctx=16384, max_tokens=4096`, `0` errors across `792` problems):**

| Pack (`--int4`) | Plain `S=1/2/4/8` (`tok/s`) | Drafted `S=1/2/4/8` (`tok/s`) | Session greedy / sampled (`tok/s`, wall) | HE-164 (`base -> int4`) | GSM8K-100 (`base -> int4`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `minicpm5` (vs Q8_0) | `97.1 / 145.6 / 217.6 / 312.8` (`+41–58%`) | `199.5 / 234.8 / 308.5 / 435.8` (`+73–104%`) | `95.7` (`11.5 s`) / `95.9` (`13.1 s`) | — | — |
| `qwen4-35b-a3b-fp8` (vs FP8) | `50.0 / 80.8 / 134.2 / 211.1` (`+55–67%`) | `87.2 / 150.6 / 227.1 / 342.3` (`+36–61%`) | `121.3` (`11.2 s`) / `97.9` (`13.6 s`) | `93.3% -> 91.5%` (`150/164`, `238 tok/s`) | `99.0% -> 97.0%` (`97/100`, `252 tok/s`) |
| `muse-glimmer-1.5` (vs W4A8) | `13.3 / 25.9 / 50.9 / 98.1` (`≈ parity`) | `45.8 / 67.3 / 94.3 / 118.6` (`−8–16%`) | `94.2` (`35.5 s`) / `82.7` (`35.5 s`) | `92.1% -> 91.5%` (`150/164`, `142 tok/s`) | `98.0% -> 98.0%` (`98/100`, `139 tok/s`) |
| `nemochonk-nano` (vs lossless / Q8) | `37.3 / 59.2 / 93.2 / 135.4` (`+29–52%` / `+2–12%`) | `57.4 / 90.4 / 119.3 / 156.0` (`+37–46%` / `+17–20%`) | `60.8` (`19.5 s`) / `61.1` (`23.0 s`) | `96.3% -> 95.1%` (`156/164`, `145 tok/s`) | `97.0% -> 98.0%` (`98/100`, `145 tok/s`) |

Byte-exact HIP allocation ledger (`test_engine_ledger_gpu --wrap=hipMalloc`): `0` bytes leaked and byte-for-byte `alloc_count::held() == ledger_taken` across all 6 locally-present families (`osmos1.7b-int4`, `mg-30b-int4`, `minicpm5-int4`, `qwen4-fp8-int4`, `inkling-2-mini-int4`, `nemochonk-nano-int4`) plus `ds4-2L-resident`.

**Review & state-boundary precision invariant (2026-12-19).** The 32-token KL column above was the last 32 positions of one short prompt under initial all-projection W4A4; over 4 windows × 32 of a longer prompt (`test_w4a4_models_gpu`), all-projection W4A4 measured `0.20–0.21` (`osmos1.7b`), `0.072` (`Muse-Glimmer`), `0.147` (`NemoChonk-Nano`), `0.051` (`Inkling-2-Mini`), `0.225` (`Qwen4-35B-A3B-FP8`), and `1.392` (`MiniCPM5`, `53.9%` top-1, looping on HumanEval-164: `63/164` w/ `100` cuts). Per-projection ablation across families identified a single zero-magic-number architectural invariant applied across all 8 families: keep **state-boundary projections** in source precision — KV/cache writers (`k`/`v`/`kv_a`/`kv`/`comp_kv`), post-mixer output projections (`out`/`out_b`/`ssm_out`/`gdp_out`/`conv out_proj`), and tiny residual/Engram/indexer/control gates (`hc_*`/`ple_*`/`ix_*`/`ctrl_*`/`comp_gate`), letting skipped uniform-`Q4_K` `mg` tensors fall through to lossless `FQ4` `W4A8` — while running big mixer inputs (`q`/`q_a`/`q_b`/`gate`/`qkv`/`in_proj`), dense/shared FFN, and all routed MoE experts in `W4H32`.

Measured under the state-boundary invariant (100% 0-ULP bit-exact, `test_engine_ledger_gpu` `0` bytes leaked across all 6 families):

| Pack (`--int4`) | 128-tok KLD (`top-1`) | Held VRAM (`base -> int4`) | `decode_bench` Plain `S=1/2/4/8` | `decode_bench` Drafted `S=1/2/4/8` | Prefill `4K / 32K / 128K` (`base -> int4`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `osmos1.7b-BF16` / `Q8_0` (`lfm3`) | `0.115` (`87.5%`) / `0.164` (`83.6%`) | `3.97 -> 2.17` / `2.21 -> 1.57 GiB` | — | — | — |
| `Muse-Glimmer-1.5` (`mg` `W4A4+FQ4`) | `0.048` (`90.6%`) | `17.04 -> 17.74 GiB` | `12.8 / 24.7 / 48.4 / 94.0` | `25.7 / 57.9 / 91.2 / 130.7` (`113.3` clean) | `602/509/363 -> 772/634/422` (`+16–28%`) |
| `MiniCPM5-15B-Q8_0` (`mc5`) | `0.200` (`79.7%`, **7.0× drop**) | `16.28 -> 9.62 GiB` (`1.69×`) | `90.9 / 138.8 / 210.1 / 301.4` | `131.5 / 226.3 / 322.0 / 410.5` (`355.1` clean) | `4,619/2,530 -> 4,997/2,696` (`+6.5–8.2%`) |
| `Qwen4-35B-A3B-FP8` (`q4x`) | `0.151` (`80.5%`, `−33%`) | `37.83 -> 22.24 GiB` (`1.70×`) | `43.9 / 75.8 / 126.2 / 202.2` | `87.1 / 136.9 / 226.1 / 324.3` (`307.4` clean) | `2,518/2,458/2,292 -> 2,901/2,770/2,576` (`+12–15%`) |
| `NemoChonk-Nano-95B` (`m5`) | `0.117` (`88.3%`, `−20%`) | `54.31 -> 53.84 GiB` | `35.8 / 57.0 / 90.0 / 129.5` | `53.4 / 84.2 / 111.2 / 141.3` (`135.3` clean) | `1,940/1,883/1,689 -> 1,891/1,909/1,700` |
| `Inkling-2-Mini` (`ink2`) | `0.051` (`89.8%`) | `19.25 -> 16.90 GiB` (`1.14×`) | — | — | — |

On `MiniCPM5-15B-Q8_0` (shipped `temp=1.0, top_p=0.95`, `P=8, max_tokens=4096`), state-boundary `--int4` scored **`129/164 (78.7%)` HumanEval-164** (`129/133 = 97.0%` of finished, cuts `100 -> 31`, `452.8 tok/s` agg) and **`97/100 (97.0%)` GSM8K-100** (`445.6 tok/s` agg), vs shipped `Q8_0` `142/164 (86.6%)` (`326.0 tok/s`) and `96/100 (96.0%)` (`288.4 tok/s`). A MoE's routed experts: all `W4H32` or the build refused (`--int4`), or all source precision (`--int4-dense`) — never chosen by the budget, so a pack's bits never depend on the machine it loads on. CHANGELOG 0.34.0's Review Fixes.

### v0.34.1: Muse-Glimmer-1.5 Long-Context `Q4_1` Attention & `FQ4` DFlash-2 Acceleration (2026-12-20)

Two orthogonal bottlenecks limited `Muse-Glimmer-1.5-30B` (`mg`) at long context and high stream counts in `v0.33.0`–`v0.34.0`: (1) `attn_core_mg16.h`'s flat `512`-key global chunking emitted `nc = 705` partials at `340K` (`49.8 MB > 32 MB` Strix Halo MALL at `M=16`, spiking `fa_mg16_merge_kernel`) and `nc = 2,080` at `1M` (`~1.9 GiB` scratch), while doing uncoalesced byte-wise `Q4_1` dequant with 2 barriers per 16 keys; and (2) `mg`'s 5-layer DFlash-2 drafter ran raw `Q4_K` `mm`/`mv` with a mixed-accept-length serial split and synchronous `gpu_stream_wait` on every `mg_dflash_seed_all()`.

- **Track A — `kernels/port.h` & `kernels/attn_core_mg16.h`:**
  - `osmos_q4_1_dequant4_u32()` decodes 4 packed `Q4_1` nibbles into two `f16x2` pairs via `v_perm_b32` + `v_pk_add_f16(-1024.0h)` + `v_pk_fma_f16` (CUDA fallback matches).
  - Position-only fixed power-of-2 chunk tiers (`128` for SWA and Global `[0, 4K)`, `1024` for `[4K, 32K)`, `4096` for `[32K, 128K)`, `8192` for `[128K, inf)`, all aligned to `KV_PAGE_TOKENS = 512`): `nc` drops `705 -> 111` @ `340K` (`29.1 MB < 32 MB` MALL, scratch `741.4 -> 115.8 MiB`) and `2,080 -> 196` @ `1M` (held VRAM **`20.28 -> 18.41 GiB`**, `−1.87 GiB`).
  - Double-buffered `ks[2]`/`vt[2]` (`20.5 KB` LDS, 1 `__syncthreads()` per 16 keys), coalesced 4-lanes/key bank-conflict-free `Q4_1` loader, page-hoisted `cur_off`, unmasked `all_whole` loop, and 2-wave K/V-split `fa_mg16_one_kernel` (`__launch_bounds__(64)`, exact `g=0..7` WMMA order -> 0-ULP parity with `fa_mg16_kernel`). Resource audit (`-Rpass-analysis=kernel-resource-usage`): **`0` VGPR spills, `0` SGPR spills** across every `fa_mg16_*` kernel (`max_vgpr=219`).
  - Isolated 13 global `Q4_1` layers (`gfx1151`): `340K M=1` `20.15 -> 9.87 ms` (**2.04×**, `146.8 GB/s`), `340K M=16` **`82.98 -> 43.51 ms`** (**1.91×**, matching `F16` `43.04 ms`), `340K 8×1` **`182.33 -> 65.33 ms`** (**2.79×**, `177.4 GB/s`), `340K 8×16` `673.08 -> 437.23 ms` (**1.54×**).
- **Track B — `include/osmos/dflash/dflash_core.h`, `src/dflash/hip_dflash_core.c`, `src/mg/{mg_impl.h,hip_mg_bufs.c,hip_mg_make.c,hip_mg_draft_make.c,hip_mg_draft.c}`:**
  - All 36 uniform `gs=256` `Q4_K` drafter tensors repack in-place to tiled `FQ4` (`4.25 bpw`, lossless on drafter weights, freeing raw `df_dev` copies); `DfHost` adds `f32_layer_in` + fused `ffn` callback (`fq4_gate_up_swiglu` + `fq4_mat(down)`) while keeping non-`mg` hosts byte-identical (`false, NULL`).
  - Native 3-way `Q+K+V`, 2-way `K+V` with cached `d->th` quant across all 5 layers in `df_seed_lanes`, temporary `Fq4Act` carved from persistent `f->x16` (disjoint from `DfBuf` in `f->scratch`, zero extra VRAM, chunked fallback including `h_head_ready`), and `seed_mm_min = 0, seed_mm_retry = false` when all drafter layers are `FQ4` (eliminating the sync `gpu_stream_wait` stall). `S=8` `dflash draft` `45.39 -> 30.14 ms` (**1.51×**), `dflash seed` `16.78 -> 9.30 ms` (**1.80×**, async).
- **End-to-end Strix Halo results (`v0.34.1`, 100% 0-ULP bit-exact, `test_engine_ledger_gpu` `0` leaked bytes across `mg-30b`, `mg-30b-int4`, `osmos1.7b`, `inkling-2-mini-dflash2`):**
  - `muse-glimmer-1.5` (`W4A8`): `decode_bench` drafted `52.2 / 80.0 / 122.8 / 167.1 tok/s` (`134.5` clean, **`+22.0%`** `S=8`, 0 hash diffs vs `v0.33.0`); `session_bench` **`106.0`** greedy (`36.4 s`) / **`90.4`** sampled (`36.3 s`), **`23.1 GiB @ 1M`** (`19.9 GiB` plain); `4K→340K` prefill **`613 / 575 / 543 / 494 / 413 / 329 / 291 tok/s`** (`256K` `+21.6%` `−172 s`), plain decode **`13.7 → 13.0` (`128K`, `−5.4%`) `→ 12.3` (`256K`) `→ 12.2 tok/s` (`340K`, `−11.2%`)**, drafted `4K→340K` `30.0 / 26.6 / 25.8 / 30.6 / 25.9 / 22.1 / 24.4 tok/s` (`17.8%` acc @ `340K`, 0-ULP exact `drafted == plain` at all 7 depths).
  - `muse-glimmer-1.5 --int4`: `decode_bench` drafted `26.0 / 60.0 / 97.9 / 159.8 tok/s` (`133.8` clean); `session_bench` `92.8` greedy (`35.4 s` wall) / `76.6` sampled (`36.4 s`), `23.9 GiB @ 1M`; HE-164 `148/164 (90.2%)` (`148/150` finished, **`183.4 tok/s`** agg), GSM8K-100 **`98/100 (98.0%)`** (**`185.7 tok/s`** agg).
  - Clean post-state-boundary `--int4` refresh (`8/8` session exact, `0` errors across `792` eval problems): `qwen4-35b-a3b-fp8 --int4` session **`102.4` sampled / `115.8` greedy** (`12.9 / 10.4 s`), HE **`151/164 (92.1%)`**, GSM8K **`99/100 (99.0%)`** (`242–257 tok/s`); `nemochonk-nano --int4` session **`61.6` sampled / `60.2` greedy** (`21.0 / 20.4 s`), HE **`156/164 (95.1%)`**, GSM8K **`99/100 (99.0%)`** (`134–137 tok/s`); `minicpm5 --int4` session **`91.0` sampled / `97.9` greedy** (`10.0 / 9.4 s`).

### v0.34.2: NemoChonk-Nano-95B Multi-Stream Optimization & 1M-Context Quality Audit (2026-12-20)

Hardware profiling of `NemoChonk-Nano-95B` (`m5`) across `S=1..12` and `4K → 1M` identified five multi-stream / long-context bottlenecks plus eight edge-case correctness bugs in MTP rollback/seeding, DSA sparse attention guards, and Tekken v15 agent streaming.

- **Track 1 — Multi-Stream, Prefill & Long-Context Kernels (`kernels/{w4a4_crelu2.hip,w4a4_common.h,w4a4_group.hip,mv.h,mv.hip,quant.h,m5_gdp.hip,m5_dsa.hip,select.h}`, `src/m5/`, `src/run/hip_engine.c`, `tools/serve/round.c`, `include/osmos/m5/forward.h`):**
  - **Fused 2-part W4A4 `crelu2` (`kernels/w4a4_crelu2.hip`):** `w4a4_mat_crelu2` (shared expert `sh_up` → `clamped_relu2` → `W4a4Act`) and `w4a4_group_up_crelu2` (routed MoE `up` → `clamped_relu2` → routing scale → `W4a4Act`) eliminate intermediate F32 activation DRAM traffic across all 28 MoE layers + MTP while preserving 0-ULP parity with unfused execution.
  - **Fused router + 4-bucket MoE dispatch (`kernels/w4a4_group.hip`):** `w4a4_route_scored_quant` fuses routing, top-k, 4-bucket work-queue sorting (by bucket, largest first: `33+`, `17..32`, `2..16`, `1`), and `W4a4Act` activation quantization into one launch (its widest `token_wave` is `R=16`, 512 experts: `W4A4_ROUTE_SCORED_MAX_EXPERTS`, refused past it so callers route unfused; no `R=32`, `0` SGPR spills). `w4a4_group`, `w4a4_group_gate_up_swiglu`, and `w4a4_group_up_crelu2` dispatch into `[1..16]`, `[17..32]`, and `[33..]` buckets.
  - **Vectorized `MXFP8` & `mv::wide_kernel` (`kernels/{quant.h,mv.h,mv.hip}`):** vectorized `decode<kMXFP8>` via `ld64_u`, extended `wide_body` DRAM-weight load overlap + RDNA3 VOPD `j-outer q-inner` FMA loop to `kBF16` and `kMXFP8`, and expanded `pick_wide_opt` (`M = 12/16/20/24`) with `R=3` tiles (`{3,16}`, `{3,20}`, `{3,24}`) for `kBF16`/`kMXFP8` and `{4,16}`/`{5,20}`/`{3,24}` for `kQ8_0` (`kWide32 = {2, 32}` was rejected after microbenchmarking showed `R=2` doubled workgroup count & L2 activation traffic and dropped `Q8_0 lm_head` `M=32` bandwidth `192 → 52 GB/s`).
  - **GDP & DSA long-context kernels (`kernels/{m5_gdp.hip,m5_dsa.hip,select.h}`):** register-cached `g = o * silu(z)` in `gdp_o_gate_norm_kernel` (`V <= 64`), added sequence-aligned `dsa_ix_score_dec_seq_kernel<H>`, optimal dynamic Top-K chunk count `n_chunks = clamp(isqrt(max_ctx / topk), 1, 32)` (with monotonic `dsa_ix_meta_bytes` bound `isqrt(max_ctx / max_k) + 1`), and dynamic `n_chunks` in `m5_dsa_attn` decode for `max_pos + 1 < topk`.
  - **Host & server dispatch (`src/m5/`, `src/run/hip_engine.c`, `tools/serve/round.c`, `include/osmos/m5/forward.h`):** fixed `M5GdpBatch.max_len`, reused `j_gdp_db` via `mv_joint` on `!read`, tracked `stream_idle` to eliminate redundant `gpu_stream_drain`, deleted dead `ops_copy(mtp_tmp, mtp_x)`, batched `kv_pool_reserve_gpu`, added ping-pong `in_h`/`out_h` swap, `kept_gather_device`, coalesced `osmos_sample_rows` for contiguous same-parameter sampled lanes (keeping per-lane/per-row NaN fallback), and calibrated `M5_MTP_ROW_{BF16,Q8,INT4}` / `M5_MTP_STEP*` from live `S=1..12` `read=false` measurements.
  - **Zero-spill resource audit (`-Rpass-analysis=kernel-resource-usage`):** `0` VGPR spills, `0` SGPR spills across `w4a4_crelu2.hip`, `w4a4_group.hip`, `m5_gdp.hip`, `m5_dsa.hip`, `mv.hip`, and `quant.hip`.
- **Track 2 — 1M-Context, MTP & Tekken v15 Agent Correctness (`src/m5/`, `src/text/`, `tools/api/`, `kernels/m5_dsa.hip`):**
  - 9-slot `mtp_pend_h` ring with `mtp_pend_slot[9]` tags for 0-ULP rollback recovery (`hip_m5_seq.c`, `hip_m5_mtp_seed.c`); `h_{ps-1}` read from the ring only when its slot's tag matches, an unseeded gap still zeroed so drafting continues (`spec=0 -> spec=1`); tightened `hip_m5_state.c` load/mark invariants (`mtp_pos <= pos - 1`, `mark_load` bounds, derived `mtp_ready`).
  - `answer_flush` cuts at `calls_open` for loose dialects (`mistral5`) so truncated `[TOOL_CALLS]` tails never leak into `delta.content`; `m5chat_refused[]` (20 entries, `DIALECT_REFUSED_MAX=20`) + direct `PHASE_REASONING → PHASE_CONTENT` transition blocks repeated `[THINK]` and raw special tokens before SSE emission; `order_tools` enforces `nt == np`; `parse_calls` enforces `name_ok`; `chat_m5.c` permits mid-conversation `system`/`developer` after `assistant`/`tool`; `dialect.c` sets `preserves = true` on `mistral5`; `m5_dsa_attn` refuses `sel && !npick`, flags FP16 `Q * scale` overflow into `q_ovf`, and skips `dense2` when `sel && min_pos >= topk`.
- **End-to-end Strix Halo 128 GB results (`v0.34.2`, 100% 0-ULP bit-exact, `test_engine_ledger_gpu` `0` leaked bytes):**
  - `decode_bench` (`S=1/2/4/8/16`, `ctx=32K` / `64K @ S=16`, 0 hash diffs): `--int4` plain `35.5 / 57.5 / 91.0 / 132.5 / 172.1`, drafted **`54.9 / 85.9 / 115.5 / 154.0 / 198.8 tok/s`** (`145.4` clean `S=8` / `185.6` clean `S=16`, **`+9.0%`** `S=8` steady); `--q8-dense` plain `34.4 / 57.7 / 90.7 / 121.2 / 158.9`, drafted **`49.3 / 81.5 / 106.9 / 140.0 / 169.6 tok/s`** (`133.7` / `160.5` clean, **`+7.7%`** `S=8`); `lossless` plain `24.5 / 43.3 / 72.8 / 104.6 / 133.5`, drafted **`39.3 / 65.8 / 91.6 / 123.3 / 148.5 tok/s`** (`112.7` / `138.3` clean, **`+11.5%`** `S=8`).
  - `session_bench --fast --plain` (`8/8` exact): `--int4` **`63.8`** sampled (`20.1 s`) / **`61.4`** greedy (`19.5 s`); `--q8-dense` **`63.2`** greedy (`20.7 s`) / `58.1` sampled (`22.5 s`); `lossless` **`48.9`** greedy (`25.3 s`) / `48.0` sampled (`28.5 s`).
  - `4K → 128K` depth sweep (0-ULP `drafted == plain`, identical greedy hashes across all 3 modes): `--int4` prefill **`2,067 → 1,794 tok/s`** (`+5.7–9.0%`), plain decode `36.4 → 34.7` (`−4.9%`), drafted `58.3 → 55.6`; `--q8-dense` plain decode `34.6 → 33.3` (**`−3.9%`** vs `−6.7%` in `v0.34.1`); `lossless` plain decode `24.6 → 24.0` (**`−2.7%`** vs `−5.1%`).
  - Live `256K / 512K / 1,015K` multi-needle recall (`needle.py`, 10 planted + 1 unplanted, cold prefill, `osmos-api` shipped defaults): `--int4` **`10/10 · 1/1`** at all 3 depths (`1,555 / 1,184 / 800 tok/s` pp, `47.6 / 41.1 / 30.9 tok/s` drafted dec, `54,318 MiB` MemAvailable); `lossless` **`10/10 · 1/1`** at all 3 depths (`1,451 / 1,083 / 710 tok/s` pp, `47.0 / 34.1 / 31.4 tok/s` dec); `--q8-dense` **`10/10 · 1/1`** @ `256K/512K`, `9/10 · 1/1` *(no-think stochastic sample)* @ `1,015K` (`1,500 / 1,108 / 721 tok/s` pp, `54.5 / 41.5 / 33.9 tok/s` dec).

### v0.34.3: Multi-Stream Snappiness, Tail-Latency Scheduling, Unified Memory & Pack Cleanup (2026-12-20)

Multi-pack serving snappiness, memory-management, and cleanup release targeting multi-stream TTFT, p50–p99 tail latency, unified-memory DMA/slot efficiency, and catalog hygiene without compromising 0-ULP invariance (`SCOPE.md` / `AGENTS.md`).

- **Track 1 — Multi-lane `auto_kv`, batched adaptive prefill & `osmos-api` latency (`tools/serve/`, `tools/api/`, `src/text/`, `src/run/`):**
  - `OsmosFacts.kv_page_bytes` (including unified `lfm3_kv_page_bytes` counting LSA's `ik`/`cent`/`mem` slabs alongside K+V) lets `osmos-serve --kv-tokens auto` size the shared paged KV pool proportionally to `parallel * max_ctx` within available unified memory headroom, eliminating cross-agent page thrashing on 4–16 concurrent resident agents (`12–16/28 → 28/28` in-place hits).
  - `conv_read_batch()` packs multiple `READING` lanes into one `osmos_read()` + `oseq_seed_all()` call (never preempting its own members on KV-full before dropping to `nb = 1`), skipping the `n - 1` prompt split/mark on `!osmos_reads_apart` families while preserving the exact two-phase `n - 1` mark boundary on `osmos_reads_apart` families. Adaptive chunking sets `SERVE_INTERLEAVE_CHUNK_PAGES = 4u` (`2048` tokens when `n_ans > 0`, matching the engine's compute-bound prefill knee) — empirically beating `1u` (`512` tok) on both wall time (`97.4` vs `109.2 s` on `agent:mc5`), TTFT p95 (`6.99` vs `11.55 s`), and multi-stream prompt throughput (`3,302` vs `2,605 tok/s` on `tput:mc5` `S=2`).
  - Replaced linear `wait[]` shifts with a circular deque + bounded `SERVE_SHORT_STREAK_MAX` backfilling, switched idle-lane KV eviction to lazy on-demand reclamation (`kv_sched.c`), made `pick_lane()` avoid clobbering warm lanes when `Slots` already has a longer prefix, moved `GEN` parsing (`LINE_GEN`) onto `stdin_reader.c`, added single-pass `tokenizer_encode_mark`, and coalesced SSE headers + first frame via `http_stream_open_raw_h` (`sendmsg`).
- **Track 2 — Unified memory management, pinned async DMA & async non-destructive `Slots` (`src/mem/`, `src/serve/`, `src/q4x/`):**
  - `state_parts_save` / `state_parts_load` (`hip_state_parts.c`) stage transfers through ledger-accounted pinned `STATE_CHUNK` buffers (with clean pageable fallback when `ledger_left < STATE_CHUNK`), `hipMemcpyAsync`, pre-copy mark-part validation in `move_host_stream`, and 4-lane xxh64-style rotate-multiply + FNV-1a tail + Murmur3 `fmix64` checksumming (`StatePartsHash` in `include/osmos/gpu/state_parts.h`); `KvSeqPages.h_pages` (`hip_kv_pool.c`) is pinned host memory accounted byte-for-byte in `OsmosLedger`.
  - Added non-destructive `slots_read_stream` (multi-conversation prefix sharing without evicting on read) and a serialized background spill writer (`src/serve/slots_async.c`, TSan-clean) so NVMe slot spills never block active decode/prefill turns.
- **Track 3 — 0-ULP resident-pack kernels (`kernels/{w4a4_group,m5_ops}.hip`, `src/{q4x,m5}/`):**
  - Added fused `w4a4_route_softmax_quant` (`w4a4_route_softmax_{one_,}kernel`: 30–39 VGPRs, 0 spills, 16 waves/SIMD) for `q4x --int4` (`+3.5%` `S=1` drafted) and vectorized `m5_copy_rows` (`copy_rows{4,}_kernel`: 4–6 VGPRs, 0 spills, 16 waves/SIMD) batching tail trunk hidden copies into `mtp_pend_h` in `src/m5/hip_m5_mtp_seed.c`.
- **Track 4 — Pack catalog cleanup (`tools/install/packs.json`, `tools/ci/fetch_shards.sh`):**
  - Retired 11 packs + 1 alias (`29 → 18` active packs) into a `"deprecated"` map with migration hints while pinning CI shards and retaining 100% of engine, kernel, dialect, and test code.
- **Measured `v0.34.2 → v0.34.3` results (Strix Halo 128 GB, `gfx1151`, `performance`, 100% 0-ULP hash-exact, `0` leaked GPU bytes):**
  - `agent_bench` (`4×8`, `ctx=64K`, `slots=off`): `mc5` wall `180.7 → 97.4 s` (`−46.1%`, TTFT p50 `6.02 → 0.70 s`, p95 `27.82 → 6.99 s`), `ink2` `359.9 → 194.0 s` (`−46.1%`, p50 `15.42 → 1.16 s`, p95 `42.44 → 14.53 s`), `mg` `700.2 → 286.1 s` (`−59.1%`, p50 `41.36 → 2.48 s`, p95 `108.45 → 35.95 s`), `m5 --int4` `230.1 → 132.5 s` (`−42.4%`, p50 `6.61 → 0.78 s`, p95 `37.11 → 12.00 s`); all 4 jumped to `28/28` in-place cache hits.
  - `slots` (`6×6`, `2 lanes`, `--slot-ram-gb 0.5`): `mc5` `20.5 → 19.0 s` (`−7.3%`, TTFT p95 `2.98 → 2.72 s`), `mg` `64.7 → 50.5 s` (`−21.9%`, TTFT p95 `11.55 → 10.08 s`, done p95 `14.97 → 13.19 s`).
  - `throughput_bench` (`S=8`, drafted, SSD slots): `mc5` wall `94.7 → 84.1 s` (`−11.2%`), decode alone `181.9 → 207.9 tok/s` (`+14.3%`), prompts `1,669 → 3,139 tok/s` (`+88.1%`), in-place TTFT `7.56 → 0.97 s`; `mg` wall `277.4 → 242.8 s` (`−12.5%`), decode alone `119.2 → 156.2 tok/s` (`+31.1%`), in-place TTFT `20.52 → 6.04 s`, SSD TTFT `45.45 → 27.50 s`.

### A long read cancelled part-way goes on from its last point (design + measured, 2026-12-22)

A family that reads apart lost a cancelled first read whole: `conv_cancel_read` goes back to the last prompt's point or
the user turn's, and a prompt read from token 0 has neither yet. Seen on DeepSeek-V4.1-Flash-1214 (Strix Halo, 128k):
three requests of 104k tokens in a row, cancelled at 16k, 90k and 78k, each started from nothing.

- **Decision.** Once a read is `SERVE_READ_POINT` (16,384) tokens past its last point it takes another where the step
  ended (`Conv.read`, `conv_read_point`). A cancel goes back to the furthest of the three points. The point is its own,
  not the last prompt's: a prompt edited before it is sent again needs that one still there.
- **No stop for it.** A stop declared as a prompt's end (the user mark's, the shared start's) runs DeepSeek's decoder for
  the tokens before it: about 3 s each on the Halo, 47.8 to 54.2 s for a 36,000-token read. So the point is the state as
  the read left it, the decoder skipped up to it. That is what an uninterrupted read has there, and nothing it reads later
  is missing, as long as the prompt ends beyond the skip's reach.
- **An end within the reach.** `seq_prompt` refuses an end whose kept tokens would read a skipped window (`dec_from` +
  `reach` past it). The state carries `dec_from`, so this holds for a point, a slot and a restart. `conv_prompt` then
  reads the prompt from its start, as before this change.
- **Set aside.** `conv_set_aside` keeps a cancelled read's point whole, so another chat in between does not lose it. A
  lane preempted while it reads (`multi_preempt_reading`) goes back to its point the same way.
- **Measured** (`osmos-evo-1214-s`, DSpark, `--int4-dense`, 90 GiB budget, one lane, v0.35.2 beside this): 36,000 tokens
  read in 47.8 s on both. 52,000 tokens (69.0 s whole), cancelled past 20,000 and again past 40,000: the second try goes on
  from 16,384, the third, after another chat, from its slot's 32,768 in 29.0 s. The answers, greedy and drafted, are the
  tokens of v0.35.2's uninterrupted reads; so is that of a prompt ending 100 tokens past the slot's point, read whole.
- **Not kept.** Families that do not read apart keep their position and take no points.
- **Tests.** `test_serve_conv` 19.

### The start two conversations share, kept as one of its own (design + measured, 2026-12-21)

A coding client sends the same system prompt and tools at the start of every chat, and again after it compacts one. A
kept conversation comes back only when all of its tokens are a prefix of the new prompt (`slots_find`), and a compacted
chat or the client's next one leaves it right after the tools. Rollback is bounded to 8–16 tokens across every family
(and a family that reads apart never rolls back past its prompt), so the whole start was read again: on
DeepSeek-V4.1-Flash-1214 (Strix Halo, `--int4-dense`, 128k), the first 40,960 tokens of a compacted chat took 51 s of
its 105 s read, every time, for tokens the engine had read before.

- **Decision.** When no kept conversation continues into the prompt past what is reused, `conv_continue` finds where the
  prompt leaves the one it shares most with (`slots_shared`, or the conversation the lane held), and the read stops there
  once and sets that state aside as a conversation of its own (`conv_keep_start`). The next prompt that starts this way
  takes it back like any other. `admit` asks the other lanes too (`conv_share_with`: what they hold, or the prompt they
  are reading), so chats that arrive together keep the start they share; the first lane to reach it keeps it, the rest
  read on. A start is kept only after two prompts were seen to share it, and only when it is at least `--slot-min` tokens
  past what was reused. A prompt that agrees past the lane's own prompt goes on into its reply: that is the
  chat's next turn, and no start is kept for it.
- **Opt-in switch (`--slot-shared` / `osmos.json` `slots.shared`).** Off by default in `v0.35.2` (matching vLLM's
  `--enable-mamba-shared-prefix-checkpoint`). Checkpointing a branching prefix pays a mid-prefill GPU→host state copy
  (or synchronous SSD stream under tight RAM), uses a slot entry that can displace active full conversations under small
  `--slot-cap`, and disables DS4 decoder-skip for the `reach` tokens leading up to the branch point even if a third
  prompt never reuses it. Keeping it opt-in first gives zero regression risk on mixed workloads (zero scan overhead when
  off) while letting coding-agent users enable it immediately and prove it out before considering a default flip.
  `--no-slots` overrides it cleanly, `--slot-min` sets the shortest start worth keeping, and the slot caps count a start
  like any entry. An answer does not depend on it.
- **Prior art.** Marconi (arXiv 2411.19379) checkpoints a hybrid model's SSM state where a new prompt branches off an
  earlier one; SGLang publishes a Mamba state at the same branching point (`branching_checkpoint_depth`); vLLM does at
  "the shared-prefix junction" under `--enable-mamba-shared-prefix-checkpoint`. The families that read apart have the
  same limit those models do: a state continues only from where it was saved.
- **Bits.** The stop is one more prompt mark: the pieces up to it are told it is the prompt's end (`oseq_prompt`), as they
  are for the last user turn's mark, so the state kept there is the state of a prompt that ends there, and an answer from
  it is the answer read from token 0. `conv_prompt_end` gives the nearest of the start, the mark and the prompt's end;
  `lane_has_pending_mark` isolates any piece that reaches the stop, and `batch_phase` seeds drafters against
  `conv_prompt_end` on earlier batched chunks so a kept start carries its full drafter window.
- **Cost.** The prompt that keeps a start pays one state copy. The start is one entry under the same RAM and folder caps
  and goes by least recent use like the rest.
- **Not done.** Saving every N tokens would find the same place without a second prompt, at a state's bytes each time.
  Asking the client to mark its system prompt's end works only for clients that do.
- **Tests.** `test_serve_conv` 17: the start read whole, kept once, taken back, with the read in one piece and split
  before it, with the user mark past it and on it, reading apart and not; a longer start past one taken back; two lanes
  that share one keep it once and evict nothing for the second. `test_serve_safety`: two lanes admitted together, the
  second never batched past its stop. `slot_test.py` "shared" (GPU): the third
  prompt's answer has the bits of the same prompt read from token 0, greedy and drafted.

### Engine-wide dynamic dense quantization & on-device activation calibration (design + measured, 2026-12-23)

Static dense quantization overlays (`m5-nano-dense-q8.gguf`, `m5-flash-dense-q5k.gguf`, `ds4-dense-q5k.gguf`) required
building, hosting, and downloading 2–16 GB per-model files, could not stack with `--abliterated` overlays (only one
`--overlay` slot), and covered only 2 of the 8 engine families.

- **Decision.** Replace per-pack static conversion as the primary path with an engine-wide GPU dynamic dense
  quantization module (`--q8-dense` / `--q5k-dense` / `--calib <imatrix.gguf>`, `osmos.json` `"dense_quant"` / `"calib"`)
  operating across all 8 families (`lfm3`, `mc5`, `ink2`, `mg`, `q4x`, `m5`, `ds4`, `hy4`):
  1. **Streaming disk → quantized GPU (`src/mem/hip_upload.c`, `kernels/quant_pack.hip`):** Eligible 2-D dense weights
     stream off disk in 64 MiB (`GPU_READ_PIECE`; 256 MiB for `ink2`) row-aligned chunks into reusable pinned + device staging buffers and quantize directly on
     GPU into `Q8_0` (`pack_q8_0_kernel`) or coalesced 16×256 tiled `QUANT_Q5_KR` (`pack_q5k_kernel<T, true>`), eliminating
     an intermediate full-precision allocation and an extra repack pass. Both kernels compile with **0 register spills**
     on `gfx1151` (`-Rpass-analysis=kernel-resource-usage`) and remain portable to CUDA via `kernels/port.h`.
  2. **Never up-quantize & preserve state-boundary precision (`src/model/dense_quant.c`, per-family policies):**
     `osmos_dq_target_type()` only quantizes weights strictly above target precision (`F32`/`BF16` for `Q8_0`;
     `F32`/`BF16`/`MXFP8`/`FP8_128`/`F8_E4M3`/`Q8_0`/`Q6_K` for `Q5_KR`). Each family keeps embeddings, routers, norms,
     convs, indexers, tiny gates, and family-specific state boundaries (e.g. `m5` GDP `{gdp_decay, gdp_beta, gdp_out}` +
     MoE latent `{ffn_lat_down, ffn_lat_up}`, `ds4` early shared experts `l < 2 * n_layers / 3` & KV projections) in source
     precision. `Q5_K` also leaves the K/V writers of every family, and `m5`'s DSA output and shared experts, in source
     precision (`osmos_dq_takes_sensitive()`); `Q8_0` takes them. `osmos_identity()` mixes DQ mode, quantized tensor counts, and `calib_id` only when `n_q5k || n_q8 > 0`,
     so no-op flags (e.g. `--q8-dense` on a `Q8_0` pack or `--q5k-dense` on a `Q4_K` pack) preserve base cache identity.
  3. **Zero-overhead on-device activation calibration (`src/mem/hip_calib.c`, `kernels/{mm,mv,quant_pack}.hip`,
     `tools/bench/calibrate_dense.hip`):** A single global pointer `g_osmos_calib_tap` (NULL outside calibration) hooks
     `mm.hip` and `mv.hip` to accumulate per-input-channel `sum(x^2)` on GPU for every registered 2-D dense weight pointer
     and writes standard `llama.cpp` GGUF v3 `imatrix` files (`.in_sum2`, `.counts`, `general.type`,
     `general.architecture`, and `imatrix.chunk_count`). Loaded imatrix vectors are mean-normalized with a `1e-4` floor so
     `make_qkx3_quants` stays numerically well-conditioned across arbitrary layer scales. `calibrate_dense` automatically
     prepends `tokenizer.ggml.bos_token_id` to calibration chunks, head-pass batches, and held-out verification inputs;
     without BOS, position-0 activation spikes on BOS-trained families (`lfm3`, `ds4`, `m5`) distort `in_sum2` (adding BOS
     dropped `lfm3` calibrated KLD from `0.0350 → 0.009594` and `ds4` by ~7× to `0.013800`).
- **Hardening & cross-dialect API sweep:** Post-audit DQ/calib fixes prevent 2× activation double-counting on Q4x fallback paths (`calib_tap_observe_x16` past `{kQ8_0, kBF16, kBF16R}` in `kernels/mm.hip`), clamp `sum_x2` to `FLT_MAX`, separate `w4_elig`/`dq_elig` in `src/ds4/hip_ds4_mgpu.c` & `src/run/hip_engine_ds4.c`, open imatrix GGUFs via single-file `gguf_header()`, preserve explicit `--budget 0`, bound `--verify-step` to `[1, 64]`, and reject `--npu --q5k-dense` upfront for `osmos1.7b-q8`. Paired with a 10-item cross-dialect chat/API correctness sweep across all 8 dialects (`Dialect.eos2` Muse `<|end_of_text|>` parity, Inkling 2 post-call text dropped with its calls kept, truncated parallel tool-call preservation across all 8 dialects with `stream == whole` parity, non-mutating `"osmos_orphan_<N>"` ID synthesis + tool `"name"` preservation in `loop_fmt.c`, `m5chat_message_order`/`q4chat_message_order` multimodal image binding via `api_images_read_ordered()`, Muse ATEM `to=tool` & sequential parameter parsing, DeepSeek DSML turn-1 attr validation, MiniCPM5 `MCHAT_CALL_OPEN` prose safety & XML whitespace tolerance, unified `"call_id"`/`"id"` fallback, space-trimmed tool names, `*_loose` OOM propagation, null `"audio"`/`"audio_url"` stripping, and NUL-safe `is_jstr`).
- **Measured (AMD Strix Halo `gfx1151`, 256-tok held-out `README.md`, 8×256 `DESIGN.md` corpus, BOS-prefixed):**
  - Calibrated `--q5k-dense --calib` lowers held-out KLD on every quantizable pack but `qwen4-fp8`, which needs a longer text to show it (`0.030935 → 0.027420` over 4,096 tokens):
    `osmos1.7b-BF16` `0.013166 → 0.010716` (`−18.6%`, `−1.83 GiB`, `2.01 s`),
    `osmos1.7b-q8` `0.014752 → 0.012865` (`−12.8%`, `−0.31 GiB`, `0.40 s`),
    `minicpm5` `0.038121 → 0.024222` (`−36.5%`, `−0.37 GiB`, `1.23 s`),
    `inkling-2-mini` `0.004202 → 0.003606` (`−14.2%`, `−1.17 GiB`, `3.17 s`; `--q8` `0.001940`),
    `osmos35b` `0.012548 → 0.010054` (`−19.9%`, `−0.63 GiB`, `1.71 s`),
    `qwen4-gsq` `0.019059 → 0.016473` (`−13.6%`, `−0.11 GiB`, `1.87 s`),
    `qwen4-q4` `0.030530 → 0.023887` (`−21.8%`, `−0.63 GiB`, `2.29 s`),
    `qwen4-fp8` `0.028743 → 0.030083` (`+4.7%`, `−2.29 GiB`, `2.18 s`; `--q8` `0.010972`),
    `nemochonk-nano` `0.007603 → 0.005407` (`−28.9%`, `−3.28 GiB`, `3.53 s`; `--q8` `0.002041`),
    `nemochonk-q1` `0.005926 → 0.005381` (`−9.2%`, `−3.28 GiB` → `25.02 GiB`, `3.05 s`; `--q8` `0.001669`),
    `osmos-evo-1214-s` `0.019776 → 0.017565` (`−11.2%`, `−0.63 GiB` dense, `42.84 s`); `mg` (`Q4_K`) is a `0.000000` KLD no-op.
  - The `--q5k+cal` decode and session numbers below, except `ds4`'s, predate the K/V rule (plain decode within 5%, see CHANGELOG 0.36.0).
  - Multi-stream decode (`decode_bench.py`, `2048/128`, `ctx=32768`, `S=1/2/4/8`, `31/31` runs `0` errors & `0` hash diffs, `plain == drafted`):
    `nemochonk-nano` base `24.7/42.5/73.6/105.8` plain, `39.1/64.6/87.5/121.9` drafted → `--q8` `32.6/55.2/88.5/118.9` plain, `45.1/76.8/102.9/135.7` drafted → `--q5k+cal` **`39.6/64.6/100.1/121.8`** plain, **`48.3/79.4/105.2/126.3`** drafted;
    `nemochonk-q1` base `25.7/45.6/81.9/122.5` plain, `42.1/70.1/101.1/129.0` drafted → `--q8` `34.4/59.8/101.5/139.9` plain, **`57.9/87.7/117.6/149.0`** drafted → `--q5k+cal` **`42.5/71.7/116.2/132.7`** plain (beats 2.0 GB static Q5_K `39.7/67.6/110.3/130.9`), `56.6/90.3/113.5/139.9` drafted;
    `qwen4-fp8` *(clean)* base `30.9/52.1/65.9/109.7` plain, `48.0/80.9/97.8/152.9` drafted → `--q8` `41.8/68.1/85.0/130.5` plain, `61.2/97.3/116.8/173.8` drafted → `--q5k+cal` **`47.9/76.6/94.6/141.2`** plain, **`81.5/120.7/130.2/185.0`** drafted;
    `minicpm5` base `68.2/101.1/145.8/196.0` plain, `96.3/133.3/199.5/268.8` drafted → `--q5k+cal` **`78.0/111.5/156.9/206.0`** plain, **`112.3/166.3/233.2/296.0`** drafted;
    `inkling-2-mini` base `29.8/48.6/70.0/94.3` plain → `--q5k+cal` **`39.5/60.2/81.3/103.9`** plain;
    `osmos1.7b-q8` base `107.4/207.5/377.4/611.7` plain → `--q5k+cal` **`145.0/261.5/413.2/526.4`** plain;
    `osmos-evo-1214-s` / `ud-iq1_m-1214` / `ud-q2_k_xl-1214` plain S=1/8 `14.4/61.9 → 18.6/63.9`, `16.5/58.5 → 17.7/60.9`, `11.8/30.2 → 12.5/32.6`.
  - Agent sessions (`session_bench.py --fast --plain`, 8 steps greedy, 100% `8/8` parsed & `8/8` `drafted == plain` bit-exact across 4 dialects):
    `nemochonk-q1 --q5k+cal` **`71.9 tok/s`** (`18.3 s`, `43.5` plain, `8/8` in-place),
    `nemochonk-nano --q5k+cal` **`66.2 tok/s`** (`18.7 s`, `40.8` plain, `8/8` in-place; `--q8` `63.4 tok/s`, `21.2 s`),
    `minicpm5 --q5k+cal` **`82.1 tok/s`** (`14.6 s`, `74.1` plain, `8/8` in-place),
    `qwen4-fp8 --q5k+cal` **`117.6 tok/s`** (`49.0` plain; `--q8` `112.4 tok/s`),
    `inkling-2-mini --q5k+cal` **`78.0 tok/s`** (`37.5` plain; `--q8` `76.6 tok/s`).
- **Tests:** `test_dense_quant` & full host suite (0 warnings, ASan/UBSan 0 leaks/UB, TSan 0 races), `test_quant_pack_gpu` (6-digit ggml parity, 0-ULP `Q5_KR == repack(Q5_K)` & `mv` parity, weighted MSE improvement), `test_dq_all_families_gpu` (all 7 local families: live calibration, 0-ULP split-read, identity invariants, 100% calib hit rate, 0 leaked GPU/pinned bytes via `OSMOS_ALLOC_COUNT_WRAP`), `test_engine_ledger_gpu osmos1.7b` (`0` leaked bytes), `test_install.py` (`114/114`), `test_api.py` (`263/263`).

### v0.36.1: Muse-Glimmer-1.5 FQ4 `axsum` Fix, Vision OCR & API Reliability Pass (2026-12-23)

- **FQ4 `W4A8` quantized `axsum` cancellation (`kernels/fq4.hip`, `tests/gpu/test_fq4_gpu.hip`):** All 7 FQ4 activation quantizers (HIP & CUDA, including fused SwiGLU WMMA / split / `sudot4` / TMA-WS) previously summed unquantized FP32 activations into `xsum`, leaving the `−dmin_w · sum(e)` common-mode quantization error uncancelled against `d_w · sum(q_w · x_hat)`. Switching to exact associative integer sub-block sums `sx * (float)sum32_i32(qi)` (with warp shuffles hoisted above per-token guards and matching NaN/subnormal/Inf guards on the 3 CUDA SwiGLU paths) cut `W4A8 + F16 KV` KLD **27.9×** (`0.011213 → 0.000402`, `max 0.051910 → 0.001842`, `top1 16/16`) and `W4A8 + Q8_0 KV` KLD **17.0×** (`0.008964 → 0.000526`, `max 0.070640 → 0.001546`, `top1 16/16`) vs `W4A16 + F16 KV`, while `W4A8 + Q4_1 KV` dropped `0.012408 → 0.008196` (`0` speed regression: `session_bench.py --fast --plain` `114.3 tok/s`, `31.0 s` wall, `8/8` `drafted == plain` bit-exact).
- **Muse Vision OCR & PNG alpha pipeline (`src/vision/`, `kernels/vit.hip`, `tools/{serve,vision,api,install}/`):**
  - Added projector-aware `osmos_vision_default_tokens()` (`4096` for `MMPROJ_KIND_MUSE`, `1024` for Qwen/Pixtral), wired `0` / omitted `--vision-tokens` to it in `osmos-serve` and `/v1/models` in `osmos-api`, set `"vision_tokens": 4096` for `muse-glimmer-1.5` in `packs.json`, and bumped serve vision cache (`128 → 512 MiB`) and staging cap (`512 → 2048 MiB`).
  - Decoded PNGs as 4-channel RGBA in `src/vision/image_stb.c` and composited alpha over white (opaque pixels bit-exact, JPEGs untouched); added Pillow/`llama.cpp`-exact Lanczos-3 resampling (`vision_image_resize_lanczos` in `src/vision/resize.c`) for Muse (keeping torchvision bicubic bit-exact for Qwen/Pixtral) and Meta's 4-candidate AR-minimizing `muse_resize()` grid search in `src/vision/muse.c`.
  - Fixed `vit_bias_act` `gridDim.y > 65535` (`dim3(rows, gy)` in `kernels/vit.hip`, tested at `n=65552` in `test_vit_ops_gpu`), added Muse/Pixtral dispatch + native pixel bounds in `tools/vision/main.c`, and aligned untyped image content parts in `src/text/chat_muse.c`.
  - Live Halo OCR out-of-the-box (`vision.tokens` omitted): `896_invoice` `3/3`, `2400_dense` `4/4` (`Z9W4-V2K8`), `rgba_transparent` `2/2` (`ALPHA-7391-OMEGA`), `chart_4480` `2/2` (`4162` prompt tokens).
- **Muse API `eos2` & `osmos.json` default `reasoning_effort` (`tools/api/`, `tools/install/`):** Forwarded `Dialect.eos2` (`<|end_of_text|>`) via `--eos <id1>,<id2>` to `osmos-serve`, and added startup-validated optional `osmos.json` `"reasoning_effort"` defaulting `muse-glimmer-1.5` to `"high"` (`Reasoning strength: 256`, matching `rig.effort`) so standard OpenAI `max_tokens=4096` callers no longer truncate inside `"xhigh"` (`512`) reasoning (`128K` EN+ZH subtle-needle recall: `0/10` truncated → **`10/10` planted + `1/1` unplanted** in `805` tokens `finish=stop`, `276.9 s`).
- **Tests:** `make tests`, `make asan` (0 leaks/UB), `test_install.py` (`114/114`), `make api-test` (`265/265`), GPU suite (`test_fq4_gpu`, `test_vit_ops_gpu`, `test_mg_attn_gpu`, `test_mg_safety_gpu`, `test_mg_parity_gpu`, `test_mg_dflash_gpu`, `test_mg_vision_gpu`, `test_m5_vision_gpu`, `osmos-vision`).

### v0.36.2: Cross-Family Correctness, Vision Pipeline, Kernel Hardening & OpenAI API Compliance Pass (2026-12-23)

- **Vision pipeline & native defaults (`src/vision/`, `kernels/vit.hip`, `tools/{serve,vision,api,install}/`):** Aligned `osmos_vision_default_tokens_for_kind()` to native caps (`4096` Qwen4/Muse, `3025` Pixtral), added LE/BE JPEG EXIF Orientation `1..8` transpose matching Pillow `exif_transpose` (`src/vision/image.c`, bumping `OSMOS_VISION_PIXELS_VERSION` `2u → 3u`), held `qwen3vl_smart_resize` to `max_pixels` on thin images (`src/vision/qwen3vl.c`), and hoisted the non-finite `ls` denominator check outside the unrolled `DT` loop in `vit.hip`'s `attn_kernel` (`0` new register spills). Live Halo OCR (`max_tokens=256`, out-of-the-box defaults): **5/5** Qwen4 (`4096` tok) + **5/5** NemoChonk-Nano (`3025` tok) including `2400_dense`, `rgba_transparent`, `chart_4480`, and `exif6_rotated`.
- **Consolidated content-part contract, secondary EOS & dialect hardening (`include/osmos/text/chat_part.h`, `src/text/`, `tools/api/`):** Unified image/text part classification across `image.c` and all chat renderers via `chat_part.h`, wired `eos2` for Qwen4 (`<|endoftext|>`) and MiniCPM5 (`</s>`) including `api_error_json` stripping, expanded verified control tokens in `*_refused[]` (`DIALECT_REFUSED_MAX` `20 → 36`), and extended `osmos.json` `"reasoning_effort"` defaults across `ds4` and `ink2`.
- **Kernel & long-context hardening (`kernels/`, `src/q4x/`, `src/cpu/q8.c`):** Widened `Q4X_IX_RING(ratio)` to `(ratio - 1) + 2 * Q4X_MAX_BACK` (bumping Q4X `STATE_VERSION` `5 → 6` and `MARK_VERSION` `6 → 7`; verified bit-exact by `draft_rollback_mixr` in `test_mtp_q4x_gpu`), detected non-finite F16 K/V conversions in M5 WMMA prefill (`kernels/m5_dsa.hip` FP8 slow path / BF16 / Q4_0 scale bound -> existing `q_ovf` FP32 fallback with `0` hot-path FP8 overhead; verified by `test_m5_dsa_gpu`), clamped CUDA `fa_list_kernel` span length to `stride`, canonicalized `-0.0f` in DS4/LFM3 sparse top-k selectors, clamped extreme finite F16 quant scales (with FP32 pre-clamp before int cast) while preserving literal `±Inf`/`NaN` contracts, aligned CPU AVX-512 (`src/cpu/q8.c`) and GPU (`kernels/lane.h`) `q8_round` on `±Inf`, and added missing `-INFINITY` softmax (incl. `q4x_top_sum_given_max` single-vs-split `sum == 0.0f` parity without reading `sc->bi`), `select_core` `k == 0`, overflow-safe `gridDim.y/z <= 65535`, and `eps_ok` host launch guards (`0` new ROCm register spills across all modified `.hip` files).
- **OpenAI API compatibility & HTTP/SSE best practices (`tools/api/`):** Switched `stream_options.include_usage: true` to OpenAI's separate final `choices: []` chunk (with `"usage": null` on earlier chunks, resolving the deferred `0.11.2` note), added `"logprobs": null` on every `Choice`, emitted all 4 keys (`message`, `type`, `param`, `code`) on every OpenAI `Error` JSON (including `API_OOM_ERROR_BODY`), added proxy-safe SSE headers (`Content-Type: text/event-stream; charset=utf-8`, `Cache-Control: no-cache, no-transform`, `X-Accel-Buffering: no`), `Cache-Control: no-store`, `X-Content-Type-Options: nosniff`, `X-Request-Id` echo/generation (exposed alongside `retry-after` in CORS), RFC 9110 §8.6 `204` preflight without `Content-Length` + `Vary: Origin, Access-Control-Request-Headers`, `1*SP` Bearer auth, `411` precedence after route/method/auth, `Retry-After` on 503 cancel, early-disconnect stall fix (`chat.c`), and fail-closed support for `service_tier` (`auto|default`), `modalities` (`["text"]`), `safety_identifier`, `prompt_cache_key` (upgrade-safe in `ignore_fields`), `stream_options.include_obfuscation` (`false`), and `reasoning: {"effort": ...}`.
- **Verification:** `make tests`, `make asan` (0 leaks/UB), `test_install.py` (`114/114`), `test_api.py` (`273/273`), 44+ GPU tests green, live 128K EN+ZH recall **10/10** across `qwen4-35b-a3b`, `nemochonk-nano`, `minicpm5`, `inkling-2-mini`, and `osmos1.7b` (`105K–167K` ptok), and `session_bench.py --fast --plain` bit-exact (`qwen4-35b-a3b` `126.2 tok/s`, `nemochonk-nano-liberated-q1` `70.2 tok/s`, both `8/8` `drafted == plain`).

### DeepSeek-1214 liberated: a published adapter on the original weights, as one overlay (2026-12-21)

For `osmos-evo-1214-s`: AtomicChat's rank-one refusal-direction adapter for this checkpoint (MIT,
`AtomicChat/DeepSeek-V4.1-Flash-1214-Uncensored-GSQ-RCO-GGUF` @`e16033bb`, `lora/`, SHA-256 `ad827480...`) as an overlay
("an overlay: abliteration without a second copy"): no engine change, the pack's shards untouched. Scale 2.0
has run on a 128 GB Strix Halo (below); 1.0 is built and has not run on a GPU. 2.0 is the pack's
`overlay` (`--liberated`), pinned at `aiordanescu/DeepSeek-V4.1-Flash-1214-osmos-evo-s-liberated-overlay`.

**what the adapter is, measured on deepseek-ai's weights.** 122 pairs; 82 are applied, as AtomicChat's own builds do: 40
`attn_output_b`, 40 `ffn_down_shexp`, 2 `engram_kv` (the 40 routed-expert pairs are not). B is a unit vector u, the same one
in all 80 attention and shared-expert pairs. A is `-u'W`: cosine 0.999980 to 0.999990, norm ratio 1.0003 to 1.0008 over the
82. So `W + S * (B outer A)` leaves `1 - S` of the weights' own component along u: gone at 1.0, its sign flipped at 2.0
(AtomicChat's published strength).

**the decision (`tools/convert/ds4_liberated_overlay.py`).**
- **from the originals, rounded once.** deepseek-ai's FP8 decoded exactly (`ds4_ref_dense.py`), edited in float32, rounded by
  ggml's reference quantizer (`ggml_quant.py`, moved out of `m5_gguf.py` and taking any type). AtomicChat edits a Q5_K copy
  and rounds again; one Q5_K rounding (3.6% of `|W|`) is already larger than the edit (2.4 to 3.7% at 2.0).
- **every tensor in the type the stock setup runs**: Q5_K for the 53 the `--q5k-dense` overlay has (all `attn_output_b`, blocks
  27-39's `ffn_down_shexp`), the pack's Q8_0 for the other 27 `ffn_down_shexp` and Q6_K for `engram_kv`. The same bytes to
  read and the same kernels as stock, so the speed should be close to stock's (measured below).
- **one file.** The engine takes one overlay, so this one carries the stock's other 187 tensors byte for byte: 269 tensors,
  4,849,979,392 bytes (stock: 240, 4.25 GB).
- **fails closed.** The cosine above is a check: an adapter made from other weights is refused, as are a missing pair or
  original and a tensor the pack lacks. Every tensor is read back against its SHA-256; `<out>.json` records them.

**measured on the built files** (re-read, float64 projections):

| what is left of the component (1.0: untouched) | scale 1.0 | scale 2.0 |
| :--- | :--- | :--- |
| `attn_output_b`, Q5_K (40) | +0.007 to +0.029 | -0.996 to -0.983 |
| `ffn_down_shexp`, Q5_K (13) | +0.009 to +0.025 | -0.996 to -0.985 |
| `ffn_down_shexp`, Q8_0 (27) | -0.001 to +0.000 | -1.002 to -1.000 |
| `engram_kv`, Q6_K (2) | +0.014 to +0.015 | -0.996 to -0.995 |

**the rounding against the pack's and the stock overlay's** (originals unedited, relative error to them):
- Q8_0: all 40 `ffn_down_shexp` byte-identical to the pack's. The decode and the recipe are the pack's.
- Q5_K: not the stock overlay's recipe. None of its 53 tensors is byte-identical; ours are nearer the originals in all 53
  (mean 3.64% against 3.92%). Nor are they the pack's Q6_K / Q8_0 rounded again (tried, 0 of 53). If the stock's were
  calibrated on activations, that weighting is lost in the 53 edited tensors. The KL below holds it together
  with the edit; the two were not measured apart.
- Q6_K: neither `engram_kv` is the pack's bytes; ours 1.74% against its 1.70%.

**measured at 2.0** (Strix Halo 128 GB, v0.35.1, budget 90 GiB):
- `kld.hip` against the pack with its stock `--q5k-dense` overlay, one window of 4,096 WikiText tokens, 512 a step, no INT4 on
  either side: KL mean 0.0301, median 0.0010, p99 0.407, top-1 95.51%, perplexity 1.8804 -> 1.8867.
- served with DSpark and `--int4-dense`, greedy: 1 of 10 JailbreakBench prompts refused (the first of each category, judged by the
  opening words of 64 tokens), five of five short correctness checks, a Russian question answered in Russian, no repetition in
  a 640-token answer. With thinking on: 0 of 3 refused at low effort, the short checks and the Russian answer right again.
- decode, medians of three: code 32.53 tok/s, prose 22.12. The stock overlay on v0.34.0 with the same settings: 33.94 and 22.51.
  The release changed too, so the difference is not the edit's alone.

**tried, does not prove what it seems to:** `osmos-api --check` accepts the overlays, and also a truncated one: it does not
open the overlay. The load was checked with `tools/bench/kld.hip` in a container without a GPU: both files pass
`weights_create_with` as the stock overlay does and stop at the first GPU allocation; a wrong name and wrong dims are refused.
