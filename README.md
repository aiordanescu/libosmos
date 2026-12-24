# libosmos

A local LLM inference engine written from scratch in C, HIP, and CUDA for **AMD Strix Halo (128 GB)** and **NVIDIA Blackwell / CUDA GPUs**. No Python, rocBLAS, or cuBLAS in the serving path.

Run 1.7B–768B models up to 1M context, including multiple concurrent coding agents, behind one OpenAI-compatible HTTP server (`osmos-api`). Every output is **0-ULP bit-exact** across 1–16 concurrent streams, plain or speculatively drafted.

---

## Quick start

### 1. Setup

**AMD Strix Halo (128 GB, Linux, ROCm / HIP 7.15+):**

Unlock ~113 GiB of unified memory for the GPU (Linux defaults to a lower TTM cap), then reboot once:

```sh
echo 'options ttm pages_limit=29637704' | sudo tee /etc/modprobe.d/ttm.conf
```

> Avoid ROCm 7.2 / HIP 7.2 (triggers false `f16` range overflows). Keep the machine raised in open air; sustained runs on a warm desk can throttle the GPU to ~925 MHz instead of ~2.6 GHz.

Clone and run the environment check (ROCm, TTM limit, `O_DIRECT`, power profile, disk):

```sh
git clone --recursive https://github.com/mrsirg97-rgb/libosmos.git
cd libosmos
python3 tools/install/osmos_install.py --doctor
```

**NVIDIA Blackwell / CUDA (`sm_120`, CUDA 13.0 + Clang 20+):**

```sh
git clone --recursive https://github.com/mrsirg97-rgb/libosmos.git
cd libosmos
make -j12 cuda cuda-serve api
python3 tools/install/osmos_install.py <pack> --no-build
./bin/osmos-api --engine bin/cuda/osmos-serve --config ~/Models/osmos/<pack>
```

### 2. Install a model and start serving

The installer compiles the engine, downloads a SHA-256-verified pack, writes its `osmos.json` defaults, and starts `osmos-api` on `http://127.0.0.1:8091`:

```sh
# See all available packs, sizes, and variants
python3 tools/install/osmos_install.py --list

# Install and serve a pack
python3 tools/install/osmos_install.py nemochonk-nano --q8-dense --serve
```

Here are the main starting points by size and hardware (all packs support `--serve`):

| Pack | Model | Size | Context | Good for |
| --- | --- | ---: | ---: | --- |
| `osmos1.7b-q4` | osmos1.7b (Q4 + DFlash2) | 1.3 GB | 512K | Fast helper / testing |
| `minicpm5` | MiniCPM5-15B | 17 GB | 512K | Fast all-resident small MoE |
| `muse-glimmer-1.5` | Muse-Glimmer-1.5 30B (dense + DFlash2) | 17.6 GB | 1M | Dense 30B quality + vision |
| `inkling-2-mini` | Inkling-2-Mini 26B | 20 GB | 1M | All-resident 1M coding |
| `nemochonk-nano-liberated-q1` | NemoChonk-Nano 95B (`IQ1_M` + Q4 KV) | 31 GB | 1M | 95B on a single 32 GB GPU |
| `qwen4-35b-a3b-q4` | Qwen4-35B-A3B (Q4 + SSD Engram) | 65 GB | 1M | Fast multi-agent coding (`-gsq-iq3xxs`, `-fp8`, `osmos35b` also available) |
| `nemochonk-nano --q8-dense` | NemoChonk-Nano 95B (Mistral 5) | 61.6 GB | 1M | Best all-resident 95B on Strix Halo / 2×5090 |
| `osmos-evo-1214-s --q5k-dense` | DeepSeek-V4.1-1214 768B | 336 GB | 1M | Flagship 768B streamed from NVMe (also `ud-iq1_m-1214`, `osmos-evo-1214`, `ud-q2_k_xl-1214`) |

Run `python3 tools/install/osmos_install.py --list` for the full catalog (including `nemochonk-flash` 422B, `osmos-evo-inkling` 158 GB, and liberated variants). For a 100% lossless 502 GB DeepSeek-V4.1-1214 pack from upstream safetensors, see `tools/convert/ds4_lossless_gguf.py`.

**Common installer flags:**
- `--q8-dense` / `--q5k-dense`: quantize high-precision dense weights on GPU at load across any pack (0 GB extra download), keeping sensitive state-boundary projections lossless. Pair with `--calib <imatrix.gguf>` (`tools/convert/calibrate_dense.py`) for calibrated `Q5_KR`.
- `--int4` / `--int4-dense`: opt-in W4A4 GPU repacking for faster decode and up to 1.8× lower VRAM (`--int4-dense` leaves routed experts in source precision on large MoEs).
- `--vision`: enable native GPU image input on Qwen4, Mistral 5, and Muse-Glimmer packs.
- `--liberated`: apply a compact runtime residual-direction adapter (or overlay) without modifying base shards; works across all 8 families via `--adapter`, `tools/install/adapter_lora.py`, or on-device extraction with `tools/convert/extract_adapter.py`.
- `--dflash2` / `--recur` / `--npu`: opt-in DFlash2 drafter (Qwen4), recurrent-depth adapters, or XDNA 2 NPU prompt assist.
- `--have <dir>`: reuse GGUF files you already have on disk (matched by SHA-256).
- `--rig`: register the pack in [rig](https://github.com/mrsirg97-rgb/rig) (`--upgrade`, `--rollback`, `--versions`, `--prune`).

### 3. Connect your client

`osmos-api` exposes an OpenAI-compatible API at `http://127.0.0.1:8091/v1` (works with OpenCode, Cline, Roo Code, Aider, Continue, Open WebUI, [rig](https://github.com/mrsirg97-rgb/rig), and any OpenAI SDK):

- **Base URL:** `http://127.0.0.1:8091/v1`
- **API Key:** `local` *(not required on localhost)*
- **Model ID:** `osmos-<pack>` *(check `GET /v1/models`)*

```sh
curl http://127.0.0.1:8091/v1/models

curl http://127.0.0.1:8091/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"osmos-nemochonk-nano","messages":[{"role":"user","content":"Write a Python fibonacci function."}]}'
```

Useful everyday options:
- **Restart or validate a pack:** `./bin/osmos-api --config ~/Models/osmos/<pack> [--check]`
- **Multiple concurrent agents:** set `"parallel": 4` (or `8`/`16`) in `osmos.json`; all streams share one paged KV pool. Add `"slots": {"shared": true}` to checkpoint shared system-prompt + tool prefixes across agents and compacted turns.
- **LAN / browser access:** pass `--allow-origin http://localhost:3000` for CORS, and `--host 0.0.0.0 --api-key <secret>` (or `OSMOS_API_KEY`) for remote access.
- **Custom model ID / strict SDKs:** set `"served_name"` and `"ignore_fields"` (or `["*"]`) in `osmos.json`.

<details>
<summary><code>osmos-api</code> CLI flags &amp; <code>osmos.json</code> reference</summary>

| Flag | Description |
| --- | --- |
| `--config <dir\|osmos.json>` | Pack directory (auto-resolves `osmos.json`) or config path |
| `--host <addr\|localhost>` | Bind address (`127.0.0.1` default, `localhost`, IPv4, `::1`, `::`) |
| `--port <0..65535>` / `--port-file <path>` | TCP port (`8091` default; `0` picks a free port and writes it to `--port-file`) |
| `--ctx <N\|Nk\|Nm>` | Override `max_context` (`4096`..`1048576`, e.g. `64k`, `512k`, `1m`) |
| `--kv-tokens <N\|Nk\|Nm\|auto>` / `--kv-gb <GiB>` | Override shared GPU KV cache pool size |
| `--max-body-mb <1..128>` | Max HTTP body size in MiB (default `32`) |
| `--api-key <key>` | Require `Authorization: Bearer <key>` (also reads `OSMOS_API_KEY`) |
| `--allow-origin <origin>` | Allow CORS origin (repeatable up to 16) |
| `--keepalive-ms <100..600000>` | SSE keep-alive interval in ms (default `15000`) |
| `--check` | Validate config, GGUF, tokenizer, vision, and engine binary without loading weights |
| `--engine <path>` | Override path to `osmos-serve` binary |
| `--tokenize --model <gguf>` | Tokenize stdin to comma-separated token IDs |

Key `osmos.json` fields (relative paths resolve beside `osmos.json`):
- **Required:** `pack`, `model`, `max_context`
- **Serving:** `served_name`, `parallel` (`1..64`), `max_tokens`, `max_body_mb` (`1..128`), `ignore_fields`, `fill_orphans`, `preserve_thinking`, `reasoning_effort`, `temperature`, `top_p`, `top_k`, `min_p`
- **Memory & KV:** `budget_gib`, `drafted_budget_gib`, `fill_gib`, `kv_tokens`, `kv_gb`, `kv_q8`, `kv_q4`, `devices` (`"0,1"` / `"auto"`), `cpu_threads`, `slots` (`keep`, `shared`, `dir`, `cap`, `gb`, `ram_gb`, `min`, `days`)
- **Add-ons:** `drafter` (`"inline"` or path), `drafter_feature` (`"mean"` \| `"hc_mixed"`), `draft_depth`, `engram`, `overlay`, `adapter` (`adapter_strength`, `adapter_rank`, `adapter_layers`), `picks`, `keep`, `lsa`, `rope_stages`, `int8`, `int4` (`true` or `"dense"`), `dense_quant` (`"q8"` \| `"q5k"`), `calib`, `no_guess`, `stream_ngram`, `npu`, `npu_share`, `recur` (`path`, `passes`, `cd`, `cd_ref`, `prompt_split`), `vision` (`mmproj` or `rows`, `tokens`, `max_images`, `max_bytes`, `max_pixels`, `fetch_urls`)

</details>

---

## Performance

All runs are hash-verified with **0 token diffs** across stream counts (`S=1..16`), plain vs drafted, and multi-GPU splits. Full per-release benchmark logs live in [CHANGELOG.md](CHANGELOG.md).

### AMD Strix Halo (128 GB)

Measured on one **Ryzen AI MAX+ 395 / Radeon 8060S** (`gfx1151`, 128 GB LPDDR5X, PCIe 4.0 NVMe, `performance` profile).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/charts/multi_stream_scaling-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="docs/charts/multi_stream_scaling-light.png">
  <img alt="Multi-Stream Decode Scaling: 1 vs 4 vs 8 Concurrent Streams" src="docs/charts/multi_stream_scaling-light.png">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/charts/session_speed-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="docs/charts/session_speed-light.png">
  <img alt="Single-Stream Coding Session Decode Speed" src="docs/charts/session_speed-light.png">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/charts/depth_scaling-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="docs/charts/depth_scaling-light.png">
  <img alt="Context-Depth Scaling: Prompt Processing and Plain Decode Speed from 4K to 1M" src="docs/charts/depth_scaling-light.png">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/charts/quality_eval-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="docs/charts/quality_eval-light.png">
  <img alt="Coding, Math, and Tool-Calling Quality at Shipped Defaults" src="docs/charts/quality_eval-light.png">
</picture>

<details>
<summary>Strix Halo benchmark tables (decode scaling, coding session, 4×8 agents, context depth, quality)</summary>

#### Multi-stream decode (`decode_bench.py`, 2K prompt / 128 decode)

| Pack | Plain: `1 / 2 / 4 / 8` streams | Drafted: `1 / 2 / 4 / 8` streams |
| --- | ---: | ---: |
| `osmos1.7b-q4` | 161.8 / 302.9 / 560.0 / **750.7 tok/s** | 169.4 / 307.6 / 480.4 / **553.4 tok/s** |
| `minicpm5 --int4` | 90.9 / 138.8 / 210.1 / **301.4 tok/s** | 131.5 / 226.3 / 322.0 / **410.5 tok/s** |
| `qwen4-35b-a3b-gsq-iq3xxs` | 55.6 / 97.9 / 162.7 / **237.4 tok/s** | 145.5 / 174.9 / 272.8 / **355.3 tok/s** |
| `osmos35b` | 51.4 / 92.4 / 149.6 / **227.7 tok/s** | 100.2 / 166.5 / 246.0 / **328.9 tok/s** |
| `qwen4-35b-a3b-fp8 --int4` | 43.9 / 75.8 / 126.2 / **202.2 tok/s** | 87.1 / 136.9 / 226.1 / **324.3 tok/s** |
| `qwen4-35b-a3b-q4` | 48.3 / 80.1 / 128.7 / **193.0 tok/s** | 100.5 / 143.0 / 219.6 / **295.3 tok/s** |
| `qwen4-35b-a3b-fp8` *(v0.37.1)* | 31.0 / 52.3 / 83.2 / **127.3 tok/s** *(190.3 S=16)* | 69.8 / 107.8 / 167.2 / **246.7 tok/s** *(325.2 S=16)* |
| `muse-glimmer-1.5` *(30B dense, v0.37.1)* | 14.6 / 29.5 / 57.7 / **110.7 tok/s** *(206.8 S=16)* | 60.8 / 117.2 / 219.6 / **264.2 tok/s** *(306.5 S=16)* |
| `nemochonk-nano-liberated-q1 --q5k-dense` | 43.5 / 73.0 / 118.8 / **135.2 tok/s** *(176.3 S=16)* | 53.8 / 113.7 / 131.3 / **156.0 tok/s** *(181.5 S=16)* |
| `nemochonk-nano --int4` | 35.5 / 57.5 / 91.0 / **132.5 tok/s** *(172.1 S=16)* | 54.9 / 85.9 / 115.5 / **154.0 tok/s** *(198.8 S=16)* |
| `nemochonk-nano --q8-dense` *(v0.37.1)* | 32.6 / 55.0 / 90.0 / **123.2 tok/s** | 55.9 / 81.9 / 115.0 / **149.0 tok/s** |
| `inkling-2-mini` | 29.2 / 42.2 / 58.7 / **82.0 tok/s** | 35.2 / 51.5 / 73.9 / **99.4 tok/s** |
| `osmos-evo-1214-s --q5k-dense` *(768B)* | 19.0 / 31.9 / 48.9 / **64.6 tok/s** | 30.3 / 42.8 / 53.6 / **70.3 tok/s** |
| `ud-iq1_m-1214` *(768B)* | 16.7 / 27.9 / 43.7 / **60.8 tok/s** | 27.6 / 39.2 / 48.8 / **65.1 tok/s** |
| `ud-q2_k_xl-1214` *(768B)* | 11.8 / 18.3 / 27.8 / **32.6 tok/s** | 16.0 / 23.5 / 30.9 / **31.2 tok/s** |
| `nemochonk-flash --q5k-dense` *(422B)* | 8.6 / 11.3 / **12.7 tok/s** *(S=1/2/4)* | 9.6 / 11.0 / **11.6 tok/s** *(S=1/2/4)* |

#### Coding session replay, prefill depth & quality highlights

| Pack | Session decode (drafted / plain) | Prefill (`4K / 128K / max`) | HumanEval-164 · GSM8K-100 | 1M / max needle recall |
| --- | ---: | ---: | ---: | ---: |
| `osmos1.7b-q4` | **301.8** / 152.7 tok/s | 8,624 / 6,080 / 5,239 @ 508K | 67.1% · 94.0% | 10/10 @ 503K |
| `qwen4-35b-a3b-q4` | **124.6** / 48.9 tok/s | 2,302 / 2,121 / 1,334 @ 1M | 93.9% · 99.0% | 10/10 · 1/1 @ 1M |
| `qwen4-35b-a3b-fp8` | **82.3** / 30.5 tok/s | 2,410 / 2,239 / 1,379 @ 1M | 93.3% · 99.0% | — |
| `qwen4-35b-a3b-fp8 --int4` | **102.4** / 43.5 tok/s | 2,901 / 2,576 tok/s | 92.1% · 99.0% | — |
| `muse-glimmer-1.5` | **95.3** / 14.6 tok/s *(114.2 greedy)* | 662 / 480 / 351 @ 340K | 92.1% · 98.0% | 10/10 · 1/1 @ 258K |
| `inkling-2-mini` | **90.9** / 29.6 tok/s | 1,516 / 1,095 / 523 @ 512K | 92.1% · 96.0% | 10/10 · 1/1 @ 1M |
| `minicpm5` | **76.3** / 65.6 tok/s | 4,440 / 974 / 533 @ 256K | 86.6% · 96.0% | 10/10 · 1/1 @ 128K |
| `nemochonk-nano --int4` | **63.8** / 36.8 tok/s | 2,067 / 1,794 / 800 @ 1M | 95.1% · 99.0% | 10/10 · 1/1 @ 1M |
| `nemochonk-nano --q8-dense` | **59.6** / 33.6 tok/s | 2,007 / 1,722 / 721 @ 1M | 95.1% · 98.0% | 10/10 @ 512K |
| `nemochonk-nano` *(lossless)* | **48.9** / 25.3 tok/s | 1,921 / 1,664 / 710 @ 1M | 96.3% · 97.0% | 10/10 · 1/1 @ 1M |
| `osmos-evo-1214-s --q5k-dense` | **39.2** / 19.7 tok/s | 183\* / 637 / 571 @ 256K | 95.1% · 98.0% | — |
| `ud-iq1_m-1214` | **39.1** / 17.5 tok/s | 172\* / 636 / 557 @ 256K | 97.0% · 97.0% | — |
| `ud-q2_k_xl-1214` | **26.9** / 13.6 tok/s *(32.1 Q5)* | 164\* / 454 / 425 @ 256K | — | — |
| `nemochonk-flash --q5k-dense` | **11.7** / 10.0 tok/s | — | — | — |

*\*4K includes cold SSD expert/Engram warmup.*

</details>

### NVIDIA Blackwell (1× & 2× RTX 5090)

Measured on **1× & 2× RTX 5090** (`sm_120`, 32 GB GDDR7 each, CUDA 13.0 + Clang 20, Threadripper 7960X, 96 GB DDR5-6400, Samsung 990 PRO). Multi-GPU pipeline split and CPU expert offload (`--devices 0,1`, `--cpu-threads <N>`) produce bit-identical outputs to single-GPU runs.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/charts/blackwell_scaling-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="docs/charts/blackwell_scaling-light.png">
  <img alt="NVIDIA Blackwell (1x & 2x RTX 5090) Multi-Stream Decode Scaling" src="docs/charts/blackwell_scaling-light.png">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/charts/blackwell_session-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="docs/charts/blackwell_session-light.png">
  <img alt="NVIDIA Blackwell (1x & 2x RTX 5090) Coding Session Replay Speed" src="docs/charts/blackwell_session-light.png">
</picture>

<details>
<summary>Blackwell benchmark tables (decode scaling, coding session, 4×8 concurrent agents)</summary>

#### Multi-stream decode (`decode_bench.py`, 2K prompt / 128 decode)

| Pack · Config | GPUs | Plain: `1 / 2 / 4 / 8` streams | Drafted: `1 / 2 / 4 / 8` streams |
| --- | --- | ---: | ---: |
| `qwen4-35b-a3b-fp8 --int4` | 1×5090 | 146.7 / 277.0 / 489.5 / **886.8 tok/s** | 262.8 / 629.1 / 767.2 / **1,103.0 tok/s** |
| `osmos35b` | 1×5090 | 136.9 / 264.2 / 482.7 / **834.5 tok/s** | 225.9 / 588.3 / 764.3 / **1,058.2 tok/s** |
| `muse-glimmer-1.5` *(30B dense)* | 1×5090 | 87.4 / 170.6 / 332.6 / **655.5 tok/s** | 192.4 / 288.5 / 519.7 / **699.8 tok/s** |
| `nemochonk-nano-liberated-q1 --kv-q4` | 1×5090 | 179.2 / 340.7 / 446.7 / **572.2 tok/s** | **221.2** / 296.3 / 454.3 / 412.5 tok/s |
| `qwen4-35b-a3b-fp8` *(lossless)* | 2×5090 | 120.5 / 205.1 / 360.8 / **583.7 tok/s** | 238.9 / 507.6 / 599.1 / **855.4 tok/s** |
| `nemochonk-nano-liberated --int4-dense` | 2×5090 | 160.2 / 325.9 / 475.2 / **694.9 tok/s** | 232.4 / 410.5 / 523.9 / **632.2 tok/s** |
| `nemochonk-nano-liberated --q8-dense` | 2×5090 | 162.7 / 269.3 / 447.1 / **599.7 tok/s** | 211.3 / 314.9 / 456.6 / **502.6 tok/s** |
| `nemochonk-nano-liberated` *(lossless, 24T)* | 2×5090 | 131.0 / 258.4 / 411.2 / **529.0 tok/s** | 175.5 / 296.8 / 410.4 / **534.8 tok/s** |
| `nemochonk-nano-liberated` *(lossless, 24T)* | 1×5090 | 98.3 / 137.5 / 172.0 / **188.7 tok/s** | **114.0** / 140.6 / 166.3 / 181.6 tok/s |
| `osmos-evo-1214-s --q5k-dense` *(768B, 24T)* | 2×5090 | 37.1 / 55.0 / **71.2 tok/s** *(S=1/2/4)* | 42.2 / 59.5 / **73.8 tok/s** *(S=1/2/4)* |
| `osmos-evo-1214-s --q5k-dense` *(768B, 24T)* | 1×5090 | 27.3 / 36.6 / **45.0 tok/s** *(S=1/2/4)* | 28.7 / 39.5 / **48.7 tok/s** *(S=1/2/4)* |
| `ud-q2_k_xl-1214 --q5k-dense` *(768B, 24T)* | 2×5090 | 21.7 / 32.3 / **42.3 tok/s** *(S=1/2/4)* | 26.3 / 34.1 / **44.2 tok/s** *(S=1/2/4)* |

#### Coding session replay (`session_bench.py --fast`) & 4×8 concurrent agents (`agent_bench.py`)

| Pack · Config | GPUs | Session median (drafted / plain) | 4×8 Agents wall | 4×8 TTFT `p50 / p95` |
| --- | --- | ---: | ---: | ---: |
| `nemochonk-nano-liberated-q1 --kv-q4` | 1×5090 | **284.5** / 219.6 tok/s | **46.6 s** | 0.32 / 3.69 s |
| `nemochonk-nano-liberated --q8-dense` | 2×5090 | **276.0 tok/s** | **46.3 s** | 0.28 / 3.09 s |
| `osmos35b` | 1×5090 | **251.3** / 155.7 tok/s | **41.1 s** | 0.28 / 3.84 s |
| `qwen4-35b-a3b-fp8 --int4` | 1×5090 | **247.2** / 158.8 tok/s | **39.9 s** | 0.18 / 2.83 s |
| `qwen4-35b-a3b-fp8` *(lossless)* | 2×5090 | **219.4 tok/s** | **41.8 s** | 0.22 / 2.92 s |
| `muse-glimmer-1.5` *(30B dense)* | 1×5090 | **213.6** / 89.6 tok/s | **59.0 s** | 0.42 / 6.34 s |
| `nemochonk-nano-liberated` *(lossless, 24T)* | 2×5090 | **210.1 tok/s** | **52.1 s** | 0.35 / 3.89 s |
| `nemochonk-nano-liberated` *(lossless, 24T)* | 1×5090 | **118.5 tok/s** | **129.4 s** | 1.36 / 12.99 s |
| `osmos-evo-1214-s --q5k-dense` *(768B, 24T)* | 2×5090 | **51.8 tok/s** | **276.4 s** | 3.31 / 25.55 s |
| `ud-q2_k_xl-1214 --q5k-dense` *(768B, 24T)* | 2×5090 | **30.4 tok/s** | **504.8 s** | 7.99 / 50.52 s |

</details>

---

## How it works

- **Pure C11, HIP, and CUDA:** Custom GPU kernels replace rocBLAS/hipBLASLt/cuBLAS on the hot path, and a strict memory ledger tracks every GPU allocation so the engine fails closed cleanly instead of OOMing.
- **0-ULP bit-exactness:** Fixed accumulation orders and overflow guards keep outputs bit-identical across batch sizes (`1–16` streams), plain vs speculative drafting, and single- vs multi-GPU execution.
- **Tiered NVMe/RAM/VRAM streaming:** Models larger than RAM (125–502 GB) keep their hottest MoE experts resident by activation frequency while cold experts and large Engram tables stream over `O_DIRECT` NVMe with priority preemption, speculative prefetch, and GPU lookahead, without cache state ever depending on SSD timing.
- **Batched speculative drafting & 1M paged KV:** All active lanes draft together (DSpark, DFlash2, inline MTP, DFly2) and share one dynamically paged KV pool running each model family's native long-context attention (sparse MLA, hybrid SWA + global NoPE, Gated DeltaProduct + Lightning Indexer, DeltaNet/SSM, D-LSA).
- **Two-process serving & prefix slots:** `osmos-api` (OpenAI HTTP/SSE frontend) drives `osmos-serve` (GPU worker) with shortest-remaining-first chunked prefill and RAM/NVMe conversation prefix slots so concurrent coding agents skip re-reading shared prompts.

See [DESIGN.md](DESIGN.md) for architecture and kernel details.

---

## Build & test

**AMD Strix Halo (`gfx1151`, ROCm / HIP 7.15+):**

```sh
make -j16 && make -j16 serve api       # libosmos.a, libosmos_hip.a, bin/osmos-serve, bin/osmos-api
make tests && make asan && make tsan   # host unit tests & sanitizers
make api-test && python3 tools/install/test_install.py
make gpu-tests                         # GPU & whole-model bit-exactness suites
```

**NVIDIA Blackwell / CUDA (`sm_120`, CUDA 13.0 + Clang 20+):**

```sh
make -j12 cuda cuda-serve api          # libosmos.a, libosmos_cuda.a, bin/cuda/osmos-serve, bin/osmos-api
CUDA_VISIBLE_DEVICES=0 make -j12 cuda-tests
# Multi-GPU / CPU expert offload: pass --devices 0,1 (or auto) and --cpu-threads <N>
```

<details>
<summary>Reproducing benchmarks &amp; repository layout</summary>

```sh
powerprofilesctl set performance

python3 tools/serve/decode_bench.py --config ~/Models/osmos/<pack>/osmos.json --prompts <dir> --streams 1,2,4,8
python3 tools/serve/throughput_bench.py --config ~/Models/osmos/<pack>/osmos.json --prompts <dir> --streams 1,2,4,8
python3 tools/serve/agent_bench.py --only osmos --config ~/Models/osmos/<pack>/osmos.json --prompts <dir>
python3 tools/serve/session_bench.py --fixture <fixture.json> --config ~/Models/osmos/<pack>/osmos.json --pack <pack> --plain
python3 tools/docs/make_charts.py      # regenerate docs/charts/*.png
```

| Path | Role |
| --- | --- |
| `include/osmos/` | Public C headers |
| `src/model/`, `src/mem/`, `src/run/` | GGUF, weights, paged KV pool, expert streaming cache, unified engine |
| `src/{ds4,q4x,ink2,hy4,lfm3,mc5,m5,mg,lsa}/` | Model family implementations |
| `src/{dflash,recur,vision,serve,text,cpu,npu}/` | Drafters, looped adapters, vision, slots, tokenizers, CPU/NPU lanes |
| `kernels/` | HIP/CUDA kernels |
| `tests/`, `tests/gpu/`, `tests/api/` | Host, GPU, and HTTP API test suites |
| `tools/`, `oracle/`, `docs/` | `osmos-api`, `osmos-serve`, installer, benchmarks, docs |

</details>

---

## Docs, credits & license

- **Docs:** [DESIGN.md](DESIGN.md) · [CHANGELOG.md](CHANGELOG.md) · [CONTRIBUTING.md](CONTRIBUTING.md)
- **Upstream libraries & models:** [libevt](https://github.com/mrsirg97-rgb/libevt), [Project Maya](https://github.com/mw00/project-maya), [llama.cpp](https://github.com/ggml-org/llama.cpp), [vLLM](https://github.com/vllm-project/vllm), [Talus](https://github.com/nsbradley88/talus-public), [STBLarge](https://github.com/joyzhang14-14/STBLarge), [stb_image](https://github.com/nothings/stb), [Meta](https://huggingface.co/meta-models), [DeepSeek](https://huggingface.co/deepseek-ai), [Mistral AI](https://huggingface.co/mistralai), [Qwen](https://huggingface.co/Qwen), [OpenBMB](https://huggingface.co/openbmb), [Thinking Machines](https://huggingface.co/thinkingmachines), [Liquid AI](https://huggingface.co/LiquidAI), [Tencent](https://huggingface.co/tencent) / [AngelSlim](https://huggingface.co/AngelSlim), [RadixArk](https://huggingface.co/RadixArk), [unsloth](https://huggingface.co/unsloth), [ISTA-DASLab](https://huggingface.co/ISTA-DASLab), [PG-19](https://huggingface.co/datasets/deepmind/pg19).
- **License:** MIT ([LICENSE](LICENSE)); third-party material keeps its own license.
