# libosmos

**Run big models on your own machine, fast, and get the same answer every time.**

libosmos is a local LLM engine written from scratch in C, HIP, and CUDA for **AMD Strix Halo (128 GB)** and **NVIDIA Blackwell / CUDA GPUs**. It's for curious people with one good machine who want to see how far it can go: from a 1.7B helper that fits almost anywhere to a 768B model streamed off your SSD, with up to 1M tokens of context.

It speaks the OpenAI and Anthropic Messages APIs, so the chat apps and coding agents you already use (including Claude Code) can point at it, several at a time if you like. There is no Python, rocBLAS, or cuBLAS in the serving path.

**Speed never changes the answer.** On the same machine with the same settings, you get exactly the same tokens whether you run one chat or sixteen agents, with speculative drafting on or off. We call that **0-ULP bit-exact**: not "close enough", but identical down to the last bit. You'll see the term a lot below.

New here? Follow the [quick start](#quick-start). Want the numbers first? Jump to [performance](#performance). Curious how it's built? Read [how it works](#how-it-works).

> ### This fork: what it adds to upstream libosmos
>
> [aiordanescu/libosmos](https://github.com/aiordanescu/libosmos) branch **`strix`** tracks upstream
> [mrsirg97-rgb/libosmos](https://github.com/mrsirg97-rgb/libosmos) `v0.38.2` (`54051554`).
> Our Strix Halo runs one model at a time on port 8081, since 2026-12-26 on this branch: while a PR of ours is open the live stack runs it from here, and upstream's release once all are merged. Muse-Glimmer-1.5-30B uses W4A8,
> DFlash-2, vision and the `--liberated` adapter. Qwen4-35B-A3B uses stock GSQ-RCO IQ3_XXS, inline MTP and vision.
> Both use one lane and 1M context. DeepSeek-V4.1-Flash-1214 uses `osmos-evo-1214-s`,
> DSpark, external MXFP8 Engram, the 20.8 KB `--liberated` adapter, `--q5k-dense` and `--int4-dense` at 128K.
> NemoChonk-Nano-95B uses upstream's `nemochonk-nano-liberated` pack with `--q8-dense`, inline MTP and vision, one lane and 1M context.
> Each feature lands upstream through its own PR; every feature merged into `strix` updates this table in the same push.
>
> | Feature | What it does | Measured (Strix Halo) | Upstream |
> |---|---|---|---|
> | Nano skips the expert weights whose input is 0 | 85% of the inputs of the experts' down projection are exactly 0; decode reads only the weights of the others. The same tokens | Drafted: code 68.8 to 76.4 tok/s, prose 53.0 to 58.5, a list 67.1 to 75.2; four conversations 107.2 to 124.7 | [#180](https://github.com/mrsirg97-rgb/libosmos/pull/180), in review |
> | Nemotron-Labs-Cascade-3-30B-A3B (experimental) | NVIDIA's Mamba-2, attention and MoE model (18.9 GB) in [its own engine process](tools/cascade3/README.md), started by `osmos-api`: chats, tools, sampling, one conversation at a time. Not one of our stacks | 279-token prompt: first token 0.55 s, then 53 tok/s; 131,084 tokens read in 423 s | [#155](https://github.com/mrsirg97-rgb/libosmos/pull/155), in review |
>
> Upstream now (were this fork's rows): NemoChonk Nano's faster decode (#172) in v0.37.2, which also takes it to the lossless and IQ1_M packs; `--liberated` for DeepSeek-1214 (#157) and Muse-Glimmer (#161), generalized to every family as a runtime adapter
> (#166, `--adapter`) in v0.37.0; a cancelled long read that goes on from its last kept state (#163) in v0.35.4; the start two chats share kept as its own saved conversation (#159, #160;
> opt-in there, `--slot-shared`, and on for our DeepSeek stack) in v0.35.2; Qwen4's DFlash2 drafter (#123) and a DFlash2 drafter beside a looped core
> (#124) in v0.29.1; IQ3_S and the `qwen4-35b-a3b-gsq-iq3xxs` pack (#119) in v0.28.1; Qwen's 2026-12-07 MTP head
> (#116) and osmos-api `served_name` / `ignore_fields` (#117) in v0.27.1; image input, the contract (#115) and the
> native encoder (#114) in v0.28.0. Our prompt-path gate/up/SwiGLU fusion (#125) was superseded by v0.29.0's
> `mm_group_swiglu` kernels.

---

## Quick start

### 1. Setup

**AMD Strix Halo (128 GB, Linux, ROCm / HIP 7.15+):**

Linux only lets the GPU use part of your memory by default. This raises the limit (the TTM cap) to about 113 GiB, so the big models fit. Run it, then reboot once:

```sh
echo 'options ttm pages_limit=29637704' | sudo tee /etc/modprobe.d/ttm.conf
```

> Avoid ROCm 7.2 / HIP 7.2 (triggers false `f16` range overflows). Keep the machine raised in open air; sustained runs on a warm desk can throttle the GPU to ~925 MHz instead of ~2.6 GHz.

Then clone the repo and let the doctor look your machine over. It checks ROCm, the memory limit, `O_DIRECT`, the power profile, and disk:

```sh
git clone --recursive https://github.com/mrsirg97-rgb/libosmos.git
cd libosmos
python3 tools/install/osmos_install.py --doctor
```

**NVIDIA Blackwell / CUDA (`sm_120`, CUDA 13.0 + Clang 20+):**

Pick a `<pack>` from the next step, then:

```sh
git clone --recursive https://github.com/mrsirg97-rgb/libosmos.git
cd libosmos
make -j12 cuda cuda-serve api
python3 tools/install/osmos_install.py <pack> --no-build
./bin/osmos-api --engine bin/cuda/osmos-serve --config ~/Models/osmos/<pack>
```

### 2. Install a model and start serving

A *pack* is a model plus the settings we measured to work well with it. Not sure which one to pick?

- **Just trying it out:** `osmos1.7b-q4` is a 1.3 GB download.
- **Strix Halo, 128 GB:** `nemochonk-nano --q8-dense`, a 95B model that fits entirely in memory.
- **One 32 GB GPU:** `muse-glimmer-1.5`, a dense 30B model with vision.

The installer compiles the engine, downloads the pack and checks its SHA-256, writes sensible defaults to `osmos.json`, and starts the server on `http://127.0.0.1:8091`:

```sh
# See all available packs, sizes, and variants
python3 tools/install/osmos_install.py --list

# Install and serve a small one first
python3 tools/install/osmos_install.py osmos1.7b-q4 --serve

# Then go bigger
python3 tools/install/osmos_install.py nemochonk-nano --q8-dense --serve
```

Here are the main packs, roughly smallest to largest (all of them support `--serve`, `--vision` where available, `--have <dir>` to reuse local GGUFs, and `--rig`):

| Pack | Model | Size | Context | Good for |
| --- | --- | ---: | ---: | --- |
| `osmos1.7b-q4` | osmos1.7b (Q4 + DFlash2) | 1.3 GB | 512K | Fast helper / testing |
| `minicpm5` | MiniCPM5-15B | 17 GB | 512K | Fast all-resident small MoE |
| `muse-glimmer-1.5` | Muse-Glimmer-1.5 30B (dense + DFlash2) | 17.6 GB | 1M | Dense 30B quality + vision |
| `inkling-2-mini` | Inkling-2-Mini 26B | 20 GB | 1M | All-resident 1M coding |
| `nemochonk-nano-liberated-q1` | NemoChonk-Nano 95B (`IQ1_M` + Q4 KV) | 31 GB | 1M | 95B on a single 32 GB GPU |
| `qwen4-35b-a3b-q4` | Qwen4-35B-A3B (Q4 + SSD Engram) | 65 GB | 1M | Fast multi-agent coding (`-gsq-iq3xxs`, `-fp8`, `osmos35b` also available) |
| `nemochonk-nano --q8-dense` | NemoChonk-Nano 95B (Mistral 5) | 61.6 GB | 1M | Best all-resident 95B on Strix Halo / 2×5090 |
| `hy4.1-flash` | Hy4.1-Flash 180B-A12B (lossless INT4 + DFly2.1 + SSD Engram) | 217 GB | 1M | Lossless 180B latent MoE on Strix Halo / 1–2×5090 |
| `osmos-evo-1214-s --q5k-dense` | DeepSeek-V4.1-1214 768B | 336 GB | 1M | Flagship 768B streamed from NVMe (also `ud-iq1_m-1214`, `osmos-evo-1214`, `ud-q2_k_xl-1214`) |

Run `python3 tools/install/osmos_install.py --list` for the full catalog (including `nemochonk-flash` 422B, `osmos-evo-inkling` 158 GB, `--dflash2`, `--recur`, and `--npu`). For a 100% lossless 502 GB DeepSeek-V4.1-1214 pack from upstream safetensors, see `tools/convert/ds4_lossless_gguf.py`.

### 3. Connect your client

That's it, you have a local model running. Point any OpenAI-compatible app at it (OpenCode, Cline, Roo Code, Aider, Continue, Open WebUI, [rig](https://github.com/mrsirg97-rgb/rig), or any OpenAI SDK):

- **Base URL:** `http://127.0.0.1:8091/v1`
- **API Key:** `local` *(not required on localhost)*
- **Model ID:** `osmos-<pack>` *(check `GET /v1/models`)*

```sh
curl http://127.0.0.1:8091/v1/models

curl http://127.0.0.1:8091/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"osmos-nemochonk-nano","messages":[{"role":"user","content":"Write a Python fibonacci function."}]}'
```

Restart or validate an installed pack anytime with `./bin/osmos-api --config ~/Models/osmos/<pack> [--check]`. For browser UIs, reverse proxies, or remote LAN access, pass `--allow-origin <origin>`, `--allow-host <host[:port]>`, and `--host 0.0.0.0 --api-key <secret>` (or `OSMOS_API_KEY`).

`osmos-api` also serves Anthropic-compatible **`POST /v1/messages`** (streaming SSE + non-streaming JSON, tool use, extended thinking, base64 vision) and **`POST /v1/messages/count_tokens`** (accepting `x-api-key` or `Authorization: Bearer`), so Claude Code and Anthropic SDK clients can point `ANTHROPIC_BASE_URL=http://127.0.0.1:8091` directly at `osmos-api`. Per-request hard thinking caps are supported via `reasoning_budget_tokens` (OpenAI) or `thinking.budget_tokens` (OpenAI & Anthropic).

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
| `--api-key <key>` | Require `Authorization: Bearer <key>` or `x-api-key: <key>` (also reads `OSMOS_API_KEY`) |
| `--allow-origin <origin>` | Allow CORS origin (repeatable up to 16) |
| `--allow-host <host[:port]>` | Allow additional `Host` header values while preserving DNS-rebinding protection (repeatable up to 16, e.g. behind a reverse proxy) |
| `--keepalive-ms <100..600000>` | SSE keep-alive interval in ms (default `15000`) |
| `--no-cache-prompt` | Disable in-lane and slot prompt prefix reuse (also `"cache_prompt": false` in `osmos.json` or per request) |
| `--check` | Validate config, GGUF, tokenizer, vision, and engine binary without loading weights |
| `--engine <path>` | Override path to `osmos-serve` binary |
| `--tokenize --model <gguf>` | Tokenize stdin to comma-separated token IDs |

Key `osmos.json` fields (relative paths resolve beside `osmos.json`):
- **Required:** `pack`, `model`, `max_context`
- **Serving:** `served_name`, `parallel` (`1..64`), `max_tokens`, `max_body_mb` (`1..128`), `ignore_fields`, `fill_orphans`, `preserve_thinking`, `reasoning_effort`, `temperature`, `top_p`, `top_k`, `min_p`
- **Memory & KV:** `budget_gib`, `drafted_budget_gib`, `fill_gib`, `kv_tokens`, `kv_gb`, `kv_q8`, `kv_q4`, `devices` (`"0,1"` / `"auto"`), `cpu_threads`, `cache_prompt`, `slots` (`keep`, `shared`, `dir`, `cap`, `gb`, `ram_gb`, `min`, `days`)
- **Add-ons:** `drafter` (`"inline"` or path), `drafter_feature` (`"mean"` \| `"hc_mixed"`), `draft_depth`, `engram`, `overlay`, `adapter` (`adapter_strength`, `adapter_rank`, `adapter_layers`), `picks`, `keep`, `lsa`, `rope_stages`, `int8`, `int4` (`true` or `"dense"`), `dense_quant` (`"q8"` \| `"q5k"`), `calib`, `no_guess`, `stream_ngram`, `npu`, `npu_share`, `recur` (`path`, `passes`, `cd`, `cd_ref`, `prompt_split`), `vision` (`mmproj` or `rows`, `tokens`, `max_images`, `max_bytes`, `max_pixels`, `fetch_urls`)

</details>

---

## How it works

Most of the speed comes from doing less work: reading less from memory, sharing each pass over the weights between streams, and never reading the same prompt twice if we can help it. The short version:

- **Pure C11, HIP, and CUDA:** Custom GPU kernels replace rocBLAS/hipBLASLt/cuBLAS on the hot path, and a strict memory ledger tracks every GPU allocation so the engine fails closed cleanly instead of OOMing.
- **0-ULP bit-exactness:** Fixed accumulation orders and overflow guards keep outputs bit-identical across batch sizes (`1–16` streams), plain vs speculative drafting, and single- vs multi-GPU execution.
- **Tiered NVMe/RAM/VRAM streaming:** Models larger than RAM (125–502 GB) keep their hottest MoE experts resident by activation frequency while cold experts and large Engram tables stream over `O_DIRECT` NVMe with priority preemption, speculative prefetch, and GPU lookahead, without cache state ever depending on SSD timing.
- **Batched speculative drafting & 1M paged KV:** All active lanes draft together (DSpark, DFlash2, inline MTP, DFly2 / DFly2.1) and share one dynamically paged KV pool running each model family's native long-context attention (sparse MLA, hybrid SWA + global NoPE, Gated DeltaProduct + Lightning Indexer, DeltaNet/SSM, D-LSA).
- **Two-process serving & prefix slots:** `osmos-api` (OpenAI & Anthropic HTTP/SSE frontend) drives `osmos-serve` (GPU worker) with shortest-remaining-first chunked prefill and RAM/NVMe conversation prefix slots so concurrent coding agents skip re-reading shared prompts.

For the full story, see [DESIGN.md](DESIGN.md).

---

## Going further

Once you're up and running, these three are worth a look:

- **Multi-agent slot sharing:** set `"parallel": 8` and `"slots": {"shared": true}` in `osmos.json` (or `--slot-shared` on `osmos-serve`). All streams share one paged KV pool, and once two agents or compacted chats share a system prompt + tool definitions, the engine checkpoints that prefix so later turns skip re-reading it from token 0.
- **Dynamic dense overlays & W4A4 (`--q8-dense`, `--q5k-dense`, `--int4`):** quantize eligible high-precision dense weights on GPU at load across any pack with zero extra weight downloads (sensitive state-boundary projections stay lossless). Optionally pair `--q5k-dense` with an on-device imatrix (`--calib`), or pass `--int4` / `--int4-dense` for faster W4A4 decode and up to 1.8× lower VRAM:
  ```sh
  # On-the-fly Q8_0 or Q5_KR dense quantization (works on any pack)
  python3 tools/install/osmos_install.py qwen4-35b-a3b-fp8 --q5k-dense --serve

  # Optional: calibrate a llama.cpp-compatible imatrix in seconds on GPU
  make -j16 calibrate-dense
  python3 tools/convert/calibrate_dense.py --model <first-shard.gguf> --out imatrix.gguf
  python3 tools/install/osmos_install.py qwen4-35b-a3b-fp8 --q5k-dense --calib imatrix.gguf --serve
  ```
- **Runtime liberation (`--liberated` / `--adapter`):** apply compact rank-`1..8` residual-direction adapters at runtime across all 8 model families without modifying or re-quantizing base shards (composes cleanly with `--q8-dense`, `--q5k-dense`, and `--int4`):
  ```sh
  # Use a pack's built-in liberated adapter (e.g. 20.8 KB on DeepSeek-1214, 27 KB on Muse-Glimmer)
  python3 tools/install/osmos_install.py osmos-evo-1214-s --q5k-dense --liberated --serve

  # Or extract a fresh adapter on-device for any model, or convert a LoRA GGUF
  python3 tools/convert/extract_adapter.py <first-shard.gguf> my-adapter.gguf --rank 4
  python3 tools/install/adapter_lora.py <lora.gguf> my-adapter.gguf --model <first-shard.gguf>
  ```
  Tune strength, active rank, or layer range live in `osmos.json` (`adapter`, `adapter_strength`, `adapter_rank`, `adapter_layers`).

---

## Performance

A few numbers to set expectations:

- **Strix Halo, one coding session:** the 95B `nemochonk-nano --q8-dense` writes about 75 tok/s, the 180B lossless `hy4.1-flash` about 44 tok/s, and the 768B `osmos-evo-1214-s --q5k-dense` about 39 tok/s while streaming from the SSD.
- **RTX 5090, eight streams at once:** `qwen4-35b-a3b-fp8 --int4` reaches about 1,125 tok/s on 1× 5090, and lossless 180B `hy4.1-flash` reaches 264 tok/s on 2× 5090.

Speeds with drafting depend on the text: code and structured output run faster than free-form prose. The charts show the overall picture, and the full tables are folded underneath.

All runs are hash-verified with **0 token diffs** across stream counts (`S=1..16`), plain vs drafted, and multi-GPU splits. Full per-release benchmark logs live in [CHANGELOG.md](CHANGELOG.md).

### AMD Strix Halo (128 GB)

Measured on one **Ryzen AI MAX+ 395 / Radeon 8060S** (`gfx1151`, 128 GB LPDDR5X, PCIe 4.0 NVMe, `performance` profile).

#### Multi-stream decode (`1` vs `4` vs `8` streams)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/charts/multi_stream_scaling-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="docs/charts/multi_stream_scaling-light.png">
  <img alt="Multi-Stream Decode Scaling: 1 vs 4 vs 8 Concurrent Streams" src="docs/charts/multi_stream_scaling-light.png">
</picture>

<details>
<summary>Multi-stream decode table (<code>decode_bench.py</code>, 2K prompt / 128 decode)</summary>

| Pack | Plain: `1 / 2 / 4 / 8` streams | Drafted: `1 / 2 / 4 / 8` streams |
| --- | ---: | ---: |
| `osmos1.7b-q4` | 161.8 / 302.9 / 560.0 / **750.7 tok/s** | 169.4 / 307.6 / 480.4 / **553.4 tok/s** |
| `minicpm5 --int4` | 90.9 / 138.8 / 210.1 / **301.4 tok/s** | 131.5 / 226.3 / 322.0 / **410.5 tok/s** |
| `qwen4-35b-a3b-gsq-iq3xxs` | 55.6 / 97.9 / 162.7 / **237.4 tok/s** | 145.5 / 174.9 / 272.8 / **355.3 tok/s** |
| `osmos35b` | 51.4 / 92.4 / 149.6 / **227.7 tok/s** | 100.2 / 166.5 / 246.0 / **328.9 tok/s** |
| `qwen4-35b-a3b-fp8 --int4` | 43.9 / 75.8 / 126.2 / **202.2 tok/s** | 87.1 / 136.9 / 226.1 / **324.3 tok/s** |
| `qwen4-35b-a3b-q4` | 48.3 / 80.1 / 128.7 / **193.0 tok/s** | 100.5 / 143.0 / 219.6 / **295.3 tok/s** |
| `qwen4-35b-a3b-fp8` *(v0.37.1)* | 30.9 / 52.6 / 84.2 / **129.3 tok/s** *(193.3 S=16)* | 74.0 / 119.2 / 182.5 / **272.9 tok/s** *(356.2 S=16)* |
| `muse-glimmer-1.5` *(30B dense, v0.37.1)* | 14.6 / 29.5 / 57.7 / **110.7 tok/s** *(206.8 S=16)* | 60.8 / 117.2 / 219.6 / **264.2 tok/s** *(306.5 S=16)* |
| `nemochonk-nano-liberated-q1 --q8-dense` *(v0.37.2)* | 39.0 / 68.5 / 113.4 / **153.6 tok/s** | 81.6 / 113.2 / 143.5 / **174.4 tok/s** |
| `nemochonk-nano-liberated-q1 --q5k-dense` | 43.5 / 73.0 / 118.8 / **135.2 tok/s** *(176.3 S=16)* | 53.8 / 113.7 / 131.3 / **156.0 tok/s** *(181.5 S=16)* |
| `nemochonk-nano --int4` | 35.5 / 57.5 / 91.0 / **132.5 tok/s** *(172.1 S=16)* | 54.9 / 85.9 / 115.5 / **154.0 tok/s** *(198.8 S=16)* |
| `nemochonk-nano --q8-dense` *(v0.37.2)* | 37.5 / 63.7 / 100.7 / **133.3 tok/s** | 66.9 / 96.5 / 125.2 / **154.0 tok/s** |
| `nemochonk-nano` *(lossless BF16, v0.38.0)* | 29.9 / 52.0 / 85.8 / **116.1 tok/s** | 57.6 / 83.1 / 115.0 / **151.4 tok/s** |
| `inkling-2-mini` | 29.2 / 42.2 / 58.7 / **82.0 tok/s** | 35.2 / 51.5 / 73.9 / **99.4 tok/s** |
| `osmos-evo-1214-s --q5k-dense` *(768B)* | 19.0 / 31.9 / 48.9 / **64.6 tok/s** | 30.3 / 42.8 / 53.6 / **70.3 tok/s** |
| `hy4.1-flash` *(180B lossless INT4\*, v0.38.0)* | 16.9 / 27.2 / 41.1 / **57.3 tok/s** | 38.9 / 51.5 / 62.9 / **67.7 tok/s** |
| `ud-iq1_m-1214` *(768B)* | 16.7 / 27.9 / 43.7 / **60.8 tok/s** | 27.6 / 39.2 / 48.8 / **65.1 tok/s** |
| `ud-q2_k_xl-1214` *(768B)* | 11.8 / 18.3 / 27.8 / **32.6 tok/s** | 16.0 / 23.5 / 30.9 / **31.2 tok/s** |
| `nemochonk-flash --q5k-dense` *(422B)* | 8.6 / 11.3 / **12.7 tok/s** *(S=1/2/4)* | 9.6 / 11.0 / **11.6 tok/s** *(S=1/2/4)* |

*\*`hy4.1-flash` measured on Hy4-tokenized 2K/128 prompts (`S=8` steady on `stride=768`; `63.6` clean on `stride=512`). Chat decode is 21–31 tok/s; coding session is 43.6 tok/s (up to 59.7 tok/s on structured output).*

</details>

#### Coding session, context depth & quality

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
<summary>Coding session, prefill depth (4K → 1M), and quality eval tables</summary>

| Pack | Session decode (drafted / plain) | Prefill (`4K / 128K / max`) | HumanEval-164 · GSM8K-100 | 1M / max needle recall |
| --- | ---: | ---: | ---: | ---: |
| `osmos1.7b-q4` | **301.8** / 152.7 tok/s | 8,624 / 6,080 / 5,239 @ 508K | 67.1% · 94.0% | 10/10 @ 503K |
| `qwen4-35b-a3b-q4` | **124.6** / 48.9 tok/s | 2,302 / 2,121 / 1,334 @ 1M | 93.9% · 99.0% | 10/10 · 1/1 @ 1M |
| `qwen4-35b-a3b-fp8 --int4` | **102.4** / 43.5 tok/s | 2,901 / 2,576 tok/s | 92.1% · 99.0% | — |
| `muse-glimmer-1.5` | **95.3** / 14.6 tok/s *(114.3 greedy)* | 662 / 480 / 351 @ 340K | 92.1% · 98.0% | 10/10 · 1/1 @ 258K |
| `inkling-2-mini` | **90.9** / 29.6 tok/s | 1,516 / 1,095 / 523 @ 512K | 92.1% · 96.0% | 10/10 · 1/1 @ 1M |
| `qwen4-35b-a3b-fp8` *(v0.38.0)* | **89.7** / 31.2 tok/s *(94.3 greedy)* | 2,410 / 2,239 / 1,379 @ 1M | 93.3% · 99.0% | — |
| `nemochonk-nano-liberated-q1 --q8-dense` *(v0.38.0)* | **82.5** / 40.4 tok/s | — | — | — |
| `minicpm5` | **76.3** / 65.6 tok/s | 4,440 / 974 / 533 @ 256K | 86.6% · 96.0% | 10/10 · 1/1 @ 128K |
| `nemochonk-nano --q8-dense` *(v0.38.0)* | **74.7** / 38.5 tok/s | 2,007 / 1,722 / 721 @ 1M | 95.1% · 98.0% | 10/10 @ 512K |
| `nemochonk-nano --int4` | **63.8** / 36.8 tok/s | 2,067 / 1,794 / 800 @ 1M | 95.1% · 99.0% | 10/10 · 1/1 @ 1M |
| `nemochonk-nano` *(lossless, v0.38.0)* | **62.3** / 30.6 tok/s | 1,921 / 1,664 / 710 @ 1M | 96.3% · 97.0% | 10/10 · 1/1 @ 1M |
| `hy4.1-flash` *(180B lossless INT4, v0.38.0)* | **43.6** / 17.4 tok/s | 512\* / 719 / 511 @ 1M | 84.1%† · 96.0%† | 10/10 · 1/1 @ 1M |
| `osmos-evo-1214-s --q5k-dense` | **39.2** / 19.7 tok/s | 183\* / 637 / 571 @ 256K | 95.1% · 98.0% | — |
| `ud-iq1_m-1214` | **39.1** / 17.5 tok/s | 172\* / 636 / 557 @ 256K | 97.0% · 97.0% | — |
| `ud-q2_k_xl-1214` | **26.9** / 13.6 tok/s *(32.1 Q5)* | 164\* / 454 / 425 @ 256K | — | — |
| `nemochonk-flash --q5k-dense` | **11.7** / 10.0 tok/s | — | — | — |

*\*4K includes cold SSD expert/Engram warmup (`hy4.1-flash` warm 4K is 858 tok/s and 128K is 786 tok/s in v0.38.1).*
*†`hy4.1-flash` (`P=8`, `effort=high`, `max_tokens=4096`): 138/140 (98.6%) HumanEval and 96/97 (99.0%) GSM8K on finished answers (24 and 3 items hit the 4,096-token thinking cap).*

</details>

### NVIDIA Blackwell (1× & 2× RTX 5090)

Measured on **1× & 2× RTX 5090** (`sm_120`, 32 GB GDDR7 each, CUDA 13.0 + Clang 20, Threadripper 7960X, 96 GB DDR5-6400, Samsung 990 PRO). Multi-GPU pipeline split and CPU expert offload (`--devices 0,1`, `--cpu-threads <N>`) produce bit-identical outputs to single-GPU runs.

#### Multi-stream decode (`1` vs `4` vs `8` streams)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/charts/blackwell_scaling-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="docs/charts/blackwell_scaling-light.png">
  <img alt="NVIDIA Blackwell (1x & 2x RTX 5090) Multi-Stream Decode Scaling" src="docs/charts/blackwell_scaling-light.png">
</picture>

<details>
<summary>Blackwell multi-stream decode table (<code>decode_bench.py</code>, 2K prompt / 128 decode)</summary>

| Pack · Config | GPUs | Plain: `1 / 2 / 4 / 8` streams | Drafted: `1 / 2 / 4 / 8` streams |
| --- | --- | ---: | ---: |
| `qwen4-35b-a3b-fp8 --int4` *(v0.37.1)* | 1×5090 | 145.7 / 278.9 / 486.8 / **889.6 tok/s** | 260.4 / 638.4 / 786.7 / **1,124.6 tok/s** |
| `osmos35b` *(v0.37.1)* | 1×5090 | 138.6 / 251.1 / 479.0 / **819.6 tok/s** | 228.9 / 496.5 / 740.3 / **1,032.0 tok/s** |
| `muse-glimmer-1.5` *(30B dense, v0.37.1)* | 1×5090 | 87.5 / 169.6 / 330.4 / **649.1 tok/s** | 208.4 / 307.4 / 505.1 / **685.2 tok/s** *(984.7 S=16)* |
| `nemochonk-nano-liberated-q1 --kv-q4` *(v0.37.1)* | 1×5090 | 178.7 / 294.5 / 451.7 / **526.1 tok/s** | **218.6** / 297.7 / 416.6 / 403.7 tok/s |
| `qwen4-35b-a3b-fp8` *(lossless, v0.37.1)* | 2×5090 | 120.7 / 205.0 / 356.2 / **585.1 tok/s** | 238.0 / 521.1 / 613.7 / **855.3 tok/s** |
| `nemochonk-nano-liberated --int4-dense` | 2×5090 | 160.2 / 325.9 / 475.2 / **694.9 tok/s** | 232.4 / 410.5 / 523.9 / **632.2 tok/s** |
| `nemochonk-nano-liberated --q8-dense` *(v0.37.1)* | 2×5090 | 160.9 / 269.9 / 456.3 / **607.3 tok/s** | 214.6 / 305.7 / 460.0 / **500.2 tok/s** |
| `nemochonk-nano-liberated` *(lossless, 24T)* | 2×5090 | 131.0 / 258.4 / 411.2 / **529.0 tok/s** | 175.5 / 296.8 / 410.4 / **534.8 tok/s** |
| `hy4.1-flash` *(180B lossless INT4†, v0.38.0)* | 2×5090 | 54.7 / — / 150.1 / **264.0 tok/s** | 56.5 / — / 144.3 / **222.9 tok/s** *(74.8 C99; 4,173 tok/s 8K prefill)* |
| `nemochonk-nano-liberated` *(lossless, 24T)* | 1×5090 | 98.3 / 137.5 / 172.0 / **188.7 tok/s** | **114.0** / 140.6 / 166.3 / 181.6 tok/s |
| `hy4.1-flash` *(180B lossless INT4†, v0.38.0)* | 1×5090 | 32.0 / — / **81.6 tok/s** *(S=1/4)* | 27.1 / — / **78.8 tok/s** *(S=1/4; 38.0 C99; 2,774 tok/s 4K prefill)* |
| `osmos-evo-1214-s --q5k-dense` *(768B, 24T)* | 2×5090 | 37.1 / 55.0 / **71.2 tok/s** *(S=1/2/4)* | 42.2 / 59.5 / **73.8 tok/s** *(S=1/2/4)* |
| `osmos-evo-1214-s --q5k-dense` *(768B, 24T)* | 1×5090 | 27.3 / 36.6 / **45.0 tok/s** *(S=1/2/4)* | 28.7 / 39.5 / **48.7 tok/s** *(S=1/2/4)* |
| `ud-q2_k_xl-1214 --q5k-dense` *(768B, 24T)* | 2×5090 | 21.7 / 32.3 / **42.3 tok/s** *(S=1/2/4)* | 26.3 / 34.1 / **44.2 tok/s** *(S=1/2/4)* |

*†`hy4.1-flash` Blackwell multi-stream measured via warm `osmos-api` C11 code decode with `--picks` (0-ULP bit-exact across 1×/2× GPU and plain/DFly2.1).*

</details>

#### Coding session replay & 4×8 concurrent agents

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/charts/blackwell_session-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="docs/charts/blackwell_session-light.png">
  <img alt="NVIDIA Blackwell (1x & 2x RTX 5090) Coding Session Replay Speed" src="docs/charts/blackwell_session-light.png">
</picture>

<details>
<summary>Blackwell coding session (<code>session_bench.py --fast</code>) &amp; 4×8 concurrent agents (<code>agent_bench.py</code>) table</summary>

| Pack · Config | GPUs | Session median (drafted / plain) | 4×8 Agents wall | 4×8 TTFT `p50 / p95` |
| --- | --- | ---: | ---: | ---: |
| `nemochonk-nano-liberated-q1 --kv-q4` | 1×5090 | **284.5** / 219.6 tok/s | **46.6 s** | 0.32 / 3.69 s |
| `nemochonk-nano-liberated --q8-dense` *(v0.37.1)* | 2×5090 | **272.9 tok/s** | **46.4 s** | 0.23 / 3.08 s |
| `osmos35b` | 1×5090 | **251.3** / 155.7 tok/s | **41.1 s** | 0.28 / 3.84 s |
| `qwen4-35b-a3b-fp8 --int4` *(v0.37.1)* | 1×5090 | **249.2** / 159.0 tok/s | **39.8 s** | 0.19 / 2.82 s |
| `qwen4-35b-a3b-fp8` *(lossless, v0.37.1)* | 2×5090 | **221.6 tok/s** | **41.5 s** | 0.24 / 2.92 s |
| `nemochonk-nano-liberated` *(lossless, 24T)* | 2×5090 | **210.1 tok/s** | **52.1 s** | 0.35 / 3.89 s |
| `muse-glimmer-1.5` *(30B dense, v0.37.1)* | 1×5090 | **193.4** / 89.6 tok/s *(7.8 s wall)* | **50.2 s** | 0.27 / 4.20 s |
| `nemochonk-nano-liberated` *(lossless, 24T)* | 1×5090 | **118.5 tok/s** | **129.4 s** | 1.36 / 12.99 s |
| `osmos-evo-1214-s --q5k-dense` *(768B, 24T)* | 2×5090 | **51.8 tok/s** | **276.4 s** | 3.31 / 25.55 s |
| `ud-q2_k_xl-1214 --q5k-dense` *(768B, 24T)* | 2×5090 | **30.4 tok/s** | **504.8 s** | 7.99 / 50.52 s |

</details>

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

libosmos stands on a lot of other people's work, from the labs that release open weights to the projects below. Thank you. Bug reports, benchmarks from your own machine, and pull requests are all welcome; start with [CONTRIBUTING.md](CONTRIBUTING.md).

- **Docs:** [DESIGN.md](DESIGN.md) · [CHANGELOG.md](CHANGELOG.md) · [CONTRIBUTING.md](CONTRIBUTING.md)
- **Upstream libraries & models:** [libevt](https://github.com/mrsirg97-rgb/libevt), [Project Maya](https://github.com/mw00/project-maya), [llama.cpp](https://github.com/ggml-org/llama.cpp), [vLLM](https://github.com/vllm-project/vllm), [Talus](https://github.com/nsbradley88/talus-public), [STBLarge](https://github.com/joyzhang14-14/STBLarge), [stb_image](https://github.com/nothings/stb), [Meta](https://huggingface.co/meta-models), [DeepSeek](https://huggingface.co/deepseek-ai), [Mistral AI](https://huggingface.co/mistralai), [Qwen](https://huggingface.co/Qwen), [OpenBMB](https://huggingface.co/openbmb), [Thinking Machines](https://huggingface.co/thinkingmachines), [Liquid AI](https://huggingface.co/LiquidAI), [Tencent](https://huggingface.co/tencent) / [AngelSlim](https://huggingface.co/AngelSlim), [RadixArk](https://huggingface.co/RadixArk), [unsloth](https://huggingface.co/unsloth), [ISTA-DASLab](https://huggingface.co/ISTA-DASLab), [PG-19](https://huggingface.co/datasets/deepmind/pg19).
- **License:** MIT ([LICENSE](LICENSE)); third-party material keeps its own license.
