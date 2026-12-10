# libosmos

**A unified-memory local AI inference engine, currently shipping for AMD Strix Halo.**

Run frontier-class models locally on a single 128 GB machine — from a **768B DeepSeek-V4.1-Flash** and **220B Hy4-flash** to **177B Qwen3.8**, **Qwen4-35B-A3B**, **Inkling-2**, **MiniCPM5-15B**, and **osmos1.7b** — at **256K–1M context**, even with multiple coding agents running at once.

C, HIP, and a little C++. **No Python at runtime.**

> ### This fork: what it adds to upstream libosmos
>
> [aiordanescu/libosmos](https://github.com/aiordanescu/libosmos) branch **`strix`** = upstream's v0.28.1 release
> ([mrsirg97-rgb/libosmos](https://github.com/mrsirg97-rgb/libosmos) tag `v0.28.1`, `5664b534`, PR #122) with our
> open pull requests merged. It is what our Strix Halo box serves its Qwen4-35B-A3B daily driver from (`osmos-api` on
> `:8081`: ISTA-DASLab's GSQ-RCO IQ3_XXS, Titus's alesha-v3 adapter at T = 3, inline MTP head, vision, 4 lanes). Each
> feature lands upstream through its own PR; every feature merged into `strix` updates this table in the same push.
>
> | Feature | What it does | Measured (Strix Halo) | Upstream |
> |---|---|---|---|
> | (none open) | `strix` is v0.28.1 as released: every feature this fork carried is upstream | | |
>
> Upstream now (were this fork's rows): IQ3_S and the `qwen4-35b-a3b-gsq-iq3xxs` pack (#119) in v0.28.1; Qwen's
> 2026-12-07 MTP head (#116) and osmos-api `served_name` / `ignore_fields` (#117) in v0.27.1; image input, the
> contract (#115) and the native encoder (#114), in v0.28.0.

### Why `libosmos`?

- **Built for big unified memory + NVMe:** dense layers and hot experts stay in GPU memory while cold experts stream straight from SSD over `O_DIRECT` without stalling active generation.
- **Run multiple coding agents at full 512K–1M context (`v0.22.0`):** every model family shares one **unified paged GPU KV cache** (`512`-token pages allocated on demand) instead of reserving `N × max_context` up front — keeping big models resident and ending multi-agent OOMs.
- **Bit-exact determinism everywhere:** the same prompt gives the **exact same output tokens, bit for bit** — across 1 to 8 concurrent streams, plain or speculatively drafted, at any memory budget, GPU or AVX-512 CPU lane.
- **Made for agent harnesses out of the box:** ships an OpenAI-compatible server (`osmos-api`) with native chat/tool-call parsing, automatic prefix reuse (in-place + RAM/SSD conversation slots), speculative drafters, built-in loop detection (`osmos.loop`), and Prometheus `/metrics`.
- **One-command setup:** an installer script compiles the engine, downloads SHA-256-verified model packs, writes optimal sampling/KV/drafter defaults, and starts serving.

---

## Quick start: zero to coding in 3 steps

### Step 1 — One-time Linux setup (Strix Halo 128 GB)

By default, Linux caps GPU-accessible memory (TTM) well below 128 GB. Unlock ~113 GiB for models once:

```sh
echo 'options ttm pages_limit=29637704' | sudo tee /etc/modprobe.d/ttm.conf
# Reboot once so the kernel applies the new limit
```

Clone the repo and run the built-in health check (checks ROCm, GPU memory limit, `O_DIRECT`, power profile, and disk):

```sh
git clone --recursive https://github.com/mrsirg97-rgb/libosmos.git
cd libosmos
python3 tools/install/osmos_install.py --doctor
```

> **Cooling tip:** keep your Strix Halo raised in open air. On a warm desk, sustained runs can thermal-throttle the GPU down to ~925 MHz (halving throughput); in open air it holds ~2.6 GHz.

### Step 2 — Pick a model and start serving

Every command below builds `libosmos`, downloads the pinned pack (SHA-256 verified), configures its measured defaults (KV format, speculative drafter, sampling), and launches `osmos-api` on `http://127.0.0.1:8091`:

| Want to… | Pick this pack | Size / Context | One-command install & serve |
| --- | --- | --- | --- |
| **Best overall coding agent** | `osmos-evo-inkling` (Inkling-2-Small) | 158 GB · 512K | `python3 tools/install/osmos_install.py osmos-evo-inkling --serve` |
| **Fastest big all-resident model** | `qwen38-ud-iq3_xxs` (Qwen3.8 177B) | 87 GB · 512K | `python3 tools/install/osmos_install.py qwen38-ud-iq3_xxs --serve` |
| **Lossless 1M-context daily driver (35B MoE)** | `qwen4-35b-a3b-fp8` (Qwen4-35B-A3B FP8) | 81 GB (41 GB BF16 Engram on SSD) · 1M | `python3 tools/install/osmos_install.py qwen4-35b-a3b-fp8 --serve` |
| **Fast 1M-context daily driver (35B MoE Q4)** | `qwen4-35b-a3b-q4` (Qwen4-35B-A3B Q4) | 65 GB (41 GB BF16 Engram on SSD) · 1M | `python3 tools/install/osmos_install.py qwen4-35b-a3b-q4 --serve` |
| **Fastest 35B MoE, 1M context (GSQ-RCO)** | `qwen4-35b-a3b-gsq-iq3xxs` (Qwen4-35B-A3B GSQ) | 56.5 GB (15.5 GB + 41 GB BF16 Engram on SSD) · 1M | `python3 tools/install/osmos_install.py qwen4-35b-a3b-gsq-iq3xxs --serve` |
| **Top 1M-context coding & math** | `hy4-flash` (Hy4-flash 220B) | 157 GB · 1M | `python3 tools/install/osmos_install.py hy4-flash --serve` |
| **Biggest brain (768B)** | `osmos-evo-1017` (DeepSeek-V4.1) | 350 GB · 1M | `python3 tools/install/osmos_install.py osmos-evo-1017 --serve` |
| **Snappy everyday / 8-agent beast** | `inkling-2-mini` (Inkling-2 26B) | 20 GB · 1M | `python3 tools/install/osmos_install.py inkling-2-mini --serve` |
| **Compact agentic MoE, 512K** | `minicpm5` (MiniCPM5-15B-A2.5B) | 17 GB · 512K | `python3 tools/install/osmos_install.py minicpm5 --serve` |
| **Ultra-fast tiny helper** | `osmos1.7b` (LFM3-1.7B) | 1.9 GB · 256K | `python3 tools/install/osmos_install.py osmos1.7b --serve` |

<details>
<summary>All 20 packs, overlays, and installer flags</summary>

| Pack | Files | Context | Pick it for |
| --- | --- | --- | --- |
| `osmos-evo-1017` | 147 GB (UD-IQ1_M + 34 GB delta + 23 GB patch) + 203 GB Engram | 1M | **default DeepSeek**: halfway from IQ1_M to IQ2_XXS quality, faster than either |
| `osmos-evo-1017-fast` | evo's files (nothing more to fetch) | 1M | evo **pruned at load** (`keep: 271` of 384, `v0.26.0`): wholly resident on 128 GB - prefill +10–20%, decode holds ~19 tok/s to 128K, 4×8 agents in 40% less wall time; agent-trace perplexity +1.4%, general knowledge weaker (wiki 3.37 vs 1.88) |
| `ud-iq1_s` / `ud-iq1_m` / `ud-iq2_xxs` | 122 / 140 / 165 GB + 203 GB Engram | 1M | stock unsloth DeepSeek quants (speed -> closest to BF16) |
| `qwen38-ud-iq3_xxs` | 84 GB + 3 GB MTP head | 512K | Qwen3.8, 100% resident in GPU memory (`qwen38-ud-q4_k_xl`: 111 GB, SSD n-gram) |
| `qwen4-35b-a3b-fp8` | 39.8 GB (lossless `FP8_128` + verbatim BF16, inline MTP) + 41.0 GB BF16 Engram (SSD-streamed) | 1M | **lossless-weights Qwen4** (`rig`: `qwen4`): the official FP8 checkpoint's weights bit-for-bit + BF16 Engram, Wiki10K PPL 6.3784, 57.8 GiB resident @ 1M (51 GiB free); `--liberated` (`kl2` 1.61 GiB overlay) & `--vision` |
| `qwen4-35b-a3b-q4` | 23.7 GB (`UD-Q4_K_M`, inline MTP) + 41.0 GB BF16 Engram (SSD-streamed) | 1M | fast Qwen4 (`rig`: `qwen4-s`; alias: `qwen4-35b-a3b`): 99–288 tok/s drafted, 39.1 GiB resident @ 1M; `--vision` |
| `qwen4-35b-a3b-gsq-iq3xxs` | 15.5 GB (`GSQ-RCO-IQ3_XXS`: `IQ3_S`/`IQ2_*`/`IQ1_M` mix, inline MTP) + 41.0 GB BF16 Engram (SSD-streamed) | 1M | **fastest 35B MoE** (`rig`: `qwen4-gsq`, `v0.28.1`): ISTA-DASLab GSQ-RCO quant (~3.25 bpw), 140–357 tok/s drafted, 31.6 GiB resident @ 1M (77 GiB free); `--vision` |
| `osmos-evo-inkling` | 158 GB (UD-IQ1_S + 55.5 GB delta) + 1.3 GB drafter | 512K | Inkling-2-Small (IQ2_S/IQ3_XXS down, Q5_K attn/head, Q8 KV) |
| `hy4-flash` | 92 GB (~79 GiB resident) + 63 GB Engram + 1.7 GB DFly2 | 1M | Tencent Hy4-flash 220B (~11B active), AngelSlim Q3_K |
| `osmos-evo-hy4` | 156 GB (AngelSlim Q3_K + 83.9 GB delta) + 1.7 GB DFly2 | 1M | Hy4-flash closer to its release (KL -24%) and faster plain: Q6_K dense/head, IQ4_XS experts |
| `inkling-2-mini` | 19.6 GB (all resident) + 0.4 GB drafter | 1M | Inkling-2-Mini as released: fast prompts, 1M context, huge headroom |
| `inkling-2-mini-liberated` | 19.6 GB (all resident) + 0.4 GB drafter | 1M | liberated Inkling-2-Mini (`s3bo2a10`), native NVFP4 / MXFP8 weights, 1M context |
| `inkling-2-mini-liberated-s` | 12.15 GB (14.1 GiB resident) + 0.4 GB drafter | 1M | liberated Inkling-2-Mini (`s3bo2a10`) `Q2_0-hybrid`: faster & leaner |
| `minicpm5` | 16.0 GB (Q8\_0, all resident) + 0.86 GB DSpark | 512K | OpenBMB MiniCPM5-15B-A2.5B (`Q8_0` + DSpark): a fast multi-stream agent model |
| `osmos1.7b` | 1.85 GB + 0.8 MB LSA maps | 256K | small fast agent model (LFM3-1.7B, sparse long context) |
| `gsq-rco-coder` | 72.1 GB (192 experts, all resident) + 203 GB MXFP8 Engram (shared) + DSpark | 1M | ISTA-DASLab DeepSeek-V4.1-Flash-1017 GSQ-RCO Coder (`v0.28.1`, shares every DeepSeek pack's MXFP8 Engram, `rig` effort `low`) |
| `gsq-rco-coder-uncensored` | 72.1 GB (192 experts, all resident) + 203 GB MXFP8 Engram (shared) + DSpark | 1M | Abiray Uncensored DeepSeek-V4.1-Flash-1017 GSQ-RCO Coder (`v0.28.1`, shares MXFP8 Engram, `rig` effort `low`) |

Useful installer flags:
- `--have <dir>`: reuse local GGUFs you already downloaded (matched by SHA-256).
- `--abliterated` / `--liberated`: overlay liberation or abliteration weights without modifying stock shards (Qwen4-35B-A3B-FP8 `kl2` 1.61 GiB BF16 overlay; DeepSeek & Qwen3.8 huihui-ai overlays).
- `--npu`: enable optional XDNA 2 NPU prompt acceleration beside the GPU (`osmos-evo-1017`, `qwen38-ud-iq3_xxs`, `osmos1.7b`, `gsq-rco-coder`, `gsq-rco-coder-uncensored`).
- `--recur [<ckpt>] [--recur-passes T] [--recur-prompt-split]`: install and wire a recurrent-depth ("looped") adapter (`v0.27.0`: DeepSeek-V4.1 R5-A, Qwen4-35B-A3B `titus`/`xupremix`/`loop4hc`, Qwen3.8 `titus`/`alesha`) alongside compatible drafters (DSpark / MTP).
- `--vision`: install and wire the pack's pinned BF16 vision projector (`v0.28.0–0.28.1`: all Qwen4-35B-A3B packs — FP8, Q4, GSQ-RCO — and Qwen3.8-Flash-Next) for native GPU multimodal `image_url` input.
- `--rig`: register the pack in [rig](https://github.com/mrsirg97-rgb/rig) under `~/.local/share/osmos/<version>` (manage upgrades with `--upgrade`, `--rollback`, `--versions`, `--prune`).

</details>

### Step 3 — Plug into your favorite harness

`osmos-api` exposes a standard OpenAI-compatible API on **`http://127.0.0.1:8091/v1`** (`/v1/chat/completions`, `/v1/models`, `/health`, `/metrics`).

- **Base URL:** `http://127.0.0.1:8091/v1`
- **API Key:** `local` *(any non-empty string — no auth needed on localhost)*
- **Model ID:** `osmos-<pack>` *(e.g. `osmos-inkling-2-mini`, `osmos-qwen38-ud-iq3_xxs`, `osmos-osmos-evo-inkling` — or query `GET /v1/models`)*
- **What's served:** `GET /v1/models` reports the weights' `quantization` as stored (every tensor type by weight count, e.g. `IQ2_XXS+IQ1_S+Q2_K+…`) and `osmos.{pack, bpw, file_type, engram}` (bits a weight, the GGUF's own `general.file_type`, and the Engram / n-gram table's own types where a pack has one) — known before the model loads

Works straight out of the box with **OpenCode**, **Cline**, **Roo Code**, **Aider**, **Continue**, **Open WebUI**, **[rig](https://github.com/mrsirg97-rgb/rig)**, or any OpenAI SDK:

```sh
# Quick sanity check (replace model with whatever GET /v1/models returns)
curl http://127.0.0.1:8091/v1/models

curl http://127.0.0.1:8091/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"osmos-inkling-2-mini","messages":[{"role":"user","content":"Write a Python fibonacci function."}]}'
```

**Everyday tuning tips:**
- **Browser UIs (Open WebUI, etc.):** localhost is locked down against arbitrary web pages by default; pass `--allow-origin http://localhost:3000` when starting `osmos-api`.
- **Multiple agents at once:** set `"parallel": 4` (or `8`) in your pack's `osmos.json`. In `v0.22.0`, all lanes share one dynamic GPU KV pool (sized to `max_context` by default). To expand or cap the shared pool explicitly, pass `--kv-tokens 1m` or set `"kv_tokens"` / `"kv_gb"` in `osmos.json` (and `--ctx 512k` / `1m` to change context length).
- **Replacing another server behind existing clients:** `"served_name": "Qwen4-35B-A3B"` in `osmos.json` makes `GET /v1/models` list (and replies name) the id clients already use instead of `osmos-<pack>`. osmos-api refuses a request field it does not know (a misspelt `max_token` would otherwise run unbounded); a gateway or client that always sends its own (LiteLLM's `max_thinking_tokens`, OpenAI SDKs' `prompt_cache_key`) can be named in `"ignore_fields": ["max_thinking_tokens", "prompt_cache_key"]` to be dropped unread, or `["*"]` for every unknown field. Fields osmos-api knows keep their meaning and refusals (`stop`, `n`, penalties, a forced tool call).
- **Restarting a previously installed pack later:**
  ```sh
  ./bin/osmos-api --config ~/Models/osmos/inkling-2-mini/osmos.json --port 8091
  ```

---

## Benchmarks (`osmos 0.28.1`)

Measured on one **AMD Strix Halo** (Ryzen AI MAX+ 395, Radeon 8060S / `gfx1151`, 128 GB LPDDR5X, 2 TB PCIe 4.0 NVMe, `performance` profile; `qwen4-35b-a3b-gsq-iq3xxs`, `qwen4-35b-a3b-q4`, `qwen38-ud-iq3_xxs`, and `gsq-rco-coder` measured on `v0.28.1` with fused `L=16` `q8_experts` + vectorized IQ2/IQ3 sign/decode kernels and verified **0 hash diffs** against `v0.28.0` / PR #119; native GPU vision encoder measured on `v0.28.0`; lossless `qwen4-35b-a3b-fp8` on `v0.27.1` and verified unchanged with `--liberated` & `--vision` on `v0.28.1`; `osmos-evo-1017-fast` on `v0.26.0`, `minicpm5` on `v0.25.2`, prior packs on `v0.22.0`–`v0.25.0`; release version tagged inline per row). Every multi-stream and single-stream benchmark hashes every output token: **0 hash diffs** across 1–8 streams, drafted vs plain, and `v0.28.1` vs `v0.28.0` across every affected pack (`osmos-evo-1017` also verified 8/8 exact against `v0.18.0`'s `session-180` baseline; Qwen's `v0.26.1` 4-wave QSA attention shifted layer-3 output by `2.68e-5` rel L2 with lower/matched WikiText-2 PPL, and `minicpm5` moved dense decode projections onto f16 WMMA `mm` in `v0.25.2` to match prefill).

### 1. Unified Paged KV Cache (`v0.22.0`): Multi-Agent Speedup at Full 512K–1M Context

Previously, running `N` agents at 512K–1M reserved `N × max_context` of GPU KV memory up front — either OOMing completely or starving the GPU expert cache into heavy SSD streaming. Sharing one paged pool (`512`-token pages) keeps huge models resident and unlocks 4–8 concurrent agents at full context:

| Pack @ Shipped Full Context | `v0.21.2` (static per-lane KV) | `v0.22.0` (unified paged KV) | Impact |
| --- | --- | --- | --- |
| **`qwen38-ud-iq3_xxs`** @ 512K, `P=4` | 30.9 GiB KV (forced SSD stream) · 53.4 tok/s · 33.4 s wall | **7.7 GiB KV (100% resident)** · **84.1 tok/s** · **12.5 s wall** | **+57.5% decode · 2.67× faster agents** |
| **`osmos-evo-inkling`** @ 512K `q8/q8`, `P=4` | 42.0 GiB KV · 10.3 tok/s · 145.2 s wall | **10.5 GiB KV (+31.5 GiB experts)** · **27.3 tok/s** · **69.8 s wall** | **2.65× decode · 2.08× faster agents** |
| **`inkling-2-mini`** @ 1M `q8/q8`, `S=8` | ~168 GiB KV (**OOM**) | **~21 GiB shared pool** · **97.9 tok/s drafted** (`81.9` plain) | **Unlocked (0 diffs vs `0.21.0`)** |
| **`hy4-flash`** @ 1M, `P=4` / `S=8` | ~47 / ~94 GiB KV (**OOM**) | **10.9 GiB shared pool** · **44.2 / 52.1 tok/s** · **21.3 s** `P=4` | **Unlocked (12.8 GiB free RAM)** |
| **`osmos-evo-inkling`** @ 512K `q8/q8`, `S=8` | ~84 GiB KV (**OOM**) | **10.5 GiB shared pool** · **23.2 plain / 19.9 drafted tok/s** | **Unlocked (`S=4` peaks at 26.9)** |
| **`osmos1.7b`** @ 256K, `S=8` (`throughput_bench`) | 47.5 s @ 32K (361.3 tok/s) | **45.3 s @ full 256K (363.9 tok/s, 6.6 GiB GPU)** | **8× longer context, faster wall** |

### 2. Prompt Processing & Decode Speed Across Context Depth (`4K → 1M`)

Single-stream prompt prefill (`0 → D`) and plain decode throughput across context depths on `v0.22.0`–`v0.28.1` (each row's version; shipped KV format and auto-sized budgets; sparse/hybrid architectures — LSA, DeltaNet+QSA, sparse MLA — stay nearly flat through 128K–1M):

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/charts/depth_scaling-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="docs/charts/depth_scaling-light.png">
  <img alt="Context-Depth Scaling: Prompt Processing and Plain Decode Speed from 4K to 1M" src="docs/charts/depth_scaling-light.png">
</picture>

<details>
<summary>Full context-depth sweep table (4K / 16K / 32K / 64K / 128K + 256K–1M endpoints)</summary>

#### Full-prompt prefill throughput (`0 → D`, tok/s)

| Pack | 4K | 16K | 32K | 64K | 128K | 250K–1M measured endpoint |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `osmos1.7b` (256K, LSA) | **6,962** | **4,719** | **4,427** | **4,269** | **4,139** | **3,984** @ 250K (`v0.22.0`) |
| `minicpm5` (512K, dense) | **4,168** | **3,263** | **2,480** | **1,653** | **979** | **535** @ 256K (`v0.25.2`) |
| `qwen4-35b-a3b-q4` (1M, DeltaNet+QSA) | **2,019** | **1,994** | **1,974** | **1,935** | **1,860** | **1,702** @ 256K (`v0.28.1`) |
| `qwen4-35b-a3b-fp8` (1M, lossless FP8) | **1,962** | **1,956** | **1,938** | **1,901** | **1,826** | **1,688** @ 256K (`v0.26.1`) |
| `qwen4-35b-a3b-gsq-iq3xxs` (1M, GSQ-RCO) | **1,921** | **1,904** | **1,876** | **1,846** | **1,778** | **1,642** @ 256K (`v0.28.1`) |
| `inkling-2-mini` (1M, `q8`) | **1,390** | **1,351** | **1,299** | **1,203** | **1,034** | **776** @ 256K · **523** @ 512K |
| `qwen38-ud-iq3_xxs` (512K) | **1,153** | **1,145** | **1,140** | **1,133** | **1,091** | **639** @ 508K (32K–128K `v0.28.1`; 4K–16K `v0.26.1`; 508K `v0.22.0`) |
| `gsq-rco-coder` (1M, 192 exp, all resident) | 256\* | **542** | **666** | **721** | **677** | — (`v0.28.1`) |
| `hy4-flash` (1M, sparse MLA) | 411\* | **518** | **538** | **545** | **538** | **407** @ 1,014K |
| `osmos-evo-1017` (1M, 768B) | 166\* | **372** | **468** | **536** | **539** | **285** @ 1,013K |
| `osmos-evo-inkling` (512K, `q8`) | **352** | **353** | **337** | **312** | **288** | **236** @ 256K |

`qwen4-35b-a3b-gsq-iq3xxs`, `qwen4-35b-a3b-q4`, `gsq-rco-coder` (`v0.28.1`), `qwen4-35b-a3b-fp8`, `qwen38-ud-iq3_xxs` (`v0.26.1`–`v0.28.1`), and `minicpm5` (`v0.25.2`): one `osmos-serve --no-slots` per depth at the pack's shipped settings, the first D tokens of one non-repeating text (`0 → D` timed), then 256 plain tokens. In `v0.26.1`, the blocked QSA indexer + run-length radix select + 4-wave D-split QSA attention lift prefill by **+10.2–26.9%** on `qwen4-35b-a3b-q4`, **+9.7–25.9%** on lossless `qwen4-35b-a3b-fp8`, and **+22.8–35.3%** on `qwen38-ud-iq3_xxs`; in `v0.28.1`, vectorized `IQ2`/`IQ3` `grid_h_abs` + `decode_hn` further lift `qwen38-ud-iq3_xxs` `32K–128K` prefill by **+0.9–5.7%** and carry `qwen4-35b-a3b-gsq-iq3xxs` at **1,921 → 1,642 tok/s** through 256K.

\*Cold-start 4K includes initial SSD Engram/expert warmup; steady-state marginal prefill across 16K–64K runs at **629–634 tok/s** on `osmos-evo-1017`, **552–567 tok/s** on `hy4-flash`, and **721 tok/s** at 64K on all-resident `gsq-rco-coder`.

#### Single-stream plain decode throughput across depth (`v0.22.0`–`v0.28.1`, tok/s)

| Pack | KV / Attention | 4K | 16K | 32K | 64K | 128K | 250K–256K | 4K → 128K |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `osmos1.7b` | Q4\_0 + LSA | **97.9** | **90.5** | **89.9** | **89.0** | **86.0** | **83.1** | −12.1% |
| `minicpm5` (`0.25.2`) | Dense gated GQA (Q8) | **65.3** | **60.9** | **56.3** | **47.6** | **37.1** | **25.9** | −43.2% |
| `qwen4-35b-a3b-gsq-iq3xxs` (`0.28.1`) | DeltaNet + QSA (Q8) | **54.9** | **52.8** | **52.6** | **50.0** | **47.4** | **42.6** | **−13.5%** |
| `qwen4-35b-a3b-q4` (`0.28.1`) | DeltaNet + QSA (Q8) | **47.1** | **45.8** | **45.3** | **43.9** | **41.8** | **37.8** | **−11.3%** |
| `qwen38-ud-iq3_xxs` (`0.26.1`–`0.28.1`) | DeltaNet + QSA (Q8) | **30.9** | **30.3** | **30.0** | **29.2** | **27.6** | — | **−10.8%** |
| `qwen4-35b-a3b-fp8` (`0.26.1`) | DeltaNet + QSA (Q8) | **29.7** | **29.3** | **28.9** | **28.3** | **27.6** | **26.0** | **−7.0%** |
| `inkling-2-mini` | Dense hybrid (Q8) | **28.8** | **27.6** | **26.3** | **23.7** | **19.9** | — | −30.8% |
| `osmos-evo-inkling` | Dense hybrid (Q8) | **22.6** | **22.1** | **21.2** | **19.7** | **17.2** | — | −23.9% |
| `gsq-rco-coder` (`0.28.1`) | FP8/FP4 sparse MLA | **21.2** | **20.9** | **20.7** | **20.5** | **20.4** | — | **−3.9%** |
| `osmos-evo-1017` | FP8/FP4 sparse MLA | **20.3** | **20.0** | **19.8** | **19.7** | **19.5** | — | **−3.6%** |
| `hy4-flash` | Q8 sparse MLA | **17.8** | **17.7** | **17.6** | **17.5** | **17.2** | — | **−3.4%** |

</details>

### 3. Multi-Stream Throughput Scaling (`1` vs `4` vs `8` Concurrent Streams)

Aggregate post-prefill decode throughput (`tools/serve/decode_bench.py`, 2K prompt / 128 decode, bit-exact across every stream count and mode):

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/charts/multi_stream_scaling-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="docs/charts/multi_stream_scaling-light.png">
  <img alt="Multi-Stream Decode Scaling: 1 vs 4 vs 8 Concurrent Streams" src="docs/charts/multi_stream_scaling-light.png">
</picture>

<details>
<summary>Full pure-decode, multi-conversation throughput, and 4×8 concurrent coding agent tables</summary>

#### Pure decode scaling (`tools/serve/decode_bench.py`)

| Pack | Context | Plain: 1 / 2 / 4 / 8 streams | Drafted: 1 / 2 / 4 / 8 streams |
| --- | ---: | ---: | ---: |
| `osmos1.7b` (no drafter) | 32K | 101.0 / 196.1 / 360.8 / **544.6 tok/s (5.39×)** | — |
| `qwen4-35b-a3b-gsq-iq3xxs` (`0.28.1`) | 32K | 54.4 / 96.8 / 163.5 / **240.2 tok/s (4.42×)** | 140.3 / 174.0 / 269.2 / **356.9 tok/s (2.54×)** |
| `qwen4-35b-a3b-q4` (`0.28.1`) | 32K | 47.4 / 81.4 / 131.2 / **197.2 tok/s (4.16×)** | 98.7 / 144.6 / 218.7 / **288.1 tok/s (2.92×)** |
| `minicpm5` (`0.25.2`) | 32K | 66.0 / 99.7 / 145.3 / **196.2 tok/s (2.97×)** | 99.4 / 130.3 / 197.2 / **254.6 tok/s (2.56×)** |
| `qwen4-35b-a3b-fp8` (`0.27.1`) | 32K | 29.4 / 51.7 / 85.3 / **132.0 tok/s (4.48×)** | 62.0 / 96.6 / 151.3 / **199.4 tok/s (3.21×)** |
| `qwen38-ud-iq3_xxs` (`0.28.1`) | 32K (512K S=4) | 28.7 / 52.1 / 67.1 (78.9) / **100.7 tok/s (3.51×)** | 40.4 / 74.0 / 90.6 (**103.3**) / **123.9 tok/s (3.07×)** |
| `inkling-2-mini` (`0.22.0`) | **1M** | 28.9 / — / 58.1 / **81.9 tok/s (2.84×)** | 35.5 / — / 73.1 / **97.9 tok/s (2.76×)** |
| `inkling-2-mini-liberated` | 32K | 29.2 / 42.3 / 65.2 / **86.2 tok/s (2.95×)** | 34.4 / 50.0 / 79.6 / **103.3 tok/s (3.00×)** |
| `inkling-2-mini-liberated-s` | 32K | 35.5 / 41.4 / 64.2 / **84.7 tok/s (2.38×)** | 42.1 / 48.9 / 74.9 / **99.2 tok/s (2.36×)** |
| `gsq-rco-coder` (`0.28.1`) | 32K | 19.6 / 35.1 / 52.5 / **70.3 tok/s (3.59×)** | 31.1 / 48.2 / 61.5 / **73.1 tok/s (2.35×)** |
| `osmos-evo-1017` | 32K | 17.1 / 28.9 / 38.7 / **60.6 tok/s (3.54×)** | 26.5 / 39.9 / 50.6 / **63.5 tok/s (2.40×)** |
| `hy4-flash` (`0.22.0`) | **1M** | 13.8 / 18.3 / 36.5 / **48.0 tok/s** (32K) | 18.4 / — / 44.2 / **52.1 tok/s (2.83×)** |
| `osmos-evo-inkling` (`0.22.0`) | **512K q8/q8** | 13.2 / 20.3 / **26.9** / 23.2 tok/s | 14.7 / 22.6 / **26.9** / 19.9 tok/s |

#### 4 concurrent coding agents × 8 turns (`tools/serve/agent_bench.py`, 98,757 prompt tokens, 32/32 turns answered, 28/28 in-place)

| Metric | `osmos1.7b` | `qwen4-35b-a3b-gsq-iq3xxs` (`0.28.1`) | `qwen4-35b-a3b-q4` (`0.28.1`) | `minicpm5` (`0.25.2`) | `qwen4-35b-a3b-fp8` (`0.27.1`) | `inkling-2-mini` (`0.22.0`) | `qwen38-ud-iq3_xxs` (`0.28.1`) | `gsq-rco-coder` (`0.28.1`) | `hy4-flash` | `osmos-evo-1017` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Wall time (all 32 turns) | **75.5 s** | **100.2 s** | **101.1 s** | **101.7 s** | **114.4 s** | **151.2 s** | **184.3 s** | **299.4 s** | **359.0 s** | **453.7 s** |
| First token, p50 / p95 | **0.82 / 5.63 s** | **1.01 / 12.27 s** | **0.85 / 12.28 s** | **0.67 / 10.44 s** | **0.88 / 11.27 s** | **1.73 / 18.74 s** | **1.79 / 21.43 s** | **4.09 / 39.78 s** | **3.91 / 54.08 s** | **7.85 / 53.33 s** |
| Turn done, p50 / p95 | **6.03 / 10.66 s** | **7.53 / 20.20 s** | **8.40 / 19.67 s** | **7.88 / 20.81 s** | **9.97 / 21.35 s** | **12.37 / 34.09 s** | **14.30 / 35.74 s** | **29.85 / 65.98 s** | **35.55 / 83.83 s** | **50.10 / 84.03 s** |

#### Multi-conversation throughput with SSD slot swaps (`tools/serve/throughput_bench.py`)

| Pack | Drafted clean decode: 1 / 2 / 4 / 8 streams | Plain clean decode: 1 / 2 / 4 / 8 streams | S=8 wall |
| --- | ---: | ---: | ---: |
| `osmos1.7b` (`0.22.0`, 256K) | — | 96.5 / 172.1 / 277.6 / **363.9 tok/s** | **45.3 s** |
| `qwen4-35b-a3b-gsq-iq3xxs` (`0.28.1`) | **152.6** / 169.3 / 187.2 / **207.7 tok/s** | 55.4 / 86.2 / 124.7 / **145.6 tok/s** | **91.6 s** |
| `minicpm5` (`0.25.2`) | **119.0** / 128.6 / 152.8 / **186.8 tok/s** | 65.5 / 90.5 / 110.9 / **137.9 tok/s** | **91.5 s** |
| `qwen4-35b-a3b-q4` (`0.28.1`) | **153.4** / 167.2 / 176.5 / **185.4 tok/s** | 48.1 / 73.9 / 104.9 / **127.7 tok/s** | **95.8 s** |
| `qwen4-35b-a3b-fp8` (`0.27.1`) | **103.3** / 111.5 / 136.8 / **155.1 tok/s** | 29.5 / 48.4 / 73.6 / **93.9 tok/s** | **106.7 s** |
| `qwen38-ud-iq3_xxs` (`0.28.1`) | **68.9** / 76.1 / 76.6 / **82.5 tok/s** | 30.9 / 40.7 / 47.3 / **64.6 tok/s** | **164.0 s** |
| `inkling-2-mini` | 37.6 / 39.4 / 52.5 / **57.4 tok/s** | 28.9 / 32.4 / 43.8 / **52.4 tok/s** | **166.4 s** |
| `gsq-rco-coder` (`0.28.1`) | **45.1** / 48.6 / 45.7 / **49.0 tok/s** | 21.4 / 29.2 / 36.1 / **44.6 tok/s** | **338.4 s** |
| `osmos-evo-1017` | 32.6 / **37.4** / 34.2 / 33.4 tok/s | 17.8 / 24.2 / 30.1 / **34.6 tok/s** | 519.8 s |
| `hy4-flash` | 29.4 / 31.4 / 32.8 / **35.4 tok/s** | 17.9 / 20.2 / 21.9 / **29.7 tok/s** | **329.1 s** |
| `osmos-evo-inkling` (1/2/4) | **22.5** / 22.3 / 18.6 tok/s | **17.6** / 17.2 / 17.0 tok/s | 318.3 s (S=4) |

</details>

### 4. Real-World Coding Session Speed (Single Stream)

Replaying a real multi-turn coding session step-by-step through `osmos-api` (`tools/serve/session_bench.py --fast`, shipped defaults, speculative drafting enabled where available — 13/13 replays, 104/104 steps bit-exact, 0 loops):

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/charts/session_speed-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="docs/charts/session_speed-light.png">
  <img alt="Single-Stream Coding Session Decode Speed" src="docs/charts/session_speed-light.png">
</picture>

<details>
<summary>Detailed single-stream session replay table (prefill, drafted vs plain decode, wall time, GPU memory)</summary>

| Pack | Shipped mode | Median decode (drafted / plain) | Wall (`--fast`) | GPU Memory (flat) | Baseline check |
| --- | --- | ---: | ---: | ---: | --- |
| `qwen4-35b-a3b-gsq-iq3xxs` (`0.28.1`) | T=1.0, 1M, streamed BF16 Engram, inline MTP | **132.9** / 55.0 plain (`148.8` greedy) tok/s | **14.0 s** (`11.4 s` greedy) | 25.8 GiB | 8/8 `drafted == plain` |
| `qwen4-35b-a3b-q4` (`0.28.1`) | T=1.0, 1M, streamed BF16 Engram, inline MTP | **124.0** / 47.8 plain (`129.3` greedy) tok/s | **12.6 s** (`12.1 s` greedy) | 25.9 GiB | 8/8 `drafted == plain` |
| `osmos1.7b` | T=0.1, top\_k=50 | **91.9** tok/s (`92.5` greedy) | **10.5 s** | 6.3 GiB | 8/8 exact (`session-180`) |
| `inkling-2-mini` | T=1.0, kv\_q8 | **81.1** tok/s (`86.7` greedy) | **29.2 s** | 30.8 GiB | 8/8 exact (`session-180`) |
| `qwen4-35b-a3b-fp8` (`0.27.1`) | T=1.0, 1M, lossless FP8 + BF16 Engram, inline MTP | **77.6** / 29.9 plain (`82.8` greedy) tok/s | **16.6 s** (`15.3 s` greedy) | 28.3 GiB | 8/8 exact (`0.26.1`) |
| `minicpm5` (`0.25.2`) | T=1.0, 512K Q8\_0 | **74.3** / 62.8 plain tok/s | **14.6 s** | 14.0 GiB | 8/8 `drafted == plain` |
| `qwen38-ud-iq3_xxs` (`0.28.1`) | greedy, 512K, MTP | **72.3** / 31.0 plain tok/s | **26.5 s** | 52.5 GiB | 8/8 `drafted == plain` |
| `gsq-rco-coder` (`0.28.1`) | T=1.0, 1M, 192 exp all-resident, DSpark | **49.8** / 21.4 plain (`53.6` greedy) tok/s | **53.2 s** (`47.9 s` greedy) | 16.8 GiB (76.5 GiB total) | 8/8 `drafted == plain` |
| `osmos-evo-1017` (`0.25.0`, `0.28.1` verified) | T=1.0, 1M | **41.5** sampled / **42.8** greedy tok/s | **72.6 / 70.8 s** | 17.6 GiB | 8/8 exact (`session-180`) |
| `hy4-flash` (`0.25.0`) | greedy, 1M | **35.7** / 18.2 plain tok/s | **38.1 s** | 27.1 GiB | 8/8 exact (`session-180`) |
| `osmos-evo-hy4` (`0.22.3`, low-power) | greedy, 1M | **31.2** / 19.2 plain tok/s (`hy4-flash` same run: 34.0 / 17.7) | **47.8 s** | 26.0 GiB | 8/8 `drafted == plain` |
| `osmos-evo-inkling` | T=1.0, 512K kv\_q8 | **33.1** / 17.1 plain (`38.2` 256K greedy) | **94.7 s** (`80.0 s`) | 24.4 GiB | 8/8 `drafted == plain` |

</details>

### 5. Coding, Math, Tool-Calling & Long-Context Quality

Evaluated end-to-end through `osmos-api` at shipped defaults (**0 HTTP/engine errors and 0 tool-parse errors across 2,232 items**):

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/charts/quality_eval-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="docs/charts/quality_eval-light.png">
  <img alt="Coding, Math, and Tool-Calling Quality at Shipped Defaults" src="docs/charts/quality_eval-light.png">
</picture>

<details>
<summary>Full task eval (HumanEval / GSM8K / Agent-Tool-20), 256K–1M multi-needle recall, long-context prefill, and XDNA 2 NPU numbers</summary>

#### Objective task evaluation (shipped defaults, `ctx=16384`, `max_tokens=4096`)

| Pack | Parallel / Effort | HumanEval-164 | GSM8K-100 | Agent-Tool-20 | Agg. tok/s (HE / GSM) |
| --- | --- | ---: | ---: | ---: | ---: |
| `osmos-evo-inkling` | P=4 / `high` | **154/164 (93.9%)** | **97/100 (97.0%)** | **19/20 (95.0%)** | 34.2 / 35.6 |
| `qwen4-35b-a3b-q4` (`0.24.0`) | P=8 / `high` | **154/164 (93.9%)**\*\*\*\*\* | **99/100 (99.0%)** | —\*\*\*\*\* | 181.1 / 194.3 |
| `qwen4-35b-a3b-fp8` (`0.25.1`) | P=8 / `high` | **153/164 (93.3%)**\*\*\*\*\* | **99/100 (99.0%)** | —\*\*\*\*\* | 134.1 / 141.6 |
| `hy4-flash` | P=4 / `high` | **153/164 (93.3%)**\* | **98/100 (98.0%)** | **19/20 (95.0%)** | 49.7 / 48.9 |
| `inkling-2-mini` | P=8 / `high` | **151/164 (92.1%)** | **96/100 (96.0%)** | **16/20 (80.0%)** | 148.9 / 140.7 |
| `osmos-evo-1017` | P=4 / `max` | **149/164 (90.9%)**\* | **99/100 (99.0%)** | **17/20 (85.0%)** | 47.6 / 45.2 |
| `qwen38-ud-iq3_xxs` | P=4 / `xhigh` | **148/164 (90.2%)**\* | **97/100 (97.0%)** | **17/20 (85.0%)** | 110.9 / 104.3 |
| `osmos1.7b` | P=8 / `high` | **110/164 (67.1%)** | **94/100 (94.0%)** | **14/20 (70.0%)** | **508.2 / 481.0** |

\*100% of finished solutions on `hy4-flash` (153/153), `osmos-evo-1017` (149/149), and `qwen38-ud-iq3_xxs` (148/148) passed; remaining items hit the `max_tokens=4096` reasoning cutoff.

\*\*\*\*\*`qwen4-35b-a3b-q4` (`v0.24.0`) & `qwen4-35b-a3b-fp8` (`v0.25.1`): HumanEval-164 and GSM8K-100 evaluated one request per item at the pack's shipped sampling (`ctx=16384`, `max_tokens=4096`): `154/158` finished passed on Q4 (`153/158` on FP8; 6 each hit the `max_tokens=4096` cutoff). Agent-Tool-20 not run. On WikiText-2 10K (`q4x_kld`, `STREAM=1`), lossless `qwen4-35b-a3b-fp8` (with BF16 Engram) measures **6.3784 PPL** (ref) vs `6.3834` with the official FP8 Engram (`KLD 0.0123`, `95.93%` top-1) and `6.3847` on `qwen4-35b-a3b-q4` (`KLD 0.0338`, `92.86%` top-1).

#### Max-context multi-needle recall (10 planted codes + 1 unplanted negative control)

| Pack | Shipped context | Planted | Unplanted | Sustained decode at max depth | Min free RAM |
| --- | ---: | ---: | ---: | ---: | ---: |
| `hy4-flash` | **1M** (1,014K doc) | **10/10** | **1/1** | 21.45 tok/s | 10.0 GiB |
| `inkling-2-mini` | **1M** (1,014K doc) | **10/10** | **1/1** | 10.68 tok/s | 75.9 GiB |
| `osmos-evo-1017` | **1M** (1,013K doc) | 7/10\*\* | **1/1** | 20.80 tok/s | 7.2 GiB |
| `qwen38-ud-iq3_xxs` | **512K** (508K doc) | **10/10** | **1/1** | 36.45 tok/s | 19.8 GiB |
| `osmos-evo-inkling` | **512K** (511K doc) | **10/10** | **1/1** | 12.61 tok/s | 8.2 GiB |
| `osmos1.7b` | **256K** (250K doc) | **9/10**\*\*\* | **1/1** | **83.70 tok/s** | 113.9 GiB |
| `minicpm5` (`0.23.1`) | **512K** (128K doc; 502K doc: 1/10)\*\*\*\* | **10/10** | **1/1** | 37.36 tok/s | 64.7 GiB |
| `qwen4-35b-a3b-q4` (`0.24.0`) | **1M** (1,036K doc)\*\*\*\*\*\* | **10/10** | **1/1** | 37.81 tok/s | 66.5 GiB |

\*\*Evaluated at `effort=high`; teacher-forced recall at 1.04M is **11/11** (`0.955–0.998` prob, `0.0000` unplanted), and `effort=max` hits 10/10 at 14.6K & 59.8K.
\*\*\*`osmos1.7b`'s 10th code was recalled verbatim inside its reasoning trace before the `max_tokens=1024` cap.
\*\*\*\*`minicpm5` scores **10/10** at 32K (`49.66 tok/s`) and 128K (`37.36 tok/s`), dropping past its 128K trained/evaluated horizon to **5/10** greedy (`0/10` default, reasoning loop) at 256K (`55.5–60.6 tok/s`) and **1/10** at 502K (`40.4 tok/s`, 89.4 GiB free RAM; `spec=0` identical). Confirmed as a model limit against `llama-server` (F16 KV, same 264K prompt: `0/10` default and `0/10` greedy at `20.7 tok/s`; see [DESIGN.md](DESIGN.md) "0.23.1").
\*\*\*\*\*\*`qwen4-35b-a3b-q4` also **10/10 + 1/1** at 512K (525K doc, `48.02 tok/s`, 73.2 GiB free). The 1,036K prompt read in **1,552 s** at the shipped step (4,096): ~1,230 tok/s over its first 64K, ~530 tok/s by 850K (a prompt token's cost grows with depth past 256K).

#### Long-context Inkling-2 prefill (`fa_interior_kernel`, `0.21.2+`, 0-ULP bit-exact)

| Pack | 128K prefill | 256K prefill | 512K prefill |
| --- | ---: | ---: | ---: |
| `inkling-2-mini` (`kv_q8`) | **1,046.4 tok/s** (125.3 s, +10.8%) | **776.1 tok/s** (337.8 s, +18.0%) | **522.9 tok/s** (1,002.6 s, +24.4%) |
| `osmos-evo-inkling` (`kv_q8`) | **260.2 tok/s** (503.8 s, +10.3%) | **235.8 tok/s** (1,111.8 s, +4.3%) | — |

#### Optional XDNA 2 NPU prompt acceleration (`--npu`, 8K prompt, strictly deterministic)

| Pack | Partition | GPU-only 8K | GPU + XDNA 2 NPU | Determinism |
| --- | --- | ---: | ---: | --- |
| `osmos-evo-1017` | static Bresenham `share=0.08` | 630 tok/s | **646 tok/s (+2.5%)** | identical greedy tokens; `"NPU2"` |
| `qwen38-ud-iq3_xxs` | static Bresenham `share=0.06` | 938 tok/s | **947 tok/s (+1.0%)** | 0 differing bits across splits & `S=2` |
| `osmos1.7b` | static dense `Q8_0` cols `[0, 1024)` | 7,038 tok/s | **7,118 tok/s** (peak **7,164**) | `KL 0.000122`, 0 diffs across splits & `S=2` |

</details>

---

### 6. Pruning at load: `keep` (`v0.26.0`)

`osmos-evo-1017-fast` is `osmos-evo-1017` with `keep: 271` - the same files, each layer's 271 most-used experts of 384, wholly resident. Both measured on `v0.26.0`, the same harness and calibration picks (DESIGN.md, "0.26.0"):

| | `osmos-evo-1017` (streamed) | `osmos-evo-1017-fast` (`keep 271`) | ISTA GSQ-RCO Coder (192 of 384, 72 GB, PR #99) |
| --- | --- | --- | --- |
| Prefill 16K / 32K / 64K / 128K tok/s | 676 / 704 / 677 / 559 | **759 / 775 / 753 / 670** | 781 / 806 / 780 / 708 |
| Plain decode at 16K → 128K tok/s | 17.3 → 8.9 | **19.4 → 19.0** | 21.1 → 20.3 |
| `decode_bench` 32K plain S=1/2/4/8 | 17.1 / 27.2 / 42.1 / 48.0 | **19.7 / 32.9 / 51.3 / 66.5** | 21.2 / 34.5 / 51.9 / 70.2 |
| `agent_bench` 4×8 wall | 552 s | **331 s** | 299 s |
| Agent traces, perplexity (pooled) | **2.476** | 2.512 | 2.733 |
| Wiki10K perplexity | **1.876** | 3.368 | 3.637 |
| HumanEval-164, effort `low` | **159** | 157 | 155 |

Every stream bit-exact across `S=1..8` and plain vs drafted at a given `keep`; `keep` off is bit-exact with `osmos-evo-1017`. The full model is a restart away: the same files stream unpruned. The coder's column above was measured on PR #99's branch (`0.25.2` and its commits), the same harness; `gsq-rco-coder` now ships as a first-class pack in `v0.28.1` sharing every DeepSeek pack's MXFP8 Engram (see Sections 2–4 for its `v0.28.1` numbers).

---

### 7. Recurrent-depth ("looped") adapters: `recur` (`v0.27.0`)

Opt-in looped adapters (`--recur <path> --recur-passes T`, PRs #93, #104–#107 by [@aiordanescu](https://github.com/aiordanescu)) repeat a model's core layers `T` times through bridge modules + F32 LoRAs with per-pass state slots, exact rollback, and full drafting (DeepSeek DSpark, Qwen4 inline MTP, Qwen3.8 shared MTP). Measured on Strix Halo (`decode_bench`, 2K/128, 32K ctx, `performance`, **0 hash diffs across `S=1..4` and `drafted == plain`**):

| Pack + Adapter | Install flag | Plain `S=1 / S=4` | Drafted `S=1 / S=4` | Draft Acc (`S=1 / S=4`) |
| --- | --- | ---: | ---: | ---: |
| `qwen4-35b-a3b-q4` + Titus (`alesha-v3`, `T=3`) | `--recur titus` | `25.7 / 68.4` | **40.5 / 101.3 tok/s** | `85.7% / 89.2%` |
| `qwen4-35b-a3b-q4` + Loop4-HC v3.0 Uniform (`T=3`) | `--recur loop4hc` | `26.9 / 57.2` | **39.8 / 75.8 tok/s** | `81.7% / 80.6%` |
| `qwen4-35b-a3b-q4` + Loop4-HC v3.0 Prompt-Split (`T=3`) | `--recur loop4hc --recur-prompt-split` | `26.5 / 56.8` | **41.5 / 75.8 tok/s** | `83.6% / 82.5%` |
| `qwen38-ud-iq3_xxs` + Titus (`alesha-v3`, `T=2`) | `--recur titus` | `21.5 / 47.0` | **37.2 / 64.5 tok/s** | `84.1% / 81.2%` |
| `qwen38-ud-iq3_xxs` + Titus (`alesha-v3`, `T=3`) | `--recur titus --recur-passes 3` | `16.4 / 37.0` | **23.4 / 50.3 tok/s** | `70.8% / 78.3%` |
| `osmos-evo-1017` + R5-A `v41-000060` (`T=2`) | `--recur` | `13.0 / 34.4` | **20.3 / 40.1 tok/s** | DSpark (`1.67` acc/rd) |
| `osmos-evo-1017-fast` (`keep=271`) + R5-A (`T=2`) | `--recur` | `15.3 / 37.2` | **23.6 / 45.2 tok/s** | DSpark |

`T = 1` and gate-zeroed adapters match the stock forward **0-ULP bit for bit**.

### 8. Native GPU vision encoder (`v0.28.0`)

Opt-in native HIP Qwen3-VL vision encoder (`osmos_install.py <qwen pack> --vision`, PRs #114–#115 by [@aiordanescu](https://github.com/aiordanescu) + 0-ULP ViT/CPU/LRU-cache optimizations) runs the full `qwen3vl_merger` projector on the GPU with byte-exact torchvision preprocessing, 0 per-encode GPU allocations, and bounded LRU row caching for multi-turn repeat images (`Qwen4-35B-A3B` `mmproj-BF16.gguf`, `1.17 GB` ledger at 1K cap / `1.98 GB` at 4K cap, Strix Halo `gfx1151`):

| Input | Pixel cap / Merged tokens | CPU prep | GPU encode | Repeat multi-turn `IMG` (LRU cache) |
| --- | --- | ---: | ---: | ---: |
| `300×200` PNG | 1M / 70 | `1.2 ms` | **22.0 ms** | **0.25 ms** |
| `1024×768` PNG | 1M / 768 | `2.8 ms` | **241.7 ms** | — |
| `1920×1080` PNG | 1M / 1,008 | `8.3 ms` | **354.0 ms** | **2.02 ms** (`1.26 ms` Qwen3.8) |
| `3840×2160` PNG | 1M / 1,008 | `21.8 ms` | **353.9 ms** | — |
| `3840×2160` PNG | 4M / 4,080 | `25.0 ms` | **3.04 s** | — |
| `2048×2048` PNG | 4M / 4,096 | `9.3 ms` | **3.08 s** | — |

Text-only requests remain **0-ULP bit-exact** (`0` hash diffs vs `v0.27.1` stock and with `--vision` loaded) and compose cleanly with MTP drafting, `--parallel`, KV prefix reuse, and `--recur`.

## How it works

- **Unified paged GPU KV cache (`v0.22.0`, `docs/unified-kv.md`):** all six model families (`ink2`, `q4x`, `lfm3`, `hy4`, `ds4`, `mc5`) and their full-context MTP/DFly2/DSpark drafters share one `KvPool` (`512`-token pages) sized to `max_context` by default (configurable via `--kv-tokens` / `--kv-gb` / `osmos.json`). Active lanes allocate pages on demand and return tail pages on rollback or O(1) lightweight `mark_load`. Under pool pressure, `osmos-serve` runs a 4-tier manager: (1) LRU `IDLE` eviction into `Slots`, (2) strict FIFO admission + prefill pacing, (3) lossless `READING` preemption, and (4) clean single-lane refusal (`ERR <rid> KV cache pool full`) keeping sibling streams bit-exact.
- **Shared expert cache (the membrane):** dense weights stay in GPU memory while routed experts share one LRU cache auto-sized to available RAM (leaving 8 GiB free via `--fill`). Calibration preloads hot experts; misses stream via `O_DIRECT` into registered host memory scheduled by [libevt](https://github.com/mrsirg97-rgb/libevt), with separate prompt read pools so prefills never evict decode's hot experts.
- **Pruning at load, opt-in (`keep`, `v0.26.0`):** `--keep N` (or a pack's `"keep": N`) keeps each MoE layer's N most-used experts (ranked by the pack's calibration picks) as the router's only choices and the only experts ever read. Pruned experts are never loaded or counted in memory, so a pruned model that fits runs wholly resident, from the same files that stream unpruned. A given N is one model on any machine. One engine-wide contract (`include/osmos/run/engine.h`); DeepSeek is its first implementation, and the other families refuse it until each has its router's mask and its own measurements.
- **Qwen QSA long-context prefill (`v0.26.1`, Issue #110):** blocked `32×64` 1-head/lane QSA indexer (`kernels/q4x_qsa.hip`, 0-ULP bit-exact), run-length coalesced radix selection (`kernels/select.h`, 0-ULP bit-exact), and 4-wave D-split `HD=256` sparse attention (`fa256_d4` in `kernels/attn_core_heads.h`) speed up QSA scoring by 1.7–2.0× and QSA attention by 3.2× on `gfx1151`, lifting end-to-end prefill by **+10–27%** on Qwen4 (Q4 & FP8) and **+23–35%** on Qwen3.8 across 4K–256K while preserving 0-ULP batch invariance across `S=1..8`.
- **Qwen's MTP head drafts by cost (`v0.26.1`, PR #109):** each round keeps a draft only while it raises the expected tokens per unit of the round's cost (a verified row, a head step; the head's confidences calibrated), after Talus's cost-table depth ([nsbradley88/talus-public](https://github.com/nsbradley88/talus-public), MIT). Same answers bit for bit; Qwen4-35B-A3B decode +8% (code 95.0, prose 73.1 tok/s on UD-IQ4_XS), Qwen3.8-Flash-Next prose +15%. `--no-draft-depth` (`"draft_depth": false`) restores the floors alone.
- **Bit-exact unified int8 decode (`kernels/q8.h`, `kernels/q8_experts.hip`, `kernels/lane.h`):** every MoE family decodes routed experts at any batch size through one int8 `v_dot4` kernel with fixed-order scaling (identical bits on GPU and AVX-512 CPU lane). In `v0.28.1`, `IQ3_S` (`ggml` 21) joins every decode/mv/mm/int8 GPU & CPU path (PR #119), `L=16` single-launch fused `gate+up+SwiGLU+LDS-round` and multi-count `down` extend across `Q4_K`/`IQ3_S`/`IQ3_XXS`/`IQ2_*`/`IQ1_M` (collapsing up to 11 MoE launches + `e->h` DRAM round-trip to 2 per layer), and branchless `signed4`/`osmos_perm` + `grid_h_abs`/`decode_hn` vectorize `IQ2`/`IQ3` decode & prefill — all 0-ULP bit-exact. Dense matmuls run on matrix cores with f16 activations and F32 sums.
- **Batched multi-lane serving & drafting:** `osmos-serve --parallel N` batches active lanes through paged `attn_core_run_many` and per-family multi-run kernels. Ink2, Hy4, DS4, and MiniCPM5 draft all active lanes in one batched pass (`oseq_draft_all`) with deterministic confidence-ranked draft allocation (`draft_rank_alloc`).
- **Recurrent-depth ("looped") adapters (`v0.27.0`, PRs #93, #104–#107; `--recur <path> --recur-passes T`):** an adapter run on the stock model - the core layers T times through a bridge, F32 LoRA on the looped core and the coda, each pass its own state slots, optional LoopCD-Hidden (`--recur-cd omega`); one in-memory adapter spec read from each format by its loader (every key and tensor allowlisted), one schedule, shared kernels, small per-family hooks. DeepSeek-V4.1-Flash-1017 with R5-A first: `osmos_install.py osmos-evo-1017 --recur` lays out `v41-000060` (coda adapters on layers 36-37 alone), T 2, LoopCD off; DSpark drafts beside it (its taps, layers 37-39, are past the core; a drafter tap on a core layer is refused by name). Qwen4-35B-A3B with alesha-v3: `osmos_install.py qwen4-35b-a3b-q4 --recur` lays out Jason Titus's `ckpt_best_alesha_v3` (T 3; `--recur xupremix` for xupremix's `ckpt_final`, T 2), each core pass its own DeltaNet state and paged KV slabs. Qwen4-35B-A3B with 0xBakeer's Loop4-HC v3.0 (depth-attention bridges over the passes): `osmos_install.py qwen4-35b-a3b-q4 --recur loop4hc` lays out the FP32 export, T 3, Uniform (every token bridged) or `--recur-prompt-split` (a prompt read with the bridges off, its first token the stock model's, the answer bridged). Qwen3.8-Flash-Next too: `osmos_install.py qwen38-ud-iq3_xxs --recur` lays out Jason Titus's merged `ckpt_final` (T 2; `--recur alesha` for alesha-pro's). `T = 1` is the stock forward bit for bit (DESIGN.md, "the recur module").
- **Native vision encoder (`src/vision/`, `v0.28.0`, PRs #114–#115):** Qwen4-35B-A3B's and Qwen3.8-Flash-Next's `qwen3vl_merger` projector read from its pinned `mmproj-BF16.gguf`, 8-wave 2-WG/CU WMMA attention and fused BF16 projections on the GPU (`~354 ms` at 1K tokens, `~3.04 s` at 4K tokens, bit-exact every run), parallel torchvision-exact CPU preprocessing, bounded 128 MiB multi-turn LRU row cache (`~1–2 ms` on repeat `IMG`), and every byte accounted in the ledger; wired into `osmos-serve --vision` and `osmos-api` (`image_url` base64 `data:` URLs) via `osmos_install.py <qwen pack> --vision`.
- **Compact caches & exact rollback:** FP8/FP4 MLA caches (DeepSeek: ~0.9 KB/token), Q8_0 MLA (Hy4: ~11 KB/token), Q8_0 KV (Qwen: ~7.7 GiB/512K; Mini: ~17 GiB/1M), Q4_0 KV + LSA maps (`osmos1.7b`), with exact state rollback for rejected drafts (including DeltaNet recurrence and conv tails).

See [DESIGN.md](DESIGN.md) for every measurement, kernel derivation, and reverted experiment, and [CHANGELOG.md](CHANGELOG.md) for release notes.

---

## Build, test, and reproduce

- **Requirements:** AMD Ryzen AI MAX+ 395 (`gfx1151`), Linux with ROCm 7.x (tested on HIP 7.15, Linux 7.2, gcc 14), NVMe SSD supporting `O_DIRECT` (`ext4`, `btrfs`, `xfs`). Optional `--npu` requires `amdxdna` + `libxrt-dev`; CPU lane uses AVX-512 VNNI/VBMI.

```sh
make -j16 && make -j16 serve api    # libosmos.a, libosmos_hip.a, bin/osmos-serve, bin/osmos-api
make tests && make asan && make tsan
make api-test && python3 tools/install/test_install.py
make gpu-tests                      # GPU and whole-model bit-exactness tests (exit 77 = skipped)
make bench                          # per-engine microbenchmarks (dbench, q4x_bench, ...)
```

<details>
<summary>Reproduce the benchmarks & project layout</summary>

```sh
powerprofilesctl set performance

# Pure 2K-prompt decode scaling & bit-exactness check (e.g. --ctx 524288 or 1048576)
python3 tools/serve/decode_bench.py --model <first shard> [--dspark <drafter>] [--picks <file>] \
  --prompts <token dir> --ctx 524288 --streams 1,2,4,8 --modes plain,drafted

# Multi-conversation throughput with SSD slot swaps (1/2/4/8 streams, hash-verified)
python3 tools/serve/throughput_bench.py --model <first shard> [--dspark <drafter>] [--picks <file>] \
  --prompts <token dir> --streams 1,2,4,8 --modes plain,drafted

# 4 concurrent agents x 8 turns (add --fast --plain for a ~30s regression check)
python3 tools/serve/agent_bench.py --only osmos --model <first shard> [--dspark <drafter>] [--picks <file>] \
  --budget auto --max-tokens 4096 --prompts <token dir>

# Recorded coding session replay (add --fast for an 8-step check)
python3 tools/serve/session_bench.py --fixture <fixture.json> --config ~/Models/osmos/<pack>/osmos.json \
  --pack <pack> --plain [--sampled] [--against <baseline.answers.json>]
```

Generate token files for any pack with `bin/osmos-api --tokenize --model <first shard> < text`. Regenerate the README charts into `docs/charts/` with `python3 tools/docs/make_charts.py`.

| Path | Role |
| --- | --- |
| `include/osmos/` | Public C headers, each with its contract in a trailing comment |
| `src/model/`, `src/mem/` | GGUF, weights, Engram, `moe_route`; `KvPool`, expert membrane cache, and `O_DIRECT` readers |
| `src/run/`, `src/ds4/`, `src/q4x/` | Unified engine interface and sizing; DeepSeek forward/drafter; Qwen forward/drafters |
| `src/ink2/`, `src/hy4/`, `src/lfm3/`, `src/mc5/`, `src/lsa/` | Inkling-2, Hy4-flash, LFM3 (`osmos1.7b`), MiniCPM5, and LSA |
| `src/serve/`, `src/text/`, `src/cpu/`, `src/npu/` | Conversation slots; tokenizers & chat templates; AVX-512 CPU lane; XRT NPU |
| `kernels/` | HIP/CUDA-portable kernels (`port.h`) and shared arithmetic contracts (`lane.h`, `quant.h`) |
| `tests/`, `tests/gpu/`, `tests/api/` | Host tests, GPU/whole-model bit-exactness tests, HTTP API tests |
| `oracle/`, `tools/`, `docs/` | Reference forwards; `osmos-api`, `osmos-serve`, installer, benchmarks, and architecture docs |

</details>

## Credits

- [libevt](https://github.com/mrsirg97-rgb/libevt) (MIT, the same author): event scheduler under expert reads and `osmos-serve --parallel`.
- [Project Maya](https://github.com/mw00/project-maya) (MIT): DeepSeek reference (`oracle/LICENSE.maya`) and upstreamed AMD work ([#643](https://github.com/mw00/project-maya/pull/643), [#356](https://github.com/mw00/project-maya/pull/356), [#587](https://github.com/mw00/project-maya/pull/587), `MAYA-UPSTREAM-PATCHES.md`).
- [llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT): quant formats, IQ grid tables, and `qwen4exp` reference.
- [DeepSeek](https://github.com/deepseek-ai), [Qwen](https://huggingface.co/Qwen), [OpenBMB](https://huggingface.co/openbmb) (MiniCPM5-15B-A2.5B & DSpark, Apache 2.0), [Thinking Machines](https://huggingface.co/thinkingmachines) (Inkling-2, Apache 2.0), [Liquid AI](https://huggingface.co/LiquidAI) (LFM3-1.7B, LFM Open License v1.0), [osmos1.7b](https://huggingface.co/mrsirg97-rgb/osmos1.7b), [Tencent](https://huggingface.co/tencent) & [AngelSlim](https://huggingface.co/AngelSlim) (Hy4-flash & DFly2): models and modeling references.
- [vLLM](https://github.com/vllm-project/vllm) (Apache 2.0): DFly2 speculator reference.
- [jasontitus/dsv41-loop-eval](https://github.com/jasontitus/dsv41-loop-eval) (MIT): R5-A's reference math (`math_ops.py`) and vLLM plugin; [sliderforthewin/Looped-DeepSeek-V4.1-Flash](https://huggingface.co/sliderforthewin/Looped-DeepSeek-V4.1-Flash): Jason Titus's R5-A adapter, the recur module's first.
- [jasontitus/loopedqwen-next](https://github.com/jasontitus/loopedqwen-next) (MIT): alesha-v3's reference math (`loop_math.py`); [sliderforthewin/Looped-Qwen4-35B-A3B](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B): Jason Titus's alesha-v3 adapter for Qwen4-35B-A3B; [xupremix/Looped-Qwen4-35B-A3B](https://huggingface.co/xupremix/Looped-Qwen4-35B-A3B): xupremix's; [0xBakeer/Loop4-HC-v3.0-Qwen4-35B-A3B](https://huggingface.co/0xBakeer/Loop4-HC-v3.0-Qwen4-35B-A3B) (Apache-2.0): 0xBakeer's Loop4-HC v3.0, its reference modules (`loop4hc/modules.py`) and vLLM plugin (`vllm-loop4hc`): the depth-attention bridges, Prompt-Split and LoopCD-Hidden the recur module runs; [alesha-pro/Looped-Qwen3.8-Flash-Next](https://huggingface.co/alesha-pro/Looped-Qwen3.8-Flash-Next) (MIT): alesha-pro's alesha-v3 adapter for Qwen3.8-Flash-Next (and the format's name); [sliderforthewin/Looped-Qwen3.8-Flash-Next](https://huggingface.co/sliderforthewin/Looped-Qwen3.8-Flash-Next) (MIT): Jason Titus's merge of it.
- [kva19](https://github.com/kva19) and [Talus](https://github.com/nsbradley88/talus-public) (MIT): the image-input design (nsbradley88/talus-public#7) the vision encoder follows; [stb_image](https://github.com/nothings/stb) (public domain / MIT): PNG and JPEG decoding; llama.cpp's mtmd: the encoder's parity oracle.
- [unsloth](https://huggingface.co/unsloth), [PG-19](https://huggingface.co/datasets/deepmind/pg19) (Apache 2.0), [eaddario/imatrix-calibration](https://huggingface.co/datasets/eaddario/imatrix-calibration) (MIT), [huihui-ai](https://huggingface.co/huihui-ai), [ISTA-DASLab](https://huggingface.co/ISTA-DASLab): quants, calibration datasets, overlays, and GSQ-RCO.

## Contributing and license

`CONTRIBUTING.md` covers the workflow and measurement discipline; `CHANGELOG.md` covers each release. MIT (`LICENSE`); third-party material keeps its own license.
