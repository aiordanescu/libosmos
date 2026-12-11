# recur on q4x: where the hooks attach (Qwen4-35B-A3B)

Notes written while the q4x family went onto the `recur` module.
Line numbers are `main` at `a748f39`. Qwen4-35B-A3B: 40 layers, `D` 2048, 4 hyper-connection streams, attention (QSA)
on `(l + 1) % 4 == 0` (`src/q4x/geo.c:26`), so the core `[12, 28)` holds QSA layers 15, 19, 23, 27 and 12 Gated
DeltaNet (GDN) layers; 16 heads of 256 over 2 KV heads; GDN 16 key heads and 32 value heads of 128; 256 experts, a
shared expert of 512; the Engram (PLE) at layer 1. `tests/test_recur_v3.c` checks these against the Q8_0 GGUF's header.

## What the q4x formats add to the module (before any forward change)

| Piece | Files |
|---|---|
| The spec's q4x fields (bridge parts, layer kinds, value-head permutation) | `include/osmos/recur/spec.h` |
| The q4x family's model (13 sites, the Engram layer not repeatable) | `include/osmos/q4x/recur.h`, `src/q4x/q4x_recur.c` |
| Loaders, strict key and tensor allowlists | `src/recur/fmt_v3.c`, `fmt_v3_map.c` (alesha-v3), `fmt_l4hc.c` (Loop4-HC), `keys.c` |
| Fold: values into kernel layouts, pass gates, value-head order | `include/osmos/recur/fold.h`, `src/recur/fold.c` |
| Kernels | `kernels/recur_v3.hip` (gated entry/mixer, shared fixed-order low-rank), `kernels/recur_hc.hip` (depth attention); the LoRA add and LoopCD are `kernels/recur.hip`'s (the module's) |
| CPU reference, the kernels' summation order | `include/osmos/recur/ref.h`, `src/recur/ref_v3.c`, `ref_hist.c`, `kernels/recur_math.h` (R5-A's ops: `ref.c`) |
| Fixtures from the reference modules | `tools/convert/recur_q4x_cases.py` (R5-A's: `recur_cases.py`) |
| Tests | `tests/test_recur_v3.c`, `test_recur_l4hc.c`, `test_recur_ref_q4x.c`, `tests/gpu/test_recur_bridges_gpu.hip` |

## 1. Hidden state and where a bridge can run

- `h` is `Q4xBuf.b.h` (`src/q4x/q4x_impl.h:25`), F32 `[token][hc][D]`; every HF projection reads `b.mixed` (`[n][D]`),
  the hc mixer's gated mean (`q4x_mix`, `src/q4x/hip_q4x_layers.c:168-193`).
- A block's output is *pending* (`b.out`, `b.inj`) until the next mixer combines it: the token mixer's output until the
  FFN mixer (`src/q4x/hip_q4x_step.c:73`), the MoE's until the next layer's attention mixer (`layer()` sets
  `*pending = true` after `q4x_moe`, `:128-129`). `b.inj` may still be running on `s2` (`inject_of`,
  `hip_q4x_layers.c:120-128`).
- **Flush** (make `h` whole): `q4x_inj_wait(f) && q4x_hc_combine(b->h, b->out, b->inj, n, hc, D, 1/hc, NULL)`, then
  `pending = false` - what the PLE layer and the probes/taps already do (`hip_q4x_step.c:68-69`, `:130-136`). Flushing
  early does not change bits (combine-then-norm is documented as the fused launch's bits,
  `include/osmos/gpu/q4x_ops.h:391-400`).
- **Hooks go in the layer loop** (`q4x_step`, `hip_q4x_step.c:287-293`), around `layer()` over all n rows, never inside
  `layer_part` (it runs per 2048-row sub-batch and moves `b`'s row pointers, `:81-102`, `:119-127`):
  - alesha-v3 entry: flush, then `recur_v3_entry` on `b.h` before core layer 12 on passes >= 1 (anchor = `h` before
    layer 12 on pass 0, `s` = core exit of the previous pass);
  - alesha-v3 mixer before core layer l: flush, `recur_v3_mixer(x = b.h, m_prev = previous pass's core exit)`;
  - Loop4-HC mixer *after* layer l: flush after `q4x_moe`, `recur_hist(base = b.h, prev = l's outputs on earlier passes)`;
  - LoopCD before layer 28: flush, `recur_cd` (rows of `hc D` for v3's global RMS, rows of `D` for per-stream).

## 2. The 13 LoRA sites

Every site writes its own buffer at column 0: `dev_at` slices a fused weight by rows and each slice writes its own
output (`hip_q4x_layers.c:42-46`; fused `attn_qkv_gate = [qkv; gate]` and `ssm_beta_alpha = [beta; alpha]`,
`:206-207`, `src/q4x/weights.c:107-114`). So the plan's `out_at`/`out_w` is 0 for every q4x site. Input is `b.mixed`
F32 `[n][D]` unless noted. `y +=` goes right after the projection, before its first consumer:

| Site (`recur_q4x_site_name`) | GGUF tensor | Output (width) | Insert before |
|---|---|---|---|
| `lin.qkv` | `attn_qkv` / rows of `attn_qkv_gate` | `b.qkv` (8192: q 2048, k 2048, v 4096) | `q4x_ssm_prep_runs` / `q4x_conv_runs` (`hip_q4x_layers.c:262`, `:282`) |
| `lin.z` | `attn_gate` / rows of `attn_qkv_gate` | `b.z` (4096) | the fused delta+norm or `q4x_gated_norm` (`:257`, `:288`) |
| `lin.b` (beta) | `ssm_beta` / rows `[0, 32)` of `ssm_beta_alpha` | `b.be` (32) | `q4x_ssm_gates` or the fused prep (`:231`, `:239`, `:217`) |
| `lin.a` (alpha) | `ssm_alpha` / rows `[32, 64)` | `b.al` (32) | same |
| `lin.out` | `ssm_out`; input `b.fo` `[n][4096]` | `b.out` (2048) | the FFN mixer's combine (`hip_q4x_step.c:73`) |
| `attn.q` | `attn_q`, per head `[q 256 | gate 256]` (`kernels/q4x_attn.hip:59-62`) | `b.qf` (8192) | `q4x_qk_runs` (`hip_q4x_layers.c:429`) |
| `attn.k`, `attn.v` | `attn_k`, `attn_v` | `b.kr`, `b.vr` (512) | `q4x_qk_runs`, `q4x_kv_put_runs` (`:429`, `:354`) |
| `attn.o` | `attn_output`; input `b.ao` `[n][4096]` | `b.out` | FFN mixer combine |
| `moe.router` | `ffn_gate_inp` | `b.rl` (256) | `q4x_route_tok` / `q4x_route` (`src/q4x/hip_q4x_moe.c:193` -> `:215`) |
| `shexp.gate`, `shexp.up` | `ffn_gate_shexp`, `ffn_up_shexp` | `b.shg`, `b.shu` (512) | `q4x_swiglu` (`hip_q4x_moe.c:290-292`) |
| `shexp.down` | `ffn_down_shexp`; input `b.shg` after the in-place SwiGLU (F32) | `b.sh` (2048) | `q4x_moe_sum` and the `e_out` record on `s2` (`:294-300`) |

Constraints (not fused paths): (1) small steps run the a/b projections, the gates and the whole shared expert on `s2`
(`hip_q4x_layers.c:210`, `:235-241`; `hip_q4x_moe.c:276-303`): their LoRAs must launch on that stream inside that
window; (2) a LoRA must never write `b.x16`, `b.x16b`, `b.xe16` - later matmuls and the n == 1 experts reuse them
(`hip_q4x_moe.c:242-245`); read F32 (the LoRA op takes F32 `x`); (3) the MTP head calls the same `q4x_attention`,
`q4x_moe_shared`, `q4x_moe` (`hip_q4x_draft_mtp.c:171-172`, `:217-220`): hooks inside them must be off outside a
visit. There is no router fused with the shared gate (`hip_q4x_moe.c:193` and `:296` are separate launches) and the
shared SwiGLU writes F32 as well as f16, so no fast path has to step aside for a LoRA (plan 3.6 overstated this).

**Value-head order.** The kernels pair value head `h` with key head `h % k_heads` (tiled; `kernels/q4x_ssm.hip:365`,
`:442`), llama.cpp's converter order; the adapters were trained on HF's grouped order (`v = k R + r`). GGUF head `g`
holds HF head `(g % 16) * 2 + g / 16`. `recur_fold_lora` moves: `lin.qkv`'s V rows (4096 .. 8191, 128-row heads),
all of `lin.z`'s rows, `lin.a`/`lin.b`'s 32 rows, and `lin.out`'s 4096 input columns (A's rows after the transpose).
q/k rows, QSA, router and shared expert stay as stored (QSA's `[q | gate]` per head is HF's `view(heads, 2 hd)`).
Tested exactly on a toy model and through the reference with the converter's reshape/transpose
(`tools/convert/recur_q4x_cases.py: tiled_rows`).

## 3. Per-pass state (GDN, QSA, paged cache)

- Per sequence, by physical layer: GDN `ssm[l]`, `conv[l]` (`Q4X_SLOTS = 9` snapshots each for rollback), QSA `ixr[l]`
  (one O(1) ring of `ratio - 1 + Q4X_MAX_BACK` rows, not 9 snapshots), `ple_hist` (`src/q4x/q4x_impl.h:195-198`, `:227`).
  Allocated in `q4x_seq_create`, sized by `q4x_seq_bytes` (`src/q4x/hip_q4x_make.c:218-251`).
- Paged KV slabs `kc_pool[l]`, `vc_pool[l]`, `ixk_pool[l]` (`q4x_impl.h:103-104`, `hip_q4x_resident.c:472-500`), one
  page table a sequence shared by every slab (`hip_q4x_step.c:65-66`): extra-pass slabs reuse the page IDs.
- To go per slot (`n_layers + (T - 1) core`, 72 at T = 3, past `Q4X_MAX_LAYERS` 64, `include/osmos/q4x/weights.h:11`):
  `ssm/conv/ixr`, the three pool arrays, `MAX_PARTS` (`hip_q4x_seq.c:30`), `layer_part`'s `Q4xCache` and
  `q4x_deltanet`'s `s->conv[l]`/`s->ssm[l]` (`hip_q4x_layers.c:254`, `:258`, `:278-279`), save/mark `parts()` and
  `mark_parts()` (`hip_q4x_seq.c:33-61`, `:230-246`). Rollback moves one `cur` for every ring and trims the KV pool
  (`:199-214`): per-slot rings stay in step if every slot is written each step. Weights, experts and `recurrent[]`
  stay physical.
- At 1M context a QSA slab set is ~1.19 GiB, so T = 3 adds 8 slab sets (~9.5 GiB); GDN adds 24 slots x ~18.8 MiB a
  sequence.
- The PLE layer cannot be in a core (`ple_hist` is one ring a sequence; both loaders refuse a core holding it).

## 4. MTP, DFlash2, identity

- MTP copies `b.h` after the end mixer (which flushes) into `f->m.hid` (`hip_q4x_step.c:298-301`): it sees the final
  residual only. Its hooks must be off (section 2 (3)).
- DFlash2 / DSpark taps (`f->tap_layer[]`, `q4x_impl.h:127`) fire in `layer()` after `q4x_moe` (`hip_q4x_step.c:132-138`):
  if visits call `layer()` with the physical layer, a core tap fires every pass and the last pass's write wins.
- **The rule (since the DFlash2-on-Qwen4 work): a tap reads its layer's last visit.** `RecurVisit.later`
  (`osmos/recur/schedule.h`) is true on a core layer's visits on passes `0 .. T - 2` and false everywhere else (the
  stock schedule, a prelude or coda layer, a core layer's pass `T - 1`); a tap is taken only where it is false:
  - `mean` (`Q4X_DF_FEATURE_MEAN`): layer `taps[i]`'s output residual, its hc streams' mean (`q4x_tap` in `layer()`),
    on that layer's last visit, before the module's out hooks of the visit (a Loop4-HC mixer after the layer is not
    in it; alesha-v3 has none that change `h`).
  - `hc_mixed` (`Q4X_DF_FEATURE_HC_MIXED`): the hc-mixed attention input of layer `taps[i] + 1` (`b->mixed` after
    its `hc_attn` mix, in `layer_part`, at the sub-batch's row offset) on that layer's last visit - after the
    module's in hooks of that visit (an entry, a mixer before it, LoopCD, Prompt-Split). `taps[i] + 1` inside the
    core: its pass `T - 1`; `taps[i] + 1 == core_end` (Qwen4's 27 beside a `[12, 28)` core): the coda's first layer,
    its one visit; `taps[i] + 1 == core_start`: the core's first layer on its last pass. In `layer_part` the visit
    is `f->visit` (set by `layer()`, NULL without a module), so the capture's test is
    `!(f->visit && f->visit->later)`.
  - Why the last: it is the core's state the coda and the verify step's logits are computed from, so it is the
    nearest a looped forward has to "the layer's output" the drafter was trained on. The drafter's acceptance beside a
    loop is measured, not assumed (it was trained on the stock model's features). Verification runs the looped
    forward whatever the drafter reads, so drafted output is the plain output bit for bit.
  - Prompt-Split: a prompt row's core taps are still its last pass's, though the coda reads pass 0's exit for it.
    Only acceptance can change, never the verified bits.
  - `recur_taps_ok` keeps refusing a core tap for a forward that has not defined its visit: DeepSeek's
    (`src/ds4/hip_ds4_recur.c`). Its DSpark taps layers 37-39, outside R5-A's core, so nothing runs there today.
  - An adapter holding `dflash_bridges.*` (the Qwen3.8-Flash-Next adapters: a correction trained for their
    drafter's taps, 25 inside the core): a drafter's taps beside it are refused by name (`q4x_recur_make`,
    `recur_unused`) until the bridges are wired; without a drafter it runs as before.
  - `tests/test_recur_schedule.c` checks `later` on every schedule (one visit read a layer, its last) with
    mutations; `tests/gpu/test_recur_q4x_taps_gpu.hip` checks both kinds on Qwen4 against the probe's last visit at
    T = 2 and 3, that a core tap is not its first visit's and that the core's pass 0 is the stock forward's;
    `tests/gpu/test_recur_q4x_draft.hip` checks drafted == plain through the engine with the converted drafter, and
    that at every config at least 40 % of its drafts are accepted (the taps zeroed before each seed fall under it).
- `q4x_identity` (`hip_q4x_seq.c:69-99`): fold `recur_identity` just before `return h` (`:98`); saves and marks use it.

## How these plug into the module

1. `RecurSpec` holds the q4x formats field for field: bridges with kind/layer/after/rank/forms and their parts
   (`RecurPart`, one slot), LoRAs with the family's site index, `coda`, rank, scale and pass gates, `cd`,
   `prompt_split_ok`, `query`. `recur_spec_open` tells the format by the sidecar's `"version"` and refuses both q4x
   formats on another family by arch.
2. The family's side is `RecurModel` (osmos/q4x/recur.h fills it from `Q4xGeometry`): site widths, the layer kinds
   each site is on, the value-head permutation (`perm`, `perm_at`, `perm_k`, `perm_v`, `perm_w`), the experts, and
   `repeatable` (not the Engram's layer).
3. Upload by fold: weights once (`recur_fold_bridge`), gates per pass (`recur_fold_pass`), LoRAs per pass
   (`recur_fold_lora`, all-zero B skipped), into device copies of `RecurGatedDev`/`RecurHistDev`/`RecurLoraDev`.
4. Step buffers per sub-batch: anchor, previous core exit, pass 0's exit (v3), plus Loop4-HC's history `1 + taps (T -
   1)` rows (taps: its mixer layers, the last one being the core exit), and `recur_bridge_scratch(n, ...)` floats.
5. Per-row Prompt-Split flags (`int32_t` a row) for `recur_hist`; LoopCD's RMS mode as the row width of `recur_cd`.
