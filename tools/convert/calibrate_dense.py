#!/usr/bin/env python3
"""On-device activation calibration wrapper for Osmos engine-wide dynamic dense quantization.

Runs `bin/bench/calibrate_dense` (or `bin/cuda/calibrate_dense`) on a diverse built-in
multi-domain calibration corpus (systems C/HIP, Python, mathematics, JSON tool calls,
structured reasoning, technical prose) or a user-provided `--text` file, writing a
100% llama.cpp-compatible GGUF v3 imatrix file for `--q5k-dense --calib <path>`.
"""

import argparse
import os
import subprocess
import sys
import tempfile

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Diverse multi-domain calibration blocks (repeated/varied to reach target chunk count when no --text is given).
BUILTIN_BLOCKS = [
    """/* Lock-free ring buffer and GPU stream quantization dispatch in C11. */
#include <stdint.h>
#include <stdatomic.h>
#include <stddef.h>

typedef struct {
    atomic_uint_fast64_t head;
    atomic_uint_fast64_t tail;
    uint32_t mask;
    uint32_t *slots;
} RingBuf;

static inline int ring_push(RingBuf *r, uint32_t item) {
    uint64_t h = atomic_load_explicit(&r->head, memory_order_relaxed);
    uint64_t t = atomic_load_explicit(&r->tail, memory_order_acquire);
    if (h - t > r->mask) return 0;
    r->slots[h & r->mask] = item;
    atomic_store_explicit(&r->head, h + 1, memory_order_release);
    return 1;
}

static inline int ring_pop(RingBuf *r, uint32_t *out) {
    uint64_t t = atomic_load_explicit(&r->tail, memory_order_relaxed);
    uint64_t h = atomic_load_explicit(&r->head, memory_order_acquire);
    if (t == h) return 0;
    *out = r->slots[t & r->mask];
    atomic_store_explicit(&r->tail, t + 1, memory_order_release);
    return 1;
}
""",
    """{"role": "assistant", "tool_calls": [{"id": "call_01", "type": "function", "function": {"name": "read_file", "arguments": "{\\"path\\": \\"/srv/app/config.yaml\\", \\"start_line\\": 1, \\"end_line\\": 120}"}}, {"id": "call_02", "type": "function", "function": {"name": "run_sql", "arguments": "{\\"query\\": \\"SELECT region, COUNT(*) AS orders, ROUND(SUM(amount_cents)/100.0, 2) AS revenue FROM invoices WHERE created_at >= '2026-01-01' GROUP BY region ORDER BY revenue DESC LIMIT 10;\\"}"}}]}
{"role": "tool", "tool_call_id": "call_01", "content": "server:\\n  host: 0.0.0.0\\n  port: 8080\\n  max_connections: 4096\\n  timeout_ms: 15000\\ncache:\\n  backend: lru\\n  capacity_mb: 512\\n"}
{"role": "tool", "tool_call_id": "call_02", "content": "[{\\"region\\": \\"us-east\\", \\"orders\\": 18422, \\"revenue\\": 914203.50}, {\\"region\\": \\"eu-west\\", \\"orders\\": 14109, \\"revenue\\": 702411.15}]"}
""",
    """Problem: Let A be a real symmetric n x n matrix with eigenvalues lambda_1 >= lambda_2 >= ... >= lambda_n > 0.
For an activation covariance diagonal w_j = E[x_j^2] > 0, minimizing the output MSE of a linear projection y = W x
under per-block affine quantization reduces to the weighted least squares problem:
  min_{s, m, q_j in {0..31}} sum_{j=0}^{31} w_j * (W_{i,j} - (s * q_j + m))^2.
Taking partial derivatives with respect to s and m yields the closed-form normal equations:
  s = (sum_w * sum_wx - sum_w_x * sum_wq) / D,
  m = (sum_wq2 * sum_w_x - sum_wq * sum_wx) / D,
where D = sum_w * sum_wq2 - sum_wq^2 > 0 whenever q is non-constant.
When activation channels exhibit heavy-tailed outliers (kurtosis >> 3), weighting by w_j = sqrt(E[x_j^2] + sigma^2)
concentrates quantization resolution on the salient columns without collapsing quiet channels to zero.
""",
    """def dijkstra_shortest_paths(graph: dict[str, list[tuple[str, float]]], start: str) -> dict[str, float]:
    import heapq
    dist = {start: 0.0}
    heap = [(0.0, start)]
    while heap:
        d, u = heapq.heappop(heap)
        if d > dist.get(u, float("inf")):
            continue
        for v, weight in graph.get(u, ()):
            nd = d + weight
            if nd < dist.get(v, float("inf")):
                dist[v] = nd
                heapq.heappush(heap, (nd, v))
    return dist


def merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:
    if not intervals:
        return []
    ordered = sorted(intervals)
    merged = [ordered[0]]
    for lo, hi in ordered[1:]:
        prev_lo, prev_hi = merged[-1]
        if lo <= prev_hi:
            merged[-1] = (prev_lo, max(prev_hi, hi))
        else:
            merged.append((lo, hi))
    return merged
""",
    """In modern memory-bandwidth-bound LLM inference, unified-memory APUs and discrete GPUs face distinct bottlenecks.
During single-stream autoregressive decoding, every generated token streams the full active weight footprint across
the memory bus once. Reducing dense attention, shared-MLP, and LM-head projections from BF16 (16 bits per weight) to
Q8_0 (8.50 bpw) or tiled Q5_K (5.625 bpw) nearly halves or thirds memory traffic and frees gigabytes of VRAM for
longer KV caches or higher expert residency. Crucially, hybrid architectures contain state-boundary matrices such as
SSM decay gates, conv projections, router weights, and recurrent delta-rule projections whose rounding errors compound
across thousands of steps; keeping those narrow state boundaries in source precision preserves long-context stability.
""",
    """User: Walk me through diagnosing a subtle memory leak in an asynchronous Linux C server using epoll and signalfd.
Assistant: Start by checking whether every accepted socket fd and per-connection state struct has a single unambiguous
owner across normal EOF, peer reset (ECONNRESET), idle timeout, and shutdown paths. Common failure modes include:
1. Closing an fd while a timer event or thread-pool callback still holds a raw pointer to the connection struct.
2. Forgetting to drain partial write queues on abrupt disconnect, leaking queued output buffers.
3. Unhandled short writes when sendmsg returns EAGAIN under TCP backpressure.
To verify deterministically, wrap allocator entry points in an accounting ledger, run the event loop under
AddressSanitizer and ThreadSanitizer with injected EAGAIN and mid-stream disconnects, and assert zero held bytes
after graceful drain.
""",
    """SELECT
    d.service_name,
    date_trunc('hour', e.observed_at) AS bucket,
    percentile_cont(0.50) WITHIN GROUP (ORDER BY e.latency_ms) AS p50_ms,
    percentile_cont(0.95) WITHIN GROUP (ORDER BY e.latency_ms) AS p95_ms,
    percentile_cont(0.99) WITHIN GROUP (ORDER BY e.latency_ms) AS p99_ms,
    SUM(CASE WHEN e.status_code >= 500 THEN 1 ELSE 0 END)::float / COUNT(*) AS err_rate
FROM telemetry_events e
JOIN service_directory d ON d.service_id = e.service_id
WHERE e.observed_at >= NOW() - INTERVAL '24 hours'
GROUP BY 1, 2
HAVING COUNT(*) >= 100
ORDER BY bucket DESC, p99_ms DESC;
""",
    """Historical note on numerical precision and reproducibility:
Floating-point addition is not associative: (a + b) + c can differ from a + (b + c) by multiple ULPs when operands
span several orders of magnitude. In GPU matrix multiplication, disabling implicit FMA contraction (-ffp-contract=off)
and fixing tile reduction order across prefill and decode ensures that chunked prompt processing produces bit-identical
activations regardless of how a conversation is split into batches. When paired with quantized weights, deterministic
rounding guarantees that cache hits, speculative verification, and resumed sessions remain 0-ULP consistent.
""",
]

# Held-out verification text (disjoint from BUILTIN_BLOCKS) covering code, math, JSON, and prose.
BUILTIN_VERIFY = """# Held-out verification passage (disjoint from calibration blocks)
The Raft consensus algorithm decomposes distributed replication into leader election, log replication, and safety.
Each server is in one of three states: leader, follower, or candidate. Time is divided into monotonically increasing
terms. If a follower receives no AppendEntries RPC before its randomized election timeout elapses, it increments its
current term, votes for itself, and issues RequestVote RPCs in parallel.

```python
def binary_search_left(xs: list[int], target: int) -> int:
    lo, hi = 0, len(xs)
    while lo < hi:
        mid = lo + ((hi - lo) >> 1)
        if xs[mid] < target:
            lo = mid + 1
        else:
            hi = mid
    return lo
```

Given a discrete probability distribution P and an approximating distribution Q over vocabulary V, the Kullback-Leibler
divergence D_KL(P || Q) = sum_{v in V} P(v) * (log P(v) - log Q(v)) is non-negative and equals zero if and only if
P(v) = Q(v) for all v with P(v) > 0. For language model quantization, mean D_KL below 0.005 nats typically corresponds
to >97% greedy top-1 token agreement and negligible downstream benchmark degradation.

{"tool": "schedule_job", "args": {"name": "nightly-backup", "cron": "0 3 * * *", "retention_days": 14, "compress": true}}
"""


def find_binary(explicit: str | None) -> str:
    if explicit:
        return explicit
    for rel in ("bin/bench/calibrate_dense", "bin/cuda/calibrate_dense"):
        p = os.path.join(REPO_ROOT, rel)
        if os.path.isfile(p) and os.access(p, os.X_OK):
            return p
    return os.path.join(REPO_ROOT, "bin/bench/calibrate_dense")


def build_builtin_corpus(target_chars: int) -> str:
    parts = []
    idx = 0
    total = 0
    while total < target_chars:
        blk = f"\n--- sample {idx + 1} ---\n" + BUILTIN_BLOCKS[idx % len(BUILTIN_BLOCKS)]
        parts.append(blk)
        total += len(blk)
        idx += 1
    return "".join(parts)


def main() -> int:
    ap = argparse.ArgumentParser(description="Calibrate Osmos dynamic dense quantization (imatrix GGUF v3).")
    ap.add_argument("--model", required=True, help="Path to model GGUF (first shard for sharded models).")
    ap.add_argument("--out", required=True, help="Output path for llama.cpp-compatible GGUF v3 imatrix.")
    ap.add_argument("--text", help="Optional UTF-8 corpus text file (default: built-in diverse corpus).")
    ap.add_argument("--tokens-file", help="Optional pre-tokenized comma/space-separated token IDs file.")
    ap.add_argument("--engram", help="Optional external Engram table GGUF.")
    ap.add_argument("--overlay", help="Optional overlay GGUF.")
    ap.add_argument("--lsa", help="Optional LSA map GGUF.")
    ap.add_argument("--picks", help="Optional MoE expert picks profile.")
    ap.add_argument("--budget", type=float, help="Expert cache budget in GiB (streaming MoE families).")
    ap.add_argument("--devices", help="Optional GPU device spec (single GPU for calibration, e.g. '0', '1', 'auto').")
    ap.add_argument("--chunk-len", type=int, default=512, help="Tokens per calibration chunk (default: 512).")
    ap.add_argument("--chunks", type=int, default=16, help="Number of calibration chunks (default: 16).")
    ap.add_argument("--head-tokens", type=int, default=64, help="Extra unprompted tokens for LM head stats (default: 64).")
    ap.add_argument("--no-int8", action="store_true", help="Disable int8/W4A8 fast path during calibration/verify.")
    ap.add_argument("--verify", action="store_true", help="Evaluate held-out KLD across base, q8, q5k, and q5k+calib.")
    ap.add_argument("--verify-text", help="Custom held-out UTF-8 text file for --verify.")
    ap.add_argument("--verify-len", type=int, default=256, help="Tokens to score in --verify (default: 256).")
    ap.add_argument("--verify-step", type=int, default=64, help="Batch step size in --verify (default: 64).")
    ap.add_argument("--compare-overlay", help="Optional static overlay GGUF to include in --verify A/B table.")
    ap.add_argument("--bin", dest="binary", help="Explicit path to calibrate_dense binary.")
    args = ap.parse_args()
    if args.text and args.tokens_file:
        ap.error("--text and --tokens-file are mutually exclusive")
    if args.chunk_len <= 0 or args.chunks <= 0 or args.head_tokens < 0:
        ap.error("--chunk-len and --chunks must be positive; --head-tokens must be >= 0")
    if args.verify_len < 2 or args.verify_step <= 0 or args.verify_step > 64:
        ap.error("--verify-len must be >= 2 and --verify-step must be in [1, 64]")

    binary = find_binary(args.binary)
    if not os.path.isfile(binary):
        sys.stderr.write(f"error: {binary} not found (build with `make calibrate-dense` or `make cuda-calibrate`)\n")
        return 1

    with tempfile.TemporaryDirectory(prefix="osmos_calib_") as tmp:
        text_path = args.text
        if not text_path and not args.tokens_file:
            # ~5 chars/token conservatively so built-in corpus covers requested chunks * chunk_len.
            corpus = build_builtin_corpus(max(80000, args.chunks * args.chunk_len * 6))
            text_path = os.path.join(tmp, "corpus.txt")
            with open(text_path, "w", encoding="utf-8") as f:
                f.write(corpus)

        verify_text = args.verify_text
        if args.verify and not verify_text:
            verify_text = os.path.join(tmp, "verify.txt")
            with open(verify_text, "w", encoding="utf-8") as f:
                f.write(BUILTIN_VERIFY)

        cmd = [
            binary,
            "--model", args.model,
            "--out", args.out,
            "--chunk-len", str(args.chunk_len),
            "--chunks", str(args.chunks),
            "--head-tokens", str(args.head_tokens),
        ]
        if args.tokens_file:
            cmd += ["--tokens-file", args.tokens_file]
        else:
            cmd += ["--text", text_path]
        if args.engram:
            cmd += ["--engram", args.engram]
        if args.overlay:
            cmd += ["--overlay", args.overlay]
        if args.lsa:
            cmd += ["--lsa", args.lsa]
        if args.picks:
            cmd += ["--picks", args.picks]
        if args.budget is not None:
            cmd += ["--budget", str(args.budget)]
        if args.devices:
            cmd += ["--devices", args.devices]
        if args.no_int8:
            cmd += ["--no-int8"]
        if verify_text:
            cmd += ["--verify-text", verify_text, "--verify-len", str(args.verify_len), "--verify-step", str(args.verify_step)]
        if args.compare_overlay:
            cmd += ["--compare-overlay", args.compare_overlay]

        return subprocess.call(cmd)


if __name__ == "__main__":
    raise SystemExit(main())
