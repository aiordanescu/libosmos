#!/usr/bin/env python3
"""Generate publication-grade light & dark PNG charts for README.md.

Usage:
    python3 tools/docs/make_charts.py

Outputs light and dark 200-DPI PNGs into docs/charts/ for GitHub <picture> embedding:
    - multi_stream_scaling-{light,dark}.png   (1 vs 4 vs 8 concurrent streams, all 12 packs)
    - depth_scaling-{light,dark}.png          (prompt processing & plain decode vs context depth)
    - session_speed-{light,dark}.png          (single-stream real coding session replay + DFlash2 markers)
    - quality_eval-{light,dark}.png           (HumanEval-164, GSM8K-100, Agent-Tool-20)
    - dflash2_scaling-{light,dark}.png        (Qwen4 DFlash2 vs inline MTP S=1..16 + draft latency L=1..16)
"""
import math
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl-osmos")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.ticker as ticker
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "docs" / "charts"

THEMES = {
    "light": {
        "bg": "#FFFFFF",
        "panel": "#F8FAFC",
        "fg": "#1F2328",
        "muted": "#57606A",
        "grid": "#E2E8F0",
        "spine": "#CBD5E1",
        "s1": "#3B82F6",       # Blue
        "s4": "#10B981",       # Emerald
        "s8": "#F59E0B",       # Amber
        "he": "#2563EB",       # Royal Blue
        "gsm": "#059669",      # Emerald
        "tool": "#D97706",     # Amber
        "models": {
            "osmos1.7b-q4": "#9333EA", # Vivid Violet (osmos1.7b Q4_0-QAT)
            "osmos1.7b-q8": "#6D28D9", # Deep Violet (osmos1.7b Q8_0)
            "osmos1.7b":  "#7C3AED",  # Violet
            "MiniCPM5":   "#DC2626",  # Crimson Red
            "Qwen4-GSQ":  "#0891B2",  # Vivid Cyan (GSQ-RCO)
            "Qwen4-Q4":   "#B45309",  # Rich Gold/Amber
            "osmos35b":   "#16A34A",  # Vivid Emerald-Green (osmos35b Q2_0-QAT)
            "Qwen4-FP8":  "#0D9488",  # Deep Teal (lossless FP8)
            "NemoChonk-Q5": "#0284C7", # Vivid Sky-Blue (NemoChonk-Nano 95B + Q5_K/Q5_KR overlay)
            "NemoChonk-Q8": "#0369A1", # Deep Cerulean (NemoChonk-Nano 95B + Q8_0 overlay)
            "NemoChonk":    "#4338CA", # Deep Royal Indigo (NemoChonk-Nano 95B lossless)
            "NemoFlash-Q5": "#1D4ED8", # Royal Cobalt (NemoChonk-Flash 422B + Q5_K/Q5_KR overlay)
            "Muse-Glimmer": "#0F766E", # Rich Pine-Teal (Muse-Glimmer-1.5 30B dense W4A8)
            "Ink2-Mini":  "#0284C7",  # Sky Blue
            "Qwen3.8":    "#059669",  # Emerald
            "DS-GSQ":     "#D97706",  # Warm Amber (DeepSeek GSQ-RCO Coder)
            "DS-1214-s":  "#E11D48",  # Vivid Rose-Crimson (DeepSeek-1214-s 128 GB flagship)
            "DS-1214-UD": "#BE185D",  # Deep Magenta (Unsloth DeepSeek-1214 UD-IQ1_M)
            "DS-1214":    "#9F1239",  # Deep Crimson (DeepSeek-1214 Q2-floor)
            "DS-1214-Q2XL": "#7C2D12", # Deep Rust-Umber (Unsloth DeepSeek-1214 UD-Q2_K_XL)
            "DeepSeek":   "#EA580C",  # Orange (DeepSeek-1017)
            "Hy4-flash":  "#DB2777",  # Rose
            "Ink2-Small": "#4F46E5",  # Indigo
            "DS-Lossless": "#9333EA", # Royal Purple (502 GB Lossless DeepSeek-1214)
        },
    },
    "dark": {
        "bg": "#0D1117",
        "panel": "#131922",
        "fg": "#E6EDF3",
        "muted": "#8B949E",
        "grid": "#242C38",
        "spine": "#30363D",
        "s1": "#60A5FA",       # Bright Blue
        "s4": "#34D399",       # Bright Emerald
        "s8": "#FBBF24",       # Bright Amber
        "he": "#60A5FA",
        "gsm": "#34D399",
        "tool": "#FBBF24",
        "models": {
            "osmos1.7b-q4": "#E879F9", # Bright Orchid-Violet (osmos1.7b Q4_0-QAT)
            "osmos1.7b-q8": "#A78BFA", # Soft Violet (osmos1.7b Q8_0)
            "osmos1.7b":  "#C084FC",  # Soft Violet
            "MiniCPM5":   "#F87171",  # Bright Coral Red
            "Qwen4-GSQ":  "#22D3EE",  # Bright Cyan (GSQ-RCO)
            "Qwen4-Q4":   "#FACC15",  # Bright Gold
            "osmos35b":   "#4ADE80",  # Bright Green (osmos35b Q2_0-QAT)
            "Qwen4-FP8":  "#2DD4BF",  # Bright Teal (lossless FP8)
            "NemoChonk-Q5": "#7DD3FC", # Bright Ice-Sky (NemoChonk-Nano 95B + Q5_K/Q5_KR overlay)
            "NemoChonk-Q8": "#38BDF8", # Vivid Cerulean (NemoChonk-Nano 95B + Q8_0 overlay)
            "NemoChonk":    "#818CF8", # Vivid Indigo (NemoChonk-Nano 95B lossless)
            "NemoFlash-Q5": "#60A5FA", # Bright Cobalt (NemoChonk-Flash 422B + Q5_K/Q5_KR overlay)
            "Muse-Glimmer": "#14B8A6", # Bright Pine-Teal (Muse-Glimmer-1.5 30B dense W4A8)
            "Ink2-Mini":  "#0EA5E9",  # Sky Cyan
            "Qwen3.8":    "#34D399",  # Mint Emerald
            "DS-GSQ":     "#F59E0B",  # Bright Amber (DeepSeek GSQ-RCO Coder)
            "DS-1214-s":  "#FB7185",  # Bright Rose-Coral (DeepSeek-1214-s 128 GB flagship)
            "DS-1214-UD": "#E879F9",  # Bright Fuchsia (Unsloth DeepSeek-1214 UD-IQ1_M)
            "DS-1214":    "#F43F5E",  # Vivid Rose (DeepSeek-1214 Q2-floor)
            "DS-1214-Q2XL": "#FDBA74", # Warm Peach-Amber (Unsloth DeepSeek-1214 UD-Q2_K_XL)
            "DeepSeek":   "#FB923C",  # Bright Orange (DeepSeek-1017)
            "Hy4-flash":  "#F472B6",  # Bright Rose
            "Ink2-Small": "#818CF8",  # Soft Indigo
            "DS-Lossless": "#A855F7", # Bright Purple (502 GB Lossless DeepSeek-1214)
        },
    },
}


def setup_rc(t):
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Liberation Sans"],
        "axes.edgecolor": t["spine"],
        "axes.facecolor": t["panel"],
        "figure.facecolor": t["bg"],
        "text.color": t["fg"],
        "axes.labelcolor": t["fg"],
        "xtick.color": t["fg"],
        "ytick.color": t["muted"],
        "grid.color": t["grid"],
        "grid.linewidth": 0.8,
        "axes.linewidth": 0.9,
    })


def style_ax(ax, t, grid_axis="y"):
    ax.set_facecolor(t["panel"])
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(t["spine"])
    ax.spines["bottom"].set_color(t["spine"])
    ax.grid(axis=grid_axis, linestyle="--", alpha=0.85, zorder=0)
    ax.set_axisbelow(True)


# ---------------------------------------------------------------------------
# Chart 1: Multi-Stream Decode Scaling (1 vs 4 vs 8 concurrent streams)
# ---------------------------------------------------------------------------
def make_multi_stream(mode):
    t = THEMES[mode]
    setup_rc(t)

    fig = plt.figure(figsize=(27.6, 5.6), dpi=200)
    gs = gridspec.GridSpec(1, 2, width_ratios=[17.5, 2.2], wspace=0.08)
    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1])

    # MoE & dense flagship models (drafted decode_bench.py, bit-exact across 1/4/8 streams)
    labels_f = [
        "Qwen4-GSQ\n35B GSQ · 32K",
        "osmos35b\n35B QAT · 32K",
        "Qwen4-Q4\n35B Q4 · 32K",
        "MiniCPM5\n15B · 32K",
        "Qwen4-FP8\n35B FP8 · 32K",
        "Muse-Glimmer\n30B Dense*",
        "NemoChonk Q8\n95B · 32K",
        "Qwen3.8\n177B · 32K*",
        "NemoChonk\n95B Lossless",
        "Ink2-Mini\n26B · 1M",
        "DS-GSQ\n192e · 32K",
        "DS-1214-s Q5\n768B · 32K",
        "DS-1214-UD\n768B · 32K",
        "DS-1017\n768B · 32K",
        "DS-1214\n768B Q2 · 32K",
        "Hy4-flash\n220B · 1M",
        "DS-1214 Q2XL\n200GB · 32K*",
        "Ink2-Small\n512K q8*",
        "DS-1214\n502GB Lossless*",
        "Nemo-Flash Q5\n422B Q5_KR*",
    ]
    s1_f = [145.5, 100.2, 100.5, 97.6, 63.9, 52.2, 48.1, 48.0, 39.3, 35.2, 30.5, 30.3, 27.6, 25.7, 20.8, 15.2, 16.0, 13.6, 8.3, 9.6]
    s4_f = [272.8, 246.0, 219.6, 193.8, 159.9, 122.8, 99.1, 92.5, 87.1, 73.9, 61.5, 53.7, 48.8, 49.4, 41.6, 44.7, 30.9, 28.9, 12.4, 11.6]
    s8_f = [355.3, 328.9, 295.3, 252.2, 213.0, 167.1, 130.0, 124.6, 110.6, 99.4, 74.4, 70.7, 65.4, 63.4, 55.4, 54.3, 31.2, 24.7, 8.2, 0.0]

    x = np.arange(len(labels_f))
    w = 0.26
    b1 = ax1.bar(x - w, s1_f, width=w, color=t["s1"], label="1 stream", zorder=3, edgecolor="none")
    b4 = ax1.bar(x,     s4_f, width=w, color=t["s4"], label="4 streams", zorder=3, edgecolor="none")
    b8 = ax1.bar(x + w, s8_f, width=w, color=t["s8"], label="8 streams", zorder=3, edgecolor="none")

    style_ax(ax1, t, "y")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels_f, fontsize=7.6, fontweight="medium")
    ax1.set_ylabel("Aggregate Decode Throughput (tok/s)", fontsize=10, fontweight="semibold", labelpad=8)
    ax1.set_ylim(0, 404)
    ax1.set_title("MoE & Dense Flagship Models (Speculative Drafted)", fontsize=10.5, fontweight="semibold", pad=10, color=t["fg"])

    for bars in (b1, b4, b8):
        for bar in bars:
            h = bar.get_height()
            if h <= 0:
                continue
            ax1.text(
                bar.get_x() + bar.get_width() / 2, h + 4.0,
                f"{h:.1f}", ha="center", va="bottom",
                fontsize=6.7, fontweight="semibold", color=t["fg"],
            )

    # Compact helpers (osmos1.7b-q4 & osmos1.7b-q8 plain decode_bench.py)
    x2 = np.array([0.0, 1.0])
    w2 = 0.255
    c1 = ax2.bar(x2 - w2, [161.8, 106.9], width=w2, color=t["s1"], zorder=3)
    c4 = ax2.bar(x2,      [560.0, 374.5], width=w2, color=t["s4"], zorder=3)
    c8 = ax2.bar(x2 + w2, [750.7, 617.0], width=w2, color=t["s8"], zorder=3)

    style_ax(ax2, t, "y")
    ax2.set_xticks([0.0, 1.0])
    ax2.set_xticklabels(["osmos1.7b-q4\n1.7B · plain", "osmos1.7b-q8\n1.7B · plain"], fontsize=8.8, fontweight="medium")
    ax2.set_xlim(-0.55, 1.55)
    ax2.set_ylim(0, 820)
    ax2.set_title("Compact Helpers", fontsize=10.5, fontweight="semibold", pad=10, color=t["fg"])

    for bars in (c1, c4, c8):
        for bar in bars:
            h = bar.get_height()
            ax2.text(
                bar.get_x() + bar.get_width() / 2, h + 10,
                f"{h:.0f}", ha="center", va="bottom",
                fontsize=7.8, fontweight="semibold", color=t["fg"],
            )

    fig.suptitle(
        "Multi-Stream Decode Scaling: 1 vs 4 vs 8 Concurrent Streams",
        fontsize=13.5, fontweight="bold", y=0.975, color=t["fg"],
    )
    fig.legend(
        handles=[b1, b4, b8],
        labels=["1 stream", "4 streams", "8 streams"],
        loc="upper center", bbox_to_anchor=(0.5, 0.915),
        ncol=3, frameon=False, fontsize=9.8, handlelength=1.4, columnspacing=2.0,
    )
    fig.text(
        0.5, 0.015,
        "AMD Strix Halo 128 GB (performance) · osmos v0.34.1 · decode_bench.py (2K prompt / 128 decode, shipped defaults, 0 hash diffs)  ·  "
        "*Muse-Glimmer (30B dense W4A8, FQ4 DFlash2 B=16): 134.5 clean S=8 (99.4 plain S=8); Qwen3.8 @ 512K S=4 reaches 101.8 clean; Ink2-Small & DS-1214 Lossless peak at S=4; Nemo-Flash Q5 measured S=1/2/4",
        ha="center", va="bottom", fontsize=7.2, color=t["muted"],
    )

    fig.subplots_adjust(left=0.065, right=0.985, top=0.78, bottom=0.145)
    fig.savefig(OUT_DIR / f"multi_stream_scaling-{mode}.png", dpi=200, facecolor=t["bg"])
    plt.close(fig)


# ---------------------------------------------------------------------------
# Chart 2: Prompt Processing & Decode Speed Across Context Depth (4K -> 1M)
# ---------------------------------------------------------------------------
def make_depth_scaling(mode):
    t = THEMES[mode]
    setup_rc(t)

    # Uniform v0.30.1 depth sweep across all installed packs (performance mode; Qwen3.8/Hy4/Ink2-Small from v0.29.x)
    d_base = [4, 16, 32, 64, 128]  # K tokens

    pp_v22 = {
        "osmos1.7b-q4": ([4, 16, 32, 64, 128, 256, 508], [8624.0, 7433.2, 7064.6, 6571.4, 6079.9, 5639.6, 5239.2]),
        "osmos1.7b-q8": ([4, 16, 32, 64, 128, 256, 508], [8657.9, 7429.4, 7002.7, 6550.8, 6153.6, 5767.1, 5318.7]),
        "MiniCPM5":   (d_base, [4440.4, 3358.2, 2523.0, 1668.2, 973.9]),
        "osmos35b":   (d_base, [2630.2, 2599.2, 2575.8, 2508.1, 2405.1]),
        "Qwen4-FP8":  (d_base, [2410.1, 2411.8, 2380.3, 2329.3, 2238.5]),
        "Qwen4-GSQ":  (d_base, [2351.9, 2316.4, 2297.3, 2250.3, 2150.3]),
        "Qwen4-Q4":   (d_base, [2301.9, 2277.5, 2247.4, 2204.4, 2120.7]),
        "Ink2-Mini":  (d_base, [1516.4, 1548.4, 1476.9, 1336.0, 1094.8]),
        "NemoChonk-Q8": (d_base, [2017.9, 1996.8, 1964.7, 1897.9, 1751.1]),
        "Qwen3.8":    (d_base, [1320.2, 1312.2, 1297.9, 1273.1, 1230.7]),
        "Hy4-flash":  (d_base, [657.5,  643.0,  646.2,  635.4,  612.7]),
        "DS-1214-s":  (d_base, [182.7,  464.1,  594.7,  651.7,  636.9]),
        "DeepSeek":   (d_base, [159.0,  402.5,  531.0,  609.8,  591.9]),
        "Muse-Glimmer": (d_base, [612.8, 574.7, 542.6, 493.6, 412.5]),
        "Ink2-Small": (d_base, [388.2,  392.5,  383.7,  365.4,  318.1]),
    }

    # Measured full-prompt 0->D endpoints (Qwen4 256K/512K/1M v0.30.1; 508K-1M prior endpoints)
    pp_ext = {
        "MiniCPM5":   ([128, 256],            [973.9,  532.5]),
        "osmos35b":   ([128, 256, 512, 1024], [2405.1, 2153.8, 1846.6, 1433.1]),
        "Qwen4-FP8":  ([128, 256, 512, 1024], [2238.5, 2053.1, 1760.2, 1379.4]),
        "Qwen4-GSQ":  ([128, 256, 512, 1024], [2150.3, 1952.2, 1699.5, 1340.5]),
        "Qwen4-Q4":   ([128, 256, 512, 1024], [2120.7, 1929.4, 1701.8, 1333.6]),
        "Ink2-Mini":  ([128, 256, 512],       [1094.8, 811.9,  522.9]),
        "NemoChonk-Q8": ([128, 256, 512, 1024], [1751.1, 1493.7, 1093.3, 707.2]),
        "Qwen3.8":    ([128, 508],            [1230.7, 639.4]),
        "DS-1214-s":  ([128, 256],            [636.9,  570.7]),
        "Hy4-flash":  ([128, 1014],           [612.7,  406.6]),
        "DeepSeek":   ([128, 1013],           [591.9,  285.4]),
        "Muse-Glimmer": ([128, 256, 340],     [412.5,  329.4,  291.0]),
        "Ink2-Small": ([128, 256],            [318.1,  266.8]),
    }

    # Uniform plain single-stream decode vs depth (zero draft-text acceptance noise)
    dec_v22 = {
        "osmos1.7b-q4": ([4, 16, 32, 64, 128, 256, 508], [157.37, 150.37, 149.81, 147.10, 142.67, 137.24, 127.48]),
        "osmos1.7b-q8": ([4, 16, 32, 64, 128, 256, 508], [105.90, 102.55, 102.10, 101.28, 99.31, 96.89, 91.85]),
        "MiniCPM5":   (d_base, [68.40, 63.23, 58.33, 49.63, 37.69]),
        "Qwen4-GSQ":  (d_base, [54.83, 54.02, 54.86, 53.36, 50.47]),
        "osmos35b":   (d_base, [51.13, 50.52, 50.76, 49.47, 47.14]),
        "Qwen4-Q4":   (d_base, [47.25, 47.27, 47.08, 46.47, 44.53]),
        "Qwen4-FP8":  (d_base, [29.84, 29.59, 29.57, 29.23, 28.50]),
        "NemoChonk-Q8": (d_base, [34.73, 34.60, 34.30, 33.59, 32.42]),
        "Qwen3.8":    (d_base, [31.05, 30.86, 30.57, 30.20, 28.91]),
        "Ink2-Mini":  (d_base, [28.85, 27.59, 26.24, 23.68, 19.76]),
        "Ink2-Small": (d_base, [22.64, 22.06, 21.15, 19.67, 17.23]),
        "DeepSeek":   (d_base, [20.25, 19.96, 19.83, 19.66, 19.52]),
        "Hy4-flash":  (d_base, [18.60, 18.50, 18.15, 18.16, 17.94]),
        "DS-1214-s":  (d_base, [18.20, 17.24, 17.88, 18.19, 18.15]),
        "Muse-Glimmer": (d_base, [13.71, 13.57, 13.52, 13.05, 12.97]),
    }
    dec_ext = {
        "MiniCPM5":   ([128, 256],            [37.69, 26.46]),
        "Qwen4-GSQ":  ([128, 256, 512, 1024], [50.47, 46.89, 41.81, 35.72]),
        "osmos35b":   ([128, 256, 512, 1024], [47.14, 43.89, 39.33, 33.94]),
        "Qwen4-Q4":   ([128, 256, 512, 1024], [44.53, 42.12, 38.44, 33.63]),
        "Qwen4-FP8":  ([128, 256, 512, 1024], [28.50, 27.27, 25.52, 23.09]),
        "NemoChonk-Q8": ([128, 256, 512, 1024], [32.42, 31.10, 29.18, 25.87]),
        "Ink2-Mini":  ([128, 256],            [19.76, 14.91]),
        "DS-1214-s":  ([128, 256],            [18.15, 17.00]),
        "Muse-Glimmer": ([128, 256, 340],     [12.97, 12.30, 12.18]),
    }

    fig = plt.figure(figsize=(15.0, 6.2), dpi=200)
    outer = gridspec.GridSpec(1, 2, width_ratios=[1.10, 1.0], wspace=0.20)

    # Left panel: Prompt Processing (4K -> 1M, log y)
    ax_pp = fig.add_subplot(outer[0])
    style_ax(ax_pp, t, "both")
    ax_pp.set_xscale("log", base=2)
    ax_pp.set_yscale("log")

    order = ["osmos1.7b-q4", "osmos1.7b-q8", "MiniCPM5", "osmos35b", "Qwen4-GSQ", "Qwen4-Q4", "Qwen4-FP8", "NemoChonk-Q8", "Ink2-Mini", "Qwen3.8", "DS-1214-s", "Hy4-flash", "DeepSeek", "Muse-Glimmer", "Ink2-Small"]
    legend_labels = ["DS-1017" if n == "DeepSeek" else ("DS-1214-s Q5" if n == "DS-1214-s" else n) for n in order]
    markers = {
        "osmos1.7b-q4": "o", "osmos1.7b-q8": "8", "MiniCPM5": "X", "osmos35b": "h", "Qwen4-GSQ": "p", "Qwen4-Q4": "*", "Qwen4-FP8": "d", "NemoChonk-Q8": "D", "Ink2-Mini": "s",
        "Qwen3.8": "^", "DS-1214-s": "H", "Hy4-flash": "v", "DeepSeek": "<", "Muse-Glimmer": ">", "Ink2-Small": "P",
    }

    handles = []
    for name in order:
        col = t["models"][name]
        xs, ys = pp_v22[name]
        ln, = ax_pp.plot(
            xs, ys, color=col, linewidth=2.2, marker=markers[name], markersize=5.8,
            label=name, zorder=6 if name == "osmos35b" else (5 if name in ("Qwen4-FP8", "Qwen4-GSQ") else 4),
        )
        handles.append(ln)
        if name in pp_ext:
            ex, ey = pp_ext[name]
            ax_pp.plot(
                ex, ey, color=col, linewidth=1.8, linestyle="--", alpha=0.85, zorder=3,
            )
            ax_pp.plot(
                ex[1:], ey[1:], color=col, linestyle="none",
                marker=markers[name], markersize=5.8,
                markerfacecolor=t["panel"], markeredgewidth=1.7, zorder=6 if name == "osmos35b" else (5 if name in ("Qwen4-FP8", "Qwen4-GSQ") else 4),
            )

    # End-of-line value tags on left panel (hand-tuned offsets for zero collisions)
    pp_tags = {
        "osmos1.7b-q8": (508,  5318.7, "5,319 (q8)",      (6, 6)),
        "osmos1.7b-q4": (508,  5239.2, "5,239 (q4)",      (6, -6)),
        "MiniCPM5":   (256,  532.5,  "533",              (6, -7)),
        "DS-1214-s":  (256,  570.7,  "571",              (6, 5)),
        "osmos35b":   (1024, 1433.1, "1,433 (osmos35b)", (6, 13)),
        "Qwen4-FP8":  (1024, 1379.4, "1,379 (FP8)",      (6, 4)),
        "Qwen4-GSQ":  (1024, 1340.5, "1,341 (GSQ)",      (6, -5)),
        "Qwen4-Q4":   (1024, 1333.6, "1,334 (Q4)",       (6, -14)),
        "NemoChonk-Q8": (1024, 707.2, "707 (NemoChonk)", (6, 0)),
        "Ink2-Mini":  (512,  522.9,  "523",              (6, -2)),
        "Qwen3.8":    (508,  639.4,  "639",              (6, 2)),
        "Hy4-flash":  (1014, 406.6,  "407",              (6, 0)),
        "DeepSeek":   (1013, 285.4,  "285",              (6, -1)),
        "Muse-Glimmer": (340, 291.0, "291 (Muse)",       (6, -1)),
        "Ink2-Small": (256,  266.8,  "267 (Ink2-S)",     (6, -10)),
    }
    for name, (px, py, txt, (dx, dy)) in pp_tags.items():
        ax_pp.annotate(
            txt, xy=(px, py), xytext=(dx, dy), textcoords="offset points",
            fontsize=8.0, fontweight="semibold", color=t["models"][name], va="center", ha="left",
        )

    ax_pp.set_xticks([4, 16, 32, 64, 128, 256, 512, 1024])
    ax_pp.set_xticklabels(["4K", "16K", "32K", "64K", "128K", "256K", "512K", "1M"], fontsize=8.8)
    ax_pp.xaxis.set_minor_locator(ticker.NullLocator())
    ax_pp.set_xlim(3.3, 4200)

    yt = [150, 250, 400, 600, 1000, 2000, 4000, 8000]
    ax_pp.set_yticks(yt)
    ax_pp.set_yticklabels(["150", "250", "400", "600", "1K", "2K", "4K", "8K"], fontsize=8.8)
    ax_pp.yaxis.set_minor_locator(ticker.NullLocator())
    ax_pp.set_ylim(140, 11500)
    ax_pp.set_xlabel("Context Depth (tokens)", fontsize=9.8, fontweight="semibold", labelpad=6)
    ax_pp.set_ylabel("Prompt Prefill Speed (tok/s, log scale)", fontsize=9.8, fontweight="semibold", labelpad=6)
    ax_pp.set_title("Prompt Processing vs Context Depth (0 → D)", fontsize=10.8, fontweight="semibold", pad=10)

    # Subtle callout for cold 4K SSD Engram warmup on DeepSeek
    ax_pp.annotate(
        "cold 4K SSD\nEngram warmup",
        xy=(4, 190.6), xytext=(11, 185),
        fontsize=7.4, color=t["muted"], va="center",
        arrowprops=dict(arrowstyle="->", color=t["muted"], lw=0.8, shrinkA=2, shrinkB=4),
    )

    # Right panel: Single-Stream Plain Decode Speed vs Context Depth (4K -> 256K, log y)
    ax_dec = fig.add_subplot(outer[1])
    style_ax(ax_dec, t, "both")
    ax_dec.set_xscale("log", base=2)
    ax_dec.set_yscale("log")

    for name in order:
        col = t["models"][name]
        xs, ys = dec_v22[name]
        ax_dec.plot(xs, ys, color=col, linewidth=2.3, marker=markers[name], markersize=5.8, zorder=4)
        if name in dec_ext:
            ex, ey = dec_ext[name]
            ax_dec.plot(ex, ey, color=col, linewidth=1.8, linestyle="--", alpha=0.85, zorder=3)
            ax_dec.plot(
                ex[1:], ey[1:], color=col, linestyle="none",
                marker=markers[name], markersize=5.8,
                markerfacecolor=t["panel"], markeredgewidth=1.7, zorder=4,
            )

    # Clean non-overlapping value tags on right panel (4K -> 1M)
    ax_dec.annotate(
        "157.4", xy=(4, 157.37), xytext=(0, 7), textcoords="offset points",
        fontsize=7.8, fontweight="semibold", color=t["models"]["osmos1.7b-q4"], ha="center",
    )
    ax_dec.annotate(
        "127.5 @ 508K (q4)", xy=(508, 127.48), xytext=(6, 0), textcoords="offset points",
        fontsize=8.0, fontweight="semibold", color=t["models"]["osmos1.7b-q4"], va="center",
    )
    ax_dec.annotate(
        "105.9", xy=(4, 105.90), xytext=(0, 7), textcoords="offset points",
        fontsize=7.8, fontweight="semibold", color=t["models"]["osmos1.7b-q8"], ha="center",
    )
    ax_dec.annotate(
        "91.9 @ 508K (q8)", xy=(508, 91.85), xytext=(6, 0), textcoords="offset points",
        fontsize=8.0, fontweight="semibold", color=t["models"]["osmos1.7b-q8"], va="center",
    )
    ax_dec.annotate(
        "68.4", xy=(4, 68.40), xytext=(0, 7), textcoords="offset points",
        fontsize=7.8, fontweight="semibold", color=t["models"]["MiniCPM5"], ha="center",
    )
    ax_dec.annotate(
        "54.8", xy=(4, 54.83), xytext=(-2, 7), textcoords="offset points",
        fontsize=7.8, fontweight="semibold", color=t["models"]["Qwen4-GSQ"], ha="center",
    )
    ax_dec.annotate(
        "35.7 @ 1M (GSQ)", xy=(1024, 35.72), xytext=(6, 13), textcoords="offset points",
        fontsize=8.0, fontweight="semibold", color=t["models"]["Qwen4-GSQ"], va="center",
    )
    ax_dec.annotate(
        "33.9 @ 1M (o35b)", xy=(1024, 33.94), xytext=(6, 1), textcoords="offset points",
        fontsize=8.0, fontweight="semibold", color=t["models"]["osmos35b"], va="center",
    )
    ax_dec.annotate(
        "47.3", xy=(4, 47.25), xytext=(0, -12), textcoords="offset points",
        fontsize=7.8, fontweight="semibold", color=t["models"]["Qwen4-Q4"], ha="center",
    )
    ax_dec.annotate(
        "33.6 @ 1M (Q4)", xy=(1024, 33.63), xytext=(6, -12), textcoords="offset points",
        fontsize=8.0, fontweight="semibold", color=t["models"]["Qwen4-Q4"], va="center",
    )
    ax_dec.annotate(
        "25.9 @ 1M (Nemo)", xy=(1024, 25.87), xytext=(6, 4), textcoords="offset points",
        fontsize=8.0, fontweight="semibold", color=t["models"]["NemoChonk-Q8"], va="center",
    )
    ax_dec.annotate(
        "23.1 @ 1M (FP8)", xy=(1024, 23.09), xytext=(6, -6), textcoords="offset points",
        fontsize=8.0, fontweight="semibold", color=t["models"]["Qwen4-FP8"], va="center",
    )
    ax_dec.annotate(
        "26.5 @ 256K", xy=(256, 26.46), xytext=(360, 21.2), textcoords="data",
        fontsize=7.8, fontweight="semibold", color=t["models"]["MiniCPM5"], ha="left", va="center",
        arrowprops=dict(arrowstyle="-", color=t["models"]["MiniCPM5"], lw=0.7, alpha=0.65, shrinkA=2, shrinkB=3),
    )
    ax_dec.annotate(
        "28.9 (−7%)", xy=(128, 28.91), xytext=(148, 23.8), textcoords="data",
        fontsize=7.8, fontweight="semibold", color=t["models"]["Qwen3.8"], ha="left", va="center",
        arrowprops=dict(arrowstyle="-", color=t["models"]["Qwen3.8"], lw=0.7, alpha=0.65, shrinkA=2, shrinkB=3),
    )
    ax_dec.annotate(
        "19.5 (−4%)", xy=(128, 19.52), xytext=(155, 20.8), textcoords="data",
        fontsize=7.8, fontweight="semibold", color=t["models"]["DeepSeek"], va="center", ha="left",
        arrowprops=dict(arrowstyle="-", color=t["models"]["DeepSeek"], lw=0.8, alpha=0.65, shrinkA=2, shrinkB=3),
    )
    ax_dec.annotate(
        "17.9 (−4%)", xy=(128, 17.94), xytext=(155, 18.4), textcoords="data",
        fontsize=7.8, fontweight="semibold", color=t["models"]["Hy4-flash"], va="center", ha="left",
        arrowprops=dict(arrowstyle="-", color=t["models"]["Hy4-flash"], lw=0.8, alpha=0.65, shrinkA=2, shrinkB=3),
    )
    ax_dec.annotate(
        "17.0 @ 256K (DS-1214-s Q5)", xy=(256, 17.00), xytext=(320, 16.5), textcoords="data",
        fontsize=7.8, fontweight="semibold", color=t["models"]["DS-1214-s"], va="center", ha="left",
        arrowprops=dict(arrowstyle="-", color=t["models"]["DS-1214-s"], lw=0.8, alpha=0.75, shrinkA=2, shrinkB=3),
    )
    ax_dec.annotate(
        "14.9 @ 256K (Ink2-Mini)", xy=(256, 14.91), xytext=(320, 13.7), textcoords="data",
        fontsize=7.8, fontweight="semibold", color=t["models"]["Ink2-Mini"], va="center", ha="left",
        arrowprops=dict(arrowstyle="-", color=t["models"]["Ink2-Mini"], lw=0.8, alpha=0.75, shrinkA=2, shrinkB=3),
    )
    ax_dec.annotate(
        "12.2 @ 340K (Muse · −5.4% @ 128K)", xy=(340, 12.18), xytext=(420, 11.4), textcoords="data",
        fontsize=7.8, fontweight="semibold", color=t["models"]["Muse-Glimmer"], va="center", ha="left",
        arrowprops=dict(arrowstyle="-", color=t["models"]["Muse-Glimmer"], lw=0.8, alpha=0.75, shrinkA=2, shrinkB=3),
    )

    yt_dec = [10, 15, 20, 30, 40, 60, 80, 100, 150]
    ax_dec.set_yticks(yt_dec)
    ax_dec.set_yticklabels(["10", "15", "20", "30", "40", "60", "80", "100", "150"], fontsize=8.8)
    ax_dec.yaxis.set_minor_locator(ticker.NullLocator())
    ax_dec.set_ylim(9.4, 195)
    ax_dec.set_xticks([4, 16, 32, 64, 128, 256, 512, 1024])
    ax_dec.set_xticklabels(["4K", "16K", "32K", "64K", "128K", "256K", "512K", "1M"], fontsize=8.8)
    ax_dec.xaxis.set_minor_locator(ticker.NullLocator())
    ax_dec.set_xlim(3.3, 5200)
    ax_dec.set_xlabel("Context Depth (tokens)", fontsize=9.8, fontweight="semibold", labelpad=6)
    ax_dec.set_ylabel("Plain Decode Speed (tok/s, log scale)", fontsize=9.8, fontweight="semibold", labelpad=6)
    ax_dec.set_title("Single-Stream Plain Decode vs Context Depth", fontsize=10.8, fontweight="semibold", pad=10)

    fig.suptitle(
        "Context-Depth Scaling: Prompt Processing & Decode Speed (4K → 1M)",
        fontsize=13.5, fontweight="bold", y=0.975, color=t["fg"],
    )
    fig.legend(
        handles=handles, labels=legend_labels,
        loc="upper center", bbox_to_anchor=(0.5, 0.928),
        ncol=8, frameon=False, fontsize=7.8, handlelength=1.4, columnspacing=0.9,
    )
    fig.text(
        0.5, 0.014,
        "Solid lines: uniform osmos sweep (4K–128K; 4K–508K for osmos1.7b-q4/q8 v0.31.1, shipped KV/budget; performance mode)  ·  "
        "Dashed: 256K–1M endpoints (Qwen4 512K & 1M v0.30.1; NemoChonk-Q8 4K–1M v0.32.1; Muse-Glimmer 4K–340K v0.34.1)\n"
        "Plain decode isolates per-architecture KV scaling without draft acceptance variance (see table below for drafted decode)",
        ha="center", va="bottom", fontsize=7.5, color=t["muted"], linespacing=1.4,
    )

    fig.subplots_adjust(left=0.058, right=0.985, top=0.775, bottom=0.165)
    fig.savefig(OUT_DIR / f"depth_scaling-{mode}.png", dpi=200, facecolor=t["bg"])
    plt.close(fig)


# ---------------------------------------------------------------------------
# Chart 3: Single-Stream Coding Session Decode Speed
# ---------------------------------------------------------------------------
def make_session_speed(mode):
    t = THEMES[mode]
    setup_rc(t)

    fig, ax = plt.subplots(figsize=(14.8, 9.7), dpi=200)
    style_ax(ax, t, "x")

    # (label, color_key, speed, dflash2_speed_or_None, note)
    rows = [
        ("osmos1.7b-q4 (1.7B)", "osmos1.7b-q4", 301.8, None, "301.8 tok/s  ·  512K · Q4_0-QAT · DFlash2 (302.4 greedy · 5.4 s · 7.5 GiB)"),
        ("osmos1.7b-q8 (1.7B)", "osmos1.7b-q8", 236.5, None, "236.5 tok/s  ·  512K · Q8_0 · DFlash2 (244.0 greedy · 6.1 s · 8.1 GiB)"),
        ("Qwen4-GSQ (35B)",   "Qwen4-GSQ",  137.1, 96.0, "137.1 tok/s  ·  1M · inline MTP (154.2 greedy · 20.3 GiB)  |  --dflash2: 96.0"),
        ("Qwen4-Q4 (35B)",    "Qwen4-Q4",   124.6, 77.4, "124.6 tok/s  ·  1M · inline MTP (129.1 greedy · 20.4 GiB)  |  --dflash2: 77.4"),
        ("osmos35b (35B)",    "osmos35b",   113.2, 86.8, "113.2 tok/s  ·  1M · Q2 QAT · MTP (133.6 greedy · 20.8 GiB)  |  --dflash2: 86.8"),
        ("Ink2-Mini (26B)",   "Ink2-Mini",   90.9, None, "90.9 tok/s   ·  1M · T=1.0 (91.0 greedy) · 23.3 s · q8 KV · drafted"),
        ("Muse-Glimmer (30B)","Muse-Glimmer",90.4, None, "90.4 tok/s   ·  1M · 30B dense W4A8 · FQ4 DFlash2 (106.0 greedy · 13.7 plain · 36.3 s · 23.1 GiB)"),
        ("Qwen4-FP8 (35B)",   "Qwen4-FP8",   82.3, 53.5, "82.3 tok/s   ·  1M · lossless FP8 · MTP (85.9 greedy · 22.7 GiB)  |  --dflash2: 53.5"),
        ("MiniCPM5 (15B)",    "MiniCPM5",    76.3, None, "76.3 tok/s   ·  512K · T=1.0 · Q8_0 · DSpark"),
        ("Qwen3.8 (177B)",    "Qwen3.8",     72.9, None, "72.9 tok/s   ·  512K · 100% resident · MTP"),
        ("NemoChonk Q8 (95B)","NemoChonk-Q8",64.8, None, "64.8 tok/s   ·  1M · --q8-dense · 35.6 plain · 20.4 s · 59.8 GiB · MTP"),
        ("NemoChonk (95B)",   "NemoChonk",   48.8, None, "48.8 tok/s   ·  1M · lossless MXFP4+MXFP8 · 25.3 plain · 24.5 s · 62.4 GiB · MTP"),
        ("DS-GSQ (Coder)",    "DS-GSQ",      48.3, None, "48.3 tok/s   ·  1M · 192e all-resident (50.5 greedy) · DSpark"),
        ("DS-1214-s Q5 (768B)","DS-1214-s",  48.1, None, "48.1 tok/s   ·  1M · --q5k-dense · greedy (39.2 sampled; 63.2 s) · 17.3 GiB · DSpark"),
        ("DS-1214-UD (768B)", "DS-1214-UD",  43.0, None, "43.0 tok/s   ·  1M · Unsloth UD-IQ1_M · greedy (39.1 sampled; 44.4 Q5) · DSpark"),
        ("DS-1017 (768B)",    "DeepSeek",    41.5, None, "41.5 tok/s   ·  1M · greedy (40.4 sampled) · DSpark"),
        ("DS-1214 (768B)",    "DS-1214",     39.5, None, "39.5 tok/s   ·  1M · Q2 floor · greedy (30.0 sampled; 35.9 Q5) · DSpark"),
        ("Hy4-flash (220B)",  "Hy4-flash",   36.0, None, "36.0 tok/s   ·  1M · DFly2 drafter"),
        ("Ink2-Small (512K)", "Ink2-Small",  36.0, None, "36.0 tok/s   ·  512K · T=1.0 · q8 KV · drafted"),
        ("DS-1214 Q2XL (768B)","DS-1214-Q2XL",29.2, None, "29.2 tok/s   ·  1M · 200 GB UD-Q2_K_XL · greedy (26.9 T=1.0; 34.3 Q5) · DSpark"),
        ("DS-1214 Lossless",  "DS-Lossless", 13.6, None, "13.6 tok/s   ·  1M · 502 GB MXFP4+MXFP8 · greedy (12.0 T=1.0 / 12.3 T=0.6; 15.2 Q5) · DSpark"),
        ("Nemo-Flash Q5 (422B)","NemoFlash-Q5",11.7, None, "11.7 tok/s   ·  1M · 24B active · --q5k-dense Q5_KR (9.9 Q8 · 6.8 lossless) · 171.2 s · MTP"),
    ]
    packs = [r[0] for r in rows]
    colors = [t["models"][r[1]] for r in rows]
    speeds = [r[2] for r in rows]
    df2_speeds = [r[3] for r in rows]
    notes = [r[4] for r in rows]

    y = np.arange(len(packs))[::-1]
    bars = ax.barh(y, speeds, height=0.62, color=colors, zorder=3, edgecolor="none")

    # Overlay crisp diamond marker for opt-in --dflash2 on the 3 Qwen4 rows
    df2_y = [yi for yi, ds in zip(y, df2_speeds) if ds is not None]
    df2_x = [ds for ds in df2_speeds if ds is not None]
    ax.scatter(
        df2_x, df2_y, marker="D", s=44,
        facecolor=t["bg"], edgecolor=t["fg"], linewidth=1.6, zorder=5,
        label="Opt-in --dflash2 (greedy, 8/8 bit-exact, −1.1–1.5 GiB VRAM)",
    )

    ax.set_yticks(y)
    ax.set_yticklabels(packs, fontsize=9.3, fontweight="semibold")
    ax.set_xlim(0, 620)
    ax.set_xlabel("Median Decode Speed (tok/s)", fontsize=10, fontweight="semibold", labelpad=7)
    ax.set_title(
        "Single-Stream Coding Session Decode Speed (osmos-api Replay)",
        fontsize=12.8, fontweight="bold", pad=12, color=t["fg"],
    )
    ax.legend(loc="lower right", frameon=True, facecolor=t["bg"], edgecolor=t["spine"], fontsize=8.1)

    for bar, note, df2 in zip(bars, notes, df2_speeds):
        bw = bar.get_width()
        w = max(bw, df2 or 0)
        pad = 7.0 if (df2 is not None and df2 > bw) else 5.0
        ax.text(
            w + pad, bar.get_y() + bar.get_height() / 2,
            note, va="center", ha="left", fontsize=8.0, fontweight="medium", color=t["fg"],
        )

    fig.text(
        0.5, 0.018,
        "osmos v0.34.1 · tools/serve/session_bench.py --fast · real multi-turn rig coding session · 100% drafted == plain == --dflash2 bit-exact, 0 loops",
        ha="center", va="bottom", fontsize=7.6, color=t["muted"],
    )

    fig.subplots_adjust(left=0.165, right=0.985, top=0.88, bottom=0.16)
    fig.savefig(OUT_DIR / f"session_speed-{mode}.png", dpi=200, facecolor=t["bg"])
    plt.close(fig)


# ---------------------------------------------------------------------------
# Chart 4: Coding, Math & Tool-Calling Quality
# ---------------------------------------------------------------------------
def make_quality_eval(mode):
    t = THEMES[mode]
    setup_rc(t)

    fig, ax = plt.subplots(figsize=(19.6, 4.95), dpi=200)
    style_ax(ax, t, "y")

    packs = [
        "NemoChonk Q8\n(P=8 · high)",
        "DS-1214-UD\n(P=4 · max)",
        "NemoChonk\n(P=8 · high)",
        "DS-1214-s Q5\n(P=8 · max)",
        "Ink2-Small\n(P=4 · high)",
        "Qwen4-Q4\n(P=8 · high)",
        "Qwen4-FP8\n(P=8 · high)",
        "Hy4-flash\n(P=4 · high)",
        "Muse-Glimmer\n(P=8 · high)",
        "DS-1214-s\n(P=8 · max)",
        "DS-1214\n(P=4 · max)",
        "Ink2-Mini\n(P=8 · high)",
        "DS-1017\n(P=4 · max)",
        "Qwen3.8\n(P=4 · xhigh)",
        "osmos1.7b*\n(v-r15 · high)",
    ]
    he   = [97.6, 97.0, 96.3, 95.1, 93.9, 93.9, 93.3, 93.3, 92.1, 92.1, 92.1, 92.1, 90.9, 90.2, 67.1]
    gsm  = [97.0, 97.0, 97.0, 98.0, 97.0, 99.0, 99.0, 98.0, 98.0, 98.0, 97.0, 96.0, 99.0, 97.0, 94.0]
    tool = [None, None, None, None, 95.0, None, None, 95.0, None, None, None, 80.0, 85.0, 85.0, 70.0]  # None: Agent-Tool-20 harness not run on Qwen4 / DS-1214 / NemoChonk / Muse-Glimmer

    x = np.arange(len(packs))
    w = 0.255
    b1 = ax.bar(x - w, he,   width=w, color=t["he"],   label="HumanEval-164", zorder=3)
    b2 = ax.bar(x,     gsm,  width=w, color=t["gsm"],  label="GSM8K-100",     zorder=3)
    b3 = ax.bar(x + w, [v or 0 for v in tool], width=w, color=t["tool"], label="Agent-Tool-20", zorder=3)

    ax.set_xticks(x)
    ax.set_xticklabels(packs, fontsize=8.8, fontweight="medium")
    ax.set_ylim(0, 114)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_yticklabels(["0%", "20%", "40%", "60%", "80%", "100%"], fontsize=9.0)
    ax.set_ylabel("Pass / Accuracy (%)", fontsize=10, fontweight="semibold", labelpad=8)

    for bars, vals in ((b1, he), (b2, gsm), (b3, tool)):
        for bar, v in zip(bars, vals):
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2, h + 1.5,
                "n/a" if v is None else f"{h:.1f}" if h % 1 else f"{h:.0f}",
                ha="center", va="bottom", fontsize=7.4, fontweight="semibold", color=t["fg"],
            )

    fig.suptitle(
        "Coding, Math & Tool-Calling Quality at Shipped Defaults",
        fontsize=13.2, fontweight="bold", y=0.97, color=t["fg"],
    )
    fig.legend(
        handles=[b1, b2, b3],
        labels=["HumanEval-164 (code)", "GSM8K-100 (math)", "Agent-Tool-20 (tool calling)"],
        loc="upper center", bbox_to_anchor=(0.5, 0.905),
        ncol=3, frameon=False, fontsize=9.6, handlelength=1.4, columnspacing=1.8,
    )
    fig.text(
        0.5, 0.015,
        "End-to-end through osmos-api (ctx=16384, max_tokens=4096) · 4,080 items · 0 HTTP/engine/tool-parse errors · 0-ULP identical across plain, inline MTP & DFlash2 (Muse HE: 151/151 finished)",
        ha="center", va="bottom", fontsize=7.6, color=t["muted"],
    )

    fig.subplots_adjust(left=0.068, right=0.985, top=0.815, bottom=0.16)
    fig.savefig(OUT_DIR / f"quality_eval-{mode}.png", dpi=200, facecolor=t["bg"])
    plt.close(fig)


# ---------------------------------------------------------------------------
# Chart 5: Qwen4 DFlash2 (--dflash2) vs Inline MTP Scaling & Draft Latency
# ---------------------------------------------------------------------------
def make_dflash2_scaling(mode):
    t = THEMES[mode]
    setup_rc(t)

    fig = plt.figure(figsize=(16.8, 5.55), dpi=200)
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.75, 1.0], wspace=0.20)
    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1])

    # Left panel: DFlash2 vs Inline MTP clean aggregate decode across S=1..16 (decode_bench.py, Qwen prompts, 0 hash diffs)
    labels = [
        "GSQ\nS=1", "GSQ\nS=4", "GSQ\nS=8", "GSQ\nS=16",
        "o35b\nS=1", "o35b\nS=4", "o35b\nS=8", "o35b\nS=16",
        "Q4\nS=1",  "Q4\nS=4",  "Q4\nS=8",
        "FP8\nS=1", "FP8\nS=8", "FP8\nS=16",
        "GSQ T3\nS=1", "GSQ T3\nS=4",
    ]
    mtp_vals = [85.3, 165.1, 241.7, 290.6, 73.9, 160.8, 226.4, 280.8, 79.6, 141.4, 201.3, 46.7, 142.5, 178.8, 59.5, 97.4]
    df2_vals = [89.2, 172.3, 253.0, 310.0, 76.1, 167.1, 243.0, 303.0, 94.0, 155.3, 218.5, 51.5, 148.4, 194.1, 65.1, 103.7]

    x = np.arange(len(labels))
    w = 0.36
    c_mtp = t["muted"]
    c_df2 = t["models"]["Qwen4-GSQ"]
    b_mtp = ax1.bar(x - w / 2, mtp_vals, width=w, color=c_mtp, alpha=0.72, label="Inline MTP (default)", zorder=3)
    b_df2 = ax1.bar(x + w / 2, df2_vals, width=w, color=c_df2, label="DFlash2 (--dflash2)", zorder=3)

    # Subtle vertical dividers separating packs
    for sep in (3.5, 7.5, 10.5, 13.5):
        ax1.axvline(sep, color=t["grid"], linestyle=":", linewidth=1.1, zorder=1)

    style_ax(ax1, t, "y")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.2, fontweight="medium")
    ax1.set_ylabel("Aggregate Decode Throughput (tok/s)", fontsize=9.8, fontweight="semibold", labelpad=7)
    ax1.set_ylim(0, 360)
    ax1.set_title("End-to-End Multi-Stream Decode: DFlash2 vs Inline MTP", fontsize=10.6, fontweight="semibold", pad=10)

    for bm, bd, vm, vd in zip(b_mtp, b_df2, mtp_vals, df2_vals):
        pct = (vd - vm) / vm * 100.0
        # Centered green/accent delta pill cleanly above the taller bar, value numbers side-by-side without touching
        ax1.text(
            bm.get_x() + bm.get_width() * 0.45, vm + 3.0,
            f"{vm:.0f}", ha="center", va="bottom",
            fontsize=6.5, fontweight="medium", color=t["muted"],
        )
        ax1.text(
            bd.get_x() + bd.get_width() * 0.55, vd + 3.0,
            f"{vd:.0f}", ha="center", va="bottom",
            fontsize=7.0, fontweight="bold", color=t["fg"],
        )
        ax1.text(
            (bm.get_x() + bd.get_x() + bd.get_width()) / 2, max(vm, vd) + 17.0,
            f"+{pct:.1f}%", ha="center", va="bottom",
            fontsize=6.9, fontweight="bold", color=c_df2,
        )

    # Right panel: Draft round latency oseq_draft_all (nctx=2048) across L=1..16 lanes (before vs after v0.29.1)
    lanes = [1, 2, 4, 8, 16]
    gsq_after  = [2.51, 2.67, 3.34, 4.78, 9.12]
    fp8_after  = [3.53, 3.73, 4.23, 5.70, 9.06]
    gsq_before = [5.40, 9.00, 14.20, 24.50, 49.00]
    fp8_before = [7.00, 10.50, 16.00, 27.10, 54.20]

    style_ax(ax2, t, "both")
    ax2.set_xscale("log", base=2)
    c_gsq = t["models"]["Qwen4-GSQ"]
    c_fp8 = t["models"]["Qwen4-FP8"]

    ax2.plot(lanes, gsq_before, color=c_gsq, linestyle="--", linewidth=1.7, alpha=0.55, marker="o", markersize=4.5,
             label="GSQ before (F32 ring, 8-lane cap)")
    ax2.plot(lanes, fp8_before, color=c_fp8, linestyle="--", linewidth=1.7, alpha=0.55, marker="s", markersize=4.5,
             label="FP8 before (F32 ring, 8-lane cap)")
    ax2.plot(lanes, gsq_after, color=c_gsq, linewidth=2.4, marker="o", markersize=6.0, zorder=5,
             label="GSQ v0.29.1 (attn_df16 + 96K + 16-lane)")
    ax2.plot(lanes, fp8_after, color=c_fp8, linewidth=2.4, marker="s", markersize=6.0, zorder=5,
             label="FP8 v0.29.1 (attn_df16 + 96K + 16-lane)")

    ax2.annotate(
        "4.78 ms\n(5.1× faster)", xy=(8, 4.78), xytext=(4.8, 10.2),
        fontsize=7.5, fontweight="semibold", color=c_gsq, ha="center",
        arrowprops=dict(arrowstyle="->", color=c_gsq, lw=1.0, shrinkA=2, shrinkB=4),
    )
    ax2.annotate(
        "9.1 ms @ L=16\n0.57 ms/agent\n(5.4–6.0×)", xy=(16, 9.12), xytext=(16.2, 19.5),
        fontsize=7.4, fontweight="semibold", color=t["fg"], ha="right",
        arrowprops=dict(arrowstyle="->", color=t["fg"], lw=1.0, shrinkA=2, shrinkB=4),
    )
    ax2.annotate(
        "49–54 ms\n(2× 8-lane passes)", xy=(16, 51.6), xytext=(6.2, 47.0),
        fontsize=7.3, color=t["muted"], ha="center",
        arrowprops=dict(arrowstyle="->", color=t["muted"], lw=0.9, shrinkA=2, shrinkB=4),
    )

    ax2.set_xticks(lanes)
    ax2.set_xticklabels(["1", "2", "4", "8", "16"], fontsize=9.0)
    ax2.xaxis.set_minor_locator(ticker.NullLocator())
    ax2.set_xlim(0.85, 22.0)
    ax2.set_ylim(0, 60)
    ax2.set_xlabel("Concurrent Agent Lanes (L)", fontsize=9.8, fontweight="semibold", labelpad=7)
    ax2.set_ylabel("Draft Round Wall Time (ms, lower is better)", fontsize=9.8, fontweight="semibold", labelpad=7)
    ax2.set_title("Draft Round Scaling (oseq_draft_all, nctx=2048)", fontsize=10.6, fontweight="semibold", pad=10)
    ax2.legend(loc="upper left", frameon=True, facecolor=t["bg"], edgecolor=t["spine"], fontsize=7.2)

    fig.suptitle(
        "Qwen4 DFlash2 (--dflash2): Multi-Stream Decode Speedup & 16-Lane Draft Scaling",
        fontsize=13.2, fontweight="bold", y=0.975, color=t["fg"],
    )
    ax1.legend(loc="upper left", frameon=True, facecolor=t["bg"], edgecolor=t["spine"], fontsize=8.3)
    fig.text(
        0.5, 0.015,
        "AMD Strix Halo 128 GB (performance) · osmos v0.29.2 · decode_bench.py (Qwen-tokenized 2K/128, ctx=32K; S=16 @ 48K) · 0 hash diffs (drafted == plain == MTP) · −1.15–1.55 GiB VRAM vs MTP",
        ha="center", va="bottom", fontsize=7.5, color=t["muted"],
    )

    fig.subplots_adjust(left=0.055, right=0.985, top=0.84, bottom=0.16)
    fig.savefig(OUT_DIR / f"dflash2_scaling-{mode}.png", dpi=200, facecolor=t["bg"])
    plt.close(fig)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for mode in ("light", "dark"):
        make_multi_stream(mode)
        make_depth_scaling(mode)
        make_session_speed(mode)
        make_quality_eval(mode)
        make_dflash2_scaling(mode)
    print(f"Generated 10 charts in {OUT_DIR}")


if __name__ == "__main__":
    main()
