#!/usr/bin/env python3
"""Generate publication-grade light & dark PNG charts for README.md.

Usage:
    python3 tools/docs/make_charts.py

Outputs light and dark 200-DPI PNGs into docs/charts/ for GitHub <picture> embedding:
    - multi_stream_scaling-{light,dark}.png   (1 vs 4 vs 8 concurrent streams, all 9 packs)
    - depth_scaling-{light,dark}.png          (prompt processing & plain decode vs context depth)
    - session_speed-{light,dark}.png          (single-stream real coding session replay)
    - quality_eval-{light,dark}.png           (HumanEval-164, GSM8K-100, Agent-Tool-20)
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
            "osmos1.7b":  "#7C3AED",  # Violet
            "MiniCPM5":   "#DC2626",  # Crimson Red
            "Qwen4-GSQ":  "#0891B2",  # Vivid Cyan (GSQ-RCO)
            "Qwen4-Q4":   "#B45309",  # Rich Gold/Amber
            "Qwen4-FP8":  "#0D9488",  # Deep Teal (lossless FP8)
            "Ink2-Mini":  "#0284C7",  # Sky Blue
            "Qwen3.8":    "#059669",  # Emerald
            "DS-GSQ":     "#D97706",  # Warm Amber (DeepSeek GSQ-RCO Coder)
            "DeepSeek":   "#EA580C",  # Orange
            "Hy4-flash":  "#DB2777",  # Rose
            "Ink2-Small": "#4F46E5",  # Indigo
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
            "osmos1.7b":  "#C084FC",  # Soft Violet
            "MiniCPM5":   "#F87171",  # Bright Coral Red
            "Qwen4-GSQ":  "#22D3EE",  # Bright Cyan (GSQ-RCO)
            "Qwen4-Q4":   "#FACC15",  # Bright Gold
            "Qwen4-FP8":  "#2DD4BF",  # Bright Teal (lossless FP8)
            "Ink2-Mini":  "#38BDF8",  # Sky Cyan
            "Qwen3.8":    "#34D399",  # Mint Emerald
            "DS-GSQ":     "#F59E0B",  # Bright Amber (DeepSeek GSQ-RCO Coder)
            "DeepSeek":   "#FB923C",  # Bright Orange
            "Hy4-flash":  "#F472B6",  # Bright Rose
            "Ink2-Small": "#818CF8",  # Soft Indigo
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

    fig = plt.figure(figsize=(16.2, 5.45), dpi=200)
    gs = gridspec.GridSpec(1, 2, width_ratios=[8.8, 1.3], wspace=0.14)
    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1])

    # MoE models (drafted decode_bench.py, bit-exact across 1/4/8 streams)
    labels_f = [
        "Qwen4-GSQ\n35B GSQ · 32K",
        "Qwen4-Q4\n35B Q4 · 32K",
        "MiniCPM5\n15B · 32K",
        "Qwen4-FP8\n35B FP8 · 32K",
        "Qwen3.8\n177B · 32K*",
        "Ink2-Mini\n26B · 1M",
        "DS-GSQ\n192e · 32K",
        "DeepSeek\n768B · 32K",
        "Hy4-flash\n220B · 1M",
        "Ink2-Small\n512K q8",
    ]
    s1_f = [140.3, 98.7, 99.4, 62.0, 40.4, 35.5, 31.1, 26.5, 18.4, 14.7]
    s4_f = [269.2, 218.7, 197.2, 151.3, 90.6, 73.1, 61.5, 50.6, 44.2, 26.9]
    s8_f = [356.9, 288.1, 254.6, 199.4, 123.9, 97.9, 73.1, 63.5, 52.1, 19.9]

    x = np.arange(len(labels_f))
    w = 0.26
    b1 = ax1.bar(x - w, s1_f, width=w, color=t["s1"], label="1 stream", zorder=3, edgecolor="none")
    b4 = ax1.bar(x,     s4_f, width=w, color=t["s4"], label="4 streams", zorder=3, edgecolor="none")
    b8 = ax1.bar(x + w, s8_f, width=w, color=t["s8"], label="8 streams", zorder=3, edgecolor="none")

    style_ax(ax1, t, "y")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels_f, fontsize=8.6, fontweight="medium")
    ax1.set_ylabel("Aggregate Decode Throughput (tok/s)", fontsize=10, fontweight="semibold", labelpad=8)
    ax1.set_ylim(0, 404)
    ax1.set_title("MoE Models (Speculative Drafted)", fontsize=10.5, fontweight="semibold", pad=10, color=t["fg"])

    for bars in (b1, b4, b8):
        for bar in bars:
            h = bar.get_height()
            ax1.text(
                bar.get_x() + bar.get_width() / 2, h + 4.0,
                f"{h:.1f}", ha="center", va="bottom",
                fontsize=7.0, fontweight="semibold", color=t["fg"],
            )

    # Compact helper (osmos1.7b plain decode_bench.py)
    x2 = np.array([0.0])
    w2 = 0.255
    c1 = ax2.bar(x2 - w2, [101.0], width=w2, color=t["s1"], zorder=3)
    c4 = ax2.bar(x2,      [360.8], width=w2, color=t["s4"], zorder=3)
    c8 = ax2.bar(x2 + w2, [544.6], width=w2, color=t["s8"], zorder=3)

    style_ax(ax2, t, "y")
    ax2.set_xticks([0.0])
    ax2.set_xticklabels(["osmos1.7b\n1.7B · plain"], fontsize=9.5, fontweight="medium")
    ax2.set_xlim(-0.55, 0.55)
    ax2.set_ylim(0, 635)
    ax2.set_title("Compact Helper", fontsize=10.5, fontweight="semibold", pad=10, color=t["fg"])

    for bars in (c1, c4, c8):
        for bar in bars:
            h = bar.get_height()
            ax2.text(
                bar.get_x() + bar.get_width() / 2, h + 9,
                f"{h:.0f}", ha="center", va="bottom",
                fontsize=8.3, fontweight="semibold", color=t["fg"],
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
        "AMD Strix Halo 128 GB (performance) · decode_bench.py (2K prompt / 128 decode, 0 hash diffs; MiniCPM5: v0.25.2, Qwen4-FP8: v0.27.1, Qwen4-GSQ/Q4, Qwen3.8 & DS-GSQ: v0.28.1)  ·  "
        "*Qwen3.8 @ 512K S=4 reaches 103.3 tok/s; Ink2-Small peaks at S=4",
        ha="center", va="bottom", fontsize=7.5, color=t["muted"],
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

    # Uniform v0.22.0 / v0.25.2 (MiniCPM5) / v0.26.1 (Qwen4-FP8) / v0.28.1 (Qwen4-GSQ, Qwen4-Q4 & Qwen3.8 32K-128K) depth sweep
    d_base = [4, 16, 32, 64, 128]  # K tokens

    pp_v22 = {
        "osmos1.7b":  ([4, 16, 32, 64, 128, 250], [6962.4, 4719.2, 4426.6, 4268.5, 4138.6, 3983.8]),
        "MiniCPM5":   (d_base, [4168.4, 3262.9, 2480.4, 1652.9, 978.5]),
        "Qwen4-Q4":   (d_base, [2018.5, 1993.8, 1973.5, 1934.5, 1859.6]),
        "Qwen4-FP8":  (d_base, [1962.1, 1956.0, 1938.2, 1901.3, 1825.7]),
        "Qwen4-GSQ":  (d_base, [1920.8, 1904.1, 1876.4, 1846.0, 1778.4]),
        "Ink2-Mini":  (d_base, [1390.2, 1350.7, 1299.1, 1203.3, 1034.3]),
        "Qwen3.8":    (d_base, [1153.3, 1144.9, 1140.1, 1133.3, 1091.1]),
        "Hy4-flash":  (d_base, [411.3,  517.9,  537.8,  545.0,  538.1]),
        "DeepSeek":   (d_base, [166.2,  372.0,  467.7,  536.3,  539.4]),
        "Ink2-Small": (d_base, [352.4,  353.2,  336.6,  312.0,  288.4]),
    }

    # Measured full-prompt 0->D endpoints (256K-1M at performance)
    pp_ext = {
        "MiniCPM5":   ([128, 256],      [978.5,  534.5]),
        "Qwen4-Q4":   ([128, 256],      [1859.6, 1702.3]),
        "Qwen4-FP8":  ([128, 256],      [1825.7, 1688.4]),
        "Qwen4-GSQ":  ([128, 256],      [1778.4, 1641.7]),
        "Ink2-Mini":  ([128, 256, 512], [1034.3, 776.1, 522.9]),
        "Qwen3.8":    ([128, 508],      [1091.1, 639.4]),
        "Hy4-flash":  ([128, 1014],     [538.1,  406.6]),
        "DeepSeek":   ([128, 1013],     [539.4,  285.4]),
        "Ink2-Small": ([128, 256],      [288.4,  235.8]),
    }

    # Uniform plain single-stream decode vs depth (zero draft-text acceptance noise)
    dec_v22 = {
        "osmos1.7b":  ([4, 16, 32, 64, 128, 250], [97.90, 90.53, 89.85, 89.02, 86.01, 83.11]),
        "MiniCPM5":   (d_base, [65.34, 60.89, 56.31, 47.59, 37.14]),
        "Qwen4-GSQ":  (d_base, [54.85, 52.76, 52.58, 49.96, 47.44]),
        "Qwen4-Q4":   (d_base, [47.07, 45.81, 45.30, 43.89, 41.76]),
        "Qwen4-FP8":  (d_base, [29.65, 29.25, 28.87, 28.31, 27.57]),
        "Qwen3.8":    (d_base, [30.91, 30.34, 30.01, 29.17, 27.56]),
        "Ink2-Mini":  (d_base, [28.76, 27.56, 26.25, 23.73, 19.89]),
        "Ink2-Small": (d_base, [22.64, 22.06, 21.15, 19.67, 17.23]),
        "DeepSeek":   (d_base, [20.25, 19.96, 19.83, 19.66, 19.52]),
        "Hy4-flash":  (d_base, [17.84, 17.67, 17.62, 17.49, 17.23]),
    }
    dec_ext = {
        "MiniCPM5":   ([128, 256], [37.14, 25.92]),
        "Qwen4-GSQ":  ([128, 256], [47.44, 42.58]),
        "Qwen4-Q4":   ([128, 256], [41.76, 37.81]),
        "Qwen4-FP8":  ([128, 256], [27.57, 26.02]),
    }

    fig = plt.figure(figsize=(14.6, 6.0), dpi=200)
    outer = gridspec.GridSpec(1, 2, width_ratios=[1.10, 1.0], wspace=0.20)

    # Left panel: Prompt Processing (4K -> 1M, log y)
    ax_pp = fig.add_subplot(outer[0])
    style_ax(ax_pp, t, "both")
    ax_pp.set_xscale("log", base=2)
    ax_pp.set_yscale("log")

    order = ["osmos1.7b", "MiniCPM5", "Qwen4-GSQ", "Qwen4-Q4", "Qwen4-FP8", "Ink2-Mini", "Qwen3.8", "Hy4-flash", "DeepSeek", "Ink2-Small"]
    markers = {
        "osmos1.7b": "o", "MiniCPM5": "X", "Qwen4-GSQ": "p", "Qwen4-Q4": "*", "Qwen4-FP8": "d", "Ink2-Mini": "s",
        "Qwen3.8": "^", "Hy4-flash": "D", "DeepSeek": "v", "Ink2-Small": "P",
    }

    handles = []
    for name in order:
        col = t["models"][name]
        xs, ys = pp_v22[name]
        ln, = ax_pp.plot(
            xs, ys, color=col, linewidth=2.2, marker=markers[name], markersize=5.8,
            label=name, zorder=5 if name in ("Qwen4-FP8", "Qwen4-GSQ") else 4,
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
                markerfacecolor=t["panel"], markeredgewidth=1.7, zorder=5 if name in ("Qwen4-FP8", "Qwen4-GSQ") else 4,
            )

    # End-of-line value tags on left panel (hand-tuned offsets for zero collisions)
    pp_tags = {
        "osmos1.7b":  (250,  3983.8, "3,984",       (6, 2)),
        "MiniCPM5":   (256,  534.5,  "535",         (7, 4)),
        "Qwen4-Q4":   (256,  1702.3, "1,702 (Q4)",  (7, 11)),
        "Qwen4-FP8":  (256,  1688.4, "1,688 (FP8)", (7, 0)),
        "Qwen4-GSQ":  (256,  1641.7, "1,642 (GSQ)", (7, -11)),
        "Ink2-Mini":  (512,  522.9,  "523",         (6, -2)),
        "Qwen3.8":    (508,  639.4,  "639",         (6, 2)),
        "Hy4-flash":  (1014, 406.6,  "407",         (6, 0)),
        "DeepSeek":   (1013, 285.4,  "285",         (6, -1)),
        "Ink2-Small": (256,  235.8,  "236",         (6, -2)),
    }
    for name, (px, py, txt, (dx, dy)) in pp_tags.items():
        ax_pp.annotate(
            txt, xy=(px, py), xytext=(dx, dy), textcoords="offset points",
            fontsize=8.0, fontweight="semibold", color=t["models"][name], va="center", ha="left",
        )

    ax_pp.set_xticks([4, 16, 32, 64, 128, 256, 512, 1024])
    ax_pp.set_xticklabels(["4K", "16K", "32K", "64K", "128K", "256K", "512K", "1M"], fontsize=8.8)
    ax_pp.xaxis.set_minor_locator(ticker.NullLocator())
    ax_pp.set_xlim(3.3, 1850)

    yt = [150, 250, 400, 600, 1000, 2000, 4000, 7000]
    ax_pp.set_yticks(yt)
    ax_pp.set_yticklabels(["150", "250", "400", "600", "1K", "2K", "4K", "7K"], fontsize=8.8)
    ax_pp.yaxis.set_minor_locator(ticker.NullLocator())
    ax_pp.set_ylim(130, 9600)
    ax_pp.set_xlabel("Context Depth (tokens)", fontsize=9.8, fontweight="semibold", labelpad=6)
    ax_pp.set_ylabel("Prompt Prefill Speed (tok/s, log scale)", fontsize=9.8, fontweight="semibold", labelpad=6)
    ax_pp.set_title("Prompt Processing vs Context Depth (0 → D)", fontsize=10.8, fontweight="semibold", pad=10)

    # Subtle callout for cold 4K SSD Engram warmup on DeepSeek
    ax_pp.annotate(
        "cold 4K SSD\nEngram warmup",
        xy=(4, 166.2), xytext=(11, 168),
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

    # Clean non-overlapping value tags on right panel
    ax_dec.annotate(
        "97.9", xy=(4, 97.90), xytext=(0, 7), textcoords="offset points",
        fontsize=7.8, fontweight="semibold", color=t["models"]["osmos1.7b"], ha="center",
    )
    ax_dec.annotate(
        "83.1", xy=(250, 83.11), xytext=(6, 0), textcoords="offset points",
        fontsize=8.0, fontweight="semibold", color=t["models"]["osmos1.7b"], va="center",
    )
    ax_dec.annotate(
        "65.3", xy=(4, 65.34), xytext=(0, 7), textcoords="offset points",
        fontsize=7.8, fontweight="semibold", color=t["models"]["MiniCPM5"], ha="center",
    )
    ax_dec.annotate(
        "54.9", xy=(4, 54.85), xytext=(-2, 6), textcoords="offset points",
        fontsize=7.8, fontweight="semibold", color=t["models"]["Qwen4-GSQ"], ha="center",
    )
    ax_dec.annotate(
        "42.6 @ 256K", xy=(256, 42.58), xytext=(6, 4), textcoords="offset points",
        fontsize=8.0, fontweight="semibold", color=t["models"]["Qwen4-GSQ"], va="center",
    )
    ax_dec.annotate(
        "47.1", xy=(4, 47.07), xytext=(0, -12), textcoords="offset points",
        fontsize=7.8, fontweight="semibold", color=t["models"]["Qwen4-Q4"], ha="center",
    )
    ax_dec.annotate(
        "37.8 @ 256K", xy=(256, 37.81), xytext=(6, -3), textcoords="offset points",
        fontsize=8.0, fontweight="semibold", color=t["models"]["Qwen4-Q4"], va="center",
    )
    ax_dec.annotate(
        "37.1", xy=(128, 37.14), xytext=(0, -13), textcoords="offset points",
        fontsize=7.8, fontweight="semibold", color=t["models"]["MiniCPM5"], ha="center", va="center",
    )
    ax_dec.annotate(
        "26.0 @ 256K", xy=(256, 26.02), xytext=(6, 5), textcoords="offset points",
        fontsize=8.0, fontweight="semibold", color=t["models"]["Qwen4-FP8"], va="center",
    )
    ax_dec.annotate(
        "25.9 @ 256K", xy=(256, 25.92), xytext=(6, -6), textcoords="offset points",
        fontsize=8.0, fontweight="semibold", color=t["models"]["MiniCPM5"], va="center",
    )
    ax_dec.annotate(
        "27.6 (−11%)", xy=(128, 27.56), xytext=(-10, 12), textcoords="offset points",
        fontsize=7.8, fontweight="semibold", color=t["models"]["Qwen3.8"], ha="right", va="bottom",
    )
    # Evenly spaced callouts for the 4 closely-clustered 128K endpoints
    dec_cluster = [
        ("Ink2-Mini",  19.89, 20.6, "19.9 (−31%)"),
        ("DeepSeek",   19.52, 18.0, "19.5 (−4%)"),
        ("Ink2-Small", 17.23, 15.6, "17.2 (−24%)"),
        ("Hy4-flash",  17.23, 13.5, "17.2 (−3%)"),
    ]
    for name, py, ty, txt in dec_cluster:
        col = t["models"][name]
        ax_dec.annotate(
            txt, xy=(128, py), xytext=(155, ty), textcoords="data",
            fontsize=7.9, fontweight="semibold", color=col, va="center", ha="left",
            arrowprops=dict(arrowstyle="-", color=col, lw=0.8, alpha=0.65, shrinkA=2, shrinkB=3),
        )

    yt_dec = [15, 20, 25, 30, 40, 60, 80, 100]
    ax_dec.set_yticks(yt_dec)
    ax_dec.set_yticklabels(["15", "20", "25", "30", "40", "60", "80", "100"], fontsize=8.8)
    ax_dec.yaxis.set_minor_locator(ticker.NullLocator())
    ax_dec.set_ylim(12.2, 118)
    ax_dec.set_xticks([4, 16, 32, 64, 128, 256])
    ax_dec.set_xticklabels(["4K", "16K", "32K", "64K", "128K", "256K"], fontsize=8.8)
    ax_dec.xaxis.set_minor_locator(ticker.NullLocator())
    ax_dec.set_xlim(3.3, 720)
    ax_dec.set_xlabel("Context Depth (tokens)", fontsize=9.8, fontweight="semibold", labelpad=6)
    ax_dec.set_ylabel("Plain Decode Speed (tok/s, log scale)", fontsize=9.8, fontweight="semibold", labelpad=6)
    ax_dec.set_title("Single-Stream Plain Decode vs Context Depth", fontsize=10.8, fontweight="semibold", pad=10)

    fig.suptitle(
        "Context-Depth Scaling: Prompt Processing & Decode Speed (4K → 1M)",
        fontsize=13.5, fontweight="bold", y=0.975, color=t["fg"],
    )
    fig.legend(
        handles=handles, labels=order,
        loc="upper center", bbox_to_anchor=(0.5, 0.918),
        ncol=10, frameon=False, fontsize=8.0, handlelength=1.4, columnspacing=0.75,
    )
    fig.text(
        0.5, 0.014,
        "Solid lines: uniform sweep (4K–128K; 250K for osmos1.7b, shipped KV/budget; v0.22.0 / MiniCPM5 v0.25.2 / Qwen4-FP8 v0.26.1 / Qwen4-GSQ, Qwen4-Q4 & Qwen3.8 v0.28.1)  ·  "
        "Dashed: 256K–1M endpoints\n"
        "Plain decode isolates per-architecture KV scaling without draft acceptance variance (see table below for drafted decode)",
        ha="center", va="bottom", fontsize=7.6, color=t["muted"], linespacing=1.4,
    )

    fig.subplots_adjust(left=0.058, right=0.985, top=0.795, bottom=0.17)
    fig.savefig(OUT_DIR / f"depth_scaling-{mode}.png", dpi=200, facecolor=t["bg"])
    plt.close(fig)


# ---------------------------------------------------------------------------
# Chart 3: Single-Stream Coding Session Decode Speed
# ---------------------------------------------------------------------------
def make_session_speed(mode):
    t = THEMES[mode]
    setup_rc(t)

    fig, ax = plt.subplots(figsize=(11.8, 5.75), dpi=200)
    style_ax(ax, t, "x")

    rows = [
        ("Qwen4-GSQ (35B)",  "Qwen4-GSQ", 132.9, "132.9 tok/s  ·  1M · T=1.0 (148.8 greedy) · inline MTP"),
        ("Qwen4-Q4 (35B)",   "Qwen4-Q4",  124.0, "124.0 tok/s  ·  1M · T=1.0 (129.3 greedy) · inline MTP"),
        ("osmos1.7b (1.7B)", "osmos1.7b",  91.9, "91.9 tok/s   ·  256K · plain (LSA)"),
        ("Ink2-Mini (26B)",  "Ink2-Mini",  81.1, "81.1 tok/s   ·  1M · T=1.0 · q8 KV · drafted"),
        ("Qwen4-FP8 (35B)",  "Qwen4-FP8",  77.6, "77.6 tok/s   ·  1M · lossless FP8 (82.8 greedy) · inline MTP"),
        ("MiniCPM5 (15B)",   "MiniCPM5",   74.3, "74.3 tok/s   ·  512K · T=1.0 · Q8_0 · DSpark"),
        ("Qwen3.8 (177B)",   "Qwen3.8",    72.3, "72.3 tok/s   ·  512K · 100% resident · MTP"),
        ("DS-GSQ (Coder)",   "DS-GSQ",     49.8, "49.8 tok/s   ·  1M · 192e all-resident (53.6 greedy) · DSpark"),
        ("DeepSeek (768B)",  "DeepSeek",   42.8, "42.8 tok/s   ·  1M · greedy (41.5 sampled) · DSpark"),
        ("Hy4-flash (220B)", "Hy4-flash",  35.7, "35.7 tok/s   ·  1M · DFly2 drafter"),
        ("Ink2-Small (512K)","Ink2-Small", 33.1, "33.1 tok/s   ·  512K · T=1.0 · q8 KV · drafted"),
    ]
    packs = [r[0] for r in rows]
    colors = [t["models"][r[1]] for r in rows]
    speeds = [r[2] for r in rows]
    notes = [r[3] for r in rows]

    y = np.arange(len(packs))[::-1]
    bars = ax.barh(y, speeds, height=0.62, color=colors, zorder=3, edgecolor="none")

    ax.set_yticks(y)
    ax.set_yticklabels(packs, fontsize=9.4, fontweight="semibold")
    ax.set_xlim(0, 248)
    ax.set_xlabel("Median Decode Speed (tok/s)", fontsize=10, fontweight="semibold", labelpad=7)
    ax.set_title(
        "Single-Stream Coding Session Decode Speed (osmos-api Replay)",
        fontsize=12.8, fontweight="bold", pad=12, color=t["fg"],
    )

    for bar, note in zip(bars, notes):
        w = bar.get_width()
        ax.text(
            w + 2.2, bar.get_y() + bar.get_height() / 2,
            note, va="center", ha="left", fontsize=8.4, fontweight="medium", color=t["fg"],
        )

    fig.text(
        0.5, 0.018,
        "tools/serve/session_bench.py --fast · real multi-turn rig coding session · MiniCPM5 v0.25.2 · Qwen4-FP8 v0.27.1 · Qwen4-GSQ/Q4, Qwen3.8 & DS-GSQ v0.28.1 · 100% drafted == plain bit-exact, 0 loops",
        ha="center", va="bottom", fontsize=7.6, color=t["muted"],
    )

    fig.subplots_adjust(left=0.17, right=0.978, top=0.88, bottom=0.17)
    fig.savefig(OUT_DIR / f"session_speed-{mode}.png", dpi=200, facecolor=t["bg"])
    plt.close(fig)


# ---------------------------------------------------------------------------
# Chart 4: Coding, Math & Tool-Calling Quality
# ---------------------------------------------------------------------------
def make_quality_eval(mode):
    t = THEMES[mode]
    setup_rc(t)

    fig, ax = plt.subplots(figsize=(12.6, 4.9), dpi=200)
    style_ax(ax, t, "y")

    packs = [
        "Ink2-Small\n(P=4 · high)",
        "Qwen4-Q4\n(P=8 · high)",
        "Qwen4-FP8\n(P=8 · high)",
        "Hy4-flash\n(P=4 · high)",
        "Ink2-Mini\n(P=8 · high)",
        "DeepSeek\n(P=4 · max)",
        "Qwen3.8\n(P=4 · xhigh)",
        "osmos1.7b\n(P=8 · high)",
    ]
    he   = [93.9, 93.9, 93.3, 93.3, 92.1, 90.9, 90.2, 67.1]
    gsm  = [97.0, 99.0, 99.0, 98.0, 96.0, 99.0, 97.0, 94.0]
    tool = [95.0, None, None, 95.0, 80.0, 85.0, 85.0, 70.0]  # None: Agent-Tool-20 harness not run on Qwen4

    x = np.arange(len(packs))
    w = 0.255
    b1 = ax.bar(x - w, he,   width=w, color=t["he"],   label="HumanEval-164", zorder=3)
    b2 = ax.bar(x,     gsm,  width=w, color=t["gsm"],  label="GSM8K-100",     zorder=3)
    b3 = ax.bar(x + w, [v or 0 for v in tool], width=w, color=t["tool"], label="Agent-Tool-20", zorder=3)

    ax.set_xticks(x)
    ax.set_xticklabels(packs, fontsize=9.2, fontweight="medium")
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
                ha="center", va="bottom", fontsize=7.6, fontweight="semibold", color=t["fg"],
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
        "End-to-end through osmos-api (ctx=16384, max_tokens=4096) · 2,232 items · 0 HTTP/engine errors · 0 tool-parse errors",
        ha="center", va="bottom", fontsize=8.0, color=t["muted"],
    )

    fig.subplots_adjust(left=0.068, right=0.985, top=0.815, bottom=0.16)
    fig.savefig(OUT_DIR / f"quality_eval-{mode}.png", dpi=200, facecolor=t["bg"])
    plt.close(fig)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for mode in ("light", "dark"):
        make_multi_stream(mode)
        make_depth_scaling(mode)
        make_session_speed(mode)
        make_quality_eval(mode)
    print(f"Generated 8 charts in {OUT_DIR}")


if __name__ == "__main__":
    main()
