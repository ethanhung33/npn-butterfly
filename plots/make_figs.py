#!/usr/bin/env python3
"""Data figures for the paper (vector PDF, ACM single-column width) -> paper/figs/.

    cd experiments/npn && python3 plots/make_figs.py          # needs matplotlib + numpy

Each figure is skipped with a message when its input files are missing, so the script can run
at any time and picks up new data as it arrives. Inputs (edit the paths below after re-runs):
  fig_tail.pdf    per-function times at 16 inputs: ABC -A 11, INF+ (our reimplementation), ours
  fig_strong.pdf  strong scaling (sweep_threads.sh output) + ABC's simulated ideal scheduling
  fig_tput.pdf    throughput vs number of functions (throughput.sh output)
Encoding: colour = input count (or method in fig_tail), line style = CPU (solid) / GPU (dashed),
so the figures also read in grayscale. Colours are slots 1-3 of the dataviz reference palette,
which validate all-pairs for colour-vision deficiency.
"""
import heapq
import os
import statistics
import sys
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
NPN = os.path.dirname(HERE)
OUT = os.path.join(NPN, "figs")

# ---- inputs (relative to experiments/npn) ------------------------------------------------------
ABC_TIMES = "data/zhang/stock_16.times"       # ns per function, column 1
INFP_TIMES = "data/zhang/infpb_16.times"      # INF+ reading 2 (the one the paper reports)
OURS_PROF = ["data/prof/v2/epfl_tt_16.txt",   # npn_canon_prof, column 3 = seconds per function
             "data/prof/epfl_tt_16.txt"]      # fallback: pre-pruning profile
SWEEP = "data/sweep/eda41_rtx5090_v2.txt"
# Rebuttal runs beyond 16 threads: only rows above 16 threads are
# used; 16 inputs CPU+GPU at 32-64, 18/20 inputs CPU only at 32-64 (sample_* rows ignored).
SWEEP_MORE = ["data/sweep/eda41_rtx5090_v2_morethreads.txt", "data/sweep/scale_big_32_64.txt"]
TPUT = "data/sweep/eda41_rtx5090_v2_tput.txt"

# ---- style ---------------------------------------------------------------------------------------
INK, INK2, GRID, NEUTRAL = "#0b0b0b", "#52514e", "#e4e3df", "#8a8984"
SLOT = ["#2a78d6", "#eb6834", "#1baf7a"]      # blue, orange, aqua (fixed order)
SIZE_COLOR = {"epfl_tt_16": SLOT[0], "all_18": SLOT[1], "all_20": SLOT[2],
              "sample_18": SLOT[1], "sample_20": SLOT[2]}
SIZE_LABEL = {"epfl_tt_16": "16 in", "all_18": "18 in", "all_20": "20 in",
              "sample_18": "18 in (sample)", "sample_20": "20 in (sample)"}
W = 3.33  # inches, ACM sigplan column; all text >= 8 pt (PPoPP format rule)

plt.rcParams.update({
    "font.size": 8, "axes.labelsize": 8, "legend.fontsize": 8, "xtick.labelsize": 8,
    "ytick.labelsize": 8, "pdf.fonttype": 42, "ps.fonttype": 42, "axes.edgecolor": INK2,
    "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
    "lines.linewidth": 1.2, "lines.markersize": 3.5, "legend.frameon": False,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})


def p(path):
    return os.path.join(NPN, path)


def first_existing(paths):
    for q in paths:
        if os.path.exists(p(q)):
            return q
    return None


def grid(ax):
    ax.grid(True, which="major", color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(os.path.join(OUT, name))
    width = fig.get_tightbbox(fig.canvas.get_renderer()).width  # inches
    if width > W * 1.01:  # LaTeX would shrink it to the column and the fonts below 8 pt
        print(f"  WARNING: {name} is {width:.2f} in wide (> {W} in column); text will be scaled down")
    if os.environ.get("FIG_PREVIEW"):  # FIG_PREVIEW=dir: also a 300-dpi PNG for a quick look
        os.makedirs(os.environ["FIG_PREVIEW"], exist_ok=True)
        fig.savefig(os.path.join(os.environ["FIG_PREVIEW"], name.replace(".pdf", ".png")), dpi=300)
    plt.close(fig)
    print("wrote", os.path.normpath(os.path.join(OUT, name)))


def fmt_seconds(v, _):
    if v < 1e-3:
        return f"{v * 1e6:g} \u00b5s"
    if v < 1:
        return f"{v * 1e3:g} ms"
    return f"{v:g} s"


def fmt_percent(v, _):
    return f"{v * 100:g}%"


def fmt_count(v, _):
    return f"{v / 1e3:g}k" if v >= 1e3 else f"{v:g}"


def plain_log_ticks(axis, formatter):
    """Decade ticks with plain labels (no superscripts, so every label is 8 pt)."""
    axis.set_major_locator(matplotlib.ticker.LogLocator(base=10, numticks=12))
    axis.set_major_formatter(matplotlib.ticker.FuncFormatter(formatter))
    axis.set_minor_formatter(matplotlib.ticker.NullFormatter())


def read_rows(path, ncol):
    """Whitespace rows of a sweep/tput file, comments skipped, last column float."""
    rows = []
    for line in open(p(path)):
        if line.startswith("#") or not line.strip():
            continue
        f = line.split()
        if len(f) >= ncol and f[ncol - 1] not in ("", "n/a"):
            rows.append(f)
    return rows


# ---- Fig. 1: per-function runtime distribution ---------------------------------------------------
def ccdf(ts):
    ts = sorted(ts)
    n = len(ts)
    return ts, [(n - i) / n for i in range(n)]


def fig_tail():
    ours = first_existing(OURS_PROF)
    if not (os.path.exists(p(ABC_TIMES)) and os.path.exists(p(INFP_TIMES)) and ours):
        print("skip fig_tail: missing", ABC_TIMES, INFP_TIMES, "or", OURS_PROF)
        return
    series = [
        ("ABC -A 11", [int(l.split()[0]) * 1e-9 for l in open(p(ABC_TIMES)) if l.strip()], SLOT[1], "-"),
        ("INF+ (reimpl.)", [int(l.split()[0]) * 1e-9 for l in open(p(INFP_TIMES)) if l.strip()], SLOT[2], "--"),
        ("Ours (1 thread)", [float(l.split()[2]) for l in open(p(ours)) if l.strip() and not l.startswith("#")],
         SLOT[0], "-"),
    ]
    fig, ax = plt.subplots(figsize=(W, 2.0))
    for name, ts, col, ls in series:
        x, y = ccdf(ts)
        ax.step(x, y, where="post", color=col, linestyle=ls, label=name)
        mx = max(ts)
        ax.plot([mx], [1 / len(ts)], marker="o", color=col, markeredgecolor="white", markeredgewidth=0.6)
        lab = f"{mx:.0f} s" if mx >= 1 else f"{mx * 1e3:.0f} ms"
        ax.annotate(lab, (mx, 1 / len(ts)), xytext=(4, 0), textcoords="offset points",
                    ha="left", va="center", fontsize=8, color=INK2)
    ax.set_xscale("log")
    ax.set_yscale("log")
    plain_log_ticks(ax.xaxis, fmt_seconds)
    ax.set_xticks([1e-4, 1e-2, 1, 1e2])  # every second decade: 8-pt labels would collide
    plain_log_ticks(ax.yaxis, fmt_percent)
    ax.set_xlabel("time per function")
    ax.set_ylabel("functions slower than x")
    ax.set_ylim(1 / 66993 / 2, 1.5)
    ax.set_xlim(right=max(max(ts) for _, ts, _, _ in series) * 30)
    grid(ax)
    ax.legend(loc="upper right")
    save(fig, "fig_tail.pdf")
    if ours != OURS_PROF[0]:
        print("  note: fig_tail used the pre-pruning profile", ours)


# ---- Fig. 3: strong scaling ----------------------------------------------------------------------
def sim_sched(ts, p_):
    h = [0.0] * p_
    for t in ts:
        heapq.heapreplace(h, h[0] + t)
    return max(h)


def fig_strong():
    if not os.path.exists(p(SWEEP)):
        print("skip fig_strong: missing", SWEEP)
        return
    med = defaultdict(list)  # (impl, dataset, threads) -> walls
    for f in read_rows(SWEEP, 5):
        med[(f[0], f[1], int(f[2]))].append(float(f[4]))
    for path in SWEEP_MORE:
        if not os.path.exists(p(path)):
            print("fig_strong: missing", path, "(plotting up to 16 threads only)")
            continue
        for f in read_rows(path, 5):
            if int(f[2]) > 16 and not f[1].startswith("sample_"):
                med[(f[0], f[1], int(f[2]))].append(float(f[4]))
    sets = [d for d in ("epfl_tt_16", "all_18", "all_20", "sample_18", "sample_20")
            if any(k[1] == d for k in med)]
    threads = sorted({k[2] for k in med})
    fig, ax = plt.subplots(figsize=(W, 3.1))
    for d in sets:
        base = med.get(("npn_canon", d, 1))
        if not base:
            continue
        b = statistics.median(base)
        for impl, ls, mk in (("npn_canon", "-", "o"), ("npn_canon_gpu", "--", "s")):
            ts = [t for t in threads if (impl, d, t) in med]
            ax.plot(ts, [b / statistics.median(med[(impl, d, t)]) for t in ts], linestyle=ls, marker=mk,
                    color=SIZE_COLOR[d], markeredgecolor="white", markeredgewidth=0.5)
    ax.plot(threads, threads, ":", color=NEUTRAL, linewidth=1.0)
    ax.annotate("ideal", (8, 8), xytext=(-5, 3), textcoords="offset points",
                fontsize=8, color=INK2, ha="right", va="bottom")
    if os.path.exists(p(ABC_TIMES)):
        ts = [int(l.split()[0]) * 1e-9 for l in open(p(ABC_TIMES)) if l.strip()]
        tot = sum(ts)
        ax.plot(threads, [tot / sim_sched(ts, t) for t in threads], "-.", color=NEUTRAL, marker="^")
        ax.annotate("ABC, simulated", (threads[-1], tot / sim_sched(ts, threads[-1])), xytext=(-2, 5),
                    textcoords="offset points", fontsize=8, color=INK2, ha="right", va="bottom")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log", base=2)
    ax.set_xticks(threads)
    ax.set_xticklabels([str(t) for t in threads])
    ax.set_yticks([1, 2, 4, 8, 16, 32, 64, 128])
    ax.set_ylim(0.8, 300)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.annotate("CPU, all sizes (solid)", (16, 16), xytext=(4, -8), textcoords="offset points",
                fontsize=8, color=INK2, ha="left", va="top")
    ax.set_xlabel("host threads")
    ax.set_ylabel("speedup over 1 CPU thread")
    grid(ax)
    from matplotlib.lines import Line2D
    h1 = [Line2D([], [], color=SIZE_COLOR[d], label=SIZE_LABEL[d]) for d in sets]
    h2 = [Line2D([], [], color=INK2, linestyle="-", marker="o", label="CPU"),
          Line2D([], [], color=INK2, linestyle="--", marker="s", label="GPU + host thr.")]
    ax.legend(handles=h1, loc="upper left")
    # CPU / GPU are labelled directly (a second legend collided with the curves at 8 pt)
    ax.text(threads[-1] * 0.97, 190, "GPU + host threads (dashed)", fontsize=8, color=INK2, ha="right", va="center")
    del h2
    save(fig, "fig_strong.pdf")


# ---- Fig. 4: throughput --------------------------------------------------------------------------
def fig_tput():
    if not os.path.exists(p(TPUT)):
        print("skip fig_tput: missing", TPUT)
        return
    med = defaultdict(list)  # (impl, dataset, functions) -> walls
    for f in read_rows(TPUT, 5):
        med[(f[0], f[1], int(f[2]))].append(float(f[4]))
    sets = [d for d in ("epfl_tt_16", "all_18", "all_20", "sample_18", "sample_20")
            if any(k[1] == d for k in med)]
    fig, ax = plt.subplots(figsize=(W, 2.2))
    for d in sets:
        for impl, ls, mk in (("npn_canon", "-", "o"), ("npn_canon_gpu", "--", "s")):
            ns = sorted(k[2] for k in med if k[0] == impl and k[1] == d)
            ax.plot(ns, [n / statistics.median(med[(impl, d, n)]) for n in ns], linestyle=ls, marker=mk,
                    color=SIZE_COLOR[d], markeredgecolor="white", markeredgewidth=0.5)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_ylim(bottom=ax.get_ylim()[0] / 4)  # room for the style legend below the lowest curve
    plain_log_ticks(ax.xaxis, fmt_count)
    plain_log_ticks(ax.yaxis, fmt_count)
    ax.set_xlabel("number of functions")
    ax.set_ylabel("functions per second")
    grid(ax)
    from matplotlib.lines import Line2D
    h1 = [Line2D([], [], color=SIZE_COLOR[d], label=SIZE_LABEL[d]) for d in sets]
    h2 = [Line2D([], [], color=INK2, linestyle="-", marker="o", label="CPU, 16 threads"),
          Line2D([], [], color=INK2, linestyle="--", marker="s", label="GPU + 16 threads")]
    l1 = ax.legend(handles=h1, loc="upper left")
    ax.add_artist(l1)
    ax.legend(handles=h2, loc="lower right")
    save(fig, "fig_tput.pdf")


if __name__ == "__main__":
    which = sys.argv[1:] or ["tail", "strong", "tput"]
    for w in which:
        {"tail": fig_tail, "strong": fig_strong, "tput": fig_tput}[w]()
