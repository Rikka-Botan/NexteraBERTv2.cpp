#!/usr/bin/env python3
"""Draw the speed figure from the bench.py results in results/runtime/.

    python python/plot_results.py     # -> assets/speed.png

One panel per model size: milliseconds of one forward pass against the input length,
for the quantized GGUF file in the C++ runtime, the F32 file in the same runtime, and
the original checkpoint in PyTorch fp32. The look follows the figure of
NexteraBERT.cpp and the NexteraBERT v2 model cards: white panels titled "(a) ...",
left / bottom axes only, one legend above the panels, the quantized file as the heavy
solid blue line and each other engine in its own colour and dash pattern.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent

INK, TICK, GRID, AXIS = "#111111", "#555555", "#ececec", "#2b2b2b"
BLUE, WHITE = "#2a78d6", "#ffffff"

OURS = dict(color=BLUE, linestyle="-", marker="o", linewidth=3.4, markersize=7.5, zorder=5)
OTHERS = {
    "PyTorch fp32": dict(label="PyTorch fp32", color="#e34948", linestyle=(0, (3, 1.6)), marker="s"),
    "GGUF F32": dict(label="NexteraBERTv2.cpp (GGUF F32)", color="#1baf7a",
                     linestyle=(0, (5, 1.5, 1.2, 1.5)), marker="^"),
}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10.5,
    "figure.facecolor": WHITE, "axes.facecolor": WHITE, "savefig.facecolor": WHITE,
    "text.color": INK, "axes.labelcolor": INK, "axes.labelsize": 10.5,
    "xtick.color": TICK, "ytick.color": TICK, "xtick.labelsize": 9.8, "ytick.labelsize": 9.8,
    "axes.edgecolor": AXIS, "axes.linewidth": 1.5,
    "xtick.direction": "out", "ytick.direction": "out",
    "xtick.major.size": 5, "ytick.major.size": 5, "xtick.major.width": 1.4, "ytick.major.width": 1.4,
    "xtick.minor.size": 0, "ytick.minor.size": 0,
})


def panel(ax, title: str) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(color=GRID, linewidth=1.0)
    ax.set_axisbelow(True)
    ax.set_title(title, loc="left", fontsize=12.5, pad=8)


def other_style(key: str) -> dict:
    s = dict(OTHERS[key])
    s.pop("label")
    return dict(s, linewidth=2.5, markersize=6.5, zorder=3)


def draw(ax, xs, ys, style: dict):
    return ax.plot(xs, ys, markeredgecolor=WHITE, markeredgewidth=1.3, solid_capstyle="round",
                   dash_capstyle="butt", **style)


def plot_speed(results: dict[str, dict], out: Path, ours: str, batch: int) -> None:
    """results: model name -> the JSON bench.py wrote for it."""
    names = list(results)
    fig, axes = plt.subplots(1, len(names), figsize=(3.55 * len(names) + 0.5, 4.15), sharey=True)
    fig.subplots_adjust(left=0.075, right=0.985, top=0.74, bottom=0.15, wspace=0.09)
    top, bottom = 0.0, float("inf")
    for i, (ax, name) in enumerate(zip(axes, names)):
        r = results[name]
        lens = sorted(int(k.split("x")[0]) for k in r[f"GGUF {ours}"]["ms"] if k.endswith(f"x{batch}"))

        def series(key):
            return [r[key]["ms"][f"{T}x{batch}"] for T in lens]

        g, ref = series(f"GGUF {ours}"), series("PyTorch fp32")
        for key in OTHERS:
            if key in r:
                draw(ax, lens, series(key), other_style(key))
                top, bottom = max(top, *series(key)), min(bottom, *series(key))
        draw(ax, lens, g, OURS)
        top, bottom = max(top, *g), min(bottom, *g)
        # the speed-up over PyTorch under each point of the quantized file
        for T, y, y_ref in zip(lens, g, ref):
            ax.annotate(f"{y_ref / y:.1f}\u00d7", (T, y), xytext=(0, -17), textcoords="offset points",
                        ha="center", fontsize=10.2, fontweight="bold", color=BLUE)
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xticks(lens, [f"{T:,}" for T in lens])
        ax.set_xlim(lens[0] / 1.45, lens[-1] * 1.45)
        ax.minorticks_off()
        ax.set_xlabel("Input length (tokens; log)")
        if i == 0:
            ax.set_ylabel("CPU latency (ms; log)")
        params = r["PyTorch fp32"].get("params_m")
        panel(ax, f"({'abcdef'[i]}) {name}" + (f"  ({params:.0f}M)" if params else ""))
    ticks = [t for t in (1, 3, 10, 30, 100, 300, 1000, 3000, 10000) if bottom / 3.0 <= t <= top * 1.3]
    axes[0].set_ylim(bottom / 3.0, top * 1.3)
    axes[0].set_yticks(ticks, [f"{t:,}" for t in ticks])
    axes[0].minorticks_off()

    handles = [Line2D([], [], markeredgecolor=WHITE, markeredgewidth=1.2,
                      label=f"NexteraBERTv2.cpp (GGUF {ours})",
                      **{k: v for k, v in OURS.items() if k != "zorder"})]
    for key in OTHERS:
        st = other_style(key)
        st.pop("zorder")
        handles.append(Line2D([], [], markeredgecolor=WHITE, markeredgewidth=1.2,
                              label=OTHERS[key]["label"], **st))
    leg = fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.99), ncol=3, fontsize=10.2,
                     handlelength=2.6, columnspacing=1.6, borderpad=0.55, frameon=True, fancybox=True)
    leg.get_frame().set_edgecolor("#d9d9d9")
    leg.get_frame().set_linewidth(1.6)
    fig.savefig(out, dpi=200)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, default=ROOT / "results" / "runtime")
    ap.add_argument("--out", type=Path, default=ROOT / "assets" / "speed.png")
    ap.add_argument("--models", nargs="+", default=["extratiny", "small", "base"],
                    help="sizes to draw: results/runtime/bench_<size>.json")
    ap.add_argument("--type", default="Q4_K_M", help="the quantized file type drawn as the main line")
    ap.add_argument("--batch", type=int, default=1, help="sequences per forward pass")
    args = ap.parse_args()
    results = {f"NexteraBERTv2-{m}": json.loads((args.results / f"bench_{m}.json").read_text(encoding="utf-8"))
               for m in args.models}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    plot_speed(results, args.out, args.type, args.batch)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
