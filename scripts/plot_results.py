"""Plot model comparisons and the separate held-out reranking experiment."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import MaxNLocator, StrMethodFormatter

from export_metrics import REFERENCE, rows


RERANKING = REFERENCE.with_name("reranking.csv")
METRICS = (("recall_at_32_pct", "Recall@32"), ("ndcg_at_32_pct", "NDCG@32"))
INK = "#155c58"
MUTED = "#53616b"


def save(fig, output, name):
    fig.savefig(output / f"{name}.png")
    fig.savefig(output / f"{name}.pdf", metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def compare_models(output, scores):
    n = len(scores)
    colors = ["#b4c2c4", "#97908b", INK, "#72868a"] if n == 4 else ["#b4c2c4", INK, "#72868a"]
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 2.85 + .55 * (n - 3)), sharey=True)
    fig.subplots_adjust(left=.18, right=.975, bottom=.16, top=.76, wspace=.16)
    for ax, (key, label) in zip(axes, METRICS):
        values = [float(row[key]) for row in scores]
        bars = ax.barh(range(n), values, height=.52, color=colors)
        ax.set_yticks(range(n), [row["model"] for row in scores], fontsize=11)
        ax.set(ylim=(n - .5, -.5), xlim=(0, max(.1, max(values) * 1.34)))
        ax.xaxis.set_major_formatter(StrMethodFormatter("{x:g}%"))
        ax.xaxis.set_major_locator(MaxNLocator(nbins=7, steps=[1, 2, 5, 10]))
        ax.set_title(label, loc="left")
        ax.grid(axis="x")
        ax.bar_label(bars, labels=[f"{v:.4f}%" for v in values], padding=5, fontsize=10)
    save(fig, output, "model_comparison")


def plot_reranking(output, path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        records = list(csv.DictReader(f))
    stages = ["default", "personalized", "fusion", "transition"]
    order = [r["stage"] for r in records]
    if order not in (stages, stages + ["teacher"]) or any(int(r["users"]) != 23814 for r in records):
        raise ValueError("Expected the four student stages and optional teacher on the same 23,814 users")

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
    fig.subplots_adjust(left=.075, right=.98, bottom=.19, top=.82, wspace=.24)
    for ax, (key, label) in zip(axes, METRICS):
        values = [float(r[key]) for r in records]
        span = max(max(values) - min(values), 1e-5)
        teacher = values.pop() if order[-1] == "teacher" else None
        ax.set_title(label, loc="left")
        bounds = values if teacher is None else values + [teacher]
        ax.set(xlim=(-.38, 3.38), ylim=(min(bounds) - .22 * span, max(bounds) + .27 * span))
        ax.set_xticks(range(4), ["默认映射", "个性化映射", "候选融合", "点击转移"])
        ax.tick_params(axis="x", length=0, pad=8)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=6, steps=[1, 2, 4, 5, 10]))
        ax.yaxis.set_major_formatter(StrMethodFormatter("{x:g}%"))
        ax.grid(axis="y")
        if teacher is not None:
            ax.axhline(teacher, color=MUTED, lw=1.1, ls=(0, (4, 3)))
            ax.annotate(f"8B 教师  {teacher:.4f}%", (-.32, teacher), xytext=(0, 7),
                        textcoords="offset points", color=MUTED, va="bottom", fontsize=9.5)
        ax.plot(range(4), values, color=INK, marker="o", mfc="white", mew=1.5, ms=5.8)
        ax.scatter([3], [values[-1]], color=INK, s=34, zorder=3)
        for i, val in enumerate(values):
            below = teacher is not None and val < teacher and teacher - val < .25 * span
            ax.annotate(f"{val:.4f}", (i, val), ha="center", va="top" if below else "bottom",
                        xytext=(0, -10 if below else 9), textcoords="offset points",
                        color=INK, fontsize=10, weight="bold" if i == 3 else "normal")
    save(fig, output, "reranking")


def draw(output, font_path=None, comparison=None, reranking=None):
    if comparison is None and reranking is None:
        comparison, reranking = REFERENCE, RERANKING
    output = output or (comparison or reranking).parent
    output.mkdir(parents=True, exist_ok=True)
    with plt.style.context(Path(__file__).with_name("plot_style.mplstyle")):
        if font_path:
            font_manager.fontManager.addfont(font_path)
            plt.rcParams["font.family"] = font_manager.FontProperties(fname=font_path).get_name()
        if comparison is not None:
            compare_models(output, list(rows(comparison)))
        if reranking is not None:
            plot_reranking(output, reranking)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--font")
    parser.add_argument("--comparison", type=Path)
    parser.add_argument("--reranking", type=Path, help="CSV of the held-out reranking experiment")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    draw(args.out, args.font, args.comparison, args.reranking)
