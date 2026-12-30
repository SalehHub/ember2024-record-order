"""Draw the PDF figures from the saved CSV tables."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.ticker import MaxNLocator

from study.common import RESULTS, SEEDS

TEAL = "#006D73"
RED = "#B33D20"
BLUE = "#195489"
GRAY = "#606871"
INK = "#192F39"
LIGHT = "#DBE3E5"
BAND = "#EFF3F6"
# Line plots show the first seed. In the weekly plot, shading gives the range over all seeds.
LINE_SEED = SEEDS[0]
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 8.2,
        "axes.titlesize": 9.1,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.3,
        "axes.labelcolor": INK,
        "text.color": INK,
        "axes.edgecolor": "#586E76",
        "axes.linewidth": 0.6,
        "xtick.color": INK,
        "ytick.color": INK,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.4,
        "ytick.major.size": 2.4,
        "xtick.labelsize": 7.6,
        "ytick.labelsize": 7.6,
        "xtick.major.pad": 3,
        "ytick.major.pad": 2.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "legend.fontsize": 8,
        "legend.frameon": False,
        "legend.handlelength": 2.3,
        "legend.columnspacing": 1.5,
        "legend.handletextpad": 0.45,
        "savefig.facecolor": "white",
    }
)


def style_axis(ax):
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=LIGHT, linewidth=0.46)
    ax.tick_params(axis="x", pad=3)
    ax.margins(x=0.025)
    ax.set_facecolor("white")


def finish(fig, dest, name):
    dest.mkdir(exist_ok=True, parents=True)
    fig.savefig(
        dest / (name + ".pdf"),
        metadata={"CreationDate": None, "ModDate": None, "Creator": "Matplotlib", "Title": name},
    )
    plt.close(fig)


def coverage(src, dest):
    data = pd.read_csv(src / "coverage.csv")
    fig, ax = plt.subplots(figsize=(3.49, 2.12))
    fig.subplots_adjust(left=0.137, bottom=0.207, right=0.982, top=0.865)
    style_axis(ax)
    ax.axvspan(43.5, 51.5, color=BAND, lw=0, zorder=0.1)
    for x in [43.5, 51.5]:
        ax.axvline(x, color=GRAY, lw=0.72, ls=(0, (2, 2)), zorder=1)
    for y, label, color, ls in [(0, "Benign", BLUE, "-"), (1, "Malicious", RED, (0, (3, 1.2)))]:
        t = data.loc[data.y == y].sort_values("week")
        assert len(t) == 64
        ax.plot(t.week, t.fraction * 100, lw=1.25, ls=ls, color=color, label=label)
    for x, txt in [(21.5, "Training"), (47.5, "Cal."), (57.5, "Test")]:
        ax.text(x, 97.7, txt, fontsize=7.2, ha="center", va="center", color=GRAY)
    ax.set_xlim(-0.5, 63.6)
    ax.set_ylim(58, 100)
    ax.set_xticks([0, 10, 20, 30, 40, 44, 52, 63])
    ax.set_yticks([60, 70, 80, 90, 100])
    ax.set_xlabel("Week of first submission", labelpad=3)
    ax.set_ylabel("Files annotated (%)", labelpad=3)
    fig.legend(
        *ax.get_legend_handles_labels(), loc="upper center", ncol=2, bbox_to_anchor=(0.55, 1.027)
    )
    finish(fig, dest, "coverage")


def weekly(src, dest):
    df = pd.read_csv(src / "weekly.csv")
    df = df.loc[df.target == 0.001]
    fig, axes = plt.subplots(1, 2, figsize=(7.27, 2.60))
    fig.subplots_adjust(left=0.083, bottom=0.19, right=0.985, top=0.765, wspace=0.265)
    series = [
        ("plus_bit", "LightGBM, presence", GRAY, "^", (0, (1, 1.6))),
        ("plus_tokens", "LightGBM, names", TEAL, "o", "-"),
        ("mlp_tokens", "MLP, names", RED, "s", (0, (4, 2))),
    ]
    for ax, policy, metric, title, yl in zip(
        axes,
        ["first", "last"],
        ["tpr", "fpr"],
        ["(a)  First record to merged input", "(b)  Last record to merged input"],
        ["Change in TPR (points)", "Change in FPR (points)"],
        strict=True,
    ):
        style_axis(ax)
        ax.set_title(title, loc="left", pad=6)
        for method, label, color, marker, ls in series:
            t = df.loc[(df["method"] == method) & (df.train == policy) & (df.metric == metric)]
            d = t.pivot(index="week", columns="seed", values="delta_pp").sort_index()
            assert d.shape == (12, 3)
            ax.fill_between(d.index, d.min(axis=1), d.max(axis=1), lw=0, color=color, alpha=0.15)
            ax.plot(
                d.index,
                d[LINE_SEED],
                marker=marker,
                ms=3.3,
                lw=1.2,
                ls=ls,
                color=color,
                label=label,
                markeredgewidth=0.65,
                markerfacecolor="white",
                zorder=3,
            )
        ax.set_xlim(51.7, 63.3)
        ax.set_xticks(np.arange(52, 64))
        ax.set_ylim((-100, 0) if metric == "tpr" else (0, 100))
        ax.set_ylabel(yl, labelpad=2.5)
        ax.set_xlabel("Test week", labelpad=3)
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="upper center",
        ncol=3,
        bbox_to_anchor=(0.525, 1.01),
    )
    finish(fig, dest, "weekly")


def orders(src, dest):
    d = pd.read_csv(src / "weekly_orders.csv")
    d = d.loc[(d.seed == LINE_SEED) & (d.last_weeks >= 0)]
    lower = max(
        0, np.floor(10 * d[d.method.isin(["plus_tokens", "mlp_tokens"])].auc_min.min()) / 10
    )
    fig, axes = plt.subplots(
        2,
        2,
        figsize=(7.27, 3.86),
        sharex=True,
        sharey="row",
        gridspec_kw={"height_ratios": [1.4, 1]},
    )
    widest = 0
    fig.subplots_adjust(left=0.088, bottom=0.126, right=0.988, top=0.838, wspace=0.09, hspace=0.16)
    for j, (method, title) in enumerate(
        [("plus_tokens", "(a)  LightGBM"), ("mlp_tokens", "(b)  MLP")]
    ):
        top, bottom = axes[:, j]
        for ax in (top, bottom):
            style_axis(ax)
            ax.set_xticks(np.arange(13))
            ax.set_xlim(-0.2, 12.2)
        top.set_title(title, loc="left", pad=6)
        for policy, label, color, marker, ls in [
            ("first", "Trained on first copies", BLUE, "o", "-"),
            ("last", "Trained on last copies", RED, "s", (0, (4, 1.7))),
            ("merged", "Trained after merging", TEAL, "^", (0, (1.3, 1.4))),
        ]:
            t = d[(d.method == method) & (d.train == policy)].sort_values("last_weeks")
            assert len(t) == 13 and t.n.sum() == 4096
            width = t.auc_max - t.auc_min
            assert width.min() >= 0
            widest = max(widest, width.max())
            for ax, values in ((top, t.auc_mean), (bottom, width)):
                ax.plot(
                    t.last_weeks,
                    values,
                    marker=marker,
                    ms=3.6,
                    ls=ls,
                    lw=1.25,
                    color=color,
                    label=label,
                    markeredgewidth=0.8,
                    markerfacecolor="white",
                    zorder=3,
                )
        top.set_ylim(lower - 0.015, 1.027)
        top.set_yticks(np.arange(lower, 1.01, 0.1))
        bottom.set_ylim(-0.0018, 0.0325)
        bottom.set_yticks([0, 0.01, 0.02, 0.03])
        bottom.set_xlabel("Weeks using the last copy", labelpad=3.3)
    # Keep the published scale unless a new fit needs more room.
    if widest > 0.032:
        axes[1, 0].set_ylim(-0.0018, 1.05 * widest)
        axes[1, 0].yaxis.set_major_locator(MaxNLocator(4))
    axes[0, 0].set_ylabel("Mean AUC", labelpad=8)
    axes[1, 0].set_ylabel("AUC range width", labelpad=3.6)
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        loc="upper center",
        ncol=3,
        bbox_to_anchor=(0.53, 1.01),
    )
    finish(fig, dest, "orders")


def policy_effects(src, dest):
    data = pd.read_csv(src / "comparisons.csv")
    data = data.loc[data.population == "full"]
    fig, axes = plt.subplots(1, 2, figsize=(7.25, 2.78), sharey=True)
    fig.subplots_adjust(left=0.157, right=0.978, bottom=0.152, top=0.785, wspace=0.12)
    groups = [(alg, seed) for alg in ("LightGBM", "MLP") for seed in SEEDS]
    index = pd.MultiIndex.from_tuples(groups, names=["learner", "seed"])
    positions = np.arange(6)[::-1].astype(float)
    for ax, metric, title in zip(
        axes, ["tpr", "fpr"], ["(a)  Recall", "(b)  False positive rate"], strict=True
    ):
        ax.set_title(title, loc="center", pad=5)
        ax.set_axisbelow(True)
        ax.set_ylim(-0.55, 5.55)
        ax.axhspan(-0.55, 2.5, color=BAND, lw=0, zorder=-2)
        for position in [0.5, 1.5, 2.5, 3.5, 4.5]:
            ax.axhline(position, lw=0.42, color=LIGHT)
        ax.axvline(0, color=GRAY, lw=0.7, ls=(0, (3, 2)))
        ax.tick_params(axis="y", length=0, pad=5)
        ax.spines["left"].set_visible(False)
        for policy, marker, color, dy in [
            ("First", "o", BLUE, 0.244),
            ("Last", "s", RED, 0),
            ("Random", "^", TEAL, -0.244),
        ]:
            v = data[(data.metric == metric) & (data.difference == policy + "-SA")]
            v = v.set_index(["learner", "seed"]).loc[index]
            assert len(v) == 6
            y = positions + dy
            ax.hlines(y, v.both_lo, v.both_hi, lw=1.05, colors=color)
            for end in (v.both_lo, v.both_hi):
                ax.vlines(end, y - 0.068, y + 0.068, color=color, lw=0.72)
            ax.plot(
                v.change_pp,
                y,
                marker=marker,
                ms=4.1,
                lw=0,
                color=color,
                markeredgecolor="white",
                markeredgewidth=0.4,
                label=policy,
            )
        if metric == "tpr":
            ax.set_xticks([-3, 0, 3, 6, 9, 12, 15])
            ax.set_xlim(-3.25, 15.45)
            ax.set_yticks(positions, [f"{alg}   {seed}" for alg, seed in groups])
        else:
            ax.set_xlim(-0.05, 0.05)
            ax.set_xticks([-0.04, -0.02, 0, 0.02, 0.04], ["−0.04", "−0.02", "0", "0.02", "0.04"])
    axes[0].text(
        -0.015,
        1.037,
        "Model   Seed",
        ha="right",
        va="bottom",
        fontsize=7.6,
        weight="bold",
        transform=axes[0].transAxes,
    )
    fig.text(
        0.567,
        0.013,
        "Difference from merging throughout (percentage points)",
        ha="center",
        fontsize=8.0,
    )
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="upper center",
        ncol=3,
        bbox_to_anchor=(0.55, 1.009),
        handlelength=1.1,
        columnspacing=2.8,
    )
    finish(fig, dest, "policy_effects")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=RESULTS)
    parser.add_argument("--output", type=Path, default=RESULTS / "figures")
    args = parser.parse_args()
    for draw in (coverage, weekly, orders, policy_effects):
        draw(args.results, args.output)


if __name__ == "__main__":
    main()
