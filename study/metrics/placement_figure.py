"""Show why an aggregate false alarm count can hide opposite changes by group."""

import argparse
from pathlib import Path

from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from study.common import RESULTS
from study.metrics.figures import BAND, BLUE, GRAY, INK, LIGHT, RED, finish, plt
from study.metrics.placement import MALWARE_PER_WEEK, placement_counts

# One percentage point of recall, as a number of malicious files in the 12 test weeks.
FILES_PER_POINT = 12 * MALWARE_PER_WEEK / 100


def draw(results, dest):
    """Draw the changes in annotated files (blue) and in files without annotations (red)."""
    observations = list(placement_counts(results))
    assert len(observations) == 12
    fig, (tp, fp) = plt.subplots(1, 2, figsize=(7.2, 3.64))
    fig.subplots_adjust(left=0.235, bottom=0.135, right=0.986, top=0.805, wspace=0.155)
    for axis in (tp, fp):
        axis.set_ylim(11.65, -0.65)
        axis.set_axisbelow(True)
        axis.set_yticks([])
        axis.grid(axis="x", color=LIGHT, linewidth=0.46)
        axis.spines["left"].set_visible(False)
        axis.axhspan(5.5, 11.65, facecolor=BAND, lw=0, zorder=0)
        for i in (1.5, 3.5, 5.5, 7.5, 9.5):
            axis.axhline(i, color=GRAY if i == 5.5 else LIGHT, lw=0.53)
    tp.set_title("(a)  Recall", pad=6)
    fp.set_title("(b)  False alarms", pad=6)
    tp.set_xlim(0, 14.3)
    tp.set_xticks(range(0, 15, 2))
    tp.set_xlabel("Change in percentage points", labelpad=3)
    fp.set_xlim(-275, 275)
    fp.set_xticks(range(-250, 251, 125))
    fp.set_xlabel("Change in files flagged", labelpad=3)
    fp.axvline(0, lw=0.65, color=GRAY)
    for col, x in zip(("Model", "Seed", "Copy"), (-0.57, -0.30, -0.145), strict=True):
        tp.text(x, 1.055, col, ha="left", va="center", transform=tp.transAxes, weight="bold")
    for i, item in enumerate(observations):
        # Print the model and seed only on the first of their rows.
        for value, x in [
            (item.learner if i % 6 == 0 else "", -0.57),
            (item.seed if i % 2 == 0 else "", -0.30),
            (item.rule, -0.145),
        ]:
            tp.text(
                x,
                i,
                value,
                ha="left",
                va="center",
                fontsize=7.6,
                transform=tp.get_yaxis_transform(),
            )
        points = item.tp_annotated / FILES_PER_POINT
        red = dict(height=0.57, color=RED, edgecolor="white", hatch="////", lw=0)
        tp.barh(i, points, height=0.57, color=BLUE, lw=0)
        tp.barh(i, item.tp_empty / FILES_PER_POINT, left=points, **red)
        # The two false alarm changes point in opposite directions, so both start at zero.
        fp.barh(i, item.fp_annotated, height=0.57, color=BLUE, lw=0)
        fp.barh(i, item.fp_empty, left=0, **red)
        fp.plot(item.fp_annotated + item.fp_empty, i, "D", ms=5.4, color=INK, mec="white", mew=0.8)
    fig.legend(
        handles=[
            Patch(facecolor=BLUE, label="Annotated in either copy"),
            Patch(facecolor=RED, edgecolor="white", hatch="////", label="Both copies empty"),
            Line2D(
                [],
                [],
                color=INK,
                marker="D",
                markersize=5,
                lw=0,
                label="Net change in false alarms",
            ),
        ],
        loc="upper center",
        ncol=3,
        bbox_to_anchor=(0.5, 1.00),
        handlelength=1.6,
    )
    finish(fig, dest, "placement")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=RESULTS)
    parser.add_argument("--output", type=Path, default=RESULTS / "figures")
    args = parser.parse_args()
    draw(args.results, args.output)
