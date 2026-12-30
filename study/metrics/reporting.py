"""Count the annotated files, compare pairs of models and summarize the main effects."""

import pandas as pd

from study.common import (
    ANNOTATED_LATER,
    ANNOTATED_TRAIN,
    FILES_PER_WEEK,
    LATER_FILES,
    REGULAR_END,
    RESULTS,
    SEEDS,
    TRAIN_END,
    load_index,
)
from study.metrics.bounds import threshold
from study.metrics.evaluate import (
    TEST_OFFSET,
    calibration_benign,
    read_scores,
    test_files,
    test_scores,
)
from study.metrics.sensitivity import counts

MODELED = TRAIN_END + LATER_FILES
ANNOTATED = ANNOTATED_TRAIN + ANNOTATED_LATER
APK_AND_PDF = 64 * FILES_PER_WEEK - REGULAR_END

# Compare each second model with the first. All were trained on merged records.
MODEL_PAIRS = (
    ("counts", "counts_names"),
    ("plus_bit", "plus_tokens"),
    ("counts", "plus_tokens"),
    ("static", "counts"),
    ("static", "plus_tokens"),
    ("mlp_static", "mlp_tokens"),
)


def coverage(index):
    """Count the annotated files by week and class, then by file type."""
    regular = {name: values[:REGULAR_END] for name, values in index.items()}
    annotated = regular["a"] | regular["b"]
    rows = []
    for week in range(64):
        for label in (0, 1):
            files = (regular["week"] == week) & regular["keep"] & (regular["y"] == label)
            rows.append(
                dict(
                    week=week,
                    y=label,
                    n=int(files.sum()),
                    annotated=int(annotated[files].sum()),
                    fraction=annotated[files].mean(),
                )
            )
    weekly = pd.DataFrame(rows)
    assert weekly.n.sum() == MODELED and weekly.annotated.sum() == ANNOTATED
    weekly.to_csv(RESULTS / "coverage.csv", index=False, float_format="%.17g")

    table = pd.read_csv(RESULTS / "format_audit.csv")
    table = table.groupby("fmt")[["rows", "available"]].sum()
    distinct = pd.read_csv(RESULTS / "unique_audit.csv")
    distinct = distinct.groupby("fmt")[["rows", "available"]].sum()
    # APK and PDF files are outside the models and have no repeated hashes.
    table["distinct"] = table.rows
    table["annotated"] = table.available
    table.loc[distinct.index, "distinct"] = distinct.rows
    table.loc[distinct.index, "annotated"] = distinct.available
    assert table.distinct.sum() == MODELED + APK_AND_PDF
    assert table.annotated.sum() == ANNOTATED
    table.to_csv(RESULTS / "population.csv")


def paired_ablation(index):
    """Compare pairs of models. Each model has its own cutoff from the same calibration files."""
    files = test_files(index)
    y, week = files["y"], files["week"]
    benign = calibration_benign(index)
    methods = dict.fromkeys(method for pair in MODEL_PAIRS for method in pair)
    totals, weekly = [], []
    for seed in SEEDS:
        alerts = {}
        for method in methods:
            scores = read_scores(index, method, "merged", seed)["merged"]
            cut = threshold(scores[:TEST_OFFSET][benign], 0.001)
            alerts[method] = test_scores(index, scores) > cut
        for reference, added in MODEL_PAIRS:
            info = dict(reference_method=reference, added_method=added, seed=seed)
            before, after = alerts[reference], alerts[added]
            totals.extend({**info, **row} for row in counts(y, before, after, week))
            for test_week in range(52, 64):
                for label, metric in ((1, "tpr"), (0, "fpr")):
                    selected = (week == test_week) & (y == label)
                    change = after[selected].mean() - before[selected].mean()
                    weekly.append(
                        dict(
                            **info,
                            week=test_week,
                            metric=metric,
                            n=int(selected.sum()),
                            before=int(before[selected].sum()),
                            after=int(after[selected].sum()),
                            delta_pp=100 * change,
                        )
                    )
    for name, rows in (("ablation", totals), ("ablation_weekly", weekly)):
        pd.DataFrame(rows).to_csv(RESULTS / f"{name}.csv", index=False, float_format="%.17g")


def variation():
    """Show how the two main effects vary with the seed, the week and the cutoff.

    They are the recall of models trained on first copies and the false alarm
    rate of models trained on last copies. Weekly ranges and intervals use the first seed.
    """
    paired = pd.read_csv(RESULTS / "paired.csv")
    formats = pd.read_csv(RESULTS / "formats.csv")
    main_effect = ((paired.train == "first") & (paired.metric == "tpr")) | (
        (paired.train == "last") & (paired.metric == "fpr")
    )
    effects = paired[(paired.target == 0.001) & main_effect]
    rows = []
    for (method, train), seeds in effects.groupby(["method", "train"]):
        shown = seeds[seeds.seed == SEEDS[0]].iloc[0]
        row = dict(
            method=method,
            train=train,
            metric=shown.metric,
            n_seeds=len(seeds),
            delta_pp=shown.delta_pp,
            seed_min=seeds.delta_pp.min(),
            seed_max=seeds.delta_pp.max(),
            weeks_low=shown.min_week_pp,
            weeks_high=shown.max_week_pp,
        )
        for bound in ("lo_b1", "hi_b1", "lo_b2", "hi_b2", "lo_b4", "hi_b4"):
            row[bound] = shown[bound]
        # Repeat with a 1% false alarm target and with the fixed cutoff 0.5, saved as target 0.
        alerts = "tp" if shown.metric == "tpr" else "fp"
        for name, target in (("one_percent", 0.01), ("fixed", 0.0)):
            selected = formats[
                (formats.method == method)
                & (formats.train == train)
                & (formats.target == target)
                & (formats.seed == SEEDS[0])
            ]
            merged = selected.loc[selected.view == "merged", alerts].sum()
            native = selected.loc[selected.view == train, alerts].sum()
            row["delta_" + name] = 100 * (merged - native) / shown.n
        rows.append(row)
    pd.DataFrame(rows).to_csv(RESULTS / "effect_sensitivity.csv", index=False, float_format="%.17g")


def main():
    index = load_index()
    coverage(index)
    paired_ablation(index)
    variation()


if __name__ == "__main__":
    main()
