"""Bootstrap intervals that also redraw the calibration weeks and choose the cutoff again.

This module also reports detection at a cutoff taken from the test labels. That
result describes the ranking only and never enters the main comparisons.
"""

import numpy as np
import pandas as pd

from study.common import RESULTS, SEEDS, TEST_START, TRAIN_END, load_index
from study.metrics.bounds import threshold
from study.metrics.evaluate import (
    TEST_OFFSET,
    binary_metrics,
    calibration_benign,
    labels_to_run,
    read_scores,
    test_files,
    test_scores,
)
from study.metrics.resampling import block_counts, resample_cuts, sample_rates

DRAWS = 10000
ALPHA = 0.001
# Compare each second model with the first. All were trained on merged records.
MODEL_PAIRS = (
    ("static", "plus_tokens"),
    ("static", "plus_bit"),
    ("static", "counts"),
    ("counts", "counts_names"),
    ("mlp_static", "mlp_tokens"),
)


def interval(values):
    low, median, high = np.quantile(values, [0.025, 0.5, 0.975])
    return {"lo": low, "median": median, "hi": high}


def main():
    index = load_index()
    files = test_files(index)
    y, test_weeks = files["y"], files["week"].astype(int) - 52
    benign = calibration_benign(index)
    calibration_weeks = index["week"][TRAIN_END:TEST_START][benign].astype(int) - 44
    allowed = int(ALPHA * np.sum(y == 0))
    rng = np.random.default_rng(3371)
    calibration_draws = block_counts(8, DRAWS, rng)
    test_draws = block_counts(12, DRAWS, rng)

    retrospective, intervals = [], []
    merged_rates = {}
    for method, policy, seed in labels_to_run():
        scores = read_scores(index, method, policy, seed)
        controls = scores[policy][:TEST_OFFSET][benign]
        cuts = resample_cuts(controls, calibration_weeks, calibration_draws, ALPHA)
        info = dict(method=method, train=policy, seed=seed)
        rates = {}
        for view in dict.fromkeys([policy, "merged"]):
            test = test_scores(index, scores[view])
            cut = threshold(test[y == 0], ALPHA)
            result = binary_metrics(y, test > cut)
            assert result["fp"] <= allowed
            retrospective.append({**info, "view": view, "test_cut": cut, **result})
            for label, metric in ((0, "fpr"), (1, "tpr")):
                selected = y == label
                rates[view, metric] = sample_rates(
                    test[selected], test_weeks[selected], test_draws, cuts
                )
        for metric in ("fpr", "tpr"):
            change = 100 * (rates["merged", metric] - rates[policy, metric])
            contrast = {"contrast": "merged minus matched", "metric": metric}
            intervals.append({**info, **contrast, **interval(change)})
            if policy == "merged":
                merged_rates[method, seed, metric] = rates["merged", metric]

    for reference, method in MODEL_PAIRS:
        for seed in SEEDS:
            for metric in ("fpr", "tpr"):
                new, old = merged_rates[method, seed, metric], merged_rates[reference, seed, metric]
                info = dict(method=method, train="merged", seed=seed)
                contrast = {"contrast": "versus " + reference, "metric": metric}
                intervals.append({**info, **contrast, **interval(100 * (new - old))})
    for name, rows in (("two_period_resampling", intervals), ("retrospective_roc", retrospective)):
        pd.DataFrame(rows).to_csv(RESULTS / f"{name}.csv", index=False, float_format="%.17g")


if __name__ == "__main__":
    main()
