"""Repeat the main comparison under other weeks, partial repairs, cutoffs and file groups."""

import numpy as np
import pandas as pd

from study.common import RESULTS, TEST_START, TRAIN_END, load_index
from study.metrics.bounds import auc, threshold
from study.metrics.evaluate import (
    TEST_OFFSET,
    binary_metrics,
    calibration_benign,
    labels_to_run,
    read_scores,
    summarize_change,
    test_files,
    test_scores,
)
from study.metrics.policy_ranges import bounded_correction, shared

# How many files to repair, as fixed counts and as fractions of the test set.
REPAIR_COUNTS = (0, 1, 10, 100, 1000)
REPAIR_FRACTIONS = (
    *(0.0001, 0.0005, 0.001, 0.005, 0.01, 0.02, 0.05, 0.1),
    *(0.2, 0.25, 0.4, 0.5, 0.75, 0.9, 1),
)
# Compare each annotated model with the static model of the same kind and seed.
BASELINES = {
    "mlp_tokens": "mlp_static",
    "plus_bit": "static",
    "plus_tokens": "static",
    "counts": "static",
    "counts_names": "static",
}


def counts(y, before, after, week):
    """Compare two sets of alerts on the same files, separately for each class."""
    for metric, label in (("fpr", 0), ("tpr", 1)):
        selected = y == label
        position = week[selected].astype(int) - 52
        files = np.bincount(position, minlength=12)
        change = after[selected].astype(int) - before[selected].astype(int)
        yield dict(
            metric=metric,
            n=int(files.sum()),
            reference=int(before[selected].sum()),
            comparison=int(after[selected].sum()),
            added=int((change > 0).sum()),
            removed=int((change < 0).sum()),
            **summarize_change(np.bincount(position, weights=change, minlength=12), files),
        )


def weekly_orders(files, test, cut):
    """Choose the first or last copy separately for each week, in all 4,096 ways."""
    choices, results = shared(files["y"], test["first"], test["last"], files["week"], cut)
    assert choices.shape == (4096, 12)
    last_weeks = choices.sum(axis=1)
    # Report all choices together as -1, then group them by the number of last-copy weeks.
    for n in (-1, *range(13)):
        chosen = last_weeks == n if n >= 0 else np.ones_like(last_weeks, bool)
        row = {"last_weeks": n, "n": int(chosen.sum()), "cut": cut}
        for metric, values in results.items():
            row[metric + "_min"] = values[chosen].min()
            row[metric + "_max"] = values[chosen].max()
            row[metric + "_mean"] = values[chosen].mean()
        yield row


def partial_repairs(y, native, merged, cut, policy):
    """Merge the annotations of a limited number of files."""
    # First copies lack annotations only for malware, and last copies only for benign files.
    changed_class = 1 if policy == "first" else 0
    fractions = np.floor(len(y) * np.array(REPAIR_FRACTIONS)).astype(int)
    budgets = np.unique(np.r_[REPAIR_COUNTS, fractions])
    ranges = bounded_correction(y, native, merged, cut, changed_class, budgets)
    for i, k in enumerate(budgets):
        bounds = {name: values[i] for name, values in ranges.items()}
        yield {
            "cut": cut,
            "k": k,
            "n": len(y),
            "fraction": k / len(y),
            "class": changed_class,
            **bounds,
        }


def leave_one_week_out(y, native, merged, controls, control_weeks):
    """Set the threshold again without one of the eight calibration weeks."""
    for skipped in range(44, 52):
        used = controls[control_weeks != skipped]
        cut = threshold(used, 0.001)
        before = binary_metrics(y, native > cut)
        after = binary_metrics(y, merged > cut)
        yield {
            "excluded_week": skipped,
            "threshold": cut,
            "benign_n": len(used),
            "cal_fp": int((used > cut).sum()),
            "native_tp": before["tp"],
            "native_fp": before["fp"],
            "merged_tp": after["tp"],
            "merged_fp": after["fp"],
            "fpr_delta_pp": 100 * (after["fpr"] - before["fpr"]),
            "tpr_delta_pp": 100 * (after["tpr"] - before["tpr"]),
        }


def by_annotation(files, test, cut, policy):
    """Separate files with annotations in either copy from files with none."""
    available = files["a"] | files["b"]
    for rule in dict.fromkeys([policy, "merged", "empty"]):
        for annotated in (True, False):
            rows = available == annotated
            y, scores = files["y"][rows], test[rule][rows]
            yield {
                "view": rule,
                "annotated": annotated,
                "n": int(rows.sum()),
                "auc": auc(y, scores),
                **binary_metrics(y, scores > cut),
            }


def static_alerts(index, method, seed):
    scores = read_scores(index, method, "merged", seed)["merged"]
    cut = threshold(scores[:TEST_OFFSET][calibration_benign(index)], 0.001)
    return cut, test_scores(index, scores) > cut


def one(index, method, policy, seed, out, baselines):
    tag = dict(method=method, train=policy, seed=seed)

    def add(table, rows):
        out[table].extend({**tag, **row} for row in rows)

    files = test_files(index)
    y = files["y"]
    benign = calibration_benign(index)
    scores = read_scores(index, method, policy, seed)
    test = {rule: test_scores(index, values) for rule, values in scores.items()}
    controls = scores[policy][:TEST_OFFSET][benign]
    control_weeks = index["week"][TRAIN_END:TEST_START][benign]
    cut = threshold(controls, 0.001)
    native, merged = test[policy], test["merged"]

    add("weekly_orders", weekly_orders(files, test, cut))
    if policy in ("first", "last"):
        add("correction_budget", partial_repairs(y, native, merged, cut, policy))
    add("calibration_weeks", leave_one_week_out(y, native, merged, controls, control_weeks))
    add("annotation_strata", by_annotation(files, test, cut, policy))

    baseline = BASELINES.get(method)
    if baseline:
        if (baseline, seed) not in baselines:
            baselines[baseline, seed] = static_alerts(index, baseline, seed)
        baseline_cut, before = baselines[baseline, seed]
        for rule in dict.fromkeys([policy, "merged"]):
            info = dict(
                view=rule, baseline=baseline, threshold=cut, baseline_threshold=baseline_cut
            )
            rows = counts(y, before, test[rule] > cut, files["week"])
            add("vs_static", ({**info, **row} for row in rows))


TABLES = (
    "weekly_orders",
    "correction_budget",
    "calibration_weeks",
    "annotation_strata",
    "vs_static",
)


def main():
    RESULTS.mkdir(exist_ok=True)
    index = load_index()
    out = {name: [] for name in TABLES}
    baselines = {}
    for method, policy, seed in labels_to_run():
        print("sensitivity", method, policy, seed, flush=True)
        one(index, method, policy, seed, out, baselines)
    for name, rows in out.items():
        pd.DataFrame(rows).to_csv(RESULTS / f"{name}.csv", index=False, float_format="%.17g")


if __name__ == "__main__":
    main()
