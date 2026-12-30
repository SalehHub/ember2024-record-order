"""Compare each fitted model on matched and merged inputs, using distinct test files.

"Native" means the copy rule used in training, and "fixed" the cutoff 0.5.
"""

import hashlib
import json

import numpy as np
import pandas as pd

from study.common import (
    MODELED_FORMATS,
    POLICIES,
    REGULAR_END,
    RESULTS,
    SEEDS,
    TEST_FILES,
    TEST_START,
    TRAIN_END,
    WORKSPACE,
    load_index,
    masks,
)
from study.metrics.bounds import auc, decisions, discrimination, threshold

SCORES = WORKSPACE / "scores"
# Saved scores leave out the training rows, so score 0 belongs to row TRAIN_END.
TEST_OFFSET = TEST_START - TRAIN_END
TEST_STOP = REGULAR_END - TRAIN_END
TEST = slice(TEST_OFFSET, TEST_STOP)
TARGETS = (0.001, 0.01)


def labels_to_run():
    for model in [
        "bit",
        "logistic",
        "static",
        "plus_bit",
        "plus_tokens",
        "mlp_static",
        "mlp_tokens",
        "counts",
        "counts_names",
    ]:
        for policy in (
            ["merged"] if model in ("static", "mlp_static", "counts", "counts_names") else POLICIES
        ):
            for seed in (
                SEEDS if model not in ("bit", "logistic") or policy == "random" else [SEEDS[0]]
            ):
                yield (model, policy, seed)


def intervals(changes, files):
    """Bootstrap the pooled rate change over the 12 test weeks, in percentage points.

    Resample blocks of 1, 2 or 4 consecutive weeks. Week 63 is followed by week 52.
    """
    rng = np.random.default_rng(20261221)
    bounds = {}
    for length in (1, 2, 4):
        starts = rng.integers(0, 12, size=(10000, 12 // length))
        weeks = ((starts[:, :, None] + np.arange(length)[None, None, :]) % 12).reshape(-1, 12)
        change = 100 * (changes[weeks].sum(axis=1) / files[weeks].sum(axis=1))
        low, high = np.quantile(change, [0.025, 0.975])
        bounds.update({f"lo_b{length}": low, f"hi_b{length}": high})
    return bounds


def binary_metrics(y, alerts):
    tp = int(np.sum((y == 1) & alerts))
    fp = int(np.sum((y == 0) & alerts))
    benign = int(np.sum(y == 0))
    malware = len(y) - benign
    return dict(
        tp=tp,
        fp=fp,
        tn=benign - fp,
        fn=malware - tp,
        fpr=fp / benign,
        tpr=tp / malware,
        precision=(tp / (tp + fp) if tp + fp else np.nan),
        f1=2 * tp / (malware + tp + fp),
        accuracy=(tp + benign - fp) / len(y),
    )


def read_scores(index, method, policy, seed):
    """Load the two saved scores of every later file and build the score under each rule.

    At most one copy of a regular file has annotations. Any rule therefore gives
    the model either the merged annotations or none, and two scores are enough.
    """
    tag = f"{method}-{policy}-{seed}"
    record = json.loads((RESULTS / "runs" / f"{tag}.json").read_text())
    with np.load(SCORES / f"{tag}.npz") as saved:
        empty, merged = saved["empty"], saved["merged"]
    assert len(empty) == len(index["y"]) - TRAIN_END
    for name, scores in (("empty", empty), ("merged", merged)):
        assert hashlib.sha256(scores.tobytes()).hexdigest() == record["sha_" + name]
        assert np.isfinite(scores).all()
    views = {
        rule: np.where(annotated[TRAIN_END:], merged, empty)
        for rule, annotated in masks(index, seed).items()
    }
    assert np.array_equal(views["merged"], merged)
    return views


def calibration_benign(index):
    return index["y"][TRAIN_END:TEST_START] == 0


def test_files(index):
    """The columns of load_index for the test weeks, without repeated hashes."""
    keep = index["keep"][TEST_START:REGULAR_END]
    return {name: values[TEST_START:REGULAR_END][keep] for name, values in index.items()}


def test_scores(index, scores):
    """Pick the scores of the same files, in the same order."""
    return scores[TEST][index["keep"][TEST_START:REGULAR_END]]


def score_ranges(y, test):
    """AUC under each rule, with its bounds over all ways to pick one copy per file."""
    low = np.minimum(test["first"], test["last"])
    high = np.maximum(test["first"], test["last"])
    assert np.array_equal(low, np.minimum(test["empty"], test["merged"]))
    assert np.array_equal(high, np.maximum(test["empty"], test["merged"]))
    areas = discrimination(y, test["first"], test["last"])
    for rule in ("merged", "random", "empty"):
        areas["auc_" + rule] = auc(y, test[rule])
    margin = 1e-12
    assert all(areas["auc_low"] - margin <= v <= areas["auc_high"] + margin for v in areas.values())
    return areas


def calibrate(benign, policy):
    """Yield every cutoff with the number of benign calibration files above it."""
    controls = {
        "native": benign[policy],
        "merged": benign["merged"],
        "upper": np.maximum(benign["first"], benign["last"]),
    }
    cutoffs = [("fixed", 0.0, 0.5)]
    for target in TARGETS:
        cutoffs.extend((name, target, threshold(v, target)) for name, v in controls.items())
    for name, target, cut in cutoffs:
        alarms = {f"cal_fp_{k}": int((v > cut).sum()) for k, v in controls.items()}
        size = len(benign[policy])
        if name != "fixed":
            assert alarms["cal_fp_" + name] <= int(target * size)
        yield dict(calibration=name, target=target, cut=cut, **alarms, cal_benign=size)


def summarize_change(change, files):
    """Describe weekly changes in the number of flagged files."""
    return {
        "delta_pp": 100 * change.sum() / files.sum(),
        "min_week_pp": 100 * (change / files).min(),
        "max_week_pp": 100 * (change / files).max(),
        **intervals(change, files),
    }


def compare_inputs(row, files, native, merged, out):
    """Keep the model and cutoff fixed, and merge the annotations only at test time."""
    policy = row["train"]
    for metric, label in (("fpr", 0), ("tpr", 1)):
        selected = files["y"] == label
        before, after = native[selected], merged[selected]
        week = files["week"][selected].astype(int) - 52

        def per_week(flags, week=week):
            return np.bincount(week[flags], minlength=12)

        total = np.bincount(week, minlength=12)
        weekly = {
            "native_count": per_week(before),
            "merged_count": per_week(after),
            "new_alarms": per_week(~before & after),
            "removed_alarms": per_week(before & ~after),
        }
        change = weekly["merged_count"] - weekly["native_count"]
        assert np.array_equal(weekly["new_alarms"] - weekly["removed_alarms"], change)
        if (policy, metric) in (("first", "fpr"), ("last", "tpr")):
            # These copies already carry every annotation of this class.
            assert np.array_equal(before, after)

        base = {**row, "metric": metric}
        pooled = {name: int(counts.sum()) for name, counts in weekly.items()}
        out["paired"].append(
            {**base, "n": int(total.sum()), **pooled, **summarize_change(change, total)}
        )
        for i in range(12):
            counts = {name: values[i] for name, values in weekly.items()}
            rate = 100 * change[i] / total[i]
            out["weekly"].append(
                {**base, "week": 52 + i, "n": total[i], **counts, "delta_pp": rate}
            )

        # Repeat with weeks defined by the UTC submission date.
        utc = files["utcweek"][selected].astype(int) - 52
        utc_change = per_week(after, utc) - per_week(before, utc)
        out["utc_sensitivity"].append(
            {**base, **summarize_change(utc_change, np.bincount(utc, minlength=12))}
        )


def evaluate_one(index, method, policy, seed, out):
    tag = dict(method=method, train=policy, seed=seed)
    scores = read_scores(index, method, policy, seed)
    files = test_files(index)
    y = files["y"]
    # Half of the test rows are malicious. Only benign hashes appear in an earlier week.
    assert len(y) == TEST_FILES and y.sum() == (REGULAR_END - TEST_START) // 2
    # At most 1,239 files fall in a different week by UTC date.
    assert (files["week"] != files["utcweek"]).sum() <= 1239
    test = {rule: test_scores(index, values) for rule, values in scores.items()}
    controls = calibration_benign(index)
    benign = {rule: values[:TEST_OFFSET][controls] for rule, values in scores.items()}

    areas = score_ranges(y, test)
    out["auc"].append({**tag, **areas})
    for cutoff in calibrate(benign, policy):
        row = {**tag, **cutoff}
        cut = cutoff["cut"]
        ranges = decisions(y, test["first"], test["last"], cut)
        out["bounds"].append({**row, **ranges})
        alerts = {rule: values > cut for rule, values in test.items()}
        for rule, flags in alerts.items():
            result = binary_metrics(y, flags)
            for count in ("fp", "tp"):
                assert ranges[count + "_low"] <= result[count] <= ranges[count + "_high"]
            out["metrics"].append({**row, "view": rule, "auroc": areas["auc_" + rule], **result})

        challenge = {rule: scores[rule][TEST_STOP:] for rule in ("merged", "empty")}
        out["challenge"].append(
            {
                **row,
                "n": len(challenge["merged"]),
                "detected": int((challenge["merged"] > cut).sum()),
                "without": int((challenge["empty"] > cut).sum()),
            }
        )
        if cutoff["calibration"] in ("native", "fixed"):
            for rule in dict.fromkeys([policy, "merged", "first", "last", "empty"]):
                for i, name in enumerate(MODELED_FORMATS):
                    rows = files["typ"] == i
                    result = binary_metrics(y[rows], alerts[rule][rows])
                    out["formats"].append({**row, "view": rule, "format": name, **result})
        if cutoff["calibration"] == "native":
            every_y = index["y"][TEST_START:REGULAR_END]
            for rule in dict.fromkeys([policy, "merged"]):
                result = binary_metrics(every_y, scores[rule][TEST] > cut)
                out["repeats_included"].append({**row, "view": rule, **result})
            compare_inputs(row, files, alerts[policy], alerts["merged"], out)


TABLES = (
    "bounds",
    "metrics",
    "challenge",
    "formats",
    "paired",
    "weekly",
    "repeats_included",
    "auc",
    "utc_sensitivity",
)


def main():
    RESULTS.mkdir(exist_ok=True)
    index = load_index()
    out = {name: [] for name in TABLES}
    for method, policy, seed in labels_to_run():
        print("analyzing", method, policy, seed, flush=True)
        evaluate_one(index, method, policy, seed, out)
    for name, rows in out.items():
        pd.DataFrame(rows).to_csv(RESULTS / f"{name}.csv", index=False, float_format="%.17g")
    print("saved", len(out["auc"]), "fits to", RESULTS, flush=True)


if __name__ == "__main__":
    main()
