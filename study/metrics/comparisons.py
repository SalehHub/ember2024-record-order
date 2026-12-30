"""Compare paired predictions on full, restricted and refitted populations."""

import csv
import hashlib
import json

import numpy as np

from study.common import (
    ANNOTATED_LATER,
    EXTRA_SEEDS,
    LATER_FILES,
    REGULAR_END,
    RESULTS,
    SEEDS,
    TRAIN_END,
    WORKSPACE,
    load_index,
)
from study.metrics.bounds import threshold
from study.metrics.evaluate import read_scores
from study.metrics.resampling import block_counts, resample_cuts, sample_rates

# Letters name the model inputs: S = static features, A = annotation names,
# C = the three annotation counts, B = one bit that says whether any annotation exists.
# First, Last and Random use S and A with that copy rule, and FirstBit and LastBit use
# S and B. The others use merged records.
METHODS = {
    "LightGBM": {
        "S": "static-merged",
        "SA": "plus_tokens-merged",
        "SC": "counts-merged",
        "SCA": "counts_names-merged",
        "First": "plus_tokens-first",
        "Last": "plus_tokens-last",
        "Random": "plus_tokens-random",
        "SB": "plus_bit-merged",
        "FirstBit": "plus_bit-first",
        "LastBit": "plus_bit-last",
    },
    "MLP": {
        "S": "mlp_static-merged",
        "SA": "mlp_tokens-merged",
        "SC": None,  # The two count controls have separate training runs.
        "SCA": None,
        "First": "mlp_tokens-first",
        "Last": "mlp_tokens-last",
        "Random": "mlp_tokens-random",
    },
}
CONTRASTS = (
    "SA-S",
    "SC-S",
    "SA-SC",
    "SCA-SC",
    "SB-S",
    "First-SA",
    "Last-SA",
    "First-S",
    "Last-S",
    "Random-SA",
    "First-Random",
    "Last-Random",
    "FirstBit-SB",
    "LastBit-SB",
    "First-FirstBit",
    "Last-LastBit",
)
SCOPES = ("full", "restricted", "refit")
ALPHA = 0.001


def draws(n=10000):
    """Draw the bootstrap weeks once, so that every model is compared on the same samples."""
    rng = np.random.default_rng(3371)
    cal = block_counts(8, n, rng)
    test = block_counts(12, n, rng)
    # Repeat the two-week draws of evaluate.intervals. That function draws single
    # weeks first, so skip those numbers here.
    other = np.random.default_rng(20261221)
    other.integers(12, size=(n, 12))
    fixed = block_counts(12, n, other)
    return cal, test, fixed


def evaluate(scores, y, weeks, samples):
    assert len(y) == len(weeks) == len(scores) and np.isfinite(scores).all()
    control = (weeks < 52) & (y == 0)
    test = weeks >= 52
    benign = scores[control]
    calibration_draws, test_draws, fixed_draws = samples
    cut = threshold(benign, ALPHA)
    # This cutoff uses the test labels. It only describes the ranking.
    retrospective = threshold(scores[test & (y == 0)], ALPHA)
    # Many draws repeat, so compute each distinct one once.
    distinct, position = np.unique(calibration_draws, axis=0, return_inverse=True)
    new_cuts = resample_cuts(benign, weeks[control] - 44, distinct, ALPHA)[position.ravel()]
    alarms = int((benign > cut).sum())
    assert alarms <= int(ALPHA * len(benign))
    point = dict(cal_benign=len(benign), cut=cut, cal_fp=alarms, retro_cut=retrospective)
    week_rows, decisions = [], {}
    for label, count in enumerate(("fp", "tp")):
        selected = test & (y == label)
        values = scores[selected]
        week = weeks[selected] - 52
        alerts, retro_alerts = values > cut, values > retrospective
        files = np.bincount(week, minlength=12)
        flagged = np.bincount(week[alerts], minlength=12)
        assert files.min() > 0
        rate = count + "r"
        point[count] = int(alerts.sum())
        point["n_" + count] = len(values)
        point[rate + "_pct"] = 100 * alerts.mean()
        point["retro_" + count] = int(retro_alerts.sum())
        point["retro_" + rate + "_pct"] = 100 * retro_alerts.mean()
        # Resample the test weeks alone, then the calibration weeks as well.
        fixed_rates = (fixed_draws @ flagged) / (fixed_draws @ files)
        new_rates = sample_rates(values, week, test_draws, new_cuts)
        decisions[rate] = alerts, retro_alerts, fixed_rates, new_rates
        for i in range(12):
            week_rows.append(
                dict(week=52 + i, metric=rate, flagged=flagged[i], denominator=files[i])
            )
    assert point["retro_fp"] <= int(ALPHA * point["n_fp"])
    return point, decisions, week_rows


def contrast(new, reference):
    """Compare two models on the same files. Each input comes from evaluate."""
    alerts, retro_alerts, fixed_rates, new_rates = new
    old_alerts, old_retro_alerts, old_fixed_rates, old_new_rates = reference
    assert alerts.shape == old_alerts.shape
    added, removed = np.sum(alerts & ~old_alerts), np.sum(~alerts & old_alerts)
    fixed_lo, fixed_hi = np.percentile(100 * (fixed_rates - old_fixed_rates), [2.5, 97.5])
    both_lo, both_hi = np.percentile(100 * (new_rates - old_new_rates), [2.5, 97.5])
    return dict(
        n=len(alerts),
        added=added,
        removed=removed,
        change_pp=100 * (added - removed) / len(alerts),
        fixed_lo=fixed_lo,
        fixed_hi=fixed_hi,
        both_lo=both_lo,
        both_hi=both_hi,
        retro_change_pp=100 * (retro_alerts.mean() - old_retro_alerts.mean()),
    )


def check_order(index, selected, path):
    """Match rows before pairing independently trained models."""
    with np.load(path) as saved:
        for field in ("y", "week", "typ"):
            if not np.array_equal(index[field][selected], saved[field]):
                raise ValueError(f"{path} disagrees on {field}")


def control_scores(learner, kind, seed, scope):
    if learner == "MLP":
        tag = f"{scope}-{kind}-{seed}"
        folder, records = "neural_controls", "neural_runs"
    else:
        tag = f"{kind}-{seed}"
        folder, records = "annotated", "annotated_runs"
    path = WORKSPACE / folder / f"{tag}.npy"
    record = json.loads((RESULTS / records / f"{tag}.json").read_text())
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != record["scores_sha256"]:
            raise ValueError(f"Score checksum differs for {tag}")
    return np.load(path, allow_pickle=False)


def records(index, scope, samples):
    # Saved scores start with the calibration weeks and end with the challenge files.
    later = {key: values[TRAIN_END:] for key, values in index.items()}
    regular = later["keep"].copy()
    regular[REGULAR_END - TRAIN_END :] = False
    selected = regular.copy()
    if scope != "full":
        selected &= later["a"] | later["b"]
    assert selected.sum() == (LATER_FILES if scope == "full" else ANNOTATED_LATER)
    y = later["y"][selected]
    weeks = later["week"][selected].astype(int)
    if scope == "refit":
        check_order(later, selected, WORKSPACE / "annotated/index.npz")

    # A restricted analysis keeps the full fit. A refit also restricts training.
    fitted = "refit" if scope == "refit" else "full"
    scored = selected if scope == "refit" else regular
    check_order(later, scored, WORKSPACE / "neural_controls" / f"{fitted}-index.npz")
    # The control files hold scores for the `scored` rows only.
    selected_controls = selected[scored]
    for learner, methods in METHODS.items():
        for seed in SEEDS:
            key = dict(population=scope, learner=learner, seed=seed)
            outcomes = {}
            for kind, model in methods.items():
                if scope != "full" and kind not in ("S", "SA", "SC", "SCA"):
                    continue
                if scope == "refit" or model is None:
                    scores = control_scores(learner, kind, seed, fitted)[selected_controls]
                else:
                    method, policy = model.rsplit("-", 1)
                    scores = read_scores(index, method, policy, seed)[policy][selected]
                point, outcomes[kind], weekly = evaluate(scores, y, weeks, samples)
                yield "points", dict(**key, features=kind, **point)
                for row in weekly:
                    yield "contrast_weeks", dict(**key, features=kind, **row)
            for pair in CONTRASTS:
                new, reference = pair.split("-")
                if new in outcomes and reference in outcomes:
                    for metric in ("fpr", "tpr"):
                        change = contrast(outcomes[new][metric], outcomes[reference][metric])
                        yield "comparisons", dict(**key, difference=pair, metric=metric, **change)


def retention():
    """Expected counts if every file keeps its annotations with the same probability q.

    Use the models trained on randomly chosen copies, and find the q at which
    their expected detections equal those of the static model.
    """
    with (RESULTS / "routing.csv").open(newline="") as file:
        rows = {
            (row["learner"], int(row["seed"]), row["method"]): row
            for row in csv.DictReader(file)
            if row["period"] == "test"
        }
    for learner in METHODS:
        for seed in SEEDS:
            static = rows[learner, seed, "static"]
            random = rows[learner, seed, "random_upper"]
            static_tp = int(static["tp_full"])
            tp_empty, tp_merged = int(random["tp_empty"]), int(random["tp_full"])
            fp_empty, fp_merged = int(random["fp_empty"]), int(random["fp_full"])
            # A result above one means that no q reaches the static model.
            assert tp_merged > tp_empty
            yield dict(
                learner=learner,
                seed=seed,
                static_tp=static_tp,
                static_fp=int(static["fp_full"]),
                tp_empty=tp_empty,
                tp_merged=tp_merged,
                fp_empty=fp_empty,
                fp_merged=fp_merged,
                intersection_tp=random["tp_both"],
                union_fp=random["fp_either"],
                q_equal_tp=(static_tp - tp_empty) / (tp_merged - tp_empty),
                q90_tp=(tp_empty + 9 * tp_merged) / 10,
                q90_fp=(fp_empty + 9 * fp_merged) / 10,
            )


def tree_seeds(samples):
    """Repeat the counts versus counts-and-names comparison for ten seeds."""
    with np.load(WORKSPACE / "annotated/index.npz") as index:
        y, weeks = index["y"], index["week"].astype(int)
    for seed in (*SEEDS, *EXTRA_SEEDS):
        row = dict(seed=seed)
        predictions = {}
        for kind in ("SC", "SCA"):
            score = control_scores("LightGBM", kind, seed, "refit")
            point, decisions, _ = evaluate(score, y, weeks, samples)
            for key in ("cut", "cal_fp", "tp", "fp"):
                row[f"{kind.lower()}_{key}"] = point[key]
            predictions[kind] = decisions["tpr"]
        delta = contrast(predictions["SCA"], predictions["SC"])
        row.update(
            delta_tp=row["sca_tp"] - row["sc_tp"],
            delta_fp=row["sca_fp"] - row["sc_fp"],
            change_pp=delta["change_pp"],
            both_lo=delta["both_lo"],
            both_hi=delta["both_hi"],
        )
        yield row


def main():
    index = load_index()
    samples = draws()
    tables = {"points": [], "comparisons": [], "contrast_weeks": []}
    for scope in SCOPES:
        for name, row in records(index, scope, samples):
            tables[name].append(row)
        print("Computed", scope, flush=True)
    tables["retention"] = list(retention())
    tables["tree_seeds"] = list(tree_seeds(samples))
    for name, rows in tables.items():
        with (RESULTS / f"{name}.csv").open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=rows[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        print(name, len(rows), "rows")


if __name__ == "__main__":
    main()
