"""Compare ways to handle files that may arrive with or without annotations.

Each method has a decision for both cases. Every method except "separate" allows
at most 182 benign calibration files to raise an alarm in either case.
"""

import numpy as np
import pandas as pd

from study.common import RESULTS, SEEDS, TEST_START, TRAIN_END, load_index
from study.metrics.allocation import limit, output, solve
from study.metrics.evaluate import (
    TEST_OFFSET,
    TEST_STOP,
    read_scores,
    summarize_change,
    test_files,
    test_scores,
)
from study.metrics.sensitivity import counts

TARGET = 0.001


def scenarios(without, with_names):
    """Combine the decision for an input without annotations and the one with them."""
    return {
        "empty": without,
        "full": with_names,
        "both": without & with_names,
        "either": without | with_names,
    }


def summarize(y, without, with_names):
    benign, malware = y == 0, y == 1
    row = {"n_b": int(benign.sum()), "n_m": int(malware.sum())}
    for name, alerts in scenarios(without, with_names).items():
        row["tp_" + name] = int((malware & alerts).sum())
        row["fp_" + name] = int((benign & alerts).sum())
        row["tpr_" + name] = row["tp_" + name] / row["n_m"]
        row["fpr_" + name] = row["fp_" + name] / row["n_b"]
    row["mean_tpr"] = (row["tpr_full"] + row["tpr_empty"]) / 2
    return row


def summarize_challenge(without, with_names):
    """The challenge files are all malicious, so they have no false alarm rate."""
    alerts = scenarios(without, with_names)
    return {"n_m": len(without)} | {f"tp_{k}": int(v.sum()) for k, v in alerts.items()}


def build_routes(static, merged, random, available, benign, budget, joint):
    """Return the two decisions and the two cutoffs of each method."""
    static_cut = limit(static[benign], budget)
    alerts = static > static_cut
    routes = {"static": ((alerts, alerts), static_cut, np.nan)}
    # One model, with a cutoff that covers its higher score on each benign file.
    for name, scores in (("merged_upper", merged), ("random_upper", random)):
        highest = np.maximum(scores["empty"][benign], scores["merged"][benign])
        cut = limit(highest, budget)
        routes[name] = ((scores["empty"] > cut, scores["merged"] > cut), cut, cut)
    # Two models. Give each the whole budget, half of it or the best split.
    annotated_benign = benign[available[benign]]
    cutoffs = {
        name: (limit(static[benign], share), limit(merged["merged"][annotated_benign], share))
        for name, share in (("separate", budget), ("half", budget // 2))
    }
    cutoffs["joint"] = joint["ts"], joint["tm"]
    for name, (static_cut, merged_cut) in cutoffs.items():
        pair = output(static, merged["merged"], available, static_cut, merged_cut)
        routes[name] = (pair, static_cut, merged_cut)
    return routes


def compare_splits(files, half, joint):
    """Compare the best split of the budget with an equal split."""
    y, week = files["y"], files["week"]
    before, after = scenarios(*half), scenarios(*joint)
    for name in before:
        for row in counts(y, before[name], after[name], week):
            yield {"scenario": name, **row}

    # Average the detection rates with and without annotations.
    malware = y == 1
    position = week[malware].astype(int) - 52
    hits = [pair[0].astype(int) + pair[1].astype(int) for pair in (half, joint)]
    difference = (hits[1] - hits[0])[malware] / 2.0
    change = np.bincount(position, weights=difference, minlength=12)
    total = np.bincount(position, minlength=12)
    yield {
        "scenario": "mean",
        "metric": "tpr",
        "n": int(total.sum()),
        **summarize_change(change, total),
    }


def solve_one(index, learner, static_method, name_method, seed, out):
    tag = dict(learner=learner, seed=seed)
    y = index["y"][TRAIN_END:]
    available = (index["a"] | index["b"])[TRAIN_END:]
    static = read_scores(index, static_method, "merged", seed)["merged"]
    merged = read_scores(index, name_method, "merged", seed)
    random = read_scores(index, name_method, "random", seed)

    calibration = slice(0, TEST_START - TRAIN_END)
    benign = np.flatnonzero(y[calibration] == 0)
    budget = int(np.floor(TARGET * len(benign)))
    assert budget == 182
    best, frontier = solve(
        y[calibration],
        static[calibration],
        merged["merged"][calibration],
        available[calibration],
        budget,
    )
    for row in frontier:
        selected = row["allowance"] == best["allowance"]
        out["allocation_frontier"].append({**tag, **row, "selected": selected})

    files = test_files(index)
    routes = build_routes(static, merged, random, available, benign, budget, best)
    for name, (pair, static_cut, merged_cut) in routes.items():
        assert np.array_equal(pair[0][~available], pair[1][~available])
        results = {
            "cal": summarize(y[calibration], *(alerts[:TEST_OFFSET] for alerts in pair)),
            "test": summarize(files["y"], *(test_scores(index, alerts) for alerts in pair)),
            "challenge": summarize_challenge(*(alerts[TEST_STOP:] for alerts in pair)),
        }
        if name != "separate":
            assert results["cal"]["fp_either"] <= budget
        info = {**tag, "method": name, "ts": static_cut, "tm": merged_cut}
        for period, result in results.items():
            out["routing"].append({**info, "period": period, "budget": budget, **result})

    half, joint = (
        [test_scores(index, alerts) for alerts in routes[name][0]] for name in ("half", "joint")
    )
    out["routing_differences"].extend({**tag, **r} for r in compare_splits(files, half, joint))


def main():
    RESULTS.mkdir(exist_ok=True)
    index = load_index()
    out = {"routing": [], "allocation_frontier": [], "routing_differences": []}
    for learner, static_method, name_method in (
        ("LightGBM", "static", "plus_tokens"),
        ("MLP", "mlp_static", "mlp_tokens"),
    ):
        for seed in SEEDS:
            solve_one(index, learner, static_method, name_method, seed, out)
    for name, rows in out.items():
        pd.DataFrame(rows).to_csv(RESULTS / f"{name}.csv", index=False, float_format="%.17g")


if __name__ == "__main__":
    main()
