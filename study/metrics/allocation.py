"""Find the best pair of thresholds for two fixed detectors under one false alarm budget.

Use a static model for files without annotations. For files with annotations,
use a model trained on merged data. A benign file counts once against the
budget, even if both models flag it. The result describes the calibration
files and makes no promise about future ones.
"""

import numpy as np

from study.metrics.bounds import check


def limit(controls, budget):
    """Lowest cutoff that lets at most `budget` control scores exceed it."""
    if budget < 0:
        raise ValueError("Negative allowance")
    if len(controls) <= budget:
        return -np.inf
    position = len(controls) - 1 - budget
    return float(np.partition(controls, position)[position])


def output(static, merged, available, static_cut, merged_cut):
    """Alerts when annotations are missing, and when they are used where available."""
    without = static > static_cut
    with_names = np.where(available, merged > merged_cut, without)
    return without, with_names


def count_above(sorted_scores, cut):
    return int(sorted_scores.size - np.searchsorted(sorted_scores, cut, side="right"))


def solve(y, static, merged, available, budget):
    """Try every split of the budget. Return the best one and the full list."""
    y, static, merged = check(y, static, merged)
    available = np.asarray(available)
    if available.shape != y.shape or available.dtype.kind != "b":
        raise ValueError("Availability must be a boolean per observation")
    malware = y == 1
    benign = ~malware
    if not isinstance(budget, (int, np.integer)) or not 0 <= budget < int(benign.sum()):
        raise ValueError("Budget must be an integer below the number of negatives")
    budget = int(budget)

    # Annotated benign files, highest merged score first. No split can need
    # more than budget + 1 of them.
    top_benign = np.flatnonzero(available & benign)
    top_benign = top_benign[np.argsort(-merged[top_benign], kind="stable")[: budget + 1]]
    benign_static = np.sort(static[benign])
    malware_static = np.sort(static[malware])
    malware_without = np.sort(static[malware & ~available])
    malware_with = np.sort(merged[malware & available])

    frontier = []
    for allowance in range(budget + 1):
        # A score must exceed the cutoff, so this allows at most `allowance` static alarms.
        static_cut = float(benign_static[-allowance - 1])
        static_alarms = count_above(benign_static, static_cut)
        remaining = budget - static_alarms
        # Files the static model already flags cost nothing more.
        unflagged = top_benign[static[top_benign] <= static_cut]
        if remaining < len(unflagged):
            merged_cut = float(merged[unflagged[remaining]])
        else:
            merged_cut = -np.inf
        static_hits = count_above(malware_static, static_cut)
        full_hits = count_above(malware_without, static_cut) + count_above(malware_with, merged_cut)
        frontier.append(
            dict(
                allowance=allowance,
                ts=static_cut,
                tm=merged_cut,
                static_fp=static_alarms,
                static_tp=static_hits,
                full_tp=full_hits,
                objective=static_hits + full_hits,
            )
        )
    # Break ties by static detections, then by the smaller static allowance.
    best = max(frontier, key=lambda row: (row["objective"], row["static_tp"], -row["allowance"]))

    without, with_names = output(static, merged, available, best["ts"], best["tm"])
    assert int(np.count_nonzero((without | with_names) & benign)) <= budget
    hits = int(np.count_nonzero(without & malware)) + int(np.count_nonzero(with_names & malware))
    assert hits == best["objective"]
    return best, frontier
