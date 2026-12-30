"""Find the best and worst results over many ways to choose or repair copies.

All scores and cutoffs stay fixed. The bounds need the true labels, so they
describe an evaluation and cannot be used to choose copies for new files.
"""

from itertools import product

import numpy as np

from study.metrics.bounds import auc, check


def twice_rank(queries, sorted_controls):
    """Twice the number of controls ranked below each query, awarding half for ties."""
    return np.searchsorted(sorted_controls, queries, side="left") + np.searchsorted(
        sorted_controls, queries, side="right"
    )


def shared(y, first, last, groups, cut):
    """Choose one copy for each group (such as a week) and try every combination.

    The first row of the result uses the first copy everywhere, and the last row the last copy.
    """
    y, first, last = check(y, first, last)
    groups = np.asarray(groups)
    if groups.shape != first.shape or not np.isfinite(cut):
        raise ValueError("Check groups and cutoff")
    unique, group = np.unique(groups, return_inverse=True)
    size = len(unique)
    if size > 16:
        raise ValueError("Explicit enumeration is limited to 16 groups")
    choices = np.asarray(list(product((0, 1), repeat=size)), dtype=np.int8)
    # Each group has two columns, for its first and last copy. Exactly one of them is 1.
    select = np.stack((1 - choices, choices), axis=2).reshape(-1, 2 * size).astype(np.int64)
    malware, benign = [], []
    for i in range(size):
        for scores in (first, last):
            malware.append(np.sort(scores[(group == i) & (y == 1)]))
            benign.append(np.sort(scores[(group == i) & (y == 0)]))
    tp = select @ np.array([np.count_nonzero(scores > cut) for scores in malware])
    fp = select @ np.array([np.count_nonzero(scores > cut) for scores in benign])

    # wins[i, j] is twice the number of times a malicious file in column i
    # scores above a benign file in column j. Ties count as one half.
    wins = np.array([[twice_rank(m, b).sum(dtype=np.int64) for b in benign] for m in malware])
    # Add up the entries whose row and column were both chosen, for all combinations at once.
    chosen_wins = ((select @ wins) * select).sum(axis=1)
    pairs = int((y == 1).sum()) * int((y == 0).sum())
    area = chosen_wins / (2 * pairs)
    assert area[0] == auc(y, first) and area[-1] == auc(y, last)
    return choices, dict(auc=area, fp=fp, tp=tp)


def bounded_correction(y, native, merged, cut, change_class, counts):
    """Exact ranges when merging can change the scores of only one class.

    Each entry of `counts` is the largest number of files that may be repaired.
    The mean is for exactly that many files, drawn at random from all files.
    """
    y, native, merged = check(y, native, merged)
    if change_class not in (0, 1) or not np.isfinite(cut):
        raise ValueError("Invalid class or threshold")
    if not np.array_equal(native[y != change_class], merged[y != change_class]):
        raise ValueError("Both classes change")
    counts = np.asarray(counts)
    if (
        counts.ndim != 1
        or counts.dtype.kind not in "ui"
        or np.any((counts < 0) | (counts > len(y)))
    ):
        raise ValueError("Use integer budgets from zero to the total sample size")
    changing = y == change_class
    before, after = native[changing], merged[changing]
    others = np.sort(native[~changing])
    # A higher score raises the AUC for malware and lowers it for benign files.
    sign = 1 if change_class == 1 else -1
    rank_change = sign * (twice_rank(after, others) - twice_rank(before, others))
    twice_pairs = 2 * len(before) * len(others)
    native_auc = auc(y, native)
    assert np.isclose(
        native_auc + rank_change.sum() / twice_pairs, auc(y, merged), atol=2e-15, rtol=0
    )
    alert_change = (after > cut).astype(int) - (before > cut).astype(int)
    alerts = "tp" if change_class else "fp"

    result = {}
    for name, change, start, scale in (
        ("auc", rank_change, native_auc, twice_pairs),
        (alerts, alert_change, int((before > cut).sum()), 1),
    ):
        # Repair the files with the largest effect first. Leave out those that work against it.
        losses = np.r_[0, np.sort(change[change < 0]).cumsum(dtype=np.int64)]
        gains = np.r_[0, np.sort(change[change > 0])[::-1].cumsum(dtype=np.int64)]
        result[name + "_low"] = start + losses[np.minimum(counts, len(losses) - 1)] / scale
        result[name + "_high"] = start + gains[np.minimum(counts, len(gains) - 1)] / scale
        result[name + "_mean"] = start + (counts / len(y)) * (change.sum() / scale)
    return result
