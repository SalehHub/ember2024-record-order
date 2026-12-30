"""Bootstrap whole weeks and choose the calibration cutoff again in each sample."""

import numpy as np


def block_counts(n_weeks, draws, rng):
    """Draw blocks of two consecutive weeks and count how often each week was drawn.

    The last week is followed by the first. Return one row per draw, one column per week.
    """
    assert n_weeks % 2 == 0
    start = rng.integers(0, n_weeks, size=(draws, n_weeks // 2))
    chosen = np.column_stack((start, (start + 1) % n_weeks))
    return np.column_stack([(chosen == week).sum(axis=1) for week in range(n_weeks)])


def resample_cuts(scores, weeks, weights, alpha):
    """Find the cutoff for each resample. `weights` says how often each week was drawn."""
    files = weights @ np.bincount(weeks, minlength=weights.shape[1])
    assert np.all(files > 0)
    allowed = np.floor(alpha * files).astype(int)

    # No cutoff can lie below the `top` highest scores of a drawn week. Drop the rest.
    top = int(allowed.max()) + 1
    order = np.argsort(-scores, kind="stable")
    kept = np.zeros(len(scores), dtype=bool)
    for week in range(weights.shape[1]):
        from_week = order[weeks[order] == week]
        kept[from_week[:top]] = True
    order = order[kept[order]]

    cuts = np.empty(len(weights), float)
    for start in range(0, len(cuts), 256):
        batch = slice(start, start + 256)
        # Count the drawn files from the highest score down. The first one over
        # the allowance sets the cutoff.
        counted = np.cumsum(weights[batch][:, weeks[order]], axis=1)
        assert (counted[:, -1] > allowed[batch]).all()
        first_over = np.argmax(counted > allowed[batch, None], axis=1)
        cuts[batch] = scores[order[first_over]]
    return cuts


def sample_rates(scores, weeks, weights, cuts):
    """Share of files above the cutoff in each resample of the test weeks."""
    files = np.bincount(weeks, minlength=weights.shape[1])
    flagged = np.zeros(len(cuts), dtype=np.int64)
    for week in range(weights.shape[1]):
        ordered = np.sort(scores[weeks == week])
        above = len(ordered) - np.searchsorted(ordered, cuts, side="right")
        flagged += above * weights[:, week]
    return flagged / (weights @ files)
