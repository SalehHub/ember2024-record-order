"""Sharp bounds for a fixed detector over independent choices of one of two rows."""

import argparse
import json

import numpy as np


def threshold(controls, alpha):
    a = np.asarray(controls)
    if a.ndim != 1 or not len(a) or not np.isfinite(a).all() or not 0 <= alpha < 1:
        raise ValueError("Use finite negative calibration scores and 0 <= alpha < 1")
    # Use a strict cutoff so tied scores cannot push us over the alert budget.
    idx = len(a) - int(np.floor(alpha * len(a))) - 1
    return float(np.partition(a, idx)[idx])


def auc(y, s):
    """Mann-Whitney AUC with half-credit for ties."""
    pos = s[y == 1]
    neg = np.sort(s[y == 0])
    if not len(pos) or not len(neg):
        raise ValueError("Both classes required")
    # Sorting the queries first makes binary search much cheaper for a large batch.
    pos.sort()
    twice = np.searchsorted(neg, pos, side="left").sum(dtype=np.int64)
    twice += np.searchsorted(neg, pos, side="right").sum(dtype=np.int64)
    return float(twice / (2 * len(pos) * len(neg)))


def check(y, a, b):
    y, a, b = map(np.asarray, (y, a, b))
    if not (
        y.shape == a.shape == b.shape
        and y.ndim == 1
        and np.isfinite(a).all()
        and np.isfinite(b).all()
    ):
        raise ValueError("Require aligned vectors of finite scores")
    if not (np.isin(y, [0, 1]).all() and (y == 0).any() and (y == 1).any()):
        raise ValueError("Labels must include both 0 and 1")
    return y, a, b


def discrimination(y, a, b):
    y, a, b = check(y, a, b)
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    best = auc(y, np.where(y == 1, hi, lo))
    worst = auc(y, np.where(y == 1, lo, hi))
    # Each file uses either copy with probability 0.5. Pooling both scores of every file
    # averages the four combinations of each malicious file with each benign file.
    mean = auc(np.concatenate((y, y)), np.concatenate((a, b)))
    return dict(
        auc_low=worst, auc_high=best, auc_random_mean=mean, auc_first=auc(y, a), auc_last=auc(y, b)
    )


def decisions(y, a, b, cut):
    y, a, b = check(y, a, b)
    if not np.isfinite(cut):
        raise ValueError("Need a finite threshold")
    first, last = a > cut, b > cut
    out = {}
    for k, label in (("fp", 0), ("tp", 1)):
        pick = y == label
        low = int(np.count_nonzero(first & last & pick))
        high = int(np.count_nonzero((first | last) & pick))
        out.update(
            {
                k + "_low": low,
                k + "_high": high,
                k + "_unstable": high - low,
                k + "_random_mean": (low + high) / 2,
                k + "_n": int(pick.sum()),
            }
        )
    return out


if __name__ == "__main__":
    import pandas as pd

    parser = argparse.ArgumentParser(
        description="Input one file per row, with id,y,first,last columns"
    )
    parser.add_argument("csv")
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()
    try:
        # Read IDs as text so that 001 and 1 stay different.
        table = pd.read_csv(args.csv, dtype=str, keep_default_na=False)
        missing = {"id", "y", "first", "last"} - set(table.columns)
        if missing:
            raise ValueError(f"Missing columns {', '.join(sorted(missing))}")
        if table["id"].str.strip().eq("").any() or not table["id"].is_unique:
            raise ValueError("IDs must be nonmissing and unique")
        columns = [pd.to_numeric(table[name]).to_numpy() for name in ("y", "first", "last")]
        report = {**discrimination(*columns), **decisions(*columns, args.threshold)}
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(report, indent=2))
