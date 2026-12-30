"""Paths, week ranges and the fixed file order that every module shares."""

import os
from datetime import date
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
WORKSPACE = Path(os.getenv("EMBER_WORK", ROOT / "work")).resolve()
RESULTS = WORKSPACE / "results"
DATA = WORKSPACE / "data"
MATRICES = WORKSPACE / "matrices"

# Number of different files of each type in one week. The weekly archives list each file twice.
FILES_BY_FORMAT = {
    "Win32": 30000,
    "Win64": 10000,
    "Dot_Net": 5000,
    "APK": 4000,
    "PDF": 1000,
    "ELF": 500,
}
FORMATS = tuple(FILES_BY_FORMAT)
FILES_PER_WEEK = sum(FILES_BY_FORMAT.values())

# Week 0 starts on this day. All dates in the dataset are in UTC.
FIRST_DAY = date(2023, 9, 24)
CHALLENGE_FILES = 6315
MODELED_FORMATS = ("Win32", "Win64", "Dot_Net", "ELF")
MODELED_PER_WEEK = sum(FILES_BY_FORMAT[t] for t in MODELED_FORMATS)
STATIC_WIDTH = 2568
# Different annotation names in the training weeks, counted over all three fields.
NAME_COUNT = 1258
# Train on weeks 0 to 43, set the threshold on weeks 44 to 51 and test on weeks 52 to 63.
TRAIN_END = 44 * MODELED_PER_WEEK
TEST_START = 52 * MODELED_PER_WEEK
REGULAR_END = 64 * MODELED_PER_WEEK
SEEDS = (17, 43, 89)
EXTRA_SEEDS = tuple(range(101, 108))
POLICIES = ("first", "last", "merged", "random")
# Distinct files in the test weeks, and in the calibration and test weeks together.
# A hash that recurs in a later week counts once. The training weeks have no repeats.
TEST_FILES = 545929
LATER_FILES = 909929
# Distinct files with annotations in the training weeks, and in the calibration and test weeks.
ANNOTATED_TRAIN = 1643759
ANNOTATED_LATER = 730739


def week_number(name):
    """Week of an archive member. Its name starts with the first day, such as 2023-09-24."""
    return (date.fromisoformat(name[:10]) - FIRST_DAY).days // 7


def order(fmt, week):
    """Position of a weekly file's first row in the table of all six file types."""
    return week * FILES_PER_WEEK + sum(FILES_BY_FORMAT[f] for f in FORMATS[: FORMATS.index(fmt)])


def dataset_parts():
    """Yield the name of each weekly file, its rows in the matrices and the records to use.

    The order is by week, then file type, followed by the challenge files. The last
    value is None when all records are used, and a mask for the challenge files.
    """
    start = 0
    for week in range(64):
        for fmt in MODELED_FORMATS:
            size = FILES_BY_FORMAT[fmt]
            yield f"{week:02d}_{fmt}", slice(start, start + size), None
            start += size
    assert start == REGULAR_END
    for week in range(52, 64):
        name = f"{week:02d}_challenge"
        table = pq.read_table(MATRICES / "meta" / f"{name}.parquet", columns=["fmt"])
        keep = np.isin(table["fmt"].to_numpy(), MODELED_FORMATS)
        size = int(keep.sum())
        yield name, slice(start, start + size), keep
        start += size


def load_index():
    """Load one value per file, in the same row order as the feature matrices.

    Rows
        0 to TRAIN_END              weeks 0-43, training
        TRAIN_END to TEST_START     weeks 44-51, calibration
        TEST_START to REGULAR_END   weeks 52-63, test
        after REGULAR_END           challenge files, all malicious

    Columns
        y         1 for malware, 0 for benign
        week      week of the source file
        utcweek   week of the first submission in UTC
        typ       position in MODELED_FORMATS
        a, b      whether the first copy (a) or the last copy (b) has annotations
        keep      False for a hash that already appeared in an earlier week
    """
    with np.load(MATRICES / "index.npz") as z:
        return {k: z[k] for k in z.files}


def masks(index, seed=17):
    """For each selection rule, say which files keep their annotations."""
    first, last = index["a"], index["b"]
    # Draw for the entire original order before removing repeated hashes.
    rng = np.random.default_rng(20261220 + int(seed))
    pick_last = rng.integers(0, 2, size=len(first), dtype=np.int8)
    return {
        "first": first,
        "last": last,
        "merged": first | last,
        "empty": np.zeros_like(first),
        "random": np.where(pick_last == 0, first, last),
    }
