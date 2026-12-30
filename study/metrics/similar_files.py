"""Compare the selection rules without test files that resemble an earlier file of the same type.

EMBER2024 gives a TLSH digest for each file. Similar files have a small distance between
their digests, and the dataset authors call them near-duplicates up to a distance of 30.
The earlier files are those used for training or calibration. This step trains nothing.

A digest has a header (a checksum, the file length and two ratios) and a body (128 values
from 0 to 3). Every part that differs adds to the distance. There are too many pairs of
files to compare all bodies, so the search first looks for earlier files with a similar
header and compares the bodies only for those.
"""

from itertools import product

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from study.common import (
    MATRICES,
    MODELED_FORMATS,
    REGULAR_END,
    RESULTS,
    SEEDS,
    TEST_START,
    load_index,
)
from study.metrics.bounds import threshold
from study.metrics.evaluate import TEST_OFFSET, calibration_benign, read_scores, test_scores

NEAR = 30
METHODS = ("plus_tokens", "mlp_tokens")
RULES = ("merged", "first", "last")
# What a step in the length or in a ratio adds to the distance. Larger steps add more than 30.
LENGTH_COST = {0: 0, 1: 1, 2: 24}
RATIO_COST = {0: 0, 1: 1, 2: 12, 3: 24}
# The lower bit of each two-bit value in the body of a digest.
LOW_BITS = np.uint64(0x5555555555555555)
NO_FILES = np.array([], int)


def split_digests(files):
    """Return the headers of the digests as a table and each body as four 64-bit numbers."""
    data = bytes.fromhex("".join(digest.removeprefix("T1") for digest in files.tlsh))
    digests = np.frombuffer(data, np.uint8).reshape(-1, 35)
    # The three bytes of the header store their two hexadecimal digits in reverse order.
    header = ((digests[:, :3] << 4) | (digests[:, :3] >> 4)).astype(int)
    headers = pd.DataFrame(
        {
            "fmt": files.fmt.to_numpy(),
            "checksum": header[:, 0],
            "length": header[:, 1],
            "ratio_1": header[:, 2] % 16,
            "ratio_2": header[:, 2] // 16,
        }
    )
    return headers, np.ascontiguousarray(digests[:, 3:]).view(np.uint64)


def body_distance(x, y):
    """Add up the differences between the two-bit values. A difference of 3 counts as 6."""
    differs = x ^ y
    low = differs & LOW_BITS
    high = (differs >> np.uint64(1)) & LOW_BITS
    # Both bits differ between 0 and 3 (00 and 11) and between 1 and 2 (01 and 10).
    # Only in the first case are the two bits of x equal.
    three = low & high & ~(x ^ (x >> np.uint64(1)))
    two = high & ~low
    # In every other pair with different low bits, such as 1 and 2, the difference is 1.
    one = low & ~three
    count = np.bitwise_count
    return (count(one) + 2 * count(two) + 6 * count(three)).sum(axis=-1, dtype=int)


def near_steps():
    """List the steps in the length and the two ratios that add at most 30, with their cost."""
    steps = []
    for length, ratio_1, ratio_2 in product(range(-2, 3), range(-3, 4), range(-3, 4)):
        cost = LENGTH_COST[abs(length)] + RATIO_COST[abs(ratio_1)] + RATIO_COST[abs(ratio_2)]
        if cost <= NEAR:
            steps.append((length, ratio_1, ratio_2, cost))
    return steps


NEAR_STEPS = near_steps()


def group_files(headers):
    """Map each file type, length and pair of ratios to the positions of its files."""
    return headers.groupby(["fmt", "length", "ratio_1", "ratio_2"]).indices


def near_headers(groups, fmt, length, ratio_1, ratio_2):
    """Return the files with a similar header and the distance between the headers."""
    files, costs = [], []
    for step, step_1, step_2, cost in NEAR_STEPS:
        # In TLSH, lengths and ratios wrap around, so 0 follows the largest value.
        key = fmt, (length + step) % 256, (ratio_1 + step_1) % 16, (ratio_2 + step_2) % 16
        found = groups.get(key, NO_FILES)
        files.append(found)
        costs.append(np.full(len(found), cost))
    return np.concatenate(files), np.concatenate(costs)


def find_similar(earlier, later):
    """Say for each later file whether an earlier file of the same type resembles it.

    Both tables need the columns fmt (the file type) and tlsh (the digest).
    """
    earlier_headers, earlier_bodies = split_digests(earlier)
    later_headers, later_bodies = split_digests(later)
    earlier_groups = group_files(earlier_headers)
    earlier_checksums = earlier_headers.checksum.to_numpy()
    later_checksums = later_headers.checksum.to_numpy()
    similar = np.zeros(len(later), bool)
    for key, files in group_files(later_headers).items():
        candidates, costs = near_headers(earlier_groups, *key)
        checksums, bodies = earlier_checksums[candidates], earlier_bodies[candidates]
        for file in files:
            body = later_bodies[file]
            distance = costs + (checksums != later_checksums[file])
            # The first of the four numbers already rules out most of the files.
            distance += body_distance(bodies[:, :1], body[:1])
            near = np.flatnonzero(distance <= NEAR)
            distance = distance[near] + body_distance(bodies[near, 1:], body[1:])
            similar[file] = (distance <= NEAR).any()
    return similar


def mark_similar(index):
    """List the test files and say which of them resemble an earlier file."""
    table = pq.read_table(MATRICES / "regular.parquet", columns=["fmt", "tlsh", "y"])
    files = table.to_pandas()
    files = files[files.fmt.isin(MODELED_FORMATS)].reset_index(drop=True)
    assert np.array_equal(files.y, index["y"][:REGULAR_END])
    # Rows keep their numbers here, so the test files still start at TEST_START.
    files = files[index["keep"][:REGULAR_END]]
    earlier, test = files[files.index < TEST_START], files[files.index >= TEST_START]
    return test.assign(similar=find_similar(earlier, test))


def compare_rules(index, files):
    """Count detections and false alarms among the similar files and among the others."""
    benign = calibration_benign(index)
    rows = []
    for method, seed, rule in product(METHODS, SEEDS, RULES):
        scores = read_scores(index, method, rule, seed)[rule]
        cut = threshold(scores[:TEST_OFFSET][benign], 0.001)
        flagged = test_scores(index, scores) > cut
        for similar, group in files.assign(flagged=flagged).groupby("similar"):
            malware = group.y == 1
            row = dict(method=method, train=rule, seed=seed, similar=similar)
            row.update(malicious=malware.sum(), benign=(~malware).sum())
            row.update(tp=group.flagged[malware].sum(), fp=group.flagged[~malware].sum())
            rows.append(row)
    return pd.DataFrame(rows)


def main():
    index = load_index()
    files = mark_similar(index)
    print(f"{files.similar.sum():,} of {len(files):,} test files resemble an earlier file")
    counts = compare_rules(index, files)
    counts.to_csv(RESULTS / "similar_files.csv", index=False)
    others = counts[~counts.similar].set_index(["method", "seed", "train"])
    recall = (100 * others.tp / others.malicious).unstack()
    increase = recall[["first", "last"]].sub(recall["merged"], axis=0).stack()
    print(f"Without them, one copy adds {increase.min():.2f} to {increase.max():.2f} points")


if __name__ == "__main__":
    main()
