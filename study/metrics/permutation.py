"""Test whether the names themselves matter, or only how many names a file has.

Give each annotated test file the names of another file, its donor. Both have the
same week, file type and three annotation counts. The choice never uses a label.
"""

import argparse
import hashlib

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy import sparse

from study.common import (
    MATRICES,
    REGULAR_END,
    RESULTS,
    SEEDS,
    STATIC_WIDTH,
    TEST_FILES,
    TEST_START,
    TRAIN_END,
    WORKSPACE,
    dataset_parts,
    load_index,
    masks,
)
from study.data.pairs import FIELDS
from study.metrics.bounds import threshold
from study.metrics.evaluate import calibration_benign
from study.models.count_control import count_columns

REPETITIONS = 20
SEED = 6119708
POLICIES = ("first", "last", "merged")


def strata(week, fmt, counts):
    """Number the groups of files that may exchange names, and return the group sizes."""
    if counts.shape != (len(week), len(FIELDS)) or len(week) != len(fmt) or np.any(counts < 0):
        raise ValueError("Need one week, format and three nonnegative counts per row")
    keys = np.column_stack((week, fmt, counts))
    _, groups, size = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    return groups.ravel(), size


def donors(group, rng):
    """Shuffle the files within each group and return the donor of each file."""
    # List the files by group twice, in their own order and in a random order.
    # Both lists have the groups in the same places, so pair them item by item.
    order = np.argsort(group, kind="stable")
    draw = rng.permutation(len(group))
    donor = np.empty_like(order)
    donor[order] = draw[np.argsort(group[draw], kind="stable")]
    assert np.array_equal(group, group[donor])
    assert np.all(np.bincount(donor, minlength=len(group)) == 1)
    return donor


def assignments(week, fmt, counts, packed, policy):
    """Draw the donors several times. Return a summary, the changed files and their donors."""
    grouped, size = strata(week, fmt, counts)
    rng = np.random.default_rng(SEED + POLICIES.index(policy))
    result = []
    for rep in range(REPETITIONS):
        donor = donors(grouped, rng)
        assert np.array_equal(counts, counts[donor])
        assert np.array_equal(week, week[donor]) and np.array_equal(fmt, fmt[donor])
        changed = np.any(packed != packed[donor], axis=1)
        information = dict(
            draw=rep + 1,
            annotated=len(grouped),
            groups=len(size),
            singletons=int((size == 1).sum()),
            reassigned=int((np.arange(len(donor)) != donor).sum()),
            changed=int(changed.sum()),
            donor_sha256=hashlib.sha256(donor.astype("<i4").tobytes()).hexdigest(),
        )
        result.append((information, np.flatnonzero(changed), donor[changed]))
    return result


def static_test(distinct):
    data = np.empty((REGULAR_END - TEST_START, STATIC_WIDTH), dtype=np.float32)
    filled = 0
    for name, rows, keep in dataset_parts():
        if rows.start < TEST_START:
            continue
        if rows.start >= REGULAR_END:
            break
        assert keep is None and rows.start - TEST_START == filled
        values = np.load(MATRICES / "vectors" / (name + ".npy"), mmap_mode="r")
        data[filled : filled + len(values)] = values
        filled += len(values)
    assert filled == len(data)
    return data[distinct]


def predict(booster, static, names, counts, threads, rows, donor):
    """Score `rows` with the names of the `donor` rows. All other inputs stay their own."""
    width = booster.num_feature()
    # A model with counts has three more columns between the static features and the names.
    use_counts = width > STATIC_WIDTH + names.shape[1]
    scores = np.empty(len(rows), float)
    batch = 32768
    buffer = np.empty((batch, width), dtype=np.float32)
    for start in range(0, len(rows), batch):
        own = rows[start : start + batch]
        inputs = buffer[: len(own)]
        inputs[:, :STATIC_WIDTH] = static[own]
        if use_counts:
            inputs[:, STATIC_WIDTH : STATIC_WIDTH + len(FIELDS)] = counts[own]
        inputs[:, -names.shape[1] :] = names[donor[start : start + batch]]
        scores[start : start + len(own)] = booster.predict(inputs, num_threads=threads)
    assert np.all(np.isfinite(scores))
    return scores


def load_test(index):
    """Load the static features, names and counts of the distinct test files."""
    keep = index["keep"][TEST_START:REGULAR_END]
    rows = np.flatnonzero(keep) + TEST_START
    assert len(rows) == TEST_FILES
    table = sparse.load_npz(MATRICES / "tokens.npz")[rows]
    counts = count_columns(table).toarray()
    names = table.toarray().astype(np.uint8)
    assert (names <= 1).all() and np.array_equal(names.sum(axis=1), counts.sum(axis=1))
    assert np.array_equal(names.any(axis=1), (index["a"] | index["b"])[rows])
    return rows, static_test(keep), names, counts


def summarize(malware, before, after):
    """Count the detections and false alarms before and after, and those gained or lost."""
    row = {}
    for prefix, files in (("tp", malware), ("fp", ~malware)):
        row[prefix + "_before"] = int(np.sum(before & files))
        row[prefix + "_added"] = int(np.sum(~before & after & files))
        row[prefix + "_removed"] = int(np.sum(before & ~after & files))
        row[prefix + "_after"] = int(np.sum(after & files))
    return row


def evaluate(threads):
    index = load_index()
    rows, static, names, counts = load_test(index)
    malware = index["y"][rows].astype(bool)
    benign = calibration_benign(index)
    everyone = np.arange(len(rows))
    results = []
    for policy in POLICIES:
        annotated = masks(index)[policy]
        active = np.flatnonzero(annotated[rows])
        draws = assignments(
            index["week"][rows][active],
            index["typ"][rows][active],
            counts[active],
            np.packbits(names[active], axis=1),
            policy,
        )
        # Positions in a draw refer to the annotated files. Translate them to test files.
        draws = [(report, active[own], active[donor]) for report, own, donor in draws]
        changed = np.zeros((REPETITIONS, len(rows)), dtype=bool)
        for number, (_, own, donor) in enumerate(draws):
            changed[number, own] = True
            assert np.all(np.any(names[own] != names[donor], axis=1))
        print(
            policy, len(active), "annotated files in", draws[0][0]["groups"], "groups", flush=True
        )

        visible = names.copy()
        visible[~annotated[rows]] = 0
        for method in ["plus_tokens", "counts_names"] if policy == "merged" else ["plus_tokens"]:
            for seed in SEEDS:
                tag = f"{method}-{policy}-{seed}"
                model = lgb.Booster(model_file=str(WORKSPACE / "models" / f"{tag}.txt"))
                extra = len(FIELDS) if method == "counts_names" else 0
                assert model.num_feature() == STATIC_WIDTH + names.shape[1] + extra
                with np.load(WORKSPACE / "scores" / f"{tag}.npz") as saved:
                    native = np.where(annotated[TRAIN_END:], saved["merged"], saved["empty"])
                cut = threshold(native[: len(benign)][benign], 0.001)
                original = native[rows - TRAIN_END]
                before = original > cut
                # Without a permutation, the model must reproduce its saved scores.
                check = predict(model, static, visible, counts, threads, everyone, everyone)
                assert np.array_equal(check, original), (tag, np.max(np.abs(check - original)))
                for number, (report, own, donor) in enumerate(draws):
                    after = before.copy()
                    after[own] = predict(model, static, names, counts, threads, own, donor) > cut
                    # Only files that received different names may change.
                    assert not np.any((after != before) & ~changed[number])
                    info = dict(method=method, train=policy, seed=seed, cut=cut, **report)
                    results.append({**info, **summarize(malware, before, after)})
                print("verified original and permuted", tag, flush=True)
    RESULTS.mkdir(exist_ok=True, parents=True)
    table = pd.DataFrame(results)
    table.to_csv(RESULTS / "name_permutation.csv", index=False, float_format="%.17g")
    columns = ["changed", "tp_before", "tp_after", "fp_before", "fp_after"]
    print(table.groupby(["method", "train", "seed"])[columns].mean().to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--threads", type=int, default=14)
    args = parser.parse_args()
    evaluate(args.threads)
