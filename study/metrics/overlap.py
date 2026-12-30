"""Check whether repeated static vectors or malware families explain the results."""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from study.common import (
    MATRICES,
    MODELED_FORMATS,
    REGULAR_END,
    RESULTS,
    TEST_FILES,
    TEST_START,
    dataset_parts,
    load_index,
)
from study.metrics.bounds import auc, threshold
from study.metrics.evaluate import (
    TEST_OFFSET,
    binary_metrics,
    calibration_benign,
    labels_to_run,
    read_scores,
    test_files,
    test_scores,
)


def vector_digests(name):
    table = np.load(MATRICES / "vectors" / (name + ".npy"), mmap_mode="r")
    assert np.isfinite(table).all() and table.dtype == np.float32
    # Zero may be signed. Treat numerically equal vectors as identical.
    values = np.ascontiguousarray(table, dtype="<f4").copy()
    values[values == 0] = 0.0
    return np.asarray([hashlib.sha256(row).digest() for row in values], dtype="|V32")


def load_digests(jobs):
    """Hash every static vector once and reuse the saved hashes later."""
    path = MATRICES / "vector_hashes.npy"
    if not path.exists():
        names = [name for name, rows, _ in dataset_parts() if rows.start < REGULAR_END]
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            digests = np.concatenate(list(pool.map(vector_digests, names)))
        assert digests.shape == (REGULAR_END,)
        unfinished = path.with_suffix(".writing")
        with unfinished.open("wb") as file:
            np.save(file, digests, allow_pickle=False)
        unfinished.replace(path)
    return np.load(path, allow_pickle=False)


def load_files(index, jobs):
    """Return one row per distinct file, with its family and the hash of its static vector."""
    digests = load_digests(jobs)
    files = pq.read_table(
        MATRICES / "regular.parquet", columns=["fmt", "week", "family", "y"]
    ).to_pandas()
    files = files[files.fmt.isin(MODELED_FORMATS)].reset_index(drop=True)
    assert np.array_equal(index["y"][:REGULAR_END], files.y.to_numpy())
    assert np.array_equal(index["week"][:REGULAR_END], files.week.to_numpy())
    formats = np.asarray(MODELED_FORMATS)[index["typ"][:REGULAR_END]]
    assert np.array_equal(formats, files["fmt"].to_numpy())
    files["vector"] = pd.Series([digest.tobytes() for digest in digests], dtype=object)
    return files.loc[index["keep"][:REGULAR_END]]


def overlap(index, jobs):
    """Count the overlap and return the groups of test files to evaluate.

    The first result maps a group name to its test files. The second maps a
    group of malware to its files and their family numbers.
    """
    files = load_files(index, jobs)
    earlier, test = files[files.week < 52], files[files.week >= 52]
    assert len(earlier) == TEST_START and len(test) == TEST_FILES
    seen_vector = test.vector.isin(earlier.vector).to_numpy()
    repeated_in_test = test.vector.duplicated(keep="first").to_numpy()
    training = earlier[earlier.week < 44]
    calibration = earlier[earlier.week >= 44]
    labels_per_vector = test.groupby("vector", sort=False).y.nunique()
    stats = {
        "test": len(test),
        "repeated_from_fit": int(test.vector.isin(training.vector).sum()),
        "repeated_from_calibration": int(test.vector.isin(calibration.vector).sum()),
        "repeated_from_either": int(seen_vector.sum()),
        "within_test_later": int(repeated_in_test.sum()),
        "test_duplicate_groups_mixed_labels": int((labels_per_vector > 1).sum()),
        "no_prior_and_first_test": int((~seen_vector & ~repeated_in_test).sum()),
        "distinct_prior": int(earlier.vector.nunique()),
        "distinct_test": int(test.vector.nunique()),
    }
    vector_groups = {
        "all": np.ones(len(test), bool),
        "no_prior": ~seen_vector,
        "no_prior_one_per_vector": ~seen_vector & ~repeated_in_test,
    }

    malware = test.y.to_numpy() == 1
    named = test.family.notna().to_numpy()
    seen_family = test.family.isin(earlier.family.dropna().unique()).to_numpy()
    family_groups = {}
    for name, selected in (
        ("prior_name", seen_family),
        ("new_name", named & ~seen_family),
        ("no_name", ~named),
    ):
        selected = selected & malware
        numbers, families = pd.factorize(test.family[selected], sort=False)
        family_groups[name] = selected, numbers
        stats[name] = {"malware": int(selected.sum()), "names": len(families)}
    assert sum(selected.sum() for selected, _ in family_groups.values()) == malware.sum()
    print(json.dumps(stats), flush=True)
    (RESULTS / "overlap.json").write_text(json.dumps(stats, indent=2) + "\n")
    return vector_groups, family_groups


def mean_family_recall(detected, numbers):
    """Average the recall of the families, so that a large family counts once."""
    return np.mean(np.bincount(numbers, weights=detected.astype(int)) / np.bincount(numbers))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    index = load_index()
    vector_groups, family_groups = overlap(index, args.jobs)
    y = test_files(index)["y"]
    benign = calibration_benign(index)
    vector_rows, family_rows = [], []
    for method, policy, seed in labels_to_run():
        scores = read_scores(index, method, policy, seed)
        cut = threshold(scores[policy][:TEST_OFFSET][benign], 0.001)
        for view in dict.fromkeys([policy, "merged", "empty"]):
            info = dict(method=method, train=policy, seed=seed, view=view, cut=cut)
            test = test_scores(index, scores[view])
            for name, selected in vector_groups.items():
                vector_rows.append(
                    {
                        **info,
                        "stratum": name,
                        "n": int(selected.sum()),
                        "auc": auc(y[selected], test[selected]),
                        **binary_metrics(y[selected], test[selected] > cut),
                    }
                )
            for name, (selected, numbers) in family_groups.items():
                detected = test[selected] > cut
                by_family = np.nan if name == "no_name" else mean_family_recall(detected, numbers)
                family_rows.append(
                    {
                        **info,
                        "stratum": name,
                        "n": int(selected.sum()),
                        "detected": int(detected.sum()),
                        "recall": detected.mean(),
                        "family_mean_recall": by_family,
                    }
                )
    for name, rows in (("vector_controls", vector_rows), ("family_controls", family_rows)):
        pd.DataFrame(rows).to_csv(RESULTS / f"{name}.csv", index=False, float_format="%.17g")


if __name__ == "__main__":
    main()
