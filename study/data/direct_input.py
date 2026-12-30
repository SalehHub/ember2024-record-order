"""Build a sample of model inputs from the raw JSON again, by a second path.

This path uses the standard JSON decoder, the pandas drop_duplicates method and its own
encoding of the names. It checks every test file for all six file types, and
builds full inputs for 32 random files in each week of the four modeled types.
"""

import argparse
import json
import zipfile
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from study.common import (
    DATA,
    FORMATS,
    MATRICES,
    MODELED_FORMATS,
    REGULAR_END,
    RESULTS,
    TEST_START,
    TRAIN_END,
    dataset_parts,
    load_index,
    week_number,
)
from study.data import prepare

SAMPLE = 32


def start():
    """Load the vectorizer and the vocabulary once in each worker process."""
    global vocabulary
    prepare.init()
    vocabulary = json.loads((MATRICES / "vocab.json").read_text())


def encode(record):
    """Mark the names of one record and count them for each field."""
    marks = np.zeros(len(vocabulary), dtype=np.uint8)
    counts = []
    for field, group, item in [
        ("caps", "Namespace", "Capability"),
        ("ttps", "Tactic", "Technique"),
        ("mbc", "Objective", "Behavior"),
    ]:
        before = int(marks.sum())
        for entry in record[field]:
            name = json.dumps(
                [entry[group], entry[item]], ensure_ascii=False, separators=(",", ":")
            )
            column = vocabulary.get(field + " " + name)
            if column is not None:
                marks[column] = 1
        counts.append(int(marks.sum()) - before)
    return marks, np.asarray(counts, dtype=np.int32)


def read_member(file_type, member, wanted):
    """Read one weekly file. Build full inputs only for the hashes in `wanted`."""
    hashes, labels, annotated, samples = [], [], [], []
    with zipfile.ZipFile(DATA / (file_type + "_test.zip")) as z, z.open(member) as file:
        for line in file:
            record = json.loads(line)
            sha256 = record["sha256"]
            present = bool(record["caps"] or record["ttps"] or record["mbc"])
            hashes.append(sha256)
            labels.append(record["label"])
            annotated.append(present)
            if sha256 in wanted:
                static = prepare.engine.process_raw_features(record)
                samples.append((sha256, present, static, *encode(record)))
    return pd.DataFrame({"sha256": hashes, "y": labels, "any": annotated}), samples


def check_copies(records, saved):
    """Compare what pandas keeps with the saved metadata. Count the annotated files kept."""
    assert len(records) == 2 * len(saved)
    default = records.drop_duplicates(subset="sha256")
    assert default.equals(records.drop_duplicates(subset="sha256", keep="first"))
    counts = {}
    for rule, prefix in (("first", "a_"), ("last", "b_")):
        kept = records.drop_duplicates(subset="sha256", keep=rule)
        assert np.array_equal(kept.sha256.to_numpy(), saved.sha256.to_numpy())
        assert np.array_equal(kept.y.to_numpy(), saved.y.to_numpy())
        present = saved.filter(regex="^" + prefix).sum(axis=1).to_numpy() > 0
        assert np.array_equal(kept["any"].to_numpy(), present)
        counts[rule] = int(kept["any"].sum())
    return counts


def check_member(job):
    tag, member, file_type, week, offset = job
    saved = pq.read_table(
        MATRICES / "meta" / (tag + ".parquet"),
        columns=["sha256", "y", "a_caps", "a_ttps", "a_mbc", "b_caps", "b_ttps", "b_mbc"],
    ).to_pandas()
    wanted = set()
    if file_type in MODELED_FORMATS:
        # Uniformly sample positions from each file before inspecting any outcomes.
        rng = np.random.default_rng(9771 + week + 100 * FORMATS.index(file_type))
        chosen = rng.choice(len(saved), SAMPLE, replace=False)
        wanted = set(saved.sha256.iloc[chosen])
    records, samples = read_member(file_type, member, wanted)
    counts = check_copies(records, saved)

    rows = []
    if wanted:
        position = {sha256: i for i, sha256 in enumerate(saved.sha256)}
        vectors = np.load(MATRICES / "vectors" / (tag + ".npy"), mmap_mode="r")
        seen = set()
        for sha256, present, static, names, name_counts in samples:
            row = position[sha256]
            assert np.array_equal(static, vectors[row])
            is_last = sha256 in seen
            rows.append((offset + row - TRAIN_END, is_last, present, static, names, name_counts))
            seen.add(sha256)
        assert len(rows) == 2 * len(wanted) == 2 * SAMPLE
    summary = {
        "week": week,
        "format": file_type,
        "rows": len(records),
        "pairs": len(saved),
        "spot_checks": len(wanted),
        **counts,
    }
    return summary, rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=5)
    args = parser.parse_args()
    offsets = {
        name: rows.start
        for name, rows, _ in dataset_parts()
        if TEST_START <= rows.start < REGULAR_END
    }
    jobs = []
    for file_type in FORMATS:
        with zipfile.ZipFile(DATA / (file_type + "_test.zip")) as z:
            for member in sorted(z.namelist()):
                week = week_number(member)
                tag = f"{week:02d}_{file_type}"
                jobs.append((tag, member, file_type, week, offsets.get(tag)))
    checks, rows = [], []
    with ProcessPoolExecutor(max_workers=args.jobs, initializer=start) as pool:
        for summary, inputs in pool.map(check_member, jobs):
            checks.append(summary)
            rows.extend(inputs)
            if len(checks) % 12 == 0:
                print("checked", len(checks), "of", len(jobs), flush=True)
    table = pd.DataFrame(checks)
    table.to_csv(RESULTS / "direct_audit.csv", index=False)
    assert table.rows.sum() == 1212000 and table.spot_checks.sum() == 1536

    columns = ("offset", "last", "presence", "static", "names", "counts")
    sample = {
        name: np.asarray(values)
        for name, values in zip(columns, zip(*rows, strict=True), strict=True)
    }
    # Compare the sample with the index used by all other modules.
    index = load_index()
    row, is_last = sample["offset"] + TRAIN_END, sample["last"]
    assert np.array_equal(sample["presence"], np.where(is_last, index["b"][row], index["a"][row]))
    assert np.array_equal(sample["presence"], sample["names"].any(axis=1))
    assert set(row[is_last]) == set(row[~is_last])
    np.savez(MATRICES / "direct.npz", **sample)
    print("verified all test members and", len(rows), "direct inputs")


if __name__ == "__main__":
    main()
