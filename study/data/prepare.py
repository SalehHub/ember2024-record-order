"""Turn the official JSON records into feature vectors and tables of metadata.

Each weekly file lists its hashes twice, in the same order. Check that the two
copies agree, keep one feature vector and record the annotations of both copies.
"""

import argparse
import concurrent.futures
import importlib.util
import time
import zipfile

import numpy as np
import orjson
import pyarrow as pa
import pyarrow.parquet as pq

from study.common import (
    CHALLENGE_FILES,
    DATA,
    FILES_BY_FORMAT,
    FILES_PER_WEEK,
    FORMATS,
    MATRICES,
    STATIC_WIDTH,
    WORKSPACE,
    week_number,
)
from study.data.pairs import FIELDS, pair, summarize

LIB = WORKSPACE / "reference"
VECTOR_DIR = MATRICES / "vectors"
META_DIR = MATRICES / "meta"
SCHEMA = pa.schema(
    [
        ("sha256", pa.string()),
        ("tlsh", pa.string()),
        ("week", pa.int16()),
        ("fmt", pa.string()),
        ("y", pa.int8()),
        ("family", pa.string()),
        ("confidence", pa.float64()),
        ("first", pa.int64()),
        ("last", pa.int64()),
        ("size", pa.int64()),
        ("entropy", pa.float64()),
        ("detections", pa.string()),
    ]
)
# The values returned by pairs.pair, in the same order. a is the first copy and b the last.
PAIR_COLUMNS = (
    ("raw_equal", pa.bool_()),
    *((f"{field}_equal", pa.bool_()) for field in FIELDS),
    *((f"{copy}_{field}", pa.int32()) for copy in ("a", "b") for field in FIELDS),
    *((field, pa.list_(pa.string())) for field in FIELDS),
)


def init():
    """Load the vectorizer once in each worker process."""
    from study.fetch import verify_reference

    global engine
    verify_reference(LIB)
    # Load only the verified reference vectorizer, without changing the import path.
    spec = importlib.util.spec_from_file_location("ember_features", LIB / "features.py")
    features = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(features)
    engine = features.PEFeatureExtractor()
    assert engine.dim == STATIC_WIDTH


def check_record(record, file_type, week):
    assert record["week_id"] == week
    assert record["file_type"] == file_type or file_type == "challenge"
    assert record["label"] in (0, 1) and len(record["sha256"]) == 64
    tlsh = record["tlsh"]
    assert isinstance(tlsh, str) and len(tlsh) == 72 and tlsh.startswith("T1"), tlsh


def metadata(record, week):
    """Return the values of SCHEMA, in the same order."""
    return (
        record["sha256"],
        record["tlsh"],
        week,
        record["file_type"],
        record["label"],
        record["family"],
        record["family_confidence"],
        record["first_submission_date"],
        record["last_analysis_date"],
        record["general"]["size"],
        record["general"]["entropy"],
        record["detection_ratio"],
    )


def read_records(file, file_type, week):
    """Vectorize one weekly file. Return the vectors, the metadata and the paired copies."""
    challenge = file_type == "challenge"
    size = CHALLENGE_FILES if challenge else FILES_BY_FORMAT[file_type]
    vectors = np.empty((size, STATIC_WIDTH), dtype=np.float32)
    rows, pairs = [], []
    waiting = {}  # First copies whose second copy has not appeared yet
    malware = 0
    for position, line in enumerate(file):
        record = orjson.loads(line)
        check_record(record, file_type, week)
        sha256 = record["sha256"]
        summary = summarize(record, line)
        if challenge:
            # Challenge records have no second copy.
            pairs.append(pair(summary, summary))
        elif position < size:
            if sha256 in waiting:
                raise ValueError(f"Week {week} {file_type}: duplicate before the second block")
            waiting[sha256] = summary
        else:
            # The second block repeats the hashes in the same order.
            if position >= 2 * size or rows[position - size][0] != sha256:
                raise ValueError(f"Week {week} {file_type}: unexpected record {position}")
            pairs.append(pair(waiting.pop(sha256), summary))
            continue
        rows.append(metadata(record, week))
        malware += record["label"]
        with np.errstate(divide="ignore", invalid="ignore"):
            vectors[position] = engine.process_raw_features(record)
    if not challenge:
        assert not waiting and len(pairs) == len(rows) == size
        assert 2 * malware == size
    return vectors[: len(rows)], rows, pairs


def load_week(job):
    """Save the vectors and the metadata of one weekly file."""
    file_type, week, archive, member = job
    tag = f"{week:02d}_{file_type}"
    meta = META_DIR / (tag + ".parquet")
    vec = VECTOR_DIR / (tag + ".npy")
    start = time.perf_counter()
    with zipfile.ZipFile(archive) as z, z.open(member) as file:
        vectors, rows, pairs = read_records(file, file_type, week)
    # Keep the reference vectorization, including any missing values as NaN.
    if np.isinf(vectors).any():
        raise ValueError(f"infinite feature in {tag}")

    table = pa.Table.from_arrays(
        [pa.array([row[i] for row in rows], type=field.type) for i, field in enumerate(SCHEMA)],
        schema=SCHEMA,
    )
    for i, (name, dtype) in enumerate(PAIR_COLUMNS):
        table = table.append_column(name, pa.array([row[i] for row in pairs], type=dtype))
    # Write to another name first, so an interrupted run leaves no partial file.
    unfinished = vec.with_suffix(".writing")
    with unfinished.open("wb") as file:
        np.save(file, vectors, allow_pickle=False)
    unfinished.replace(vec)
    unfinished = meta.with_suffix(".writing")
    pq.write_table(table, unfinished, compression="zstd")
    unfinished.replace(meta)
    seconds = round(time.perf_counter() - start, 2)
    return tag, (len(rows), int(np.isnan(vectors).sum()), seconds)


def targets():
    """List the weekly files that still have to be vectorized."""
    weeks = {"train": range(52), "test": range(52, 64), "challenge": range(64)}
    jobs = []
    for file_type in (*FORMATS, "challenge"):
        for part in ["challenge"] if file_type == "challenge" else ["train", "test"]:
            name = "challenge.zip" if part == "challenge" else f"{file_type}_{part}.zip"
            archive = DATA / name
            with zipfile.ZipFile(archive) as z:
                members = sorted(z.namelist())
            assert len(members) == len(weeks[part])
            for member in members:
                week = week_number(member)
                assert member.endswith(".jsonl") and week in weeks[part]
                tag = f"{week:02d}_{file_type}"
                saved = (META_DIR / (tag + ".parquet"), VECTOR_DIR / (tag + ".npy"))
                if not all(path.exists() for path in saved):
                    jobs.append((file_type, week, archive, member))
    return jobs


def join_metadata():
    """Join the weekly tables into one for the regular files and one for the challenge."""
    sizes = {"regular": 64 * FILES_PER_WEEK, "challenge": CHALLENGE_FILES}
    for name, size in sizes.items():
        types = FORMATS if name == "regular" else ["challenge"]
        sources = [META_DIR / f"{week:02d}_{t}.parquet" for week in range(64) for t in types]
        # Leave out the lists of names to keep the joined table small.
        schema = pa.schema([f for f in pq.read_schema(sources[0]) if f.name not in FIELDS])
        total = 0
        joined = MATRICES / (name + ".parquet")
        with pq.ParquetWriter(joined, schema, compression="zstd") as writer:
            for path in sources:
                table = pq.read_table(path, columns=schema.names)
                total += table.num_rows
                writer.write_table(table)
        assert total == size
        print(name, total, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=12)
    args = parser.parse_args()
    for directory in (VECTOR_DIR, META_DIR):
        directory.mkdir(parents=True, exist_ok=True)
    jobs = targets()
    print("vectorizing", len(jobs), "members", flush=True)
    if jobs:
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=args.jobs, initializer=init
        ) as pool:
            for item in pool.map(load_week, jobs):
                print(*item, flush=True)
    join_metadata()


if __name__ == "__main__":
    main()
