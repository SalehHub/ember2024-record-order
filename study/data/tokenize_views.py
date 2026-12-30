"""Turn the merged annotation names into a binary matrix.

Only names from the training weeks get a column. The module also saves index.npz,
which describes every row of the matrices. See common.load_index.
"""

import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.sparse import csr_matrix, save_npz, vstack

from study.common import (
    MATRICES,
    MODELED_FORMATS,
    REGULAR_END,
    RESULTS,
    TEST_START,
    TRAIN_END,
    dataset_parts,
)
from study.data.pairs import FIELDS


def read_part(name, keep):
    copies = [f"{copy}_{field}" for copy in ("a", "b") for field in FIELDS]
    table = pq.read_table(
        MATRICES / "meta" / (name + ".parquet"), columns=[*FIELDS, "week", "y", "fmt", *copies]
    )
    return table if keep is None else table.filter(pa.array(keep))


def training_vocabulary(parts):
    """Give each name in the training weeks a column, in sorted order."""
    names = set()
    for name, rows, _ in parts:
        if rows.start >= TRAIN_END:
            break
        table = pq.read_table(MATRICES / "meta" / (name + ".parquet"), columns=list(FIELDS))
        for field in FIELDS:
            values = table[field].combine_chunks().values.unique().to_pylist()
            names.update(field + " " + value for value in values)
    return {term: column for column, term in enumerate(sorted(names))}


def encode(table, vocabulary):
    """Return a binary matrix, the number of names read and the number without a column."""
    rows, columns = [], []
    total = unknown = 0
    for field in FIELDS:
        lists = table[field].combine_chunks()
        # Look up each different name once, then apply the result to every occurrence.
        encoded = lists.values.dictionary_encode()
        lookup = np.array(
            [vocabulary.get(field + " " + name, -1) for name in encoded.dictionary.to_pylist()],
            dtype="int32",
        )
        column = lookup[encoded.indices.to_numpy()]
        row = np.repeat(np.arange(table.num_rows, dtype="int32"), np.diff(lists.offsets.to_numpy()))
        known = column >= 0
        rows.append(row[known])
        columns.append(column[known])
        total += len(column)
        unknown += int((~known).sum())
    row, column = np.concatenate(rows), np.concatenate(columns)
    ones = np.ones(len(row), np.uint8)
    matrix = csr_matrix((ones, (row, column)), shape=(table.num_rows, len(vocabulary)))
    assert matrix.nnz == len(row) and (matrix.nnz == 0 or matrix.max() == 1)
    return matrix, total, unknown


def period(row):
    for name, end in (("fit", TRAIN_END), ("cal", TEST_START), ("test", REGULAR_END)):
        if row < end:
            return name
    return "challenge"


def main():
    parts = list(dataset_parts())
    vocabulary = training_vocabulary(parts)
    (MATRICES / "vocab.json").write_text(json.dumps(vocabulary, ensure_ascii=False))
    print("vocabulary", len(vocabulary), "training terms", flush=True)

    size = parts[-1][1].stop
    first, last = np.zeros(size, bool), np.zeros(size, bool)
    file_type, week, y = (np.empty(size, np.int8) for _ in range(3))
    periods = ("fit", "cal", "test", "challenge")
    stats = {split: dict(tokens=0, unseen=0, empty_seen=0) for split in periods}
    matrices = []
    for name, rows, keep in parts:
        table = read_part(name, keep)
        assert rows.stop - rows.start == table.num_rows
        week[rows] = table["week"].to_numpy()
        y[rows] = table["y"].to_numpy()
        file_type[rows] = [MODELED_FORMATS.index(fmt) for fmt in table["fmt"].to_pylist()]
        first[rows], last[rows] = (
            np.logical_or.reduce([table[f"{copy}_{field}"].to_numpy() > 0 for field in FIELDS])
            for copy in ("a", "b")
        )
        annotated = first[rows] | last[rows]
        split = period(rows.start)
        if split != "challenge":
            assert not (first[rows] & last[rows]).any(), name
        matrix, total, unknown = encode(table, vocabulary)
        stats[split]["tokens"] += total
        stats[split]["unseen"] += unknown
        # Annotated files whose names all lie outside the vocabulary.
        stats[split]["empty_seen"] += int(np.sum(annotated & (matrix.getnnz(axis=1) == 0)))
        matrices.append(matrix)

    matrix = vstack(matrices, format="csr")
    assert matrix.shape == (size, len(vocabulary))
    has_names = matrix[:TRAIN_END].getnnz(axis=1) > 0
    assert np.array_equal(has_names, (first | last)[:TRAIN_END])
    save_npz(MATRICES / "tokens.npz", matrix, compressed=False)
    # data.audit saved these two columns for the regular files only.
    keep = np.r_[np.load(MATRICES / "keep.npy"), np.ones(size - REGULAR_END, dtype=bool)]
    utcweek = np.r_[np.load(MATRICES / "utcweek.npy"), week[REGULAR_END:]]
    np.savez(
        MATRICES / "index.npz",
        y=y,
        week=week,
        typ=file_type,
        a=first,
        b=last,
        keep=keep,
        utcweek=utcweek,
    )
    stats["vocabulary"] = {
        field: sum(term.startswith(field + " ") for term in vocabulary) for field in FIELDS
    }
    (RESULTS / "vocabulary.json").write_text(json.dumps(stats, indent=2) + "\n")
    print("shape", matrix.shape, "nonzeros", matrix.nnz, stats, flush=True)


if __name__ == "__main__":
    main()
