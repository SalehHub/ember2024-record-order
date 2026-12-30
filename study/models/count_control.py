"""Train LightGBM on merged records with annotation counts, with and without the names.

The comparison shows whether the names add anything beyond how many a file has.
"""

import argparse
import json

import numpy as np
from scipy import sparse

from study.common import MATRICES, SEEDS, load_index
from study.data.pairs import FIELDS
from study.models.fit import boosted


def count_columns(x):
    """Count distinct training-vocabulary names separately for caps, ttps and mbc."""
    vocab = json.loads((MATRICES / "vocab.json").read_text())
    assert x.shape[1] == len(vocab)
    field = np.zeros((len(vocab), len(FIELDS)), dtype=np.int32)
    for name, col in vocab.items():
        field[col, FIELDS.index(name.split(" ", 1)[0])] = 1
    assert np.all(field.sum(axis=1) == 1)
    counts = x.astype(np.int32) @ field
    assert np.array_equal(counts.sum(axis=1), np.diff(x.indptr))
    return sparse.csr_matrix(counts, dtype=np.int32)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--threads", type=int, default=14)
    args = parser.parse_args()
    x = sparse.load_npz(MATRICES / "tokens.npz")
    counts = count_columns(x)
    index = load_index()
    for method, extras in [
        ("counts", counts),
        ("counts_names", sparse.hstack((counts, x), format="csr")),
    ]:
        print("ablation", method, extras.shape, flush=True)
        boosted(method, ["merged"], SEEDS, index, extras, args.threads)


if __name__ == "__main__":
    main()
