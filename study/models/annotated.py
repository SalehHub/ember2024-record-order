"""Repeat the comparison using only files that have annotations in the merged record.

Train on weeks 0-43 and score weeks 44-63, without repeated hashes or challenge
files. Every file is annotated here, so the presence of annotations is no longer a clue.
"""

import argparse
import gc
import json
import time

import numpy as np
from scipy import sparse

from study.common import (
    ANNOTATED_LATER,
    EXTRA_SEEDS,
    MATRICES,
    NAME_COUNT,
    REGULAR_END,
    RESULTS,
    SEEDS,
    STATIC_WIDTH,
    TEST_START,
    TRAIN_END,
    WORKSPACE,
    dataset_parts,
    load_index,
)
from study.data.pairs import FIELDS
from study.models.count_control import count_columns
from study.models.fit import BASE, CATEGORICAL, ROUNDS, checksum

# Letters name the model inputs, in column order: S = static features,
# C = the number of names in each annotation field, A = the annotation names.
WIDTH = {
    "S": STATIC_WIDTH,
    "SA": STATIC_WIDTH + NAME_COUNT,
    "SC": STATIC_WIDTH + len(FIELDS),
    "SCA": STATIC_WIDTH + len(FIELDS) + NAME_COUNT,
}
HERE = WORKSPACE / "annotated"
RECORDS = RESULTS / "annotated_runs"


def population():
    """Return the selected rows, the index, the names and the counts of the regular files."""
    index = {name: a[:REGULAR_END] for name, a in load_index().items()}
    present = index["a"] | index["b"]
    selected = present & index["keep"]
    assert index["keep"][:TEST_START].all() and not (index["a"] & index["b"]).any()
    # Benign and malicious files in the training, calibration and test weeks.
    for rows, sizes in [
        (slice(0, TRAIN_END), [748452, 895307]),
        (slice(TRAIN_END, TEST_START), [142813, 154440]),
        (slice(TEST_START, REGULAR_END), [192714, 240772]),
    ]:
        assert np.array_equal(np.bincount(index["y"][rows][selected[rows]]), sizes)
    names = sparse.load_npz(MATRICES / "tokens.npz").tocsr()[:REGULAR_END]
    assert names.shape == (REGULAR_END, NAME_COUNT) and (names.data == 1).all()
    assert np.array_equal(present, np.diff(names.indptr) > 0)
    assert np.all(names[:TRAIN_END][selected[:TRAIN_END]].getnnz(axis=0) > 0)
    return selected, index, names, count_columns(names)


def matrices(kind, selected, names, counts, training):
    """Yield the model inputs of each weekly file, for the training weeks or the later ones."""
    for name, rows, _ in dataset_parts():
        if rows.start >= REGULAR_END or (training and rows.start >= TRAIN_END):
            break
        if not training and rows.start < TRAIN_END:
            continue
        keep = selected[rows]
        static = np.load(MATRICES / "vectors" / (name + ".npy"), mmap_mode="r")
        assert static.dtype == np.float32 and static.shape == (len(keep), STATIC_WIDTH)
        block = np.empty((int(keep.sum()), WIDTH[kind]), dtype=np.float32)
        block[:, :STATIC_WIDTH] = static[keep]
        if "C" in kind:
            block[:, STATIC_WIDTH : STATIC_WIDTH + len(FIELDS)] = counts[rows][keep].toarray()
        if "A" in kind:
            block[:, -names.shape[1] :] = names[rows][keep].toarray()
        yield block


def training_set(kind, features, y, parameters):
    import lightgbm as lgb

    x = np.empty((len(y), WIDTH[kind]), dtype=np.float32)
    filled = 0
    for block in matrices(kind, *features, training=True):
        x[filled : filled + len(block)] = block
        filled += len(block)
    assert filled == len(y)
    dataset = lgb.Dataset(x, label=y, categorical_feature=CATEGORICAL, params=parameters)
    dataset.construct()
    return dataset


def train(kind, seeds, features, y, threads):
    import lightgbm as lgb

    parameters = dict(BASE, data_random_seed=101, num_threads=threads)
    print("Constructing", kind, len(y), WIDTH[kind], flush=True)
    dataset = training_set(kind, features, y, parameters)
    gc.collect()
    for seed in seeds:
        tag = f"{kind}-{seed}"
        print("Fitting", tag, flush=True)
        params = dict(parameters, seed=seed, feature_fraction_seed=seed, bagging_seed=seed)
        started = time.monotonic()
        model = lgb.train(params, dataset, num_boost_round=ROUNDS)
        elapsed = time.monotonic() - started
        assert model.current_iteration() == ROUNDS
        model_path = HERE / (tag + ".txt")
        model.save_model(model_path)
        scores = np.concatenate(
            [
                model.predict(x, num_threads=threads)
                for x in matrices(kind, *features, training=False)
            ]
        )
        assert scores.shape == (ANNOTATED_LATER,) and np.all((scores >= 0) & (scores <= 1))
        score_path = HERE / (tag + ".npy")
        np.save(score_path, scores, allow_pickle=False)
        info = dict(
            tag=tag,
            rows_fit=len(y),
            rows_later=len(scores),
            columns=WIDTH[kind],
            categorical_zero_based=CATEGORICAL,
            train_seconds=round(elapsed, 3),
            model_sha256=checksum(model_path),
            scores_sha256=checksum(score_path),
            rounds=ROUNDS,
            params=params,
            lightgbm=lgb.__version__,
        )
        (RECORDS / (tag + ".json")).write_text(json.dumps(info, indent=2) + "\n")
        print(tag, info["scores_sha256"], round(elapsed, 1), "s training", flush=True)
        del model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=10)
    parser.add_argument(
        "--extra-seeds",
        action="store_true",
        help="Repeat the two count controls with seeds 101 to 107",
    )
    args = parser.parse_args()
    kinds, seeds = (("SC", "SCA"), EXTRA_SEEDS) if args.extra_seeds else (tuple(WIDTH), SEEDS)
    HERE.mkdir(parents=True, exist_ok=True)
    RECORDS.mkdir(parents=True, exist_ok=True)
    selected, index, names, counts = population()
    if not args.extra_seeds:
        later = selected.copy()
        later[:TRAIN_END] = False
        np.savez(HERE / "index.npz", **{k: index[k][later] for k in ("y", "week", "typ")})
    y = index["y"][:TRAIN_END][selected[:TRAIN_END]]
    for kind in kinds:
        pending = []
        for seed in seeds:
            tag = f"{kind}-{seed}"
            record = RECORDS / (tag + ".json")
            if record.exists():
                info = json.loads(record.read_text())
                assert checksum(HERE / (tag + ".txt")) == info["model_sha256"]
                assert checksum(HERE / (tag + ".npy")) == info["scores_sha256"]
            else:
                pending.append(seed)
        if pending:
            train(kind, pending, (selected, names, counts), y, args.threads)
            gc.collect()


if __name__ == "__main__":
    main()
