"""Train LightGBM and the simple models on weeks 0-43, then score every later file twice.

One score uses the merged annotations and the other uses none. No regular file has
annotations in both copies, so these two scores cover every way to choose a copy.
"""

import argparse
import gc
import hashlib
import json
import time
import warnings

import numpy as np
from scipy import sparse
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression

from study.common import (
    MATRICES,
    POLICIES,
    REGULAR_END,
    RESULTS,
    SEEDS,
    STATIC_WIDTH,
    TEST_START,
    TRAIN_END,
    WORKSPACE,
    dataset_parts,
    load_index,
    masks,
)

MODELS = WORKSPACE / "models"
SCORES = WORKSPACE / "scores"
# Zero-based columns of the EMBER2024 static vector that hold categories, not quantities.
CATEGORICAL = [2, 3, 4, 5, 6, 701, 702]
ROUNDS = 300
BASE = dict(
    objective="binary",
    metric="binary_logloss",
    boosting_type="gbdt",
    learning_rate=0.08,
    num_leaves=63,
    max_depth=-1,
    min_data_in_leaf=100,
    lambda_l2=1.0,
    lambda_l1=0,
    feature_fraction=0.85,
    bagging_fraction=0.90,
    bagging_freq=1,
    max_bin=63,
    deterministic=True,
    force_col_wise=True,
    verbosity=-1,
)


def key(method, policy, seed):
    return f"{method}-{policy}-{seed}"


def checksum(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save_scores(tag, empty, merged, meta):
    assert empty.shape == merged.shape and len(empty) > REGULAR_END - TRAIN_END
    assert np.isfinite(empty).all() and np.isfinite(merged).all()
    out = SCORES / (tag + ".npz")
    np.savez(out, empty=empty, merged=merged)
    meta["sha_empty"] = hashlib.sha256(empty.tobytes()).hexdigest()
    meta["sha_merged"] = hashlib.sha256(merged.tobytes()).hexdigest()
    path = RESULTS / "runs" / (tag + ".json")
    path.write_text(json.dumps(meta, indent=2) + "\n")
    print(f"Saved {tag}", flush=True)


def available(tag):
    """Skip a model that an earlier run finished."""
    return (SCORES / (tag + ".npz")).exists() and (RESULTS / "runs" / (tag + ".json")).exists()


def linear_run(method, policy, seed, index, tokens):
    """Fit the one-bit rule (bit) or logistic regression on the names (logistic)."""
    tag = key(method, policy, seed)
    if available(tag):
        return
    start = time.monotonic()
    mask = masks(index, seed)[policy]
    y = index["y"]
    if method == "bit":
        # Add half a count to each class so neither estimated probability is exactly zero.
        state = mask[:TRAIN_END].astype(int)
        counts = np.bincount(state, minlength=2)
        malicious = np.bincount(state, weights=y[:TRAIN_END], minlength=2)
        score = (malicious + 0.5) / (counts + 1.0)
        empty = np.full(len(y) - TRAIN_END, score[0], float)
        merged = score[(index["a"][TRAIN_END:] | index["b"][TRAIN_END:]).astype(int)]
        meta = dict(
            method=method,
            policy=policy,
            seed=seed,
            n=TRAIN_END,
            n1=int(counts[1]),
            score=score.tolist(),
        )
    else:
        # Files without annotations stay in the training set as empty rows.
        X = tokens[:TRAIN_END].multiply(mask[:TRAIN_END, None]).tocsr()
        X.eliminate_zeros()
        model = LogisticRegression(solver="lbfgs", alpha=1.0, max_iter=12000, tol=1e-8)
        with warnings.catch_warnings():
            warnings.filterwarnings("error", category=ConvergenceWarning)
            model.fit(X, y[:TRAIN_END])
        assert int(model.n_iter_[0]) < 12000
        np.savez(MODELS / (tag + ".npz"), coef=model.coef_, intercept=model.intercept_)
        merged = model.predict_proba(tokens[TRAIN_END:])[:, 1].copy()
        null_score = model.predict_proba(sparse.csr_matrix((1, X.shape[1]), dtype=np.float64))[0, 1]
        empty = np.full(len(y) - TRAIN_END, null_score, float)
        meta = dict(
            method=method,
            policy=policy,
            seed=seed,
            n=TRAIN_END,
            features=X.shape[1],
            nonzero=int(X.nnz),
            iterations=int(model.n_iter_[0]),
            intercept=float(model.intercept_[0]),
        )
    meta["seconds"] = round(time.monotonic() - start, 3)
    save_scores(tag, empty, merged, meta)


def fill_matrix(X, policy, seed, method, index, tokens):
    """Write the annotation columns for one copy rule. The static columns never change."""
    mask = masks(index, seed)[policy]
    if method == "static":
        return
    if method == "plus_bit":
        X[:TRAIN_END, STATIC_WIDTH] = mask[:TRAIN_END]
        return
    for start in range(0, TRAIN_END, 32768):
        rows = slice(start, min(start + 32768, TRAIN_END))
        X[rows, STATIC_WIDTH:] = tokens[rows].toarray() * mask[rows, None]


def score_matrix(booster, method, index, tokens, threads):
    """Score every later file twice. The static features stay fixed in both views."""
    n = len(index["y"])
    empty, merged = np.empty(n - TRAIN_END), np.empty(n - TRAIN_END)
    for name, rows, keep in dataset_parts():
        if rows.start < TRAIN_END:
            continue
        target = slice(rows.start - TRAIN_END, rows.stop - TRAIN_END)
        static = np.load(MATRICES / "vectors" / (name + ".npy"), mmap_mode="r")
        if keep is not None:
            static = static[keep]
        if len(static) == 0:
            continue
        if method == "static":
            empty[target] = merged[target] = booster.predict(static, num_threads=threads)
        else:
            features = np.zeros((len(static), booster.num_feature()), dtype=np.float32)
            features[:, :STATIC_WIDTH] = static
            empty[target] = booster.predict(features, num_threads=threads)
            if method == "plus_bit":
                features[:, STATIC_WIDTH] = index["a"][rows] | index["b"][rows]
            else:
                features[:, STATIC_WIDTH:] = tokens[rows].toarray()
            merged[target] = booster.predict(features, num_threads=threads)
    absent = ~(index["a"][TRAIN_END:] | index["b"][TRAIN_END:])
    assert np.array_equal(empty[absent], merged[absent])
    return empty, merged


def boosted(method, policies, seeds, index, tokens, threads):
    """Fit LightGBM on the static features and the extra columns that `method` names.

    static has none, plus_bit has one annotation bit and any other method has the columns of `tokens`.
    """
    import lightgbm as lgb

    parameters = BASE.copy()
    parameters.update(num_threads=threads, data_random_seed=101)
    extra_columns = {"static": 0, "plus_bit": 1}.get(method, tokens.shape[1])
    width = STATIC_WIDTH + extra_columns
    work = [(p, s) for p in policies for s in seeds if not available(key(method, p, s))]
    if not work:
        return
    load = time.monotonic()
    features_matrix = np.empty((TRAIN_END, width), dtype=np.float32)
    for name, rows, _ in dataset_parts():
        if rows.start >= TRAIN_END:
            break
        features_matrix[rows, :STATIC_WIDTH] = np.load(
            MATRICES / "vectors" / (name + ".npy"), mmap_mode="r"
        )
    print("loaded", method, features_matrix.shape, round(time.monotonic() - load, 3), flush=True)
    # Only the random rule changes training examples across seeds.
    for policy in policies:
        data = None
        for seed in seeds:
            tag = key(method, policy, seed)
            if available(tag):
                continue
            print("starting", tag, time.strftime("%Y-%m-%d %H:%M:%S"), flush=True)
            build_start = time.monotonic()
            if policy == "random" or data is None:
                if data is not None:
                    del data
                    gc.collect()
                fill_matrix(features_matrix, policy, seed, method, index, tokens)
                data = lgb.Dataset(
                    features_matrix,
                    label=index["y"][:TRAIN_END],
                    categorical_feature=CATEGORICAL,
                    params=parameters,
                    free_raw_data=True,
                )
                data.construct()
            construct = round(time.monotonic() - build_start, 3)
            print(tag, "constructed", construct, flush=True)
            params = dict(parameters, seed=seed, feature_fraction_seed=seed, bagging_seed=seed)
            start = time.monotonic()
            model = lgb.train(
                params, data, num_boost_round=ROUNDS, callbacks=[lgb.log_evaluation(period=50)]
            )
            seconds = time.monotonic() - start
            assert model.current_iteration() == ROUNDS
            path = MODELS / (tag + ".txt")
            model.save_model(path)
            print(tag, "trained", round(seconds, 3), flush=True)
            start = time.monotonic()
            empty, merged = score_matrix(model, method, index, tokens, threads)
            meta = dict(
                method=method,
                policy=policy,
                seed=seed,
                n=TRAIN_END,
                features=width,
                dataset_seconds=construct,
                train_seconds=round(seconds, 3),
                scoring_seconds=round(time.monotonic() - start, 3),
                model_sha256=checksum(path),
                trees=ROUNDS,
                params=params,
                categorical_zero_based=CATEGORICAL,
            )
            save_scores(tag, empty, merged, meta)
            del model
        del data
        gc.collect()
    del features_matrix
    gc.collect()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--threads", type=int, default=14)
    args = parser.parse_args()
    index = load_index()
    assert (
        np.max(index["week"][:TRAIN_END]) == 43
        and np.min(index["week"][TRAIN_END:TEST_START]) == 44
    )
    assert np.array_equal(
        index["week"][TEST_START:REGULAR_END],
        np.repeat(np.arange(52, 64), (REGULAR_END - TEST_START) // 12),
    )
    assert (index["week"][REGULAR_END:] >= 52).all() and (index["y"][REGULAR_END:] == 1).all()
    tokens = sparse.load_npz(MATRICES / "tokens.npz")
    for directory in (MODELS, SCORES, RESULTS / "runs"):
        directory.mkdir(exist_ok=True, parents=True)
    for method in ("bit", "logistic"):
        for policy in POLICIES:
            # These fits are deterministic once the copy for each file has been chosen.
            for seed in SEEDS if policy == "random" else [SEEDS[0]]:
                linear_run(method, policy, seed, index, tokens)
    for method in ("static", "plus_bit", "plus_tokens"):
        policies = ["merged"] if method == "static" else POLICIES
        boosted(method, policies, SEEDS, index, tokens, args.threads)


if __name__ == "__main__":
    main()
