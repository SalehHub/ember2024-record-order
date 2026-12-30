"""Score a sample of files again from the raw records and compare with the saved scores.

data.direct_input built these inputs by a second path. The MLPs run here in
NumPy, separately from the PyTorch code that trained them.
"""

import json

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.special import expit

from study.common import MATRICES, RESULTS, TEST_START, TRAIN_END, WORKSPACE, load_index
from study.metrics.bounds import threshold
from study.metrics.evaluate import calibration_benign, labels_to_run
from study.metrics.observed_names import forward

MODELS = WORKSPACE / "models"


def standardize(static):
    """Apply the scaling learned on the training weeks to the original vectors."""
    static = np.nan_to_num(static, nan=0.0)
    with np.load(MATRICES / "moments.npz") as stats:
        scaled = np.sign(static) * np.log1p(np.abs(static))
        scaled = np.clip((scaled - stats["mu"]) / stats["sd"], -5, 5)
        scaled[:, ~stats["keep"]] = 0
    return scaled


def predict(method, tag, record, sample):
    static, names = sample["static"], sample["names"]
    if method == "bit":
        return np.array(record["score"])[sample["presence"].astype(int)]
    if method == "logistic":
        with np.load(MODELS / f"{tag}.npz") as model:
            return expit(names @ model["coef"].ravel() + float(model["intercept"][0]))
    if method.startswith("mlp"):
        inputs = standardize(static)
        if method == "mlp_tokens":
            inputs = np.column_stack((inputs, names))
        with np.load(MODELS / f"{tag}.npz") as weights:
            return expit(forward(inputs, weights))
    extra_columns = {
        "static": [],
        "plus_bit": [sample["presence"]],
        "plus_tokens": [names],
        "counts": [sample["counts"]],
        "counts_names": [sample["counts"], names],
    }
    inputs = np.column_stack([static, *extra_columns[method]]).astype(np.float32)
    model = lgb.Booster(model_file=str(MODELS / f"{tag}.txt"))
    assert model.num_feature() == inputs.shape[1]
    return model.predict(inputs, num_threads=2)


def calibration_annotated(index, policy, seed):
    """Which calibration files keep their annotations, written again without common.masks."""
    first = index["a"][TRAIN_END:TEST_START]
    last = index["b"][TRAIN_END:TEST_START]
    if policy == "random":
        rng = np.random.default_rng(20261220 + seed)
        pick_last = rng.integers(0, 2, len(index["y"]), dtype=np.int8)[TRAIN_END:TEST_START]
        return np.where(pick_last, last, first)
    return {"merged": first | last, "first": first, "last": last}[policy]


def main():
    with np.load(MATRICES / "direct.npz") as saved:
        sample = {key: saved[key] for key in saved.files}
    index = load_index()
    benign = calibration_benign(index)
    report = []
    for method, policy, seed in labels_to_run():
        tag = f"{method}-{policy}-{seed}"
        record = json.loads((RESULTS / "runs" / f"{tag}.json").read_text())
        actual = predict(method, tag, record, sample)
        with np.load(WORKSPACE / "scores" / f"{tag}.npz") as scores:
            empty, merged = scores["empty"], scores["merged"]
        rows = sample["offset"]
        expected = np.where(sample["presence"], merged[rows], empty[rows])
        annotated = calibration_annotated(index, policy, seed)
        controls = np.where(annotated, merged[: len(benign)], empty[: len(benign)])[benign]
        cut = threshold(controls, 0.001)
        error = np.abs(actual - expected)
        report.append(
            dict(
                method=method,
                train=policy,
                seed=seed,
                n=len(expected),
                max_error=error.max(),
                mean_error=error.mean(),
                native_cut=cut,
                changed=int(np.sum((expected > cut) != (actual > cut))),
            )
        )
        assert error.max() < (2e-4 if method.startswith("mlp") else 1e-10), (tag, report[-1])
    table = pd.DataFrame(report)
    table.to_csv(RESULTS / "direct_scores.csv", index=False, float_format="%.17g")
    print(
        table.groupby("method").agg(
            n=("n", "sum"), max_error=("max_error", "max"), changed=("changed", "sum")
        )
    )


if __name__ == "__main__":
    main()
