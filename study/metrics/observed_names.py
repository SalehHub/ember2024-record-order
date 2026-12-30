"""Check the MLP inputs for names that never appeared in its training data.

A copy rule can hide some names during training. The weights of such an input
stay close to their random start. Set these inputs to zero and score again.
"""

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.special import expit

from study.common import (
    MATRICES,
    POLICIES,
    REGULAR_END,
    RESULTS,
    SEEDS,
    STATIC_WIDTH,
    TRAIN_END,
    WORKSPACE,
    load_index,
    masks,
)
from study.metrics.bounds import auc, threshold
from study.metrics.evaluate import (
    TEST_OFFSET,
    binary_metrics,
    calibration_benign,
    read_scores,
    test_files,
    test_scores,
)

# Positions of the linear layers in study.models.neural.network.
LINEAR_LAYERS = ("0", "3", "6")


def forward(inputs, weights):
    """Run the saved network with NumPy and return its logits."""
    for layer in LINEAR_LAYERS:
        inputs = inputs @ weights[layer + ".weight"].T + weights[layer + ".bias"]
        if layer != LINEAR_LAYERS[-1]:
            inputs = np.maximum(inputs, 0)
    return inputs.ravel().astype(np.float64)


def score_without_unseen(static, names, rows, unseen, saved, policy, seed):
    """Score the chosen rows again with the unseen names set to zero."""
    with np.load(WORKSPACE / "models" / f"mlp_tokens-{policy}-{seed}.npz") as file:
        weights = {key: file[key] for key in file.files}
    scores = saved.copy()
    for start in range(0, len(rows), 4096):
        part = rows[start : start + 4096]
        source = part + TRAIN_END
        inputs = np.column_stack((static[source], names[source].toarray())).astype(np.float32)
        # First confirm that this code reproduces the saved scores.
        assert np.max(np.abs(saved[part] - expit(forward(inputs, weights)))) < 2e-4
        inputs[:, STATIC_WIDTH:][:, unseen] = 0
        scores[part] = expit(forward(inputs, weights))
    return scores


def main():
    index = load_index()
    y = test_files(index)["y"]
    benign = calibration_benign(index)
    names = sparse.load_npz(MATRICES / "tokens.npz")
    static = np.load(MATRICES / "neural.npy", mmap_mode="r")
    report = []
    for policy in POLICIES:
        for seed in SEEDS:
            annotated = masks(index, seed)[policy]
            unseen = names[:TRAIN_END][annotated[:TRAIN_END]].getnnz(axis=0) == 0
            affected = names[TRAIN_END:REGULAR_END][:, unseen].getnnz(axis=1) > 0
            scores = read_scores(index, "mlp_tokens", policy, seed)
            merged = scores["merged"]
            rows = np.flatnonzero(affected)
            if len(rows):
                merged = score_without_unseen(static, names, rows, unseen, merged, policy, seed)
            native = np.where(annotated[TRAIN_END:], merged, scores["empty"])
            cut = threshold(native[:TEST_OFFSET][benign], 0.001)
            for view, values in (("native", native), ("merged", merged)):
                test = test_scores(index, values)
                report.append(
                    dict(
                        policy=policy,
                        seed=seed,
                        view=view,
                        observed=int((~unseen).sum()),
                        cal_touched=int(affected[:TEST_OFFSET].sum()),
                        test_touched=int(test_scores(index, affected).sum()),
                        threshold=cut,
                        auc=auc(y, test),
                        **binary_metrics(y, test > cut),
                    )
                )
    table = pd.DataFrame(report)
    table.to_csv(RESULTS / "observed_names.csv", index=False, float_format="%.17g")
    columns = ["policy", "view", "observed", "test_touched", "tp", "fp"]
    print(table.loc[table.seed == 17, columns].to_string(index=False))


if __name__ == "__main__":
    main()
