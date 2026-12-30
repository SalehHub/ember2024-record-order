"""Recompute the scores before the sigmoid and check whether rounding changed a result.

The sigmoid can round a very high score to exactly 1 and create ties. Only the
logistic regression and the MLPs had such scores. The saved scores stay unchanged.
"""

import argparse

import numpy as np
import pandas as pd
import torch
from scipy import sparse
from scipy.special import expit

from study.common import MATRICES, RESULTS, STATIC_WIDTH, TRAIN_END, WORKSPACE, load_index, masks
from study.metrics.bounds import auc, discrimination, threshold
from study.metrics.evaluate import (
    TEST_OFFSET,
    binary_metrics,
    calibration_benign,
    labels_to_run,
    read_scores,
    test_files,
    test_scores,
)
from study.models.neural import BATCH, network


def logistic_margins(names, weights):
    """Return the scores without and with the annotation names."""
    intercept = float(weights["intercept"][0])
    merged = names[TRAIN_END:] @ weights["coef"].ravel() + intercept
    return np.full_like(merged, intercept), merged


def neural_margins(static, names, weights, device):
    """Return the scores without and with the annotation names."""
    model = network(weights["0.weight"].shape[1])
    model.load_state_dict({k: torch.from_numpy(np.array(v)) for k, v in weights.items()})
    model.to(device)
    model.eval()
    width = model[0].in_features
    buffer = np.empty((BATCH, width), dtype=np.float32)
    empty = np.empty(len(static) - TRAIN_END, dtype=np.float32)
    merged = np.empty_like(empty)

    def predict(inputs):
        return model(torch.from_numpy(inputs).to(device)).squeeze(1).cpu().numpy()

    with torch.inference_mode():
        for start in range(TRAIN_END, len(static), BATCH):
            stop = min(start + BATCH, len(static))
            target = slice(start - TRAIN_END, stop - TRAIN_END)
            inputs = buffer[: stop - start]
            inputs[:, :STATIC_WIDTH] = static[start:stop]
            inputs[:, STATIC_WIDTH:] = 0
            empty[target] = predict(inputs)
            if width > STATIC_WIDTH:
                inputs[:, STATIC_WIDTH:] = names[start:stop].toarray()
                merged[target] = predict(inputs)
                # Both inputs are the same for files without names.
                absent = ~np.any(inputs[:, STATIC_WIDTH:], axis=1)
                merged[target][absent] = empty[target][absent]
            else:
                merged[target] = empty[target]
    return empty, merged


def compare(index, run, saved, margins, error):
    """Repeat the evaluation on both scales, with the old cutoff and with a new one."""
    method, policy, seed = run
    benign = calibration_benign(index)
    y = test_files(index)["y"]
    first, last = (test_scores(index, margins[rule]) for rule in ("first", "last"))
    bounds = discrimination(y, first, last)
    for view in dict.fromkeys([policy, "merged"]):
        alerts = {}
        for scale, scores in (("probability", saved), ("margin", margins)):
            test = test_scores(index, scores[view])
            native = scores[policy][:TEST_OFFSET][benign]
            matched = scores[view][:TEST_OFFSET][benign]
            cut, new_cut = threshold(native, 0.001), threshold(matched, 0.001)
            alerts[scale] = test > cut
            result = binary_metrics(y, alerts[scale])
            new_result = binary_metrics(y, test > new_cut)
            yield dict(
                method=method,
                train=policy,
                seed=seed,
                view=view,
                scale=scale,
                max_error=error,
                cut=cut,
                ties=int((native == cut).sum()),
                tp=result["tp"],
                fp=result["fp"],
                tpr=result["tpr"],
                fpr=result["fpr"],
                auc=auc(y, test),
                cal_at_one=int((matched == 1).sum()) if scale == "probability" else None,
                new_cut=new_cut,
                new_ties=int((matched == new_cut).sum()),
                new_cal_fp=int((matched > new_cut).sum()),
                new_tp=new_result["tp"],
                new_fp=new_result["fp"],
                new_tpr=new_result["tpr"],
                new_fpr=new_result["fpr"],
                margin_low=bounds["auc_low"],
                margin_high=bounds["auc_high"],
            )
        # Rounding near the cutoff can differ on another platform.
        changed = int(np.count_nonzero(alerts["margin"] != alerts["probability"]))
        if changed:
            tag = f"{method}-{policy}-{seed}"
            print(f"{tag}, {view} test input: {changed} decisions differ on margins")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    args = parser.parse_args()
    torch.set_num_threads(2 if args.device == "mps" else 10)
    index = load_index()
    static = np.load(MATRICES / "neural.npy", mmap_mode="r")
    names = sparse.load_npz(MATRICES / "tokens.npz")
    rows = []
    for method, policy, seed in labels_to_run():
        if method not in ("mlp_tokens", "logistic", "mlp_static"):
            continue
        tag = f"{method}-{policy}-{seed}"
        with np.load(WORKSPACE / "models" / f"{tag}.npz", allow_pickle=False) as weights:
            if method == "logistic":
                empty, merged = logistic_margins(names, weights)
            else:
                empty, merged = neural_margins(static, names, weights, args.device)
        empty, merged = empty.astype(np.float64), merged.astype(np.float64)

        # The sigmoid of these scores must reproduce the saved ones.
        saved = read_scores(index, method, policy, seed)
        error = max(
            np.max(np.abs(expit(empty) - saved["empty"])),
            np.max(np.abs(expit(merged) - saved["merged"])),
        )
        assert error < (2e-4 if method.startswith("mlp") else 1e-10)
        margins = {
            rule: np.where(annotated[TRAIN_END:], merged, empty)
            for rule, annotated in masks(index, seed).items()
        }
        rows.extend(compare(index, (method, policy, seed), saved, margins, error))
        print(tag, "largest difference from the saved scores", error, flush=True)
    table = pd.DataFrame(rows)
    table.to_csv(RESULTS / "margins.csv", index=False, float_format="%.17g")
    scales = table.pivot(
        index=["method", "train", "seed", "view"], columns="scale", values=["tp", "fp", "auc"]
    )
    for name in ("tp", "fp", "auc"):
        difference = abs(scales[name]["probability"] - scales[name]["margin"]).max()
        print("maximum difference", name, difference)


if __name__ == "__main__":
    main()
