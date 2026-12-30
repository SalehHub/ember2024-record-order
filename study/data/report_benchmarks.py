"""Test the LightGBM models published by the EMBER2024 authors.

They use static features only, so the order of the copies cannot affect them.
"""

import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.metrics import roc_auc_score, roc_curve

from study.common import DATA, FORMATS, MATRICES, MODELED_FORMATS, RESULTS
from study.fetch import MODELS, verify


def summarize(name, y, scores):
    malware = np.count_nonzero(y)
    fpr, tpr, _ = roc_curve(y, scores, drop_intermediate=False)
    return {
        "type": name,
        "n": len(y),
        "positives": malware,
        "negatives": len(y) - malware,
        "auc": roc_auc_score(y, scores),
        "recall_at_001_roc": tpr[fpr <= 0.001].max(),
        "recall_at_01_roc": tpr[fpr <= 0.01].max(),
        "tp_half": np.sum((scores > 0.5) & (y == 1)),
        "fp_half": np.sum((scores > 0.5) & (y == 0)),
    }


def load_model(name):
    return lgb.Booster(model_file=str(DATA / f"EMBER2024_{name}.model"))


def main():
    for entry in MODELS["files"]:
        verify(DATA / entry["name"], entry)
    general_model = load_model("all")
    report = []
    all_labels, all_scores, all_modeled = [], [], []
    for fmt in FORMATS:
        format_model = load_model(fmt)
        labels, format_scores = [], []
        for week in range(52, 64):
            tag = f"{week:02d}_{fmt}"
            features = np.load(MATRICES / "vectors" / f"{tag}.npy", mmap_mode="r")
            y = pq.read_table(MATRICES / "meta" / f"{tag}.parquet", columns=["y"])["y"].to_numpy()
            assert len(features) == len(y) and general_model.num_feature() == features.shape[1]
            labels.append(y)
            format_scores.append(format_model.predict(features, num_threads=8))
            all_scores.append(general_model.predict(features, num_threads=8))
            all_modeled.append(np.full(len(y), fmt in MODELED_FORMATS))
        all_labels.extend(labels)
        report.append(summarize(fmt, np.concatenate(labels), np.concatenate(format_scores)))
        print(fmt, report[-1], flush=True)
    y = np.concatenate(all_labels)
    scores = np.concatenate(all_scores)
    modeled = np.concatenate(all_modeled)
    report.append(summarize("all", y, scores))
    report.append(summarize("all_supported", y[modeled], scores[modeled]))
    print(report[-2:], flush=True)
    pd.DataFrame(report).to_csv(RESULTS / "reference_models.csv", index=False)


if __name__ == "__main__":
    main()
