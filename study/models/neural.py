"""Train the MLPs on weeks 0-43 and score every later file twice, as in models.fit.

mlp_static uses the static features, and mlp_tokens adds the annotation names.
"""

import argparse
import gc
import time

import numpy as np
import torch
from scipy import sparse
from scipy.special import expit
from torch import nn

from study.common import (
    MATRICES,
    POLICIES,
    SEEDS,
    STATIC_WIDTH,
    TRAIN_END,
    dataset_parts,
    load_index,
    masks,
)
from study.models.fit import MODELS, available, checksum, key, save_scores

BATCH = 4096
EPOCHS = 10
MOMENTS = MATRICES / "moments.npz"
NORMALIZED = MATRICES / "neural.npy"
HIDDEN = [512, 128]


def transform(x):
    """Replace missing values by zero and compress large values, keeping their sign."""
    values = np.nan_to_num(np.asarray(x, dtype=np.float32), nan=0.0, copy=True)
    return np.sign(values) * np.log1p(np.abs(values))


def prepare():
    """Standardize the static features with the mean and deviation of the training weeks."""
    if NORMALIZED.exists() and MOMENTS.exists():
        return
    parts = list(dataset_parts())
    temporary = MATRICES / "writing-neural.npy"
    total = np.zeros(STATIC_WIDTH, np.float64)
    squares = np.zeros(STATIC_WIDTH, np.float64)
    normalized = np.lib.format.open_memmap(
        temporary, mode="w+", dtype=np.float32, shape=(parts[-1][1].stop, STATIC_WIDTH)
    )
    absent = 0
    for name, rows, keep in parts:
        x = np.load(MATRICES / "vectors" / (name + ".npy"), mmap_mode="r")
        if keep is not None:
            x = x[keep]
        absent += int(np.isnan(x).sum())
        values = transform(x)
        if rows.start < TRAIN_END:
            total += values.sum(axis=0, dtype=np.float64)
            squares += np.square(values).sum(axis=0, dtype=np.float64)
        normalized[rows] = values
    mean = total / TRAIN_END
    deviation = np.sqrt(np.maximum(squares / TRAIN_END - mean * mean, 0))
    varying = deviation >= 1e-6
    deviation[~varying] = 1.0
    mean = mean.astype(np.float32)
    deviation = deviation.astype(np.float32)
    np.savez(MOMENTS, mu=mean, sd=deviation, keep=varying, nan_count=absent)
    print("near constant", sum(~varying), "replaced NaNs", absent, flush=True)
    for start in range(0, len(normalized), 8192):
        block = normalized[start : start + 8192]
        block -= mean
        block /= deviation
        np.clip(block, -5, 5, out=block)
        block[:, ~varying] = 0
        assert np.isfinite(block).all()
    normalized.flush()
    # Windows cannot rename the file while the array or a slice still maps it.
    del block, normalized
    temporary.replace(NORMALIZED)


def network(input_width):
    # metrics.observed_names refers to these layers by position.
    first, second = HIDDEN
    return nn.Sequential(
        nn.Linear(input_width, first),
        nn.ReLU(),
        nn.Dropout(0.2),
        nn.Linear(first, second),
        nn.ReLU(),
        nn.Dropout(0.2),
        nn.Linear(second, 1),
    )


def run(static, labels, tokens, method, policy, seed, device):
    tag = key(method, policy, seed)
    if available(tag):
        return
    has_tokens = method == "mlp_tokens"
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    if device == "mps":
        torch.mps.manual_seed(seed)
    width = STATIC_WIDTH + (tokens.shape[1] if has_tokens else 0)
    model = network(width).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
    loss_fn = nn.BCEWithLogitsLoss()
    started = time.monotonic()
    y = labels["y"].astype(np.float32)
    mask = masks(labels, seed)[policy]
    loss_history = []
    batch_buffer = np.empty((BATCH, width), dtype=np.float32)
    print("start", tag, device, flush=True)
    for epoch in range(EPOCHS):
        epoch_start = time.monotonic()
        order = rng.permutation(TRAIN_END)
        loss_sum = torch.zeros((), device=device)
        model.train()
        for start in range(0, TRAIN_END, BATCH):
            rows = order[start : start + BATCH]
            inputs = batch_buffer[: len(rows)]
            inputs[:, :STATIC_WIDTH] = static[rows]
            if has_tokens:
                inputs[:, STATIC_WIDTH:] = tokens[rows].toarray() * mask[rows, None]
            batch = torch.from_numpy(inputs).to(device)
            truth = torch.from_numpy(y[rows]).to(device)
            optimizer.zero_grad(set_to_none=True)
            output = model(batch).squeeze(1)
            loss = loss_fn(output, truth)
            loss.backward()
            optimizer.step()
            loss_sum += loss.detach() * len(rows)
        cost = float(loss_sum.item() / TRAIN_END)
        if not np.isfinite(cost):
            raise ValueError(tag)
        loss_history.append(cost)
        print(
            "epoch",
            tag,
            epoch + 1,
            round(cost, 6),
            round(time.monotonic() - epoch_start, 2),
            flush=True,
        )
    fit_seconds = time.monotonic() - started
    path = MODELS / (tag + ".npz")
    np.savez(path, **{k: v.detach().cpu().numpy() for k, v in model.state_dict().items()})
    started = time.monotonic()
    model.eval()
    empty_logits, merged_logits = (np.empty(len(y) - TRAIN_END, np.float64) for _ in range(2))
    with torch.inference_mode():
        for start in range(TRAIN_END, len(y), BATCH):
            stop = min(len(y), start + BATCH)
            target = slice(start - TRAIN_END, stop - TRAIN_END)
            inputs = batch_buffer[: stop - start]
            inputs[:, :STATIC_WIDTH] = static[start:stop]
            if has_tokens:
                inputs[:, STATIC_WIDTH:] = 0
            empty = model(torch.from_numpy(inputs).to(device)).squeeze(1).cpu().numpy().copy()
            empty_logits[target] = merged_logits[target] = empty
            if has_tokens:
                inputs[:, STATIC_WIDTH:] = tokens[start:stop].toarray()
                merged = model(torch.from_numpy(inputs).to(device)).squeeze(1).cpu().numpy().copy()
                # For identical inputs, remove any rounding difference between the two passes.
                absent = ~np.any(inputs[:, STATIC_WIDTH:], axis=1)
                assert np.allclose(empty[absent], merged[absent], atol=2e-5)
                merged[absent] = empty[absent]
                merged_logits[target] = merged
    save_scores(
        tag,
        expit(empty_logits),
        expit(merged_logits),
        dict(
            method=method,
            policy=policy,
            seed=seed,
            n=TRAIN_END,
            features=width,
            device=device,
            epochs=EPOCHS,
            batch=BATCH,
            dropout=0.2,
            hidden=HIDDEN,
            lr=0.001,
            weight_decay=0.01,
            optimizer="AdamW",
            loss="BCEWithLogitsLoss",
            train_seconds=round(fit_seconds, 3),
            scoring_seconds=round(time.monotonic() - started, 3),
            train_loss=loss_history,
            torch=str(torch.__version__),
            model_sha256=checksum(path),
        ),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    args = parser.parse_args()
    torch.set_num_threads(2 if args.device == "mps" else 10)
    prepare()
    static = np.load(NORMALIZED, mmap_mode="r")
    labels = load_index()
    tokens = sparse.load_npz(MATRICES / "tokens.npz")
    for seed in SEEDS:
        for method in ("mlp_static", "mlp_tokens"):
            for policy in ["merged"] if method == "mlp_static" else POLICIES:
                run(static, labels, tokens, method, policy, seed, args.device)
                gc.collect()
                if args.device == "mps":
                    torch.mps.empty_cache()


if __name__ == "__main__":
    main()
