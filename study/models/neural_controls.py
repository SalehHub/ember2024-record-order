"""Train more MLPs on merged records, with annotation counts as an extra input.

"full" uses all distinct files and "refit" only the annotated ones. The letters
S, C and A name the inputs, as in models.annotated. Challenge files are left out.
"""

import argparse
import gc
import json
import time

import numpy as np
import torch
from scipy.special import expit

from study.common import (
    ANNOTATED_LATER,
    ANNOTATED_TRAIN,
    LATER_FILES,
    MATRICES,
    NAME_COUNT,
    REGULAR_END,
    RESULTS,
    SEEDS,
    STATIC_WIDTH,
    TRAIN_END,
    WORKSPACE,
    dataset_parts,
)
from study.data.pairs import FIELDS
from study.models.annotated import WIDTH, population
from study.models.fit import checksum
from study.models.neural import BATCH, EPOCHS, HIDDEN, MOMENTS, network, transform

STORE = WORKSPACE / "neural_controls"
RECORDS = RESULTS / "neural_runs"
# models.neural already trained S and SA on all files, as mlp_static and mlp_tokens.
SETS = {"refit": ("S", "SA", "SC", "SCA"), "full": ("SC", "SCA")}


def standardize(values, nfit):
    """Transform static features and three count columns using eligible training rows."""
    total = np.zeros(values.shape[1], np.float64)
    squares = np.zeros_like(total)
    for start in range(0, nfit, 8192):
        block = values[start : min(start + 8192, nfit)]
        total += block.sum(axis=0, dtype=np.float64)
        squares += np.square(block).sum(axis=0, dtype=np.float64)
    mean = total / nfit
    deviation = np.sqrt(np.maximum(squares / nfit - mean * mean, 0))
    varying = deviation >= 1e-6
    deviation[~varying] = 1
    mean = mean.astype(np.float32)
    deviation = deviation.astype(np.float32)
    for start in range(0, len(values), 8192):
        block = values[start : start + 8192]
        block -= mean
        block /= deviation
        np.clip(block, -5, 5, out=block)
        block[:, ~varying] = 0
        assert np.isfinite(block).all()
    return dict(mu=mean, sd=deviation, keep=varying)


def inputs(scope, subset, index, tokens, counts):
    """Build the inputs of one scope. The first nfit rows are the training files."""
    selected = subset if scope == "refit" else index["keep"]
    nfit = int(selected[:TRAIN_END].sum())
    ntotal = int(selected.sum())
    assert (nfit, ntotal - nfit) == (
        (ANNOTATED_TRAIN, ANNOTATED_LATER) if scope == "refit" else (TRAIN_END, LATER_FILES)
    )
    values = np.empty((ntotal, STATIC_WIDTH + len(FIELDS)), np.float32)
    filled = 0
    for name, rows, _ in dataset_parts():
        if rows.start >= REGULAR_END:
            break
        keep = selected[rows]
        stop = filled + int(keep.sum())
        static = np.load(MATRICES / "vectors" / (name + ".npy"), mmap_mode="r")
        values[filled:stop, :STATIC_WIDTH] = transform(static[keep])
        values[filled:stop, STATIC_WIDTH:] = transform(counts[rows][keep].toarray())
        filled = stop
    assert filled == ntotal
    stats = standardize(values, nfit)
    if scope == "full":
        # The two implementations of the full-population normalization must agree.
        with np.load(MOMENTS) as saved:
            for key in ("keep", "mu", "sd"):
                np.testing.assert_allclose(
                    stats[key][:STATIC_WIDTH], saved[key], atol=1e-7, rtol=1e-6
                )
                stats[key][:STATIC_WIDTH] = saved[key]
        # Use the exact full-population matrix already used for S and S+A.
        original = np.load(MATRICES / "neural.npy", mmap_mode="r")
        positions = np.flatnonzero(selected)
        for start in range(0, ntotal, 4096):
            block = slice(start, start + 4096)
            values[block, :STATIC_WIDTH] = original[positions[block]]
    assert stats["keep"][STATIC_WIDTH:].all()
    print(scope, "zeroed static columns", int((~stats["keep"][:STATIC_WIDTH]).sum()), flush=True)
    np.savez(STORE / (scope + "-moments.npz"), **stats)
    later = {key: index[key][selected][nfit:] for key in ("y", "week", "typ")}
    np.savez(STORE / (scope + "-index.npz"), **later)
    y = index["y"][selected][:nfit].astype(np.float32)
    names = tokens[selected].astype(np.uint8).toarray()
    assert names.shape == (ntotal, NAME_COUNT) and names.max() == 1
    return values, names, y


def fit(scope, kind, seed, values, names, y, device):
    tag = f"{scope}-{kind}-{seed}"
    print("Training", tag, device, flush=True)
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    if device == "mps":
        torch.mps.manual_seed(seed)
    width = WIDTH[kind]
    model = network(width).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    batch_buffer = np.empty((BATCH, width), np.float32)
    # The names follow the static features and, if used, the counts.
    names_start = STATIC_WIDTH + len(FIELDS) if "C" in kind else STATIC_WIDTH

    def batch(rows):
        features = batch_buffer[: len(rows)]
        features[:, :names_start] = values[rows, :names_start]
        if "A" in kind:
            features[:, names_start:] = names[rows]
        return torch.from_numpy(features).to(device)

    started = time.monotonic()
    loss_history = []
    for epoch in range(EPOCHS):
        order = rng.permutation(len(y))
        loss_sum = torch.zeros((), device=device)
        model.train()
        for start in range(0, len(y), BATCH):
            rows = order[start : start + BATCH]
            features = batch(rows)
            truth = torch.from_numpy(y[rows]).to(device)
            optimizer.zero_grad(set_to_none=True)
            output = model(features).squeeze(1)
            loss = loss_fn(output, truth)
            loss.backward()
            optimizer.step()
            loss_sum += loss.detach() * len(rows)
        cost = float(loss_sum.item() / len(y))
        assert np.isfinite(cost)
        loss_history.append(cost)
        print("epoch", tag, epoch + 1, round(cost, 6), flush=True)
    elapsed = time.monotonic() - started
    path = STORE / (tag + ".npz")
    np.savez(path, **{k: v.detach().cpu().numpy() for k, v in model.state_dict().items()})
    model.eval()
    started = time.monotonic()
    logits = np.empty(len(values) - len(y), np.float64)
    with torch.inference_mode():
        for start in range(len(y), len(values), BATCH):
            rows = np.arange(start, min(start + BATCH, len(values)))
            logits[rows - len(y)] = model(batch(rows)).squeeze(1).cpu().numpy()
    assert np.isfinite(logits).all()
    scores = STORE / (tag + ".npy")
    np.save(scores, expit(logits), allow_pickle=False)
    record = dict(
        tag=tag,
        population=scope,
        features=kind,
        seed=seed,
        rows_fit=len(y),
        rows_later=len(logits),
        columns=width,
        device=device,
        epochs=EPOCHS,
        batch=BATCH,
        dropout=0.2,
        hidden=HIDDEN,
        lr=0.001,
        weight_decay=0.01,
        optimizer="AdamW",
        loss="BCEWithLogitsLoss",
        train_seconds=round(elapsed, 3),
        scoring_seconds=round(time.monotonic() - started, 3),
        train_loss=loss_history,
        torch=str(torch.__version__),
        model_sha256=checksum(path),
        scores_sha256=checksum(scores),
        moments_sha256=checksum(STORE / (scope + "-moments.npz")),
    )
    (RECORDS / (tag + ".json")).write_text(json.dumps(record, indent=2) + "\n")
    print("Finished", tag, round(elapsed, 1), "s training", flush=True)


def main():
    if not __debug__:
        raise RuntimeError("Enable assertions for model checks.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    args = parser.parse_args()
    torch.set_num_threads(2 if args.device == "mps" else 10)
    STORE.mkdir(parents=True, exist_ok=True)
    RECORDS.mkdir(parents=True, exist_ok=True)
    population_data = population()
    for scope, kinds in SETS.items():
        values, names, y = inputs(scope, *population_data)
        for seed in SEEDS:
            for kind in kinds:
                tag = f"{scope}-{kind}-{seed}"
                path = RECORDS / (tag + ".json")
                if path.exists():
                    saved = json.loads(path.read_text())
                    for field, file in [
                        ("model", tag + ".npz"),
                        ("scores", tag + ".npy"),
                        ("moments", scope + "-moments.npz"),
                    ]:
                        assert saved[field + "_sha256"] == checksum(STORE / file), tag
                    continue
                fit(scope, kind, seed, values, names, y, args.device)
                gc.collect()
                if args.device == "mps":
                    torch.mps.empty_cache()
        del values, names, y
        gc.collect()


if __name__ == "__main__":
    main()
