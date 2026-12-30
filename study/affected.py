"""Check two public studies that kept one copy of each file."""

import argparse
import ast
import hashlib
import json
import math
import re
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from zipfile import ZipFile

from study.fetch import AUGUST, fetch_verified, get_file, manifest

ROOT = Path(__file__).resolve().parents[1]
FIELDS = ("caps", "ttps", "mbc")
PROTOTYPE = manifest("prototype")
MODEL, API_LISTS = (entry["name"] for entry in PROTOTYPE["files"])
# Figures published by the prototype, rounded as in its report.
REPORTED = {"accuracy": 0.9895, "f1": 0.9895, "fpr": 0.007, "fnr": 0.014}
HASH_BUCKETS = 512


def archive(directory, name, download):
    entry = next(item for item in AUGUST["files"] if item["name"] == name)
    return get_file(directory, AUGUST, entry, download=download)


def read_week(job):
    """Record which annotation fields are filled in each copy, in source order."""
    path, member = job
    files = {}
    with ZipFile(path) as source, source.open(member) as lines:
        for line in lines:
            row = json.loads(line)
            copies = files.setdefault(row["sha256"], [row["label"]])
            if row["label"] not in (0, 1) or copies[0] != row["label"]:
                raise ValueError(f"Invalid or conflicting labels in {member}")
            copies.append([bool(row[field]) for field in FIELDS])
    if not files or any(len(copies) != 3 for copies in files.values()):
        raise ValueError(f"Expected two copies of every file in {member}")
    return files


def count_labels(weeks):
    distinct = {}
    for week in weeks:
        for file_id, copies in week.items():
            # A hash can recur in another week. Count it only once.
            if distinct.setdefault(file_id, copies) != copies:
                raise ValueError("Conflicting labels or annotations across weeks")
    report = {}
    for label, name in enumerate(("benign", "malicious")):
        rows = [copies[1:] for copies in distinct.values() if copies[0] == label]
        report[name] = {"distinct": len(rows)}
        for i, copy in enumerate(("first", "last")):
            counts = {field: sum(row[i][j] for row in rows) for j, field in enumerate(FIELDS)}
            report[name][copy] = counts | {"any": sum(any(row[i]) for row in rows)}
    return report


def labels(directory, download, workers):
    formats = ("Win32", "Win64")
    jobs = []
    for fmt in formats:
        path = archive(directory, f"{fmt}_test.zip", download)
        with ZipFile(path) as source:
            jobs.extend((path, member) for member in sorted(source.namelist()))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        report = count_labels(pool.map(read_week, jobs))
    return {"weeks": len(jobs) // len(formats), "file_types": list(formats)} | report


def read_api_lists(path):
    """Read the prototype's API lists as literals, without importing its code."""
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            target = node.target if isinstance(node, ast.AnnAssign) else node.targets[0]
            if getattr(target, "id", "") == "API_CATEGORIES":
                return [set(names) for names in ast.literal_eval(node.value).values()]
    raise ValueError(f"API_CATEGORIES is missing from {path}")


def bucket(text):
    return int(hashlib.md5(text.encode()).hexdigest()[:8], 16) % HASH_BUCKETS


def normalized(values):
    import numpy as np

    histogram = np.zeros(256)
    values = (values or [])[:256]
    histogram[: len(values)] = values
    total = histogram.sum()
    return histogram / total if total else histogram


def features(row, caps, ttps, api_lists):
    """Rebuild the prototype's inputs. Return them with the position of the two counts."""
    import numpy as np

    general, strings = row.get("general") or {}, row.get("strings") or {}
    section, signature = row.get("section") or {}, row.get("authenticode") or {}
    parts, overlay = section.get("sections") or [], section.get("overlay") or {}
    entropies = [float(part.get("entropy", 0)) for part in parts] or [0.0]
    imports = row.get("imports") or {}
    functions = [f"{dll.lower()}:{name}" for dll, names in imports.items() for name in names or []]
    called = {function.split(":", 1)[1] for function in functions}
    writable_code = {"MEM_WRITE", "MEM_EXECUTE"}
    before = [
        np.log1p(general.get("size", 0)),
        general.get("entropy", 0),
        *(strings.get(key, 0) for key in ("numstrings", "avlength", "printables", "entropy")),
        len(parts),
        max(entropies),
        float(np.mean(entropies)),
        sum(writable_code <= set(part.get("props") or []) for part in parts),
        np.log1p(overlay.get("size", 0)),
        overlay.get("entropy", 0),
        len(imports),
        len(functions),
        len(row.get("exports") or []),
        *(len(called & names) for names in api_lists),
    ]
    for key in (
        "num_certs",
        "self_signed",
        "empty_program_name",
        "no_countersigner",
        "parse_error",
        "chain_max_depth",
    ):
        before.append(float(signature.get(key, 0) or 0))
    counts = [len(caps), len(ttps)]
    after = [len(row.get("pefilewarnings") or []), len(row.get("richheader") or [])]

    hashed = np.zeros(HASH_BUCKETS)
    for function in functions:
        hashed[bucket(function)] += 1
    for capability in caps:
        hashed[bucket("capa:" + str(capability.get("Capability")))] += 1
    histograms = [normalized(row.get("histogram")), normalized(row.get("byteentropy"))]
    values = np.concatenate([*histograms, before, counts, after, hashed])
    return values, sum(map(len, histograms)) + len(before)


def merge(first, last):
    if first and last and first != last:
        raise ValueError("The two copies have different annotations")
    return first or last


def select_files(lines, per_class):
    """Keep the first files of each class, as the prototype does, and find their other copies."""
    chosen, others, first_labels = [], {}, {}
    taken = [0, 0]
    rows = last_used = 0
    for line in lines:
        rows += 1
        row = json.loads(line)
        label, file_id = row["label"], row["sha256"]
        if label not in (0, 1) or first_labels.get(file_id, label) != label:
            raise ValueError(f"Invalid or conflicting labels for {file_id}")
        if file_id in others:
            raise ValueError(f"More than two copies of {file_id}")
        if file_id in first_labels:
            others[file_id] = [row["caps"], row["ttps"]]
            continue
        first_labels[file_id] = label
        if taken[label] < per_class:
            taken[label] += 1
            chosen.append(row)
            last_used = rows
    if taken != [per_class, per_class] or any(row["sha256"] not in others for row in chosen):
        raise ValueError(f"Expected {per_class} files of each class with two copies")
    first = [[row["caps"], row["ttps"]] for row in chosen]
    last = [others[row["sha256"]] for row in chosen]
    copies = {
        "first": first,
        "last": last,
        "none": [[[], []] for _ in chosen],
        "merged": [
            [merge(a, b) for a, b in zip(*pair, strict=True)]
            for pair in zip(first, last, strict=True)
        ],
    }
    return chosen, copies, {"rows": rows, "last_row_used": last_used, "files": taken}


def load(path, per_class, api_lists):
    """Read the first weekly file, the only one the prototype uses from each split."""
    import numpy as np

    with ZipFile(path) as source:
        member = min(source.namelist())
        with source.open(member) as lines:
            chosen, copies, summary = select_files(lines, per_class)
    y = np.array([row["label"] for row in chosen])
    x = {}
    for rule, annotations in copies.items():
        built = [
            features(row, *pair, api_lists) for row, pair in zip(chosen, annotations, strict=True)
        ]
        x[rule], column = np.vstack([values for values, _ in built]), built[0][1]
        named = np.array([bool(caps) for caps, _ in annotations])
        summary[f"{rule}_with_capabilities"] = [int(named[y == label].sum()) for label in (0, 1)]
    return x, y, column, {"member": member} | summary


def metrics(y, scores):
    from scipy.stats import rankdata

    alert, malware = scores >= 0.5, int(y.sum())
    benign = len(y) - malware
    tp, fp = int((alert & (y == 1)).sum()), int((alert & (y == 0)).sum())
    # Average ranks give half credit for tied scores.
    wins = rankdata(scores)[y == 1].sum() - malware * (malware + 1) / 2
    return {
        "tp": tp,
        "fp": fp,
        "accuracy": (tp + benign - fp) / len(y),
        "f1": 2 * tp / (tp + fp + malware),
        "fpr": fp / benign,
        "fnr": 1 - tp / malware,
        "auc": float(wins / (benign * malware)),
    }


def refit(train, target, test, y, threads):
    import lightgbm as lgb
    import numpy as np

    settings = {
        "objective": "binary",
        "learning_rate": 0.05,
        "num_leaves": 31,
        "min_data_in_leaf": 20,
        "feature_fraction": 0.5,
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "verbose": -1,
        "num_threads": threads,
        "deterministic": True,
        "force_row_wise": True,
    }
    report = {}
    for rule in ("first", "merged", "none"):
        runs = []
        for seed in range(5):
            model = lgb.train({**settings, "seed": seed}, lgb.Dataset(train[rule], target), 400)
            runs.append(metrics(y, model.predict(test[rule])))
        mean = {key: float(np.mean([run[key] for run in runs])) for key in runs[0]}
        report[rule] = {"seeds": runs, "mean": mean}
    return report


def prototype_files(folder, download):
    base = f"https://raw.githubusercontent.com/{PROTOTYPE['source']}/{PROTOTYPE['revision']}"
    for entry in PROTOTYPE["files"]:
        name = entry["name"]
        fetch_verified(folder / name, entry, f"{base}/{name}", download=download)
    return folder / MODEL, folder / API_LISTS


def prototype(directory, folder, download, threads):
    import lightgbm as lgb

    model_path, api_path = prototype_files(folder, download)
    api_lists = read_api_lists(api_path)
    text = model_path.read_text(encoding="utf-8")
    model = lgb.Booster(model_str=text)
    test, y, column, test_files = load(
        archive(directory, "Win64_test.zip", download), 1000, api_lists
    )
    train, target, _, train_files = load(
        archive(directory, "Win64_train.zip", download), 2000, api_lists
    )

    published = {rule: metrics(y, model.predict(x)) for rule, x in test.items()}
    # Trust the rebuilt features only when they give the published figures.
    for key, value in REPORTED.items():
        if abs(published["first"][key] - value) > 0.00005:
            raise ValueError(f"The rebuilt features do not reproduce the reported {key}")

    gain = model.feature_importance("gain")
    counts = [column, column + 1]
    roots = [int(value) for value in re.findall(r"^split_feature=(\d+)", text, re.M)]
    return {
        "commit": PROTOTYPE["revision"],
        "model_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
        "reported": REPORTED,
        "train": train_files,
        "test": test_files,
        "count_columns": counts,
        "count_gain_share": float(gain[counts].sum() / gain.sum()),
        "trees": len(roots),
        "trees_rooted_on_counts": sum(root in counts for root in roots),
        "published_model": published,
        "rule_no_capability_is_malware": metrics(y, (test["first"][:, column] == 0) * 1.0),
        "refitted": refit(train, target, test, y, threads),
    }


def same(actual, expected):
    """Compare nested reports, allowing only rounding differences in decimals."""
    if isinstance(expected, dict):
        return (
            isinstance(actual, dict)
            and actual.keys() == expected.keys()
            and all(same(actual[key], value) for key, value in expected.items())
        )
    if isinstance(expected, list):
        return (
            isinstance(actual, list)
            and len(actual) == len(expected)
            and all(map(same, actual, expected))
        )
    if isinstance(expected, float):
        return isinstance(actual, float) and math.isclose(actual, expected, abs_tol=1e-9)
    return type(actual) is type(expected) and actual == expected


def check(report, name):
    """Refitted models can vary with the platform, so they are printed but not checked."""
    expected = json.loads((ROOT / f"results/affected_{name}.json").read_text(encoding="utf-8"))
    if not isinstance(report, dict) or report.keys() != expected.keys():
        raise ValueError("Unexpected report fields")
    for key, value in expected.items():
        if key != "refitted" and not same(report[key], value):
            raise ValueError(f"Report differs from the reference in {key}")


def show(report, name):
    if name == "labels":
        print("Files with capability names")
        for copy in ("first", "last"):
            benign, malware = (report[label][copy]["caps"] for label in ("benign", "malicious"))
            print(f"{copy:6}  {benign:,} benign, {malware:,} malicious")
        return
    print("Published model, changing only the annotations of the test files")
    for rule, row in report["published_model"].items():
        print(f"{rule:6}  {row['tp']} detections, {row['fp']} false alarms")
    print("Refitted model, mean accuracy over five seeds")
    for rule, runs in report["refitted"].items():
        print(f"{rule:6}  {runs['mean']['accuracy']:.2%}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=("labels", "prototype"))
    parser.add_argument("--archives", type=Path, default=ROOT / "work/data")
    parser.add_argument("--source", type=Path, default=ROOT / "work/prototype")
    parser.add_argument("--download", action="store_true", help="Fetch the missing inputs")
    parser.add_argument("--jobs", type=int, default=3, help="Number of readers or threads")
    parser.add_argument("--output", type=Path, help="Save the report in a new JSON file")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    if args.output and args.output.exists():
        parser.error(f"{args.output} already exists")
    try:
        if args.study == "labels":
            report = labels(args.archives, args.download, args.jobs)
        else:
            report = prototype(args.archives, args.source, args.download, args.jobs)
        check(report, args.study)
        if args.output:
            with args.output.open("x", encoding="utf-8", newline="\n") as output:
                json.dump(report, output, indent=2)
                output.write("\n")
    except ImportError as error:
        parser.error(f"{error}. Install requirements.txt first.")
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.error(str(error))
    show(report, args.study)


if __name__ == "__main__":
    main()
