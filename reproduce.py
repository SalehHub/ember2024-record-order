"""Rebuild the main comparisons from the weekly counts. No training is needed."""

import argparse
import csv
from collections import defaultdict
from dataclasses import dataclass
from itertools import count
from pathlib import Path

from audit import Counts, save_csv, summaries

ROOT = Path(__file__).resolve().parent
LEARNERS = {"plus_tokens": "LightGBM", "mlp_tokens": "MLP"}
RULES = ("first", "last", "random", "merged")
SEEDS = (17, 43, 89)
FORMATS = ("APK", "Dot_Net", "ELF", "PDF", "Win32", "Win64")
TEST_WEEKS = set(range(52, 64))


def placement(path):
    """Recover the four pair counts from the sizes of the two sets and their union."""
    batches = defaultdict(dict)
    with path.open(encoding="utf-8", newline="") as source:
        for row in csv.DictReader(source):
            batch = f"{int(row['week']):02d}_{row['fmt']}"
            label = int(row["y"])
            total = int(row["rows"])
            first, last = int(row["a"]), int(row["b"])
            either = int(row["available"])
            if not (
                0 <= min(first, last) <= max(first, last) <= either <= min(total, first + last)
            ):
                raise ValueError(f"Inconsistent counts for {batch}")
            if label not in (0, 1) or label in batches[batch]:
                raise ValueError(f"Unexpected or repeated label for {batch}")
            batches[batch][label] = Counts(
                neither=total - either,
                first_only=either - last,
                last_only=either - first,
                both=first + last - either,
            )

    if not batches or any(len(labels) != 2 for labels in batches.values()):
        raise ValueError("Expected both classes in each week and file type")
    return list(summaries({batch: (rows[0], rows[1]) for batch, rows in batches.items()}))


@dataclass(frozen=True)
class Week:
    files: int
    matched: int
    merged: int


def read_weeks(path):
    """Keep the two name-based classifiers and the 0.1% calibration target."""
    records = defaultdict(dict)
    with path.open(encoding="utf-8", newline="") as source:
        for row in csv.DictReader(source):
            if row["method"] not in LEARNERS or float(row["target"]) != 0.001:
                continue
            if row["calibration"] != "native":
                continue
            model = LEARNERS[row["method"]]
            rule, metric = row["train"], row["metric"]
            week = int(row["week"])
            key = (model, int(row["seed"]), rule, metric)
            if rule not in RULES or metric not in ("tpr", "fpr") or week in records[key]:
                raise ValueError(f"Unexpected or repeated row for {key}, week {week}")
            counts = Week(int(row["n"]), int(row["native_count"]), int(row["merged_count"]))
            if not (0 <= counts.matched <= counts.files and 0 <= counts.merged <= counts.files):
                raise ValueError(f"Invalid counts for {key}, week {week}")
            if rule == "merged" and counts.matched != counts.merged:
                raise ValueError(f"Merged predictions disagree for {key}, week {week}")
            records[key][week] = counts
    return records


def aggregate(weeks, baseline):
    """Pool files across weeks. The benign denominator varies from week to week."""
    if set(weeks) != TEST_WEEKS or set(baseline) != TEST_WEEKS:
        raise ValueError("Expected one row for each test week, 52 through 63")
    if any(weeks[w].files != baseline[w].files for w in TEST_WEEKS):
        raise ValueError("The two rules were evaluated on different numbers of files")
    files = sum(row.files for row in weeks.values())
    if not files:
        raise ValueError("No test files for this class")
    selected = sum(row.matched for row in weeks.values())
    # Compare two separate fits, then change the test input of just the first fit.
    reference = sum(row.matched for row in baseline.values())
    changed_input = sum(row.merged for row in weeks.values())
    return files, selected, reference, changed_input


def totals(records, model, seed, rule, metric):
    return aggregate(
        records.get((model, seed, rule, metric), {}),
        records.get((model, seed, "merged", metric), {}),
    )


def comparisons(records):
    if not records:
        raise ValueError("No rows for the specified models and calibration target")
    for model, seed in sorted({(k[0], k[1]) for k in records}):
        for rule in RULES:
            malware, hits, base_hits, fixed_hits = totals(records, model, seed, rule, "tpr")
            benign, alarms, base_alarms, fixed_alarms = totals(records, model, seed, rule, "fpr")
            yield dict(
                model=model,
                seed=seed,
                rule=rule,
                malware=malware,
                benign=benign,
                detections=hits,
                false_alarms=alarms,
                recall_pct=100 * hits / malware,
                gain_pp=100 * (hits - base_hits) / malware,
                extra_false_alarms=alarms - base_alarms,
                merged_test_detections=fixed_hits,
                merged_test_false_alarms=fixed_alarms,
            )


def check_complete(groups, models):
    """Stop if part of the study is missing, because the summary would not show it."""
    expected = {f"{week:02d}_{fmt}" for week in range(64) for fmt in FORMATS}
    if {row["batch"] for row in groups} != expected:
        raise ValueError("Expected 64 weeks of all six file types in weekly_audit.csv")
    fits = {(row["model"], row["seed"]) for row in models}
    if fits != {(model, seed) for model in LEARNERS.values() for seed in SEEDS}:
        raise ValueError("Expected both classifiers with seeds 17, 43 and 89 in weekly.csv")
    if len({(row["malware"], row["benign"]) for row in models}) != 1:
        raise ValueError("The fits were evaluated on different numbers of files")


def output_folder():
    for i in count(1):
        folder = ROOT / "runs" / ("summary" if i == 1 else f"summary-{i}")
        try:
            folder.mkdir(parents=True)
        except FileExistsError:
            continue
        return folder


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input", type=Path, default=ROOT / "results", help="Folder of weekly CSVs"
    )
    args = parser.parse_args()
    try:
        groups = placement(args.input / "weekly_audit.csv")
        models = list(comparisons(read_weeks(args.input / "weekly.csv")))
        check_complete(groups, models)
        folder = output_folder()
        save_csv(folder / "placement.csv", groups)
        save_csv(folder / "comparisons.csv", models)
    except (OSError, ValueError, KeyError, csv.Error) as error:
        parser.error(str(error))

    print("Recall change relative to merging, in percentage points")
    for rule in ("first", "last", "random"):
        gains = [r["gain_pp"] for r in models if r["rule"] == rule]
        print(f"{rule:6}  {min(gains):+.2f} to {max(gains):+.2f}")
    print(f"Tables written to {folder}")


if __name__ == "__main__":
    main()
