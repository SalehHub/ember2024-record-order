"""Count alerts using only the presence of an annotation in each copy."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from zipfile import ZipFile

from study.fetch import AUGUST, get_file

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "results/one_bit_check.json"
FORMATS = ("Win32", "Win64", "Dot_Net", "ELF")


def read_week(job):
    """Keep both flags in source order, even when the rows are far apart."""
    path, member = job
    files = {}
    with ZipFile(path) as archive, archive.open(member) as source:
        for line in source:
            row = json.loads(line)
            file_id = row["sha256"]
            label = row["label"]
            present = any(row[field] for field in ("caps", "ttps", "mbc"))
            if type(label) is not int or label not in (0, 1):
                raise ValueError(f"Invalid label in {member}")
            if file_id not in files:
                files[file_id] = [label, present]
                continue
            pair = files[file_id]
            if len(pair) != 2 or pair[0] != label:
                raise ValueError(f"Extra copy or conflicting labels in {member}")
            pair.append(present)

    if not files or any(len(pair) != 3 for pair in files.values()):
        raise ValueError(f"Expected two copies of every file in {member}")
    return files


def performance(hits, false_alarms, malware, benign):
    recall = hits / malware
    false_alarm_rate = false_alarms / benign
    # For a binary score with half credit for ties, AUC is balanced accuracy.
    return dict(
        tp=hits,
        fp=false_alarms,
        tpr=recall,
        fpr=false_alarm_rate,
        auc=(recall + 1 - false_alarm_rate) / 2,
    )


def summarize(weeks):
    distinct = {}
    occurrences = 0
    for week in weeks:
        occurrences += len(week)
        for file_id, pair in week.items():
            # A hash can recur in another week. Count it only once.
            if distinct.setdefault(file_id, pair) != pair:
                raise ValueError("Conflicting labels or annotations across weeks")

    report = {"occurrences": occurrences, "distinct": len(distinct)}
    for label, name in enumerate(("benign", "malicious")):
        rows = [(a, b) for y, a, b in distinct.values() if y == label]
        if not rows:
            raise ValueError("Expected both classes")
        report[name] = dict(
            n=len(rows),
            first=sum(a for a, b in rows),
            last=sum(b for a, b in rows),
            merged=sum(a or b for a, b in rows),
            both=sum(a and b for a, b in rows),
        )

    malicious, benign = report["malicious"], report["benign"]
    for rule in ("first", "last", "merged"):
        report[f"{rule}_presence"] = performance(
            malicious[rule], benign[rule], malicious["n"], benign["n"]
        )
    report["revision"] = AUGUST["revision"]
    return report


def check(report):
    """Compare the entire saved report, including rates, AUC and dataset revision."""
    expected = json.loads(REFERENCE.read_text(encoding="utf-8"))
    if not isinstance(report, dict) or report.keys() != expected.keys():
        raise ValueError("Unexpected report fields")
    for key, value in expected.items():
        # Sorting ignores field order while keeping numbers distinct from booleans.
        if json.dumps(report[key], sort_keys=True) != json.dumps(value, sort_keys=True):
            raise ValueError(f"Report differs from the reference in {key}")


def run(directory, download, workers):
    entries = {item["name"]: item for item in AUGUST["files"]}
    jobs = []
    for fmt in FORMATS:
        path = get_file(directory, AUGUST, entries[f"{fmt}_test.zip"], download=download)
        with ZipFile(path) as archive:
            members = sorted(archive.namelist())
            if len(members) != 12:
                raise ValueError(f"Expected twelve weekly files in {path}")
            jobs.extend((path, member) for member in members)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return summarize(pool.map(read_week, jobs))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archives", type=Path, default=ROOT / "work/data")
    parser.add_argument("--download", action="store_true", help="Fetch the four test archives")
    parser.add_argument("--jobs", type=int, default=3, help="Number of parallel readers")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--output", type=Path, help="Save the report in a new JSON file")
    mode.add_argument("--check", type=Path, help="Check a saved report without opening any archive")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    try:
        if args.check:
            report = json.loads(args.check.read_text(encoding="utf-8"))
        else:
            report = run(args.archives, args.download, args.jobs)
        check(report)
        if args.output:
            with args.output.open("x", encoding="utf-8", newline="\n") as output:
                json.dump(report, output, indent=2)
                output.write("\n")
    except (OSError, ValueError) as error:
        parser.error(str(error))

    print(f"Verified {report['distinct']:,} distinct files")
    for rule in ("first", "last", "merged"):
        result = report[f"{rule}_presence"]
        print(f"{rule:6}  {result['tp']:,} detections, {result['fp']:,} false alarms")


if __name__ == "__main__":
    main()
