"""Check whether the position of an annotation in a pair depends on the label."""

import argparse
import csv
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Counts:
    neither: int = 0
    first_only: int = 0
    last_only: int = 0
    both: int = 0

    def add(self, first: bool, last: bool):
        if first and last:
            self.both += 1
        elif first:
            self.first_only += 1
        elif last:
            self.last_only += 1
        else:
            self.neither += 1

    @property
    def last_share(self):
        # Only pairs with exactly one annotation tell us about its position.
        informative = self.first_only + self.last_only
        return self.last_only / informative if informative else None


def audit(rows):
    """Pair CSV rows in their original order. The two copies can be far apart."""
    groups = defaultdict(lambda: (Counts(), Counts()))
    pending = {}
    complete = set()

    for line, row in enumerate(rows, start=2):
        if None in row:
            raise ValueError(f"Line {line}: more values than column names")
        batch, identifier = row["batch"], row["id"]
        label, present = row["label"], row["present"]
        if not batch or not identifier or not batch.strip() or not identifier.strip():
            raise ValueError(f"Line {line}: missing batch or id")
        if label not in ("0", "1") or present not in ("0", "1"):
            raise ValueError(f"Line {line}: label and present must be 0 or 1")

        key = batch, identifier
        if key in complete:
            raise ValueError(f"More than two copies of {identifier} in {batch}")
        if key not in pending:
            pending[key] = label, present == "1"
            continue

        first_label, first_present = pending.pop(key)
        if first_label != label:
            raise ValueError(f"Labels disagree for {identifier} in {batch}")
        groups[batch][int(label)].add(first_present, present == "1")
        complete.add(key)

    if pending:
        batch, identifier = next(iter(pending))
        raise ValueError(f"Missing second copy of {identifier} in {batch}")
    if not groups:
        raise ValueError("No pairs to audit")
    return dict(groups)


def read_pairs(path):
    with path.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        required = {"batch", "id", "label", "present"}
        columns = reader.fieldnames or []
        if not required.issubset(columns) or len(columns) != len(set(columns)):
            raise ValueError("Use a CSV with unique columns batch,id,label,present")
        return audit(reader)


def summaries(groups):
    for batch, (negative, positive) in sorted(groups.items()):
        row = {"batch": batch}
        for label, counts in enumerate((negative, positive)):
            for field, value in vars(counts).items():
                row[f"{field}_{label}"] = value
            row[f"p_last_{label}"] = counts.last_share
        a, b = negative.last_share, positive.last_share
        row["difference"] = None if a is None or b is None else b - a
        yield row


def save_csv(path, rows):
    """Create a new report, leaving any previous run intact."""
    rows = iter(rows)
    first = next(rows)
    with path.open("x", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=first, lineterminator="\n")
        writer.writeheader()
        writer.writerow(first)
        writer.writerows(rows)


def percent(fraction):
    return "n/a" if fraction is None else f"{fraction:.1%}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pairs", type=Path, help="CSV in original record order")
    parser.add_argument("--out", type=Path, help="Save the counts and fractions as a new CSV")
    args = parser.parse_args()
    try:
        rows = list(summaries(read_pairs(args.pairs)))
        if args.out:
            save_csv(args.out, rows)
    except (OSError, ValueError, csv.Error) as error:
        parser.error(str(error))

    print("Last-copy share among pairs with one annotated copy")
    for row in rows:
        negative = percent(row["p_last_0"])
        positive = percent(row["p_last_1"])
        print(f"{row['batch']}  label 0 = {negative}  label 1 = {positive}")


if __name__ == "__main__":
    main()
