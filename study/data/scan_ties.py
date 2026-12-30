"""Check whether the last scan date can tell the two copies of a file apart.

Compare the dates in each pair of the six Windows archives and count the pairs with
equal dates. A hash that recurs in another week is counted there too.
"""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from zipfile import ZipFile

import orjson

from study import fetch
from study.common import DATA
from study.data.pairs import FIELDS

WINDOWS_FORMATS = ("Win32", "Win64", "Dot_Net")


def read_member(job):
    path, fmt, member = job
    seen = {}
    pairs = equal_dates = first_newer = last_newer = tied_with_one_annotation_set = 0
    member_week = None
    with ZipFile(path) as archive, archive.open(member) as lines:
        for line in lines:
            record = orjson.loads(line)
            week = record["week_id"]
            if member_week is None:
                member_week = week
            assert member_week == week and record["file_type"] == fmt
            sha256 = record["sha256"]
            scanned = record["last_analysis_date"]
            assert type(scanned) is int and scanned > 0 and len(sha256) == 64
            annotated = any(record[k] for k in FIELDS)
            if sha256 not in seen:
                seen[sha256] = (scanned, annotated, record["label"])
                continue
            first = seen[sha256]
            assert first is not None and first[2] == record["label"]
            assert not (annotated and first[1])
            seen[sha256] = None
            pairs += 1
            equal_dates += int(scanned == first[0])
            first_newer += int(first[0] > scanned)
            last_newer += int(scanned > first[0])
            tied_with_one_annotation_set += int((annotated != first[1]) and scanned == first[0])
    assert pairs == len(seen) > 0 and all(x is None for x in seen.values())
    return dict(
        week=member_week,
        fmt=fmt,
        pairs=pairs,
        equal_dates=equal_dates,
        first_newer=first_newer,
        last_newer=last_newer,
        tied_with_one_annotation_set=tied_with_one_annotation_set,
    )


def run(jobs, output):
    files = {r["name"]: r for r in fetch.AUGUST["files"]}
    tasks = []
    for fmt in WINDOWS_FORMATS:
        for part in ("train", "test"):
            name = f"{fmt}_{part}.zip"
            path = DATA / name
            fetch.verify(path, files[name])
            with ZipFile(path) as archive:
                tasks.extend((path, fmt, n) for n in archive.namelist())
    assert len(tasks) == 192
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        table = list(pool.map(read_member, tasks))
    table.sort(key=lambda r: (r["week"], r["fmt"]))
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=table[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(table)
    for column in (
        "pairs",
        "equal_dates",
        "first_newer",
        "last_newer",
        "tied_with_one_annotation_set",
    ):
        print(column, sum(r[column] for r in table))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=6)
    args = parser.parse_args()
    run(args.jobs, args.output)
