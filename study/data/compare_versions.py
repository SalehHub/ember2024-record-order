"""Compare the two EMBER2024 releases record by record.

The first release lists each file once and has no annotations or week_id. Check
that the other fields and the order match the first block of the second release.
"""

import argparse
import csv
import zipfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import islice

import orjson

from study.common import (
    CHALLENGE_FILES,
    DATA,
    FILES_BY_FORMAT,
    FILES_PER_WEEK,
    FORMATS,
    RESULTS,
    WORKSPACE,
    week_number,
)
from study.data.pairs import FIELDS, digest

EARLIER = WORKSPACE / "earlier"


def record_digest(record):
    """Hash a record with sorted keys, so that key order does not matter."""
    return digest(orjson.dumps(record, option=orjson.OPT_SORT_KEYS))


def compare(job):
    file_type, archive, member = job
    week = week_number(member)
    earlier = {}
    field_counts = Counter()
    with zipfile.ZipFile(EARLIER / archive) as z, z.open(member) as file:
        for line in file:
            record = orjson.loads(line)
            sha256 = record["sha256"]
            assert sha256 not in earlier and not {*FIELDS, "week_id"} & set(record)
            earlier[sha256] = record_digest(record)
            field_counts[len(record)] += 1
    hashes = list(earlier)
    size = len(hashes)
    if file_type != "challenge":
        assert size == FILES_BY_FORMAT[file_type]

    changed = moved = seen = 0
    # data.prepare checks that the second block repeats the first, apart from the annotations.
    with zipfile.ZipFile(DATA / archive) as z, z.open(member) as file:
        for position, line in enumerate(islice(file, size)):
            record = orjson.loads(line)
            assert record.pop("week_id") == week
            for field in FIELDS:
                record.pop(field)
            sha256 = record["sha256"]
            moved += int(sha256 != hashes[position])
            changed += int(earlier.pop(sha256) != record_digest(record))
            seen += 1
    assert seen == size and not earlier
    return dict(
        format=file_type,
        week=week,
        earlier_rows=size,
        position_changes=moved,
        different_base_records=changed,
        earlier_nfields=",".join(map(str, sorted(field_counts))),
    )


def list_jobs():
    archives = [(t, f"{t}_{part}.zip") for t in FORMATS for part in ("train", "test")]
    archives.append(("challenge", "challenge.zip"))
    jobs = []
    for file_type, name in archives:
        with zipfile.ZipFile(EARLIER / name) as old, zipfile.ZipFile(DATA / name) as new:
            members = sorted(old.namelist())
            assert members == sorted(new.namelist())
        jobs.extend((file_type, name, member) for member in members)
    # Six file types and the challenge set, for 64 weeks.
    assert len(jobs) == 7 * 64
    return jobs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=6)
    args = parser.parse_args()
    rows = []
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for row in pool.map(compare, list_jobs()):
            rows.append(row)
            if len(rows) % 32 == 0:
                print(len(rows), row, flush=True)
    with (RESULTS / "version_audit.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    columns = ("earlier_rows", "position_changes", "different_base_records")
    totals = {name: sum(row[name] for row in rows) for name in columns}
    print(totals)
    assert totals["earlier_rows"] == 64 * FILES_PER_WEEK + CHALLENGE_FILES


if __name__ == "__main__":
    main()
