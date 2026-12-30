"""Compare within-file and release-wide duplicates across seven feature datasets."""

import argparse
import csv
import hashlib
import sqlite3
import subprocess
import tarfile
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from struct import Struct

import numpy as np
import orjson

from study.common import WORKSPACE
from study.fetch import AUGUST, JUNE, fetch_verified, get_file

CACHE = WORKSPACE / "cross-dataset"
CLASSES = {-1: "unlabeled", 0: "benign", 1: "malware"}
# Which copies of a pair have a value in a field.
COUNTS = ("neither", "first_only", "last_only", "both")
SUMMARY = (
    "units",
    "units_with_duplicates",
    "records",
    "distinct_ids",
    "ids_two_copies",
    "ids_more_copies",
    "label_conflicts",
    "identical_pairs",
)
COLUMNS = (
    "dataset",
    "batch",
    "scope",
    "field",
    "label",
    *SUMMARY,
    "present_records",
    *COUNTS,
    "p_last",
)

EMBER = "https://ember.elastic.co/"
# EMBER hashes come from the elastic/ember README at d97a0b52.
# The other hashes describe the files checked on 21 December 2026.
FILES = {
    "ember2017v1": dict(
        path="ember/ember_dataset.tar.bz2",
        url=EMBER + "ember_dataset.tar.bz2",
        size=1673963887,
        sha256="a5603de2f34f02ab6e21df7a0f97ec4ac84ddc65caee33fb610093dd6f9e1df9",
    ),
    "ember2017v2": dict(
        path="ember/ember_dataset_2017_2.tar.bz2",
        url=EMBER + "ember_dataset_2017_2.tar.bz2",
        size=1751237573,
        sha256="60142493c44c11bc3fef292b216a293841283d86ff58384b5dc2d88194c87a6d",
    ),
    "ember2018v2": dict(
        path="ember/ember_dataset_2018_2.tar.bz2",
        url=EMBER + "ember_dataset_2018_2.tar.bz2",
        size=1696539273,
        sha256="b6052eb8d350a49a8d5a5396fbe7d16cf42848b86ff969b77464434cf2997812",
    ),
    "sorel20m": dict(
        path="sorel/meta.db",
        url="https://sorel-20m.s3.amazonaws.com/09-DEC-2020/processed-data/meta.db",
        size=3788979200,
        sha256="213ad867f92d87a62fbcdb4406882b930edb088ca8a66e5766c9ce0025b8ede8",
    ),
    "bodmas_metadata": dict(
        path="bodmas/bodmas_metadata.csv",
        url="https://drive.google.com/uc?id=16UtiitjekNfqHGlLWtxkxyuU23o2qaja",
        size=12705748,
        sha256="5f1dc793cac4a540ef9e0c40fd7897142095621790d3c6f2d6637971806f4c50",
    ),
    "bodmas_category": dict(
        path="bodmas/bodmas_malware_category.csv",
        url="https://drive.google.com/uc?id=10bdoOn9qhf647HwANpAga78ye8rOEgwJ",
        size=4119807,
        sha256="617fda69347ec907a79f198add431c8bb39102781de41cc03b7cd1718cff2198",
    ),
    "bodmas_npz": dict(
        path="bodmas/bodmas.npz",
        url="https://drive.google.com/uc?id=1_7uhKCrc9hmIOxxfZMoKK6aP8-GJ-DNJ",
        size=261557445,
        sha256="0a833e46c22c096920c8068d4fb54b868067777c277c0a6eecf527c98d7e5a9e",
    ),
}
# EMBER2024 revisions on Hugging Face (joyce8/EMBER2024), already pinned by the project.
EMBER2024 = {
    "ember2024-jun2025": ("earlier", JUNE),
    "ember2024-aug2025": ("data", AUGUST),
}
# Time splits from config.py in github.com/sophos/SOREL-20M (commit 3664addd).
SOREL_SPLITS = (1543542570.0, 1547279640.0)
EMBER_ORDER = [f"train_features_{i}.jsonl" for i in range(6)] + ["test_features.jsonl"]


def present(value):
    return value is not None and value != "" and value != [] and value != {}


@dataclass(slots=True)
class Record:
    label: int
    fields: dict  # 1 for each field with a value, 0 for each empty one
    digest: bytes


@dataclass(slots=True)
class Occurrences:
    first: Record
    copies: int = 1
    second: Record | None = None


class Audit:
    """Read records in their source order and count which copy of a pair has each field.

    One object covers one file, or a whole release. Add every record, then call result().
    """

    def __init__(self):
        self.ids = {}
        self.records = Counter()
        self.present = Counter()
        self.conflicts = set()

    def add(self, key, label, fields, digest):
        self.records[label] += 1
        for field, flag in fields.items():
            self.present[field, label] += flag
        record = Record(label, fields, digest)
        known = self.ids.get(key)
        if known is None:
            self.ids[key] = Occurrences(record)
            return
        known.copies += 1
        if label != known.first.label:
            self.conflicts.add(key)
        if known.copies == 2:
            known.second = record

    def result(self):
        summary = defaultdict(Counter)
        pairs = defaultdict(lambda: [0] * 4)
        # Count once per identifier, even if it occurs three or more times.
        for key in self.conflicts:
            summary[self.ids[key].first.label]["label_conflicts"] += 1
        for item in self.ids.values():
            first, last = item.first, item.second
            counts = summary[first.label]
            counts["distinct_ids"] += 1
            if item.copies > 2:
                counts["ids_more_copies"] += 1
            elif item.copies == 2 and last.label == first.label:
                counts["ids_two_copies"] += 1
                counts["identical_pairs"] += first.digest == last.digest
                for field in first.fields.keys() | last.fields.keys():
                    # 0 neither, 1 first only, 2 last only, 3 both, as in COUNTS.
                    placement = first.fields.get(field, 0) + 2 * last.fields.get(field, 0)
                    pairs[field, first.label][placement] += 1
        for y, n in self.records.items():
            summary[y]["records"] += n
            summary[y]["units"] += 1
            summary[y]["units_with_duplicates"] += int(n > summary[y]["distinct_ids"])
        fields = {key: [n] + pairs.get(key, [0] * 4) for key, n in self.present.items()}
        return dict(summary={y: dict(c) for y, c in summary.items()}, fields=fields)


def merge(into, part):
    for y, counts in part["summary"].items():
        into["summary"].setdefault(y, Counter()).update(counts)
    for key, values in part["fields"].items():
        old = into["fields"].setdefault(key, [0] * 5)
        for i, v in enumerate(values):
            old[i] += v


def json_record(raw, derived=None):
    row = orjson.loads(raw)
    key = row.pop("sha256")
    y = row.pop("label")
    fields = {k: int(present(v)) for k, v in row.items()}
    if derived:
        for name, parts in derived.items():
            if any(p in fields for p in parts):
                fields[name] = int(any(fields.get(p, 0) for p in parts))
    return key, y, fields, hashlib.blake2b(raw, digest_size=16).digest()


def ember(name):
    """One EMBER tar.bz2: each JSONL file, then the release in documented file order."""
    path = CACHE / FILES[name]["path"]
    per_file = {}
    rows = {}
    with tarfile.open(path, mode="r|bz2") as tar:
        for member in tar:
            base = Path(member.name).name
            if not member.isfile() or not base.endswith(".jsonl"):
                continue
            audit = Audit()
            kept = []
            for raw in tar.extractfile(member):
                record = json_record(raw.rstrip(b"\n"))
                audit.add(*record)
                kept.append(record)
            per_file[base] = audit.result()
            rows[base] = kept
    if sorted(rows) != sorted(EMBER_ORDER):
        raise ValueError(f"Unexpected EMBER files in {path.name}: {sorted(rows)}")
    release = Audit()
    for base in EMBER_ORDER:
        for record in rows.pop(base):
            release.add(*record)
    out = [(name, base, "file", res) for base, res in per_file.items()]
    out.append((name, "all files", "release", release.result()))
    return out


# Compact records for counting hashes across members without sending feature data
# back from the workers. Store the full SHA-256, label and serialized-row digest.
IDENTIFIER = Struct("!32sb16s")


def ember2024(job):
    """One weekly JSONL member of an EMBER2024 archive."""
    name, archive, member = job
    folder = EMBER2024[name][0]
    audit = Audit()
    derived = {"capa_any": ("caps", "ttps", "mbc")}
    index = bytearray()
    with zipfile.ZipFile(WORKSPACE / folder / archive) as z, z.open(member) as f:
        for raw in f:
            key, label, fields, digest = json_record(raw.rstrip(b"\n"), derived)
            audit.add(key, label, fields, digest)
            binary = bytes.fromhex(key)
            if len(binary) != 32:
                raise ValueError(f"Invalid SHA-256 in {archive}/{member}")
            index.extend(IDENTIFIER.pack(binary, label, digest))
    result = audit.result()
    result["index"] = index
    return [(name, Path(archive).stem, "weekly file", result)]


def bodmas(_):
    """BODMAS metadata rows (aligned with bodmas.npz labels) and the category file."""
    with np.load(CACHE / FILES["bodmas_npz"]["path"], allow_pickle=False) as z:
        labels = z["y"].astype(int).tolist()
    meta = Audit()
    family_agrees = 0
    with (CACHE / FILES["bodmas_metadata"]["path"]).open(newline="") as f:
        reader = csv.DictReader(f)
        for i, row in enumerate(reader):
            y = labels[i]
            fields = {k: int(present(v)) for k, v in row.items() if k != "sha"}
            family_agrees += fields["family"] == y
            digest = hashlib.blake2b(repr(sorted(row.items())).encode()).digest()
            meta.add(row["sha"], y, fields, digest)
    if i + 1 != len(labels):
        raise ValueError("bodmas_metadata.csv and bodmas.npz differ in length")
    category = Audit()
    with (CACHE / FILES["bodmas_category"]["path"]).open(newline="") as f:
        for row in csv.DictReader(f):
            digest = hashlib.blake2b(repr(sorted(row.items())).encode()).digest()
            category.add(row["sha256"], 1, {"category": int(present(row["category"]))}, digest)
    print(f"bodmas: family nonempty agrees with npz label in {family_agrees} of {len(labels)}")
    return [
        ("bodmas", "bodmas_metadata.csv", "file", meta.result()),
        ("bodmas", "bodmas_malware_category.csv", "file", category.result()),
    ]


def sorel(_):
    """SOREL-20M meta.db: the whole table in rowid order and the three documented splits.

    Counts come from SQL; only rows whose sha256 occurs more than once are streamed.
    """
    uri = f"file:{CACHE / FILES['sorel20m']['path']}?mode=ro&immutable=1"
    con = sqlite3.connect(uri, uri=True)
    others = [r[1] for r in con.execute("PRAGMA table_info(meta)")]
    others = [c for c in others if c not in ("sha256", "is_malware")]
    split = (
        f"CASE WHEN rl_fs_t < {SOREL_SPLITS[0]} THEN 'train' "
        f"WHEN rl_fs_t < {SOREL_SPLITS[1]} THEN 'validation' ELSE 'test' END"
    )
    flags = ", ".join(f'SUM("{c}" IS NOT NULL AND "{c}" != \'\' AND "{c}" != 0)' for c in others)
    results = {}
    for expr in ("'meta.db'", split):
        query = (
            f"SELECT {expr}, is_malware, COUNT(*), COUNT(DISTINCT sha256), {flags} "
            "FROM meta GROUP BY 1, 2"
        )
        for batch, y, n, distinct, *flagged in con.execute(query):
            res = results.setdefault(batch, dict(summary={}, fields={}))
            res["summary"][int(y)] = Counter(records=n, distinct_ids=distinct, units=1)
            for c, k in zip(others, flagged, strict=True):
                res["fields"][c, int(y)] = [k, 0, 0, 0, 0]
    columns = ", ".join(f'"{c}"' for c in others)
    query = (
        f"SELECT {split}, sha256, is_malware, {columns} FROM meta WHERE sha256 IN "
        "(SELECT sha256 FROM meta GROUP BY sha256 HAVING COUNT(*) > 1) ORDER BY rowid"
    )
    audits = defaultdict(Audit)
    for batch, key, y, *values in con.execute(query):
        fields = {c: int(present(v) and v != 0) for c, v in zip(others, values, strict=True)}
        digest = hashlib.blake2b(repr((key, y, *values)).encode(), digest_size=16).digest()
        for b in ("meta.db", batch):
            audits[b].add(key, int(y), fields, digest)
    con.close()
    for batch, audit in audits.items():
        part = audit.result()
        for y, s in part["summary"].items():
            for k in SUMMARY:
                if k not in ("units", "records", "distinct_ids"):
                    results[batch]["summary"][y][k] = s.get(k, 0)
        for key, (_, *c) in part["fields"].items():
            results[batch]["fields"][key][1:] = c
    return [
        ("sorel20m", b, "release" if b == "meta.db" else "time split", res)
        for b, res in results.items()
    ]


def prepare_inputs(selected, download):
    """Check only the releases requested and leave the source files in place."""
    with ThreadPoolExecutor(max_workers=3) as pool:
        tasks = []
        for name, spec in FILES.items():
            if name.split("_")[0] in selected:
                path = CACHE / spec["path"]
                tasks.append(
                    pool.submit(fetch_verified, path, spec, spec["url"], download=download)
                )
        for name in selected:
            if name in EMBER2024:
                folder, release = EMBER2024[name]
                for entry in release["files"]:
                    tasks.append(
                        pool.submit(get_file, WORKSPACE / folder, release, entry, download=download)
                    )
        for task in tasks:
            print("Verified", task.result(), flush=True)


def jobs(selected):
    """Heaviest first: EMBER tar files and SOREL, then EMBER2024 members by size."""
    heavy, members = [], []
    for name in selected:
        if name.startswith("ember20") and name in FILES:
            heavy.append((ember, name))
        elif name == "sorel20m":
            heavy.append((sorel, None))
        elif name == "bodmas":
            heavy.append((bodmas, None))
        elif name in EMBER2024:
            folder, spec = EMBER2024[name]
            for entry in sorted(spec["files"], key=lambda e: -e["size"]):
                with zipfile.ZipFile(WORKSPACE / folder / entry["name"]) as z:
                    for member in z.namelist():
                        members.append((ember2024, (name, entry["name"], member)))
        else:
            raise ValueError(f"Unknown dataset {name}")
    return heavy + members


def rows(results):
    merged = {}
    # The sum of per-week distinct IDs counts occurrences.
    # A hash in two different weeks must count once in the whole release.
    releases = defaultdict(Audit)
    no_fields = {}
    for dataset, batch, scope, res in results:
        if dataset in EMBER2024 and scope == "weekly file":
            release = releases[dataset]
            for key, label, digest in IDENTIFIER.iter_unpack(res["index"]):
                release.add(key, label, no_fields, digest)
        into = merged.setdefault((dataset, batch, scope), dict(summary={}, fields={}))
        merge(into, res)
    for dataset, release in releases.items():
        merged[dataset, "all files", "release"] = release.result()
    for (dataset, batch, scope), res in sorted(merged.items()):
        base = dict(dataset=dataset, batch=batch, scope=scope)
        for y, s in sorted(res["summary"].items()):
            yield dict(base, field="", label=CLASSES[y], **{k: s.get(k, 0) for k in SUMMARY})
        for (field, y), (n, *c) in sorted(res["fields"].items()):
            informative = c[1] + c[2]
            yield dict(
                base,
                field=field,
                label=CLASSES[y],
                records=res["summary"][y]["records"],
                present_records=n,
                **dict(zip(COUNTS, c, strict=True)),
                p_last=f"{c[2] / informative:.6f}" if informative else "",
            )


def report(table):
    """Print the identifier summary and every field with one-copy pairs."""
    for r in table:
        if not r["field"]:
            print(
                f"{r['dataset']:18} {r['batch']:28} {r['label']:9} records={r['records']}"
                f" distinct={r['distinct_ids']} pairs={r['ids_two_copies']}"
                f" more={r['ids_more_copies']} conflicts={r['label_conflicts']}"
                f" identical={r['identical_pairs']}"
                f" units_dup={r['units_with_duplicates']}/{r['units']}"
            )
        elif r["first_only"] or r["last_only"]:
            print(
                f"  {r['field']:20} {r['label']:9} neither={r['neither']}"
                f" first={r['first_only']} last={r['last_only']} both={r['both']}"
                f" p_last={r['p_last'] or 'undefined'}"
            )


def main():
    names = ["ember2017v1", "ember2017v2", "ember2018v2", "bodmas", "sorel20m", *EMBER2024]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", default=names, choices=names)
    parser.add_argument(
        "--output", type=Path, default=WORKSPACE / "results/cross_dataset_audit.csv"
    )
    parser.add_argument("--jobs", type=int, default=16)
    parser.add_argument(
        "--download", action="store_true", help="Fetch missing external controls first."
    )
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    try:
        prepare_inputs(args.datasets, args.download)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.error(str(error))

    with ProcessPoolExecutor(args.jobs) as pool:
        futures = [pool.submit(fn, arg) for fn, arg in jobs(args.datasets)]
        results = []
        for future in futures:
            results.extend(future.result())
    table = list(rows(results))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=COLUMNS, lineterminator="\n", restval="")
        writer.writeheader()
        writer.writerows(table)
    report(table)


if __name__ == "__main__":
    main()
