"""Merge annotation fields only after checking that the rest of the two records agree."""

import hashlib
from typing import NamedTuple

import orjson

FIELDS = ("caps", "ttps", "mbc")
KEYS = (("Namespace", "Capability"), ("Tactic", "Technique"), ("Objective", "Behavior"))


def digest(data):
    return hashlib.sha256(data).digest()


def non_annotation_digest(row):
    reduced = {k: v for k, v in row.items() if k not in FIELDS}
    return digest(orjson.dumps(reduced, option=orjson.OPT_SORT_KEYS))


class Copy(NamedTuple):
    raw: bytes
    base: bytes
    lengths: list[int]
    annotations: list[bytes]
    names: list[list[str]]


def tokens(row):
    """A name uses two descriptive fields. Addresses and counts do not enter it."""
    result = []
    for field, keys in zip(FIELDS, KEYS, strict=True):
        names = {orjson.dumps([item[key] for key in keys]).decode() for item in row[field]}
        result.append(sorted(names))
    return result


def summarize(row, line):
    # Keep digests while waiting for the second copy. A full weekly file can be large.
    arrays = [row[field] for field in FIELDS]
    return Copy(
        raw=digest(line.strip()),
        base=non_annotation_digest(row),
        lengths=[len(values) for values in arrays],
        annotations=[
            digest(orjson.dumps(values, option=orjson.OPT_SORT_KEYS)) for values in arrays
        ],
        names=tokens(row),
    )


def pair(first: Copy, second: Copy):
    if first.base != second.base:
        raise ValueError("Base fields differ between copies")

    same = []
    merged = []
    for i, field in enumerate(FIELDS):
        identical = first.annotations[i] == second.annotations[i]
        if first.lengths[i] and second.lengths[i] and not identical:
            raise ValueError(f"Conflicting nonempty {field} annotations")
        same.append(identical)
        merged.append(sorted(set(first.names[i]).union(second.names[i])))

    # Keep the original counts alongside the merged names so order remains observable.
    return (first.raw == second.raw, *same, *first.lengths, *second.lengths, *merged)
