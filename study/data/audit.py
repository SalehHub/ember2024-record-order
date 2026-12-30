"""Check the prepared metadata, mark repeated hashes and write the count tables.

This also saves keep.npy and utcweek.npy, which data.tokenize_views needs next.
"""

import hashlib
import json
from datetime import datetime, timezone

import numpy as np
import pyarrow.parquet as pq

from study.common import (
    CHALLENGE_FILES,
    FILES_BY_FORMAT,
    FILES_PER_WEEK,
    FIRST_DAY,
    FORMATS,
    MATRICES,
    MODELED_FORMATS,
    MODELED_PER_WEEK,
    RESULTS,
)
from study.data.pairs import FIELDS

START = int(
    datetime(FIRST_DAY.year, FIRST_DAY.month, FIRST_DAY.day, tzinfo=timezone.utc).timestamp()
)
SECONDS_PER_WEEK = 7 * 24 * 60 * 60
# Column a_caps describes caps in the first copy, and b_caps in the last copy.
COPY_FIELDS = [f"{copy}_{field}" for copy in ("a", "b") for field in FIELDS]
COUNTED = ["rows", "raw_equal", "any_different", "a", "b", "available", *COPY_FIELDS]


def utc_week(table):
    return (table["first"] - START) // SECONDS_PER_WEEK


def load(source, expected):
    equal = [f"{field}_equal" for field in FIELDS]
    columns = ["sha256", "week", "fmt", "y", "first", "last", "raw_equal", *equal, *COPY_FIELDS]
    table = pq.read_table(MATRICES / f"{source}.parquet", columns=columns).to_pandas()
    assert len(table) == expected
    assert table.sha256.str.fullmatch("[0-9a-f]{64}").all()
    assert table.week.between(0, 63).all() and table.fmt.isin(FORMATS).all()
    # From here on, count annotated files instead of the number of names in each.
    table[COPY_FIELDS] = table[COPY_FIELDS] > 0
    table["a"] = table[[f"a_{field}" for field in FIELDS]].any(axis=1)
    table["b"] = table[[f"b_{field}" for field in FIELDS]].any(axis=1)
    table["available"] = table.a | table.b
    table["any_different"] = ~table[equal].all(axis=1)
    table["period"] = np.where(table.week < 44, "fit", np.where(table.week < 52, "cal", "test"))
    table["rows"] = 1
    return table


def describe(table):
    return {
        "n": len(table),
        "distinct": int(table.sha256.nunique()),
        "date_mismatches": int((utc_week(table) != table.week).sum()),
        "first_min": int(table["first"].min()),
        "first_max": int(table["first"].max()),
        "bad_dates": int((table["last"] < table["first"]).sum()),
        "order_sha256": hashlib.sha256(("\n".join(table.sha256) + "\n").encode()).hexdigest(),
    }


def mark_repeats(regular):
    """Keep the first occurrence of a hash. Every repeat must fall in the test weeks."""
    repeated = regular.sha256.duplicated(keep="first")
    group = regular.loc[regular.sha256.duplicated(keep=False)]
    assert (group.week >= 52).all() and len(group) == 2 * int(repeated.sum())
    same = group.groupby("sha256")[["fmt", "y", "first", "a", "b"]].nunique()
    assert same.to_numpy().max() == 1
    summary = {
        "n": int(repeated.sum()),
        "weeks": sorted(group.week.unique().tolist()),
        "last_analysis_disagrees": int((group.groupby("sha256")["last"].nunique() > 1).sum()),
        "benign": int((regular.y[repeated] == 0).sum()),
        "within_test_only": True,
    }
    return repeated, summary


def check_placement(regular):
    """Annotations sit in the first copy for benign files and in the last for malware."""
    assert not np.any(regular.a & regular.b)
    assert np.all(~regular.a | (regular.y == 0)) and np.all(~regular.b | (regular.y == 1))
    assert np.all(regular.available == regular.any_different)
    assert not regular.loc[~regular.fmt.isin(MODELED_FORMATS), "available"].any()


def save_time_checks(regular, repeated):
    """The source week can be one ahead of the UTC week, but never crosses a split."""
    week = regular.week
    in_utc = utc_week(regular)
    assert (week - in_utc).isin([0, 1]).all()
    for boundary in (44, 52):
        assert ((in_utc < boundary) == (week < boundary)).all()
    regular["utc_week"] = in_utc
    regular["mismatch"] = in_utc != week
    regular["omitted"] = repeated
    unusual = regular[regular.mismatch | regular.omitted]
    counts = unusual.groupby(["fmt", "week", "utc_week", "y"])[["mismatch", "omitted"]].sum()
    counts.to_csv(RESULTS / "timestamp_checks.csv")


def save_row_flags(regular, repeated):
    modeled = regular.fmt.isin(MODELED_FORMATS)
    keep = ~repeated[modeled].to_numpy()
    assert keep[: 52 * MODELED_PER_WEEK].all()
    np.save(MATRICES / "keep.npy", keep)
    np.save(MATRICES / "utcweek.npy", regular.loc[modeled, "utc_week"].to_numpy().astype(np.int8))


def save_counts(regular, challenge, distinct):
    def count(table, *groups):
        return table.groupby(list(groups))[COUNTED].sum()

    weekly = count(regular, "week", "fmt", "y").reset_index()
    weekly["physical_lines"] = weekly["rows"] * 2
    assert len(weekly) == 64 * 2 * len(FORMATS)
    assert (weekly.rows * 2 == weekly.fmt.map(FILES_BY_FORMAT)).all()
    weekly.to_csv(RESULTS / "weekly_audit.csv", index=False)
    by_format = count(regular, "fmt", "y")
    by_format.to_csv(RESULTS / "format_audit.csv")
    print(by_format.to_string(), flush=True)
    count(regular, "period", "fmt", "y").to_csv(RESULTS / "period_audit.csv")
    count(distinct, "period", "fmt", "y").to_csv(RESULTS / "unique_audit.csv")
    by_class = count(distinct, "period", "y")
    by_class.to_csv(RESULTS / "class_audit.csv")
    print(by_class.to_string())
    first_copy = ["rows", "available", "a_caps", "a_ttps", "a_mbc"]
    challenge.groupby(["week", "fmt"])[first_copy].sum().to_csv(RESULTS / "challenge_audit.csv")


def audit():
    regular = load("regular", 64 * FILES_PER_WEEK)
    challenge = load("challenge", CHALLENGE_FILES)
    assert (challenge.y == 1).all() and challenge.sha256.is_unique
    report = {"regular": describe(regular), "challenge": describe(challenge)}

    before = regular.week < 52
    report["regular_challenge_overlap"] = int(challenge.sha256.isin(regular.sha256).sum())
    report["time_split_overlap"] = int(
        regular.loc[before, "sha256"].isin(regular.loc[~before, "sha256"]).sum()
    )
    assert report["regular_challenge_overlap"] == report["time_split_overlap"] == 0

    check_placement(regular)
    repeated, report["repeated_hashes"] = mark_repeats(regular)
    save_time_checks(regular, repeated)
    save_row_flags(regular, repeated)

    modeled = regular.fmt.isin(MODELED_FORMATS)
    distinct = regular.loc[modeled & ~repeated]
    save_counts(regular, challenge, distinct)
    wrong_class = (regular.a & (regular.y == 1)) | (regular.b & (regular.y == 0))
    report["regular"].update(
        {
            "lines": len(regular) * 2,
            "equal_lines_ignoring_whitespace": int(regular.raw_equal.sum()),
            "supported_occurrences": int(modeled.sum()),
            "supported_unique": len(distinct),
            "unique_available": int(distinct.available.sum()),
            "different_annotations": int(regular.any_different.sum()),
            "class_inconsistent_pairs": int(wrong_class.sum()),
            "both_informative": int((regular.a & regular.b).sum()),
            "negative_control_any": int(regular[~modeled].available.sum()),
        }
    )
    print(report)
    (RESULTS / "integrity.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    audit()
