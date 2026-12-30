"""Independently verify that the few adjacent-week repeats have the same model input."""

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from study.common import FILES_BY_FORMAT, MATRICES, RESULTS, order
from study.data.pairs import FIELDS


def main():
    table = pd.read_parquet(
        MATRICES / "regular.parquet", columns=["week", "fmt", "sha256", "y", "first", "last"]
    )
    repeats = table[table.sha256.duplicated(keep=False)]
    records = []
    for sha256, group in repeats.groupby("sha256"):
        assert len(group) == 2
        one, two = group.itertuples()
        assert one.week + 1 == two.week and one.fmt == two.fmt
        assert one.y == two.y == 0
        assert one.first == two.first
        inputs = []
        for item in [one, two]:
            name = f"{item.week:02d}_{item.fmt}"
            local = item.Index - order(item.fmt, item.week)
            assert 0 <= local < FILES_BY_FORMAT[item.fmt]
            meta = (
                pq.read_table(MATRICES / "meta" / (name + ".parquet"), columns=["sha256", *FIELDS])
                .slice(local, 1)
                .to_pylist()[0]
            )
            assert meta["sha256"] == sha256
            vectors = np.load(MATRICES / "vectors" / (name + ".npy"), mmap_mode="r")
            inputs.append((vectors[local].copy(), meta))
        (vector_one, meta_one), (vector_two, meta_two) = inputs
        same = np.array_equal(vector_one, vector_two, equal_nan=True) and meta_one == meta_two
        records.append([one.fmt, one.week, two.week, same, one.last != two.last])
    data = pd.DataFrame(
        records, columns=["format", "week_a", "week_b", "same_features", "different_scan_date"]
    )
    print(
        data.groupby("format").agg(
            n=("format", "size"),
            match=("same_features", "sum"),
            rescan=("different_scan_date", "sum"),
        )
    )
    data.groupby(["format", "week_a", "week_b"]).agg(
        n=("format", "size"),
        match=("same_features", "sum"),
        different_last_analysis=("different_scan_date", "sum"),
    ).to_csv(RESULTS / "repeat_check.csv")
    assert data.same_features.all()


if __name__ == "__main__":
    main()
