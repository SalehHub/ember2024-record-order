"""Split the change in alerts by annotation availability and verify weekly totals."""

import csv
from typing import NamedTuple

from study.common import MODELED_PER_WEEK, SEEDS

# Every week has equal numbers of benign and malicious files.
MALWARE_PER_WEEK = MODELED_PER_WEEK // 2


class Placement(NamedTuple):
    """Alert changes of a model trained on first or last copies, against merged records."""

    learner: str
    seed: int
    rule: str
    tp_annotated: int
    tp_empty: int
    fp_annotated: int
    fp_empty: int


def read_rows(folder, name):
    with (folder / f"{name}.csv").open(newline="") as file:
        return list(csv.DictReader(file))


def load_group_counts(results):
    """Detections and false alarms for files with and without annotations in either copy."""
    return {
        (row["method"], int(row["seed"]), row["train"], row["annotated"] == "True"): (
            int(row["tp"]),
            int(row["fp"]),
        )
        for row in read_rows(results, "annotation_strata")
        if row["view"] == row["train"]
    }


def load_weekly_counts(results):
    return {
        (row["learner"], int(row["seed"]), row["features"], row["metric"], int(row["week"])): (
            int(row["flagged"]),
            int(row["denominator"]),
        )
        for row in read_rows(results, "contrast_weeks")
        if row["population"] == "full"
    }


def placement_counts(results):
    """Match per-group alert changes to the sum of the twelve weekly changes."""
    groups = load_group_counts(results)
    weeks = load_weekly_counts(results)

    def group_change(method, seed, rule, annotated):
        tp, fp = groups[method, seed, rule.lower(), annotated]
        merged_tp, merged_fp = groups[method, seed, "merged", annotated]
        return tp - merged_tp, fp - merged_fp

    def weekly_changes(learner, seed, rule, metric):
        for week in range(52, 64):
            flagged, files = weeks[learner, seed, rule, metric, week]
            # SA is the same model trained on merged records.
            merged_flagged, merged_files = weeks[learner, seed, "SA", metric, week]
            assert files == merged_files and (metric != "tpr" or files == MALWARE_PER_WEEK)
            yield flagged - merged_flagged

    for learner, method in (("LightGBM", "plus_tokens"), ("MLP", "mlp_tokens")):
        for seed in SEEDS:
            for rule in ("First", "Last"):
                tp_annotated, fp_annotated = group_change(method, seed, rule, True)
                tp_empty, fp_empty = group_change(method, seed, rule, False)
                recall_change = sum(weekly_changes(learner, seed, rule, "tpr"))
                false_alarm_change = sum(weekly_changes(learner, seed, rule, "fpr"))
                assert recall_change == tp_annotated + tp_empty
                assert false_alarm_change == fp_annotated + fp_empty
                yield Placement(
                    learner,
                    seed,
                    rule,
                    tp_annotated,
                    tp_empty,
                    fp_annotated,
                    fp_empty,
                )
