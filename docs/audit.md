# Audit a set of pairs

Start with [pairs.csv](../examples/pairs.csv). Give each copy its own row
and keep the original order. The copies can be far apart.

| Column | Meaning |
| --- | --- |
| `batch` | A group with its own ordering, such as a weekly file |
| `id` | File identifier, unique to a pair within a batch |
| `label` | `0` for benign or `1` for malicious |
| `present` | `1` if this copy has the annotation of interest, `0` otherwise |

Run `python audit.py examples/pairs.csv --out counts.csv` from the project root.
The two labels should have equal last-copy shares in `mixed`. Replace the input
path to check your own data. Choose a new output name for each run.

## Which pairs count?

Both copies must have the same label. Missing partners, third copies and
inconsistent labels stop the audit. The same ID in a different batch starts
a new pair.

For each label, the CSV counts `neither`, `first_only`, `last_only` and `both`.
The last-copy share is `last_only / (first_only + last_only)`. The two other
cases tell us about coverage but say nothing about position. A blank share
means there were no informative pairs. The final column subtracts the share
for label 0 from the share for label 1.

Check the counts as well as the percentages. The two ordered pairs in the
example demonstrate a mechanism. They are too few to support a general claim.

## Read the two study tables

`python reproduce.py` writes the following tables. It fits no models. It stops
if a week, file type, classifier or seed is missing.

- `placement.csv` uses [weekly_audit.csv](../results/weekly_audit.csv). Each row
  is a week and file type. The study counts a copy as annotated when any of
  `caps`, `ttps` or `mbc` is nonempty. Both classes have informative pairs in
  256 of 384 groups. In all 256 the last-copy shares are 0 and 1.
- `comparisons.csv` uses [weekly.csv](../results/weekly.csv). Each row is a
  learner, seed and selection rule. Detections and false alarms are summed
  over weeks 52–63 before computing rates. The test population is 273,000
  malicious and 272,929 benign files after removing repeat hashes.

### Two questions that give different answers

For LightGBM, seed 17, the first-copy fit detects 267,213 malicious files
and the merged fit detects 234,142. Each uses its own calibration cutoff.
Their difference is `100 × (267213 − 234142) / 273000`, or **12.11 percentage
points**. This is `gain_pp`.

Now keep the first-copy model and cutoff fixed. Give it the merged record
only at test time. It detects **49,475** malicious files. This is
`merged_test_detections`. The corresponding benign count is
`merged_test_false_alarms`. This second comparison isolates a change to the
input of an existing model.

## Already have two scores per file?

After [installing the requirements](../README.md#setup), try

```sh
python -m study.metrics.bounds examples/scores.csv --threshold 0.5
```

The [four example files](../examples/scores.csv) have one unique `id` each,
a binary label `y` and two scores from the same fixed detector. A score must
exceed the threshold to raise an alert. One benign and one malicious decision
can change. You should see `fp_unstable` and `tp_unstable` both equal to 1.

Across all ways of selecting one copy **independently per file**, AUC ranges
from 0.75 to 1.00. Both uniform rules happen to give 1.00. The endpoints use
the labels to bound sensitivity. They cannot serve as selection rules on
unseen files.
