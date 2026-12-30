# Rebuild the experiments

First follow the [setup steps](../README.md#setup) in the README, and run all commands
from the main folder of the repository. Everything here starts from public feature
records and never needs malware binaries.

## Check the effect of a single bit

This check needs curl but none of the installed packages. It downloads about 4.01 GB on the
first run. It reads the August 2025 test archives for Win32, Win64, .NET and ELF.

```sh
python -m study.one_bit --download --output one-bit.json
python -m study.one_bit --check one-bit.json
```

The first command computes the report directly from JSON records, checks it
against [the supplied result](../results/one_bit_check.json) and creates a new
file. The second checks the saved report offline. To use local archives, omit
`--download` and pass `--archives PATH`. To rerun without saving, omit `--output`.

The rule flags any file whose selected copy contains an annotation. On
545,929 distinct files you should get

| Copy | Detections | False alarms |
| --- | ---: | ---: |
| First | 0 | 192,714 |
| Last | 240,772 | 0 |
| Merged | 240,772 | 192,714 |

The zero in the second row comes from how this release stores annotations.
It gives no information about false alarms on new software.

The presence rule in Tables 6 and 7 of the paper differs. It learns from the training
files which value points to malware, and its threshold comes from the calibration files.
On first copies, a missing annotation points to malware. Too many benign files lack
annotations as well, so the rule flags no file.

## Train the classifiers

Allow several hours and about 125 GB of free storage. The [pinned inputs](sources.md)
take 34.85 GB. The remaining space is for matrices, models and intermediate
results. The tested machine used Apple silicon with 128 GB of unified memory.
Reducing `--jobs` saves memory while reading the archives. Fitting the models
still requires large dense matrices.

### Environment

Training needs Python 3.12 and the exact package versions in
[requirements.txt](../requirements.txt), installed in the
[setup steps](../README.md#setup). Check the installation with

```sh
python -m pip check
```

It should print `No broken requirements found.` The study uses PyTorch on Metal
when available and falls back to the CPU. Use `--device cpu` for an explicit
CPU run. Other platforms may require compatible PyTorch or OpenMP packages.

### Run one stage at a time

```sh
python experiments.py prepare --download
python experiments.py train
python experiments.py analyze
python reproduce.py --input work/results
```

1. **Prepare** verifies the byte count and SHA-256 of every input before use.
   It downloads the pinned reference vectorizer, checks the two revisions,
   pairs the August records and builds the vocabulary from weeks 0–43.
   Look for `Verified 545,929 distinct files`.
2. **Train** fits the primary models and controls. The inputs cover 44 training
   weeks, eight calibration weeks and twelve test weeks. The challenge set is
   kept separate. There are 60 primary runs, 12 tree and 18 neural controls,
   and 14 additional tree fits for the comparison on annotated files.
3. **Analyze** checks predictions, computes the paired differences and writes
   the result tables and five plots to `work/results/`. Check for 258 rows
   in `comparisons.csv` and ten in `tree_seeds.csv`, excluding the headers.
   [Our files](results.md) in `results/` have the same names.
4. **Replay** reads the newly computed counts and writes the short summary to a
   new folder under `runs/`. Compare it with the [reported ranges](../README.md#2-replay-the-main-result).
   Hardware, thread counts and library versions can change fitted scores.

`python experiments.py all --download` runs the first three stages. To use
another disk, pass the same `--work PATH` to each experiment command and
`--input PATH/results` to the replay. Skip `--download` for local files.
Preparation and training reuse completed files. Analysis replaces the derived
tables and plots in the chosen workspace. Use a new workspace when changing
settings or code. Leave assertions enabled.

### What the comparisons mean

`full` uses all eligible files. `restricted` keeps the original fit and
restricts calibration and evaluation to annotated files. `refit` also trains
on annotated files only. In `points.csv` and `comparisons.csv`, S means static
features, B the presence bit, C the three counts and A the annotation names.
The counts use the training vocabulary.

All models in the quick comparison use their own threshold. At most 0.1% of
the benign calibration files may exceed it. Ties at the threshold raise no
alert. Test false alarm rates can differ. The separate `retro` columns use
test labels for a retrospective ranking comparison.

## Check two affected studies

The paper names three works that used one copy of each file. This check covers two of
them, and [the third](#the-third-work) needs no download. The check needs
the [installed requirements](../README.md#setup), but none of the training stages. It
downloads 9.62 GB unless `prepare` has already fetched the archives.

```sh
python experiments.py affected --download
```

It compares both reports with the [supplied](../results/affected_labels.json)
[results](../results/affected_prototype.json) and saves them in `work/results/`.
Another run repeats the check and replaces both reports there.
Omit `--download` if the files are already in place.

### TACO-KAN

[This study](https://doi.org/10.1016/j.jisa.2026.104757) kept the first
occurrence of each hash. The check counts files with capability names in the
Win32 and Win64 test archives.

| Copy | Benign | Malicious |
| --- | ---: | ---: |
| First | 161,451 | 0 |
| Last | 0 | 210,851 |

The first number equals the count in the article. Its training targets are
ATT&CK techniques and MBC behaviors, stored in `ttps` and `mbc`. The last copies
fill these fields for 199,415 and 204,621 malicious files, and the first copies
for none. The check stops at these counts. It does not rebuild the article's
238 selected labels or repeat its training.

The annotations are not inputs to its detector. These counts do not show that
its detection results are inflated.

This part needs only Python and curl. To run it alone, which downloads 3.77 GB,
use `python -m study.affected labels --download`.

### PROV-HUNT

We found no peer-reviewed article about
[this public research prototype](https://github.com/erpiyushkr/prov-hunt-malware-agent). It
[reads the first weekly Win64 file](https://github.com/erpiyushkr/prov-hunt-malware-agent/blob/6ad5c87fe21220e82c6dfdf2ce5f45708eb34590/src/baseline/data.py)
of the training and test partitions until it has 2,000 and 1,000 files per class, which
returns only first copies. It flags a file when the score is at least 0.5.
The check covers its LightGBM baseline and none of its other parts. It rebuilds
the [input features](https://github.com/erpiyushkr/prov-hunt-malware-agent/blob/6ad5c87fe21220e82c6dfdf2ce5f45708eb34590/src/baseline/ember_baseline.py)
and scores the published model on the same 2,000 test files. Only the source of
the annotations changes.

| Test annotations | Detections | False alarms |
| --- | ---: | ---: |
| First | 986 | 7 |
| Last | 280 | 360 |
| None | 986 | 360 |
| Merged | 280 | 7 |

The first row must reproduce the [published accuracy](https://github.com/erpiyushkr/prov-hunt-malware-agent/blob/6ad5c87fe21220e82c6dfdf2ce5f45708eb34590/PROJECT_STATE.md#L87-L93)
of 98.95%, or the check stops.
The model is then refitted with five seeds, using the same rule for training
and testing. Mean accuracy was 98.91% on first copies, 94.38% on merged copies
and 94.46% without annotations. Refitted scores can vary with the platform, so
they are printed but not checked.

The check downloads the model and one source file from a fixed revision. It
reads lists of API names from that file and never runs it.

### The third work

An [archived manuscript by Beg](https://doi.org/10.5281/zenodo.24663531) also kept the
first copies. It counts 1,078,205 benign Windows PE files with capability names and no
malicious file. To get the same number from [our counts](../results/unique_audit.csv), add
`a_caps` for the benign Win32, Win64 and .NET files. The last copies (`b_caps`) name
capabilities for 1,284,366 of the 1,440,000 malicious files. The manuscript did not use
the annotations for detection.

## What this repository leaves out

The prepare stage builds the inputs of 32 files from each weekly test file a second
time, with separate code. The paper also reports larger checks. Their code is not
here, but [results/checks/](../results/checks/) has the reports.

| Report | Check |
| --- | --- |
| [weight_replay](../results/checks/weight_replay.csv) | Test scores of the 60 main models, calculated again from the raw records |
| [annotated_replay](../results/checks/annotated_replay.csv), [tree_seed_replay](../results/checks/tree_seed_replay.csv), [neural_replay](../results/checks/neural_replay.csv) | Calibration and test scores of the other 44 models, calculated again |
| [refit_check](../results/checks/refit_check.csv) | 13 models trained a second time |
| [regenerated](../results/checks/regenerated.json) | Checksums of the 455 prepared files in `work/matrices/`, which a second Python environment gave again |

We also compared the calculations of Section VI with every possible choice on small
invented datasets. Those tests, the trained models and the scores of single files are not
here either. The author can share the models and scores on request.

## Optional comparison with earlier benchmarks

After preparation, the following command adds about 9.2 GB. It needs
[uv](https://docs.astral.sh/uv/) to fetch the BODMAS files. Omit `--download` if the files are already in place.

```sh
python experiments.py cross-check --download
```

To check only some of the releases, name them and save the table under another name:

```sh
python -m study.data.cross_dataset_audit --datasets bodmas ember2018v2 --download --output work/results/two_releases.csv
```

The first command writes `work/results/cross_dataset_audit.csv` for all seven releases. The
`weekly file` rows count within individual files. The `release` rows regroup
hashes across files, including the challenge set. A recurring hash can appear
in several weeks, so summing weekly counts would overstate the number of
distinct files.
