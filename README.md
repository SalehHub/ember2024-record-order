# Does record order leak the label in EMBER2024?

Code and results of the paper *"Label Leakage From Duplicate Selection in Malware
Detection Using EMBER2024 Capability Annotations"*.

## The problem

[EMBER2024](https://github.com/FutureComputing4AI/EMBER2024) is a public dataset for
training malware detectors. In its August 2025 release, each file outside the challenge
set is listed twice. Often only one of the two copies has capability annotations, which
describe what the program can do. In those pairs, the label decides which copy has them:

| File | First copy | Last copy |
| --- | --- | --- |
| Benign | annotated | empty |
| Malicious | empty | annotated |

A common way to remove duplicates is to keep the first or the last copy. A classifier can
then learn "has annotations" instead of "is malware", and its results look better than
they should. **Merge the annotations of the two copies** to avoid this.

## Setup

You need Python 3.12. Download or clone this repository and open a terminal in its
folder. Then create an environment and install the requirements. On a Mac, the
requirements need Apple silicon and macOS 14 or later.

On macOS or Linux:

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows (PowerShell):

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

If PowerShell says that running scripts is disabled, allow them for this window with
`Set-ExecutionPolicy -Scope Process RemoteSigned`. Answer `Y` if it asks, and run the
last two lines again.

In a hurry? Steps 1 and 2 below use only the Python standard library, so you can run
them without installing the requirements.

## Do I need to download data?

| Step | Download | Where it goes |
| --- | --- | --- |
| 1. Small example | Nothing | Included in `examples/` |
| 2. Main result | Nothing | Included in `results/` |
| 3. Training (optional) | About 35 GB | The code downloads it into `work/` |

You don't have to place any file yourself. If you already have the EMBER2024 archives,
see [Use files you already have](#use-files-you-already-have).

## 1. See the problem in six pairs

```sh
python audit.py examples/pairs.csv
```

For pairs with one annotated copy, this prints how often it is the last one. Label 0
is benign and label 1 is malicious.

```text
Last-copy share among pairs with one annotated copy
mixed  label 0 = 50.0%  label 1 = 50.0%
ordered  label 0 = 0.0%  label 1 = 100.0%
```

In `mixed`, the order says nothing about the label. In `ordered`, it gives the label
away, as in EMBER2024. To check your own data, see [the audit guide](docs/audit.md).

## 2. Replay the main result

```sh
python reproduce.py
```

This takes a few seconds and trains nothing. It uses the [saved counts](results/weekly.csv)
of our trained models, LightGBM and a neural network with three seeds each. The output
shows the change in recall, compared with merging the copies:

```text
Recall change relative to merging, in percentage points
first   +11.92 to +12.32
last    +12.89 to +13.39
random  -0.84 to +0.09
```

Keeping the first or last copy adds about 12 to 13 points of recall that come from the
order of the records. Choosing a copy at random does not. The full tables are saved in a new
folder under `runs/`.

For any other number in the paper, [the results guide](docs/results.md) names the file behind
each table and figure.

## 3. Train the models yourself (optional)

This needs the requirements from [Setup](#setup), the `curl` program, about 125 GB of
free disk space and several hours. We used a Mac with 128 GB of memory.

First download and prepare the data. You need no account. The files hold features taken
from programs, and no malware.

```sh
python experiments.py prepare --download
```

The code creates the `work/` folder, puts each file in its place and checks that it is
complete. If the download stops, run the same command again. It keeps the files that
are already complete.

```text
work/
  data/        August 2025 archives and the published EMBER2024 models (24.4 GB)
  earlier/     June 2025 archives (10.5 GB)
  reference/   the EMBER2024 feature code
  results/     your output tables and figures
```

Then train the models, compute the results and print the summary:

```sh
python experiments.py train
python experiments.py analyze
python reproduce.py --input work/results
```

Your files in `work/results/` have the same names as ours in [results/](results/), so you
can compare them. Small differences are normal on another computer.

To use another disk, add `--work PATH` to each `experiments.py` command and use
`--input PATH/results` in the last one.

### Use files you already have

Put the ZIP files in the folders below, without unpacking or renaming them. The August
and June files have the same names, so keep them apart.

| Files | Folder |
| --- | --- |
| [August 2025 archives](https://huggingface.co/datasets/joyce8/EMBER2024/tree/3d23efef7c0f0b702c5024400cfff4c3744a3832) (13 ZIP files) | `work/data/` |
| [June 2025 archives](https://huggingface.co/datasets/joyce8/EMBER2024/tree/9cce319e0a152cd8dfc276b6dea24f7c831df86a) (13 ZIP files) | `work/earlier/` |

Then run `python experiments.py prepare --download`. It checks your files and downloads
only what is missing. If a file is from another version, it stops and names the file.

[The experiment guide](docs/experiments.md) explains each step. It also has smaller checks
that you can run without training these models.

## What is in this repository

| Path | Content |
| --- | --- |
| [audit.py](audit.py) | Checks any set of paired records for this problem |
| [reproduce.py](reproduce.py) | Rebuilds the main result from the saved counts |
| [experiments.py](experiments.py) | Runs the full study, step by step |
| [study/](study/) | The code of the study, in `data`, `models` and `metrics` |
| [results/](results/) | Our results, including the numbers behind every table and figure |
| [examples/](examples/) | Small invented examples |
| [docs/](docs/) | Guides to the [results](docs/results.md), the [audit](docs/audit.md), the [experiments](docs/experiments.md) and the [data sources](docs/sources.md) |

We also [checked two public studies](docs/experiments.md#check-two-affected-studies)
that used one copy of each file.

## License and citation

The code and results use the [MIT license](LICENSE). EMBER2024 and the other sources keep
[their own terms](docs/sources.md#reuse). If you use this code, please cite
[this software](CITATION.cff) and the EMBER2024 paper.

## Acknowledgment

Claude Fable 5.2 helped debug and optimize the code and improve its documentation.
