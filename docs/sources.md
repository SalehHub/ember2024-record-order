# Sources and credit

The study uses [EMBER2024 by Joyce and colleagues](https://doi.org/10.1145/3711896.3737431).
[Abdulwahab, Abdullah and Sallomi](https://doi.org/10.5281/zenodo.24387426)
documented the paired records and a way to merge their annotations. The
[issue discussion](https://github.com/FutureComputing4AI/EMBER2024/issues/22#issuecomment-7032759715)
describes the ordering in additional formats. This code implements the
comparison independently and measures its effect on the classifiers.

## Included here

[results/](../results/) holds the counts, rates and model settings of the study. [The results
guide](results.md) explains the files. These are used by the code:

- [weekly_audit.csv](../results/weekly_audit.csv) counts records and annotation
  coverage by week, file type and label. Columns `a`, `b` and `available`
  count annotations in the first copy, last copy and either copy.
- [weekly.csv](../results/weekly.csv) contains weekly aggregate counts from the
  fitted models. `native_count` and `merged_count` use the same fitted model
  on two test inputs. The quick replay uses `calibration=native` and
  `target=0.001`.
- [one_bit_check.json](../results/one_bit_check.json) records the presence-only
  rule on the four supported test formats. The two files in [examples](../examples/)
  are invented teaching examples.
- [affected_labels.json](../results/affected_labels.json) and
  [affected_prototype.json](../results/affected_prototype.json) hold the counts
  and scores from the [check of two affected studies](experiments.md#check-two-affected-studies).

These are study outputs and examples. The archive files, per-file predictions,
trained models and underlying samples are excluded.

## Inputs for the full run

The links point to the exact versions used. Each manifest lists filenames,
sizes in bytes and SHA-256 checksums. If you already have the files, arrange
them as shown and run without `--download`.

| Upstream version | Manifest | Local folder |
| --- | --- | --- |
| [August 2025 features](https://huggingface.co/datasets/joyce8/EMBER2024/tree/3d23efef7c0f0b702c5024400cfff4c3744a3832) | [13 archives](../study/data_manifest.json) | `work/data/` |
| [June 2025 features](https://huggingface.co/datasets/joyce8/EMBER2024/tree/9cce319e0a152cd8dfc276b6dea24f7c831df86a) | [13 archives](../study/earlier_manifest.json) | `work/earlier/` |
| [Benchmark classifiers](https://huggingface.co/joyce8/EMBER2024-benchmark-models/tree/e5b945dd90e1a1a1ec0cc07b3a17b52e9ba2d0c2) | [7 text models](../study/models_manifest.json) | `work/data/` |
| [Reference feature code](https://github.com/FutureComputing4AI/EMBER2024/tree/0ef753e81d98bf209f71b03cd331dfc190b5b54d/src/thrember) | [2 source files](../study/reference_manifest.json) | `work/reference/` |

The August data supply the model inputs. The June data check whether the
other fields and file order changed. The public models provide a static-feature
control. The full run imports the verified Python vectorizer and applies it
to JSON features. The one-bit audit never imports it.

The check of affected studies uses the August archives and
[two files](../study/prototype_manifest.json) from the
[PROV-HUNT repository](https://github.com/erpiyushkr/prov-hunt-malware-agent/tree/6ad5c87fe21220e82c6dfdf2ce5f45708eb34590),
saved in `work/prototype/`. The repository had no license file at that revision,
so its code and model are not included here. The other study is
[TACO-KAN by Tawfik and Fathi](https://doi.org/10.1016/j.jisa.2026.104757).

The optional cross-check adds three earlier [EMBER](https://github.com/elastic/ember)
releases, [BODMAS](https://whyisyoung.github.io/BODMAS/) metadata and labels,
and the [SOREL-20M](https://github.com/sophos/SOREL-20M) metadata database.
The [file list](../study/data/cross_dataset_audit.py) gives the original URLs,
checksums and paths relative to `work/cross-dataset/`.

## Reuse

The [MIT license](../LICENSE) applies to our Python code and result files. The
EMBER2024 data and model cards and the reference code identify
[Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0). Each external project retains its own terms.
Please cite [this software](../CITATION.cff) and the original sources you use.
