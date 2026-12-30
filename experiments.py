"""Run the EMBER2024 experiments from public features. For the small replay use reproduce.py."""

import argparse
import os
import subprocess
import sys
import sysconfig
from pathlib import Path

from study.fetch import prepare_inputs

ROOT = Path(__file__).resolve().parent


def configure(work):
    # Keep each worker from starting a second pool of BLAS threads.
    os.environ.update(
        EMBER_WORK=str(work),
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        VECLIB_MAXIMUM_THREADS="1",
        NUMEXPR_NUM_THREADS="1",
        OMP_NUM_THREADS="4",
        PYTHONUTF8="1",
        MPLBACKEND="Agg",
    )
    if sys.platform == "darwin":
        libraries = Path(sysconfig.get_path("purelib")) / "sklearn/.dylibs"
        if (libraries / "libomp.dylib").exists():
            current = os.getenv("DYLD_LIBRARY_PATH")
            os.environ["DYLD_LIBRARY_PATH"] = (
                f"{libraries}:{current}" if current else str(libraries)
            )


def run(module, *args):
    # A process per step releases the training matrices before the next fit.
    print(f"\nRunning {module}", flush=True)
    command = [sys.executable, "-B", "-m", f"study.{module}", *map(str, args)]
    subprocess.run(command, cwd=ROOT, check=True)


def prepare(work, download, jobs):
    prepare_inputs(work, download)
    (work / "results").mkdir(parents=True, exist_ok=True)
    run("data.prepare", "--jobs", jobs)
    run("data.audit")
    run("data.repeat_check")
    run("data.tokenize_views")
    run("data.compare_versions", "--jobs", jobs)
    run("data.report_benchmarks")
    run("data.scan_ties", "--jobs", jobs, "--output", work / "results/scan_ties.csv")
    run("data.direct_input", "--jobs", jobs)
    report = work / "results/one_bit_check.json"
    recount = ["--jobs", jobs, "--archives", work / "data"]
    if report.exists():
        # Read the archives again, then check the report saved by an earlier run.
        run("one_bit", *recount)
        run("one_bit", "--check", report)
    else:
        run("one_bit", *recount, "--output", report)


def train(device):
    # Fixed thread counts help repeat the original fits. --jobs only sets the archive readers.
    run("models.fit", "--threads", 14)
    run("models.count_control", "--threads", 8)
    run("models.annotated", "--threads", 10)
    run("models.neural", *device)
    run("models.neural_controls", *device)
    # The seven later seed pairs only enter the annotated-file comparison.
    run("models.annotated", "--threads", 10, "--extra-seeds")


def analyze(jobs, device):
    run("metrics.evaluate")
    run("metrics.sensitivity")
    run("metrics.operating_points")
    run("metrics.routing")
    run("metrics.overlap", "--jobs", jobs)
    run("metrics.observed_names")
    run("metrics.margins", *device)
    run("metrics.direct_scores")
    run("metrics.permutation", "--threads", 18)
    run("metrics.reporting")
    run("metrics.comparisons")
    run("metrics.similar_files")
    run("metrics.figures")
    run("metrics.placement_figure")


def check_affected(work, download, jobs):
    results = work / "results"
    results.mkdir(parents=True, exist_ok=True)
    inputs = ["--archives", work / "data", "--source", work / "prototype", "--jobs", jobs]
    if download:
        inputs.append("--download")
    for study in ("labels", "prototype"):
        report = results / f"affected_{study}.json"
        # Replace an earlier report only after the new one has passed its checks.
        fresh = report.with_suffix(".json.part")
        fresh.unlink(missing_ok=True)
        run("affected", study, *inputs, "--output", fresh)
        fresh.replace(report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage", choices=["prepare", "train", "analyze", "all", "cross-check", "affected"]
    )
    parser.add_argument(
        "--work", type=Path, default=ROOT / "work", help="Dedicated experiment folder"
    )
    parser.add_argument("--download", action="store_true", help="Fetch missing public inputs")
    parser.add_argument("--jobs", type=int, default=6, help="Workers for reading archives")
    parser.add_argument("--device", choices=["cpu", "mps", "cuda"], help="PyTorch device")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Run without -O so the study's consistency checks are enabled.")
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    if args.download and args.stage in ("train", "analyze"):
        parser.error("The train and analyze stages do not download anything.")

    work = args.work.resolve()
    if work == ROOT or any(
        work.is_relative_to(ROOT / folder) for folder in ("results", "study", "examples", "docs")
    ):
        parser.error("Choose a separate workspace, such as work/")
    required = ["index.npz", "tokens.npz", "vocab.json", "direct.npz"]
    if args.stage in ("train", "analyze") and not all(
        (work / "matrices" / name).is_file() for name in required
    ):
        parser.error("Run the prepare stage first with the same --work directory.")
    # The train stage writes this file last.
    if args.stage == "analyze" and not (work / "results/annotated_runs/SCA-107.json").is_file():
        parser.error("Run the train stage first with the same --work directory.")
    configure(work)
    device = ["--device", args.device] if args.device else []
    if args.stage in ("prepare", "all"):
        prepare(work, args.download, args.jobs)
    if args.stage in ("train", "all"):
        train(device)
    if args.stage in ("analyze", "all"):
        analyze(args.jobs, device)
    if args.stage == "cross-check":
        extra = ["--download"] if args.download else []
        run("data.cross_dataset_audit", "--jobs", args.jobs, *extra)
    if args.stage == "affected":
        check_affected(work, args.download, args.jobs)
    print(f"Finished {args.stage} in {work}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        raise SystemExit(str(error)) from error
