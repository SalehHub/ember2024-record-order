"""Read the pinned manifests and verify every feature or model download."""

import hashlib
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def manifest(name):
    source = Path(__file__).with_name(f"{name}_manifest.json")
    return json.loads(source.read_text(encoding="utf-8"))


AUGUST = manifest("data")
JUNE = manifest("earlier")
MODELS = manifest("models")
REFERENCE = manifest("reference")


def verify_reference(folder):
    for entry in REFERENCE["files"]:
        verify(folder / entry["name"], entry)


def verify(path, entry):
    if path.stat().st_size != entry["size"]:
        raise ValueError(f"Unexpected size for {path}")
    with path.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    if digest != entry["sha256"]:
        raise ValueError(f"Checksum mismatch for {path}")


def fetch_verified(path, entry, url, *, download=False):
    """An existing file must match the manifest, even when downloading is allowed."""
    if path.exists():
        verify(path, entry)
        return path
    if not download:
        raise FileNotFoundError(f"Missing {path}. Use --download to fetch it.")

    path.parent.mkdir(parents=True, exist_ok=True)
    # Never leave a failed transfer under the name of a verified input.
    part = path.with_name(path.name + ".part")
    print(f"Downloading {path.name}", flush=True)
    if url.startswith("https://drive.google.com/"):
        # The optional BODMAS controls are hosted on Google Drive.
        file_id = url.rsplit("=", 1)[1]
        command = ["uvx", "--from", "gdown==7.0.0", "gdown", "-q", file_id, "-O", str(part)]
    else:
        command = [
            "curl",
            "--proto",
            "=https",
            "-fsSL",
            "--retry",
            "4",
            "--connect-timeout",
            "30",
            "--speed-time",
            "90",
            "--speed-limit",
            "8192",
            "--output",
            str(part),
            url,
        ]
    subprocess.run(command, check=True)
    verify(part, entry)
    part.replace(path)
    return path


def get_file(directory, release, entry, *, download=False):
    name = entry["name"]
    if not name or Path(name).name != name or name in (".", ".."):
        raise ValueError(f"Unexpected manifest name: {name}")
    source, revision = release["source"], release["revision"]
    if release is REFERENCE:
        url = f"https://raw.githubusercontent.com/{source}/{revision}/src/thrember/{name}"
    else:
        prefix = "" if release is MODELS else "datasets/"
        url = f"https://huggingface.co/{prefix}{source}/resolve/{revision}/{name}"
    return fetch_verified(directory / name, entry, url, download=download)


def prepare_inputs(work, download):
    """The June and August files share names, so keep them in separate folders."""
    with ThreadPoolExecutor(max_workers=3) as pool:
        tasks = []
        for folder, release in (
            ("data", AUGUST),
            ("earlier", JUNE),
            ("data", MODELS),
            ("reference", REFERENCE),
        ):
            for entry in release["files"]:
                tasks.append(
                    pool.submit(get_file, work / folder, release, entry, download=download)
                )
        for task in tasks:
            print("Verified", task.result(), flush=True)
