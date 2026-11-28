"""Package the completed pre-shock loss ablation and its replay inputs."""
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZIP_DEFLATED, ZipFile


HERE = Path(__file__).resolve().parent
BURGERS = HERE.parent
PROJECT = HERE.parents[2]
RESULTS = HERE / "results"
TARGET = PROJECT / "deliveries/burgers_preshock_formal_ssv.zip"

DEPENDENCIES = (
    "chart.py", "baselines.py", "estimate.py", "evaluate.py", "observations.py",
    "release_test_ic.json", "results/three_frames.npz", "results/private_initials.json",
    "signed_ssv/affine_control.py", "signed_ssv/model_predict.py", "signed_ssv/score.py",
    "signed_ssv/train_model.py", "signed_ssv/data.py", "signed_ssv/release_calibration_ic.json",
    "signed_ssv/results/train.npz", "signed_ssv/results/valid.npz", "signed_ssv/results/data_manifest.json",
)


def require(paths):
    for path in paths:
        if not path.is_file() or path.stat().st_size == 0:
            raise ValueError(f"Missing or empty input: {path}")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify_hash(path, expected):
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch: {path}")


def completed_run():
    expected = [
        "calibration_audit.json", "locked/manifest.json", "locked/private_initials.json",
        "locked/three_frames.npz", "predictions.json", "scores.json", "per_event.csv",
        "per_forecast.csv", "paired.csv", "seed_sensitivity.csv", "locked_profiles.png",
        "locked_metrics.png", "locked_collapse.png",
    ]
    require(RESULTS / name for name in expected)
    metadata = read_json(RESULTS / "scores.json")["metadata"]
    verify_hash(RESULTS / "predictions.json", metadata["predictions_sha256"])
    for cohort, directory in (("locked", RESULTS / "locked"), ("legacy", BURGERS / "results")):
        verify_hash(directory / "three_frames.npz", metadata["provenance"]["observations_sha256"][cohort])
        verify_hash(directory / "private_initials.json", metadata["initials_sha256"][cohort])
    for arm in ("inverse", "velocity", "velocity_bend"):
        directory = RESULTS / arm
        selector = directory / "selection.json"
        verify_hash(selector, metadata["provenance"]["selection_sha256"][arm])
        config = read_json(selector)
        require(directory / f"seed{i}_gamma{j:02d}.pt"
                for i in range(len(config["seed_ids"])) for j in range(len(config["candidates"])))
        for checkpoint, expected_hash in zip(config["checkpoint_files"], config["checkpoint_sha256"], strict=True):
            verify_hash(directory / checkpoint, expected_hash)
    audit = read_json(RESULTS / "calibration_audit.json")
    for split in ("train", "valid"):
        verify_hash(BURGERS / f"signed_ssv/results/{split}.npz", audit[split]["source_sha256"])


def members():
    completed_run()
    files = {BURGERS / name for name in DEPENDENCIES}
    require(files | {HERE / "PROTOCOL.md"})
    files.update(p for p in HERE.iterdir() if p.is_file() and p.suffix.lower() in {".py", ".md", ".ps1", ".txt"})
    for path in RESULTS.rglob("*"):
        if {"background_logs", "__pycache__"}.intersection(path.relative_to(RESULTS).parts):
            continue
        if path.is_file() and not path.name.endswith(("_cache.npz", ".tmp", ".lock", ".log", ".pyc")):
            files.add(path)
    return sorted(files)


def main():
    files = members()
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=TARGET.parent, prefix=TARGET.name + ".", suffix=".tmp", delete=False) as stream:
        stage = Path(stream.name)
    try:
        with ZipFile(stage, "w", compression=ZIP_DEFLATED, compresslevel=6) as archive:
            for path in files:
                archive.write(path, path.relative_to(PROJECT).as_posix())
        with ZipFile(stage) as archive:
            bad = archive.testzip()
            if bad is not None:
                raise ValueError(f"CRC check failed: {bad}")
        os.replace(stage, TARGET)
    finally:
        stage.unlink(missing_ok=True)
    print(f"{TARGET} ({len(files)} files, {TARGET.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
