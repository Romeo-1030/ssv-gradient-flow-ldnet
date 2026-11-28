"""Package the completed early-only Burgers training, scoring outputs and replay inputs."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZIP_DEFLATED, ZipFile

HERE = Path(__file__).resolve().parent
BURGERS = HERE.parent
DUAL = BURGERS / "ldnet_dual"
ROOT = BURGERS.parents[1]
FORMAL = BURGERS / "formal_ssv/results"
LOCKED = FORMAL / "locked"
BEND = FORMAL / "velocity_bend"
DEST = ROOT / "deliveries/burgers_full_dual_ssv_ldnet.zip"


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify(path, expected):
    if sha(path) != expected:
        raise ValueError(f"SHA-256 mismatch for {path}")


def collect(out):
    inputs, frozen, scores = (read(out / name) for name in ("data_manifest.json", "frozen.json", "scores.json"))
    lock = read(LOCKED / "manifest.json")
    verify(out / "frozen.json", scores["frozen_sha256"])
    verify(out / "data_manifest.json", frozen["data_manifest_sha256"])
    required = {"README.md", "PROTOCOL.md", "model_full.py", "full_train.py", "run_background.ps1",
                "observed.py", "score_full.py", "package_result.py"}
    files = {HERE / name for name in required}
    files.update(HERE.glob("*.py"))
    files.update(out / name for name in ("data_manifest.json", "frozen.json", "scores.json", "test.npz",
                 "per_case.csv", "paired.csv", "candidates.csv", "seed_summary.csv", "rival_ranked.csv",
                 "noisy_profiles.png", "family_errors.png", "two_fronts_noisy.png", "dense_forecast.png",
                 "dense_per_case.csv", "dense_curve.csv", "dense_coverage.csv"))
    for suffix in ("*.png", "*.csv", "*.json"):
        files.update(out.glob(suffix))
    files.update(BURGERS / name for name in (
        "ldnet_dual/model.py", "ldnet_dual/evaluate.py", "ldnet_dual/plot_two_fronts.py", "ldnet_dual/data.py",
        "evaluate.py", "estimate.py", "baselines.py", "chart.py", "observations.py",
        "formal_ssv/freeze.py", "signed_ssv/train_model.py", "signed_ssv/affine_control.py",
    ))
    files.update([LOCKED/"manifest.json", LOCKED/"private_initials.json", BEND/"selection.json",
                  DUAL/"results/data_manifest.json", DUAL/"results/test.npz"])
    verify(LOCKED/"private_initials.json", scores["private_initials_sha256"])
    verify(LOCKED/"private_initials.json", lock["locked_sha256"]["private_initials.json"])
    verify(DUAL/"results/data_manifest.json", inputs["prior_input_manifest_sha256"])
    verify(out/"test.npz", frozen["test_sha256"])
    verify(DUAL/"results/test.npz", frozen["test_sha256"])
    if inputs["splits"]["test"]["archive_sha256"] != frozen["test_sha256"]:
        raise ValueError("Current test inputs disagree with the frozen model inventory")
    previous = read(DUAL/"results/data_manifest.json")
    if previous["frozen_bend"] != inputs["frozen_bend"] or inputs["test_targets"] or previous["test_targets"]:
        raise ValueError("Unexpected frozen input provenance")
    verify(BEND/"selection.json", inputs["frozen_bend"]["selection_sha256"])
    config = read(BEND/"selection.json")
    chosen = dict(zip(config["checkpoint_files"], config["checkpoint_sha256"], strict=True))
    if len(chosen) != 3 or chosen != inputs["frozen_bend"]["checkpoint_sha256"]:
        raise ValueError("Invalid frozen SSV ensemble")
    for name, digest in chosen.items():
        verify(BEND/name, digest)
        files.add(BEND/name)
    for split in ("train", "valid"):
        original = BURGERS/"signed_ssv/results"/f"{split}.npz"
        verify(original, lock["prior_archive_checks"]["calibration_"+split]["sha256"])
        verify(original, inputs["splits"][split]["source_sha256"])
        derived = out/f"calib_{split}.npz"
        if derived.exists():
            verify(derived, inputs["splits"][split]["archive_sha256"])
        files.add(original)
    # Keep the locked raw test observations in addition to the bit-identical
    # three-frame chart cache so the noise realization can be independently checked.
    verify(LOCKED/"three_frames.npz", lock["locked_sha256"]["three_frames.npz"])
    files.add(LOCKED/"three_frames.npz")
    for name, digest in frozen["sources"].items():
        if name in ("calib_train.npz", "calib_valid.npz"):
            split = name.removeprefix("calib_").removesuffix(".npz")
            if digest != inputs["splits"][split]["archive_sha256"]:
                raise ValueError(f"Frozen calibration input changed: {name}")
            continue
        rel = Path(name)
        if rel.is_absolute() or ".." in rel.parts:
            raise ValueError(f"Unexpected frozen source name {name}")
        source = (BURGERS if len(rel.parts)>1 else HERE) / rel
        verify(source, digest)
        files.add(source)
    checkpoints = {f"{arm}/seed{i}.pt" for arm in ("raw","ssv") for i in range(4)}
    if tuple(frozen["seeds"]) != tuple(range(4)) or set(frozen["checkpoints"]) != checkpoints:
        raise ValueError("Expected the eight final weights for four paired seeds")
    for name, digest in frozen["checkpoints"].items():
        path = out/name
        verify(path, digest)
        files.add(path)
        files.update(path.parent.glob("*.json"))
    complete_logs = [path for path in (out/"logs").glob("*/status.json") if read(path)["status"]=="complete"]
    if complete_logs:
        files.add(max(complete_logs,key=lambda p:p.stat().st_mtime_ns))
    for path in files:
        if not path.is_file() or path.stat().st_size == 0:
            raise ValueError(f"Missing complete package input: {path}")
    return sorted(files)


def package(out, destination):
    files = collect(out)
    members = {}
    for path in files:
        rel = ((HERE/"results"/path.relative_to(out)).relative_to(ROOT)
               if path.is_relative_to(out) else path.relative_to(ROOT))
        members[rel.as_posix()] = (path,sha(path))
    destination.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=destination.parent, prefix=destination.name+".", suffix=".tmp",
                            delete=False) as stream:
        stage = Path(stream.name)
    try:
        with ZipFile(stage, "w", ZIP_DEFLATED, compresslevel=5) as archive:
            for name,(path,_) in members.items():
                archive.write(path,name)
            archive.writestr("SHA256SUMS","".join(f"{digest}  {name}\n" for name,(_,digest) in members.items()))
        with ZipFile(stage) as archive:
            bad = archive.testzip()
            if bad is not None:
                raise ValueError(f"Invalid ZIP member {bad}")
            for name,(_,expected) in members.items():
                with archive.open(name) as stream:
                    if hashlib.file_digest(stream,"sha256").hexdigest() != expected:
                        raise ValueError(f"Packaged content changed for {name}")
        os.replace(stage,destination)
    finally:
        stage.unlink(missing_ok=True)
    print(f"{destination} ({len(members)+1} members, {destination.stat().st_size:,} bytes, SHA-256 {sha(destination)})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=HERE/"results")
    parser.add_argument("--zip",type=Path,default=DEST)
    args=parser.parse_args()
    package(args.out.resolve(),args.zip.resolve())
