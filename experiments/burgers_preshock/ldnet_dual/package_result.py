"""Bundle the frozen Burgers LDNet comparison and all inputs needed to replay it."""
import hashlib
import json
import os
from pathlib import Path
import tempfile
from zipfile import ZIP_DEFLATED, ZipFile


HERE = Path(__file__).resolve().parent
BURGERS = HERE.parent
ROOT = BURGERS.parents[1]
OUT = HERE / "results"
LOCKED = BURGERS / "formal_ssv/results/locked"
BEND = BURGERS / "formal_ssv/results/velocity_bend"
DEST = ROOT / "deliveries/burgers_dual_ssv_ldnet.zip"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify(path, expected):
    if sha(path) != expected:
        raise ValueError(f"SHA-256 mismatch: {path}")


def package_inputs():
    data = read(OUT / "data_manifest.json")
    frozen = read(OUT / "frozen.json")
    scores = read(OUT / "scores.json")
    lock = read(LOCKED / "manifest.json")
    prior = read(BEND / "selection.json")
    verify(OUT / "frozen.json", scores["frozen_sha256"])
    files = {
        HERE / name for name in ("README.md", "PROTOCOL.md", "data.py", "model.py", "train.py",
                                 "evaluate.py", "plot_two_fronts.py", "run_background.ps1", "package_result.py")
    }
    files.update(OUT / name for name in ("data_manifest.json", "frozen.json", "scores.json",
                 "test.npz", "per_case.csv", "paired.csv", "candidates.csv", "noisy_profiles.png",
                 "family_errors.png"))
    files.update(OUT.glob("*.png"))
    # The reference scorer loads the parent evaluate.py by path. Its transitive
    # imports include the original baselines, characteristic and chart functions.
    files.update(BURGERS / name for name in (
        "evaluate.py", "estimate.py", "baselines.py", "chart.py", "observations.py",
        "formal_ssv/freeze.py", "signed_ssv/train_model.py", "signed_ssv/affine_control.py",
    ))
    files.update([LOCKED / "manifest.json", LOCKED / "private_initials.json", BEND / "selection.json"])
    verify(LOCKED / "private_initials.json", scores["private_initials_sha256"])
    verify(LOCKED / "private_initials.json", lock["locked_sha256"]["private_initials.json"])
    verify(BEND / "selection.json", data["frozen_bend"]["selection_sha256"])
    prior_weights = dict(zip(prior["checkpoint_files"], prior["checkpoint_sha256"], strict=True))
    if prior_weights != data["frozen_bend"]["checkpoint_sha256"] or len(prior_weights) != 3:
        raise ValueError("Frozen SSV input and prior selection disagree.")
    for filename, expected in prior_weights.items():
        verify(BEND / filename, expected)
        files.add(BEND / filename)
    for split in ("train", "valid", "test"):
        if split == "test":
            source = LOCKED / "three_frames.npz"
            source_hash = lock["locked_sha256"]["three_frames.npz"]
            derived_hash = frozen["test_sha256"]
        else:
            source = BURGERS / "signed_ssv/results" / f"{split}.npz"
            source_hash = lock["prior_archive_checks"]["calibration_"+split]["sha256"]
            derived_hash = frozen["inputs"][split]
        entry = data["splits"][split]
        verify(source, source_hash)
        files.add(source)
        if source_hash != entry["source_sha256"] or derived_hash != entry["archive_sha256"]:
            raise ValueError(f"Inconsistent {split} archive provenance.")
        cache = OUT / f"{split}.npz"
        if split == "test" or cache.exists():
            verify(cache, derived_hash)
    for name in ("PROTOCOL.md", "data.py", "train.py", "model.py"):
        verify(HERE / name, frozen["inputs"][name])
    checkpoints = {f"{arm}/seed{i}.pt" for arm in ("raw", "ssv") for i in range(3)}
    if checkpoints != set(frozen["checkpoints"]):
        raise ValueError("Expected three paired checkpoints per arm.")
    for name in checkpoints:
        path = OUT / name
        verify(path, frozen["checkpoints"][name])
        files.update([path, path.with_suffix(".json")])
    for p in files:
        if not p.is_file() or not p.stat().st_size:
            raise ValueError(f"Missing or empty package member: {p}")
    return sorted(files)


def main():
    files = package_inputs()
    hashes = {path.relative_to(ROOT).as_posix(): sha(path) for path in files}
    DEST.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=DEST.parent, prefix=DEST.name+".",
                                     suffix=".tmp", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        with ZipFile(temporary, "w", ZIP_DEFLATED, compresslevel=5) as archive:
            for name in hashes:
                archive.write(ROOT / name, name)
            archive.writestr("SHA256SUMS", "".join(f"{value}  {name}\n" for name, value in hashes.items()))
        with ZipFile(temporary) as archive:
            bad = archive.testzip()
            if bad is not None:
                raise ValueError(f"CRC error in archive member {bad}")
            for name, expected in hashes.items():
                with archive.open(name) as stream:
                    actual = hashlib.file_digest(stream, "sha256").hexdigest()
                if actual != expected:
                    raise ValueError(f"Packaged bytes changed: {name}")
        os.replace(temporary, DEST)
    finally:
        temporary.unlink(missing_ok=True)
    print(f"{DEST} ({len(files)+1} members, {DEST.stat().st_size:,} bytes, SHA-256 {sha(DEST)})")


if __name__ == "__main__":
    main()
