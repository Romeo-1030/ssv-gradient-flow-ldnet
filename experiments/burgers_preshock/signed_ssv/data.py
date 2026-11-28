"""Create disjoint three-frame train/validation archives for the signed SSV pilot.

Normal operation uses the bundled release training and validation ICs. The
optional --extract-release argument reconstructs that small JSON file from
the known camera-ready heat archive, using only its initial profiles.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from observations import TIMES, field, initial


RELEASE_SHA = "6a584eb10be7df048ff20b85be6961e8d2b40b518c395c2f3bfe6ed855257c42"
RELEASE_COMMIT = "d2fbbc9a6a0acad41f0518c56f24c38a5087b12a"
PORTABLE_ICS = HERE / "release_calibration_ic.json"
SEED = 482719
COUNTS = {"train": {"random": 48, "rival": 12, "release": 36},
          "valid": {"random": 16, "rival": 4, "release": 12}}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def extract_release(source):
    if digest(source) != RELEASE_SHA:
        raise ValueError("Source SHA-256 differs from the archived release configuration")
    portable = {
        "tag": "ml4ps-2026-camera-ready", "commit": RELEASE_COMMIT,
        "source_sha256": RELEASE_SHA,
        "source_archive": "experiments/non_gaussian_heat/runs/ordinary_full_comparison_domain16_t10_cuda/data.npz",
        "source_hash_field": "config.json: protected_source_files.data.npz",
        "columns": ["amplitude", "center", "sigma"],
        "conversion": "A1=mass*p/(sqrt(2*pi)*sigma1); A2=mass*(1-p)/(sqrt(2*pi)*sigma2)",
        "sample_id_map": {}, "cases": {},
    }
    max_difference = 0.0
    with np.load(source, allow_pickle=False) as archive:
        if archive["t"][0] != 0:
            raise ValueError("Unexpected reference time")
        splits, sample_ids = archive["split"], archive["sample_id"]
        columns, rows = archive["parameter_names"].tolist(), archive["parameters"]
        x = archive["x"]
        first = archive["u"][:, 0, :]
        for split, counts in COUNTS.items():
            indices = np.flatnonzero(splits == split)
            if len(indices) != counts["release"]:
                raise ValueError(f"Unexpected source rows for {split}")
            cases = {}
            for j, idx in enumerate(indices):
                p = dict(zip(columns, rows[idx]))
                peaks = []
                for k, fraction in [(1, p["p"]), (2, 1 - p["p"])]:
                    sigma = p[f"sigma{k}"]
                    peaks.append([p["mass"]*fraction/(np.sqrt(2*np.pi)*sigma), p[f"c{k}"], sigma])
                reconstructed = initial(x, peaks)
                if not np.array_equal(reconstructed.astype(first.dtype), first[idx]):
                    raise ValueError(f"Failed to reconstruct initial field {sample_ids[idx]}")
                max_difference = max(max_difference, float(np.max(np.abs(reconstructed - first[idx]))))
                key = f"release_{split}{j:02d}"
                cases[key] = peaks
                portable["sample_id_map"][key] = str(sample_ids[idx])
            portable["cases"][split] = cases
    portable["verified_all_float32_values_equal_at_t0"] = True
    portable["max_abs_t0_difference_float64_to_archived_float32"] = max_difference
    write_json(PORTABLE_ICS, portable)


def sample_private(rng, split, release_cases):
    cases = {}
    for group in ("random", "rival"):
        for i in range(COUNTS[split][group]):
            mid = rng.uniform(-.45, .45)
            if group == "random":
                gap = rng.uniform(.45, 4.2)
                widths = rng.uniform(.45, .75, size=2)
                amplitudes = rng.uniform(.75, 1.25, size=2)
            else:
                gap = rng.uniform(3.5, 4.2)
                widths = rng.uniform(.48, .68, size=2)
                rate = rng.uniform(1.55, 1.82)
                delta = rng.uniform(-.002, .002)
                amplitudes = rate*widths*np.array([1, 1+delta])
            centers = mid + gap*np.array([-.5, .5])
            cases[f"{group}_{split}{i:02d}"] = np.column_stack((amplitudes, centers, widths)).tolist()
    if len(release_cases) != COUNTS[split]["release"]:
        raise ValueError("Portable IC file has unexpected calibration split")
    cases.update(release_cases)
    return cases


def generate(out):
    release = json.loads(PORTABLE_ICS.read_text(encoding="utf-8"))
    if release["source_sha256"] != RELEASE_SHA or release["commit"] != RELEASE_COMMIT:
        raise ValueError("Unexpected release IC provenance")
    out.mkdir(parents=True, exist_ok=True)
    x = np.linspace(-6, 6, 1025)
    rng = np.random.default_rng(SEED)
    manifest = {
        "seed": SEED, "release_private_ic_sha256": digest(PORTABLE_ICS), "counts": COUNTS,
        "time_grid": TIMES.tolist(), "x": [-6, 6, 1025], "archives_sha256": {},
        "observation_fields": ["x", "times", "ids", "frames"],
        "test": "Original, unchanged ../results/three_frames.npz (48 random, 16 rival, 24 release).",
    }
    seen = set()
    for split in COUNTS:
        cases = sample_private(rng, split, release["cases"][split])
        frames = []
        for params in cases.values():
            fingerprint = np.asarray(params, dtype="float64").tobytes()
            if fingerprint in seen:
                raise ValueError("Duplicate calibration IC")
            seen.add(fingerprint)
            if TIMES[-1]*np.exp(-.5)*sum(amp/w for amp, _, w in params) >= 1:
                raise ValueError("Early schedule outside guaranteed smooth regime")
            frames.append([field(x, t, params) for t in TIMES])
        path = out / f"{split}.npz"
        np.savez_compressed(path, x=x, times=TIMES, ids=np.array(list(cases)), frames=np.array(frames))
        manifest["archives_sha256"][path.name] = digest(path)
    write_json(out/"data_manifest.json", manifest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extract-release", type=Path)
    parser.add_argument("--out", default=HERE/"results", type=Path)
    args = parser.parse_args()
    if args.extract_release:
        extract_release(args.extract_release)
    generate(args.out)
