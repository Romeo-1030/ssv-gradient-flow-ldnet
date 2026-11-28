"""Create and lock the independent formal Burgers SSV test observations."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import sys

import numpy as np


HERE = Path(__file__).resolve().parent
BURGERS = HERE.parent
sys.path.insert(0, str(BURGERS))
from observations import TIMES, field


SEED = 851902
COUNTS = {"random": 96, "rival": 32, "mixture": 48}
REFERENCES = {
    "calibration_train": BURGERS/"signed_ssv/results/train.npz",
    "calibration_valid": BURGERS/"signed_ssv/results/valid.npz",
    "historical_test": BURGERS/"results/three_frames.npz",
}
SOURCE = "https://github.com/Romeo-1030/ssv-gradient-flow-ldnet/tree/d2fbbc9a6a0acad41f0518c56f24c38a5087b12a/experiments/two_gaussian_gamma4"


def draw_cases():
    rng = np.random.default_rng(SEED)
    cases = {}
    for group, count in COUNTS.items():
        for i in range(count):
            if group == "mixture":
                p = rng.uniform(.25, .75)
                widths = rng.uniform(.5, 1.5, 2)
                centroid = rng.uniform(-1., 1.)
                distance = rng.uniform(0., 6.)
                centers = centroid + np.array([p-1, p])*distance
                amplitudes = np.array([p, 1-p])/(np.sqrt(2*np.pi)*widths)
            else:
                mid = rng.uniform(-.45, .45)
                if group == "random":
                    distance = rng.uniform(.45, 4.2)
                    widths = rng.uniform(.45, .75, 2)
                    amplitudes = rng.uniform(.75, 1.25, 2)
                else:
                    distance = rng.uniform(3.5, 4.2)
                    widths = rng.uniform(.48, .68, 2)
                    rate = rng.uniform(1.55, 1.82)
                    delta = rng.uniform(-.002, .002)
                    amplitudes = rate * widths * np.array([1., 1.+delta])
                centers = mid + np.array([-.5, .5])*distance
            cases[f"{group}{i:03d}"] = np.column_stack((amplitudes, centers, widths)).tolist()
    return cases


def sha(data):
    return hashlib.sha256(data).hexdigest()


def serialized(obj):
    return (json.dumps(obj, indent=2, allow_nan=False)+"\n").encode("utf-8")


def frame_hashes(frames):
    return {sha(np.ascontiguousarray(a, dtype="<f8").tobytes()) for a in frames}


def lock_file(path, content):
    if path.exists():
        if sha(path.read_bytes()) != sha(content):
            raise ValueError(f"Existing output differs from locked generation: {path}")
        return
    with path.open("xb") as stream:
        stream.write(content)


def generate(out):
    cases = draw_cases()
    x = np.linspace(-6., 6., 1025)
    # For every admissible draw, |min u0'| <= exp(-1/2) sum(A/sigma).
    # The bounds use only family parameter ranges, including unit total mass.
    max_compression = np.exp(-.5)*np.array(
        [2*1.25/.45, 1.82*(2.002), 1./(np.sqrt(2*np.pi)*.5**2)])
    smooth_bounds = dict(zip(COUNTS, (TIMES[-1]*max_compression).tolist()))
    if max(smooth_bounds.values()) >= 1.:
        raise ValueError("Third frame not certified smooth for the entire design")
    fields = np.array([[field(x,t,params) for t in TIMES] for params in cases.values()])
    own_ids, own_hashes = set(cases), frame_hashes(fields[:,0])
    if len(own_hashes) != len(cases):
        raise ValueError("Duplicate early fields in new test set")
    audits = {}
    for role, path in REFERENCES.items():
        with np.load(path, allow_pickle=False) as existing:
            if not np.array_equal(x, existing["x"]) or not np.array_equal(TIMES, existing["times"]):
                raise ValueError(f"Incompatible observation coordinates in {role}")
            ids = set(existing["ids"].tolist())
            fingerprints = frame_hashes(existing["frames"][:,0])
        if own_ids & ids or own_hashes & fingerprints:
            raise ValueError(f"Overlap with {role}")
        audits[role] = {"relative_to_burgers": path.relative_to(BURGERS).as_posix(),
                        "sha256": sha(path.read_bytes()), "n":len(ids),
                        "shared_ids": 0, "shared_first_frame_sha256": 0}

    buffer = io.BytesIO()
    np.savez_compressed(buffer, x=x, times=TIMES, ids=np.array(list(cases)), frames=fields)
    outputs = {"three_frames.npz": buffer.getvalue(), "private_initials.json": serialized(cases)}
    manifest = {
        "seed": SEED, "numpy_rng": "default_rng/PCG64", "counts": COUNTS,
        "sources": {"random_and_rival": "../observations.py",
                    "unit_mass_mixture_distribution": SOURCE,
                    "mixture_description": "Fresh independent draws from the camera-ready family, not members of its original 24-case test split."},
        "families": {
            "random": "mid U(-.45,.45), separation U(.45,4.2), each sigma U(.45,.75), amplitude U(.75,1.25)",
            "rival": "mid U(-.45,.45), separation U(3.5,4.2), sigmas U(.48,.68), A/sigma = r times (1,1+delta), r U(1.55,1.82), delta U(-.002,.002)",
            "mixture": "mass 1, p U(.25,.75), each sigma U(.5,1.5), centroid C U(-1,1), separation d U(0,6), centers C-(1-p)d and C+pd"},
        "times": TIMES.tolist(), "grid": {"min": -6., "max": 6., "n": len(x)},
        "family_max_t3_compression_bound": smooth_bounds,
        "source_hashes": {"observations.py":sha((BURGERS/"observations.py").read_bytes()),
                          "lock_data.py":sha(Path(__file__).read_bytes())},
        "observation_fields": ["x", "times", "ids", "frames"],
        "prior_archive_checks": audits,
        "locked_sha256": {name:sha(blob) for name,blob in outputs.items()},
        "event_or_future_values_generated": False,
    }
    out.mkdir(parents=True, exist_ok=True)
    for name, content in outputs.items():
        lock_file(out/name, content)
    lock_file(out/"manifest.json", serialized(manifest))
    print(f"Locked {len(cases)} independent ICs. Observation SHA-256 {sha(outputs['three_frames.npz'])}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path, default=HERE/"results/locked")
    generate(parser.parse_args().out)
