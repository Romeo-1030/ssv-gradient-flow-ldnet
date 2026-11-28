"""Blind stage: one input archive containing x, times, case IDs and three frames."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from baselines import fit_baselines
from chart import fit_charts, cubic_profile


SETTINGS = {
    "clean": (1, 0.0), "coarse": (4, 0.0),
    "noisy": (1, 0.002), "coarse_noisy": (4, 0.002),
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def chart_scales(chart, t):
    left = chart["T"] - t
    if left <= 0:
        raise ValueError("Finite-time chart expired")
    amplitude = np.sqrt(left / chart["k"])
    return chart["X"] - left * chart["U"], left * amplitude, amplitude


def local_forecast(chart, x, t):
    center, width, amplitude = chart_scales(chart, t)
    return chart["U"] + amplitude * cubic_profile((x - center) / width)


def estimate(source, dest):
    experiments = {}
    with np.load(source, allow_pickle=False) as data:
        if set(data.files) != {"x", "times", "ids", "frames"}:
            raise ValueError("Observation archive should contain only coordinates, IDs and frames")
        x, times, frames = data["x"], data["times"], data["frames"]
        for i, case in enumerate(data["ids"].tolist()):
            result = {}
            clean = frames[i]
            # The same realization at shared nodes in the two noise settings.
            rng = np.random.default_rng(640000 + i)
            noise = rng.normal(size=clean.shape) * np.max(np.abs(clean[0]))
            for name, (stride, strength) in SETTINGS.items():
                obs = (clean + strength * noise)[:, ::stride]
                charts = fit_charts(x[::stride], times, obs)
                result[name] = {"charts": charts}
                if name == "clean" and charts:
                    result[name]["baselines"] = fit_baselines(
                        x, times, obs, {"centers": charts[0]["centers"]})
            experiments[case] = result
    frozen = {"input_sha256": digest(source), "settings": SETTINGS, "cases": experiments}
    payload = json.dumps(frozen, allow_nan=False, separators=(",", ":")).encode("utf-8")
    dest.write_bytes(gzip.compress(payload, mtime=0))
    print(f"Saved {len(experiments)} three-frame fits, SHA-256 {digest(dest)}")


if __name__ == "__main__":
    here = Path(__file__).resolve().parent / "results"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--observations", type=Path, default=here / "three_frames.npz")
    parser.add_argument("--out", type=Path, default=here / "frozen_fits.json.gz")
    args = parser.parse_args()
    estimate(args.observations, args.out)
