"""Generate three Eulerian snapshots of a whole-line, pre-shock Burgers solution.

Private initial parameters are written to a separate file for scoring. The
estimator is a separate program that only accepts the observation archive.
"""
import argparse
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
TIMES = np.array([0.04, 0.10, 0.16])
SEED = 20261128


def initial(x, params, derivative=0):
    x = np.asarray(x)
    y = np.zeros_like(x, dtype=float)
    for amp, center, width in params:
        v = (x - center) / width
        gaussian = amp * np.exp(-0.5 * v**2)
        if derivative == 0:
            y += gaussian
        elif derivative == 1:
            y -= gaussian * v / width
        elif derivative == 2:
            y += gaussian * (v**2 - 1) / width**2
        elif derivative == 3:
            y += gaussian * (3 * v - v**3) / width**3
        else:
            raise ValueError("Only derivatives 0 through 3 are implemented")
    return y


def field(x, t, params):
    """Unique pre-shock branch by bisection; callers must use pre-shock times."""
    x = np.asarray(x, dtype=float)
    left = x - t * sum(p[0] for p in params)
    right = x.copy()
    for _ in range(52):
        mid = (left + right) * 0.5
        before = mid + t * initial(mid, params) < x
        left = np.where(before, mid, left)
        right = np.where(before, right, mid)
    return initial(0.5 * (left + right), params)


def sample_cases():
    rng = np.random.default_rng(SEED)
    cases = {}
    for j in range(64):
        mid = rng.uniform(-0.45, 0.45)
        if j < 48:
            gap = rng.uniform(0.45, 4.2)
            widths = rng.uniform(0.45, 0.75, size=2)
            amps = rng.uniform(0.75, 1.25, size=2)
            key = f"random{j:02d}"
        else:
            gap = rng.uniform(3.5, 4.2)
            widths = rng.uniform(0.48, 0.68, size=2)
            rate = rng.uniform(1.55, 1.82)
            delta = rng.uniform(-0.002, 0.002)
            amps = rate * widths * np.array([1.0, 1.0 + delta])
            key = f"rival{j-48:02d}"
        centers = mid + np.array([-0.5, 0.5]) * gap
        cases[key] = np.column_stack((amps, centers, widths)).tolist()
    return cases


def generate(out):
    out.mkdir(parents=True, exist_ok=True)
    cases = sample_cases()
    release = json.loads((HERE / "release_test_ic.json").read_text(encoding="utf-8"))
    cases.update(release["cases"])
    x = np.linspace(-6.0, 6.0, 1025)
    frames = []
    for params in cases.values():
        # A uniform a-priori compression bound from the design, independent of
        # which flank will break first. No case-specific event time is needed.
        if TIMES[-1] * np.exp(-0.5) * sum(a / w for a, _, w in params) >= 1:
            raise ValueError("Observation schedule outside guaranteed smooth regime")
        frames.append([field(x, t, params) for t in TIMES])
    np.savez_compressed(out / "three_frames.npz", x=x, times=TIMES,
                        ids=np.array(list(cases)), frames=np.array(frames))
    (out / "private_initials.json").write_text(json.dumps(cases, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE / "results")
    generate(parser.parse_args().out)
