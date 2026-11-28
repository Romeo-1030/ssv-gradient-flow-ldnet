"""Freeze learned SSV forecasts for both clean and noisy test observations."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from affine_control import affine_scores, freeze_affine, select_gamma
from train_model import branch_parameters, load_model, make_branches


HERE = Path(__file__).resolve().parent
MODELS = ("joint_signed", "joint_nonnegative", "joint_positive", "time_only")
METHODS = (*MODELS, "gradient", "affine_shared", "affine_local")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def infer_one(model_bank, selection, x, times, frames):
    predictions = {m: [] for m in METHODS}
    for idx, branch in enumerate(make_branches(x, times, frames)):
        slopes = np.asarray(branch["slopes"], dtype=float)
        base = {
            "branch_id": idx, "U": float(branch["U"]), "x0": float(branch["x0"]),
            "t1": float(times[0]), "last_slope": float(slopes[-1]),
        }
        for method in (*MODELS, "gradient"):
            if method == "gradient":
                gamma = 0.0
                T = float(np.median(times - 1/slopes))
                k = float(np.median(np.asarray(branch["thirds"])/(6*slopes**4)))
            else:
                gamma = float(selection[method])
                T, k = branch_parameters(model_bank[gamma], branch, prefix=3)
            T, k = float(T), float(k)
            if not np.isfinite([T,k]).all() or T <= times[-1] or k <= 0:
                raise ValueError(f"Invalid fitted chart for {method}, T={T}, k={k}")
            predictions[method].append({
                **base, "kind": "gradient" if method == "gradient" else "joint",
                "gamma": gamma, "T": T, "X": base["x0"] + T*base["U"], "k": k,
            })
        fit_args = (x, times, frames, branch["centers"], branch["levels"])
        local_gamma = select_gamma(affine_scores(*fit_args), mode="all")
        for method, gamma in (("affine_shared", selection["affine_shared"]), ("affine_local", local_gamma)):
            clock = freeze_affine(*fit_args, gamma)
            predictions[method].append({
                **base, "kind": "affine", "gamma": float(gamma), "T": clock["T"],
                "X": clock["X"], "U": clock["U"], "x0": clock["center"] - times[-1]*clock["U"],
                "k": None, "clock": clock,
            })
    for events in predictions.values():
        # Equal clocks cannot rank the competing flanks; use their late observed compression.
        events.sort(key=lambda e: (float("inf") if e["T"] is None else e["T"], e["last_slope"]))
    return predictions


def infer(source, out):
    model_file, selection_file = out/"models.pt", out/"selection.json"
    model_bank = load_model(model_file)
    selection = json.loads(selection_file.read_text(encoding="utf-8"))
    cases = {}
    with np.load(source, allow_pickle=False) as observed:
        if set(observed.files) != {"x", "times", "ids", "frames"}:
            raise ValueError("Expected observation-only input archive")
        x, times, all_frames = (observed[key] for key in ("x", "times", "frames"))
        if times.shape != (3,) or all_frames.shape[1:] != (3, len(x)):
            raise ValueError("Test data must contain three frames on the shared grid")
        for i, (case, clean) in enumerate(zip(observed["ids"].tolist(), all_frames)):
            rng = np.random.default_rng(640000 + i)
            noise = rng.normal(size=clean.shape) * np.max(np.abs(clean[0]))
            cases[case] = {
                "clean": infer_one(model_bank, selection, x, times, clean),
                "noisy": infer_one(model_bank, selection, x, times, clean + 0.002*noise),
            }
    provenance = {
        "observations_sha256": digest(source), "models_sha256": digest(model_file),
        "selection_sha256": digest(selection_file), "noise_sd_first_frame_peak": 0.002,
        "noise_seed_initial": 640000, "gamma": {m:selection[m] for m in (*MODELS, "affine_shared")},
        "ties": "earliest finite T, then most negative third-frame slope",
    }
    result = {"schema_version": 1, "provenance": provenance, "cases": cases}
    dest = out/"predictions.json"
    dest.write_text(json.dumps(result, separators=(",", ":"), allow_nan=False), encoding="utf-8")
    print(f"Froze {len(cases)} clean/noisy test cases. SHA-256 {digest(dest)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--observations", type=Path, default=HERE.parent/"results"/"three_frames.npz")
    parser.add_argument("--out", type=Path, default=HERE/"results")
    args = parser.parse_args()
    infer(args.observations, args.out)
