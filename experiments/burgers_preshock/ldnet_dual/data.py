"""Prepare paired three-frame inputs and pre-shock LDNet training fields.

Future calibration targets follow the characteristics of the piecewise-linear
interpolant of the observed clean third frame. All splits use identical absolute
observation times. The test archive contains only model inputs and case IDs.
"""
import argparse
import hashlib
import io
import json
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
BURGERS = HERE.parent
FORMAL = BURGERS / "formal_ssv"
sys.path.insert(0, str(FORMAL))
from freeze import SEEDS, T3, TimeHead, atomic_json, branch_parameters, load_observed, make_branches


SOURCES = {
    "train": BURGERS / "signed_ssv/results/train.npz",
    "valid": BURGERS / "signed_ssv/results/valid.npz",
    "test": FORMAL / "results/locked/three_frames.npz",
}
NOISE_SEED = {"train": 730000, "valid": 830000, "test": 930000}
TIMES = np.geomspace(.18, 13.5, 90).astype(np.float32)
MIN_JACOBIAN = .007


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_bend():
    directory = FORMAL / "results/velocity_bend"
    selector = (directory / "selection.json").read_bytes()
    config = json.loads(selector)
    if config["gamma"] != 0 or tuple(config["seed_ids"]) != SEEDS:
        raise ValueError("The dual-chart decoder expects the selected gamma=0 ensemble.")
    nets = []
    for seed, filename, expected in zip(SEEDS, config["checkpoint_files"],
                                        config["checkpoint_sha256"], strict=True):
        raw = (directory / filename).read_bytes()
        if digest(raw) != expected:
            raise ValueError(f"Frozen checkpoint hash mismatch: {filename}")
        saved = torch.load(io.BytesIO(raw), weights_only=True, map_location="cpu")
        if saved["gamma"] != 0 or saved["seed"] != seed:
            raise ValueError(f"Unexpected frozen head: {filename}")
        state = saved["state"]
        net = TimeHead(0., state["mean"], state["std"])
        net.load_state_dict(state)
        nets.append(net.eval().requires_grad_(False))
    return nets, dict(selection_sha256=digest(selector), seeds=list(SEEDS), gamma=0.,
                      checkpoint_sha256=dict(zip(config["checkpoint_files"],
                                                 config["checkpoint_sha256"], strict=True)))


def estimate_charts(nets, x, times, inputs):
    tracks = []
    for branch_id, branch in enumerate(make_branches(x, times, inputs)):
        times_hat, coefficients = np.array([branch_parameters(net, branch, prefix=3)
                                            for net in nets]).T
        if not (np.all(times_hat > T3) and np.all(coefficients > 0)
                and np.isfinite(times_hat).all() and np.isfinite(coefficients).all()):
            raise ValueError("Frozen estimator returned an invalid branch.")
        time = T3 + np.exp(np.mean(np.log(times_hat-T3)))
        k = np.exp(np.mean(np.log(coefficients)))
        tracks.append((time, branch["slopes"][-1], branch_id, branch["x0"], branch["U"], k))
    # The same ordering and ensemble as the frozen formal experiment.
    tracks.sort(key=lambda b: b[:3])
    charts = np.tile(np.array([0., 0., 0., 1., 1.], dtype=np.float32), (2, 1))
    for j, (time, _, _, foot, velocity, k) in enumerate(tracks[:2]):
        charts[j] = [1., foot, velocity, time, k]
    return charts


def targets(x, third):
    slopes = np.diff(third) / np.diff(x)
    allowed = 1. + (TIMES.astype(np.float64)-T3) * slopes.min() > MIN_JACOBIAN
    if not np.any(allowed):
        raise ValueError("No valid forecast time on the fixed training schedule.")
    future = np.zeros((len(TIMES), len(x)), dtype=np.float32)
    for j in np.flatnonzero(allowed):
        advected = x + (float(TIMES[j])-T3) * third
        future[j] = np.interp(x, advected, third)
    return future, allowed


def prepare(split, out, nets, expected_hash):
    x, obs_times, ids, fields, source_hash = load_observed(SOURCES[split])
    if source_hash != expected_hash:
        raise ValueError(f"Observation archive changed for {split}.")
    n = 2 * len(ids)
    frames = np.empty((n, 3, len(x)), dtype=np.float32)
    charts = np.empty((n, 2, 5), dtype=np.float32)
    arrays = dict(frames=frames, charts=charts, ids=np.repeat(ids, 2),
                  settings=np.tile(["clean", "noisy"], len(ids)))
    if split != "test":
        arrays.update(times=TIMES, clean_third=np.repeat(fields[:, -1].astype(np.float32), 2, axis=0),
                      eligible=np.empty((n, len(TIMES)), dtype=bool),
                      future=np.empty((n, len(TIMES), len(x)), dtype=np.float32))
    for i, clean in enumerate(fields):
        rng = np.random.default_rng(NOISE_SEED[split]+i)
        peak = np.max(np.abs(clean[0]))
        # Preserve the original ordering of floating-point products in each split.
        if split == "test":
            noisy = clean + .002 * (rng.normal(size=clean.shape)*peak)
        else:
            noisy = clean + (.002*peak) * rng.standard_normal(clean.shape)
        for j, inputs in enumerate((clean, noisy), start=2*i):
            charts[j] = estimate_charts(nets, x, obs_times, inputs)
            frames[j] = inputs
        if split != "test":
            future, allowed = targets(x, clean[-1])
            arrays["eligible"][2*i:2*i+2] = allowed
            arrays["future"][2*i:2*i+2] = future
    path = out / f"{split}.npz"
    pending = path.with_suffix(".tmp")
    with pending.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    pending.replace(path)
    counts = charts[:, :, 0].sum(1).astype(int)
    audit = dict(source_sha256=source_hash, archive_sha256=file_hash(path), distinct_ics=len(ids),
                 candidate_counts={setting:np.bincount(counts[j::2], minlength=3).tolist()
                                   for j,setting in enumerate(("clean", "noisy"))})
    if split != "test":
        num_times = arrays["eligible"][::2].sum(1)
        audit["eligible_times_per_ic"] = [int(num_times.min()), float(np.median(num_times)),
                                           int(num_times.max())]
    print(f"{split}: {len(ids)} initial fields, {n} rows, {audit['candidate_counts']}", flush=True)
    return audit, set(ids)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE / "results")
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    nets, frozen = read_bend()
    lock = json.loads((FORMAL / "results/locked/manifest.json").read_bytes())
    hashes = {s:lock["prior_archive_checks"]["calibration_"+s]["sha256"] for s in ("train","valid")}
    hashes["test"] = lock["locked_sha256"]["three_frames.npz"]
    manifest = dict(schema=1, frozen_bend=frozen, noise_seeds=NOISE_SEED, noise_sd=.002,
                    chart_columns=["valid","x0","U","T","k"], chart_order="frozen estimated T, slope, id",
                    last_observation=T3, grid=[-6.,6.,1025], target_times=TIMES.tolist(),
                    min_piecewise_linear_characteristic_jacobian=MIN_JACOBIAN,
                    target_extension="nearest observed boundary value outside mapped grid",
                    test_targets=False, splits={})
    seen = set()
    with torch.inference_mode():
        for split in SOURCES:
            manifest["splits"][split], ids = prepare(split, out, nets, hashes[split])
            if ids & seen:
                raise ValueError(f"Overlapping IDs for {split}")
            seen.update(ids)
    atomic_json(out / "data_manifest.json", manifest)


if __name__ == "__main__":
    main()
