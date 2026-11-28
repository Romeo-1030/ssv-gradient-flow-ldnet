"""Prepare early-only calibration records and reuse the locked test inputs."""
import argparse
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
DUAL = HERE.parent / "ldnet_dual"
sys.path.insert(0, str(DUAL))
from data import (FORMAL, NOISE_SEED, SOURCES, T3, atomic_json, branch_parameters,
                  estimate_charts, file_hash, load_observed, make_branches, read_bend)

EXPECTED = {"train": 96, "valid": 32, "test": 176}


def two_frame_charts(nets, x, times, frames):
    """Determine *all* tracks, including their centers and speeds, from two frames."""
    if len(times) != 2 or len(frames) != 2:
        raise ValueError("Two observed times and fields required")
    tracks = []
    for branch_id, branch in enumerate(make_branches(x, times, frames)):
        pairs = np.asarray([branch_parameters(net, branch, prefix=2) for net in nets])
        if not (np.isfinite(pairs).all() and (pairs[:, 0] > T3).all() and (pairs[:, 1] > 0).all()):
            raise ValueError("Invalid output from frozen SSV")
        # The trained head parameterizes T relative to 0.16 for either prefix.
        time = T3 + np.exp(np.log(pairs[:, 0] - T3).mean())
        k = np.exp(np.log(pairs[:, 1]).mean())
        tracks.append((time, branch["slopes"][-1], branch_id, branch["x0"], branch["U"], k))
    tracks.sort(key=lambda track: track[:3])
    result = np.tile(np.array([0., 0., 0., 1., 1.], dtype=np.float32), (2, 1))
    for j, (time, _, _, foot, velocity, k) in enumerate(tracks[:2]):
        result[j] = [1., foot, velocity, time, k]
    return result


def prepare_calibration(out, split, nets, expected_hash):
    x, times, ids, fields, source_hash = load_observed(SOURCES[split])
    if source_hash != expected_hash or len(ids) != EXPECTED[split]:
        raise ValueError(f"Unexpected calibration inputs: {split}")
    prefix = np.tile(np.array([2, 3, 2, 3], dtype=np.int64), len(ids))
    settings = np.tile(["clean", "clean", "noisy", "noisy"], len(ids))
    n = len(prefix)
    inputs = np.empty((n, 3, len(x)), np.float32)
    charts = np.empty((n, 2, 5), np.float32)
    for i, clean in enumerate(fields):
        rng = np.random.default_rng(NOISE_SEED[split] + i)
        noisy = clean + (.002 * np.max(np.abs(clean[0]))) * rng.standard_normal(clean.shape)
        for j, condition in enumerate((clean, noisy)):
            row = 4*i + 2*j
            inputs[row] = condition[[0, 1, 1]]
            inputs[row+1] = condition
            charts[row] = two_frame_charts(nets, x, times[:2], condition[:2])
            charts[row+1] = estimate_charts(nets, x, times, condition)
    input_times = np.tile(times.astype(np.float32), (n, 1))
    input_times[prefix == 2, -1] = times[1]
    arrays = dict(frames=inputs, times=input_times, charts=charts, ids=np.repeat(ids, 4),
                  settings=settings, prefix=prefix, targets=np.repeat(fields.astype(np.float32), 4, axis=0))
    path = out / f"calib_{split}.npz"
    pending = path.with_suffix(".tmp")
    with pending.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    pending.replace(path)
    counts = charts[:, :, 0].sum(axis=1).astype(int)
    diagnostics = {f"{p}_{s}":np.bincount(counts[(prefix==p) & (settings==s)], minlength=3).tolist()
                   for p in (2, 3) for s in ("clean", "noisy")}
    return set(ids), dict(source_sha256=source_hash, archive_sha256=file_hash(path), distinct_ics=len(ids),
                          rows=n, candidate_counts=diagnostics)


def copy_test(out, previous, locked_sha):
    source = DUAL / "results/test.npz"
    entry = previous["splits"]["test"]
    if (previous["test_targets"] or entry["source_sha256"] != locked_sha or
            file_hash(source) != entry["archive_sha256"]):
        raise ValueError("Test source differs from locked input manifest")
    with np.load(source, allow_pickle=False) as z:
        if set(z.files) != {"frames", "charts", "ids", "settings"}:
            raise ValueError("Unexpected fields in test observations")
        ids, settings = z["ids"].tolist(), z["settings"].tolist()
        cases = set(ids)
        if (len(ids) != 352 or len(cases) != EXPECTED["test"] or
                set(zip(ids, settings, strict=True)) != {(c,s) for c in cases for s in ("clean", "noisy")}):
            raise ValueError("Unexpected test case/condition inventory")
        frames, charts = z["frames"], z["charts"]
        if (frames.shape != (352,3,1025) or charts.shape != (352,2,5) or
                not np.isfinite(frames).all() or not np.isfinite(charts).all()):
            raise ValueError("Unexpected test observation arrays")
    dest = out / "test.npz"
    if dest.resolve() != source.resolve():
        stage = dest.with_suffix(".tmp")
        shutil.copyfile(source, stage)
        if file_hash(stage) != entry["archive_sha256"]:
            raise ValueError("Could not preserve identical test bytes")
        stage.replace(dest)
    return cases, dict(**entry, rows=len(ids))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE / "results")
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    nets, weights = read_bend()
    previous = json.loads((DUAL / "results/data_manifest.json").read_bytes())
    locked = json.loads((FORMAL / "results/locked/manifest.json").read_bytes())
    if previous["frozen_bend"] != weights or previous["noise_seeds"] != NOISE_SEED:
        raise ValueError("Mismatch in frozen SSV weights or observation noise")
    manifest = dict(schema=1, input_times=[.04, .10, .16], target_times=[.04,.10,.16],
                    prefixes=[2,3], noise_seeds=NOISE_SEED, noise_sd=.002,
                    chart_columns=previous["chart_columns"], frozen_bend=weights, splits={},
                    test_targets=False, prior_input_manifest_sha256=file_hash(DUAL / "results/data_manifest.json"))
    seen = set()
    with torch.inference_mode():
        for split in ("train", "valid", "test"):
            if split == "test":
                ids, record = copy_test(out, previous, locked["locked_sha256"]["three_frames.npz"])
            else:
                sha = locked["prior_archive_checks"]["calibration_" + split]["sha256"]
                ids, record = prepare_calibration(out, split, nets, sha)
            if ids & seen:
                raise ValueError("Duplicate ID across partitions")
            seen.update(ids)
            manifest["splits"][split] = record
            print(f"{split}: {len(ids)} ICs, {record['rows']} rows, {record['archive_sha256']}", flush=True)
    atomic_json(out / "data_manifest.json", manifest)


if __name__ == "__main__":
    main()
