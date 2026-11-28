"""Predict from frozen checkpoints and three observed test fields; no scoring."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent
sys.path.insert(0, str(PARENT/"signed_ssv"))
from train_model import T3, TimeHead, branch_parameters, make_branches


ARMS = ("inverse", "velocity", "velocity_bend")
SEEDS = (24071, 24072, 24073)
NOISE_BASE = {"legacy": 640000, "locked": 930000}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read_trained(out):
    bank, gamma, selections, checkpoints = {}, {}, {}, {}
    for arm in ARMS:
        arm_dir = out/arm
        payload = (arm_dir/"selection.json").read_bytes()
        selections[arm] = sha(payload)
        config = json.loads(payload)
        if tuple(config["seed_ids"]) != SEEDS:
            raise ValueError(f"Unexpected ensemble seeds for {arm}")
        gamma[arm] = float(config["gamma"])
        models, digests = [], []
        for filename, expected in zip(config["checkpoint_files"], config["checkpoint_sha256"], strict=True):
            path = (arm_dir/filename).resolve()
            if not path.is_relative_to(arm_dir.resolve()):
                raise ValueError(f"Checkpoint outside arm directory: {path}")
            raw = path.read_bytes()
            if sha(raw) != expected:
                raise ValueError(f"Checkpoint hash mismatch: {path}")
            data = torch.load(io.BytesIO(raw), weights_only=True, map_location="cpu")
            if float(data["gamma"]) != gamma[arm]:
                raise ValueError(f"Checkpoint gamma mismatch: {path}")
            state = data["state"]
            model = TimeHead(gamma[arm], state["mean"], state["std"])
            model.load_state_dict(state)
            models.append(model.eval())
            digests.append(expected)
        if len(models) != len(SEEDS):
            raise ValueError(f"Incomplete ensemble: {arm}")
        bank[arm], checkpoints[arm] = models, digests
    return bank, gamma, selections, checkpoints


def load_observed(path):
    raw = path.read_bytes()
    with np.load(io.BytesIO(raw), allow_pickle=False) as package:
        if set(package.files) != {"x","times","ids","frames"}:
            raise ValueError("Archive must contain only early frame inputs")
        x, times, ids, fields = (package[name] for name in ("x","times","ids","frames"))
    if not np.array_equal(times, [.04,.10,.16]) or not np.array_equal(x,np.linspace(-6.,6.,1025)):
        raise ValueError("Unexpected observed coordinates")
    if ids.ndim != 1 or fields.shape != (len(ids),len(times),len(x)) or not np.isfinite(fields).all():
        raise ValueError("Invalid observed fields")
    if len(ids) != len(set(ids.tolist())):
        raise ValueError("Duplicate test ID")
    return x,times,ids.tolist(),fields,sha(raw)


def make_event(base, time, k, gamma, kind):
    return dict(base, T=float(time), k=float(k), X=float(base["x0"]+time*base["U"]),
                gamma=float(gamma), kind=kind)


def infer_tracks(bank, gamma, x, times, fields):
    methods = ["gradient", *ARMS] + [f"{arm}_s{i}" for arm in ARMS for i in range(len(SEEDS))]
    pred = {method: [] for method in methods}
    for branch_id, branch in enumerate(make_branches(x,times,fields)):
        m = np.asarray(branch["slopes"], dtype=float)
        base = dict(branch_id=branch_id, U=float(branch["U"]), x0=float(branch["x0"]),
                    t1=float(times[0]), last_slope=float(m[-1]))
        grad_T = float(np.median(times-1./m))
        grad_k = float(np.median(np.asarray(branch["thirds"])/(6*m**4)))
        if np.isfinite((grad_T,grad_k)).all() and grad_T>T3 and grad_k>0:
            pred["gradient"].append(make_event(base,grad_T,grad_k,0.,"gradient"))
        for arm in ARMS:
            taus, ks = [], []
            for i, model in enumerate(bank[arm]):
                T, k = branch_parameters(model, branch, prefix=3)
                if not np.isfinite((T,k)).all() or T<=T3 or k<=0:
                    raise ValueError(f"Invalid parameters produced by {arm} seed {i}")
                pred[f"{arm}_s{i}"].append(make_event(base,T,k,gamma[arm],"joint"))
                taus.append(T-T3)
                ks.append(k)
            ensemble_T = T3+np.exp(np.mean(np.log(taus)))
            ensemble_k = np.exp(np.mean(np.log(ks)))
            pred[arm].append(make_event(base,ensemble_T,ensemble_k,gamma[arm],"joint"))
    for candidates in pred.values():
        candidates.sort(key=lambda c: (c["T"],c["last_slope"],c["branch_id"]))
    return pred


def atomic_json(path, value):
    with tempfile.NamedTemporaryFile("w", dir=path.parent, prefix=path.name+".",
                                     suffix=".tmp", delete=False, encoding="utf-8") as stream:
        temp = Path(stream.name)
        try:
            json.dump(value,stream,separators=(",",":"),allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            stream.close()
            temp.unlink(missing_ok=True)
            raise
    os.replace(temp,path)


def freeze(out):
    torch.set_num_threads(1)
    bank, gamma, selections, checkpoints = read_trained(out)
    sources = {"legacy": PARENT/"results/three_frames.npz", "locked": out/"locked/three_frames.npz"}
    cases, observation_hashes = {}, {}
    with torch.inference_mode():
        for split, path in sources.items():
            x,times,ids,fields,observations_sha = load_observed(path)
            observation_hashes[split] = observations_sha
            cases[split] = {}
            for i,(key,clean) in enumerate(zip(ids,fields)):
                rng = np.random.default_rng(NOISE_BASE[split]+i)
                noise = rng.normal(size=clean.shape)*np.max(np.abs(clean[0]))
                cases[split][key] = {
                    "clean": infer_tracks(bank,gamma,x,times,clean),
                    "noisy": infer_tracks(bank,gamma,x,times,clean+.002*noise),
                }
            print(f"Predicted {len(ids)} {split} ICs with 3 frames",flush=True)
    provenance = dict(observations_sha256=observation_hashes,selection_sha256=selections,
                      checkpoint_sha256=checkpoints,seed_ids=SEEDS,gamma=gamma,
                      noise_seed=NOISE_BASE,noise_relative_sd=.002,
                      ensemble="branchwise geometric mean of T-0.16 and k")
    path = out/"predictions.json"
    atomic_json(path, dict(schema_version=1, provenance=provenance, cases=cases))
    print(f"Frozen {path.name} SHA-256 {sha(path.read_bytes())}",flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=HERE/"results")
    freeze(parser.parse_args().out)
