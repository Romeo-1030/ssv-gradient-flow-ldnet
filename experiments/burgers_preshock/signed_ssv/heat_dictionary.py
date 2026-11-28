"""Signed dictionary ablation for the camera-ready GLOBAL heat coordinate.

Physical origin and time origin are both zero. s(t)=1+gamma*t, L=s**0.5,
A=1/L. A measured-template forecast uses L(t)/L(t_ref). A negative rate
expires at -1/gamma. This is a global-coordinate singularity; no shock
location or physical first-event time is inferred by this baseline.
"""
import argparse
import base64
import csv
import hashlib
import json
from pathlib import Path
import sys
import zlib

import numpy as np

from affine_control import CANDIDATES


HERE = Path(__file__).resolve().parent
RESULTS = HERE/"results"
ORIGINAL = HERE.parent/"results"


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write(path, value):
    path.write_text(json.dumps(value, allow_nan=False, separators=(",", ":")), encoding="utf-8")


def _observations(path):
    with np.load(path, allow_pickle=False) as d:
        if set(d.files) != {"x","times","ids","frames"}:
            raise ValueError("Expected a three-frame-only archive")
        x, t, ids, frames = d["x"], d["times"], d["ids"].tolist(), d["frames"]
    if t.shape != (3,) or frames.shape != (len(ids), 3, len(x)) or not np.all(np.diff(t)>0):
        raise ValueError("Expected three ordered sampled frames per IC")
    return x, t, ids, frames


def heat_prediction(x, template, t_ref, gamma, x_query, t):
    ref, now = 1.+gamma*t_ref, 1.+gamma*t
    if ref <= 0 or now <= 0:
        return None
    r = np.sqrt(now/ref)
    return np.interp(x_query/r, x, template, left=0., right=0.)/r


def calibrate(observed, dest):
    """Use only the validation-IC third-frame ranking and freeze shared rates."""
    x, t, ids, frames = _observations(observed)
    energy = float(np.sum(frames[:,2]**2))
    losses = {}
    for gamma in CANDIDATES:
        if 1.+gamma*t[2] <= 0:
            losses[gamma] = None
            continue
        errors = [heat_prediction(x, f[1], t[1], gamma, x, t[2])-f[2] for f in frames]
        losses[gamma] = float(np.sqrt(np.sum(np.square(errors))/energy))
    def best(pool):
        return min((losses[g],abs(g),g) for g in pool if losses[g] is not None)[2]
    selected = {
        "positive": best(g for g in CANDIDATES if g>0),
        "nonnegative": best(g for g in CANDIDATES if g>=0),
        "signed": best(CANDIDATES), "published": 4., "stationary": 0.,
    }
    selection = dict(validation_count=len(ids), validation_sha256=_sha(observed),
        rank_by="Pooled full-field relative L2 over validation ICs; frame 2 predicts frame 3",
        candidates=CANDIDATES, pooled_third_score=losses, selected_gamma=selected,
        observation_times=t.tolist(), clock="1+gamma*t (physical origin t=0)",
        scales="width=sqrt(s); amplitude=1/sqrt(s); both applied relative to the template time")
    _write(dest, selection)
    return selection


def _pack(a):
    return base64.b64encode(zlib.compress(np.asarray(a,dtype="<f8").tobytes())).decode("ascii")


def _unpack(s):
    return np.frombuffer(zlib.decompress(base64.b64decode(s)), dtype="<f8")


def freeze(observed, selected, dest):
    """Store the actual usable test templates and rates before reading any oracle."""
    x, t, ids, frames = _observations(observed)
    selection = json.loads(selected.read_text(encoding="utf-8"))
    if not np.array_equal(t, selection["observation_times"]):
        raise ValueError("Training and test schedules differ")
    cases = {}
    for i, (name, f) in enumerate(zip(ids, frames)):
        noise = np.random.default_rng(640000+i).normal(size=f.shape)*np.max(np.abs(f[0]))
        cases[name] = {"clean":_pack(f[2]), "noisy":_pack(f[2]+.002*noise[2])}
    _write(dest,dict(selection_sha256=_sha(selected), observations_sha256=_sha(observed),
        gamma=selection["selected_gamma"], t_ref=float(t[2]), x=x.tolist(), cases=cases,
        template_encoding="base64(zlib(little-endian float64))"))


def score(frozen_path, oracle_dir, out):
    """Read future truth only after the complete frozen predictor was serialized."""
    frozen_sha = _sha(frozen_path)
    d = json.loads(frozen_path.read_text(encoding="utf-8"))
    sys.path.insert(0, str(HERE.parent))
    from observations import field

    with (oracle_dir/"oracle_branches.csv").open(encoding="utf-8") as f:
        events = {r["case"]:r for r in csv.DictReader(f) if r["rank"]=="1"}
    initials = json.loads((oracle_dir/"private_initials.json").read_text(encoding="utf-8"))
    x = np.array(d["x"])
    offsets = np.linspace(-.16,.16,241)
    rows = []
    for name, settings in d["cases"].items():
        event = events[name]
        T, U, foot = (float(event[k]) for k in ("T","U","foot"))
        for frac in (.85,.95):
            t = frac*T
            query = foot + t*U + offsets
            truth = field(query,t,initials[name])
            den = np.linalg.norm(truth-U)
            for setting, encoded in settings.items():
                template = _unpack(encoded)
                for method, gamma in d["gamma"].items():
                    clock_zero = -1/gamma if gamma < 0 else None
                    pred = heat_prediction(x,template,d["t_ref"],gamma,query,t)
                    err = None if pred is None else float(np.linalg.norm(pred-truth)/den)
                    rows.append(dict(case=name,group=name.rstrip("0123456789"),setting=setting,
                        fraction=frac,t=t,method=method,gamma=gamma,global_clock_zero=clock_zero,
                        available=err is not None,local_relative_l2=err))
    with (out/"heat_cases.csv").open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    aggregates=[]
    for group in ("all","random","rival","release"):
        for setting in ("clean","noisy"):
            for method,gamma in d["gamma"].items():
                for frac in (.85,.95):
                    matches=[r for r in rows if (group=="all" or r["group"]==group)
                             and (r["setting"],r["method"],r["fraction"])==(setting,method,frac)]
                    values=[r["local_relative_l2"] for r in matches if r["available"]]
                    aggregates.append(dict(group=group,setting=setting,method=method,gamma=gamma,
                        fraction=frac,n=len(matches),available=len(values),
                        expired=len(matches)-len(values),
                        median_conditional=float(np.median(values)) if values else None))
    if _sha(frozen_path) != frozen_sha:
        raise ValueError("Frozen predictor was modified while scoring")
    _write(out/"heat_metrics.json",dict(frozen_sha256=frozen_sha,
        metric="L2(prediction-truth)/L2(truth-U*) on physical |x-foot-tU*|<=0.16; expired excluded from conditional medians",
        aggregates=aggregates))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase",choices=("calibrate","freeze","score","all"),default="all")
    parser.add_argument("--validation",type=Path,default=RESULTS/"valid.npz")
    parser.add_argument("--test",type=Path,default=ORIGINAL/"three_frames.npz")
    parser.add_argument("--oracle-dir",type=Path,default=ORIGINAL)
    parser.add_argument("--out",type=Path,default=RESULTS)
    a=parser.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    selected,fitted=a.out/"heat_selection.json",a.out/"heat_frozen.json"
    if a.phase in ("calibrate","all"):
        print("Selected",calibrate(a.validation,selected)["selected_gamma"])
    if a.phase in ("freeze","all"):
        freeze(a.test,selected,fitted)
        print("Frozen",_sha(fitted))
    if a.phase in ("score","all"):
        score(fitted,a.oracle_dir,a.out)


if __name__=="__main__":
    main()
