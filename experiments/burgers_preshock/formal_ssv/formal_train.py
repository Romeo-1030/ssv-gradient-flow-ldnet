"""Matched, observation-only training for the pre-shock SSV loss ablation."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
PILOT = HERE.parent / "signed_ssv"
sys.path.insert(0, str(PILOT))
from train_model import CANDIDATES, Q, RADIUS, T1, T3, TimeHead, load_observations, make_branches
from chart import cubic_profile
from bend import bend_targets

SEEDS = (24071, 24072, 24073)
ARMS = ("inverse", "velocity", "velocity_bend")
STEPS = 700
BEND_WEIGHT = .10


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def prepare_split(source, out, split):
    x, ts, ids, fields = load_observations(source)
    rows, groups, reasons, missing = [], [], Counter(), []
    for i, (name, clean) in enumerate(zip(ids, fields)):
        noise_rng = np.random.default_rng((730000 if split == "train" else 830000)+i)
        sigma = .002 * np.max(np.abs(clean[0]))
        noisy = clean + sigma*noise_rng.standard_normal(clean.shape)
        for setting, (inp, sd) in enumerate(((clean, 0.), (noisy, sigma))):
            for prefix in ((2, 3) if split == "train" else (2,)):
                tracks = make_branches(x, ts[:prefix], inp[:prefix])
                if not tracks:
                    missing.append([name, setting, prefix])
                for b in tracks:
                    w, bend = [], []
                    for t, u in zip(ts, clean):
                        xc = b["x0"]+b["U"]*t
                        w.append(np.interp(xc+Q, x, u)-b["U"])
                        if split == "train":
                            k, valid, diag = bend_targets(x, u, xc, b["U"], sd)
                            reasons[(name.split("_")[0], setting, diag["reason"])] += 1
                            bend.append(k if valid else 0.)
                    rows.append((b["features"][prefix], w, bend, 1./len(tracks)))
                    groups.append(2*i+setting)
    f,w,k,weight = map(np.asarray, zip(*rows))
    # Each IC, clean/noisy version and prefix gets the same total influence
    # if detected. If a prefix has no usable window it contributes no gradient.
    groups = np.array(groups)
    dest = out/(split+"_cache.npz")
    with dest.with_suffix(".tmp").open("wb") as file:
        np.savez_compressed(file, features=f, w=w, bend=k, weights=weight/weight.sum(),
                            group=groups, times=ts, num_ic=len(ids), ids=np.array(ids))
    dest.with_suffix(".tmp").replace(dest)
    return dict(source_sha256=sha(source), cache_sha256=sha(dest), ic=len(ids), rows=len(f),
                missing=missing, bend_counts={str(key): val for key,val in sorted(reasons.items())})


def prepare(out):
    out.mkdir(parents=True, exist_ok=True)
    audit = {s:prepare_split(PILOT/"results"/(s+".npz"), out, s) for s in ("train","valid")}
    assert not (set(read_cache(out,"train")["ids"]) & set(read_cache(out,"valid")["ids"]))
    save_json(out/"calibration_audit.json", audit)
    print("Prepared shared training and validation inputs", {k:v["rows"] for k,v in audit.items()}, flush=True)


def read_cache(out, split):
    with np.load(out/(split+"_cache.npz"), allow_pickle=False) as f:
        return {k:f[k] for k in f.files}


class PositiveRoot(torch.autograd.Function):
    """Positive v solving b v + c v^3 = q, with implicit derivatives."""
    @staticmethod
    def forward(ctx, b, c, q):
        scale = torch.sqrt(b/c)
        z = q / (b*scale)
        v = (2/np.sqrt(3))*scale*torch.sinh(torch.asinh((1.5*np.sqrt(3))*z)/3)
        ctx.save_for_backward(v, b, c)
        return v

    @staticmethod
    def backward(ctx, grad_output):
        v,b,c = ctx.saved_tensors
        coeff = -grad_output*v/(b + 3*c*v.square())
        return coeff.sum(-1,keepdim=True), (coeff*v.square()).sum(-1,keepdim=True), None


def huber(z):
    return 2*(torch.sqrt(1+z.square())-1)


def val_score(model, data):
    with torch.no_grad():
        T,k = (v.numpy() for v in model(torch.from_numpy(data["features"])))
    t = data["times"][-1]
    s = 1+model.gamma*(t-T1)
    tau = T-t
    amp = np.sqrt(tau/(k*s))
    width = amp*tau*s
    predicted = amp[:,None]*cubic_profile(Q[None,:]/width[:,None])
    residual = data["w"][:,-1]
    err = np.linalg.norm(predicted-residual,axis=1)/np.maximum(
        np.linalg.norm(residual,axis=1), np.sqrt(len(Q))*1e-6)
    n = 2*int(data["num_ic"])
    count = np.bincount(data["group"], minlength=n)
    loss = np.bincount(data["group"], weights=err,minlength=n)
    # Unit error is the zero local perturbation prediction when no branch is detected.
    loss = np.divide(loss, count, out=np.ones(n), where=count>0)
    return float(loss.mean()), loss.tolist()


def train(out, arm):
    torch.set_num_threads(1)
    data, validation = (read_cache(out,k) for k in ("train","valid"))
    audit = json.loads((out/"calibration_audit.json").read_text(encoding="utf-8"))
    dest = out/arm
    dest.mkdir(exist_ok=True)
    fingerprint = {"arm":arm, "train_sha256":sha(out/"train_cache.npz"),
                   "valid_sha256":sha(out/"valid_cache.npz"), "steps":STEPS,
                   "source_sha256":{str(path.name):sha(path) for path in (
                        Path(__file__), HERE/"bend.py", PILOT/"train_model.py",
                        PILOT/"affine_control.py", HERE.parent/"chart.py", HERE/"PROTOCOL.md")}}
    for split in ("train","valid"):
        if audit[split]["cache_sha256"] != fingerprint[split+"_sha256"]:
            raise RuntimeError("Changed calibration archive")
    f = torch.from_numpy(data["features"])
    w = torch.from_numpy(data["w"])
    q = torch.tensor(Q)
    ts = torch.tensor(data["times"])
    weights = torch.from_numpy(data["weights"])
    mean, std = data["features"].mean(0), np.maximum(data["features"].std(0),1e-4)
    positive_q = q[len(Q)//2+1:]
    neg = w[:,:,:len(Q)//2].flip((-1,))
    pos = w[:,:,len(Q)//2+1:]
    # Exact odd/even decomposition of squared physical velocity error.
    odd_target = (neg-pos)/2
    even_energy = .5*(neg+pos).square().sum(-1) + w[:,:,len(Q)//2].square()
    energy = w.square().sum(-1).clamp_min(len(Q)*1e-12)
    w3 = w.pow(3)
    k_target = torch.tensor(data["bend"])
    mask = k_target>0
    log_target = k_target.clamp_min(1e-15).log()
    bend_weights = weights[:,None]*mask
    bend_weights /= bend_weights.sum().clamp_min(1e-15)
    all_scores = {g:[] for g in CANDIDATES}
    def filename(j, i):
        return f"seed{j}_gamma{i:02d}.pt"
    for j, seed in enumerate(SEEDS):
        for i,gamma in enumerate(CANDIDATES):
            path = dest/filename(j,i)
            if path.exists():
                old = torch.load(path, map_location="cpu",weights_only=True)
                if (old["fingerprint"],old["seed"],old["gamma"]) != (fingerprint,seed,gamma):
                    raise ValueError(f"Existing checkpoint differs from run design: {path}")
                all_scores[gamma].append(old["valid_score"])
                continue
            tic = time.perf_counter()
            torch.manual_seed(seed)
            model = TimeHead(gamma,mean,std)
            opt = torch.optim.Adam(model.parameters(),lr=.014)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt,STEPS,eta_min=.0006)
            s = (1+gamma*(ts-T1))[None,:,None]
            history = []
            for step in range(STEPS):
                T,k = model(f)
                b = (T[:,None,None]-ts[None,:,None])*s
                c = k[:,None,None]*s.square()
                if arm == "inverse":
                    local = huber((-b*w-c*w3-q)/RADIUS).mean((1,2))
                else:
                    v = PositiveRoot.apply(b,c,positive_q)
                    err_energy = 2*(v-odd_target).square().sum(-1) + even_energy
                    local = (err_energy/energy).mean(1)
                loss = (local*weights).sum()
                if arm == "velocity_bend":
                    bend_loss = (huber(c.squeeze(-1).log()-log_target)*bend_weights).sum()
                    loss = loss + BEND_WEIGHT*bend_loss
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),3.)
                opt.step()
                sched.step()
                if step in (0,STEPS//2,STEPS-1):
                    history.append(float(loss.detach()))
            score, score_ics = val_score(model,validation)
            if not np.isfinite([score,*history]).all():
                raise ValueError(f"Nonfinite result: {arm}, {gamma}, {seed}")
            obj = dict(gamma=gamma, seed=seed, state=model.state_dict(), fingerprint=fingerprint,
                       valid_score=score, valid_errors=score_ics, history=history)
            tmp = path.with_suffix(".tmp")
            torch.save(obj,tmp)
            tmp.replace(path)
            all_scores[gamma].append(score)
            print(f"{arm} seed {j+1}/3 candidate {i+1}/15: gamma={gamma:g} "
                  f"validation={score:.6g}, elapsed={time.perf_counter()-tic:.1f}s",flush=True)
    winner = min(CANDIDATES,key=lambda g:(np.mean(all_scores[g]),abs(g)))
    ckpts = [filename(j,CANDIDATES.index(winner)) for j in range(len(SEEDS))]
    save_json(dest/"selection.json",dict(gamma=winner, seed_ids=SEEDS, candidates=CANDIDATES,
              checkpoint_files=ckpts, checkpoint_sha256=[sha(dest/p) for p in ckpts],
              valid_by_seed=all_scores, fingerprint=fingerprint, bend_weight=BEND_WEIGHT if arm=="velocity_bend" else 0.))
    print(f"{arm} complete. Selected gamma {winner:g}.",flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("prepare","train"), required=True)
    parser.add_argument("--arm",choices=ARMS)
    parser.add_argument("--out",type=Path,default=HERE/"results")
    args = parser.parse_args()
    if args.phase=="prepare":
        prepare(args.out)
    elif args.arm:
        train(args.out,args.arm)
    else:
        parser.error("Specify an arm for training")
