"""Self-supervised SSV dictionary training, with a separate time/shape head per candidate.

Only two disjoint early observation archives are opened. Fixed-budget training
fits measured local inverse profiles. Validation forecasts frame three from
two frames, without detecting candidates or building features on frame three.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from chart import cubic_profile, observed_tracks
from affine_control import CANDIDATES, affine_scores, select_gamma

T1, T3 = .04, .16
RADIUS = .16
Q = np.linspace(-RADIUS, RADIUS, 49)
RADII = np.array([.035, .08, .16, .26])
STEPS = 700
SEED = 24071


def make_branches(x, times, frames):
    records = []
    for track in observed_tracks(x, times, frames):
        centers, levels, slopes, thirds = np.asarray(track).T
        # Secants and local shape measured on raw velocities are the only
        # spatial inputs to the learned head. No inverse-slope time or cubic
        # coefficient is furnished as a label, skip connection, or feature.
        snapshots = []
        for u, xc in zip(frames, centers):
            right = np.interp(xc + RADII, x, u)
            left = np.interp(xc - RADII, x, u)
            secants = np.maximum((left - right)/(2*RADII), 1e-6)
            snapshots.append(np.r_[np.log(secants[0]), np.log(secants[1:]/secants[0]),
                                   np.log(max(np.ptp(u), 1e-6))])
        features = {}
        for prefix in range(2, len(times)+1):
            v = np.stack(snapshots[:prefix])
            features[prefix] = np.r_[v[0], v.mean(axis=0), times[prefix-1]]
        U = float(np.median(levels))
        records.append(dict(centers=centers, levels=levels, slopes=slopes, thirds=thirds,
                            features=features, U=U, x0=float(np.median(centers - times*U))))
    return records


class TimeHead(nn.Module):
    def __init__(self, gamma, mean, std):
        super().__init__()
        self.gamma = float(gamma)
        self.register_buffer("mean", torch.as_tensor(mean, dtype=torch.float64))
        self.register_buffer("std", torch.as_tensor(std, dtype=torch.float64))
        self.direct = nn.Linear(len(mean), 2)
        self.hidden = nn.Sequential(nn.Linear(len(mean), 16), nn.Tanh(), nn.Linear(16, 2))
        nn.init.zeros_(self.direct.weight)
        nn.init.zeros_(self.direct.bias)
        nn.init.zeros_(self.hidden[-1].weight)
        nn.init.zeros_(self.hidden[-1].bias)
        self.double()

    def forward(self, features):
        # Saturate extreme out-of-distribution *features* at six training SDs.
        v = ((features-self.mean)/self.std).clamp(-6., 6.)
        log_params = (self.direct(v)+self.hidden(v)).clamp(-20., 24.)
        remaining, k = torch.exp(log_params).unbind(-1)
        if self.gamma < 0.:
            # The extra regular factor must stay positive up to the learned
            # physical event. Smoothly parameterize T inside that open interval.
            bound = T1 - 1/self.gamma - T3
            remaining = bound * (remaining/(bound+remaining))
        return T3+remaining, k


def branch_parameters(model, branch, prefix=3):
    with torch.no_grad():
        inputs = torch.as_tensor(branch["features"][prefix], dtype=torch.float64)
        T, k = model(inputs)
    return float(T), float(k)


def load_model(path):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    models = {}
    for gamma, state in saved.items():
        m = TimeHead(gamma, state["mean"], state["std"])
        m.load_state_dict(state)
        models[float(gamma)] = m.eval()
    return models


def load_observations(path):
    with np.load(path, allow_pickle=False) as archive:
        if set(archive.files) != {"x","times","ids","frames"}:
            raise ValueError("Only the observation-only archive is accepted")
        x, times, ids, frames = (archive[k] for k in ("x","times","ids","frames"))
    if not np.allclose(times, [T1,.10,T3]) or frames.shape != (len(ids),3,len(x)):
        raise ValueError("Expected three fixed Eulerian observation frames")
    return x, times, ids.tolist(), frames


def prepare(path, validation):
    x, times, ids, frames = load_observations(path)
    prefixes = (2,) if validation else (2, 3)
    features, residuals, groups, clocks = [], [], [], []
    for i, fields in enumerate(frames):
        for prefix in prefixes:
            branches = make_branches(x, times[:prefix], fields[:prefix])
            if not branches:
                raise ValueError(f"No persistent compression in calibration case {ids[i]}")
            local_scores = []
            for b in branches:
                # Targets stay in the observed physical field. Their locations
                # and background are predicted solely by the input prefix.
                w = [np.interp(b["x0"]+b["U"]*t+Q, x, u)-b["U"] for t,u in zip(times,fields)]
                features.append(b["features"][prefix])
                residuals.append(w)
                groups.append(i)
                if validation:
                    c = np.r_[b["centers"], b["x0"]+b["U"]*times[2]]
                    v = np.r_[b["levels"], b["U"]]
                    local_scores.append(affine_scores(x, times, fields, c, v))
            if validation:
                clocks.append(np.mean(local_scores, axis=0))
    group = np.array(groups)
    weights = 1./np.bincount(group)[group]
    return (np.array(features), np.array(residuals), weights/weights.sum(),
            group, np.array(clocks), ids, times)


def validation_errors(model, inputs, w, times, group):
    with torch.no_grad():
        T, k = (a.numpy() for a in model(inputs))
    t = times[2]
    s = 1 + model.gamma*(t-T1)
    tau = T-t
    amp = np.sqrt(tau/(k*s))
    width = tau*s*amp
    pred = amp[:,None]*cubic_profile(Q[None,:]/width[:,None])
    branch_error = np.linalg.norm(pred-w[:,2],axis=-1)/np.linalg.norm(w[:,2],axis=-1)
    return np.bincount(group, weights=branch_error)/np.bincount(group)


def train(train_path, valid_path, out, steps=STEPS):
    torch.set_num_threads(1)
    train_f, train_w, weights, _, _, train_ids, times = prepare(train_path, False)
    valid_f, valid_w, _, valid_group, affine, valid_ids, _ = prepare(valid_path, True)
    if set(train_ids) & set(valid_ids):
        raise ValueError("Calibration partition IDs overlap")
    mean, std = train_f.mean(0), np.maximum(train_f.std(0), 1e-4)
    features = torch.tensor(train_f)
    observed = torch.tensor(train_w)
    clock_times = torch.tensor(times)
    val_features = torch.tensor(valid_f)
    sample_weights = torch.tensor(weights)
    q = torch.tensor(Q)
    states, errors, histories, by_case = {}, {}, {}, {}
    for gamma in CANDIDATES:
        torch.manual_seed(SEED)
        model = TimeHead(gamma, mean, std)
        optimizer = torch.optim.Adam(model.parameters(), lr=.014)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, eta_min=.0006)
        s = (1+gamma*(clock_times-T1))[None,:,None]
        history = []
        for step in range(steps):
            T, k = model(features)
            tau = T[:,None,None] - clock_times[None,:,None]
            xhat = -tau*s*observed - k[:,None,None]*s.square()*observed.pow(3)
            # Relative inverse-position residual; robust to a few very steep
            # windows. The optimizee sees no event labels or gradient targets.
            error = (xhat-q)/RADIUS
            per_branch = (2*(torch.sqrt(1+error.square())-1)).mean((1,2))
            loss = (sample_weights*per_branch).sum()
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 3.)
            optimizer.step()
            scheduler.step()
            if step in (0, steps//2, steps-1):
                history.append(float(loss.detach()))
        case_errors = validation_errors(model, val_features, valid_w, times, valid_group)
        g = str(gamma)
        states[g] = model.state_dict()
        by_case[g] = case_errors.tolist()
        errors[g] = float(case_errors.mean())
        histories[g] = history
    signed = min(CANDIDATES, key=lambda g: (errors[str(g)], abs(g)))
    nonnegative = min((g for g in CANDIDATES if g >= 0), key=lambda g: (errors[str(g)], abs(g)))
    positive = min((g for g in CANDIDATES if g > 0), key=lambda g: errors[str(g)])
    out.mkdir(parents=True, exist_ok=True)
    torch.save(states, out/"models.pt")
    selection = dict(candidates=CANDIDATES, joint_signed=signed, joint_nonnegative=nonnegative,
        joint_positive=positive,
        time_only=0., affine_shared=select_gamma(affine, mode="third"), joint_validation=errors,
        joint_validation_per_ic=by_case, affine_validation_mse=affine[:,:,1].mean(0).tolist(),
        train_count=len(train_ids), valid_count=len(valid_ids), validation_ids=valid_ids,
        train_history=histories, steps=steps, seed=SEED, torch_version=str(torch.__version__),
        loss="Pseudo-Huber on inverse-position residual over 3 training fields, IC-balanced",
        validation="IC-mean relative L2 at frame 3, centers/features from frames 1 and 2 only",
        source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in
                       (train_path, valid_path, Path(__file__), HERE/"affine_control.py", HERE.parent/"chart.py")})
    (out/"selection.json").write_text(json.dumps(selection,indent=2,allow_nan=False),encoding="utf-8")
    print(f"Joint gamma {signed}, nonnegative {nonnegative}, affine {selection['affine_shared']}")
    print(errors)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train",type=Path,default=HERE/"results/train.npz")
    parser.add_argument("--valid",type=Path,default=HERE/"results/valid.npz")
    parser.add_argument("--out",type=Path,default=HERE/"results")
    args = parser.parse_args()
    train(args.train,args.valid,args.out)
