"""Score frozen, physical-field predictors on the locked Burgers cohort."""

import argparse
import hashlib
import importlib.util
import json
from collections import Counter, defaultdict
from pathlib import Path
import sys

import numpy as np
import torch

from model import LDNet, dual_prior

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent
sys.path.insert(0, str(PARENT))
reference_spec = importlib.util.spec_from_file_location("burgers_reference_score", PARENT / "evaluate.py")
reference = importlib.util.module_from_spec(reference_spec)
reference_spec.loader.exec_module(reference)
from observations import field

METHODS = ("raw", "ssv", "prior")
LABELS = {"raw": "Raw-coordinate LDNet", "ssv": "Dual SSV + LDNet", "prior": "Frozen dual SSV"}
COLORS = {"raw": "#c26120", "ssv": "#03756e", "prior": "#677197"}
STYLES = {"raw": "-.", "ssv": "--", "prior": ":"}
FAMILIES = {"random": 96, "rival": 32, "mixture": 48}
HORIZONS = (.85, .95)
GLOBAL = np.linspace(-6., 6., 513)
OFFSETS = reference.OFFSETS
REGIONS = {"first": slice(0, len(OFFSETS)), "second": slice(len(OFFSETS), 2 * len(OFFSETS)),
           "global": slice(2 * len(OFFSETS), None)}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_frozen(out):
    payload = (out / "frozen.json").read_bytes()
    record = json.loads(payload)
    if sha(out / "test.npz") != record["test_sha256"]:
        raise ValueError("Test observations differ from the freeze")
    if sha(HERE / "model.py") != record["inputs"]["model.py"]:
        raise ValueError("The physical-field decoder differs from the frozen training source")
    models = {}
    required = {f"{arm}/seed{i}.pt" for arm in ("raw", "ssv") for i in range(3)}
    if set(record["checkpoints"]) != required:
        raise ValueError("Expected six frozen checkpoints")
    for arm in ("raw", "ssv"):
        bank = []
        for i in range(3):
            key = f"{arm}/seed{i}.pt"
            path = out / key
            if sha(path) != record["checkpoints"][key]:
                raise ValueError(f"Checkpoint mismatch at {path}")
            saved = torch.load(path, weights_only=True, map_location="cpu")
            if saved["arm"] != arm or saved["seed"] != 37011 + i or saved["provenance"] != record["inputs"]:
                raise ValueError(f"Unexpected training provenance for {key}")
            model = LDNet(arm)
            model.load_state_dict(saved["state"], strict=True)
            bank.append(model.eval())
        models[arm] = bank
    return models, hashlib.sha256(payload).hexdigest()


def read_inputs(out, private):
    with np.load(out / "test.npz", allow_pickle=False) as data:
        ids, settings = (data[k].astype(str).tolist() for k in ("ids", "settings"))
        frames = torch.from_numpy(data["frames"]).float()
        charts = torch.from_numpy(data["charts"]).float()
    if (frames.shape != (352,3,1025) or charts.shape != (352,2,5) or
            not torch.isfinite(frames).all() or not torch.isfinite(charts).all()):
        raise ValueError("Invalid test observations")
    initials = json.loads(private.read_bytes())
    if len(initials) != sum(FAMILIES.values()) or set(zip(ids, settings)) != {
            (key, condition) for key in initials for condition in ("clean", "noisy")}:
        raise ValueError("Each initial condition must have one clean and one noisy observation")
    counts = Counter(family_of(key) for key in initials)
    if counts != FAMILIES:
        raise ValueError(f"Unexpected cohort composition {counts}")
    return ids, settings, frames, charts, initials


def family_of(key):
    return next(group for group in FAMILIES if key.startswith(group))


def build_reference(initials):
    results = {}
    for key, params in initials.items():
        exact = reference.oracle(params)
        for horizon in HORIZONS:
            t = horizon * exact[0]["T"]
            if not .16 < t < exact[0]["T"]:
                raise ValueError(f"Out-of-scope scoring time {key} {t}")
            first = exact[0]
            second = exact[1] if len(exact) > 1 else first
            centres = np.array([e["foot"] + t * e["U"] for e in (first, second)])
            x = np.r_[(centres[:, None] + OFFSETS).flatten(), GLOBAL]
            truth = field(x, t, params)
            norms = {"first": np.linalg.norm(truth[REGIONS["first"]] - first["U"]),
                     "global": np.linalg.norm(truth[REGIONS["global"]])}
            if len(exact) > 1:
                norms["second"] = np.linalg.norm(truth[REGIONS["second"]] - second["U"])
            if not all(np.isfinite(d) and d > 0 for d in norms.values()):
                raise ValueError(f"Degenerate reference norm at {key}")
            results[key, horizon] = (t, x, truth, norms, exact)
    return results


def candidate_diagnostics(charts, exact, t):
    clocks = [row for row in charts if row[0] > .5]
    feet = np.array([e["foot"] for e in exact])
    hits = []
    for c in clocks:
        distances = np.abs(feet - float(c[1]))
        j = int(distances.argmin())
        hits.append(j if distances[j] <= .25 else -1)
    return dict(n_candidates=len(clocks), n_true=len(exact), active=sum(c[3] > t for c in clocks),
                first_rank_correct=bool(hits and hits[0] == 0), first_present=0 in hits,
                second_present=(1 in hits if len(exact) > 1 else None),
                both_present=(0 in hits and 1 in hits if len(exact) > 1 else None))


def predict_batch(bank, frames, charts, t, x):
    values = {"prior": dual_prior(frames, charts, t, x).cpu().numpy()}
    for name, models in bank.items():
        preds = np.stack([model(frames, charts, t, x).cpu().numpy() for model in models])
        values[name] = np.mean(preds, axis=0, dtype=np.float64)
        values.update({f"{name}_s{i}": pred for i, pred in enumerate(preds)})
    for name, pred in values.items():
        if pred.shape != tuple(x.shape) or not np.isfinite(pred).all():
            raise ValueError(f"Shape mismatch or nonfinite {name} physical field")
    return values


def forecast(bank, ids, settings, frames, charts, references):
    rows, metrics, examples = [], [], {}
    for horizon in HORIZONS:
        for start in range(0, len(ids), 12):
            end = min(start + 12, len(ids))
            batch = [references[key, horizon] for key in ids[start:end]]
            t = torch.tensor([entry[0] for entry in batch], dtype=torch.float32)
            x = torch.tensor(np.stack([entry[1] for entry in batch]), dtype=torch.float32)
            pred = predict_batch(bank, frames[start:end], charts[start:end], t, x)
            for i, (time, _, truth, norms, exact) in enumerate(batch):
                key, setting = ids[start + i], settings[start + i]
                case = dict(case=key, family=family_of(key), setting=setting, horizon=horizon, time=time)
                diag = candidate_diagnostics(charts[start + i].numpy(), exact, time)
                metrics.append(dict(**case, **diag))
                for method, values in pred.items():
                    errors = {region:float(np.linalg.norm(values[i, REGIONS[region]] -
                                  truth[REGIONS[region]]) / denom) for region, denom in norms.items()}
                    rows.append(dict(**case, method=method, **errors))
                if setting == "noisy" and key in ("random000", "rival000", "mixture000"):
                    examples[key, horizon] = dict(truth=truth[REGIONS["first"]],
                        **{method: pred[method][i, REGIONS["first"]] for method in METHODS})
    return rows, metrics, examples


def distribution(values):
    values = np.asarray(values, dtype=float)
    if not len(values):
        return dict(n=0, median=None, p90=None, within_25pct=0)
    return dict(n=len(values), median=float(np.median(values)), p90=float(np.quantile(values,.90)),
                within_25pct=int(np.sum(values <= .25)))


def contrasts(pairs, fam):
    values = np.asarray(pairs)
    delta = values[:, 0] - values[:, 1]
    rng = np.random.default_rng(317512)
    family = np.array(fam)
    boot = []
    for g in sorted(set(family)):
        group = delta[family == g]
        boot.append(group[rng.integers(len(group), size=(2000,len(group)))])
    low, high = np.quantile(np.median(np.concatenate(boot, axis=1),axis=1), [.025,.975])
    return dict(n=len(delta), ssv_median=float(np.median(values[:,0])), reference_median=float(np.median(values[:,1])),
                median_delta=float(np.median(delta)), ci_low=float(low), ci_high=float(high),
                ssv_wins=int(np.sum(delta<0)), ties=int(np.sum(delta==0)))


def summarize(rows, candidates):
    bins, c_bins = defaultdict(list), defaultdict(list)
    for row in rows:
        for family in (row["family"], "all"):
            bins[family,row["setting"],row["horizon"],row["method"]].append(row)
    for row in candidates:
        for family in (row["family"], "all"):
            c_bins[family,row["setting"],row["horizon"]].append(row)
    summary, paired, chart_stats = {}, [], []
    for (group, setting, horizon, method), records in bins.items():
        expected = sum(FAMILIES.values()) if group == "all" else FAMILIES[group]
        if len(records) != expected or len({r["case"] for r in records}) != expected:
            raise ValueError(f"Incomplete case scores {group} {setting} {horizon} {method}")
        bucket = summary.setdefault(group,{}).setdefault(setting,{}).setdefault(str(horizon),{})
        bucket[method] = {region:distribution([r[region] for r in records if region in r]) for region in REGIONS}
        if method == "ssv":
            for compare in ("raw","prior"):
                matches = {r["case"]:r for r in bins[group,setting,horizon,compare]}
                for region in REGIONS:
                    valid = sorted((r for r in records if region in r), key=lambda r:r["case"])
                    if valid:
                        pairs = [(r[region],matches[r["case"]][region]) for r in valid]
                        paired.append(dict(family=group, setting=setting, horizon=horizon, region=region,
                            reference=compare, **contrasts(pairs,[r["family"] for r in valid])))
    for (group, setting, horizon), records in c_bins.items():
        two = [r for r in records if r["n_true"] >= 2]
        chart_stats.append(dict(family=group, setting=setting, horizon=horizon, n=len(records),
            first_rank_correct=sum(r["first_rank_correct"] for r in records),
            first_present=sum(r["first_present"] for r in records),
            true_two=len(two), both_present=sum(r["both_present"] for r in two),
            two_detected=sum(r["n_candidates"]==2 for r in records),
            at_least_one_active=int(sum(r["active"]>0 for r in records))))
    return summary, paired, chart_stats


def plots(out, examples, summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    fig, axes = plt.subplots(2,3, figsize=(11.4,6.0), layout="constrained")
    for col, key in enumerate(("random000","rival000","mixture000")):
        for row, horizon in enumerate(HORIZONS):
            ax = axes[row,col]
            item = examples[key,horizon]
            ax.plot(OFFSETS,item["truth"],color="#172127",lw=2.8)
            for method in METHODS:
                ax.plot(OFFSETS,item[method],color=COLORS[method],ls=STYLES[method],lw=1.8)
            ax.set_title(f"{key}   ·   {horizon:.2f}" + r"$T_*$",loc="left",fontsize=11)
            if col == 0:
                ax.set_ylabel("Velocity")
            if row == 1:
                ax.set_xlabel("Offset from first characteristic")
            ax.grid(alpha=.18)
            ax.spines[["top","right"]].set_visible(False)
    handles = [Line2D([],[],color="#172127",lw=2.8,label="Reference")]
    handles += [Line2D([],[],color=COLORS[m],ls=STYLES[m],lw=1.8,label=LABELS[m]) for m in METHODS]
    fig.legend(handles=handles,loc="outside lower center",ncol=4,frameon=False)
    fig.suptitle("Local forecasts from three noisy observations",weight="bold",fontsize=15)
    fig.savefig(out/"noisy_profiles.png",dpi=170,facecolor="white")
    plt.close(fig)
    fig, axes = plt.subplots(1,2,sharey=True,figsize=(11.0,4.5),layout="constrained")
    groups = ("all",*FAMILIES)
    for ax, setting in zip(axes, ("clean","noisy")):
        for i,method in enumerate(METHODS):
            x = np.arange(len(groups))+(i-1)*.19
            stats = [summary[g][setting]["0.95"][method]["first"] for g in groups]
            med = 100*np.array([s["median"] for s in stats])
            p90 = 100*np.array([s["p90"] for s in stats])
            ax.vlines(x,med,p90,color=COLORS[method],linewidth=2,alpha=.65)
            ax.scatter(x,med,s=48,color=COLORS[method],label=LABELS[method],zorder=3)
            ax.plot(x,p90,ls="",marker="_",ms=9,color=COLORS[method])
        ax.set_xticks(range(4),["All","Random","Near-tie","Mixture"])
        ax.set_yscale("log")
        ax.grid(alpha=.15,axis="y",which="both")
        ax.spines[["top","right"]].set_visible(False)
        ax.set_title("Clean frames" if setting=="clean" else "0.2% noise",loc="left")
    axes[0].set_ylabel("Local relative error (%)")
    fig.legend(*axes[0].get_legend_handles_labels(),loc="outside lower center",ncol=3,frameon=False)
    fig.suptitle(r"First-shock window at $0.95T_*$ · median and 90th percentile",weight="bold")
    fig.savefig(out/"family_errors.png",dpi=170,facecolor="white")
    plt.close(fig)


def evaluate(out):
    torch.set_num_threads(1)
    bank, frozen_sha = read_frozen(out)
    private = PARENT / "formal_ssv" / "results" / "locked" / "private_initials.json"
    locked = json.loads((private.parent / "manifest.json").read_bytes())
    if sha(private) != locked["locked_sha256"]["private_initials.json"]:
        raise ValueError("Oracle inputs differ from the locked SSV manifest")
    ids, settings, frames, charts, initials = read_inputs(out, private)
    refs = build_reference(initials)
    with torch.inference_mode():
        rows, candidates, examples = forecast(bank, ids, settings, frames, charts, refs)
    summary, paired, diagnostics = summarize(rows, candidates)
    if frozen_sha != sha(out/"frozen.json"):
        raise ValueError("Freeze record changed during scoring")
    reference.write_table(out/"per_case.csv",rows)
    reference.write_table(out/"paired.csv",paired)
    reference.write_table(out/"candidates.csv",candidates)
    report = dict(frozen_sha256=frozen_sha, private_initials_sha256=sha(private), groups=summary,
        candidate_diagnostics=diagnostics, notes={
            "first":"241 physical queries within 0.16 of the true first characteristic; field error L2 divided by L2(u-U_1).",
            "second":"Same first-event scoring time; local norm relative to the second branch background U_2 on ICs with a second compressive foot.",
            "global":"Relative L2 on 513 uniform points on [-6,6], normalized by L2(u).",
            "ensembles":"Arithmetic mean of three seed fields before computing errors. _s0/_s1/_s2 are individual seeds.",
            "paired":"Differences SSV-LDNet minus comparator, within IC; 2000 percentile bootstrap resamples stratified by IC family.",
            "candidates":"Diagnostic of the frozen common SSV inputs; first-rank/presence use material origin distance <=0.25 and nearest true root. No oracle chooses the branch in any prediction."})
    (out/"scores.json").write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")
    plots(out,examples,summary)
    print(f"Scored {len(initials)} ICs, {len(rows)} model/seed/condition/horizon rows. Frozen SHA-256 {frozen_sha}",flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=HERE/"results")
    evaluate(parser.parse_args().out)
