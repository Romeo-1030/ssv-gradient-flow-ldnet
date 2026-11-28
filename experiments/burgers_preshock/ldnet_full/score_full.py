"""Score eight frozen early-only Burgers LDNet fits on the shared pre-shock cohort."""
import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
BURGERS = HERE.parent
DUAL = BURGERS / "ldnet_dual"
sys.path.insert(0, str(DUAL))
import evaluate as previous
from model_full import LDNet


SEEDS = tuple(range(4))
ARMS = ("raw", "ssv")
PREVIOUS_TEST_SHA = "23a7d95d8e3087863f5d9fa52df6b62c265479f3a66734eb37a80a138f8f6be3"


def frozen_models(out):
    blob = (out / "frozen.json").read_bytes()
    record = json.loads(blob)
    if tuple(record["seeds"]) != SEEDS:
        raise ValueError("Expected the four preregistered seeds 0 through 3")
    if previous.sha(out / "test.npz") != record["test_sha256"] or record["test_sha256"] != PREVIOUS_TEST_SHA:
        raise ValueError("Frozen observations differ from the original shared test archive")
    if previous.sha(HERE / "model_full.py") != record["sources"]["model_full.py"]:
        raise ValueError("Full-run model definition differs from its frozen source")
    if previous.sha(DUAL / "model.py") != record["sources"]["ldnet_dual/model.py"]:
        raise ValueError("Shared model definition differs from its frozen source")
    keys = {f"{arm}/seed{seed}.pt" for arm in ARMS for seed in SEEDS}
    if set(record["checkpoints"]) != keys:
        raise ValueError("Eight frozen checkpoint hashes required")
    bank = {arm: [] for arm in ARMS}
    for arm in ARMS:
        for seed in SEEDS:
            key = f"{arm}/seed{seed}.pt"
            path = out / key
            if previous.sha(path) != record["checkpoints"][key]:
                raise ValueError(f"Checkpoint checksum changed: {key}")
            saved = torch.load(path, weights_only=True, map_location="cpu")
            if (saved["arm"], saved["seed"]) != (arm, seed) or saved["sources"] != record["sources"]:
                raise ValueError(f"Wrong model identity or training sources: {key}")
            net = LDNet(arm)
            net.load_state_dict(saved["state"], strict=True)
            bank[arm].append(net.eval())
    return bank, hashlib.sha256(blob).hexdigest()


def across_seeds(rows):
    """Compute case summaries within seeds before averaging across seeds."""
    pool = defaultdict(lambda: defaultdict(list))
    for row in rows:
        arm, sep, seed = row["method"].partition("_s")
        if not sep:
            continue
        for family in ("all", row["family"]):
            for region in previous.REGIONS:
                if region in row:
                    index = (family, row["setting"], row["horizon"], arm, region)
                    pool[index][int(seed)].append(row[region])
    result = []
    for (family, setting, horizon, arm, region), data in sorted(pool.items()):
        if set(data) != set(SEEDS) or len({len(values) for values in data.values()}) != 1:
            raise ValueError("Individual-seed coverage differs")
        a = np.asarray([data[i] for i in SEEDS])
        record = dict(family=family, setting=setting, horizon=horizon, arm=arm,
                      region=region, n_ic=a.shape[1], n_seeds=len(SEEDS))
        metrics = dict(median=np.median(a, axis=1), p90=np.quantile(a, .9, axis=1),
                       mean=a.mean(axis=1), within_25pct_rate=(a <= .25).mean(axis=1))
        for label, scores in metrics.items():
            record[label+"_across_seed_mean"] = float(scores.mean())
            record[label+"_across_seed_sd"] = float(scores.std(ddof=1))
        result.append(record)
    return result


def ranked_rivals(rows, candidates):
    """Rank is an evaluation stratum. The model itself always forecasts both fronts."""
    noisy_rivals = [r for r in candidates if r["family"] == "rival" and r["setting"] == "noisy"]
    ranks = {(r["case"],r["horizon"]):r["first_rank_correct"] for r in noisy_rivals}
    groups = defaultdict(lambda: defaultdict(dict))
    for r in rows:
        if r["family"] != "rival" or r["setting"] != "noisy" or r["method"] not in previous.METHODS:
            continue
        key = (r["horizon"],ranks[r["case"],r["horizon"]])
        groups[key][r["case"]][r["method"]] = r
    result = []
    for (horizon, correct), cases in sorted(groups.items()):
        if any(set(record) != set(previous.METHODS) for record in cases.values()):
            raise ValueError("Unpaired competing-branch stratum")
        for region in ("first","second"):
            for comparator in ("raw","prior"):
                matched = [(record["ssv"][region],record[comparator][region])
                           for _,record in sorted(cases.items()) if region in record["ssv"]]
                if matched:
                    statistics = previous.contrasts(matched,["rival"]*len(matched))
                    result.append(dict(horizon=horizon, first_rank_correct=correct, region=region,
                                       reference=comparator, **statistics))
    return result


def plot_competition(out, bank, inputs, refs):
    """Show the same predicted field on the whole domain and on both rival000 flanks."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ids, settings, frames, charts = inputs
    i = list(zip(ids, settings)).index(("rival000","noisy"))
    t, x, truth, _, exact = refs["rival000",.95]
    with torch.inference_mode():
        values = previous.predict_batch(bank, frames[i:i+1],charts[i:i+1],
            torch.tensor([t],dtype=torch.float32),torch.from_numpy(x.astype(np.float32))[None])
    fig = plt.figure(figsize=(11,6.3), layout="constrained")
    gs = fig.add_gridspec(2,2)
    full = fig.add_subplot(gs[0,:])
    left, right = fig.add_subplot(gs[1,0]), fig.add_subplot(gs[1,1])
    by_x = sorted(zip(("first","second"),exact[:2]), key=lambda pair: pair[1]["foot"]+t*pair[1]["U"])
    for axis, region in ((full,"global"),(left,by_x[0][0]),(right,by_x[1][0])):
        sl = previous.REGIONS[region]
        axis.plot(x[sl],truth[sl],color="#172127",lw=2.8,label="Reference")
        for method in previous.METHODS:
            axis.plot(x[sl],values[method][0,sl],color=previous.COLORS[method],
                      linestyle=previous.STYLES[method],lw=1.8,label=previous.LABELS[method])
        axis.set_xlim(float(x[sl][0]),float(x[sl][-1]))
        axis.set_ylabel("Velocity")
        axis.set_xlabel("Physical position")
        axis.grid(alpha=.15)
        axis.spines[["top","right"]].set_visible(False)
        if region != "global":
            axis.set_title("True first compression" if region=="first" else "Competing compression",loc="left")
    for order, chart in enumerate(charts[i].numpy(),1):
        if chart[0] > .5:
            xc = float(chart[1]+t*chart[2])
            full.axvspan(xc-.16,xc+.16,color="#476c83",alpha=.10)
            full.axvline(xc,color="#68787d",lw=1.)
            full.text(xc,.97,f"  Candidate {order}",transform=full.get_xaxis_transform(),va="top")
    fig.legend(*full.get_legend_handles_labels(),loc="outside lower center",ncol=4,frameon=False)
    fig.suptitle(rf"Competing compressions  ·  rival000, 0.2% noise, $t=0.95T_*={t:.4f}$",weight="bold")
    fig.savefig(out/"two_fronts_noisy.png",dpi=170,facecolor="white")
    plt.close(fig)


def sweep_reference(params, events, q):
    """Invert characteristics at all 81 query times for a single IC."""
    t = .16 + q*(.99*events[0]["T"]-.16)
    roots = (events[0], events[min(1,len(events)-1)])
    centres = np.stack([e["foot"]+t*e["U"] for e in roots],axis=1)
    local = (centres[:,:,None]+previous.OFFSETS).reshape(len(t),-1)
    x = np.concatenate((local,np.broadcast_to(previous.GLOBAL,(len(t),len(previous.GLOBAL)))),axis=1)
    truth = previous.field(x,t[:,None],params)
    denom = []
    for region, sl in previous.REGIONS.items():
        if region=="second" and len(events)==1:
            denom.append(np.full(len(t),np.nan))
        else:
            background = 0. if region=="global" else roots[int(region=="second")]["U"]
            norm = np.linalg.norm(truth[:,sl]-background,axis=1)
            if np.any(~np.isfinite(norm)) or np.any(norm<=0.):
                raise ValueError(f"Invalid dense {region} reference denominator")
            denom.append(norm)
    return t,x,truth,np.stack(denom,axis=-1)


def sweep_active(charts, events, t):
    """True-root matching is diagnostic only; a chart is present until its predicted T."""
    tracks = charts[charts[:,0]>.5]
    feet = np.array([e["foot"] for e in events])
    alive = tracks[:,3,None] > t
    distances = abs(tracks[:,1,None]-feet)
    assignment = distances.argmin(1)
    assignment[distances.min(1)>.25] = -1
    first = np.any(alive[assignment==0],axis=0)
    second = np.any(alive[assignment==1],axis=0)
    return np.stack((np.any(alive,axis=0),alive.sum(0)==2,first,second,first&second,
                     np.any(~alive,axis=0)),axis=1)


def sweep_measures(bank, frames, charts, t, x, truth, denominators, device):
    count = len(t)
    output = np.empty((count,len(previous.METHODS),len(previous.REGIONS)))
    for start in range(0,count,20):
        end = min(start+20,count)
        n = end-start
        ts = torch.as_tensor(t[start:end],dtype=torch.float32,device=device)
        xs = torch.as_tensor(x[start:end],dtype=torch.float32,device=device)
        inputs = (frames.expand(n,-1,-1),charts.expand(n,-1,-1),ts,xs)
        for j,method in enumerate(previous.METHODS):
            if method=="prior":
                estimate = previous.dual_prior(*inputs).double()
            else:
                models = bank[method]
                # The design and features depend on the observations and times,
                # not the seed. Evaluate each seed's decoder in the same basis.
                prior, design = models[0].design(*inputs)
                features = models[0].features(*inputs[:3])
                coeff = torch.stack([model.coefficients_from_features(*features) for model in models],dim=2)
                estimates = prior[:,:,None] + torch.bmm(design,coeff)
                estimate = estimates.mean(2,dtype=torch.float64)
            delta = estimate.cpu().numpy()-truth[start:end]
            if not np.isfinite(delta).all():
                raise ValueError(f"Nonfinite dense {method} physical field")
            for k,sl in enumerate(previous.REGIONS.values()):
                output[start:end,j,k] = np.linalg.norm(delta[:,sl],axis=1)/denominators[start:end,k]
    return output


def draw_curve(out, curve):
    import matplotlib.pyplot as plt

    fig,axes = plt.subplots(1,2,figsize=(10.4,4.5),sharey=True,layout="constrained")
    for setting,ax in zip(("clean","noisy"),axes):
        for m in previous.METHODS:
            rows = [r for r in curve if r["family"]=="all" and r["method"]==m and
                    r["setting"]==setting and r["region"]=="first"]
            ax.plot([r["progress"] for r in rows],[100*r["median"] for r in rows],
                    color=previous.COLORS[m],ls=previous.STYLES[m],lw=2,label=previous.LABELS[m])
            ax.plot([r["progress"] for r in rows],[100*r["p90"] for r in rows],
                    color=previous.COLORS[m],ls=":",lw=.9,alpha=.65)
        ax.set_title("Clean frames" if setting=="clean" else "0.2% noise",loc="left")
        ax.set_xlabel(r"Fraction of time from $t=0.16$ to $0.99T_*$")
        ax.set_xlim(0.,1.)
        ax.set_yscale("log")
        ax.grid(alpha=.18)
        ax.spines[["top","right"]].set_visible(False)
    axes[0].set_ylabel("Relative error in the first-front window (%)")
    fig.legend(*axes[0].get_legend_handles_labels(),loc="outside lower center",ncol=3,frameon=False)
    fig.suptitle("First-front forecast over time   ·   median and dotted 90th percentile",weight="bold")
    fig.savefig(out/"dense_forecast.png",dpi=165,facecolor="white")
    plt.close(fig)


def dense_sweep(out, bank, inputs, initials, refs):
    ids, settings, frames, charts = inputs
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # Use strict FP32 outside the float64 ensemble accumulation.
    if device.type=="cuda":
        torch.set_float32_matmul_precision("highest")
    for nets in bank.values():
        for net in nets:
            net.to(device)
    by_input = {key:i for i,key in enumerate(zip(ids,settings))}
    cases = sorted(initials)
    n = len(cases)
    q = np.linspace(0.,1.,81)
    conditions = ("clean","noisy")
    xframes = frames.to(device)
    xcharts = charts.to(device)
    truth_counts = np.empty(n,dtype=int)
    families = np.array([previous.family_of(k) for k in cases])
    arrays = np.empty((n,len(conditions),len(q),len(previous.METHODS),len(previous.REGIONS)))
    coverage_keys = ("any_active","two_active","true_first_active","true_second_active",
                     "both_true_active","any_detected_expired")
    active = np.zeros((n,len(conditions),len(q),len(coverage_keys)),dtype=bool)
    with (out/"dense_per_case.csv").open("w",encoding="utf-8",newline="") as stream, torch.inference_mode():
        writer = csv.writer(stream)
        writer.writerow(["case","family","setting","index","progress","t","method",*previous.REGIONS])
        for ci,case in enumerate(cases):
            exact = refs[case,.95][-1]
            truth_counts[ci] = len(exact)
            times,x,y,denoms = sweep_reference(initials[case],exact,q)
            for j,setting in enumerate(conditions):
                row = by_input[case,setting]
                values = sweep_measures(bank,xframes[row:row+1],xcharts[row:row+1],times,x,y,denoms,device)
                arrays[ci,j] = values
                active[ci,j] = sweep_active(charts[row].numpy(),exact,times)
                for k,progress in enumerate(q):
                    for mi,method in enumerate(previous.METHODS):
                        v = values[k,mi]
                        writer.writerow((case,families[ci],setting,k,progress,times[k],method,
                                         v[0],v[1] if len(exact)>1 else "",v[2]))
            if (ci+1)%32==0:
                print(f"Dense physical forecast {ci+1}/{n} ICs on {device}",flush=True)
    curve, counts = [], []
    for family in ("all",*previous.FAMILIES):
        members = np.ones(n,dtype=bool) if family=="all" else families==family
        second = members & (truth_counts>1)
        for j,setting in enumerate(conditions):
            for k,progress in enumerate(q):
                identity = dict(family=family,setting=setting,index=k,progress=float(progress))
                stats = dict(n=int(members.sum()),n_with_second=int(second.sum()))
                for ki,key in enumerate(coverage_keys):
                    group = second if key in ("true_second_active","both_true_active") else members
                    stats[key]=int(active[group,j,k,ki].sum())
                counts.append(dict(**identity,**stats))
                for mi,method in enumerate(previous.METHODS):
                    for ri,region in enumerate(previous.REGIONS):
                        valid = second if region=="second" else members
                        values = arrays[valid,j,k,mi,ri]
                        if not np.isfinite(values).all():
                            raise ValueError("Nonfinite physical field error in eligible region")
                        curve.append(dict(**identity,method=method,region=region,
                                          **previous.distribution(values)))
    previous.reference.write_table(out/"dense_curve.csv",curve)
    previous.reference.write_table(out/"dense_coverage.csv",counts)
    draw_curve(out,curve)
    return dict(times_per_ic=81,scoring_device=str(device),start=.16,terminal_true_fraction=.99,
                last_point=[row for row in curve if row["index"]==80 and row["family"]=="all"],
                endpoint_candidate_coverage=[row for row in counts if row["index"]==80])


def evaluate(out):
    torch.set_num_threads(1)
    bank, freeze = frozen_models(out)
    private = BURGERS / "formal_ssv/results/locked/private_initials.json"
    manifest = json.loads((private.parent/"manifest.json").read_bytes())
    oracle_sha = previous.sha(private)
    if oracle_sha != manifest["locked_sha256"][private.name]:
        raise ValueError("Private scoring ICs differ from locked cohort")
    ids, settings, frames, charts, initials = previous.read_inputs(out,private)
    refs = previous.build_reference(initials)
    with torch.inference_mode():
        rows, candidates, examples = previous.forecast(bank,ids,settings,frames,charts,refs)
    expected = len(initials)*2*len(previous.HORIZONS)*(len(bank)*(len(SEEDS)+1)+1)
    if len(rows) != expected:
        raise ValueError(f"Expected {expected} prediction rows, got {len(rows)}")
    summary, paired, diagnostics = previous.summarize(rows,candidates)
    seed_stats = across_seeds(rows)
    ranks = ranked_rivals(rows,candidates)
    if freeze != previous.sha(out/"frozen.json"):
        raise ValueError("Freeze record changed during scoring")
    for name,records in (("per_case",rows),("paired",paired),("candidates",candidates),
                         ("seed_summary",seed_stats),("rival_ranked",ranks)):
        previous.reference.write_table(out/(name+".csv"),records)
    report = dict(frozen_sha256=freeze, private_initials_sha256=oracle_sha, seeds=SEEDS, groups=summary,
                  candidate_diagnostics=diagnostics, noisy_competitor_rank=ranks,
                  notes=dict(first="241 points, true first characteristic +/-0.16, relative L2 uses the local field minus true background.",
                             second="Same first-event time; only ICs with a second true branch, centered around that branch.",
                             global_field="513 uniform points in [-6,6], ordinary relative L2.",
                             ensembles="Arithmetic mean of four fields before scoring. Each seed is also reported.",
                             seed_summary="Four single-seed case-summary statistics averaged with sample SD (ddof=1).",
                             paired="SSV-LDNet minus comparator within IC. 2,000 percentile bootstrap resamples stratified by family.",
                             rank="First-candidate order is diagnosed on the real material origin only during scoring."))
    previous.plots(out,examples,summary)
    plot_competition(out,bank,(ids,settings,frames,charts),refs)
    report["dense_sweep"] = dense_sweep(out,bank,(ids,settings,frames,charts),initials,refs)
    if freeze != previous.sha(out/"frozen.json"):
        raise ValueError("Freeze record changed during dense scoring")
    (out/"scores.json").write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")
    print(f"Scored {len(initials)} ICs, {len(rows)} model/seed/condition/horizon rows; freeze {freeze}",flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=HERE/"results")
    evaluate(parser.parse_args().out)
