"""Score frozen SSV estimates on the newly locked and historical test cohorts."""
import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "signed_ssv"))
sys.path.insert(0, str(HERE.parent))
from evaluate import CANONICAL, OFFSETS, Z, oracle, stats, write_table
from model_predict import predict, scales
from observations import field
from score import event_row


PRIMARY = ("inverse", "velocity", "velocity_bend", "gradient")
SETTINGS = ("clean", "noisy")
FRACTIONS = (0.85, 0.95)
GROUPS = {"locked": {"random": 96, "rival": 32, "mixture": 48},
          "legacy": {"random": 48, "rival": 16, "release": 24}}
LABEL = {"inverse": "Inverse position", "velocity": "Velocity",
         "velocity_bend": "Velocity + bend", "gradient": "Gradient"}
COLORS = {"inverse": "#77758a", "velocity": "#b56513",
          "velocity_bend": "#08786b", "gradient": "#3864a2"}
STYLES = {"inverse": ":", "velocity": "-.", "velocity_bend": "--", "gradient": (0, (4, 2, 1, 2))}


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def matched_event(common, tracks, exact):
    """Ranked output is scored operationally; optional rematching isolates shape."""
    ordering = [p["T"] for p in tracks]
    if not np.isfinite(ordering).all() or any(later < earlier for earlier, later in zip(ordering, ordering[1:])):
        raise ValueError(f"Expected time-ranked, finite candidates in {common}")
    row = event_row(common, tracks, exact)
    target = exact[0]
    row.update(k_true=target["k"], true_foot=target["foot"])
    feet = np.array([event["foot"] for event in exact])
    candidates = []
    for rank, event in enumerate(tracks, start=1):
        distance = np.abs(feet - event["x0"])
        if distance.argmin() == 0 and distance[0] <= .25:
            candidates.append((float(distance[0]), rank, event))
    if candidates:
        distance, rank, event = min(candidates, key=lambda c: (c[0], c[1]))
        row.update(matched=True, matched_rank=rank, matched_foot_error=distance,
                   matched_k_hat=event["k"], matched_T_hat=event["T"],
                   matched_k_rel=abs(event["k"] / target["k"] - 1),
                   matched_T_rel=abs(event["T"] / target["T"] - 1))
    else:
        row.update(matched=False)
    return row


def forecast_row(common, tracks, frac, t, x, truth, target):
    row = dict(**common, horizon=frac, t=t, valid=False)
    if not tracks:
        return dict(row, status="no_track")
    first = tracks[0]
    if t >= first["T"]:
        return dict(row, status="expired")
    if 1 + first["gamma"] * (t - first["t1"]) <= 0:
        return dict(row, status="auxiliary_expired")
    values = np.asarray(predict(first, x, t))
    if values.shape != truth.shape or not np.isfinite(values).all():
        return dict(row, status="invalid")
    err = float(np.linalg.norm(values - truth)/np.linalg.norm(truth - target["U"]))
    return dict(row, valid=True, status="ok", relative=err)


def fill_collapses(entries, t, params):
    """Batch independent evaluation points into one characteristic inversion."""
    if not entries:
        return
    charts = [scales(event, t) for _, event in entries]
    points = np.array([center+width*Z for center, width, _ in charts])
    exact = field(points, t, params)
    for (row, event), chart, values in zip(entries, charts, exact):
        v = (values-event["U"])/chart[2]
        row["collapse"] = float(np.linalg.norm(v-CANONICAL) / np.linalg.norm(CANONICAL))


def index_rows(rows):
    indexed = defaultdict(list)
    for row in rows:
        split, group, condition, method = (row[k] for k in ("split", "group", "setting", "method"))
        for bucket in (group, "all"):
            indexed[split, bucket, condition, method].append(row)
    return indexed


def summarize(events, forecasts):
    event_sets, forecast_sets = index_rows(events), index_rows(forecasts)
    result = {}
    for key, rows in event_sets.items():
        split, group, condition, method = key
        sizes = GROUPS[split]
        expected = sum(sizes.values()) if group == "all" else sizes[group]
        if len(rows) != expected:
            raise ValueError(f"{key}: {len(rows)} of {expected} event records")
        metrics = {m: stats(rows, m) for m in ("T_rel", "k_rel", "matched_k_rel", "matched_T_rel", "X_abs")}
        metrics.update(n=expected, finite_T=sum(r["finite_T"] for r in rows),
                       correct_first=sum(r["correct_first"] for r in rows),
                       matched=sum(r["matched"] for r in rows), forecasts={})
        for frac in FRACTIONS:
            selected = [r for r in forecast_sets[key] if r["horizon"] == frac]
            if len(selected) != expected:
                raise ValueError(f"{key}: incomplete forecast cohort")
            valid = sum(r["valid"] for r in selected)
            metrics["forecasts"][str(frac)] = dict(n=expected, valid=valid, coverage=valid/expected,
                status=dict(Counter(r["status"] for r in selected)), relative=stats(selected, "relative"),
                within_25pct=sum(r["valid"] and r["relative"] <= .25 for r in selected))
            if method in PRIMARY:
                metrics["forecasts"][str(frac)]["collapse"] = stats(selected, "collapse")
        result.setdefault(split, {}).setdefault(group, {}).setdefault(condition, {})[method] = metrics
    return result


def paired(result_rows, outcome, ref, group, scope, horizon):
    """Use common-support paired errors for conditional medians and bootstraps."""
    records = defaultdict(dict)
    for row in result_rows:
        if row["method"] in ("velocity_bend", ref):
            records[row["case"]][row["method"]] = row
    if not all(len(rec) == 2 for rec in records.values()):
        raise ValueError("Each paired unit must have both method records")
    better, other, strata = [], [], []
    own_count, ref_count = 0, 0
    for name in sorted(records):
        left, right = records[name]["velocity_bend"], records[name][ref]
        a, b = left.get(outcome), right.get(outcome)
        own_count += a is not None
        ref_count += b is not None
        if a is not None and b is not None:
            better.append(a)
            other.append(b)
            strata.append(left["group"])
    n = len(better)
    summary = dict(split=scope, group=group, setting=result_rows[0]["setting"], reference=ref,
                   metric=outcome, horizon=horizon, n_total=len(records), bend_available=own_count,
                   ref_available=ref_count, n_paired=n, bend_only=own_count-n, ref_only=ref_count-n)
    if n:
        a, b = np.array(better), np.array(other)
        delta = a-b
        rng = np.random.default_rng(40623)
        strata = np.array(strata)
        samples = []
        for family in np.unique(strata):
            d = delta[strata == family]
            samples.append(d[rng.integers(len(d), size=(2000, len(d)))])
        low, high = np.quantile(np.median(np.concatenate(samples, axis=1), axis=1), [.025, .975])
        summary.update(bend_median=float(np.median(a)), ref_median=float(np.median(b)),
                       paired_delta_median=float(np.median(delta)), ci_low=float(low), ci_high=float(high),
                       bend_wins=int(np.sum(a < b)), ties=int(np.sum(a == b)))
    return summary


def contrasts(events, forecasts):
    def subsets(rows):
        ix = defaultdict(list)
        for r in rows:
            if r["method"] in PRIMARY:
                for group in ("all", r["group"]):
                    ix[r["split"], group, r["setting"]].append(r)
        return ix

    event_sets, forecast_sets = subsets(events), subsets(forecasts)
    rows = []
    for (split, group, setting), data in event_sets.items():
        pred = forecast_sets[split, group, setting]
        for ref in ("inverse", "velocity", "gradient"):
            for metric in ("matched_k_rel", "T_rel"):
                rows.append(paired(data, metric, ref, group, split, None))
            for fraction in FRACTIONS:
                selected = [r for r in pred if r["horizon"] == fraction]
                rows.append(paired(selected, "relative", ref, group, split, fraction))
    return rows


def seed_summary(summary):
    rows = []
    for split, groups in summary.items():
        for group, conditions in groups.items():
            for setting, methods in conditions.items():
                for method, data in methods.items():
                    if method in PRIMARY:
                        continue
                    metrics = dict(T=data["T_rel"], matched_k=data["matched_k_rel"])
                    for frac, forecast in data["forecasts"].items():
                        metrics["profile_"+frac] = forecast["relative"]
                    for metric, value in metrics.items():
                        rows.append(dict(split=split, group=group, setting=setting, method=method,
                            metric=metric, median=value["median"], p90=value["p90"], valid=value["n"],
                            n=data["n"], correct_first=data["correct_first"]))
    return rows


def plot_metrics(summary, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
    labels = ("All", "Random", "Rival", "Mixture")
    groups = ("all", "random", "rival", "mixture")
    fig, axs = plt.subplots(2, 2, figsize=(10.6, 6.5), layout="constrained")
    for col, setting in enumerate(SETTINGS):
        for i, outcome in enumerate(("k", "profile")):
            ax = axs[i,col]
            metrics = [[summary["locked"][g][setting][m] for g in groups] for m in PRIMARY]
            medians = [[v["matched_k_rel"] if outcome == "k" else
                        v["forecasts"]["0.95"]["relative"] for v in row] for row in metrics]
            vals = np.array([[float("nan") if s["median"] is None else 100*s["median"]
                              for s in row] for row in medians])
            image = ax.imshow(vals, cmap="Blues" if outcome == "k" else "Oranges",
                norm=LogNorm(vmin=.05 if outcome == "k" else 1., vmax=300.), aspect="auto")
            for j in range(len(groups)):
                for r in range(len(PRIMARY)):
                    value, data, stat = vals[r,j], metrics[r][j], medians[r][j]
                    error = f"{value:.2g}%" if np.isfinite(value) else "—"
                    color = "white" if np.isfinite(value) and image.norm(value) > .68 else "#18232a"
                    ax.text(j,r-.12,error,ha="center",va="center",fontsize=11,color=color)
                    ax.text(j,r+.20,f"{stat['n']}/{data['n']}",ha="center",va="center",fontsize=8,color=color)
            ax.set_xticks(range(4),labels=labels)
            ax.set_yticks(range(4),labels=[LABEL[m] for m in PRIMARY])
            head = "Clean" if setting=="clean" else "0.2% noise"
            axis = r"Matched cubic coefficient $k$ error" if outcome=="k" else r"Local profile error at $0.95T_*$"
            ax.set_title(head+"   ·   "+axis,loc="left",fontsize=12)
            ax.tick_params(length=0,pad=5)
            for spine in ax.spines.values():
                spine.set_visible(False)
    fig.suptitle("Locked test: median relative error and eligible trajectories",fontsize=16,weight="bold")
    fig.savefig(path,dpi=175,facecolor="white",bbox_inches="tight")
    plt.close(fig)


def plot_profiles(cases, initials, path):
    """Plot the first ID per fresh family; selection is independent of severity."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    fig, axs = plt.subplots(2,3,figsize=(13,6.7),layout="constrained")
    for col, family in enumerate(GROUPS["locked"]):
        name = min(n for n in cases if n.startswith(family))
        target = oracle(initials[name])[0]
        t = .95*target["T"]
        x = target["foot"] + target["U"]*t + OFFSETS
        truth = field(x,t,initials[name])
        for row, setting in enumerate(SETTINGS):
            ax = axs[row,col]
            ax.plot(OFFSETS, truth, color="#171e28", lw=2.8)
            missing = []
            for m in PRIMARY:
                events = cases[name][setting][m]
                pred = predict(events[0] if events else None, x, t)
                if np.isfinite(pred).all():
                    ax.plot(OFFSETS,pred,color=COLORS[m],ls=STYLES[m],lw=1.75)
                else:
                    missing.append(LABEL[m])
            cond = "Clean" if setting=="clean" else "0.2% noise"
            ax.set_title(f"{name}   ·   {cond}",loc="left",fontsize=12)
            # Preserve the reference scale across noisy/clean examples so a
            # gross branch error does not make the resolved shock look flat.
            pad = .32 * np.ptp(truth)
            limits = truth.min()-pad,truth.max()+pad
            ax.set_ylim(*limits)
            for m in PRIMARY:
                tracks = cases[name][setting][m]
                if tracks:
                    vals = predict(tracks[0],x,t)
                    if np.isfinite(vals).all() and (vals.max()<limits[0] or vals.min()>limits[1]):
                        ax.text(.02,.05+list(PRIMARY).index(m)*.075,LABEL[m]+" outside plot",
                                transform=ax.transAxes,fontsize=7,color=COLORS[m])
            if missing:
                ax.text(.02,.97,"Unavailable: "+", ".join(missing),ha="left",va="top",
                        transform=ax.transAxes,fontsize=7,wrap=True)
            if col==0:
                ax.set_ylabel("Velocity")
            if row==1:
                ax.set_xlabel("Offset from true first characteristic")
            ax.grid(alpha=.15)
            ax.spines[["top","right"]].set_visible(False)
    handles = [Line2D([0],[0],color="#171e28",lw=2.8,label="Reference")]
    handles += [Line2D([0],[0],color=COLORS[m],ls=STYLES[m],label=LABEL[m]) for m in PRIMARY]
    fig.legend(handles=handles,loc="outside lower center",ncol=5,frameon=False)
    fig.suptitle(r"First locked test example from each family at $0.95T_*$",fontsize=16,weight="bold")
    fig.savefig(path,dpi=175,facecolor="white",bbox_inches="tight")
    plt.close(fig)


def evaluate(out):
    preds = out/"predictions.json"
    frozen = json.loads(preds.read_text(encoding="utf-8"))
    freeze = sha256(preds)
    if set(frozen["cases"]) != set(GROUPS):
        raise ValueError("Frozen predictions must include both locked and historical cohorts")
    metadata = {"predictions_sha256":freeze, "provenance":frozen["provenance"], "initials_sha256":{}}
    events, forecasts = [], []
    cohorts = {"locked": out/"locked", "legacy": HERE.parent/"results"}
    for arm in PRIMARY[:3]:
        if sha256(out/arm/"selection.json") != frozen["provenance"]["selection_sha256"][arm]:
            raise ValueError(f"The frozen selector for {arm} differs from the run on disk")
    for split, directory in cohorts.items():
        if sha256(directory/"three_frames.npz") != frozen["provenance"]["observations_sha256"][split]:
            raise ValueError(f"Frozen estimates use a different observation archive for {split}")
        source = directory/"private_initials.json"
        metadata["initials_sha256"][split] = sha256(source)
        initials = json.loads(source.read_text(encoding="utf-8"))
        cases = frozen["cases"][split]
        if set(cases) != set(initials):
            raise ValueError(f"Missing or unexpected case IDs in {split}")
        expected_methods = set(cases[next(iter(cases))]["clean"])
        if not set(PRIMARY).issubset(expected_methods):
            raise ValueError(f"Missing primary arm in {split}")
        for name, conditions in cases.items():
            group = next(g for g in GROUPS[split] if name.startswith(g))
            exact = oracle(initials[name])
            target = exact[0]
            if set(conditions) != set(SETTINGS):
                raise ValueError(f"Missing or unexpected observation setting in {name}")
            ref_fields = []
            for frac in FRACTIONS:
                t = frac*target["T"]
                if not .16 < t < target["T"]:
                    raise ValueError(f"Not a held-out, pre-shock scoring time for {name}")
                x = target["foot"]+t*target["U"]+OFFSETS
                ref_fields.append((frac,t,x,field(x,t,initials[name])))
            for setting, methods in conditions.items():
                if set(methods) != expected_methods:
                    raise ValueError(f"Methods differ within {split}, {name}")
                for method, tracks in methods.items():
                    common = dict(split=split,group=group,case=name,setting=setting,method=method)
                    events.append(matched_event(common,tracks,exact))
                for frac,t,x,truth in ref_fields:
                    transformed = []
                    for method, tracks in methods.items():
                        common = dict(split=split,group=group,case=name,setting=setting,method=method)
                        row = forecast_row(common,tracks,frac,t,x,truth,target)
                        forecasts.append(row)
                        if row["valid"] and method in PRIMARY:
                            transformed.append((row,tracks[0]))
                    fill_collapses(transformed,t,initials[name])
        if split=="locked":
            plot_profiles(cases,initials,out/"locked_profiles.png")
    summary = summarize(events,forecasts)
    matched = contrasts(events,forecasts)
    if sha256(preds) != freeze:
        raise ValueError("Frozen predictions changed during scoring")
    write_table(out/"per_event.csv",events)
    write_table(out/"per_forecast.csv",forecasts)
    write_table(out/"paired.csv",matched)
    seeds = seed_summary(summary)
    if seeds:
        write_table(out/"seed_sensitivity.csv",seeds)
    report = dict(metadata=metadata,splits=summary,
        metric_notes={"units":"Fractions except X_abs. Multiply relative errors and paired deltas by 100 for percent or percentage points.",
            "matched_k_rel":"At reference t1, compare the candidate nearest to the true first material foot if assigned to that root and within 0.25. Includes a detected true branch ranked second. Coverage counts explicit.",
            "k_rel":"Compare the publicly predicted earliest event k to the true earliest k, including wrong branch selections.",
            "relative":"L2(pred-u)/L2(u-U*) on 241 points in the fixed true-first-centered interval +/-0.16. Median conditional on valid forecasts. within_25pct counts successes over the entire cohort.",
            "paired":"Within-IC median of bend error minus comparison error, on paired available cases. 95% percentile CI from 2000 paired IC bootstrap replicates, stratified by family at observed common-support composition. Availability recorded for both methods.",
            "collapse":"Relative L2 of rescaled reference profile against universal cubic on [-1,1], using the operational first prediction's chart; reported for primary arms only."})
    (out/"scores.json").write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")
    plot_metrics(summary,out/"locked_metrics.png")
    print(f"Scored {len(events)} events, {len(forecasts)} profiles; frozen SHA256 {freeze}",flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=HERE/"results")
    evaluate(parser.parse_args().out)
