"""Post-freeze Burgers test evaluation. No oracle output is used by a trainer."""
from pathlib import Path
import argparse
import hashlib
import json
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE.parent))
from evaluate import CANONICAL, OFFSETS, Z, oracle, stats, write_table
from observations import field
from model_predict import predict, scales


METHODS = ("joint_signed", "joint_nonnegative", "joint_positive", "time_only", "affine_shared",
           "affine_local", "gradient")
SETTINGS = ("clean", "noisy")
GROUP_SIZE = {"random": 48, "rival": 16, "release": 24}
HORIZONS = ("fixed", "0.85", "0.95")
LABELS = ("Joint signed", "Joint nonnegative", "Joint positive", "Time only", "Affine shared",
          "Affine per branch", "Gradient")


def finite(value):
    return value is not None and np.isfinite(value)


def auxiliary_zero(event):
    if event["kind"] == "joint" and event["gamma"] < 0:
        return event["t1"] - 1/event["gamma"]
    return None


def event_row(common, tracks, exact):
    target = exact[0]
    row = dict(**common, oracle_branches=len(exact), T_true=target["T"],
               X_true=target["X"], finite_T=False, correct_first=False,
               tracks=len(tracks), first_in_candidates=False, reachable_T=False)
    if not tracks:
        return row
    viable_feet = [c["x0"] for c in tracks if finite(c.get("T")) and finite(c.get("x0"))]
    row["first_in_candidates"] = any(abs(f-target["foot"])<=0.25 for f in viable_feet)
    pred = tracks[0]
    t_hat = pred.get("T")
    x_hat = pred.get("X")
    foot = pred.get("x0")
    row.update(gamma=pred.get("gamma"), T_hat=t_hat, X_hat=x_hat, foot_hat=foot)
    if finite(pred.get("k")):
        row.update(k_hat=pred["k"], k_rel=abs(pred["k"]/target["k"]-1))
    if finite(pred.get("U")):
        row["U_abs"] = abs(pred["U"]-target["U"])
    if finite(t_hat):
        extra_zero = auxiliary_zero(pred)
        row.update(finite_T=True, T_rel=abs(t_hat/target["T"]-1), auxiliary_zero=extra_zero,
                   reachable_T=bool(extra_zero is None or extra_zero>t_hat))
        if finite(x_hat):
            row["X_abs"] = abs(x_hat-target["X"])
        if finite(foot):
            distances = np.abs([e["foot"]-foot for e in exact])
            row["correct_first"] = bool(np.argmin(distances)==0 and distances[0] <= 0.25)
    return row


def profile_row(common, event, h, t, x, truth, level, params):
    row = dict(**common, horizon=h, t=t, valid=False, collapse_valid=False)
    if not event:
        return dict(row, status="missing")
    extra_zero = auxiliary_zero(event)
    if extra_zero is not None and t>=extra_zero and extra_zero<=event["T"]:
        return dict(row, status="aux_expired")
    if finite(event.get("T")) and t >= event["T"]:
        return dict(row, status="expired")
    estimate = np.asarray(predict(event, x, t), dtype=float)
    if not np.isfinite(estimate).all():
        return dict(row, status="invalid_forecast")
    if estimate.shape != truth.shape:
        raise ValueError(f"Forecast has shape {estimate.shape}, expected {truth.shape}")
    relative = float(np.linalg.norm(estimate-truth)/np.linalg.norm(truth-level))
    if not np.isfinite(relative):
        raise ValueError("Nonfinite norm for finite local forecast")
    row.update(valid=True, status="ok", relative=relative)
    if h != "fixed" and event["kind"] in ("joint","gradient"):
        center, width, amplitude = scales(event,t)
        normalized = (field(center+width*Z,t,params)-event["U"])/amplitude
        row.update(collapse_valid=True, collapse=float(np.linalg.norm(normalized-CANONICAL) /
                                                       np.linalg.norm(CANONICAL)))
    return row


def summarize(event_rows, forecast_rows):
    summary = {}
    for group in GROUP_SIZE:
        summary[group] = {}
        for setting in SETTINGS:
            summary[group][setting] = {}
            for method in METHODS:
                def keep(r):
                    return r["group"]==group and r["setting"]==setting and r["method"]==method
                events = [r for r in event_rows if keep(r)]
                forecasts = [r for r in forecast_rows if keep(r)]
                if len(events) != GROUP_SIZE[group]:
                    raise ValueError(f"Incomplete test group {group} {setting} {method}")
                details = dict(n=len(events), finite_T=sum(r["finite_T"] for r in events),
                               reachable_T=sum(r["reachable_T"] for r in events),
                               correct_first=sum(r["correct_first"] for r in events),
                               first_in_candidates=sum(r["first_in_candidates"] for r in events),
                               T_rel=stats(events, "T_rel"), X_abs=stats(events, "X_abs"),
                               k_rel=stats(events, "k_rel"), U_abs=stats(events, "U_abs"))
                details["forecast"] = {}
                for h in HORIZONS:
                    rows = [r for r in forecasts if r["horizon"]==h]
                    freq = {s: sum(r["status"]==s for r in rows)
                            for s in ("ok", "expired", "aux_expired", "invalid_forecast", "missing")}
                    if sum(freq.values()) != len(events):
                        raise ValueError("Every test sample needs a forecast or recorded failure")
                    details["forecast"][h] = dict(n=len(rows), valid=freq["ok"],
                        coverage=freq["ok"]/len(rows), status=freq, relative=stats(rows, "relative"))
                    eligible = method not in ("affine_local","affine_shared") and h!="fixed"
                    if eligible:
                        valid_collapse = sum(r["collapse_valid"] for r in rows)
                        details["forecast"][h].update(collapse_valid=valid_collapse,
                            collapse_coverage=valid_collapse/len(rows),collapse=stats(rows,"collapse"))
                summary[group][setting][method] = details
            signed = {(r["case"],r["horizon"]): r for r in forecast_rows if
                      r["group"]==group and r["setting"]==setting and
                      r["method"]=="joint_signed" and r["valid"]}
            for method in METHODS:
                for h in HORIZONS:
                    pairs = [(signed[r["case"],h]["relative"], r["relative"])
                             for r in forecast_rows if r["group"]==group and
                             r["setting"]==setting and r["method"]==method and
                             r["horizon"]==h and r["valid"] and (r["case"],h) in signed]
                    arr = np.asarray(pairs).reshape(-1,2)
                    common = {"n": len(arr)}
                    if len(arr):
                        med = np.median(arr,axis=0)
                        common.update(signed_median=float(med[0]),method_median=float(med[1]),
                                      signed_wins=int(np.sum(arr[:,0] < arr[:,1])))
                    summary[group][setting][method]["forecast"][h]["paired_with_joint_signed"] = common
    return summary


def plot_coverage(summary, path):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.colors import LogNorm

    columns = [(g,s) for g in GROUP_SIZE for s in SETTINGS]
    labels = ("Random\nclean","Random\nnoisy","Rivals\nclean","Rivals\nnoisy",
              "Release\nclean","Release\nnoisy")
    values = [[summary[g][s][method]["forecast"]["0.95"] for g,s in columns]
              for method in METHODS]
    coverage = np.array([[v["coverage"] for v in row] for row in values])
    errors = np.array([[100*v["relative"]["median"] if v["valid"] else np.nan for v in row]
                       for row in values])
    valid_text = [[f'{v["valid"]}/{v["n"]}' for v in row] for row in values]
    err_text = [["—" if not np.isfinite(v) else f"{v:.1f}%" for v in row] for row in errors]
    fig, axs = plt.subplots(1, 2, figsize=(12.4,4.4), layout="constrained")
    panels = (
        (coverage, valid_text, "Forecasts available / all trajectories", "Blues", None),
        (errors, err_text, "Median local error among available forecasts", "Oranges", LogNorm(vmin=1.,vmax=300.)),
    )
    for ax, (matrix, labels2, title, cmap, norm) in zip(axs, panels):
        kwargs = {"vmin": 0., "vmax": 1.} if norm is None else {"norm": norm}
        im = ax.imshow(matrix, cmap=cmap, aspect="auto", **kwargs)
        for i,row in enumerate(labels2):
            for j,txt in enumerate(row):
                v = matrix[i,j]
                color = "white" if np.isfinite(v) and im.norm(v) > .72 else "#172836"
                ax.text(j,i,txt,ha="center",va="center",color=color,fontsize=9)
        ax.set_xticks(np.arange(len(columns)), labels=labels)
        ax.set_yticks(np.arange(len(METHODS)), labels=LABELS)
        ax.tick_params(axis="both",length=0,labelsize=9,pad=6)
        ax.set_title(title,fontsize=12,pad=14)
        for col in (1.5,3.5):
            ax.axvline(col, color="white", lw=2)
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.suptitle(r"Pre-shock local forecasts at $0.95T_*$", fontsize=16, weight="bold")
    fig.savefig(path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_selection(selection, path):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    entries = sorted((float(g),float(v)) for g,v in selection["joint_validation"].items()
                     if finite(v))
    x, y = np.array(entries).T
    index = np.arange(len(x))
    winner = int(np.argmin(np.abs(x-selection["joint_signed"])))
    fig, ax = plt.subplots(figsize=(8.7,3.5),layout="constrained")
    ax.plot(index,100*y,color="#276889",lw=1.8,marker="o",ms=4)
    ax.scatter(winner,100*y[winner],color="#b24823",s=62,zorder=3,
               label=f"Selected $\\gamma$ = {x[winner]:g}")
    ax.set_xticks(index,labels=[f"{v:g}" for v in x],rotation=30)
    ax.set_xlabel(r"Dictionary candidate $\gamma$ (inverse physical time)")
    ax.set_ylabel("Third-frame validation error (%)")
    ax.set_title("Early-frame validation of the joint SSV",loc="left",fontsize=14)
    ax.spines[["top","right"]].set_visible(False)
    ax.grid(axis="y",alpha=.2)
    if np.min(y)>0 and np.max(y)/np.min(y)>10:
        ax.set_yscale("log")
    ax.legend(frameon=False)
    fig.savefig(path,dpi=180,bbox_inches="tight",facecolor="white")
    plt.close(fig)


def plot_example(records, params, path):
    """Illustrate the predeclared first random test case, even if a clock expires."""
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    target = oracle(params)[0]
    t = .85*target["T"]
    x = target["foot"]+target["U"]*t+OFFSETS
    fig, (physical, core) = plt.subplots(1,2,figsize=(10,4),layout="constrained")
    physical.plot(OFFSETS,field(x,t,params),color="#151d24",lw=3,label="Reference")
    for method,label,color,style in (
            ("joint_signed","Trained joint","#087766","--"),
            ("affine_local","Local affine","#b06a31","-."),
            ("gradient","Gradient","#72659a",":")):
        event = records[method][0] if records[method] else None
        values = predict(event,x,t)
        if not np.isfinite(values).all():
            label += " (expired/unavailable)"
        physical.plot(OFFSETS,values,color=color,linestyle=style,lw=2.3,label=label)
    physical.set(xlabel=r"Offset from true first characteristic $x-x_c^*(t)$",
                 ylabel="Velocity", title=r"Held-out physical field at $0.85T_*$")
    core.plot(Z,CANONICAL,"k-",lw=2.7,label="Universal cubic")
    if records["joint_signed"]:
        event = records["joint_signed"][0]
        for f,color,style in ((.85,"#087766","--"),(.95,"#c36b35","-.")):
            t = f*target["T"]
            axes = scales(event,t)
            label = f"$t={f:g} T_*$"
            if axes is None:
                core.plot([],[],color=color,ls=style,label=label+" (expired)")
                continue
            center,width,amp = axes
            actual = (field(center+width*Z,t,params)-event["U"])/amp
            core.plot(Z,actual,color=color,ls=style,lw=2.1,label=label)
    core.set(xlabel=r"Predicted similarity coordinate $z$",ylabel="Scaled reference velocity",
             title="Collapse in the learned joint chart")
    for ax in (physical,core):
        ax.legend(frameon=False,fontsize=9)
        ax.grid(alpha=.15)
        ax.spines[["top","right"]].set_visible(False)
    fig.suptitle("Random test case 00 · clean three-frame input",fontsize=14)
    fig.savefig(path,dpi=180,bbox_inches="tight",facecolor="white")
    plt.close(fig)


def score(results, data_dir):
    fit_path = results/"predictions.json"
    raw = fit_path.read_bytes()
    checksum = hashlib.sha256(raw).hexdigest()
    frozen = json.loads(raw)
    cases = frozen["cases"]
    provenance = frozen["provenance"]
    selection_raw = (results/"selection.json").read_bytes()
    if hashlib.sha256(selection_raw).hexdigest()!=provenance["selection_sha256"]:
        raise ValueError("Frozen predictions refer to a different dictionary selection")
    if hashlib.sha256((data_dir/"three_frames.npz").read_bytes()).hexdigest()!=provenance["observations_sha256"]:
        raise ValueError("Frozen predictions refer to a different test archive")
    params = json.loads((data_dir/"private_initials.json").read_text(encoding="utf-8"))
    if set(cases) != set(params):
        raise ValueError("Predictions must specify all and only the 88 held-out ICs")
    events, forecasts = [], []
    for name, records in cases.items():
        group = next(g for g in GROUP_SIZE if name.startswith(g))
        exact = oracle(params[name])
        target = exact[0]
        truth_fields = {}
        for h in HORIZONS:
            t = .28 if h=="fixed" else float(h)*target["T"]
            if not .16 < t < target["T"]:
                raise ValueError("Evaluation horizon is not a held-out pre-shock time")
            x = target["foot"]+t*target["U"]+OFFSETS
            truth_fields[h] = (t,x,field(x,t,params[name]))
        for setting in SETTINGS:
            for method in METHODS:
                common = dict(case=name, group=group, setting=setting, method=method)
                tracks = records[setting][method]
                if not isinstance(tracks,list):
                    raise ValueError(f"Expected ranked list of candidate branches: {name}, {setting}, {method}")
                pred = tracks[0] if tracks else None
                events.append(event_row(common, tracks, exact))
                for h, (t,x,truth) in truth_fields.items():
                    forecasts.append(profile_row(common,pred,h,t,x,truth,target["U"],params[name]))
    summary = summarize(events, forecasts)
    result = dict(frozen_sha256=checksum, metrics="Relative L2 on fixed physical halfwidth 0.16, normalized by local background-subtracted truth L2. Conditional medians exclude invalid predictions; coverage uses every case.", groups=summary)
    if hashlib.sha256(fit_path.read_bytes()).hexdigest()!=checksum:
        raise ValueError("Frozen predictions changed during scoring")
    write_table(results/"per_event.csv", events)
    write_table(results/"per_forecast.csv", forecasts)
    (results/"scores.json").write_text(json.dumps(result,indent=2,allow_nan=False),encoding="utf-8")
    plot_coverage(summary,results/"forecast_coverage.png")
    plot_selection(json.loads(selection_raw),results/"gamma_validation.png")
    plot_example(cases["random00"]["clean"],params["random00"],results/"learned_chart.png")
    print(f"Scored {len(events)} event records and {len(forecasts)} forecasts; SHA256={checksum}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results",type=Path,default=HERE/"results")
    parser.add_argument("--data-dir",type=Path,default=HERE.parent/"results")
    args = parser.parse_args()
    score(args.results,args.data_dir)
