"""Score archived forecasts. This is the only stage that constructs an oracle."""
import argparse
import csv
import gzip
import json
from pathlib import Path

import numpy as np

from baselines import predict_baseline
from chart import cubic_profile
from estimate import chart_scales, digest, local_forecast
from observations import field, initial


METHODS = ("heat", "heat_fitted", "background", "cubic")
FRACTIONS = (0.50, 0.70, 0.85, 0.95)
FIXED_TIME = 0.28
OFFSETS = np.linspace(-0.16, 0.16, 241)
Z = np.linspace(-1.0, 1.0, 201)
CANONICAL = cubic_profile(Z)


def oracle(params):
    # Outside all centers +/- widths, u0'' is positive term by term; no
    # negative-slope minimum can be missed at infinity. Roots of u0'' from
    # minus to plus are local extrema of compression, not post-shock events.
    lower = min(c - w for _, c, w in params) - 0.1
    upper = max(c + w for _, c, w in params) + 0.1
    probe = np.linspace(lower, upper, 8193)
    bend = initial(probe, params, 2)
    indices = np.flatnonzero((bend[:-1] <= 0) & (bend[1:] > 0))
    events = []
    for i in indices:
        a, b = probe[i:i + 2]
        for _ in range(52):
            mid = (a + b) / 2
            if initial(mid, params, 2) <= 0:
                a = mid
            else:
                b = mid
        foot = float((a + b) / 2)
        m = float(initial(foot, params, 1))
        if m >= 0:
            continue
        T = -1 / m
        U = float(initial(foot, params))
        k = float(initial(foot, params, 3) / (6 * m**4))
        events.append(dict(foot=foot, T=T, U=U, X=foot + T * U, k=k))
    if not events:
        raise ValueError("Expected an interior compressive event")
    return sorted(events, key=lambda e: e["T"])


def stats(rows, key):
    vals = np.array([r[key] for r in rows if r.get(key) is not None], dtype=float)
    if len(vals) == 0:
        return dict(n=0, median=None, p90=None)
    if not np.isfinite(vals).all():
        raise ValueError(f"Nonfinite score {key}")
    return dict(n=len(vals), median=float(np.median(vals)), p90=float(np.quantile(vals, .9)))


def write_table(path, rows):
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def event_scores(name, setting, charts, exact, times):
    target = exact[0]
    result = dict(case=name, setting=setting, n_oracle=len(exact), n_fit=len(charts),
                  T_true=target["T"], X_true=target["X"], correct_first=False)
    if not charts:
        return result
    ch = charts[0]
    foot = ch["X"] - ch["T"] * ch["U"]
    distances = np.array([abs(foot - e["foot"]) for e in exact])
    matched = int(np.argmin(distances))
    # Compare material origins so time and drift errors do not relabel a flank.
    correct = matched == 0 and distances[matched] <= 0.25
    result.update(correct_first=bool(correct), T_fit=ch["T"], X_fit=ch["X"],
                  T_rel=abs(ch["T"]/target["T"] - 1), X_abs=abs(ch["X"] - target["X"]),
                  U_abs=abs(ch["U"] - target["U"]), k_rel=abs(ch["k"]/target["k"] - 1),
                  single_T_rel=abs((times[0] - 1/ch["slopes"][0])/target["T"] - 1))
    # A diagnostic only: infer exponents from measured first and third
    # derivatives, conditional on T_hat and the assumption of a stationary core.
    log_remaining = np.log(ch["T"] - times)
    p = np.polyfit(log_remaining, np.log(-np.array(ch["slopes"])), 1)[0]
    q = np.polyfit(log_remaining, np.log(ch["thirds"]), 1)[0]
    result.update(alpha_diagnostic=float((p-q)/2), beta_diagnostic=float((3*p-q)/2))
    if len(exact) > 1:
        result["true_relative_gap"] = exact[1]["T"]/target["T"] - 1
    if len(charts) > 1:
        result["fit_relative_gap"] = charts[1]["T"]/ch["T"] - 1
        per_frame = [times - 1/np.array(c["slopes"]) for c in charts]
        result["clock_ranges_overlap"] = bool(max(v.min() for v in per_frame)
                                              <= min(v.max() for v in per_frame))
    feet = [c["X"] - c["T"] * c["U"] for c in charts]
    result["first_in_candidates"] = min(abs(f - target["foot"]) for f in feet) <= 0.25
    return result


def relative(delta, reference):
    return float(np.linalg.norm(delta) / np.linalg.norm(reference))


def score_profiles(name, record, e, params, t, tag, demo):
    truth = field(e["foot"] + t * e["U"] + OFFSETS, t, params)
    xq = e["foot"] + t * e["U"] + OFFSETS
    row = dict(case=name, horizon=tag, t=t)
    if not record["charts"]:
        return row, None
    ch = record["charts"][0]
    preds = {}
    for method in METHODS[:-1]:
        preds[method] = predict_baseline(method, record["baselines"][method], xq, t)
    if t < ch["T"]:
        preds["cubic"] = local_forecast(ch, xq, t)
    for method, pred in preds.items():
        row[method] = relative(pred-truth, truth-e["U"])
    if "cubic" not in preds:
        return row, None
    center, width, amplitude = chart_scales(ch, t)
    centered = field(center + width * Z, t, params) - ch["U"]
    scaled = centered / amplitude
    row.update(collapse=relative(scaled-CANONICAL, CANONICAL),
               core_halfwidth=width, core_amplitude=amplitude)
    curves = None
    if demo:
        curves = dict(local_u=centered, offsets=width*Z, scaled=scaled, truth=truth,
                      forecasts=np.stack([preds[m] for m in METHODS]))
    return row, curves


def score(out):
    fit_file = out / "frozen_fits.json.gz"
    fit_hash = digest(fit_file)
    frozen = json.loads(gzip.decompress(fit_file.read_bytes()))
    obs_path = out / "three_frames.npz"
    if digest(obs_path) != frozen["input_sha256"]:
        raise ValueError("Frozen predictions refer to a different observation archive")
    cases = frozen["cases"]
    # Representative example chosen before opening the oracle or any scores.
    demo = next(n for n,r in cases.items() if n.startswith("random") and len(r["clean"]["charts"]) == 2)
    params = json.loads((out / "private_initials.json").read_text(encoding="utf-8"))
    with np.load(obs_path) as obs:
        x, times = obs["x"], obs["times"]
        demo_obs = obs["frames"][obs["ids"].tolist().index(demo)]
    events, event_rows, profiles, stress_rows, demo_curves = [], [], [], [], []
    for n, settings in cases.items():
        exact = oracle(params[n])
        e = exact[0]
        for j, item in enumerate(exact):
            events.append(dict(case=n, rank=j+1, **item))
        for setting, record in settings.items():
            event_rows.append(event_scores(n, setting, record["charts"], exact, times))
        for fraction in (*FRACTIONS, None):
            t = FIXED_TIME if fraction is None else fraction*e["T"]
            if not times[-1] < t < e["T"]:
                raise ValueError(f"Horizon is not held out and pre-shock for {n} at {t}")
            tag = "fixed" if fraction is None else str(fraction)
            row, curves = score_profiles(n, settings["clean"], e, params[n], t, tag, n == demo)
            profiles.append(row)
            if n == demo and fraction is not None:
                demo_curves.append(curves)
            if fraction in (0.85, 0.95):
                xq = e["foot"] + t * e["U"] + OFFSETS
                truth = field(xq, t, params[n])
                for setting, rec in settings.items():
                    r = dict(case=n, setting=setting, horizon=tag, valid=False)
                    if rec["charts"] and t < rec["charts"][0]["T"]:
                        ch = rec["charts"][0]
                        center, width, amplitude = chart_scales(ch, t)
                        v = (field(center + width*Z, t, params[n])-ch["U"])/amplitude
                        r.update(valid=True, collapse=relative(v-CANONICAL, CANONICAL),
                                 cubic=relative(local_forecast(ch, xq, t)-truth, truth-e["U"]))
                    stress_rows.append(r)

    summary = {"input_sha256": digest(obs_path), "frozen_sha256": fit_hash,
               "demo": demo, "methods": METHODS, "event": {}, "profile": {},
               "baseline": {}, "sensitivity": {}}
    for group in ("random", "rival", "release"):
        by_setting, by_horizon = {}, {}
        for setting in frozen["settings"]:
            group_rows = [r for r in event_rows if r["case"].startswith(group) and r["setting"] == setting]
            metrics = ("T_rel", "X_abs", "U_abs", "k_rel", "single_T_rel",
                       "alpha_diagnostic", "beta_diagnostic", "true_relative_gap")
            by_setting[setting] = {m: stats(group_rows, m) for m in metrics}
            by_setting[setting].update(
                n=len(group_rows), covered=sum(r["n_fit"] > 0 for r in group_rows),
                correct=sum(r["correct_first"] for r in group_rows),
                first_retained=sum(r.get("first_in_candidates", False) for r in group_rows),
                overlap=sum(r.get("clock_ranges_overlap", False) for r in group_rows),
                true_two=sum(r["n_oracle"] == 2 for r in group_rows),
                fit_two=sum(r["n_fit"] == 2 for r in group_rows))
        for tag in [str(f) for f in FRACTIONS] + ["fixed"]:
            group_rows = [r for r in profiles if r["case"].startswith(group) and r["horizon"] == tag]
            by_horizon[tag] = {m: stats(group_rows, m) for m in (*METHODS, "collapse", "core_halfwidth")}
        summary["event"][group] = by_setting
        summary["profile"][group] = by_horizon
        summary["sensitivity"][group] = {
            s: {h: {m: stats([r for r in stress_rows if r["case"].startswith(group) and
                              r["setting"]==s and r["horizon"]==h], m)
                    for m in ("cubic", "collapse")} for h in ("0.85", "0.95")}
            for s in frozen["settings"]}
        rows = []
        for n, s in cases.items():
            if n.startswith(group) and "baselines" in s["clean"]:
                b = s["clean"]["baselines"]
                rows.append(dict(gamma=b["heat_fitted"]["gamma"],
                                 condition=np.median(b["background"]["log_scale_jacobian_condition"])))
        summary["baseline"][group] = {m: stats(rows, m) for m in ("gamma", "condition")}

    demo_charts = cases[demo]["clean"]["charts"]
    p = summary["profile"]["random"]
    e_demo = next(e for e in events if e["case"]==demo and e["rank"]==1)
    demo_index = FRACTIONS.index(0.85)
    np.savez_compressed(out/"plot_data.npz", x=x, times=times, obs=demo_obs,
        centers=[c["centers"] for c in demo_charts], q=OFFSETS, truth=demo_curves[demo_index]["truth"],
        forecasts=demo_curves[demo_index]["forecasts"], t_demo=e_demo["T"]*.85, fractions=FRACTIONS,
        error_medians=[[p[str(f)][m]["median"] for f in FRACTIONS] for m in METHODS],
        offsets=[c["offsets"] for c in demo_curves], local_u=[c["local_u"] for c in demo_curves],
        z=Z, scaled=[c["scaled"] for c in demo_curves], universal=CANONICAL, case_id=demo,
        collapse_medians=[p[str(f)]["collapse"]["median"] for f in FRACTIONS],
        collapse_p90=[p[str(f)]["collapse"]["p90"] for f in FRACTIONS])
    write_table(out/"events.csv", event_rows)
    write_table(out/"oracle_branches.csv", events)
    write_table(out/"profiles.csv", profiles)
    write_table(out/"sensitivity.csv", stress_rows)
    if digest(fit_file) != fit_hash:
        raise ValueError("Scoring modified the frozen fits")
    (out/"summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    print(f"Scored {len(events)} candidate folds, {len(event_rows)} fits, {len(profiles)} held-out fields. Demo {demo}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent/"results")
    score(parser.parse_args().out)
