"""Plot true pre-shock fields in a frozen, three-observation velocity+bend chart."""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from evaluate_formal import CANONICAL, Z, field, oracle, scales


CASE = "random000"
HORIZONS = (.55, .75, .85, .95)
COLORS = ("#2776a3", "#078674", "#cd7327", "#a23f6b")
STYLES = ("solid", (0, (6, 2)), (0, (2, 2)), (0, (5, 2, 1, 2)))


def checked_json(path, expected):
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != expected:
        raise ValueError(f"Frozen evaluation fingerprint mismatch for {path.name}")
    return json.loads(content)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path(__file__).parent / "results")
    run = parser.parse_args().out
    meta = json.loads((run / "scores.json").read_text())["metadata"]
    predictions = checked_json(run / "predictions.json", meta["predictions_sha256"])
    initials = checked_json(run / "locked" / "private_initials.json", meta["initials_sha256"]["locked"])
    params = initials[CASE]
    true_t = oracle(params)[0]["T"]
    cases = predictions["cases"]["locked"][CASE]
    fig, axes = plt.subplots(2, 2, figsize=(10.8, 6.2), sharex=True, sharey="row",
                             gridspec_kw={"height_ratios": [2, 1.05]})
    fig.subplots_adjust(left=.09, right=.975, bottom=.15, top=.76, hspace=.12, wspace=.10)
    fig.suptitle("Pre-shock profile collapse in the learned chart", x=.09, y=.975,
                 ha="left", fontsize=17, weight="bold")
    fig.text(.09, .885, f"Locked test  /  {CASE}   ·   Velocity + bend   ·   "
             f"True shock time {true_t:.4f}", fontsize=11)
    handles = [Line2D([], [], color="#222222", lw=2.2, label="Canonical cubic")]
    handles.extend(Line2D([], [], color=c, ls=ls, lw=2, label=rf"${frac:.2f}T_*$")
                   for frac, c, ls in zip(HORIZONS, COLORS, STYLES))
    fig.legend(handles=handles, ncol=5, frameon=False, loc="upper right", bbox_to_anchor=(.987,.87),
               columnspacing=1.3, fontsize=9.5)
    for col, (setting, label) in enumerate((("clean", "Clean early frames"), ("noisy", "0.2% noise on early frames"))):
        profile, residual = axes[:, col]
        events = cases[setting]["velocity_bend"]
        event = events[0] if events else None
        profile.plot(Z, CANONICAL, color="#222222", lw=2.4, alpha=.9)
        residual.axhline(0, color="#222222", lw=.85)
        profile.set_title(label + (rf"    $\hat T={event['T']:.4f}$" if event else ""),
                          fontsize=11, loc="left", pad=7)
        invalid = []
        for frac, color, style in zip(HORIZONS, COLORS, STYLES):
            t = frac * true_t
            chart = scales(event, t) if event else None
            if chart is None:
                invalid.append(f"{frac:.2f}")
                continue
            center, width, amplitude = chart
            v = (field(center + width * Z, t, params) - event["U"]) / amplitude
            difference = v - CANONICAL
            error = np.linalg.norm(difference) / np.linalg.norm(CANONICAL)
            print(f"{CASE} {setting} t/T*={frac:.2f} true_t={true_t:.6f} "
                  f"fitted_T={event['T']:.6f} relative_collapse_error={error:.6f}")
            profile.plot(Z, v, color=color, ls=style, lw=1.65)
            residual.plot(Z, difference, color=color, ls=style, lw=1.85)
        status = "Chart valid at all four times"
        if invalid:
            status = "Chart unavailable at " + ", ".join(invalid) + r" $T_*$"
        profile.text(.96, .94, status, transform=profile.transAxes, fontsize=8.6,
                     ha="right", va="top", color="#34414b", bbox=dict(facecolor="white", alpha=.9, edgecolor="none"))
        residual.set_xlabel(r"Chart position  $\xi=(x-\hat x_c)/\hat L$")
        for ax in (profile, residual):
            ax.spines[["top","right"]].set_visible(False)
            ax.grid(axis="y", alpha=.20)
            ax.set_xlim(-1, 1)
    axes[0, 0].set_ylabel(r"Rescaled reference  $(u-\hat U)/\hat A$")
    axes[1, 0].set_ylabel("Reference minus cubic")
    fig.text(.09,.025,r"Each colored curve is a characteristic reference solution at the indicated fraction of $T_*$.  "
             r"The black curve solves $\xi=-V-V^3$.", fontsize=9, color="#34414b")
    path = run / "locked_collapse.png"
    fig.savefig(path, dpi=170, facecolor="white")
    plt.close(fig)
    print(path)


if __name__ == "__main__":
    main()
