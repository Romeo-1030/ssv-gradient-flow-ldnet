"""Inspect both compression fronts of a fixed noisy example after blind scoring."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import torch

from evaluate import (COLORS, HERE, LABELS, METHODS, OFFSETS, PARENT, STYLES,
                      field, predict_batch, read_frozen, read_inputs, reference, sha)


CASE, CONDITION, FRACTION = "rival000", "noisy", .95


def draw(out):
    torch.set_num_threads(1)
    scores = json.loads((out / "scores.json").read_bytes())
    models, freeze = read_frozen(out)
    if freeze != scores["frozen_sha256"]:
        raise ValueError("The figure and scores must use the same frozen weights")
    private = PARENT / "formal_ssv" / "results" / "locked" / "private_initials.json"
    if sha(private) != scores["private_initials_sha256"]:
        raise ValueError("The reference IC differs from the scored archive")
    ids, settings, frames, charts, initials = read_inputs(out, private)
    i = list(zip(ids, settings)).index((CASE, CONDITION))
    track = charts[i].numpy()
    if not np.all(track[:, 0] > .5):
        raise ValueError(f"{CASE} does not have two detected fronts")

    # Oracle is used only to set the evaluation time, reference and zoom boxes.
    events = reference.oracle(initials[CASE])
    if len(events) != 2:
        raise ValueError(f"Expected two reference compression branches for {CASE}")
    t = FRACTION * events[0]["T"]
    ref_centres = np.array([e["foot"] + t*e["U"] for e in events])
    fit_centres = track[:, 1] + t*track[:, 2]
    full = np.linspace(-6., 6., 2049)
    left_to_right = np.argsort(ref_centres)
    xs = [full, *(ref_centres[j]+OFFSETS for j in left_to_right)]
    joined = np.concatenate(xs)
    q = torch.tensor(joined[None], dtype=torch.float32)
    with torch.inference_mode():
        preds = predict_batch(models, frames[i:i+1], charts[i:i+1],
                              torch.tensor([t], dtype=torch.float32), q)
    values = {"reference":field(joined, t, initials[CASE]),
              **{m:preds[m][0] for m in METHODS}}
    curves = {k:np.split(y, [len(full),len(full)+len(OFFSETS)]) for k,y in values.items()}
    fig = plt.figure(figsize=(11.7,7.1),layout="constrained")
    gs = fig.add_gridspec(2,2,height_ratios=[1.05,1.])
    axes = [fig.add_subplot(gs[0,:]),fig.add_subplot(gs[1,0]),fig.add_subplot(gs[1,1])]
    marker_color = "#68787d"
    for j,(ax,x) in enumerate(zip(axes,xs)):
        ax.plot(x,curves["reference"][j],color="#172127",lw=2.8)
        for m in METHODS:
            ax.plot(x,curves[m][j],color=COLORS[m],ls=STYLES[m],lw=1.75)
        ax.set_xlim(float(x[0]),float(x[-1]))
        ax.set_xlabel("Physical position  x")
        ax.set_ylabel("Velocity")
        ax.grid(alpha=.16)
        ax.spines[["top","right"]].set_visible(False)
    wide = axes[0]
    wide.set_title(rf"{CASE}   ·   0.2% noise   ·   $t=0.95T_*={t:.4f}$",
                   loc="left",fontsize=12,pad=7)
    for j,c in enumerate(ref_centres):
        wide.axvspan(c-.16,c+.16,color="#476c83",alpha=.10,zorder=-1)
    for j,c in enumerate(fit_centres):
        wide.axvline(c,color=marker_color,lw=1,alpha=.7)
        wide.text(c,.945,f"  Predicted #{j+1}",transform=wide.get_xaxis_transform(),
                  ha="left",va="top",fontsize=9,color="#334d58")
    for j,ax in zip(left_to_right,axes[1:]):
        event = events[j]
        # Association here is a display annotation. Predictions above are global physical fields.
        m = int(np.argmin(abs(track[:, 1]-event["foot"])))
        title = "True first compression" if j==0 else "Competing compression"
        ax.set_title(title,loc="left",fontsize=12,weight="bold",pad=19)
        ax.text(0,1.015,
                rf"Reference $T={event['T']:.5f}$   ·   predicted #{m+1}, $\hat T={track[m,3]:.5f}$",
                ha="left",va="bottom",fontsize=9,transform=ax.transAxes,color="#3e4956")
        ax.axvline(fit_centres[m],color=marker_color,lw=1)
    handles = [Line2D([],[],color="#172127",lw=2.8,label="Reference")]
    handles.extend(Line2D([],[],color=COLORS[m],ls=STYLES[m],lw=1.8,label=LABELS[m]) for m in METHODS)
    fig.legend(handles=handles,loc="outside lower center",ncol=4,frameon=False)
    fig.suptitle("Both compression fronts before the first shock",fontsize=17,weight="bold")
    output = out/"two_fronts_noisy.png"
    fig.savefig(output,dpi=170,facecolor="white")
    plt.close(fig)
    print(f"Saved {output}; predicted times {track[:,3].tolist()}, true times {[e['T'] for e in events]}",flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE/"results")
    draw(parser.parse_args().out)
