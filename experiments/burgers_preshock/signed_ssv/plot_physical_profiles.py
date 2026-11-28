"""Plot two frozen forecasts selected by proximity to the 0.95 T* group medians."""
import csv
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from evaluate import OFFSETS, oracle
from observations import field
from model_predict import predict


def median_example(scores, group):
    valid = [r for r in scores if r["group"] == group and r["horizon"] == "0.95"]
    values = np.array([float(r["relative"]) for r in valid])
    median = np.median(values)
    distances = np.abs(values - median)
    return min(r["case"] for r, d in zip(valid, distances)
               if np.isclose(d, distances.min(), rtol=0, atol=1e-12))


def main():
    results = HERE / "results"
    with (results / "per_forecast.csv").open() as f:
        scores = [r for r in csv.DictReader(f) if r["setting"] == "clean"
                  and r["method"] == "joint_signed" and r["valid"] == "True"]
    with (results / "predictions.json").open() as f:
        forecasts = json.load(f)["cases"]
    with (HERE.parent / "results/private_initials.json").open() as f:
        initials = json.load(f)
    fonts = {font.name for font in font_manager.fontManager.ttflist}
    cjk = next((name for name in ("Microsoft YaHei", "Noto Sans CJK SC", "SimHei")
                if name in fonts), None)
    plt.rcParams.update({"font.family": [cjk or "DejaVu Sans", "DejaVu Sans"],
                         "axes.unicode_minus": False, "font.size": 10.5,
                         "axes.labelcolor":"#253847", "text.color":"#172e3b"})
    def label(chinese, english):
        return chinese if cjk else english

    truth_color, model_color = "#164b58", "#c64e35"
    early_color, middle_color = "#9aa3ad", "#5498a4"
    shade = "#efd8a4"
    fig, axes = plt.subplots(2, 3, figsize=(13.3, 7.2),
                             gridspec_kw={"width_ratios": [1.28, 1, 1]})
    fig.subplots_adjust(left=.072, right=.981, top=.79, bottom=.097, hspace=.64, wspace=.27)
    fig.text(.072,.962,label("无黏 Burgers：双 Gaussian 全场与首次破裂前的局部剖面",
                              "Inviscid Burgers: the full field and the pre-shock core"),
             fontsize=18, fontweight="bold", va="top")
    handles = [
        Line2D([],[],color=early_color,lw=1.8,ls=":",label=label("末次观测  t = 0.16","Last observation  t = 0.16")),
        Line2D([],[],color=middle_color,lw=1.8,ls="-.",label=label("全场真值  0.85 T*","Full-field truth  0.85 T*")),
        Line2D([],[],color=truth_color,lw=2.4,label=label("全场 0.95 T* / 局部真值","Full-field 0.95 T* / local truth")),
        Line2D([],[],color=model_color,lw=2.2,ls="--",label=label("三帧模型预测","Three-frame model")),
        Patch(facecolor=shade,alpha=.65,label=label("0.95 T* 评分窗口","0.95 T* scoring window"))]
    fig.legend(handles=handles,ncol=5,frameon=False,loc="upper left",
               bbox_to_anchor=(.068,.915),borderaxespad=0,fontsize=9.2,
               handlelength=2.35,columnspacing=1.7)
    for row, (group, group_label) in enumerate([
            ("random",label("普通随机组","Random IC")),("release",label("发布版原测试组","Release test IC"))]):
        name = median_example(scores,group)
        target = oracle(initials[name])[0]
        event = forecasts[name]["clean"]["joint_signed"][0]
        full = axes[row,0]
        x = np.linspace(-6,6,2401)
        times = [.16,.85*target["T"],.95*target["T"]]
        for t, color, style in zip(times, [early_color,middle_color,truth_color],[":","-.","-"]):
            full.plot(x,field(x,t,initials[name]),color=color,linestyle=style,lw=1.85)
        center = target["foot"] + times[-1]*target["U"]
        full.axvspan(center+OFFSETS[0],center+OFFSETS[-1],color=shade,alpha=.65,zorder=0)
        full.plot(center+OFFSETS,predict(event,center+OFFSETS,times[-1]),color=model_color,ls="--",lw=2.0)
        full.set(xlim=(-6,6),ylabel=label("速度  u(x,t)","Velocity  u(x,t)"))
        full.set_title(f"{group_label}  ·  {name}",loc="left",fontweight="bold",fontsize=12,pad=9)
        full.text(.02,.94,rf"$T_*={target['T']:.3f}$",transform=full.transAxes,
                  fontsize=9.5,va="top",bbox=dict(facecolor="white",alpha=.7,lw=0,pad=1.5))
        local_axes = axes[row,1:]
        errors = []
        for ax, f, t in zip(local_axes, (.85,.95), times[1:]):
            center = target["foot"] + t*target["U"]
            query = center+OFFSETS
            truth = field(query,t,initials[name])
            pred = predict(event,query,t)
            error = np.linalg.norm(truth-pred)/np.linalg.norm(truth-target["U"])
            prior = next(float(r["relative"]) for r in scores
                         if r["horizon"] == str(f) and r["case"] == name)
            np.testing.assert_allclose(error, prior,rtol=1e-11)
            errors.append(100*error)
            if f == .95:
                print(f"{name} late: RMSE={np.mean((truth-pred)**2)**.5:.8f}, "
                      f"truth endpoints={truth[[0,-1]].tolist()}, "
                      f"prediction endpoints={pred[[0,-1]].tolist()}")
            ax.plot(query,truth,color=truth_color,lw=2.6)
            ax.plot(query,pred,color=model_color,lw=2.1,ls="--")
            ax.set_xlim(query[0],query[-1])
            err_label = label("局部误差","local error")
            ax.set_title(f"{f:.2f} T*   ·   {err_label} {100*error:.1f}%",loc="left",fontsize=11.5,pad=9)
        lo, hi = zip(*(ax.get_ylim() for ax in local_axes))
        for ax in local_axes:
            ax.set_ylim(min(lo),max(hi))
        for ax in axes[row]:
            ax.spines[["top","right"]].set_visible(False)
            ax.spines[["left","bottom"]].set_color("#9eabb2")
            ax.tick_params(colors="#40505a",labelsize=9)
            ax.grid(axis="y",alpha=.15,lw=.8)
            ax.xaxis.set_major_locator(MaxNLocator(5))
            ax.yaxis.set_major_locator(MaxNLocator(5))
            if row==1:
                ax.set_xlabel(label("物理坐标  x","Physical position  x"))
        print(f"{group}: {name}, T={target['T']:.8f}, T_hat={event['T']:.8f}, "
              f"local error @0.85T,0.95T = {errors[0]:.5f}%,{errors[1]:.5f}%")
    fig.savefig(results/"physical_profiles.png",dpi=175,facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
