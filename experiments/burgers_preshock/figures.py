"""Render the early-frame forecast and pre-shock collapse from saved evaluations."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np


RESULTS = Path(__file__).resolve().parent / "results"
INK = "#18252d"
TIME_COLORS = ("#729bb4", "#3885a1", "#1b6777", "#164451")
METHOD_COLORS = ("#a3613a", "#bb8936", "#70699f", "#08776d")
METHOD_STYLES = ((0, (6, 2)), (0, (1, 1.5)), (0, (5, 2, 1, 2)), "-")
CANDIDATE_MARKERS = ("o", "D")


def configure_style():
    names = {font.name for font in font_manager.fontManager.ttflist}
    cjk = next((name for name in ("Microsoft YaHei", "Noto Sans CJK SC", "SimHei")
                if name in names), None)
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ([cjk] if cjk else []) + ["DejaVu Sans"],
        "font.size": 10,
        "axes.labelsize": 11,
        "axes.labelcolor": INK,
        "axes.edgecolor": "#a4afb1",
        "axes.titlecolor": INK,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.unicode_minus": False,
        "xtick.color": "#354953",
        "ytick.color": "#354953",
        "text.color": INK,
        "legend.frameon": False,
        "legend.fontsize": 9,
        "mathtext.fontset": "dejavusans",
        "figure.facecolor": "#ffffff",
        "axes.facecolor": "#ffffff",
    })
    return lambda zh, en: zh if cjk else en


def page(title, subline):
    fig, axes = plt.subplots(1, 3, figsize=(15.2, 5.65))
    fig.subplots_adjust(left=.065, right=.984, bottom=.27, top=.755, wspace=.34)
    fig.text(.065, .945, title, size=19, weight="bold", va="top")
    fig.text(.065, .855, subline, size=10.3, color="#4f626b", va="top")
    for ax in axes:
        ax.grid(axis="y", color="#dfe6e7", linewidth=.8)
        ax.set_axisbelow(True)
        ax.tick_params(length=3, pad=4)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=6))
    return fig, axes


def identify(ax, letter, label):
    ax.set_title(f"({letter})  {label}", loc="left", pad=11)


def legend(fig, handles, x, ncol):
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(x, .145),
               ncol=ncol, borderaxespad=0, handlelength=2.25,
               columnspacing=1.35, handletextpad=.55, labelspacing=.65)


def forecast_figure(d, out, tr):
    sample = str(d["case_id"].item())
    fig, (early, late, errors) = page(
        tr("前三帧定位与局部剖面外推", "Locating compression and forecasting a held-out profile"),
        tr(f"示例 {sample} · 右图汇总 48 个随机初值。固定 heat SSV 沿用终稿的 $\\gamma=4$。Burgers 局部外推只用前三帧，未训练 LDNet。",
           f"Case {sample}. The last panel covers 48 random initial conditions. Fixed heat SSV uses the final paper’s $\\gamma=4$. Three Burgers frames, no LDNet training."),
    )
    x, times, observed = d["x"], d["times"], d["obs"]
    traces = []
    frame_colors = [TIME_COLORS[k] for k in (0, 2, 3)]
    for k, (time, profile, color) in enumerate(zip(times, observed, frame_colors)):
        trace, = early.plot(x, profile, color=color, lw=1.6, ls=("-", "--", "-.")[k],
                            label=f"$t={time:g}$")
        traces.append(trace)
    for k, center in enumerate(d["centers"][:2]):
        heights = [np.interp(c, x, profile) for c, profile in zip(center, observed)]
        early.scatter(center, heights, marker=CANDIDATE_MARKERS[k], s=29, zorder=4,
                      facecolors="white", edgecolors="#202a30", linewidths=1.2)
        traces.append(Line2D([], [], marker=CANDIDATE_MARKERS[k], ls="none",
                             markerfacecolor="white", markeredgecolor=INK, markersize=5,
                             label=tr(f"候选 {k + 1}", f"Candidate {k + 1}")))
    identify(early, "a", tr("三帧观测与压缩区候选", "Three observations and candidates"))
    early.set(xlabel=tr("空间位置  $x$", "Position  $x$"), ylabel="$u(x,t)$")
    activity = np.max(abs(observed), axis=0)
    support = x[activity > .005 * np.max(activity)]
    if len(support) > 1:
        margin = .08 * (support[-1] - support[0])
        early.set_xlim(max(x[0], support[0] - margin), min(x[-1], support[-1] + margin))
    legend(fig, traces, .065, 3)

    truth_line, = late.plot(d["q"], d["truth"], color=INK, lw=3.2, alpha=.8,
                            label=tr("留出帧真值", "Held-out truth"))
    labels = [tr("heat SSV（固定 $\\gamma=4$）", "Heat SSV (fixed $\\gamma=4$)"),
              tr("heat SSV（三帧拟合 $\\gamma$）", "Heat SSV ($\\gamma$ from three frames)"),
              tr("局部背景扣除", "Local background"),
              tr("梯度 / 特征线", "Gradient / characteristics")]
    forecast_lines = []
    for k, (color, ls, label) in enumerate(zip(METHOD_COLORS, METHOD_STYLES, labels)):
        line, = late.plot(d["q"], d["forecasts"][k], color=color, ls=ls,
                          lw=1.95, label=label)
        forecast_lines.append(line)
        errors.plot(d["fractions"], d["error_medians"][k], color=color, ls=ls, lw=1.85,
                    marker=("s", "D", "^", "o")[k], ms=5.8,
                    markerfacecolor="white", markeredgewidth=1.45)
    t_demo = float(d["t_demo"])
    identify(late, "b", tr(f"留出剖面  $t=0.85T_*={t_demo:.3f}$",
                           f"Held-out profile at $t=0.85T_*={t_demo:.3f}$"))
    late.set(xlabel=tr("相对真值特征线的偏移  $q$", "Offset from reference characteristic  $q$"),
             ylabel="$u(x,t)$", xlim=(d["q"][0], d["q"][-1]))
    identify(errors, "c", tr("局部外推误差中位数", "Median local forecast error"))
    errors.set(xlabel=tr("评估时刻  $t/T_*$", "Evaluation time  $t/T_*$"),
               ylabel=tr("相对 $L^2$ 误差", "Relative $L^2$ error"), yscale="log")
    errors.set_xticks(d["fractions"], [f"{v:.2f}" for v in d["fractions"]])
    legend(fig, [truth_line, *forecast_lines], .397, 3)
    fig.savefig(out / "forecast.png", dpi=170, facecolor="white")
    plt.close(fig)


def collapse_figure(d, out, tr):
    sample = str(d["case_id"].item())
    fig, (raw, scaled, residuals) = page(
        tr("预测局部坐标中的剖面塌缩", "Local profile collapse in the predicted chart"),
        tr(f"示例 {sample} · 四个留出时刻沿用同一组三帧估计量。右图汇总 48 个随机初值在 $|z|\\leq 1$ 内的残差。",
           f"Case {sample}. The four profiles use one early-frame fit. Residuals cover 48 random initial conditions on $|z|\\leq 1$."),
    )
    times_legend = []
    universal, = scaled.plot(d["z"], d["universal"], color=INK, lw=3.5, alpha=.78,
                              label=tr("典范三次剖面", "Canonical cubic profile"))
    for k, (fraction, color) in enumerate(zip(d["fractions"], TIME_COLORS)):
        style = ((0, (7, 2)), (0, (3, 1)), (0, (2, 1, 1, 1)), "-")[k]
        line, = raw.plot(d["offsets"][k], d["local_u"][k], color=color, ls=style,
                         lw=1.9, label=f"$t/T_*={fraction:.2f}$")
        times_legend.append(line)
        scaled.plot(d["z"], d["scaled"][k], color=color, ls=style, lw=1.9)
    identify(raw, "a", tr("共移动坐标中的物理剖面", "Physical co-moving profiles"))
    raw.set(xlabel=tr("相对预测中心的偏移  $x-\\hat{x}_c(t)$", "Offset from fitted center  $x-\\hat{x}_c(t)$"),
            ylabel="$u-\\hat U_*$")
    identify(scaled, "b", tr("应用收缩尺度后", "After similarity rescaling"))
    scaled.set(xlabel=tr("归一化空间坐标  $z$", "Normalized position  $z$"),
               ylabel=tr("归一化场值  $V$", "Normalized field  $V$"),
               xlim=(d["z"][0], d["z"][-1]))
    median, upper = d["collapse_medians"], d["collapse_p90"]
    color = METHOD_COLORS[-1]
    residuals.fill_between(d["fractions"], median, upper, color=color, alpha=.12,
                           linewidth=0)
    p90_line, = residuals.plot(d["fractions"], upper, color=color, lw=1.4, ls="--",
                               marker="^", ms=5.5, markerfacecolor="white",
                               label=tr("第 90 百分位", "90th percentile"))
    median_line, = residuals.plot(d["fractions"], median, color=color, lw=2.25,
                                  marker="o", ms=5.3, label=tr("中位数", "Median"))
    identify(residuals, "c", tr("相对典范剖面的残差", "Residual to the canonical profile"))
    residuals.set(xlabel=tr("评估时刻  $t/T_*$", "Evaluation time  $t/T_*$"),
                  ylabel=tr("相对 $L^2$ 残差", "Relative $L^2$ residual"), yscale="log")
    residuals.set_xticks(d["fractions"], [f"{v:.2f}" for v in d["fractions"]])
    legend(fig, [*times_legend, universal], .065, 3)
    legend(fig, [median_line, p90_line], .731, 2)
    fig.savefig(out / "collapse.png", dpi=170, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=RESULTS,
                        help="Directory containing plot_data.npz and receiving the figures")
    args = parser.parse_args()
    tr = configure_style()
    with np.load(args.results / "plot_data.npz", allow_pickle=False) as data:
        forecast_figure(data, args.results, tr)
        collapse_figure(data, args.results, tr)


if __name__ == "__main__":
    main()
