"""Animate a fixed ordinary test IC and the previously frozen local prediction."""
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from evaluate import OFFSETS, oracle
from observations import field
from model_predict import predict


def main():
    case = "random00"
    results = HERE / "results"
    data = HERE.parent / "results"
    record = json.loads((results/"predictions.json").read_text(encoding="utf-8"))
    model = record["cases"][case]["clean"]["joint_signed"][0]
    params = json.loads((data/"private_initials.json").read_text(encoding="utf-8"))[case]
    target = oracle(params)[0]
    with np.load(data/"three_frames.npz") as observations:
        cutoff = float(observations["times"][-1])
        x = observations["x"]
        index = observations["ids"].tolist().index(case)
        last = observations["frames"][index, -1]
    times = np.linspace(cutoff, 0.95*target["T"], 35)
    plt.rcParams.update({"font.sans-serif":["Microsoft YaHei","DejaVu Sans"],"axes.unicode_minus":False,
                         "axes.spines.top":False,"axes.spines.right":False,"font.size":11})
    fig, (full, zoom) = plt.subplots(1, 2, figsize=(10.6,4.4), dpi=110)
    fig.subplots_adjust(left=.072, right=.97, bottom=.20, top=.78, wspace=.24)
    fig.suptitle("双高斯首次破裂前的演化　|　普通随机样本 00", x=.07, ha="left",
                 y=.966, fontsize=17, weight="bold")
    clock = fig.text(.072,.845,"",fontsize=11,color="#334155")
    full.plot(x,last,color="#94a3b8",lw=1.7,ls=":",label="第三帧参考场")
    truth_line, = full.plot([],[],color="#243847",lw=2.8,label="当前参考场")
    band = full.axvspan(0,0,color="#e7a53a",alpha=.3,label="右图评估窗")
    truth_zoom, = zoom.plot([],[],color="#243847",lw=3.2,label="参考解")
    pred_zoom, = zoom.plot([],[],color="#cf5a2c",lw=2.4,ls="--",label="三帧模型")
    full.set(title="全场参考解",xlabel="物理位置 x",ylabel="速度 u",xlim=(x[0],x[-1]))
    zoom.set(title="首次压缩区的局部剖面",xlabel="相对参考特征线的位置 x − x*(t)",
             xlim=(OFFSETS[0],OFFSETS[-1]))
    full.set_ylim(-.05,last.max()*1.12)
    curves = []
    for t in times:
        center = target["foot"]+t*target["U"]
        query = center+OFFSETS
        truth = field(query,t,params)
        fitted = predict(model,query,t)
        rel = np.linalg.norm(fitted-truth)/np.linalg.norm(truth-target["U"])
        curves.append((center,field(x,t,params),truth,fitted,rel))
    limits = np.array([c[k] for c in curves for k in (2,3)])
    pad = .075*np.ptp(limits)
    zoom.set_ylim(limits.min()-pad,limits.max()+pad)
    for ax in (full,zoom):
        ax.grid(axis="y",color="#e3e9ed",lw=.8)
        ax.set_axisbelow(True)
        ax.legend(loc="upper left" if ax is full else "upper right",fontsize=9,framealpha=.9)
    fig.text(.072,.047,"参考特征线与真实破裂时间仅用于评估。模型在第三帧冻结，虚线只在局部窗口绘制。",
             color="#536776",fontsize=9)
    images = []
    for t,(center,whole,truth,fitted,rel) in zip(times,curves):
        clock.set_text(f"t = {t:.3f}　　 演化进度 t/T* = {t/target['T']:.2f}　　 局部相对误差 {100*rel:.1f}%")
        band.set_x(center+OFFSETS[0])
        band.set_width(np.ptp(OFFSETS))
        truth_line.set_data(x,whole)
        truth_zoom.set_data(OFFSETS,truth)
        pred_zoom.set_data(OFFSETS,fitted)
        fig.canvas.draw()
        rgba = np.asarray(fig.canvas.buffer_rgba())
        images.append(Image.fromarray(rgba[:,:,:3].copy()).convert("P",palette=Image.Palette.ADAPTIVE,colors=192))
    plt.close(fig)
    gif = results/"preshock_evolution.gif"
    durations = [800]+[110]*(len(images)-2)+[1200]
    images[0].save(gif,save_all=True,append_images=images[1:],duration=durations,
                   loop=0,disposal=1,optimize=True)
    with Image.open(gif) as animation:
        assert animation.n_frames == len(times) and animation.info["loop"] == 0
        animation.seek(len(times)-1)
        animation.load()
    print(f"{gif.name}: {len(times)} frames, {gif.stat().st_size} bytes, T*={target['T']:.10f}, "
          f"T_model={model['T']:.10f}, last t={times[-1]:.10f}, last relative error={curves[-1][-1]:.10f}")


if __name__=="__main__":
    main()
