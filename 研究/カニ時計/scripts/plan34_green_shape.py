"""
plan34_green_shape.py — 砂34：緑の塊が移動中に散らばるときがあるかを、塊の形の時系列で見る（12/19）

容器 30×15・N=40・R_W=2・B・seq。緑・L=4 × weighted・random、比べる用に赤・L=6・weighted。
500 ステップ捨ててから 10 シード × 10000 ステップ。測り方は plan33_red.py の measure（端 / 中央ごとの
最大の塊・四分位の幅・密度の分布、最大の塊 0.8 未満の割合、速さ）。加えて seed 0 の時系列の図。

使い方（研究/カニ時計/ で）
    py -3.14 scripts/plan34_green_shape.py          # 計算して data/plan34_green_shape.json、表と図
    py -3.14 scripts/plan34_green_shape.py table    # json から表と図だけ作り直す
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import plan33_red as p33  # noqa: E402

JOBS = [dict(cond="緑", L=4.0, wall_dir="weighted"), dict(cond="緑", L=4.0, wall_dir="random"),
        dict(cond="赤", L=6.0, wall_dir="weighted")]
OUT_JSON = ROOT / "data" / "plan34_green_shape.json"
OUT_FIG = ROOT / "fig" / "plan34_green_shape.png"
OUT_FIG2 = ROOT / "fig" / "plan34_green_series.png"


def run(args):
    i, seed = args
    out = p33.measure(p33.make(JOBS[i], seed), seed)
    out["i"] = i
    return out


def plot_series(results):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = ["Yu Gothic", "Meiryo", "MS Gothic"]
    fig, axes = plt.subplots(4, len(JOBS), figsize=(14, 8), sharex=True)
    names = ["集団の位置（容器の左端から）", "最大の塊", "長さ方向の四分位の幅", "密度（半径 3.8）"]
    for j in range(len(JOBS)):
        s = np.asarray(next(r for r in results if r["i"] == j and r["seed"] == 0)["series"])[:300]
        t = np.arange(len(s)) * 10
        for k in range(4):
            ax = axes[k, j]
            ax.plot(t, s[:, k], lw=0.8)
            if k == 0:
                ax.axhline(10, color="0.6", ls=":"); ax.axhline(20, color="0.6", ls=":")
                ax.set_title(p33.label(JOBS[j]), fontsize=10)
            if j == 0:
                ax.set_ylabel(names[k], fontsize=9)
        axes[-1, j].set_xlabel("ステップ（seed 0）")
    fig.tight_layout()
    fig.savefig(OUT_FIG2, dpi=110)


if __name__ == "__main__":
    results, rows = p33.main(JOBS, run, OUT_JSON, OUT_FIG)
    plot_series(results)
