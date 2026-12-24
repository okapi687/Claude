"""
plan23_mode_A.py — 砂23：論文2版に、式(10a)(10b) の読み方 A を足す（12/7）

A：全員を式(13) で更新したあと、壁の近くの個体の θ を b か b+π に上書きする（wall_mode="A"）。
B：式(13) の v_u の代わりに b か b+π を使う（今までの既定）。
砂21 と同じ条件（容器 30×15・N=40・R_W=2、青・赤・緑 × L=6・4、500 ステップ捨ててから 10 シード × 10000 ステップ）で
A × random・once・weighted・neighbor を回し、同じ選び方の B（砂21・砂22 の結果）と並べる。測り方は plan21 の run と同じ。

使い方（研究/カニ時計/ で）
    py -3.14 scripts/plan23_mode_A.py          # 計算して data/plan23_mode_A.json、表と図
    py -3.14 scripts/plan23_mode_A.py table    # json から表と図だけ作り直す
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent                                   # 研究/カニ時計/
sys.path.insert(0, str(HERE))
import plan21_paper2_baseline as p21  # noqa: E402
import plan22_once as p22  # noqa: E402

WALL_DIRS = ["random", "once", "weighted", "neighbor"]
JOBS = [(c, L, wd) for c in p21.CONDS for L in p21.LS for wd in WALL_DIRS]
OUT_JSON = ROOT / "data" / "plan23_mode_A.json"
OUT_FIG = ROOT / "fig" / "plan23_mode_A.png"


class _ModeA(p21.CrabHourglassPaper2):
    def __init__(self, **kw):
        super().__init__(wall_mode="A", **kw)


def run(args):
    p21.JOBS = JOBS
    p21.CrabHourglassPaper2 = _ModeA                 # p21.run が使うクラスを A にする
    return p21.run(args)


def rows_of(results, jobs, mode):
    p21.JOBS = jobs
    rows = p21.summarize(results)
    for r in rows:
        r["mode"] = mode
    return rows


def table(rowsA, rowsB):
    print("論文1 図19：往復の周期 278、端に続けた時間 55 / 59 / 0.61、端に 3/4 以上 0.14、区画 0.34 / 0.26 / 0.41")
    print("条件 | L | wall_dir | 読み方 | 往復の周期 中央値（範囲） | 端に続けた時間 平均/中央値/変動係数 | 端に3/4以上 | 区画 左/中/右 | "
          "最大の塊 | 動いた割合 | |R|（でたらめなら） | |R| 500平均 | 目安")
    f = p21.fmt
    for c in p21.CONDS:
        for L in p21.LS:
            for wd in WALL_DIRS:
                for r in [x for x in rowsB + rowsA if x["cond"] == c and x["L"] == L and x["wall_dir"] == wd]:
                    print(f"{r['cond']} | {r['L']:g} | {r['wall_dir']} | {r['mode']} | {f(r['period'])}（{f(r['pmin'])}〜{f(r['pmax'])}） | "
                          f"{f(r['dwell'])} / {f(r['med'])} / {f(r['cv'], '{:.2f}')} | {r['end75']:.2f} | "
                          f"{' / '.join(f'{x:.2f}' for x in r['mean'])} | {r['cluster']:.2f} | {r['moved']:.2f} | "
                          f"{f(r['absR'], '{:.2f}')}（{f(r['absR_rand'], '{:.2f}')}） | {f(r['absR_blk'], '{:.2f}')} | {p21.score(r)}/4")


def plot(results, rowsA):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = ["Yu Gothic", "MS Gothic", "sans-serif"]
    cols = ["#68c6f2", "#fa76ae", "#a9dc70"]
    show = [i for i, (c, L, wd) in enumerate(JOBS) if L == 4.0]
    fig, axes = plt.subplots(len(show), 1, figsize=(10, 1.2 * len(show)), sharex=True)
    for ax, i in zip(axes, show):
        r0 = next(r for r in results if r["i"] == i and r["seed"] == 0)
        rc = np.asarray(r0["rc"])
        t = p21.BURN + np.arange(len(rc))
        ax.stackplot(t, rc.T, colors=cols, step="post")
        ax.set_xlim(t[0], t[-1]); ax.set_ylim(0, 40); ax.set_yticks([0, 20, 40])
        c, L, wd = JOBS[i]
        ax.set_title(f"{c} L={L:g} {wd}・A：往復の周期 {p21.fmt(r0['period'])}（10 シードの中央値 {p21.fmt(rowsA[i]['period'])}）", fontsize=8)
    axes[-1].set_xlabel("ステップ")
    fig.suptitle("砂23：論文2版・読み方 A、容器 30×15・N=40（seed 0、論文1 図19 と同じ形、L=4）", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.99))
    fig.savefig(OUT_FIG, dpi=90)
    print(f"図：{OUT_FIG.relative_to(ROOT)}")


if __name__ == "__main__":
    if "table" in sys.argv:
        results = json.loads(OUT_JSON.read_text(encoding="utf-8"))
    else:
        with ProcessPoolExecutor() as ex:
            results = list(ex.map(run, [(i, s) for i in range(len(JOBS)) for s in p21.SEEDS], chunksize=2))
        OUT_JSON.write_text(json.dumps(results), encoding="utf-8")
    jobs21 = list(p21.JOBS)
    rowsB = [r for r in rows_of(json.loads(p21.OUT_JSON.read_text(encoding="utf-8")), jobs21, "B") if r["wall_dir"] in WALL_DIRS] + \
            rows_of(json.loads(p22.OUT_JSON.read_text(encoding="utf-8")), p22.JOBS, "B")
    rowsA = rows_of(results, JOBS, "A")
    table(rowsA, rowsB)
    plot(results, rowsA)
