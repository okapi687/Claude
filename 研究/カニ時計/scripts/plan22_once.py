"""
plan22_once.py — 砂22：論文2版に、式(10a) を N_W に入ったときに1回だけ引く once を足す（12/7）

wall_dir="once"（N_W に入ったステップで b か b+π を 1/2 ずつ決め、N_W にいる間は同じほうを使う）を、
砂21 と同じ条件（容器 30×15・N=40・R_W=2、青・赤・緑 × L=6・4、500 ステップ捨ててから 10 シード × 10000 ステップ）で回し、
砂21 の random・weighted・neighbor と並べる。測り方は plan21_paper2_baseline.py の run と同じ。

使い方（研究/カニ時計/ で）
    py -3.14 scripts/plan22_once.py          # 計算して data/plan22_once.json、表と図
    py -3.14 scripts/plan22_once.py table    # json から表と図だけ作り直す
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

JOBS = [(c, L, "once") for c in p21.CONDS for L in p21.LS]
COMPARE = ["random", "weighted", "neighbor"]
OUT_JSON = ROOT / "data" / "plan22_once.json"
OUT_FIG = ROOT / "fig" / "plan22_once.png"


def run(args):
    p21.JOBS = JOBS                                  # p21.run は p21.JOBS[i] を読む
    return p21.run(args)


def rows_of(results, jobs):
    p21.JOBS = jobs
    return p21.summarize(results)


def table(rows22, rows21):
    print(f"論文1 図19：往復の周期 278、端に続けた時間 55 / 59 / 0.61、端に 3/4 以上 0.14、区画 0.34 / 0.26 / 0.41")
    print("条件 | L | wall_dir | 往復の周期 中央値（範囲） | 端に続けた時間 平均/中央値/変動係数 | 端に3/4以上 | 区画 左/中/右 | "
          "最大の塊 | 動いた割合 | |R|（でたらめなら） | |R| 500平均 | 目安")
    for c in p21.CONDS:
        for L in p21.LS:
            sel = [r for r in rows21 if r["cond"] == c and r["L"] == L and r["wall_dir"] in COMPARE] + \
                  [r for r in rows22 if r["cond"] == c and r["L"] == L]
            for r in sel:
                f = p21.fmt
                print(f"{r['cond']} | {r['L']:g} | {r['wall_dir']} | {f(r['period'])}（{f(r['pmin'])}〜{f(r['pmax'])}） | "
                      f"{f(r['dwell'])} / {f(r['med'])} / {f(r['cv'], '{:.2f}')} | {r['end75']:.2f} | "
                      f"{' / '.join(f'{x:.2f}' for x in r['mean'])} | {r['cluster']:.2f} | {r['moved']:.2f} | "
                      f"{f(r['absR'], '{:.2f}')}（{f(r['absR_rand'], '{:.2f}')}） | {f(r['absR_blk'], '{:.2f}')} | {p21.score(r)}/4")


def plot(results, rows22):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = ["Yu Gothic", "MS Gothic", "sans-serif"]
    cols = ["#68c6f2", "#fa76ae", "#a9dc70"]
    fig, axes = plt.subplots(len(JOBS), 1, figsize=(10, 1.25 * len(JOBS)), sharex=True)
    for ax, (i, (c, L, wd)) in zip(axes, enumerate(JOBS)):
        r0 = next(r for r in results if r["i"] == i and r["seed"] == 0)
        rc = np.asarray(r0["rc"])
        t = p21.BURN + np.arange(len(rc))
        ax.stackplot(t, rc.T, colors=cols, step="post")
        ax.set_xlim(t[0], t[-1]); ax.set_ylim(0, 40); ax.set_yticks([0, 20, 40])
        ax.set_title(f"{c} L={L:g} once：往復の周期 {p21.fmt(r0['period'])}（10 シードの中央値 {p21.fmt(rows22[i]['period'])}）", fontsize=8)
    axes[-1].set_xlabel("ステップ")
    fig.suptitle("砂22：論文2版・once、容器 30×15・N=40（seed 0、論文1 図19 と同じ形）", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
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
    rows21 = rows_of(json.loads(p21.OUT_JSON.read_text(encoding="utf-8")), jobs21)
    rows22 = rows_of(results, JOBS)
    table(rows22, rows21)
    plot(results, rows22)
