"""
plan24_vary.py — 砂24：緑・weighted・B・L=4 を基準に、P・α・L・R_W を1つずつ変えて論文1 図19 に近づける（12/8）

基準：P=40, α=0.5（論文2 図3 の緑）、L=4、R_W=2、wall_dir="weighted"、読み方 B（既定）。
変えるもの：P=10、α=0.1・0.2・0.3・0.4、L=6、R_W=3（基準を含めて 8 通り）。
容器 30×15・N=40、500 ステップ捨ててから 10 シード × 10000 ステップ。測り方は plan21_paper2_baseline.py の run と同じ。

使い方（研究/カニ時計/ で）
    py -3.14 scripts/plan24_vary.py          # 計算して data/plan24_vary.json、表と図
    py -3.14 scripts/plan24_vary.py table    # json から表と図だけ作り直す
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

BASE = dict(P=40, alpha=0.5, R_W=2.0)
BASE_L = 4.0
VARIANTS = [("基準", {}, BASE_L), ("P=10", dict(P=10), BASE_L),
            ("α=0.1", dict(alpha=0.1), BASE_L), ("α=0.2", dict(alpha=0.2), BASE_L),
            ("α=0.3", dict(alpha=0.3), BASE_L), ("α=0.4", dict(alpha=0.4), BASE_L),
            ("L=6", {}, 6.0), ("R_W=3", dict(R_W=3.0), BASE_L)]
CONDS = {name: dict(BASE, **kw) for name, kw, _ in VARIANTS}
JOBS = [(name, L, "weighted") for name, _, L in VARIANTS]
OUT_JSON = ROOT / "data" / "plan24_vary.json"
OUT_FIG = ROOT / "fig" / "plan24_vary.png"


def _setup():
    p21.JOBS = JOBS
    p21.CONDITIONS = CONDS                           # p21.run は CrabHourglassPaper2(..., **CONDITIONS[c]) で作る


def run(args):
    _setup()
    return p21.run(args)


def table(rows):
    print("論文1 図19：往復の周期 278、端に続けた時間 55 / 59 / 0.61、端に 3/4 以上 0.14、区画 0.34 / 0.26 / 0.41")
    print("目安：往復の周期 200〜350、端に続けた時間の中央値 30 以上、端に 3/4 以上 0.05 以上、中央 0.2〜0.3")
    print("設定 | 往復の周期 中央値（範囲） | 端に続けた時間 平均/中央値/変動係数 | 端に3/4以上 | 区画 左/中/右 | 最大の塊 | 動いた割合 | |R|（でたらめなら） | 目安")
    f = p21.fmt
    for r in rows:
        print(f"{r['cond']}（L={r['L']:g}） | {f(r['period'])}（{f(r['pmin'])}〜{f(r['pmax'])}） | "
              f"{f(r['dwell'])} / {f(r['med'])} / {f(r['cv'], '{:.2f}')} | {r['end75']:.2f} | "
              f"{' / '.join(f'{x:.2f}' for x in r['mean'])} | {r['cluster']:.2f} | {r['moved']:.2f} | "
              f"{f(r['absR'], '{:.2f}')}（{f(r['absR_rand'], '{:.2f}')}） | {p21.score(r)}/4")


def plot(results, rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = ["Yu Gothic", "MS Gothic", "sans-serif"]
    cols = ["#68c6f2", "#fa76ae", "#a9dc70"]
    fig, axes = plt.subplots(len(JOBS), 1, figsize=(10, 1.2 * len(JOBS)), sharex=True)
    for ax, i in zip(axes, range(len(JOBS))):
        r0 = next(r for r in results if r["i"] == i and r["seed"] == 0)
        rc = np.asarray(r0["rc"])
        t = p21.BURN + np.arange(len(rc))
        ax.stackplot(t, rc.T, colors=cols, step="post")
        ax.set_xlim(t[0], t[-1]); ax.set_ylim(0, 40); ax.set_yticks([0, 20, 40])
        ax.set_title(f"{JOBS[i][0]}（L={JOBS[i][1]:g}）：往復の周期 {p21.fmt(r0['period'])}（10 シードの中央値 {p21.fmt(rows[i]['period'])}）、"
                     f"中央 {rows[i]['mean'][1]:.2f}", fontsize=8)
    axes[-1].set_xlabel("ステップ")
    fig.suptitle("砂24：論文2版・緑・weighted・B・L=4 を基準に1つずつ変える（seed 0、論文1 図19 と同じ形）", fontsize=10)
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
    _setup()
    rows = p21.summarize(results)
    table(rows)
    plot(results, rows)
