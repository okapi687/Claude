"""
plan13_rotation.py — 砂13：壁沿いに回るか、回る向きが入れ替わるかを測る（12/7）

論文1 の「壁沿いに回り、長い時間で回る向き（時計回り・反時計回り）が入れ替わる」（図16・18）を確かめる。
設定は砂12 と同じ：model/hourglass_paper1.py、vm_source="theta"、R_M=2・P=10・α=0.5・R_W=2、容器 30×15・N=40。
wall_dir=random（文面どおり）・once・nearest、10 シード × 20000 ステップ（500 ステップ捨てる）。

測り方 1（砂6 と同じ）：集団の位置が中央の区画を1回通るごとに、sign(x の移動の中央値) × (y の中央値 − 中心線) の平均の符号で
  回る向きを決める。続けて同じ向きで通った割合（回っているなら 1 に近い、でたらめなら 0.5）、片方の向きの割合、同じ向きの最長
測り方 2（1 匹ずつ）：中央の区画にいて x 方向に動いた個体（中心線の上は除く）ごとに sign(Δx) × sign(y − 中心線) を取り、
  ステップごとに平均する（回る向きの指標 R。+1 なら全員が同じ向き、0 ならでたらめ）。500 ステップごとに平均して
  |R| の平均、符号が入れ替わった回数、同じ符号が続いた長さ（ステップ）を数える

使い方（研究/カニ時計/ で）
    py -3.14 scripts/plan13_rotation.py          # 計算して data/plan13_rotation.json と fig/plan13_rotation.png
    py -3.14 scripts/plan13_rotation.py plot     # json から表と図だけ作り直す
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent                                   # 研究/カニ時計/
sys.path.insert(0, str(ROOT / "model"))
from hourglass_paper1 import CrabHourglassPaper1, swarm_position  # noqa: E402

COND = dict(N=40, P=10, alpha=0.5, R_M=2, R_W=2.0, vm_source="theta")
WALL_DIRS = ["random", "once", "nearest"]
SEEDS = range(10)
BURN, T, BLK = 500, 20000, 500
OUT_JSON = ROOT / "data" / "plan13_rotation.json"
OUT_FIG = ROOT / "fig" / "plan13_rotation.png"


def sign_runs(sg, unit):
    """符号の列（0 は除く）の、入れ替わった回数と、同じ符号が続いた長さのリスト"""
    sg = sg[sg != 0]
    if len(sg) == 0:
        return 0, []
    runs = np.diff(np.flatnonzero(np.r_[True, sg[1:] != sg[:-1], True]))
    return int((sg[1:] != sg[:-1]).sum()), (runs * unit).tolist()


def expected_abs_mean(n):
    """向きがでたらめ（±1 が 1/2 ずつ）なときの、n 個の平均の絶対値の期待値（比べる目安）"""
    from math import comb
    k = np.arange(n + 1)
    return float(np.sum([comb(n, int(i)) * abs(2 * i - n) / n for i in k]) / 2 ** n)


def run(args):
    wd, seed = args
    m = CrabHourglassPaper1(seed=seed, wall_dir=wd, **COND)
    yc = (m.S - 1) / 2
    Lx = m.x1 - m.x0
    lo, hi = m.x0 + Lx / 3, m.x0 + 2 * Lx / 3
    passes, cur, R, NS = [], [], [], []
    for t in range(BURN + T):
        m.step()
        if t < BURN:
            continue
        # 測り方 1：集団の位置が中央の区画にいる間
        X = swarm_position(m.position, m.x0)
        if Lx / 3 < X < 2 * Lx / 3:
            cur.append(np.sign(np.median(m.last_displacement[:, 0])) * (np.median(m.position[:, 1]) - yc))
        elif cur:
            passes.append(np.mean(cur)); cur = []
        # 測り方 2：中央の区画にいる個体ごと
        x, y = m.position[:, 0], m.position[:, 1] - yc
        dx = m.last_displacement[:, 0]
        sel = (x > lo) & (x < hi) & (dx != 0) & (np.abs(y) > 0.5)
        R.append(float(np.mean(np.sign(dx[sel]) * np.sign(y[sel]))) if sel.any() else np.nan)
        NS.append(int(sel.sum()))
    p = np.sign(np.array(passes)); p = p[p != 0]
    _, prun = sign_runs(p, 1)
    R = np.asarray(R)
    blk = np.array([np.nanmean(R[i:i + BLK]) if np.isfinite(R[i:i + BLK]).any() else np.nan
                    for i in range(0, T, BLK)])
    nsw, bruns = sign_runs(np.sign(blk[np.isfinite(blk)]), BLK)
    R100 = [float(np.nanmean(R[i:i + 100])) if np.isfinite(R[i:i + 100]).any() else None for i in range(0, T, 100)]
    return dict(wall_dir=wd, seed=seed, passes=len(p), same=float(np.mean(p[1:] == p[:-1])) if len(p) > 1 else np.nan,
                major=float(max(np.mean(p > 0), np.mean(p < 0))) if len(p) else np.nan, longest=int(max(prun)) if prun else 0,
                absR_step=float(np.nanmean(np.abs(R))),
                absR_rand=float(np.mean([expected_abs_mean(n) for n in NS if n > 0])), absR_blk=float(np.nanmean(np.abs(blk))),
                n_switch=nsw, blk_runs=bruns, R100=R100 if seed < 2 else None)


def table(results):
    print("wall_dir | 中央を通った回数 | 続けて同じ向き | 多いほうの向きの割合 | 同じ向きの最長（回） | "
          "|R| 1 ステップ | |R| 500 ステップ平均 | 500 ステップ平均の符号が入れ替わった回数（10 シード） | 同じ符号が続いた長さ 中央値・最長")
    for wd in WALL_DIRS:
        a = [r for r in results if r["wall_dir"] == wd]
        runs = np.concatenate([r["blk_runs"] for r in a])
        print(f"{wd:7s} | {np.mean([r['passes'] for r in a]):.0f} | {np.nanmean([r['same'] for r in a]):.2f} | "
              f"{np.nanmean([r['major'] for r in a]):.2f} | {np.mean([r['longest'] for r in a]):.1f} | "
              f"{np.mean([r['absR_step'] for r in a]):.2f}（でたらめなら {np.mean([r['absR_rand'] for r in a]):.2f}） | {np.mean([r['absR_blk'] for r in a]):.2f} | "
              f"{', '.join(str(r['n_switch']) for r in a)} | {np.median(runs):.0f}・{runs.max():.0f}")


def plot(results):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = ["Yu Gothic", "MS Gothic", "sans-serif"]
    fig, axes = plt.subplots(len(WALL_DIRS) * 2, 1, figsize=(11, 1.4 * 2 * len(WALL_DIRS)), sharex=True)
    t = BURN + np.arange(0, T, 100)
    i = 0
    for wd in WALL_DIRS:
        for seed in (0, 1):
            r = next(x for x in results if x["wall_dir"] == wd and x["seed"] == seed)
            v = np.array([np.nan if x is None else x for x in r["R100"]])
            ax = axes[i]; i += 1
            ax.bar(t, v, width=100, align="edge", color=np.where(v > 0, "C3", "C0"))
            ax.axhline(0, color="k", lw=0.5)
            ax.set_ylim(-1, 1); ax.set_yticks([-1, 0, 1])
            ax.set_ylabel(f"{wd}\nseed {seed}", fontsize=8)
    axes[-1].set_xlabel("ステップ")
    fig.suptitle("砂13：回る向きの指標 R（中央の区画で x 方向に動いた個体の sign(Δx)·sign(y−中心線) の平均、100 ステップごと）。"
                 "論文1版・θ・R_M=2・P=10・α=0.5、30×15・N=40", fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(OUT_FIG, dpi=100)
    print(f"図：{OUT_FIG.relative_to(ROOT)}")


if __name__ == "__main__":
    if "plot" in sys.argv:
        results = json.loads(OUT_JSON.read_text(encoding="utf-8"))
    else:
        with ProcessPoolExecutor() as ex:
            results = list(ex.map(run, [(wd, s) for wd in WALL_DIRS for s in SEEDS]))
        OUT_JSON.write_text(json.dumps(results), encoding="utf-8")
    table(results)
    plot(results)
