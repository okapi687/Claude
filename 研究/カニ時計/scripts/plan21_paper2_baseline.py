"""
plan21_paper2_baseline.py — 砂21：論文2版の今の状態を、砂10 以降の物差しでそろえて測り直す（12/7）

モデルは model/hourglass_paper2.py の CrabHourglassPaper2 をそのまま使う（B の読み方、変更なし）。
容器 30×15・N=40・R_W=2・初期配置 random。
条件：論文2 図3 の 青（P=10, α=0.1）・赤（P=40, α=0.2）・緑（P=40, α=0.5）
      × L=6（論文2）・4（砂8 と同じ、論文1 のモデルの既定）
      × wall_dir 5 つ（random・weighted・nearest・neighbor・none）
500 ステップ捨ててから 10 シード × 10000 ステップ。

測るもの
  砂10・砂15 と同じ（7 ステップごとに平均した区画の個体数で数える）
    往復の周期＝2T / 端の間を移った回数（片方の端に半分以上）、端に続けていた時間の平均・中央値・変動係数
    片方の端に 3/4 以上いる時間の割合、区画の平均（/N）
  最大の塊（チェビシェフ距離 2 以内、10 ステップごと）、動いた個体の割合
  回る向き（砂13 と同じ）：中央の区画にいて横に動いた個体の sign(Δx)・sign(y−yc) の平均 R。
    |R|（1 ステップごと）と、向きがでたらめなときの目安、500 ステップ平均の |R| と符号が入れ替わった回数

使い方（研究/カニ時計/ で）
    py -3.14 scripts/plan21_paper2_baseline.py          # 計算して data/plan21_paper2_baseline.json、表と図
    py -3.14 scripts/plan21_paper2_baseline.py table    # json から表と図だけ作り直す
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent                                   # 研究/カニ時計/
sys.path.insert(0, str(ROOT / "model"))
sys.path.insert(0, str(HERE))
from hourglass_paper2 import CrabHourglassPaper2, CONDITIONS, region_counts, largest_cluster  # noqa: E402
from plan10_theta_random import end_states, crossings_and_dwell, dwell_stats  # noqa: E402
from plan13_rotation import sign_runs, expected_abs_mean  # noqa: E402

CONDS = ["青", "赤", "緑"]
LS = [6.0, 4.0]
WALL_DIRS = ["random", "weighted", "nearest", "neighbor", "none"]
SEEDS = range(10)
BURN, T = 500, 10000
K = 7          # 7 ステップごとに平均（論文1 図19 の 1 画素 ≒ 7.4 ステップ）
BLK = 500      # 回る向きの平均を取る長さ
OUT_JSON = ROOT / "data" / "plan21_paper2_baseline.json"
OUT_FIG = ROOT / "fig" / "plan21_paper2_baseline.png"
PAPER = dict(period=278, dwell=55, med=59, cv=0.61, end75=0.14, mean=[0.34, 0.26, 0.41])
BASE_P1 = dict(period=266, dwell=54, med=32, cv=1.06, end75=0.28, mean=[0.42, 0.16, 0.42])   # 砂16（論文1版の基準）

JOBS = [(c, L, wd) for c in CONDS for L in LS for wd in WALL_DIRS]


def run(args):
    i, seed = args
    c, L, wd = JOBS[i]
    m = CrabHourglassPaper2(seed=seed, L=L, wall_dir=wd, **CONDITIONS[c])
    N = m.N
    yc = (m.S - 1) / 2
    Lx = m.x1 - m.x0
    lo, hi = m.x0 + Lx / 3, m.x0 + 2 * Lx / 3
    rc, moved, clus, R, NS = [], [], [], [], []
    for t in range(BURN + T):
        m.step()
        if t < BURN:
            continue
        rc.append(region_counts(m.position, m.x0, m.x1))
        d = m.last_displacement
        moved.append(float((np.abs(d).sum(1) > 0).mean()))
        if t % 10 == 0:
            clus.append(largest_cluster(m.position))
        x, y = m.position[:, 0], m.position[:, 1] - yc
        sel = (x > lo) & (x < hi) & (d[:, 0] != 0) & (np.abs(y) > 0.5)
        R.append(float(np.mean(np.sign(d[sel, 0]) * np.sign(y[sel]))) if sel.any() else np.nan)
        NS.append(int(sel.sum()))
    rc = np.asarray(rc, float)
    blk = rc[:len(rc) // K * K].reshape(-1, K, 3).mean(1)
    n, runs = crossings_and_dwell(end_states(blk[:, 0], blk[:, 2], N), dt=K)
    dwell, med, cv = dwell_stats(runs)
    R = np.asarray(R)
    rb = np.array([np.nanmean(R[j:j + BLK]) if np.isfinite(R[j:j + BLK]).any() else np.nan for j in range(0, T, BLK)])
    nsw, _ = sign_runs(np.sign(rb[np.isfinite(rb)]), BLK)
    return dict(i=i, seed=seed, period=(2 * T / n if n else np.inf), dwell=dwell, med=med, cv=cv,
                end75=float(np.mean((rc[:, 0] >= 0.75 * N) | (rc[:, 2] >= 0.75 * N))), mean=(rc.mean(0) / N).tolist(),
                moved=float(np.mean(moved)), cluster=float(np.mean(clus)),
                absR=float(np.nanmean(np.abs(R))) if np.isfinite(R).any() else np.nan,
                absR_rand=float(np.mean([expected_abs_mean(k) for k in NS if k > 0])) if any(NS) else np.nan,
                absR_blk=float(np.nanmean(np.abs(rb))) if np.isfinite(rb).any() else np.nan, n_switch=nsw,
                rc=rc[:3000].tolist() if seed == 0 else None)


def summarize(results):
    rows = []
    for i, (c, L, wd) in enumerate(JOBS):
        a = [r for r in results if r["i"] == i]
        per = np.array([r["period"] for r in a])
        fin = per[np.isfinite(per)]
        nm = lambda k: float(np.nanmean([r[k] for r in a])) if np.isfinite([r[k] for r in a]).any() else np.nan  # noqa: E731
        rows.append(dict(cond=c, L=L, wall_dir=wd, n_fin=len(fin),
                         period=float(np.median(per)) if len(per) else np.nan,
                         pmin=float(per.min()), pmax=float(per.max()),
                         dwell=nm("dwell"), med=nm("med"), cv=nm("cv"), end75=nm("end75"),
                         mean=np.mean([r["mean"] for r in a], 0).tolist(), moved=nm("moved"), cluster=nm("cluster"),
                         absR=nm("absR"), absR_rand=nm("absR_rand"), absR_blk=nm("absR_blk"),
                         n_switch=[r["n_switch"] for r in a]))
    return rows


def score(r):
    """完成の目安（計画.md）を満たす数：往復の周期 200〜350、端に続けた時間の中央値 30 以上、端に 3/4 以上 0.05 以上、中央 0.2〜0.3"""
    return int(200 <= r["period"] <= 350) + int(r["med"] >= 30) + int(r["end75"] >= 0.05) + int(0.2 <= r["mean"][1] <= 0.3)


def fmt(v, f="{:.0f}"):
    return "∞" if not np.isfinite(v) else f.format(v)


def table(rows):
    print(f"論文1 図19：往復の周期 {PAPER['period']}、端に続けた時間 {PAPER['dwell']} / {PAPER['med']} / {PAPER['cv']}、"
          f"端に 3/4 以上 {PAPER['end75']}、区画 {' / '.join(map(str, PAPER['mean']))}")
    print(f"論文1版の基準（砂16）：{BASE_P1['period']}、{BASE_P1['dwell']} / {BASE_P1['med']} / {BASE_P1['cv']}、{BASE_P1['end75']}、"
          f"{' / '.join(map(str, BASE_P1['mean']))}")
    print("条件 | L | wall_dir | 往復の周期 中央値（範囲） | 端に続けた時間 平均/中央値/変動係数 | 端に3/4以上 | 区画 左/中/右 | "
          "最大の塊 | 動いた割合 | |R|（でたらめなら） | |R| 500平均 | 目安")
    for r in rows:
        print(f"{r['cond']} | {r['L']:g} | {r['wall_dir']} | {fmt(r['period'])}（{fmt(r['pmin'])}〜{fmt(r['pmax'])}） | "
              f"{fmt(r['dwell'])} / {fmt(r['med'])} / {fmt(r['cv'], '{:.2f}')} | {r['end75']:.2f} | "
              f"{' / '.join(f'{x:.2f}' for x in r['mean'])} | {r['cluster']:.2f} | {r['moved']:.2f} | "
              f"{fmt(r['absR'], '{:.2f}')}（{fmt(r['absR_rand'], '{:.2f}')}） | {fmt(r['absR_blk'], '{:.2f}')} | {score(r)}/4")


def plot(results, rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = ["Yu Gothic", "MS Gothic", "sans-serif"]
    cols = ["#68c6f2", "#fa76ae", "#a9dc70"]
    show = [i for i, (c, L, wd) in enumerate(JOBS) if L == 6.0 and wd != "none"]
    fig, axes = plt.subplots(len(show), 1, figsize=(10, 1.2 * len(show)), sharex=True)
    for ax, i in zip(axes, show):
        r0 = next(r for r in results if r["i"] == i and r["seed"] == 0)
        rc = np.asarray(r0["rc"])
        t = BURN + np.arange(len(rc))
        ax.stackplot(t, rc.T, colors=cols, step="post")
        ax.set_xlim(t[0], t[-1]); ax.set_ylim(0, 40); ax.set_yticks([0, 20, 40])
        c, L, wd = JOBS[i]
        ax.set_title(f"{c} L={L:g} {wd}：往復の周期 {fmt(r0['period'])}（10 シードの中央値 {fmt(rows[i]['period'])}）", fontsize=8)
    axes[-1].set_xlabel("ステップ")
    fig.suptitle("砂21：論文2版、容器 30×15・N=40（seed 0、論文1 図19 と同じ形、L=6）", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.99))
    fig.savefig(OUT_FIG, dpi=90)
    print(f"図：{OUT_FIG.relative_to(ROOT)}")


if __name__ == "__main__":
    if "table" in sys.argv:
        results = json.loads(OUT_JSON.read_text(encoding="utf-8"))
    else:
        with ProcessPoolExecutor() as ex:
            results = list(ex.map(run, [(i, s) for i in range(len(JOBS)) for s in SEEDS], chunksize=2))
        OUT_JSON.write_text(json.dumps(results), encoding="utf-8")
    rows = summarize(results)
    table(rows)
    plot(results, rows)
