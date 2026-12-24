"""
plan31_arena.py — 砂31：論文3 のアリーナとカニの甲長から、容器の大きさを決め直して比べる（12/19）

論文3 2.2節：アリーナは幅 10 cm・長さ 60 cm の両端が丸い通路。2.1節：甲長 約 11〜15 mm。
論文1 5章：1 サイトに多くて 1 個体 ⇒ 1 サイトの1辺＝甲長 として、600 mm・100 mm を甲長で割る。
  甲長 11 mm → 55×9、13 mm → 46×8、15 mm → 40×7。比べる用に今の 30×15。
モデルは model/hourglass_paper2.py の CrabHourglassPaper2 をそのまま（arena_len・arena_w だけ変える）。
設定は論文2版の今の一番近い設定：緑（P=40・α=0.5）・L=4・R_W=2・B・seq・N=40。wall_dir は weighted・random。
500 ステップ捨ててから 10 シード × 10000 ステップ。

測るもの
  砂21 と同じ：往復の周期、端に続けた時間 平均・中央値・変動係数、端に 3/4 以上、区画、最大の塊、動いた割合
  論文3 の測り方
    密度（Fig.5）：半径 50 mm（＝50 / 甲長 サイト。30×15 は 13 mm として数える）の円の中のほかの個体の数の平均。
                  集団の位置（x の中央値）が 端 / 中央 の区画にあるときに分ける（10 ステップごと）
    続けた時間（Fig.6）：23 ステップ（＝7 秒、砂12 と同じ換算）ごとの集団の位置の区画が続いた回数。
                  端の中央値（秒）、中央が 1 回（7 秒）だけで終わった割合

使い方（研究/カニ時計/ で）
    py -3.14 scripts/plan31_arena.py          # 計算して data/plan31_arena.json、表と図
    py -3.14 scripts/plan31_arena.py table    # json から表と図だけ作り直す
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
from hourglass_paper2 import CrabHourglassPaper2, region_counts, largest_cluster  # noqa: E402
from plan10_theta_random import end_states, crossings_and_dwell, dwell_stats  # noqa: E402
import plan21_paper2_baseline as p21  # noqa: E402

# (名前, 長さ, 幅, 甲長 mm)
ARENAS = [("30×15（今）", 30, 15, 13.0), ("55×9（甲長 11 mm）", 55, 9, 11.0),
          ("46×8（甲長 13 mm）", 46, 8, 13.0), ("40×7（甲長 15 mm）", 40, 7, 15.0)]
WALL_DIRS = ["weighted", "random"]
BASE = dict(N=40, P=40, alpha=0.5, L=4.0, R_W=2.0)
JOBS = [(a, wd) for a in range(len(ARENAS)) for wd in WALL_DIRS]
SEEDS = range(10)
BURN, T, K = 500, 10000, 7
REC = 23                                             # 23 ステップ＝7 秒（砂12）
OUT_JSON = ROOT / "data" / "plan31_arena.json"
OUT_FIG = ROOT / "fig" / "plan31_arena.png"


def runs_of(seq):
    """同じ値が続いた (値, 長さ) の列"""
    out, cur, n = [], seq[0], 1
    for v in seq[1:]:
        if v == cur:
            n += 1
        else:
            out.append((cur, n)); cur, n = v, 1
    out.append((cur, n))
    return out


def run(args):
    i, seed = args
    a, wd = JOBS[i]
    name, Ls, Ws, mm = ARENAS[a]
    m = CrabHourglassPaper2(seed=seed, wall_dir=wd, arena_len=Ls, arena_w=Ws, **BASE)
    N = m.N
    Lx = m.x1 - m.x0
    rad = 50.0 / mm
    rc, moved, clus = [], [], []
    dens = {0: [], 1: []}                            # 0：集団の位置が端、1：中央
    regs = []
    for t in range(BURN + T):
        m.step()
        if t < BURN:
            continue
        rc.append(region_counts(m.position, m.x0, m.x1))
        moved.append(float((np.abs(m.last_displacement).sum(1) > 0).mean()))
        xmed = np.median(m.position[:, 0])
        reg = int(np.clip((xmed - m.x0) / Lx * 3, 0, 2.999))
        if (t - BURN) % REC == 0:
            regs.append(reg)
        if t % 10 == 0:
            clus.append(largest_cluster(m.position))
            p = m.position.astype(float)
            d2 = ((p[:, None, :] - p[None, :, :]) ** 2).sum(-1)
            dens[1 if reg == 1 else 0].append(float(((d2 <= rad * rad).sum(1) - 1).mean()))
    rc = np.asarray(rc, float)
    blk = rc[:len(rc) // K * K].reshape(-1, K, 3).mean(1)
    n, runs = crossings_and_dwell(end_states(blk[:, 0], blk[:, 2], N), dt=K)
    dwell, med, cv = dwell_stats(runs)
    rr = runs_of(regs)[1:-1]                         # 最初と最後は途中で切れているので除く
    end_runs = [k for v, k in rr if v != 1]
    mid_runs = [k for v, k in rr if v == 1]
    return dict(i=i, seed=seed, period=(2 * T / n if n else np.inf), dwell=dwell, med=med, cv=cv,
                end75=float(np.mean((rc[:, 0] >= 0.75 * N) | (rc[:, 2] >= 0.75 * N))), mean=(rc.mean(0) / N).tolist(),
                moved=float(np.mean(moved)), cluster=float(np.mean(clus)),
                dens_end=float(np.mean(dens[0])) if dens[0] else np.nan,
                dens_mid=float(np.mean(dens[1])) if dens[1] else np.nan,
                end_sec=float(np.median(end_runs) * 7) if end_runs else np.nan,
                mid_one=float(np.mean(np.asarray(mid_runs) == 1)) if mid_runs else np.nan,
                rc=rc[:3000].tolist() if seed == 0 else None)


def summarize(results):
    rows = []
    for i, (a, wd) in enumerate(JOBS):
        rs = [r for r in results if r["i"] == i]
        per = np.array([r["period"] for r in rs])
        row = dict(name=ARENAS[a][0], wd=wd, period=float(np.median(per)), pmin=float(per.min()), pmax=float(per.max()))
        for k in ["dwell", "med", "cv", "end75", "moved", "cluster", "dens_end", "dens_mid", "end_sec", "mid_one"]:
            row[k] = float(np.nanmean([r[k] for r in rs]))
        row["mean"] = np.mean([r["mean"] for r in rs], 0).tolist()
        rows.append(row)
    return rows


def table(rows):
    f = p21.fmt
    print("論文1 図19：往復の周期 278、端に続けた時間 55 / 59 / 0.61、端に 3/4 以上 0.14、区画 0.34 / 0.26 / 0.41")
    print("論文3（N=40）：密度（半径 50 mm）端 8〜10・中央 約 5（比 1.6〜2）、続けた時間 端は 14〜35 秒が多く、中央はほとんど 7 秒未満")
    print("容器 | 選び方 | 往復の周期 中央値（範囲） | 端に続けた時間 平均/中央値/変動係数 | 端に3/4以上 | 区画 左/中/右 | 最大の塊 | 動いた割合 | 目安 | 密度 端/中央（比） | 端に続けた秒 中央値 | 中央が7秒だけ")
    for r in rows:
        print(f"{r['name']} | {r['wd']} | {f(r['period'])}（{f(r['pmin'])}〜{f(r['pmax'])}） | "
              f"{f(r['dwell'])} / {f(r['med'])} / {f(r['cv'], '{:.2f}')} | {r['end75']:.2f} | "
              f"{' / '.join(f'{x:.2f}' for x in r['mean'])} | {r['cluster']:.2f} | {r['moved']:.2f} | {p21.score(r)}/4 | "
              f"{r['dens_end']:.1f} / {r['dens_mid']:.1f}（{r['dens_end'] / r['dens_mid']:.2f}） | {f(r['end_sec'])} | {f(r['mid_one'], '{:.2f}')}")


def plot(results, rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = ["Yu Gothic", "Meiryo", "MS Gothic"]
    fig, axes = plt.subplots(len(JOBS), 1, figsize=(11, 1.5 * len(JOBS)), sharex=True)
    for i, ax in enumerate(axes):
        r0 = next(r for r in results if r["i"] == i and r["seed"] == 0)
        rc = np.asarray(r0["rc"])
        rc = rc[:len(rc) // K * K].reshape(-1, K, 3).mean(1)
        x = np.arange(len(rc)) * K
        ax.stackplot(x, rc.T, colors=["#4C72B0", "#C44E52", "#55A868"], alpha=0.8)
        ax.set_ylim(0, 40); ax.set_ylabel("個体数")
        ax.set_title(f"{rows[i]['name']}・{rows[i]['wd']}（seed 0、青 左・赤 中央・緑 右）", fontsize=9, loc="left")
    axes[-1].set_xlabel("ステップ")
    fig.tight_layout()
    fig.savefig(OUT_FIG, dpi=110)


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
