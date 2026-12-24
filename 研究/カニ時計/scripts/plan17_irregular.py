"""
plan17_irregular.py — 砂17：論文1版・θ で速度一致・random で、往復が不規則で端に集まりすぎる理由を調べる（12/7）

設定は砂16 で決めたもの：model/hourglass_paper1.py、vm_source="theta"、R_M=2・P=10・α=0.5・R_W=2、容器 30×15・N=40、L=4・R_Nf=2。
式(10a) のランダムを引くタイミングを2通りで比べる
  wall_dir="random"：毎ステップ 1/2 ずつ（文面どおり）
  wall_dir="once"  ：N_W に入ったステップで 1/2 ずつ決め、N_W にいる間は同じほう（回る向き）を使う
5 シード × 10000 ステップ（500 ステップ捨てる）

測るもの
  1. 砂10 と同じ：往復の周期・端に続けていた時間（7 ステップごとに平均して数える）、片方の端に 3/4 以上、区画の平均、動いた割合
  2. ステップごとの様子：壁の近くの個体（式(10a) で θ を書き換えた個体）の割合、動いた割合、最大の塊、
     回る向きの混ざり方（反時計回りと時計回りの少ないほうの割合。0 なら全員同じ向き、0.5 なら半々）
     回る向きは、容器の中心線に下ろした向き（中心線から個体へ）と θ の外積の符号（正＝反時計回り）
  ステップを「端に半分以上いる状態が 100 ステップ以上続いた中（長く留まる）」「30 ステップ未満で終わった中（すぐ移る）」
  「どちらの端にも半分いない（移動中）」に分けて、2 の平均を比べる（1 ステップごとの状態で分ける）

使い方（研究/カニ時計/ で）
    py -3.14 scripts/plan17_irregular.py          # 計算して data/plan17_irregular.json と fig/plan17_irregular.png
    py -3.14 scripts/plan17_irregular.py plot     # json から表と図だけ作り直す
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
from hourglass_paper1 import CrabHourglassPaper1, region_counts, largest_cluster  # noqa: E402
from plan10_theta_random import end_states, crossings_and_dwell, dwell_stats, paper_fig19  # noqa: E402

COND = dict(P=10, alpha=0.5, R_M=2, R_W=2.0, vm_source="theta")
WALL_DIRS = ["random", "once"]
SEEDS = range(5)
BURN, T = 500, 10000
LONG, SHORT = 100, 30
OUT_JSON = ROOT / "data" / "plan17_irregular.json"
OUT_FIG = ROOT / "fig" / "plan17_irregular.png"


def rotation_mix(m):
    """回る向きの混ざり方：反時計回りと時計回りの少ないほうの割合（中心線の上にいる個体は数えない）"""
    r = m.arena_w / 2
    xa, xb, yc = m.x0 + r, m.x1 - r, (m.S - 1) / 2
    px, py = m.position[:, 0].astype(float), m.position[:, 1].astype(float)
    nx, ny = px - np.clip(px, xa, xb), py - yc
    cross = nx * np.sin(m.theta) - ny * np.cos(m.theta)
    ok = np.hypot(nx, ny) > 0.5
    if not ok.any():
        return np.nan
    ccw = float(np.mean(cross[ok] > 0))
    return min(ccw, 1 - ccw)


def run(args):
    wd, seed = args
    m = CrabHourglassPaper1(seed=seed, wall_dir=wd, **COND)
    rc, near, moved, lc, mix = [], [], [], [], []
    for t in range(BURN + T):
        m.step()
        if t >= BURN:
            rc.append(region_counts(m.position, m.x0, m.x1))
            near.append(float(m.near_wall.mean()))
            moved.append(float((np.abs(m.last_displacement).sum(1) > 0).mean()))
            lc.append(largest_cluster(m.position))
            mix.append(rotation_mix(m))
    rc = np.asarray(rc)
    N = m.N
    # 1. 砂10 と同じ測り方（7 ステップごとに平均）
    k = 7
    blk = rc[:len(rc) // k * k].reshape(-1, k, 3).mean(1)
    n_sm, runs_sm = crossings_and_dwell(end_states(blk[:, 0], blk[:, 2], N), dt=k)
    dwell, med, cv = dwell_stats(runs_sm)
    # 2. ステップを 長く留まる / すぐ移る / 移動中 に分ける（1 ステップごとの状態）
    s = end_states(rc[:, 0], rc[:, 2], N)
    cls = np.full(len(s), "", dtype=object)
    start = 0
    for t in range(1, len(s) + 1):
        if t == len(s) or s[t] != s[start]:
            L = t - start
            if s[start] < 0:
                cls[start:t] = "移動中"
            elif L >= LONG:
                cls[start:t] = "長く留まる"
            elif L < SHORT:
                cls[start:t] = "すぐ移る"
            start = t
    diag = {}
    for c in ("長く留まる", "すぐ移る", "移動中"):
        sel = cls == c
        diag[c] = dict(frac=float(sel.mean()),
                       **{name: (float(np.nanmean(np.asarray(v)[sel])) if sel.any() else np.nan)
                          for name, v in (("near", near), ("moved", moved), ("lc", lc), ("mix", mix))})
    return dict(wall_dir=wd, seed=seed, period_sm=(2 * T / n_sm if n_sm else np.inf), dwell=dwell, med=med, cv=cv,
                end75=float(np.mean((rc[:, 0] >= 0.75 * N) | (rc[:, 2] >= 0.75 * N))),
                mean=(rc.mean(0) / N).tolist(), moved=float(np.mean(moved)), mix=float(np.nanmean(mix)), diag=diag,
                rc=rc[:3000].tolist() if seed == 0 else None,
                mix_series=mix[:3000] if seed == 0 else None)


def table(results):
    pp = paper_fig19()
    print(f"論文1 図19：往復の周期 {pp['period_cross']:.0f}、端に続けた時間 平均 {pp['dwell']:.0f}・中央値 {pp['dwell_med']:.0f}・"
          f"変動係数 {pp['dwell_cv']:.2f}、端に 3/4 以上 0.14、区画の平均 0.34 / 0.26 / 0.41")
    print("1. wall_dir | 往復の周期（5シードの平均） | 端に続けた時間 平均/中央値/変動係数 | 端に3/4以上 | 区画の平均 | 動いた割合 | 回る向きの混ざり方")
    for wd in WALL_DIRS:
        a = [r for r in results if r["wall_dir"] == wd]
        print(f"   {wd:6s} | {np.mean([r['period_sm'] for r in a]):.0f}（{', '.join(f'{r['period_sm']:.0f}' for r in a)}） | "
              f"{np.nanmean([r['dwell'] for r in a]):.0f} / {np.nanmean([r['med'] for r in a]):.0f} / {np.nanmean([r['cv'] for r in a]):.2f} | "
              f"{np.mean([r['end75'] for r in a]):.2f} | {' / '.join(f'{x:.2f}' for x in np.mean([r['mean'] for r in a], 0))} | "
              f"{np.mean([r['moved'] for r in a]):.2f} | {np.mean([r['mix'] for r in a]):.2f}")
    print("2. wall_dir 区分 | ステップの割合 | 壁の近くの個体 | 動いた割合 | 最大の塊 | 回る向きの混ざり方")
    for wd in WALL_DIRS:
        a = [r for r in results if r["wall_dir"] == wd]
        for c in ("長く留まる", "すぐ移る", "移動中"):
            v = {k: np.nanmean([r["diag"][c][k] for r in a]) for k in ("frac", "near", "moved", "lc", "mix")}
            print(f"   {wd:6s} {c:5s} | {v['frac']:.2f} | {v['near']:.2f} | {v['moved']:.2f} | {v['lc']:.2f} | {v['mix']:.2f}")


def plot(results):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = ["Yu Gothic", "MS Gothic", "sans-serif"]
    cols = ["#68c6f2", "#fa76ae", "#a9dc70"]
    fig, axes = plt.subplots(2 * len(WALL_DIRS), 1, figsize=(10, 2.0 * 2 * len(WALL_DIRS)), sharex=True,
                             gridspec_kw=dict(height_ratios=[2, 1] * len(WALL_DIRS)))
    for j, wd in enumerate(WALL_DIRS):
        r0 = next(r for r in results if r["wall_dir"] == wd and r["seed"] == 0)
        rc = np.asarray(r0["rc"])
        t = BURN + np.arange(len(rc))
        ax, bx = axes[2 * j], axes[2 * j + 1]
        ax.stackplot(t, rc.T, colors=cols, step="post")
        ax.set_xlim(t[0], t[-1]); ax.set_ylim(0, 40); ax.set_yticks([0, 20, 40])
        ax.set_title(f"wall_dir={wd}：区画の個体数（往復の周期 {r0['period_sm']:.0f}）", fontsize=9)
        bx.plot(t, r0["mix_series"], color="k", lw=0.5)
        bx.set_ylim(0, 0.55); bx.set_ylabel("向きの\n混ざり方", fontsize=8)
    axes[-1].set_xlabel("ステップ")
    fig.suptitle("砂17：論文1版・θ で速度一致・R_M=2・P=10・α=0.5、容器 30×15・N=40（seed 0）。"
                 "下段は回る向きの混ざり方（0＝全員同じ向き、0.5＝半々）", fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(OUT_FIG, dpi=100)
    print(f"図：{OUT_FIG.relative_to(ROOT)}")


if __name__ == "__main__":
    if "plot" in sys.argv:
        results = json.loads(OUT_JSON.read_text(encoding="utf-8"))
    else:
        with ProcessPoolExecutor() as ex:
            results = list(ex.map(run, [(wd, s) for wd in WALL_DIRS for s in SEEDS]))
        OUT_JSON.parent.mkdir(exist_ok=True)
        OUT_JSON.write_text(json.dumps(results), encoding="utf-8")
    table(results)
    plot(results)
