"""
plan32_density.py — 砂32：モデルの塊が論文3 より詰まっている理由と、密度を決めているものを調べる（12/19）

論文3 3.3節・Fig.5：半径 50 mm の円の中の個体数の平均（密度）を、集団の位置ごとに見る。N=40 で端 8〜10・中央 約 5。
1 サイト＝甲長 13 mm（砂31）として半径 3.8 サイト。換算が違うときのために半径 2・3 サイトも出す。

(1) 容器 30×15・N=40・R_W=2・B・seq：青・赤・緑 × L=6・4 × wall_dir weighted・random（12 通り）
(2) 壁のないトーラス（SoldierCrabSwarm_paper2_best、S=50・N=40）：青・赤・緑 × L=6・4（6 通り）
10 シード × 10000 ステップ（500 捨てる）。密度と塊の形は 10 ステップごと。

測るもの
  密度（半径 3.8・3・2 サイト）を、容器では集団の位置（x の中央値）が長さを 10 等分したどの区分にあるかで分けて平均
  塊の形：長さ方向・幅方向の四分位の幅（容器のみ。トーラスは群れの向きによらない最大の塊だけ）、最大の塊
  相互予期で動いた割合（容器のみ、m.last_rule）

使い方（研究/カニ時計/ で）
    py -3.14 scripts/plan32_density.py          # 計算して data/plan32_density.json、表と図
    py -3.14 scripts/plan32_density.py table    # json から表と図だけ作り直す
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent                                   # 研究/カニ時計/
sys.path.insert(0, str(ROOT / "model"))
sys.path.insert(0, str(ROOT.parent / "モデル検証"))   # 研究/モデル検証/（model.MAM_basic_paper2_best）
from hourglass_paper2 import CrabHourglassPaper2, CONDITIONS, largest_cluster  # noqa: E402
from model.MAM_basic_paper2_best import SoldierCrabSwarm_paper2_best  # noqa: E402

CONDS = ["青", "赤", "緑"]
LS = [6.0, 4.0]
JOBS = ([("容器", c, L, wd) for c in CONDS for L in LS for wd in ("weighted", "random")]
        + [("トーラス", c, L, None) for c in CONDS for L in LS])
RADII = [50 / 13, 3.0, 2.0]
NB = 10
SEEDS = range(10)
BURN, T = 500, 10000
OUT_JSON = ROOT / "data" / "plan32_density.json"
OUT_FIG = ROOT / "fig" / "plan32_density.png"


def neighbors(pos, S=None):
    """半径ごとの、ほかの個体の数の平均。S を渡すとトーラスで距離を測る"""
    d = (pos[:, None, :] - pos[None, :, :]).astype(float)
    if S is not None:
        d = (d + S / 2) % S - S / 2
    d2 = (d ** 2).sum(-1)
    return [float(((d2 <= r * r).sum(1) - 1).mean()) for r in RADII]


def run(args):
    i, seed = args
    kind, c, L, wd = JOBS[i]
    if kind == "容器":
        m = CrabHourglassPaper2(seed=seed, L=L, wall_dir=wd, **CONDITIONS[c])
        Lx = m.x1 - m.x0
    else:
        m = SoldierCrabSwarm_paper2_best(N=40, S=50, L=L, seed=seed, **CONDITIONS[c])
    dens_bin = np.zeros((NB, len(RADII))); nbin = np.zeros(NB)
    dens_all, clus, iq_x, iq_y, ma = [], [], [], [], []
    for t in range(BURN + T):
        m.step()
        if t < BURN or t % 10:
            continue
        pos = m.position
        if kind == "容器":
            nb = neighbors(pos)
            b = int(np.clip((np.median(pos[:, 0]) - m.x0) / Lx * NB, 0, NB - 1))
            dens_bin[b] += nb; nbin[b] += 1
            q = np.percentile(pos, [25, 75], axis=0)
            iq_x.append(float(q[1, 0] - q[0, 0])); iq_y.append(float(q[1, 1] - q[0, 1]))
            ma.append(float(np.mean(m.last_rule == 0)))
        else:
            nb = neighbors(pos, m.S)
        dens_all.append(nb)
        clus.append(largest_cluster(pos) if kind == "容器" else np.nan)
    return dict(i=i, seed=seed, dens=np.mean(dens_all, 0).tolist(),
                dens_bin=(dens_bin / np.maximum(nbin, 1)[:, None]).tolist(), nbin=nbin.tolist(),
                cluster=float(np.nanmean(clus)) if kind == "容器" else np.nan,
                iq_x=float(np.mean(iq_x)) if iq_x else np.nan, iq_y=float(np.mean(iq_y)) if iq_y else np.nan,
                ma=float(np.mean(ma)) if ma else np.nan)


def summarize(results):
    rows = []
    for i, (kind, c, L, wd) in enumerate(JOBS):
        rs = [r for r in results if r["i"] == i]
        nbin = np.sum([r["nbin"] for r in rs], 0)
        db = np.sum([np.asarray(r["dens_bin"]) * np.asarray(r["nbin"])[:, None] for r in rs], 0) / np.maximum(nbin, 1)[:, None]
        ends = np.r_[0:3, NB - 3:NB]; mid = np.r_[4:6]       # 端の区画にほぼ当たる左右 3 区分と、真ん中 2 区分
        def wmean(idx):
            w = nbin[idx]
            return (db[idx] * w[:, None]).sum(0) / max(w.sum(), 1)
        rows.append(dict(kind=kind, c=c, L=L, wd=wd, dens=np.mean([r["dens"] for r in rs], 0).tolist(),
                         dens_bin=db.tolist(), frac_bin=(nbin / max(nbin.sum(), 1)).tolist(),
                         end=wmean(ends).tolist(), mid=wmean(mid).tolist(),
                         cluster=float(np.nanmean([r["cluster"] for r in rs])),
                         iq_x=float(np.nanmean([r["iq_x"] for r in rs])), iq_y=float(np.nanmean([r["iq_y"] for r in rs])),
                         ma=float(np.nanmean([r["ma"] for r in rs]))))
    return rows


def table(rows):
    print("論文3 Fig.5（N=40、半径 50 mm）：端 8〜10・中央 約 5（比 1.6〜2）")
    print("場 | 条件 | L | 選び方 | 密度 r=3.8 / 3 / 2（全体） | r=3.8 端 / 中央（比） | 最大の塊 | 四分位の幅 長さ / 幅 | 相互予期の割合")
    for r in rows:
        d = r["dens"]; e, m_ = r["end"][0], r["mid"][0]
        print(f"{r['kind']} | {r['c']} | {r['L']:g} | {r['wd'] or '-'} | {d[0]:.1f} / {d[1]:.1f} / {d[2]:.1f} | "
              f"{e:.1f} / {m_:.1f}（{e / m_ if m_ > 0 else np.nan:.2f}） | {r['cluster']:.2f} | {r['iq_x']:.1f} / {r['iq_y']:.1f} | {r['ma']:.2f}")


def plot(rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = ["Yu Gothic", "Meiryo", "MS Gothic"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    x = (np.arange(NB) + 0.5) / NB * 600                     # 論文3 と同じ mm の目盛（容器の長さ＝600 mm として）
    for ax, wd in zip(axes, ("weighted", "random")):
        for r in rows:
            if r["kind"] != "容器" or r["wd"] != wd:
                continue
            db = np.asarray(r["dens_bin"])[:, 0]
            ok = np.asarray(r["frac_bin"]) > 0.005
            ax.plot(x[ok], db[ok], "o-", label=f"{r['c']} L={r['L']:g}")
        ax.axhspan(8, 10, color="0.85", zorder=0); ax.axhline(5, color="0.6", ls="--", zorder=0)
        ax.set_title(f"容器 30×15・{wd}（灰色：論文3 の端 8〜10、破線：中央 約 5）", fontsize=10)
        ax.set_xlabel("集団の位置（容器の長さを 600 mm として）")
    axes[0].set_ylabel("半径 3.8 サイトの中の個体数")
    axes[0].legend(fontsize=8)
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
    plot(rows)
