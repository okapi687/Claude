"""
plan28_center.py — 砂28：緑・weighted で、群れが中央の区画に長くいる理由を調べる（12/8）

基準（緑 P=40・α=0.5、weighted、読み方 B、L=4、R_W=2）と、速く規則的に往復する α=0.4 を比べる。
容器 30×15・N=40、500 ステップ捨ててから 10 シード × 10000 ステップ。モデルは変えない。

測るもの（区画は region_counts と同じ3等分、集団の位置 X は長さ方向の中央値）
  速さ        ：X が中央・端の区画にいるステップの |ΔX| の平均
  中央の通り方：X が端の区画から中央に入ってから出るまでを1回とし、反対の端へ出たか（通過）、来た側へ戻ったか、1回の長さ
  そろい方    ：動いた個体の sign(Δx) の平均の絶対値（X が中央・端のときに分ける）
  広がり      ：長さ方向の位置の四分位の幅（Q3−Q1）（X が中央・端のときに分ける）
  壁の近さ    ：壁の近く（N_W に壁がある）個体の割合（X が中央・端のときに分ける）
  壁沿いの選び方：壁の近くの個体のうち |cos θ| > 0.5 の個体の sign(cos θ) の平均の絶対値（1 なら全員同じ向き）
                  と、その向きが群れの進む向き（動いた個体の sign(Δx) の多いほう）と同じ割合

使い方（研究/カニ時計/ で）
    py -3.14 scripts/plan28_center.py          # 計算して data/plan28_center.json、表と図
    py -3.14 scripts/plan28_center.py table    # json から表と図だけ作り直す
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent                                   # 研究/カニ時計/
sys.path.insert(0, str(ROOT / "model"))
from hourglass_paper2 import CrabHourglassPaper2, swarm_position  # noqa: E402

SETTINGS = [("基準 α=0.5", dict(P=40, alpha=0.5)), ("α=0.4", dict(P=40, alpha=0.4))]
COMMON = dict(L=4.0, R_W=2.0, wall_dir="weighted")
SEEDS = range(10)
BURN, T = 500, 10000
OUT_JSON = ROOT / "data" / "plan28_center.json"
OUT_FIG = ROOT / "fig" / "plan28_center.png"


def nanmean(a):
    a = np.asarray(a, float)
    return float(np.nanmean(a)) if np.isfinite(a).any() else np.nan


def center_passes(reg, dt=1):
    """端の区画から中央に入ってから出るまでを1回として、反対の端へ出た回数・来た側へ戻った回数・1回の長さ"""
    passes, returns, lens = 0, 0, []
    i = 1
    while i < len(reg):
        if reg[i] == 1 and reg[i - 1] != 1:
            frm, k = reg[i - 1], i
            while k < len(reg) and reg[k] == 1:
                k += 1
            if k < len(reg):
                lens.append((k - i) * dt)
                if reg[k] == frm:
                    returns += 1
                else:
                    passes += 1
            i = k
        else:
            i += 1
    return passes, returns, lens


def run(args):
    j, seed = args
    m = CrabHourglassPaper2(seed=seed, **COMMON, **SETTINGS[j][1])
    Lx = m.x1 - m.x0
    X, align, spread, wall_cons, wall_follow, nearw = [], [], [], [], [], []
    for t in range(BURN + T):
        m.step()
        if t < BURN:
            continue
        X.append(swarm_position(m.position, m.x0))
        dx = m.last_displacement[:, 0]
        mv = dx != 0
        a = float(np.mean(np.sign(dx[mv]))) if mv.any() else 0.0
        align.append(abs(a))
        q1, q3 = np.percentile(m.position[:, 0], [25, 75])
        spread.append(float(q3 - q1))
        nearw.append(float(m.near_wall.mean()))
        nw = m.near_wall & (np.abs(np.cos(m.theta)) > 0.5)
        if nw.any():
            sc = np.sign(np.cos(m.theta[nw]))
            wall_cons.append(float(abs(sc.mean())))
            wall_follow.append(float(np.mean(sc == np.sign(a))) if a != 0 else np.nan)
        else:
            wall_cons.append(np.nan); wall_follow.append(np.nan)
    X = np.asarray(X)
    reg = np.digitize(X, [Lx / 3, 2 * Lx / 3])        # 0 左・1 中央・2 右
    dX = np.abs(np.diff(X, prepend=X[0]))
    cen, end = reg == 1, reg != 1
    passes, returns, lens = center_passes(reg)
    # 7 ステップごとに平均した X でも数える（区画の境目での細かい行き来を除く。砂10 と同じ細かさ）
    Xs = X[:len(X) // 7 * 7].reshape(-1, 7).mean(1)
    p7, r7, l7 = center_passes(np.digitize(Xs, [Lx / 3, 2 * Lx / 3]), dt=7)
    al, sp, wc, wf, nwf = map(np.asarray, (align, spread, wall_cons, wall_follow, nearw))
    return dict(j=j, seed=seed, frac_center=float(cen.mean()),
                speed_center=float(dX[cen].mean()) if cen.any() else np.nan, speed_end=float(dX[end].mean()),
                passes=passes, returns=returns, len_mean=float(np.mean(lens)) if lens else np.nan,
                len_med=float(np.median(lens)) if lens else np.nan,
                passes7=p7, returns7=r7, len7_mean=float(np.mean(l7)) if l7 else np.nan,
                len7_med=float(np.median(l7)) if l7 else np.nan,
                align_center=nanmean(al[cen]), align_end=nanmean(al[end]),
                spread_center=nanmean(sp[cen]), spread_end=nanmean(sp[end]),
                nearw_center=nanmean(nwf[cen]), nearw_end=nanmean(nwf[end]),
                wall_cons_center=nanmean(wc[cen]), wall_cons_end=nanmean(wc[end]),
                wall_follow_center=nanmean(wf[cen]), wall_follow_end=nanmean(wf[end]),
                X=X[:3000].tolist() if seed == 0 else None, align=al[:3000].tolist() if seed == 0 else None)


def table(results):
    keys = [("frac_center", "X が中央の区画にいる割合", "{:.2f}"),
            ("speed_center", "|ΔX|／ステップ（中央）", "{:.2f}"), ("speed_end", "|ΔX|／ステップ（端）", "{:.2f}"),
            ("passes", "中央に入って反対の端へ出た回数", "{:.1f}"), ("returns", "中央に入って来た側へ戻った回数", "{:.1f}"),
            ("len_mean", "中央に入ってから出るまで 平均（ステップ）", "{:.1f}"), ("len_med", "同 中央値", "{:.1f}"),
            ("passes7", "7 ステップ平均の X で：反対の端へ出た回数", "{:.1f}"), ("returns7", "同：来た側へ戻った回数", "{:.1f}"),
            ("len7_mean", "同：中央に入ってから出るまで 平均", "{:.1f}"), ("len7_med", "同 中央値", "{:.1f}"),
            ("align_center", "動いた個体の sign(Δx) のそろい方（中央）", "{:.2f}"), ("align_end", "同（端）", "{:.2f}"),
            ("spread_center", "長さ方向の四分位の幅（中央）", "{:.1f}"), ("spread_end", "同（端）", "{:.1f}"),
            ("nearw_center", "壁の近く（N_W に壁がある）個体の割合（中央）", "{:.2f}"), ("nearw_end", "同（端）", "{:.2f}"),
            ("wall_cons_center", "壁沿いの個体の向きのそろい方（中央）", "{:.2f}"), ("wall_cons_end", "同（端）", "{:.2f}"),
            ("wall_follow_center", "壁沿いの個体が群れの進む向きと同じ割合（中央）", "{:.2f}"), ("wall_follow_end", "同（端）", "{:.2f}")]
    print("測ったもの | " + " | ".join(n for n, _ in SETTINGS) + "（10 シードの平均）")
    for k, name, f in keys:
        vals = [nanmean([r[k] for r in results if r["j"] == j]) for j in range(len(SETTINGS))]
        print(f"{name} | " + " | ".join(f.format(v) for v in vals))
    for j, (n, _) in enumerate(SETTINGS):
        a = [r for r in results if r["j"] == j]
        rr = sum(r["returns"] for r in a) / max(1, sum(r["returns"] + r["passes"] for r in a))
        r7 = sum(r["returns7"] for r in a) / max(1, sum(r["returns7"] + r["passes7"] for r in a))
        print(f"{n}：中央に入ったうち来た側へ戻った割合 {rr:.2f}（7 ステップ平均の X で {r7:.2f}）")


def plot(results):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = ["Yu Gothic", "MS Gothic", "sans-serif"]
    fig, axes = plt.subplots(2 * len(SETTINGS), 1, figsize=(10, 6), sharex=True,
                             gridspec_kw=dict(height_ratios=[2, 1] * len(SETTINGS)))
    for j, (n, _) in enumerate(SETTINGS):
        r0 = next(r for r in results if r["j"] == j and r["seed"] == 0)
        t = BURN + np.arange(len(r0["X"]))
        ax = axes[2 * j]
        ax.plot(t, r0["X"], lw=0.7, color="k")
        for y in (30 / 3, 60 / 3):
            ax.axhline(y, color="#fa76ae", lw=0.8, ls="--")
        ax.set_ylim(0, 30); ax.set_ylabel("集団の位置 X")
        ax.set_title(f"{n}（seed 0）：破線の間が中央の区画", fontsize=9)
        ax2 = axes[2 * j + 1]
        ax2.plot(t, r0["align"], lw=0.5, color="#3b7dd8")
        ax2.set_ylim(0, 1); ax2.set_ylabel("sign(Δx)\nのそろい方", fontsize=8)
    axes[-1].set_xlabel("ステップ")
    fig.suptitle("砂28：緑・weighted・L=4 の集団の位置と、進む向きのそろい方", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(OUT_FIG, dpi=90)
    print(f"図：{OUT_FIG.relative_to(ROOT)}")


if __name__ == "__main__":
    if "table" in sys.argv:
        results = json.loads(OUT_JSON.read_text(encoding="utf-8"))
    else:
        with ProcessPoolExecutor() as ex:
            results = list(ex.map(run, [(j, s) for j in range(len(SETTINGS)) for s in SEEDS]))
        OUT_JSON.write_text(json.dumps(results), encoding="utf-8")
    table(results)
    plot(results)
