"""計画Y の集計と図（12/1）。planY_density_norm.py の結果から作る。
密度の割り方3通り（/N、/摂動なし平均、/摂動なし最大）× 区画 Ls=5・10・25 × 設定4つを、論文の図10・図11 と比べる。
論文の値は図を目で読んだもの（図11 の密度は 論文1_図をつくる.ipynb と同じ。図10 は 12/1 に読んだ）。
横軸は論文と同じ「内部の揺らぎ」＝P/30。P=1 が摂動なし（外部摂動なし・可能的遷移1本）。
出力：fig54（図10 左右）、fig55（図11）、report_data/planY_summary.json
使い方: python planY_analyze.py
"""
import collections
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.family"] = ["Yu Gothic", "Meiryo", "MS Gothic"]
HERE = Path(__file__).resolve().parents[1]  # report_scripts/（12/10 に下のフォルダへ移した）
DATA, FIG = HERE.parent / "report_data", HERE.parent / "report_fig"
R = json.loads((DATA / "planY_density_norm.json").read_text(encoding="utf-8"))
SETS = list(dict.fromkeys(r["tag"] for r in R))
LSS = (5, 10, 25)
NORMS = ("/N", "/摂動なし平均", "/摂動なし最大")

# ---- 論文の値（目で読んだもの）----
# 図11 の密度（横軸は P）
FIG11_DENS = {0.3: {1.5: 0.31, 4: 0.89, 6: 0.80, 8: 0.62, 10: 0.67, 12: 0.65, 14: 0.61, 15: 0.70, 17: 0.78,
                    19: 0.86, 21: 0.88, 24: 0.91, 30: 0.93},
              0.6: {1.5: 0.32, 4: 0.83, 6: 0.82, 8: 0.74, 10: 0.75, 12: 0.73, 13: 0.77, 15: 0.82, 18: 0.85,
                    20: 0.88, 24: 0.91, 30: 0.95}}
# 図10 右（α=0.7、横軸は P/30）
FIG10R_DENS = {1.0: 0.30, 2: 0.35, 3: 0.47, 4: 0.86, 5: 0.92, 6: 0.85, 8: 0.73, 9: 0.75, 10: 0.74, 12: 0.80,
               15: 0.85, 18: 0.88, 20: 0.90, 24: 0.92, 30: 0.93}
FIG10R_POL = {1.0: 0.5, 2: 0.25, 3: 0.15, 4: 0.12, 6: 0.10, 10: 0.10, 15: 0.12, 20: 0.13, 30: 0.14}
# 図10 左（相互予期なし、横軸は外部摂動の強さ）
FIG10L_DENS = {0.0: 1.0, 0.02: 0.5, 0.05: 0.47, 0.08: 0.5, 0.1: 0.48, 0.13: 0.3, 0.15: 0.2, 0.2: 0.17, 0.3: 0.16,
               0.5: 0.15, 1.0: 0.15}
FIG10L_POL = {0.0: 1.0, 0.02: 0.95, 0.05: 0.85, 0.08: 0.75, 0.1: 0.5, 0.13: 0.25, 0.15: 0.12, 0.2: 0.08,
              0.3: 0.07, 0.5: 0.07, 1.0: 0.07}

g = collections.defaultdict(list)
for r in R:
    key = (r["kind"], r["tag"], r["P"], r["alpha"] if r["P"] > 1 else None, r["eps"])
    g[key].append(r)


def mean(key, field):
    return float(np.mean([r[field] for r in g[key]]))


def ref(tag, Ls, how):
    k = ("P", tag, 1, None, 0.0)
    return 1.0 if how == "/N" else mean(k, f"d{Ls}" if how == "/摂動なし平均" else f"d{Ls}max")


def curve_P(tag, alpha, Ls, how, field="d"):
    Ps = sorted({k[2] for k in g if k[0] == "P" and k[1] == tag})
    xs, ys = [], []
    for P in Ps:
        k = ("P", tag, P, alpha if P > 1 else None, 0.0)
        xs.append(P)
        ys.append(mean(k, "pol") if field == "pol" else mean(k, f"d{Ls}") / ref(tag, Ls, how))
    return np.array(xs), np.array(ys)


def curve_eps(tag, Ls, how, field="d"):
    es = sorted({k[4] for k in g if k[0] == "ext" and k[1] == tag} | {0.0})
    ys = []
    for e in es:
        k = ("P", tag, 1, None, 0.0) if e == 0 else ("ext", tag, 1, None, e)
        ys.append(mean(k, "pol") if field == "pol" else mean(k, f"d{Ls}") / ref(tag, Ls, how))
    return np.array(es), np.array(ys)


def rmse(xs, ys, paper):
    px = np.array(sorted(paper)); py = np.array([paper[x] for x in px])
    m = (xs >= px.min()) & (xs <= px.max())
    return float(np.sqrt(np.mean((ys[m] - np.interp(xs[m], px, py)) ** 2)))


# ---- 誤差の表 ----
summary = []
for tag in SETS:
    for Ls in LSS:
        for how in NORMS:
            e10r = rmse(*curve_P(tag, 0.7, Ls, how), FIG10R_DENS)
            e11 = np.mean([rmse(*curve_P(tag, a, Ls, how), FIG11_DENS[a]) for a in (0.3, 0.6)])
            e10l = rmse(*curve_eps(tag, Ls, how), FIG10L_DENS)
            x, y = curve_P(tag, 0.6, Ls, how)
            summary.append(dict(tag=tag, Ls=Ls, norm=how, rmse10R=round(e10r, 3), rmse11=round(float(e11), 3),
                                rmse10L=round(e10l, 3), total=round((e10r + e11 + e10l) / 3, 3),
                                ref_mean=round(ref(tag, Ls, "/摂動なし平均"), 3), ref_max=round(ref(tag, Ls, "/摂動なし最大"), 3),
                                P30_a06=round(float(y[x == 30][0]), 2), P2_a06=round(float(y[x == 2][0]), 2)))
summary.sort(key=lambda d: d["total"])
(DATA / "planY_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
print("設定      Ls 割り方        図10右 図11 図10左 平均  基準(平均/最大) P=2 P=30 (α=0.6)")
for d in summary:
    print(f"{d['tag']:6s} {d['Ls']:3d} {d['norm']:10s} {d['rmse10R']:.2f} {d['rmse11']:.2f} {d['rmse10L']:.2f} "
          f"{d['total']:.2f}  {d['ref_mean']:.2f}/{d['ref_max']:.2f}  {d['P2_a06']:.2f} {d['P30_a06']:.2f}")

# ---- 図：一番よい組み合わせ（設定ごと）と、今までの /N・Ls=25 ----
best_per_set = {}
for d in summary:
    best_per_set.setdefault(d["tag"], d)
COL = {"移動1倍": "tab:blue", "移動2倍": "tab:orange", "θ1倍": "tab:green", "文面どおり": "tab:gray"}


def paper_plot(ax, paper, scale=1.0, **kw):
    px = sorted(paper)
    ax.plot([x * scale for x in px], [paper[x] for x in px], "k--", lw=1.5, **kw)


for figno, how_list, fname in [(54, None, "fig54_planY_fig10.png")]:
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    for row, mode in enumerate(["best", "N25"]):
        for tag in SETS:
            d = best_per_set[tag] if mode == "best" else next(x for x in summary if x["tag"] == tag and x["Ls"] == 25 and x["norm"] == "/N")
            lab = f"{tag}（Ls={d['Ls']}、{d['norm']}）"
            x, y = curve_eps(tag, d["Ls"], d["norm"]); axes[row, 0].plot(x, y, "o-", color=COL[tag], ms=3, label=lab)
            x, y = curve_P(tag, 0.7, d["Ls"], d["norm"]); axes[row, 1].plot(x / 30, y, "o-", color=COL[tag], ms=3, label=lab)
            x, y = curve_P(tag, 0.7, d["Ls"], d["norm"], "pol"); axes[row, 2].plot(x / 30, y, "o-", color=COL[tag], ms=3, label=tag)
        paper_plot(axes[row, 0], FIG10L_DENS, label="論文 図10左")
        paper_plot(axes[row, 1], FIG10R_DENS, 1 / 30, label="論文 図10右")
        paper_plot(axes[row, 2], FIG10R_POL, 1 / 30, label="論文 図10右")
        head = "設定ごとに一番合う割り方・Ls" if mode == "best" else "今まで（/N、Ls=25）"
        axes[row, 0].set_title(f"図10左の密度（相互予期なし＋外部摂動）\n{head}", fontsize=10)
        axes[row, 1].set_title(f"図10右の密度（α=0.7）\n{head}", fontsize=10)
        axes[row, 2].set_title("図10右の整列度（α=0.7）", fontsize=10)
        axes[row, 0].set_xlabel("外部摂動の強さ ε（θ += ε·π·U[−1,1]）")
        for ax in axes[row, 1:]:
            ax.set_xlabel("内部の揺らぎ（P/30）")
        for ax in axes[row]:
            ax.set_ylim(0, 1.6); ax.axhline(1, color="k", lw=0.5); ax.legend(fontsize=7)
    fig.suptitle("fig54　密度を「摂動なしの密度」で割ったときの図10（3シードの平均）")
    fig.tight_layout(); fig.savefig(FIG / fname, dpi=110); plt.close(fig)

fig, axes = plt.subplots(2, 4, figsize=(18, 8))
for col, a in enumerate((0.3, 0.4, 0.5, 0.6)):
    for row, mode in enumerate(["best", "N25"]):
        ax = axes[row, col]
        for tag in SETS:
            d = best_per_set[tag] if mode == "best" else next(x for x in summary if x["tag"] == tag and x["Ls"] == 25 and x["norm"] == "/N")
            x, y = curve_P(tag, a, d["Ls"], d["norm"]); ax.plot(x / 30, y, "o-", color=COL[tag], ms=3, label=f"{tag} 密度（Ls={d['Ls']}、{d['norm']}）")
            x, y = curve_P(tag, a, d["Ls"], d["norm"], "pol"); ax.plot(x / 30, y, "s:", color=COL[tag], ms=3)
        if a in FIG11_DENS:
            paper_plot(ax, FIG11_DENS[a], 1 / 30, label="論文 図11 の密度")
        ax.set_title(f"α={a}　" + ("一番合う割り方" if mode == "best" else "今まで（/N、Ls=25）"), fontsize=10)
        ax.set_ylim(0, 1.6); ax.axhline(1, color="k", lw=0.5); ax.set_xlabel("内部の揺らぎ（P/30）")
        if col == 0:
            ax.legend(fontsize=6)
fig.suptitle("fig55　図11（実線＝密度、点線＝整列度。黒の破線は論文の密度）")
fig.tight_layout(); fig.savefig(FIG / "fig55_planY_fig11.png", dpi=110)
print("ok")
