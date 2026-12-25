"""12/3 の報告資料の図（make_slides_1203.py で使う）。11/30 の図（make_figs_1130.py）に足すもの。
- s1203_alpha_scale.png：α の倍率（1/π・1/2・1・π/2・2）ごとの論文2 の整列度と青の相互予期（計画Z）
- s1203_flow.png：流れ図どおりの更新順（計画R）と今のモデルの整列度
- s1203_density.png：論文1 の密度を「摂動なしの最大密度」で割ったときの図11（計画Y）
エラーバーは 95% 信頼区間。データは ../検証/report_data/ にある。
使い方: python make_figs_1203.py
"""
import collections
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.family"] = ["Meiryo", "Yu Gothic", "MS Gothic"]
plt.rcParams["font.size"] = 13
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # 報告資料/（12/10 にスクリプトを scripts/ へ移した）
DATA = os.path.join(HERE, "..", "検証", "report_data")
IMG = os.path.join(HERE, "img")
T975 = {3: 4.303, 5: 2.776, 10: 2.262}
COL = {"青": "#1B587C", "赤": "#B42318", "緑": "#2E7D32"}


def load(name):
    with open(os.path.join(DATA, name), encoding="utf-8") as f:
        return json.load(f)


def ci(x):
    x = np.asarray(x, float)
    return T975[len(x)] * x.std(ddof=1) / np.sqrt(len(x))


# ---- 1. α の倍率（計画Z）----
Z = [r for r in load("planZ_alpha_scale.json") if r["paper"] == 2]
KS = ["1/π", "1/2", "1", "π/2", "2"]
PAPER = {"青": 0.2, "赤": 0.93, "緑": 0.35}
fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw=dict(width_ratios=[1.6, 1]))
x = np.arange(len(KS))
for j, c in enumerate(["赤", "緑", "青"]):
    m = [np.mean([r["pol"] for r in Z if r["k"] == k and r["cond"] == c]) for k in KS]
    e = [ci([r["pol"] for r in Z if r["k"] == k and r["cond"] == c]) for k in KS]
    a1.errorbar(x + (j - 1) * 0.12, m, yerr=e, fmt="o-", color=COL[c], capsize=3, lw=2, ms=7, label=f"{c}（モデル）")
    a1.axhline(PAPER[c], color=COL[c], ls="--", lw=1.2)
    a1.text(4.4, PAPER[c] + 0.012, f"論文 {c} {PAPER[c]}", color=COL[c], va="bottom", fontsize=11)
a1.set_xticks(x); a1.set_xticklabels([f"{k}倍" for k in KS]); a1.set_xlim(-0.3, 5.3)
a1.set_ylim(0, 1); a1.set_ylabel("整列度（t=1000〜1500）"); a1.set_title("赤・緑・青の整列度（5シード、95% 信頼区間）")
a1.axvspan(3.7, 4.3, color="#FAEEE2", zorder=0)
a1.legend(loc="upper left", fontsize=11)
ma = [100 * np.mean([r["rules"][0] for r in Z if r["k"] == k and r["cond"] == "青"]) for k in KS]
mae = [100 * ci([r["rules"][0] for r in Z if r["k"] == k and r["cond"] == "青"]) for k in KS]
a2.bar(x, ma, yerr=mae, color=["#9AA5B1"] * 2 + ["#1B587C", "#9AA5B1", "#B85A08"], capsize=3)
a2.axhline(63, color="k", ls="--", lw=1.2); a2.text(-0.4, 64.5, "論文 63%", fontsize=11)
for xi, v in zip(x, ma):
    a2.text(xi, v + 2.5, f"{v:.0f}", ha="center", fontsize=11)
a2.set_xticks(x); a2.set_xticklabels([f"{k}倍" for k in KS]); a2.set_ylim(0, 90)
a2.set_ylabel("相互予期で動いた割合（%）"); a2.set_title("青（P=10, α=0.1）の相互予期")
fig.tight_layout(); fig.savefig(os.path.join(IMG, "s1203_alpha_scale.png"), dpi=150); plt.close(fig)

# ---- 2. 流れ図どおりの更新順（計画R）----
Rr = load("planR_flowchart.json")
V = [("今のモデル", "今のモデル（ランダムな順に1体ずつ）"), ("流れ図どおり（全部）", "流れ図どおり（サイト中心）")]
fig, ax = plt.subplots(figsize=(8.5, 4.8))
for j, c in enumerate(["青", "赤", "緑"]):
    for i, (v, lab) in enumerate(V):
        xs = [r["pol"] for r in Rr if r["var"] == v and r["name"] == c]
        ax.bar(j + (i - 0.5) * 0.36, np.mean(xs), 0.34, yerr=ci(xs), capsize=3,
               color=COL[c], alpha=0.45 if i == 0 else 1.0, label=lab if j == 0 else None)
        ax.text(j + (i - 0.5) * 0.36, 0.03, f"{np.mean(xs):.2f}", ha="center", fontsize=12, color="white", fontweight="bold")
    ax.plot([j - 0.4, j + 0.4], [PAPER[c]] * 2, "k--", lw=1.5, label="論文" if j == 0 else None)
ax.set_xticks(range(3)); ax.set_xticklabels(["青", "赤", "緑"]); ax.set_ylim(0, 1.1)
ax.set_ylabel("整列度（t=1000〜1500）"); ax.set_title("α 2倍、10シード（95% 信頼区間）。薄い棒が今のモデル")
ax.legend(fontsize=10, loc="upper left")
fig.tight_layout(); fig.savefig(os.path.join(IMG, "s1203_flow.png"), dpi=150); plt.close(fig)

# ---- 3. 論文1 の密度の規格化（計画Y）----
Y = load("planY_density_norm.json")
g = collections.defaultdict(list)
for r in Y:
    if r["kind"] == "P" and r["tag"] == "移動1倍":
        g[(r["P"], r["alpha"] if r["P"] > 1 else None)].append(r)
ref_max = np.mean([r["d25max"] for r in g[(1, None)]])
FIG11 = {0.3: {1.5: 0.31, 4: 0.89, 6: 0.80, 8: 0.62, 10: 0.67, 12: 0.65, 14: 0.61, 15: 0.70, 17: 0.78, 19: 0.86,
               21: 0.88, 24: 0.91, 30: 0.93},
         0.6: {1.5: 0.32, 4: 0.83, 6: 0.82, 8: 0.74, 10: 0.75, 12: 0.73, 13: 0.77, 15: 0.82, 18: 0.85, 20: 0.88,
               24: 0.91, 30: 0.95}}
Ps = sorted({k[0] for k in g})
fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
for ax, a in zip(axes, (0.3, 0.6)):
    raw = [np.mean([r["d25"] for r in g[(P, a if P > 1 else None)]]) for P in Ps]
    xs = np.array(Ps) / 30
    ax.plot(xs, raw, "o-", color="#1B587C", label="今まで：全個体数で割る")
    ax.plot(xs, np.array(raw) / ref_max, "s-", color="#B85A08", label="本：摂動なしの最大密度で割る")
    px = sorted(FIG11[a])
    ax.plot(np.array(px) / 30, [FIG11[a][p] for p in px], "k--", lw=1.8, label="論文 図11")
    ax.axhline(1, color="gray", lw=0.6)
    ax.set_ylim(0, 1.3); ax.set_xlabel("内部の揺らぎ（P/30）"); ax.set_ylabel("密度（区画 Ls=25）")
    ax.set_title(f"α={a}（今の一番よい版、3シード）")
    ax.legend(fontsize=10, loc="lower right")
fig.tight_layout(); fig.savefig(os.path.join(IMG, "s1203_density.png"), dpi=150); plt.close(fig)
print("ok")
