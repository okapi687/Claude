"""11/30 の先生への報告スライド（α 1倍と α 2倍の比較）の図を作る。出力は ./img/s1130_*.png
- 論文2：../検証/report_data/planN（α 2倍）と planN_x1（α 1倍）の summary.json、fig36・fig41 の切り抜き
- 論文1：../検証/report_data/planX_paper1_alpha.json と planX_grid.npz（planX_paper1_alpha.py で作る）
色：α 1倍＝青、α 2倍＝橙、論文＝灰色の斜線（スライドの色と同じ）
"""
import os, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Wedge, Rectangle, FancyArrowPatch
from PIL import Image

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # 報告資料/（12/10 にスクリプトを scripts/ へ移した）
V = os.path.join(os.path.dirname(HERE), "検証")
DATA, FIG, OUT = os.path.join(V, "report_data"), os.path.join(V, "report_fig"), os.path.join(HERE, "img")
plt.rcParams["font.family"] = ["Yu Gothic", "Meiryo", "MS Gothic", "sans-serif"]
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#888888",
                     "axes.labelcolor": "#323232", "xtick.color": "#4A4A4A", "ytick.color": "#4A4A4A",
                     "axes.titleweight": "bold", "axes.titlesize": 13, "font.size": 11})
C1, C2, CP, INK, GRID = "#1B587C", "#B85A08", "#9A9A9A", "#323232", "#E3DED1"
COND = {"青": "#2B6CB0", "赤": "#C53030", "緑": "#2F855A"}


def save(fig, name):
    fig.savefig(os.path.join(OUT, f"s1130_{name}.png"), dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def grid(ax, axis="y"):
    ax.grid(axis=axis, color=GRID, lw=0.8); ax.set_axisbelow(True)


x2 = json.load(open(os.path.join(DATA, "planN", "summary.json"), encoding="utf-8"))
x1 = json.load(open(os.path.join(DATA, "planN_x1", "summary.json"), encoding="utf-8"))

# ---------------------------------------------------------------- 扇の図（α の読み方）
fig, axs = plt.subplots(1, 3, figsize=(10.5, 3.6))
for ax, a in zip(axs, (0.2, 0.5, 0.7)):
    for k, (sc, col, lab) in enumerate(((2, C2, "2倍：±2απ"), (1, C1, "1倍：±απ"))):
        half = min(sc * a * 180, 180)
        ax.add_patch(Wedge((0, 0), 1.0 - 0.18 * k, 90 - half, 90 + half, fc=col, alpha=0.30 + 0.35 * k, ec=col, lw=1.5,
                           label=f"{lab}（±{sc * a * 180:.0f}°）"))
    ax.add_patch(FancyArrowPatch((0, 0), (0, 1.12), arrowstyle="-|>", mutation_scale=16, color=INK, lw=2))
    ax.text(0.06, 1.12, "基本ベクトル θ", fontsize=9, color=INK, va="center")
    ax.plot(0, 0, "o", color=INK, ms=6)
    ax.set_xlim(-1.25, 1.25); ax.set_ylim(-1.15, 1.3); ax.set_aspect("equal"); ax.axis("off")
    ax.set_title(f"α = {a}", fontsize=14)
    ax.legend(loc="lower center", fontsize=9, frameon=False, bbox_to_anchor=(0.5, -0.22))
    if a == 0.7:
        ax.text(0, -0.62, "2倍だと一周（±180°）を超え、\n後ろ向きの候補が重なる", ha="center", fontsize=9.5, color=C2, fontweight="bold",
                bbox=dict(fc="white", ec=C2, boxstyle="round,pad=0.3"))
save(fig, "fan")

# ---------------------------------------------------------------- 論文2 図3a の整列度（ヒートマップ）
fig, axs = plt.subplots(1, 2, figsize=(10, 4.1))
Ps, As = (10, 20, 30, 40), (0.1, 0.2, 0.3, 0.4, 0.5)
for ax, (s, title) in zip(axs, ((x1, "α 1倍（文面どおり）"), (x2, "α 2倍（今のベスト）"))):
    M = np.array([[s["fig3a"][f"P{P}_a{a}"][0] for a in As] for P in Ps])
    im = ax.imshow(M, origin="lower", cmap="Blues", vmin=0, vmax=1, aspect="auto")
    for i in range(len(Ps)):
        for j in range(len(As)):
            ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=11, color="white" if M[i, j] > 0.55 else INK)
    for (P, a), c in (((10, 0.1), "青"), ((40, 0.2), "赤"), ((40, 0.5), "緑")):
        ax.add_patch(Rectangle((As.index(a) - 0.48, Ps.index(P) - 0.48), 0.96, 0.96, fill=False, ec=COND[c], lw=3.5))
    ax.set_xticks(range(5), As); ax.set_yticks(range(4), Ps); ax.set_xlabel("α"); ax.set_ylabel("P")
    ax.set_title(title, color=C1 if s is x1 else C2)
    for sp in ax.spines.values(): sp.set_visible(False)
cb = fig.colorbar(im, ax=axs, shrink=0.85, pad=0.02); cb.set_label("整列度（t=1000〜1500、5シード平均）")
save(fig, "p2_fig3a_heat")

# ---------------------------------------------------------------- 論文2 赤・緑の群れの様子（fig36・fig41 の切り抜き）
COL_X = {0.2: 293, 0.5: 1063}; ROW_Y40 = 885
fig, axs = plt.subplots(2, 2, figsize=(6.4, 6.9))
for i, (src, lab, col) in enumerate((("fig41_planN_x1_fig3a.png", "α 1倍", C1), ("fig36_planN_fig3a.png", "α 2倍", C2))):
    im = Image.open(os.path.join(FIG, src)).convert("RGB")
    for j, (a, cond) in enumerate(((0.2, "赤"), (0.5, "緑"))):
        x0 = COL_X[a]
        axs[i, j].imshow(im.crop((x0 + 3, ROW_Y40 + 3, x0 + 240, ROW_Y40 + 240)))
        axs[i, j].set_xticks([]); axs[i, j].set_yticks([])
        for sp in axs[i, j].spines.values(): sp.set_visible(True); sp.set_color(COND[cond]); sp.set_linewidth(3)
        if i == 0: axs[i, j].set_title(f"{cond}（P=40, α={a}）", color=COND[cond], fontsize=13)
        if j == 0: axs[i, j].set_ylabel(lab, color=col, fontsize=14, fontweight="bold")
        v = (x1 if i == 0 else x2)["fig3a"][f"P40_a{a}"][0]
        axs[i, j].text(0.03, 0.04, f"整列度 {v:.2f}", transform=axs[i, j].transAxes, fontsize=11,
                       bbox=dict(fc="white", ec="none", alpha=0.85))
fig.tight_layout()
save(fig, "p2_snap")

# ---------------------------------------------------------------- 論文2 図3b,c（整列度と密度）
PAPER_POL, PAPER_DEN = {"青": 0.2, "赤": 0.93, "緑": 0.35}, {"青": 0.65, "赤": 4.0, "緑": 3.2}
fig, axs = plt.subplots(1, 2, figsize=(10.5, 3.9))
w = 0.26; xs = np.arange(3)
for ax, key, pap, yl in ((axs[0], "pol_ci", PAPER_POL, "整列度"), (axs[1], "dens_ci", PAPER_DEN, "密度（周り3×3）")):
    for k, (s, col, lab) in enumerate(((x1, C1, "α 1倍"), (x2, C2, "α 2倍"))):
        m = [s["fig3bc"][c][key][0] for c in COND]; e = [s["fig3bc"][c][key][1] for c in COND]
        b = ax.bar(xs + (k - 1) * w, m, w * 0.92, yerr=e, color=col, label=lab, capsize=3, error_kw=dict(lw=1))
        for xx, mm, ee in zip(xs + (k - 1) * w, m, e):
            ax.text(xx, mm + ee + (0.02 if key == "pol_ci" else 0.08), f"{mm:.2f}", ha="center", fontsize=9, color=INK)
    pv = [pap[c] for c in COND]
    ax.bar(xs + w, pv, w * 0.92, color="white", ec=CP, hatch="///", label="論文")
    for xx, mm in zip(xs + w, pv):
        ax.text(xx, mm + (0.03 if key == "pol_ci" else 0.12), f"{mm:.2f}", ha="center", fontsize=9, color=INK)
    ax.set_xticks(xs, [f"{c}\nP={p}, α={a}" for c, (p, a) in zip(COND, ((10, 0.1), (40, 0.2), (40, 0.5)))])
    for t, c in zip(ax.get_xticklabels(), COND): t.set_color(COND[c])
    ax.set_ylabel(yl); grid(ax)
    ax.set_title("図3b：整列度" if key == "pol_ci" else "図3c：密度")
axs[0].set_ylim(0, 1.08); axs[1].set_ylim(0, 5.2)
axs[0].legend(loc="upper left", fontsize=9, frameon=False)
fig.tight_layout()
save(fig, "p2_fig3bc")

# ---------------------------------------------------------------- 論文2 図S2：青のルールの割合（積み上げ横棒）
fig, ax = plt.subplots(figsize=(7.2, 2.6))
rows = (("論文", [63, 5, 32]), ("α 2倍", [r[0] for r in x2["figS2"]["青"]]), ("α 1倍", [r[0] for r in x1["figS2"]["青"]]))
RC = ("#4A4A4A", "#9A9A9A", "#D9D4C7"); RL = ("相互予期", "追従", "自由移動")
for i, (lab, v) in enumerate(rows):
    left = 0
    for k, x in enumerate(v):
        ax.barh(i, x, left=left, color=RC[k], ec="white", lw=2, height=0.62, label=RL[k] if i == 0 else None)
        if x > 8:
            ax.text(left + x / 2, i, f"{x:.0f}%" if lab == "論文" else f"{x:.1f}%", ha="center", va="center",
                    fontsize=10.5, color="white" if k == 0 else INK)
        left += x
ax.set_yticks(range(3), [r[0] for r in rows])
for t, c in zip(ax.get_yticklabels(), (INK, C2, C1)): t.set_color(c); t.set_fontweight("bold")
ax.set_xlim(0, 100); ax.set_xlabel("%"); ax.spines["left"].set_visible(False)
ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.28), frameon=False, fontsize=10)
save(fig, "p2_figS2_blue")

# ---------------------------------------------------------------- 論文2 図S3：ω を変えたとき
PAPER_S3 = {0: 0.10, 1: 0.70, 2: 0.93, 3: 0.93, 5: 0.95, 8: 0.55, 10: 0.73}
fig, ax = plt.subplots(figsize=(6.6, 3.9))
om = list(range(11))
for s, col, lab, mk in ((x1, C1, "α 1倍", "o"), (x2, C2, "α 2倍", "s")):
    m = [s["figS3"][str(o)]["pol_t1500"][0] for o in om]; e = [s["figS3"][str(o)]["pol_t1500"][1] for o in om]
    ax.errorbar(om, m, yerr=e, color=col, marker=mk, ms=6, lw=2, capsize=3, label=lab)
ax.plot(list(PAPER_S3), list(PAPER_S3.values()), "*", color=INK, ms=14, label="論文", zorder=5)
ax.set_xlabel("ω（前の向きを残す重み）"); ax.set_ylabel("整列度（t=1500）"); ax.set_ylim(0, 1.05); ax.set_xticks(om)
ax.axvspan(1.6, 8.4, color=C2, alpha=0.07, lw=0); ax.text(5, 0.06, "ω=2〜8：2倍だけ論文に近い", ha="center", fontsize=10, color=C2)
grid(ax); ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=10, frameon=False)
ax.set_title("図S3：ω を変えたときの整列度（P=40, α=0.2）")
save(fig, "p2_figS3")

# ---------------------------------------------------------------- 論文2 2体（図S2b と図4b）
fig, axs = plt.subplots(1, 2, figsize=(9.5, 3.5), gridspec_kw=dict(width_ratios=[1.3, 1]))
ax = axs[0]
lab3 = ("相互予期", "追従", "自由移動"); xs = np.arange(3); w = 0.26
for k, (s, col, lab) in enumerate(((x1, C1, "α 1倍"), (x2, C2, "α 2倍"))):
    m = [r[0] for r in s["pair"]["rules"]]; e = [r[1] for r in s["pair"]["rules"]]
    ax.bar(xs + (k - 1) * w, m, w * 0.92, yerr=e, color=col, label=lab, capsize=3)
ax.bar(xs + w, [0.88, 0, 0.12], w * 0.92, color="white", ec=CP, hatch="///", label="論文")
ax.set_xticks(xs, lab3); ax.set_ylim(0, 1.05); ax.set_ylabel("割合"); grid(ax)
ax.set_title(f"図S2b：2体のルールの割合\n（整列度 1倍 {x1['pair']['pol'][0]:.2f}／2倍 {x2['pair']['pol'][0]:.2f}／論文 約 0.9）")
ax.legend(loc="upper right", fontsize=9, frameon=False)
ax = axs[1]
tv = [max(abs(v) for v in s["fig4"]["turn_range"]) for s in (x1, x2)] + [2.0]
bars = ax.bar(range(3), tv, 0.6, color=[C1, C2, "white"], ec=[C1, C2, CP], hatch=[None, None, "///"])
for i, v in enumerate(tv): ax.text(i, v + 0.06, f"{v:.2f}" if i < 2 else "約 2", ha="center", fontsize=11)
ax.set_xticks(range(3), ["α 1倍", "α 2倍", "論文"]); ax.set_ylim(0, 2.4); ax.set_ylabel("旋回の力の最大の大きさ"); grid(ax)
ax.set_title("図4b：2体の旋回の力")
fig.tight_layout()
save(fig, "p2_pair")

# ---------------------------------------------------------------- 論文1（計画X のデータがあれば）
pj = os.path.join(DATA, "planX_paper1_alpha.json")
if os.path.exists(pj):
    R = json.load(open(pj, encoding="utf-8"))
    AL = (0.3, 0.4, 0.5, 0.6, 0.7, 0.9)
    PAPER11 = {0.3: 0.53, 0.4: 0.30, 0.5: 0.13, 0.6: 0.10}
    fig, axs = plt.subplots(1, 2, figsize=(10.5, 3.9))
    for ax, key in zip(axs, ("pol", "d25")):
        for v, col in (("α 1倍", C1), ("α 2倍", C2)):
            for P, ls, mk in ((10, "-", "o"), (30, "--", "s")):
                rs = [r for r in R if r["var"] == v and r["P"] == P]
                m = [np.mean([r[key] for r in rs if r["alpha"] == a]) for a in AL]
                sd = [np.std([r[key] for r in rs if r["alpha"] == a], ddof=1) for a in AL]
                ax.errorbar(AL, m, yerr=1.96 * np.array(sd) / np.sqrt(5), color=col, ls=ls, marker=mk, ms=5, lw=2,
                            capsize=2, label=f"{v} P={P}")
        if key == "pol":
            ax.plot(list(PAPER11), list(PAPER11.values()), "*", color=INK, ms=15, label="論文 図11", zorder=5)
            ax.set_ylabel("整列度"); ax.set_title("図11：整列度")
        else:
            ax.axhspan(0.8, 0.9, color=CP, alpha=0.25, lw=0); ax.text(0.31, 0.83, "論文 図11（0.8〜0.9）", fontsize=9.5, color=INK)
            ax.set_ylabel("密度（区画 Ls=25）"); ax.set_title("図11：密度")
        ax.axvspan(0.5, 0.92, color=C2, alpha=0.06, lw=0)
        ax.set_xlabel("α"); ax.set_xticks(AL); ax.set_ylim(0, 1.0); grid(ax)
    axs[0].text(0.71, 0.92, "2倍だと扇が一周を超える", fontsize=9.5, color=C2)
    axs[0].legend(fontsize=8.5, frameon=False, loc="upper right", bbox_to_anchor=(1.0, 0.88))
    fig.tight_layout()
    save(fig, "p1_fig11")

    G = np.load(os.path.join(DATA, "planX_grid.npz"))
    fig, axs = plt.subplots(4, 11, figsize=(12, 4.9), gridspec_kw=dict(width_ratios=[1] * 5 + [0.25] + [1] * 5))
    for i, a in enumerate((0.3, 0.5, 0.7, 0.9)):
        axs[i, 5].axis("off")
        for half, v in enumerate(("α 1倍", "α 2倍")):
            for j, P in enumerate((1, 2, 5, 10, 20)):
                ax = axs[i, j + 6 * half]
                tr = G[f"{v}|{P}|{a}"]
                for k in range(tr.shape[1]):
                    seg = tr[:, k, :]
                    jump = np.abs(np.diff(seg, axis=0)).max(1) > 10
                    pts = np.split(seg, np.flatnonzero(jump) + 1)
                    for pp in pts: ax.plot(pp[:, 0], pp[:, 1], color="#777777", lw=0.5)
                ax.scatter(tr[-1, :, 0], tr[-1, :, 1], s=3, color=INK, marker="s")
                ax.set_xlim(0, 50); ax.set_ylim(0, 50); ax.set_xticks([]); ax.set_yticks([]); ax.set_aspect("equal")
                for sp in ax.spines.values(): sp.set_visible(True); sp.set_color("#BBBBBB")
                if i == 0: ax.set_title(f"P={P}", fontsize=10, fontweight="normal")
                if j == 0 and half == 0: ax.set_ylabel(f"α={a}", fontsize=10)
    fig.text(0.29, 1.0, "α 1倍（文面どおり、今の一番よい版）", ha="center", fontsize=13, color=C1, fontweight="bold")
    fig.text(0.74, 1.0, "α 2倍", ha="center", fontsize=13, color=C2, fontweight="bold")
    fig.subplots_adjust(wspace=0.08, hspace=0.12)
    save(fig, "p1_fig8")
# ================================================================ 論文と同じ形の図（11/30 の作り直し、論文の図と並べる用）
PC = {"青": "#1f3fff", "赤": "#e02020", "緑": "#62c32b"}   # 論文2 の図3 の線の色
RUNS = {"x1": "planN_x1", "x2": "planN"}


def npz(run, kind):
    return np.load(os.path.join(DATA, RUNS[run], f"{kind}.npz"), allow_pickle=True)


def plain(ax):
    for sp in ("top", "right"): ax.spines[sp].set_visible(True)


for run in RUNS:
    # ---- 図3a：P × α の格子（seed 0 の最後の4ステップの軌跡と t=1500 の位置）
    z = npz(run, "grid"); meta = z["meta"]
    fig, axs = plt.subplots(4, 5, figsize=(6.2, 5.2))
    for i, P in enumerate((10, 20, 30, 40)):
        for j, a in enumerate((0.1, 0.2, 0.3, 0.4, 0.5)):
            ax = axs[i, j]
            k = [n for n, m in enumerate(meta) if m[0] == f"P{P}_a{a}" and int(m[4]) == 0][0]
            tr = z["last"][k].astype(float)
            for q in range(tr.shape[1]):
                seg = tr[:, q]
                if np.abs(np.diff(seg, axis=0)).max() < 10: ax.plot(seg[:, 0], seg[:, 1], color="#8c8c8c", lw=0.6)
            ax.scatter(tr[-1, :, 0], tr[-1, :, 1], s=3.5, marker="s", color="black", lw=0)
            ax.set_xlim(0, 50); ax.set_ylim(0, 50); ax.set_xticks([]); ax.set_yticks([]); ax.set_aspect("equal")
            plain(ax)
            c = {(10, 0.1): "青", (40, 0.2): "赤", (40, 0.5): "緑"}.get((P, a))
            for sp in ax.spines.values(): sp.set_color(PC[c] if c else "#555555"); sp.set_linewidth(2.5 if c else 0.8)
            if i == 0: ax.set_title(f"{a}", fontsize=11, fontweight="normal")
            if j == 0: ax.set_ylabel(f"{P}", fontsize=11, rotation=0, labelpad=12, va="center")
    fig.text(0.53, 0.995, "α", ha="center", fontsize=12, style="italic"); fig.text(0.0, 0.5, "P", va="center", fontsize=12, style="italic")
    fig.subplots_adjust(wspace=0.06, hspace=0.06, left=0.08, right=0.99, top=0.93, bottom=0.01)
    save(fig, f"p2_{run}_fig3a")

    # ---- 図3b,c：整列度と近傍の個体数の時間変化（seed 0）
    z = npz(run, "time"); meta = z["meta"]
    fig, axs = plt.subplots(2, 1, figsize=(4.2, 5.0), sharex=True)
    for c in ("赤", "緑", "青"):
        k = [n for n, m in enumerate(meta) if m[0] == c and int(m[4]) == 0][0]
        axs[0].plot(z["pol"][k], color=PC[c], lw=0.7); axs[1].plot(z["dens"][k], color=PC[c], lw=0.7)
    axs[0].set_ylim(0, 1.0); axs[0].set_ylabel("polarity（整列度）"); axs[1].set_ylim(0, 5); axs[1].set_ylabel("number of neighbors（密度）")
    axs[1].set_xlabel("time"); axs[0].text(-0.2, 1.02, "b", transform=axs[0].transAxes, fontsize=16, fontweight="bold")
    axs[1].text(-0.2, 1.02, "c", transform=axs[1].transAxes, fontsize=16, fontweight="bold")
    for ax in axs: plain(ax)
    fig.tight_layout(); save(fig, f"p2_{run}_fig3bc")

    # ---- 図S2a：相互予期・自由移動の個体数の時間変化（seed 0）
    fig, axs = plt.subplots(2, 1, figsize=(4.0, 5.0), sharex=True)
    for c in ("赤", "緑", "青"):
        k = [n for n, m in enumerate(meta) if m[0] == c and int(m[4]) == 0][0]
        axs[0].plot(z["rules"][k, :, 0], color=PC[c], lw=0.6); axs[1].plot(z["rules"][k, :, 2], color=PC[c], lw=0.6)
    for ax, lab, t in ((axs[0], "number of mutual anticipation", "a1"), (axs[1], "number of free moving", "a3")):
        ax.set_ylim(0, 102); ax.set_ylabel(lab, fontsize=10); plain(ax)
        ax.text(-0.2, 1.02, t, transform=ax.transAxes, fontsize=14, fontweight="bold")
    axs[1].set_xlabel("time"); fig.tight_layout(); save(fig, f"p2_{run}_figS2a")


# ---- 図4b：2体の旋回の力（論文と同じ色の幅 ±2 でそろえる）
def unwrap(pos, S=50):
    d = (np.diff(pos.astype(float), axis=0) + S / 2) % S - S / 2
    return np.concatenate([pos[:1].astype(float), pos[0] + np.cumsum(d, axis=0)])


def turn_samples(pos, S=50):
    """planN_paper2_analyze.py の force_samples と同じ計算（左右の距離・相対的な向き・旋回の力だけ）"""
    X = unwrap(pos); v = np.diff(X, axis=0); acc = v[1:] - v[:-1]; head = v[:-1]; Xt = X[1:-1]
    out = []
    for f in range(2):
        g_ = 1 - f; h = head[:, f]; nh = np.linalg.norm(h, axis=1)
        u = np.zeros_like(h); ok = nh > 1e-9; u[ok] = h[ok] / nh[ok, None]
        nrm = np.stack([-u[:, 1], u[:, 0]], 1); turn = -(acc[:, f] * nrm).sum(1)
        hg = head[:, g_]; ng = np.linalg.norm(hg, axis=1)
        r = (Xt[:, g_] - Xt[:, f] + S / 2) % S - S / 2; lr = -(r * nrm).sum(1)
        ang = np.degrees(np.arccos(np.clip((u * hg).sum(1) / np.maximum(ng, 1e-9), -1, 1)))
        good = ok & (ng > 1e-9)
        out.append(np.stack([lr, ang, turn], 1)[good])
    return np.concatenate(out)


XLO = np.arange(-4, 2.01, 0.5); YLO = np.arange(0, 26, 5)
fig, axs = plt.subplots(1, 2, figsize=(8.4, 3.6))
for ax, run, ttl, col in zip(axs, ("x1", "x2"), ("α 1倍", "α 2倍"), (C1, C2)):
    PS_ = np.concatenate([turn_samples(p) for p in npz(run, "pair")["pos"]])
    lr, ang, tv = PS_.T
    M = np.full((len(YLO), len(XLO)), np.nan)
    for i, y0 in enumerate(YLO):
        sy = (ang >= y0) & (ang < y0 + 20)
        for j, x0 in enumerate(XLO):
            s_ = sy & (lr >= x0) & (lr < x0 + 2)
            if s_.sum() >= 20: M[i, j] = tv[s_].mean()
    im = ax.imshow(M, origin="lower", cmap="RdBu_r", vmin=-2, vmax=2, aspect="auto",
                   extent=(XLO[0] + 1 - 0.25, XLO[-1] + 1 + 0.25, YLO[0] + 10 - 2.5, YLO[-1] + 10 + 2.5))
    ax.set_title(f"{ttl}（最大 {np.nanmax(np.abs(M)):.2f}）", color=col, fontsize=13)
    ax.set_xlabel("distance left-right（左右の距離）"); ax.set_ylabel("relative heading（相対的な向き）")
cb = fig.colorbar(im, ax=axs, shrink=0.9, pad=0.02); cb.set_label("turning force（赤＝右へ）")
save(fig, "p2_fig4b_both")

# ---- 論文1 図8：読み方ごとに、論文と同じ並び（行 α、列 P）
gp = os.path.join(DATA, "planX_grid.npz")
if os.path.exists(gp):
    G = np.load(gp)
    for v, tag in (("α 1倍", "x1"), ("α 2倍", "x2")):
        fig, axs = plt.subplots(4, 5, figsize=(6.0, 5.0))
        for i, a in enumerate((0.3, 0.5, 0.7, 0.9)):
            for j, P in enumerate((1, 2, 5, 10, 20)):
                ax = axs[i, j]; tr = G[f"{v}|{P}|{a}"]
                for k in range(tr.shape[1]):
                    seg = tr[:, k, :]; jump = np.abs(np.diff(seg, axis=0)).max(1) > 10
                    for pp in np.split(seg, np.flatnonzero(jump) + 1): ax.plot(pp[:, 0], pp[:, 1], color="black", lw=0.5)
                ax.scatter(tr[-1, :, 0], tr[-1, :, 1], s=3, color="black", marker="s", lw=0)
                ax.set_xlim(0, 50); ax.set_ylim(0, 50); ax.set_xticks([]); ax.set_yticks([]); ax.set_aspect("equal")
                for sp in ax.spines.values(): sp.set_visible(False)
                if i == 0: ax.set_title(f"{P}", fontsize=12, fontweight="bold")
                if j == 0: ax.set_ylabel(f"{a}", fontsize=12, fontweight="bold", rotation=0, labelpad=16, va="center")
        fig.text(0.55, 0.995, "P", ha="center", fontsize=13, style="italic", fontweight="bold")
        fig.text(0.0, 0.5, "α", va="center", fontsize=13, style="italic")
        fig.subplots_adjust(wspace=0.08, hspace=0.08, left=0.1, right=0.99, top=0.92, bottom=0.01)
        save(fig, f"p1_{tag}_fig8")

# ---- 論文1 図11：α ごとに、横軸 内部の揺らぎ（P/30）で整列度（青）と密度（赤）
pj = os.path.join(DATA, "planX_psweep.json")
if os.path.exists(pj):
    R = json.load(open(pj, encoding="utf-8"))
    for v, tag in (("α 1倍", "x1"), ("α 2倍", "x2")):
        fig, axs = plt.subplots(2, 2, figsize=(5.6, 5.6))
        for ax, a in zip(axs.flat, (0.6, 0.5, 0.4, 0.3)):
            Ps = sorted({r["P"] for r in R})
            for key, col in (("d25", "red"), ("pol", "blue")):
                m = [np.mean([r[key] for r in R if r["var"] == v and r["P"] == P and r["alpha"] == a]) for P in Ps]
                ax.plot(np.array(Ps) / 30, m, color=col, lw=1.3, marker="o", ms=2.5)
            ax.set_ylim(0, 1); ax.set_xlim(0, 1.02); plain(ax)
            ax.set_title(f"α = {a}", fontsize=13, fontweight="bold")
            ax.set_xlabel("Internal Fluctuation（P/30）", fontsize=9); ax.set_ylabel("Polarization/Density", fontsize=9)
        fig.tight_layout(); save(fig, f"p1_{tag}_fig11")
print("done")
