"""ゼミ資料（make_slides_seminar.py）の図を作る。出力は ./img/sem_*.png
(1) モデルのしくみの図（sem_fan・sem_one_step・sem_theta・sem_snap）
    検証/report_scripts/論文2/make_paper2_best_html.py（論文2 のベストのモデルの説明ページ）と同じ図を PNG で書き出す。
    モデルは model/MAM_basic_paper2_best.py（seed 0）。1分ほどかかる。
(2) 論文2 の α 1倍と 2倍の比較の図（sem_p2_*）
    11/30 の計画N のデータ（検証/report_data/planN（2倍）・planN_x1（1倍））から描く。モデルは回さない。
    11/30 の報告の図3b,c・図S2 は seed 0 の1本だけだった。1倍の seed 0 は外れたシード（赤の整列度 0.39、
    10シードの平均 0.24）。図3b,c・図S2 は論文と同じ形（各条件 1回分、同じ軸）で、
    α 1倍・round／2倍・round／1倍・floor の3種類（sem_p2_*_fig3bc1・sem_p2_*_figS2a1）。図S2 は図3b,c と同じ回。
    描くシードは、条件ごとに最後の整列度が10シードの中央値にいちばん近いもの。1倍・floor のデータは
    検証/report_scripts/論文2/planN_time_floor.py で作る（report_data/planN_text）。
(3) 論文の図の切り抜き（paper_p2_fig4c・paper_p2_figS4、paper_p2_figS2a から b を消した paper_p2_figS2a_only）。make_paper_figs_1130.py と同じやり方（pymupdf）。

使い方：python make_figs_seminar.py        … 全部
        python make_figs_seminar.py data   … (2)(3) だけ（モデルを回さない）
"""
import base64
import importlib.util
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # 報告資料/（12/10 にスクリプトを scripts/ へ移した）
KEN = os.path.dirname(HERE)
V = os.path.join(KEN, "検証")
DATA, RFIG, OUT = os.path.join(V, "report_data"), os.path.join(V, "report_fig"), os.path.join(HERE, "img")
ONLY_DATA = len(sys.argv) > 1 and sys.argv[1] == "data"

plt.rcParams["font.family"] = ["Yu Gothic", "Meiryo", "MS Gothic", "sans-serif"]
plt.rcParams.update({"axes.edgecolor": "#888888", "axes.labelcolor": "#323232", "xtick.color": "#4A4A4A",
                     "ytick.color": "#4A4A4A", "font.size": 11})
C1, C2, CP = "#1B587C", "#B85A08", "#9A9A9A"          # α 1倍・α 2倍・論文（スライドの色と同じ）
PC = {"青": "#1f3fff", "赤": "#e02020", "緑": "#62c32b"}   # 論文2 の図3 の線の色
RUNS = {"x1": "planN_x1", "x2": "planN"}
CF = "#6B8E23"                                         # α 1倍・floor（図3b,c の値の図だけ）
PAPER3B = {"赤": 0.93, "緑": 0.35, "青": 0.2}             # 論文 図3b（t=1000〜1500 の目安）
PAPER3C = {"赤": 4.0, "緑": 3.2, "青": 0.65}              # 論文 図3c


def save_fig(fig, name):
    fig.savefig(os.path.join(OUT, f"sem_{name}.png"), dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved", name)


# ================================================================ (1) モデルのしくみの図
if not ONLY_DATA:
    spec = importlib.util.spec_from_file_location("best_html", os.path.join(V, "report_scripts", "論文2", "make_paper2_best_html.py"))
    bh = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bh)

    def save_uri(name, uri):
        with open(os.path.join(OUT, f"sem_{name}.png"), "wb") as f:
            f.write(base64.b64decode(uri.split(",", 1)[1]))
        print("saved", name)

    res = bh.run_all()
    save_uri("fan", bh.fig_fan())                 # 可能的遷移の扇（3条件）
    save_uri("one_step", bh.fig_one_step(res))    # 人気度と、ルールごとの移動
    save_uri("theta", bh.fig_theta())             # 式(13) の向きの更新
    save_uri("snap", bh.fig_snapshots(res))       # 3条件のスナップショット


# ================================================================ (2) 論文2 の α 1倍と 2倍
def npz(run, kind):
    d = {"f1": "planN_text"}.get(run) or RUNS[run]     # f1 = α 1倍・floor（time.npz だけ）
    return np.load(os.path.join(DATA, d, f"{kind}.npz"), allow_pickle=True)


def boxed(ax):
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(True)


def keys_of(meta, c):
    return [n for n, m in enumerate(meta) if m[0] == c]


# ---- 図3b,c：論文と同じ形（1回分の線、b 0〜1、c 0〜5、軸の名前も同じ）
# 論文の図3b,c は各条件 1回分の線。ここでも1本ずつ描く。どのシードを描くかは、条件ごとに
# t=1000〜1500 の整列度が 10シードの中央値にいちばん近いシード（外れたシードを描かないため）。
# 3種類：α 1倍・round（planN_x1）、α 2倍・round（planN）、α 1倍・floor（planN_text、planN_time_floor.py）
RUNS3 = {"x1": ("planN_x1", "α 1倍・round"), "x2": ("planN", "α 2倍・round"), "f1": ("planN_text", "α 1倍・floor")}
SEED3 = {}
for run, (d, lab) in RUNS3.items():
    z = np.load(os.path.join(DATA, d, "time.npz"), allow_pickle=True); meta = z["meta"]
    fig, axs = plt.subplots(2, 1, figsize=(4.6, 5.6))
    SEED3[run] = {}
    for c in ("赤", "緑", "青"):
        ks = keys_of(meta, c); lp = z["pol"][ks][:, 1000:].mean(1)
        k = ks[int(np.argmin(np.abs(lp - np.median(lp))))]; SEED3[run][c] = int(meta[k][4])
        for ax, key in ((axs[0], "pol"), (axs[1], "dens")):
            ax.plot(z[key][k], color=PC[c], lw=0.8)
    axs[0].set_ylim(-0.02, 1.02); axs[0].set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    top = 5 if axs[1].get_ylim()[1] <= 5.2 else 6          # 論文は 0〜5。floor は密度が 5 を超えるので 0〜6
    axs[1].set_ylim(-0.1, top + 0.2); axs[1].set_yticks(range(top + 1))
    for ax, t in ((axs[0], "b"), (axs[1], "c")):
        ax.set_xlim(-40, 1540); ax.set_xticks([0, 500, 1000, 1500]); ax.set_xlabel("time")
        ax.tick_params(axis="y", labelrotation=90); boxed(ax)
        ax.text(-0.13, 1.03, t, transform=ax.transAxes, fontsize=16, fontweight="bold")
    s = SEED3[run]
    axs[0].set_title(f"seed　赤 {s['赤']}・緑 {s['緑']}・青 {s['青']}", fontsize=13, color="#262626", loc="right")
    fig.tight_layout(h_pad=1.2); save_fig(fig, f"p2_{run}_fig3bc1")
print("  図3b,c に描いたシード", SEED3)

# ---- 図S2a：論文と同じ形（a1 相互予期・a2 追従・a3 自由移動の個体数、各条件 1回分、縦軸 0〜100）
# 図3b,c と同じシミュレーション（同じシード SEED3）の rules（相互予期 / 追従 / 自由移動 / 留まる）を描く。3種類とも。
for run, (d, lab) in RUNS3.items():
    z = np.load(os.path.join(DATA, d, "time.npz"), allow_pickle=True); meta = z["meta"]
    fig, axs = plt.subplots(2, 2, figsize=(5.0, 4.6))
    panels = ((axs[0, 0], 0, "a1", "number of mutual anticipation"), (axs[0, 1], 1, "a2", "number of following"),
              (axs[1, 0], 2, "a3", "number of free moving"))
    for c in ("赤", "緑", "青"):
        k = [n for n, m in enumerate(meta) if m[0] == c and int(m[4]) == SEED3[run][c]][0]
        for ax, r, _, _ in panels:
            ax.plot(z["rules"][k, :, r], color=PC[c], lw=0.7)
    for ax, r, t, ylab in panels:
        ax.set_ylim(-3, 103); ax.set_yticks(range(0, 101, 20)); ax.set_xlim(-40, 1540); ax.set_xticks([0, 500, 1000, 1500])
        ax.set_xlabel("time", fontsize=10); ax.set_ylabel(ylab, fontsize=8.5); ax.tick_params(axis="y", labelrotation=90, labelsize=9)
        ax.tick_params(axis="x", labelsize=9); boxed(ax)
        ax.text(-0.02, 1.04, t, transform=ax.transAxes, fontsize=15, fontweight="bold")
    axs[1, 1].axis("off"); sd = SEED3[run]
    axs[1, 1].text(0.02, 0.6, "\n".join([lab, f"seed　赤 {sd['赤']}・緑 {sd['緑']}・青 {sd['青']}", "（図3b,c と同じ回）"]), fontsize=12,
                   color="#262626", va="center", linespacing=1.7)
    fig.tight_layout(); save_fig(fig, f"p2_{run}_figS2a1")

# 論文の図S2a の切り抜き（make_paper_figs_1130.py の paper_p2_figS2a）から、右下の b（2体、図S2b のスライドで使う）を白で消す
_im = Image.open(os.path.join(OUT, "paper_p2_figS2a.png")).convert("RGB")
_w, _h = _im.size
_im.paste((255, 255, 255), (int(_w * 0.49), int(_h * 0.555), _w, _h))
_im = _im.crop((0, int(_h * 0.07), _w, _h))                  # 上の余白を詰める
_im.save(os.path.join(OUT, "paper_p2_figS2a_only.png")); print("saved paper p2_figS2a_only")


# ---- 図3b,c の値：整列度・密度（t=1000〜1500、10シードの平均と 95% 信頼区間）と、赤がそろう時刻
def late(run, key):
    z = npz(run, "time"); meta = z["meta"]
    return {c: z[key][keys_of(meta, c)][:, 1000:].mean(1) for c in ("青", "赤", "緑")}


def align_time(run):
    """planN_paper2_analyze.py と同じ：整列度の 50 ステップ移動平均が、t=1000〜1500 の平均の 90% に初めて届く時刻"""
    z = npz(run, "time"); meta = z["meta"]; out = []
    for k in keys_of(meta, "赤"):
        p = z["pol"][k]; sm = np.convolve(p, np.ones(50) / 50, mode="valid")
        hit = np.flatnonzero(sm >= 0.9 * p[1000:].mean())
        out.append(int(hit[0]) + 50 if len(hit) else np.nan)   # 窓の終わりの時刻
    return np.array(out, float)


def ci(a):
    return 1.96 * a.std(ddof=1) / np.sqrt(len(a))


fig, axs = plt.subplots(1, 3, figsize=(12.5, 3.6), gridspec_kw=dict(width_ratios=[1, 1, 0.8]))
x = np.arange(3); w = 0.2
for ax, key, ref, ttl, ylab in ((axs[0], "pol", PAPER3B, "図3b：整列度", "整列度"),
                                (axs[1], "dens", PAPER3C, "図3c：密度", "密度（周り 3×3 の個体数）")):
    cs = ("青", "赤", "緑")
    for dx, run, col, lab in ((-1.5 * w, "x1", C1, "α 1倍・round"), (-0.5 * w, "x2", C2, "α 2倍・round"), (0.5 * w, "f1", CF, "α 1倍・floor")):
        L = late(run, key)
        ax.bar(x + dx, [L[c].mean() for c in cs], w, yerr=[ci(L[c]) for c in cs], color=col, capsize=2, label=lab)
        for i, c in enumerate(cs):
            ax.text(i + dx, L[c].mean() + ci(L[c]) + (0.015 if key == "pol" else 0.07), f"{L[c].mean():.2f}", ha="center", fontsize=7.5)
    ax.bar(x + 1.5 * w, [ref[c] for c in cs], w, color="white", edgecolor=CP, hatch="///", label="論文")
    for i, c in enumerate(cs):
        ax.text(i + 1.5 * w, ref[c] + (0.015 if key == "pol" else 0.07), f"{ref[c]:.2f}", ha="center", fontsize=7.5)
    ax.set_xticks(x); ax.set_xticklabels(["青 P10 α0.1", "赤 P40 α0.2", "緑 P40 α0.5"])
    for t, c in zip(ax.get_xticklabels(), cs):
        t.set_color(PC[c])
    ax.set_title(ttl, fontsize=13, fontweight="bold"); ax.set_ylabel(ylab)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
axs[0].set_ylim(0, 1.08); axs[1].set_ylim(0, 5.5)
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=4, fontsize=10, frameon=False, bbox_to_anchor=(0.36, -0.07))
T1, T2, TF = align_time("x1"), align_time("x2"), align_time("f1")
rng = np.random.default_rng(0)
for i, (T, col) in enumerate(((T1, C1), (T2, C2), (TF, CF))):
    axs[2].scatter(i + rng.uniform(-0.12, 0.12, len(T)), T, color=col, s=26, zorder=3)
    axs[2].plot([i - 0.25, i + 0.25], [np.nanmedian(T)] * 2, color="black", lw=2)
axs[2].axhline(600, color=CP, ls=":", lw=1.5); axs[2].text(2.45, 610, "論文 約600", ha="right", fontsize=9, color="#555555")
axs[2].set_xticks([0, 1, 2]); axs[2].set_xticklabels(["1倍・round", "2倍・round", "1倍・floor"], fontsize=10)
axs[2].set_xlim(-0.5, 2.5)
axs[2].set_ylabel("time step"); axs[2].set_title("赤がそろう時刻（黒線＝中央値）", fontsize=13, fontweight="bold")
axs[2].spines["top"].set_visible(False); axs[2].spines["right"].set_visible(False)
fig.tight_layout(); save_fig(fig, "p2_values")
print("  赤がそろう時刻 1倍", np.sort(T1), " 2倍", np.sort(T2), " floor", np.sort(TF))


# ---- 図4c：2体の加速の力（論文と同じ軸：横 相対的な向き、縦 前後の距離。色の幅は論文と同じ ±3）
def unwrap(pos, S=50):
    d = (np.diff(pos.astype(float), axis=0) + S / 2) % S - S / 2
    return np.concatenate([pos[:1].astype(float), pos[0] + np.cumsum(d, axis=0)])


def speed_samples(pos, S=50):
    """make_figs_1130.py の turn_samples と同じ計算で、前後の距離・相対的な向き・加速の力を返す"""
    X = unwrap(pos); v = np.diff(X, axis=0); acc = v[1:] - v[:-1]; head = v[:-1]; Xt = X[1:-1]
    out = []
    for f in range(2):
        g_ = 1 - f; h = head[:, f]; nh = np.linalg.norm(h, axis=1)
        u = np.zeros_like(h); ok = nh > 1e-9; u[ok] = h[ok] / nh[ok, None]
        spd = (acc[:, f] * u).sum(1)
        hg = head[:, g_]; ng = np.linalg.norm(hg, axis=1)
        r = (Xt[:, g_] - Xt[:, f] + S / 2) % S - S / 2; fb = (r * u).sum(1)
        ang = np.degrees(np.arccos(np.clip((u * hg).sum(1) / np.maximum(ng, 1e-9), -1, 1)))
        good = ok & (ng > 1e-9)
        out.append(np.stack([fb, ang, spd], 1)[good])
    return np.concatenate(out)


XLO = np.arange(0, 26, 5)            # 相対的な向き：0〜45°を 20° の窓で（中心 10〜35°、図4b の図と同じ）
YLO = np.arange(-4, 2.01, 0.5)       # 前後の距離：2 の窓で（中心 −3〜3）
fig, axs = plt.subplots(1, 2, figsize=(8.4, 3.6))
for ax, run, ttl, col in zip(axs, ("x1", "x2"), ("α 1倍", "α 2倍"), (C1, C2)):
    S_ = np.concatenate([speed_samples(p) for p in npz(run, "pair")["pos"]])
    fb, ang, sv = S_.T
    M = np.full((len(YLO), len(XLO)), np.nan)
    for i, y0 in enumerate(YLO):
        sy = (fb >= y0) & (fb < y0 + 2)
        for j, x0 in enumerate(XLO):
            s_ = sy & (ang >= x0) & (ang < x0 + 20)
            if s_.sum() >= 20:
                M[i, j] = sv[s_].mean()
    im = ax.imshow(M, origin="lower", cmap="RdBu_r", vmin=-3, vmax=3, aspect="auto",
                   extent=(XLO[0] + 10 - 2.5, XLO[-1] + 10 + 2.5, YLO[0] + 1 - 0.25, YLO[-1] + 1 + 0.25))
    ax.set_title(f"{ttl}（最大 {np.nanmax(np.abs(M)):.2f}）", color=col, fontsize=13, fontweight="bold")
    ax.set_xlabel("relative heading（相対的な向き）")
axs[0].set_ylabel("distance front-back（前後の距離）")
cb = fig.colorbar(im, ax=axs, shrink=0.9, pad=0.02); cb.set_label("speeding force（赤＝速くなる）")
save_fig(fig, "p2_fig4c_both")


# ================================================================ (3) 論文の図の切り抜き
try:
    import pymupdf
    PAPER = os.path.join(os.path.dirname(KEN), "paper")
    CROPS = {
        "p2_fig4c": ("2_emergenceOfACoherentAndCohesiveSwarm.pdf", 6, (355, 250, 560, 432)),   # 論文2 図4c：2体の加速の力
        "p2_figS4": ("2_Appendix.pdf", 8, (183, 128, 500, 340)),                               # 付録 図S4（説明文では Figure S3）：3体
        "p2_figS4_turn": ("2_Appendix.pdf", 8, (183, 236, 500, 340)),                          # 図S4 の下の段（旋回の力 b2・c2・d2）
    }
    for name, (pdf, page, clip) in CROPS.items():
        pg = pymupdf.open(os.path.join(PAPER, pdf))[page - 1]
        pg.get_pixmap(dpi=220, clip=pymupdf.Rect(*clip)).save(os.path.join(OUT, f"paper_{name}.png"))
        print("saved paper", name)
except ImportError:
    print("pymupdf がないので、論文の図の切り抜きは飛ばした")


# ---- 図S4：3体の旋回の力（b シミュレーション・c 2体の力の平均で予測・d 差）。fig40（2倍）・fig45（1倍）の下の段を切り出す
def crop_bottom(name):
    im = Image.open(os.path.join(RFIG, name + ".png")).convert("RGB")
    W_, H_ = im.size
    return im.crop((0, int(H_ * 0.505), W_, H_))


rows = [("α 1倍", C1, crop_bottom("fig45_planN_x1_trio")), ("α 2倍", C2, crop_bottom("fig40_planN_trio"))]
pp = os.path.join(OUT, "paper_p2_figS4_turn.png")
if os.path.exists(pp):
    rows.insert(0, ("論文 図S4（下の段）", "#555555", Image.open(pp).convert("RGB")))
fig, axs = plt.subplots(len(rows), 1, figsize=(9.0, 3.1 * len(rows)))
for ax, (ttl, col, im) in zip(axs, rows):
    ax.imshow(im); ax.set_axis_off()
    ax.set_title(ttl, color=col, fontsize=14, fontweight="bold", loc="left")
fig.tight_layout(); save_fig(fig, "p2_trio_turn")
