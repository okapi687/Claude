"""カニ時計.pdf に入れる図を、紙に載る大きさで描く（12/25）。

使い方：py -3.14 scripts/make_summary_figs.py（そのあと make_summary_pdf.py で PDF にする）
出力：fig/summary/*.svg
図の幅は PDF の本文の幅（178mm ＝ 7.0 インチ）に合わせてある。文字は PDF の上で 8.5〜10pt になる。
data/ の結果を読むだけで、実験は回し直さない（容器の図だけ、モデルを作って壁の形を読む）。
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "model"))
from hourglass_paper2 import FINAL, CrabHourglassPaper2  # noqa: E402

DATA, OUT, PAPER = ROOT / "data", ROOT / "fig" / "summary", ROOT / "paper"
W = 7.0
INK, GRAY, BLUE, ORANGE = "#222222", "#8a8f96", "#1b5e8c", "#c2620c"
REG = ["#66c5f2", "#ff75a8", "#a6dc6e"]              # 左・中央・右。論文1 図19 と同じ色
plt.rcParams.update({"font.family": ["Yu Gothic", "Meiryo", "sans-serif"], "font.weight": "medium", "font.size": 9, "axes.titlesize": 10,
                     "axes.titleweight": "bold", "axes.labelsize": 9, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "legend.fontsize": 8.5,
                     "legend.frameon": False, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#777777",
                     "axes.grid": True, "grid.color": "#e6e8eb", "grid.linewidth": 0.6, "axes.axisbelow": True, "lines.linewidth": 1.8,
                     "text.color": INK, "axes.labelcolor": INK, "axes.unicode_minus": False})


def load(name):
    return json.loads((DATA / f"{name}.json").read_text(encoding="utf-8"))


def save(fig, name):
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / f"{name}.svg", metadata={"Date": None}); plt.close(fig); print(name)


def dots(ax, x, ys, color):
    """シードごとの点と、中央値の横線"""
    ys = np.asarray(ys, float)
    ax.scatter(x + np.linspace(-0.16, 0.16, len(ys)), ys, s=13, color=color, alpha=0.6, lw=0, zorder=3)
    ax.plot([x - 0.3, x + 0.3], [np.median(ys)] * 2, color=color, lw=2.4, zorder=4)


def fig_arena():
    m = CrabHourglassPaper2(seed=0, **FINAL)
    wall = np.asarray(m.wall)
    X, Y = np.meshgrid(*[np.arange(n) for n in wall.shape], indexing="ij")
    wx, wy = X[wall], Y[wall]
    near = np.zeros_like(wall)
    for x, y in zip(*np.where(~wall)):
        near[x, y] = ((wx - x) ** 2 + (wy - y) ** 2 <= m.R_W ** 2).any()
    fig, (a, b) = plt.subplots(1, 2, figsize=(W, 2.35), width_ratios=[1.75, 1], layout="constrained")
    a.pcolormesh(np.where(wall, 0, np.where(near, 1, 2)).T, cmap=ListedColormap(["#5b6168", "#f6c89a", "#ffffff"]), edgecolors="#dfe2e6", lw=0.3)
    c = np.where(~wall)
    a.set(xlim=(c[0].min() - 1, c[0].max() + 2), ylim=(c[1].min() - 1, c[1].max() + 2), aspect="equal", xticks=[], yticks=[],
          title="容器 30×15（橙：壁から距離 2 以内）")
    for k in (1, 2):
        a.axvline(m.x0 + 0.5 + k * (m.x1 - m.x0) / 3, color=BLUE, ls="--", lw=1.1)
    yc = (c[1].min() + c[1].max() + 1) / 2
    for k, s in enumerate(("左", "中央", "右")):
        a.text(m.x0 + 0.5 + (k + 0.5) * (m.x1 - m.x0) / 3, yc, s, ha="center", va="center", color=BLUE, fontsize=11)
    d = np.linspace(0, 180, 181)
    b.plot(d, (1 + np.cos(np.radians(d))) / 2, color=ORANGE); b.plot([0, 180], [0.5, 0.5], color=GRAY, ls="--", lw=1.4)
    b.text(176, 0.55, "文面：いつも 1/2", ha="right", color="#666"); b.text(62, 0.84, "weighted", color=ORANGE)
    b.set(xlabel="b と今の向き θ の差（度）", ylabel="b を選ぶ確率", xticks=[0, 45, 90, 135, 180], ylim=(0, 1.03), xlim=(0, 180), title="接線の向きの選び方")
    for ax in (a,):
        ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(False)
    save(fig, "arena")


def stack(ax, rc, title):
    ax.stackplot(np.arange(len(rc)), np.asarray(rc, float).T, colors=REG, lw=0, labels=["左", "中央", "右"])
    ax.set(ylim=(0, 40), xlim=(0, len(rc)), yticks=[0, 20, 40], ylabel="個体数"); ax.set_title(title, loc="left"); ax.grid(False)


def big(name, read):
    return next(r for r in (load(name)["fig"] if name == "plan27_final" else load(name)) if r["read"] == read and r.get("rc"))


def fig_19():
    r = big("plan27_final", "A")
    img = plt.imread(PAPER / "論文1の図" / "fig19.png")[16:450, 44:721]        # 目盛りの内側だけ
    fig, ax = plt.subplots(2, 1, figsize=(W, 3.5), layout="constrained")
    ax[0].imshow(img, extent=(0, 5000, 0, 40), aspect="auto"); ax[0].set(yticks=[0, 20, 40], ylabel="個体数"); ax[0].grid(False)
    ax[0].set_xticks(range(0, 5001, 1000), [str(15000 + t) for t in range(0, 5001, 1000)])
    ax[0].set_title("論文1 図19", loc="left")
    stack(ax[1], r["rc"], "決めた設定（seed 0）"); ax[1].set_xlabel("ステップ")
    fig.legend(*ax[1].get_legend_handles_labels(), loc="outside upper right", ncol=3)
    save(fig, "fig19")


def fig_18():
    r = big("plan27_final", "A"); wall = np.asarray(r["wall"])
    fig = plt.figure(figsize=(W, 2.75), layout="constrained")
    L, R = fig.subfigures(1, 2, width_ratios=[1, 1.45])
    a = L.subplots(); a.imshow(plt.imread(PAPER / "論文1の図" / "fig18.png")); a.axis("off"); a.set_title("論文1 図18")
    axes = R.subplots(3, 3); R.suptitle("決めた設定（60 ステップごと）", fontsize=10, fontweight="bold")
    c = np.where(~wall)
    for ax, tr in zip(axes.ravel(), r["snaps"]):
        tr = np.asarray(tr)
        ax.imshow(np.where(wall, 0, 1).T, origin="lower", cmap="gray", vmin=0, vmax=1)
        ax.plot(tr[:, :, 0], tr[:, :, 1], color="k", lw=0.35)
        ax.plot(tr[-1, :, 0], tr[-1, :, 1], "s", ms=1.3, color="k")
        ax.set(xlim=(c[0].min() - 1.5, c[0].max() + 1.5), ylim=(c[1].min() - 1.5, c[1].max() + 1.5)); ax.axis("off")
    save(fig, "fig18")


def fig_select():
    p23, p25 = load("plan23_mode_A"), load("plan25_rotation")
    k = lambda wd: 5 * 4 + ("random", "once", "weighted", "neighbor").index(wd)      # plan23 の JOBS：緑・L=4 は最後の 4 つ
    get = lambda wd: [r["period"] for r in p23 if r["i"] == k(wd)]
    rows = [("random\n（文面どおり）", get("random"), GRAY), ("once\n（1回だけ引く）", get("once"), GRAY),
            ("neighbor\n（近くの個体）", get("neighbor"), GRAY), ("weighted\n（近いほど選ぶ）", get("weighted"), ORANGE),
            ("nearest\n（必ず近い方）", [r["period"] for r in p25 if r["name"] == "A・nearest N=40"], GRAY)]
    fig, ax = plt.subplots(figsize=(W, 2.6), layout="constrained")
    ax.axhspan(200, 350, color="#e8f0f7", lw=0); ax.axhline(278, color=BLUE, ls="--", lw=1.3)
    ax.text(4.55, 292, "論文 278", color=BLUE, ha="right", va="bottom")
    for x, (n, y, c) in enumerate(rows):
        dots(ax, x, y, c if c == ORANGE else "#5b6168"); ax.text(x + 0.34, np.median(y) * (0.9 if c == ORANGE else 1), f"{np.median(y):.0f}", va="center", fontsize=8.5)
        print("  ", n.split("\n")[0], len(y), np.median(y), min(y), max(y))
    ax.set(yscale="log", ylim=(130, 3000), xlim=(-0.5, 4.6), xticks=range(5), xticklabels=[r[0] for r in rows], ylabel="往復の周期（ステップ）")
    ax.set_yticks([200, 500, 1000, 2000], ["200", "500", "1000", "2000"]); ax.minorticks_off()
    save(fig, "select")


def fig_alpha():
    p = load("plan24_vary"); al = {0.1: 2, 0.2: 3, 0.3: 4, 0.4: 5, 0.5: 0}
    fig, ax = plt.subplots(1, 2, figsize=(W, 2.35), layout="constrained")
    for x, (a, i) in enumerate(al.items()):
        for q, key in zip(ax, ("cluster", "period")):
            y = [r[key] for r in p if r["i"] == i]
            dots(q, x, y, ORANGE if a == 0.5 else "#5b6168"); print("  α", a, key, round(float(np.median(y)), 2), round(float(np.mean(y)), 2))
    for q in ax:
        q.set(xticks=range(5), xticklabels=[f"{a}" for a in al], xlabel="α（モデルの中で 2倍にする）")
    ax[0].set(ylim=(0, 1.08), ylabel="最大の塊の割合", title="群れが1つのままか"); ax[1].axhline(278, color=BLUE, ls="--", lw=1.3)
    ax[1].text(2.5, 300, "論文 278", color=BLUE, ha="center"); ax[1].set(ylabel="ステップ", title="往復の周期", yscale="log", ylim=(50, 1300))
    ax[1].set_yticks([50, 100, 200, 500, 1000], ["50", "100", "200", "500", "1000"]); ax[1].minorticks_off()
    save(fig, "alpha")


def fig_wallw():
    fig, ax = plt.subplots(2, 1, figsize=(W, 3.3), sharex=True, layout="constrained")
    stack(ax[0], big("plan27_final", "A")["rc"][:3000], "決めた設定（A・weighted）")
    stack(ax[1], big("plan38_reproduce", "ω_w")["rc"][:3000], "wall_w（接線の重みを足す）"); ax[1].set_xlabel("ステップ")
    fig.legend(*ax[1].get_legend_handles_labels(), loc="outside upper right", ncol=3)
    save(fig, "wallw")


def fig_paper3():
    A = [r for r in load("plan27_final")["fig"] if r["read"] == "A"]
    fig, ax = plt.subplots(1, 3, figsize=(W, 2.6), width_ratios=[1.15, 1, 1.15], layout="constrained")
    a = ax[0]; a.axhspan(65, 98, color="#dbe8f3", lw=0); a.text(5.45, 106, "論文の N≥8：65〜98", color=BLUE, ha="right", fontsize=8.5)
    for x, N in enumerate((1, 2, 4, 8, 16, 40)):
        dots(a, x, [r["top"][0] for r in A if r["N"] == N], ORANGE if N >= 8 else "#5b6168")
    a.set(yscale="log", ylim=(9, 3000), xticks=range(6), xticklabels=[1, 2, 4, 8, 16, 40], xlabel="N", ylabel="一番強い周期（秒）", title="群れの大きさ（Fig.4）")
    a.set_yticks([10, 100, 1000], ["10", "100", "1000"]); a.minorticks_off()
    B = [r for r in A if r["N"] == 40]
    gp, de = (np.concatenate([r[k] for r in B]) for k in ("gp", "dens"))
    b = ax[1]; e = np.arange(0, 31, 2.5); idx = np.digitize(gp, e) - 1
    ks = [k for k in range(12) if (idx == k).sum() >= 20]
    b.plot([(e[k] + 1.25) for k in ks], [de[idx == k].mean() for k in ks], "o-", color=ORANGE, ms=4)
    print("   密度", [round(de[idx == k].mean(), 2) for k in ks])
    for x0, x1, lo, hi in ((0, 10, 8, 10), (20, 30, 8, 10)):
        b.fill_between([x0, x1], lo, hi, color="#dbe8f3", lw=0)
    b.plot([10, 20], [5, 5], color=BLUE, lw=5, alpha=0.35, solid_capstyle="butt"); b.text(15, 6.1, "論文", color=BLUE, ha="center"); b.text(15, 14.2, "モデル", color=ORANGE, ha="center")
    b.set(ylim=(0, 16), xlim=(0, 30), xticks=[0, 10, 20, 30], xlabel="集団の位置（サイト）", ylabel="近くの個体の数", title="密度（Fig.5）")
    c = ax[2]; v = np.arange(1, 9) * 7
    for key, col, lab, dx in (("ends", "#5b6168", "端", -1.4), ("center", REG[1], "中央", 1.4)):
        y = np.concatenate([r[key] for r in B]); n = np.array([(y == q).sum() for q in v[:-1]] + [(y >= v[-1]).sum()])
        c.bar(v + dx, n / len(y) * 100, 2.8, color=col, label=lab); print("  ", lab, (n / len(y) * 100).round(1))
    c.set(xticks=v[::1], xticklabels=[*map(str, v[:-1]), "56〜"], xlabel="区画に続けた時間（秒）", ylabel="割合（%）", title="続けた時間（Fig.6）"); c.legend()
    c.tick_params(axis="x", labelsize=8)
    save(fig, "paper3")


if __name__ == "__main__":
    for f in (fig_arena, fig_19, fig_18, fig_select, fig_alpha, fig_wallw, fig_paper3):
        f()
