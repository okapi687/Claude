"""ゼミ資料（make_slides_seminar.py）のカニ時計の図を作る。出力は ./img/sem_hg_*.png・sem_hg_movie.gif
カニ時計のモデルは 研究/カニ時計/model/hourglass_paper2.py の CrabHourglassPaper2（読むだけ。カニ時計フォルダの中は変えない）。
設定はカニ時計の今の基準（砂21・砂24・砂28）：論文2版（論文2 のベストの設定、α 2倍・round）、緑 P=40・α=0.5、L=4、
容器 30×15・N=40、壁を見る近傍 R_W=2、読み方 B、b と b+π は weighted。初期配置は容器の中にランダム。

(1) sem_hg_wall.png   壁の原理の図：容器のサイト（壁・床・壁を見る近傍 N_W）と、壁の近くの1匹の向きの決め方
(2) sem_hg_movie.gif  時計の動画（seed 0、最初の 500 ステップを捨ててから 1200 ステップ、4 ステップごと）。
                      12/8 の2回目：下に区画の個体数（論文1 図19 と同じ積み上げ）を、動画と同じ時刻まで描き足していく形にした
(3) sem_hg_osc.png    振動しているかの図：左・中央・右の区画の個体数（論文1 図19 と同じ積み上げ）と、群れの位置。
                      壁沿いの処理あり（weighted）と、なし（none：壁に入れないだけ）を同じ seed で並べる
(4) sem_hg_osc_model.png  論文1 図19 と比べる用：手元のモデルの区画の個体数を、図19 と同じ形（5000 ステップ、縦 0〜40、
                      7 ステップごとの平均、同じ色）で描いたもの（12/8 の2回目）。設定は (2) と同じ（12/8 の砂30 までで一番よい設定のまま）
使い方：python make_figs_hourglass.py
"""
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import animation
from matplotlib.patches import FancyArrowPatch, Rectangle

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # 報告資料/（12/10 にスクリプトを scripts/ へ移した）
KEN = os.path.dirname(HERE)
sys.path.insert(0, KEN)                                         # model.MAM_basic_paper2_best を読むため
sys.path.insert(0, os.path.join(os.path.dirname(KEN), "カニ時計", "model"))
from hourglass_paper2 import CrabHourglassPaper2, region_counts, swarm_position  # noqa: E402

OUT = os.path.join(HERE, "img")
plt.rcParams["font.family"] = ["Yu Gothic", "Meiryo", "MS Gothic", "sans-serif"]
plt.rcParams.update({"axes.edgecolor": "#888888", "axes.labelcolor": "#323232", "xtick.color": "#4A4A4A",
                     "ytick.color": "#4A4A4A", "font.size": 11})
NAVY, ORANGE, GRAY = "#1F2A44", "#B85A08", "#9A9A9A"
RC = ["#66C3EE", "#F47FAA", "#A8D86E"]                          # 論文1 図19 の色（左・中央・右）
BASE = dict(N=40, P=40, alpha=0.5, L=4.0, R_W=2.0, arena_len=30, arena_w=15)
BURN = 500


def save(fig, name):
    fig.savefig(os.path.join(OUT, f"sem_hg_{name}.png"), dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved", name)


def crop(m, pad=1):
    """容器のまわりだけを描く範囲（壁を pad サイトだけ含める）"""
    xs, ys = np.where(~m.wall)
    return xs.min() - pad, xs.max() + pad, ys.min() - pad, ys.max() + pad


# ================================================================ (1) 壁の原理
m = CrabHourglassPaper2(seed=0, wall_dir="weighted", **BASE)
x0, x1, y0, y1 = crop(m)
nw = np.zeros_like(m.wall)
for (x, y) in m._nearest_tangents:
    nw[x, y] = True
fig, axs = plt.subplots(1, 2, figsize=(12.5, 4.4), gridspec_kw=dict(width_ratios=[1.45, 1]))
ax = axs[0]
for x in range(x0, x1 + 1):
    for y in range(y0, y1 + 1):
        col = "#4A4A4A" if m.wall[x, y] else ("#F6D9BC" if nw[x, y] else "white")
        ax.add_patch(Rectangle((x - 0.5, y - 0.5), 1, 1, facecolor=col, edgecolor="#DDDDDD", lw=0.3))
for (x, y), angs in list(m._nearest_tangents.items())[::3]:   # 接線の向き b（3つに1つ）
    a = angs[0]
    ax.plot([x - 0.4 * np.cos(a), x + 0.4 * np.cos(a)], [y - 0.4 * np.sin(a), y + 0.4 * np.sin(a)], color=ORANGE, lw=1.0)
for xe in (m.x0 + (m.x1 - m.x0) / 3, m.x0 + 2 * (m.x1 - m.x0) / 3):
    ax.axvline(xe, color=NAVY, ls="--", lw=1)
for t, xc in (("左", m.x0 + (m.x1 - m.x0) / 6), ("中央", (m.x0 + m.x1) / 2), ("右", m.x1 - (m.x1 - m.x0) / 6)):
    ax.text(xc, y1 + 0.9, t, ha="center", fontsize=12, color=NAVY)
ax.set_xlim(x0 - 0.5, x1 + 0.5); ax.set_ylim(y0 - 0.5, y1 + 2); ax.set_aspect("equal"); ax.axis("off")
ax.set_title("容器 30×15 サイト（灰色＝壁、橙＝壁を見る近傍 N_W：壁から距離 2 以内）\n橙の線＝そのサイトの接線の向き b（一番近い壁の接線、式(10b)）",
             fontsize=11)

ax = axs[1]                                                    # 壁の近くの1匹：向きの決め方
ax.set_xlim(-1.6, 2.6); ax.set_ylim(-1.75, 1.75); ax.set_aspect("equal"); ax.axis("off")
ax.add_patch(Rectangle((-1.6, -1.75), 4.2, 0.45, facecolor="#4A4A4A"))
ax.text(0.5, -1.53, "壁", color="white", ha="center", va="center", fontsize=12)
ax.plot(0, -0.6, "o", color=NAVY, ms=12)
th = np.radians(35)


def arrow(ang, col, lab, dx=0, dy=0, ls="-", lw=2.5):
    ax.add_patch(FancyArrowPatch((0, -0.6), (1.5 * np.cos(ang), -0.6 + 1.5 * np.sin(ang)), arrowstyle="-|>",
                                 mutation_scale=18, color=col, lw=lw, ls=ls))
    ax.text(1.5 * np.cos(ang) + dx, -0.6 + 1.5 * np.sin(ang) + dy, lab, color=col, fontsize=12, ha="center")


arrow(th, NAVY, "今の向き θ", 0.15, 0.12)
arrow(0, ORANGE, "b", 0.15, -0.3)
arrow(np.pi, ORANGE, "b+π", -0.1, -0.3, ls="--", lw=1.8)
ax.text(0.5, 1.45, "b を選ぶ確率 ＝ (1 + cos(b − θ)) / 2", ha="center", fontsize=12)
ax.text(0.5, 1.05, "（今の向きに近いほうが選ばれやすい：weighted）", ha="center", fontsize=10.5, color="#555555")
ax.set_title("壁の近くの1匹：b か b+π を選び（式(10a)）、\n式(13) の自分の移動の代わりに使って向きを更新", fontsize=11)
fig.tight_layout(); save(fig, "wall")


# ================================================================ (2) 動画と (3) 振動の図
def run(wall_dir, steps, keep_pos=False):
    m = CrabHourglassPaper2(seed=0, wall_dir=wall_dir, **BASE)
    for _ in range(BURN):
        m.step()
    reg, X, pos, near = [], [], [], []
    for _ in range(steps):
        m.step()
        reg.append(region_counts(m.position, m.x0, m.x1)); X.append(swarm_position(m.position, m.x0))
        if keep_pos:
            pos.append(m.position.copy()); near.append(m.near_wall.copy())
    return m, np.array(reg), np.array(X), np.array(pos), np.array(near)


T_OSC = 3000
mw, regw, Xw, posw, nearw = run("weighted", T_OSC, keep_pos=True)
mn, regn, Xn, _, _ = run("none", T_OSC)

# ---- (2) 動画：最初の 1200 ステップを 4 ステップごと。下に区画の個体数を描き足していく
x0, x1, y0, y1 = crop(mw)
fig, (ax, axr) = plt.subplots(2, 1, figsize=(6.4, 5.4), gridspec_kw=dict(height_ratios=[2.6, 1]))
ax.imshow(np.where(mw.wall, 0.3, 1.0).T, cmap="gray", vmin=0, vmax=1, origin="lower",
          extent=(-0.5, mw.S - 0.5, -0.5, mw.S - 0.5))
for xe in (mw.x0 + (mw.x1 - mw.x0) / 3, mw.x0 + 2 * (mw.x1 - mw.x0) / 3):
    ax.axvline(xe, color=NAVY, ls="--", lw=0.8)
for t_, xc, col in (("左", mw.x0 + (mw.x1 - mw.x0) / 6, RC[0]), ("中央", (mw.x0 + mw.x1) / 2, RC[1]),
                    ("右", mw.x1 - (mw.x1 - mw.x0) / 6, RC[2])):
    ax.text(xc, y0 + 0.2, t_, ha="center", va="bottom", fontsize=10, color="white",
            bbox=dict(boxstyle="round,pad=0.2", fc=col, ec="none"))
ax.set_xlim(x0 - 0.5, x1 + 0.5); ax.set_ylim(y0 - 0.5, y1 + 0.5); ax.axis("off")
sc = ax.scatter([], [], s=42, edgecolor="white", lw=0.5)
ttl = ax.set_title("", fontsize=11)
T_MOV = 1200
axr.set_xlim(0, T_MOV); axr.set_ylim(0, 40); axr.set_yticks([0, 20, 40]); axr.set_ylabel("個体数", fontsize=10)
axr.set_xlabel("time step", fontsize=10)
axr.spines["top"].set_visible(False); axr.spines["right"].set_visible(False)
cur = axr.axvline(0, color=NAVY, lw=1)
FR = range(0, T_MOV, 4)
polys = []


def draw(f):
    p, nr = posw[f], nearw[f]
    sc.set_offsets(p.astype(float)); sc.set_facecolor([ORANGE if v else NAVY for v in nr])
    l, c, r = regw[f]
    ttl.set_text(f"t = {f}　左 {l}・中央 {c}・右 {r} 匹（橙＝壁の接線を使った個体）")
    for q in polys:
        q.remove()
    polys.clear()
    t = np.arange(f + 1)
    polys.extend(axr.stackplot(t, regw[:f + 1, 0], regw[:f + 1, 1], regw[:f + 1, 2], colors=RC, step="post"))
    cur.set_xdata([f, f])
    return sc, ttl


fig.tight_layout()
ani = animation.FuncAnimation(fig, draw, frames=FR, blit=False)
ani.save(os.path.join(OUT, "sem_hg_movie.gif"), writer=animation.PillowWriter(fps=12), dpi=90)
plt.close(fig); print("saved movie")


# ---- (3) 振動の図：区画の個体数（7 ステップごとの平均、論文1 図19 と同じ積み上げ）と群れの位置
def stack(ax, reg, title):
    k = 7
    r = reg[:len(reg) // k * k].reshape(-1, k, 3).mean(1)
    t = np.arange(len(r)) * k
    ax.stackplot(t, r[:, 0], r[:, 1], r[:, 2], colors=RC, labels=["左", "中央", "右"])
    ax.set_xlim(0, t[-1]); ax.set_ylim(0, 40); ax.set_ylabel("個体数")
    ax.set_title(title, fontsize=12, loc="left")


fig, axs = plt.subplots(3, 1, figsize=(9.5, 6.4), sharex=True, gridspec_kw=dict(height_ratios=[1, 1, 0.9]))
stack(axs[0], regw, "壁沿いの処理あり（weighted）：左と右が交互に多くなる")
stack(axs[1], regn, "壁沿いの処理なし（壁に入れないだけ）：端に長く溜まり、たまにしか移らない")
axs[0].legend(loc="upper right", ncol=3, fontsize=9, framealpha=0.9)
Lx = mw.x1 - mw.x0
axs[2].plot(Xw, color=ORANGE, lw=1, label="あり")
axs[2].plot(Xn, color=GRAY, lw=1, label="なし")
for v in (Lx / 3, 2 * Lx / 3):
    axs[2].axhline(v, color=NAVY, ls="--", lw=0.8)
axs[2].set_ylim(0, Lx); axs[2].set_ylabel("群れの位置"); axs[2].set_xlabel("time step（最初の 500 を捨てたあと）")
axs[2].legend(loc="upper right", ncol=2, fontsize=9)
for ax in axs:
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
fig.tight_layout(); save(fig, "osc")


# ---- (4) 論文1 図19 と同じ形：5000 ステップの区画の個体数（7 ステップごとの平均）
T_P = 5000
_, regp, _, _, _ = run("weighted", T_P)
k = 7
r = regp[:len(regp) // k * k].reshape(-1, k, 3).mean(1)
t = np.arange(len(r)) * k
fig, ax = plt.subplots(figsize=(7.5, 5.0))
ax.stackplot(t, r[:, 0], r[:, 1], r[:, 2], colors=RC, labels=["左", "中央", "右"])
ax.set_xlim(0, T_P); ax.set_ylim(0, 40); ax.set_xticks(range(0, T_P + 1, 1000)); ax.set_yticks(range(0, 41, 5))
ax.set_xlabel("time step（最初の 500 を捨てたあと）"); ax.set_ylabel("個体数")
ax.legend(loc="upper right", ncol=3, fontsize=9, framealpha=0.9)
fig.tight_layout(); save(fig, "osc_model")
