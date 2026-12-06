"""
movie_B.py — 砂時計のモデル（B）を動かした動画（GIF）を作る（12/3）

上：容器の中の個体（灰色＝壁、赤＝壁の接線を使った個体、黒＝それ以外、灰色の線＝最近の軌跡）
下：左・中央・右の区画にいる個体数（論文1 図17・19 と同じ数え方）

使い方（研究/砂時計/ で）
    py -3.14 scripts/movie_B.py                       # 赤（P=40, α=0.2）、wall_dir の random と weighted
    py -3.14 scripts/movie_B.py --steps 800 --seed 1
出力：fig/movie_B_<wall_dir>_R<R_W>_P<P>_a<α>_s<seed>[_<init>][_len<長さ>_N<N>][_L<L>].gif（12/3 の最初の2本は R_W=3 で、名前に R がない）
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.animation import FuncAnimation, PillowWriter  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent                                   # 研究/砂時計/
sys.path.insert(0, str(ROOT))
from hourglass_B import CrabHourglassB, region_counts  # noqa: E402

plt.rcParams["font.family"] = ["Yu Gothic", "MS Gothic", "sans-serif"]


def make_movie(wall_dir, P, alpha, seed, steps, N, tail, every, fps, R_W, init="random", arena_len=90, L=6.0):
    m = CrabHourglassB(N=N, P=P, alpha=alpha, seed=seed, wall_dir=wall_dir, R_W=R_W, init=init, arena_len=arena_len, L=L)
    pos, near, rc = [m.position.copy()], [m.near_wall.copy()], [region_counts(m.position, m.x0, m.x1)]
    for _ in range(steps):
        m.step()
        pos.append(m.position.copy()); near.append(m.near_wall.copy())
        rc.append(region_counts(m.position, m.x0, m.x1))
    pos, near, rc = np.array(pos), np.array(near), np.array(rc)

    S = m.S
    yc = (S - 1) / 2
    ylo, yhi = yc - m.arena_w / 2 - 2, yc + m.arena_w / 2 + 2
    fig, (ax, bx) = plt.subplots(2, 1, figsize=(9, 4.2), gridspec_kw=dict(height_ratios=[1.1, 1]))
    ax.imshow(m.wall.T, origin="lower", cmap="Greys", vmin=0, vmax=2.5, extent=(-0.5, S - 0.5, -0.5, S - 0.5))
    for xe in m.x0 + (m.x1 - m.x0) * np.array([1 / 3, 2 / 3]):
        ax.axvline(xe, color="tab:blue", lw=0.6, ls=":")
    ax.set_xlim(m.x0 - 2, m.x1 + 2); ax.set_ylim(ylo, yhi); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    lines = [ax.plot([], [], color="0.6", lw=0.6)[0] for _ in range(N)]
    sc = ax.scatter([], [], s=12)
    title = ax.set_title("")

    labels, colors = ("左", "中央", "右"), ("tab:blue", "tab:red", "tab:green")
    for i in range(3):
        bx.plot(np.arange(steps + 1), rc[:, i], color=colors[i], lw=0.8, label=labels[i])
    cur = bx.axvline(0, color="k", lw=0.8)
    bx.set_xlim(0, steps); bx.set_ylim(0, N); bx.set_xlabel("ステップ"); bx.set_ylabel("区画の個体数")
    bx.legend(loc="upper right", ncol=3, fontsize=8)
    fig.tight_layout()

    frames = range(0, steps + 1, every)

    def update(t):
        lo = max(0, t - tail)
        for k, ln in enumerate(lines):
            seg = pos[lo:t + 1, k]
            jump = np.flatnonzero(np.abs(np.diff(seg, axis=0)).max(axis=1) > S / 2)   # 念のため
            ln.set_data(seg[:, 0], seg[:, 1]) if jump.size == 0 else ln.set_data([], [])
        sc.set_offsets(pos[t])
        sc.set_color(np.where(near[t], "tab:red", "k"))
        cur.set_xdata([t, t])
        title.set_text(f"B・wall_dir={wall_dir}・R_W={R_W:g}・init={init}　P={P}, α={alpha}, N={N}, seed={seed}　t={t}")
        return lines + [sc, cur, title]

    out = ROOT / "fig" / (f"movie_B_{wall_dir}_R{R_W:g}_P{P}_a{alpha}_s{seed}" + ("" if init == "random" else f"_{init}")
                         + ("" if arena_len == 90 else f"_len{arena_len}_N{N}") + ("" if L == 6.0 else f"_L{L:g}") + ".gif")
    out.parent.mkdir(exist_ok=True)
    FuncAnimation(fig, update, frames=frames, blit=False).save(out, writer=PillowWriter(fps=fps), dpi=80)
    plt.close(fig)
    print(f"{out.relative_to(ROOT)}  区画の平均（t≥100）= {rc[100:].mean(0).round(1)}")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--wall_dir", nargs="+", default=["random", "weighted"])
    ap.add_argument("--P", type=int, default=40)
    ap.add_argument("--alpha", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--N", type=int, default=60)
    ap.add_argument("--tail", type=int, default=5)
    ap.add_argument("--every", type=int, default=2)
    ap.add_argument("--fps", type=int, default=15)
    ap.add_argument("--R_W", type=float, default=2.0)
    ap.add_argument("--init", default="random")
    ap.add_argument("--arena_len", type=int, default=90)   # 12/5 までの容器。論文1 の図18 に合わせるなら 30（--N 40）
    ap.add_argument("--L", type=float, default=6.0)
    a = ap.parse_args()
    for wd in a.wall_dir:
        make_movie(wd, a.P, a.alpha, a.seed, a.steps, a.N, a.tail, a.every, a.fps, a.R_W, a.init, a.arena_len, a.L)
