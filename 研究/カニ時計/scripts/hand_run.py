"""
hand_run.py — 砂40：手元でカニ時計（論文2版）を動かして見るためのスクリプト（12/21）

既定は 12/25 に決めた設定（砂27、model/hourglass_paper2.py の FINAL）。比べる用に砂40 の wall_w・B も PRESETS に入れてある。1 回動かして、
  1. 区画（左・中央・右）の個体数の積み上げ図（論文1 図19 と同じ形）を PNG で保存
  2. 軌跡つきのアニメーションを GIF で保存（--show なら保存せずに画面に出す）
する。
使い方（研究/カニ時計/ で）
    py -3.14 scripts/hand_run.py                       # 既定の設定・seed 0・2000 ステップ → fig/hand_run_*.png・.gif
    py -3.14 scripts/hand_run.py --preset B --seed 3   # 設定とシードを変える
    py -3.14 scripts/hand_run.py --steps 3000 --show   # 画面で見る（保存しない）
    py -3.14 scripts/hand_run.py --list                # 設定の一覧

手元のフォルダに移すとき
  - モデルは model/hourglass_paper2.py（カニ時計）と、その中で import する研究/モデル検証/model/MAM_basic_paper2_best.py（もとのモデル）の 2 つが要る
  - 下の MODEL_DIR を、hourglass_paper2.py を置いたフォルダに直す。hourglass_paper2.py の中の
    「parents[2] / "モデル検証" / "model"」も、MAM_basic_paper2_best.py を置いたフォルダに合わせる
  - 要るのは numpy と matplotlib（GIF は matplotlib と Pillow で作る。ffmpeg は要らない）
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib import animation

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent                                   # 研究/カニ時計/
MODEL_DIR = ROOT / "model"                           # ← 手元に移したらここを直す
OUT_DIR = ROOT / "fig"
sys.path.insert(0, str(MODEL_DIR))
from hourglass_paper2 import CrabHourglassPaper2, CONDITIONS, FINAL, region_counts  # noqa: E402

for f in ("Yu Gothic", "Meiryo", "MS Gothic", "IPAexGothic", "Noto Sans CJK JP"):
    if f in {x.name for x in matplotlib.font_manager.fontManager.ttflist}:
        plt.rcParams["font.family"] = f
        break

# 緑（P=40・α=0.5）・L=4・容器 30×15・N=40・R_W=2 は共通（砂21・砂24・砂36）
COMMON = dict(L=4.0, **CONDITIONS["緑"])
PRESETS = {
    "final": {k: FINAL[k] for k in ("wall_mode", "wall_dir")},   # 12/25 に決めた設定（砂27）：A・weighted
    "wall_w": dict(wall_dir="nearest", wall_w=1.0),  # 砂36：端で留まって一気に移る。砂40 で 20 シードすべて安定、周期 290（278〜321）
    "B": dict(wall_dir="weighted"),                  # 砂21：今の基準。砂40 で 19/20 安定、周期 284（241〜350）。中央に長くいる
}
DEFAULT = "final"


def simulate(preset, seed, steps, trail):
    m = CrabHourglassPaper2(seed=seed, **COMMON, **PRESETS[preset])
    hist, rc = [m.position.copy()], []
    for _ in range(steps):
        m.step()
        hist.append(m.position.copy())
        rc.append(region_counts(m.position, m.x0, m.x1))
    return m, np.asarray(hist), np.asarray(rc, float)


def plot_regions(m, rc, preset, seed, path):
    fig, ax = plt.subplots(figsize=(10, 3))
    t = np.arange(len(rc))
    ax.stackplot(t, rc[:, 0], rc[:, 1], rc[:, 2], colors=["#5a7db5", "#c75a5a", "#62a86d"], labels=["左", "中央", "右"])
    ax.set_xlim(0, len(rc)); ax.set_ylim(0, m.N)
    ax.set_xlabel("ステップ"); ax.set_ylabel("個体数")
    ax.set_title(f"区画の個体数（{preset}、seed {seed}）", loc="left")
    ax.legend(loc="upper right", ncol=3, fontsize=9)
    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)


def make_anim(m, hist, preset, seed, trail, every):
    fig, ax = plt.subplots(figsize=(8, 4.2))
    S = m.S
    ax.imshow(m.wall.T, origin="lower", cmap="Greys", vmin=0, vmax=1.6, extent=(-0.5, S - 0.5, -0.5, S - 0.5))
    fx, fy = np.nonzero(~m.wall.astype(bool))                     # 床（壁でないサイト）
    ax.set_xlim(fx.min() - 1.5, fx.max() + 1.5); ax.set_ylim(fy.min() - 1.5, fy.max() + 1.5)
    Lx = m.x1 - m.x0
    for b in (m.x0 + Lx / 3, m.x0 + 2 * Lx / 3):
        ax.axvline(b, color="0.6", lw=0.8, ls=":")
    ax.set_xticks([]); ax.set_yticks([]); ax.set_aspect("equal")
    lines = [ax.plot([], [], color="0.4", lw=0.6)[0] for _ in range(m.N)]
    dots = ax.scatter(hist[0][:, 0], hist[0][:, 1], s=28, c="k", zorder=3)
    title = ax.set_title("")
    frames = range(0, len(hist), every)

    def update(i):
        lo = max(0, i - trail)
        for k, ln in enumerate(lines):
            ln.set_data(hist[lo:i + 1, k, 0], hist[lo:i + 1, k, 1])
        dots.set_offsets(hist[i])
        title.set_text(f"{preset}、seed {seed}、t={i}")
        return lines + [dots, title]

    return fig, animation.FuncAnimation(fig, update, frames=frames, interval=60, blit=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="カニ時計（論文2版）を手元で動かす")
    ap.add_argument("--preset", default=DEFAULT, choices=list(PRESETS))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--trail", type=int, default=6, help="軌跡に描く直前のステップ数")
    ap.add_argument("--every", type=int, default=4, help="アニメーションで何ステップごとに 1 コマにするか")
    ap.add_argument("--show", action="store_true", help="保存せずに画面に出す")
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    if a.list:
        for k, v in PRESETS.items():
            print(k, v, "（既定）" if k == DEFAULT else "")
        sys.exit()
    m, hist, rc = simulate(a.preset, a.seed, a.steps, a.trail)
    OUT_DIR.mkdir(exist_ok=True)
    stem = OUT_DIR / f"hand_run_{a.preset}_seed{a.seed}"
    plot_regions(m, rc, a.preset, a.seed, stem.with_suffix(".png"))
    print("区画の個体数:", stem.with_suffix(".png"))
    fig, anim = make_anim(m, hist, a.preset, a.seed, a.trail, a.every)
    if a.show:
        plt.show()
    else:
        anim.save(stem.with_suffix(".gif"), writer=animation.PillowWriter(fps=15))
        print("アニメーション:", stem.with_suffix(".gif"))
