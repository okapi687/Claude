"""
movie_body.py — 大きいカニを混ぜたカニ時計の動きを GIF にする（12/25。見るためのもので、検証ではない）

上：容器を上から見た図。四角は体が占めるマス（橙＝大きいカニ、青＝小さいカニ）。点線は3つの区画の境目
下：大・小それぞれの長さ方向の位置（体の中心の中央値）。黒い縦線が今のステップ
使い方（研究/ で）： py -3.14 体長/scripts/movie_body.py [--n-large 10] [--seed 0] [--steps 1200] [--every 2]
出力：体長/fig/movie_large<大の数>_seed<seed>.gif（作り直せるので Git には入れない）
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "model"))
from hourglass_body import FINAL, CrabHourglassBody  # noqa: E402

for f in ("Yu Gothic", "Meiryo", "MS Gothic", "IPAexGothic", "Noto Sans CJK JP"):
    if f in {x.name for x in matplotlib.font_manager.fontManager.ttflist}:
        plt.rcParams["font.family"] = f
        break
LARGE, SMALL = "#e08214", "#3b6fb6"
FPS = 20

ap = argparse.ArgumentParser()
ap.add_argument("--n-large", type=int, default=10)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--steps", type=int, default=1200)
ap.add_argument("--every", type=int, default=2, help="何ステップごとに1コマにするか")
a = ap.parse_args()
sys.stdout.reconfigure(encoding="utf-8")

m = CrabHourglassBody(n_large=a.n_large, seed=a.seed, **FINAL)
pos, cen = [m.position.copy()], [m.centers()]
for _ in range(a.steps):
    m.step()
    pos.append(m.position.copy())
    cen.append(m.centers())
pos, x = np.array(pos), np.array(cen)[:, :, 0] - m.x0
size, big = m.traits["size"], m.is_large
groups = [(~big, SMALL, f"小（1×1）{int((~big).sum())} 匹"), (big, LARGE, f"大（2×2・先に処理）{int(big.sum())} 匹")]
groups = [g for g in groups if g[0].any()]

fig, (ax, bx) = plt.subplots(2, 1, figsize=(8, 6.2), height_ratios=[2.6, 1], layout="constrained")
ax.imshow(m.wall.T, origin="lower", cmap="Greys", vmin=0, vmax=1.6)
fx, fy = np.nonzero(~m.wall)
ax.set_xlim(fx.min() - 1.5, fx.max() + 1.5)
ax.set_ylim(fy.min() - 1.5, fy.max() + 1.5)
ax.set_xticks([])
ax.set_yticks([])
third = (m.x1 - m.x0) / 3
for i in (1, 2):
    ax.axvline(m.x0 + i * third, color="0.6", lw=0.8, ls=":")
    bx.axhline(i * third, color="0.6", lw=0.8, ls=":")
ax.set_title(" ", loc="left")                       # 題はコマごとに書くので、場所だけ空ける
for who, color, label in groups:
    bx.plot(np.median(x[:, who], axis=1), color=color, lw=1.2, label=label)
bx.set_xlim(0, a.steps)
bx.set_ylim(0, m.x1 - m.x0)
bx.set_xlabel("ステップ")
bx.set_ylabel("長さ方向の位置")
fig.legend(*bx.get_legend_handles_labels(), loc="outside lower center", ncol=2, frameon=False)

# 背景は matplotlib で1回だけ描き、コマごとに変わるもの（体・題・今のステップの線）だけを Pillow で描き足す
fig.set_dpi(90)
fig.canvas.draw()
back = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())).convert("RGB")
H = back.height
font = ImageFont.truetype(matplotlib.font_manager.findfont(plt.rcParams["font.family"][0]), 15)


def px(axes, xy):
    """図の中の座標 → 画像のピクセル（左上が原点）"""
    q = axes.transData.transform(np.asarray(xy, float))
    return np.stack([q[..., 0], H - q[..., 1]], axis=-1)


frames = []
for t in range(0, a.steps + 1, a.every):
    im = back.copy()
    d = ImageDraw.Draw(im)
    lo, hi = px(ax, pos[t] - 0.44), px(ax, pos[t] + size[:, None] - 0.56)     # マスは中心 ±0.5。すき間を少し空ける
    for k in range(m.N):
        d.rectangle([lo[k, 0], hi[k, 1], hi[k, 0], lo[k, 1]], fill=LARGE if big[k] else SMALL)
    d.text((px(ax, (ax.get_xlim()[0], 0))[0], 2), f"大 {a.n_large}・小 {m.N - a.n_large} 匹（seed {a.seed}）　{t} ステップ", fill="black", font=font)
    (x0, y0), (_, y1) = px(bx, [(t, 0), (t, m.x1 - m.x0)])
    d.line([x0, y0, x0, y1], fill="black", width=1)
    frames.append(im)
palette = frames[0].quantize(128)                    # 色はどのコマも同じなので、1コマ目の色の表を使い回す
frames = [im.quantize(palette=palette, dither=Image.Dither.NONE) for im in frames]

out = ROOT / "fig" / f"movie_large{a.n_large}_seed{a.seed}.gif"
out.parent.mkdir(exist_ok=True)
frames[0].save(out, save_all=True, append_images=frames[1:], duration=1000 // FPS, loop=0)
print(f"{out.name}：{out.stat().st_size / 1e6:.1f} MB、{len(frames) / FPS:.0f} 秒")
