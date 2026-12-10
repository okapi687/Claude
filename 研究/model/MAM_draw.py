"""
モデルの軌跡のスナップショット（PNG）と、軌跡付きの動画（MP4）を作る関数（12/11）。
どのモデル（MAM_paper1・MAM_paper2・MAM_basic_* など）でも使える。使うのは swarm.position・swarm.S と step() だけ。

使い方（研究/ をカレントディレクトリにしたノートブックで）
    from model.MAM_paper2 import CrabSwarmPaper2, PRESETS
    from model.MAM_draw import run_history, snapshot, snapshots, trail_mp4

    swarm = CrabSwarmPaper2(P=40, alpha=0.2, seed=0, **PRESETS["best"])
    hist = run_history(swarm, 600)                       # 位置の履歴 (601, N, 2)
    snapshot(hist, swarm, step=600, tail=10)            # 1枚。出力/ に PNG を保存して表示
    snapshots(hist, swarm, steps=[100, 300, 600])       # 何枚かを横に並べる
    trail_mp4(hist, swarm, tail=15, frame_step=2)       # MP4 を 出力/ に保存

描き方（MAM_valid.ipynb の plot_snapshot_with_trail・animate_trail を見やすくしたもの）
- 個体は丸、色は直前の移動の向き（色相環。同じ色＝同じ向きに進んでいる）。動いていない個体は灰色
- 軌跡は直近 tail ステップ分を、古いほど薄く描く。トーラスの端をまたぐ所は線を切る
- 動画には step と整列度（移動の単位ベクトルの平均の長さ、論文2 の定義）を入れる

保存先の既定は 研究/出力/（.gitignore で Git に入れない）。path を渡せば好きな場所に保存できる。
MP4 には ffmpeg が要る。imageio-ffmpeg が入っていればそれを使う（`%pip install imageio-ffmpeg`）。
"""
import os

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import animation
from matplotlib.collections import LineCollection

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "出力")   # 研究/出力/

plt.rcParams["font.family"] = ["Yu Gothic", "Meiryo", "MS Gothic", "sans-serif"]
plt.rcParams["axes.unicode_minus"] = False

CMAP = plt.get_cmap("hsv")
STILL = (0.6, 0.6, 0.6, 1.0)


# ------------------------------------------------------------------ 実行
def run_history(swarm, n_steps, burn_in=0):
    """burn_in ステップ捨ててから n_steps ステップ動かし、位置の履歴 (n_steps+1, N, 2) を返す（モデルは変えない）"""
    for _ in range(burn_in):
        swarm.step()
    hist = [swarm.position.copy()]
    for _ in range(n_steps):
        swarm.step()
        hist.append(swarm.position.copy())
    return np.array(hist)


# ------------------------------------------------------------------ 共通の部品
def _wrap(d, S):
    """トーラスをまたいだ変位を補正する"""
    return (d + S / 2) % S - S / 2


def _label(swarm):
    """図のタイトルとファイル名に使う、モデルの名前とパラメータ"""
    name = type(swarm).__name__
    keys = [("P", "P"), ("alpha", "α"), ("N", "N"), ("L", "L"), ("seed", "seed")]
    vals = [(k, lab, getattr(swarm, k)) for k, lab in keys if getattr(swarm, k, None) is not None]
    title = f"{name}　" + "・".join(f"{lab}={v}" for _, lab, v in vals)
    fname = name + "".join(f"_{k[0] if k != 'seed' else 's'}{v}" for k, _, v in vals)
    return title, fname


def _path(path, swarm, suffix):
    if path is None:
        path = os.path.join(OUT, _label(swarm)[1] + suffix)
    d = os.path.dirname(path)
    if d:
        os.makedirs(d, exist_ok=True)
    return path


def _colors(hist, t, S):
    """t ステップ目の直前の移動の向きで色を付ける"""
    if t == 0:
        return np.tile(STILL, (hist.shape[1], 1))
    d = _wrap(hist[t].astype(float) - hist[t - 1], S)
    moved = np.hypot(d[:, 0], d[:, 1]) > 0
    col = CMAP((np.arctan2(d[:, 1], d[:, 0]) % (2 * np.pi)) / (2 * np.pi))
    col[~moved] = STILL
    return col


def _segments(hist, t, tail, S):
    """直近 tail ステップの軌跡の線分と、古いほど薄くする透明度。トーラスの端をまたぐ線分は除く"""
    t0 = max(0, t - tail)
    a, b = hist[t0:t].astype(float), hist[t0 + 1:t + 1].astype(float)        # (T, N, 2)
    if len(a) == 0:
        return np.zeros((0, 2, 2)), np.zeros(0)
    ok = (np.abs(b - a) <= S / 2).all(-1)
    age = np.arange(len(a))[:, None].repeat(a.shape[1], 1)                   # 0 が一番古い
    alpha = 0.15 + 0.75 * (age + 1) / len(a)
    seg = np.stack([a, b], axis=2)[ok]                                       # (M, 2, 2)
    return seg, alpha[ok]


def _setup(ax, S):
    ax.set_xlim(-0.5, S - 0.5); ax.set_ylim(-0.5, S - 0.5); ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_facecolor("#FBFBFB")
    for sp in ax.spines.values():
        sp.set_color("#BBBBBB")


def _polarization(hist, t, S):
    """整列度（論文2 の定義：移動の単位ベクトルの平均の長さ。動いた個体だけ）"""
    if t == 0:
        return np.nan
    d = _wrap(hist[t].astype(float) - hist[t - 1], S)
    n = np.hypot(d[:, 0], d[:, 1])
    m = n > 0
    return float(np.hypot(*(d[m] / n[m, None]).mean(0))) if m.any() else 0.0


def _draw(ax, hist, t, S, tail, size):
    seg, al = _segments(hist, t, tail, S)
    lc = LineCollection(seg, colors=[(0.15, 0.18, 0.27, a) for a in al], linewidths=0.9)
    ax.add_collection(lc)
    sc = ax.scatter(hist[t, :, 0], hist[t, :, 1], s=size, c=_colors(hist, t, S), edgecolors="white", linewidths=0.4, zorder=3)
    return lc, sc


# ------------------------------------------------------------------ スナップショット
def snapshot(hist, swarm, step=None, tail=10, path=None, show=True, size=26, figsize=(6, 6)):
    """step ステップ目（None なら最後）の位置と、直近 tail ステップの軌跡を1枚に描いて PNG に保存する。保存したパスを返す"""
    step = len(hist) - 1 if step is None else step
    return snapshots(hist, swarm, steps=[step], tail=tail, path=path, show=show, size=size, figsize=figsize)


def snapshots(hist, swarm, steps, tail=10, path=None, show=True, size=22, figsize=None):
    """いくつかの step のスナップショットを横に並べて PNG に保存する。保存したパスを返す"""
    S = swarm.S
    n = len(steps)
    fig, axs = plt.subplots(1, n, figsize=figsize or (4.2 * n, 4.6), squeeze=False)
    for ax, t in zip(axs[0], steps):
        _setup(ax, S)
        _draw(ax, hist, t, S, tail, size)
        ax.set_title(f"step {t}　整列度 {_polarization(hist, t, S):.2f}", fontsize=11)
    title, _ = _label(swarm)
    fig.suptitle(f"{title}\n点の色＝直前の移動の向き（灰色＝動いていない）、線＝直近 {tail} ステップの軌跡", fontsize=10)
    fig.tight_layout()
    suffix = f"_t{steps[0]}.png" if n == 1 else f"_t{'-'.join(map(str, steps))}.png"
    path = _path(path, swarm, suffix)
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    if show:
        plt.show()
    plt.close(fig)
    print("保存:", path)
    return path


# ------------------------------------------------------------------ 動画（MP4）
def _ffmpeg():
    try:
        import imageio_ffmpeg
        plt.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        if not animation.FFMpegWriter.isAvailable():
            raise RuntimeError("MP4 を作るには ffmpeg が要ります。ノートブックで `%pip install imageio-ffmpeg` を実行してください。")


def trail_mp4(hist, swarm, tail=15, frame_step=1, fps=20, path=None, size=30, dpi=120, figsize=(6, 6.4), show=False):
    """
    軌跡付きの動画を MP4 で保存する。保存したパスを返す。
    tail       : 軌跡として描く直近のステップ数
    frame_step : 何ステップごとに1コマ描くか（長いときは 2〜5 にすると速い。軌跡はコマの間も全部描く）
    fps        : 1秒あたりのコマ数
    show       : True ならノートブックに動画を埋め込んで表示する（ノートブックが重くなるので既定は False）
    """
    _ffmpeg()
    S = swarm.S
    title, _ = _label(swarm)
    fig, ax = plt.subplots(figsize=figsize)
    _setup(ax, S)
    fig.suptitle(f"{title}\n点の色＝直前の移動の向き、線＝直近 {tail} ステップの軌跡", fontsize=10)
    lc = LineCollection([], linewidths=0.9)
    ax.add_collection(lc)
    sc = ax.scatter([], [], s=size, edgecolors="white", linewidths=0.4, zorder=3)
    txt = ax.text(0.015, 0.985, "", transform=ax.transAxes, fontsize=11, va="top", zorder=4,
                  bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#BBBBBB", alpha=0.85))
    frames = list(range(0, len(hist), frame_step))

    def update(t):
        seg, al = _segments(hist, t, tail, S)
        lc.set_segments(seg); lc.set_color([(0.15, 0.18, 0.27, a) for a in al])
        sc.set_offsets(hist[t].astype(float)); sc.set_facecolor(_colors(hist, t, S))
        txt.set_text(f"step {t} / {len(hist) - 1}　整列度 {_polarization(hist, t, S):.2f}")
        return lc, sc, txt

    fig.tight_layout()
    ani = animation.FuncAnimation(fig, update, frames=frames, blit=False)
    path = _path(path, swarm, f"_tail{tail}.mp4")
    ani.save(path, writer=animation.FFMpegWriter(fps=fps, bitrate=2400), dpi=dpi)
    plt.close(fig)
    print("保存:", path)
    if show:
        from IPython.display import Video, display
        display(Video(path, embed=True, width=480))
    return path


if __name__ == "__main__":
    # 動作確認：論文2 のベストの設定で 1 枚・3 枚・MP4 を作る（研究/ で python -m model.MAM_draw）
    from model.MAM_paper2 import CrabSwarmPaper2, PRESETS
    sw = CrabSwarmPaper2(P=40, alpha=0.2, seed=0, **PRESETS["best"])
    h = run_history(sw, 300)
    snapshot(h, sw, tail=10, show=False)
    snapshots(h, sw, steps=[50, 150, 300], show=False)
    trail_mp4(h, sw, tail=15, frame_step=1, fps=20)
