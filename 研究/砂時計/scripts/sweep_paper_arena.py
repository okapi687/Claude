"""
sweep_paper_arena.py — 論文1 の図18 の容器（30×15、N=40）で、端での留まり方が条件でどう変わるかを見る（12/6）

変えるもの（どれも論文に出てくる値）
  - 条件：論文2 の図3 の 青（P=10, α=0.1）・赤（P=40, α=0.2）・緑（P=40, α=0.5）と、その間の P=40・α=0.3, 0.4
    （論文1 の図11 などで使っている α。赤と緑の間の動きを見るため）
  - L：6（論文2）・4（論文1 のモデルの既定）
  - wall_dir：neighbor（12/5）・random（式(10a) の文面どおり）

測るもの（500 ステップ捨ててから 5000 ステップ × 5 シード）
  - 周期・鋭さ：左の区画の個体数の FFT
  - 端に 3/4 以上：片方の端の区画に 30 体以上いる時間の割合（論文1 図19 は 0.14）
  - 区画の平均（/N）（論文1 図19 は 0.34 / 0.26 / 0.41）
  - 山の高さのばらつき：左の個体数を周期ごとに区切った最大値の変動係数（論文1 図19 は 0.27。下の PAPER）
  - 速さ：1 ステップの移動の長さの平均（サイト）、動いた個体の割合

使い方（研究/砂時計/ で）
    py -3.14 scripts/sweep_paper_arena.py           # 計算して data/sweep_paper_arena.json と fig/sweep_paper_arena.png
    py -3.14 scripts/sweep_paper_arena.py plot      # json から表と図だけ作り直す
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent                                   # 研究/砂時計/
sys.path.insert(0, str(ROOT))
from hourglass_B import CrabHourglassB, region_counts  # noqa: E402
from crab_best import CONDITIONS  # noqa: E402

CONDS = ["青", "赤", "α0.3", "α0.4", "緑"]
CONDITIONS = dict(CONDITIONS, **{"α0.3": dict(P=40, alpha=0.3), "α0.4": dict(P=40, alpha=0.4)})
LS = [6.0, 4.0]
WALL_DIRS = ["neighbor", "random"]
SEEDS = range(5)
BURN, T = 500, 5000
OUT_JSON = ROOT / "data" / "sweep_paper_arena.json"
OUT_FIG = ROOT / "fig" / "sweep_paper_arena.png"
PAPER = dict(period=230, end75=0.14, mean=[0.34, 0.26, 0.41], peak_cv=None)


def run(args):
    cond, L, wd, seed = args
    m = CrabHourglassB(seed=seed, L=L, wall_dir=wd, **CONDITIONS[cond])   # 容器 30×15、N=40（既定）
    rc, step_len, moved = [], [], []
    for t in range(BURN + T):
        m.step()
        if t >= BURN:
            rc.append(region_counts(m.position, m.x0, m.x1).tolist())
            d = np.linalg.norm(m.last_displacement, axis=1)
            step_len.append(float(d.mean()))
            moved.append(float((d > 0).mean()))
    return dict(cond=cond, L=L, wall_dir=wd, seed=seed, rc=rc,
                step_len=float(np.mean(step_len)), moved=float(np.mean(moved)))


def peak_cv(left, period):
    """左の個体数を周期ごとに区切り、区間ごとの最大値の変動係数（山の高さのばらつき）"""
    w = max(2, int(round(period)))
    peaks = [left[i:i + w].max() for i in range(0, len(left) - w + 1, w)]
    peaks = np.asarray(peaks, float)
    return float(peaks.std() / peaks.mean()) if peaks.mean() > 0 else np.nan


def analyze(r, N=40):
    rc = np.asarray(r["rc"], float)
    left = rc[:, 0]
    p = np.abs(np.fft.rfft(left - left.mean())) ** 2
    f = np.fft.rfftfreq(len(left))
    i = int(np.argmax(p[1:])) + 1
    period = float(1 / f[i])
    return dict(period=period, sharp=float(p[max(1, i - 2):i + 3].sum() / p[1:].sum()),
                end75=float(np.mean((rc[:, 0] >= 0.75 * N) | (rc[:, 2] >= 0.75 * N))),
                mean=(rc.mean(0) / N).tolist(), peak_cv=peak_cv(left, period),
                step_len=r["step_len"], moved=r["moved"])


def paper_peak_cv():
    """論文1 図19 の山の高さのばらつき（extract_paper1_figs.py で取り出した画像から）"""
    sys.path.insert(0, str(HERE))
    from PIL import Image
    path = ROOT / "fig" / "paper1_original_fig19.png"
    if not path.exists():
        return None
    a = np.asarray(Image.open(path).convert("RGB")).astype(int)
    x0, x1, y0, y40 = 43, 722, 452, 17
    blue = (abs(a[..., 0] - 0x68) < 30) & (abs(a[..., 1] - 0xc6) < 30) & (abs(a[..., 2] - 0xf2) < 30)
    b = blue[y40:y0 + 1, x0:x1].sum(0) / (y0 - y40) * 40
    per_px = 230 / (5000 / (x1 - x0))                # 周期 230 ステップを画素にしたもの
    return peak_cv(b, per_px)


def table(results):
    PAPER["peak_cv"] = paper_peak_cv()
    print(f"論文1 図19：周期 {PAPER['period']}、端に 3/4 以上 {PAPER['end75']:.2f}、区画の平均 "
          f"{' / '.join(map(str, PAPER['mean']))}、山の高さのばらつき {PAPER['peak_cv']:.2f}")
    print("条件 L  wall_dir | 周期（5シード） | 鋭さ | 端に3/4以上 | 区画の平均 左/中/右 | 山のばらつき | 1歩の長さ | 動いた割合")
    rows = []
    for c in CONDS:
        for L in LS:
            for wd in WALL_DIRS:
                a = [x["a"] for x in results if x["cond"] == c and x["L"] == L and x["wall_dir"] == wd]
                row = dict(cond=c, L=L, wall_dir=wd, period=[v["period"] for v in a],
                           **{k: float(np.nanmean([v[k] for v in a])) for k in ("sharp", "end75", "peak_cv", "step_len", "moved")},
                           mean=np.mean([v["mean"] for v in a], 0).tolist())
                rows.append(row)
                print(f"{c} {L:g} {wd:8s} | {', '.join(f'{p:.0f}' for p in row['period'])} | {row['sharp']:.2f} | "
                      f"{row['end75']:.2f} | {' / '.join(f'{m:.2f}' for m in row['mean'])} | {row['peak_cv']:.2f} | "
                      f"{row['step_len']:.2f} | {row['moved']:.2f}")
    return rows


def plot(results):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = ["Yu Gothic", "MS Gothic", "sans-serif"]
    cols = ["#68c6f2", "#fa76ae", "#a9dc70"]
    combos = [(c, L) for c in CONDS for L in LS]
    fig, axes = plt.subplots(len(combos), len(WALL_DIRS), figsize=(13, 1.7 * len(combos)), sharex=True)
    for i, (c, L) in enumerate(combos):
        for j, wd in enumerate(WALL_DIRS):
            r0 = next(x for x in results if x["cond"] == c and x["L"] == L and x["wall_dir"] == wd and x["seed"] == 0)
            rc = np.asarray(r0["rc"])[:1500]
            t = BURN + np.arange(len(rc))
            ax = axes[i, j]
            ax.stackplot(t, rc.T, colors=cols, step="post")
            ax.set_xlim(t[0], t[-1]); ax.set_ylim(0, 40); ax.set_yticks([0, 20, 40])
            ax.set_title(f"{c}（P={CONDITIONS[c]['P']}, α={CONDITIONS[c]['alpha']}）・L={L:g}・{wd}：周期 {r0['a']['period']:.0f}",
                         fontsize=9)
    axes[-1, 0].set_xlabel("ステップ"); axes[-1, 1].set_xlabel("ステップ")
    fig.suptitle("容器 30×15・N=40：左（青）・中央（桃）・右（緑）の個体数（seed 0、論文1 図19 と同じ形。論文は周期 約 230）",
                 fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    fig.savefig(OUT_FIG, dpi=100)
    print(f"図：{OUT_FIG.relative_to(ROOT)}")


if __name__ == "__main__":
    if "plot" in sys.argv:
        results = json.loads(OUT_JSON.read_text(encoding="utf-8"))
    else:
        jobs = [(c, L, wd, s) for c in CONDS for L in LS for wd in WALL_DIRS for s in SEEDS]
        with ProcessPoolExecutor() as ex:
            results = list(ex.map(run, jobs))
        for x in results:
            x["a"] = analyze(x)
            x["rc"] = x["rc"][:1500]                 # json を小さくするため、図に使う分だけ残す
        OUT_JSON.parent.mkdir(exist_ok=True)
        OUT_JSON.write_text(json.dumps(results), encoding="utf-8")
    table(results)
    plot(results)
