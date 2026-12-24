"""
compare_paper1_fig.py — 論文1 の図18（モデルのスナップショット）・図19（区画の個体数）と同じ形の図を、今の設定で作る（12/6）

論文1 の図から読み取った値（PDF に埋め込まれた画像を取り出して、画素から測った。02_論文1の図と論文1版.md 1 節）
  - 図18：容器は両端が丸い形で、長さ 約30・幅 約15 サイト（段差 1 サイト＝約 4 画素）
  - 図19：N=40、t=15000〜20000。左・中央・右の個体数の積み上げ。周期 約 220〜240 ステップ

比べる設定（どれも論文2 の赤 P=40, α=0.2、R_W=2、初期配置 random）
  - "今の設定"      ：容器 90×15、N=60、wall_dir="neighbor"（12/5）
  - "論文の容器"    ：容器 30×15、N=40、wall_dir="neighbor"
  - "論文の容器・weighted / random"：同じ容器で、選び方を変えたもの（比べる用）

使い方（研究/カニ時計/ で）
    py -3.14 scripts/compare_paper1_fig.py
出力：fig/paper1_fig19_<名前>.png（区画の個体数）、fig/paper1_fig18_<名前>.png（スナップショット）、data/compare_paper1_fig.json
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent                                   # 研究/カニ時計/
sys.path.insert(0, str(ROOT / "model"))
from hourglass_paper2 import CrabHourglassPaper2, region_counts  # noqa: E402

COND = dict(P=40, alpha=0.2)
SETTINGS = {
    "now":              dict(label="今の設定（90×15, N=60, neighbor）", arena_len=90, N=60, wall_dir="neighbor"),
    "paper":            dict(label="論文の容器（30×15, N=40, neighbor）", arena_len=30, N=40, wall_dir="neighbor"),
    "paper_weighted":   dict(label="論文の容器（30×15, N=40, weighted）", arena_len=30, N=40, wall_dir="weighted"),
    "paper_random":     dict(label="論文の容器（30×15, N=40, random）", arena_len=30, N=40, wall_dir="random"),
}
SEEDS = range(5)
BURN, T = 500, 5000


def run(args):
    name, seed = args
    s = SETTINGS[name]
    m = CrabHourglassPaper2(N=s["N"], arena_len=s["arena_len"], arena_w=15, wall_dir=s["wall_dir"], seed=seed, **COND)
    rc, snaps = [], []
    for t in range(BURN + T):
        m.step()
        if t >= BURN:
            rc.append(region_counts(m.position, m.x0, m.x1).tolist())
        if seed == 0 and t >= BURN and (t - BURN) % 40 < 6 and (t - BURN) < 40 * 9:
            snaps.append(m.position.tolist())                 # 40 ステップごとに 6 ステップ分（軌跡を描く）
    wall = m.wall.tolist() if seed == 0 else None
    return dict(name=name, seed=seed, rc=rc, snaps=snaps, wall=wall)


def analyze(rc, N):
    rc = np.asarray(rc, float)
    left = rc[:, 0] - rc[:, 0].mean()
    p = np.abs(np.fft.rfft(left)) ** 2
    f = np.fft.rfftfreq(len(left))
    i = int(np.argmax(p[1:])) + 1
    sharp = float(p[max(1, i - 2):i + 3].sum() / p[1:].sum())
    end_full = float(np.mean((rc[:, 0] >= 0.75 * N) | (rc[:, 2] >= 0.75 * N)))
    return dict(period=float(1 / f[i]), sharp=sharp, mean=(rc.mean(0) / N).tolist(), end75=end_full)


def plot(results):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = ["Yu Gothic", "MS Gothic", "sans-serif"]
    cols = ["#68c6f2", "#fa76ae", "#a9dc70"]                   # 論文1 図19 と同じ色（左・中央・右）
    for name, s in SETTINGS.items():
        r0 = next(r for r in results if r["name"] == name and r["seed"] == 0)
        rc = np.asarray(r0["rc"])[:1000]
        t = BURN + np.arange(len(rc))
        fig, ax = plt.subplots(figsize=(8, 3))
        ax.stackplot(t, rc.T, colors=cols, labels=["左", "中央", "右"], step="post")
        ax.set_xlim(t[0], t[-1]); ax.set_ylim(0, s["N"]); ax.set_xlabel("ステップ"); ax.set_ylabel("個体数")
        ax.set_title(f"{s['label']}：区画の個体数（seed 0、論文1 図19 と同じ形）", fontsize=10)
        ax.legend(loc="upper right", fontsize=8, ncol=3)
        fig.tight_layout(); fig.savefig(ROOT / "fig" / f"paper1_fig19_{name}.png", dpi=110); plt.close(fig)

        wall = np.asarray(r0["wall"]); snaps = np.asarray(r0["snaps"])
        xs = np.flatnonzero(~wall.all(1)); ys = np.flatnonzero(~wall.all(0))
        fig, axes = plt.subplots(3, 3, figsize=(9, 9 * (len(ys) + 4) / (len(xs) + 4) * 0.9 + 0.6))
        for k, ax in enumerate(axes.ravel()):
            seg = snaps[6 * k:6 * k + 6]
            ax.imshow(wall.T, cmap="gray_r", origin="lower", vmin=0, vmax=1.3)
            for j in range(seg.shape[1]):
                ax.plot(seg[:, j, 0], seg[:, j, 1], "k-", lw=0.6)
            ax.plot(seg[-1, :, 0], seg[-1, :, 1], "k.", ms=3)
            ax.set_xlim(xs[0] - 2, xs[-1] + 2); ax.set_ylim(ys[0] - 2, ys[-1] + 2)
            ax.set_xticks([]); ax.set_yticks([]); ax.set_title(f"t={BURN + 40 * k}〜{BURN + 40 * k + 5}", fontsize=8)
        fig.suptitle(f"{s['label']}：6 ステップの軌跡（論文1 図18 と同じ形）", fontsize=10)
        fig.tight_layout(); fig.savefig(ROOT / "fig" / f"paper1_fig18_{name}.png", dpi=90); plt.close(fig)


if __name__ == "__main__":
    with ProcessPoolExecutor() as ex:
        results = list(ex.map(run, [(n, s) for n in SETTINGS for s in SEEDS]))
    summary = {}
    print("設定 | 周期（5シード） | 鋭さ | 区画の平均（/N）左・中央・右 | 片方の端に 3/4 以上いる時間の割合")
    for name, s in SETTINGS.items():
        a = [analyze(r["rc"], s["N"]) for r in results if r["name"] == name]
        summary[name] = a
        print(f"{name:15s} | {', '.join(f'{v['period']:.0f}' for v in a)} | {np.mean([v['sharp'] for v in a]):.2f} | "
              f"{' / '.join(f'{x:.2f}' for x in np.mean([v['mean'] for v in a], 0))} | {np.mean([v['end75'] for v in a]):.2f}")
    (ROOT / "data").mkdir(exist_ok=True)
    (ROOT / "data" / "compare_paper1_fig.json").write_text(json.dumps(summary), encoding="utf-8")
    plot(results)
