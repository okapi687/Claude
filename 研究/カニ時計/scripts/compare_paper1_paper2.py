"""
compare_paper1_paper2.py — 論文1版と論文2版のカニ時計を、論文1 の図19 と同じ測り方で比べる（12/6）

容器は論文1 の図18 に合わせた 30×15・N=40。500 ステップ捨ててから 5000 ステップ × 5 シード、R_W=2。
  論文1版（model/hourglass_paper1.py）：P=10・30 × α=0.3・0.4・0.5・0.6（論文1 の図11 の値）、L=4
      × vm_source "disp"（今の一番よい版）・"theta"（式(8) の記号どおり）× wall_dir "random"（文面どおり）・"nearest"・"none"
  論文2版（model/hourglass_paper2.py）：12/6 までに一番近かった2つ（赤・L=6・neighbor、P=40・α=0.4・L=4・random）

測るもの（sweep_paper_arena.py と同じ）
  周期・鋭さ（左の区画の個体数の FFT）、片方の端に 3/4 以上いる時間、区画の平均（/N）、
  1 歩の長さ・動いた割合、最大の塊（50 ステップごとの平均）
  論文1 図19：周期 約 230、端に 3/4 以上 0.14、区画の平均 0.34 / 0.26 / 0.41

使い方（研究/カニ時計/ で）
    py -3.14 scripts/compare_paper1_paper2.py          # 計算して data/compare_paper1_paper2.json と fig/compare_paper1_paper2.png
    py -3.14 scripts/compare_paper1_paper2.py plot     # json から表と図だけ作り直す
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent                                   # 研究/カニ時計/
sys.path.insert(0, str(ROOT / "model"))
from hourglass_paper1 import CrabHourglassPaper1, region_counts, largest_cluster  # noqa: E402
from hourglass_paper2 import CrabHourglassPaper2  # noqa: E402

SEEDS = range(5)
BURN, T = 500, 5000
OUT_JSON = ROOT / "data" / "compare_paper1_paper2.json"
OUT_FIG = ROOT / "fig" / "compare_paper1_paper2.png"

SETTINGS = []
for P in (10, 30):
    for a in (0.3, 0.4, 0.5, 0.6):
        for vm in ("disp", "theta"):
            for wd in ("random", "nearest", "none"):
                SETTINGS.append(dict(model="論文1", P=P, alpha=a, vm_source=vm, wall_dir=wd))
SETTINGS += [dict(model="論文2", P=40, alpha=0.2, L=6.0, wall_dir="neighbor"),
             dict(model="論文2", P=40, alpha=0.4, L=4.0, wall_dir="random")]


def key(s):
    if s["model"] == "論文1":
        return f"論文1 P={s['P']} α={s['alpha']} {s['vm_source']} {s['wall_dir']}"
    return f"論文2 P={s['P']} α={s['alpha']} L={s['L']:g} {s['wall_dir']}"


def run(args):
    i, seed = args
    s = dict(SETTINGS[i])
    cls = CrabHourglassPaper1 if s.pop("model") == "論文1" else CrabHourglassPaper2
    m = cls(seed=seed, **s)
    rc, step_len, moved, lc = [], [], [], []
    for t in range(BURN + T):
        m.step()
        if t >= BURN:
            rc.append(region_counts(m.position, m.x0, m.x1).tolist())
            d = np.linalg.norm(m.last_displacement, axis=1)
            step_len.append(float(d.mean()))
            moved.append(float((d > 0).mean()))
            if t % 50 == 0:
                lc.append(largest_cluster(m.position))
    rc = np.asarray(rc, float)
    N = m.N
    left = rc[:, 0]
    p = np.abs(np.fft.rfft(left - left.mean())) ** 2
    f = np.fft.rfftfreq(len(left))
    j = int(np.argmax(p[1:])) + 1
    return dict(i=i, seed=seed, period=float(1 / f[j]), sharp=float(p[max(1, j - 2):j + 3].sum() / p[1:].sum()),
                end75=float(np.mean((rc[:, 0] >= 0.75 * N) | (rc[:, 2] >= 0.75 * N))),
                mean=(rc.mean(0) / N).tolist(), step_len=float(np.mean(step_len)), moved=float(np.mean(moved)),
                lc=float(np.mean(lc)), rc=rc[:1500].astype(int).tolist() if seed == 0 else None)


def table(results):
    print("論文1 図19：周期 約 230、端に 3/4 以上 0.14、区画の平均 0.34 / 0.26 / 0.41")
    print("設定 | 周期（5シード） | 鋭さ | 端に3/4以上 | 区画の平均 左/中/右 | 1歩 | 動いた | 最大の塊")
    rows = []
    for i, s in enumerate(SETTINGS):
        a = [r for r in results if r["i"] == i]
        row = dict(key=key(s), period=[r["period"] for r in a],
                   **{k: float(np.mean([r[k] for r in a])) for k in ("sharp", "end75", "step_len", "moved", "lc")},
                   mean=np.mean([r["mean"] for r in a], 0).tolist())
        rows.append(row)
        print(f"{row['key']} | {', '.join(f'{p:.0f}' for p in row['period'])} | {row['sharp']:.2f} | {row['end75']:.2f} | "
              f"{' / '.join(f'{m:.2f}' for m in row['mean'])} | {row['step_len']:.2f} | {row['moved']:.2f} | {row['lc']:.2f}")
    return rows


def plot(results):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = ["Yu Gothic", "MS Gothic", "sans-serif"]
    cols = ["#68c6f2", "#fa76ae", "#a9dc70"]
    # 図に出す設定：論文1版の P=10 の random（disp・theta × α）と none、論文2版の2つ
    show = [i for i, s in enumerate(SETTINGS)
            if (s["model"] == "論文1" and s["P"] == 10 and s["wall_dir"] in ("random", "none") and s["alpha"] in (0.3, 0.6))
            or s["model"] == "論文2"]
    fig, axes = plt.subplots(len(show), 1, figsize=(10, 1.5 * len(show)), sharex=True)
    for ax, i in zip(axes, show):
        r0 = next(r for r in results if r["i"] == i and r["seed"] == 0)
        rc = np.asarray(r0["rc"])
        t = BURN + np.arange(len(rc))
        ax.stackplot(t, rc.T, colors=cols, step="post")
        ax.set_xlim(t[0], t[-1]); ax.set_ylim(0, 40); ax.set_yticks([0, 20, 40])
        ax.set_title(f"{key(SETTINGS[i])}：周期 {r0['period']:.0f}", fontsize=9)
    axes[-1].set_xlabel("ステップ")
    fig.suptitle("容器 30×15・N=40：左（青）・中央（桃）・右（緑）の個体数（seed 0、論文1 図19 と同じ形。論文は周期 約 230）",
                 fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    fig.savefig(OUT_FIG, dpi=100)
    print(f"図：{OUT_FIG.relative_to(ROOT)}")


if __name__ == "__main__":
    if "plot" in sys.argv:
        results = json.loads(OUT_JSON.read_text(encoding="utf-8"))
    else:
        with ProcessPoolExecutor() as ex:
            results = list(ex.map(run, [(i, s) for i in range(len(SETTINGS)) for s in SEEDS]))
        OUT_JSON.parent.mkdir(exist_ok=True)
        OUT_JSON.write_text(json.dumps(results), encoding="utf-8")
    table(results)
    plot(results)
