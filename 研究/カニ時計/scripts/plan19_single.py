"""
plan19_single.py — 砂19：1 匹（N=1・2）でも往復してしまう理由を調べる（12/7）

設定は砂12 と同じ：model/hourglass_paper1.py、vm_source="theta"、R_M=2・P=10・α=0.5・R_W=2、容器 30×15、L=4・R_Nf=2。
N=1・2 × wall_dir=random・once・nearest・none、10 シード。比べるために N=40・random も回す。
500 ステップ捨てて 512 × 23 = 11776 ステップ（23 ステップ＝7 秒、砂12 と同じ）。

測るもの
  動き方の割合（相互予期・追従・自由移動・止まる）、壁の近く（N_W、式(10a) で θ を書き換えた）にいた割合
  反転率：x 方向に動いたステップのうち、その個体の前に x 方向に動いたときと向きが逆になった割合
          （ランダムウォークなら 0.5 くらい、まっすぐ往復なら 0 に近い）
  砂12 と同じ：FFT の上位 10 個の周期（秒）、往復の周期（ステップ）、集団の位置が端に続けていた時間、中央の区画にいた割合

使い方（研究/カニ時計/ で）
    py -3.14 scripts/plan19_single.py          # 計算して data/plan19_single.json と fig/plan19_single.png
    py -3.14 scripts/plan19_single.py plot     # json から表と図だけ作り直す
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent                                   # 研究/カニ時計/
sys.path.insert(0, str(ROOT / "model"))
sys.path.insert(0, str(HERE))
from hourglass_paper1 import CrabHourglassPaper1, region_counts, swarm_position  # noqa: E402
from plan10_theta_random import end_states, crossings_and_dwell  # noqa: E402
from plan12_group_size import region_runs  # noqa: E402

COND = dict(P=10, alpha=0.5, R_M=2, R_W=2.0, vm_source="theta")
CASES = [(N, wd) for N in (1, 2) for wd in ("random", "once", "nearest", "none")] + [(40, "random")]
SEEDS = range(10)
BURN, K, NSAMP, SEC = 500, 23, 512, 7.0
OUT_JSON = ROOT / "data" / "plan19_single.json"
OUT_FIG = ROOT / "fig" / "plan19_single.png"


def run(args):
    N, wd, seed = args
    m = CrabHourglassPaper1(N=N, seed=seed, wall_dir=wd, **COND)
    T = K * NSAMP
    length = m.x1 - m.x0
    rc, gp = [], []
    counts = np.zeros(4)
    near = 0.0
    last_sx = np.zeros(N, int)
    flips = same = 0
    for t in range(BURN + T):
        m.step()
        if t < BURN:
            continue
        counts += np.asarray(m.last_rule_counts, float)
        near += float(m.near_wall.mean())
        sx = np.sign(m.last_displacement[:, 0])
        ok = (sx != 0) & (last_sx != 0)
        flips += int((sx[ok] != last_sx[ok]).sum()); same += int((sx[ok] == last_sx[ok]).sum())
        last_sx = np.where(sx != 0, sx, last_sx)
        rc.append(region_counts(m.position, m.x0, m.x1))
        if (t - BURN) % K == 0:
            gp.append(swarm_position(m.position, m.x0))
    rc, gp = np.asarray(rc), np.asarray(gp)
    p = np.abs(np.fft.rfft(gp - gp.mean())) ** 2
    order = np.argsort(p[1:])[::-1][:10] + 1
    reg = np.digitize(gp, length * np.array([1 / 3, 2 / 3]))
    ends, _ = region_runs(reg, SEC)
    k = 7
    blk = rc[:len(rc) // k * k].reshape(-1, k, 3).mean(1)
    n_sm, _ = crossings_and_dwell(end_states(blk[:, 0], blk[:, 2], N), dt=k)
    return dict(N=N, wall_dir=wd, seed=seed, rule=(counts / counts.sum()).tolist(), near=near / T,
                flip=flips / max(1, flips + same), top=(NSAMP * SEC / order).tolist(),
                period_sm=(2 * T / n_sm if n_sm else np.inf), ends=ends, center=float(np.mean(reg == 1)),
                gp=gp.tolist() if seed == 0 else None)


def table(results):
    print("N wall_dir | 相互予期/追従/自由移動/止まる | 壁の近く | 反転率 | 往復の周期（中央値） | "
          "FFT 1 位（秒、10 シード） | 1 位が 100 秒以内 | 端に続けた時間 中央値 | 中央にいた割合")
    for N, wd in CASES:
        a = [r for r in results if r["N"] == N and r["wall_dir"] == wd]
        ends = np.concatenate([r["ends"] for r in a]) if any(r["ends"] for r in a) else np.array([np.nan])
        first = [r["top"][0] for r in a]
        print(f"{N:2d} {wd:7s} | {' / '.join(f'{x:.2f}' for x in np.mean([r['rule'] for r in a], 0))} | "
              f"{np.mean([r['near'] for r in a]):.2f} | {np.mean([r['flip'] for r in a]):.2f} | "
              f"{np.median([r['period_sm'] for r in a]):.0f} | {', '.join(f'{x:.0f}' for x in first)} | "
              f"{np.mean(np.array(first) <= 100):.1f} | {np.nanmedian(ends):.0f} | {np.mean([r['center'] for r in a]):.2f}")


def plot(results):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = ["Yu Gothic", "MS Gothic", "sans-serif"]
    fig, axes = plt.subplots(len(CASES), 1, figsize=(11, 1.25 * len(CASES)), sharex=True)
    tsec = np.arange(NSAMP) * SEC
    for ax, (N, wd) in zip(axes, CASES):
        r0 = next(r for r in results if r["N"] == N and r["wall_dir"] == wd and r["seed"] == 0)
        ax.plot(tsec, r0["gp"], color="k", lw=0.6)
        ax.set_ylim(0, 30); ax.set_yticks([0, 15, 30]); ax.set_xlim(0, tsec[-1])
        ax.set_ylabel(f"N={N}\n{wd}", fontsize=8)
    axes[-1].set_xlabel("時間（秒、23 ステップ＝7 秒）")
    fig.suptitle("砂19：集団の位置（容器の左端から、サイト。seed 0）。論文1版・θ・R_M=2・P=10・α=0.5、容器 30×15", fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(OUT_FIG, dpi=100)
    print(f"図：{OUT_FIG.relative_to(ROOT)}")


if __name__ == "__main__":
    if "plot" in sys.argv:
        results = json.loads(OUT_JSON.read_text(encoding="utf-8"))
    else:
        jobs = [(N, wd, s) for N, wd in sorted(CASES, reverse=True) for s in SEEDS]
        with ProcessPoolExecutor() as ex:
            results = list(ex.map(run, jobs))
        OUT_JSON.write_text(json.dumps(results), encoding="utf-8")
    table(results)
    plot(results)
