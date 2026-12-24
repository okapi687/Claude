"""
plan20_nearest_size.py — 砂20：論文1版・θ・nearest で、群れの大きさ（N）による違いを見る（12/7）

砂12 と同じ（N=1・2・4・8・16・40 × 10 シード、500 ステップ捨てて 512 × 23 = 11776 ステップ、23 ステップ＝7 秒）で、
wall_dir だけ "nearest"（式(10a) で b と b+π のうち今の θ に近いほう）にする。
nearest の往復は約 50 ステップ（≒15 秒）で、7 秒ごとの記録で見分けられる一番短い周期（14 秒）に近いので、
1 ステップごとの集団の位置の FFT の上位 10 個の周期（ステップ）も測る。
止まっている時間：動いた個体の割合が 0.2 未満のステップの割合。

使い方（研究/カニ時計/ で）
    py -3.14 scripts/plan20_nearest_size.py          # 計算して data/plan20_nearest_size.json と fig/plan20_nearest_size.png
    py -3.14 scripts/plan20_nearest_size.py plot     # json から表と図だけ作り直す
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
from plan12_group_size import density, region_runs, NS, SEEDS, BURN, K, NSAMP, SEC  # noqa: E402

COND = dict(P=10, alpha=0.5, R_M=2, R_W=2.0, vm_source="theta", wall_dir="nearest")
OUT_JSON = ROOT / "data" / "plan20_nearest_size.json"
OUT_FIG = ROOT / "fig" / "plan20_nearest_size.png"
PLAN12_JSON = ROOT / "data" / "plan12_group_size.json"


def top10(x, unit):
    p = np.abs(np.fft.rfft(x - x.mean())) ** 2
    order = np.argsort(p[1:])[::-1][:10] + 1
    return (len(x) * unit / order).tolist()


def run(args):
    N, seed = args
    m = CrabHourglassPaper1(N=N, seed=seed, **COND)
    T = K * NSAMP
    length = m.x1 - m.x0
    rc, gp1, moved = [], [], []
    gp, dens = [], []
    for t in range(BURN + T):
        m.step()
        if t < BURN:
            continue
        rc.append(region_counts(m.position, m.x0, m.x1))
        gp1.append(swarm_position(m.position, m.x0))
        moved.append(float((np.abs(m.last_displacement).sum(1) > 0).mean()))
        if (t - BURN) % K == 0:
            gp.append(gp1[-1]); dens.append(density(m.position))
    rc, gp1, gp, dens, moved = map(np.asarray, (rc, gp1, gp, dens, moved))
    reg = np.digitize(gp, length * np.array([1 / 3, 2 / 3]))
    ends, center = region_runs(reg, SEC)
    k = 7
    blk = rc[:len(rc) // k * k].reshape(-1, k, 3).mean(1)
    n_sm, _ = crossings_and_dwell(end_states(blk[:, 0], blk[:, 2], N), dt=k)
    return dict(N=N, seed=seed, top=top10(gp, SEC), top_step=top10(gp1, 1.0),
                period_sm=(2 * T / n_sm if n_sm else np.inf), ends=ends, center=center,
                dens_reg=[float(dens[reg == r].mean()) if (reg == r).any() else np.nan for r in range(3)],
                moved=float(moved.mean()), stopped=float(np.mean(moved < 0.2)),
                gp=gp.tolist() if seed == 0 else None)


def table(results, ref):
    print("N | 1 ステップごとの FFT の 1 位（ステップ、10 シード） | 往復の周期（ステップ、中央値） | 23 ステップごとの FFT の 1 位が 100 秒以内 | "
          "動いた割合 | 止まっている割合 | 端に続けた時間 中央値 | 密度 左/中/右 || random（砂12）：往復の周期・1 位が 100 秒以内")
    for N in NS:
        a = [r for r in results if r["N"] == N]
        b = [r for r in ref if r["N"] == N]
        ends = np.concatenate([r["ends"] for r in a]) if any(r["ends"] for r in a) else np.array([np.nan])
        print(f"{N:2d} | {', '.join(f'{r['top_step'][0]:.0f}' for r in a)} | {np.median([r['period_sm'] for r in a]):.0f} | "
              f"{np.mean([r['top'][0] <= 100 for r in a]):.1f} | {np.mean([r['moved'] for r in a]):.2f} | "
              f"{np.mean([r['stopped'] for r in a]):.2f} | {np.nanmedian(ends):.0f} | "
              f"{' / '.join(f'{x:.1f}' for x in np.nanmean([r['dens_reg'] for r in a], 0))} || "
              f"{np.median([r['period_sm'] for r in b]):.0f}・{np.mean([r['top'][0] <= 100 for r in b]):.1f}")


def plot(results, ref):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = ["Yu Gothic", "MS Gothic", "sans-serif"]
    fig = plt.figure(figsize=(12, 10))
    gs = fig.add_gridspec(len(NS) + 1, 2, height_ratios=[1] * len(NS) + [2.6])
    tsec = np.arange(NSAMP) * SEC
    for i, N in enumerate(NS):
        ax = fig.add_subplot(gs[i, :])
        r0 = next(r for r in results if r["N"] == N and r["seed"] == 0)
        ax.plot(tsec, r0["gp"], color="k", lw=0.6)
        ax.set_ylim(0, 30); ax.set_xlim(0, tsec[-1]); ax.set_yticks([0, 15, 30]); ax.set_ylabel(f"N={N}", fontsize=9)
        if i == 0:
            ax.set_title("集団の位置（容器の左端から、サイト。seed 0、23 ステップ＝7 秒ごと）", fontsize=9)
        if i < len(NS) - 1:
            ax.set_xticklabels([])
        else:
            ax.set_xlabel("時間（秒）")
    for j, (res, name) in enumerate(((results, "nearest"), (ref, "random（砂12）"))):
        ax = fig.add_subplot(gs[len(NS), j])
        key = "top_step" if name == "nearest" else "top"
        for N in NS:
            for r in [x for x in res if x["N"] == N]:
                xs = N * np.exp(np.random.default_rng(r["seed"]).uniform(-0.12, 0.12))
                ax.scatter([xs] * 9, r[key][1:], s=5, color="0.6")
                ax.scatter([xs], r[key][0], s=14, color="C3")
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xticks(NS); ax.set_xticklabels(NS); ax.set_xlabel("N")
        if name == "nearest":
            ax.set_ylabel("周期（ステップ）"); ax.set_title("nearest：1 ステップごとの FFT の上位 10 個（赤＝1 位）", fontsize=9)
        else:
            ax.axhline(100, color="C0", lw=0.8, ls="--")
            ax.set_ylabel("周期（秒）"); ax.set_title("random（砂12）：23 ステップごとの FFT の上位 10 個（破線＝100 秒）", fontsize=9)
    fig.suptitle("砂20：論文1版・θ・nearest・R_M=2・P=10・α=0.5、容器 30×15", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(OUT_FIG, dpi=100)
    print(f"図：{OUT_FIG.relative_to(ROOT)}")


if __name__ == "__main__":
    if "plot" in sys.argv:
        results = json.loads(OUT_JSON.read_text(encoding="utf-8"))
    else:
        with ProcessPoolExecutor() as ex:
            results = list(ex.map(run, [(N, s) for N in sorted(NS, reverse=True) for s in SEEDS]))
        OUT_JSON.write_text(json.dumps(results), encoding="utf-8")
    ref = json.loads(PLAN12_JSON.read_text(encoding="utf-8"))
    table(results, ref)
    plot(results, ref)
