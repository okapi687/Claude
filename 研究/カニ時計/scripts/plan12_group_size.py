"""
plan12_group_size.py — 砂12：群れの大きさ（N）による違いを、論文3 と同じ測り方で見る（12/7）

設定は砂18 で決めたもの：model/hourglass_paper1.py、vm_source="theta"、wall_dir="random"、R_M=2・P=10・α=0.5・R_W=2、
容器 30×15、L=4・R_Nf=2。N=1・2・4・8・16・40（論文3 と同じ）× 10 シード。500 ステップ捨てて 512 × 23 = 11776 ステップ。

時間の換算：論文3 は 7 秒ごとに 512 回記録している。ステップと秒の対応は論文にないので、N=40 の往復の周期（約 266 ステップ）が
論文3 の N=40 の一番強い周期（約 80 秒）になるように、23 ステップ＝7 秒とする（N による違いだけを比べるため）。

測るもの（論文3 と同じ）
  集団の位置：長さ方向の位置の中央値（容器の左端から、サイト）。23 ステップごとに取った 512 個
  Fig.3・4：集団の位置の FFT（平均を引く）の強さの上位 10 個の周期（秒）。1 位の周期と、1 位の山（前後 1 個を含む）の強さの割合
  Fig.6：集団の位置が端・中央の区画（長さ方向に3等分）に続けていた時間（秒、23 ステップごとの値で数える）
  Fig.5：密度＝ユークリッド距離 2.5 サイト（≒ 50 mm）以内にいるほかの個体の数の平均。集団の位置の区画ごとに平均
  ほかに、砂10 と同じ往復の周期（片方の端に半分以上で数える、7 ステップごとに平均、ステップ）

使い方（研究/カニ時計/ で）
    py -3.14 scripts/plan12_group_size.py          # 計算して data/plan12_group_size.json と fig/plan12_group_size.png
    py -3.14 scripts/plan12_group_size.py plot     # json から表と図だけ作り直す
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

COND = dict(P=10, alpha=0.5, R_M=2, R_W=2.0, vm_source="theta", wall_dir="random")
NS = [1, 2, 4, 8, 16, 40]
SEEDS = range(10)
BURN, K, NSAMP = 500, 23, 512
SEC = 7.0                                            # 23 ステップ＝7 秒
R_DENS = 2.5
OUT_JSON = ROOT / "data" / "plan12_group_size.json"
OUT_FIG = ROOT / "fig" / "plan12_group_size.png"


def density(pos):
    """距離 R_DENS 以内にいるほかの個体の数の、全個体での平均"""
    if len(pos) < 2:
        return 0.0
    d = np.hypot(*(pos[:, None, :] - pos[None, :, :]).transpose(2, 0, 1))
    return float(((d <= R_DENS).sum(1) - 1).mean())


def region_runs(reg, dt):
    """区画の番号の列から、区画ごとに続けていた時間のリスト（端＝0・2、中央＝1）"""
    ends, center = [], []
    start = 0
    for t in range(1, len(reg) + 1):
        if t == len(reg) or reg[t] != reg[start]:
            if 0 < start and t < len(reg):          # 最初と最後の途中で切れた分は数えない
                (center if reg[start] == 1 else ends).append((t - start) * dt)
            start = t
    return ends, center


def run(args):
    N, seed = args
    m = CrabHourglassPaper1(N=N, seed=seed, **COND)
    T = K * NSAMP
    length = m.x1 - m.x0
    rc, gp, dens = [], [], []
    for t in range(BURN + T):
        m.step()
        if t >= BURN:
            rc.append(region_counts(m.position, m.x0, m.x1))
            if (t - BURN) % K == 0:
                gp.append(swarm_position(m.position, m.x0))
                dens.append(density(m.position))
    rc, gp, dens = np.asarray(rc), np.asarray(gp), np.asarray(dens)
    # Fig.3・4：FFT の上位 10 個の周期
    p = np.abs(np.fft.rfft(gp - gp.mean())) ** 2
    j = np.arange(len(p))
    order = np.argsort(p[1:])[::-1][:10] + 1
    top_periods = (NSAMP * SEC / j[order]).tolist()
    j1 = order[0]
    peak_share = float(p[max(1, j1 - 1):j1 + 2].sum() / p[1:].sum())
    # Fig.6：区画に続けていた時間
    reg = np.digitize(gp, length * np.array([1 / 3, 2 / 3]))
    ends, center = region_runs(reg, SEC)
    # Fig.5：集団の位置の区画ごとの密度
    dens_reg = [float(dens[reg == r].mean()) if (reg == r).any() else np.nan for r in range(3)]
    # 砂10 と同じ往復の周期（7 ステップごとに平均）
    k = 7
    blk = rc[:len(rc) // k * k].reshape(-1, k, 3).mean(1)
    n_sm, _ = crossings_and_dwell(end_states(blk[:, 0], blk[:, 2], N), dt=k)
    return dict(N=N, seed=seed, top=top_periods, peak_share=peak_share, ends=ends, center=center,
                dens_reg=dens_reg, period_sm=(2 * T / n_sm if n_sm else np.inf),
                gp=gp.tolist() if seed == 0 else None, gp_dens=dens.tolist() if N == 40 else None,
                gp_all=gp.tolist() if N == 40 else None)


def table(results):
    print("論文3：N=1・2・4 は上位 10 個の周期がばらばら（1 位 50〜3584 秒）、N=8・16・40 は 1 位が 100 秒以内（約 65〜94 秒）")
    print("      端に続けた時間は 14〜35 秒が多い、中央はほとんど 7 秒未満、N=40 の密度は端 8〜10・中央 約 5")
    print("N | 1 位の周期（秒、10 シード） | 1 位が 100 秒以内 | 上位10個の中央値 | 1 位の山の割合 | 往復の周期（ステップ） | "
          "端に続けた時間 中央値・14〜35 秒の割合 | 中央 7 秒（1 回）だけの割合 | 密度 左/中/右")
    for N in NS:
        a = [r for r in results if r["N"] == N]
        first = [r["top"][0] for r in a]
        ends = np.concatenate([r["ends"] for r in a]) if any(r["ends"] for r in a) else np.array([])
        cen = np.concatenate([r["center"] for r in a]) if any(r["center"] for r in a) else np.array([])
        per = [r["period_sm"] for r in a]
        print(f"{N:2d} | {', '.join(f'{x:.0f}' for x in first)} | {np.mean(np.array(first) <= 100):.1f} | "
              f"{np.median([np.median(r['top']) for r in a]):.0f} | {np.mean([r['peak_share'] for r in a]):.2f} | "
              f"{np.median(per):.0f} | "
              f"{(np.median(ends) if ends.size else np.nan):.0f}・{(np.mean((ends >= 14) & (ends <= 35)) if ends.size else np.nan):.2f} | "
              f"{(np.mean(cen <= SEC) if cen.size else np.nan):.2f} | "
              f"{' / '.join(f'{x:.1f}' for x in np.nanmean([r['dens_reg'] for r in a], 0))}")


def plot(results):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = ["Yu Gothic", "MS Gothic", "sans-serif"]
    fig = plt.figure(figsize=(12, 11))
    gs = fig.add_gridspec(len(NS) + 3, 3, height_ratios=[1] * len(NS) + [0.3, 2.4, 0.0001])
    tsec = np.arange(NSAMP) * SEC
    for i, N in enumerate(NS):
        ax = fig.add_subplot(gs[i, :])
        r0 = next(r for r in results if r["N"] == N and r["seed"] == 0)
        ax.plot(tsec, r0["gp"], color="k", lw=0.6)
        ax.set_ylim(0, 30); ax.set_xlim(0, tsec[-1]); ax.set_yticks([0, 15, 30])
        ax.set_ylabel(f"N={N}", fontsize=9)
        if i < len(NS) - 1:
            ax.set_xticklabels([])
    ax.set_xlabel("時間（秒、23 ステップ＝7 秒）")
    fig.text(0.01, 0.99, "集団の位置（容器の左端から、サイト。seed 0）", va="top", fontsize=9)
    # Fig.4 のように：N ごとの上位 10 個の周期
    ax = fig.add_subplot(gs[len(NS) + 1, 0])
    for N in NS:
        a = [r for r in results if r["N"] == N]
        for r in a:
            xs = N * np.exp(np.random.default_rng(r["seed"]).uniform(-0.12, 0.12))
            ax.scatter([xs] * 9, r["top"][1:], s=5, color="0.6")
            ax.scatter([xs], r["top"][0], s=14, color="C3")
    ax.axhline(100, color="C0", lw=0.8, ls="--")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xticks(NS); ax.set_xticklabels(NS)
    ax.set_xlabel("N"); ax.set_ylabel("周期（秒）")
    ax.set_title("FFT の上位 10 個の周期（赤＝1 位、破線＝100 秒）", fontsize=9)
    # Fig.6：N=40 の区画に続けた時間
    ax = fig.add_subplot(gs[len(NS) + 1, 1])
    a = [r for r in results if r["N"] == 40]
    ends = np.concatenate([r["ends"] for r in a]); cen = np.concatenate([r["center"] for r in a])
    bins = np.arange(0, 400, 14)
    ax.hist(ends, bins=bins, alpha=0.6, label="端", color="#68c6f2")
    ax.hist(cen, bins=bins, alpha=0.6, label="中央", color="#fa76ae")
    ax.set_xlabel("続けていた時間（秒）"); ax.set_ylabel("回数"); ax.legend(fontsize=8)
    ax.set_title("N=40：区画に続けていた時間（10 シード）", fontsize=9)
    # Fig.5：N=40 の集団の位置と密度
    ax = fig.add_subplot(gs[len(NS) + 1, 2])
    gp = np.concatenate([r["gp_all"] for r in a]); dn = np.concatenate([r["gp_dens"] for r in a])
    edges = np.linspace(0, 30, 16)
    idx = np.digitize(gp, edges) - 1
    mid = (edges[:-1] + edges[1:]) / 2
    ax.plot(mid, [dn[idx == i].mean() if (idx == i).any() else np.nan for i in range(len(mid))], "o-", color="k", ms=3)
    ax.set_xlabel("集団の位置（サイト）"); ax.set_ylabel("半径 2.5 サイト以内の個体数")
    ax.set_xlim(0, 30); ax.set_title("N=40：集団の位置と密度", fontsize=9)
    fig.suptitle("砂12：論文1版・θ で速度一致・random・R_M=2・P=10・α=0.5、容器 30×15", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(OUT_FIG, dpi=100)
    print(f"図：{OUT_FIG.relative_to(ROOT)}")


if __name__ == "__main__":
    if "plot" in sys.argv:
        results = json.loads(OUT_JSON.read_text(encoding="utf-8"))
    else:
        jobs = [(N, s) for N in sorted(NS, reverse=True) for s in SEEDS]
        with ProcessPoolExecutor() as ex:
            results = list(ex.map(run, jobs))
        OUT_JSON.parent.mkdir(exist_ok=True)
        OUT_JSON.write_text(json.dumps(results), encoding="utf-8")
    table(results)
    plot(results)
