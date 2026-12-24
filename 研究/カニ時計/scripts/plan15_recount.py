"""
plan15_recount.py — 砂15：砂8・砂9 の結果を、往復の回数の数え方で数え直す（12/7）

砂8（sweep_paper_arena.py、論文2版・容器 30×15・N=40 で P・α・L・wall_dir を変えた）と
砂9（compare_paper1_paper2.py、論文1版の P・α・vm_source・wall_dir と論文2版の2つ）を、同じ条件
（5 シード × 5000 ステップ、500 ステップ捨てる）で回し直し、砂10 と同じ測り方で数える。
元のスクリプトは書き換えない（条件はそれぞれのスクリプトから読み込む）。

測るもの（砂10 の plan10_theta_random.py と同じ）
  往復の周期＝2T / 端の間を移った回数（片方の端に半分以上で数える、7 ステップごとに平均）
  端に続けていた時間の平均・中央値・変動係数、片方の端に 3/4 以上、区画の平均
  FFT の周期（左の区画の個体数、1 ステップごと）：前の結果と同じになるか（同じ軌跡か）を確かめる

使い方（研究/カニ時計/ で）
    py -3.14 scripts/plan15_recount.py          # 計算して data/plan15_recount.json
    py -3.14 scripts/plan15_recount.py table    # json から表だけ作り直す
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
from hourglass_paper1 import CrabHourglassPaper1, region_counts  # noqa: E402
from hourglass_paper2 import CrabHourglassPaper2  # noqa: E402
from plan10_theta_random import end_states, crossings_and_dwell, dwell_stats, paper_fig19  # noqa: E402
import sweep_paper_arena as s8  # noqa: E402
import compare_paper1_paper2 as s9  # noqa: E402

SEEDS = range(5)
BURN, T = 500, 5000
OUT_JSON = ROOT / "data" / "plan15_recount.json"

JOBS8 = [(c, L, wd) for c in s8.CONDS for L in s8.LS for wd in s8.WALL_DIRS]


def measure(m):
    rc = []
    for t in range(BURN + T):
        m.step()
        if t >= BURN:
            rc.append(region_counts(m.position, m.x0, m.x1))
    rc = np.asarray(rc, float)
    N = m.N
    left = rc[:, 0]
    p = np.abs(np.fft.rfft(left - left.mean())) ** 2
    f = np.fft.rfftfreq(len(left))
    j = int(np.argmax(p[1:])) + 1
    k = 7
    blk = rc[:len(rc) // k * k].reshape(-1, k, 3).mean(1)
    n_sm, runs = crossings_and_dwell(end_states(blk[:, 0], blk[:, 2], N), dt=k)
    dwell, med, cv = dwell_stats(runs)
    return dict(period_fft=float(1 / f[j]), period_sm=(2 * T / n_sm if n_sm else np.inf), dwell=dwell, med=med, cv=cv,
                end75=float(np.mean((rc[:, 0] >= 0.75 * N) | (rc[:, 2] >= 0.75 * N))), mean=(rc.mean(0) / N).tolist())


def run(args):
    plan, i, seed = args
    if plan == "砂8":
        c, L, wd = JOBS8[i]
        m = CrabHourglassPaper2(seed=seed, L=L, wall_dir=wd, **s8.CONDITIONS[c])
    else:
        s = dict(s9.SETTINGS[i])
        cls = CrabHourglassPaper1 if s.pop("model") == "論文1" else CrabHourglassPaper2
        m = cls(seed=seed, **s)
    return dict(plan=plan, i=i, seed=seed, **measure(m))


def label(plan, i):
    if plan == "砂8":
        c, L, wd = JOBS8[i]
        return f"論文2 {c} L={L:g} {wd}"
    return s9.key(s9.SETTINGS[i])


def old_fft(plan, i):
    """前の結果の FFT の周期（5 シード）"""
    if plan == "砂8":
        c, L, wd = JOBS8[i]
        d = json.loads(s8.OUT_JSON.read_text(encoding="utf-8"))
        return [x["a"]["period"] for x in sorted(d, key=lambda x: x["seed"]) if x["cond"] == c and x["L"] == L and x["wall_dir"] == wd]
    d = json.loads(s9.OUT_JSON.read_text(encoding="utf-8"))
    return [x["period"] for x in sorted(d, key=lambda x: x["seed"]) if x["i"] == i]


def table(results):
    pp = paper_fig19()
    print(f"論文1 図19：往復の周期 {pp['period_cross']:.0f}、端に続けた時間 平均 {pp['dwell']:.0f}・中央値 {pp['dwell_med']:.0f}・"
          f"変動係数 {pp['dwell_cv']:.2f}、端に 3/4 以上 0.14、区画の平均 0.34 / 0.26 / 0.41")
    print("計画 | 設定 | 往復の周期（5シードの平均、範囲） | 端に続けた時間 平均/中央値/変動係数 | 端に3/4以上 | 区画の平均 | FFT の周期が前と同じ")
    rows = []
    for plan, n in (("砂8", len(JOBS8)), ("砂9", len(s9.SETTINGS))):
        for i in range(n):
            a = sorted([r for r in results if r["plan"] == plan and r["i"] == i], key=lambda r: r["seed"])
            per = np.array([r["period_sm"] for r in a])
            same = np.allclose([r["period_fft"] for r in a], old_fft(plan, i))
            row = dict(plan=plan, label=label(plan, i), period=float(np.mean(per)), pmin=float(per.min()), pmax=float(per.max()),
                       dwell=float(np.nanmean([r["dwell"] for r in a])), med=float(np.nanmean([r["med"] for r in a])),
                       cv=float(np.nanmean([r["cv"] for r in a])), end75=float(np.mean([r["end75"] for r in a])),
                       mean=np.mean([r["mean"] for r in a], 0).tolist(), same=bool(same))
            rows.append(row)
            print(f"{plan} | {row['label']} | {row['period']:.0f}（{row['pmin']:.0f}〜{row['pmax']:.0f}） | "
                  f"{row['dwell']:.0f} / {row['med']:.0f} / {row['cv']:.2f} | {row['end75']:.2f} | "
                  f"{' / '.join(f'{x:.2f}' for x in row['mean'])} | {'○' if same else '×'}")
    return rows


if __name__ == "__main__":
    if "table" in sys.argv:
        results = json.loads(OUT_JSON.read_text(encoding="utf-8"))
    else:
        jobs = [("砂9", i, s) for i in range(len(s9.SETTINGS)) for s in SEEDS] + \
               [("砂8", i, s) for i in range(len(JOBS8)) for s in SEEDS]
        with ProcessPoolExecutor() as ex:
            results = list(ex.map(run, jobs, chunksize=4))
        OUT_JSON.write_text(json.dumps(results), encoding="utf-8")
    table(results)
