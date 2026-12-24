"""
plan40_stable.py — 砂40：手元で動かす用の、安定して振動する設定を選ぶ（12/21）

前回のゼミの議事録「手元で動く用の安定して振動が起こるセッティング」から。新しい値は試さず、砂36 の候補から選ぶ。
緑（P=40・α=0.5）・L=4・30×15・N=40・R_W=2・seq・init random。20 シード × 6000 ステップを t=0 から（捨てない）。

測るもの（シードごと）
  最初に端から端へ移るまでのステップ（片方の端に半分以上 → 反対の端に半分以上、7 ステップごとの平均で）
  往復の周期（最初の移りのあと、2T / 移った回数）、端に続けた時間の変動係数
  群れが1つになるまでのステップ（最大の塊が初めて 0.9 以上になったとき。最大の塊はチェビシェフ距離 2 以内でつながる、10 ステップごと）
  500 ステップより後の最大の塊の最小値と、0.9 未満の時間の割合
  「安定」：周期 200〜350、最大の塊が 0.9 未満の時間が 1% 未満、最初の移りが 1000 ステップ以内

使い方（研究/カニ時計/ で）
    py -3.14 scripts/plan40_stable.py          # 計算して data/plan40_stable.json と表
    py -3.14 scripts/plan40_stable.py table
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "model"))
sys.path.insert(0, str(HERE))
from hourglass_paper2 import CrabHourglassPaper2, CONDITIONS, region_counts, largest_cluster  # noqa: E402
from plan10_theta_random import end_states, crossings_and_dwell, dwell_stats  # noqa: E402

T, K = 6000, 7
SEEDS = range(20)
CANDS = {"B weighted": dict(wall_dir="weighted"),
         "ω_w=1 nearest": dict(wall_dir="nearest", wall_w=1.0),
         "ω_w=1 weighted": dict(wall_dir="weighted", wall_w=1.0),
         "ω_w=5 weighted": dict(wall_dir="weighted", wall_w=5.0),
         "ω_w=5 nearest": dict(wall_dir="nearest", wall_w=5.0)}
OUT_JSON = ROOT / "data" / "plan40_stable.json"
OUT_TXT = ROOT / "data" / "plan40_stable.txt"


def run(args):
    name, seed = args
    m = CrabHourglassPaper2(seed=seed, L=4.0, **CANDS[name], **CONDITIONS["緑"])
    rc, cl = [], []
    for t in range(T):
        m.step()
        rc.append(region_counts(m.position, m.x0, m.x1))
        if t % 10 == 0:
            cl.append(largest_cluster(m.position))
    rc = np.asarray(rc, float)
    blk = rc[:len(rc) // K * K].reshape(-1, K, 3).mean(1)
    s = end_states(blk[:, 0], blk[:, 2], m.N)
    e = np.flatnonzero(s >= 0)
    first = None
    if len(e):
        ch = np.flatnonzero(np.diff(s[e]) != 0)
        if len(ch):
            first = int(e[ch[0] + 1] * K)
    if first is None:
        period, cv = np.inf, np.nan
    else:
        s2 = s[first // K:]
        n, runs = crossings_and_dwell(s2, dt=K)
        period = 2 * len(s2) * K / n if n else np.inf
        cv = dwell_stats(runs)[2]
    cl = np.asarray(cl)
    ok = np.flatnonzero(cl >= 0.9)
    formed = int(ok[0] * 10) if len(ok) else None
    late = cl[50:]                                      # 500 ステップより後
    return dict(name=name, seed=seed, first=first, formed=formed, period=float(period), cv=float(cv),
                clmin=float(late.min()), split=float(np.mean(late < 0.9)))


def stable(r):
    return (r["first"] is not None and r["first"] <= 1000 and 200 <= r["period"] <= 350 and r["split"] < 0.01)


def table(res):
    lines = ["砂40：安定して振動する設定（緑・L=4・30×15・N=40・init random、20 シード × 6000 ステップ、t=0 から）",
             "設定 | 安定のシード | 1つになるまで 中央値（最大） | 最初の移り 中央値（最大） | 周期 中央値（範囲） | 変動係数 | 500 以降の最大の塊 最小 | 0.9 未満の時間"]
    for name in CANDS:
        rs = [r for r in res if r["name"] == name]
        f = [r["first"] for r in rs if r["first"] is not None]
        per = np.array([r["period"] for r in rs])
        fmax = max(f) if len(f) == len(rs) else "移らないシードあり"
        fo = [r["formed"] for r in rs if r["formed"] is not None]
        fomax = max(fo) if len(fo) == len(rs) else "1つにならないシードあり"
        lines.append(f"{name} | {sum(stable(r) for r in rs)}/{len(rs)} | {np.median(fo):.0f}（{fomax}） | {np.median(f):.0f}（{fmax}） | "
                     f"{np.median(per):.0f}（{per.min():.0f}〜{per.max():.0f}） | {np.nanmean([r['cv'] for r in rs]):.2f} | "
                     f"{min(r['clmin'] for r in rs):.2f} | {np.mean([r['split'] for r in rs]):.3f}")
    txt = "\n".join(lines)
    OUT_TXT.write_text(txt + "\n", encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "table":
        res = json.loads(OUT_JSON.read_text(encoding="utf-8"))
    else:
        jobs = [(n, s) for n in CANDS for s in SEEDS]
        with ProcessPoolExecutor() as ex:
            res = list(ex.map(run, jobs))
        OUT_JSON.write_text(json.dumps(res, ensure_ascii=False, default=float), encoding="utf-8")
    table(res)
