"""
plan2_run.py — 体2：大きさと優先のどちらが効くか（1）計算して、位置の履歴を保存する（12/25）

6 条件（下の CONDS）× 20 シード。500 ステップ捨ててから 10000 ステップ（砂21・砂23 と同じ）。土台は FINAL。
位置だけを data/hist/ に保存する（作り直せるので Git に入れない）。測るのは plan2_analyze.py
使い方（研究/ で）： py -3.14 体長/scripts/plan2_run.py [条件の名前 …]     すでにあるファイルは計算しない（モデルを直したら data/hist/ を消す）
"""
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "model"))
from hourglass_body import BASE_LARGE, FINAL, CrabHourglassBody  # noqa: E402

BURN, T, SEEDS = 500, 10000, range(20)
HIST = ROOT / "data" / "hist"
CONDS = {                                                        # 名前 → モデルの引数
    "base": dict(n_large=10, large={}),                          # 基準：全員 1×1。10 匹に「大」の印だけ
    "area": dict(N=70, n_large=10, large={}),                    # 同じ広さ：1×1 が 70 匹（30 ＋ 4×10）
    "A": dict(n_large=10, large=dict(size=2)),                   # 2×2 だけ
    "B": dict(n_large=10, large=dict(priority=1)),               # 先に処理だけ
    "AB": dict(n_large=10, large=BASE_LARGE),                    # 2×2 ＋ 先に処理
    "AB4": dict(n_large=10, large=BASE_LARGE, vote_mode="split"),  # 同じで、1 マス 1/4 票
}


def run(job):
    name, seed = job
    path = HIST / f"plan2_{name}_{seed}.npz"
    if path.exists():
        return
    m = CrabHourglassBody(seed=seed, **FINAL, **CONDS[name])
    m.run(BURN)
    hist = m.run(T, record_history=True).astype(np.int8)         # (T+1, N, 2)。hist[0] は捨てた最後のステップ
    np.savez_compressed(path, hist=hist, size=m.traits["size"], large=m.is_large, x0=m.x0, x1=m.x1, S=m.S)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    HIST.mkdir(parents=True, exist_ok=True)
    names = sys.argv[1:] or list(CONDS)
    t0 = time.time()
    jobs = sorted(((n, s) for n in names for s in SEEDS), key=lambda j: j[0] != "area")     # 時間のかかるものから
    with ProcessPoolExecutor(max_workers=14) as ex:
        list(ex.map(run, jobs))
    print(f"{names}：{len(jobs)} 本、{time.time() - t0:.0f} 秒")
