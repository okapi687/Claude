"""
plan3_run.py — 体3：大きさは同じまま、行動だけを1つずつ変える（1）計算して、位置の履歴を保存する（12/25）

全員 1×1、優先なし。40 匹のうち 10 匹（印は「大」）の性質を 1 つだけ変えた 8 条件 × 20 シード。
500 ステップ捨ててから 10000 ステップ、土台は FINAL（体2 と同じ）。基準は体2 の base を使い回す。
使い方（研究/ で）： py -3.14 体長/scripts/plan3_run.py     すでにあるファイルは計算しない（モデルを直したら data/hist/ を消す）
"""
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plan2_run import BURN, HIST, SEEDS, T, FINAL, CrabHourglassBody  # noqa: E402

CONDS = {                                                        # 名前 → 10 匹だけ変える性質（値の理由は 計画.md の体3）
    "vote2": dict(vote=2), "vote4": dict(vote=4),
    "L6": dict(L=6.0), "L8": dict(L=8.0),
    "P80": dict(P=80),
    "a02": dict(alpha=0.2),
    "act2": dict(n_act=2),
    "slow": dict(move_prob=0.5),
}


def run(job):
    name, seed = job
    path = HIST / f"plan3_{name}_{seed}.npz"
    if path.exists():
        return
    m = CrabHourglassBody(seed=seed, n_large=10, large=CONDS[name], **FINAL)
    m.run(BURN)
    hist = m.run(T, record_history=True).astype(np.int8)
    np.savez_compressed(path, hist=hist, size=m.traits["size"], large=m.is_large, x0=m.x0, x1=m.x1, S=m.S)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    HIST.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    jobs = [(n, s) for s in SEEDS for n in CONDS]
    with ProcessPoolExecutor(max_workers=16) as ex:
        list(ex.map(run, jobs))
    print(f"{len(jobs)} 本、{time.time() - t0:.0f} 秒")
