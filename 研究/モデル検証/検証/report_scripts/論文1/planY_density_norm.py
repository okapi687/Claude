"""計画Y：論文1 の密度を「摂動なしのときの最大密度」で規格化して、図10・図11 を作り直す（12/1）
本（『群れは意識をもつ』）に「摂動なしのときの最大密度で規格化」とある。論文 p.17 は「区画の中の最大個体数 / 全個体数」。
図10 と図11 の密度は、どれも横軸 0（P=1、または外部摂動 0）でちょうど 1.0 から始まる。

ここでは区画の最大個体数（生の値）を測っておき、あとで次の3通りで割る（planY_analyze.py）。
  /N        ：論文 p.17 の文面どおり（今まで）
  /摂動なし平均：摂動なし（P=1、外部摂動 0）の生の値の時間平均で割る
  /摂動なし最大：摂動なしの生の値の、時間で見た最大で割る
設定：移動1倍（今の一番よい版：α そのまま・round・sequential・移動で速度一致・遷移の本数）、移動2倍（同じで α 2倍）、
      θ1倍（同じで θ で速度一致。計画V で動画の「塊が合わさる」が出た版）、文面どおり（floor・θ で速度一致・1個体1票）
図10 左は、相互予期なし（P=1）で速度一致のあと θ += ε·π·U[−1,1] の外部摂動を足す。
使い方: python planY_density_norm.py
"""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]  # report_scripts/（12/10 に下のフォルダへ移した）
sys.path.insert(0, str(HERE.parents[1]))          # 研究/
from model.MAM_paper1 import CrabSwarmPaper1, PRESETS, polarization1, density_grid  # noqa: E402

BEST = dict(alpha_scale=1, int_mode="round", ma_rule="sequential", vm_source="disp", popularity="transition")
SETS = {
    "移動1倍": BEST,
    "移動2倍": dict(BEST, alpha_scale=2),
    "θ1倍": dict(BEST, vm_source="theta"),
    "文面どおり": dict(PRESETS["text"]),
}
PS = (1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30)
ALPHAS = (0.3, 0.4, 0.5, 0.6, 0.7)
EPS = (0.0, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 0.7, 1.0)
LSS = (5, 10, 25)
SEEDS = range(3)
STEPS, BURN = 900, 300


class Ext(CrabSwarmPaper1):
    """速度一致のあとに外部摂動 θ += ε·π·U[−1,1] を足す（図10 左）"""
    def __init__(self, eps=0.0, **kw):
        self.eps = eps
        super().__init__(**kw)

    def _velocity_matching(self):
        super()._velocity_matching()
        if self.eps > 0:
            self.theta = self.theta + self.eps * np.pi * self.rng.uniform(-1, 1, self.N)


def run(job):
    kind, tag, P, alpha, eps, seed = job
    m = Ext(eps=eps, P=P, alpha=alpha, seed=seed, **SETS[tag])
    pol, dens = [], {L: [] for L in LSS}
    for t in range(STEPS):
        m.step()
        if t < BURN:
            continue
        pol.append(polarization1(m.last_displacement, m.L))
        for L in LSS:
            dens[L].append(density_grid(m.position, m.S, L))
    return dict(kind=kind, tag=tag, P=P, alpha=alpha, eps=eps, seed=seed, pol=float(np.mean(pol)),
                **{f"d{L}": float(np.mean(dens[L])) for L in LSS},
                **{f"d{L}max": float(np.max(dens[L])) for L in LSS})


if __name__ == "__main__":
    jobs = []
    for tag in SETS:
        for s in SEEDS:
            jobs.append(("P", tag, 1, 0.3, 0.0, s))              # P=1 は α によらない
            for P in PS[1:]:
                for a in ALPHAS:
                    jobs.append(("P", tag, P, a, 0.0, s))
            for e in EPS[1:]:
                jobs.append(("ext", tag, 1, 0.3, e, s))
    jobs.sort(key=lambda j: -j[2])
    with ProcessPoolExecutor(max_workers=max(1, (os.cpu_count() or 2) - 1)) as ex:
        res = list(ex.map(run, jobs))
    out = HERE.parent / "report_data" / "planY_density_norm.json"
    out.write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
    print("saved", out, len(res))
