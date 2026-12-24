"""
check_handy_model.py — 手元用のモデル（手元用/Model/MAM_hourglass.py）が、hourglass_paper2.py の FINAL と
同じ軌跡になるかを確かめる（12/25）。使い方（研究/砂時計/ で）：py -3.14 scripts/check_handy_model.py
"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "model"))
sys.path.insert(0, str(ROOT / "手元用"))
from hourglass_paper2 import CrabHourglassPaper2, FINAL  # noqa: E402
from Model.MAM_hourglass import SoldierCrabHourglass  # noqa: E402

cases = [(dict(seed=s), 2000) for s in range(5)]
cases += [(dict(seed=1, N=n), 1000) for n in (1, 2, 8, 16)]
cases += [(dict(seed=2, N=150), 300), (dict(seed=2, P=10, alpha=0.1, L=6.0), 1000), (dict(seed=2, arena_len=46, arena_w=8), 1000)]


def check(case):
    kw, T = case
    a = SoldierCrabHourglass(**kw)
    b = CrabHourglassPaper2(**{**FINAL, **kw})
    ok = np.array_equal(a.wall, b.wall)
    rules = np.zeros(4, int)
    for _ in range(T):
        a.step(); b.step()
        rules += np.bincount(a.last_rule, minlength=4)
        ok &= (np.array_equal(a.position, b.position) and np.allclose(np.cos(a.theta - b.theta), 1, atol=1e-9)
               and np.array_equal(a.near_wall, b.near_wall) and np.array_equal(a.last_rule, b.last_rule))
        if not ok:
            break
    return bool(ok), rules.tolist()


if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=12) as ex:
        res = list(ex.map(check, cases))
    for (kw, T), (ok, rules) in zip(cases, res):
        print(f"{kw}: {T} ステップ同じ = {ok}（相互予期・追従・自由移動・留まる = {rules}）")
    print("すべて同じ" if all(ok for ok, _ in res) else "違うものがある")
