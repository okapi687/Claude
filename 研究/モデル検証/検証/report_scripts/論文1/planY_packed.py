"""計画Y の続き：初期配置を 10×10 の固まった塊にしたとき、図10 左（相互予期なし＋外部摂動）はどうなるか（12/1）
P=1・外部摂動なしだと、群れは最初の並びのまま平行移動して固まってしまう（ランダムな初期配置のままでは密度 0.4〜0.56）。
論文の図10・図11 は摂動なしで密度 1.0 から始まるので、摂動なしの群れが1つに固まっている、と読める。
使い方: python planY_packed.py   出力は ../../report_data/planY_packed.json
"""
import json, os, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parents[1]  # report_scripts/（12/10 に下のフォルダへ移した）
sys.path[0:0] = [os.path.join(HERE, d) for d in ("論文1", "論文2", "共通", "old")]  # ほかのスクリプトを import するため
from planY_density_norm import Ext, SETS, polarization1, density_grid  # noqa: E402

EPS = (0.0, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 1.0)
PS = (2, 3, 4, 10, 30)


class Packed(Ext):
    def __init__(self, **kw):
        super().__init__(**kw)
        S = self.S
        k = np.arange(self.N)
        c = S // 2 - 5
        self.position = np.stack([c + k % 10, c + k // 10], axis=1).astype(int)
        self.occupancy = -np.ones((S, S), dtype=int)
        self.occupancy[self.position[:, 0], self.position[:, 1]] = k


def run(job):
    tag, P, alpha, eps, seed = job
    m = Packed(eps=eps, P=P, alpha=alpha, seed=seed, **SETS[tag])
    pol, d10, d25 = [], [], []
    for t in range(900):
        m.step()
        if t < 300:
            continue
        pol.append(polarization1(m.last_displacement, m.L))
        d10.append(density_grid(m.position, m.S, 10)); d25.append(density_grid(m.position, m.S, 25))
    return dict(tag=tag, P=P, alpha=alpha, eps=eps, seed=seed, pol=float(np.mean(pol)),
                d10=float(np.mean(d10)), d25=float(np.mean(d25)))


if __name__ == "__main__":
    tags = ("移動1倍", "θ1倍", "文面どおり")
    jobs = [(t, 1, 0.3, e, s) for t in tags for e in EPS for s in range(3)]
    jobs += [(t, P, 0.7, 0.0, s) for t in tags for P in PS for s in range(3)]
    with ProcessPoolExecutor(max_workers=max(1, (os.cpu_count() or 2) - 1)) as ex:
        res = list(ex.map(run, jobs))
    (HERE.parent / "report_data" / "planY_packed.json").write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
    import collections
    g = collections.defaultdict(list)
    for r in res:
        g[(r["tag"], r["P"], r["eps"])].append(r)
    for k in sorted(g):
        rs = g[k]
        print(k, "整列度 %.2f  密度 Ls10 %.2f  Ls25 %.2f" % tuple(np.mean([r[f] for r in rs]) for f in ("pol", "d10", "d25")))
