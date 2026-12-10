"""計画Z：α の倍率を「意味のある値」で比べる（12/3）
式は ξ∈[−απ, απ]。今は論文2 を 2倍、論文1 を 1倍で読んでいる。2倍以外に意味のある倍率 k があるかを見る。
  k=1/π：ξ∈[−α, α]（α をラジアンのまま使い、π を掛けない）
  k=1/2：απ を扇の全体の幅と読む（半分の幅は απ/2）
  k=1  ：式どおり
  k=π/2：π が関わる 1〜2 の間の値（はっきりした意味はない。比べるために入れる）
  k=2  ：α を「半周 π に対する割合」ではなく「1周 2π に対する割合」と読む
  （k=π は論文2 の緑 α=0.5 で扇が ±283° と1周を超え、論文1 も α=0.9 で1周を超えるので入れない）
論文2：青・赤・緑（CONDITIONS）× 5シード、1500 ステップ、round・ω 式どおり（PRESETS "murakami" の alpha_scale を変える）
論文1：今の一番よい版、P=10・30 × α=0.3〜0.9 × 3シード、900 ステップ。k≤1 だけ（1 より大きいと α=0.9 で1周を超える）
使い方: python planZ_alpha_scale.py
"""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]  # report_scripts/（12/10 に下のフォルダへ移した）
sys.path.insert(0, str(HERE.parents[1]))          # 研究/
from model.MAM_paper2 import CrabSwarmPaper2, CONDITIONS, polarization2, density_paper2  # noqa: E402
from model.MAM_paper1 import CrabSwarmPaper1, polarization1, density_grid  # noqa: E402

K2 = {"1/π": 1 / np.pi, "1/2": 0.5, "1": 1.0, "π/2": np.pi / 2, "2": 2.0}
K1 = {"1/π": 1 / np.pi, "1/2": 0.5, "1": 1.0}
BEST1 = dict(int_mode="round", ma_rule="sequential", vm_source="disp", popularity="transition")


def run2(job):
    kname, cond, seed = job
    m = CrabSwarmPaper2(seed=seed, int_mode="round", alpha_scale=K2[kname], **CONDITIONS[cond])
    pol, dens, rules = [], [], []
    for t in range(1500):
        m.step()
        if t >= 1000:
            pol.append(polarization2(m.last_displacement)); dens.append(density_paper2(m.position, m.S))
            rules.append(np.array(m.last_rule_counts) / m.N)
    return dict(paper=2, k=kname, cond=cond, seed=seed, pol=float(np.mean(pol)), dens=float(np.mean(dens)),
                rules=np.mean(rules, 0).tolist())


def run1(job):
    kname, P, alpha, seed = job
    m = CrabSwarmPaper1(P=P, alpha=alpha, seed=seed, alpha_scale=K1[kname], **BEST1)
    pol, d25 = [], []
    for t in range(900):
        m.step()
        if t >= 300:
            pol.append(polarization1(m.last_displacement, m.L)); d25.append(density_grid(m.position, m.S, 25))
    return dict(paper=1, k=kname, P=P, alpha=alpha, seed=seed, pol=float(np.mean(pol)), d25=float(np.mean(d25)))


def run(job):
    return run2(job[1:]) if job[0] == 2 else run1(job[1:])


if __name__ == "__main__":
    jobs = [(2, k, c, s) for k in K2 for c in CONDITIONS for s in range(5)]
    jobs += [(1, k, P, a, s) for k in K1 for P in (10, 30) for a in (0.3, 0.4, 0.5, 0.6, 0.7, 0.9) for s in range(3)]
    with ProcessPoolExecutor(max_workers=max(1, (os.cpu_count() or 2) - 1)) as ex:
        res = list(ex.map(run, jobs))
    (HERE.parent / "report_data" / "planZ_alpha_scale.json").write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
    import collections
    g = collections.defaultdict(list)
    for r in res:
        g[(r["paper"], r["k"], r.get("cond"), r.get("P"))].append(r)
    print("論文2（論文：青 0.2 / 0.65 / 63-5-32、赤 0.93 / 4.0 / 99-1-0、緑 0.35 / — / 98-2-0）")
    for k in K2:
        for c in CONDITIONS:
            rs = g[(2, k, c, None)]
            ru = 100 * np.mean([r["rules"] for r in rs], 0)
            print(f"k={k:4s} {c} 扇 ±{K2[k] * CONDITIONS[c]['alpha'] * 180:5.0f}°  整列度 {np.mean([r['pol'] for r in rs]):.2f}"
                  f"［{min(r['pol'] for r in rs):.2f}〜{max(r['pol'] for r in rs):.2f}］ 密度 {np.mean([r['dens'] for r in rs]):.2f}"
                  f"  ルール {ru[0]:.0f}/{ru[1]:.0f}/{ru[2]:.0f}")
    print("論文1（論文 図11：α=0.3/0.4/0.5/0.6 で 0.53/0.30/0.13/0.10）")
    for k in K1:
        for P in (10, 30):
            rs = g[(1, k, None, P)]
            pa = [np.mean([r["pol"] for r in rs if r["alpha"] == a]) for a in (0.3, 0.4, 0.5, 0.6, 0.7, 0.9)]
            print(f"k={k:4s} P={P:2d} 整列度 α=0.3〜0.9: " + " / ".join(f"{x:.2f}" for x in pa))
