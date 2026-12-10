"""計画N の続き（12/7）：論文2 図3b,c を α 1倍・floor（文面どおり、PRESETS["text"]）でも回す。
planN_paper2_sim.py の「time」だけを同じ条件で回す（青・赤・緑 × seed 0〜9、N=100、50×50、L=6、ω=5、1500 ステップ）。
ゼミ資料で、論文の図3b,c と、α 1倍 round（planN_x1）・α 2倍 round（planN）・α 1倍 floor（これ）の3つを並べるため。
使い方: python planN_time_floor.py   → report_data/planN_text/time.npz（中身の形は planN の time.npz と同じ）
"""
import sys, os
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np

HERE = Path(__file__).resolve().parents[1]  # report_scripts/（12/10 に下のフォルダへ移した）
sys.path.insert(0, str(HERE.parents[1]))          # 研究/
from model.MAM_paper2 import CrabSwarmPaper2, PRESETS, CONDITIONS, polarization2, density_paper2  # noqa: E402

SETTING = PRESETS["text"]                         # α そのまま・floor・ω 式どおり
T_MAIN = 1500


def run_time(job):
    key, P, alpha, seed = job
    m = CrabSwarmPaper2(P=P, alpha=alpha, omega=5.0, seed=seed, **SETTING)
    pol, dens, rules, last = [], [], [], []
    for t in range(T_MAIN):
        m.step()
        pol.append(polarization2(m.last_displacement))
        dens.append(density_paper2(m.position, m.S))
        rules.append(m.last_rule_counts)
        if t >= T_MAIN - 4:
            last.append(m.position.copy())
    return dict(key=key, P=P, alpha=alpha, seed=seed,
                pol=np.array(pol, np.float32), dens=np.array(dens, np.float32),
                rules=np.array(rules, np.int16), last=np.array(last, np.int16))


if __name__ == "__main__":
    out = HERE.parent / "report_data" / "planN_text"
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(name, c["P"], c["alpha"], s) for name, c in CONDITIONS.items() for s in range(10)]
    with ProcessPoolExecutor(max_workers=max(1, (os.cpu_count() or 2) - 1)) as ex:
        R = list(ex.map(run_time, jobs))
    np.savez_compressed(out / "time.npz",
                        meta=np.array([(r["key"], r["P"], r["alpha"], 5.0, r["seed"]) for r in R], dtype=object),
                        pol=np.stack([r["pol"] for r in R]), dens=np.stack([r["dens"] for r in R]),
                        rules=np.stack([r["rules"] for r in R]), last=np.stack([r["last"] for r in R]))
    print("saved", out)
