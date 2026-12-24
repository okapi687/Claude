"""
neighbor_check.py — wall_dir="neighbor"（近くの個体の移動の平均の向きで b か b+π を選ぶ）を確かめる（12/5）

測るもの
  1. 最大の塊の割合の時間変化（01_論文2版.md 2 節 の表と同じ見方）
     weighted と neighbor、初期配置 random と swarm、3 シード。t = 0, 20, 50, 100, 200, 400, 1000, 2000
  2. 回る向き（論文1 図16・図18：壁沿いに回る。長い時間で時計回りと反時計回りが入れ替わる）
     集団の位置が中央の区画を1回通るごとに、sign(移動の向きの中央値) × (y の中央値 − 容器の中心線) の平均の符号で
     どちら回りかを決める（+：上の壁を +x 向き＝時計回り）。続けて同じ向きで通った割合、同じ向きが続いた最長の回数、
     中心線からの距離 |y| の平均（幅 15 の半分は 7.5）。N=16・60 × 5 シード × 6000 ステップ

使い方（研究/カニ時計/ で）
    py -3.14 scripts/neighbor_check.py
"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent                                   # 研究/カニ時計/
sys.path.insert(0, str(ROOT / "model"))
sys.path.insert(0, str(HERE))
from hourglass_paper2 import CrabHourglassPaper2, swarm_position  # noqa: E402
from oscillation_B import largest_cluster  # noqa: E402

COND = dict(P=40, alpha=0.2)                         # 論文2 の赤
CK = [0, 20, 50, 100, 200, 400, 1000, 2000]
T_ROT, BURN = 6000, 200


def cluster_run(args):
    wd, init, seed = args
    m = CrabHourglassPaper2(N=60, seed=seed, wall_dir=wd, init=init, arena_len=90, **COND)
    out = []
    for t in range(CK[-1] + 1):
        if t in CK:
            out.append(largest_cluster(m.position))
        m.step()
    return wd, init, seed, out


def rotation_run(args):
    N, seed = args
    m = CrabHourglassPaper2(N=N, seed=seed, wall_dir="neighbor", arena_len=90, **COND)
    yc = (m.S - 1) / 2
    Lx = m.x1 - m.x0
    passes, cur, ys = [], [], []
    for t in range(T_ROT):
        m.step()
        if t < BURN:
            continue
        X = swarm_position(m.position, m.x0)
        if Lx / 3 < X < 2 * Lx / 3:
            vx = np.median(m.last_displacement[:, 0])
            y = np.median(m.position[:, 1]) - yc
            cur.append(np.sign(vx) * y)
            ys.append(abs(y))
        elif cur:
            passes.append(np.mean(cur))
            cur = []
    p = np.sign(np.array(passes))
    p = p[p != 0]
    runs = np.diff(np.flatnonzero(np.r_[True, p[1:] != p[:-1], True]))
    return dict(N=N, seed=seed, passes=len(p), same=float(np.mean(p[1:] == p[:-1])),
                cw=float(np.mean(p > 0)), longest=int(runs.max()), absy=float(np.mean(ys)))


if __name__ == "__main__":
    with ProcessPoolExecutor() as ex:
        cl = list(ex.map(cluster_run, [(wd, init, s) for init in ("random", "swarm")
                                       for wd in ("weighted", "neighbor") for s in range(3)]))
        rot = list(ex.map(rotation_run, [(N, s) for N in (16, 60) for s in range(5)]))
    print("1. 最大の塊（t = " + ", ".join(map(str, CK)) + "、3 シードの平均）")
    for init in ("random", "swarm"):
        for wd in ("weighted", "neighbor"):
            v = np.mean([r[3] for r in cl if r[0] == wd and r[1] == init], axis=0)
            print(f"  {init:6s} {wd:8s} " + " → ".join(f"{x:.2f}" for x in v))
    print("2. 回る向き（中央の区画を通るごと）")
    print("  N  seed | 通った回数 | 続けて同じ向き | 時計回りの割合 | 同じ向きの最長 | |y| の平均")
    for r in rot:
        print(f"  {r['N']:2d} {r['seed']:4d} | {r['passes']:4d} | {r['same']:.2f} | {r['cw']:.2f} | {r['longest']:2d} | {r['absy']:.1f}")
