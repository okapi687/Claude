"""
plan25_rotation.py — 砂25：決めた設定（FINAL：A・weighted・緑・L=4）で、壁沿いに回るか・1 匹でも往復する理由を測る（12/25）

回り方の測り方は砂13（plan13_rotation.py）と同じ
  測り方 1：集団の位置が中央の区画を1回通るごとの回る向き。続けて同じ向きで通った割合（でたらめなら 0.5）
  測り方 2：中央の区画で x 方向に動いた個体の sign(Δx)·sign(y−中心線) の平均 R。|R| と、でたらめなときの値
1 匹の往復は砂19（plan19_single.py）と同じ：止まる割合・反転率・往復の周期

使い方（研究/カニ時計/ で）
    py -3.14 scripts/plan25_rotation.py          # 計算して data/plan25_rotation.json・.txt と図
    py -3.14 scripts/plan25_rotation.py table    # json から表と図だけ作り直す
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
from hourglass_paper2 import CrabHourglassPaper2, CONDITIONS, FINAL, region_counts, swarm_position  # noqa: E402
from plan10_theta_random import end_states, crossings_and_dwell  # noqa: E402
from plan13_rotation import expected_abs_mean, sign_runs  # noqa: E402

GREEN = dict(L=4.0, **CONDITIONS["緑"])
# 名前: (引数, シード数, ステップ数)
CASES = {"FINAL N=40": (dict(FINAL, N=40), 10, 20000)}
CASES.update({f"FINAL N={n}": (dict(FINAL, N=n), 10, 10000) for n in (16, 8, 4, 2, 1)})
CASES.update({f"none N={n}": (dict(GREEN, wall_dir="none", N=n), 10, 10000) for n in (4, 2, 1)})
CASES["A・nearest N=40"] = (dict(GREEN, wall_mode="A", wall_dir="nearest"), 10, 10000)
CASES["wall_w N=40"] = (dict(GREEN, wall_dir="nearest", wall_w=1.0), 10, 10000)
CASES["確かめ neighbor・赤 N=40"] = (dict(L=6.0, wall_dir="neighbor", **CONDITIONS["赤"]), 5, 5000)
BURN, BLK = 500, 500
OUT = ROOT / "data" / "plan25_rotation"
OUT_FIG = ROOT / "fig" / "plan25_rotation.png"
EXP = [np.nan] + [expected_abs_mean(n) for n in range(1, 41)]


def run(args):
    name, seed = args
    kw, _, T = CASES[name]
    m = CrabHourglassPaper2(seed=seed, **kw)
    N, yc, Lx = m.N, (m.S - 1) / 2, m.x1 - m.x0
    lo, hi = m.x0 + Lx / 3, m.x0 + 2 * Lx / 3
    passes, cur, R, ns, rc, track = [], [], np.full(T, np.nan), np.zeros(T, int), [], []
    last_sx, flips, same, near, still, yabs = np.zeros(N, int), 0, 0, 0.0, 0, 0.0
    for t in range(BURN + T):
        m.step()
        if t < BURN:
            continue
        u = t - BURN
        dx, x, y = m.last_displacement[:, 0], m.position[:, 0], m.position[:, 1] - yc
        X = swarm_position(m.position, m.x0)
        if Lx / 3 < X < 2 * Lx / 3:
            cur.append(np.sign(np.median(dx)) * np.median(y))
        elif cur:
            passes.append(np.mean(cur)); cur = []
        sel = (x > lo) & (x < hi) & (dx != 0) & (np.abs(y) > 0.5)
        ns[u] = sel.sum()
        if ns[u]:
            R[u] = np.mean(np.sign(dx[sel]) * np.sign(y[sel]))
        sx = np.sign(dx)
        ok = (sx != 0) & (last_sx != 0)
        flips += int((sx[ok] != last_sx[ok]).sum()); same += int((sx[ok] == last_sx[ok]).sum())
        last_sx = np.where(sx != 0, sx, last_sx)
        near += m.near_wall.mean(); still += int((~m.last_displacement.any(1)).sum()); yabs += abs(np.mean(y))
        rc.append(region_counts(m.position, m.x0, m.x1))
        if seed == 0 and u < 3000 and u % 5 == 0:
            track.append([float(x.mean() - m.x0), float(y.mean())])
    p = np.sign(np.array(passes)); p = p[p != 0]
    blk = np.array([np.nanmean(b) if np.isfinite(b).any() else np.nan for b in R.reshape(-1, BLK)])
    nsw, _ = sign_runs(np.sign(blk[np.isfinite(blk)]), BLK)
    b7 = np.asarray(rc, float)[:T // 7 * 7].reshape(-1, 7, 3).mean(1)
    n_sm, _ = crossings_and_dwell(end_states(b7[:, 0], b7[:, 2], N), dt=7)
    return dict(name=name, seed=seed, npass=len(p), nsame=int((p[1:] == p[:-1]).sum()), npair=max(0, len(p) - 1),
                absR=float(np.nanmean(np.abs(R))) if ns.any() else None,
                rand=float(np.mean([EXP[k] for k in ns if k])) if ns.any() else None,
                absR_blk=float(np.nanmean(np.abs(blk))) if ns.any() else None, nsw=nsw, nblk=int(np.isfinite(blk).sum()),
                near=near / T, still=still / (T * N), flip=flips / max(1, flips + same), yabs=yabs / T,
                period=2 * T / n_sm if n_sm else None, n_sm=int(n_sm), track=track)


def table(res):
    out = ["設定 | 中央を通った回数 | 続けて同じ向き（±2σ） | |R| 1 ステップ（でたらめなら） | |R| 500 ステップ平均 | 500 ステップごとの符号が入れ替わった割合 | "
           "重心の中心線からの距離 | 壁の近くの割合 | 止まる | 反転率 | 往復の周期 中央値（往復したシード）"]
    for name in CASES:
        a = [r for r in res if r["name"] == name]
        f = lambda k: np.mean([r[k] for r in a if r[k] is not None] or [np.nan])   # noqa: E731
        n = sum(r["npair"] for r in a)
        same = sum(r["nsame"] for r in a) / n if n else np.nan
        per = [r["period"] for r in a if r["period"]]
        out.append(f"{name} | {f('npass'):.0f} | {same:.2f}（±{1 / np.sqrt(n) if n else np.nan:.2f}） | {f('absR'):.2f}（{f('rand'):.2f}） | {f('absR_blk'):.2f} | "
                   f"{sum(r['nsw'] for r in a) / max(1, sum(max(0, r['nblk'] - 1) for r in a)):.2f} | {f('yabs'):.1f} | {f('near'):.2f} | {f('still'):.2f} | {f('flip'):.2f} | "
                   f"{np.median(per) if per else np.nan:.0f}（{len(per)}/{len(a)}）")
    return "\n".join(out)


def plot(res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = ["Yu Gothic", "Meiryo", "MS Gothic"]
    show = ["FINAL N=40", "wall_w N=40", "確かめ neighbor・赤 N=40", "FINAL N=1", "none N=1"]
    fig, axes = plt.subplots(len(show), 1, figsize=(6.5, 2.6 * len(show)))
    for ax, name in zip(axes, show):
        tr = np.asarray(next(r for r in res if r["name"] == name and r["seed"] == 0)["track"])[:200]
        ax.plot(tr[:, 0], tr[:, 1], lw=0.7, color="#4C72B0")
        c = np.linspace(0, np.pi, 50)
        ax.plot(np.r_[22.5 + 7.5 * np.sin(c), 7.5 - 7.5 * np.sin(c), 22.5], np.r_[7.5 * np.cos(c), -7.5 * np.cos(c), 7.5], color="k", lw=1.2)
        ax.set_aspect("equal"); ax.set_title(f"{name}：重心の通り道（seed 0、1000 ステップ、5 ステップごと）", fontsize=9)
        ax.set_xticks([0, 10, 20, 30]); ax.set_yticks([-5, 0, 5])
    fig.tight_layout(); fig.savefig(OUT_FIG, dpi=110); plt.close(fig)


if __name__ == "__main__":
    if "table" in sys.argv:
        res = json.loads(OUT.with_suffix(".json").read_text(encoding="utf-8"))
    else:
        jobs = sorted(((n, s) for n, (_, k, _) in CASES.items() for s in range(k)),
                      key=lambda j: -CASES[j[0]][2] * CASES[j[0]][0].get("N", 40))
        with ProcessPoolExecutor(max_workers=20) as ex:
            res = list(ex.map(run, jobs))
        OUT.with_suffix(".json").write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
    txt = table(res)
    OUT.with_suffix(".txt").write_text(txt + "\n", encoding="utf-8")
    print(txt)
    plot(res)
