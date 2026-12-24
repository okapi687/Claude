"""
plan39_transitions.py — 砂39：個体がどの遷移で動いているかを確かめる（12/21）

前回のゼミの議事録「どの遷移で移動しているかを確認する」から。
緑（P=40・α=0.5）・L=4・30×15・N=40・R_W=2・seq、今の基準 B（weighted）と wall_w（ω_w=1・nearest）。
500 ステップ捨ててから 10 シード × 10000 ステップ。

個体 × ステップごとに測って、「集団の位置が端 / 中央の区画」×「壁の近く（N_W に壁がある）/ 内側」に分けて平均する
  ルール：相互予期 / 追従 / 自由移動 / 留まる の割合
  i=0：動いた先が可能的遷移 i=0（基本ベクトルそのもの、η=1・ξ=0）に当たる割合（相互予期で動いた個体のうち）
  だれかの i=0：動いた先が、だれか（自分も含む）の i=0 の行き先に当たる割合（相互予期で動いた個体のうち）
  票：動いた先の人気度 ζ（相互予期で動いた個体）
  長さ：移動の長さ |d|（動いた個体）、L の半分未満の割合
  ずれ：移動の向きと、動く前の θ とのずれ |Δ|（度）
  群れと同じ向き：長さ方向（x）の移動が、全員の平均の x の移動と同じ符号の割合（x に動いた個体のうち）
  接線：壁の近くの個体で、移動の向きと一番近い壁の接線の軸とのずれ（度、0 なら壁沿い、90 なら壁に垂直）
  θ のそろい方：その区画にいる時間の、全員の θ の単位ベクトルの平均の長さ

使い方（研究/カニ時計/ で）
    py -3.14 scripts/plan39_transitions.py          # 計算して data/plan39_transitions.json と表
    py -3.14 scripts/plan39_transitions.py table    # json から表だけ作り直す
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "model"))
from hourglass_paper2 import CrabHourglassPaper2, CONDITIONS  # noqa: E402

BURN, T = 500, 10000
SEEDS = range(10)
READS = {"B": dict(wall_dir="weighted"), "wall_w": dict(wall_dir="nearest", wall_w=1.0)}
GROUPS = [(g, w) for g in ("端", "中央") for w in ("壁の近く", "内側")]
KEYS = ["n", "anyi0", "base0", "r0", "r1", "r2", "r3", "ma", "i0", "votes", "mv", "len", "short", "dang", "nx", "withg", "nw", "tang"]
OUT_JSON = ROOT / "data" / "plan39_transitions.json"
OUT_TXT = ROOT / "data" / "plan39_transitions.txt"


def angdiff(a, b):
    return np.abs((a - b + np.pi) % (2 * np.pi) - np.pi)


def run(args):
    read, seed = args
    m = CrabHourglassPaper2(seed=seed, L=4.0, **READS[read], **CONDITIONS["緑"])
    Lx = m.x1 - m.x0
    acc = {f"{g}|{w}": dict.fromkeys(KEYS, 0.0) for g, w in GROUPS}
    pol = {"端": [], "中央": []}
    for t in range(BURN + T):
        th0 = m.theta.copy()
        near0 = m.near_wall.copy()
        p0 = m.position.copy()
        occ0 = m.occupancy.copy()
        m.step()
        if t < BURN:
            continue
        pos = m.position
        d = pos - p0
        X = float(np.median(pos[:, 0]))
        g = "中央" if m.x0 + Lx / 3 < X < m.x0 + 2 * Lx / 3 else "端"
        pol[g].append(float(np.abs(np.exp(1j * th0).mean())))
        z = m._compute_popularity(m.last_targets)
        hit0 = np.all(m.last_targets[:, 0, :] == pos, axis=1)
        i0set = set(map(tuple, m.last_targets[:, 0, :].tolist()))          # だれかの i=0 の行き先
        moved = np.abs(d).sum(1) > 0
        ln = np.hypot(d[:, 0], d[:, 1])
        ang = np.arctan2(d[:, 1], d[:, 0])
        gx = np.sign(d[:, 0].mean())
        for k in range(m.N):
            w = "壁の近く" if near0[k] else "内側"
            a = acc[f"{g}|{w}"]
            a["n"] += 1
            a["r" + str(int(m.last_rule[k]))] += 1
            if m.last_rule[k] == 0:
                a["ma"] += 1
                a["i0"] += hit0[k]
                a["votes"] += z[pos[k, 0], pos[k, 1]]
                a["anyi0"] += (int(pos[k, 0]), int(pos[k, 1])) in i0set
                cs = {tuple(c) for c in m.last_targets[k].tolist() if tuple(c) != tuple(p0[k].tolist()) and not occ0[c[0], c[1]] >= 0}
                a["base0"] += (len(cs & i0set) / len(cs)) if cs else 0.0     # 自分の空いた候補から1つでたらめに選んだときの見込み
            if moved[k]:
                a["mv"] += 1
                a["len"] += ln[k]
                a["short"] += ln[k] < m.L / 2
                a["dang"] += np.degrees(angdiff(ang[k], th0[k]))
                if d[k, 0] != 0 and gx != 0:
                    a["nx"] += 1
                    a["withg"] += np.sign(d[k, 0]) == gx
                if near0[k]:
                    tg = m._nearest_tangents.get((int(p0[k, 0]), int(p0[k, 1])))
                    if tg is not None:
                        dv = np.min(np.minimum(angdiff(ang[k], tg), angdiff(ang[k], tg + np.pi)))
                        a["nw"] += 1
                        a["tang"] += np.degrees(dv)
    return dict(read=read, seed=seed, acc=acc, pol={g: float(np.mean(v)) if v else np.nan for g, v in pol.items()},
                frac={g: len(v) / T for g, v in pol.items()})


def table(res):
    lines = ["砂39：どの遷移で動いているか（緑・L=4・30×15・N=40、10 シード × 10000 ステップ）",
             "読み方 | 集団の位置 | 個体の場所 | 個体の割合 | 相互予期/追従/自由移動/留まる | i=0 に当たる（だれかの i=0 / でたらめに選んだ見込み） | 票の数 | 移動の長さ（L/2 未満） | θ とのずれ（度） | 群れと同じ x 向き | 接線とのずれ（度） | θ のそろい方"]
    for read in READS:
        rs = [r for r in res if r["read"] == read]
        tot = {key: {k: sum(r["acc"][key][k] for r in rs) for k in KEYS} for key in rs[0]["acc"]}
        for g, w in GROUPS:
            a = tot[f"{g}|{w}"]
            n_g = sum(tot[f"{g}|{x}"]["n"] for x in ("壁の近く", "内側"))
            sh = a["n"] / n_g if n_g else np.nan
            div = lambda x, y: x / y if y else np.nan  # noqa: E731
            rules = "/".join(f"{div(a['r' + str(i)], a['n']):.2f}" for i in range(4))
            tang = f"{div(a['tang'], a['nw']):.0f}" if a["nw"] else "—"
            p = np.mean([r["pol"][g] for r in rs])
            lines.append(f"{read} | {g} | {w} | {sh:.2f} | {rules} | {div(a['i0'], a['ma']):.2f}（{div(a['anyi0'], a['ma']):.2f} / {div(a['base0'], a['ma']):.2f}） | {div(a['votes'], a['ma']):.1f} | "
                         f"{div(a['len'], a['mv']):.2f}（{div(a['short'], a['mv']):.2f}） | {div(a['dang'], a['mv']):.0f} | "
                         f"{div(a['withg'], a['nx']):.2f} | {tang} | {p:.2f}")
    txt = "\n".join(lines)
    OUT_TXT.write_text(txt + "\n", encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "table":
        res = json.loads(OUT_JSON.read_text(encoding="utf-8"))
    else:
        jobs = [(r, s) for r in READS for s in SEEDS]
        with ProcessPoolExecutor() as ex:
            res = list(ex.map(run, jobs))
        OUT_JSON.write_text(json.dumps(res, ensure_ascii=False, default=float), encoding="utf-8")
    table(res)
