"""計画W（11/29）：θ で速度一致する版（式(8) の記号どおり）を詰める。
計画V で、θ で速度一致すると動画の「塊が合わさる」と論文1 の「P によらない・密度が高い」は出たが、
α による整列度の下がり方がゆるかった（α=0.6 で 0.34〜0.37、図11 は 0.10）。動画では塊の数が少なく、留まる個体がいない。
論文に根拠のある「θ を揺らす」「留まる」読み方を足して比べる。どれも α そのまま・round・sequential・人気度は遷移の本数。
  θ で速度一致                : 計画V と同じ
  θ・R(M)=2                   : 速度一致の半径を図9・図15 の値に
  θ・自分の移動で θ を更新     : 論文1 は「Gunji 2012・Murakami 2017 のモデルは速度一致がないほかは同じ」と書く。
                                そこで論文2 の式(12)(13)（θ ← 自分の移動 V_u + ω·基本ベクトル、ω=5）で θ を更新してから、
                                式(8) の速度一致をする
  θ・自分の票を数えない        : 計画U の留まり方（自分のサイトの人気度から自分の票を引く）
  θ・1個体1票・留まりあり      : 計画U・V の留まり方
  θ・移動で更新・自分の票を数えない : 2つの組み合わせ
(1) 論文1 の条件（N=100・S=50）：P=2・10・30 × α=0.3〜0.9 × 3シード、900 ステップ（t=300〜900 の平均）
(2) 動画の条件（S=100・N=200・P=10）：α=0.5・0.7・0.9 × 2シード、planV_merge.py と同じ測り方
使い方: python planW_theta.py   出力は ../../report_data/planW_theta.json
"""
import os, sys, json, collections
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
HERE = Path(__file__).resolve().parents[1]  # report_scripts/（12/10 に下のフォルダへ移した）
sys.path.insert(0, str(HERE.parents[1]))          # 研究/
sys.path[0:0] = [os.path.join(HERE, d) for d in ("論文1", "論文2", "共通", "old")]  # ほかのスクリプトを import するため
from model.MAM_paper1 import CrabSwarmPaper1, polarization1, density_grid  # noqa: E402
from planT_video_model import metrics  # noqa: E402
from planU_stay import Stay  # noqa: E402
from planV_merge import biggest  # noqa: E402

THETA = dict(alpha_scale=1, int_mode="round", ma_rule="sequential", vm_source="theta", popularity="transition")
OMEGA = 5.0


def own_move_update(m):
    """論文2 の式(12)(13)（ω は基本ベクトル側、論文2 のベストと同じ）：q = V_u + ω·(cosθ, sinθ)、θ ← angle(q)"""
    d = m.last_displacement.astype(float)
    n = np.linalg.norm(d, axis=1)
    u = np.zeros_like(d); u[n > 0] = d[n > 0] / n[n > 0, None]
    q = u + OMEGA * np.stack([np.cos(m.theta), np.sin(m.theta)], axis=1)
    m.theta = np.arctan2(q[:, 1], q[:, 0])


class OwnP1(CrabSwarmPaper1):
    def _velocity_matching(self):
        own_move_update(self); super()._velocity_matching()


class OwnStay(Stay):
    def _velocity_matching(self):
        own_move_update(self); super()._velocity_matching()


VARS = {
    "θ で速度一致":                     lambda **b: CrabSwarmPaper1(**THETA, **b),
    "θ・R(M)=2":                        lambda **b: CrabSwarmPaper1(**THETA, R_M=2, **b),
    "θ・自分の移動で θ を更新":         lambda **b: OwnP1(**THETA, **b),
    "θ・自分の票を数えない":            lambda **b: Stay(True, True, True, **THETA, **b),
    "θ・1個体1票・留まりあり":          lambda **b: Stay(True, True, False, **dict(THETA, popularity="individual"), **b),
    "θ・移動で更新・自分の票を数えない": lambda **b: OwnStay(True, True, True, **THETA, **b),
}


def run_paper(job):
    var, P, alpha, seed = job
    m = VARS[var](N=100, S=50, L=4.0, P=P, alpha=alpha, seed=seed)
    pol, d25, stay, big = [], [], [], []
    for t in range(900):
        m.step()
        if t < 300: continue
        pol.append(polarization1(m.last_displacement, 4.0)); d25.append(density_grid(m.position, 50, 25))
        stay.append(float((np.abs(m.last_displacement).sum(1) == 0).mean()))
        if t % 20 == 0: big.append(biggest(m.position, 50) / 100)
    return dict(cond="論文1", var=var, P=P, alpha=alpha, seed=seed, pol=float(np.mean(pol)), d25=float(np.mean(d25)),
                stay=float(np.mean(stay)), big=float(np.mean(big)))


def run_video(job):
    var, alpha, seed = job
    m = VARS[var](N=200, S=100, L=4.0, P=10, alpha=alpha, seed=seed)
    marks = {130: [], 680: [], 1220: []}
    for t in range(1, 1261):
        prev = m.position.copy(); m.step()
        for t0 in marks:
            if t0 <= t < t0 + 40:
                marks[t0].append(metrics(prev, m.position.copy(), m.last_displacement.astype(float)))
    seg = []
    for t0, ms in marks.items():
        iso = np.concatenate([x[1] for x in ms])
        seg.append(dict(t0=t0, pol=round(float(np.mean([x[0] for x in ms])), 3),
                        stayIso=round(float((iso == 0).mean()), 3) if len(iso) else None,
                        clusters=int(np.mean([x[3] for x in ms])), big=int(np.mean([x[4][0] for x in ms]))))
    return dict(cond="動画", var=var, alpha=alpha, seed=seed, seg=seg)


if __name__ == "__main__":
    AL = (0.3, 0.4, 0.5, 0.6, 0.7, 0.9)
    jp = [(v, P, a, s) for v in VARS for P in (2, 10, 30) for a in AL for s in range(3)]
    jv = [(v, a, s) for v in VARS for a in (0.5, 0.7, 0.9) for s in range(2)]
    with ProcessPoolExecutor() as ex:
        rv = list(ex.map(run_video, jv))
        rp = list(ex.map(run_paper, jp, chunksize=3))
    (HERE.parent / "report_data" / "planW_theta.json").write_text(json.dumps(rp + rv, ensure_ascii=False, indent=1), encoding="utf-8")
    g = collections.defaultdict(list)
    for r in rp: g[(r["var"], r["P"])].append(r)
    print("論文 図11：整列度 α=0.3〜0.6 で 0.53/0.30/0.13/0.10、密度 0.8〜0.9")
    for (v, P), rs in g.items():
        q = lambda key: "/".join(f"{np.mean([r[key] for r in rs if r['alpha'] == a]):.2f}" for a in AL)
        print(f"{v} P={P}: 整列度 {q('pol')}  密度 {q('d25')}  留まる {q('stay')}  一番大きい塊 {q('big')}")
    print("動画 P=10：整列度 0.14〜0.18、塊 55 → 41 → 39、一番大きい塊 46 → 75 → 110、離れた個体の留まる 7〜9%")
    g = collections.defaultdict(list)
    for r in rv: g[(r["var"], r["alpha"])].append(r)
    for (v, a), rs in g.items():
        segs = list(zip(*[r["seg"] for r in rs]))
        f = lambda key: " → ".join(str(round(np.mean([x[key] for x in s]))) for s in segs)
        si = [x["stayIso"] for s in segs for x in s if x["stayIso"] is not None]
        print(f"{v} α={a}: 整列度 {np.mean([x['pol'] for s in segs for x in s]):.2f}  塊 {f('clusters')}  一番大きい {f('big')}  "
              f"留まる {np.mean(si) if si else float('nan'):.2f}")
