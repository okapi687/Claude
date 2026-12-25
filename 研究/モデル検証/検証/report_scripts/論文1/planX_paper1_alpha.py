"""計画X（11/30）：論文1 の今の一番よい版で、α 1倍と α 2倍を同じ条件で比べる（先生への報告スライド用）。
前の比較（2.5 節・fig12・fig13）は古い版（基本ベクトルで速度一致・1個体1票）だったので、今の一番よい版で作り直す。
  α 1倍 : α そのまま・round・sequential・移動で速度一致・人気度は遷移の本数（今の一番よい版）
  α 2倍 : 上と同じで、ξ の範囲だけ [−2απ, 2απ]（論文2 のベストと同じ読み方）
(1) 図11：P=10・30 × α=0.3〜0.9 × 5シード、900 ステップ。整列度・密度（Ls=25）を t=300〜900 で平均
(2) 図8：P=1・2・5・10・20 × α=0.3・0.5・0.7・0.9、seed 0、600 ステップ。最後の 10 ステップの位置を保存
(3) 引数 psweep：図11 と同じ形（横軸 内部の揺らぎ＝P/30）。P=1〜30 × α=0.3〜0.6 × 3シード、900 ステップ
使い方: python planX_paper1_alpha.py   出力は ../../report_data/planX_paper1_alpha.json と planX_grid.npz
        python planX_paper1_alpha.py psweep   出力は ../../report_data/planX_psweep.json
"""
import sys, json, collections
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
HERE = Path(__file__).resolve().parents[1]  # report_scripts/（12/10 に下のフォルダへ移した）
sys.path.insert(0, str(HERE.parents[1]))          # 研究/
from model.MAM_paper1 import CrabSwarmPaper1, polarization1, density_grid  # noqa: E402

BEST = dict(int_mode="round", ma_rule="sequential", vm_source="disp", popularity="transition")
SCALES = {"α 1倍": 1, "α 2倍": 2}


def run_fig11(job):
    name, P, alpha, seed = job
    m = CrabSwarmPaper1(N=100, S=50, L=4.0, P=P, alpha=alpha, seed=seed, alpha_scale=SCALES[name], **BEST)
    pol, d25 = [], []
    for t in range(900):
        m.step()
        if t < 300: continue
        pol.append(polarization1(m.last_displacement, 4.0)); d25.append(density_grid(m.position, 50, 25))
    return dict(var=name, P=P, alpha=alpha, seed=seed, pol=float(np.mean(pol)), d25=float(np.mean(d25)))


def run_grid(job):
    name, P, alpha = job
    m = CrabSwarmPaper1(N=100, S=50, L=4.0, P=P, alpha=alpha, seed=0, alpha_scale=SCALES[name], **BEST)
    tr = []
    for t in range(600):
        m.step()
        if t >= 590: tr.append(m.position.copy())
    return (name, P, alpha), np.array(tr)


PS = (1, 2, 3, 4, 5, 7, 10, 15, 20, 25, 30)


def main_psweep():
    """(3) 図11 と同じ形：α=0.3〜0.6 ごとに、横軸 内部の揺らぎ（P/30）で整列度・密度。P=1〜30 × 3シード"""
    jobs = [(v, P, a, s) for v in SCALES for P in PS for a in (0.3, 0.4, 0.5, 0.6) for s in range(3)]
    with ProcessPoolExecutor() as ex:
        res = list(ex.map(run_fig11, jobs, chunksize=2))
    (HERE.parent / "report_data" / "planX_psweep.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print("saved", len(res))


if __name__ == "__main__" and sys.argv[1:] == ["psweep"]:
    main_psweep()
elif __name__ == "__main__":
    AL = (0.3, 0.4, 0.5, 0.6, 0.7, 0.9)
    j11 = [(v, P, a, s) for v in SCALES for P in (10, 30) for a in AL for s in range(5)]
    jg = [(v, P, a) for v in SCALES for P in (1, 2, 5, 10, 20) for a in (0.3, 0.5, 0.7, 0.9)]
    with ProcessPoolExecutor() as ex:
        r11 = list(ex.map(run_fig11, j11, chunksize=2))
        rg = list(ex.map(run_grid, jg))
    out = HERE.parent / "report_data"
    (out / "planX_paper1_alpha.json").write_text(json.dumps(r11, ensure_ascii=False, indent=1), encoding="utf-8")
    np.savez_compressed(out / "planX_grid.npz", **{f"{v}|{P}|{a}": tr for (v, P, a), tr in rg})
    g = collections.defaultdict(list)
    for r in r11: g[(r["var"], r["P"])].append(r)
    print("論文 図11：整列度 α=0.3〜0.6 で 0.53/0.30/0.13/0.10、密度 0.8〜0.9")
    for (v, P), rs in g.items():
        q = lambda key: "/".join(f"{np.mean([r[key] for r in rs if r['alpha'] == a]):.2f}" for a in AL)
        print(f"{v} P={P}: 整列度 {q('pol')}  密度 {q('d25')}")
