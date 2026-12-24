"""
plan30_flow.py — 砂30：流れ図どおりの更新順（update="flow"、本体の計画R）を論文2版に足して比べる（12/8）

(1) 砂21 の物差し：update="flow" で 青・赤・緑 × L=6・4 × wall_dir random・weighted。
    容器 30×15・N=40・R_W=2・読み方 B。500 ステップ捨ててから 10 シード × 10000 ステップ。
    測り方は plan21_paper2_baseline.py の run と同じ（p21.JOBS・p21.CONDITIONS を差し替えて使う）。
    seq（今のモデル）の値は data/plan21_paper2_baseline.json から同じ条件を取り出して並べる。
(2) 砂29 の物差し：端と中央に分けたルール・群れと同じ向き・密度・先頭のルール（plan29_end_center.py の run）。
    flow の 緑・weighted・L=4（砂24 の基準と同じ条件）と、引数で足した設定。10 シード × 10000 ステップ。

使い方（研究/カニ時計/ で）
    py -3.14 scripts/plan30_flow.py                 # (1) を計算して data/plan30_flow.json、表と図
    py -3.14 scripts/plan30_flow.py table           # (1) を json から表と図だけ作り直す
    py -3.14 scripts/plan30_flow.py end [条件 L]    # (2)。例：end 赤 6（緑・L=4 は必ず入る）→ data/plan30_flow_end.json
    py -3.14 scripts/plan30_flow.py endtable        # (2) を json から表だけ作り直す
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent                                   # 研究/カニ時計/
sys.path.insert(0, str(HERE))
import plan21_paper2_baseline as p21  # noqa: E402
import plan29_end_center as p29  # noqa: E402

FLOW_CONDS = {f"{c}・flow": dict(p21.CONDITIONS[c], update="flow") for c in p21.CONDS}
JOBS = [(f"{c}・flow", L, wd) for c in p21.CONDS for L in p21.LS for wd in ("random", "weighted")]
OUT_JSON = ROOT / "data" / "plan30_flow.json"
OUT_END = ROOT / "data" / "plan30_flow_end.json"
OUT_FIG = ROOT / "fig" / "plan30_flow.png"


def _setup():
    p21.JOBS = JOBS
    p21.CONDITIONS = FLOW_CONDS                      # p21.run は CrabHourglassPaper2(..., **CONDITIONS[c]) で作る


def run(args):
    _setup()
    return p21.run(args)


def seq_rows():
    """砂21 の seq の結果から、同じ条件（wall_dir random・weighted）の行を取り出す"""
    res = json.loads(p21.OUT_JSON.read_text(encoding="utf-8"))
    p21.JOBS = [(c, L, wd) for c in p21.CONDS for L in p21.LS for wd in p21.WALL_DIRS]
    rows = p21.summarize(res)
    return {(r["cond"], r["L"], r["wall_dir"]): r for r in rows}


def table(rows):
    f = p21.fmt
    seq = seq_rows()
    print("論文1 図19：往復の周期 278、端に続けた時間 55 / 59 / 0.61、端に 3/4 以上 0.14、区画 0.34 / 0.26 / 0.41")
    print("目安：往復の周期 200〜350、端に続けた時間の中央値 30 以上、端に 3/4 以上 0.05 以上、中央 0.2〜0.3")
    print("条件 | L | wall_dir | 更新 | 往復の周期 中央値（範囲） | 端に続けた時間 平均/中央値/変動係数 | 端に3/4以上 | "
          "区画 左/中/右 | 最大の塊 | 動いた割合 | 目安")
    for r in rows:
        c = r["cond"].split("・")[0]
        for name, x in (("seq（砂21）", seq[(c, r["L"], r["wall_dir"])]), ("flow", r)):
            print(f"{c} | {r['L']:g} | {r['wall_dir']} | {name} | {f(x['period'])}（{f(x['pmin'])}〜{f(x['pmax'])}） | "
                  f"{f(x['dwell'])} / {f(x['med'])} / {f(x['cv'], '{:.2f}')} | {x['end75']:.2f} | "
                  f"{' / '.join(f'{v:.2f}' for v in x['mean'])} | {x['cluster']:.2f} | {x['moved']:.2f} | {p21.score(x)}/4")


def plot(results, rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = ["Yu Gothic", "MS Gothic", "sans-serif"]
    cols = ["#68c6f2", "#fa76ae", "#a9dc70"]
    fig, axes = plt.subplots(len(JOBS), 1, figsize=(10, 1.1 * len(JOBS)), sharex=True)
    for ax, i in zip(axes, range(len(JOBS))):
        r0 = next(r for r in results if r["i"] == i and r["seed"] == 0)
        rc = np.asarray(r0["rc"])
        t = p21.BURN + np.arange(len(rc))
        ax.stackplot(t, rc.T, colors=cols, step="post")
        ax.set_xlim(t[0], t[-1]); ax.set_ylim(0, 40); ax.set_yticks([0, 20, 40])
        c, L, wd = JOBS[i]
        ax.set_title(f"{c} L={L:g} {wd}：往復の周期 {p21.fmt(r0['period'])}（10 シードの中央値 {p21.fmt(rows[i]['period'])}）、"
                     f"中央 {rows[i]['mean'][1]:.2f}", fontsize=8)
    axes[-1].set_xlabel("ステップ")
    fig.suptitle("砂30：論文2版・流れ図どおりの更新順（seed 0、論文1 図19 と同じ形）", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.99))
    fig.savefig(OUT_FIG, dpi=90)
    print(f"図：{OUT_FIG.relative_to(ROOT)}")


# ---- (2) 砂29 の物差し ----
def _setup_end(extra):
    p29.SETTINGS = [("緑・flow・L=4", dict(p21.CONDITIONS["緑"], L=4.0, update="flow"))] + extra
    p29.COMMON = dict(R_W=2.0, wall_dir="weighted")


def run_end(args):
    extra, j, seed = args
    _setup_end(extra)
    return p29.run((j, seed))


if __name__ == "__main__":
    if sys.argv[1:2] in (["end"], ["endtable"]):
        if sys.argv[1] == "end":
            extra = []
            if len(sys.argv) >= 4:
                c, L = sys.argv[2], float(sys.argv[3])
                extra = [(f"{c}・flow・L={L:g}", dict(p21.CONDITIONS[c], L=L, update="flow"))]
            _setup_end(extra)
            jobs = [(extra, j, s) for j in range(len(p29.SETTINGS)) for s in p29.SEEDS]
            with ProcessPoolExecutor() as ex:
                results = list(ex.map(run_end, jobs))
            OUT_END.write_text(json.dumps(dict(extra=extra, results=results), ensure_ascii=False), encoding="utf-8")
        else:
            d = json.loads(OUT_END.read_text(encoding="utf-8"))
            extra, results = [tuple(e) for e in d["extra"]], d["results"]
        _setup_end(extra)
        p29.table(results)
        sys.exit()
    if "table" in sys.argv:
        results = json.loads(OUT_JSON.read_text(encoding="utf-8"))
    else:
        with ProcessPoolExecutor() as ex:
            results = list(ex.map(run, [(i, s) for i in range(len(JOBS)) for s in p21.SEEDS], chunksize=2))
        OUT_JSON.write_text(json.dumps(results), encoding="utf-8")
    _setup()
    rows = p21.summarize(results)
    table(rows)
    plot(results, rows)
