"""
plan27_final.py — 砂27：決めた設定（FINAL：A・weighted・緑・L=4）で論文1・論文3 の図を作り、安定性を測る（12/25）

(1) 図：測り方と図の形は砂38（plan38_reproduce.py）と同じ。A だけ計算し、B は砂38 の結果（data/plan38_reproduce.json）を並べる
(2) 安定性：測り方は砂40（plan40_stable.py）と同じ（20 シード × 6000 ステップ、t=0 から）。ほかの設定は砂40 の結果を並べる

使い方（研究/カニ時計/ で）
    py -3.14 scripts/plan27_final.py          # 計算して data/plan27_final.json・.txt と図
    py -3.14 scripts/plan27_final.py table    # json から表と図だけ作り直す
出力：fig/plan27_p1_fig18_A.png・_B.png・plan27_p1_fig19.png・plan27_p3_fig2_A.png・_B.png・plan27_p3_fig3.png〜fig6.png
"""
import contextlib
import io
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import plan38_reproduce as p38  # noqa: E402
import plan40_stable as p40  # noqa: E402
from hourglass_paper2 import FINAL  # noqa: E402

A_KW = {k: FINAL[k] for k in ("wall_mode", "wall_dir")}      # 緑・L=4 は plan38・plan40 の run が渡す
assert FINAL["L"] == 4.0 and all(FINAL[k] == v for k, v in p38.CONDITIONS["緑"].items())
p38.READS = {"A": ("決めた設定 A（weighted）", A_KW), "B": ("前の基準 B（weighted）", dict(wall_dir="weighted"))}
p38.PRE, p38.SUF = "plan27", {"A": "A", "B": "B"}
P40_OLD = dict(p40.CANDS)
p40.CANDS = {"A weighted（FINAL）": A_KW, **P40_OLD}
p40.OUT_TXT = ROOT / "data" / "plan27_stable.txt"
OUT_JSON = ROOT / "data" / "plan27_final.json"
OUT_TXT = ROOT / "data" / "plan27_final.txt"


def run(job):
    kind, args = job
    return p38.run(args) if kind == "fig" else p40.run(args)


if __name__ == "__main__":
    if "table" in sys.argv:
        data = json.loads(OUT_JSON.read_text(encoding="utf-8"))
    else:
        jobs = [("fig", ("A", N, s)) for N in p38.NS for s in p38.SEEDS]
        jobs += [("stable", ("A weighted（FINAL）", s)) for s in p40.SEEDS]
        with ProcessPoolExecutor() as ex:
            res = list(ex.map(run, jobs))
        nf = len(p38.NS) * len(p38.SEEDS)
        data = dict(fig=res[:nf], stable=res[nf:])
        OUT_JSON.write_text(json.dumps(data, ensure_ascii=False, default=float), encoding="utf-8")
    old = [r for r in json.loads((ROOT / "data" / "plan38_reproduce.json").read_text(encoding="utf-8")) if r["read"] == "B"]
    results = data["fig"] + old
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        p38.table(results)
        p40.table(data["stable"] + json.loads((ROOT / "data" / "plan40_stable.json").read_text(encoding="utf-8")))
    p40.OUT_TXT.unlink()                                      # 安定性の表も 1 つのファイルにまとめる
    OUT_TXT.write_text(buf.getvalue(), encoding="utf-8")
    print(buf.getvalue())
    p38.plots(results)
