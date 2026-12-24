"""
plan36_wall_w.py — 砂36：向きの更新（式(13)）に、元の基本ベクトルを残したまま壁の接線の重みを足す（12/21）

model/hourglass_paper2.py の wall_w（12/21 に足した）：壁の近くの個体は q = V_u + ω·v_u + ω_w·t。
ω_w は式(13) にもともとある重み 1（V_u）と 5（ω）。選び方は weighted・nearest。比べる用に今の B（weighted）と none。
容器 30×15・N=40・R_W=2・seq、緑・L=4。500 ステップ捨ててから 10 シード × 10000 ステップ。測り方は plan33_red.py の measure。

使い方（研究/カニ時計/ で）
    py -3.14 scripts/plan36_wall_w.py          # 計算して data/plan36_wall_w.json、表と図
    py -3.14 scripts/plan36_wall_w.py table    # json から表と図だけ作り直す
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import plan33_red as p33  # noqa: E402

JOBS = ([dict(cond="緑", L=4.0, wall_dir="weighted", wall_w=None), dict(cond="緑", L=4.0, wall_dir="none", wall_w=None)]
        + [dict(cond="緑", L=4.0, wall_dir=wd, wall_w=w) for wd in ("weighted", "nearest") for w in (1.0, 5.0)])
OUT_JSON = ROOT / "data" / "plan36_wall_w.json"
OUT_FIG = ROOT / "fig" / "plan36_wall_w.png"

_label = p33.label


def label(job):
    s = _label(job)
    if job["wall_dir"] == "weighted" and job.get("wall_w") is None:
        s += "（今の B）"
    if job.get("wall_w") is not None:
        s += f" ω_w={job['wall_w']:g}"
    return s


p33.label = label


def run(args):
    i, seed = args
    job = JOBS[i]
    m = p33.CrabHourglassPaper2(seed=seed, L=job["L"], wall_dir=job["wall_dir"], wall_w=job["wall_w"],
                                **p33.CONDITIONS[job["cond"]])
    out = p33.measure(m, seed)
    out["i"] = i
    return out


if __name__ == "__main__":
    p33.main(JOBS, run, OUT_JSON, OUT_FIG)
