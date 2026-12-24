"""
plan35_c_up.py — 砂35：水たまりを渡る式(9)（ζ ≥ c、c は 2 より大きい整数）を容器の中央の区画に当てはめる（12/19）

model/hourglass_paper2.py の c_up（12/19 に足した）：中央の区画（長さの 1/3〜2/3）のサイトは、人気度が c_up に
届かなければ相互予期の行き先にしない。c_up は 3（式(9) の条件の一番小さい整数）と 4（次の整数）。
容器 30×15・N=40・R_W=2・B・seq、緑・L=4・weighted と 赤・L=6・weighted × c_up なし・3・4（6 通り）。
500 ステップ捨ててから 10 シード × 10000 ステップ。測り方は plan33_red.py の measure。

使い方（研究/カニ時計/ で）
    py -3.14 scripts/plan35_c_up.py          # 計算して data/plan35_c_up.json、表と図
    py -3.14 scripts/plan35_c_up.py table    # json から表と図だけ作り直す
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import plan33_red as p33  # noqa: E402

JOBS = [dict(cond=c, L=L, wall_dir="weighted", c_up=cu) for c, L in (("緑", 4.0), ("赤", 6.0)) for cu in (None, 3, 4)]
OUT_JSON = ROOT / "data" / "plan35_c_up.json"
OUT_FIG = ROOT / "fig" / "plan35_c_up.png"


def run(args):
    i, seed = args
    out = p33.measure(p33.make(JOBS[i], seed), seed)
    out["i"] = i
    return out


if __name__ == "__main__":
    p33.main(JOBS, run, OUT_JSON, OUT_FIG)
