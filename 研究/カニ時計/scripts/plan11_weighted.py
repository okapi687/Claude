"""
plan11_weighted.py — 砂11：論文1版・θ で速度一致で、b と b+π の選び方を変える（12/7）

wall_dir=random（文面どおり）・weighted（今の θ に近いほうが選ばれやすいランダム、砂11 で足した）・nearest（近いほうを必ず）。
設定は砂12・砂13 と同じ：model/hourglass_paper1.py、vm_source="theta"、R_M=2・P=10・α=0.5・R_W=2、容器 30×15・N=40。
5 シード × 10000 ステップ（500 ステップ捨てる）。
  1. 往復：砂10 の plan10_theta_random.py と同じ測り方・表・図（fig/plan11_weighted.png）
  2. 回り方：砂13 の plan13_rotation.py と同じ測り方（中央を通るごとの向き、個体ごとの回る向きの指標 R）

使い方（研究/カニ時計/ で）
    py -3.14 scripts/plan11_weighted.py          # 計算して data/plan11_weighted.json と fig/plan11_weighted.png
    py -3.14 scripts/plan11_weighted.py plot     # json から表と図だけ作り直す
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent                                   # 研究/カニ時計/
sys.path.insert(0, str(HERE))
import plan10_theta_random as p10  # noqa: E402
import plan13_rotation as p13  # noqa: E402

WALL_DIRS = ["random", "weighted", "nearest"]
_Model = p10.CrabHourglassPaper1


def _model(_wd="random", wall_dir="random", **kw):
    """p10.run は wall_dir="random" を固定で渡すので、設定の _wd で置き換える"""
    return _Model(wall_dir=_wd, **kw)


p10.CrabHourglassPaper1 = _model
p10.BASE = dict(P=10, alpha=0.5, R_M=2, R_W=2.0)
p10.VARIANTS = [(wd, dict(_wd=wd)) for wd in WALL_DIRS]
p10.OUT_FIG = ROOT / "fig" / "plan11_weighted.png"
p10.TITLE = "砂11：論文1版・θ で速度一致・R_M=2・P=10・α=0.5、容器 30×15・N=40（seed 0、論文1 図19 と同じ形）"
p13.WALL_DIRS, p13.SEEDS, p13.BURN, p13.T = WALL_DIRS, p10.SEEDS, p10.BURN, p10.T
OUT_JSON = ROOT / "data" / "plan11_weighted.json"

if __name__ == "__main__":
    if "plot" in sys.argv:
        d = json.loads(OUT_JSON.read_text(encoding="utf-8"))
    else:
        with ProcessPoolExecutor() as ex:
            osc = list(ex.map(p10.run, [(n, s) for n, _ in p10.VARIANTS for s in p10.SEEDS]))
            rot = list(ex.map(p13.run, [(wd, s) for wd in WALL_DIRS for s in p10.SEEDS]))
        d = dict(osc=osc, rot=rot)
        OUT_JSON.write_text(json.dumps(d), encoding="utf-8")
    print("1. 往復")
    p10.table(d["osc"])
    print("2. 回り方")
    p13.table(d["rot"])
    p10.VARIANTS = [(n, {}) for n, _ in p10.VARIANTS]          # 図の題名には数値だけを書く
    p10.plot(d["osc"])
