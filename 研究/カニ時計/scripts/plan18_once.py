"""
plan18_once.py — 砂18：論文1版・θ で速度一致・once で、往復を遅くする値に戻す（12/7）

砂17 で once（式(10a) の b か b+π を N_W に入ったときだけ引く）は往復が規則的になったが、周期が 147（論文 278）と速すぎた。
砂10 で往復を遅くした値に戻す：R_M=2・3（論文1 図15・既定）× α=0.4・0.5（論文1 図11）。P=10・R_W=2（R_W は論文にない）。
比べるために random（毎ステップ引く、文面どおり）も同じ 4 通りで回す。容器 30×15・N=40、L=4・R_Nf=2、5 シード × 10000 ステップ。
測り方・表・図は砂10 の plan10_theta_random.py と同じ（往復の回数で数える周期、端に続けていた時間、7 ステップごとに平均）。

使い方（研究/カニ時計/ で）
    py -3.14 scripts/plan18_once.py          # 計算して data/plan18_once.json と fig/plan18_once.png
    py -3.14 scripts/plan18_once.py plot     # json から表と図だけ作り直す
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent                                   # 研究/カニ時計/
sys.path.insert(0, str(HERE))
import plan10_theta_random as p10  # noqa: E402

_Model = p10.CrabHourglassPaper1


def _model(_wd="random", wall_dir="random", **kw):
    """p10.run は wall_dir="random" を固定で渡すので、設定の _wd で置き換える"""
    return _Model(wall_dir=_wd, **kw)


p10.CrabHourglassPaper1 = _model
p10.BASE = dict(P=10, R_W=2.0)
p10.VARIANTS = [(f"{wd}・R_M={rm}・α={a}", dict(_wd=wd, R_M=rm, alpha=a))
                for wd in ("once", "random") for rm in (2, 3) for a in (0.4, 0.5)]
p10.OUT_JSON = ROOT / "data" / "plan18_once.json"
p10.OUT_FIG = ROOT / "fig" / "plan18_once.png"
p10.TITLE = "砂18：論文1版・θ で速度一致・P=10・R_W=2、容器 30×15・N=40（seed 0、論文1 図19 と同じ形）"

if __name__ == "__main__":
    if "plot" in sys.argv:
        results = json.loads(p10.OUT_JSON.read_text(encoding="utf-8"))
    else:
        with ProcessPoolExecutor() as ex:
            results = list(ex.map(p10.run, [(n, s) for n, _ in p10.VARIANTS for s in p10.SEEDS]))
        p10.OUT_JSON.write_text(json.dumps(results), encoding="utf-8")
    p10.table(results)
    # 図の題名は数値だけを書くので、_wd（文字列）は名前に入っている分で足りる
    p10.VARIANTS = [(n, {k: v for k, v in d.items() if k != "_wd"}) for n, d in p10.VARIANTS]
    p10.plot(results)
