"""
plan16_combine.py — 砂16：論文1版・θ で速度一致・random で、R_M=2 に近づいた値を組み合わせる（12/7）

砂10 で1つずつ変えたうち一番近かった R_M=2（論文1 図15）を基準に、P=10・30 × α=0.4・0.5（論文1 図11 の値）。
R_W は論文にないので 2 のまま（R_W=3 は速くなりすぎた）。容器 30×15・N=40、L=4・R_Nf=2、5 シード × 10000 ステップ。
測り方・表・図は砂10 の plan10_theta_random.py と同じ（往復の回数で数える周期、端に続けていた時間、7 ステップごとに平均）。

使い方（研究/カニ時計/ で）
    py -3.14 scripts/plan16_combine.py          # 計算して data/plan16_combine.json と fig/plan16_combine.png
    py -3.14 scripts/plan16_combine.py plot     # json から表と図だけ作り直す
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent                                   # 研究/カニ時計/
sys.path.insert(0, str(HERE))
import plan10_theta_random as p10  # noqa: E402

p10.BASE = dict(P=10, alpha=0.4, R_M=2, R_W=2.0)
p10.VARIANTS = [("R_M=2", {}), ("R_M=2・P=30", dict(P=30)), ("R_M=2・α=0.5", dict(alpha=0.5)),
                ("R_M=2・P=30・α=0.5", dict(P=30, alpha=0.5))]
p10.OUT_JSON = ROOT / "data" / "plan16_combine.json"
p10.OUT_FIG = ROOT / "fig" / "plan16_combine.png"
p10.TITLE = "砂16：論文1版・θ で速度一致・random・R_M=2、容器 30×15・N=40（seed 0、論文1 図19 と同じ形）"

if __name__ == "__main__":
    if "plot" in sys.argv:
        results = json.loads(p10.OUT_JSON.read_text(encoding="utf-8"))
    else:
        with ProcessPoolExecutor() as ex:
            results = list(ex.map(p10.run, [(n, s) for n, _ in p10.VARIANTS for s in p10.SEEDS]))
        p10.OUT_JSON.write_text(json.dumps(results), encoding="utf-8")
    p10.table(results)
    p10.plot(results)
