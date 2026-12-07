"""ゼミ資料（make_slides_seminar.py）のための、モデルのしくみの図を作る。出力は ./img/sem_*.png
図は 検証/report_scripts/make_paper2_best_html.py（論文2 のベストのモデルの説明ページ）と同じものを、PNG で書き出す。
モデルは model/MAM_basic_paper2_best.py（seed 0）。1分ほどかかる。
"""
import base64
import importlib.util
import os

HERE = os.path.dirname(os.path.abspath(__file__))
KEN = os.path.dirname(HERE)
SRC = os.path.join(KEN, "検証", "report_scripts", "make_paper2_best_html.py")
OUT = os.path.join(HERE, "img")

spec = importlib.util.spec_from_file_location("best_html", SRC)
bh = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bh)


def save(name, uri):
    with open(os.path.join(OUT, f"sem_{name}.png"), "wb") as f:
        f.write(base64.b64decode(uri.split(",", 1)[1]))
    print("saved", name)


res = bh.run_all()
save("fan", bh.fig_fan())                 # 可能的遷移の扇（3条件）
save("one_step", bh.fig_one_step(res))    # 人気度と、ルールごとの移動
save("theta", bh.fig_theta())             # 式(13) の向きの更新
save("snap", bh.fig_snapshots(res))       # 3条件のスナップショット
