"""
hourglass_body.py — 体長の異なる個体を混ぜるカニ時計のモデル（作業用、12/25 に用意した）

まだ何も変えていない。今は CrabHourglassPaper2（カニ時計の論文2版）とまったく同じ動きをする。
体長の異なる個体の処理は、計画（体長/計画.md の「体N」）を決めてから、このファイルに書く。
土台のモデル（研究/カニ時計/model/hourglass_paper2.py）は書き換えない。

使い方（研究/ で）： py -3.14 体長/model/hourglass_body.py     今のモデルと同じ軌跡かを確かめる
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "カニ時計" / "model"))     # 研究/カニ時計/model/
from hourglass_paper2 import FINAL, CrabHourglassPaper2  # noqa: E402


class CrabHourglassBody(CrabHourglassPaper2):
    """体長の異なる個体を混ぜるカニ時計（まだ CrabHourglassPaper2 のまま）"""


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    a, b = CrabHourglassPaper2(seed=0, **FINAL), CrabHourglassBody(seed=0, **FINAL)
    same = np.array_equal(a.run(500, record_history=True), b.run(500, record_history=True))
    print(f"CrabHourglassPaper2 と同じ軌跡 = {same}")
