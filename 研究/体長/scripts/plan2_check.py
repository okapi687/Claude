"""
plan2_check.py — 体2 の結果の確かめ（12/25）
  1. 往復の周期を、区画も「半分以上」も使わずに出す：集団の位置（全個体の体の中心の平均）の自己相関の、最初の谷のあとの山
     別に、集団の位置（中央値）が真ん中をはさんで ±3 サイトを越えた回数でも数える（群れの長さが違っても境目は同じ）
  2. 端を出る時刻の差の偏り：実際には差がない「印」を付けて同じ測り方をする（小さいカニだけから 10 匹を選ぶ）
使い方（研究/ で）： py -3.14 体長/scripts/plan2_check.py     出力：data/plan2_check.txt
"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from measure_body import ci, measure  # noqa: E402
from plan2_run import CONDS, HIST, SEEDS  # noqa: E402


def run(job):
    name, seed = job
    z = np.load(HIST / f"plan2_{name}_{seed}.npz")
    hist, size, large, x0, x1 = z["hist"], z["size"], z["large"], float(z["x0"]), float(z["x1"])
    X = hist[1:, :, 0] + (size - 1) / 2 - (x0 + x1) / 2
    g = X.mean(1) - X.mean()
    f = np.fft.rfft(g, 2 * len(g))
    ac = np.fft.irfft(f * f.conj())[:1500] / np.arange(len(g), len(g) - 1500, -1)
    valley = int(np.argmax(ac < 0))
    valley += int(np.argmin(ac[valley:valley + 400]))
    acf = valley + int(np.argmax(ac[valley:valley + 600]))
    side = np.where(np.median(X, 1) > 3, 1, np.where(np.median(X, 1) < -3, -1, 0))
    n = int((np.diff(side[side != 0]) != 0).sum())
    small = np.flatnonzero(~large)                                # 小さいカニの中の、偽の「大」の印
    fake = np.arange(len(small)) < 10
    r = measure(hist[:, small], size[small], fake, x0, x1)
    return name, (acf, 2 * len(g) / n, float(g.std()), r["exit_lead"], r["exit_first"], r["front"], r["xcorr_lead"])


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    with ProcessPoolExecutor(max_workers=12) as ex:
        res = list(ex.map(run, [(n, s) for n in CONDS for s in SEEDS]))
    heads = ["周期（自己相関）", "周期（真ん中±3を越えた回数）", "位置の標準偏差", "偽の印：端を出る時刻の差", "偽の印：先に出た割合", "偽の印：前にいる距離", "偽の印：波のずれ"]
    out = ["± は 95% 信頼区間の半分の幅（20 シード）"]
    for n in CONDS:
        v = np.array([r for m, r in res if m == n], float)
        out.append(f"{n:5s} " + "、".join("{} {:.2f} ± {:.2f}".format(h, *ci(v[:, i])) for i, h in enumerate(heads)))
    text = "\n".join(out)
    (HERE.parent / "data" / "plan2_check.txt").write_text(text + "\n", encoding="utf-8")
    print(text)
