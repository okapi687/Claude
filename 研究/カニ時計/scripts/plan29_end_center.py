"""
plan29_end_center.py — 砂29：端と中央で、個体の動き方（ルール・密度・向き）がどう違うかを測る（12/8）

基準（緑 P=40・α=0.5、weighted、読み方 B、L=4、R_W=2）と α=0.4 を、容器 30×15・N=40、
500 ステップ捨ててから 10 シード × 10000 ステップ。モデルは変えない。
集団の位置 X（長さ方向の中央値）が端の区画・中央の区画にいるステップに分けて平均する。

測るもの
  ルールの割合：相互予期・追従・自由移動・留まる（last_rule：0・1・2・3）
  ルールごとの進む向き：そのルールで長さ方向に動いた個体のうち、群れの進む向き（動いた個体の sign(Δx) の多いほう）と同じ向きの割合
  密度：論文2 の密度（まわり 3×3 にいる個体数の平均、自分は含まない）
  先頭のルール：群れの進む向きのいちばん前の 1/4 の個体のルールの割合

使い方（研究/カニ時計/ で）
    py -3.14 scripts/plan29_end_center.py          # 計算して data/plan29_end_center.json、表
    py -3.14 scripts/plan29_end_center.py table    # json から表だけ作り直す
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent                                   # 研究/カニ時計/
sys.path.insert(0, str(ROOT / "model"))
from hourglass_paper2 import CrabHourglassPaper2, swarm_position  # noqa: E402

SETTINGS = [("基準 α=0.5", dict(P=40, alpha=0.5)), ("α=0.4", dict(P=40, alpha=0.4))]
COMMON = dict(L=4.0, R_W=2.0, wall_dir="weighted")
SEEDS = range(10)
BURN, T = 500, 10000
RULES = ["相互予期", "追従", "自由移動", "留まる"]
OUT_JSON = ROOT / "data" / "plan29_end_center.json"


def density3(pos):
    """まわり 3×3 にいる個体数の平均（自分は含まない）"""
    d = np.abs(pos[:, None, :] - pos[None, :, :]).max(-1)
    return float(((d <= 1).sum(1) - 1).mean())


def run(args):
    j, seed = args
    m = CrabHourglassPaper2(seed=seed, **COMMON, **SETTINGS[j][1])
    Lx = m.x1 - m.x0
    acc = {g: dict(n=0, rule=np.zeros(4), same=np.zeros(4), moved=np.zeros(4), dens=0.0, front=np.zeros(4), nf=0)
           for g in ("端", "中央")}
    for t in range(BURN + T):
        m.step()
        if t < BURN:
            continue
        X = swarm_position(m.position, m.x0)
        g = "中央" if Lx / 3 < X < 2 * Lx / 3 else "端"
        a = acc[g]
        a["n"] += 1
        rule = m.last_rule
        dx = m.last_displacement[:, 0]
        mv = dx != 0
        s = np.sign(np.sign(dx[mv]).sum()) if mv.any() else 0
        for r in range(4):
            sel = rule == r
            a["rule"][r] += sel.mean()
            ms = sel & mv
            a["moved"][r] += ms.sum()
            if s != 0:
                a["same"][r] += (np.sign(dx[ms]) == s).sum()
        a["dens"] += density3(m.position)
        if s != 0:
            x = m.position[:, 0] * s                # 進む向きに大きいほど前
            front = x >= np.quantile(x, 0.75)
            for r in range(4):
                a["front"][r] += (rule[front] == r).mean()
            a["nf"] += 1
    out = dict(j=j, seed=seed)
    for g, a in acc.items():
        n = max(a["n"], 1)
        out[g] = dict(n=a["n"], rule=(a["rule"] / n).tolist(),
                      same=np.where(a["moved"] > 0, a["same"] / np.maximum(a["moved"], 1), np.nan).tolist(),
                      dens=a["dens"] / n, front=(a["front"] / max(a["nf"], 1)).tolist())
    return out


def table(results):
    for j, (name, _) in enumerate(SETTINGS):
        a = [r for r in results if r["j"] == j]
        print(f"■ {name}（10 シードの平均）")
        print("区画 | ステップの割合 | " + " | ".join(f"{x}の割合" for x in RULES) + " | " +
              " | ".join(f"{x}で群れと同じ向き" for x in RULES[:3]) + " | 密度（3×3） | " + " | ".join(f"先頭の{x}" for x in RULES))
        for g in ("端", "中央"):
            frac = np.mean([r[g]["n"] / T for r in a])
            rule = np.nanmean([r[g]["rule"] for r in a], 0)
            same = np.nanmean([r[g]["same"] for r in a], 0)
            dens = np.nanmean([r[g]["dens"] for r in a])
            front = np.nanmean([r[g]["front"] for r in a], 0)
            print(f"{g} | {frac:.2f} | " + " | ".join(f"{v:.2f}" for v in rule) + " | " +
                  " | ".join(f"{v:.2f}" for v in same[:3]) + f" | {dens:.2f} | " + " | ".join(f"{v:.2f}" for v in front))
        de = np.nanmean([r["端"]["dens"] for r in a]); dc = np.nanmean([r["中央"]["dens"] for r in a])
        print(f"密度の比 端 / 中央 = {de / dc:.2f}（論文3 Fig.5：約 1.6〜2）")


if __name__ == "__main__":
    if "table" in sys.argv:
        results = json.loads(OUT_JSON.read_text(encoding="utf-8"))
    else:
        with ProcessPoolExecutor() as ex:
            results = list(ex.map(run, [(j, s) for j in range(len(SETTINGS)) for s in SEEDS]))
        OUT_JSON.write_text(json.dumps(results), encoding="utf-8")
    table(results)
