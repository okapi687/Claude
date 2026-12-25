"""
plan3_analyze.py — 体3：大きさは同じまま、行動だけを1つずつ変える（2）測って比べる（12/25）

基準（体2 の base）との差を出す。± は 95% 信頼区間の半分の幅（Welch）。
8 条件 × 主に見る 3 つの値で 24 回比べると、差がなくても 1 回くらいは区間が 0 を外れる。
そこで * は 95% の区間、** は 24 回分の補正（ボンフェローニ）をしても 0 をまたがない差とする。
使い方（研究/ で）： py -3.14 体長/scripts/plan3_analyze.py     出力：data/plan3.json・plan3.txt、fig/plan3.png
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from measure_body import ci, diff, measure, tq  # noqa: E402
from plan2_analyze import MAIN, OTHER, ROLE  # noqa: E402  （日本語のフォントの設定もここで済む）
from plan2_run import HIST, SEEDS  # noqa: E402
from plan3_run import CONDS  # noqa: E402

NAMES = {"base": "基準", "vote2": "票の重み 2", "vote4": "票の重み 4", "L6": "L=6", "L8": "L=8", "P80": "P=80", "a02": "α=0.2",
         "act2": "2回行動", "slow": "動く確率 0.5"}
MAIN = {**MAIN, "period_mid": ("周期の別の数え方（真ん中 ±3 サイトを越えた回数）", 1)}
ROLE = {k: ROLE[k] for k in ("front", "xcorr_lead", "outer", "mix")}     # 端を出る時刻は偏りがあるので使わない（体2）
Z24 = 3.0781                                                             # 両側 0.05/24 の正規分布の点


def run(job):
    name, seed = job
    z = np.load(HIST / (f"plan2_base_{seed}.npz" if name == "base" else f"plan3_{name}_{seed}.npz"))
    hist, size, x0, x1 = z["hist"], z["size"], float(z["x0"]), float(z["x1"])
    r = measure(hist, size, z["large"], x0, x1)
    med = np.median(hist[1:, :, 0] + (size - 1) / 2, 1) - (x0 + x1) / 2
    side = np.where(med > 3, 1, np.where(med < -3, -1, 0))
    n = int((np.diff(side[side != 0]) != 0).sum())
    return dict(cond=name, seed=seed, period_mid=2 * len(med) / n if n else np.inf, **r)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    with ProcessPoolExecutor(max_workers=12) as ex:
        rows = list(ex.map(run, [(n, s) for n in NAMES for s in SEEDS]))
    (ROOT / "data" / "plan3.json").write_text(json.dumps(rows, ensure_ascii=False, indent=0), encoding="utf-8")
    v = {n: {k: np.array([r[k] for r in rows if r["cond"] == n], float) for k in rows[0] if k not in ("cond", "seed")} for n in NAMES}
    out = ["体3：全員 1×1、10 匹の行動だけを変えた 8 条件 × 20 シード × 10000 ステップ（500 捨て）。± は 95% 信頼区間の半分の幅",
           "* は区間が 0 をまたがない差、** は 24 回分の補正をしても 0 をまたがない差", ""]
    for head, group in (("■ 主に見る値", MAIN), ("■ 変えた 10 匹の役割（「大」＝変えた 10 匹）", ROLE), ("■ 参考", OTHER)):
        out.append(head)
        for k, (label, nd) in group.items():
            out.append(label)
            for n in NAMES:
                x = v[n][k]
                if not np.isfinite(x).all():
                    out.append(f"   {NAMES[n]}：数えられないシードが {int((~np.isfinite(x)).sum())} 本")
                    continue
                m, h = ci(x)
                s = f"   {NAMES[n]}：{m:.{nd}f} ± {h:.{nd}f}（{x.min():.{nd}f}〜{x.max():.{nd}f}）"
                if n != "base":
                    dm, dh = diff(x, v["base"][k])
                    wide = dh * tq(30, Z24) / tq(30)
                    s += f"　差 {dm:+.{nd}f} ± {dh:.{nd}f}{' **' if abs(dm) > wide else ' *' if abs(dm) > dh else ''}"
                out.append(s)
        out.append("")
    text = "\n".join(out)
    (ROOT / "data" / "plan3.txt").write_text(text, encoding="utf-8")
    print(text)
    plot(v)


def plot(v):
    """条件ごとの 20 シード（薄い点）と、平均・95% 信頼区間（濃い点と線）。灰色の線は基準の平均"""
    keys = [("period", "往復の周期（ステップ）"), ("center", "中央の区画にいる割合"), ("cv", "端に続けた時間の変動係数"),
            ("pass_len", "移動相の長さ（ステップ）"), ("xcorr_lead", "往復の波のずれ\n（正なら変えた個体が先、ステップ）"),
            ("front", "移動中に変えた個体が前にいる距離\n（サイト）")]
    fig, axes = plt.subplots(2, 3, figsize=(11, 7.6), sharey=True, layout="constrained")
    rng = np.random.default_rng(0)
    for ax, (k, title) in zip(axes.flat, keys):
        ax.axvline(v["base"][k].mean(), color="#b5b5b0", lw=1, zorder=0)
        for i, n in enumerate(NAMES):
            x = v[n][k][np.isfinite(v[n][k])]
            color = "#52514e" if n == "base" else "#2a78d6"
            ax.scatter(x, i + rng.uniform(-0.16, 0.16, len(x)), s=10, color=color, alpha=0.3, lw=0)
            m, h = ci(x)
            ax.errorbar(m, i, xerr=h, fmt="o", ms=6, color=color, lw=2)
        ax.set_title(title, fontsize=11, loc="left")
        ax.set_yticks(range(len(NAMES)), list(NAMES.values()))
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="x", color="#ecebe7", lw=0.8)
        ax.set_axisbelow(True)
    axes[0, 0].invert_yaxis()
    fig.savefig(ROOT / "fig" / "plan3.png", dpi=130)


if __name__ == "__main__":
    main()
