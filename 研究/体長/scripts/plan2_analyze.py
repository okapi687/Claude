"""
plan2_analyze.py — 体2：大きさと優先のどちらが効くか（2）測って比べる（12/25）

plan2_run.py が保存した履歴を measure_body.py で測り、条件ごとの平均と、基準・同じ広さとの差を出す（± は 95% 信頼区間の半分の幅、Welch）。
使い方（研究/ で）： py -3.14 体長/scripts/plan2_analyze.py     出力：data/plan2.json・plan2.txt、fig/plan2.png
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
from plan2_run import CONDS, HIST, SEEDS  # noqa: E402

for f in ("Yu Gothic", "Meiryo", "MS Gothic", "IPAexGothic", "Noto Sans CJK JP"):
    if f in {x.name for x in matplotlib.font_manager.fontManager.ttflist}:
        plt.rcParams["font.family"] = f
        break
NAMES = {"base": "基準（1×1 が 40）", "area": "同じ広さ（1×1 が 70）", "A": "A：2×2", "B": "B：先に処理", "AB": "A＋B", "AB4": "A＋B・票 1/4"}
MAIN = {"period": ("往復の周期（ステップ）", 1), "center": ("中央の区画にいる割合", 3), "cv": ("端に続けた時間の変動係数", 3)}
ROLE = {"exit_lead": ("端を出る時刻の差（正なら大が先、ステップ）", 2), "exit_first": ("大が先に端を出た割合", 3), "front": ("移動中に大が前にいる距離（サイト）", 3),
        "xcorr_lead": ("往復の波のずれ（正なら大が先、ステップ）", 2), "outer": ("群れの中心からの距離 大−小（サイト）", 3), "mix": ("大どうしの集まり（1 ならでたらめ）", 3)}
OTHER = {"n_cross": ("端の間を移った回数", 1), "dwell_med": ("端に続けた時間の中央値", 1), "end75": ("端に 3/4 以上いる割合", 3), "pass_len": ("移動相の長さ（ステップ）", 1),
         "turnback": ("引き返した割合", 3), "span": ("群れの長さ（5〜95%、サイト）", 2), "pass_span": ("移動相の群れの長さ", 2), "cluster": ("最大の塊", 3),
         "dens_n": ("密度（近くの匹数）", 2), "dens_area": ("密度（近くのマス数）", 2), "still_l": ("留まった割合 大", 4), "still_s": ("留まった割合 小", 4),
         "step_l": ("1 ステップの移動 大", 3), "step_s": ("1 ステップの移動 小", 3)}


def run(job):
    name, seed = job
    z = np.load(HIST / f"plan2_{name}_{seed}.npz")
    return dict(cond=name, seed=seed, **measure(z["hist"], z["size"], z["large"], float(z["x0"]), float(z["x1"])))


def pm(m, h, nd):
    return f"{m:+.{nd}f} ± {h:.{nd}f}"


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    with ProcessPoolExecutor(max_workers=12) as ex:
        rows = list(ex.map(run, [(n, s) for n in CONDS for s in SEEDS]))
    (ROOT / "data" / "plan2.json").write_text(json.dumps(rows, ensure_ascii=False, indent=0), encoding="utf-8")
    v = {n: {k: np.array([r[k] for r in rows if r["cond"] == n], float) for k in rows[0] if k not in ("cond", "seed")} for n in CONDS}
    out = ["体2：6 条件 × 20 シード × 10000 ステップ（500 捨て）。± は 95% 信頼区間の半分の幅。* は区間が 0 をまたがない差", ""]
    for head, group in (("■ 主に見る値", MAIN), ("■ 大きいカニの役割（基準は印だけなので、差がないときの値）", ROLE), ("■ 参考", OTHER)):
        out.append(head)
        for k, (label, nd) in group.items():
            out.append(f"{label}")
            for n in CONDS:
                x = v[n][k]
                bad = int((~np.isfinite(x)).sum())
                if bad:
                    out.append(f"   {NAMES[n]}：数えられないシードが {bad} 本")
                    continue
                m, h = ci(x)
                s = f"   {NAMES[n]}：{m:.{nd}f} ± {h:.{nd}f}（{x.min():.{nd}f}〜{x.max():.{nd}f}）"
                for ref, text in (("base", "基準"), ("area", "同じ広さ")):
                    if n not in ("base", ref) and np.isfinite(v[ref][k]).all():
                        dm, dh = diff(x, v[ref][k])
                        s += f"　{text}との差 {pm(dm, dh, nd)}{' *' if abs(dm) > dh else ''}"
                out.append(s)
        out.append("")
    out.append("■ 大きさと優先の効果を分ける（基準・A・B・A＋B の 2×2 の比較。ほかのシードどうしは独立）")
    for k, (label, nd) in {**MAIN, **ROLE}.items():
        g = [v[n][k] for n in ("base", "A", "B", "AB")]
        if not all(np.isfinite(x).all() for x in g):
            continue
        m, se = np.array([x.mean() for x in g]), np.sqrt(sum(x.var(ddof=1) / len(x) for x in g))
        h = tq(4 * (len(g[0]) - 1)) * se
        eff = [("大きさ", (m[1] - m[0] + m[3] - m[2]) / 2, h / 2), ("優先", (m[2] - m[0] + m[3] - m[1]) / 2, h / 2), ("組み合わせ（足し算からのずれ）", m[3] - m[1] - m[2] + m[0], h)]
        out.append(f"{label}：" + "、".join(f"{t} {pm(e, w, nd)}{' *' if abs(e) > w else ''}" for t, e, w in eff))
        dm, dh = diff(v["AB"][k], v["AB4"][k])
        out[-1] += f"、票の多さ（A＋B − 票 1/4） {pm(dm, dh, nd)}{' *' if abs(dm) > dh else ''}"
    text = "\n".join(out)
    (ROOT / "data" / "plan2.txt").write_text(text + "\n", encoding="utf-8")
    print(text)
    plot(v)


def plot(v):
    """条件ごとの 20 シード（薄い点）と、平均・95% 信頼区間（濃い点と線）。灰色の線は基準の平均"""
    keys = [("period", "往復の周期（ステップ）"), ("center", "中央の区画にいる割合"), ("cv", "端に続けた時間の変動係数"),
            ("xcorr_lead", "往復の波のずれ\n（正なら大が先、ステップ）"), ("front", "移動中に大が前にいる距離\n（サイト）"), ("outer", "群れの中心からの距離\n大 − 小（サイト）")]
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.4), sharey=True, layout="constrained")
    names = list(CONDS)
    rng = np.random.default_rng(0)
    for ax, (k, title) in zip(axes.flat, keys):
        ax.axvline(v["base"][k].mean(), color="#b5b5b0", lw=1, zorder=0)
        for i, n in enumerate(names):
            x = v[n][k][np.isfinite(v[n][k])]
            color = "#52514e" if n in ("base", "area") else "#2a78d6"
            ax.scatter(x, i + rng.uniform(-0.16, 0.16, len(x)), s=10, color=color, alpha=0.3, lw=0)
            m, h = ci(x)
            ax.errorbar(m, i, xerr=h, fmt="o", ms=6, color=color, lw=2)
        ax.set_title(title, fontsize=11, loc="left")
        ax.set_yticks(range(len(names)), [NAMES[n] for n in names])
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="x", color="#ecebe7", lw=0.8)
        ax.set_axisbelow(True)
    axes[0, 0].invert_yaxis()
    fig.savefig(ROOT / "fig" / "plan2.png", dpi=130)


if __name__ == "__main__":
    main()
