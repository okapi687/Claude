"""研究/モデル検証/モデル実装.pdf に入れる図を、紙に載る大きさで描く（12/24）。

使い方：py -3.14 検証/report_scripts/共通/make_model_figs.py
出力：検証/report_fig/summary/*.svg
図の幅は PDF の本文の幅（178mm ＝ 7.0 インチ）に合わせてある。文字は PDF の上で 8.5〜10pt になる。
データは検証/report_data/ のものを読むだけで、モデルは回さない。論文の値は、もとの計画のスクリプトと同じ。
"""
import ast
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import TwoSlopeNorm

SCRIPTS = Path(__file__).resolve().parents[1]
KENSHO, KEN = SCRIPTS.parent, SCRIPTS.parents[1]
DATA, OUT = KENSHO / "report_data", KENSHO / "report_fig" / "summary"
W = 7.0
INK, GRAY, BLUE, ORANGE = "#222222", "#8a8f96", "#1b5e8c", "#c2620c"
COND = {"青": "#2b6cb0", "赤": "#c53030", "緑": "#2f855a"}          # 論文2 の3つの条件
T975 = {3: 4.303, 5: 2.776, 10: 2.262, 30: 2.045}
plt.rcParams.update({"font.family": ["Yu Gothic", "Meiryo", "sans-serif"], "font.weight": "medium", "font.size": 9, "axes.titlesize": 10,
                     "axes.titleweight": "bold", "axes.labelsize": 9, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "legend.fontsize": 8.5,
                     "legend.frameon": False, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#777777",
                     "axes.grid": True, "grid.color": "#e6e8eb", "grid.linewidth": 0.6, "axes.axisbelow": True, "lines.linewidth": 1.8,
                     "lines.markersize": 4.5, "text.color": INK, "axes.labelcolor": INK, "axes.unicode_minus": False})


def load(name):
    return json.loads((DATA / name).read_text(encoding="utf-8"))


def ci(x, axis=0):
    x = np.asarray(x, float); n = x.shape[axis]
    return x.mean(axis), T975[n] * x.std(axis, ddof=1) / np.sqrt(n)


def save(fig, name):
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / f"{name}.svg", metadata={"Date": None}); plt.close(fig); print(name)


def swarm(ax, tr, color=INK, size=3.2, box="#aeb4bb", lw=0.8):
    """位置の履歴 tr (T, N, 2) を、灰色の軌跡と最後の位置で描く（場の端をまたぐ所は切る）"""
    for k in range(tr.shape[1]):
        cut = np.flatnonzero(np.abs(np.diff(tr[:, k], axis=0)).max(1) > 25) + 1
        for seg in np.split(tr[:, k], cut):
            ax.plot(seg[:, 0], seg[:, 1], color="#9aa0a6", lw=0.5)
    ax.scatter(tr[-1, :, 0], tr[-1, :, 1], s=size, marker="s", color=color, lw=0, zorder=3)
    ax.set(xlim=(-1, 50), ylim=(-1, 50), xticks=[], yticks=[], aspect="equal"); ax.grid(False)
    for sp in ax.spines.values():
        sp.set(visible=True, color=box, linewidth=lw)


def smooth(y, w=10):
    return np.apply_along_axis(lambda v: np.convolve(v, np.ones(w) / w, "valid"), -1, y)


def fig_alpha():
    Z = [r for r in load("planZ_alpha_scale.json") if r["paper"] == 2]
    ks, paper = ["1/π", "1/2", "1", "π/2", "2"], {"赤": 0.93, "緑": 0.35, "青": 0.2}
    fig, ax = plt.subplots(1, 3, figsize=(W, 2.5), sharey=True, layout="constrained")
    for a, c in zip(ax, paper):
        m, e = zip(*[ci([r["pol"] for r in Z if r["k"] == k and r["cond"] == c]) for k in ks])
        a.axvspan(3.6, 4.4, color="#f3ece2", lw=0)
        a.errorbar(range(5), m, yerr=e, fmt="o-", color=COND[c], capsize=2.5)
        a.axhline(paper[c], color=INK, ls="--", lw=1.2);
        a.set(xticks=range(5), xticklabels=ks, ylim=(0, 1.08), xlabel="α の倍率", title=f"{c}（論文 {paper[c]}）", xlim=(-0.45, 4.45))
    ax[0].set_ylabel("整列度"); save(fig, "alpha_scale")


def fig_3bc():
    z = np.load(DATA / "paper2_fig3bc_30seeds.npz")
    rows = list(csv.DictReader(open(KEN.parent / "手元用/Data/paper2_fig3bc.csv", encoding="utf-8-sig")))
    t = np.arange(10, 1501)
    fig, ax = plt.subplots(2, 3, figsize=(W, 4.3), sharex=True, sharey="row", layout="constrained")
    for i, (key, lab) in enumerate((("pol", "整列度"), ("dens", "密度"))):
        for j, c in enumerate(("青", "赤", "緑")):
            a, y = ax[i, j], smooth(z[f"{key}_{j}"]); m, e = ci(y); lo, hi = np.percentile(y, [2.5, 97.5], axis=0)
            a.fill_between(t, lo, hi, color=COND[c], alpha=0.2, lw=0, label="シードの 95% が入る範囲")
            a.plot(t, m, color=COND[c], lw=2, label="モデル（30 シードの平均）")
            p = [(float(r["t"]), float(r[f"{key}_{c}"])) for r in rows if r[f"{key}_{c}"] not in ("", "nan")]
            a.plot(*zip(*p), color=INK, lw=0.9, label="論文")
            a.set(ylim=(0, 1) if key == "pol" else (0, 5), xticks=(0, 500, 1000, 1500))
            if i == 0: a.set_title(f"{c}（{('P=10・α=0.1', 'P=40・α=0.2', 'P=40・α=0.5')[j]}）", color=COND[c])
            else: a.set_xlabel("ステップ")
        ax[i, 0].set_ylabel(lab)
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    fig.legend(handles=[Line2D([], [], color=GRAY, lw=2), Patch(color=GRAY, alpha=0.3), Line2D([], [], color=INK, lw=0.9)],
               labels=["色の線：モデル（30 シードの平均）", "薄い帯：シードの 95% が入る範囲", "黒い線：論文"], loc="outside lower center", ncols=3)
    save(fig, "p2_fig3bc")


def fig_3a():
    g = np.load(DATA / "planN/grid.npz", allow_pickle=True); meta = g["meta"]
    fig, ax = plt.subplots(4, 5, figsize=(5.9, 5.15), layout="constrained")
    for i, P in enumerate((40, 30, 20, 10)):
        for j, al in enumerate((0.1, 0.2, 0.3, 0.4, 0.5)):
            idx = [k for k, m in enumerate(meta) if m[0] == f"P{P}_a{al}"]; k0 = [k for k in idx if meta[k][4] == 0][0]
            c = {(10, 0.1): "青", (40, 0.2): "赤", (40, 0.5): "緑"}.get((P, al))
            swarm(ax[i, j], g["last"][k0], COND.get(c, INK), box=COND.get(c, "#aeb4bb"), lw=2.4 if c else 0.8)
            ax[i, j].set_xlabel(f"{g['pol'][idx][:, 1000:].mean():.2f}", labelpad=2)
            if i == 0: ax[i, j].set_title(f"α={al}")
            if j == 0: ax[i, j].set_ylabel(f"P={P}", fontsize=10, fontweight="bold")
    save(fig, "p2_fig3a")


def fig_s3():
    o = np.load(DATA / "planN/omega.npz", allow_pickle=True)
    paper = {0: 0.10, 1: 0.70, 2: 0.93, 3: 0.93, 5: 0.95, 8: 0.55, 10: 0.73}
    m, e = zip(*[ci(o["pol"][[k for k, q in enumerate(o["meta"]) if q[0] == f"w{w}"]][:, -1]) for w in range(11)])
    fig, a = plt.subplots(figsize=(5.2, 2.6), layout="constrained")
    for x in ((-0.4, 0.4), (8.6, 10.4)): a.axvspan(*x, color="#fbeaea", lw=0)
    a.errorbar(range(11), m, yerr=e, fmt="o-", color=COND["赤"], capsize=2.5, label="モデル（10 シード）")
    a.plot(list(paper), list(paper.values()), "*", color=INK, ms=11, label="論文")
    a.set(xlabel="ω", ylabel="整列度（t=1500）", xticks=range(11), ylim=(0, 1.08), xlim=(-0.4, 10.4)); a.legend(loc="lower center")
    save(fig, "p2_figS3")


def fig_pair_trio():
    # 力の計算は計画N のスクリプトの関数をそのまま使う（読み込むと全図を描き直すので、関数だけ取り出す）
    src = ast.parse((SCRIPTS / "論文2/planN_paper2_analyze.py").read_text(encoding="utf-8"))
    ns = {"np": np, "S": 50, "B": np.arange(-4, 4.01, 1.0)}
    want = {"unwrap", "force_samples", "overlap_map", "pair_1d"}
    exec(compile(ast.Module([n for n in src.body if isinstance(n, ast.FunctionDef) and n.name in want], []), "planN", "exec"), ns)
    fs, B = ns["force_samples"], ns["B"]
    pair, trio = (np.load(DATA / f"planN/{k}.npz", allow_pickle=True) for k in ("pair", "trio"))
    PS = np.concatenate([fs(p) for p in pair["pos"]])
    lr, fb, ang, turn, speed = PS[:, 3:8].T
    xlo, ylo = np.arange(-4, 2.01, 0.5), np.arange(0, 26, 5)
    fig, ax = plt.subplots(1, 3, figsize=(W, 2.45), layout="constrained", width_ratios=[1, 1, 0.95])
    for a, x, v, ttl, lab in ((ax[0], lr, turn, "旋回の力（図4b）", "相手との左右の距離"), (ax[1], fb, speed, "加速の力（図4c）", "相手との前後の距離")):
        M = ns["overlap_map"](x, ang, v, xlo, 2, ylo, 20); vm = np.nanmax(np.abs(M))
        im = a.imshow(M, origin="lower", aspect="auto", cmap="RdBu_r", norm=TwoSlopeNorm(0, -vm, vm), extent=[-3.25, 3.25, 7.5, 37.5])
        fig.colorbar(im, ax=a); a.set(title=ttl, xlabel=lab); a.grid(False)
    ax[0].set_ylabel("相手との向きの差（度）")
    m, e = ci(pair["rules"][:, :3]); a = ax[2]
    a.bar(np.arange(3) - 0.2, m * 100, 0.38, yerr=e * 100, capsize=2.5, color=BLUE, label="モデル")
    a.bar(np.arange(3) + 0.2, (88, 0, 12), 0.38, color="#c9ced4", label="論文")
    a.set(xticks=range(3), xticklabels=["相互予期", "追従", "自由移動"], ylim=(0, 100), title="ルールの割合（図S2b）", ylabel="%"); a.legend()
    save(fig, "p2_pair")

    TS = np.concatenate([np.c_[np.full(len(s), k), s] for k, s in enumerate(fs(p) for p in trio["pos"])])
    fig, ax = plt.subplots(2, 3, figsize=(5.9, 3.9), layout="constrained")
    key = TS[:, 0] * 1e7 + TS[:, 1] * 1e6 + TS[:, 3]; order = np.argsort(key, kind="stable"); Ts, ks = TS[order], key[order]
    first = np.flatnonzero(np.r_[True, ks[1:] != ks[:-1]]); first = first[first + 1 < len(Ts)]; first = first[ks[first] == ks[first + 1]]
    for r, (lab, cp, cv, F2) in enumerate((("加速", 5, 8, ns["pair_1d"](fb, speed)), ("旋回", 4, 7, ns["pair_1d"](lr, turn)))):
        i1, i2 = (np.round(Ts[first + d, cp]).astype(int) + 4 for d in (0, 1)); v = Ts[first, cv]
        ok = (i1 >= 0) & (i1 < 9) & (i2 >= 0) & (i2 < 9); s, n = np.zeros((9, 9)), np.zeros((9, 9))
        np.add.at(s, (i1[ok], i2[ok]), v[ok]); np.add.at(n, (i1[ok], i2[ok]), 1)
        sim = np.where(n >= 20, s / np.maximum(n, 1), np.nan); sim = (sim + sim.T) / 2; pred = (F2[:, None] + F2[None]) / 2
        vm = np.nanmax(np.abs([sim, pred]))
        for a, M, ttl in zip(ax[r], (sim, pred, sim - pred), ("3体のモデル", "2体の力からの予測", "差")):
            im = a.imshow(M.T, origin="lower", cmap="RdBu_r", norm=TwoSlopeNorm(0, -vm, vm), extent=[-4.5, 4.5] * 2); a.grid(False)
            a.set(xticks=(-4, 0, 4), yticks=(-4, 0, 4))
            if r == 0: a.set_title(ttl)
        ax[r, 0].set_ylabel(f"{lab}\n相手2 との距離"); fig.colorbar(im, ax=ax[r, 2])
        for a in ax[1]: a.set_xlabel("相手1 との距離")
    save(fig, "p2_trio")


def fig_flow():
    R, paper = load("planR_flowchart.json"), {"青": 0.2, "赤": 0.93, "緑": 0.35}
    fig, a = plt.subplots(figsize=(5.2, 2.5), layout="constrained")
    for j, c in enumerate(paper):
        for i, (v, col) in enumerate((("今のモデル", "#a9c3d8"), ("流れ図どおり（全部）", BLUE))):
            m, e = ci([r["pol"] for r in R if r["var"] == v and r["name"] == c]); x = j + (i - 0.5) * 0.38
            a.bar(x, m, 0.36, color=col, label=("最終のモデル", "流れ図どおり")[i] if j == 0 else None)
            a.errorbar(x, m, yerr=e, color=INK, capsize=2.5, lw=1); a.text(x, 0.02, f"{m:.2f}", ha="center", color=(INK, "white")[i])
        a.plot([j - 0.42, j + 0.42], [paper[c]] * 2, color=INK, ls="--", lw=1.3, label="論文" if j == 0 else None)
    a.set(xticks=range(3), xticklabels=list(paper), ylim=(0, 1.12), ylabel="整列度"); a.legend(loc="center left", bbox_to_anchor=(1, 0.5))
    save(fig, "p2_flow")


def fig_p1_fig8():
    G = np.load(DATA / "planX_grid.npz")
    fig, ax = plt.subplots(4, 5, figsize=(5.7, 4.75), layout="constrained")
    for i, al in enumerate((0.3, 0.5, 0.7, 0.9)):
        for j, P in enumerate((1, 2, 5, 10, 20)):
            swarm(ax[i, j], G[f"α 1倍|{P}|{al}"])
            if i == 0: ax[i, j].set_title(f"P={P}")
            if j == 0: ax[i, j].set_ylabel(f"α={al}", fontsize=10, fontweight="bold")
    save(fig, "p1_fig8")


FIG11 = {0.3: 0.53, 0.4: 0.30, 0.5: 0.13, 0.6: 0.10}
FIG11D = {0.3: {1.5: .31, 4: .89, 6: .80, 8: .62, 10: .67, 12: .65, 14: .61, 15: .70, 17: .78, 19: .86, 21: .88, 24: .91, 30: .93},
          0.6: {1.5: .32, 4: .83, 6: .82, 8: .74, 10: .75, 12: .73, 13: .77, 15: .82, 18: .85, 20: .88, 24: .91, 30: .95}}


def fig_p1_fig11():
    R, AL = load("planX_paper1_alpha.json"), (0.3, 0.4, 0.5, 0.6, 0.7, 0.9)
    fig, ax = plt.subplots(1, 2, figsize=(W, 2.8), layout="constrained")
    for a, key in zip(ax, ("pol", "d25")):
        for v, col in (("α 1倍", BLUE), ("α 2倍", ORANGE)):
            for P, ls in ((10, "-"), (30, "--")):
                m, e = zip(*[ci([r[key] for r in R if r["var"] == v and r["P"] == P and r["alpha"] == al]) for al in AL])
                a.errorbar(AL, m, yerr=e, color=col, ls=ls, marker="o", capsize=2, label=f"{v}・P={P}")
        a.set(xlabel="α", xticks=AL, ylim=(0, 1))
    ax[0].plot(list(FIG11), list(FIG11.values()), "*", color=INK, ms=12, label="論文", zorder=5); ax[0].set_title("整列度")
    ax[1].axhspan(0.8, 0.9, color="#c9ced4", lw=0); ax[1].text(0.6, 0.85, "論文 0.8〜0.9", ha="center", va="center"); ax[1].set_title("密度（Ls=25）")
    ax[0].legend(); save(fig, "p1_fig11")


def fig_p1_psweep():
    g = defaultdict(list)
    for r in load("planM_Psweep.json"):
        if r["tag"] == "disp_tr": g[r["P"], r["alpha"]].append(r)
    Ps, cols = sorted({k[0] for k in g}), {0.3: "#0b3c5d", 0.4: "#2f7fb5", 0.5: "#e08a2e", 0.6: "#b03a2e"}
    fig, ax = plt.subplots(1, 2, figsize=(W, 2.8), layout="constrained")
    for al, c in cols.items():
        y = [np.mean([r["pol"] for r in g[P, al]]) for P in Ps]; ax[0].plot(Ps, y, "o-", color=c, label=f"α={al}")
        ax[0].plot(32.3, FIG11[al], "*", color=c, ms=11, clip_on=False)
    ax[0].text(32.3, 0.62, "論文", ha="center"); ax[0].set(title="整列度", ylim=(0, 1.08), xlim=(0, 34.5)); ax[0].legend(ncols=2, loc="upper center")
    for al in (0.3, 0.6):
        ax[1].plot(Ps, [np.mean([r["dens25"] for r in g[P, al]]) for P in Ps], "o-", color=cols[al], label=f"モデル α={al}")
        ax[1].plot(list(FIG11D[al]), list(FIG11D[al].values()), "*--", color=cols[al], lw=1, ms=8, label=f"論文 α={al}")
    ax[1].set(title="密度（Ls=25）", ylim=(0, 1.08)); ax[1].legend(ncols=2, loc="lower right")
    for a in ax: a.set_xlabel("P")
    save(fig, "p1_psweep")


def fig_p1_vm():
    g = defaultdict(list)
    for r in load("planL_paper1_alt.json"): g[r["tag"], r["P"], r["alpha"]].append(r)
    AL, paper = [round(0.1 * k, 1) for k in range(2, 10)], {0.2: 0.55, 0.3: 0.50, 0.4: 0.27, 0.5: 0.12, 0.6: 0.10}
    fig, ax = plt.subplots(1, 2, figsize=(W, 2.6), layout="constrained")
    for tag, lab, c in (("theta_tr", "向き θ を平均", GRAY), ("disp_tr", "実際の移動を平均（今の設定）", BLUE)):
        for a, key, Ps in ((ax[0], "pol", (10, 15, 20)), (ax[1], "phi", (15, 20))):
            a.plot(AL, [np.mean([r[key] for P in Ps for r in g[tag, P, al]]) for al in AL], "o-", color=c, label=lab)
    ax[0].plot(list(paper), list(paper.values()), "*", color=INK, ms=12, label="論文"); ax[0].legend()
    ax[0].set(title="整列度", ylim=(0, 0.75), xlabel="α"); ax[1].set(title="向き θ のそろい（1 で全員同じ）", ylim=(0, 1.08), xlabel="α")
    save(fig, "p1_vm")


def fig_p1_candidates():
    J = [r for r in load("planJ_best.json") if r["part"] == "p1"]
    fig, ax = plt.subplots(2, 3, figsize=(W, 4.0), layout="constrained", width_ratios=[1, 1, 1.35])
    for i, (tag, nm) in enumerate((("A_as2_round_theta", "候補A"), ("B_as1_round_disp", "候補B"))):
        for j, (al, c) in enumerate(((0.3, BLUE), (0.5, ORANGE))):
            rs = [r for r in J if r["set"] == tag and r["alpha"] == al]
            swarm(ax[i, j], np.array([r for r in rs if r["seed"] == 0][0]["tail"]), size=5); ax[i, j].set_title(f"{nm}（α={al}）")
            for k, r in enumerate(rs):
                ax[i, 2].plot(np.arange(50, 901), smooth(np.array(r["pol"], float), 50), color=c, lw=0.9, label=f"α={al}" if k == 0 else None)
        ax[i, 2].set(ylim=(0, 0.7), title=f"{nm}：整列度（5 シード）", xlabel="ステップ"); ax[i, 2].legend(ncols=2, loc="upper right")
    save(fig, "p1_candidates")


def fig_p1_density():
    g = defaultdict(list)
    for r in load("planY_density_norm.json"):
        if r["kind"] == "P" and r["tag"] == "移動1倍": g[r["P"], r["alpha"] if r["P"] > 1 else None].append(r)
    ref, Ps = np.mean([r["d25max"] for r in g[1, None]]), sorted({k[0] for k in g})
    fig, ax = plt.subplots(1, 2, figsize=(W, 2.6), sharey=True, layout="constrained")
    for a, al in zip(ax, (0.3, 0.6)):
        y = np.array([np.mean([r["d25"] for r in g[P, al if P > 1 else None]]) for P in Ps])
        a.plot(Ps, y, "o-", color=BLUE, label="全個体数で割る（今まで）"); a.plot(Ps, y / ref, "s-", color=ORANGE, label="摂動なしの最大で割る（本）")
        a.plot(list(FIG11D[al]), list(FIG11D[al].values()), "--", color=INK, lw=1.4, label="論文"); a.set(title=f"α={al}", xlabel="P", ylim=(0, 1.15))
    ax[0].set_ylabel("密度（Ls=25）"); ax[1].legend(loc="lower right"); save(fig, "p1_density")


def fig_p1_corr():
    g = defaultdict(list)
    for r in load("planK_scalefree2.json"):
        for k, f in r["fits"].items():
            if f: g[r["tag"], k].append(f["prof"])
    xb, x = np.arange(0.025, 1.6, 0.05), np.array([0, 1.4])
    fig, ax = plt.subplots(1, 2, figsize=(W, 2.6), sharey=True, layout="constrained")
    for a, (tag, nm) in zip(ax, (("v1", "文面どおりの古い設定（floor・θ を平均）"), ("as1_round_E2", "候補B（今の設定に近い）"))):
        for v, lab, c in (("theta", "向き θ を使う", COND["赤"]), ("disp1", "実際の移動を使う", BLUE)):
            y = np.nanmean(np.array([[np.nan if q is None else q for q in p] for p in g[tag, f"{v}|clus"]], float), 0); a.plot(xb[:len(y)], y, color=c, label=lab)
        a.plot(x, 1.05 - 0.96 * x, "--", color=INK, lw=1.3, label="論文 図15d"); a.set(title=nm, xlabel="距離 r / ξ", xlim=(0, 1.4), ylim=(-0.4, 1.1))
    ax[0].set_ylabel("相関 C"); ax[1].legend(); save(fig, "p1_corr")


def fig_p1_video():
    V = load("planV_merge.json")
    fig, ax = plt.subplots(1, 2, figsize=(W, 2.6), layout="constrained")
    rows = [("動画", None, INK), ("今の設定 α=0.5", ("今の一番よい版", 0.5), BLUE), ("θ を平均 α=0.5", ("θ で速度一致", 0.5), "#c9a227"), ("θ を平均 α=0.9", ("θ で速度一致", 0.9), COND["赤"])]
    video = {"pol": (0.14, 0.16, 0.18), "big": (46, 75, 110)}
    for lab, k, c in rows:
        for a, key in zip(ax, ("pol", "big")):
            y = video[key] if k is None else np.mean([[s[key] for s in r["seg"]] for r in V if (r["var"], r["alpha"]) == k], 0)
            a.plot((130, 680, 1220), y, "o-", color=c, label=lab, lw=2.6 if k is None else 1.8)
    ax[0].set(title="整列度", ylim=(0, 0.8)); ax[1].set(title="一番大きい塊の個体数（約 200 体中）", ylim=(0, 185))
    for a in ax: a.set(xlabel="ステップ", xticks=(130, 680, 1220))
    fig.legend(*ax[0].get_legend_handles_labels(), loc="outside lower center", ncols=4); save(fig, "p1_video")


if __name__ == "__main__":
    for f in [v for k, v in list(globals().items()) if k.startswith("fig_")]:
        f()
