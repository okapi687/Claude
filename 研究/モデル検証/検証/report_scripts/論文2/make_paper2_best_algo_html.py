"""論文2 のベストのモデル（model/MAM_basic_paper2_best.py）が、1ステップの中でどう動くかを説明する HTML を作る。

12/4 に作った「ベストのモデルの挙動.html」（make_paper2_best_html.py）を、12/11 にアルゴリズムの説明だけのページに作り直した。
検証の結果（論文の図との比較など）は入れていない。それは 研究/モデル検証/検証/論文2/ の md にある。

出力：研究/モデル検証/検証/論文2/ベストのモデルのアルゴリズム.html（図は base64 で埋め込むので、この1ファイルだけで見られる）
式は論文2 の付録 S1 の式(1)〜(13)。全体の流れはフローチャート（SVG）、②〜⑤ は論文の図1(b) にならった小さな例（4匹・3本ずつ）で説明する。
実際の群れの図は、モデルを動かして描く（赤の条件 P=40・α=0.2、seed 0 の 45 ステップ目）。
実行：python 研究/モデル検証/検証/report_scripts/論文2/make_paper2_best_algo_html.py（10 秒ほど）
"""
import base64
import io
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Wedge, FancyArrowPatch
from matplotlib.colors import LinearSegmentedColormap

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # report_scripts/（12/19 に下のフォルダへ移した）
KEN = os.path.dirname(os.path.dirname(HERE))           # 研究/
sys.path.insert(0, KEN)
from model.MAM_basic_paper2_best import SoldierCrabSwarm_paper2_best, CONDITIONS, ALPHA_SCALE   # noqa: E402

OUT = os.path.join(KEN, "検証", "論文2", "ベストのモデルのアルゴリズム.html")

# ---- 色（ページと図で共通）----
INK = "#1F2A37"
MUTED = "#6B7280"
GRID = "#E4DED4"
PAPER = "#FBF9F5"
ACCENT = "#B4532A"
RULE_C = ["#D55E00", "#0072B2", "#009E73", "#8A8A8A"]   # 相互予期・追従・自由移動・留まる（Okabe-Ito）
RULE_N = ["相互予期", "追従", "自由移動", "留まる"]

plt.rcParams.update({
    "font.family": ["Meiryo", "Yu Gothic", "MS Gothic", "sans-serif"], "font.size": 10,
    "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": GRID,
    "xtick.color": MUTED, "ytick.color": MUTED, "figure.facecolor": "white", "axes.facecolor": "white",
})


def png(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def lattice(ax, h):
    """格子（1マス＝1サイト）を薄く描く"""
    for v in np.arange(-h - 0.5, h + 1, 1):
        ax.axhline(v, color=GRID, lw=0.6, zorder=0)
        ax.axvline(v, color=GRID, lw=0.6, zorder=0)
    ax.set_xlim(-h - 0.5, h + 0.5)
    ax.set_ylim(-h - 0.5, h + 0.5)
    ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def cell(ax, x, y, **kw):
    ax.add_patch(Rectangle((x - 0.5, y - 0.5), 1, 1, **kw))


# ----------------------------------------------------------------------
# 図1：可能的遷移（1個体、θ=0、P=40、α=0.2 → ξ は ±0.4π）
# ----------------------------------------------------------------------
def fig_transitions():
    P, a, L = 40, 0.2 * ALPHA_SCALE, 6.0
    rng = np.random.default_rng(4)
    eta = rng.uniform(0, 1, P); xi = rng.uniform(-a * np.pi, a * np.pi, P)
    eta[0], xi[0] = 1.0, 0.0
    rx, ry = L * eta * np.cos(xi), L * eta * np.sin(xi)          # 整数にする前
    ix, iy = np.round(rx).astype(int), np.round(ry).astype(int)   # 四捨五入した行き先

    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    h = 7
    lattice(ax, h)
    ax.add_patch(Wedge((0, 0), L, -a * 180, a * 180, facecolor=ACCENT, alpha=0.07, lw=0, zorder=0))
    th = np.linspace(-np.pi, np.pi, 300)
    ax.plot(L * np.cos(th), L * np.sin(th), ls=(0, (2, 3)), color=MUTED, lw=0.8, zorder=1)
    for s in (-1, 1):
        ax.plot([0, L * np.cos(s * a * np.pi)], [0, L * np.sin(s * a * np.pi)], color=ACCENT, lw=0.8, alpha=0.6)
    u, cnt = np.unique(np.stack([ix, iy], 1), axis=0, return_counts=True)
    for (x, y), n in zip(u, cnt):
        cell(ax, x, y, facecolor=ACCENT, alpha=0.18 + 0.12 * min(n, 4), lw=0, zorder=2)
    for x0, y0, x1, y1 in zip(rx, ry, ix, iy):
        ax.plot([x0, x1], [y0, y1], color=MUTED, lw=0.5, alpha=0.6, zorder=3)
    ax.scatter(rx, ry, s=9, color=MUTED, zorder=4, lw=0)
    cell(ax, 0, 0, facecolor=INK, lw=0, zorder=5)
    ax.annotate("", xy=(ix[0], iy[0]), xytext=(0, 0),
                arrowprops=dict(arrowstyle="-|>", lw=2.2, color=INK, mutation_scale=14), zorder=6)
    cell(ax, ix[0], iy[0], facecolor="none", edgecolor=INK, lw=1.8, zorder=6)
    ax.text(0, -0.95, "自分", ha="center", va="top", fontsize=9)
    ax.text(ix[0] + 0.5, iy[0] + 1.25, "i=0：基本ベクトル", ha="right", fontsize=9)
    ax.text(L * np.cos(a * np.pi) + 0.2, L * np.sin(a * np.pi) + 0.25, "+2απ", color=ACCENT, fontsize=9)
    ax.text(L * np.cos(a * np.pi) + 0.2, -L * np.sin(a * np.pi) - 0.55, "−2απ", color=ACCENT, fontsize=9)
    ax.text(-L * 0.72, L * 0.78, "半径 L", color=MUTED, fontsize=9)
    ax.set_title(f"P = {P} 本の行き先（色の濃いマスほど、何本も重なっている）", fontsize=10, loc="left", color=INK)
    return png(fig), len(u)


# ----------------------------------------------------------------------
# 図2〜3 で使う場面：赤の条件（seed 0）で 44 ステップ進めたあとの 1 ステップ
#   群れができたあとはほぼ全員が相互予期で動き、追従はめったに出ない（1 ステップに 0〜1 匹）。
#   追従と自由移動も見えるように、群れがまとまりかけている 45 ステップ目（相互予期 92・追従 6・自由移動 2）を使う
# ----------------------------------------------------------------------
T_SCENE = 44


def scene():
    m = SoldierCrabSwarm_paper2_best(seed=0, **CONDITIONS["赤"])
    m.run(T_SCENE)
    old = m.position.copy()
    old_theta = m.theta.copy()
    m.step()
    S = m.S
    z = m._compute_popularity(m.last_targets)     # このステップの人気度（乱数は使わない）
    # 窓の中心：追従・自由移動をした個体のうち、まわり（距離 7 以内）に追従・自由移動の個体が一番多いもの
    d = (old[:, None, :] - old[None, :, :] + S // 2) % S - S // 2
    near = np.abs(d).max(-1) <= 7
    other = np.isin(m.last_rule, (1, 2))
    score = np.where(other, (near & other[None, :]).sum(1) * 100 + near.sum(1), -1)
    c0 = old[int(np.argmax(score))]
    rel = lambda p: (p - c0 + S // 2) % S - S // 2
    return dict(m=m, old=old, old_theta=old_theta, z=z, rel=rel, c0=c0, S=S)


def fig_result(sc, h=9):
    m, old, rel = sc["m"], sc["old"], sc["rel"]
    ro = rel(old)
    rn = ro + m.last_displacement
    inwin = (np.abs(ro) <= h).all(1)
    fig, ax = plt.subplots(figsize=(7.4, 6.4))
    lattice(ax, h + 0.5)
    S = sc["S"]
    for x in range(-h - 1, h + 2):
        for y in range(-h - 1, h + 2):
            gx, gy = (sc["c0"][0] + x) % S, (sc["c0"][1] + y) % S
            if m.w_ma[gx, gy]:
                cell(ax, x, y, facecolor="none", edgecolor=RULE_C[0], lw=1.2, ls=(0, (2, 1.5)), zorder=1)
    for k in np.flatnonzero(inwin):
        r = m.last_rule[k]
        if r == 3:
            ax.scatter(*ro[k], s=30, marker="x", color=RULE_C[3], zorder=3, lw=1.4)
            continue
        ax.add_patch(FancyArrowPatch(ro[k], rn[k], arrowstyle="-|>", mutation_scale=9, lw=1.3,
                                     color=RULE_C[r], zorder=3, shrinkA=2, shrinkB=1))
        ax.scatter(*ro[k], s=12, color=RULE_C[r], zorder=4, lw=0)
    cnt = m.last_rule_counts
    for i in range(4):
        ax.plot([], [], color=RULE_C[i], lw=2, label=f"{RULE_N[i]}（全体で {cnt[i]} 匹）")
    ax.plot([], [], color=RULE_C[0], lw=0, marker="s", mfc="none", mec=RULE_C[0], ms=8,
            label="相互予期で動いた個体が空けたサイト")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False, fontsize=9)
    ax.set_title("矢印＝このステップの移動（× は動けなかった個体）", fontsize=10, loc="left")
    return png(fig)


# ----------------------------------------------------------------------
# 図4：向きの更新 q = V_u + ω v_u
# ----------------------------------------------------------------------
def fig_turn():
    om = 5.0
    v = np.array([1.0, 0.0]); V = np.array([np.cos(np.deg2rad(70)), np.sin(np.deg2rad(70))])
    q = V + om * v
    fig, ax = plt.subplots(figsize=(6.4, 2.6))
    ax.set_aspect("equal"); ax.axis("off")
    def arr(a, b, c, lw=2.2, ls="-"):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=14, lw=lw, color=c, ls=ls,
                                     shrinkA=0, shrinkB=0))
    arr((0, 0), om * v, INK)
    arr(om * v, om * v + V, ACCENT)
    arr((0, 0), q, MUTED, lw=1.6, ls=(0, (4, 2)))
    ax.text(om / 2, -0.32, "ω × 今の基本ベクトルの向き（長さ 5）", ha="center", va="top", fontsize=9.5)
    ax.text(om + V[0] + 0.15, om * v[1] + V[1] / 2, "今の移動の向き\n（長さ 1）", color=ACCENT, fontsize=9.5, va="center")
    ang = np.rad2deg(np.arctan2(q[1], q[0]))
    ax.text(q[0] / 2 - 0.3, q[1] / 2 + 0.28, f"新しい向き（約 {ang:.0f}° だけ曲がる）", color=MUTED, fontsize=9.5, ha="center")
    ax.set_xlim(-0.3, 7.6); ax.set_ylim(-0.9, 1.5)
    return png(fig), ang


# ----------------------------------------------------------------------
# HTML
# ----------------------------------------------------------------------
CSS = """
:root{--ink:#1F2A37;--muted:#6B7280;--line:#E4DED4;--paper:#F6F3EE;--card:#FFFFFF;--accent:#B4532A;
--ma:#D55E00;--fo:#0072B2;--fr:#009E73;--st:#8A8A8A;}
*{box-sizing:border-box}
html{scroll-behavior:smooth}
body{margin:0;background:var(--paper);color:var(--ink);
font-family:"Hiragino Sans","Yu Gothic UI","Yu Gothic","Meiryo",sans-serif;font-size:16px;line-height:1.85;}
.serif{font-family:"Hiragino Mincho ProN","Yu Mincho","YuMincho","Noto Serif JP",serif}
header{padding:64px 24px 40px;border-bottom:1px solid var(--line);background:linear-gradient(180deg,#FBF9F5,#F6F3EE)}
.hwrap{max-width:1080px;margin:0 auto}
.eyebrow{font-size:13px;letter-spacing:.14em;color:var(--accent);font-weight:600}
h1{font-size:38px;line-height:1.35;margin:10px 0 14px;font-weight:600}
.lede{font-size:17px;color:#374151;max-width:760px;margin:0}
.layout{max-width:1080px;margin:0 auto;padding:0 24px;display:grid;grid-template-columns:210px 1fr;gap:48px}
nav{position:sticky;top:0;align-self:start;padding:36px 0;font-size:14px}
nav a{display:flex;gap:10px;align-items:baseline;color:var(--muted);text-decoration:none;padding:5px 0;border-left:2px solid transparent;padding-left:12px}
nav a:hover{color:var(--ink);border-left-color:var(--accent)}
nav .n{font-variant-numeric:tabular-nums;color:var(--accent);font-weight:600;min-width:1.2em}
main{padding:36px 0 96px;min-width:0}
section{margin:0 0 64px}
h2{font-size:26px;font-weight:600;margin:0 0 6px;display:flex;align-items:center;gap:14px}
.badge{flex:none;width:40px;height:40px;border-radius:50%;background:var(--ink);color:#fff;display:grid;place-items:center;
font-size:18px;font-family:"Yu Gothic UI","Meiryo",sans-serif}
.sub{color:var(--muted);margin:0 0 18px;padding-left:54px;font-size:14px}
p{margin:0 0 14px}
.card{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:22px 24px;margin:18px 0}
figure{margin:20px 0;background:var(--card);border:1px solid var(--line);border-radius:14px;padding:16px}
figure img{width:100%;height:auto;display:block}
figcaption{font-size:13.5px;color:var(--muted);margin-top:8px;line-height:1.7}
.eq{background:#FBF9F5;border-left:3px solid var(--accent);border-radius:0 10px 10px 0;padding:12px 18px;margin:16px 0;
font-family:"Cambria Math","Cambria","Times New Roman",serif;font-size:17px;overflow-x:auto}
.eq small{font-family:"Yu Gothic UI","Meiryo",sans-serif;font-size:13px;color:var(--muted);display:block;margin-top:4px}
.eq i{font-style:italic}
ul.pts{margin:8px 0 14px;padding-left:1.2em}
ul.pts li{margin:4px 0}
.star{display:inline-block;background:#F7E3D8;color:var(--accent);border-radius:6px;padding:0 7px;font-size:13px;font-weight:600;margin-right:4px}
details{margin:14px 0;border:1px solid var(--line);border-radius:10px;background:var(--card)}
summary{cursor:pointer;padding:10px 16px;font-size:14px;color:var(--muted)}
pre{margin:0;padding:14px 18px;border-top:1px solid var(--line);overflow-x:auto;font-size:13px;line-height:1.6;
font-family:"Cascadia Code","Consolas",monospace;background:#FCFBF9}
code{font-family:"Cascadia Code","Consolas",monospace;font-size:.88em;background:#EFEAE2;border-radius:4px;padding:1px 5px}
pre code{background:none;padding:0}
/* 全体の流れ */
.flow{display:grid;grid-template-columns:repeat(6,1fr);gap:10px;margin:22px 0 8px}
.flow a{text-decoration:none;color:inherit;background:var(--card);border:1px solid var(--line);border-radius:12px;padding:12px 12px 14px;position:relative;transition:.15s}
.flow a:hover{border-color:var(--ink);transform:translateY(-2px)}
.flow .k{font-size:12px;color:var(--muted)}
.flow .t{font-weight:600;font-size:15px;line-height:1.4;margin-top:2px}
.flow .d{font-size:12.5px;color:var(--muted);line-height:1.55;margin-top:6px}
.flow a.m{border-top:4px solid var(--ma)} .flow a.f{border-top:4px solid var(--fo)} .flow a.r{border-top:4px solid var(--fr)}
.flow a.p{border-top:4px solid var(--line)}
.bracket{display:grid;grid-template-columns:repeat(6,1fr);gap:10px;font-size:12.5px;color:var(--muted);margin-bottom:6px}
.bracket div{grid-column:3/6;border-top:1.5px solid var(--muted);text-align:center;padding-top:4px;position:relative}
.bracket div:before,.bracket div:after{content:"";position:absolute;top:-1.5px;height:7px;border-left:1.5px solid var(--muted)}
.bracket div:before{left:0}.bracket div:after{right:0}
.rule{display:inline-block;width:.8em;height:.8em;border-radius:2px;vertical-align:-1px;margin-right:4px}
table{border-collapse:collapse;width:100%;font-size:14.5px}
th,td{border-bottom:1px solid var(--line);padding:9px 10px;text-align:left;vertical-align:top}
th{font-weight:600;color:var(--muted);font-size:13px}
td.v{font-variant-numeric:tabular-nums;white-space:nowrap}
.state{display:grid;grid-template-columns:repeat(3,1fr);gap:12px}
.state div{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:14px 16px}
.state b{display:block;font-size:15px}
.state span{font-size:13.5px;color:var(--muted)}
.algo{counter-reset:l;font-size:13.5px}
footer{border-top:1px solid var(--line);padding:24px;color:var(--muted);font-size:13px;text-align:center}
@media (max-width:860px){.layout{grid-template-columns:1fr}nav{display:none}.flow,.bracket{grid-template-columns:repeat(2,1fr)}
.bracket{display:none}.state{grid-template-columns:1fr}h1{font-size:30px}}
"""


# ----------------------------------------------------------------------
# 小さな例（論文 図1b のように、4 匹・P=3・L=2）：②〜⑤ を同じ例で順に見せる
#   A〜D の位置と 3 本ずつの候補（1 本目＝基本ベクトル）は、手で決めた例。処理の決まりはモデルと同じ
#   順番の例は A → B → C → D
# ----------------------------------------------------------------------
TOY_POS = {"A": (1, 3), "B": (1, 1), "C": (3, 0), "D": (0, 5)}
TOY_VEC = {"A": [(2, 0), (2, -1), (1, -1)],
           "B": [(2, 0), (2, 1), (1, 1)],
           "C": [(0, 2), (1, 2), (1, 1)],
           "D": [(1, -2), (2, -1), (0, -2)]}
TOY_N = 6
POP_FILL = "#F6C9B8"     # 人気のサイト（論文 図1b の薄い赤）
CHI_FILL = "#CFE3F3"     # wanderer が空けたサイト χ=1（論文 図1b の薄い青）


def toy_logic():
    """モデルと同じ決まり（1匹1票の人気度、③→④→⑤）で、小さな例の行き先を決める"""
    occ0 = set(TOY_POS.values())
    tgt = {k: [(x + dx, y + dy) for dx, dy in TOY_VEC[k]] for k, (x, y) in TOY_POS.items()}
    zeta = {}
    for k, ts in tgt.items():
        for s in set(ts):
            if s not in occ0:                      # 式(5)：空いているサイトだけで数える
                zeta[s] = zeta.get(s, 0) + 1
    order = ["A", "B", "C", "D"]
    new, rule, UN, chi = dict(TOY_POS), {}, set(), set()
    for k in order:                                # ③ 式(6)〜(9)
        ok = [s for s in tgt[k] if s not in occ0 and s not in UN]
        if not ok or max(zeta.get(s, 0) for s in ok) <= 1:
            continue
        m = max(zeta.get(s, 0) for s in ok)
        s = [s for s in ok if zeta.get(s, 0) == m][0]   # この例では同率は出ない
        chi.add(TOY_POS[k]); UN.add(s); new[k] = s; rule[k] = 0
    occ = set(new.values())
    for k in order:                                # ④ 式(10)
        if k in rule:
            continue
        ok = [s for s in tgt[k] if s in chi and s not in occ]
        if ok:
            occ.discard(new[k]); new[k] = ok[0]; occ.add(ok[0]); rule[k] = 1
    for k in order:                                # ⑤ 式(11)
        if k in rule:
            continue
        ok = [s for s in tgt[k] if s not in occ]
        if ok:
            s = ok[-1]
            occ.discard(new[k]); new[k] = s; occ.add(s); rule[k] = 2
        else:
            rule[k] = 3
    return tgt, zeta, new, rule, chi


def toy_axes(figsize=(4.2, 4.2)):
    fig, ax = plt.subplots(figsize=figsize)
    n = TOY_N
    for v in range(n + 1):
        ax.plot([v - 0.5, v - 0.5], [-0.5, n - 0.5], color="#9AA0A6", lw=0.8, zorder=1)
        ax.plot([-0.5, n - 0.5], [v - 0.5, v - 0.5], color="#9AA0A6", lw=0.8, zorder=1)
    ax.set_xlim(-0.6, n - 0.4); ax.set_ylim(-0.6, n - 0.4); ax.set_aspect("equal"); ax.axis("off")
    return fig, ax


def toy_crab(ax, k, x, y, ghost=False):
    if ghost:
        cell(ax, x, y, facecolor="none", edgecolor=INK, lw=1.2, ls=(0, (2, 2)), zorder=2)
        ax.text(x, y, k, ha="center", va="center", fontsize=11, color=MUTED, zorder=3)
    else:
        cell(ax, x, y, facecolor=INK, lw=0, zorder=4)
        ax.text(x, y, k, ha="center", va="center", fontsize=11, color="white", fontweight="bold", zorder=5)


def toy_arrow(ax, a, b, color, lw=1.6, ls="-", z=6, short=False):
    """short=True：行き先にほかの個体がいるとき、矢印をマスの手前で止める"""
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=13, lw=lw, color=color, ls=ls,
                                 shrinkA=9, shrinkB=17 if short else 4, zorder=z))


def toy_figs():
    tgt, zeta, new, rule, chi = toy_logic()
    imgs = {}
    # (a) ①② 候補と人気度
    fig, ax = toy_axes()
    for s, z in zeta.items():
        if z > 1:
            cell(ax, *s, facecolor=POP_FILL, lw=0, zorder=0.5)
            ax.text(s[0] + 0.45, s[1] + 0.42, f"ζ={z}", ha="right", va="top", fontsize=8.5, color=ACCENT, zorder=7)
    for k, p in TOY_POS.items():
        toy_crab(ax, k, *p)
        for i, s in enumerate(tgt[k]):
            toy_arrow(ax, p, s, INK if i == 0 else "#C0392B", lw=1.8 if i == 0 else 1.3, ls="-" if i == 0 else (0, (3, 2)),
                      short=s in TOY_POS.values())
    imgs["toy_a"] = png(fig)
    # (b) ③ 相互予期
    fig, ax = toy_axes()
    for s in chi:
        cell(ax, *s, facecolor=CHI_FILL, lw=0, zorder=0.5)
    for k, p in TOY_POS.items():
        if rule[k] == 0:
            toy_crab(ax, k, *p, ghost=True); toy_crab(ax, k, *new[k]); toy_arrow(ax, p, new[k], RULE_C[0], lw=2.2)
        else:
            toy_crab(ax, k, *p)
    imgs["toy_b"] = png(fig)
    # (c) ④ 追従
    fig, ax = toy_axes()
    for s in chi:
        cell(ax, *s, facecolor=CHI_FILL, lw=0, zorder=0.5)
    for k, p in TOY_POS.items():
        if rule[k] == 0:
            toy_crab(ax, k, *new[k])
        elif rule[k] == 1:
            toy_crab(ax, k, *p, ghost=True); toy_crab(ax, k, *new[k]); toy_arrow(ax, p, new[k], RULE_C[1], lw=2.2)
            for s in tgt[k]:
                if s != new[k]:
                    toy_arrow(ax, p, s, "#B0B4BA", lw=1.0, ls=(0, (3, 2)), z=3)
        else:
            toy_crab(ax, k, *p)
    imgs["toy_c"] = png(fig)
    # (d) ⑤ 自由移動と、このステップの結果
    fig, ax = toy_axes()
    for k, p in TOY_POS.items():
        r = rule[k]
        if r == 3:
            toy_crab(ax, k, *p); continue
        toy_crab(ax, k, *p, ghost=True)
        toy_crab(ax, k, *new[k])
        toy_arrow(ax, p, new[k], RULE_C[r], lw=2.2 if r == 2 else 1.4)
    imgs["toy_d"] = png(fig)
    return imgs, zeta, new, rule


# ----------------------------------------------------------------------
# 全体の流れのフローチャート（SVG。ページに直接埋め込む）
# ----------------------------------------------------------------------
def flow_svg():
    """1ステップのフローチャート。③・④・⑤ はそれぞれ「全員分くり返す」ループ（ループ端の記号で囲む）。
    実装（SoldierCrabSwarm_paper2_best._move_all）と同じ順：③ を全員 → ④ を残り全員 → ⑤ をその残り全員 → ⑥ を全員"""
    W, H = 930, 1530
    el = []

    def text(x, y, s, size=15, weight=400, color=INK, anchor="middle"):
        el.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" fill="{color}" '
                  f'text-anchor="{anchor}" dominant-baseline="middle">{s}</text>')

    def box(cx, y, w, h, title, sub=None, stroke=INK, fill="#FFFFFF", rx=10, sw=1.5, tcolor=INK):
        el.append(f'<rect x="{cx - w / 2}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>')
        if sub:
            text(cx, y + h / 2 - 10, title, 15.5, 600, tcolor)
            text(cx, y + h / 2 + 12, sub, 12.5, 400, MUTED)
        else:
            text(cx, y + h / 2, title, 15, 600, tcolor)

    def loop(cx, y, w, h, title, sub, end=False, color=INK):
        """ループ端の記号（始め＝上の角を落とす、終わり＝下の角を落とす）"""
        x0, x1, c = cx - w / 2, cx + w / 2, 12
        if not end:
            pts = [(x0 + c, y), (x1 - c, y), (x1, y + c), (x1, y + h), (x0, y + h), (x0, y + c)]
        else:
            pts = [(x0, y), (x1, y), (x1, y + h - c), (x1 - c, y + h), (x0 + c, y + h), (x0, y + h - c)]
        d = " ".join(f"{a},{b}" for a, b in pts)
        el.append(f'<polygon points="{d}" fill="#FFFFFF" stroke="{color}" stroke-width="2"/>')
        text(cx, y + h / 2 - 9, title, 14.5, 600, color)
        text(cx, y + h / 2 + 12, sub, 12.5, 400, MUTED)

    def diamond(cx, cy, hw, hh, title, sub):
        el.append(f'<polygon points="{cx},{cy - hh} {cx + hw},{cy} {cx},{cy + hh} {cx - hw},{cy}" fill="#FFFFFF" stroke="{INK}" stroke-width="1.5"/>')
        text(cx, cy - 9, title, 14.5, 600)
        text(cx, cy + 13, sub, 12.5, 400, MUTED)

    def line(pts, head=True, label=None, lpos=None, color=INK):
        d = " ".join(f"{x},{y}" for x, y in pts)
        mk = ' marker-end="url(#ah)"' if head else ""
        el.append(f'<polyline points="{d}" fill="none" stroke="{color}" stroke-width="1.5"{mk}/>')
        if label:
            text(lpos[0], lpos[1], label, 13, 600, ACCENT if label == "はい" else MUTED, "start")

    def group(y, h, fill, label, color):
        el.append(f'<rect x="40" y="{y}" width="790" height="{h}" rx="16" fill="{fill}" stroke="none"/>')
        text(58, y + 20, label, 13.5, 600, color, "start")

    mx, sx = 330, 725

    def stage(y0, gfill, glabel, gcolor, ltitle, lsub, q, qsub, yes_t, yes_s, ycolor, no_t, no_color, endsub):
        """ループ1つ分。y0 はグループの上端。返り値はグループの下端"""
        group(y0, 360, gfill, glabel, gcolor)
        loop(mx, y0 + 38, 380, 50, ltitle, lsub, color=gcolor)
        line([(mx, y0 + 88), (mx, y0 + 116)])
        diamond(mx, y0 + 162, 215, 46, q, qsub)
        line([(mx, y0 + 208), (mx, y0 + 230)], label="はい", lpos=(mx + 10, y0 + 219))
        box(mx, y0 + 230, 400, 58, yes_t, yes_s, stroke=ycolor, sw=2.2)
        box(sx, y0 + 142, 180, 40, no_t, stroke=no_color)
        line([(mx + 215, y0 + 162), (sx - 90, y0 + 162)], label="いいえ", lpos=(mx + 225, y0 + 148))
        line([(mx, y0 + 288), (mx, y0 + 300)])
        line([(sx, y0 + 182), (sx, y0 + 294), (mx, y0 + 294)], head=False)
        loop(mx, y0 + 300, 380, 50, "次の個体へ", endsub, end=True, color=gcolor)
        return y0 + 360

    box(mx, 10, 260, 40, "ステップ t の開始", fill=INK, stroke=INK, rx=20, tcolor="#FFFFFF")
    box(mx, 80, 420, 58, "① 可能的遷移", "全員が行き先 τ(k, t; i) を P 本ずつ出す　式(1)〜(4)")
    box(mx, 168, 420, 58, "② 人気度", "空いているサイトごとに ζ(x, y; t) を数える　式(5)")
    box(mx, 256, 320, 40, "全員をランダムな順に並べる")
    line([(mx, 50), (mx, 80)]); line([(mx, 138), (mx, 168)]); line([(mx, 226), (mx, 256)])
    line([(mx, 296), (mx, 356)])

    y = stage(318, "#FCEFE6", "③ 相互予期", RULE_C[0],
              "③ のループ：全員を順番どおりに", "1 匹ずつ下の判定をする",
              "候補に ζ > 1 の空きサイトがある？", "式(6)",
              "一番人気のサイトへ移る（wanderer）", "式(7)(8)。元いたサイトに印 χ = 1　式(9)", RULE_C[0],
              "まだ動かない", "#9AA0A6", "全員終わるまでくり返す")
    line([(mx, y - 10), (mx, y + 56)])
    y = stage(y + 18, "#EAF2F9", "④ 追従", RULE_C[1],
              "④ のループ：③ で動かなかった個体を", "同じ順番で 1 匹ずつ",
              "候補に χ = 1 の空きサイトがある？", "式(10)",
              "そのサイトへ移る（follower）", "χ = 1 のサイトからランダムに 1 つ　式(10)", RULE_C[1],
              "まだ動かない", "#9AA0A6", "全員終わるまでくり返す")
    line([(mx, y - 10), (mx, y + 56)])
    y = stage(y + 18, "#E8F5EF", "⑤ 自由移動", RULE_C[2],
              "⑤ のループ：③④ で動かなかった個体を", "同じ順番で 1 匹ずつ",
              "候補に空きサイトがある？", "式(11)",
              "空きサイトへ移る", "空いている候補からランダムに 1 つ　式(11)", RULE_C[2],
              "その場に留まる", "#9AA0A6", "全員終わるまでくり返す")
    line([(mx, y - 10), (mx, y + 40)])
    box(mx, y + 40, 420, 58, "⑥ 向きの更新", "全員の θ を更新する　式(12)(13)")
    yb = y + 98
    line([(mx, yb), (mx, yb + 28), (900, yb + 28), (900, 30), (mx + 130, 30)], color=MUTED)
    text(892, (yb + 30) / 2, "次のステップ t + 1", 13, 600, MUTED, "end")
    H = yb + 40

    defs = (f'<defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="8" markerHeight="8" '
            f'orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{INK}"/></marker></defs>')
    return (f'<svg class="flowchart" viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg" role="img" '
            f'aria-label="1ステップの流れのフローチャート">{defs}{"".join(el)}</svg>')


# ----------------------------------------------------------------------
# HTML
# ----------------------------------------------------------------------
CSS2 = """
.flowchart{width:100%;height:auto;display:block;font-family:inherit}
.eqs{background:#FBF9F5;border-left:3px solid var(--accent);border-radius:0 10px 10px 0;padding:10px 18px;margin:16px 0;overflow-x:auto}
.eqs .row{display:grid;grid-template-columns:1fr auto;gap:16px;align-items:baseline;padding:5px 0;
font-family:"Cambria Math","Cambria","Times New Roman",serif;font-size:17px}
.eqs .no{font-family:"Yu Gothic UI","Meiryo",sans-serif;font-size:13px;color:var(--muted)}
.eqs i{font-style:italic}
.eqs b{font-weight:700}
.sym{width:100%;border-collapse:collapse;font-size:14px;margin:6px 0 16px}
.sym td{border-bottom:1px solid var(--line);padding:6px 8px;vertical-align:top}
.sym td:first-child{white-space:nowrap;font-family:"Cambria Math","Cambria","Times New Roman",serif;font-size:15.5px;width:9.5em}
.toy{display:grid;grid-template-columns:minmax(0,300px) 1fr;gap:22px;align-items:center;margin:18px 0;background:var(--card);
border:1px solid var(--line);border-radius:14px;padding:16px 20px}
.toy img{width:100%;height:auto}
.toy p{font-size:14.5px;margin:0 0 8px}
.chip{display:inline-block;width:.9em;height:.9em;border-radius:2px;vertical-align:-1px;margin:0 3px 0 0}
@media (max-width:860px){.toy{grid-template-columns:1fr}}
"""


def E(rows):
    """論文の式のブロック。rows = [(式の HTML, 番号), ...]"""
    return '<div class="eqs">' + "".join(f'<div class="row"><span>{f}</span><span class="no">({n})</span></div>' for f, n in rows) + "</div>"


def SYM(rows):
    return '<table class="sym">' + "".join(f"<tr><td>{a}</td><td>{b}</td></tr>" for a, b in rows) + "</table>"


Pk = "<b>P</b>(<i>k</i>, <i>t</i>)"
Pk1 = "<b>P</b>(<i>k</i>, <i>t</i>+1)"
th = "<i>θ</i><sub><i>k</i>,<i>t</i></sub>"
def v(i): return f"<b>v</b>(<i>k</i>, <i>t</i>; {i})"
def tau(i): return f"<i>τ</i>(<i>k</i>, <i>t</i>; {i})"
UN = "<i>U</i><sub>N</sub>"


def build(img, n_cells, ang, cnt, flow, toy):
    _, zeta, new, rule = toy
    s1 = E([(f"{Pk} = (<i>x</i>, <i>y</i>)", 1),
            (f"{v(0)} = ( <i>Int</i>(<i>L</i> cos {th}), <i>Int</i>(<i>L</i> sin {th}) )", 2),
            (f"{v('<i>i</i>')} = ( <i>Int</i>(<i>Lη</i> cos({th} + <i>ξ</i>)), <i>Int</i>(<i>Lη</i> sin({th} + <i>ξ</i>)) )", 3),
            (f"{tau('<i>i</i>')} = {Pk} + {v('<i>i</i>')}", 4)])
    s1sym = SYM([(Pk, "個体 k のステップ t での位置（格子の整数座標）"),
                 (th, "基本ベクトルの向き。個体が次のステップへ引き継ぐのは、位置とこの向きだけ"),
                 (v(0), "基本ベクトル（principal vector）。長さ L で、向き θ<sub>k,t</sub>"),
                 (f"{v('<i>i</i>')}, <i>i</i> = 1…<i>P</i>−1", "可能的遷移（potential vector）。基本ベクトルの長さを η 倍、向きを ξ だけ変えたもの"),
                 ("<i>η</i>, <i>ξ</i>", "η は [0, 1]、ξ は [−απ, απ] の一様乱数。<span class='star'>★ α 2倍</span>このモデルでは ξ を [−2απ, 2απ] から引く"),
                 ("<i>Int</i>(<i>x</i>)", "実数を整数にする。文面は X ≤ x &lt; X+1（切り捨て）。<span class='star'>★ round</span>このモデルでは四捨五入"),
                 (tau('<i>i</i>'), "可能的遷移の行き先のサイト。端は反対側につながる")])
    s2 = E([(f"<i>ζ</i>(<i>x</i>, <i>y</i>; <i>t</i>) = | {{ {tau('<i>i</i>')}, <i>k</i>∈<i>K</i>, <i>i</i>∈<i>I</i> | {tau('<i>i</i>')} = (<i>x</i>, <i>y</i>), "
             f"and for any <i>k</i>∈<i>K</i>, {Pk} ≠ (<i>x</i>, <i>y</i>) }} |", 5)])
    s3 = E([(f"<i>ζ</i>({tau('<i>i</i>')}) &gt; 1　となる <i>i</i> がある", 6),
            (f"{Pk1} = {tau('<i>s</i>')}", 7),
            (f"<i>ζ</i>({tau('<i>s</i>')}) ≥ <i>ζ</i>({tau('<i>i</i>')})　（すべての <i>i</i>∈<i>I</i>）", 8),
            (f"<i>χ</i>(<i>x</i>, <i>y</i>; <i>t</i>) = 1,　if {Pk} = (<i>x</i>, <i>y</i>) and {Pk1} ∈ {UN}", 9)])
    s3sym = SYM([("式(6)", "自分の行き先の中に、人気度が 1 より大きい（2 匹以上が指している）サイトがあれば、相互予期で動く"),
                 ("式(7)(8)", "人気度が一番高い行き先 s へ移る。一番が何か所もあるときは、基本ベクトルに向きが一番近いものを選ぶ（本文の説明）"),
                 (UN, "このステップですでに誰かが移ってきたサイトの集まり。順に動くので、だんだん増えていく"),
                 ("式(9)", "相互予期で動いた個体（wanderer）が元いたサイトに、印 χ = 1 をつける。χ はステップの初めに全部 0 に戻す")])
    s4 = E([(f"{Pk1} = <i>Rd</i> {{ (<i>x</i>, <i>y</i>) ∈ <i>S</i>×<i>S</i> | <i>χ</i>(<i>x</i>, <i>y</i>; <i>t</i>) = 1, "
             f"and for at least one <i>i</i>∈<i>I</i>, {tau('<i>i</i>')} = (<i>x</i>, <i>y</i>) }}", 10)])
    s5 = E([(f"{Pk1} = <i>Rd</i> {{ {tau('<i>i</i>')} | for any <i>j</i>∈<i>K</i>′, <b>P</b>(<i>j</i>, <i>t</i>) ≠ {tau('<i>i</i>')} "
             f"and {tau('<i>i</i>')} ∉ {UN} }}", 11)])
    s6 = E([("<b>V</b>(<i>k</i>, <i>t</i>) = " + Pk1 + " − " + Pk, 12),
            ("<b>q</b>(<i>k</i>, <i>t</i>) = <b>V</b><sub><i>u</i></sub>(<i>k</i>, <i>t</i>) + <i>ω</i> <b>v</b><sub><i>u</i></sub>(<i>k</i>, <i>t</i>; 0)", 13)])
    s6sym = SYM([("<b>V</b>(<i>k</i>, <i>t</i>)", "このステップで実際に動いたベクトル（式(12)）"),
                 ("<b>x</b><sub><i>u</i></sub>", "ベクトル <b>x</b> の単位ベクトル（長さ 1 にしたもの）。動かなかった個体は <b>V</b><sub>u</sub> = 0"),
                 ("<i>ω</i>", "今の基本ベクトルの向きを保つ重み。大きいほど向きが変わりにくい"),
                 (f"<i>θ</i><sub><i>k</i>,<i>t</i>+1</sub>", "<b>q</b>(<i>k</i>, <i>t</i>) の向きを、次のステップの基本ベクトルの向きにする")])
    zA = max(zeta.values())
    return f"""<!DOCTYPE html>
<html lang="ja"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>論文2 のベストのモデル：アルゴリズム</title><style>{CSS}{CSS2}</style></head><body>
<header><div class="hwrap">
<div class="eyebrow">論文2（Murakami et al. 2017）・相互予期モデル</div>
<h1 class="serif">ミナミコメツキガニの群れのモデルのアルゴリズム図解</h1>
<p class="lede">今のベストの設定（<code>model/MAM_basic_noVM.py</code>）の動き方を、処理の順番どおりに説明します。
各個体は「行けそうな場所」を出し合い、<b>みんなが行きたがる場所</b>を先に取り合います。この単純な決まりを全員がくり返すことで、群れが生まれます。
式は論文の付録 S1 の式(1)〜(13) をそのまま使っています。</p>
</div></header>

<div class="layout">
<nav>
<a href="#overview"><span class="n">0</span>全体の流れ</a>
<a href="#s1"><span class="n">1</span>可能的遷移</a>
<a href="#s2"><span class="n">2</span>人気度</a>
<a href="#s3"><span class="n">3</span>相互予期</a>
<a href="#s4"><span class="n">4</span>追従</a>
<a href="#s5"><span class="n">5</span>自由移動</a>
<a href="#s6"><span class="n">6</span>向きの更新</a>
<a href="#code"><span class="n">7</span>擬似コード</a>
<a href="#params"><span class="n">8</span>パラメータ</a>
</nav>
<main>

<section id="overview">
<h2><span class="badge">0</span>全体の流れ</h2>
<p class="sub">1 ステップのフローチャート</p>
<p>世界は <b>S×S = 50×50</b> の格子で、端は反対側につながっています（トーラス）。1 マス（サイト）には 1 匹しか入れません。
N = 100 匹の個体が、それぞれ<b>位置</b> {Pk} と<b>基本ベクトルの向き</b> {th} を持っています。</p>
<figure style="padding:18px 14px">{flow}<figcaption>
③・④・⑤ は、それぞれ<b>全員分をくり返してから</b>次へ進みます（上下の角を落とした記号がループの始めと終わり）。相互予期できる個体が先に全員動き、残りの個体はそのあとで、空いたサイトへ追従するか、自由に動きます。向きの更新 ⑥ は、全員が動き終わってからまとめて行います。
ひし形の中の式の番号は、論文の付録 S1 の式です。</figcaption></figure>
<p>この先の ②〜⑤ では、論文の図1(b) と同じように、<b>4 匹（A〜D）・候補 3 本ずつ</b>の小さな例で、1 ステップを順に追っていきます。
順番は A → B → C → D とします。</p>
</section>

<section id="s1">
<h2><span class="badge">1</span>可能的遷移：行けそうな場所を出す</h2>
<p class="sub">付録の式(1)〜(4)</p>
<p>各個体は、基本ベクトルを中心に向きと長さを少しずつ変えた <b>P 本</b>の候補（可能的遷移）を作ります。</p>
{s1}
{s1sym}
<figure><img src="{img['trans']}" alt="1個体の可能的遷移"><figcaption>
θ = 0（右向き）の個体が出した P = 40 本の候補（α = 0.2）。灰色の点が Int をかける前、色のついたマスが四捨五入したあとの行き先 τ。
この例では 40 本が {n_cells} 個のサイトに重なっていて、同じサイトを何本も選ぶことがよくあります。</figcaption></figure>
</section>

<section id="s2">
<h2><span class="badge">2</span>人気度：候補が重なるところ</h2>
<p class="sub">付録の式(5)</p>
<p>人気度 ζ は、<b>そのサイトを行き先にしている候補の数</b>です。何匹もの候補が重なるサイトほど、人気が高くなります。
ただし数えるのは、<b>誰もいないサイトだけ</b>です。</p>
{s2}
<div class="toy"><img src="{img['toy_a']}" alt="人気度の例"><div>
<p>黒いマスが個体、矢印が候補です（濃い実線が基本ベクトル、赤い点線がそれ以外）。</p>
<p>矢印の先が<b>重なったサイト</b>が人気のサイトです（<span class="chip" style="background:{POP_FILL}"></span>）。
この例では A・B・C の 3 匹が指すサイトが ζ = {zA}、A・B が指すサイトが ζ = 2。</p>
<p>D の基本ベクトルの先には A がいるので、そのサイトは数えません。</p>
</div></div>
<p><b>このモデルの数え方：</b>同じ個体が同じサイトを何本の候補で指していても、<b>1 匹 1 票</b>と数えます（P = 40 だと 1 匹の候補が同じサイトに何本も重なるため）。</p>
</section>

<section id="s3">
<h2><span class="badge">3</span>相互予期：一番人気の空きサイトへ</h2>
<p class="sub">付録の式(6)〜(9)</p>
<p>全員をランダムな順に並べ、1 匹ずつ順に（非同期に）決めていきます。</p>
{s3}
{s3sym}
<div class="toy"><img src="{img['toy_b']}" alt="相互予期の例"><div>
<p><b>A</b>：候補のうち ζ = {zA} のサイトが一番人気 → そこへ移る（<span class="chip" style="background:var(--ma)"></span>相互予期）。</p>
<p><b>B</b>：ζ = {zA} のサイトはもう A が入った（{UN} に入った）ので、残りで一番人気の ζ = 2 のサイトへ移る。</p>
<p><b>C・D</b>：残っている候補の人気度がどれも 1 以下なので、③ では動かない。</p>
<p>A・B が元いたサイトに印 χ = 1 がつく（<span class="chip" style="background:{CHI_FILL}"></span>）。</p>
</div></div>
<p>実装では、行き先にできるのは<b>ステップの最初に空いていた</b>サイト（式(5) で人気度を数えたサイト）で、
<b>まだ誰も入っていない</b>（{UN} に入っていない）ものだけです。</p>
</section>

<section id="s4">
<h2><span class="badge">4</span>追従：前の個体が空けた場所へ</h2>
<p class="sub">付録の式(10)</p>
<p>③ で動かなかった個体は、自分の行き先の中に<b>印 χ = 1 のサイト（wanderer が空けたサイト）</b>があれば、その中からランダムに 1 つ選んで移ります（follower）。<i>Rd J</i> は「集まり J からランダムに 1 つ選ぶ」という意味です。</p>
{s4}
<div class="toy"><img src="{img['toy_c']}" alt="追従の例"><div>
<p><b>D</b>：基本ベクトルの先は、さっきまで A がいたサイト。A が ③ で抜けて χ = 1 になったので、そこへ入る（<span class="chip" style="background:var(--fo)"></span>追従）。</p>
<p><b>C</b>：行き先に χ = 1 のサイトがないので、④ でも動かない。</p>
</div></div>
<p>前を行く個体が抜けた穴に、後ろの個体が入っていく動きです。追従で空いたサイトには印をつけないので、追従が何段もつながることはありません。</p>
</section>

<section id="s5">
<h2><span class="badge">5</span>自由移動：残りの個体</h2>
<p class="sub">付録の式(11)</p>
<p>③ にも ④ にも当てはまらなかった個体は、自分の行き先のうち<b>今空いているサイト</b>からランダムに 1 つ選んで移ります。
<i>K</i>′ はまだ動いていない個体の集まりで、「その個体たちがいるサイトでも、{UN} でもない」＝今空いている、という意味です。
空いている行き先が 1 つもなければ、その場に留まります。</p>
{s5}
<div class="toy"><img src="{img['toy_d']}" alt="自由移動とステップの結果"><div>
<p><b>C</b>：空いている行き先からランダムに 1 つ選んで移る（<span class="chip" style="background:var(--fr)"></span>自由移動）。</p>
<p>これで全員の行き先が決まりました。点線のマスが元の位置です。</p>
</div></div>
<figure><img src="{img['result']}" alt="実際の群れの1ステップ"><figcaption>
実際の群れ（P = 40・α = 0.2、seed 0 の 45 ステップ目）の一部分で、③〜⑤ がどう起きたか。色が使われたルール。この 1 ステップでは、全体の 100 匹のうち
<span class="rule" style="background:var(--ma)"></span>相互予期 {cnt[0]} 匹、
<span class="rule" style="background:var(--fo)"></span>追従 {cnt[1]} 匹、
<span class="rule" style="background:var(--fr)"></span>自由移動 {cnt[2]} 匹、
<span class="rule" style="background:var(--st)"></span>留まる {cnt[3]} 匹。
点線の枠は wanderer が空けたサイトで、青い矢印（追従）はそこへ入っています。</figcaption></figure>
<p>群れがまとまると人気度 2 以上のサイトがどこにでもできるので、ほぼ全員が ③ で動き、④⑤ はめったに起きません。この図は、群れがまとまりかけている途中のステップを選んでいます。</p>
</section>

<section id="s6">
<h2><span class="badge">6</span>向きの更新：動いた向きを少し混ぜる</h2>
<p class="sub">付録の式(12)(13)</p>
<p>全員が動き終わったら、各個体の基本ベクトルの向きを更新します。「今動いた向き」と「ω 倍した今の基本ベクトルの向き」を足し合わせ、その向きを新しい θ にします。</p>
{s6}
{s6sym}
<figure><img src="{img['turn']}" alt="向きの更新"><figcaption>
今の向きから 70° 横に動いた場合（ω = 5）。新しい向きは約 {ang:.0f}° しか曲がりません。
向きは急には変わらず、実際に動いた方へ少しずつ寄っていきます。</figcaption></figure>
<p>相互予期や追従でまわりと同じ方向に動いた個体は、その方向へ θ が寄っていきます。これがくり返されて、群れ全体の向きがそろっていきます。</p>
</section>

<section id="code">
<h2><span class="badge">7</span>擬似コード</h2>
<p class="sub">1 ステップ分。実装は <code>SoldierCrabSwarm_paper2_best.step()</code></p>
<details open><summary>1 ステップの処理</summary><pre><code># ① 可能的遷移　式(1)〜(4)
for 各個体 k:
    τ[k] = [ P(k,t) + round(L·η·(cos(θk+ξ), sin(θk+ξ))) を P 本 ]   # i=0 は η=1, ξ=0
# ② 人気度　式(5)（空いているサイトだけ、1 匹 1 票）
ζ[s] = 行き先に s を含む個体の数

空き0 = ステップ開始時に空いているサイト
U_N = {{}};  χ = 0
順番 = 全員をランダムに並べたもの

# ③ 相互予期　式(6)〜(9)
for k in 順番:
    使える = [s in τ[k] if s in 空き0 かつ s not in U_N]
    if 使える が空 or max ζ[使える] ≤ 1: continue          # 式(6)
    s = ζ が最大のもの（同率なら θk に向きが一番近いもの）   # 式(7)(8)
    χ[今の場所] = 1;  k を s へ移す;  U_N に s を足す         # 式(9)

# ④ 追従　式(10)
for k in 順番 (③で動いた個体以外):
    候補 = [s in τ[k] if χ[s] == 1 かつ 今空いている]
    あれば ランダムに 1 つへ移す

# ⑤ 自由移動　式(11)
for k in 残り:
    空いている τ[k] があれば ランダムに 1 つへ移す、なければ留まる

# ⑥ 向きの更新　式(12)(13)
for 各個体 k:
    q = (動いたベクトルの単位ベクトル) + ω · (基本ベクトルの単位ベクトル)
    θk = q の向き</code></pre></details>
<details><summary>使い方</summary><pre><code>from model.MAM_basic_paper2_best import SoldierCrabSwarm_paper2_best, CONDITIONS
m = SoldierCrabSwarm_paper2_best(seed=0, **CONDITIONS["赤"])   # P=40, α=0.2
history = m.run(1500, record_history=True)                    # 位置の履歴 (1501, N, 2)
m.last_rule          # 直前のステップで各個体が使ったルール（0 相互予期 / 1 追従 / 2 自由移動 / 3 留まる）</code></pre></details>
</section>

<section id="params">
<h2><span class="badge">8</span>パラメータ</h2>
<p class="sub">既定値（論文2 の値）</p>
<div class="card" style="padding:8px 20px">
<table>
<tr><th>記号</th><th>既定値</th><th>意味</th></tr>
<tr><td>N</td><td class="v">100</td><td>個体数</td></tr>
<tr><td>S</td><td class="v">50</td><td>格子の一辺（S×S のトーラス）</td></tr>
<tr><td>L</td><td class="v">6</td><td>基本ベクトルの長さ（the length of principal vector）。1 ステップで動ける最大の距離</td></tr>
<tr><td>P</td><td class="v">40</td><td>可能的遷移の本数（number of potential vectors）。基本ベクトルを含む。多いほど候補が重なりやすく、人気度が高くなる</td></tr>
<tr><td>α</td><td class="v">0.2</td><td>候補の向きのばらつき（angle defining the amplitude of angular noise）。ξ を [−2απ, 2απ] から引く（★ 2 倍）</td></tr>
<tr><td>ω</td><td class="v">5</td><td>今の基本ベクトルの向きを保つ重み（the weight of the previous principal vector）</td></tr>
<tr><td>c</td><td class="v">2</td><td>相互予期に必要な人気度の下限。式(6) の「ζ &gt; 1」を ζ ≥ 2 と書いたもの</td></tr>
</table></div>
</section>

</main></div>
<footer>研究/モデル検証/検証/report_scripts/論文2/make_paper2_best_algo_html.py で作成。式は論文2 の付録 S1、小さな例は論文の図1(b) にならって作ったもの。実際の群れの図はモデルを動かして描いた（P = 40・α = 0.2、seed 0、45 ステップ目）。</footer>
</body></html>
"""


if __name__ == "__main__":
    img = {}
    img["trans"], n_cells = fig_transitions()
    sc = scene()
    img["result"] = fig_result(sc)
    img["turn"], ang = fig_turn()
    toy_imgs, zeta, new, rule = toy_figs()
    img.update(toy_imgs)
    html = build(img, n_cells, ang, sc["m"].last_rule_counts, flow_svg(), (toy_imgs, zeta, new, rule))
    with open(OUT, "w", encoding="utf-8") as f:
        f.write(html)
    print("保存:", OUT, f"{len(html) / 1e6:.1f} MB")
    print("小さな例：ζ =", zeta, " ルール =", rule)
