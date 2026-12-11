"""論文2 のベストのモデル（model/MAM_basic_paper2_best.py）が、1ステップの中でどう動くかを説明する HTML を作る。

12/4 に作った「ベストのモデルの挙動.html」（make_paper2_best_html.py）を、12/11 にアルゴリズムの説明だけのページに作り直した。
検証の結果（論文の図との比較など）は入れていない。それは 研究/検証/論文2/ の md にある。

出力：研究/検証/論文2/ベストのモデルのアルゴリズム.html（図は base64 で埋め込むので、この1ファイルだけで見られる）
図は、このスクリプトでモデルを実際に動かして描く（赤の条件 P=40・α=0.2、seed 0 で 300 ステップ進めたあとの 1 ステップ）。
実行：python 研究/検証/report_scripts/make_paper2_best_algo_html.py（10 秒ほど）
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

HERE = os.path.dirname(os.path.abspath(__file__))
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


def fig_popularity(sc, h=9):
    m, old, z, rel, S = sc["m"], sc["old"], sc["z"], sc["rel"], sc["S"]
    ro = rel(old)
    inwin = (np.abs(ro) <= h).all(1)
    # 注目する1個体：窓の中央近くで、相互予期で動いた個体
    cand = np.flatnonzero(inwin & (m.last_rule == 0))
    k = int(cand[np.argmin(np.abs(ro[cand]).sum(1))])
    tk = rel(m.last_targets[k])
    newk = rel(m.position[k])

    fig, axs = plt.subplots(1, 2, figsize=(11, 5.4))
    # (a) 1個体の行き先の候補
    ax = axs[0]; lattice(ax, h)
    for x, y in np.unique(tk, axis=0):
        if abs(x) <= h and abs(y) <= h:
            cell(ax, x, y, facecolor=ACCENT, alpha=0.22, lw=0, zorder=1)
    ax.scatter(ro[inwin, 0], ro[inwin, 1], s=26, color=INK, zorder=3, lw=0)
    ax.scatter(*ro[k], s=70, color=ACCENT, zorder=4, edgecolor="white", lw=1)
    th = sc["old_theta"][k]
    ax.annotate("", xy=(ro[k, 0] + 6 * np.cos(th), ro[k, 1] + 6 * np.sin(th)), xytext=ro[k],
                arrowprops=dict(arrowstyle="-|>", lw=1.6, color=ACCENT, mutation_scale=12), zorder=4)
    ax.set_title("(a) オレンジの個体の候補（薄いマス）。黒はほかの個体", fontsize=10, loc="left")

    # (b) 人気度
    ax = axs[1]; lattice(ax, h)
    cmap = LinearSegmentedColormap.from_list("z", ["#FFFFFF", "#F3D9C9", "#DE9A75", ACCENT, "#6E2C12"])
    zmax = 0
    for x in range(-h, h + 1):
        for y in range(-h, h + 1):
            gx, gy = (sc["c0"][0] + x) % S, (sc["c0"][1] + y) % S
            zmax = max(zmax, z[gx, gy])
    occ_rel = {tuple(p) for p in ro[inwin]}
    for x in range(-h, h + 1):
        for y in range(-h, h + 1):
            gx, gy = (sc["c0"][0] + x) % S, (sc["c0"][1] + y) % S
            v = z[gx, gy]
            if (x, y) in occ_rel or v == 0:
                continue
            cell(ax, x, y, facecolor=cmap(v / zmax), lw=0, zorder=1)
            ax.text(x, y, str(v), ha="center", va="center", fontsize=6.5,
                    color="white" if v / zmax > 0.55 else INK, zorder=2)
    ax.scatter(ro[inwin, 0], ro[inwin, 1], s=26, color=INK, zorder=3, lw=0)
    ax.scatter(*ro[k], s=70, color=ACCENT, zorder=4, edgecolor="white", lw=1)
    cell(ax, *newk, facecolor="none", edgecolor=INK, lw=2, zorder=5)
    ax.set_title("(b) 人気度 ζ（そのサイトを候補に入れた個体の数）", fontsize=10, loc="left")
    return png(fig)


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


def build(img, n_cells, ang, cnt):
    c = CONDITIONS
    return f"""<!DOCTYPE html>
<html lang="ja"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>論文2 のベストのモデル：アルゴリズム</title><style>{CSS}</style></head><body>
<header><div class="hwrap">
<div class="eyebrow">論文2（Murakami et al. 2017）・相互予期モデル</div>
<h1 class="serif">ミナミコメツキガニの群れのモデルは、<br>1 ステップの中で何をしているか</h1>
<p class="lede">今のベストの設定（<code>model/MAM_basic_paper2_best.py</code>）の動き方を、処理の順番どおりに説明します。
各個体は「行けそうな場所」を出し合い、<b>みんなが行きたがる場所</b>を先に取り合います。この単純な決まりを全員がくり返すことで、群れが生まれます。</p>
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
<p class="sub">世界と個体が持っているもの、1 ステップの 6 段階</p>
<p>世界は <b>S×S = 50×50</b> の格子で、端は反対側につながっています（トーラス）。1 マス（サイト）には 1 匹しか入れません。
N = 100 匹の個体が、それぞれ次の 3 つを持っています。</p>
<div class="state">
<div><b>位置</b><span>いるサイトの整数座標 (x, y)</span></div>
<div><b>基本ベクトルの向き θ</b><span>進みたい方向。長さは全員共通の L = 6</span></div>
<div><b>ほかには何も持たない</b><span>速さや記憶は持たない。次のステップに引き継ぐのは位置と θ だけ</span></div>
</div>
<p style="margin-top:18px">1 ステップでは、次の 6 段階を順に行います。③〜⑤ は「全員の行き先を決める」部分で、
<b>相互予期できる個体が先、残りがあと</b>という優先順位になっています。</p>
<div class="flow">
<a href="#s1" class="p"><div class="k">①</div><div class="t">可能的遷移</div><div class="d">行けそうな場所を P 本ずつ出す</div></a>
<a href="#s2" class="p"><div class="k">②</div><div class="t">人気度</div><div class="d">各サイトが何匹の候補に入ったかを数える</div></a>
<a href="#s3" class="m"><div class="k">③</div><div class="t">相互予期</div><div class="d">一番人気の空きサイトへ移る</div></a>
<a href="#s4" class="f"><div class="k">④</div><div class="t">追従</div><div class="d">③で空いたサイトへ入る</div></a>
<a href="#s5" class="r"><div class="k">⑤</div><div class="t">自由移動</div><div class="d">候補の空きサイトへランダムに</div></a>
<a href="#s6" class="p"><div class="k">⑥</div><div class="t">向きの更新</div><div class="d">動いた向きを θ に少し混ぜる</div></a>
</div>
<div class="bracket"><div>行き先を決める（③→④→⑤ の順に、全員について）</div></div>
<p>③〜⑤ のどれにも当てはまらない個体は、その場に留まります。</p>
</section>

<section id="s1">
<h2><span class="badge">1</span>可能的遷移：行けそうな場所を出す</h2>
<p class="sub">付録の式(1)〜(3)</p>
<p>各個体は、基本ベクトルを中心に少しずつ向きと長さを変えた <b>P = 40 本</b>の候補を作ります。
1 本目（i = 0）は基本ベクトルそのもの、残りは向きを ±2απ の範囲、長さを 0〜L の範囲でランダムに変えたものです。
最後に座標を四捨五入して、格子のサイトに合わせます。</p>
<div class="eq"><i>v</i>(<i>k</i>, <i>t</i>; <i>i</i>) = Int( <i>L</i>·<i>η</i>·(cos(<i>θ</i><sub><i>k</i></sub> + <i>ξ</i>), sin(<i>θ</i><sub><i>k</i></sub> + <i>ξ</i>)) )
<small>η は 0〜1、ξ は −2απ〜2απ の一様乱数。i = 0 だけは η = 1、ξ = 0。Int は四捨五入。</small></div>
<figure><img src="{img['trans']}" alt="1個体の可能的遷移"><figcaption>
θ = 0（右向き）の個体が出した 40 本の候補。灰色の点が四捨五入する前、色のついたマスが四捨五入したあとの行き先。
この例では 40 本が {n_cells} 個のサイトに重なっていて、同じサイトを何本も選ぶことがよくあります。</figcaption></figure>
<ul class="pts">
<li><span class="star">★ α 2倍</span>付録の文面では ξ は [−απ, απ]。本文の「α = 0.5 でほぼ全方向」に合わせて 2 倍に読んでいます。</li>
<li><span class="star">★ round</span>文面の Int は切り捨て（floor）。切り捨てだと行き先が平均 (−0.5, −0.5) ずれるので、四捨五入にしています。</li>
<li>α が小さいほど候補はまっすぐ前に集まり、大きいほど横や後ろにも広がります。</li>
</ul>
</section>

<section id="s2">
<h2><span class="badge">2</span>人気度：みんなの候補を重ねる</h2>
<p class="sub">付録の式(4)(5)</p>
<p>全員の候補を重ねて、<b>各サイトが何匹の候補に入っているか</b>を数えます。これが人気度 ζ です。
同じ個体が同じサイトを何本の候補で選んでいても、<b>1 匹 1 票</b>と数えます。</p>
<div class="eq"><i>ζ</i>(<i>x</i>, <i>y</i>; <i>t</i>) = （サイト (x, y) を候補に入れている個体の数）</div>
<figure><img src="{img['pop']}" alt="人気度"><figcaption>
実際の群れ（赤の条件 P = 40・α = {c['赤']['alpha']}、seed 0 の 45 ステップ目）の一部分。
(a) は 1 匹の候補、(b) は全員の候補を重ねた人気度。個体が密に並んだ群れの前の方に、人気の高いサイトが集まります。
(b) の黒い枠は、オレンジの個体が次の ③ で実際に移ったサイト。もっと人気の高い候補は、ステップの最初にふさがっていたか、先に順番が来た個体に取られていました。</figcaption></figure>
</section>

<section id="s3">
<h2><span class="badge">3</span>相互予期：一番人気の空きサイトへ</h2>
<p class="sub">付録の式(6)〜(9)</p>
<p>全員をランダムな順に並べ、1 匹ずつ次のように決めます。</p>
<div class="card">
<ol style="margin:0;padding-left:1.3em">
<li>自分の候補のうち、<b>ステップの最初に空いていた</b>サイトで、<b>このステップでまだ誰も入っていない</b>ものだけを見る。</li>
<li>その中で人気度 ζ が一番高いサイトを選ぶ。ただし ζ が <b>c = 2 に届かなければ、相互予期はしない</b>（自分しか行きたがらない場所には行かない）。</li>
<li>一番人気が何か所もあるときは、<b>基本ベクトルと向きが一番近い</b>ものを選ぶ（それでも同じならランダム）。</li>
<li>そのサイトへ移る。移った個体を「wanderer」と呼び、<b>元いたサイトに印</b>をつけておく（④で使う）。</li>
</ol></div>
<p>「他の個体も行きたがっている場所」は、群れが進もうとしている方向にあります。そこへ先に動くことで、個体どうしが互いの動きを予期し合う形になります。</p>
</section>

<section id="s4">
<h2><span class="badge">4</span>追従：前の個体が空けた場所へ</h2>
<p class="sub">付録の式(10)</p>
<p>③で動かなかった個体を、③と同じ順に見ていきます。自分の候補の中に、<b>wanderer が空けたサイト（印のついたサイト）で今も空いているもの</b>があれば、その中からランダムに 1 つ選んで入ります。</p>
<p>前を行く個体が抜けた穴に、後ろの個体が入っていく動きです。追従で空いたサイトには印をつけないので、追従が何段もつながることはありません。</p>
</section>

<section id="s5">
<h2><span class="badge">5</span>自由移動：残りの個体</h2>
<p class="sub">付録の式(11)</p>
<p>③にも④にも当てはまらなかった個体は、自分の候補のうち<b>今空いているサイト</b>からランダムに 1 つ選んで移ります。
空いている候補が 1 つもなければ、その場に留まります。</p>
<figure><img src="{img['result']}" alt="1ステップの結果"><figcaption>
②と同じ場面で、③〜⑤ の結果。色が使われたルール。この 1 ステップでは、全体の 100 匹のうち
<span class="rule" style="background:var(--ma)"></span>相互予期 {cnt[0]} 匹、
<span class="rule" style="background:var(--fo)"></span>追従 {cnt[1]} 匹、
<span class="rule" style="background:var(--fr)"></span>自由移動 {cnt[2]} 匹、
<span class="rule" style="background:var(--st)"></span>留まる {cnt[3]} 匹。
点線の枠は wanderer が空けたサイトで、青い矢印（追従）はそこへ入っています。</figcaption></figure>
<p>群れがまとまると人気度 c = 2 以上のサイトがどこにでもできるので、ほぼ全員が③で動き、④⑤ はめったに起きません。この図は、群れがまとまりかけている途中のステップを選んでいます。</p>
</section>

<section id="s6">
<h2><span class="badge">6</span>向きの更新：動いた向きを少し混ぜる</h2>
<p class="sub">付録の式(12)(13)</p>
<p>全員が動き終わったら、各個体の基本ベクトルの向き θ を更新します。
「今の基本ベクトルの向き」を ω = 5 倍、「今動いた向き」を 1 倍で足し合わせ、その方向を新しい θ にします。</p>
<div class="eq"><i>q</i> = <i>V</i><sub>u</sub> + <i>ω</i>·<i>v</i><sub>u</sub>(<i>k</i>, <i>t</i>; 0),　<i>θ</i><sub><i>k</i></sub>(<i>t</i>+1) = arg <i>q</i>
<small>V<sub>u</sub>：今のステップの移動の単位ベクトル（留まったら 0）。v<sub>u</sub>(k,t;0)：四捨五入した基本ベクトルの単位ベクトル。</small></div>
<figure><img src="{img['turn']}" alt="向きの更新"><figcaption>
今の向きから 70° 横に動いた場合。ω = 5 なので、新しい向きは約 {ang:.0f}° しか曲がりません。
向きは急には変わらず、実際に動いた方へ少しずつ寄っていきます。</figcaption></figure>
<p>相互予期や追従でまわりと同じ方向に動いた個体は、その方向へ θ が寄っていきます。これがくり返されて、群れ全体の向きがそろっていきます。</p>
</section>

<section id="code">
<h2><span class="badge">7</span>擬似コード</h2>
<p class="sub">1 ステップ分。実装は <code>SoldierCrabSwarm_paper2_best.step()</code></p>
<details open><summary>1 ステップの処理</summary><pre><code># ① 可能的遷移
for 各個体 k:
    候補[k] = [ round(L·η·(cos(θk+ξ), sin(θk+ξ))) を P 本 ]   # i=0 は η=1, ξ=0
# ② 人気度（1 匹 1 票）
ζ[s] = 候補に s を含む個体の数

空き0 = ステップ開始時に空いているサイト
順番 = 全員をランダムに並べたもの

# ③ 相互予期
for k in 順番:
    使える = [s in 候補[k] if s in 空き0 かつ まだ誰も入っていない]
    if 使える が空 or max ζ[使える] < c: continue
    s = ζ が最大のもの（同率なら θk に向きが一番近いもの）
    印[今の場所] = 1;  k を s へ移す;  k は wanderer

# ④ 追従
for k in 順番 (wanderer 以外):
    s の候補 = [s in 候補[k] if 印[s] == 1 かつ 今空いている]
    あれば ランダムに 1 つへ移す

# ⑤ 自由移動
for k in 残り:
    空いている候補 があれば ランダムに 1 つへ移す、なければ留まる

# ⑥ 向きの更新
for 各個体 k:
    q = 移動の単位ベクトル + ω · 基本ベクトル（四捨五入後）の単位ベクトル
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
<tr><td>L</td><td class="v">6</td><td>基本ベクトルの長さ。1 ステップで動ける最大の距離</td></tr>
<tr><td>P</td><td class="v">40</td><td>可能的遷移の本数（基本ベクトルを含む）。多いほど候補が重なりやすく、人気度が高くなる</td></tr>
<tr><td>α</td><td class="v">0.2</td><td>候補の向きのばらつき。ξ を [−2απ, 2απ] から引く（★ 2 倍）</td></tr>
<tr><td>c</td><td class="v">2</td><td>相互予期に必要な人気度の下限</td></tr>
<tr><td>ω</td><td class="v">5</td><td>向きの更新で、今の向きを保つ強さ</td></tr>
</table></div>
<p>論文2 の図3 では、P と α を変えた 3 つの条件を使います：
青 P = {c['青']['P']}・α = {c['青']['alpha']}、赤 P = {c['赤']['P']}・α = {c['赤']['alpha']}、緑 P = {c['緑']['P']}・α = {c['緑']['alpha']}
（<code>CONDITIONS</code>）。</p>
</section>

</main></div>
<footer>研究/検証/report_scripts/make_paper2_best_algo_html.py で作成。図はモデルを実際に動かして描いたもの（赤の条件、seed 0、45 ステップ目）。</footer>
</body></html>
"""


if __name__ == "__main__":
    img = {}
    img["trans"], n_cells = fig_transitions()
    sc = scene()
    img["pop"] = fig_popularity(sc)
    img["result"] = fig_result(sc)
    img["turn"], ang = fig_turn()
    html = build(img, n_cells, ang, sc["m"].last_rule_counts)
    with open(OUT, "w", encoding="utf-8") as f:
        f.write(html)
    print("保存:", OUT, f"{len(html) / 1e6:.1f} MB")
