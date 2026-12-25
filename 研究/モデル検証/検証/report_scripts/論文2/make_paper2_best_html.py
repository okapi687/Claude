"""論文2 のベストのモデル（model/MAM_basic_paper2_best.py）の挙動を説明する HTML を作る（12/4）。

出力：研究/モデル検証/検証/論文2/ベストのモデルの挙動.html（図は base64 で埋め込むので、この1ファイルだけで見られる）
新しい図はこのスクリプトでモデルを回して描く（seed 0、1シード）。10シードの集計値と fig36・fig38・fig39 は
計画N（論文2/α2倍_全図の再現.md）の結果をそのまま使う。
実行：python 研究/モデル検証/検証/report_scripts/論文2/make_paper2_best_html.py（1〜2分）
"""
import base64
import io
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # report_scripts/（12/10 に下のフォルダへ移した）
KEN = os.path.dirname(os.path.dirname(HERE))           # 研究/
sys.path.insert(0, KEN)
from model.MAM_basic_paper2_best import SoldierCrabSwarm_paper2_best, CONDITIONS, ALPHA_SCALE   # noqa: E402
from model.MAM_paper2 import polarization2, density_paper2   # noqa: E402  評価関数はモデルのファイルに入れていない

OUT = os.path.join(KEN, "検証", "論文2", "ベストのモデルの挙動.html")
FIG = os.path.join(KEN, "検証", "report_fig")
plt.rcParams.update({"font.family": ["Meiryo", "Yu Gothic", "MS Gothic", "sans-serif"],
                     "axes.spines.top": False, "axes.spines.right": False, "font.size": 10})
CC = {"青": "#1f5fd6", "赤": "#d62728", "緑": "#2ca02c"}
RULE_C = ["#d62728", "#ff9f1c", "#7f7f7f", "#000000"]
RULE_N = ["相互予期", "追従", "自由移動", "留まる"]
PAPER = {"青": (0.2, 0.65), "赤": (0.93, 4.0), "緑": (0.35, 3.2)}   # 論文 図3b,c の読み取り
T = 1500


def png(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def file_png(name):
    with open(os.path.join(FIG, name), "rb") as f:
        return "data:image/png;base64," + base64.b64encode(f.read()).decode()


def centered(pos, S, ref=None):
    """トーラス上の座標を、群れの中心（円平均）が真ん中に来るようにずらす"""
    if ref is None:
        ang = pos * 2 * np.pi / S
        ref = (np.arctan2(np.sin(ang).mean(0), np.cos(ang).mean(0)) % (2 * np.pi)) * S / (2 * np.pi)
    return (pos - ref + S / 2) % S, ref


# ----------------------------------------------------------------------
# 図A：可能的遷移の扇（3条件）
# ----------------------------------------------------------------------
def fig_fan():
    fig, axs = plt.subplots(1, 3, figsize=(10.5, 3.6))
    for ax, (name, cond) in zip(axs, CONDITIONS.items()):
        m = SoldierCrabSwarm_paper2_best(N=1, S=50, seed=1, **cond)
        m.position[:] = 25
        m.theta[:] = 0.0
        pts = []
        for _ in range(60):                       # 60回分の遷移先を重ねて、扇の形を見せる
            tg, vec = m._generate_potential_transitions()
            pts.append(vec[0])
        pts = np.concatenate(pts)
        u, cnt = np.unique(pts, axis=0, return_counts=True)
        ax.scatter(u[:, 0], u[:, 1], s=12 + cnt * 0.6, c=CC[name], alpha=0.55, lw=0)
        a2 = cond["alpha"] * ALPHA_SCALE * np.pi
        a1 = cond["alpha"] * np.pi
        for a, ls, lab in ((a2, "-", "α 2倍（ベスト）"), (a1, "--", "α 1倍（文面）")):
            if a < np.pi:
                for s in (-1, 1):
                    ax.plot([0, 6.5 * np.cos(s * a)], [0, 6.5 * np.sin(s * a)], ls, c="k", lw=1,
                            label=lab if s == 1 else None)
        th = np.linspace(-np.pi, np.pi, 200)
        ax.plot(6 * np.cos(th), 6 * np.sin(th), ":", c="gray", lw=0.8)
        ax.annotate("", xy=(6, 0), xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", lw=2, color="k"))
        ax.plot(0, 0, "o", c="k", ms=6)
        ax.set_xlim(-7, 7); ax.set_ylim(-7, 7); ax.set_aspect("equal")
        ax.set_xticks(range(-6, 7, 2)); ax.set_yticks(range(-6, 7, 2))
        ax.grid(alpha=0.25)
        deg = cond["alpha"] * ALPHA_SCALE * 180
        ax.set_title(f"{name}  P={cond['P']}, α={cond['alpha']}\n扇 ±{deg:.0f}°（α 2倍）", fontsize=10)
        if name == "赤":
            ax.legend(loc="lower left", fontsize=8, frameon=False)
    fig.suptitle("可能的遷移の行き先（黒い矢印＝基本ベクトル、長さ L=6。点の大きさ＝選ばれやすさ）", fontsize=10.5, y=1.04)
    return png(fig)


# ----------------------------------------------------------------------
# 3条件を回す（時系列・スナップショット・1ステップの様子）
# ----------------------------------------------------------------------
def run_all():
    res = {}
    for name, cond in CONDITIONS.items():
        m = SoldierCrabSwarm_paper2_best(seed=0, **cond)
        pol, dens, rules, hist = [], [], [], [m.position.copy()]
        snap = {}
        for t in range(1, T + 1):
            m.step()
            pol.append(polarization2(m.last_displacement))
            dens.append(density_paper2(m.position, m.S))
            rules.append(m.last_rule_counts)
            hist.append(m.position.copy())
            if name == "赤" and t == 300:          # 1ステップの様子を描くための状態
                snap = dict(pos=m.position.copy(), theta=m.theta.copy())
        res[name] = dict(pol=np.array(pol), dens=np.array(dens), rules=np.array(rules) / m.N,
                         hist=np.array(hist), S=m.S, snap=snap)
        print("done", name)
    return res


def fig_snapshots(res):
    fig, axs = plt.subplots(1, 3, figsize=(10.5, 3.7))
    for ax, name in zip(axs, CONDITIONS):
        h, S = res[name]["hist"], res[name]["S"]
        last = h[-1]
        for k in range(h.shape[1]):               # 最後の 5 ステップの軌跡（トーラスをまたぐ所は切る）
            seg = h[-6:, k].astype(float)
            jump = np.abs(np.diff(seg, axis=0)).max(1) > S / 2
            for j in range(5):
                if not jump[j]:
                    ax.plot(seg[j:j + 2, 0], seg[j:j + 2, 1], c="0.6", lw=0.7)
        ax.scatter(last[:, 0], last[:, 1], s=9, c=CC[name], zorder=3)
        ax.set_xlim(0, S); ax.set_ylim(0, S); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(True); sp.set_color(CC[name]); sp.set_linewidth(2)
        p = res[name]["pol"][-500:].mean(); d = res[name]["dens"][-500:].mean()
        ax.set_title(f"{name}  P={CONDITIONS[name]['P']}, α={CONDITIONS[name]['alpha']}\n整列度 {p:.2f} ／ 密度 {d:.2f}", fontsize=10)
    fig.suptitle(f"t={T} のスナップショット（seed 0、50×50 のトーラス、灰色＝最後の 5 ステップの軌跡）", fontsize=10.5)
    return png(fig)


def fig_timeseries(res):
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.3))
    w = 10
    sm = lambda x: np.convolve(x, np.ones(w) / w, mode="valid")
    t = np.arange(1, T + 1)
    for name in CONDITIONS:
        r = res[name]
        axs[0].plot(t, r["pol"], c=CC[name], lw=0.7, label=name)
        axs[1].plot(t, r["dens"], c=CC[name], lw=0.9)
        axs[2].plot(t[w - 1:], sm(r["rules"][:, 0]) * 100, c=CC[name], lw=0.9)
        axs[0].axhline(PAPER[name][0], c=CC[name], ls=":", lw=1)
        axs[1].axhline(PAPER[name][1], c=CC[name], ls=":", lw=1)
    axs[0].set_title("整列度（点線＝論文）"); axs[0].set_ylim(0, 1); axs[0].legend(frameon=False, fontsize=8)
    axs[1].set_title("密度（点線＝論文）")
    axs[2].set_title("相互予期の割合 %（10 ステップ平均）"); axs[2].set_ylim(40, 101)
    for ax in axs:
        ax.set_xlabel("t")
    fig.tight_layout()
    return png(fig)


def fig_red_process(res):
    h, S = res["赤"]["hist"], res["赤"]["S"]
    pol = res["赤"]["pol"]
    cs = np.concatenate([[0], np.cumsum(pol)])
    sm = np.array([(cs[i + 1] - cs[max(0, i - 19)]) / (i + 1 - max(0, i - 19)) for i in range(T)])   # 直前 20 ステップの平均
    t_al = int(np.argmax(sm > 0.7)) + 1 if (sm > 0.7).any() else T
    times = [0, 100, 300, t_al, T]
    fig = plt.figure(figsize=(11, 4.8))
    gs = fig.add_gridspec(2, 5, height_ratios=[1.25, 0.8], hspace=0.45)
    for i, t in enumerate(times):
        ax = fig.add_subplot(gs[0, i])
        pos = h[t]
        ax.scatter(pos[:, 0], pos[:, 1], s=6, c=CC["赤"])
        if t > 0:
            d = h[t] - h[t - 1]
            d = (d + S // 2) % S - S // 2
            ax.quiver(h[t - 1][:, 0], h[t - 1][:, 1], d[:, 0], d[:, 1], angles="xy", scale_units="xy",
                      scale=1, width=0.006, color="0.35")
        ax.set_xlim(0, S); ax.set_ylim(0, S); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(True); sp.set_color("0.7")
        lab = f"t={t}" + ("（0.7 を超えた所）" if t == t_al else "")
        ax.set_title(lab + (f"\n整列度 {pol[t - 1]:.2f}" if t > 0 else "\n初期配置"), fontsize=9)
    ax = fig.add_subplot(gs[1, :])
    ax.plot(np.arange(1, T + 1), pol, c=CC["赤"], lw=0.6)
    ax.plot(np.arange(1, T + 1), sm, c="k", lw=1.2, label="直前 20 ステップの平均")
    for t in times[1:]:
        ax.axvline(t, c="0.6", ls="--", lw=0.8)
    ax.set_ylim(0, 1); ax.set_xlabel("t"); ax.set_ylabel("整列度"); ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.suptitle("赤（P=40, α=0.2）がそろうまで（seed 0。矢印＝そのステップの移動）", fontsize=10.5)
    return png(fig), t_al


def fig_one_step(res):
    """赤の t=300 から1ステップだけ進めて、人気度と各個体のルールを描く"""
    snap = res["赤"]["snap"]
    m = SoldierCrabSwarm_paper2_best(seed=0, **CONDITIONS["赤"])
    m.run(300)                                    # 同じ seed なので res と同じ状態になる
    assert np.array_equal(m.position, snap["pos"])
    before = m.position.copy()
    m.step()
    S = m.S
    z = m._compute_popularity(m.last_targets)
    occ0 = np.zeros((S, S), bool); occ0[before[:, 0], before[:, 1]] = True
    zc = np.where(occ0, np.nan, z.astype(float))   # 埋まっているサイトは相互予期の行き先にならない

    _, ref = centered(before.astype(float), S)
    sh = np.round(ref - S / 2).astype(int)        # 整数だけずらして、格子と人気度の位置を合わせる
    b = ((before - sh) % S).astype(float)
    zs = np.roll(np.roll(zc, -sh[0], 0), -sh[1], 1)
    d = m.last_displacement
    lo, hi = 9, 41

    fig, axs = plt.subplots(1, 2, figsize=(11, 5.0))
    # 左：人気度と、1個体の可能的遷移
    ax = axs[0]
    im = ax.imshow(zs.T, origin="lower", cmap="Greens", extent=(-0.5, S - 0.5, -0.5, S - 0.5), vmin=0)
    ax.scatter(b[:, 0], b[:, 1], s=14, c="k", zorder=3, label="個体（ステップの初め）")
    k = int(np.argmin(np.linalg.norm(b - b.mean(0), axis=1)))          # 群れの真ん中の個体
    tg = (m.last_targets[k] - sh + S) % S
    ax.scatter(tg[:, 0], tg[:, 1], s=40, facecolors="none", edgecolors="#1f5fd6", lw=1.2, zorder=4,
               label=f"真ん中の1個体の可能的遷移（P={m.P}）")
    ax.annotate("", xy=b[k] + 6 * np.array([np.cos(snap["theta"][k]), np.sin(snap["theta"][k])]), xytext=b[k],
                arrowprops=dict(arrowstyle="-|>", color="#1f5fd6", lw=2), zorder=5)
    ax.scatter(*b[k], s=60, c="#1f5fd6", zorder=6)
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); ax.set_xticks([]); ax.set_yticks([])
    ax.set_title("人気度 ζ（空いているサイトだけ、濃いほど多くの個体が候補にしている）", fontsize=9.5)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.02, label="人気度（票）")
    ax.legend(loc="upper left", fontsize=7.5, framealpha=0.9)
    # 右：ルールごとの移動
    ax = axs[1]
    for r in range(4):
        sel = m.last_rule == r
        if not sel.any():
            continue
        ax.quiver(b[sel, 0], b[sel, 1], d[sel, 0], d[sel, 1], angles="xy", scale_units="xy", scale=1,
                  width=0.005, color=RULE_C[r], label=f"{RULE_N[r]} {sel.sum()} 個体")
        ax.scatter(b[sel, 0], b[sel, 1], s=10, c=RULE_C[r])
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    ax.grid(alpha=0.2)
    ax.set_title("このステップの移動（色＝使ったルール）", fontsize=9.5)
    ax.legend(loc="upper left", fontsize=8, framealpha=0.9)
    fig.suptitle("赤の t=300→301 の1ステップ（群れのまわりを拡大）", fontsize=10.5)
    fig.tight_layout()
    return png(fig)


def fig_theta():
    """式(13)：q = V_u + ω·v_u の図"""
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    vu = np.array([1.0, 0.0]); Vu = np.array([np.cos(np.radians(70)), np.sin(np.radians(70))])
    q = Vu + 5 * vu
    kw = dict(angles="xy", scale_units="xy", scale=1, width=0.012)
    ax.quiver(0, 0, *(5 * vu), color="#1f5fd6", **kw)
    ax.quiver(*(5 * vu), *Vu, color="#d62728", **kw)
    ax.quiver(0, 0, *q, color="k", **kw)
    ax.text(2.2, -0.45, "ω·v_u（今の基本ベクトルの向き ×5）", color="#1f5fd6", fontsize=8.5)
    ax.text(5.55, 0.45, "V_u（今動いた向き）", color="#d62728", fontsize=8.5)
    ax.text(0.2, 0.95, "q（次の基本ベクトルの向き）", fontsize=8.5)
    ax.set_xlim(-0.3, 8.6); ax.set_ylim(-0.8, 1.6); ax.set_aspect("equal"); ax.axis("off")
    ang = np.degrees(np.arctan2(q[1], q[0]))
    ax.set_title(f"真横（70°）に動いても、向きは {ang:.0f}° しか回らない", fontsize=9.5)
    return png(fig)


# ----------------------------------------------------------------------
# HTML
# ----------------------------------------------------------------------
CSS = """
:root{--ink:#1d2433;--sub:#5a6273;--line:#dfe3ea;--bg:#f7f8fa;--accent:#1b587c;--red:#d62728;--blue:#1f5fd6;--green:#2ca02c}
*{box-sizing:border-box}body{margin:0;font-family:"Meiryo UI","Meiryo","Yu Gothic",sans-serif;color:var(--ink);line-height:1.75;background:#fff}
header{background:var(--accent);color:#fff;padding:28px 0 22px}header .w{max-width:1040px;margin:auto;padding:0 24px}
header h1{margin:0;font-size:26px}header p{margin:6px 0 0;opacity:.9}
nav{position:sticky;top:0;background:#fff;border-bottom:1px solid var(--line);z-index:5}
nav .w{max-width:1040px;margin:auto;padding:8px 24px;display:flex;flex-wrap:wrap;gap:4px 16px;font-size:13.5px}
nav a{color:var(--accent);text-decoration:none}nav a:hover{text-decoration:underline}
main{max-width:1040px;margin:auto;padding:8px 24px 60px}
h2{font-size:21px;border-left:5px solid var(--accent);padding-left:10px;margin:44px 0 12px}
h3{font-size:16.5px;margin:26px 0 8px}
figure{margin:16px 0;text-align:center}figure img{max-width:100%;border:1px solid var(--line);border-radius:6px}
figcaption{font-size:13px;color:var(--sub);margin-top:6px;text-align:left}
table{border-collapse:collapse;margin:10px 0;font-size:14px;width:100%}
th,td{border:1px solid var(--line);padding:6px 9px;vertical-align:top;text-align:left}th{background:var(--bg)}
td.n{text-align:right;white-space:nowrap}
.cards{display:grid;grid-template-columns:repeat(3,1fr);gap:14px;margin:14px 0}
.card{border:1px solid var(--line);border-radius:8px;padding:12px 14px;border-top:5px solid var(--c)}
.card h4{margin:0 0 4px;font-size:15.5px}.card p{margin:0;font-size:14px}
.flow{display:flex;flex-wrap:wrap;align-items:stretch;gap:6px;margin:14px 0}
.flow div{flex:1 1 140px;background:var(--bg);border:1px solid var(--line);border-radius:8px;padding:9px 10px;font-size:13.5px}
.flow b{display:block;color:var(--accent);font-size:14.5px}
.flow span.ar{flex:0 0 auto;align-self:center;color:var(--sub);border:none;background:none;padding:0}
.note{background:#fff8e6;border:1px solid #f0d58a;border-radius:8px;padding:10px 14px;font-size:14px;margin:12px 0}
.key{background:#eef5fb;border:1px solid #c5dcef;border-radius:8px;padding:12px 16px;margin:12px 0}
.key ul{margin:4px 0;padding-left:20px}
code,pre{font-family:Consolas,"MS Gothic",monospace;font-size:13px}pre{background:#f3f4f6;padding:12px;border-radius:6px;overflow:auto}
.star{color:var(--red);font-weight:bold}.ok{color:#1a7f37;font-weight:bold}.ng{color:var(--red);font-weight:bold}.mid{color:#b85a08;font-weight:bold}
.two{display:grid;grid-template-columns:1fr 1fr;gap:18px;align-items:center}
@media(max-width:760px){.cards,.two{grid-template-columns:1fr}}
"""


def build_html(img, t_al, res):
    m_last = {n: (res[n]["pol"][-500:].mean(), res[n]["dens"][-500:].mean(), res[n]["rules"][-500:, 0].mean() * 100)
              for n in CONDITIONS}
    return f"""<!DOCTYPE html>
<html lang="ja"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>論文2 ベストのモデルの挙動</title><style>{CSS}</style></head><body>
<header><div class="w"><h1>論文2 のベストのモデル：しくみと挙動</h1>
<p>Murakami et al. 2017（Sci. Rep. 7:46447）＋付録 S1 の相互予期モデル。設定は「α 2倍・round・ω 式どおり・1個体1票」（12/4 時点）</p></div></header>
<nav><div class="w"><a href="#summary">ひとことで</a><a href="#setting">設定</a><a href="#step">1ステップの流れ</a>
<a href="#cond">3つの条件</a><a href="#red">赤がそろうまで</a><a href="#why">なぜそうなるか</a><a href="#other">他の図</a>
<a href="#gap">論文と合わない所</a><a href="#code">使い方</a></div></nav>
<main>

<h2 id="summary">ひとことで</h2>
<div class="key"><ul>
<li>各個体は毎ステップ、自分の向きのまわりの<b>扇の中に行き先の候補を P 本</b>作る。<b>他の個体の候補とたくさん重なっているサイト（人気のサイト）</b>へ動くのが「相互予期」。</li>
<li>向き（基本ベクトル）は、<b>今の向き 5：今動いた向き 1</b> で混ぜて少しずつ変わる。みんなが同じ人気のサイトへ向かううちに、近くの個体の向きがそろっていく。</li>
<li>扇の広さ（P と α）で振る舞いが分かれる。<span style="color:var(--blue)">青</span>（P=10, α=0.1）は群れにならない、<span style="color:var(--red)">赤</span>（P=40, α=0.2）は密な群れが一方向に進む、<span style="color:var(--green)">緑</span>（P=40, α=0.5）は扇がほぼ1周で、その場にとどまる塊になる。</li>
<li>この順番（赤だけがそろう）は <b>α を2倍に読んだときだけ</b>出る。値は、緑の整列度・青のルールの割合・2体の旋回の力が論文からずれている。</li>
</ul></div>

<h2 id="setting">設定</h2>
<table>
<tr><th>パラメータ</th><th>値</th><th>意味</th></tr>
<tr><td>N, S</td><td>100, 50</td><td>個体数、格子の一辺（50×50 のトーラス。端は反対側につながる）</td></tr>
<tr><td>L</td><td>6</td><td>基本ベクトルの長さ（1ステップで動ける最大の距離）</td></tr>
<tr><td>P</td><td>10 / 40</td><td>可能的遷移（行き先の候補）の数。1本目は基本ベクトルそのもの</td></tr>
<tr><td>α</td><td>0.1 / 0.2 / 0.5</td><td>変異角。候補の向きを基本ベクトルからどれだけずらすか</td></tr>
<tr><td>c</td><td>2</td><td>人気度の閾値。2個体以上が候補にしているサイトだけが相互予期の行き先になる</td></tr>
<tr><td>ω</td><td>5</td><td>向きの更新で、今の向きにかける重み（大きいほど向きが変わりにくい）</td></tr>
</table>
<p>付録の文面と違う読み方は <span class="star">★</span> の2つ。それ以外は文面どおりの読み方を選んでいる。</p>
<table>
<tr><th>どこ</th><th>ベストの読み方</th><th>文面</th><th>理由</th></tr>
<tr><td>式(3) の ξ の範囲</td><td><span class="star">★</span> [−2απ, 2απ]（α 2倍）</td><td>[−απ, απ]</td><td>本文 p.4「α=0.5 でほぼ全方向」に合う。図3 の順番（赤だけがそろう）が出るのはこの読み方だけ（1/π・1/2・1・π/2・2 倍で比べた、計画Z）</td></tr>
<tr><td>式(2) の Int</td><td><span class="star">★</span> 四捨五入（round）</td><td>X ≤ x &lt; X+1（floor）</td><td>floor だと候補が平均 (−0.5, −0.5) 左下にずれ、どの条件でも 60 ステップほどで整列してしまう</td></tr>
<tr><td>式(13) の ω</td><td>q = V_u + ω·v_u（式どおり）</td><td>同じ</td><td>図S3 の説明文は逆の書き方。2体（図S2b）と図S3 の ω≥8 は式どおりが合う</td></tr>
<tr><td>式(4) の人気度</td><td>1個体1票</td><td>（はっきりしない）</td><td>図S2・図S2b に合う</td></tr>
<tr><td>式(5) の行き先</td><td>ステップの初めに空いていたサイトだけ</td><td>同じ</td><td>—</td></tr>
<tr><td>人気度が同率</td><td>基本ベクトルに向きが一番近い候補</td><td>同じ（付録）</td><td>—</td></tr>
</table>
<p>先生の答え（11/24）：α 2倍と round は、論文に合うならそれで進めてよい。</p>

<h2 id="step">1ステップの流れ</h2>
<div class="flow">
<div><b>① 候補を作る</b>式(1)〜(3)<br>扇の中に P 本</div><span class="ar">▶</span>
<div><b>② 人気度</b>式(4)(5)<br>各サイトを何個体が候補にしたか</div><span class="ar">▶</span>
<div><b>③ 相互予期</b>式(6)〜(9)<br>一番人気の空きサイトへ（c 票以上）</div><span class="ar">▶</span>
<div><b>④ 追従</b>式(10)<br>③で動いた個体が空けたサイトへ</div><span class="ar">▶</span>
<div><b>⑤ 自由移動</b>式(11)<br>空いている候補へランダムに</div><span class="ar">▶</span>
<div><b>⑥ 向きの更新</b>式(12)(13)<br>今の向き 5：動いた向き 1</div>
</div>
<p>③〜⑤は「ランダムな順番に1個体ずつ」決める。③で動けなかった個体だけが④へ、④でも動けなかった個体だけが⑤へ進む。⑤でも空いている候補がなければ、その場に留まる。</p>

<h3>① 可能的遷移（行き先の候補）を作る</h3>
<p>候補 i の移動ベクトルは <code>Int( L·η·(cos(θ+ξ), sin(θ+ξ)) )</code>。η は 0〜1、ξ は −2απ〜2απ の一様乱数で、Int は四捨五入。1本目（i=0）は η=1・ξ=0 で、基本ベクトルそのもの。
格子の上なので、候補は自分のまわりの格子点に落ち、近い所（η が小さい）ほど同じ点に重なりやすい。</p>
<figure><img src="{img['fan']}"><figcaption><b>図A</b> 3つの条件の扇。実線が α 2倍（ベスト）、点線が α 1倍（文面）の端。緑は ±180° で、扇が1周する（向きの情報がなくなる）。青は P=10 なので、1ステップの候補は10本しかない（図は60ステップ分を重ねている）。</figcaption></figure>

<h3>②③ 人気度と相互予期</h3>
<p>全員の候補を集めて、各サイトが何個体の候補になっているか（人気度 ζ）を数える。同じ個体が同じサイトを何本の候補で選んでいても1票。
相互予期では、自分の候補のうち<b>ステップの初めに空いていて、まだ誰も入っていないサイト</b>の中から、人気度が一番高いサイトへ動く。一番高くても c=2 票に届かなければ相互予期はしない。</p>
<p>個体が密に集まっているほど候補が重なり、人気度の高いサイトが増える。だから赤と緑ではほぼ全員（99%）が相互予期で動き、ばらばらの青では 72% にとどまる。人気のサイトは「まわりの個体がこれから行きそうな所」なので、相互予期は<b>近くの個体と同じ所へ寄っていく</b>はたらきをする（群れがまとまる）。</p>
<figure><img src="{img['one']}"><figcaption><b>図B</b> 赤の条件の1ステップ。左：人気度（緑の濃さ）と、群れの真ん中の1個体（青）の候補40本。候補は向き（青い矢印）のまわりの扇に入り、その中で一番濃いサイトへ動く。右：このステップの移動を、使ったルールで色分けしたもの。群れの中ではほぼ全員が相互予期で動く。</figcaption></figure>

<h3>④⑤ 追従と自由移動</h3>
<p>追従：相互予期で動いた個体（wanderer）が空けたサイトが自分の候補にあれば、そこへ入る（ついて行く動き）。自由移動：それもなければ、空いている候補のどれかへランダムに動く。赤・緑では追従は 1% 前後、自由移動はほぼ 0%。青では追従 4%・自由移動 24% ある。</p>

<h3>⑥ 向き（基本ベクトル）の更新</h3>
<div class="two"><div>
<p>動いたあと、<code>q = V_u + ω·v_u</code> の向きを次の基本ベクトルの向きにする（式(12)(13)）。V_u は今動いた向きの単位ベクトル（留まったら 0）、v_u は今の基本ベクトル（整数にしたもの）の単位ベクトル、ω=5。
つまり<b>向きは「今動いた向き」の方へ、1ステップで少しだけ回る</b>。真横に動いても約 10°、真後ろに動いても向きは変わらない。</p>
<p>相互予期でまわりと同じサイトへ動き続けると、まわりと同じ向きに少しずつ回り、群れの向きがそろっていく。速度一致（論文1 の仕組み）はなく、そろうのはこの更新だけによる。</p>
</div><figure style="margin:0"><img src="{img['theta']}"><figcaption><b>図C</b> 式(13) の向きの更新。</figcaption></figure></div>

<h2 id="cond">3つの条件での挙動（論文 図3 の青・赤・緑）</h2>
<div class="cards">
<div class="card" style="--c:var(--blue)"><h4>青 P=10, α=0.1</h4><p>群れにならず、ばらばらに動く。候補が10本と少なく、重なりにくいので、相互予期は 72%。残りは追従・自由移動。</p></div>
<div class="card" style="--c:var(--red)"><h4>赤 P=40, α=0.2</h4><p>最初はばらばら。数十ステップでいくつかの密な塊になり、塊どうしが合わさりながら向きがそろっていく。そろう時刻はシードごとに t=167〜1280 と幅がある。そろったあとは帯の形の群れが一方向に進む。</p></div>
<div class="card" style="--c:var(--green)"><h4>緑 P=40, α=0.5</h4><p>丸い塊になって、ほぼその場にとどまる。塊の中では個体がばらばらの向きに動き回る（論文の「ユスリカの群れのよう」）。</p></div>
</div>
<figure><img src="{img['snap']}"><figcaption><b>図D</b> t=1500 のスナップショット（seed 0）。タイトルの値は t=1000〜1500 の平均。</figcaption></figure>
<figure><img src="{img['ts']}"><figcaption><b>図E</b> 整列度・密度・相互予期の割合の時間変化（seed 0）。点線は論文 図3b,c の値。</figcaption></figure>
<table>
<tr><th>条件</th><th>整列度（10シード）</th><th>論文</th><th>密度（10シード）</th><th>論文</th><th>相互予期 / 追従 / 自由移動 %</th><th>論文 図S2</th></tr>
<tr><td style="color:var(--blue)">青</td><td class="n">0.10</td><td class="n">0.2</td><td class="n">0.54</td><td class="n">0.65</td><td>71.7 / 4.4 / 24.0</td><td>63 / 5 / 32</td></tr>
<tr><td style="color:var(--red)">赤</td><td class="n">0.83</td><td class="n">0.93</td><td class="n">4.52</td><td class="n">4.0</td><td>99.2 / 0.7 / 0.1</td><td>99 / 1 / 0</td></tr>
<tr><td style="color:var(--green)">緑</td><td class="n">0.13</td><td class="n">0.35</td><td class="n">2.99</td><td class="n">3.2</td><td>99.3 / 0.7 / 0.0</td><td>98 / 2 / 0</td></tr>
</table>
<p style="font-size:13px;color:var(--sub)">10シードの値は計画N（t=1000〜1500 の中央値、<code>論文2/α2倍_全図の再現.md</code> 3節）。この HTML の seed 0 の値（t=1000〜1500 の平均）：
青 {m_last['青'][0]:.2f} / {m_last['青'][1]:.2f} / {m_last['青'][2]:.0f}%、赤 {m_last['赤'][0]:.2f} / {m_last['赤'][1]:.2f} / {m_last['赤'][2]:.0f}%、緑 {m_last['緑'][0]:.2f} / {m_last['緑'][1]:.2f} / {m_last['緑'][2]:.0f}%（整列度 / 密度 / 相互予期）。</p>

<h2 id="red">赤がそろうまで</h2>
<figure><img src="{img['red']}"><figcaption><b>図F</b> 赤の seed 0。t=100 までにいくつかの小さな塊ができる（整列度 0.2〜0.3、塊ごとに向きが違う）。t=400〜900 にかけて塊が合わさりながら整列度がゆっくり上がり、t={t_al} で 0.7 を超え、そのあとは 0.85 前後の帯の形の群れが一方向に進み続ける。</figcaption></figure>
<ul>
<li>そろう時刻はシードによって大きく違う（10シードで t=167〜1280、中央値 約400）。論文の図3b（t≈600 でそろう）はこの範囲に入る。floor にすると 60 ステップほどでそろってしまい、速すぎる。</li>
<li>そろったあとの整列度は 0.83〜0.85 で、どのシードも論文の 0.93 に届かない。密度は 4.5 で論文（4.0）より少し高い。</li>
</ul>

<h2 id="why">なぜそうなるか（検証から分かっていること）</h2>
<h3>扇の広さが振る舞いを決める</h3>
<ul>
<li><b>緑がそろわないのは、扇が1周する（±180°）から。</b>候補がどの向きにもあるので、一番人気のサイトが自分の向きと関係なく決まり、動いた向きがばらばらになる。向きは1ステップで平均 8° 揺れる（赤 5.8°、青 3.8°）。それでも候補はよく重なるので、塊にはなる。</li>
<li><b>赤は扇がちょうどよい広さ（±72°）。</b>前に進みつつ、まわりと同じサイトを選べる。</li>
<li><b>青は候補が少ない（P=10）。</b>重なりが少なく、c=2 票に届かないことが多いので、まとまる力が弱い。</li>
<li>α 1倍に読むと扇が半分になり、赤（±36°）はまとまりきらず（整列度 0.24）、緑（±90°）の方がそろってしまう（0.78）。<b>赤だけがそろう順番は α 2倍でしか出ない。</b></li>
</ul>
<h3>向きの揺らぎはどこから来るか（計画O）</h3>
<ul>
<li>向きの1ステップの変化は、ほとんどが「移動の向きを混ぜる」分（式(13) の V_u）。基本ベクトルを整数にする丸めの分は 2.5° 前後で小さい。</li>
<li>扇を広げるほど V_u がばらつき、向きが揺れる。α を大きくすると整列度は山の形になり、頂上は論文の2倍の位置（課題8）。</li>
</ul>
<h3>ω の役割（図S3）</h3>
<ul>
<li>ω は向きの慣性。ω=1〜8 では赤がそろい（0.79〜0.83）、ω=9・10 では向きがほとんど変わらなくなってそろわない（0.24〜0.27）。</li>
<li>ω=0（今動いた向きだけで向きが決まる）でも 0.67 とそろってしまい、論文（0.10）と合わない。ここは ω を説明文どおり逆に読んだときだけ合う（課題4・6）。</li>
</ul>

<h2 id="other">他の図での挙動（計画N の結果）</h2>
<figure><img src="{img['fig36']}"><figcaption><b>fig36</b> 論文 図3a と同じ P × α の格子（t=1500）。P が大きく α が中くらいの所でそろい、α が大きいと塊、P が小さいとばらばら。並びは論文と同じ。</figcaption></figure>
<figure><img src="{img['fig38']}"><figcaption><b>fig38</b> 図S3：ω を変えたとき（10シード）。ω=1〜8 は論文に合い、ω=0 と ω=9・10 が合わない。</figcaption></figure>
<figure><img src="{img['fig39']}"><figcaption><b>fig39</b> 2体（図4b,c・図S2b）。整列度 0.93、相互予期 82%（論文 約0.9・88%）。旋回・加速の力の形は合うが、旋回の力の大きさは ±0.6（論文 ±2）。</figcaption></figure>

<h2 id="gap">論文と合う所・合わない所</h2>
<table>
<tr><th>図</th><th>結果</th><th>メモ</th></tr>
<tr><td>図3a 格子の見た目</td><td class="ok">○</td><td>α 2倍のときだけ</td></tr>
<tr><td>図3b 赤・緑・青の順番、赤がそろう時刻</td><td class="ok">○</td><td>α 2倍・round のときだけ</td></tr>
<tr><td>図3b 赤の整列度 0.83（論文 0.93）・密度 4.5（4.0）</td><td class="mid">△</td><td>どのシードも 0.85 を超えない</td></tr>
<tr><td>図3b 緑の整列度 0.13（論文 0.35）</td><td class="ng">×</td><td>α の倍率でずれる所。π/2 倍なら 0.39 だが赤が 0.48 に下がる</td></tr>
<tr><td>図S2 赤・緑のルールの割合</td><td class="ok">○</td><td>—</td></tr>
<tr><td>図S2 青の相互予期 72%（論文 63%）</td><td class="mid">△</td><td>α 1倍なら 63.6% でぴったり。α 2倍とは両立しない</td></tr>
<tr><td>図S2b・図4b,c 2体</td><td class="ok">○</td><td>形は合う。旋回の力の大きさは α 2倍で小さい（α 1倍で ±1.4）</td></tr>
<tr><td>図S3 ω=1〜8</td><td class="ok">○</td><td>—</td></tr>
<tr><td>図S3 ω=0・9・10</td><td class="ng">×</td><td>ω=0 は ω の読み方（式(13) と説明文が逆）</td></tr>
<tr><td>図S4 3体</td><td class="mid">△</td><td>2体からの予測とよく似る。旋回の残差の出る場所が論文の説明と違う</td></tr>
</table>
<div class="note">更新順を本文 図2 の流れ図どおり（一番人気のサイトから順に、向きが一番近い個体が入る）にすると、緑が 0.58、赤の群れの中が 0.93〜0.95 になる（計画R）。ただし逆向きの群れが合わさらないシードがあって赤の平均が下がるので、今は「ベストの候補」として残している（<code>論文2/03_残ったずれ.md</code> 3.14・3.15）。</div>

<h2 id="code">使い方</h2>
<pre>
# 研究/ をカレントディレクトリにして
from model.MAM_basic_paper2_best import SoldierCrabSwarm_paper2_best, CONDITIONS
from model.MAM_paper2 import polarization2, density_paper2       # 評価関数（モデルのファイルには入れていない）

m = SoldierCrabSwarm_paper2_best(seed=0, **CONDITIONS["赤"])   # 青・赤・緑
hist = m.run(1500, record_history=True)               # 位置の履歴 (1501, 100, 2)
m.last_rule                                           # 最後のステップで各個体が使ったルール（0 相互予期 1 追従 2 自由移動 3 留まる）
polarization2(m.last_displacement), density_paper2(m.position, m.S)   # 最後のステップの整列度・密度
</pre>
<ul>
<li><code>model/MAM_basic_paper2_best.py</code>：ベストの設定だけのモデル（評価関数は入れていない）。<code>MAM_paper2.py</code> の <code>CrabSwarmPaper2(**PRESETS["best"])</code> と同じ軌跡になる（<code>python -m model.MAM_basic_paper2_best</code> で確かめられる）。</li>
<li>この HTML は <code>検証/report_scripts/論文2/make_paper2_best_html.py</code> で作り直せる。</li>
<li>詳しい結果：<code>検証/論文2/00_まとめと課題.md</code>・<code>α2倍_全図の再現.md</code>・<code>03_残ったずれ.md</code>。</li>
</ul>
</main></body></html>
"""


if __name__ == "__main__":
    res = run_all()
    red_img, t_al = fig_red_process(res)
    img = dict(fan=fig_fan(), one=fig_one_step(res), theta=fig_theta(), snap=fig_snapshots(res),
               ts=fig_timeseries(res), red=red_img,
               fig36=file_png("fig36_planN_fig3a.png"), fig38=file_png("fig38_planN_figS3.png"),
               fig39=file_png("fig39_planN_pair.png"))
    with open(OUT, "w", encoding="utf-8", newline="\n") as f:
        f.write(build_html(img, t_al, res))
    print("saved", OUT, f"({os.path.getsize(OUT) / 1e6:.1f} MB)")
