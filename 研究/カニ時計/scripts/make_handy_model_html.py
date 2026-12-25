"""
make_handy_model_html.py — 手元用のモデル（研究/手元用/Model/MAM_clock.py）の動きを説明する HTML を作る（12/25）

出力：研究/手元用/カニ時計モデルの説明.html（図も動画のデータも埋め込むので、この 1 ファイルだけで見られる）
見た目・式の書き方・小さな例（4 匹）は、論文2 のベストのモデルの説明を作った
研究/モデル検証/検証/report_scripts/論文2/make_paper2_best_algo_html.py のものを import して使う（書き換えない）
使い方（研究/カニ時計/ で）：py -3.14 scripts/make_handy_model_html.py
"""
import base64
import sys
import warnings
from pathlib import Path

import numpy as np
from matplotlib.colors import ListedColormap

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT.parent / "手元用"))
sys.path.insert(0, str(ROOT.parent / "モデル検証" / "検証" / "report_scripts" / "論文2"))
import make_paper2_best_algo_html as A  # noqa: E402
from Model.MAM_clock import SoldierCrabClock  # noqa: E402

plt, cell, png = A.plt, A.cell, A.png
INK, MUTED, GRID, ACCENT = A.INK, A.MUTED, A.GRID, A.ACCENT
E, SYM, Pk, th = A.E, A.SYM, A.Pk, A.th
OUT = ROOT.parent / "手元用" / "カニ時計モデルの説明.html"
WALL, NEAR = "#4B5563", "#F3D9C6"
AREA = ["#4C72B0", "#C44E52", "#55A868"]          # 左・中央・右（論文1 図19 と同じ 青・赤・緑）
BURN, T = 500, 1200                               # 動画：500 ステップ動かしたあとの 1200 ステップ


def fig_arena(m):
    fig, ax = plt.subplots(figsize=(9, 5))
    x0, yc = m.x0, (m.S - 1) / 2
    ylo, yhi = yc - m.arena_w / 2 - 2, yc + m.arena_w / 2 + 2
    for x in range(m.S):
        for y in range(m.S):
            if not (x0 - 2 < x < m.x1 + 2 and ylo < y < yhi):
                continue
            fc = WALL if m.wall[x, y] else NEAR if (x, y) in m._tangents else "white"
            cell(ax, x, y, facecolor=fc, edgecolor=GRID, lw=0.5)
            if (x, y) in m._tangents:
                b = m._tangents[(x, y)][0]
                d = 0.36 * np.array([np.cos(b), np.sin(b)])
                ax.plot([x - d[0], x + d[0]], [y - d[1], y + d[1]], color=ACCENT, lw=1.3)
    for k, name in enumerate(["左", "中央", "右"]):
        ax.text(x0 + 10 * k + 5, yhi + 0.4, name, ha="center", fontsize=11, color=AREA[k], fontweight="bold")
    for e in (10, 20):
        ax.plot([x0 + e] * 2, [ylo, yhi], color=INK, lw=1, ls=(0, (4, 3)))
    ax.annotate("", (x0, ylo - 0.9), (m.x1, ylo - 0.9), arrowprops=dict(arrowstyle="<->", color=MUTED))
    ax.text((x0 + m.x1) / 2, ylo - 1.3, "長さ 30", ha="center", va="top", color=MUTED)
    ax.annotate("", (m.x1 + 2.6, yc - 7.5), (m.x1 + 2.6, yc + 7.5), arrowprops=dict(arrowstyle="<->", color=MUTED))
    ax.text(m.x1 + 3, yc, "幅 15\n（床は 14）", va="center", color=MUTED)
    ax.set_xlim(x0 - 2.2, m.x1 + 5.5); ax.set_ylim(ylo - 2.8, yhi + 1.8); ax.set_aspect("equal"); ax.axis("off")
    return png(fig)


SIZES = [(30, 15), (60, 15), (60, 30)]              # 大きさを変えた例（どれも N=40）


def fig_sizes():
    """同じ縮尺で並べた容器と、BURN ステップ後の 40 匹。返り値：画像と、床のマスの数"""
    fig, axes = plt.subplots(1, 3, figsize=(10, 2.9), gridspec_kw=dict(width_ratios=[a + 3 for a, _ in SIZES]))
    floors = []
    for ax, (a, w) in zip(axes, SIZES):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")               # 床の幅の知らせは、ここでは出さない
            m = SoldierCrabClock(seed=0, arena_len=a, arena_w=w)
        m.run(BURN)
        yc = (m.S - 1) / 2
        ax.imshow(m.wall.T, origin="lower", cmap=ListedColormap(["white", WALL]), vmin=0, vmax=1)
        ax.scatter(*m.position.T, s=5, color=INK, lw=0)
        for e in (1, 2):
            ax.axvline(m.x0 + e * a / 3, color=MUTED, lw=0.8, ls=(0, (4, 3)))
        ax.set_xlim(m.x0 - 1.5, m.x1 + 1.5); ax.set_ylim(yc - w / 2 - 1.5, yc + w / 2 + 1.5); ax.axis("off")
        ax.set_title(f"{a}×{w}", fontsize=11)
        floors.append(int((~m.wall).sum()))
    fig.tight_layout()
    return png(fig), floors


def fig_transitions():
    rng = np.random.default_rng(4)
    P, L = 40, 4.0
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.6))
    for ax, alpha in zip(axes, (0.2, 0.5)):
        w = 2 * alpha * np.pi
        eta, xi = rng.uniform(0, 1, P), rng.uniform(-w, w, P)
        eta[0], xi[0] = 1, 0
        xy = np.round(L * eta[:, None] * np.column_stack([np.cos(xi), np.sin(xi)])).astype(int)
        A.lattice(ax, 5)
        t = np.linspace(-w, w, 200)
        ax.fill(np.r_[0, L * np.cos(t)], np.r_[0, L * np.sin(t)], color=ACCENT, alpha=0.07, lw=0)
        u, cnt = np.unique(xy, axis=0, return_counts=True)
        for (x, y), n in zip(u, cnt):
            cell(ax, x, y, facecolor=ACCENT, alpha=0.18 + 0.12 * min(n, 4), lw=0, zorder=2)
        cell(ax, 0, 0, facecolor=INK, lw=0, zorder=5)
        ax.annotate("", xy=(4, 0), xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", lw=2.2, color=INK, mutation_scale=14), zorder=6)
        ax.set_title(f"α = {alpha}" + ("（このモデル）：全方向" if alpha == 0.5 else "（比べる用）：前のほうだけ"), fontsize=11, loc="left")
    fig.tight_layout()
    return png(fig)


def fig_wall():
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.4, 3.7), gridspec_kw=dict(width_ratios=[1.35, 1]))
    d = np.deg2rad(50)
    p = (1 + np.cos(d)) / 2
    a1.add_patch(A.Rectangle((-4, -1.9), 8, 0.7, facecolor=WALL, lw=0))
    a1.text(0, -1.55, "一番近い壁", color="white", ha="center", va="center", fontsize=10)

    def arr(v, c, lw, ls="-"):
        a1.add_patch(A.FancyArrowPatch((0, 0), v, arrowstyle="-|>", mutation_scale=16, lw=lw, color=c, ls=ls, shrinkA=0, shrinkB=0))
    arr((2.6, 0), ACCENT, 3.2); arr((-2.6, 0), ACCENT, 1.2)
    arr((2.3 * np.cos(d), 2.3 * np.sin(d)), INK, 2, (0, (4, 2)))
    t = np.linspace(0, d, 30)
    a1.plot(0.8 * np.cos(t), 0.8 * np.sin(t), color=MUTED, lw=1)
    a1.text(0.95, 0.38, "Δ = 50°", color=MUTED, fontsize=9.5)
    a1.text(2.3 * np.cos(d) + 0.1, 2.3 * np.sin(d) + 0.05, "今の向き θ", fontsize=10)
    a1.text(2.0, -0.62, f"b を選ぶ確率 {p:.2f}", color=ACCENT, ha="center", fontsize=10.5, fontweight="bold")
    a1.text(-2.0, -0.62, f"b+π を選ぶ確率 {1 - p:.2f}", color=ACCENT, ha="center", fontsize=10)
    a1.scatter([0], [0], s=130, marker="s", color=INK, zorder=5)
    a1.set_xlim(-4, 4); a1.set_ylim(-2, 2.3); a1.set_aspect("equal"); a1.axis("off")
    x = np.linspace(0, 180, 200)
    a2.plot(x, (1 + np.cos(np.deg2rad(x))) / 2, color=ACCENT, lw=2)
    a2.axhline(0.5, color=MUTED, lw=1, ls=(0, (4, 3)))
    a2.text(178, 0.62, "点線：論文の文面\n（どの向きでも 1/2）", color=MUTED, fontsize=9, ha="right")
    a2.set_xlabel("b と今の向き θ の差 Δ（度）"); a2.set_ylabel("b を選ぶ確率")
    a2.set_xticks([0, 45, 90, 135, 180]); a2.set_ylim(0, 1.02); a2.set_xlim(0, 180)
    for s in ("top", "right"):
        a2.spines[s].set_visible(False)
    fig.tight_layout()
    return png(fig)


def record():
    m = SoldierCrabClock(seed=0)
    m.run(BURN)
    out, rule, near = np.zeros((T, m.N, 2), np.uint8), np.zeros(4, int), 0
    for t in range(T):
        m.step()
        out[t] = m.position
        out[t, :, 1] += 128 * m.near_wall.astype(np.uint8)          # 上の 1 ビット＝このステップで θ を壁の接線にした個体
        rule += np.bincount(m.last_rule, minlength=4); near += m.near_wall.sum()
    return m, base64.b64encode(out.tobytes()).decode(), rule / rule.sum(), near / (T * m.N)


def flow():
    """1 ステップの流れ（SVG）。もとの論文2 のモデルと、足した所を色で分ける"""
    el = []

    def text(x, y, s, size=15, w=400, c=INK, a="middle"):
        el.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{w}" fill="{c}" text-anchor="{a}" dominant-baseline="middle">{s}</text>')

    def box(y, t, s, c=INK, h=54, cx=300, wd=440):
        el.append(f'<rect x="{cx - wd / 2}" y="{y}" width="{wd}" height="{h}" rx="10" fill="#fff" stroke="{c}" stroke-width="1.8"/>')
        text(cx, y + 18, t, 15.5, 600, c); text(cx, y + 38, s, 12.5, 400, MUTED)

    def line(*p):
        el.append(f'<polyline points="{" ".join(f"{x},{y}" for x, y in p)}" fill="none" stroke="{INK}" stroke-width="1.5" marker-end="url(#a)"/>')

    el.append('<rect x="30" y="8" width="600" height="492" rx="16" fill="#EFF1F4"/>')
    text(48, 28, "もとのモデル（論文2 の相互予期モデル）", 13.5, 600, MUTED, "start")
    el.append('<rect x="30" y="516" width="600" height="222" rx="16" fill="#FBE9DF"/>')
    text(48, 536, "カニ時計のために足した所（論文1）", 13.5, 600, ACCENT, "start")
    rc = A.RULE_C
    steps = [("① 可能的遷移", "全員が、行けそうな場所を P = 40 本ずつ出す", INK), ("② 人気度", "サイトごとに、何匹が行き先にしているかを数える", INK),
             ("③ 相互予期", "一番人気の空きサイトへ、ランダムな順に 1 匹ずつ", rc[0]), ("④ 追従", "動けなかった個体は、③ で空いたサイトへ", rc[1]),
             ("⑤ 自由移動", "まだの個体は、空いている行き先へ。なければ留まる", rc[2]), ("⑥ 向きの更新", "動いた向きを、今の向きに少し混ぜる", INK)]
    for i, (t, s, c) in enumerate(steps):
        y = 48 + 75 * i
        box(y, t, s, c)
        if i:
            line((300, y - 21), (300, y))
    line((300, 477), (300, 556))
    el.append(f'<polygon points="300,556 480,600 300,644 120,600" fill="#fff" stroke="{ACCENT}" stroke-width="1.8"/>')
    text(300, 592, "壁から距離 2 以内にいる？", 14, 600); text(300, 612, "1 匹ずつ判定", 12, 400, MUTED)
    line((300, 644), (300, 672)); text(312, 657, "はい", 13, 600, ACCENT, "start")
    box(672, "⑦ 壁沿いの処理", "向きを、一番近い壁に平行な向きに上書きする", ACCENT)
    text(492, 588, "いいえ：⑥ の向きのまま", 12, 600, MUTED, "start")
    line((480, 600), (655, 600), (655, 26), (560, 26), (560, 75), (522, 75))
    el.append(f'<polyline points="520,699 655,699 655,600" fill="none" stroke="{INK}" stroke-width="1.5"/>')
    text(664, 330, "次の", 13, 600, MUTED, "start"); text(664, 348, "ステップへ", 13, 600, MUTED, "start")
    return ('<svg viewBox="0 0 740 750" class="flowchart" role="img" aria-label="1ステップの流れ"><defs><marker id="a" viewBox="0 0 10 10" refX="9" refY="5" '
            f'markerWidth="8" markerHeight="8" orient="auto"><path d="M0,0L10,5L0,10z" fill="{INK}"/></marker></defs>{"".join(el)}</svg>')


CSS = """
.player canvas{width:100%;display:block;border-radius:8px}
.player #tl{margin-top:12px;cursor:pointer}
.ctl{display:flex;flex-wrap:wrap;gap:12px;align-items:center;margin:12px 0 4px;font-size:14px}
.ctl button{font:inherit;font-weight:600;border:1px solid var(--ink);background:var(--ink);color:#fff;border-radius:8px;padding:6px 18px;cursor:pointer;min-width:6em}
.ctl button:focus-visible,.ctl input:focus-visible,.ctl select:focus-visible{outline:3px solid var(--accent);outline-offset:2px}
.ctl input[type=range]{flex:1;min-width:160px;accent-color:var(--accent)}
.ctl select{font:inherit;padding:4px 6px}
.ctl .st{font-variant-numeric:tabular-nums;color:var(--muted);min-width:9em}
.toys{display:grid;grid-template-columns:1fr 1fr;gap:16px;margin:18px 0}
.toys>div{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:16px 18px}
.toys img{width:100%;max-width:290px;display:block;margin:0 auto 8px}
.toys h3{font-size:16px;margin:0 0 6px}.toys p{font-size:14.5px;margin:0}
.tag{display:inline-block;background:#F7E3D8;color:var(--accent);border-radius:6px;padding:0 8px;font-size:13px;font-weight:600}
.tw{overflow-x:auto}.tw th,.tw td:first-child{white-space:nowrap}
@media (max-width:860px){.toys{grid-template-columns:1fr}}
"""

JS = """
(()=>{const N=__N__,T=__T__,X0=__X0__,X1=__X1__,S=__S__,BURN=__BURN__,wall=__WALL__;
const raw=atob("__DATA__"),D=new Uint8Array(raw.length);for(let i=0;i<raw.length;i++)D[i]=raw.charCodeAt(i);
const px=(t,k)=>D[(t*N+k)*2],py=(t,k)=>D[(t*N+k)*2+1]&127,nw=(t,k)=>D[(t*N+k)*2+1]>127;
const C=["#4C72B0","#C44E52","#55A868"],L=["左","中央","右"],W3=(X1-X0)/3,cnt=[];
for(let t=0;t<T;t++){const c=[0,0,0];for(let k=0;k<N;k++)c[Math.min(2,Math.floor((px(t,k)-X0)/W3))]++;cnt.push(c)}
const $=i=>document.getElementById(i),a=$("ar"),b=$("tl"),btn=$("pl"),sl=$("sl"),st=$("st"),sp=$("sp");
let t=0,on=false,last=0,acc=0;const yc=(S-1)/2,xm=X0-1.5,wx=X1-X0+3,ym=yc-9.5,hy=19;
function fit(c,r){const w=c.clientWidth,d=devicePixelRatio||1;c.style.height=w*r+"px";c.width=w*d;c.height=w*r*d;const g=c.getContext("2d");g.setTransform(d,0,0,d,0,0);return[g,w,w*r]}
function arena(){const[g,w,h]=fit(a,hy/wx),u=w/wx;g.fillStyle="#4B5563";g.fillRect(0,0,w,h);g.fillStyle="#fff";
for(let x=0;x<S;x++)for(let y=0;y<S;y++)if(!wall[x][y])g.fillRect((x-.5-xm)*u-.3,h-(y+.5-ym)*u-.3,u+.6,u+.6);
g.strokeStyle="#9AA0A6";g.setLineDash([5,4]);for(const e of[1,2]){g.beginPath();g.moveTo((X0+e*W3-xm)*u,2.2*u);g.lineTo((X0+e*W3-xm)*u,h-2.2*u);g.stroke()}g.setLineDash([]);
for(let k=0;k<N;k++){const cx=q=>(px(q,k)-xm)*u,cy=q=>h-(py(q,k)-ym)*u;g.strokeStyle="rgba(31,42,55,.18)";g.beginPath();g.moveTo(cx(Math.max(0,t-3)),cy(Math.max(0,t-3)));for(let q=Math.max(0,t-3);q<=t;q++)g.lineTo(cx(q),cy(q));g.stroke()}
for(let k=0;k<N;k++){g.fillStyle=nw(t,k)?"#D55E00":"#1F2A37";g.beginPath();g.arc((px(t,k)-xm)*u,h-(py(t,k)-ym)*u,u*.4,0,7);g.fill()}}
let base=null;function line(){const[g,w,h]=fit(b,.2);if(!base||base.width!==b.width){base=document.createElement("canvas");base.width=b.width;base.height=b.height;const q=base.getContext("2d"),z=b.width/T;
for(let i=0;i<T;i++){let y=base.height;for(let j=0;j<3;j++){const e=cnt[i][j]/N*base.height;q.fillStyle=C[j];q.fillRect(i*z,y-e,z+1,e);y-=e}}}
g.drawImage(base,0,0,w,h);const x=t/(T-1)*w;g.fillStyle="#fff";g.fillRect(x-2.5,0,5,h);g.fillStyle="#1F2A37";g.fillRect(x-1,0,2,h)}
function draw(){arena();line();sl.value=t;const c=cnt[t];st.textContent=`ステップ ${BURN+t+1}`;$("cn").textContent=L.map((n,j)=>`${n} ${c[j]} 匹`).join("　")}
function loop(n){if(!on)return;acc+=Math.max(0,n-last)/1000*sp.value;last=n;const d=Math.floor(acc);if(d){acc-=d;t+=d;if(t>=T)t=0;draw()}requestAnimationFrame(loop)}
function set(v){on=v;btn.textContent=on?"止める":"再生";if(on){last=performance.now();acc=0;requestAnimationFrame(loop)}}
btn.onclick=()=>set(!on);sl.max=T-1;sl.oninput=()=>{t=+sl.value;draw()};b.onclick=e=>{t=Math.min(T-1,Math.max(0,Math.round(e.offsetX/b.clientWidth*(T-1))));draw()};
addEventListener("resize",draw);draw()})();
"""


def build():
    m, data, rule, near = record()
    toy, zeta, _, _ = A.toy_figs()
    turn, ang = A.fig_turn()
    zA = max(zeta.values())
    js = JS
    for k, v in dict(N=m.N, T=T, X0=m.x0, X1=m.x1, S=m.S, BURN=BURN, DATA=data,
                     WALL=str(m.wall.astype(int).tolist()).replace(" ", "")).items():
        js = js.replace(f"__{k}__", str(v))
    nav = [("top", "動くところ"), ("flow", "1ステップの流れ"), ("arena", "容器と壁"), ("trans", "行けそうな場所を出す"), ("move", "動く"),
           ("turn", "向きの更新"), ("wall", "壁沿いの処理"), ("diff", "論文と違うところ"), ("result", "合う所・合わない所"), ("use", "使い方と値"), ("size", "容器の大きさを変える")]
    head = {k: f'<h2><span class="badge">{i}</span>{t}</h2>' for i, (k, t) in enumerate(nav)}
    b = "<i>b</i>"
    sizes, floors = fig_sizes()
    size_rows = "".join(f'<tr><td>{a}×{w}</td><td class="v">{f}</td><td class="v">{round(40 * f / floors[0])}</td></tr>' for (a, w), f in zip(SIZES, floors))
    return f"""<!DOCTYPE html>
<html lang="ja"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>カニ時計のモデルの説明</title><style>{A.CSS}{A.CSS2}{CSS}</style></head><body>
<header><div class="hwrap">
<div class="eyebrow">ミナミコメツキガニの相互予期モデル</div>
<h1 class="serif">カニ時計のモデルの説明</h1>
<p class="lede">細長い容器に入れたカニの群れは、端から端への往復をくり返します。これを再現するモデル
（<code>Model/MAM_clock.py</code>）が何をしているかを、処理の順に説明します。
<b>論文2 の相互予期モデル</b>に、<b>論文1 の壁の処理</b>を 1 つ足したものです。</p>
</div></header>
<div class="layout"><nav aria-label="目次">{"".join(f'<a href="#{k}"><span class="n">{i}</span>{t}</a>' for i, (k, t) in enumerate(nav))}</nav><main>

<section id="top">{head["top"]}<p class="sub">実際にモデルを動かした記録（決めた設定、seed 0）</p>
<div class="card player"><canvas id="ar" role="img" aria-label="容器の中の個体の動き"></canvas>
<div class="ctl"><button id="pl" type="button">再生</button><input id="sl" type="range" min="0" value="0" aria-label="ステップ">
<label>速さ <select id="sp"><option value="10">ゆっくり</option><option value="40" selected>ふつう</option><option value="120">速い</option></select></label></div>
<div class="ctl"><span class="st" id="st"></span><span id="cn"></span></div>
<canvas id="tl" role="img" aria-label="左・中央・右の区画の個体数の移り変わり"></canvas>
<figcaption>上：点が 1 匹。<span class="chip" style="background:#D55E00"></span>オレンジは、そのステップで壁の処理を受けた個体。灰色の線は直前 3 ステップの動き。<br>
下：3 つの区画にいる個体数（<span class="chip" style="background:{AREA[0]}"></span>左 <span class="chip" style="background:{AREA[1]}"></span>中央 <span class="chip" style="background:{AREA[2]}"></span>右）。論文1 の図19 と同じ描き方です。押すと、その時点へ移ります。</figcaption></div>
<p>群れは 1 つの塊のまま動きます。青の山と緑の山が交互に出るのが、左右の往復です。往復の周期は平均で約 274 ステップです。</p></section>

<section id="flow">{head["flow"]}<p class="sub">各個体が持っているのは「位置」と「向き θ」だけ</p>
<figure>{flow()}</figure>
<p>灰色の部分は論文2 のモデルと同じです。カニ時計のために足したのは、<b>動けない壁</b>と、最後の <b>⑦ 壁沿いの処理</b>の 2 つだけです。</p></section>

<section id="arena">{head["arena"]}<p class="sub">論文1 (d) Hourglass Condition。大きさは論文1 の図18 から読んだ</p>
<figure><img src="{fig_arena(m)}" alt="容器の形と、壁の近くの接線の向き"><figcaption>
<span class="chip" style="background:{WALL}"></span>壁　<span class="chip" style="background:{NEAR}"></span>壁から距離 2 以内のサイト（⑦ の対象）。中の短い線は、一番近い壁に平行な向き（接線）。</figcaption></figure>
<ul class="pts"><li>1 マス（サイト）に入れるのは 1 匹だけです。壁のサイトには誰も入れません。</li>
<li>容器は長さ 30・幅 15 で、両端は半円です。マスの並びの都合で、実際の床の幅は 14 マスになります。中に 40 匹を入れます。</li>
<li>大きさは変えられます（<a href="#size">容器の大きさを変える</a>）。壁の接線の向きと、左・中央・右の区画（長さの 3 等分）も一緒に変わります。</li>
<li>壁のサイトには、それぞれ接線の向き <i>θ<sub>w</sub></i> を決めておきます。容器の中心線から壁へ向かう向きに、垂直な向きです。</li></ul></section>

<section id="trans">{head["trans"]}<p class="sub">① 可能的遷移（論文2 付録 式(1)〜(4)）</p>
<p>各個体は、自分の向き θ を中心に、向きと長さを変えた候補を <b>P = 40 本</b>作ります。1 本目は、θ の向きにまっすぐ L = 4 進む「基本ベクトル」です。</p>
{E([("<b>v</b> = ( <i>Int</i>(<i>Lη</i> cos(<i>θ</i> + <i>ξ</i>)), <i>Int</i>(<i>Lη</i> sin(<i>θ</i> + <i>ξ</i>)) )", 3)])}
{SYM([("<i>η</i>", "長さの倍率。0〜1 の乱数"), ("<i>ξ</i>", "向きのずれ。−2απ〜2απ の乱数"), ("<i>Int</i>", "整数にする。このモデルでは四捨五入")])}
<figure><img src="{fig_transitions()}" alt="αによる候補の広がりの違い"><figcaption>黒いマスが自分、矢印が基本ベクトル（右向き）、色のついたマスが候補の行き先。濃いほど何本も重なっています。</figcaption></figure>
<p><b>このモデルの α = 0.5 では、候補が全方向に散らばります。</b>そのため個体は、自分の向き θ へ進むというより、次に説明する「みんなが行きたがる場所」へ動きます。</p></section>

<section id="move">{head["move"]}<p class="sub">② 人気度 → ③ 相互予期 → ④ 追従 → ⑤ 自由移動（論文2 付録 式(5)〜(11)）</p>
<p>4 匹（A〜D）・候補 3 本ずつの小さな例で追います。順番は A → B → C → D とします。</p>
<div class="toys">
<div><img src="{toy['toy_a']}" alt="人気度の例"><h3>② 人気度を数える</h3><p>空いているサイトごとに、何匹が行き先にしているかを数えます（ζ）。同じ個体の候補が何本重なっても 1 票です。赤いマスは、左が ζ = 2、右が ζ = 3。</p></div>
<div><img src="{toy['toy_b']}" alt="相互予期の例"><h3 style="color:{A.RULE_C[0]}">③ 相互予期</h3><p>ランダムな順に、候補の中で一番人気の空きサイトへ動きます。2 票以上が必要です。A が ζ = {zA} へ入ったので、B は残りの ζ = 2 へ。</p></div>
<div><img src="{toy['toy_c']}" alt="追従の例"><h3 style="color:{A.RULE_C[1]}">④ 追従</h3><p>③ で動けなかった個体は、③ で空いたサイト（水色）が候補にあれば、そこへ入ります。D は A のいた場所へ。</p></div>
<div><img src="{toy['toy_d']}" alt="自由移動の例"><h3 style="color:{A.RULE_C[2]}">⑤ 自由移動</h3><p>残った個体は、空いている候補からランダムに 1 つ選びます。どこも空いていなければ留まります。</p></div></div>
<p>群れになると票の重なる場所がたくさんできるので、ほとんどの個体が ③ で動きます。上の動画の 1200 ステップでは、相互予期が {rule[0] * 100:.1f}%、追従が {rule[1] * 100:.1f}% でした。</p></section>

<section id="turn">{head["turn"]}<p class="sub">⑥（論文2 付録 式(12)(13)）</p>
<p>全員が動き終わったら、「今動いた向き」を「今の向き」に少しだけ混ぜて、新しい θ にします。</p>
{E([("<b>q</b> = <b>V</b><sub><i>u</i></sub> + <i>ω</i> <b>v</b><sub><i>u</i></sub>　（新しい <i>θ</i> は <b>q</b> の向き）", 13)])}
{SYM([("<b>V</b><sub><i>u</i></sub>", "今動いた向き（長さ 1。動かなかったら 0）"), ("<b>v</b><sub><i>u</i></sub>", "今の基本ベクトルの向き（長さ 1）"), ("<i>ω</i>", "今の向きを保つ重み。ω = 5 なので、向きは急には変わらない")])}
<figure><img src="{turn}" alt="向きの更新"><figcaption>今の向きから 70° 横に動いたときの例。新しい向きは約 {ang:.0f}° しか曲がりません。</figcaption></figure></section>

<section id="wall">{head["wall"]}<p class="sub">⑦（論文1 式(10a)(10b)）　<span class="tag">カニ時計のために足した所</span></p>
<p>壁から距離 2 以内にいる個体だけ、⑥ で決まった向きを捨てて、<b>壁に平行な向き</b>に置き換えます。</p>
{E([(f"{b} = 一番近い壁のサイトの接線の向き <i>θ<sub>w</sub></i>（同じ距離なら、ランダムに 1 つ）", "10b"), (f"<i>θ</i> = {b} または {b} + π", "10a")])}
<p>壁に平行な向きは 2 つあります（{b} と、その逆の {b} + π）。どちらにするかは乱数で決めますが、<b>今の向きに近いほうが選ばれやすく</b>なっています。</p>
{E([(f"{b} を選ぶ確率 = ( 1 + cos( {b} − <i>θ</i> ) ) / 2", "weighted")])}
<figure><img src="{fig_wall()}" alt="bとb+πの選び方"><figcaption>左：今の向きと {b} の差が 50° のときの例。右：差と確率の関係。向きが近ければほぼ確実に {b}、真横（90°）なら半々、逆向きならほぼ確実に {b} + π になります。</figcaption></figure>
<ul class="pts"><li>置き換えるのは向き θ だけです。その場で動くわけではなく、次のステップの候補に効きます。</li>
<li>動画の 1200 ステップで、この処理を受けたのは平均 {near * 100:.0f}% の個体です。</li>
<li><b>往復には、この処理が欠かせません。</b>なくすと、群れは片方の端に留まり続けます（往復の周期が約 2200 ステップまで伸びます）。</li></ul></section>

<section id="diff">{head["diff"]}<p class="sub">文面どおりでない所と、その理由</p>
<div class="card tw"><table><tr><th>所</th><th>論文</th><th>このモデル</th><th>理由</th></tr>
<tr><td>b と b + π の選び方<br>（論文1 式(10a)）</td><td>等しい確率で選ぶ</td><td>今の向きに近いほうが選ばれやすい</td><td>等しい確率だと周期が 1538 で、論文1 の図19（約 278）より遅すぎる</td></tr>
<tr><td>⑦ のあとの速度一致<br>（論文1）</td><td>全員にかける</td><td>入れない</td><td>もとにした論文2 のモデルに、速度一致がない</td></tr>
<tr><td>ξ の範囲<br>（論文2 式(3)）</td><td>−απ〜απ</td><td>−2απ〜2απ</td><td>論文2 本文の「α = 0.5 でほぼ全方向」に合わせた</td></tr>
<tr><td>Int<br>（論文2 式(2)）</td><td>切り捨て</td><td>四捨五入</td><td>切り捨てだと、動きが平均で左下に (0.5, 0.5) ずれる</td></tr></table></div>
<p>容器の大きさ・壁を見る距離・P・α・L は、カニ時計については論文に値が書かれていません。容器は図18 から読み、ほかは試して決めました。</p></section>

<section id="result">{head["result"]}<p class="sub">論文1 の図18・19 と、論文3（カニ時計の実験）と比べた結果</p>
<div class="card tw"><table><tr><th>見たところ</th><th>論文</th><th>このモデル</th><th></th></tr>
<tr><td>1 つの群れのまま往復する</td><td>する</td><td>する（20 シードすべてで安定）</td><td>合う</td></tr>
<tr><td>往復の周期（ステップ）</td><td class="v">278</td><td class="v">274</td><td>合う</td></tr>
<tr><td>端に続けていた時間の中央値</td><td class="v">59</td><td class="v">57</td><td>合う</td></tr>
<tr><td>中央の区画にいる割合</td><td class="v">0.26</td><td class="v">0.54</td><td><b>合わない</b></td></tr>
<tr><td>壁沿いに回る</td><td>回り、長い時間で向きが入れ替わる</td><td>回らない</td><td><b>合わない</b></td></tr>
<tr><td>群れの密度</td><td>端で高く、中央で低い</td><td>どこでも同じ</td><td><b>合わない</b></td></tr>
<tr><td>2〜4 匹のとき</td><td>周期がばらばら</td><td>規則的に往復する</td><td><b>合わない</b></td></tr></table></div>
<p>論文の周期などは、図19 の線を読み取って数えた値です。</p></section>

<section id="use">{head["use"]}<p class="sub">numpy だけで動く</p>
<div class="card" style="padding:0;overflow:hidden"><pre style="border:0"><code>from Model.MAM_clock import SoldierCrabClock

swarm = SoldierCrabClock(seed=0)               # 決めた設定で作る
history = swarm.run(2000, record_history=True)     # 位置の履歴 (2001, 40, 2)

swarm.position      # 今の位置 (40, 2)
swarm.theta         # 今の向き (40,)
swarm.last_rule     # 直前に使ったルール（0 相互予期 / 1 追従 / 2 自由移動 / 3 留まる）
swarm.near_wall     # 直前に壁の処理を受けた個体
swarm.wall          # 壁のサイト（True が壁）
swarm.floor_w       # 実際の床の幅（一番広い所のマスの数）</code></pre></div>
<div class="card tw"><table><tr><th>引数</th><th>記号</th><th>既定値</th><th>意味</th></tr>
<tr><td><code>N</code></td><td>N</td><td class="v">40</td><td>個体数</td></tr>
<tr><td><code>L</code></td><td>L</td><td class="v">4</td><td>基本ベクトルの長さ。1 ステップで動ける最大の距離</td></tr>
<tr><td><code>P</code></td><td>P</td><td class="v">40</td><td>候補の本数</td></tr>
<tr><td><code>alpha</code></td><td>α</td><td class="v">0.5</td><td>候補の向きの散らばり。論文の値のまま渡す（中で 2 倍にする）</td></tr>
<tr><td><code>c</code></td><td>c</td><td class="v">2</td><td>相互予期に必要な票の数</td></tr>
<tr><td><code>omega</code></td><td>ω</td><td class="v">5</td><td>今の向きを保つ重み</td></tr>
<tr><td><code>arena_len</code>, <code>arena_w</code></td><td>—</td><td class="v">30, 15</td><td>容器の長さと幅（<a href="#size">次の節</a>）</td></tr>
<tr><td><code>R_W</code></td><td>N<sub>W</sub></td><td class="v">2</td><td>壁の処理を受ける距離</td></tr>
<tr><td><code>seed</code></td><td>—</td><td class="v">None</td><td>乱数シード。同じ値なら同じ動きになる</td></tr></table></div></section>

<section id="size">{head["size"]}<p class="sub">引数 arena_len（長さ）と arena_w（幅）</p>
<div class="card" style="padding:0;overflow:hidden"><pre style="border:0"><code>swarm = SoldierCrabClock(seed=0, arena_len=60, arena_w=30)     # 長さ 60、幅 30</code></pre></div>
<figure><img src="{sizes}" alt="大きさの違う3つの容器"><figcaption>同じ縮尺で並べた 3 つの容器。どれも 40 匹で、{BURN} ステップ動かしたところです（seed 0）。点線は 3 つの区画の境目。</figcaption></figure>
<ul class="pts"><li><b>長いほうを <code>arena_len</code> に入れます。</b>幅を長さより大きくすると、エラーで止まります。</li>
<li><b>長さと幅は、両方とも偶数か、両方とも奇数にします。</b>片方だけが奇数だと、床の幅が指定より 1 マス狭くなります。そのときは「床の幅は 14 マスになります」のように知らせが出ます。</li>
<li>既定の 30×15 も床の幅は 14 ですが、検証は全部この形でしているので、そのまま使います（知らせも出ません）。</li></ul>
<p><b>大きさを変えて比べるときは、個体数にも気をつけてください。</b>40 匹のまま容器だけを広げると、混み具合も一緒に変わります。混み具合を 30×15 とそろえるときの個体数は、次のとおりです。</p>
<div class="card tw"><table><tr><th>容器</th><th>床のマスの数</th><th>混み具合をそろえる個体数</th></tr>{size_rows}</table></div>
<p>このページの結果（周期 274 など）は、30×15・40 匹のときのものです。ほかの大きさで同じように往復するとは限りません。</p></section>
</main></div>
<footer>論文1：1_robustSwarmOfSoldierCrabs.pdf　論文2：Murakami et al. 2017 と付録 S1　論文3：カニ時計（3_crabsHourglass.pdf）<br>
2026/12/25 作成。動画と図は、このモデルを動かして描いた。小さな例は論文2 の図1(b) にならって作ったもの。</footer>
<script>{js}</script></body></html>
"""


if __name__ == "__main__":
    html = build()
    OUT.write_text(html, encoding="utf-8", newline="\n")
    print("保存:", OUT.name, f"{len(html) / 1e6:.2f} MB")
