"""カニ時計の実装を説明する図（12/21、先生に見せる説明資料 make_slides_1221.py で使う）。
図はすべて model/hourglass_paper2.py の CrabHourglassPaper2 を実際に作って、その中の値（壁・接線・N_W の表・位置）から描く。
出力は ./img/impl_*.png
使い方（研究/カニ時計/報告資料/ で）：py -3.14 make_figs_impl.py
"""
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Circle, FancyArrowPatch, Rectangle  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "model"))
from hourglass_paper2 import CrabHourglassPaper2, CONDITIONS, region_counts  # noqa: E402

plt.rcParams["font.family"] = ["Yu Gothic", "Meiryo", "MS Gothic"]
IMG = os.path.join(HERE, "img")
WALL, NW, FLOOR, MARG = "#4a4a4a", "#f6d9bd", "#ffffff", "#8c8c8c"
NAVY, ORANGE, BLUE, RED = "#1f2a44", "#b85a08", "#1b587c", "#b42318"


def out(name):
    return os.path.join(IMG, name)


def grid(ax, m, x0, x1, y0, y1, nw=True):
    """サイトを正方形で塗る。壁＝灰、N_W に壁がある床＝橙、床＝白"""
    for x in range(x0, x1):
        for y in range(y0, y1):
            if m.wall[x, y]:
                c = WALL
            elif nw and (x, y) in m._nearest_tangents:
                c = NW
            else:
                c = FLOOR
            ax.add_patch(Rectangle((x - 0.5, y - 0.5), 1, 1, fc=c, ec="#d0d0d0", lw=0.4))
    ax.set_xlim(x0 - 0.5, x1 - 0.5); ax.set_ylim(y0 - 0.5, y1 - 0.5)
    ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])


def fig_field():
    """フィールド：S×S の場、外側の余白、容器（両端が半円）、中心線と半径、区画"""
    m = CrabHourglassPaper2(seed=0, L=4.0, wall_dir="weighted", **CONDITIONS["緑"])
    S = m.S
    r = m.arena_w / 2
    yc = (S - 1) / 2
    xa, xb = m.x0 + r, m.x1 - r
    margin = int(np.ceil(m.L)) + 2
    fig, ax = plt.subplots(figsize=(11, 6.2))
    grid(ax, m, 0, S, 0, S, nw=False)
    # 外側の余白（遷移が場の端に届かない厚さ）
    for k in (margin - 0.5, S - margin - 0.5):
        ax.axvline(k, color=MARG, ls=":", lw=1.2)
    ax.plot([xa, xb], [yc, yc], color=RED, lw=2.5)
    ax.plot([xa], [yc], "o", color=RED); ax.plot([xb], [yc], "o", color=RED)
    for cx in (xa, xb):
        ax.add_patch(Circle((cx, yc), r, fill=False, ec=RED, lw=1.2, ls="--"))
    ax.annotate("", (xb, yc + r), (xb, yc), arrowprops=dict(arrowstyle="->", color=RED, lw=1.5))
    ax.text(xb + 0.3, yc + r / 2, f"半径 r = 幅/2 = {r:g}", color=RED, fontsize=11, bbox=dict(fc="white", ec="none", alpha=0.85, pad=1.5))
    ax.text((xa + xb) / 2, yc - 1.2, "中心線（線分）", color=RED, fontsize=11, ha="center", va="top", bbox=dict(fc="white", ec="none", alpha=0.85, pad=1.5))
    for e in m.x0 + m.arena_len * np.array([1 / 3, 2 / 3]):
        ax.plot([e, e], [yc - r - 1, yc + r + 1], color="#7fa7d9", ls="--", lw=1.6)
    for xm, t in zip(m.x0 + m.arena_len * np.array([1 / 6, 1 / 2, 5 / 6]), ("左", "中央", "右")):
        ax.text(xm, yc + r + 1.6, t, ha="center", fontsize=13, color="white")
    ax.annotate("", (m.x1, yc - r - 1.6), (m.x0, yc - r - 1.6), arrowprops=dict(arrowstyle="<->", color="white"))
    ax.text((m.x0 + m.x1) / 2, yc - r - 2.2, f"長さ {m.arena_len}（両端の半円を含む）", ha="center", va="top", fontsize=11, color="white")
    ax.annotate("", (m.x0 - 1.2, yc + r), (m.x0 - 1.2, yc - r), arrowprops=dict(arrowstyle="<->", color="white"))
    ax.text(m.x0 - 1.8, yc, f"幅 {m.arena_w}", ha="right", va="center", fontsize=11, color="white", rotation=90)
    ax.text(margin / 2 - 0.5, yc + r + 3.5, f"余白 {margin}\n（L の切り上げ+2）", ha="center", fontsize=10, color="white")
    ax.set_ylim(yc - r - 4.5, yc + r + 5.5)
    ax.set_title(f"場 {S}×{S}（L=4 のとき。上下は省略）。床 {int((~m.wall).sum())} サイト、それ以外はすべて壁\n"
                 f"床 = 中心線から距離 r 未満のサイト。点線の外側の余白は、遷移（長さ L 以下）が場の端を越えないための厚さ", fontsize=12)
    fig.tight_layout(); fig.savefig(out("impl_field.png"), dpi=130); plt.close(fig)


def fig_tangent():
    """接線 θw：壁のサイトから中心線へ一番近い点を取り、その向きに垂直"""
    m = CrabHourglassPaper2(seed=0, L=4.0, wall_dir="weighted", **CONDITIONS["緑"])
    S = m.S
    r = m.arena_w / 2
    yc = (S - 1) / 2
    xa, xb = m.x0 + r, m.x1 - r
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.6), gridspec_kw=dict(width_ratios=[1.15, 1]))
    ax = axes[0]
    x0, x1, y0, y1 = int(xb) - 3, S - 4, int(yc) - 2, S - 3
    grid(ax, m, x0, x1, y0, y1)
    ax.plot([xb - 3, xb], [yc, yc], color=RED, lw=2.5); ax.plot([xb], [yc], "o", color=RED)
    for x in range(x0, x1):
        for y in range(y0, y1):
            if not m.wall[x, y]:
                continue
            nb = [(x + dx, y + dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1) if 0 <= x + dx < S and 0 <= y + dy < S]
            if not any(not m.wall[p] for p in nb):
                continue                                   # 床に接していない壁は描かない
            t = m.theta_w[x, y]
            ax.plot([x - 0.38 * np.cos(t), x + 0.38 * np.cos(t)], [y - 0.38 * np.sin(t), y + 0.38 * np.sin(t)], color=ORANGE, lw=2)
    # 例：1つの壁サイトで作り方を描く
    ex = (int(xb) + 5, int(yc) + 6)
    while not m.wall[ex]:
        ex = (ex[0], ex[1] + 1)
    cx = np.clip(ex[0], xa, xb)
    ax.plot([cx, ex[0]], [yc, ex[1]], color=NAVY, lw=1.5, ls="--")
    ax.add_patch(Rectangle((ex[0] - 0.5, ex[1] - 0.5), 1, 1, fc="none", ec=BLUE, lw=2.5))
    ax.text(ex[0] + 0.7, ex[1] + 0.6, "例の壁サイト", color=BLUE, fontsize=11, bbox=dict(fc="white", ec="none", alpha=0.85, pad=1.5))
    ax.set_title("橙の線 = 壁サイトの接線の向き θw（床に接する壁だけ描いた）\n橙のサイト = N_W に壁がある床（式(10a)(10b) を使う個体のいる所）", fontsize=11)
    ax2 = axes[1]
    ax2.set_xlim(-1, 10); ax2.set_ylim(-1.3, 8); ax2.set_aspect("equal"); ax2.axis("off")
    ax2.plot([-0.5, 3], [0.5, 0.5], color=RED, lw=3); ax2.plot([3], [0.5], "o", color=RED)
    ax2.text(1.2, 0.0, "中心線（線分）", color=RED, ha="center", fontsize=11)
    P = np.array([6.5, 5.0]); C = np.array([3.0, 0.5])
    ax2.add_patch(Rectangle((P[0] - 0.5, P[1] - 0.5), 1, 1, fc=WALL, ec=BLUE, lw=2.5))
    ax2.plot(*zip(C, P), color=NAVY, ls="--", lw=1.5)
    ax2.text(4.0, 3.4, "① 中心線の上で\n　一番近い点へ\n　下ろした向き n", color=NAVY, fontsize=11, ha="right")
    n = (P - C) / np.linalg.norm(P - C); t = np.array([-n[1], n[0]])
    ax2.add_patch(FancyArrowPatch(tuple(P - 1.6 * t), tuple(P + 1.6 * t), arrowstyle="<->", mutation_scale=18, color=ORANGE, lw=2.5))
    ax2.text(P[0] + 1.3, P[1] - 1.4, "② n に垂直な向き\n　θw = atan2(n) + π/2", color=ORANGE, fontsize=11)
    ax2.text(-0.8, 7.6, "接線 θw の作り方（容器は「中心線から距離 r 以上が壁」）", fontsize=12, color=NAVY, fontweight="bold")
    ax2.text(-0.8, -1.2, "まっすぐな辺では n が真上・真下なので θw は長い向き、\n半円の所では円の接線になる", fontsize=10.5, color="#555555")
    fig.tight_layout(); fig.savefig(out("impl_tangent.png"), dpi=130); plt.close(fig)


def fig_nw():
    """N_W と式(10b)：距離 R_W=2 以内の 12 サイト、一番近い壁、同じ距離なら1つをランダムに"""
    m = CrabHourglassPaper2(seed=0, L=4.0, wall_dir="weighted", **CONDITIONS["緑"])
    S = m.S
    yc = int((S - 1) / 2)
    R = 2
    off = [(dx, dy) for dx in range(-R, R + 1) for dy in range(-R, R + 1) if 0 < dx * dx + dy * dy <= m.R_W ** 2]
    # 例1：まっすぐな辺の近く（上の壁から 1 サイト下）、例2：半円の所
    top = max(y for y in range(S) if not m.wall[int(m.x0 + 15), y])
    ex1 = (int(m.x0 + 15), top - 1)
    ex2 = None
    for (x, y), angs in m._nearest_tangents.items():
        if len(angs) > 1 and x > m.x1 - 6 and y > yc:
            ex2 = (x, y); break
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.4))
    for ax, ex, title in ((axes[0], ex1, "例1：まっすぐな辺の近く"), (axes[1], ex2, "例2：半円の所（一番近い壁が2つ以上）")):
        x, y = ex
        grid(ax, m, x - 4, x + 5, y - 4, y + 4 if title.startswith("例1") else y + 5)
        best = min(dx * dx + dy * dy for dx, dy in off if m.wall[x + dx, y + dy])
        for dx, dy in off:
            u, v = x + dx, y + dy
            d2 = dx * dx + dy * dy
            ec = RED if (m.wall[u, v] and d2 == best) else BLUE
            lw = 3 if ec == RED else 1.5
            ax.add_patch(Rectangle((u - 0.45, v - 0.45), 0.9, 0.9, fc="none", ec=ec, lw=lw))
            if m.wall[u, v] and d2 == best:
                t = m.theta_w[u, v]
                ax.plot([u - 0.4 * np.cos(t), u + 0.4 * np.cos(t)], [v - 0.4 * np.sin(t), v + 0.4 * np.sin(t)], color=ORANGE, lw=3)
        ax.add_patch(Circle((x, y), m.R_W, fill=False, ec=BLUE, ls="--", lw=1.2))
        ax.plot([x], [y], "o", color=NAVY, ms=14)
        n_near = len(m._nearest_tangents[(x, y)])
        ax.set_title(f"{title}\n一番近い壁サイト {n_near} 個" + ("（ランダムに1つ選んで b）" if n_near > 1 else "（その θw が b）"), fontsize=12)
    fig.suptitle("青の枠 = N_W（自分から距離 R_W=2 以内の 12 サイト）、赤の枠 = その中で一番近い壁サイト、橙 = その接線 θw", fontsize=12)
    fig.tight_layout(); fig.savefig(out("impl_nw.png"), dpi=130); plt.close(fig)


def fig_update():
    """向きの更新：壁から遠い個体（式(13)）、B、A、wall_w（砂36）"""
    fig, axes = plt.subplots(1, 4, figsize=(14, 4.4))
    V = np.array([np.cos(1.9), np.sin(1.9)])     # 直前の移動 V_u（単位）
    v = np.array([np.cos(0.6), np.sin(0.6)])     # 基本ベクトル v_u
    t = np.array([1.0, 0.0])                     # 壁の接線（b）
    w = 5.0
    cases = [("壁から遠い個体（元のモデル、式(13)）", [("V_u", V, BLUE), ("ω·v_u", w * v, NAVY)], V + w * v, "q = V_u + ω·v_u"),
             ("壁の近く：読み方 B（既定）", [("V_u", V, BLUE), ("ω·t", w * t, ORANGE)], V + w * t, "q = V_u + ω·t\n（v_u の代わりに接線）"),
             ("壁の近く：読み方 A（砂23）", [("t", w * t, ORANGE)], w * t, "θ = t の向き\n（式(13) のあと上書き）"),
             ("壁の近く：wall_w（砂36）", [("V_u", V, BLUE), ("ω·v_u", w * v, NAVY), ("ω_w·t", 1.0 * t, ORANGE)], V + w * v + 1.0 * t,
              "q = V_u + ω·v_u + ω_w·t\n（ω_w=1 の例）")]
    for ax, (title, parts, q, eq) in zip(axes, cases):
        ax.set_xlim(-1.5, 7.5); ax.set_ylim(-2.6, 5.2); ax.set_aspect("equal"); ax.axis("off")
        if "近く" in title:
            ax.add_patch(Rectangle((-1.5, -1.0), 9, 0.45, fc=WALL, ec="none"))
            ax.text(6.8, -0.78, "壁", color="white", fontsize=10, va="center")
        p = np.zeros(2)
        for name, vec, col in parts:
            ax.add_patch(FancyArrowPatch(tuple(p), tuple(p + vec), arrowstyle="-|>", mutation_scale=14, color=col, lw=2))
            mid = p + vec / 2
            ax.text(mid[0] - 0.35, mid[1] + 0.2, name, color=col, fontsize=11, ha="right")
            p = p + vec
        qn = q / np.linalg.norm(q) * 4.2
        ax.add_patch(FancyArrowPatch((0, 0), tuple(qn), arrowstyle="-|>", mutation_scale=16, color=RED, lw=2.5, ls="--"))
        ax.text(*(qn + [0.1, 0.3]), "新しい θ", color=RED, fontsize=11)
        ax.set_title(title, fontsize=11.5)
        ax.text(3.0, -1.25, eq, ha="center", va="top", fontsize=11, color=NAVY)
    fig.tight_layout(); fig.savefig(out("impl_update.png"), dpi=130); plt.close(fig)


def fig_snap():
    """動いている様子：緑・weighted・L=4、seed 0。1 回の往復を 6 つの時刻で"""
    m = CrabHourglassPaper2(seed=0, L=4.0, wall_dir="weighted", **CONDITIONS["緑"])
    m.run(500)
    hist, th, nw = [], [], []
    for _ in range(400):
        m.step()
        hist.append(m.position.copy()); th.append(m.theta.copy()); nw.append(m.near_wall.copy())
    ts = np.linspace(0, 399, 6).astype(int)
    S = m.S
    fig, axes = plt.subplots(2, 3, figsize=(13, 5.6))
    for ax, k in zip(axes.ravel(), ts):
        ax.imshow(np.where(m.wall, 0.3, 1.0).T, origin="lower", cmap="gray", vmin=0, vmax=1)
        p, a, n = hist[k], th[k], nw[k]
        ax.quiver(p[:, 0], p[:, 1], np.cos(a), np.sin(a), color=np.where(n, ORANGE, NAVY), scale=28, width=0.006)
        ax.scatter(p[:, 0], p[:, 1], s=14, c=np.where(n, ORANGE, NAVY))
        for e in m.x0 + m.arena_len * np.array([1 / 3, 2 / 3]):
            ax.axvline(e, color="#999999", ls="--", lw=0.8)
        rc = region_counts(p, m.x0, m.x1)
        ax.set_title(f"t = {500 + k + 1}　左 {rc[0]} / 中央 {rc[1]} / 右 {rc[2]}", fontsize=11)
        ax.set_xlim(m.x0 - 1.5, m.x1 + 1.5); ax.set_ylim(int(S / 2 - 9), int(S / 2 + 9))
        ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle("緑（P=40・α=0.5）・L=4・weighted、seed 0。点＝個体、矢印＝基本ベクトルの向き θ（橙＝壁の近くで接線を使った個体）", fontsize=12)
    fig.tight_layout(); fig.savefig(out("impl_snap.png"), dpi=130); plt.close(fig)


def fig_init():
    """初期配置：random と enclosure（論文3 の囲い）"""
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.4))
    m = CrabHourglassPaper2(seed=0, L=4.0, wall_dir="weighted", **CONDITIONS["緑"])
    e = CrabHourglassPaper2(seed=0, L=4.0, wall_dir="weighted", init="enclosure", settle=0, **CONDITIONS["緑"])
    e2 = CrabHourglassPaper2(seed=0, L=4.0, wall_dir="weighted", init="enclosure", **CONDITIONS["緑"])
    S = m.S
    from hourglass_paper2 import CrabHourglassPaper2 as C
    r = m.arena_w / 2
    enc, _ = C._stadium(S, (m.x0 + m.x1) / 2, (m.x0 + m.x1) / 2, (S - 1) / 2, r)
    for ax, mm, title, ring in ((axes[0], m, "random（既定）：容器の中にランダム、向きも一様", False),
                                (axes[1], e, "enclosure：真ん中の円い囲い（直径＝幅）にランダム", True),
                                (axes[2], e2, "enclosure：囲いで 300 ステップ動かして外した時（t=0）", True)):
        ax.imshow(np.where(mm.wall, 0.3, 1.0).T, origin="lower", cmap="gray", vmin=0, vmax=1)
        if ring:
            ax.contour(enc.T.astype(float), levels=[0.5], colors=[ORANGE], linewidths=1.5)
        p = mm.position
        ax.scatter(p[:, 0], p[:, 1], s=12, c=NAVY)
        ax.set_xlim(m.x0 - 1.5, m.x1 + 1.5); ax.set_ylim(int(S / 2 - 9), int(S / 2 + 9))
        ax.set_xticks([]); ax.set_yticks([]); ax.set_title(title, fontsize=10.5)
    fig.tight_layout(); fig.savefig(out("impl_init.png"), dpi=130); plt.close(fig)


def fig_p36():
    """砂36：区画の個体数（seed 0、7 ステップ平均）"""
    res = json.load(open(os.path.join(ROOT, "data", "plan36_wall_w.json"), encoding="utf-8"))
    picks = [(0, "今の B（weighted）：中央 0.53"), (4, "wall_w：nearest ω_w=1：中央 0.37"), (1, "none（接線なし）：中央 0.15")]
    fig, axes = plt.subplots(len(picks), 1, figsize=(8, 1.35 * len(picks)), sharex=True)
    for ax, (i, name) in zip(axes, picks):
        rc = np.asarray(next(r for r in res if r["i"] == i and r["seed"] == 0)["rc"])
        rc = rc[:len(rc) // 7 * 7].reshape(-1, 7, 3).mean(1)
        ax.stackplot(np.arange(len(rc)) * 7, rc.T, colors=["#4C72B0", "#C44E52", "#55A868"], alpha=0.85)
        ax.set_ylim(0, 40); ax.set_yticks([0, 20, 40]); ax.set_title(name, fontsize=10, loc="left")
    axes[-1].set_xlabel("ステップ（seed 0。青 左・赤 中央・緑 右）")
    fig.tight_layout(); fig.savefig(out("impl_p36.png"), dpi=120); plt.close(fig)


if __name__ == "__main__":
    for f in (fig_field, fig_tangent, fig_nw, fig_update, fig_snap, fig_init, fig_p36):
        f()
        print("作った:", f.__name__)
