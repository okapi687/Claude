"""
check_before_design.py — 体長の異なる個体の実装案を書く前の下調べ（12/24）

今のカニ時計（論文2版、砂40 で選んだ ω_w=1・nearest、緑・L=4・30×15・N=40）は変えずに、次を測る。
  1. 1個体が票を入れるサイトの数（P・L を変えたとき。壁とほかの個体は考えない）
  2. 処理の順番が効く余地：相互予期で、一番人気の候補を先に取られて2番目以降に動いた個体の割合
  3. 2×2 の体が入れる候補の割合（1×1 の群れの中で、1匹だけ 2×2 だったとしたら）
使い方（研究/カニ時計/ で）： py -3.14 体長/scripts/check_before_design.py
"""
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]                                # 研究/カニ時計/
sys.path.insert(0, str(ROOT / "model"))
from hourglass_paper2 import CrabHourglassPaper2, CONDITIONS  # noqa: E402

out = []


def say(s):
    out.append(s)


# ---- 1. 票を入れるサイトの数 ----
rng = np.random.default_rng(0)


def sites(P, L, alpha=0.5, n=4000):
    """返り値：票を入れるサイトの数（自分のサイトは除く）、移動候補の長さの平均"""
    eta = rng.uniform(0, 1, (n, P)); xi = rng.uniform(-2 * alpha * np.pi, 2 * alpha * np.pi, (n, P))
    eta[:, 0], xi[:, 0] = 1, 0
    th = rng.uniform(0, 2 * np.pi, (n, 1))
    vx, vy = np.round(L * eta * np.cos(th + xi)), np.round(L * eta * np.sin(th + xi))
    cnt = [len({(a, b) for a, b in zip(x, y) if a or b}) for x, y in zip(vx, vy)]
    return np.mean(cnt), np.hypot(vx, vy).mean()


say("1. 1個体が票を入れるサイトの数（自分のサイトは除く）と、候補の長さの平均（α=0.5）")
for P, L in [(10, 4), (20, 4), (40, 4), (80, 4), (160, 4), (40, 2), (40, 6), (40, 8), (80, 8), (160, 8)]:
    a, b = sites(P, L)
    say(f"   P={P:3d} L={L}: {a:5.1f} サイト、長さ {b:.2f}")

# ---- 2・3. 群れの中で ----
lost, n_ma, free1, free2, can2, n_c, n_i = 0, 0, 0, 0, 0, 0, 0
t0 = time.time()
SEEDS, STEPS, SKIP = 5, 2000, 500
for seed in range(SEEDS):
    m = CrabHourglassPaper2(seed=seed, L=4.0, wall_dir="nearest", wall_w=1.0, **CONDITIONS["緑"])
    for t in range(STEPS):
        occ0 = m.occupancy.copy()
        m.step()
        if t < SKIP:
            continue
        T = m.last_targets
        z = m._compute_popularity(T)
        tx, ty = T[:, :, 0], T[:, :, 1]
        vac = occ0 == -1
        ok = vac[tx, ty]
        best = np.where(ok, z[tx, ty], -1).max(1)
        got = z[m.position[:, 0], m.position[:, 1]]
        ma = m.last_rule == 0
        lost += int((got[ma] < best[ma]).sum()); n_ma += int(ma.sum())
        # 2×2（代表の位置を左下）：自分の今のサイトは空いているとみなす
        kk = np.arange(m.N)[:, None]
        f2 = np.ones_like(ok)
        for dx in (0, 1):
            for dy in (0, 1):
                v = occ0[tx + dx, ty + dy]
                f2 &= (v == -1) | (v == kk)
        old = m.position - m.last_displacement
        f2 &= ~((tx == old[:, :1]) & (ty == old[:, 1:]))
        free1 += int(ok.sum()); free2 += int(f2.sum()); n_c += ok.size
        can2 += int(f2.any(1).sum()); n_i += m.N
sec = (time.time() - t0) / (SEEDS * STEPS)
nf = int((~m.wall).sum())
say(f"\n2. 相互予期で、一番人気の候補を先に取られていた割合：{lost / n_ma:.3f}（{SEEDS} シード × {STEPS} ステップ、{SKIP} 捨て）")
say(f"3. ステップの最初に空いている候補の割合：1×1 {free1 / n_c:.3f}、2×2 {free2 / n_c:.3f}"
    f"（2×2 で候補が1つ以上ある個体 {can2 / n_i:.3f}）")
say(f"\n床のサイト {nf}。N=40 の占める割合：全員 1×1 で {40 / nf:.3f}、全員 2×2 で {160 / nf:.3f}")
txt = "\n".join(out)
(HERE.parent / "data" / "check_before_design.txt").write_text(txt + "\n", encoding="utf-8")
sys.stdout.reconfigure(encoding="utf-8")
print(txt)
print(f"1 ステップ（測る処理を含む）{sec * 1000:.1f} ms")
