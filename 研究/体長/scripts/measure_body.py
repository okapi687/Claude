"""
measure_body.py — 体2 以降で使う、位置の履歴から測る関数（12/25）

主に見る 3 つ（砂21・砂23 と同じ測り方。位置は体の中心、7 ステップごとに平均した区画の個体数で数える）
  period : 往復の周期＝2T / 端の間を移った回数（片方の端の区画に半分以上いる状態の入れ替わり）
  center : 中央の区画にいる個体の割合の時間平均
  cv     : 端に続けた時間の変動係数
参考
  移動相：集団の位置（中央値、7 ステップごとに平均）が片方の端の区画を出てから反対の端に入るまで（実装案 8 節）
    pass_len 長さ（ステップ）、turnback 端を出たあと同じ端に戻った割合、pass_span 移動相の群れの長さ（5〜95%）
  cluster 最大の塊、dens_n 距離 RAD 以内のほかの個体数、dens_area 同じく、それらが占めるマス数（自分の体を含む）
  still_l・still_s 大・小の 1 ステップで動かなかった割合、step_l・step_s 1 ステップの移動の長さ
大きいカニの役割（正なら大が先・前）
  exit_lead  移動相で、端の区画を最後に出た時刻の差（小 − 大、ステップ。大・小それぞれの中央値の位置で見る）
  exit_first そのうち大が先に出た割合（同時は半分）
    ※ この 2 つは、差がない印を付けても 0・0.5 からずれるので、判断には使わない（plan2_check.py）
  front      移動相の間、進む向きに見て大の平均の位置が小よりどれだけ前か（サイト）
  xcorr_lead 大の平均の位置を何ステップずらすと小と一番よく重なるか（正なら大が先）
  outer      群れの中心からの距離の平均の、大と小の差（正なら大が外側）
  mix        大の、中心の距離 RAD 以内にいるほかの個体のうち大の割合 ÷ でたらめに混ざったときの割合（1 なら集まっていない）
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "model"))
sys.path.insert(0, str(ROOT.parent / "カニ時計" / "scripts"))
from hourglass_body import largest_cluster_body  # noqa: E402
from plan10_theta_random import crossings_and_dwell, dwell_stats, end_states  # noqa: E402

K, RAD, EVERY, MAXLAG = 7, 3.0, 10, 60


def smooth(x):
    return np.convolve(np.pad(x, K // 2, mode="edge"), np.ones(K) / K, mode="valid")


def passages(state):
    """区画の番号（0 左・1 中央・2 右）の列から、中央にいた続き (始め, 終わり, 前の端, 次の端)。前か次がないものは除く"""
    cut = np.r_[0, np.flatnonzero(np.diff(state)) + 1, len(state)]
    seg = [(a, b, state[a]) for a, b in zip(cut[:-1], cut[1:])]
    return [(seg[i][0], seg[i][1], seg[i - 1][2], seg[i + 1][2], seg[i - 1][0], seg[i + 1][1])
            for i in range(1, len(seg) - 1) if seg[i][2] == 1]


def measure(hist, size, large, x0, x1):
    hist = np.asarray(hist, float)
    cen = hist[1:] + (np.asarray(size)[:, None] - 1) / 2           # hist[0] は捨てた最後のステップ
    T, N = cen.shape[:2]
    X, third = cen[:, :, 0] - x0, (x1 - x0) / 3
    left, right = (X < third).sum(1), (X >= 2 * third).sum(1)
    rc = np.stack([left, N - left - right, right], 1).astype(float)
    blk = rc[:T // K * K].reshape(-1, K, 3).mean(1)
    n, runs = crossings_and_dwell(end_states(blk[:, 0], blk[:, 2], N), dt=K)
    r = dict(n_cross=n, period=2 * T / n if n else np.inf, center=float(rc[:, 1].mean() / N), cv=dwell_stats(runs)[2],
             dwell_med=dwell_stats(runs)[1], end75=float(np.mean((left >= 0.75 * N) | (right >= 0.75 * N))))

    # ---- 移動相 ----
    med = np.median(X, axis=1)
    pm = med[:T // K * K].reshape(-1, K).mean(1)
    ps = passages(np.digitize(pm, [third, 2 * third]))
    good = [p for p in ps if p[2] != p[3]]
    r["n_pass"], r["turnback"] = len(good), 1 - len(good) / len(ps) if ps else np.nan
    r["pass_len"] = float(np.mean([(b - a) * K for a, b, *_ in good])) if good else np.nan
    q = np.percentile(X, [5, 95], axis=1)
    span = q[1] - q[0]
    r["pass_span"] = float(np.mean([span[a * K:b * K].mean() for a, b, *_ in good])) if good else np.nan
    r["span"] = float(span.mean())

    # ---- 大きいカニの役割 ----
    if large.any() and not large.all():
        gl, gs = smooth(np.median(X[:, large], 1)), smooth(np.median(X[:, ~large], 1))
        ml, ms = X[:, large].mean(1), X[:, ~large].mean(1)
        leads, front = [], []
        for a, b, src, _, begin, _ in good:
            sgn, edge = (1, third) if src == 0 else (-1, 2 * third)
            last = []
            for g in (gl, gs):                                    # 前の端にいた時間と移動相の中で、最後に端の区画にいた時刻
                inside = np.flatnonzero(sgn * (g[begin * K:b * K] - edge) < 0)
                last.append(inside[-1] if len(inside) else None)
            if None not in last:
                leads.append(last[1] - last[0])
            front.append(sgn * (ml - ms)[a * K:b * K].mean())
        leads = np.array(leads, float)
        r["exit_lead"] = float(leads.mean()) if len(leads) else np.nan
        r["exit_first"] = float(((leads > 0) + 0.5 * (leads == 0)).mean()) if len(leads) else np.nan
        r["front"] = float(np.mean(front)) if front else np.nan
        u, v = ml - ml.mean(), ms - ms.mean()
        lags = np.arange(-MAXLAG, MAXLAG + 1)
        cc = [np.corrcoef(u[max(0, -g):T - max(0, g)], v[max(0, g):T - max(0, -g)])[0, 1] for g in lags]
        r["xcorr_lead"] = float(lags[int(np.argmax(cc))])
        d = np.linalg.norm(cen - cen.mean(1, keepdims=True), axis=2)
        r["outer"] = float(d[:, large].mean() - d[:, ~large].mean())

    # ---- 混み具合と動き ----
    cl, dn, da, mix = [], [], [], []
    area = np.asarray(size, float) ** 2
    for t in range(0, T, EVERY):
        cl.append(largest_cluster_body(hist[t + 1], size))
        near = ((cen[t][:, None] - cen[t][None]) ** 2).sum(-1) <= RAD ** 2
        dn.append(near.sum(1).mean() - 1)
        da.append((near * area).sum(1).mean())
        if large.any():
            other = near[large].sum() - large.sum()
            if other:
                mix.append((near[np.ix_(large, large)].sum() - large.sum(), other))
    r.update(cluster=float(np.mean(cl)), dens_n=float(np.mean(dn)), dens_area=float(np.mean(da)))
    if mix:
        a, b = np.sum(mix, axis=0)
        r["mix"] = float(a / b / ((large.sum() - 1) / (N - 1)))
    step = np.linalg.norm(np.diff(hist, axis=0), axis=2)
    for key, who in (("l", large), ("s", ~large)):
        if who.any():
            r["still_" + key], r["step_" + key] = float((step[:, who] == 0).mean()), float(step[:, who].mean())
    return r


def ci(v):
    """平均と、95% 信頼区間の半分の幅"""
    v = np.asarray(v, float)
    return v.mean(), tq(len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))


def diff(a, b):
    """a の平均 − b の平均と、95% 信頼区間の半分の幅（Welch）"""
    a, b = np.asarray(a, float), np.asarray(b, float)
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1)) if va + vb > 0 else len(a)
    return a.mean() - b.mean(), tq(df) * np.sqrt(va + vb)


def tq(df, z=1.959964):
    """t 分布の 97.5% 点（Cornish–Fisher 展開。df ≥ 10 で誤差 0.001 くらい）"""
    return z + (z ** 3 + z) / (4 * df) + (5 * z ** 5 + 16 * z ** 3 + 3 * z) / (96 * df ** 2) + (3 * z ** 7 + 19 * z ** 5 + 17 * z ** 3 - 15 * z) / (384 * df ** 3)
