"""
plan10_theta_random.py — 砂10：論文1版・θ で速度一致・random で、端に留まる時間を決めているものを調べる（12/7）

model/hourglass_paper1.py の vm_source="theta"・wall_dir="random"、容器 30×15・N=40、L=4・R_Nf=2。
基準 P=10・α=0.4・R_M=3・R_W=2 から1つずつ変える（基準を含めて 9 通り）
  R_M：2（論文1 図15）・3 ／ R_W：1・2・3 ／ P：2・10・30 ／ α：0.3・0.4・0.5・0.6（論文1 図11）
5 シード × 10000 ステップ（500 ステップ捨てる）

測るもの（論文1 図19 も同じ数え方で数え直す）
  - 往復の周期：「左の区画に半分以上」と「右の区画に半分以上」の間を移った回数 n から 2×T/n
  - 端に続けていた時間：片方の端に半分以上いる状態が続いたステップ数の平均・中央値・変動係数（論文3 Fig.6 に当たる。
    変動係数が小さいほど規則正しく往復している）
  - FFT の一番強い周期（左の区画の個体数）、片方の端に 3/4 以上いる時間、区画の平均（/N）、動いた割合

使い方（研究/カニ時計/ で）
    py -3.14 scripts/plan10_theta_random.py          # 計算して data/plan10_theta_random.json と fig/plan10_theta_random.png
    py -3.14 scripts/plan10_theta_random.py plot     # json から表と図だけ作り直す
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent                                   # 研究/カニ時計/
sys.path.insert(0, str(ROOT / "model"))
from hourglass_paper1 import CrabHourglassPaper1, region_counts  # noqa: E402

BASE = dict(P=10, alpha=0.4, R_M=3, R_W=2.0)
VARIANTS = [("基準", {}), ("R_M=2", dict(R_M=2)), ("R_W=1", dict(R_W=1.0)), ("R_W=3", dict(R_W=3.0)),
            ("P=2", dict(P=2)), ("P=30", dict(P=30)),
            ("α=0.3", dict(alpha=0.3)), ("α=0.5", dict(alpha=0.5)), ("α=0.6", dict(alpha=0.6))]
SEEDS = range(5)
BURN, T = 500, 10000
OUT_JSON = ROOT / "data" / "plan10_theta_random.json"
OUT_FIG = ROOT / "fig" / "plan10_theta_random.png"
TITLE = "砂10：論文1版・θ で速度一致・random、容器 30×15・N=40（seed 0、論文1 図19 と同じ形）"


def end_states(left, right, N):
    """片方の端に半分以上いるときだけ 0（左）・1（右）、それ以外は -1"""
    s = -np.ones(len(left), int)
    s[left >= N / 2] = 0
    s[right >= N / 2] = 1
    return s


def crossings_and_dwell(s, dt=1.0):
    """左右の端の間を移った回数と、端に続けていた時間の平均（dt はサンプルの間隔のステップ数）"""
    ends = s[s >= 0]
    n = int((np.diff(ends) != 0).sum())
    runs, start = [], None
    for t in range(len(s) + 1):
        cur = s[t] if t < len(s) else -2
        if start is not None and cur != s[start]:
            if s[start] >= 0:
                runs.append((t - start) * dt)
            start = t
        elif start is None:
            start = t
    return n, runs


def dwell_stats(runs):
    """端に続けていた時間の平均・中央値・変動係数（ばらつき。規則正しく往復するほど小さい）"""
    if not runs:
        return np.nan, np.nan, np.nan
    r = np.asarray(runs, float)
    return float(r.mean()), float(np.median(r)), float(r.std() / r.mean())


def run(args):
    name, seed = args
    kw = dict(BASE, **dict(VARIANTS)[name])
    m = CrabHourglassPaper1(seed=seed, vm_source="theta", wall_dir="random", **kw)
    rc, moved = [], []
    for t in range(BURN + T):
        m.step()
        if t >= BURN:
            rc.append(region_counts(m.position, m.x0, m.x1))
            moved.append(float((np.abs(m.last_displacement).sum(1) > 0).mean()))
    rc = np.asarray(rc)
    N = m.N
    s = end_states(rc[:, 0], rc[:, 2], N)
    n, runs = crossings_and_dwell(s)
    dwell, dwell_med, dwell_cv = dwell_stats(runs)
    # 論文1 図19 は 1 画素＝約 7.4 ステップなので、7 ステップごとに平均した値でも数える
    k = 7
    blk = rc[:len(rc) // k * k].reshape(-1, k, 3).mean(1)
    n_sm, runs_sm = crossings_and_dwell(end_states(blk[:, 0], blk[:, 2], N), dt=k)
    dwell_sm, med_sm, cv_sm = dwell_stats(runs_sm)
    left = rc[:, 0].astype(float)
    p = np.abs(np.fft.rfft(left - left.mean())) ** 2
    f = np.fft.rfftfreq(len(left))
    j = int(np.argmax(p[1:])) + 1
    return dict(name=name, seed=seed, crossings=n, period_cross=(2 * T / n if n else np.inf), dwell=dwell,
                dwell_med=dwell_med, dwell_cv=dwell_cv,
                period_sm=(2 * T / n_sm if n_sm else np.inf), dwell_sm=dwell_sm, med_sm=med_sm, cv_sm=cv_sm,
                period_fft=float(1 / f[j]),
                end75=float(np.mean((rc[:, 0] >= 0.75 * N) | (rc[:, 2] >= 0.75 * N))),
                mean=(rc.mean(0) / N).tolist(), moved=float(np.mean(moved)),
                rc=rc[:3000].tolist() if seed == 0 else None)


def paper_fig19():
    """論文1 図19（t=15000〜20000、N=40）を同じ数え方で数える（extract_paper1_figs.py で取り出した画像から）"""
    from PIL import Image
    a = np.asarray(Image.open(ROOT / "paper" / "論文1の図" / "fig19.png").convert("RGB")).astype(int)
    x0, x1, y0, y40 = 43, 722, 452, 17
    blue = (abs(a[..., 0] - 0x68) < 30) & (abs(a[..., 1] - 0xc6) < 30) & (abs(a[..., 2] - 0xf2) < 30)
    pink = (a[..., 0] > 230) & (a[..., 1] < 170) & (a[..., 2] > 150)
    b = blue[y40:y0 + 1, x0:x1].sum(0) / (y0 - y40) * 40
    g = 40 - b - pink[y40:y0 + 1, x0:x1].sum(0) / (y0 - y40) * 40
    dt = 5000 / (x1 - x0)
    s = end_states(b, g, 40)
    n, runs = crossings_and_dwell(s, dt)
    dwell, dwell_med, dwell_cv = dwell_stats(runs)
    return dict(crossings=n, period_cross=2 * 5000 / n, dwell=dwell, dwell_med=dwell_med, dwell_cv=dwell_cv)


def table(results):
    pp = paper_fig19()
    print(f"論文1 図19：往復の周期 {pp['period_cross']:.0f}（5000 ステップで端の間を {pp['crossings']} 回）、"
          f"端に続けていた時間 平均 {pp['dwell']:.0f}・中央値 {pp['dwell_med']:.0f}・変動係数 {pp['dwell_cv']:.2f}、FFT 約 230、端に 3/4 以上 0.14、区画の平均 0.34 / 0.26 / 0.41")
    print("設定 | 往復の周期（5シード） | 端に続けた時間 平均/中央値/変動係数 | FFT の周期 | 端に3/4以上 | 区画の平均 左/中/右 | 動いた割合")
    rows = []
    for name, _ in VARIANTS:
        a = [r for r in results if r["name"] == name]
        pc = [r["period_cross"] for r in a]
        row = dict(name=name, period_cross=pc, dwell=float(np.nanmean([r["dwell"] for r in a])),
                   dwell_med=float(np.nanmean([r["dwell_med"] for r in a])), dwell_cv=float(np.nanmean([r["dwell_cv"] for r in a])),
                   period_sm=float(np.mean([r["period_sm"] for r in a])), dwell_sm=float(np.nanmean([r["dwell_sm"] for r in a])),
                   med_sm=float(np.nanmean([r["med_sm"] for r in a])), cv_sm=float(np.nanmean([r["cv_sm"] for r in a])),
                   period_fft=[r["period_fft"] for r in a], end75=float(np.mean([r["end75"] for r in a])),
                   mean=np.mean([r["mean"] for r in a], 0).tolist(), moved=float(np.mean([r["moved"] for r in a])))
        rows.append(row)
        print(f"{name:6s} | {', '.join('∞' if not np.isfinite(v) else f'{v:.0f}' for v in pc)} | "
              f"{row['dwell']:.0f} / {row['dwell_med']:.0f} / {row['dwell_cv']:.2f} | "
              f"{', '.join(f'{v:.0f}' for v in row['period_fft'])} | {row['end75']:.2f} | "
              f"{' / '.join(f'{m:.2f}' for m in row['mean'])} | {row['moved']:.2f}")
    print("7 ステップごとに平均して数えた値（図19 と同じ細かさ）：設定 | 往復の周期（5シードの平均） | 端に続けた時間 平均/中央値/変動係数")
    for row in rows:
        print(f"{row['name']:6s} | {row['period_sm']:.0f} | {row['dwell_sm']:.0f} / {row['med_sm']:.0f} / {row['cv_sm']:.2f}")
    return pp, rows


def plot(results):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = ["Yu Gothic", "MS Gothic", "sans-serif"]
    cols = ["#68c6f2", "#fa76ae", "#a9dc70"]
    fig, axes = plt.subplots(len(VARIANTS), 1, figsize=(10, 1.45 * len(VARIANTS)), sharex=True)
    for ax, (name, _) in zip(axes, VARIANTS):
        r0 = next(r for r in results if r["name"] == name and r["seed"] == 0)
        rc = np.asarray(r0["rc"])
        t = BURN + np.arange(len(rc))
        ax.stackplot(t, rc.T, colors=cols, step="post")
        ax.set_xlim(t[0], t[-1]); ax.set_ylim(0, 40); ax.set_yticks([0, 20, 40])
        pc = r0["period_cross"]
        ax.set_title(f"{name}（{', '.join(f'{k}={v:g}' for k, v in dict(BASE, **dict(VARIANTS)[name]).items())}）："
                     f"往復の周期 {'∞' if not np.isfinite(pc) else f'{pc:.0f}'}", fontsize=9)
    axes[-1].set_xlabel("ステップ")
    fig.suptitle(TITLE, fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    fig.savefig(OUT_FIG, dpi=100)
    print(f"図：{OUT_FIG.relative_to(ROOT)}")


if __name__ == "__main__":
    if "plot" in sys.argv:
        results = json.loads(OUT_JSON.read_text(encoding="utf-8"))
    else:
        with ProcessPoolExecutor() as ex:
            results = list(ex.map(run, [(n, s) for n, _ in VARIANTS for s in SEEDS]))
        OUT_JSON.parent.mkdir(exist_ok=True)
        OUT_JSON.write_text(json.dumps(results), encoding="utf-8")
    table(results)
    plot(results)
