"""
plan33_red.py — 砂33：赤（P=40・α=0.2）が容器の中で割れずに端で固まれるかを見る（12/19）

容器 30×15・N=40・R_W=2・B・seq、赤 × L=6・4 × wall_dir weighted・neighbor × init random・enclosure（8 通り）。
500 ステップ捨ててから 10 シード × 10000 ステップ。

測るもの（measure は plan34・plan35 でも使う）
  砂21 と同じ：往復の周期、端に続けた時間 平均・中央値・変動係数、端に 3/4 以上、区画、最大の塊、動いた割合
  砂32 と同じ密度：半径 50/13 サイトの中のほかの個体の数を、集団の位置（x の中央値）が端・中央の区画にあるときに分ける
  塊の形：最大の塊・長さ方向の四分位の幅・密度の、端 / 中央ごとの 10・50・90 パーセンタイル（10 ステップごと）
  ルールの割合（相互予期・追従・自由移動・留まる）を端 / 中央ごとに
  速さ：7 ステップで集団の位置が動いた量の絶対値（端 / 中央）
  seed 0 だけ、10 ステップごとの 集団の位置・最大の塊・四分位の幅・密度 の時系列

使い方（研究/カニ時計/ で）
    py -3.14 scripts/plan33_red.py          # 計算して data/plan33_red.json、表と図
    py -3.14 scripts/plan33_red.py table    # json から表と図だけ作り直す
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent                                   # 研究/カニ時計/
sys.path.insert(0, str(ROOT / "model"))
sys.path.insert(0, str(HERE))
from hourglass_paper2 import CrabHourglassPaper2, CONDITIONS, region_counts, largest_cluster  # noqa: E402
from plan10_theta_random import end_states, crossings_and_dwell, dwell_stats  # noqa: E402
import plan21_paper2_baseline as p21  # noqa: E402

RAD = 50 / 13
BURN, T, K = 500, 10000, 7
SEEDS = range(10)
JOBS = [dict(cond="赤", L=L, wall_dir=wd, init=ini) for L in (6.0, 4.0) for wd in ("weighted", "neighbor")
        for ini in ("random", "enclosure")]
OUT_JSON = ROOT / "data" / "plan33_red.json"
OUT_FIG = ROOT / "fig" / "plan33_red.png"


def density(pos):
    d2 = ((pos[:, None, :] - pos[None, :, :]).astype(float) ** 2).sum(-1)
    return float(((d2 <= RAD * RAD).sum(1) - 1).mean())


def measure(m, seed, burn=BURN, T=T):
    """CrabHourglassPaper2 を動かして測る。返り値は dict（JSON にできる値だけ）"""
    N = m.N
    Lx = m.x1 - m.x0
    rc, moved = [], []
    shape = {g: dict(cl=[], iq=[], de=[]) for g in ("端", "中央")}
    rules = {g: np.zeros(4) for g in ("端", "中央")}
    nr = {g: 0 for g in ("端", "中央")}
    speed = {g: [] for g in ("端", "中央")}
    series = []
    Xs = []
    for t in range(burn + T):
        m.step()
        if t < burn:
            continue
        pos = m.position
        rc.append(region_counts(pos, m.x0, m.x1))
        moved.append(float((np.abs(m.last_displacement).sum(1) > 0).mean()))
        X = float(np.median(pos[:, 0]))
        Xs.append(X)
        g = "中央" if m.x0 + Lx / 3 < X < m.x0 + 2 * Lx / 3 else "端"
        rules[g] += np.bincount(m.last_rule, minlength=4) / N
        nr[g] += 1
        if (t - burn) % 10 == 0:
            cl = largest_cluster(pos)
            q = np.percentile(pos[:, 0], [25, 75])
            iq = float(q[1] - q[0]); de = density(pos)
            shape[g]["cl"].append(cl); shape[g]["iq"].append(iq); shape[g]["de"].append(de)
            if len(Xs) > K:
                speed[g].append(abs(X - Xs[-1 - K]) / K)
            if seed == 0 and len(series) < 1000:
                series.append([X - m.x0, cl, iq, de])
    rc = np.asarray(rc, float)
    blk = rc[:len(rc) // K * K].reshape(-1, K, 3).mean(1)
    n, runs = crossings_and_dwell(end_states(blk[:, 0], blk[:, 2], N), dt=K)
    dwell, med, cv = dwell_stats(runs)
    pct = lambda v: np.percentile(v, [10, 50, 90]).tolist() if len(v) else [np.nan] * 3  # noqa: E731
    out = dict(seed=seed, period=(2 * T / n if n else np.inf), dwell=dwell, med=med, cv=cv,
               end75=float(np.mean((rc[:, 0] >= 0.75 * N) | (rc[:, 2] >= 0.75 * N))), mean=(rc.mean(0) / N).tolist(),
               moved=float(np.mean(moved)), series=series if seed == 0 else None, rc=rc[:3000].tolist() if seed == 0 else None)
    for g in ("端", "中央"):
        sh = shape[g]
        out[g] = dict(n=nr[g], cluster=float(np.mean(sh["cl"])) if sh["cl"] else np.nan,
                      dens=float(np.mean(sh["de"])) if sh["de"] else np.nan,
                      iq=float(np.mean(sh["iq"])) if sh["iq"] else np.nan,
                      cl_pct=pct(sh["cl"]), iq_pct=pct(sh["iq"]), de_pct=pct(sh["de"]),
                      split=float(np.mean(np.asarray(sh["cl"]) < 0.8)) if sh["cl"] else np.nan,
                      rules=(rules[g] / max(nr[g], 1)).tolist(),
                      speed=float(np.mean(speed[g])) if speed[g] else np.nan)
    out["cluster"] = float(np.nanmean([out[g]["cluster"] for g in ("端", "中央")]))
    return out


def make(job, seed):
    return CrabHourglassPaper2(seed=seed, L=job["L"], wall_dir=job["wall_dir"], init=job.get("init", "random"),
                               c_up=job.get("c_up"), **CONDITIONS[job["cond"]])


def run(args):
    i, seed = args
    out = measure(make(JOBS[i], seed), seed)
    out["i"] = i
    return out


def label(job):
    s = f"{job['cond']} L={job['L']:g} {job['wall_dir']}"
    if job.get("init", "random") != "random":
        s += f" {job['init']}"
    if job.get("c_up") is not None:
        s += f" c_up={job['c_up']}"
    return s


def summarize(results, jobs):
    rows = []
    for i, job in enumerate(jobs):
        rs = [r for r in results if r["i"] == i]
        per = np.array([r["period"] for r in rs])
        row = dict(label=label(job), period=float(np.median(per)), pmin=float(per.min()), pmax=float(per.max()))
        for k in ("dwell", "med", "cv", "end75", "moved", "cluster"):
            row[k] = float(np.nanmean([r[k] for r in rs]))
        row["mean"] = np.mean([r["mean"] for r in rs], 0).tolist()
        for g in ("端", "中央"):
            row[g] = {k: float(np.nanmean([r[g][k] for r in rs])) for k in ("dens", "iq", "cluster", "split", "speed")}
            for k in ("cl_pct", "iq_pct", "de_pct", "rules"):
                row[g][k] = np.nanmean([r[g][k] for r in rs], 0).tolist()
            row[g]["frac"] = float(np.sum([r[g]["n"] for r in rs]) / (len(rs) * T))
        rows.append(row)
    return rows


def table(rows):
    f = p21.fmt
    print("論文1 図19：往復の周期 278、端に続けた時間 55 / 59 / 0.61、端に 3/4 以上 0.14、区画 0.34 / 0.26 / 0.41")
    print("論文3 Fig.5（N=40、半径 50 mm）：密度 端 8〜10・中央 約 5（比 1.6〜2）")
    print("設定 | 往復の周期（範囲） | 端に続けた時間 平均/中央値/変動係数 | 端に3/4以上 | 区画 左/中/右 | 最大の塊 | 目安 | 密度 端/中央（比） | 最大の塊 端/中央 | 0.8未満 端/中央 | 速さ 端/中央")
    for r in rows:
        e, c = r["端"], r["中央"]
        print(f"{r['label']} | {f(r['period'])}（{f(r['pmin'])}〜{f(r['pmax'])}） | {f(r['dwell'])} / {f(r['med'])} / {f(r['cv'], '{:.2f}')} | "
              f"{r['end75']:.2f} | {' / '.join(f'{x:.2f}' for x in r['mean'])} | {r['cluster']:.2f} | {p21.score(r)}/4 | "
              f"{e['dens']:.1f} / {c['dens']:.1f}（{e['dens'] / c['dens']:.2f}） | {e['cluster']:.2f} / {c['cluster']:.2f} | "
              f"{e['split']:.2f} / {c['split']:.2f} | {e['speed']:.2f} / {c['speed']:.2f}")


def table_shape(rows):
    print("設定 | 区画 | 時間の割合 | 最大の塊 10/50/90% | 四分位の幅 10/50/90% | 密度 10/50/90% | 相互予期/追従/自由移動/留まる")
    for r in rows:
        for g in ("端", "中央"):
            d = r[g]
            print(f"{r['label']} | {g} | {d['frac']:.2f} | {' / '.join(f'{x:.2f}' for x in d['cl_pct'])} | "
                  f"{' / '.join(f'{x:.1f}' for x in d['iq_pct'])} | {' / '.join(f'{x:.1f}' for x in d['de_pct'])} | "
                  f"{' / '.join(f'{x:.2f}' for x in d['rules'])}")


def plot(results, rows, jobs, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = ["Yu Gothic", "Meiryo", "MS Gothic"]
    fig, axes = plt.subplots(len(jobs), 1, figsize=(11, 1.5 * len(jobs)), sharex=True)
    axes = np.atleast_1d(axes)
    for i, ax in enumerate(axes):
        r0 = next(r for r in results if r["i"] == i and r["seed"] == 0)
        rc = np.asarray(r0["rc"])
        rc = rc[:len(rc) // K * K].reshape(-1, K, 3).mean(1)
        x = np.arange(len(rc)) * K
        ax.stackplot(x, rc.T, colors=["#4C72B0", "#C44E52", "#55A868"], alpha=0.8)
        ax.set_ylim(0, 40); ax.set_ylabel("個体数")
        ax.set_title(f"{rows[i]['label']}（seed 0、青 左・赤 中央・緑 右）", fontsize=9, loc="left")
    axes[-1].set_xlabel("ステップ")
    fig.tight_layout()
    fig.savefig(path, dpi=110)


def main(jobs, run_fn, out_json, out_fig):
    if "table" in sys.argv:
        results = json.loads(out_json.read_text(encoding="utf-8"))
    else:
        with ProcessPoolExecutor() as ex:
            results = list(ex.map(run_fn, [(i, s) for i in range(len(jobs)) for s in SEEDS], chunksize=2))
        out_json.write_text(json.dumps(results), encoding="utf-8")
    rows = summarize(results, jobs)
    table(rows)
    print()
    table_shape(rows)
    plot(results, rows, jobs, out_fig)
    return results, rows


if __name__ == "__main__":
    main(JOBS, run, OUT_JSON, OUT_FIG)
