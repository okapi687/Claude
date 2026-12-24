"""
plan37_long_wall_w.py — 砂37：細長い容器（論文3 の寸法）と接線の重み wall_w を組み合わせる（12/21）

容器 30×15・55×9・46×8・40×7（砂31）× 読み方 B weighted・wall_w ω_w=1 nearest・wall_w ω_w=1 weighted。
緑・L=4・N=40・R_W=2・seq、500 ステップ捨ててから 10 シード × 10000 ステップ。
測り方は plan33_red.py の measure に、群れの長さ・端にいるときの区画内の数・中央を通る時間を足した。
密度の半径は 50 mm を容器ごとの甲長（30×15 は 13 mm、55×9 は 11、46×8 は 13、40×7 は 15）で割ったサイト数。

使い方（研究/カニ時計/ で）
    py -3.14 scripts/plan37_long_wall_w.py          # 計算して data/plan37_long_wall_w.json、表と図
    py -3.14 scripts/plan37_long_wall_w.py table    # json から表と図だけ作り直す
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import plan33_red as p33  # noqa: E402
import plan21_paper2_baseline as p21  # noqa: E402

ARENAS = [(30, 15, 13), (55, 9, 11), (46, 8, 13), (40, 7, 15)]          # 長さ・幅・甲長 mm
READS = [("B weighted", dict(wall_dir="weighted")),
         ("ω_w=1 nearest", dict(wall_dir="nearest", wall_w=1.0)),
         ("ω_w=1 weighted", dict(wall_dir="weighted", wall_w=1.0))]
JOBS = [dict(arena=a, read=r) for a in ARENAS for r in READS]
OUT_JSON = ROOT / "data" / "plan37_long_wall_w.json"
OUT_FIG = ROOT / "fig" / "plan37_long_wall_w.png"


def label(job):
    al, aw, mm = job["arena"]
    return f"{al}×{aw} {job['read'][0]}"


def run(args):
    i, seed = args
    job = JOBS[i]
    al, aw, mm = job["arena"]
    m = p33.CrabHourglassPaper2(seed=seed, L=4.0, arena_len=al, arena_w=aw, **job["read"][1], **p33.CONDITIONS["緑"])
    p33.RAD = 50 / mm
    extra = dict(span=[], inend=[], state=[])
    step0 = m.step

    def step():
        step0()
        if m.t <= p33.BURN:
            return
        x = m.position[:, 0]
        extra["span"].append(float(np.percentile(x, 95) - np.percentile(x, 5)))
        rc = p33.region_counts(m.position, m.x0, m.x1)
        med = float(np.median(x)) - m.x0
        st = 0 if med < al / 3 else (2 if med > 2 * al / 3 else 1)
        extra["state"].append(st)
        if st != 1:
            extra["inend"].append(int(rc[st]))
    m.step = step
    out = p33.measure(m, seed)
    out["i"] = i
    st = np.array(extra["state"])
    # 端から端への移り：端の区画（集団の位置）にいたステップだけを並べ、前と違う端に変わった所を「移った」とする。
    # 中央を通る時間＝前の端に最後にいたステップから次の端に初めて着いたステップまで（境目での行き来は端に続けたうちに入れる）
    # 端に続けた時間＝その端に初めて着いてから最後にいたステップまで（途中で中央に少し出ても続けたとみなす）
    idx = np.flatnonzero(st != 1)
    through, endrun = [], []
    if len(idx):
        sides = st[idx]
        ch = np.flatnonzero(sides[1:] != sides[:-1])            # 端が変わった所
        starts = np.r_[0, ch + 1]
        ends = np.r_[ch, len(idx) - 1]
        for a_, b_ in zip(starts[1:-1], ends[1:-1]):             # 最初と最後の滞在は切れているので外す
            endrun.append(int(idx[b_] - idx[a_] + 1))
        for c in ch:
            through.append(int(idx[c + 1] - idx[c] - 1))
    out["span"] = float(np.median(extra["span"]))
    out["inend"] = float(np.median(extra["inend"])) if extra["inend"] else np.nan
    out["through"] = float(np.median(through)) if through else np.nan
    out["endrun"] = float(np.median(endrun)) if endrun else np.nan
    return out


def summarize(results):
    rows = p33.summarize(results, JOBS)
    for i, r in enumerate(rows):
        rs = [x for x in results if x["i"] == i]
        for k in ("span", "inend", "through", "endrun"):
            r[k] = float(np.nanmean([x[k] for x in rs]))
        r["alen"] = JOBS[i]["arena"][0] / 3
    return rows


def table(rows):
    f = p21.fmt
    print("論文1 図19：往復の周期 278、端に続けた時間 55 / 59 / 0.61、端に 3/4 以上 0.14、区画 0.34 / 0.26 / 0.41")
    print("論文3：端の区画に続けた時間は 14〜35 秒が多く、中央はほとんど 7 秒未満（中央を通る時間 / 端に続けた時間 はおよそ 0.2〜0.5 以下）。密度 端 8〜10・中央 約 5")
    print("設定 | 往復の周期（範囲） | 端に続けた時間 平均/中央値/変動係数 | 端に3/4以上 | 区画 左/中/右 | 最大の塊 | 目安 | 区画の長さ | 群れの長さ | 端にいるとき区画内 | 集団の位置 端に続けた / 中央を通る（比）中央値 | 密度 端/中央（比） | 速さ 端/中央")
    for r in rows:
        e, c = r["端"], r["中央"]
        print(f"{r['label']} | {f(r['period'])}（{f(r['pmin'])}〜{f(r['pmax'])}） | {f(r['dwell'])} / {f(r['med'])} / {f(r['cv'], '{:.2f}')} | "
              f"{r['end75']:.2f} | {' / '.join(f'{x:.2f}' for x in r['mean'])} | {r['cluster']:.2f} | {p21.score(r)}/4 | "
              f"{r['alen']:.1f} | {r['span']:.1f} | {r['inend']:.1f} | {r['endrun']:.0f} / {r['through']:.0f}（{r['through'] / r['endrun']:.2f}） | "
              f"{e['dens']:.1f} / {c['dens']:.1f}（{e['dens'] / c['dens']:.2f}） | {e['speed']:.2f} / {c['speed']:.2f}")


if __name__ == "__main__":
    p33.label = label
    if "table" in sys.argv:
        results = json.loads(OUT_JSON.read_text(encoding="utf-8"))
    else:
        with ProcessPoolExecutor() as ex:
            results = list(ex.map(run, [(i, s) for i in range(len(JOBS)) for s in p33.SEEDS], chunksize=2))
        OUT_JSON.write_text(json.dumps(results), encoding="utf-8")
    rows = summarize(results)
    table(rows)
    print()
    p33.table_shape(rows)
    p33.plot(results, rows, JOBS, OUT_FIG)
