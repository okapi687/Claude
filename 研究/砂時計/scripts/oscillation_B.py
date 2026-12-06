"""
oscillation_B.py — 砂時計のモデル（B）が振動しているかを、論文3 と同じ測り方で調べる（12/3）

測るもの（論文3 3.1〜3.3節）
  - 集団の位置 x(t)：全個体の長さ方向の位置の中央値（容器の左端から、0〜arena_len）
  - x(t) のパワースペクトル（FFT）：一番強い周期と、そのピークの鋭さ（ピーク±2 ビンのパワー / 全体のパワー）
    鋭さが大きいほど、決まった周期で往復している（規則的な振動）
  - 端から端への移動の回数：x が左 1/3 → 右 1/3（またはその逆）に移った回数
  - 区画に続けていた時間：x が端の区画・中央の区画に続けていたステップ数の平均（Fig.6）
  論文3 は N=1, 2, 4 で周期がばらばら、N=8, 16, 40 でそろう、と比べているので、N=4・16・60 を比べる。

使い方（研究/砂時計/ で）
    py -3.14 scripts/oscillation_B.py            # 計算して data/oscillation_B.json と fig/osc_B.png を作る
    py -3.14 scripts/oscillation_B.py plot       # json から図だけ作り直す
    py -3.14 scripts/oscillation_B.py --init swarm   # トーラスで作った群れから始める（data/oscillation_B_swarm.json、fig/osc_B_swarm.png）
    py -3.14 scripts/oscillation_B.py --dirs weighted,neighbor,none   # 比べる wall_dir を指定する（ファイル名の後ろに付く）
  --init を付けると、wall_dir に "none"（壁の接線を使わない）も足し、最大の塊の割合も測る
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent                                   # 研究/砂時計/
sys.path.insert(0, str(ROOT))
from hourglass_B import CrabHourglassB, swarm_position  # noqa: E402

INIT = "random"
if "--init" in sys.argv:
    INIT = sys.argv[sys.argv.index("--init") + 1]
WALL_DIRS = ["random", "weighted", "nearest"] if INIT == "random" else ["random", "weighted", "none"]
DIRS_TAG = ""
if "--dirs" in sys.argv:                             # 比べる wall_dir を指定する（例：--dirs weighted,neighbor,none）
    WALL_DIRS = sys.argv[sys.argv.index("--dirs") + 1].split(",")
    DIRS_TAG = "_" + "-".join(WALL_DIRS)
NS = [4, 16, 60]
SEEDS = range(5)
T, BURN = 3000, 200
COND = dict(P=40, alpha=0.2)                         # 論文2 の赤
SUFFIX = ("" if INIT == "random" else f"_{INIT}") + DIRS_TAG
OUT_JSON = ROOT / "data" / f"oscillation_B{SUFFIX}.json"
OUT_FIG = ROOT / "fig" / f"osc_B{SUFFIX}.png"


def largest_cluster(pos, r=2):
    """最大の塊に入っている個体の割合（チェビシェフ距離 r 以内をつながっているとみなす）"""
    adj = np.abs(pos[:, None, :] - pos[None, :, :]).max(-1) <= r
    n = len(pos)
    seen = np.zeros(n, bool)
    best = 0
    for i in range(n):
        if seen[i]:
            continue
        st, c = [i], 0
        seen[i] = True
        while st:
            j = st.pop()
            c += 1
            for k in np.flatnonzero(adj[j] & ~seen):
                seen[k] = True
                st.append(k)
        best = max(best, c)
    return best / n


def run_one(args):
    wall_dir, N, seed = args
    m = CrabHourglassB(N=N, seed=seed, wall_dir=wall_dir, init=INIT, arena_len=90, **COND)
    x, lc = [], []
    for t in range(T):
        m.step()
        x.append(swarm_position(m.position, m.x0))
        if t % 10 == 0:
            lc.append(largest_cluster(m.position))
    return dict(wall_dir=wall_dir, N=N, seed=seed, x=x, lc=lc, arena_len=m.arena_len)


def analyze(x, arena_len):
    x = np.asarray(x[BURN:], float)
    y = x - x.mean()
    p = np.abs(np.fft.rfft(y)) ** 2
    f = np.fft.rfftfreq(len(y), d=1.0)
    p, f = p[1:], f[1:]                              # 直流を除く
    i = int(np.argmax(p))
    sharp = float(p[max(0, i - 2):i + 3].sum() / p.sum())
    # 区画：0 左 / 1 中央 / 2 右
    reg = np.digitize(x, [arena_len / 3, 2 * arena_len / 3])
    ends = reg[reg != 1]
    crossings = int((np.diff(ends) != 0).sum())
    runs = {0: [], 1: []}                            # 0 端、1 中央
    start = 0
    for t in range(1, len(reg) + 1):
        if t == len(reg) or reg[t] != reg[start]:
            runs[1 if reg[start] == 1 else 0].append(t - start)
            start = t
    return dict(period=float(1 / f[i]), sharp=sharp, crossings=crossings,
                stay_end=float(np.mean(runs[0])) if runs[0] else np.nan,
                stay_mid=float(np.mean(runs[1])) if runs[1] else np.nan,
                f=f.tolist(), p=(p / p.sum()).tolist())


def ci95(v):
    v = np.asarray(v, float)
    if len(v) < 2:
        return np.nan
    from math import sqrt
    t975 = {2: 12.71, 3: 4.30, 4: 3.18, 5: 2.78, 6: 2.57, 7: 2.45, 8: 2.36, 9: 2.31, 10: 2.26}.get(len(v), 1.96)
    return float(t975 * v.std(ddof=1) / sqrt(len(v)))


def plot(results):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = ["Yu Gothic", "MS Gothic", "sans-serif"]
    colors = {4: "tab:gray", 16: "tab:orange", 60: "tab:purple"}
    fig, axes = plt.subplots(len(WALL_DIRS), 2, figsize=(11, 2.6 * len(WALL_DIRS)),
                             gridspec_kw=dict(width_ratios=[2.2, 1]))
    for r, wd in enumerate(WALL_DIRS):
        ax, bx = axes[r]
        for N in NS:
            rs = [x for x in results if x["wall_dir"] == wd and x["N"] == N]
            r0 = next(x for x in rs if x["seed"] == 0)
            tt = np.arange(T)
            sel = (tt >= BURN) & (tt < BURN + 800)
            ax.plot(tt[sel], np.asarray(r0["x"])[sel], color=colors[N], lw=0.8, label=f"N={N}")
            pm = np.mean([x["a"]["p"] for x in rs], axis=0)
            f = np.asarray(rs[0]["a"]["f"])
            bx.plot(f, pm, color=colors[N], lw=0.8, label=f"N={N}")
        ax.set_ylim(0, results[0]["arena_len"]); ax.set_ylabel("集団の位置")
        ax.set_title(f"wall_dir={wd}：集団の位置の時系列（seed 0）", fontsize=10)
        ax.legend(loc="upper right", ncol=3, fontsize=8)
        bx.set_xlim(0, 0.1); bx.set_xlabel("周波数 [1/ステップ]"); bx.set_ylabel("パワー（割合）")
        bx.set_title("パワースペクトル（5シードの平均）", fontsize=10)
    axes[-1, 0].set_xlabel("ステップ")
    fig.suptitle(f"B・R_W=2・P={COND['P']}, α={COND['alpha']}・初期配置 {INIT}（論文3 Fig.3 と同じ見方）", fontsize=11)
    fig.tight_layout()
    OUT_FIG.parent.mkdir(exist_ok=True)
    fig.savefig(OUT_FIG, dpi=110)
    print(f"図：{OUT_FIG.relative_to(ROOT)}")


def summary(results):
    print("wall_dir  N | 周期（中央値） | 鋭さ 平均±95%CI | 端から端（3000 ステップ） | 続けた時間 端 / 中央 | 最大の塊 t<100 / 全体")
    for wd in WALL_DIRS:
        for N in NS:
            a = [x["a"] for x in results if x["wall_dir"] == wd and x["N"] == N]
            sh = [v["sharp"] for v in a]
            print(f"{wd:8s} {N:3d} | {np.median([v['period'] for v in a]):6.1f} "
                  f"({', '.join(f'{v['period']:.0f}' for v in a)}) | {np.mean(sh):.3f}±{ci95(sh):.3f} | "
                  f"{np.mean([v['crossings'] for v in a]):6.1f} | "
                  f"{np.nanmean([v['stay_end'] for v in a]):5.1f} / {np.nanmean([v['stay_mid'] for v in a]):5.1f} | "
                  f"{np.mean([np.mean(x['lc'][:10]) for x in results if x['wall_dir'] == wd and x['N'] == N and 'lc' in x] or [np.nan]):.2f} / "
                  f"{np.mean([np.mean(x['lc']) for x in results if x['wall_dir'] == wd and x['N'] == N and 'lc' in x] or [np.nan]):.2f}")


if __name__ == "__main__":
    if "plot" in sys.argv:
        results = json.loads(OUT_JSON.read_text(encoding="utf-8"))
    else:
        jobs = [(wd, N, s) for wd in WALL_DIRS for N in NS for s in SEEDS]
        with ProcessPoolExecutor() as ex:
            results = list(ex.map(run_one, jobs))
        for x in results:
            x["a"] = analyze(x["x"], x["arena_len"])
        OUT_JSON.parent.mkdir(exist_ok=True)
        OUT_JSON.write_text(json.dumps(results), encoding="utf-8")
    summary(results)
    plot(results)
