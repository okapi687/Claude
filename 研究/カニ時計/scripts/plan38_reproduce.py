"""
plan38_reproduce.py — 砂38：今の設定で論文1 の図18・19 と論文3 の図2〜6 を再現する（12/21）

設定：緑（P=40・α=0.5）・L=4・容器 30×15・R_W=2・seq。読み方は 2 つ
  "B"  ：今の基準（wall_dir="weighted"、砂21）
  "ω_w"：端で留まる形が出た版（wall_dir="nearest"・wall_w=1、砂36）
N=1・2・4・8・16・40 × 10 シード。500 ステップ捨てて 512 × 23 ステップ（23 ステップ＝7 秒、砂12 と同じ）。
集団の位置＝長さ方向の位置の中央値。密度＝半径 50 mm（1 サイト＝13 mm で 3.8 サイト）の中のほかの個体の数。

使い方（研究/カニ時計/ で）
    py -3.14 scripts/plan38_reproduce.py          # 計算して data/plan38_reproduce.json、表と図
    py -3.14 scripts/plan38_reproduce.py table    # json から表と図だけ作り直す
出力：fig/plan38_p1_fig18.png・plan38_p1_fig19.png・plan38_p3_fig2.png〜plan38_p3_fig6.png
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "model"))
from hourglass_paper2 import CrabHourglassPaper2, CONDITIONS, region_counts  # noqa: E402

READS = {"B": ("今の基準 B（weighted）", dict(wall_dir="weighted")),
         "ω_w": ("wall_w（ω_w=1・nearest、砂36）", dict(wall_dir="nearest", wall_w=1.0))}
NS = [1, 2, 4, 8, 16, 40]
SEEDS = range(10)
BURN, K, NSAMP = 500, 23, 512
SEC = 7.0
MM = 13.0
RAD = 50 / MM
T19 = 5000
OUT_JSON = ROOT / "data" / "plan38_reproduce.json"
FIG = ROOT / "fig"
PRE = "plan38"                                       # 図のファイル名の頭（砂27 の plan27_final.py が差し替える）
SUF = {"B": "B", "ω_w": "W"}


def density(pos):
    if len(pos) < 2:
        return 0.0
    d2 = ((pos[:, None, :] - pos[None, :, :]).astype(float) ** 2).sum(-1)
    return float(((d2 <= RAD * RAD).sum(1) - 1).mean())


def region_runs(reg, dt):
    """区画の番号の列（端＝0・2、中央＝1）から、区画ごとに続けていた時間（最初と最後の切れた分は数えない）"""
    ends, center = [], []
    start = 0
    for t in range(1, len(reg) + 1):
        if t == len(reg) or reg[t] != reg[start]:
            if 0 < start and t < len(reg):
                (center if reg[start] == 1 else ends).append((t - start) * dt)
            start = t
    return ends, center


def run(args):
    read, N, seed = args
    m = CrabHourglassPaper2(seed=seed, N=N, L=4.0, **READS[read][1], **CONDITIONS["緑"])
    big = (N == 40 and seed == 0)
    gp, dens, rc, snaps, frames = [], [], [], [], []
    hist = []
    for t in range(BURN + K * NSAMP):
        m.step()
        if t < BURN:
            continue
        u = t - BURN
        if big:
            if u < T19:
                rc.append(region_counts(m.position, m.x0, m.x1).tolist())
            hist.append(m.position.copy())
            if len(hist) > 6:
                hist.pop(0)
            if u < 9 * 60 and u % 60 == 59:                  # 図18：60 ステップごとに、直前 6 ステップの軌跡
                snaps.append(np.stack(hist).tolist())
        if u % K == 0:
            gp.append(float(np.median(m.position[:, 0]) - m.x0))
            if N == 40:
                dens.append(density(m.position))
            if big:
                frames.append(m.position.tolist())
    gp = np.asarray(gp)
    p = np.abs(np.fft.rfft(gp - gp.mean())) ** 2
    order = np.argsort(p[1:])[::-1][:10] + 1
    top = (NSAMP * SEC / order).tolist()
    Lx = m.x1 - m.x0
    reg = np.digitize(gp, Lx * np.array([1 / 3, 2 / 3]))
    ends, center = region_runs(reg, SEC)
    out = dict(read=read, N=N, seed=seed, top=top, ends=ends, center=center,
               gp=gp.tolist() if (seed == 0 or N == 40) else None, dens=dens if N == 40 else None,
               power=p.tolist() if seed == 0 else None)
    if big:
        out.update(rc=rc, snaps=snaps, frames=frames, wall=m.wall.tolist(), x0=m.x0, x1=m.x1)
    return out


def table(results):
    print("論文3：N=1・2・4 は上位 10 個の周期がばらばら、N=8・16・40 は 1 位が 100 秒以内（65〜98 秒）。"
          "端に続けた時間は 14〜35 秒が多い、中央はほとんど 7 秒未満。N=40 の密度は端 8〜10・中央 約 5")
    print("読み方 | N | 1 位の周期（秒、10 シードの中央値と範囲） | 1 位が 100 秒以内 | 端に続けた時間 中央値・14〜35 秒の割合 | 中央 7 秒（1 回）の割合 | 密度 端/中央")
    for read in READS:
        for N in NS:
            a = [r for r in results if r["read"] == read and r["N"] == N]
            first = np.array([r["top"][0] for r in a])
            ends = np.concatenate([r["ends"] for r in a] + [[]])
            cen = np.concatenate([r["center"] for r in a] + [[]])
            s = (f"{read} | {N} | {np.median(first):.0f}（{first.min():.0f}〜{first.max():.0f}） | {np.mean(first <= 100):.1f} | "
                 f"{np.median(ends) if ends.size else np.nan:.0f}・{np.mean((ends >= 14) & (ends <= 35)) if ends.size else np.nan:.2f} | "
                 f"{np.mean(cen <= SEC) if cen.size else np.nan:.2f}")
            if N == 40:
                gp = np.concatenate([r["gp"] for r in a]); de = np.concatenate([r["dens"] for r in a])
                Lx = 30
                ein = (gp < Lx / 3) | (gp > 2 * Lx / 3)
                s += f" | {de[ein].mean():.1f} / {de[~ein].mean():.1f}"
            print(s)


def plots(results):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = ["Yu Gothic", "Meiryo", "MS Gothic"]
    big = {r["read"]: r for r in results if r.get("rc") is not None}
    col = ["#4C72B0", "#C44E52", "#55A868"]

    # 論文1 図19
    fig, axes = plt.subplots(len(READS), 1, figsize=(10, 2.3 * len(READS)), sharex=True)
    for ax, read in zip(axes, READS):
        rc = np.asarray(big[read]["rc"], float)
        ax.stackplot(np.arange(len(rc)), rc.T, colors=col, alpha=0.9, labels=["左", "中央", "右"])
        ax.set_ylim(0, 40); ax.set_xlim(0, len(rc)); ax.set_ylabel("個体数")
        ax.set_title(READS[read][0], loc="left", fontsize=11)
    axes[0].legend(loc="upper right", ncol=3, fontsize=9)
    axes[-1].set_xlabel("ステップ（500 ステップ捨てたあと、seed 0）")
    fig.tight_layout(); fig.savefig(FIG / f"{PRE}_p1_fig19.png", dpi=120); plt.close(fig)

    # 論文1 図18
    for read in READS:
        r = big[read]
        wall = np.asarray(r["wall"])
        fig, axes = plt.subplots(3, 3, figsize=(9, 6))
        for k, ax in enumerate(axes.ravel()):
            tr = np.asarray(r["snaps"][k])
            ax.imshow(np.where(wall, 0, 1).T, origin="lower", cmap="gray", vmin=0, vmax=1)
            for i in range(tr.shape[1]):
                ax.plot(tr[:, i, 0], tr[:, i, 1], color="k", lw=0.6)
            ax.plot(tr[-1, :, 0], tr[-1, :, 1], "s", ms=2.5, color="k")
            ax.set_xlim(r["x0"] - 2, r["x1"] + 1); ax.set_ylim(wall.shape[1] / 2 - 10, wall.shape[1] / 2 + 9)
            ax.set_xticks([]); ax.set_yticks([]); ax.set_title(f"t={60 * (k + 1)}", fontsize=9)
        fig.suptitle(f"{READS[read][0]}：60 ステップごと、線は直前 6 ステップの軌跡", fontsize=11)
        fig.tight_layout(); fig.savefig(FIG / f"{PRE}_p1_fig18_{SUF[read]}.png", dpi=120); plt.close(fig)

    # 論文3 Fig.2：1 回の移り（端を出る 3 コマ前から 9 コマ）
    for read in READS:
        r = big[read]
        gp = np.asarray(r["gp"]); wall = np.asarray(r["wall"])
        reg = np.digitize(gp, 30 * np.array([1 / 3, 2 / 3]))
        k0 = next(i for i in range(3, len(reg) - 9) if reg[i - 1] in (0, 2) and reg[i] == 1 and
                  any(reg[j] == 2 - reg[i - 1] for j in range(i, i + 8)))
        fig, axes = plt.subplots(9, 1, figsize=(5, 8.5))
        for j, ax in enumerate(axes):
            f = np.asarray(r["frames"][k0 - 3 + j])
            ax.imshow(np.where(wall, 0.35, 0.85).T, origin="lower", cmap="gray", vmin=0, vmax=1)
            ax.plot(f[:, 0], f[:, 1], "o", ms=2.5, color="k")
            ax.plot(gp[k0 - 3 + j] + r["x0"], wall.shape[1] / 2 - 0.5, "x", ms=10, mew=2, color="white")
            ax.set_xlim(r["x0"] - 1, r["x1"]); ax.set_ylim(wall.shape[1] / 2 - 9, wall.shape[1] / 2 + 8)
            ax.set_xticks([]); ax.set_yticks([])
            ax.text(r["x1"] - 0.5, wall.shape[1] / 2 + 6, f"{(k0 - 3 + j) * 7} 秒", ha="right", va="top", fontsize=8, color="k")
        for e in (10, 20):
            for ax in axes:
                ax.axvline(r["x0"] + e, color="w", lw=0.6, ls=":")
        fig.suptitle(READS[read][0], fontsize=10)
        fig.tight_layout(h_pad=0.1); fig.savefig(FIG / f"{PRE}_p3_fig2_{SUF[read]}.png", dpi=120); plt.close(fig)

    # 論文3 Fig.3：集団の位置（1200〜2400 秒）とパワースペクトル、N=1・4・40
    fig, axes = plt.subplots(6, 2, figsize=(11, 8), gridspec_kw=dict(width_ratios=[4, 1]))
    rows = [(read, N) for read in READS for N in (1, 4, 40)]
    tsec = np.arange(NSAMP) * SEC
    sel = (tsec >= 1200) & (tsec <= 2400)
    fr = np.arange(NSAMP // 2 + 1) / (NSAMP * SEC)
    for (read, N), (a1, a2) in zip(rows, axes):
        r = next(x for x in results if x["read"] == read and x["N"] == N and x["seed"] == 0)
        gp = np.asarray(r["gp"]) * MM
        a1.plot(tsec[sel], gp[sel], color="k", lw=0.8); a1.set_ylim(0, 30 * MM); a1.set_xlim(1200, 2400)
        a1.set_ylabel(f"N={N}", fontsize=9); a1.text(1210, 30 * MM * 0.85, READS[read][0], fontsize=8)
        a2.plot(fr[1:], np.asarray(r["power"])[1:], color="k", lw=0.8); a2.set_xlim(0, 0.07); a2.set_yticks([])
    axes[-1, 0].set_xlabel("時間（秒）"); axes[-1, 1].set_xlabel("周波数（1/秒）")
    fig.text(0.005, 0.5, "集団の位置（mm、1 サイト＝13 mm）", rotation=90, va="center", fontsize=9)
    fig.tight_layout(rect=(0.02, 0, 1, 1)); fig.savefig(FIG / f"{PRE}_p3_fig3.png", dpi=120); plt.close(fig)

    # 論文3 Fig.4：上位 10 個の周期
    fig, axes = plt.subplots(1, len(READS), figsize=(11, 4), sharey=True)
    for ax, read in zip(axes, READS):
        for xi, N in enumerate(NS):
            a = [r for r in results if r["read"] == read and r["N"] == N]
            for r in a:
                ax.plot(np.full(10, xi) + np.random.default_rng(r["seed"]).uniform(-0.15, 0.15), r["top"], ".", color="k", ms=3)
            ax.plot([xi], [np.median([r["top"][0] for r in a])], "_", color="#C44E52", ms=18, mew=2)
        ax.set_yscale("log"); ax.set_xticks(range(len(NS))); ax.set_xticklabels(NS); ax.set_xlabel("N")
        ax.axhline(100, color="#999", ls=":", lw=1); ax.set_title(READS[read][0], fontsize=10)
    axes[0].set_ylabel("上位 10 個の周期（秒）")
    fig.tight_layout(); fig.savefig(FIG / f"{PRE}_p3_fig4.png", dpi=120); plt.close(fig)

    # 論文3 Fig.5：集団の位置と密度
    fig, axes = plt.subplots(1, len(READS), figsize=(11, 4), sharey=True)
    for ax, read in zip(axes, READS):
        a = [r for r in results if r["read"] == read and r["N"] == 40]
        gp = np.concatenate([r["gp"] for r in a]) * MM; de = np.concatenate([r["dens"] for r in a])
        ax.plot(gp, de, ".", color="k", ms=1.5, alpha=0.4)
        ax.set_xlim(0, 30 * MM); ax.set_xlabel("集団の位置（mm）"); ax.set_title(READS[read][0], fontsize=10)
        for e in (10 * MM, 20 * MM):
            ax.axvline(e, color="#999", ls=":", lw=1)
    axes[0].set_ylabel("半径 50 mm の中のほかの個体の数")
    fig.tight_layout(); fig.savefig(FIG / f"{PRE}_p3_fig5.png", dpi=120); plt.close(fig)

    # 論文3 Fig.6：区画に続けていた時間
    fig, axes = plt.subplots(1, len(READS), figsize=(11, 4), sharey=True)
    bins = np.arange(0, 7 * 15, 7) + 0.0
    for ax, read in zip(axes, READS):
        a = [r for r in results if r["read"] == read and r["N"] == 40]
        # 続けていた時間は 7 秒の倍数（記録の回数 × 7）。論文3 と同じく、1 回だけ（7 秒）を「0〜7 秒」のきざみに入れる
        ends = np.concatenate([r["ends"] for r in a]) - SEC; cen = np.concatenate([r["center"] for r in a]) - SEC
        ax.hist(np.clip(ends, 0, bins[-1] - 1) + 0.01, bins=bins, color="#bbbbbb", edgecolor="k", label="端の区画")
        ax.hist(np.clip(cen, 0, bins[-1] - 1) + 0.01, bins=bins, fill=False, hatch="++", edgecolor="k", label="中央の区画")
        ax.set_xlabel("続けていた時間（秒、7 秒きざみ）"); ax.set_title(READS[read][0], fontsize=10)
        ax.legend(fontsize=9)
    axes[0].set_ylabel("回数（10 シード）")
    fig.tight_layout(); fig.savefig(FIG / f"{PRE}_p3_fig6.png", dpi=120); plt.close(fig)


if __name__ == "__main__":
    if "table" in sys.argv:
        results = json.loads(OUT_JSON.read_text(encoding="utf-8"))
    else:
        jobs = [(read, N, s) for read in READS for N in NS for s in SEEDS]
        with ProcessPoolExecutor() as ex:
            results = list(ex.map(run, jobs, chunksize=2))
        OUT_JSON.write_text(json.dumps(results), encoding="utf-8")
    table(results)
    plots(results)
