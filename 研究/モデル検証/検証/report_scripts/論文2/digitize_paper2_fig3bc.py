"""論文2 の図3b,c（整列度・密度の時間変化）の線を、PDF の画像から読み取って CSV にする（12/13）

- 論文の PDF（研究/paper/2_emergenceOfACoherentAndCohesiveSwarm.pdf）の 5ページ目にある図3 の画像
  （1210×618 ピクセル）を PyMuPDF で取り出し、赤・緑・青の線の画素を色で拾う。
- 横軸：図の下の目盛り t=0, 500, 1000, 1500 の位置（x=763, 904, 1046, 1188 ピクセル）から、1列ごとに t に直す。
  1列 ≒ 3.5 ステップなので、論文の線を約 3.5 ステップごとに平均した値になる。
- 縦軸：左の目盛りの位置から直す。図3b は 1.0 が y=50、0.0 が y=231。図3c は 5 が y=353、0 が y=534。
- 1列の中に同じ色の画素が何個かあるときは、その平均の高さを使う。ほかの色の線に隠れた列は空（NaN）にする。
- 線が重なる所（はじめの 0〜100 ステップの赤・緑・青、図3c の赤と緑）は、上に描かれた色しか拾えないので、
  値はおおよそ。

出力
  研究/モデル検証/検証/report_data/paper2_fig3bc/paper_fig3bc.csv（t, pol_青, pol_赤, pol_緑, dens_青, dens_赤, dens_緑）
  研究/モデル検証/検証/report_data/paper2_fig3bc/check_digitize.png（元の画像と読み取った線を並べた確認用の図）

使い方：py -3.14 研究/モデル検証/検証/report_scripts/論文2/digitize_paper2_fig3bc.py（PyMuPDF が要る：py -3.14 -m pip install pymupdf）
"""
from pathlib import Path

import numpy as np
import pymupdf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[3]          # 研究/モデル検証/（12/19 に report_scripts/論文2/ へ移した）
PDF = ROOT.parent / "paper" / "2_emergenceOfACoherentAndCohesiveSwarm.pdf"
OUT = ROOT / "検証" / "report_data" / "paper2_fig3bc"

X_T0, X_T1500 = 763, 1188                           # 横軸の目盛り t=0 と t=1500 の位置
PANELS = {                                          # 枠の上下（行）、目盛りの位置 → 値
    "pol": dict(rows=(44, 237), y0=231, y1=50, v1=1.0),     # 図3b：0.0 が 231、1.0 が 50
    "dens": dict(rows=(347, 540), y0=534, y1=353, v1=5.0),  # 図3c：0 が 534、5 が 353
}
COLS = (747, 1204)                                  # 枠の内側（列）


def load_figure():
    doc = pymupdf.open(PDF)
    page = doc[4]                                   # 5ページ目（図2・図3）
    for img in page.get_images():
        if (img[2], img[3]) == (1210, 618):
            pix = pymupdf.Pixmap(doc, img[0])
            if pix.n > 3:
                pix = pymupdf.Pixmap(pymupdf.csRGB, pix)
            return np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3).astype(int)
    raise RuntimeError("図3 の画像が見つかりません")


def masks(a):
    R, G, B = a[..., 0], a[..., 1], a[..., 2]
    return {
        "赤": (R > 170) & (G < 110) & (B < 110),
        "緑": (G > 170) & (R > 90) & (R < 210) & (B < 140),
        "青": (B > 150) & (R < 110) & (G < 110),
    }


def main():
    a = load_figure()
    m = masks(a)
    cols = np.arange(COLS[0], COLS[1] + 1)
    t = (cols - X_T0) / (X_T1500 - X_T0) * 1500
    keep = (t >= 0) & (t <= 1500)
    cols, t = cols[keep], t[keep]

    data = {"t": np.round(t, 1)}
    for key, p in PANELS.items():
        r0, r1 = p["rows"]
        for name in ("青", "赤", "緑"):
            vals = np.full(len(cols), np.nan)
            for j, c in enumerate(cols):
                ys = np.flatnonzero(m[name][r0:r1 + 1, c]) + r0
                if len(ys):
                    vals[j] = (p["y0"] - ys.mean()) / (p["y0"] - p["y1"]) * p["v1"]
            data[f"{key}_{name}"] = np.round(vals, 3)

    OUT.mkdir(parents=True, exist_ok=True)
    names = list(data)
    arr = np.column_stack([data[k] for k in names])
    np.savetxt(OUT / "paper_fig3bc.csv", arr, delimiter=",", header=",".join(names), comments="", fmt="%g",
               encoding="utf-8")

    # 確認用の図：左に元の画像、右に読み取った線
    plt.rcParams["font.family"] = ["Yu Gothic", "Meiryo", "MS Gothic", "sans-serif"]
    fig, ax = plt.subplots(2, 2, figsize=(11, 6.5), gridspec_kw=dict(width_ratios=[1, 1.2]))
    col = {"青": "tab:blue", "赤": "tab:red", "緑": "tab:green"}
    for i, (key, p) in enumerate(PANELS.items()):
        r0, r1 = p["rows"]
        ax[i, 0].imshow(a[r0 - 10:r1 + 10, 700:1210].astype(np.uint8))
        ax[i, 0].set_title(f"論文 図3{'bc'[i]}（PDF の画像）")
        ax[i, 0].axis("off")
        for name in ("青", "赤", "緑"):
            ax[i, 1].plot(data["t"], data[f"{key}_{name}"], color=col[name], lw=0.8, label=name)
        ax[i, 1].set_xlim(0, 1500)
        ax[i, 1].set_ylim(0, p["v1"])
        ax[i, 1].set_title(f"読み取った線（{'整列度' if key == 'pol' else '密度'}）")
        ax[i, 1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "check_digitize.png", dpi=110)

    print("保存:", OUT / "paper_fig3bc.csv", f"（{len(cols)} 行）")
    late = data["t"] >= 1000
    for key in PANELS:
        for name in ("青", "赤", "緑"):
            v = data[f"{key}_{name}"]
            print(f"{key} {name}: t=1000〜1500 の平均 {np.nanmean(v[late]):.3f}、空の列 {np.isnan(v).sum()}")


if __name__ == "__main__":
    main()
