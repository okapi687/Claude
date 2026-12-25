"""
extract_paper3_figs.py — 論文3（研究/paper/3_crabsHourglass.pdf）の図2〜6 を、ページを画像にして切り出す（12/21、砂38 の報告資料用）

ページを 200 dpi で画像にし、図の位置（ページに対する割合で手で決めた）で切り出す。出力は paper/論文3の図/fig2〜fig6.png
使い方（研究/カニ時計/ で）：py -3.14 scripts/extract_paper3_figs.py
"""
from pathlib import Path

import fitz

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "paper" / "論文3の図"
# 図の名前：(ページ番号 0 始まり, 左, 上, 右, 下)（ページの幅・高さに対する割合）
BOXES = {"fig2": (2, 0.135, 0.515, 0.44, 0.93),
         "fig3": (2, 0.515, 0.60, 0.94, 0.93),
         "fig4": (3, 0.095, 0.08, 0.505, 0.375),
         "fig5": (3, 0.51, 0.09, 0.94, 0.315),
         "fig6": (3, 0.51, 0.335, 0.94, 0.56)}

if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    doc = fitz.open(ROOT.parent / "paper" / "3_crabsHourglass.pdf")
    for name, (pg, l, t, r, b) in BOXES.items():
        page = doc[pg]
        w, h = page.rect.width, page.rect.height
        clip = fitz.Rect(l * w, t * h, r * w, b * h)
        page.get_pixmap(dpi=200, clip=clip).save(OUT / f"{name}.png")
        print("作った:", OUT / f"{name}.png")
