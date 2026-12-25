"""11/30 の報告スライド用に、論文の PDF（../paper）から図を切り出す。出力は ./img/paper_*.png
軸の文字は PDF の文字として載っているので、画像だけでなくページの範囲ごと描画して切り出す（座標は PDF の pt）。
"""
import os
import pymupdf

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # 報告資料/（12/10 にスクリプトを scripts/ へ移した）
PAPER = os.path.join(os.path.dirname(os.path.dirname(HERE)), "paper")
OUT = os.path.join(HERE, "img")
P1, P2, AP = "1_robustSwarmOfSoldierCrabs.pdf", "2_emergenceOfACoherentAndCohesiveSwarm.pdf", "2_Appendix.pdf"

CROPS = {
    "p2_fig3a": (P2, 5, (150, 444, 386, 650)),    # 論文2 図3a：P × α の格子
    "p2_fig3bc": (P2, 5, (388, 444, 556, 650)),   # 論文2 図3b,c：整列度・密度の時間変化
    "p2_fig4b": (P2, 6, (156, 250, 352, 432)),    # 論文2 図4b：2体の旋回の力
    "p2_figS2a": (AP, 6, (90, 128, 506, 525)),    # 付録 図S2：ルールごとの個体数
    "p2_figS3": (AP, 7, (105, 132, 485, 362)),    # 付録 図S3：ω を変えたとき
    "p1_fig8": (P1, 16, (100, 150, 500, 470)),    # 論文1 図8：P × α の格子
    "p1_fig11": (P1, 19, (120, 140, 462, 482)),   # 論文1 図11：整列度（青）・密度（赤）
}

for name, (pdf, page, clip) in CROPS.items():
    pg = pymupdf.open(os.path.join(PAPER, pdf))[page - 1]
    pg.get_pixmap(dpi=220, clip=pymupdf.Rect(*clip)).save(os.path.join(OUT, f"paper_{name}.png"))
    print("saved", name)
