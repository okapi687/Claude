"""カニ時計.md → カニ時計.pdf（12/25）

使い方：py -3.14 scripts/make_summary_pdf.py（図を描き直すときは、先に make_summary_figs.py）
変換は本体の モデル実装.pdf と同じもの（研究/モデル検証/検証/report_scripts/共通/make_model_pdf.py）を import して使う。Edge か Chrome が要る。
画像の場所は、原稿の中では 研究/ からの相対パスで書く。
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent / "モデル検証" / "検証" / "report_scripts" / "共通"))
from make_model_pdf import convert, make  # noqa: E402

if __name__ == "__main__":
    body = convert((ROOT / "カニ時計.md").read_text(encoding="utf-8"))
    for n in (4, 6):                                                # 改ページするのは 5 章（今後の課題）だけ
        body = body.replace(f'<h2 class="page">{n}.', f"<h2>{n}.")
    make(body, "カニ時計", ROOT / "カニ時計.pdf")
