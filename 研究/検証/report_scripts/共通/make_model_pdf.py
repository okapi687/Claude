"""研究/モデル実装.md から 研究/モデル実装.pdf を作る（12/23）。

使い方：py -3.14 検証/report_scripts/共通/make_model_pdf.py
Markdown は、この原稿で使っている書き方（見出し・表・箇条書き・コード・図）だけに対応する。PDF にするのに Edge か Chrome を使う。
"""
import html
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]          # 研究/
SRC, OUT = ROOT / "モデル実装.md", ROOT / "モデル実装.pdf"

# 図の高さの上限（mm）。書いていない図は 80
HEIGHT = {"fig01_int_bias": 58, "sem_fan": 62, "s1203_flow": 72, "fig05_paper1_follow_chain": 66, "fig36_planN_fig3a": 122,
          "fig35_planM_fig8": 122, "fig30_planJ_snapshots": 120, "fig56_paper2_fig3bc_30seeds": 100, "fig40_planN_trio": 92}

CSS = """
@page { size: A4; margin: 16mm 15mm 17mm;
  @bottom-center { content: counter(page) " / " counter(pages); font: 8pt "Yu Gothic", sans-serif; color: #666; } }
body { font: 9.8pt/1.65 "Yu Gothic Medium", "Yu Gothic", "Meiryo", sans-serif; color: #1c1c1c; margin: 0; }
h1 { font-size: 19pt; line-height: 1.35; margin: 0 0 4mm; }
h2 { font-size: 14.5pt; margin: 9mm 0 3mm; padding-bottom: 1mm; border-bottom: 0.4mm solid #1f4e79; color: #1f4e79; }
h3 { font-size: 11.5pt; margin: 6mm 0 2mm; }
h1, h2, h3, .lead { break-after: avoid; }
p { margin: 0 0 2.2mm; } ul, ol { margin: 0 0 2.5mm; padding-left: 5.5mm; } li { margin-bottom: 0.8mm; }
table { border-collapse: collapse; width: 100%; margin: 1.5mm 0 4mm; font-size: 8.8pt; line-height: 1.5; }
thead { display: table-header-group; } tr { break-inside: avoid; }
th, td { border: 0.2mm solid #b8c0c8; padding: 1mm 1.8mm; text-align: left; vertical-align: top; }
th { background: #e9eff5; }
code { font-family: Consolas, "Yu Gothic", monospace; font-size: 0.92em; background: #f2f3f5; padding: 0 0.6mm; overflow-wrap: anywhere; }
pre { background: #f2f3f5; padding: 2.5mm 3mm; margin: 0 0 3mm; font-size: 8.3pt; line-height: 1.5; white-space: pre-wrap; break-inside: avoid; }
pre code { background: none; padding: 0; }
figure { margin: 3mm 0 4mm; text-align: center; break-inside: avoid; }
img { max-width: 100%; }
figcaption { text-align: left; font-size: 8.6pt; line-height: 1.5; color: #333; margin-top: 1mm; }
"""


def inline(s):
    codes = []
    s = re.sub(r"`([^`]+)`", lambda m: codes.append(html.escape(m[1])) or f"\0{len(codes) - 1}\0", s)
    s = html.escape(s, quote=False)
    s = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", s)
    s = re.sub(r"\*(.+?)\*", r"<em>\1</em>", s)
    return re.sub("\0(\\d+)\0", lambda m: f"<code>{codes[int(m[1])]}</code>", s)


def convert(md):
    lines, out, i = md.splitlines(), [], 0
    while i < len(lines):
        l = lines[i]
        if l.startswith("```"):
            j = lines.index("```", i + 1)
            out.append("<pre><code>" + html.escape("\n".join(lines[i + 1:j])) + "</code></pre>")
            i = j + 1
        elif m := re.match(r"(#+) (.*)", l):
            out.append(f"<h{len(m[1])}>{inline(m[2])}</h{len(m[1])}>")
            i += 1
        elif m := re.match(r"!\[(.*?)\]\((.*?)\)", l):
            path = ROOT / m[2]
            if not path.exists():
                raise FileNotFoundError(path)
            cap = lines[i + 2]
            assert cap.startswith("**資料図"), cap
            out.append(f'<figure><img src="{path.as_uri()}" alt="{html.escape(m[1])}" style="max-height:{HEIGHT.get(path.stem, 80)}mm"><figcaption>{inline(cap)}</figcaption></figure>')
            i += 3
        elif l.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].startswith("|"):
                rows.append([inline(c.strip()) for c in lines[i].strip().strip("|").split("|")])
                i += 1
            assert len({len(r) for r in rows}) == 1, rows[0]
            tr = lambda r, t: "<tr>" + "".join(f"<{t}>{c}</{t}>" for c in r) + "</tr>"
            out.append("<table><thead>" + tr(rows[0], "th") + "</thead><tbody>" + "".join(tr(r, "td") for r in rows[2:]) + "</tbody></table>")
        elif m := re.match(r"(- |\d+\. )", l):
            tag, pat = ("ul", r"- ") if l[0] == "-" and l != "---" else ("ol", r"\d+\. ")
            items = []
            while i < len(lines) and re.match(pat, lines[i]):
                items.append("<li>" + inline(re.sub(pat, "", lines[i], count=1)).replace("[ ] ", "☐ ") + "</li>")
                i += 1
            out.append(f"<{tag}>" + "".join(items) + f"</{tag}>")
        else:
            if l.strip() and l != "---":
                cls = ' class="lead"' if re.fullmatch(r"\*\*[^*]+\*\*", l) else ""
                out.append(f"<p{cls}>{inline(l)}</p>")
            i += 1
    return "\n".join(out)


def browser():
    for base in ("ProgramFiles(x86)", "ProgramFiles", "LOCALAPPDATA"):
        for rel in ("Microsoft/Edge/Application/msedge.exe", "Google/Chrome/Application/chrome.exe"):
            p = Path(os.environ.get(base, "")) / rel
            if p.exists():
                return str(p)
    return shutil.which("google-chrome") or shutil.which("chromium")


if __name__ == "__main__":
    body = convert(SRC.read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        page, pdf = Path(tmp) / "page.html", Path(tmp) / "out.pdf"
        page.write_text(f'<!doctype html><html lang="ja"><meta charset="utf-8"><title>モデル実装</title><style>{CSS}</style>{body}</html>', encoding="utf-8")
        subprocess.run([browser(), "--headless", "--disable-gpu", f"--user-data-dir={tmp}/profile", "--no-pdf-header-footer",
                        f"--print-to-pdf={pdf}", page.as_uri()], check=True, capture_output=True, timeout=120)
        shutil.copyfile(pdf, OUT)
    print(OUT.name, OUT.stat().st_size // 1024, "KB")
