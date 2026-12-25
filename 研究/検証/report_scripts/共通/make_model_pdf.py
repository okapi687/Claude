"""研究/ の md から PDF を作る（12/23。12/25 に検証メモも作れるようにした）。

- モデル実装.md → モデル実装.pdf
- 検証メモ_….md → 手元用/検証メモ_….pdf（元の研究フォルダに移す、読むだけの写し）

使い方：py -3.14 検証/report_scripts/共通/make_model_pdf.py（図を描き直すときは、先に make_model_figs.py）
「> ○ …」の行は、話題の結論の帯になる（○ △ × ⇒ で色が変わる）。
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
MEMO = "検証メモ_2026-11-18〜2026-12-14"
DOCS = [(ROOT / "モデル実装.md", ROOT / "モデル実装.pdf"), (ROOT / f"{MEMO}.md", ROOT / "手元用" / f"{MEMO}.pdf")]

# PNG の図の幅（mm）。SVG（make_model_figs.py で作る）は、描いた大きさのまま載せる
WIDTH = {"fig01_int_bias": 105, "sem_fan": 150}
MEMO_WIDTH = {"p2_fig3a": 118}          # 検証メモだけ小さくする（11/24 の話題を1ページに収める）
MARK = {"○": "ok", "△": "part", "×": "ng", "⇒": "go"}

CSS = """
@page { size: A4; margin: 15mm 16mm 16mm;
  @bottom-center { content: counter(page) " / " counter(pages); font: 8.5pt "Yu Gothic", sans-serif; color: #666; } }
* { box-sizing: border-box; }
body { font: 500 10.3pt/1.7 "Yu Gothic", "Meiryo", sans-serif; color: #222; margin: 0; line-break: strict; }
h1 { font-size: 20pt; line-height: 1.35; margin: 0 0 4mm; }
h2 { font-size: 16pt; margin: 0 0 4mm; padding: 1.5mm 4mm; background: #1f4e79; color: #fff; break-after: avoid; }
li.todo { list-style: "☐ "; } p + h2, ul + h2, table + h2, section + h2 { margin-top: 8mm; } h2.page { break-before: page; }
h3 { font-size: 12.5pt; line-height: 1.45; margin: 0 0 2mm; color: #1f4e79; break-after: avoid; }
section { break-inside: avoid; margin: 0 0 7mm; } section.long { break-inside: auto; }
p { margin: 0 0 2.2mm; } .lead { break-after: avoid; margin-top: 3mm; } ul, ol { margin: 0 0 2mm; padding-left: 6mm; } li { margin-bottom: 0.7mm; }
.box { display: flex; gap: 3mm; font-weight: 700; padding: 1.8mm 3.5mm; margin: 0 0 3mm; background: #eef3f8; border-radius: 1mm; break-after: avoid; }
.box.ok { background: #e6f4ea; } .box.part { background: #fdf3dc; } .box.ng { background: #fbe9e7; }
.ok .m, td .ok { color: #1e7b3a; } .part .m, td .part { color: #a86400; } .ng .m, td .ng { color: #c0392b; } .go .m { color: #1f4e79; } td .m { font-weight: 700; }
table { border-collapse: collapse; width: 100%; margin: 1mm 0 3.5mm; font-size: 9.5pt; line-height: 1.5; }
thead { display: table-header-group; } tr { break-inside: avoid; }
th, td { border-bottom: 0.2mm solid #cfd5db; padding: 1.1mm 2mm; text-align: left; vertical-align: top; }
th { border-bottom: 0.4mm solid #1f4e79; font-weight: 700; } .nw { white-space: nowrap; }
code { font-family: Consolas, "Yu Gothic", monospace; font-size: 0.92em; background: #f1f3f5; padding: 0 0.7mm; overflow-wrap: anywhere; }
pre { background: #f1f3f5; padding: 2.5mm 3.5mm; margin: 0 0 2.5mm; font-size: 8.8pt; line-height: 1.5; white-space: pre-wrap; } pre code { background: none; padding: 0; }
figure { margin: 1mm 0 3mm; text-align: center; break-inside: avoid; } img { max-width: 100%; display: block; margin: 0 auto; }
li ul { margin: 0.5mm 0 1mm; } li.go { list-style: none; } li.go::before { content: "⇒"; color: #1f4e79; font-weight: 700; margin-left: -5mm; margin-right: 1.5mm; }
.label { font-weight: 700; color: #1f4e79; }
figcaption { text-align: left; font-size: 9pt; line-height: 1.55; color: #444; margin-top: 1.2mm; }
"""


def inline(s):
    codes = []
    s = re.sub(r"`([^`]+)`", lambda m: codes.append(html.escape(m[1])) or f"\0{len(codes) - 1}\0", s)
    s = html.escape(s, quote=False)
    s = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", s)            # リンク先は PDF から開けないので、名前だけ残す
    s = re.sub(r"@@(.+?)@@", r"<span class=label>\1</span>", s)
    s = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", s)
    s = re.sub(r"\*(.+?)\*", r"<em>\1</em>", s)
    return re.sub("\0(\\d+)\0", lambda m: f"<code>{codes[int(m[1])]}</code>", s)


def item(s):
    if s.startswith("⇒ "):
        return "<li class=go>" + inline(s[2:])
    if s.startswith("[ ] "):
        return "<li class=todo>" + inline(s[4:])
    return "<li>" + inline(s)


def memo(md):
    """検証メモ用：日付の見出しを1つの話題（###）にして、「目的：」などの見出し語を目立たせる"""
    md = re.sub(r"(?m)^## (?=\d+/\d+)", "### ", md)
    md = md.replace("\n### ", "\n## 日付ごとの記録（新しい順）\n\n### ", 1)
    return re.sub(r"(?m)^- ((?:目的|モデル|条件|やったこと|結果|分かったこと|次にやること|詳しく|決めたこと|理由|残すもの|結果・分かったこと)(?:（[^：]*）)?：)", r"- @@\1@@", md)


def convert(md, width=WIDTH):
    lines, out, i = md.splitlines(), [], 0
    opened = False
    while i < len(lines):
        l = lines[i]
        if l.startswith("```"):
            j = lines.index("```", i + 1)
            out.append("<pre><code>" + html.escape("\n".join(lines[i + 1:j])) + "</code></pre>")
            i = j + 1
        elif m := re.match(r"(#+) (.*)", l):
            n = len(m[1])
            if opened:
                out.append("</section>")
            opened = n == 3
            if opened:            # ### の話題は、できるだけ1ページに収める。長い一覧（5 章より後の表）は分けてよい
                out.append("<section>")
            page = ' class="page"' if n == 2 and m[2][:2] in ("4.", "5.", "6.") else ""
            out.append(f"<h{n}{page}>{inline(m[2])}</h{n}>")
            i += 1
        elif l.startswith("> "):
            out.append(f'<div class="box {MARK[l[2]]}"><span class="m">{l[2]}</span><span>{inline(l[4:])}</span></div>')
            i += 1
        elif m := re.match(r"!\[(.*?)\]\((.*?)\)", l):
            path = ROOT / m[2]
            if not path.exists():
                raise FileNotFoundError(path)
            cap = lines[i + 2]
            assert cap.startswith("**資料図"), cap
            style = f' style="width:{width[path.stem]}mm"' if path.stem in width else ""
            out.append(f'<figure><img src="{path.as_uri()}" alt="{html.escape(m[1])}"{style}><figcaption>{inline(cap)}</figcaption></figure>')
            i += 3
        elif l.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].startswith("|"):
                rows.append([inline(c.strip()) for c in lines[i].strip().strip("|").split("|")])
                i += 1
            assert len({len(r) for r in rows}) == 1, rows[0]
            short = [max(len(re.sub("<.*?>", "", r[k])) for r in rows) <= 13 for k in range(len(rows[0]))]    # 短い列は折り返さない
            mark = lambda c: re.sub("^([○△×])", lambda m: f'<span class="m {MARK[m[1]]}">{m[1]}</span>', c)
            tr = lambda r, t: "<tr>" + "".join(f"<{t}{' class=nw' if short[k] else ''}>{mark(c)}</{t}>" for k, c in enumerate(r)) + "</tr>"
            out.append("<table><thead>" + tr(rows[0], "th") + "</thead><tbody>" + "".join(tr(r, "td") for r in rows[2:]) + "</tbody></table>")
        elif m := re.match(r"(- |\d+\. )", l):
            tag, pat = ("ul", r"- ") if l[0] == "-" and l != "---" else ("ol", r"\d+\. ")
            items = []
            while i < len(lines) and re.match(pat, lines[i]):
                sub = []
                items.append((lines[i], sub))
                i += 1
                while i < len(lines) and lines[i].startswith("  - "):
                    sub.append(item(lines[i][4:]) + "</li>")
                    i += 1
            items = [item(re.sub(pat, "", l, count=1)) + (f"<ul>{''.join(sub)}</ul>" if sub else "") + "</li>" for l, sub in items]
            out.append(f"<{tag}>" + "".join(items) + f"</{tag}>")
        else:
            if l.strip() and l != "---":
                cls = ' class="lead"' if re.fullmatch(r"\*\*[^*]+\*\*", l) else ""
                out.append(f"<p{cls}>{inline(l)}</p>")
            i += 1
    return "\n".join(out + ["</section>"] * opened)


def browser():
    for base in ("ProgramFiles(x86)", "ProgramFiles", "LOCALAPPDATA"):
        for rel in ("Microsoft/Edge/Application/msedge.exe", "Google/Chrome/Application/chrome.exe"):
            p = Path(os.environ.get(base, "")) / rel
            if p.exists():
                return str(p)
    return shutil.which("google-chrome") or shutil.which("chromium")


def make(src, out):
    md = src.read_text(encoding="utf-8")
    body = convert(memo(md), MEMO_WIDTH) if src.stem == MEMO else convert(md)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        page, pdf = Path(tmp) / "page.html", Path(tmp) / "out.pdf"
        page.write_text(f'<!doctype html><html lang="ja"><meta charset="utf-8"><title>{src.stem}</title><style>{CSS}</style>{body}</html>', encoding="utf-8")
        subprocess.run([browser(), "--headless", "--disable-gpu", f"--user-data-dir={tmp}/profile", "--no-pdf-header-footer",
                        f"--print-to-pdf={pdf}", page.as_uri()], check=True, capture_output=True, timeout=120)
        shutil.copyfile(pdf, out)
    print(out.name, out.stat().st_size // 1024, "KB")


if __name__ == "__main__":
    for src, out in DOCS:
        make(src, out)
