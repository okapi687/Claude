"""カニ時計の検証のまとめ（PowerPoint）：12/3〜12/7 にやったこと（計画 砂1〜砂20）。引数: 出力 pptx（省略すると ./old/2026-12-07_砂時計の検証.pptx）
見た目と部品は 研究/モデル検証/報告資料/make_slides_seminar.py と同じ（このフォルダの外は書き換えないので、部品はコピーした）。
- 図：../fig/*.png（各計画のスクリプトで作ったもの）、../paper/論文1の図/（論文1 の図16・18・19）、./img/（../fig から切り出したもの。下の make_crops で作る）
- 中身の数値は ../検証/ のメモ（00〜05）と ../計画.md から
使い方（研究/カニ時計/報告資料/ で）：python-pptx と Pillow の入った Python で  python make_slides.py
"""
import os, sys
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.oxml.ns import qn
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)                       # 研究/カニ時計/
IMG = os.path.join(HERE, "img")
FIG = os.path.join(ROOT, "fig")
PFIG = os.path.join(ROOT, "paper", "論文1の図")
FONT = "Meiryo UI"
FOOT = ["カニ時計（論文1 の Hourglass Condition）の検証　2026/12/7"]

NAVY = RGBColor(0x1F, 0x2A, 0x44)
INK = RGBColor(0x26, 0x26, 0x26)
SUB = RGBColor(0x55, 0x55, 0x55)
LINE = RGBColor(0xD0, 0xD0, 0xD0)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
PAPER = RGBColor(0x4A, 0x4A, 0x4A)
BLUE = RGBColor(0x1B, 0x58, 0x7C)
ORANGE = RGBColor(0xB8, 0x5A, 0x08)
TINT = {PAPER: RGBColor(0xF2, 0xF2, 0xF2), BLUE: RGBColor(0xE8, 0xF0, 0xF6), ORANGE: RGBColor(0xFA, 0xEE, 0xE2),
        NAVY: RGBColor(0xEC, 0xEE, 0xF3)}
OK, MID, NG = RGBColor(0x2E, 0x7D, 0x32), RGBColor(0xB2, 0x6B, 0x00), RGBColor(0xB4, 0x23, 0x18)
TINT.update({OK: RGBColor(0xE8, 0xF3, 0xE9), MID: RGBColor(0xFB, 0xF1, 0xE0), NG: RGBColor(0xF8, 0xE6, 0xE4)})
MARK = {"○": OK, "△": MID, "×": NG}

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
BLANK = prs.slide_layouts[6]
W = 13.333


# ---------------------------------------------------------------- 図の切り出し
def make_crops():
    os.makedirs(IMG, exist_ok=True)
    f = lambda n: os.path.join(FIG, n)
    a = Image.open(f("plan12_group_size.png")).convert("RGB").crop((0, 840, 400, 1100))
    b = Image.open(f("plan20_nearest_size.png")).convert("RGB").crop((0, 800, 600, 1000))
    b = b.resize((int(b.width * a.height / b.height), a.height))
    c = Image.new("RGB", (a.width + b.width + 20, a.height), "white"); c.paste(a, (0, 0)); c.paste(b, (a.width + 20, 0))
    c.save(os.path.join(IMG, "p12_p20_fft.png"))
    Image.open(f("plan17_irregular.png")).convert("RGB").crop((0, 30, 1000, 400)).save(os.path.join(IMG, "p17_random.png"))
    a = Image.open(f("plan13_rotation.png")).convert("RGB")
    r, n = a.crop((0, 30, 1100, 178)), a.crop((0, 543, 1100, 830))
    c = Image.new("RGB", (1100, r.height + n.height), "white"); c.paste(r, (0, 0)); c.paste(n, (0, r.height))
    c.save(os.path.join(IMG, "p13_rn.png"))


# ---------------------------------------------------------------- 部品（make_slides_seminar.py と同じ）
def font(r, size, color=INK, bold=False):
    r.font.size = Pt(size); r.font.bold = bold; r.font.color.rgb = color; r.font.name = FONT
    rPr = r._r.get_or_add_rPr()
    for tag in ("a:ea", "a:cs"):
        e = rPr.find(qn(tag))
        if e is None:
            e = rPr.makeelement(qn(tag), {}); rPr.append(e)
        e.set("typeface", FONT)


def text(s, x, y, w, h, paras, size=16, color=INK, bold=False, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, space=6):
    tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame; tf.word_wrap = True; tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = Inches(0.04); tf.margin_top = tf.margin_bottom = Inches(0.02)
    for i, item in enumerate(paras):
        txt, opt = (item, {}) if not isinstance(item, tuple) else item
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align; p.space_after = Pt(space)
        runs = txt if isinstance(txt, list) else [(txt, opt.get("color", color))]
        if opt.get("bullet"):
            runs = [("・", opt.get("color", color))] + runs
        for t, c in runs:
            r = p.add_run(); r.text = t; font(r, opt.get("size", size), c, opt.get("bold", bold))
    return tb


def rect(s, x, y, w, h, fill, radius=None, line=None):
    shp = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE if radius else MSO_SHAPE.RECTANGLE,
                             Inches(x), Inches(y), Inches(w), Inches(h))
    if radius: shp.adjustments[0] = radius
    shp.fill.solid(); shp.fill.fore_color.rgb = fill
    if line is None: shp.line.fill.background()
    else: shp.line.color.rgb = line; shp.line.width = Pt(1)
    shp.shadow.inherit = False
    return shp


def label(s, x, y, w, t, fill, size=15, h=0.42):
    b = rect(s, x, y, w, h, fill, radius=0.18)
    tf = b.text_frame; tf.margin_left = tf.margin_right = Inches(0.05); tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
    r = p.add_run(); r.text = t; font(r, size, WHITE, True)


def pic(s, path, x, y, w, h, frame=True):
    if frame:
        rect(s, x, y, w, h, WHITE, line=LINE)
        x, y, w, h = x + 0.06, y + 0.06, w - 0.12, h - 0.12
    iw, ih = Image.open(path).size
    sc = min(w / iw, h / ih); pw, ph = iw * sc, ih * sc
    s.shapes.add_picture(path, Inches(x + (w - pw) / 2), Inches(y + (h - ph) / 2), Inches(pw), Inches(ph))


PAGE = [0]


def slide(title, sub=None, section=None):
    s = prs.slides.add_slide(BLANK)
    PAGE[0] += 1
    rect(s, 0, 0, W, 0.12, NAVY)
    rect(s, 0.5, 0.42, 0.09, 0.55, NAVY)
    text(s, 0.72, 0.33, 10.2, 0.75, [title], size=27, color=NAVY, bold=True, anchor=MSO_ANCHOR.MIDDLE)
    if section:
        text(s, 10.3, 0.4, 2.55, 0.4, [section], size=13, color=SUB, align=PP_ALIGN.RIGHT)
    if sub:
        text(s, 0.72, 1.05, 12.1, 0.45, [sub], size=16, color=SUB)
    s.shapes.add_connector(1, Inches(0.5), Inches(7.08), Inches(W - 0.5), Inches(7.08)).line.color.rgb = LINE
    text(s, 0.5, 7.1, 8, 0.32, [FOOT[0]], size=11, color=SUB)
    text(s, W - 1.5, 7.1, 1.0, 0.32, [str(PAGE[0])], size=11, color=SUB, align=PP_ALIGN.RIGHT)
    return s


def notes(s, t):
    s.notes_slide.notes_text_frame.text = t


def takeaway(s, t, y=6.45):
    b = rect(s, 0.5, y, W - 1.0, 0.52, NAVY, radius=0.15)
    tf = b.text_frame; tf.margin_left = Inches(0.2); tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    r = tf.paragraphs[0].add_run(); r.text = t; font(r, 17, WHITE, True)


def section(title, sub):
    s = prs.slides.add_slide(BLANK); PAGE[0] += 1
    rect(s, 0, 0, W, 7.5, NAVY)
    text(s, 1.0, 2.7, 11, 1.0, [title], size=42, color=WHITE, bold=True)
    text(s, 1.0, 3.75, 11, 0.6, [sub], size=20, color=RGBColor(0xC9, 0xD3, 0xE6))
    return s


def table(s, rows, widths, top=1.6, row_h=0.5, size=14, color_of=None, first_bold=True, left=0.5):
    t = s.shapes.add_table(len(rows), len(widths), Inches(left), Inches(top), Inches(sum(widths)), Inches(row_h * len(rows))).table
    for j, cw in enumerate(widths):
        t.columns[j].width = Inches(cw)
    for i, row in enumerate(rows):
        t.rows[i].height = Inches(row_h)
        for j, v in enumerate(row):
            c = t.cell(i, j); c.text = ""; c.vertical_anchor = MSO_ANCHOR.MIDDLE
            c.margin_left = c.margin_right = Inches(0.08)
            c.fill.solid(); c.fill.fore_color.rgb = NAVY if i == 0 else (WHITE if i % 2 else TINT[PAPER])
            r = c.text_frame.paragraphs[0].add_run(); r.text = v
            col = WHITE if i == 0 else ((color_of(i, j, v) if color_of else None) or INK)
            font(r, size, col, i == 0 or (first_bold and j == 0))
    return t


def box(s, x, y, w, h, col, head, body, size=15, head_size=17):
    rect(s, x, y, w, h, TINT[col], radius=0.04)
    rect(s, x, y, 0.1, h, col)
    paras = [(head, {"size": head_size, "bold": True, "color": col})] + [(b, {"size": size, "bullet": True}) for b in body]
    text(s, x + 0.25, y + 0.12, w - 0.4, h - 0.2, paras, space=5)


def mark_color(i, j, v):
    for m, c in MARK.items():
        if v.startswith(m):
            return c
    if v.startswith("論文") and j == 0:
        return ORANGE
    return None


def fig(n):
    return os.path.join(FIG, n)


def pfig(n):
    return os.path.join(PFIG, n)


def img(n):
    return os.path.join(IMG, n)


# ================================================================ スライド
def build():
    # 1 表紙
    s = prs.slides.add_slide(BLANK); PAGE[0] += 1
    rect(s, 0, 0, W, 7.5, NAVY)
    rect(s, 0.9, 2.2, 0.12, 2.0, ORANGE)
    text(s, 1.25, 2.0, 11.5, 1.4, ["カニ時計（Hourglass Condition）の", "検証のまとめ"], size=40, color=WHITE, bold=True, space=2)
    text(s, 1.25, 3.65, 11.5, 0.6, ["論文1 の式(10a)(10b)・図16〜19 を相互予期モデルに入れて、論文1・論文3（カニ時計）と比べた（計画 砂1〜砂20）"],
         size=19, color=RGBColor(0xC9, 0xD3, 0xE6))
    text(s, 1.25, 5.4, 11, 1.0, ["2026/12/3〜12/7"], size=16, color=RGBColor(0xC9, 0xD3, 0xE6))
    notes(s, "論文1 のカニ時計の条件をモデルに入れて、論文の図や論文3 の実験と比べた検証のまとめです。12/3 から 12/7 までに、砂1 から砂20 までの計画として進めました。")

    # 2 結論
    s = slide("今日の話と結論")
    box(s, 0.5, 1.3, 6.1, 4.95, NAVY, "やったこと", [
        "論文のカニ時計の性質をまとめ、モデルに壁と式(10a)(10b) を入れた",
        "もとにするモデルを2つ作って比べた（論文2版・論文1版）",
        "論文1 図19 を取り出して、往復の周期・留まる時間で比べた",
        "値（R_M・P・α）、b と b+π の選び方（4通り）を変えた",
        "回る向きと、群れの大きさ（N=1〜40）による違いを測った",
        "先生に確認したいことを 6つにまとめた"], size=18, head_size=20)
    box(s, 6.85, 1.3, 6.0, 4.95, ORANGE, "結論", [
        "論文1版・θ で速度一致・文面どおり（毎ステップ引く）で、往復の周期は図19 に近い（266、論文 278）",
        "ただし、往復が不規則・端に集まりすぎ・壁沿いに回らない",
        "回り方は「今の向きに近いほうを選ぶ」読み方でだけ出るが、往復が速すぎる（55）",
        "群れが大きいほど規則正しい（論文3）は、どの読み方でも出ない",
        "式(10a) の読み方など、論文に書いていないことを先生に確認したい"], size=17, head_size=20)
    takeaway(s, "周期は合わせられたが、往復の形と回り方は、論文に書いていない読み方しだい")
    notes(s, "結論から話します。周期だけなら文面どおりの読み方で論文に近い値が出ました。しかし往復の形や回り方まで合う読み方はなく、論文に書いていない部分を先生に確認したいと考えています。")

    # 3 論文のカニ時計
    s = slide("論文に書いてあるカニ時計", "論文3（カニ時計）の実験と、論文1 の (d) Hourglass Condition", "砂1")
    pic(s, pfig("fig16.png"), 0.5, 1.6, 4.3, 2.75)
    text(s, 0.5, 4.38, 4.3, 0.4, ["論文1 図16：実験（壁沿いに端へ集まり、反対へ移る）"], size=12, color=SUB)
    pic(s, pfig("fig19.png"), 4.95, 1.6, 4.1, 2.75)
    text(s, 4.95, 4.38, 4.1, 0.4, ["論文1 図19：モデル（左・中央・右の個体数、N=40）"], size=12, color=SUB)
    box(s, 9.25, 1.6, 3.6, 4.65, BLUE, "性質（目標）", [
        "群れのまま端から端へ往復",
        "端で塊になって留まり（凝集相）、一気に移る（移動相）",
        "図19：周期 約 278 ステップ",
        "壁沿いに回り、長い時間で向きが入れ替わる",
        "N≥8 で規則正しくなる（論文3）"], size=14)
    rect(s, 0.5, 4.85, 8.55, 1.4, TINT[NAVY], radius=0.05)
    text(s, 0.7, 4.95, 8.2, 1.25, [
        ("モデル（式(10a)(10b)）", {"size": 16, "bold": True, "color": NAVY}),
        "壁の近く（N_W）の個体は、一番近い壁の接線の向き b を求め（10b）、θ = Rd{b, b+π}（10a）にしてから速度一致",
        ("書いていないこと：容器の大きさ、N_W、P・α・R_M、Rd をいつ引くか", {"size": 14, "color": NG})], size=14, space=3)
    notes(s, "論文3 の実験では、カニが壁沿いに片方の端へ集まり、しばらくして反対へ移ることをくり返します。論文1 はこれをモデルで出していて、壁の近くの個体の向きを壁の接線にしてから速度一致をかけます。ただ容器の大きさやパラメータ、ランダムをいつ引くかは書いていません。")

    # 4 実装と計画の流れ
    s = slide("実装と、計画の流れ", None, "砂2〜砂9")
    rows = [["時期", "計画", "やったこと", "分かったこと"],
            ["12/3", "砂2〜砂5", "論文2版（ベストの設定）に壁と式(10a)(10b) を入れた", "群れが割れて、端で1つの塊にならない"],
            ["12/5", "砂6", "近くの個体の向きで b・b+π を選ぶ（neighbor）", "群れのまま往復するが、正確すぎる（三角波）"],
            ["12/6", "砂7・砂8", "論文1 の図18・19 を取り出し、容器を 30×15・N=40 に", "論文2版ではどの条件でも合わない"],
            ["12/6", "砂9", "論文1版（速度一致あり）を作って比べた", "移動で速度一致すると壁の処理が消える。θ なら効く"],
            ["12/7", "砂10〜砂20", "論文1版・θ で、値・選び方・回り方・N を調べた", "次のスライドから"]]
    table(s, rows, [1.0, 1.4, 5.3, 4.6], top=1.35, row_h=0.62, size=14)
    box(s, 0.5, 5.25, 12.3, 1.05, BLUE, "モデルの作り", [
        "壁のサイトには入れない。θw は壁の接線の向き（容器の中心線から壁へ向かう向きに垂直）。順番は 移動 → 式(10a)(10b) → 速度一致（文面どおり）。2版とも元のモデルと同じ軌跡になることを確かめた"], size=14, head_size=15)
    takeaway(s, "論文1版・速度一致は θ の平均、を基本にして詰めた")
    notes(s, "最初は論文2 のベストの設定をもとにしましたが、群れが割れてうまくいきませんでした。論文1 の図を取り出して容器を合わせ、論文1 の速度一致ありの版を作ったところ、θ を平均する速度一致なら壁の処理が効くことが分かり、ここを基本にしました。")

    # 5 測り方
    s = slide("測り方：往復の回数で周期を数える", "FFT の周期は、不規則な往復だと当てにならない", "砂7・砂10")
    pic(s, pfig("fig19.png"), 0.5, 1.6, 5.4, 3.6)
    box(s, 6.15, 1.6, 6.7, 3.6, NAVY, "図19 から読んだ値（5000 ステップ）", [
        "「片方の端に半分以上」が左右で入れ替わった回数 36 回 → 往復の周期 2×5000/36 ≒ 278",
        "端に続けていた時間：平均 55・中央値 59・変動係数 0.61",
        "片方の端に 3/4 以上いる時間 0.14、区画の平均 0.34 / 0.26 / 0.41",
        "図は 1 画素 ≒ 7.4 ステップなので、モデルも 7 ステップごとに平均して数える",
        "FFT の一番強い周期（約 230）は、長い滞在に引っぱられてずれる"], size=14)
    rect(s, 0.5, 5.4, 12.35, 0.85, TINT[ORANGE], radius=0.05)
    text(s, 0.7, 5.48, 12.0, 0.7, ["この物差しで、論文2版・論文1版のこれまでの結果も数え直した（砂15）：今の基本の設定が一番近いまま"], size=15, anchor=MSO_ANCHOR.MIDDLE)
    takeaway(s, "周期・留まる時間・端への集まり方の3つで比べる")
    notes(s, "最初は FFT の一番強い周期で比べていましたが、往復が不規則だと長い滞在に引っぱられて当てになりませんでした。そこで、端の間を移った回数から周期を数え、端に続けた時間とそのばらつきも一緒に比べることにしました。")

    # 6 値を変える
    s = slide("値を変える（R_M・P・α）", "論文1版・θ で速度一致・文面どおり（random）、容器 30×15・N=40、5 シード × 10000 ステップ", "砂10・砂16")
    rows = [["設定", "往復の周期", "端に続けた時間 平均 / 中央値 / 変動係数", "端に 3/4 以上", "中央の区画"],
            ["論文1 図19", "278", "55 / 59 / 0.61", "0.14", "0.26"],
            ["R_M=3・α=0.4（既定）", "414", "112 / 66 / 1.13", "0.63", "0.11"],
            ["R_M=2（図15 の値）", "290", "57 / 32 / 1.12", "0.30", "0.16"],
            ["R_M=2・α=0.5（今の基本）", "266", "54 / 32 / 1.06", "0.28", "0.16"],
            ["R_M=2・P=30・α=0.5", "203", "47 / 29 / 1.02", "0.30", "0.17"]]
    table(s, rows, [3.3, 1.6, 3.9, 1.7, 1.8], top=1.6, row_h=0.55, size=15, color_of=mark_color)
    box(s, 0.5, 5.0, 12.3, 1.3, BLUE, "分かったこと", [
        "R_M を小さく（図15 の 2）すると周期が論文に近づく。α=0.5 で一番近い（差はシードのばらつきと同じくらい）",
        "どの値でも、往復が不規則（中央値 29〜32、論文 59）で端に集まりすぎ（中央 0.16、論文 0.26）が残る"], size=14, head_size=15)
    takeaway(s, "周期は値で合わせられるが、不規則さと端への集まりすぎは値では直らない")
    notes(s, "R_M、R_W、P、α を論文に出てくる値で1つずつ変えました。R_M を 2 にすると周期が論文に近づき、α=0.5 と組み合わせたものを基本の設定にしました。ただ往復が不規則で端に集まりすぎる点は、どの値でも残りました。")

    # 7 不規則さの理由
    s = slide("往復が不規則な理由", "ステップを「長く留まる」「すぐ移る」「移動中」に分けて比べた", "砂17")
    pic(s, img("p17_random.png"), 0.5, 1.6, 7.3, 2.9)
    text(s, 0.5, 4.52, 7.3, 0.4, ["上：区画の個体数（青＝左・桃＝中央・緑＝右）、下：回る向きの混ざり方（seed 0）"], size=12, color=SUB)
    rows = [["区分", "ステップの割合", "最大の塊"],
            ["長く留まる（100 以上）", "0.28", "0.75"],
            ["すぐ移る（30 未満）", "0.17", "0.54"],
            ["移動中", "0.22", "0.50"]]
    table(s, rows, [2.6, 1.3, 1.0], top=1.6, row_h=0.55, size=14, left=7.95)
    box(s, 7.95, 3.95, 4.9, 2.3, BLUE, "分かったこと", [
        "1つの塊で端に詰まる時期と、2つくらいに分かれて行き来する時期が入れ替わる",
        "詰まる時期にほぼ全員が片方の端にいるので、端に集まりすぎる"], size=14, head_size=15)
    rect(s, 0.5, 5.0, 7.3, 1.25, TINT[ORANGE], radius=0.05)
    text(s, 0.7, 5.08, 7.0, 1.1, [
        "式(10a) を壁に近づいたときに1回だけ引く（once）と、詰まる時期は 28% → 7% に減り規則的になる。ただし周期が 147 と速くなりすぎ、R_M・α で遅くしようとすると端で動けなくなる（砂18）"], size=14)
    takeaway(s, "不規則さは「塊で詰まる」と「分かれて行き来する」の入れ替わり")
    notes(s, "なぜ不規則なのかを調べると、群れが1つの塊になって端で詰まっている時期と、2つくらいに分かれて行き来する時期が入れ替わっていました。ランダムを引く回数を減らすと詰まりにくくなりますが、今度は往復が速くなりすぎました。")

    # 8 b と b+π の選び方
    s = slide("b と b+π の選び方を変える", "式(10a) の Rd{b, b+π}：いつ引くか、今の向きを考えるかは書いていない", "砂11・砂17・砂18")
    pic(s, fig("plan11_weighted.png"), 0.5, 1.6, 5.45, 3.15)
    text(s, 0.5, 4.77, 5.45, 0.4, ["上から random・weighted・nearest（seed 0）"], size=12, color=SUB)
    rows = [["選び方", "周期", "端に 3/4 以上", "回るか"],
            ["論文1 図19", "278", "0.14", "回る"],
            ["random（毎ステップ 1/2）", "266", "0.28", "×"],
            ["once（近づいたとき1回）", "147", "0.24", "×"],
            ["weighted（近いほうが出やすい）", "196", "0.90", "△ 千ステップで入れ替わる"],
            ["nearest（近いほうを必ず）", "55", "0.66", "○ 入れ替わりはまれ"]]
    table(s, rows, [2.65, 0.7, 1.1, 2.4], top=1.6, row_h=0.52, size=13, color_of=mark_color, left=6.1)
    box(s, 0.5, 5.25, 12.3, 1.05, BLUE, "分かったこと", [
        "今の向きを保つ側に寄せるほど群れがまとまって回るが、端に留まりすぎる（weighted）か、往復が速すぎる（nearest）。weighted は塊のまま一斉に移り、論文3 の見た目に一番近い"], size=14, head_size=15)
    takeaway(s, "図19 の周期と回り方の両方に合う選び方はない")
    notes(s, "式(10a) の、b と b+π のどちらにするかの決め方を4通り試しました。文面どおり毎ステップランダムに選ぶと周期は合いますが回りません。今の向きに近いほうを選ぶと回りますが、往復が5倍くらい速くなります。")

    # 9 回る向き
    s = slide("壁沿いに回るか、回る向きが入れ替わるか", "中央の区画で x 方向に動いた個体の、回る向きの平均 R（+1・−1 なら全員同じ向き）", "砂13")
    pic(s, img("p13_rn.png"), 0.5, 1.6, 7.6, 4.0)
    text(s, 0.5, 5.62, 7.6, 0.4, ["上：random、中・下：nearest（100 ステップごと、20000 ステップ）"], size=12, color=SUB)
    rows = [["選び方", "続けて同じ向き", "入れ替わり"],
            ["random", "0.49", "ただの揺れ"],
            ["once", "0.47", "ただの揺れ"],
            ["nearest", "1.00", "20000 ステップで 0〜1 回"]]
    table(s, rows, [1.1, 1.45, 2.2], top=1.6, row_h=0.55, size=14, left=8.1)
    box(s, 8.1, 3.95, 4.75, 2.3, BLUE, "分かったこと", [
        "random・once では回らない（でたらめと同じ 0.5）",
        "nearest は壁沿いに回り続け、1万ステップ以上に1回くらい向きが入れ替わる（図18 の説明と合う）"], size=14, head_size=15)
    takeaway(s, "「回って、長い時間で入れ替わる」は nearest だけで出る")
    notes(s, "論文1 には、壁沿いに回り、長い時間で回る向きが入れ替わると書いてあります。これが出たのは、今の向きに近いほうを選ぶ nearest だけでした。文面どおりの random では、壁の近くの個体の向きが毎ステップ半々に入れ替わるので、群れが回る向きを持てません。")

    # 10 群れの大きさ
    s = slide("群れの大きさ（N）による違い", "論文3 と同じ測り方：集団の位置（中央値）を 7 秒ごとに 512 回、FFT の上位 10 個の周期", "砂12・砂19・砂20")
    pic(s, img("p12_p20_fft.png"), 0.5, 1.6, 8.0, 2.6)
    text(s, 0.5, 4.22, 8.0, 0.4, ["左：random（23 ステップ＝7 秒、破線＝100 秒）　右：nearest（1 ステップごと）。赤＝1 位"], size=12, color=SUB)
    rows = [["", "N=1・2・4", "N=8・16・40"],
            ["論文3", "ばらばら", "規則的（100 秒以内）"],
            ["random", "ばらばら", "ばらばら（N=40 は長い）"],
            ["nearest", "規則的（1匹でも）", "規則的"]]
    table(s, rows, [1.2, 1.6, 1.55], top=1.6, row_h=0.55, size=13, left=8.6)
    box(s, 0.5, 4.75, 12.3, 1.55, BLUE, "分かったこと", [
        "壁沿いの処理がないと1匹は壁で止まる。往復を作っているのは壁沿いの処理なので、1匹でも群れでも同じような動きになる",
        "random の1匹は壁沿いのランダムウォークに近く、論文3 の小さい群れとは矛盾しない。合わないのは大きい群れが規則的にならないこと"], size=14, head_size=15)
    takeaway(s, "random でも nearest でも「N が大きいほど規則的」は出ない")
    notes(s, "論文3 では、1匹から4匹は周期がばらばらで、8匹以上になると規則的になります。モデルでは random はどの N でも不規則、nearest は1匹でも規則的で、N による違いは出ませんでした。往復を作っているのが群れではなく壁沿いの処理だからです。")

    # 11 まとめ（目標ごと）
    s = slide("まとめ：目標ごとの合い方", "今の基本の設定（論文1版・θ・random・R_M=2・P=10・α=0.5）と nearest")
    rows = [["目標（論文）", "random（文面どおり）", "nearest（近いほう）"],
            ["1. 群れのまま端から端へ往復", "△ 分かれて行き来する時期がある", "○ 群れのまま回る"],
            ["2. 端で留まり、一気に移る", "△ 塊で詰まる時期だけ", "△ まれに端で留まる（N=40）"],
            ["3. 図19 の周期（278）・ばらつき", "○ 周期 266　× 変動係数 1.06（0.61）", "× 周期 55"],
            ["4. 壁沿いに回り、向きが入れ替わる", "× 回らない", "○ 1万ステップ以上に1回"],
            ["5. N が大きいほど規則的（論文3）", "× どの N でも不規則", "× どの N でも規則的"]]
    table(s, rows, [4.3, 4.0, 4.0], top=1.6, row_h=0.62, size=15, color_of=mark_color)
    takeaway(s, "どちらか一方では全部はそろわない。式(10a) の読み方を先生に確認したい", y=5.85)
    notes(s, "目標ごとにまとめると、文面どおりの random は周期が合い、nearest は回り方が合います。どちらか一方で全部はそろいません。")

    # 12 先生に確認したいこと
    s = slide("先生に確認したいこと（質問 15〜20）", "研究/モデル検証/報告資料/2026-11-26_先生への質問.md に足した", "砂14")
    rows = [["#", "確認したいこと", "答えで変わること"],
            ["15", "式(10a) の Rd{b, b+π} は毎ステップ引くのか、今の向きを考えるのか", "基本にする選び方（random か nearest か）"],
            ["16", "カニ時計の速度一致は θ の平均か（移動の平均だと壁の処理が消える）", "本体と速度一致の読み方をそろえられるか"],
            ["17", "図18・19 の P・α・L・R_M・N_W と容器の大きさ", "比べ方の前提"],
            ["18", "論文3 の「N が大きいほど規則的」まで出すべきか", "目標 5 を続けるか"],
            ["19", "モデルの1ステップは実験の何秒か（今は 約 0.3 秒と仮定）", "論文3 と数値で比べられるか"],
            ["20", "図18 の \"dual neighborhood system\" は何と何の二重か", "N_W の決め方"]]
    table(s, rows, [0.6, 7.0, 4.7], top=1.6, row_h=0.62, size=14)
    takeaway(s, "答えが出るまでは、今の基本の設定（random）のまま進める", y=6.2)
    notes(s, "論文に書いていなくて試すだけでは決められないことを6つにまとめ、先生への質問のファイルに足しました。特に15番の式(10a) の読み方で、基本にする設定が変わります。")

    # 13 今後
    s = slide("今後")
    box(s, 0.5, 1.4, 6.1, 4.6, NAVY, "先生の答えを待って", [
        "Rd の読み方が「近いほう」なら、nearest で周期を合わせ直す（P・α・R_M を論文に出てくる値で）",
        "速度一致の読み方が本体で決まったら、カニ時計のもとにするモデルを作り直す",
        "図18・19 のパラメータが分かったら、その値で比べ直す"], size=18, head_size=20)
    box(s, 6.85, 1.4, 6.0, 4.6, ORANGE, "残っている違い", [
        "端に続けた時間の中央値が短い（32、論文 59）",
        "中央の区画が少ない（0.16、論文 0.26）",
        "論文1 の考察「混んだ前の個体が横に動けるので、遅れてくる個体を待てる」を、どの処理が表すか",
        "体長の大きい個体の実装（本体の計画のあと）"], size=18, head_size=20)
    takeaway(s, "記録：研究/カニ時計/計画.md（砂1〜砂20）・検証/00〜05・開発メモ.md（hourglass ブランチ）")
    notes(s, "今後は先生の答えを待って設定を決め、残っている違いを詰めます。記録はカニ時計フォルダの計画と検証のメモにあります。")


if __name__ == "__main__":
    make_crops()
    build()
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "old", "2026-12-07_砂時計の検証.pptx")
    prs.save(out)
    print(f"{PAGE[0]} 枚：{out}")
