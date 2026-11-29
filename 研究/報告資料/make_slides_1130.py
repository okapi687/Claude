"""11/30 の先生への報告資料（PowerPoint）：α を1倍（文面どおり）と2倍に読んだときの比較。引数: 出力 pptx
- base_theme.pptx と部品（3列のスライド、表、まとめの帯）は make_slides_1123.py と同じ
- 図は ./img/s1130_*.png（make_figs_1130.py で作る）
- 論文2 の値：../検証/論文2/α2倍_全図の再現.md の 8節。論文1 の値：../検証/論文1/05_α1倍と2倍.md（計画X）
"""
import os, sys, copy
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.oxml.ns import qn
from lxml import etree

HERE = os.path.dirname(os.path.abspath(__file__))
IMG = os.path.join(HERE, "img")

INK = RGBColor(0x32, 0x32, 0x32)
SUB = RGBColor(0x4A, 0x4A, 0x4A)
MUTED = RGBColor(0x6B, 0x6B, 0x6B)
TAN = RGBColor(0xE3, 0xDE, 0xD1)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
RED = RGBColor(0x9F, 0x29, 0x36)
BLUE = RGBColor(0x1B, 0x58, 0x7C)     # α 1倍（図の色と同じ）
ORANGE = RGBColor(0xB8, 0x5A, 0x08)   # α 2倍（図の色と同じ）
LABEL = {"問題": RED, "やったこと": BLUE, "結果": ORANGE}

prs = Presentation(os.path.join(HERE, "base_theme.pptx"))
L_TITLE, L_CONTENT, L_SECTION = prs.slide_layouts[0], prs.slide_layouts[1], prs.slide_layouts[2]


# ---------------------------------------------------------------- 共通の部品（make_slides_1123.py と同じ）
def slide_number(slide):
    for ph in slide.slide_layout.placeholders:
        if ph.placeholder_format.type == 13:  # SLIDE_NUMBER
            sp = copy.deepcopy(ph._element)
            slide.shapes._spTree.append(sp)
            txBody = sp.find(qn("p:txBody"))
            for p in txBody.findall(qn("a:p")):
                txBody.remove(p)
            p = etree.SubElement(txBody, qn("a:p"))
            fld = etree.SubElement(p, qn("a:fld"), id="{B6F15528-21DE-4FAA-801E-634DDDAF4B2B}", type="slidenum")
            etree.SubElement(fld, qn("a:rPr"), lang="ja-JP")
            t = etree.SubElement(fld, qn("a:t")); t.text = "‹#›"
            return


def notes(slide, text):
    slide.notes_slide.notes_text_frame.text = text


def set_bullet(p):
    pPr = p._p.get_or_add_pPr()
    pPr.set("marL", str(Emu(Inches(0.18)))); pPr.set("indent", str(-Emu(Inches(0.18))))
    for tag in ("a:buNone", "a:buChar", "a:buAutoNum"):
        for e in pPr.findall(qn(tag)):
            pPr.remove(e)
    bu = etree.SubElement(pPr, qn("a:buChar")); bu.set("char", "・")


def text_box(slide, x, y, w, h, paras, size=14, color=INK, bold=False, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP,
             space=4, bullet=False):
    """paras は文字列か、(文字列, {size, color, bold, bullet}) のリスト"""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = Inches(0.05)
    tf.margin_top = tf.margin_bottom = Inches(0.03)
    for i, item in enumerate(paras):
        txt, opt = (item, {}) if isinstance(item, str) else item
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.space_after = Pt(space)
        if opt.get("bullet", bullet):
            set_bullet(p)
        r = p.add_run(); r.text = txt
        r.font.size = Pt(opt.get("size", size)); r.font.bold = opt.get("bold", bold)
        r.font.color.rgb = opt.get("color", color)
    return tb


def box(slide, x, y, w, h, fill, radius=0.06, line=None):
    shp = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    shp.adjustments[0] = radius
    shp.fill.solid(); shp.fill.fore_color.rgb = fill
    if line is None:
        shp.line.fill.background()
    else:
        shp.line.color.rgb = line
    shp.shadow.inherit = False
    return shp


def no_caps(shape, size=None):
    """テーマのタイトルは全部大文字（α が A になる）なので、大文字にしない"""
    for p in shape.text_frame.paragraphs:
        for r in p.runs:
            r.font._rPr.set("cap", "none")
            if size:
                r.font.size = Pt(size)


def content_slide(title, title_size=24):
    s = prs.slides.add_slide(L_CONTENT)
    for ph in list(s.placeholders):
        if ph.placeholder_format.idx == 1:
            ph._element.getparent().remove(ph._element)
    t = s.shapes.title
    t.left, t.top, t.width, t.height = Inches(0.6), Inches(0.28), Inches(8.8), Inches(0.75)
    t.text = title
    no_caps(t, title_size)
    t.text_frame.vertical_anchor = MSO_ANCHOR.MIDDLE
    slide_number(s)
    return s


def picture(slide, path, x, y, w, h):
    """箱 (x, y, w, h) に、縦横比を保って中央に入れる"""
    from PIL import Image
    iw, ih = Image.open(path).size
    sc = min(w / iw, h / ih)
    pw, ph = iw * sc, ih * sc
    return slide.shapes.add_picture(path, Inches(x + (w - pw) / 2), Inches(y + (h - ph) / 2), Inches(pw), Inches(ph))


def img(name):
    return os.path.join(IMG, f"s1130_{name}.png")


def table(slide, x, y, w, rows, col_w=None, size=13, header_fill=INK, colors=None, row_h=0.34):
    """rows の1行目が見出し。colors は {(行, 列): 色} で、そのセルを太字・色つきにする"""
    nr, nc = len(rows), len(rows[0])
    gt = slide.shapes.add_table(nr, nc, Inches(x), Inches(y), Inches(w), Inches(row_h * nr)).table
    if col_w:
        for j, cw in enumerate(col_w):
            gt.columns[j].width = Inches(cw)
    for i in range(nr):
        gt.rows[i].height = Inches(row_h)
    for i, row in enumerate(rows):
        for j, val in enumerate(row):
            c = gt.cell(i, j); c.text = ""
            c.margin_left = c.margin_right = Inches(0.06); c.margin_top = c.margin_bottom = Inches(0.02)
            c.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = c.text_frame.paragraphs[0]
            r = p.add_run(); r.text = val; r.font.size = Pt(size)
            if i == 0:
                c.fill.solid(); c.fill.fore_color.rgb = header_fill
                r.font.color.rgb = WHITE; r.font.bold = True
            else:
                c.fill.solid(); c.fill.fore_color.rgb = WHITE if i % 2 else TAN
                r.font.color.rgb = INK
                if colors and (i, j) in colors:
                    r.font.bold = True; r.font.color.rgb = colors[(i, j)]
    return gt


def takeaway(slide, text, y=4.62):
    b = box(slide, 0.6, y, 8.8, 0.46, INK, radius=0.12)
    tf = b.text_frame; tf.margin_left = Inches(0.15); tf.word_wrap = True
    p = tf.paragraphs[0]
    r = p.add_run(); r.text = text; r.font.size = Pt(15); r.font.bold = True; r.font.color.rgb = WHITE


def section(title, sub):
    s = prs.slides.add_slide(L_SECTION)
    s.shapes.title.text = title
    no_caps(s.shapes.title, 44)
    for ph in s.placeholders:
        if ph.placeholder_format.idx == 1:
            ph.text = sub
    return s


def chip(slide, x, y, w, text, fill, size=13):
    c = box(slide, x, y, w, 0.34, fill, radius=0.3)
    tf = c.text_frame; tf.margin_left = tf.margin_right = Inches(0.08)
    p = tf.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
    r = p.add_run(); r.text = text; r.font.size = Pt(size); r.font.bold = True; r.font.color.rgb = WHITE
    return c


def side_notes(slide, x, y, w, h, head, paras, head_color=INK, size=13):
    """図の横の説明。見出し＋箇条書き"""
    box(slide, x, y, w, h, TAN, radius=0.04)
    text_box(slide, x + 0.12, y + 0.08, w - 0.24, 0.4, [head], size=15, bold=True, color=head_color)
    text_box(slide, x + 0.12, y + 0.5, w - 0.24, h - 0.58, paras, size=size, bullet=True, space=6)


B1, B2 = {"color": BLUE, "bold": True}, {"color": ORANGE, "bold": True}

# ================================================================ 1 表紙
s = prs.slides.add_slide(L_TITLE)
s.shapes.title.text = "α の読み方（1倍・2倍）で\n論文の図はどう変わるか"
no_caps(s.shapes.title, 36)
for ph in s.placeholders:
    if ph.placeholder_format.idx == 1:
        ph.text = "進捗報告（2026/11/30）\n電気通信大学 情報理工学域 一類 経営社会情報学プログラム　片岡 直己"
        for p in ph.text_frame.paragraphs:
            for r in p.runs:
                r.font.size = Pt(14)
notes(s, "今回は、可能的遷移の角度の範囲 α を、式どおり（1倍）に読んだときと2倍に読んだときで、論文の図がどう変わるかを報告します。論文2 と論文1 の両方で、同じ条件で α の範囲だけを変えて比べました。")

# ================================================================ 2 今日の要点
s = content_slide("今日の報告の要点")
cards = [("比べたこと", INK, ["α の範囲だけを変えて、ほかは同じ設定で論文の図を作り直した",
                            "1倍：ξ∈[−απ, απ]（式(1) どおり）", "2倍：ξ∈[−2απ, 2απ]"]),
         ("論文2（速度一致なし）", ORANGE, ["群れ全体の振る舞いは 2倍 で合う（図3 の順番、図3a、図S3）",
                                     "1体ずつの細かい値は 1倍 の方が合う（青のルールの割合、旋回の力）",
                                     "→ 2倍を採用（11/24 にご了承済み）"]),
         ("論文1（速度一致あり）", BLUE, ["1倍 の方が合う（図11 の整列度）",
                                     "2倍だと α=0.3 から整列度が低すぎる",
                                     "論文1 は α=0.7・0.9 を使うので、2倍だと扇が一周を超える",
                                     "→ 1倍のまま"])]
for i, (h, col, body) in enumerate(cards):
    x = 0.6 + i * 2.97
    box(s, x, 1.2, 2.8, 3.85, TAN, radius=0.04)
    box(s, x, 1.2, 2.8, 0.5, col, radius=0.12)
    text_box(s, x + 0.1, 1.24, 2.6, 0.42, [h], size=15, bold=True, color=WHITE, anchor=MSO_ANCHOR.MIDDLE)
    text_box(s, x + 0.12, 1.85, 2.56, 3.1, body, size=14, bullet=True, space=9)
notes(s, "結論を先に言うと、論文2 は2倍、論文1 は1倍で読むのが一番合います。論文2 で2倍が合うのは群れ全体の振る舞いで、1体ずつの細かい値は1倍の方が合うという食い違いが残っています。論文1 は今の一番よい版で比べ直すと、2倍では整列度が全体に低くなりすぎました。")

# ================================================================ 3 α の読み方
s = content_slide("α の読み方：可能的遷移の扇の広さ")
picture(s, img("fan"), 0.6, 1.08, 8.8, 2.95)
text_box(s, 0.6, 4.05, 8.8, 0.55, [
    ("式(1)・付録の式(3) は ξ∈[−απ, απ]（1倍）。本文 p.4「α が大きいと、ほぼ全方向の近傍と相互作用する」は、"
     "α=0.5 で ±180° になる 2倍 の方が合う。", {"size": 13})], space=2)
takeaway(s, "⇒ 同じ α でも、2倍に読むと扇の広さ（向きのばらつき）が2倍になる", y=4.68)
notes(s, "各個体は、基本ベクトルの向きのまわりに P 本の可能的遷移を出します。その角度の範囲が α です。式どおりだと α=0.5 で前方の半円ですが、2倍に読むと α=0.5 で全方向になります。論文1 は α=0.7・0.9 も使うので、2倍だと一周を超えてしまいます（右の図）。")

# ================================================================ 4 比べ方
s = content_slide("比べ方：α の範囲以外はすべて同じにした")
table(s, 0.6, 1.25, 8.8, [
    ["", "論文2（Murakami 2017）", "論文1（Gunji ほか）"],
    ["共通の設定", "round・ω 式どおり（ω=5）・1個体1票", "round・移動で速度一致・人気度は遷移の本数"],
    ["個体数・空間", "N=100、50×50、L=6", "N=100、50×50、L=4"],
    ["比べた図", "図3a・3b,c・S2・S3・S4、2体（図4・S2b）", "図8（格子）・図11（整列度・密度）"],
    ["シード", "図3b,c・S3：10本、図3a：5本、2体・3体：5本", "図11：5本、図8：1本"],
    ["集計", "t=1000〜1500 の平均（図S3 は t=1500）", "t=300〜900 の平均"],
], col_w=[1.6, 3.6, 3.6], size=13, row_h=0.42)
text_box(s, 0.6, 3.95, 8.8, 0.6, ["エラーバーはすべて 95% 信頼区間。論文の値は、論文の図を目で読んだもの。",
                                  "倍率は、論文に根拠のある 1倍と 2倍だけを考え、間の倍率（1.5倍など）は試していない。"],
         size=13, color=SUB, bullet=True, space=4)
notes(s, "論文2 は 11/24 に決めたベストの設定、論文1 は今の一番よい版を使い、どちらも α の範囲だけを変えています。論文1 の比較は、前回（11/23）は古い版で行っていたので、今の版で作り直しました。")

# ================================================================ 論文2
section("論文2", "速度一致なし（Murakami et al. 2017, Sci. Rep. 7:46447）")

# 結果の一覧
s = content_slide("論文2　結果の一覧：どちらの読み方が合うか")
G, O, K = BLUE, ORANGE, MUTED
table(s, 0.6, 1.15, 8.8, [
    ["図", "見るもの", "α 1倍", "α 2倍", "論文", "合うのは"],
    ["図3b", "赤（P=40, α=0.2）の整列度", "0.24", "0.81", "0.93", "2倍"],
    ["図3b", "緑（P=40, α=0.5）の整列度", "0.78", "0.13", "0.35", "2倍（大小の順）"],
    ["図3a", "P×α の格子の並び", "ずれる", "同じ", "—", "2倍"],
    ["図S3", "ω=2〜8 の整列度", "0.15〜0.74", "0.66〜0.83", "0.55〜0.95", "2倍"],
    ["図3c", "赤・青の密度", "4.02・0.63", "4.50・0.54", "4.0・0.65", "1倍"],
    ["図S2", "青の相互予期 / 自由移動（%）", "64 / 31", "72 / 24", "63 / 32", "1倍"],
    ["図4b", "2体の旋回の力の大きさ", "1.37", "0.62", "約 2", "1倍"],
    ["図S2b", "2体の整列度・ルールの割合", "0.92", "0.93", "約 0.9", "同じ"],
], col_w=[0.75, 3.05, 1.2, 1.2, 1.2, 1.4], size=12, row_h=0.36,
    colors={**{(i, 5): O for i in (1, 2, 3, 4)}, **{(i, 5): G for i in (5, 6, 7)}, (8, 5): K})
takeaway(s, "⇒ 群れ全体の振る舞いは 2倍、1体ずつの細かい値は 1倍 が合う", y=4.6)
notes(s, "上の4行が2倍で合うもの、下の3行が1倍で合うものです。2体の整列度やルールの割合のように、α の読み方で変わらないものもあります。次のスライドから、図で順に見ていきます。")

# 図3a
s = content_slide("図3a：P と α の格子の整列度")
picture(s, img("p2_fig3a_heat"), 0.6, 1.05, 6.3, 3.5)
side_notes(s, 7.05, 1.1, 2.35, 3.4, "見方", [
    "枠の色は図3b,c の 青・赤・緑 の条件",
    ("1倍：そろう所が α=0.3〜0.5 にずれ、赤（α=0.2）はそろわない", {"bullet": True, "color": BLUE}),
    ("2倍：α=0.2 でそろい、α が大きいほどそろわない。論文の図3a と同じ並び", {"bullet": True, "color": ORANGE})], size=12)
takeaway(s, "⇒ 論文の「赤はそろい、緑はそろわない」は 2倍 でしか出ない", y=4.6)
notes(s, "論文の図3a は、P が大きく α が小さいと一方向に進む群れ、α が大きいと丸い塊になります。1倍だと、そろう所が α の大きい側にずれて、論文と逆の並びになります。")

# 赤と緑の様子
s = content_slide("図3a：赤と緑の群れの様子（t=1500、3ステップの軌跡）")
picture(s, img("p2_snap"), 0.6, 1.05, 3.85, 3.5)
side_notes(s, 4.65, 1.1, 4.75, 3.4, "論文の説明との比較", [
    "論文：赤は一方向に進む群れ、緑は向きのそろわない丸い塊",
    ("1倍：赤は小さな群れが別々の向きに進む（0.26）。緑は1つの群れが一方向に進む（0.78）", {"bullet": True, "color": BLUE}),
    ("2倍：赤は1つの群れで一方向（0.78）。緑は丸い塊（0.13）", {"bullet": True, "color": ORANGE}),
    "2倍は見た目も論文の説明どおり。ただし緑の整列度は論文（0.35）より低い"], size=13)
takeaway(s, "⇒ 1倍では赤と緑の見た目が入れ替わる", y=4.6)
notes(s, "左の4枚は図3a の格子から、赤と緑の位置だけを抜き出したものです。黒い四角が個体、灰色の線が直前3ステップの軌跡です。")

# 図3b,c
s = content_slide("図3b,c：整列度と密度（t=1000〜1500、10シード）")
picture(s, img("p2_fig3bc"), 0.6, 1.05, 8.8, 3.3)
text_box(s, 0.6, 4.25, 8.8, 0.36, [("整列度は 2倍 が合う（赤 0.81・緑 0.13）。密度は赤・青が 1倍、緑が 2倍 の方が近い。", {"size": 13})])
takeaway(s, "⇒ 2倍で残るずれ：緑の整列度（0.13、論文 0.35）、赤の密度（4.5、論文 4.0）", y=4.68)
notes(s, "赤がそろう時刻は、2倍ではシードごとに 167〜1280 ステップ（中央値 約400）で、論文の約600 がその範囲に入ります。1倍では赤がほとんどそろわないので比べられません。")

# 図S3
s = content_slide("図S3：ω（前の向きを残す重み）を変えたとき")
picture(s, img("p2_figS3"), 0.6, 1.05, 5.6, 3.5)
side_notes(s, 6.35, 1.1, 3.05, 3.4, "分かったこと", [
    ("2倍：ω=1〜8 で高く、論文に近い", {"bullet": True, "color": ORANGE}),
    ("1倍：ω≥4 でそろわなくなる（赤の条件そのものがそろわないため）", {"bullet": True, "color": BLUE}),
    "ω=0 で論文（0.10）より高いのと、ω=9・10 で下がりすぎるのは、どちらの読み方でも同じ",
    "ω=0 は ω の掛け方（式(13) と説明文が逆）の問題"], size=12)
takeaway(s, "⇒ ω=2〜8 は 2倍 で合う。ω=0・9・10 は α では直らない", y=4.6)
notes(s, "図S3 は赤の条件（P=40, α=0.2）で ω を変えたものです。論文の値は1本のシミュレーションの t=1500 の値です。")

# 図S2 青
s = content_slide("図S2：青（P=10, α=0.1）のルールの割合")
picture(s, img("p2_figS2_blue"), 0.6, 1.1, 5.4, 2.1)
text_box(s, 0.6, 3.2, 5.4, 0.3, [("追従は 1倍 5.0%、2倍 4.4%、論文 5%", {"size": 11, "color": MUTED})])
side_notes(s, 6.2, 1.1, 3.2, 3.4, "分かったこと", [
    ("1倍は論文とぴったり合う（63.6 / 5.0 / 31.4%）", {"bullet": True, "color": BLUE}),
    ("2倍は相互予期が多すぎる（72%）", {"bullet": True, "color": ORANGE}),
    "相互予期の割合は、扇の広さで決まる（扇が広いほど、ほかの個体と遷移先が重なりやすい）",
    "赤・緑はどちらも 96〜99% で、論文（98〜99%）とほぼ同じ"], size=12)
text_box(s, 0.6, 3.6, 5.4, 0.9, ["青は群れにならない条件なので、1体ずつの遷移の選ばれ方がそのまま出る",
                                 "ここは 1倍 の方が論文に合う"], size=13, bullet=True, space=4)
takeaway(s, "⇒ 1体ずつの選ばれ方は、扇の狭い 1倍 で合う", y=4.6)
notes(s, "相互予期・追従・自由移動の割合は、t=1000〜1500 の 10シードの平均です。")

# 2体
s = content_slide("2体のシミュレーション（図S2b・図4b、P=40, α=0.2）")
picture(s, img("p2_pair"), 0.6, 1.05, 8.8, 3.25)
text_box(s, 0.6, 4.2, 8.8, 0.4, [("整列度とルールの割合はどちらも論文と合う。旋回の力は 1倍 の方が論文（色の幅 ±2）に近い。", {"size": 13})])
takeaway(s, "⇒ 2倍だと、相手の方へ曲がる力が論文の 1/3 くらいに弱くなる", y=4.68)
notes(s, "旋回の力の地図の形（相手が右にいれば右へ曲がる）は、どちらの読み方でも論文と同じです。違うのは大きさだけです。扇が広いと、1ステップで曲がる向きのばらつきが大きくなり、相手との位置関係による平均の力が小さく見えます。")

# 論文2 まとめ
s = content_slide("論文2 のまとめ")
for i, (head, col, body) in enumerate([
        ("2倍で合う（群れ全体）", ORANGE, ["図3 の順番：赤はそろい、緑・青はそろわない", "図3a の格子の並びと見た目",
                                          "赤がそろう時刻（論文 約600 が範囲に入る）", "図S3 の ω=1〜8"]),
        ("1倍で合う（1体ずつ）", BLUE, ["図S2：青のルールの割合（ぴったり）", "図3c：赤・青の密度",
                                        "図4b：2体の旋回の力の大きさ"]),
        ("α によらないもの", MUTED, ["2体の整列度・ルールの割合", "図S3 の ω=0・9・10",
                                  "図S4 の旋回の残差が出る場所"])]):
    x = 0.6 + i * 2.97
    box(s, x, 1.2, 2.8, 3.3, TAN, radius=0.04)
    text_box(s, x + 0.12, 1.28, 2.56, 0.5, [head], size=14, bold=True, color=col)
    text_box(s, x + 0.12, 1.85, 2.56, 2.6, body, size=13, bullet=True, space=7)
takeaway(s, "⇒ 2倍を採用。1倍で合う値のずれは、α 以外の所（遷移の選び方）に理由を探した", y=4.62)
notes(s, "11/24 に、2倍に読んで論文に合うならそれで進めてよい、とお返事をいただいたので、論文2 は2倍を採用しています。2倍で残るずれは、θ の揺らぎの入れ方ではなく、どの遷移が選ばれるかから来ていると考え、本文 図2 の流れ図どおりの更新順（サイト中心のループ）も試しました（質問 1）。")

# ================================================================ 論文1
section("論文1", "速度一致あり（Gunji et al., Robust swarm of soldier crabs）")

s = content_slide("論文1：α=0.7・0.9 を使うので、2倍だと扇が一周を超える")
three_steps_data = [
    ("論文1 に出てくる α", INK, ["図8：0.3 / 0.5 / 0.7 / 0.9", "図10：0.7", "図11：0.3〜0.6",
                              "p.15：「α>0.5 でアメーバのような動き」"]),
    ("2倍に読むと", ORANGE, ["α=0.5 で扇が一周（±180°）", "α=0.7・0.9 は一周を超え、後ろ向きの候補が重なって出やすくなる",
                           "0.7 と 0.9 を別の条件として並べている論文の書き方と合いにくい"]),
    ("1倍に読むと", BLUE, ["α>0.5 は「扇が ±90° を超え、後ろ向きの候補が入り始める」所",
                         "p.15 の「α>0.5 で動きが変わる」が自然に説明できる"])]
for i, (h, col, body) in enumerate(three_steps_data):
    x = 0.6 + i * 2.97
    box(s, x, 1.2, 2.8, 3.3, TAN, radius=0.04)
    box(s, x, 1.2, 2.8, 0.46, col, radius=0.12)
    text_box(s, x + 0.1, 1.22, 2.6, 0.42, [h], size=14, bold=True, color=WHITE, anchor=MSO_ANCHOR.MIDDLE)
    text_box(s, x + 0.12, 1.8, 2.56, 2.65, body, size=13, bullet=True, space=7)
takeaway(s, "⇒ 論文1 は 1倍 で読む方が筋が通る（論文2 は α≤0.5 なので問題ない）", y=4.62)
notes(s, "論文2 は α=0.5 までしか使っていないので、2倍に読んでもちょうど一周までで収まります。論文1 は α=0.7・0.9 を使っているので、2倍だと扇が一周を超えるという不自然な形になります。")

# 図11
s = content_slide("図11：α を変えたときの整列度と密度（今の一番よい版）")
picture(s, img("p1_fig11"), 0.6, 1.05, 8.8, 3.25)
table(s, 0.6, 4.28, 5.6, [["α", "0.3", "0.4", "0.5", "0.6"],
                          ["論文", "0.53", "0.30", "0.13", "0.10"],
                          ["1倍 P=10", "0.44", "0.31", "0.23", "0.14"],
                          ["2倍 P=10", "0.14", "0.07", "0.06", "0.05"]],
      col_w=[1.2, 1.1, 1.1, 1.1, 1.1], size=10, row_h=0.22, colors={(2, 2): BLUE, (3, 1): ORANGE})
text_box(s, 6.35, 4.28, 3.05, 0.9, [("2倍は α=0.3 から 0.14〜0.24 で、論文の 0.53 に届かない。密度はどちらも論文（0.8〜0.9）より低い", {"size": 11})])
notes(s, "左が整列度、右が密度です。実線が P=10、破線が P=30 です。1倍は α=0.4 で論文と合い、P=30 で少し高めになります（P が大きいと整列度が上がる問題）。2倍は扇が広すぎて、α=0.3 からほとんどそろいません。前回（11/23）の古い版（基本ベクトルで速度一致）では、2倍で α が大きい側が合っていましたが、今の版（移動で速度一致）では全体に低すぎます。")

# 図8
s = content_slide("図8：P と α の格子（t=591〜600 の軌跡）")
picture(s, img("p1_fig8"), 0.6, 1.05, 8.8, 3.45)
takeaway(s, "⇒ 2倍は P≥10 で丸い塊（論文の α=0.7・0.9 に近い）。ただし α=0.3 でも塊になる", y=4.6)
notes(s, "論文の図8 は、α=0.3 で一方向に進む群れ、α=0.7・0.9 の P=10・20 で丸い塊になります。2倍は α が大きい側の見た目が近い一方、α=0.3 でも群れが一方向に進みません。1倍は α=0.3 で一方向に進む群れが出て、α=0.9 の P=20 でも丸い塊になりますが、P=10 では塊になりきりません。")

# 論文1 まとめ
s = content_slide("論文1 のまとめ")
for i, (head, col, body) in enumerate([
        ("1倍（今の一番よい版）", BLUE, ["図11 の整列度：α=0.4 は合う（0.31、論文 0.30）",
                                     "α=0.3 は少し低く（0.44）、α=0.5・0.6 は高い（0.23・0.14）",
                                     "P が大きいほど整列度が上がる問題が残る"]),
        ("2倍", ORANGE, ["図11 の整列度：α=0.3 から 0.14 で、全体に低すぎる",
                       "図8 の α が大きい側の見た目（丸い塊）は近い",
                       "α=0.7・0.9 で扇が一周を超える"])]):
    x = 0.6 + i * 4.5
    box(s, x, 1.2, 4.3, 3.3, TAN, radius=0.04)
    text_box(s, x + 0.15, 1.28, 4.0, 0.45, [head], size=16, bold=True, color=col)
    text_box(s, x + 0.15, 1.85, 4.0, 2.6, body, size=15, bullet=True, space=10)
takeaway(s, "⇒ 論文1 は 1倍のまま。残るずれは、速度一致で何を平均するか（質問 3）の問題", y=4.62)
notes(s, "論文1 で残っている α=0.5・0.6 の整列度の高さは、α の倍率では直りません。速度一致（式(8)）で何を平均しているか、論文のコードに θ を揺らす処理があったか、を確認したいと考えています。")

# ================================================================ 両方
section("両方の論文について", "α の読み方が論文ごとに違ってよいか")

s = content_slide("2つの論文で、実際の扇の広さは同じ範囲になる")
table(s, 0.6, 1.25, 8.8, [
    ["", "使う α", "読み方", "扇の半分の角度", "大きい α のときの群れ"],
    ["論文2", "0.1〜0.5", "2倍", "±36°〜±180°", "密でそろわない塊（緑）"],
    ["論文1", "0.3〜0.9", "1倍", "±54°〜±162°", "密でそろわない塊（図8・図11）"],
], col_w=[1.1, 1.3, 1.1, 2.2, 3.1], size=14, row_h=0.45, colors={(1, 2): ORANGE, (2, 2): BLUE})
text_box(s, 0.6, 2.75, 8.8, 1.7, [
    "それぞれ一番合う読み方にすると、扇の広さはどちらも「前方の狭い扇 〜 ほぼ全方向」の同じ範囲になる",
    "論文2 は α=0.5 で「ほぼ全方向」（本文 p.4）、論文1 は α>0.5 で「アメーバのような動き」（p.15）",
    "α の定義（扇の全体の幅か、半分の幅か）が、2つの論文で違うと考えると説明がつく"], size=14, bullet=True, space=8)
takeaway(s, "⇒ 論文2 は 2倍、論文1 は 1倍 で進めてよいか、確認したい", y=4.62)
notes(s, "論文2 の α を扇の全体の幅、論文1 の α を半分の幅と考えると、2つの読み方の違いが説明できます。")

# 確認したいこと
s = content_slide("先生に確認したいこと")
qs = [("論文ごとの α の読み方", "論文2 は 2倍、論文1 は 1倍 で進めてよいでしょうか"),
      ("論文2 で 2倍 のときのずれ", "青のルールの割合（72%、論文 63%）、旋回の力（0.62、論文 約2）、緑の整列度（0.13、論文 0.35）は、2倍の代わりに受け入れてよいでしょうか"),
      ("論文1 の速度一致", "式(8) で、近傍の θ を平均するか実際の移動を平均するか。論文のコードに θ を揺らす処理があったか"),
      ("「再現できた」の基準", "論文の図は1本のシミュレーションの値。シードの範囲に入るかで判断してよいか")]
for k, (h, b) in enumerate(qs):
    y = 1.2 + k * 0.88
    c = box(s, 0.6, y + 0.08, 0.55, 0.55, ORANGE, radius=0.5)
    p = c.text_frame.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
    r = p.add_run(); r.text = str(k + 1); r.font.size = Pt(18); r.font.bold = True; r.font.color.rgb = WHITE
    text_box(s, 1.3, y, 2.5, 0.72, [h], size=14, bold=True, anchor=MSO_ANCHOR.MIDDLE)
    text_box(s, 3.85, y, 5.55, 0.72, [b], size=12, anchor=MSO_ANCHOR.MIDDLE)
notes(s, "チャットでお送りした質問（2026-11-26_先生への質問.md）の 1・3・8・9 にあたります。")

# 今後
s = content_slide("今後の方針")
for k, (h, b) in enumerate([
        ("論文2 の最終版", "α 2倍で、流れ図どおりの更新順を採用するかを決めて最終版にする"),
        ("論文1 の最終版", "α 1倍のまま、速度一致で何を平均するかの答えを待って決める"),
        ("時計と体長の大きい個体", "モデルが決まってから、時計（砂時計、論文1 の式(10a)(10b)）と体長の大きい個体の実装に進む")]):
    y = 1.25 + k * 1.15
    c = box(s, 0.6, y, 0.6, 0.6, ORANGE, radius=0.5)
    p = c.text_frame.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
    r = p.add_run(); r.text = str(k + 1); r.font.size = Pt(20); r.font.bold = True; r.font.color.rgb = WHITE
    text_box(s, 1.4, y - 0.05, 8.0, 0.45, [h], size=18, bold=True)
    text_box(s, 1.4, y + 0.4, 8.0, 0.6, [b], size=14)
notes(s, "詳しい数値と図は、検証レポート（論文2/α2倍_全図の再現.md の 8節、論文1/05_α1倍と2倍.md）にまとめています。")

prs.save(sys.argv[1])
print("saved", sys.argv[1], "slides:", len(prs.slides))
