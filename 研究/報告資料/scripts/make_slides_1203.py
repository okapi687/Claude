"""12/3 の先生への報告資料（PowerPoint）：今のアルゴリズム（論文2 は α 2倍）の良し悪しと、これまでの変更のまとめ。引数: 出力 pptx
11/30 の版（make_slides_1130.py、α 1倍と 2倍の比較）をもとに、計画R〜Z の結果を足した。
- 足したスライド：これまでの変更の一覧、意味のある倍率の比較（計画Z）、流れ図どおりの更新順（計画R）、
  2倍のアルゴリズムの良し悪し、論文1 の密度の規格化（計画Y）とそのほかの検証（計画S〜W）
- 足した図：./img/s1203_*.png（make_figs_1203.py で作る）
- 論文の図：./img/paper_*.png（make_paper_figs_1130.py で ../paper の PDF から切り出す）
- 手元の図：./img/s1130_*.png（make_figs_1130.py で作る。論文の図と同じ形に描いたもの）
- 論文2 の値：../検証/論文2/α2倍_全図の再現.md の 8節。論文1 の値：../検証/論文1/05_α1倍と2倍.md（計画X）
"""
import os, sys
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.oxml.ns import qn
from PIL import Image

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # 報告資料/（12/10 にスクリプトを scripts/ へ移した）
IMG = os.path.join(HERE, "img")
FONT = "Meiryo UI"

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
MARK = {"○": OK, "△": MID, "×": NG}

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
BLANK = prs.slide_layouts[6]
W = 13.333


# ---------------------------------------------------------------- 部品
def font(r, size, color=INK, bold=False):
    r.font.size = Pt(size); r.font.bold = bold; r.font.color.rgb = color; r.font.name = FONT
    rPr = r._r.get_or_add_rPr()
    for tag in ("a:ea", "a:cs"):
        e = rPr.find(qn(tag))
        if e is None:
            e = rPr.makeelement(qn(tag), {}); rPr.append(e)
        e.set("typeface", FONT)


def text(s, x, y, w, h, paras, size=16, color=INK, bold=False, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, space=6):
    """paras：文字列か (文字列, {size, color, bold, bullet}) のリスト。1段落の中で色を変えるときは [(文字, 色), ...] を渡す"""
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


def pic(s, path, x, y, w, h):
    iw, ih = Image.open(path).size
    sc = min(w / iw, h / ih); pw, ph = iw * sc, ih * sc
    s.shapes.add_picture(path, Inches(x + (w - pw) / 2), Inches(y + (h - ph) / 2), Inches(pw), Inches(ph))


def img(name):
    return os.path.join(IMG, f"{name}.png")


PAGE = [0]


def slide(title, sub=None, section=None):
    s = prs.slides.add_slide(BLANK)
    PAGE[0] += 1
    rect(s, 0, 0, W, 0.12, NAVY)
    rect(s, 0.5, 0.42, 0.09, 0.55, NAVY)
    text(s, 0.72, 0.33, 11.0, 0.75, [title], size=28, color=NAVY, bold=True, anchor=MSO_ANCHOR.MIDDLE)
    if section:
        text(s, 10.3, 0.4, 2.55, 0.4, [section], size=13, color=SUB, align=PP_ALIGN.RIGHT)
    if sub:
        text(s, 0.72, 1.05, 12.1, 0.45, [sub], size=16, color=SUB)
    s.shapes.add_connector(1, Inches(0.5), Inches(7.08), Inches(W - 0.5), Inches(7.08)).line.color.rgb = LINE
    text(s, 0.5, 7.1, 8, 0.32, ["今のアルゴリズム（α 2倍）の良し悪し　2026/12/03"], size=11, color=SUB)
    text(s, W - 1.5, 7.1, 1.0, 0.32, [str(PAGE[0])], size=11, color=SUB, align=PP_ALIGN.RIGHT)
    return s


def notes(s, t):
    s.notes_slide.notes_text_frame.text = t


def judge(s, x, y, w, h, color, mark, body):
    """判定の箱：先頭に ○・△・× と短い説明"""
    rect(s, x, y, w, h, TINT[color], radius=0.06)
    paras = []
    for k, b in enumerate(body):
        m = mark if k == 0 else None
        runs = ([(m + " ", MARK[m])] if m else []) + [(b, INK)]
        paras.append((runs, {"size": 14, "bold": k == 0 and m is not None}))
    text(s, x + 0.12, y + 0.08, w - 0.24, h - 0.12, paras, space=3)


def takeaway(s, t, y=6.45):
    b = rect(s, 0.5, y, W - 1.0, 0.52, NAVY, radius=0.15)
    tf = b.text_frame; tf.margin_left = Inches(0.2); tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    r = tf.paragraphs[0].add_run(); r.text = t; font(r, 18, WHITE, True)


def compare(s, cols, top=1.6, img_h=3.15, judge_h=1.05, takeaway_text=None):
    """cols：[(見出し, 色, 画像, 判定の記号, [説明...], 幅の比)]"""
    gap = 0.25; total = W - 1.0 - gap * (len(cols) - 1)
    ws = [total * c[5] / sum(c[5] for c in cols) for c in cols]
    x = 0.5
    for (head, col, path, mark, body, _), w in zip(cols, ws):
        label(s, x, top, w, head, col)
        rect(s, x, top + 0.5, w, img_h, WHITE, line=LINE)
        pic(s, path, x + 0.06, top + 0.56, w - 0.12, img_h - 0.12)
        judge(s, x, top + 0.6 + img_h, w, judge_h, col, mark, body)
        x += w + gap
    if takeaway_text:
        takeaway(s, takeaway_text)


# ================================================================ 1 表紙
s = prs.slides.add_slide(BLANK); PAGE[0] += 1
rect(s, 0, 0, W, 7.5, NAVY)
rect(s, 0.9, 2.2, 0.12, 2.0, ORANGE)
text(s, 1.25, 2.0, 11, 1.4, ["今のアルゴリズム（α 2倍）の", "良し悪しと、これまでの変更"], size=40, color=WHITE, bold=True, space=2)
text(s, 1.25, 3.65, 11, 0.6, ["11/30 の α 1倍・2倍の比較に、その後の検証（計画R〜Z）を足してまとめ直した"], size=20, color=RGBColor(0xC9, 0xD3, 0xE6))
text(s, 1.25, 5.4, 11, 1.0, ["進捗報告　2026/12/03", "電気通信大学 情報理工学域 一類 経営社会情報学プログラム　片岡 直己"],
     size=16, color=RGBColor(0xC9, 0xD3, 0xE6), space=4)
notes(s, "11/30 の α 1倍・2倍の比較に、その後に試したこと（意味のある倍率、流れ図どおりの更新順、密度の規格化など）を足して、今のアルゴリズムの良し悪しをまとめ直しました。")

# ================================================================ 2 結論
s = slide("今日の結論")
cards = [("論文2（速度一致なし）", ORANGE, "2倍を採用",
          ["群れ全体の振る舞いは 2倍 で合う（図3a・図3b・図S3）",
           "意味のある倍率（1/π・1/2・π/2）でも、図3 の順番は 2倍 だけ",
           "1体ずつの細かい値は 1倍 の方が合う（青・旋回の力）"]),
         ("論文1（速度一致あり）", BLUE, "1倍のまま",
          ["倍率では図11 の急な下がり方は出ない",
           "α=0.9 まで使うので、2倍だと扇が一周を超える",
           "密度を本の割り方にしても全体は変わらない"]),
         ("先生に確認したいこと", NAVY, "読み方と残るずれ",
          ["論文2 は 2倍、論文1 は 1倍 でよいか",
           "流れ図どおりの更新順を採用してよいか",
           "2倍で残るずれを受け入れてよいか"])]
for i, (h, col, big, body) in enumerate(cards):
    x = 0.5 + i * 4.18
    rect(s, x, 1.45, 3.98, 5.3, TINT[col], radius=0.04)
    rect(s, x, 1.45, 3.98, 0.12, col)
    text(s, x + 0.25, 1.7, 3.5, 0.45, [h], size=17, color=col, bold=True)
    text(s, x + 0.25, 2.2, 3.5, 0.8, [big], size=26, color=INK, bold=True)
    text(s, x + 0.25, 3.05, 3.5, 3.6, [(b, {"bullet": True}) for b in body], size=17, space=12)
notes(s, "結論を先に言うと、論文2 は2倍、論文1 は1倍で読むのが一番合います。π が関わる倍率なども比べましたが、論文2 で図3 の順番が出るのは2倍だけでした。2倍は「論文2 で使う α の範囲 0〜0.5 がちょうど1周に収まる」読み方です。最後のスライドの質問 1〜4 に、この結論について確認したいことをまとめています。")

# ================================================================ 3 α の読み方
s = slide("α は「可能的遷移の扇の広さ」", "各個体は基本ベクトル θ のまわりの扇の中に P 本の遷移先の候補を出す。その扇の角度の範囲が α")
pic(s, img("s1130_fan"), 0.5, 1.6, 8.2, 4.6)
rect(s, 8.95, 1.7, 3.9, 4.45, TINT[NAVY], radius=0.04)
text(s, 9.15, 1.85, 3.5, 4.2, [
    ("1倍（式どおり）", {"bold": True, "color": BLUE, "size": 18}),
    ("式(1)・付録の式(3)：ξ∈[−απ, απ]", {"bullet": True}),
    ("α=0.5 で前方の半円（±90°）", {"bullet": True}),
    ("2倍", {"bold": True, "color": ORANGE, "size": 18}),
    ("ξ∈[−2απ, 2απ]", {"bullet": True}),
    ("本文 p.4「α が大きいと、ほぼ全方向の近傍と相互作用する」に合う（α=0.5 で全方向）", {"bullet": True}),
    ("α=0.7 以上では一周を超える", {"bullet": True})], size=15, space=8)
takeaway(s, "同じ α でも、2倍に読むと遷移の向きのばらつきが2倍になる")
notes(s, "1倍と2倍の違いは、可能的遷移の角度の範囲だけです。ほかの設定はすべて同じにして比べました。")

# ================================================================ 4 比べ方
s = slide("比べ方：α の範囲以外はすべて同じ", "論文の図と同じ条件・同じ形の図を、1倍と2倍で作って横に並べた")
rows = [["", "論文2（Murakami 2017）", "論文1（Gunji ほか）"],
        ["設定", "round・ω は式(13)どおり（ω=5）・1個体1票", "round・移動で速度一致・人気度は遷移の本数"],
        ["個体数・空間", "N=100、50×50、L=6", "N=100、50×50、L=4"],
        ["比べた図", "図3a・図3b,c・図S2・図S3・図4b", "図8・図11"],
        ["シード", "図3b,c・図S3：10本（図は seed 0）、図3a：5本", "図11：3〜5本、図8：1本"],
        ["倍率", "1倍と 2倍だけ（論文に根拠のある値。1.5倍などは試さない）", "同じ"]]
gt = s.shapes.add_table(len(rows), 3, Inches(0.5), Inches(1.75), Inches(W - 1.0), Inches(0.6 * len(rows))).table
for j, cw in enumerate((2.0, 5.2, 5.133)): gt.columns[j].width = Inches(cw)
for i, row in enumerate(rows):
    gt.rows[i].height = Inches(0.62)
    for j, v in enumerate(row):
        c = gt.cell(i, j); c.text = ""; c.vertical_anchor = MSO_ANCHOR.MIDDLE
        c.fill.solid(); c.fill.fore_color.rgb = NAVY if i == 0 else (WHITE if i % 2 else TINT[PAPER])
        r = c.text_frame.paragraphs[0].add_run(); r.text = v
        font(r, 16, WHITE if i == 0 else INK, i == 0 or j == 0)
notes(s, "論文2 は 11/24 に決めたベストの設定、論文1 は今の一番よい版です。どちらも α の範囲だけを変えています。")

# ================================================================ これまでの変更
s = slide("これまでの変更：今の論文2 のアルゴリズム", "文面から変えた所・選んだ所と、その根拠（論文の文面か図）")
rows = [["変更", "論文の根拠", "効果", "状態"],
        ["Int を round にする（文面は floor）", "floor だと移動が平均 (−0.5, −0.5) ずれる", "全部の条件でそろってしまうのが直る", "先生OK（11/24）"],
        ["α の範囲を 2倍（ξ∈[−2απ, 2απ]）", "本文 p.4「α が大きいとほぼ全方向」", "図3 の順番・図3a・図S3 が合う", "先生OK（11/24）"],
        ["ω は式(13)どおり（基本ベクトル側）", "付録 式(13)・本文 p.4", "2体・図S3 の ω≥8 が合う", "確認待ち"],
        ["人気度は1個体1票", "式(4) の数え方", "図S2・図S2b のルールの割合が合う", "採用"],
        ["全員の相互予期 → 追従 → 自由移動", "付録「After all wanderers have been updated」", "流れ図の順番と同じ", "採用"],
        ["相互予期をサイト中心にする", "本文 図2（流れ図）、p.4「人気度の分布が更新の順番を決める」", "緑 0.13 → 0.58、3体が論文に近づく", "候補"],
        ["θ の揺らぎの入れ方・遷移の選び方の読み方", "式(2)(13)、式(6)〜(11)", "どれも同時には直らない", "不採用"]]
gt = s.shapes.add_table(len(rows), 4, Inches(0.5), Inches(1.6), Inches(W - 1.0), Inches(0.6 * len(rows))).table
for j, cw in enumerate((3.4, 3.9, 3.0, 2.033)): gt.columns[j].width = Inches(cw)
for i, row in enumerate(rows):
    gt.rows[i].height = Inches(0.6)
    for j, v in enumerate(row):
        c = gt.cell(i, j); c.text = ""; c.vertical_anchor = MSO_ANCHOR.MIDDLE
        c.fill.solid(); c.fill.fore_color.rgb = NAVY if i == 0 else (WHITE if i % 2 else TINT[PAPER])
        r = c.text_frame.paragraphs[0].add_run(); r.text = v
        col = WHITE if i == 0 else ({"候補": ORANGE, "不採用": NG, "確認待ち": MID}.get(v, OK if j == 3 else INK))
        font(r, 14, col, i == 0 or j == 3)
notes(s, "論文2 のアルゴリズムは、文面どおりから4か所を選んだり変えたりしています。round と α 2倍は 11/24 に先生からよいとお返事をいただきました。流れ図どおりのサイト中心の相互予期は、まだ候補です。（質問 2）")


# ================================================================ 論文2
def section(title, sub):
    s = prs.slides.add_slide(BLANK); PAGE[0] += 1
    rect(s, 0, 0, W, 7.5, NAVY)
    text(s, 1.0, 2.7, 11, 1.0, [title], size=44, color=WHITE, bold=True)
    text(s, 1.0, 3.75, 11, 0.6, [sub], size=20, color=RGBColor(0xC9, 0xD3, 0xE6))
    return s


section("論文2", "速度一致なし（Murakami et al. 2017, Sci. Rep. 7:46447）")
SEC = "論文2"

s = slide("図3a：P と α を変えたときの群れの形", "枠の色　赤：P=40, α=0.2（そろう条件）　緑：P=40, α=0.5（そろわない条件）　青：P=10, α=0.1", SEC)
compare(s, [("論文 図3a", PAPER, img("paper_p2_fig3a"), None, ["赤：一方向に進む細長い群れ", "緑：向きのそろわない丸い塊"], 1),
            ("α 1倍", BLUE, img("s1130_p2_x1_fig3a"), "×", ["赤と緑が逆", "赤は小さな群れがばらばら、緑が一方向に進む"], 1),
            ("α 2倍", ORANGE, img("s1130_p2_x2_fig3a"), "○", ["論文と同じ並び", "赤は一方向の群れ、緑は丸い塊"], 1)],
        takeaway_text="図3a の並びは 2倍 でしか出ない")
notes(s, "手元の図は seed 0 の t=1500 の位置と、直前3ステップの軌跡です。1倍だと、そろう所が α の大きい側にずれて、論文と逆の並びになります。")

s = slide("図3b,c：整列度と密度の時間変化", "上：整列度（polarity）　下：近くの個体数（密度）　線の色は図3a の枠と同じ条件", SEC)
compare(s, [("論文 図3b,c", PAPER, img("paper_p2_fig3bc"), None, ["赤だけ t≈600 でそろう（0.93）", "緑 0.35・青 0.2"], 1),
            ("α 1倍", BLUE, img("s1130_p2_x1_fig3bc"), "×", ["順番が逆", "緑がそろい（0.78）赤はそろわない（0.24）"], 1),
            ("α 2倍", ORANGE, img("s1130_p2_x2_fig3bc"), "○", ["赤だけそろう（0.81）", "緑は低め（0.13）、赤の密度は高め（4.5）"], 1)],
        takeaway_text="整列度の順番は 2倍 で合う。緑の整列度と赤の密度は少しずれる")
notes(s, "数値は t=1000〜1500 の平均で、10シードの平均です。図は seed 0 の1本です。赤がそろう時刻は、2倍ではシードごとに 167〜1280 ステップ（中央値 約400）で、論文の約600 がその範囲に入ります。")

s = slide("図S2：ルールごとの個体数", "a1：相互予期で動いた個体の数　a3：自由移動で動いた個体の数　（青は群れにならないので、1体ずつの選ばれ方が出る）", SEC)
compare(s, [("論文 図S2", PAPER, img("paper_p2_figS2a"), None, ["青：相互予期 63、自由移動 32", "赤・緑：相互予期 98〜99"], 1.25),
            ("α 1倍", BLUE, img("s1130_p2_x1_figS2a"), "○", ["青：相互予期 64、自由移動 31", "論文とぴったり"], 0.9),
            ("α 2倍", ORANGE, img("s1130_p2_x2_figS2a"), "△", ["青：相互予期 72、自由移動 24", "相互予期が多すぎる"], 0.9)],
        takeaway_text="1体ずつの選ばれ方は、扇の狭い 1倍 で合う")
notes(s, "相互予期の割合は扇の広さで決まります。扇が広いほど、ほかの個体と遷移先が重なりやすく、相互予期が増えます。")

s = slide("図S3：ω（前の向きを残す重み）を変えたとき", "P=40, α=0.2（赤の条件）、t=1500 の整列度。手元の図の ★ は論文の値", SEC)
compare(s, [("論文 図S3（赤い線が整列度）", PAPER, img("paper_p2_figS3"), None, ["ω=2〜7 で高い（0.93〜0.95）", "ω=0・8・9 で低い"], 1),
            ("手元（青＝α 1倍、橙＝α 2倍）", NAVY, img("s1130_p2_figS3"), "○",
             ["2倍：ω=1〜8 で高く、論文に近い", "1倍：ω≥4 でそろわない", "ω=0 で高すぎるのはどちらも同じ（ω の掛け方の問題）"], 1.15)],
        img_h=2.95, judge_h=1.25, takeaway_text="ω=1〜8 は 2倍 で合う。ω=0 は α では直らない")
notes(s, "ω=0 で論文の整列度が低いのは、図S3 の説明文どおり ω を移動の向きの側に掛けると出ます。これは α ではなく ω の読み方の問題です。（質問 5）")

s = slide("図4b：2体のときの旋回の力", "横軸：相手の左右の距離（右が正）　縦軸：相手との向きの差　色：右へ曲がる力（赤）・左へ曲がる力（青）", SEC)
compare(s, [("論文 図4b", PAPER, img("paper_p2_fig4b"), None, ["相手が右にいれば右へ曲がる", "色の幅は ±2"], 0.8),
            ("手元（同じ色の幅 ±2 でそろえた）", NAVY, img("s1130_p2_fig4b_both"), "△",
             ["形はどちらも同じ（相手の方へ曲がる）", "力の大きさ：1倍 1.37、2倍 0.62（論文の約 1/3）"], 1.4)],
        img_h=2.95, judge_h=1.25, takeaway_text="曲がる力の大きさは 1倍 が合う。2倍だと弱すぎる")
notes(s, "N=2、P=40、α=0.2、30000 ステップ × 5シード。力は論文の Methods どおり、加速度＝速度の差、向き＝1つ前の速度で計算しています。")

# 論文2 まとめ
s = slide("論文2 のまとめ：どちらの読み方が合うか", None, SEC)
rows = [["図", "見るもの", "α 1倍", "α 2倍", "論文", "合うのは"],
        ["図3a", "群れの形の並び", "逆になる", "同じ", "—", "2倍"],
        ["図3b", "赤・緑の整列度", "0.24・0.78", "0.81・0.13", "0.93・0.35", "2倍"],
        ["図S3", "ω=2〜8 の整列度", "0.15〜0.74", "0.66〜0.83", "0.55〜0.95", "2倍"],
        ["図3c", "赤・青の密度", "4.02・0.63", "4.50・0.54", "4.0・0.65", "1倍"],
        ["図S2", "青の相互予期 / 自由移動（%）", "64 / 31", "72 / 24", "63 / 32", "1倍"],
        ["図4b", "2体の旋回の力の大きさ", "1.37", "0.62", "約 2", "1倍"],
        ["図S2b", "2体の整列度", "0.92", "0.93", "約 0.9", "同じ"]]
gt = s.shapes.add_table(len(rows), 6, Inches(0.5), Inches(1.35), Inches(W - 1.0), Inches(0.5 * len(rows))).table
for j, cw in enumerate((1.2, 3.9, 1.9, 1.9, 1.9, 1.533)): gt.columns[j].width = Inches(cw)
for i, row in enumerate(rows):
    gt.rows[i].height = Inches(0.52)
    for j, v in enumerate(row):
        c = gt.cell(i, j); c.text = ""; c.vertical_anchor = MSO_ANCHOR.MIDDLE
        c.fill.solid(); c.fill.fore_color.rgb = NAVY if i == 0 else (WHITE if i % 2 else TINT[PAPER])
        r = c.text_frame.paragraphs[0].add_run(); r.text = v
        col = WHITE if i == 0 else ({"2倍": ORANGE, "1倍": BLUE}.get(v, INK) if j == 5 else INK)
        font(r, 16, col, i == 0 or j == 5)
text(s, 0.5, 5.65, W - 1.0, 0.7, [([("群れ全体の振る舞い", INK), ("は 2倍、", ORANGE), ("1体ずつの細かい値", INK), ("は 1倍", BLUE),
                                     ("が合う。11/24 のお返事どおり 2倍を採用し、1倍で合う値のずれは α 以外の所（遷移の選び方）に理由を探した", INK)], {})],
     size=16)
takeaway(s, "論文2 は 2倍。残るずれ（青のルールの割合・旋回の力・緑の整列度）を受け入れてよいか確認したい")
notes(s, "2倍で残るずれは、θ の揺らぎの入れ方ではなく、どの遷移が選ばれるかから来ていると考え、本文 図2 の流れ図どおりの更新順も試しています（質問 2）。")

s = slide("なぜ 2倍か：意味のある倍率で比べた", "1/π＝π を掛け忘れ、1/2＝απ を扇の全体の幅と読む、π/2＝π が関わる値、2＝α を1周 2π に対する割合と読む", SEC)
rect(s, 0.5, 1.6, W - 1.0, 4.3, WHITE, line=LINE)
pic(s, img("s1203_alpha_scale"), 0.56, 1.66, W - 1.12, 4.18)
text(s, 0.5, 5.95, W - 1.0, 0.5, [([("図3 の順番（赤だけそろう）は ", INK), ("2倍 だけ。", ORANGE),
                                     ("π/2 は緑・青が近づくが赤 0.48。π は一周を超える", INK)], {})], size=15)
takeaway(s, "2倍＝論文2 で使う α の範囲（0〜0.5）がちょうど1周に収まる読み方（論文1 の 1倍と同じ考え方）")
notes(s, "計画Z。青・赤・緑 × 5シード、1500 ステップ。倍率を変えるのは扇の広さの目盛りを変えるだけなので、意味の言える値だけを比べました。論文1 は α=0.9 まで使うので、1倍で α=1 がちょうど1周になります。どちらの論文も、使う α の一番大きい値がほぼ1周に当たる読み方です。（質問 1）")

s = slide("流れ図どおりの更新順（候補）", "本文 図2：一番人気のサイトから順に埋める。入るのは向きが基本ベクトルに一番近い個体（p.4）", SEC)
rect(s, 0.5, 1.6, 7.0, 4.5, WHITE, line=LINE)
pic(s, img("s1203_flow"), 0.56, 1.66, 6.88, 4.38)
rect(s, 7.75, 1.6, 5.08, 4.5, TINT[ORANGE], radius=0.04)
text(s, 7.95, 1.72, 4.7, 4.3, [
    ("良くなる所", {"bold": True, "color": OK, "size": 17}),
    ("緑が初めて少しそろう（0.13 → 0.58、論文 0.35）", {"bullet": True}),
    ("赤は1つの群れの中が 0.93〜0.95（論文 0.93）", {"bullet": True}),
    ("3体の加速の残差が「両隣の間で強い」に近づく（0.70 / 0.15）", {"bullet": True}),
    ("悪くなる・変わらない所", {"bold": True, "color": NG, "size": 17}),
    ("逆向きの群れが合わさらないシードがあり、赤の平均は 0.68", {"bullet": True}),
    ("2体・旋回の力の幅・青のルールの割合は変わらない", {"bullet": True})], size=14, space=6)
takeaway(s, "文面に近く、緑と3体が論文に近づく。逆向きの群れが残るのが課題")
notes(s, "計画R。今のモデルは、ランダムな順に1体ずつ、自分の遷移先で一番人気のサイトへ動きます。流れ図どおりにすると、人気のサイトにまっすぐ進みたい個体が優先して入るので、θ がそろいやすくなります。同じ人気度のサイトは、付録の式(8) のあとの決まりどおり、向きが近い個体のいるサイトから埋めています。（質問 2）")

s = slide("今のアルゴリズム（α 2倍）の良し悪し", None, SEC)
for i, (h, col, body) in enumerate([
        ("良い所", OK, ["図3 の順番（赤だけそろう）が出る。出るのは 2倍だけ",
                       "図3a の群れの形の並びが論文と同じ",
                       "図S3 の ω=1〜8 が論文に近い",
                       "赤がそろう時刻（167〜1280）に論文の約600 が入る",
                       "「α の範囲がちょうど1周」と意味づけられる"]),
        ("悪い所（残るずれ）", NG, ["緑の整列度 0.13（論文 0.35）。流れ図どおりなら 0.58",
                                  "青の相互予期 72%（論文 63%）。1倍なら 64%",
                                  "2体の旋回の力が弱い（0.62、論文 約2）",
                                  "図S3 の ω=0・9・10 が合わない（ω の掛け方の問題）",
                                  "赤の密度が少し高い（4.5、論文 4.0）"])]):
    x = 0.5 + i * 6.25
    rect(s, x, 1.4, 6.08, 4.85, TINT[NAVY], radius=0.04)
    label(s, x, 1.4, 6.08, h, col, size=18, h=0.55)
    text(s, x + 0.3, 2.15, 5.5, 4.0, [(b, {"bullet": True}) for b in body], size=16, space=10)
takeaway(s, "群れ全体は 2倍、1体ずつの値は 1倍 が合う。残るずれは扇を広げたことの代わりと考えている")
notes(s, "良い所は群れ全体の振る舞い、悪い所は1体ずつの選ばれ方の細かい値に集まっています。扇を広げると、1体ずつは遷移先が重なりやすくなり（青の相互予期が増える）、2体では1ステップの曲がり方が小さくなります。これを受け入れてよいかが質問 2 です。")

# ================================================================ 論文1
section("論文1", "速度一致あり（Gunji et al., Robust swarm of soldier crabs）")
SEC = "論文1"

s = slide("論文1 は α=0.7・0.9 を使う → 2倍だと扇が一周を超える", None, SEC)
for i, (h, col, body) in enumerate([
        ("論文1 に出てくる α", PAPER, ["図8：0.3 / 0.5 / 0.7 / 0.9", "図10：0.7", "図11：0.3〜0.6", "p.15：「α>0.5 でアメーバのような動き」"]),
        ("2倍に読むと", ORANGE, ["α=0.5 で一周（±180°）", "α=0.7・0.9 は一周を超え、後ろ向きの候補が重なる", "0.7 と 0.9 を別の条件として並べる論文の書き方と合いにくい"]),
        ("1倍に読むと", BLUE, ["α>0.5 は「扇が ±90° を超え、後ろ向きの候補が入り始める」所", "p.15 の「α>0.5 で動きが変わる」が自然に説明できる"])]):
    x = 0.5 + i * 4.18
    rect(s, x, 1.45, 3.98, 4.75, TINT[col], radius=0.04)
    label(s, x, 1.45, 3.98, h, col, size=17, h=0.55)
    text(s, x + 0.25, 2.25, 3.5, 3.8, [(b, {"bullet": True}) for b in body], size=17, space=12)
takeaway(s, "文面からは、論文1 は 1倍 で読む方が筋が通る（論文2 は α≤0.5 なので問題ない）")
notes(s, "論文2 は α=0.5 までしか使わないので、2倍でもちょうど一周までで収まります。")

s = slide("図8：P と α を変えたときの群れの形", "行が α、列が P。t=591〜600 の軌跡（seed 0）", SEC)
compare(s, [("論文 図8", PAPER, img("paper_p1_fig8"), None, ["α=0.7・0.9 で P≥5 は丸い塊", "α=0.3 の P=10・20 も塊"], 1),
            ("α 1倍", BLUE, img("s1130_p1_x1_fig8"), "△", ["α=0.3 は一方向の群れ", "丸い塊は α=0.9・P=20 だけ"], 1),
            ("α 2倍", ORANGE, img("s1130_p1_x2_fig8"), "△", ["P≥10・α≥0.5 で丸い塊", "α=0.3 は群れにならない"], 1)],
        takeaway_text="α が大きい側の見た目は 2倍 が近い。α=0.3 はどちらも論文と違う")
notes(s, "P=1 は相互予期がないので、どちらの読み方でも全員がそろって直進します（論文と同じ）。")

s = slide("図11：内部の揺らぎを変えたときの整列度と密度", "横軸：内部の揺らぎ（P/30）　青：整列度　赤：密度（手元は区画 Ls=25 の値。論文は規格化されている）", SEC)
compare(s, [("論文 図11", PAPER, img("paper_p1_fig11"), None, ["P が大きい所で整列度は一定", "α=0.3 で 0.5、α=0.6 で 0.1"], 1),
            ("α 1倍", BLUE, img("s1130_p1_x1_fig11"), "△", ["α=0.3・0.4 は近い", "P が大きいほど整列度が上がる"], 1),
            ("α 2倍", ORANGE, img("s1130_p1_x2_fig11"), "△", ["α=0.5・0.6 は近い（0.05）", "α=0.3 でも 0.26 で低すぎる"], 1)],
        takeaway_text="1倍は α が小さい側、2倍は大きい側だけ合う（2倍の α=0.3 は 1倍の α=0.6 と同じ扇）")
notes(s, "2倍の α=0.3 は扇が ±108° で、1倍の α=0.6 と同じなので、同じシードではまったく同じ結果になります。つまり倍率を変えても、図11 の α=0.3 から 0.6 までの急な下がり方は出ません。密度はどちらも論文（0.8〜0.9）より低く、密度の割り方を本どおりにした結果は、論文1 の後半のスライドにあります（質問 4）。")

s = slide("論文1 のまとめ", None, SEC)
for i, (h, col, body) in enumerate([
        ("α 1倍（今の一番よい版）", BLUE, ["図11：α=0.3・0.4 は近い", "P が大きいほど整列度が上がり、α=0.5・0.6 が高すぎる", "図8：α=0.3 で一方向の群れ"]),
        ("α 2倍", ORANGE, ["図11：α=0.5・0.6 は近いが、α=0.3・0.4 が低すぎる", "図8：α が大きい側の丸い塊は近い", "α=0.7・0.9 で扇が一周を超える"])]):
    x = 0.5 + i * 6.25
    rect(s, x, 1.45, 6.08, 4.0, TINT[col], radius=0.04)
    label(s, x, 1.45, 6.08, h, col, size=18, h=0.55)
    text(s, x + 0.3, 2.25, 5.5, 3.1, [(b, {"bullet": True}) for b in body], size=18, space=14)
text(s, 0.5, 5.6, W - 1.0, 0.75, ["倍率を変えても、図11 の「α=0.3 で 0.5 → α=0.6 で 0.1」の急な下がり方は出ない。原因は α の読み方ではなく、速度一致（式(8)）で何を平均するか、の方にあると考えている"], size=16)
takeaway(s, "論文1 は 1倍のまま。残るずれは速度一致の問題として先生に確認したい")
notes(s, "速度一致で近傍の θ を平均すると、群れの θ がそろいきって整列度が扇の広さだけで決まります。実際の移動を平均すると、P が大きいほど整列度が上がります。どちらも図11 の急な下がり方は出ていません。（質問 3）")

s = slide("図11 の密度を本の割り方（摂動なしの最大密度）で割る", "本：「摂動なしのときの最大密度で規格化」。論文 p.17 は「全個体数で割る」。摂動なし＝P=1（可能的遷移1本）", SEC)
rect(s, 0.5, 1.6, W - 1.0, 4.0, WHITE, line=LINE)
pic(s, img("s1203_density"), 0.56, 1.66, W - 1.12, 3.88)
text(s, 0.5, 5.65, W - 1.0, 0.75, [
    ("P が大きい所は本の割り方で論文に近づく（α=0.6 の P=30 で 0.98、論文 0.95）。ただし P=2 の谷が浅い（0.56、論文 0.32）", {"bullet": True}),
    ("モデルの摂動なしの群れは、最初の並びのまま平行移動するだけで固まらない（密度 0.4〜0.56）", {"bullet": True})], size=14, space=4)
takeaway(s, "論文の摂動なしの群れはほぼ1つに固まっているはず。モデルとの違いは割り方より P=1 の振る舞い")
notes(s, "計画Y。割り方3通り × 区画 3通り × 設定4つを図10・図11 と比べると、全体では今までの全個体数で割る方が一番合いました。論文は P=2（ほぼランダム）で 0.3 なので、摂動なしの群れはランダムの約3倍の密度、つまりほぼ全員が1つの区画に入っていることになります。（質問 4）")

s = slide("論文1 でほかに試したこと", None, SEC)
for i, (h, col, body) in enumerate([
        ("速度一致の順番", BLUE, ["図2「First, velocity matching」・本の動画の説明どおり、相互予期の前にした",
                                 "全員一斉なら軌跡まで同じ（ループの区切りが変わるだけ）",
                                 "1体ずつにしても P=2 が少し変わるだけ"]),
        ("郡司研の動画（本の図3-8）", NAVY, ["フレームから位置を取り出した（N≈200、100×100、L=4）",
                                          "整列度 0.1〜0.2 なのに、塊が合わさって大きくなる",
                                          "出るのは θ で速度一致・α=0.9 だけ。図11 の α の下がり方はゆるい"]),
        ("α の倍率", ORANGE, ["1/π・1/2 は α を大きくしても整列度がほとんど下がらない",
                              "1倍だけが α とともに下がる",
                              "1 より大きい倍率は α=0.9 で一周を超える"])]):
    x = 0.5 + i * 4.18
    rect(s, x, 1.45, 3.98, 4.75, TINT[col], radius=0.04)
    label(s, x, 1.45, 3.98, h, col, size=17, h=0.55)
    text(s, x + 0.25, 2.25, 3.5, 3.85, [(b, {"bullet": True}) for b in body], size=15, space=10)
takeaway(s, "どれも図11 の急な下がり方は出ない。速度一致で何を平均するかの答えが要る")
notes(s, "計画S（速度一致の順番）、計画T〜W（動画）、計画Z（倍率）。動画の「そろわないのに塊が合わさる」と図11 の「α で急に下がる」を両方出すには、θ を近くでそろえる仕組みと、α が大きいと θ がばらける仕組みの両方が要ります。（質問 3。留まり方は質問 7）")

# ================================================================ 両方
s = slide("2つの論文で、実際の扇の広さは同じ範囲になる", "それぞれ一番合う読み方にしたときの、扇の半分の角度")
rows = [["", "使う α", "読み方", "扇の半分の角度", "大きい α のときの群れ"],
        ["論文2", "0.1〜0.5", "2倍", "±36°〜±180°", "密でそろわない塊（緑）"],
        ["論文1", "0.3〜0.9", "1倍", "±54°〜±162°", "密でそろわない塊（図8・図11）"]]
gt = s.shapes.add_table(3, 5, Inches(0.5), Inches(1.75), Inches(W - 1.0), Inches(2.0)).table
for j, cw in enumerate((1.6, 2.0, 1.6, 3.2, 3.933)): gt.columns[j].width = Inches(cw)
for i, row in enumerate(rows):
    gt.rows[i].height = Inches(0.7)
    for j, v in enumerate(row):
        c = gt.cell(i, j); c.text = ""; c.vertical_anchor = MSO_ANCHOR.MIDDLE
        c.fill.solid(); c.fill.fore_color.rgb = NAVY if i == 0 else (WHITE if i % 2 else TINT[PAPER])
        r = c.text_frame.paragraphs[0].add_run(); r.text = v
        font(r, 18, WHITE if i == 0 else ({"2倍": ORANGE, "1倍": BLUE}.get(v, INK)), i == 0 or j == 2)
text(s, 0.5, 4.0, W - 1.0, 2.2, [
    ("どちらも「前方の狭い扇 〜 ほぼ全方向」の同じ範囲になる", {"bullet": True}),
    ("論文2 は α=0.5 で「ほぼ全方向」（本文 p.4）、論文1 は α>0.5 で「アメーバのような動き」（p.15）", {"bullet": True}),
    ("α の定義（扇の全体の幅か、半分の幅か）が2つの論文で違う、と考えると説明がつく", {"bullet": True})], size=18, space=12)
takeaway(s, "論文2 は 2倍、論文1 は 1倍 で進めてよいか確認したい")

s = slide("先生に確認したいこと")
qs = [("論文ごとの α の読み方", "論文2 は 2倍（α を1周に対する割合と読む）、論文1 は 1倍 で進めてよいでしょうか"),
      ("論文2 の更新順と残るずれ", "流れ図どおりのサイト中心の相互予期を採用してよいか。青のルールの割合・旋回の力の幅のずれは、2倍の代わりに受け入れてよいか"),
      ("論文1 の速度一致", "式(8) で近傍の θ を平均するのか、実際の移動を平均するのか。論文のコードに θ を揺らす処理があったか"),
      ("論文1 の摂動なしの群れ", "本の割り方なら、摂動なし（P=1）の群れはほぼ1つに固まっているはず。どうして固まるのか（初期配置か、寄り集まる仕組みか）")]
for k, (h, b) in enumerate(qs):
    y = 1.45 + k * 1.3
    c = rect(s, 0.5, y + 0.12, 0.7, 0.7, ORANGE, radius=0.5)
    tf = c.text_frame; tf.vertical_anchor = MSO_ANCHOR.MIDDLE; p = tf.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
    r = p.add_run(); r.text = str(k + 1); font(r, 22, WHITE, True)
    text(s, 1.45, y, 11.4, 0.5, [h], size=20, bold=True, color=NAVY)
    text(s, 1.45, y + 0.5, 11.4, 0.75, [b], size=16)
notes(s, "チャットでお送りする質問（2026-11-26_先生への質問.md）の 1〜4 と同じ順です（検証レポートの README 0.5 も同じ番号）。ほかの質問（ω の掛け方、R(Nf)、留まり方、図15 の v_i など）は、質問ファイルの 5〜11 にあります。")

s = slide("今後の方針")
for k, (h, b) in enumerate([
        ("論文2 の最終版", "α 2倍のまま、流れ図どおりの更新順を採用するかを決めて、PRESETS に入れて最終版にする"),
        ("論文1 の最終版", "α 1倍のまま、速度一致で何を平均するかの答えを待って決める"),
        ("時計と体長の大きい個体", "モデルが決まってから、時計（論文1 のカニ時計、式(10a)(10b)）と体長の大きい個体の実装に進む")]):
    y = 1.5 + k * 1.6
    c = rect(s, 0.5, y, 0.8, 0.8, NAVY, radius=0.5)
    tf = c.text_frame; tf.vertical_anchor = MSO_ANCHOR.MIDDLE; p = tf.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
    r = p.add_run(); r.text = str(k + 1); font(r, 24, WHITE, True)
    text(s, 1.6, y - 0.02, 11.2, 0.55, [h], size=22, bold=True, color=NAVY)
    text(s, 1.6, y + 0.55, 11.2, 0.8, [b], size=18)
notes(s, "進め方は質問 11 です。詳しい数値と図は、検証レポート（論文2/α2倍_全図の再現.md、論文2/03_残ったずれ.md の 3.14〜3.16、論文1/05_α1倍と2倍.md・06_密度の規格化.md）にまとめています。")

prs.save(sys.argv[1])
print("saved", sys.argv[1], "slides:", len(prs.slides))
