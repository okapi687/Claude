"""ゼミ資料（PowerPoint）：11/19 のゼミのあとの進捗。引数: 出力 pptx（省略すると ./ゼミ資料.pptx）
11/23 の進捗報告（make_slides_1123.py）・11/30 の α 1倍と2倍の比較（make_slides_1130.py）・12/3 の α 2倍の良し悪し
（make_slides_1203.py）から、30分で話せるように選んでまとめ直した。見た目と部品は make_slides_1203.py と同じ。
- 研究室のメンバー向けに、研究の目的とモデルのしくみ（./img/sem_*.png、make_figs_seminar.py で作る）を最初に足した
- 論文の図：./img/paper_*.png（make_paper_figs_1130.py）。手元の図：./img/s1130_*.png・s1203_*.png（make_figs_1130.py・make_figs_1203.py）
- 11/23 の図：../検証/report_fig/fig01・fig14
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
IMG = os.path.join(HERE, "img")
FONT = "Meiryo UI"
FIGDIR = os.path.join(os.path.dirname(HERE), "検証", "report_fig")
FOOT = [""]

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


def FIG(name):
    """検証レポートの図（../検証/report_fig）"""
    return os.path.join(FIGDIR, f"{name}.png")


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
    text(s, 0.5, 7.1, 8, 0.32, [FOOT[0]], size=11, color=SUB)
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




def section(title, sub):
    s = prs.slides.add_slide(BLANK); PAGE[0] += 1
    rect(s, 0, 0, W, 7.5, NAVY)
    text(s, 1.0, 2.7, 11, 1.0, [title], size=44, color=WHITE, bold=True)
    text(s, 1.0, 3.75, 11, 0.6, [sub], size=20, color=RGBColor(0xC9, 0xD3, 0xE6))
    return s


def table(s, rows, widths, top=1.6, row_h=0.55, size=15, color_of=None, first_bold=True, left=0.5):
    """表。color_of(i, j, v) で文字の色を変える（None なら黒）"""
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
    """見出し付きの箱（左に色の帯）"""
    rect(s, x, y, w, h, TINT[col], radius=0.04)
    rect(s, x, y, 0.1, h, col)
    paras = [(head, {"size": head_size, "bold": True, "color": col})] + [(b, {"size": size, "bullet": True}) for b in body]
    text(s, x + 0.25, y + 0.12, w - 0.4, h - 0.2, paras, space=5)


def judge_color(i, j, v):
    if v in ("2倍", "○"): return ORANGE
    if v in ("1倍",): return BLUE
    return None


FOOT[0] = "ゼミ資料　相互予期モデルの再現検証　2026/12"

# ================================================================ 1 表紙
s = prs.slides.add_slide(BLANK); PAGE[0] += 1
rect(s, 0, 0, W, 7.5, NAVY)
rect(s, 0.9, 2.2, 0.12, 2.0, ORANGE)
text(s, 1.25, 2.0, 11.5, 1.4, ["ミナミコメツキガニの群れの", "相互予期モデルの再現検証"], size=40, color=WHITE, bold=True, space=2)
text(s, 1.25, 3.65, 11.5, 0.6, ["11/19 のゼミのあとの進捗：α の読み方と、今のモデルの良し悪し"], size=20, color=RGBColor(0xC9, 0xD3, 0xE6))
text(s, 1.25, 5.4, 11, 1.0, ["ゼミ資料　2026/12", "電気通信大学 情報理工学域 一類 経営社会情報学プログラム　片岡 直己"],
     size=16, color=RGBColor(0xC9, 0xD3, 0xE6), space=4)
notes(s, "前回のゼミ（11/19）のあとに進めた、論文の図の再現の検証について話します。中身は 11/23・11/30・12/3 に先生へ報告した内容をまとめ直したものです。")

# ================================================================ 2 今日の話
s = slide("今日の話と結論")
steps = [("1", "研究の目的とモデル", "何を再現しているか、相互予期モデルのしくみ"),
         ("2", "前回のゼミからの課題", "11/19 に残っていた問題と指摘"),
         ("3", "論文2（速度一致なし）", "floor と round、α を2倍に読む、図ごとの比較"),
         ("4", "論文1（速度一致あり）", "α の倍率では直らないずれ"),
         ("5", "まとめと今後", "先生に確認中のこと、次にやること")]
for i, (n, h, b) in enumerate(steps):
    y = 1.35 + i * 0.66
    rect(s, 0.5, y, 0.5, 0.5, NAVY, radius=0.5)
    text(s, 0.5, y, 0.5, 0.5, [n], size=18, color=WHITE, bold=True, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    text(s, 1.15, y - 0.02, 5.6, 0.6, [(h, {"size": 17, "bold": True}), (b, {"size": 13, "color": SUB})], space=0)
rect(s, 7.0, 1.3, 5.83, 4.9, TINT[NAVY], radius=0.04)
text(s, 7.25, 1.45, 5.4, 0.5, ["結論"], size=20, color=NAVY, bold=True)
text(s, 7.25, 2.0, 5.4, 4.1, [
    ([("論文2：", ORANGE), ("α を 2倍 に読むと、群れ全体の振る舞い（図3 の順番・図3a・図S3）が論文と合う", INK)], {"size": 16}),
    ([("　ただし ", INK), ("1体ずつの細かい値", INK), ("（ルールの割合・2体の旋回の力）は 1倍 の方が合う", INK)], {"size": 15}),
    ([("論文1：", BLUE), ("α は 1倍 のまま。倍率を変えても図11 の急な下がり方は出ず、原因は速度一致の読み方にありそう", INK)], {"size": 16}),
    ([("文面と違う読み方は2つ（α 2倍・round）。どちらも先生から「論文に合うならよい」（11/24）", INK)], {"size": 15}),
], space=12)
takeaway(s, "論文2 はほぼ再現できた。残るずれと論文1 の速度一致は、先生に確認中", y=6.4)
notes(s, "今日の流れと結論です。論文2 は α を2倍に読むことで、群れ全体の振る舞いが論文と合うようになりました。論文1 はまだ合わない所が残っていて、速度一致の読み方を先生に確認しています。")

# ================================================================ 3 研究の目的
s = slide("研究の目的：論文どおりのモデルで図を再現する",
          "ミナミコメツキガニの群れを表す「相互予期（mutual anticipation）」モデル")
box(s, 0.5, 1.6, 6.05, 2.9, BLUE, "論文1（速度一致あり）",
    ["Gunji ほか「Robust swarm of soldier crabs」",
     "相互予期に加えて、近くの個体と向きをそろえる「速度一致」がある",
     "比べる図：図8（群れの形）・図11（整列度と密度）など",
     "あとで砂時計（容器の中での往復）にも使う"], size=16)
box(s, 6.78, 1.6, 6.05, 2.9, ORANGE, "論文2（速度一致なし）",
    ["Murakami ほか 2017, Sci. Rep. 7:46447 ＋付録",
     "速度一致がなく、相互予期だけで群れがそろう",
     "比べる図：図3・図S2・図S3・図4（2体の力）",
     "付録に式(1)〜(13) がそろっていて、実装しやすい"], size=16)
box(s, 0.5, 4.75, 12.33, 1.55, NAVY, "進め方（先生の指示）",
    ["論文の文面と1文ずつ照らし合わせて説明できる形で実装する。本と論文で違うときは論文を優先する",
     "合わない所は、文面の読み方を比べて「どの読み方なら合うか」を確かめ、根拠と一緒に記録する"], size=14)
notes(s, "2つの論文はモデルが少し違うので、別々のモデルとして実装しています。論文の図と同じ条件で動かして、同じ形の図が出るかで確かめています。")

# ================================================================ 4 モデルのしくみ
s = slide("相互予期モデルのしくみ：1ステップの流れ", "50×50 の格子（端はつながる）に 100 匹。1ステップで全員が1回ずつ動く（論文2 の付録 式(1)〜(13)）")
flow = [("① 候補を作る", "自分の向きのまわりの扇の中に、行き先の候補を P 本"),
        ("② 人気度", "各マスを何匹が候補にしたかを数える"),
        ("③ 相互予期", "空いているマスのうち一番人気のマスへ（2票以上）"),
        ("④ 追従", "③で動いた個体が空けたマスへ"),
        ("⑤ 自由移動", "空いている候補へランダムに"),
        ("⑥ 向きの更新", "今の向き 5：動いた向き 1 で混ぜる")]
for i, (h, b) in enumerate(flow):
    y = 1.6 + i * 0.78
    rect(s, 0.5, y, 4.6, 0.68, TINT[ORANGE] if i == 2 else TINT[NAVY], radius=0.1)
    text(s, 0.65, y + 0.03, 4.4, 0.65, [(h, {"size": 15, "bold": True, "color": ORANGE if i == 2 else NAVY}), (b, {"size": 12})], space=0)
rect(s, 5.35, 1.55, 7.48, 4.75, WHITE, line=LINE)
pic(s, img("sem_one_step"), 5.4, 1.6, 7.38, 4.65)
takeaway(s, "みんなが候補にしている「人気のマス」へ動く ⇒ 近くの個体と同じ所へ寄り、向きもそろっていく", y=6.45)
notes(s, "右の図は論文2 の赤の条件の1ステップです。左が人気度で、緑が濃いマスほど多くの個体が候補にしています。青い点の個体は、青い丸の40本の候補のうち一番濃いマスへ動きます。群れの中ではほぼ全員が相互予期で動きます。論文1 は⑥の代わりに、近くの個体と向きをそろえる速度一致をします。")

# ================================================================ 5 α と扇、3条件
s = slide("α は候補の扇の広さ。P と α で振る舞いが変わる", "論文2 の図3 の3つの条件（青・赤・緑）。扇は α 2倍 で読んだもの")
rect(s, 0.5, 1.48, 12.33, 2.44, WHITE, line=LINE)
pic(s, img("sem_fan"), 0.55, 1.5, 12.23, 2.4)
rect(s, 0.5, 3.96, 12.33, 2.44, WHITE, line=LINE)
pic(s, img("sem_snap"), 0.55, 3.98, 12.23, 2.4)
takeaway(s, "青：候補が少なく群れにならない　赤：一方向に進む群れ　緑：扇が1周して、その場にとどまる塊", y=6.48)
notes(s, "上が候補の行き先、下が t=1500 の様子です。赤は扇がちょうどよい広さで、前に進みつつまわりと同じマスを選べるので、向きがそろった群れになります。緑は扇が1周するので、塊にはなるけれど向きがそろいません。このように α の効き方がモデルの一番大事な所で、今日の話の中心です。")

# ================================================================ 6 前回のゼミまで
s = slide("前回のゼミ（11/19）で残っていた問題")
box(s, 0.5, 1.4, 6.05, 3.6, ORANGE, "論文2",
    ["α の効き方が逆：赤（α=0.2）がそろわず、緑（0.5）がそろう",
     "式どおり floor で整数にすると、どの条件でも 60 ステップでそろってしまう",
     "向きの更新式（式(13)）と図S3 の説明文で、ω の掛け方が逆"], size=17)
box(s, 6.78, 1.4, 6.05, 3.6, BLUE, "論文1",
    ["α を大きくしても整列度が下がりきらない",
     "図11：α=0.3→0.6 で論文は 0.53→0.10、モデルは 0.58→0.37"], size=17)
box(s, 0.5, 5.2, 12.33, 1.15, NAVY, "ゼミでもらった指摘",
    ["α を広く振って確かめる　・ほかの図とも比べる　・変更ごとに「何をもとに、どう変えたか」を持っておく"], size=16)
notes(s, "前回のゼミで残っていた問題と、いただいた指摘です。このあと、指摘に沿って α を広く振ったこと、図3 以外の図とも比べたこと、変更の一覧を作ったことを話します。")

# ================================================================ 論文2
section("論文2", "速度一致なし（Murakami et al. 2017, Sci. Rep. 7:46447）")
SEC = "論文2"

s = slide("floor と round：整数にするやり方で動きが変わる", "候補の移動ベクトルを格子の上の整数にする Int（付録 式(2)）。文面は floor（X ≤ x < X+1）", SEC)
rect(s, 0.5, 1.6, 6.9, 3.85, WHITE, line=LINE)
pic(s, FIG("fig01_int_bias"), 0.55, 1.65, 6.8, 3.75)
table(s, [["", "floor", "round", "論文"], ["青の整列度", "0.99", "0.10", "0.2"], ["赤がそろう時刻", "約60", "167〜1280", "約600"],
          ["青の相互予期/自由移動 %", "—", "64/31", "63/32"]], (2.45, 0.8, 1.2, 0.8), top=1.6, row_h=0.6, size=13, left=7.6)
text(s, 7.6, 4.2, 5.2, 2.0, [("floor は候補が平均 (−0.5, −0.5) 左下にずれる", {"bullet": True}),
                              ("向きは自分の動いた向きで更新されるので、ずれが積み重なって全員が左下へ流れる", {"bullet": True})], size=16)
takeaway(s, "round（四捨五入）なら偏りがなく、そろう時間も論文に近い ⇒ round を採用（先生OK 11/24）")
notes(s, "floor だと青のようにばらばらになるはずの条件まで、全員がそろって左下へ流れてしまいます。round にすると、そろう時刻もシードごとに 167〜1280 ステップになり、論文の約600 がその範囲に入ります。")

s = slide("α を広く振ると山の形。頂上は論文の2倍の位置", "ゼミの指摘への対応：P=40 で α を 0.05〜1.0 まで 0.05 刻みに振った（前回は 0.1〜0.5 の5点だけ）", SEC)
rect(s, 0.5, 1.6, 12.33, 4.2, WHITE, line=LINE)
pic(s, FIG("fig14_paper2_alpha_sweep"), 0.55, 1.65, 12.23, 4.1)
text(s, 0.5, 5.85, 12.3, 0.5, ["黒い菱形＝論文の赤・緑の値を α そのままの位置に、白い菱形＝α を2倍した位置に置いたもの。モデルの山は白い菱形に乗る"], size=14, color=SUB)
takeaway(s, "前回は山の上り坂だけを見ていた。「α が大きいと乱れる」は出るが、位置が2倍ずれている")
notes(s, "α が小さいと扇が狭くて候補が重なりにくく、なかなかそろいません。α を大きくするといったんそろい、さらに大きくすると扇が広すぎてそろわなくなります。山の頂上が α=0.4 で、論文の 0.2〜0.3 の2倍の位置でした。")

s = slide("α を2倍に読む：ξ∈[−απ, απ] → [−2απ, 2απ]", "根拠：本文 p.4「α が大きいと、ほぼ全方向の近傍と相互作用する」。式どおりだと α=0.5 は前方 ±90° だけ", SEC)
rect(s, 0.5, 1.6, 6.3, 4.6, WHITE, line=LINE)
pic(s, img("s1130_fan"), 0.55, 1.65, 6.2, 4.5)
box(s, 7.05, 1.6, 5.78, 2.15, BLUE, "1倍（式どおり）", ["式(1)・付録 式(3)：ξ∈[−απ, απ]", "α=0.5 で前方の半円（±90°）"])
box(s, 7.05, 3.95, 5.78, 2.25, ORANGE, "2倍", ["ξ∈[−2απ, 2απ]。α=0.5 でちょうど全方向", "本文 p.4 の言葉に合う", "式の文面とは違う読み方"])
takeaway(s, "同じ α でも、2倍に読むと候補の向きのばらつきが2倍になる。このあと、論文の図を1倍と2倍で並べて比べる")
notes(s, "1倍と2倍の違いは候補の角度の範囲だけで、ほかの設定はすべて同じにして比べました。設定は round・ω は式どおり・人気度は1個体1票です。")

s = slide("図3a：P と α を変えたときの群れの形", "枠の色　赤：P=40, α=0.2（そろう条件）　緑：P=40, α=0.5（そろわない条件）　青：P=10, α=0.1", SEC)
compare(s, [("論文 図3a", PAPER, img("paper_p2_fig3a"), None, ["赤：一方向に進む細長い群れ", "緑：向きのそろわない丸い塊"], 1),
            ("α 1倍", BLUE, img("s1130_p2_x1_fig3a"), "×", ["赤と緑が逆", "赤は小さな群れがばらばら、緑が一方向に進む"], 1),
            ("α 2倍", ORANGE, img("s1130_p2_x2_fig3a"), "○", ["論文と同じ並び", "赤は一方向の群れ、緑は丸い塊"], 1)],
        takeaway_text="図3a の並びは 2倍 でしか出ない")
notes(s, "手元の図は seed 0 の t=1500 の位置と、直前3ステップの軌跡です。1倍だと、そろう所が α の大きい側にずれて、論文と逆の並びになります。")

s = slide("図3b,c：整列度と密度の時間変化", "上：整列度（向きのそろい方、0〜1）　下：近くの個体数（密度）　線の色は図3a の枠と同じ条件", SEC)
compare(s, [("論文 図3b,c", PAPER, img("paper_p2_fig3bc"), None, ["赤だけ t≈600 でそろう（0.93）", "緑 0.35・青 0.2"], 1),
            ("α 1倍", BLUE, img("s1130_p2_x1_fig3bc"), "×", ["順番が逆", "緑がそろい（0.78）赤はそろわない（0.24）"], 1),
            ("α 2倍", ORANGE, img("s1130_p2_x2_fig3bc"), "○", ["赤だけそろう（0.81）", "緑は低め（0.13）、赤の密度は高め（4.5）"], 1)],
        takeaway_text="整列度の順番は 2倍 で合う。緑の整列度と赤の密度は少しずれる")
notes(s, "数値は t=1000〜1500 の平均で、10シードの平均です。図は seed 0 の1本です。赤がそろう時刻は、2倍ではシードごとに 167〜1280 ステップで、論文の約600 がその範囲に入ります。")

s = slide("図S2：どのルールで動いたか（個体数）", "a1：相互予期で動いた個体の数　a3：自由移動で動いた個体の数（青は群れにならないので、1匹ずつの選ばれ方が出る）", SEC)
compare(s, [("論文 図S2", PAPER, img("paper_p2_figS2a"), None, ["青：相互予期 63、自由移動 32", "赤・緑：相互予期 98〜99"], 1.25),
            ("α 1倍", BLUE, img("s1130_p2_x1_figS2a"), "○", ["青：相互予期 64、自由移動 31", "論文とぴったり"], 0.9),
            ("α 2倍", ORANGE, img("s1130_p2_x2_figS2a"), "△", ["青：相互予期 72、自由移動 24", "相互予期が多すぎる"], 0.9)],
        takeaway_text="1匹ずつの選ばれ方は、扇の狭い 1倍 で合う（2倍と両立しない）")
notes(s, "相互予期の割合は扇の広さで決まります。扇が広いほど、ほかの個体と候補が重なりやすく、相互予期が増えます。一定の倍率で読み替えるだけでは、図3 と図S2 を同時に合わせられません。")

s = slide("図S3：ω（今の向きを残す重み）を変えたとき", "P=40, α=0.2（赤の条件）、t=1500 の整列度。手元の図の ★ は論文の値", SEC)
compare(s, [("論文 図S3（赤い線が整列度）", PAPER, img("paper_p2_figS3"), None, ["ω=2〜7 で高い（0.93〜0.95）", "ω=0・8・9 で低い"], 1),
            ("手元（青＝α 1倍、橙＝α 2倍）", NAVY, img("s1130_p2_figS3"), "○",
             ["2倍：ω=1〜8 で高く、論文に近い", "1倍：ω≥4 でそろわない", "ω=0 で高すぎるのはどちらも同じ"], 1.15)],
        img_h=2.95, judge_h=1.25, takeaway_text="ω=1〜8 は 2倍 で合う。ω=0 だけは ω の掛け方の問題（式と説明文が逆）")
notes(s, "式(13) は q = V_u + ω·v_u で、ω は今の向きの重みです。図S3 の説明文は逆の書き方で、そちらに読むと ω=0 だけ合いますが、2体のシミュレーション（図S2b）は式どおりでないと合いません。多くの図に合う式どおりを使っています。")

s = slide("図4b：2匹のときの旋回の力", "横軸：相手の左右の距離（右が正）　縦軸：相手との向きの差　色：右へ曲がる力（赤）・左へ曲がる力（青）", SEC)
compare(s, [("論文 図4b", PAPER, img("paper_p2_fig4b"), None, ["相手が右にいれば右へ曲がる", "色の幅は ±2"], 0.8),
            ("手元（同じ色の幅 ±2 でそろえた）", NAVY, img("s1130_p2_fig4b_both"), "△",
             ["形はどちらも同じ（相手の方へ曲がる）", "力の大きさ：1倍 1.37、2倍 0.62（論文の約 1/3）"], 1.35)],
        img_h=2.95, judge_h=1.25, takeaway_text="曲がる力の大きさは 1倍 が合う。2倍だと弱すぎる")
notes(s, "N=2、P=40、α=0.2、30000 ステップ × 5シード。力は論文の Methods どおり、加速度＝速度の差、向き＝1つ前の速度で計算しています。前は計算の仕方が違っていて形も合いませんでしたが、Methods どおりにすると形は合いました。")

s = slide("論文2 のまとめ：どちらの読み方が合うか", None, SEC)
rows = [["図", "見るもの", "α 1倍", "α 2倍", "論文", "合うのは"],
        ["図3a", "群れの形の並び", "逆になる", "同じ", "—", "2倍"],
        ["図3b", "赤・緑の整列度", "0.24・0.78", "0.81・0.13", "0.93・0.35", "2倍"],
        ["図S3", "ω=2〜8 の整列度", "0.15〜0.74", "0.66〜0.83", "0.55〜0.95", "2倍"],
        ["図3c", "赤・青の密度", "4.02・0.63", "4.50・0.54", "4.0・0.65", "1倍"],
        ["図S2", "青の相互予期 / 自由移動（%）", "64 / 31", "72 / 24", "63 / 32", "1倍"],
        ["図4b", "2匹の旋回の力の大きさ", "1.37", "0.62", "約 2", "1倍"],
        ["図S2b", "2匹の整列度", "0.92", "0.93", "約 0.9", "同じ"]]
table(s, rows, (1.2, 3.6, 1.9, 1.9, 1.9, 1.83), top=1.35, row_h=0.6, size=15, color_of=lambda i, j, v: judge_color(i, j, v) if j == 5 else None)
takeaway(s, "群れ全体の振る舞いは 2倍、1匹ずつの細かい値は 1倍 が合う ⇒ 2倍を採用（先生OK 11/24）", y=6.35)
notes(s, "群れとしての形やそろい方は2倍でないと出ません。一方で、1匹ずつがどのルールで動くかや、2匹のときの曲がる力は1倍の方が合います。先生からは、論文に合うなら2倍でよいとお返事をいただいたので、2倍を採用して、残るずれは α 以外の所に理由を探しています。")

s = slide("なぜ 2倍 か：意味の言える倍率で比べた", "1/π＝π を掛け忘れ　1/2＝απ を扇の全体の幅と読む　π/2＝π が関わる値　2＝α を1周（2π）に対する割合と読む", SEC)
rect(s, 0.5, 1.6, 12.33, 4.25, WHITE, line=LINE)
pic(s, img("s1203_alpha_scale"), 0.55, 1.65, 12.23, 4.15)
text(s, 0.5, 5.9, 12.3, 0.45, ["図3 の順番（赤だけそろう）が出るのは 2倍 だけ。π/2 は緑・青が論文に近づくが、赤が 0.48 に下がる"], size=15)
takeaway(s, "2倍＝論文2 で使う α の範囲（0〜0.5）が、ちょうど1周に収まる読み方", y=6.45)
notes(s, "倍率を変えるのは扇の広さの目盛りを変えるだけなので、1.5倍のような中途半端な値は試さず、意味の言える値だけを比べました。青・赤・緑 × 5シード、1500 ステップです。")

s = slide("流れ図どおりの更新順（候補）", "本文 図2：一番人気のマスから順に埋める。入るのは、向きが自分の基本ベクトルに一番近い個体（p.4）", SEC)
rect(s, 0.5, 1.6, 7.3, 4.65, WHITE, line=LINE)
pic(s, img("s1203_flow"), 0.55, 1.65, 7.2, 4.55)
box(s, 8.05, 1.6, 4.78, 2.45, OK, "良くなる所",
    ["緑が少しそろう（0.13 → 0.58、論文 0.35）", "赤は1つの群れの中が 0.93〜0.95（論文 0.93）", "3匹の力の残差が論文に近づく"], size=14)
box(s, 8.05, 4.2, 4.78, 2.05, NG, "悪くなる・変わらない所",
    ["逆向きの群れが合わさらないシードがあり、赤の平均は 0.68", "2匹・青のルールの割合は変わらない"], size=14)
takeaway(s, "文面に近く、緑と3匹が論文に近づく。逆向きの群れが残るのが課題（採用するか先生に確認中）", y=6.45)
notes(s, "今のモデルは、ランダムな順に1匹ずつ、自分の候補の中で一番人気のマスへ動きます。流れ図どおりにすると、人気のマスにまっすぐ進みたい個体が優先して入るので、向きがそろいやすくなります。")

s = slide("今の論文2 のモデルの良し悪し", "設定：α 2倍・round・ω は式(13)どおり・人気度は1個体1票（model/MAM_basic_paper2_best.py）", SEC)
box(s, 0.5, 1.6, 6.05, 4.65, OK, "良い所",
    ["図3 の順番（赤だけそろう）が出る。出るのは 2倍だけ", "図3a の群れの形の並びが論文と同じ",
     "図S3 の ω=1〜8 が論文に近い", "赤がそろう時刻（167〜1280）に論文の約600 が入る", "「α の範囲がちょうど1周」と意味づけられる"], size=18)
box(s, 6.78, 1.6, 6.05, 4.65, NG, "悪い所（残るずれ）",
    ["緑の整列度 0.13（論文 0.35）", "青の相互予期 72%（論文 63%）。1倍なら 64%", "2匹の旋回の力が弱い（0.62、論文 約2）",
     "図S3 の ω=0・9・10 が合わない（ω の掛け方の問題）", "赤の密度が少し高い（4.5、論文 4.0）"], size=18)
takeaway(s, "群れ全体は 2倍、1匹ずつの値は 1倍 が合う。残るずれは扇を広げたことの代わりと考えている", y=6.45)
notes(s, "良い所は群れ全体の振る舞い、悪い所は1匹ずつの選ばれ方の細かい値に集まっています。扇を広げると、1匹ずつは候補が重なりやすくなり（青の相互予期が増える）、2匹では1ステップの曲がり方が小さくなります。")

# ================================================================ 論文1
section("論文1", "速度一致あり（Gunji et al., Robust swarm of soldier crabs）")
SEC = "論文1"

s = slide("論文1：α を大きくしても整列度が下がりきらない", "図11（P が大きい所）の整列度。論文は α=0.3→0.6 で 0.53→0.10 と大きく下がる", SEC)
rows = [["設定", "α=0.3", "0.4", "0.5", "0.6", "向きのそろい"],
        ["論文（図11）", "0.53", "0.30", "0.13", "0.10", "—"],
        ["前回（α そのまま・floor）", "0.58", "0.49", "0.46", "0.37", "完全にそろう"],
        ["α 2倍・round", "0.37", "0.22", "0.10", "0.06", "完全にそろう"],
        ["今の一番よい版：round・移動で速度一致", "0.44", "0.31", "0.23", "0.14", "ばらつく"]]
table(s, rows, (4.6, 1.3, 1.3, 1.3, 1.3, 2.53), top=1.6, row_h=0.6, size=15)
text(s, 0.5, 4.75, 12.3, 1.6, [
    ("原因：速度一致（式(8)）で近くの向き θ を平均すると、全員の向きが完全にそろい、整列度が扇の広さだけで決まる", {"bullet": True}),
    ("「近傍の平均の速度の向き」を実際の移動の平均と読むと、向きがばらつき α=0.3・0.4 が合う（今の一番よい版、人気度は遷移の本数）", {"bullet": True}),
    ("2倍は α が大きい側が合うが、動きが固すぎる（整列度が時間でほとんど揺れない）", {"bullet": True})], size=14)
takeaway(s, "速度一致で「何を平均するか」で合う所が入れ替わる。急な下がり方はどれでも出ない", y=6.45)
notes(s, "論文1 は1つに決まっていません。今の一番よい版は round・相互予期は1匹ずつ順番に・速度一致は実際の移動の平均・人気度は遷移の本数で数える、というものです。整列度は P=10 の値です。")

s = slide("論文1 は α=0.9 まで使う ⇒ 2倍だと1周を超える", None, SEC)
box(s, 0.5, 1.4, 3.9, 4.8, PAPER, "論文1 に出てくる α",
    ["図8：0.3 / 0.5 / 0.7 / 0.9", "図10：0.7", "図11：0.3〜0.6", "p.15：α>0.5 でアメーバのような動き"], size=17)
box(s, 4.62, 1.4, 4.0, 4.8, ORANGE, "2倍に読むと",
    ["α=0.5 で1周（±180°）", "α=0.7・0.9 は1周を超え、後ろ向きの候補が重なる", "0.7 と 0.9 を別の条件として並べる論文の書き方と合いにくい"], size=17)
box(s, 8.83, 1.4, 4.0, 4.8, BLUE, "1倍に読むと",
    ["α>0.5 は「扇が ±90° を超え、後ろ向きの候補が入り始める」所", "p.15 の「α>0.5 で動きが変わる」が自然に説明できる"], size=17)
takeaway(s, "文面からは、論文1 は 1倍 で読む方が筋が通る（論文2 は α≤0.5 なので2倍でも1周まで）", y=6.4)
notes(s, "論文2 は α=0.5 までしか使わないので、2倍でもちょうど1周で収まります。論文1 は 0.9 まで使うので、1倍でちょうど1周の手前になります。")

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
notes(s, "2倍の α=0.3 は扇が ±108° で、1倍の α=0.6 と同じなので、同じシードではまったく同じ結果になります。つまり倍率を変えても、図11 の α=0.3 から 0.6 までの急な下がり方は出ません。")

s = slide("論文1 のまとめ", None, SEC)
box(s, 0.5, 1.4, 6.05, 3.3, BLUE, "α 1倍（今の一番よい版）",
    ["図11：α=0.3・0.4 は近い", "P が大きいほど整列度が上がり、α=0.5・0.6 が高すぎる", "図8：α=0.3 で一方向の群れ"], size=18)
box(s, 6.78, 1.4, 6.05, 3.3, ORANGE, "α 2倍",
    ["図11：α=0.5・0.6 は近いが、α=0.3・0.4 が低すぎる", "図8：α が大きい側の丸い塊は近い", "α=0.7・0.9 で扇が1周を超える"], size=18)
rect(s, 0.5, 4.9, 12.33, 1.35, TINT[NAVY], radius=0.04)
text(s, 0.75, 5.0, 11.9, 1.2, ["倍率を変えても、図11 の「α=0.3 で 0.5 → α=0.6 で 0.1」の急な下がり方は出ない。",
                               "原因は α の読み方ではなく、速度一致（式(8)）で何を平均するか、の方にあると考えている"], size=18, space=6)
takeaway(s, "論文1 は 1倍のまま。残るずれは速度一致の読み方として先生に確認中", y=6.4)
notes(s, "速度一致で近くの向きを平均すると、群れの向きがそろいきって整列度が扇の広さだけで決まります。実際の移動を平均すると、P が大きいほど整列度が上がります。どちらも図11 の急な下がり方は出ていません。")

# ================================================================ まとめ
s = slide("2つの論文で、実際の扇の広さは同じ範囲になる", "それぞれ一番合う読み方にしたときの、扇の半分の角度")
rows = [["", "使う α", "読み方", "扇の半分の角度", "大きい α のときの群れ"],
        ["論文2", "0.1〜0.5", "2倍", "±36°〜±180°", "密でそろわない塊（緑）"],
        ["論文1", "0.3〜0.9", "1倍", "±54°〜±162°", "密でそろわない塊（図8・図11）"]]
table(s, rows, (1.6, 1.8, 1.6, 2.8, 4.53), top=1.6, row_h=0.65, size=16, color_of=lambda i, j, v: judge_color(i, j, v) if j == 2 else None)
text(s, 0.5, 3.75, 12.3, 2.4, [
    ("どちらも「前方の狭い扇 〜 ほぼ全方向」の同じ範囲になる", {"bullet": True}),
    ("論文2 は α=0.5 で「ほぼ全方向」（本文 p.4）、論文1 は α>0.5 で「アメーバのような動き」（p.15）", {"bullet": True}),
    ("α の定義（扇の全体の幅か、半分の幅か）が2つの論文で違う、と考えると説明がつく", {"bullet": True})], size=19, space=16)
takeaway(s, "論文2 は 2倍、論文1 は 1倍 で読むのが、文面からも図からも一番筋が通る", y=6.4)
notes(s, "それぞれの論文で一番合う読み方にすると、実際の扇の広さはどちらも同じような範囲になりました。")

s = slide("まとめと今後")
box(s, 0.5, 1.4, 6.05, 2.7, OK, "できたこと",
    ["論文2：α 2倍・round で、図3・図3a・図S2（赤・緑）・2匹・図S3（ω=1〜8）が合う",
     "変更ごとに論文の根拠を記録した（変更一覧）", "論文2 のベストのモデルを1つのファイルにまとめた"], size=16)
box(s, 6.78, 1.4, 6.05, 2.7, MID, "先生に確認中のこと",
    ["論文2 は 2倍、論文1 は 1倍 でよいか", "流れ図どおりの更新順を採用してよいか", "論文1 の速度一致で何を平均するか",
     "論文1 の摂動なし（P=1）の群れはどうして固まるか"], size=16)
box(s, 0.5, 4.3, 12.33, 1.95, NAVY, "今後",
    ["論文2：更新順を決めて、最終版のモデルにする　　論文1：速度一致の答えを待って最終版にする",
     "モデルが決まったら、時計（論文1 の砂時計：容器の中での往復）と、体長の大きい個体の実装に進む（砂時計は先に試し始めている）"], size=16)
takeaway(s, "論文2 はほぼ再現。論文1 は速度一致の読み方が決まれば次へ進める", y=6.45)
notes(s, "論文2 はほぼ再現できていて、残るずれをどう扱うかを先生に確認しています。論文1 は速度一致の読み方の答え待ちです。砂時計は、論文2 のベストのモデルをもとに先に試し始めています。")

out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "ゼミ資料.pptx")
prs.save(out if os.path.isabs(out) else os.path.join(HERE, out))
print("saved", out, PAGE[0], "slides")
