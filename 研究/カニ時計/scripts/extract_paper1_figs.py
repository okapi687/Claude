"""
extract_paper1_figs.py — 論文1 の PDF に埋め込まれた図16〜19 の画像を取り出し、図18・19 から値を測る（12/6）

この端末には PDF をページの画像にするツール（pdftoppm・pymupdf）がないので、PDF の中の画像の
オブジェクトを直接読んで、zlib で展開して保存する（Pillow は matplotlib と一緒に入っている）。
  - オブジェクト 185：図16（実験、4枚の写真）、191：図17（実験の区画の個体数、JPEG）
  - オブジェクト 193：図18（モデルのスナップショット 3×3、パレット付き）、201：図19（モデルの区画の個体数、パレット付き）

測るもの
  - 図18：容器の縁の段差から 1 サイトの画素数を求め、容器の長さ・幅をサイトで出す
  - 図19：青（左）・桃（中央）・緑（右）の高さを列ごとに読み、左の個体数の FFT で周期を出す（軸は x=15000〜20000、y=0〜40）

使い方（研究/カニ時計/ で）
    py -3.14 scripts/extract_paper1_figs.py
出力：paper/論文1の図/fig16.png・fig17.jpg・fig18.png・fig19.png
"""
import re
import zlib
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent                                   # 研究/カニ時計/
PDF = ROOT.parent / "paper" / "1_robustSwarmOfSoldierCrabs.pdf"
DATA = PDF.read_bytes()
OBJ = {185: "fig16", 191: "fig17", 193: "fig18", 201: "fig19"}


def obj(n):
    return re.search(rb"\n%d 0 obj(.*?)endobj" % n, DATA, re.S).group(1)


def stream(b):
    hdr, rest = b.split(b"stream", 1)
    raw = rest.lstrip(b"\r\n")
    raw = raw[:raw.rfind(b"endstream")]
    return hdr, raw


def extract(n):
    hdr, raw = stream(obj(n))
    out = ROOT / "paper" / "論文1の図" / OBJ[n]
    if b"DCTDecode" in hdr:
        out = out.with_suffix(".jpg")
        out.write_bytes(raw)
        return out
    w = int(re.search(rb"/Width (\d+)", hdr).group(1))
    h = int(re.search(rb"/Height (\d+)", hdr).group(1))
    d = np.frombuffer(zlib.decompress(raw), np.uint8)
    cs = re.search(rb"/ColorSpace (\d+) 0 R", hdr)
    if cs and b"/Indexed" in obj(int(cs.group(1))):  # パレット付き（/Indexed ... <16進の色表>）
        lut = re.search(rb"<([0-9a-fA-F]+)>", obj(int(cs.group(1)))).group(1)
        pal = np.frombuffer(bytes.fromhex(lut.decode()), np.uint8).reshape(-1, 3)
        img = pal[d[:w * h].reshape(h, w)]
    else:
        img = d[:w * h * 3].reshape(h, w, 3)
    out = out.with_suffix(".png")
    Image.fromarray(img).save(out)
    return out


def measure_fig18(path):
    a = np.asarray(Image.open(path).convert("L")) > 128
    p = a[12:132, 13:143]                            # 1枚目のパネル
    top = np.array([np.argmax(p[:, x]) if p[:, x].any() else -1 for x in range(p.shape[1])])
    left = np.array([np.argmax(p[y, :]) if p[y, :].any() else -1 for y in range(p.shape[0])])
    steps = np.diff(top[top >= 0]); steps = steps[(steps > 0) & (steps < 8)]
    site = float(np.median(steps))                   # 縁の段差＝1 サイト
    xs = np.flatnonzero(left >= 0); length_px = p.shape[1] - 2 * left[xs].min() if xs.size else 0
    ys = np.flatnonzero(top >= 0)
    width_px = 2 * (p.shape[0] / 2 - top[ys].min())
    return site, length_px / site, width_px / site


def measure_fig19(path):
    a = np.asarray(Image.open(path).convert("RGB")).astype(int)
    x0, x1, y0, y40 = 43, 722, 452, 17               # 軸の画素（15000〜20000、0〜40）
    blue = (abs(a[..., 0] - 0x68) < 30) & (abs(a[..., 1] - 0xc6) < 30) & (abs(a[..., 2] - 0xf2) < 30)
    pink = (a[..., 0] > 230) & (a[..., 1] < 170) & (a[..., 2] > 150)
    b = blue[y40:y0 + 1, x0:x1].sum(0) / (y0 - y40) * 40
    pk = pink[y40:y0 + 1, x0:x1].sum(0) / (y0 - y40) * 40
    g = 40 - b - pk
    dt = 5000 / (x1 - x0)
    pw = np.abs(np.fft.rfft(b - b.mean())) ** 2
    f = np.fft.rfftfreq(len(b), d=dt)
    top = np.argsort(pw[1:])[::-1][:5] + 1
    end75 = float(np.mean((b >= 30) | (g >= 30)))
    return [float(1 / f[k]) for k in top], (b.mean() / 40, pk.mean() / 40, g.mean() / 40), end75


if __name__ == "__main__":
    paths = {OBJ[n]: extract(n) for n in OBJ}
    for k, v in paths.items():
        print(k, v.relative_to(ROOT))
    site, L, W = measure_fig18(paths["fig18"])
    print(f"図18：1 サイト ≈ {site:.0f} 画素、容器 ≈ 長さ {L:.0f} × 幅 {W:.0f} サイト")
    per, mean, end75 = measure_fig19(paths["fig19"])
    print(f"図19：周期（強い順）{', '.join(f'{p:.0f}' for p in per)}、区画の平均（/N）"
          f"{' / '.join(f'{m:.2f}' for m in mean)}、片方の端に 3/4 以上 {end75:.2f}")
