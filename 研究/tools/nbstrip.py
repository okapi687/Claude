"""Git の clean フィルタ：ノートブックから実行結果（出力・実行番号）を消して標準出力に書く（12/11）。
手元のファイルはそのまま（出力つき）で、Git に入る中身だけが軽くなる。セルのコードの変更は今までどおり Git で管理される。
.gitattributes で対象のノートブック（研究/MAM_valid.ipynb）を指定し、端末ごとに1回 `py -3.14 研究/tools/setup_git.py` で登録する。
単体でも使える：py -3.14 研究/tools/nbstrip.py < 入力.ipynb > 出力.ipynb
"""
import json
import sys


def strip(raw: bytes) -> bytes:
    nb = json.loads(raw.decode("utf-8"))
    for c in nb.get("cells", []):
        if c.get("cell_type") == "code":
            c["outputs"] = []
            c["execution_count"] = None
        md = c.get("metadata", {})
        for k in ("execution", "collapsed", "scrolled"):      # 実行するたびに変わるメタデータ
            md.pop(k, None)
    out = json.dumps(nb, indent=1, ensure_ascii=False)
    return (out + "\n").encode("utf-8")


if __name__ == "__main__":
    data = sys.stdin.buffer.read()
    try:
        sys.stdout.buffer.write(strip(data))
    except Exception:                                          # 壊れた JSON などはそのまま通す（Git を止めない）
        sys.stdout.buffer.write(data)
