"""MAM_valid.ipynb の変更（セルのコードだけ。出力は nbstrip フィルタで消える）を、定型のコミットメッセージでコミットして push する（12/11）。
setup_git.py で `git nb` として登録してある。

使い方（リポジトリのどこからでも）
    git nb                     1行目は自動（「ノート：MAM_valid のセルを更新（変更 2）」など）
    git nb "α=0.5 の動画を足した"   1行目を「ノート：α=0.5 の動画を足した」にする
    git nb --dry               コミットせず、メッセージだけ表示する

コミットメッセージの形（CLAUDE.md の決まり：日本語、1行目に何をしたか、そのあとに箇条書き）
    ノート：<何をしたか>
    <空行>
    - 変更：[4] # モデルを動かして、位置の履歴を取る
    - 追加：[7] trail_mp4(hist, swarm, tail=30)
    - 削除：[9] # 古いセル
    （git nb で作成。研究/MAM_valid.ipynb のセルの変更だけ。出力は入れていない）
[n] はノートブックの上から何番目のセルか（0 から）。セルの最初の行（空でない行）を書く。

手順：git pull → 変更があるか確かめる → MAM_valid.ipynb だけを add → commit → push。ほかのファイルはコミットしない。
pull でぶつかったときは止まるので、Claude かユーザーが直す。
"""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(subprocess.run(["git", "rev-parse", "--show-toplevel"], capture_output=True, text=True, check=True).stdout.strip())
NB = "研究/MAM_valid.ipynb"
sys.path.insert(0, str(ROOT / "研究" / "tools"))
from nbstrip import strip  # noqa: E402


def git(*args, check=False):
    r = subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True)
    if check and r.returncode != 0:
        sys.stderr.write(r.stderr.decode("utf-8", "replace"))
        sys.exit(f"git {' '.join(args)} が失敗しました。")
    return r


def cells(raw):
    nb = json.loads(raw.decode("utf-8")) if raw else {"cells": []}
    out = []
    for i, c in enumerate(nb["cells"]):
        src = "".join(c.get("source", []))
        first = next((l.strip() for l in src.splitlines() if l.strip()), "（空のセル）")
        out.append((c.get("id") or f"#{i}", i, src, first[:50]))
    return out


def describe(old, new):
    o = {k: (i, s, f) for k, i, s, f in old}
    n = {k: (i, s, f) for k, i, s, f in new}
    lines, cnt = [], {"変更": 0, "追加": 0, "削除": 0}
    for k, i, s, f in new:
        if k not in o:
            lines.append(f"- 追加：[{i}] {f}"); cnt["追加"] += 1
        elif o[k][1] != s:
            lines.append(f"- 変更：[{i}] {f}"); cnt["変更"] += 1
    for k, i, s, f in old:
        if k not in n:
            lines.append(f"- 削除：[{i}] {f}"); cnt["削除"] += 1
    if not lines and [k for k, *_ in old] != [k for k, *_ in new]:
        lines.append("- セルの順番を変えた")
    return lines, cnt


def main():
    args = [a for a in sys.argv[1:] if a != "--dry"]
    dry = "--dry" in sys.argv[1:]
    if not dry:
        r = git("pull", "-q")
        if r.returncode != 0:
            sys.stderr.write(r.stderr.decode("utf-8", "replace"))
            sys.exit("git pull でぶつかりました。直してからもう一度 git nb を実行してください。")
    head = git("show", f"HEAD:{NB}").stdout
    now = strip((ROOT / NB).read_bytes())
    if strip(head) == now if head else False:
        print("MAM_valid.ipynb のセルに変更はありません（出力だけの変更は Git に入れません）。")
        return
    lines, cnt = describe(cells(strip(head) if head else b""), cells(now))
    if args:
        title = "ノート：" + " ".join(args)
    else:
        title = "ノート：MAM_valid のセルを更新（" + "・".join(f"{k} {v}" for k, v in cnt.items() if v) + "）"
    msg = "\n".join([title, ""] + lines + ["（git nb で作成。研究/MAM_valid.ipynb のセルの変更だけ。出力は入れていない）"])
    print(msg)
    if dry:
        return
    git("add", NB, check=True)
    git("commit", "-q", "-m", msg, "--", NB, check=True)
    r = git("push")
    if r.returncode != 0:
        sys.stderr.write(r.stderr.decode("utf-8", "replace"))
        sys.exit("コミットはしましたが、push に失敗しました。あとで git push してください。")
    print("コミットして push しました。")


if __name__ == "__main__":
    main()
