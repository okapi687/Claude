"""端末ごとに1回だけ実行する Git の設定（12/11）。リポジトリのどこからでも：py -3.14 研究/tools/setup_git.py

1. nbstrip フィルタを登録する（.gitattributes で指定したノートブックの出力を、Git に入れるときに消す）
2. `git nb` コマンドを登録する（MAM_valid.ipynb の変更を、定型のコミットメッセージでコミットして push する。中身は nb_commit.py）
3. 前に使っていた skip-worktree（12/11 の最初の版）が残っていたら外す
設定はこのリポジトリの .git/config にだけ書く（ほかのリポジトリには影響しない）。
"""
import subprocess
from pathlib import Path

ROOT = Path(subprocess.run(["git", "rev-parse", "--show-toplevel"], capture_output=True, text=True, check=True).stdout.strip())
NB = "研究/MAM_valid.ipynb"


def git(*args):
    return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True)


git("config", "filter.nbstrip.clean", "py -3.14 研究/tools/nbstrip.py")
git("config", "filter.nbstrip.required", "false")
git("config", "alias.nb", "!py -3.14 研究/tools/nb_commit.py")
git("update-index", "--no-skip-worktree", NB)
git("add", "--renormalize", NB)          # 出力だけの違いを差分として数えないように、今の状態で取り込み直す
git("reset", "-q", NB)                   # ステージはしない（取り込み直しの結果だけ残す）
print("設定しました：")
print("  filter.nbstrip.clean =", git("config", "filter.nbstrip.clean").stdout.strip())
print("  alias.nb             =", git("config", "alias.nb").stdout.strip())
print("確かめ方：git status で、MAM_valid.ipynb を実行しただけなら変更が出ないこと")
