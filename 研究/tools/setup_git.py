"""端末ごとに1回だけ実行する Git の設定（12/11）。リポジトリのどこからでも：py -3.14 研究/tools/setup_git.py

1. `git nb` コマンドを登録する（MAM_valid.ipynb を、出力も含めて定型のコミットメッセージでコミットして push する。中身は nb_commit.py）
2. コミットメッセージのテンプレート（研究/tools/コミットメッセージ.txt）を登録する。
   `git commit`（-m なし）で開くエディタに、テンプレートが最初から入る
3. 12/11 に一時的に使っていた設定（出力を消す nbstrip フィルタ、skip-worktree）が残っていたら外す
設定はこのリポジトリの .git/config にだけ書く（ほかのリポジトリには影響しない）。
"""
import subprocess
from pathlib import Path

ROOT = Path(subprocess.run(["git", "rev-parse", "--show-toplevel"], capture_output=True, text=True, check=True).stdout.strip())


def git(*args):
    return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True, encoding="utf-8")


git("config", "alias.nb", "!py -3.14 研究/tools/nb_commit.py")
git("config", "commit.template", "研究/tools/コミットメッセージ.txt")
git("config", "--unset", "filter.nbstrip.clean")
git("config", "--unset", "filter.nbstrip.required")
git("update-index", "--no-skip-worktree", "研究/MAM_valid.ipynb")
print("設定しました：")
print("  alias.nb        =", git("config", "alias.nb").stdout.strip())
print("  commit.template =", git("config", "commit.template").stdout.strip())
