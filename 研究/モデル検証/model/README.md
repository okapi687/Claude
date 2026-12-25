# model：モデルの一覧

試した版をすべて残している。**新しく使うのは「今使うもの」だけ。** 古い版はノートブック（`MAM_valid.ipynb`・`MAM_test.ipynb`）やスクリプトが読み込むので、移動・削除・書き換えをしない。
カニ時計のモデルは `研究/カニ時計/model/` にある。

## 今使うもの

| ファイル | クラス | 中身 |
|---|---|---|
| `MAM_basic_paper2_best.py` | `SoldierCrabSwarm_paper2_best` | **論文2 の最終版**（12/12 に評価を終えた。書き換えない）。カニ時計のモデルのもと |
| `MAM_paper1.py` | `CrabSwarmPaper1` | **論文1**。先生の答え待ち。設定は引数と `PRESETS` で選ぶ（今の一番よい設定は `モデル実装.md` の5章） |
| `MAM_paper2.py` | `CrabSwarmPaper2` | 論文2 の、読み方を切り替えられる版。`PRESETS["best"]` が最終版と同じ軌跡 |
| `MAM_support.py` | `SwarmVisualizer` | アニメーションやスナップショットを作る |

## 途中の版（新しい順）

| ファイル | クラス |
|---|---|
| `MAM_basic_v1.py` | `SoldierCrabSwarm_v1`（論文1・論文2 を1つにまとめた版。`MAM_paper1.py`・`MAM_paper2.py` のもと） |
| `MAM_basic_ex_v2.py` | `SoldierCrabSwarm_ex_v2`（論文1。分ける前の最新版） |
| `MAM_basic_ex_fix.py` | `SoldierCrabSwarm_ex_fix`（論文1） |
| `MAM_basic_Murakami.py` | `SoldierCrabSwarm_Murakami`（論文2。付録の式(1)〜(13)どおり。分ける前の最新版） |
| `MAM_basic_ex.py` | `SoldierCrabSwarm_ex` |
| `MAM_basic_noVM.py`・`MAM_basic_mix.py`・`MAM_noVM.py` | 速度一致なしを試した版 |
| `MAM_basic_step*.py`（10個） | 処理を1ステップずつに分けて試した版（人気度の数え方・再計算、速度一致のあり・なしなど） |
