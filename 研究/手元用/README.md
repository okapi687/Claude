# 手元用

ユーザーの手元の元の研究フォルダ（Program/Research）に、手作業で移して使うものを置くフォルダ（12/19 に作った）。
Claude は元のフォルダを変更しない・読まない（研究/CLAUDE.md）。手元向けのものは、すべてここに作る。
中のフォルダの形は、元のフォルダと同じにしてある（`Data/` は元のフォルダの `Data/` に当たる）。

## 中身と移し先

| ここにあるもの | 移し先（元のフォルダの中） | 中身 |
|---|---|---|
| `MAM_basic_valid_論文2図3bc.ipynb` | `MAM_basic_valid.ipynb` の「論文2　図3bcの再現」の節に、セルを写す | 論文2 図3b,c を 30 シードで描くセル（インポート・関数定義・計算・描く）。12/14 に元のノートブックに入れたものと同じ |
| `Data/paper2_fig3bc.csv` | `Data/paper2_fig3bc.csv` | 論文の図3b,c の線（PDF の図を読み取ったもの）。ノートブックの黒い線に使う |
| `Data/output/fig3bc_SoldierCrabSwarm_noVM_best_P10a0.1_P40a0.2_P40a0.5_T1500_30seeds.npz` | `Data/output/` | 30 シードの計算結果。これがあると、ノートブックの計算のセルは読むだけになる（無ければ 9 分ほどかけて計算する） |
| `Data/output/fig3bc_30seeds_smooth10.png` | `Data/output/` | 描いた図（10 ステップの移動平均、帯と論文の線あり） |
| `検証メモ_2026-11-18〜2026-12-14.pdf` | いちばん上 | いつ何を試したかの記録（図10枚）。読むだけの写し（12/25） |
| `研究/モデル実装.pdf`（このフォルダの1つ上にある） | いちばん上 | 今の結論と、残っている問題点。読むだけの写し（12/25） |

- PDF の元の原稿は ClaudeCode の `研究/検証メモ_….md`・`研究/モデル実装.md`。直すときは原稿を直し、`研究/` で `py -3.14 検証/report_scripts/共通/make_model_pdf.py` を動かして作り直し、移し直す
- npz と png は Git に入れていない（`研究/出力/` と同じ扱い）。この端末にだけある
- npz は、ClaudeCode の `研究/出力/図3bc_paper2_best_T1500_30シード.npz`（`SoldierCrabSwarm_paper2_best` で計算）を、手元のファイル名とキーに直したもの。手元の `SoldierCrabSwarm_noVM_best` と同じ軌跡になることは 12/14 にシード 0 で確かめた
- ノートブックは `from Model.MAM_basic_noVM import SoldierCrabSwarm_noVM_best` を使うので、ClaudeCode の中では動かない。元のフォルダに移してから実行する

## 元のフォルダの README.md に足すとよい行（任意）

ファイル構成の `- MAM_valid.ipynb：モデル検証用のプログラム` の下に：

```
- 開発メモ.md：9/19〜11/9 の日付ごとのメモ
```

PDF を置いたら、上の行のあとに：

```
- モデル実装.pdf：これまでの検証の結論と、残っている問題点
- 検証メモ_2026-11-18〜2026-12-14.pdf：ClaudeCode でやった検証（11/18〜12/14）の日付ごとの記録
```
