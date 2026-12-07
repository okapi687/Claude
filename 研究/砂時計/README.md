# 砂時計（論文1 の Hourglass Condition）

論文1 の (d) Hourglass Condition（式(10a)(10b)、図16〜19）を実装して、論文3（カニ時計）・論文1 の図と比べて検証するフォルダ。決まりは `CLAUDE.md`、計画（これまでの計画と今後の計画）は `計画.md`、作業の記録は `開発メモ.md`。新しい作業は `計画.md` に計画を書いてから実行する（12/6 に決めた）。

## フォルダの中身（12/6 に整理した）

| 場所 | 中身 |
|---|---|
| `計画.md` | これまでの計画（砂1〜砂9）と今後の計画（砂10〜）。目標・一覧・計画ごとの目的・やったこと・結果 |
| `model/hourglass_paper1.py` | **論文1版**：論文1 の今の一番よい版（CrabBestPaper1）＋砂時計（CrabHourglassPaper1）＋測る関数。`py -3.14 model/hourglass_paper1.py` で元のモデルと同じか確かめられる |
| `model/hourglass_paper2.py` | **論文2版**：論文2 のベストの設定（`研究/model/MAM_basic_paper2_best.py` の SoldierCrabSwarm_paper2_best を import、12/7 から）＋砂時計（CrabHourglassPaper2、B の読み方）＋測る関数。`py -3.14 model/hourglass_paper2.py` で元のモデル・12/6 までの `old/hourglass_B.py` と同じか確かめられる |
| `paper/` | 参考にする元論文：`1_robustSwarmOfSoldierCrabs.pdf`（論文1）、`2_emergenceOfACoherentAndCohesiveSwarm.pdf`・`2_Appendix.pdf`（論文2、`研究/paper/` からのコピー）、`3_crabsHourglass.pdf`（論文3）。`論文1の図/` は PDF から取り出した論文1 の図16〜19 |
| `検証/` | 検証のメモ。`00_論文の砂時計.md`（論文に書いてあること・決めたこと）、`01`〜`05`（テーマごとの検証。12/7 に 18 個のメモを 6 個にまとめた） |
| `scripts/` | 計算と図を作るスクリプト（どれも `研究/砂時計/` で `py -3.14 scripts/<名前>.py`） |
| `data/`・`fig/` | スクリプトの結果と図 |
| `報告資料/` | まとめのスライド（`2026-12-07_砂時計の検証.pptx`、砂1〜砂20）と、それを作る `make_slides.py`（python-pptx が要る）・切り出した図 `img/` |
| `old/` | 12/3〜12/6 に使っていた `crab_best.py`（論文2版のもと）・`hourglass_B.py`。今は `model/hourglass_paper2.py` に同じ内容がある。比べるために残している |

## 検証のメモ（`検証/`、12/7 にテーマごとにまとめた）

| ファイル | 節 | 計画 | 内容 | 主なスクリプト |
|---|---|---|---|---|
| `00_論文の砂時計.md` | 1〜4 | 砂1・砂2 | 論文3・論文1 に書いてある砂時計の性質、論文に書いていないので決めたこと | — |
| | 5 | 砂14 | 先生に確認したいこと 6 つの案（Rd の引き方、速度一致、図18・19 のパラメータ、N による違い、1 ステップの秒、dual neighborhood） | — |
| `01_論文2版.md` | 1 | 砂3・砂4 | 論文2版（B）で b と b+π の選び方を変えて、振動しているかを見た | `oscillation_B.py`・`movie_B.py` |
| | 2 | 砂5 | 論文2版で群れが割れる理由 | `oscillation_B.py --init swarm` |
| | 3 | 砂6 | neighbor（近くの個体の移動の平均の向きで選ぶ） | `oscillation_B.py --dirs`・`neighbor_check.py` |
| | 4 | 砂8 | 容器 30×15 で P・α・L を変えた | `sweep_paper_arena.py` |
| `02_論文1の図と論文1版.md` | 1 | 砂7 | 論文1 の図18・19 を取り出して比べた。容器 30×15・N=40・周期 約 230 | `extract_paper1_figs.py`・`compare_paper1_fig.py` |
| | 2 | 砂9 | 論文1版を作って論文2版と比べた | `compare_paper1_paper2.py` |
| | 3 | 砂15 | 砂8・砂9 を往復の回数で数え直した。一番近いのは今の基本の設定 | `plan15_recount.py` |
| `03_論文1版の往復.md` | 1 | 砂10 | θ で速度一致・random で R_M・R_W・P・α を1つずつ変えた。往復の回数で数えると周期は論文に近い | `plan10_theta_random.py` |
| | 2 | 砂16 | R_M=2 に P=30・α=0.5 を組み合わせた。基本は R_M=2・α=0.5 | `plan16_combine.py` |
| | 3 | 砂17 | 往復が不規則な理由（塊で端に詰まる時期と分かれて行き来する時期）。once を足した | `plan17_irregular.py` |
| | 4 | 砂18 | once で遅くしようとすると端で詰まる。基本は random のまま | `plan18_once.py` |
| `04_選び方と回り方.md` | 1 | 砂11 | weighted は塊のまま移るが端に留まりすぎ、nearest は速すぎる | `plan11_weighted.py` |
| | 2 | 砂13 | 群れが回るのは nearest だけ。回る向きはめったに入れ替わらない | `plan13_rotation.py` |
| `05_群れの大きさ.md` | 1 | 砂12 | N=1〜40 を論文3 と同じ測り方で比べた。群れが大きいほど規則的、は出ない | `plan12_group_size.py` |
| | 2 | 砂19 | 1 匹の往復は壁沿いの処理が作る。random の 1 匹はランダムウォークに近い | `plan19_single.py` |
| | 3 | 砂20 | nearest はどの N でも規則的に往復する | `plan20_nearest_size.py` |

新しい検証の結果は、合うテーマのファイルに節を足して書く（合うものがなければ `06_….md` を作る）。1ファイル 250 行くらいまで。

### 12/7 より前のメモの番号との対応

古いコミットや `data/` の中の説明に出てくる番号は、次のとおり読み替える。

| 前の番号 | 今の場所 | 前の番号 | 今の場所 |
|---|---|---|---|
| 01 | `01_論文2版.md` 1 節 | 10 | `03_論文1版の往復.md` 4 節 |
| 02 | `01_論文2版.md` 2 節 | 11 | `05_群れの大きさ.md` 1 節 |
| 03 | `01_論文2版.md` 3 節 | 12 | `05_群れの大きさ.md` 2 節 |
| 04 | `02_論文1の図と論文1版.md` 1 節 | 13 | `04_選び方と回り方.md` 2 節 |
| 05 | `01_論文2版.md` 4 節 | 14 | `04_選び方と回り方.md` 1 節 |
| 06 | `02_論文1の図と論文1版.md` 2 節 | 15 | `05_群れの大きさ.md` 3 節 |
| 07 | `03_論文1版の往復.md` 1 節 | 16 | `00_論文の砂時計.md` 5 節 |
| 08 | `03_論文1版の往復.md` 2 節 | 17 | `02_論文1の図と論文1版.md` 3 節 |
| 09 | `03_論文1版の往復.md` 3 節 | | |

12/5 までのメモに出てくる `crab_best.py`・`hourglass_B.py`・`CrabHourglassB` は今は `old/` にあり、同じものが `model/hourglass_paper2.py`（`CrabBestPaper2`・`CrabHourglassPaper2`）にある。`fig/paper1_original_*` は `paper/論文1の図/` に移した。
