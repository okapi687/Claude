# 砂時計（論文1 の Hourglass Condition）

論文1 の (d) Hourglass Condition（式(10a)(10b)、図16〜19）を実装して、論文3（カニ時計）・論文1 の図と比べて検証するフォルダ。決まりは `CLAUDE.md`、計画（これまでの計画と今後の計画）は `計画.md`、作業の記録は `開発メモ.md`。新しい作業は `計画.md` に計画を書いてから実行する（12/6 に決めた）。

## フォルダの中身（12/6 に整理した）

| 場所 | 中身 |
|---|---|
| `計画.md` | これまでの計画（砂1〜砂9）と今後の計画（砂10〜）。目標・一覧・計画ごとの目的・やったこと・結果 |
| `model/hourglass_paper1.py` | **論文1版**：論文1 の今の一番よい版（CrabBestPaper1）＋砂時計（CrabHourglassPaper1）＋測る関数。`py -3.14 model/hourglass_paper1.py` で元のモデルと同じか確かめられる |
| `model/hourglass_paper2.py` | **論文2版**：論文2 のベストの設定（`研究/model/MAM_basic_paper2_best.py` の SoldierCrabSwarm_paper2_best を import、12/7 から）＋砂時計（CrabHourglassPaper2、B の読み方）＋測る関数。`py -3.14 model/hourglass_paper2.py` で元のモデル・12/6 までの `old/hourglass_B.py` と同じか確かめられる |
| `paper/` | 参考にする元論文：`1_robustSwarmOfSoldierCrabs.pdf`（論文1）、`2_emergenceOfACoherentAndCohesiveSwarm.pdf`・`2_Appendix.pdf`（論文2、`研究/paper/` からのコピー）、`3_crabsHourglass.pdf`（論文3）。`論文1の図/` は PDF から取り出した論文1 の図16〜19 |
| `検証/` | 検証のメモ。`00_論文の砂時計.md`（論文に書いてあること・決めたこと）、`01`〜`17`（日付順の検証） |
| `scripts/` | 計算と図を作るスクリプト（どれも `研究/砂時計/` で `py -3.14 scripts/<名前>.py`） |
| `data/`・`fig/` | スクリプトの結果と図 |
| `報告資料/` | まとめのスライド（`2026-12-07_砂時計の検証.pptx`、砂1〜砂20）と、それを作る `make_slides.py`（python-pptx が要る）・切り出した図 `img/` |
| `old/` | 12/3〜12/6 に使っていた `crab_best.py`（論文2版のもと）・`hourglass_B.py`。今は `model/hourglass_paper2.py` に同じ内容がある。比べるために残している |

## 検証のメモ（`検証/`）

| ファイル | 計画 | 内容 | 主なスクリプト |
|---|---|---|---|
| `00_論文の砂時計.md` | 砂1・砂2 | 論文3・論文1 に書いてある砂時計の性質、論文に書いていないので決めたこと | — |
| `01_Bの振動.md` | 砂3・砂4 | 論文2版（B）で b と b+π の選び方を変えて、振動しているかを見た（12/3） | `oscillation_B.py`・`movie_B.py` |
| `02_群れができない理由.md` | 砂5 | 論文2版で群れが割れる理由（12/3） | `oscillation_B.py --init swarm` |
| `03_近くの向きで選ぶ.md` | 砂6 | 論文2版・neighbor（近くの個体の移動の平均の向きで選ぶ）（12/5） | `oscillation_B.py --dirs`・`neighbor_check.py` |
| `04_論文1の図との比較.md` | 砂7 | 論文1 の図18・19 を取り出して比べた。容器 30×15・N=40・周期 約 230（12/6） | `extract_paper1_figs.py`・`compare_paper1_fig.py` |
| `05_論文の容器で条件を変える.md` | 砂8 | 論文2版・容器 30×15 で P・α・L を変えた（12/6） | `sweep_paper_arena.py` |
| `06_論文1版と論文2版.md` | 砂9 | 論文1版を作って論文2版と比べた（12/6） | `compare_paper1_paper2.py` |
| `07_θ速度一致で留まる時間.md` | 砂10 | 論文1版・θ で速度一致・random で R_M・R_W・P・α を1つずつ変えた。往復の回数で周期を数えると論文に近い（12/7） | `plan10_theta_random.py` |
| `08_RM2の組み合わせ.md` | 砂16 | R_M=2 に P=30・α=0.5 を組み合わせた。大きくは変わらず、砂12 には R_M=2・α=0.5 を使う（12/7） | `plan16_combine.py` |
| `09_不規則さの理由.md` | 砂17 | 往復が不規則なのは「塊で端に詰まる時期」と「分かれて行き来する時期」の入れ替わり。式(10a) を N_W に入ったときだけ引く once を足した（12/7） | `plan17_irregular.py` |
| `10_onceで周期を戻す.md` | 砂18 | once で R_M=3・α=0.4 に戻しても、規則的なまま往復は遅くならない（遅くすると端で詰まる）。砂12 には random・R_M=2・α=0.5 を使う（12/7） | `plan18_once.py` |
| `11_群れの大きさ.md` | 砂12 | N=1〜40 を論文3 と同じ測り方で比べた。群れが大きいほど規則的、は出ない。1 匹でも往復する（12/7） | `plan12_group_size.py` |
| `12_1匹の往復.md` | 砂19 | 1 匹の往復は壁沿いの処理が作る。random の 1 匹は壁沿いのランダムウォークに近く、論文3 の小さい群れと矛盾しない（12/7） | `plan19_single.py` |
| `13_回る向き.md` | 砂13 | random・once では群れは回らない。nearest だけ壁沿いに回り続け、1 万ステップ以上に1回くらい回る向きが入れ替わる（12/7） | `plan13_rotation.py` |
| `14_weighted.md` | 砂11 | 論文1版に weighted を足した。群れが塊のまま一斉に移るが端に留まりすぎる。nearest は速く回りすぎる。基本は random のまま（12/7） | `plan11_weighted.py` |
| `15_nearestの群れの大きさ.md` | 砂20 | nearest はどの N でも規則的に往復する（1 匹でも）。random・nearest のどちらでも論文3 の N による違いは出ない（12/7） | `plan20_nearest_size.py` |
| `16_先生に確認したいこと.md` | 砂14 | 砂時計について先生に確認したいこと 6 つの案（Rd の引き方、速度一致、図18・19 のパラメータ、N による違い、1 ステップの秒、dual neighborhood）（12/7） | — |
| `17_往復の回数で数え直す.md` | 砂15 | 砂8・砂9 を往復の回数で数え直した。論文2版 random は周期だけ近く群れが端に集まらない。一番近いのは今の基本の設定（12/7） | `plan15_recount.py` |

12/5 までのメモに出てくる `crab_best.py`・`hourglass_B.py`・`CrabHourglassB` は今は `old/` にあり、同じものが `model/hourglass_paper2.py`（`CrabBestPaper2`・`CrabHourglassPaper2`）にある。`fig/paper1_original_*` は `paper/論文1の図/` に移した。
