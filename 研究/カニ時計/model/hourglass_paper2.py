"""
hourglass_paper2.py — 論文2版のカニ時計のモデル（12/6 にまとめ直した）

論文2 のベストの設定の相互予期モデル（`研究/モデル検証/model/MAM_basic_paper2_best.py` の SoldierCrabSwarm_paper2_best、トーラス）に、
論文1 の (d) Hourglass Condition（式(10a)(10b)）を足したカニ時計のモデル（CrabHourglassPaper2）と、測る関数をまとめたもの。
12/3〜12/6 の `crab_best.py`（CrabBest）と `hourglass_B.py`（CrabHourglassB）をもとにした（`old/` に残してある）。
12/7 に、もとにするモデルをこのファイルの中のコピー（CrabBestPaper2）から `研究/モデル検証/model/MAM_basic_paper2_best.py` の import に変えた。
同じ引数・同じ seed なら、SoldierCrabSwarm_paper2_best は CrabSwarmPaper2(**PRESETS["best"]) と、CrabHourglassPaper2 は
CrabHourglassB と同じ軌跡になる（確かめ方：`研究/カニ時計/` で  py -3.14 model/hourglass_paper2.py ）。

■ もとにするモデル（SoldierCrabSwarm_paper2_best）：論文2 のベストの設定
  `研究/モデル検証/model/MAM_paper2.py` の CrabSwarmPaper2 から、PRESETS["best"]（alpha_scale=2, int_mode="round"）で使う処理だけを
  取り出したもの。付録の文面と違うのは2つだけ（先生の答え（11/24）：論文に合うならそれで進めてよい）
    - ξ の範囲を [-2απ, 2απ] にする（α 2倍。論文2 p.4「α=0.5 でほぼ全方向」に合わせた読み方。付録の式(3)は [-απ, απ]）
    - Int を四捨五入（round）にする。文面（X ≤ x < X+1）は floor だが、floor だと遷移が平均 (−0.5, −0.5) ずれる
  流れ図どおりのサイト中心の相互予期（計画R）は、先生に確認中の候補なので既定には入れていない。
  12/8（砂30）に、カニ時計のほうにだけ update="flow" で選べるようにした（下の「更新の順番」）。
  1ステップの流れ（付録の式(1)〜(13)。速度一致はない）
    可能的遷移（式(1)〜(3)） → 人気度（式(4)(5)、1個体1サイト1票） → 相互予期（式(6)〜(9)） → 追従（式(10)）
    → 自由移動（式(11)） → 基本ベクトルを自分の移動で更新（式(12)(13)、q = V_u + ω·v_u）
  論文2 の図3 の3つの条件（CONDITIONS）：青 P=10, α=0.1 ／ 赤 P=40, α=0.2 ／ 緑 P=40, α=0.5

■ カニ時計（CrabHourglassPaper2）：B の読み方（既定）と A の読み方（wall_mode="A"、12/7 の砂23）
  論文1 の式(10a)(10b) は「θ を壁の接線の向きにしてから速度一致」だが、論文2 のモデルには速度一致がないので、
  B：壁の近くの個体は式(13) の v_u の代わりに接線の単位ベクトルを使う（q = V_u + ω·接線）。
  A：全員を式(13) で更新したあと、壁の近くの個体の θ を b か b+π に上書きする（式(10a) の「θ = Rd{b, b+π}」をそのまま θ に入れる）。
     weighted・nearest で比べる「今の向き」は、式(13) で更新したあとの θ。
  論文の記述と実装の対応
  - 「w(x,y)=1 なら壁。個体は w=0 のサイトにしか入れない」
      → 壁のサイトは occupancy を -2 にしておく。相互予期・追従・自由移動はどれも「空き（-1）」のサイトにしか動かない
  - 「壁のサイトごとに接線の向き θw(x,y) を決める」
      → 容器は両端が半円の細長い形。壁のサイトから容器の中心線（線分）に下ろした向きに垂直な向きを θw にする
  - 式(10b)「近傍 N_W の中で一番近い壁サイトの θw を b とする（同じ距離なら Rd で1つ）」
      → N_W は自分から距離 R_W 以内（ユークリッド距離）のサイト
  - 式(10a)「θ = Rd{b, b+π}」：b と b+π のどちらにするか（wall_dir）
      "random"   : 毎ステップ 1/2 ずつ（式(10a) の文面どおり）
      "weighted" : 今の基本ベクトルの向きに近いほうが選ばれやすいランダム（b を確率 (1+cosΔ)/2）
      "nearest"  : 今の基本ベクトルの向きに近いほうを必ず選ぶ
      "neighbor" : 近く（論文1 の速度一致近傍と同じ半径 R_M の正方形、自分を含む）の個体の直前の移動の平均の向きに
                   近いほうを選ぶ（12/5。論文1 の「そのあと速度一致」で近くとそろう役を、選び方に入れたもの）
      "once"     : N_W に入ったステップで 1/2 ずつ決めて、N_W にいる間は同じほう（b か b+π）を使う
                   （12/7、砂22。論文1版の once と同じ。式(10a) の Rd をいつ引くかは文面に書いていない）
      "none"     : 比べる用。壁の接線を使わない（壁は入れないだけ）
  論文に書いていないので仮に決めた値（どれも引数で変えられる）
  - 容器：長さ arena_len=30・幅 arena_w=15、N=40（12/6 に論文1 の図18・19 に合わせた。12/5 までは 90×15・N=60）
  - R_W=2、初期配置は容器の中にランダム（init="random"）。"enclosure"（真ん中の囲いで群れを作ってから放す）、
    "swarm"（トーラスで作った群れを容器の真ん中に移す）もある
  更新の順番（update、12/8 の砂30）
    "seq"  : 既定。もとにするモデルと同じ（ランダムな順に1体ずつ、自分の遷移先で一番人気のサイトへ）
    "flow" : 論文2 本文の図2（流れ図）どおり。`研究/モデル検証/検証/report_scripts/planR_flowchart.py` の Flow の
             ma_mode="site"・follow_mode="site"・free_mode="vector"（site_tie・ma_pick は "angle"）と同じ処理を写したもの。
             相互予期：まだ取られていない空きサイトのうち人気度（ステップの最初に数えたもの）が一番高いサイトに、
               そこへの遷移の向きが基本ベクトルに一番近い個体が入る（同じ人気度のサイトは、その角度が小さいサイトから）。
               人気度 ≥ c のサイトがなくなるまでくり返す（「人気度が1より大きいサイトはあるか？」のループ）
             追従：wanderer が空けたサイトごとに、そこへ遷移を向けている個体からランダムに1体
             自由移動：空いているサイトへの遷移の中から1本をランダムに選ぶ
  場はトーラスではない。容器のまわりに L より厚い壁を置くので、遷移が場の端をまたぐことはない。

使い方
    import sys; sys.path.insert(0, "model")       # 研究/カニ時計/ から
    from hourglass_paper2 import CrabHourglassPaper2, CONDITIONS, region_counts
    m = CrabHourglassPaper2(seed=0, wall_dir="neighbor", **CONDITIONS["赤"])
    hist = m.run(2000, record_history=True)
    決めた設定（12/25、砂27）で動かすときは  from hourglass_paper2 import FINAL;  m = CrabHourglassPaper2(seed=0, **FINAL)
"""
import collections
import heapq
import sys
from pathlib import Path

import numpy as np

# もとにするモデルは 研究/モデル検証/model/MAM_basic_paper2_best.py をそのまま使う（12/7。それまではこのファイルの中にコピーがあった）。
# 研究/モデル検証/model をパスに足して、ファイル名で読み込む（研究/カニ時計/model と名前がぶつからないように "model." を付けない）
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "モデル検証" / "model"))
from MAM_basic_paper2_best import SoldierCrabSwarm_paper2_best, CONDITIONS, COLORS  # noqa: E402,F401

# CrabSwarmPaper2 に渡すと同じモデルになる設定（MAM_paper2.PRESETS["best"] と同じ）
BEST = dict(alpha_scale=2, int_mode="round")

# カニ時計の決めた設定（12/25、砂27）：緑・L=4・A（式(13) のあとで θ を接線に上書き）・weighted。容器 30×15・N=40・R_W=2・seq は既定値のまま。
# クラスの既定値（B・random）は、今までのスクリプトの結果が変わらないように残してある。使うときは CrabHourglassPaper2(seed=0, **FINAL)
FINAL = dict(L=4.0, wall_mode="A", wall_dir="weighted", **CONDITIONS["緑"])


# ======================================================================
# カニ時計
# ======================================================================

class CrabHourglassPaper2(SoldierCrabSwarm_paper2_best):
    """
    論文2版のカニ時計のモデル（B の読み方）。SoldierCrabSwarm_paper2_best の引数（N, L, P, alpha, c, omega, seed）に加えて：

    arena_len : int, default 30     容器の中の長さ（x 方向、両端の半円を含む。12/5 までの既定は 90）
    arena_w : int, default 15       容器の中の幅（y 方向）
    R_W : float, default 2          壁を見る近傍 N_W の半径（ユークリッド距離）
    wall_dir : {"random", "weighted", "nearest", "neighbor", "once", "none"}, default "random"
        b と b+π のどちらを選ぶか。"random" は式(10a) の文面どおり毎ステップ 1/2 ずつ、
        "weighted" は今の向きに近いほうが選ばれやすいランダム、"nearest" は近いほうを必ず選ぶ、
        "neighbor" は近く（半径 R_M の正方形、自分を含む）の個体の移動の平均の向きに近いほうを選ぶ。
        "once" は N_W に入ったステップで 1/2 ずつ決めて、N_W にいる間は同じほう（b か b+π）を使う（12/7）。
        "none" は比べるための版で、壁の接線を使わない（壁は入れないだけ。式(10a)(10b) なし）
    init : {"random", "enclosure"}, default "random"
        初期配置。"random" は容器の中にランダム。"enclosure" は容器の真ん中の円い囲い（直径＝容器の幅）の中に
        ランダムに置き、囲いの中で settle ステップ動かして群れを作ってから囲いを外す（論文3 3.1節の手順）。
        囲いの壁でも式(10a)(10b) を使う。囲いを外した時点を t=0 にする。
        "swarm" は、壁のないトーラス（50×50）で settle ステップ動かして群れを作り、進む向きが容器の長い向きに
        なるように回して容器の真ん中に置く（「群れができたところから」始める。論文にはない手順）
    settle : int or None            群れを作るステップ数。None なら enclosure 300、swarm 1000
    R_M : int, default 3            wall_dir="neighbor" で平均を取る近傍の半径（論文1 の速度一致近傍 N_M と同じ既定値）
    wall_mode : {"B", "A"}, default "B"
        式(10a)(10b) を式(13) とどう組み合わせるか。"B" は式(13) の v_u の代わりに接線を使う（12/3〜）。
        "A" は式(13) のあとで θ を b か b+π に上書きする（12/7、砂23）
    update : {"seq", "flow"}, default "seq"
        更新の順番。"seq" はもとにするモデルと同じ。"flow" は論文2 の流れ図どおり（12/8、砂30。モジュールの説明を参照）
    c_up : int or None, default None
        容器の中央の区画（長さの 1/3〜2/3）を、論文1 の水たまりの区域 Up とみなし、式(9) ζ ≥ c_up を使う（12/19、砂35）。
        中央の区画のサイトは、人気度が c_up に届かなければ相互予期の行き先にしない（人気度を 0 として扱う）。
        論文3 の仮説（端での凝集が一斉移動の契機）と論文1 の水たまりの式をつないだ読み方で、論文に直接はない。None なら今のまま
    wall_w : float or None, default None
        wall_mode="B" のとき、壁の近くの個体の式(13) を q = V_u + ω·v_u + wall_w·t にする（元の基本ベクトルを残したまま
        接線 t の重みを足す。12/21、砂36）。None なら今の B（q = V_u + ω·t）。足し合わせる形は論文に直接はない

    Attributes（SoldierCrabSwarm_paper2_best に加えて）
    wall : (S, S) bool              壁のサイト
    near_wall : (N,) bool           直前のステップで、壁の接線を使った個体
    x0, x1 : float                  容器の中の x の範囲（区画の数え方に使う）
    """

    def __init__(self, N=40, L=6.0, P=40, alpha=0.2, c=2, omega=5.0, seed=None,
                 arena_len=30, arena_w=15, R_W=2.0, wall_dir="random", init="random", settle=None, R_M=3,
                 wall_mode="B", update="seq", c_up=None, wall_w=None):
        if update not in ("seq", "flow"):
            raise ValueError(f'update は "seq" / "flow" のどちらか（指定値: {update!r}）')
        self.update = update
        self.c_up = c_up
        self.wall_w = wall_w
        if wall_dir not in ("random", "weighted", "nearest", "neighbor", "once", "none"):
            raise ValueError(f'wall_dir は "random" / "weighted" / "nearest" / "neighbor" / "once" / "none" のどれか（指定値: {wall_dir!r}）')
        if wall_mode not in ("A", "B"):
            raise ValueError(f'wall_mode は "A" / "B" のどちらか（指定値: {wall_mode!r}）')
        self.wall_mode = wall_mode
        if init not in ("random", "enclosure", "swarm"):
            raise ValueError(f'init は "random" / "enclosure" / "swarm" のどれか（指定値: {init!r}）')
        if settle is None:
            settle = {"random": 0, "enclosure": 300, "swarm": 1000}[init]
        margin = int(np.ceil(L)) + 2                       # 遷移が場の端に届かない厚さ
        S = arena_len + 2 * margin
        self.rng = np.random.default_rng(seed)
        self.N, self.S, self.L, self.P, self.alpha, self.c = N, S, L, P, alpha, c
        self.omega, self.seed = omega, seed
        self.arena_len, self.arena_w, self.R_W, self.wall_dir = arena_len, arena_w, R_W, wall_dir
        self.init, self.settle, self.R_M = init, settle, int(R_M)
        self.t = 0

        # ---- 容器：両端が半円の細長い形。中心線は (xa, yc)〜(xb, yc) の線分、半径 r ----
        r = arena_w / 2
        yc = (S - 1) / 2
        self.x0, self.x1 = margin - 0.5, margin + arena_len - 0.5
        xs = np.arange(S)[:, None] * np.ones((1, S))
        self.up_mask = (xs > self.x0 + arena_len / 3) & (xs < self.x0 + 2 * arena_len / 3)   # c_up を使う中央の区画
        arena_wall, arena_tw = self._stadium(S, self.x0 + r, self.x1 - r, yc, r)
        # 囲い（init="enclosure"）：容器の真ん中に、容器の幅と同じ直径の円（論文3 の直径約 10 cm の囲い）
        xm = (self.x0 + self.x1) / 2
        enc_wall, enc_tw = self._stadium(S, xm, xm, yc, r)
        wall0, tw0 = (enc_wall, enc_tw) if init == "enclosure" else (arena_wall, arena_tw)

        floor = np.flatnonzero(~wall0.ravel())
        if N > floor.size:
            raise ValueError(f"N({N}) が{'囲い' if init == 'enclosure' else '容器'}の中のサイト数({floor.size}) を超えています。")

        if init == "swarm":
            # ---- トーラスで群れを作ってから、進む向きを容器の長い向き（+x）に回して容器の真ん中に移す ----
            self.position, self.theta, self.settle_history = self._swarm_from_torus(wall0, xm, yc, settle)
        else:
            # ---- 初期配置：容器（または囲い）の中のランダムなサイト、向きは一様乱数 ----
            sites = self.rng.permutation(floor)[:N]
            self.position = np.stack([sites // S, sites % S], axis=1).astype(int)
            self.theta = self.rng.uniform(0.0, 2 * np.pi, size=N)

        self.occupancy = -np.ones((S, S), dtype=int)
        self.occupancy[self.position[:, 0], self.position[:, 1]] = np.arange(N)
        self.w_ma = np.zeros((S, S), dtype=int)
        self.near_wall = np.zeros(N, dtype=bool)
        self.wall_sense = np.zeros(N, dtype=int)                 # wall_dir="once"：0 なら b、1 なら b+π
        self._set_walls(wall0, tw0)

        if init == "enclosure":
            # 囲いの中で settle ステップ動かして群れを作ってから、囲いを外す（論文3 3.1節の手順）
            self._reset_counters()
            for _ in range(settle):
                self.step()
            self.settle_history = dict(move_counts=dict(self.move_counts))
            self._set_walls(arena_wall, arena_tw)
            self.t = 0
        self._reset_counters()

    def _swarm_from_torus(self, wall, xm, yc, settle, S_torus=50):
        """
        init="swarm"：SoldierCrabSwarm_paper2_best（同じ N・L・P・α・ω・seed、50×50 のトーラス）を settle ステップ動かして群れを作る。
        群れの真ん中を原点にして、直前の移動の平均の向きが +x になるように回し、容器の真ん中に置く。
        回して四捨五入したときに重なったり壁に入ったりした個体は、一番近い空いた床のサイトに置く。
        θ も同じ角度だけ回す
        """
        c = SoldierCrabSwarm_paper2_best(N=self.N, S=S_torus, L=self.L, P=self.P, alpha=self.alpha, c=self.c, omega=self.omega, seed=self.seed)
        c.run(settle)
        ang = c.position * 2 * np.pi / S_torus                       # トーラス上の平均の位置
        cen = np.arctan2(np.sin(ang).mean(0), np.cos(ang).mean(0)) * S_torus / (2 * np.pi)
        rel = (c.position - cen + S_torus / 2) % S_torus - S_torus / 2
        h = np.arctan2(*c.last_displacement.sum(0)[::-1])            # 群れの進む向き
        R = np.array([[np.cos(-h), -np.sin(-h)], [np.sin(-h), np.cos(-h)]])
        xy = rel @ R.T + np.array([xm, yc])
        S = self.S
        free = ~wall.copy()
        pos = np.zeros((self.N, 2), dtype=int)
        X, Y = np.meshgrid(np.arange(S), np.arange(S), indexing="ij")
        for k in np.argsort(np.hypot(*(xy - [xm, yc]).T)):           # 真ん中に近い個体から置く
            d = np.where(free, (X - xy[k, 0]) ** 2 + (Y - xy[k, 1]) ** 2, np.inf)
            i = np.unravel_index(np.argmin(d), d.shape)
            pos[k] = i
            free[i] = False
        hist = dict(torus_steps=settle, heading_deg=float(np.degrees(h)),
                    moved_sites=int(np.sum(np.abs(pos - np.round(xy)).max(1) > 0)))
        return pos, (c.theta - h) % (2 * np.pi), hist

    def _reset_counters(self):
        self.last_displacement = np.zeros((self.N, 2), dtype=int)
        self.last_rule_counts = (0, 0, 0, 0)
        self.move_counts = {"MA": 0, "follow": 0, "free": 0, "stay": 0}

    @staticmethod
    def _stadium(S, xa, xb, yc, r):
        """中心線 (xa, yc)〜(xb, yc)、半径 r の形（xa=xb なら円）の外側を壁にする。返り値：壁 (S,S)、接線の向き θw (S,S)"""
        X, Y = np.meshgrid(np.arange(S), np.arange(S), indexing="ij")
        cx = np.clip(X, xa, xb)                            # 中心線の上で一番近い点
        nx, ny = X - cx, Y - yc
        wall = np.hypot(nx, ny) >= r
        return wall, np.arctan2(ny, nx) + np.pi / 2       # 接線は中心線から外へ向かう向きに垂直

    def _set_walls(self, wall, theta_w):
        """壁を入れ替える。壁のサイトは occupancy を -2 にし、式(10b) の表を作り直す"""
        S = self.S
        self.occupancy[self.occupancy == -2] = -1
        self.occupancy[wall] = -2                          # 壁には誰も入れない（個体は壁の外にしかいない前提）
        self.wall, self.theta_w = wall, theta_w
        # 式(10b) の準備：床のサイトごとに、N_W の中で一番近い壁サイトの θw を全部持っておく
        R = int(np.floor(self.R_W))
        off = [(dx, dy) for dx in range(-R, R + 1) for dy in range(-R, R + 1)
               if 0 < dx * dx + dy * dy <= self.R_W ** 2]
        self._nearest_tangents = {}
        for s in np.flatnonzero(~wall.ravel()):
            x, y = divmod(int(s), S)
            best, angs = np.inf, []
            for dx, dy in off:
                u, v = x + dx, y + dy
                if wall[u, v]:
                    d = dx * dx + dy * dy
                    if d < best - 1e-9:
                        best, angs = d, [theta_w[u, v]]
                    elif abs(d - best) <= 1e-9:
                        angs.append(theta_w[u, v])
            if angs:
                self._nearest_tangents[(x, y)] = np.array(angs)

    def _compute_popularity(self, targets):
        z = super()._compute_popularity(targets)
        if self.c_up is not None:
            z[self.up_mask & (z < self.c_up)] = 0             # 式(9)：中央の区画は c_up 票に届かないと行き先にならない
        return z

    def _move_all(self):
        if self.update == "flow":
            return move_all_flow(self)
        return super()._move_all()

    def _update_principal_vector(self):
        """
        式(12)(13) と式(10a)(10b)。
          壁から遠い個体：q = V_u + ω·v_u(k,t;0)（SoldierCrabSwarm_paper2_best と同じ）
          N_W に壁がある個体：B なら q = V_u + ω·t（t は b か b+π の向きの単位ベクトル）、
                              A なら q = V_u + ω·v_u で更新したあと θ = b か b+π
        """
        R = self.R_M
        d = self.last_displacement.astype(float)
        norm = np.linalg.norm(d, axis=1)
        u = np.zeros((self.N, 2))
        mv = norm > 0
        u[mv] = d[mv] / norm[mv, None]

        spv = np.stack([np.cos(self.theta), np.sin(self.theta)], axis=1)
        pn = np.linalg.norm(self._pv_int, axis=1)
        ok = pn > 0
        spv[ok] = self._pv_int[ok] / pn[ok, None]

        if self.wall_mode == "A":
            q0 = u + self.omega * spv                                                # 式(13) で全員を更新
            theta_new = np.arctan2(q0[:, 1], q0[:, 0])
            ref = np.stack([np.cos(theta_new), np.sin(theta_new)], axis=1)          # 比べる「今の向き」
        else:
            ref = spv.copy()
        spv0 = spv.copy()                                                            # 元の基本ベクトルの向き（wall_w 用）
        was_near = self.near_wall.copy()
        self.near_wall[:] = False
        for k in (range(self.N) if self.wall_dir != "none" else ()):
            angs = self._nearest_tangents.get((int(self.position[k, 0]), int(self.position[k, 1])))
            if angs is None:
                continue
            b = angs[self.rng.integers(len(angs))] if len(angs) > 1 else angs[0]      # 式(10b)
            if self.wall_dir == "random":                                            # 式(10a)
                th = b + np.pi * self.rng.integers(2)
            elif self.wall_dir == "once":                                            # N_W に入ったときだけ引く
                if not was_near[k]:
                    self.wall_sense[k] = self.rng.integers(2)
                th = b + np.pi * self.wall_sense[k]
            else:
                cur = np.arctan2(ref[k, 1], ref[k, 0])                               # 今の基本ベクトルの向き
                if self.wall_dir == "neighbor":
                    # 近傍 N_M（半径 R_M の正方形、自分を含む）にいる個体の移動の単位ベクトルの平均
                    x, y = int(self.position[k, 0]), int(self.position[k, 1])
                    occ = self.occupancy[x - R:x + R + 1, y - R:y + R + 1]
                    occ = occ[occ >= 0]
                    mvec = u[occ].mean(axis=0)
                    if not np.allclose(mvec, 0.0):
                        cur = np.arctan2(mvec[1], mvec[0])
                if self.wall_dir == "weighted":
                    p_b = 0.5 * (1.0 + np.cos(b - cur))                              # b を選ぶ確率
                    th = b if self.rng.random() < p_b else b + np.pi
                else:
                    diff = np.abs((b - cur + np.pi) % (2 * np.pi) - np.pi)
                    th = b if diff <= np.pi / 2 else b + np.pi
            spv[k] = (np.cos(th), np.sin(th))
            self.near_wall[k] = True

        if self.wall_mode == "A":
            th_w = np.arctan2(spv[:, 1], spv[:, 0])
            self.theta = np.where(self.near_wall, th_w, theta_new)                   # 式(10a)：θ を上書き
        elif self.wall_w is not None:
            q = u + self.omega * spv0 + self.wall_w * np.where(self.near_wall[:, None], spv, 0.0)   # 砂36
            self.theta = np.arctan2(q[:, 1], q[:, 0])
        else:
            q = u + self.omega * spv
            self.theta = np.arctan2(q[:, 1], q[:, 0])


def move_all_flow(self):
    """
    update="flow"（12/8、砂30）：論文2 の流れ図どおりの 相互予期 → 追従 → 自由移動。
    planR_flowchart.py の Flow._move_all（ma_mode="site", site_tie="angle", ma_pick="angle", follow_mode="site",
    free_mode="vector"）と同じ処理・同じ乱数の順番。空きの判定は occupancy == -1 なので、壁（-2）には入らない。
    SoldierCrabSwarm_paper2_best の _move_all と同じく last_targets・last_rule・_pv_int・w_ma をセットし、
    ルールごとの人数（相互予期, 追従, 自由移動, 留まる）を返す
    """
    N, S, c = self.N, self.S, self.c
    self.w_ma[:, :] = 0
    targets, vecs = self._generate_potential_transitions()
    z = self._compute_popularity(targets)
    self._pv_int = vecs[:, 0, :].copy()
    self.last_targets = targets
    occ = self.occupancy.copy()
    vacant0 = self.occupancy == -1
    taken = np.zeros((S, S), dtype=bool)
    newp = self.position.copy()
    rule = np.full(N, 3, dtype=int)
    a = np.arctan2(vecs[:, :, 1], vecs[:, :, 0])
    ang = np.abs((a - a[:, :1] + np.pi) % (2 * np.pi) - np.pi)

    def move(k, nx, ny):
        x0, y0 = self.position[k]
        occ[x0, y0] = -1
        occ[nx, ny] = k
        newp[k] = (nx, ny)
        taken[nx, ny] = True

    order = [int(k) for k in self.rng.permutation(N)]

    # ---- 相互予期（サイト中心）----
    # サイト → {個体: そのサイトへの遷移のうち基本ベクトルに一番近い角度}（ステップの最初に空いているサイトだけ）
    reach = collections.defaultdict(dict)
    for k in range(N):
        tx, ty = targets[k, :, 0], targets[k, :, 1]
        for i in np.flatnonzero(vacant0[tx, ty]):
            s = (int(tx[i]), int(ty[i]))
            d = reach[s]
            if k not in d or ang[k, i] < d[k]:
                d[k] = ang[k, i]
    heap = []
    for s, d in reach.items():
        p = int(z[s])
        if p >= c:
            heap.append((-p, min(d.values()), self.rng.random(), s))
    heapq.heapify(heap)
    moved = np.zeros(N, dtype=bool)
    while heap:
        negp, amin0, r, s = heapq.heappop(heap)
        if taken[s]:
            continue
        cand = [(v, k) for k, v in reach[s].items() if not moved[k]]
        if not cand:
            continue
        a_now = min(v for v, _ in cand)
        if a_now > amin0 + 1e-9:                 # 一番近い個体が先に動いていたら、角度を直して入れ直す
            heapq.heappush(heap, (negp, a_now, r, s))
            continue
        cand = [(v, k) for v, k in cand if v <= a_now + 1e-9]
        k = cand[int(self.rng.integers(len(cand)))][1]
        self.w_ma[self.position[k][0], self.position[k][1]] = 1
        move(k, *s)
        rule[k] = 0
        moved[k] = True

    # ---- 追従（空いたサイトごとに、そこへ遷移を向けている個体からランダムに1体）----
    sites = np.argwhere(self.w_ma == 1)
    for j in self.rng.permutation(len(sites)):
        x, y = sites[j]
        if occ[x, y] != -1:
            continue
        ks = [k for k in order if rule[k] == 3 and
              np.any((targets[k, :, 0] == x) & (targets[k, :, 1] == y))]
        if ks:
            k = ks[int(self.rng.integers(len(ks)))]
            move(k, x, y)
            rule[k] = 1
    rest = [k for k in order if rule[k] == 3]

    # ---- 自由移動（空いているサイトへの遷移を1本ランダムに選ぶ）----
    for k in rest:
        tx, ty = targets[k, :, 0], targets[k, :, 1]
        ok = occ[tx, ty] == -1
        if not ok.any():
            continue
        i = int(self.rng.choice(np.flatnonzero(ok)))
        move(k, tx[i], ty[i])
        rule[k] = 2

    self.position = newp
    self.occupancy = occ
    self.last_rule = rule
    return tuple(int((rule == r).sum()) for r in range(4))


class _FlowTorus(SoldierCrabSwarm_paper2_best):
    """確かめ用：壁のないトーラスのもとのモデルに update="flow" を入れたもの"""
    def _move_all(self):
        return move_all_flow(self)


def region_counts(position, x0, x1):
    """容器を長さ方向に3等分した 左・中央・右 の区画にいる個体数（論文1 図17・19）"""
    edges = x0 + (x1 - x0) * np.array([1 / 3, 2 / 3])
    idx = np.digitize(position[:, 0], edges)
    return np.bincount(idx, minlength=3)


def swarm_position(position, x0):
    """集団の位置：容器の左端から測った長さ方向の位置の中央値（論文3 3.1節）"""
    return float(np.median(position[:, 0] - x0))


def largest_cluster(pos, r=2):
    """最大の塊に入っている個体の割合（チェビシェフ距離 r 以内をつながっているとみなす）"""
    adj = np.abs(pos[:, None, :] - pos[None, :, :]).max(-1) <= r
    n = len(pos)
    seen = np.zeros(n, bool)
    best = 0
    for i in range(n):
        if seen[i]:
            continue
        st, c = [i], 0
        seen[i] = True
        while st:
            j = st.pop()
            c += 1
            for k in np.flatnonzero(adj[j] & ~seen):
                seen[k] = True
                st.append(k)
        best = max(best, c)
    return best / n


if __name__ == "__main__":
    # 元のモデルと同じ軌跡になるかを確かめる
    here = Path(__file__).resolve().parent
    sys.path.insert(0, str(here.parents[1] / "モデル検証"))   # 研究/モデル検証/
    sys.path.insert(0, str(here.parent / "old"))              # 研究/カニ時計/old
    from model.MAM_paper2 import CrabSwarmPaper2, PRESETS
    from hourglass_B import CrabHourglassB

    assert PRESETS["best"] == BEST, "MAM_paper2 の PRESETS['best'] が変わっている"
    ok_all = True
    for name, cond in CONDITIONS.items():
        a = SoldierCrabSwarm_paper2_best(seed=3, **cond)
        b = CrabSwarmPaper2(seed=3, **cond, **BEST)
        a.run(300); b.run(300)
        same = np.array_equal(a.position, b.position) and np.allclose(a.theta, b.theta)
        ok_all &= same
        print(f"もとのモデル {name}: CrabSwarmPaper2(**PRESETS['best']) と同じ = {same}")
    for kw in (dict(wall_dir="neighbor"), dict(wall_dir="random", P=40, alpha=0.4, L=4.0),
               dict(wall_dir="weighted", arena_len=90, N=60), dict(wall_dir="nearest", init="enclosure"),
               dict(wall_dir="none", init="swarm", arena_len=90, N=60)):
        a = CrabHourglassPaper2(seed=1, **kw)
        b = CrabHourglassB(seed=1, **kw)
        a.run(300); b.run(300)
        same = np.array_equal(a.position, b.position) and np.allclose(a.theta, b.theta)
        ok_all &= same
        print(f"カニ時計 {kw}: CrabHourglassB と同じ = {same}")
    m = CrabHourglassPaper2(seed=1, wall_dir="random", wall_mode="A", **CONDITIONS["緑"])
    m.run(300)
    nw = m.near_wall
    print(f"A（緑）: 300 ステップ動いた（壁の近くの個体 {int(nw.sum())}）")
    m = CrabHourglassPaper2(seed=1, wall_dir="once", **CONDITIONS["緑"])
    m.run(300)
    print(f"once（緑）: 300 ステップ動いた（壁の近くの個体 {int(m.near_wall.sum())}）")
    # update="flow"：トーラスで計画R の Flow（流れ図どおり（全部））と同じ軌跡か
    sys.path.insert(0, str(here.parents[1] / "モデル検証" / "検証" / "report_scripts"))
    from planR_flowchart import Flow
    for name, cond in CONDITIONS.items():
        a = _FlowTorus(seed=3, **cond)
        b = Flow(seed=3, **cond, **BEST, ma_mode="site", follow_mode="site", free_mode="vector")
        a.run(300); b.run(300)
        same = np.array_equal(a.position, b.position) and np.allclose(a.theta, b.theta)
        ok_all &= same
        print(f"flow {name}: 計画R の Flow（流れ図どおり（全部））と同じ = {same}")
    m = CrabHourglassPaper2(seed=1, wall_dir="weighted", update="flow", L=4.0, **CONDITIONS["緑"])
    m.run(300)
    inside = ~m.wall[m.position[:, 0], m.position[:, 1]]
    print(f"flow のカニ時計（緑・weighted・L=4）: 300 ステップ動いた（全員が容器の中 = {bool(inside.all())}、"
          f"ルール {m.move_counts}）")
    m = CrabHourglassPaper2(seed=1, wall_dir="weighted", L=4.0, c_up=3, **CONDITIONS["緑"])
    m.run(300)
    print(f"c_up=3（緑・weighted・L=4）: 300 ステップ動いた（ルール {m.move_counts}）")
    m = CrabHourglassPaper2(seed=1, wall_dir="weighted", L=4.0, wall_w=1.0, **CONDITIONS["緑"])
    m.run(300)
    print(f"wall_w=1（緑・weighted・L=4）: 300 ステップ動いた（ルール {m.move_counts}）")
    m = CrabHourglassPaper2(seed=1, **FINAL)
    m.run(300)
    on = all(min(abs((m.theta[k] - b + np.pi / 2) % np.pi - np.pi / 2)
                 for b in m._nearest_tangents[tuple(int(v) for v in m.position[k])]) < 1e-9 for k in np.flatnonzero(m.near_wall))
    ok_all &= on
    print(f"FINAL（A・weighted・緑・L=4）: 壁の近くの {int(m.near_wall.sum())} 個体の θ がちょうど接線 = {on}")
    print("すべて同じ" if ok_all else "違うものがある")
