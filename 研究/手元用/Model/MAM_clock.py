"""
MAM_clock.py — カニ時計のモデルの決定版（12/25）

論文2 の相互予期モデル（速度一致なし・今のベストの設定）に、論文1 の (d) Hourglass Condition
（壁と式(10a)(10b)）を足したもの。先生と話して1つに決めた設定だけを書いてあり、切り替えオプションはない。
必要なのは numpy だけで、ほかのモデルのファイルは要らない。

■ 決めた設定（引数の既定値）
  P=40, α=0.5, L=4, c=2, ω=5, N=40, 容器 30×15（論文1 の図18 から読んだ大きさ）, 壁を見る距離 R_W=2

■ 1ステップの流れ
  (1) 可能的遷移を P 本作る                                               論文2 付録 式(1)〜(3)
  (2) 人気度 ζ を数える（1個体1サイト1票）                                 式(4)(5)
  (3) 相互予期：ランダムな順に、空いているサイトのうち一番人気のサイトへ（ζ ≧ c のときだけ）  式(6)〜(9)
  (4) 追従：相互予期で動いた個体が空けたサイトが、自分の遷移先にあればそこへ    式(10)
  (5) 自由移動：空いている遷移先へランダムに。なければ留まる                 式(11)
  (6) 基本ベクトルの向き θ を、自分の移動と今の向きで更新                    式(12)(13)
  (7) 壁の近くの個体だけ、θ を壁の接線の向きに上書き                         論文1 式(10a)(10b)

■ 論文の文面と違うところ
  - α を2倍に読む（ξ を [-2απ, 2απ] から引く）。論文2 本文の「α=0.5 でほぼ全方向」に合わせた
  - 式(2) の Int を四捨五入にする（切り捨てだと、遷移が平均 (−0.5, −0.5) ずれる）
  - 式(10a) θ = Rd{b, b+π} は、論文1 では等しい確率（uniform probability）で選ぶ。ここでは今の向きに近いほうが
    選ばれやすいようにする（b を確率 (1+cosΔ)/2 で選ぶ。Δ は b と今の θ の差）。
    等しい確率だと往復の周期が 1538 ステップになり、論文1 の図19（約 278）より遅すぎるため
  - 論文1 では (7) のあとに全員で速度一致をするが、論文2 のモデルには速度一致がないので入れていない

■ この設定の結果（ClaudeCode の 研究/カニ時計/検証/12_決めた設定.md）
  群れは1つの塊のまま、20 シードすべてで安定して往復する。往復の周期は 274 ステップ。

使い方
    from Model.MAM_clock import SoldierCrabClock
    swarm = SoldierCrabClock(seed=0)
    history = swarm.run(2000, record_history=True)     # 位置の履歴 (2001, N, 2)
    swarm.wall                                         # 壁のサイト (S, S)。True が壁
    SoldierCrabClock(arena_len=60, arena_w=30)         # 容器の大きさを変える（長さ 60、幅 30）
    swarm.x0, swarm.x1                                 # 容器の左端と右端の x。3等分すると 左・中央・右 の区画
"""
import warnings

import numpy as np


class SoldierCrabClock:
    """
    カニ時計のモデル（決定版）

    Parameters
    ----------
    N : int, default 40             個体数
    L : float, default 4            基本ベクトルの長さ
    P : int, default 40             可能的遷移の数（基本ベクトルそのものを含む）
    alpha : float, default 0.5      変異角 α（論文の値をそのまま渡す。中で2倍にする）
    c : int, default 2              人気度の閾値（ζ ≧ c で相互予期が成立）
    omega : float, default 5        ω（式(13)。大きいほど今の向きを保つ）
    seed : int or None              乱数シード
    arena_len : int, default 30     容器の長さ（x 方向。両端の半円を含む）。arena_w 以上にする
    arena_w : int, default 15       容器の幅（y 方向）。長さと幅の片方だけが奇数だと、床の幅は 1 マス狭くなる
                                    （既定の 30×15 も床の幅は 14。検証は全部この形なので、そのまま使う）
    R_W : float, default 2          壁を見る近傍 N_W の半径（ユークリッド距離）

    Attributes
    ----------
    position : (N, 2) int           現在の座標
    theta : (N,) float              基本ベクトルの向き
    last_displacement : (N, 2) int  直前のステップの変位
    last_rule : (N,) int            直前のステップで使ったルール（0 相互予期 / 1 追従 / 2 自由移動 / 3 留まる）
    near_wall : (N,) bool           直前のステップで、θ を壁の接線に上書きした個体
    S : int                         場の一辺（S×S。容器のまわりは全部壁）
    wall : (S, S) bool              壁のサイト
    x0, x1 : float                  容器の左端と右端の x
    floor_w : int                   実際の床の幅（一番広い所のマスの数）
    """

    def __init__(self, N=40, L=4.0, P=40, alpha=0.5, c=2, omega=5.0, seed=None,
                 arena_len=30, arena_w=15, R_W=2.0):
        self.rng = np.random.default_rng(seed)
        self.N, self.L, self.P, self.alpha, self.c = N, L, P, alpha, c
        self.omega, self.seed = omega, seed
        self.arena_len, self.arena_w, self.R_W = arena_len, arena_w, R_W
        self.t = 0

        self._make_arena()
        self._make_tangent_table()

        # 初期配置：容器の中の重なりのないランダムなサイト、向きは一様乱数
        floor = np.flatnonzero(~self.wall.ravel())
        if N > floor.size:
            raise ValueError(f"N({N}) が容器の中のサイト数({floor.size}) を超えています。")
        sites = self.rng.permutation(floor)[:N]
        self.position = np.stack([sites // self.S, sites % self.S], axis=1).astype(int)
        self.theta = self.rng.uniform(0.0, 2 * np.pi, size=N)

        # occupancy[x, y] = その格子にいる個体の番号。空きなら -1、壁なら -2
        # 個体は「空き（-1）」のサイトにしか動かないので、これで壁に入らなくなる
        self.occupancy = np.where(self.wall, -2, -1)
        self.occupancy[self.position[:, 0], self.position[:, 1]] = np.arange(N)

        self.last_displacement = np.zeros((N, 2), dtype=int)
        self.last_rule = np.full(N, 3, dtype=int)
        self.near_wall = np.zeros(N, dtype=bool)

    # ------------------------------------------------------------------
    # 容器
    # ------------------------------------------------------------------

    def _make_arena(self):
        """
        容器を作る。両端が半円の細長い形で、中心線（線分）から arena_w/2 以上離れたサイトが壁。
        壁のサイトの接線の向き θw は、中心線からそのサイトへ向かう向きに垂直な向きにする。
        まわりの壁を L より厚くしてあるので、遷移先が場の外に出ることはない。
        """
        if not self.arena_len >= self.arena_w > 0:
            raise ValueError(f"arena_len（長さ {self.arena_len}）は arena_w（幅 {self.arena_w}）以上にしてください。"
                             "長いほうを arena_len に入れます。")
        margin = int(np.ceil(self.L)) + 2
        self.S = S = self.arena_len + 2 * margin
        self.x0, self.x1 = margin - 0.5, margin + self.arena_len - 0.5
        r = self.arena_w / 2
        yc = (S - 1) / 2

        X, Y = np.meshgrid(np.arange(S), np.arange(S), indexing="ij")
        nx = X - np.clip(X, self.x0 + r, self.x1 - r)       # 中心線の一番近い点からの向き
        ny = Y - yc
        self.wall = np.hypot(nx, ny) >= r
        self.theta_w = np.arctan2(ny, nx) + np.pi / 2

        # 中心線がマスの真ん中と境目のどちらに来るかで、床の幅が指定とずれることがある。既定の 30×15 では知らせない
        self.floor_w = int((~self.wall).sum(axis=1).max())
        if self.floor_w != self.arena_w and (self.arena_len, self.arena_w) != (30, 15):
            warnings.warn(f"床の幅は {self.floor_w} マスになります（指定は {self.arena_w}）。"
                          "長さと幅を、両方とも偶数か両方とも奇数にすると、指定どおりになります。", stacklevel=3)

    def _make_tangent_table(self):
        """
        論文1 式(10b) の準備：床のサイトごとに、距離 R_W 以内で一番近い壁サイトの θw を調べておく。
        同じ距離の壁がいくつもあれば全部入れておき、使うときにランダムに1つ選ぶ。
        """
        R = int(np.floor(self.R_W))
        offsets = [(dx, dy) for dx in range(-R, R + 1) for dy in range(-R, R + 1)
                   if 0 < dx * dx + dy * dy <= self.R_W ** 2]
        self._tangents = {}
        for x, y in np.argwhere(~self.wall):
            found = [(dx * dx + dy * dy, self.theta_w[x + dx, y + dy])
                     for dx, dy in offsets if self.wall[x + dx, y + dy]]
            if found:
                nearest = min(d for d, _ in found)
                self._tangents[(int(x), int(y))] = [th for d, th in found if d == nearest]

    # ------------------------------------------------------------------
    # 1ステップ
    # ------------------------------------------------------------------

    def step(self):
        """1ステップ進める"""
        old_position = self.position.copy()
        self._move_all()                                    # (1)〜(5)
        self.last_displacement = self.position - old_position
        self._update_theta()                                # (6)
        self._follow_wall()                                 # (7)
        self.t += 1

    def run(self, n_steps, record_history=False):
        """n_steps 回 step() を実行する。record_history=True なら位置の履歴 (n_steps+1, N, 2) を返す"""
        history = [self.position.copy()] if record_history else None
        for _ in range(n_steps):
            self.step()
            if record_history:
                history.append(self.position.copy())
        return np.stack(history, axis=0) if record_history else None

    def _potential_transitions(self):
        """
        (1) 可能的遷移 v = Int(L·η·(cos(θ+ξ), sin(θ+ξ)))。η ∈ [0, 1]、ξ ∈ [-2απ, 2απ]、Int は四捨五入。
            0 本目は基本ベクトルそのもの（η=1, ξ=0）。
        返り値：遷移先 (N, P, 2) と 遷移のベクトル (N, P, 2)
        """
        width = 2 * self.alpha * np.pi
        eta = self.rng.uniform(0.0, 1.0, size=(self.N, self.P))
        xi = self.rng.uniform(-width, width, size=(self.N, self.P))
        eta[:, 0] = 1.0
        xi[:, 0] = 0.0

        angle = self.theta[:, None] + xi
        vecs = np.stack([np.round(self.L * eta * np.cos(angle)),
                         np.round(self.L * eta * np.sin(angle))], axis=-1).astype(int)
        return self.position[:, None, :] + vecs, vecs

    def _popularity(self, targets):
        """(2) 人気度 ζ。同じ個体が同じサイトを何本の遷移で選んでいても1票"""
        ids = np.repeat(np.arange(self.N), self.P)
        votes = np.unique(np.column_stack([ids, targets.reshape(-1, 2)]), axis=0)
        z = np.zeros((self.S, self.S), dtype=int)
        np.add.at(z, (votes[:, 1], votes[:, 2]), 1)
        return z

    def _move_all(self):
        """(1)〜(5)：可能的遷移と人気度を作り、相互予期 → 追従 → 自由移動 の順に全員を動かす"""
        N, S = self.N, self.S
        targets, vecs = self._potential_transitions()
        z = self._popularity(targets)
        self._principal = vecs[:, 0, :]                     # 整数にした基本ベクトル（式(13) で使う）

        start_vacant = self.occupancy == -1                 # ステップの最初に空いているサイト
        occupancy = self.occupancy.copy()
        position = self.position.copy()
        left_by_ma = np.zeros((S, S), dtype=bool)           # 相互予期で動いた個体が空けたサイト
        rule = np.full(N, 3, dtype=int)

        # 遷移と基本ベクトルの向きの差（人気度が同じサイトがあるときに使う）
        a = np.arctan2(vecs[:, :, 1], vecs[:, :, 0])
        diff = np.abs((a - a[:, :1] + np.pi) % (2 * np.pi) - np.pi)

        def move(k, x, y, r):
            occupancy[position[k, 0], position[k, 1]] = -1
            occupancy[x, y] = k
            position[k] = (x, y)
            rule[k] = r

        order = self.rng.permutation(N)

        # (3) 相互予期。行き先は、ステップの最初に空いていて、まだ誰も入っていないサイトだけ
        for k in order:
            tx, ty = targets[k, :, 0], targets[k, :, 1]
            ok = start_vacant[tx, ty] & (occupancy[tx, ty] == -1)
            votes = np.where(ok, z[tx, ty], -1)
            if votes.max() < self.c:                        # 一番人気でも c 票に届かない（空きがないときも含む）
                continue
            cand = np.flatnonzero(votes == votes.max())
            cand = cand[diff[k, cand] <= diff[k, cand].min() + 1e-9]    # 同率なら、向きが基本ベクトルに一番近いもの
            i = self.rng.choice(cand)
            left_by_ma[position[k, 0], position[k, 1]] = True
            move(k, tx[i], ty[i], 0)

        # (4) 追従。相互予期で動いた個体が空けたサイトへ
        for k in order:
            if rule[k] == 3:
                self._move_to_random_site(k, targets[k], left_by_ma & (occupancy == -1), move, 1)

        # (5) 自由移動。空いているサイトならどこでも
        for k in order:
            if rule[k] == 3:
                self._move_to_random_site(k, targets[k], occupancy == -1, move, 2)

        self.position, self.occupancy, self.last_rule = position, occupancy, rule

    def _move_to_random_site(self, k, target, allowed, move, r):
        """自分の遷移先のうち allowed のサイトを1つランダムに選んで動く。なければ何もしない"""
        ok = allowed[target[:, 0], target[:, 1]]
        if ok.any():
            sites = np.unique(target[ok], axis=0)
            x, y = sites[self.rng.choice(len(sites))]
            move(k, x, y, r)

    def _update_theta(self):
        """
        (6) 論文2 式(12)(13)：q = V_u + ω·v_u、新しい θ は q の向き。
            V_u は今動いた向き（留まった個体は 0）、v_u は整数にした基本ベクトルの向き（どちらも長さ 1）。
        """
        move_u = self._unit(self.last_displacement, np.zeros((self.N, 2)))
        now_u = self._unit(self._principal, np.column_stack([np.cos(self.theta), np.sin(self.theta)]))
        q = move_u + self.omega * now_u
        self.theta = np.arctan2(q[:, 1], q[:, 0])

    @staticmethod
    def _unit(v, if_zero):
        """長さ 1 のベクトルにする。長さ 0 のものは if_zero の値にする"""
        out = np.array(if_zero, dtype=float)
        norm = np.linalg.norm(v, axis=1)
        ok = norm > 0
        out[ok] = v[ok] / norm[ok, None]
        return out

    def _follow_wall(self):
        """
        (7) 論文1 式(10a)(10b)：壁から R_W 以内の個体の θ を、一番近い壁の接線の向き b か、その逆 b+π に上書きする。
            b を選ぶ確率は (1 + cos(b − θ)) / 2。今の向きに近いほうが選ばれやすい。
        """
        self.near_wall[:] = False
        for k in range(self.N):
            tangents = self._tangents.get((int(self.position[k, 0]), int(self.position[k, 1])))
            if tangents is None:
                continue
            b = tangents[self.rng.integers(len(tangents))] if len(tangents) > 1 else tangents[0]   # 式(10b)
            p_b = (1.0 + np.cos(b - self.theta[k])) / 2
            self.theta[k] = b if self.rng.random() < p_b else b + np.pi                            # 式(10a)
            self.near_wall[k] = True
