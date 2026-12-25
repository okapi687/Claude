"""
hourglass_paper1.py — 論文1版のカニ時計のモデル（12/6）

論文1 の今の一番よい版の相互予期モデル（CrabBestPaper1、トーラス）と、それに論文1 の (d) Hourglass Condition
（式(10a)(10b)）を足したカニ時計のモデル（CrabHourglassPaper1）、測る関数を1つのファイルにまとめたもの。
もとのモデルは 12/3 に作った論文1版の `crab_best.py`（コミット 1e63b0e）をそのまま移した。
同じ引数・同じ seed なら CrabBestPaper1 は CrabSwarmPaper1(**BEST) と同じ軌跡になる
（確かめ方：`研究/カニ時計/` で  py -3.14 model/hourglass_paper1.py ）。

■ もとにするモデル（CrabBestPaper1）：論文1 の今の一番よい版
  `研究/モデル検証/model/MAM_paper1.py` の CrabSwarmPaper1 から、次の設定で使う処理だけを取り出したもの。
      alpha_scale=1, int_mode="round", ma_rule="sequential", vm_source="disp", popularity="transition"
  文面どおり（MAM_paper1 の既定）と違うところ
    - Int を四捨五入（round）にする。文面（X ≤ x < X+1）は floor だが、floor だと遷移が平均 (−0.5, −0.5) ずれる
    - 速度一致（式(8)）で、近傍の直前の移動ベクトルを平均する（言葉の説明「平均の速度の向き」の読み方。式の記号は θ）
    - 人気度（式(3)）を遷移の本数で数える（p.7「the number of transitions reaching that site」の文面どおり）
  1ステップの流れ（論文1 p.7〜8、図2）
    可能的遷移を作る → 人気度を数える → 相互予期（全員） → 追従（全員） → 自由移動（全員） → 速度一致（式(8)）

■ カニ時計（CrabHourglassPaper1）：論文1 の (d) Hourglass Condition を文面の順番どおりに入れたもの
  論文の記述と実装の対応
  - 「w(x,y)=1 なら壁。個体は w=0 のサイトにしか入れない」
      → 壁のサイトは occupancy を -2 にしておく。相互予期・追従・自由移動はどれも「空き（-1）」のサイトにしか動かない。
        速度一致の近傍には壁を数えない
  - 「壁のサイトごとに接線の向き θw(x,y) を決める」
      → 容器は両端が半円の細長い形。壁のサイトから容器の中心線（線分）に下ろした向きに垂直な向きを θw にする
  - 式(10b)「近傍 N_W の中で一番近い壁サイトの θw を b とする（同じ距離なら Rd で1つ）」
      → N_W は自分から距離 R_W 以内（ユークリッド距離）のサイト
  - 式(10a)「θ = Rd{b, b+π}」（wall_dir）："random" 毎ステップ 1/2 ずつ（文面どおり）／"nearest" 今の θ に近いほう／
      "once" N_W に入ったステップで 1/2 ずつ決めて、N_W にいる間は同じほう（b か b+π＝回る向き）を使う（12/7、砂17）／
      "weighted" 今の θ に近いほうが選ばれやすいランダム（b を確率 (1+cos(b−θ))/2、論文2版と同じ。12/7、砂11）
  - 「そのあと全員に速度一致（式(8)）」→ 移動のあと、壁沿いの処理 → 速度一致 の順にする
      vm_source="disp"（今の一番よい版、移動ベクトルの平均）だと、速度一致は θ を使わないので、壁沿いの処理で
      書き換えた θ は近くに個体がいれば上書きされて残らない。式(8) の記号どおりの vm_source="theta"（θ の平均）なら、
      壁の近くの個体の θ が近傍の平均に入る
  論文に書いていないので仮に決めた値（どれも引数で変えられる）
  - 容器：長さ arena_len=30・幅 arena_w=15、N=40（論文1 の図18・19 に合わせた）、R_W=2
  - P=10・α=0.4（論文1 の図11 で今の一番よい版が論文と合う条件）、L=4・R_Nf=2・R_M=3（MAM_paper1 の既定）
  場はトーラスではない。容器のまわりに L＋近傍の半径より厚い壁を置くので、遷移や近傍が場の端をまたぐことはない。

使い方
    import sys; sys.path.insert(0, "model")       # 研究/カニ時計/ から
    from hourglass_paper1 import CrabHourglassPaper1, region_counts
    m = CrabHourglassPaper1(seed=0, P=10, alpha=0.4, vm_source="theta")
    hist = m.run(2000, record_history=True)
"""
import numpy as np

# CrabSwarmPaper1 に渡すと同じモデルになる設定
BEST = dict(alpha_scale=1, int_mode="round", ma_rule="sequential", vm_source="disp", popularity="transition")


class CrabBestPaper1:
    """
    論文1 の今の一番よい版。

    Parameters
    ----------
    N : int, default 100            個体数
    S : int, default 50             格子の一辺（S×S のトーラス）
    L : float, default 4            基本ベクトルの長さ
    P : int, default 15             可能的遷移の数
    alpha : float, default 0.5      変異角 α（ξ は [-απ, απ] の一様乱数）
    c : int, default 2              人気度の閾値（ζ ≧ c で相互予期が成立）
    R_Nf : int, default 2           追従者近傍の半径（正方形）
    R_M : int, default 3            速度一致近傍の半径（正方形、図15 は 2）
    seed : int or None              乱数シード

    Attributes
    ----------
    position : (N, 2) int           現在の座標
    theta : (N,) float              基本ベクトルの向き
    last_displacement : (N, 2) int  直前のステップの変位（トーラスをまたいだ分は補正済み）
    last_rule_counts : tuple        直前のステップで 相互予期 / 追従 / 自由移動 / 留まる になった個体数
    move_counts : dict              これまでの累計（キーは "MA", "follow", "free", "stay"）
    """

    def __init__(self, N=100, S=50, L=4.0, P=15, alpha=0.5, c=2, R_Nf=2, R_M=3, seed=None):
        if N > S * S:
            raise ValueError(f"N({N}) が格子点の総数 S*S({S*S}) を超えています。")
        self.rng = np.random.default_rng(seed)
        self.N, self.S, self.L, self.P, self.alpha, self.c = N, S, L, P, alpha, c
        self.R_Nf, self.R_M, self.seed = R_Nf, R_M, seed
        self.t = 0

        # ---- 初期配置：重なりのないランダムな格子点、向きは一様乱数 ----
        all_sites = self.rng.permutation(S * S)[:N]
        self.position = np.stack([all_sites % S, all_sites // S], axis=1).astype(int)
        self.theta = self.rng.uniform(0.0, 2 * np.pi, size=N)

        # occupancy[x, y] = その格子にいる個体の番号、空きなら -1
        self.occupancy = -np.ones((S, S), dtype=int)
        self.occupancy[self.position[:, 0], self.position[:, 1]] = np.arange(N)

        # 相互予期で空いたサイトの印（追従はここへだけ動ける。追従の連鎖はしない）
        self.w_ma = np.zeros((S, S), dtype=int)

        self.last_displacement = np.zeros((N, 2), dtype=int)
        self.last_rule_counts = (0, 0, 0, 0)
        self.move_counts = {"MA": 0, "follow": 0, "free": 0, "stay": 0}

        self._dx_Nf, self._dy_Nf = self._square_neighbor_offsets(R_Nf)
        self._dx_M, self._dy_M = self._square_neighbor_offsets(R_M)

    @staticmethod
    def _square_neighbor_offsets(R):
        """半径 R の正方形近傍のオフセット (dx, dy)（(2R+1)^2 個、中心を含む）"""
        r = np.arange(-R, R + 1)
        dx, dy = np.meshgrid(r, r, indexing="ij")
        return dx.ravel(), dy.ravel()

    # ------------------------------------------------------------------
    # 可能的遷移と人気度
    # ------------------------------------------------------------------

    def _generate_potential_transitions(self):
        """
        可能的遷移 v(k,t;i) = Int(L·η·(cos(θ+ξ), sin(θ+ξ)))、η∈[0,1]、ξ∈[-απ, απ]（式(1)）。Int は四捨五入。
        i=0 は基本ベクトル（η=1, ξ=0）。返り値は 遷移先 (N,P,2)
        """
        N, P, S, L, a = self.N, self.P, self.S, self.L, self.alpha
        eta = self.rng.uniform(0.0, 1.0, size=(N, P))
        xi = self.rng.uniform(-a * np.pi, a * np.pi, size=(N, P))
        eta[:, 0] = 1.0
        xi[:, 0] = 0.0
        theta = self.theta[:, None]
        vx = np.round(L * eta * np.cos(theta + xi)).astype(int)
        vy = np.round(L * eta * np.sin(theta + xi)).astype(int)
        tx = np.mod(self.position[:, 0:1] + vx, S)
        ty = np.mod(self.position[:, 1:2] + vy, S)
        return np.stack([tx, ty], axis=-1)

    def _compute_popularity(self, targets):
        """人気度 ζ(x,y;t)：そのサイトに届く遷移の本数（式(3)、p.7 の文面どおり）"""
        z = np.zeros((self.S, self.S), dtype=int)
        np.add.at(z, (targets[:, :, 0].ravel(), targets[:, :, 1].ravel()), 1)
        return z

    # ------------------------------------------------------------------
    # 1ステップ
    # ------------------------------------------------------------------

    def step(self):
        """1ステップ進める"""
        old_position = self.position.copy()
        counts = self._move_all()
        d = self.position - old_position
        self.last_displacement = (d + self.S // 2) % self.S - self.S // 2
        self.last_rule_counts = counts
        for key, n in zip(("MA", "follow", "free", "stay"), counts):
            self.move_counts[key] += n
        self._velocity_matching()
        self.t += 1

    def run(self, n_steps, record_history=False):
        """n_steps 回 step() を実行する。record_history=True なら位置の履歴 (n_steps+1, N, 2) を返す"""
        history = [self.position.copy()] if record_history else None
        for _ in range(n_steps):
            self.step()
            if record_history:
                history.append(self.position.copy())
        return np.stack(history, axis=0) if record_history else None

    def _move_all(self):
        N, S = self.N, self.S
        self.w_ma[:, :] = 0

        targets = self._generate_potential_transitions()
        z = self._compute_popularity(targets)

        occupancy = self.occupancy.copy()
        new_position = self.position.copy()
        moved = np.zeros(N, dtype=bool)
        cnt = [0, 0, 0, 0]

        def apply_move(k, nx, ny, by_MA=False):
            x0, y0 = self.position[k]
            occupancy[x0, y0] = -1
            occupancy[nx, ny] = k
            if by_MA:
                self.w_ma[x0, y0] = 1
            new_position[k] = (nx, ny)
            moved[k] = True

        # === 相互予期（式(2)〜(4)） ===
        # ランダム順に1体ずつ、空いている遷移先の中で人気度が最大（≧c）のサイトへ動く。
        # 誰かが動くと元の場所が空くので、誰も動かなくなるまで繰り返す
        while True:
            any_moved = False
            for k in self.rng.permutation(np.flatnonzero(~moved)):
                dest = self._best_MA_target(targets[k], z, occupancy)
                if dest is not None:
                    apply_move(k, dest[0], dest[1], by_MA=True)
                    cnt[0] += 1
                    any_moved = True
            if not any_moved:
                break

        # === 追従（式(5)）：追従者近傍の中で、相互予期で空いたサイトへ動く（1回だけ、連鎖なし） ===
        for k in self.rng.permutation(np.flatnonzero(~moved)):
            x0, y0 = self.position[k]
            nbx = np.mod(x0 + self._dx_Nf, S)
            nby = np.mod(y0 + self._dy_Nf, S)
            ok = (self.w_ma[nbx, nby] == 1) & (occupancy[nbx, nby] == -1)
            fx, fy = nbx[ok], nby[ok]
            if fx.size > 0:
                i = self.rng.integers(fx.size)
                apply_move(k, fx[i], fy[i])
                cnt[1] += 1

        # === 自由移動（式(6)）：空いている遷移先へランダムに動く。空きがなければ留まる ===
        for k in self.rng.permutation(np.flatnonzero(~moved)):
            kt = targets[k]
            vac = occupancy[kt[:, 0], kt[:, 1]] == -1
            if vac.any():
                nx, ny = kt[self.rng.choice(np.flatnonzero(vac))]
                cnt[2] += 1
            else:
                nx, ny = self.position[k]
                cnt[3] += 1
            apply_move(k, nx, ny)

        self.position = new_position
        self.occupancy = occupancy
        return tuple(cnt)

    def _best_MA_target(self, kt, z, occupancy):
        """空いている遷移先の中で人気度が最大かつ c 以上のサイト（同率なら遷移の本数単位でランダム）。なければ None"""
        vac = occupancy[kt[:, 0], kt[:, 1]] == -1
        if not vac.any():
            return None
        cc = np.where(vac, z[kt[:, 0], kt[:, 1]], -1)
        m = cc.max()
        if m < self.c:
            return None
        return kt[self.rng.choice(np.flatnonzero(cc == m))]

    def _velocity_matching(self):
        """速度一致（式(8)）：速度一致近傍（自分を含む）にいる個体の直前の移動ベクトルの平均の向きを θ にする。
        平均が 0 なら θ はそのまま"""
        S = self.S
        d = self.last_displacement.astype(float)
        new_theta = np.empty(self.N, dtype=float)
        for k in range(self.N):
            x0, y0 = self.position[k]
            occ = self.occupancy[np.mod(x0 + self._dx_M, S), np.mod(y0 + self._dy_M, S)]
            occ = occ[occ != -1]
            if occ.size == 0:
                new_theta[k] = self.theta[k]
                continue
            mv = d[occ].mean(axis=0)
            new_theta[k] = self.theta[k] if np.allclose(mv, 0.0) else np.arctan2(mv[1], mv[0])
        self.theta = new_theta


# ======================================================================
# 評価用の関数（MAM_paper1.py と同じ）
# ======================================================================

def torus_diff(d, S):
    """トーラスをまたいだ差を (-S/2, S/2] に直す"""
    return (d + S / 2) % S - S / 2


def polarization1(displacement, L):
    """論文1の整列度（p.17）：変位ベクトルの平均の長さ / L"""
    return float(np.linalg.norm(displacement.mean(axis=0)) / L)


def density_grid(position, S, Ls):
    """論文1の密度（p.17）：空間を Ls×Ls の区画に分け、区画の中の最大個体数 / N"""
    n = S // Ls
    h = np.zeros((n, n), int)
    np.add.at(h, (np.minimum(position[:, 0] // Ls, n - 1), np.minimum(position[:, 1] // Ls, n - 1)), 1)
    return float(h.max() / len(position))


def simulate(n_steps, Ls=10, **kwargs):
    """
    n_steps 回まわして、整列度・密度（区画 Ls）・ルールの割合の時系列を返す。kwargs は CrabBestPaper1 の引数。
    返り値: pol (n_steps,), dens (n_steps,), rules (n_steps, 4)（相互予期 / 追従 / 自由移動 / 留まる の割合）
    """
    m = CrabBestPaper1(**kwargs)
    pol, dens, rules = [], [], []
    for _ in range(n_steps):
        m.step()
        pol.append(polarization1(m.last_displacement, m.L))
        dens.append(density_grid(m.position, m.S, Ls))
        rules.append(m.last_rule_counts)
    return np.array(pol), np.array(dens), np.array(rules) / m.N


# ======================================================================
# カニ時計
# ======================================================================

def make_stadium(S, xa, xb, yc, r):
    """中心線 (xa, yc)〜(xb, yc)、半径 r の形（xa=xb なら円）の外側を壁にする。返り値：壁 (S,S)、接線の向き θw (S,S)"""
    X, Y = np.meshgrid(np.arange(S), np.arange(S), indexing="ij")
    cx = np.clip(X, xa, xb)                                  # 中心線の上で一番近い点
    nx, ny = X - cx, Y - yc
    wall = np.hypot(nx, ny) >= r
    return wall, np.arctan2(ny, nx) + np.pi / 2             # 接線は中心線から外へ向かう向きに垂直


def nearest_tangents(wall, theta_w, R_W):
    """式(10b) の準備：床のサイトごとに、N_W（距離 R_W 以内）の中で一番近い壁サイトの θw を全部持っておく"""
    S = wall.shape[0]
    R = int(np.floor(R_W))
    off = [(dx, dy) for dx in range(-R, R + 1) for dy in range(-R, R + 1) if 0 < dx * dx + dy * dy <= R_W ** 2]
    table = {}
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
            table[(x, y)] = np.array(angs)
    return table


class CrabHourglassPaper1(CrabBestPaper1):
    """
    論文1版のカニ時計のモデル。CrabBestPaper1 の引数（N, L, P, alpha, c, R_Nf, R_M, seed）に加えて：

    arena_len : int, default 30     容器の中の長さ（x 方向、両端の半円を含む）
    arena_w : int, default 15       容器の中の幅（y 方向）
    R_W : float, default 2          壁を見る近傍 N_W の半径（ユークリッド距離）
    wall_dir : {"random", "weighted", "nearest", "once", "none"}, default "random"
        式(10a) で b と b+π のどちらにするか。"random" は文面どおり毎ステップ 1/2 ずつ、
        "weighted" は今の θ に近いほうが選ばれやすいランダム、"nearest" は今の θ に近いほう、"once" は N_W に入ったステップで 1/2 ずつ決めて N_W にいる間は同じほう
        （b は反時計回り、b+π は時計回りに当たるので、回る向きを1回だけ決めることになる）、
        "none" は比べる用（壁の接線を使わない。壁は入れないだけ）
    vm_source : {"disp", "theta"}, default "disp"
        速度一致（式(8)）で平均するもの。"disp" は近傍の直前の移動ベクトル（論文1 の今の一番よい版）、
        "theta" は近傍の θ（式(8) の記号どおり。単位ベクトルにして平均）

    Attributes（CrabBestPaper1 に加えて）
    wall : (S, S) bool              壁のサイト
    near_wall : (N,) bool           直前のステップで、式(10a) で θ を書き換えた個体
    x0, x1 : float                  容器の中の x の範囲（区画の数え方に使う）
    """

    def __init__(self, N=40, L=4.0, P=10, alpha=0.4, c=2, R_Nf=2, R_M=3, seed=None,
                 arena_len=30, arena_w=15, R_W=2.0, wall_dir="random", vm_source="disp"):
        if wall_dir not in ("random", "weighted", "nearest", "once", "none"):
            raise ValueError(f'wall_dir は "random" / "weighted" / "nearest" / "once" / "none" のどれか（指定値: {wall_dir!r}）')
        if vm_source not in ("disp", "theta"):
            raise ValueError(f'vm_source は "disp" / "theta" のどれか（指定値: {vm_source!r}）')
        margin = int(np.ceil(L)) + max(R_Nf, R_M) + 2           # 遷移・近傍が場の端に届かない厚さ
        S = arena_len + 2 * margin
        self.rng = np.random.default_rng(seed)
        self.N, self.S, self.L, self.P, self.alpha, self.c = N, S, L, P, alpha, c
        self.R_Nf, self.R_M, self.seed = R_Nf, R_M, seed
        self.arena_len, self.arena_w, self.R_W = arena_len, arena_w, R_W
        self.wall_dir, self.vm_source = wall_dir, vm_source
        self.t = 0

        # ---- 容器：両端が半円の細長い形 ----
        r = arena_w / 2
        yc = (S - 1) / 2
        self.x0, self.x1 = margin - 0.5, margin + arena_len - 0.5
        self.wall, self.theta_w = make_stadium(S, self.x0 + r, self.x1 - r, yc, r)
        self._nearest_tangents = nearest_tangents(self.wall, self.theta_w, R_W)

        # ---- 初期配置：容器の中のランダムなサイト、向きは一様乱数 ----
        floor = np.flatnonzero(~self.wall.ravel())
        if N > floor.size:
            raise ValueError(f"N({N}) が容器の中のサイト数({floor.size}) を超えています。")
        sites = self.rng.permutation(floor)[:N]
        self.position = np.stack([sites // S, sites % S], axis=1).astype(int)
        self.theta = self.rng.uniform(0.0, 2 * np.pi, size=N)

        # occupancy：個体の番号、空きは -1、壁は -2（相互予期・追従・自由移動は -1 のサイトにしか動かない）
        self.occupancy = -np.ones((S, S), dtype=int)
        self.occupancy[self.wall] = -2
        self.occupancy[self.position[:, 0], self.position[:, 1]] = np.arange(N)
        self.w_ma = np.zeros((S, S), dtype=int)
        self.near_wall = np.zeros(N, dtype=bool)
        self.wall_sense = np.zeros(N, dtype=int)                 # wall_dir="once"：0 なら b、1 なら b+π

        self.last_displacement = np.zeros((N, 2), dtype=int)
        self.last_rule_counts = (0, 0, 0, 0)
        self.move_counts = {"MA": 0, "follow": 0, "free": 0, "stay": 0}
        self._dx_Nf, self._dy_Nf = self._square_neighbor_offsets(R_Nf)
        self._dx_M, self._dy_M = self._square_neighbor_offsets(R_M)

    def step(self):
        """1ステップ進める：移動（相互予期 → 追従 → 自由移動） → 壁沿いの処理（式(10a)(10b)） → 速度一致（式(8)）"""
        old_position = self.position.copy()
        counts = self._move_all()
        self.last_displacement = self.position - old_position      # トーラスではないので補正しない
        self.last_rule_counts = counts
        for key, n in zip(("MA", "follow", "free", "stay"), counts):
            self.move_counts[key] += n
        self._wall_rule()
        self._velocity_matching()
        self.t += 1

    def _wall_rule(self):
        """
        式(10a)(10b)：N_W に壁がある個体は、一番近い壁サイトの接線の向き b（同じ距離なら Rd で1つ）か b+π を θ にする。
        このあと全員に速度一致をかける（論文1 の文面の順番）
        """
        was_near = self.near_wall.copy()
        self.near_wall[:] = False
        if self.wall_dir == "none":
            return
        for k in range(self.N):
            angs = self._nearest_tangents.get((int(self.position[k, 0]), int(self.position[k, 1])))
            if angs is None:
                continue
            b = angs[self.rng.integers(len(angs))] if len(angs) > 1 else angs[0]          # 式(10b)
            if self.wall_dir == "random":                                                # 式(10a)
                th = b + np.pi * self.rng.integers(2)
            elif self.wall_dir == "weighted":                                            # 今の向きに近いほうが選ばれやすい
                th = b if self.rng.random() < 0.5 * (1.0 + np.cos(b - self.theta[k])) else b + np.pi
            elif self.wall_dir == "once":                                                # N_W に入ったときだけ引く
                if not was_near[k]:
                    self.wall_sense[k] = self.rng.integers(2)
                th = b + np.pi * self.wall_sense[k]
            else:
                diff = np.abs((b - self.theta[k] + np.pi) % (2 * np.pi) - np.pi)
                th = b if diff <= np.pi / 2 else b + np.pi
            self.theta[k] = th % (2 * np.pi)
            self.near_wall[k] = True

    def _velocity_matching(self):
        """
        速度一致（式(8)）：速度一致近傍（自分を含む、半径 R_M の正方形）にいる個体の平均の向きを θ にする。
        vm_source="disp" は直前の移動ベクトル、"theta" は θ の単位ベクトルを平均する。平均が 0 なら θ はそのまま。
        壁（occupancy=-2）は近傍の個体に数えない
        """
        S = self.S
        if self.vm_source == "disp":
            vec = self.last_displacement.astype(float)
        else:
            vec = np.stack([np.cos(self.theta), np.sin(self.theta)], axis=1)
        new_theta = self.theta.copy()
        for k in range(self.N):
            x0, y0 = self.position[k]
            occ = self.occupancy[np.mod(x0 + self._dx_M, S), np.mod(y0 + self._dy_M, S)]
            occ = occ[occ >= 0]
            if occ.size == 0:
                continue
            mv = vec[occ].mean(axis=0)
            if not np.allclose(mv, 0.0):
                new_theta[k] = np.arctan2(mv[1], mv[0])
        self.theta = new_theta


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
    # もとのモデルが CrabSwarmPaper1(**BEST) と同じ軌跡になるか、カニ時計が壁に入らないかを確かめる
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "モデル検証"))     # 研究/モデル検証/
    from model.MAM_paper1 import CrabSwarmPaper1

    ok_all = True
    for kw in (dict(P=15, alpha=0.4, seed=3), dict(P=2, alpha=0.3, seed=0), dict(P=30, alpha=0.6, seed=7, N=150)):
        a = CrabBestPaper1(**kw)
        b = CrabSwarmPaper1(**kw, **BEST)
        a.run(300); b.run(300)
        same = (np.array_equal(a.position, b.position) and np.allclose(a.theta, b.theta)
                and a.move_counts == b.move_counts)
        ok_all &= same
        print(f"もとのモデル {kw}: CrabSwarmPaper1(**BEST) と同じ = {same}")
    for kw in (dict(wall_dir="random"), dict(wall_dir="nearest", vm_source="theta"), dict(wall_dir="once", vm_source="theta"),
               dict(wall_dir="weighted", vm_source="theta"), dict(wall_dir="none")):
        m = CrabHourglassPaper1(seed=0, **kw)
        inside = True
        for _ in range(300):
            m.step()
            inside &= not m.wall[m.position[:, 0], m.position[:, 1]].any()
        ok_all &= inside
        print(f"カニ時計 {kw}: 300 ステップで壁に入った個体なし = {inside}")
    print("すべて OK" if ok_all else "おかしいものがある")
