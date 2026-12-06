"""
hourglass_paper2.py — 論文2版の砂時計のモデル（12/6 にまとめ直した）

論文2 のベストの設定の相互予期モデル（CrabBestPaper2、トーラス）と、それに論文1 の (d) Hourglass Condition
（式(10a)(10b)）を足した砂時計のモデル（CrabHourglassPaper2）、測る関数を1つのファイルにまとめたもの。
12/3〜12/6 の `crab_best.py`（CrabBest）と `hourglass_B.py`（CrabHourglassB）をそのまま移した（`old/` に残してある）。
同じ引数・同じ seed なら、CrabBestPaper2 は CrabSwarmPaper2(**PRESETS["best"]) と、CrabHourglassPaper2 は
CrabHourglassB と同じ軌跡になる（確かめ方：`研究/砂時計/` で  py -3.14 model/hourglass_paper2.py ）。

■ もとにするモデル（CrabBestPaper2）：論文2 のベストの設定
  `研究/model/MAM_paper2.py` の CrabSwarmPaper2 から、PRESETS["best"]（alpha_scale=2, int_mode="round"）で使う処理だけを
  取り出したもの。付録の文面と違うのは2つだけ（先生の答え（11/24）：論文に合うならそれで進めてよい）
    - ξ の範囲を [-2απ, 2απ] にする（α 2倍。論文2 p.4「α=0.5 でほぼ全方向」に合わせた読み方。付録の式(3)は [-απ, απ]）
    - Int を四捨五入（round）にする。文面（X ≤ x < X+1）は floor だが、floor だと遷移が平均 (−0.5, −0.5) ずれる
  流れ図どおりのサイト中心の相互予期（計画R）は、先生に確認中の候補なので入れていない。
  1ステップの流れ（付録の式(1)〜(13)。速度一致はない）
    可能的遷移（式(1)〜(3)） → 人気度（式(4)(5)、1個体1サイト1票） → 相互予期（式(6)〜(9)） → 追従（式(10)）
    → 自由移動（式(11)） → 基本ベクトルを自分の移動で更新（式(12)(13)、q = V_u + ω·v_u）
  論文2 の図3 の3つの条件（CONDITIONS）：青 P=10, α=0.1 ／ 赤 P=40, α=0.2 ／ 緑 P=40, α=0.5

■ 砂時計（CrabHourglassPaper2）：B の読み方
  論文1 の式(10a)(10b) は「θ を壁の接線の向きにしてから速度一致」だが、論文2 のモデルには速度一致がないので、
  壁の近くの個体は式(13) の v_u の代わりに接線の単位ベクトルを使う（q = V_u + ω·接線）。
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
      "none"     : 比べる用。壁の接線を使わない（壁は入れないだけ）
  論文に書いていないので仮に決めた値（どれも引数で変えられる）
  - 容器：長さ arena_len=30・幅 arena_w=15、N=40（12/6 に論文1 の図18・19 に合わせた。12/5 までは 90×15・N=60）
  - R_W=2、初期配置は容器の中にランダム（init="random"）。"enclosure"（真ん中の囲いで群れを作ってから放す）、
    "swarm"（トーラスで作った群れを容器の真ん中に移す）もある
  場はトーラスではない。容器のまわりに L より厚い壁を置くので、遷移が場の端をまたぐことはない。

使い方
    import sys; sys.path.insert(0, "model")       # 研究/砂時計/ から
    from hourglass_paper2 import CrabHourglassPaper2, CONDITIONS, region_counts
    m = CrabHourglassPaper2(seed=0, wall_dir="neighbor", **CONDITIONS["赤"])
    hist = m.run(2000, record_history=True)
"""
import numpy as np

# CrabSwarmPaper2 に渡すと同じモデルになる設定（MAM_paper2.PRESETS["best"] と同じ）
BEST = dict(alpha_scale=2, int_mode="round")

CONDITIONS = {
    "青": dict(P=10, alpha=0.1),
    "赤": dict(P=40, alpha=0.2),
    "緑": dict(P=40, alpha=0.5),
}
COLORS = {"青": "tab:blue", "赤": "tab:red", "緑": "tab:green"}


class CrabBestPaper2:
    """
    論文2 のベストの設定のモデル。

    Parameters
    ----------
    N : int, default 100            個体数
    S : int, default 50             格子の一辺（S×S のトーラス）
    L : float, default 6            基本ベクトルの長さ
    P : int, default 40             可能的遷移の数
    alpha : float, default 0.2      変異角 α（論文の値をそのまま渡す。ξ は [-2απ, 2απ] の一様乱数）
    c : int, default 2              人気度の閾値（ζ ≧ c で相互予期が成立）
    omega : float, default 5.0      ω（式(13)）
    seed : int or None              乱数シード

    Attributes
    ----------
    position : (N, 2) int           現在の座標
    theta : (N,) float              基本ベクトルの向き
    last_displacement : (N, 2) int  直前のステップの変位（トーラスをまたいだ分は補正済み）
    last_rule_counts : tuple        直前のステップで 相互予期 / 追従 / 自由移動 / 留まる になった個体数
    move_counts : dict              これまでの累計（キーは "MA", "follow", "free", "stay"）
    """

    ALPHA_SCALE = 2.0      # ξ の範囲の倍率（α 2倍の読み方）

    def __init__(self, N=100, S=50, L=6.0, P=40, alpha=0.2, c=2, omega=5.0, seed=None):
        if N > S * S:
            raise ValueError(f"N({N}) が格子点の総数 S*S({S*S}) を超えています。")
        self.rng = np.random.default_rng(seed)
        self.N, self.S, self.L, self.P, self.alpha, self.c = N, S, L, P, alpha, c
        self.omega, self.seed = omega, seed
        self.t = 0

        # ---- 初期配置：重なりのないランダムな格子点、向きは一様乱数 ----
        all_sites = self.rng.permutation(S * S)[:N]
        self.position = np.stack([all_sites % S, all_sites // S], axis=1).astype(int)
        self.theta = self.rng.uniform(0.0, 2 * np.pi, size=N)

        # occupancy[x, y] = その格子にいる個体の番号、空きなら -1
        self.occupancy = -np.ones((S, S), dtype=int)
        self.occupancy[self.position[:, 0], self.position[:, 1]] = np.arange(N)

        # 付録の χ：wanderer（相互予期で動いた個体）が空けたサイト
        self.w_ma = np.zeros((S, S), dtype=int)

        self.last_displacement = np.zeros((N, 2), dtype=int)
        self.last_rule_counts = (0, 0, 0, 0)
        self.move_counts = {"MA": 0, "follow": 0, "free": 0, "stay": 0}

    # ------------------------------------------------------------------
    # 可能的遷移と人気度
    # ------------------------------------------------------------------

    def _generate_potential_transitions(self):
        """
        可能的遷移 v(k,t;i) = Int(L·η·(cos(θ+ξ), sin(θ+ξ)))、η∈[0,1]、ξ∈[-2απ, 2απ]（付録の式(1)〜(3)）。
        Int は四捨五入。i=0 は基本ベクトル（η=1, ξ=0）。返り値は 遷移先 (N,P,2) と 整数ベクトル (N,P,2)
        """
        N, P, S, L = self.N, self.P, self.S, self.L
        a = self.alpha * self.ALPHA_SCALE
        eta = self.rng.uniform(0.0, 1.0, size=(N, P))
        xi = self.rng.uniform(-a * np.pi, a * np.pi, size=(N, P))
        eta[:, 0] = 1.0
        xi[:, 0] = 0.0
        theta = self.theta[:, None]
        vx = np.round(L * eta * np.cos(theta + xi)).astype(int)
        vy = np.round(L * eta * np.sin(theta + xi)).astype(int)
        tx = np.mod(self.position[:, 0:1] + vx, S)
        ty = np.mod(self.position[:, 1:2] + vy, S)
        return np.stack([tx, ty], axis=-1), np.stack([vx, vy], axis=-1)

    def _compute_popularity(self, targets):
        """人気度 ζ(x,y;t)（付録の式(4)(5)）：同じ個体が同じサイトを何本選んでいても1票"""
        N, P, _ = targets.shape
        triples = np.unique(np.stack([np.repeat(np.arange(N), P),
                                      targets[:, :, 0].ravel(), targets[:, :, 1].ravel()], axis=1), axis=0)
        z = np.zeros((self.S, self.S), dtype=int)
        np.add.at(z, (triples[:, 1], triples[:, 2]), 1)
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
        self._update_principal_vector()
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
        N, S, c = self.N, self.S, self.c
        self.w_ma[:, :] = 0

        targets, vecs = self._generate_potential_transitions()
        z = self._compute_popularity(targets)
        self._pv_int = vecs[:, 0, :].copy()          # 式(13) の v(k,t;0)

        occupancy = self.occupancy.copy()
        vacant0 = self.occupancy == -1               # ステップ開始時に空いているサイト（式(5)）
        taken = np.zeros((S, S), dtype=bool)
        new_position = self.position.copy()
        cnt = [0, 0, 0, 0]

        # 各遷移と基本ベクトルとの角度の差（人気度が同率のときに使う）
        a = np.arctan2(vecs[:, :, 1], vecs[:, :, 0])
        ang = np.abs((a - a[:, :1] + np.pi) % (2 * np.pi) - np.pi)

        def move(k, nx, ny):
            x0, y0 = self.position[k]
            occupancy[x0, y0] = -1
            occupancy[nx, ny] = k
            new_position[k] = (nx, ny)

        order = [int(k) for k in self.rng.permutation(N)]
        wanderer = np.zeros(N, dtype=bool)

        # ---- 式(6)〜(9)：相互予期。ステップ開始時に空いていて、まだ誰も入っていないサイトのうち、
        #      人気度が最大（≧c）のサイトへ。同率なら基本ベクトルに向きが一番近いもの ----
        for k in order:
            tx, ty = targets[k, :, 0], targets[k, :, 1]
            ok = vacant0[tx, ty] & ~taken[tx, ty]
            if not ok.any():
                continue
            zz = np.where(ok, z[tx, ty], -1)
            m = zz.max()
            if m < c:
                continue
            cand = np.flatnonzero(zz == m)
            a_c = ang[k, cand]
            cand = cand[a_c <= a_c.min() + 1e-9]
            i = int(self.rng.choice(cand))
            self.w_ma[self.position[k][0], self.position[k][1]] = 1
            move(k, tx[i], ty[i])
            taken[tx[i], ty[i]] = True
            wanderer[k] = True
            cnt[0] += 1

        # ---- 式(10)：追従（自分の遷移先のうち、wanderer が空けたサイト）----
        rest = []
        for k in order:
            if wanderer[k]:
                continue
            tx, ty = targets[k, :, 0], targets[k, :, 1]
            ok = (self.w_ma[tx, ty] == 1) & (occupancy[tx, ty] == -1)
            if ok.any():
                s = int(self.rng.choice(np.unique(tx[ok] * S + ty[ok])))
                move(k, s // S, s % S)
                taken[s // S, s % S] = True
                cnt[1] += 1
            else:
                rest.append(k)

        # ---- 式(11)：自由移動（空いている遷移先へランダムに。サイト単位）。空きがなければ留まる ----
        for k in rest:
            tx, ty = targets[k, :, 0], targets[k, :, 1]
            ok = occupancy[tx, ty] == -1
            if ok.any():
                s = int(self.rng.choice(np.unique(tx[ok] * S + ty[ok])))
                move(k, s // S, s % S)
                taken[s // S, s % S] = True
                cnt[2] += 1
            else:
                cnt[3] += 1

        self.position = new_position
        self.occupancy = occupancy
        return tuple(cnt)

    def _update_principal_vector(self):
        """
        式(12)(13)：V = P(t+1) − P(t)、θ(t+1) = angle(q)、q = V_u + ω·v_u(k,t;0)。
        V_u は移動の単位ベクトル（留まった個体は 0）、v_u(k,t;0) は整数化した基本ベクトルの単位ベクトル
        """
        d = self.last_displacement.astype(float)
        norm = np.linalg.norm(d, axis=1)
        u = np.zeros((self.N, 2))
        mv = norm > 0
        u[mv] = d[mv] / norm[mv, None]

        spv = np.stack([np.cos(self.theta), np.sin(self.theta)], axis=1)
        pn = np.linalg.norm(self._pv_int, axis=1)
        ok = pn > 0
        spv[ok] = self._pv_int[ok] / pn[ok, None]

        q = u + self.omega * spv
        self.theta = np.arctan2(q[:, 1], q[:, 0])


# ======================================================================
# 評価用の関数（MAM_paper2.py と同じ）
# ======================================================================

def polarization2(displacement):
    """論文2の整列度：動いた個体の単位変位ベクトルの平均の長さ（0〜1）"""
    d = displacement.astype(float)
    n = np.linalg.norm(d, axis=1)
    m = n > 0
    if not m.any():
        return 0.0
    return float(np.linalg.norm((d[m] / n[m, None]).mean(axis=0)))


def density_paper2(position, S):
    """論文2の密度：周り3×3にいる個体数の平均（自分は含まない）"""
    g = np.zeros((S, S), dtype=int)
    g[position[:, 0], position[:, 1]] = 1
    nb = sum(np.roll(np.roll(g, i, 0), j, 1) for i in (-1, 0, 1) for j in (-1, 0, 1)) - g
    return float(nb[position[:, 0], position[:, 1]].mean())


def simulate(n_steps, **kwargs):
    """
    n_steps 回まわして、整列度・密度・ルールの割合の時系列を返す。kwargs は CrabBestPaper2 の引数（CONDITIONS も渡せる）。
    返り値: pol (n_steps,), dens (n_steps,), rules (n_steps, 4)（相互予期 / 追従 / 自由移動 / 留まる の割合）
    """
    m = CrabBestPaper2(**kwargs)
    pol, dens, rules = [], [], []
    for _ in range(n_steps):
        m.step()
        pol.append(polarization2(m.last_displacement))
        dens.append(density_paper2(m.position, m.S))
        rules.append(m.last_rule_counts)
    return np.array(pol), np.array(dens), np.array(rules) / m.N


# ======================================================================
# 砂時計
# ======================================================================

class CrabHourglassPaper2(CrabBestPaper2):
    """
    論文2版の砂時計のモデル（B の読み方）。CrabBestPaper2 の引数（N, L, P, alpha, c, omega, seed）に加えて：

    arena_len : int, default 30     容器の中の長さ（x 方向、両端の半円を含む。12/5 までの既定は 90）
    arena_w : int, default 15       容器の中の幅（y 方向）
    R_W : float, default 2          壁を見る近傍 N_W の半径（ユークリッド距離）
    wall_dir : {"random", "weighted", "nearest", "neighbor", "none"}, default "random"
        b と b+π のどちらを選ぶか。"random" は式(10a) の文面どおり毎ステップ 1/2 ずつ、
        "weighted" は今の向きに近いほうが選ばれやすいランダム、"nearest" は近いほうを必ず選ぶ、
        "neighbor" は近く（半径 R_M の正方形、自分を含む）の個体の移動の平均の向きに近いほうを選ぶ。
        "none" は比べるための版で、壁の接線を使わない（壁は入れないだけ。式(10a)(10b) なし）
    init : {"random", "enclosure"}, default "random"
        初期配置。"random" は容器の中にランダム。"enclosure" は容器の真ん中の円い囲い（直径＝容器の幅）の中に
        ランダムに置き、囲いの中で settle ステップ動かして群れを作ってから囲いを外す（論文3 3.1節の手順）。
        囲いの壁でも式(10a)(10b) を使う。囲いを外した時点を t=0 にする。
        "swarm" は、壁のないトーラス（50×50）で settle ステップ動かして群れを作り、進む向きが容器の長い向きに
        なるように回して容器の真ん中に置く（「群れができたところから」始める。論文にはない手順）
    settle : int or None            群れを作るステップ数。None なら enclosure 300、swarm 1000
    R_M : int, default 3            wall_dir="neighbor" で平均を取る近傍の半径（論文1 の速度一致近傍 N_M と同じ既定値）

    Attributes（CrabBestPaper2 に加えて）
    wall : (S, S) bool              壁のサイト
    near_wall : (N,) bool           直前のステップで、壁の接線を使った個体
    x0, x1 : float                  容器の中の x の範囲（区画の数え方に使う）
    """

    def __init__(self, N=40, L=6.0, P=40, alpha=0.2, c=2, omega=5.0, seed=None,
                 arena_len=30, arena_w=15, R_W=2.0, wall_dir="random", init="random", settle=None, R_M=3):
        if wall_dir not in ("random", "weighted", "nearest", "neighbor", "none"):
            raise ValueError(f'wall_dir は "random" / "weighted" / "nearest" / "neighbor" / "none" のどれか（指定値: {wall_dir!r}）')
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
        init="swarm"：CrabBestPaper2（同じ N・L・P・α・ω・seed、50×50 のトーラス）を settle ステップ動かして群れを作る。
        群れの真ん中を原点にして、直前の移動の平均の向きが +x になるように回し、容器の真ん中に置く。
        回して四捨五入したときに重なったり壁に入ったりした個体は、一番近い空いた床のサイトに置く。
        θ も同じ角度だけ回す
        """
        c = CrabBestPaper2(N=self.N, S=S_torus, L=self.L, P=self.P, alpha=self.alpha, c=self.c, omega=self.omega, seed=self.seed)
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

    def _update_principal_vector(self):
        """
        式(12)(13) に式(10a)(10b) を混ぜたもの（B の読み方）。
          壁から遠い個体：q = V_u + ω·v_u(k,t;0)（CrabBestPaper2 と同じ）
          N_W に壁がある個体：q = V_u + ω·t、t は b か b+π の向きの単位ベクトル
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

        self.near_wall[:] = False
        for k in (range(self.N) if self.wall_dir != "none" else ()):
            angs = self._nearest_tangents.get((int(self.position[k, 0]), int(self.position[k, 1])))
            if angs is None:
                continue
            b = angs[self.rng.integers(len(angs))] if len(angs) > 1 else angs[0]      # 式(10b)
            if self.wall_dir == "random":                                            # 式(10a)
                th = b + np.pi * self.rng.integers(2)
            else:
                cur = np.arctan2(spv[k, 1], spv[k, 0])                               # 今の基本ベクトルの向き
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

        q = u + self.omega * spv
        self.theta = np.arctan2(q[:, 1], q[:, 0])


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
    import sys
    from pathlib import Path
    here = Path(__file__).resolve().parent
    sys.path.insert(0, str(here.parents[1]))                  # 研究/
    sys.path.insert(0, str(here.parent / "old"))              # 研究/砂時計/old
    from model.MAM_paper2 import CrabSwarmPaper2, PRESETS
    from hourglass_B import CrabHourglassB

    assert PRESETS["best"] == BEST, "MAM_paper2 の PRESETS['best'] が変わっている"
    ok_all = True
    for name, cond in CONDITIONS.items():
        a = CrabBestPaper2(seed=3, **cond)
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
        print(f"砂時計 {kw}: CrabHourglassB と同じ = {same}")
    print("すべて同じ" if ok_all else "違うものがある")
