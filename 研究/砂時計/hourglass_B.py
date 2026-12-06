"""
hourglass_B.py — 砂時計のモデル（B：壁の接線を式(13) に混ぜる、12/3）

crab_best.py の CrabBest（論文2 のベストの設定）に、論文1 の (d) Hourglass Condition（式(10a)(10b)）を足したもの。

論文の記述と実装の対応
  - 「w(x,y)=1 なら壁。個体は w=0 のサイトにしか入れない」
      → 壁のサイトは occupancy を -2 にしておく。相互予期・追従・自由移動はどれも「空き（-1）」のサイトにしか
        動かないので、壁には入れない（CrabBest の処理はそのまま使える）
  - 「壁のサイトごとに接線の向き θw(x,y) を決める」
      → 容器は両端が半円の細長い形（論文3 Fig.1A）。壁のサイトから容器の中心線（線分）に下ろした向きに垂直な向きを θw にする
  - 式(10b)「近傍 N_W の中で一番近い壁サイトの θw を b とする（同じ距離なら Rd で1つ）」
      → N_W は自分から距離 R_W 以内（ユークリッド距離）のサイト。一番近い壁サイトが複数あればランダムに1つ
  - 式(10a)「θ = Rd{b, b+π}」と「そのあと速度一致」
      → 論文2 のモデルには速度一致がないので、B の読み方にする：壁の近くの個体は、式(13) の v_u の代わりに
        接線の単位ベクトル t を使う。θ(t+1) = angle(V_u + ω·t)（壁から遠い個体は今までどおり angle(V_u + ω·v_u)）
  - b と b+π のどちらにするか（wall_dir）
      "random"   : 毎ステップ 1/2 ずつ（式(10a) の文面どおり）
      "weighted" : 今の基本ベクトルの向きに近いほうが選ばれやすいランダム。b と今の向きの角度の差を Δ として、
                   b を確率 (1+cosΔ)/2、b+π を確率 (1−cosΔ)/2 で選ぶ（同じ向きなら必ず b、直角なら 1/2 ずつ）
      "nearest"  : 今の基本ベクトルの向きに近いほうを必ず選ぶ（12/3 に最初に試した版。比べるために残す）
      "neighbor" : 近くの個体の直前の移動の平均の向きに近いほうを選ぶ（12/5）。近くの範囲は論文1 の速度一致近傍 N_M と同じ
                   半径 R_M の正方形（自分を含む）。平均するのは移動の単位ベクトル（式(13) の V_u と同じもの）。
                   論文1 の「θ を b か b+π にしたあと速度一致」で、近くとそろい直す役を、b と b+π の選び方に入れたもの。
                   平均が 0（だれも動いていない）なら "nearest" と同じく自分の向きに近いほう

論文に書いていないので仮に決めた値（どれも引数で変えられる）
  - 容器：中の長さ arena_len=30、幅 arena_w=15、N=40（12/6 に論文1 の図18・19 に合わせた。図18 の容器は 約30×15 サイト、
    図19 は N=40。04_論文1の図との比較.md）。12/3〜12/5 は 90×15・N=60（論文3 の 60 cm × 10 cm と同じ 6:1）で、
    そのときのスクリプト（oscillation_B.py・neighbor_check.py・movie_B.py）は arena_len=90・N=60 を明示して同じ結果になるようにしてある
  - R_W=2（N_W の半径。12/3 に 3 から変えた）
  - 初期配置は容器の中にランダム（init="random"）、真ん中の囲いで群れを作ってから放す（init="enclosure"、settle=300）、
    トーラスで作った群れを容器の真ん中に移す（init="swarm"、settle=1000）

場はトーラスではない。容器のまわりに L より厚い壁を置くので、遷移が場の端をまたぐことはない。

使い方
    from hourglass_B import CrabHourglassB, region_counts
    m = CrabHourglassB(seed=0, P=40, alpha=0.2, wall_dir="weighted")
    hist = m.run(2000, record_history=True)
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from crab_best import CrabBest  # noqa: E402


class CrabHourglassB(CrabBest):
    """
    砂時計のモデル（B）。CrabBest の引数（N, L, P, alpha, c, omega, seed）に加えて：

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

    Attributes（CrabBest に加えて）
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
        init="swarm"：CrabBest（同じ N・L・P・α・ω・seed、50×50 のトーラス）を settle ステップ動かして群れを作る。
        群れの真ん中を原点にして、直前の移動の平均の向きが +x になるように回し、容器の真ん中に置く。
        回して四捨五入したときに重なったり壁に入ったりした個体は、一番近い空いた床のサイトに置く。
        θ も同じ角度だけ回す
        """
        c = CrabBest(N=self.N, S=S_torus, L=self.L, P=self.P, alpha=self.alpha, c=self.c, omega=self.omega, seed=self.seed)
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
          壁から遠い個体：q = V_u + ω·v_u(k,t;0)（CrabBest と同じ）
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
