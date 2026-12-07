"""
MAM_paper2_best.py — 論文2（Murakami et al. 2017, Sci. Rep. 7:46447 + 付録 S1）の「今のベストの設定」だけを1つにまとめたモデル（12/4）。

MAM_paper2.py の CrabSwarmPaper2(**PRESETS["best"]) と同じ処理から、切り替えオプションを取り除いて読みやすくしたもの。
乱数を引く順番も同じなので、同じ引数・同じ seed なら CrabSwarmPaper2(**PRESETS["best"]) と同じ軌跡になる
（確かめ方はファイルの最後。研究/ で  python -m model.MAM_paper2_best）。
挙動の説明は 研究/検証/論文2/ベストのモデルの挙動.html にある。

■ ベストの設定（付録の文面との違いは ★ の2つ）
  ★ α 2倍     : ξ を [-2απ, 2απ] から引く（文面は [-απ, απ]）。「α=0.5 でほぼ全方向」（本文 p.4）に合わせた読み方
  ★ round     : 式(2) の Int を四捨五入にする（文面 X ≤ x < X+1 は floor。floor だと遷移が平均 (−0.5, −0.5) ずれる）
  ・ω は式(13)どおり : q = V_u + ω·v_u(k,t;0)（新しい向き＝今の移動の向き + ω × 今の基本ベクトルの向き）
  ・人気度は1個体1票 : 同じ個体が同じサイトを何本の遷移で選んでいても1票
  ・相互予期の行き先はステップ開始時に空いていたサイトだけ（式(5)）
  ・人気度が同率なら、基本ベクトルに向きが一番近い遷移を選ぶ
  先生の答え（11/24）：α 2倍と round は、論文に合うならそれで進めてよい。

■ 1ステップの流れ
  (1) 可能的遷移を P 本作る（式(1)〜(3)）
  (2) 人気度 ζ を数える（式(4)(5)）
  (3) 相互予期：ランダムな順に、空いているサイトのうち一番人気のサイトへ（ζ ≧ c のときだけ）（式(6)〜(9)）
  (4) 追従：相互予期で動いた個体（wanderer）が空けたサイトが自分の遷移先にあれば、そこへ（式(10)）
  (5) 自由移動：自分の遷移先のうち空いているサイトへランダムに（式(11)）。どこも空いていなければ留まる
  (6) 基本ベクトルの向きを、自分の移動と今の向きで更新（式(12)(13)）

使い方
    from model.MAM_paper2_best import CrabSwarmPaper2Best, CONDITIONS, simulate
    m = CrabSwarmPaper2Best(seed=0, **CONDITIONS["赤"])
    m.run(1500)
    pol, dens, rules = simulate(1500, seed=0, **CONDITIONS["赤"])

■ 論文2 の図3 の3つの条件（CONDITIONS）
  青 P=10, α=0.1（ばらばら）／ 赤 P=40, α=0.2（一方向に進む群れ）／ 緑 P=40, α=0.5（その場にとどまる塊）
"""
import numpy as np


CONDITIONS = {
    "青": dict(P=10, alpha=0.1),
    "赤": dict(P=40, alpha=0.2),
    "緑": dict(P=40, alpha=0.5),
}
COLORS = {"青": "tab:blue", "赤": "tab:red", "緑": "tab:green"}
ALPHA_SCALE = 2.0      # ★ α 2倍


class CrabSwarmPaper2Best:
    """
    論文2 のベストの設定のモデル（α 2倍・round・ω 式どおり・1個体1票）。

    Parameters
    ----------
    N : int, default 100            個体数
    S : int, default 50             格子の一辺（S×S のトーラス）
    L : float, default 6            基本ベクトルの長さ
    P : int, default 40             可能的遷移の数（基本ベクトルそのものを含む）
    alpha : float, default 0.2      変異角 α（論文の値をそのまま渡す。中で2倍にする）
    c : int, default 2              人気度の閾値（ζ ≧ c で相互予期が成立）
    omega : float, default 5.0      ω（式(13)。大きいほど今の向きを保つ）
    seed : int or None              乱数シード

    Attributes
    ----------
    position : (N, 2) int           現在の座標
    theta : (N,) float              基本ベクトルの向き
    last_displacement : (N, 2) int  直前のステップの変位（トーラスをまたいだ分は補正済み）
    last_rule_counts : tuple        直前のステップで 相互予期 / 追従 / 自由移動 / 留まる になった個体数
    last_rule : (N,) int            直前のステップで各個体が使ったルール（0 相互予期 / 1 追従 / 2 自由移動 / 3 留まる）
    last_targets : (N, P, 2) int    直前のステップの可能的遷移の行き先（図を描くとき用）
    move_counts : dict              これまでの累計（キーは "MA", "follow", "free", "stay"）
    """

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
        self.last_targets = None
        self.last_rule = np.full(N, 3, dtype=int)
        self.move_counts = {"MA": 0, "follow": 0, "free": 0, "stay": 0}

    # ------------------------------------------------------------------
    # (1)(2) 準備：可能的遷移と人気度
    # ------------------------------------------------------------------

    def _generate_potential_transitions(self):
        """
        (1) 可能的遷移 v(k,t;i) = Int(L·η·(cos(θ+ξ), sin(θ+ξ)))（付録の式(1)〜(3)）
            η ∈ [0, 1]、ξ ∈ [-2απ, 2απ]（★ α 2倍）、Int は四捨五入（★ round）。
            i=0 は基本ベクトルそのもの（η=1, ξ=0）。
        返り値：遷移先 (N,P,2) と 整数ベクトル (N,P,2)
        """
        N, P, S, L = self.N, self.P, self.S, self.L
        a = self.alpha * ALPHA_SCALE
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
        """(2) 人気度 ζ(x,y;t)（付録の式(4)(5)）。同じ個体が同じサイトを何本選んでいても1票"""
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
        """(3)〜(5)：相互予期 → 追従 → 自由移動 の順に、全員の行き先を決める"""
        N, S, c = self.N, self.S, self.c
        self.w_ma[:, :] = 0

        targets, vecs = self._generate_potential_transitions()
        z = self._compute_popularity(targets)
        self._pv_int = vecs[:, 0, :].copy()          # 式(13) の v(k,t;0)（整数化した基本ベクトル）
        self.last_targets = targets

        occupancy = self.occupancy.copy()
        vacant0 = self.occupancy == -1               # ステップ開始時に空いているサイト
        taken = np.zeros((S, S), dtype=bool)         # このステップですでに誰かが入ったサイト
        new_position = self.position.copy()
        cnt = [0, 0, 0, 0]
        rule = np.full(N, 3, dtype=int)

        # 各遷移と基本ベクトルの向きの差（人気度が同率のときに使う）
        a = np.arctan2(vecs[:, :, 1], vecs[:, :, 0])
        ang = np.abs((a - a[:, :1] + np.pi) % (2 * np.pi) - np.pi)

        def move(k, nx, ny):
            x0, y0 = self.position[k]
            occupancy[x0, y0] = -1
            occupancy[nx, ny] = k
            new_position[k] = (nx, ny)

        order = [int(k) for k in self.rng.permutation(N)]
        wanderer = np.zeros(N, dtype=bool)

        # ---- (3) 式(6)〜(9)：相互予期 ----
        for k in order:
            tx, ty = targets[k, :, 0], targets[k, :, 1]
            ok = vacant0[tx, ty] & ~taken[tx, ty]
            if not ok.any():
                continue
            zz = np.where(ok, z[tx, ty], -1)
            m = zz.max()
            if m < c:                                # 一番人気でも c 票に届かなければ相互予期しない
                continue
            cand = np.flatnonzero(zz == m)
            a_c = ang[k, cand]                       # 同率なら基本ベクトルに向きが一番近いもの
            cand = cand[a_c <= a_c.min() + 1e-9]
            i = int(self.rng.choice(cand))
            self.w_ma[self.position[k][0], self.position[k][1]] = 1
            move(k, tx[i], ty[i])
            taken[tx[i], ty[i]] = True
            wanderer[k] = True
            rule[k] = 0
            cnt[0] += 1

        # ---- (4) 式(10)：追従（自分の遷移先のうち、wanderer が空けたサイト）----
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
                rule[k] = 1
                cnt[1] += 1
            else:
                rest.append(k)

        # ---- (5) 式(11)：自由移動 ----
        for k in rest:
            tx, ty = targets[k, :, 0], targets[k, :, 1]
            ok = occupancy[tx, ty] == -1
            if ok.any():
                s = int(self.rng.choice(np.unique(tx[ok] * S + ty[ok])))
                move(k, s // S, s % S)
                taken[s // S, s % S] = True
                rule[k] = 2
                cnt[2] += 1
            else:
                cnt[3] += 1                          # その場に留まる

        self.position = new_position
        self.occupancy = occupancy
        self.last_rule = rule
        return tuple(cnt)

    def _update_principal_vector(self):
        """
        (6) 式(12)(13)：V = P(t+1) − P(t)、q = V_u + ω·v_u(k,t;0)、θ(t+1) = angle(q)
            V_u は移動の単位ベクトル（留まった個体は 0）、v_u(k,t;0) は整数化した基本ベクトルの単位ベクトル。
            ω=5 なので、新しい向きは「今の向き」が5、「今動いた向き」が1 の重みの合成になる。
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
    n_steps 回まわして、整列度・密度・ルールの割合の時系列を返す。kwargs は CrabSwarmPaper2Best の引数。
    返り値: pol (n_steps,), dens (n_steps,), rules (n_steps, 4)
            rules の列は 相互予期 / 追従 / 自由移動 / 留まる の割合
    """
    m = CrabSwarmPaper2Best(**kwargs)
    pol, dens, rules = [], [], []
    for _ in range(n_steps):
        m.step()
        pol.append(polarization2(m.last_displacement))
        dens.append(density_paper2(m.position, m.S))
        rules.append(m.last_rule_counts)
    return np.array(pol), np.array(dens), np.array(rules) / m.N


if __name__ == "__main__":
    # MAM_paper2 の PRESETS["best"] と同じ軌跡になるかを確かめる（研究/ で  python -m model.MAM_paper2_best）
    from model.MAM_paper2 import CrabSwarmPaper2, PRESETS
    for name, cond in CONDITIONS.items():
        a = CrabSwarmPaper2Best(seed=3, **cond)
        b = CrabSwarmPaper2(seed=3, **cond, **PRESETS["best"])
        a.run(300); b.run(300)
        same = np.array_equal(a.position, b.position) and np.allclose(a.theta, b.theta)
        print(f"{name}: MAM_paper2 の best と同じ = {same}")
