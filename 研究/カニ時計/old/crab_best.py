"""
crab_best.py — 砂時計のもとにする相互予期モデル（論文2 のベストの設定、12/3 時点）

論文1 より論文2 のほうが論文の図によく合っているので、論文2 のモデルをもとにする（12/3 にユーザーが決めた）。
`研究/モデル検証/model/MAM_paper2.py` の CrabSwarmPaper2 から、PRESETS["best"] で使う処理だけを取り出して1つにまとめたもの。
    alpha_scale=2, int_mode="round"
（omega_on="principal"・dedupe_votes=True・spv_mode="int_vector"・static_vacancy=True・tiebreak="angle" は
 CrabSwarmPaper2 の既定値＝付録の文面どおりのまま）

乱数を引く順番も元と同じなので、同じ引数・同じ seed なら CrabSwarmPaper2(**PRESETS["best"]) と同じ軌跡になる
（確かめ方：`研究/砂時計/` で  py -3.14 crab_best.py ）。

付録の文面と違うのは2つだけ（先生の答え（11/24）：論文に合うならそれで進めてよい）
  - ξ の範囲を [-2απ, 2απ] にする（α 2倍。論文2 p.4「α=0.5 でほぼ全方向」に合わせた読み方。付録の式(3)は [-απ, απ]）
  - Int を四捨五入（round）にする。文面（X ≤ x < X+1）は floor だが、floor だと遷移が平均 (−0.5, −0.5) ずれ、
    どの条件でも整列してしまう
  流れ図どおりのサイト中心の相互予期（計画R）は、先生に確認中の候補なので入れていない。

1ステップの流れ（付録の式(1)〜(13)。速度一致はない）
  可能的遷移を作る（式(1)〜(3)） → 人気度（式(4)(5)、1個体1サイト1票） → 相互予期（式(6)〜(9)） → 追従（式(10)）
  → 自由移動（式(11)） → 基本ベクトルを自分の移動で更新（式(12)(13)、q = V_u + ω·v_u）

論文2 の図3 の3つの条件（CONDITIONS）
  青 P=10, α=0.1（ばらばら）／ 赤 P=40, α=0.2（一方向に進む群れ）／ 緑 P=40, α=0.5（その場にとどまる塊）

使い方
    from crab_best import CrabBest, CONDITIONS, simulate
    m = CrabBest(seed=0, **CONDITIONS["赤"])
    m.step()
    hist = m.run(600, record_history=True)     # 位置の履歴 (T+1, N, 2)
    pol, dens, rules = simulate(1500, seed=0, **CONDITIONS["赤"])

砂時計（壁・式(10a)(10b)）はまだ入っていない。場は S×S のトーラス。
注意：論文1 の砂時計の式(10a)(10b) は「θ を壁の接線の向きにしてから速度一致」と書いてあるが、
論文2 のモデルには速度一致がない（θ は式(13) で自分の移動から更新する）。砂時計を足すときに、
式(13) のあとで接線の向きに上書きする（A）か、式(13) の v_u の代わりに接線を使う（B）かを決める（00_論文の砂時計.md の3節）。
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


class CrabBest:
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
    n_steps 回まわして、整列度・密度・ルールの割合の時系列を返す。kwargs は CrabBest の引数（CONDITIONS も渡せる）。
    返り値: pol (n_steps,), dens (n_steps,), rules (n_steps, 4)（相互予期 / 追従 / 自由移動 / 留まる の割合）
    """
    m = CrabBest(**kwargs)
    pol, dens, rules = [], [], []
    for _ in range(n_steps):
        m.step()
        pol.append(polarization2(m.last_displacement))
        dens.append(density_paper2(m.position, m.S))
        rules.append(m.last_rule_counts)
    return np.array(pol), np.array(dens), np.array(rules) / m.N


if __name__ == "__main__":
    # 元の CrabSwarmPaper2(**PRESETS["best"]) と同じ軌跡になるかを確かめる
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "モデル検証"))     # 研究/モデル検証/
    from model.MAM_paper2 import CrabSwarmPaper2, PRESETS

    assert PRESETS["best"] == BEST, "MAM_paper2 の PRESETS['best'] が変わっている"
    ok_all = True
    for name, cond in CONDITIONS.items():
        for seed in (0, 3):
            a = CrabBest(seed=seed, **cond)
            b = CrabSwarmPaper2(seed=seed, **cond, **BEST)
            a.run(300); b.run(300)
            same = (np.array_equal(a.position, b.position) and np.allclose(a.theta, b.theta)
                    and a.move_counts == b.move_counts)
            ok_all &= same
            print(f"{name} seed={seed}: CrabSwarmPaper2(**PRESETS['best']) と同じ = {same}")
    print("すべて同じ" if ok_all else "違うものがある")
