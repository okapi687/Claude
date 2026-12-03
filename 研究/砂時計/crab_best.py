"""
crab_best.py — 砂時計のもとにする相互予期モデル（論文1 の「今の一番よい版」、12/3 時点）

`研究/model/MAM_paper1.py` の CrabSwarmPaper1 から、次の設定で使う処理だけを取り出して1つにまとめたもの。
    alpha_scale=1, int_mode="round", ma_rule="sequential", vm_source="disp", popularity="transition"
（`研究/検証/report_scripts/planQ_paper1_readings.py` などの BEST と同じ。choose_by="vector"・follow_chain=False・
 free_wait=False は CrabSwarmPaper1 の既定値のまま）

乱数を引く順番も元と同じなので、同じ引数・同じ seed なら CrabSwarmPaper1(**BEST) と同じ軌跡になる
（確かめ方：`研究/砂時計/` で  py -3.14 crab_best.py ）。

元の設定から、文面どおり（MAM_paper1 の既定）と違うところ
  - Int を四捨五入（round）にする。文面（X ≤ x < X+1）は floor だが、floor だと遷移が平均 (−0.5, −0.5) ずれる
  - 速度一致（式(8)）で、近傍の直前の移動ベクトルを平均する（言葉の説明「平均の速度の向き」の読み方。式の記号は θ）
  - 人気度（式(3)）を遷移の本数で数える（p.7「the number of transitions reaching that site」の文面どおり）
  α はそのまま（ξ ∈ [-απ, απ]）、相互予期の競合は sequential（空いている次に人気のサイトへ何度でも動ける）。
  どれも先生の答え待ちのところがある（`研究/検証/README.md` 0.5 節）。

1ステップの流れ（論文1 p.7〜8、図2）
  可能的遷移を作る → 人気度を数える → 相互予期（全員） → 追従（全員） → 自由移動（全員） → 速度一致（式(8)）

使い方
    from crab_best import CrabBest, simulate
    m = CrabBest(N=100, S=50, P=10, alpha=0.4, seed=0)
    m.step()
    hist = m.run(600, record_history=True)     # 位置の履歴 (T+1, N, 2)
    pol, dens, rules = simulate(900, P=10, alpha=0.4, seed=0)

砂時計（壁・式(10a)(10b)）はまだ入っていない。場は S×S のトーラス。
"""
import numpy as np

# CrabSwarmPaper1 に渡すと同じモデルになる設定
BEST = dict(alpha_scale=1, int_mode="round", ma_rule="sequential", vm_source="disp", popularity="transition")


class CrabBest:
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
    n_steps 回まわして、整列度・密度（区画 Ls）・ルールの割合の時系列を返す。kwargs は CrabBest の引数。
    返り値: pol (n_steps,), dens (n_steps,), rules (n_steps, 4)（相互予期 / 追従 / 自由移動 / 留まる の割合）
    """
    m = CrabBest(**kwargs)
    pol, dens, rules = [], [], []
    for _ in range(n_steps):
        m.step()
        pol.append(polarization1(m.last_displacement, m.L))
        dens.append(density_grid(m.position, m.S, Ls))
        rules.append(m.last_rule_counts)
    return np.array(pol), np.array(dens), np.array(rules) / m.N


if __name__ == "__main__":
    # 元の CrabSwarmPaper1(**BEST) と同じ軌跡になるかを確かめる
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))     # 研究/
    from model.MAM_paper1 import CrabSwarmPaper1

    ok_all = True
    for kw in (dict(P=15, alpha=0.4, seed=3), dict(P=2, alpha=0.3, seed=0), dict(P=30, alpha=0.6, seed=7, N=150)):
        a = CrabBest(**kw)
        b = CrabSwarmPaper1(**kw, **BEST)
        a.run(300); b.run(300)
        same = (np.array_equal(a.position, b.position) and np.allclose(a.theta, b.theta)
                and a.move_counts == b.move_counts)
        ok_all &= same
        print(f"{kw}: CrabSwarmPaper1(**BEST) と同じ = {same}")
    print("すべて同じ" if ok_all else "違うものがある")
