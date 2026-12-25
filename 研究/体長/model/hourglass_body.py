"""
hourglass_body.py — 体長の異なる個体を混ぜるカニ時計のモデル（12/25、体1）

土台は CrabHourglassPaper2（研究/カニ時計/model/hourglass_paper2.py、書き換えない）。大きいカニを n_large 匹混ぜる。
大きいカニの基本の形は「2×2 マスを占める ＋ 先に処理する」（BASE_LARGE）。
大きいカニが 0 匹、または性質が小さいカニと同じなら、同じ seed で土台とまったく同じ軌跡になる。
論文に体長の違う個体の記述はないので、下の決まりはどれも仮定（理由は 実装案.md の 4・5 節）。

■ 大きいカニの性質（large に書く。書かなかったものは小さいカニと同じ）
  size      : 一辺のマス数（1〜3。2 なら 2×2）
  priority  : 大きいほど先に処理する（小さいカニは 0。同じ優先度の中はランダムな順のまま）
  vote      : 票の重み（小さいカニは 1）
  L, P, alpha : 論文2 付録の式(1)〜(3) の L・P・α
  n_act     : 1ステップに動く回数
  move_prob : そのステップに動く確率。動かない個体は票も入れない

■ size×size の決まり（1×1 なら今の式と同じ）
  位置     : 左下のマスを position とする。測るときは体の中心 centers() を使う
  遷移     : position に v を足す。体の形と向きは変えない（式(1)〜(3)）
  投票     : 行き先で占めるマスのそれぞれに vote 票。同じマスには1個体1回だけ（式(4)(5)）。
             vote_mode="split" なら、1マスあたり vote / size² 票
  入れる先 : 占めるマスがすべて空き。自分が今いるマスは空きとみなす。動かない遷移は候補にしない
  相互予期 : 新しく入るマスの票の平均が一番高い行き先へ。平均が c 以上のときだけ（式(6)〜(9)）
  追従     : 新しく入るマスのうち1つ以上が、相互予期で動いた個体の空けたマス（式(10)）。
             体が残っているマスは、空けたマスに数えない
  壁       : 占めるマスのどれかから R_W 以内に壁があれば、体に一番近い壁の接線を使う（式(10a)(10b)）
  初期配置 : 大きいカニを先に、次に小さいカニを、空いた場所へランダムに置く

■ 2回行動（n_act=2）
  全員が動いたあと、大きいカニだけが今の位置から遷移を引き直して、相互予期 → 追従 → 自由移動 をもう一度行う。
  人気度は、2回目に動かない個体の票を残し、動く個体の票だけ数え直す。追従の「空けたマス」は2回目の中で空いたものだけ。
  向きの更新は最後に1回だけ、2回分を合わせた移動で行う（式(12) の V = P(t+1) − P(t) のまま）

使い方（研究/ で）
    py -3.14 体長/model/hourglass_body.py            # 大 0 匹で土台と同じ軌跡かを確かめる
    m = CrabHourglassBody(n_large=10, seed=0, **FINAL)                         # 2×2 ＋ 先に処理
    m = CrabHourglassBody(n_large=10, large=dict(size=2), seed=0, **FINAL)     # 2×2 だけ
    m = CrabHourglassBody(n_large=10, large={}, seed=0, **FINAL)               # 印だけ（性質は小さいカニと同じ）
    region_counts(m.centers(), m.x0, m.x1)                                     # 測るときは体の中心で
くわしい確かめは scripts/check_body_model.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "カニ時計" / "model"))     # 研究/カニ時計/model/
from hourglass_paper2 import FINAL, CrabHourglassPaper2, region_counts  # noqa: E402,F401
from MAM_basic_paper2_best import ALPHA_SCALE  # noqa: E402

BASE_LARGE = dict(size=2, priority=1)      # 大きいカニの基本の形（12/25 に決めた）
EPS = 1e-9                                 # 票の平均・1/4 票を比べるときの丸め誤差の分


class CrabHourglassBody(CrabHourglassPaper2):
    """
    体長の異なる個体を混ぜるカニ時計。CrabHourglassPaper2 の引数に加えて：

    n_large : int, default 0          大きいカニの数。番号 0〜n_large-1 が大きいカニ
    large : dict or None              大きいカニの性質（モジュールの説明を参照）。None なら BASE_LARGE、{} なら小さいカニと同じ
    vote_mode : {"full", "split"}     占めるマスに1票ずつか、size² で割った票ずつか

    init="random"・update="seq"・c_up=None だけに対応（ほかはエラー）。size > 1 では wall_dir="neighbor" も使えない。

    Attributes（CrabHourglassPaper2 に加えて）
    is_large : (N,) bool              大きいカニ
    traits : dict of (N,)             個体ごとの性質
    last_active : (N,) bool           直前のステップで動く番があった個体（move_prob で外れたら False）
    last_rule_counts, move_counts     2回行動では2回目の分も数える。last_rule は最後の行動のルール
    """

    def __init__(self, N=40, L=6.0, P=40, alpha=0.2, seed=None, n_large=0, large=None, vote_mode="full", **kw):
        small = dict(size=1, priority=0, vote=1.0, L=L, P=P, alpha=alpha, n_act=1, move_prob=1.0)
        large = dict(BASE_LARGE if large is None else large)
        if set(large) - set(small):
            raise ValueError(f"large に書けるのは {list(small)}（指定値: {sorted(set(large) - set(small))}）")
        big = {**small, **large}
        if not 0 <= n_large <= N:
            raise ValueError(f"n_large は 0〜N（指定値: {n_large}）")
        if big["size"] not in (1, 2, 3) or int(big["n_act"]) != big["n_act"] or big["n_act"] < 1:
            raise ValueError("size は 1〜3、n_act は 1 以上の整数")
        if int(big["P"]) != big["P"] or big["P"] < 1 or not 0 <= big["move_prob"] <= 1 or big["vote"] < 0:
            raise ValueError("P は 1 以上の整数、move_prob は 0〜1、vote は 0 以上")
        if vote_mode not in ("full", "split"):
            raise ValueError(f'vote_mode は "full" / "split" のどちらか（指定値: {vote_mode!r}）')
        if kw.get("init", "random") != "random" or kw.get("update", "seq") != "seq" or kw.get("c_up") is not None:
            raise ValueError('init="random"・update="seq"・c_up=None だけに対応している')
        has_body = n_large > 0 and big["size"] > 1
        if has_body and kw.get("wall_dir") == "neighbor":
            raise ValueError('size > 1 では wall_dir="neighbor" は使えない')

        # 場のまわりの壁の厚さは L で決まるので、一番大きい L で作ってから、小さいカニの L に戻す
        super().__init__(N=N, L=max(L, big["L"]) if n_large else L, P=P, alpha=alpha, seed=seed, **kw)
        self.L, self.vote_mode, self.n_large = L, vote_mode, n_large
        self.is_large = np.arange(N) < n_large
        self.traits = {k: np.where(self.is_large, big[k], small[k]) for k in small}
        self.last_active = np.ones(N, dtype=bool)

        S = self.S
        # 体のマス：左下のマスの通し番号（x*S+y）に足す数。size ごとに持つ
        self._offsets = {s: (np.arange(s)[:, None] * S + np.arange(s)).ravel() for s in {1, big["size"]}}
        self._tangents = {s: self._nearest_tangents if s == 1 else self._body_tangents(s) for s in self._offsets}
        if has_body:
            self._place()

    # ------------------------------------------------------------------
    # 体
    # ------------------------------------------------------------------

    def body_cells(self, k):
        """個体 k が占めるマス (size², 2)"""
        return np.stack(np.divmod(self._cells(k), self.S), axis=1)

    def centers(self):
        """体の中心 (N, 2)。区画の個体数・集団の位置は、これで数える"""
        return self.position + (self.traits["size"][:, None] - 1) / 2

    def _cells(self, k):
        x, y = self.position[k]
        return x * self.S + y + self._offsets[int(self.traits["size"][k])]

    def _place(self):
        """初期配置：優先度に関係なく、大きいカニを先に、次に小さいカニを、空いた場所へランダムに置く"""
        S = self.S
        occ = np.where(self.wall, -2, -1).ravel()
        for k in range(self.N):                                   # 番号の小さいほうが大きいカニ
            off = self._offsets[int(self.traits["size"][k])]
            floor = np.flatnonzero(occ == -1)
            ok = floor[(occ[floor[:, None] + off] == -1).all(1)]
            if not len(ok):
                raise ValueError(f"{k} 匹目を置く場所がない（大 {self.n_large}・N={self.N} は容器に対して多すぎる）")
            s = int(self.rng.choice(ok))
            occ[s + off] = k
            self.position[k] = divmod(s, S)
        self.occupancy = occ.reshape(S, S)

    def _body_tangents(self, size):
        """式(10b) の表の size×size 版：左下のマスごとに、体から R_W 以内で一番近い壁サイトの θw（同じ距離なら全部）"""
        S, R = self.S, int(np.floor(self.R_W))
        off = [(dx, dy) for dx in range(-R, R + 1) for dy in range(-R, R + 1) if 0 < dx * dx + dy * dy <= self.R_W ** 2]
        table = {}
        for x, y in np.argwhere(~self.wall):
            cells = [(x + i, y + j) for i in range(size) for j in range(size)]
            if any(self.wall[c] for c in cells):
                continue
            dist = {}                                             # 壁サイト → 体の一番近いマスからの距離の2乗
            for cx, cy in cells:
                for dx, dy in off:
                    w = (int(cx + dx), int(cy + dy))
                    if self.wall[w]:
                        dist[w] = min(dist.get(w, np.inf), dx * dx + dy * dy)
            if dist:
                m = min(dist.values())
                table[(int(x), int(y))] = np.array([self.theta_w[w] for w in sorted(dist) if dist[w] == m])
        return table

    # ------------------------------------------------------------------
    # 1ステップ
    # ------------------------------------------------------------------

    def _generate_potential_transitions(self):
        """式(1)〜(3)。L・P・α を個体ごとに変える。P は一番大きい値の分だけ引き、余りは _move_all で使わない"""
        tr, N, P = self.traits, self.N, int(self.traits["P"].max())
        a = tr["alpha"][:, None] * ALPHA_SCALE
        eta = self.rng.uniform(0.0, 1.0, size=(N, P))
        xi = self.rng.uniform(-a * np.pi, a * np.pi, size=(N, P))
        eta[:, 0] = 1.0
        xi[:, 0] = 0.0
        L, theta = tr["L"][:, None], self.theta[:, None]
        v = np.stack([np.round(L * eta * np.cos(theta + xi)), np.round(L * eta * np.sin(theta + xi))], axis=-1).astype(int)
        return self.position[:, None, :] + v, v

    def _count_votes(self, targets, who):
        """式(4)(5)。who の個体の票だけを数える。行き先で占めるマスのそれぞれに、1個体1回"""
        S2 = self.S * self.S
        tr = self.traits
        valid = np.arange(targets.shape[1]) < tr["P"][:, None]
        z = np.zeros(S2)
        for size, off in self._offsets.items():
            ks = np.flatnonzero(who & (tr["size"] == size))
            if not len(ks):
                continue
            cells = (targets[ks, :, 0] * self.S + targets[ks, :, 1])[:, :, None] + off
            key = np.unique((ks[:, None, None] * S2 + cells)[valid[ks]])
            k, cell = np.divmod(key, S2)
            w = tr["vote"][k] / (size * size if self.vote_mode == "split" else 1)
            z += np.bincount(cell, weights=w, minlength=S2)
        return z.reshape(self.S, self.S)

    def _move_all(self):
        """全員が1回動く。n_act が 2 以上の個体は、そのあとでもう一度動く"""
        tr, N = self.traits, self.N
        active = np.ones(N, dtype=bool)
        if (tr["move_prob"] < 1).any():
            active = self.rng.random(N) < tr["move_prob"]
        self.last_active = active
        self.last_rule = np.full(N, 3, dtype=int)
        counts = np.zeros(4, dtype=int)
        counts[3] = np.sum(~active)                               # 動く番がなかった個体は「留まる」に数える
        z_rest = None
        for act in range(int(tr["n_act"].max())):
            who = active & (tr["n_act"] > act)
            targets, vecs = self._generate_potential_transitions()
            if act == 0:
                self._pv_int = vecs[:, 0, :].copy()               # 式(13) の v(k,t;0)
                self.last_targets = targets
            else:                                                 # 2回目に動かない個体の票は、最後に入れたものを残す
                left = prev_who & ~who
                z_rest = z_rest + self._count_votes(prev_targets, left)
            z = self._count_votes(targets, who) + (0 if act == 0 else z_rest)
            if act == 0:
                z_rest = np.zeros_like(z)
            counts += self._act(who, targets, vecs, z)
            prev_who, prev_targets = who, targets
        return tuple(int(n) for n in counts)

    def _act(self, who, targets, vecs, z):
        """式(6)〜(11)：who の個体を、相互予期 → 追従 → 自由移動 の順に動かす。返り値：ルールごとの個体数"""
        S, tr = self.S, self.traits
        z = z.ravel()
        occ = self.occupancy.ravel().copy()
        vacant0 = occ == -1                                       # 始めに空いているマス
        taken = np.zeros(S * S, dtype=bool)                       # もう誰かが入ったマス
        left = np.zeros(S * S, dtype=bool)                        # 付録の χ：相互予期で動いた個体が空けたマス
        cnt = np.zeros(4, dtype=int)

        a = np.arctan2(vecs[:, :, 1], vecs[:, :, 0])
        ang = np.abs((a - a[:, :1] + np.pi) % (2 * np.pi) - np.pi)

        order = self.rng.permutation(self.N)
        order = order[np.argsort(-tr["priority"][order], kind="stable")]     # 優先度の高い順（同じならランダムのまま）
        order = [int(k) for k in order if who[k]]

        def candidates(k):
            """返り値：行き先（左下のマス）(P,)、占めるマス (P, size²)、そのうち今の体にないマス (P, size²)"""
            t = targets[k, :int(tr["P"][k])]
            site = t[:, 0] * S + t[:, 1]
            cells = site[:, None] + self._offsets[int(tr["size"][k])]
            return site, cells, occ[cells] != k

        def move(k, site, rule):
            old, new = self._cells(k), site + self._offsets[int(tr["size"][k])]
            occ[old] = -1
            occ[new] = k
            taken[new] = True
            if rule == 0:
                left[old[occ[old] == -1]] = True                  # 体が残っていないマスだけ
            self.position[k] = divmod(site, S)
            self.last_rule[k] = rule
            cnt[rule] += 1

        # ---- 相互予期：始めに空いていて、まだ誰も入っていないマスだけ ----
        rest = []
        for k in order:
            site, cells, new = candidates(k)
            ok = ((vacant0[cells] & ~taken[cells]) | ~new).all(1) & new.any(1)
            if ok.any():
                score = np.full(len(site), -1.0)
                score[ok] = (z[cells[ok]] * new[ok]).sum(1) / new[ok].sum(1)      # 新しく入るマスの票の平均
                m = score.max()
                if m >= self.c - EPS:
                    cand = np.flatnonzero(score >= m - EPS)
                    a_c = ang[k, cand]                            # 同率なら基本ベクトルに向きが一番近いもの
                    cand = cand[a_c <= a_c.min() + EPS]
                    move(k, int(site[self.rng.choice(cand)]), 0)
                    continue
            rest.append(k)

        # ---- 追従、そのあと自由移動：今空いているマスへ ----
        for rule in (1, 2):
            waiting, rest = rest, []
            for k in waiting:
                site, cells, new = candidates(k)
                ok = ((occ[cells] == -1) | ~new).all(1) & new.any(1)
                if rule == 1:
                    ok &= (left[cells] & new).any(1)
                if ok.any():
                    move(k, int(self.rng.choice(np.unique(site[ok]))), rule)
                else:
                    rest.append(k)
        self.last_rule[rest] = 3
        cnt[3] = len(rest)

        self.occupancy = occ.reshape(S, S)
        self.w_ma = left.reshape(S, S).astype(int)
        return cnt

    def _update_principal_vector(self):
        """
        式(12)(13) と式(10a)(10b)。計算は土台のまま。土台は「個体の位置 → 近くの壁の接線」の表を引くので、
        その表だけを、今いる個体の体の大きさに合わせたものに入れ替える
        """
        if len(self._tangents) > 1:
            table = {}
            for (x, y), size in zip(self.position.tolist(), self.traits["size"].tolist()):
                angs = self._tangents[size].get((x, y))
                if angs is not None:
                    table[(x, y)] = angs
            self._nearest_tangents = table
        super()._update_principal_vector()


def largest_cluster_body(position, size, r=2):
    """
    最大の塊に入っている個体の割合。体の端どうしの差（チェビシェフ距離）が r 以内ならつながっているとみなす。
    全員 1×1 なら hourglass_paper2.largest_cluster と同じ
    """
    n = len(position)
    lo = np.asarray(position)
    hi = lo + np.broadcast_to(size, n)[:, None] - 1
    adj = np.maximum(lo[:, None] - hi[None], lo[None] - hi[:, None]).max(-1) <= r
    seen, best = np.zeros(n, dtype=bool), 0
    for i in range(n):
        if seen[i]:
            continue
        group = np.zeros(n, dtype=bool)
        group[i] = True
        while True:
            grown = adj[group].any(0)
            if (grown == group).all():
                break
            group = grown
        seen |= group
        best = max(best, int(group.sum()))
    return best / n


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    a, b = CrabHourglassPaper2(seed=0, **FINAL), CrabHourglassBody(seed=0, **FINAL)
    same = np.array_equal(a.run(500, record_history=True), b.run(500, record_history=True)) and np.array_equal(a.theta, b.theta)
    print(f"大 0 匹で CrabHourglassPaper2 と同じ軌跡 = {same}")
    m = CrabHourglassBody(n_large=10, seed=0, **FINAL)
    m.run(500)
    print(f"大 10 匹（2×2 ＋ 先に処理）で 500 ステップ動いた：{m.move_counts}")
