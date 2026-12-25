"""
check_body_model.py — 体長の異なる個体のモデル（体長/model/hourglass_body.py）の確かめ（12/25、体1）

  1. 大きいカニが 0 匹、または性質が小さいカニと同じなら、CrabHourglassPaper2 と同じ軌跡か
  2. 毎ステップ、体が重ならない・壁に入らない・occupancy が体の位置と合っているか（性質をいろいろ組み合わせて）
  3. 偏りがないか：壁から遠い1匹だけの 2×2 の移動の平均、大きいカニを混ぜたときの体の中心の平均の位置
  4. 2×2 の決まりが実装案 4 節のとおりか（手で答えが分かる小さい場面、票と壁は単純なループで数えた答えとも比べる）
使い方（研究/ で）： py -3.14 体長/scripts/check_body_model.py     結果は 体長/data/check_body_model.txt
  場面ごとに独立なので、並列で実行する
"""
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "model"))
from hourglass_body import BASE_LARGE, FINAL, CrabHourglassBody, CrabHourglassPaper2, largest_cluster_body  # noqa: E402
from hourglass_paper2 import CONDITIONS, largest_cluster  # noqa: E402

out, ok_all = [], True


def say(s, ok=None):
    global ok_all
    if ok is not None:
        ok_all &= bool(ok)
        s = f"[{'OK' if ok else 'NG'}] {s}"
    out.append(s)


# ---- 1. 今のモデルと同じ軌跡か ----
same_as_small = dict(size=1, priority=0, L=4.0, P=40, alpha=0.5, n_act=1, vote=1, move_prob=1.0)
cases = [("FINAL・大 0 匹", FINAL, {}, s, 2000) for s in range(3)]
cases += [("FINAL・大 10 匹（性質は小と同じ）", FINAL, dict(n_large=10, large=same_as_small), s, 2000) for s in range(3)]
cases += [("FINAL・40 匹とも優先（全員同じ優先度）", FINAL, dict(n_large=40, large=dict(priority=1)), 0, 1000)]
for name in ("青", "赤"):
    cases.append((f"{name}・B・random", CONDITIONS[name], dict(n_large=10, large={}), 1, 500))
for wd in ("nearest", "once", "none"):
    cases.append((f"緑・B・{wd}", dict(L=4.0, wall_dir=wd, **CONDITIONS["緑"]), dict(n_large=10, large={}), 1, 500))


def check_same(case):
    name, base, kw, seed, T = case
    a, b = CrabHourglassPaper2(seed=seed, **base), CrabHourglassBody(seed=seed, **base, **kw)
    ha, hb = a.run(T, record_history=True), b.run(T, record_history=True)
    same = np.array_equal(ha, hb) and np.array_equal(a.theta, b.theta) and a.move_counts == b.move_counts
    same &= all(np.isclose(largest_cluster_body(p, 1), largest_cluster(p)) for p in ha[::50])
    return f"{name}（seed {seed}、{T} ステップ）", same


# ---- 2. 重なり・壁 ----
B = BASE_LARGE
options = [(10, dict(size=2), {}), (10, B, {}), (10, dict(priority=1), {}), (40, B, {}),
           (10, dict(B, vote=4), {}), (10, B, dict(vote_mode="split")), (10, dict(B, n_act=2), {}),
           (10, dict(B, n_act=3, move_prob=0.5), {}), (10, dict(B, L=8, P=80, alpha=0.2), {}),
           (10, dict(B, L=6, P=20), {}), (5, dict(size=3, priority=1), {}), (10, dict(B, priority=-1), {})]


def check_overlap(option):
    n, large, kw = option
    m = CrabHourglassBody(seed=0, n_large=n, large=large, **FINAL, **kw)
    good = True
    for _ in range(500):
        before = m.position.copy()
        m.step()
        cells = np.concatenate([m.body_cells(k) for k in range(m.N)])
        occ = np.where(m.wall, -2, -1)
        for k in range(m.N):
            c = m.body_cells(k)
            occ[c[:, 0], c[:, 1]] = k
        good &= len(np.unique(cells, axis=0)) == len(cells) == int((m.traits["size"] ** 2).sum())
        good &= not m.wall[cells[:, 0], cells[:, 1]].any()
        good &= np.array_equal(occ, m.occupancy)
        good &= np.array_equal(before[~m.last_active], m.position[~m.last_active])
    return f"大 {n} 匹 {large} {kw or ''}  ルール {m.move_counts}", good


# ---- 3. 偏り ----
def check_single(size):
    m = CrabHourglassBody(N=1, n_large=1, large=dict(size=size), seed=0, L=4.0, P=40, alpha=0.2, wall_dir="none",
                          arena_len=40, arena_w=40)
    mid = m.position[0] * 0 + m.S // 2
    d = []
    for _ in range(20000):                                       # 毎回、真ん中に戻して向きを引き直す
        m.position[0] = mid
        m.occupancy = np.where(m.wall, -2, -1)
        c = m.body_cells(0)
        m.occupancy[c[:, 0], c[:, 1]] = 0
        m.theta[:] = m.rng.uniform(0, 2 * np.pi)
        m.step()
        d.append(m.last_displacement[0])
    d = np.array(d)
    mean, se = d.mean(0), d.std(0, ddof=1) / np.sqrt(len(d))
    return f"{size}×{size} が1匹だけ：1ステップの移動の平均 x {mean[0]:+.4f}±{se[0]:.4f}、y {mean[1]:+.4f}±{se[1]:.4f}", (np.abs(mean) < 3.5 * se).all()


def mean_position(seed):
    m = CrabHourglassBody(seed=seed, n_large=10, large=BASE_LARGE, **FINAL)
    m.run(200)
    acc = []
    for _ in range(1000):
        m.step()
        acc.append(m.centers())
    acc = np.mean(acc, axis=0) - [(m.x0 + m.x1) / 2, (m.S - 1) / 2]
    return np.r_[acc[m.is_large].mean(0), acc[~m.is_large].mean(0)]


# ---- 4. 手で答えが分かる場面 ----
def scene(pos, vecs, large=BASE_LARGE, **kw):
    """個体を pos（真ん中からのずれ）に置き、遷移を vecs（個体ごとに P 本）に決めて1回動かす"""
    m = CrabHourglassBody(N=len(pos), n_large=1, large=large, seed=0, L=4.0, P=len(vecs[0]), alpha=0.5, wall_dir="none", **kw)
    o = np.array([m.S // 2, m.S // 2])
    m.position = np.array(pos) + o
    m.occupancy = np.where(m.wall, -2, -1)
    for k in range(m.N):
        c = m.body_cells(k)
        m.occupancy[c[:, 0], c[:, 1]] = k
    v = np.array(vecs)
    m._generate_potential_transitions = lambda: (m.position[:, None, :] + v, v)
    z = m._count_votes(m.position[:, None, :] + v, np.ones(m.N, bool))
    m.last_rule_counts = m._move_all()                           # step() と違い、向きの更新はしない
    return m.position - o, m.last_rule, z, o, m


def check_scenes():
    far = (5, 5)
    p, r, z, o, m = scene([(0, 0), far], [[(1, 0), (1, 0)], [(0, 0), (0, 0)]])
    say("1マスだけ動ける（自分の体のマスは空きとみなす）。票が1つなので自由移動", tuple(p[0]) == (1, 0) and r[0] == 2)
    say("占める4マスに1票ずつ、同じ行き先の遷移が2本でも1票", z[o[0] + 1:o[0] + 3, o[1]:o[1] + 2].tolist() == [[1, 1], [1, 1]] and z.sum() == 5)
    p, r, z, o, m = scene([(0, 0), (3, 1)], [[(2, 0), (2, 0)], [(0, 0), (0, 0)]])
    say("行き先の4マスのうち1つでも埋まっていれば動けない", tuple(p[0]) == (0, 0) and r[0] == 3)
    p, r, z, o, m = scene([(0, 0), far], [[(0, 0), (0, 0)], [(0, 0), (0, 0)]])
    say("動かない遷移だけなら留まる", r[0] == 3)
    # 大は (1,0) へ、小1 も (2,0) へ票を入れる → 新しく入る2マスの票は 2 と 1、平均 1.5 < 2 で相互予期しない
    p, r, z, o, m = scene([(0, 0), (4, 0)], [[(1, 0)], [(-2, 0)]])
    say("新しく入るマスの票の平均が c に届かなければ相互予期しない（2 と 1 の平均 1.5）。2票の (2,0) には小が入り、大は留まる",
        tuple(p[0]) == (0, 0) and r[0] == 3 and tuple(p[1]) == (2, 0) and r[1] == 0)
    # 小1 → (2,0)、小2 → (2,1)：新しく入る2マスとも2票 → 相互予期。優先度が高いので先に入り、小はどちらも入れない
    p, r, z, o, m = scene([(0, 0), (4, 0), (4, 1)], [[(1, 0)], [(-2, 0)], [(-2, 0)]])
    say("平均が c 以上なら相互予期し、優先度が高いので先に場所を取る", tuple(p[0]) == (1, 0) and r[0] == 0 and r[1] == r[2] == 3)
    say("空けたマス（χ）は、体が残っていない (0,0)・(0,1) だけ", sorted(map(tuple, np.argwhere(m.w_ma == 1) - o)) == [(0, 0), (0, 1)])
    p, r, z, o, m = scene([(0, 0), (4, 0), (4, 1)], [[(1, 0)], [(-2, 0)], [(-2, 0)]], large=dict(size=2, priority=-1))
    say("優先度を下げると小が先に入り、大は動けない", tuple(p[0]) == (0, 0) and r[0] == 3 and r[1] == r[2] == 0)
    # 大が相互予期で (1,0) へ動き、小3 が空いた (0,0) を狙う → 追従
    p, r, z, o, m = scene([(0, 0), (4, 0), (4, 1), (-2, 0)], [[(1, 0)], [(-2, 0)], [(-2, 0)], [(2, 0)]])
    say("小は、大が空けたマスに追従できる", tuple(p[3]) == (0, 0) and r[3] == 1)
    # 小1・小2 が (5,5) へ票 → 小のどちらかが動いて空けたマス（4,0) か (4,1) を含む (3,0)〜(4,1) へは、もう1匹がいるので入れない
    p, r, z, o, m = scene([(0, 0), (3, 0), (6, 0)], [[(2, 0)], [(0, 3)], [(-3, 3)]])
    say("大は、小（wanderer）が空けたマスを1つでも含む空いた行き先へ追従できる",
        (tuple(p[0]) == (2, 0) and r[0] == 1) if r[1] == 0 else (tuple(p[0]) == (0, 0) and r[0] == 3))
    p, r, z, o, m = scene([(0, 0), far], [[(2, 0)], [(0, 0)]], large=dict(size=2, n_act=2))
    say("2回行動：同じ遷移を2回使って 4 マス進む", tuple(p[0]) == (4, 0))
    say("2回行動：ルールの人数は2回目の分も数える（2匹 ＋ 1匹）", tuple(m.last_rule_counts) == (0, 0, 2, 1))
    p, r, z, o, m = scene([(0, 0), far], [[(2, 0)], [(0, 0)]], large=dict(size=2, vote=4), vote_mode="split")
    say('vote=4・split なら1マス1票', z[o[0] + 2:o[0] + 4, o[1]:o[1] + 2].tolist() == [[1, 1], [1, 1]])

    # 票：混ぜた群れで、_act に渡る票が、1匹・1本・1マスずつのループで数えた答えと同じか
    for text, large, mode in (("2×2・票 1", BASE_LARGE, "full"), ("2×2・P=80・票 2・1/4 ずつ", dict(BASE_LARGE, P=80, vote=2), "split"),
                              ("2×2・2回行動（2回目は、小の票を残して大の票だけ数え直す）", dict(BASE_LARGE, n_act=2), "full")):
        m = CrabHourglassBody(seed=0, n_large=10, large=large, vote_mode=mode, **FINAL)
        kept, good, calls, act = {}, True, 0, m._act

        def spy(who, targets, vecs, z):
            nonlocal good, calls
            for k in np.flatnonzero(who):                        # この回に動く個体の票を入れ直す。動かない個体の票は前のまま
                s = int(m.traits["size"][k])
                kept[k] = {(int(x) + i, int(y) + j) for x, y in targets[k, :m.traits["P"][k]] for i in range(s) for j in range(s)}
            ref = np.zeros((m.S, m.S))
            for k, sites in kept.items():
                for site in sites:
                    ref[site] += m.traits["vote"][k] / (m.traits["size"][k] ** 2 if mode == "split" else 1)
            good &= np.allclose(ref, z)
            calls += 1
            return act(who, targets, vecs, z)

        m._act = spy
        m.run(50)
        say(f"票の数え方 {text}：ループで数えた答えと同じ（{calls} 回）", good and calls == 50 * large.get("n_act", 1))

    # 壁：体のマスを1つずつ、全部の壁サイトとの距離で直接数えた答えと比べる
    m = CrabHourglassBody(seed=0, n_large=10, large=BASE_LARGE, **FINAL)
    w = np.argwhere(m.wall)
    good = True
    for _ in range(100):
        m.step()
        for k in range(m.N):
            d2 = ((m.body_cells(k)[:, None, :] - w[None]) ** 2).sum(-1)
            near = d2.min() <= m.R_W ** 2
            good &= near == m.near_wall[k]
            if near:
                tw = m.theta_w[tuple(w[np.flatnonzero((d2 == d2.min()).any(0))].T)]
                good &= np.abs(np.sin(tw - m.theta[k])).min() < 1e-9
    say("壁の近くの個体と、その θ（一番近い壁の接線）が、直接数えた答えと同じ", good)


def main():
    with ProcessPoolExecutor(max_workers=max(1, min(8, (os.cpu_count() or 2) // 2))) as ex:
        r3b = ex.map(mean_position, range(30))                   # 時間のかかるものから先に流す
        r3a, r1, r2 = ex.map(check_single, (1, 2)), ex.map(check_same, cases), ex.map(check_overlap, options)
        say("1. CrabHourglassPaper2 と同じ軌跡か（位置は毎ステップ、θ は最後。最大の塊も同じか）")
        for text, ok in r1:
            say(text, ok)
        say("")
        say("2. 毎ステップ、体が重ならない・壁に入らない・occupancy が合っているか（FINAL、N=40、500 ステップ）")
        for text, ok in r2:
            say(text, ok)
        say("")
        say("3. 偏りがないか（平均と標準誤差。|平均| < 3.5 × 標準誤差 なら OK）")
        for text, ok in r3a:
            say(text, ok)
        pos = np.array(list(r3b))
        mean, se = pos.mean(0), pos.std(0, ddof=1) / np.sqrt(len(pos))
        for i, name in enumerate(("大の x", "大の y", "小の x", "小の y")):
            say(f"大 10・小 30（30 シード × 1000 ステップ）：容器の真ん中から見た平均の位置 {name} {mean[i]:+.3f}±{se[i]:.3f}",
                abs(mean[i]) < 3.5 * se[i])
    say("")
    say("4. 2×2 の決まり（手で答えが分かる場面。大 = 番号 0）")
    check_scenes()
    say("")
    say("すべて OK" if ok_all else "NG がある")
    text = "\n".join(out)
    (HERE.parent / "data" / "check_body_model.txt").write_text(text + "\n", encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
