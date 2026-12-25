"""計画AA（12/4）：計画U の留まり方を、人気度を1個体1票にして、今の一番よい版で回し直す。
今の一番よい版：α そのまま・round（四捨五入）・sequential・移動で速度一致。人気度だけ 1個体1票（"individual"）にする。
計画T・U も round だったが、計画U で 1個体1票にしたのは「留まりあり（両方）」だけだった。ほかの留まり方も 1個体1票で試す。
  1個体1票（留まりなし）       : 候補B と同じ。長さ 0 の遷移は選べない（式(6) の文字どおり）
  1個体1票・留まりあり（両方） : 相互予期・自由移動とも、自分のサイトを自分にとっては空きとする（計画U と同じ）
  1個体1票・自由移動だけ       : 自由移動でだけ留まれる
  1個体1票・自分の票を数えない : 両方で留まれるが、自分のサイトの人気度から自分の1票を引く
比べる相手：今の一番よい版（遷移の本数、留まりなし）
条件は計画U と同じ（論文1 の条件と動画の条件）。測り方も planU_stay.py の run_paper・run_video をそのまま使う。
使い方: python planAA_stay_individual.py   出力は ../../report_data/planAA_stay_individual.json
"""
import os, sys, json, collections
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
HERE = Path(__file__).resolve().parents[1]  # report_scripts/（12/10 に下のフォルダへ移した）
sys.path.insert(0, str(HERE.parents[1]))          # 研究/
sys.path[0:0] = [os.path.join(HERE, d) for d in ("論文1", "論文2", "共通", "old")]  # ほかのスクリプトを import するため
import planU_stay as U  # noqa: E402

# 読み方 → (相互予期で留まれる, 自由移動で留まれる, 自分の票を引く, 人気度の数え方)。None は留まりなし
U.VARS = {
    "今の一番よい版（遷移の本数）":  (None, "transition"),
    "1個体1票（留まりなし）":       (None, "individual"),
    "1個体1票・留まりあり（両方）": ((True, True, False), "individual"),
    "1個体1票・自由移動だけ":       ((False, True, False), "individual"),
    "1個体1票・自分の票を数えない": ((True, True, True), "individual"),
}


class StayInd(U.Stay):
    """自分の票を引くとき、1個体1票なら引くのは1票（遷移の本数ではなく）"""
    def _move_all(self):
        if self.excl_self and self.popularity == "individual":
            return self._move_all_ind()
        return super()._move_all()

    def _move_all_ind(self):
        # U.Stay._move_all と同じ流れで、自分のサイトの人気度から 1 を引く
        N, S = self.N, self.S
        self.w[:, :] = 0; self.w_ma[:, :] = 0
        targets = self._generate_potential_transitions()
        z = self._compute_popularity(targets)
        occ = self.occupancy.copy(); newp = self.position.copy(); moved = np.zeros(N, bool); cnt = [0, 0, 0, 0]
        own = (targets == self.position[:, None, :]).all(-1)

        def go(k, nx, ny, ma=False):
            x0, y0 = self.position[k]
            if (nx, ny) != (x0, y0):
                occ[x0, y0] = -1; occ[nx, ny] = k; self.w[x0, y0] = 1
                if ma: self.w_ma[x0, y0] = 1
            newp[k] = (nx, ny); moved[k] = True

        def vacant(k, kt, allow_self):
            o = occ[kt[:, 0], kt[:, 1]]
            return (o == -1) | ((o == k) & allow_self)

        while True:
            any_moved = False
            for k in self.rng.permutation(np.flatnonzero(~moved)):
                kt = targets[k]; vac = vacant(k, kt, self.ma_self)
                if not vac.any(): continue
                zz = z[kt[:, 0], kt[:, 1]].copy()
                zz[own[k]] -= 1
                cc = np.where(vac, zz, -1); m = cc.max()
                if m < self.c: continue
                nx, ny = self._pick(kt, cc == m); go(k, nx, ny, ma=True); cnt[0] += 1; any_moved = True
            if not any_moved: break
        for k in self.rng.permutation(np.flatnonzero(~moved)):
            x0, y0 = self.position[k]
            nbx = np.mod(x0 + self._dx_Nf, S); nby = np.mod(y0 + self._dy_Nf, S)
            ok = (self.w_ma[nbx, nby] == 1) & (occ[nbx, nby] == -1)
            if ok.any():
                i = self.rng.integers(ok.sum()); go(k, nbx[ok][i], nby[ok][i]); cnt[1] += 1
        for k in self.rng.permutation(np.flatnonzero(~moved)):
            kt = targets[k]; vac = vacant(k, kt, self.free_self)
            if vac.any():
                nx, ny = self._pick(kt, vac); go(k, nx, ny); cnt[2] += 1
            else:
                go(k, *self.position[k]); cnt[3] += 1
        self.position = newp; self.occupancy = occ
        return tuple(cnt)


def make(var, **kw):
    stay, pop = U.VARS[var]
    b = dict(U.BEST, popularity=pop)
    if stay is None:
        return U.CrabSwarmPaper1(**b, **kw)
    return StayInd(*stay, **b, **kw)


U.make = make

if __name__ == "__main__":
    V = list(U.VARS)
    jp = [(v, P, a, s) for v in V for P in (2, 10, 30) for a in (0.3, 0.4, 0.5, 0.6) for s in range(3)]
    jv = [(v, a, s) for v in V for a in (0.3, 0.5, 0.7) for s in range(2)]
    with ProcessPoolExecutor() as ex:
        rv = list(ex.map(U.run_video, jv))
        rp = list(ex.map(U.run_paper, jp, chunksize=3))
    (HERE.parent / "report_data" / "planAA_stay_individual.json").write_text(
        json.dumps(rp + rv, ensure_ascii=False, indent=1), encoding="utf-8")
    g = collections.defaultdict(list)
    for r in rp: g[(r["var"], r["P"])].append(r)
    print("論文 図11（P が大きい所）：整列度 0.53/0.30/0.13/0.10、密度 0.8〜0.9（Ls=25）")
    for v in V:
        for P in (2, 10, 30):
            rs = g[(v, P)]
            pa = [np.mean([r["pol"] for r in rs if r["alpha"] == a]) for a in (0.3, 0.4, 0.5, 0.6)]
            print(f"{v} P={P}: 整列度 " + "/".join(f"{x:.2f}" for x in pa) +
                  f"  密度 {np.mean([r['d25'] for r in rs]):.2f}  留まる {np.mean([r['stay'] for r in rs]):.2f}")
    gv = collections.defaultdict(list)
    for r in rv: gv[(r["var"], r["alpha"])].append(r)
    print("動画 P=10：整列度 0.14〜0.18、離れた個体の留まる 0.07〜0.09、塊 55→41→39、一番大きい塊 46→75→110")
    for v in V:
        for a in (0.3, 0.5, 0.7):
            rs = gv[(v, a)]
            seg = [r["seg"] for r in rs]
            pol = np.mean([s["pol"] for x in seg for s in x])
            st = np.mean([s["stayAll"] for x in seg for s in x]); si = np.mean([s["stayIso"] for x in seg for s in x if s["stayIso"] >= 0])
            cl = [round(np.mean([x[i]["clusters"] for x in seg])) for i in range(3)]
            bg = [round(np.mean([x[i]["big"][0] if x[i]["big"] else 0 for x in seg])) for i in range(3)]
            print(f"{v} α={a}: 整列度 {pol:.2f} 留まる {st:.2f}/{si:.2f} 塊 {cl} 一番大きい塊 {bg}")
