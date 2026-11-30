"""人気（買う人の偏り）のモデル

当せん番号は無作為でも、**買う側の数字の選び方は偏っている**（誕生日の数字・前回の当選番号・連番…）。
同じ組合せを買った人が多いほど、当たったときの1口あたり当せん金は減る（パリミュチュエル）。

各回の等級ごとの当せん口数は「その回の当選番号が、どれだけ人気の組合せに近かったか」の測定値になる。
これを使って、買う人の選び方の分布 q(c) を推定する。

モデル
  q(c) = λ / C(n,k) + (1-λ) · Π_{i∈c} w_{t,i} / e_k(w_t)        （λ = クイックピック相当の無作為な買い方）
  log w_{t,i} = θ_i + β · x_{t,i}                                 （x = 前回・前々回の当選、直近の出現数など）
  等級 k の当せん口数の期待値  μ_{t,k} = 販売口数 × [λ P_k + (1-λ) F_k(当選番号; w_t)] × exp(γ_k · φ(当選番号))

F_k（その等級に当たる買い目の割合）は基本対称式 e_j で**厳密に**計算できる：
  F(m 個一致, ボーナス j 個) = e_m(w_W) · e_j(w_B) · e_{k-m-j}(w_R) / e_k(w)
φ は連番・同じ下1桁など「数字ごとの好み」では表せない並びの特徴で、γ_k は残差から最小二乗で求める。
θ・β・λ は、各等級の log 当せん口数のずれを、等級ごとの分散を推定しながら最小化する（解析勾配つき L-BFGS）。
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from . import data as D
from .combos import features
from .games import Game

WINDOW = 800  # 人気モデルを学習する直近の回数（買い方は年とともに変わる。標本外で比べて決めた）
PATTERN = ["consec", "max_run", "same_last", "max_decade", "decades", "span", "min_gap"]
NUMFEAT = ["prev", "prev_bonus", "prev2", "hot10"]


# ───────── 基本対称式 ─────────
def esp(x: np.ndarray, deg: int) -> np.ndarray:
    """x (..., n) → e_0..e_deg (..., deg+1)"""
    e = np.zeros(x.shape[:-1] + (deg + 1,))
    e[..., 0] = 1.0
    for i in range(x.shape[-1]):
        e[..., 1:] = e[..., 1:] + x[..., i:i + 1] * e[..., :-1]
    return e


def esp_loo(x: np.ndarray, e: np.ndarray) -> np.ndarray:
    """1つ抜いた基本対称式 E[..., i, j] = e_j(x から i を除く)"""
    deg = e.shape[-1] - 1
    out = np.empty(x.shape + (deg + 1,))
    out[..., 0] = 1.0
    for j in range(1, deg + 1):
        out[..., j] = e[..., None, j] - x * out[..., j - 1]
    return out


# ───────── 特徴 ─────────
def number_features(g: Game, Y: np.ndarray, Bm: np.ndarray) -> np.ndarray:
    """(D, n) の当選行列 → 各回の「その回より前」の数字ごとの特徴 (D, n, F)"""
    Dn = len(Y)
    X = np.zeros((Dn, g.n, len(NUMFEAT)))
    Yf = Y.astype(float)
    X[1:, :, 0] = Yf[:-1]
    X[1:, :, 1] = Bm[:-1]
    X[2:, :, 2] = Yf[:-2]
    cs = np.vstack([np.zeros((1, g.n)), np.cumsum(Yf, axis=0)])
    idx = np.arange(Dn)
    lo = np.maximum(idx - 10, 0)
    cnt = cs[idx] - cs[lo]
    X[:, :, 3] = cnt / 10.0 - g.k / g.n * (idx - lo)[:, None] / 10.0
    return X


def next_number_features(g: Game, Y: np.ndarray, Bm: np.ndarray) -> np.ndarray:
    """最新回の次の回の数字ごとの特徴 (n, F)"""
    Y2 = np.vstack([Y, np.zeros((1, g.n), dtype=Y.dtype)])
    B2 = np.vstack([Bm, np.zeros((1, g.n), dtype=Bm.dtype)])
    return number_features(g, Y2, B2)[-1]


_STD: dict[str, tuple[np.ndarray, np.ndarray]] = {}


def pattern_scaler(g: Game) -> tuple[np.ndarray, np.ndarray]:
    """並びの特徴を、無作為な組合せでの平均・標準偏差で標準化する定数"""
    if g.key not in _STD:
        rng = np.random.default_rng(0)
        c = np.sort(np.argsort(rng.random((400_000, g.n)), axis=1)[:, :g.k] + 1, axis=1)
        f = features(g, c)
        m = np.array([f[p].mean() for p in PATTERN])
        s = np.array([f[p].std() for p in PATTERN])
        _STD[g.key] = (m, np.where(s > 0, s, 1.0))
    return _STD[g.key]


def pattern_matrix(g: Game, nums: np.ndarray) -> np.ndarray:
    f = features(g, nums)
    m, s = pattern_scaler(g)
    return np.clip((np.stack([f[p] for p in PATTERN], axis=1) - m) / s, -6, 6)


# ───────── モデル ─────────
@dataclass
class PopModel:
    game: str
    theta: np.ndarray
    beta: np.ndarray
    lam: float
    fit_tiers: list[int]
    gamma: dict[int, np.ndarray]        # 等級 → [切片, γ...]
    sigma: dict[int, float]
    n_draws: int
    last_draw: int
    info: dict = field(default_factory=dict)

    def logw(self, Xnum: np.ndarray) -> np.ndarray:
        return (self.theta - self.theta.mean()) + Xnum @ self.beta

    def to_json(self) -> dict:
        return {
            "game": self.game, "theta": self.theta.tolist(), "beta": dict(zip(NUMFEAT, self.beta.tolist())),
            "lam": self.lam, "fit_tiers": self.fit_tiers,
            "gamma": {str(k): dict(zip(["intercept"] + PATTERN, v.tolist())) for k, v in self.gamma.items()},
            "sigma": {str(k): v for k, v in self.sigma.items()}, "n_draws": self.n_draws,
            "last_draw": self.last_draw, "info": self.info,
        }

    @classmethod
    def from_json(cls, d: dict) -> "PopModel":
        return cls(
            game=d["game"], theta=np.array(d["theta"]), beta=np.array([d["beta"][f] for f in NUMFEAT]),
            lam=d["lam"], fit_tiers=d["fit_tiers"],
            gamma={int(k): np.array([v["intercept"]] + [v[p] for p in PATTERN]) for k, v in d["gamma"].items()},
            sigma={int(k): v for k, v in d["sigma"].items()}, n_draws=d["n_draws"], last_draw=d["last_draw"],
            info=d.get("info", {}),
        )


def _tier_pairs(g: Game) -> list[list[tuple[int, int]]]:
    out = []
    for t in g.tiers:
        out.append([(t.main, j) for j in range(t.bonus_min, t.bonus_max + 1) if g.p_match(t.main, j) > 0])
    return out


def tier_fractions(g: Game, w: np.ndarray, Y: np.ndarray, Bm: np.ndarray, grad: bool = False):
    """製品モデルで「その回の当選番号に対して等級 k に当たる買い目の割合」 F (D, K)

    grad=True なら dF/dw (D, K, n) も返す
    """
    k, b = g.k, g.b
    R = 1 - Y - Bm
    xW, xB, xR = w * Y, w * Bm, w * R
    eW, eB, eR, eA = esp(xW, k), esp(xB, b), esp(xR, k), esp(w, k)
    Z = eA[:, k]
    pairs = _tier_pairs(g)
    F = np.zeros((len(w), len(pairs)))
    for ti, ps in enumerate(pairs):
        for m, j in ps:
            F[:, ti] += eW[:, m] * eB[:, j] * eR[:, k - m - j]
    F /= Z[:, None]
    if not grad:
        return F
    LW, LB, LR, LA = esp_loo(xW, eW), esp_loo(xB, eB), esp_loo(xR, eR), esp_loo(w, eA)
    dF = np.zeros((len(w), len(pairs), g.n))
    for ti, ps in enumerate(pairs):
        for m, j in ps:
            r = k - m - j
            if m >= 1:
                dF[:, ti] += Y * LW[:, :, m - 1] * (eB[:, j] * eR[:, r])[:, None]
            if j >= 1:
                dF[:, ti] += Bm * LB[:, :, j - 1] * (eW[:, m] * eR[:, r])[:, None]
            if r >= 1:
                dF[:, ti] += R * LR[:, :, r - 1] * (eW[:, m] * eB[:, j])[:, None]
        dF[:, ti] /= Z[:, None]
    dF -= F[:, :, None] * (LA[:, :, k - 1] / Z[:, None])[:, None, :]
    return F, dF


class _Problem:
    def __init__(self, g: Game, df: pd.DataFrame, tiers: list[int], ridge: float = 1.0, l2: float = 2.0):
        self.g = g
        main = D.main_numbers(g, df)
        self.Y = D.indicator(g, main).astype(float)
        self.Bm = D.indicator(g, D.bonus_numbers(g, df)).astype(float)
        self.X = number_features(g, self.Y, self.Bm)
        self.Phi = np.hstack([np.ones((len(df), 1)), pattern_matrix(g, main)])
        self.T = D.tickets_sold(g, df)
        self.W = D.winners(g, df)
        self.P = g.probs
        self.tiers = tiers
        self.ok = {k: np.isfinite(self.T) & np.isfinite(self.W[:, k - 1]) & (self.T > 0) for k in tiers}
        self.ridge, self.l2 = ridge, l2
        self.nf = len(NUMFEAT)

    def unpack(self, x):
        n = self.g.n
        th, be, rho = x[:n], x[n:n + self.nf], x[-1]
        return th, be, 1 / (1 + np.exp(-rho))

    def mu(self, x, grad=False):
        th, be, lam = self.unpack(x)
        logw = (th - th.mean()) + self.X @ be
        w = np.exp(logw)
        out = tier_fractions(self.g, w, self.Y, self.Bm, grad=grad)
        F, dF = (out if grad else (out, None))
        T = np.nan_to_num(self.T)[:, None]
        mu = T * (lam * self.P + (1 - lam) * F)
        return mu, F, dF, w, lam

    def gamma_fit(self, r: np.ndarray, ok: np.ndarray):
        Phi = self.Phi[ok]
        A = Phi.T @ Phi + self.ridge * np.diag([0.0] + [1.0] * (Phi.shape[1] - 1))
        gma = np.linalg.solve(A, Phi.T @ r[ok])
        return gma

    def objective(self, x):
        mu, F, dF, w, lam = self.mu(x, grad=True)
        th = x[:self.g.n]
        L = self.l2 * ((th - th.mean()) ** 2).sum()
        gth = 2 * self.l2 * (th - th.mean())
        dL_dmu = np.zeros_like(mu)
        for k in self.tiers:
            ok = self.ok[k]
            y = np.log(np.nan_to_num(self.W[:, k - 1]) + 0.5)
            r = y - np.log(mu[:, k - 1] + 0.5)
            gma = self.gamma_fit(r, ok)
            e = (r - self.Phi @ gma) * ok
            n = ok.sum()
            # リッジ項も含めた残差平方和（γ について最小化済みなので、包絡線定理で勾配は e だけになる）
            ssr = (e ** 2).sum() + self.ridge * (gma[1:] ** 2).sum() + 1e-12
            L += n / 2 * np.log(ssr / n)
            dL_dmu[:, k - 1] = (n / ssr) * e * (-1 / (mu[:, k - 1] + 0.5))
        T = np.nan_to_num(self.T)[:, None]
        dL_dF = dL_dmu * T * (1 - lam)
        dL_dlam = (dL_dmu * T * (self.P - F)).sum()
        g_logw = w * np.einsum("tk,tkn->tn", dL_dF, dF)
        gtheta = g_logw.sum(axis=0)
        gtheta = gtheta - gtheta.mean() + gth
        gbeta = np.einsum("tn,tnf->f", g_logw, self.X)
        grho = dL_dlam * lam * (1 - lam)
        return L, np.concatenate([gtheta, gbeta, [grho]])

    def residuals(self, x):
        mu, *_ = self.mu(x)
        out = {}
        for k in self.tiers:
            ok = self.ok[k]
            y = np.log(np.nan_to_num(self.W[:, k - 1]) + 0.5)
            r = y - np.log(mu[:, k - 1] + 0.5)
            gma = self.gamma_fit(r, ok)
            e = r - self.Phi @ gma
            out[k] = (gma, float(np.sqrt((e[ok] ** 2).mean())), r, ok)
        return out


def default_tiers(g: Game, df: pd.DataFrame) -> list[int]:
    W = D.winners(g, df)
    return [k for k in range(2, len(g.tiers) + 1) if np.nanmedian(W[:, k - 1]) >= 5]


def fit(g: Game, df: pd.DataFrame, tiers: list[int] | None = None, x0=None, maxiter: int = 400,
        window: int | None = WINDOW) -> PopModel:
    df = df.dropna(subset=["sales"]).reset_index(drop=True) if df["sales"].notna().any() else df
    if window:
        df = df.iloc[-window:].reset_index(drop=True)
    tiers = tiers or default_tiers(g, df)
    pr = _Problem(g, df, tiers)
    if x0 is None:
        x0 = np.zeros(g.n + len(NUMFEAT) + 1)
        x0[-1] = -0.5
    res = minimize(pr.objective, x0, jac=True, method="L-BFGS-B", options={"maxiter": maxiter})
    x = res.x
    th, be, lam = pr.unpack(x)
    rs = pr.residuals(x)
    return PopModel(
        game=g.key, theta=th - th.mean(), beta=be, lam=float(lam), fit_tiers=tiers,
        gamma={k: v[0] for k, v in rs.items()}, sigma={k: v[1] for k, v in rs.items()},
        n_draws=len(df), last_draw=int(df["draw"].iloc[-1]),
        info={"converged": bool(res.success), "nit": int(res.nit), "objective": float(res.fun), "x": x.tolist()},
    )


def predict_winners(g: Game, m: PopModel, df_hist: pd.DataFrame, rows: np.ndarray) -> np.ndarray:
    """df_hist の行 rows について、等級ごとの当せん口数の予測値 (len(rows), K)

    数字の特徴（前回など）は df_hist 全体から作る（予測する回より前の情報だけを使う）
    """
    main = D.main_numbers(g, df_hist)
    Y = D.indicator(g, main).astype(float)
    Bm = D.indicator(g, D.bonus_numbers(g, df_hist)).astype(float)
    X = number_features(g, Y, Bm)[rows]
    w = np.exp(m.logw(X))
    F = tier_fractions(g, w, Y[rows], Bm[rows])
    T = D.tickets_sold(g, df_hist)[rows][:, None]
    mu = T * (m.lam * g.probs + (1 - m.lam) * F)
    Phi = np.hstack([np.ones((len(rows), 1)), pattern_matrix(g, main[rows])])
    for k in range(1, len(g.tiers) + 1):
        gm = m.gamma.get(k)
        if gm is None:  # 推定していない等級（1等など）は、一番上の推定等級の並び効果（切片なし）を使う
            top = min(m.fit_tiers)
            gm = np.concatenate([[0.0], m.gamma[top][1:]])
        mu[:, k - 1] = (mu[:, k - 1] + 0.5) * np.exp(Phi @ gm) - 0.5
    return np.maximum(mu, 0.0)


def validate(g: Game, df: pd.DataFrame, cuts: list[float] = (0.5, 0.6, 0.7, 0.8, 0.9)) -> dict:
    """時系列で区切って、未来の回の当せん口数をどれだけ当てられるか（標本外）

    比べる相手：全員が無作為に買う（μ = 販売口数 × P_k）
    """
    df = df.dropna(subset=["sales"]).reset_index(drop=True)
    W = D.winners(g, df)
    T = D.tickets_sold(g, df)
    out = {"cuts": [], "pooled": {}}
    pooled: dict[int, list] = {}
    x0 = None
    for c in cuts:
        n0 = int(len(df) * c)
        n1 = int(len(df) * (c + 0.1)) if c < 0.9 else len(df)
        m = fit(g, df.iloc[:n0], x0=x0)
        x0 = np.array(m.info["x"])
        rows = np.arange(n0, n1)
        mu = predict_winners(g, m, df, rows)
        rec = {"train_upto": int(df["draw"].iloc[n0 - 1]), "test": [int(df["draw"].iloc[n0]), int(df["draw"].iloc[n1 - 1])]}
        for k in range(1, len(g.tiers) + 1):
            y = np.log(W[rows, k - 1] + 0.5)
            ok = np.isfinite(y)
            base = np.log(T[rows] * g.probs[k - 1] + 0.5)
            yh = np.log(mu[:, k - 1] + 0.5)
            pooled.setdefault(k, []).append((y[ok], yh[ok], base[ok], W[rows, k - 1][ok], mu[ok, k - 1], T[rows][ok] * g.probs[k - 1]))
        out["cuts"].append(rec)
    for k, parts in pooled.items():
        y, yh, base, wobs, mu, mu0 = (np.concatenate(p) for p in zip(*parts))
        sst = ((y - base) ** 2).sum()
        out["pooled"][k] = {
            "n": int(len(y)),
            "rmse_model": float(np.sqrt(((y - yh) ** 2).mean())),
            "rmse_uniform": float(np.sqrt(((y - base) ** 2).mean())),
            "r2_vs_uniform": float(1 - ((y - yh) ** 2).sum() / sst) if sst > 0 else float("nan"),
            "corr": float(np.corrcoef(y - base, yh - base)[0, 1]) if len(y) > 2 else float("nan"),
            "sum_obs": float(wobs.sum()), "sum_model": float(mu.sum()), "sum_uniform": float(mu0.sum()),
        }
    return out
