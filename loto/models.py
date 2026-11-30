"""次の回の数字を予想するモデル群（よく言われる「傾向」をすべてモデルにする）

各モデルは、全履歴 Y (D, n) から「t 回目の予想に t 回目より前だけを使った」確率 P (D, n) を返す。
P の各行は「その数字が本数字に入る確率」で、合計は k（＝本数字の個数）。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from .games import Game


@dataclass
class Ctx:
    g: Game
    Y: np.ndarray            # (D, n) 本数字
    B: np.ndarray            # (D, n) ボーナス
    set_ball: np.ndarray     # (D,) 文字列（不明は ""）
    refit: int = 100         # 機械学習モデルの再学習間隔（回）


def to_marginals(score: np.ndarray, k: int, lo: float = 1e-3, hi: float = 0.999) -> np.ndarray:
    """正のスコア → 合計 k・各 [lo, hi] の確率"""
    s = np.maximum(np.asarray(score, float), 1e-12)
    p = k * s / s.sum(axis=-1, keepdims=True)
    for _ in range(20):
        p = np.clip(p, lo, hi)
        p = p * (k / p.sum(axis=-1, keepdims=True))
    return np.clip(p, lo, hi)


def _prefix(Y: np.ndarray) -> np.ndarray:
    """cs[t] = Y[:t].sum(axis=0)"""
    return np.vstack([np.zeros((1, Y.shape[1])), np.cumsum(Y, axis=0, dtype=float)])


def window_counts(Y: np.ndarray, w: int) -> np.ndarray:
    cs = _prefix(Y)
    t = np.arange(len(Y))
    return cs[t] - cs[np.maximum(t - w, 0)]


def gaps(Y: np.ndarray) -> np.ndarray:
    """t 回目の時点で、最後に出てから何回経ったか（一度も出ていなければ t+1）"""
    Dn, n = Y.shape
    out = np.zeros((Dn, n))
    last = np.full(n, -1.0)
    for t in range(Dn):
        out[t] = t - last
        last[Y[t] > 0] = t
    return out


def ewma(Y: np.ndarray, half: float) -> np.ndarray:
    a = 0.5 ** (1 / half)
    Dn, n = Y.shape
    out = np.zeros((Dn, n))
    s = np.zeros(n)
    for t in range(Dn):
        out[t] = s
        s = a * s + (1 - a) * Y[t]
    return out


def prev(Y: np.ndarray, lag: int = 1) -> np.ndarray:
    out = np.zeros_like(Y, dtype=float)
    out[lag:] = Y[:-lag]
    return out


def neighbors(Yp: np.ndarray) -> np.ndarray:
    nb = np.zeros_like(Yp)
    nb[:, 1:] += Yp[:, :-1]
    nb[:, :-1] += Yp[:, 1:]
    return ((nb > 0) & (Yp == 0)).astype(float)


# ───────── モデル ─────────
def m_uniform(c: Ctx):
    return np.full(c.Y.shape, c.g.k / c.g.n)


def m_freq_all(c: Ctx):
    return to_marginals(_prefix(c.Y)[:-1] + 1.0, c.g.k)


def m_freq_w(w: int):
    def f(c: Ctx):
        return to_marginals(window_counts(c.Y, w) + 0.5, c.g.k)
    f.__name__ = f"freq{w}"
    return f


def m_cold_w(w: int):
    def f(c: Ctx):
        return to_marginals(1.0 / (window_counts(c.Y, w) + 1.0), c.g.k)
    f.__name__ = f"cold{w}"
    return f


def m_gap(c: Ctx):
    return to_marginals(np.minimum(gaps(c.Y), 60), c.g.k)


def m_ewma(h: float):
    def f(c: Ctx):
        return to_marginals(ewma(c.Y.astype(float), h) + 0.02, c.g.k)
    f.__name__ = f"ewma{h:g}"
    return f


def m_dirichlet(c: Ctx):
    """経験ベイズ：出現回数のばらつきが無作為より大きいぶんだけ、頻度を信じる（ふつうは一様に縮む）"""
    g, Y = c.g, c.Y
    cs = _prefix(Y)[:-1]
    t = np.arange(len(Y))[:, None].astype(float)
    p0 = g.k / g.n
    var_obs = ((cs - t * p0) ** 2).mean(axis=1, keepdims=True)
    var_null = t * p0 * (1 - p0) * g.n / (g.n - 1)
    excess = np.maximum(var_obs - var_null, 0)
    # 真の出現率のばらつき τ² の推定 → 縮小の強さ
    tau2 = excess / np.maximum(t ** 2, 1)
    a = np.where(tau2 > 0, p0 * (1 - p0) / np.maximum(tau2, 1e-12) - 1, 1e9)
    rate = (cs + a * p0) / (t + a)
    return to_marginals(rate, g.k)


def m_markov(c: Ctx):
    """前回の数字 j → 次回の数字 i の遷移回数（過去分）"""
    g, Y = c.g, c.Y.astype(float)
    Dn = len(Y)
    out = np.zeros((Dn, g.n))
    T = np.zeros((g.n, g.n))
    cnt = np.zeros(g.n)
    for t in range(Dn):
        if t >= 1:
            j = Y[t - 1] > 0
            rate = (T[j] + 1.0) / (cnt[j][:, None] + g.n / g.k)
            out[t] = rate.mean(axis=0)
        else:
            out[t] = 1.0
        if t >= 1:
            T += np.outer(Y[t - 1], Y[t])
            cnt += Y[t - 1]
    return to_marginals(out, g.k)


def m_carry(c: Ctx):
    """引っ張り：前回の数字をもう一度"""
    return to_marginals(1.0 + 1.0 * prev(c.Y), c.g.k)


def m_slide(c: Ctx):
    """スライド：前回の数字の両隣"""
    return to_marginals(1.0 + 1.0 * neighbors(prev(c.Y)), c.g.k)


def m_pair(c: Ctx):
    """前回の数字とよく一緒に出た数字"""
    g, Y = c.g, c.Y.astype(float)
    Dn = len(Y)
    out = np.ones((Dn, g.n))
    C = np.zeros((g.n, g.n))
    for t in range(Dn):
        if t >= 1:
            j = Y[t - 1] > 0
            out[t] = C[j].sum(axis=0) + 1.0
            out[t][j] = np.median(out[t])
        C += np.outer(Y[t], Y[t])
    return to_marginals(out, g.k)


def m_setball_oracle(c: Ctx):
    """（後出し）その回のセット球を知っていたとして、同じセット球の過去の頻度"""
    g, Y, sb = c.g, c.Y.astype(float), c.set_ball
    Dn = len(Y)
    out = np.ones((Dn, g.n))
    acc: dict[str, np.ndarray] = {}
    for t in range(Dn):
        s = sb[t]
        if s and s in acc:
            out[t] = acc[s] + 1.0
        if s:
            acc[s] = acc.get(s, np.zeros(g.n)) + Y[t]
    return to_marginals(out, g.k)


def feature_matrix(c: Ctx) -> tuple[np.ndarray, list[str]]:
    """機械学習用の特徴 (D, n, F)。すべて t 回目より前の情報"""
    Y = c.Y.astype(float)
    t = np.arange(len(Y))[:, None].astype(float)
    p0 = c.g.k / c.g.n
    feats = {
        "rate_all": (_prefix(Y)[:-1] + p0) / (t + 1),
        "c10": window_counts(Y, 10) / 10,
        "c30": window_counts(Y, 30) / 30,
        "c100": window_counts(Y, 100) / 100,
        "gap": np.log1p(gaps(Y)),
        "ewma5": ewma(Y, 5),
        "ewma20": ewma(Y, 20),
        "prev1": prev(Y, 1),
        "prev2": prev(Y, 2),
        "prev3": prev(Y, 3),
        "slide": neighbors(prev(Y, 1)),
        "bonus_prev": prev(c.B.astype(float), 1),
        "num": np.broadcast_to(np.arange(1, c.g.n + 1) / c.g.n, Y.shape),
    }
    names = list(feats)
    return np.stack([feats[k] for k in names], axis=2), names


def _walk_forward(c: Ctx, make_model, warm: int = 100):
    X, _ = feature_matrix(c)
    Dn, n, F = X.shape
    out = np.full((Dn, n), c.g.k / c.g.n)
    y = c.Y.astype(int)
    for start in range(warm, Dn, c.refit):
        end = min(start + c.refit, Dn)
        tr = slice(1, start)
        mdl = make_model()
        mdl.fit(X[tr].reshape(-1, F), y[tr].ravel())
        out[start:end] = mdl.predict_proba(X[start:end].reshape(-1, F))[:, 1].reshape(end - start, n)
    return to_marginals(out, c.g.k)


def m_logistic(c: Ctx):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return _walk_forward(c, lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=500)))


def m_gbm(c: Ctx):
    from sklearn.ensemble import HistGradientBoostingClassifier
    return _walk_forward(c, lambda: HistGradientBoostingClassifier(
        max_iter=150, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=200, l2_regularization=1.0,
        random_state=0))


MODELS: dict[str, tuple[str, Callable]] = {
    "uniform": ("無作為（基準）", m_uniform),
    "freq_all": ("全期間でよく出る数字", m_freq_all),
    "freq10": ("直近10回でよく出る（ホット）", m_freq_w(10)),
    "freq30": ("直近30回でよく出る", m_freq_w(30)),
    "freq100": ("直近100回でよく出る", m_freq_w(100)),
    "cold10": ("直近10回で出ていない（コールド）", m_cold_w(10)),
    "cold100": ("直近100回で出ていない", m_cold_w(100)),
    "gap": ("出ていない期間が長い（そろそろ説）", m_gap),
    "ewma5": ("指数加重の出現率（半減期5回）", m_ewma(5)),
    "ewma30": ("指数加重の出現率（半減期30回）", m_ewma(30)),
    "dirichlet": ("経験ベイズ（偏りの分だけ頻度を信じる）", m_dirichlet),
    "markov": ("前回の数字からの遷移（マルコフ）", m_markov),
    "carry": ("引っ張り（前回の数字）", m_carry),
    "slide": ("スライド（前回の数字の両隣）", m_slide),
    "pair": ("前回の数字とよく一緒に出る数字", m_pair),
    "setball": ("セット球別の頻度（後出し：その回のセット球を知っていたら）", m_setball_oracle),
    "logistic": ("ロジスティック回帰（13特徴・100回ごとに再学習）", m_logistic),
    "gbm": ("勾配ブースティング（13特徴・100回ごとに再学習）", m_gbm),
}
ENSEMBLE = ["freq100", "ewma30", "dirichlet", "markov", "pair", "logistic", "gbm"]


def run_all(c: Ctx, names: list[str] | None = None) -> dict[str, np.ndarray]:
    names = names or list(MODELS)
    if not (c.set_ball != "").sum() >= 100:  # セット球のデータが無ければ検証しない
        names = [n for n in names if n != "setball"]
    out = {}
    for nm in names:
        out[nm] = MODELS[nm][1](c)
    ens = [out[k] for k in ENSEMBLE if k in out]
    if ens:
        out["ensemble"] = to_marginals(np.mean(ens, axis=0), c.g.k)
    return out


LABELS = {k: v[0] for k, v in MODELS.items()} | {"ensemble": "合議（7モデルの平均）"}
