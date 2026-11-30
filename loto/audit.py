"""傾向の検定（抽せんに偏りがあるか）と、傾向の表

すべての検定は「無作為な抽せんを同じ回数だけ何千通りも作り直した結果（モンテカルロ）」と比べて
p値を出す（近似式に頼らない）。分布の期待値は全組合せを数え上げた厳密値。
多数の検定を同時に行うので、Holm 法で補正した p値も出す。
"""
from __future__ import annotations

from math import comb

import numpy as np
import pandas as pd
from scipy import stats as st

from . import data as D
from .combos import exact_distribution, features
from .games import Game

DIST_FEATS = {"sum": "合計値", "odd": "奇数の個数", "consec": "連番の組数", "low": f"小さい数字の個数", "span": "最大−最小"}


def sim_draws(g: Game, S: int, n_draws: int, rng: np.random.Generator):
    r = rng.random((S, n_draws, g.n), dtype=np.float32)
    order = np.argsort(r, axis=2)
    main = np.sort(order[:, :, :g.k] + 1, axis=2).astype(np.int16)
    bonus = (order[:, :, g.k:g.k + g.b] + 1).astype(np.int16)
    return main, bonus


def _ind(g: Game, nums: np.ndarray) -> np.ndarray:
    """(S, D, k) → (S, D, n) int8"""
    S, Dn, k = nums.shape
    y = np.zeros((S, Dn, g.n), dtype=np.int8)
    s = np.repeat(np.arange(S), Dn * k)
    d = np.tile(np.repeat(np.arange(Dn), k), S)
    y[s, d, nums.ravel() - 1] = 1
    return y


def _binned_exact(g: Game, name: str, min_exp: float, n_draws: int):
    """厳密分布を、期待度数が min_exp 以上になるようにまとめたビン"""
    v, p = exact_distribution(g, name)
    edges, cur, acc = [], [], 0.0
    for vi, pi in zip(v, p):
        cur.append(vi)
        acc += pi
        if acc * n_draws >= min_exp:
            edges.append((cur[0], cur[-1], acc))
            cur, acc = [], 0.0
    if cur:  # 余りは最後のビンに足す
        lo, _, a = edges[-1]
        edges[-1] = (lo, cur[-1], a + acc)
    return edges


def _bin_counts(vals: np.ndarray, edges) -> np.ndarray:
    """vals (..., D) → (..., B) ビンごとの度数"""
    out = np.stack([((vals >= lo) & (vals <= hi)).sum(axis=-1) for lo, hi, _ in edges], axis=-1)
    return out


class _Stats:
    """観測と模擬の両方に同じ計算をする"""

    def __init__(self, g: Game, n_draws: int):
        self.g = g
        self.Dn = n_draws
        self.p = g.k / g.n
        self.bins = {f: _binned_exact(g, f, 10.0, n_draws) for f in DIST_FEATS}

    def compute(self, main: np.ndarray, bonus: np.ndarray) -> dict[str, np.ndarray]:
        """main (S, D, k), bonus (S, D, b) → 統計量 (S,)"""
        g, Dn, p = self.g, self.Dn, self.p
        Y = _ind(g, main).astype(np.float32)
        B = _ind(g, bonus).astype(np.float32)
        out = {}
        # 1. 本数字の出現回数（k個同時抽出の共分散を補正したχ²）
        cnt = Y.sum(axis=1)
        E = Dn * p
        out["freq"] = ((cnt - E) ** 2).sum(axis=1) / (Dn * p * (1 - p) * g.n / (g.n - 1))
        # 一番多く出た数字（「よく出る数字」がどれだけ極端か）
        out["freq_max"] = cnt.max(axis=1)
        # 2. ボーナス数字
        pb = g.b / g.n  # ある数字がボーナスになる確率
        cb = B.sum(axis=1)
        out["bonus"] = ((cb - Dn * pb) ** 2).sum(axis=1) / (Dn * pb)
        # 3. 2数字の組（ペア）の同時出現
        C = np.matmul(Y.transpose(0, 2, 1), Y)
        iu = np.triu_indices(g.n, 1)
        Ep = Dn * g.k * (g.k - 1) / (g.n * (g.n - 1))
        out["pair"] = ((C[:, iu[0], iu[1]] - Ep) ** 2).sum(axis=1) / Ep
        # 4. 前半と後半で出現の偏りが変わったか（均質性）
        h = Dn // 2
        c1, c2 = Y[:, :h].sum(axis=1), Y[:, h:].sum(axis=1)
        out["halves"] = (((c1 / h - c2 / (Dn - h)) ** 2) / (p * (1 - p) * (1 / h + 1 / (Dn - h)))).sum(axis=1)
        # 5. 前回と同じ数字の個数（引っ張り）の平均
        ov = (Y[:, 1:] * Y[:, :-1]).sum(axis=2)
        out["carry_mean"] = ov.mean(axis=1) - g.k * p
        # 6. 前回の数字の両隣（スライド）
        Yp = Y[:, :-1]
        nb = np.zeros_like(Yp)
        nb[:, :, 1:] += Yp[:, :, :-1]
        nb[:, :, :-1] += Yp[:, :, 1:]
        nb = (nb > 0) & (Yp == 0)
        exp_slide = nb.sum(axis=2) * g.k / g.n
        out["slide_mean"] = ((Y[:, 1:] * nb).sum(axis=2) - exp_slide).mean(axis=1)
        # 7. 直近10回でよく出た数字は、次も出やすいか（ホット）
        cs = np.cumsum(Y, axis=1)
        hot = cs[:, 9:-1] - np.concatenate([np.zeros_like(cs[:, :1]), cs[:, :-11]], axis=1)
        hc = hot - hot.mean(axis=2, keepdims=True)
        out["hot10"] = (hc * (Y[:, 10:] - p)).sum(axis=(1, 2)) / np.sqrt((hc ** 2).sum(axis=(1, 2)) * p * (1 - p))
        # 8. 連（出た・出ないの並び）の数（数字ごとの Wald–Wolfowitz 検定の z² の合計）
        n1 = cnt
        n0 = Dn - n1
        runs = 1 + np.abs(np.diff(Y, axis=1)).sum(axis=1)
        mu_r = 1 + 2 * n1 * n0 / Dn
        var_r = 2 * n1 * n0 * (2 * n1 * n0 - Dn) / (Dn ** 2 * (Dn - 1))
        out["runs"] = (((runs - mu_r) ** 2) / np.maximum(var_r, 1e-9)).sum(axis=1)
        # 9. 合計値などの分布（全組合せの厳密分布とのχ²）
        S = main.shape[0]
        f = features(g, main.reshape(-1, g.k))
        for name in DIST_FEATS:
            v = f[name].reshape(S, Dn)
            obs = _bin_counts(v, self.bins[name])
            ex = np.array([a for _, _, a in self.bins[name]]) * Dn
            out[f"dist_{name}"] = ((obs - ex) ** 2 / ex).sum(axis=1)
        # 10. 合計値の自己相関（Ljung–Box, ラグ1〜10）
        s = f["sum"].reshape(S, Dn).astype(np.float64)
        s = s - s.mean(axis=1, keepdims=True)
        den = (s ** 2).sum(axis=1)
        q = np.zeros(S)
        for lag in range(1, 11):
            r = (s[:, lag:] * s[:, :-lag]).sum(axis=1) / den
            q += r ** 2 / (Dn - lag)
        out["autocorr"] = Dn * (Dn + 2) * q
        # 11. 下1桁の偏り
        ld = np.zeros((S, 10))
        for dgt in range(10):
            cols = [i - 1 for i in range(1, g.n + 1) if i % 10 == dgt]
            ld[:, dgt] = cnt[:, cols].sum(axis=1) / (len(cols) * Dn * p)
        out["last_digit"] = ((ld - 1) ** 2).sum(axis=1)
        return out


TESTS = {
    "freq": ("本数字の出現回数の偏り", "両側ではなく大きいほど偏り"),
    "freq_max": ("最多出現数字の回数（ホット数字の極端さ）", ""),
    "bonus": ("ボーナス数字の出現回数の偏り", ""),
    "pair": ("2数字の組（ペア）の同時出現の偏り", ""),
    "halves": ("前半と後半で出やすい数字が変わったか", ""),
    "carry_mean": ("前回と同じ数字（引っ張り）の多さ", "符号つき"),
    "slide_mean": ("前回の数字の両隣（スライド）の多さ", "符号つき"),
    "hot10": ("直近10回によく出た数字が次も出るか（ホット/コールド）", "符号つき"),
    "runs": ("出る・出ないの並びの規則性（連の検定）", ""),
    "dist_sum": ("合計値の分布", ""),
    "dist_odd": ("奇数の個数の分布", ""),
    "dist_consec": ("連番の組数の分布", ""),
    "dist_low": ("小さい数字の個数の分布", ""),
    "dist_span": ("最大−最小の分布", ""),
    "autocorr": ("合計値の前後の回の相関（ラグ1〜10）", ""),
    "last_digit": ("下1桁の偏り", ""),
}
SIGNED = {"carry_mean", "slide_mean", "hot10"}


def holm(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, float)
    o = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    run = 0.0
    for r, i in enumerate(o):
        run = max(run, (m - r) * p[i])
        adj[i] = min(run, 1.0)
    return adj


def randomness_tests(g: Game, df: pd.DataFrame, n_sims: int = 2000, seed: int = 0, batch: int = 50) -> pd.DataFrame:
    main = D.main_numbers(g, df)[None]
    bonus = D.bonus_numbers(g, df)[None]
    Dn = main.shape[1]
    S = _Stats(g, Dn)
    obs = {k: float(v[0]) for k, v in S.compute(main, bonus).items()}
    rng = np.random.default_rng(seed)
    sims: dict[str, list] = {k: [] for k in obs}
    done = 0
    while done < n_sims:
        b = min(batch, n_sims - done)
        m, bo = sim_draws(g, b, Dn, rng)
        for k, v in S.compute(m, bo).items():
            sims[k].append(v)
        done += b
    rows = []
    for k, o in obs.items():
        s = np.concatenate(sims[k])
        if k in SIGNED:
            pv = (1 + (np.abs(s) >= abs(o)).sum()) / (1 + len(s))
        else:
            pv = (1 + (s >= o).sum()) / (1 + len(s))
        rows.append({"test": k, "name": TESTS[k][0], "observed": o, "null_mean": float(s.mean()),
                     "null_p05": float(np.quantile(s, 0.05)), "null_p95": float(np.quantile(s, 0.95)), "p": pv})
    out = pd.DataFrame(rows)
    out = pd.concat([out, set_ball_tests(g, df, n_perm=n_sims, seed=seed), weekday_test(g, df, n_perm=n_sims, seed=seed)],
                    ignore_index=True)
    out["p_holm"] = holm(out["p"].to_numpy())
    return out


def _contingency_chi2(groups: np.ndarray, Y: np.ndarray, levels) -> float:
    tab = np.stack([Y[groups == lv].sum(axis=0) for lv in levels])
    ex = tab.sum(axis=1, keepdims=True) * tab.sum(axis=0, keepdims=True) / tab.sum()
    return float(((tab - ex) ** 2 / np.where(ex > 0, ex, 1)).sum())


def set_ball_tests(g: Game, df: pd.DataFrame, n_perm: int = 2000, seed: int = 0) -> pd.DataFrame:
    sb = df["set_ball"]
    ok = sb.notna().to_numpy()
    if ok.sum() < 100:
        return pd.DataFrame()
    Y = D.indicator(g, D.main_numbers(g, df))[ok].astype(np.float32)
    lab = sb[ok].to_numpy().astype(str)
    levels = sorted(set(lab))
    rng = np.random.default_rng(seed + 1)
    obs = _contingency_chi2(lab, Y, levels)
    perm = np.array([_contingency_chi2(rng.permutation(lab), Y, levels) for _ in range(n_perm)])
    rows = [{"test": "setball_numbers", "name": "セット球によって出やすい数字が違うか", "observed": obs,
             "null_mean": float(perm.mean()), "null_p05": float(np.quantile(perm, .05)),
             "null_p95": float(np.quantile(perm, .95)), "p": (1 + (perm >= obs).sum()) / (1 + n_perm)}]
    # セット球の使われ方：同じセット球が続く率（無作為なら 1/種類数）
    rep = float((lab[1:] == lab[:-1]).mean())
    perm_rep = np.array([(x[1:] == x[:-1]).mean() for x in (rng.permutation(lab) for _ in range(n_perm))])
    rows.append({"test": "setball_repeat", "name": "同じセット球が続く率", "observed": rep,
                 "null_mean": float(perm_rep.mean()), "null_p05": float(np.quantile(perm_rep, .05)),
                 "null_p95": float(np.quantile(perm_rep, .95)),
                 "p": (1 + (np.abs(perm_rep - perm_rep.mean()) >= abs(rep - perm_rep.mean())).sum()) / (1 + n_perm)})
    return pd.DataFrame(rows)


def weekday_test(g: Game, df: pd.DataFrame, n_perm: int = 2000, seed: int = 0) -> pd.DataFrame:
    wd = pd.to_datetime(df["date"]).dt.weekday.to_numpy()
    levels = sorted(set(wd))
    if len(levels) < 2 or min((wd == lv).sum() for lv in levels) < 100:
        return pd.DataFrame()
    Y = D.indicator(g, D.main_numbers(g, df)).astype(np.float32)
    rng = np.random.default_rng(seed + 2)
    obs = _contingency_chi2(wd, Y, levels)
    perm = np.array([_contingency_chi2(rng.permutation(wd), Y, levels) for _ in range(n_perm)])
    return pd.DataFrame([{"test": "weekday", "name": "曜日によって出やすい数字が違うか", "observed": obs,
                          "null_mean": float(perm.mean()), "null_p05": float(np.quantile(perm, .05)),
                          "null_p95": float(np.quantile(perm, .95)), "p": (1 + (perm >= obs).sum()) / (1 + n_perm)}])


# ───────── 検出力：偏りがあったら見つけられるか ─────────
def power_analysis(g: Game, n_draws: int, deltas=(0.05, 0.1, 0.15, 0.2, 0.3), n_rep: int = 400, seed: int = 0,
                   alpha: float = 0.05) -> pd.DataFrame:
    """数字1つだけ出やすさが (1+δ) 倍のとき、出現回数の検定（Holm補正前、α=5%）で見つかる割合

    「その数字を事前に指定した検定」と「どれか1つが偏っているかの検定（全体のχ²）」の両方
    """
    from .synth import draw_numbers
    rng = np.random.default_rng(seed)
    p = g.k / g.n
    crit = st.chi2.ppf(1 - alpha, g.n - 1)
    rows = []
    for dl in deltas:
        w = np.ones(g.n)
        w[0] = 1 + dl
        hit_any = hit_one = 0
        eff = []
        for _ in range(n_rep):
            m, _ = draw_numbers(g, n_draws, rng, w)
            cnt = np.bincount(m.ravel() - 1, minlength=g.n)
            E = n_draws * p
            chi = ((cnt - E) ** 2).sum() / (n_draws * p * (1 - p) * g.n / (g.n - 1))
            hit_any += chi > crit
            z = (cnt[0] - E) / np.sqrt(n_draws * p * (1 - p))
            hit_one += z > st.norm.ppf(1 - alpha)
            eff.append(cnt[0] / n_draws)
        rows.append({"delta": dl, "appear_rate": float(np.mean(eff)), "uniform_rate": p,
                     "power_any": hit_any / n_rep, "power_known": hit_one / n_rep})
    return pd.DataFrame(rows)


# ───────── 傾向の表（レポート用） ─────────
def number_table(g: Game, df: pd.DataFrame) -> pd.DataFrame:
    Y = D.indicator(g, D.main_numbers(g, df))
    B = D.indicator(g, D.bonus_numbers(g, df))
    Dn = len(Y)
    p = g.k / g.n
    rows = []
    for i in range(g.n):
        idx = np.flatnonzero(Y[:, i])
        gaps = np.diff(idx) if len(idx) > 1 else np.array([])
        rows.append({
            "num": i + 1,
            "count": int(Y[:, i].sum()),
            "expected": Dn * p,
            "z": (Y[:, i].sum() - Dn * p) / np.sqrt(Dn * p * (1 - p)),
            "last10": int(Y[-10:, i].sum()), "last50": int(Y[-50:, i].sum()), "last100": int(Y[-100:, i].sum()),
            "bonus": int(B[:, i].sum()),
            "since": int(Dn - 1 - idx[-1]) if len(idx) else Dn,
            "max_gap": int(gaps.max()) if len(gaps) else Dn,
        })
    return pd.DataFrame(rows)


def pair_table(g: Game, df: pd.DataFrame, top: int = 15) -> pd.DataFrame:
    Y = D.indicator(g, D.main_numbers(g, df)).astype(np.int32)
    C = Y.T @ Y
    iu = np.triu_indices(g.n, 1)
    Ep = len(Y) * g.k * (g.k - 1) / (g.n * (g.n - 1))
    t = pd.DataFrame({"a": iu[0] + 1, "b": iu[1] + 1, "count": C[iu]})
    t["expected"] = Ep
    return t.sort_values("count", ascending=False).head(top).reset_index(drop=True)


def distribution_table(g: Game, df: pd.DataFrame, name: str) -> pd.DataFrame:
    v, p = exact_distribution(g, name)
    f = features(g, D.main_numbers(g, df))[name]
    obs = pd.Series(f).value_counts()
    t = pd.DataFrame({"value": v, "exact": p})
    t["observed"] = t["value"].map(obs).fillna(0).astype(int) / len(f)
    return t


def carry_table(g: Game, df: pd.DataFrame) -> pd.DataFrame:
    """前回と同じ数字の個数：観測と厳密な確率（超幾何分布）"""
    Y = D.indicator(g, D.main_numbers(g, df))
    ov = (Y[1:] * Y[:-1]).sum(axis=1)
    rows = []
    for m in range(g.k + 1):
        ex = comb(g.k, m) * comb(g.n - g.k, g.k - m) / comb(g.n, g.k)
        rows.append({"value": m, "exact": ex, "observed": float((ov == m).mean())})
    return pd.DataFrame(rows)


def set_ball_table(df: pd.DataFrame) -> pd.DataFrame:
    sb = df["set_ball"].dropna()
    if sb.empty:
        return pd.DataFrame()
    t = sb.value_counts().rename_axis("set").reset_index(name="count").sort_values("set")
    last = {s: int(df.loc[df["set_ball"] == s, "draw"].max()) for s in t["set"]}
    t["last_draw"] = t["set"].map(last)
    return t.reset_index(drop=True)
