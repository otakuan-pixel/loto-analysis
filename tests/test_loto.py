"""オフラインで動く検査（ネットワーク不要）

  python -m pytest -q
"""
from datetime import date
from itertools import combinations
from math import comb

import numpy as np
import pandas as pd
import pytest

from loto import data as D
from loto.games import LOTO6, LOTO7


# ───────── 確率と等級 ─────────
def test_exact_probabilities():
    assert round(1 / LOTO6.probs[0]) == 6_096_454
    assert round(1 / LOTO6.probs[1]) == 1_016_076
    assert round(1 / LOTO6.probs[2]) == 28_224
    assert round(1 / LOTO7.probs[0]) == 10_295_472
    assert round(1 / LOTO7.probs[1]) == 735_391
    assert round(1 / LOTO7.probs[2]) == 52_528
    for g in (LOTO6, LOTO7):
        tot = sum(g.p_match(m, j) for m in range(g.k + 1) for j in range(g.b + 1))
        assert abs(tot - 1) < 1e-12


def test_tier_of():
    g = LOTO6
    assert g.tier_of(6, 0) == 1 and g.tier_of(5, 1) == 2 and g.tier_of(5, 0) == 3
    assert g.tier_of(4, 1) == 4 and g.tier_of(3, 0) == 5 and g.tier_of(2, 1) == 0
    g = LOTO7
    assert g.tier_of(7, 0) == 1 and g.tier_of(6, 1) == 2 and g.tier_of(6, 0) == 3
    assert g.tier_of(5, 2) == 4 and g.tier_of(4, 0) == 5 and g.tier_of(3, 1) == 6 and g.tier_of(3, 0) == 0


def test_tier_probs_by_brute_force_small():
    """数字が少ないゲームで、全通り数えた確率と一致"""
    from loto.games import Game, Tier
    g = Game("mini", "mini", n=9, k=3, b=1, price=1, tiers=(Tier("1", 3, 0, 1), Tier("2", 2, 1, 1), Tier("3", 2, 0, 0)),
             weekdays=(0,), first_date=date(2000, 1, 3), cap=1, cap_co=1)
    T = {1, 2, 3}
    cnt = np.zeros(4)
    tot = 0
    for W in combinations(range(1, 10), 3):
        for b in set(range(1, 10)) - set(W):
            cnt[int(g.tier_of(len(T & set(W)), int(b in T)))] += 1
            tot += 1
    assert np.allclose(cnt[1:] / tot, g.probs)


def test_next_draw_date():
    assert LOTO6.next_draw_date(date(2026, 11, 26)) == date(2026, 11, 30)   # 木 → 月
    assert LOTO6.next_draw_date(date(2026, 11, 30)) == date(2026, 12, 3)    # 月 → 木
    assert LOTO7.next_draw_date(date(2026, 11, 27)) == date(2026, 12, 4)    # 金 → 金
    assert LOTO6.next_draw_date(date(2026, 12, 28)) == date(2027, 1, 4)     # 年末年始は休止


# ───────── 全組合せ ─────────
def test_all_combos_and_index():
    from loto.combos import all_combos, combo_index, match_counts, mask_of
    c, m = all_combos(LOTO6)
    assert c.shape == (6_096_454, 6) and (np.diff(c.astype(int), axis=1) > 0).all()
    for i in [0, 1, 12345, 3_000_000, len(c) - 1]:
        assert combo_index(LOTO6, c[i]) == i
    mc = match_counts(m, mask_of([1, 2, 3, 4, 5, 6]))
    assert (mc == 6).sum() == 1
    assert (mc == 3).sum() == comb(6, 3) * comb(37, 3)


def test_exact_distribution_mean():
    from loto.combos import exact_distribution
    for g in (LOTO6, LOTO7):
        v, p = exact_distribution(g, "sum")
        assert abs((v * p).sum() - g.k * (g.n + 1) / 2) < 1e-9
        v, p = exact_distribution(g, "odd")
        odd = (g.n + 1) // 2
        for x, px in zip(v, p):
            assert abs(px - comb(odd, x) * comb(g.n - odd, g.k - x) / comb(g.n, g.k)) < 1e-12


# ───────── 基本対称式と人気モデル ─────────
def test_esp_and_loo():
    from loto.popularity import esp, esp_loo
    rng = np.random.default_rng(0)
    x = rng.random((3, 8))
    e = esp(x, 4)
    for r in range(3):
        for j in range(5):
            ref = sum(np.prod(x[r, list(s)]) for s in combinations(range(8), j))
            assert abs(e[r, j] - ref) < 1e-10
    L = esp_loo(x, e)
    for i in range(8):
        e2 = esp(np.delete(x, i, axis=1), 4)
        assert np.allclose(L[:, i, :], e2)


def test_tier_fractions_sum_to_probabilities_when_uniform():
    """全員が同じ重みなら、等級ごとの割合は厳密な確率に一致"""
    from loto.popularity import tier_fractions
    from loto.synth import draw_numbers
    for g in (LOTO6, LOTO7):
        m, b = draw_numbers(g, 5, np.random.default_rng(1))
        F = tier_fractions(g, np.ones((5, g.n)), D.indicator(g, m).astype(float), D.indicator(g, b).astype(float))
        assert np.allclose(F, g.probs[None, :])


def test_popularity_gradient_and_recovery():
    from loto import popularity as P
    from loto.synth import simulate_history, true_player_model
    g = LOTO6
    df = simulate_history(g, 400, seed=2)
    pr = P._Problem(g, df, P.default_tiers(g, df))
    x = np.random.default_rng(0).normal(0, 0.2, g.n + len(P.NUMFEAT) + 1)
    _, gr = pr.objective(x)
    h = 1e-5
    for i in [0, 7, 30, g.n, g.n + 3, len(x) - 1]:
        e = np.zeros_like(x)
        e[i] = h
        num = (pr.objective(x + e)[0] - pr.objective(x - e)[0]) / (2 * h)
        assert abs(num - gr[i]) < 1e-4 * max(1, abs(gr[i]))
    m = P.fit(g, simulate_history(g, 1000, seed=3))
    tr = true_player_model(g)
    assert np.corrcoef(m.theta, tr["theta"])[0, 1] > 0.98
    assert abs(m.lam - tr["lam"]) < 0.06
    assert abs(m.beta[0] - tr["beta"][0]) < 0.08


def test_expected_split_matches_sum():
    from scipy.stats import poisson
    from loto.ev import expected_split
    xs = np.arange(3000)
    for mu in [1e-4, 0.5, 3.0, 50.0]:
        pm = poisson.pmf(xs, mu)
        for pool, cap in [(6e8, 2e8), (1e8, 2e8), (1e6, None)]:
            ref = (pm * np.minimum(pool / (1 + xs), cap if cap else np.inf)).sum()
            assert abs(expected_split(pool, np.array([mu]), cap)[0] - ref) / ref < 1e-8


# ───────── 予想モデル：未来の情報を使っていないか ─────────
def test_models_have_no_lookahead():
    from loto.backtest import context
    from loto.models import MODELS
    from loto.synth import simulate_history
    g = LOTO6
    df = simulate_history(g, 260, seed=4)
    c1 = context(g, df, refit=50)
    df2 = df.copy()
    rng = np.random.default_rng(9)
    for t in range(200, 260):  # 200回目以降を入れ替える
        nums = np.sort(rng.choice(np.arange(1, 44), 7, replace=False))
        for i in range(6):
            df2.loc[t, f"n{i + 1}"] = nums[i]
        df2.loc[t, "b1"] = nums[6]
    c2 = context(g, D.normalize(g, df2), refit=50)
    for name, (_, fn) in MODELS.items():
        if name in ("logistic", "gbm"):
            continue
        p1, p2 = fn(c1), fn(c2)
        assert np.allclose(p1[:201], p2[:201]), name
        assert np.allclose(p1.sum(axis=1), g.k, atol=1e-6), name


def test_backtest_uniform_data_has_no_edge():
    from loto.backtest import run
    from loto.synth import simulate_history
    g = LOTO6
    df = simulate_history(g, 500, seed=11)
    res, base, sel = run(g, df, warm=100, names=["uniform", "freq_all", "dirichlet", "carry", "markov"])
    assert (res["p_ll_holm"].dropna() > 0.01).all()
    assert abs(base["hits_mean"] - 36 / 43) < 0.02


def test_backtest_detects_planted_bias():
    from loto.backtest import run
    from loto.synth import simulate_history
    g = LOTO6
    bias = np.ones(g.n)
    bias[[2, 10, 20, 30]] = 1.6
    df = simulate_history(g, 1200, seed=12, bias=bias)
    res, _, _ = run(g, df, warm=100, names=["uniform", "freq_all", "dirichlet"])
    r = res.set_index("model")
    assert r.loc["dirichlet", "p_hits_holm"] < 0.01
    assert r.loc["dirichlet", "dll"] > 0


# ───────── 検定 ─────────
def test_audit_runs_and_pvalues_valid():
    from loto.audit import randomness_tests
    from loto.synth import simulate_history
    g = LOTO7
    df = simulate_history(g, 300, seed=5)
    t = randomness_tests(g, df, n_sims=60)
    assert len(t) >= 16
    assert t["p"].between(0, 1).all() and t["p_holm"].between(0, 1).all()


# ───────── 期待値と買い目 ─────────
def test_ev_pipeline_prefers_unpopular():
    from loto import ev
    from loto.synth import simulate_history
    g = LOTO6
    df = simulate_history(g, 700, seed=6)
    ctx = ev.next_context(g, df)
    sc = ev.score_all(g, ctx)
    c, _ = ev.all_combos(g)
    rng = np.random.default_rng(0)
    pick = rng.choice(len(c), 150, replace=False)
    ex = ev.ev_exact(g, ctx, c[pick], n_mc=60)
    assert np.corrcoef(sc["ev"][pick], ex[:, -1])[0, 1] > 0.9   # 近似と精密計算の順位がそろう
    t = ev.choose(g, ctx, 5, scores=sc, pool=100_000)
    assert len(t) == 5
    ref = ev.reference_ev(g, ctx, n=60, scores=sc)
    assert t["ev"].min() > ref["random_mean"] > ref["popular_mean"]
    sets = [set(map(int, s.split())) for s in t["numbers"]]
    assert all(len(a & b) <= 2 for i, a in enumerate(sets) for b in sets[i + 1:])


# ───────── データ ─────────
def test_normalize_and_validate():
    from loto.synth import simulate_history
    g = LOTO6
    df = simulate_history(g, 50, seed=7)
    shuffled = df.sample(frac=1, random_state=0)
    n = D.normalize(g, shuffled)
    assert (n["draw"].diff().dropna() == 1).all()
    assert D.validate(g, n) == []
    bad = n.copy()
    bad.loc[3, "n2"] = bad.loc[3, "n1"]
    assert any("重複" in e for e in D.validate(g, D.normalize(g, bad)))


def test_settle(tmp_path):
    from loto.settle import settle
    from loto.synth import simulate_history
    g = LOTO6
    df = simulate_history(g, 30, seed=8)
    last = df.iloc[-1]
    win = " ".join(str(int(last[f"n{i}"])) for i in range(1, 7))
    pd.DataFrame([{"draw": int(last["draw"]), "date": last["date"], "kind": "ev", "no": 1, "numbers": win, "ev": 0.5}]
                 ).to_csv(tmp_path / "picks.csv", index=False)
    md = settle(g, df, tmp_path / "picks.csv")
    assert "1等 1口" in md


def test_sales_close_and_merge_picks():
    from loto.__main__ import merge_picks, sales_closed
    jst = lambda s: pd.Timestamp(s, tz="Asia/Tokyo")
    assert not sales_closed("2026-12-10", jst("2026-12-10 18:29"))
    assert sales_closed("2026-12-10", jst("2026-12-10 18:30"))
    assert sales_closed("2026-12-10", pd.Timestamp("2026-12-10 09:31", tz="UTC"))  # 18:31 JST
    row = lambda d, n, t: {"draw": d, "date": "x", "kind": "ev", "no": 1, "numbers": n, "ev": 0.5, "made_at": t}
    old = pd.DataFrame([row(1, "01 02 03 04 05 06", "a"), row(2, "07 08 09 10 11 12", "b")])
    same = merge_picks(old, pd.DataFrame([row(2, "07 08 09 10 11 12", "c")]), 2)
    assert same["made_at"].tolist() == ["a", "b"]  # 同じ買い目なら作成時刻を残す
    diff = merge_picks(old, pd.DataFrame([row(2, "13 14 15 16 17 18", "c")]), 2)
    assert diff["made_at"].tolist() == ["a", "c"] and len(diff) == 2
    new = merge_picks(old, pd.DataFrame([row(3, "19 20 21 22 23 24", "d")]), 3)
    assert new["draw"].tolist() == [1, 2, 3]


# ───────── 取得（実データの一部） ─────────
def test_parse_thekyo_fixtures():
    from pathlib import Path
    from loto.fetch import parse_thekyo
    fx = Path(__file__).parent / "fixtures"
    d6 = parse_thekyo(LOTO6, (fx / "loto6_head_tail.csv").read_bytes())
    r = d6.iloc[0]
    assert r["draw"] == 1 and r["date"] == "2000-10-05"
    assert [r[f"n{i}"] for i in range(1, 7)] == [2, 8, 10, 13, 27, 30] and r["b1"] == 39
    assert r["w1"] == 2 and r["p1"] == 45513600 and r["p5"] == 1000
    assert d6.iloc[-1]["draw"] == 2158
    d7 = parse_thekyo(LOTO7, (fx / "loto7_sample.csv").read_bytes())
    r = d7.iloc[1]
    assert r["draw"] == 2 and [r["b1"], r["b2"]] == [12, 32]   # ボーナスも昇順
    assert d7["carryover"].max() == 2147483647                  # 取得先の頭打ち（sales.enrich で直す）


def test_sales_estimate_on_synthetic():
    """当せん金から逆算した販売額が、本当の販売額と比例する"""
    from loto.sales import enrich
    from loto.synth import simulate_history
    g = LOTO6
    df = simulate_history(g, 400, seed=21)
    truth = df["sales"].astype(float).to_numpy()
    df2 = df.copy()
    df2["sales"] = pd.NA
    est = enrich(g, df2)["sales"].astype(float).to_numpy()
    assert np.corrcoef(truth, est)[0, 1] > 0.98
    assert abs(np.median(est / truth) - 1) < 0.05


def test_caps_history():
    assert LOTO6.caps("2010-01-07") == (200_000_000, 400_000_000)
    assert LOTO6.caps("2026-11-30") == (200_000_000, 600_000_000)
    assert LOTO7.caps("2016-01-08")[1] == 800_000_000 and LOTO7.caps("2026-12-04")[1] == 1_200_000_000
