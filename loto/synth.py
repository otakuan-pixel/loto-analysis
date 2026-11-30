"""検証用の合成データ

- 抽せん：無作為（または、わざと偏りを入れる）
- 買う人：既知の「人気」モデルで買い、等級ごとの当せん口数と当せん金を作る

使い道：
  1. 本物のデータが無くても全処理を動かす（テスト）
  2. 「偏りがあれば検出できるか」（検出力）と「人気モデルが真の値を取り戻せるか」の確認
"""
from __future__ import annotations

from datetime import timedelta

import numpy as np
import pandas as pd

from . import data as D
from .games import Game
from .popularity import NUMFEAT, PATTERN, number_features, pattern_matrix, tier_fractions


def draw_numbers(g: Game, n_draws: int, rng: np.random.Generator, bias: np.ndarray | None = None):
    """本数字とボーナス数字を抽せん（bias は数字ごとの重み、None なら無作為）

    重みつきの非復元抽出（ガンベル top-k）。重み1なら完全に一様。
    """
    logw = np.zeros(g.n) if bias is None else np.log(np.asarray(bias, float))
    gum = logw[None, :] - np.log(-np.log(rng.random((n_draws, g.n))))
    order = np.argsort(-gum, axis=1)
    main = np.sort(order[:, :g.k] + 1, axis=1)
    bonus = np.sort(order[:, g.k:g.k + g.b] + 1, axis=1)
    return main, bonus


def true_player_model(g: Game) -> dict:
    """合成データの「買う人」の真の値（現実にありそうな向き）"""
    theta = np.zeros(g.n)
    nums = np.arange(1, g.n + 1)
    theta += 0.25 * (nums <= 31)          # 誕生日
    theta += 0.15 * (nums <= 12)          # 月
    theta[[6, 2, 7]] += [0.2, 0.1, 0.1]   # 7・3・8
    theta -= theta.mean()
    return {
        "theta": theta,
        "beta": np.array([0.30, 0.10, 0.10, 0.5])[: len(NUMFEAT)],
        "lam": 0.35,
        "gamma": np.array([0.15, 0.05, 0.03, 0.0, -0.05, 0.0, 0.0])[: len(PATTERN)],
    }


def simulate_history(g: Game, n_draws: int = 1500, seed: int = 0, bias: np.ndarray | None = None,
                     truth: dict | None = None, sales_yen: float | None = None, noise: float = 0.08) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    truth = truth or true_player_model(g)
    main, bonus = draw_numbers(g, n_draws, rng, bias)
    Y = D.indicator(g, main).astype(float)
    Bm = D.indicator(g, bonus).astype(float)
    X = number_features(g, Y, Bm)
    w = np.exp(truth["theta"][None, :] + X @ truth["beta"])
    F = tier_fractions(g, w, Y, Bm)
    sales_yen = sales_yen or (3.0e9 if g.key == "loto6" else 2.7e9)
    sales = np.round(sales_yen * np.exp(rng.normal(0, 0.12, n_draws)) / g.price) * g.price
    T = sales / g.price
    mu = T[:, None] * (truth["lam"] * g.probs + (1 - truth["lam"]) * F)
    mu *= np.exp(pattern_matrix(g, main) @ truth["gamma"])[:, None]
    wins = rng.poisson(mu * np.exp(rng.normal(0, noise, mu.shape)))

    # 当せん金（実際の規則に合わせる）：払戻の総額は売上の45%。ロト6の5等（固定1,000円）を先に払い、
    # 残りを配分率で各等級に分ける。当せんが無い等級の分と、1等の上限を超えた分は次回の1等へ繰り越し
    payout = 0.45
    if g.key == "loto6":
        share = np.array([0.37, 0.11, 0.12, 0.125, 0.0])
        share[:4] /= share[:4].sum()
        fixed = {4: 1000}
    else:
        share = np.array([0.45, 0.07, 0.10, 0.06, 0.14, 0.18])
        share /= share.sum()
        fixed = {}
    prizes = np.zeros_like(mu)
    co = np.zeros(n_draws)
    carry = 0.0
    for t in range(n_draws):
        total = payout * sales[t]
        rest = total - sum(v * wins[t, k] for k, v in fixed.items())
        nxt = 0.0
        for k in range(len(g.tiers)):
            if k in fixed:
                prizes[t, k] = fixed[k] if wins[t, k] else 0
                continue
            pool = share[k] * rest + (carry if k == 0 else 0)
            if wins[t, k]:
                cap = g.cap_co if carry > 0 else g.cap
                p = min(np.floor(pool / wins[t, k] / 100) * 100, cap if k == 0 else np.inf)
                prizes[t, k] = p
                nxt += pool - p * wins[t, k]
            else:
                nxt += pool
        carry = nxt
        co[t] = carry

    dates, d = [], g.first_date
    for _ in range(n_draws):
        dates.append(d)
        d = g.next_draw_date(d)
    df = pd.DataFrame({"draw": np.arange(1, n_draws + 1), "date": dates})
    for i in range(g.k):
        df[f"n{i + 1}"] = main[:, i]
    for i in range(g.b):
        df[f"b{i + 1}"] = bonus[:, i]
    df["set_ball"] = rng.choice(list("ABCDEFGHIJ"), n_draws)
    df["sales"] = sales.astype(np.int64)
    for k in range(len(g.tiers)):
        df[f"w{k + 1}"] = wins[:, k]
        df[f"p{k + 1}"] = prizes[:, k].astype(np.int64)
    df["carryover"] = co.astype(np.int64)
    return D.normalize(g, df)
