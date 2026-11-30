"""販売額の推定と、キャリーオーバーの欠損の修正

取得先のCSVには販売実績額が無い。ただし当せん金の総額は売上の一定割合（約45%）で、
等級ごとの配分も規則で決まっているので、払戻の総額から販売額を逆算できる。

  1等に新しく入った額 = 1等の払戻 + 今回のキャリーオーバー − 前回のキャリーオーバー
  払戻の総額           = 1等に新しく入った額 + 2等以下の払戻
  販売額               = 払戻の総額 / 還元率

還元率は「どんな買い方の偏りがあっても、全回で平均すると 当せん口数 = 販売口数 × 厳密な確率」
になることを使い、当せん口数の多い下位の等級から推定する（約45%になる）。

ロト7のCSVはキャリーオーバーが 2,147,483,647（32bit整数の上限）で頭打ちになっている回がある。
その回は、1等の配分率（前後の回から推定）と払戻から、キャリーオーバーを積み上げ直す。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .games import Game

SATURATED = 2_147_483_647


def enrich(g: Game, df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    K = len(g.tiers)
    W = df[[f"w{k}" for k in range(1, K + 1)]].astype(float).fillna(0).to_numpy()
    P = df[[f"p{k}" for k in range(1, K + 1)]].astype(float).fillna(0).to_numpy()
    co = df["carryover"].astype(float).fillna(0).to_numpy()
    sat = co >= SATURATED
    pool = W * P
    excl1 = pool[:, 1:].sum(axis=1)
    co_in = np.concatenate([[0.0], co[:-1]])
    ok = ~sat & ~np.concatenate([[False], sat[:-1]])
    new1 = pool[:, 0] + co - co_in
    s1 = np.where(ok, new1 / np.maximum(new1 + excl1, 1), np.nan)
    # 1等の配分率は規則の改定で段階的に変わる → 前後の回の中央値（頭打ちの回は除く）
    s1_era = pd.Series(s1).rolling(15, center=True, min_periods=3).median().interpolate().bfill().ffill().to_numpy()
    tot = np.where(ok, new1 + excl1, excl1 / (1 - s1_era))
    # 頭打ちの回のキャリーオーバーを積み上げ直す
    co_fix = co.copy()
    for t in np.flatnonzero(sat):
        prev = co_fix[t - 1] if t else 0.0
        co_fix[t] = max(prev + s1_era[t] * tot[t] - pool[t, 0], 0.0)
    # 還元率：当せん口数の多い等級（下位2つ）で「Σ当せん口数 = Σ販売口数 × 確率」
    lows = np.argsort(np.median(W, axis=0))[-2:]
    rates = [(tot * g.probs[k]).sum() / (g.price * W[:, k].sum()) for k in lows]
    rate = float(np.mean(rates))
    has = df["sales"].notna() if "sales" in df else pd.Series(False, index=df.index)
    est = np.round(tot / rate / g.price) * g.price
    df["sales"] = df["sales"].astype("Float64").where(has, est) if "sales" in df else est
    df["sales_estimated"] = ~has.to_numpy()
    df["carryover"] = pd.array(np.round(co_fix).astype(np.int64), dtype="Int64")
    df["carryover_fixed"] = sat
    df.attrs["payout_rate"] = rate
    df.attrs["payout_rate_by_tier"] = {g.tiers[k].name: float(r) for k, r in zip(lows, rates)}
    return df
