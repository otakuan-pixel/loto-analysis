"""予想モデルのウォークフォワード検証

t 回目の予想には t 回目より前だけを使い、全回で答え合わせする。
  - 対数尤度の差（無作為との比較。正なら無作為より当たる確率を高く見積もれている）
  - 予想上位 k 個の買い目の一致数（無作為の期待値 k²/n と比較）と等級・実際の当せん金での回収率
  - 前半で一番良かったモデルを選び、後半で確認（選び方による見かけの好成績を除く）
  - モデル数ぶんの多重比較は Holm 法で補正
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats as st

from . import data as D
from .audit import holm
from .games import Game
from .models import LABELS, Ctx, run_all


def context(g: Game, df: pd.DataFrame, refit: int = 100) -> Ctx:
    return Ctx(
        g=g,
        Y=D.indicator(g, D.main_numbers(g, df)),
        B=D.indicator(g, D.bonus_numbers(g, df)),
        set_ball=df["set_ball"].fillna("").astype(str).to_numpy(),
        refit=refit,
    )


def top_ticket(P: np.ndarray, k: int, rng: np.random.Generator | None = None) -> np.ndarray:
    """各回の確率上位 k 個（同点は乱数で崩す）→ (D, k) の列番号"""
    jitter = (rng or np.random.default_rng(0)).random(P.shape) * 1e-9
    return np.argsort(-(P + jitter), axis=1)[:, :k]


def realized_prizes(g: Game, df: pd.DataFrame) -> np.ndarray:
    """その買い目が当たっていたらもらえた額。販売額があれば、当せんが無かった等級・自分が加わって薄まる分も入れる"""
    if df["sales"].notna().all():
        from .ev import counterfactual_prizes
        return counterfactual_prizes(g, df)
    return D.prizes(g, df)


def evaluate(g: Game, df: pd.DataFrame, preds: dict[str, np.ndarray], warm: int = 100, seed: int = 0) -> pd.DataFrame:
    Y = D.indicator(g, D.main_numbers(g, df)).astype(float)
    B = D.indicator(g, D.bonus_numbers(g, df)).astype(float)
    prize_raw = realized_prizes(g, df)
    prize = np.nan_to_num(prize_raw)
    has_prize = np.isfinite(prize_raw).all(axis=1)
    idx = np.arange(warm, len(Y))
    half = idx[len(idx) // 2]
    pu = g.k / g.n
    ll_u = (Y[idx] * np.log(pu) + (1 - Y[idx]) * np.log(1 - pu)).sum(axis=1)
    hit_mean0 = g.k * pu
    hit_var0 = g.k * pu * (1 - pu) * (g.n - g.k) / (g.n - 1)
    rng = np.random.default_rng(seed)
    rows = []
    for name, P in preds.items():
        Pi = P[idx]
        ll = (Y[idx] * np.log(Pi) + (1 - Y[idx]) * np.log(1 - Pi)).sum(axis=1)
        d = ll - ll_u
        tick = top_ticket(Pi, g.k, rng)
        r = np.arange(len(idx))[:, None]
        hits = Y[idx][r, tick].sum(axis=1)
        bh = B[idx][r, tick].sum(axis=1)
        tier = g.tier_of(hits, bh)
        pay = np.where(tier > 0, prize[idx, np.maximum(tier - 1, 0)], 0.0)
        okp = has_prize[idx]
        first, second = idx < half, idx >= half
        se = d.std(ddof=1) / np.sqrt(len(d)) if d.std() > 0 else np.nan
        tstat = d.mean() / se if se and np.isfinite(se) and se > 0 else 0.0
        zh = (hits.mean() - hit_mean0) / np.sqrt(hit_var0 / len(hits))
        rows.append({
            "model": name, "label": LABELS.get(name, name),
            "dll": d.mean(), "dll_se": se if np.isfinite(se) else 0.0,
            "p_ll": float(st.norm.sf(tstat)) if name != "uniform" else 1.0,
            "dll_first": d[first].mean(), "dll_second": d[second].mean(),
            "p_ll_second": float(st.norm.sf(d[second].mean() / (d[second].std(ddof=1) / np.sqrt(second.sum()))))
            if d[second].std() > 0 else 1.0,
            "hits": hits.mean(), "hits_z": zh, "p_hits": float(st.norm.sf(zh)) if name != "uniform" else 1.0,
            "hits_first": hits[first].mean(), "hits_second": hits[second].mean(),
            "return": pay[okp].sum() / (g.price * okp.sum()) if okp.any() else np.nan,
            **{f"t{i}": int((tier == i).sum()) for i in range(1, len(g.tiers) + 1)},
            "n": len(idx),
        })
    out = pd.DataFrame(rows)
    mask = out["model"] != "uniform"
    out.loc[mask, "p_ll_holm"] = holm(out.loc[mask, "p_ll"].to_numpy())
    out.loc[mask, "p_hits_holm"] = holm(out.loc[mask, "p_hits"].to_numpy())
    return out


def random_ticket_baseline(g: Game, df: pd.DataFrame, warm: int = 100, n_tickets: int = 2000, seed: int = 1) -> dict:
    """無作為な買い目の成績の分布（同じ回数・同じ当せん金で）"""
    Y = D.indicator(g, D.main_numbers(g, df)).astype(bool)
    B = D.indicator(g, D.bonus_numbers(g, df)).astype(bool)
    prize = realized_prizes(g, df)
    ok = np.isfinite(prize).all(axis=1)
    idx = np.arange(warm, len(Y))
    idx_p = idx[ok[idx]]
    rng = np.random.default_rng(seed)
    hits_means, rets = [], []
    for _ in range(n_tickets // 100):
        tick = np.argsort(rng.random((100, len(idx), g.n)), axis=2)[:, :, :g.k]
        h = np.take_along_axis(np.broadcast_to(Y[idx], (100,) + Y[idx].shape), tick, axis=2).sum(axis=2)
        bh = np.take_along_axis(np.broadcast_to(B[idx], (100,) + B[idx].shape), tick, axis=2).sum(axis=2)
        hits_means.append(h.mean(axis=1))
        tier = g.tier_of(h, bh)
        pr = np.nan_to_num(prize[idx])
        pay = np.where(tier > 0, np.take_along_axis(np.broadcast_to(pr, (100,) + pr.shape),
                                                    np.maximum(tier - 1, 0)[..., None].astype(int), axis=2)[..., 0], 0)
        rets.append(pay[:, ok[idx]].sum(axis=1) / (g.price * max(len(idx_p), 1)))
    hm = np.concatenate(hits_means)
    rt = np.concatenate(rets)
    # 厳密な期待回収率：各回の当せん金 × 等級の確率
    exact = float((np.nan_to_num(prize[idx_p]) * g.probs).sum(axis=1).mean() / g.price) if len(idx_p) else np.nan
    return {"hits_mean": float(hm.mean()), "hits_p95": float(np.quantile(hm, 0.95)), "hits_p05": float(np.quantile(hm, 0.05)),
            "return_mean": float(rt.mean()), "return_p05": float(np.quantile(rt, 0.05)),
            "return_p95": float(np.quantile(rt, 0.95)), "return_exact": exact, "n_tickets": len(hm)}


def select_and_confirm(res: pd.DataFrame) -> dict:
    """前半の対数尤度で一番良いモデルを選び、後半の成績を見る"""
    r = res[res["model"] != "uniform"]
    best = r.sort_values("dll_first", ascending=False).iloc[0]
    return {"model": best["model"], "label": best["label"], "dll_first": float(best["dll_first"]),
            "dll_second": float(best["dll_second"]), "p_second": float(best["p_ll_second"]),
            "hits_second": float(best["hits_second"])}


def run(g: Game, df: pd.DataFrame, warm: int = 100, names: list[str] | None = None) -> tuple[pd.DataFrame, dict, dict]:
    c = context(g, df)
    preds = run_all(c, names)
    res = evaluate(g, df, preds, warm=warm)
    base = random_ticket_baseline(g, df, warm=warm)
    sel = select_and_confirm(res)
    return res, base, sel
