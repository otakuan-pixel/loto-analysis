"""次の回の買い目

1. 期待値重視（推奨）：当たる確率は全組合せ同じ。人気の薄い組合せ（当たったとき分ける人が少ない）を、
   互いの重なりを抑えて選ぶ。人気がありそうな並び（等差・3連番・過去の当選番号など）は除く。
2. 傾向重視（参考）：予想モデルの合議で確率が高い数字から作る。ただし期待値が平均以上のものに限る
   （予想モデルは過去の検証で無作為を上回っていないので、当たる確率は 1 と同じ）
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import data as D
from .backtest import context
from .combos import all_combos
from .ev import NextCtx, choose, ev_exact, popular_pattern_mask, reference_ev, score_all
from .games import Game
from .models import ENSEMBLE, MODELS, to_marginals


def next_probs(g: Game, df: pd.DataFrame, names: list[str] | None = None) -> dict[str, np.ndarray]:
    """各モデルの「次の回」の確率（履歴の末尾に空の回を足して、最後の行を取る）"""
    names = names or ENSEMBLE
    c = context(g, df)
    c.Y = np.vstack([c.Y, np.zeros((1, g.n), c.Y.dtype)])
    c.B = np.vstack([c.B, np.zeros((1, g.n), c.B.dtype)])
    c.set_ball = np.append(c.set_ball, "")
    out = {nm: MODELS[nm][1](c)[-1] for nm in names}
    out["ensemble"] = to_marginals(np.mean([out[k] for k in names if k in out], axis=0)[None], g.k)[0]
    return out


def trend_tickets(g: Game, ctx: NextCtx, probs: np.ndarray, scores: dict, n: int = 5, max_overlap: int | None = None,
                  ev_floor: float | None = None) -> pd.DataFrame:
    if max_overlap is None:
        max_overlap = 2 if g.k == 6 else 3
    c, m = all_combos(g)
    lp = np.log(probs)
    ts = np.zeros(len(c), np.float32)
    for j in range(g.k):
        ts += lp[c[:, j].astype(int) - 1].astype(np.float32)
    floor = ev_floor if ev_floor is not None else float(np.median(scores["ev"]))
    order = np.argsort(-ts)[:200_000]
    order = order[scores["ev"][order] >= floor]
    order = order[~popular_pattern_mask(g, c[order], m[order], ctx)]
    chosen = []
    for i in order:
        if all(int(np.bitwise_count(m[i] & m[j])) <= max_overlap for j in chosen):
            chosen.append(i)
        if len(chosen) >= n:
            break
    ex = ev_exact(g, ctx, c[chosen], n_mc=120) if chosen else np.zeros((0, len(g.tiers) + 1))
    return pd.DataFrame({"numbers": [" ".join(f"{x:02d}" for x in c[i]) for i in chosen],
                         "trend": [float(ts[i]) for i in chosen], "ev": ex[:, -1] if len(ex) else [],
                         "mu1": [float(scores["mu1"][i]) for i in chosen]})


def make(g: Game, df: pd.DataFrame, ctx: NextCtx, n_ev: int = 10, n_trend: int = 5) -> dict:
    sc = score_all(g, ctx)
    ev_t = choose(g, ctx, n_ev, scores=sc)
    probs = next_probs(g, df)
    tr_t = trend_tickets(g, ctx, probs["ensemble"], sc, n=n_trend)
    ref = reference_ev(g, ctx, scores=sc)
    return {"ev": ev_t, "trend": tr_t, "probs": probs, "ref": ref, "scores_mean": float(sc["ev"].mean())}
