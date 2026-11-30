"""当せん金と期待値（対策の本体）

当たる確率はどの組合せも同じ。変えられるのは「当たったときに何人で分けるか」だけ。
  1口の期待値 = Σ_等級 P_k × E[ min(賞金総額_k / (1 + 自分以外の当せん口数), 上限) ]
  自分以外の当せん口数 ~ ポアソン(μ_k)、μ_k は人気モデルから（popularity.py）

- prize_model：過去の当せん金から、等級ごとの賞金総額の売上比・固定額・キャリーオーバーの増え方を推定
- score_all  ：全組合せ（ロト6で約610万通り）の期待値を近似式で一度に計算
- ev_exact   ：候補の組合せについて、当選番号をモンテカルロで引き直して期待値を精密に計算
- choose     ：期待値の高い順に、互いの重なりを制限して買い目を選ぶ
- counterfactual_backtest：過去の全回について「人気の何割目の組合せを買っていたら、実際にいくら戻ったか」
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import data as D
from .combos import all_combos, features, mask_of
from .games import Game
from .popularity import PATTERN, PopModel, esp, fit, next_number_features, number_features, pattern_matrix, tier_fractions


# ───────── 当せん金のモデル ─────────
@dataclass
class PrizeModel:
    share: np.ndarray        # 等級ごとの 賞金総額 / 売上
    fixed: np.ndarray        # 固定額の等級はその額（それ以外は nan）
    sales_coef: tuple[float, float, float]  # log 売上 = a + b·log(1+CO/1e8) の (a, b, 残差sd)
    recent_sales: float

    def pool(self, g: Game, sales: float, carry_in: float) -> np.ndarray:
        p = self.share * sales
        p[0] += carry_in
        return p

    def forecast_sales(self, carry_in: float) -> float:
        a, b, _ = self.sales_coef
        return float(np.exp(a + b * np.log1p(carry_in / 1e8)))


def _co_in(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    co = df["carryover"].astype(float).fillna(0).to_numpy()
    return co, np.concatenate([[0.0], co[:-1]])


def prize_model(g: Game, df: pd.DataFrame, recent: int = 50, sales_window: int = 300) -> PrizeModel:
    """配分率は規則の改定で変わるので直近 recent 回の中央値。販売額はキャリーオーバーで増える分を回帰で"""
    df = df.dropna(subset=["sales"]).reset_index(drop=True)
    W, P = D.winners(g, df), D.prizes(g, df)
    sales = df["sales"].astype(float).to_numpy()
    co, co_in = _co_in(df)
    K = len(g.tiers)
    share, fixed = np.zeros(K), np.full(K, np.nan)
    for k in range(K):
        ok = (W[:, k] > 0) & np.isfinite(P[:, k])
        pr = P[ok, k]
        if len(pr) and np.std(pr[-recent * 4:]) / max(np.mean(pr[-recent * 4:]), 1) < 0.01:
            fixed[k] = float(np.median(pr[-recent:]))
            continue
        if k == 0:
            v = (np.nan_to_num(W[:, 0] * P[:, 0]) + co - co_in) / sales
        else:
            v = np.where(ok, W[:, k] * P[:, k], np.nan) / sales
        v = v[-recent:]
        share[k] = float(np.nanmedian(v)) if np.isfinite(v).any() else 0.0
    r = slice(max(0, len(df) - sales_window), len(df))
    x = np.log1p(co_in[r] / 1e8)
    y = np.log(sales[r])
    A = np.vstack([np.ones_like(x), x]).T
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    sd = float(np.std(y - A @ coef))
    return PrizeModel(share=share, fixed=fixed, sales_coef=(float(coef[0]), float(coef[1]), sd),
                      recent_sales=float(np.median(sales[-10:])))


def expected_split(pool, mu, cap: float | None = None) -> np.ndarray:
    """E[min(pool / (1+X), cap)]、X ~ Poisson(mu)

    E[1/(1+X)] = (1 - e^{-μ}) / μ。上限があるときは、上限に当たる x < x0 の分だけ足し引きする
    """
    from math import lgamma
    mu = np.asarray(mu, float)
    pool = np.broadcast_to(np.asarray(pool, float), mu.shape)
    safe = np.where(mu < 1e-8, 1.0, mu)
    inv = np.where(mu < 1e-8, 1.0 - mu / 2, -np.expm1(-mu) / safe)
    out = pool * inv
    if cap is None or not np.isfinite(cap):
        return out
    x0 = int(np.ceil(np.max(pool) / cap - 1)) if np.max(pool) > cap else 0
    logmu = np.log(np.maximum(mu, 1e-300))
    for x in range(x0 + 1):
        pmf = np.exp(-mu + x * logmu - lgamma(x + 1))
        v = pool / (1 + x)
        out = out + pmf * (np.minimum(v, cap) - v)
    return out


# ───────── 次の回の状況 ─────────
@dataclass
class NextCtx:
    g: Game
    pop: PopModel
    prize: PrizeModel
    draw: int
    date: str
    logw: np.ndarray        # (n,)
    logZ: float
    tickets: float          # 販売口数の予測
    carry_in: float
    pools: np.ndarray
    prev_mask: np.uint64
    past_masks: np.ndarray  # 過去の当選番号（そのまま買う人が多い）


def next_context(g: Game, df: pd.DataFrame, pop: PopModel | None = None, prize: PrizeModel | None = None,
                 carry_in: float | None = None, sales: float | None = None) -> NextCtx:
    pop = pop or fit(g, df)
    prize = prize or prize_model(g, df)
    main = D.main_numbers(g, df)
    Y = D.indicator(g, main).astype(float)
    Bm = D.indicator(g, D.bonus_numbers(g, df)).astype(float)
    x = next_number_features(g, Y, Bm)
    logw = pop.logw(x[None])[0]
    logZ = float(np.log(esp(np.exp(logw)[None], g.k)[0, g.k]))
    if carry_in is None:
        carry_in = float(pd.to_numeric(df["carryover"], errors="coerce").fillna(0).iloc[-1])
    if sales is None:
        sales = prize.forecast_sales(carry_in)
    last = pd.to_datetime(df["date"].iloc[-1]).date()
    return NextCtx(g=g, pop=pop, prize=prize, draw=int(df["draw"].iloc[-1]) + 1,
                   date=g.next_draw_date(last).isoformat(), logw=logw, logZ=logZ,
                   tickets=sales / g.price, carry_in=carry_in, pools=prize.pool(g, sales, carry_in),
                   prev_mask=mask_of(main[-1]), past_masks=D.masks(main))


def _gamma(pop: PopModel, k: int) -> np.ndarray:
    """等級 k の並びの効果 [切片=0, γ...]

    切片は log(口数+0.5) の尺度で推定したもので、口数の少ない等級では平均を低く見積もる（イェンセンの不等式）。
    期待値の計算には平均が要るので切片は使わない（人気モデルの平均は「全回の平均＝販売口数×確率」で較正済み）。
    """
    gm = pop.gamma.get(k)
    if gm is None:
        gm = pop.gamma[min(pop.fit_tiers)]
    return np.concatenate([[0.0], gm[1:]])


def _tier_value(g: Game, ctx: NextCtx, k: int, mu: np.ndarray) -> np.ndarray:
    """等級 k に当たったときの1口あたり当せん金の期待値"""
    if np.isfinite(ctx.prize.fixed[k]):
        return np.full(mu.shape, ctx.prize.fixed[k])
    cap = (g.cap_co if ctx.carry_in > 0 else g.cap) if k == 0 else None
    return expected_split(ctx.pools[k], mu, cap)


def _esp_rows(x: np.ndarray, deg: int) -> np.ndarray:
    return esp(x, deg)


def score_all(g: Game, ctx: NextCtx, chunk: int = 1_000_000) -> dict[str, np.ndarray]:
    """全組合せの期待値（近似）と人気（1等の同じ買い目の口数の予測）

    近似：等級 k に当たるときの他の当せん口数を「当選番号 = その組合せ」とみなして計算
    （精密な値は ev_exact で候補だけ計算する）
    """
    c, _ = all_combos(g)
    K = len(g.tiers)
    P = g.probs
    w = np.exp(ctx.logw)
    eA = esp(w[None], g.k)[0]
    lam = ctx.pop.lam
    ev = np.empty(len(c), dtype=np.float32)
    mu1 = np.empty(len(c), dtype=np.float32)
    gms = [_gamma(ctx.pop, k + 1) for k in range(K)]
    pmain = {t.main: sum(g.p_match(t.main, j) for j in range(g.b + 1)) for t in g.tiers}
    for s in range(0, len(c), chunk):
        cc = c[s:s + chunk]
        wc = w[cc.astype(int) - 1]
        ec = esp(wc, g.k)                      # e_j(組合せの重み)
        er = np.empty_like(ec)                 # e_j(組合せ以外の重み) = 多項式の割り算
        er[:, 0] = 1.0
        for j in range(1, g.k + 1):
            er[:, j] = eA[j] - (ec[:, 1:j + 1] * er[:, j - 1::-1][:, :j]).sum(axis=1)
        phi = np.hstack([np.ones((len(cc), 1)), pattern_matrix(g, cc)])
        tot = np.zeros(len(cc))
        for k, t in enumerate(g.tiers):
            Fm = ec[:, t.main] * er[:, g.k - t.main] / eA[g.k]
            F = Fm * (P[k] / pmain[t.main])
            mu = ctx.tickets * (lam * P[k] + (1 - lam) * F) * np.exp(phi @ gms[k])
            if k == 0:
                mu1[s:s + chunk] = mu
            tot += P[k] * _tier_value(g, ctx, k, mu)
        ev[s:s + chunk] = tot / g.price
    return {"ev": ev, "mu1": mu1}


def _sample_draws(g: Game, combos: np.ndarray, t, S: int, rng: np.random.Generator):
    """各組合せが等級 t に当たるような当選番号（本数字・ボーナス）を一様に S 通りずつ引く"""
    from math import comb
    Cn = len(combos)
    allnum = np.arange(1, g.n + 1)
    inc = np.zeros((Cn, g.n), bool)
    inc[np.arange(Cn)[:, None], combos.astype(int) - 1] = True
    others = np.stack([allnum[~r] for r in inc])                 # (Cn, n-k)
    pc = np.argsort(rng.random((Cn, S, g.k)), axis=2)
    po = np.argsort(rng.random((Cn, S, g.n - g.k)), axis=2)
    cs = np.take_along_axis(np.broadcast_to(combos[:, None, :], (Cn, S, g.k)), pc, axis=2)
    os_ = np.take_along_axis(np.broadcast_to(others[:, None, :], (Cn, S, g.n - g.k)), po, axis=2)
    m = t.main
    W = np.concatenate([cs[:, :, :m], os_[:, :, :g.k - m]], axis=2)
    # ボーナスの一致数 j を、等級の範囲内で厳密な条件付き確率で引く
    js = [j for j in range(t.bonus_min, t.bonus_max + 1) if g.p_match(m, j) > 0]
    pj = np.array([comb(g.k - m, j) * comb(g.n - 2 * g.k + m, g.b - j) for j in js], float)
    jv = rng.choice(js, size=(Cn, S), p=pj / pj.sum())
    B = np.zeros((Cn, S, g.b), dtype=W.dtype)
    for j in js:
        sel = jv == j
        if not sel.any():
            continue
        parts = [cs[:, :, m:m + j], os_[:, :, g.k - m:g.k - m + g.b - j]]
        B[sel] = np.concatenate(parts, axis=2)[sel]
    return np.sort(W, axis=2).reshape(-1, g.k), B.reshape(-1, g.b)


def ev_exact(g: Game, ctx: NextCtx, combos: np.ndarray, n_mc: int = 200, seed: int = 0) -> np.ndarray:
    """組合せごとの期待値（1口の価格に対する比）。1等は厳密、他の等級は当選番号をモンテカルロで引き直す

    返り値 (len(combos), K+1)：等級ごとの寄与と合計
    """
    rng = np.random.default_rng(seed)
    combos = np.asarray(combos)
    K = len(g.tiers)
    lam = ctx.pop.lam
    w = np.exp(ctx.logw)
    out = np.zeros((len(combos), K + 1))
    for k, t in enumerate(g.tiers):
        S = 1 if k == 0 else n_mc
        Wm, Bm = _sample_draws(g, combos, t, S, rng)
        Yi = D.indicator(g, Wm).astype(float)
        Bi = D.indicator(g, Bm).astype(float)
        F = tier_fractions(g, np.broadcast_to(w, Yi.shape), Yi, Bi)[:, k]
        phi = np.hstack([np.ones((len(Wm), 1)), pattern_matrix(g, Wm)])
        mu = ctx.tickets * (lam * g.probs[k] + (1 - lam) * F) * np.exp(phi @ _gamma(ctx.pop, k + 1))
        val = _tier_value(g, ctx, k, mu).reshape(len(combos), S).mean(axis=1)
        out[:, k] = g.probs[k] * val / g.price
    out[:, K] = out[:, :K].sum(axis=1)
    return out


# ───────── 「人気がありそうな並び」の除外（当たる確率は同じなので、除いても損はない） ─────────
def popular_pattern_mask(g: Game, combos: np.ndarray, masks: np.ndarray, ctx: NextCtx) -> np.ndarray:
    """True = 避ける組合せ（等差数列・3連番以上・同じ下1桁3個以上・同じ十の位4個以上・過去の当選番号と5個以上一致）"""
    f = features(g, combos)
    bad = (f["arith"] == 1) | (f["max_run"] >= 3) | (f["same_last"] >= 3) | (f["max_decade"] >= 4)
    # 過去の当選番号（とほぼ同じ組合せ）は、そのまま買う人がいる
    near = np.zeros(len(combos), bool)
    for pm in ctx.past_masks[-300:]:
        near |= np.bitwise_count(masks & pm) >= g.k - 1
    return bad | near


def _greedy(order: np.ndarray, masks: np.ndarray, n: int, max_overlap: int) -> list[int]:
    chosen: list[int] = []
    for i in order:
        mi = masks[i]
        if all(int(np.bitwise_count(mi & masks[j])) <= max_overlap for j in chosen):
            chosen.append(int(i))
            if len(chosen) >= n:
                break
    return chosen


def choose(g: Game, ctx: NextCtx, n_tickets: int = 10, max_overlap: int | None = None, pool: int = 400_000,
           shortlist: int = 4, n_mc: int = 200, seed: int = 0, scores: dict | None = None) -> pd.DataFrame:
    """期待値の高い順に、互いの重なり（同じ数字の個数）が max_overlap 以下になるよう選ぶ

    1. 全組合せの近似の期待値で上位 pool 通り → 人気の並びを除く
    2. 重なりの制約を守りながら、近似の上位から n_tickets × shortlist 口を候補に
    3. 候補を精密計算（当選番号のモンテカルロ）で並べ直し、もう一度制約つきで n_tickets 口
    """
    if max_overlap is None:
        max_overlap = 2 if g.k == 6 else 3
    c, m = all_combos(g)
    sc = scores or score_all(g, ctx)
    order = np.argsort(-sc["ev"])[:pool]
    order = order[~popular_pattern_mask(g, c[order], m[order], ctx)]
    cand = _greedy(order, m, n_tickets * shortlist, max_overlap)
    ex = ev_exact(g, ctx, c[cand], n_mc=n_mc, seed=seed)
    re = [cand[i] for i in np.argsort(-ex[:, -1])]
    exd = {ci: ex[i] for i, ci in enumerate(cand)}
    chosen = _greedy(np.array(re), m, n_tickets, max_overlap)
    K = len(g.tiers)
    rows = []
    for i in chosen:
        v = exd[i]
        rows.append({"numbers": " ".join(f"{x:02d}" for x in c[i]), "ev": v[-1],
                     **{f"ev{k + 1}": v[k] for k in range(K)}, "mu1": float(sc["mu1"][i]),
                     "pop_rank": float((sc["mu1"] < sc["mu1"][i]).mean())})
    return pd.DataFrame(rows)


def reference_ev(g: Game, ctx: NextCtx, n: int = 300, seed: int = 1, scores: dict | None = None) -> dict:
    """比較用：無作為な組合せ・最も人気の組合せ（上位1%）の期待値"""
    c, _ = all_combos(g)
    rng = np.random.default_rng(seed)
    sc = scores or score_all(g, ctx)
    rand = rng.choice(len(c), n, replace=False)
    hot = np.argsort(-sc["mu1"])[: len(c) // 100]
    hot = rng.choice(hot, min(n, len(hot)), replace=False)
    er = ev_exact(g, ctx, c[rand], n_mc=60, seed=seed)
    eh = ev_exact(g, ctx, c[hot], n_mc=60, seed=seed + 1)
    return {"random_mean": float(er[:, -1].mean()), "random_sd": float(er[:, -1].std()),
            "popular_mean": float(eh[:, -1].mean()),
            "approx_all_mean": float(sc["ev"].mean()), "approx_all_p99": float(np.quantile(sc["ev"], 0.99)),
            "approx_all_max": float(sc["ev"].max())}


# ───────── 過去の全回：人気の段階ごとの実際の払戻（反実仮想） ─────────
def counterfactual_prizes(g: Game, df: pd.DataFrame, prize: PrizeModel | None = None) -> np.ndarray:
    """自分が1口加わっていたときの、各回・各等級の1口あたり当せん金 (D, K)

    1等：その回に1等へ入った額（＋前回からのキャリーオーバー）を (当せん口数+1) で割り、その時期の上限で頭打ち
    2等以下：その回の賞金総額（当せんが無い回は前後の回の配分率×販売額）を (当せん口数+1) で割る
    """
    W, P = np.nan_to_num(D.winners(g, df)), np.nan_to_num(D.prizes(g, df))
    sales = df["sales"].astype(float).to_numpy()
    co, co_in = _co_in(df)
    caps = np.array([g.caps(d) for d in df["date"]], dtype=float)
    K = len(g.tiers)
    out = np.zeros((len(df), K))
    for k in range(K):
        pk = np.where(W[:, k] > 0, P[:, k], np.nan)
        if np.nanstd(pk[-200:]) / max(np.nanmean(pk[-200:]), 1) < 0.01:   # 固定額
            out[:, k] = np.nan_to_num(pd.Series(pk).ffill().bfill().to_numpy())
            continue
        if k == 0:
            pool = (W[:, 0] * P[:, 0] + co - co_in) + co_in
            cap = np.where(co_in > 0, caps[:, 1], caps[:, 0])
            out[:, k] = np.minimum(pool / (W[:, 0] + 1), cap)
        else:
            ratio = pd.Series(np.where(W[:, k] > 0, W[:, k] * P[:, k] / sales, np.nan))
            ratio = ratio.rolling(15, center=True, min_periods=1).median().ffill().bfill().to_numpy()
            pool = np.where(W[:, k] > 0, W[:, k] * P[:, k], ratio * sales)
            out[:, k] = pool / (W[:, k] + 1)
    return out


def pattern_all(g: Game) -> np.ndarray:
    """全組合せの並びの特徴（標準化済み・float32）を .cache に保存して使い回す"""
    f = D.CACHE / f"pattern_{g.key}.npy"
    if f.exists():
        return np.load(f, mmap_mode="r")
    c, _ = all_combos(g)
    out = np.empty((len(c), len(PATTERN)), dtype=np.float32)
    for s in range(0, len(c), 1_000_000):
        out[s:s + 1_000_000] = pattern_matrix(g, c[s:s + 1_000_000])
    D.CACHE.mkdir(parents=True, exist_ok=True)
    np.save(f, out)
    return out


def counterfactual_backtest(g: Game, df: pd.DataFrame, warm: int = 300, refit: int = 200, n_bins: int = 10,
                            n_thresh: int = 200_000, n_boot: int = 2000, seed: int = 0, log=print) -> dict:
    """人気の予測（その回より前のデータで学習）で全組合せを n_bins 段階に分け、
    過去の各回で各段階の組合せを1口ずつ全部買っていたら、等級ごとにいくら戻ったかを数える。

    全組合せ × 全回をビット演算で照合する（ロト6：約610万通り × 約2000回）。
    同じ回の組合せどうしは結果が連動するので、ぶれの大きさは「回」の数で決まる → 回を単位にブートストラップ。
    """
    df = df.dropna(subset=["sales"]).reset_index(drop=True)
    c, M = all_combos(g)
    PA = pattern_all(g)
    rng = np.random.default_rng(seed)
    samp = np.sort(rng.choice(len(c), n_thresh, replace=False))
    pm = prize_model(g, df)
    cf = counterfactual_prizes(g, df)
    main = D.main_numbers(g, df)
    bonus = D.bonus_numbers(g, df)
    Wm, Bm = D.masks(main), D.masks(bonus)
    Y = D.indicator(g, main).astype(float)
    Bi = D.indicator(g, bonus).astype(float)
    X = number_features(g, Y, Bi)
    K = len(g.tiers)
    min_main = min(t.main for t in g.tiers)
    table = np.zeros((g.k + 1, g.b + 1), dtype=np.int8)
    for mm in range(g.k + 1):
        for jj in range(g.b + 1):
            table[mm, jj] = g.tier_of(mm, jj)
    n_eval = len(df) - warm
    pay = np.zeros((n_eval, n_bins, K))
    wins = np.zeros((n_eval, n_bins, K))
    jack = np.full(n_eval, -1)
    draws = df["draw"].to_numpy()
    x0 = None
    for start in range(warm, len(df), refit):
        end = min(start + refit, len(df))
        pop = fit(g, df.iloc[:start], x0=x0)
        x0 = np.array(pop.info["x"])
        log(f"  {g.name} 人気モデル学習 〜第{int(draws[start - 1])}回 → 第{int(draws[start])}〜{int(draws[end - 1])}回を照合")
        g1 = _gamma(pop, 1)
        stat = np.asarray(PA @ g1[1:].astype(np.float32))
        c_s = c[samp].astype(np.intp) - 1
        for t in range(start, end):
            logw = pop.logw(X[t][None])[0]
            logZ = np.log(esp(np.exp(logw)[None], g.k)[0, g.k])

            def score(cidx_m1, st):
                s_ = logw[cidx_m1].sum(axis=1) - logZ
                return np.log(pop.lam / g.n_combos + (1 - pop.lam) * np.exp(s_)) + st
            th = np.quantile(score(c_s, stat[samp]), np.linspace(0, 1, n_bins + 1)[1:-1])
            mm = np.bitwise_count(M & Wm[t])
            cand = np.flatnonzero(mm >= min_main)
            jj = np.bitwise_count(M[cand] & Bm[t])
            tier = table[mm[cand], jj]
            keep = tier > 0
            idx, tk = cand[keep], tier[keep].astype(int) - 1
            b = np.searchsorted(th, score(c[idx].astype(np.intp) - 1, stat[idx]))
            r = t - warm
            flat = b * K + tk
            pay[r] = np.bincount(flat, weights=cf[t, tk], minlength=n_bins * K).reshape(n_bins, K)
            wins[r] = np.bincount(flat, minlength=n_bins * K).reshape(n_bins, K)
            j1 = b[tk == 0]
            jack[r] = int(j1[0]) if len(j1) else -1
    per_bin = len(c) / n_bins
    denom = per_bin * n_eval * g.price

    def summarize(P_, W_):
        ret = P_.sum(axis=0) / denom                               # 実際の回収率（当たった回数のぶれ込み）
        avg = P_.sum(axis=0) / np.maximum(W_.sum(axis=0), 1)        # 当たったときの平均当せん金
        ret_adj = (avg * g.probs[None, :]).sum(axis=1) / g.price    # 回数を確率どおりにした回収率
        return ret, avg, ret_adj

    ret, avg, ret_adj = summarize(pay, wins)
    boot_adj = np.zeros((n_boot, n_bins))
    for i in range(n_boot):
        ix = rng.integers(0, n_eval, n_eval)
        boot_adj[i] = summarize(pay[ix], wins[ix])[2]
    diff = boot_adj[:, 0] - boot_adj.mean(axis=1)
    return {"return_by_tier": ret, "total": ret.sum(axis=1), "avg_prize": avg, "return_adj": ret_adj,
            "return_adj_lo": np.quantile(boot_adj, 0.025, axis=0), "return_adj_hi": np.quantile(boot_adj, 0.975, axis=0),
            "diff_least_vs_mean": float(ret_adj[0] - ret_adj.mean()),
            "diff_lo": float(np.quantile(diff, 0.025)), "diff_hi": float(np.quantile(diff, 0.975)),
            "p_diff": float((diff <= 0).mean()),
            "wins": wins.sum(axis=0), "n_draws": n_eval, "n_bins": n_bins,
            "jackpot_bin_hist": np.bincount(jack[jack >= 0], minlength=n_bins),
            "first_draw": int(draws[warm]), "last_draw": int(draws[-1])}
