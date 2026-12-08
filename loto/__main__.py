"""ロト6・ロト7 分析システム

  python -m loto fetch    [--game all]          当選番号・当せん金を取得して data/<game>.csv を更新
  python -m loto audit    [--game all] [--sims 10000]   傾向の検定 → reports/<game>/audit.md
  python -m loto bench    [--game all]          予想モデルのウォークフォワード検証 → reports/<game>/backtest.md
  python -m loto pop      [--game all]          人気モデルの学習と標本外検証 → reports/<game>/popularity.md
  python -m loto cf       [--game all]          人気の段階ごとの過去の実際の払戻（全組合せ×全回） → reports/<game>/counterfactual.md
  python -m loto predict  [--game all] [--tickets 10]   次の回の買い目 → reports/<game>/next.md・picks.csv
  python -m loto settle   [--game all]          買い目の答え合わせ → reports/<game>/ledger.md
  python -m loto research [--game all]          audit・bench・pop・cf をまとめて
  python -m loto demo                            合成データで全処理を動かす（ネット不要）
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import data as D
from .games import GAMES, Game

REPORTS = D.ROOT / "reports"
MODEL_DIR = D.DATA / "model"


def _games(arg: str) -> list[Game]:
    return list(GAMES.values()) if arg == "all" else [GAMES[arg]]


def _rdir(g: Game, root: Path | None = None) -> Path:
    p = (root or REPORTS) / g.key
    p.mkdir(parents=True, exist_ok=True)
    return p


def _save_json(p: Path, obj) -> None:
    def conv(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        raise TypeError(type(o))
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=1, default=conv))


def cmd_fetch(g: Game, a) -> None:
    from .fetch import update
    df, msg = update(g, full=a.full)
    print(f"{g.name}: {msg}")


def cmd_audit(g: Game, a, df=None, root=None):
    from . import audit as A
    from .report import audit_md
    df = df if df is not None else D.load(g)
    t0 = time.time()
    tests = A.randomness_tests(g, df, n_sims=a.sims)
    power = A.power_analysis(g, len(df), n_rep=a.power_reps)
    dists = {n: A.distribution_table(g, df, n) for n in ["sum", "odd", "consec", "low"]}
    md = audit_md(g, df, tests, power, A.number_table(g, df), A.pair_table(g, df), dists, A.carry_table(g, df),
                  A.set_ball_table(df), a.sims)
    rd = _rdir(g, root)
    (rd / "audit.md").write_text(md)
    tests.to_csv(rd / "audit_tests.csv", index=False)
    print(f"{g.name}: 傾向の検定 {len(tests)}種類（{time.time() - t0:.0f}秒）→ {rd / 'audit.md'}")
    return tests


def cmd_bench(g: Game, a, df=None, root=None):
    from .backtest import run
    from .report import bench_md
    df = df if df is not None else D.load(g)
    t0 = time.time()
    warm = min(100, len(df) // 4)
    res, base, sel = run(g, df, warm=warm)
    rd = _rdir(g, root)
    (rd / "backtest.md").write_text(bench_md(g, df, res, base, sel, warm))
    res.to_csv(rd / "backtest.csv", index=False)
    print(f"{g.name}: 予想モデル {len(res)}種類の検証（{time.time() - t0:.0f}秒）→ {rd / 'backtest.md'}")
    return res


def cmd_pop(g: Game, a, df=None, root=None):
    from . import popularity as P
    from .report import pop_md
    df = df if df is not None else D.load(g)
    dfs = df.dropna(subset=["sales"]).reset_index(drop=True)
    t0 = time.time()
    m = P.fit(g, dfs)
    val = P.validate(g, dfs)
    _save_json((root or D.DATA) / "model" / f"{g.key}_popularity.json", m.to_json())
    rd = _rdir(g, root)
    (rd / "popularity.md").write_text(pop_md(g, dfs, m, val))
    _save_json(rd / "popularity_validation.json", val)
    print(f"{g.name}: 人気モデル（λ={m.lam:.3f}、{time.time() - t0:.0f}秒）→ {rd / 'popularity.md'}")
    return m, val


def cmd_cf(g: Game, a, df=None, root=None):
    from .ev import counterfactual_backtest
    from .report import cf_md
    df = df if df is not None else D.load(g)
    t0 = time.time()
    n = df["sales"].notna().sum()
    cf = counterfactual_backtest(g, df, warm=min(300, n // 3), refit=a.refit)
    rd = _rdir(g, root)
    (rd / "counterfactual.md").write_text(cf_md(g, cf))
    _save_json(rd / "counterfactual.json", cf)
    print(f"{g.name}: 反実仮想（{cf['n_draws']}回、{time.time() - t0:.0f}秒）→ {rd / 'counterfactual.md'}")
    return cf


def _load_json(p: Path):
    return json.loads(p.read_text()) if p.exists() else None


SALES_CLOSE = "18:30"  # 抽せん日の販売締切（日本時間）


def sales_closed(draw_date: str, now: pd.Timestamp | None = None) -> bool:
    """その回の販売締切（抽せん日 18:30 JST）を過ぎたか"""
    now = now if now is not None else pd.Timestamp.now(tz="Asia/Tokyo")
    return now >= pd.Timestamp(f"{draw_date} {SALES_CLOSE}", tz="Asia/Tokyo")


def merge_picks(old: pd.DataFrame, new: pd.DataFrame, draw: int) -> pd.DataFrame:
    """picks.csv の draw 回の行を new で置き換える。買い目が同じなら元の行（作成時刻）を残す"""
    if len(old) and (old["draw"] == draw).any():
        key = lambda t: sorted(zip(t["kind"], t["no"].astype(int), t["numbers"].astype(str)))
        if key(old[old["draw"] == draw]) == key(new):
            return old
        old = old[old["draw"] != draw]
    return pd.concat([old, new], ignore_index=True)


def cmd_predict(g: Game, a, df=None, root=None, check_close: bool = True):
    from . import ev
    from .popularity import PopModel, fit
    from .predict import make
    from .report import next_md
    df = df if df is not None else D.load(g)
    rd = _rdir(g, root)
    nxt_draw = int(df["draw"].iloc[-1]) + 1
    nxt_date = g.next_draw_date(pd.to_datetime(df["date"].iloc[-1]).date()).isoformat()
    if check_close and sales_closed(nxt_date):
        # 抽せんが済んだのに結果をまだ取れていない回。締切後に買い目を作る（作り直す）と答え合わせが公正でなくなる
        print(f"{g.name}: 第{nxt_draw}回（{nxt_date}）は販売締切 {SALES_CLOSE} を過ぎている → 買い目は作らない（結果の取得待ち）")
        return None
    t0 = time.time()
    dfs = df.dropna(subset=["sales"])
    pop = fit(g, dfs.reset_index(drop=True)) if len(dfs) else None
    ctx = ev.next_context(g, df, pop=pop, carry_in=a.carryover, sales=a.sales)
    pred = make(g, df, ctx, n_ev=a.tickets, n_trend=a.trend)
    tests = pd.read_csv(rd / "audit_tests.csv") if (rd / "audit_tests.csv").exists() else None
    bench = pd.read_csv(rd / "backtest.csv") if (rd / "backtest.csv").exists() else None
    cfj = _load_json(rd / "counterfactual.json")
    if cfj:
        cfj = {k: np.array(v) if isinstance(v, list) else v for k, v in cfj.items()}
    md = next_md(g, df, ctx, pred, tests, bench, cfj)
    (rd / "next.md").write_text(md)
    rows = []
    for kind, t in [("ev", pred["ev"]), ("trend", pred["trend"])]:
        for i, r in t.reset_index(drop=True).iterrows():
            rows.append({"draw": ctx.draw, "date": ctx.date, "kind": kind, "no": i + 1, "numbers": r["numbers"],
                         "ev": round(float(r["ev"]), 5), "made_at": pd.Timestamp.now(tz="Asia/Tokyo").strftime("%Y-%m-%d %H:%M")})
    picks = rd / "picks.csv"
    old = pd.read_csv(picks) if picks.exists() else pd.DataFrame()
    merge_picks(old, pd.DataFrame(rows), ctx.draw).to_csv(picks, index=False)
    print(f"{g.name}: 第{ctx.draw}回（{ctx.date}）の買い目 {len(rows)}口（{time.time() - t0:.0f}秒）→ {rd / 'next.md'}")
    print(md.split("## 推奨")[0])
    return pred


def cmd_settle(g: Game, a, df=None, root=None):
    from .settle import settle
    df = df if df is not None else D.load(g)
    rd = _rdir(g, root)
    md = settle(g, df, rd / "picks.csv")
    if md:
        (rd / "ledger.md").write_text(md)
        print(f"{g.name}: 答え合わせ → {rd / 'ledger.md'}")
    else:
        print(f"{g.name}: 答え合わせする買い目なし")


def cmd_research(g: Game, a, df=None, root=None):
    df = df if df is not None else D.load(g)
    cmd_audit(g, a, df, root)
    cmd_bench(g, a, df, root)
    if df["sales"].notna().sum() > 100:
        cmd_pop(g, a, df, root)
        cmd_cf(g, a, df, root)


def cmd_demo(_g, a):
    """合成データ（無作為な抽せん＋既知の人気）で全処理を動かす"""
    from .synth import simulate_history
    root = Path(a.out)
    for g in _games(a.game):
        df = simulate_history(g, 900 if g.key == "loto6" else 500, seed=1)
        print(f"== {g.name}（合成データ {len(df)}回）")
        cmd_research(g, a, df, root)
        cmd_predict(g, a, df, root, check_close=False)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="python -m loto", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["fetch", "audit", "bench", "pop", "cf", "predict", "settle", "research", "demo"])
    ap.add_argument("--game", default="all", choices=["all", *GAMES])
    ap.add_argument("--sims", type=int, default=10000, help="検定の模擬抽せんの回数")
    ap.add_argument("--power-reps", type=int, default=400)
    ap.add_argument("--refit", type=int, default=200, help="反実仮想で人気モデルを学習し直す間隔（回）")
    ap.add_argument("--tickets", type=int, default=10, help="期待値重視の買い目の口数")
    ap.add_argument("--trend", type=int, default=5, help="傾向重視の買い目の口数")
    ap.add_argument("--carryover", type=float, default=None, help="次回のキャリーオーバー（円）を手で指定")
    ap.add_argument("--sales", type=float, default=None, help="次回の販売額（円）を手で指定")
    ap.add_argument("--full", action="store_true", help="fetch：全回を取り直す")
    ap.add_argument("--out", default=str(D.ROOT / ".cache" / "demo"), help="demo の出力先")
    a = ap.parse_args(argv)
    if a.cmd == "demo":
        a.sims = min(a.sims, 1000)
        a.power_reps = min(a.power_reps, 100)
        return cmd_demo(None, a)
    fn = globals()[f"cmd_{a.cmd}"]
    for g in _games(a.game):
        fn(g, a)


if __name__ == "__main__":
    main(sys.argv[1:])
