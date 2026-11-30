"""当選番号データ（data/<game>.csv）の読み書きと、分析用の配列

列（ロト6の例。ロト7は n7・b2・w6・p6 が増える）
  draw        回号
  date        抽せん日（YYYY-MM-DD）
  n1..n6      本数字（昇順）
  b1          ボーナス数字
  set_ball    セット球（A〜J、不明は空）
  sales       販売実績額（円、不明は空）
  w1..w5      等級ごとの当せん口数
  p1..p5      等級ごとの1口あたり当せん金（円、該当なしは0）
  carryover   次回へのキャリーオーバー（円）
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .games import Game

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
CACHE = ROOT / ".cache"


def columns(g: Game) -> list[str]:
    t = len(g.tiers)
    return (["draw", "date"] + [f"n{i}" for i in range(1, g.k + 1)] + [f"b{i}" for i in range(1, g.b + 1)]
            + ["set_ball", "sales"] + [f"w{i}" for i in range(1, t + 1)] + [f"p{i}" for i in range(1, t + 1)]
            + ["carryover"])


def path(g: Game) -> Path:
    return DATA / f"{g.key}.csv"


def normalize(g: Game, df: pd.DataFrame) -> pd.DataFrame:
    """列をそろえ、型を整え、本数字を昇順にし、回号順に並べる"""
    df = df.copy()
    for c in columns(g):
        if c not in df.columns:
            df[c] = pd.NA
    df = df[columns(g)]
    df["draw"] = df["draw"].astype(int)
    df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
    nums = df[[f"n{i}" for i in range(1, g.k + 1)]].astype(int).to_numpy().copy()
    nums.sort(axis=1)
    for i in range(g.k):
        df[f"n{i + 1}"] = nums[:, i]
    for c in [f"b{i}" for i in range(1, g.b + 1)]:
        df[c] = df[c].astype(int)
    if g.b > 1:  # ボーナスも昇順に
        bs = df[[f"b{i}" for i in range(1, g.b + 1)]].to_numpy().copy()
        bs.sort(axis=1)
        for i in range(g.b):
            df[f"b{i + 1}"] = bs[:, i]
    df["set_ball"] = df["set_ball"].astype("string").str.strip().replace({"": pd.NA, "nan": pd.NA, "<NA>": pd.NA})
    for c in ["sales", "carryover"] + [f"w{i}" for i in range(1, len(g.tiers) + 1)] + [f"p{i}" for i in range(1, len(g.tiers) + 1)]:
        df[c] = pd.to_numeric(df[c], errors="coerce").astype("Int64")
    df = df.drop_duplicates("draw", keep="last").sort_values("draw").reset_index(drop=True)
    return df


def validate(g: Game, df: pd.DataFrame) -> list[str]:
    """データの矛盾を列挙する（空なら問題なし）"""
    errs = []
    main = main_numbers(g, df)
    bonus = bonus_numbers(g, df)
    allnum = np.concatenate([main, bonus], axis=1)
    if ((allnum < 1) | (allnum > g.n)).any():
        errs.append("範囲外の数字がある")
    srt = np.sort(allnum, axis=1)
    dup = (np.diff(srt, axis=1) == 0).any(axis=1)
    if dup.any():
        errs.append(f"同じ数字が重複している回: {df.loc[dup, 'draw'].tolist()[:10]}")
    d = df["draw"].to_numpy()
    if len(d) and not (np.diff(d) > 0).all():
        errs.append("回号が昇順でない")
    gaps = np.setdiff1d(np.arange(d.min(), d.max() + 1), d) if len(d) else []
    if len(gaps):
        errs.append(f"欠けている回: {len(gaps)}回（例 {list(gaps[:10])}）")
    dt = pd.to_datetime(df["date"])
    if len(dt) > 1 and not (dt.diff().dropna().dt.days > 0).all():
        errs.append("日付が回号順に増えていない")
    return errs


def load(g: Game, p: Path | None = None, raw: bool = False) -> pd.DataFrame:
    """raw=False なら、販売額の推定とキャリーオーバーの修正（sales.enrich）を加える"""
    p = p or path(g)
    if not p.exists():
        raise SystemExit(f"{p} がありません。先に `python -m loto fetch --game {g.key}` を実行してください")
    df = normalize(g, pd.read_csv(p, dtype={"set_ball": "string"}))
    if raw:
        return df
    from .sales import enrich
    return enrich(g, df)


def save(g: Game, df: pd.DataFrame, p: Path | None = None) -> Path:
    p = p or path(g)
    p.parent.mkdir(parents=True, exist_ok=True)
    normalize(g, df).to_csv(p, index=False)
    return p


# ───────── 配列 ─────────
def main_numbers(g: Game, df: pd.DataFrame) -> np.ndarray:
    return df[[f"n{i}" for i in range(1, g.k + 1)]].to_numpy(dtype=np.int16)


def bonus_numbers(g: Game, df: pd.DataFrame) -> np.ndarray:
    return df[[f"b{i}" for i in range(1, g.b + 1)]].to_numpy(dtype=np.int16)


def indicator(g: Game, nums: np.ndarray) -> np.ndarray:
    """(D, k) の数字 → (D, n) の0/1行列（列 i が数字 i+1）"""
    y = np.zeros((len(nums), g.n), dtype=np.int8)
    rows = np.repeat(np.arange(len(nums)), nums.shape[1])
    y[rows, nums.ravel() - 1] = 1
    return y


def masks(nums: np.ndarray) -> np.ndarray:
    """(D, k) の数字 → 64bit のビットマスク（ビット i が数字 i）"""
    m = np.zeros(len(nums), dtype=np.uint64)
    for c in range(nums.shape[1]):
        m |= np.left_shift(np.uint64(1), nums[:, c].astype(np.uint64))
    return m


def winners(g: Game, df: pd.DataFrame) -> np.ndarray:
    return df[[f"w{i}" for i in range(1, len(g.tiers) + 1)]].astype("float64").to_numpy()


def prizes(g: Game, df: pd.DataFrame) -> np.ndarray:
    return df[[f"p{i}" for i in range(1, len(g.tiers) + 1)]].astype("float64").to_numpy()


def tickets_sold(g: Game, df: pd.DataFrame) -> np.ndarray:
    return df["sales"].astype("float64").to_numpy() / g.price
