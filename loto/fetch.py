"""当選番号・当せん金の取得

取得先：loto6.thekyo.jp / loto7.thekyo.jp の全回CSV（Shift_JIS）
  開催回, 日付, 第1〜k数字, BONUS数字, 1〜K等口数, 1〜K等賞金, キャリーオーバー
販売実績額・セット球は含まれない（販売額は sales.py で当せん金から推定する）。
"""
from __future__ import annotations

import io

import numpy as np
import pandas as pd
import requests

from . import data as D
from .games import Game

URL = {"loto6": "https://loto6.thekyo.jp/data/loto6.csv", "loto7": "https://loto7.thekyo.jp/data/loto7.csv"}
UA = "loto-analysis/1.0"


def parse_thekyo(g: Game, raw: bytes) -> pd.DataFrame:
    for enc in ("cp932", "utf-8-sig"):
        try:
            text = raw.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    src = pd.read_csv(io.StringIO(text))
    src.columns = [c.strip() for c in src.columns]
    K = len(g.tiers)
    out = pd.DataFrame({"draw": src["開催回"].astype(int),
                        "date": pd.to_datetime(src["日付"].astype(str).str.strip(), format="%Y/%m/%d")})
    for i in range(1, g.k + 1):
        out[f"n{i}"] = src[f"第{i}数字"].astype(int)
    if g.b == 1:
        out["b1"] = src["BONUS数字"].astype(int)
    else:
        for i in range(1, g.b + 1):
            out[f"b{i}"] = src[f"BONUS数字{i}"].astype(int)
    out["set_ball"] = pd.NA
    out["sales"] = pd.NA
    for k in range(1, K + 1):
        out[f"w{k}"] = pd.to_numeric(src[f"{k}等口数"], errors="coerce")
        out[f"p{k}"] = pd.to_numeric(src[f"{k}等賞金"], errors="coerce")
    out["carryover"] = pd.to_numeric(src["キャリーオーバー"], errors="coerce")
    return D.normalize(g, out)


def consistency(g: Game, df: pd.DataFrame) -> list[str]:
    """当せん金とキャリーオーバーのつじつま（データの取り違え・欠けの検出）"""
    errs = D.validate(g, df)
    W, P = D.winners(g, df), D.prizes(g, df)
    bad = ((W > 0) & (P <= 0)) | ((W == 0) & (P > 0))
    if bad.any():
        rows = df.loc[bad.any(axis=1), "draw"].tolist()
        errs.append(f"当せん口数と当せん金が食い違う回: {len(rows)}回（例 {rows[:5]}）")
    co = df["carryover"].astype(float).fillna(0).to_numpy()
    co_in = np.concatenate([[0.0], co[:-1]])
    grew_without_jackpot = (co > co_in) & (W[:, 0] > 0) & (P[:, 0] < g.cap)
    if grew_without_jackpot.sum() > 5:
        errs.append(f"1等が出た（上限未満）のにキャリーオーバーが増えた回: {int(grew_without_jackpot.sum())}回")
    return errs


def update(g: Game, full: bool = False, timeout: int = 60) -> tuple[pd.DataFrame, str]:
    r = requests.get(URL[g.key], headers={"User-Agent": UA}, timeout=timeout)
    r.raise_for_status()
    new = parse_thekyo(g, r.content)
    errs = consistency(g, new)
    p = D.path(g)
    if p.exists() and not full:
        old = D.load(g, raw=True)
        cols = [f"n{i}" for i in range(1, g.k + 1)] + [f"w{k}" for k in range(1, len(g.tiers) + 1)]
        m = old.merge(new, on="draw", suffixes=("_o", "_n"))
        changed = m[(m[[f"{c}_o" for c in cols]].astype(float).to_numpy()
                     != m[[f"{c}_n" for c in cols]].astype(float).to_numpy()).any(axis=1)]
        # 取得先に無い列（販売額・セット球）は既存の値を残す
        extra = old.set_index("draw")[["set_ball", "sales"]]
        new = new.set_index("draw")
        for c in ["set_ball", "sales"]:
            new[c] = new[c].astype(object).where(new[c].notna(), extra[c].reindex(new.index).astype(object))
        keep = old[~old["draw"].isin(new.index)]
        new = pd.concat([keep, new.reset_index()], ignore_index=True)
        added = len(set(new["draw"]) - set(old["draw"]))
        msg = f"{added}回追加（全{len(new)}回、第{int(new['draw'].max())}回まで）"
        if len(changed):
            msg += f"／取得先で値が変わった回 {len(changed)}回: {changed['draw'].tolist()[:10]}"
    else:
        msg = f"全{len(new)}回を取得（第{int(new['draw'].min())}〜{int(new['draw'].max())}回）"
    if errs:
        msg += "／注意: " + "；".join(errs)
    D.save(g, new)
    return D.load(g), msg
