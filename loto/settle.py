"""買い目の答え合わせ（reports/<game>/picks.csv → ledger.md）"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import data as D
from .games import Game
from .report import pct, table, yen


def settle(g: Game, df: pd.DataFrame, picks_path: Path) -> str | None:
    if not picks_path.exists():
        return None
    picks = pd.read_csv(picks_path)
    res = df.set_index("draw")
    rows = []
    for _, p in picks.iterrows():
        d = int(p["draw"])
        if d not in res.index:
            continue
        r = res.loc[d]
        main = {int(r[f"n{i}"]) for i in range(1, g.k + 1)}
        bonus = {int(r[f"b{i}"]) for i in range(1, g.b + 1)}
        mine = {int(x) for x in str(p["numbers"]).split()}
        m, j = len(mine & main), len(mine & bonus)
        tier = int(g.tier_of(m, j))
        prize = float(r[f"p{tier}"]) if tier and pd.notna(r[f"p{tier}"]) else 0.0
        rows.append({"draw": d, "date": r["date"], "kind": p["kind"], "numbers": p["numbers"], "match": m, "bonus": j,
                     "tier": g.tiers[tier - 1].name if tier else "", "prize": prize, "ev": p.get("ev", np.nan)})
    if not rows:
        return None
    t = pd.DataFrame(rows)
    L = [f"# {g.name}：買い目の答え合わせ", ""]
    for kind, lab in [("ev", "期待値重視（推奨）"), ("trend", "傾向重視（参考）")]:
        s = t[t["kind"] == kind]
        if s.empty:
            continue
        cost = len(s) * g.price
        L.append(f"## {lab}：{s['draw'].nunique()}回・{len(s)}口　購入 {yen(cost)} → 払戻 {yen(s['prize'].sum())}"
                 f"（回収率 {pct(s['prize'].sum() / cost)}、事前の期待値 {pct(s['ev'].mean())}）")
        L.append("")
        L.append(f"一致数の平均 {s['match'].mean():.3f}（無作為なら {g.k * g.k / g.n:.3f}）　"
                 + "　".join(f"{tr.name} {int((s['tier'] == tr.name).sum())}口" for tr in g.tiers))
        L.append("")
    recent = t.sort_values(["draw", "kind"], ascending=[False, True]).head(60)
    L += ["## 直近の結果", "", table(pd.DataFrame({
        "回": recent["draw"], "日付": recent["date"], "種類": recent["kind"].map({"ev": "期待値", "trend": "傾向"}),
        "買い目": recent["numbers"], "一致": recent["match"].astype(str) + (("+B" + recent["bonus"].astype(str)) if g.b else ""),
        "等級": recent["tier"].replace("", "—"), "当せん金": recent["prize"].map(lambda v: yen(v) if v else "—")})), ""]
    return "\n".join(L)
