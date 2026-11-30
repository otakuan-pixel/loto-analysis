"""ゲームの定義（ロト6・ロト7）と、厳密な当せん確率

どちらも「N個の数字から k 個（本数字）＋ b 個（ボーナス数字）を抽せん」し、
買う側は k 個を選ぶ。等級は「本数字の一致数 m」と「ボーナス数字の一致数 j」で決まる。
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from math import comb

import numpy as np


@dataclass(frozen=True)
class Tier:
    name: str          # "1等"
    main: int          # 本数字の一致数
    bonus_min: int     # ボーナス一致数の下限
    bonus_max: int     # ボーナス一致数の上限


@dataclass(frozen=True)
class Game:
    key: str
    name: str
    n: int             # 数字の範囲 1..n
    k: int             # 本数字の個数（＝1口で選ぶ個数）
    b: int             # ボーナス数字の個数
    price: int         # 1口の価格（円）
    tiers: tuple[Tier, ...]
    weekdays: tuple[int, ...]   # 抽せん曜日（月=0）
    first_date: date
    cap: int           # 1等の上限（通常時・現行）
    cap_co: int        # 1等の上限（キャリーオーバー時・現行）
    cap_history: tuple = ()   # ((適用開始日, 通常時, キャリーオーバー時), ...)

    def caps(self, d) -> tuple[int, int]:
        """その日の1等の上限（通常時, キャリーオーバー時）"""
        d = d if isinstance(d, date) else date.fromisoformat(str(d)[:10])
        cur = (self.cap, self.cap_co)
        for start, c, cc in self.cap_history:
            if d >= start:
                cur = (c, cc)
        return cur

    # ───────── 厳密確率 ─────────
    def p_match(self, m: int, j: int) -> float:
        """1口が「本数字 m 個・ボーナス j 個」一致する確率"""
        n, k, b = self.n, self.k, self.b
        if m < 0 or j < 0 or m > k or j > b or j > k - m:
            return 0.0
        num = comb(k, m) * comb(n - k, k - m) * comb(k - m, j) * comb(n - 2 * k + m, b - j)
        den = comb(n, k) * comb(n - k, b)
        return num / den

    def tier_prob(self, t: Tier) -> float:
        return sum(self.p_match(t.main, j) for j in range(t.bonus_min, t.bonus_max + 1))

    @property
    def probs(self) -> np.ndarray:
        return np.array([self.tier_prob(t) for t in self.tiers])

    @property
    def n_combos(self) -> int:
        return comb(self.n, self.k)

    def tier_of(self, m, j):
        """一致数（配列可）→ 等級番号（1始まり、0=はずれ）"""
        m = np.asarray(m)
        j = np.asarray(j)
        out = np.zeros(np.broadcast(m, j).shape, dtype=np.int8)
        for i, t in enumerate(self.tiers, start=1):
            hit = (m == t.main) & (j >= t.bonus_min) & (j <= t.bonus_max) & (out == 0)
            out[hit] = i
        return out

    # ───────── 日程 ─────────
    def next_draw_date(self, last: date) -> date:
        """直近の抽せん日の次の抽せん日（年末年始 12/31〜1/3 は休止）"""
        d = last + timedelta(days=1)
        while d.weekday() not in self.weekdays or (d.month, d.day) in {(12, 31), (1, 1), (1, 2), (1, 3)}:
            d += timedelta(days=1)
        return d


LOTO6 = Game(
    key="loto6", name="ロト6", n=43, k=6, b=1, price=200,
    tiers=(
        Tier("1等", 6, 0, 1),
        Tier("2等", 5, 1, 1),
        Tier("3等", 5, 0, 0),
        Tier("4等", 4, 0, 1),
        Tier("5等", 3, 0, 1),
    ),
    weekdays=(0, 3), first_date=date(2000, 10, 5),
    cap=200_000_000, cap_co=600_000_000,
    # データで確認：キャリーオーバー時の上限は 2017-02-06（第1146回）から 4億→6億
    cap_history=((date(2000, 10, 5), 200_000_000, 400_000_000), (date(2017, 2, 6), 200_000_000, 600_000_000)),
)

LOTO7 = Game(
    key="loto7", name="ロト7", n=37, k=7, b=2, price=300,
    tiers=(
        Tier("1等", 7, 0, 2),
        Tier("2等", 6, 1, 1),
        Tier("3等", 6, 0, 0),
        Tier("4等", 5, 0, 2),
        Tier("5等", 4, 0, 2),
        Tier("6等", 3, 1, 2),
    ),
    weekdays=(4,), first_date=date(2013, 4, 5),
    cap=600_000_000, cap_co=1_200_000_000,
    # データで確認：キャリーオーバー時の上限 8億 → 10億（2017年。第232回で10億）→ 12億（2025-02-07 第612回から）
    cap_history=((date(2013, 4, 5), 400_000_000, 800_000_000), (date(2017, 2, 10), 600_000_000, 1_000_000_000),
                 (date(2025, 2, 7), 600_000_000, 1_200_000_000)),
)

GAMES = {g.key: g for g in (LOTO6, LOTO7)}


def get(key: str) -> Game:
    if key not in GAMES:
        raise SystemExit(f"不明なゲーム: {key}（loto6 / loto7）")
    return GAMES[key]
