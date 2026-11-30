"""全組合せ（ロト6：6,096,454通り／ロト7：10,295,472通り）の列挙と高速計算

全組合せを (C, k) の uint8 配列と 64bit マスクで持ち、
「ある当選番号に対して全組合せの一致数」をビット演算（popcount）で一度に出す。
"""
from __future__ import annotations

from itertools import chain, combinations

import numpy as np

from .data import CACHE
from .games import Game

_MEM: dict[str, tuple[np.ndarray, np.ndarray]] = {}


def all_combos(g: Game) -> tuple[np.ndarray, np.ndarray]:
    """(組合せ配列 (C,k) uint8, ビットマスク (C,) uint64) を返す（.cache に保存）"""
    if g.key in _MEM:
        return _MEM[g.key]
    CACHE.mkdir(parents=True, exist_ok=True)
    f = CACHE / f"combos_{g.key}.npy"
    if f.exists():
        c = np.load(f)
    else:
        it = chain.from_iterable(combinations(range(1, g.n + 1), g.k))
        c = np.fromiter(it, dtype=np.uint8, count=g.n_combos * g.k).reshape(-1, g.k)
        np.save(f, c)
    m = np.zeros(len(c), dtype=np.uint64)
    for j in range(g.k):
        m |= np.left_shift(np.uint64(1), c[:, j].astype(np.uint64))
    _MEM[g.key] = (c, m)
    return c, m


def mask_of(nums) -> np.uint64:
    m = np.uint64(0)
    for x in nums:
        m |= np.uint64(1) << np.uint64(int(x))
    return m


def match_counts(all_masks: np.ndarray, target: np.uint64) -> np.ndarray:
    return np.bitwise_count(all_masks & target).astype(np.int8)


def combo_index(g: Game, nums) -> int:
    """昇順の組合せ → 辞書順の通し番号（0始まり）"""
    from math import comb
    nums = sorted(int(x) for x in nums)
    idx, prev = 0, 0
    for i, x in enumerate(nums):
        for v in range(prev + 1, x):
            idx += comb(g.n - v, g.k - i - 1)
        prev = x
    return idx


# ───────── 組合せの特徴（全組合せでも、当選番号でも同じ関数で計算） ─────────
def features(g: Game, c: np.ndarray) -> dict[str, np.ndarray]:
    """(C,k) 昇順の数字 → 各組合せの特徴（int16）"""
    c = c.astype(np.int16)
    d = np.diff(c, axis=1)
    out = {
        "sum": c.sum(axis=1),
        "odd": (c % 2 == 1).sum(axis=1),
        "low": (c <= g.n // 2).sum(axis=1),
        "le31": (c <= 31).sum(axis=1),
        "consec": (d == 1).sum(axis=1),
        "span": c[:, -1] - c[:, 0],
    }
    # 最長の連番
    run = np.ones(len(c), dtype=np.int16)
    cur = np.ones(len(c), dtype=np.int16)
    for j in range(d.shape[1]):
        cur = np.where(d[:, j] == 1, cur + 1, 1)
        run = np.maximum(run, cur)
    out["max_run"] = run
    # 同じ下1桁の最大個数
    last = c % 10
    cnt = (last[:, :, None] == np.arange(10, dtype=np.int16)).sum(axis=1)
    out["same_last"] = cnt.max(axis=1)
    # 十の位（0〜4）の種類数
    dec = c // 10
    dcnt = (dec[:, :, None] == np.arange(g.n // 10 + 1, dtype=np.int16)).sum(axis=1)
    out["decades"] = (dcnt > 0).sum(axis=1)
    out["max_decade"] = dcnt.max(axis=1)
    # 等差数列（差がすべて同じ）
    out["arith"] = (d == d[:, :1]).all(axis=1).astype(np.int16)
    # 7の倍数・5の倍数
    out["mult7"] = (c % 7 == 0).sum(axis=1)
    out["mult5"] = (c % 5 == 0).sum(axis=1)
    # 隣り合う差の最小値
    out["min_gap"] = d.min(axis=1)
    return out


def exact_distribution(g: Game, name: str) -> tuple[np.ndarray, np.ndarray]:
    """全組合せを数えた、特徴 name の厳密な分布（値, 確率）。全特徴をまとめて数えて保存する"""
    f = CACHE / f"dist_{g.key}.npz"
    if not f.exists():
        c, _ = all_combos(g)
        counts: dict[str, dict[int, int]] = {}
        for s in range(0, len(c), 1_000_000):
            for k, v in features(g, c[s:s + 1_000_000]).items():
                u, cnt = np.unique(v, return_counts=True)
                d = counts.setdefault(k, {})
                for a, b in zip(u.tolist(), cnt.tolist()):
                    d[a] = d.get(a, 0) + b
        arrs = {}
        for k, d in counts.items():
            v = np.array(sorted(d))
            arrs[f"{k}__v"] = v
            arrs[f"{k}__p"] = np.array([d[x] for x in v]) / g.n_combos
        CACHE.mkdir(parents=True, exist_ok=True)
        np.savez(f, **arrs)
    z = np.load(f)
    return z[f"{name}__v"], z[f"{name}__p"]
