"""Markdown のレポート"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .games import Game
from .models import LABELS
from .popularity import NUMFEAT, PATTERN

NUMFEAT_JA = {"prev": "前回の本数字", "prev_bonus": "前回のボーナス数字", "prev2": "前々回の本数字", "hot10": "直近10回の出現数"}
PATTERN_JA = {"consec": "連番の組数", "max_run": "最長の連番", "same_last": "同じ下1桁の個数", "max_decade": "同じ十の位の個数",
              "decades": "十の位の種類", "span": "最大−最小", "min_gap": "隣の数字との最小の差"}


def yen(x: float) -> str:
    if x is None or not np.isfinite(x):
        return "—"
    if abs(x) >= 1e8:
        return f"{x / 1e8:,.2f}億円"
    if abs(x) >= 1e4:
        return f"{x / 1e4:,.1f}万円"
    return f"{x:,.0f}円"


def pct(x: float, d: int = 1) -> str:
    return "—" if x is None or not np.isfinite(x) else f"{100 * x:.{d}f}%"


def pval(p: float) -> str:
    if p is None or not np.isfinite(p):
        return "—"
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" if i == 0 else "--:" for i in range(len(cols))) + "|"]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(out)


def nums(s) -> str:
    return " ".join(f"{int(x):02d}" for x in s)


# ───────── 傾向の検定 ─────────
def audit_md(g: Game, df: pd.DataFrame, tests: pd.DataFrame, power: pd.DataFrame, numtab: pd.DataFrame,
             pairs: pd.DataFrame, dists: dict[str, pd.DataFrame], carry: pd.DataFrame, setball: pd.DataFrame,
             n_sims: int) -> str:
    L = [f"# {g.name}：傾向の検定（第1回〜第{int(df['draw'].iloc[-1])}回・{len(df):,}回分）", ""]
    L.append(f"すべて「無作為な抽せんを同じ回数だけ {n_sims:,} 通り作り直した結果」と比べた p 値。"
             f"全組合せ {g.n_combos:,} 通りを数え上げた厳密な分布と比べる。{len(tests)}個の検定を同時に行うので Holm 法で補正する。")
    L.append("")
    t = tests.copy()
    sig = (t["p_holm"] < 0.05).sum()
    L.append(f"**結論：補正後に有意（5%）な偏りは {sig} 個。**" + (" 抽せんは無作為と区別できない。" if sig == 0 else " 下の表を参照。"))
    L.append("")
    rows = pd.DataFrame({
        "検定": t["name"],
        "観測": t["observed"].map(lambda v: f"{v:.3f}" if abs(v) < 10 else f"{v:,.1f}"),
        "無作為なら（5〜95%）": [f"{a:.3f}〜{b:.3f}" if abs(b) < 10 else f"{a:,.1f}〜{b:,.1f}" for a, b in zip(t["null_p05"], t["null_p95"])],
        "p値": t["p"].map(pval), "補正後": t["p_holm"].map(pval),
        "判定": ["偏りあり" if p < 0.05 else "偶然の範囲" for p in t["p_holm"]],
    })
    L += [table(rows), ""]
    if not power.empty:
        L += ["## 検出力：もし偏りがあったら見つけられるか", "",
              f"数字1つだけが (1+δ) 倍出やすい抽せん機を {len(df):,} 回まわしたとき、検定（5%）で偏りが見つかる割合。", ""]
        pw = pd.DataFrame({
            "δ（出やすさ）": power["delta"].map(lambda v: f"+{v * 100:.0f}%"),
            "その数字の出現率": power["appear_rate"].map(lambda v: pct(v, 2)),
            "全体の検定で見つかる": power["power_any"].map(pct),
            "その数字を名指しした検定": power["power_known"].map(pct),
        })
        L += [table(pw), "", f"（無作為なら出現率は {pct(g.k / g.n, 2)}）", ""]
    L += ["## 数字ごとの出現（参考：多い・少ないは偶然の範囲かを z で示す）", ""]
    nt = numtab.copy()
    nt["z"] = nt["z"].round(2)
    show = pd.DataFrame({
        "数字": nt["num"].map(lambda x: f"{x:02d}"), "出現": nt["count"], "期待値": nt["expected"].round(1), "z": nt["z"],
        "直近10回": nt["last10"], "直近50回": nt["last50"], "直近100回": nt["last100"], "ボーナス": nt["bonus"],
        "最後に出てから": nt["since"].astype(str) + "回", "最長の空白": nt["max_gap"].astype(str) + "回",
    })
    L += [table(show), ""]
    zmax = nt.loc[nt["z"].abs().idxmax()]
    L.append(f"z の絶対値の最大は {int(zmax['num']):02d} の {zmax['z']:+.2f}。{g.n}個の数字があれば、無作為でも最大の |z| は 2.5〜3 程度になる。")
    L.append("")
    L += ["## よく一緒に出た組（上位15）", "", f"無作為なら各組の期待値は {pairs['expected'].iloc[0]:.1f} 回。組は {g.n * (g.n - 1) // 2} 通りあるので、上位は期待値より多くて当然。", ""]
    L += [table(pd.DataFrame({"組": [f"{a:02d}-{b:02d}" for a, b in zip(pairs["a"], pairs["b"])],
                              "回数": pairs["count"], "期待値": pairs["expected"].round(1)})), ""]
    L += ["## 並びの分布：観測 と 全組合せの厳密値", ""]
    for name, d in dists.items():
        lab = {"sum": "合計値（10刻み）", "odd": "奇数の個数", "consec": "連番の組数", "low": f"{g.n // 2}以下の個数"}.get(name, name)
        if name == "sum":
            d = d.assign(bin=(d["value"] // 10) * 10).groupby("bin", as_index=False)[["exact", "observed"]].sum()
            d = d[(d["exact"] > 0.002) | (d["observed"] > 0)].rename(columns={"bin": "value"})
            d["value"] = d["value"].map(lambda v: f"{v}〜{v + 9}")
        L += [f"### {lab}", "", table(pd.DataFrame({"値": d["value"], "観測": d["observed"].map(pct),
                                                      "厳密な確率": d["exact"].map(pct)})), ""]
    L += ["### 前回と同じ数字の個数（引っ張り）", "",
          table(pd.DataFrame({"個数": carry["value"], "観測": carry["observed"].map(pct), "厳密な確率": carry["exact"].map(pct)})), ""]
    if not setball.empty:
        L += ["## セット球", "", table(pd.DataFrame({"セット球": setball["set"], "使用回数": setball["count"],
                                                      "最後に使った回": setball["last_draw"]})), ""]
    return "\n".join(L)


# ───────── 予想モデルの検証 ─────────
def bench_md(g: Game, df: pd.DataFrame, res: pd.DataFrame, base: dict, sel: dict, warm: int) -> str:
    n = int(res["n"].iloc[0])
    first_draw = int(df["draw"].iloc[warm])
    L = [f"# {g.name}：予想モデルのウォークフォワード検証（第{first_draw}回〜第{int(df['draw'].iloc[-1])}回・{n:,}回）", ""]
    L.append("各回の予想にはその回より前のデータだけを使う。指標は2つ：")
    L.append(f"- **対数尤度の差**（1回あたり）：0より大きければ、無作為（全数字 {g.k}/{g.n}）より当選番号に高い確率を付けられている")
    L.append(f"- **予想上位{g.k}個の一致数**：無作為なら平均 {g.k * g.k / g.n:.3f} 個")
    L.append("")
    r = res.sort_values("dll", ascending=False)
    rows = pd.DataFrame({
        "モデル": r["label"],
        "対数尤度の差": r["dll"].map(lambda v: f"{v:+.4f}"),
        "p値（補正後）": [pval(a) if m != "uniform" else "—" for a, m in zip(r["p_ll_holm"], r["model"])],
        "前半→後半": [f"{a:+.4f} → {b:+.4f}" for a, b in zip(r["dll_first"], r["dll_second"])],
        "一致数": r["hits"].map(lambda v: f"{v:.3f}"),
        "z": r["hits_z"].map(lambda v: f"{v:+.2f}"),
        "一致数p（補正後）": [pval(a) if m != "uniform" else "—" for a, m in zip(r["p_hits_holm"], r["model"])],
        "回収率": r["return"].map(pct),
        **{t.name: r[f"t{i + 1}"] for i, t in enumerate(g.tiers) if i >= 2},
    })
    L += [table(rows), ""]
    L.append(f"比較：無作為な買い目 {base['n_tickets']:,} 通りで同じ期間を1口ずつ買い続けた場合、一致数 {base['hits_mean']:.3f}"
             f"（90%の範囲 {base['hits_p05']:.3f}〜{base['hits_p95']:.3f}）、回収率の90%の範囲 {pct(base['return_p05'])}〜{pct(base['return_p95'])}"
             f"（各回の当せん金から計算した期待値 {pct(base['return_exact'])}）。回収率は1等・2等が1口出るだけで大きく変わるので、"
             "モデルの比較には使えない（上の表の回収率も同じ）。")
    L.append("")
    L.append(f"**前半で一番良かったモデル → 後半で確認**：{sel['label']}（前半 {sel['dll_first']:+.4f} → 後半 {sel['dll_second']:+.4f}、"
             f"後半の p = {pval(sel['p_second'])}、後半の一致数 {sel['hits_second']:.3f}）")
    L.append("")
    sig = res[(res["model"] != "uniform") & ((res["p_ll_holm"] < 0.05) | (res["p_hits_holm"] < 0.05))]
    if sig.empty:
        tried = "「よく出る数字」「出ていない数字」「引っ張り」「スライド」" + ("「セット球」" if "setball" in set(res["model"]) else "") + "「機械学習」"
        L.append(f"**結論：どのモデルも、補正後に無作為を有意に上回らない。** {tried}のどれを使っても、当たる確率は上がらない。")
    else:
        L.append("**補正後に有意なモデル：** " + "、".join(sig["label"]) + "（後半でも有意かを必ず確認すること）")
    L.append("")
    return "\n".join(L)


# ───────── 人気モデル ─────────
def pop_md(g: Game, df: pd.DataFrame, m, val: dict) -> str:
    L = [f"# {g.name}：買う人の偏り（人気）のモデル", ""]
    L.append(f"第{int(df['draw'].iloc[0])}回〜第{m.last_draw}回のうち販売実績のある {m.n_draws:,} 回の、等級ごとの当せん口数から推定。")
    L.append("")
    L.append(f"- 無作為に選ぶ人（クイックピック等）の割合 λ = **{pct(m.lam)}**")
    L.append("")
    th = pd.DataFrame({"num": np.arange(1, g.n + 1), "theta": m.theta})
    th["mult"] = np.exp(th["theta"])
    srt = th.sort_values("theta", ascending=False)
    L.append("### 数字ごとの人気（全体平均を1とした、選ばれやすさの倍率）")
    L.append("")
    L.append("人気：" + "、".join(f"{int(r.num):02d}（{r.mult:.2f}倍）" for r in srt.head(10).itertuples()))
    L.append("")
    L.append("不人気：" + "、".join(f"{int(r.num):02d}（{r.mult:.2f}倍）" for r in srt.tail(10).iloc[::-1].itertuples()))
    L.append("")
    lo = th[th["num"] <= 31]["mult"].mean()
    hi = th[th["num"] > 31]["mult"].mean()
    L.append(f"1〜31（誕生日に使える数字）の平均 {lo:.2f}倍、32以上の平均 {hi:.2f}倍。")
    L.append("")
    L.append("### その回の状況による人気の変化（数字の選ばれやすさに掛かる倍率）")
    L.append("")
    L.append(table(pd.DataFrame({"特徴": [NUMFEAT_JA[f] for f in NUMFEAT],
                                 "倍率": [f"{np.exp(b):.3f}" for b in m.beta]})))
    L.append("")
    top = min(m.fit_tiers)
    L.append(f"### 並びの効果（{g.tiers[top - 1].name}の当せん口数に対する、1標準偏差あたりの倍率）")
    L.append("")
    L.append(table(pd.DataFrame({"特徴": [PATTERN_JA[p] for p in PATTERN],
                                 "倍率": [f"{np.exp(v):.3f}" for v in m.gamma[top][1:]]})))
    L.append("")
    L.append("### 標本外の検証（時系列で区切り、学習に使っていない未来の回の当せん口数を予測）")
    L.append("")
    rows = []
    for k, v in sorted(val["pooled"].items()):
        rows.append({"等級": g.tiers[int(k) - 1].name, "回数": v["n"],
                     "誤差（log、無作為モデル）": f"{v['rmse_uniform']:.3f}", "誤差（log、人気モデル）": f"{v['rmse_model']:.3f}",
                     "説明できた割合": pct(v["r2_vs_uniform"]), "相関": f"{v['corr']:.3f}",
                     "合計口数 観測/予測/無作為": f"{v['sum_obs']:,.0f} / {v['sum_model']:,.0f} / {v['sum_uniform']:,.0f}"})
    L.append(table(pd.DataFrame(rows)))
    L.append("")
    L.append("「説明できた割合」は、当せん口数の回ごとのばらつき（全員が無作為に買うと仮定したときとのずれ）のうち、"
             "人気モデルで事前に予測できた割合。1等は口数が少ない（0〜数口）ので、合計口数で較正を見る。")
    L.append("")
    return "\n".join(L)


# ───────── 反実仮想 ─────────
def cf_md(g: Game, cf: dict) -> str:
    nb = cf["n_bins"]
    L = [f"# {g.name}：人気の段階ごとの、過去の実際の払戻（全組合せ × 全回）", ""]
    L.append(f"全 {g.n_combos:,} 通りを、**その回より前のデータだけで学習した**人気モデルで {nb} 段階に分け（1 = 最も不人気）、"
             f"第{cf.get('first_draw', '?')}回〜第{cf.get('last_draw', '?')}回の {cf['n_draws']:,} 回それぞれで"
             "「その段階の組合せを全部1口ずつ買っていたら」の払戻を、実際の当せん金から数えた（自分が1口加わって当せん金が薄まる分も入れる）。")
    L.append("")
    L.append("同じ回の組合せどうしは結果が連動するので、ぶれの大きさは組合せの数ではなく**回の数**で決まる。"
             "そこで2通りの回収率を出す：")
    L.append("- **実際**：当たった回数のぶれ（運）込み")
    L.append("- **補正**：等級ごとの「当たったときの平均当せん金」× 厳密な確率。運のぶれを除き、人気の効果だけを見る。95%区間は回を単位にしたブートストラップ")
    L.append("")
    R = cf["return_by_tier"]
    A = np.asarray(cf["avg_prize"])
    rows = pd.DataFrame({
        "段階": [f"{i + 1}" + ("（不人気）" if i == 0 else "（人気）" if i == nb - 1 else "") for i in range(nb)],
        "回収率（補正）": [pct(v) for v in cf["return_adj"]],
        "95%区間": [f"{pct(a)}〜{pct(b)}" for a, b in zip(cf["return_adj_lo"], cf["return_adj_hi"])],
        "回収率（実際）": [pct(v) for v in cf["total"]],
        **{f"{t.name}の平均当せん金": [yen(v) for v in A[:, k]] for k, t in enumerate(g.tiers)},
        "1等の当選番号がこの段階だった回数": cf["jackpot_bin_hist"],
    })
    L += [table(rows), ""]
    L.append(f"**最も不人気な段階は、全体平均より回収率が {cf['diff_least_vs_mean'] * 100:+.1f}ポイント"
             f"（95%区間 {cf['diff_lo'] * 100:+.1f}〜{cf['diff_hi'] * 100:+.1f}ポイント）。**")
    L.append("")
    L.append("### 等級ごとの実際の回収率")
    L.append("")
    L.append(table(pd.DataFrame({"段階": [str(i + 1) for i in range(nb)],
                                 **{t.name: [pct(v) for v in R[:, k]] for k, t in enumerate(g.tiers)}})))
    L.append("")
    L.append("1等・2等は回数が少なく（1等は各回1組だけ）、段階ごとの値は大きくぶれる。")
    L.append("")
    return "\n".join(L)


# ───────── 次の回 ─────────
def next_md(g: Game, df: pd.DataFrame, ctx, pred: dict, tests: pd.DataFrame | None, bench: pd.DataFrame | None,
            cf: dict | None) -> str:
    last = df.iloc[-1]
    main = [int(last[f"n{i}"]) for i in range(1, g.k + 1)]
    bonus = [int(last[f"b{i}"]) for i in range(1, g.b + 1)]
    L = [f"# {g.name} 第{ctx.draw}回（{ctx.date} 抽せん予定）の買い目", ""]
    L.append(f"前回 第{int(last['draw'])}回（{last['date']}）：**{nums(main)}**　ボーナス {nums(bonus)}"
             + (f"　セット球 {last['set_ball']}" if isinstance(last["set_ball"], str) and last["set_ball"] else ""))
    L.append("")
    L.append(f"- キャリーオーバー：**{yen(ctx.carry_in)}**　予想販売額：{yen(ctx.tickets * g.price)}（{ctx.tickets:,.0f}口）")
    L.append(f"- 1等の確率：どの組合せも **1/{g.n_combos:,}**（変えられるのは「当たったときに何人で分けるか」だけ）")
    ref = pred["ref"]
    ev = pred["ev"]
    L.append(f"- 1口{g.price}円あたりの期待値：無作為な組合せ **{pct(ref['random_mean'])}**、人気の組合せ（上位1%）{pct(ref['popular_mean'])}、"
             f"下の推奨 **{pct(ev['ev'].mean())}**")
    L.append("")
    L.append("## 推奨：期待値重視（人気の薄い組合せ）")
    L.append("")
    show = pd.DataFrame({
        "#": range(1, len(ev) + 1), "買い目": ev["numbers"], "期待値": ev["ev"].map(pct),
        **{f"うち{t.name}": ev[f"ev{k + 1}"].map(pct) for k, t in enumerate(g.tiers) if k < 4},
        "1等が出たとき同じ買い目の他の口数": ev["mu1"].map(lambda v: f"{v:.2f}"),
    })
    L += [table(show), ""]
    L.append(f"互いに同じ数字は{2 if g.k == 6 else 3}個まで（同じ回に複数口が同時に外れる・当たるのを分散）。"
             "等差数列・3連番以上・同じ下1桁3個以上・同じ十の位4個以上・過去300回の当選番号と"
             f"{g.k - 1}個以上一致、は除外（そのまま買う人がいるため）。")
    L.append("")
    tr = pred["trend"]
    if len(tr):
        L.append("## 参考：傾向重視（予想モデルの合議で確率が高い数字）")
        L.append("")
        L.append("過去の検証では、どの予想モデルも無作為を上回っていない（当たる確率は上と同じ）。期待値が全組合せの中央値以上のものだけに絞っている。")
        L.append("")
        L += [table(pd.DataFrame({"#": range(1, len(tr) + 1), "買い目": tr["numbers"], "期待値": tr["ev"].map(pct),
                                  "1等が出たとき同じ買い目の他の口数": tr["mu1"].map(lambda v: f"{v:.2f}")})), ""]
    pr = pred["probs"]["ensemble"]
    o = np.argsort(-pr)
    L.append("合議の確率（参考）：" + "、".join(f"{i + 1:02d}（{pr[i] * 100:.1f}%）" for i in o[:10])
             + f"　※無作為なら各 {100 * g.k / g.n:.1f}%")
    L.append("")
    if tests is not None and len(tests):
        sig = (tests["p_holm"] < 0.05).sum()
        L.append(f"## 傾向の検定のまとめ（{len(tests)}種類）")
        L.append("")
        L.append(f"補正後に有意な偏り：**{sig}個**。詳細は [audit.md](audit.md)。")
        L.append("")
    if bench is not None and len(bench):
        b = bench[bench["model"] != "uniform"].sort_values("dll", ascending=False).iloc[0]
        L.append(f"予想モデル {len(bench) - 1}種類の検証で最良は「{b['label']}」（対数尤度の差 {b['dll']:+.4f}、補正後 p = {pval(b['p_ll_holm'])}）。"
                 "詳細は [backtest.md](backtest.md)。")
        L.append("")
    if cf is not None:
        L.append(f"人気の段階ごとの過去の回収率（補正）：最も不人気 {pct(cf['return_adj'][0])}、最も人気 {pct(cf['return_adj'][-1])}。"
                 "詳細は [counterfactual.md](counterfactual.md)。")
        L.append("")
    L.append("---")
    L.append("宝くじの期待値は通常 1口あたり約45〜50%（購入額の半分以上は戻らない）。キャリーオーバーと人気の薄い組合せで期待値は上がるが、"
             "**長期的に購入額を上回る保証はない。** 余裕資金の範囲で。")
    return "\n".join(L)
