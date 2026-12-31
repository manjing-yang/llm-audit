"""09 融合税分析（无需 API）：比较 B0 / BM25 / HYBRID 的逐查询表现

大纲 6.3 的核心分析：混合检索在聚合指标上的"平均收益"可能掩盖部分查询上的退化。
定义单条「融合税」：HYBRID 的 nDCG@5 低于 max(Dense, BM25) 的 nDCG@5。

用法：python src/09_fusion_tax.py
"""
from __future__ import annotations

import json
import math

from common import ROOT, jsonl_read, path


def ndcg(ranked, gold, k=5):
    g = set(gold)
    dcg = sum(1.0 / math.log2(i + 1) for i, c in enumerate(ranked[:k], 1) if c in g)
    ideal = sum(1.0 / math.log2(i + 1) for i in range(1, min(len(g), k) + 1))
    return dcg / ideal if ideal else 0.0


def load(run):
    return {r["qid"]: r for r in jsonl_read(path("runs") / run / "retrieval.jsonl")}


def main():
    d, b, h = load("B0"), load("BM25"), load("HYBRID")
    common = sorted(set(d) & set(b) & set(h))
    rows = []
    for qid in common:
        gold = h[qid].get("ground_truth_chunk_ids") or []
        if not gold:
            continue
        sd = ndcg(d[qid]["candidate_rank"], gold)
        sb = ndcg(b[qid]["candidate_rank"], gold)
        sh = ndcg(h[qid]["candidate_rank"], gold)
        rows.append({"qid": qid, "qtype": h[qid]["qtype"], "question": h[qid]["question"],
                     "ndcg_dense": round(sd, 4), "ndcg_bm25": round(sb, 4),
                     "ndcg_hybrid": round(sh, 4), "best_single": round(max(sd, sb), 4),
                     "delta_vs_best": round(sh - max(sd, sb), 4),
                     "fusion_tax": sh < max(sd, sb) - 1e-9,
                     "hybrid_gain": sh > max(sd, sb) + 1e-9,
                     "dense_top5": d[qid]["candidate_rank"][:5],
                     "bm25_top5": b[qid]["candidate_rank"][:5],
                     "hybrid_top5": h[qid]["candidate_rank"][:5],
                     "gold": gold})

    n = len(rows)
    tax = [r for r in rows if r["fusion_tax"]]
    gain = [r for r in rows if r["hybrid_gain"]]
    by_type = {}
    for t in sorted({r["qtype"] for r in rows}):
        grp = [r for r in rows if r["qtype"] == t]
        by_type[t] = {"n": len(grp),
                      "fusion_tax": sum(1 for r in grp if r["fusion_tax"]),
                      "hybrid_gain": sum(1 for r in grp if r["hybrid_gain"]),
                      "mean_delta_vs_best": round(sum(r["delta_vs_best"] for r in grp) / len(grp), 4)}
    summary = {"n_queries": n, "fusion_tax_count": len(tax), "fusion_tax_rate": round(len(tax) / n, 4),
               "hybrid_gain_count": len(gain), "hybrid_gain_rate": round(len(gain) / n, 4),
               "mean_delta_vs_best": round(sum(r["delta_vs_best"] for r in rows) / n, 4),
               "by_qtype": by_type,
               "definition": "单条 nDCG@5(Hybrid) < max(nDCG@5(Dense), nDCG@5(BM25)) 视为出现融合税"}
    out = path("reports")
    out.mkdir(parents=True, exist_ok=True)
    (out / "fusion_tax.json").write_text(json.dumps(
        {"summary": summary, "rows": rows}, ensure_ascii=False, indent=2), encoding="utf-8")

    worst = sorted(tax, key=lambda r: r["delta_vs_best"])[:3]
    best = sorted(gain, key=lambda r: -r["delta_vs_best"])[:2]
    lines = ["# 融合税逐查询分析", "",
             f"- 可答查询 {n} 条；出现融合税 {len(tax)} 条（{summary['fusion_tax_rate']:.1%}），"
             f"混合检索净增益 {len(gain)} 条（{summary['hybrid_gain_rate']:.1%}）。",
             f"- 相对「两路中较好者」的平均 nDCG@5 变化：{summary['mean_delta_vs_best']:+.4f}。",
             "- 判定：" + summary["definition"], "", "## 按查询类型", "",
             "| qtype | n | 融合税 | 净增益 | 平均 Δ |", "|---|---|---|---|---|"]
    for t, s in by_type.items():
        lines.append(f"| {t} | {s['n']} | {s['fusion_tax']} | {s['hybrid_gain']} | {s['mean_delta_vs_best']:+.4f} |")
    lines += ["", "## 融合税典型案例（供报告 6.3 / 6.4）", ""]
    for r in worst:
        lines += [f"### {r['qid']}（{r['qtype']}）Δ={r['delta_vs_best']:+.4f}", "",
                  f"问题：{r['question']}", "",
                  f"- Dense nDCG@5 = {r['ndcg_dense']}，top5: {', '.join(r['dense_top5'])}",
                  f"- BM25 nDCG@5 = {r['ndcg_bm25']}，top5: {', '.join(r['bm25_top5'])}",
                  f"- Hybrid nDCG@5 = {r['ndcg_hybrid']}，top5: {', '.join(r['hybrid_top5'])}",
                  f"- gold chunks: {', '.join(r['gold'])}", ""]
    lines += ["## 净增益典型案例", ""]
    for r in best:
        lines.append(f"- {r['qid']}（{r['qtype']}）Δ={r['delta_vs_best']:+.4f}：{r['question']}")
    (out / "fusion_tax_cases.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"[09] {n} 条查询，融合税 {len(tax)} ({summary['fusion_tax_rate']:.1%})，"
          f"净增益 {len(gain)} ({summary['hybrid_gain_rate']:.1%})，平均 Δ={summary['mean_delta_vs_best']:+.4f}")
    for t, s in by_type.items():
        print(f"     {t}: 融合税 {s['fusion_tax']}/{s['n']}, 净增益 {s['hybrid_gain']}, 平均 Δ={s['mean_delta_vs_best']:+.4f}")
    print("     -> reports/fusion_tax.json, reports/fusion_tax_cases.md")


if __name__ == "__main__":
    main()
