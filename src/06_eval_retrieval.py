"""06 检索评估（无需 API）：runs/{run_id}/retrieval.jsonl -> metrics.json + retrieval_metrics.csv

指标：Recall@1/3/5/10、MRR、nDCG@5，按整体与 qtype 分组统计。
评估对象为「检索阶段召回窗口」candidate_rank（top-20），因为 rerank 不改变 Recall 上限；
最终送入 Prompt 的 retrieved_chunk_ids 另算 hit@final 供生成层对照。

用法：python src/06_eval_retrieval.py [--config configs/XXX.yaml]
"""
from __future__ import annotations

import csv
import math

from common import base_parser, jsonl_read, load_config, run_dir, write_metrics

KS = [1, 3, 5, 10]


def recall_at(ranked, gold, k):
    return 1.0 if any(c in gold for c in ranked[:k]) else 0.0


def mrr(ranked, gold):
    for i, c in enumerate(ranked, 1):
        if c in gold:
            return 1.0 / i
    return 0.0


def ndcg_at(ranked, gold, k):
    dcg = sum(1.0 / math.log2(i + 1) for i, c in enumerate(ranked[:k], 1) if c in gold)
    ideal = sum(1.0 / math.log2(i + 1) for i in range(1, min(len(gold), k) + 1))
    return dcg / ideal if ideal else 0.0


def summarize(rows):
    if not rows:
        return {}
    n = len(rows)
    out = {"n": n}
    for k in KS:
        out[f"recall@{k}"] = round(sum(recall_at(r["candidate_rank"], r["gold"], k) for r in rows) / n, 4)
    out["mrr"] = round(sum(mrr(r["candidate_rank"], r["gold"]) for r in rows) / n, 4)
    out["ndcg@5"] = round(sum(ndcg_at(r["candidate_rank"], r["gold"], 5) for r in rows) / n, 4)
    out["hit@final"] = round(sum(1.0 if any(c in r["gold"] for c in r["retrieved_chunk_ids"]) else 0.0
                                 for r in rows) / n, 4)
    return out


def main():
    args = base_parser("06 检索评估").parse_args()
    cfg = load_config(args.config)
    d = run_dir(cfg)
    rows = jsonl_read(d / "retrieval.jsonl")
    if not rows:
        raise SystemExit(f"[06] 缺少 {d / 'retrieval.jsonl'}，请先运行 04_retrieve.py")
    norm = []
    for r in rows:
        norm.append({**r, "gold": set(r.get("ground_truth_chunk_ids") or [])})

    # unanswerable 问题没有 gold chunk，只用于生成侧拒答评估，不参与检索指标
    answerable = [r for r in norm if r["gold"]]
    n_unanswerable = len(norm) - len(answerable)
    overall = summarize(answerable)
    by_type = {}
    for t in sorted({r["qtype"] for r in answerable}):
        by_type[t] = summarize([r for r in answerable if r["qtype"] == t])

    metrics = {"retrieval": overall, "retrieval_by_qtype": by_type,
               "n_queries_total": len(norm), "n_unanswerable": n_unanswerable}
    p = write_metrics(cfg, metrics)
    with (d / "retrieval_metrics.csv").open("w", encoding="utf-8-sig", newline="") as f:
        cols = ["group", "n"] + [f"recall@{k}" for k in KS] + ["mrr", "ndcg@5", "hit@final"]
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for name, m in [("overall", overall)] + list(by_type.items()):
            w.writerow({"group": name, **m})
    print(f"[06] overall: " + ", ".join(f"{k}={v}" for k, v in overall.items()))
    for t, m in by_type.items():
        print(f"     {t}: " + ", ".join(f"{k}={v}" for k, v in m.items()))
    print(f"     -> {p.name}, retrieval_metrics.csv")


if __name__ == "__main__":
    main()
