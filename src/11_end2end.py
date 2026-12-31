"""11 端到端准确率与失败案例归因（完全离线，不调用任何 API）

评分标准 3.1 第 10 项要求「检索指标 + RAGAS 生成指标 + 端到端准确率，含消融实验」。
本脚本用已有的 generation.jsonl / ragas.jsonl / retrieval.jsonl 计算：
- 端到端答案准确率代理：本地 BGE 语义相似度 + 字符 3-gram 覆盖率双口径
  （明确标注为代理指标，非 LLM-as-Judge，写进报告 6.5 局限）
- 拒答正确率、过度拒答率
- 失败案例五类归因：检索遗漏 / 排序错误 / 生成不忠实 / 拒答失败 / 过度拒答
输出 reports/end2end_metrics.csv、reports/case_study.md、reports/human_eval_template.csv。
"""
from __future__ import annotations

import csv
import json
import re
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs"
REPORTS = ROOT / "reports"
REFUSAL = "根据现有资料无法回答"
CITE = re.compile(r"\[[A-Za-z0-9_]+_P\d+_C\d+\]")
METRICS = ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]
SIM_THRESHOLD = 0.75
GRAM_THRESHOLD = 0.30


def jl(p):
    if not p.exists():
        return []
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def grams(s, n=3):
    s = re.sub(r"\s+", "", s)
    return {s[i:i + n] for i in range(max(0, len(s) - n + 1))}


def overlap(a, b):
    ga, gb = grams(a), grams(b)
    return len(ga & gb) / len(gb) if gb else 0.0


def load_rows(run):
    gen = jl(RUNS / run / "generation.jsonl")
    rag = {r["qid"]: r for r in jl(RUNS / run / "ragas.jsonl")}
    ret = {r["qid"]: r for r in jl(RUNS / run / "retrieval.jsonl")}
    rows = []
    for g in gen:
        r, t = rag.get(g["qid"], {}), ret.get(g["qid"], {})
        rows.append({
            "qid": g["qid"], "qtype": g["qtype"], "question": g["question"],
            "answer": g["answer"], "reference": g.get("ground_truth_answer", ""),
            "gold": g.get("ground_truth_chunk_ids", []),
            "retrieved": g.get("retrieved_chunk_ids", []),
            "n_cites": len(CITE.findall(g["answer"])),
            "metrics": {m: r.get(m) for m in METRICS},
            "dense_rank": [x[0] if isinstance(x, (list, tuple)) else x
                           for x in t.get("dense_rank", [])][:5],
        })
    return rows


def attribute(r):
    """按优先级给出主归因，并返回全部命中标签。"""
    m, q, a = r["metrics"], r["qtype"], r["answer"]
    cr, cp, ff = m.get("context_recall"), m.get("context_precision"), m.get("faithfulness")
    tags = []
    if q == "unanswerable":
        if REFUSAL not in a:
            tags.append("拒答失败")
        return (tags[0] if tags else ""), tags
    if REFUSAL in a:
        tags.append("过度拒答")
    if isinstance(cr, (int, float)) and cr < 0.85:
        tags.append("检索遗漏")
    elif not set(r["gold"]) & set(r["retrieved"]):
        tags.append("检索遗漏")
    if isinstance(cp, (int, float)) and cp < 0.70 and set(r["gold"]) & set(r["retrieved"]):
        tags.append("排序错误")
    if isinstance(ff, (int, float)) and ff < 0.85 and isinstance(cr, (int, float)) and cr >= 0.85:
        tags.append("生成不忠实")
    order = ["拒答失败", "过度拒答", "检索遗漏", "排序错误", "生成不忠实"]
    tags.sort(key=lambda x: order.index(x))
    return (tags[0] if tags else ""), tags


def main():
    summ = list(csv.DictReader((REPORTS / "ablation_summary.csv").open(encoding="utf-8-sig")))
    run_ids = [s["run_id"] for s in summ
               if (RUNS / s["run_id"] / "generation.jsonl").exists()]
    data = {r: load_rows(r) for r in run_ids}

    # 一次性编码所有答案与参考答案，避免逐条加载模型
    texts = sorted({t for rows in data.values() for r in rows
                    for t in (r["answer"], r["reference"]) if t})
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer("BAAI/bge-small-zh-v1.5", device="cpu")
    vecs = model.encode(texts, normalize_embeddings=True, batch_size=32,
                        show_progress_bar=False)
    import numpy as np
    vmap = {t: vecs[i] for i, t in enumerate(texts)}

    def sim(a, b):
        if not a or not b:
            return 0.0
        return float(np.dot(vmap[a], vmap[b]))

    out_rows, case_lines = [], [
        "# 失败案例与归因分析", "",
        "数据来源：`runs/*/generation.jsonl`、`ragas.jsonl`、`retrieval.jsonl`；",
        "由 `src/11_end2end.py` 离线生成，未调用任何 API。归因规则见脚本 `attribute()`，可核查。", "",
        "归因优先级：拒答失败 > 过度拒答 > 检索遗漏（CR<0.85 或 gold 未召回）> "
        "排序错误（CP<0.70 且 gold 已召回）> 生成不忠实（CR≥0.85 而 Faithfulness<0.85）。", ""]

    for run, rows in data.items():
        ans = [r for r in rows if r["qtype"] != "unanswerable"]
        unr = [r for r in rows if r["qtype"] == "unanswerable"]
        for r in rows:
            r["sim"] = sim(r["answer"], r["reference"])
            r["ov"] = overlap(r["answer"], r["reference"])
            r["semantic_hit"] = (r["sim"] >= SIM_THRESHOLD and REFUSAL not in r["answer"])
            r["keyword_hit"] = (r["ov"] >= GRAM_THRESHOLD and REFUSAL not in r["answer"])
            r["main"], r["tags"] = attribute(r)
        hit = [r["semantic_hit"] for r in ans]
        khit = [r["keyword_hit"] for r in ans]
        refusal = statistics.mean([1.0 if REFUSAL in r["answer"] else 0.0 for r in unr]) if unr else None
        over = statistics.mean([1.0 if REFUSAL in r["answer"] else 0.0 for r in ans]) if ans else None
        out_rows.append({
            "run_id": run, "n_answerable": len(ans), "n_unanswerable": len(unr),
            "end2end_accuracy_proxy": round(statistics.mean([1.0 if x else 0.0 for x in hit]), 4),
            "semantic_hit_rate": round(statistics.mean([r["sim"] for r in ans]), 4),
            "keyword_hit_rate": round(statistics.mean([1.0 if x else 0.0 for x in khit]), 4),
            "mean_3gram_overlap": round(statistics.mean([r["ov"] for r in ans]), 4),
            "refusal_accuracy": round(refusal, 4) if refusal is not None else "",
            "over_refusal_rate": round(over, 4) if over is not None else "",
        })

    with (REPORTS / "end2end_metrics.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0]))
        w.writeheader()
        w.writerows(out_rows)

    # 归因分布 + 典型案例：以 B0 为主，每类最多 2 条
    base = data.get("B0", [])
    case_lines += ["## 1. B0 失败归因分布", "",
                   "| 主归因 | 条数 | 占比 |", "|---|---|---|"]
    dist = {}
    for r in base:
        if r["main"]:
            dist[r["main"]] = dist.get(r["main"], 0) + 1
    for k in ["检索遗漏", "排序错误", "生成不忠实", "拒答失败", "过度拒答"]:
        n = dist.get(k, 0)
        case_lines.append(f"| {k} | {n} | {n / len(base):.2%} |" if base else f"| {k} | 0 | — |")
    case_lines += ["", "## 2. 典型案例（每类 2 条）", ""]
    for k in ["检索遗漏", "排序错误", "生成不忠实", "拒答失败", "过度拒答"]:
        sub = [r for r in base if r["main"] == k][:2]
        for r in sub:
            m = r["metrics"]
            f = lambda v: "—" if not isinstance(v, (int, float)) else f"{v:.4f}"
            case_lines += [
                f"### {k} · {r['qid']}（{r['qtype']}）", "",
                f"- 问题：{r['question']}",
                f"- 生成答案：`{r['answer'][:260]}`",
                f"- 参考答案：`{r['reference'][:160]}`",
                f"- 指标：Faithfulness={f(m['faithfulness'])} / ContextPrecision={f(m['context_precision'])} "
                f"/ ContextRecall={f(m['context_recall'])}；语义相似度={r['sim']:.4f}，3-gram 覆盖={r['ov']:.4f}",
                f"- gold chunks：{', '.join(r['gold'][:5]) or '（无，拒答类）'}",
                f"- 召回 chunk：{', '.join(r['retrieved'][:5])}",
                f"- 引用标记数：{r['n_cites']}；全部归因标签：{', '.join(r['tags']) or '无'}", ""]
    case_lines += [
        "## 3. 口径说明", "",
        f"- `end2end_accuracy_proxy`：可答查询中，生成答案与参考答案的本地 BGE 余弦相似度 ≥ {SIM_THRESHOLD} "
        "且未触发拒答视为正确。这是**不依赖 LLM 评判的可复现代理指标**，不等同于人工或 LLM-as-Judge 判定的准确率。",
        f"- `keyword_hit_rate`：字符 3-gram 对参考答案覆盖率 ≥ {GRAM_THRESHOLD} 视为命中，作为不依赖 embedding 的第二口径。",
        "- `unanswerable` 不参与答案准确率计算，只计入 `refusal_accuracy`；可答查询却输出拒答文本计入 `over_refusal_rate`。",
        "- 相似度阈值与归因阈值均由本项目设定并写入代码，属于方法选择而非通用标准，报告 6.5 需说明其局限。", ""]

    # 人工评估标注模板：只抽样，不伪造评分
    sample = [r for r in base if r["qtype"] != "unanswerable"][:10]
    with (REPORTS / "human_eval_template.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["qid", "question", "generated_answer", "reference_answer",
                    "correctness_1to5_待人工填写", "attribution_待人工填写", "notes_待人工填写"])
        for r in sample:
            w.writerow([r["qid"], r["question"], r["answer"], r["reference"], "", "", ""])
    case_lines += ["## 4. 人工评估抽样表", "",
                   "`reports/human_eval_template.csv` 给出 10 条抽样及空白评分栏，"
                   "**需由作者本人填写**，本脚本不生成任何人工评分数字（A5 真实性）。", ""]
    (REPORTS / "case_study.md").write_text("\n".join(case_lines), encoding="utf-8")
    print(f"[11] 完成 -> reports/end2end_metrics.csv, case_study.md, human_eval_template.csv")
    for r in out_rows:
        print(f"  {r['run_id']}: 端到端代理准确率={r['end2end_accuracy_proxy']}, "
              f"拒答={r['refusal_accuracy']}, 过度拒答={r['over_refusal_rate']}")


if __name__ == "__main__":
    main()
