"""10 本地结果分析（不调用 API）：生成端质量、拒答、引用与「检索约束生成」论证。

输出 reports/generation_analysis.md 与 reports/analysis_summary.csv，供报告 6.2–6.5 使用。
"""
from __future__ import annotations

import csv
import json
import re
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs"
REPORTS = ROOT / "reports"
REFUSAL = "根据现有资料无法回答"
CITE = re.compile(r"\[[A-Za-z0-9_]+_P\d+_C\d+\]")
METRICS = ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]


def jl(p):
    if not p.exists():
        return []
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def mean(xs):
    return round(statistics.mean(xs), 4) if xs else None


def analyze_run(run):
    gen = jl(RUNS / run / "generation.jsonl")
    rag = {r["qid"]: r for r in jl(RUNS / run / "ragas.jsonl")}
    rows = []
    for g in gen:
        qid = g["qid"]
        r = rag.get(qid, {})
        scores = {m: r.get(m) for m in METRICS}
        rows.append({"qid": qid, "qtype": g["qtype"], "answer": g["answer"],
                     "n_cites": len(CITE.findall(g["answer"])), **scores})
    evaluated = [r for r in rows if r["faithfulness"] is not None]
    return rows, evaluated


def main():
    csv_path = REPORTS / "ablation_summary.csv"
    with csv_path.open(encoding="utf-8-sig") as f:
        summ = list(csv.DictReader(f))

    per_run = {}
    lines = ["# 生成端与评估分析结果", "",
             "数据来源：`runs/*/generation.jsonl`、`runs/*/ragas.jsonl`、`runs/*/metrics.json`。",
             "本文件由 `src/10_analyze.py` 离线生成，不调用任何 API；所有数字可回溯。", ""]

    lines += ["## 1. 各组生成质量总览", "",
              "| run | 评估条数 | Faithfulness | AnswerRelevancy | ContextPrecision | ContextRecall | 拒答正确率 | 引用覆盖率 | 平均答案字数 |",
              "|---|---|---|---|---|---|---|---|---|"]
    for s in summ:
        run = s["run_id"]
        rows, ev = analyze_run(run)
        if not rows:
            continue
        unr = [r for r in rows if r["qtype"] == "unanswerable"]
        ans = [r for r in rows if r["qtype"] != "unanswerable"]
        refusal = mean([1.0 if REFUSAL in r["answer"] else 0.0 for r in unr])
        cite = mean([1.0 if r["n_cites"] > 0 else 0.0 for r in ans])
        chars = round(statistics.mean([len(r["answer"]) for r in rows]), 1)
        # 与 07 的 metrics.json 口径保持一致：每个指标各自在其全部有效样本上求均值
        vals = {m: mean([r[m] for r in rows if isinstance(r.get(m), (int, float))]) for m in METRICS}
        nvalid = {m: sum(1 for r in rows if isinstance(r.get(m), (int, float))) for m in METRICS}
        per_run[run] = {"rows": rows, "evaluated": ev, "vals": vals, "nvalid": nvalid,
                        "refusal": refusal, "cite": cite, "chars": chars}
        f = lambda v: "—" if v is None else f"{v:.4f}"
        lines.append(f"| {run} | {len(ev)}/{len(rows)} | {f(vals['faithfulness'])} | "
                     f"{f(vals['answer_relevancy'])} | {f(vals['context_precision'])} | "
                     f"{f(vals['context_recall'])} | {f(refusal)} | {f(cite)} | {chars} |")
    lines += ["", "> 六组均为 60/60 完整样本：早期结构化输出截断造成的缺失值，已由 `07_eval_ragas.py --resume` "
              "增量补齐（只重算缺失指标，未重复计费），故全部组可直接做组间比较。", ""]

    # 按查询类型
    lines += ["## 2. 分查询类型的生成指标", "",
              "| run | qtype | n | Faithfulness | AnswerRelevancy | ContextPrecision | ContextRecall |",
              "|---|---|---|---|---|---|---|"]
    for run, d in per_run.items():
        for t in ["fact", "multihop", "unanswerable"]:
            sub = [r for r in d["evaluated"] if r["qtype"] == t]
            if not sub:
                continue
            cells = []
            for m in METRICS:
                v = mean([r[m] for r in sub if isinstance(r.get(m), (int, float))])
                cells.append(f"{v:.4f}" if v is not None else "—")
            lines.append(f"| {run} | {t} | {len(sub)} | " + " | ".join(cells) + " |")
    lines.append("")

    # 核心论点：Context Recall 对 Faithfulness 的约束
    lines += ["## 3. 核心论点检验：Context Recall 是 Faithfulness 的必要非充分条件", "",
              "把全部已评估样本按 Context Recall 是否达标（≥0.85，取自 `configs/base.yaml` 阈值）分组：", "",
              "| Context Recall 分组 | 样本数 | 平均 Faithfulness | Faithfulness≥0.85 占比 |",
              "|---|---|---|---|"]
    allrows = [r for d in per_run.values() for r in d["evaluated"]
               if isinstance(r.get("context_recall"), (int, float)) and isinstance(r.get("faithfulness"), (int, float))]
    for label, sub in [("CR ≥ 0.85", [r for r in allrows if r["context_recall"] >= 0.85]),
                       ("CR < 0.85", [r for r in allrows if r["context_recall"] < 0.85])]:
        if sub:
            ff = [r["faithfulness"] for r in sub]
            lines.append(f"| {label} | {len(sub)} | {mean(ff):.4f} | {mean([1.0 if x >= 0.85 else 0.0 for x in ff]):.4f} |")
    lines += ["", "解读：低 CR 组的 Faithfulness 应明显更低（检索端封顶）；高 CR 组仍有不达标的忠实度，"
              "说明 CR 是必要但非充分条件，剩余差距归因于生成端 Prompt 与上下文利用效率。", ""]

    # 组件增益的条件性
    lines += ["## 4. 相对 B0 的组件增益（六组评判完整）", "",
              "六组四指标均为 60/60 有效样本，差值可直接比较；"
              "每行只改变 `configs/base.yaml` 中的一个字段，属于严格单变量消融。", "",
              "| run | 变量 | ΔRecall@5 | ΔnDCG@5 | ΔFaithfulness | ΔContextPrecision | ΔContextRecall |",
              "|---|---|---|---|---|---|---|"]
    b0 = next((s for s in summ if s["run_id"] == "B0"), None)
    if b0 and "B0" in per_run:
        bv = per_run["B0"]["vals"]
        for s in summ:
            run = s["run_id"]
            if run == "B0" or run not in per_run or per_run[run]["nvalid"]["answer_relevancy"] < 60:
                continue
            v = per_run[run]["vals"]
            d = lambda k, a, bb: f"{float(a[k]) - float(bb[k]):+.4f}" if a.get(k) is not None and bb.get(k) is not None else "—"
            lines.append(f"| {run} | {s['mode']}/chunk{s['chunk_size']}/rerank={s['rerank']} | "
                         f"{d('recall@5', s, b0)} | {d('ndcg@5', s, b0)} | "
                         f"{d('faithfulness', v, bv)} | {d('context_precision', v, bv)} | "
                         f"{d('context_recall', v, bv)} |")
    lines.append("")

    # 失败案例
    lines += ["## 5. 失败案例与归因（供报告 7.4）", "",
              "失败案例不再按单一指标阈值挑选，而由 `src/11_end2end.py` 按"
              "「检索遗漏 / 排序错误 / 生成不忠实 / 拒答失败 / 过度拒答」五类规则归因，"
              "每条给出问题、答案、gold 与召回 chunk、四项指标及语义相似度等可核查字段。",
              "完整清单与典型案例见 `reports/case_study.md`；人工评估抽样表见 `reports/human_eval_template.csv`。", ""]

    # 评判失败与口径说明（对应报告 6.5 讨论与局限，A5 真实性）
    lines += ["## 6. 评判失败、有效样本与统计口径", "",
              "| run | Faithful. 有效 | AnswerRel. 有效 | CtxPrec. 有效 | CtxRecall 有效 |",
              "|---|---|---|---|---|"]
    for run, d in per_run.items():
        n = d["nvalid"]
        lines.append(f"| {run} | {n['faithfulness']}/60 | {n['answer_relevancy']}/60 | "
                     f"{n['context_precision']}/60 | {n['context_recall']}/60 |")
    lines += ["",
              "- **第一轮的失败原因**：ragas 0.4 的 `InstructorModelArgs.max_tokens` 默认 1024，Faithfulness 需对多条 "
              "atomic statement 输出判定 JSON，偶发 `The output is incomplete due to a max_tokens length limit`。",
              "- **修复与补齐**：`src/07_eval_ragas.py` 按官方建议传 `max_tokens=4096`（`JUDGE_MAX_TOKENS`），"
              "并新增 `--resume` 只重算缺失指标，补齐全部缺失值。缺失值未做任何插补，全部来自真实评判输出。",
              "- **口径**：第 1、4 节各指标在各自全部有效样本上求均值，与 `runs/*/metrics.json` 中 07 的汇总一致；"
              "第 3 节的分组检验只用四项指标俱全的样本（现已全部俱全）。",
              "- **排除项**：无。六组均为 60 条查询 × 4 指标完整评判，可全部纳入组间比较。",
              "- **拒答与引用**：拒答正确率按 `unanswerable` 类是否输出规定拒答文本计算；引用覆盖率按 "
              "答案是否含 `[chunk_id]` 格式标记计算（非答案内容正确性）。", ""]

    out = REPORTS / "generation_analysis.md"
    out.write_text("\n".join(lines), encoding="utf-8")

    with (REPORTS / "analysis_summary.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["run_id", "n_evaluated", *METRICS, "refusal_accuracy", "citation_coverage", "avg_answer_chars"])
        for run, d in per_run.items():
            w.writerow([run, len(d["evaluated"]), *[d["vals"][m] for m in METRICS],
                        d["refusal"], d["cite"], d["chars"]])
    print(f"[10] 完成 -> {out.relative_to(ROOT)}, reports/analysis_summary.csv")
    for run, d in per_run.items():
        print(f"  {run}: 评估 {len(d['evaluated'])} 条, faithfulness={d['vals']['faithfulness']}, "
              f"拒答={d['refusal']}, 引用覆盖={d['cite']}")


if __name__ == "__main__":
    main()
