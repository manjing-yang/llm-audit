"""从公开中文 RAG 基准构造领域语料与 golden set（可复现，seed 固定）

数据源：AndrewTsai0406/CRUD_RAG_3QA（Hugging Face，parquet，3199 行）
        原始基准 CRUD-RAG (IAAR-Shanghai, arXiv:2401.17043)，中文新闻 + QA
字段：id / event / news1-3 / thoughts / questions / answers

产出：
  data/raw/{event_id}_news{1,2,3}.txt     在库文档
  data/raw/{event_id}_distractor.txt      干扰文档（不同事件，增加检索难度）
  data/corpus_groups.json                 事件 -> 文档与 QA 的对应关系
  data/golden_queries.jsonl               查询 + gold_doc_ids（尚未展开 chunk_id）
  docs/corpus.md                          数据来源、规模、许可与构建规则

用法：python src/build_corpus.py [--n-events 60] [--n-queries 50]
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pandas as pd

from common import ROOT, jsonl_write, path

PARQUET = ROOT / "data" / "_source" / "data" / "train-00000-of-00001.parquet"
SEED = 42


def grams(s, n=3):
    s = "".join(str(s).split())
    return {s[i:i + n] for i in range(max(0, len(s) - n + 1))}


def coverage(answer, news):
    a, b = grams(answer), grams(news)
    return len(a & b) / len(a) if a else 0.0


def safe_name(s):
    return re.sub(r"[^\w\u4e00-\u9fff-]", "_", str(s))[:40]


def main():
    ap = argparse.ArgumentParser(description="构造领域语料与 golden 查询")
    ap.add_argument("--n-events", type=int, default=60, help="在库事件数（每个 3 篇新闻）")
    ap.add_argument("--n-distractors", type=int, default=30, help="干扰文档数")
    ap.add_argument("--n-queries", type=int, default=50, help="可回答查询数")
    ap.add_argument("--n-unanswerable", type=int, default=10, help="拒答查询数")
    args = ap.parse_args()

    df = pd.read_parquet(PARQUET)
    df = df[(df["questions"].str.len() >= 20) & (df["answers"].str.len() >= 50)
            & (df["news1"].str.len() >= 150) & (df["news2"].str.len() >= 150)
            & (df["news3"].str.len() >= 150)].reset_index(drop=True)
    # 固定抽样，保证 A4 可复现
    df = df.sample(frac=1.0, random_state=SEED).reset_index(drop=True)

    need = args.n_events + args.n_unanswerable + args.n_distractors // 3 + 5
    if len(df) < need:
        raise SystemExit(f"可用样本 {len(df)} 少于所需 {need}")
    inlib = df.iloc[:args.n_events]
    unans = df.iloc[args.n_events:args.n_events + args.n_unanswerable]
    dist = df.iloc[args.n_events + args.n_unanswerable:
                   args.n_events + args.n_unanswerable + args.n_distractors // 3 + 2]

    raw = path("data/raw")
    raw.mkdir(parents=True, exist_ok=True)
    groups, doc_index = [], []

    def write_doc(eid, tag, title, text):
        fn = f"{eid}_{tag}.txt"
        (raw / fn).write_text(f"# {title}\n\n{text}\n", encoding="utf-8")
        doc_index.append(fn)
        return fn

    for _, r in inlib.iterrows():
        eid = str(r["id"])  # 完整 24 位 id；截取前缀会与同批次事件冲突导致文件名覆盖
        title = str(r["event"])[:60]
        files = [write_doc(eid, f"news{i}", title, str(r[f"news{i}"])) for i in (1, 2, 3)]
        covs = [coverage(r["answers"], r[f"news{i}"]) for i in (1, 2, 3)]
        best = max(range(3), key=lambda i: covs[i])
        qtype = "fact" if covs[best] >= 0.60 else "multihop"
        gold_files = [files[best]] if qtype == "fact" else files
        groups.append({"event_id": eid, "event": str(r["event"]), "files": files,
                       "question": str(r["questions"]), "answer": str(r["answers"]),
                       "qtype": qtype, "gold_files": gold_files,
                       "answer_news_coverage": [round(c, 3) for c in covs]})

    # 干扰文档：来自其它事件的新闻，增加检索库规模与混淆度
    n_dist = 0
    for _, r in dist.iterrows():
        eid = str(r["id"])  # 完整 24 位 id；截取前缀会与同批次事件冲突导致文件名覆盖
        for i in (1, 2, 3):
            if n_dist >= args.n_distractors:
                break
            write_doc(eid, f"dist{i}", str(r["event"])[:60], str(r[f"news{i}"]))
            n_dist += 1

    # 可回答查询：尽量让 fact / multihop 各占一半
    fact = [g for g in groups if g["qtype"] == "fact"]
    multi = [g for g in groups if g["qtype"] == "multihop"]
    half = args.n_queries // 2
    chosen = (fact[:half] + multi[:half] + fact[half:] + multi[half:])[:args.n_queries]

    queries = []
    for i, g in enumerate(chosen, 1):
        queries.append({"qid": f"Q{i:03d}", "question": g["question"],
                        "ground_truth_answer": g["answer"], "qtype": g["qtype"],
                        "event_id": g["event_id"], "gold_files": g["gold_files"],
                        "gold_doc_ids": [], "ground_truth_chunk_ids": [],
                        "construction": "CRUD-RAG 原生 QA；qtype 按答案 3-gram 对单篇新闻覆盖率判定（>=0.60 为 fact）"})
    for i, (_, r) in enumerate(unans.iterrows(), 1):
        queries.append({"qid": f"U{i:03d}", "question": str(r["questions"]),
                        "ground_truth_answer": "根据现有资料无法回答", "qtype": "unanswerable",
                        "event_id": str(r["id"])[:16], "gold_files": [],
                        "gold_doc_ids": [], "ground_truth_chunk_ids": [],
                        "construction": "取自未纳入语料的事件，答案必然不在检索库中，用于拒答测试"})

    (ROOT / "data" / "corpus_groups.json").write_text(
        json.dumps(groups, ensure_ascii=False, indent=2), encoding="utf-8")
    jsonl_write(ROOT / "data" / "golden_queries.jsonl", queries)
    (ROOT / "data" / "doc_index.json").write_text(
        json.dumps(doc_index, ensure_ascii=False, indent=2), encoding="utf-8")

    docs = ROOT / "docs"
    docs.mkdir(exist_ok=True)
    nchars = sum((raw / f).stat().st_size for f in doc_index)
    (docs / "corpus.md").write_text(f"""# 领域语料与评测集构建说明

## 数据来源
- 公开数据集：`AndrewTsai0406/CRUD_RAG_3QA`（Hugging Face，parquet，3199 行，约 9.7 MB），
  为 CRUD-RAG 中文基准（IAAR-Shanghai，arXiv:2401.17043，ACM TOIS）的问答子集再分发。
- 采集日期：2026-12-25；下载方式：`hf_hub_download(..., repo_type='dataset', HF_ENDPOINT=https://hf-mirror.com)`。
- 领域：2023 年 7 月以后的中文新闻（政策、医疗、消费、汽车、体育等），属于时效性较强的开放域事实型文本，
  适合检验检索组件增益的条件性。许可信息以数据发布页为准，本报告仅用于课程实验，不作再分发。

## 语料构成
- 在库事件：{len(groups)} 个，每事件 3 篇同主题不同侧重点的新闻 = {len(groups)*3} 篇。
- 干扰文档：{n_dist} 篇，取自其它事件，用于提高检索库混淆度。
- 文档总数：{len(doc_index)} 篇（UTF-8 文本，约 {nchars/1024/1024:.2f} MB 原始字节）。
- 每篇文档首行为事件标题，正文为新闻原文；文件名含事件 id，便于按 doc_id 映射 gold chunk。

## 评测集构建规则（可复现，seed={SEED}）
- 从 3199 行中筛选 `questions>=20 字`、`answers>=50 字`、三篇新闻各 `>=150 字`，随机打乱后固定顺序切分。
- 可回答查询 {len(chosen)} 条：使用数据集原生 question / answer。
  qtype 由「答案 3-gram 集合对单篇新闻的覆盖率」判定：最大覆盖率 >= 0.60 记为 `fact`（gold 为该篇新闻），
  否则记为 `multihop`（gold 为该事件三篇新闻）。该自动判定规则需在报告中说明并人工抽检。
- 拒答查询 {len(unans)} 条：取自**未纳入语料**的事件，答案必然不在检索库中；gold chunk 为空，
  不参与检索侧 Recall/MRR/nDCG，只用于生成侧拒答正确率。
- golden 的最终 `ground_truth_chunk_ids` 由 `src/finalize_gold.py` 在切分后按 `doc_id` 展开，
  因此改 chunk_size 后只需重跑该脚本即可保持各组可比（另一种做法见 `src/map_gold.py` 的文本重叠重映射）。

## 与报告章节的对应
第 4 章「数据来源与规模」「评估集」引用本文件的统计；第 5 章说明 qtype 判定与拒答设计；
第 6.5 节局限中说明自动判定的误差与评测集规模的统计效力。
""", encoding="utf-8")

    print(f"[corpus] 在库事件 {len(groups)}，文档 {len(doc_index)}（含干扰 {n_dist}）")
    print(f"[corpus] 查询 {len(queries)}（fact {sum(1 for q in queries if q['qtype']=='fact')}, "
          f"multihop {sum(1 for q in queries if q['qtype']=='multihop')}, "
          f"unanswerable {sum(1 for q in queries if q['qtype']=='unanswerable')}）")
    print("     -> data/raw/, data/corpus_groups.json, data/golden_queries.jsonl, docs/corpus.md")


if __name__ == "__main__":
    main()
