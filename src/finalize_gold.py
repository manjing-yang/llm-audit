"""把 gold_doc_ids 展开为 ground_truth_chunk_ids：data/golden_queries.jsonl -> data/golden.jsonl

流程约束：gold chunk 依赖 chunk_id，必须在 02_chunk.py 之后、04_retrieve.py 之前运行；
改 chunk_size 后重跑本脚本即可（等价替代：src/map_gold.py 的文本重叠重映射）。

用法：python src/finalize_gold.py [--config configs/XXX.yaml] [--out data/golden.jsonl]
"""
from __future__ import annotations

import json

from common import ROOT, base_parser, jsonl_read, jsonl_write, load_config, path


def main():
    ap = base_parser("展开 gold chunk id")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)

    parsed = jsonl_read(path(cfg["paths"]["parsed"]))
    chunks = jsonl_read(path(cfg["paths"]["chunks"]))
    queries = jsonl_read(ROOT / "data" / "golden_queries.jsonl")
    if not (parsed and chunks and queries):
        raise SystemExit("[gold] 需要 parsed.jsonl / chunks.jsonl / golden_queries.jsonl 齐备")

    doc_of_file = {r["source"]: r["doc_id"] for r in parsed}
    by_doc = {}
    for c in chunks:
        by_doc.setdefault(c["doc_id"], []).append(c["chunk_id"])

    out, missing = [], []
    for q in queries:
        doc_ids = [doc_of_file[f] for f in q.get("gold_files", []) if f in doc_of_file]
        for f in q.get("gold_files", []):
            if f not in doc_of_file:
                missing.append({"qid": q["qid"], "file": f})
        golds = sorted({cid for d in doc_ids for cid in by_doc.get(d, [])})
        out.append({**q, "gold_doc_ids": doc_ids, "ground_truth_chunk_ids": golds})

    dest = path(args.out or cfg["paths"]["golden"])
    jsonl_write(dest, out)
    rep = {"n_queries": len(out), "n_answerable": sum(1 for q in out if q["ground_truth_chunk_ids"]),
           "n_unanswerable": sum(1 for q in out if not q["ground_truth_chunk_ids"]),
           "gold_chunks_mean": round(sum(len(q["ground_truth_chunk_ids"]) for q in out) / len(out), 2),
           "missing_files": missing, "chunk_size": cfg["chunk"]["chunk_size"],
           "chunks_file": cfg["paths"]["chunks"]}
    (ROOT / "data" / "gold_build_report.json").write_text(
        json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[gold] {rep['n_queries']} 条（可答 {rep['n_answerable']} / 拒答 {rep['n_unanswerable']}），"
          f"平均 gold {rep['gold_chunks_mean']} 个 chunk，缺失文件 {len(missing)}")
    print(f"     -> {dest.relative_to(ROOT)}, data/gold_build_report.json")


if __name__ == "__main__":
    main()
