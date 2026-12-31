"""gold chunk 重映射：chunk_size 改变后，把 golden set 的 ground_truth_chunk_ids 映射到新切分。

流程约束：改 chunk_size 会让 chunk_id 全部失效，必须先运行本脚本再跑 C256 / C1024 消融，
否则各组 Recall@k 不可比。映射按「字符 3-gram 集合的 Jaccard 相似度」取最相似的新 chunk。

用法：
  python src/map_gold.py --old-chunks data/_chunks_B0.jsonl --new-chunks data/chunks.jsonl \
                         --golden data/golden.jsonl --out data/golden_C256.jsonl
"""
from __future__ import annotations

import argparse
import json

from common import ROOT, jsonl_read, jsonl_write


def grams(s, n=3):
    s = "".join(s.split())
    return {s[i:i + n] for i in range(max(0, len(s) - n + 1))}


def main():
    ap = argparse.ArgumentParser(description="gold chunk 重映射")
    ap.add_argument("--old-chunks", required=True)
    ap.add_argument("--new-chunks", required=True)
    ap.add_argument("--golden", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--threshold", type=float, default=0.30, help="低于该相似度记为低置信")
    args = ap.parse_args()

    old = jsonl_read(ROOT / args.old_chunks)
    new = jsonl_read(ROOT / args.new_chunks)
    gold = jsonl_read(ROOT / args.golden)
    old_by_id = {c["chunk_id"]: grams(c["text"]) for c in old}
    new_g = [(c["chunk_id"], grams(c["text"])) for c in new]

    cache, mapped, low = {}, 0, []
    total = 0
    out = []
    for row in gold:
        ids = []
        for cid in row.get("ground_truth_chunk_ids", []):
            total += 1
            if cid not in old_by_id:
                low.append({"qid": row.get("qid"), "old": cid, "sim": 0.0, "reason": "旧 chunk 不存在"})
                continue
            if cid not in cache:
                g = old_by_id[cid]
                sims = sorted(((len(g & h) / len(g | h) if g | h else 0.0), nid)
                              for nid, h in new_g)
                cache[cid] = (sims[-1][1], sims[-1][0]) if sims else (None, 0.0)
            nid, sim = cache[cid]
            if nid and sim >= args.threshold:
                ids.append(nid)
                mapped += 1
            else:
                low.append({"qid": row.get("qid"), "old": cid, "sim": round(sim, 3),
                            "reason": "低于阈值"})
        out.append({**row, "ground_truth_chunk_ids": list(dict.fromkeys(ids))})

    jsonl_write(ROOT / args.out, out)
    rep = {"old_chunks": args.old_chunks, "new_chunks": args.new_chunks,
           "n_gold": total, "mapped": mapped,
           "mapping_rate": round(mapped / total, 4) if total else 0.0,
           "threshold": args.threshold, "low_confidence": low}
    (ROOT / "data" / "gold_remap_report.json").write_text(
        json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[map_gold] 映射率 {rep['mapping_rate']:.1%} ({mapped}/{total})，低置信 {len(low)} 条")
    print(f"     -> {args.out}, data/gold_remap_report.json")
    if low:
        print("     低置信示例：", low[:3])


if __name__ == "__main__":
    main()
