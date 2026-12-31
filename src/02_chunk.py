"""02 切分：data/parsed.jsonl -> data/chunks.jsonl + data/chunk_stats.json

递归字符切分（优先段落 -> 句子 -> 字符），chunk_size / overlap 以字符计（中文语料适用）。
chunk_id = {doc_id}_P{page:03d}_C{seq:03d}，是引用溯源与 gold 标注的唯一键。

用法：python src/02_chunk.py [--config configs/XXX.yaml]
"""
from __future__ import annotations

import json
import re

from common import ROOT, base_parser, jsonl_read, jsonl_write, load_config, path, save_snapshot

SEPS = ["\n\n", "\n", "。", "！", "？", "；", "，", " "]


def recursive_split(text: str, size: int, overlap: int):
    """返回不为空的文本块列表，尽量在自然边界处切。"""
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    if not text:
        return []

    def _split(s, seps):
        if len(s) <= size:
            return [s]
        for i, sep in enumerate(seps):
            parts = [p for p in s.split(sep) if p.strip()] if sep != " " else s.split(sep)
            if len(parts) > 1:
                out, buf = [], ""
                for p in parts:
                    cand = buf + (sep if buf else "") + p if sep != " " else (buf + " " + p if buf else p)
                    if len(cand) <= size:
                        buf = cand
                    else:
                        if buf:
                            out.append(buf)
                        if len(p) > size:
                            out.extend(_split(p, seps[i + 1:]))
                            buf = ""
                        else:
                            buf = p
                if buf:
                    out.append(buf)
                return [x for x in out if x.strip()]
        # 无自然边界：硬切
        return [s[i:i + size] for i in range(0, len(s), size)]

    pieces = _split(text, SEPS)
    # 合并过短片段，避免产生大量 < 40 字的碎片
    merged = []
    for p in pieces:
        if merged and len(merged[-1]) + len(p) + 1 <= size:
            merged[-1] = merged[-1] + "\n" + p
        else:
            merged.append(p)
    if overlap > 0 and len(merged) > 1:
        out = []
        for i, p in enumerate(merged):
            tail = merged[i - 1][-overlap:] if i > 0 else ""
            # 重叠段尽量从句子边界起
            cut = max(tail.find("。"), tail.find("\n")) + 1
            out.append((tail[cut:] if cut > 0 else tail) + p)
        return [x for x in out if x.strip()]
    return merged


def main():
    args = base_parser("02 文档切分").parse_args()
    cfg = load_config(args.config)
    src = path(cfg["paths"]["parsed"])
    rows = jsonl_read(src)
    if not rows:
        raise SystemExit("[02] 缺少 data/parsed.jsonl，请先运行 01_parse.py")

    size = int(cfg["chunk"]["chunk_size"])
    overlap = int(cfg["chunk"]["chunk_overlap"])
    strategy = cfg["chunk"]["strategy"]
    if strategy not in ("recursive", "fixed"):
        raise SystemExit(f"[02] 暂不支持 strategy={strategy}（可选 recursive / fixed）")

    chunks, counters = [], {}
    for r in rows:
        blocks = (recursive_split(r["text"], size, overlap) if strategy == "recursive"
                  else [r["text"][i:i + size] for i in range(0, len(r["text"]), size - overlap)])
        for j, b in enumerate(blocks):
            key = (r["doc_id"], r["page"])
            n = counters.get(key, 0)
            counters[key] = n + 1
            cid = f'{r["doc_id"]}_P{r["page"]:03d}_C{n:03d}'
            chunks.append({"chunk_id": cid, "doc_id": r["doc_id"], "page": r["page"],
                           "title": r["title"], "text": b, "n_chars": len(b)})

    jsonl_write(path(cfg["paths"]["chunks"]), chunks)
    lens = [c["n_chars"] for c in chunks]
    stats = {"run_id": cfg["run_id"], "strategy": strategy, "chunk_size": size,
             "chunk_overlap": overlap, "n_chunks": len(chunks),
             "len_min": min(lens), "len_max": max(lens),
             "len_mean": round(sum(lens) / len(lens), 1),
             "len_median": sorted(lens)[len(lens) // 2]}
    sp = path(cfg["paths"]["chunk_stats"])
    sp.parent.mkdir(parents=True, exist_ok=True)
    sp.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    save_snapshot(cfg)
    print(f"[02] {strategy} size={size} overlap={overlap} -> {len(chunks)} chunks, "
          f"长度 {stats['len_min']}~{stats['len_max']} (均值 {stats['len_mean']})")
    print(f"     -> {cfg['paths']['chunks']}, {cfg['paths']['chunk_stats']}")


if __name__ == "__main__":
    main()
