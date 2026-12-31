"""01 解析：data/raw/ 下的 PDF / Markdown / TXT -> data/manifest.csv + data/parsed.jsonl

输出单元为「页/节」，保留 doc_id / page / title / text 元数据，供后续切分与引用溯源。
用法：python src/01_parse.py [--config configs/XXX.yaml]
"""
from __future__ import annotations

import csv
import hashlib
import re
from collections import Counter
from pathlib import Path

from common import ROOT, base_parser, jsonl_write, load_config, path

SUPPORTED = {".pdf", ".md", ".markdown", ".txt"}


def doc_id_of(p: Path) -> str:
    return "D" + hashlib.sha1(p.name.encode("utf-8")).hexdigest()[:8]


def clean_lines(lines, remove_hf=True):
    """去掉空白行；可选剔除跨页重复的页眉/页脚。"""
    lines = [re.sub(r"[ \t]+", " ", l).strip() for l in lines]
    lines = [l for l in lines if l]
    if not remove_hf or not lines:
        return lines
    head = Counter(l[:60] for l in lines[:3])
    tail = Counter(l[:60] for l in lines[-3:])
    # 简单策略：某行在全文多次出现且很短，视为页眉页脚
    freq = Counter(lines)
    boiler = {l for l, c in freq.items() if c >= 3 and len(l) <= 40}
    _ = head, tail
    return [l for l in lines if l not in boiler]


def parse_pdf(p: Path, cfg: dict):
    import fitz
    rows = []
    with fitz.open(p) as doc:
        for i, page in enumerate(doc):
            text = page.get_text("text")
            lines = clean_lines(text.splitlines(), cfg["parse"]["remove_headers_footers"])
            if cfg["parse"]["table_policy"] == "markdown_text":
                try:
                    for tab in page.find_tables().tables:
                        for row in tab.extract():
                            cells = [str(c or "").strip() for c in row]
                            if any(cells):
                                lines.append("| " + " | ".join(cells) + " |")
                except Exception:
                    pass
            if lines:
                rows.append({"doc_id": doc_id_of(p), "source": p.name, "page": i + 1,
                             "title": p.stem, "text": "\n".join(lines)})
    return rows


def parse_text(p: Path, cfg: dict):
    text = p.read_text(encoding="utf-8", errors="replace")
    lines = clean_lines(text.splitlines(), cfg["parse"]["remove_headers_footers"])
    return [{"doc_id": doc_id_of(p), "source": p.name, "page": 1,
             "title": p.stem, "text": "\n".join(lines)}] if lines else []


def main():
    args = base_parser("01 文档解析").parse_args()
    cfg = load_config(args.config)
    raw = path(cfg["paths"]["raw"])
    files = sorted(f for f in raw.rglob("*") if f.is_file() and f.suffix.lower() in SUPPORTED)
    if not files:
        raise SystemExit(f"[01] {raw} 中没有可解析文件（支持 {sorted(SUPPORTED)}）。请先放入领域语料。")

    all_rows, manifest = [], []
    for p in files:
        rows = parse_pdf(p, cfg) if p.suffix.lower() == ".pdf" else parse_text(p, cfg)
        nchar = sum(len(r["text"]) for r in rows)
        manifest.append({"doc_id": doc_id_of(p), "source": str(p.relative_to(ROOT)).replace("\\", "/"),
                         "type": p.suffix.lower().lstrip("."), "pages": len(rows),
                         "chars": nchar, "license": "见 docs/corpus.md"})
        all_rows.extend(rows)
        print(f"[01] {p.name}: {len(rows)} 页/节, {nchar} 字")

    mp = path(cfg["paths"]["manifest"])
    mp.parent.mkdir(parents=True, exist_ok=True)
    with mp.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["doc_id", "source", "type", "pages", "chars", "license"])
        w.writeheader()
        w.writerows(manifest)
    out = path(cfg["paths"]["parsed"])
    jsonl_write(out, all_rows)
    print(f"[01] 完成：{len(files)} 篇 / {len(all_rows)} 页节 / {sum(m['chars'] for m in manifest)} 字")
    print(f"     -> {mp.relative_to(ROOT)}, {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
