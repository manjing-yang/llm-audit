"""03 向量化与索引：data/chunks.jsonl -> NumPy 精确内积索引 + BM25 索引 + 元数据

- embedding: BAAI/bge-small-zh-v1.5（CPU，归一化向量，内积等价于 cosine）
- 本机 Smart App Control 阻止 faiss 的未签名 DLL，改用等价的 NumPy 穷举内积（IndexFlatIP 本质相同）
- 目录按「chunk 配置 + embedding 配置」的哈希分桶，避免不同 chunk_size 的消融互相覆盖
- BM25 使用 jieba 中文分词

用法：python src/03_embed_index.py [--config configs/XXX.yaml] [--force]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import time

import numpy as np

from common import ROOT, base_parser, index_root, jsonl_read, jsonl_write, load_config, path, set_seed

MIRROR_NOTE = "若下载超时，设 HF_ENDPOINT=https://hf-mirror.com 后重试"


def main():
    ap = base_parser("03 向量化与索引")
    ap.add_argument("--force", action="store_true", help="忽略已有索引，强制重建")
    args = ap.parse_args()
    cfg = load_config(args.config)
    set_seed(cfg["seed"])

    chunks = jsonl_read(path(cfg["paths"]["chunks"]))
    if not chunks:
        raise SystemExit(f"[03] 缺少 {cfg['paths']['chunks']}，请先运行 02_chunk.py")
    root = index_root(cfg)
    root.mkdir(parents=True, exist_ok=True)
    done = root / "vectors.npy"
    if done.exists() and not args.force:
        # 双保险：确认索引与当前 chunks 一一对应，避免陈旧索引被复用
        old_meta = jsonl_read(root / "meta.jsonl")
        cur_ids = [c["chunk_id"] for c in chunks]
        old_ids = [m["chunk_id"] for m in old_meta]
        if old_ids == cur_ids and np.load(done).shape[0] == len(cur_ids):
            print(f"[03] 索引已存在且与当前语料一致，跳过（--force 可重建）：{root.relative_to(ROOT)}")
            return
        print(f"[03] 发现陈旧索引（{len(old_ids)} vs {len(cur_ids)} chunks），自动重建。")

    ec = cfg["embedding"]
    from sentence_transformers import SentenceTransformer
    print(f"[03] 加载 embedding：{ec['model']}（{MIRROR_NOTE}）", flush=True)
    model = SentenceTransformer(ec["model"], device=ec["device"])
    dim = model.get_sentence_embedding_dimension()
    if dim != int(ec["dim"]):
        print(f"[03][WARN] 配置 dim={ec['dim']}，模型实际 {dim}；以实际值为准，请同步 configs/base.yaml")

    texts = [c["text"] for c in chunks]
    t = time.time()
    vec = model.encode(texts, batch_size=int(ec["batch_size"]),
                       normalize_embeddings=bool(ec["normalize_embeddings"]),
                       show_progress_bar=True, convert_to_numpy=True).astype("float32")
    print(f"[03] 编码 {len(texts)} chunks，{vec.shape}，耗时 {time.time()-t:.1f}s")

    if cfg["index"]["factory"] != "numpy_exact_ip":
        raise SystemExit(f"[03] 暂只支持 numpy_exact_ip，收到 {cfg['index']['factory']}")
    if ec["similarity"] == "cosine" and not ec["normalize_embeddings"]:
        vec /= (np.linalg.norm(vec, axis=1, keepdims=True) + 1e-12)
    np.save(done, vec)  # float32, (n_chunks, dim)，行顺序与 meta.jsonl 的 i 一致
    jsonl_write(root / "meta.jsonl", [
        {"i": i, "chunk_id": c["chunk_id"], "doc_id": c["doc_id"],
         "page": c["page"], "title": c["title"], "text": c["text"]}
        for i, c in enumerate(chunks)
    ])

    # BM25 索引（中文分词）
    import jieba
    corpus = [list(jieba.cut(c["text"])) for c in chunks]
    from rank_bm25 import BM25Okapi
    bm = cfg["retrieval"]["bm25"]
    bm25 = BM25Okapi(corpus, k1=float(bm["k1"]), b=float(bm["b"]))
    with (root / "bm25.pkl").open("wb") as f:
        pickle.dump({"bm25": bm25, "chunk_ids": [c["chunk_id"] for c in chunks]}, f)

    (root / "index_info.json").write_text(json.dumps({
        "embedding_model": ec["model"], "dim": int(vec.shape[1]), "n_vectors": int(vec.shape[0]),
        "factory": cfg["index"]["factory"], "chunk_size": cfg["chunk"]["chunk_size"],
        "index_note": "Smart App Control 阻止 faiss 未签名 DLL，改用等价的 NumPy 穷举内积精确检索",
        "bucket": root.name, "seed": cfg["seed"],
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[03] 完成 -> {root.relative_to(ROOT)} (vectors.npy / meta.jsonl / bm25.pkl / index_info.json)")


if __name__ == "__main__":
    main()
