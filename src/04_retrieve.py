"""04 检索：golden set 的查询 -> runs/{run_id}/retrieval.jsonl

支持 dense / sparse(BM25) / hybrid(RRF) 三路，以及可选 cross-encoder rerank。
结果记录每一路排名与最终 contexts，供 06 计算 Recall@k / MRR / nDCG 和 05 生成使用。

用法：
  python src/04_retrieve.py [--config configs/XXX.yaml] [--golden data/golden.jsonl]
"""
from __future__ import annotations

import json
import pickle
import time

import numpy as np

from common import (ROOT, base_parser, index_root, jsonl_read, jsonl_write,
                    load_config, run_dir, save_snapshot, set_seed)


def rrf(rank_lists, k=60, top_n=20):
    """Reciprocal Rank Fusion：按 1/(k+rank) 累加各路分数。"""
    score = {}
    for lst in rank_lists:
        for rank, cid in enumerate(lst, start=1):
            score[cid] = score.get(cid, 0.0) + 1.0 / (k + rank)
    return [cid for cid, _ in sorted(score.items(), key=lambda x: -x[1])][:top_n]


def main():
    ap = base_parser("04 检索（dense / sparse / hybrid / rerank）")
    ap.add_argument("--golden", default=None, help="查询文件，默认取 cfg.paths.golden")
    args = ap.parse_args()
    cfg = load_config(args.config)
    set_seed(cfg["seed"])

    gpath = ROOT / args.golden if args.golden else ROOT / cfg["paths"]["golden"]
    golden = jsonl_read(gpath)
    if not golden:
        raise SystemExit(f"[04] 缺少查询集 {gpath}。请先构造 golden set（含 question / ground_truth_chunk_ids）。")

    root = index_root(cfg)
    if not (root / "vectors.npy").exists():
        raise SystemExit(f"[04] 缺少索引 {root}，请先运行 03_embed_index.py（同一 config）")
    V = np.load(root / "vectors.npy")  # (n_chunks, dim)，与 meta.jsonl 的 i 对齐
    meta = jsonl_read(root / "meta.jsonl")
    by_id = {m["chunk_id"]: m for m in meta}
    id_by_i = {m["i"]: m["chunk_id"] for m in meta}

    rc = cfg["retrieval"]
    ec = cfg["embedding"]
    mode = "hybrid" if rc["hybrid"] else ("sparse" if rc["sparse"] else "dense")
    need_dense = rc["dense"] or rc["hybrid"] or not rc["sparse"]
    need_sparse = rc["sparse"] or rc["hybrid"]

    st_model = None
    if need_dense:
        from sentence_transformers import SentenceTransformer
        st_model = SentenceTransformer(ec["model"], device=ec["device"])
    bm25 = None
    bm_ids = None
    if need_sparse:
        with (root / "bm25.pkl").open("rb") as f:
            d = pickle.load(f)
            bm25, bm_ids = d["bm25"], d["chunk_ids"]
        import jieba
    reranker = None
    if cfg["rerank"]["enabled"]:
        from sentence_transformers import CrossEncoder
        reranker = CrossEncoder(cfg["rerank"]["model"], max_length=512, device=cfg["rerank"]["device"])

    questions = [g["question"] for g in golden]
    dense_rank, sparse_rank = {}, {}
    if need_dense:
        qprefix = ec.get("query_instruction", "") or ""
        qv = st_model.encode([qprefix + q for q in questions],
                             batch_size=int(ec["batch_size"]),
                             normalize_embeddings=bool(ec["normalize_embeddings"]),
                             convert_to_numpy=True, show_progress_bar=False).astype("float32")
        sim = qv @ V.T  # 精确内积，等价于 IndexFlatIP
        k = min(int(rc["recall_top_k"]), sim.shape[1])
        cand_idx = np.argpartition(-sim, k - 1, axis=1)[:, :k] if k < sim.shape[1] \
            else np.argsort(-sim, axis=1)[:, :k]
        for q, row, ii in zip(questions, sim, cand_idx):
            order = ii[np.argsort(-row[ii])]
            dense_rank[q] = [(id_by_i[int(i)], float(row[int(i)])) for i in order if int(i) in id_by_i]
    if need_sparse:
        for q in questions:
            toks = list(jieba.cut(q))
            sc = bm25.get_scores(toks)
            order = np.argsort(-sc)[:int(rc["recall_top_k"])]
            sparse_rank[q] = [(bm_ids[int(i)], float(sc[int(i)])) for i in order]

    out = []
    t0 = time.time()
    for g in golden:
        q = g["question"]
        dlist = [c for c, _ in dense_rank.get(q, [])]
        slist = [c for c, _ in sparse_rank.get(q, [])]
        if mode == "hybrid":
            cand = rrf([dlist, slist], k=int(rc["rrf_k"]), top_n=int(rc["recall_top_k"]))
        elif mode == "sparse":
            cand = slist[:int(rc["recall_top_k"])]
        else:
            cand = dlist[:int(rc["recall_top_k"])]

        ranked = cand[:int(cfg["rerank"]["window"])] if reranker else cand
        if reranker:
            pairs = [(q, by_id[c]["text"]) for c in ranked]
            sc = reranker.predict(pairs, show_progress_bar=False)
            ranked = [c for c, _ in sorted(zip(ranked, sc), key=lambda x: -float(x[1]))]
        final = ranked[:int(rc["final_top_k"])] if reranker else ranked[:int(rc["final_top_k"])]

        out.append({
            "qid": g.get("qid", f"Q{len(out):03d}"), "question": q, "qtype": g.get("qtype", "fact"),
            "ground_truth_answer": g.get("ground_truth_answer", ""),
            "ground_truth_chunk_ids": g.get("ground_truth_chunk_ids", []),
            "mode": mode, "rerank": bool(reranker),
            "dense_rank": dlist, "sparse_rank": slist, "candidate_rank": cand,
            "retrieved_chunk_ids": final,
            "contexts": [{"chunk_id": c, "doc_id": by_id[c]["doc_id"],
                          "page": by_id[c]["page"], "title": by_id[c]["title"],
                          "text": by_id[c]["text"]} for c in final if c in by_id],
        })

    d = run_dir(cfg)
    save_snapshot(cfg)
    jsonl_write(d / "retrieval.jsonl", out)
    (d / "retrieval_info.json").write_text(json.dumps({
        "run_id": cfg["run_id"], "mode": mode, "rerank": bool(reranker),
        "recall_top_k": rc["recall_top_k"], "final_top_k": rc["final_top_k"],
        "rrf_k": rc["rrf_k"], "n_queries": len(out),
        "elapsed_s": round(time.time() - t0, 2),
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[04] {mode} rerank={bool(reranker)} -> {len(out)} 条查询, {time.time()-t0:.1f}s")
    print(f"     -> {(d / 'retrieval.jsonl').relative_to(ROOT)}")


if __name__ == "__main__":
    main()
