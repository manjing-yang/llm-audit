"""07 生成评估（RAGAS 0.4）：runs/{run_id}/generation.jsonl -> ragas.jsonl + metrics.json

四指标：Faithfulness / AnswerRelevancy / ContextPrecision / ContextRecall
- 评判 LLM：OpenAI 兼容 API，模型取 JUDGE_MODEL
- AnswerRelevancy 依赖 embedding：默认用本地 BGE 包装，无需额外 API embedding
- ContextPrecision / ContextRecall 需要 reference（golden set 的 ground_truth_answer）

用法：python src/07_eval_ragas.py [--config configs/XXX.yaml] [--limit 5]
"""
from __future__ import annotations

import asyncio
import json
import os

import budget
from common import (ROOT, base_parser, jsonl_read, jsonl_write, load_config,
                    run_dir, save_snapshot, set_seed)


class LocalBGEEmbedding:
    """按 ragas 0.4 的 BaseRagasEmbedding 接口包装本地 BGE，避免再申请 embedding API。"""
    from ragas.embeddings import BaseRagasEmbedding
    Base = BaseRagasEmbedding

    def __new__(cls, model_name, device="cpu"):
        class _Impl(cls.Base):
            def __init__(self):
                super().__init__()
                from sentence_transformers import SentenceTransformer
                self.model = SentenceTransformer(model_name, device=device)

            def embed_text(self, text, **kwargs):
                return self.model.encode([text], normalize_embeddings=True)[0].tolist()

            async def aembed_text(self, text, **kwargs):
                return self.embed_text(text, **kwargs)
        return _Impl()


async def eval_all(cfg, rows, metrics_objs, needed):
    """needed[qid] 给出该行还需计算的指标名，续跑模式下只包含缺失项。"""
    sem = asyncio.Semaphore(int(cfg["eval"]["batch_size"]))
    out = []
    aborted = {"v": False}

    async def one(r):
        async with sem:
            rec = {"qid": r["qid"], "qtype": r["qtype"]}
            if budget.FLAG.exists():
                return rec
            kwargs = {"user_input": r["question"], "response": r["answer"],
                      "retrieved_contexts": r["contexts"],
                      "reference": r.get("ground_truth_answer", "")}
            for name in needed[r["qid"]]:
                m = metrics_objs[name]
                try:
                    budget.guard(0.03)
                except budget.BudgetExceeded:
                    aborted["v"] = True
                    break
                try:
                    sig = m.ascore
                    import inspect
                    valid = set(inspect.signature(sig).parameters)
                    call = {k: v for k, v in kwargs.items() if k in valid}
                    res = await sig(**call)
                    rec[name] = float(getattr(res, "value", res))
                except Exception as e:
                    rec[name] = None
                    rec[name + "_error"] = str(e)[:200]
            return rec

    tasks = [one(r) for r in rows]
    for i, coro in enumerate(asyncio.as_completed(tasks), 1):
        rec = await coro
        out.append(rec)
        if i % 5 == 0 or i == len(rows):
            print(f"[07] 完成 {i}/{len(rows)} | {budget.status()}", flush=True)
    return out, aborted["v"]


def main():
    ap = base_parser("07 RAGAS 生成评估")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--resume", action="store_true",
                    help="续跑：只计算已有 ragas.jsonl 中缺失的行与缺失指标，不重复计费")
    args = ap.parse_args()
    cfg = load_config(args.config)
    set_seed(cfg["seed"])

    key = os.environ.get("OPENAI_API_KEY", "")
    if not key or "your-" in key or "sk-your" in key:
        raise SystemExit("[07] 缺少 OPENAI_API_KEY，RAGAS 评判 LLM 无法调用（生成评估阻塞）。")
    judge = os.environ.get("JUDGE_MODEL", "")
    if not judge or "${" in judge:
        raise SystemExit("[07] 缺少 JUDGE_MODEL，请在 .env 指定评判模型。")
    from openai import OpenAI
    from ragas.llms import llm_factory
    from ragas.metrics.collections import (AnswerRelevancy, ContextPrecision,
                                           ContextRecall, Faithfulness)
    budget.guard(0.03)
    client = OpenAI(api_key=key, base_url=os.environ.get("OPENAI_BASE_URL") or None,
                    timeout=90, max_retries=int(cfg["eval"]["max_retries"]),
                    http_client=budget.http_client(timeout=90))
    # ragas 0.4 默认 max_tokens=1024；Faithfulness 判定多条 statement 时结构化输出会被截断
    # （实测错误 The output is incomplete due to a max_tokens length limit），按官方建议调大
    judge_max_tokens = int(os.environ.get("JUDGE_MAX_TOKENS", "4096"))
    llm = llm_factory(judge, provider="openai", client=client, max_tokens=judge_max_tokens)
    emb = LocalBGEEmbedding(cfg["embedding"]["model"], cfg["embedding"]["device"])

    objs = {"faithfulness": Faithfulness(llm=llm),
            "answer_relevancy": AnswerRelevancy(llm=llm, embeddings=emb),
            "context_precision": ContextPrecision(llm=llm),
            "context_recall": ContextRecall(llm=llm)}

    d = run_dir(cfg)
    rows = jsonl_read(d / "generation.jsonl")
    if not rows:
        raise SystemExit("[07] 缺少 generation.jsonl，请先运行 05_generate.py")
    if args.limit and not args.resume:
        rows = rows[:args.limit]

    names = list(objs)
    rp = d / "ragas.jsonl"
    existing = {r["qid"]: r for r in jsonl_read(rp)} if (args.resume and rp.exists()) else {}
    pending, needed = [], {}
    for r in rows:
        cur = existing.get(r["qid"], {})
        miss = [n for n in names if not isinstance(cur.get(n), (int, float))]
        if miss:
            pending.append(r)
            needed[r["qid"]] = miss
    print(f"[07] {'续跑' if args.resume else '全量'}：需补 {len(pending)} 行 / "
          f"{sum(len(v) for v in needed.values())} 个指标；{budget.status()}", flush=True)
    if not pending:
        print("[07] 已有评判完整，无需调用 API")
        return

    out, aborted = asyncio.run(eval_all(cfg, pending, objs, needed))
    merged = dict(existing)
    for rec in out:
        base = dict(merged.get(rec["qid"], {"qid": rec["qid"], "qtype": rec["qtype"]}))
        for k in list(base):
            if k.endswith("_error") and k[:-6] in rec:
                del base[k]
        base.update(rec)
        merged[rec["qid"]] = base
    final = [merged[r["qid"]] for r in rows if r["qid"] in merged]
    jsonl_write(rp, final)
    summary = {}
    for n in names:
        vals = [r[n] for r in final if isinstance(r.get(n), (int, float))]
        summary[n] = round(sum(vals) / len(vals), 4) if vals else None
    th = cfg["eval"]["thresholds"]
    summary["pass_threshold"] = {n: (summary[n] >= th[n] if summary[n] is not None and n in th else None)
                                 for n in names}

    # 与 06 的检索指标合并，避免覆盖
    mp = d / "metrics.json"
    payload = json.loads(mp.read_text(encoding="utf-8")) if mp.exists() else {}
    payload.update({"run_id": cfg["run_id"], "ragas": summary,
                    "judge_model": judge, "judge_embedding": cfg["embedding"]["model"]})
    mp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    save_snapshot(cfg)
    print("[07] RAGAS 汇总：" + ", ".join(f"{k}={v}" for k, v in summary.items() if k != "pass_threshold"))
    print(f"     -> {(d / 'ragas.jsonl').relative_to(ROOT)}, metrics.json")
    if aborted:
        print(f"[07] 预算熔断，已合并保留 {len(final)} 行评判记录；{budget.status()}")
        raise SystemExit(2)


if __name__ == "__main__":
    main()
