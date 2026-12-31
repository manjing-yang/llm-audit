"""05 生成：runs/{run_id}/retrieval.jsonl -> runs/{run_id}/generation.jsonl

调用 OpenAI 兼容 API，按 src/prompt_template.txt 组装上下文，强制 [chunk_id] 引用与拒答。
消融 NOCITE：cite_instruction=false 时从模板中去掉引用与拒答条款，用于检验 Prompt 约束的贡献。

用法：python src/05_generate.py [--config configs/XXX.yaml] [--limit 5]
"""
from __future__ import annotations

import os
import re
import time

import budget
from common import (ROOT, base_parser, jsonl_read, jsonl_write, load_config,
                    path, run_dir, save_snapshot, set_seed)


def build_prompt(template: str, contexts, question: str, cite: bool, refusal: bool,
                 refusal_text: str) -> str:
    t = template
    if not cite:
        t = re.sub(r"^2\..*?\n", "", t, flags=re.M)
    if not refusal:
        t = re.sub(r"^3\..*?\n", "", t, flags=re.M)
    if not refusal:
        t = t.replace("不要猜测，不要编造来源编号。", "")
    blocks = []
    for i, c in enumerate(contexts, 1):
        head = f"[{c['chunk_id']}]（来源：{c.get('title','')} 第{c.get('page','')}页）"
        blocks.append(f"{head}\n{c['text']}")
    return t.replace("{contexts}", "\n\n".join(blocks) or "（无参考资料）").replace("{question}", question)


def main():
    ap = base_parser("05 生成（OpenAI 兼容 API）")
    ap.add_argument("--limit", type=int, default=0, help="只处理前 N 条，0 表示全部")
    args = ap.parse_args()
    cfg = load_config(args.config)
    set_seed(cfg["seed"])

    key = os.environ.get("OPENAI_API_KEY", "")
    if not key or "your-" in key or "sk-your" in key:
        raise SystemExit("[05] 缺少 OPENAI_API_KEY。请在 .env 中填入真实 API 凭据（生成端阻塞）。")
    base_url = os.environ.get("OPENAI_BASE_URL") or None
    from openai import OpenAI
    client = OpenAI(api_key=key, base_url=base_url, timeout=60,
                    max_retries=int(cfg["eval"]["max_retries"]),
                    http_client=budget.http_client(timeout=60))

    gc = cfg["generation"]
    template = path(cfg["paths"]["prompt_template"]).read_text(encoding="utf-8")
    d = run_dir(cfg)
    rows = jsonl_read(d / "retrieval.jsonl")
    if not rows:
        raise SystemExit("[05] 缺少 retrieval.jsonl，请先运行 04_retrieve.py")
    if args.limit:
        rows = rows[:args.limit]

    out = []
    stopped = False
    for n, r in enumerate(rows, 1):
        try:
            budget.guard(0.03)
        except budget.BudgetExceeded as e:
            print(f"[05] 预算熔断，保留已生成的 {len(out)} 条：{e}")
            stopped = True
            break
        prompt = build_prompt(template, r["contexts"], r["question"],
                              bool(gc["cite_instruction"]), bool(gc["refusal_instruction"]),
                              gc["refusal_text"])
        t0 = time.time()
        resp = client.chat.completions.create(
            model=gc["model"], messages=[{"role": "user", "content": prompt}],
            temperature=float(gc["temperature"]), max_tokens=int(gc["max_tokens"]))
        answer = resp.choices[0].message.content or ""
        out.append({
            "qid": r["qid"], "question": r["question"], "qtype": r["qtype"],
            "ground_truth_answer": r.get("ground_truth_answer", ""),
            "ground_truth_chunk_ids": r.get("ground_truth_chunk_ids", []),
            "retrieved_chunk_ids": r["retrieved_chunk_ids"],
            "contexts": [c["text"] for c in r["contexts"]],
            "answer": answer, "prompt": prompt, "model": gc["model"],
            "latency_ms": int((time.time() - t0) * 1000),
            "usage": getattr(resp, "usage", None).model_dump() if getattr(resp, "usage", None) else None,
        })
        print(f"[05] {n}/{len(rows)} {r['qid']} -> {answer[:70]}...", flush=True)
    save_snapshot(cfg)
    jsonl_write(d / "generation.jsonl", out)
    print(f"[05] 写入 {len(out)} 条 -> {(d / 'generation.jsonl').relative_to(ROOT)}；{budget.status()}")
    if stopped:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
