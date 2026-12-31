"""08 消融编排：生成单变量配置 -> 串行执行链路 -> 汇总指标表

每个 run 只覆盖 configs/base.yaml 的一个字段，并保存 configs/{run_id}.yaml 快照。
--through 6 只跑不依赖 API 的 02/03/04/06；--through 7 额外跑生成与 RAGAS。

用法：
  python src/08_ablation.py --runs B0,CHUNK256,CHUNK1024,BM25,HYBRID,RERANK --through 6
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys

import yaml

from common import ROOT, load_config, path

# run_id -> 覆盖字段（严格单变量）
VARIANTS = {
    "B0": {},
    "CHUNK256": {"chunk": {"chunk_size": 256, "chunk_overlap": 32}},
    "CHUNK1024": {"chunk": {"chunk_size": 1024, "chunk_overlap": 128}},
    "K3": {"retrieval": {"final_top_k": 3}},
    "K10": {"retrieval": {"final_top_k": 10}},
    "BM25": {"retrieval": {"dense": False, "sparse": True}},
    "HYBRID": {"retrieval": {"sparse": True, "hybrid": True}},
    "RERANK": {"rerank": {"enabled": True}},
    "NOCITE": {"generation": {"cite_instruction": False, "refusal_instruction": False}},
}


def make_config(run_id, override):
    cfg = load_config()
    def merge(a, b):
        for k, v in b.items():
            if isinstance(v, dict):
                merge(a.setdefault(k, {}), v)
            else:
                a[k] = v
    merge(cfg, {"run_id": run_id, **override})
    p = ROOT / "configs" / f"{run_id}.yaml"
    # 只写差异，运行时由 common.load_config 深合并到 base
    p.write_text(yaml.safe_dump({"run_id": run_id, **override}, allow_unicode=True, sort_keys=False),
                 encoding="utf-8")
    return p


def run_step(script, cfg_path, extra=None):
    cmd = [sys.executable, str(ROOT / "src" / script), "--config", str(cfg_path)] + (extra or [])
    print("  $", " ".join(cmd[1:]), flush=True)
    r = subprocess.run(cmd, cwd=str(ROOT))
    if r.returncode != 0:
        raise SystemExit(f"[08] {script} 失败（退出码 {r.returncode}），中止后续 run。")


def main():
    ap = argparse.ArgumentParser(description="08 消融编排")
    ap.add_argument("--runs", default="B0,CHUNK256,CHUNK1024,BM25,HYBRID,RERANK")
    ap.add_argument("--through", type=int, default=6, choices=[4, 6, 7],
                    help="4=只到检索；6=含检索评估（不需 API）；7=含生成与 RAGAS（需 API）")
    ap.add_argument("--summary", default="reports/ablation_summary.csv")
    ap.add_argument("--summary-only", action="store_true", help="不重跑实验，只汇总 runs/*/metrics.json")
    args = ap.parse_args()

    runs = [r.strip() for r in args.runs.split(",") if r.strip()]
    for r in runs:
        if r not in VARIANTS:
            raise SystemExit(f"[08] 未知 run_id={r}，可选 {list(VARIANTS)}")
    if args.summary_only:
        runs = [d.name for d in sorted(path("runs").iterdir())
                if d.is_dir() and (d / "metrics.json").exists() and d.name in VARIANTS]
    cfgs = {r: make_config(r, VARIANTS[r]) for r in runs}

    for r in ([] if args.summary_only else runs):
        print(f"\n=== {r} ===", flush=True)
        cp = cfgs[r]
        run_step("02_chunk.py", cp)
        # chunk_size 改变会让 chunk_id 失效，必须重展开 gold 后再检索，否则各组不可比
        run_step("finalize_gold.py", cp)
        run_step("03_embed_index.py", cp)
        run_step("04_retrieve.py", cp)
        if args.through >= 6:
            run_step("06_eval_retrieval.py", cp)
        if args.through >= 7:
            run_step("05_generate.py", cp)
            run_step("07_eval_ragas.py", cp)

    # 汇总
    rows = []
    for r in runs:
        mp = path("runs") / r / "metrics.json"
        if not mp.exists():
            continue
        m = json.loads(mp.read_text(encoding="utf-8"))
        ret = m.get("retrieval", {})
        rag = m.get("ragas", {})
        rows.append({"run_id": r, "config_hash": m.get("config_hash", ""),
                     "chunk_size": VARIANTS[r].get("chunk", {}).get("chunk_size", 512),
                     "mode": ("hybrid" if VARIANTS[r].get("retrieval", {}).get("hybrid")
                              else "bm25" if VARIANTS[r].get("retrieval", {}).get("sparse") else "dense"),
                     "rerank": bool(VARIANTS[r].get("rerank", {}).get("enabled", False)),
                     "recall@5": ret.get("recall@5"), "mrr": ret.get("mrr"),
                     "ndcg@5": ret.get("ndcg@5"), "hit@final": ret.get("hit@final"),
                     "faithfulness": rag.get("faithfulness"),
                     "answer_relevancy": rag.get("answer_relevancy"),
                     "context_precision": rag.get("context_precision"),
                     "context_recall": rag.get("context_recall")})
    out = path(args.summary)
    out.parent.mkdir(parents=True, exist_ok=True)
    if rows:
        with out.open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    print(f"\n[08] 完成 {len(runs)} 个 run -> {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
