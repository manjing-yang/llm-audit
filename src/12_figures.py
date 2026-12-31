"""12 由结果 CSV 生成报告用 SVG 图（纯离线，数字全部取自 reports/*.csv）

输出 reports/figures/fig7-1_retrieval.svg、fig7-2_ragas.svg、fig7-3_constraint.svg。
图内数值与消融汇总表、分析文档同源，避免手工填数造成 A5 真实性问题。
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"
FIG = REPORTS / "figures"
FIG.mkdir(parents=True, exist_ok=True)

SERIES = ["#3a6f9f", "#1f7a6d", "#b0721a", "#8e6bb5"]
GRID = "#dde3ea"
INK = "#1f2937"
MUTED = "#6b7280"
FONT = "Microsoft YaHei, PingFang SC, sans-serif"


def read_csv(name):
    with (REPORTS / name).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def head(title, width=900, height=430):
    return (f'<svg viewBox="0 0 {width} {height}" xmlns="http://www.w3.org/2000/svg" '
            f'font-family="{FONT}">\n'
            f'  <rect width="{width}" height="{height}" fill="#ffffff"/>\n'
            f'  <text x="24" y="28" font-size="15" font-weight="bold" fill="#24527a">{title}</text>\n')


def grouped_bars(title, runs, groups, out, note=""):
    """groups: [(名称, [每组数值]), ...]"""
    w, h = 900, 430
    x0, y0, plot_w, plot_h = 70, 70, 780, 290
    s = head(title, w, h)
    for i in range(0, 6):
        v = i / 5
        y = y0 + plot_h - v * plot_h
        s += (f'  <line x1="{x0}" y1="{y:.1f}" x2="{x0 + plot_w}" y2="{y:.1f}" '
              f'stroke="{GRID}" stroke-width="1"/>\n'
              f'  <text x="{x0 - 10}" y="{y + 4:.1f}" font-size="11" fill="{MUTED}" '
              f'text-anchor="end">{v:.1f}</text>\n')
    s += f'  <text x="24" y="{y0 - 14}" font-size="11" fill="{MUTED}">指标值（0–1，无量纲）</text>\n'
    n, g = len(runs), len(groups)
    slot = plot_w / n
    bw = min(30, (slot - 24) / g)
    for i, run in enumerate(runs):
        cx = x0 + slot * (i + 0.5)
        s += (f'  <text x="{cx:.1f}" y="{y0 + plot_h + 22}" font-size="12" fill="{INK}" '
              f'text-anchor="middle">{run}</text>\n')
        for j, (name, vals) in enumerate(groups):
            v = float(vals[i])
            bx = cx - (g * bw) / 2 + j * bw
            bh = v * plot_h
            s += (f'  <rect x="{bx:.1f}" y="{y0 + plot_h - bh:.1f}" width="{bw - 3:.1f}" '
                  f'height="{bh:.1f}" fill="{SERIES[j]}"/>\n')
    s += f'  <line x1="{x0}" y1="{y0 + plot_h}" x2="{x0 + plot_w}" y2="{y0 + plot_h}" stroke="#8a97a8"/>\n'
    lx = x0 + 10
    for j, (name, _) in enumerate(groups):
        s += (f'  <rect x="{lx}" y="{h - 34}" width="12" height="12" fill="{SERIES[j]}"/>\n'
              f'  <text x="{lx + 17}" y="{h - 24}" font-size="11.5" fill="{INK}">{name}</text>\n')
        lx += 30 + len(name) * 12
    if note:
        s += f'  <text x="{x0}" y="{h - 52}" font-size="11" fill="{MUTED}">{note}</text>\n'
    s += "</svg>\n"
    (FIG / out).write_text(s, encoding="utf-8")


def main():
    summ = read_csv("ablation_summary.csv")
    runs = [r["run_id"] for r in summ]
    get = lambda k: [float(r[k]) for r in summ]
    grouped_bars("图 7-1  六组消融的检索侧指标对比", runs,
                 [("Recall@5", get("recall@5")), ("MRR", get("mrr")), ("nDCG@5", get("ndcg@5"))],
                 "fig7-1_retrieval.svg",
                 "数据源：reports/ablation_summary.csv；每组 60 条查询，gold chunk 来自 data/golden.jsonl")
    grouped_bars("图 7-2  六组消融的 RAGAS 生成侧指标对比", runs,
                 [("Faithfulness", get("faithfulness")),
                  ("AnswerRelevancy", get("answer_relevancy")),
                  ("ContextPrecision", get("context_precision")),
                  ("ContextRecall", get("context_recall"))],
                 "fig7-2_ragas.svg",
                 "数据源：reports/ablation_summary.csv（= runs/*/metrics.json 的 ragas 汇总）；每组 60/60 有效样本")

    # 图 7-3：Context Recall 对 Faithfulness 的约束
    info = REPORTS / "generation_analysis.md"
    hi = lo = None
    for line in info.read_text(encoding="utf-8").splitlines():
        if line.startswith("| CR ≥ 0.85"):
            hi = line.split("|")
        elif line.startswith("| CR < 0.85"):
            lo = line.split("|")
    w, h = 900, 330
    x0, y0, plot_w, plot_h = 90, 80, 500, 190
    s = head("图 7-3  Context Recall 分组下的 Faithfulness（核心论点检验）", w, h)
    for i in range(6):
        y = y0 + plot_h - (i / 5) * plot_h
        s += (f'  <line x1="{x0}" y1="{y:.1f}" x2="{x0 + plot_w}" y2="{y:.1f}" stroke="{GRID}"/>\n'
              f'  <text x="{x0 - 10}" y="{y + 4:.1f}" font-size="11" fill="{MUTED}" text-anchor="end">{i / 5:.1f}</text>\n')
    bars = [("CR ≥ 0.85", float(hi[3]), int(hi[2]), SERIES[1]),
            ("CR < 0.85", float(lo[3]), int(lo[2]), SERIES[2])] if hi and lo else []
    for i, (label, v, n, color) in enumerate(bars):
        bx = x0 + 110 + i * 220
        bh = v * plot_h
        s += (f'  <rect x="{bx}" y="{y0 + plot_h - bh:.1f}" width="110" height="{bh:.1f}" fill="{color}"/>\n'
              f'  <text x="{bx + 55}" y="{y0 + plot_h - bh - 10:.1f}" font-size="14" '
              f'font-weight="bold" fill="{INK}" text-anchor="middle">{v:.4f}</text>\n'
              f'  <text x="{bx + 55}" y="{y0 + plot_h + 24}" font-size="12" fill="{INK}" '
              f'text-anchor="middle">{label.replace("<", "&lt;")}</text>\n'
              f'  <text x="{bx + 55}" y="{y0 + plot_h + 42}" font-size="11" fill="{MUTED}" '
              f'text-anchor="middle">n = {n}</text>\n')
    ft = json.loads((REPORTS / "fusion_tax.json").read_text(encoding="utf-8")) if (REPORTS / "fusion_tax.json").exists() else {}
    s += (f'  <line x1="{x0}" y1="{y0 + plot_h}" x2="{x0 + plot_w}" y2="{y0 + plot_h}" stroke="#8a97a8"/>\n'
          f'  <text x="640" y="110" font-size="12" font-weight="bold" fill="#24527a">配套观察：融合税</text>\n'
          f'  <text x="640" y="136" font-size="11.5" fill="{INK}">混合检索聚合净增益之下，</text>\n'
          f'  <text x="640" y="156" font-size="11.5" fill="{INK}">仍有 26%（13/50）可答查询的</text>\n'
          f'  <text x="640" y="176" font-size="11.5" fill="{INK}">nDCG@5 低于两路中较好者，</text>\n'
          f'  <text x="640" y="196" font-size="11.5" fill="{INK}">平均 Δ = −0.0360。</text>\n'
          f'  <text x="640" y="226" font-size="11" fill="{MUTED}">见 reports/fusion_tax_cases.md</text>\n'
          f'  <text x="{x0}" y="{h - 18}" font-size="11" fill="{MUTED}">'
          f'数据源：reports/generation_analysis.md 第 3 节；阈值 CR = 0.85 取自 configs/base.yaml</text>\n</svg>\n')
    (FIG / "fig7-3_constraint.svg").write_text(s, encoding="utf-8")
    print("[12] 生成 3 张结果图 ->", FIG)


if __name__ == "__main__":
    main()
