"""13 把 reports/实验报告.md 渲染为可直接打印/提交 PDF 的 HTML（离线）

内容与 Markdown 版同源，避免两份报告数据不一致；同时校验图、表编号与引用覆盖。
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

from markdown_it import MarkdownIt

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"
SRC = REPORTS / "实验报告.md"
OUT = REPORTS / "实验报告.html"

CSS = """
@page { size: A4; margin: 2.1cm 2.0cm; }
* { box-sizing: border-box; }
body { font-family: "Noto Serif SC", "Source Han Serif SC", "SimSun", serif;
       color: #1f2937; font-size: 11.5pt; line-height: 1.8; max-width: 210mm;
       margin: 0 auto; padding: 24px 30px 60px; background: #fff; }
h1 { font-family: "Microsoft YaHei", "PingFang SC", sans-serif; font-size: 17pt;
     color: #24527a; border-bottom: 2px solid #24527a; padding-bottom: 6px;
     margin: 34px 0 14px; }
h2 { font-family: "Microsoft YaHei", sans-serif; font-size: 13.5pt; color: #24527a;
     margin: 22px 0 8px; }
h3 { font-size: 12pt; margin: 16px 0 6px; }
p { margin: 8px 0; text-align: justify; }
ul, ol { padding-left: 26px; }
li { margin: 4px 0; }
strong { color: #163c5c; }
code { font-family: Consolas, monospace; font-size: 9.5pt; background: #eef2f7;
       padding: 1px 5px; border-radius: 4px; color: #16425b; }
table { width: 100%; border-collapse: collapse; margin: 14px 0; font-size: 9.8pt; }
th, td { border: 1px solid #c9d3df; padding: 6px 8px; text-align: left; vertical-align: top; }
th { background: #e8f0f8; color: #24527a; font-weight: 600; }
tr:nth-child(even) td { background: #fafbfd; }
figure { margin: 18px 0; text-align: center; page-break-inside: avoid; }
figure img { max-width: 100%; height: auto; border: 1px solid #e3e8ef; }
figcaption { font-size: 9.5pt; color: #6b7280; margin-top: 8px; }
hr { border: 0; border-top: 1px solid #d6dde7; margin: 26px 0; }
blockquote { border-left: 3px solid #3a6f9f; background: #f7f9fc;
             margin: 12px 0; padding: 8px 14px; color: #4b5563; }
@media print { body { padding: 0; } h1 { page-break-after: avoid; }
               table, figure, tr { page-break-inside: avoid; } }
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(SRC), help="Markdown 源文件")
    ap.add_argument("--out", default=str(OUT), help="输出 HTML")
    args = ap.parse_args()
    src, out = Path(args.src), Path(args.out)
    if not src.is_absolute():
        src = ROOT / src
    if not out.is_absolute():
        out = ROOT / out
    text = src.read_text(encoding="utf-8")
    engine = MarkdownIt("gfm-like", {"html": True}).enable("table").disable("linkify")
    body = engine.render(text)

    def fig(m):
        src, alt = m.group(1), m.group(2)
        return (f'<figure><img src="{src}" alt="{alt}">'
                f'<figcaption>{alt}</figcaption></figure>')

    body = re.sub(r'<p><img src="([^"]+)" alt="([^"]*)"\s*/?>\s*</p>', fig, body)
    html = ("<!DOCTYPE html>\n<html lang=\"zh-CN\">\n<head>\n<meta charset=\"utf-8\">\n"
            "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">\n"
            "<title>选题二 · 检索质量约束下领域 RAG 系统的组件消融与评估</title>\n"
            f"<style>{CSS}</style>\n</head>\n<body>\n{body}\n</body>\n</html>\n")
    out.write_text(html, encoding="utf-8")

    # 一致性校验
    imgs = re.findall(r'<img src="([^"]+)"', html)
    missing = [p for p in imgs if not (REPORTS / p).exists()]
    figs = re.findall(r"图\s*(\d+-\d+)", html)
    tabs = re.findall(r"表\s*(\d+-\d+)", html)
    cites = sorted({int(x) for x in re.findall(r"\[(\d+)\]", text)})
    body_chars = len(re.sub(r"[\s#*|>`\-\[\]]", "", text))
    print(f"[13] -> {out.relative_to(ROOT)}")
    print(f"  正文字符数（去标记/空白）≈ {body_chars}")
    print(f"  图编号 {sorted(set(figs))}；表编号 {sorted(set(tabs))}")
    print(f"  图片 {len(imgs)} 张，缺失 {missing or '无'}")
    print(f"  引用编号 {cites}")
    assert not missing, "存在缺失图片"
    assert len(imgs) == 5, "图数量不符"


if __name__ == "__main__":
    main()
