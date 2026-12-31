"""环境自检：只读，不联网、不安装、不调用 API。

用法（在项目根目录）：
    python src/00_check_env.py

检查项：Python 版本 / 依赖包版本 / CPU 与 CUDA 状态 / HF 模型缓存 /
        .env 变量 / base.yaml 可加载 / 数据文件与 golden set 格式。
"""
import importlib.util
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OK, WARN, FAIL = "OK  ", "WARN", "FAIL"
issues = []


def report(status, label, detail=""):
    print(f"[{status}] {label}" + (f"  -> {detail}" if detail else ""))
    if status == FAIL:
        issues.append(label)


def pkg_version(name):
    spec = importlib.util.find_spec(name)
    if spec is None:
        return None
    try:
        from importlib.metadata import version
        return version(name.replace("_", "-"))
    except Exception:
        try:
            from importlib.metadata import version
            return version(name)
        except Exception:
            return "installed"


print("=" * 68)
print("领域 RAG 实验 · 本机环境自检")
print("=" * 68)

# 1. Python
v = sys.version_info
py_ok = (3, 10) <= (v.major, v.minor) < (3, 15)
report(OK if py_ok else FAIL, f"Python {v.major}.{v.minor}.{v.micro}", sys.executable)
if ".venv" not in sys.prefix.replace("\\", "/").lower():
    report(WARN, "虚拟环境", f"当前 {sys.prefix}；建议先激活 .venv 再运行")

# 2. 依赖
needed = ["torch", "transformers", "sentence_transformers", "faiss", "rank_bm25",
          "numpy", "pandas", "jieba", "fitz", "pdfplumber", "openai", "ragas",
          "datasets", "yaml", "dotenv"]
print("-" * 68)
for m in needed:
    ver = pkg_version(m)
    report(OK if ver else FAIL, f"依赖 {m}", ver or "未安装")

# 3. 计算设备
try:
    import torch
    cuda = torch.cuda.is_available()
    report(OK, "torch 设备", "CPU" if not cuda else f"CUDA ({torch.cuda.get_device_name(0)})")
except Exception as e:
    report(WARN, "torch 设备", f"无法检查：{e}")

# 4. HF 缓存与镜像
hf_cache = os.environ.get("HF_HUB_CACHE") or str(Path.home() / ".cache" / "huggingface")
endpoint = os.environ.get("HF_ENDPOINT", "(未设置，走 huggingface.co)")
report(OK, "HF_ENDPOINT", endpoint)
report(OK if Path(hf_cache).exists() else WARN, "HF_HUB_CACHE", hf_cache)
hub = Path(hf_cache) / "hub"
for model in ["models--BAAI--bge-small-zh-v1.5", "models--BAAI--bge-reranker-base"]:
    report(OK if (hub / model).exists() else WARN,
           f"模型缓存 {model.replace('models--', '')}",
           "已缓存" if (hub / model).exists() else "首次运行时下载")

# 5. .env 变量
print("-" * 68)
env_file = ROOT / ".env"
report(OK if env_file.exists() else WARN, ".env", "存在" if env_file.exists() else "尚未从 .env.example 复制")
for key in ["OPENAI_API_KEY", "OPENAI_BASE_URL", "GEN_MODEL", "JUDGE_MODEL", "JUDGE_EMBEDDING"]:
    val = os.environ.get(key, "")
    if val and "your-" not in val and "sk-your" not in val:
        report(OK, f"环境变量 {key}", "已配置")
    elif env_file.exists():
        text = env_file.read_text(encoding="utf-8")
        line = next((l for l in text.splitlines() if l.startswith(key + "=")), "")
        raw = line.split("=", 1)[-1] if line else ""
        filled = bool(raw) and "your-" not in raw and "sk-your" not in raw
        report(OK if filled else FAIL, f"环境变量 {key}", "已在 .env 配置" if filled else "仍为模板占位值")
    else:
        report(WARN, f"环境变量 {key}", "未检查（无 .env）")

# 6. 配置
cfg = ROOT / "configs" / "base.yaml"
try:
    import yaml
    data = yaml.safe_load(cfg.read_text(encoding="utf-8"))
    report(OK, "configs/base.yaml", f"run_id={data.get('run_id')}, chunk_size={data.get('chunk', {}).get('chunk_size')}")
except Exception as e:
    report(FAIL, "configs/base.yaml", str(e))

# 7. 数据文件
print("-" * 68)
for rel in ["data/manifest.csv", "data/chunks.jsonl", "data/golden.jsonl", "src/prompt_template.txt"]:
    p = ROOT / rel
    report(OK if p.exists() else WARN, rel, "存在" if p.exists() else "待生成（流程阶段 1–3）")

golden = ROOT / "data" / "golden.jsonl"
if golden.exists():
    rows = [json.loads(l) for l in golden.read_text(encoding="utf-8").splitlines() if l.strip()]
    fields = {"question", "ground_truth_answer", "ground_truth_chunk_ids", "qtype"}
    missing = [i for i, r in enumerate(rows) if not fields.issubset(r)]
    types = {r.get("qtype") for r in rows}
    report(OK if not missing else FAIL, "golden.jsonl 字段", f"{len(rows)} 条，缺字段行 {missing[:5]}")
    report(OK if {"fact", "multihop", "unanswerable"}.issubset(types) else WARN,
           "golden.jsonl qtype 覆盖", ", ".join(sorted(str(t) for t in types)))

print("=" * 68)
if issues:
    print(f"未通过 {len(issues)} 项：" + "、".join(issues[:8]))
    print("按 README.md 第 3 节补齐后再进入流程阶段 1。")
    sys.exit(1)
print("依赖与环境就绪。可以开始收集语料、构造 golden set（流程阶段 1）。")
