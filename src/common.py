"""公共工具：配置加载、消融覆盖、config_hash、随机种子、run 目录。

所有脚本共享同一套约定，保证 A4 可复现性：
- 配置来自 configs/base.yaml，可用 --config configs/{run_id}.yaml 深合并覆盖（只改一个字段）
- 每个 run 在 runs/{run_id}/ 下保存 config_snapshot.yaml 与 metrics.json
- metrics.json 必须带 run_id / config_hash / seed / timestamp
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

try:
    import yaml
except ImportError as e:
    raise SystemExit("缺少 PyYAML，请先安装依赖：" + str(e))


def load_dotenv():
    """加载 .env（不覆盖已有的真实环境变量）。文件不存在时静默跳过。"""
    p = ROOT / ".env"
    if not p.exists():
        return
    try:
        from dotenv import load_dotenv as _load
        _load(p, override=False)
    except ImportError:
        for line in p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip())


def _expand(value):
    """展开 ${ENV_VAR} 占位；未设置时保留原串，便于自检发现。"""
    if isinstance(value, str):
        return re.sub(r"\$\{(\w+)\}", lambda m: os.environ.get(m.group(1), m.group(0)), value)
    if isinstance(value, dict):
        return {k: _expand(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_expand(v) for v in value]
    return value


def deep_merge(base: dict, override: dict) -> dict:
    out = deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = deepcopy(v)
    return out


def load_config(config_path: str | None = None) -> dict:
    load_dotenv()
    base = yaml.safe_load((ROOT / "configs" / "base.yaml").read_text(encoding="utf-8"))
    cfg = deepcopy(base)
    if config_path:
        p = Path(config_path)
        if not p.is_absolute():
            p = ROOT / p
        if not p.exists():
            raise SystemExit(f"找不到消融配置：{p}")
        cfg = deep_merge(cfg, yaml.safe_load(p.read_text(encoding="utf-8")) or {})
    return _expand(cfg)


def config_hash(cfg: dict) -> str:
    blob = json.dumps(cfg, ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:12]


def set_seed(seed: int):
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import numpy as np
        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch
        torch.manual_seed(seed)
    except ImportError:
        pass


def path(rel: str) -> Path:
    p = Path(rel)
    return p if p.is_absolute() else ROOT / p


def run_dir(cfg: dict) -> Path:
    d = path(cfg["paths"]["runs"]) / cfg["run_id"]
    d.mkdir(parents=True, exist_ok=True)
    return d


def corpus_fingerprint(cfg: dict) -> str:
    """语料指纹：语料变了必须换索引，否则会命中陈旧向量（A5 真实性风险）。"""
    p = path(cfg["paths"]["chunks"])
    return hashlib.sha256(p.read_bytes()).hexdigest()[:10] if p.exists() else "nochunks"


def index_root(cfg: dict) -> Path:
    """索引分桶：chunk 配置 + embedding 配置 + 语料指纹决定目录。"""
    sig = json.dumps({"chunk": cfg["chunk"], "embedding": cfg["embedding"],
                      "corpus": corpus_fingerprint(cfg)},
                     ensure_ascii=False, sort_keys=True, default=str)
    bucket = hashlib.sha256(sig.encode("utf-8")).hexdigest()[:10]
    return path(cfg["paths"]["index_dir"]) / bucket


def save_snapshot(cfg: dict):
    d = run_dir(cfg)
    (d / "config_snapshot.yaml").write_text(
        yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )
    return d


def write_metrics(cfg: dict, metrics: dict, filename: str = "metrics.json"):
    payload = {
        "run_id": cfg["run_id"],
        "config_hash": config_hash(cfg),
        "seed": cfg["seed"],
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        **metrics,
    }
    p = run_dir(cfg) / filename
    p.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return p


def jsonl_write(p: Path, rows):
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return p


def jsonl_read(p: Path):
    if not p.exists():
        return []
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def base_parser(desc: str):
    ap = argparse.ArgumentParser(description=desc)
    ap.add_argument("--config", default=None, help="消融配置 configs/{run_id}.yaml；省略则用 B0")
    return ap
