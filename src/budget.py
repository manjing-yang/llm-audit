"""预算守卫：按 DeepSeek 实际返回的 usage 精确记账，超过上限立即熔断。

- 账本 runs/budget_ledger.jsonl 逐次记录 prompt/completion/cache_hit token 与费用
- 单价按 DeepSeek 官方分时价（人民币/百万 token），自动判断高峰/空闲时段
- 通过 httpx response hook 拦截所有 API 响应，05 生成端与 07 RAGAS 评判端共用
- guard() 在每次调用前检查；触发后写 runs/BUDGET_EXCEEDED.flag 并抛异常中止编排

环境变量 BUDGET_LIMIT_CNY 可覆盖上限，默认 4.0 元。
"""
from __future__ import annotations

import json
import os
import threading
from datetime import datetime, timedelta, timezone

import httpx

ROOT = __import__("pathlib").Path(__file__).resolve().parent.parent
LEDGER = ROOT / "runs" / "budget_ledger.jsonl"
FLAG = ROOT / "runs" / "BUDGET_EXCEEDED.flag"
LIMIT = float(os.environ.get("BUDGET_LIMIT_CNY", "4.0"))

# 元 / 百万 token: (输入缓存未命中, 输入缓存命中, 输出)
PRICES = {
    "deepseek-flash": {"offpeak": (1.0, 0.02, 4.0), "peak": (2.0, 0.04, 8.0)},
    "deepseek-v4-flash": {"offpeak": (1.0, 0.02, 4.0), "peak": (2.0, 0.04, 8.0)},
    "deepseek-v4-pro": {"offpeak": (4.5, 0.15, 13.5), "peak": (9.0, 0.30, 27.0)},
}
DEFAULT_PRICE = PRICES["deepseek-flash"]
CN_TZ = timezone(timedelta(hours=8))
_lock = threading.Lock()


class BudgetExceeded(RuntimeError):
    """预算耗尽，停止后续所有 API 调用。"""


def is_peak(ts: datetime) -> bool:
    """北京时间周一至周五 9:00-12:00、14:00-18:00 为高峰；周末与节假日按空闲计。"""
    local = ts.astimezone(CN_TZ)
    if local.weekday() >= 5:
        return False
    h = local.hour + local.minute / 60
    return (9 <= h < 12) or (14 <= h < 18)


def price(model: str, ts: datetime):
    p = PRICES.get(model, DEFAULT_PRICE)
    return p["peak"] if is_peak(ts) else p["offpeak"]


def cost_of(usage: dict, model: str, ts: datetime) -> tuple:
    pt = int(usage.get("prompt_tokens") or 0)
    ct = int(usage.get("completion_tokens") or 0)
    details = usage.get("prompt_tokens_details") or {}
    hit = int(usage.get("prompt_cache_hit_tokens") or details.get("cached_tokens") or 0)
    hit = min(hit, pt)
    miss = pt - hit
    pm, ph, po = price(model, ts)
    return (miss * pm + hit * ph + ct * po) / 1e6, hit, miss, ct


def _spent_unlocked() -> float:
    if not LEDGER.exists():
        return 0.0
    total = 0.0
    for line in LEDGER.read_text(encoding="utf-8").splitlines():
        if line.strip():
            total += float(json.loads(line)["cost_cny"])
    return total


def spent() -> float:
    with _lock:
        return _spent_unlocked()


def append_usage(usage: dict, model: str) -> float:
    ts = datetime.now(timezone.utc)
    cost, hit, miss, ct = cost_of(usage, model, ts)
    with _lock:
        row = {"ts": ts.isoformat(timespec="seconds"), "model": model,
               "peak": is_peak(ts), "prompt_tokens": miss + hit,
               "cache_hit_tokens": hit, "cache_miss_tokens": miss,
               "completion_tokens": ct, "cost_cny": round(cost, 8)}
        LEDGER.parent.mkdir(parents=True, exist_ok=True)
        with LEDGER.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        total = _spent_unlocked()
        if total >= LIMIT and not FLAG.exists():
            FLAG.write_text(f"预算上限 {LIMIT} 元已用尽，累计 {total:.4f} 元\n", encoding="utf-8")
    return total


def _hook(response: httpx.Response):
    try:
        # OpenAI SDK 用 httpx.send(stream=True) 后再读；hook 触发时响应体可能尚未读取
        response.read()
        data = response.json()
        usage = data.get("usage")
        if isinstance(usage, dict) and usage.get("prompt_tokens") is not None:
            append_usage(usage, str(data.get("model") or ""))
    except Exception as e:
        log = ROOT / "runs" / "budget_hook_errors.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open("a", encoding="utf-8") as f:
            f.write(f"{type(e).__name__}: {str(e)[:200]}\n")


DISABLE_THINKING = os.environ.get("DISABLE_THINKING", "1") == "1"


def _request_hook(request: httpx.Request):
    """统一关闭 DeepSeek 默认思考模式：思维链按输出 token 计费且会挤占答案长度。

    放在 request hook 里可同时覆盖 05 生成端与 07 RAGAS/instructor 评判端，
    无需改动 ragas 内部的调用参数。
    """
    if not DISABLE_THINKING or request.method != "POST":
        return
    if not request.url.path.rstrip("/").endswith("/chat/completions"):
        return
    try:
        body = json.loads(request.content)
        if "thinking" not in body:
            body["thinking"] = {"type": "disabled"}
            raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
            request.stream = httpx.ByteStream(raw)
            request._content = raw
            request.headers["Content-Length"] = str(len(raw))
    except Exception as e:
        log = ROOT / "runs" / "budget_hook_errors.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open("a", encoding="utf-8") as f:
            f.write(f"request_hook {type(e).__name__}: {str(e)[:200]}\n")


def http_client(timeout: float = 60, async_: bool = False):
    """带「关闭思考 + 记账」双 hook 的 httpx client，传给 OpenAI(http_client=...)。"""
    kw = {"timeout": timeout,
          "event_hooks": {"request": [_request_hook], "response": [_hook]}}
    return httpx.AsyncClient(**kw) if async_ else httpx.Client(**kw)


def guard(reserve: float = 0.05) -> float:
    """调用前检查；reserve 为并发在途请求的费用余量。返回剩余预算。"""
    if FLAG.exists():
        raise BudgetExceeded(FLAG.read_text(encoding="utf-8").strip())
    s = spent()
    if s + reserve >= LIMIT:
        if not FLAG.exists():
            FLAG.write_text(
                f"预算保护：累计 {s:.4f} 元 + 在途余量 {reserve} 元将触及上限 {LIMIT} 元\n",
                encoding="utf-8")
        raise BudgetExceeded(f"累计 {s:.4f} 元，预留 {reserve} 元后触及 {LIMIT} 元上限，停止调用")
    return LIMIT - s


def status() -> str:
    s = spent()
    return f"预算 {LIMIT:.2f} 元 / 已用 {s:.4f} 元 / 剩余 {LIMIT - s:.4f} 元" + (
        " [已熔断]" if FLAG.exists() else "")
