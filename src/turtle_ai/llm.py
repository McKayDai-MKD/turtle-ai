# src/turtle_ai/llm.py
"""分析师 LLM 层：Report 数据类、tool-use schema、LLMClient（真 kimi-k2.5）、StubClient（确定性兜底）。"""
import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

import httpx

from .config import KIMI_BASE_URL, KIMI_MODEL, KIMI_MAX_TOKENS, ROOT, ANALYST_STALE_HOURS

LEVELS = ["ok", "info", "warning", "alert"]


@dataclass
class TurtleComment:
    name: str
    comment: str


@dataclass
class Report:
    summary: str
    alert_level: str          # ok | info | warning | alert
    advice: str
    turtles: list = field(default_factory=list)   # list[TurtleComment]


EMIT_REPORT_TOOL = {
    "name": "emit_report",
    "description": "根据龟观测统计生成状态报告。alert_level: ok=正常, info=留意, warning=注意, alert=需检查。",
    "input_schema": {
        "type": "object",
        "properties": {
            "summary": {"type": "string", "description": "一句话龟群状态摘要"},
            "alert_level": {"type": "string", "enum": LEVELS},
            "advice": {"type": "string", "description": "给主理人的建议"},
            "turtles": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string"},
                        "comment": {"type": "string"},
                    },
                    "required": ["name", "comment"],
                },
            },
        },
        "required": ["summary", "alert_level", "advice", "turtles"],
    },
}


def _max_level(a, b):
    return a if LEVELS.index(a) >= LEVELS.index(b) else b


class StubClient:
    """无 token / --no-llm / 单测用的确定性兜底：由 stats 直接拼报告，不触网。"""
    is_stub = True

    def report(self, stats) -> Report:
        level = "ok"
        comments = []
        for t in stats.get("turtles", []):
            if "absent_in_window" in t["alerts"]:
                comments.append(TurtleComment(t["name"], "窗口内未出现，建议查看是否躲藏或浮水"))
                level = _max_level(level, "alert")
            elif "stale" in t["alerts"]:
                comments.append(TurtleComment(t["name"],
                    f"最后出现于 {t['last_seen']}，已超 {ANALYST_STALE_HOURS} 小时"))
                level = _max_level(level, "warning")
            else:
                comments.append(TurtleComment(t["name"], f"正常，窗口内出现 {t['obs_count']} 次"))

        n = len(stats.get("turtles", []))
        absent = sum(1 for t in stats.get("turtles", []) if "absent_in_window" in t["alerts"])
        parts = [f"{tc.name}：{tc.comment}" for tc in comments]
        body = "；".join(parts) if parts else "暂无龟"
        summary = (f"共 {n} 只龟，{absent} 只缺席，需留意。" if absent
                   else f"共 {n} 只龟，均正常。") + " " + body
        advice = "检查缺席龟的状态。" if absent else "保持当前照料即可。"

        return Report(summary=summary, alert_level=level, advice=advice, turtles=comments)


class AnalystError(RuntimeError):
    """分析师不可用（网络/鉴权/解析失败）。调用方应回退 stub 或提示 --no-llm。"""


def _stats_to_prompt(stats) -> str:
    return (
        "你是乌龟饲养助手「分析师」。根据下面龟的观测统计，生成一段自然的中文状态报告。"
        "诚实措辞：只说「出现 N 次 / 最后出现于 X」，绝不编造活动量或姿态。"
        "调用 emit_report 工具输出。\n\n统计：\n"
        + json.dumps(stats, ensure_ascii=False, indent=2)
    )


def _report_from_dict(d: dict) -> Report:
    level = d.get("alert_level", "ok")
    if level not in LEVELS:
        level = "ok"
    turtles = [TurtleComment(t["name"], t.get("comment", "")) for t in d.get("turtles", []) if "name" in t]
    return Report(summary=d.get("summary", ""), alert_level=level,
                  advice=d.get("advice", ""), turtles=turtles)


class LLMClient:
    """真 kimi-k2.5 客户端：Anthropic Messages 兼容端点，tool-use 强制结构化。"""
    is_stub = False

    def __init__(self, base_url=KIMI_BASE_URL, token=None, model=KIMI_MODEL,
                 max_tokens=KIMI_MAX_TOKENS, transport=None, timeout=30.0):
        self.base_url = base_url.rstrip("/")
        self.token = token
        self.model = model
        self.max_tokens = max_tokens
        headers = {
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        }
        if token:
            headers["Authorization"] = f"Bearer {token}"
        self._http = httpx.Client(base_url=self.base_url, headers=headers,
                                  transport=transport, timeout=timeout)

    def report(self, stats) -> Report:
        payload = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "tools": [EMIT_REPORT_TOOL],
            "tool_choice": {"type": "tool", "name": "emit_report"},
            "messages": [{"role": "user", "content": _stats_to_prompt(stats)}],
        }
        try:
            r = self._http.post("/v1/messages", json=payload)
        except httpx.HTTPError as e:
            raise AnalystError(f"网络错误: {e}") from e
        if r.status_code != 200:
            raise AnalystError(f"HTTP {r.status_code}: {r.text[:200]}")
        return self._parse(r.json())

    def _parse(self, body: dict) -> Report:
        # 1) 优先 tool_use
        for blk in body.get("content", []):
            if blk.get("type") == "tool_use" and blk.get("name") == "emit_report":
                return _report_from_dict(blk.get("input", {}))
        # 2) 回退：从文本里抠 JSON
        for blk in body.get("content", []):
            if blk.get("type") == "text":
                m = re.search(r"\{.*\}", blk.get("text", ""), re.S)
                if m:
                    try:
                        return _report_from_dict(json.loads(m.group(0)))
                    except json.JSONDecodeError:
                        pass
        raise AnalystError("响应无可解析的 emit_report / JSON")

    def close(self):
        self._http.close()


def _load_secrets_env():
    """从 ROOT/secrets/kimi.env 读 token（若存在）。不覆盖已设环境变量。"""
    f = ROOT / "secrets" / "kimi.env"
    if not f.exists():
        return
    for line in f.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip())


def make_client(no_llm: bool = False):
    """选 client：有 token 且非 no_llm → LLMClient；否则 StubClient。"""
    if no_llm:
        return StubClient()
    _load_secrets_env()
    token = os.environ.get("KIMI_AUTH_TOKEN")
    if not token:
        return StubClient()
    return LLMClient(token=token)
