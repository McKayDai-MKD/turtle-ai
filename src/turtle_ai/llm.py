# src/turtle_ai/llm.py
"""分析师 LLM 层：Report 数据类、tool-use schema、LLMClient（真 kimi-k2.5）、StubClient（确定性兜底）。"""
from dataclasses import dataclass, field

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
            elif "stale_over_24h" in t["alerts"]:
                comments.append(TurtleComment(t["name"], f"最后出现于 {t['last_seen']}，已超 24 小时"))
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
