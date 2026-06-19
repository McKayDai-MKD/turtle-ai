# tests/test_llm.py
import pytest
from turtle_ai.llm import Report, TurtleComment, StubClient, EMIT_REPORT_TOOL, LEVELS


def test_stubclient_active_is_ok():
    c = StubClient()
    stats = {"window": {"since": "all"}, "turtles": [
        {"name": "大壮", "obs_count": 3, "last_seen": "2026-06-19T10:00:00", "status": "active", "alerts": []}],
        "unnamed_clusters": []}
    rep = c.report(stats)
    assert rep.alert_level == "ok"
    assert "大壮" in rep.summary
    assert rep.turtles[0].name == "大壮"


def test_stubclient_absent_is_alert():
    c = StubClient()
    stats = {"window": {"since": "all"}, "turtles": [
        {"name": "小青", "obs_count": 0, "last_seen": None, "status": "absent", "alerts": ["absent_in_window"]}],
        "unnamed_clusters": []}
    rep = c.report(stats)
    assert rep.alert_level == "alert"   # 缺席 = 最高级


def test_stubclient_deterministic():
    c = StubClient()
    stats = {"window": {"since": "all"}, "turtles": [
        {"name": "大壮", "obs_count": 1, "last_seen": "x", "status": "active", "alerts": []}],
        "unnamed_clusters": []}
    assert c.report(stats) == c.report(stats)


def test_emit_report_tool_schema_present():
    assert EMIT_REPORT_TOOL["name"] == "emit_report"
    assert "alert_level" in EMIT_REPORT_TOOL["input_schema"]["properties"]
    assert LEVELS == ["ok", "info", "warning", "alert"]


import httpx
from turtle_ai.llm import LLMClient, AnalystError

_STATS = {"window": {"since": "all"}, "turtles": [
    {"name": "大壮", "obs_count": 2, "last_seen": "2026-06-19T10:00:00", "status": "active", "alerts": []}],
    "unnamed_clusters": []}


def _resp(content_blocks, status=200):
    return httpx.Response(status, json={"id": "x", "type": "message", "role": "assistant",
                                        "model": "kimi-k2.5", "content": content_blocks,
                                        "stop_reason": "tool_use"})


def test_llmclient_parses_tool_use():
    def handler(req: httpx.Request):
        assert req.url.path.rstrip("/").endswith("messages") or "messages" in str(req.url)
        return _resp([{"type": "tool_use", "id": "t1", "name": "emit_report",
                       "input": {"summary": "S", "alert_level": "warning", "advice": "A",
                                 "turtles": [{"name": "大壮", "comment": "C"}]}}])
    cli = LLMClient(base_url="https://x.test", token="tok", model="m", transport=httpx.MockTransport(handler))
    rep = cli.report(_STATS)
    assert rep.summary == "S" and rep.alert_level == "warning" and rep.turtles[0].name == "大壮"


def test_llmclient_falls_back_to_text_json():
    def handler(req: httpx.Request):
        body = '```json\n{"summary":"S","alert_level":"ok","advice":"A","turtles":[]}\n```'
        return _resp([{"type": "text", "text": body}], status=200)
    cli = LLMClient(base_url="https://x.test", token="tok", model="m", transport=httpx.MockTransport(handler))
    rep = cli.report(_STATS)
    assert rep.summary == "S" and rep.alert_level == "ok"


def test_llmclient_raises_on_http_error():
    def handler(req: httpx.Request):
        return httpx.Response(500, text="boom")
    cli = LLMClient(base_url="https://x.test", token="tok", model="m", transport=httpx.MockTransport(handler))
    with pytest.raises(AnalystError):
        cli.report(_STATS)


def test_llmclient_raises_when_unparseable():
    def handler(req: httpx.Request):
        return _resp([{"type": "text", "text": "我无法生成报告"}])
    cli = LLMClient(base_url="https://x.test", token="tok", model="m", transport=httpx.MockTransport(handler))
    with pytest.raises(AnalystError):
        cli.report(_STATS)


import os
import pytest


@pytest.mark.slow
def test_llmclient_real_kimi_smoke():
    token = os.environ.get("KIMI_AUTH_TOKEN")
    if not token:
        pytest.skip("KIMI_AUTH_TOKEN 未设置；跳过真 API 冒烟")
    cli = LLMClient(token=token)
    try:
        rep = cli.report(_STATS)
    finally:
        cli.close()
    assert rep.alert_level in LEVELS
    assert isinstance(rep.summary, str) and rep.summary.strip()
