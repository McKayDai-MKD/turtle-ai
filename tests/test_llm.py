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
