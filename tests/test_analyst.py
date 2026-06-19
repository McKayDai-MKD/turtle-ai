# tests/test_analyst.py
from datetime import datetime, timedelta
import numpy as np
from turtle_ai.pool import Pool
from turtle_ai.analyst import summarize, build_report, render_markdown
from turtle_ai.llm import StubClient


def _v(x):
    v = np.array(x, dtype=np.float32)
    return v / (np.linalg.norm(v) + 1e-12)


NOW = datetime(2026, 6, 19, 12, 0, 0)


def test_summarize_counts_active_and_flags_absent_stale(tmp_path):
    db = tmp_path / "t.sqlite"
    with Pool(db) as p:
        p.append(_v([1, 0]), ts=(NOW - timedelta(hours=2)).isoformat(timespec="seconds"), individual_name="大壮")
        p.append(_v([1, 0]), ts=(NOW - timedelta(hours=1)).isoformat(timespec="seconds"), individual_name="大壮")
        p.append(_v([0, 1]), ts=(NOW - timedelta(days=2)).isoformat(timespec="seconds"), individual_name="小青")
        stats = summarize(p, since=(NOW - timedelta(hours=24)).isoformat(timespec="seconds"), now=NOW)
    by = {t["name"]: t for t in stats["turtles"]}
    assert by["大壮"]["obs_count"] == 2
    assert by["大壮"]["status"] == "active"
    assert by["大壮"]["alerts"] == []
    assert "absent_in_window" in by["小青"]["alerts"]
    assert "stale_over_24h" in by["小青"]["alerts"]
    assert by["小青"]["status"] == "absent"


def test_summarize_since_none_uses_all(tmp_path):
    with Pool(tmp_path / "t.sqlite") as p:
        p.append(_v([1, 0]), ts=(NOW - timedelta(hours=1)).isoformat(timespec="seconds"), individual_name="大壮")
        stats = summarize(p, since=None, now=NOW)
    assert stats["turtles"][0]["obs_count"] == 1   # since=None → 全部窗口
    assert stats["turtles"][0]["alerts"] == []      # 1h 前出现 → 既不缺席也不 stale


def test_summarize_flags_stale_without_absent(tmp_path):
    # 窗口含全部 → 不缺席；但 3 天前 → stale
    with Pool(tmp_path / "t.sqlite") as p:
        p.append(_v([1, 0]), ts=(NOW - timedelta(days=3)).isoformat(timespec="seconds"), individual_name="大壮")
        stats = summarize(p, since=None, now=NOW)
    assert stats["turtles"][0]["obs_count"] == 1
    assert "stale_over_24h" in stats["turtles"][0]["alerts"]
    assert "absent_in_window" not in stats["turtles"][0]["alerts"]


def test_summarize_normalizes_date_only_since(tmp_path):
    with Pool(tmp_path / "t.sqlite") as p:
        p.append(_v([1, 0]), ts="2026-06-19T08:00:00", individual_name="大壮")
        stats = summarize(p, since="2026-06-19", now=NOW)
    assert stats["turtles"][0]["obs_count"] == 1   # date-only 归一为当天 00:00


def test_build_report_with_stub_and_render():
    stats = {"window": {"since": "all", "until": "2026-06-19T12:00:00"}, "turtles": [
        {"name": "大壮", "obs_count": 2, "first_seen": "x", "last_seen": "2026-06-19T10:00:00",
         "status": "active", "alerts": []},
        {"name": "小青", "obs_count": 0, "first_seen": None, "last_seen": None,
         "status": "absent", "alerts": ["absent_in_window"]}],
        "unnamed_clusters": []}
    rep = build_report(stats, StubClient())
    assert rep.alert_level == "alert"             # 小青缺席拉到 alert
    md = render_markdown(rep)
    assert "龟状态报告" in md
    assert "大壮" in md and "小青" in md
    assert "alert" in md or "需检查" in md or "🔴" in md   # alert_level 体现
