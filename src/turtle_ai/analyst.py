# src/turtle_ai/analyst.py
"""分析师：把观测池汇总成结构化统计 + 渲染报告。纯函数为主，易测。"""
from datetime import datetime, timedelta
from .config import ANALYST_STALE_HOURS


def _normalize_since(since):
    """'2026-06-19' → '2026-06-19T00:00:00'；None → None。ISO 字符串可直接字典序比较。"""
    if since is None:
        return None
    if len(since) == 10:                       # date-only
        return since + "T00:00:00"
    return since


def summarize(pool, since=None, now=None):
    """从 pool 算每只已命名龟的统计与异常标记。纯读，不改库。

    返回:
      {"window": {"since","until"}, "turtles": [...], "unnamed_clusters": [...]}
    turtle: {name, obs_count(窗口内), first_seen, last_seen(全局), status, alerts[]}
    """
    now = now or datetime.now()
    since_iso = _normalize_since(since)

    total_by_name = dict(pool.list_named())           # {name: 全部计数}
    timeline = pool.observation_timeline()            # [{name, ts}] 全部已命名+有ts

    by_name: dict[str, list[str]] = {}
    for row in timeline:
        by_name.setdefault(row["name"], []).append(row["ts"])

    turtles = []
    for name in total_by_name:
        all_ts = sorted(by_name.get(name, []))
        window_ts = [t for t in all_ts if since_iso is None or t >= since_iso]
        last_seen = all_ts[-1] if all_ts else None
        first_seen = all_ts[0] if all_ts else None

        alerts = []
        if not window_ts:
            alerts.append("absent_in_window")
        if last_seen:
            try:
                last_dt = datetime.fromisoformat(last_seen)
                if now - last_dt > timedelta(hours=ANALYST_STALE_HOURS):
                    alerts.append("stale")   # 阈值由 ANALYST_STALE_HOURS 决定，名称不写死小时数
            except ValueError:
                pass
        status = "absent" if "absent_in_window" in alerts else "active"

        turtles.append({
            "name": name,
            "obs_count": len(window_ts),
            "first_seen": first_seen,
            "last_seen": last_seen,
            "status": status,
            "alerts": alerts,
        })

    turtles.sort(key=lambda t: t["name"])
    unnamed_clusters = [{"label": lab, "count": c} for lab, c in pool.list_clusters()]

    return {
        "window": {"since": since_iso or "all", "until": now.isoformat(timespec="seconds")},
        "turtles": turtles,
        "unnamed_clusters": unnamed_clusters,
    }


def build_report(stats, client):
    """串联 stats → client.report → Report。client 可注入（LLM 或 Stub）。"""
    return client.report(stats)


_LEVEL_EMOJI = {"ok": "🟢", "info": "🔵", "warning": "🟡", "alert": "🔴"}
_LEVEL_CN = {"ok": "正常", "info": "留意", "warning": "注意", "alert": "需检查"}


def render_markdown(report) -> str:
    lines = [
        "# 龟状态报告",
        "",
        f"**状态**：{_LEVEL_EMOJI.get(report.alert_level, '⬜')} {report.alert_level}"
        f"（{_LEVEL_CN.get(report.alert_level, '')}）",
        "",
        report.summary,
        "",
        f"**建议**：{report.advice}",
        "",
    ]
    if report.turtles:
        lines.append("## 各龟")
        for tc in report.turtles:
            lines.append(f"- **{tc.name}**：{tc.comment}")
    return "\n".join(lines)
