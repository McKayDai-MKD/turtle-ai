# tests/test_cli.py
from click.testing import CliRunner
from turtle_ai.cli import cli

import numpy as np
from turtle_ai.pool import Pool


def _v(x):
    v = np.array(x, dtype=np.float32)
    return v / (np.linalg.norm(v) + 1e-12)


def test_register_and_list_with_fakes(tmp_path, monkeypatch):
    import turtle_ai.cli as cli_mod
    from conftest import FakeDetector, FakeEmbedder

    monkeypatch.setattr(cli_mod, "_make_detector", lambda: FakeDetector())
    monkeypatch.setattr(cli_mod, "_make_embedder", lambda: FakeEmbedder())
    monkeypatch.setattr(cli_mod, "_open_pool", lambda: __import__(
        "turtle_ai.pool", fromlist=["Pool"]).Pool(tmp_path / "t.sqlite"))

    runner = CliRunner()
    r = runner.invoke(cli, ["register", "大壮", "seed_a", "seed_a"])
    assert r.exit_code == 0, r.output
    r = runner.invoke(cli, ["list"])
    assert "大壮" in r.output


def test_register_no_turtle_anywhere_errors(tmp_path, monkeypatch):
    import turtle_ai.cli as cli_mod

    class EmptyDet:
        def detect(self, image):
            return []
    monkeypatch.setattr(cli_mod, "_make_detector", lambda: EmptyDet())
    monkeypatch.setattr(cli_mod, "_make_embedder", lambda: FakeEmbedder())
    monkeypatch.setattr(cli_mod, "_open_pool", lambda: __import__(
        "turtle_ai.pool", fromlist=["Pool"]).Pool(tmp_path / "t.sqlite"))

    from conftest import FakeEmbedder
    runner = CliRunner()
    r = runner.invoke(cli, ["register", "大壮", "x.jpg"])
    assert r.exit_code != 0
    assert "no turtle" in r.output.lower()


def test_discover_and_name_with_fakes(tmp_path, monkeypatch):
    import turtle_ai.cli as cli_mod
    from turtle_ai.pool import Pool
    from conftest import FakeDetector, FakeEmbedder

    monkeypatch.setattr(cli_mod, "_make_detector", lambda: FakeDetector())
    monkeypatch.setattr(cli_mod, "_make_embedder", lambda: FakeEmbedder())
    monkeypatch.setattr(cli_mod, "_open_pool", lambda: Pool(tmp_path / "t.sqlite"))

    # pre-seed the pool with two distinct fake axes, 8 each
    p = Pool(tmp_path / "t.sqlite")
    det, emb = FakeDetector(), FakeEmbedder()
    import numpy as np
    with p:
        for s in ["seed_a"] * 8 + ["seed_b"] * 8:
            v = emb.embed(det.detect(s)[0])
            p.append(v, ts=s + str(np.random.rand()), source=s, box=(0, 0, 1, 1))
    p.close()

    runner = CliRunner()
    r = runner.invoke(cli, ["discover"])
    assert r.exit_code == 0, r.output
    assert "2" in r.output                      # discovered 2 clusters

    r = runner.invoke(cli, ["name", "#0", "大壮"])
    assert r.exit_code == 0, r.output

    r = runner.invoke(cli, ["list"])
    assert "大壮" in r.output


def test_cli_report_offline_uses_stub(tmp_path, monkeypatch):
    import turtle_ai.cli as cli_mod
    db = tmp_path / "t.sqlite"
    monkeypatch.setattr(cli_mod, "_open_pool", lambda: Pool(db))
    monkeypatch.delenv("KIMI_AUTH_TOKEN", raising=False)
    with Pool(db) as p:
        p.append(_v([1, 0]), ts="2026-06-19T10:00:00", individual_name="大壮")
    res = CliRunner().invoke(cli, ["report", "--no-llm"])
    assert res.exit_code == 0, res.output
    assert "离线统计模式" in res.output
    assert "大壮" in res.output


def test_cli_report_empty_pool(tmp_path, monkeypatch):
    import turtle_ai.cli as cli_mod
    db = tmp_path / "t.sqlite"
    monkeypatch.setattr(cli_mod, "_open_pool", lambda: Pool(db))
    monkeypatch.delenv("KIMI_AUTH_TOKEN", raising=False)
    res = CliRunner().invoke(cli, ["report", "--no-llm"])
    assert res.exit_code == 0, res.output
    assert "无观测" in res.output


def test_cli_report_filter_turtle(tmp_path, monkeypatch):
    import turtle_ai.cli as cli_mod
    db = tmp_path / "t.sqlite"
    monkeypatch.setattr(cli_mod, "_open_pool", lambda: Pool(db))
    monkeypatch.delenv("KIMI_AUTH_TOKEN", raising=False)
    with Pool(db) as p:
        p.append(_v([1, 0]), ts="2026-06-19T10:00:00", individual_name="大壮")
        p.append(_v([0, 1]), ts="2026-06-19T10:00:00", individual_name="小青")
    res = CliRunner().invoke(cli, ["report", "--turtle", "大壮", "--no-llm"])
    assert res.exit_code == 0, res.output
    assert "大壮" in res.output
    assert "小青" not in res.output
