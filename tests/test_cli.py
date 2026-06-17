# tests/test_cli.py
from click.testing import CliRunner
from turtle_ai.cli import cli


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
