import sys
from pathlib import Path

import pytest

from astfnet.cli.train import main


def test_config_is_required(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr(sys, "argv", ["astfnet-train", "--data", "."])
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2
    assert "required: --config" in capsys.readouterr().err


def test_missing_config_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    config = str(tmp_path / "missing.yaml")
    monkeypatch.setattr(sys, "argv", ["astfnet-train", "--config", config, "--data", "."])
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2
    assert f"cannot read --config {config!r}" in capsys.readouterr().err
