import json
import os
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from astfnet.cli.train import _training_config, main
from astfnet.constants import TRAIN_FILENAME, VAL_FILENAME


def test_config_is_required(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr(sys, "argv", ["astfnet-train", "--data", "."])
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.args == (2,)
    assert "required: --config" in capsys.readouterr().err


def test_missing_config_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    config = str(tmp_path / "missing.yaml")
    monkeypatch.setattr(sys, "argv", ["astfnet-train", "--config", config, "--data", "."])
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.args == (2,)
    assert f"cannot read --config {config!r}" in capsys.readouterr().err


def test_seed_default_and_override(tmp_path: Path) -> None:
    path = tmp_path / "config.yaml"
    path.write_text("tb_exp_name: run-${seed}\n")
    assert _training_config(str(path), None) == {"seed": 42, "tb_exp_name": "run-42"}
    assert _training_config(str(path), 0) == {"seed": 0, "tb_exp_name": "run-0"}


@pytest.mark.parametrize("settings", ["seed: -1", "seed: 4294967296", "seed: true"])
def test_invalid_seed(tmp_path: Path, settings: str) -> None:
    path = tmp_path / "config.yaml"
    path.write_text(settings)
    with pytest.raises(ValueError):
        _training_config(str(path), None)


def test_replay_saved_training_config(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    for filename in (TRAIN_FILENAME, VAL_FILENAME):
        with h5py.File(tmp_path / filename, "w") as data:
            for key in ("target_waveforms", "egfs", "astfs"):
                data[key] = rng.normal(size=(8, 256))

    config = OmegaConf.load(Path(__file__).parents[1] / "config/config-simplecnn.yaml")
    config.update(dict(device="cpu", gpus=1, max_epochs=1, batch_size=4, num_workers=0, tb_output_dir=str(tmp_path)))
    source = tmp_path / "input.yaml"
    OmegaConf.save(config, source)
    run = tmp_path / config.tb_exp_name / "version_0"
    saved = run / "config.yaml"
    command = [sys.executable, "-m", "astfnet.cli.train", "--data", str(tmp_path), "--skip-test", "--config"]
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    subprocess.run([*command, str(source), "--seed", "7"], env=env, check=True)
    assert OmegaConf.load(saved).seed == 7
    assert json.loads((run / "run.json").read_text())["device"] == "cpu"
    subprocess.run([*command, str(saved)], env=env, check=True)

    def weights(index: int) -> dict[str, torch.Tensor]:
        path = run.parent / f"version_{index}/checkpoints/last.ckpt"
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        assert checkpoint["global_step"] == 2
        return checkpoint["state_dict"]

    torch.testing.assert_close(weights(0), weights(1), rtol=0, atol=0)
