import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from astfnet.cli.train import _training_config, main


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
    root = tmp_path / "my-dataset"
    (root / "splits").mkdir(parents=True)
    (root / "dataset.yaml").write_text(
        "version: 1\n"
        "train: splits/fit.h5\n"
        "validation: splits/holdout.h5\n"
        "test: [evaluation.h5]\n"
        "fields: {target: inputs/event, egf: inputs/green, astf: labels/pulse}\n"
    )
    for filename in ("fit.h5", "holdout.h5"):
        with h5py.File(root / "splits" / filename, "w") as data:
            for key in ("inputs/event", "inputs/green", "labels/pulse"):
                data[key] = rng.normal(size=(8, 256))

    config = OmegaConf.load(Path(__file__).parents[1] / "config/config-simplecnn.yaml")
    config.update(dict(device="cpu", gpus=1, max_epochs=1, batch_size=4, num_workers=0, tb_output_dir=str(tmp_path)))
    source = tmp_path / "input.yaml"
    OmegaConf.save(config, source)
    run = tmp_path / config.tb_exp_name / "version_0"
    saved = run / "config.yaml"
    command = [sys.executable, "-m", "astfnet.cli.train", "--data", str(root), "--config"]
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    subprocess.run([*command, str(source), "--seed", "7", "--skip-test"], env=env, check=True)
    assert OmegaConf.load(saved).seed == 7
    assert json.loads((run / "run.json").read_text())["device"] == "cpu"
    shutil.copyfile(root / "splits/holdout.h5", root / "evaluation.h5")
    replay = subprocess.run([*command, str(saved)], env=env, check=True, capture_output=True, text=True)
    assert "evaluation" in replay.stdout

    def weights(index: int) -> dict[str, torch.Tensor]:
        path = run.parent / f"version_{index}/checkpoints/last.ckpt"
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        assert checkpoint["global_step"] == 2
        return checkpoint["state_dict"]

    torch.testing.assert_close(weights(0), weights(1), rtol=0, atol=0)
