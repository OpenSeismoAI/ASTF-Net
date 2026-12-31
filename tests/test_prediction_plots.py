from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest
import torch
from matplotlib.figure import Figure

from astfnet.prediction_plots import plot_summary, plot_waveforms


def test_waveforms_without_labels_group_phases_and_save_on_request(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    target = np.tile([0, 1, -1, 0], (6, 1))
    predicted = torch.tensor([[1.0, 0.0]] * 6, requires_grad=True)
    fig = plot_waveforms(target, target, predicted, dt=0.01, phase=["S", "P"] * 3, examples=4)
    try:
        assert isinstance(fig, Figure)
        assert len(fig.axes) == 5
        assert {"P", "S"} <= {text.get_text() for text in fig.axes[0].texts}
        assert not list(tmp_path.iterdir())
        fig.savefig("waveforms.png", dpi=40)
        assert (tmp_path / "waveforms.png").stat().st_size > 0
    finally:
        plt.close(fig)


def test_labeled_waveforms_and_single_level_summary() -> None:
    actual = np.array([[0.0, 1.0, 2.0, 1.0]])
    predicted = torch.from_numpy(actual)
    waveforms = plot_waveforms(actual, actual, predicted, actual, dt=0.01)
    summary = plot_summary(predicted, actual, dt=0.01)
    try:
        assert len(waveforms.axes) == 5
        assert len(summary.axes) == 3
        assert sum(bar.get_height() for bar in summary.axes[1].patches) == 1
    finally:
        plt.close(waveforms)
        plt.close(summary)


def test_summary_accepts_unequal_levels_and_undefined_metrics() -> None:
    levels = [np.eye(3), torch.eye(2), np.zeros((1, 4))]
    fig = plot_summary(levels, tuple(levels), dt=0.1)
    try:
        assert len(fig.axes) == 7
        fig.canvas.draw()
    finally:
        plt.close(fig)


def test_invalid_inputs() -> None:
    batch = np.eye(3)
    with pytest.raises(ValueError):
        plot_waveforms(batch, batch[:1], batch, dt=0.01)
    with pytest.raises(ValueError):
        plot_waveforms(batch, batch, batch, dt=0)
    with pytest.raises(ValueError):
        plot_summary([batch, batch], [batch], dt=0.01)
    with pytest.raises(ValueError):
        plot_summary(batch, batch[:, :2], dt=0.01)
    with pytest.raises(ValueError):
        plot_summary(batch, batch, dt=np.nan)
