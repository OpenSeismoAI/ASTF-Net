import numpy as np
import pytest
import torch

from astfnet.utils import as_waveforms, duration_at_cumulative_area, duration_errors, reconstruct_waveforms, waveform_cc


def test_as_waveforms_preserves_the_batch_axis_and_detaches_tensors() -> None:
    tensor = torch.tensor([[[1.0, -2.0, 3.0]]], dtype=torch.bfloat16, requires_grad=True)
    batch = as_waveforms(tensor)
    np.testing.assert_array_equal(batch, [[1.0, -2.0, 3.0]])
    assert batch.dtype == np.float64
    assert tensor.requires_grad


def test_duration_interpolation_and_undefined_values() -> None:
    values = np.array([[0, 2, 2, 0], [0, -2, -2, 0], [4, 0, 0, 0], [0, 0, 0, 0], [0, np.nan, 2, 0]])
    duration = duration_at_cumulative_area(values, 0.1)
    np.testing.assert_allclose(duration[:3], [0.16, 0.16, 0])
    assert np.isnan(duration[3:]).all()
    np.testing.assert_allclose(duration_at_cumulative_area(values[:2], 0.1, fraction=0.5), [0.1, 0.1])


def test_cc_keeps_undefined_pairs_distinct_from_zero() -> None:
    values = np.array([[0, 1, 3], [0, 1, 3], [1, 1, 1], [0, np.nan, 1]])
    other = np.array([[1, 3, 7], [0, -1, -3], [0, 1, 2], [0, 1, 2]])
    cc = waveform_cc(values, other)
    np.testing.assert_allclose(cc[:2], [1, -1])
    assert np.isnan(cc[2:]).all()


def test_duration_errors_include_threshold_and_exclude_nonfinite_pairs() -> None:
    actual = np.array([0, 0.02, 0.03, 0.1, 2.0, np.nan, 0.5])
    predicted = np.array([0, 0.9, 0.015, 0.05, 1.0, 0.7, np.inf])
    errors, fit = duration_errors(actual, predicted, min_duration=0.03)
    np.testing.assert_allclose(errors, [0.5, 0.5, 0.5])
    assert fit == pytest.approx(1.0)  # A perfect linear fit can still have a scale error.


def test_duration_fit_undefined_for_constant_predictions_or_no_eligible_pairs() -> None:
    actual = np.array([0.1, 0.2])
    predicted = np.array([0.1, 0.1])
    errors, fit = duration_errors(actual, predicted)
    np.testing.assert_allclose(errors, [0.0, 0.5])
    assert np.isnan(fit)
    errors, fit = duration_errors(actual, predicted, min_duration=1.0)
    assert errors.size == 0 and np.isnan(fit)


def test_reconstruction_aligns_both_directions_and_preserves_the_target_window() -> None:
    egf = np.tile([0, 1, 2, 0, 0, 0], (2, 1))
    astf = torch.tensor([[1, -1], [1, -1]])
    target = np.array([[0, 0, 1, 1, -2, 0], [1, 1, -2, 0, 0, 0]])
    reconstructed, cc, shifts = reconstruct_waveforms(target, egf, astf, dt=0.1)
    np.testing.assert_allclose(reconstructed, target)
    np.testing.assert_allclose(cc, [1, 1])
    np.testing.assert_allclose(shifts, [0.1, -0.1])


def test_undefined_reconstruction_cc_defaults_to_zero_shift() -> None:
    egf = np.array([[1, -1, 0]])
    reconstructed, cc, shifts = reconstruct_waveforms(np.zeros_like(egf), egf, np.array([[1]]), dt=0.1)
    np.testing.assert_array_equal(reconstructed, egf)
    assert np.isnan(cc[0])
    assert shifts[0] == 0


def test_metrics_reject_invalid_dimensions_and_parameters() -> None:
    batch = np.eye(3)
    with pytest.raises(ValueError):
        as_waveforms(np.empty((0, 3)))
    with pytest.raises(ValueError):
        duration_at_cumulative_area(batch, dt=0.1, fraction=1.1)
    with pytest.raises(ValueError):
        waveform_cc(batch, batch[:1])
    with pytest.raises(ValueError):
        duration_errors(batch, batch)
    with pytest.raises(ValueError):
        duration_errors(batch[0], batch[0], min_duration=-1)
    with pytest.raises(ValueError):
        reconstruct_waveforms(batch, batch, batch, dt=0)
    with pytest.raises(ValueError):
        reconstruct_waveforms(batch, batch, batch[:1], dt=0.1)
