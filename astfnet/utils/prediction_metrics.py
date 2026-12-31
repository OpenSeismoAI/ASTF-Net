"""Waveform reconstruction and ASTF metrics for training, evaluation and plotting."""

import numpy as np
import torch

Waveforms = np.ndarray | torch.Tensor


def as_waveforms(values: Waveforms) -> np.ndarray:
    """Convert a waveform batch to a NumPy array for metric calculations.

    Args:
        values: Real array or tensor of shape (records, samples) or (records, 1, samples).

    Returns:
        A float64 array of shape (records, samples). Tensors are detached and moved to CPU.
    """
    if isinstance(values, torch.Tensor):
        values = values.detach().cpu()
        if values.dtype == torch.bfloat16:
            values = values.float()
        values = values.numpy()
    if values.ndim == 3 and values.shape[1] == 1:
        values = values[:, 0, :]
    if values.ndim != 2 or 0 in values.shape or values.dtype.kind not in "fiu":
        raise ValueError("Expected nonempty real waveforms of shape (N, T) or (N, 1, T)")
    return np.asarray(values, dtype=np.float64)


def duration_at_cumulative_area(waveforms: Waveforms, dt: float, fraction: float = 0.8) -> np.ndarray:
    """Interpolate the time when each trace reaches a fraction of its absolute area.

    Args:
        waveforms: One ASTF per row, in physical units.
        dt: Sample interval in seconds.
        fraction: Fraction of cumulative area, defaulting to 0.8 for D80.

    Returns:
        Durations in seconds, with NaN for zero-area or nonfinite traces.
    """
    if not np.isfinite(dt) or dt <= 0 or not 0 < fraction <= 1:
        raise ValueError("dt must be finite and positive, and fraction must be in (0, 1]")
    values = as_waveforms(waveforms)
    cumulative = np.cumsum(np.abs(values), axis=1)
    total = cumulative[:, -1]
    target = fraction * total
    index = np.clip(np.sum(cumulative < target[:, None], axis=1), 0, values.shape[1] - 1)
    rows = np.arange(len(values))
    previous = np.where(index > 0, cumulative[rows, np.maximum(index - 1, 0)], 0.0)
    increment = cumulative[rows, index] - previous
    within = np.divide(target - previous, increment, out=np.zeros_like(total), where=increment > 0)
    duration = np.full(len(values), np.nan)
    valid = np.isfinite(total) & (total > 0)
    duration[valid] = (np.maximum(index[valid] - 1, 0) + within[valid]) * dt
    duration[valid & (index == 0)] = 0.0
    return duration


def waveform_cc(actual: Waveforms, predicted: Waveforms) -> np.ndarray:
    """Compute the Pearson correlation between corresponding rows of two waveform batches.

    Args:
        actual: Reference waveforms, one per row.
        predicted: Predicted waveforms with matching rows and sample counts.

    Returns:
        One coefficient per row, with NaN for constant or nonfinite traces.
    """
    actual, predicted = as_waveforms(actual), as_waveforms(predicted)
    if actual.shape != predicted.shape:
        raise ValueError("Actual and predicted shapes must match")
    left = actual - actual.mean(axis=1, keepdims=True)
    right = predicted - predicted.mean(axis=1, keepdims=True)
    denominator = np.linalg.norm(left, axis=1) * np.linalg.norm(right, axis=1)
    cc = np.divide(
        np.sum(left * right, axis=1),
        denominator,
        out=np.full(len(actual), np.nan),
        where=np.isfinite(denominator) & (denominator > 0),
    )
    return np.clip(cc, -1, 1)


def duration_errors(actual: np.ndarray, predicted: np.ndarray, min_duration: float = 0.03) -> tuple[np.ndarray, float]:
    """Compare finite pairs of actual and predicted durations.

    Args:
        actual: One-dimensional array of reference durations in seconds.
        predicted: Matching predicted durations in seconds.
        min_duration: Include positive reference durations at or above this threshold.

    Returns:
        Absolute relative errors for eligible pairs and their linear-fit R².
        The fit is NaN if either series has fewer than two distinct values.
    """
    if not np.isfinite(min_duration) or min_duration < 0:
        raise ValueError("min_duration must be finite and nonnegative")
    if actual.ndim != 1 or actual.shape != predicted.shape:
        raise ValueError("Expected matching one-dimensional duration arrays")
    eligible = np.isfinite(actual) & np.isfinite(predicted) & (actual > 0) & (actual >= min_duration)
    x, y = actual[eligible], predicted[eligible]
    relative = np.abs(y - x) / x
    r2 = np.nan
    if len(x) >= 2 and np.ptp(x) > 0 and np.ptp(y) > 0:
        r2 = float(waveform_cc(x[None, :], y[None, :])[0] ** 2)
    return relative, r2


def reconstruct_waveforms(
    target: Waveforms, egf: Waveforms, astf: Waveforms, dt: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convolve EGF and ASTF, allowing up to 0.40 s of shift in either direction.

    Args:
        target: Recorded target waveforms, one per row.
        egf: Empirical Green's functions matching the target shape.
        astf: Predicted ASTFs in the same row order.
        dt: Sample interval in seconds.

    Returns:
        Aligned reconstructions on the target window, Pearson CCs, and shifts in seconds.
    """
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError("dt must be finite and positive")
    target, egf, astf = map(as_waveforms, (target, egf, astf))
    if target.shape != egf.shape or len(astf) != len(target):
        raise ValueError("Target and EGF shapes must match, with one ASTF per row")
    radius = min(int(np.floor(0.40 / dt)), target.shape[1] + astf.shape[1] - 1)
    shifts = sorted(range(-radius, radius + 1), key=lambda shift: (abs(shift), shift))
    reconstructions, coefficients, lags = [], [], []
    for trace, kernel, prediction in zip(target, egf, astf):
        convolution = np.pad(np.convolve(kernel, prediction, mode="full"), radius)
        candidates = np.stack([convolution[radius - lag : radius - lag + len(trace)] for lag in shifts])
        cc = waveform_cc(np.broadcast_to(trace, candidates.shape), candidates)
        best = int(np.nanargmax(cc)) if np.isfinite(cc).any() else 0
        reconstructions.append(candidates[best])
        coefficients.append(cc[best])
        lags.append(shifts[best] * dt)
    return np.stack(reconstructions), np.array(coefficients), np.array(lags)
