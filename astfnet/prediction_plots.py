"""Plot in-memory ASTF predictions and optional ground truth."""

from collections.abc import Sequence

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from matplotlib.figure import Figure
from matplotlib.ticker import FormatStrFormatter, MaxNLocator, MultipleLocator

from astfnet.utils.prediction_metrics import (
    Waveforms,
    as_waveforms,
    duration_at_cumulative_area,
    duration_errors,
    reconstruct_waveforms,
    waveform_cc,
)

Levels = Waveforms | Sequence[Waveforms]


def _percentage(mask: np.ndarray) -> str:
    return f"{mask.mean():.1%}" if mask.size else "N/A"


def _draw_duration(
    ax: Axes,
    counts: np.ndarray,
    errors: np.ndarray,
    r2: float,
    limit: float,
    norm: LogNorm,
    cmap: LinearSegmentedColormap,
) -> None:
    ax.imshow(
        np.ma.masked_equal(counts.T, 0),
        norm=norm,
        cmap=cmap,
        extent=(0, limit, 0, limit),
        origin="lower",
        aspect="equal",
        interpolation="nearest",
    )
    x = np.array([0, limit])
    for error, style in zip((0.1, 0.2, 0.5), ("--", "-.", ":")):
        label = f"±{error:.0%}: {_percentage(errors <= error)}"
        ax.plot(x, x * (1 + error), color="0.45", ls=style, lw=1.6, label=label)
        ax.plot(x, x * (1 - error), color="0.45", ls=style, lw=1.6)
    ax.plot(x, x, color="black", lw=1.7)
    ax.set(xlim=(0, limit), ylim=(0, limit), xlabel="Actual D80 (s)", ylabel="Predicted D80 (s)")
    ax.text(
        0.05,
        0.94,
        f"Fit $R^2$ = {r2:.3f}" if np.isfinite(r2) else "Fit $R^2$ = N/A",
        transform=ax.transAxes,
        va="top",
        fontsize=19,
    )
    ax.legend(loc="lower right", fontsize=16, frameon=False)
    if not counts.any():
        ax.text(
            0.5,
            0.5,
            "No durations within display range",
            ha="center",
            transform=ax.transAxes,
            fontsize=15,
            bbox={"facecolor": "white", "edgecolor": "none"},
        )


def _draw_cc(ax: Axes, cc: np.ndarray) -> None:
    ax.hist(cc, bins=50, range=(0.6, 1), color="#377eb8", edgecolor="0.35", linewidth=0.6)
    ax.set(xlim=(0.6, 1), xlabel="ASTF correlation coefficient", ylabel="Count")
    ax.xaxis.set_major_locator(MultipleLocator(0.1))
    ax.set_ylim(0, max(1, ax.get_ylim()[1]) * 1.25)
    ax.set_box_aspect(1)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
    ax.ticklabel_format(axis="y", style="sci", scilimits=(0, 4))
    ax.text(
        0.04,
        0.94,
        f"CC > 0.9: {_percentage(cc > 0.9)}\nCC > 0.8: {_percentage(cc > 0.8)}",
        transform=ax.transAxes,
        va="top",
        fontsize=19,
    )
    if not np.any(cc >= 0.6):
        ax.text(0.5, 0.45, "No CC within display range", ha="center", transform=ax.transAxes, fontsize=15)


def plot_summary(
    predictions: Levels, ground_truths: Levels, *, dt: float, min_duration: float = 0.03, limit: float = 1.0
) -> Figure:
    """Compare ASTF durations and correlations for one or more test levels.

    Args:
        predictions: A tensor or NumPy array of shape (records, samples) in
            physical units, or a sequence of such batches, one per level.
        ground_truths: Matching ASTF labels. Levels can have different sizes.
        dt: Sample interval in seconds.
        min_duration: Minimum actual D80 in seconds for error and fit statistics.
        limit: Upper bound of the duration axes in seconds. Display limits
            do not affect the statistics.

    Returns:
        A Matplotlib figure with one column per level and a shared count scale.
    """
    if not np.isfinite(limit) or limit <= 0:
        raise ValueError("limit must be finite and positive")
    predicted_levels = predictions if isinstance(predictions, Sequence) else [predictions]
    actual_levels = ground_truths if isinstance(ground_truths, Sequence) else [ground_truths]
    if not predicted_levels or len(predicted_levels) != len(actual_levels):
        raise ValueError("Supply the same nonzero number of prediction and ground-truth levels")

    levels = []
    for predicted, actual in zip(predicted_levels, actual_levels):
        predicted, actual = as_waveforms(predicted), as_waveforms(actual)
        cc = waveform_cc(actual, predicted)
        x = duration_at_cumulative_area(actual, dt)
        y = duration_at_cumulative_area(predicted, dt)
        errors, r2 = duration_errors(x, y, min_duration)
        counts, _, _ = np.histogram2d(x, y, bins=220, range=[[0, limit]] * 2)
        levels.append((counts, errors, r2, cc[np.isfinite(cc)], len(cc)))

    max_count = max(2, max(counts.max() for counts, *_ in levels))
    norm = LogNorm(vmin=1, vmax=max_count)
    cmap = LinearSegmentedColormap.from_list("duration_counts", plt.get_cmap("OrRd")(np.linspace(0.35, 1, 256)))
    columns = len(levels)
    with plt.rc_context({"font.size": 24, "axes.labelsize": 26, "axes.titlesize": 26, "pdf.fonttype": 42}):
        width = 7 * columns + 2
        figure, axes = plt.subplots(2, columns, figsize=(width, 15), squeeze=False)
        figure.subplots_adjust(
            left=1.26 / width, right=1 - 2.18 / width, bottom=0.13, top=0.94, wspace=0.11, hspace=0.23
        )
        for column, (counts, errors, r2, cc, total) in enumerate(levels):
            top, bottom = axes[:, column]
            top.set_title(f"Test level {column + 1}" if columns > 1 else "ASTF predictions", pad=22)
            _draw_duration(top, counts, errors, r2, limit, norm, cmap)
            _draw_cc(bottom, cc)
            for row, ax in enumerate((top, bottom)):
                ax.tick_params(width=1.35, length=5.5)
                if column:
                    ax.set_ylabel("")
                if columns <= 13:
                    label = chr(ord("a") + columns * row + column)
                    ax.text(-0.12, 1.06, f"({label})", transform=ax.transAxes, fontweight="bold")
            top.tick_params(labelleft=column == 0)
            bottom.text(
                0.5,
                -0.30,
                f"N={total:,}; finite CC={len(cc):,}\nDuration stats={len(errors):,}; displayed={int(counts.sum()):,}",
                transform=bottom.transAxes,
                ha="center",
                fontsize=13,
            )
        last_duration = figure.axes[columns - 1]
        box = last_duration.get_position()
        colorbar_ax = figure.add_axes((box.x1 + 0.14 / width, box.y0, 0.28 / width, box.height))
        ticks = np.unique(np.geomspace(1, max_count, 5).round())
        colorbar = figure.colorbar(
            last_duration.images[0], cax=colorbar_ax, label="Counts per bin", ticks=ticks, format="%d"
        )
        colorbar.minorticks_off()
    return figure


def _center_waveforms(
    actual: np.ndarray, predicted: np.ndarray, dt: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Center the actual and predicted ASTFs together and pad unrecorded samples with zeros."""
    pairs = np.stack((actual, predicted), axis=1)
    magnitude = np.where(np.isfinite(pairs), np.abs(pairs), 0.0)
    peak = magnitude.max(axis=-1, keepdims=True)
    active = ((magnitude >= 0.01 * peak) & (magnitude > 0)).any(axis=1)
    last_sample = pairs.shape[-1] - 1
    has_signal = active.any(axis=1)
    first = active.argmax(axis=1)
    last = last_sample - active[:, ::-1].argmax(axis=1)
    centers = np.where(has_signal, (first + last) // 2, last_sample // 2)
    if has_signal.any():
        span = (last - centers)[has_signal].max()
        half_window = int(span) + max(2, int(np.ceil(0.08 / dt)))
    else:
        half_window = max(1, pairs.shape[-1] // 2)

    relative_samples = np.arange(-half_window, half_window + 1)
    source_samples = centers[:, None] + relative_samples
    recorded = (source_samples >= 0) & (source_samples <= last_sample)
    indices = source_samples.clip(0, last_sample)
    centered = np.take_along_axis(pairs, indices[:, None, :], axis=-1)
    centered = np.where(recorded[:, None, :], centered, 0.0)
    return relative_samples * dt, centered[:, 0, :], centered[:, 1, :]


def _normalize_display(traces: np.ndarray) -> np.ndarray:
    peaks = np.abs(traces).max(axis=1, keepdims=True)
    return traces / np.where(peaks > 0, peaks, 1)


def _example_rows(total: int, examples: int, phase: Sequence[str] | np.ndarray | None) -> tuple[np.ndarray, int]:
    """Sample evenly within each phase when both P and S are available."""
    if not isinstance(examples, int) or examples < 1:
        raise ValueError("examples must be a positive integer")
    if phase is not None:
        labels = np.char.upper(np.char.strip(np.asarray(phase, dtype=str)))
        if labels.shape != (total,):
            raise ValueError("phase must contain one label per example")
        p, s = np.flatnonzero(labels == "P"), np.flatnonzero(labels == "S")
        if examples >= 2 and len(p) and len(s):
            p = p[np.linspace(0, len(p) - 1, min(len(p), (examples + 1) // 2), dtype=int)]
            s = s[np.linspace(0, len(s) - 1, min(len(s), examples // 2), dtype=int)]
            return np.concatenate((p, s)), len(p)
    return np.linspace(0, total - 1, min(total, examples), dtype=int), 0


def plot_waveforms(
    target: Waveforms,
    egf: Waveforms,
    predicted: Waveforms,
    actual: Waveforms | None = None,
    *,
    dt: float,
    phase: Sequence[str] | np.ndarray | None = None,
    examples: int = 30,
) -> Figure:
    """Plot target reconstructions, their CCs, EGFs, ASTFs and D80 durations.

    Args:
        target: Raw target waveforms of shape (records, samples).
        egf: Empirical Green's functions in the same shape and row order as the targets.
        predicted: Predicted physical ASTFs of shape (records, output_length).
        actual: Optional ground-truth ASTFs matching the predictions.
        dt: Sample interval in seconds, common to all inputs.
        phase: Optional P/S labels, one per example. P examples appear above S.
        examples: Maximum number of evenly sampled examples, sorted by predicted
            D80 within each phase.

    Returns:
        A Matplotlib figure. ASTFs are centered together for display only.
    """
    if target.shape != egf.shape or len(predicted) != len(target):
        raise ValueError("Target and EGF shapes must match, with one prediction per row")
    if actual is not None and actual.shape != predicted.shape:
        raise ValueError("Actual and predicted ASTF shapes must match")
    rows, split = _example_rows(len(target), examples, phase)
    target, egf, predicted = (as_waveforms(batch[rows]) for batch in (target, egf, predicted))
    actual = as_waveforms(actual[rows]) if actual is not None else None
    predicted_d80 = duration_at_cumulative_area(predicted, dt)
    actual_d80 = duration_at_cumulative_area(actual, dt) if actual is not None else None
    reconstructed, cc, _ = reconstruct_waveforms(target, egf, predicted, dt)
    order = np.argsort(predicted_d80, kind="stable")
    groups = [order[order < split], order[order >= split]] if split else [order]
    y = np.arange(len(rows), 0, -1)

    t_astf, truth_view, pred_view = _center_waveforms(actual if actual is not None else predicted, predicted, dt)
    astf_peak = np.maximum(np.abs(truth_view).max(axis=1), np.abs(pred_view).max(axis=1))[:, None]
    astf_peak = np.where(astf_peak > 0, astf_peak, 1)
    target_view, recon_view, egf_view = map(_normalize_display, (target, reconstructed, egf))
    time = np.arange(target.shape[1]) * dt
    blue, red, black = "#2869b2", "#bd3940", "#252933"
    with plt.rc_context({"font.size": 14, "pdf.fonttype": 42, "axes.edgecolor": "#8d96a3", "axes.linewidth": 0.65}):
        figure, axes = plt.subplots(
            1,
            5,
            figsize=(16.5, max(5, 2 + 0.45 * len(rows))),
            sharey=True,
            gridspec_kw={"width_ratios": [1, 0.24, 1, 0.57, 0.34]},
        )
        height = figure.get_figheight()
        figure.subplots_adjust(left=0.055, right=0.985, bottom=0.93 / height, top=1 - 0.70 / height, wspace=0.13)
        start = 0
        for group, color, label in zip(groups, (blue, red), ("P", "S")):
            indexes = y[start : start + len(group)]
            pred_color = color if split else red
            # Matplotlib draws one trace per column. Offset each by its display row.
            traces = axes[0].plot(time, indexes + 0.39 * target_view[group].T, color=black, lw=0.88)
            recon = axes[0].plot(time, indexes + 0.39 * recon_view[group].T, color=color, lw=0.88, ls="--")
            axes[2].plot(time, indexes + 0.39 * egf_view[group].T, color=color, lw=0.88)
            if start == 0:
                traces[0].set_label("Target")
            recon[0].set_label(f"{label} reconstructed" if split else "Reconstructed")
            scale = 0.47 / astf_peak[group]
            if actual is not None:
                truth = axes[3].plot(t_astf, indexes + (scale * truth_view[group]).T, color=black, lw=0.88)
                if start == 0:
                    truth[0].set_label("Actual")
            preds = axes[3].plot(t_astf, indexes + (scale * pred_view[group]).T, color=pred_color, lw=0.88, ls="--")
            preds[0].set_label(f"{label} predicted" if split else "Predicted")
            axes[1].plot(cc[group], indexes, "o-", color=color, lw=0.85, ms=2.8)
            if actual_d80 is not None:
                axes[4].plot(actual_d80[group], indexes, "o-", color=black, lw=0.8, ms=2.7)
            axes[4].plot(predicted_d80[group], indexes, "o--", color=pred_color, lw=0.8, ms=2.7)
            if split:
                axes[0].text(
                    -0.105,
                    indexes.mean(),
                    label,
                    transform=axes[0].get_yaxis_transform(),
                    ha="center",
                    va="center",
                    color=color,
                    fontsize=15,
                    fontweight="bold",
                )
            start += len(group)
        if split:
            for ax in axes:
                ax.axhline(len(rows) - split + 0.5, color="0.58", lw=0.85, ls="--")
        else:
            axes[0].set_ylabel("Index", fontsize=19)
        axes[0].legend(loc="upper right", fontsize=11)
        axes[3].legend(loc="upper right", fontsize=11)
        axes[0].set(ylim=(0.35, len(rows) + 2.65), yticks=y if len(rows) <= 10 else np.arange(5, len(rows) + 1, 5))
        durations = predicted_d80 if actual_d80 is None else np.concatenate((predicted_d80, actual_d80))
        _format_waveform_axes(axes, time, t_astf, cc, durations, dt)
    return figure


def _format_waveform_axes(
    axes: Sequence[Axes], time: np.ndarray, t_astf: np.ndarray, cc: np.ndarray, durations: np.ndarray, dt: float
) -> None:
    """Set the ranges and labels shared by grouped and ungrouped figures."""
    titles = ("(a) Target waveforms", "(b) CC", "(c) EGF waveforms", "(d) ASTFs", "(e) Durations")
    labels = ("Time (s)", "Pearson r", "Time (s)", "From center (s)", "D80 (s)")
    for ax, title, xlabel, bins in zip(axes, titles, labels, (6, 2, 6, 4, 3)):
        ax.set_title(title, fontsize=19, pad=11)
        ax.set_xlabel(xlabel, fontsize=19, labelpad=5)
        ax.tick_params(length=3, pad=3, left=ax is axes[0])
        ax.xaxis.set_major_locator(MaxNLocator(nbins=bins))
        ax.xaxis.set_major_formatter(FormatStrFormatter("%.3g"))
    for ax, t in zip((axes[0], axes[2], axes[3]), (time, time, t_astf)):
        ax.set_xlim(float(t[0]), max(dt, float(t[-1])))
    finite_cc = cc[np.isfinite(cc)]
    axes[1].set_xlim(min(0.95, max(-1.0, float(finite_cc.min(initial=1)) - 0.04)), 1.02)
    max_duration = durations[np.isfinite(durations)].max(initial=0)
    axes[4].set_xlim(0, max(dt, float(max_duration) * 1.08))
    for ax in (axes[1], axes[4]):
        ax.grid(axis="x", color="#e6ebf1", lw=0.65)
        ax.set_axisbelow(True)
