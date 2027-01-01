"""Evaluate an ASTF-Net checkpoint and save test scores and waveform plots."""

import argparse
import csv
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.axes import Axes

from astfnet.data_io.layout import HDF5Fields, load_dataset_layout, waveform_arrays
from astfnet.models import ASTFModule
from astfnet.prediction_plots import plot_waveforms
from astfnet.utils import duration_at_cumulative_area, duration_errors, waveform_cc


def evaluate_level(
    model: ASTFModule,
    path: Path,
    level: int,
    batch_size: int,
    dt: float,
    output: Path,
    axes: tuple[Axes, Axes],
    fields: HDF5Fields = HDF5Fields(),
) -> dict[str, int | float]:
    """Score every row in physical units and plot six evenly spaced examples."""
    with h5py.File(path, "r") as data:
        targets, egfs, labels = waveform_arrays(data, fields)
        n, width = labels.shape
        actual_d80, predicted_d80, cc = np.empty((3, n))
        example_rows = np.linspace(0, n - 1, min(6, n), dtype=int)
        example_predictions = np.empty((len(example_rows), width))
        squared_error = 0.0

        for start in range(0, n, batch_size):
            stop = min(start + batch_size, n)
            batch = slice(start, stop)
            actual = labels[batch]
            predicted = model.predict(torch.from_numpy(targets[batch]), torch.from_numpy(egfs[batch])).cpu().numpy()
            cc[batch] = waveform_cc(actual, predicted)
            actual_d80[batch] = duration_at_cumulative_area(actual, dt)
            predicted_d80[batch] = duration_at_cumulative_area(predicted, dt)
            squared_error += np.square(predicted.astype(np.float64) - actual).sum()
            selected = (example_rows >= start) & (example_rows < stop)
            example_predictions[selected] = predicted[example_rows[selected] - start]

        examples = plot_waveforms(
            targets[example_rows], egfs[example_rows], example_predictions, labels[example_rows], dt=dt
        )
    examples.suptitle(f"Test {level} · {path.stem}")
    examples.savefig(output / f"level-{level}-waveforms.png", dpi=125, bbox_inches="tight")
    plt.close(examples)

    errors, r2 = duration_errors(actual_d80, predicted_d80)
    finite_cc = cc[np.isfinite(cc)]
    eligible = np.isfinite(actual_d80) & np.isfinite(predicted_d80)
    duration_ax, cc_ax = axes
    limit = max(dt, (width - 1) * dt)
    duration_ax.hist2d(
        actual_d80[eligible], predicted_d80[eligible], bins=100, range=[(0, limit)] * 2, cmin=1, cmap="Blues"
    )
    duration_ax.plot([0, limit], [0, limit], "--", color="0.4", linewidth=1)
    duration_ax.set(
        title=f"Test {level} (n={n:,})", xlabel="Actual D80 (s)", ylabel="Predicted D80 (s)", aspect="equal"
    )
    cc_ax.hist(finite_cc, bins=50, range=(-1, 1), color="#377eb8")
    cc_ax.set(xlabel="ASTF Pearson correlation", ylabel="Count", xlim=(-1, 1))
    return {
        "level": level,
        "n": n,
        "astf_mse": float(squared_error / (n * width)),
        "mean_astf_cc": float(finite_cc.mean()) if finite_cc.size else np.nan,
        "n_finite_cc": len(finite_cc),
        "n_d80": len(errors),
        "fraction_d80_within_20_percent": float(np.mean(errors <= 0.20)) if errors.size else np.nan,
        "d80_fit_r2": r2,
    }


def main() -> None:
    """Load one checkpoint, print per-level scores, and save the CSV and figures."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Dataset root containing dataset.yaml")
    parser.add_argument("--config", type=Path, required=True, help="Training YAML for this checkpoint")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", default="cpu", help="Inference device, e.g. cpu, cuda:0, or mps")
    parser.add_argument("--dt", type=float, default=0.01, help="Sample interval in seconds (default 0.01)")
    args = parser.parse_args()
    if args.batch_size < 1 or not np.isfinite(args.dt) or args.dt <= 0:
        parser.error("--batch-size and --dt must be positive and finite")
    try:
        layout = load_dataset_layout(args.data)
        paths = layout.test_files(required=True)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))

    plt.switch_backend("Agg")
    model = ASTFModule.from_pretrained(config_path=args.config, ckpt_path=args.checkpoint, device=args.device)
    args.output.mkdir(parents=True, exist_ok=True)
    summary, axes = plt.subplots(2, len(paths), figsize=(4 * len(paths), 7), squeeze=False, layout="constrained")
    summary.suptitle(f"{args.data.resolve().name} · {args.checkpoint.name}")
    scores = []
    for level, (path, column) in enumerate(zip(paths, axes.T), 1):
        row = evaluate_level(model, path, level, args.batch_size, args.dt, args.output, column, layout.fields)
        scores.append(row)
        print(
            f"Level {level}  n={row['n']}  MSE={row['astf_mse']:.4f}  mean CC={row['mean_astf_cc']:.4f}  "
            f"D80 within 20%={row['fraction_d80_within_20_percent']:.1%}",
            flush=True,
        )
    summary_name = "three-level-summary.png" if len(paths) == 3 else "test-summary.png"
    summary.savefig(args.output / summary_name, dpi=150)
    plt.close(summary)
    with (args.output / "scores.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=scores[0].keys())
        writer.writeheader()
        writer.writerows(scores)


if __name__ == "__main__":
    main()
