# Contributing to ASTF-Net

We welcome bug reports, documentation improvements, new models, and tests for
apparent source time function (ASTF) inversion. For a large change, please
[open an issue](https://github.com/OpenSeismoAI/ASTF-Net/issues) first so we
can agree on the scientific assumptions, scope, and validation.

## Start a branch

Base your work on the latest `dev` and open your pull request against `dev`.
Maintainers promote reviewed changes from `dev` to `main` in a separate pull
request. Please keep each change on its own branch.

Follow the [installation guide](README.md#installation) to install Git and uv.
For a new checkout, run these commands in a macOS or Linux shell.

```bash
git clone --branch dev https://github.com/OpenSeismoAI/ASTF-Net.git
cd ASTF-Net
```

For an existing checkout, update your local `dev` first.

```bash
git switch dev
git pull --ff-only origin dev
```

Create a branch with a descriptive name. This example adds a test for the
duration metric.

```bash
git switch -c test/astf-duration
```

## Set up the development environment

Run these commands from the repository root. The `dev` extra includes pytest,
coverage, pre-commit, Ruff, and ty. The editable installation picks up changes
to the Python source as you work.

```bash
uv sync --locked --python 3.12.10 --extra dev
source .venv/bin/activate
pre-commit install
pytest tests/
```

In a new shell, run `source .venv/bin/activate` again. The tests use small
synthetic examples and run on CPU without downloading HiASTF.

## Write and document your change

Use type hints and Google-style docstrings for public functions and classes.
Describe tensor shapes, physical units, sampling intervals, and normalization
where they affect the result. Use configuration values or function arguments
for paths. Ruff settings live in [pyproject.toml](pyproject.toml).

| Area | Where to start |
| --- | --- |
| Training arguments and run outputs | [Training CLI](astfnet/cli/train.py) and [sample configurations](config/) |
| Waveform data and augmentation | [Data loading](astfnet/data_io/dataset.py) and [augmentation](astfnet/data_io/augmentation.py) |
| Model training and prediction | [ASTFModule](astfnet/models/base.py) |
| Evaluation and figures | [Prediction metrics](astfnet/utils/prediction_metrics.py) and [plots](astfnet/prediction_plots.py) |

### Adding a model

Follow [SimpleCNN](astfnet/models/cnn.py) for a working example. Register the
backbone with `@register_backbone` and import its module in
[`_ensure_registrations()`](astfnet/models/backbone.py). Use the registered name
as `model_name` in the YAML configuration.

Document the method, any relevant paper, and the expected input and output
shapes. Test initialization, a forward pass on target and EGF waveforms,
and a training step on a small batch. See [the model tests](tests/test_models.py).

### Adding a dataset

Document the source, license, directory layout, sampling rate, and any
preprocessing. Include a [dataset manifest](README.md#describe-a-dataset-with-datasetyaml)
in the dataset root with the split paths and any custom HDF5 keys. The loader
reads the two inputs and their ASTF label from the same row in each array.
Explain how your dataset keeps those rows aligned. Include a small synthetic
fixture like the examples in [the data tests](tests/test_data.py).

## Test your changes

Add a focused test for each new behavior or bug fix. Seed random inputs when
the expected result depends on them. Include relevant edge cases, such as a
single example or a zero-amplitude trace.

While developing, run a single test or the relevant test file.

```bash
pytest tests/test_prediction_metrics.py::test_duration_interpolation_and_undefined_values
pytest tests/test_prediction_metrics.py
```

Before opening a pull request, run the same checks as the
[CI workflow](.github/workflows/ci.yaml).

```bash
pre-commit run --all-files
pytest --cov=astfnet
ty check astfnet/
```

The [pre-commit hooks](.pre-commit-config.yaml) can reformat files and fix
lint errors. Review any changes with `git diff`, stage the intended edits,
and rerun the checks. CI runs on pushes to `dev` and `main` and on pull
requests targeting `main`.

## Open a pull request

Review your staged changes with `git diff --cached`. Keep local environments,
credentials, private data, large notebook outputs, and datasets out of Git.
Ask a maintainer before including a model checkpoint.

Commit your changes with a short, descriptive message. If you have write
access, push your branch with `git push -u origin HEAD`. Otherwise,
[fork ASTF-Net](https://github.com/OpenSeismoAI/ASTF-Net/fork), replace
`YOUR_USERNAME` below, and push to your fork.

```bash
git remote add fork https://github.com/YOUR_USERNAME/ASTF-Net.git
git push -u fork HEAD
```

In the pull request, select `OpenSeismoAI/ASTF-Net` and `dev` as the base.
Summarize the change and its motivation, link the relevant issue, and report
the checks you ran and their results. Update the [README](README.md) and
sample configurations when user-facing behavior changes.
