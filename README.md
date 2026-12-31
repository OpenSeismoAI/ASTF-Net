# Overview

ASTF-net is an open-source deep learning framework designed for apparent seismic source time function inversion.

![ASTF-net Logo](https://github.com/user-attachments/assets/c7c4a6e9-006a-447b-b697-31ed34e42424)

# Dataset setup

ASTF-net trains on HiASTF. The default training workflow uses the normalized `min0` training and validation files and the three normalized test sets. Browse the [HiASTF files on Hugging Face](https://huggingface.co/datasets/pangruncheng/HiASTF/tree/main).

## Download HiASTF

With [uv](#requirements) installed, download the normalized HDF5 files for both `min0` and `min100` and their shared test sets. Replace `/path/to/data` with your local data directory.

```bash
uvx --from huggingface_hub hf download pangruncheng/HiASTF --repo-type dataset \
  --include 'EGFs_new_3_with_ASTFs_vr_ratio2_min0/*_normalize_*.h5' \
            'EGFs_new_3_with_ASTFs_vr_ratio2_min100/*_normalize_*.h5' \
            'test_set/*_normalize_*.h5' \
  --local-dir /path/to/data
```

Hugging Face preserves the directory structure below.

```
/path/to/data/
├── EGFs_new_3_with_ASTFs_vr_ratio2_min0/
│   ├── Train_new_3_pairs_Samezero256_normalize_vr_ratio2_min0_2.h5
│   └── Validation_new_3_pairs_Samezero256_normalize_vr_ratio2_min0_2.h5
├── EGFs_new_3_with_ASTFs_vr_ratio2_min100/
│   ├── Train_new_3_pairs_Samezero256_normalize_vr_ratio2_min100_2.h5
│   └── Validation_new_3_pairs_Samezero256_normalize_vr_ratio2_min100_2.h5
└── test_set/
    ├── Test_level1_new_3_pairs_Samezero256_normalize_vr_1.h5
    ├── Test_level2_new_3_pairs_Samezero256_normalize_vr_1.h5
    └── Test_level3_new_3_pairs_Samezero256_normalize_vr_1.h5
```

Pass the download root to `astfnet-train` with `--data /path/to/data`. The default is `min0`. To train with `min100`, set `TRAIN_VARIANT = "min100"` in [`astfnet/constants.py`](astfnet/constants.py). Both variants use `test_set/` from the download root. See [Usage](#usage) for the full training command.

**Custom dataset layouts** — Update `TRAIN_SUBDIR`, `TRAIN_FILENAME`, `VAL_FILENAME`, `TEST_SUBDIR`, and `TEST_FILENAMES` in [`astfnet/constants.py`](astfnet/constants.py) to match your directories and filenames. Set the subdirectory paths relative to the root you pass to `--data`.

# Getting started

## Requirements
Ensure that [Python](https://www.python.org/downloads/) and [Git](https://git-scm.com/downloads) are configured on your machine with:
```bash
python3 --version
git --version
```

It is recommended to use [uv](https://docs.astral.sh/uv/) for dependency management. uv can be installed with:
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

## Installation
Download the repository and navigate to its root directory with:
```bash
git clone https://github.com/pangruncheng/ASTF-net.git
cd ASTF-net
```

Create a virtual environment and activate it with:
```bash
uv venv
source .venv/bin/activate
```

Install the `astfnet` package. Choose the mode that fits your use case:

```bash
# Standard install — core dependencies only
uv sync

# Development install — adds pre-commit, pytest, pytest-cov, ruff, and ty
uv sync --extra dev

# Full install — core and development dependencies
uv sync --all-extras
```

By default, `uv sync` installs the package in editable mode, which means that the package does not need to be reinstalled for modifications to the source code to take effect. Running `uv sync` also exposes the CLI entry points listed under `[project.scripts]` in `pyproject.toml`.

Install pre-commit hooks with:
```bash
pre-commit install
```
Test
```bash
pytest tests/
```
## Usage
Installing the application with uv sync exposes the following CLI entry points:
```
astfnet-train               # train a model
```
Training requires both a YAML configuration file (`--config`) and a data directory (`--data`). Relative paths are resolved from the current working directory.
```bash
astfnet-train --config config/config-simplecnn.yaml --data /path/to/data/
```

More information on the usage and the options available for these entry points can be obtained by calling the --help option. For example:
```bash
astfnet-train --help
```

## Inference with a pretrained model

### Load the model

Replace the paths with the YAML configuration used for training and its matching Lightning checkpoint.

```python
from astfnet.models import ASTFModule

model = ASTFModule.from_pretrained(
    config_path="/path/to/config.yaml",
    ckpt_path="/path/to/model.ckpt",
    device="cpu",  # Optional. Use "cuda:0" for NVIDIA GPUs or "mps" on supported Macs.
)
```

### Predict ASTFs

Replace each `...` with a PyTorch tensor of shape `(batch_size, num_samples)`. Pair each target waveform with its empirical Green's function (EGF) in the same row. For a single HiASTF pair, both tensors have shape `(1, 256)`.

```python
target_waveform = ...  # (batch_size, num_samples)
egf = ...              # (batch_size, num_samples)

predicted_astfs = model.predict(target_waveform, egf)  # (batch_size, output_length)
```

Pass the waveforms before log normalization. `predict()` moves both inputs to the model's device, applies the configured normalization, and returns one ASTF per pair in physical units. The example HiASTF configurations use `output_length=256`.
