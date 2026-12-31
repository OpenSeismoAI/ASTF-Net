# ASTF-Net

ASTF-Net is an **open-source deep learning framework** for apparent source time function (ASTF) inversion. It estimates an ASTF from a target seismic waveform and its paired empirical Green’s function (EGF).

You can train a model on HiASTF or use a pretrained checkpoint to predict ASTFs from your own waveform pairs.

## Table of contents

1. [Installation](#installation)
2. [Dataset setup](#dataset-setup)
3. [Training](#training)
4. [Inference with a pretrained model](#inference-with-a-pretrained-model)
5. [Prediction visualizations](#prediction-visualizations)
6. [Evaluation metrics](#evaluation-metrics)
7. [Development and testing](#development-and-testing)

**Already have a checkpoint and paired waveforms?** After [installation](#installation), go straight to [inference](#inference-with-a-pretrained-model). You can skip the HiASTF download and training.

![ASTF-Net overview](https://github.com/user-attachments/assets/c7c4a6e9-006a-447b-b697-31ed34e42424)

## Installation

### Install Git and uv

The commands below use a macOS or Linux shell. Install [Git](https://git-scm.com/downloads), then use the [uv installer](https://docs.astral.sh/uv/getting-started/installation/) if you don’t already have uv.

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Open a new terminal and check that both commands are available.

```bash
git --version
uv --version
```

### Install ASTF-Net

Clone the repository and enter the project directory. The example uses the `dev` branch. If you are following this README on a feature branch, use that branch name in the clone command.

```bash
git clone --branch dev https://github.com/OpenSeismoAI/ASTF-Net.git
cd ASTF-Net
uv sync --locked --python 3.12.10
source .venv/bin/activate
astfnet-train --help
```

The project requires **Python 3.12.10**. The `uv sync` command downloads that version if needed, creates `.venv`, and installs ASTF-Net and its dependencies. The last command should list the `--config`, `--data`, and `--skip-test` options.

Run the remaining commands from the repository root. In a new terminal, run `source .venv/bin/activate` again.

## Dataset setup

### Download HiASTF

Download the seven normalized HDF5 files from [HiASTF on Hugging Face](https://huggingface.co/datasets/pangruncheng/HiASTF/tree/main). The two training variants and three shared test sets take about **26 GB** in total.

```bash
uvx --from huggingface_hub hf download pangruncheng/HiASTF \
  --repo-type dataset \
  --include '*/*_normalize_*.h5' \
  --local-dir data/HiASTF
```

Use the download directory itself as `--data`. For example, `--data data/HiASTF` points to the root of this tree.

```text
data/HiASTF/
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

### Choose a training variant or custom layout

The default `min0` configuration works directly with the downloaded files. To use the duration-balanced `min100` variant, set `TRAIN_VARIANT = "min100"` in [`astfnet/constants.py`](astfnet/constants.py). Both variants use the same three test sets.

For a **custom dataset layout**, edit the following constants in the same file. The editable installation picks up your changes the next time you run training.

| What to configure | Constants |
| --- | --- |
| Subdirectories relative to `--data` | `TRAIN_SUBDIR`, `TEST_SUBDIR` |
| Training and validation filenames under `TRAIN_SUBDIR` | `TRAIN_FILENAME`, `VAL_FILENAME` |
| Test filenames under `TEST_SUBDIR` | `TEST_FILENAMES` |

Each HDF5 file must contain `target_waveforms`, `egfs`, and `astfs`. Keep the target, EGF, and ground-truth ASTF for each example in the same row.

## Training

Choose a YAML configuration for [SimpleCNN](config/config-simplecnn.yaml) or the [CNN-Transformer](config/config-transformer.yaml). Both examples target GPU 0. For a one-epoch CPU run, change these entries in the selected YAML file.

```yaml
device: cpu
gpus: 1
num_workers: 0
batch_size: 128
max_epochs: 1
```

For CPU training, `gpus: 1` tells Lightning to use one CPU device. Start training with the configuration and the dataset root.

```bash
astfnet-train --config config/config-simplecnn.yaml --data data/HiASTF
```

Training evaluates all three test levels by default. Add `--skip-test` to skip that step.

The SimpleCNN example saves checkpoints under `.sdev/output/cnn_dev/version_*/checkpoints/`. Keep the YAML you used for training together with the selected `.ckpt` file. You will need both for inference.

## Inference with a pretrained model

Run the Python examples in order in one session. Start `python` in the activated environment or select that environment as your notebook kernel.

### Load the model

Replace the paths with your training YAML and its matching Lightning checkpoint. The model loads in evaluation mode. Choose `"cpu"` (default), `"cuda:0"` for an NVIDIA GPU, or `"mps"` on a supported Mac.

```python
from astfnet.models import ASTFModule

model = ASTFModule.from_pretrained(
    config_path="/path/to/config.yaml",
    ckpt_path="/path/to/model.ckpt",
    device="cpu",
)
```

### Predict ASTFs

Replace each `...` with a PyTorch tensor. Pair the waveforms by row and keep the batch dimension even for one example. A single HiASTF pair has shape `(1, 256)` for each input.

```python
target_waveform = ...  # (batch_size, num_samples)
egf = ...              # (batch_size, num_samples)

predicted_astfs = model.predict(target_waveform, egf)
print(predicted_astfs.shape)  # (batch_size, output_length)
```

Pass the inputs before log normalization. `predict()` moves them to the model’s device, applies the configured transforms, and returns one ASTF per pair in physical units. Both example configurations use `output_length=256`.

<details>
<summary>Try a batch from the downloaded HiASTF dataset</summary>

After loading the model, run this example in place of the tensor placeholders above. It reads the first 32 pairs from test level 1 and their labels for the plots and metrics below.

```python
from pathlib import Path

import h5py
import torch
from astfnet.constants import TEST_FILENAMES, TEST_SUBDIR

path = Path("data/HiASTF") / TEST_SUBDIR / TEST_FILENAMES[0]
with h5py.File(path, "r") as data:
    target_waveform = torch.from_numpy(data["target_waveforms"][:32])
    egf = torch.from_numpy(data["egfs"][:32])
    actual_astfs = data["astfs"][:32]

predicted_astfs = model.predict(target_waveform, egf)
```

</details>

The [inference notebook](notebooks/inference_examples.ipynb) demonstrates random inputs and all three mini HiASTF test levels. Update the checkpoint and data paths in the notebook to match your files.

## Prediction visualizations

Both plotting functions accept PyTorch tensors or NumPy arrays and return Matplotlib figures. Set `dt` to the interval between samples in seconds. The example assumes a sampling rate of 100 Hz.

```python
import matplotlib.pyplot as plt
from astfnet.prediction_plots import plot_summary, plot_waveforms

dt = 0.01
waveforms = plot_waveforms(target_waveform, egf, predicted_astfs, dt=dt, examples=6)
plt.show()
```

The waveform figure compares the target with its reconstruction and shows their correlation, the EGF, the predicted ASTF, and its duration. Pass `actual=actual_astfs` to overlay ground truth or `phase=phase_labels` to group examples by P and S phase.

To compare durations and correlations across a batch, use `actual_astfs` from the HiASTF example or supply your own labels in the same shape, row order, and physical units as `predicted_astfs`.

```python
summary = plot_summary(predicted_astfs, actual_astfs, dt=dt)
summary.savefig("summary.pdf", bbox_inches="tight")  # Optional
plt.show()
```

To display multiple test levels side by side, pass a list of prediction batches and a matching list of label batches in the same order.

## Evaluation metrics

Use `astfnet.utils` to compute metrics directly. D80 measures the time to reach 80% of the cumulative absolute ASTF area. `astf_cc` compares predicted and true ASTFs. `reconstruction_cc` compares the reconstructed and recorded target waveforms.

```python
from astfnet.utils import duration_at_cumulative_area, duration_errors, reconstruct_waveforms, waveform_cc

predicted_d80 = duration_at_cumulative_area(predicted_astfs, dt)
actual_d80 = duration_at_cumulative_area(actual_astfs, dt)
relative_errors, fit_r2 = duration_errors(actual_d80, predicted_d80)
astf_cc = waveform_cc(actual_astfs, predicted_astfs)
reconstructed, reconstruction_cc, shifts = reconstruct_waveforms(target_waveform, egf, predicted_astfs, dt)
```

## Development and testing

To contribute, install the development tools, enable the Git hooks, and run the test suite from the repository root.

```bash
uv sync --locked --extra dev
pre-commit install
pytest tests/
```

See the [contributing guide](CONTRIBUTING.md) for the development workflow.
