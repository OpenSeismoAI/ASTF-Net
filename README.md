# ASTF-Net

ASTF-Net is an open-source deep learning framework for apparent source time function (ASTF) inversion. It estimates an ASTF from a target seismic waveform and the corresponding empirical Green’s function (EGF).

Train a model on HiASTF or use a pretrained checkpoint to predict ASTFs from your own waveform data.

## Table of contents

1. [Installation](#installation)
2. [Dataset setup](#dataset-setup)
3. [Training](#training)
4. [Inference with a pretrained model](#inference-with-a-pretrained-model)
5. [Prediction visualizations](#prediction-visualizations)
6. [Evaluation metrics](#evaluation-metrics)
7. [Development and testing](#development-and-testing)
8. [Citation](#citation)
9. [License](#license)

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

Clone the repository and install ASTF-Net. uv creates a virtual environment in `.venv` and downloads Python 3.12.10 if needed.

```bash
git clone https://github.com/OpenSeismoAI/ASTF-Net.git
cd ASTF-Net
uv sync --locked --python 3.12.10
source .venv/bin/activate
astfnet-train --help
```

The last command should display the training options. Run the remaining commands from the repository root. In a new terminal, run `source .venv/bin/activate` again.

> Already have a checkpoint and its training YAML? Go straight to [inference](#inference-with-a-pretrained-model) with your own target and EGF waveforms.

## Dataset setup

Each HiASTF training example is a waveform triplet consisting of a target waveform, an EGF, and a ground-truth ASTF. The model takes the target and EGF as inputs and learns to predict the ASTF.

### Download HiASTF

The full [HiASTF repository on Hugging Face](https://huggingface.co/datasets/pangruncheng/HiASTF/tree/main) is **52.1 GB** and includes both normalized and unnormalized data. The command below downloads only the seven normalized HDF5 files (**26 GB** total), covering training and validation for both `min0` and `min100` and the three shared test sets.

```bash
uvx --from huggingface_hub hf download pangruncheng/HiASTF \
  --repo-type dataset \
  --include '*/*_normalize_*.h5' \
  --local-dir data/HiASTF
```

Pass the download directory to the training command as `--data data/HiASTF`. The default layout works without moving files.

<details>
<summary>Expected HiASTF directory structure</summary>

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

</details>

### Choose a training variant or custom layout

Training uses `min0` by default. To use the duration-balanced `min100` variant, set `TRAIN_VARIANT = "min100"` in [`astfnet/constants.py`](astfnet/constants.py). Both variants share the same three test sets.

For a **custom dataset layout**, edit the following constants in the same file. The editable installation picks up your changes the next time you run training.

| What to configure | Constants |
| --- | --- |
| Subdirectories relative to `--data` | `TRAIN_SUBDIR`, `TEST_SUBDIR` |
| Training and validation filenames under `TRAIN_SUBDIR` | `TRAIN_FILENAME`, `VAL_FILENAME` |
| Test filenames under `TEST_SUBDIR` | `TEST_FILENAMES` |

Each HDF5 file must contain `target_waveforms`, `egfs`, and `astfs`. Use the same row index across all three arrays for each waveform triplet.

## Training

Choose a YAML configuration for [SimpleCNN](config/config-simplecnn.yaml) or the [CNN-Transformer](config/config-transformer.yaml). Both examples target GPU 0. For a one-epoch CPU run, change these entries in the selected YAML file.

```yaml
device: cpu
gpus: 1
num_workers: 0
batch_size: 128
max_epochs: 1
```

For CPU training, `gpus: 1` tells Lightning to use one CPU device. Run the following command for SimpleCNN. For the CNN-Transformer, substitute `config/config-transformer.yaml`.

```bash
astfnet-train --config config/config-simplecnn.yaml --data data/HiASTF
```

Training ends with evaluation on all three test levels. Add `--skip-test` to skip evaluation.

Each run saves its resolved `config.yaml` and a `checkpoints/` directory. For SimpleCNN, look under `.sdev/output/cnn_dev/version_*/`. Pair the YAML with `best-epoch=*.ckpt` for the lowest validation loss or `last.ckpt` for the final epoch of that run.

## Inference with a pretrained model

Run the Python examples in one session. Start `python` in the activated environment or select that environment as your notebook kernel.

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

For inference, you only need the target and EGF waveforms. Replace each `...` with a PyTorch tensor before log normalization. Row `i` in `egf` must correspond to row `i` in `target_waveform`. For a single HiASTF example, keep the batch dimension so both inputs have shape `(1, 256)`.

```python
target_waveform = ...  # (batch_size, num_samples)
egf = ...              # (batch_size, num_samples)

predicted_astfs = model.predict(target_waveform, egf)
print(predicted_astfs.shape)  # (batch_size, output_length)
```

`predict()` moves the inputs to the model’s device, applies the configured transforms, and returns one ASTF in physical units per input row. Both example configurations use `output_length=256`.

<details>
<summary>Try a batch from the downloaded HiASTF dataset</summary>

After loading the model, run this example in place of the tensor placeholders above. It reads the first 32 waveform triplets from test level 1 and keeps the ground-truth ASTFs for the plots and metrics below.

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

## Prediction visualizations

Both plotting functions accept PyTorch tensors or NumPy arrays and return Matplotlib figures. Set `dt` to the interval between samples in seconds. The example assumes a sampling rate of 100 Hz.

```python
import matplotlib.pyplot as plt
from astfnet.prediction_plots import plot_summary, plot_waveforms

dt = 0.01
waveforms = plot_waveforms(target_waveform, egf, predicted_astfs, dt=dt, examples=6)
plt.show()
```

Each row shows a target waveform and its reconstruction, their correlation, the EGF, the predicted ASTF, and its duration. Pass `phase=phase_labels` with one `"P"` or `"S"` label per example to group rows by phase.

Pass `actual=actual_astfs` to overlay ground truth. The figure below shows SimpleCNN predictions for six examples from HiASTF test level 1.

![Six examples showing target waveforms and reconstructions, correlations, EGFs, and predicted and true ASTFs and durations](docs/images/prediction-example.png)

To compare durations and correlations across a batch, use `actual_astfs` from the HiASTF example or supply your own labels in the same shape, row order, and physical units as `predicted_astfs`.

```python
summary = plot_summary(predicted_astfs, actual_astfs, dt=dt)
summary.savefig("summary.pdf", bbox_inches="tight")  # Optional
plt.show()
```

To display multiple test levels side by side, pass a list of prediction batches and a matching list of label batches in the same order.

## Evaluation metrics

You can measure duration and reconstruction quality without ground-truth ASTFs. D80 is the time to reach 80% of the cumulative absolute ASTF area. `reconstruction_cc` is the Pearson correlation between each reconstructed and recorded target waveform.

```python
from astfnet.utils import duration_at_cumulative_area, duration_errors, reconstruct_waveforms, waveform_cc

dt = 0.01  # Seconds per sample at 100 Hz
predicted_d80 = duration_at_cumulative_area(predicted_astfs, dt)
reconstructed, reconstruction_cc, shifts = reconstruct_waveforms(target_waveform, egf, predicted_astfs, dt)
```

If you have `actual_astfs`, compare durations and compute the correlation between each predicted and true ASTF.

```python
actual_d80 = duration_at_cumulative_area(actual_astfs, dt)
relative_errors, fit_r2 = duration_errors(actual_d80, predicted_d80)
astf_cc = waveform_cc(actual_astfs, predicted_astfs)
```

## Development and testing

To contribute, install the development tools, enable the Git hooks, and run the test suite from the repository root.

```bash
uv sync --locked --extra dev
pre-commit install
pytest tests/
```

See the [contributing guide](CONTRIBUTING.md) for the development workflow.

## Citation

If you use ASTF-Net in your research, please cite the software using the author and project details in [CITATION.cff](CITATION.cff).

## License

ASTF-Net is available under the [Apache License 2.0](LICENSE).
