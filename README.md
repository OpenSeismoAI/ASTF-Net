# ASTF-Net

ASTF-Net is an open-source deep learning framework for apparent source time function (ASTF) inversion. It estimates an ASTF from a target seismic waveform and the corresponding empirical Green’s function (EGF).

Train a model on HiASTF-mini or use a pretrained checkpoint to predict ASTFs from your own waveform data.

## Table of contents

1. [Installation](#installation)
2. [Quickstart with HiASTF-mini](#quickstart-with-hiastf-mini)
3. [Dataset setup](#dataset-setup)
4. [Training](#training)
5. [Inference with a pretrained model](#inference-with-a-pretrained-model)
6. [Prediction visualizations](#prediction-visualizations)
7. [Evaluation metrics](#evaluation-metrics)
8. [Development and testing](#development-and-testing)
9. [Citation](#citation)
10. [License](#license)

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

## Quickstart with HiASTF-mini

Run the full example from the repository root.

```bash
./scripts/quickstart.sh
```

The script downloads HiASTF-mini if needed, trains SimpleCNN for one epoch, and evaluates the saved checkpoint on all three test sets. It selects CUDA when PyTorch can use it, MPS on supported Macs, or CPU. To force a CPU run, use `ASTFNET_DEVICE=cpu ./scripts/quickstart.sh`.

Each run creates a new directory under `outputs/`. The script prints the path to `evaluation/`, which contains `scores.csv`, a summary plot, and one waveform plot per test set.

## Dataset setup

Each HiASTF training example is a waveform triplet consisting of a target waveform, an EGF, and a ground-truth ASTF. The model takes the target and EGF as inputs and learns to predict the ASTF.

### Download HiASTF-mini

The quickstart uses HiASTF-mini, a subset with training, validation, and three test files. The download includes the `dataset.yaml` manifest that ASTF-Net reads from the dataset root. [HiASTF-mini on Hugging Face](https://huggingface.co/datasets/OpenSeismoAI/HiASTF-mini)

```bash
uvx --from huggingface_hub hf download OpenSeismoAI/HiASTF-mini \
  --repo-type dataset \
  --local-dir data/HiASTF-mini
```

For larger runs, see the complete dataset, which includes both normalized and unnormalized data. [Original HiASTF dataset on Hugging Face](https://huggingface.co/datasets/pangruncheng/HiASTF)

### Describe a dataset with `dataset.yaml`

The directory you pass to `--data` must contain a `dataset.yaml` manifest. HiASTF-mini ships with the manifest shown below.

```yaml
version: 1
train: Train_new_3_pairs_Samezero256_normalize_vr_ratio2_min0_2.h5
validation: Validation_new_3_pairs_Samezero256_normalize_vr_ratio2_min0_2.h5
test:
  - test_set/Test_level1_new_3_pairs_Samezero256_normalize_vr_1.h5
  - test_set/Test_level2_new_3_pairs_Samezero256_normalize_vr_1.h5
  - test_set/Test_level3_new_3_pairs_Samezero256_normalize_vr_1.h5
fields:
  target: target_waveforms
  egf: egfs
  astf: astfs
```
If you prepare your own dataset, include a manifest with paths relative to the dataset root.

Training requires one `train` and one `validation` file. The optional `test` list sets the evaluation order. Training uses each test filename stem as its metric prefix, so use distinct stems. A dataset used only for checkpoint evaluation needs just `version` and `test` if it uses the default HDF5 keys. The optional `fields` mapping applies to every split. Its defaults are `target_waveforms`, `egfs`, and `astfs` for `target`, `egf`, and `astf`. Each array has shape `(examples, samples)`, and row `i` must describe the same example in all three arrays. The target and EGF widths must match, and the ASTF width must match the model output.

## Training

To run training manually for one epoch on CPU, make a copy of the SimpleCNN config and set the following values in the copy. [SimpleCNN config](config/config-simplecnn.yaml)

```bash
cp config/config-simplecnn.yaml config-simplecnn-mini.yaml
```

```yaml
device: cpu
gpus: 1
num_workers: 0
batch_size: 128
max_epochs: 1
```

For CPU training, `gpus: 1` tells Lightning to use one CPU device. Once you’ve saved the settings, run the quickstart.

```bash
astfnet-train --config config-simplecnn-mini.yaml --data data/HiASTF-mini
```

Training ends with evaluation on each configured test file. Add `--skip-test` to run training and validation only.

To try the CNN-Transformer, start with its config and apply the same settings for a one-epoch CPU run. [CNN-Transformer config](config/config-transformer.yaml)

Each run saves its resolved `config.yaml` and a `checkpoints/` directory. For SimpleCNN, look under `.sdev/output/cnn_dev/version_*/`. Pair the YAML with `best-epoch=*.ckpt` for the lowest validation loss or `last.ckpt` for the final epoch of that run.

To evaluate an existing checkpoint, pass its saved training config and the dataset root to `astfnet-evaluate`. The command reads the test files listed in `dataset.yaml` and saves scores and plots in the output directory.

```bash
astfnet-evaluate \
  --data data/HiASTF-mini \
  --config /path/to/config.yaml \
  --checkpoint /path/to/model.ckpt \
  --output outputs/evaluation
```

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
<summary>Try a batch from HiASTF-mini</summary>

After loading the model, run this example in place of the tensor placeholders above. It reads the first 32 waveform triplets from test level 1 and keeps the ground-truth ASTFs for the plots and metrics below.

```python
import h5py
import torch
from astfnet.data_io.layout import load_dataset_layout, waveform_arrays

layout = load_dataset_layout("data/HiASTF-mini")
with h5py.File(layout.test_files(required=True)[0], "r") as data:
    targets, egfs, astfs = waveform_arrays(data, layout.fields)
    target_waveform = torch.from_numpy(targets[:32])
    egf = torch.from_numpy(egfs[:32])
    actual_astfs = astfs[:32]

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
