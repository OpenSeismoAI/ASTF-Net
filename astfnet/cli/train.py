import argparse
import json
import logging
import os
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path
from typing import Any, cast

import pytorch_lightning as pl
import torch
from omegaconf import DictConfig, OmegaConf
from pytorch_lightning.callbacks import EarlyStopping, LearningRateMonitor, ModelCheckpoint
from pytorch_lightning.loggers import TensorBoardLogger

from astfnet.constants import resolve_data_paths
from astfnet.data_io.datamodule import SeismicDataModule
from astfnet.models import ASTFModule
from astfnet.models.optimizer import OptimizerFactory
from astfnet.models.scheduler import SchedulerFactory

logger = logging.getLogger(__name__)


def _training_config(path: str, seed: int | None) -> dict[str, Any]:
    """Apply the seed override before resolving YAML references."""
    config = OmegaConf.load(path)
    if not isinstance(config, DictConfig):
        raise ValueError("Config must be a YAML mapping")
    config.seed = config.get("seed", 42) if seed is None else seed
    if type(config.seed) is not int or not 0 <= config.seed < 2**32:
        raise ValueError("seed must be an integer between 0 and 4294967295")
    return cast(dict[str, Any], OmegaConf.to_container(config, resolve=True, throw_on_missing=True))


class SaveRunConfig(pl.Callback):
    """Save the resolved training YAML and source revision beside the TensorBoard logs."""

    def on_fit_start(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        """Write once after Lightning has assigned the run directory."""
        log_dir = trainer.log_dir  # Lightning broadcasts this property across all ranks.
        if not trainer.is_global_zero or log_dir is None:
            return
        run_dir = Path(log_dir)
        run_dir.mkdir(parents=True, exist_ok=True)
        root = Path(__file__).resolve().parents[2]
        commit = dirty = None
        if (root / ".git").exists():
            try:
                commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
                dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=root))
            except (OSError, subprocess.CalledProcessError):
                logger.warning("Could not read the Git revision")
        metadata = {
            "git_commit": commit,
            "git_dirty": dirty,
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "lightning": version("pytorch-lightning"),
            "device": str(pl_module.device),
        }
        OmegaConf.save(dict(pl_module.hparams), run_dir / "config.yaml")
        (run_dir / "run.json").write_text(json.dumps(metadata, indent=2) + "\n")


def main() -> None:
    """Main function to train the ASTF-net model."""
    logging.basicConfig(stream=sys.stdout, level=logging.INFO)
    parser = argparse.ArgumentParser(description="Train ASTF-net with PyTorch Lightning.")
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to config YAML file",
    )
    parser.add_argument(
        "--data",
        type=str,
        required=True,
        help="Path to data directory",
    )
    parser.add_argument(
        "--skip-test",
        action="store_true",
        default=False,
        help="Skip test-set evaluation after training",
    )
    parser.add_argument("--seed", type=int, help="Override the training seed (default: 42)")
    args = parser.parse_args()

    try:
        config = _training_config(args.config, args.seed)
    except OSError as exc:
        parser.error(f"cannot read --config {args.config!r}: {exc.strerror}")
    except ValueError as exc:
        parser.error(str(exc))

    pl.seed_everything(config["seed"], workers=True)

    # Resolve canonical data file paths from --data CLI argument
    data_path = args.data
    resolved = resolve_data_paths(data_path)
    train_dhf5_file = resolved["train_hdf5_file"]
    val_hdf5_file = resolved["val_hdf5_file"]
    test_hdf5_files = resolved["test_hdf5_files"]

    max_epochs = config["max_epochs"]

    augmentation_params = {
        "augmentations": config.get("augmentations", config.get("data_augmentations", [])),
        "max_augmentations": int(config.get("max_augmentations", 0)),
    }

    datamodule = SeismicDataModule(
        train_hdf5_file=train_dhf5_file,
        val_hdf5_file=val_hdf5_file,
        test_hdf5_files=test_hdf5_files,
        batch_size=config.get("batch_size", 32),
        num_workers=config.get("num_workers", 2),
        log_normalize_astf=config.get("log_normalize_astf", True),
        log_normalize_input=config.get("log_normalize_input", True),
        augmentation_params=augmentation_params,
    )

    # Build optimizer and scheduler factories from config
    optimizer_factory = OptimizerFactory.from_config(config)
    scheduler_factory = SchedulerFactory.from_config(config)

    # Model (auto-selected by config["model_name"])
    scheduler_name = scheduler_factory.name if scheduler_factory is not None else "none"
    logger.info(
        f"Instantiating model {config['model_name']} with optimizer {optimizer_factory.name} and scheduler {scheduler_name}..."
    )
    model = ASTFModule(config, optimizer_factory=optimizer_factory, scheduler_factory=scheduler_factory)

    device = config["device"]
    gpus = config["gpus"]

    tb_logger = TensorBoardLogger(save_dir=config["tb_output_dir"], name=config["tb_exp_name"])

    # --- Callbacks ---
    early_stop_callback = EarlyStopping(
        monitor=config["callbacks"]["early_stopping"]["monitor"],
        patience=config["callbacks"]["early_stopping"]["patience"],
        mode=config["callbacks"]["early_stopping"]["mode"],
        min_delta=config["callbacks"]["early_stopping"]["min_delta"],
        verbose=config["callbacks"]["early_stopping"]["verbose"],
    )

    lr_monitor = LearningRateMonitor(logging_interval="step")  # Log LR every step

    checkpoint_callback = ModelCheckpoint(
        monitor=config["callbacks"]["model_checkpoint"]["monitor"],
        mode=config["callbacks"]["model_checkpoint"]["mode"],
        save_top_k=config["callbacks"]["model_checkpoint"]["save_top_k"],
        filename=config["callbacks"]["model_checkpoint"]["filename"],
        save_last=True,  # Save the last checkpoint as well
    )

    trainer = pl.Trainer(
        max_epochs=max_epochs,
        accelerator=device,
        devices=gpus,
        default_root_dir="outputs",
        log_every_n_steps=10,
        logger=tb_logger,
        callbacks=[early_stop_callback, lr_monitor, checkpoint_callback, SaveRunConfig()],
    )

    logger.info("Starting training...")
    trainer.fit(model, datamodule=datamodule)

    # --- Test-set evaluation ---
    skip_test = args.skip_test
    if not skip_test:
        logger.info("Starting evaluation on test sets...")
        test_files = datamodule.get_test_files()
        if not test_files:
            logger.info(" No test files configured – skipping test evaluation.")
        else:
            for test_file in test_files:
                test_name = os.path.splitext(os.path.basename(test_file))[0]
                logger.info(f"Evaluating on test set: {test_name}")

                model.set_test_prefix(test_name)
                datamodule.set_test_file(test_file)
                trainer.test(model, datamodule=datamodule)


if __name__ == "__main__":
    main()
