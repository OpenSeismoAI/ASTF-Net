"""Dataset classes for ASTF-Net."""

from pathlib import Path
from typing import Any, Dict, Optional

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset

from astfnet.data_io.augmentation import load_augmenter
from astfnet.data_io.layout import HDF5Fields, waveform_arrays

EPSILON_FOR_LOG = 1.0


class SeismicDatasetHDF5(Dataset):
    """Load waveform triplets from HDF5, with target and EGF inputs and an ASTF label."""

    _cached_augment_params = None

    def __init__(
        self,
        hdf5_file: str | Path,
        augmentation_params: Optional[Dict[str, Any]] = None,
        log_normalize_astf: bool = True,
        log_normalize_input: bool = True,
        fields: HDF5Fields = HDF5Fields(),
    ) -> None:
        """Initialize the dataset.

        Args:
            hdf5_file: Path to HDF5 file containing seismic data.
            augmentation_params: Augmentation config.
            log_normalize_astf: Whether to log-normalize ASTF.
            log_normalize_input: Whether to log-normalize input waveforms.
            fields: HDF5 dataset keys for target, EGF, and ASTF waveforms.
        """
        self.hdf5_file = hdf5_file

        with h5py.File(self.hdf5_file, "r") as hf:
            target, egf, astf = waveform_arrays(hf, fields)
            self.target_waveforms = target[:]
            self.egfs = egf[:]
            self.astfs = astf[:]

        self.augmenter = load_augmenter(augmentation_params or {})
        self.log_normalize_astf = log_normalize_astf
        self.log_normalize_input = log_normalize_input
        self.epsilon = EPSILON_FOR_LOG

    def log_normalize(self, x: torch.Tensor) -> torch.Tensor:
        """Signed log normalization."""
        return torch.sign(x) * torch.log(torch.abs(x) + self.epsilon)

    def __len__(self: "SeismicDatasetHDF5") -> int:
        """Return dataset length."""
        return len(self.target_waveforms)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        """Get a sample from the dataset.

        Args:
            idx: Sample index.

        Returns:
            Dict: Dict containing target, egf, and astf tensors.
        """
        target_waveform = torch.tensor(self.target_waveforms[idx], dtype=torch.float32).unsqueeze(0)
        egf = torch.tensor(self.egfs[idx], dtype=torch.float32).unsqueeze(0)
        astf = self.astfs[idx]

        # normalize inputs
        if self.log_normalize_input:
            target_waveform = self.log_normalize(target_waveform)
            egf = self.log_normalize(egf)

        # normalize ASTF
        if self.log_normalize_astf:
            astf = np.sign(astf) * np.log(np.abs(astf) + self.epsilon)

        astf = torch.tensor(astf, dtype=torch.float32)

        # augmentation
        if self.augmenter is not None:
            target_waveform, _ = self.augmenter(target_waveform, lengths=torch.tensor([1.0]))
            egf, _ = self.augmenter(egf, lengths=torch.tensor([1.0]))

        return {
            "target": target_waveform.squeeze(0),
            "egf": egf.squeeze(0),
            "astf": astf,
        }
