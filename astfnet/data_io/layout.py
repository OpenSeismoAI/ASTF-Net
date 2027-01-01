"""Read split paths and waveform keys from a dataset's own dataset.yaml."""

from dataclasses import dataclass, field
from pathlib import Path

import h5py
from omegaconf import OmegaConf


@dataclass(frozen=True)
class HDF5Fields:
    """HDF5 keys for one waveform triplet."""

    target: str = "target_waveforms"
    egf: str = "egfs"
    astf: str = "astfs"


@dataclass(frozen=True)
class DatasetLayout:
    """Paths relative to the manifest and the fields shared across splits."""

    root: Path
    train: str | None = None
    validation: str | None = None
    test: list[str] = field(default_factory=list)
    fields: HDF5Fields = HDF5Fields()

    def _file(self, split: str, name: str | None) -> Path:
        if not isinstance(name, str) or not name.strip() or Path(name).is_absolute() or ".." in Path(name).parts:
            raise ValueError(f"{self.root / 'dataset.yaml'}: {split} requires a relative file path")
        path = self.root / name
        if not path.is_file():
            raise FileNotFoundError(f"Missing {split} file: {path}")
        return path

    def fit_files(self) -> tuple[Path, Path]:
        """Return the files required for training."""
        return self._file("train", self.train), self._file("validation", self.validation)

    def test_files(self, *, required: bool = False) -> list[Path]:
        """Return the requested test files in manifest order."""
        if not isinstance(self.test, list) or (required and not self.test):
            raise ValueError(f"{self.root / 'dataset.yaml'}: expected a list of test files for evaluation")
        return [self._file("test", name) for name in self.test]


def load_dataset_layout(root: str | Path) -> DatasetLayout:
    """Load the dataset-local manifest."""
    manifest = Path(root) / "dataset.yaml"
    try:
        config = OmegaConf.to_container(OmegaConf.load(manifest), resolve=True)
        if not isinstance(config, dict):
            raise ValueError("expected a mapping of dataset settings")
        version = config.pop("version", None)
        if type(version) is not int or version != 1:
            raise ValueError("expected version: 1")
        fields = HDF5Fields(**config.pop("fields", {}))
        return DatasetLayout(root=manifest.parent, fields=fields, **config)
    except Exception as exc:
        raise ValueError(f"{manifest}: {exc}") from exc


def waveform_arrays(
    handle: h5py.File, fields: HDF5Fields = HDF5Fields()
) -> tuple[h5py.Dataset, h5py.Dataset, h5py.Dataset]:
    """Open the configured arrays and check that the waveform triplets align."""
    try:
        target, egf, astf = (handle[key] for key in (fields.target, fields.egf, fields.astf))
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"{handle.filename}: {exc}") from exc
    for array in (target, egf, astf):
        if not isinstance(array, h5py.Dataset) or array.ndim != 2 or not all(array.shape):
            raise ValueError(f"{handle.filename}: {array.name} must be a nonempty 2-D waveform array")
    if target.shape != egf.shape or len(target) != len(astf):
        raise ValueError(
            f"{handle.filename}: incompatible target, EGF and ASTF shapes {target.shape}, {egf.shape}, {astf.shape}"
        )
    return target, egf, astf
