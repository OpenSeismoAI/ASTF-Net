"""Common data constants and path resolution for ASTF-net."""

import os
from typing import Any, Dict, List

# ---------------------------------------------------------------------------
# Canonical file names
# ---------------------------------------------------------------------------

TRAIN_VARIANT = "min0"
TRAIN_SUBDIR = f"EGFs_new_3_with_ASTFs_vr_ratio2_{TRAIN_VARIANT}"
TRAIN_FILENAME = f"Train_new_3_pairs_Samezero256_normalize_vr_ratio2_{TRAIN_VARIANT}_2.h5"
VAL_FILENAME = f"Validation_new_3_pairs_Samezero256_normalize_vr_ratio2_{TRAIN_VARIANT}_2.h5"

TEST_SUBDIR = "test_set"
TEST_FILENAMES: List[str] = [
    "Test_level1_new_3_pairs_Samezero256_normalize_vr_1.h5",
    "Test_level2_new_3_pairs_Samezero256_normalize_vr_1.h5",
    "Test_level3_new_3_pairs_Samezero256_normalize_vr_1.h5",
]


# ---------------------------------------------------------------------------
# Path resolution
# ---------------------------------------------------------------------------


def resolve_data_paths(data_path: str) -> Dict[str, Any]:
    """Derive canonical HDF5 paths from a single data directory.

    Args:
        data_path: HiASTF root directory containing the training variant's
            subdirectory and ``test_set/``. Older datasets can store both
            training and validation files directly under this root.

    Returns:
        Dictionary with keys ``train_hdf5_file``, ``val_hdf5_file``, and
        ``test_hdf5_files`` (a list of paths to all test HDF5 files).
    """
    train_dir = os.path.join(data_path, TRAIN_SUBDIR)
    if not os.path.isdir(train_dir) and all(
        os.path.isfile(os.path.join(data_path, filename)) for filename in (TRAIN_FILENAME, VAL_FILENAME)
    ):
        train_dir = data_path

    test_dir = os.path.join(data_path, TEST_SUBDIR)
    return {
        "train_hdf5_file": os.path.join(train_dir, TRAIN_FILENAME),
        "val_hdf5_file": os.path.join(train_dir, VAL_FILENAME),
        "test_hdf5_files": [os.path.join(test_dir, fname) for fname in TEST_FILENAMES],
    }
