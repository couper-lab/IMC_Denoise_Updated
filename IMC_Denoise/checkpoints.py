"""Checkpoint naming helpers shared by DeepSNiF and its command-line tools."""

from pathlib import Path


PREFERRED_WEIGHTS_SUFFIX = ".weights.h5"
LEGACY_WEIGHTS_SUFFIXES = (".hdf5", ".h5")


def range_metadata_path(weights_path):
    """Return the normalization sidecar path for a DeepSNiF weights file."""
    path = Path(weights_path)
    for suffix in (PREFERRED_WEIGHTS_SUFFIX,) + LEGACY_WEIGHTS_SUFFIXES:
        if path.name.endswith(suffix):
            stem = path.name[:-len(suffix)]
            return path.with_name(f"{stem}_range_val.npz")
    supported = ", ".join((PREFERRED_WEIGHTS_SUFFIX,) + LEGACY_WEIGHTS_SUFFIXES)
    raise ValueError(f"Unsupported weights filename {path.name!r}; expected one of: {supported}")


def validate_weights_name(weights_name, *, loading):
    """Validate a checkpoint name for a new save or a compatibility load."""
    name = str(weights_name)
    if loading:
        range_metadata_path(name)
    elif not name.endswith(PREFERRED_WEIGHTS_SUFFIX):
        raise ValueError(
            "New DeepSNiF checkpoints must end with "
            f"{PREFERRED_WEIGHTS_SUFFIX!r}. Legacy .hdf5/.h5 files remain load-only."
        )
    return name
