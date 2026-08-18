from pathlib import Path

import pytest

from IMC_Denoise.checkpoints import range_metadata_path, validate_weights_name


@pytest.mark.parametrize(
    ("weights_name", "expected"),
    [
        ("marker.weights.h5", "marker_range_val.npz"),
        ("marker.hdf5", "marker_range_val.npz"),
        ("marker.h5", "marker_range_val.npz"),
    ],
)
def test_range_metadata_path(weights_name, expected):
    assert range_metadata_path(Path("models") / weights_name) == Path("models") / expected


def test_new_checkpoints_require_unambiguous_weight_suffix():
    assert validate_weights_name("marker.weights.h5", loading=False) == "marker.weights.h5"
    with pytest.raises(ValueError, match=r"\.weights\.h5"):
        validate_weights_name("marker.keras", loading=False)


@pytest.mark.parametrize("weights_name", ["marker.weights.h5", "marker.hdf5", "marker.h5"])
def test_legacy_hdf5_names_remain_loadable(weights_name):
    assert validate_weights_name(weights_name, loading=True) == weights_name


def test_keras_full_model_name_is_not_misidentified_as_weights():
    with pytest.raises(ValueError, match="Unsupported weights filename"):
        validate_weights_name("marker.keras", loading=True)
