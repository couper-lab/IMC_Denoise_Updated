import numpy as np
import pytest


tf = pytest.importorskip("tensorflow")

from IMC_Denoise.checkpoints import range_metadata_path
from IMC_Denoise.IMC_Denoise_main.DeepSNiF import DeepSNiF


def test_small_network_builds_and_predicts():
    denoiser = DeepSNiF(loss_func="mse", network_size="small")
    model = denoiser.buildModel((16, 16, 1))
    prediction = model(np.zeros((1, 16, 16, 1), dtype=np.float32), training=False)
    assert tuple(prediction.shape) == (1, 16, 16, 1)


def test_weight_checkpoint_round_trip(tmp_path):
    weights_name = "marker.weights.h5"
    source = DeepSNiF(
        loss_func="mse",
        weights_name=weights_name,
        weights_dir=tmp_path,
        network_size="small",
    )
    source_model = source.buildModel((16, 16, 1))
    sample = np.ones((1, 16, 16, 1), dtype=np.float32)
    expected = source_model(sample, training=False).numpy()

    weights_path = tmp_path / weights_name
    source_model.save_weights(weights_path)
    np.savez(range_metadata_path(weights_path), range_val=np.asarray(5.0))

    restored = DeepSNiF(
        loss_func="mse",
        weights_name=weights_name,
        weights_dir=tmp_path,
        is_load_weights=True,
        network_size="small",
    )
    actual = restored.trained_model(sample, training=False).numpy()

    np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-6)
    assert float(restored.range_val) == 5.0
