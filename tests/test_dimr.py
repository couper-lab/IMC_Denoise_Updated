import numpy as np

from IMC_Denoise.Anscombe_transform.Anscombe_transform_functions import (
    Anscombe_forward,
    Anscombe_inverse_direct,
    load_Anscombe_inv_exact_params,
)
from IMC_Denoise.IMC_Denoise_main.DIMR import DIMR


def test_anscombe_package_data_is_available():
    efz, ez = load_Anscombe_inv_exact_params()
    assert efz.ndim == 1
    assert ez.shape == efz.shape
    assert efz.size > 100


def test_direct_anscombe_round_trip():
    image = np.arange(64, dtype=np.float64).reshape(8, 8)
    restored = Anscombe_inverse_direct(Anscombe_forward(image))
    np.testing.assert_allclose(restored, image, rtol=1e-12, atol=1e-12)


def test_dimr_preserves_shape_and_finite_values():
    image = np.full((16, 16), 10.0, dtype=np.float64)
    result = DIMR(n_neighbours=4, n_iter=1, window_size=3).perform_DIMR(image)
    assert result.shape == image.shape
    assert np.isfinite(result).all()
