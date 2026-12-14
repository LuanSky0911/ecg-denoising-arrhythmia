import numpy as np
import pytest

from src.data.noise import add_noise, measure_snr
from src.utils.metrics import pearson_r, prd, rmse, snr_db, snr_improvement


@pytest.fixture
def sig():
    rng = np.random.default_rng(0)
    clean = np.sin(np.linspace(0, 12 * np.pi, 1024)) + 0.2
    return clean, rng


def test_rmse_known_value():
    a = np.zeros((2, 4))
    b = np.array([[1, 1, 1, 1], [2, 0, 0, 0]], dtype=float)
    np.testing.assert_allclose(rmse(a, b), [1.0, 1.0])


def test_perfect_reconstruction(sig):
    clean, _ = sig
    assert rmse(clean, clean) == 0
    assert prd(clean, clean) == 0
    assert pearson_r(clean, clean) == pytest.approx(1.0)


def test_snr_matches_noise_module(sig):
    clean, rng = sig
    for target in (-10, -1, 3, 7):
        noisy = add_noise(clean, rng.normal(size=clean.shape), target)
        assert snr_db(clean, noisy) == pytest.approx(measure_snr(clean, noisy), abs=1e-9)
        assert snr_db(clean, noisy) == pytest.approx(target, abs=0.1)


def test_snr_improvement_and_prd(sig):
    clean, rng = sig
    noise = rng.normal(size=clean.shape)
    noisy = clean + noise
    half = clean + 0.5 * noise  # sai số giảm một nửa -> +6.02 dB
    assert snr_improvement(clean, noisy, half) == pytest.approx(20 * np.log10(2), abs=1e-9)
    assert prd(clean, half) == pytest.approx(100 * np.sqrt(np.sum((0.5 * noise) ** 2) / np.sum(clean ** 2)))


def test_pearson_scale_invariant_and_batched(sig):
    clean, rng = sig
    batch = np.stack([clean, clean + rng.normal(size=clean.shape)])
    r = pearson_r(batch, 3 * batch + 1)
    assert r.shape == (2,)
    np.testing.assert_allclose(r, 1.0)
    assert pearson_r(clean, -clean) == pytest.approx(-1.0)
