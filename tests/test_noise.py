import numpy as np
import pytest

from src.data.noise import (
    NOISE_TYPES, add_noise, measure_snr, random_segment, sample_noise, temporal_split,
)


@pytest.fixture
def rng():
    return np.random.default_rng(0)


@pytest.mark.parametrize("snr", [-10, -5, -1, 0, 3, 5, 7, 10])
def test_snr_exact(rng, snr):
    t = np.arange(1024) / 360
    clean = np.sin(2 * np.pi * 1.2 * t) + 0.3
    noise = rng.normal(size=1024) + 0.5 * np.sin(2 * np.pi * 0.2 * t)
    assert abs(measure_snr(clean, add_noise(clean, noise, snr)) - snr) < 0.1


def test_temporal_split_disjoint():
    x = np.arange(1000)
    tr, te = temporal_split(x, 0.7)
    assert len(tr) == 700 and len(te) == 300
    assert tr.max() < te.min()


def test_random_segment_within_bounds(rng):
    x = np.arange(2000)
    for _ in range(100):
        seg = random_segment(x, 1024, rng)
        assert len(seg) == 1024 and np.all(np.diff(seg) == 1)


def test_mixed_noise_snr(rng):
    pools = {n: rng.normal(size=5000) * (i + 1) for i, n in enumerate(NOISE_TYPES)}
    clean = np.sin(np.linspace(0, 20, 1024))
    for _ in range(20):
        noise = sample_noise(pools, "mix", 1024, rng)
        assert abs(measure_snr(clean, add_noise(clean, noise, -5)) - (-5)) < 0.1


@pytest.mark.data
def test_real_nstdb_snr(raw_dirs, rng):
    from src.data.mitdb import read_lead
    from src.data.noise import load_noise

    ecg, _ = read_lead(raw_dirs["mitdb"], 100)
    for name in NOISE_TYPES:
        _, test_part = temporal_split(load_noise(raw_dirs["nstdb"], name, channel=0))
        for snr in (-10, 0, 10):
            seg = ecg[:1024]
            noisy = add_noise(seg, random_segment(test_part, 1024, rng), snr)
            assert abs(measure_snr(seg, noisy) - snr) < 0.1
