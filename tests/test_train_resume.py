"""Khôi phục trạng thái RNG khi --resume (lỗi thật trên Kaggle: checkpoint nạp lên GPU)."""

import io

import numpy as np
import pytest
import torch

from src.denoising.train import _rng_state, _set_rng_state

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


@pytest.mark.parametrize("device", DEVICES)
def test_rng_state_roundtrip_through_checkpoint(device: str) -> None:
    """Lưu -> torch.load(map_location=device) -> khôi phục cho cùng chuỗi số ngẫu nhiên."""
    rng, gen = np.random.default_rng(0), torch.Generator().manual_seed(0)
    rng.random(5), torch.rand(5, generator=gen)

    buf = io.BytesIO()
    torch.save({"rng": _rng_state(rng, gen)}, buf)
    expected = (rng.random(3), torch.rand(3, generator=gen), torch.rand(3))

    buf.seek(0)
    st = torch.load(buf, map_location=device, weights_only=False)
    rng2, gen2 = np.random.default_rng(1), torch.Generator().manual_seed(1)
    _set_rng_state(st["rng"], rng2, gen2)

    np.testing.assert_array_equal(rng2.random(3), expected[0])
    assert torch.equal(torch.rand(3, generator=gen2), expected[1])
    assert torch.equal(torch.rand(3), expected[2])
