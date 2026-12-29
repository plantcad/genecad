"""pin_triton_kernels: one configuration per autotuned kernel, or a loud failure."""

import sys
from types import ModuleType, SimpleNamespace

import pytest

from src.kernel_pinning import PINNED, pin_triton_kernels


def config(num_warps=4, num_stages=3, **kwargs):
    return SimpleNamespace(kwargs=kwargs, num_warps=num_warps, num_stages=num_stages)


class Tuned:
    def __init__(self, configs):
        self.configs = list(configs)
        self.cache = {("key",): self.configs[0]}


@pytest.fixture
def fake(monkeypatch):
    module = ModuleType("fake_kernels")
    module.matmul = Tuned(
        [
            config(BLOCK_SIZE_M=128, BLOCK_SIZE_K=64, num_warps=8),
            config(BLOCK_SIZE_M=64, BLOCK_SIZE_K=32, num_warps=4, num_stages=4),
            config(BLOCK_SIZE_M=64, BLOCK_SIZE_K=32, num_warps=2, num_stages=4),
        ]
    )
    module.norm = Tuned([config(num_warps=w) for w in (1, 2, 4, 8)])
    module.plain = object()
    monkeypatch.setitem(sys.modules, "fake_kernels", module)
    return module


def test_each_kernel_keeps_exactly_the_listed_configuration(fake):
    pinned = pin_triton_kernels(
        {
            "fake_kernels.matmul": {
                "BLOCK_SIZE_M": 64,
                "BLOCK_SIZE_K": 32,
                "num_warps": 4,
            },
            "fake_kernels.norm": {"num_warps": 8},
        }
    )
    assert len(fake.matmul.configs) == 1 and fake.matmul.configs[0].num_warps == 4
    assert fake.matmul.configs[0].kwargs["BLOCK_SIZE_M"] == 64
    assert [c.num_warps for c in fake.norm.configs] == [8]
    assert (
        fake.matmul.cache == {} and fake.norm.cache == {}
    )  # no earlier timing survives
    assert set(pinned) == {"fake_kernels.matmul", "fake_kernels.norm"}


def test_pinning_twice_is_harmless(fake):
    table = {"fake_kernels.norm": {"num_warps": 8}}
    pin_triton_kernels(table)
    pin_triton_kernels(table)
    assert [c.num_warps for c in fake.norm.configs] == [8]


@pytest.mark.parametrize(
    "table, message",
    [
        (
            {"fake_kernels.norm": {"num_warps": 3}},
            "0 of its 4",
        ),  # no such configuration
        ({"fake_kernels.matmul": {"BLOCK_SIZE_M": 64}}, "2 of its 3"),  # ambiguous
        ({"fake_kernels.plain": {"num_warps": 8}}, "not an autotuned"),
        ({"fake_kernels.missing": {"num_warps": 8}}, "Cannot pin"),
        ({"no_such_module.kernel": {"num_warps": 8}}, "Cannot pin"),
    ],
)
def test_anything_but_one_match_fails_loudly(fake, table, message):
    before = list(fake.norm.configs)
    with pytest.raises(RuntimeError, match=message):
        pin_triton_kernels(table)
    assert fake.norm.configs == before


def test_the_shipped_table_covers_the_kernels_the_encoder_tunes():
    """Measured on an H100: these six are the autotuned kernels a PlantCAD2 forward pass runs."""
    assert set(PINNED) == {
        "mamba_ssm.ops.triton.ssd_bmm._bmm_chunk_fwd_kernel",
        "mamba_ssm.ops.triton.ssd_chunk_scan._chunk_scan_fwd_kernel",
        "mamba_ssm.ops.triton.ssd_chunk_state._chunk_state_fwd_kernel",
        "mamba_ssm.ops.triton.ssd_chunk_state._chunk_cumsum_fwd_kernel",
        "mamba_ssm.ops.triton.ssd_state_passing._state_passing_fwd_kernel",
        "flash_attn.ops.triton.layer_norm._layer_norm_fwd_1pass_kernel",
    }
