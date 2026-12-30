"""Fix the Triton kernel configurations the PlantCAD2 encoder runs with.

mamba_ssm (Mamba2 SSD) and flash_attn (RMSNorm) tune some kernels at run time: the first call
with a new shape times every candidate configuration and keeps the fastest. The candidates tile
the work differently, so they round differently, and the timing is noisy, worst on a shared GPU.
Measured on one H100 with the same (8, 8192) input in three processes: three different choices
for _chunk_scan_fwd_kernel and logits that differ by up to 0.06. Pinning one configuration per
kernel takes the timing out of the result.

The Mamba2 configurations below need about 50 KB of shared memory, so they compile on every GPU
mamba_ssm supports, including cards with about 100 KB per block.
"""

from __future__ import annotations

import importlib
from typing import Any, Mapping

_MATMUL = {
    "BLOCK_SIZE_M": 64,
    "BLOCK_SIZE_N": 128,
    "BLOCK_SIZE_K": 32,
    "num_warps": 4,
    "num_stages": 4,
}

PINNED: dict[str, dict[str, int]] = {
    "mamba_ssm.ops.triton.ssd_bmm._bmm_chunk_fwd_kernel": _MATMUL,
    "mamba_ssm.ops.triton.ssd_chunk_scan._chunk_scan_fwd_kernel": _MATMUL,
    "mamba_ssm.ops.triton.ssd_chunk_state._chunk_state_fwd_kernel": _MATMUL,
    "mamba_ssm.ops.triton.ssd_chunk_state._chunk_cumsum_fwd_kernel": {
        "BLOCK_SIZE_H": 8
    },
    "mamba_ssm.ops.triton.ssd_state_passing._state_passing_fwd_kernel": {
        "BLOCK_SIZE": 256
    },
    "flash_attn.ops.triton.layer_norm._layer_norm_fwd_1pass_kernel": {"num_warps": 8},
}

_LAUNCH = ("num_warps", "num_stages")


def _matches(config: Any, spec: Mapping[str, int]) -> bool:
    for key, value in spec.items():
        actual = getattr(config, key) if key in _LAUNCH else config.kwargs.get(key)
        if actual != value:
            return False
    return True


def pin_triton_kernels(
    table: Mapping[str, Mapping[str, int]] = PINNED,
) -> dict[str, str]:
    """Restrict each listed autotuned kernel to its one listed configuration.

    Returns {kernel: configuration} for logging. Raises RuntimeError when a kernel is missing,
    is not autotuned, or does not offer exactly one matching configuration, which means the
    installed mamba_ssm or flash_attn differs from the one these choices were made for; running
    on would silently bring the timing back.
    """
    pinned = {}
    for name, spec in table.items():
        module_name, attr = name.rsplit(".", 1)
        try:
            kernel = getattr(importlib.import_module(module_name), attr)
        except (ImportError, AttributeError) as exc:
            raise RuntimeError(f"Cannot pin {name}: {exc}") from exc
        configs = getattr(kernel, "configs", None)
        if configs is None or not hasattr(kernel, "cache"):
            raise RuntimeError(
                f"Cannot pin {name}: it is not an autotuned Triton kernel"
            )
        found = [config for config in configs if _matches(config, spec)]
        if len(found) != 1:
            raise RuntimeError(
                f"Cannot pin {name}: {len(found)} of its {len(configs)} configurations match "
                f"{dict(spec)}"
            )
        kernel.configs = found
        kernel.cache.clear()
        pinned[name] = str(found[0])
    return pinned
