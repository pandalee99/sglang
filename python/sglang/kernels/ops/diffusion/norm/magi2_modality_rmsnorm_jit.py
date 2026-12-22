# SPDX-License-Identifier: Apache-2.0
"""JIT CUDA width-3072 modality RMSNorm kernels for magi-2-preview.

``try_magi2_modality_rmsnorm`` is bit-exact with ATen (``--fmad=false``);
``try_magi2_mhc_mix_input_rmsnorm`` fuses the 4-stream ``mhc.mix_input`` sum
into the same pass and is not bit-exact, so callers gate it on ``lossless``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import cache_once, load_jit, make_cpp_args
from sglang.kernels.ops.diffusion.common.magi2_cuda import (
    can_use_magi2_fp32,
    can_use_magi2_norm_weights,
    can_use_magi2_rows,
)

if TYPE_CHECKING:
    from tvm_ffi.module import Module


@cache_once
def _module(weight_dtype: torch.dtype) -> Module:
    args = make_cpp_args(weight_dtype)
    return load_jit(
        "magi2_modality_rmsnorm",
        *args,
        cuda_files=["diffusion/magi2_modality_rmsnorm.cuh"],
        cuda_wrappers=[
            ("run_norm", f"sglang::magi2_modality_rmsnorm<sglang::{args}>"),
            ("run_mix_norm", f"sglang::magi2_mhc_mix_input_rmsnorm<sglang::{args}>"),
        ],
        extra_cuda_cflags=["--fmad=false"],
    )


def try_magi2_modality_rmsnorm(
    x: torch.Tensor,
    weight: torch.Tensor,
    modality_ids: torch.Tensor | None,
    eps: float,
) -> torch.Tensor | None:
    """Bit-exact BF16 modality RMSNorm for width 3072."""
    if not (
        can_use_magi2_rows(x, tail=(3072,))
        and can_use_magi2_norm_weights(x, weight, modality_ids, 3072)
    ):
        return None
    output = torch.empty_like(x)
    _module(weight.dtype).run_norm(output, x, weight, modality_ids, eps)
    return output


def try_magi2_mhc_mix_input_rmsnorm(
    streams: torch.Tensor,
    h_pre: torch.Tensor,
    alpha_pre: torch.Tensor,
    bias_pre: torch.Tensor,
    weight: torch.Tensor,
    modality_ids: torch.Tensor | None,
    matmul_scale: float,
    eps: float,
) -> torch.Tensor | None:
    """Fused 4-stream ``mhc.mix_input`` + modality RMSNorm; not bit-exact, gate on ``lossless``."""
    if not (
        can_use_magi2_rows(streams, tail=(4, 3072))
        and can_use_magi2_norm_weights(streams, weight, modality_ids, 3072)
        and type(h_pre) is torch.Tensor
        and h_pre.shape == (streams.shape[0], 4)
        and h_pre.device == streams.device
        and h_pre.dtype == torch.float32
        and h_pre.stride(1) == 1
        and h_pre.stride(0) >= 4
        and can_use_magi2_fp32(alpha_pre, device=streams.device, shape=(1,))
        and can_use_magi2_fp32(bias_pre, device=streams.device, shape=(4,))
    ):
        return None
    output = streams.new_empty((streams.shape[0], 3072))
    _module(weight.dtype).run_mix_norm(
        output,
        streams,
        h_pre,
        alpha_pre,
        bias_pre,
        weight,
        modality_ids,
        matmul_scale,
        eps,
    )
    return output
