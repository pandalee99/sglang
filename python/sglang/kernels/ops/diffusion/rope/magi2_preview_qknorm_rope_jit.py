# SPDX-License-Identifier: Apache-2.0
"""Bit-exact JIT CUDA QK-norm + partial RoPE kernels for magi-2-preview.

``try_magi2_preview_qkv_norm_rope_pack`` also writes the group-major Ulysses
staging buffer ``[groups, world_size, tokens, group_heads, 3 * 128]``.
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
        "magi2_preview_qknorm_rope",
        *args,
        cuda_files=["diffusion/magi2_preview_qknorm_rope.cuh"],
        cuda_wrappers=[
            ("run_qk", f"sglang::magi2_preview_qk_norm_rope<sglang::{args}>"),
            ("run_pack", f"sglang::magi2_preview_qkv_norm_rope_pack<sglang::{args}>"),
        ],
        extra_cuda_cflags=["--fmad=false"],
    )


def _check_preview_qk_inputs(
    qkv: torch.Tensor,
    rope: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    modality_ids: torch.Tensor | None,
    num_heads: int,
) -> bool:
    return (
        num_heads > 0
        and can_use_magi2_rows(qkv, tail=(3 * num_heads * 128,))
        and can_use_magi2_fp32(
            rope, device=qkv.device, shape=(qkv.shape[0], 96), parameter=False
        )
        and q_weight.dtype == k_weight.dtype
        and can_use_magi2_norm_weights(qkv, q_weight, modality_ids, 128)
        and can_use_magi2_norm_weights(qkv, k_weight, modality_ids, 128)
    )


def try_magi2_preview_qk_norm_rope(
    qkv: torch.Tensor,
    rope: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    modality_ids: torch.Tensor | None,
    q_eps: float,
    k_eps: float,
    *,
    num_heads: int,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Bit-exact magi-2-preview FP32 QK-norm + partial RoPE -> BF16 ``(q, k)``."""
    if not _check_preview_qk_inputs(
        qkv, rope, q_weight, k_weight, modality_ids, num_heads
    ):
        return None
    q = qkv.new_empty((qkv.shape[0], num_heads, 128))
    k = qkv.new_empty((qkv.shape[0], num_heads, 128))
    _module(q_weight.dtype).run_qk(
        q, k, qkv, rope, q_weight, k_weight, modality_ids, q_eps, k_eps
    )
    return q, k


def try_magi2_preview_qkv_norm_rope_pack(
    qkv: torch.Tensor,
    rope: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    modality_ids: torch.Tensor | None,
    q_eps: float,
    k_eps: float,
    *,
    num_heads: int,
    world_size: int,
    groups: int,
    out: torch.Tensor | None = None,
) -> torch.Tensor | None:
    """Bit-exact QK-norm + partial RoPE fused with Ulysses group-major pack."""
    if not (
        _check_preview_qk_inputs(qkv, rope, q_weight, k_weight, modality_ids, num_heads)
        and world_size > 0
        and groups > 0
        and num_heads % (world_size * groups) == 0
    ):
        return None
    expected_shape = (
        groups,
        world_size,
        qkv.shape[0],
        num_heads // (world_size * groups),
        3 * 128,
    )
    if out is None:
        packed = qkv.new_empty(expected_shape)
    elif (
        type(out) is torch.Tensor
        and out.shape == expected_shape
        and out.device == qkv.device
        and out.dtype == qkv.dtype
        and out.is_contiguous()
        and out.data_ptr() % 8 == 0
    ):
        packed = out
    else:
        return None
    _module(q_weight.dtype).run_pack(
        packed,
        qkv,
        rope,
        q_weight,
        k_weight,
        modality_ids,
        num_heads,
        world_size,
        groups,
        q_eps,
        k_eps,
    )
    return packed
