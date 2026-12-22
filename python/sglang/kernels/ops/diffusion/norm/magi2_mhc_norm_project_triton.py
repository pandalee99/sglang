# SPDX-License-Identifier: Apache-2.0
"""Fused mHC RMSNorm + linear projection for magi-2-preview blocks.

Reads BF16 ``[T, K]`` stream rows once and computes the IEEE-754 FP32 dot
product ``(x * gamma) @ phi`` scaled by ``inv_rms`` in one Triton pass, without
materializing the FP32 normalized intermediate. Accumulation order differs
from cuBLAS, so callers gate this behind ``request_allows("lossless")``.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.diffusion.common.magi2_cuda import can_use_magi2_triton


@triton.jit
def _mhc_norm_project_kernel(
    x_ptr,
    gamma_ptr,
    phi_ptr,
    out_ptr,
    rows,
    eps,
    K: tl.constexpr,
    N: tl.constexpr,
    N_PAD: tl.constexpr,
    BM: tl.constexpr,
    BK: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    r = pid * BM + tl.arange(0, BM).to(tl.int64)
    rm = r < rows
    cn = tl.arange(0, N_PAD)
    cm = cn < N
    dk = tl.arange(0, BK)

    acc = tl.zeros([BM, N_PAD], dtype=tl.float32)
    sum_sq = tl.zeros([BM], dtype=tl.float32)
    for k0 in tl.range(0, K, BK):
        x = tl.load(
            x_ptr + r[:, None] * K + (k0 + dk[None, :]),
            mask=rm[:, None],
            other=0.0,
        ).to(tl.float32)
        sum_sq += tl.sum(x * x, axis=1)
        g_vec = tl.load(gamma_ptr + k0 + dk).to(tl.float32)
        phi = tl.load(
            phi_ptr + (k0 + dk[:, None]) * N + cn[None, :],
            mask=cm[None, :],
            other=0.0,
        )
        acc = tl.dot(x * g_vec[None, :], phi, acc, input_precision="ieee")

    inv_rms = tl.rsqrt(sum_sq * (1.0 / K) + eps)
    res = acc * inv_rms[:, None]
    tl.store(
        out_ptr + r[:, None] * N + cn[None, :],
        res,
        mask=rm[:, None] & cm[None, :],
    )


def _supported(
    streams_flat: torch.Tensor, weight: torch.Tensor, phi_fused: torch.Tensor
) -> bool:
    return (
        can_use_magi2_triton(streams_flat)
        and streams_flat.ndim == 2
        and streams_flat.is_contiguous()
        and type(weight) in (torch.Tensor, torch.nn.Parameter)
        and weight.device == streams_flat.device
        and weight.dtype in (torch.float32, torch.bfloat16)
        and weight.is_contiguous()
        and type(phi_fused) in (torch.Tensor, torch.nn.Parameter)
        and phi_fused.device == streams_flat.device
        and phi_fused.dtype == torch.float32
        and phi_fused.ndim == 2
        and phi_fused.is_contiguous()
    )


def _plan_runs(
    runs: list[tuple[int, int, int]] | None,
    *,
    rows: int,
    width: int,
    weight: torch.Tensor,
) -> list[tuple[int, int, int]] | None:
    if runs is None:
        if weight.shape != (width,):
            return None
        return [(0, rows, 0)] if rows > 0 else []
    if weight.ndim != 1 or weight.shape[0] % width != 0:
        return None
    num_modalities = weight.shape[0] // width
    non_empty = []
    for start, count, modality in runs:
        if (
            modality < 0
            or modality >= num_modalities
            or start < 0
            or count < 0
            or start + count > rows
        ):
            return None
        if count > 0:
            non_empty.append((start, count, modality))
    non_empty.sort(key=lambda item: item[0])
    cursor = 0
    for start, count, _ in non_empty:
        if start != cursor:
            return None
        cursor += count
    return non_empty if cursor == rows else None


def try_magi2_mhc_norm_project(
    streams_flat: torch.Tensor,
    weight: torch.Tensor,
    phi_fused: torch.Tensor,
    eps: float,
    runs: list[tuple[int, int, int]] | None = None,
) -> torch.Tensor | None:
    """Fused ``mhc_norm(streams_flat, out_dtype=fp32) @ phi_fused`` for BF16 CUDA rows.

    ``runs`` maps ``(start, count, modality)`` slices to ``weight[modality * K : ...]``.
    """
    if not _supported(streams_flat, weight, phi_fused):
        return None
    rows, width = streams_flat.shape
    phi_k, out_cols = phi_fused.shape
    if (
        phi_k != width
        or width <= 0
        or width % 64 != 0
        or out_cols <= 0
        or out_cols > 64
    ):
        return None
    slices = _plan_runs(runs, rows=rows, width=width, weight=weight)
    if slices is None:
        return None
    out = torch.empty((rows, out_cols), dtype=torch.float32, device=streams_flat.device)
    if rows == 0:
        return out
    n_pad = max(16, triton.next_power_of_2(out_cols))
    with torch.cuda.device(streams_flat.device):
        for start, count, modality in slices:
            _mhc_norm_project_kernel[(triton.cdiv(count, 64),)](
                streams_flat.narrow(0, start, count),
                weight.narrow(0, modality * width, width),
                phi_fused,
                out.narrow(0, start, count),
                count,
                eps,
                K=width,
                N=out_cols,
                N_PAD=n_pad,
                BM=64,
                BK=64,
                num_warps=4,
                num_stages=3,
            )
    return out
