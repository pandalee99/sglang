# SPDX-License-Identifier: Apache-2.0
import torch

SUPPORTED_MAGI2_CUDA_CAPABILITIES = ((9, 0), (12, 0))


def can_use_magi2_cuda(x: torch.Tensor, *, dtype: torch.dtype = torch.bfloat16) -> bool:
    """The JIT paths are validated for eager SM90 and SM120 inference."""
    return (
        not torch.compiler.is_compiling()
        and not torch.is_grad_enabled()
        and type(x) is torch.Tensor
        and x.is_cuda
        and torch.version.cuda is not None
        and x.dtype == dtype
        and torch.cuda.get_device_capability(x.device)
        in SUPPORTED_MAGI2_CUDA_CAPABILITIES
    )


def can_use_magi2_triton(x: torch.Tensor) -> bool:
    """The Triton paths run on any eager CUDA BF16 tensor."""
    return (
        not torch.compiler.is_compiling()
        and not torch.is_grad_enabled()
        and type(x) is torch.Tensor
        and x.is_cuda
        and torch.version.cuda is not None
        and x.dtype == torch.bfloat16
    )


def can_use_magi2_refiner_cuda(x: torch.Tensor) -> bool:
    """The BF16 JIT paths are validated for eager SM90 and SM120 inference."""
    return can_use_magi2_cuda(x, dtype=torch.bfloat16)


def can_use_magi2_rows(
    x: torch.Tensor,
    *,
    tail: tuple[int, ...],
    dtype: torch.dtype = torch.bfloat16,
    min_rows: int = 16,
    align: int = 8,
) -> bool:
    """Whether ``x`` is a contiguous ``[rows, *tail]`` tensor the JIT paths accept."""
    return (
        can_use_magi2_cuda(x, dtype=dtype)
        and x.ndim == len(tail) + 1
        and x.shape[0] >= min_rows
        and x.shape[1:] == tail
        and x.is_contiguous()
        and x.data_ptr() % align == 0
    )


def can_use_magi2_fp32(
    x: torch.Tensor,
    *,
    device: torch.device,
    shape: tuple[int, ...],
    parameter: bool = True,
) -> bool:
    types = (torch.Tensor, torch.nn.Parameter) if parameter else (torch.Tensor,)
    return (
        type(x) in types
        and x.shape == shape
        and x.device == device
        and x.dtype == torch.float32
        and x.is_contiguous()
    )


def can_use_magi2_norm_weights(
    x: torch.Tensor,
    weight: torch.Tensor,
    modality_ids: torch.Tensor | None,
    width: int,
) -> bool:
    if not (
        type(weight) in (torch.Tensor, torch.nn.Parameter)
        and weight.device == x.device
        and weight.dtype in (torch.bfloat16, torch.float32)
        and weight.is_contiguous()
    ):
        return False
    if modality_ids is None:
        return weight.shape == (width,)
    return (
        weight.shape == (3 * width,)
        and type(modality_ids) is torch.Tensor
        and modality_ids.device == x.device
        and modality_ids.dtype == torch.int64
        and modality_ids.shape == (x.shape[0],)
        and modality_ids.is_contiguous()
    )
