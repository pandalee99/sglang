# SPDX-License-Identifier: Apache-2.0
import contextlib
import sys
from types import SimpleNamespace
from unittest import mock

import pytest
import torch

from sglang.kernels.ops.diffusion import (
    pack_qkv_destination_major,
    try_magi2_mhc_mix_input_rmsnorm,
    try_magi2_mhc_norm_project,
    try_magi2_modality_rmsnorm,
    try_magi2_preview_qk_norm_rope,
    try_magi2_preview_qkv_norm_rope_pack,
)
from sglang.multimodal_gen.configs.models.dits.magi2 import Magi2PreviewArchConfig
from sglang.multimodal_gen.runtime.managers.forward_context import set_forward_context
from sglang.multimodal_gen.runtime.models.dits.magi2_layers import (
    Magi2ModalityRMSNorm,
    apply_partial_rope,
    modality_runs,
)
from sglang.multimodal_gen.runtime.models.dits.magi2_preview import (
    Magi2MHC,
    Magi2PreviewAttention,
    Magi2PreviewBlock,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=45, stage="base-b-kernel-unit", runner_config="1-gpu-small")
register_cuda_ci(est_time=45, stage="base-b-kernel-unit", runner_config="1-gpu-large")

_HAS_CUDA = torch.version.cuda is not None and torch.cuda.is_available()
_HAS_MAGI2_JIT = _HAS_CUDA and torch.cuda.get_device_capability() in ((9, 0), (12, 0))
_LAYERS = "sglang.multimodal_gen.runtime.models.dits.magi2_layers"
_PREVIEW = "sglang.multimodal_gen.runtime.models.dits.magi2_preview"


def _assert_equal_bits(actual: torch.Tensor, expected: torch.Tensor) -> None:
    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype
    if actual.dtype == torch.bfloat16:
        actual = actual.contiguous().view(torch.int16)
        expected = expected.contiguous().view(torch.int16)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0, equal_nan=True)


def _rmsnorm_ref(
    x: torch.Tensor,
    weight: torch.Tensor,
    modality_ids: torch.Tensor | None,
    eps: float,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    dtype = out_dtype or x.dtype
    xf = x.float()
    xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    width = x.shape[-1]
    if modality_ids is None:
        return (xf * weight.float()).to(dtype)
    w = weight.float().view(-1, width).index_select(0, modality_ids)
    return (xf * w.reshape(-1, *(1,) * (x.dim() - 2), width)).to(dtype)


def _make_weights(width: int, rows: int, modalities: int, dtype: torch.dtype):
    weight = torch.empty(modalities * width, device="cuda", dtype=dtype).uniform_(-2, 2)
    ids = torch.arange(rows, device="cuda") % modalities if modalities > 1 else None
    return weight, ids


def _sorted_modality_ids(rows: int, modalities: int) -> torch.Tensor:
    if modalities == 1:
        return torch.zeros(rows, device="cuda", dtype=torch.long)
    return torch.arange(rows, device="cuda") * modalities // rows


def _quality_ctx(quality: str | None):
    if quality is None:
        return contextlib.nullcontext()
    req = SimpleNamespace(sampling_params=SimpleNamespace(quality=quality))
    return set_forward_context(0, None, forward_batch=req)


def _tiny_preview_block(layer_idx: int, *, hidden_size: int) -> Magi2PreviewBlock:
    head_dim = 64 if hidden_size < 3072 else 128
    cfg = Magi2PreviewArchConfig(
        hidden_size=hidden_size,
        head_dim=head_dim,
        num_attention_heads=hidden_size // head_dim,
        dense_intermediate_size=64,
        moe_num_heads=1,
        moe_num_experts=1,
        moe_expert_intermediate_size=64,
        moe_shared_expert_intermediate_size=64,
        moe_modality_expert_intermediate_size=64,
        moe_top_k=1,
        mm_layers=(0,),
    )
    block = Magi2PreviewBlock(cfg, layer_idx=layer_idx).cuda().to(torch.bfloat16)
    block.mhc_attn.float()
    block.mhc_mlp.float()
    block.mhc_norm.float()
    with torch.no_grad():
        block.mhc_attn.phi_fused.normal_(std=0.02)
        block.mhc_attn.bias_pre.normal_(std=0.2)
        block.mhc_norm.weight.uniform_(-1, 1)
        block.attention.pre_norm.weight.uniform_(-1, 1)
    return block


@pytest.mark.skipif(not _HAS_MAGI2_JIT, reason="requires SM90 or SM120 CUDA")
@torch.inference_mode()
@pytest.mark.parametrize("rows,modalities", [(16, 1), (17, 1), (257, 3)])
@pytest.mark.parametrize("weight_dtype", [torch.bfloat16, torch.float32])
def test_magi2_modality_rmsnorm(rows, modalities, weight_dtype):
    torch.manual_seed(42)
    x = torch.randn(rows, 3072, device="cuda", dtype=torch.bfloat16)
    x[::3, ::4] *= 256
    x[::5, ::2] *= 0.00390625
    x[0].zero_()
    weight, ids = _make_weights(3072, rows, modalities, weight_dtype)
    out = try_magi2_modality_rmsnorm(x, weight, ids, 1e-6)
    assert out is not None
    _assert_equal_bits(out, _rmsnorm_ref(x, weight, ids, 1e-6))


@pytest.mark.skipif(not _HAS_MAGI2_JIT, reason="requires SM90 or SM120 CUDA")
@torch.inference_mode()
def test_magi2_rmsnorm_guards():
    x = torch.randn(17, 3072, device="cuda", dtype=torch.bfloat16)
    weight = torch.ones(3072, device="cuda", dtype=torch.bfloat16)
    assert try_magi2_modality_rmsnorm(x[:, ::2], weight, None, 1e-6) is None
    assert try_magi2_modality_rmsnorm(x[:15], weight, None, 1e-6) is None
    with torch.enable_grad():
        assert try_magi2_modality_rmsnorm(x, weight, None, 1e-6) is None

    streams = torch.randn(17, 4, 3072, device="cuda", dtype=torch.bfloat16)
    mhc = Magi2MHC(num_stream=4, hidden_size=3072).cuda()
    # Match Magi2MHC.project: torch.split produces a non-contiguous (4, 1) view.
    h_pre = torch.randn(17, 24, device="cuda", dtype=torch.float32).split(
        [4, 4, 16], dim=-1
    )[0]
    assert not h_pre.is_contiguous()

    def mix(s=streams, hp=h_pre):
        return try_magi2_mhc_mix_input_rmsnorm(
            s, hp, mhc.alpha_pre, mhc.bias_pre, weight, None, mhc.matmul_scale, 1e-6
        )

    assert mix(s=streams[:15], hp=h_pre[:15]) is None
    assert mix(hp=torch.randn(4, 17, device="cuda").t()) is None
    noncontig = streams.permute(1, 0, 2).contiguous().permute(1, 0, 2)
    assert not noncontig.is_contiguous()
    assert mix(s=noncontig) is None
    with torch.enable_grad():
        assert mix() is None


@pytest.mark.skipif(not _HAS_MAGI2_JIT, reason="requires SM90 or SM120 CUDA")
@torch.inference_mode()
@pytest.mark.parametrize("rows,modalities", [(17, 1), (257, 3)])
@pytest.mark.parametrize("weight_dtype", [torch.bfloat16, torch.float32])
def test_magi2_mhc_mix_input_rmsnorm(rows, modalities, weight_dtype):
    torch.manual_seed(42)
    streams = torch.randn(rows, 4, 3072, device="cuda", dtype=torch.bfloat16)
    mhc = Magi2MHC(num_stream=4, hidden_size=3072).cuda()
    mhc.bias_pre.normal_(std=0.2)
    fused = torch.randn(rows, 24, device="cuda", dtype=torch.float32)
    h_pre = fused.split([4, 4, 16], dim=-1)[0]
    weight, ids = _make_weights(3072, rows, modalities, weight_dtype)
    out = try_magi2_mhc_mix_input_rmsnorm(
        streams,
        h_pre,
        mhc.alpha_pre,
        mhc.bias_pre,
        weight,
        ids,
        mhc.matmul_scale,
        1e-6,
    )
    assert out is not None
    ref = _rmsnorm_ref(mhc.mix_input(streams, h_pre), weight, ids, 1e-6)
    rel = ((out.float() - ref.float()).norm() / ref.float().norm()).item()
    assert rel < 1e-3


@pytest.mark.skipif(not _HAS_MAGI2_JIT, reason="requires SM90 or SM120 CUDA")
@torch.inference_mode()
@pytest.mark.parametrize("rows,modalities", [(16, 1), (17, 1), (257, 3)])
@pytest.mark.parametrize("weight_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("world_size,groups", [(1, 1), (4, 1), (4, 3)])
def test_magi2_preview_qknorm_rope(rows, modalities, weight_dtype, world_size, groups):
    torch.manual_seed(42)
    num_heads = 24
    qkv = torch.randn(rows, 3 * num_heads * 128, device="cuda", dtype=torch.bfloat16)
    qkv[::3, ::4] *= 256
    qkv[::5, ::3] *= 0.00390625
    qkv[0].zero_()
    angles = torch.randn(rows, 48, device="cuda", dtype=torch.float32)
    sin, cos = angles.sin(), angles.cos()
    rope = torch.cat((sin, cos), dim=-1)
    q_weight, ids = _make_weights(128, rows, modalities, weight_dtype)
    k_weight, _ = _make_weights(128, rows, modalities, weight_dtype)

    qv = qkv.view(rows, 3, num_heads, 128)
    q_ref = apply_partial_rope(
        _rmsnorm_ref(qv[:, 0], q_weight, ids, 1e-6, out_dtype=torch.float32), cos, sin
    ).to(torch.bfloat16)
    k_ref = apply_partial_rope(
        _rmsnorm_ref(qv[:, 1], k_weight, ids, 1e-5, out_dtype=torch.float32), cos, sin
    ).to(torch.bfloat16)
    v_ref = qv[:, 2]

    if world_size == 1:
        res = try_magi2_preview_qk_norm_rope(
            qkv, rope, q_weight, k_weight, ids, 1e-6, 1e-5, num_heads=num_heads
        )
        assert res is not None
        _assert_equal_bits(res[0], q_ref)
        _assert_equal_bits(res[1], k_ref)
        return

    group_heads = num_heads // (world_size * groups)
    packed_ref = (
        pack_qkv_destination_major(q_ref, k_ref, v_ref, world_size * groups)
        .view(world_size, groups, rows, group_heads, 3 * 128)
        .transpose(0, 1)
        .contiguous()
    )
    packed = try_magi2_preview_qkv_norm_rope_pack(
        qkv,
        rope,
        q_weight,
        k_weight,
        ids,
        1e-6,
        1e-5,
        num_heads=num_heads,
        world_size=world_size,
        groups=groups,
    )
    assert packed is not None
    _assert_equal_bits(packed, packed_ref)

    # In-place write into a caller-owned staging buffer.
    staging = torch.empty_like(packed_ref)
    in_place = try_magi2_preview_qkv_norm_rope_pack(
        qkv,
        rope,
        q_weight,
        k_weight,
        ids,
        1e-6,
        1e-5,
        num_heads=num_heads,
        world_size=world_size,
        groups=groups,
        out=staging,
    )
    assert in_place is staging
    _assert_equal_bits(staging, packed_ref)


@pytest.mark.skipif(not _HAS_MAGI2_JIT, reason="requires SM90 or SM120 CUDA")
@torch.inference_mode()
def test_magi2_preview_qknorm_rope_guards():
    rows, num_heads, world_size, groups = 16, 24, 4, 3
    qkv = torch.randn(rows, 3 * num_heads * 128, device="cuda", dtype=torch.bfloat16)
    rope = torch.randn(rows, 96, device="cuda", dtype=torch.float32)
    q_weight = torch.ones(128, device="cuda", dtype=torch.float32)
    k_weight = torch.ones_like(q_weight)

    def qk(x=qkv, r=rope, kw=k_weight):
        return try_magi2_preview_qk_norm_rope(
            x, r, q_weight, kw, None, 1e-6, 1e-6, num_heads=num_heads
        )

    def pack(out):
        return try_magi2_preview_qkv_norm_rope_pack(
            qkv,
            rope,
            q_weight,
            k_weight,
            None,
            1e-6,
            1e-6,
            num_heads=num_heads,
            world_size=world_size,
            groups=groups,
            out=out,
        )

    assert qk(x=qkv[:15], r=rope[:15]) is None
    assert qk(kw=k_weight.bfloat16()) is None
    with torch.enable_grad():
        assert qk() is None
    group_heads = num_heads // (world_size * groups)
    bad_shape = torch.empty(
        (groups, world_size, rows, group_heads, 3 * 64),
        device="cuda",
        dtype=torch.bfloat16,
    )
    assert pack(bad_shape) is None
    # 2-byte BF16 offset -> data_ptr() % 8 != 0
    numel = groups * world_size * rows * group_heads * 3 * 128
    misaligned = torch.empty(numel + 1, device="cuda", dtype=torch.bfloat16)[1:].view(
        groups, world_size, rows, group_heads, 3 * 128
    )
    assert misaligned.data_ptr() % 8 != 0
    assert pack(misaligned) is None


@pytest.mark.skipif(not _HAS_CUDA, reason="requires CUDA")
@torch.inference_mode()
@pytest.mark.parametrize("rows,modalities", [(0, 1), (1, 1), (17, 1), (257, 3)])
@pytest.mark.parametrize("weight_dtype", [torch.bfloat16, torch.float32])
def test_magi2_mhc_norm_project(rows, modalities, weight_dtype):
    torch.manual_seed(42)
    width = 12288
    streams = torch.randn(rows, width, device="cuda", dtype=torch.bfloat16)
    weight = torch.empty(
        modalities * width, device="cuda", dtype=weight_dtype
    ).uniform_(-2, 2)
    phi = torch.randn(width, 24, device="cuda", dtype=torch.float32) * 0.02
    if modalities == 1:
        ids = None
        runs = None
    else:
        ids = _sorted_modality_ids(rows, modalities)
        runs = modality_runs(ids)
    out = try_magi2_mhc_norm_project(streams, weight, phi, 1e-6, runs=runs)
    assert out is not None
    if rows == 0:
        assert out.shape == (0, 24)
        return
    ref = torch.matmul(
        _rmsnorm_ref(streams, weight, ids, 1e-6, out_dtype=torch.float32), phi
    )
    rel = ((out - ref).norm() / ref.norm()).item()
    assert rel < 1e-4


@pytest.mark.skipif(not _HAS_CUDA, reason="requires CUDA")
@torch.inference_mode()
def test_magi2_mhc_norm_project_guards():
    rows, width = 32, 128
    streams = torch.randn(rows, width, device="cuda", dtype=torch.bfloat16)
    weight = torch.ones(3 * width, device="cuda", dtype=torch.float32)
    phi = torch.randn(width, 24, device="cuda", dtype=torch.float32)
    bad_calls = [
        # Overlapping runs whose counts sum to rows.
        (streams, weight, phi, [(0, 20, 0), (10, 12, 1)]),
        # Gapped runs.
        (streams, weight, phi, [(0, 10, 0), (12, 20, 1)]),
        # Width not divisible by 64.
        (
            torch.randn(rows, 96, device="cuda", dtype=torch.bfloat16),
            torch.ones(96, device="cuda"),
            torch.randn(96, 24, device="cuda"),
            None,
        ),
        # out_cols > 64.
        (
            streams,
            torch.ones(width, device="cuda"),
            torch.randn(width, 65, device="cuda"),
            None,
        ),
    ]
    for x, w, p, runs in bad_calls:
        assert try_magi2_mhc_norm_project(x, w, p, 1e-6, runs=runs) is None
    with torch.enable_grad():
        assert try_magi2_mhc_norm_project(streams, weight, phi, 1e-6) is None


@pytest.mark.skipif(not _HAS_CUDA, reason="requires CUDA")
@torch.inference_mode()
@pytest.mark.parametrize("layer_idx", [0, 1])
def test_mhc_norm_project_respects_quality_gate(layer_idx):
    block = _tiny_preview_block(layer_idx, hidden_size=256)
    flat = torch.randn(32, 4 * 256, device="cuda", dtype=torch.bfloat16)
    ids = _sorted_modality_ids(32, 3 if layer_idx == 0 else 1)
    ref = block.mhc_attn.project(block.mhc_norm(flat, ids, out_dtype=torch.float32))

    def run():
        return block._project_mhc(flat, block.mhc_attn, ids)

    with mock.patch(
        f"{_PREVIEW}.try_magi2_mhc_norm_project",
        wraps=try_magi2_mhc_norm_project,
    ) as spy:
        for quality in (None, "exact"):
            with _quality_ctx(quality):
                got = run()
            assert spy.call_count == 0
            for a, b in zip(got, ref):
                assert torch.equal(a, b)
        with _quality_ctx("lossless"):
            got = run()
        assert spy.call_count == 1
        for a, b in zip(got, ref):
            rel = ((a - b).norm() / b.norm()).item()
            assert rel < 1e-4


@pytest.mark.skipif(not _HAS_MAGI2_JIT, reason="requires SM90 or SM120 CUDA")
@torch.inference_mode()
@pytest.mark.parametrize("layer_idx", [0, 1])
def test_mhc_mix_input_rmsnorm_respects_quality_gate(layer_idx):
    block = _tiny_preview_block(layer_idx, hidden_size=3072)
    streams = torch.randn(32, 4, 3072, device="cuda", dtype=torch.bfloat16)
    fused = torch.randn(32, 24, device="cuda", dtype=torch.float32)
    h_pre = fused.split([4, 4, 16], dim=-1)[0]
    ids = _sorted_modality_ids(32, 3 if layer_idx == 0 else 1)
    ref = block.attention.pre_norm(block.mhc_attn.mix_input(streams, h_pre), ids)

    def run():
        return block._mix_and_norm(
            streams, block.mhc_attn, h_pre, block.attention.pre_norm, ids
        )

    with mock.patch(
        f"{_PREVIEW}.try_magi2_mhc_mix_input_rmsnorm",
        wraps=try_magi2_mhc_mix_input_rmsnorm,
    ) as spy:
        for quality in (None, "exact"):
            with _quality_ctx(quality):
                assert run() is None
            assert spy.call_count == 0
        with _quality_ctx("lossless"):
            got = run()
        assert spy.call_count == 1
        assert got is not None
        rel = ((got.float() - ref.float()).norm() / ref.float().norm()).item()
        assert rel < 1e-3


@pytest.mark.skipif(not _HAS_MAGI2_JIT, reason="requires SM90 or SM120 CUDA")
@torch.inference_mode()
@pytest.mark.parametrize("modalities", [1, 3])
def test_module_dispatch_rmsnorm_and_preview_attention(modalities):
    torch.manual_seed(7)
    rows = 32
    x = torch.randn(rows, 3072, device="cuda", dtype=torch.bfloat16)
    ids = _sorted_modality_ids(rows, modalities)

    norm = Magi2ModalityRMSNorm(3072, num_modality=modalities).cuda().bfloat16()
    norm.weight.uniform_(-2, 2)
    with mock.patch(
        f"{_LAYERS}.try_magi2_modality_rmsnorm",
        wraps=try_magi2_modality_rmsnorm,
    ) as spy:
        fused = norm(x, ids)
        assert spy.call_count == 1
        # out_dtype=fp32 must bypass the BF16 JIT path.
        norm_fp32 = norm(x, ids, out_dtype=torch.float32)
        assert spy.call_count == 1
        assert norm_fp32.dtype == torch.float32
    with mock.patch(f"{_LAYERS}.try_magi2_modality_rmsnorm", return_value=None):
        eager = norm(x, ids)
    _assert_equal_bits(fused, eager)

    cfg = Magi2PreviewArchConfig(hidden_size=3072, head_dim=128, num_attention_heads=24)
    attn = Magi2PreviewAttention(cfg, num_modality=modalities).cuda().bfloat16()
    attn.q_norm.float()
    attn.k_norm.float()
    attn.q_norm.weight.uniform_(-2, 2)
    attn.k_norm.weight.uniform_(-2, 2)
    angles = torch.randn(rows, 48, device="cuda", dtype=torch.float32)
    rope = torch.cat((angles.sin(), angles.cos()), dim=-1)
    cu_seqlens = torch.tensor([0, rows], device="cuda", dtype=torch.int32)

    captured: dict[str, tuple[torch.Tensor, ...]] = {}

    def _capture_attn(key):
        def _fn(q, k, v, *, cu_seqlens, max_seqlen):
            captured[key] = (q, k, v)
            return v

        return _fn

    with (
        mock.patch.object(attn.attn, "forward", side_effect=_capture_attn("fused")),
        mock.patch(
            f"{_PREVIEW}.try_magi2_preview_qk_norm_rope",
            wraps=try_magi2_preview_qk_norm_rope,
        ) as spy_qk,
    ):
        out_fused = attn(
            x, rope=rope, modality_ids=ids, cu_seqlens=cu_seqlens, max_seqlen=rows
        )
        assert spy_qk.call_count == 1

    with (
        mock.patch.object(attn.attn, "forward", side_effect=_capture_attn("eager")),
        mock.patch(f"{_PREVIEW}.try_magi2_preview_qk_norm_rope", return_value=None),
    ):
        out_eager = attn(
            x, rope=rope, modality_ids=ids, cu_seqlens=cu_seqlens, max_seqlen=rows
        )

    for a, b in zip(captured["fused"], captured["eager"]):
        _assert_equal_bits(a, b)
    _assert_equal_bits(out_fused, out_eager)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
