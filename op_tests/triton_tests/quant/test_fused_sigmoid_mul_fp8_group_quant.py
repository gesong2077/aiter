# SPDX-License-Identifier: MIT

import pytest
import torch

import aiter
from aiter.ops.triton.quant import fused_sigmoid_mul_fp8_group_quant


def _reference(
    x: torch.Tensor, gate: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    # Match the compiled vLLM pointwise kernel: BF16 loads are promoted for
    # sigmoid/multiply, then the product is rounded once on its BF16 store.
    gated = (x.float() * torch.sigmoid(gate.float())).to(torch.bfloat16).float()
    grouped = gated.reshape(x.shape[0], x.shape[1] // 128, 128)
    fp8_max = float(torch.finfo(aiter.dtypes.fp8).max)
    scales = torch.maximum(
        grouped.abs().amax(dim=-1),
        torch.tensor(1e-10, device=x.device),
    ) / fp8_max
    quant = torch.clamp(
        grouped / scales.unsqueeze(-1), -fp8_max, fp8_max
    ).to(aiter.dtypes.fp8)
    return quant.reshape_as(x), scales


@pytest.mark.parametrize("num_tokens", [1, 2, 8, 32, 512])
def test_fused_sigmoid_mul_fp8_group_quant_matches_reference(
    num_tokens: int,
) -> None:
    torch.manual_seed(1234 + num_tokens)
    x = (2 * torch.randn(num_tokens, 3072, device="cuda")).to(torch.bfloat16)
    gate = (3 * torch.randn_like(x, dtype=torch.float32)).to(torch.bfloat16)

    expected_q, expected_s = _reference(x, gate)
    actual_q, actual_s = fused_sigmoid_mul_fp8_group_quant(x, gate)

    # PyTorch's runtime f32 divide and Triton's compile-time reciprocal can
    # differ by one f32 ULP. The integrated vLLM benchmark separately checks
    # bit-exact equality against the native _C quantizer.
    torch.testing.assert_close(actual_s, expected_s, rtol=2e-7, atol=0)
    actual_dequant = actual_q.float().reshape(num_tokens, 24, 128)
    actual_dequant *= actual_s.unsqueeze(-1)
    expected_dequant = (
        (x.float() * torch.sigmoid(gate.float()))
        .to(torch.bfloat16)
        .float()
        .reshape(num_tokens, 24, 128)
    )
    # E4M3's largest adjacent-value spacing is 32 scale units.
    assert torch.all(
        (actual_dequant - expected_dequant).abs()
        <= actual_s.unsqueeze(-1) * 16.01
    )
    assert torch.isfinite(expected_q.float()).all()


@pytest.mark.parametrize(
    "shape,group_size",
    [((1, 2048), 128), ((1, 3072), 64)],
)
def test_fused_sigmoid_mul_fp8_group_quant_rejects_unvalidated_shapes(
    shape: tuple[int, int], group_size: int
) -> None:
    x = torch.empty(shape, device="cuda", dtype=torch.bfloat16)
    gate = torch.empty_like(x)
    with pytest.raises(ValueError):
        fused_sigmoid_mul_fp8_group_quant(x, gate, group_size=group_size)
