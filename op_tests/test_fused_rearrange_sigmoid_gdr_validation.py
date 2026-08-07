# SPDX-License-Identifier: Apache-2.0

import inspect

import pytest
import torch

from aiter.ops.triton.gated_delta_net.fused_rearrange_sigmoid_gdr import (
    fused_rearrange_sigmoid_gated_delta_rule,
)


def _inputs():
    # Qwen3.6-27B TP2 non-interleaved layout: Hg=8, H=24, K=V=128.
    tokens, key_heads, value_heads, dim = 1, 8, 24, 128
    qkv = torch.empty(tokens, 2 * key_heads * dim + value_heads * dim)
    gates = torch.empty(tokens, value_heads)
    weights = torch.empty(value_heads)
    state = torch.empty(2, value_heads, dim, dim)
    indices = torch.ones(tokens, dtype=torch.int32)
    cu_seqlens = torch.tensor([0, 1], dtype=torch.int32)
    return qkv, gates, weights, state, indices, cu_seqlens


def _call(**overrides):
    qkv, gates, weights, state, indices, cu_seqlens = _inputs()
    args = {
        "A_log": weights,
        "a": gates,
        "b": gates,
        "dt_bias": weights,
        "qkv": qkv,
        "key_dim": 8 * 128,
        "value_dim": 24 * 128,
        "head_k_dim": 128,
        "head_v_dim": 128,
        "initial_state": state,
        "inplace_final_state": True,
        "cu_seqlens": cu_seqlens,
        "ssm_state_indices": indices,
        "min_valid_state_index": 1,
    }
    args.update(overrides)
    return fused_rearrange_sigmoid_gated_delta_rule(**args)


def test_vllm_null_block_capability_is_explicit():
    signature = inspect.signature(fused_rearrange_sigmoid_gated_delta_rule)
    parameter = signature.parameters["min_valid_state_index"]
    # Preserve stock AITER's non-negative slot convention unless a vLLM
    # adapter explicitly requests slot one as the first valid state.
    assert parameter.default == 0


@pytest.mark.parametrize(
    ("override", "match"),
    [
        ({"qkv": torch.empty(1, 1, 1)}, "qkv must be 2D"),
        ({"key_dim": 1025}, "divisible by their head dims"),
        ({"value_dim": 10 * 128}, "HV divisible by H"),
        ({"a": torch.empty(1, 23)}, "expected a and b shape"),
        ({"A_log": torch.empty(23)}, "expected A_log and dt_bias shape"),
        (
            {"initial_state": torch.empty(2, 24, 128, 127)},
            "initial_state must use",
        ),
        ({"ssm_state_indices": torch.empty(0, dtype=torch.int32)}, "state-index rows"),
        ({"core_attn_out": torch.empty(1)}, "needs at least"),
        ({"min_valid_state_index": 1.0}, "must be an int"),
    ],
)
def test_qwen_tp2_shape_validation_fails_before_launch(override, match):
    with pytest.raises((TypeError, ValueError), match=match):
        _call(**override)
