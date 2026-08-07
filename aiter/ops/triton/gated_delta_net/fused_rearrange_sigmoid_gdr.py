# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Songlin Yang, Yu Zhang
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
#
# Adapted from flash-linear-attention / vLLM (see _triton_kernels copy).

from __future__ import annotations

import torch
import triton

from aiter.ops.triton._triton_kernels.gated_delta_rule.decode.fused_rearrange_sigmoid_gdr import (
    fused_rearrange_sigmoid_gated_delta_rule_update_kernel,
)


def fused_rearrange_sigmoid_gated_delta_rule(
    A_log: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    dt_bias: torch.Tensor,
    qkv: torch.Tensor,
    key_dim: int,
    value_dim: int,
    head_k_dim: int,
    head_v_dim: int,
    beta: float = 1.0,
    threshold: float = 20.0,
    scale: float | None = None,
    initial_state: torch.Tensor | None = None,
    inplace_final_state: bool = True,
    cu_seqlens: torch.LongTensor | None = None,
    ssm_state_indices: torch.Tensor | None = None,
    num_accepted_tokens: torch.Tensor | None = None,
    use_qk_l2norm_in_kernel: bool = False,
    is_kda: bool = False,
    core_attn_out: torch.Tensor | None = None,
    min_valid_state_index: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Fused Triton sigmoid-gated delta rule over packed QKV (decode-oriented).
    """
    if qkv.ndim != 2:
        raise ValueError(f"qkv must be 2D, got ndim={qkv.ndim}")
    if head_k_dim <= 0 or head_v_dim <= 0:
        raise ValueError("head dimensions must be positive")
    if key_dim % head_k_dim != 0 or value_dim % head_v_dim != 0:
        raise ValueError("key_dim/value_dim must be divisible by their head dims")
    H = key_dim // head_k_dim
    HV = value_dim // head_v_dim
    if H <= 0 or HV <= 0 or HV % H != 0:
        raise ValueError(
            f"expected grouped heads with HV divisible by H, got H={H}, HV={HV}"
        )
    expected_shape = (qkv.shape[0], key_dim * 2 + value_dim)
    if qkv.shape != expected_shape:
        raise ValueError(f"expected qkv shape {expected_shape}, got {qkv.shape}")
    if qkv.stride(-1) != 1:
        raise ValueError("qkv must be contiguous in its last dimension")
    if not isinstance(min_valid_state_index, int):
        raise TypeError("min_valid_state_index must be an int")
    if scale is None:
        scale = head_k_dim**-0.5
    else:
        assert scale > 0, "scale must be positive"

    B = 1
    T = qkv.shape[0]
    K = head_k_dim
    V = head_v_dim
    N = B if cu_seqlens is None else len(cu_seqlens) - 1

    expected_gate_shape = (T, HV)
    if a.shape != expected_gate_shape or b.shape != expected_gate_shape:
        raise ValueError(
            f"expected a and b shape {expected_gate_shape}, got "
            f"a={tuple(a.shape)}, b={tuple(b.shape)}"
        )
    if A_log.shape != (HV,) or dt_bias.shape != (HV,):
        raise ValueError(
            f"expected A_log and dt_bias shape {(HV,)}, got "
            f"A_log={tuple(A_log.shape)}, dt_bias={tuple(dt_bias.shape)}"
        )

    BK, BV = triton.next_power_of_2(K), min(triton.next_power_of_2(V), 32)
    NK, NV = triton.cdiv(K, BK), triton.cdiv(V, BV)
    assert NK == 1, "NK > 1 is not supported yet"
    num_stages = 3
    num_warps = 4

    if inplace_final_state and ssm_state_indices is None:
        raise ValueError(
            "ssm_state_indices is required when inplace_final_state=True "
            "(kernel indexes final state slots per token)."
        )
    if ssm_state_indices is not None:
        if ssm_state_indices.ndim not in (1, 2):
            raise ValueError("ssm_state_indices must be 1D or 2D")
        if ssm_state_indices.shape[0] < N:
            raise ValueError(
                f"expected at least {N} state-index rows, got "
                f"{ssm_state_indices.shape[0]}"
            )
    if initial_state is not None:
        expected_state_tail = (HV, V, K)
        if (
            initial_state.ndim != 4
            or initial_state.shape[-3:] != expected_state_tail
        ):
            raise ValueError(
                "initial_state must use [slots, HV, V, K] layout with tail "
                f"{expected_state_tail}, got {tuple(initial_state.shape)}"
            )
        if initial_state.stride(-1) != 1:
            raise ValueError("initial_state must be contiguous in its last dimension")
    required_output_elements = NK * B * T * HV * V
    if core_attn_out is not None:
        if not core_attn_out.is_contiguous():
            raise ValueError("core_attn_out must be contiguous")
        if core_attn_out.numel() < required_output_elements:
            raise ValueError(
                f"core_attn_out needs at least {required_output_elements} elements, "
                f"got {core_attn_out.numel()}"
            )

    o = (
        core_attn_out[:required_output_elements].view(NK, B, T, HV, V)
        if core_attn_out is not None
        else qkv.new_empty(NK, B, T, HV, V)
    )
    if inplace_final_state:
        if initial_state is None:
            raise ValueError("initial_state is required when inplace_final_state=True")
        final_state = initial_state
    else:
        st_dtype = initial_state.dtype if initial_state is not None else qkv.dtype
        final_state = qkv.new_empty(T, HV, V, K, dtype=st_dtype)

    stride_init_state_token = (
        int(initial_state.stride(0)) if initial_state is not None else 0
    )
    stride_final_state_token = int(final_state.stride(0))

    if ssm_state_indices is None:
        stride_indices_seq, stride_indices_tok = 1, 1
    elif ssm_state_indices.ndim == 1:
        stride_indices_seq, stride_indices_tok = ssm_state_indices.stride(0), 1
    else:
        stride_indices_seq, stride_indices_tok = ssm_state_indices.stride()

    stride_qkv_l, stride_qkv_hd = qkv.stride()

    grid = (NK, NV, N * HV)
    fused_rearrange_sigmoid_gated_delta_rule_update_kernel[grid](
        A_log=A_log,
        a=a.contiguous(),
        b=b.contiguous(),
        dt_bias=dt_bias,
        beta=beta,
        threshold=threshold,
        qkv=qkv,
        o=o,
        h0=initial_state,
        ht=final_state,
        cu_seqlens=cu_seqlens,
        ssm_state_indices=ssm_state_indices,
        num_accepted_tokens=num_accepted_tokens,
        scale=scale,
        N=N,
        T=T,
        B=B,
        H=H,
        HV=HV,
        K=K,
        V=V,
        BK=BK,
        BV=BV,
        stride_qkv_l=stride_qkv_l,
        stride_qkv_hd=stride_qkv_hd,
        stride_init_state_token=stride_init_state_token,
        stride_final_state_token=stride_final_state_token,
        stride_indices_seq=stride_indices_seq,
        stride_indices_tok=stride_indices_tok,
        MIN_VALID_STATE_INDEX=min_valid_state_index,
        INPLACE_FINAL_STATE=inplace_final_state,
        USE_QK_L2NORM_IN_KERNEL=use_qk_l2norm_in_kernel,
        IS_KDA=is_kda,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    o = o.squeeze(0)
    return o, final_state
