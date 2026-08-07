# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[1]
INCLUDE_DIR = REPO_ROOT / "csrc" / "include"
ARCH_HEADER = INCLUDE_DIR / "custom_all_reduce_arch.h"
CUSTOM_AR_HEADER = INCLUDE_DIR / "custom_all_reduce.cuh"


@pytest.mark.parametrize(
    ("target_define", "expected_enabled"),
    [
        ("__GFX12__", True),
        ("__gfx1200__", True),
        ("__gfx1201__", True),
        ("__gfx942__", False),
    ],
)
def test_custom_allreduce_gfx12_preprocessor_branch(
    target_define: str, expected_enabled: bool
) -> None:
    """Exercise the exact preprocessor branch without compiling a GPU kernel."""
    compiler = shutil.which("c++") or shutil.which("clang++")
    if compiler is None:
        pytest.fail("a C++ preprocessor is required for this static test")

    probe = f"""
#include \"{ARCH_HEADER.name}\"
#if AITER_CUSTOM_AR_GFX12
aiter_custom_ar_gfx12_enabled
#else
aiter_custom_ar_gfx12_disabled
#endif
"""
    command = [
        compiler,
        "-E",
        "-P",
        "-x",
        "c++",
        f"-I{INCLUDE_DIR}",
        "-U__GFX12__",
        "-U__gfx1200__",
        "-U__gfx1201__",
        f"-D{target_define}=1",
        "-",
    ]
    result = subprocess.run(
        command,
        input=probe,
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    expected = (
        "aiter_custom_ar_gfx12_enabled"
        if expected_enabled
        else "aiter_custom_ar_gfx12_disabled"
    )
    unexpected = (
        "aiter_custom_ar_gfx12_disabled"
        if expected_enabled
        else "aiter_custom_ar_gfx12_enabled"
    )
    assert expected in result.stdout
    assert unexpected not in result.stdout


def test_custom_allreduce_sync_uses_arch_helper() -> None:
    source = CUSTOM_AR_HEADER.read_text(encoding="utf-8")
    assert '#include "custom_all_reduce_arch.h"' in source
    assert "AITER_CUSTOM_AR_GFX12_SIGNAL_LANE_FENCE" in source
    assert "AITER_CUSTOM_AR_GFX12_TP2_PEER_ONLY_SYNC" in source
    assert "AITER_CUSTOM_AR_GFX12_TP2_SKIP_START_FENCE" in source
    # Generic start-sync contributes the block-wide and experimental
    # signal-lane sites, generic end-sync contributes one, and the independent
    # TP2 peer-only path contributes its guarded producer fence.
    assert source.count("__threadfence_system();") == 4
    assert "defined(__gfx12__)" not in source


@pytest.mark.parametrize(("override", "expected"), [(None, 0), ("0", 0), ("1", 1)])
def test_custom_allreduce_signal_lane_fence_preprocessor_switch(
    override: str | None, expected: int
) -> None:
    """The experimental fence narrowing must remain opt-in."""
    compiler = shutil.which("c++") or shutil.which("clang++")
    if compiler is None:
        pytest.fail("a C++ preprocessor is required for this static test")

    probe = f"""
#include \"{ARCH_HEADER.name}\"
#if AITER_CUSTOM_AR_GFX12_SIGNAL_LANE_FENCE == {expected}
aiter_custom_ar_signal_lane_fence_expected
#else
aiter_custom_ar_signal_lane_fence_unexpected
#endif
"""
    command = [
        compiler,
        "-E",
        "-P",
        "-x",
        "c++",
        f"-I{INCLUDE_DIR}",
    ]
    if override is not None:
        command.append(f"-DAITER_CUSTOM_AR_GFX12_SIGNAL_LANE_FENCE={override}")
    command.append("-")
    result = subprocess.run(
        command,
        input=probe,
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "aiter_custom_ar_signal_lane_fence_expected" in result.stdout
    assert "aiter_custom_ar_signal_lane_fence_unexpected" not in result.stdout
