#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""TP2 correctness and ABBA timing for the production raw-Gemma gamma op."""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import socket
import statistics
import traceback
from pathlib import Path
from typing import Any, Callable

import torch
import triton
import triton.language as tl


HIDDEN = 5120
GROUP = 128


@triton.jit
def _dual_gamma_kernel(
    raw0, raw1, gamma0, gamma1, N: tl.constexpr, BLOCK: tl.constexpr
):
    offset = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    first = offset < N
    second = (offset >= N) & (offset < 2 * N)
    i0 = offset
    i1 = offset - N
    value0 = tl.load(raw0 + i0, mask=first).to(tl.float32)
    value1 = tl.load(raw1 + i1, mask=second).to(tl.float32)
    tl.store(gamma0 + i0, value0 + 1.0, mask=first)
    tl.store(gamma1 + i1, value1 + 1.0, mask=second)


def _launch_dual_gamma(tensors: dict[str, torch.Tensor]) -> None:
    _dual_gamma_kernel[(triton.cdiv(2 * HIDDEN, 256),)](
        tensors["raw0"],
        tensors["raw1"],
        tensors["gamma0"],
        tensors["gamma1"],
        N=HIDDEN,
        BLOCK=256,
        num_warps=4,
    )


def _port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _p95(values: list[float]) -> float:
    ordered = sorted(values)
    return ordered[max(0, math.ceil(0.95 * len(ordered)) - 1)]


def _check(actual: torch.Tensor, expected: torch.Tensor) -> dict[str, Any]:
    a = actual.float()
    e = expected.float()
    finite = a.isfinite() & e.isfinite()
    max_abs = 0.0
    if finite.any():
        max_abs = float((a[finite] - e[finite]).abs().max().item())
    masks_equal = bool(
        torch.equal(a.isfinite(), e.isfinite())
        and torch.equal(a.isnan(), e.isnan())
        and torch.equal(a.isinf(), e.isinf())
    )
    both_inf = a.isinf() & e.isinf()
    inf_sign_equal = bool(
        not both_inf.any()
        or torch.equal(a[both_inf].signbit(), e[both_inf].signbit())
    )
    return {
        "bitwise_equal": bool(
            torch.equal(
                actual.contiguous().view(torch.uint8),
                expected.contiguous().view(torch.uint8),
            )
        ),
        "semantic_equal": masks_equal and inf_sign_equal and max_abs == 0.0,
        "max_abs_finite": max_abs,
        "finite_nan_inf_masks_equal": masks_equal,
        "inf_sign_equal": inf_sign_equal,
    }


def _outputs(device: torch.device, fp8: torch.dtype) -> dict[str, dict[str, torch.Tensor]]:
    common = lambda: {
        "q": torch.empty(1, HIDDEN, dtype=fp8, device=device),
        "res": torch.empty(1, HIDDEN, dtype=torch.bfloat16, device=device),
        "scale": torch.empty(1, HIDDEN // GROUP, dtype=torch.float32, device=device),
    }
    allreduce = common()
    allreduce["side"] = torch.empty(
        1, HIDDEN, dtype=torch.bfloat16, device=device
    )
    bf16 = common()
    bf16["side"] = torch.empty(1, HIDDEN, dtype=torch.bfloat16, device=device)
    return {"allreduce": allreduce, "bf16": bf16}


def _event_us(fn: Callable[[], None], iterations: int) -> float:
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iterations):
        fn()
    end.record()
    end.synchronize()
    return float(start.elapsed_time(end) * 1000.0 / iterations)


def _abba(
    baseline: Callable[[], None],
    candidate: Callable[[], None],
    align: Callable[[], None],
    warmup: int,
    iterations: int,
    repeats: int,
) -> dict[str, Any]:
    for _ in range(warmup):
        baseline()
        candidate()
    torch.cuda.synchronize()
    a: list[float] = []
    b: list[float] = []
    for repeat in range(repeats):
        ordered = ((baseline, a), (candidate, b))
        if repeat & 1:
            ordered = tuple(reversed(ordered))
        for fn, samples in ordered:
            align()
            samples.append(_event_us(fn, iterations))
    am = statistics.median(a)
    bm = statistics.median(b)
    return {
        "baseline_raw_us": a,
        "candidate_raw_us": b,
        "baseline_median_us": am,
        "candidate_median_us": bm,
        "baseline_p95_us": _p95(a),
        "candidate_p95_us": _p95(b),
        "speedup": am / bm,
        "saving_us": am - bm,
    }


def _worker(
    rank: int,
    world: int,
    init_method: str,
    warmup: int,
    iterations: int,
    repeats: int,
    queue,
) -> None:
    try:
        import aiter
        import torch.distributed as dist
        from aiter.dist.parallel_state import (
            destroy_distributed_environment,
            destroy_model_parallel,
            ensure_model_parallel_initialized,
            get_tp_group,
            graph_capture,
            init_distributed_environment,
            set_custom_all_reduce,
        )
        from aiter.utility.dtypes import fp8

        device = torch.device(f"cuda:{rank}")
        torch.cuda.set_device(device)
        set_custom_all_reduce(True)
        init_distributed_environment(
            world_size=world,
            rank=rank,
            local_rank=rank,
            distributed_init_method=init_method,
        )
        ensure_model_parallel_initialized(world, 1)
        tp = get_tp_group()
        ca = tp.device_communicator.ca_comm
        if ca is None or ca.disabled:
            raise RuntimeError("AITER custom all-reduce unavailable")

        marker = torch.zeros(1, device=device)

        def align() -> None:
            dist.all_reduce(marker, group=tp.device_group)

        index = torch.arange(HIDDEN, dtype=torch.float32, device=device)
        tensors = {
            "input0": (
                ((index % 251) - 125) / 96 + rank * 0.03125
            ).reshape(1, HIDDEN).to(torch.bfloat16),
            "input1": (
                ((index % 193) - 96) / 72 - rank * 0.046875
            ).reshape(1, HIDDEN).to(torch.bfloat16),
            "res0": (((index % 127) - 63) / 80).reshape(1, HIDDEN).to(torch.bfloat16),
            "res1": (((index % 89) - 44) / 64).reshape(1, HIDDEN).to(torch.bfloat16),
            "raw0": (((index % 257) - 128) / 512).to(torch.bfloat16),
            "raw1": (((index % 211) - 105) / 384).to(torch.bfloat16),
            "gamma0": torch.empty(HIDDEN, dtype=torch.bfloat16, device=device),
            "gamma1": torch.empty(HIDDEN, dtype=torch.bfloat16, device=device),
        }

        def native(
            op_index: int,
            mode: str,
            candidate: bool,
            out: dict[str, torch.Tensor],
            registered: bool,
        ) -> None:
            reg = 0 if registered else ca._pool["input"].data_ptr
            reg_bytes = 0 if registered else ca._pool["input"].max_size
            common = (
                ca._ptr,
                tensors[f"input{op_index}"],
                tensors[f"res{op_index}"],
                out["res"],
                out["q"],
                out["scale"],
                tensors[f"raw{op_index}"] if candidate else tensors[f"gamma{op_index}"],
                1e-6,
                GROUP,
                reg,
                reg_bytes,
                True,
                int(out["side"].data_ptr()) if mode == "bf16" else 0,
                int(out["side"].data_ptr()) if mode == "allreduce" else 0,
            )
            if candidate:
                aiter.fused_allreduce_rmsnorm_quant_per_group_weight_bias_1(*common)
            else:
                aiter.fused_allreduce_rmsnorm_quant_per_group(*common)

        def pair(
            candidate: bool,
            out: dict[str, dict[str, torch.Tensor]],
            registered: bool,
        ) -> Callable[[], None]:
            def run() -> None:
                if not candidate:
                    _launch_dual_gamma(tensors)
                native(0, "allreduce", candidate, out["allreduce"], registered)
                native(1, "bf16", candidate, out["bf16"], registered)

            return run

        def reset(kind: str) -> None:
            if kind == "random":
                tensors["raw0"].copy_(((index % 257) - 128) / 512)
                tensors["raw1"].copy_(((index % 211) - 105) / 384)
            elif kind == "finite_extreme":
                values = torch.tensor(
                    [-16, -2, -1.0078125, -1, -0.9921875, 0, 1, 16],
                    dtype=torch.bfloat16,
                    device=device,
                )
                tensors["raw0"].copy_(values[index.long() % values.numel()])
                tensors["raw1"].copy_(values[(index.long() + 3) % values.numel()])
            elif kind == "nan_inf":
                reset("random")
                tensors["raw0"][0] = float("inf")
                tensors["raw0"][1] = float("-inf")
                tensors["raw0"][2] = float("nan")
                tensors["raw1"][127] = float("inf")
                tensors["raw1"][128] = float("nan")
            else:
                raise ValueError(kind)

        correctness: dict[str, Any] = {}
        for kind in ("random", "finite_extreme", "nan_inf"):
            reset(kind)
            baseline_out = _outputs(device, fp8)
            candidate_out = _outputs(device, fp8)
            pair(False, baseline_out, False)()
            pair(True, candidate_out, False)()
            torch.cuda.synchronize()
            checks = {
                mode: {
                    name: _check(candidate_out[mode][name], value)
                    for name, value in baseline_out[mode].items()
                }
                for mode in ("allreduce", "bf16")
            }
            correctness[kind] = checks

        reset("random")
        eager_out = {"baseline": _outputs(device, fp8), "candidate": _outputs(device, fp8)}
        eager = _abba(
            pair(False, eager_out["baseline"], False),
            pair(True, eager_out["candidate"], False),
            align,
            warmup,
            iterations,
            repeats,
        )

        # Compile the pointwise baseline and both native symbols before capture.
        pair(False, eager_out["baseline"], False)()
        pair(True, eager_out["candidate"], False)()
        torch.cuda.synchronize()

        def capture(fn: Callable[[], None]):
            graph = torch.cuda.CUDAGraph()
            with graph_capture() as context:
                with torch.cuda.graph(graph, stream=context.stream):
                    fn()
            torch.cuda.synchronize()
            return graph

        graph_out = {"baseline": _outputs(device, fp8), "candidate": _outputs(device, fp8)}
        baseline_graph = capture(pair(False, graph_out["baseline"], True))
        candidate_graph = capture(pair(True, graph_out["candidate"], True))
        baseline_graph.replay()
        candidate_graph.replay()
        torch.cuda.synchronize()
        graph_checks = {
            mode: {
                name: _check(graph_out["candidate"][mode][name], value)
                for name, value in graph_out["baseline"][mode].items()
            }
            for mode in ("allreduce", "bf16")
        }
        graph_timing = _abba(
            baseline_graph.replay,
            candidate_graph.replay,
            align,
            warmup,
            iterations,
            repeats,
        )
        queue.put(
            {
                "rank": rank,
                "device": torch.cuda.get_device_name(rank),
                "correctness": correctness,
                "graph_correctness": graph_checks,
                "timing": {"eager": eager, "graph": graph_timing},
            }
        )
        destroy_model_parallel()
        destroy_distributed_environment()
    except BaseException:
        queue.put({"rank": rank, "error": traceback.format_exc()})
        raise


def _critical(rows: list[dict[str, Any]], execution: str) -> dict[str, Any]:
    baseline = [
        max(sample)
        for sample in zip(
            *(row["timing"][execution]["baseline_raw_us"] for row in rows)
        )
    ]
    candidate = [
        max(sample)
        for sample in zip(
            *(row["timing"][execution]["candidate_raw_us"] for row in rows)
        )
    ]
    am = statistics.median(baseline)
    bm = statistics.median(candidate)
    return {
        "baseline_critical_raw_us": baseline,
        "candidate_critical_raw_us": candidate,
        "baseline_median_us": am,
        "candidate_median_us": bm,
        "speedup": am / bm,
        "saving_us": am - bm,
        "saving_ms_for_48_layers": (am - bm) * 48 / 1000,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--repeats", type=int, default=15)
    parser.add_argument("--json-output", required=True, type=Path)
    args = parser.parse_args()
    world = 2
    context = mp.get_context("spawn")
    queue = context.Queue()
    init_method = f"tcp://127.0.0.1:{_port()}"
    processes = [
        context.Process(
            target=_worker,
            args=(
                rank,
                world,
                init_method,
                args.warmup,
                args.iterations,
                args.repeats,
                queue,
            ),
        )
        for rank in range(world)
    ]
    for process in processes:
        process.start()
    rows = [queue.get(timeout=900) for _ in processes]
    for process in processes:
        process.join(timeout=900)
    errors = [row for row in rows if "error" in row]
    report: dict[str, Any] = {
        "metadata": {
            "world_size": world,
            "shape": [1, HIDDEN],
            "group_size": GROUP,
            "warmup": args.warmup,
            "iterations": args.iterations,
            "repeats": args.repeats,
            "order": "alternating AB/BA with TP barrier",
            "candidate": "production independent compile-time weight_bias=1 op",
        },
        "ranks": sorted(rows, key=lambda row: row["rank"]),
    }
    if errors:
        report["errors"] = errors
    else:
        report["aggregate"] = {
            execution: _critical(report["ranks"], execution)
            for execution in ("eager", "graph")
        }
    args.json_output.write_text(json.dumps(report, indent=2) + "\n")
    if errors:
        raise SystemExit("rank failure; inspect JSON")
    print(json.dumps(report["aggregate"], indent=2))


if __name__ == "__main__":
    main()
