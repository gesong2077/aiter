# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""A/B microbenchmark for the experimental gfx1201 custom-AR fence path.

Build the module before each run.  The optimized variant is intentionally
opt-in and must be rebuilt when the flag changes::

    AITER_REBUILD=2 AITER_GFX1201_CUSTOM_AR_SIGNAL_LANE_FENCE=0 \
        python -c 'import aiter; aiter.meta_size()'
    python op_tests/multigpu_tests/benchmark_gfx1201_custom_allreduce_fence.py

    AITER_REBUILD=2 AITER_GFX1201_CUSTOM_AR_SIGNAL_LANE_FENCE=1 \
        python -c 'import aiter; aiter.meta_size()'
    python op_tests/multigpu_tests/benchmark_gfx1201_custom_allreduce_fence.py

The stress loop changes the registered graph input on every replay and adds
small alternating rank skews.  It validates exact BF16 all-reduce output at
regular intervals so stale peer reads cannot pass unnoticed.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import socket
import time
import traceback
from pathlib import Path
from statistics import median


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _parse_shape(value: str) -> tuple[int, int]:
    try:
        m, n = (int(part) for part in value.split(",", maxsplit=1))
    except (TypeError, ValueError) as exc:
        raise argparse.ArgumentTypeError("shape must be M,N") from exc
    if m <= 0 or n <= 0 or n % 128 != 0:
        raise argparse.ArgumentTypeError("M/N must be positive and N divisible by 128")
    return m, n


def _worker(
    rank: int,
    world_size: int,
    init_method: str,
    shapes: list[tuple[int, int]],
    warmup: int,
    iterations: int,
    repeats: int,
    stress_iterations: int,
    result_queue,
) -> None:
    try:
        import torch
        import torch.distributed as dist

        from aiter.dist.communication_op import (
            tensor_model_parallel_all_reduce,
            tensor_model_parallel_fused_allreduce_rmsnorm_quant_per_group,
        )
        from aiter.dist.parallel_state import (
            destroy_distributed_environment,
            destroy_model_parallel,
            ensure_model_parallel_initialized,
            get_tp_group,
            graph_capture,
            init_distributed_environment,
            set_custom_all_reduce,
        )

        torch.cuda.set_device(rank)
        set_custom_all_reduce(True)
        init_distributed_environment(
            world_size=world_size,
            rank=rank,
            local_rank=rank,
            distributed_init_method=init_method,
        )
        ensure_model_parallel_initialized(world_size, 1)
        tp_group = get_tp_group()
        device_group = tp_group.device_group
        ca_comm = tp_group.device_communicator.ca_comm
        if ca_comm is None or ca_comm.disabled:
            raise RuntimeError("AITER custom all-reduce was not enabled")

        marker = torch.zeros(1, dtype=torch.float32, device=rank)

        def align_ranks() -> None:
            dist.all_reduce(marker, group=device_group)

        def capture_allreduce(inp: torch.Tensor):
            graph = torch.cuda.CUDAGraph()
            with graph_capture() as capture_context:
                with torch.cuda.graph(graph, stream=capture_context.stream):
                    output = tensor_model_parallel_all_reduce(inp)
            torch.cuda.synchronize()
            return graph, output

        def capture_fused(inp, residual, weight):
            graph = torch.cuda.CUDAGraph()
            with graph_capture() as capture_context:
                with torch.cuda.graph(graph, stream=capture_context.stream):
                    outputs = (
                        tensor_model_parallel_fused_allreduce_rmsnorm_quant_per_group(
                            inp,
                            residual,
                            weight,
                            1e-6,
                            group_size=128,
                            emit_bf16=True,
                        )
                    )
            torch.cuda.synchronize()
            return graph, outputs

        def time_graph(graph: torch.cuda.CUDAGraph) -> list[float]:
            for _ in range(warmup):
                graph.replay()
            torch.cuda.synchronize()
            samples = []
            for _ in range(repeats):
                align_ranks()
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record()
                for _ in range(iterations):
                    graph.replay()
                end.record()
                end.synchronize()
                samples.append(start.elapsed_time(end) * 1000.0 / iterations)
            return samples

        shape_results = []
        first_graph = first_input = first_output = None
        for m, n in shapes:
            base = (
                (torch.arange(m * n, device=rank, dtype=torch.float32) % 127) - 63
            ).reshape(m, n) / 64.0
            inp = (base + rank * 0.25).to(torch.bfloat16)
            residual = (base * 0.5 - 0.125).to(torch.bfloat16)
            weight = torch.ones(n, dtype=torch.bfloat16, device=rank)

            ar_graph, ar_output = capture_allreduce(inp)
            fused_graph, fused_outputs = capture_fused(inp, residual, weight)
            _, fused_residual, fused_scale, fused_bf16 = fused_outputs

            ar_graph.replay()
            fused_graph.replay()
            torch.cuda.synchronize()
            peer0 = base.to(torch.bfloat16)
            peer1 = (base + 0.25).to(torch.bfloat16)
            reduced_ref = (peer0.float() + peer1.float()).to(torch.bfloat16)
            residual_ref = (reduced_ref.float() + residual.float()).to(torch.bfloat16)
            torch.testing.assert_close(ar_output, reduced_ref, rtol=0, atol=0)
            torch.testing.assert_close(fused_residual, residual_ref, rtol=0, atol=0)
            if not torch.isfinite(fused_scale).all():
                raise AssertionError("fused scale contains NaN/Inf")
            if not torch.isfinite(fused_bf16).all():
                raise AssertionError("fused BF16 output contains NaN/Inf")

            ar_us = time_graph(ar_graph)
            fused_us = time_graph(fused_graph)
            shape_results.append(
                {
                    "shape": [m, n],
                    "allreduce_us": ar_us,
                    "fused_per_group_us": fused_us,
                }
            )
            if first_graph is None:
                first_graph, first_input, first_output = ar_graph, inp, ar_output

        assert first_graph is not None
        assert first_input is not None
        assert first_output is not None
        m, n = shapes[0]
        base = (
            (torch.arange(m * n, device=rank, dtype=torch.float32) % 127) - 63
        ).reshape(m, n) / 64.0
        patterns = [
            (base + rank * 0.25 + offset / 32.0).to(torch.bfloat16)
            for offset in range(17)
        ]
        references = [
            (
                (base + offset / 32.0).to(torch.bfloat16).float()
                + (base + 0.25 + offset / 32.0).to(torch.bfloat16).float()
            ).to(torch.bfloat16)
            for offset in range(17)
        ]
        checks = 0
        max_abs_error = 0.0
        align_ranks()
        for step in range(stress_iterations):
            pattern_index = step % len(patterns)
            first_input.copy_(patterns[pattern_index])
            if step % 97 == rank * 13:
                time.sleep(0.0002)
            first_graph.replay()
            if step % 127 == 0 or step + 1 == stress_iterations:
                torch.cuda.synchronize()
                delta = (
                    first_output.float() - references[pattern_index].float()
                ).abs()
                error = float(delta.max().item())
                max_abs_error = max(max_abs_error, error)
                if error != 0.0:
                    raise AssertionError(
                        f"stress mismatch at step {step}: max_abs_error={error}"
                    )
                checks += 1
        align_ranks()

        result_queue.put(
            {
                "rank": rank,
                "shapes": shape_results,
                "stress_iterations": stress_iterations,
                "stress_checks": checks,
                "stress_max_abs_error": max_abs_error,
            }
        )
        destroy_model_parallel()
        destroy_distributed_environment()
    except BaseException:
        result_queue.put({"rank": rank, "error": traceback.format_exc()})
        raise


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--shapes", type=_parse_shape, nargs="+", default=[(1, 5120), (4, 5120)]
    )
    parser.add_argument("--warmup", type=int, default=100)
    parser.add_argument("--iterations", type=int, default=1000)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--stress-iterations", type=int, default=10_000)
    parser.add_argument("--json-output", type=Path)
    args = parser.parse_args()

    world_size = 2
    context = mp.get_context("spawn")
    result_queue = context.Queue()
    init_method = f"tcp://127.0.0.1:{_free_port()}"
    processes = [
        context.Process(
            target=_worker,
            args=(
                rank,
                world_size,
                init_method,
                args.shapes,
                args.warmup,
                args.iterations,
                args.repeats,
                args.stress_iterations,
                result_queue,
            ),
        )
        for rank in range(world_size)
    ]
    for process in processes:
        process.start()
    results = [result_queue.get(timeout=900) for _ in processes]
    for process in processes:
        process.join(timeout=30)
        if process.exitcode != 0:
            raise RuntimeError(f"worker {process.pid} exited with {process.exitcode}")
    errors = [result for result in results if "error" in result]
    if errors:
        raise RuntimeError("\n".join(result["error"] for result in errors))

    summary = {
        "world_size": world_size,
        "ranks": sorted(results, key=lambda x: x["rank"]),
    }
    aggregate = []
    for shape_index, shape in enumerate(args.shapes):
        ar_by_repeat = zip(
            *(result["shapes"][shape_index]["allreduce_us"] for result in results)
        )
        fused_by_repeat = zip(
            *(
                result["shapes"][shape_index]["fused_per_group_us"]
                for result in results
            )
        )
        ar_worst_rank = [max(sample) for sample in ar_by_repeat]
        fused_worst_rank = [max(sample) for sample in fused_by_repeat]
        aggregate.append(
            {
                "shape": list(shape),
                "allreduce_worst_rank_us": ar_worst_rank,
                "allreduce_median_us": median(ar_worst_rank),
                "fused_per_group_worst_rank_us": fused_worst_rank,
                "fused_per_group_median_us": median(fused_worst_rank),
            }
        )
    summary["aggregate"] = aggregate
    encoded = json.dumps(summary, indent=2, sort_keys=True)
    print(encoded)
    if args.json_output is not None:
        args.json_output.write_text(encoded + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
