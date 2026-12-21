# SPDX-License-Identifier: Apache-2.0
"""Paired NPU microbenchmark for the official ShortConv and Q/K preprocessing."""

import argparse
import importlib.metadata
import json
import math
import statistics
from pathlib import Path
from types import SimpleNamespace

import torch
import torch_npu.profiler as npu_profiler

from shortconv_qk_tilelang import CACHE_ROWS, DIM, HEADS, PROJECTION_WIDTH, QKV_WIDTH, WIDTH, kernel


def inputs(tokens, seed):
    generator = torch.Generator(device="cpu").manual_seed(seed)

    def sample(shape, gain):
        return (torch.randn(shape, generator=generator) * gain).to(device="npu", dtype=torch.bfloat16)

    return SimpleNamespace(
        projected=sample((tokens, PROJECTION_WIDTH), 0.65),
        weight=sample((4, QKV_WIDTH), 0.35),
        index=torch.tensor([1], device="npu", dtype=torch.int32),
    )


def cache_buffer():
    # The native op reserves slot zero. Sentinels expose unintended writes
    # to the reserved slot and the MTP rows beyond the three causal rows.
    return torch.full((2, CACHE_ROWS, QKV_WIDTH), 0.125, device="npu", dtype=torch.bfloat16)


def native_step(data, start, end, has_history):
    from vllm.third_party.flash_linear_attention.ops.l2norm import l2norm_fwd
    from vllm_ascend.models.glm5next.ops.causal_conv1d import causal_conv1d

    tokens = end - start
    qkv_view = data.projected[start:end, :QKV_WIDTH]
    offsets = torch.tensor([0, tokens], device="npu", dtype=torch.int32)
    initial = torch.tensor([has_history], device="npu", dtype=torch.bool)

    def run(cache):
        qkv = causal_conv1d(
            qkv_view,
            data.weight,
            cache,
            offsets,
            data.index,
            run_mode=0,
            initial_state_mode=initial,
        )
        q, k, v = (tensor.view(1, tokens, HEADS, DIM) for tensor in qkv.split(WIDTH, dim=-1))
        # Match the three contiguous tensors consumed by the released
        # Chunk KDA wrapper, including the V input layout conversion.
        return l2norm_fwd(q.contiguous()), l2norm_fwd(k.contiguous()), v.contiguous()

    return run


def fused_step(data, start, end, has_history, tile_rows):
    tokens = end - start
    fn = kernel(tokens, has_history, tile_rows)
    projected = data.projected[start:end]

    def run(cache):
        packed = torch.empty((3, tokens, WIDTH), device="npu", dtype=torch.bfloat16)
        fn(projected, data.weight, cache, data.index, packed)
        return packed.view(3, 1, tokens, HEADS, DIM).unbind(0)

    return run


def compare_tensor(expected, actual):
    assert expected.shape == actual.shape and actual.dtype == expected.dtype and actual.is_contiguous()
    expected = expected.cpu().float().flatten()
    actual = actual.cpu().float().flatten()
    diff = expected - actual
    return {
        "finite": bool(torch.isfinite(expected).all() and torch.isfinite(actual).all()),
        "relative_l2": float(torch.linalg.vector_norm(diff) / torch.linalg.vector_norm(expected).clamp_min(1e-12)),
        "max_abs": float(diff.abs().max()),
    }


def validate(native, fused):
    reference_cache, candidate_cache = cache_buffer(), cache_buffer()
    rows = []
    for reference, candidate in zip(native, fused, strict=True):
        expected = reference(reference_cache)
        actual = candidate(candidate_cache)
        torch.npu.synchronize()
        tensors = {name: compare_tensor(x, y) for name, x, y in zip(("q", "k", "v"), expected, actual, strict=True)}
        cache_exact = bool(torch.equal(reference_cache.cpu(), candidate_cache.cpu()))
        passed = cache_exact and all(x["finite"] and x["relative_l2"] <= 0.01 for x in tensors.values())
        rows.append({"tensors": tensors, "cache_exact": cache_exact, "pass": passed})
        print(json.dumps({"validation": rows[-1]}), flush=True)
    return rows


def stats(samples):
    ordered = sorted(samples)
    return {
        "median_us": statistics.median(ordered),
        "p90_us": ordered[math.ceil(0.90 * len(ordered)) - 1],
        "min_us": ordered[0],
        "samples_us": samples,
    }


def time_stage(runs, initial_cache, warmups, iterations):
    caches = {name: initial_cache.clone() for name in runs}
    for _ in range(warmups):
        for name, run in runs.items():
            caches[name].copy_(initial_cache)
            run(caches[name])
    torch.npu.synchronize()
    names = list(runs)
    samples = {name: [] for name in names}
    for i in range(iterations):
        order = names if i % 2 == 0 else reversed(names)
        events = {}
        outputs = []
        for name in order:
            caches[name].copy_(initial_cache)
            start = torch.npu.Event(enable_timing=True)
            stop = torch.npu.Event(enable_timing=True)
            start.record()
            outputs.append(runs[name](caches[name]))
            stop.record()
            events[name] = start, stop
        torch.npu.synchronize()
        for name, (start, stop) in events.items():
            samples[name].append(1000.0 * start.elapsed_time(stop))
    return {name: stats(values) for name, values in samples.items()}


def chained(steps):
    first, second = steps

    def run(cache):
        return first(cache), second(cache)

    return run


def profile_stage(root, runs, initial_cache, iterations):
    schedule = npu_profiler.schedule(wait=0, warmup=1, active=iterations, repeat=1)
    for name, run in runs.items():
        caches = [initial_cache.clone() for _ in range(iterations + 1)]
        torch.npu.synchronize()
        with npu_profiler.profile(
            activities=[npu_profiler.ProfilerActivity.CPU, npu_profiler.ProfilerActivity.NPU],
            schedule=schedule,
            on_trace_ready=npu_profiler.tensorboard_trace_handler(str(root / name)),
        ) as trace:
            for cache in caches:
                with torch.profiler.record_function(f"shortconv_qk_{name}"):
                    run(cache)
                    torch.npu.synchronize()
                trace.step()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--main-tokens", type=int, default=16384)
    parser.add_argument("--tail-tokens", type=int, default=12)
    parser.add_argument("--tile-rows", type=int, choices=(8, 16, 32, 64), default=64)
    parser.add_argument("--iterations", type=int, default=60)
    parser.add_argument("--warmups", type=int, default=8)
    parser.add_argument("--seed", type=int, default=1024)
    parser.add_argument("--profile-dir", type=Path)
    parser.add_argument("--profile-iterations", type=int, default=12)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if min(args.main_tokens, args.tail_tokens, args.iterations, args.warmups, args.profile_iterations) < 1:
        parser.error("Token counts, iterations, and warmups must be positive")

    torch.set_num_threads(1)
    torch.npu.set_device(0)
    tokens = args.main_tokens
    data = inputs(tokens + args.tail_tokens, args.seed)
    spans = ((0, tokens, False), (tokens, tokens + args.tail_tokens, True))
    native = [native_step(data, first, last, history) for first, last, history in spans]
    fused = [fused_step(data, first, last, history, args.tile_rows) for first, last, history in spans]
    import tilelang

    methods = {"native": native, "tilelang": fused}
    result = {
        "device": torch.npu.get_device_name(0),
        "versions": {
            name: importlib.metadata.version(name)
            for name in (
                "torch",
                "torch_npu",
                "vllm",
                "vllm_ascend",
                "flash-linear-attention-npu-a3",
            )
        }
        | {"tilelang": tilelang.__version__},
        "tile_rows_limit": args.tile_rows,
        "batch": 1,
        "heads": HEADS,
        "head_dimension": DIM,
        "seed": args.seed,
        "warmups": args.warmups,
        "iterations": args.iterations,
        "dtype": "bfloat16",
        "input": "The BF16 merged projection buffer with a strided QKV view",
        "output_layout": "Three contiguous BF16 tensors; Q/K L2-normalized and V unchanged after ShortConv",
        "timing": "Same-stream NPU events in alternating AB/BA order; reset outside the timed span",
        "validation": validate(native, fused),
        "stages": [],
    }

    def save():
        args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    if not all(row["pass"] for row in result["validation"]):
        save()
        raise RuntimeError("Comparison failed for Q/K/V or the causal convolution cache")

    for i, (first, last, has_history) in enumerate(spans):
        initial = cache_buffer()
        if has_history:
            native[0](initial)
        runs = {name: pair[i] for name, pair in methods.items()}
        latency = time_stage(runs, initial, args.warmups, args.iterations)
        result["stages"].append({"tokens": last - first, "has_history": has_history, "timing": latency})
        save()
        print(f"Finished {last - first} tokens, history={has_history}", flush=True)

    total = tokens + args.tail_tokens
    runs = {name: chained(pair) for name, pair in methods.items()}
    result["chained"] = {
        "tokens": total,
        "timing": time_stage(runs, cache_buffer(), args.warmups, args.iterations),
    }
    save()
    print(f"Finished chained {tokens}+{args.tail_tokens} tokens", flush=True)

    if args.profile_dir:
        for i, (first, last, has_history) in enumerate(spans):
            initial = cache_buffer()
            if has_history:
                native[0](initial)
            runs = {name: pair[i] for name, pair in methods.items()}
            profile_stage(args.profile_dir / str(last - first), runs, initial, args.profile_iterations)


if __name__ == "__main__":
    with torch.inference_mode():
        main()
