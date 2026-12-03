# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compare the native and fused A3 MTP5 verification operators with NPU graphs."""

import argparse
import json
import math
import statistics
from contextlib import ExitStack
from pathlib import Path

import torch
import torch_npu  # noqa: F401
from safetensors import safe_open

from shortconv_kda_norm import CONV_WIDTH, DIM, HEADS, HISTORY, PROJECTED_WIDTH, TAPS, TOKENS, WIDTH
from vllm_ascend.models.glm5next.ops.causal_conv1d import causal_conv1d
from vllm_ascend.ops.triton.kda.kda import rms_norm_gated
from vllm_ascend.ops.triton.kda.recoverssm import kda_recoverssm_verify


def load_kda_weights(model_dir, layer):
    index = json.loads((model_dir / "quant_model_weights.safetensors.index.json").read_text())["weight_map"]
    prefix = f"model.language_model.layers.{layer}.self_attn."
    names = (
        "q_conv1d.weight",
        "k_conv1d.weight",
        "v_conv1d.weight",
        "forget_gate.A_log",
        "forget_gate.dt_bias",
        "o_norm.weight",
    )
    files = {index[prefix + name] for name in names}
    with ExitStack() as stack:
        shards = {part: stack.enter_context(safe_open(model_dir / part, framework="pt")) for part in sorted(files)}
        weights = [shards[index[prefix + name]].get_tensor(prefix + name) for name in names]
        conv = torch.cat([x.reshape(WIDTH, TAPS) for x in weights[:3]], dim=0).T
        a_log, dt_bias, norm = weights[3:]
        return (
            conv.to(device="npu:0", dtype=torch.bfloat16).contiguous(),
            a_log.to(device="npu:0", dtype=torch.float32).reshape(HEADS).contiguous(),
            dt_bias.to(device="npu:0", dtype=torch.float32).reshape(HEADS, DIM).contiguous(),
            norm.to(device="npu:0", dtype=torch.bfloat16).reshape(DIM).contiguous(),
        )


class Batch:
    def __init__(self, batch, lower_bound, eps, seed, weights):
        self.batch = batch
        self.lower_bound = lower_bound
        self.eps = eps
        self.rows = batch * TOKENS
        gen = torch.Generator(device="cpu").manual_seed(seed)
        device = torch.device("npu:0")

        def rand(shape, scale, dtype=torch.bfloat16):
            return (torch.randn(shape, generator=gen) * scale).to(device=device, dtype=dtype)

        self.projected = rand((self.rows, PROJECTED_WIDTH), 0.3)
        self.gate_f = rand((self.rows, WIDTH), 0.3)
        self.gate_g = rand((self.rows, WIDTH), 0.3)
        self.weight, self.a_log, self.dt_bias, self.norm_weight = weights
        self.qkv = self.projected[:, :CONV_WIDTH].contiguous()
        self.raw_beta = self.projected[:, CONV_WIDTH : CONV_WIDTH + HEADS].contiguous()
        self.state_original = rand((batch, HEADS, DIM, DIM), 0.02)
        self.checkpoint = torch.cat((torch.zeros_like(self.state_original[:1]), self.state_original))
        self.state = self.state_original.clone()
        self.initial_history = rand((batch, HISTORY, CONV_WIDTH), 0.25)
        self.baseline_history = torch.cat((torch.zeros_like(self.initial_history[:1]), self.initial_history))
        self.fused_history = self.initial_history.clone()
        self.state_indices = torch.arange(1, batch + 1, device=device, dtype=torch.int32)
        self.start = torch.arange(0, self.rows + 1, TOKENS, device=device, dtype=torch.int32)
        self.accepted = (torch.arange(batch, device=device, dtype=torch.int32) + seed) % TOKENS + 1
        self.correction = torch.empty((batch, HEADS, TOKENS, DIM), device=device, dtype=torch.float32)
        self.kg = torch.empty((batch, HEADS, TOKENS, 2 * DIM), device=device, dtype=torch.bfloat16)
        self.conv_out = torch.empty((self.rows, CONV_WIDTH), device=device, dtype=torch.bfloat16)

    def reset(self):
        self.baseline_history[1:].copy_(self.initial_history)
        self.fused_history.copy_(self.initial_history)

    def baseline(self):
        qkv = causal_conv1d(
            self.qkv,
            self.weight,
            self.baseline_history,
            self.start,
            self.state_indices,
            run_mode=1,
            num_accepted_tokens=self.accepted,
            output_buffer=self.conv_out,
        )
        q, k, v = (t.reshape(1, self.rows, HEADS, DIM) for t in qkv.split(WIDTH, dim=-1))
        raw_f = self.gate_f.reshape(1, self.rows, HEADS, DIM)
        raw_beta = self.raw_beta.reshape(1, self.rows, HEADS)
        x = kda_recoverssm_verify(
            q,
            k,
            v,
            raw_f,
            raw_beta,
            self.a_log,
            self.dt_bias,
            self.lower_bound,
            self.checkpoint,
            self.correction,
            self.kg,
            self.start,
            self.state_indices,
            TOKENS,
        )
        raw_g = self.gate_g.reshape(1, self.rows, HEADS, DIM)
        y = rms_norm_gated(x, raw_g, self.norm_weight, None, activation="sigmoid", eps=self.eps)
        return y.reshape(self.rows, WIDTH), self.correction, self.kg

    def fused(self):
        from shortconv_kda_norm import fused_shortconv_kda_norm

        return fused_shortconv_kda_norm(
            self.projected,
            self.gate_f,
            self.gate_g,
            self.fused_history,
            self.weight,
            self.accepted,
            self.state,
            self.a_log,
            self.dt_bias,
            self.norm_weight,
            lower_bound=self.lower_bound,
            eps=self.eps,
        )

    def compare(self):
        self.reset()
        y_native, corr_native, kg_native = self.baseline()
        y_fused, corr_fused, kg_fused = self.fused()
        result = {}
        comparisons = [
            ("output", y_fused, y_native, 0.025, 0.002),
            ("correction", corr_fused, corr_native, 0.01, 0.0005),
            ("key", kg_fused[..., :DIM], kg_native[..., :DIM], 0.01, 0.0001),
            ("raw_gate", kg_fused[..., DIM:], kg_native[..., DIM:], 0, 0),
            ("conv_history", self.fused_history, self.baseline_history[1:], 0, 0),
            ("native_checkpoint", self.checkpoint[1:], self.state_original, 0, 0),
            ("fused_checkpoint", self.state, self.state_original, 0, 0),
        ]
        for name, actual, expected, rtol, atol in comparisons:
            actual, expected = actual.cpu().float(), expected.cpu().float()
            result[name] = {
                "max_abs": (actual - expected).abs().max().item(),
                "within_tolerance": torch.allclose(actual, expected, rtol=rtol, atol=atol),
            }
        return result


def capture(fn):
    stream = torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(stream):
        outputs = fn()
    torch.npu.current_stream().wait_stream(stream)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=stream):
        outputs = fn()
    return graph, outputs


def summarize(samples):
    ordered = sorted(samples)
    return {
        "median_us": statistics.median(samples),
        "p95_us": ordered[math.ceil(0.95 * len(ordered)) - 1],
        "samples": len(samples),
    }


def measure(data, repetitions, graph_iters):
    implementations = {"native": data.baseline, "fused": data.fused}
    data.reset()
    graphs = {name: capture(fn) for name, fn in implementations.items()}
    for graph, _ in graphs.values():
        for _ in range(100):
            graph.replay()
    torch.npu.synchronize()
    samples = {name: [] for name in implementations}
    events = {name: (torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)) for name in graphs}
    order = tuple(graphs)
    for repetition in range(repetitions):
        for name in order if repetition % 2 == 0 else reversed(order):
            graph, _ = graphs[name]
            start, stop = events[name]
            data.reset()
            torch.npu.synchronize()
            start.record()
            for _ in range(graph_iters):
                graph.replay()
            stop.record()
            stop.synchronize()
            samples[name].append(start.elapsed_time(stop) * 1000 / graph_iters)
    return {name: summarize(values) for name, values in samples.items()}


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch", type=int, nargs="+", default=[1, 4, 16, 32])
    parser.add_argument("--repetitions", type=int, default=25)
    parser.add_argument("--graph-iters", type=int, default=20)
    parser.add_argument("--layer", type=int, default=0)
    parser.add_argument("--seed", type=int, default=731)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    model_dir = args.model_dir
    if min(args.batch) <= 0 or args.repetitions <= 0 or args.graph_iters <= 0:
        parser.error("batch sizes, repetitions, and graph replays must be positive")
    config = json.loads((model_dir / "config.json").read_text())
    config = config.get("text_config", config)
    lower_bound = float(config["linear_attn_config"]["gate_lower_bound"])
    # FusedRMSNormGated's constructor uses 1e-5 independently of model RMSNorm.
    eps = 1e-5
    torch.npu.set_device(0)
    weights = load_kda_weights(model_dir, args.layer)
    torch.npu.synchronize()
    all_passed = True
    with args.out.open("x") as output:
        for batch in args.batch:
            data = Batch(batch, lower_bound, eps, args.seed, weights)
            correctness = data.compare()
            passed = all(case["within_tolerance"] for case in correctness.values())
            all_passed &= passed
            graph = measure(data, args.repetitions, args.graph_iters) if passed else None
            result = {
                "batch": batch,
                "tokens_per_request": TOKENS,
                "heads": HEADS,
                "head_dim": DIM,
                "checkpoint_dtype": "bfloat16",
                "lower_bound": lower_bound,
                "norm_eps": eps,
                "layer": args.layer,
                "seed": args.seed,
                "graph_replays_per_sample": args.graph_iters,
                "validation": correctness,
                "graph": graph,
            }
            print(json.dumps(result, allow_nan=False), file=output, flush=True)
            print(f"finished batch={batch}, validation_passed={passed}", flush=True)

    if not all_passed:
        raise SystemExit("At least one paired correctness check failed")


if __name__ == "__main__":
    main()
