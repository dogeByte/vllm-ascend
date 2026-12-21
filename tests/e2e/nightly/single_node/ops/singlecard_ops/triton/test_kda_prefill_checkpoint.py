# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compare GLM KDA prefill and both cache writes with a token-by-token FP32 recurrence."""

from itertools import accumulate
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from vllm.model_executor.layers.mamba.checkpoint import MambaPrefillCheckpointExporter, MambaPrefillCheckpointMetadata

from vllm_ascend.ops.triton.kda.kda_prefill_checkpoint import (
    build_plan,
    chunk_kda_with_checkpoint,
    load_flashinfer_kda,
)


def _reference(q, k, v, gate, beta, a_log, dt_bias, lower_bound, initial, offset):
    """Run one unpadded sequence on CPU in [head, value, key] order."""
    q, k, v, gate, beta = (x.float() for x in (q, k, v, gate, beta))
    q = q * torch.rsqrt(q.square().sum(-1, keepdim=True) + 1e-6)
    k = k * torch.rsqrt(k.square().sum(-1, keepdim=True) + 1e-6)
    logits = (gate + dt_bias.view_as(gate[0])) * a_log.reshape(-1, 1).exp()
    decay = (lower_bound * logits.sigmoid()).exp()
    state = initial.float().numpy().copy()
    output = np.empty(v.shape, dtype=np.float32)
    saved = None
    for t, (qt, kt, vt, dt, bt) in enumerate(
        zip(q.numpy(), k.numpy(), v.numpy(), decay.numpy(), beta.sigmoid().numpy(), strict=True)
    ):
        state *= dt[:, None, :]
        delta = (vt - np.einsum("hvk,hk->hv", state, kt)) * bt[:, None]
        state += delta[:, :, None] * kt[:, None, :]
        output[t] = np.einsum("hvk,hk->hv", state, qt) * 128**-0.5
        if t + 1 == offset:
            saved = torch.from_numpy(state.copy())
    return torch.from_numpy(output), torch.from_numpy(state), saved


def _check_precision(actual, expected):
    assert actual.shape == expected.shape
    rtol, atol, limit = {
        torch.bfloat16: (2**-6, 2**-6, 1.0),
        torch.float32: (2**-10, 2**-16, 0.01),
    }[actual.dtype]
    reference = expected.to(actual.dtype).float()
    error = (actual.float() - reference).abs()
    fraction = (error <= atol + rtol * reference.abs()).float().mean().item()
    maximum = error.max().item()
    assert fraction >= 0.99 and maximum <= limit, (actual.dtype, fraction, maximum)


@pytest.mark.parametrize(
    "heads,lengths,offsets,state_dtype,conv_dtype,width,lower_bound",
    [
        (4, [32], [32], torch.float32, torch.bfloat16, 1, -5.0),
        (8, [64, 63], [32, 32], torch.bfloat16, torch.float32, 2, -4.0),
        (8, [65, 1, 17, 33], [64, 0, 0, 32], torch.float32, torch.float32, 3, -5.0),
        (4, [4097], [4096], torch.bfloat16, torch.bfloat16, 3, -0.5),
    ],
)
@pytest.mark.skip_global_cleanup
@torch.inference_mode()
def test_kda_prefill_checkpoint(heads, lengths, offsets, state_dtype, conv_dtype, width, lower_bound):
    if load_flashinfer_kda() is None:
        pytest.skip("Requires Atlas A2/A3 and FlashInfer-Ascend with GLM KDA checkpoint export")

    rng = torch.Generator().manual_seed(42)
    cu = tuple(accumulate(lengths, initial=0))
    n, tokens = len(lengths), cu[-1]
    active = list(range(n, 0, -1))
    slots = list(range(n + 1, 2 * n + 1))
    pages = 2 * n + 2
    has_initial = [i % 2 == 0 for i in range(n)]
    metadata = MambaPrefillCheckpointMetadata(
        checkpoint_offsets=torch.tensor(offsets, dtype=torch.int32, device="npu"),
        state_indices=torch.tensor(slots, dtype=torch.int32, device="npu"),
        offsets=offsets,
        query_lens=lengths,
    )
    chunk = SimpleNamespace(cu_seqlens_host=cu, keep_meta=None)
    plan = build_plan(metadata, chunk)
    assert plan is not None

    # Capture raw projection history before causal convolution, including spare rollback columns.
    raw = torch.randn(tokens, 3 * heads * 128, generator=rng, dtype=torch.bfloat16)
    conv = torch.full((pages, width + 2, raw.size(1)), -1, dtype=conv_dtype)
    conv_device = conv.npu()
    starts = torch.tensor(cu, dtype=torch.int32, device="npu")
    exporter = MambaPrefillCheckpointExporter(state_len=width)
    for projected in (raw, -raw):
        raw_device = projected.npu()
        exporter.export(
            plan.conv_checkpoint, raw_qkv=raw_device, conv_state=conv_device.transpose(-1, -2), cu_seqlens=starts
        )
        for start, offset, slot in zip(cu[:-1], offsets, slots, strict=True):
            if offset:
                conv[slot, :width] = projected[start + offset - width : start + offset]
        assert torch.equal(conv_device.cpu(), conv)
        assert torch.equal(raw_device.cpu(), projected)

    # Model Q/K/V are strided views into one post-convolution projection.
    qkv = torch.randn(1, tokens, 3, heads, 128, generator=rng, dtype=torch.bfloat16)
    gate = torch.randn(1, tokens, heads, 128, generator=rng, dtype=torch.bfloat16)
    beta = torch.randn(1, tokens, heads, generator=rng, dtype=torch.bfloat16)
    a_log = torch.randn(1, 1, heads, 1, generator=rng)
    dt_bias = torch.randn(heads * 128, generator=rng)
    pool = torch.randn(pages, heads + 1, 128, 128, generator=rng, dtype=state_dtype)
    device_pool = pool.npu()
    q, k, v = qkv.npu().unbind(2)
    state = device_pool[:, :heads]
    indices = torch.tensor(active, dtype=torch.int32, device="npu")
    flags = torch.tensor(has_initial, device="npu")
    output = chunk_kda_with_checkpoint(
        q, k, v, gate.npu(), beta.npu(), state, indices, flags, chunk, a_log.npu(), dt_bias.npu(), lower_bound, plan
    ).cpu()
    assert output.shape == gate.shape and output.dtype == torch.bfloat16
    result = device_pool.cpu()
    untouched = set(range(pages))
    for i, (start, end) in enumerate(zip(cu[:-1], cu[1:], strict=True)):
        initial = pool[active[i], :heads] if has_initial[i] else torch.zeros_like(pool[active[i], :heads])
        qi, ki, vi = qkv[0, start:end].unbind(1)
        expected, final, saved = _reference(
            qi, ki, vi, gate[0, start:end], beta[0, start:end], a_log, dt_bias, lower_bound, initial, offsets[i]
        )
        _check_precision(output[0, start:end], expected)
        _check_precision(result[active[i], :heads], final)
        untouched.remove(active[i])
        if offsets[i]:
            _check_precision(result[slots[i], :heads], saved)
            untouched.remove(slots[i])
    assert torch.equal(result[sorted(untouched)], pool[sorted(untouched)])
    assert torch.equal(result[:, heads:], pool[:, heads:])
