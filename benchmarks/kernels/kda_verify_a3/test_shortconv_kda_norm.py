# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compare the A3 MTP5 Vector kernel with a PyTorch recurrence."""

import pytest
import torch
import torch.nn.functional as F
from shortconv_kda_norm import (
    CARRY,
    CONV_WIDTH,
    DIM,
    HEADS,
    HISTORY,
    PROJECTED_WIDTH,
    TAPS,
    TOKENS,
    WIDTH,
    fused_shortconv_kda_norm,
)

LOWER_BOUND = -5.0
EPS = 1e-5


def _l2_normalize(tensor):
    square = tensor.square().sum(dim=-1, keepdim=True)
    safe = torch.where(square > 0, square, torch.ones_like(square))
    return tensor * torch.rsqrt(safe)


def _reference(projected, gate_f, gate_g, history, weight, accepted, state, a_log, dt_bias, norm_weight):
    batch = history.shape[0]
    raw_qkv = projected[:, :CONV_WIDTH].reshape(batch, TOKENS, CONV_WIDTH)
    indices = accepted.long()[:, None] - 1 + torch.arange(CARRY)
    selected = history.gather(1, indices[:, :, None].expand(batch, CARRY, CONV_WIDTH))
    window = torch.cat((selected, raw_qkv), dim=1)
    windows = window.unfold(1, TAPS, 1).float()
    convolved = F.silu((windows * weight.T.float()).sum(dim=-1))
    convolved = convolved.bfloat16().reshape(batch, TOKENS, 3, HEADS, DIM)

    q, k, v = convolved.float().unbind(dim=2)
    q, k = _l2_normalize(q) * DIM**-0.5, _l2_normalize(k)
    beta = projected[:, CONV_WIDTH : CONV_WIDTH + HEADS].reshape(batch, TOKENS, HEADS)
    beta = beta.float().sigmoid()
    gate_input = gate_f.float() + dt_bias
    decay = (LOWER_BOUND * (a_log.exp()[None, None, :, None] * gate_input).sigmoid()).exp()

    current = state.float()
    corrections, outputs = [], []
    for step in range(TOKENS):
        key = k[:, step, :, :, None]
        current = current * decay[:, step, :, None, :]
        predicted = (current @ key).squeeze(-1)
        correction = beta[:, step, :, None] * (v[:, step] - predicted)
        current = current + correction[..., None] * key.transpose(-2, -1)
        outputs.append((current @ q[:, step, :, :, None]).squeeze(-1))
        corrections.append(correction)

    core = torch.stack(outputs, dim=1).bfloat16().float()
    inv_rms = torch.rsqrt(core.square().mean(dim=-1, keepdim=True) + EPS)
    normalized = (core * inv_rms * norm_weight.float() * gate_g.float().sigmoid()).bfloat16()
    kg = torch.cat((convolved[:, :, 1], gate_f), dim=-1).transpose(1, 2)
    return normalized.reshape(-1, WIDTH), torch.stack(corrections, dim=2), kg, window[:, 1:]


def test_reference_zero_qk_and_history_window():
    projected = torch.zeros((TOKENS, PROJECTED_WIDTH), dtype=torch.bfloat16)
    gate = torch.zeros((1, TOKENS, HEADS, DIM), dtype=torch.bfloat16)
    history = torch.arange(HISTORY, dtype=torch.bfloat16).view(1, HISTORY, 1)
    history = history.expand(1, HISTORY, CONV_WIDTH).contiguous()
    weight = torch.zeros((TAPS, CONV_WIDTH), dtype=torch.bfloat16)
    weight[-1] = 1
    projected[0, 2 * WIDTH] = 1
    state = torch.zeros((1, HEADS, DIM, DIM), dtype=torch.float32)

    normalized, correction, kg, updated = _reference(
        projected,
        gate,
        gate,
        history,
        weight,
        torch.tensor([TOKENS], dtype=torch.int32),
        state,
        torch.zeros(HEADS),
        torch.zeros(HEADS, DIM),
        torch.ones(DIM, dtype=torch.bfloat16),
    )

    expected_correction = torch.zeros_like(correction)
    expected_correction[0, 0, 0, 0] = F.silu(torch.tensor(1.0)).bfloat16().float() * 0.5
    expected_history = torch.cat((history[:, -2:], projected[None, :, :CONV_WIDTH]), dim=1)
    torch.testing.assert_close(correction, expected_correction, rtol=0, atol=0)
    torch.testing.assert_close(normalized, torch.zeros_like(normalized), rtol=0, atol=0)
    torch.testing.assert_close(kg, torch.zeros_like(kg), rtol=0, atol=0)
    torch.testing.assert_close(updated, expected_history, rtol=0, atol=0)


@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16], ids=["fp32-state", "bf16-state"])
def test_shortconv_kda_norm_replays_mixed_accepted_prefixes(state_dtype):
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("requires an Ascend A3 NPU")
    device_name = torch.npu.get_device_name(torch.npu.current_device()).lower()
    if not device_name.startswith(("ascend910_93", "ascend910c")):
        pytest.skip(f"requires Ascend A3, found {device_name}")
    pytest.importorskip("tilelang")

    batch = 2
    generator = torch.Generator().manual_seed(731)

    def rand(shape, scale, dtype=torch.bfloat16):
        return (torch.randn(shape, generator=generator) * scale).to(dtype)

    weight = rand((TAPS, CONV_WIDTH), 0.3)
    # One head has zero Q and K to exercise the zero-norm path.
    weight[:, :DIM].zero_()
    weight[:, WIDTH : WIDTH + DIM].zero_()
    a_log = rand((HEADS,), 0.2, torch.float32)
    dt_bias = rand((HEADS, DIM), 0.2, torch.float32)
    norm_weight = rand((DIM,), 0.2) + 1
    state = rand((batch, HEADS, DIM, DIM), 0.02, state_dtype)
    history = rand((batch, HISTORY, CONV_WIDTH), 0.25)

    device = torch.device("npu", torch.npu.current_device())
    weight_npu, a_log_npu, dt_bias_npu, norm_weight_npu, state_npu, history_npu = (
        tensor.to(device) for tensor in (weight, a_log, dt_bias, norm_weight, state, history)
    )

    for accepted_counts in ([1, TOKENS], [TOKENS, 2]):
        accepted = torch.tensor(accepted_counts, dtype=torch.int32)
        projected = rand((batch * TOKENS, PROJECTED_WIDTH), 0.3)
        gate_f = rand((batch, TOKENS, HEADS, DIM), 0.3)
        gate_g = rand((batch, TOKENS, HEADS, DIM), 0.3)
        expected_normalized, expected_correction, expected_kg, history = _reference(
            projected, gate_f, gate_g, history, weight, accepted, state, a_log, dt_bias, norm_weight
        )

        # The next round reuses the history written in place by this invocation.
        normalized, correction, kg = fused_shortconv_kda_norm(
            projected.to(device),
            gate_f.reshape(batch * TOKENS, WIDTH).to(device),
            gate_g.reshape(batch * TOKENS, WIDTH).to(device),
            history_npu,
            weight_npu,
            accepted.to(device),
            state_npu,
            a_log_npu,
            dt_bias_npu,
            norm_weight_npu,
            lower_bound=LOWER_BOUND,
            eps=EPS,
        )

        torch.testing.assert_close(normalized.cpu(), expected_normalized, rtol=0.025, atol=0.002)
        torch.testing.assert_close(correction.cpu(), expected_correction, rtol=0.01, atol=0.0005)
        keys, gates = kg.cpu().split(DIM, dim=-1)
        expected_keys, expected_gates = expected_kg.split(DIM, dim=-1)
        torch.testing.assert_close(keys, expected_keys, rtol=0.01, atol=0.0001)
        torch.testing.assert_close(gates, expected_gates, rtol=0, atol=0)
        torch.testing.assert_close(history_npu.cpu(), history, rtol=0, atol=0)
        torch.testing.assert_close(state_npu.cpu(), state, rtol=0, atol=0)
