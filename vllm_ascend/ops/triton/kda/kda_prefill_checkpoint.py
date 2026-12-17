# SPDX-License-Identifier: Apache-2.0
"""Save an aligned KDA checkpoint inside an Ascend prefill step."""

from dataclasses import dataclass
from functools import partial
from itertools import accumulate

import numpy as np
import torch
import torch_npu
from vllm.model_executor.layers.mamba.checkpoint import MambaPrefillCheckpointExporter
from vllm.utils.torch_utils import async_tensor_h2d

from vllm_ascend.device.device_config import is_310p, is_950
from vllm_ascend.models.glm5next.ops.state_ops import gather_initial_states, scatter_states

KDA_CHECKPOINT_MAX_TOKENS = 131072


@dataclass(frozen=True)
class KDACheckpointPlan:
    prefix_cu: tuple[int, ...]
    suffix_cu: tuple[int, ...]
    prefix_cu_seqlens: torch.Tensor
    suffix_cu_seqlens: torch.Tensor
    token_order: torch.Tensor
    prefix_rows: torch.Tensor
    suffix_rows: torch.Tensor
    checkpoint_slots: torch.Tensor
    cache_write_rows: torch.Tensor | None
    suffix_requests: torch.Tensor
    all_requests_split: bool


def build_plan(checkpoint, prefill_starts, device):
    if checkpoint is None:
        return None
    lengths = [right - left for left, right in zip(prefill_starts, prefill_starts[1:])]
    assert checkpoint.offsets is not None and checkpoint.query_lens is not None
    assert checkpoint.query_lens == lengths

    prefix_lengths, suffix_lengths, suffix_requests, checkpoint_rows = [], [], [], []
    prefix_spans, suffix_spans = [], []
    for row, (start, length, offset) in enumerate(zip(prefill_starts, lengths, checkpoint.offsets)):
        if length == 0:
            assert offset == 0
            continue
        prefix_len = offset or length
        assert 0 < prefix_len <= length
        prefix_spans.append(np.arange(start, start + prefix_len, dtype=np.int32))
        if offset:
            assert offset < length
            suffix_requests.append(len(prefix_lengths))
            checkpoint_rows.append(row)
            suffix_lengths.append(length - offset)
            suffix_spans.append(np.arange(start + offset, start + length, dtype=np.int32))
        prefix_lengths.append(prefix_len)
    if not suffix_lengths:
        return None

    def device_index(values):
        return async_tensor_h2d(values, dtype=torch.int64, device=device)

    # Keep one permutation and two non-overlapping views for both packing calls.
    prefixes = np.concatenate(prefix_spans)
    suffixes = np.concatenate(suffix_spans)
    permutation = device_index(np.concatenate((prefixes, suffixes)))
    checkpoint_slots = checkpoint.state_indices.index_select(0, device_index(checkpoint_rows))
    # Compact null cache slots during metadata build, once for all KDA layers
    # using this plan. A tail still needs its state even if it has no cache slot.
    cache_write_rows = (checkpoint_slots > 0).nonzero(as_tuple=True)[0]
    if cache_write_rows.numel() == checkpoint_slots.numel():
        cache_write_rows = None
    else:
        checkpoint_slots = checkpoint_slots.index_select(0, cache_write_rows)
    prefix_cu = tuple(accumulate(prefix_lengths, initial=0))
    suffix_cu = tuple(accumulate(suffix_lengths, initial=0))
    return KDACheckpointPlan(
        prefix_cu=prefix_cu,
        suffix_cu=suffix_cu,
        # FlashInfer requires INT64 tensors on the same NPU as Q/K/V.
        # Prepare these once in metadata, shared by all KDA layers.
        prefix_cu_seqlens=device_index(prefix_cu),
        suffix_cu_seqlens=device_index(suffix_cu),
        token_order=permutation,
        prefix_rows=permutation[: prefixes.size],
        suffix_rows=permutation[prefixes.size :],
        checkpoint_slots=checkpoint_slots,
        cache_write_rows=cache_write_rows,
        suffix_requests=device_index(suffix_requests),
        all_requests_split=len(prefix_lengths) == len(suffix_lengths),
    )


def save_conv_checkpoint(checkpoint, raw_qkv, conv_state, starts, width):
    # The core convolution may reuse its input storage. Save the raw projected
    # values first, through the same export contract as upstream vLLM.
    MambaPrefillCheckpointExporter(state_len=width).export(
        checkpoint,
        raw_qkv=raw_qkv,
        conv_state=conv_state.transpose(-1, -2),
        cu_seqlens=starts,
    )


def continue_from_checkpoints(prefix_state, state_pool, plan):
    # Round through the cache dtype as in two separate scheduler steps.
    rounded_state = prefix_state.index_select(0, plan.suffix_requests).to(state_pool.dtype)
    if plan.checkpoint_slots.numel():
        cache_state = rounded_state
        if plan.cache_write_rows is not None:
            cache_state = rounded_state.index_select(0, plan.cache_write_rows)
        scatter_states(state_pool, cache_state, plan.checkpoint_slots)
    return rounded_state.to(prefix_state.dtype)


def _as_nd(tensor):
    return torch_npu.npu_format_cast(tensor.contiguous(), 2)


def _pack_flashinfer_inputs(q, k, v, raw_gate, raw_beta, row_indices):
    q, k, v, raw_gate, raw_beta = (tensor.index_select(1, row_indices) for tensor in (q, k, v, raw_gate, raw_beta))
    # Keep raw gates: flash_kda fuses Q/K L2 norm, beta sigmoid and safe-gate.
    return tuple(_as_nd(tensor) for tensor in (q, k, v, raw_gate.float(), raw_beta.float()))


def checkpoint_chunk_kda(
    flash_kda,
    q,
    k,
    v,
    gate,
    beta,
    pool,
    state_indices,
    has_initial,
    chunk,
    plan,
    a_log,
    dt_bias,
    lower_bound,
):
    if chunk.keep_meta is not None:
        state_indices = state_indices[chunk.keep_meta]
        has_initial = has_initial[chunk.keep_meta]
    assert plan.prefix_cu[-1] + plan.suffix_cu[-1] == q.shape[1]
    assert len(plan.prefix_cu) == state_indices.numel() + 1
    prefix_inputs = _pack_flashinfer_inputs(q, k, v, gate, beta, plan.prefix_rows)
    tail_inputs = _pack_flashinfer_inputs(q, k, v, gate, beta, plan.suffix_rows)
    state = gather_initial_states(pool, state_indices, has_initial).float().contiguous()
    prefix_out, prefix_state = flash_kda(prefix_inputs, state, plan.prefix_cu_seqlens, a_log, dt_bias, lower_bound)
    tail_initial = continue_from_checkpoints(prefix_state, pool, plan)
    tail_out, tail_state = flash_kda(tail_inputs, tail_initial, plan.suffix_cu_seqlens, a_log, dt_bias, lower_bound)
    if not plan.all_requests_split:
        prefix_state.index_copy_(0, plan.suffix_requests, tail_state)
        tail_state = prefix_state
    scatter_states(pool, tail_state.to(pool.dtype), state_indices)
    output = q.new_empty(q.shape)
    output.index_copy_(1, plan.token_order, torch.cat((prefix_out, tail_out), dim=1))
    return output


def load_flashinfer_kda():
    """Load the optional model-owned FlashInfer KDA backend in the worker."""
    if is_310p() or is_950():
        return None
    try:
        import flashinfer
    except ModuleNotFoundError as exc:
        if exc.name != "flashinfer":
            raise
        return None
    return getattr(getattr(flashinfer, "glm", None), "flash_kda", None)


def _call_flashinfer_kda(flash_kda, inputs, initial, cu, a_log, dt_bias, lower_bound):
    return flash_kda(
        *inputs,
        _as_nd(a_log.reshape(-1).float()),
        _as_nd(dt_bias.reshape(-1).float()),
        initial_state=_as_nd(initial.float()),
        output_final_state=True,
        # The model's recurrent cache is VK; the FlashInfer default is KV.
        state_v_first=True,
        cu_seqlens=cu,
        lower_bound=lower_bound,
    )


def chunk_kda_with_checkpoint(
    q,
    k,
    v,
    raw_gate,
    raw_beta,
    state,
    state_indices,
    has_initial_state,
    metadata,
    a_log,
    dt_bias,
    lower_bound,
    *,
    checkpoint_plan,
):
    """Run both FlashInfer KDA segments and export the aligned checkpoint."""
    flash_kda = load_flashinfer_kda()
    if flash_kda is None:
        raise RuntimeError("GLM KDA prefill checkpoints require flashinfer.glm.flash_kda from FlashInfer-Ascend")
    return checkpoint_chunk_kda(
        partial(_call_flashinfer_kda, flash_kda),
        q,
        k,
        v,
        raw_gate,
        raw_beta,
        state,
        state_indices,
        has_initial_state,
        metadata,
        checkpoint_plan,
        a_log,
        dt_bias,
        lower_bound,
    )
