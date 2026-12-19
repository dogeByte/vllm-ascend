# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Export aligned KDA checkpoints in a single Ascend prefill pass."""

from dataclasses import dataclass
from functools import cache
from inspect import signature

import torch
import torch_npu
from vllm.model_executor.layers.mamba.checkpoint import MambaPrefillCheckpointExporter, MambaPrefillCheckpointMetadata
from vllm.utils.torch_utils import async_tensor_h2d

from vllm_ascend.device.device_config import is_310p, is_950
from vllm_ascend.models.glm5next.ops.state_ops import gather_initial_states, scatter_states

KDA_CHECKPOINT_ALIGNMENT = 32
KDA_CHECKPOINT_MAX_TOKENS = 131072


@dataclass(frozen=True)
class KDACheckpointPlan:
    conv_checkpoint: MambaPrefillCheckpointMetadata
    cu_seqlens: torch.Tensor
    checkpoint_offsets: torch.Tensor
    checkpoint_rows: torch.Tensor | None
    checkpoint_slots: torch.Tensor


def build_plan(checkpoint: MambaPrefillCheckpointMetadata, chunk, *, num_decodes: int = 0) -> KDACheckpointPlan | None:
    """Prepare per-sequence FlashInfer inputs and cache destinations once for all layers."""
    cu = chunk.cu_seqlens_host
    lengths = [right - left for left, right in zip(cu, cu[1:])]
    if checkpoint.offsets is None or checkpoint.query_lens is None or checkpoint.query_lens[num_decodes:] != lengths:
        raise ValueError("KDA checkpoint rows must match the prefill query lengths")
    for offset, length in zip(checkpoint.offsets[num_decodes:], lengths, strict=True):
        if not 0 <= offset <= length or offset % KDA_CHECKPOINT_ALIGNMENT:
            raise ValueError(f"Invalid FlashInfer KDA checkpoint offset {offset} for query length {length}")

    # The convolution exporter needs all prefill rows, including empty ones.
    # Mask unallocated pages for both exports without changing the shared metadata.
    slots = checkpoint.state_indices[num_decodes:]
    offsets = checkpoint.checkpoint_offsets[num_decodes:].masked_fill(slots <= 0, 0)
    conv_checkpoint = MambaPrefillCheckpointMetadata(checkpoint_offsets=offsets, state_indices=slots)

    # Match the nonempty sequences used to gather initial states.
    if chunk.keep_meta is not None:
        cu = chunk.cu_seqlens_kern
        offsets = offsets[chunk.keep_meta]
        slots = slots[chunk.keep_meta]

    # FlashInfer leaves rows with offset zero unwritten. Only scatter saved rows.
    rows = (offsets > 0).nonzero(as_tuple=True)[0]
    if rows.numel() == 0:
        return None
    if rows.numel() == slots.numel():
        rows = None
    else:
        slots = slots.index_select(0, rows)
    return KDACheckpointPlan(
        conv_checkpoint=conv_checkpoint,
        cu_seqlens=async_tensor_h2d(cu, dtype=torch.int64, device=offsets.device),
        checkpoint_offsets=offsets.to(torch.int64),
        checkpoint_rows=rows,
        checkpoint_slots=slots,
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


def _as_nd(tensor):
    return torch_npu.npu_format_cast(tensor.contiguous(), 2)


@cache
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
    flash_kda = getattr(getattr(flashinfer, "glm", None), "flash_kda", None)
    if flash_kda is None:
        return None
    # Older packages expose flash_kda without in-kernel checkpoint export.
    try:
        parameters = signature(flash_kda).parameters
    except (TypeError, ValueError):
        return None
    if "checkpoint_offsets" not in parameters or "checkpoint_output" not in parameters:
        return None
    return flash_kda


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
    checkpoint_plan: KDACheckpointPlan,
):
    """Export a checkpoint and the final state without splitting the prefill."""
    flash_kda = load_flashinfer_kda()
    if flash_kda is None:
        raise RuntimeError("GLM KDA checkpoints require flashinfer.glm.flash_kda with checkpoint export support")

    if metadata.keep_meta is not None:
        state_indices = state_indices[metadata.keep_meta]
        has_initial_state = has_initial_state[metadata.keep_meta]
    initial = _as_nd(gather_initial_states(state, state_indices, has_initial_state).float())
    checkpoint_output = _as_nd(torch.empty_like(initial))
    # FlashInfer fuses Q/K normalization, beta sigmoid and safe-gate activation.
    output, final_state = flash_kda(
        _as_nd(q),
        _as_nd(k),
        _as_nd(v),
        _as_nd(raw_gate.float()),
        _as_nd(raw_beta.float()),
        _as_nd(a_log.reshape(-1).float()),
        _as_nd(dt_bias.reshape(-1).float()),
        initial_state=initial,
        cu_seqlens=checkpoint_plan.cu_seqlens,
        checkpoint_offsets=checkpoint_plan.checkpoint_offsets,
        checkpoint_output=checkpoint_output,
        # Both exported states use the recurrent cache's VK layout.
        state_v_first=True,
        output_final_state=True,
        lower_bound=lower_bound,
    )
    if checkpoint_plan.checkpoint_rows is not None:
        checkpoint_output = checkpoint_output.index_select(0, checkpoint_plan.checkpoint_rows)
    scatter_states(state, checkpoint_output.to(state.dtype), checkpoint_plan.checkpoint_slots)
    scatter_states(state, final_state.to(state.dtype), state_indices)
    return output
