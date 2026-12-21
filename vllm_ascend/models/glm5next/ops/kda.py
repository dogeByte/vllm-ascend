# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GLM bounded-gate contracts for the AscendC KDA operators."""

from functools import cache

import torch
import torch_npu
from vllm.logger import logger
from vllm.utils.torch_utils import async_tensor_h2d

from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.models.glm5next.ops.state_ops import gather_initial_states, scatter_states
from vllm_ascend.ops.kda import run_chunk_kda, run_recurrent_kda
from vllm_ascend.ops.triton.kda.output_writeback import write_recurrent_output

KDA_MAX_RECURRENT_TOKENS = 8
_FLASH_KDA_MAX_TOKENS = 131072


@cache
def _load_flash_kda():
    if not get_current_hardware_profile().supports(HardwareCapability.FLASHINFER_KDA_PREFILL):
        return None
    try:
        # Older FlashInfer Ascend wheels do not export the GLM namespace.
        from flashinfer.glm import flash_kda
    except ImportError:
        logger.info_once("Could not import flashinfer.glm.flash_kda. Using FLA-NPU for GLM KDA prefill.")
        return None
    logger.info_once("Using FlashInfer for eligible GLM KDA prefill batches.")
    return flash_kda


def _select_flash_kda(q: torch.Tensor, cu_seqlens: tuple[int, ...]):
    # GLM validates BF16, head_dim=128 and the gate bound at model init.
    # The local head count depends on both TP and PCP.
    if q.shape[2] not in (4, 8) or not 1 <= q.shape[1] <= _FLASH_KDA_MAX_TOKENS:
        return None
    if cu_seqlens[-1] != q.shape[1] or torch_npu.npu.is_current_stream_capturing():
        return None
    return _load_flash_kda()


def _as_nd(tensor: torch.Tensor) -> torch.Tensor:
    # Contiguous four-dimensional NPU tensors can still have physical NCHW format.
    return torch_npu.npu_format_cast(tensor.contiguous(), 2)


def recurrent_kda(
    q,
    k,
    v,
    raw_gate,
    raw_beta,
    state,
    cu_seqlens,
    state_indices,
    a_log,
    dt_bias,
    lower_bound,
    num_accepted_tokens=None,
    output_buffer=None,
    *,
    use_upstream_recurrent=False,
):
    """Update the selected VK state slots, including MTP rejection rollback."""
    num_seqs = cu_seqlens.numel() - 1
    state_indices = state_indices[:num_seqs]
    if num_accepted_tokens is not None:
        num_accepted_tokens = num_accepted_tokens[:num_seqs]
    if use_upstream_recurrent:
        # The upstream GLM package imports FLA, which can initialize an NPU
        # context before the worker selects its device during model discovery.
        from vllm.models.glm5next.nvidia.ops.third_party.kda import fused_recurrent_kda

        output, _ = fused_recurrent_kda(
            q=q,
            k=k,
            v=v,
            g=raw_gate,
            beta=raw_beta,
            initial_state=state,
            cu_seqlens=cu_seqlens,
            ssm_state_indices=state_indices,
            num_accepted_tokens=num_accepted_tokens,
            a_log=a_log,
            g_bias=dt_bias,
            lower_bound=lower_bound,
            compute_gate=True,
            sigmoid_beta=True,
        )
    else:
        output = run_recurrent_kda(
            q,
            k,
            v,
            raw_gate,
            raw_beta,
            state,
            cu_seqlens,
            state_indices,
            a_log,
            dt_bias,
            lower_bound=lower_bound,
            beta_is_preprocessed=False,
            num_accepted_tokens=num_accepted_tokens,
        )
    if output_buffer is not None:
        write_recurrent_output(output, output_buffer, cu_seqlens)
        return output_buffer
    return output


def chunk_kda(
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
):
    """Run GLM prefill and write the final VK states back to the selected slots."""
    if metadata.keep_meta is not None:
        state_indices = state_indices[metadata.keep_meta]
        has_initial_state = has_initial_state[metadata.keep_meta]
    initial_state = gather_initial_states(state, state_indices, has_initial_state).float().contiguous()
    cu_seqlens = metadata.cu_seqlens_host if metadata.cu_seqlens_kern is None else metadata.cu_seqlens_kern
    flash_kda = _select_flash_kda(q, cu_seqlens)
    if flash_kda is not None:
        # A single sequence needs no boundary tensor or host-side validation
        # by FlashInfer. Reuse compacted device offsets across layers otherwise.
        offsets = None
        if len(cu_seqlens) > 2:
            if metadata.flash_kda_cu_seqlens is None:
                metadata.flash_kda_cu_seqlens = async_tensor_h2d(
                    list(cu_seqlens), dtype=torch.int64, device=q.device
                )
            offsets = metadata.flash_kda_cu_seqlens
        output, final_state = flash_kda(
            _as_nd(q),
            _as_nd(k),
            _as_nd(v),
            _as_nd(raw_gate.float()),
            _as_nd(raw_beta.float()),
            _as_nd(a_log.reshape(-1).float()),
            _as_nd(dt_bias.reshape(-1).float()),
            initial_state=_as_nd(initial_state),
            cu_seqlens=offsets,
            lower_bound=lower_bound,
            state_v_first=True,
            output_final_state=True,
            backend="ascendc",
        )
    else:
        output, final_state = run_chunk_kda(
            q,
            k,
            v,
            raw_gate,
            raw_beta.float().sigmoid(),
            initial_state,
            cu_seqlens,
            metadata.chunk_indices_chunk64_host,
            a_log,
            dt_bias,
            lower_bound=lower_bound,
            use_qk_l2norm_in_kernel=True,
        )
    scatter_states(state, final_state.to(state.dtype), state_indices)
    return output
