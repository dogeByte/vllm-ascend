# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from vllm.model_executor.layers.mamba.checkpoint import MambaPrefillCheckpointMetadata

import vllm_ascend.models.glm5next.ops.kda as kda
import vllm_ascend.ops.kda as kda_ops
from vllm_ascend.attention.gdn_attn_builder import AscendGDNHostMetadataBuilder
from vllm_ascend.models.glm5next.gdn_metadata import Glm5NextGDNHostMetadataBuilder
from vllm_ascend.models.glm5next.recoverssm_metadata import (
    AscendKDARecoverSSMMetadataBuilder,
    Glm5NextRecoverSSMMetadataBuilder,
)
from vllm_ascend.ops.triton.kda import kda_prefill_checkpoint as checkpoint


@pytest.mark.parametrize(
    "accepted,qkv_padding,direct_output",
    [(None, 0, False), (None, 64, False), ([1, 2, 1], 0, False), ([1, 2, 1], 64, False), (None, 64, True)],
)
@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
def test_recurrent_raw_gates_rollback_slots_and_padding(monkeypatch, accepted, qkv_padding, direct_output, state_dtype):
    q, k, v = (torch.ones(1, 4, 1, 128 + qkv_padding * i, dtype=torch.bfloat16)[..., :128] for i in (1, 2, 3))
    gate = q * 2
    beta = torch.zeros(1, 4, 1, dtype=torch.bfloat16)
    state = torch.zeros(8, 1, 128, 128, dtype=state_dtype)
    starts = torch.tensor([0, 1, 3], dtype=torch.int32)
    slots = torch.tensor([[2, 3], [5, 6], [0, 0]], dtype=torch.int32)
    accepted_tensor = None if accepted is None else torch.tensor(accepted, dtype=torch.int32)

    def recurrent(q_arg, k_arg, v_arg, gate_arg, beta_arg, state_arg, *, cu_seqlens, ssm_state_indices, **kwargs):
        # Preserve each view's strides and storage without materializing Q/K/V.
        assert q_arg is q and k_arg is k and v_arg is v
        assert kwargs["use_gate_in_kernel"] and kwargs["use_beta_sigmoid_in_kernel"]
        assert kwargs["safe_gate"] and kwargs["lower_bound"] == -4.0
        assert state_arg is state
        torch.testing.assert_close(gate_arg, gate)
        torch.testing.assert_close(beta_arg, beta)
        assert cu_seqlens is starts
        torch.testing.assert_close(ssm_state_indices, slots[:2])
        assert kwargs["state_v_first"] and kwargs["inplace_final_state"]
        assert not kwargs["output_final_state"]
        if accepted_tensor is not None:
            torch.testing.assert_close(kwargs["num_accepted_tokens"], accepted_tensor[:2])
        result = q_arg.clone()
        result[:, 3:] = float("nan")
        return result, None

    monkeypatch.setattr(kda_ops, "recurrent_kda", recurrent)
    destination = torch.full((1, 8, 1, 128), float("nan"), dtype=q.dtype) if direct_output else None

    def writeback(source: torch.Tensor, target: torch.Tensor, ends: torch.Tensor) -> None:
        assert destination is not None
        assert target is destination and ends is starts
        assert torch.isnan(source[:, 3:]).all()
        target.zero_()
        target[:, :3].copy_(source[:, :3])

    monkeypatch.setattr(kda, "write_recurrent_output", writeback)
    out = kda.recurrent_kda(
        q,
        k,
        v,
        gate,
        beta,
        state,
        starts,
        slots,
        torch.zeros(1),
        torch.zeros(128),
        -4,
        accepted_tensor,
        output_buffer=destination,
    )
    if direct_output:
        assert out is destination
    torch.testing.assert_close(out[:, :3], q[:, :3])
    if direct_output:
        # write_recurrent_output zeroes the captured buffer before copying.
        assert torch.count_nonzero(out[:, 3:]) == 0
    else:
        # The recurrent kernel writes valid rows only; padding rows are owned
        # by the caller (index_copy_ / write_recurrent_output), so the sentinel
        # NaNs written by the kernel must survive unchanged.
        assert torch.isnan(out[:, 3:]).all()


@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("compact", [False, True])
def test_chunk_uses_host_descriptors_and_preserves_vk_cache(monkeypatch, state_dtype, compact):
    q = torch.ones(1, 3, 1, 128, dtype=torch.bfloat16)
    state = torch.arange(4 * 128 * 128, dtype=torch.float32).reshape(4, 1, 128, 128).to(state_dtype)
    saved = state.clone()
    indices = torch.tensor([3, 1], dtype=torch.int32)
    has_initial = torch.tensor([True, False])
    keep = torch.tensor([0]) if compact else None
    metadata = SimpleNamespace(
        keep_meta=keep,
        cu_seqlens_host=(0, 3) if compact else (0, 1, 3),
        cu_seqlens_kern=None,
        chunk_indices_chunk64_host=(0, 0) if compact else (0, 0, 1, 0),
    )

    def chunk(q_arg, k_arg, v, g, beta, scale, chunk_size, **kwargs):
        assert kwargs["state_v_first"] and kwargs["use_gate_in_kernel"] and kwargs["safe_gate"]
        assert kwargs["cu_seqlens"] is metadata.cu_seqlens_host
        assert kwargs["chunk_indices"] is metadata.chunk_indices_chunk64_host
        assert kwargs["initial_state"].dtype == torch.float32
        assert kwargs["use_qk_l2norm_in_kernel"] is True
        assert l2norm.call_count == 0
        torch.testing.assert_close(kwargs["initial_state"][0], saved[3].float())
        if not compact:
            assert torch.count_nonzero(kwargs["initial_state"][1]) == 0
        torch.testing.assert_close(beta, torch.full_like(beta, 0.5))
        return v, torch.full_like(kwargs["initial_state"], 17)

    monkeypatch.setattr(kda_ops, "chunk_kda_fwd", chunk)
    l2norm = MagicMock(side_effect=lambda x: x)
    monkeypatch.setattr("vllm.third_party.flash_linear_attention.ops.l2norm.l2norm_fwd", l2norm)
    out = kda.chunk_kda(
        q, q, q, q, torch.zeros(1, 3, 1), state, indices, has_initial, metadata, torch.zeros(1), torch.zeros(128), -4
    )
    for call in l2norm.call_args_list:
        assert call.args[0].is_contiguous()
        torch.testing.assert_close(call.args[0], q)
    torch.testing.assert_close(out, q)
    assert (state[3] == 17).all()
    torch.testing.assert_close(state[0], saved[0])
    torch.testing.assert_close(state[2], saved[2])
    if compact:
        torch.testing.assert_close(state[1], saved[1])
    else:
        assert (state[1] == 17).all()


def test_only_enable_flash_kda_with_both_checkpoint_arguments(monkeypatch):
    def legacy_kda(q, k, v, *, output_final_state=False):
        pass

    def export_kda(q, k, v, *, checkpoint_offsets=None, checkpoint_output=None):
        pass

    glm = SimpleNamespace(flash_kda=legacy_kda)
    monkeypatch.setitem(sys.modules, "flashinfer", SimpleNamespace(glm=glm))
    monkeypatch.setattr(checkpoint, "is_310p", lambda: False)
    monkeypatch.setattr(checkpoint, "is_950", lambda: False)
    # Bypass the process-wide cache so a mocked backend never leaks into other tests.
    load_backend = checkpoint.load_flashinfer_kda.__wrapped__
    assert load_backend() is None
    glm.flash_kda = export_kda
    assert load_backend() is export_kda
    monkeypatch.setattr(checkpoint, "is_950", lambda: True)
    assert load_backend() is None


@pytest.mark.parametrize(
    "builder_cls,base_cls,includes_decodes",
    [
        pytest.param(Glm5NextGDNHostMetadataBuilder, AscendGDNHostMetadataBuilder, False, id="gdn"),
        pytest.param(Glm5NextRecoverSSMMetadataBuilder, AscendKDARecoverSSMMetadataBuilder, True, id="recoverssm"),
    ],
)
def test_prefill_checkpoint_single_call_and_cache_isolation(monkeypatch, builder_cls, base_cls, includes_decodes):
    # RecoverSSM also carries the ordinary decode in its non-spec checkpoint rows.
    lengths = [33, 0, 17, 65, 35]
    offsets = [32, 0, 0, 64, 32]
    slots = [8, 0, 7, 6, -1]
    if includes_decodes:
        lengths.insert(0, 1)
        offsets.insert(0, 0)
        slots.insert(0, 0)
    original = MambaPrefillCheckpointMetadata(
        checkpoint_offsets=torch.tensor(offsets, dtype=torch.int32),
        state_indices=torch.tensor(slots, dtype=torch.int32),
        offsets=offsets.copy(),
        query_lens=lengths.copy(),
    )
    chunk = SimpleNamespace(
        cu_seqlens_host=(0, 33, 33, 50, 115, 150),
        cu_seqlens_kern=(0, 33, 50, 115, 150),
        keep_meta=torch.tensor([True, False, True, True, True]),
    )
    metadata = SimpleNamespace(
        checkpoint=original, num_decodes=1, num_prefills=5, non_spec_prefill_metadata=SimpleNamespace(chunk=chunk)
    )
    monkeypatch.setattr(checkpoint, "async_tensor_h2d", torch.tensor)
    builder = builder_cls.__new__(builder_cls)
    base_build = MagicMock(return_value=metadata)
    monkeypatch.setattr(base_cls, "build", base_build)
    common = SimpleNamespace()
    assert builder.build(0, common) is metadata
    base_build.assert_called_once_with(0, common)
    plan = metadata.kda_checkpoint_plan
    assert metadata.checkpoint is original
    assert original.checkpoint_offsets.tolist() == original.offsets == offsets
    assert original.state_indices.tolist() == slots
    assert original.query_lens == lengths
    assert plan.conv_checkpoint.checkpoint_offsets.tolist() == [32, 0, 0, 64, 0]
    assert plan.conv_checkpoint.state_indices.tolist() == [8, 0, 7, 6, -1]

    # Every page has a unique value and padding that must survive both scatters.
    pool = torch.arange(10, dtype=torch.bfloat16).view(10, 1, 1, 1).expand(10, 1, 2, 3).clone()
    state = pool[..., :2]
    expected = pool.clone()
    x = torch.arange(150, dtype=torch.bfloat16).view(1, 150, 1, 1)

    def flash_kda(q, k, v, g, beta, a_log, dt_bias, **kwargs):
        assert kwargs["state_v_first"] and kwargs["output_final_state"]
        assert kwargs["cu_seqlens"].tolist() == [0, 33, 50, 115, 150]
        assert kwargs["checkpoint_offsets"].tolist() == [32, 0, 64, 0]
        assert kwargs["cu_seqlens"].dtype == kwargs["checkpoint_offsets"].dtype == torch.int64
        initial, saved = kwargs["initial_state"], kwargs["checkpoint_output"]
        assert initial.dtype == saved.dtype == g.dtype == beta.dtype == torch.float32
        saved.fill_(float("nan"))
        saved[0] = initial[0] + 6
        saved[2] = initial[2] + 10
        return v, initial + 20

    backend = MagicMock(side_effect=flash_kda)
    monkeypatch.setattr(checkpoint, "load_flashinfer_kda", lambda: backend)
    monkeypatch.setattr(checkpoint.torch_npu, "npu_format_cast", lambda tensor, fmt: tensor)
    # The second forward must read the first forward's final states, including
    # those of the two previously fresh requests. Each forward rewrites its snapshots.
    for step, values in enumerate(([10, 12, 24, 20, 22, 20], [30, 32, 44, 40, 42, 40])):
        output = checkpoint.chunk_kda_with_checkpoint(
            x,
            x,
            x,
            x,
            x[..., 0],
            state,
            torch.tensor([4, 0, 3, 2, 1]),
            torch.tensor([True, False, step > 0, True, step > 0]),
            chunk,
            torch.zeros(1),
            torch.zeros(1),
            -5.0,
            checkpoint_plan=plan,
        )
        assert backend.call_count == step + 1
        assert torch.equal(output, x)
        for page, value in zip([8, 6, 4, 3, 2, 1], values, strict=True):
            expected[page, ..., :2] = value
        assert torch.equal(pool, expected)


@pytest.mark.parametrize("offset,slot", [(0, 1), (32, 0), (32, -1)])
def test_no_checkpoint_without_offset_and_allocated_page(offset, slot):
    meta = MambaPrefillCheckpointMetadata(torch.tensor([offset]), torch.tensor([slot]), [offset], [33])
    chunk = SimpleNamespace(cu_seqlens_host=(0, 33), keep_meta=None)
    assert checkpoint.build_plan(meta, chunk) is None
    assert meta.checkpoint_offsets.tolist() == [offset]


@pytest.mark.parametrize("offset,length", [(-32, 33), (31, 33), (64, 33), (32, 34)])
def test_reject_invalid_checkpoint_metadata(offset, length):
    meta = MambaPrefillCheckpointMetadata(torch.tensor([offset]), torch.tensor([1]), [offset], [length])
    chunk = SimpleNamespace(cu_seqlens_host=(0, 33), keep_meta=None)
    with pytest.raises(ValueError, match="checkpoint"):
        checkpoint.build_plan(meta, chunk)
