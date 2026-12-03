# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch


@torch.inference_mode()
def test_glm_mtp5_tilelang_verify_aclgraph_replay():
    pytest.importorskip("torch_npu")
    tile_language = pytest.importorskip("tilelang.language")
    if not hasattr(tile_language, "tile") or not hasattr(tile_language.tile, "brcb_experiment"):
        pytest.skip("Requires the AscendC dialect of TileLang")

    from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first

    from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
    from vllm_ascend.models.glm5next.ops.causal_conv1d import causal_conv1d
    from vllm_ascend.models.glm5next.ops.shortconv_kda_norm import try_shortconv_kda_norm
    from vllm_ascend.ops.triton.kda.recoverssm import KDARecoverSSMCommitContext, kda_recoverssm_verify

    if not get_current_hardware_profile().supports(HardwareCapability.TILELANG_KDA_VERIFY):
        pytest.skip("Requires Ascend A3")

    torch.manual_seed(913)
    heads, dim, tokens, slots = 64, 128, 6, 6
    rows, capacity = 24, 5
    width = heads * dim
    conv_width = 3 * width
    history_len = tokens + 2
    bf16, fp32 = torch.bfloat16, torch.float32

    def random(shape, dtype=bf16, scale=0.2):
        return (torch.randn(shape, device="npu", dtype=fp32) * scale).to(dtype)

    projected = random((rows, conv_width + 3 * dim))
    qkv, beta = projected[:, :conv_width], projected[:, conv_width : conv_width + heads]
    gate_f = random((rows, width)).view(rows, heads, dim)
    gate_g = random((rows, width)).view(rows, heads, dim)
    conv_weight = random((4, conv_width))
    norm_weight = 1 + random((dim,))
    a_log, dt_bias = random((heads,), fp32), random((heads, dim), fp32)
    lower_bound, eps = -5.0, 1e-5

    stride = conv_width + dim
    page_stride = history_len * stride + dim
    history = random((slots, page_stride)).as_strided((slots, history_len, conv_width), (page_stride, stride, 1))
    initial_history = history.clone()
    state_width = heads * dim * dim
    checkpoint = random((slots, state_width + dim)).as_strided(
        (slots, heads, dim, dim), (state_width + dim, dim * dim, dim, 1)
    )
    initial_checkpoint = checkpoint.clone()
    correction = torch.empty((capacity, heads, tokens, dim), dtype=fp32, device="npu")
    records = torch.empty((capacity, heads, tokens, 2 * dim), dtype=bf16, device="npu")
    output = torch.empty((rows, heads, dim), dtype=bf16, device="npu")

    starts = torch.empty(5, device="npu", dtype=torch.int32)
    pages = torch.empty((4, tokens), device="npu", dtype=torch.int32)[:, 0]
    accepted = torch.empty(4, device="npu", dtype=torch.int32)
    native_history, native_checkpoint = initial_history.clone(), initial_checkpoint.clone()
    native_correction, native_records = torch.empty_like(correction), torch.empty_like(records)

    def bind_commit(conv, state, corr, kg):
        layer = SimpleNamespace(
            kv_cache=(conv.transpose(-1, -2) if is_conv_state_dim_first() else conv, state),
            recoverssm_records=SimpleNamespace(
                correction=corr, key_gate=kg, decay_cache=None, normalized_key_cache=None
            ),
            A_log=a_log,
            dt_bias=dt_bias,
            gate_lower_bound=lower_bound,
            local_num_heads=heads,
            head_dim=dim,
        )
        return KDARecoverSSMCommitContext.create([layer], spec_query_len=tokens, max_num_reqs=capacity)

    fused_commit = bind_commit(history, checkpoint, correction, records)
    native_commit = bind_commit(native_history, native_checkpoint, native_correction, native_records)

    def stage(new_starts, new_pages, new_accepted):
        for dst, values in ((starts, new_starts), (pages, new_pages), (accepted, new_accepted)):
            dst.copy_(torch.tensor(values, dtype=torch.int32, device="npu"))

    def fused():
        assert try_shortconv_kda_norm(
            qkv,
            gate_f,
            beta,
            gate_g,
            history,
            conv_weight,
            checkpoint,
            starts,
            pages,
            accepted,
            a_log,
            dt_bias,
            norm_weight,
            output,
            correction,
            records,
            lower_bound=lower_bound,
            eps=eps,
        ), "The supported official shape must select the TileLang path"

    stage([0, 6, 7, 11, 11], [3, 1, 4, 0], [1, 1, 1, 1])
    warmup = torch.npu.Stream()
    warmup.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(warmup):
        fused()
    torch.npu.current_stream().wait_stream(warmup)
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        fused()

    for new_starts, new_pages, new_accepted in (
        ([0, 6, 7, 11, 11], [3, 1, 4, 0], [1, 1, 1, 1]),
        ([0, 2, 8, 9, 9], [4, 3, 1, 0], [2, 6, 3, 1]),
    ):
        stage(new_starts, new_pages, new_accepted)
        history.copy_(initial_history)
        checkpoint.copy_(initial_checkpoint)
        correction.fill_(7)
        records.fill_(7)
        output.fill_(7)
        graph.replay()

        real_rows = new_starts[-1]
        native_history.copy_(initial_history)
        native_checkpoint.copy_(initial_checkpoint)
        convolved = causal_conv1d(
            qkv[:real_rows].contiguous(),
            conv_weight,
            native_history,
            starts,
            pages,
            run_mode=1,
            num_accepted_tokens=accepted,
        )
        q, k, v = (x.view(1, real_rows, heads, dim) for x in convolved.split(width, dim=1))
        core = kda_recoverssm_verify(
            q,
            k,
            v,
            gate_f[:real_rows].unsqueeze(0),
            beta[:real_rows].unsqueeze(0),
            a_log,
            dt_bias,
            lower_bound,
            native_checkpoint,
            native_correction,
            native_records,
            starts,
            pages,
            tokens,
        )[0].float()
        native_output = core * torch.rsqrt(core.square().mean(dim=-1, keepdim=True) + eps)
        native_output = (native_output * norm_weight.float() * gate_g[:real_rows].float().sigmoid()).to(bf16)

        torch.testing.assert_close(output[:real_rows], native_output, rtol=0.025, atol=0.002)
        assert output[real_rows:].count_nonzero().item() == 0
        torch.testing.assert_close(history, native_history, rtol=0, atol=0)
        torch.testing.assert_close(checkpoint, initial_checkpoint, rtol=0, atol=0)
        for request, (begin, end) in enumerate(zip(new_starts, new_starts[1:])):
            count = end - begin
            torch.testing.assert_close(
                correction[request, :, :count], native_correction[request, :, :count], rtol=0.02, atol=0.001
            )
            torch.testing.assert_close(
                records[request, :, :count, :dim], native_records[request, :, :count, :dim], rtol=0.02, atol=0.001
            )
            torch.testing.assert_close(
                records[request, :, :count, dim:], gate_f[begin:end].transpose(0, 1), rtol=0, atol=0
            )
            assert (correction[request, :, count:] == 7).all().item()
            assert (records[request, :, count:] == 7).all().item()
        assert (correction[len(new_pages) :] == 7).all().item()
        assert (records[len(new_pages) :] == 7).all().item()

        # Request zero commits across a prefix-cache page boundary. The other
        # active requests commit in place, and the empty request stays masked.
        accepted_now = torch.tensor([2, 1, 1, 0], dtype=torch.int32, device="npu")
        block_table = torch.tensor(
            [[new_pages[0], 5], [new_pages[1], 0], [new_pages[2], 0], [0, 0]], dtype=torch.int32, device="npu"
        )
        computed = torch.tensor([7, 3, 3, 0], dtype=torch.int32, device="npu")
        for commit in (fused_commit, native_commit):
            commit.commit(
                accepted_now,
                pages,
                starts,
                block_table=block_table,
                num_computed_tokens=computed,
                mamba_block_size=8,
            )
        torch.testing.assert_close(history, native_history, rtol=0, atol=0)
        torch.testing.assert_close(checkpoint, native_checkpoint, rtol=0.02, atol=0.001)
        assert not torch.equal(checkpoint[5], initial_checkpoint[5])
