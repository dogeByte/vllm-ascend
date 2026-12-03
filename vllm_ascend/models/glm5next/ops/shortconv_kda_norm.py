# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A3 Vector kernel for GLM KDA ReplaySSM target verification."""

import math
from functools import lru_cache
from typing import NamedTuple

import torch
from vllm.logger import init_logger

from vllm_ascend.ops.tilelang import HAS_TILELANG

logger = init_logger(__name__)

DIM = 128
TAPS = 4
CARRY = TAPS - 1
STATE_TILE_ROWS = 16
MAX_COPY_ELEMENTS = (1 << 31) - 1


def _repeat_mul(destination, left, right, offsets, strides, rows=128, *, operation="Mul"):
    """Two FP32 repeat instructions cover a 128-column UB matrix."""
    # The pinned AscendC codegen emits these UB variable names verbatim.
    # T._src_code access pointers keep their lifetimes visible to TileLang.
    statements = ["AscendC::SetMaskNorm();"]
    for shift in (0, 64):
        operands = []
        for tensor, start, block_stride in zip((destination, left, right), offsets, strides[:3], strict=True):
            offset = start + (shift if block_stride else 0)
            operands.append(f"{tensor}[{offset}]" if offset else tensor)
        statements.append(
            f"AscendC::{operation}({', '.join(operands)}, static_cast<uint64_t>(64), "
            f"static_cast<uint8_t>({rows}), AscendC::BinaryRepeatParams{strides});"
        )
    return "\n".join(statements)


def _project(vector, offset):
    return _repeat_mul("matrix_work", "current", vector, (0, 0, offset), (1, 1, 1, 16, 16, 0))


# Strides use AscendC's 32-byte hardware blocks. FP32 mask 64 covers
# one half of the 128-key row. A vector repeat stride of zero reuses it.
_DECAY_STATE = _repeat_mul("current", "decay", "current", (0, 0, 0), (1, 1, 1, 16, 0, 16))
_PROJECT_KEY = _project("qk", 128)
_PROJECT_QUERY = _project("qk", 0)
# A source block stride of zero reuses the eight BRCB lanes within a row.
# The source repeat stride of one advances to the next packed correction.
_STATE_UPDATE = _repeat_mul(
    "current",
    "qk",
    "packed_correction",
    (0, 128, 0),
    (1, 1, 0, 16, 0, 1),
    operation="MulAddDst",
)


class _KernelKey(NamedTuple):
    heads: int
    tokens: int
    state_dtype: str
    norm_dtype: str
    lower_bound: float
    eps: float
    qkv_stride: int
    beta_stride: int
    f_stride: int
    g_stride: int
    conv_page_stride: int
    conv_row_stride: int
    state_page_rows: int
    index_stride: int
    slots: int
    conv_size: int


def _make_kernel(key: _KernelKey):
    import tilelang
    import tilelang.language as T

    (
        heads,
        tokens,
        state_dtype,
        norm_dtype,
        lower_bound,
        eps,
        qkv_stride,
        beta_stride,
        f_stride,
        g_stride,
        conv_page_stride,
        conv_row_stride,
        state_page_rows,
        index_stride,
        slots,
        conv_size,
    ) = key
    dim, taps, carry, tile_rows = DIM, TAPS, CARRY, STATE_TILE_ROWS
    width = heads * dim
    conv_width = 3 * width
    rows = T.symbolic("rows")
    batch = T.symbolic("batch")
    starts_size = T.symbolic("starts_size")
    index_size = T.symbolic("index_size")
    record_capacity = T.symbolic("record_capacity")
    qkv_size = T.symbolic("qkv_size")
    beta_size = T.symbolic("beta_size")
    f_size = T.symbolic("f_size")
    g_size = T.symbolic("g_size")
    state_size = T.symbolic("state_size")

    @tilelang.jit(out_idx=[], target="ascendc", platform="A3")
    def build():
        @T.prim_func
        def main(
            qkv: T.Tensor((qkv_size,), "bfloat16"),
            beta_raw: T.Tensor((beta_size,), "bfloat16"),
            gate_f: T.Tensor((f_size,), "bfloat16"),
            gate_g: T.Tensor((g_size,), "bfloat16"),
            conv_history: T.Tensor((conv_size,), "bfloat16"),
            conv_weight: T.Tensor((taps, conv_width), "bfloat16"),
            accepted: T.Tensor((batch,), "int32"),
            query_starts: T.Tensor((starts_size,), "int32"),
            page_ids: T.Tensor((index_size,), "int32"),
            state: T.Tensor((state_size, dim), state_dtype),
            a_log: T.Tensor((heads,), "float32"),
            dt_bias: T.Tensor((heads, dim), "float32"),
            norm_weight: T.Tensor((dim,), norm_dtype),
            normalized: T.Tensor((rows, width), "bfloat16"),
            correction: T.Tensor((record_capacity, heads, tokens, dim), "float32"),
            kg: T.Tensor((record_capacity, heads, tokens, 2 * dim), "bfloat16"),
        ):
            with T.Kernel(T.ceildiv(batch * heads, 2), is_npu=True) as (
                block,
                subblock,
            ):
                window = T.alloc_ub((tokens + carry, dim), "bfloat16")
                filter_bf16 = T.alloc_ub((taps, dim), "bfloat16")
                filter_fp32 = T.alloc_ub((taps, dim), "float32")
                conv_product = T.alloc_ub((dim,), "float32")
                conv_accum = T.alloc_ub((dim,), "float32")
                convolved = T.alloc_ub((3 * tokens, dim), "bfloat16")

                # The names of these three buffers and qk/decay are used by
                # the AscendC repeat instructions above.
                current = T.alloc_ub((dim, dim), "float32")
                matrix_work = T.alloc_ub((dim, dim), "float32")
                packed_correction = T.alloc_ub((dim, 8), "float32")
                state_tile = T.alloc_ub((tile_rows, dim), "bfloat16")
                state_tile_fp32 = T.alloc_ub((tile_rows, dim), "float32")
                qk = T.alloc_ub((2, dim), "float32")
                square = T.alloc_ub((2, dim), "float32")
                qk_norm = T.alloc_ub((2,), "float32")
                v = T.alloc_ub((dim,), "float32")
                decay = T.alloc_ub((dim,), "float32")
                output_gate = T.alloc_ub((dim,), "float32")
                beta = T.alloc_ub((heads,), "float32")
                log_a = T.alloc_ub((heads,), "float32")
                bias = T.alloc_ub((dim,), "float32")
                weight = T.alloc_ub((dim,), "float32")
                out = T.alloc_ub((dim,), "float32")
                rms = T.alloc_ub((1,), "float32")
                ones = T.alloc_ub((dim,), "float32")
                beta_bf16 = T.alloc_ub((tokens, heads), "bfloat16")
                f_bf16 = T.alloc_ub((tokens, dim), "bfloat16")
                g_bf16 = T.alloc_ub((tokens, dim), "bfloat16")
                weight_raw = T.alloc_ub((dim,), norm_dtype)
                out_bf16 = T.alloc_ub((tokens, dim), "bfloat16")
                corr = T.alloc_ub((tokens, dim), "float32")

                with T.Scope("V"):
                    job = 2 * block + subblock
                    request = job // heads
                    head = job % heads
                    start = head * dim
                    row = query_starts[request]
                    count = query_starts[request + 1] - row
                    slot = page_ids[request * index_stride]
                    if slot > 0 and slot < slots and count > 0 and count <= tokens and row >= 0 and row + count <= rows:
                        first = T.max(0, T.min(accepted[request] - 1, tokens - 1))

                        # Each AIV owns one head and its full RMS reduction.
                        for band in T.serial(3):
                            col = band * width + start
                            history_base = slot * conv_page_stride + col
                            for tap in T.unroll(carry):
                                source = history_base + (first + tap) * conv_row_stride
                                T.copy(conv_history[source : source + dim], window[tap, :])
                            for token in T.serial(count):
                                source = (row + token) * qkv_stride + col
                                T.copy(qkv[source : source + dim], window[carry + token, :])
                            T.copy(conv_weight[:, col : col + dim], filter_bf16)
                            T.barrier_all()
                            # Keep raw inputs in the rollback window. Positions
                            # beyond the current request's window are untouched.
                            for token in T.serial(count + carry - 1):
                                dest = history_base + token * conv_row_stride
                                T.copy(window[token + 1, :], conv_history[dest : dest + dim])
                            T.tile.cast(filter_fp32, filter_bf16, "CAST_NONE", taps * dim)
                            T.pipe_barrier("V")
                            for token in T.serial(count):
                                T.tile.cast(conv_product, window[token, :], "CAST_NONE", dim)
                                T.pipe_barrier("V")
                                T.tile.mul(conv_accum, conv_product, filter_fp32[0, :])
                                T.pipe_barrier("V")
                                for tap in T.unroll(1, taps):
                                    T.tile.cast(conv_product, window[token + tap, :], "CAST_NONE", dim)
                                    T.pipe_barrier("V")
                                    T.tile.mul_add_dst(conv_accum, conv_product, filter_fp32[tap, :])
                                    T.pipe_barrier("V")
                                T.tile.silu(conv_product, conv_accum)
                                T.pipe_barrier("V")
                                T.tile.cast(
                                    convolved[band * tokens + token, :],
                                    conv_product,
                                    "CAST_RINT",
                                    dim,
                                )
                                T.pipe_barrier("V")
                            T.barrier_all()

                        checkpoint = slot * state_page_rows + head * dim
                        if state_dtype == "bfloat16":
                            for tile in T.serial(dim // tile_rows):
                                first_v = tile * tile_rows
                                source = checkpoint + first_v
                                T.copy(state[source : source + tile_rows, :], state_tile)
                                T.barrier_all()
                                T.tile.cast(state_tile_fp32, state_tile, "CAST_NONE", tile_rows * dim)
                                T.pipe_barrier("V")
                                T.copy(state_tile_fp32, current[first_v : first_v + tile_rows, :])
                                T.barrier_all()
                        else:
                            T.copy(state[checkpoint : checkpoint + dim, :], current)
                        T.copy(a_log, log_a)
                        T.copy(dt_bias[head, :], bias)
                        T.copy(norm_weight, weight_raw)
                        for token in T.serial(count):
                            f_base = (row + token) * f_stride + start
                            g_base = (row + token) * g_stride + start
                            beta_base = (row + token) * beta_stride
                            T.copy(gate_f[f_base : f_base + dim], f_bf16[token, :])
                            T.copy(gate_g[g_base : g_base + dim], g_bf16[token, :])
                            T.copy(beta_raw[beta_base : beta_base + heads], beta_bf16[token, :])
                        T.tile.fill(ones, 1.0)
                        T.barrier_all()
                        T.tile.exp(log_a, log_a)
                        if norm_dtype == "bfloat16":
                            T.tile.cast(weight, weight_raw, "CAST_NONE", dim)
                        else:
                            T.copy(weight_raw, weight)
                        T.barrier_all()

                        for token in T.serial(count):
                            T.tile.cast(qk[0, :], convolved[token, :], "CAST_NONE", dim)
                            T.tile.cast(qk[1, :], convolved[tokens + token, :], "CAST_NONE", dim)
                            T.tile.cast(v, convolved[2 * tokens + token, :], "CAST_NONE", dim)
                            T.tile.cast(decay, f_bf16[token, :], "CAST_NONE", dim)
                            T.tile.cast(output_gate, g_bf16[token, :], "CAST_NONE", dim)
                            T.tile.cast(beta, beta_bf16[token, :], "CAST_NONE", heads)
                            T.pipe_barrier("V")

                            T.tile.mul(square, qk, qk)
                            T.tile.add(decay, decay, bias)
                            T.tile.mul(output_gate, output_gate, -1.0)
                            T.tile.mul(beta, beta, -1.0)
                            T.pipe_barrier("V")
                            T.reduce_sum(square, qk_norm, dim=-1)
                            T.tile.mul(decay, decay, -log_a[head])
                            T.tile.exp(output_gate, output_gate)
                            T.tile.exp(beta, beta)
                            T.pipe_barrier("V")
                            T.tile.sqrt(qk_norm, qk_norm)
                            T.tile.exp(decay, decay)
                            T.tile.add(output_gate, output_gate, 1.0)
                            T.tile.add(beta, beta, 1.0)
                            T.pipe_barrier("V")
                            T.tile.add(decay, decay, 1.0)
                            T.tile.div(qk_norm, ones[:2], qk_norm)
                            T.tile.div(output_gate, ones, output_gate)
                            T.tile.div(beta, ones[:heads], beta)
                            T.barrier_all()
                            T.tile.div(decay, ones, decay)
                            T.tile.mul(
                                qk[0, :],
                                qk[0, :],
                                T.if_then_else(qk_norm[0] < float("inf"), qk_norm[0] * dim**-0.5, 1.0),
                            )
                            T.tile.mul(
                                qk[1, :],
                                qk[1, :],
                                T.if_then_else(qk_norm[1] < float("inf"), qk_norm[1], 1.0),
                            )
                            T.pipe_barrier("V")
                            T.tile.mul(decay, decay, lower_bound)
                            T.pipe_barrier("V")
                            T.tile.exp(decay, decay)
                            T.pipe_barrier("V")

                            T._src_code(_DECAY_STATE, current.access_ptr("rw"), decay.access_ptr("r"))
                            T.pipe_barrier("V")
                            T._src_code(
                                _PROJECT_KEY,
                                matrix_work.access_ptr("w"),
                                current.access_ptr("r"),
                                qk.access_ptr("r"),
                            )
                            T.pipe_barrier("V")
                            T.reduce_sum(matrix_work, corr[token, :], dim=-1)
                            T.pipe_barrier("V")
                            T.tile.sub(corr[token, :], v, corr[token, :])
                            T.pipe_barrier("V")
                            T.tile.mul(corr[token, :], corr[token, :], beta[head])
                            T.pipe_barrier("V")
                            T.tile.brcb_experiment(packed_correction, corr[token, :], dim // 8, 1, 8)
                            T.pipe_barrier("V")
                            T._src_code(
                                _STATE_UPDATE,
                                current.access_ptr("rw"),
                                qk.access_ptr("r"),
                                packed_correction.access_ptr("r"),
                            )
                            T.pipe_barrier("V")
                            T._src_code(
                                _PROJECT_QUERY,
                                matrix_work.access_ptr("w"),
                                current.access_ptr("r"),
                                qk.access_ptr("r"),
                            )
                            T.pipe_barrier("V")
                            T.reduce_sum(matrix_work, out, dim=-1)
                            T.pipe_barrier("V")

                            # Preserve the BF16 boundary between the two native ops.
                            T.tile.cast(out_bf16[token, :], out, "CAST_RINT", dim)
                            T.pipe_barrier("V")
                            T.tile.cast(out, out_bf16[token, :], "CAST_NONE", dim)
                            T.pipe_barrier("V")
                            T.tile.mul(square[0, :], out, out)
                            T.pipe_barrier("V")
                            T.reduce_sum(square[0, :], rms)
                            T.pipe_barrier("V")
                            T.tile.mul(rms, rms, 1.0 / dim)
                            T.pipe_barrier("V")
                            T.tile.add(rms, rms, eps)
                            T.pipe_barrier("V")
                            T.tile.sqrt(rms, rms)
                            T.pipe_barrier("V")
                            T.tile.div(rms, ones[:1], rms)
                            T.barrier_all()
                            T.tile.mul(out, out, rms[0])
                            T.pipe_barrier("V")
                            T.tile.mul(out, out, weight)
                            T.pipe_barrier("V")
                            T.tile.mul(out, out, output_gate)
                            T.pipe_barrier("V")
                            T.tile.cast(out_bf16[token, :], out, "CAST_RINT", dim)
                            T.pipe_barrier("V")

                        for token in T.serial(count):
                            T.copy(out_bf16[token, :], normalized[row + token, start : start + dim])
                            T.copy(corr[token, :], correction[request, head, token, :])
                            T.copy(convolved[tokens + token, :], kg[request, head, token, :dim])
                            T.copy(f_bf16[token, :], kg[request, head, token, dim:])
                        T.barrier_all()

        return main

    return build()


def _storage_rows(tensor: torch.Tensor, stride: int, width: int) -> torch.Tensor:
    """A contiguous address space for a tensor whose leading rows can have gaps."""
    size = (tensor.size(0) - 1) * stride + width
    return tensor.as_strided((size,), (1,))


def _row_layout(tensor: torch.Tensor, shape: tuple[int, ...]) -> bool:
    tail = 1
    for size, stride in zip(reversed(shape[1:]), reversed(tensor.stride()[1:]), strict=True):
        if stride != tail:
            return False
        tail *= size
    return tensor.shape == shape and tensor.stride(0) >= tail and tensor.stride(0) % 16 == 0


@lru_cache(maxsize=16)
def _load_kernel(key: _KernelKey):
    # This fork of TileLang provides the A3 AscendC dialect used by the kernel.
    # Resolve the optional dependency during warmup, before any state can be written.
    if not HAS_TILELANG:
        logger.info_once("GLM KDA uses the native path because TileLang is unavailable.")
        return None
    if torch.npu.is_current_stream_capturing():
        logger.warning_once("GLM KDA kernel was not warmed up before graph capture. Using the native path.")
        return None
    try:
        kernel = _make_kernel(key)
    except Exception as exc:
        logger.warning_once("GLM KDA TileLang kernel is unavailable (%s). Using the native path.", type(exc).__name__)
        return None
    logger.info_once("GLM KDA loaded the A3 TileLang verify kernel.")
    return kernel


def try_shortconv_kda_norm(
    qkv: torch.Tensor,
    raw_gate: torch.Tensor,
    raw_beta: torch.Tensor,
    output_gate: torch.Tensor,
    conv_history: torch.Tensor,
    conv_weight: torch.Tensor,
    checkpoint: torch.Tensor,
    query_starts: torch.Tensor,
    page_ids: torch.Tensor,
    accepted: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    norm_weight: torch.Tensor,
    output: torch.Tensor,
    correction: torch.Tensor,
    key_gate: torch.Tensor,
    *,
    lower_bound: float | None,
    eps: float,
    clear_output: bool = True,
) -> bool:
    """Verify packed target tokens, updating ShortConv history and ReplaySSM records in place.

    Checkpoints and ShortConv history are indexed by physical page. The two
    record buffers are indexed by request order and consumed by the existing
    commit after sampling. Query starts and page IDs stay on the device during
    warmup, capture and replay.

    The caller may skip the clear when it has already zero-initialized output.
    """
    if qkv.device.type != "npu" or lower_bound is None or not math.isfinite(lower_bound):
        return False
    if lower_bound > 0 or not math.isfinite(eps) or eps <= 0:
        return False
    if correction.ndim != 4 or qkv.ndim != 2 or page_ids.ndim != 1 or conv_history.ndim != 3:
        return False

    capacity, heads, tokens, dim = correction.shape
    rows = qkv.shape[0]
    batch = page_ids.numel()
    slots = conv_history.shape[0]
    history = tokens + CARRY - 1
    width = heads * dim
    conv_width = 3 * width
    if dim != DIM or heads not in (32, 64) or tokens not in (4, 6) or not (0 < batch <= capacity):
        return False
    if rows == 0 or slots == 0 or page_ids.stride(0) <= 0:
        return False

    bf16, fp32, i32 = torch.bfloat16, torch.float32, torch.int32
    if checkpoint.dtype not in (bf16, fp32) or norm_weight.dtype not in (bf16, fp32):
        return False
    contiguous = (
        (conv_weight, (TAPS, conv_width), bf16),
        (output, (rows, heads, dim), bf16),
        (a_log, (heads,), fp32),
        (dt_bias, (heads, dim), fp32),
        (norm_weight, (dim,), norm_weight.dtype),
        (query_starts, (batch + 1,), i32),
        (accepted, (batch,), i32),
        (correction, (capacity, heads, tokens, dim), fp32),
        (key_gate, (capacity, heads, tokens, 2 * dim), bf16),
    )
    strided = (
        (qkv, (rows, conv_width), bf16),
        (raw_beta, (rows, heads), bf16),
        (raw_gate, (rows, heads, dim), bf16),
        (output_gate, (rows, heads, dim), bf16),
        (checkpoint, (slots, heads, dim, dim), checkpoint.dtype),
    )
    if any(
        t.device != qkv.device or t.dtype != dtype or t.shape != shape or not t.is_contiguous()
        for t, shape, dtype in contiguous
    ):
        return False
    if any(
        t.device != qkv.device or t.dtype != dtype or t.ndim != len(shape) or not _row_layout(t, shape)
        for t, shape, dtype in strided
    ):
        return False
    if page_ids.device != qkv.device or page_ids.dtype != i32 or conv_history.device != qkv.device:
        return False

    conv_page_stride, conv_row_stride, conv_channel_stride = conv_history.stride()
    history_span = (history - 1) * conv_row_stride + conv_width
    conv_size = (slots - 1) * conv_page_stride + history_span
    state_size = (slots - 1) * checkpoint.stride(0) + heads * dim * dim
    # AscendC's copy lowering requires 32-bit slice indices.
    if max(conv_size, state_size) > MAX_COPY_ELEMENTS:
        return False
    if (
        conv_history.shape[1:] != (history, conv_width)
        or conv_history.dtype != bf16
        or conv_channel_stride != 1
        or conv_row_stride < conv_width
        or conv_row_stride % 16 != 0
        or conv_page_stride < history_span
        or conv_page_stride % 16 != 0
        or checkpoint.stride(0) % dim != 0
    ):
        return False

    key = _KernelKey(
        heads,
        tokens,
        "float32" if checkpoint.dtype == fp32 else "bfloat16",
        "float32" if norm_weight.dtype == fp32 else "bfloat16",
        lower_bound,
        eps,
        qkv.stride(0),
        raw_beta.stride(0),
        raw_gate.stride(0),
        output_gate.stride(0),
        conv_page_stride,
        conv_row_stride,
        checkpoint.stride(0) // dim,
        page_ids.stride(0),
        slots,
        conv_size,
    )
    kernel = _load_kernel(key)
    if kernel is None:
        return False

    # Neither allocation nor packing is required. The graph owns all outputs.
    # Clear unused output rows; padded metadata never writes state or records.
    if clear_output:
        output.zero_()
    kernel(
        _storage_rows(qkv, key.qkv_stride, conv_width),
        _storage_rows(raw_beta, key.beta_stride, heads),
        _storage_rows(raw_gate, key.f_stride, width),
        _storage_rows(output_gate, key.g_stride, width),
        _storage_rows(conv_history, conv_page_stride, history_span),
        conv_weight,
        accepted,
        query_starts,
        _storage_rows(page_ids, key.index_stride, 1),
        _storage_rows(checkpoint, checkpoint.stride(0), heads * dim * dim).view(-1, dim),
        a_log,
        dt_bias,
        norm_weight,
        output.view(rows, width),
        correction,
        key_gate,
    )
    return True
