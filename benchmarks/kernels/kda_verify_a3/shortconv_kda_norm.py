# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A3 Vector kernel for GLM-5.3-Flash TP1, six-token RecoverSSM verify."""

import math
from functools import lru_cache

import torch

TOKENS = 6
HEADS = 64
DIM = 128
WIDTH = HEADS * DIM
CONV_WIDTH = 3 * WIDTH
TAPS = 4
CARRY = TAPS - 1
HISTORY = TOKENS + CARRY - 1
PROJECTED_WIDTH = CONV_WIDTH + HEADS + 2 * DIM
STATE_TILE_ROWS = 16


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


@lru_cache(maxsize=16)
def _make_kernel(lower_bound, eps, state_dtype):
    import tilelang
    import tilelang.language as T

    batch = T.symbolic("batch")
    tokens, heads, dim = TOKENS, HEADS, DIM
    width, conv_width, taps, carry = WIDTH, CONV_WIDTH, TAPS, CARRY
    history, projected_width, tile_rows = HISTORY, PROJECTED_WIDTH, STATE_TILE_ROWS

    @tilelang.jit(out_idx=[10, 11, 12], target="ascendc", platform="A3")
    def build():
        @T.prim_func
        def main(
            projected: T.Tensor((batch * tokens, projected_width), "bfloat16"),
            gate_f: T.Tensor((batch * tokens, width), "bfloat16"),
            gate_g: T.Tensor((batch * tokens, width), "bfloat16"),
            conv_history: T.Tensor((batch, history, conv_width), "bfloat16"),
            conv_weight: T.Tensor((taps, conv_width), "bfloat16"),
            accepted: T.Tensor((batch,), "int32"),
            state: T.Tensor((batch, heads, dim, dim), state_dtype),
            a_log: T.Tensor((heads,), "float32"),
            dt_bias: T.Tensor((heads, dim), "float32"),
            norm_weight: T.Tensor((dim,), "bfloat16"),
            normalized: T.Tensor((batch * tokens, width), "bfloat16"),
            correction: T.Tensor((batch, heads, tokens, dim), "float32"),
            kg: T.Tensor((batch, heads, tokens, 2 * dim), "bfloat16"),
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
                weight_bf16 = T.alloc_ub((dim,), "bfloat16")
                out_bf16 = T.alloc_ub((tokens, dim), "bfloat16")
                corr = T.alloc_ub((tokens, dim), "float32")

                with T.Scope("V"):
                    job = 2 * block + subblock
                    request = job // heads
                    head = job % heads
                    start = head * dim
                    row = request * tokens
                    first = T.max(0, T.min(accepted[request] - 1, tokens - 1))

                    # Each AIV owns one full head, including all of the lanes
                    # required by the final RMS reduction.
                    for band in T.serial(3):
                        col = band * width + start
                        T.copy(
                            conv_history[request, first : first + carry, col : col + dim],
                            window[:carry, :],
                        )
                        T.copy(
                            projected[row : row + tokens, col : col + dim],
                            window[carry:, :],
                        )
                        T.copy(conv_weight[:, col : col + dim], filter_bf16)
                        T.barrier_all()
                        # Keep raw inputs in the rollback window. This write
                        # follows the read of all three history rows.
                        T.copy(window[1:, :], conv_history[request, :, col : col + dim])
                        T.tile.cast(filter_fp32, filter_bf16, "CAST_NONE", taps * dim)
                        T.pipe_barrier("V")
                        for token in T.serial(tokens):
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

                    if state_dtype == "bfloat16":
                        for tile in T.serial(dim // tile_rows):
                            first_v = tile * tile_rows
                            T.copy(
                                state[request, head, first_v : first_v + tile_rows, :],
                                state_tile,
                            )
                            T.barrier_all()
                            T.tile.cast(state_tile_fp32, state_tile, "CAST_NONE", tile_rows * dim)
                            T.pipe_barrier("V")
                            T.copy(state_tile_fp32, current[first_v : first_v + tile_rows, :])
                            T.barrier_all()
                    else:
                        T.copy(state[request, head, :, :], current)
                    T.copy(a_log, log_a)
                    T.copy(dt_bias[head, :], bias)
                    T.copy(norm_weight, weight_bf16)
                    T.copy(gate_f[row : row + tokens, start : start + dim], f_bf16)
                    T.copy(gate_g[row : row + tokens, start : start + dim], g_bf16)
                    T.copy(
                        projected[row : row + tokens, conv_width : conv_width + heads],
                        beta_bf16,
                    )
                    T.tile.fill(ones, 1.0)
                    T.barrier_all()
                    T.tile.exp(log_a, log_a)
                    T.tile.cast(weight, weight_bf16, "CAST_NONE", dim)
                    T.barrier_all()

                    for token in T.serial(tokens):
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

                    T.copy(out_bf16, normalized[row : row + tokens, start : start + dim])
                    T.copy(corr, correction[request, head, :, :])
                    T.copy(convolved[tokens : 2 * tokens, :], kg[request, head, :, :dim])
                    T.copy(f_bf16, kg[request, head, :, dim:])
                    T.barrier_all()

        return main

    return build()


def fused_shortconv_kda_norm(
    projected,
    gate_f,
    gate_g,
    conv_history,
    conv_weight,
    accepted,
    state,
    a_log,
    dt_bias,
    norm_weight,
    *,
    lower_bound: float,
    eps: float,
):
    """Run one AIV launch on a compact full-verification batch on Ascend A3.

    ``projected`` is packed as Q|K|V|beta|f-latent|g-latent. ``accepted``
    contains the previous iteration's 1-based accepted counts. This updates
    ``conv_history`` in place and reads ``state`` as a V-by-K checkpoint.
    Returns BF16 normalized tokens, FP32 corrections, and BF16 (K, gate_f)
    records. The caller commits the accepted prefix through RecoverSSM.
    """
    if conv_history.ndim != 3 or conv_history.shape[0] <= 0:
        raise ValueError("conv_history must contain a nonempty compact batch")
    if state.dtype not in (torch.bfloat16, torch.float32):
        raise ValueError("state must use BF16 or FP32 checkpoints")
    if lower_bound is None or not math.isfinite(lower_bound) or lower_bound > 0:
        raise ValueError("lower_bound must be finite and nonpositive")
    if not math.isfinite(eps) or eps <= 0:
        raise ValueError("eps must be finite and positive")

    batch = conv_history.shape[0]
    rows = batch * TOKENS
    bf16, fp32 = torch.bfloat16, torch.float32
    operands = (
        ("projected", projected, (rows, PROJECTED_WIDTH), bf16),
        ("gate_f", gate_f, (rows, WIDTH), bf16),
        ("gate_g", gate_g, (rows, WIDTH), bf16),
        ("conv_history", conv_history, (batch, HISTORY, CONV_WIDTH), bf16),
        ("conv_weight", conv_weight, (TAPS, CONV_WIDTH), bf16),
        ("accepted", accepted, (batch,), torch.int32),
        ("state", state, (batch, HEADS, DIM, DIM), state.dtype),
        ("a_log", a_log, (HEADS,), fp32),
        ("dt_bias", dt_bias, (HEADS, DIM), fp32),
        ("norm_weight", norm_weight, (DIM,), bf16),
    )
    device = projected.device
    if device.type != "npu":
        raise ValueError("this TileLang kernel requires an Ascend A3 NPU")
    for name, tensor, shape, dtype in operands:
        if tensor.shape != shape or tensor.dtype != dtype or not tensor.is_contiguous() or tensor.device != device:
            raise ValueError(f"{name} must be contiguous {dtype} {shape} on {device}")

    state_dtype = "float32" if state.dtype == fp32 else "bfloat16"
    kernel = _make_kernel(float(lower_bound), float(eps), state_dtype)
    return kernel(projected, gate_f, gate_g, conv_history, conv_weight, accepted, state, a_log, dt_bias, norm_weight)
