# SPDX-License-Identifier: Apache-2.0
"""A3 Vector prototype for GLM-5.3-Flash TP1/PCP16 ShortConv and Q/K L2Norm."""

from functools import lru_cache

HEADS = 4
DIM = 128
WIDTH = HEADS * DIM
QKV_WIDTH = 3 * WIDTH
PROJECTION_WIDTH = QKV_WIDTH + HEADS + 2 * DIM
HISTORY = 3
CACHE_ROWS = HISTORY + 5  # The official A3 MTP5 profile allocates eight rows.
QK_EPS = 1e-6


def _convolution_rows(rows):
    """Repeat each 128-channel filter row across the token tile."""
    instructions = ["AscendC::SetMaskNorm();"]
    for tap in range(HISTORY + 1):
        operation = "Mul" if tap == 0 else "MulAddDst"
        for half in (0, 64):
            start = tap * DIM + half
            instructions.append(
                f"AscendC::{operation}(conv[{half}], window_fp32[{start}], "
                f"filter_fp32[{start}], static_cast<uint64_t>(64), "
                f"static_cast<uint8_t>({rows}), "
                "AscendC::BinaryRepeatParams{1, 1, 1, 16, 16, 0});"
            )
        instructions.append("AscendC::PipeBarrier<PIPE_V>();")
    return "\n".join(instructions)


@lru_cache(maxsize=32)
def kernel(tokens, has_history, max_tile_rows=64):
    import tilelang
    import tilelang.language as T

    if tokens < 1 or max_tile_rows not in (8, 16, 32, 64):
        raise ValueError("Expected a positive token count and a tile limit of 8, 16, 32 or 64")
    dim, history = DIM, HISTORY
    rows = max_tile_rows
    while tokens % rows:
        rows //= 2
    num_tiles = tokens // rows
    groups = min(4, num_tiles) if rows >= history else 1
    bands = 3 * HEADS
    num_cores = groups * bands // 2
    iterations = (num_tiles + groups - 1) // groups
    elements = rows * dim
    cache_slots = T.symbolic("cache_slots")
    convolution = _convolution_rows(rows)

    @tilelang.jit(out_idx=[], target="ascendc", platform="A3")
    def build():
        @T.prim_func
        def shortconv_qk(
            projected: T.Tensor((tokens, PROJECTION_WIDTH), "bfloat16"),
            weight: T.Tensor((history + 1, QKV_WIDTH), "bfloat16"),
            conv_state: T.Tensor((cache_slots, CACHE_ROWS, QKV_WIDTH), "bfloat16"),
            cache_index: T.Tensor((1,), "int32"),
            output: T.Tensor((3, tokens, WIDTH), "bfloat16"),
        ):
            with T.Kernel(num_cores, is_npu=True) as (core, lane):
                worker = core * 2 + lane
                head_band = worker % bands
                group = worker // bands
                band = head_band // HEADS
                col = head_band * dim
                out_col = (head_band % HEADS) * dim
                slot = cache_index[0]
                window = T.alloc_ub((rows + history, dim), "bfloat16")
                window_fp32 = T.alloc_ub((rows + history, dim), "float32")
                filter_bf16 = T.alloc_ub((history + 1, dim), "bfloat16")
                filter_fp32 = T.alloc_ub((history + 1, dim), "float32")
                conv = T.alloc_ub((rows, dim), "float32")
                work = T.alloc_ub((rows, dim), "float32")
                inv_norm = T.alloc_ub((rows, 1), "float32")
                tile_out = T.alloc_ub((rows, dim), "bfloat16")
                cache_tail = T.alloc_ub((history, dim), "bfloat16")
                zero = T.alloc_ub((dim,), "float32")

                with T.Scope("V"):
                    T.copy(weight[:, col : col + dim], filter_bf16)
                    if not has_history:
                        T.tile.fill(zero, 0.0)
                    T.barrier_all()
                    T.tile.cast(filter_fp32, filter_bf16, "CAST_NONE", (history + 1) * dim)
                    T.pipe_barrier("V")
                    for i in T.serial(iterations):
                        tile = i * groups + group
                        if tile < num_tiles:
                            first = tile * rows
                            if first >= history:
                                T.copy(projected[first - history : first + rows, col : col + dim], window)
                            else:
                                for previous in T.unroll(history):
                                    position = first - history + previous
                                    if position >= 0:
                                        T.copy(projected[position, col : col + dim], window[previous, :])
                                    else:
                                        if has_history:
                                            T.copy(
                                                conv_state[slot, first + previous, col : col + dim], window[previous, :]
                                            )
                                        else:
                                            T.tile.cast(window[previous, :], zero, "CAST_RINT", dim)
                                T.copy(projected[first : first + rows, col : col + dim], window[history:, :])
                            T.barrier_all()
                            T.tile.cast(window_fp32, window, "CAST_NONE", (rows + history) * dim)
                            T.pipe_barrier("V")
                            T._src_code(
                                convolution,
                                conv.access_ptr("w"),
                                window_fp32.access_ptr("r"),
                                filter_fp32.access_ptr("r"),
                            )
                            T.tile.silu(work, conv)
                            T.pipe_barrier("V")
                            T.tile.cast(tile_out, work, "CAST_RINT", elements)
                            T.pipe_barrier("V")
                            if band < 2:
                                # Match the native BF16 boundary between the
                                # convolution and normalization.
                                T.tile.cast(conv, tile_out, "CAST_NONE", elements)
                                T.pipe_barrier("V")
                                T.tile.mul(work, conv, conv)
                                T.pipe_barrier("V")
                                T.reduce_sum(work, inv_norm, dim=-1)
                                T.pipe_barrier("V")
                                T.tile.add(inv_norm, inv_norm, QK_EPS)
                                T.pipe_barrier("V")
                                T.tile.rsqrt(inv_norm, inv_norm)
                                T.pipe_barrier("V")
                                T.tile.broadcast(work, inv_norm)
                                T.pipe_barrier("V")
                                T.tile.mul(conv, conv, work)
                                T.pipe_barrier("V")
                                T.tile.cast(tile_out, conv, "CAST_RINT", elements)
                            T.barrier_all()
                            T.copy(tile_out, output[band, first : first + rows, out_col : out_col + dim])
                            T.barrier_all()

                    # A single owner per head writes the raw history, after
                    # all initial-state readers for that head are finished.
                    if group == 0:
                        if tokens >= history:
                            T.copy(projected[tokens - history :, col : col + dim], cache_tail)
                            T.barrier_all()
                            T.copy(cache_tail, conv_state[slot, :history, col : col + dim])
                        else:
                            T.copy(window[rows:, :], conv_state[slot, :history, col : col + dim])
                        T.barrier_all()

        return shortconv_qk

    return build()
