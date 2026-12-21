# KDA prefill checkpoint

## Description

- **Function** — [Glm5NextLinearAttention._forward_core](../../../models/glm5next/kda.py)
  can save a reusable prefix while finishing a GLM-5.3-Flash prefill.
  The layer saves the convolution history before calling the
  [KDA wrapper](../kda/kda_prefill_checkpoint.py), which returns attention for
  every packed token and updates the recurrent cache pages in place.
- **Formula** — For each head, normalize the query and key with
  `x / sqrt(sum(x²) + 1e-6)`. Let `S` be the previous value-by-key state.
  The token update in VK order is

    `d = exp(lower_bound * sigmoid(exp(a_log) * (raw_gate + dt_bias)))`

    `D = S * d[None, :]`

    `S = D + outer(sigmoid(raw_beta) * (v - D @ k), k)`

    `output = (S @ q) / sqrt(128)`

- **Algorithm flow** — The metadata builder prepares one plan per batch.
  It drops any leading ordinary decode rows from RecoverSSM metadata and
  masks unallocated destinations in a private offset tensor. Before causal
  convolution can reuse the projection buffer, the vLLM exporter copies
  the last `width` raw QKV rows ending at each checkpoint. The recurrent
  path removes empty sequences, gathers initial states and calls
  `flashinfer.glm.flash_kda` once for the complete packed prefill.
  The operator writes the state after each requested token count and
  returns the final states separately. Only written snapshots are scattered
  to reserved pages. Final states go to the active pages.
- **Supported modes** — Eager prefill on Atlas A2 and A3 with a compatible
  FlashInfer-Ascend build. The optimization is model-specific. Decode and
  speculative verification use their existing paths.

## Parameters

`T` counts packed prefill tokens, `H` local heads, `R` prefill rows,
`N` nonempty rows and `P` cache pages. `W = 3 * H * 128`. All arguments
are required unless a default is shown.

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `checkpoint` | Input | Per-row offsets and reserved pages with host offsets and lengths | MambaPrefillCheckpointMetadata | INT32 vectors and Python lists |
| `chunk` / `metadata` | Input | Packed boundaries and optional nonempty-row mask | GDNChunkedPrefillMetadata | Host tuples and optional BOOL [R] |
| `num_decodes` | Attribute | Leading checkpoint rows to skip, default 0 | int | Scalar |
| `checkpoint_plan` | Input | Convolution metadata, compact starts, offsets and destination mapping | KDACheckpointPlan | INT64 [N+1] and [N] for FlashInfer, optional selected rows and page indices |
| `raw_qkv` | Input | Packed projection before convolution | BF16 | [T, W] |
| `starts` | Input | Prefill boundaries, including empty rows | INT32 | [R+1] |
| `width` | Attribute | Convolution kernel width minus one | int | 1, 2 or 3 |
| `conv_state` | Input/Output | First `width` history rows updated only on saved pages | BF16 or FP32 | [P, history, W], strided |
| `q`, `k`, `v` | Input | Post-convolution projections | BF16 | [1, T, H, 128] |
| `raw_gate`, `raw_beta` | Input | Unactivated gate and update logits, promoted to FP32 | BF16 | [1, T, H, 128] and [1, T, H] |
| `state` | Input/Output | Recurrent cache, gathered and computed in FP32, stored in the cache dtype | BF16 or FP32 | [P, H, 128, 128], VK, contiguous per page |
| `state_indices`, `has_initial_state` | Input | Active pages and flags, with zero initial state for fresh sequences | INT32 or INT64, BOOL | [R] |
| `a_log`, `dt_bias` | Input | Per-head log scale and key-channel bias | FP32 | [1, 1, H, 1] and [H * 128] |
| `lower_bound` | Attribute | Lower bound for the log decay | float | [-5, 0) |
| `output` | Output | Attention in the original token order | BF16 | [1, T, H, 128] |

## Constraints

- Enable prefix caching. The layer enforces head dimension 128 and BF16
  activations at initialization. FlashInfer supports 4 or 8 local heads
  and up to 131072 tokens per call. The layer advertises 32-token alignment
  when the scheduler's token budget fits this limit. It uses
  `max_num_scheduled_tokens` when set and falls back to `max_num_batched_tokens`
  so extra buffer padding does not disable checkpoints. Shared layerwise
  offload buffers cannot hold the extra page. A5, 310P and installations without the
  checkpoint API keep the existing prefill path. Graph capture of the
  FlashInfer operator is outside the supported scope.
- Each sequence can export at most one snapshot. Offset zero disables
  export. A positive offset counts tokens from that sequence's query start,
  must be divisible by 32 and cannot exceed its query length. Thus an
  eligible batch has `32 <= T <= 131072`. Other rows and tails may be
  shorter than 32. The compact boundaries increase strictly from 0 to `T`.
- The scheduler supplies distinct active and reserved pages. A checkpoint
  page index of zero or less is ignored. With no valid snapshots,
  `build_plan` returns `None` and the layer uses ordinary `chunk_kda`.
  Input metadata and projection tensors are read-only to these wrappers.
  Only selected cache pages are mutated. Unwritten temporary FP32
  checkpoint rows must never be copied into the cache.

## Origin and Differences

The layer combines vLLM's `MambaPrefillCheckpointExporter` with
[FlashInfer-Ascend GLM KDA](https://gitcode.com/weixin_43383780/flashinfer-ascend/commit/d026e87d4199a32ad1ed5ae648b002cbf0a45b5c).
The KDA wrapper prepares contiguous ND tensors, passes both `checkpoint_offsets` and
`checkpoint_output`, and requests VK final states in the same call.
This avoids reloading a rounded BF16 snapshot to process the tail.
The AscendC backend is ahead-of-time compiled.
The layer reuses the existing Triton convolution exporter and initial-state
gather. It adds no JIT kernels or warmup registrations.

## Test Cases

The single-card test compares attention, checkpoints and final states
separately against the token-by-token FP32 recurrence above, rounded to the
destination dtype. It covers both head counts, both cache dtypes, all
history widths, fresh and resumed rows, exact boundaries, skipped rows,
a packed batch and a 4097-token prompt. Raw convolution history, padding,
untouched pages and integer mappings require exact equality.

At least 99% of elements must satisfy
`abs(actual - reference) <= atol + rtol * abs(reference)`. The maximum
absolute error must also stay within the corresponding limit.

| Output dtype | rtol | atol | Maximum absolute error |
| --- | --- | --- | --- |
| BF16 | 2^-6 | 2^-6 | 1 |
| FP32 | 2^-10 | 2^-16 | 0.01 |

The CPU tests also check that successive forwards read the updated active
pages and make exactly one KDA prefill call per forward. The convolution
test overwrites the same reserved pages with different inputs.

Run from the repository root with a checkpoint-capable FlashInfer-Ascend
build for the target device. If `ASCEND_CUSTOM_OPP_PATH` is set, include
the matching FlashInfer vendor path before the first native Torch operation
so CANN can discover its tiling information. A missing backend skips the
single-card test.

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_kda_prefill_checkpoint.py
TORCH_DEVICE_BACKEND_AUTOLOAD=0 pytest -sv tests/ut/models/test_glm5next_kda_contracts.py \
    tests/ut/models/test_glm5next_kda_state_dtype.py tests/ut/models/test_glm5next_pcp_metadata.py
```

## Example

For lengths `[65, 17, 33]` and offsets `[64, 0, 32]`, FlashInfer receives
starts `[0, 65, 82, 115]`. It processes all 115 tokens in one call. With
`width=3`, the convolution snapshots use raw rows `[61:64]` and `[111:114]`.
The second sequence writes only its final recurrent state.

```python
from vllm.model_executor.layers.mamba.checkpoint import MambaPrefillCheckpointExporter

from vllm_ascend.ops.triton.kda.kda_prefill_checkpoint import build_plan, chunk_kda_with_checkpoint

exporter = MambaPrefillCheckpointExporter(state_len=3)
# The builder prepares the plan once for all layers.
plan = build_plan(checkpoint, chunk)
if plan is not None:
    exporter.export(
        plan.conv_checkpoint, raw_qkv=raw_qkv, conv_state=conv_state.transpose(-1, -2), cu_seqlens=starts
    )
    # The layer now applies its usual causal convolution to produce q, k and v.
    output = chunk_kda_with_checkpoint(
        q, k, v, raw_gate, raw_beta, state, state_indices, has_initial_state,
        chunk, a_log, dt_bias, lower_bound, checkpoint_plan=plan,
    )
```
