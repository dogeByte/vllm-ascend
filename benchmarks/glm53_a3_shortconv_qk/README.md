# GLM-5.3-Flash ShortConv and Q/K L2Norm on A3

This standalone microbenchmark compares the released GLM-5.3-Flash prefill
preprocessing with a TileLang fused Vector kernel. The measured boundary starts
at the merged BF16 projection buffer and ends at the three contiguous BF16
tensors consumed by Chunk KDA. It includes the causal-convolution cache update.

On vLLM Ascend v0.32.0rc1, the baseline calls the released causal convolution,
makes Q, K, and V contiguous, and normalizes Q and K per head. The fused kernel
reads the strided QKV view directly, applies the four-tap convolution and SiLU,
rounds to BF16 at the convolution boundary, and performs Q/K normalization in
the same launch. It writes the three final layouts and the three raw history
rows. [Released ShortConv](https://github.com/vllm-project/vllm-ascend/blob/v0.32.0rc1/vllm_ascend/models/glm5next/ops/causal_conv1d.py)
and [released KDA wrapper](https://github.com/vllm-project/vllm-ascend/blob/v0.32.0rc1/vllm_ascend/ops/kda.py)
define this boundary. [Upstream PR #22048](https://github.com/vllm-project/vllm-ascend/pull/22048)
moved Q/K normalization into Chunk KDA on main.

## Reproduce

Run in `quay.io/ascend/vllm-ascend:v0.32.0rc1-a3-openeuler` with one A3 die
visible to Torch and TileLang Ascend 0.1.4 available in the same Python
environment. The measured stack used CANN 9.2.1, Torch NPU 2.10.0.post7, and
FLA NPU A3 26.9.1.
[TileLang Ascend revision](https://github.com/tile-ai/tilelang-ascend/tree/9b5ac505c801ce038e31cc8ab6f1f83e14df1497)

The test uses the local tensor dimensions from the
[official A3 Prefill TP1/PCP16 configuration](https://docs.vllm.ai/projects/ascend/en/latest/tutorials/models/GLM5.3-Flash.html#glm53-flash-5-3-a3).
A synthetic batch of one request uses four 128-element heads and BF16 projection
and filter tensors. The request is split at the 16384-token batching limit. Its
12-token continuation reads the short-convolution history of the first chunk.
The harness runs the two stages on one die and uses a 64-row tile limit.

```bash
cd benchmarks/glm53_a3_shortconv_qk
python benchmark.py --seed 1024 --warmups 10 --iterations 80 \
  --output seed-1024.json --profile-dir profile
python benchmark.py --seed 5179 --warmups 10 --iterations 80 \
  --output seed-5179.json
```

## Results

Paired NPU events bracket the calls on a single stream. The harness alternates
the execution order and resets the cache outside the timing interval. The
table pools 80 pairs from each of two independent processes.

| Prefill segment | Native P50/P90 (µs) | Fused P50/P90 (µs) | P50 reduction |
| --- | ---: | ---: | ---: |
| 16384 tokens, fresh cache | 480.49 / 531.74 | 417.88 / 434.34 | 13.0% |
| 12 tokens, cached history | 462.95 / 494.54 | 207.62 / 225.98 | 55.2% |
| 16384 + 12 tokens, chained | 881.67 / 952.82 | 421.87 / 446.88 | 52.2% |

Across the two processes, the standalone 16384-token event P50 reductions were
12.8% and 4.8%. The chained event P50 reductions were 51.9% and 49.9%.

The device profiler captured 12 active samples for each size and path. Its P50
below uses the sum of the device execution durations within each invocation.

| Prefill segment | Native launches | Fused launches | Native P50 (µs) | Fused P50 (µs) | P50 reduction |
| --- | ---: | ---: | ---: | ---: | ---: |
| 16384 tokens, fresh cache | 7 | 1 | 343.36 | 273.65 | 20.3% |
| 12 tokens, cached history | 7 | 1 | 20.67 | 3.47 | 83.2% |

Across both seeds and segments, the maximum relative L2 errors were 0.234%
for Q and 0.239% for K. V and the complete convolution cache were bitwise
equal, including the reserved cache slot and the extra MTP cache rows.
