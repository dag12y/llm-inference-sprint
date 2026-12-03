# Make It 5× Faster

**Dagm Yibabe · LLM Inference Sprint 2026**

MiniInfer v0.2.0 served **989.0 output tokens/s** on two Tesla T4s at concurrency 32, with **1.074 s p99 time to first token (TTFT)** and **27/50 correct** on the development set. The two fresh-server confirmations measured 976.5 and 1,017.4 tok/s. The engine release separately records a historical peak of **1,122.1 tok/s**. [Submission notebook](final-notebook.ipynb) · [Latest Kaggle notebook](https://www.kaggle.com/code/dagmyibabe/llm-inference-sprint-2026-starter) · [MiniInfer engine and v0.2.0 configuration](https://github.com/dag12y/miniinfer/tree/release/pypi-0.2.0)

**Leaderboard evidence.** Kaggle confirmed a public score of **30.19000** on December 2, 2026 for submission ID `59268188`. That 200-row submission measured 905.7 tok/s, 1.096 s p99 TTFT, zero timed errors and 27/50 dev accuracy. For the latest notebook, 989.0 ÷ 30 gives an **estimated score of 32.97**. Leaderboard confirmation depends on the hidden-test accuracy check. [Historical Kaggle run](https://www.kaggle.com/code/dagmyibabe/llm-inference-sprint-final)

## Problem

Serve Qwen2.5-1.5B-Instruct under a burst of 32 simultaneous requests. The benchmark sends 300 chats that share a 1,436-token system prompt. The sprint scores output tokens/s divided by a fixed 30 tok/s reference, subject to a 1.5 s p99 TTFT ceiling and a test accuracy drop of at most four percentage points from baseline. The notebook records a serial Hugging Face baseline of 23.0 tok/s, 0.955 s p99 TTFT and 24/50 dev on the baseline protocol (first 40 timed requests, concurrency 1).

## Optimization ladder

The notebook records these stages across multiple sessions. The two v0.2.0 rows show the combined configuration change. Individual gains for fusion and scheduling were not measured in this comparison.

| Configuration | Output tok/s | p99 TTFT (s) | What changed |
|---|---:|---:|---|
| Default vLLM on one T4 | 364.2 | 2.244 | Continuous batching raised throughput but exceeded the latency ceiling |
| Tuned vLLM on two T4s | 742.8 | 1.335 | AWQ weights, independent replicas and least-inflight routing |
| MiniInfer FP16 on two T4s | 654.5 | 1.170 | Per-replica prefix caching, direct KV views, fused RMSNorm and packed QKV/MLP projections |
| MiniInfer with compacted KV slots | 693.5 | 0.954 | Kept live requests together so decode could read contiguous KV slices |
| MiniInfer with prewarmed CUDA graphs | 721.3 | 1.062 | Replayed common batch shapes to reduce CPU launch overhead |
| MiniInfer hybrid INT4, earlier leaderboard submission | 905.7 | 1.096 | Used Marlin INT4 for small decode MLP projections and dense FP16 elsewhere |
| v0.2.0 before enabling both switches | 919.8 | 1.146 | Earlier notebook submission run with hybrid INT4 and CUDA graphs |
| **v0.2.0 with fused RoPE/KV writes and overlapped decode scheduling** | **989.0** | **1.074** | Applied rotary position encoding during the KV-cache write. Launched decode step N+1 while the CPU processed step N. |

Prefix reuse mattered because nearly the whole system prompt repeated. Disabling the prefix cache in the vLLM tensor-parallel comparison reduced throughput from 607.7 to 180.8 tok/s. In MiniInfer, small-batch INT4 projections paid off once CUDA graphs reduced host launch overhead. Fusing RoPE with the cache write then reduced intermediate memory traffic, while one-step decode overlap reduced GPU idle time.

## Concurrency sweep

All six points use the final v0.2.0 settings. The concurrency-32 point comes from the official notebook run. TPOT is time per output token.

| Concurrent requests | Output tok/s | p99 TTFT (s) | p50 TPOT (ms) | p99 TPOT (ms) |
|---:|---:|---:|---:|---:|
| 1 | 77.9 | 0.131 | 12.0 | 15.78 |
| 4 | 292.8 | 0.162 | 12.4 | 16.80 |
| 8 | 484.1 | 0.460 | 14.1 | 18.82 |
| 16 | 736.2 | 0.539 | 17.0 | 23.14 |
| **32** | **989.0** | **1.074** | **23.7** | **38.79** |
| 64 | 1,001.4 | 2.321 | 45.4 | 117.11 |

**Concurrency 32 is the operating knee.** Doubling from 16 to 32 added 252.8 tok/s while staying inside the 1.5 s p99 TTFT limit. Doubling again to 64 gained just 12.4 tok/s (1.25%) while p99 TTFT rose 116% to 2.321 s. Of the measured settings, 32 delivered the highest throughput within the latency limit.

## Reproduce on Kaggle

1. Open the latest notebook, attach the competition starter data, enable Internet and select **GPU T4 ×2**. [Kaggle notebook](https://www.kaggle.com/code/dagmyibabe/llm-inference-sprint-2026-starter)
2. Choose **Run All**. Setup installs `miniinfer-engine[bench]==0.2.0` and downloads the pinned Qwen checkpoints. The final server enables `MINIINFER_FUSED_ROPE_KV=1` and `MINIINFER_OVERLAP=1` on two independent replicas.
3. The notebook checks the original benchmark harness by SHA-256, runs the baseline and AWQ correctness check, then measures two confirmations and a separate fresh-server submission run. It writes 200 predictions in test ID order to `/kaggle/working/submission.csv`. The results table and concurrency plot are saved as `results.csv` and `throughput_latency.png`.

The exported notebook records the measurements in Markdown tables. Its code cells contain no saved outputs.
