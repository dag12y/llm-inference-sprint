# Make It 5× Faster

**Dagm Yibabe · LLM Inference Sprint 2026 · Kaggle public score 30.19000**

The submitted run served 905.7 output tokens/s on two Tesla T4s, with 1.096 s p99 time to first token (TTFT), zero timed errors and 27/50 correct on the development set. Kaggle scored the 200-row submission on December 2, 2026 (submission ID 59268188). [Final notebook](final-notebook.ipynb) · [Kaggle run](https://www.kaggle.com/code/dagmyibabe/llm-inference-sprint-final)

## Problem

Serve Qwen2.5-1.5B-Instruct under a burst of 32 simultaneous requests. The benchmark sends 300 chats that share a 1,436-token system prompt. The sprint scores output tokens/s divided by 30, subject to a 1.5 s p99 TTFT ceiling and a test accuracy drop of at most four percentage points from baseline. All timings use the original harness and greedy decoding.

## Approach and engineering decisions

| Configuration | Output tokens/s | p99 TTFT | What changed |
|---|---:|---:|---|
| Serial Hugging Face baseline | 30.7 | 0.43 s | Served one request at a time |
| Default vLLM on one T4 | 364.2 | 2.24 s | Continuous batching raised throughput but exceeded the latency ceiling |
| Tuned vLLM on two T4s | 742.8 | 1.34 s | AWQ weights, independent replicas and least-inflight routing |
| MiniInfer FP16 on two T4s | 654.5 | 1.17 s | One scheduler and shared-prefix cache per GPU |
| MiniInfer with compacted KV slots | 675.6 | 1.00 s | Moved live requests together so decode could read contiguous KV slices |
| MiniInfer with prewarmed CUDA graphs | 721.3 | 1.06 s | Replayed common batch shapes to reduce CPU launch overhead |
| Submitted MiniInfer hybrid INT4 | **905.7** | **1.096 s** | Used Marlin INT4 for small decode MLP projections and dense FP16 elsewhere |

## Key findings

- Prefix caching mattered because nearly the whole system prompt repeated. Turning the cache off in the vLLM comparison dropped throughput from 607 to 181 tokens/s.
- The T4s communicate over PCIe. With AWQ, two independent replicas reached 711 tokens/s versus 694 for tensor parallelism. Each replica could admit work without waiting for a cross-GPU reduction at each layer.
- Faster INT4 projections alone slowed eager serving. Capturing decode in CUDA graphs reduced host launch overhead enough for the kernel speedup to show up in the full benchmark.
- The final notebook measured 71.9, 267.4, 659.4 and 938.1 tokens/s at concurrency 1, 4, 16 and 64. Increasing concurrency from 32 to 64 gained only 3.6% throughput while p99 TTFT rose from 1.096 to 2.225 s.

The notebook introduction reports the earlier 923.4 tokens/s development run. The fresh Run All produced the submitted 905.7. A subsequent experiment recorded 935.8 tokens/s for the same hybrid configuration, with p99 TTFT of 1.014 s.

## Reproduce

Open the [synchronized Kaggle starter copy](https://www.kaggle.com/code/dagmyibabe/llm-inference-sprint-2026-starter), attach the starter data, enable Internet, select two Tesla T4 GPUs and choose **Run All**. This revision installs the published [MiniInfer 0.1.0 wheel](https://pypi.org/project/miniinfer-engine/0.1.0/), runs the starter baseline and AWQ correctness check, then measures two confirmations and a fresh official run. It writes `submission.csv`, `results.csv` and `throughput_latency.png` in the Kaggle working directory. The leaderboard score above belongs to the earlier submitted run. The notebook also includes the historical optimization ladder, the concurrency sweep, the incident drill and the 70B scaling memo.
