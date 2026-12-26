# ngram-prompt-lookup-bench

Empirical benchmark of draft-free n-gram prompt-lookup speculative decoding (`max_matching_ngram_size=2`, `prompt_lookup_num_tokens` $k \in \{3, 5, 8\}$) across high-overlap extractive QA (`SQuAD`) and low-overlap multi-step reasoning (`GSM8K`) on `Qwen2.5-1.5B-Instruct` and `Qwen2.5-3B-Instruct` (FP16, NVIDIA T4 GPU, $n=25$ samples per workload).

## Summary Results

| Model | Workload | Baseline (tok/s) | $k=3$ Speedup | $k=5$ Speedup | $k=8$ Speedup | $k=8$ (tok/s) | Exact Match |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Qwen2.5-1.5B-Instruct | SQuAD (Extractive) | 26.60 | 2.05x | 2.74x | **3.12x** | 71.40 | 100% |
| Qwen2.5-1.5B-Instruct | GSM8K (Reasoning) | 27.96 | 1.04x | 1.09x | **1.14x** | 31.79 | 96% |
| Qwen2.5-3B-Instruct | SQuAD (Extractive) | 21.01 | 1.65x | 1.83x | **2.04x** | 42.83 | 96% |
| Qwen2.5-3B-Instruct | GSM8K (Reasoning) | 22.19 | 1.16x | **1.16x** | 1.15x | 25.50 | 92% |

![Speedup Curve](speedup_curve_errorbars.png)
![Throughput Comparison](throughput_comparison.png)

## Key Systems Findings
1. **Workload Overlap Dictates Amortization:** On extractive RAG/QA (`SQuAD`), verbatim context n-grams yield high draft acceptance, achieving **3.12x** speedup on 1.5B and **2.04x** on 3B. On novel token synthesis (`GSM8K`), speedup stalls at **~1.15x** and plateaus past $k=5$ because rejected candidate tokens consume verification FLOPs without advancing sequence length.
2. **Roofline Scaling (`1.5B` vs. `3B`):** Verifying $k=8$ tokens shifts batch-1 decoding from memory-bandwidth bound (`GEMV`) toward compute-bound (`GEMM`). On a T4 GPU (320 GB/s bandwidth, 65 TFLOPS FP16), the larger `3B` model saturates verification compute earlier than `1.5B` (`2.04x` vs. `3.12x`).
3. **FP16 Non-Associativity:** Greedy token equivalence holds across 92%–100% of samples; rare 1-sample divergences occur when batched `GEMM` verification alters floating-point reduction order on near-tie logits compared to single-token `GEMV` decoding.

## Reproduction
```bash
pip install torch transformers accelerate datasets pandas matplotlib
python benchmark.py
