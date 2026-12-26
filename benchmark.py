import gc, time, torch
import pandas as pd
import matplotlib.pyplot as plt
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

MODELS = ["Qwen/Qwen2.5-1.5B-Instruct", "Qwen/Qwen2.5-3B-Instruct"]
DRAFT_WINDOWS = [None, 3, 5, 8]
N_SAMPLES = 25
MAX_NEW_TOKENS = 96

squad = load_dataset("rajpurkar/squad", split=f"validation[:{N_SAMPLES}]")
gsm8k = load_dataset("openai/gsm8k", "main", split=f"test[:{N_SAMPLES}]")

workloads = {
    "SQuAD_Extractive": [
        f"Context: {r['context']}\n\nQuestion: {r['question']}\nAnswer by quoting the exact phrase from the context:"
        for r in squad
    ],
    "GSM8K_Reasoning": [
        f"Solve step-by-step concisely:\n{r['question']}"
        for r in gsm8k
    ],
}

records = []
for model_id in MODELS:
    short_name = model_id.split("/")[-1]
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, dtype=torch.float16, device_map="cuda"
    ).eval()

    warm = tok("Warmup", return_tensors="pt").to("cuda")
    with torch.no_grad():
        _ = model.generate(**warm, max_new_tokens=8, do_sample=False)
    torch.cuda.synchronize()

    for task_name, prompts in workloads.items():
        for idx, raw_prompt in enumerate(prompts):
            chat = tok.apply_chat_template(
                [{"role": "user", "content": raw_prompt}],
                tokenize=False, add_generation_prompt=True
            )
            inputs = tok(chat, return_tensors="pt").to("cuda")
            in_len = inputs["input_ids"].shape[1]
            base_ids, base_tps = None, None

            for k in DRAFT_WINDOWS:
                kw = {"max_new_tokens": MAX_NEW_TOKENS, "do_sample": False}
                if k is not None:
                    kw.update({"prompt_lookup_num_tokens": k, "max_matching_ngram_size": 2})

                torch.cuda.synchronize()
                t0 = time.perf_counter()
                with torch.no_grad():
                    out = model.generate(**inputs, **kw)
                torch.cuda.synchronize()
                dt = time.perf_counter() - t0

                gen_ids = out[0, in_len:].tolist()
                tps = len(gen_ids) / dt
                if k is None:
                    base_ids, base_tps, lossless = gen_ids, tps, True
                else:
                    lossless = (gen_ids == base_ids)

                records.append({
                    "model": short_name,
                    "workload": task_name,
                    "sample_id": idx,
                    "draft_k": 0 if k is None else k,
                    "tokens_gen": len(gen_ids),
                    "latency_s": round(dt, 4),
                    "tok_per_sec": round(tps, 2),
                    "speedup_x": round(tps / base_tps, 3),
                    "lossless": lossless,
                })

    del model, tok
    gc.collect()
    torch.cuda.empty_cache()

df = pd.DataFrame(records)
df.to_csv("results.csv", index=False)

stats = df.groupby(["model", "workload", "draft_k"]).agg(
    speedup_mean=("speedup_x", "mean"),
    speedup_std=("speedup_x", "std"),
    tps_mean=("tok_per_sec", "mean"),
    tps_std=("tok_per_sec", "std"),
).reset_index()

# Plot 1: Speedup vs. Draft Window (k) with +-1 SD Error Bars
fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
colors = {"SQuAD_Extractive": "#1f77b4", "GSM8K_Reasoning": "#d95f02"}
for ax, m in zip(axes, MODELS):
    sub = stats[stats["model"] == m.split("/")[-1]]
    for w in ["SQuAD_Extractive", "GSM8K_Reasoning"]:
        wsub = sub[sub["workload"] == w].sort_values("draft_k")
        ax.errorbar(
            wsub["draft_k"], wsub["speedup_mean"], yerr=wsub["speedup_std"],
            marker="o", linewidth=2, capsize=4, color=colors[w], label=w
        )
    ax.axhline(1.0, color="gray", linestyle="--", linewidth=1, label="Baseline (1.0x)")
    ax.set_title(m.split("/")[-1], fontweight="bold")
    ax.set_xlabel("Draft Window Size k (0 = Autoregressive Baseline)")
    ax.set_xticks([0, 3, 5, 8])
    ax.grid(alpha=0.3)

axes[0].set_ylabel("Decode Speedup (x vs. Baseline)")
axes[1].legend(loc="upper left")
plt.suptitle("Draft-Free Prompt Lookup Speculative Decoding Across Workloads (NVIDIA T4 FP16, n=25)", y=1.02)
plt.tight_layout()
plt.savefig("speedup_curve_errorbars.png", dpi=300, bbox_inches="tight")

# Plot 2: Throughput (Tokens/sec) Baseline vs. k=8
fig, ax = plt.subplots(figsize=(8.5, 4.4))
labels = ["1.5B\nSQuAD", "1.5B\nGSM8K", "3B\nSQuAD", "3B\nGSM8K"]
pairs = [
    ("Qwen2.5-1.5B-Instruct", "SQuAD_Extractive"),
    ("Qwen2.5-1.5B-Instruct", "GSM8K_Reasoning"),
    ("Qwen2.5-3B-Instruct", "SQuAD_Extractive"),
    ("Qwen2.5-3B-Instruct", "GSM8K_Reasoning"),
]
x = range(len(pairs))
b_means = [stats[(stats.model==m)&(stats.workload==w)&(stats.draft_k==0)]["tps_mean"].values[0] for m,w in pairs]
b_stds  = [stats[(stats.model==m)&(stats.workload==w)&(stats.draft_k==0)]["tps_std"].values[0] for m,w in pairs]
k_means = [stats[(stats.model==m)&(stats.workload==w)&(stats.draft_k==8)]["tps_mean"].values[0] for m,w in pairs]
k_stds  = [stats[(stats.model==m)&(stats.workload==w)&(stats.draft_k==8)]["tps_std"].values[0] for m,w in pairs]

w_bar = 0.36
ax.bar([i - w_bar/2 for i in x], b_means, yerr=b_stds, width=w_bar, capsize=4, label="Baseline (k=0)", color="#7f8c8d")
ax.bar([i + w_bar/2 for i in x], k_means, yerr=k_stds, width=w_bar, capsize=4, label="Prompt Lookup (k=8)", color="#2b8cbe")
ax.set_xticks(list(x))
ax.set_xticklabels(labels)
ax.set_ylabel("Decode Throughput (Tokens / sec)")
ax.set_title("Autoregressive Baseline vs. Prompt-Lookup Decoding (k=8) on T4 GPU")
ax.legend()
ax.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig("throughput_comparison.png", dpi=300)
