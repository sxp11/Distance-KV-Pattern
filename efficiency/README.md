# Efficiency measurements

Llama3.1 and Qwen2.5 measurements cover Dense, Distance-KV, StreamingLLM, DuoAttention, MoA, KVzip-CI (`kvzip`) and KVzip-CD (`kvzip_context_dependent`). Use the selected method's environment and model paths from the root README. Runners load the supplied main patterns, MoA plans and KVzip-CI scores.

## Single request

```bash
python tools/run_efficiency.py --experiment single --model llama3.1 --method dense --output-dir results/local/single/llama31/dense
python tools/run_efficiency.py --experiment single --model qwen2.5 --method distance_kv_pattern --pattern-path distance_kv_pattern/models/qwen25_7b_128k/patterns/budget20_step0080.pt --output-dir results/local/single/qwen25/distance
```

- Fixed inputs: `<model>/input_ids_seed42.pt`, used in teacher-forced forward execution.
- Decode-start lengths: 4096, 8192, 16384, 32768, 65536, 128000. Each includes a 128-token query and 16 warmup steps; the remaining tokens form the context.
- One continuous decode records 128 and 512 steps. At the longest length, the extra 384 tokens for the 512-step case repeat the saved sequence prefix.
- Three measured repetitions, summarized by median, after one complete warmup per length.
- CUDA is synchronized at stage boundaries. Total time covers context prefill, cache preparation, query, internal warmup and decode. Initialization, input transfer and file I/O are outside this interval. The 512-step checkpoint includes the earlier checkpoint-observation overhead.
- DuoAttention/MoA cache preparation is part of context-forward time. Full-pipeline peak memory includes prefill; decode peak is reset after prefill.

The original six-method `<model>/<method>/run.py` scripts provide decode-only measurements.

## Shared-context multiple queries

Prepare `scbench_many_shot.jsonl`, `scbench_repoqa.jsonl` and `scbench_qa_eng.jsonl` from [microsoft/SCBench](https://huggingface.co/datasets/microsoft/SCBench/tree/main/data) under `data/scbench/`. Sample identifiers and lengths are in `multi_request/samples.json`.

```bash
python efficiency/multi_request/prepare_samples.py --data-root data/scbench
python tools/run_efficiency.py --experiment multi --model llama3.1 --method dense --output-dir results/local/multi/llama31/dense
python tools/run_efficiency.py --experiment multi --model qwen2.5 --method kvzip_context_dependent --sample-limit 1 --output-dir results/local/multi/qwen25/kvzip_cd_26k
```

| Approximate context | Task | Samples | Maximum output tokens per question |
|---|---|---:|---:|
|26K|Many-shot|1|10|
|64K|RepoQA|1|1024|
|128K|English QA|1|40|

Each intact context is shared by all methods and both models. Selection is based on length; the first five questions use SCBench's greedy/EOS settings, golden-context prompts and method-specific cache reuse. Each sample has three measured repetitions after one complete warmup. `--sample-limit 1` selects the 26K sample.

Cumulative timing starts at entry to SCBench `test` and ends after each question's generation/cache handling. Final cleanup is recorded separately. KVzip-CD scores and compresses the shared context once, then reuses it.

`1000 * cumulative_seconds / cumulative_output_tokens` gives amortized end-to-end milliseconds per output token, including initial context processing. Results retain cumulative time and actual token counts.

## Offline physical-KV calculation

```bash
python tools/calculate_kv_retention.py --context-tokens 131072 --output-dir results/local/kv_retention
```

The NumPy utility reads fixed method assets on CPU. For batch size 1, head dimension 128 and two-byte FP16/BF16 elements, K/V bytes are `2 * 2 * 128 * sum(stored_slots_per_head)`. Retention is relative to native GQA Dense at the same context length.

|Method|Counting rule|
|---|---|
|Distance-KV|GQA-group union, retained bins, sink/recent and out-of-coverage positions|
|DuoAttention|Full KV heads keep the context; streaming heads keep sink64/recent256|
|StreamingLLM|Sink128/recent1024 window capacity|
|KVzip-CI|Static head-score maximum and strict-threshold selection|
|MoA|Converted MHA buffer capacity from the plan, with a 1024-token reserve, minimum capacity and rounding|
|KVzip-CD|30% target; exact byte counts depend on the context-score threshold|

This calculation covers context K/V. Query/generated tokens, weights and auxiliary buffers are outside its scope. The 131072-token context is a fixed reference; individual RULER context lengths vary. MoA's capacity is compared to native GQA Dense.
