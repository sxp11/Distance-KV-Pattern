# Training and pattern export

Run from the repository root after setting model paths and running `python tools/configure.py`. The model directories under `distance_kv_pattern/models/` are `llama2_7b_32k`, `llama31_8b_128k` and `qwen25_7b_128k`.

## 1. Generate training manifests

Example for Llama3.1:

```bash
python tools/launch.py distance_kv_pattern/src/distance_kv_pattern/training/data_pipeline/scripts/generate_manifests.py -- --config .runtime_configs/distance_kv_pattern/models/llama31_8b_128k/configs/data.json --output-dir distance_kv_pattern/models/llama31_8b_128k/data/manifests --needle-counts 4 --template-ids Q1 Q3 --value-types num word --coverage-rounds 0 1 2 3
```

The generator appends `train/` to the output directory. For Qwen2.5, use its `configs/data.json` and output directory. For Llama2, use `distance_kv_pattern/models/llama2_7b_32k/initialization/generate_manifests.py` with its resolved data config and output directory; this entry uses the included Llama2 tokenizer and validation adapters.

## 2. Collect retrieval initialization

```bash
python tools/initialization_command.py --model llama31_8b_128k --run
```

Without `--run`, the tool prints the command. It selects the manifests and parameters from the resolved `configs/initialization.json` and calls the model-specific `initialization/collect.py`. The collector generates `retrieval_scores.pt` at the location referenced by the training config; initialization outputs are not bundled.

## 3. Train in configuration order

The configurations are continuation stages. Run each listed JSON in order using the corresponding model's `training/train.py`:

| Model | Configuration chain, omitting `.json` |
|---|---|
| Llama2 | `hc_step16` → `ste_hc_budget20` (×3) → `ste_hc_budget20_step60` |
| Llama3.1 | `hc_step16` (×2) → `ste_hc_budget20` (×3) → `ste_hc_budget20_step56` → `ste_hc_budget20_step68` → `ste_hc_budget20_original_data_step80` → `ste_hc_budget20_original_data_step92` → `ste_hc_budget20_original_data_step108` → `ste_hc_budget20_original_data_step116` → `ste_hc_budget20_original_data_step132` |
| Qwen2.5 | `hc_step16` → `ste_hc_budget20` (×3) → `ste_hc_budget20_step60` → `ste_hc_budget20_step80` |

Example for the first Llama3.1 stage:

```bash
torchrun --standalone --nproc_per_node=8 distance_kv_pattern/models/llama31_8b_128k/training/train.py .runtime_configs/distance_kv_pattern/models/llama31_8b_128k/configs/hc_step16.json
```

`×N` means repeat the same command N times before advancing: each invocation is limited by `optimizer_steps_this_run` and resumes from its own `latest.pt`. Other stages require one invocation. Advance only after the stage reports `completed`; intermediate checkpoints are produced by preceding stages.

For GQA, the DDP trainer combines query-head gates within each shared KV group before attention: relaxed gates use `1 - product(1 - gate)` and binary gates use logical OR. The group gate is broadcast to its query heads; inference also retains the group union. See [`_effective_q_head_gates`](../distance_kv_pattern/src/distance_kv_pattern/training/pattern_learning/distributed_training.py).

## 4. Export a pattern

```bash
python tools/launch.py distance_kv_pattern/models/llama31_8b_128k/training/export_pattern.py -- .runtime_configs/distance_kv_pattern/models/llama31_8b_128k/configs/ste_hc_budget20_original_data_step132.json --output results/patterns/llama31_budget20_step0132.pt
```

The exporter uses `max_optimizer_steps` from the config and accepts `--checkpoint`/`--output` overrides.

## Structural ablations

`distance_kv_pattern/ablation/` contains head-only/distance-only training and export scripts, and distance-shuffle/full-joint-shuffle generators. The shared configuration and ordered training stages are under `configs/llama31_8b_128k/`. Use the physical-retention settings in these configs.

Fixed patterns for the four controls are under `ablation/artifacts/`.

## Training records

Selected continuation-stage records are provided below. Each directory contains the complete log for that stage and its completion summary.

| Model | Log | Summary |
|---|---|---|
| Llama3.1 | [train_log.jsonl](../training_records/llama31_8b_128k/step0132/train_log.jsonl) | [completed_summary.json](../training_records/llama31_8b_128k/step0132/completed_summary.json) |
| Qwen2.5 | [train_log.jsonl](../training_records/qwen25_7b_128k/step0080/train_log.jsonl) | [completed_summary.json](../training_records/qwen25_7b_128k/step0080/completed_summary.json) |

Each train log retains all recorded rows and fields. Completion summaries contain the run settings and completion state.

`st_topk_mask_stability["0.2"].actual_keep_ratio` records logical Top-K retention. `expected_keep_ratio_before_update` records mean gate nonzero probability; `hard_keep_ratio_after_update` records the fraction above threshold 0.5. Loss values refer to synthetic retrieval training.
