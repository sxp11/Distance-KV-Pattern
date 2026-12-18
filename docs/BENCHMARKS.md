# Benchmarks

Run from the repository root after setting model paths and running `python tools/configure.py`. The launcher sets import paths and starts the selected method's own implementation.

The accuracy benchmark entrypoints below cover `dense`, `distance_kv_pattern`, `duoattention`, `streamingllm`, `moa`, `kvzip` (KVzip-CI). Main Distance-KV patterns are listed in the root README. Supplemental single-request and shared-context multi-query efficiency measurements include these six methods plus KVzip-CD; see [efficiency instructions](../efficiency/README.md).

## LongBench v1

| Model directory | `--model` |
|---|---|
| `llama2` | `llama2-32k-instruct` |
| `llama3.1` | `Llama-3.1-8B-Instruct` |
| `qwen2.5` | `Qwen2.5-7B-Instruct` |

Dense uses `benchmark/LongBench/pred.py`. Other methods use `benchmark/LongBench/<model>/<method>/prequery/pred.py`. Task prompts and generation limits are in `benchmark/LongBench/config/`; `eval.py` and `metrics.py` provide scoring.

Prepare the official [LongBench](https://huggingface.co/datasets/THUDM/LongBench) `data.zip`, then extract its 21 task JSONL files:

```bash
python tools/prepare_data.py longbench --zip /downloads/data.zip --output-dir data/longbench_v1/hf_snapshot
```

Prediction and scoring example:

```bash
python tools/launch.py --cwd benchmark/LongBench benchmark/LongBench/llama3.1/distance_kv_pattern/prequery/pred.py -- --model Llama-3.1-8B-Instruct --pattern_path "$PWD/distance_kv_pattern/models/llama31_8b_128k/patterns/budget20_original_data_step0132.pt" --save_dir "$PWD/results/longbench/llama31-distance" --n_proc 1
python tools/launch.py --cwd results/longbench/llama31-distance benchmark/LongBench/eval.py -- --model Llama-3.1-8B-Instruct
```

`--n_proc` controls the number of sample workers. Select the MoA MHA checkpoint/plan or native checkpoint and fixed baseline assets as appropriate for each method.

## Multi-needle NIAH v2

The Llama3.1 accuracy benchmark covers the six methods listed above. Generate the inputs:

```bash
python tools/launch.py data/niah/generate_v2.py -- --config .runtime_configs/data/niah/config_v2.json --output-dir data/niah/frozen_v2_multi_needle
```

Dense uses `benchmark/niah/llama3.1/dense/pred.py`; other methods use `benchmark/niah/llama3.1/<method>/pred_v2.py`, which imports helpers from the same directory's `pred.py`.

```bash
python tools/launch.py benchmark/niah/llama3.1/distance_kv_pattern/pred_v2.py -- --input-file data/niah/frozen_v2_multi_needle/length_004096.jsonl --output-file results/niah/distance/length_004096.jsonl
python tools/launch.py benchmark/niah/score_v2.py -- --prediction-files results/niah/distance/length_004096.jsonl --output-file results/niah/distance/score.json
```

Repeat for the seven configured lengths. Each prompt has five key/value pairs, the recorded `query_start_token` and a 64-token output allowance.

## SCBench

For accuracy evaluation, both Llama3.1 and Qwen2.5 have six method entrypoints. Dense uses `benchmark/scbench/<model>/dense/run_scbench.py`; other methods use `benchmark/scbench/<model>/<method>/prequery/run_scbench.py`.

Prepare the [SCBench](https://huggingface.co/datasets/microsoft/SCBench) test splits as `data/scbench/<task>.jsonl`:

```bash
python tools/prepare_data.py scbench --revision DATASET_REVISION --output-dir data/scbench
```

`DATASET_REVISION` selects the dataset snapshot. Dataset and scoring-source records are in [environment/DATA_SOURCES.json](../environment/DATA_SOURCES.json).

```bash
python tools/launch.py benchmark/scbench/llama3.1/distance_kv_pattern/prequery/run_scbench.py -- --task scbench_qa_eng --pattern_path distance_kv_pattern/models/llama31_8b_128k/patterns/budget20_original_data_step0132.pt --model_name_or_path "$LLAMA31_MODEL_PATH" --data_dir data/scbench --output_dir results/scbench/llama31-distance/scbench_qa_eng --max_seq_length 131072 --max_turns 5 --trust_remote_code
```

Repeat for: `scbench_repoqa`, `scbench_repoqa_and_kv`, `scbench_summary_with_needles`, `scbench_summary`, `scbench_prefix_suffix`, `scbench_kv`, `scbench_qa_chn`, `scbench_qa_eng`, `scbench_choice_eng`, `scbench_many_shot`, `scbench_mf`, `scbench_vt`. Runners handle shared-context/multi-turn cache reuse and invoke the scorer after prediction.

To recompute KVzip-CI head scores with its upstream data loader, place `<task>.parquet` files from [preprocessed SCBench](https://huggingface.co/datasets/Jang-Hyun/SCBench-preprocessed/tree/a079be919d3131822c202180ffd4dc322968de45) under `data/kvzip_scbench/`, or set `KVZIP_SCBENCH_DATA_ROOT` to their directory.

## RULER

For accuracy evaluation, both Llama3.1 and Qwen2.5 have six method entrypoints. Dense uses `benchmark/ruler/<model>/dense/run.sh`; other methods use `benchmark/ruler/<model>/<method>/prequery/run.sh`. Shared generation, prediction and scoring code is in `benchmark/ruler/scripts/`, based on NVIDIA RULER commit `c3f5e3b4f87f97e048793bb510a3a6b19a46bf3a`.

Use Bash 5.1+ and the appropriate method environment. Model IDs are `llama3.1-8b-chat` and `qwen2.5-7b-chat`.

```bash
bash benchmark/ruler/llama3.1/dense/run.sh llama3.1-8b-chat synthetic
bash benchmark/ruler/llama3.1/distance_kv_pattern/prequery/run.sh llama3.1-8b-chat synthetic "$PWD/distance_kv_pattern/models/llama31_8b_128k/patterns/budget20_original_data_step0132.pt" 20 original_step_0132
bash benchmark/ruler/qwen2.5/distance_kv_pattern/prequery/run.sh qwen2.5-7b-chat synthetic "$PWD/distance_kv_pattern/models/qwen25_7b_128k/patterns/budget20_step0080.pt" 20 step_0080
bash benchmark/ruler/llama3.1/moa/prequery/run.sh llama3.1-8b-chat synthetic
```

DuoAttention, StreamingLLM and KVzip-CI take the same model-ID and `synthetic` arguments in their respective scripts. The default is eight independent task workers; `RULER_GPUS` and `PYTHON_BIN` select the worker count and interpreter.

Six lengths are 4096, 8192, 16384, 32768, 65536 and 131072; the task settings use seed42 and 500 samples per task. Some Llama scripts read existing inputs under `data/ruler/llama3.1/<length>/`; Qwen scripts include data preparation. Use `scripts/data/prepare.py` with the corresponding `meta-llama3`/`qwen-chat` template and the included task definitions. QA/haystack resource files and frozen inputs must be prepared separately.

For structural ablations, pass the Llama3.1 reference or structural-control pattern to the Distance-KV `run.sh` with budget ID `20` and a distinct pattern ID.
