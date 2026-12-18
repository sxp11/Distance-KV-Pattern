# Distance-KV

Official implementation of [Distance-KV: Exploiting Relative Distance for Efficient Long-Context Inference](https://openreview.net/forum?id=xLsnnr3UkJ) (ICLR 2027).

Distance-KV learns which relative distances to retain for each attention head. It reuses the learned pattern across inputs without online importance scoring.

This release includes training and inference code, learned patterns, baseline implementations, benchmarks, and efficiency measurements. The Python package now lives in `distance_kv_pattern/`. For the previous layout, examples, and training configurations, see the [initial public release](https://github.com/sxp11/Distance-KV-Pattern/tree/c320ab99c541b71268e39288c3ea99a8b5b64c60).

## Contents

| Directory | Contents |
|---|---|
| `distance_kv_pattern/` | Training, inference, model backends, patterns and structural ablations |
| `benchmark/` | LongBench v1, multi-needle NIAH v2, RULER and SCBench |
| `duo_attention/`, `streaming_llm/`, `moa/`, `kvzip_context_independent/`, `kvzip_context_dependent/` | Baseline implementations and adapters |
| `configs/moa/` | Llama2 plan3, Llama3.1 plan2 and Qwen2.5 plan3 |
| `data/niah/` | NIAH v2 input generation and validation |
| `efficiency/` | Decode, single-request and shared-context multi-query measurements |
| `environment/` | Dependency versions and data-source records |
| `training_records/` | Training logs and completion summaries |
| `tools/` | Configuration, data preparation and launch tools |

Model weights and benchmark datasets are downloaded separately. Third-party licenses accompany their source files.

Qwen2.5 RULER Dense: corrected loader, legacy entrypoint, actual configuration checks and six-length rerun scores are in [the Dense evaluation directory](benchmark/ruler/qwen2.5/dense/README.md).

## Environment

Use Linux with a CUDA GPU and compiler. Dependency records are in `environment/HISTORICAL_VERSIONS.json` and `environment/SUPPLEMENTAL_VERSIONS.json`.

| Component | Version |
|---|---|
| Python | 3.12.13 |
| PyTorch / CUDA runtime | 2.11.0+cu130 / 13.0 |
| FlashAttention | 2.8.3 |
| Transformers: Dense, Distance-KV, DuoAttention, StreamingLLM, MoA | 4.45.0 |
| Transformers: KVzip-CI/CD | 4.51.3 |

Use separate environments for the method-specific Transformers/FlashInfer dependencies. Install Distance-KV after PyTorch and FlashAttention:

```bash
python -m pip install --no-deps -e ./distance_kv_pattern
```

The supplemental DuoAttention environment uses `flashinfer-python==0.3.1` and the included tensor-parallel source. MoA uses the included custom FlashInfer branch with `moa_prefill` and `moa_decode`:

```bash
(cd moa/MoA_Kernel/python && python -m pip install --no-build-isolation --no-deps .)
```

KVzip-CI/CD use `environment/configs/kvzip_cuda13_overlay.in` and their CUDA extension:

```bash
(cd kvzip_context_independent/upstream/KVzip/csrc && python build.py build_ext --build-lib ..)
(cd kvzip_context_dependent/upstream/KVzip/csrc && python build.py build_ext --build-lib ..)
```

KVzip targets SM80/SM90. MoA's architecture parser needs adaptation for three-digit architecture IDs. Benchmark dependencies include `datasets`, `evaluate`, `rouge`, `jieba`, `fuzzywuzzy`, `PyYAML`, `tenacity`, `requests` and `nltk`. SCBench scoring also uses `minference`, `tempdir==0.7.1`, `tree-sitter==0.21.3` and `tree-sitter-languages==1.10.2`.

## Model paths

```bash
export LLAMA2_MODEL_PATH=/models/Llama-2-7B-32K-Instruct
export LLAMA31_MODEL_PATH=/models/Meta-Llama-3.1-8B-Instruct
export QWEN25_MODEL_PATH=/models/Qwen2.5-7B-Instruct
export LLAMA31_MOA_MODEL_PATH=/models/Meta-Llama-3.1-8B-Instruct-MoA-MHA
export QWEN25_MOA_MODEL_PATH=/models/Qwen2.5-7B-Instruct-MoA-MHA
python tools/configure.py
```

The configuration tool resolves `project/...` and `models/...` into `.runtime_configs/` and updates LongBench's model-path map.

MoA uses FP16 MHA-converted weights for the two GQA models. Other methods use native checkpoints. Convert the same base weights with:

```bash
python moa/scripts/helper/gqa_to_mha.py --model_path "$LLAMA31_MODEL_PATH" --output_path "$LLAMA31_MOA_MODEL_PATH"
python moa/scripts/helper/qwen2_gqa_to_mha.py --model_path "$QWEN25_MODEL_PATH" --output_path "$QWEN25_MOA_MODEL_PATH"
```

Llama2 uses MHA. Qwen2.5 128K evaluation uses static YaRN, factor 4 and original context length 32768.

## Patterns and baseline assets

| Experiment | Asset |
|---|---|
| Llama2 main | `distance_kv_pattern/models/llama2_7b_32k/patterns/budget20_step0060.pt` |
| Llama3.1 main | `distance_kv_pattern/models/llama31_8b_128k/patterns/budget20_original_data_step0132.pt` |
| Qwen2.5 main | `distance_kv_pattern/models/qwen25_7b_128k/patterns/budget20_step0080.pt` |
| Llama3.1 ablation reference | `distance_kv_pattern/models/llama31_8b_128k/patterns/budget20_step0044.pt` |
| Structural controls | `distance_kv_pattern/ablation/artifacts/` |
| MoA | `configs/moa/` |
| DuoAttention Llama2/Llama3.1 | `duo_attention/upstream/duo-attention/attn_patterns/` |
| DuoAttention Qwen2.5 | `duo_attention/patterns/qwen25_7b_128k/native_sparsity_0.5_deploy64/` |
| KVzip-CI | `kvzip_context_independent/upstream/KVzip/utils/head_score/` |
| KVzip-CD | Context reconstruction at runtime |

KVzip-CI combines matching head scores by elementwise maximum and uses `ratio=0.6, level=head` as the target retained fraction. Physical-KV accounting is described in [the efficiency instructions](efficiency/README.md).

The Qwen DuoAttention pattern was trained with the included Qwen adapter and reconstructed BookSum input, using sink128/recent256 for search and sink64/recent256 for deployment.

Figure 6 can be generated on CPU from the supplied main patterns (requires PyTorch, NumPy and Matplotlib):

```bash
python tools/figures/plot_pattern_analysis_v10.py --output-dir results/local/figure6
```

Panel (b) counts query heads retaining at least one but fewer than all learnable distance bins, divided by all query heads across layers.


## Running

- [Training and pattern export](docs/TRAINING.md)
- [Benchmark prediction, scoring and data preparation](docs/BENCHMARKS.md)
- [Efficiency measurements and physical-KV calculation](efficiency/README.md)

The original decode runners are `efficiency/<model>/<method>/run.py`. Single-request timing uses `run_e2e.py`; multi-query timing uses `efficiency/multi_request/run.py`. A short check of an original runner is:

```bash
python tools/smoke_efficiency.py --model llama3.1 --method distance_kv_pattern --model-path "$LLAMA31_MODEL_PATH" --output-dir results/smoke/llama31-distance
```

## License

The original Distance-KV code is released under the [Apache License 2.0](LICENSE). Third-party components retain their respective licenses. See [NOTICE](NOTICE) for attribution of the packed KV update kernel.
