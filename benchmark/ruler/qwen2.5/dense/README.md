# Qwen2.5 RULER Dense

`model_wrappers.py` explicitly passes static YaRN (factor 4, original context
32768) into model construction and checks the loaded rotary state. `legacy/`
preserves the earlier wrapper; its launcher changes only local paths and the
output directory. The normal `run.sh` uses the corrected wrapper.

## Environment and commands

Use the repository environment with Transformers 4.45.0, PyTorch 2.11.0+cu130,
FlashAttention 2.8.3 and Qwen2.5-7B-Instruct. From the repository root:

```bash
export QWEN25_MODEL_PATH=/path/to/Qwen2.5-7B-Instruct
export PYTHON_BIN=/path/to/environment/bin/python
export RULER_GPUS=1
source environment/release_env.sh

# Original pipeline loader (legacy results are stored separately).
bash benchmark/ruler/qwen2.5/dense/legacy/run.sh Qwen2.5-7B-Instruct synthetic

# Compare actual loaded configurations using the same weights.
"$PYTHON_BIN" benchmark/ruler/qwen2.5/dense/verify_loading.py

# Standard corrected benchmark entrypoint.
bash benchmark/ruler/qwen2.5/dense/run.sh Qwen2.5-7B-Instruct synthetic
```

The reported correction used the resumable `rerun.py` on unchanged historical
prompts. Its model-loading, generation and scoring logic is preserved; paths
are configurable, and `prepare` freezes existing test inputs. Inputs are not
bundled. Prepare the original RULER inputs as described in `docs/BENCHMARKS.md`,
or supply the frozen historical inputs in the same layout:

```bash
"$PYTHON_BIN" benchmark/ruler/qwen2.5/dense/rerun.py prepare --input-dir /path/to/ruler/qwen2.5
RULER_GPUS=4 bash benchmark/ruler/qwen2.5/dense/run_rerun.sh
# The same command resumes unfinished work; a later run used RULER_GPUS=3.
```

`QWEN_DENSE_RUN_DIR` selects the rerun work/output directory. Inputs use
`<length>/<task>/test.jsonl`; preparation records input hashes, and the runner
checks them before inference. Six lengths, all 13 tasks and 500 samples/task
are used with greedy decoding and the original task-specific output budgets.
The original frozen prompts were restored from archived predictions; freshly
generated inputs need not have identical file hashes.

## Recorded outputs

- `evidence/loading_check.json`: actual-weight comparison of legacy and explicit
  configuration loading; no benchmark accuracy is inferred from this check.
- `evidence/scores.json`: corrected scores for all 78 length/task combinations,
  39000 samples, task means, eight-group means and recorded runtime settings.

The published scripts replace machine-specific paths. No new GPU run was
performed after this path adaptation; the evidence comes from the completed
A800 runs. The shared RULER scorer and task definitions are byte-identical to
those used in that rerun. Per-sample predictions and large datasets are not bundled.
