# KVzip-CD

Context-dependent, query-agnostic KVzip runtime for the supplemental efficiency measurements.
Based on upstream KVzip commit `5d8472975d286e3da6b52178af39d18904330c0d`, with the included model/CUDA compatibility adaptations.

The context is prefilled once, scored by context reconstruction (`load_score=False`, `do_score=True`, chunk size 2000), and pruned with `ratio=0.3, level="pair"`. Shared-context questions reuse the compressed context cache. No learned model weights or static head scores are required for CD.

Use the same environment as KVzip-CI (Transformers 4.51.3) and build its separate extension:

```bash
(cd kvzip_context_dependent/upstream/KVzip/csrc && python build.py build_ext --build-lib ..)
```

Run commands and timing definitions are in [the efficiency instructions](../efficiency/README.md).
