#!/usr/bin/env bash

# Shared process-start settings for every project job wrapper.  Keep this file
# limited to values that affect the project's own seed namespace; backend and
# allocator selection remain at their normal framework defaults.
export REPRODUCIBILITY_SEED="${REPRODUCIBILITY_SEED:-20260819}"
