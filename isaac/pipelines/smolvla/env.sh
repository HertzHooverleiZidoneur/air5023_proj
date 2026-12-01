#!/usr/bin/env bash
D="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
P="$(cd "$D/../.." && pwd)"
export PYTHONPATH="$P/runtime/deps${PYTHONPATH:+:$PYTHONPATH}"
export HF_HOME="${HF_HOME:-$P/runtime/hf}" HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
PY="$(cd "$D/../.." && pwd)/.venv-kit/bin/python"
