#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

export UV_CACHE_DIR="$PWD/.cache/uv"
export UV_HTTP_TIMEOUT="${UV_HTTP_TIMEOUT:-180}"
if [[ ! -x .tools/uv || ! -x .venv/bin/python ]]; then
    echo 'Run bash 07_extension/install.sh first.' >&2
    exit 1
fi
if [[ ! -x .tools/octo-venv/bin/python ]]; then
    .tools/uv venv --python .venv/bin/python .tools/octo-venv
fi
.tools/uv pip install --python .tools/octo-venv/bin/python -r 02_manipulation_vla/requirements-octo.txt
.tools/uv pip check --python .tools/octo-venv/bin/python
.venv/bin/python 02_manipulation_vla/prepare_octo.py
