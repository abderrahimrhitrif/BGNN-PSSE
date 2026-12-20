#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

if ! command -v uv >/dev/null 2>&1; then
    echo "uv is required. Install it from https://docs.astral.sh/uv/getting-started/installation/" >&2
    exit 1
fi

uv sync --frozen

echo
echo "Environment ready. Activate it with:"
echo "    source .venv/bin/activate"
echo "or run scripts with:"
echo "    uv run python <script.py>"
echo
if ! command -v dot >/dev/null 2>&1; then
    echo "Note: Graphviz 'dot' was not found. It is only required to regenerate diagrams with makegraphs.py."
fi
