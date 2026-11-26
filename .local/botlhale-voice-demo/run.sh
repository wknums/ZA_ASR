#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [[ -x "$script_dir/.venv/Scripts/python.exe" ]]; then
    python="$script_dir/.venv/Scripts/python.exe"
elif [[ -x "$script_dir/.venv/bin/python" ]]; then
    python="$script_dir/.venv/bin/python"
else
    echo "Python not found in the demo's .venv; see the local README for setup." >&2
    exit 1
fi

exec "$python" -m streamlit run "$script_dir/app.py" \
    --server.address 127.0.0.1 --server.port 8501 --browser.gatherUsageStats false
