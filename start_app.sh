#!/bin/sh
# Linux or macOS: sh start_app.sh
set -e
cd "$(dirname "$0")"
PATH="$HOME/.local/bin:$PATH"
command -v uv >/dev/null 2>&1 || curl -LsSf https://astral.sh/uv/install.sh | sh
if [ ! -f .venv/ready ]; then
  uv venv --allow-existing --python 3.12 .venv
  uv pip install --python .venv/bin/python --torch-backend cpu -r requirements.txt -e .
  touch .venv/ready
fi
echo "Opening OceanEmbed (Ctrl+C stops it)"
exec .venv/bin/python -m streamlit run app/main.py --server.address localhost
