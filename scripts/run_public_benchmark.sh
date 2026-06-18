#!/usr/bin/env bash
set -Eeuo pipefail

CONFIG_PATH="${1:-configs/example.yaml}"

if [[ ! -f "$CONFIG_PATH" ]]; then
    echo "Missing config file: $CONFIG_PATH" >&2
    exit 2
fi

echo "Running public/demo benchmark with config: $CONFIG_PATH"
echo "Note: this portfolio repo does not include official data or gold files."
uv run dabench run-benchmark --config "$CONFIG_PATH"
