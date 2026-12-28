#!/usr/bin/env bash
# Thin cross-platform wrapper around scripts/download_data.py (pinned commits + SHA-256 checks)
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
python3 "${ROOT_DIR}/scripts/download_data.py" "$@"
