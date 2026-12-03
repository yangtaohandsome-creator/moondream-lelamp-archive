#!/usr/bin/env bash
set -euo pipefail
task_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec "$task_dir/.venv/bin/python" -u "$task_dir/camera_app.py" "$@"
