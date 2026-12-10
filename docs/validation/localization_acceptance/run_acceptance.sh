#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
# Credential arrives on stdin and stays in process memory. The Python entrypoint
# owns duplicate-launch prevention, frozen phase checks, EGL setup and reports.
PY=/root/miniconda3/envs/robocasa/bin/python
exec "$PY" scripts/run_cloud_direct.py --detach --phase formal "$@"
