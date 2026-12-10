#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
# A second launch must not repeat an uncertain physical episode.
mkdir .acceptance_owner
export PYTHONPATH=src:.
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
PY=/root/miniconda3/envs/robocasa/bin/python
$PY scripts/verify_acceptance.py . --cloud > freeze_verification.json
$PY -m unittest discover -s tests > regression.log 2>&1
export LD_LIBRARY_PATH=/root/projects/nvidia_egl_550_40_07/extracted
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export __EGL_VENDOR_LIBRARY_FILENAMES=/root/projects/nvidia_egl_550_40_07/vendor.json
export HARNESS_WORKER_PYTHON=/root/miniconda3/envs/hexa/bin/python
export SAM3_CHECKPOINT=/root/projects/sam3_checkpoints/sam3.pt
export HARNESS_MODEL_MAILBOX="$PWD/model_mailbox"
# Wait budget is explicit and versioned; a nested perception request must have
# headroom within its enclosing Python cell. No uncertain cell is replayed.
export HARNESS_MODEL_WAIT_SECONDS=600 HARNESS_POLICY_MAX_SECONDS=900
$PY scripts/record_acceptance_environment.py environment_before.json
$PY scripts/validate_localization_only.py --tasks CloseDrawer OpenMicrowave TurnOnSinkFaucet --seed 3 --rounds 18 --repeats 3 --output outputs/localization > localization.log 2>&1
$PY scripts/export_acceptance_review.py outputs/localization > export.log 2>&1
$PY scripts/verify_acceptance.py . --cloud > freeze_verification_after.json
$PY scripts/record_acceptance_environment.py environment_after.json
# No contact job is launched here. Independent review of all nine runs is required.
