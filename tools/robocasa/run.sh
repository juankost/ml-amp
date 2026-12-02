#!/usr/bin/env bash
# Run a RoboCasa365 check script in the RoboCasa365 venv with AMP's src importable.
#   ROBOCASA_PY=<venv python> AMP_ROBOCASA_EMBODIED_AI=<Embodied-AI checkout> \
#   AMP_ROBOCASA_CHECK_OUT=<out dir> MUJOCO_EGL_DEVICE_ID=<n> tools/robocasa/run.sh check_smoke.py [args]
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC="$(cd "${HERE}/../../src" && pwd)"
: "${ROBOCASA_PY:?set ROBOCASA_PY to the RoboCasa365 venv python}"
: "${AMP_ROBOCASA_EMBODIED_AI:?set AMP_ROBOCASA_EMBODIED_AI to the Embodied-AI checkout}"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1
export PYTHONPATH="${SRC}:${HERE}${PYTHONPATH:+:${PYTHONPATH}}"
script="$1"; shift
exec "${ROBOCASA_PY}" "${HERE}/${script}" "$@"
