#!/usr/bin/env bash
# Check 5: one RoboCasa365 episode through AMP's whole stack (gateway, robot server, the agent loop,
# the sandboxed kernel, the simulator) with no model: a scripted OpenAI-compatible server
# (fake_openai.py) answers as deepseek-v4.1-flash with one python call running a fixed program
# (e2e_program.py: TurnOnMicrowave, episode 0), then finish_episode and submit_report. Ends with
# the episode's video and viewer (episode_view.py).
#
#   tools/robocasa/check_e2e.sh <out dir>      (GPU and venv defaults as in run_one.sh)
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "${HERE}/../.." && pwd)"
OUT="$(mkdir -p "$1" && cd "$1" && pwd)"
PORT="${AMP_FAKE_PORT:-18471}"
export ROBOCASA_PY="${ROBOCASA_PY:-${HOME}/workspace/src/Embodied-AI/.venv-robocasa365-gpu/bin/python}"
export AMP_CAPX_ROBOCASA_PYTHON="${AMP_CAPX_ROBOCASA_PYTHON:-${ROBOCASA_PY}}"
export AMP_ROBOCASA_EMBODIED_AI="${AMP_ROBOCASA_EMBODIED_AI:-${HOME}/workspace/src/Embodied-AI-amp}"
export AMP_GPU_MAX_USED_GIB="${AMP_GPU_MAX_USED_GIB:-23}" AMP_ROBOCASA_VIDEO=1
export AMP_ROBOCASA_CHECK_OUT="${OUT}" MUJOCO_EGL_DEVICE_ID="${MUJOCO_EGL_DEVICE_ID:-1}"
cd "${REPO}"
"${HERE}/run.sh" e2e_program.py --out "${OUT}/prog.py"
cat > "${OUT}/models.fake.yaml" <<YAML
servers:
  fake:
    wire: openai-chat
    base_url: http://127.0.0.1:${PORT}/v1
    api_key_env: FAKE_OPENAI_KEY
models:
  deepseek-v4.1-flash:
    server: fake
    served_model: deepseek-flash
    price_per_mtok: {input: 0.15, output: 0.60, cache_read: 0.003}
YAML
rm -f "${OUT}/fake_requests.jsonl"
uv run --frozen python "${HERE}/fake_openai.py" --port "${PORT}" --program "${OUT}/prog.py" \
  --log "${OUT}/fake_requests.jsonl" > "${OUT}/fake.log" 2>&1 &
FAKE=$!
trap 'kill ${FAKE} 2>/dev/null || true' EXIT
sleep 3
run="${OUT}/run-$(date +%H%M%S)"
env -u DEEPSEEK_API_KEY AMP_MODELS_FILE="${OUT}/models.fake.yaml" uv run --frozen amp eval capgym \
  --corpus robocasa365-atomic-seen --task robocasa365_TurnOnMicrowave --episodes 1 \
  --harness amp1_basic --model deepseek-v4.1-flash --gpus "${AMP_ROBOCASA_GPU:-1}" \
  --slots-per-gpu 1 --max-retries 0 --output "${run}" 2>&1 | tee "${OUT}/eval.log"
uv run --frozen python "${HERE}/episode_view.py" "${run}"
uv run --frozen python - "${OUT}/fake_requests.jsonl" <<'PY'
import json, sys
for line in open(sys.argv[1]):
    d = json.loads(line)
    print(f"request -> {d['answer']}: {d['n_messages']} messages, body keys {d['keys']}")
    if d["answer"] == "finish_episode":
        print(d["last_tool_result"])
PY
