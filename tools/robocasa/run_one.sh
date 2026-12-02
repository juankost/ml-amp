#!/usr/bin/env bash
# One RoboCasa365 task, one episode (episode 0 at the manifest's seed), AMP1 on amp1_basic, with an
# mp4 of the executed motion and a per-episode HTML viewer of the agent's turns.
#
#   tools/robocasa/run_one.sh TurnOnMicrowave [--effort low|high|max (default low)] [--model KEY]
#       [--models-file PATH] [--out DIR] [--success-notes] [any further `amp eval capgym` flags]
#
# --success-notes appends the task's success criterion (robocasa_success_notes.py, a paraphrase of
# its _check_success) to the instruction; the episode record carries the note.
#
# The API key comes from the repo's gitignored .env (DEEPSEEK_API_KEY), sourced here. Defaults
# (override by exporting them): AMP_ROBOCASA_GPU=1, AMP_GPU_MAX_USED_GIB=23 (GPU 1 is shared),
# AMP_CAPX_ROBOCASA_PYTHON (the RoboCasa365 venv), AMP_ROBOCASA_EMBODIED_AI (the Embodied-AI
# checkout), AMP_ROBOCASA_RUNS (where runs go). The run folder is
# $AMP_ROBOCASA_RUNS/<YYYY-MM-DD-HHMMSS>-<hex>/ (task in $AMP_ROBOCASA_RUNS/runs.tsv), its viewer
# <run>/view_<Task>_0.html.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "${HERE}/../.." && pwd)"
[ $# -ge 1 ] || { sed -n '2,16p' "$0"; exit 2; }
task="robocasa365_${1#robocasa365_}"; shift
effort="low" model="deepseek-v4.1-flash" models_file="${HERE}/models.deepseek.yaml" out="" extra=()
while [ $# -gt 0 ]; do
  case "$1" in
    --effort) effort="$2"; shift 2 ;;
    --model) model="$2"; shift 2 ;;
    --models-file) models_file="$2"; shift 2 ;;
    --out) out="$2"; shift 2 ;;
    --success-notes) export AMP_ROBOCASA_SUCCESS_NOTES=1; shift ;;
    *) extra+=("$1"); shift ;;
  esac
done
if [ -f "${REPO}/.env" ]; then set -a; . "${REPO}/.env"; set +a; fi
# openai-chat does not require a key, so without one every request would go out unauthenticated.
if [ "${models_file}" = "${HERE}/models.deepseek.yaml" ] && [ -z "${DEEPSEEK_API_KEY:-}" ]; then
  echo "DEEPSEEK_API_KEY is not set (put it in ${REPO}/.env)" >&2; exit 2
fi
export AMP_MODELS_FILE="${models_file}"
export AMP_GPU_MAX_USED_GIB="${AMP_GPU_MAX_USED_GIB:-23}"
export AMP_CAPX_ROBOCASA_PYTHON="${AMP_CAPX_ROBOCASA_PYTHON:-${HOME}/workspace/src/Embodied-AI/.venv-robocasa365-gpu/bin/python}"
export AMP_ROBOCASA_EMBODIED_AI="${AMP_ROBOCASA_EMBODIED_AI:-${HOME}/workspace/src/Embodied-AI-amp}"
export AMP_ROBOCASA_VIDEO=1
cd "${REPO}"
corpus="$(uv run --frozen python -c "
import sys
from amp.benchmarks import capgym
t = capgym.robocasa_tasks().get(sys.argv[1])
if t is None:
    sys.exit(f'no RoboCasa365 task {sys.argv[1]!r}; known: ' + ', '.join(sorted(capgym.robocasa_tasks())))
print('robocasa365-' + t.robocasa_task_set.replace('_', '-'))" "${task}")"
runs="${AMP_ROBOCASA_RUNS:-${HOME}/workspace/outputs/ml-amp/2026-12-02-robocasa365-integration}"
# Neutral folder names: the agent can see host paths (tracebacks), so they must not name the task.
# runs.tsv maps each run folder to its task and settings.
out="${out:-${runs}/$(date +%Y-%m-%d-%H%M%S)-$(head -c3 /dev/urandom | od -An -tx1 | tr -d ' \n')}"
mkdir -p "${out}"
printf '%s\t%s\t%s\t%s\tsuccess_notes=%s\n' "$(basename "${out}")" "${task}" "${model}" "${effort}" \
  "${AMP_ROBOCASA_SUCCESS_NOTES:-0}" >> "${runs}/runs.tsv"
echo "run folder: ${out}"
set +e
uv run --frozen amp eval capgym --corpus "${corpus}" --task "${task}" --episodes 1 \
  --harness amp1_basic --model "${model}" ${effort:+--reasoning "${effort}"} \
  --gpus "${AMP_ROBOCASA_GPU:-1}" --slots-per-gpu 1 --output "${out}" "${extra[@]}" \
  2>&1 | tee "${out}/eval.log"
rc=${PIPESTATUS[0]}
set -e
uv run --frozen python "${HERE}/episode_view.py" "${out}" || echo "episode_view failed" >&2
"${AMP_CAPX_ROBOCASA_PYTHON}" -I "${HERE}/story_video.py" "${out}" || echo "story_video failed" >&2
exit "${rc}"
