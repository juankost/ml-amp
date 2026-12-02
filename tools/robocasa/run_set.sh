#!/usr/bin/env bash
# Run every task of a RoboCasa365 task set once (episode 0 at the manifest's seed), AMP1 on
# amp1_basic, then write the per-episode viewers, story videos and the sweep's index.html.
#
#   tools/robocasa/run_set.sh atomic-seen|composite-seen|composite-unseen [--effort low|high|max]
#       [--episodes N] [--gpus 0,1] [--slots-per-gpu 3] [--no-success-notes] [--root DIR]
#       [--out DIR] [any further `amp eval capgym` flags]
#
# Success notes are ON by default (robocasa_success_notes.py; the episode record carries each
# note). The run folder is <root>/<YYYY-MM-DD-HHMMSS>-<hex>/ (neutral: the agent can see host
# paths); <root>/runs.tsv maps it to its set and settings, and <root>/index.html links every
# episode's viewer and story video. Rerunning with the same --out resumes the run.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "${HERE}/../.." && pwd)"
[ $# -ge 1 ] || { sed -n '2,13p' "$0"; exit 2; }
set_name="$1"; shift
effort="low" episodes=1 gpus="${AMP_ROBOCASA_GPUS:-0,1}" slots=3 notes=1 out="" extra=()
root="${AMP_ROBOCASA_RUNS:-${HOME}/workspace/outputs/ml-amp/2026-12-03-robocasa365-zero-shot}"
while [ $# -gt 0 ]; do
  case "$1" in
    --effort) effort="$2"; shift 2 ;;
    --episodes) episodes="$2"; shift 2 ;;
    --gpus) gpus="$2"; shift 2 ;;
    --slots-per-gpu) slots="$2"; shift 2 ;;
    --no-success-notes) notes=0; shift ;;
    --root) root="$2"; shift 2 ;;
    --out) out="$2"; shift 2 ;;
    *) extra+=("$1"); shift ;;
  esac
done
if [ -f "${REPO}/.env" ]; then set -a; . "${REPO}/.env"; set +a; fi
[ -n "${DEEPSEEK_API_KEY:-}" ] || { echo "DEEPSEEK_API_KEY is not set (put it in ${REPO}/.env)" >&2; exit 2; }
export AMP_MODELS_FILE="${HERE}/models.deepseek.yaml"
export AMP_GPU_MAX_USED_GIB="${AMP_GPU_MAX_USED_GIB:-23}"
export AMP_CAPX_ROBOCASA_PYTHON="${AMP_CAPX_ROBOCASA_PYTHON:-${HOME}/workspace/src/Embodied-AI/.venv-robocasa365-gpu/bin/python}"
export AMP_ROBOCASA_EMBODIED_AI="${AMP_ROBOCASA_EMBODIED_AI:-${HOME}/workspace/src/Embodied-AI-amp}"
export AMP_ROBOCASA_VIDEO=1
[ "${notes}" = 1 ] && export AMP_ROBOCASA_SUCCESS_NOTES=1 || unset AMP_ROBOCASA_SUCCESS_NOTES
cd "${REPO}"
mkdir -p "${root}"
if [ -z "${out}" ]; then
  out="${root}/$(date +%Y-%m-%d-%H%M%S)-$(head -c3 /dev/urandom | od -An -tx1 | tr -d ' \n')"
  printf '%s\t%s\tdeepseek-v4.1-flash\t%s\tsuccess_notes=%s\tepisodes=%s\n' "$(basename "${out}")" \
    "robocasa365-${set_name}" "${effort}" "${notes}" "${episodes}" >> "${root}/runs.tsv"
fi
mkdir -p "${out}"
echo "run folder: ${out}"
set +e
uv run --frozen amp eval capgym --corpus "robocasa365-${set_name}" --episodes "${episodes}" \
  --harness amp1_basic --model deepseek-v4.1-flash --reasoning "${effort}" \
  --gpus "${gpus}" --slots-per-gpu "${slots}" --output "${out}" "${extra[@]}" \
  2>&1 | tee -a "${out}/eval.log"
rc=${PIPESTATUS[0]}
set -e
uv run --frozen python "${HERE}/episode_view.py" "${out}" > /dev/null || echo "episode_view failed" >&2
"${AMP_CAPX_ROBOCASA_PYTHON}" -I "${HERE}/story_video.py" "${out}" --skip-existing || echo "story_video failed" >&2
uv run --frozen python "${HERE}/sweep_index.py" "${root}" || echo "sweep_index failed" >&2
exit "${rc}"
