#!/bin/bash
# From the repository root, submit the three paid API runs with
#   sbatch scripts/slurm/api_generate.sbatch
# Select a single task with --array=0 (Flash), 1 (Flash-Lite) or 2 (DeepSeek).
# For a free local preview, run DRY_RUN=1 ./scripts/run_generators.sh uniform500.
#SBATCH --job-name=api-gen
#SBATCH --account=IscrC_XJET-HEP
#SBATCH --partition=lrd_all_serial
#SBATCH --array=0-2%1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=04:00:00
#SBATCH --output=slurm_logs/%x-%A_%a.out

set -eo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root with sbatch}"
if (( $# )) || [[ -n "${ONLY:-}${MODEL:-}" ]]; then
    echo "Select a model with sbatch --array=0, 1 or 2 instead of MODEL, ONLY or arguments" >&2
    exit 2
fi
# Stable indices let a single failed task be resubmitted independently.
case "${SLURM_ARRAY_TASK_ID:-}" in
    0) export ONLY=gemini-3.5-flash ;;
    1) export ONLY=gemini-3.5-flash-lite ;;
    2) export ONLY=deepseek-v4.1-flash-1214 ;;
    *) echo "Expected SLURM array index 0, 1 or 2" >&2; exit 2 ;;
esac

# Only uv runs offline. The selected provider still needs HTTPS.
unset UV_PROJECT_ENVIRONMENT
export UV_OFFLINE=1
uv sync --locked --check
export UV_NO_SYNC=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
# Each task writes just its model output. Shared reports run after all models finish.
export API_ONLY=1 REPORT=0
exec ./scripts/run_generators.sh "${BLOCK:-uniform500}" "${JETS:-}"
