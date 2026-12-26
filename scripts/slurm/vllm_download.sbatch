#!/bin/bash
# Download vLLM model weights from a serial-partition node instead of the login
# node, so a long transfer is not at the mercy of the login node's process
# limits or of the ssh session. See scripts/vllm_models.sh for storage paths.
#
#   sbatch --export=ALL,MODELS="gpt-oss-120b" scripts/slurm/vllm_download.sbatch
#   sbatch --export=ALL,MODELS=qwen3.8-27b scripts/slurm/vllm_download.sbatch
#
# Needs the environment first (uv sync --locked --project envs/vllm).
# If this partition has no internet access, download on the login node instead.

#SBATCH --job-name=vllm-download
#SBATCH --account=IscrC_XJET-HEP
#SBATCH --partition=lrd_all_serial
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=slurm_logs/%x-%j.out

set -eo pipefail
cd "${SLURM_SUBMIT_DIR:-$HOME/llmnarrativetag}"
# Use the prepared projects offline, including calls made by nested launchers.
export UV_OFFLINE=1
unset UV_PROJECT_ENVIRONMENT
uv sync --locked --check --project envs/vllm
export UV_NO_SYNC=1
MODELS=${MODELS:?set MODELS, e.g. --export=ALL,MODELS=gpt-oss-120b}
echo "### $(date '+%F %T')  node $(hostname)  job $SLURM_JOB_ID  models $MODELS"
curl -sSfI --max-time 20 https://huggingface.co > /dev/null \
  || { echo "no internet on $(hostname): download on the login node instead"; exit 1; }
# shellcheck disable=SC2086
scripts/setup_vllm.sh weights $MODELS
scripts/setup_vllm.sh check
echo "### done  $(date '+%F %T')"
