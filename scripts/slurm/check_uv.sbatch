#!/bin/bash
# Submit from the repository root with sbatch scripts/slurm/check_uv.sbatch.
# Checks only. No weights, training, generation or API requests.
#SBATCH --job-name=uv-check
#SBATCH --account=IscrC_XJET-HEP
#SBATCH --partition=boost_usr_prod
#SBATCH --qos=boost_qos_dbg
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH --time=00:30:00

set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
exec ./scripts/check_uv.sh --gpu
