#!/usr/bin/env bash
# Check existing installs offline. No synchronization, API requests or model runs.
set -eo pipefail
cd "$(dirname "$0")/.."
export UV_OFFLINE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 LOKY_MAX_CPU_COUNT=2
unset VIRTUAL_ENV UV_PROJECT_ENVIRONMENT
data=0
gpu=0
for option in "$@"; do
    case "$option" in
        --data) data=1 ;;
        --gpu) gpu=1 ;;
        *) echo "Usage: $0 [--data] [--gpu]" >&2; exit 2 ;;
    esac
done

for stack in core part vllm; do
    project="envs/$stack"
    if [[ "$stack" == core ]]; then project=.; fi
    echo "Checking $stack"
    uv sync --locked --check --project "$project"
    uv run --no-sync --project "$project" python -B - "$(cat "$project/.python-version")" <<'PY'
import platform, sys
if platform.python_version() != sys.argv[1]:
    sys.exit(f"Expected Python {sys.argv[1]}, got {platform.python_version()}")
PY
done

uv run --no-sync python -B - <<'PY'
import anthropic, xgboost
from google import genai
from interpret.glassbox import ExplainableBoostingRegressor
from surrogate.observables_top import TopObservableComputer
TopObservableComputer()
PY
uv run --no-sync python -B -m unittest discover -s tests
if [[ "$data" == 1 ]]; then
    uv run --no-sync python -B -m narrative.select_top_jets --check narrative/outputs/top/narratives/uniform500_jets.json
    uv run --no-sync python -B -m scripts.check_uv_observables
fi

for stack in part vllm; do
    if [[ "$stack" == vllm ]]; then source scripts/vllm_models.sh; fi
    uv run --no-sync --project "envs/$stack" python -B - "$stack" "$gpu" <<'PY'
import sys
from importlib.metadata import version
import torch

stack, gpu = sys.argv[1:]
if stack == "part":
    from weaver.train import main
    from weaver.utils.dataset import SimpleIterDataset
    print("weaver-core", version("weaver-core"))
else:
    import llguidance, torchaudio, torchvision, vllm
    print("vllm", version("vllm"))
print("torch", torch.__version__, "CUDA build", torch.version.cuda)
if gpu == "1":
    if not torch.cuda.is_available():
        sys.exit(f"{stack}: no GPU available")
    if torch.ones(8, device="cuda").sum().item() != 8:
        sys.exit(f"{stack}: CUDA calculation failed")
    print(torch.cuda.get_device_name())
PY
done
if [[ "$gpu" == 1 ]]; then
    uv run --no-sync --project envs/vllm vllm --version
else
    echo "No GPU checks requested. Use --gpu on a compute node."
fi
