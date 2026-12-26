#!/bin/bash
# Narrate one block of jets with every generator in the config's `generators`.
#
#   ./scripts/run_generators.sh BLOCK [JETS_FILE [extra orchestrator args...]]
#   ./scripts/run_generators.sh uniform500
#   DRY_RUN=1 ./scripts/run_generators.sh uniform500
#
# Writes narrative/outputs/top/narratives/<BLOCK>_<name>.jsonl, the names that
# blocks_report and `judge.py --from-runs BLOCK` read back. The orchestrator validates
# and resumes per-jet checkpoints when the same command is repeated.
# API generators run by default. Select a served vLLM model explicitly with ONLY.
#
# Environment:
#   CFG=...        config (default narrative/configs/narrative_top.yaml)
#   ONLY="a b"     run only these generator names (default: all API models)
#   WORKERS=N      jets narrated concurrently (default 1; >1 for a served model)
#   DRY_RUN=1      validate the sample and show targets without loading credentials
#   API_ONLY=1     reject vLLM selections in API jobs
#   REPORT=0       skip the first/final reports at the end

set -eo pipefail
cd "$(dirname "$0")/.."
BLOCK=${1:?usage: $0 BLOCK [JETS_FILE [orchestrator args]]}
JETS=${2-}
shift
if (( $# )); then shift; fi
case "${DRY_RUN:-0}" in
  0|1) ;;
  *) echo "DRY_RUN must be 0 or 1" >&2; exit 2 ;;
esac

export PYTHONPATH="$PWD"
CFG=${CFG:-narrative/configs/narrative_top.yaml}
OUT=$(uv run --locked python -c "import sys,yaml; print(yaml.safe_load(open(sys.argv[1]))['outputs']['narratives'])" "$CFG")
JETS=${JETS:-$OUT/${BLOCK}_jets.json}
WORKERS=${WORKERS:-1}
# Keep the uniform benchmark separate from older blocks, including on resume.
if [[ "$BLOCK" == uniform* || "${JETS##*/}" == uniform*_jets.json ]]; then
  if [[ "${JETS##*/}" != "${BLOCK}_jets.json" ]]; then
    echo "Expected ${BLOCK}_jets.json for block $BLOCK" >&2
    exit 1
  fi
  uv run --locked python -m narrative.select_top_jets --config "$CFG" --check "$JETS"
fi
[ -f "$JETS" ] || { echo "Missing sample: $JETS" >&2; exit 1; }

# name backend model effort extra_body(JSON), one generator per line
uv run --locked python - "$CFG" "${ONLY:-}" <<'EOF' |
import json, os, sys, yaml
requested = sys.argv[2].split()
generators = yaml.safe_load(open(sys.argv[1]))["generators"]
names = [g["name"] for g in generators]
only = set(requested)
if not names or len(set(names)) != len(names):
    sys.exit("Expected distinct generator names in the config")
if only - set(names):
    sys.exit(f"Unknown generators in ONLY: {sorted(only - set(names))}")
if len(only) != len(requested) or (sys.argv[2] and not only):
    sys.exit("Expected distinct generator names in ONLY")
if os.getenv("API_ONLY") == "1" and any(
    g["name"] in only and g["backend"] == "vllm" for g in generators
):
    sys.exit("API jobs cannot run vLLM generators")
for g in generators:
    if only and g["name"] not in only:
        continue
    if not only and g["backend"] == "vllm":
        # Served by us: needs a GPU job (scripts/slurm/vllm_generate.sbatch).
        print(f"skip  {g['name']} (start vLLM and set ONLY to select this generator)", file=sys.stderr)
        continue
    extra = json.dumps(g["extra_body"], separators=(",", ":")) if g.get("extra_body") else "-"
    print(g["name"], g["backend"], g["model"], g.get("reasoning_effort") or "-", extra)
EOF
while read -r name backend model effort extra_body; do
  out="$OUT/${BLOCK}_${name}.jsonl"
  if [[ "${DRY_RUN:-0}" == 1 ]]; then
    echo "Preview: $name ($backend $model) $JETS -> $out"
    continue
  fi
  mkdir -p "$OUT"
  if [[ "$backend" == vertex && -f "$HOME/.gcp/vertex_env.sh" ]]; then
    source "$HOME/.gcp/vertex_env.sh" < /dev/null
  elif [[ "$backend" == deepseek && -z "${DEEPSEEK_API_KEY:-}" && -s "$HOME/.deepseek_key" ]]; then
    DEEPSEEK_API_KEY=$(cat "$HOME/.deepseek_key")
    export DEEPSEEK_API_KEY
  fi
  echo "===== $BLOCK $name ($backend $model) $(date '+%F %T')"
  extra=(); [ "$effort" != "-" ] && extra+=(--reasoning-effort "$effort")
  [ "$extra_body" != "-" ] && extra+=(--extra-body "$extra_body")
  uv run --locked python -m narrative.orchestrator --config "$CFG" --backend "$backend" --model "$model" "${extra[@]}" \
    --workers "$WORKERS" --jets-file "$JETS" --out "$out" "$@" < /dev/null
done

[[ "${DRY_RUN:-0}" == 1 || "${REPORT:-1}" == 0 ]] && exit 0

# Both readings of the same run, kept beside it: after one attempt (the model
# unaided, the published contract) and after the refine loop (what is delivered).
# GPU jobs may still be running. Never overwrite the paper tables on resume.
report_type=report
if [[ "$BLOCK" == uniform* ]]; then report_type=preview; fi
for which in first final; do
  echo; echo "##### attempt: $which"
  uv run --locked python -m narrative.blocks_report --config "$CFG" --blocks "$BLOCK" --attempt "$which" \
    | tee "$OUT/${BLOCK}_${report_type}_${which}.txt"
done
