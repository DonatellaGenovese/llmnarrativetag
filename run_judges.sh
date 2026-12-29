#!/bin/bash
# Score the verified final narratives shared by all selected generators.
# Usage: ./run_judges.sh BLOCK [GENERATOR ...]
# The strict deterministic ranking selects the top three by default.
# JUDGES can override Muse Spark, for example JUDGES=zai-glm-5-3.
# Repeating the same command skips completed verdicts. DRY_RUN=1 previews offline.

BLOCK=${1:?usage: $0 BLOCK [GENERATOR ...]}
shift
models=()
if (( $# )); then models=(--models "$@"); fi
if [[ "${ATTEMPTS:-final}" != final ]]; then
  echo "Only final narratives can be judged" >&2
  exit 1
fi

cd "$(dirname "$0")" || exit 1

set -u

export PYTHONPATH="$PWD"

JUDGES=${JUDGES:-"muse-spark-1.3"}
read -r -a judges <<< "$JUDGES"
command_args=(--from-runs "$BLOCK" --attempt final --judges "${judges[@]}" "${models[@]}")
case "${DRY_RUN:-0}" in
  1) exec uv run --locked python -B -m evaluation.judge "${command_args[@]}" --dry-run ;;
  0) ;;
  *) echo "DRY_RUN must be 0 or 1" >&2; exit 1 ;;
esac

LOG=evaluation/run_judges.log
mkdir -p evaluation
exec > >(tee -a "$LOG") 2>&1
echo "### started $(date '+%F %H:%M:%S')"

echo "block $BLOCK, judges: $JUDGES, attempt: final"

# Fail before the first call, not after the first judge has spent an hour.
case " $JUDGES " in *" claude-"*)
  [ -f ~/.anthropic_key ] || [ -n "${ANTHROPIC_API_KEY:-}" ] || {
    echo "no credential: set ANTHROPIC_API_KEY or write it to ~/.anthropic_key"; exit 1; } ;;
esac
case " $JUDGES " in *" muse-"*)
  [ -f ~/.meta_key ] || [ -n "${META_API_KEY:-}" ] || {
    echo "no credential: set META_API_KEY or write it to ~/.meta_key"; exit 1; } ;;
esac
case " $JUDGES " in *" zai-glm-"*|*" mistral-"*)
  [ -f ~/.mistral_key ] || [ -n "${MISTRAL_API_KEY:-}" ] || {
    echo "no credential: set MISTRAL_API_KEY or write it to ~/.mistral_key"; exit 1; } ;;
esac

# Only one copy at a time: the boot job and a hand-launched run would otherwise
# both append to the same file.
exec 9>"evaluation/.judges.lock"
flock -n 9 || { echo "another run holds the lock; nothing to do"; exit 0; }

# Python tracks completion per input set, judge and repetition.
uv run --locked python -u -m evaluation.judge "${command_args[@]}" || { echo "FAILED — rerun the same command to resume"; exit 1; }
echo "ALL_DONE $(date '+%F %H:%M:%S')"
