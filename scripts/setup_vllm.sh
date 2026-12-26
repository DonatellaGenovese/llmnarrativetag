#!/bin/bash
# Prepare the tokenizer files and pinned model weights for offline serving.
# Run after uv sync --locked --project envs/vllm.
#   scripts/setup_vllm.sh weights gpt-oss-120b qwen3.8-27b
#   scripts/setup_vllm.sh check

set -eo pipefail
cd "$(dirname "$0")/.."
source scripts/vllm_models.sh
export OMP_NUM_THREADS=2 MAX_JOBS=2

cmd=${1:?usage: $0 weights NAME... | check}
shift
case "$cmd" in
  weights)
    [ $# -gt 0 ] || { echo "usage: $0 weights NAME..."; exit 1; }
    # Pre-fetch both tiktoken vocabularies before running offline.
    mkdir -p "$TIKTOKEN_ENCODINGS_BASE"
    for enc in o200k_base cl100k_base; do
      [ -s "$TIKTOKEN_ENCODINGS_BASE/$enc.tiktoken" ] || curl -sSfL -o "$TIKTOKEN_ENCODINGS_BASE/$enc.tiktoken" \
        "https://openaipublic.blob.core.windows.net/encodings/$enc.tiktoken"
    done
    for name in "$@"; do
      vllm_model "$name"
      echo "### $name  $REPO@$REV -> $MODEL_DIR  $(date '+%F %T')"
      args=()
      for pat in $EXCLUDE; do args+=(--exclude "$pat"); done
      uv run --locked --project envs/vllm hf download "$REPO" --revision "$REV" --local-dir "$MODEL_DIR" "${args[@]}"
      printf '%s\n%s\n' "$REPO" "$REV" > "$MODEL_DIR/REVISION"
      du -sh "$MODEL_DIR"
    done
    ;;
  check)
    uv run --locked --project envs/vllm python -c "import torch, vllm; print('vllm', vllm.__version__, '| torch', torch.__version__, '| CUDA', torch.version.cuda)"
    for name in gpt-oss-120b qwen3.8-27b; do
      vllm_model "$name"
      if [ -f "$MODEL_DIR/REVISION" ]; then
        echo "$name: $(tail -1 "$MODEL_DIR/REVISION")  $(du -sh "$MODEL_DIR" | cut -f1)"
      else
        echo "$name: not downloaded"
      fi
    done
    ;;
  *)
    echo "usage: $0 weights NAME... | check"; exit 1
    ;;
esac
