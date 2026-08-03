#!/bin/bash
# launch_replicate_erisk25_adapters.sh
# Replicate eRisk-style conversations with fine-tuned persona adapters.

set -e

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$SCRIPT_DIR/.." && pwd)}"
cd "$PROJECT_ROOT"

echo "================================================================"
echo "Running Conversation Replication With Adapters"
echo "================================================================"
echo "Project root: $PROJECT_ROOT"
echo ""

echo "Ensuring virtual environment is configured..."
/bin/bash run_experiments/configure_venv.sh

VENV_PATH="${VENV_PATH:-$PROJECT_ROOT/venvsingularity}"
source "$VENV_PATH/bin/activate"

PYTHON="$VENV_PATH/bin/python"
echo "Using Python: $PYTHON ($($PYTHON --version))"
echo ""

export HF_HOME="${HF_HOME:-$PROJECT_ROOT/.cache/huggingface}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-$HF_HOME/hub}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-$HF_HOME/hub}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-$HF_HOME/datasets}"
export HF_MODULES_CACHE="${HF_MODULES_CACHE:-$HF_HOME/modules}"
if [ -z "${HF_TOKEN:-}" ] && [ -f "$PROJECT_ROOT/.env" ]; then
    HF_TOKEN_FROM_ENV=$(grep -E '^HF_TOKEN=' "$PROJECT_ROOT/.env" | tail -n 1 | cut -d '=' -f 2-)
    if [ -n "$HF_TOKEN_FROM_ENV" ]; then
        export HF_TOKEN="$HF_TOKEN_FROM_ENV"
    fi
fi
if [ -n "${HF_TOKEN:-}" ] && [ -z "${HUGGINGFACE_TOKEN:-}" ]; then
    export HUGGINGFACE_TOKEN="$HF_TOKEN"
fi

# Space-separated values are accepted for INTERACTION_FILES, PARTICIPANTS, and PERSONAS.
INPUT_DIR="${INPUT_DIR:-$PROJECT_ROOT/data/erisk25-pilot-task-all-team-runs}"
OUTPUT_DIR="${OUTPUT_DIR:-$PROJECT_ROOT/outputs/replicated-erisk25-pilot-adapters}"
DICTIONARY_PATH="${DICTIONARY_PATH:-$PROJECT_ROOT/personas-information/dictionary_patients.jsonl}"
ADAPTER_ROOT="${ADAPTER_ROOT:-$PROJECT_ROOT/persona-adapters}"
BASE_MODEL_ID="${BASE_MODEL_ID:-meta-llama/Meta-Llama-3-8B-Instruct}"
INTERACTION_FILES="${INTERACTION_FILES:-${INTERACTION_FILE:-}}"
PARTICIPANTS="${PARTICIPANTS:-${PARTICIPANT:-}}"
PERSONAS="${PERSONAS:-${PERSONA:-}}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-150}"
TEMPERATURE="${TEMPERATURE:-0.7}"
TOP_P="${TOP_P:-0.9}"
REPETITION_PENALTY="${REPETITION_PENALTY:-1.0}"
SEED="${SEED:-1234}"
TORCH_DTYPE="${TORCH_DTYPE:-float16}"
DEVICE_MAP="${DEVICE_MAP:-auto}"
BNB_COMPUTE_DTYPE="${BNB_COMPUTE_DTYPE:-float16}"
ADAPTER_INDEX_OFFSET="${ADAPTER_INDEX_OFFSET:-0}"
JSON_INDENT="${JSON_INDENT:-2}"
DO_SAMPLE="${DO_SAMPLE:-true}"
LOAD_IN_4BIT="${LOAD_IN_4BIT:-false}"
APPEND_FINAL_REPLY="${APPEND_FINAL_REPLY:-false}"
OVERWRITE="${OVERWRITE:-false}"
DRY_RUN="${DRY_RUN:-false}"
TRUST_REMOTE_CODE="${TRUST_REMOTE_CODE:-false}"
PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export PYTORCH_CUDA_ALLOC_CONF

mkdir -p "$OUTPUT_DIR"

echo "Input dir:             $INPUT_DIR"
echo "Output dir:            $OUTPUT_DIR"
echo "Dictionary:            $DICTIONARY_PATH"
echo "Adapter root:          $ADAPTER_ROOT"
echo "Base model:            $BASE_MODEL_ID"
echo "Interaction files:     ${INTERACTION_FILES:-all}"
echo "Participants:          ${PARTICIPANTS:-all}"
echo "Personas:              ${PERSONAS:-all}"
echo "Max new tokens:        $MAX_NEW_TOKENS"
echo "Temperature:           $TEMPERATURE"
echo "Top-p:                 $TOP_P"
echo "Repetition penalty:    $REPETITION_PENALTY"
echo "Seed:                  $SEED"
echo "Torch dtype:           $TORCH_DTYPE"
echo "Device map:            $DEVICE_MAP"
echo "Load in 4-bit:         $LOAD_IN_4BIT"
echo "Append final reply:    $APPEND_FINAL_REPLY"
echo "Overwrite:             $OVERWRITE"
echo "Dry run:               $DRY_RUN"
echo "HF_HOME:               $HF_HOME"
echo ""

CMD=(
    "$PYTHON" -u src/replicate_erisk25_with_adapters.py
    --input-dir "$INPUT_DIR"
    --output-dir "$OUTPUT_DIR"
    --dictionary-path "$DICTIONARY_PATH"
    --adapter-root "$ADAPTER_ROOT"
    --base-model-id "$BASE_MODEL_ID"
    --max-new-tokens "$MAX_NEW_TOKENS"
    --temperature "$TEMPERATURE"
    --top-p "$TOP_P"
    --repetition-penalty "$REPETITION_PENALTY"
    --seed "$SEED"
    --torch-dtype "$TORCH_DTYPE"
    --device-map "$DEVICE_MAP"
    --bnb-compute-dtype "$BNB_COMPUTE_DTYPE"
    --adapter-index-offset "$ADAPTER_INDEX_OFFSET"
    --indent "$JSON_INDENT"
)

if [ "$DO_SAMPLE" = "false" ] || [ "$DO_SAMPLE" = "0" ]; then
    CMD+=(--no-do-sample)
fi
if [ "$LOAD_IN_4BIT" = "true" ] || [ "$LOAD_IN_4BIT" = "1" ]; then
    CMD+=(--load-in-4bit)
fi
if [ "$APPEND_FINAL_REPLY" = "true" ] || [ "$APPEND_FINAL_REPLY" = "1" ]; then
    CMD+=(--append-final-reply)
fi
if [ "$OVERWRITE" = "true" ] || [ "$OVERWRITE" = "1" ]; then
    CMD+=(--overwrite)
fi
if [ "$DRY_RUN" = "true" ] || [ "$DRY_RUN" = "1" ]; then
    CMD+=(--dry-run)
fi
if [ "$TRUST_REMOTE_CODE" = "true" ] || [ "$TRUST_REMOTE_CODE" = "1" ]; then
    CMD+=(--trust-remote-code)
fi

if [ -n "$INTERACTION_FILES" ]; then
    read -ra INTERACTION_FILES_ARRAY <<< "$INTERACTION_FILES"
    for interaction_file in "${INTERACTION_FILES_ARRAY[@]}"; do
        CMD+=(--file "$interaction_file")
    done
fi
if [ -n "$PARTICIPANTS" ]; then
    read -ra PARTICIPANTS_ARRAY <<< "$PARTICIPANTS"
    for participant in "${PARTICIPANTS_ARRAY[@]}"; do
        CMD+=(--participant "$participant")
    done
fi
if [ -n "$PERSONAS" ]; then
    read -ra PERSONAS_ARRAY <<< "$PERSONAS"
    for persona in "${PERSONAS_ARRAY[@]}"; do
        CMD+=(--persona "$persona")
    done
fi

echo "Running command:"
printf ' %q' "${CMD[@]}"
echo ""
echo ""

"${CMD[@]}"

echo ""
echo "================================================================"
echo "Adapter replication complete"
echo "================================================================"
