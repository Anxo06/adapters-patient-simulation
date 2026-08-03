#!/bin/bash
#SBATCH --cpus-per-task=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --mem-per-cpu=50G
#SBATCH -o slurm-%x-%j.out
#SBATCH -e slurm-%x-%j.err

# singularity_run.sh
# Generic SLURM wrapper for replication experiments.
#
# Set SIF=/path/to/container.sif to run inside Singularity. If SIF is unset,
# the launch script runs in the current SLURM environment.

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$SCRIPT_DIR/.." && pwd)}"
LOG_DIR="${LOG_DIR:-$PROJECT_ROOT/slurm_logs}"
mkdir -p "$LOG_DIR"

export HF_HOME="${HF_HOME:-$PROJECT_ROOT/.cache/huggingface}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-$HF_HOME/hub}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-$HF_HOME/hub}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-$HF_HOME/datasets}"
export HF_MODULES_CACHE="${HF_MODULES_CACHE:-$HF_HOME/modules}"

# Load HF_TOKEN from a local .env file if the user created one. Do not commit .env.
if [ -z "${HF_TOKEN:-}" ] && [ -f "$PROJECT_ROOT/.env" ]; then
    HF_TOKEN_FROM_ENV=$(grep -E '^HF_TOKEN=' "$PROJECT_ROOT/.env" | tail -n 1 | cut -d '=' -f 2-)
    if [ -n "$HF_TOKEN_FROM_ENV" ]; then
        export HF_TOKEN="$HF_TOKEN_FROM_ENV"
    fi
fi
if [ -n "${HF_TOKEN:-}" ] && [ -z "${HUGGINGFACE_TOKEN:-}" ]; then
    export HUGGINGFACE_TOKEN="$HF_TOKEN"
fi

if [ -z "${LAUNCH_SCRIPT:-}" ]; then
    echo "Error: LAUNCH_SCRIPT environment variable not set"
    echo "This script is normally called via submit_sbatch.sh"
    exit 1
fi

if [ ! -f "$LAUNCH_SCRIPT" ]; then
    echo "Error: launch script not found: $LAUNCH_SCRIPT"
    exit 1
fi

echo "================================================================"
echo "Replication Experiment Runner"
echo "================================================================"
echo "Job Name:       ${SLURM_JOB_NAME:-local-run}"
echo "Job ID:         ${SLURM_JOB_ID:-none}"
echo "Launch Script:  $LAUNCH_SCRIPT"
echo "Node:           ${SLURMD_NODENAME:-unknown}"
echo "GPUs:           ${CUDA_VISIBLE_DEVICES:-not-set}"
echo "Project Root:   $PROJECT_ROOT"
echo "HF_HOME:        $HF_HOME"
echo "SIF:            ${SIF:-not-set; running without Singularity}"
echo "================================================================"
echo ""

if [ -n "${SIF:-}" ]; then
    if [ ! -f "$SIF" ]; then
        echo "Error: Singularity image not found: $SIF"
        exit 1
    fi
    SINGULARITY_BIND="${SINGULARITY_BIND:-$PROJECT_ROOT:$PROJECT_ROOT}"
    singularity run --disable-cache --nv \
        --bind "$SINGULARITY_BIND" \
        --pwd "$PROJECT_ROOT" \
        "$SIF" \
        /bin/bash "$LAUNCH_SCRIPT"
    EXIT_CODE=$?
else
    /bin/bash "$LAUNCH_SCRIPT"
    EXIT_CODE=$?
fi

echo ""
echo "Job finished with exit code: $EXIT_CODE"
exit $EXIT_CODE
