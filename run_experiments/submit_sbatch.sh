#!/bin/bash
# submit_sbatch.sh
# Submit replication experiments to SLURM.
#
# Usage: ./submit_sbatch.sh <launch_script> <job_name>

set -e

LAUNCH_SCRIPT_ARG=$1
JOB_NAME=$2

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$SCRIPT_DIR/.." && pwd)}"
LOG_DIR="${LOG_DIR:-$PROJECT_ROOT/slurm_logs}"
SINGULARITY_RUN="$SCRIPT_DIR/singularity_run.sh"

if [ -z "$LAUNCH_SCRIPT_ARG" ] || [ -z "$JOB_NAME" ]; then
    echo "Usage: ./submit_sbatch.sh <launch_script> <job_name>"
    echo ""
    echo "Examples:"
    echo "  ./submit_sbatch.sh launch_replicate_erisk25_adapters.sh replicate-erisk25-all"
    echo "  ./submit_sbatch.sh launch_replicate_erisk25_base_model.sh replicate-base-all"
    echo "  PERSONAS=Priya ./submit_sbatch.sh launch_replicate_erisk25_adapters.sh replicate-priya"
    echo "  SIF=/path/to/cuda.sif ./submit_sbatch.sh launch_replicate_erisk25_adapters.sh replicate-with-singularity"
    echo ""
    echo "Available launch scripts:"
    echo "  - launch_replicate_erisk25_adapters.sh   (replicate conversations with patient adapters)"
    echo "  - launch_replicate_erisk25_base_model.sh (replicate conversations with base model only)"
    exit 1
fi

if [[ "$LAUNCH_SCRIPT_ARG" = /* ]]; then
    LAUNCH_SCRIPT_PATH="$LAUNCH_SCRIPT_ARG"
elif [ -f "$LAUNCH_SCRIPT_ARG" ]; then
    LAUNCH_SCRIPT_PATH=$(cd "$(dirname "$LAUNCH_SCRIPT_ARG")" && pwd)/$(basename "$LAUNCH_SCRIPT_ARG")
elif [ -f "$SCRIPT_DIR/$LAUNCH_SCRIPT_ARG" ]; then
    LAUNCH_SCRIPT_PATH="$SCRIPT_DIR/$LAUNCH_SCRIPT_ARG"
else
    echo "Error: launch script not found: $LAUNCH_SCRIPT_ARG"
    exit 1
fi

if [ ! -f "$SINGULARITY_RUN" ]; then
    echo "Error: SLURM wrapper not found: $SINGULARITY_RUN"
    exit 1
fi

mkdir -p "$LOG_DIR"

JOB_ID=$(sbatch --parsable \
    --job-name="$JOB_NAME" \
    --output="$LOG_DIR/%x-%j.out" \
    --error="$LOG_DIR/%x-%j.err" \
    --export=ALL,LAUNCH_SCRIPT="$LAUNCH_SCRIPT_PATH",PROJECT_ROOT="$PROJECT_ROOT",LOG_DIR="$LOG_DIR" \
    "$SINGULARITY_RUN")

echo ""
echo "Submitted job '$JOB_NAME' with SLURM ID: $JOB_ID"
echo "  - Launch script: $LAUNCH_SCRIPT_PATH"
echo "  - Monitor with: squeue -j $JOB_ID"
echo "  - View logs: $LOG_DIR/${JOB_NAME}-${JOB_ID}.{out,err}"
echo "  - Cancel with: scancel $JOB_ID"
