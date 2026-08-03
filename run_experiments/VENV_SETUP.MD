# Virtual Environment and SLURM Setup

This folder contains optional launch helpers for reproducing the conversation replication experiments on a SLURM cluster.

## Local Virtual Environment

From the repository root:

```bash
python3 -m venv venvsingularity
source venvsingularity/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

Or use the helper:

```bash
cd run_experiments
./configure_venv.sh
```

The helper derives `PROJECT_ROOT` from the repository location. You can override paths when needed:

```bash
PROJECT_ROOT=/path/to/repository VENV_PATH=/path/to/venv ./configure_venv.sh
```

## Hugging Face Access

Meta Llama models are gated. Authenticate with one of these options:

```bash
export HF_TOKEN=your_huggingface_token
```

or create a local `.env` file from `.env.example`:

```bash
cp .env.example .env
```

Never commit `.env`.

## Running Under SLURM

The wrapper works with or without Singularity:

```bash
cd run_experiments
./submit_sbatch.sh launch_replicate_erisk25_adapters.sh replicate-adapters
./submit_sbatch.sh launch_replicate_erisk25_base_model.sh replicate-base
```

To use Singularity, provide your container path:

```bash
SIF=/path/to/cuda-container.sif ./submit_sbatch.sh launch_replicate_erisk25_adapters.sh replicate-adapters
```

If your cluster needs special `sbatch` resources, edit `singularity_run.sh` or pass them with your local submission wrapper.

## Common Overrides

Both launchers accept:

```bash
INPUT_DIR=/path/to/erisk25-pilot-task-all-team-runs
OUTPUT_DIR=/path/to/results
INTERACTION_FILES="PJs-team/interactions_run1.json DS-GT/interactions_run1.json"
PARTICIPANTS="DS-GT LT4SG"
PERSONAS="Priya Alex"
OVERWRITE=true
LOAD_IN_4BIT=true
APPEND_FINAL_REPLY=true
MAX_NEW_TOKENS=150
TEMPERATURE=0.7
TOP_P=0.9
SEED=1234
```

The adapter launcher additionally accepts:

```bash
ADAPTER_ROOT=/path/to/persona-adapters
DICTIONARY_PATH=/path/to/dictionary_patients.jsonl
```

The base-model launcher additionally accepts:

```bash
BASE_MODEL_ID=meta-llama/Llama-3.1-8B-Instruct
PERSONA_NAME_IN_SYSTEM=true
```

## Dry Run

Dry-run mode validates file discovery without loading the model:

```bash
DRY_RUN=true PERSONAS=Priya PARTICIPANTS=DS-GT ./submit_sbatch.sh launch_replicate_erisk25_adapters.sh dryrun-adapters
DRY_RUN=true PERSONAS=Priya PARTICIPANTS=DS-GT ./submit_sbatch.sh launch_replicate_erisk25_base_model.sh dryrun-base
```
