# Persona Adapters for Patient Simulation

Code and adapter release for **"Persona Adapters for Patient Simulation in Conversational Depression Screening"**.

This repository provides synthetic patient personas for conversational depression-screening simulations. It includes persona descriptions, PEFT/LoRA adapters, inference utilities, synthetic-data prompt code, training code, and scripts for replaying interviewer conversations with either persona adapters or a base-model baseline.

## Method Pipeline

![Method pipeline](images/Pipeline-Diagram.png)

## Important Disclaimer

This repository is for research on simulated patient behavior and conversational evaluation. The personas are synthetic. The models and scripts are **not medical devices**, do not provide diagnosis or treatment, and should not be used as a substitute for professional mental-health care.

## Repository Structure

```text
repository/
├── images/                         # Figures used in documentation
├── persona-adapters/               # Released PEFT/LoRA persona adapters
├── personas-information/           # Persona metadata and profile descriptions
├── run_experiments/                # Optional SLURM/Singularity launch helpers
├── simulation-evaluation/          # Human/clinical evaluation rubric
├── src/                            # Training, inference, and replication scripts
├── requirements.txt
└── README.md
```

## Released Personas

Persona metadata is stored in:

```text
personas-information/dictionary_patients.jsonl
```

Each record contains:

- `patient_name`
- `patient_id`
- `bdi_score`
- `patient_key_symptoms`

In this public release, `patient_id` is zero-based. For example, `patient_id=18` maps to:

```text
persona-adapters/patient_18_adapter
```

The persona profile text files are available in:

```text
personas-information/persona_profiles/
```

Each profile is a `.txt` file with a `[PERSONA_PROFILE]` section and, when available, a `[FEW_SHOT_EXAMPLES]` section.

## Installation

Create an environment and install dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

The adapters use Meta Llama as the base model. You need access to the gated model on Hugging Face and must authenticate locally:

```bash
export HF_TOKEN=your_huggingface_token
```

Alternatively:

```bash
cp .env.example .env
# edit .env with your own HF_TOKEN
```

Never commit `.env`.

If you run the synthetic-data generator, also provide a Gemini/Google Generative AI key:

```bash
export GOOGLE_API_KEY=your_google_api_key
```

## Quick Interaction Example

Run a short scripted interaction with one adapter:

```bash
python src/qa_interact.py \
  --adapter-path persona-adapters/patient_00_adapter \
  --output-file outputs/submission_log.json
```

Or use the `PatientEnv` class directly:

```python
from src.depression_challenge import PatientEnv

env = PatientEnv(
    base_model_id="meta-llama/Meta-Llama-3-8B-Instruct",
    adapter_path="persona-adapters/patient_00_adapter",
)

print(env.step("How have you been feeling lately?"))
```

## Replaying Existing Conversations

The replication scripts replay interaction JSON files while preserving every original `user` turn. They regenerate only the simulated-patient/persona replies.

Expected input layout:

```text
data/erisk25-pilot-task-all-team-runs/
├── TeamA/
│   └── interactions_run1.json
└── TeamB/
    └── interactions_run1.json
```

Each interaction file should contain a list like:

```json
[
  {
    "LLM": "Priya",
    "conversation": [
      {"role": "user", "content": "Hi Priya, how are you today?"},
      {"role": "Priya", "content": "..."}
    ]
  }
]
```

Both `content` and `message` text keys are supported.

### Adapter Replication

```bash
python src/replicate_erisk25_with_adapters.py \
  --input-dir data/erisk25-pilot-task-all-team-runs \
  --output-dir outputs/replicated-erisk25-pilot-adapters \
  --adapter-root persona-adapters \
  --dictionary-path personas-information/dictionary_patients.jsonl
```

### Base-Model Baseline

```bash
python src/replicate_erisk25_with_base_model.py \
  --input-dir data/erisk25-pilot-task-all-team-runs \
  --output-dir outputs/replicated-erisk25-pilot-base-model \
  --base-model-id meta-llama/Llama-3.1-8B-Instruct
```

### Useful Options

```bash
--participant DS-GT
--persona Priya
--file PJs-team/interactions_run1.json
--overwrite
--dry-run
--load-in-4bit
--append-final-reply
--max-new-tokens 150
--temperature 0.7
--top-p 0.9
--seed 1234
```

The adapter script uses the generic system prompt from the challenge interface. The base-model baseline uses the same generic system prompt by default; add `--persona-name-in-system` if you want the base model to receive the persona name explicitly.

## Synthetic Data Generation

The prompt used to create synthetic training snippets is documented in:

```text
src/syn_data_gen.py
```

The script reads public persona profiles from:

```text
personas-information/persona_profiles/<persona>.txt
```

It also expects local generation-bucket files. These are not included by default because they may be experiment-specific:

```text
data/generation_buckets/buckets_<persona>.json
```

Each bucket file should contain a JSON list with fields like:

```json
[
  {
    "topic": "sleep",
    "instruction": "Generate examples that naturally explore changes in sleep.",
    "count": 40
  }
]
```

Example command:

```bash
python src/syn_data_gen.py \
  --persona-dir personas-information/persona_profiles \
  --bucket-dir data/generation_buckets \
  --output-dir outputs/synthetic-training-data \
  --model-id gemini-3-pro-preview \
  --personas priya \
  --overwrite
```

Use `--dry-run` to print the constructed prompt for the first selected persona and bucket without calling Gemini.

Generated files are JSONL records with a `conversation` field, matching `src/train_patient.py`:

```json
{"conversation": [{"role": "user", "content": "Therapist question"}, {"role": "assistant", "content": "Patient response"}]}
```

## Training a New Adapter

Training data must be supplied by the user. The expected JSONL format is one object per line with a `conversation` field. System messages are removed before training to reduce direct leakage of private persona construction prompts.

```bash
python src/train_patient.py \
  --data-file path/to/training_data.jsonl \
  --patient-id patient_custom \
  --output-dir persona-adapters/patient_custom_adapter
```

Key defaults:

- Base model: `meta-llama/Meta-Llama-3-8B-Instruct`
- LoRA rank: `16`
- LoRA alpha: `32`
- Target modules: `q_proj`, `k_proj`, `v_proj`, `o_proj`
- Quantized training: 4-bit enabled by default

## SLURM Helpers

The `run_experiments/` scripts are optional and portable. They no longer contain cluster-specific paths or tokens.

```bash
cd run_experiments
./submit_sbatch.sh launch_replicate_erisk25_adapters.sh replicate-adapters
./submit_sbatch.sh launch_replicate_erisk25_base_model.sh replicate-base
```

If your cluster uses Singularity, pass your image path at submission time:

```bash
SIF=/path/to/cuda-container.sif ./submit_sbatch.sh launch_replicate_erisk25_adapters.sh replicate-adapters
```

See `run_experiments/VENV_SETUP.MD` for more details.

## Evaluation Rubric

The simulation evaluation rubric is available at:

```text
simulation-evaluation/Clinic-Rubric.md
```

It covers general conversational quality and depression-diagnosis-oriented assessment dimensions.

## Release Notes

- Base model weights are not included. Users must obtain access from the model provider.
- Training datasets, generation buckets, synthetic generation outputs, and old participant conversations are not included unless separately released with appropriate permissions.
- Adapter inference files are included under `persona-adapters/`.
- Training checkpoints, optimizer states, local outputs, `.env`, caches, and SLURM logs are excluded from the release.

## Citation

If you use this repository, please cite:

```bibtex
@article{persona_adapters_patient_simulation,
  title = {Persona Adapters for Patient Simulation in Conversational Depression Screening},
  author = {TODO},
  journal = {TODO},
  year = {TODO}
}
```

Update the BibTeX entry with the final publication metadata before archival release.
