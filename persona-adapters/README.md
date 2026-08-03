# Persona Adapters

This directory contains PEFT/LoRA adapters for the synthetic patient personas.

Each adapter folder follows this pattern:

```text
patient_XX_adapter/
├── adapter_config.json
├── adapter_model.safetensors
├── chat_template.jinja
├── special_tokens_map.json
├── tokenizer.json
└── tokenizer_config.json
```

The base model weights are not included. Load these adapters with:

```text
meta-llama/Meta-Llama-3-8B-Instruct
```

Use `personas-information/dictionary_patients.jsonl` to map persona names to adapter IDs. In this public release the IDs are zero-based, so `patient_id=18` maps to `persona-adapters/patient_18_adapter`.

Training checkpoints and optimizer states are intentionally excluded from the release because they are not needed for inference.
