#!/usr/bin/env python3
"""Fine-tune a patient persona adapter with PEFT/LoRA.

Expected training data format: JSONL records with a ``conversation`` field, for
example:

{"conversation": [
  {"role": "system", "content": "Private persona instructions..."},
  {"role": "user", "content": "How have you been sleeping?"},
  {"role": "assistant", "content": "Not great. I wake up very early."}
]}

System messages are removed before training so that diagnosis labels, symptom
rubrics, or hidden construction prompts are not learned verbatim.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any

try:
    from dotenv import load_dotenv
except ImportError:
    load_dotenv = None


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_ID = "meta-llama/Meta-Llama-3-8B-Instruct"
DEFAULT_OUTPUT_ROOT = REPO_ROOT / "persona-adapters"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a PEFT/LoRA adapter for one simulated patient persona.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--data-file",
        type=Path,
        required=True,
        help="JSONL training file with a conversation field.",
    )
    parser.add_argument(
        "--patient-id",
        default="patient_custom",
        help="Identifier used when --output-dir is not supplied.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory where the adapter will be saved.",
    )
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--hf-token-env", default="HF_TOKEN")
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--num-train-epochs", type=float, default=1.0)
    parser.add_argument("--per-device-train-batch-size", type=int, default=4)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--logging-steps", type=int, default=10)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--load-in-4bit", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--fp16", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--bf16", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--packing", action=argparse.BooleanOptionalAction, default=False)
    return parser.parse_args()


def format_chat_template(row: dict[str, Any], tokenizer: Any) -> str:
    """Convert one conversation record into text while removing system turns."""
    scrubbed_conversation = [
        msg for msg in row["conversation"]
        if msg.get("role") in {"user", "assistant"}
    ]
    return tokenizer.apply_chat_template(
        scrubbed_conversation,
        tokenize=False,
        add_generation_prompt=False,
    )


def main() -> None:
    args = parse_args()
    import torch
    from datasets import load_dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from trl import SFTConfig, SFTTrainer

    if load_dotenv is not None:
        load_dotenv(REPO_ROOT / ".env")

    data_file = args.data_file.expanduser().resolve()
    if not data_file.exists():
        raise FileNotFoundError(f"Training data file not found: {data_file}")

    output_dir = args.output_dir
    if output_dir is None:
        output_dir = DEFAULT_OUTPUT_ROOT / f"{args.patient_id}_adapter"
    output_dir = output_dir.expanduser().resolve()

    hf_token = os.getenv(args.hf_token_env) if args.hf_token_env else None

    tokenizer = AutoTokenizer.from_pretrained(args.model_id, token=hf_token)
    tokenizer.pad_token = tokenizer.eos_token

    model_kwargs: dict[str, Any] = {
        "device_map": "auto",
        "use_cache": False,
        "token": hf_token,
    }
    if args.load_in_4bit:
        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
        )
    else:
        model_kwargs["torch_dtype"] = torch.float16

    model = AutoModelForCausalLM.from_pretrained(args.model_id, **model_kwargs)

    peft_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    )

    dataset = load_dataset("json", data_files=str(data_file))
    if "train" in dataset:
        dataset = dataset["train"]
    dataset = dataset.map(lambda row: {"text": format_chat_template(row, tokenizer)})

    training_args = SFTConfig(
        output_dir=str(output_dir),
        num_train_epochs=args.num_train_epochs,
        per_device_train_batch_size=args.per_device_train_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        fp16=args.fp16,
        bf16=args.bf16,
        logging_steps=args.logging_steps,
        packing=args.packing,
        max_length=args.max_length,
        dataset_text_field="text",
    )

    trainer = SFTTrainer(
        model=model,
        train_dataset=dataset,
        peft_config=peft_config,
        processing_class=tokenizer,
        args=training_args,
    )

    print(f"Starting training for {args.patient_id}...")
    trainer.train()
    trainer.save_model(str(output_dir))
    print(f"Adapter saved to {output_dir}")


if __name__ == "__main__":
    main()
