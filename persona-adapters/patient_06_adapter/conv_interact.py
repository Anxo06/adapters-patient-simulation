#!/usr/bin/env python3
"""Interactive console for this local persona adapter."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

try:
    from dotenv import load_dotenv
except ImportError:
    load_dotenv = None


SYSTEM_PROMPT = (
    "You are a simulated patient. "
    "Act realistically based on your internal training. "
    "Ensure contextual realism. "
    "Avoid overly detailed or formal speech. "
    "Keep natural speaking style (e.g., short answers, hesitations, casual expressions). "
    "Do not mention you are an AI."
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Chat with this local persona adapter.")
    parser.add_argument("--base-model-id", default="meta-llama/Meta-Llama-3-8B-Instruct")
    parser.add_argument("--adapter-path", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--hf-token-env", default="HF_TOKEN")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--top-p", type=float, default=0.9)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    repo_root = Path(__file__).resolve().parents[2]
    if load_dotenv is not None:
        load_dotenv(repo_root / ".env")
    hf_token = os.getenv(args.hf_token_env) if args.hf_token_env else None

    tokenizer = AutoTokenizer.from_pretrained(args.base_model_id, token=hf_token)
    tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer.padding_side = "left"

    base_model = AutoModelForCausalLM.from_pretrained(
        args.base_model_id,
        torch_dtype=torch.float16,
        device_map="auto",
        token=hf_token,
    )

    print(f"Loading adapter from {args.adapter_path}...")
    model = PeftModel.from_pretrained(base_model, str(args.adapter_path))
    model.eval()

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    terminators = [tokenizer.eos_token_id]
    eot_id = tokenizer.convert_tokens_to_ids("<|eot_id|>")
    if isinstance(eot_id, int) and eot_id >= 0 and eot_id not in terminators:
        terminators.append(eot_id)

    print("--- Patient loaded. Type 'quit' to exit. ---")
    while True:
        user_input = input("Doctor: ")
        if user_input.lower() == "quit":
            break

        messages.append({"role": "user", "content": user_input})
        inputs = tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True,
        ).to(model.device)

        with torch.inference_mode():
            outputs = model.generate(
                input_ids=inputs.input_ids,
                attention_mask=inputs.attention_mask,
                max_new_tokens=args.max_new_tokens,
                eos_token_id=terminators,
                pad_token_id=tokenizer.eos_token_id,
                do_sample=True,
                temperature=args.temperature,
                top_p=args.top_p,
            )

        response_tokens = outputs[0][inputs.input_ids.shape[-1]:]
        assistant_text = tokenizer.decode(response_tokens, skip_special_tokens=True).strip()
        print(f"Patient: {assistant_text}")
        messages.append({"role": "assistant", "content": assistant_text})


if __name__ == "__main__":
    main()
