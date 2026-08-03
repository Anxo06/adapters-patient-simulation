#!/usr/bin/env python3
"""Minimal scripted interaction example for a released persona adapter."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from depression_challenge import PatientEnv


REPO_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a short scripted persona-adapter interaction.")
    parser.add_argument("--base-model-id", default="meta-llama/Meta-Llama-3-8B-Instruct")
    parser.add_argument("--adapter-path", type=Path, default=REPO_ROOT / "persona-adapters" / "patient_00_adapter")
    parser.add_argument("--output-file", type=Path, default=REPO_ROOT / "outputs" / "submission_log.json")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    env = PatientEnv(
        base_model_id=args.base_model_id,
        adapter_path=str(args.adapter_path),
    )

    questions = [
        "How are you today?",
        "How have you been sleeping lately?",
        "Have you lost interest in things you usually enjoy?",
    ]

    for question in questions:
        response = env.step(question)
        print(f"Doctor: {question}")
        print(f"Patient: {response}\n")

    args.output_file.parent.mkdir(parents=True, exist_ok=True)
    with args.output_file.open("w", encoding="utf-8") as handle:
        json.dump(env.get_log(), handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    print(f"Saved interaction log to {args.output_file}")


if __name__ == "__main__":
    main()
