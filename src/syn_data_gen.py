#!/usr/bin/env python3
"""Generate synthetic single-turn training data for persona adapters.

This script is safe for public release: API keys are read from environment
variables, local paths are CLI arguments, and generated records use the same
``conversation`` JSONL schema consumed by ``train_patient.py``.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

try:
    from dotenv import load_dotenv
except ImportError:  # Optional convenience dependency.
    load_dotenv = None


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DICTIONARY_PATH = REPO_ROOT / "personas-information" / "dictionary_patients.jsonl"
DEFAULT_PERSONA_DIR = REPO_ROOT / "personas-information" / "persona_profiles"
DEFAULT_BUCKET_DIR = REPO_ROOT / "data" / "generation_buckets"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "outputs" / "synthetic-training-data"
DEFAULT_MODEL_ID = "gemini-3-pro-preview"
DEFAULT_PERSONAS = [
    "aisha",
    "alex",
    "amara",
    "amir",
    "carlos",
    "daniel",
    "elena",
    "emma",
    "ethan",
    "gabriel",
    "james",
    "javier",
    "laura",
    "linda",
    "marco",
    "maria",
    "maya",
    "noah",
    "priya",
    "sofia",
]


class RateLimiter:
    """Simple proactive rate limiter for provider-side RPM limits."""

    def __init__(self, requests_per_minute: float) -> None:
        self.interval = 0.0 if requests_per_minute <= 0 else 60.0 / requests_per_minute
        self.last_call = 0.0

    def wait(self) -> None:
        if self.interval <= 0:
            return
        elapsed = time.time() - self.last_call
        if elapsed < self.interval:
            sleep_time = self.interval - elapsed
            print(f"  [rate limit] sleeping for {sleep_time:.2f}s")
            time.sleep(sleep_time)
        self.last_call = time.time()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate synthetic training JSONL for simulated patient personas.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--personas",
        nargs="+",
        default=None,
        help="Persona names to generate. Defaults to dictionary order, or the built-in persona list.",
    )
    parser.add_argument(
        "--persona-dir",
        type=Path,
        default=DEFAULT_PERSONA_DIR,
        help="Directory containing one <persona>.txt file per persona.",
    )
    parser.add_argument(
        "--bucket-dir",
        type=Path,
        default=DEFAULT_BUCKET_DIR,
        help="Directory containing buckets_<persona>.json files.",
    )
    parser.add_argument(
        "--dictionary-path",
        type=Path,
        default=DEFAULT_DICTIONARY_PATH,
        help="Optional persona dictionary used to determine default generation order.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory where generated JSONL files are written.",
    )
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID, help="Gemini model identifier.")
    parser.add_argument(
        "--api-key-env",
        default="GOOGLE_API_KEY",
        help="Environment variable containing the Gemini/Google Generative AI key.",
    )
    parser.add_argument(
        "--fallback-api-key-env",
        default="GEMINI_API_KEY",
        help="Fallback environment variable checked if --api-key-env is empty.",
    )
    parser.add_argument(
        "--env-file",
        type=Path,
        default=REPO_ROOT / ".env",
        help="Optional .env file to load before reading API-key variables.",
    )
    parser.add_argument("--target-total", type=int, default=1000, help="Value used in output filenames.")
    parser.add_argument("--examples-per-request", type=int, default=8, help="Requested examples per Gemini call.")
    parser.add_argument("--requests-per-minute", type=float, default=10.0, help="Client-side RPM throttle.")
    parser.add_argument("--max-retries", type=int, default=5, help="Retries per generation request.")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--max-output-tokens", type=int, default=4096)
    parser.add_argument(
        "--output-filename-template",
        default="{persona}_training_data_{target_total}_{model_id}.jsonl",
        help="Template variables: persona, target_total, model_id.",
    )
    parser.add_argument("--overwrite", action="store_true", help="Overwrite output files instead of appending.")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Load inputs and print one prompt without calling the model.",
    )
    return parser.parse_args()


def normalise_persona_name(name: str) -> str:
    return name.strip().lower().replace(" ", "_")


def display_persona_name(name: str) -> str:
    return name.replace("_", " ").title()


def safe_filename_part(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("_")
    return cleaned or "model"


def load_persona_names(dictionary_path: Path, explicit_personas: list[str] | None) -> list[str]:
    if explicit_personas:
        return [normalise_persona_name(name) for name in explicit_personas]

    if dictionary_path.exists():
        records: list[tuple[int, str]] = []
        with dictionary_path.open("r", encoding="utf-8") as f:
            for line_number, line in enumerate(f, start=1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSON in {dictionary_path} at line {line_number}") from exc
                patient_name = row.get("patient_name")
                if not patient_name:
                    continue
                patient_id = int(row.get("patient_id", len(records)))
                records.append((patient_id, normalise_persona_name(str(patient_name))))
        if records:
            return [name for _, name in sorted(records)]

    return DEFAULT_PERSONAS


def load_context(filepath: Path) -> tuple[str, str]:
    if not filepath.exists():
        raise FileNotFoundError(f"Persona profile file not found: {filepath}")

    content = filepath.read_text(encoding="utf-8")
    if "[FEW_SHOT_EXAMPLES]" not in content:
        return content.strip(), ""

    profile, examples = content.split("[FEW_SHOT_EXAMPLES]", maxsplit=1)
    profile = profile.replace("[PERSONA_PROFILE]", "").strip()
    return profile, examples.strip()


def load_buckets(filepath: Path, persona: str) -> list[dict[str, Any]]:
    if not filepath.exists():
        raise FileNotFoundError(
            f"Bucket file not found for {persona}: {filepath}. "
            "Pass --bucket-dir or create buckets_<persona>.json files."
        )

    try:
        buckets = json.loads(filepath.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Bucket file contains invalid JSON: {filepath}") from exc

    if not isinstance(buckets, list):
        raise ValueError(f"Bucket file must contain a JSON list: {filepath}")

    valid_buckets: list[dict[str, Any]] = []
    for index, bucket in enumerate(buckets, start=1):
        if not isinstance(bucket, dict):
            raise ValueError(f"Bucket {index} in {filepath} is not an object")
        if "instruction" not in bucket:
            raise ValueError(f"Bucket {index} in {filepath} is missing an 'instruction' field")
        count = int(bucket.get("count", 0))
        if count <= 0:
            print(f"  [skip] bucket {index} for {persona} has count={count}")
            continue
        valid_buckets.append({**bucket, "count": count})

    return valid_buckets


def build_prompt(
    *,
    persona: str,
    topic_instruction: str,
    profile: str,
    examples: str,
    examples_per_request: int,
) -> str:
    persona_display = display_persona_name(persona)
    examples_block = examples if examples else "No few-shot examples were supplied for this persona."

    return f"""
You are an experienced therapist and dataset author creating training data for a simulated patient persona.
Generate {examples_per_request} NEW single-turn training examples for the patient persona named {persona_display}.

--- PATIENT PROFILE ---
{profile}

--- REFERENCE CONVERSATIONS TO MIMIC IN TONE AND LENGTH ---
{examples_block}

--- CURRENT TOPIC ---
{topic_instruction}

Patient simulation guidelines:
- Patient responses must reflect only the symptoms, severity, age, gender, and background described in the profile.
- Keep the speaking style natural and consistent with the profile, including hesitations or short answers when appropriate.
- Include contextual details only when they are supported by the profile or the reference conversations.
- Avoid overly detailed or formal speech unless the profile suggests it.

Therapist behavior guidelines:
- Ask open-ended, non-judgmental questions.
- Avoid leading questions, diagnosis labels, scale names, and intensity words such as "a lot" or "very".
- Keep topic continuity with concrete follow-up questions rather than abrupt topic changes.
- Do not reference a private profile detail until the patient has naturally introduced it.
- Avoid therapist summaries that expect agreement; reflect and explore instead.

Critical rules:
- Each object must contain exactly one therapist question and one patient response.
- Each example must make sense on its own without previous conversation context.
- Do not include system messages, diagnosis labels, private notes, markdown fences, or commentary.
- Return valid JSON only.

Output format:
[
  {{
    "conversation": [
      {{"role": "user", "content": "Therapist question"}},
      {{"role": "assistant", "content": "Patient response"}}
    ]
  }}
]
""".strip()


def extract_json_array(text: str) -> list[Any]:
    cleaned = text.replace("```json", "").replace("```", "").strip()
    start_index = cleaned.find("[")
    end_index = cleaned.rfind("]")
    if start_index == -1 or end_index == -1 or end_index < start_index:
        raise json.JSONDecodeError("Could not find a JSON array in model response", cleaned, 0)
    parsed = json.loads(cleaned[start_index : end_index + 1])
    if not isinstance(parsed, list):
        raise ValueError("Model response JSON is not a list")
    return parsed


def normalise_record(entry: Any, persona: str) -> dict[str, Any] | None:
    if not isinstance(entry, dict):
        return None

    if "conversation" in entry or "messages" in entry:
        raw_messages = entry.get("conversation", entry.get("messages"))
    else:
        question = entry.get("therapist_question") or entry.get("question")
        answer = entry.get("patient_response") or entry.get("response") or entry.get("answer")
        raw_messages = [
            {"role": "user", "content": question},
            {"role": "assistant", "content": answer},
        ]

    if not isinstance(raw_messages, list):
        return None

    user_aliases = {"user", "human", "therapist", "interviewer", "clinician"}
    assistant_aliases = {"assistant", "patient", "model", normalise_persona_name(persona)}

    first_user: dict[str, str] | None = None
    for message in raw_messages:
        if not isinstance(message, dict):
            continue
        content = message.get("content") or message.get("message") or message.get("text")
        if not isinstance(content, str) or not content.strip():
            continue
        role = normalise_persona_name(str(message.get("role", "")))
        normalised_message = {"role": "assistant", "content": content.strip()}
        if role in user_aliases:
            normalised_message["role"] = "user"
        elif role in assistant_aliases:
            normalised_message["role"] = "assistant"
        elif role == "system":
            continue
        else:
            continue

        if normalised_message["role"] == "user" and first_user is None:
            first_user = normalised_message
        elif normalised_message["role"] == "assistant" and first_user is not None:
            return {"conversation": [first_user, normalised_message]}

    return None


def normalise_records(raw_records: list[Any], persona: str, limit: int) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for entry in raw_records:
        record = normalise_record(entry, persona)
        if record is not None:
            records.append(record)
        if len(records) >= limit:
            break
    return records


def generate_records_with_retry(
    *,
    model: Any,
    exceptions_module: Any,
    limiter: RateLimiter,
    prompt: str,
    generation_config: dict[str, Any],
    persona: str,
    expected_count: int,
    max_retries: int,
) -> list[dict[str, Any]]:
    for attempt in range(max_retries):
        try:
            limiter.wait()
            response = model.generate_content(prompt, generation_config=generation_config)
            response_text = getattr(response, "text", "")
            if not response_text:
                raise ValueError("Model returned an empty text response")
            raw_records = extract_json_array(response_text)
            records = normalise_records(raw_records, persona, expected_count)
            if records:
                return records
            print("  [!] Parsed JSON, but no valid conversation records were found. Retrying...")
        except exceptions_module.ResourceExhausted:
            wait_time = 60 * (2**attempt)
            print(f"  [!] Rate limit hit. Cooling down for {wait_time:.1f}s...")
            time.sleep(wait_time)
        except (json.JSONDecodeError, ValueError) as exc:
            print(f"  [!] Could not parse a valid JSON batch: {exc}. Retrying...")
        except Exception as exc:  # Provider/network errors are retried as best effort.
            print(f"  [!] Generation error: {exc}. Retrying...")

    print("  [!!] Failed after max retries. Moving to the next bucket.")
    return []


def make_output_path(args: argparse.Namespace, persona: str) -> Path:
    filename = args.output_filename_template.format(
        persona=persona,
        target_total=args.target_total,
        model_id=safe_filename_part(args.model_id),
    )
    return args.output_dir.expanduser().resolve() / filename


def main() -> int:
    args = parse_args()

    if args.examples_per_request <= 0:
        raise ValueError("--examples-per-request must be positive")
    if args.max_retries <= 0:
        raise ValueError("--max-retries must be positive")

    if load_dotenv is not None and args.env_file:
        load_dotenv(args.env_file.expanduser())

    persona_dir = args.persona_dir.expanduser().resolve()
    bucket_dir = args.bucket_dir.expanduser().resolve()
    dictionary_path = args.dictionary_path.expanduser().resolve()
    args.output_dir = args.output_dir.expanduser().resolve()

    personas = load_persona_names(dictionary_path, args.personas)
    generation_config = {
        "temperature": args.temperature,
        "top_p": args.top_p,
        "max_output_tokens": args.max_output_tokens,
    }

    if args.dry_run:
        persona = personas[0]
        profile, examples = load_context(persona_dir / f"{persona}.txt")
        buckets = load_buckets(bucket_dir / f"buckets_{persona}.json", persona)
        if not buckets:
            raise ValueError(f"No generation buckets found for {persona}")
        print(
            build_prompt(
                persona=persona,
                topic_instruction=str(buckets[0]["instruction"]),
                profile=profile,
                examples=examples,
                examples_per_request=min(args.examples_per_request, buckets[0]["count"]),
            )
        )
        return 0

    api_key = os.getenv(args.api_key_env)
    if not api_key and args.fallback_api_key_env:
        api_key = os.getenv(args.fallback_api_key_env)
    if not api_key:
        raise RuntimeError(
            f"No Gemini API key found. Set {args.api_key_env}"
            + (f" or {args.fallback_api_key_env}" if args.fallback_api_key_env else "")
            + ", or pass --api-key-env with the variable name to use."
        )

    import google.generativeai as genai
    from google.api_core import exceptions

    genai.configure(api_key=api_key)
    model = genai.GenerativeModel(args.model_id)
    limiter = RateLimiter(args.requests_per_minute)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    total = 0
    for persona in personas:
        print(f"Generating persona: {persona}")
        profile, examples = load_context(persona_dir / f"{persona}.txt")
        buckets = load_buckets(bucket_dir / f"buckets_{persona}.json", persona)
        output_path = make_output_path(args, persona)
        mode = "w" if args.overwrite else "a"

        with output_path.open(mode, encoding="utf-8") as output_file:
            print(f"Writing to {output_path}")
            for bucket in buckets:
                bucket_topic = bucket.get("topic", "untitled")
                target_count = int(bucket["count"])
                generated_in_bucket = 0
                print(f"\n--- Processing bucket: {bucket_topic} ({target_count} examples) ---")

                while generated_in_bucket < target_count:
                    requested = min(args.examples_per_request, target_count - generated_in_bucket)
                    prompt = build_prompt(
                        persona=persona,
                        topic_instruction=str(bucket["instruction"]),
                        profile=profile,
                        examples=examples,
                        examples_per_request=requested,
                    )
                    records = generate_records_with_retry(
                        model=model,
                        exceptions_module=exceptions,
                        limiter=limiter,
                        prompt=prompt,
                        generation_config=generation_config,
                        persona=persona,
                        expected_count=requested,
                        max_retries=args.max_retries,
                    )
                    if not records:
                        break

                    for record in records:
                        json.dump(record, output_file, ensure_ascii=False)
                        output_file.write("\n")
                        generated_in_bucket += 1
                        total += 1
                    output_file.flush()
                    print(f"  > saved {generated_in_bucket}/{target_count} for this bucket; total={total}")
                    time.sleep(1)

    print(f"Generation complete. Wrote {total} records.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
