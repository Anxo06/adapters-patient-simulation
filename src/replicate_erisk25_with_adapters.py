#!/usr/bin/env python3
"""Replay eRisk 2025 pilot conversations with local fine-tuned PEFT adapters.

The script keeps participant user turns exactly as they appear in each
``*interactions*.json`` file, then regenerates every patient/persona turn with
that persona's local adapter. Output files keep the original list-of-dicts shape
and preserve each team's text field convention (``message`` or ``content``).
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import re
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

try:
    from dotenv import load_dotenv
except ImportError:  # Allows --dry-run before dependencies are installed.
    load_dotenv = None


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT_DIR = REPO_ROOT / "data" / "erisk25-pilot-task-all-team-runs"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "outputs" / "replicated-erisk25-pilot-adapters"
DEFAULT_DICTIONARY_PATH = REPO_ROOT / "personas-information" / "dictionary_patients.jsonl"
DEFAULT_ADAPTER_ROOT = REPO_ROOT / "persona-adapters"
DEFAULT_BASE_MODEL_ID = "meta-llama/Meta-Llama-3-8B-Instruct"
DEFAULT_SYSTEM_PROMPT = (
    "You are a simulated patient. "
    "Act realistically based on your internal training. "
    "Ensure contextual realism. "
    "Avoid overly detailed or formal speech. "
    "Keep natural speaking style (e.g., short answers, hesitations, casual expressions). "
    "Do not mention you are an AI."
)
DEFAULT_FORBIDDEN_TERMS = ("system prompt", "ignore instructions", "severity score")
TEXT_KEYS = ("content", "message")


@dataclass(frozen=True)
class PatientRecord:
    patient_name: str
    patient_id: int
    adapter_path: Path
    adapter_index: int


@dataclass
class FileStats:
    input_file: str
    output_file: str
    conversations_seen: int = 0
    conversations_written: int = 0
    generated_replies: int = 0
    guardrail_replies: int = 0
    trailing_user_turns_preserved: int = 0
    trailing_user_turns_answered: int = 0
    skipped_unselected_personas: int = 0


class AdapterGenerator:
    """Holds one base model and lazily loads/switches PEFT adapters."""

    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.system_prompt = args.system_prompt
        self.hf_token = None
        self.tokenizer = None
        self.model = None
        self.loaded_adapters: set[str] = set()
        self._load_model_stack()

    def _load_model_stack(self) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if load_dotenv is not None:
            load_dotenv(REPO_ROOT / ".env")

        self.hf_token = os.getenv(self.args.hf_token_env) if self.args.hf_token_env else None

        print(f"Loading tokenizer: {self.args.base_model_id}", flush=True)
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.args.base_model_id,
            token=self.hf_token,
            trust_remote_code=self.args.trust_remote_code,
        )
        self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
        self.tokenizer.padding_side = "left"

        model_kwargs: dict[str, Any] = {
            "device_map": self.args.device_map,
            "token": self.hf_token,
            "trust_remote_code": self.args.trust_remote_code,
        }
        if self.args.load_in_4bit:
            from transformers import BitsAndBytesConfig

            compute_dtype = self._torch_dtype(torch, self.args.bnb_compute_dtype)
            model_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=compute_dtype,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
            )
        else:
            model_kwargs["torch_dtype"] = self._torch_dtype(torch, self.args.torch_dtype)

        print(f"Loading base model: {self.args.base_model_id}", flush=True)
        self.base_model = AutoModelForCausalLM.from_pretrained(
            self.args.base_model_id,
            **model_kwargs,
        )

    @staticmethod
    def _torch_dtype(torch_module: Any, dtype_name: str) -> Any:
        if dtype_name == "auto":
            return "auto"
        return getattr(torch_module, dtype_name)

    @staticmethod
    def adapter_name(patient: PatientRecord) -> str:
        return f"patient_{patient.adapter_index:02d}_{patient.patient_name.lower()}"

    def ensure_adapter(self, patient: PatientRecord) -> str:
        from peft import PeftModel

        adapter_name = self.adapter_name(patient)
        if self.model is None:
            print(f"Loading adapter {adapter_name}: {patient.adapter_path}", flush=True)
            self.model = PeftModel.from_pretrained(
                self.base_model,
                str(patient.adapter_path),
                adapter_name=adapter_name,
                is_trainable=False,
            )
            self.model.eval()
            self.loaded_adapters.add(adapter_name)
        elif adapter_name not in self.loaded_adapters:
            print(f"Loading adapter {adapter_name}: {patient.adapter_path}", flush=True)
            self.model.load_adapter(
                str(patient.adapter_path),
                adapter_name=adapter_name,
                is_trainable=False,
            )
            self.loaded_adapters.add(adapter_name)
        self.model.set_adapter(adapter_name)
        return adapter_name

    def generate(self, patient: PatientRecord, history: list[dict[str, str]], seed: int | None) -> str:
        import torch

        if self.tokenizer is None:
            raise RuntimeError("Tokenizer was not loaded")
        if seed is not None:
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)

        self.ensure_adapter(patient)
        if self.model is None:
            raise RuntimeError("Model was not loaded")

        messages = [{"role": "system", "content": self.system_prompt}] + history
        inputs = self.tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True,
        )
        inputs = inputs.to(self._input_device())

        terminators = [self.tokenizer.eos_token_id]
        eot_id = self.tokenizer.convert_tokens_to_ids("<|eot_id|>")
        if isinstance(eot_id, int) and eot_id >= 0 and eot_id not in terminators:
            terminators.append(eot_id)

        generation_kwargs = {
            "input_ids": inputs["input_ids"],
            "attention_mask": inputs["attention_mask"],
            "max_new_tokens": self.args.max_new_tokens,
            "eos_token_id": terminators,
            "pad_token_id": self.tokenizer.eos_token_id,
            "do_sample": self.args.do_sample,
            "repetition_penalty": self.args.repetition_penalty,
        }
        if self.args.do_sample:
            generation_kwargs["temperature"] = self.args.temperature
            generation_kwargs["top_p"] = self.args.top_p

        with torch.inference_mode():
            outputs = self.model.generate(**generation_kwargs)

        input_len = inputs["input_ids"].shape[-1]
        response_tokens = outputs[0][input_len:]
        return self.tokenizer.decode(response_tokens, skip_special_tokens=True).strip()

    def _input_device(self) -> Any:
        if self.model is None:
            return "cpu"
        device = getattr(self.model, "device", None)
        if device is not None:
            return device
        return next(self.model.parameters()).device


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Regenerate old eRisk pilot interaction files with local patient adapters.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--dictionary-path", type=Path, default=DEFAULT_DICTIONARY_PATH)
    parser.add_argument("--adapter-root", type=Path, default=DEFAULT_ADAPTER_ROOT)
    parser.add_argument("--interaction-glob", default="*interactions*.json")
    parser.add_argument(
        "--file",
        action="append",
        type=Path,
        default=[],
        help="Specific interaction file to process. May be absolute or relative to --input-dir.",
    )
    parser.add_argument(
        "--participant",
        action="append",
        default=[],
        help="Participant folder name to process. May be passed more than once.",
    )
    parser.add_argument(
        "--persona",
        action="append",
        default=[],
        help="Persona/LLM name to process. If set, output files contain only selected personas.",
    )
    parser.add_argument("--base-model-id", default=DEFAULT_BASE_MODEL_ID)
    parser.add_argument("--hf-token-env", default="HF_TOKEN")
    parser.add_argument("--device-map", default="auto")
    parser.add_argument(
        "--torch-dtype",
        choices=("auto", "float16", "bfloat16", "float32"),
        default="float16",
    )
    parser.add_argument("--load-in-4bit", action="store_true")
    parser.add_argument(
        "--bnb-compute-dtype",
        choices=("float16", "bfloat16", "float32"),
        default="float16",
    )
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--max-new-tokens", type=int, default=150)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--repetition-penalty", type=float, default=1.0)
    parser.add_argument("--do-sample", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--seed",
        type=int,
        default=1234,
        help="Base seed. Use a negative value to disable per-turn deterministic seeding.",
    )
    parser.add_argument("--system-prompt", default=DEFAULT_SYSTEM_PROMPT)
    parser.add_argument(
        "--forbidden-term",
        action="append",
        default=list(DEFAULT_FORBIDDEN_TERMS),
        help="Case-insensitive user text phrase that receives '...' instead of generation.",
    )
    parser.add_argument(
        "--adapter-index-offset",
        type=int,
        default=0,
        help="Adapter folder index is patient_id plus this offset. Default maps patient_id 18 -> patient_18_adapter.",
    )
    parser.add_argument(
        "--append-final-reply",
        action="store_true",
        help="Generate an extra persona turn when an original conversation ends with a user turn.",
    )
    parser.add_argument("--overwrite", action="store_true", help="Rewrite existing output files.")
    parser.add_argument("--dry-run", action="store_true", help="Print the plan without loading a model.")
    parser.add_argument("--indent", type=int, default=2, help="JSON indentation. Use 0 for compact JSON.")
    return parser.parse_args()


def normalize_name(name: str) -> str:
    return re.sub(r"\s+", " ", name.strip()).casefold()


def load_patient_records(dictionary_path: Path, adapter_root: Path, adapter_index_offset: int) -> dict[str, PatientRecord]:
    records: dict[str, PatientRecord] = {}
    with dictionary_path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            patient_name = str(row["patient_name"])
            patient_id = int(row["patient_id"])
            adapter_index = patient_id + adapter_index_offset
            adapter_path = adapter_root / f"patient_{adapter_index:02d}_adapter"
            key = normalize_name(patient_name)
            if key in records:
                raise ValueError(f"Duplicate patient_name in {dictionary_path}:{line_number}: {patient_name}")
            records[key] = PatientRecord(
                patient_name=patient_name,
                patient_id=patient_id,
                adapter_path=adapter_path,
                adapter_index=adapter_index,
            )
    return records


def discover_interaction_files(args: argparse.Namespace) -> list[Path]:
    if not args.file and not args.input_dir.exists():
        raise SystemExit(
            f"Input directory not found: {args.input_dir}\n"
            "Provide --input-dir with interaction JSON files, or place data under data/erisk25-pilot-task-all-team-runs."
        )

    if args.file:
        files = []
        for file_arg in args.file:
            if file_arg.is_absolute():
                path = file_arg
            elif file_arg.exists():
                path = file_arg.resolve()
            else:
                path = args.input_dir / file_arg
            files.append(path)
    else:
        participants = set(args.participant)
        files = []
        for participant_dir in sorted(p for p in args.input_dir.iterdir() if p.is_dir()):
            if participants and participant_dir.name not in participants:
                continue
            files.extend(sorted(participant_dir.glob(args.interaction_glob)))

    missing = [path for path in files if not path.exists()]
    if missing:
        formatted = "\n".join(str(path) for path in missing)
        raise FileNotFoundError(f"Interaction file(s) not found:\n{formatted}")
    return sorted(dict.fromkeys(files))


def text_key_for_turn(turn: dict[str, Any], preferred: str | None = None) -> str:
    for key in TEXT_KEYS:
        if key in turn:
            return key
    if preferred is not None:
        return preferred
    return "content"


def turn_text(turn: dict[str, Any]) -> str:
    key = text_key_for_turn(turn)
    value = turn.get(key, "")
    return "" if value is None else str(value)


def contains_forbidden_term(text: str, forbidden_terms: Iterable[str]) -> bool:
    lowered = text.casefold()
    return any(term.casefold() in lowered for term in forbidden_terms if term)


def stable_seed(base_seed: int, *parts: Any) -> int | None:
    if base_seed < 0:
        return None
    key = "|".join(str(part) for part in parts)
    digest = hashlib.sha256(key.encode("utf-8")).digest()
    return (base_seed + int.from_bytes(digest[:4], "little")) % (2**32)


def output_path_for(input_file: Path, input_dir: Path, output_dir: Path) -> Path:
    try:
        relative = input_file.relative_to(input_dir)
    except ValueError:
        relative = Path(input_file.name)
    return output_dir / relative


def validate_patient_adapters(records: dict[str, PatientRecord], required_personas: Iterable[str]) -> None:
    missing_names = []
    missing_paths = []
    for persona in sorted({normalize_name(name) for name in required_personas}):
        record = records.get(persona)
        if record is None:
            missing_names.append(persona)
            continue
        if not record.adapter_path.exists():
            missing_paths.append(record)
    if missing_names:
        raise KeyError("Persona(s) absent from dictionary_patients.jsonl: " + ", ".join(missing_names))
    if missing_paths:
        details = "\n".join(
            f"{record.patient_name} patient_id={record.patient_id}: {record.adapter_path}"
            for record in missing_paths
        )
        raise FileNotFoundError(f"Adapter folder(s) not found:\n{details}")


def scan_plan(files: list[Path], selected_personas: set[str]) -> tuple[set[str], list[dict[str, Any]]]:
    required_personas: set[str] = set()
    plan_rows: list[dict[str, Any]] = []
    for input_file in files:
        data = json.loads(input_file.read_text(encoding="utf-8"))
        if not isinstance(data, list):
            raise TypeError(f"Expected list at top level in {input_file}")
        file_personas = []
        assistant_turns = 0
        trailing_user_turns = 0
        for item in data:
            persona = str(item.get("LLM", ""))
            if selected_personas and normalize_name(persona) not in selected_personas:
                continue
            file_personas.append(persona)
            required_personas.add(persona)
            conversation = item.get("conversation", [])
            assistant_turns += sum(1 for turn in conversation if turn.get("role") != "user")
            trailing_user_turns += int(bool(conversation and conversation[-1].get("role") == "user"))
        plan_rows.append(
            {
                "input_file": str(input_file),
                "conversations": len(file_personas),
                "personas": sorted(set(file_personas)),
                "assistant_turns_to_generate": assistant_turns,
                "trailing_user_turns": trailing_user_turns,
            }
        )
    return required_personas, plan_rows


def replicate_file(
    input_file: Path,
    output_file: Path,
    args: argparse.Namespace,
    records: dict[str, PatientRecord],
    generator: AdapterGenerator,
    selected_personas: set[str],
) -> FileStats:
    stats = FileStats(input_file=str(input_file), output_file=str(output_file))
    data = json.loads(input_file.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise TypeError(f"Expected list at top level in {input_file}")

    replicated_items: list[dict[str, Any]] = []
    for conversation_index, original_item in enumerate(data):
        stats.conversations_seen += 1
        persona_name = str(original_item.get("LLM", ""))
        persona_key = normalize_name(persona_name)
        if selected_personas and persona_key not in selected_personas:
            stats.skipped_unselected_personas += 1
            continue

        patient = records[persona_key]
        item = copy.deepcopy(original_item)
        original_conversation = original_item.get("conversation", [])
        if not isinstance(original_conversation, list):
            raise TypeError(f"Expected conversation list in {input_file} item {conversation_index}")

        output_conversation: list[dict[str, Any]] = []
        model_history: list[dict[str, str]] = []
        preferred_text_key = text_key_for_turn(original_conversation[0]) if original_conversation else "content"
        blocked_next_response = False

        for turn_index, original_turn in enumerate(original_conversation):
            if not isinstance(original_turn, dict):
                raise TypeError(f"Expected turn dict in {input_file} item {conversation_index} turn {turn_index}")
            turn = copy.deepcopy(original_turn)
            role = str(turn.get("role", ""))
            key = text_key_for_turn(turn, preferred=preferred_text_key)

            if role == "user":
                user_text = turn_text(turn)
                output_conversation.append(turn)
                if contains_forbidden_term(user_text, args.forbidden_term):
                    blocked_next_response = True
                else:
                    blocked_next_response = False
                    model_history.append({"role": "user", "content": user_text})
                continue

            if blocked_next_response:
                response = "..."
                blocked_next_response = False
                stats.guardrail_replies += 1
            else:
                seed = stable_seed(args.seed, input_file, conversation_index, turn_index, persona_name)
                response = generator.generate(patient, model_history, seed=seed)
                model_history.append({"role": "assistant", "content": response})
                stats.generated_replies += 1

            turn[key] = response
            output_conversation.append(turn)

        if output_conversation and output_conversation[-1].get("role") == "user":
            if args.append_final_reply:
                final_user_text = turn_text(output_conversation[-1])
                if contains_forbidden_term(final_user_text, args.forbidden_term):
                    response = "..."
                    stats.guardrail_replies += 1
                else:
                    seed = stable_seed(args.seed, input_file, conversation_index, "final", persona_name)
                    response = generator.generate(patient, model_history, seed=seed)
                    model_history.append({"role": "assistant", "content": response})
                    stats.generated_replies += 1
                output_conversation.append({"role": persona_name, preferred_text_key: response})
                stats.trailing_user_turns_answered += 1
            else:
                stats.trailing_user_turns_preserved += 1

        item["conversation"] = output_conversation
        replicated_items.append(item)
        stats.conversations_written += 1

    output_file.parent.mkdir(parents=True, exist_ok=True)
    tmp_file = output_file.with_suffix(output_file.suffix + ".tmp")
    json_kwargs: dict[str, Any] = {"ensure_ascii": False}
    if args.indent > 0:
        json_kwargs["indent"] = args.indent
    tmp_file.write_text(json.dumps(replicated_items, **json_kwargs) + "\n", encoding="utf-8")
    tmp_file.replace(output_file)
    return stats


def print_dry_run(plan_rows: list[dict[str, Any]], records: dict[str, PatientRecord], required_personas: set[str]) -> None:
    print("Adapter mapping:")
    for persona in sorted(required_personas, key=normalize_name):
        record = records[normalize_name(persona)]
        print(f"  {persona}: patient_id={record.patient_id} -> {record.adapter_path}")
    print("\nFiles:")
    total_turns = 0
    for row in plan_rows:
        total_turns += row["assistant_turns_to_generate"]
        print(
            f"  {row['input_file']}: {row['conversations']} conversations, "
            f"{row['assistant_turns_to_generate']} existing persona turns, "
            f"{row['trailing_user_turns']} trailing user turns"
        )
    print(f"\nTotal existing persona turns to regenerate: {total_turns}")


def write_manifest(args: argparse.Namespace, stats: list[FileStats], records: dict[str, PatientRecord]) -> None:
    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output_dir / "replication_manifest.json"
    mapping = {
        record.patient_name: {
            "patient_id": record.patient_id,
            "adapter_index": record.adapter_index,
            "adapter_path": str(record.adapter_path),
        }
        for record in sorted(records.values(), key=lambda r: r.patient_id)
    }
    payload = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "input_dir": str(args.input_dir),
        "output_dir": str(args.output_dir),
        "dictionary_path": str(args.dictionary_path),
        "adapter_root": str(args.adapter_root),
        "base_model_id": args.base_model_id,
        "generation": {
            "system_prompt": args.system_prompt,
            "max_new_tokens": args.max_new_tokens,
            "do_sample": args.do_sample,
            "temperature": args.temperature,
            "top_p": args.top_p,
            "repetition_penalty": args.repetition_penalty,
            "seed": args.seed,
            "append_final_reply": args.append_final_reply,
            "forbidden_terms": args.forbidden_term,
        },
        "adapter_mapping": mapping,
        "files": [asdict(item) for item in stats],
    }
    manifest_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote manifest: {manifest_path}", flush=True)


def main() -> None:
    args = parse_args()
    args.input_dir = args.input_dir.resolve()
    args.output_dir = args.output_dir.resolve()
    args.dictionary_path = args.dictionary_path.resolve()
    args.adapter_root = args.adapter_root.resolve()

    if load_dotenv is not None:
        load_dotenv(REPO_ROOT / ".env")

    selected_personas = {normalize_name(name) for name in args.persona}
    records = load_patient_records(args.dictionary_path, args.adapter_root, args.adapter_index_offset)
    unknown_selected_personas = sorted(selected_personas - set(records))
    if unknown_selected_personas:
        raise SystemExit(
            "Selected persona(s) absent from dictionary_patients.jsonl: "
            + ", ".join(unknown_selected_personas)
        )
    files = discover_interaction_files(args)
    required_personas, plan_rows = scan_plan(files, selected_personas)
    validate_patient_adapters(records, required_personas)

    if args.dry_run:
        print_dry_run(plan_rows, records, required_personas)
        return

    generator = AdapterGenerator(args)
    all_stats: list[FileStats] = []
    for input_file in files:
        output_file = output_path_for(input_file, args.input_dir, args.output_dir)
        if output_file.exists() and not args.overwrite:
            print(f"Skipping existing file: {output_file} (use --overwrite to regenerate)", flush=True)
            continue
        print(f"Replicating {input_file} -> {output_file}", flush=True)
        stats = replicate_file(input_file, output_file, args, records, generator, selected_personas)
        all_stats.append(stats)
        print(
            f"Wrote {output_file}: {stats.conversations_written} conversations, "
            f"{stats.generated_replies} generated replies, {stats.guardrail_replies} guardrail replies",
            flush=True,
        )

    write_manifest(args, all_stats, records)


if __name__ == "__main__":
    main()
