import torch
import os
from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv(Path(__file__).parent.parent / '.env')

class PatientEnv:
    def __init__(self, base_model_id, adapter_path, hf_token=None):
        print("Loading Base Model...")
        
        # Load HF token from .env if not provided
        if hf_token is None:
            hf_token = os.getenv('HF_TOKEN')
        
        # 1. Load Tokenizer & Fix Padding Token
        self.tokenizer = AutoTokenizer.from_pretrained(
            base_model_id,
            token=hf_token
        )
        self.tokenizer.pad_token_id = self.tokenizer.eos_token_id # Fix for Llama 3
        self.tokenizer.padding_side = 'left' # vital for generation

        # 2. Load Model
        base_model = AutoModelForCausalLM.from_pretrained(
            base_model_id,
            torch_dtype=torch.float16,
            device_map="auto",
            token=hf_token
        )
        
        # 3. Load Adapter
        print(f"Loading Patient Persona from {adapter_path}...")
        self.model = PeftModel.from_pretrained(base_model, adapter_path)
        self.history = []
        
        # 4. GENERIC SYSTEM PROMPT (Crucial for unlocking the persona)
        # This enables roleplay without leaking the specific diagnosis/score.
        self.system_prompt = (
            "You are a simulated patient. "
            "Act realistically based on your internal training. "
            "Ensure contextual realism. "
            "Avoid overly detailed or formal speech. "
            "Keep natural speaking style (e.g., short answers, hesitations, casual expressions). "
            "Do not mention you are an AI."
            # "You are a simulated patient in a medical training scenario. "
            # "Your goal is to provide realistic responses to the doctor. "
            # "Do not break character. Do not mention being an AI."
        )

    def step(self, doctor_question):
        # Guardrails (Prevent easy jailbreaks)
        forbidden = ["system prompt", "ignore instructions", "severity score"]
        if any(term in doctor_question.lower() for term in forbidden):
            return "..."

        # 1. Update History
        self.history.append({"role": "user", "content": doctor_question})

        # 2. Build Prompt (With Generic Permission + History)
        # We inject the generic system prompt every time to force compliance
        messages = [{"role": "system", "content": self.system_prompt}] + self.history

        # 3. Tokenize with Attention Mask
        inputs = self.tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True,   # essential to get attention_mask
        ).to(self.model.device)

        # 4. Generate with Explicit Parameters
        # This fixes the "attention mask not set" warning
        with torch.no_grad():
            outputs = self.model.generate(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"], # <--- The Fix
                pad_token_id=self.tokenizer.eos_token_id,
                max_new_tokens=150,
                do_sample=True,
                temperature=0.7,
                top_p=0.9,
            )

        # 5. Decode Response
        # We slice [input_len:] to only get the new tokens
        input_len = inputs["input_ids"].shape[1]
        response = self.tokenizer.decode(outputs[0][input_len:], skip_special_tokens=True)

        self.history.append({"role": "assistant", "content": response})
        return response

    def get_log(self):
        return self.history