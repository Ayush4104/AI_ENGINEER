"""
Run inference with a fine-tuned adapter: give it raw invoice text, get
structured JSON fields back.

Usage:
    python src/inference.py --text "Invoice #INV-2291 from Acme Supplies ..."
    python src/inference.py --file path/to/invoice.txt
    python src/inference.py --text "..." --model_dir outputs/run-xyz/adapter
"""
import argparse
import json
import sys

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from registry import ModelRegistry
from preprocess import build_prompt


def resolve_model_dir(explicit_dir: str | None, registry_path: str) -> str:
    if explicit_dir:
        return explicit_dir
    reg = ModelRegistry(registry_path)
    latest = reg.latest()
    if latest is None:
        print("No registered runs found. Train a model first (src/train_lora.py) "
              "or pass --model_dir explicitly.", file=sys.stderr)
        sys.exit(1)
    return latest["adapter_path"]


def main():
    parser = argparse.ArgumentParser(description="Extract structured fields from invoice text")
    parser.add_argument("--text", type=str, default=None, help="raw invoice text")
    parser.add_argument("--file", type=str, default=None, help="path to a .txt file with invoice text")
    parser.add_argument("--model_dir", type=str, default=None, help="path to a specific adapter; defaults to latest registered run")
    parser.add_argument("--registry_path", type=str, default="registry/runs.json")
    parser.add_argument("--max_new_tokens", type=int, default=300)
    args = parser.parse_args()

    if not args.text and not args.file:
        parser.error("Provide either --text or --file")

    invoice_text = args.text
    if args.file:
        with open(args.file) as f:
            invoice_text = f.read()

    model_dir = resolve_model_dir(args.model_dir, args.registry_path)

    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    base_model = AutoModelForCausalLM.from_pretrained(model_dir)
    model = PeftModel.from_pretrained(base_model, model_dir)
    model.eval()

    prompt = build_prompt(invoice_text)
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)

    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=args.max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )

    generated = tokenizer.decode(output_ids[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()

    try:
        parsed = json.loads(generated)
        print(json.dumps(parsed, indent=2))
    except json.JSONDecodeError:
        print("Model did not return valid JSON. Raw output:")
        print(generated)


if __name__ == "__main__":
    main()
