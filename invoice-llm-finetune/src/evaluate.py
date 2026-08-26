"""
Evaluate a fine-tuned LoRA adapter on the held-out test set.

Metrics:
- json_validity_rate: fraction of generations that parse as valid JSON
- field_exact_match: per-field exact-match accuracy (averaged over records
  where JSON parsed successfully)
- overall_record_accuracy: fraction of records where ALL fields matched
  exactly

Usage:
    python src/evaluate.py --model_dir outputs/run-<id>/adapter --test data/processed/test.jsonl
"""
import argparse
import json
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


FIELDS = ["vendor", "invoice_number", "invoice_date", "due_date", "currency", "total_amount", "line_items"]


def load_model(model_dir: str):
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    # PEFT adapters store a reference to the base model name in adapter_config.json
    base_model = AutoModelForCausalLM.from_pretrained(
        PeftModel.get_base_model_name(model_dir) if hasattr(PeftModel, "get_base_model_name") else model_dir,
    )
    model = PeftModel.from_pretrained(base_model, model_dir)
    model.eval()
    return model, tokenizer


def generate_json(model, tokenizer, prompt: str, max_new_tokens: int = 300) -> str:
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)
    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    generated = tokenizer.decode(output_ids[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    return generated.strip()


def score_record(pred_raw: str, gold_json: dict):
    try:
        pred_json = json.loads(pred_raw)
    except json.JSONDecodeError:
        return {"valid_json": False, "field_matches": {}, "all_match": False}

    field_matches = {}
    for field in FIELDS:
        field_matches[field] = pred_json.get(field) == gold_json.get(field)

    all_match = all(field_matches.values())
    return {"valid_json": True, "field_matches": field_matches, "all_match": all_match}


def main():
    parser = argparse.ArgumentParser(description="Evaluate a fine-tuned adapter on the test set")
    parser.add_argument("--model_dir", type=str, required=True)
    parser.add_argument("--test", type=str, default="data/processed/test.jsonl")
    parser.add_argument("--out", type=str, default=None, help="optional path to write metrics.json")
    parser.add_argument("--limit", type=int, default=None, help="evaluate on only the first N records (for quick checks)")
    args = parser.parse_args()

    model, tokenizer = load_model(args.model_dir)

    records = []
    with open(args.test) as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))
    if args.limit:
        records = records[:args.limit]

    n_valid = 0
    n_all_match = 0
    field_correct = {f: 0 for f in FIELDS}
    field_total = {f: 0 for f in FIELDS}

    for record in records:
        gold_json = json.loads(record["response"])
        pred_raw = generate_json(model, tokenizer, record["prompt"])
        result = score_record(pred_raw, gold_json)

        if result["valid_json"]:
            n_valid += 1
            for field, correct in result["field_matches"].items():
                field_total[field] += 1
                if correct:
                    field_correct[field] += 1
        if result["all_match"]:
            n_all_match += 1

    n = len(records)
    metrics = {
        "n_records": n,
        "json_validity_rate": n_valid / n if n else 0.0,
        "overall_record_accuracy": n_all_match / n if n else 0.0,
        "field_exact_match": {
            f: (field_correct[f] / field_total[f] if field_total[f] else None)
            for f in FIELDS
        },
    }

    print(json.dumps(metrics, indent=2))

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(metrics, f, indent=2)


if __name__ == "__main__":
    main()
