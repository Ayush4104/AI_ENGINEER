# Invoice/PO Field Extraction — LLM Fine-Tuning with LoRA/QLoRA

A small but complete, end-to-end pipeline that fine-tunes an open-source LLM
to extract structured fields (vendor, invoice number, date, line items,
total amount) from free-text invoice / purchase-order documents — a task
that maps directly to "Business Spend Management" style products.

This project is built to look and behave like a real production ML
project you'd point to in an interview: synthetic data generation,
preprocessing, parameter-efficient fine-tuning (LoRA/QLoRA via PEFT),
evaluation, a tiny model registry, and a CLI inference script. It also
includes unit tests, a config file, and a Makefile — the kind of
"best practices" (testing, code quality, reproducibility) mentioned in
most AI Engineer job descriptions.

## Why this project

Maps to common AI Engineer JD requirements:
- Fine-tuning LLMs with parameter-efficient methods (QLoRA / LoRA / PEFT)
- Owning an end-to-end pipeline: data preprocessing → training → evaluation → registry
- Python + PyTorch + Hugging Face ecosystem
- Unit tests / code quality practices
- NLP applied to a real business problem (spend management / invoice data)

## Project structure

```
invoice-llm-finetune/
├── README.md
├── requirements.txt
├── Makefile
├── configs/
│   └── lora_config.yaml        # all hyperparameters in one place
├── data/
│   ├── generate_synthetic_data.py   # creates a synthetic invoice dataset
│   └── raw/                          # generated data lands here (gitignored)
├── src/
│   ├── preprocess.py            # turns raw invoices into prompt/response pairs
│   ├── train_lora.py            # LoRA/QLoRA fine-tuning script
│   ├── evaluate.py              # field-level accuracy / exact-match / JSON validity
│   ├── registry.py              # tiny local model registry (versioning + metadata)
│   └── inference.py             # CLI: feed raw invoice text, get structured JSON back
├── tests/
│   ├── test_preprocess.py
│   └── test_registry.py
└── outputs/                     # checkpoints, logs, metrics (gitignored)
```

## How it works, end to end

1. **Generate data** — `data/generate_synthetic_data.py` produces a synthetic
   dataset of invoice documents (as free text) paired with the ground-truth
   structured fields as JSON. No real/sensitive data needed to demo the
   pipeline.
2. **Preprocess** — `src/preprocess.py` converts each (invoice_text, fields)
   pair into an instruction-tuning example:
   `"Extract the fields... \n\nInvoice:\n<text>\n\nJSON:"` → `<json fields>`
   and splits into train/val/test.
3. **Train (LoRA/QLoRA)** — `src/train_lora.py` loads a base causal LM
   (default: a small open model, configurable), applies 4-bit quantization
   (QLoRA) + LoRA adapters via `peft`, and fine-tunes only the adapter
   weights. All hyperparameters live in `configs/lora_config.yaml`.
4. **Evaluate** — `src/evaluate.py` scores the fine-tuned model on held-out
   invoices: JSON-validity rate, per-field exact-match, and overall
   accuracy. Writes a `metrics.json`.
5. **Registry** — `src/registry.py` is a minimal local model registry:
   every training run is saved with a version id, its config, and its
   metrics, so you can compare runs and promote the best one.
6. **Inference** — `src/inference.py` loads the latest (or a specified)
   registered model and extracts fields from a new invoice given on the
   command line or in a text file.

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 1. Generate synthetic data (1000 synthetic invoices by default)
python data/generate_synthetic_data.py --n 1000 --out data/raw/invoices.jsonl

# 2. Preprocess into train/val/test splits
python src/preprocess.py --input data/raw/invoices.jsonl --out_dir data/processed

# 3. Fine-tune with LoRA/QLoRA
python src/train_lora.py --config configs/lora_config.yaml

# 4. Evaluate the fine-tuned adapter
python src/evaluate.py --model_dir outputs/run-<id>/adapter --test data/processed/test.jsonl

# 5. Run inference on a new invoice
python src/inference.py --text "Invoice #INV-2291 from Acme Supplies, dated 2026-03-14, total $4,521.00 ..."
```

Or simply: `make all`

## Notes on environment

- Training a real LLM requires downloading base model weights from the
  Hugging Face Hub, so it needs internet access to `huggingface.co` and a
  GPU (or a lot of patience on CPU) for anything beyond a tiny model.
  The default config uses a small model (`sshleifer/tiny-gpt2` for a
  fast smoke test, or `Qwen/Qwen2.5-0.5B` / `meta-llama/Llama-3.2-1B` for
  a more realistic result) — swap `base_model` in `configs/lora_config.yaml`.
- Everything is written to run end-to-end on a laptop GPU (or Colab) with
  the tiny/small model, and scales up by just changing the config if you
  have access to a bigger GPU.
- The synthetic data generator means you never need real, sensitive
  invoice data to build/demo this project.

## Possible extensions (good talking points)

- Swap the synthetic dataset for a real one (e.g., SROIE / CORD invoice
  datasets) once the pipeline is proven.
- Add a `full fine-tune` vs `LoRA` vs `QLoRA` comparison in `evaluate.py`.
- Wrap `inference.py` in a small FastAPI service.
- Add MLflow or Weights & Biases tracking in place of the local registry.
