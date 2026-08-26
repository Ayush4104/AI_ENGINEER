"""
Fine-tune a causal LM with LoRA (or QLoRA, if quantization.use_4bit is
true in the config) on the invoice field-extraction task.

Usage:
    python src/train_lora.py --config configs/lora_config.yaml
"""
import argparse
import json
import time
from pathlib import Path

import torch
import yaml
from datasets import load_dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
)

from registry import ModelRegistry  # local import, src/ is added to path by caller


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def build_tokenized_dataset(cfg, tokenizer):
    data_files = {"train": cfg["data"]["train_file"], "validation": cfg["data"]["val_file"]}
    ds = load_dataset("json", data_files=data_files)

    max_len = cfg["data"]["max_seq_len"]

    def tokenize_fn(example):
        # Concatenate prompt + response, train the model to predict the
        # response tokens (simple causal-LM fine-tuning formulation).
        full_text = example["prompt"] + example["response"] + tokenizer.eos_token
        tokenized = tokenizer(
            full_text,
            truncation=True,
            max_length=max_len,
            padding="max_length",
        )
        tokenized["labels"] = tokenized["input_ids"].copy()
        return tokenized

    tokenized_ds = ds.map(tokenize_fn, remove_columns=["prompt", "response"])
    return tokenized_ds


def build_model_and_tokenizer(cfg):
    base_model_name = cfg["base_model"]
    tokenizer = AutoTokenizer.from_pretrained(base_model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    quant_cfg = cfg.get("quantization", {})
    bnb_config = None
    if quant_cfg.get("use_4bit", False):
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=getattr(torch, quant_cfg.get("bnb_4bit_compute_dtype", "bfloat16")),
            bnb_4bit_quant_type=quant_cfg.get("bnb_4bit_quant_type", "nf4"),
            bnb_4bit_use_double_quant=quant_cfg.get("bnb_4bit_use_double_quant", True),
        )

    model = AutoModelForCausalLM.from_pretrained(
        base_model_name,
        quantization_config=bnb_config,
        device_map="auto" if torch.cuda.is_available() else None,
    )

    if bnb_config is not None:
        model = prepare_model_for_kbit_training(model)

    lora_cfg = cfg["lora"]
    peft_config = LoraConfig(
        r=lora_cfg["r"],
        lora_alpha=lora_cfg["lora_alpha"],
        lora_dropout=lora_cfg["lora_dropout"],
        bias=lora_cfg["bias"],
        target_modules=lora_cfg["target_modules"],
        task_type=lora_cfg["task_type"],
    )
    model = get_peft_model(model, peft_config)
    model.print_trainable_parameters()

    return model, tokenizer


def main():
    parser = argparse.ArgumentParser(description="LoRA/QLoRA fine-tuning for invoice field extraction")
    parser.add_argument("--config", type=str, default="configs/lora_config.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    run_id = time.strftime("%Y%m%d-%H%M%S")
    run_dir = Path(cfg["training"]["output_dir"]) / f"run-{run_id}"
    run_dir.mkdir(parents=True, exist_ok=True)

    model, tokenizer = build_model_and_tokenizer(cfg)
    tokenized_ds = build_tokenized_dataset(cfg, tokenizer)

    collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

    train_cfg = cfg["training"]
    training_args = TrainingArguments(
        output_dir=str(run_dir),
        num_train_epochs=train_cfg["num_train_epochs"],
        per_device_train_batch_size=train_cfg["per_device_train_batch_size"],
        gradient_accumulation_steps=train_cfg["gradient_accumulation_steps"],
        learning_rate=train_cfg["learning_rate"],
        lr_scheduler_type=train_cfg["lr_scheduler_type"],
        warmup_ratio=train_cfg["warmup_ratio"],
        weight_decay=train_cfg["weight_decay"],
        logging_steps=train_cfg["logging_steps"],
        eval_strategy=train_cfg["eval_strategy"],
        save_strategy=train_cfg["save_strategy"],
        save_total_limit=train_cfg["save_total_limit"],
        seed=train_cfg["seed"],
        bf16=train_cfg.get("bf16", False),
        report_to=[],
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_ds["train"],
        eval_dataset=tokenized_ds["validation"],
        data_collator=collator,
    )

    trainer.train()
    eval_metrics = trainer.evaluate()

    adapter_dir = run_dir / "adapter"
    model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))

    # Save the exact config used, alongside the run, for reproducibility.
    with open(run_dir / "config_used.yaml", "w") as f:
        yaml.safe_dump(cfg, f)

    # Register the run in the local model registry.
    registry = ModelRegistry(cfg["registry"]["path"])
    registry.register_run(
        run_id=run_id,
        adapter_path=str(adapter_dir),
        config_path=str(run_dir / "config_used.yaml"),
        metrics={"eval_loss": eval_metrics.get("eval_loss")},
    )

    print(f"Training complete. Adapter saved to {adapter_dir}")
    print(f"Run registered as '{run_id}' in {cfg['registry']['path']}")


if __name__ == "__main__":
    main()
