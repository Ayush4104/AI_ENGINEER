.PHONY: data preprocess train evaluate test all clean

N ?= 1000

data:
	python data/generate_synthetic_data.py --n $(N) --out data/raw/invoices.jsonl

preprocess:
	python src/preprocess.py --input data/raw/invoices.jsonl --out_dir data/processed

train:
	python src/train_lora.py --config configs/lora_config.yaml

evaluate:
	python src/evaluate.py --model_dir $(shell python src/registry.py latest) --test data/processed/test.jsonl

test:
	pytest tests/ -v

all: data preprocess train evaluate

clean:
	rm -rf data/raw data/processed outputs registry/*.json
