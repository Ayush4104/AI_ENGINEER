.PHONY: data train predict flag ask test all clean

N ?= 500
QUESTION ?= "How much did we spend on Travel in March 2026?"

data:
	python data/generate_synthetic_expenses.py --n $(N) --out data/expenses.csv

train:
	python src/categorize.py train --data data/expenses.csv --model_out models/categorizer.joblib

predict:
	python src/categorize.py predict --data data/expenses.csv --model models/categorizer.joblib --out data/expenses_categorized.csv

flag:
	python src/cli.py flag --data data/expenses_categorized.csv --out data/flagged.csv

ask:
	python src/cli.py ask --data data/expenses_categorized.csv --question $(QUESTION)

test:
	pytest tests/ -v

all: data train predict flag

clean:
	rm -rf data/*.csv models/*.joblib
