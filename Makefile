PYTHON ?= python3
EXPERIMENT ?= experiments/06-26-26
CONFIG_DIR ?= $(EXPERIMENT)/configs

.PHONY: test run-initial run-fixture run-real run-real-fixture run-real-fever run-real-scaled run-tau-bench prepare-fever prepare-fever-scaled

test:
	$(PYTHON) -m pytest -q

run-initial:
	$(PYTHON) -m agentic_ev.experiments.initial_minimal --config $(CONFIG_DIR)/initial_minimal.yaml

run-fixture:
	$(PYTHON) -m agentic_ev.experiments.initial_minimal --config $(CONFIG_DIR)/initial_minimal.yaml --fixture

run-real:
	$(PYTHON) -m agentic_ev.experiments.real --config $(CONFIG_DIR)/real_experiment.yaml

run-real-fixture:
	$(PYTHON) -m agentic_ev.experiments.real --config $(CONFIG_DIR)/real_fixture.yaml

run-real-fever:
	$(PYTHON) -m agentic_ev.experiments.real --config $(CONFIG_DIR)/real_experiment_with_fever.yaml

run-real-scaled:
	$(PYTHON) -m agentic_ev.experiments.real --config $(CONFIG_DIR)/real_experiment_scaled.yaml

run-tau-bench:
	$(PYTHON) -m agentic_ev.experiments.tau_bench --config experiments/06-29/configs/tau_bench_fusion.yaml

prepare-fever:
	$(PYTHON) -m agentic_ev.fever_prepare --claims data/raw/fever/train.jsonl --wiki-pages data/raw/fever/wiki-pages.zip --output data/real/fever_train_prepared.jsonl --split train --limit 500 --keep-nei

prepare-fever-scaled:
	$(PYTHON) -m agentic_ev.fever_prepare --claims data/raw/fever/train.jsonl --wiki-pages data/raw/fever/wiki-pages.zip --output data/real/fever_train_prepared_2000.jsonl --split train --limit 2000 --keep-nei
