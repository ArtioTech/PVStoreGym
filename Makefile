# One command per result. PYTHON can be overridden: make test PYTHON=.venv/bin/python
PYTHON ?= .venv/bin/python
# PPO-Lagrangian (OmniSafe) and the rliable statistics need Python 3.9/3.10: requirements-omnisafe.lock
PYTHON_OMNISAFE ?= .venv-omnisafe/bin/python

.PHONY: help data test conformance audit benchmark benchmark-baselines rl rl-rev2 partc summary stats leaderboard compute figures paper data-release

help:
	@echo "make data         build the dataset and the publication-time files from the publishers' sources"
	@echo "make test         run all tests -> results/<subdir>/tests.json"
	@echo "make conformance  settlement conformance on 5 days -> results/<subdir>/conformance.json"
	@echo "make audit        conference configuration under settlement v1 and v2 -> results/audit.json"
	@echo "make benchmark    oracle + optimisation baselines + RL + summaries -> results/<subdir>/benchmark_<task>.csv, summary_<task>.json"
	@echo "make compute      timing measurements -> results/<subdir>/compute.json"
	@echo "make figures      figures/<subdir>/*.pdf from the saved results (subdir = results_subdir of PROTOCOL)"
	@echo "make paper        every table and figure from the saved results: summaries, statistics, C4, leaderboard, figures"
	@echo "make rl-rev2      RL programme of protocol rev2: R0 grid, R4 tuning, R1 main, R4 residual PPO, R2 convergence, R3 ablation"
	@echo "make partc        C2 (hourly prices), C3 (continuous quarter), C4 (oracle relaxation)"
	@echo "make data-release checksums and release list of data/processed (data/RELEASE.md, DATA_ATTRIBUTION.md)"

data:
	$(PYTHON) scripts/auxiliary/build_greek_2025_dataset.py --year 2025
	$(PYTHON) scripts/data/build_publication_sidecars.py --year 2025
	$(PYTHON) scripts/data/verify_dataset.py data/processed

test:
	$(PYTHON) scripts/make_tests_json.py

conformance:
	$(PYTHON) scripts/validation/validate_settlement.py

audit:
	$(PYTHON) scripts/run_audit.py

# T4/T5 read c_thr (5.7 EUR/MWh) from their task files; C_THR=<EUR/MWh> overrides it for a sensitivity run.
TASKS ?= T1-Nominal T2-Forecast T3-Gate T4-Ageing T5-Combined
C_THR_ARG = $(if $(C_THR),--c-thr $(C_THR),)
# rev2 B4 figures (need the rev2 RL records: scripts/rl/collect_rl.py); empty under rev1.
FIGURES_REV2 = $(if $(findstring rev1,$(PVBESS_PROTOCOL)),,fig_convergence fig_tuning)

# Protocol: configs/journal.yaml (rev1, results/rev1/); v3: PROTOCOL=configs/journal_v3.yaml; v4: PROTOCOL=configs/journal_v4.yaml
PROTOCOL ?= configs/journal.yaml
export PVBESS_PROTOCOL = $(PROTOCOL)

benchmark:
	$(PYTHON) scripts/run_journal.py oracle --tasks $(TASKS) $(C_THR_ARG)
	$(if $(findstring journal_v4,$(PROTOCOL)),,$(PYTHON) scripts/run_journal.py oracle_deliver --tasks $(TASKS) $(C_THR_ARG))
	$(PYTHON) scripts/run_journal.py baselines --tasks $(TASKS) $(C_THR_ARG)
	$(PYTHON) scripts/run_journal.py aggregate --tasks $(TASKS) $(C_THR_ARG)
	$(MAKE) rl summary

benchmark-baselines:
	$(PYTHON) scripts/run_journal.py oracle --tasks $(TASKS) $(C_THR_ARG)
	$(PYTHON) scripts/run_journal.py oracle_deliver --tasks $(TASKS) $(C_THR_ARG)
	$(PYTHON) scripts/run_journal.py baselines --tasks $(TASKS) $(C_THR_ARG)
	$(PYTHON) scripts/run_journal.py aggregate --tasks $(TASKS) $(C_THR_ARG)

RL_ARGS = --python $(PYTHON) --python-omnisafe $(PYTHON_OMNISAFE)
rl-rev2:
	$(PYTHON) scripts/run_journal.py oracle_deliver_selection --tasks $(TASKS)
	for s in r0 r4tune r1 r4 r2 r3; do $(PYTHON) scripts/rl/run_all.py $$s $(RL_ARGS) || exit 1; done

C2_PROTOCOL ?= configs/journal_rev2_c2.yaml
BASELINES ?= da-only da-opt-rbc da-opt-rt-mpc da-opt-id-mpc da-opt-mpc da-opt-daid-mpc da-opt-daid-mpc-rt-mpc
partc:
	PVBESS_PROTOCOL=$(C2_PROTOCOL) $(PYTHON) scripts/run_journal.py oracle --tasks T1-Nominal --splits test
	PVBESS_PROTOCOL=$(C2_PROTOCOL) $(PYTHON) scripts/run_journal.py oracle_deliver --tasks T1-Nominal
	PVBESS_PROTOCOL=$(C2_PROTOCOL) $(PYTHON) scripts/run_journal.py baselines --tasks T1-Nominal --splits test
	$(PYTHON) scripts/part_c/c3_multiday.py --controllers $(BASELINES)
	$(PYTHON) scripts/part_c/c4_relaxation.py

rl:
	$(PYTHON) scripts/rl/run_all.py tune --python $(PYTHON) --python-omnisafe $(PYTHON_OMNISAFE)
	$(PYTHON) scripts/rl/run_all.py main --tasks $(TASKS) $(C_THR_ARG) --python $(PYTHON) --python-omnisafe $(PYTHON_OMNISAFE)
	$(PYTHON) scripts/rl/collect_rl.py

summary:
	$(PYTHON) scripts/run_journal.py aggregate --tasks $(TASKS) $(C_THR_ARG)
	$(PYTHON_OMNISAFE) scripts/summarise_journal.py --tasks $(TASKS)

compute:
	$(PYTHON) scripts/measure_compute.py

figures:
	$(PYTHON) scripts/rl/collect_rl.py
	for f in fig_scores_T1 fig_decomposition_T1 fig_tasks fig_learning $(FIGURES_REV2); do $(PYTHON) figures/src/$$f.py || exit 1; done

stats:
	$(PYTHON) scripts/stats_rev2.py

leaderboard:
	$(PYTHON) scripts/release/leaderboard.py --readme

# Every table and figure from the saved results (no training, no oracle solve).
paper: summary stats leaderboard figures
	$(PYTHON) scripts/part_c/c4_relaxation.py

data-release:
	$(PYTHON) scripts/release/data_release.py
