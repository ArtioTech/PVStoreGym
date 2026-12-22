#!/bin/zsh
# Brief 2, Part C (non-RL part), after run_baselines.sh, beside the RL programme (2 jobs):
#   C2: T1 test under configs/journal_rev2_c2.yaml (hourly DAM/intraday prices): ORACLE, ORACLE-DELIVER, 7 baselines.
#   C3: T1 test quarter as one continuous run per activation seed, the 7 non-RL baselines.
cd "$(dirname "$0")/../.."
L=results/rev2/logs; mkdir -p $L
J=${PARTC_JOBS:-2}
stage() { local name=$1; shift; local t0=$(date +%s); "$@" > $L/$name.log 2>&1; local rc=$?
  echo -e "$name\t$rc\t$(( $(date +%s) - t0 ))\t$*" >> $L/stages.tsv; return $rc; }
while [[ ! -f $L/BASELINES_DONE ]]; do sleep 60; done
export PVBESS_PROTOCOL=configs/journal_rev2_c2.yaml
stage c2_oracle         .venv/bin/python -W ignore scripts/run_journal.py oracle --tasks T1-Nominal --splits test --jobs $J || exit 1
stage c2_oracle_deliver .venv/bin/python -W ignore scripts/run_journal.py oracle_deliver --tasks T1-Nominal --jobs $J || exit 1
stage c2_baselines      .venv/bin/python -W ignore scripts/run_journal.py baselines --tasks T1-Nominal --splits test --jobs $J || exit 1
export PVBESS_PROTOCOL=configs/journal_rev2.yaml
stage c3_baselines .venv/bin/python -W ignore scripts/part_c/c3_multiday.py --controllers da-only da-opt-rbc da-opt-rt-mpc da-opt-id-mpc da-opt-mpc da-opt-daid-mpc da-opt-daid-mpc-rt-mpc --jobs $J || exit 1
echo done > $L/PARTC_DONE
