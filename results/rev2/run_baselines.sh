#!/bin/zsh
# rev2 Part B3: the seven non-RL baselines on all tasks and splits; starts after run_oracles.sh.
cd "$(dirname "$0")/../.."
export PVBESS_PROTOCOL=configs/journal_rev2.yaml
L=results/rev2/logs; mkdir -p $L
TASKS=(T1-Nominal T2-Forecast T3-Gate T4-Ageing T5-Combined)
while [[ ! -f $L/ORACLES_DONE ]]; do sleep 60; done
t0=$(date +%s)
.venv/bin/python -W ignore scripts/run_journal.py baselines --tasks $TASKS --jobs 12 > $L/baselines.log 2>&1; rc=$?
echo -e "baselines\t$rc\t$(( $(date +%s) - t0 ))" >> $L/stages.tsv
[[ $rc == 0 ]] && echo done > $L/BASELINES_DONE
