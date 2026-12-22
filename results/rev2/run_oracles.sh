#!/bin/zsh
# rev2 Part B: ORACLE (all splits) and ORACLE-DELIVER (test, all five tasks, B2) under configs/journal_rev2.yaml.
cd "$(dirname "$0")/../.."
export PVBESS_PROTOCOL=configs/journal_rev2.yaml
L=results/rev2/logs; mkdir -p $L
TASKS=(T1-Nominal T2-Forecast T3-Gate T4-Ageing T5-Combined)
stage() { local name=$1; shift; local t0=$(date +%s); "$@" > $L/$name.log 2>&1; local rc=$?
  echo -e "$name\t$rc\t$(( $(date +%s) - t0 ))\t$*" >> $L/stages.tsv; return $rc; }
stage oracle         .venv/bin/python -W ignore scripts/run_journal.py oracle --tasks $TASKS --jobs 12 || exit 1
stage oracle_deliver .venv/bin/python -W ignore scripts/run_journal.py oracle_deliver --tasks $TASKS --jobs 12 || exit 1
echo done > $L/ORACLES_DONE
