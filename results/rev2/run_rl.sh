#!/bin/zsh
# Brief 2: after run_baselines.sh, the validation U_D for S_D selection, then the RL programme R0-R4.
cd "$(dirname "$0")/../.."
export PVBESS_PROTOCOL=configs/journal_rev2.yaml
L=results/rev2/logs; mkdir -p $L
TASKS=(T1-Nominal T2-Forecast T3-Gate T4-Ageing T5-Combined)
J=${RL_JOBS:-13}
stage() { local name=$1; shift; local t0=$(date +%s); "$@" > $L/$name.log 2>&1; local rc=$?
  echo -e "$name\t$rc\t$(( $(date +%s) - t0 ))\t$*" >> $L/stages.tsv; return $rc; }
while [[ ! -f $L/BASELINES_DONE ]]; do sleep 60; done
stage oracle_deliver_selection .venv/bin/python -W ignore scripts/run_journal.py oracle_deliver_selection --tasks $TASKS --jobs 12 || exit 1
stage rl_r0     .venv/bin/python -W ignore scripts/rl/run_all.py r0 --jobs $J || exit 1
stage rl_r4tune .venv/bin/python -W ignore scripts/rl/run_all.py r4tune --jobs $J || exit 1
stage rl_r1     .venv/bin/python -W ignore scripts/rl/run_all.py r1 --jobs $J || exit 1
stage rl_r4     .venv/bin/python -W ignore scripts/rl/run_all.py r4 --jobs $J || exit 1
stage rl_r2     .venv/bin/python -W ignore scripts/rl/run_all.py r2 --jobs $J || exit 1
stage rl_r3     .venv/bin/python -W ignore scripts/rl/run_all.py r3 --jobs $J || exit 1
echo done > $L/RL_DONE
