#!/bin/zsh
# Brief 2, C3 for the RL controllers (R1 checkpoints; residual PPO from R4). Runs alongside R2 on idle cores.
cd "$(dirname "$0")/../.."
export PVBESS_PROTOCOL=configs/journal_rev2.yaml
L=results/rev2/logs
stage() { local name=$1; shift; local t0=$(date +%s); "$@" > $L/$name.log 2>&1; local rc=$?
  echo -e "$name\t$rc\t$(( $(date +%s) - t0 ))\t$*" >> $L/stages.tsv; return $rc; }
stage c3_rl_sb3 .venv/bin/python -W ignore scripts/part_c/c3_multiday.py --controllers da-opt-ppo da-opt-sac --rl-tag r1 --jobs 5 &
stage c3_rl_ppol .venv-omnisafe/bin/python -W ignore scripts/part_c/c3_multiday.py --controllers da-opt-ppol --rl-tag r1 --jobs 2 &
stage c3_rl_resppo .venv/bin/python -W ignore scripts/part_c/c3_multiday.py --controllers da-opt-daid-resppo --rl-tag r4 --jobs 2 &
wait
echo done > $L/PARTC_RL_DONE
# C2 for the RL controllers (added after C3): rev2 policies on hourly prices, T1 test.
export PVBESS_PROTOCOL=configs/journal_rev2_c2.yaml
stage c2_rl_sb3 .venv/bin/python -W ignore scripts/part_c/c2_rl_eval.py --controllers da-opt-ppo da-opt-sac --jobs 5 &
stage c2_rl_ppol .venv-omnisafe/bin/python -W ignore scripts/part_c/c2_rl_eval.py --controllers da-opt-ppol --jobs 3 &
stage c2_rl_resppo .venv/bin/python -W ignore scripts/part_c/c2_rl_eval.py --controllers da-opt-daid-resppo --rl-tag r4 --jobs 3 &
wait
