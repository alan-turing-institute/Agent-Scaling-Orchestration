#!/usr/bin/env bash
# Plan §3–4 controls over X1 stage 2 (scripts/x1_hub.py --self_moa / --inputs), split across the
# two Sparks, one served model per box at a time:
#
#   spark6695: L2 sample 3 (a 4th sample of the 35B alone) -> Self-MoA, every team but T8 -> blank, every team but T8
#   sparkie12: other-question, every team -> blank T8 -> L2 T8 sample 3 -> Self-MoA T8
#
# Finance-Agent (T8) runs only on sparkie12: its search shares machine-wide rate locks. The L2
# tool-task runs with their episode traces (which the orchestrator reads) are on spark-6695, so
# the rest of Self-MoA runs there. Every step resumes, so the script can be rerun.
#
#   BOX=spark6695 ./scripts/x1_controls.sh
set -u
cd "$(dirname "$0")/.." || exit 1
BOX=${BOX:?BOX is sparkie12 or spark6695}
LOGS=data-claude/x1-teams/logs
NOT_T8=T1,T2,T3,T4,T5,T6,T7,T9,T10

step() { echo "##### $* $(date -u +%FT%TZ)"; }
stage2() {  # log name, x1_hub.py arguments
    step "stage 2 $1"
    LOG_DIR=$LOGS/stage2-$1 MODES=headline HUB_ARGS="$2" ./scripts/x1_stage2.sh
}
l2_sample3() {  # config, root
    step "L2 sample 3 ($1)"
    X1_CONFIG=$1 ROOT=$2 MODELS=qwen35b SAMPLES=3 ATTEMPTS=10 ./scripts/x1_stage1.sh
}

case $BOX in
spark6695)
    l2_sample3 configs/x1_l2_bare35b.json data-claude/x1-l2
    stage2 selfmoa "--self_moa data-claude/x1-l2 --teams $NOT_T8"
    stage2 blank "--inputs blank --teams $NOT_T8"
    ;;
sparkie12)
    stage2 other-question "--inputs other-question"
    stage2 blank-t8 "--inputs blank --teams T8"
    l2_sample3 configs/x1_l2_bare35b_t8.json data-claude/x1-l2-t8
    stage2 selfmoa-t8 "--self_moa data-claude/x1-l2-t8 --teams T8"
    ;;
*) echo "unknown BOX $BOX"; exit 1 ;;
esac
step "X1 CONTROLS $BOX DONE"
