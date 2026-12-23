#!/usr/bin/env bash
# Independent processes: no CUDA or PEFT state survives a model change.
set -euo pipefail
cd "$(dirname "$0")/../.."
dest=outputs/phase12_6/v1
run() {
    if [[ -e "$dest/STOP" ]]; then echo "Paused before $*"; exit 0; fi
    while true; do
        if RUA126_PROCESS_BATCH=1 ./phase126/v1/run.sh "$@"; then break; else rc=$?; fi
        if ((rc != 85)); then exit "$rc"; fi
        if [[ -e "$dest/STOP" ]]; then exit 0; fi
    done
}
collect() {
    run freeze
    run sources train 14
    if [[ ! -f "$dest/pilot_ok.json" ]]; then run pilot; fi
    for split in train validation; do
        if [[ -f "$dest/chosen/$split.json" ]]; then continue; fi
        if [[ "$split" == train ]]; then count=86; else count=26; fi
        run sources "$split" "$count"
        run teacher "$split" "$count"
    done
    run build
}
fit() {
    run plan
    run train trial
    run train C1
    run train R1
    run fixed
}
evaluate() {
    for task in offline forks dev; do
        for group in B0 C1 R1; do run "$task" "$group"; done
    done
}
case "$1" in
    step) shift; run "$@" ;;
    collect) collect ;;
    fit) fit ;;
    evaluate) evaluate ;;
    deliver) run report; run videos; run report ;;
    all) collect; fit; evaluate; run report; run videos; run report ;;
    *) echo "Use collect | fit | evaluate | deliver | all" >&2; exit 2 ;;
esac
