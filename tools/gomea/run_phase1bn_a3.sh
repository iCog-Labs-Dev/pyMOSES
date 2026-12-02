#!/usr/bin/env bash
# Phase 1bn, amendment A3 (docs/gomea/PHASE1BN-PREREGISTRATION.md, "Amendment A3"), on this machine.
#
#   setsid nohup bash tools/gomea/run_phase1bn_a3.sh > /dev/null 2>&1 &
#
# Steps, one at a time, every command at nice 19:
#   0. Checks. The script refuses to start when a tracked file of the repository has a change, when
#      the PID file names a live process, when the new run folder (phase1bn-base-1000s/runs) has
#      content, or when the report folder has one of the report files. It also refuses when an
#      input is missing: the splits 1-10 of the 6 datasets, the partner runs (GPG-LS-1000S of part
#      B with trainval.dat, GPG-NOLS-1000S and MOSES-1000S of amendment A2), the round 16 BASE-TLS
#      folders, or pyMoses (.venv/bin/moses, .venv/bin/python). It never deletes a file, and it
#      writes nothing into the folders of other phases.
#   1. BASE-TLS-1000S on Air, Con, EnC, EnH and Tow (50 runs): moses_sr_runner.py,
#      configs/gomea/phase1bn/phase1bn-base-1000s.json, with
#      W = floor((MemAvailable MB - 1000) / 1500) workers, from 1 to 3, read from /proc/meminfo at
#      the start of this step and logged.
#   2. BASE-TLS-1000S on Dow (10 runs), 1 worker.
#   3. The report: phase1bn_a3_report.py into docs/gomea/phase1bn-results/a3/.
#
# Each run has 1 thread: the script exports OMP_NUM_THREADS, OPENBLAS_NUM_THREADS, MKL_NUM_THREADS
# and NUMEXPR_NUM_THREADS = 1, and the runner passes its environment to MOSES (it also sets
# OMP_NUM_THREADS=1 itself). pyMoses is pure Python: the venv has no numpy and no BLAS library.
#
# Output root ../gomea-results/phase1bn (from the repository root), beside the A1 and A2 runs: the
# new run folder phase1bn-base-1000s/, the logs run_phase1bn_a3.log (this script),
# base-1000s-step1.log, base-1000s-step2.log and report-a3.log, the PID file run_phase1bn_a3.pid
# (stop the phase with: kill -- -PGID) and tmp-a3/ (TMPDIR of the runs). The runner logs print the
# NMSE of each run.
#
# Environment (only for a smoke run; the defaults are the phase). Each of the last two needs
# PHASE1BN_OUT and PHASE1BN_REPORT both set to other folders than the defaults, so the full run
# cannot use them by mistake:
#   PHASE1BN_OUT             output root of the new runs (default ../gomea-results/phase1bn)
#   PHASE1BN_REPORT          report folder (default docs/gomea/phase1bn-results/a3)
#   PHASE1BN_ONLY            SMOKE ONLY: a run id regex; each step runs only its run ids that also
#                            match it (for example '^(Tow|Dow)__BASE-TLS-1000S__s1$')
#   PHASE1BN_SMOKE_TIME_S    SMOKE ONLY: replaces the time budget of 1000 s by this value in a copy
#                            of the manifest under OUT/smoke-manifests/
#   PHASE1BN_PARTNER_ROOT    the A2 output root, read only (default ../gomea-results/phase1bn)
#   PHASE1BN_BASE_TLS        the round 16 folders, comma-separated (default: the two b16b folders)
set -u

# ---- the rules that the tests call (`source` this file: nothing below the guard runs then)

# The workers of step 1 for MemAvailable $1 (MB): floor(($1 - 1000) / 1500), from 1 to 3.
workers_step1() {
    local w=$(( ($1 - 1000) / 1500 ))
    [ "$w" -lt 1 ] && w=1
    [ "$w" -gt 3 ] && w=3
    echo "$w"
}

# MemAvailable in MB of a meminfo file ($1, default /proc/meminfo).
mem_available_mb() { awk '/^MemAvailable:/ {print int($2 / 1024)}' "${1:-/proc/meminfo}"; }

# The --only regex of a step: the run ids of the datasets $1 ("A|B|..."), and with a smoke regex
# $2, only those that also match it.
step_regex() {
    if [ -n "${2:-}" ]; then
        echo "^(?=(?:$1)__)(?=.*(?:$2))"
    else
        echo "^(?:$1)__"
    fi
}

(return 0 2> /dev/null) && return 0

cd "$(dirname "$0")/../.." || exit 2
PY=.venv/bin/python
MANIFEST=configs/gomea/phase1bn/phase1bn-base-1000s.json
NAME=phase1bn-base-1000s
DEF_OUT=../gomea-results/phase1bn
DEF_REPORT=docs/gomea/phase1bn-results/a3
OUT=${PHASE1BN_OUT:-$DEF_OUT}
REPORT=${PHASE1BN_REPORT:-$DEF_REPORT}
ONLY=${PHASE1BN_ONLY:-}
SMOKE_T=${PHASE1BN_SMOKE_TIME_S:-}
PARTNER=${PHASE1BN_PARTNER_ROOT:-../gomea-results/phase1bn}
PARTB=../gomea-results/phase1f
B16=../pyMoses-suite-tmp/round17/server/b16b/gomea-results/phase1bk
BASE_TLS=${PHASE1BN_BASE_TLS:-$B16/phase1bk-sr,$B16/phase1bk-sr-Dow}
STEP1="Air|Con|EnC|EnH|Tow"
STEP2="Dow"
DATASETS=(Air Con EnC EnH Tow Dow)
REPORT_FILES=(contrasts.csv medians.csv run_health.csv curves_by_dataset.json curves_pooled.json)

same_dir() { [ "$(realpath -m "$1")" = "$(realpath -m "$2")" ]; }
early() { echo "REFUSED: $*" >&2; exit 1; }  # before the log exists: nothing is written
if [ -n "$SMOKE_T" ] || [ -n "$ONLY" ]; then
    if [ -n "$SMOKE_T" ] && ! [[ "$SMOKE_T" =~ ^[1-9][0-9]*$ ]]; then
        early "PHASE1BN_SMOKE_TIME_S must be a positive integer"
    fi
    { [ -z "${PHASE1BN_OUT:-}" ] || same_dir "$OUT" "$DEF_OUT"; } \
        && early "PHASE1BN_SMOKE_TIME_S and PHASE1BN_ONLY need PHASE1BN_OUT set to a folder other than $DEF_OUT"
    { [ -z "${PHASE1BN_REPORT:-}" ] || same_dir "$REPORT" "$DEF_REPORT"; } \
        && early "PHASE1BN_SMOKE_TIME_S and PHASE1BN_ONLY need PHASE1BN_REPORT set to a folder other than $DEF_REPORT"
fi
CHANGED=$(git status --porcelain --untracked-files=no 2> /dev/null) || early "not a git repository"
[ -n "$CHANGED" ] && early "the repository has changed tracked files; commit them first: $(echo "$CHANGED" | tr '\n' ' ')"

mkdir -p "$OUT" || exit 2
LOG=$OUT/run_phase1bn_a3.log
PIDF=$OUT/run_phase1bn_a3.pid
say() { echo "[$(date -Is)] $*" | tee -a "$LOG" >&2; }
refuse() { say "REFUSED: $*"; exit 1; }
has_content() { [ -d "$1" ] && [ -n "$(ls -A "$1" 2> /dev/null)" ]; }

# ---- 0. checks (nothing is written but the log until they all pass)
if [ -f "$PIDF" ]; then
    old=$(sed -n 's/^pid=\([0-9]*\).*/\1/p' "$PIDF")
    [ -n "$old" ] && kill -0 "$old" 2> /dev/null && refuse "$PIDF names the live process $old"
fi
has_content "$OUT/$NAME/runs" && refuse "$OUT/$NAME/runs has content; this script does not resume or delete runs"
for f in "${REPORT_FILES[@]}"; do
    [ -e "$REPORT/$f" ] && refuse "$REPORT/$f exists; this script does not overwrite a report"
done
[ -x "$PY" ] || refuse "$PY is not executable"
[ -e .venv/bin/moses ] || refuse "no pyMoses binary .venv/bin/moses"
[ -s "$MANIFEST" ] || refuse "no manifest $MANIFEST"
for a in "${DATASETS[@]}"; do
    for s in $(seq 1 10); do
        for f in train.csv val.csv test.csv trainval.dat; do
            [ -s "$PARTB/datasets/$a/splits/s$s/$f" ] || refuse "no $PARTB/datasets/$a/splits/s$s/$f"
        done
        [ -s "$PARTB/phase1f-B-gpgomea/runs/${a}__GPG-IMS4__s$s/summary.json" ] \
            || refuse "no part B GP-GOMEA run $a s$s (GPG-LS-1000S)"
        [ -s "$PARTB/phase1f-B-gpgomea/runs/${a}__GPG-IMS4__s$s/stats_generations.txt" ] \
            || refuse "no stats_generations.txt of the part B GP-GOMEA run $a s$s"
        [ -s "$PARTNER/phase1bn-gpgomea-1000s/runs/${a}__GPG-NOLS-1000S__s$s/summary.json" ] \
            || refuse "no GPG-NOLS-1000S run $a s$s in $PARTNER"
        [ -s "$PARTNER/partB-moses-raw/runs/${a}__MOSES-1000S__s$s/summary.json" ] \
            || refuse "no MOSES-1000S run $a s$s in $PARTNER"
    done
done
IFS=, read -r -a BT <<< "$BASE_TLS"
for d in "${BT[@]}"; do [ -d "$d/runs" ] || refuse "no BASE-TLS folder $d/runs"; done

# ---- start
echo "pid=$$ pgid=$(ps -o pgid= -p $$ | tr -d ' ') start=$(date -Is)" > "$PIDF"
export TMPDIR=$OUT/tmp-a3
mkdir -p "$TMPDIR"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
say "start: git $(git rev-parse HEAD), 0 changed tracked files; out $OUT; report $REPORT; partner $PARTNER; only '${ONLY}'"
M=$MANIFEST
if [ -n "$SMOKE_T" ]; then
    mkdir -p "$OUT/smoke-manifests"
    M=$OUT/smoke-manifests/phase1bn-base-1000s.json
    $PY -c '
import json, sys
m = json.load(open(sys.argv[1]))
for a in m["arms"].values():
    assert a["budget"] == {"time_s": 1000}, a["budget"]
    a["budget"] = {"time_s": int(sys.argv[3])}
json.dump(m, open(sys.argv[2], "w"), indent=2)' "$MANIFEST" "$M" "$SMOKE_T" \
        || refuse "cannot write the smoke manifest"
    say "SMOKE: BASE-TLS-1000S runs with the time budget $SMOKE_T s ($M), not 1000 s"
fi

# ---- 1. Air, Con, EnC, EnH, Tow with the workers that the free memory allows
AVAIL=$(mem_available_mb)
W=$(workers_step1 "$AVAIL")
R1=$(step_regex "$STEP1" "$ONLY")
say "step 1: $M, MemAvailable $AVAIL MB, workers $W, only '$R1'"
nice -n 19 $PY tools/gomea/moses_sr_runner.py "$M" "$OUT" --workers "$W" --only "$R1" \
    >> "$OUT/base-1000s-step1.log" 2>&1
say "step 1 done: exit $?"

# ---- 2. Dow, 1 worker
R2=$(step_regex "$STEP2" "$ONLY")
say "step 2: $M, workers 1, only '$R2'"
nice -n 19 $PY tools/gomea/moses_sr_runner.py "$M" "$OUT" --workers 1 --only "$R2" \
    >> "$OUT/base-1000s-step2.log" 2>&1
say "step 2 done: exit $?"

# ---- 3. the report
nice -n 19 $PY tools/gomea/phase1bn_a3_report.py "$REPORT" \
    --base-1000s "$OUT/$NAME" --partb-gpgomea "$PARTB/phase1f-B-gpgomea" \
    --partb-datasets "$PARTB/datasets" --gpgomea-1000s "$PARTNER/phase1bn-gpgomea-1000s" \
    --moses-1000s "$PARTNER/partB-moses-raw" --base-tls "$BASE_TLS" \
    >> "$OUT/report-a3.log" 2>&1
say "report done: exit $? ($REPORT)"
say "all done"
