#!/usr/bin/env bash
# Phase 1bn (docs/gomea/PHASE1BN-PREREGISTRATION.md): C++ GP-GOMEA vs C++ MOSES at 20,000
# evaluations, on this machine.
#
#   setsid nohup bash tools/gomea/run_phase1bn.sh > /dev/null 2>&1 &
#
# Steps, one at a time, every command at nice 19:
#   1. Checks. The splits 81-90 of the 7 datasets (splits.json equal to data/gomea-sr), the two
#      binaries and the round 16 BASE-TLS folders must exist. The script refuses to start when a
#      run folder (phase1bn-gpgomea/runs, phase1bn-moses/runs) has content, when the report
#      folder has one of the report files (REPORT_FILES; the folder also holds the committed
#      GP-GOMEA patch and its note), or when the PID file names a live process. The GP-GOMEA
#      runner refuses a binary whose SHA-256 is not the manifest's "binary_sha256". It never
#      deletes a file.
#   2. GP-GOMEA: gpgomea_sr_runner.py, configs/gomea/phase1bn/phase1bn-gpgomea.json, 6 workers.
#   3. MOSES: moses_sr_runner.py, configs/gomea/phase1bn/phase1bn-moses.json, 6 workers.
#   4. The report: phase1bn_report.py into docs/gomea/phase1bn-results/.
#
# Output root ../gomea-results/phase1bn (from the repository root): the run folders
# phase1bn-gpgomea/ and phase1bn-moses/, the logs run_phase1bn.log (this script), gpgomea.log,
# moses.log and report.log, the PID file run_phase1bn.pid (the PID and the process group of this
# script; stop the phase with: kill -- -PGID), and tmp/ (TMPDIR of the runs).
# The runner logs print the NMSE of each run.
#
# Environment (only to point a smoke run somewhere else; the defaults are the phase):
#   PHASE1BN_OUT       output root (default ../gomea-results/phase1bn)
#   PHASE1BN_REPORT    report folder (default docs/gomea/phase1bn-results)
#   PHASE1BN_ONLY      a run id regex for the runners' --only (default: all runs)
#   PHASE1BN_BASE_TLS  the round 16 folders, comma-separated (default: the two b16b folders)
#   PHASE1BN_WORKERS   workers of each runner (default 6)
set -u
cd "$(dirname "$0")/../.." || exit 2
PY=.venv/bin/python
CFG=configs/gomea/phase1bn
OUT=${PHASE1BN_OUT:-../gomea-results/phase1bn}
REPORT=${PHASE1BN_REPORT:-docs/gomea/phase1bn-results}
ONLY=${PHASE1BN_ONLY:-}
B16=../pyMoses-suite-tmp/round17/server/b16b/gomea-results/phase1bk
BASE_TLS=${PHASE1BN_BASE_TLS:-$B16/phase1bk-sr,$B16/phase1bk-sr-Dow}
W=${PHASE1BN_WORKERS:-6}
DATASETS=(Air Con EnC EnH Tow Yac Dow)

mkdir -p "$OUT" || exit 2
LOG=$OUT/run_phase1bn.log
PIDF=$OUT/run_phase1bn.pid
say() { echo "[$(date -Is)] $*" | tee -a "$LOG" >&2; }
refuse() { say "REFUSED: $*"; exit 1; }
has_content() { [ -d "$1" ] && [ -n "$(ls -A "$1" 2>/dev/null)" ]; }
REPORT_FILES=(contrasts.csv medians.csv run_health.csv curves_by_dataset.json curves_pooled.json)

# ---- 1. checks (nothing is written but the log until they all pass)
if [ -f "$PIDF" ]; then
    old=$(sed -n 's/^pid=//p' "$PIDF")
    [ -n "$old" ] && kill -0 "$old" 2>/dev/null && refuse "$PIDF names the live process $old"
fi
for d in "$OUT/phase1bn-gpgomea/runs" "$OUT/phase1bn-moses/runs"; do
    has_content "$d" && refuse "$d has content; this script does not resume or delete runs"
done
for f in "${REPORT_FILES[@]}"; do
    [ -e "$REPORT/$f" ] && refuse "$REPORT/$f exists; this script does not overwrite a report"
done
DD=$($PY -c 'import json,sys; print(json.load(open(sys.argv[1]))["datasets_dir"])' \
    "$CFG/phase1bn-moses.json") || refuse "cannot read $CFG/phase1bn-moses.json"
for a in "${DATASETS[@]}"; do
    cmp -s "$DD/$a/splits/splits.json" "data/gomea-sr/$a/splits.json" \
        || refuse "$DD/$a/splits/splits.json is missing or differs from data/gomea-sr"
    for s in $(seq 81 90); do
        for f in train.csv val.csv test.csv trainval.dat test.dat; do
            [ -s "$DD/$a/splits/s$s/$f" ] || refuse "no $DD/$a/splits/s$s/$f"
        done
    done
done
for m in phase1bn-moses phase1bn-gpgomea; do
    b=$($PY -c 'import json,sys; print(*[a["binary"] for a in json.load(open(sys.argv[1]))["arms"].values()])' \
        "$CFG/$m.json")
    for x in $b; do [ -x "$x" ] || refuse "binary $x of $m is not executable"; done
done
IFS=, read -r -a BT <<< "$BASE_TLS"
for d in "${BT[@]}"; do [ -d "$d/runs" ] || refuse "no BASE-TLS folder $d/runs"; done

# ---- start
echo "pid=$$ pgid=$(ps -o pgid= -p $$ | tr -d ' ') start=$(date -Is)" > "$PIDF"
export TMPDIR=$OUT/tmp
mkdir -p "$TMPDIR"
say "start: git $(git rev-parse --short HEAD) $(git status --porcelain --untracked-files=no | wc -l) changed tracked files; out $OUT; report $REPORT; only '${ONLY}'; workers $W"
say "memory: $(free -m | awk '/^Mem:/ {print "total " $2 " MB, available " $7 " MB"}')"
only=()
[ -n "$ONLY" ] && only=(--only "$ONLY")

# ---- 2. GP-GOMEA, then 3. MOSES (never at the same time)
say "GP-GOMEA: $CFG/phase1bn-gpgomea.json"
nice -n 19 $PY tools/gomea/gpgomea_sr_runner.py "$CFG/phase1bn-gpgomea.json" "$OUT" \
    --workers "$W" "${only[@]}" >> "$OUT/gpgomea.log" 2>&1
say "GP-GOMEA done: exit $?"
say "MOSES: $CFG/phase1bn-moses.json"
nice -n 19 $PY tools/gomea/moses_sr_runner.py "$CFG/phase1bn-moses.json" "$OUT" \
    --workers "$W" "${only[@]}" >> "$OUT/moses.log" 2>&1
say "MOSES done: exit $?"

# ---- 4. the report
nice -n 19 $PY tools/gomea/phase1bn_report.py "$REPORT" --gpgomea "$OUT/phase1bn-gpgomea" \
    --moses "$OUT/phase1bn-moses" --base-tls "$BASE_TLS" >> "$OUT/report.log" 2>&1
say "report done: exit $? ($REPORT)"
say "all done"
