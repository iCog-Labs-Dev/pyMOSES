#!/usr/bin/env bash
# Phase 1bn, amendment A2 (docs/gomea/PHASE1BN-PREREGISTRATION.md, "Amendment A2"), on this machine.
#
#   setsid nohup bash tools/gomea/run_phase1bn_a2.sh > /dev/null 2>&1 &
#
# Steps, one at a time, every command at nice 19:
#   1. Checks. The splits 81-90 (phase 1bn) and 1-10 (part B) of the 7 datasets, the A1 run
#      folders, the part B run folders, the round 16 BASE-TLS folders and the patched GP-GOMEA
#      binary (its SHA-256 must be the manifests' "binary_sha256") must exist. The script refuses
#      to start when a new run folder (phase1bn-gpgomea-ls/runs, phase1bn-gpgomea-1000s/runs,
#      partB-moses-raw/runs) has content, when the report folder has one of the report files, or
#      when its PID file names a live process. It never deletes a file, and it writes nothing into
#      the A1 run folders or the part B folders.
#   2. GPG-LS-20K: gpgomea_sr_runner.py, configs/gomea/phase1bn/phase1bn-gpgomea-ls.json, 6 workers.
#   3. The offline rescoring of the part B MOSES runs (rescore_moses_raw.py) into partB-moses-raw.
#   4. GPG-NOLS-1000S: gpgomea_sr_runner.py, configs/gomea/phase1bn/phase1bn-gpgomea-1000s.json,
#      with W = floor((MemAvailable MB - 1000) / 1000) workers, from 1 to 6, read from
#      /proc/meminfo at the start of this step and logged.
#   5. The report: phase1bn_a2_report.py into docs/gomea/phase1bn-results/a2/.
#
# Output root ../gomea-results/phase1bn (from the repository root), beside the A1 runs: the new
# run folders phase1bn-gpgomea-ls/, phase1bn-gpgomea-1000s/ and partB-moses-raw/, the logs
# run_phase1bn_a2.log (this script), gpgomea-ls.log, rescore.log, gpgomea-1000s.log and
# report-a2.log, the PID file run_phase1bn_a2.pid (stop the phase with: kill -- -PGID) and
# tmp-a2/ (TMPDIR of the runs). The runner logs print the NMSE of each run.
#
# Environment (only for a smoke run; the defaults are the phase):
#   PHASE1BN_OUT             output root of the new runs (default ../gomea-results/phase1bn)
#   PHASE1BN_REPORT          report folder (default docs/gomea/phase1bn-results/a2)
#   PHASE1BN_ONLY_LS         a run id regex for --only of GPG-LS-20K (default: all runs)
#   PHASE1BN_ONLY_1000S      a run id regex for --only of GPG-NOLS-1000S (default: all runs)
#   PHASE1BN_SMOKE_TIME_S    SMOKE ONLY: replaces --time 1000 of GPG-NOLS-1000S by this value in
#                            a copy of the manifest under OUT/smoke-manifests/. The script refuses
#                            it unless PHASE1BN_OUT and PHASE1BN_REPORT are both set to other
#                            folders than the defaults, so the full run cannot use it by mistake.
#   PHASE1BN_A1_ROOT         the A1 output root, read only (default ../gomea-results/phase1bn)
#   PHASE1BN_BASE_TLS        the round 16 folders, comma-separated (default: the two b16b folders)
set -u
cd "$(dirname "$0")/../.." || exit 2
PY=.venv/bin/python
CFG=configs/gomea/phase1bn
DEF_OUT=../gomea-results/phase1bn
DEF_REPORT=docs/gomea/phase1bn-results/a2
OUT=${PHASE1BN_OUT:-$DEF_OUT}
REPORT=${PHASE1BN_REPORT:-$DEF_REPORT}
A1=${PHASE1BN_A1_ROOT:-../gomea-results/phase1bn}
PARTB=../gomea-results/phase1f
B16=../pyMoses-suite-tmp/round17/server/b16b/gomea-results/phase1bk
BASE_TLS=${PHASE1BN_BASE_TLS:-$B16/phase1bk-sr,$B16/phase1bk-sr-Dow}
SMOKE_T=${PHASE1BN_SMOKE_TIME_S:-}
DATASETS=(Air Con EnC EnH Tow Yac Dow)
REPORT_FILES=(contrasts.csv medians.csv run_health.csv curves_by_dataset.json curves_pooled.json)

same_dir() { [ "$(realpath -m "$1")" = "$(realpath -m "$2")" ]; }
early() { echo "REFUSED: $*" >&2; exit 1; }  # before the log exists: nothing is written
if [ -n "$SMOKE_T" ]; then
    [[ "$SMOKE_T" =~ ^[1-9][0-9]*$ ]] || early "PHASE1BN_SMOKE_TIME_S must be a positive integer"
    { [ -z "${PHASE1BN_OUT:-}" ] || same_dir "$OUT" "$DEF_OUT"; } \
        && early "PHASE1BN_SMOKE_TIME_S needs PHASE1BN_OUT set to a folder other than $DEF_OUT"
    { [ -z "${PHASE1BN_REPORT:-}" ] || same_dir "$REPORT" "$DEF_REPORT"; } \
        && early "PHASE1BN_SMOKE_TIME_S needs PHASE1BN_REPORT set to a folder other than $DEF_REPORT"
fi

mkdir -p "$OUT" || exit 2
LOG=$OUT/run_phase1bn_a2.log
PIDF=$OUT/run_phase1bn_a2.pid
say() { echo "[$(date -Is)] $*" | tee -a "$LOG" >&2; }
refuse() { say "REFUSED: $*"; exit 1; }
has_content() { [ -d "$1" ] && [ -n "$(ls -A "$1" 2>/dev/null)" ]; }

# ---- 1. checks (nothing is written but the log until they all pass)
if [ -f "$PIDF" ]; then
    old=$(sed -n 's/^pid=//p' "$PIDF")
    [ -n "$old" ] && kill -0 "$old" 2>/dev/null && refuse "$PIDF names the live process $old"
fi
for d in "$OUT/phase1bn-gpgomea-ls/runs" "$OUT/phase1bn-gpgomea-1000s/runs" \
         "$OUT/partB-moses-raw/runs"; do
    has_content "$d" && refuse "$d has content; this script does not resume or delete runs"
done
for f in "${REPORT_FILES[@]}"; do
    [ -e "$REPORT/$f" ] && refuse "$REPORT/$f exists; this script does not overwrite a report"
done
for a in "${DATASETS[@]}"; do
    cmp -s "../gomea-results/phase1bn/datasets/$a/splits/splits.json" "data/gomea-sr/$a/splits.json" \
        || refuse "phase 1bn splits.json of $a is missing or differs from data/gomea-sr"
    for s in $(seq 81 90); do
        [ -s "../gomea-results/phase1bn/datasets/$a/splits/s$s/trainval.dat" ] \
            || refuse "no phase 1bn split $a s$s"
    done
    for s in $(seq 1 10); do
        for f in train.csv val.csv test.csv trainval.dat test.dat; do
            [ -s "$PARTB/datasets/$a/splits/s$s/$f" ] || refuse "no $PARTB/datasets/$a/splits/s$s/$f"
        done
        [ -s "$PARTB/phase1f-B-moses/runs/${a}__MOSES-CPP__s$s/candidates.json" ] \
            || refuse "no part B MOSES run $a s$s"
        [ -s "$PARTB/phase1f-B-gpgomea/runs/${a}__GPG-IMS4__s$s/summary.json" ] \
            || refuse "no part B GP-GOMEA run $a s$s"
    done
done
for d in "$A1/phase1bn-gpgomea/runs" "$A1/phase1bn-moses/runs"; do
    has_content "$d" || refuse "no A1 runs in $d"
done
IFS=, read -r -a BT <<< "$BASE_TLS"
for d in "${BT[@]}"; do [ -d "$d/runs" ] || refuse "no BASE-TLS folder $d/runs"; done
for m in phase1bn-gpgomea-ls phase1bn-gpgomea-1000s; do
    read -r bin sha < <($PY -c 'import json,sys; a=list(json.load(open(sys.argv[1]))["arms"].values())[0]; print(a["binary"], a["binary_sha256"])' "$CFG/$m.json")
    [ -x "$bin" ] || refuse "binary $bin of $m is not executable"
    [ "$(sha256sum < "$bin" | cut -d' ' -f1)" = "$sha" ] || refuse "binary $bin of $m: SHA-256 is not $sha"
done

# ---- start
echo "pid=$$ pgid=$(ps -o pgid= -p $$ | tr -d ' ') start=$(date -Is)" > "$PIDF"
export TMPDIR=$OUT/tmp-a2
mkdir -p "$TMPDIR"
say "start: git $(git rev-parse --short HEAD) $(git status --porcelain --untracked-files=no | wc -l) changed tracked files; out $OUT; report $REPORT; A1 $A1"
M1000=$CFG/phase1bn-gpgomea-1000s.json
if [ -n "$SMOKE_T" ]; then
    mkdir -p "$OUT/smoke-manifests"
    M1000=$OUT/smoke-manifests/phase1bn-gpgomea-1000s.json
    $PY -c '
import json, sys
m = json.load(open(sys.argv[1]))
for a in m["arms"].values():
    i = a["argv"].index("--time")
    a["argv"][i + 1] = sys.argv[3]
json.dump(m, open(sys.argv[2], "w"), indent=2)' "$CFG/phase1bn-gpgomea-1000s.json" "$M1000" "$SMOKE_T" \
        || refuse "cannot write the smoke manifest"
    say "SMOKE: GPG-NOLS-1000S runs with --time $SMOKE_T ($M1000), not 1000"
fi
only_ls=(); [ -n "${PHASE1BN_ONLY_LS:-}" ] && only_ls=(--only "$PHASE1BN_ONLY_LS")
only_t=(); [ -n "${PHASE1BN_ONLY_1000S:-}" ] && only_t=(--only "$PHASE1BN_ONLY_1000S")

# ---- 2. GPG-LS-20K
say "GPG-LS-20K: $CFG/phase1bn-gpgomea-ls.json, 6 workers, only '${PHASE1BN_ONLY_LS:-}'"
nice -n 19 $PY tools/gomea/gpgomea_sr_runner.py "$CFG/phase1bn-gpgomea-ls.json" "$OUT" \
    --workers 6 "${only_ls[@]}" >> "$OUT/gpgomea-ls.log" 2>&1
say "GPG-LS-20K done: exit $?"

# ---- 3. the offline rescoring of part B MOSES
nice -n 19 $PY tools/gomea/rescore_moses_raw.py "$PARTB/phase1f-B-moses" "$PARTB/datasets" \
    "$OUT/partB-moses-raw" >> "$OUT/rescore.log" 2>&1
say "rescoring done: exit $? ($(tail -1 "$OUT/rescore.log"))"

# ---- 4. GPG-NOLS-1000S with the workers that the free memory allows
AVAIL=$(awk '/^MemAvailable:/ {print int($2 / 1024)}' /proc/meminfo)
W=$(( (AVAIL - 1000) / 1000 ))
[ "$W" -lt 1 ] && W=1
[ "$W" -gt 6 ] && W=6
say "GPG-NOLS-1000S: $M1000, MemAvailable $AVAIL MB, workers $W, only '${PHASE1BN_ONLY_1000S:-}'"
nice -n 19 $PY tools/gomea/gpgomea_sr_runner.py "$M1000" "$OUT" --workers "$W" "${only_t[@]}" \
    >> "$OUT/gpgomea-1000s.log" 2>&1
say "GPG-NOLS-1000S done: exit $?"

# ---- 5. the report
nice -n 19 $PY tools/gomea/phase1bn_a2_report.py "$REPORT" \
    --gpgomea "$A1/phase1bn-gpgomea" --gpgomea-ls "$OUT/phase1bn-gpgomea-ls" \
    --moses "$A1/phase1bn-moses" --base-tls "$BASE_TLS" \
    --gpgomea-1000s "$OUT/phase1bn-gpgomea-1000s" --partb-gpgomea "$PARTB/phase1f-B-gpgomea" \
    --partb-datasets "$PARTB/datasets" --moses-1000s "$OUT/partB-moses-raw" \
    >> "$OUT/report-a2.log" 2>&1
say "report done: exit $? ($REPORT)"
say "all done"
