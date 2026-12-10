#!/usr/bin/env bash
# Generic phase launcher. configs/gomea/<PHASE>/ holds spec.json (tools/gomea/phase_report.py)
# and the stage-1 manifests bool.json (benchmarks.gomea.runner) and/or sr.json
# (moses_sr_runner.py); optional extra stage-1 regression manifests sr-<name>.json (for arm
# sets that differ by dataset); optional stage-1 gp.json (stand-alone GP-GOMEA,
# gpgomea_sr_runner.py); optional extensions bool-ext-<task>.json, sr-ext-<dataset>.json,
# gp-ext-<dataset>.json. Server round 20: optional extra stage-1 GP-GOMEA manifests gp-<name>.json
# (after gp.json, in name order; gp-ext-* stay extensions), and a phase may have only gp
# manifests (no bool.json or sr.json). Server round 21: optional extra stage-1 Boolean manifests
# bool-<name>.json (for tasks with other seeds), not bool-ext-*.
# Runs stage 1 (Boolean first, then regression, never concurrently), reports stage 1, runs
# the extension of every problem with an "extend" primary contrast (one at a time), and
# reports stage 2 over all result directories.
#   [WORKERS=N] setsid nohup tools/gomea/phase_run.sh PHASE > ../gomea-results/PHASE.log 2>&1 &
# PHASE_CONFIG_DIR=DIR reads the manifests and spec.json from DIR, not configs/gomea/PHASE
# (server round 8: tools/gomea/set_final.py writes the resolved 1ax manifest into the state
# directory, so the choice never changes a tracked file). The results stay under PHASE.
# MANIFEST_WORKERS="NAME=N ..." (server round 9: the orchestrator sets it from the plan key
# manifest_per_run_mb) runs the manifest file NAME with N workers, not WORKERS; the manifests
# run one at a time, so its runs never run beside the runs of another manifest.
set -u
[ $# -eq 1 ] || { echo "usage: $0 PHASE" >&2; exit 2; }
P=$1
cd "$(dirname "$0")/../.."
R=../gomea-results
PY=.venv/bin/python
Q=${PHASE_CONFIG_DIR:-configs/gomea/$P}
W=${WORKERS:-16}
[ -f "$Q/spec.json" ] || { echo "no $Q/spec.json" >&2; exit 2; }
[ -f "$Q/bool.json" ] || [ -f "$Q/sr.json" ] || [ -f "$Q/gp.json" ] \
    || { echo "no $Q/bool.json, $Q/sr.json or $Q/gp.json" >&2; exit 2; }
mkdir -p "$R/$P"
dir_of() {  # result directory of a manifest
    case "$(basename "$1")" in
        bool*) $PY -m benchmarks.gomea.runner "$1" --dry-run | sed -n 's/^result directory: //p' ;;
        sr*|gp*) echo "$R/$P/$($PY -c 'import json,sys; print(json.load(open(sys.argv[1]))["name"])' "$1")" ;;
    esac
}
wfor() {  # workers of a manifest: its MANIFEST_WORKERS entry, else W
    local kv
    for kv in ${MANIFEST_WORKERS:-}; do
        [ "${kv%%=*}" = "$(basename "$1")" ] && { echo "${kv#*=}"; return; }
    done
    echo "$W"
}
wnote() { [ -n "${MANIFEST_WORKERS:-}" ] && echo " workers $(wfor "$1")"; }  # log only
bench() { $PY -m benchmarks.gomea.runner "$1" --workers "$(wfor "$1")" --recursion-limit 100000 \
            --mem-limit-mb 3072 >> "$R/$P-bench.log" 2>&1; }
sr() { $PY tools/gomea/moses_sr_runner.py "$1" "$R/$P" --workers "$(wfor "$1")" >> "$R/$P-sr.log" 2>&1; }
gp() { $PY tools/gomea/gpgomea_sr_runner.py "$1" "$R/$P" --workers "$(wfor "$1")" >> "$R/$P-gp.log" 2>&1; }
run() { case "$(basename "$1")" in bool*) bench "$1" ;; sr*) sr "$1" ;; gp*) gp "$1" ;; esac; }
# Server round 20 (RV16 F2): a runner that exits non-zero is logged here and in
# $R/$P/runner-errors.txt, the phase goes on with the next manifest, and phase_run.sh exits 3
# at the end (after the reports), so the orchestrator retries the phase once and then marks it
# failed. The runners skip the runs that already have a summary.
# Server round 21 (review R1): the Boolean runner also exits 1 when it ended every run but one
# or more runs are not "ok" (timeout or error; benchmarks/gomea/runner.py, run_manifest). That
# is a result, not a runner failure: when a Boolean runner exits 1, its dry run passes the code
# check and says every run is complete (a summary each), phase_run.sh logs the manifest in
# $R/$P/runs-not-ok.txt and goes on without exit 3. Any other non-zero exit stays an F2 failure.
RUNNER_FAIL=0
bool_all_done() {  # the dry run: code check ok and "already complete: N/N"
    local out
    out=$($PY -m benchmarks.gomea.runner "$1" --dry-run 2>/dev/null) || return 1
    printf '%s\n' "$out" | grep -Eq '^already complete: ([0-9]+)/\1$'
}
runrc() {
    run "$1"
    local rc=$?
    case "$(basename "$1")" in
        bool*) if [ $rc -eq 1 ] && bool_all_done "$1"; then
                   echo "runs not ok (runner exit 1, every run ended) for $1 $(date -Is)" \
                       | tee -a "$R/$P/runs-not-ok.txt"
                   return 0
               fi ;;
    esac
    if [ $rc -ne 0 ]; then
        echo "runner exit $rc for $1 $(date -Is)" | tee -a "$R/$P/runner-errors.txt"
        RUNNER_FAIL=1
    fi
}
echo "start $(date -Is)"
D1=""
for m in "$Q/bool.json" "$Q"/bool-*.json "$Q/sr.json" "$Q"/sr-*.json "$Q/gp.json" \
         "$Q"/gp-*.json; do
    [ -f "$m" ] || continue
    case "$(basename "$m")" in sr-ext-*|gp-ext-*|bool-ext-*) continue ;; esac  # stage 2
    echo "run $m $(date -Is)$(wnote "$m")"
    runrc "$m"
    D1="${D1:+$D1,}$(dir_of "$m")"
done
echo "stage 1 done $(date -Is)"
$PY tools/gomea/phase_report.py --stage 1 "$Q/spec.json" "$R/$P/report-stage1" "$D1"
V=$R/$P/report-stage1/verdict.json
# problems with an "extend" primary contrast
EXTP=$($PY -c '
import json, sys
spec, v = json.load(open(sys.argv[1])), json.load(open(sys.argv[2]))
print(" ".join(sorted({p for p, n, *_ in spec["primary"] if v.get(f"{p}:{n}") == "extend"})))
' "$Q/spec.json" "$V" 2>/dev/null)
D2=$D1; EXT=no
for t in $EXTP; do
    for m in "$Q/bool-ext-$t.json" "$Q/sr-ext-$t.json" "$Q/gp-ext-$t.json"; do
        [ -f "$m" ] || continue
        echo "extend $t: $m $(date -Is)$(wnote "$m")"
        runrc "$m"
        D2="$D2,$(dir_of "$m")"; EXT=yes
    done
done
if [ "$EXT" = yes ]; then
    $PY tools/gomea/phase_report.py --stage 2 "$Q/spec.json" "$R/$P/report-stage2" "$D2"; fi
echo "all done $(date -Is)"
if [ $RUNNER_FAIL -ne 0 ]; then echo "a runner exited non-zero (see $R/$P/runner-errors.txt)"; exit 3; fi
