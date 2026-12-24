# Sourced by start.sh, stop.sh and status.sh: REPO, RES, PLAN, SD from
# "--plan round|smoke|round2|smoke2|round3|smoke3|round4|smoke4|round5|smoke5|round6|smoke6|round7|smoke7|round8|smoke8|round9|smoke9|round10|smoke10|round11|smoke11|round12|smoke12|round13|smoke13|round14|smoke14|round15|smoke15|round15b|smoke15b|round16|smoke16|round16b|smoke16b|round17|smoke17|round17b|smoke17b|round18|smoke18|round18b|smoke18b|round19|smoke19|round19b|smoke19b|round20|smoke20|round20b|round20c|FILE" (default round; env PLAN
# works too, e.g. PLAN=round2 or PLAN=tools/server/plan2.json).
#   and --plan round21 (server round 21: start it only after round20c is DONE; docs/gomea/SERVER-RUN.md).
#   and --plan round22 (server round 22: start it only after round21 is DONE; docs/gomea/SERVER-RUN.md).
#   and --plan round22b (level B for maj5: round22 chains to it; it starts only after round22 is DONE).
#   and --plan round23 (CPU profile of BASE-TLS at 100K: round22b chains to it; it starts only after round22b is DONE).
#   and --plan round24 (column evaluator for regression: started by hand; it starts only after round23 is DONE).
#   and --plan round25 (RT against LT-B, both with columns: started by hand; it starts only after round24 is DONE).
#   and --plan round26 (memo of standalone reductions: started by hand; it starts only after round25 is DONE).
#   and --plan round27 (NP against RT, both with columns: started by hand; it starts only after round26 is DONE).
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
RES=$REPO/../gomea-results
PY3=$REPO/.venv/bin/python; [ -x "$PY3" ] || PY3=python3
PLAN_ARG=${PLAN:-round}
ARGS=()
while [ $# -gt 0 ]; do
    case "$1" in
        --plan) PLAN_ARG=$2; shift 2 ;;
        --plan=*) PLAN_ARG=${1#--plan=}; shift ;;
        *) ARGS+=("$1"); shift ;;
    esac
done
case "$PLAN_ARG" in
    round) PLAN=$REPO/tools/server/plan.json ;;
    smoke) PLAN=$REPO/tools/server/plan-smoke.json ;;
    round2) PLAN=$REPO/tools/server/plan2.json ;;
    smoke2) PLAN=$REPO/tools/server/plan2-smoke.json ;;
    round3) PLAN=$REPO/tools/server/plan3.json ;;
    smoke3) PLAN=$REPO/tools/server/plan3-smoke.json ;;
    round4) PLAN=$REPO/tools/server/plan4.json ;;
    smoke4) PLAN=$REPO/tools/server/plan4-smoke.json ;;
    round5) PLAN=$REPO/tools/server/plan5.json ;;
    smoke5) PLAN=$REPO/tools/server/plan5-smoke.json ;;
    round6) PLAN=$REPO/tools/server/plan6.json ;;
    smoke6) PLAN=$REPO/tools/server/plan6-smoke.json ;;
    round7) PLAN=$REPO/tools/server/plan7.json ;;
    smoke7) PLAN=$REPO/tools/server/plan7-smoke.json ;;
    round8) PLAN=$REPO/tools/server/plan8.json ;;
    smoke8) PLAN=$REPO/tools/server/plan8-smoke.json ;;
    round9) PLAN=$REPO/tools/server/plan9.json ;;
    smoke9) PLAN=$REPO/tools/server/plan9-smoke.json ;;
    round10) PLAN=$REPO/tools/server/plan10.json ;;
    smoke10) PLAN=$REPO/tools/server/plan10-smoke.json ;;
    round11) PLAN=$REPO/tools/server/plan11.json ;;
    smoke11) PLAN=$REPO/tools/server/plan11-smoke.json ;;
    round12) PLAN=$REPO/tools/server/plan12.json ;;
    smoke12) PLAN=$REPO/tools/server/plan12-smoke.json ;;
    round13) PLAN=$REPO/tools/server/plan13.json ;;
    smoke13) PLAN=$REPO/tools/server/plan13-smoke.json ;;
    round14) PLAN=$REPO/tools/server/plan14.json ;;
    smoke14) PLAN=$REPO/tools/server/plan14-smoke.json ;;
    round15) PLAN=$REPO/tools/server/plan15.json ;;
    smoke15) PLAN=$REPO/tools/server/plan15-smoke.json ;;
    round15b) PLAN=$REPO/tools/server/plan15b.json ;;
    smoke15b) PLAN=$REPO/tools/server/plan15b-smoke.json ;;
    round16) PLAN=$REPO/tools/server/plan16.json ;;
    smoke16) PLAN=$REPO/tools/server/plan16-smoke.json ;;
    round16b) PLAN=$REPO/tools/server/plan16b.json ;;
    smoke16b) PLAN=$REPO/tools/server/plan16b-smoke.json ;;
    round17) PLAN=$REPO/tools/server/plan17.json ;;
    smoke17) PLAN=$REPO/tools/server/plan17-smoke.json ;;
    round17b) PLAN=$REPO/tools/server/plan17b.json ;;
    smoke17b) PLAN=$REPO/tools/server/plan17b-smoke.json ;;
    round18) PLAN=$REPO/tools/server/plan18.json ;;
    smoke18) PLAN=$REPO/tools/server/plan18-smoke.json ;;
    round18b) PLAN=$REPO/tools/server/plan18b.json ;;
    smoke18b) PLAN=$REPO/tools/server/plan18b-smoke.json ;;
    round19) PLAN=$REPO/tools/server/plan19.json ;;
    smoke19) PLAN=$REPO/tools/server/plan19-smoke.json ;;
    round19b) PLAN=$REPO/tools/server/plan19b.json ;;
    smoke19b) PLAN=$REPO/tools/server/plan19b-smoke.json ;;
    round20) PLAN=$REPO/tools/server/plan20.json ;;
    smoke20) PLAN=$REPO/tools/server/plan20-smoke.json ;;
    round20b) PLAN=$REPO/tools/server/plan20b.json ;;
    round20c) PLAN=$REPO/tools/server/plan20c.json ;;
    round21) PLAN=$REPO/tools/server/plan21.json ;;
    round22) PLAN=$REPO/tools/server/plan22.json ;;
    round22b) PLAN=$REPO/tools/server/plan22b.json ;;
    round23) PLAN=$REPO/tools/server/plan23.json ;;
    round24) PLAN=$REPO/tools/server/plan24.json ;;
    round25) PLAN=$REPO/tools/server/plan25.json ;;
    round26) PLAN=$REPO/tools/server/plan26.json ;;
    round27) PLAN=$REPO/tools/server/plan27.json ;;
    *) PLAN=$(realpath "$PLAN_ARG") ;;
esac
[ -f "$PLAN" ] || { echo "no plan file $PLAN" >&2; exit 2; }
chain_cmd() { "$PY3" "$REPO/tools/server/chain.py" "$@"; }
# the state directory of a plan file
state_dir_of() {
    "$PY3" -c 'import json,sys; print(json.load(open(sys.argv[1])).get("state_dir", "server-run"))' "$1" 2>/dev/null || echo server-run
}
SD=$RES/$(state_dir_of "$PLAN")
# prints "PID PGID PLAN_FILE" for each live orchestrator of the chain of this plan, or nothing
chain_live() {
    local out
    out=$(chain_cmd live "$PLAN") && [ -n "$out" ] && echo "$out"
}
