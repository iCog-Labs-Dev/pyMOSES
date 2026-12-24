#!/usr/bin/env bash
# State, the chain (each plan's state and bundle), current phase and workers, step table, last
# events, resources, scoreboard.
#   bash tools/server/status.sh [--plan round|smoke|round2|smoke2|round3|smoke3|round4|smoke4|round5|smoke5|round6|smoke6|round7|smoke7|round8|smoke8|round9|smoke9|round10|smoke10|round11|smoke11|round12|smoke12|round13|smoke13|round14|smoke14|round15|smoke15|round15b|smoke15b|round16|smoke16|round16b|smoke16b|round17|smoke17|round17b|smoke17b|round18|smoke18|round18b|smoke18b|round19|smoke19|round19b|smoke19b|round20|smoke20|round20b|round20c|FILE]
#   and --plan round21 (server round 21: start it only after round20c is DONE; docs/gomea/SERVER-RUN.md)
#   and --plan round22 (server round 22: start it only after round21 is DONE; docs/gomea/SERVER-RUN.md)
#   and --plan round22b (level B for maj5: round22 chains to it; it starts only after round22 is DONE)
#   and --plan round23 (CPU profile of BASE-TLS at 100K: round22b chains to it; it starts only after round22b is DONE)
#   and --plan round24 (column evaluator for regression: started by hand; it starts only after round23 is DONE)
#   and --plan round25 (RT against LT-B, both with columns: started by hand; it starts only after round24 is DONE)
#   and --plan round26 (memo of standalone reductions: started by hand; it starts only after round25 is DONE)
#   and --plan round27 (NP against RT, both with columns: started by hand; it starts only after round26 is DONE)
set -u
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
cd "$REPO" && exec .venv/bin/python tools/server/orchestrate.py --plan "$PLAN" --status
