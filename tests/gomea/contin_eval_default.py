"""The "contin_eval" event of the GOMEA log and the reference logs of the identity tests.

Since 2026-12-22 the default `--contin-eval auto` evaluates the programs of a table regression
problem by columns (server round 24, `docs/gomea/SERVER-ROUND24-PREREGISTRATION.md`, section 10).
A run of this type with `--gomea-log` now ends with one "contin_eval" event: the counters of the
column evaluator. The reference logs of the `test_*_identity.py` modules come from commits before
the option existed, so they cannot have this event. All other events, the scores and the programs
must stay the same: these tests now also compare the column path with their references.

`without_final_contin_eval` removes the event only when it is the last line. All other lines stay,
so a "contin_eval" event in another position still fails the comparison.
`tests/moses/scoring/test_contin_columns.py` tests the event itself.
"""

from __future__ import annotations

import json


def without_final_contin_eval(lines: list[str]) -> list[str]:
    """`lines` (one JSON event on each line) without a last "contin_eval" event."""
    if lines and json.loads(lines[-1]).get("type") == "contin_eval":
        return lines[:-1]
    return lines
