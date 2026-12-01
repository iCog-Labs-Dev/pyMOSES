"""Server round 18 (phase 1bm): the design of ``SERVER-ROUND18-PREREGISTRATION.md`` ("Arm",
"Contrasts", "Rules", "Memory and time"), for the tests of the configuration
(``tests/server/test_plan18.py``), the runner (``test_round18_runner.py``) and the report
(``test_round18_report.py``).

One new arm, HC-TLS-PEN: the HC-TLS flags of round 17 with the complexity penalty of BASE-TLS in
HC's step choice (``-a hc-capped`` with no deme cap and ``--gomea-accept-complexity-ratio
0.125``). Each run pairs with two partner runs of the same dataset, split and budget: BASE-TLS of
round 16 (``../gomea-results/phase1bk/``) and HC-TLS of round 17 (``../gomea-results/phase1bl/``).
"""

from __future__ import annotations

DS6 = ["Air", "Con", "EnC", "EnH", "Tow", "Yac"]  # every family with verdicts (60 pairs)
DS7 = ["Air", "Con", "Dow", "EnC", "EnH", "Tow", "Yac"]
SPLITS = list(range(81, 91))
HALF_SPLITS = SPLITS[:5]
SMOKE_SPLITS = [1, 2]  # old splits: the smoke never uses splits 81-90
# the HC-TLS flags of round 17 (round17_design.HC_TLS_ARGV)
HC_TLS_ARGV = ["-a", "hc", "--knob-probe-baseline", "reduced", "--linear-scaling", "terms",
               "--const-opt", "none"]
# HC-TLS-PEN ("Arm"): -a hc-capped with no --gomea-max-evals-per-deme and no --gomea-deme-share
# (no deme cap), and the acceptance penalty of BASE-TLS
HC_TLS_PEN_ARGV = ["-a", "hc-capped", "--knob-probe-baseline", "reduced", "--linear-scaling",
                   "terms", "--const-opt", "none", "--gomea-accept-complexity-ratio", "0.125"]
ARMS = {
    "HC-TLS-PEN": (HC_TLS_PEN_ARGV, 20000),
    "HC-TLS-PEN-100K": (HC_TLS_PEN_ARGV, 100000),
}
# the two partner arms of each arm: BASE-TLS of round 16, then HC-TLS of round 17
PARTNERS = {"HC-TLS-PEN": ["BASE-TLS", "HC-TLS"],
            "HC-TLS-PEN-100K": ["BASE-TLS-100K", "HC-TLS-100K"]}
MANIFESTS = ["sr.json", "sr-100K.json", "sr-Dow.json"]  # the order of phase_run.sh
# "Memory and time": the limits, W and wall caps of round 17 (round17_design.MB, WALL_CAP_S)
MB = {"sr.json": 4096, "sr-Dow.json": 8192, "sr-100K.json": 6553}
WALL_CAP_S = {"sr.json": 36000, "sr-Dow.json": 36000, "sr-100K.json": 72000}
DATASETS_OF = {"sr.json": DS6, "sr-Dow.json": ["Dow"],
               "sr-100K.json": ["Tow"] + [d for d in DS6 if d != "Tow"]}
PARTNER_ROUNDS = ["phase1bk", "phase1bl"]  # round 16, round 17


def partner_dirs(prefix16: str, prefix17: str) -> list[str]:
    """The six partner directories: the three result directories of round 16, then those of
    round 17 (relative to the repository root, as phase_run.sh runs the report)."""
    return ([f"../gomea-results/{prefix16}/{prefix16}-{x}" for x in ("sr", "sr-100K", "sr-Dow")]
            + [f"../gomea-results/{prefix17}/{prefix17}-{x}" for x in ("sr", "sr-100K", "sr-Dow")])


REAL_PARTNER_DIRS = partner_dirs("phase1bk", "phase1bl")
SMOKE_PARTNER_DIRS = partner_dirs("server-smoke18-1bk", "server-smoke18-1bl")


def arms_of(name: str) -> list[str]:
    big = name == "sr-100K.json"
    return [a for a in ARMS if a.endswith("-100K") == big]


B20 = ["basetls-vs-hctlspen", "BASE-TLS", "HC-TLS-PEN"]
B100 = ["basetls100k-vs-hctlspen100k", "BASE-TLS-100K", "HC-TLS-PEN-100K"]
H20 = ["hctlspen-vs-hctls", "HC-TLS-PEN", "HC-TLS"]
H100 = ["hctlspen100k-vs-hctls100k", "HC-TLS-PEN-100K", "HC-TLS-100K"]


def _c(base, metric, suffix=""):
    return [base[0] + suffix, *base[1:], metric]


# "Contrasts": primary (4), Holm across the 4: Q1 (test NMSE) and Q2 (size), at both budgets
PRIMARY = [_c(B20, "test_nmse"), _c(B100, "test_nmse"),
           _c(B20, "program_size", "-size"), _c(B100, "program_size", "-size")]
# secondary (one family): Q3 (HC-TLS-PEN vs HC-TLS on test NMSE, size and CPU at both budgets),
# then BASE-TLS vs HC-TLS-PEN on training NMSE and CPU at both budgets
SECONDARY = ([_c(h, m, x) for h in (H20, H100)
              for m, x in (("test_nmse", ""), ("program_size", "-size"), ("cpu_s", "-cpu"))]
             + [_c(b, m, x) for m, x in (("train_nmse", "-train"), ("cpu_s", "-cpu"))
                for b in (B20, B100)])


def _dow(base):
    """The Dow contrast of `base` (a per-dataset name of its own: linkage_report.check_spec)."""
    return ["dow-" + base[0], *base[1:], "test_nmse"]


def families() -> list[dict]:
    """The "contrast_families" of the pre-registration ("Contrasts"; Dow out of every verdict)."""
    return [
        {"name": "P", "role": "primary", "contrasts": PRIMARY},
        {"name": "S", "role": "secondary", "contrasts": SECONDARY},
        {"name": "D", "role": "descriptive", "per_dataset": True, "contrasts": PRIMARY},
        {"name": "DD", "role": "descriptive", "per_dataset": True, "problems": ["Dow"],
         "contrasts": [_dow(B20), _dow(H20)]},
    ]


def spec(phase: str, partner_dirs: list[str]) -> dict:
    """The spec.json of 1bm (`phase` "1bm") or of its smoke (`phase` "smoke18-1bm")."""
    return {
        "phase": phase,
        "metrics": {d: "test_nmse" for d in DS7},
        "primary": [],
        "extend": False,
        "pooled_problems": DS6,
        "partners": {"dirs": partner_dirs, "pairs": {a: list(PARTNERS[a]) for a in ARMS}},
        "contrast_families": families(),
        # round 17's rule: each arm to its round 16 partner of the same budget
        "anytime_ratios": {a: PARTNERS[a][0] for a in ARMS},
        "deme_table": True,
        "size_terms": True,
        "run_table": True,
    }
