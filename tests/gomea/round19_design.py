"""Server round 19 (phase 1bo): the design of ``SERVER-ROUND19-PREREGISTRATION.md`` ("Rules",
"Arms", "Contrasts", "Memory and time"), for the tests of the configuration
(``tests/server/test_plan19.py``) and the report (``test_round19_report.py``).

**The arms.** The round 16 BASE-TLS argv (``configs/gomea/phase1bk/sr.json``, with
``--gomea-trace 1``) plus the flags of one contin move: TLS-STEP (``--const-opt-during step``),
TLS-MUT (``--const-opt-during mutate``), and at 20,000 only the tolerance arms TLS-STEP-TOL and
TLS-MUT-TOL (``--const-opt-tolerance 1e-4``). The cap (``--const-opt-move-share``) keeps its
default, 0.1. Each run pairs with the round 16 BASE-TLS run of the same dataset, split and budget
(``../gomea-results/phase1bk/``).

**The plans (the agent's choice, by the rule of rounds 16 to 18).** The estimate is about 45-60
h, more than 20 h for one plan, so the round has two plans that chain. As in round 18 they are
split by arm, not by splits: plan19 runs S0 and the STEP arms (``configs/gomea/phase1bo-a``:
the full spec, the three manifests with the STEP arms only; an interim report), and plan19b runs
the full config (``configs/gomea/phase1bo``): the runner keeps the 200 STEP runs (the same
result directories) and runs the 200 MUT runs; the final report covers all 400 runs. Unlike
round 18, both plans are one phase with one spec, because the primary family of the
pre-registration (Holm across 4) has STEP and MUT contrasts.
"""

from __future__ import annotations

DS6 = ["Air", "Con", "EnC", "EnH", "Tow", "Yac"]  # every family with verdicts (60 pairs)
DS7 = ["Air", "Con", "Dow", "EnC", "EnH", "Tow", "Yac"]
SPLITS = list(range(81, 91))
SMOKE_SPLITS = [1, 2]  # old splits: the smoke never uses splits 81-90
MANIFESTS = ["sr.json", "sr-100K.json", "sr-Dow.json"]  # the order of phase_run.sh
DATASETS_OF = {"sr.json": DS6, "sr-Dow.json": ["Dow"],
               "sr-100K.json": ["Tow"] + [d for d in DS6 if d != "Tow"]}

# the round 16 BASE-TLS argv (configs/gomea/phase1bk/sr.json)
BASE_TLS_ARGV = ["-a", "gomea", "--gomea-fos", "lt-b", "--gomea-pop-size", "dynamic",
                 "--hc-fraction-of-nn", "0.05", "--gomea-skip-inactive", "0",
                 "--gomea-genotype-memo", "1", "--gomea-contin", "copy",
                 "--knob-probe-baseline", "reduced", "--linear-scaling", "terms",
                 "--const-opt", "none", "--gomea-accept-complexity-ratio", "0.125",
                 "--gomea-deme-store", "accepted", "--gomea-trace", "1"]
STEP = ["--const-opt-during", "step"]
MUT = ["--const-opt-during", "mutate"]
TOL = ["--const-opt-tolerance", "1e-4"]  # HC's minimum improvement for regression
STEP_ARGV = BASE_TLS_ARGV + STEP
MUT_ARGV = BASE_TLS_ARGV + MUT
STEP_TOL_ARGV = BASE_TLS_ARGV + STEP + TOL
MUT_TOL_ARGV = BASE_TLS_ARGV + MUT + TOL
ARMS = {
    "TLS-STEP": (STEP_ARGV, 20000),
    "TLS-MUT": (MUT_ARGV, 20000),
    "TLS-STEP-TOL": (STEP_TOL_ARGV, 20000),
    "TLS-MUT-TOL": (MUT_TOL_ARGV, 20000),
    "TLS-STEP-100K": (STEP_ARGV, 100000),
    "TLS-MUT-100K": (MUT_ARGV, 100000),
}
# plan19 (phase1bo-a): the STEP arms; plan19b (phase1bo): all arms
STEP_ARMS = ["TLS-STEP", "TLS-STEP-TOL", "TLS-STEP-100K"]
MUT_ARMS = ["TLS-MUT", "TLS-MUT-TOL", "TLS-MUT-100K"]
# the partner of each arm: BASE-TLS of round 16 of the same budget
PARTNERS = {a: ("BASE-TLS-100K" if a.endswith("-100K") else "BASE-TLS") for a in ARMS}
# "Memory and time": the round 16 BASE-TLS limits and wall cap
MB = {"sr.json": 5120, "sr-Dow.json": 8192, "sr-100K.json": 8192}
WALL_CAP_S = {"sr.json": 36000, "sr-Dow.json": 36000, "sr-100K.json": 36000}


def arms_of(name: str, arms=ARMS) -> list[str]:
    """The arms of manifest `name`, in the order of `arms`."""
    big = name == "sr-100K.json"
    return [a for a in arms if a.endswith("-100K") == big]


def partner_dirs(*prefixes: str) -> list[str]:
    """The partner directories: the three result directories of each prefix, in order (relative
    to the repository root, as phase_run.sh runs the report)."""
    return [f"../gomea-results/{p}/{p}-{x}" for p in prefixes for x in ("sr", "sr-100K", "sr-Dow")]


REAL_PARTNER_DIRS = partner_dirs("phase1bk")
SMOKE_PARTNER_DIRS = partner_dirs("server-smoke19-1bk")


def _c(base, metric, suffix=""):
    return [base[0] + suffix, *base[1:], metric]


def _dow(base):
    """The Dow contrast of `base` (a per-dataset name of its own: linkage_report.check_spec)."""
    return ["dow-" + base[0], *base[1:], "test_nmse"]


S20 = ["step-vs-basetls", "TLS-STEP", "BASE-TLS"]
S100 = ["step100k-vs-basetls100k", "TLS-STEP-100K", "BASE-TLS-100K"]
M20 = ["mut-vs-basetls", "TLS-MUT", "BASE-TLS"]
M100 = ["mut100k-vs-basetls100k", "TLS-MUT-100K", "BASE-TLS-100K"]
ST20 = ["steptol-vs-basetls", "TLS-STEP-TOL", "BASE-TLS"]
MT20 = ["muttol-vs-basetls", "TLS-MUT-TOL", "BASE-TLS"]
SM20 = ["step-vs-mut", "TLS-STEP", "TLS-MUT"]
SM100 = ["step100k-vs-mut100k", "TLS-STEP-100K", "TLS-MUT-100K"]
STS = ["steptol-vs-step", "TLS-STEP-TOL", "TLS-STEP"]
MTM = ["muttol-vs-mut", "TLS-MUT-TOL", "TLS-MUT"]
SIZE_CPU = (("program_size", "-size"), ("cpu_s", "-cpu"))

# primary (4), Holm across the 4: STEP and MUT against BASE-TLS on test NMSE, at both budgets
PRIMARY = [_c(x, "test_nmse") for x in (S20, S100, M20, M100)]
# the tolerance family (2), Holm across the 2: it cannot change a primary verdict
TOLERANCE = [_c(x, "test_nmse") for x in (ST20, MT20)]
# secondary (one family): each arm against BASE-TLS on training NMSE, size and CPU (both
# budgets; the tolerance arms at 20,000); STEP against MUT on test NMSE at both budgets; each
# tolerance arm against its strict arm on test NMSE, size and CPU (20,000)
SECONDARY = ([_c(x, m, s) for x in (S20, S100, M20, M100, ST20, MT20)
              for m, s in (("train_nmse", "-train"), *SIZE_CPU)]
             + [_c(x, "test_nmse") for x in (SM20, SM100)]
             + [_c(x, m, s) for x in (STS, MTM) for m, s in (("test_nmse", ""), *SIZE_CPU)])


def families() -> list[dict]:
    """The "contrast_families" (Dow out of every verdict)."""
    return [
        {"name": "P", "role": "primary", "contrasts": PRIMARY},
        {"name": "T", "role": "secondary", "contrasts": TOLERANCE},
        {"name": "S", "role": "secondary", "contrasts": SECONDARY},
        {"name": "D", "role": "descriptive", "per_dataset": True,
         "contrasts": PRIMARY + TOLERANCE},
        {"name": "DD", "role": "descriptive", "per_dataset": True, "problems": ["Dow"],
         "contrasts": [_dow(x) for x in (S20, M20, ST20, MT20)]},
    ]


def spec(phase: str, partner_dirs: list[str]) -> dict:
    """The spec.json of 1bo and 1bo-a (`phase` "1bo") or of their smoke (`phase`
    "smoke19-1bo")."""
    return {
        "phase": phase,
        "metrics": {d: "test_nmse" for d in DS7},
        "primary": [],
        "extend": False,
        "pooled_problems": DS6,
        "partners": {"dirs": partner_dirs, "pairs": dict(PARTNERS)},
        "contrast_families": families(),
        # round 16's rule: each arm to BASE-TLS of the same budget
        "anytime_ratios": dict(PARTNERS),
        "deme_table": True,
        "moves_table": True,
        "size_terms": True,
        "run_table": True,
    }
