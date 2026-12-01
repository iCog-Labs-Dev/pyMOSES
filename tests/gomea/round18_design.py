"""Server round 18 (phases 1bm and 1bm-b): the design of ``SERVER-ROUND18-PREREGISTRATION.md``
("Arm", "Contrasts", "Rules", "Memory and time", amendments A1 and A2), for the tests of the
configuration (``tests/server/test_plan18.py``), the runner (``test_round18_runner.py``) and the
report (``test_round18_report.py``).

**Part A (phase 1bm, plan18).** One arm, HC-TLS-PEN: the HC-TLS flags of round 17 with the
complexity penalty of BASE-TLS in HC's step choice (``-a hc-capped`` with no deme cap and
``--gomea-accept-complexity-ratio 0.125``). Each run pairs with two partner runs of the same
dataset, split and budget: BASE-TLS of round 16 (``../gomea-results/phase1bk/``) and HC-TLS of
round 17 (``../gomea-results/phase1bl/``).

**Part B (phase 1bm-b, plan18b; amendment A1).** One arm, BASE-TLS-ALL: the round 16 BASE-TLS
argv with ``--gomea-deme-store all`` in place of ``--gomea-deme-store accepted``. Each run pairs
with BASE-TLS of round 16 and with HC-TLS-PEN of Part A (``../gomea-results/phase1bm/``). Part B
has its own config set, spec, report folder and Holm families, so it cannot change a Part A
verdict, and Part A can be reported when plan18 ends.
"""

from __future__ import annotations

DS6 = ["Air", "Con", "EnC", "EnH", "Tow", "Yac"]  # every family with verdicts (60 pairs)
DS7 = ["Air", "Con", "Dow", "EnC", "EnH", "Tow", "Yac"]
SPLITS = list(range(81, 91))
SMOKE_SPLITS = [1, 2]  # old splits: the smoke never uses splits 81-90
MANIFESTS = ["sr.json", "sr-100K.json", "sr-Dow.json"]  # the order of phase_run.sh
DATASETS_OF = {"sr.json": DS6, "sr-Dow.json": ["Dow"],
               "sr-100K.json": ["Tow"] + [d for d in DS6 if d != "Tow"]}

# ---- Part A: HC-TLS-PEN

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
# "Memory and time": the limits and W of round 17 (round17_design.MB); the wall caps of round 17,
# except 86,400 s for the 100,000 list (amendment A2; it was 72,000 s)
MB = {"sr.json": 4096, "sr-Dow.json": 8192, "sr-100K.json": 6553}
WALL_CAP_S = {"sr.json": 36000, "sr-Dow.json": 36000, "sr-100K.json": 86400}

# ---- Part B: BASE-TLS-ALL (amendment A1)

# the round 16 BASE-TLS argv (configs/gomea/phase1bk/sr.json) with --gomea-deme-store all
BASE_TLS_ARGV = ["-a", "gomea", "--gomea-fos", "lt-b", "--gomea-pop-size", "dynamic",
                 "--hc-fraction-of-nn", "0.05", "--gomea-skip-inactive", "0",
                 "--gomea-genotype-memo", "1", "--gomea-contin", "copy",
                 "--knob-probe-baseline", "reduced", "--linear-scaling", "terms",
                 "--const-opt", "none", "--gomea-accept-complexity-ratio", "0.125",
                 "--gomea-deme-store", "accepted", "--gomea-trace", "1"]
BASE_TLS_ALL_ARGV = [("all" if x == "accepted" else x) for x in BASE_TLS_ARGV]
ARMS_B = {
    "BASE-TLS-ALL": (BASE_TLS_ALL_ARGV, 20000),
    "BASE-TLS-ALL-100K": (BASE_TLS_ALL_ARGV, 100000),
}
# the two partner arms of each arm: BASE-TLS of round 16, then HC-TLS-PEN of Part A
PARTNERS_B = {"BASE-TLS-ALL": ["BASE-TLS", "HC-TLS-PEN"],
              "BASE-TLS-ALL-100K": ["BASE-TLS-100K", "HC-TLS-PEN-100K"]}
# A1 "Memory": the round 16 BASE-TLS lists (5,120 MB; 8,192 MB; Dow 8,192 MB); A2 keeps them (no
# pilot; a projection). The wall caps of round 16 (36,000 s), except 86,400 s for the 100,000
# list (A2; it was 72,000 s)
MB_B = {"sr.json": 5120, "sr-Dow.json": 8192, "sr-100K.json": 8192}
WALL_CAP_S_B = {"sr.json": 36000, "sr-Dow.json": 36000, "sr-100K.json": 86400}
# the local pilot lists keep the wall caps of the build (72,000 s at 100,000): A2 stopped the pilot
# after 2 of its 10 runs, and the lists did not change
PILOT_WALL_CAP_S = {"sr.json": 36000, "sr-100K.json": 72000}


def arms_of(name: str, arms: dict = ARMS) -> list[str]:
    big = name == "sr-100K.json"
    return [a for a in arms if a.endswith("-100K") == big]


def partner_dirs(*prefixes: str) -> list[str]:
    """The partner directories: the three result directories of each prefix, in order (relative
    to the repository root, as phase_run.sh runs the report)."""
    return [f"../gomea-results/{p}/{p}-{x}" for p in prefixes for x in ("sr", "sr-100K", "sr-Dow")]


REAL_PARTNER_DIRS = partner_dirs("phase1bk", "phase1bl")
SMOKE_PARTNER_DIRS = partner_dirs("server-smoke18-1bk", "server-smoke18-1bl")
REAL_PARTNER_DIRS_B = partner_dirs("phase1bk", "phase1bm")
SMOKE_PARTNER_DIRS_B = partner_dirs("server-smoke18-1bk", "server-smoke18-1bm")


def _c(base, metric, suffix=""):
    return [base[0] + suffix, *base[1:], metric]


def _dow(base):
    """The Dow contrast of `base` (a per-dataset name of its own: linkage_report.check_spec)."""
    return ["dow-" + base[0], *base[1:], "test_nmse"]


# ---- the families of Part A ("Contrasts")

B20 = ["basetls-vs-hctlspen", "BASE-TLS", "HC-TLS-PEN"]
B100 = ["basetls100k-vs-hctlspen100k", "BASE-TLS-100K", "HC-TLS-PEN-100K"]
H20 = ["hctlspen-vs-hctls", "HC-TLS-PEN", "HC-TLS"]
H100 = ["hctlspen100k-vs-hctls100k", "HC-TLS-PEN-100K", "HC-TLS-100K"]
# primary (4), Holm across the 4: Q1 (test NMSE) and Q2 (size), at both budgets
PRIMARY = [_c(B20, "test_nmse"), _c(B100, "test_nmse"),
           _c(B20, "program_size", "-size"), _c(B100, "program_size", "-size")]
# secondary (one family): Q3 (HC-TLS-PEN vs HC-TLS on test NMSE, size and CPU at both budgets),
# then BASE-TLS vs HC-TLS-PEN on training NMSE and CPU at both budgets
SECONDARY = ([_c(h, m, x) for h in (H20, H100)
              for m, x in (("test_nmse", ""), ("program_size", "-size"), ("cpu_s", "-cpu"))]
             + [_c(b, m, x) for m, x in (("train_nmse", "-train"), ("cpu_s", "-cpu"))
                for b in (B20, B100)])


def families() -> list[dict]:
    """The "contrast_families" of Part A (Dow out of every verdict)."""
    return [
        {"name": "P", "role": "primary", "contrasts": PRIMARY},
        {"name": "S", "role": "secondary", "contrasts": SECONDARY},
        {"name": "D", "role": "descriptive", "per_dataset": True, "contrasts": PRIMARY},
        {"name": "DD", "role": "descriptive", "per_dataset": True, "problems": ["Dow"],
         "contrasts": [_dow(B20), _dow(H20)]},
    ]


# ---- the families of Part B (amendment A1)

A20 = ["basetlsall-vs-basetls", "BASE-TLS-ALL", "BASE-TLS"]
A100 = ["basetlsall100k-vs-basetls100k", "BASE-TLS-ALL-100K", "BASE-TLS-100K"]
HA20 = ["hctlspen-vs-basetlsall", "HC-TLS-PEN", "BASE-TLS-ALL"]
HA100 = ["hctlspen100k-vs-basetlsall100k", "HC-TLS-PEN-100K", "BASE-TLS-ALL-100K"]
SIZE_CPU = (("test_nmse", ""), ("program_size", "-size"), ("cpu_s", "-cpu"))
# B-primary (6), Holm across the 6: BASE-TLS-ALL vs BASE-TLS on test NMSE, size and CPU, at
# 20,000 and at 100,000
PRIMARY_B = [_c(a, m, x) for a in (A20, A100) for m, x in SIZE_CPU]
# B-secondary (one family): HC-TLS-PEN vs BASE-TLS-ALL on test NMSE, size and CPU at both
# budgets; BASE-TLS-ALL vs BASE-TLS on training NMSE at both budgets
SECONDARY_B = ([_c(h, m, x) for h in (HA20, HA100) for m, x in SIZE_CPU]
               + [_c(a, "train_nmse", "-train") for a in (A20, A100)])


def families_b() -> list[dict]:
    """The "contrast_families" of Part B (Dow out of every verdict)."""
    return [
        {"name": "BP", "role": "primary", "contrasts": PRIMARY_B},
        {"name": "BS", "role": "secondary", "contrasts": SECONDARY_B},
        {"name": "BD", "role": "descriptive", "per_dataset": True, "contrasts": PRIMARY_B},
        {"name": "BDD", "role": "descriptive", "per_dataset": True, "problems": ["Dow"],
         "contrasts": [_dow(A20), _dow(HA20)]},
    ]


def _spec(phase, arms, partners, partner_dirs, fams) -> dict:
    return {
        "phase": phase,
        "metrics": {d: "test_nmse" for d in DS7},
        "primary": [],
        "extend": False,
        "pooled_problems": DS6,
        "partners": {"dirs": partner_dirs, "pairs": {a: list(partners[a]) for a in arms}},
        "contrast_families": fams,
        # round 17's rule: each arm to its round 16 partner of the same budget
        "anytime_ratios": {a: partners[a][0] for a in arms},
        "deme_table": True,
        "size_terms": True,
        "run_table": True,
    }


def spec(phase: str, partner_dirs: list[str]) -> dict:
    """The spec.json of Part A: 1bm (`phase` "1bm") or its smoke (`phase` "smoke18-1bm")."""
    return _spec(phase, ARMS, PARTNERS, partner_dirs, families())


def spec_b(phase: str, partner_dirs: list[str]) -> dict:
    """The spec.json of Part B: 1bm-b (`phase` "1bm-b") or its smoke (`phase`
    "smoke18-1bm-b")."""
    return _spec(phase, ARMS_B, PARTNERS_B, partner_dirs, families_b())
