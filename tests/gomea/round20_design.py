"""Server round 20 (phase 1bp): the design of ``SERVER-ROUND20-PREREGISTRATION.md`` (a DRAFT,
not approved: "Arms", "Contrasts", "Memory and time"), for the tests of the configuration
(``tests/server/test_plan20.py``).

**The arms.** The authors' C++ GP-GOMEA (750220c with the exact evaluation limit of Phase 1bn,
amendment A1; built on the server by setup.sh step 6b), with linear scaling, the functions
``+_*_p/`` (the closest set to pyMoses's {+, *, /}), ERC, GOMEA, IMS 4_1 and population 64. It
trains on the BASE-TLS training rows (``train.dat`` of the split, no ``--validation``), with the
target standardized as the MOSES arm does. GPG-20K and GPG-100K: an exact evaluation limit.
GPG-SIZE: 20,000 evaluations and a template height for each dataset, near the BASE-TLS median
size. GPG-CPU: a time limit for each dataset, the BASE-TLS median CPU seconds of round 16. Each
run pairs with the round 16 BASE-TLS run of the same dataset and split (GPG-100K with
BASE-TLS-100K).

**One plan.** The estimate is far below 20 h, so the round is one plan (S0, then 1bp).
"""

from __future__ import annotations

DS6 = ["Air", "Con", "EnC", "EnH", "Tow", "Yac"]  # every family with verdicts (60 pairs)
DS7 = ["Air", "Con", "Dow", "EnC", "EnH", "Tow", "Yac"]
SPLITS = list(range(81, 91))
SMOKE_SPLITS = [1, 2]  # old splits: the smoke never uses splits 81-90
MANIFESTS = ["gp.json", "gp-100K.json", "gp-CPU.json"]  # the order of phase_run.sh
DATASETS_OF = {"gp.json": DS7, "gp-100K.json": DS6,
               # the longest runs (Tow) first: the runner starts the jobs in dataset order
               "gp-CPU.json": ["Tow"] + [d for d in DS7 if d != "Tow"]}

BINARY = "../gomea-results/gpgomea-evallimit-build/gpgomea"  # setup.sh step 6b
FUNCTIONS = "+_*_p/"
COMMON = ["--linearscaling", "--functions", FUNCTIONS, "--erc", "--gomea", "--ims", "4_1",
          "--popsize", "64", "--generations", "-1"]
H4 = ["--initmaxtreeheight", "4"]  # the paper's height (31 nodes), as phase 1f and 1bn

# The round 16 BASE-TLS medians on splits 81-90 (the agent read them from the local copy of the
# round 16 bundle; no NMSE): the size (node count plus n_terms) and the CPU seconds at 20,000.
BASE_TLS_MEDIAN_SIZE = {"Air": 71.5, "Con": 65.0, "Dow": 61.5, "EnC": 64.0, "EnH": 66.0,
                        "Tow": 153.0, "Yac": 39.5}
BASE_TLS_MEDIAN_CPU_S = {"Air": 560, "Con": 425, "Dow": 366, "EnC": 320, "EnH": 345,
                         "Tow": 1896, "Yac": 305}
# GPG-SIZE (open choice of the user): the height whose expected MOSES-style size is nearest to
# the BASE-TLS median (height 4: 38-44 measured in phase 1bn; 5: about 80; 6: about 160).
SIZE_HEIGHT = {"Air": 5, "Con": 5, "Dow": 5, "EnC": 5, "EnH": 5, "Tow": 6, "Yac": 4}

ARMS = {  # arm: (argv, argv_by_dataset or None, manifest)
    "GPG-20K": (COMMON + H4 + ["--evaluations", "20000"], None, "gp.json"),
    "GPG-SIZE": (COMMON + ["--evaluations", "20000"],
                 {d: ["--initmaxtreeheight", str(h)] for d, h in SIZE_HEIGHT.items()},
                 "gp.json"),
    "GPG-100K": (COMMON + H4 + ["--evaluations", "100000"], None, "gp-100K.json"),
    "GPG-CPU": (COMMON + H4, {d: ["--time", str(t)] for d, t in BASE_TLS_MEDIAN_CPU_S.items()},
                "gp-CPU.json"),
}
ARM_KEYS = {"train": "train", "standardize_target": True, "progress": True, "moses_size": True}
PARTNERS = {"GPG-20K": "BASE-TLS", "GPG-SIZE": "BASE-TLS", "GPG-CPU": "BASE-TLS",
            "GPG-100K": "BASE-TLS-100K"}
MB = {"gp.json": 2048, "gp-100K.json": 2048, "gp-CPU.json": 6144}
WALL_CAP_S = {"gp.json": 3600, "gp-100K.json": 3600, "gp-CPU.json": 7200}

# the smoke: old splits 1 and 2, 1,000 and 2,000 evaluations (the budgets of smoke19-1bk), and
# 5 s for GPG-CPU
SMOKE_EVALS = {"GPG-20K": 1000, "GPG-SIZE": 1000, "GPG-100K": 2000}
SMOKE_TIME_S = 5
SMOKE_WALL_CAP_S = 300


def arms_of(name: str) -> list[str]:
    return [a for a, (_, _, m) in ARMS.items() if m == name]


def partner_dirs(*prefixes: str) -> list[str]:
    return [f"../gomea-results/{p}/{p}-{x}" for p in prefixes for x in ("sr", "sr-100K", "sr-Dow")]


REAL_PARTNER_DIRS = partner_dirs("phase1bk")
SMOKE_PARTNER_DIRS = partner_dirs("server-smoke19-1bk")

G20 = ["gpg20k-vs-basetls", "GPG-20K", "BASE-TLS"]
G100 = ["gpg100k-vs-basetls100k", "GPG-100K", "BASE-TLS-100K"]
GSZ = ["gpgsize-vs-basetls", "GPG-SIZE", "BASE-TLS"]
GCPU = ["gpgcpu-vs-basetls", "GPG-CPU", "BASE-TLS"]
GSZ20 = ["gpgsize-vs-gpg20k", "GPG-SIZE", "GPG-20K"]


def _c(base, metric, suffix=""):
    return [base[0] + suffix, *base[1:], metric]


# primary (2), Holm across the 2: equal evaluations, test NMSE
PRIMARY = [_c(x, "test_nmse") for x in (G20, G100)]
# matched (2), Holm across the 2: equal size and equal CPU, test NMSE
MATCHED = [_c(x, "test_nmse") for x in (GSZ, GCPU)]
# secondary (one family): each arm against its partner on training NMSE, size and CPU; the
# interaction of the budget; GPG-SIZE against GPG-20K on test NMSE and size
SECONDARY = ([_c(x, m, s) for x in (G20, G100, GSZ, GCPU)
              for m, s in (("train_nmse", "-train"), ("program_size", "-size"),
                           ("cpu_s", "-cpu"))]
             + [["gpg-gain-100k-vs-20k", "GPG-100K", "BASE-TLS-100K", "GPG-20K", "BASE-TLS",
                 "test_nmse"]]
             + [_c(GSZ20, "test_nmse"), _c(GSZ20, "program_size", "-size")])


def families() -> list[dict]:
    """The "contrast_families" (Dow out of every verdict)."""
    return [
        {"name": "P", "role": "primary", "contrasts": PRIMARY},
        {"name": "M", "role": "secondary", "contrasts": MATCHED},
        {"name": "S", "role": "secondary", "contrasts": SECONDARY},
        {"name": "D", "role": "descriptive", "per_dataset": True,
         "contrasts": PRIMARY + MATCHED},
        {"name": "DD", "role": "descriptive", "per_dataset": True, "problems": ["Dow"],
         "contrasts": [["dow-" + x[0], *x[1:], "test_nmse"] for x in (G20, GSZ, GCPU)]},
    ]


def spec(phase: str, partner_dirs: list[str]) -> dict:
    """The spec.json of 1bp (`phase` "1bp") or of its smoke (`phase` "smoke20-1bp")."""
    return {
        "phase": phase,
        "metrics": {d: "test_nmse" for d in DS7},
        "primary": [],
        "extend": False,
        "pooled_problems": DS6,
        "partners": {"dirs": partner_dirs, "pairs": dict(PARTNERS)},
        "contrast_families": families(),
        "size_terms": True,
        "gpgomea_moses_size": True,
        "run_table": True,
    }


def manifest(name: str, smoke: bool = False) -> dict:
    """The manifest `name` of 1bp, or of its smoke."""
    prefix = "server-smoke20-1bp" if smoke else "phase1bp"
    arms = {}
    for a in arms_of(name):
        argv, by_ds, _ = ARMS[a]
        argv = list(argv)
        if smoke and a in SMOKE_EVALS:
            argv[argv.index("--evaluations") + 1] = str(SMOKE_EVALS[a])
        if smoke and a == "GPG-CPU":
            by_ds = {d: ["--time", str(SMOKE_TIME_S)] for d in by_ds}
        arm = {"binary": BINARY, **ARM_KEYS, "argv": argv}
        if by_ds is not None:
            arm["argv_by_dataset"] = by_ds
        arms[a] = arm
    return {
        "name": f"{prefix}-{name[:-5]}",
        "datasets_dir": "../gomea-results/phase1f/datasets",
        "datasets": DATASETS_OF[name],
        "splits": SMOKE_SPLITS if smoke else SPLITS,
        "wall_cap_s": SMOKE_WALL_CAP_S if smoke else WALL_CAP_S[name],
        "mem_limit_mb": MB[name],
        "arms": arms,
    }
