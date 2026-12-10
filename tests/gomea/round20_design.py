"""Server round 20 (phase 1bp): the design of ``SERVER-ROUND20-PREREGISTRATION.md`` ("Arms",
"The probe", "Contrasts", "Memory and time"), for the tests of the configuration
(``tests/server/test_plan20.py``, ``tests/gomea/test_round20_sb_manifests.py``).

**The arms.** Two tools of the authors' C++ code base (GP-GOMEA 750220c with the exact evaluation
limit of Phase 1bn, amendment A1; built on the server by setup.sh step 6b):

* GP-GOMEA (GPG-20K, GPG-SIZE, GPG-100K, GPG-CPU): linear scaling, ERC, GOMEA, IMS 4_1,
  population 64 (the user's decision 5).
* SB (SB-LS, SB-LS-100K): tree GP with RDO, linear scaling in the error and within library search
  (the RDOxLS+LS setting of Virgolin et al., GECCO 2019, Table 1), population 500 and
  ``--maxsize 500`` (decision 6), with ``--caching`` (decision 2), and the functions ``+_*_aq``
  (O1, the user's decision of 2026-12-10: ``p/`` has no inverse in the SB code).

GP-GOMEA has the functions ``+_*_p/`` (decision 4). Both tools: the training rows train + validation with
``--validation`` (``"train": "trainval"``, decision 3, as phase 1bn), the target standardized as
the MOSES arm does it. Each run pairs with the round 16 BASE-TLS run of the same dataset and
split (the 100,000 arms with BASE-TLS-100K).

**Three plans.** round20: the probe step (the SB memory probe, the GP-GOMEA pilot and the D1 runs
of O2), the D1 check, then S0; the plan STOPS (decision 2a). round20b (started by hand after the user approves the amendment):
a limited S0, then 1bp with the GP-GOMEA manifests only (``configs/gomea/phase1bp-gpg``); it
chains to round20c: 1bp with the full config, so the SB manifests run after the GP-GOMEA arms,
each SB memory class with its own W (decisions 2b and 2c).
"""

from __future__ import annotations

DS6 = ["Air", "Con", "EnC", "EnH", "Tow", "Yac"]  # every family with verdicts (60 pairs)
DS7 = ["Air", "Con", "Dow", "EnC", "EnH", "Tow", "Yac"]
SPLITS = list(range(81, 91))
SMOKE_SPLITS = [1, 2]  # old splits: the smoke never uses splits 81-90

BINARY = "../gomea-results/gpgomea-evallimit-build/gpgomea"  # setup.sh step 6b
DATASETS_DIR = "../gomea-results/phase1f/datasets"
FUNCTIONS = "+_*_p/"  # decision 4: GP-GOMEA
SB_FUNCTIONS = "+_*_aq"  # O1 (the user, 2026-12-10): p/ has no Invert in the SB code
# O2 (the user, 2026-12-10): the diagnostic build D1 (setup.sh step 6c), for the probe only
RDODIAG_BINARY = "../gomea-results/gpgomea-rdodiag-build/gpgomea"
ARM_KEYS = {"train": "trainval", "standardize_target": True, "progress": True,
            "moses_size": True}  # decision 3 (trainval and --validation), decision 9 (size)

# ---- GP-GOMEA
COMMON = ["--linearscaling", "--functions", FUNCTIONS, "--erc", "--gomea", "--ims", "4_1",
          "--popsize", "64", "--generations", "-1"]
H4 = ["--initmaxtreeheight", "4"]  # the paper's height (31 nodes), as phase 1f and 1bn

# The round 16 BASE-TLS medians on splits 81-90 (the agent read them from the local copy of the
# round 16 bundle; no NMSE): the size (node count plus n_terms) and the CPU seconds at 20,000.
BASE_TLS_MEDIAN_SIZE = {"Air": 71.5, "Con": 65.0, "Dow": 61.5, "EnC": 64.0, "EnH": 66.0,
                        "Tow": 153.0, "Yac": 39.5}
BASE_TLS_MEDIAN_CPU_S = {"Air": 560, "Con": 425, "Dow": 366, "EnC": 320, "EnH": 345,
                         "Tow": 1896, "Yac": 305}
SIZE_HEIGHT = {"Air": 5, "Con": 5, "Dow": 5, "EnC": 5, "EnH": 5, "Tow": 6, "Yac": 4}  # decision 7

# ---- SB (the RDOxLS+LS setting of the paper, Table 1, with the user's decisions)
SB_ARGV = ["--functions", SB_FUNCTIONS, "--erc", "--popsize", "500", "--initmaxtreeheight", "6",
           "--maxtreeheight", "12", "--maxsize", "500", "--tournament", "4", "--elitism", "1",
           "--subcross", "0", "--submut", "0", "--sbrdo", "1.0", "--unifdepthvar",
           "--sblibtype", "p_12_9999_l_n", "--linearscaling", "--caching"]

ARMS = {  # arm: (argv, argv_by_dataset or None)
    "GPG-20K": (COMMON + H4 + ["--evaluations", "20000"], None),
    "GPG-SIZE": (COMMON + ["--evaluations", "20000"],
                 {d: ["--initmaxtreeheight", str(h)] for d, h in SIZE_HEIGHT.items()}),
    "GPG-100K": (COMMON + H4 + ["--evaluations", "100000"], None),
    "GPG-CPU": (COMMON + H4, {d: ["--time", str(t)] for d, t in BASE_TLS_MEDIAN_CPU_S.items()}),
    "SB-LS": (SB_ARGV + ["--evaluations", "20000", "--generations", "-1"], None),
    "SB-LS-100K": (SB_ARGV + ["--evaluations", "100000", "--generations", "-1"], None),
    # the probe only: SB-LS on the D1 build (the same argv; another binary)
    "SB-LS-DIAG": (SB_ARGV + ["--evaluations", "20000", "--generations", "-1"], None),
}
BINARY_OF = {"SB-LS-DIAG": RDODIAG_BINARY}  # every other arm: BINARY
GPG_ARMS = ["GPG-20K", "GPG-SIZE", "GPG-100K", "GPG-CPU"]
SB_ARMS = ["SB-LS", "SB-LS-100K"]
PARTNERS = {"GPG-20K": "BASE-TLS", "GPG-SIZE": "BASE-TLS", "GPG-CPU": "BASE-TLS",
            "GPG-100K": "BASE-TLS-100K", "SB-LS": "BASE-TLS", "SB-LS-100K": "BASE-TLS-100K"}

# ---- the manifests of 1bp: file: (datasets, arms, MB, wall cap s). phase_run.sh runs them one
# at a time in this order (gp.json, then gp-*.json in name order). The SB manifests are the
# memory classes of decision 2b. Their MB and wall caps are PROVISIONAL: the round 20 amendment
# A1 sets them from the probe, and the user approves them before round20b starts.
SMALL5 = ["Con", "Dow", "EnC", "EnH", "Yac"]
SMALL4 = ["Con", "EnC", "EnH", "Yac"]
MANIFESTS = {
    "gp.json": (DS7, ["GPG-20K", "GPG-SIZE"], 2048, 3600),
    "gp-100K.json": (DS6, ["GPG-100K"], 2048, 3600),
    # the longest runs (Tow) first: the runner starts the jobs in dataset order
    "gp-CPU.json": (["Tow"] + [d for d in DS7 if d != "Tow"], ["GPG-CPU"], 6144, 7200),
    "gp-sb1-small.json": (SMALL5, ["SB-LS"], 8192, 36000),
    "gp-sb2-small-100K.json": (SMALL4, ["SB-LS-100K"], 8192, 36000),
    "gp-sb3-Air.json": (["Air"], SB_ARMS, 16384, 36000),
    "gp-sb4-Tow.json": (["Tow"], SB_ARMS, 24576, 172800),
}
GPG_MANIFESTS = ["gp.json", "gp-100K.json", "gp-CPU.json"]  # configs/gomea/phase1bp-gpg
SB_MANIFESTS = [m for m in MANIFESTS if m not in GPG_MANIFESTS]

# ---- the probe (round20, the first step): the SB memory probe (decision 2a: Tow and Air,
# 20,000 evaluations, split 81, 24,576 MB), the GP-GOMEA pilot of the draft (Con and Yac,
# old split 1, all 4 arms; Tow, old split 1, GPG-CPU), and O2: SB-LS on the D1 build and on the
# build of step 6b (the same seed), Con and Yac, old split 1, for the counters and the check
# that D1 does not change the search (tools/server/rdodiag_compare.py).
PROBE_SB_MB = 24576
PROBE = {  # file: (datasets, arms, splits, MB, wall cap s)
    "gp.json": (["Con", "Yac"], ["GPG-20K", "GPG-SIZE"], [1], 2048, 3600),
    "gp-100K.json": (["Con", "Yac"], ["GPG-100K"], [1], 2048, 3600),
    "gp-CPU.json": (["Tow", "Con", "Yac"], ["GPG-CPU"], [1], 6144, 7200),
    "gp-sb-diag.json": (["Con", "Yac"], ["SB-LS", "SB-LS-DIAG"], [1], 8192, 36000),
    "gp-sb.json": (["Tow", "Air"], ["SB-LS"], [81], PROBE_SB_MB, 36000),
}

# ---- the smoke: old splits 1 and 2, 1,000 and 2,000 evaluations (the budgets of smoke19-1bk),
# 5 s for GPG-CPU, a wall cap of 300 s. The probe smoke: split 1 only.
SMOKE_EVALS = {"GPG-20K": 1000, "GPG-SIZE": 1000, "GPG-100K": 2000, "SB-LS": 1000,
               "SB-LS-100K": 2000, "SB-LS-DIAG": 1000}
SMOKE_TIME_S = 5
SMOKE_WALL_CAP_S = 300

# ---- the server (round 19 environment.json): cgroup memory 65,536 MB, CPU quota 12. W of
# resources.py: min(12 - 1, floor((65,536 - 6,553) / per_run_mb)).
SERVER_MEM_MB, SERVER_CPUS = 65536, 12


def server_w(per_run_mb: int) -> int:
    reserve = max(2048, SERVER_MEM_MB // 10)
    return max(1, min(SERVER_CPUS - 1, (SERVER_MEM_MB - reserve) // per_run_mb))


def partner_dirs(*prefixes: str) -> list[str]:
    return [f"../gomea-results/{p}/{p}-{x}" for p in prefixes for x in ("sr", "sr-100K", "sr-Dow")]


REAL_PARTNER_DIRS = partner_dirs("phase1bk")
SMOKE_PARTNER_DIRS = partner_dirs("server-smoke19-1bk")

G20 = ["gpg20k-vs-basetls", "GPG-20K", "BASE-TLS"]
G100 = ["gpg100k-vs-basetls100k", "GPG-100K", "BASE-TLS-100K"]
S20 = ["sb-vs-basetls", "SB-LS", "BASE-TLS"]
S100 = ["sb100k-vs-basetls100k", "SB-LS-100K", "BASE-TLS-100K"]
GSZ = ["gpgsize-vs-basetls", "GPG-SIZE", "BASE-TLS"]
GCPU = ["gpgcpu-vs-basetls", "GPG-CPU", "BASE-TLS"]
GSZ20 = ["gpgsize-vs-gpg20k", "GPG-SIZE", "GPG-20K"]


def _c(base, metric, suffix=""):
    return [base[0] + suffix, *base[1:], metric]


# P (4), Holm across the 4 (decision 11): every equal-evaluation contrast, test NMSE
PRIMARY = [_c(x, "test_nmse") for x in (G20, G100, S20, S100)]
# M (2), Holm across the 2: GPG-SIZE and GPG-CPU, test NMSE
MATCHED = [_c(x, "test_nmse") for x in (GSZ, GCPU)]
# S (one family): each arm against its partner on training NMSE, size and CPU; the budget
# interaction of each tool; GPG-SIZE against GPG-20K on test NMSE and size
SECONDARY = ([_c(x, m, s) for x in (G20, G100, GSZ, GCPU, S20, S100)
              for m, s in (("train_nmse", "-train"), ("program_size", "-size"),
                           ("cpu_s", "-cpu"))]
             + [["gpg-gain-100k-vs-20k", "GPG-100K", "BASE-TLS-100K", "GPG-20K", "BASE-TLS",
                 "test_nmse"],
                ["sb-gain-100k-vs-20k", "SB-LS-100K", "BASE-TLS-100K", "SB-LS", "BASE-TLS",
                 "test_nmse"]]
             + [_c(GSZ20, "test_nmse"), _c(GSZ20, "program_size", "-size")])


def families() -> list[dict]:
    """The "contrast_families" (Dow out of every verdict, decision 10)."""
    return [
        {"name": "P", "role": "primary", "contrasts": PRIMARY},
        {"name": "M", "role": "secondary", "contrasts": MATCHED},
        {"name": "S", "role": "secondary", "contrasts": SECONDARY},
        {"name": "D", "role": "descriptive", "per_dataset": True,
         "contrasts": PRIMARY + MATCHED},
        {"name": "DD", "role": "descriptive", "per_dataset": True, "problems": ["Dow"],
         "contrasts": [["dow-" + x[0], *x[1:], "test_nmse"] for x in (G20, GSZ, GCPU, S20)]},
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


def probe_spec(phase: str) -> dict:
    """The spec.json of the probe: no contrast (a gate, not a selection; no NMSE is read)."""
    ds = sorted({d for v in PROBE.values() for d in v[0]})
    return {"phase": phase, "metrics": {d: "test_nmse" for d in ds}, "primary": [],
            "secondary": [], "gpgomea_moses_size": True, "run_table": True}


def _arm(a: str, datasets: list[str], smoke: bool) -> dict:
    argv, by_ds = ARMS[a]
    argv = list(argv)
    if smoke and a in SMOKE_EVALS:
        argv[argv.index("--evaluations") + 1] = str(SMOKE_EVALS[a])
    if smoke and a == "GPG-CPU":
        by_ds = {d: ["--time", str(SMOKE_TIME_S)] for d in by_ds}
    arm = {"binary": BINARY_OF.get(a, BINARY), **ARM_KEYS, "argv": argv}
    if by_ds is not None:  # only the datasets of the manifest
        arm["argv_by_dataset"] = {d: v for d, v in by_ds.items() if d in datasets}
    return arm


def _manifest(name, datasets, arms, splits, mb, cap, smoke) -> dict:
    return {
        "name": name,
        "datasets_dir": DATASETS_DIR,
        "datasets": datasets,
        "splits": splits,
        "wall_cap_s": SMOKE_WALL_CAP_S if smoke else cap,
        "mem_limit_mb": mb,
        "arms": {a: _arm(a, datasets, smoke) for a in arms},
    }


def manifest(name: str, smoke: bool = False) -> dict:
    """The manifest `name` of 1bp (and of 1bp-gpg), or of its smoke."""
    prefix = "server-smoke20-1bp" if smoke else "phase1bp"
    ds, arms, mb, cap = MANIFESTS[name]
    return _manifest(f"{prefix}-{name[:-5]}", ds, arms, SMOKE_SPLITS if smoke else SPLITS, mb,
                     cap, smoke)


def probe_manifest(name: str, smoke: bool = False) -> dict:
    """The manifest `name` of the probe, or of its smoke (split 1 for every run)."""
    prefix = "server-smoke20-1bp-probe" if smoke else "phase1bp-probe"
    ds, arms, splits, mb, cap = PROBE[name]
    return _manifest(f"{prefix}-{name[:-5]}", ds, arms, [1] if smoke else splits, mb, cap,
                     smoke)


# ---- the plans
D7, D6 = ",".join(DS7), ",".join(DS6)


def _partner_reqs(phase: str, span: str) -> list[str]:
    return [f"summaries:{phase}/{phase}-sr:BASE-TLS:{D6}:{span}",
            f"summaries:{phase}/{phase}-sr-100K:BASE-TLS-100K:{D6}:{span}",
            f"summaries:{phase}/{phase}-sr-Dow:BASE-TLS:Dow:{span}"]


REQUIRES = ["gpgomea-evallimit", f"datasets:{D7}:81-90"] + _partner_reqs("phase1bk", "81-90")
SMOKE_REQUIRES = (["gpgomea-evallimit", f"datasets:{D7}:1-2"]
                  + _partner_reqs("server-smoke19-1bk", "1-2"))
PROBE_REQUIRES = ["gpgomea-evallimit", "datasets:Con,Tow,Yac:1-1", "datasets:Air,Tow:81-81"]
SMOKE_PROBE_REQUIRES = ["gpgomea-evallimit", "datasets:Air,Con,Tow,Yac:1-1"]
# the limited S0 of round20b (the amendment commit changes configs, docs and tests only)
ROUND20B_PYTEST = ["tests/server/test_plan20.py", "tests/gomea/test_round20_runner.py",
                   "tests/gomea/test_round20_sb_manifests.py",
                   "tests/gomea/test_phase1bn_runner.py"]


def _non_default_mb(items) -> dict:
    """`manifest_per_run_mb` of a phase step: each manifest whose MB is not the step's 2,048."""
    return {n: mb for n, mb in items if mb != 2048}


PROBE_MANIFEST_MB = _non_default_mb((n, v[3]) for n, v in PROBE.items())
GPG_MANIFEST_MB = _non_default_mb((n, MANIFESTS[n][2]) for n in GPG_MANIFESTS)
FULL_MANIFEST_MB = _non_default_mb((n, v[2]) for n, v in MANIFESTS.items())

# the D1 check of the probe (a choice step of round20, after the probe; tools/server/rdodiag_compare.py)
def rdodiag_step(phase: str, sid: str) -> dict:
    """RV16 F1: the expected pairs come from the manifest; the D1 binary is checked against the
    build record of setup.sh step 6c."""
    record = f"{{state}}/{sid}.json"
    return {"id": sid, "type": "choice",
            "argv": [".venv/bin/python", "tools/server/rdodiag_compare.py",
                     f"{{results}}/{phase}/{phase}-gp-sb-diag", record,
                     "--manifest", f"configs/gomea/{phase}/gp-sb-diag.json",
                     "--build-record", "{results}/server-run/gpgomea-rdodiag-build.json"],
            "record": record}
