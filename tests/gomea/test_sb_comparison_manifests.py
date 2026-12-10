"""SB comparison draft (``docs/gomea/SB-COMPARISON-PREREGISTRATION.md``): the three manifests
in ``configs/gomea/sb-comparison/``.

* The SB-LS argv is RDO with linear scaling in the error and within library search (the
  paper's RDOxLS+LS, Virgolin et al. GECCO 2019, Table 1), on the GP-GOMEA 750220c binary with
  the exact evaluation limit of Phase 1bn (amendment A1).
* The datasets, splits and budgets are those of the round 16 BASE-TLS partners.
* ``gpgomea_sr_runner.expand`` gives the command line that the draft names.

The binary is a fake file. No data rows of a real dataset.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools" / "gomea"))
import gpgomea_sr_runner as gpg  # noqa: E402

CFG = REPO / "configs" / "gomea" / "sb-comparison"
SIX = ["Air", "Con", "EnC", "EnH", "Tow", "Yac"]
SHA = "96d5c8cc572e0d235c0444c80352c11f477117bfe03d2759c15daf9015eb323d"
# paper Table 1 (RDOxLS+LS) -> GP-GOMEA flags; the order is free
PAPER = {
    "--functions": "+_-_*_aq",  # {+, -, x, AQ}
    "--popsize": "500",
    "--initmaxtreeheight": "6",  # ramped half-and-half 2-6 (the default init of tree GP)
    "--maxtreeheight": "12",
    "--maxsize": "500",
    "--tournament": "4",
    "--elitism": "1",
    "--subcross": "0",  # the default is 0.9: RDO must make all offspring
    "--submut": "0",
    "--sbrdo": "1.0",
    "--sblibtype": "p_12_9999_l_n",  # population library, LS within library search
}
SWITCHES = ("--erc", "--unifdepthvar", "--linearscaling", "--caching")


def _load(name):
    return json.loads((CFG / f"{name}.json").read_text())


def _pairs(argv):
    out, i = {}, 0
    while i < len(argv):
        if i + 1 < len(argv) and not argv[i + 1].startswith("--"):
            out[argv[i]] = argv[i + 1]
            i += 2
        else:
            out[argv[i]] = None
            i += 1
    return out


def test_the_three_manifests_cover_the_partner_runs():
    want = {"sb-ls": (SIX, 20000, "SB-LS"), "sb-ls-Dow": (["Dow"], 20000, "SB-LS"),
            "sb-ls-100K": (SIX, 100000, "SB-LS-100K")}
    for name, (ds, evals, arm) in want.items():
        m = _load(name)
        assert m["name"] == name
        assert m["datasets"] == ds
        assert m["splits"] == list(range(81, 91))
        assert m["datasets_dir"] == "../gomea-results/phase1bn/datasets"
        assert list(m["arms"]) == [arm]
        a = m["arms"][arm]
        assert a["binary_sha256"] == SHA
        assert a["train"] == "train"  # the MOSES training rows, no GP-GOMEA validation
        assert a["standardize_target"] is True and a["progress"] is True
        p = _pairs(a["argv"])
        assert p["--evaluations"] == str(evals) and p["--generations"] == "-1"
        assert "--gomea" not in p and "--ims" not in p and "--sbagx" not in p


def test_the_argv_is_the_paper_rdoxls_ls_setting():
    for name in ("sb-ls", "sb-ls-Dow", "sb-ls-100K"):
        for a in _load(name)["arms"].values():
            p = _pairs(a["argv"])
            for k, v in PAPER.items():
                assert p.get(k) == v, (name, k)
            for k in SWITCHES:
                assert k in p and p[k] is None, (name, k)
            assert set(p) == set(PAPER) | set(SWITCHES) | {"--evaluations", "--generations"}


def test_expand_gives_the_command_line(tmp_path):
    binary = tmp_path / "gpgomea"
    binary.write_bytes(b"fake")
    m = _load("sb-ls")
    ddir = tmp_path / "datasets"
    for ds in m["datasets"]:
        (ddir / ds / "splits").mkdir(parents=True)
        (ddir / ds / "splits" / "splits.json").write_text(
            json.dumps({"gpgomea_validation_fraction": 0.333}))
    m["datasets_dir"] = str(ddir)
    arm = m["arms"]["SB-LS"]
    arm["binary"] = str(binary)
    arm["binary_sha256"] = gpg.file_sha256(binary)
    jobs = gpg.expand(m, tmp_path / "out", REPO)
    assert len(jobs) == 60
    j = next(j for j in jobs if j["run_id"] == "Yac__SB-LS__s81")
    assert j["argv"][:10] == [str(binary.resolve()), "--prob", "symbreg", "--train",
                              j["train_file"], "--test", j["test_file"], "--seed", "81",
                              "--parallel"]
    assert j["argv"][10] == "1"
    assert j["argv"][11:] == arm["argv"]  # no --validation with "train"
    assert j["train_file"].endswith("train_std.dat") and j["test_file"].endswith("test_std.dat")
    assert j["src_train_file"].endswith("Yac/splits/s81/train.dat")
    assert j["mem_limit_mb"] == 16384  # draft value: the smoke hit the 3,500 MB limit
    assert j["progress"] is True
