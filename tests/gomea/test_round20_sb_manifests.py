"""Server round 20 (``docs/gomea/SERVER-ROUND20-PREREGISTRATION.md``, from the SB comparison
draft ``SB-COMPARISON-PREREGISTRATION.md``): the SB manifests of phase 1bp
(``configs/gomea/phase1bp/gp-sb*.json``) and of the probe (``phase1bp-probe/gp-sb.json`` and
``gp-sb-diag.json``, the D1 runs of O2).

* The SB argv is RDO with linear scaling in the error and within library search (the paper's
  RDOxLS+LS, Virgolin et al. GECCO 2019, Table 1), with the user's decisions of 2026-12-10:
  the functions ``+_*_aq`` (O1: decision 4 gave ``+_*_p/``, but ``p/`` has no inverse in the SB
  code; the paper has ``+_-_*_aq``), population 500 and
  ``--maxsize 500`` (decision 6), ``--caching`` (decision 2), trainval with ``--validation``
  (decision 3). The binary is the server build with the exact evaluation limit (setup.sh step
  6b).
* The datasets, splits and budgets are those of the round 16 BASE-TLS partners.
* ``gpgomea_sr_runner.expand`` gives the command line of the pre-registration.

The binary is a fake file. No data rows of a real dataset.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools" / "gomea"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import gpgomea_sr_runner as gpg  # noqa: E402
import round20_design as design  # noqa: E402

CFG = REPO / "configs" / "gomea"
SB_FILES = [CFG / "phase1bp" / m for m in design.SB_MANIFESTS] + [
    CFG / "phase1bp-probe" / "gp-sb.json", CFG / "phase1bp-probe" / "gp-sb-diag.json"]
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
USER = {"--functions": "+_*_aq"}  # O1 (the user, 2026-12-10): the only change of the paper's flags
SWITCHES = ("--erc", "--unifdepthvar", "--linearscaling", "--caching")


def _load(path):
    return json.loads(path.read_text())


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


def test_the_sb_manifests_cover_the_partner_runs():
    want = {("SB-LS", d) for d in design.DS7} | {("SB-LS-100K", d) for d in design.DS6}
    have = set()
    for f in SB_FILES[:-2]:
        m = _load(f)
        assert m["splits"] == list(range(81, 91))
        assert m["datasets_dir"] == "../gomea-results/phase1f/datasets"
        for arm in m["arms"]:
            have |= {(arm, d) for d in m["datasets"]}
    assert have == want


def test_every_sb_arm_has_the_keys_of_the_preregistration():
    for f in SB_FILES:
        for arm, a in _load(f)["arms"].items():
            assert arm in design.SB_ARMS + ["SB-LS-DIAG"]
            assert a["binary"] == (design.RDODIAG_BINARY if arm == "SB-LS-DIAG"
                                   else design.BINARY)
            assert "binary_sha256" not in a
            assert a["train"] == "trainval"  # decision 3: --validation, as phase 1bn
            assert a["standardize_target"] is a["progress"] is a["moses_size"] is True
            p = _pairs(a["argv"])
            assert p["--evaluations"] == ("100000" if arm == "SB-LS-100K" else "20000")
            assert p["--functions"] == "+_*_aq"
            assert p["--generations"] == "-1"
            assert "--gomea" not in p and "--ims" not in p and "--sbagx" not in p


def test_the_argv_is_the_paper_rdoxls_ls_setting_with_the_user_function_set():
    for f in SB_FILES:
        for a in _load(f)["arms"].values():
            p = _pairs(a["argv"])
            for k, v in {**PAPER, **USER}.items():
                assert p.get(k) == v, (f, k)
            for k in SWITCHES:
                assert k in p and p[k] is None, (f, k)
            assert set(p) == set(PAPER) | set(SWITCHES) | {"--evaluations", "--generations"}


def test_expand_gives_the_command_line(tmp_path):
    binary = tmp_path / "gpgomea"
    binary.write_bytes(b"fake")
    m = _load(CFG / "phase1bp" / "gp-sb1-small.json")
    ddir = tmp_path / "datasets"
    for ds in m["datasets"]:
        (ddir / ds / "splits").mkdir(parents=True)
        (ddir / ds / "splits" / "splits.json").write_text(
            json.dumps({"gpgomea_validation_fraction": 0.333}))
    m["datasets_dir"] = str(ddir)
    arm = m["arms"]["SB-LS"]
    arm["binary"] = str(binary)
    jobs = gpg.expand(m, tmp_path / "out", REPO)
    assert len(jobs) == 50
    j = next(j for j in jobs if j["run_id"] == "Yac__SB-LS__s81")
    assert j["argv"][:10] == [str(binary.resolve()), "--prob", "symbreg", "--train",
                              j["train_file"], "--test", j["test_file"], "--seed", "81",
                              "--parallel"]
    assert j["argv"][10] == "1"
    assert j["argv"][11:-2] == arm["argv"]
    assert j["argv"][-2:] == ["--validation", "0.333"]  # trainval: the split's fraction
    assert j["train_file"].endswith("trainval_std.dat")
    assert j["test_file"].endswith("test_std.dat")
    assert j["src_train_file"].endswith("Yac/splits/s81/trainval.dat")
    assert j["mem_limit_mb"] == 8192  # provisional: amendment A1 sets it from the probe
    assert j["progress"] is True and j["moses_size"] is True
