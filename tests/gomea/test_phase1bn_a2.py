"""Phase 1bn, amendment A2: the two new GP-GOMEA manifests, the units of the linear-scaling arm
(with the real patched binary), and the offline rescoring of the part B MOSES runs
(``tools/gomea/rescore_moses_raw.py``, with fake part B runs made by the runner itself).
No data rows of a real dataset.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
TOOLS = REPO / "tools" / "gomea"
sys.path.insert(0, str(TOOLS))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import gpgomea_sr_runner as gpg  # noqa: E402
import moses_sr_runner as msr  # noqa: E402
import rescore_moses_raw as rescore  # noqa: E402
import sr_eval  # noqa: E402
from test_phase1bn_runner import SELECT, cpp_job, gpg_data, lin_split  # noqa: E402

CFG = REPO / "configs" / "gomea" / "phase1bn"
PATCHED = (REPO / ".." / "gomea-results" / "phase1bn" / "gpgomea-build" / "gpgomea").resolve()
PATCHED_SHA = "96d5c8cc572e0d235c0444c80352c11f477117bfe03d2759c15daf9015eb323d"


# ---- the manifests


def test_the_two_new_manifests():
    nols = json.loads((CFG / "phase1bn-gpgomea.json").read_text())
    ls = json.loads((CFG / "phase1bn-gpgomea-ls.json").read_text())
    t = json.loads((CFG / "phase1bn-gpgomea-1000s.json").read_text())
    # GPG-LS-20K: GPG-NOLS-20K with --linearscaling, its own output name
    a_nols, a_ls = nols["arms"]["GPG-NOLS-20K"], ls["arms"]["GPG-LS-20K"]
    assert ls["name"] == "phase1bn-gpgomea-ls" and list(ls["arms"]) == ["GPG-LS-20K"]
    assert {k: v for k, v in ls.items() if k not in ("name", "arms")} == {
        k: v for k, v in nols.items() if k not in ("name", "arms")}
    assert a_ls["argv"] == ["--linearscaling", *a_nols["argv"]]
    assert {k: v for k, v in a_ls.items() if k != "argv"} == {
        k: v for k, v in a_nols.items() if k != "argv"}
    assert a_ls["binary_sha256"] == PATCHED_SHA and a_ls["standardize_target"] is True
    # GPG-NOLS-1000S: the part B argv without --linearscaling, part B datasets and splits 1-10
    part_b = json.loads((REPO / "configs/gomea/phase1f/partB-gpgomea.json").read_text())
    a_t = t["arms"]["GPG-NOLS-1000S"]
    assert t["name"] == "phase1bn-gpgomea-1000s" and list(t["arms"]) == ["GPG-NOLS-1000S"]
    assert a_t["argv"] == [x for x in part_b["arms"]["GPG-IMS4"]["argv"] if x != "--linearscaling"]
    assert a_t["argv"][a_t["argv"].index("--popsize") + 1] == "500"
    assert a_t["argv"][a_t["argv"].index("--time") + 1] == "1000"
    assert t["datasets_dir"] == part_b["datasets_dir"] == "../gomea-results/phase1f/datasets"
    assert t["splits"] == list(range(1, 11)) and t["datasets"] == nols["datasets"]
    assert t["mem_limit_mb"] == 4096 and t["wall_cap_s"] == 1800
    assert a_t["binary"] == a_nols["binary"] and a_t["binary_sha256"] == PATCHED_SHA
    assert a_t["train"] == "trainval" and a_t["standardize_target"] and a_t["progress"]


# ---- the units of GPG-LS-20K, with the real patched binary


def _gp_eval(expr: str, x: list[float]) -> float:
    """Evaluate a GP-GOMEA program as `Node::GetSubtreeHumanExpression` prints it: "(a op b)"
    with op in + - * aq (aq(a, b) = a / sqrt(1 + b^2)), variables x0, x1, ... and numbers."""
    tok = re.findall(r"\(|\)|aq|[+*]|x\d+|-?\d+\.?\d*(?:e[-+]?\d+)?|-", expr)
    pos = 0

    def term():
        nonlocal pos
        t = tok[pos]
        pos += 1
        if t == "(":
            a = term()
            op = tok[pos]
            pos += 1
            b = term()
            assert tok[pos] == ")"
            pos += 1
            return {"+": a + b, "-": a - b, "*": a * b, "aq": a / (1.0 + b * b) ** 0.5}[op]
        return x[int(t[1:])] if t.startswith("x") else float(t)

    v = term()
    assert pos == len(tok), expr
    return v


def _load_dat(path: Path) -> tuple[list[list[float]], list[float]]:
    rows = [list(map(float, ln.split())) for ln in path.read_text().splitlines() if ln.strip()]
    return [r[:-1] for r in rows], [r[-1] for r in rows]


@pytest.mark.skipif(not PATCHED.exists(), reason=f"no patched GP-GOMEA binary at {PATCHED}")
@pytest.mark.parametrize("ls", [True, False])
def test_the_summary_nmse_is_the_nmse_of_the_scaled_model(tmp_path, ls):
    """GP-GOMEA with --linearscaling prints the MSE of a + b*p ((a, b) fitted on its training
    rows). Here there is no --validation and no ERC, so the training rows are the whole train file
    and the program has no rounded constant: the test fits (a, b) itself and checks that the
    summary's train_nmse, test_nmse and the end of the progress curve are the NMSE of a + b*p (in
    % of the variance of the target), and that this is the NMSE of the same model on the
    original target. Without --linearscaling, a = 0 and b = 1."""
    data = gpg_data(tmp_path / "data", n=80)
    argv = ["--functions", "+_-_*_aq", "--gomea", "--initmaxtreeheight", "3", "--popsize", "64",
            "--generations", "5"] + (["--linearscaling"] if ls else [])
    m = {"name": "g", "datasets_dir": str(data), "datasets": ["D"], "splits": [1],
         "wall_cap_s": 120, "arms": {"A": {"binary": str(PATCHED), "binary_sha256": PATCHED_SHA,
                                           "train": "train", "standardize_target": True,
                                           "progress": True, "argv": argv}}}
    (job,) = gpg.expand(m, tmp_path / "out", REPO)
    s = gpg._run_one(job)
    assert s["status"] == "ok" and s["progress_check"]["pass"]
    rd = Path(job["run_dir"])
    xtr, ytr = _load_dat(rd / "train_std.dat")
    xte, yte = _load_dat(rd / "test_std.dat")
    ptr = [_gp_eval(s["final_program"], x) for x in xtr]
    pte = [_gp_eval(s["final_program"], x) for x in xte]
    a, b = sr_eval.linear_scaling(ytr, ptr) if ls else (0.0, 1.0)
    train_nmse, test_nmse = sr_eval.nmse(ytr, ptr, a, b), sr_eval.nmse(yte, pte, a, b)
    # the printed MSEs have 6 decimals; the MSEs here are about 2, so the rounding is < 1e-6
    assert s["train_nmse"] == pytest.approx(train_nmse, rel=1e-5)
    assert s["test_nmse"] == pytest.approx(test_nmse, rel=1e-5)
    assert s["progress_check"]["end_train_nmse"] == pytest.approx(train_nmse, rel=1e-5)
    # the same model on the original target: y = mean + sd * y' / 10
    t = s["target_standardization"]
    _x, y0 = _load_dat(Path(data) / "D" / "splits" / "s1" / "test.dat")
    back = [t["mean"] + t["sd"] * (a + b * p) / 10.0 for p in pte]
    assert sr_eval.nmse(y0, back) == pytest.approx(test_nmse, rel=1e-9)
    if ls:
        assert "Linear scaling coefficients" in (rd / "stdout.txt").read_text()
        # the case can tell the rules apart: the fit is not (0, 1) and the plain NMSE differs
        assert abs(b - 1.0) > 0.1 or abs(a) > 0.1
        assert sr_eval.nmse(yte, pte) != pytest.approx(s["test_nmse"], rel=1e-3)


# ---- the offline rescoring of part B MOSES


def _partb(work: Path, ds: str = "T", seed: int = 1) -> tuple[Path, Path, dict]:
    """A fake part B: a MOSES run made by the runner itself with the part B rule (no select_raw)
    on a split where the raw and the fitted rules select different candidates."""
    ddir = work / "datasets"
    split = lin_split(ddir / ds / "splits" / f"s{seed}")
    partb = work / "partb"
    run = partb / "runs" / f"{ds}__MOSES-CPP__s{seed}"
    job = cpp_job(work / "fake", programs=SELECT, split_dir=split, run_dir=str(run),
                  task=ds, seed=seed, run_id=run.name, arm="MOSES-CPP")
    s = msr._run_one(job)
    return partb, ddir, s


def _listing(d: Path) -> dict:
    return {str(p): p.read_bytes() for p in sorted(d.rglob("*")) if p.is_file()}


def test_rescore_reproduces_part_b_and_applies_the_a1_rule(tmp_path):
    partb, ddir, sb = _partb(tmp_path)
    before = _listing(partb)
    out = tmp_path / "out"
    s = rescore.rescore_run(partb / "runs" / "T__MOSES-CPP__s1", ddir / "T" / "splits" / "s1",
                            out / "runs" / "T__MOSES-1000S__s1")
    assert _listing(partb) == before  # nothing written into part B
    c = s["rescore"]
    assert c["partb_reproduced"] and c["fitted_test_nmse_exact"] and c["fitted_values_match"]
    assert c["train_scaled_identical"] and c["programs_match_stdout"]
    assert s["fit_selection"]["program"] == sb["final_program"] == "*(100 $1)"
    assert s["fit_selection"]["test_nmse"] == sb["test_nmse"]
    assert s["final_program"] == "*(0.001 $2)" and s["fit_selection"]["same_as_raw"] is False
    assert s["arm"] == "MOSES-1000S" and s["selection"] == "raw" and s["actual_evals"] == 2000
    # the A1 rule gives what the runner's select_raw gives on the same split and candidates
    split = ddir / "T" / "splits" / "s1"
    sr = msr._run_one(cpp_job(tmp_path / "sr", programs=SELECT, split_dir=split,
                              select_raw=True))
    for k in ("train_nmse", "val_nmse", "test_nmse", "fit_test_nmse", "final_program"):
        assert s[k] == sr[k], k


def test_rescore_main_writes_a_new_folder_and_refuses_part_b(tmp_path, capsys):
    partb, ddir, _sb = _partb(tmp_path)
    out = tmp_path / "out"
    assert rescore.main([str(partb), str(ddir), str(out), "--datasets", "T", "--splits", "1"]) == 0
    assert "reproduces part B on 1/1" in capsys.readouterr().out
    rows = (out / "rescore.csv").read_text().splitlines()
    assert rows[0].split(",") == rescore.CSV_FIELDS and len(rows) == 2
    assert (out / "runs" / "T__MOSES-1000S__s1" / "candidates.json").exists()
    # an output folder with runs, or inside part B: refused, nothing written
    assert rescore.main([str(partb), str(ddir), str(out), "--datasets", "T", "--splits", "1"]) == 2
    assert rescore.main([str(partb), str(ddir), str(partb / "x"), "--datasets", "T",
                         "--splits", "1"]) == 2
    assert not (partb / "x").exists()


def test_rescore_flags_a_part_b_value_that_it_does_not_reproduce(tmp_path):
    partb, ddir, sb = _partb(tmp_path)
    p = partb / "runs" / "T__MOSES-CPP__s1" / "summary.json"
    p.write_text(json.dumps({**sb, "test_nmse": sb["test_nmse"] * (1 + 1e-12)}))
    s = rescore.rescore_run(partb / "runs" / "T__MOSES-CPP__s1", ddir / "T" / "splits" / "s1",
                            tmp_path / "out" / "r")
    assert s["rescore"]["fitted_selection_match"] and not s["rescore"]["fitted_test_nmse_exact"]
    assert not s["rescore"]["partb_reproduced"]
