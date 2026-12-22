"""`--reduct-memo {off,on}` through the CLI (server round 26; pyMoses extension, not in classic
MOSES).

* the parser: the default off, the two values, the refusal of other values;
* `moses_exec`: on and off print the same stdout and write the same GOMEA log, except one
  "reduct_memo" event at its end (after "contin_eval") with on; the default writes no such event;
* the runner summary: the field `reduct_memo` with on, and no such field with off.

The memo itself is tested in tests/comboreduct/reduct/test_memoized.py.
"""

from __future__ import annotations

import contextlib
import io
import json
import sys
from pathlib import Path

import pytest

from pymoses.comboreduct.reduct import contin_reduction as cr
from pymoses.moses.main.moses_exec import moses_exec

_REPO = Path(__file__).resolve().parents[3]
_TRAIN = _REPO / "tests" / "gomea" / "data" / "const_opt_none" / "train.csv"

# the regression run of test_contin_columns.py (a few hundred evaluations)
_REG = ["moses", "-i", str(_TRAIN), "-uy", "-r1", "-n", "sin", "-n", "exp", "-n", "log",
        "-v", "2400", "-c3", "-m400"]  # fmt: skip
# the BASE-TLS argv (configs/gomea/phase1bk/sr-100K.json)
_BASE_TLS = ["-a", "gomea", "--gomea-fos", "lt-b", "--gomea-pop-size", "dynamic",
             "--hc-fraction-of-nn", "0.05", "--gomea-skip-inactive", "0",
             "--gomea-genotype-memo", "1", "--gomea-contin", "copy",
             "--knob-probe-baseline", "reduced", "--linear-scaling", "terms",
             "--const-opt", "none", "--gomea-accept-complexity-ratio", "0.125",
             "--gomea-deme-store", "accepted"]  # fmt: skip
# the clock fields of the GOMEA log, and its path
_LOG_CLOCK = frozenset({"linkage_s", "variation_s", "timings", "max_time", "telemetry_path"})
_MEMO_KEYS = {"capacity", "entries", "hits", "misses", "no_key", "not_root", "not_stored",
              "evictions", "key_s"}  # fmt: skip


@pytest.fixture(autouse=True)
def _memo_off_after(tmp_path, monkeypatch):
    """Keep moses.log out of the repo; leave the process with the memo off (the default)."""
    monkeypatch.chdir(tmp_path)
    yield
    cr.set_reduct_memo(False)


def _run(argv):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = moses_exec(argv)
    return rc, buf.getvalue()


def _canonical_log(path):
    def strip(x):
        if isinstance(x, dict):
            return {k: strip(v) for k, v in x.items() if k not in _LOG_CLOCK}
        if isinstance(x, list):
            return [strip(v) for v in x]
        return x

    if not path.exists():
        return []
    return [json.dumps(strip(json.loads(x)), sort_keys=True) for x in path.read_text().splitlines()]


def _sr_runner():
    sys.path.insert(0, str(_REPO / "tools" / "gomea"))
    import moses_sr_runner

    return moses_sr_runner


# ------------------------------------------------------------ the parser


def _parse(argv):
    """`argv` (without the program name) through the parser of `moses_exec` and
    `problem_params.parse_options`; the parameters."""
    from tests.moses.scoring.test_contin_columns import _parse as parse

    return parse(argv)


def test_the_parser_accepts_off_and_on_and_the_default_is_off():
    pp = _parse(["-i", str(_TRAIN), "-uy"])
    assert pp.reduct_memo == "off" and not cr.reduct_memo_on()
    assert _parse(["-i", str(_TRAIN), "-uy", "--reduct-memo", "on"]).reduct_memo == "on"
    assert cr.reduct_memo_on()
    assert _parse(["-i", str(_TRAIN), "-uy", "--reduct-memo", "off"]).reduct_memo == "off"
    assert not cr.reduct_memo_on()
    for value in ("", "On", "ON", "1", "true", "yes"):
        with pytest.raises(ValueError, match="--reduct-memo must be one of off, on, got"):
            _parse(["-i", str(_TRAIN), "-uy", "--reduct-memo", value])


# ------------------------------------------------------------ moses_exec


def test_hc_on_and_off_give_the_same_output_and_on_uses_the_memo():
    """HC writes no GOMEA log (without --const-opt), so there is no event; the counters of the
    process show that the option reached the continuous reducer."""
    out = {}
    for name, extra in (("default", []), ("off", ["--reduct-memo", "off"]),
                        ("on", ["--reduct-memo", "on"])):  # fmt: skip
        out[name] = _run([*_REG, *extra])
        rep = cr.reduct_memo_report()
        if name == "on":
            assert rep["hits"] > 0 and rep["misses"] > 0, rep
            assert rep["not_root"] == 0 and rep["not_stored"] == 0, rep
        else:
            assert rep["hits"] + rep["misses"] + rep["no_key"] == 0, rep
    assert out["default"][0] == 0 and len(out["default"][1].splitlines()) == 3
    assert out["default"] == out["off"] == out["on"]


@pytest.mark.parametrize("arm", ["base-tls", "boolean"])
def test_gomea_on_and_off_give_the_same_output_and_log_except_one_event(arm, tmp_path):
    argv = {"base-tls": [*_REG, *_BASE_TLS],
            "boolean": ["moses", "-Hpa", "-k3", "-m200", "-a", "gomea"]}[arm]  # fmt: skip
    out, logs = {}, {}
    for name, extra in (("default", []), ("off", ["--reduct-memo", "off"]),
                        ("on", ["--reduct-memo", "on"])):  # fmt: skip
        log = tmp_path / f"{name}.jsonl"
        out[name] = _run([*argv, *extra, "--gomea-log", str(log)])
        logs[name] = _canonical_log(log)
    assert out["default"][0] == 0 and out["default"][1].strip()
    assert out["default"] == out["off"] == out["on"]
    assert logs["default"] and logs["default"] == logs["off"]
    assert all(json.loads(e)["type"] != "reduct_memo" for e in logs["off"])
    assert logs["on"][:-1] == logs["off"]
    last = json.loads(logs["on"][-1])
    assert last["type"] == "reduct_memo" and {*last} - {"type"} == _MEMO_KEYS
    assert last["capacity"] == cr.REDUCT_MEMO_CAPACITY
    if arm == "base-tls":
        # regression: the column counters come first, then the memo counters
        assert json.loads(logs["on"][-2])["type"] == "contin_eval"
        assert last["hits"] > 0 and last["misses"] > 0
        assert last["not_root"] == 0 and last["not_stored"] == 0
    else:
        # parity has no contin node: the memo is on, but no call reaches it
        assert last["hits"] + last["misses"] + last["no_key"] == 0
    # the runner copies the event into the summary
    runner = _sr_runner()
    assert runner.reduct_memo_summary(tmp_path / "off.jsonl") is None
    assert runner.reduct_memo_summary(tmp_path / "default.jsonl") is None
    assert runner.reduct_memo_summary(tmp_path / "missing.jsonl") is None
    on_log = (tmp_path / "on.jsonl").read_text().splitlines()
    assert runner.reduct_memo_summary(tmp_path / "on.jsonl") == {
        k: v for k, v in json.loads(on_log[-1]).items() if k != "type"}  # fmt: skip


def test_the_run_summary_has_the_counters_of_the_log(tmp_path, monkeypatch):
    """`_run_one` with the fake pyMoses of test_round23_profiler.py and a log made here."""
    runner = _sr_runner()
    sys.path.insert(0, str(_REPO / "tests" / "gomea"))
    from test_round23_profiler import job

    monkeypatch.setenv("FAKE_S", "0.1")
    rm = {"capacity": 2000, "entries": 5, "hits": 9, "misses": 5, "no_key": 1, "not_root": 0,
          "not_stored": 0, "evictions": 0, "key_s": 0.01}  # fmt: skip
    got = {}
    for name, events in (("off", []), ("on", [{"type": "reduct_memo", **rm}])):
        j = job(tmp_path / name, with_pyspy=False)
        Path(j["run_dir"]).mkdir(parents=True)
        (Path(j["run_dir"]) / "events.jsonl").write_text("\n".join(map(json.dumps, events)))
        got[name] = runner._run_one(j)
        assert got[name]["status"] == "ok"
    assert "reduct_memo" not in got["off"] and got["on"]["reduct_memo"] == rm
    assert {*got["on"]} - {*got["off"]} == {"reduct_memo"}
