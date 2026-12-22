"""Server round 13: without ``--exemplar-selection lexicase``, the round's arms are
byte-identical to the code before epsilon-lexicase exemplar selection existed.

The reference files in ``data/exemplar_selection_24180d4/`` were captured at commit 24180d4
(before any code for ``--exemplar-selection``) by running this module as a script there::

    .venv/bin/python tests/gomea/test_exemplar_selection_identity.py OUT_DIR

Cases: table regression runs on ``data/const_opt_none/train.csv`` (40 rows) with the fixed
regression setup of ``tools/gomea/moses_sr_runner.py`` and the round 12 flags
(``configs/gomea/phase1bf/``; the validation table of the guard is the training table):

* ``base-info``: BASE at ``-m 1500`` and log level INFO;
* ``base-div``: BASE-DIV (BASE + ``--diversity-pressure 240 --diversity-autoscale 0``, that
  is 6 x the rows; it uses the behavioural-score recompute of the merge);
* ``base-bscore``: BASE with ``-t1`` (``keep_bscore``: the same recompute, the behavioural
  scores printed);
* ``hc-lm``: HC-LM;
* ``bool-gomea`` (``-H pa -k 3 -a gomea``) and ``bool-hc`` (``-H pa -k 3 -a hc``): Boolean.

Compared: the full MOSES stdout, the MOSES log (``-f``) and the ``--gomea-log`` file. The log
comparison leaves out the time stamp of each line, the host name, the path of the test data
(replaced by DATA) and the wall-clock column (``elapsed``) of the "Stats:" rows. The
``--gomea-log`` comparison leaves out the wall-clock fields (``CLOCK_KEYS``) and replaces
the path of the test data by DATA.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
from contin_eval_default import without_final_contin_eval

REPO = Path(__file__).resolve().parents[2]
DATA = Path(__file__).resolve().parent / "data" / "const_opt_none"
REF = Path(__file__).resolve().parent / "data" / "exemplar_selection_24180d4"
TRAIN = DATA / "train.csv"


def _reg(m: str) -> list[str]:
    return ["-i", str(TRAIN), "-u", "y", "-r", "1", "-n", "sin", "-n", "exp", "-n", "log",
            "-v", "2400", "-c", "10", "-V1", "-l", "WARN", "-m", m]


# The round 12 arms (configs/gomea/phase1bf/), flag for flag.
_BASE = [
    "-a", "gomea", "--gomea-fos", "lt-b", "--gomea-pop-size", "dynamic",
    "--hc-fraction-of-nn", "0.05", "--gomea-skip-inactive", "0",
    "--gomea-genotype-memo", "1", "--gomea-contin", "copy",
    "--knob-probe-baseline", "reduced", "--linear-scaling", "1",
    "--const-opt", "lm", "--const-opt-guard", "val",
    "--gomea-accept-complexity-ratio", "0.125", "--gomea-deme-store", "accepted",
]  # fmt: skip
_HC_LM = ["-a", "hc", "--knob-probe-baseline", "reduced", "--linear-scaling", "1",
          "--const-opt", "lm", "--const-opt-guard", "val"]
_VAL = ["--const-opt-val", str(TRAIN)]
_DIV = ["--diversity-pressure", "240", "--diversity-autoscale", "0"]

CASES = {
    "base-info": _reg("1500") + _BASE + _VAL + ["-l", "INFO"],
    "base-div": _reg("1500") + _BASE + _VAL + _DIV,
    "base-bscore": _reg("1500") + _BASE + _VAL + ["-t1"],
    "hc-lm": _reg("1500") + _HC_LM + _VAL,
    "bool-gomea": [
        "-H", "pa", "-k", "3", "-r", "5", "-m", "2000", "-a", "gomea",
        "--gomea-pop-size", "dynamic", "--gomea-genotype-memo", "1",
        "--gomea-deme-store", "accepted", "--gomea-accept-complexity-ratio", "0.125",
    ],  # fmt: skip
    "bool-hc": ["-H", "pa", "-k", "3", "-r", "1", "-m", "2000", "-a", "hc", "-l", "WARN"],
}

CLOCK_KEYS = frozenset({"linkage_s", "variation_s", "timings", "max_time"})
_MAIN = ("import sys; from pymoses.moses.main.moses_exec import moses_exec; "
         "sys.exit(moses_exec(sys.argv[1:]))")
_STAMP = re.compile(r"^\[\d{4}-\d\d-\d\d \d\d:\d\d:\d\d:\d{3}\] ")


def canonical_log(text: str) -> str:
    """The MOSES log without its clock and host values (see the module docstring)."""
    out = []
    for line in text.splitlines():
        line = _STAMP.sub("", line)
        if line.startswith("[INFO] hostname:"):
            continue
        line = line.replace(str(DATA), "DATA")
        head, sep, rest = line.partition("Stats: ")
        if sep and not rest.startswith("#"):
            f = rest.split("\t")
            if len(f) > 2:
                f[2] = "T"
            line = head + sep + "\t".join(f)
        out.append(line)
    return "\n".join(out) + "\n"


def canonical_events(text: str) -> str:
    """The ``--gomea-log`` events without their wall-clock fields."""
    lines = []
    for line in without_final_contin_eval(text.splitlines()):
        ev = {k: v for k, v in json.loads(line).items() if k not in CLOCK_KEYS}
        lines.append(json.dumps(ev, sort_keys=True))
    return ("\n".join(lines) + "\n").replace(str(DATA), "DATA") if lines else ""


def run_case(argv: list[str], workdir: Path) -> tuple[str, str, str]:
    """(stdout, canonical MOSES log, canonical --gomea-log) of one run in ``workdir``. Each
    run is a new process: the MOSES logger opens its file once per process."""
    for f in ("moses.log", "events.jsonl"):
        (workdir / f).unlink(missing_ok=True)
    r = subprocess.run(
        [sys.executable, "-c", _MAIN, "moses", *argv, "--gomea-log", "events.jsonl",
         "-f", "moses.log"],
        cwd=workdir, env={**os.environ, "PYTHONPATH": str(REPO)}, capture_output=True,
        text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-2000:]
    ev = workdir / "events.jsonl"
    return (r.stdout, canonical_log((workdir / "moses.log").read_text()),
            canonical_events(ev.read_text()) if ev.exists() else "")


_EXPLICIT = ["--exemplar-selection", "boltzmann"]


@pytest.mark.parametrize("case", sorted(CASES))
@pytest.mark.parametrize("extra", [[], _EXPLICIT], ids=["absent", "boltzmann"])
def test_round_13_arms_without_lexicase_are_byte_identical_to_24180d4(case, extra, tmp_path):
    """``--exemplar-selection boltzmann`` (the default) is the same as no option; only the
    command line in the INFO log names it."""
    stdout, log, events = run_case(CASES[case] + extra, tmp_path)
    assert stdout == (REF / f"{case}.out").read_text()
    assert log.replace(" " + " ".join(_EXPLICIT), "") == (REF / f"{case}.log").read_text()
    assert events == (REF / f"{case}.events.jsonl").read_text()


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    for name in sorted(CASES):
        work = out / f"work-{name}"
        work.mkdir(exist_ok=True)
        s, lg, e = run_case(CASES[name], work)
        (out / f"{name}.out").write_text(s)
        (out / f"{name}.log").write_text(lg)
        (out / f"{name}.events.jsonl").write_text(e)
        print(name, len(s.splitlines()), "stdout lines,", len(lg.splitlines()), "log lines,",
              len(e.splitlines()), "events")
