"""tools/gomea/moses_sr_runner.py: the manifest key `"order": "split-major"` (server round 25,
review R25-1).

With the key, main() gives the jobs to the pool in the order of `--split-major`: split, then
dataset (by name), then arm (by name). So the runs of the arms of one dataset and split start
next to each other. Without the key the order is that of expand(), as before: dataset, then
arm, then split. expand() refuses another value. A fake pool records the order: no MOSES run.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools" / "gomea"))
import moses_sr_runner as sr  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
DATASETS = ["Tow", "Air", "Con"]  # not in name order
SPLITS = [82, 81]  # not in number order
ARMS = ["RT", "LTB"]  # not in name order
DATASET_MAJOR = [(d, a, s) for d in DATASETS for a in ARMS for s in SPLITS]
SPLIT_MAJOR = [(d, a, s) for s in sorted(SPLITS) for d in sorted(DATASETS) for a in sorted(ARMS)]


def _manifest(**kw):
    arm = {"binary": ".venv/bin/moses", "budget": {"evals": 100}, "argv": ["-a", "gomea"]}
    return {"name": "order-test", "datasets_dir": "d", "datasets": DATASETS, "splits": SPLITS,
            "wall_cap_s": 60, "arms": {a: dict(arm) for a in ARMS}, **kw}


def _keys(jobs):
    return [(j["task"], j["arm"], j["seed"]) for j in jobs]


def _main(tmp_path, monkeypatch, manifest, *opts):
    """The jobs in the order in which main() gives them to the pool (a fake pool: no run)."""
    seen = []

    class Pool:
        def __init__(self, workers, maxtasksperchild=None):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def imap_unordered(self, fn, jobs):
            seen.extend(jobs)
            return ({"run_id": j["run_id"], "status": "ok", "n_evals": 0, "train_nmse": None,
                     "test_nmse": None} for j in jobs)

    monkeypatch.setattr(sr, "mp", SimpleNamespace(
        get_context=lambda kind: SimpleNamespace(Pool=Pool)))
    f = tmp_path / "manifest.json"
    f.write_text(json.dumps(manifest))
    monkeypatch.setattr(sys, "argv", ["moses_sr_runner.py", str(f), str(tmp_path / "out"),
                                      "--workers", "2", *opts])
    assert sr.main() == 0
    return seen


def test_without_the_key_the_order_is_that_of_expand(tmp_path, monkeypatch):
    m = _manifest()
    jobs = sr.expand(m, tmp_path, REPO)
    assert _keys(jobs) == DATASET_MAJOR
    assert sr.order_jobs(jobs, m) == jobs
    assert _keys(_main(tmp_path, monkeypatch, m)) == DATASET_MAJOR


def test_the_key_gives_the_order_of_split_major(tmp_path, monkeypatch):
    plain, keyed = _manifest(), _manifest(order="split-major")
    # the key does not change the jobs or the order of expand()
    assert sr.expand(keyed, tmp_path, REPO) == sr.expand(plain, tmp_path, REPO)
    with_key = _main(tmp_path, monkeypatch, keyed)
    assert _keys(with_key) == SPLIT_MAJOR
    # the same order (and the same jobs) as --split-major without the key, and both together
    assert _main(tmp_path, monkeypatch, plain, "--split-major") == with_key
    assert _main(tmp_path, monkeypatch, keyed, "--split-major") == with_key
    assert sorted(with_key, key=lambda j: j["run_id"]) \
        == sorted(_main(tmp_path, monkeypatch, plain), key=lambda j: j["run_id"])
    # the two arms of each dataset and split are next to each other
    for a, b in zip(with_key[::2], with_key[1::2], strict=True):
        assert (a["task"], a["seed"]) == (b["task"], b["seed"])
        assert (a["arm"], b["arm"]) == ("LTB", "RT")


@pytest.mark.parametrize("value", ["dataset-major", "Split-Major", "split_major", "", None,
                                   ["split-major"], True, 1])
def test_another_value_is_refused(value, tmp_path, monkeypatch):
    m = _manifest(order=value)
    with pytest.raises(ValueError, match="order must be one of"):
        sr.expand(m, tmp_path, REPO)
    with pytest.raises(ValueError, match="order must be one of"):
        sr.order_jobs([], m)
    # main() stops before it writes anything or starts a run
    with pytest.raises(ValueError, match="order must be one of"):
        _main(tmp_path, monkeypatch, m)
    assert not (tmp_path / "out").exists()
