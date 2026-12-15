# Phase 1bn-100K: the old C++ MOSES at 100,000 evaluations (pre-registration)

**Status: DRAFT, approved as a plan only. Do not start until the user says so.** The user
(2026-12-15): "No just add it to a preregistartion with these considerations so we can run it
correctly next time I have enough time."

**Where it runs:** this local machine, as a one-time exception to the rule "no MOSES runs on the
local machine". The user approved a local run of the old C++ MOSES on 2026-12-15. A new start
needs the user's approval again.

## Origin

| Item | Origin |
|---|---|
| Compare BASE-TLS with GP-GOMEA and MOSES at 100,000 evaluations, on a page | The user (2026-12-15) |
| Only the old HC, with no features that this project added; new runs are needed | The user (2026-12-15): "I don't want the HC with all the new features only I want the old HC's results" |
| Use the old C++ MOSES binary, locally, in the background | The user (2026-12-15) |
| The setup of phase 1bn, the memory and time plan, the stop rules, the analysis | Agent-written, not approved |

## Why

* Rounds 17 and 18 ran pyMoses HC at 100,000 evaluations, but every arm adds features of this
  project (HC-LM: linear scaling, LM, the validation guard; HC-TLS: per-term least squares).
* The old C++ MOSES ran only at 20,000 evaluations (phase 1bn, `PHASE1BN-FINDINGS.md`).
* The comparison page "BASE-TLS vs GP-GOMEA and MOSES at 100K" has no MOSES arm until this runs.

## The arm

**MOSES-CPP-100K:** the phase 1bn arm MOSES-CPP-20K (`configs/gomea/phase1bn/phase1bn-moses.json`)
with only these changes:

| Setting | 1bn (20K) | 1bn-100K |
|---|---|---|
| Budget | `-m 20000` | `-m 100000` |
| Data sets | Air, Con, EnC, EnH, Tow, Yac, Dow | Air, Con, EnC, EnH, Tow, Yac (no Dow: the partners have no Dow at 100,000) |
| Memory limit per run (`mem_limit_mb`, RLIMIT_AS) | 4,096 MB | 2,560 MB (see "Lessons") |
| Splits, wall cap, `cpp_progress`, `select_raw`, binary, data folder | unchanged | unchanged (81–90, 7,200 s, true, true, `../OpenCog/Moses/build/moses/moses/main/moses`, `../gomea-results/phase1bn/datasets`) |

So: the classic regression setup, no time limit, no linear scaling, and the output chosen on the
validation error of the program's own output. 60 runs.

The manifest is `configs/gomea/phase1bn/phase1bn-moses-100k.json` (`mem_limit_mb` 2,560). The
manifest of the stopped attempt (1,024 MB) stays in `../gomea-results/phase1bn-100k/`.

## Lessons from the stopped attempt (2026-12-15, 11:19–11:54)

* Setup: 8 workers, `mem_limit_mb` 1,024, `--split-major`. The watching agent stopped it with
  `kill -- -609120` after 11 runs: 5 ok, 6 failed.
* **Memory.** All 6 failures were `std::bad_alloc` (exit −6) on Air, EnC, EnH and Yac, at
  60,000–96,000 evaluations and about 838 MB peak RSS. The limit is RLIMIT_AS (address space), so
  the allocator fails before RSS reaches the limit. Con's ok runs peaked at 652–704 MB, Tow's at
  about 30 MB. C++ MOSES memory grows with the evaluations (24–212 MB at 20,000).
* **Time.** The runs took about 1,100–2,000 s each before they ended or failed, so about 20–35 min
  per run at 100,000 evaluations. The first estimate (10–25 min) was too low.
* **The partial results are not used.** The 5 ok runs and their NMSE are pilot data. Run all 60
  again from a clean folder.

## Procedure (one start)

1. Ask the user for approval. Check that nothing else heavy runs on the machine.
2. Check the free space: `df -h /tmp /home`. `/home` needs at least 5 GB free.
3. Move the old folder aside, never delete it:
   `mv ../gomea-results/phase1bn-100k ../gomea-results/phase1bn-100k.old-$(date +%s)`.
4. Copy `configs/gomea/phase1bn/phase1bn-moses-100k.json` into a new `../gomea-results/phase1bn-100k/`.
5. Start, from the repo root, in its own process group:
   `TMPDIR=$OUT/tmp setsid nice -n 19 .venv/bin/python tools/gomea/moses_sr_runner.py $OUT/phase1bn-moses-100k.json $OUT --workers 4 --split-major > $OUT/moses.log 2>&1 < /dev/null &`
   Record the PGID in `$OUT/run.pid`.
6. Let a subagent watch it with `while kill -0 <PGID>; do sleep 300; done` (no `pgrep -f`), so the
   user can keep working.

**Resources:** 4 workers × 2,560 MB = 10 GB of address space at most; the expected RSS is lower
(about 1–1.5 GB per run at the end). The machine has 14 GB, with about 7 GB free on 2026-12-15.
**Estimate:** 60 runs × 20–35 min / 4 workers = **about 5–9 h** of wall time at nice 19, longer
when the user works on the machine.

## Stop rules

* Stop the whole run (`kill -- -<PGID>`) and report if 5 or more runs fail with the same error, or
  if `/home` falls below 3 GB free.
* Do not raise the memory limit or change the setup without the user. If one data set fails at
  2,560 MB on most splits, report it; the user decides between a higher limit with fewer workers
  and leaving that data set out.

## Analysis

* **Partners:** BASE-TLS-100K (round 16), GPG-100K and SB-LS-100K (round 20), splits 81–90, from
  `pyMoses-suite-tmp/round20/server/b20c/gomea-results/phase1bp/report-stage1/runs.csv`. The test
  NMSE scale (×100) is the same as the runner's (checked 2026-12-15).
* **Primary:** BASE-TLS-100K against MOSES-CPP-100K on test NMSE, 60 pairs (6 data sets × 10
  splits). Wilcoxon signed-rank on the log ratios (`benchmarks.gomea.stats.wilcoxon_signed_rank`;
  scipy is not installed), verdict p < 0.025 and a ratio ≤ 0.9 or ≥ 1.111, as in the server
  rounds. One primary contrast, so no Holm.
* **Secondary (Holm over the group):** GPG-100K against MOSES-CPP-100K on test NMSE; program size
  of BASE-TLS-100K against MOSES-CPP-100K.
* **Descriptive:** per data set medians (test, training, gap, size, evaluations), and SB-LS-100K.
  CPU time is not compared: this machine is not the server, and C++ is not Python.
* **Failed runs:** report the count per data set. If more than 25 % of the pairs failed, the
  verdict is "undecided" (the A1 rule of round 21).
* **Size:** each tool counts its own nodes. Before the size contrast, check that the BASE-TLS
  `size` column and the MOSES size count the same thing (the watching agent noted a possible
  `n_terms` difference); if they do not, the size contrast is descriptive only.
* **Then:** add MOSES-CPP-100K to the comparison page, as an arm with its own label ("C++ MOSES,
  old HC, no linear scaling").

A draft analysis script by the watching agent is in `tools/gomea/phase1bn_100k_report.py`. It is
not reviewed, has absolute paths, and does not yet do the Holm group or the 25 % rule. Review and
finish it (by a subagent, with an RV16 review) before the run.
