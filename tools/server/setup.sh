#!/usr/bin/env bash
# Set up a fresh clone for the unattended server round (docs/gomea/SERVER-RUN.md).
#
#   bash tools/server/setup.sh
#
# Idempotent: rerunning it skips what is already in place. No sudo and nothing
# system-wide: every download goes under ../gomea-results/toolchain/ (or $TOOLCHAIN_DIR).
# The results root is ../gomea-results next to the clone; with GOMEA_RESULTS=/some/dir set
# and no ../gomea-results yet, ../gomea-results is created as a symlink to it.
#
# Steps (log: ../gomea-results/server-run/setup.log; summary at the end):
#   1. disk     free space under the results root (warning below 20 GB)
#   2. uv       uv $UV_VERSION (pinned; downloaded and checksum-verified if not on PATH)
#   3. python   CPython $PY_VERSION exactly, uv-managed, under the toolchain dir
#   4. venv     .venv from that Python; pip install -e . pytest==9.1.1, then py-spy==0.4.4
#               (the profiler of server round 23; a failure is a warning only)
#   5. datasets ../gomea-results/phase1f/datasets/<Abbr>/ for Air Bos Con EnC EnH WiR WiW
#               Yac, rebuilt from data/gomea-sr/ and verified (splits 1-90; 31-40 are the
#               fresh splits of round 11, 41-50 those of round 12, 51-60 those of
#               round 13, 61-70 those of round 14, 71-80 those of round 15 and 81-90 those
#               of round 16, and a set with fewer splits is rebuilt);
#               and for Dow and Tow (no licence, not committed: data/gomea-sr/README.md),
#               the raw gpzgd files are
#               downloaded to <Abbr>/raw/ at a pinned commit, checked against their SHA-256,
#               and built with sr_datasets.py --from-raw (full.csv and splits.json checked
#               against data/gomea-sr). A missing or wrong file fails this step and names
#               the dataset; phase 1ar (which needs them) then does not start.
#   6. gpgomea  the authors' GP-GOMEA (750220c) and the seed build, for phases 1ai/1aj
#               only, so a failure here is NOT fatal; result in server-run/gpgomea-build.json.
#               Uses the system toolchain if it is complete, else (or with FORCE_CONDA=1)
#               a pinned micromamba + conda-forge environment. REBUILD_GPGOMEA=1 rebuilds.
#   6b. gpgomea-el  (server round 20) GP-GOMEA 750220c with the exact evaluation limit of
#               Phase 1bn (docs/gomea/phase1bn-results/gpgomea-evallimit.diff), built with the
#               toolchain route of step 6 into ../gomea-results/gpgomea-evallimit-build/, and
#               its smoke run (tools/server/gpgomea_evallimit_smoke.py: the search must stop
#               exactly at its limit). NOT fatal; result in server-run/gpgomea-evallimit-build.json.
#               REBUILD_GPGOMEA=1 rebuilds it too.
#   6c. gpgomea-rd  (server round 20) the diagnostic build D1: the source of 6b plus
#               docs/gomea/round20/gpgomea-rdodiag.diff (both patches checked by their SHA-256;
#               counters of the RDO path in one stdout line, no change of the search), built
#               with the toolchain route of step 6 into ../gomea-results/gpgomea-rdodiag-build/.
#               NOT fatal (only the two D1 runs of the round 20 probe need it); result in
#               server-run/gpgomea-rdodiag-build.json. REBUILD_GPGOMEA=1 rebuilds it too.
#   7. env      server-run/environment.json (machine, limits, versions, git, pip freeze)
# Exit code 0 when every required step (all but 1, 6, 6b and 6c) is OK.
set -u
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$REPO" || exit 1

UV_VERSION=0.13.0
UV_SHA256=b0828fc4cdc47d65951e94b5f0a15a5364420e8dcd88723f3b21e7a2eb30bbc3  # musl tarball
PY_VERSION=3.14.8
MM_VERSION=2.8.1-1
MM_SHA256=77b7790ec97f64581118f103585b175df4306f95829b0fa6bfe4a19cc88a1182  # micromamba-linux-64
GPG_URL=https://github.com/marcovirgolin/GP-GOMEA
GPG_COMMIT=750220c
# Reference (netlib) BLAS/LAPACK, as on the local machine: with OpenBLAS the tiny-problem
# output differs from the local build from generation 2 on; with netlib it is identical.
CONDA_SPECS=(python=3.14.9 numpy=2.5.4 libboost-devel=1.92.0 libboost-python-devel=1.92.0
             gxx=16.2.0 sysroot_linux-64=2.28 "libblas=3.11.0=*netlib" "liblapack=3.11.0=*netlib")
DATASETS=(Air Bos Con EnC EnH WiR WiW Yac)
# Dow and Tow: downloaded (abbr, gpzgd file, raw SHA-256 from the local PROVENANCE.md).
GPZGD_COMMIT=42e5a1829a0b8a2eb50e116000001f82c770791e
GPZGD_RAW=https://raw.githubusercontent.com/grantdick/gpzgd/$GPZGD_COMMIT/problems/data
DOWNLOADED=("Dow dowchem 0e55bcd11740d65ab7c3fe80df8e2636b0e84840c46fc9182086868a5c9f52aa"
            "Tow tower 7d353f109f0d13c4c372ec9c3b7580580d351f0b29e395c9b05a0e89bc6492db")

if [ -n "${GOMEA_RESULTS:-}" ] && [ ! -e ../gomea-results ]; then
    mkdir -p "$GOMEA_RESULTS" && ln -s "$(cd "$GOMEA_RESULTS" && pwd)" ../gomea-results
fi
mkdir -p ../gomea-results/server-run || exit 1
RES=$(cd ../gomea-results && pwd)
SR=$RES/server-run
TC=${TOOLCHAIN_DIR:-$RES/toolchain}
mkdir -p "$TC/downloads"
exec > >(tee -a "$SR/setup.log") 2>&1
echo "=== setup.sh $(date -u +%FT%TZ) repo $REPO results $RES toolchain $TC"

STEPS=(); STATUS=(); NOTES=()
record() { STEPS+=("$1"); STATUS+=("$2"); NOTES+=("$3"); echo "--- step $1: $2 ${3:+($3)}"; }
note() { echo "    $*"; }

fetch() {  # url dest sha256
    local url=$1 dest=$2 sha=$3
    if [ -f "$dest" ] && echo "$sha  $dest" | sha256sum -c --status - 2>/dev/null; then return 0; fi
    rm -f "$dest.part"
    local i
    for i in 1 2 3; do
        if curl -fsSL --retry 3 --connect-timeout 30 -o "$dest.part" "$url"; then break; fi
        note "download attempt $i of $url failed"; sleep 5
    done
    [ -f "$dest.part" ] || return 1
    if ! echo "$sha  $dest.part" | sha256sum -c --status -; then
        note "checksum mismatch for $url: $(sha256sum "$dest.part" | cut -d' ' -f1) != $sha"
        rm -f "$dest.part"; return 1
    fi
    mv "$dest.part" "$dest"
}

# ---- 1. disk
step_disk() {
    local kb gb
    kb=$(df -Pk "$RES" | awk 'NR==2 {print $4}')
    gb=$((kb / 1024 / 1024))
    if [ "$gb" -lt 20 ]; then record disk WARN "only $gb GB free under $RES (want >= 20 GB)"
    else record disk OK "$gb GB free under $RES"; fi
}

# ---- 2. uv
UV=""
step_uv() {
    local c
    for c in "$TC/uv-$UV_VERSION/uv" "$(command -v uv 2>/dev/null)"; do
        if [ -n "$c" ] && [ -x "$c" ] && "$c" --version 2>/dev/null | grep -q "^uv $UV_VERSION\b"; then
            UV=$c; record uv OK "$("$UV" --version) at $UV"; return 0
        fi
    done
    local tgz=$TC/downloads/uv-$UV_VERSION-x86_64-unknown-linux-musl.tar.gz
    if ! fetch "https://github.com/astral-sh/uv/releases/download/$UV_VERSION/uv-x86_64-unknown-linux-musl.tar.gz" \
            "$tgz" "$UV_SHA256"; then
        record uv FAILED "could not download uv $UV_VERSION"; return 1
    fi
    mkdir -p "$TC/uv-$UV_VERSION"
    tar xzf "$tgz" -C "$TC/uv-$UV_VERSION" --strip-components=1 || { record uv FAILED "untar"; return 1; }
    UV=$TC/uv-$UV_VERSION/uv
    "$UV" --version >/dev/null 2>&1 || { record uv FAILED "$UV does not run"; return 1; }
    record uv OK "$("$UV" --version) installed at $UV"
}

# ---- 3. python
PYBIN=""
step_python() {
    [ -n "$UV" ] || { record python FAILED "no uv"; return 1; }
    export UV_PYTHON_INSTALL_DIR=$TC/python UV_CACHE_DIR=$TC/uv-cache
    PYBIN=$(cd "$TC" && env -u VIRTUAL_ENV "$UV" python find --managed-python "$PY_VERSION" 2>/dev/null)
    if [ -z "$PYBIN" ]; then
        "$UV" python install --no-bin "$PY_VERSION" || { record python FAILED "uv python install $PY_VERSION"; return 1; }
        PYBIN=$(cd "$TC" && env -u VIRTUAL_ENV "$UV" python find --managed-python "$PY_VERSION" 2>/dev/null)
    fi
    local v
    v=$("$PYBIN" -c 'import sys; print(sys.version.split()[0])' 2>/dev/null)
    if [ "$v" != "$PY_VERSION" ]; then record python FAILED "found '$PYBIN' version '$v'"; return 1; fi
    record python OK "CPython $v at $PYBIN"
}

# ---- 4. venv
step_venv() {
    [ -n "$PYBIN" ] || { record venv FAILED "no Python $PY_VERSION"; return 1; }
    local want have
    want=$("$PYBIN" -c 'import sys; print(sys.base_prefix)')
    if [ -x .venv/bin/python ]; then
        have=$(.venv/bin/python -c 'import sys; print(sys.base_prefix)' 2>/dev/null)
        if [ "$have" != "$want" ]; then
            note ".venv is from '$have', not '$want': moving it to .venv.old-$(date +%s)"
            mv .venv ".venv.old-$(date +%s)"
        fi
    fi
    if [ ! -x .venv/bin/python ]; then
        "$PYBIN" -m venv .venv || { record venv FAILED "python -m venv"; return 1; }
    fi
    .venv/bin/python -m pip install -q --disable-pip-version-check -e . pytest==9.1.1 \
        || { record venv FAILED "pip install -e . pytest==9.1.1"; return 1; }
    # server round 23: py-spy apart, so a failure does not stop the setup (the py-spy
    # self-check of S0 then fails and PROF-SPY runs with cProfile)
    .venv/bin/python -m pip install -q --disable-pip-version-check py-spy==0.4.4 \
        || record py-spy WARN "pip install py-spy==0.4.4 failed (S0 self-check falls back to cProfile)"
    if ! .venv/bin/python -c "import pathlib, pymoses; assert pathlib.Path(pymoses.__file__).resolve().is_relative_to(pathlib.Path('$REPO').resolve())"; then
        record venv FAILED "pymoses does not import from $REPO"; return 1
    fi
    if ! .venv/bin/moses --help 2>&1 | grep -q "usage: moses"; then record venv FAILED ".venv/bin/moses --help fails"; return 1; fi
    .venv/bin/python -m pip freeze --all > "$SR/pip-freeze.txt"
    record venv OK "$(.venv/bin/python -V) pytest $(.venv/bin/python -c 'import pytest; print(pytest.__version__)'), $(.venv/bin/py-spy --version 2>/dev/null || echo 'py-spy missing'), pymoses editable from $REPO"
}

# ---- 5. datasets
dataset_ok() {  # dir abbr: full.csv, splits.json and the 720 split files (90 splits x 8) verified
    local D=$1 a=$2
    [ -f "$D/$a/full.csv" ] && [ -f "$D/$a/splits/splits.json" ] \
        && [ "$(sha256sum < "$D/$a/full.csv" | cut -d' ' -f1)" = "$(grep " $a/full.csv" data/gomea-sr/SHA256SUMS | cut -d' ' -f1)" ] \
        && cmp -s "$D/$a/splits/splits.json" "data/gomea-sr/$a/splits.json" \
        && [ "$(find "$D/$a/splits" -mindepth 2 -type f | wc -l)" -eq 720 ]
}
step_datasets() {
    [ -x .venv/bin/python ] || { record datasets FAILED "no venv"; return 1; }
    local D=$RES/phase1f/datasets todo=() a f sha line built=() bad=()
    mkdir -p "$D"
    for a in "${DATASETS[@]}"; do
        dataset_ok "$D" "$a" || todo+=("$a")
    done
    if [ ${#todo[@]} -gt 0 ]; then
        if .venv/bin/python tools/gomea/sr_datasets.py "$D" "${todo[@]}" --from-full data/gomea-sr > "$SR/datasets.json"; then
            built+=("${todo[@]}")
        else
            bad+=("${todo[*]}: sr_datasets.py --from-full failed")
        fi
    fi
    for line in "${DOWNLOADED[@]}"; do
        read -r a f sha <<< "$line"
        dataset_ok "$D" "$a" && continue
        mkdir -p "$D/$a/raw"
        if ! fetch "$GPZGD_RAW/$f" "$D/$a/raw/$f" "$sha"; then
            note "DATASET $a: download of $GPZGD_RAW/$f failed, or its SHA-256 is not $sha"
            bad+=("$a: download or raw SHA-256 check failed ($GPZGD_RAW/$f)"); continue
        fi
        if .venv/bin/python tools/gomea/sr_datasets.py "$D" "$a" --from-raw data/gomea-sr > "$SR/datasets-$a.json"; then
            built+=("$a")
        else
            note "DATASET $a: sr_datasets.py --from-raw failed (full.csv or splits.json differs)"
            bad+=("$a: sr_datasets.py --from-raw failed")
        fi
    done
    cp data/gomea-sr/SHA256SUMS data/gomea-sr/PROVENANCE.md "$D/" 2>/dev/null
    if [ ${#bad[@]} -gt 0 ]; then
        record datasets FAILED "$(IFS=';'; echo "${bad[*]}") (phase 1ar needs Dow and Tow and will not start)"; return 1
    fi
    if [ ${#built[@]} -eq 0 ]; then
        record datasets OK "all $(( ${#DATASETS[@]} + ${#DOWNLOADED[@]} )) present and verified"
    else
        record datasets OK "built ${built[*]} (verified against data/gomea-sr)"
    fi
}

# ---- 6. GP-GOMEA (non-fatal)
GPG_SRC=$RES/src/GP-GOMEA
GPG_B1=$RES/phase1b/gpgomea-build
GPG_B2=$RES/gpgomea-seed-build
GPG_JSON=$SR/gpgomea-build.json
GPG_LOG=$SR/gpgomea-build.log
system_toolchain_ok() {
    command -v g++ >/dev/null && command -v python3 >/dev/null || return 1
    python3 -c 'import sys, numpy; assert sys.version_info[:2] == (3, 14)' 2>/dev/null || return 1
    local t; t=$(mktemp -d)
    cat > "$t/t.cpp" <<'EOF'
#include <boost/program_options.hpp>
#include <boost/python.hpp>
#include <boost/python/numpy.hpp>
int main() { boost::program_options::options_description d("x"); return 0; }
EOF
    local PYINC NPINC
    PYINC=$(python3 -c "import sysconfig;print(sysconfig.get_paths()['include'])")
    NPINC=$(python3 -c "import numpy;print(numpy.get_include())")
    g++ -std=c++17 "$t/t.cpp" -I "$PYINC" -I "$NPINC" -o "$t/t" -llapack -lblas -lboost_program_options \
        -lboost_filesystem -lboost_python314 -lboost_numpy314 -lpython3.14 >/dev/null 2>&1 && "$t/t"
    local rc=$?
    rm -rf "$t"
    return $rc
}
MM=""
conda_env() {  # sets CENV
    MM=$TC/micromamba-$MM_VERSION/micromamba
    mkdir -p "$(dirname "$MM")"
    fetch "https://github.com/mamba-org/micromamba-releases/releases/download/$MM_VERSION/micromamba-linux-64" \
        "$MM" "$MM_SHA256" || { note "micromamba download failed"; return 1; }
    chmod +x "$MM"
    export MAMBA_ROOT_PREFIX=$TC/mamba-root
    CENV=$TC/gpgomea-env
    if [ ! -f "$CENV/.specs" ] || [ "$(cat "$CENV/.specs")" != "${CONDA_SPECS[*]}" ]; then
        rm -rf "$CENV"
        "$MM" create -y -q -p "$CENV" -c conda-forge --override-channels "${CONDA_SPECS[@]}" \
            || { note "micromamba create failed"; return 1; }
        echo "${CONDA_SPECS[*]}" > "$CENV/.specs"
    fi
    "$MM" env export -p "$CENV" --explicit > "$SR/gpgomea-conda-explicit.txt" 2>/dev/null || true
    return 0
}
build_with() {  # route -> builds both binaries
    local route=$1
    (
        set -e
        if [ "$route" = conda ]; then
            export PATH="$CENV/bin:$PATH"
            if [ -x "$CENV/bin/x86_64-conda-linux-gnu-g++" ]; then export GPGOMEA_CXX=$CENV/bin/x86_64-conda-linux-gnu-g++
            else export GPGOMEA_CXX=$CENV/bin/g++; fi
            export GPGOMEA_CXXFLAGS="-I$CENV/include"
            export GPGOMEA_LDFLAGS="-L$CENV/lib -Wl,-rpath,$CENV/lib -Wl,-rpath-link,$CENV/lib"
        fi
        echo "route $route: $("${GPGOMEA_CXX:-g++}" --version | head -1); python3 = $(command -v python3)"
        bash tools/gomea/build_gpgomea.sh "$GPG_SRC" "$GPG_B1"
        bash tools/gomea/build_gpgomea_seed.sh "$GPG_SRC" "$GPG_B2" "$GPG_B1/armadillo-code-14.0.2"
    ) >> "$GPG_LOG" 2>&1
}
gpg_json() {  # ok route error
    .venv/bin/python - "$1" "$2" "$3" "$GPG_JSON" "$GPG_B1/gpgomea" "$GPG_B2/gpgomea-seed" "$SR/gpgomea-smoke.json" "$GPG_SRC" <<'EOF'
import hashlib, json, os, subprocess, sys
ok, route, err, out, b1, b2, smoke, src = sys.argv[1:]
def sha(p):
    try: return hashlib.sha256(open(p, "rb").read()).hexdigest()
    except OSError: return None
def ldd(p):
    try: return subprocess.run(["ldd", p], capture_output=True, text=True).stdout.splitlines()
    except OSError: return None
s = json.load(open(smoke)) if os.path.exists(smoke) else None
head = subprocess.run(["git", "-C", src, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
rec = {"ok": ok == "1", "route": route or None, "error": err or None, "gp_gomea_commit": head or None,
       "binaries": {b1: sha(b1), b2: sha(b2)},
       "smoke_ok": s["ok"] if s else None, "smoke_matches_local": s["matches_local"] if s else None,
       "smoke": {k: {f: v.get(f) for f in ("ok", "rc", "best", "local_best", "evaluations", "matches_local", "sha256")}
                 for k, v in (s or {}).items() if isinstance(v, dict)},
       "ldd": {b1: ldd(b1), b2: ldd(b2)}}
json.dump(rec, open(out + ".tmp", "w"), indent=1); os.replace(out + ".tmp", out)
EOF
}
step_gpgomea() {
    if [ -z "${REBUILD_GPGOMEA:-}" ] && [ -f "$GPG_JSON" ] && [ -x "$GPG_B1/gpgomea" ] && [ -x "$GPG_B2/gpgomea-seed" ] \
       && .venv/bin/python -c "import json,sys; sys.exit(0 if json.load(open('$GPG_JSON'))['ok'] else 1)" 2>/dev/null \
       && .venv/bin/python tools/server/gpgomea_smoke.py "$GPG_B1/gpgomea" "$GPG_B2/gpgomea-seed" \
            "$RES/phase1f/datasets" --out "$SR/gpgomea-smoke.json" > /dev/null; then
        record gpgomea OK "already built ($(.venv/bin/python -c "import json; d=json.load(open('$GPG_JSON')); print('route', d['route'], '; output matches local:', d['smoke_matches_local'])"))"
        return 0
    fi
    rm -f "$SR/gpgomea-smoke.json"
    echo "=== $(date -u +%FT%TZ)" >> "$GPG_LOG"
    if [ ! -d "$GPG_SRC/.git" ]; then
        mkdir -p "$(dirname "$GPG_SRC")"
        git clone -q "$GPG_URL" "$GPG_SRC" >> "$GPG_LOG" 2>&1 \
            || { gpg_json 0 "" "git clone $GPG_URL failed"; record gpgomea FAILED "git clone failed (phases 1ai, 1aj will be skipped)"; return 1; }
    fi
    if ! git -C "$GPG_SRC" checkout -q "$GPG_COMMIT" >> "$GPG_LOG" 2>&1; then
        git -C "$GPG_SRC" fetch -q origin >> "$GPG_LOG" 2>&1
        git -C "$GPG_SRC" checkout -q "$GPG_COMMIT" >> "$GPG_LOG" 2>&1 \
            || { gpg_json 0 "" "checkout $GPG_COMMIT failed"; record gpgomea FAILED "checkout $GPG_COMMIT failed"; return 1; }
    fi
    # A route whose tiny-problem output matches the local build wins; otherwise the first
    # route that works is used (rebuilt if a later route overwrote it).
    local routes=() r err="" fallback="" last=""
    if [ "${FORCE_CONDA:-0}" != 1 ] && system_toolchain_ok; then routes+=(system); fi
    routes+=(conda)
    for r in "${routes[@]}"; do
        note "GP-GOMEA: trying the $r toolchain (log $GPG_LOG)"
        if [ "$r" = conda ] && ! conda_env >> "$GPG_LOG" 2>&1; then err="$err conda env failed;"; continue; fi
        last=$r
        if ! build_with "$r"; then err="$err $r build failed;"; continue; fi
        if ! .venv/bin/python tools/server/gpgomea_smoke.py "$GPG_B1/gpgomea" "$GPG_B2/gpgomea-seed" \
               "$RES/phase1f/datasets" --out "$SR/gpgomea-smoke.json" >> "$GPG_LOG" 2>&1; then
            err="$err $r smoke run failed;"; continue
        fi
        if .venv/bin/python -c "import json,sys; sys.exit(0 if json.load(open('$SR/gpgomea-smoke.json'))['matches_local'] else 1)"; then
            gpg_json 1 "$r" ""
            record gpgomea OK "built with the $r toolchain; tiny-problem output matches the local build"
            return 0
        fi
        note "GP-GOMEA: the $r build works but its output differs from the local build"
        fallback=${fallback:-$r}
    done
    if [ -n "$fallback" ]; then
        if [ "$last" != "$fallback" ]; then
            build_with "$fallback" && .venv/bin/python tools/server/gpgomea_smoke.py "$GPG_B1/gpgomea" \
                "$GPG_B2/gpgomea-seed" "$RES/phase1f/datasets" --out "$SR/gpgomea-smoke.json" >> "$GPG_LOG" 2>&1 \
                || { gpg_json 0 "" "$err rebuild with $fallback failed"; record gpgomea FAILED "rebuild with $fallback failed"; return 1; }
        fi
        gpg_json 1 "$fallback" ""
        record gpgomea OK "built with the $fallback toolchain; WARNING tiny-problem output differs from the local build"
        return 0
    fi
    gpg_json 0 "" "$err"
    record gpgomea FAILED "$err (phases 1ai, 1aj will be skipped; see $GPG_LOG)"
    return 1
}

# ---- 6b. GP-GOMEA with the exact evaluation limit (server round 20; non-fatal)
GPG_EL_DIFF=docs/gomea/phase1bn-results/gpgomea-evallimit.diff
GPG_EL_DIFF_SHA=e0f47bb92003d2572bbdf049ffd332b89efb9a5f0e593e5163526492e5d8d3bb
GPG_EL_SRC=$RES/src/GP-GOMEA-evallimit
GPG_B3=$RES/gpgomea-evallimit-build
GPG_EL_JSON=$SR/gpgomea-evallimit-build.json
GPG_EL_SMOKE=$SR/gpgomea-evallimit-smoke.json
el_json() {  # ok route error
    .venv/bin/python - "$1" "$2" "$3" "$GPG_EL_JSON" "$GPG_B3/gpgomea" "$GPG_EL_SMOKE" "$GPG_EL_SRC" "$REPO/$GPG_EL_DIFF" <<'EOF'
import hashlib, json, os, subprocess, sys
ok, route, err, out, b, smoke, src, diff = sys.argv[1:]
def sha(p):
    try: return hashlib.sha256(open(p, "rb").read()).hexdigest()
    except OSError: return None
dsha = sha(diff)  # RV16 F3: the measured SHA-256 of the patch file that was applied
s = json.load(open(smoke)) if os.path.exists(smoke) else None
head = subprocess.run(["git", "-C", src, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
rec = {"ok": ok == "1", "route": route or None, "error": err or None, "gp_gomea_commit": head or None,
       "diff_sha256": dsha, "binary": b, "binary_sha256": sha(b),
       "exact": s.get("exact") if s else None,
       "smoke_matches_local": s.get("matches_local") if s else None,
       "smoke": ({k: s.get(k) for k in ("ok", "rc", "search_evals", "stdout_evals", "exact", "sha256",
                                         "matches_local", "local_binary_sha256")} if s else None)}
json.dump(rec, open(out + ".tmp", "w"), indent=1); os.replace(out + ".tmp", out)
EOF
}
el_smoke() {
    .venv/bin/python tools/server/gpgomea_evallimit_smoke.py "$GPG_B3/gpgomea" "$RES/phase1f/datasets" \
        --out "$GPG_EL_SMOKE" >> "$GPG_LOG" 2>&1
}
# RV16 F3: the fast path of 6b and 6c. The record must say ok, its measured patch hashes must
# equal the expected constants, the patch files must still have them, and the binary on disk
# must have the SHA-256 that the record measured after the build.
# gpg_fast_ok JSON BINARY EXTRA_KEY KEY=FILE=SHA...   (EXTRA_KEY: a record key that must be true, or "")
gpg_fast_ok() {
    .venv/bin/python - "$@" <<'EOF3'
import hashlib, json, sys
rec, binary, extra, *checks = sys.argv[1:]
def sha(p):
    try: return hashlib.sha256(open(p, "rb").read()).hexdigest()
    except OSError: return None
try: d = json.load(open(rec))
except (OSError, ValueError): sys.exit(1)
ok = d.get("ok") is True and (not extra or d.get(extra) is True)
ok = ok and d.get("binary_sha256") is not None and d.get("binary_sha256") == sha(binary)
for c in checks:
    key, path, want = c.split("=", 2)
    ok = ok and d.get(key) == want and sha(path) == want
sys.exit(0 if ok else 1)
EOF3
}
# RV16 F3: a rebuild first moves the old binary away, so a failed rebuild leaves no stale binary
gpg_retire() {  # BINARY
    if [ -e "$1" ]; then mv -f "$1" "$1.stale" && echo "moved the old binary to $1.stale" >> "$GPG_LOG"; fi
}
el_matches() {
    .venv/bin/python -c "import json; print(json.load(open('$GPG_EL_SMOKE')).get('matches_local'))" 2>/dev/null
}
step_gpgomea_evallimit() {
    if [ -z "${REBUILD_GPGOMEA:-}" ] && [ -f "$GPG_EL_JSON" ] && [ -x "$GPG_B3/gpgomea" ] \
       && gpg_fast_ok "$GPG_EL_JSON" "$GPG_B3/gpgomea" exact "diff_sha256=$REPO/$GPG_EL_DIFF=$GPG_EL_DIFF_SHA" 2>/dev/null \
       && el_smoke; then
        record gpgomea-el OK "already built; the search stops at its limit; output matches local: $(el_matches)"
        return 0
    fi
    rm -f "$GPG_EL_SMOKE"
    echo "=== $(date -u +%FT%TZ) step 6b (exact evaluation limit)" >> "$GPG_LOG"
    gpg_retire "$GPG_B3/gpgomea"
    local route
    route=$(.venv/bin/python -c "import json; d=json.load(open('$GPG_JSON')); print(d['route'] if d.get('ok') and d.get('route') else '')" 2>/dev/null)
    if [ -z "$route" ] || [ ! -d "$GPG_SRC/.git" ]; then
        el_json 0 "" "the stock GP-GOMEA build of step 6 is not OK"
        record gpgomea-el FAILED "needs step 6 (round 20 will be skipped)"; return 1
    fi
    if ! echo "$GPG_EL_DIFF_SHA  $GPG_EL_DIFF" | sha256sum -c --status -; then
        el_json 0 "$route" "$GPG_EL_DIFF has another SHA-256"
        record gpgomea-el FAILED "wrong patch file (round 20 will be skipped)"; return 1
    fi
    # (set -e does not act in a subshell that "if" tests, so each command has its own exit)
    if ! (
        rm -rf "$GPG_EL_SRC" || exit 1
        git clone -q "$GPG_SRC" "$GPG_EL_SRC" || exit 1
        git -C "$GPG_EL_SRC" checkout -q "$GPG_COMMIT" || exit 1
        git -C "$GPG_EL_SRC" apply "$REPO/$GPG_EL_DIFF" || exit 1
        mkdir -p "$GPG_B3" || exit 1
        [ -d "$GPG_B3/armadillo-code-14.0.2" ] || cp -r "$GPG_B1/armadillo-code-14.0.2" "$GPG_B3/" || exit 1
        if [ "$route" = conda ]; then
            CENV=$TC/gpgomea-env
            export PATH="$CENV/bin:$PATH"
            if [ -x "$CENV/bin/x86_64-conda-linux-gnu-g++" ]; then export GPGOMEA_CXX=$CENV/bin/x86_64-conda-linux-gnu-g++
            else export GPGOMEA_CXX=$CENV/bin/g++; fi
            export GPGOMEA_CXXFLAGS="-I$CENV/include"
            export GPGOMEA_LDFLAGS="-L$CENV/lib -Wl,-rpath,$CENV/lib -Wl,-rpath-link,$CENV/lib"
        fi
        echo "route $route: $("${GPGOMEA_CXX:-g++}" --version | head -1)"
        bash tools/gomea/build_gpgomea.sh "$GPG_EL_SRC" "$GPG_B3" || exit 1
    ) >> "$GPG_LOG" 2>&1; then
        el_json 0 "$route" "the build with the $route toolchain failed"
        record gpgomea-el FAILED "build failed (round 20 will be skipped; see $GPG_LOG)"; return 1
    fi
    if ! el_smoke; then
        el_json 0 "$route" "the smoke run failed or did not stop exactly at its limit"
        record gpgomea-el FAILED "smoke run failed or not exact (round 20 will be skipped; see $GPG_EL_SMOKE)"
        return 1
    fi
    el_json 1 "$route" ""
    record gpgomea-el OK "built with the $route toolchain; the search stops at its limit; output matches local: $(el_matches)"
    return 0
}

# ---- 6c. the diagnostic build D1 of the RDO path (server round 20; non-fatal)
GPG_RD_DIFF=docs/gomea/round20/gpgomea-rdodiag.diff
GPG_RD_DIFF_SHA=1afae6a0b5b06e6066c90dfcbea684257260c556114acc4699252de0c4bd3c23
GPG_RD_SRC=$RES/src/GP-GOMEA-rdodiag
GPG_B4=$RES/gpgomea-rdodiag-build
GPG_RD_JSON=$SR/gpgomea-rdodiag-build.json
rd_json() {  # ok route error
    .venv/bin/python - "$1" "$2" "$3" "$GPG_RD_JSON" "$GPG_B4/gpgomea" "$GPG_RD_SRC" "$REPO/$GPG_EL_DIFF" "$REPO/$GPG_RD_DIFF" <<'EOF2'
import hashlib, json, os, subprocess, sys
ok, route, err, out, b, src, el_diff, rd_diff = sys.argv[1:]
def sha(p):
    try: return hashlib.sha256(open(p, "rb").read()).hexdigest()
    except OSError: return None
el_sha, rd_sha = sha(el_diff), sha(rd_diff)  # RV16 F3: measured, not the expected constants
head = subprocess.run(["git", "-C", src, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
rec = {"ok": ok == "1", "route": route or None, "error": err or None, "gp_gomea_commit": head or None,
       "evallimit_diff_sha256": el_sha, "rdodiag_diff_sha256": rd_sha, "binary": b,
       "binary_sha256": sha(b)}
json.dump(rec, open(out + ".tmp", "w"), indent=1); os.replace(out + ".tmp", out)
EOF2
}
step_gpgomea_rdodiag() {
    if [ -z "${REBUILD_GPGOMEA:-}" ] && [ -f "$GPG_RD_JSON" ] && [ -x "$GPG_B4/gpgomea" ] \
       && gpg_fast_ok "$GPG_RD_JSON" "$GPG_B4/gpgomea" "" \
              "evallimit_diff_sha256=$REPO/$GPG_EL_DIFF=$GPG_EL_DIFF_SHA" \
              "rdodiag_diff_sha256=$REPO/$GPG_RD_DIFF=$GPG_RD_DIFF_SHA" 2>/dev/null; then
        record gpgomea-rd OK "already built"
        return 0
    fi
    echo "=== $(date -u +%FT%TZ) step 6c (diagnostic build D1)" >> "$GPG_LOG"
    gpg_retire "$GPG_B4/gpgomea"
    local route
    route=$(.venv/bin/python -c "import json; d=json.load(open('$GPG_JSON')); print(d['route'] if d.get('ok') and d.get('route') else '')" 2>/dev/null)
    if [ -z "$route" ] || [ ! -d "$GPG_SRC/.git" ]; then
        rd_json 0 "" "the stock GP-GOMEA build of step 6 is not OK"
        record gpgomea-rd FAILED "needs step 6 (the D1 probe runs will fail)"; return 1
    fi
    if ! echo "$GPG_EL_DIFF_SHA  $GPG_EL_DIFF" | sha256sum -c --status - \
       || ! echo "$GPG_RD_DIFF_SHA  $GPG_RD_DIFF" | sha256sum -c --status -; then
        rd_json 0 "$route" "a patch file has another SHA-256"
        record gpgomea-rd FAILED "wrong patch file (the D1 probe runs will fail)"; return 1
    fi
    if ! (
        rm -rf "$GPG_RD_SRC" || exit 1
        git clone -q "$GPG_SRC" "$GPG_RD_SRC" || exit 1
        git -C "$GPG_RD_SRC" checkout -q "$GPG_COMMIT" || exit 1
        git -C "$GPG_RD_SRC" apply "$REPO/$GPG_EL_DIFF" || exit 1
        git -C "$GPG_RD_SRC" apply "$REPO/$GPG_RD_DIFF" || exit 1
        mkdir -p "$GPG_B4" || exit 1
        [ -d "$GPG_B4/armadillo-code-14.0.2" ] || cp -r "$GPG_B1/armadillo-code-14.0.2" "$GPG_B4/" || exit 1
        if [ "$route" = conda ]; then
            CENV=$TC/gpgomea-env
            export PATH="$CENV/bin:$PATH"
            if [ -x "$CENV/bin/x86_64-conda-linux-gnu-g++" ]; then export GPGOMEA_CXX=$CENV/bin/x86_64-conda-linux-gnu-g++
            else export GPGOMEA_CXX=$CENV/bin/g++; fi
            export GPGOMEA_CXXFLAGS="-I$CENV/include"
            export GPGOMEA_LDFLAGS="-L$CENV/lib -Wl,-rpath,$CENV/lib -Wl,-rpath-link,$CENV/lib"
        fi
        echo "route $route: $("${GPGOMEA_CXX:-g++}" --version | head -1)"
        bash tools/gomea/build_gpgomea.sh "$GPG_RD_SRC" "$GPG_B4" || exit 1
    ) >> "$GPG_LOG" 2>&1; then
        rd_json 0 "$route" "the build with the $route toolchain failed"
        record gpgomea-rd FAILED "build failed (the D1 probe runs will fail; see $GPG_LOG)"; return 1
    fi
    rd_json 1 "$route" ""
    record gpgomea-rd OK "built with the $route toolchain (the probe compares its output with step 6b)"
    return 0
}

# ---- 7. environment
step_env() {
    if UV_BIN=$UV .venv/bin/python tools/server/envinfo.py "$SR/environment.json"; then
        record env OK "$SR/environment.json"
    else record env FAILED "envinfo.py"; return 1; fi
}

step_disk
step_uv && step_python && step_venv
if [ -x .venv/bin/python ]; then
    step_datasets
    step_gpgomea
    step_gpgomea_evallimit
    step_gpgomea_rdodiag
    step_env
fi

echo
echo "=== setup summary ($(date -u +%FT%TZ))"
FAIL=0
for i in "${!STEPS[@]}"; do
    printf '  %-9s %-7s %s\n' "${STEPS[$i]}" "${STATUS[$i]}" "${NOTES[$i]}"
    case "${STEPS[$i]}:${STATUS[$i]}" in disk:*|gpgomea:*|gpgomea-el:*|gpgomea-rd:*|*:OK) ;; *) FAIL=1 ;; esac
done
for s in uv python venv datasets env; do
    printf '%s\n' "${STEPS[@]}" | grep -qx "$s" || { printf '  %-9s %-7s %s\n' "$s" "NOT RUN" "(an earlier step failed)"; FAIL=1; }
done
if [ $FAIL = 0 ]; then echo "SETUP OK: start the round with: bash tools/server/start.sh"
else echo "SETUP FAILED: see the steps above and $SR/setup.log"; fi
exit $FAIL
