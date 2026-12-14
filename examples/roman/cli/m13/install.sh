#!/usr/bin/env bash
# Installs everything the M13 example needs, from this checkout of CrowdPhot.jl, and downloads its images:
#   - Julia (with Juliaup) and the command line, `crowdphot`;
#   - the example's Python packages: on the Roman Research Nexus in a `crowdphot` environment (`kernel-create`),
#     elsewhere in a virtual environment in this folder (.venv);
#   - the 18 images, into data/ (download.py).
# The two lanes (Julia; Python then the images) run at once; their output is shown and kept in install.log beside
# this script. Ctrl-C stops them. Each step is skipped if it is already done, so running the script again resumes.
#
#   bash install.sh
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"   # the example's folder
REPO="$(cd "$HERE/../../../.." && pwd)"                # the CrowdPhot.jl checkout
LOG="$HERE/install.log"
# roman_datamodels: the converters for the L2 files' tags (with asdf-astropy and gwcs), or their times stay strings;
# lz4: CrowdPhot's own asdf outputs are lz4-compressed
PKGS=("astroquery>=0.4.11" asdf astropy lz4 matplotlib numpy pandas pyarrow reproject roman_datamodels scipy)
IMPORTS="import astroquery, asdf, astropy, lz4, matplotlib, numpy, pandas, pyarrow, reproject, roman_datamodels, scipy"

exec > >(tee "$LOG") 2>&1   # everything shown here is also kept in install.log
# Ctrl-C stops everything: bash starts the lanes (`&`) with Ctrl-C ignored, so it ends them itself
trap 'kill 0' INT

# the command line's folder and Juliaup's, for this script and every new terminal: a login shell (a new terminal on the
# Nexus) reads the first of ~/.bash_profile, ~/.bash_login, and ~/.profile that exists, so the line goes there (making
# ~/.bash_profile only if none does, which would hide the others), and in ~/.bashrc for other interactive shells
export PATH="$HOME/.juliaup/bin:$HOME/.julia/bin:$PATH"
profile="$HOME/.bash_profile"
for f in "$HOME/.bash_profile" "$HOME/.bash_login" "$HOME/.profile"; do [ -e "$f" ] && { profile="$f"; break; }; done
for f in "$profile" "$HOME/.bashrc"; do
    grep -qs '\.julia/bin' "$f" || echo 'export PATH="$HOME/.juliaup/bin:$HOME/.julia/bin:$PATH"' >> "$f"
done

julia_lane() {
    if ! command -v julia > /dev/null; then
        echo "installing Julia with Juliaup"
        curl -fsSL https://install.julialang.org | sh -s -- --yes || return 1
    fi
    julia -e 'VERSION >= v"1.12" || (println(stderr, "the command line needs Julia 1.12 or later; this is $VERSION: run `juliaup add release` and `juliaup default release`"); exit(1))' || return 1
    if ! crowdphot --version > /dev/null 2>&1; then
        echo "installing the command line from $REPO (most of the time is precompilation)"
        (cd "$REPO" && julia -e 'using Pkg; Pkg.Apps.develop(path="CrowdPhotCLI")') || return 1
    fi
    crowdphot --version
}

python_lane() {
    if command -v kernel-create > /dev/null; then   # the Roman Research Nexus
        if ! kernel-list 2>/dev/null | grep -qw crowdphot; then
            echo "creating the crowdphot environment (it can take up to 20 minutes)"
            kernel-create crowdphot 3.13 "CrowdPhot" || return 1
        fi
        source kernel-activate crowdphot || return 1
        command -v pip > /dev/null || conda install --yes pip || return 1
    else
        python3 -c 'import sys; sys.exit(sys.version_info < (3, 11))' ||
            { echo "the example's scripts need Python 3.11 or later; python3 is $(python3 --version 2>&1)"; return 1; }
        [ -d "$HERE/.venv" ] || python3 -m venv "$HERE/.venv" || return 1
        source "$HERE/.venv/bin/activate" || return 1
    fi
    python -c "$IMPORTS" 2> /dev/null || pip install "${PKGS[@]}" || return 1
    python -c "$IMPORTS" || return 1
    (cd "$HERE" && python download.py) || return 1
}

# runs a lane with its name before each line of its output, and keeps its exit status in $STATUS/<name>
STATUS="$(mktemp -d)"; trap 'rm -rf "$STATUS"' EXIT
lane() { { "$2" 2>&1; echo $? > "$STATUS/$1"; } | while IFS= read -r line; do printf '[%s] %s\n' "$1" "$line"; done; }

echo "== $(date -u) installing the M13 example's software, from $REPO at $(git -C "$REPO" rev-parse --short HEAD)"
# the lanes by PID: a bare `wait` (bash 5.1 and later) also waits for the log's tee, which runs until the script ends
lane julia julia_lane & pj=$!; lane python python_lane & pp=$!; wait "$pj" "$pp"

ok=yes
for l in julia python; do
    s="$(cat "$STATUS/$l" 2>/dev/null || echo 1)"
    [ "$s" = 0 ] || { ok=no; echo "== the $l steps failed (exit $s): see the [$l] lines above, then run install.sh again"; }
done
if [ "$ok" = yes ]; then
    (cd "$HERE" && crowdphot check config.toml > /dev/null) || { ok=no; echo "== crowdphot check config.toml failed"; }
fi
if [ "$ok" = yes ]; then
    echo "== $(date -u) ready. In a new terminal, from $HERE:"
    command -v kernel-create > /dev/null && echo "     source kernel-activate crowdphot" || echo "     source .venv/bin/activate"
    echo "     crowdphot query config.toml"
else
    exit 1
fi
