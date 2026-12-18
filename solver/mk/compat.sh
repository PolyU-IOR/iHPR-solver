#!/bin/sh
# Run from solver/. Recreate old source paths without a compiler or CUDA.
# An optional output directory lets packaging and tests use an empty tree.
set -eu
out=${1:-.}
if [ ! -d "$out" ] || [ -L "$out" ]; then
    echo "Expected an existing, non-linked output directory: $out" >&2
    exit 1
fi
tmp=
trap 'if [ -n "$tmp" ]; then rm -f -- "$tmp"; fi' EXIT
trap 'exit 1' HUP INT TERM

# Create missing files atomically. Never replace a local edit or follow a link.
publish() {
    dest=$out/$1
    dir=$out
    path=$1
    while [ "${path#*/}" != "$path" ]; do
        dir=$dir/${path%%/*}
        path=${path#*/}
        if [ -L "$dir" ]; then echo "Refusing linked directory $dir" >&2; exit 1; fi
        mkdir -p -- "$dir"
    done
    tmp=$(mktemp "$dir/.ihpr-compat.XXXXXXXX")
    cat > "$tmp"
    chmod "$2" "$tmp"
    if ! ln -T -- "$tmp" "$dest" 2>/dev/null; then
        if [ -L "$dest" ] || [ ! -f "$dest" ] || ! cmp -s "$tmp" "$dest"; then
            echo "Cannot create $dest. Preserve local changes and use a fresh source tree." >&2
            exit 1
        fi
    fi
    rm -f -- "$tmp"
    tmp=
}

# Old aggregate headers may expose private CUDA dependencies. Only the
# compatibility tree restores that behavior. New public headers stand alone.
header() {
    prefix=
    path=$1
    while [ "${path#*/}" != "$path" ]; do
        prefix=../$prefix
        path=${path#*/}
    done
    destination=$1
    shift
    {
        echo '#pragma once'
        for target in "$@"; do
            printf '#include "%s%s"\n' "$prefix" "$target"
        done
    } | publish "$destination" 644
}

header include/ihpr/HPRLP.h src/lp/state/solver.hpp
header include/ihpr/lp.hpp src/api/lp/file.hpp
header include/ihpr/api/structs.h src/lp/state/model.cuh
header include/ihpr/api/version.h include/ihpr/lp_version.h
header include/ihpr/io/bqp/bqp.h include/ihpr/bqp.h
header include/ihpr/io/mps_reader.h src/lp/state/model.cuh include/ihpr/mps.h
header include/ihpr/batch/batched_solver.h src/lp/state/model.cuh include/ihpr/lp.h
header include/ihpr/ihpr_certificate.h include/ihpr/certificate.h
header include/ihpr/ihpr_version.h include/ihpr/version.h
header include/ihpr/shared/types.h include/ihpr/types.h
for h in HPRLP.h ihpr_certificate.h ihpr_version.h shared/types.h; do
    header "include/$h" "include/ihpr/$h"
done

forward() { header "$1" "include/ihpr/$2"; }
for h in api.h input.h lp.hpp maps.h solver.h; do
    forward "cconv/device/$h" "$h"
done
forward cconv/verify/check.h verify/check.h
for h in HPRLP.h api/structs.h api/version.h batch/batched_solver.h io/mps_reader.h io/bqp/bqp.h; do
    forward "hpr_lp/include/$h" "$h"
done

# Old commands, generators and pre-build examples.
for fixture in tests/fixtures/mps/*.mps tests/fixtures/cbf/*.cbf; do
    publish "tests/${fixture##*/}" 644 < "$fixture"
done
for name in check_timing lp_smoke; do
    publish "tests/$name.py" 644 < "tests/regression/$name.py"
done
for name in console_cadence console_test; do
    printf '#include "regression/%s.cpp"\n' "$name" | publish "tests/$name.cpp" 644
done
for name in console_cadence interval proof_smoke smoke structural structured_smoke; do
    publish "tests/$name.py" 644 <<EOF
from pathlib import Path
import runpy
import sys
folder = Path(__file__).resolve().parent / "regression"
sys.path.insert(0, str(folder))
globals().update(runpy.run_path(str(folder / "$name.py"), run_name=__name__))
EOF
done

redirect() {
    printf '# %s\n\nSee the [current guide](%s).\n' "$3" "$2" | publish "$1" 644
}
redirect docs/HPR_LP.md LP.md 'LP interface'
redirect docs/lp/README.md ../LP.md 'LP interface'
redirect docs/lp/docs/README.md ../../LP.md 'LP interface'
redirect docs/lp/docs/bqp-format.md ../bqp-format.md 'BQP'
redirect docs/lp/include/README.md ../../LP.md 'LP headers'
redirect docs/lp/src/README.md ../../OWNERSHIP.md 'LP sources'

for name in BUILD EXTENDED HPR_LP METHODS; do
    title=$(printf '%s' "$name" | tr _ ' ')
    publish "$name.md" 644 <<EOF
# $title

See the [current guide](docs/$name.md).
EOF
done

publish ihpr.sh 755 <<'EOF'
#!/bin/sh
# Source-tree compatibility. Make joins these same parts for installation.
set -eu
case $0 in */*) parts=${0%/*} ;; *) parts=. ;; esac
. "$parts/app/options.sh"
. "$parts/src/driver/modes.sh"
. "$parts/app/exec.sh"
EOF

publish lp_smoke.py 644 <<'EOF'
#!/usr/bin/env python3
"""Legacy command and import. Keep one module for test runner overrides."""
import sys
from tests import lp_smoke

if __name__ == "__main__":
    lp_smoke.main()
else:
    sys.modules[__name__] = lp_smoke
EOF
