# Clean source and legacy clients

The clean v0.09 archive has 14 entries in `solver/`. Numerical implementations live in [src/lp](../src/lp/), [src/qp](../src/qp/) and [src/conic](../src/conic/). The [public headers](../include/ihpr/) and the [stage guide](OWNERSHIP.md) identify their owners.

Use the clean source for new work. Follow the [build guide](../../BUILD.md) from a fresh extraction. For a caller that opens legacy source paths, including **before the first build**, extract the matching compatibility archive instead. It includes the same canonical files and the generated headers, documents, commands and example paths. No build step is needed to obtain those aliases.

## Keep the source tree clean

From `solver/`, with CUDA and cuDSS configured as in the build guide, choose a writable build root outside the sources. Use a path without whitespace for GNU Make.

```sh
export IHPR_BUILD_ROOT=../../ihpr-build
make -j6
"$IHPR_BUILD_ROOT/cconv/gpu/ihpr" --help
make -j6 CUDSS_ROOT=
"$IHPR_BUILD_ROOT/cconv/qp/ihpr" --help
```

This relocates both commands, libraries, objects and example copies together. Leave `GOUT` unset for this workflow. With neither variable set, the traditional build still creates `cconv/` and, for the full build, `hpr_lp/build/` for outputs. It never writes documentation or source aliases. The legacy `solve.sh` expects the traditional in-place full output.

## Public headers

The clean include directory contains only `ihpr/`. Copy it alone for clients.
Use `-Iinclude` and the [family interfaces](OWNERSHIP.md). Old
`<HPRLP.h>`, `<ihpr/HPRLP.h>`, `<ihpr/lp.hpp>`, `<shared/types.h>`,
`<ihpr_version.h>` and `<ihpr_certificate.h>` remain in the compatibility
tree. Their historical transitive implementation headers require the same
CUDA includes as before. The compatibility generator also restores the
former LP struct, reader, batch and version paths, the old test entry
points and the original loose example filenames.

## Existing source paths

To create the same aliases in an unbuilt clean copy, start in `solver/` on Linux and run

```sh
make compat
sh ihpr.sh --help
python3 -B lp_smoke.py --help
```

The [generator](../mk/compat.sh) also works as `sh mk/compat.sh` without Make, a compiler or CUDA. It refuses to overwrite a differing file. Preserve local edits and extract a fresh copy if a path conflicts. For a read-only source tree, use the pre-generated distribution and a separate build root.

| Existing caller | Canonical location |
|---|---|
| `cconv/device/{api.h,input.h,lp.hpp,maps.h,solver.h}` | [include/ihpr](../include/ihpr/) |
| `cconv/verify/check.h` | [verify/check.h](../include/ihpr/verify/check.h) |
| `hpr_lp/include/` with the six LP public headers | [include/ihpr](../include/ihpr/) |
| `ihpr.sh` | [Options](../app/options.sh), [mode selection](../src/driver/modes.sh) and [execution](../app/exec.sh) |
| `lp_smoke.py` and `import lp_smoke` | [tests/regression/lp_smoke.py](../tests/regression/lp_smoke.py), also available as `python3 -B -m tests.regression.lp_smoke` |
| Four old documentation paths | [Build](BUILD.md), [LP](LP.md), [extended prices](EXTENDED.md) and [methods](METHODS.md) |

Use `cconv/gpu/ihpr` for the installed full command and `cconv/qp/ihpr` for the reduced command. The source launcher and the installed commands keep their own executable-relative paths. The original [solve.sh](../solve.sh) continues to select general MPS with the existing watchdog and output guard. The default library locations and the compatibility copy at `hpr_lp/build/ihpr/lib/libhprlp.a` remain build outputs. The example inputs in [tests/fixtures/mps](../tests/fixtures/mps/) also appear at `cconv/device/fixtures/` when the launcher is built.

Check canonical sources with `sha256sum -c SOURCE.sha256`. This manifest excludes generated products. Run `make test-layout` for host checks and `make test-clients` with the CUDA headers available. Use the same toolkit, ABI and link settings for subsequent builds.
