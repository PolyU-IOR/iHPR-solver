# Build and test iHPR v0.09

Use Linux x86-64, GNU Make, GCC/G++ with C++17 and OpenMP, zlib development
headers, Python 3.10 or newer and a CUDA toolkit. For the full solver,
install matching cuDSS and make its shared library and CUDA's NVRTC,
builtins and driver libraries available. The development builds used
CUDA 13.3, cuDSS 0.7.1 and H100 PCIe (`SM=90`). See the [toolchain notes](solver/docs/BUILD.md)
for driver compatibility settings.

## Full build

Start in the repository root with a clean checkout. Set `CUDSS_ROOT` to
a prefix containing `include/cudss.h` and `lib/libcudss.so`. Change the
paths and GPU architecture below for your installation.

```sh
cd solver
sha256sum --quiet -c SOURCE.sha256
export CUDA_ROOT=/usr/local/cuda-13.3
export CUDSS_ROOT=/path/to/cudss
export LD_LIBRARY_PATH="$CUDSS_ROOT/lib:$CUDA_ROOT/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OMP_NUM_THREADS=8 OMP_DYNAMIC=FALSE
make -j6 SM=90 tests
cconv/gpu/ihpr --version
```

Keep the same environment for subsequent Make invocations. Rebuild from a
clean tree if the toolkit, cuDSS, architecture, ABI or compiler flags change.
Preserve the FP64, rounding and replay flags. The LP engine and its adapter
share `_GLIBCXX_USE_CXX11_ABI=0`. Recompile C clients against the current
[report structure](solver/include/ihpr/solver.h).

| Target in `solver/` | Purpose |
|---|---|
| `all` | Build `ihpr`, the engines, the MPS replay and CBF checkers. |
| `tests` | Build `all`, the API, map and rounding tests, the LP tests and `check_lp`. |
| `test-layout` | Check include boundaries, compatibility commands, execution paths and log formatting on the CPU. |
| `test-host` | Run format, policy, free-row and extended-price checks with a host compiler. |
| `test-lp-host` | Run linked LP host tests with CUDA devices hidden. Requires the toolkit. |
| `test-lp-device` | Exercise LP device paths including terminal cleanup and paired-flow ordering. |
| `check` | Run host, device, routing, point, certificate and smoke tests on one GPU. |

For a reduced general MPS build, run `make -j6 SM=90 CUDSS_ROOT= all`.
The resulting launcher is `cconv/qp/ihpr`. The LP engine, direct cuDSS paths
and CBF interface require the full build. The legacy [solve.sh](solver/solve.sh)
wrapper uses the general MPS engine under `cconv/gpu`.

## Source compatibility

The [C++ interface](solver/docs/API.md) accepts all four model families.
For legacy include paths and commands, run `make -C solver compat` in a
fresh copy before compiling a client. It needs no CUDA installation.
The [compatibility guide](solver/docs/COMPATIBILITY.md) also explains how
to keep build products outside the source tree with `IHPR_BUILD_ROOT`.

## Offline checks

From the repository root, run the CPU tests with GCC/G++, Make, OpenMP, zlib and Python 3.10 or later. The two benchmark verifiers use only the Python standard library and the included measurements.

```sh
make -C solver test-layout test-host
python3 -I -B results/v0.09/verify.py
python3 -I -B results/socp/verify.py
```

The scripts check the stored [QP, QCQP and LP](results/v0.09/README.md) and [SOCP](results/socp/README.md) results. Replaying a particular solution requires its original model and point. See the [small examples](examples/README.md) for a complete solve and replay.

## One-device checks

From `solver/`, use one allocated GPU and the build environment above.
The scheduler or your shell must expose exactly one device through
`CUDA_VISIBLE_DEVICES`. A device test returning 77 indicates a skipped check.

```sh
cconv/gpu/ihpr --device
make SM=90 check
```

Run the [examples](README.md#build-and-run-ihpr) on fresh output paths.
Inspect the [receipt and independent replay](solver/README.md#check-the-result)
for each return. Keep the native solve clock, process wall time and external
checks separate when measuring performance.
