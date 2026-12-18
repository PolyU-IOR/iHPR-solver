# Unified iHPR v0.09

[C++ file interface](docs/API.md) · [Four-family example](app/example.cpp)

[LP](include/ihpr/lp.h) · [QP and QCQP](include/ihpr/qp.h) · [Conic](include/ihpr/conic.h) · [Shared stages](docs/OWNERSHIP.md) · [Legacy callers](docs/COMPATIBILITY.md)

[Source layout and pre-build compatibility](docs/COMPATIBILITY.md) · [Stage guide and ownership](docs/OWNERSHIP.md) · [Build guide](../BUILD.md) · [Measurements](benchmarks/README.md)

iHPR uses FP64 output by default. [Verified extended LP bound prices](docs/EXTENDED.md) are opt-in. LP, QP, QCQP and SOCP use the same lifted stopping rule in original coordinates.

One command solves continuous LP, convex QP, convex QCQP with diagonal quadratic rows, and SOCP on a single NVIDIA GPU. Model structure and observed convergence determine the route. The solver never consults a benchmark list.

For MPS, the first `N` row defines the objective. Subsequent `N` rows are free rows. Their names are checked, and they take no slots in the multiplier vector. Ranges and quadratic constraints cannot target those free rows.

## Build and run

Use 64-bit Linux, a C++17 compiler with OpenMP, GNU Make, zlib, a CUDA toolkit and matching cuDSS. Development builds used H100 PCIe, CUDA 13.3 and cuDSS 0.7.1. Point `CUDSS_ROOT` to the directory containing `include/cudss.h` and `lib/libcudss.so`. Start in `solver/` and select one allocated GPU for the checks. The [build guide](../BUILD.md) lists the host-only and one-device tests.

```sh
sha256sum --quiet -c SOURCE.sha256
export CUDA_ROOT=/usr/local/cuda-13.3 CUDSS_ROOT=/path/to/cudss
export LD_LIBRARY_PATH="$CUDSS_ROOT/lib:$CUDA_ROOT/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OMP_NUM_THREADS=8 OMP_DYNAMIC=FALSE
make -j6 SM=90 tests
bin=cconv/gpu
"$bin/ihpr" --version
"$bin/ihpr" tests/fixtures/mps/ball.mps ball.point
"$bin/replay" tests/fixtures/mps/ball.mps ball.point 1e-6
"$bin/ihpr" tests/fixtures/cbf/variable.cbf variable.point
"$bin/check_cone" tests/fixtures/cbf/variable.cbf variable.point 1e-6
"$bin/ihpr" gpu-lp tests/fixtures/mps/lp.mps.txt 1e-6 1000 2147483647 lp.point
"$bin/check_lp" tests/fixtures/mps/lp.mps.txt lp.point
"$bin/replay" tests/fixtures/mps/lp.mps.txt lp.point 1e-6
make check SM=90
```

`make check` needs Python 3. Use a fresh output path for each point. A toolkit without cuDSS builds a reduced general MPS target under `cconv/qp`. Use a fresh build directory after changing the CUDA toolkit or dependencies. The [build notes](docs/BUILD.md) give the tested compatibility settings.

## Console

The default level 2 shows progress and the final result. Level 1 shows the result alone. Both report **solve time** as the only time metric. Level 3 adds diagnostics and all four clocks, with wall time for reference. Level 0 suppresses the console. Missing observations use an em dash.

```sh
bin=cconv/gpu
"$bin/ihpr" --log-level 2 --log-width 110 tests/fixtures/mps/nullspace.mps >qp.receipt
"$bin/ihpr" --log-level 1 gpu-lp-extended input.mps 1e-6 1000 2147483647 new.xp >lp.receipt
```

Place log options before the mode or filename. Display text goes to stderr. Redirect stdout to keep the machine records, or set `IHPR_SHOW_RECEIPTS=1` to see them on the terminal.

| Method | Default level 2 and 3 cadence |
| --- | --- |
| HPR | Every 100 through 1,000, every 1,000 through 10,000, then every 10,000 through 100,000. Increase the stride tenfold each decade. |
| Newton and interior point (IPM) | Every step through 20, every 5 through 100, every 10 through 1,000, then every 100. |

Each phase includes its first and last observed iteration. Method counters continue across restarts. The solve clock spans all phases and never triggers a line. A batched kernel can skip a milestone. In that case the next host observation shows its actual iteration. Use `--log-interval N` for a fixed stride or zero for phase endpoints only.

Progress includes the relative and absolute primal and dual residuals, both objectives, the relative gap and shared solve time. The absolute columns are the unscaled infinity norms of the projection and stationarity errors. Displayed objectives include the common constant, which is excluded from the relative gap. Narrow terminals wrap the same fields. A dash means no original-model observation exists at this step. In particular the LP working problem can differ from the input, so the recovered errors appear in the Check row. Inner iteration, factor, trial and regularization details belong to level 3. A progress row never requests a new residual evaluation or device synchronization. The general MPS driver can return the existing grade in the same decision copy at levels 2 and 3.

Run `python3 tests/regression/console_cadence.py` for host checks of restarts, skipped checks, output levels, time gaps and terminal widths.

For an extended point the final status, objectives and lifted errors refer to the full `IHPRXP01` output. The console identifies the FP64 base separately. `VERIFIED` requires a valid complete point and the three lifted errors within tolerance. The receipt exposes `extended_verified` separately from `checked`, which is reserved for an external check. Preserve all price terms and the receipt. An unsuccessful candidate remains ineligible.

## Select a solver

The syntax is `ihpr file [point]` or `ihpr mode file tolerance seconds max_iterations [point]`. File defaults are 1e-6, 1,000 seconds and 2,147,483,647 iterations. iHPR uses the same 1,000-second limit on CBLIB72.

| Input or explicit mode | Action |
|---|---|
| `.mps`, `gpu-auto-lp` | Inspect the cards first. Try the LP engine only for eligible continuous LPs. Otherwise use the general MPS engine with the remaining budget. |
| `gpu-lp` | Require LP eligibility. Report unsupported input with exit 3. |
| `gpu-lp-extended` | Require LP eligibility and opt into [extended prices](docs/EXTENDED.md). |
| `gpu`, `gpu-hpr` | General MPS policy, including the QP and QCQP corrections. |
| `.cbf`, `hpr` | Conic HPR with bounded corrections. |
| `hpr-pure`, `matrix-free` | Conic HPR without corrections, or the matrix-free path. |
| `gpu-prefix`, `gpu-plain` | Uncorrected equilibrated HPR with adaptive or fixed balance. |

The full-build launcher selects the in-process [LP adapter](docs/LP.md) and links the same general GPU library for fallback. The general [C API](include/ihpr/solver.h) also exposes `gpu-metric`, `gpu-d1`, `gpu-d2`, `gpu-d1-sgs`, `gpu-d2-sgs`, `gpu-d1-block`, `gpu-d1-scaled` and `gpu-p1` through the [map interface](include/ihpr/maps.h). Recompile callers against this version of `CCGPUReport`.

## Measure time

Use **solve_time** for native solver performance. Report the other three intervals separately. Times are monotonic elapsed seconds. The GPU is synchronized at upload completion and after original-coordinate recovery and verification.

| Field | Boundary |
|---|---|
| `read_time` | Read, parse and construct the host model. |
| `upload_time` | Initial transfer of the original model to the GPU. |
| `solve_time` | From completed upload through verified recovery, plus measured algorithmic work before upload. |
| `wall_time` | From solver process launch until termination, including file output. The parent emits this in `IHPR_PROCESS`. |

`solve_time = device_s + pre_upload_work`. Charge format inspection, model selection, graph construction, presolve, transformations, scaling, spectral work, all numerical methods, failed attempts, additional transfers, recovery and internal verification. Algorithmic work done before upload is measured once. Startup, initial context and library initialization before upload, input reading, initial upload, final export and termination stay outside this clock. A copy needed for internal verification counts. An external replay is a separate process.

The supplementary startup-inclusive interval preserves the earlier convention. Its overlapping read and context initialization count once.

```text
solve_s = (recovered_ns - launch_ns) / 1e9 - (read_s - read_overlap_s) - upload_s
```

The launcher and benchmark worker stamp Linux CLOCK_MONOTONIC before creating the solver child. Match receipts by `launch_ns`. A direct executable cannot observe its own termination. Without a launcher, `solve_s` is unavailable. The benchmark worker records `wall_time` in the same row as the child metrics. Missing or incomplete intervals stay unavailable. Enforce an outer watchdog.

Read `attempts` in order. `work` is a nested breakdown. Its times may overlap and can include pending device operations from an earlier phase. Counts distinguish HPR, Newton, interior-point iterations, generation rounds, factorization, linear-solve calls, price projection and checks. `linear_rhs` counts right-hand sides. `newton_trials` includes declined attempts. Legacy `hpr_s` and `iteration_s` can include setup or corrections. Set `IHPR_PROFILE=1` for additional synchronized stage times. This incurs overhead and is excluded from benchmarks. Missing detail is null. A zero HPR count can accompany substantial work in another method. External sampling reports process GPU memory as a lower bound on the peak.

## Check the result

Require finite indicator and support values, then take the maximum of `eta_p`, `eta_d` and `eta_gap`. A verified optimum requires this maximum to be at most the requested tolerance (default 1e-6). Validate the saved bytes independently. The benchmark uses this unified KKT residual as its sole accuracy criterion. Large cancelling prices can produce a tiny relative error and a large absolute stationarity defect at the same time.

- The LP receipt (`CC_NATIVE_RECEIPT`) gives the lifted `stop`, public `native_status` and underlying `base_status`. For FP64 require `OPTIMAL`, `check_lp`'s `lifted_pass` and `replay`'s `pass`. The CPU reader also reports the legacy two-norm `pass`. For `IHPRXP01`, require `native_status=OPTIMAL`, `extended_verified=true` and the complete point. Use [`replay --lp-extended`](docs/EXTENDED.md) for the independent CUDA check. A saved candidate marked `candidate_only` has no optimality claim.
- General MPS and CBF return `CC_RECEIPT`. Require `native_status` equal to `OPTIMAL`, a verified point and finite support values. For QCQP the unified KKT residual uses the Lorentz cone representation of each quadratic row. See [METHODS.md](docs/METHODS.md) for formulas and assumptions.
- A zero exit by itself has no numerical meaning. A time or step limit may return a nonoptimal point. The solver is for research. Residuals are numerical tests and provide no rigorous objective bound.

### Returned infeasibility certificates

Read `native_status` before opening the optional output. `OPTIMAL` returns the ordinary point. With `verified: true`, `PRIMAL_INFEASIBLE` returns a separating multiplier, `DUAL_INFEASIBLE` a negative-cost recession direction and `PRIMAL_DUAL_INFEASIBLE` both. A single proof leaves the other side unknown. In particular a dual certificate alone establishes neither primal feasibility nor primal unboundedness. Time limits, stagnation and failed trials never establish infeasibility.

- `unit_vectors` is JSON. Each non-null witness gives the original length, zero-based index and signed value. Every omitted coordinate is zero. The receipt includes side, norm, tolerance, separation or objective sign and residual. For MPS, inspect `CCGPUReport.certificate` or `ihpr::FileSolution::certificate` as defined in [ihpr_certificate.h](include/ihpr/certificate.h). A zero multiplier or direction means the corresponding proof is absent. Use `cc_gpu_save` or `FileSolution::save` before releasing the handle.
- `recession_direction_f64` writes exactly n little-endian binary64 values in original CBF variable order, without a header. Request an output path to retain this vector. Run both `check_ray model.cbf output 1e-6` and `direct_ray model.cbf output 1e-6`. The first checks a kernel enclosure and a strictly negative objective upper bound. The second independently evaluates the numerical direction from the original CBF.

Search is incomplete. A bounded screen on small models considers separation by a single row over a relaxation and directions along one axis with admissible curvature and cone signs. A second structure-dependent homogeneous solve handles certain exposed linear conic systems. All trial work counts. When no proof passes, optimization continues within the remaining budgets.

## Model support

- **MPS** accepts a single minimization objective, continuous columns, interval or equality rows, bounds, ranges, triangular `QUADOBJ` or symmetric full `QMATRIX`, and one-sided convex quadratic rows with diagonal `QCMATRIX`. The objective uses ½xᵀQx. A quadratic row uses its diagonal coefficients without the half. The reader expects free-format cards and unique nonzero matrix entries. Supply a symmetric positive semidefinite Hessian. The general loader checks symmetry and diagonal signs and keeps tiny nonzero entries. It does not certify positive semidefiniteness.
- **CBF** accepts continuous linear objectives, including maximization and offsets. Use `F`, `L=`, `L+`, `L-`, `Q` and `QR` on either variables or affine rows. Place `VAR` before `CON` and coordinate sections. Use zero-based indices and one matrix entry per line. The implementation uses 32-bit sparse indices. The combined dimensions, symmetric adjacency and auxiliary systems must fit. Integer variables and semidefinite matrix cones are outside this interface.
- **Standard point output** starts with two 64-bit unsigned lengths n,m followed by n,m,n binary64 values for x,y,z in native little-endian order. Extended LP points use the [IHPRXP01 format](docs/EXTENDED.md). CBF uses the minimization-adjusted sign convention in [METHODS.md](docs/METHODS.md). For quadratic MPS rows, m includes the expanded cone dimensions. The original multipliers are recovered by the direct test. The general MPS driver writes large vectors in blocks, using at most 32 MiB of host staging space.


## Provenance

iHPR v0.09 provides a shared C++ file interface, a common source layout across the three engines and more compact sparse conic assembly. The [SOCP measurements](../results/socp/README.md) identify the exact sources and executables tested.

The [LP engine](docs/LP.md) includes the integration and ordered-reduction fixes covered by the [regression tests](tests/).

The [general MPS wrapper](solve.sh) supports legacy commands. The build checks the expanded cuDSS path before enabling direct methods. [SOURCE.sha256](SOURCE.sha256) covers the integrated files. The [benchmark notes](../BENCHMARK.md) identify the builds used in each comparison. See [LICENSE](LICENSE) and the [dependency notices](third_party/README.md).
