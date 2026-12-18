# Solver architecture

The [C++ interface](solver/docs/API.md) accepts LP, QP, QCQP and SOCP files
through `ihpr::solve(model, options)`. The [command line](solver/README.md#select-a-solver)
exposes the same family drivers. The [stage guide](solver/docs/OWNERSHIP.md)
maps each step to its source file and explains workspace ownership, failed
trials and recovery.

## Entry points

| Problem | Public interface | Solver | Independent checks |
|---|---|---|---|
| LP | [lp.h](solver/include/ihpr/lp.h) | [LP](solver/src/lp/solve.cu) | `check_lp` and `replay` for FP64, `replay --lp-extended` for extended prices |
| QP and lifted QCQP | [qp.h](solver/include/ihpr/qp.h) | [Quadratic](solver/src/qp/solve.cu) | `replay` |
| SOCP | [conic.h](solver/include/ihpr/conic.h) | [Conic](solver/src/conic/solve.cu) | `check_cone` for a point, `check_ray` and `direct_ray` for a direction |

The [C++ dispatcher](solver/src/api/solve.cpp) validates the request. For
the CLI, Make assembles [options](solver/app/options.sh), [mode selection](solver/src/driver/modes.sh)
and [execution](solver/app/exec.sh). The [launcher](solver/app/launch.cpp)
records process time and forwards the exit status.

The [file driver](solver/src/driver/file.cpp) can fall back to general MPS
when automatic LP inspection declines a file. It releases the declined
parse and charges elapsed work first. Explicit LP and extended LP requests
stay on their selected route. The [QP bridge](solver/src/qp/conic_bridge/qp.cu)
can use conic operations, then maps the point back for QP verification.

## Inside a solve

The [LP](solver/src/lp/), [QP](solver/src/qp/) and [conic](solver/src/conic/)
directories each own state, dispatch, presolve, scaling, HPR, corrections,
postsolve, verification and kernels. Family-specific operations such as
[quadratic lifting](solver/src/qp/lifting/) and [conic elimination](solver/src/conic/linear/)
remain with their callers. Host work includes file processing, some dispatch
and symbolic analysis. GPU work depends on the route.

After recovery, check the [original-coordinate residuals](solver/docs/METHODS.md#relative-stopping-rule)
and inspect the [return type](solver/README.md#check-the-result) before
reading the output file. A negative-cost recession direction certifies
dual infeasibility and leaves primal feasibility open. The
[console](solver/README.md#console) consumes existing observations.
[Replay tools](solver/tools/verify/) evaluate saved outputs separately.

## Building and migrating

Use the [build guide](BUILD.md) for full and reduced configurations.
The [compatibility guide](solver/docs/COMPATIBILITY.md) describes pre-build
aliases for older callers.
