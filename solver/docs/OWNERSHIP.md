# Following one solve

Start at [the shell policy](../src/driver/modes.sh) and [the wall-clock launcher](../app/launch.cpp). Make assembles the three shell pieces into one executable. Explicit modes keep their route. The [file driver](../src/driver/file.cpp) releases a declined LP parse before opening general MPS, subtracts elapsed time, and prohibits fallback from explicit or extended LP. A limit or native failure ends the attempt. The [legacy wrapper](../solve.sh) retains its general-only route and output guard.

The same translation units still own inline methods, kernels and block scopes. A file ending in .inc or .inc.cu is included at its point of use. Follow its include from the family entry to see which workspace, clock and recovery record it borrows. Never compile a fragment separately.

## Family interfaces

The [C++ file interface](API.md) enters the same family drivers through a single call.
[solve.cpp](../src/api/solve.cpp) validates requests and chooses a reader.
The [MPS driver](../app/mps.cpp) and [conic driver](../src/conic/solve.cu)
own their sessions. Each copies final observations before releasing the model.

| Family | Header and language | Existing entry | Family-specific work |
|---|---|---|---|
| LP | [lp.h](../include/ihpr/lp.h) · C++17 | `solve`, arrays, file models and batches | Structured screening and shared-matrix batches |
| QP and lifted QCQP | [qp.h](../include/ihpr/qp.h) · C or C++ | `cc_gpu_solve` and `cc_gpu_solve_map` | Lifting and the one-way conic bridge |
| SOCP | [conic.h](../include/ihpr/conic.h) · C++17 | `conic::Options`, `Result` and `Report` used by the CBF driver | Cone geometry, sparse and dense systems |

Each solver has `solve.cu` and nine stage directories. Start with
`state/model.cuh`, `state/session.inc.cu`, `dispatch/selection.inc.cu`,
`presolve/unit_screen.inc.cu`, `hpr/loop.*`, `postsolve/recover.inc.cu`
and `verification/audit.inc.cu` in the relevant family. The unit screens
visit the original data. Reduced recovery means different things for each
model. Corrections, scaling and kernels retain descriptive names for the
actual operations below. The conic loop is a CUDA header shared with the
bridge. LP and QP include their loop in the owning translation unit.

| Stage | [LP](../src/lp/solve.cu) | [QP and lifted QCQP](../src/qp/solve.cu) | [Conic](../src/conic/solve.cu) |
|---|---|---|---|
| Input and state | [Upload and workspace guards](../src/lp/state/session.inc.cu) | [CCGPU and original cards](../src/qp/state/session.inc.cu) | [Reader, graph and pool](../src/conic/state/session.inc.cu) |
| Eligibility | [Ordered structural attempts](../src/lp/dispatch/structured.cuh) | [Ball and density thresholds](../src/qp/dispatch/density.cuh) | [Section and layout](../src/conic/dispatch/selection.inc.cu) |
| Presolve | [GPU and original-model callback](../src/lp/presolve/gpu_presolver_integration.cpp) | [Unit certificate screen](../src/qp/presolve/unit_screen.inc.cu) | [Direction search](../src/conic/presolve/direction.inc.cu) |
| Scaling | [Scaling and spectral choices](../src/lp/scaling/selection.inc.cu) | [Ruiz](../src/qp/scaling/ruiz.inc.cu) | [Equilibration](../src/conic/scaling/equilibrate.inc.cu) |
| HPR | [Iteration and sieving](../src/lp/hpr/loop.inc.cu) | [Halpern](../src/qp/hpr/loop.inc.cu) and [maps](../src/qp/hpr/formulation.inc.cu) | [Matrix-free](../src/conic/hpr/loop.cuh) and [scaled](../src/conic/scaling/scaling.cuh) |
| Corrections | [Price trials](../src/lp/corrections/price_retry.inc.cu) | [Sparse trial](../src/qp/corrections/sparse_trial.inc.cu) | [Nesterov–Todd](../src/conic/corrections/nt.cuh) |
| Recovery | [Reduced result](../src/lp/postsolve/recover.inc.cu) | [Domain recovery](../src/qp/postsolve/recover.inc.cu) | [Original coordinates](../src/conic/postsolve/recover.inc.cu) |
| Acceptance | [File point](../src/lp/verification/file_point.inc) and [status](../src/lp/verification/file_status.inc) | [Confirmation](../src/qp/verification/audit.inc.cu) | [Original data audit](../src/conic/verification/audit.inc.cu) |

## Lifetimes and rejection

LP retains the CPU input through final validation. The reduced device model may replace an evicted upload. Recovery can reload the original. The face hook and its buffers live through the trial and restore the preceding hook on scope exit. Structured methods retain private recognition, Newton iterations, prices and validation together. An inapplicable path leaves the upload available. The [separable path handoff](../src/lp/structured/paths/certificate.cuh) publishes only after its complete check. Its trial summary may change even if the output stays empty. Retries debit elapsed time and work. A price diagnostic cannot authorize an optimal return.

The open QP session owns the original lifted representation, point and monitor. [Lifting](../src/qp/lifting/input.cu) preserves the diagonal quadratic-row restriction. Run borrows the session. A sparse trial copies only on success and checks the incumbent again on rejection. D1 may continue productive work. The [bridge](../src/qp/conic_bridge/qp.cu) builds a transient conic representation, reverses its map, calls QP acceptance and charges unsuccessful work. The conic engine never chooses QP policy.

Conic keeps the original coefficients for Audit. The section route may precede scaling. [The phase controller](../src/conic/dispatch/phase.inc.cu) accounts for earlier attempts. Dense or sparse work can precede matrix-free continuation. A direction is recovered and certified separately from a point. Preserve the existing continuation versus reset rules.

## Resources and visibility

The [device pool](../src/gpu/memory/pool.cuh) owns its allocations. Algorithm-specific views borrow live storage. [Graph capture](../src/gpu/graphs/capture.inc.cu) owns its stream and executable. LP keeps [capture eligibility and batching](../src/lp/hpr/graph/cuda_graph.cu) with its HPR workspace. Preserve direct launches when capture is unsuitable. Changes in values invalidate dependent factors, weights and bounds. Active sets, sieving epochs, sparsity and cone layouts also invalidate affected mask, map, symbolic and graph state. Refresh affected captures, handles and descriptors after changing buffer addresses, device, stream contract, precision or backend.

The implementation contains hybrid paths. LP uses host policy, stop decisions and occasional price checks. General MPS can screen on the host. The bridge downloads sparsity indices and builds host structure. Conic graph and elimination analysis and direction verification include host work. Trace setup, libraries, rejected attempts, exceptional paths, transfers and synchronization before claiming full device residency. Other unmeasured paths remain unverified.

## Evidence boundary

The [console](../src/reporting/ihpr_console.hpp) consumes observations at existing checkpoints. The ten fields include absolute and relative primal and dual residuals, both objectives including the common constant, relative gap without it, phase, cumulative method iteration and solve seconds. Levels 0–3, phase endpoints, width handling and method cadence are unchanged. There is no elapsed trigger or logging synchronization.

Use the [lifted rule](METHODS.md#relative-stopping-rule) on the actual exported coordinates after recovery. Keep finite domains and supports, the maximum of the relative primal, dual and gap errors and the caller's configurable tolerance. Extended prices use their own bytes. [Standalone tools](../tools/verify/) have separate verdicts. QP replay shares input preparation, LP checks share the reader, and check_ray shares conic parsing and certification. Cross-check with direct_ray, independent model readers and synthetic controls. A direction alone supplies no optimal point.
