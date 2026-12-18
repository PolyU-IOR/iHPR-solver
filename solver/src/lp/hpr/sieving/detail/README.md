# Column sieving implementation map

[`col_sieving.cu`](../col_sieving.cu) assembles one translation unit.
The code is grouped by function, not by public/private visibility. Public
entry points live beside the feature they implement; their declarations remain
in [`col_sieving.cuh`](../col_sieving.cuh).

## Find the feature

| Responsibility | Files | Main entry or handoff |
|---|---|---|
| Epoch setup and monotone membership | [epoch/lifecycle.inc.cu](epoch/lifecycle.inc.cu) | `hprlp_prepare_sieving_epoch`, `hprlp_sieving_after_normal_x` |
| Candidate observation and restart cache policy | [epoch/mask_refresh.inc.cu](epoch/mask_refresh.inc.cu), [options](epoch/options.inc.cu) | `hprlp_refresh_sieved_matrix_mask` |
| Physical entry, extension and rebase decisions | [epoch/admission.inc.cu](epoch/admission.inc.cu) | `hprlp_update_sieved_matrix_mode` |
| Epoch metric rules and estimator handoff | [epoch/metric.inc.cu](epoch/metric.inc.cu) | `hprlp_update_epoch_sieved_lambda` |
| Solve-lifetime allocation/free | [storage/lifetime.inc.cu](storage/lifetime.inc.cu), [allocation](storage/allocation.inc.cu), [cleanup](storage/cleanup.inc.cu) | Initialize/free state and retire graphs before buffers |
| Initial and incremental matrix support | [storage/build.inc.cu](storage/build.inc.cu), [delta](storage/delta.inc.cu), [unified support](storage/unified_support.inc.cu), [wide CSR](storage/wide_csr.inc.cu) | Build, extend or repack physical storage |
| Fixed-column contribution | [storage/fixed_shift.inc.cu](storage/fixed_shift.inc.cu) | `compute_fixed_shift`, with persistent cache ownership in allocation |
| Full/sieved vector handoff | [storage/state_transfer.inc.cu](storage/state_transfer.inc.cu) | Flush deferred rows, scatter to full, gather completed pairs |
| Backend preparation, tuning and execution | [backends/sieved](../../backends/sieved/README.md) | SpMV plans, X/Y dispatch, graph capture and bounded launches |
| Optional diagnostics | [stage timing](diagnostics/stage_timing.inc.cu), [vector comparison](diagnostics/vector_compare.inc.cu), [profiling](diagnostics/profile.inc.cu) | Opt-in timing/comparison helpers |
| Result counters and fixture views | [diagnostics/results.inc.cu](diagnostics/results.inc.cu), [metric fixture](diagnostics/metric_fixture.inc.cu) | Result collection and independent GPU test instrumentation |
| Retained pre-Note row engine | [pre_epoch/row.inc.cu](pre_epoch/row.inc.cu), [wide row](pre_epoch/wide_row.inc.cu), [cleanup](pre_epoch/cleanup.inc.cu) | Older row branch only; see distinction below |

[`state.inc.cu`](state.inc.cu) is the private layout shared by this owner's
fragments. The current row engine owns a separate state. Device definitions
belong to [cuda_kernels/sieving](../../../kernels/sieving/README.md),
including the unified-support and wide-row kernels formerly mixed into host
storage files. General helpers, build decisions and allocation remain on the
host side.

## Functional boundaries

- `epoch/` decides legal membership, physical admission and metric policy.
  It calls storage/backend operations; a build or rebase never starts an epoch.
- `storage/` owns matrix buffers, metadata, persistent contributions and iterate
  transfers. It does not choose a new mathematical fixed set.
- `backends/sieved/` consumes prepared support to select and launch X/Y
  implementations. It preserves specialized and cuSPARSE fallbacks.
- `diagnostics/` observes or records state; the numerical estimator itself
  remains in [`sieved_lambda.cu`](../sieved_lambda.cu).
- Direction choice stays in [`sieving_dispatch.cu`](../sieving_dispatch.cu),
  and logical scheduling stays in [`solve.cu`](../../../solve.cu).

## Compilation and state ordering

These are include-only implementation fragments, not standalone translation
units or build targets. The owner preserves their declaration/definition order.
`state.inc.cu` completes the opaque state declaration at global scope. Private
helpers are included inside the owner's anonymous namespace; the final entry
fragments are included outside it to retain their original linkage.

Some lower-level helpers must be declared before their callers: backend
preparation includes the diagnostic comparison helper, and wide CSR assembly
includes the legacy wide-row builder between its shared construction helper
and column finalization. Follow the owner's include graph when changing those
relationships. Do not include any fragment independently or add it to the
Makefile source list. The compiler tracks include dependencies.

Full X precedes mask release, operator preparation, metric selection and the
same pair's Y. Completed state is gathered after Y/Halpern. Operator preparation
must not overwrite the new full X. Graphs/descriptors borrow device storage;
finish relevant stream work and retire consumers before releasing buffers,
including retained-delta inputs used to recompute the fixed contribution.

## Current row engine versus retained legacy code

The Note Algorithm 11.1 engine stays in
[`row_sieving.cu`](../row_sieving.cu), with separate state, maps and graphs.
`pre_epoch/` preserves the older row implementation. Admission to the earlier row path requires
`!state->sieving_epoch_started`; production epoch preparation marks that state
started, while `solve.cu` dispatches Note row work directly to `row_sieving.cu`.
Shared state and lifecycle members remain. Organization does not remove or
re-enable either path.

See the [sieving source guide](../README.md) for the row/column owners
and their iteration handoffs.
