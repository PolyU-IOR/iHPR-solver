# Sieving device implementation fragments

These private device definitions compile through
[`src/solver/sieving/col_sieving.cu`](../../hpr/sieving/col_sieving.cu). Do not add them
to Make source lists. The owner's include order preserves private scope
and helper dependencies.

| File | Responsibility |
|---|---|
| [column_mask.inc.cu](column_mask.inc.cu) | Epoch candidates and monotone release |
| [column_support.inc.cu](column_support.inc.cu) | Sparse support, encodings, gathers and fixed contributions |
| [column_update.inc.cu](column_update.inc.cu) | X/Y, delta work and deferred empty rows |
| [nonempty_rows.inc.cu](nonempty_rows.inc.cu) | Nonempty-row selection metadata |
| [vector_compare.inc.cu](vector_compare.inc.cu) | Diagnostic comparison and private result type |
| [legacy_row.inc.cu](legacy_row.inc.cu) | Older row-engine kernels retained by the legacy branch |
| [unified_support.inc.cu](unified_support.inc.cu) | Unified-support offsets and gathers |
| [legacy_wide_row.inc.cu](legacy_wide_row.inc.cu) | Wide-row bound-type gather for the retained legacy branch |

The current Note row engine uses
[row_sieving_kernels.cu](../row_sieving_kernels.cu). Direction-candidate kernels
remain in [sieving_dispatch_kernels.cu](../sieving_dispatch_kernels.cu).
Host admission, backend selection, storage lifetime and graph construction
remain with their solver owners; see the
[sieved-matrix map](../../hpr/sieving/detail/README.md).
