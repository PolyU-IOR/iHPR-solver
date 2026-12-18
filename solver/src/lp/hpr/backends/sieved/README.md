# Sieved backend execution

These host implementation fragments compile through
[`col_sieving.cu`](../../sieving/col_sieving.cu), using its private state and
namespace. They are not independent build targets and do not change public
interfaces or add another dispatch layer.

| File | Responsibility |
|---|---|
| [prepare.inc.cu](prepare.inc.cu) | Scaled input caches, cuSPARSE plans, nonempty-row maps and backend options |
| [row_buckets.inc.cu](row_buckets.inc.cu) | Row-length groups for fused and specialized launches |
| [updates.inc.cu](updates.inc.cu) | X/Y launch dispatch, delta terms and deferred empty rows |
| [autotune.inc.cu](autotune.inc.cu) | Compressed-column candidate measurement and selection |
| [graphs.inc.cu](graphs.inc.cu) | Capture update graphs and optional fixture observation |
| [launch.inc.cu](launch.inc.cu) | Public bounded-batch launcher and active-state query |

Preparation can create descriptors over existing storage; it does not own the
mathematical mask or the allocation lifetime. Storage teardown retires graphs
and descriptors before their borrowed buffers. The launch wrapper returns the
actual iteration count to the solve loop; it retains existing Halpern updates
and boundary handling. Fused, specialized and cuSPARSE choices use the same
eligibility and fallback rules as before.

The [sieved-matrix map](../../sieving/detail/README.md) routes membership,
storage, metric policy and diagnostics. Concrete kernels are in
[cuda_kernels/sieving](../../../kernels/sieving/README.md) or the existing
shared backend kernel families. The current Note row engine is separate in
[`row_sieving.cu`](../../sieving/row_sieving.cu).
