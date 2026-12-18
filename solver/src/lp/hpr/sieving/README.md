# Sieving subsystem

This directory owns row and column sieving, direction-candidate observation,
and the sieved spectral estimator. Canonical declarations mirror it under
[`src/lp/hpr/sieving`](.).

## Directory map

```text
sieving/
├── col_sieving.cu          # Column engine entry and implementation assembly
├── row_sieving.cu          # Row engine, selected support and execution
├── sieving_dispatch.cu     # Direction observation and selection handoff
├── sieved_lambda.cu        # Numerical spectral estimation
├── sieving_metric.cu       # Test utility: certified spectral bounds
├── pair_observation.cu     # Test utility: full/sieved pair observation
└── detail/                # Include-only engine implementation fragments
    ├── state.inc.cu       # Storage and epoch state
    ├── epoch/             # Membership, admission and metric policy
    ├── storage/           # Allocation, matrix construction and transfers
    ├── diagnostics/       # Timing, counters and test views
    ├── pre_epoch/            # Retained pre-Note row compatibility branch
    └── row/metric.inc.cu  # Row engine: Note 11.2 numerical metric policy
```

`col_sieving` and `row_sieving` name the two engine entries. `sieving` names
direction/policy helpers, while `sieved` describes selected matrices and their
metric. The public `use_sieved_matrix` switch and combined result fields apply
to both directions. Their names and the existing function symbols are retained.

## Source owners

| File | Responsibility |
|---|---|
| [col_sieving.cu](col_sieving.cu) | Column translation-unit assembly; feature implementations are under [detail/](detail/README.md) |
| [row_sieving.cu](row_sieving.cu) | Note 11.2 row epochs, selected-row storage, plans and graph execution; [row metric policy](detail/row/metric.inc.cu) |
| [sieving_dispatch.cu](sieving_dispatch.cu) | Queue candidate counts and finalize direction observations; host policy and first-use lock are in the matching header |
| [sieved_lambda.cu](sieved_lambda.cu) | Numerical sieved-operator power estimation |
| [sieving_metric.cu](sieving_metric.cu) | Independent test utility for certified spectral bounds |
| [pair_observation.cu](pair_observation.cu) | Independent test utility for observing full/sieved update pairs |

## Runtime and build boundaries

The single-problem [solve loop](../../solve.cu) owns restart and logical iteration
scheduling. Column backend preparation and execution remain under
[backends/sieved](../backends/sieved/README.md); concrete device definitions
remain under [cuda_kernels/sieving](../../kernels/sieving/README.md), with
separate row and direction kernel translation units in `cuda_kernels/`.
The shared full-graph runtime remains in [cuda_graph.cu](../graph/cuda_graph.cu).

`detail/` contains include-only implementation fragments. The `row/` helper is
included only by `row_sieving.cu`; the other fragments retain the column
owner's definition order and linkage. None may be compiled as independent
sources. The six top-level `.cu` files remain separate translation
units, listed explicitly in the library Makefile. Row normal updates use the full-Y
product/completion split in `backends/y/` so membership and lambda can be
selected after full X and `A*x_hat`, before that same Y update.

The native iteration schedule and handoffs are owned by
[solve.cu](../../solve.cu).
