# Evaluation protocol

Each iHPR run used one NVIDIA H100 PCIe in FP64. The comparison charts report ratios of shifted geometric means on matched inputs. Each chart uses the timing interval indicated below.

| Study | Cases | Reference | Interval | iHPR result |
|:--|--:|:--|:--|:--|
| [Hans49](results/v0.09/Hans49.md) | 49 LPs | HPR-LP-C v0.1.4 | LP total time | 49 optimal |
| [ASU42](results/v0.09/ASU42.md) | 21 QPs and 21 QCQPs | HPR-QP-C v0.1.1 | Process wall time | 42 optimal |
| [QP253](results/v0.09/QP253.md) | 209 QPs and 44 QCQPs | No reference comparison | Solve, startup-inclusive and wall time | 253 optimal |
| [CBLIB72](results/socp/README.md) | 72 SOCPs | HPR-SOCP-C v0.1.0 | Process wall time | 71 optimal, one dual-infeasibility certificate |

The [344-case table](results/v0.09/README.md) combines the first three studies. All 344 model digests are distinct. QP253 includes development and generated cases. We report the conic study separately because one result is a certificate.

## Accuracy

For an optimal point the only numerical acceptance criterion is the [unified KKT residual](solver/docs/METHODS.md#relative-stopping-rule) in unscaled coordinates. It combines relative primal error, dual error and duality gap.

```math
\eta_{\mathrm{KKT}}=\max\{\eta_p,\eta_d,\eta_{\mathrm{gap}}\}\le10^{-6}.
```

Quadratic rows use their Lorentz cone representation. The MPS reader supports diagonal quadratic constraints. Each timed solve saved its output for verification. The [measurement notes](results/v0.09/README.md#accuracy) describe the readers and the quantities they share.

A recession direction on `2013i_wbNRL` certifies dual infeasibility. Primal feasibility remains open. See the [certificate checks](results/socp/README.md#numerical-checks).

## Timing

For nonnegative times in seconds, the shifted geometric mean with a ten-second shift is

```math
G_{10}(t)=\exp\left(\frac1N\sum_{i=1}^{N}\log(10+t_i)\right)-10.
```

The chart ratio is $G_{10}(t_{\rm reference})/G_{10}(t_{\rm iHPR})$. Each timed process used a 1,000 s limit. The six ASU42 reference timeouts and the single CBLIB72 reference timeout each contribute 1,000 s. ASU42 also reports the ratio for the 36 problems both solvers solved.

- **LP total time** adds the iHPR file dispatch cost to the LP engine's reported time (`lp_total_s = reported_s + dispatch_s`). The archived LP reference used its native clock and stopping rule.
- **Process wall time** includes reading, CUDA initialization, upload, computation, recovery, solution output and teardown.
- **Solve time** includes algorithmic work before upload and device work through recovery and internal verification. The startup-inclusive interval also counts CUDA initialization. See the [clock definitions](results/v0.09/README.md#timing) for overlapping phases.

External replay runs after the timed process exits. The archived reference measurements use matching model digests. The studies used separate runs. Each QP, QCQP and LP input was solved once with iHPR v0.09. These observations do not estimate run-to-run variability.

## Verify the tables

Run the following commands at the repository root with Python 3.10 or later. They use the standard library and the included measurements.

```sh
python3 -I -B results/v0.09/verify.py
python3 -I -B results/socp/verify.py
```

The first command checks input identities and reference measurements, reconstructs the KKT maximum for every point and recomputes the summaries and ratios. The second matches the primary SOCP measurements to the comparison table, checks the certificate record and verifies the figure. To replay a particular point, supply the original problem and point files. The [examples](examples/README.md) show how to generate and replay points from the included fixtures.
