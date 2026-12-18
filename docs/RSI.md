# How RSI contributes to iHPR

Recursive self-improvement (RSI) helps us decide which changes to try during solver development. A user running iHPR needs only the [build dependencies](../BUILD.md). Each solve uses the compiled numerical implementation.

## From a numerical observation to a solver change

1. **Identify the cost.** Measure time and work on a fixed set of inputs. Separate input handling and device setup from numerical iterations, recovery and verification.
2. **Form a testable change.** For example, if repeated conic systems have the same off-diagonal entries, reuse the invariant work. Specify which changes in sparsity, scaling or ordering would invalidate reuse.
3. **Check the result.** Recover the solution in the unscaled formulation. Apply the same [unified KKT residual](../solver/docs/METHODS.md#relative-stopping-rule) to each candidate optimum. Verify a certificate according to its own mathematical claim.
4. **Compare measurements.** Match model digests, hardware, precision, limits and timing intervals. Include failed attempts. Use the observed successes and failures to choose the next experiment.

## What happens during a solve

The [quadratic engine](../solver/src/qp/solve.cu) can alternate HPR steps with bounded corrections. A candidate must pass verification before the solver accepts it. The [conic engine](../solver/src/conic/) reuses sparse structure where possible. These decisions come from the model and the current iterate.

The [benchmark tables](../BENCHMARK.md) measure the resulting solvers. Estimating the effect of RSI itself would require a separate comparison of development procedures under equal budgets.
