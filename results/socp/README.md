# iHPR vs. HPR-SOCP-C on CBLIB72

**CBLIB72** is the set of [72 continuous second-order cone programs](comparison.csv) selected from the [Conic Benchmark Library (CBLIB)](https://cblib.zib.de/) for this comparison. The library also contains mixed-integer problems. The CSV lists the name and SHA-256 digest of each CBF input used here.

Across all 72 problems, the wall-time SGM10 was **14.6945 s** for HPR-SOCP-C v0.1.0 and **1.8807 s** for iHPR, a **7.81×** speedup.

![CBLIB72 wall-time comparison. iHPR verified 71 optima and one dual-infeasibility certificate. HPR-SOCP-C reported 71 optima and one timeout.](sgm10.svg)

[Per-model times and checks](comparison.csv) · [Summary](summary.csv) · [Offline verifier](verify.py)

## Which runs are compared?

The table pairs the archived HPR-SOCP-C v0.1.0 run with the primary run of the iHPR v0.09 implementation by SHA-256 of each CBF input.

The [v0.09 timings](timings.csv) separate reading, upload, solve and wall time. The [validation table](validation.csv) records the objectives, residuals and certificate checks for the same 72 runs. Each row comes from the primary run for that model.

| Measured executable | SHA-256 |
|---|---|
| HPR-SOCP-C v0.1.0 (`245ba56`), automatic mode | `4cbac0de272c5c1b021bf083e5d966aa33507f2582d00ef9496447086cdff019` |
| [iHPR v0.09 implementation](../../solver/), `solve_cone` in `hpr` mode | `57db46e46e97fbbca1528a3e53544172098c352106b53e0e927ec5a82243d366` |

The measured executable reported v0.08 before the version header changed. Its numerical implementation matches v0.09. The version header, documentation and checksums have since changed.

Both solvers used one NVIDIA H100 PCIe per process, a tolerance of $10^{-6}$ and a 1,000 s limit. The studies ran separately with different stopping logic and physical GPUs. The `same_gpu` column is zero for all 72 pairs.

## How to read the times

Wall time runs from process launch through exit. It includes input, setup, GPU work, recovery and output. Independent checks run separately. We use the outer wall clock for both solvers. The [internal solve clock](../../solver/README.md#measure-time) excludes some of that work.

The full comparison uses the observed time for every successful return, including 5.82 s for the verified certificate. It charges 1,000 s for the HPR-SOCP-C timeout. The CSV preserves the actual elapsed time, including watchdog overhead. Compute the ratio by dividing HPR-SOCP-C's SGM10 by iHPR's SGM10.

$$
G_{10}(t)=\exp\left(\frac{1}{N}\sum_{i=1}^{N}\log(10+t_i)\right)-10.
$$

## Numerical checks

- **HPR-SOCP-C** reported 71 native optima. This is the baseline's own stopping decision. Of these points, 64 also met the three archived relative residual thresholds. The timing comparison preserves the native statuses and uses no offline point repair.
- **iHPR** returned 71 optimal points. Two readers evaluated each saved point against the same original input. The CSV reports the larger relative primal error, dual error and gap across the readers. All three were at most $10^{-6}$ on every point. The second reader also confirmed finite support.
- **`2013i_wbNRL`** produced a negative-cost recession direction. Both the enclosure check and a separate evaluation against the original CBF verified the direction. It certifies dual infeasibility. Primal feasibility and primal unboundedness remain unresolved. Empty point-error fields on this row are intentional.

## Reproduce the figure

From the repository root, run the following with Python 3.10 or newer.

```sh
python3 -I -B results/socp/verify.py
```

The script checks the comparison file digest and matches each iHPR wall time, outcome and numerical check to the primary run. It then verifies the SGM10 values and SVG. Pass `--write` to regenerate the summary and figure. Replaying the original points requires the original input and solution files.
