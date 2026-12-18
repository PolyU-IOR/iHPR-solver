# ASU42 · iHPR v0.09

[Mittelmann’s convex quadratic benchmark](https://plato.asu.edu/ftp/cconvex.html) contains 21 QPs and 21 QCQPs. **iHPR v0.09 solved all 42** using the unified KKT residual at $10^{-6}$.

![SGM10 wall-time speedup on one NVIDIA H100 PCIe per run. iHPR v0.09 solved all 42 problems and HPR-QP-C solved 36. Ratios were 48.50× overall, 60.10× for QPs and 38.65× for QCQPs.](ASU42.svg)

| ASU42 | HPR-QP-C solved | iHPR solved | HPR-QP-C wall (s) | iHPR wall (s) | Ratio |
|:--|--:|--:|--:|--:|--:|
| QP | 16/21 | 21/21 | 48.1611 | 0.8013 | **60.10×** |
| QCQP | 20/21 | 21/21 | 28.9479 | 0.7490 | **38.65×** |
| All | 36/42 | 42/42 | 37.5947 | 0.7751 | **48.50×** |
| Both solved | 36/36 | 36/36 | 18.6043 | 0.7276 | **25.57×** |

Times are SGM10 in seconds. The ratio divides the archived HPR-QP-C v0.1.1 wall time by the iHPR v0.09 wall time. Six reference timeouts cost 1,000 s each. The last row uses only the 36 cases both solvers solved.

[QP results](#qp-results) · [QCQP results](#qcqp-results) · [Full precision CSV](ASU42.csv) · [Reference measurements](reference/HPR-QP-C.csv)

## Measurement and accuracy

We ran [iHPR v0.09](../../solver/) on 18 December 2026. Each model used one fresh process on an NVIDIA H100 PCIe, CUDA 13.3, FP64, eight OpenMP threads, `gpu` mode, log level 0 and a 1,000 s limit. The earlier reference used CUDA 12.8. We matched the MPS inputs by SHA-256. The ratios describe separate measurements on the same GPU model. They do not measure repeatability.

Wall time spans process launch through exit, including reading, CUDA initialization, recovery and solution output. [Solve time](../../solver/README.md#measure-time) includes algorithmic work before upload and device work through verified recovery. The two external checks take place after the solver exits. For SGM10, add 10 s to each observation, take the geometric mean, then subtract 10 s.

We use one accuracy criterion for every case. The [unified KKT residual](../../solver/docs/METHODS.md#relative-stopping-rule) is $\max\{\eta_p,\eta_d,\eta_{\mathrm{gap}}\}$ on the unscaled model, with the conic formulation for quadratic constraints. The tolerance is $10^{-6}$. Both replay programs read the saved point from the timed run and check that same criterion. The last column reports the v0.09 replay value.

The case names below follow the reference archive. Its `QP8803` is `QCQP/QPLIB_8803` in the input manifest. The CSV records both names, model and point hashes, objectives, residuals, routes, work counts and separate clocks.

## QP results

| Case | HPR-QP-C wall (s) | iHPR wall (s) | iHPR solve (s) | Unified KKT |
|:--|--:|--:|--:|--:|
| `bdry3` | Timeout | 1.6828 | 0.5328 | 2.08e-08 |
| `QPLIB_10034` | 144.8862 | 0.6093 | 0.0875 | 1.81e-07 |
| `QPLIB_10038` | 119.8618 | 0.5043 | 0.0795 | 1.57e-10 |
| `QPLIB_8495` | 0.5517 | 0.3688 | 0.0426 | 9.05e-07 |
| `QPLIB_8500` | Timeout | 0.5853 | 0.1937 | 1.91e-09 |
| `QPLIB_8515` | 0.7929 | 0.7703 | 0.3178 | 4.22e-07 |
| `QPLIB_8547` | Timeout | 0.8899 | 0.1411 | 4.06e-07 |
| `QPLIB_8559` | 3.9542 | 0.9594 | 0.4460 | 7.19e-08 |
| `QPLIB_8567` | 3.6245 | 0.8708 | 0.3823 | 3.86e-07 |
| `QPLIB_8602` | 0.8673 | 0.6726 | 0.2421 | 3.27e-08 |
| `QPLIB_8616` | 0.8006 | 0.7449 | 0.2316 | 5.93e-07 |
| `QPLIB_8785` | 0.6466 | 0.4918 | 0.1170 | 1.07e-08 |
| `QPLIB_8790` | 0.9363 | 0.6163 | 0.0488 | 3.02e-07 |
| `QPLIB_8792` | 0.7314 | 0.5230 | 0.0051 | 5.12e-08 |
| `QPLIB_8845` | 7.2568 | 0.9688 | 0.5788 | 5.05e-07 |
| `QPLIB_8906` | 2.5294 | 0.7775 | 0.3060 | 1.93e-07 |
| `QPLIB_8938` | 129.3338 | 0.3994 | 0.0591 | 4.26e-13 |
| `QPLIB_8991` | 0.7580 | 0.5588 | 0.0128 | 9.89e-08 |
| `QPLIB_9002` | Timeout | 1.2801 | 0.8220 | 7.83e-07 |
| `QPLIB_9008` | Timeout | 1.5432 | 1.0097 | 7.04e-07 |
| `twod` | 514.4707 | 1.1246 | 0.6385 | 8.81e-07 |

## QCQP results

| Case | HPR-QP-C wall (s) | iHPR wall (s) | iHPR solve (s) | Unified KKT |
|:--|--:|--:|--:|--:|
| `co5_1` | 44.5736 | 0.9317 | 0.2461 | 4.24e-07 |
| `cont5` | 116.6000 | 0.5551 | 0.1265 | 4.98e-07 |
| `dist3` | 160.9127 | 1.3806 | 0.8109 | 8.35e-07 |
| `dtoc` | 2.2882 | 0.7807 | 0.3026 | 1.16e-12 |
| `hub1` | Timeout | 0.4650 | 0.0699 | 3.79e-13 |
| `QP8585` | 9.8740 | 0.7862 | 0.2027 | 1.9e-09 |
| `QP8803` | 402.5315 | 0.8339 | 0.3090 | 6.72e-07 |
| `QPLIB_2456` | 30.0251 | 0.5555 | 0.1933 | 9.21e-07 |
| `QPLIB_2468` | 148.5787 | 0.6255 | 0.2512 | 3.23e-07 |
| `QPLIB_2482` | 2.9466 | 0.4595 | 0.1177 | 7.22e-07 |
| `QPLIB_2519` | 8.6759 | 0.5563 | 0.1889 | 4.83e-07 |
| `QPLIB_2626` | 15.7456 | 0.6573 | 0.2778 | 8.43e-07 |
| `QPLIB_2676` | 8.5742 | 0.5209 | 0.1629 | 6.27e-07 |
| `QPLIB_2784` | 2.4272 | 0.5576 | 0.1994 | 3.51e-07 |
| `QPLIB_2862` | 2.9761 | 0.7021 | 0.3171 | 5.73e-07 |
| `QPLIB_3029` | 3.5730 | 0.6736 | 0.2345 | 5.3e-07 |
| `QPLIB_3088` | 2.2832 | 0.6922 | 0.1785 | 3.56e-07 |
| `QPLIB_3105` | 19.4105 | 0.7486 | 0.3153 | 5.52e-07 |
| `QPLIB_3185` | 2.6311 | 0.7874 | 0.2848 | 6.12e-07 |
| `QPLIB_3312` | 36.0368 | 1.5165 | 1.0486 | 4.34e-07 |
| `rqp1` | 51.9774 | 1.0109 | 0.3950 | 6.81e-09 |
