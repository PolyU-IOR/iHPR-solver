# iHPR v0.09 · QP, QCQP and LP benchmarks

[Solver source](../../solver/) · 18 December 2026 · NVIDIA H100 PCIe · FP64

All 344 input files have distinct SHA-256 digests. The [extended panel](QP253.md) includes development and generated cases. Each run returned `OPTIMAL` and the saved solution met the unified KKT tolerance of $10^{-6}$.

| Family | Solved | Max KKT | Solve (s) | With startup (s) | Wall (s) |
|:--|--:|--:|--:|--:|--:|
| QP | 230/230 | 9.993e-07 | 0.4383 | 0.7612 | 0.9671 |
| QCQP | 65/65 | 9.642e-07 | 0.2271 | 0.5317 | 0.6437 |
| LP | 49/49 | 9.24e-07 | 0.9353 | 1.2316 | 4.6519 |
| **All** | 344/344 | 9.993e-07 | 0.4672 | 0.7830 | 1.3646 |

## Results by panel

| Panel | Solved | Max KKT | Solve (s) | With startup (s) | Wall (s) |
|:--|--:|--:|--:|--:|--:|
| ASU42 · QP | 21/21 | 9.051e-07 | 0.2962 | 0.6407 | 0.8013 |
| ASU42 · QCQP | 21/21 | 9.208e-07 | 0.2945 | 0.6336 | 0.7490 |
| ASU42 | 42/42 | 9.208e-07 | 0.2953 | 0.6371 | 0.7751 |
| QP253 · QP | 209/209 | 9.993e-07 | 0.4527 | 0.7734 | 0.9839 |
| QP253 · QCQP | 44/44 | 9.642e-07 | 0.1950 | 0.4834 | 0.5937 |
| QP253 | 253/253 | 9.993e-07 | 0.4074 | 0.7224 | 0.9150 |
| Hans49 · LP | 49/49 | 9.24e-07 | 0.9353 | 1.2316 | 4.6519 |

ASU42 and QP253 subtotals include their two family rows. The family summary pools the individual instances across panels. The maximum is the largest unified KKT residual in each row. Times are SGM10 in seconds.

| Model set | Scope | Case table | Full precision data |
|:--|:--|:--|:--|
| ASU42 | Mittelmann’s convex quadratic benchmark | [42 cases](ASU42.md) | [ASU42.csv](ASU42.csv) |
| QP253 | Extended quadratic panel, including development and generated cases | [253 cases](QP253.md) | [QP253.csv](QP253.csv) |
| Hans49 | Mittelmann’s LP benchmark | [49 cases](Hans49.md) | [Hans49.csv](Hans49.csv) |

## Accuracy

The sole accuracy criterion is the [unified KKT residual](../../solver/docs/METHODS.md#relative-stopping-rule) on the unscaled formulation. Quadratic constraints use the solver’s Lorentz cone representation.

```math
\eta_{\mathrm{KKT}}=\max\{\eta_p,\eta_d,\eta_{\mathrm{gap}}\}\le 10^{-6}.
```

The three components measure relative primal feasibility, dual feasibility and duality gap. The common objective offset is restored in `objective` and excluded from the gap. Each timed solve saved a point. Both external readers checked the same point against the same input and tolerance. We report `kkt` from the v0.09 replay. The LP readers were `check_lp` and `replay`. For QPs and QCQPs we used an archived replay and the v0.09 replay. Four inputs at least 4 GiB in size used the large-file variant of the archived replay. The quadratic readers share numerical routines.

## Timing

We measured each input once in a fresh process with no warmup. Each column applies the 10-second shifted geometric mean separately to the instance times. All iHPR runs finished within the time limit. No failure charges were needed.

```math
\mathrm{SGM}_{10}(t)=\exp\left(\frac{1}{N}\sum_{i=1}^{N}\log(10+t_i)\right)-10.
```

| Column | CSV field | Interval |
|:--|:--|:--|
| Solve | `solve_time_s` | Algorithmic work before upload plus synchronized device work through recovery and internal verification. This is `solve_time` in the receipt. |
| With startup | `startup_inclusive_s` | Launch through recovery including CUDA setup, less input reading that did not overlap setup and the initial upload. This is `solve_s` in the receipt. |
| Wall | `wall_s` | The benchmark worker’s monotonic interval around the complete command, including input, CUDA initialization, solution output and teardown. |
| Read and upload | `read_s`, `upload_s` | Model reading and initial device transfer. Read time can overlap CUDA initialization. |

The external readers run after process exit. Their time is excluded. The [ASU42 comparison](ASU42.md) uses wall time. The [Hans49 comparison](Hans49.md) uses the historical LP clock, `lp_total_s = reported_s + dispatch_s`. The [LP](reference/HPR-LP-C.csv) and [quadratic](reference/HPR-QP-C.csv) reference measurements come from earlier runs on matching input digests. The ratios describe those observations. Repeated trials would be needed to estimate variability.

## Run and verification

Each solve ran on one H100 PCIe. ASU42 and the first 11 Hans49 solves ran on one device while QP253 ran on a second device. A competing workload appeared on the first device between checks of `fhnw-bin1`. The second device finished QP253, replayed that saved point and ran the remaining 38 LPs. No model was solved twice. Every process saw only its assigned GPU, selected by UUID. The runs used eight OpenMP threads with dynamic adjustment off, CUDA 13.3.33, GCC 11.4 and a full SM 90 build with cuDSS. The command limit was 1,000 s and the iteration limit was 2,147,483,647.

After a [full build](../../BUILD.md), run from `solver/` with one visible GPU, replacing the example input and output paths. Each output must be fresh.

```sh
# QP or QCQP
cconv/gpu/ihpr --log-level 0 gpu model.mps 1e-6 1000 2147483647 model.point
cconv/gpu/replay model.mps model.point 1e-6

# LP
cconv/gpu/ihpr --log-level 0 gpu-auto-lp linear.mps 1e-6 1000 2147483647 linear.point
cconv/gpu/check_lp linear.mps linear.point
cconv/gpu/replay linear.mps linear.point 1e-6
```

The digests below identify the files at measurement time. The [current source manifest](../../solver/SOURCE.sha256) differs in two documentation entries, `README.md` and `third_party/README.md`. All solver code, test fixtures and build files are unchanged.

| Measured artifact | SHA-256 |
|:--|:--|
| `ihpr` | `f6818ba5d9f6f8b68507223cac8028b8989ce7a037d67d6e7f6bce1fd2c38a30` |
| `launch` | `b087a50aff8db32616c88f53412bd72298fd938053f42ef7948fb97e5bbfdfb0` |
| `solve_gpu` | `54f9b0adbf250c4fb7c9bdbce80e484bbc771fb1105b4ee2096a5af6858065f2` |
| `solve_gpu_lp` | `20d6c19c24efd4faebe63542040c8ed02a17545b766004efac2158b5c8a66bc9` |
| `replay` | `55118deeaac7226d5402a64de7e446055c59873048b8266a293b5e6cb5812ccc` |
| `check_lp` | `fa5ecb849812ceccd767494ad2ab59901051e961efbefeb9bb7d433abe637af9` |
| `SOURCE.sha256` | `465f2fb88c83e71f7f6297c54d5945a973fe29c5e54fa7fc2a03b1e9a0020f10` |
| Archived quadratic replay | `29099c33be54fdd838540b187695b1e1b2975db224fc7c27cfec1352033e893b` |
| Large-file replay | `50685bbfd704b6e6dc27f42f7f9823fc29d2f5d9926628fa203d5d37ec8f047e` |

From the repository root, run `python3 -I -B results/v0.09/verify.py` to check model identities, reconstruct the unified KKT maxima from the saved components, verify the [summary](summary.csv) and recompute the comparison ratios. The offline check uses the CSV records. Replaying a solution requires the original input and point files.
