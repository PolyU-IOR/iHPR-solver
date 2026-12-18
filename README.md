# iHPR — Optimizing the Optimizer

**iHPR** is an intelligent, GPU-accelerated solver for convex optimization, built on the **Halpern–Peaceman–Rachford (HPR)** method. Its mathematical framework supports continuous linear programs (LPs), convex quadratic composite programs (QPs), convex quadratically constrained quadratic programs (QCQPs), and second-order cone programs (SOCPs).

We use **recursive self-improvement (RSI)** to develop and evaluate changes to HPR and its CUDA implementation. The compiled solver runs independently on a single NVIDIA GPU. [How RSI improves HPR](#how-rsi-improves-hpr)

**[iHPR v0.09](solver/README.md)** provides one command for MPS and CBF files. [Build and run](#build-and-run-ihpr) · [Supported models](solver/README.md#model-support) · [Numerical checks](solver/docs/METHODS.md#relative-stopping-rule)

<a name="qp-qcqp-and-lp-results"></a>

iHPR v0.09 solved [**all 344 instances**](results/v0.09/README.md) at a unified KKT tolerance of $10^{-6}$, covering 230 QPs, 65 QCQPs and 49 LPs. The [extended set](results/v0.09/QP253.md) includes development and generated cases.

## iHPR vs. HPR-LP-C

**Hans49** consists of the [49 publicly available linear programming instances](results/v0.09/Hans49.md) from [Hans Mittelmann’s LP benchmark](https://plato.asu.edu/ftp/lpfeas.html).

On Hans49, iHPR recorded a shifted geometric mean total time (SGM10) of **0.943317 s**. The archived HPR-LP-C baseline took **5.215879 s**, or **5.53×** as long. Both solvers reported optimal solutions on all 49 linear programs. iHPR was faster on 40 of them.

[![Hans49 on NVIDIA H100 PCIe. The archived HPR-LP-C v0.1.4 SGM10 was 5.215879 s and iHPR v0.09 recorded 0.943317 s, a ratio of 5.53×.](results/v0.09/Hans49.svg)](results/v0.09/Hans49.md)

> We compared iHPR v0.09 with archived **HPR-LP-C v0.1.4** results using [LP total time](BENCHMARK.md#timing) on identical inputs and one NVIDIA H100 PCIe per run. The reference used its own stopping rule.

All 49 iHPR solutions met the unified KKT tolerance of $10^{-6}$.

[Timings and accuracy by problem](results/v0.09/Hans49.md) · [Evaluation protocol](BENCHMARK.md) · [All timings](results/v0.09/Hans49.csv)

## iHPR vs. HPR-QP-C

We used [**all 42 instances**](results/v0.09/ASU42.md) from [Hans Mittelmann’s convex QP benchmark](https://plato.asu.edu/ftp/cconvex.html), comprising 21 convex quadratic programs (QPs) and 21 convex quadratically constrained quadratic programs (QCQPs).

Across these 42 problems, iHPR achieved a **48.50× speedup** in shifted geometric mean wall time (SGM10), from **37.5947 s to 0.7751 s**.

[![SGM10 wall-time speedup on one NVIDIA H100 PCIe per run. iHPR v0.09 solved all 42 problems and HPR-QP-C solved 36. Ratios were 48.50× overall, 60.10× for QPs and 38.65× for QCQPs.](results/v0.09/ASU42.svg)](results/v0.09/ASU42.md)

> We compared iHPR v0.09 with archived **HPR-QP-C v0.1.1** results on one NVIDIA H100 PCIe per run at a tolerance of $10^{-6}$. Each of the six reference timeouts counted as 1,000 s.

iHPR solved all 21 QPs and all 21 QCQPs. On the 36 problems both solvers solved, the wall-time ratio was **25.57×**.

[Results by problem and accuracy checks](results/v0.09/ASU42.md) · [Summary CSV](results/v0.09/summary.csv) · [All timings](results/v0.09/ASU42.csv) · [Extended 253-case benchmark](results/v0.09/QP253.md)

## iHPR vs. HPR-SOCP-C

**CBLIB72** consists of the [72 continuous second-order cone programs (SOCPs)](results/socp/comparison.csv) selected from the [Conic Benchmark Library (CBLIB)](https://cblib.zib.de/) for this study.

On CBLIB72, iHPR achieved a **7.81× speedup** in shifted geometric mean wall time (SGM10), from **14.6945 s to 1.8807 s**.

[![CBLIB72 on NVIDIA H100 PCIe. iHPR recorded a 7.81× SGM10 speedup over HPR-SOCP-C v0.1.0. iHPR verified 71 optima and one dual-infeasibility certificate.](results/socp/sgm10.svg)](results/socp/README.md)

> We compared iHPR v0.09 with archived **HPR-SOCP-C v0.1.0** results on identical inputs using one NVIDIA H100 PCIe per run, a tolerance of $10^{-6}$ and a 1,000 s limit.

On `2013i_wbNRL`, HPR-SOCP-C timed out. iHPR returned a verified certificate of dual infeasibility in **5.82 s**. This leaves primal feasibility open.

[Timings and checks by problem](results/socp/comparison.csv) · [Summary CSV](results/socp/summary.csv) · [Method and verification](results/socp/README.md)

### Benchmark Scope and Generalization

> The current benchmark suite comprises 416 optimization problems across four datasets. All instances have been previously evaluated during solver development or validation. The reported results characterize performance on established benchmarks. Evaluating generalization to entirely unseen problems and problem families remains an important direction for future research.

## Optimization model

We consider the convex composite quadratic programming problem

```math
\min_{x\in\mathbb{R}^n}
\left\{
  \frac{1}{2}\langle x,Qx\rangle + \langle c,x\rangle + \phi(x)
  \;\middle|\; Ax\in\mathcal{K}
\right\}.
```

Here $Q\in\mathbb{R}^{n\times n}$ is symmetric positive semidefinite, $c\in\mathbb{R}^n$, and $A\in\mathbb{R}^{m\times n}$. The function $\phi:\mathbb{R}^n\to(-\infty,+\infty]$ is proper, closed and convex, and may be nonsmooth. The set $\mathcal{K}\subseteq\mathbb{R}^m$ is nonempty, closed and convex.

Taking $\phi$ to be the indicator of a box $[\ell,u]$ and $\mathcal{K}$ to be a product of intervals gives a convex quadratic program (QP) with variable bounds and linear constraints. Setting $Q=0$ in this case gives a linear program (LP).

### Convex quadratic constraints

The model also includes convex quadratically constrained quadratic programs (QCQPs) with inequalities of the form

```math
\frac{1}{2}\langle x,H_i x\rangle + \langle a_i,x\rangle \le b_i,
\qquad H_i\succeq 0,\quad i=1,\ldots,p.
```

The mathematical formulation allows any symmetric positive semidefinite $H_i$. **The v0.09 MPS reader supports diagonal quadratic constraints only.** The quadratic objective can include cross terms. Writing $H_i=R_i^\top R_i$ gives the equivalent inequality $\lVert R_i x\rVert_2^2\le 2(b_i-a_i^\top x)$. Its second-order cone representation lets us include these constraints in $Ax\in\mathcal{K}$.

### Second-order cone programs

With $Q=0$ and $\phi=0$, the model includes SOCPs with linear constraints and inequalities of the form

```math
\lVert F_i x+f_i\rVert_2 \le g_i^\top x+h_i.
```

Each inequality requires $(g_i^\top x+h_i,F_i x+f_i)$ to lie in a Lorentz cone. The constant shifts can be absorbed into $\mathcal{K}$.

## How RSI improves HPR

During development we test changes to restart rules, structure-specific corrections and sparse GPU kernels. We compare solution quality and time on matched inputs, then use what we learn to plan the next experiment.

At run time, iHPR chooses methods from the structure of the model and the progress of the iteration. For example, it can try a correction and return to a saved HPR iterate if verification fails. [Development method](docs/RSI.md) · [Solver architecture](ARCHITECTURE.md)

## Build and run iHPR

Follow the [Linux and CUDA build guide](BUILD.md). The full `ihpr` launcher selects the LP or general quadratic engine for `.mps` files and the conic engine for `.cbf` files. The MPS reader uses box bounds for $\phi$ and accepts convex quadratic rows with diagonal `QCMATRIX`. CBF supports Lorentz and rotated Lorentz cones on variables and affine rows. See [input requirements](solver/README.md#model-support).

After building, try both examples on one allocated GPU. Use fresh output paths.

```sh
cd solver
export OMP_NUM_THREADS=8 OMP_DYNAMIC=FALSE
bin=cconv/gpu
"$bin/ihpr" --version
"$bin/ihpr" tests/fixtures/mps/ball.mps ball.point
"$bin/replay" tests/fixtures/mps/ball.mps ball.point 1e-6
"$bin/ihpr" tests/fixtures/cbf/variable.cbf variable.point
"$bin/check_cone" tests/fixtures/cbf/variable.cbf variable.point 1e-6
```

The expected objectives are −2 and 9. Check for `OPTIMAL` and a passing replay. For CBF, also require `finite_support`. A successful process exit alone can indicate a limit. See [status and certificate checks](solver/README.md#check-the-result), [console options](solver/README.md#console) and [extended LP prices](solver/docs/EXTENDED.md).

[C++ interface](solver/docs/API.md) · [C API](solver/include/ihpr/solver.h) · [Methods](solver/docs/METHODS.md) · [Source manifest](solver/SOURCE.sha256) · [Solver license](solver/LICENSE)

[Architecture](ARCHITECTURE.md) · [Algorithms](ALGORITHMS.md) · [Evaluation](BENCHMARK.md) · [Examples](examples/README.md)

## Citation and license

Please cite [iHPR v0.09](CITATION.cff) when reporting results with this version. The [MIT license](LICENSE) covers iHPR. The LP engine and bundled dependencies retain their [notices and license terms](solver/third_party/README.md).

## Further Research Directions

Our goal is a solver that delivers accurate, independently verifiable results on unfamiliar problems with minimal computational resources. It should scale to larger problems, adapt its strategy during a solve, and improve across generations by learning from experience.

Six capabilities guide our research on [recursive self-improvement (RSI)](docs/RSI.md).

### I. Generality

**1. Mathematical Structure Discovery and Generalization**

How can AI discover underlying mathematical structures shared across different optimization problems? The fundamental challenge is to develop transferable solution methods that generalize across formulations, applications, and previously unseen problem families.

### II. Efficiency

**2. Algorithmic Innovation and Computational Complexity**

How can AI discover fundamentally more efficient optimization algorithms? Integrating algorithmic discovery with mathematical reasoning and complexity theory could advance our understanding of the limits of computational efficiency.

**3. Algorithm–Hardware Co-Design**

How should optimization algorithms be fundamentally redesigned to exploit modern computing architectures? Jointly advancing mathematical algorithms and GPU computation offers opportunities for breakthroughs in computational efficiency.

### III. Reliability

**4. Numerical Stability and Accuracy**

How can optimization algorithms maintain numerical accuracy under ill-conditioning, mathematical transformations, and finite-precision computation? Understanding and controlling numerical errors throughout the solution process is essential for reliable solver development.

**5. Mathematical Verification and Certification**

How can AI-generated algorithms and computational results be independently verified? Developing rigorous mathematical guarantees and reliable certification mechanisms is fundamental to trustworthy autonomous solver evolution.

### IV. Scalability

**6. Large-Scale and Distributed Optimization**

How can optimization methods overcome the computational, memory, and communication limitations associated with increasingly large problems? New mathematical decompositions and parallel computational paradigms are needed to extend the boundaries of solvable optimization problems.

### V. Adaptability

**7. Intelligent Algorithm Design and Integration**

How can an intelligent solver autonomously select, combine, and adapt complementary solution methods? The challenge is to develop a unified computational architecture that responds effectively to problem characteristics, computational resources, and evolving solution progress.

### VI. Evolvability

**8. Data, Knowledge Discovery, and Experimental Design**

How can AI acquire transferable scientific knowledge from optimization problems, theoretical results, and computational experiments? A fundamental challenge is to determine what information to collect, which experiments to conduct, and how to learn from both successes and failures.

**9. Autonomous and Cumulative Solver Evolution**

How can an optimization solver continuously expand its capabilities without sacrificing previously acquired performance and reliability? This requires mechanisms for autonomous innovation, knowledge accumulation, generalization, and effective evaluation of successive improvements.

**10. Recursive Self-Improvement of Solver Development**

Can AI continuously improve its own ability to discover mathematics, develop algorithms, and construct optimization solvers? The ultimate scientific challenge is to establish whether successive generations can become increasingly effective at improving the process of solver development itself.
