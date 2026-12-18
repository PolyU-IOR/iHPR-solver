# Algorithms and numerical safeguards

Start with the [model](README.md#optimization-model), the
[execution paths](ARCHITECTURE.md) and the
[residual definitions](BENCHMARK.md). The original general solver and
the LP engine share sign conventions. In v0.09 the file interface uses the
[same three relative errors](solver/docs/METHODS.md#relative-stopping-rule) for
LP, QP, QCQP and SOCP. The LP engine also reports its inner tests.
A returned optimum describes a specific test on a specific model.
Always evaluate the recovered point when original accuracy matters.

## 1. Common optimality equations

Let $B=[l,u]$, $C=[L,U]$ for an LP. More generally $C$ may include
translated Lorentz cones in the general engine. With $Q\succeq0$,
minimize

$$
\tfrac12 x^\top Qx+c^\top x+c_0,\qquad x\in B,\quad Ax\in C.
$$

The LP has $Q=0$. Introduce an activity $a=Ax$ and the Lagrangian term
$y^\top(a-Ax)$. Minimization over $a$ makes $-y\in N_C(Ax)$.
Writing the variable normal as $-z\in N_B(x)$ gives
$Qx+c=A^\top y+z$. A positive interval price selects its lower endpoint.
A negative one selects the upper. An interior component has zero price.
With $s_I(p)=\inf_{v\in I}p^\top v$ the LP dual objective is
$s_C(y)+s_B(z)+c_0$. For a feasible stationary pair,

$$
c^\top x-s_C(y)-s_B(z)
  =y^\top Ax-s_C(y)+z^\top x-s_B(z)\ge0.
$$

This identity motivates every certificate below. Feasibility, stationarity,
finite supports and a small gap all matter. In finite precision a nonzero
stationarity error times a large variable can produce a large objective
error. A relative residual alone gives no uniform objective guarantee.

In the work estimates, $m,n,N$ count original rows, variables and stored
nonzeros. Let $L_A=m+n+N$ denote one full sparse scan, including vector
work. Estimates are arithmetic or storage orders for a stated phase,
excluding the common input and final scan unless specified. Iteration
counts, fill, graph size and the number of support exchanges depend on
the data. No estimate is a worst-case convergence rate for the policy.

## 2. LP iteration

### Reflected projection with a Halpern anchor

Write $T,S$ for positive diagonal primal and row steps. In the LP, the
normal-cone resolvent gives the following pair of projections. Here
$\Pi$ denotes Euclidean projection onto intervals.

$$
\begin{aligned}
d&=x+T(A^\top y-c),&
\bar x&=\Pi_B(d),& \bar z&=T^{-1}(\bar x-d),\\
r&=A(2\bar x-x),&
\bar y&=y+S(\Pi_C(r-S^{-1}y)-r).
\end{aligned}
$$

For example, $d-\bar x\in N_B(\bar x)$. At a fixed point this recovers
the variable normal and stationarity, while the second projection
recovers the row normal. Reflect both coordinates of $U=(x,y)$ and use
the anchor $U^0$ from the current epoch,

$$
U^{j+1}=\frac1{j+2}U^0+\frac{j+1}{j+2}(2\bar U^j-U^j).
$$

The output is a *projected* pair with its matching bound price. The
reflected state can be infeasible. The ordinary scalar choice uses
$T=\sigma I$ and $S=(\lambda\sigma)^{-1}I$. A power iteration estimates
the squared operator norm from sparse products, with an inflation factor
of 1.01 in the ordinary estimation path. This is an estimate. Spectral
safeguards, finite checks and full observations remain necessary. The
[controller](solver/src/lp/solve.cu) retains the exact
iteration and time exits. Never label an unobserved step optimal.

- **Scaling.** Positive row and column diagonal transformations $R,D$
  give $A'=RAD$, $x=Dx'$, row bounds $R[L,U]$, variable bounds
  $D^{-1}[l,u]$ and $c'=Dc$. Thus $y=Ry'$ and $z=D^{-1}z'$ before
  any additional global normalizations. The [scaling routines](solver/src/lp/scaling/scaling.cu)
  retain the factors and original norms. Iterated maximum-norm
  equilibration (Ruiz), magnitude and RMS policies limit skew and test
  unsafe factors. Each pass scans $O(L_A)$ entries with $O(m+n)$
  extra scales. Empty axes and infinite endpoints need explicit handling.
- **Backends.** A pair needs two sparse products and elementwise
  projections, $O(L_A)$ work and storage. The [backends](solver/src/lp/hpr/backends/README.md)
  choose cuSPARSE or specialized fused products, including row-length and
  coefficient-pattern variants. Selection measures eligible implementations
  with saved state. The solver can capture repeated launches in CUDA graphs.
  Width, memory and layout checks retain a generic path. Different summation
  orders can change low bits.
- **Restarts.** The [restart logic](solver/src/lp/hpr/iteration/detail/restart_control.inc.cu)
  monitors a weighted displacement measure. The ordinary tests include a
  decrease to 20% of the last restart value, a rebound after a decrease to
  60%, and an epoch length of at least 20% of elapsed iterations. First
  restart, cooldown, progress and residual-balance guards qualify these
  tests. Re-anchor at an observed pair and update the reciprocal primal
  and dual scales. A fixed penalty suppresses adaptive choices where
  specified. Vector reductions cost $O(m+n)$ per observation in addition
  to residual products. A restarted, changing metric does not inherit
  every fixed-metric rate.
- **Row and column sieving.** A clamped coordinate can have predictable
  displacement over an epoch. The [sieving policy](solver/src/lp/hpr/sieving/README.md)
  observes both directions and builds selected products only when eligible.
  Carry fixed contributions, defer reconstructible coordinates and
  rebuild on changes. Selected work is proportional to retained nonzeros
  and axes. Assembly and full checks cost $O(L_A)$. The selected metric can
  use a separate power estimate with retry and repair. Flush deferred
  state before restart or a change that invalidates it. On poor reduction,
  invalid metric or inadequate workspace retain full products. Acceptance
  still uses a materialized observation.
- **Shared-matrix batches.** The [batch implementation](solver/src/lp/batch/)
  reuses the sparse matrix for independent right-hand sides and costs.
  Sparse matrix by dense block products implement the same per-lane
  operations. With $b$ live lanes a full pair costs $O(bL_A)$ with
  $O(N+b(m+n))$ principal storage. Check each lane under its API contract.
  This path is outside the single-file timing policy.

### Diagonal iteration and changing support

[Eligibility](solver/src/lp/structured/common/policy.cuh)
uses dimensions, sparsity, the objective offset and scaled and original
norms of the reduced model. The general diagonal path also requires
available storage, both CSR orientations, a 150-step observation cadence,
a device solve and no user-fixed positive penalty. Outside that envelope
the scalar controller remains available. The high-penalty face below has
a separate activation rule.

For $M=|A|$ and positive weights $v,w$ choose

$$
T_j=t\,\frac{v_j}{\max(0.05,(M^\top w)_j)},\qquad
S_i=t^{-1}\frac{w_i}{\max(0.05,(Mv)_i)}.
$$

Apply $2|p_i q_j|\le (v_j/w_i)p_i^2+(w_i/v_j)q_j^2$ entrywise
with a reciprocal rescaling by $t$. Summation bounds
$2|p^\top A q|$ by $p^\top S^{-1}p+q^\top T^{-1}q$. Hence
$\|S^{1/2}AT^{1/2}\|_2\le1$ in exact arithmetic. A floor only reduces
a step. This is a per-epoch bound.

The [device implementation](solver/src/lp/hpr/diagonal_halpern.cuh)
uses uniform or spectral starting steps. After 300 iterations it uses
RMS-normalized anchor displacements $d$, clipping
$(d^2+0.000025)^{0.35}$ to $[0.01,100]$. An aspect and cost rule sets
$t$ on the general path. On the penalty face a schedule gives way to a
bounded residual-balance update. Epochs span 150 to 900 steps. These
constants control computation. The native tolerance remains independent.
Short products use a thread and long ones a warp. The compressed version
marks moving coordinates, identifies stationary connected parts and shifts
the bounds for fixed nonzero terms. It lifts the current state and computes
a complete final pair at each observation. Building a restriction and a
complete pair each cost $O(L_A)$. Intermediate pairs use its smaller
incidence. A failed restriction leaves full products.

## 3. LP transformations and recovery

The [presolver variants](solver/src/lp/presolve/detail/gpu_presolver_variant.cpp)
retain a recovery record. The original-model routes in section 4 have
the first opportunity on the initial GPU upload. When they decline,
ordinary preprocessing can still solve, reduce or retain the LP.

- **Presolve and folding.** The [GPU preprocessor](solver/third_party/README.md)
  and optional CPU PSLP apply local implications, substitutions and bound
  changes. For example, fixing $x_j=h$ shifts row endpoints by
  $-A_{\cdot j}h$ and adds $c_jh$ to the offset. Recover its reduced
  cost from the original column. Folding collects equivalent coordinates
  and records the inverse map. Feasible ranges, signs, numerical guards and
  reconstruction determine applicability. A local scan is $O(L_A)$.
  Multiple passes, sorting, substitutions, fill and the recovery log add
  cost. Validate stopped models, distinguish infeasibility and unboundedness
  from unavailable preprocessing, and undo transformations in reverse.
- **Equality row sparsification.** For an equality $a^\top x=b$, subtract
  a multiple $\gamma$ from another row and shift both row endpoints
  by $-\gamma b$. With $A'=EA$ the original price is $E^\top y'$.
  Bound chain lengths, candidate pairs and merge work. Compare sorted
  supports and keep sufficient reductions only. Work is proportional to
  scanned entries and the total candidate row lengths. GPU startup and
  the optional [host reference](solver/src/lp/presolve/row_sparsify.cpp)
  both retain postsolve and verification.
- **Poisson response.** The [3-D reduction](solver/src/lp/presolve/poisson_presolve.cu)
  checks a cubic grid, all stencil coefficients, boundary, source and
  observation conditions. For $Ku=Fs$ retain $PK^{-1}F$ only at observed
  coordinates. Use the adjoint inverse for prices. The FFT-based Green
  function costs $O(g\log g)$ on a grid of size $g$ and the explicit
  response costs $O(ab)$ for $a$ observations and $b$ sources. Reject
  nonpositive or nonfinite responses and oversized dense products. The
  grid-size identity alone cannot trigger acceptance.
- **Difference implications.** [Difference rows](solver/src/lp/corrections/difference_rows.cuh)
  include $x_j-x_i\ge h_{ij}$ with unit coefficients and half-integer
  sides. Adding two inequalities proves the direct one if their lower
  bounds sum to at least its side. Device labels rank the witnesses.
  Requiring each witness to precede its target prevents circular deletion.
  Pattern lookups require exact index, coefficient and side checks.
  Pack retained rows and restore zero prices on implied rows. Graph
  sweeps are linear in incidence plus the inspected neighbor pairs.
- **High-penalty face.** A [tentative restriction](solver/src/lp/corrections/penalty_face.cuh)
  recognizes zero-cost nonnegative columns in one short balance and one
  or two long homogeneous equations with large negative coefficients.
  Try a zero upper bound and transfer redundant aggregate-bound prices
  through the equation. Recompute original stationarity on the proposed
  face. Incidence work is $O(L_A)$ in addition to the iterative solve.
  For the face iteration the inner native test also requires the scaled
  absolute dual error below $\epsilon^{1/4}$ and the gap below
  $\epsilon/2$. Limit the trial to 120,000 pairs and at most the smaller
  of 40 s and a quarter of the solver budget, checked at observations.
  A failed lift retries without the face with remaining time and steps.

  **Accuracy limitation.** The inherited lift checks a valid summary,
  zero cone violation, original primal residual and gap below $\epsilon$,
  but allows original dual residual below $2\epsilon^{1/3}$. At
  $10^{-6}$ this is **0.02**. These tests do not certify original-model
  stationarity at $10^{-6}$. Preserve the native outcome and report the
  independent original-model test at the requested tolerance.
- **Homogeneous price reconstruction.** A signed zero-side inequality
  with nonnegative surviving terms forces them all to zero. The
  [device recovery](solver/src/lp/corrections/homogeneous_prices.cuh)
  builds layers, propagates required prices backward and rounds parent
  magnitudes upward to short significands to reduce loss of small
  contributions. Work is $O(dL_A)$ for $d$ layers. It is a repair for
  extreme dual residuals above $10^8$. Keep a new price only after a full
  check, a reduction by more than a factor of a million, preserved
  primal and gap tests, legal signs and negligible dual-objective change.
  Even that improvement can leave a large absolute error. Otherwise keep
  the original price and report its actual residual.

## 4. Original-model LP certificates

These are the 22 alternatives in [dispatch order](solver/src/lp/dispatch/structured.cuh).
They are sufficient ways to obtain a candidate. None is required for a
general LP. The controller filters unsupported offset layouts, invalid
dimensions and excessive work early. Objective support counts are device
reductions. A budget or size test can skip a method but cannot establish
optimality. Recognition uses the actual matrix, costs, intervals and
incidence. An ordering assumption can cause a missed opportunity.

For every entry, restore $x,y,z$ in the *unreduced* ordering. Apply
[device validation](solver/src/lp/presolve/row_sparsify_device.cu)
including primal, dual, gap, cone and complementarity tests. The local
acceptance tolerance is at most the requested tolerance. Many families
use $\min(5\cdot10^{-7},\epsilon/2)$ or tighter. A failure to recognize,
insufficient storage, a numerical failure, expiry or a failed full check
declines the proposal. The controller can try another route or ordinary
presolve. The projected, smoothed or restricted problem by itself never
authorizes a terminal LP result. A zero outer iteration count still
includes all this internal work.

### Reusable derivations

**Bounds and Newton systems.** Write an equality model as $Bx=b$, with
activities for ranged rows. For a lower distance $s=x-l>0$ and positive
price $p$ use $s_j p_j=\mu$. For an upper distance $u-x$ use price
magnitude $q$. Linearizing these products and eliminating their price
increments yields positive diagonal curvature
$H_{jj}=p_j/(x_j-l_j)+q_j/(u_j-x_j)$, omitting absent bounds.
Up to right-hand-side sign conventions,

$$
H\Delta x-B^\top\Delta y=r_d,\quad B\Delta x=r_p,\qquad
(BH^{-1}B^\top)\Delta y=r_p-BH^{-1}r_d.
$$

Free directions need a separate block or a regularized solve. Predictor
and centering/correction directions can share a factor. A fraction of
the admissible step keeps distances positive. Scaling, pivot checks and
refinement control roundoff. Regularization changes a step, so check the
unregularized equations. A dense $h$-square factor costs $O(h^3)$ work
and $O(h^2)$ memory. Forming a normal matrix with column degrees $d_j$
costs up to $O(\sum_j d_j^2)$. For sparse elimination with filled
column lengths $f_j$ the corresponding orders are
$O(\sum_j f_j^2)$ work and $O(\sum_j f_j)$ storage. These terms apply
per refactorization to the methods below. A failed pivot or exhausted
step budget is a decline.

**Pricing.** With nonnegative variables, a solved support must also have
$c_j-a_j^\top y\ge0$ on every omitted lower-bound column. The upper-bound
test reverses the sign. An omitted inequality must hold at the proposed
primal point. Exchange methods add violations, re-solve and reprice the
complete model. A compact support reduces the factorization cost. Each
full separation still costs $O(L_A)$.

**Entropy and path prices.** For a source with feasible paths $p$,
resource use $g_p$ and length $c_p$, put $E_p=c_p+\lambda^\top g_p$.
Adding $\tau\sum_p w_p\log w_p$ on the probability simplex gives
$w_p=\exp(-E_p/\tau)/Z$ by stationarity. Then

$$
\nabla_\lambda(-\tau\log Z)=\mathbb E[g],\qquad
\nabla^2_\lambda(-\tau\log Z)=-\operatorname{Cov}(g)/\tau .
$$

Sum the moments over independent demands, subtract capacities and solve
on the allowed price coordinates. This explains the projected Newton
and temperature continuation steps. Centering by shortest labels avoids
direct exponentiation of long distances. Smoothing is temporary. Use
the original LP and unsmoothed prices for acceptance.

### Local losses, marginals and scalar prices

1. **[Boxed least absolute deviations](solver/src/lp/structured/absolute/).**
   Paired residual variables and a common unpriced cap encode
   $\sum_i w_i|a_i^\top u-b_i|$ on a box. Use
   $w|r|=\max_{0\le p\le1}w(2p-1)r$. Start at a least-squares origin,
   center the slopes, solve weighted bounded steps and repair prices
   against the true data. Singular coordinates affect the step only.
   Compensated residuals and QR on stacked weighted and box rows protect
   small differences. For $a$ observations and $h$ parameters, dense
   GPU work is $O(ah^2+h^3)$ with $O(ah+h^2)$ storage. Reject unmatched
   rows, caps, unstable factors or an unsuccessful original lift.

2. **[Bounded hinge regression](solver/src/lp/structured/hinge/).**
   Identify a bounded predictor and convex piecewise-linear losses.
   Each knot uses $w[r-t]_+=\max_{0\le s\le w}s(r-t)$. Eliminate
   slopes from the Newton system, accumulating one positive weight per
   observation. Store distances to both endpoints before subtracting
   the displacement. GPU work adds the number of knots to the preceding
   dense estimate. Verify link ownership, interval signs, primal and
   slope steps and unregularized stationarity before lifting.

3. **[Marginal identities](solver/src/lp/structured/marginals/newton.cuh).**
   Opposite columns with equal cost code $h=h^+-h^-$ and
   $w(h^++h^-)\ge w|h|$, with equality for the positive and negative
   parts. Build homogeneous parent sums in dependency order. Reduce to
   leaf coordinates, combine identical supports and solve the resulting
   interval-slope barrier problem. Allocate subgradients proportionally
   and assign endpoint excess only where attainable. Device level sweeps
   and sorted supports precede a dense leaf factor. Cost depends on
   expanded incidence and leaf dimension. Decline cycles, oversized
   expansions or inconsistent unused identities.

4. **[Boundary](solver/src/lp/structured/grid_control/).**
   Recognize a rectangular five-point Laplacian and affine boundary
   controls with a common minimax epigraph. For $Ku=f+Gv$ eliminate
   the interior using $u=K^{-1}f+K^{-1}Gv$. Apply the adjoint inverse
   to lift prices. Transverse modes and tridiagonal LDL solves give GPU
   response columns. Exchange violated cuts, eliminating small grouped
   epigraphs with weighted differences to avoid cancellation. For $h$
   controls and $a$ retained cuts, response storage can grow as
   $O(ah)$ and a dense update as $O(ah^2+h^3)$ in addition to the grid
   transforms. Check every neighbor and ghost link. Retry on the full
   cut set when needed and decline if the original verification fails.

5. **[Marginal epigraph](solver/src/lp/structured/marginals/band.cuh).**
   A small positive objective support prices a sum of weighted infinity
   norms. Interval propagation through signed marginal identities gives
   a lower bound $t_k\ge\max_i\operatorname{dist}(0,I_{ki})$ for each
   epigraph. Attempt simultaneous feasibility there with reflected steps.
   GPU bound sweeps and each sparse pair cost $O(L_A)$ with linear
   storage. Lower bounds must have consistent lifted prices. Empty
   intervals, unsupported dependence or infeasibility of the joint
   proposal decline the route.

6. **[Box segment](solver/src/lp/structured/pricing/box_line.cuh).**
   For a finite box, minimize each linear term at its appropriate
   endpoint. Choose a direction $d$ on zero-cost coordinates and
   intersect $0\le t\le1$ with every interval
   $L_i\le a_i^\top(x_0+td)\le U_i$. Parallel cuts compute the extreme
   endpoints in $O(L_A)$ work. Test an interior representative with
   $y=0,z=c$. Nonfinite data, inconsistent constant rows or an empty
   segment cause a decline. Other points on the face may still exist.

7. **[Shared budget](solver/src/lp/structured/pricing/shared_budget.cuh).**
   A common level and nonnegative allocations share resource budgets.
   A local equality $u_k-a_j+s_i=b_i$ needs $a_j\ge(u_k-b_i)_+$.
   Use the tightest common level, parallel maxima for required allocations
   and a binding local row for each marginal price. Balance resource
   rents against the common cost. An unpriced null direction can fill
   a bounded slack. Work and storage are linear in the incidence.
   Require finite nonnegative comparisons, valid slack ownership and
   affordable price floors. Recheck every dependent slack.

8. **[Assignment price](solver/src/lp/structured/pricing/assignment_price.cuh).**
   For fractional assignments with a priced scenario epigraph, split
   bins into two classes. With cheapest costs $a_i,b_i$ and congested
   volume $V$, maximize
   $\sum_i\min(a_i,b_i+\theta)-V\theta$ over $\theta\ge0$.
   Its slope changes at $a_i-b_i$. Device selection determines a
   breakpoint. Split exact or near ties fractionally and distribute
   flows among minimizing bins. Scans plus ordering $a$ choices cost
   at most $O(L_A+a\log a)$ for comparison sorting. A common price
   may fail for individual bins or other scenarios. The full check
   uses a threshold no larger than $10^{-9}$.

9. **[Packing moment](solver/src/lp/structured/pricing/packing_moment.cuh).**
   Each edge belongs to two capacity sets. Total mass saturating the
   summed bound makes every packing row tight. If
   $\sum x_j=1,\sum f_jx_j\le1$ then
   $\ell-1\le\sum(\ell-f_j)_+x_j$. Substitute
   $x_j\le\min(1,t/c_j)$ on priced edges to bound the epigraph.
   Parallel local threshold evaluation chooses a supporting moment.
   Solve for a compatible distribution with a damped GPU Newton system.
   Work includes tested local thresholds times row lengths and the
   factor for the compact price system. Guard small divisors and trial
   descent. The construction can ignore additional rows only until
   the mandatory full-model check.

### Order, covers and networks

10. **[Order with side constraints](solver/src/lp/structured/pricing/order_ideal.cuh).**
    On a unit box, arcs $x_i\le x_j$ define an order polytope with a
    few additional budget rows. Reflected steps suggest nearly equal
    coordinates. Contract a forest of these links and solve the small
    restricted dictionary from the zero/slack basis. Resource prices
    shift the linear costs. A flow over the tight order arcs must
    balance these costs and endpoint normals. A violated cut splits
    a proposed equality. Device graph sweeps cost linear work per
    pass, plus a dense dictionary update per pivot and residual-flow
    searches. A stalled split, unstable pivot or infeasible expanded
    flow rejects the proposal.

11. **[Three-incidence projection](solver/src/lp/structured/covering/three_incidence.cuh).**
    Normalize row signs on equality systems with three unit incidences
    per column. A transpose product is then a sum of three signed
    prices. Project a scaled pilot, restrict moving coordinates and
    run reflected epochs. Restore physical units and polish the
    largest remaining coordinate defects. GPU work and storage are
    linear in active incidence per pair. Full pricing and the final
    original-coordinate test include all columns. Reject incompatible
    signs, bounds or unsupported degree patterns.

12. **[Unit cover](solver/src/lp/structured/covering/).**
    For positive unit covers $Ax\ge b,\ x\ge0$ the unbounded-above
    version has prices $y\ge0,\ A^\top y\le c$. Use a cold exponential
    predictor and diagonal first-order steps to identify columns near
    equality. Reopen complementary pairs while preserving their signed
    displacement, computing the small coordinate from the product.
    Solve a restricted interior system, exchange columns and reprice
    every original column, including its actual bounds. Each device
    exchange costs a full scan plus sparse symbolic and numerical work
    on the selected support. Discard a factor pattern when support
    changes. Use only on sufficiently wide models with a manageable
    row factor.

13. **[Scenario network](solver/src/lp/structured/scenarios/).**
    Recognize chains of nearly common decisions with two-stage flow
    recourse. A purchase, shipment, relay and delivery path saves a
    shortage penalty. Use the minimum demand over scenarios as common
    capacity. Solve the proposed network by residual-arc label
    correction and augmentation on the GPU. Split purchase rents
    over scenarios and propagate suffix rents through the true
    increment bounds. A common delivery is only a feasible proposal.
    Recheck every scenario. Each label sweep scans the residual graph
    and each bounded parent walk is at most linear in the vertices.
    Strict improvement avoids roundoff cycles. Decline an invalid
    chain or inconsistent allocation of rents.

14. **[Linked flows](solver/src/lp/structured/linked_flows/).**
    Project coupled acyclic unit flows onto primary paths and observed
    arcs. An unmarked reachability closure cannot export more mass than
    its available inflow. Enumerate distinct closure cuts and apply the
    path-to-observation and closure-difference operators separately.
    Reflected pricing selects a restricted Newton system. Reprice against
    all paths and cuts, preserving positive entries. Recover actual
    shipments by residual transportation and signed potentials from
    the closures. Clamp one-ulp bound excursions before testing.
    Device work scales with the enumerated path and cut incidence, the
    restricted factor and augmentation sweeps. These lists can grow
    combinatorially. Cycles, capacity limits, exhausted exchange rounds
    or an unsuccessful transport lift cause a decline.

15. **[Separable paths](solver/src/lp/structured/paths/).**
    Independent source-to-sink DAGs share a small number $h$ of resource
    rows. Verify layers and unique entry/exit conditions. Pack arcs once.
    Prefix and suffix partitions give edge marginals and conditional
    moments without listing all paths. Project resource prices and solve
    the covariance equations on their active set. Use an inverse-temperature
    predictor subject to the same price constraints. Recompute actual
    flow, shortest-label prices and bound slacks. GPU moment propagation
    can cost $O(eh^2)$ per pass on $e$ arcs plus $O(h^3)$ for dense
    price steps. Tiling limits temporary storage. Decline cycles, bad
    conditioning, underflow that invalidates a partition or a failed
    unsmoothed lift.

16. **[Shared walks](solver/src/lp/structured/shared_walks/).**
    A unit-cost center covers one to four zero-cost leaves. A walk
    crossing a gate uses the associated paid capacity. Infer directions
    from source and ground reachability. Compute conditional remaining
    gate usage and ordered second moments, centering separately per
    demand. GPU products contract the moments and a small price system
    adjusts capacities. A pass costs up to quadratic work in the number
    of gate coordinates per expanded transition, plus the price factor.
    Integral distance ticks protect the lift from accumulated rounding
    subject to a path-length guard. Ambiguous directions decline.
    Recheck discarded arcs and duplicate layers.

17. **[Paired flows](solver/src/lp/structured/paired_flows/).**
    Require two compatible non-ground components and injective shared
    edge identifications. For a paid edge $e$, the restricted LP uses
    $0\le f_{ke}\le u_e$ for each commodity, conservation, resource
    bounds and cost $\sum_e u_e$. Split nonnegative lengths among the
    commodities. Shortest-path lower bounds and attainable detours
    define a corridor. Fit prices by projected limited-memory updates
    on the device and enlarge the corridor when separation requires it.
    A saddle pilot proposes arc support for fractional interior solves.
    Reprice the full graph and lift signed flows back to original arcs.
    Rounded prices guide selection only. Work and memory depend on the
    number of attainable states and actions, the pricing sweeps and
    sparse support fill. Discard curvature pairs with inadequate sign.
    Bound the expansion and refuse unresolved exclusions.

    For temperature $T>0$, let $q_{ia}$ be the detour cost of action
    $a$ at state $i$ plus its resource prices and child values. The
    smoothed minimum $V_i=-T\log\sum_a\exp(-q_{ia}/T)$ has derivative
    $p_{ia}=\exp((V_i-q_{ia})/T)$ with respect to $q_{ia}$. Subtract
    the smallest action cost before exponentiating to avoid overflow.
    A terminal state has value zero. The smooth dual value is the base
    cost plus the root values minus the sum of prices. The projected
    update uses the gradient of its **negative**. Root mass is one.
    The chain rule sends $w_{ia}=m_i p_{ia}$ to the selected child and,
    for a split, the same weight to its sibling. The gradient entry is
    $1-\sum_{(i,a)\in I_r}w_{ia}$, where $I_r$ lists each use of
    resource $r$. Concurrent FP64 additions in these sums can move a
    nearly zero derivative across the free-set boundary.

    Let $d$ denote the minimum remaining integer cost, $M$ the terminal
    subset, $b$ the component budget and $\ell$ the detour already used.
    The layer is $d+|M|-1+b-\ell$. A unit edge reduces it by one. A split
    reduces it for each child by its sibling's remaining cost plus the
    sibling's nonzero subset size. Each child therefore reads contributions
    from strictly higher layers in the reverse pass.
    Number rows, commodities and outgoing actions in input order.
    Sort states within each layer by subset state and slack. Build a
    reverse list of transitions per destination once per layout and
    sum in fixed order, using one warp per resource. Clear transition
    weights before every evaluation, including zero-probability actions.
    For $S$ states, $P$ actions and $R$ resources the reverse lists use
    $O(S+P+R)$ memory and at most $3P$ entries. The adjoint remains a
    single backward pass. Ordering the pricing sums does not guarantee
    identical later sparse factorizations or bitwise identical points.
    Test the full capacity vector and original certificate on every solve.

### Newton reductions

The [five controllers](solver/src/lp/structured/newton/certificates.cuh)
check work envelopes and periodically evaluate a lifted candidate.
They use the common Newton derivation above, with different elimination
orders. Each uses a fresh working model or independent state. A damaged
factor, infeasible lift or expired budget leaves the original input.

18. **[Equitable](solver/src/lp/structured/newton/equitable.cuh).**
    Alternate row and column refinement. Let $R,D$ be class indicator
    matrices. Check both $AD=R\widehat A$ and
    $A^\top R=D\widehat B$, with compatible costs and bounds.
    Thus a class-constant primal and price lift can reproduce row
    activities and stationarity, with class multiplicities in the
    objective and dual. Verify sums exactly in a safe integral range.
    Hashes propose classes only. GPU refinement requires sparse scans
    and grouping per pass. A small quotient supports a dense factor.
    Undo admissible singleton eliminations and test the entire lift.

19. **[Block border](solver/src/lp/structured/newton/border_layout.cuh).**
    For wide nonnegative equality LPs with local blocks and a small
    border, permute local equations together. Eliminating local normals
    $H_i$ leaves $S=H_b-\sum_i B_i^\top H_i^{-1}B_i$ with appropriate
    signs for link variables. Use unweighted least-squares estimates
    for a start, then recompute the barrier metric. Batched FP64
    Cholesky on local blocks of size $d_i$ and a border of size $h$
    costs $O(\sum_i(d_i^3+d_i^2h+d_ih^2)+h^3)$ per factorization.
    Warp and block packing handle long rows. Decline excessive spans
    or unstable pivots.

20. **[Sparse batches](solver/src/lp/structured/newton/forest_sparse.cuh).**
    Use exact zero-face implications on an owned copy of a bounded
    model. Eliminate independent low-degree normal pivots in parallel.
    Each pivot $p$ updates its neighbors by
    $H_{ij}\leftarrow H_{ij}-H_{ip}H_{pj}/H_{pp}$. Retain all fill.
    A sparse or dense trailing system finishes the solve. The filled
    lengths determine work and storage. The device ordering limits
    clique growth. Lift exposing-row prices in reverse and test every
    original row. Reject inadequate pivots or excessive fill.

21. **[Equality rays](solver/src/lp/structured/newton/ray_newton.cuh).**
    For a wide equality LP with rays and free lines, a ray has a
    one-sided complementarity pair while a free line must have zero
    bound price. Normalize the working system, eliminate the positive
    diagonal terms, use sparse factors and control both primal and
    dual residual scales. The factor pattern and fill dominate GPU
    storage and work. A free direction cannot be made into a permanent
    positive ray by regularization. Restore its actual sign domain
    before acceptance.

22. **[Signed row Newton](solver/src/lp/structured/newton/short_newton.cuh).**
    For eligible short signed rows prune exact redundancies on a copy,
    retain the original row map and use a column-space Newton system.
    A row of width $d_i$ contributes up to $d_i^2$ products to a
    normal matrix. GPU sparse assembly and factorization are profitable
    only with controlled fill. Restore row orientation and any omitted
    zero prices. Scaling and pivot safeguards control the step. The
    original signs and omitted rows remain part of the full test.

## 5. General LP, QP and QCQP engine

For v0.09 see the [quadratic maps](solver/docs/METHODS.md#1-convex-qp-and-the-range-of-q),
[conic HPR](solver/docs/METHODS.md#2-a-metric-hpr-map-for-conic-problems)
and [matrix-free continuation](solver/docs/METHODS.md#3-matrix-free-continuation-and-convergence).

### Convex quadratic rows

For a row $\|Fx\|_2^2\le b-a^\top x=t$, the Lorentz condition
$\|(2Fx,t-1)\|_2\le t+1$ is equivalent to the original inequality.
Squaring the cone inequality gives $\|Fx\|_2^2\le t$, which implies
$t\ge0$. Conversely, any feasible quadratic row has $t+1>0$ and
satisfies the cone inequality. The [MPS reader](solver/README.md#model-support)
accepts diagonal quadratic rows. The [lifting implementation](solver/src/qp/lifting/)
constructs the cone representation used in the unified KKT test.

### HPR and the four explicit maps

Let $N_Q$ be the Hessian nonzero count. Each sparse step takes
$O(L_A+N_Q)$ work and model storage plus a constant number of vectors.
All use device products, projections and Halpern anchoring. An isolated
row or column needs a positive step floor. Cone projection uses a common
weight on the block, with a parallel scaled sum of squares on long tails.

- **General map.** Replace the LP column step by
  $d=x-D^{-1}(Qx+c-A^\top y)$. Choose $D$ and $S$ by positive
  row and column sums so the block metric with diagonal blocks
  $D-Q,S^{-1}$ and coupling $A$ is positive definite. The weighted
  product bound in section 2 extends to the off-diagonal terms of
  $Q$ with the upstream safety margin. Six equilibration passes,
  segmented restarts and a clipped residual ratio give the automatic
  policy. A correction can use a shorter, unit-weight start.
- **D1.** The dual split uses $A^\top y-Qw+z=c$ with $w$ in the
  range of $Q$. Project the box first, reflect the resulting primal
  point and update the joint row/range block using a diagonal
  majorant. The bound $\|p-q\|^2\le2\|p\|^2+2\|q\|^2$ decouples
  the two updates. Test $Qw=Qx$, allowing a singular Hessian.
- **D2.** Update the row block first with a majorant for
  $\sigma AA^\top$. Reflect the primal multiplier, then update
  $w,z$ with separate majorants for the range and box terms.
  Upward-rounded row sums bound the operator norms.
- **D2 with symmetric Gauss–Seidel.** A forward range step, box
  step and return range step account for cross-coupling. Apply
  $Q$ repeatedly without storing $Q^2$. When $Q=0$ omit the range
  buffer. Preserve the complete internal shadow at a restart.
- **P1.** Use a primal slack $s=Ax$ and majorize the smooth Hessian
  by $\rho I\succeq Q+\sigma A^\top A$. A box projection, multiplier
  update and damped projection of $s$ onto the row set supply a
  reflected step. Derive the output prices from the projection
  differences. The reflected multiplier stays internal.

Explicit maps use their own state and penalty. The [controller](solver/src/qp/solve.cu)
selects an initial route and keeps a common time and iteration budget.
Some models admit [structured corrections](solver/src/qp/corrections/structured/).
A declined trial leaves a continuation path for HPR. The
[verification routines](solver/src/qp/verification/) check recovered candidates
against the [relative stopping rule](solver/docs/METHODS.md#relative-stopping-rule).

For an elimination $x=x_0+Pv$, the reduced Hessian is $P^\top QP$ and
the linear term is $P^\top(Qx_0+c)$. After solving the smaller system,
reconstruct the eliminated variables and their adjoints before evaluating
the residual. The [conic bridge](solver/src/qp/conic_bridge/qp.cu) makes
the conic kernels available to quadratic models.

## 6. Interpretation and extension

A support estimate, rank truncation, temperature schedule or graph
contraction can improve a particular workload. They carry no universal
performance or convergence guarantee. For an extension, check the
recognizer on permuted input and on a nearby invalid structure, test the
lift separately, and verify actual full-model output. Keep numerical
parameters, test fixtures and model identifiers out of selection logic
except for documented mathematical and resource controls. See
[build and testing](BUILD.md) and [benchmark interpretation](BENCHMARK.md).
