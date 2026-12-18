# General QP and cone algorithms in iHPR v0.09

All default paths use Halpern-accelerated Peaceman–Rachford splitting (HPR). The GPU evaluates the numerical maps and the acceptance tests. The host reads inputs, constructs symbolic index sets, manages CUDA calls and schedules restarts. A factorization can apply an HPR resolvent or a bounded local correction. The MPS driver records which method finished. Both interfaces share a bounded predictor–corrector trial for short cones. CBF can disable it with `hpr-pure`.

## 1. Convex QP and the range of Q

Use the sign convention
\[
  \min_{x\in P}\ \tfrac12x^\top Qx+c^\top x,\quad Ax\in K,\quad
  A^\top y+z-Qx=c,\quad -y\in N_K(Ax),\quad -z\in N_P(x).
\]
Here \(P\) is a box, \(K\) is a product of intervals and translated cones, and \(Q\) is symmetric positive semidefinite. The restricted Wolfe dual has \(w\in W=\operatorname{Range}(Q)\) and \(A^\top y+z-Qw=c\). In D1 the blocks are \(z\mid(y,w)\). In D2 they are \(y\mid(w,z)\). The shadow approach follows [HPR-QP, Section 2 and Algorithm 3](https://arxiv.org/pdf/2507.02470#page=8) and the splitting framework in [Recent Developments, Sections 3–4](https://arxiv.org/pdf/2611.01887#page=5).

### Joint and symmetric proximal terms

With scalar penalty \(\sigma\), let \(B=A\) and \(h=y\) for the D1 second block, and \(B=I\) and \(h=z\) for D2. Its smooth curvature is
\[
 \langle d_w,Qd_w\rangle+\sigma\|Qd_w-B^\top d_h\|^2
 \le (1+2\sigma L)\langle d_w,Qd_w\rangle+2\sigma\|B^\top d_h\|^2,
 \quad L\ge\lambda_{\max}(Q).
\]
This follows from Young's inequality and \(Q^2\preceq LQ\). The joint proximal term is the difference of this block majorizer and the coupled Hessian. Thus \(H=(1+2\sigma L)Q\) on W. The equation \(H\Delta=Qr\) only needs the representative \(r/(1+2\sigma L)\). Projecting it onto W solves the restricted equation. Any discarded nullspace component leaves all subsequent Q images unchanged. Linear reflection and averaging preserve this equivalence. If \(Q=0\) the solver omits w.

For the symmetric w–h–w sweep, first majorize the w block alone. The extra term is \(\sigma Q(LI-Q)\), so \(H=(1+\sigma L)Q\). Eliminating the first w update adds \(\sigma^2 BQH_W^{-1}QB^\top\) to the central proximal term \(C-\sigma BB^\top\). Their **sum** must be positive semidefinite. This permits a smaller C. Here \(H_W^{-1}\) denotes the inverse restricted to W. No basis of W, squared Hessian or inverse of Q is formed. The primal slack map P1 has no Wolfe variable.

### Scaled D1 and exact isolated coordinates

Define \(q_j=\sum_k|Q_{jk}|\), \(s_j=\sum_i|A_{ij}|\) and \(D_j=\sigma/\max(q_j,s_j)\), using \(\sigma\) for a zero denominator. Work with \(x=D^{1/2}\hat x,\ w=D^{1/2}\hat w\), \(\hat Q=D^{1/2}QD^{1/2}\) and \(\hat A=AD^{1/2}\). The range restriction is on \(\hat Q\). A positive isolated diagonal entry is a reducing subspace. Other coupled columns share a bound. In original units use
\[
 \beta_j=1+D_jQ_{jj}\quad\text{on an isolated coordinate},\qquad
 \beta_j=1+\max_{k\ \text{coupled}} D_kq_k\quad\text{on the remaining block}.
\]
Indeed \(Q\preceq\operatorname{diag}(q)\) by symmetry. On an isolated coordinate the effective weight after eliminating w is exactly \(d'_j=D_j/(1+D_jQ_{jj})\). Use \(d'_j=D_j\) on the other coordinates, which drops a positive correction. Cauchy–Schwarz gives
\[
 v^\top A\operatorname{diag}(d')A^\top v
 \le\sum_i v_i^2\sum_j|A_{ij}|\,d'_j s_j.
\]
Use 1.05 times this row bound for \(C_i\), taking the maximum on each cone and replacing a zero bound by one. The scalar metric on each cone preserves Euclidean projection. Multiplication and division of diagonal quantities below are componentwise. A sweep in original units is
\[
 t=x+D(A^\top y-Qw-c),\quad \bar x=\Pi_P(t),\quad \bar z=D^{-1}(\bar x-t),
\]
\[
 v=2\bar x-x,\quad \Delta=(v-w)/\beta,\quad a=A(v-DQ\Delta)-Cy,
\quad \bar y=C^{-1}(\Pi_K(a)-a),\qquad
 \bar w=w+\Delta+D A^\top(\bar y-y)/\beta .
\]
Apply \(U^{k+1}=[U^0+(k+1)(2\bar U^k-U^k)]/(k+2)\). The final shadow anchors the next segment. Automatic D1 uses segments of 32, 64 or 256 steps and checks progress at powers of two. Explicit study maps use 64. D2 reverses the outer price and bound roles and uses the box projection at the center.

When Q is diagonal set \(L_j=1/\beta_j\) and store \(r=w-LDA^\top y\). Then \(A^\top y-Qw=LA^\top y-Qr\), \(\bar r=r+L(v-w)\), and \(v-DQ\Delta=Lv+(I-L)w\). The change of state is linear, so anchoring commutes with it. For interval rows the update takes two GPU launches. General coupled systems retain both Q actions. See [maps.cu](../src/qp/hpr/maps.cu).

## 2. A metric HPR map for conic problems

After converting a maximization objective to minimization, write \(x\in X,\ Ax+b\in K\) and minimize \(c^\top x+c_0\). Let
\[
 C=X\times K^*,\quad u=(x,y),\quad v=(z,s),\quad
 M=\begin{bmatrix}Q&-A^\top\\A&0\end{bmatrix},\quad q=(c,b).
\]
The affine graph \(v=Mu+q\) and cone complementarity \(u\in C,\ v\in C^*,\ u^\top v=0\) characterize a solution. CBF uses \(Q=0\). MPS uses Q directly and introduces the finite bound and interval normals as cone rows. A convex row \(a^\top x+x^\top D x+b\le0\) with diagonal \(D\succeq0\) gives the Lorentz constraint \((t+1,t-1,2\sqrt D x)\in\mathcal L\) for \(t=-a^\top x-b\). Its multiplier in the original inequality is the sum of the first two cone multipliers. Each quadratic constraint may involve variables used by other constraints.

### Reflection order

Let L be a symmetric positive definite cone automorphism, \(R=L^2\). The affine resolvent in scaled coordinates \(h=Lu+L^{-1}v\) has value \(Lw\), where
\[
 (M+R)\Delta=v-q-Mu,\qquad w=u+\Delta .
\]
Indeed \((M+R)w=Lh-q\). Reflect to \(z'=Lu-L^{-1}v+2L\Delta\), split by Moreau decomposition
\[
 L\tilde u=\Pi_C(z'),\qquad L^{-1}\tilde v=\Pi_{C^*}(-z')
\]
and reflect again to \(T h=L\tilde u+L^{-1}\tilde v\). The affine-first CBF map averages both components with the epoch anchor. Their sum represents the exact Halpern iterate although the pair need not remain complementary between projections. Test the final affine shadow and periodically the cone-side pair. When primal and gap tests pass and dual cone membership fails, the minimum-distance slack \(\Pi_{X^*}(c-A^\top y)\) is another candidate. Its full original KKT residual is always recomputed.

The QP metric phase uses the reverse reflector order. Store the signed state \(z'=Lu-L^{-1}v\) for a complementary pair. Its two-reflector image is \(z'+2L\Delta\). Apply the anchored update to that state before Moreau projection. These choices of order are implemented in [scaling.cuh](../src/conic/scaling/scaling.cuh).

### Geometry and linear algebra

For each Lorentz block measure the two spectral coordinates \(t_\pm=a_0\pm\|a_{\rm tail}\|\) of the scaled difference \(a=u-v\) in the current reciprocal units. The directional factors are
\[
 l(t)=\min\{D_{\max},(\sqrt{1+b^2}+b)^\alpha\}^{-\operatorname{sign}(t)},\qquad b=|t|/(2\epsilon).
\]
Here \(\epsilon\) is the RMS affine defect in those units with floor \(10^{-14}\). The transverse factor is \(\sqrt{l(t_+)l(t_-)}\). These eigenvalues give a Lorentz automorphism and allow one direct solve per HPR step. CBF uses exponent 3/4, clip \(10^4\), and free-axis metric weights \(10^{-4}\) and \(10^{-8}\) before reciprocal balancing. The QP phase starts with exponent one, clip \(10^6\) and both weights \(10^{-10}\).

Each epoch reuses its factorization for two or three steps. Anchor weights are \(m/(m+k+1)\), starting at \(k=0\), with \(m=1\) for two steps and \(1/2\) for three. CBF changes epoch length on a KKT plateau. A single bounded restart exchanges the free-axis weights for CBF or dampens the QP metric. The graph stays fixed.

After a row sign change the linear system is symmetric. A Lorentz metric block is \(d(I+2ff^\top-2ee^\top)\), where e is the unit cone axis and f its transformed unit direction. Ordinary cones use one auxiliary scalar for the outer product. The rotated axis \((1,1,0,\ldots)/\sqrt2\) uses two signed auxiliaries in the sparse path to preserve nonzero diagonal entries. Small independent interiors are eliminated into a sparse Schur complement. Otherwise cuDSS acts on the full sparse system. A bounded dense interface with small disconnected interiors instead uses one triangle of \(C_0-EB^{-1}E^\top\) and a pivoted LU factorization. The solver checks the recovered solution in the original model.

A single Lorentz cone intersected with an affine subspace also admits a QR coordinate change. When \(A^\top=U\begin{bmatrix}R_0\\0\end{bmatrix}\), the first transformed coordinates are fixed by a triangular solve. Remove the cost component in the range of \(A^\top\), which is constant on that affine subspace. HPR alternates the cone reflection with the translated affine reflection. Recover the multiplier by triangular solution and verify before accepting. A failed section test leaves the general HPR paths available.

### Quadratic rows and small HPR systems

Write a row as \(F(x)=b+a^\top x+\tfrac12x^\top D x\) using the **Hessian** \(D\) of the row. At an epoch anchor \(x_c\), let \(d=x-x_c\), \(t=F(x_c)+G^\top d\) and \(G=a+Dx_c\). For any \(\beta>0\),

\[
 F(x)\le 0 \quad\Longleftrightarrow\quad
 (\beta-t,-\beta-t,\sqrt{2\beta}\,D^{1/2}d)\in\mathcal L .
\]

Squaring the cone inequality cancels \(t^2\) and the remaining inequality implies \(\beta-t>0\). Using the scalar metric \(2I/\rho\) on this dual block adds \(\mu D+\rho GG^\top\) to the primal Schur operator, with \(\mu=\rho\beta\). This handles overlapping row supports. Dense and small resource systems share [the recentering and recovery code](../src/qp/corrections/structured/resource.cuh). The lift can change between epochs. Recovery converts prices back to the original row units and reconstructs both cone heads and every tail entry.

The general sparse metric uses [a different elimination of the original lift](../src/conic/linear/schur.cuh). Set \(S=\operatorname{diag}(-1,1,\ldots,1)\). A Lorentz metric \(H=\delta(S+2ff^\top)\) with \(f^\top Sf=-1\) satisfies \(H^{-1}=(S+2gg^\top)/\delta\), \(g=-Sf\). The repeated head rows of its coefficient matrix \(B\) cancel in \(B^\top SB\). A diagonal quadratic row therefore contributes a diagonal update and one rank-one term involving \(B^\top g\). A pair of finite scalar sides with weights \(d_1,d_2\) similarly needs only one price with effective weight \(d_1d_2/(d_1+d_2)\). The original directions are recovered after the solve. The [shared backend](../src/conic/linear/eliminate.cuh) uses independent elimination levels on narrow graphs and sparse factorization otherwise. Small disjoint interiors may be eliminated before factoring an unlifted Newton system.

### What can be reduced

The following tests only authorize an attempt. A cost or storage guard, a missing pivot, a graph mismatch, a numerical failure or a failed original check can send the solve back to full-space HPR. The reduced methods use bounded epochs. The typical box epoch has two anchor weights \(2/3,1/4\). For a diagonal metric \(P>0\), use the signed coordinate \(x-P^{-1}z\), where \(-z\) is a normal. With affine resolvent displacement \(\Delta\), the reflected image adds \(2\Delta\) to that coordinate. Anchor it, project onto the box, and recover the new reaction by subtraction in the metric. See [the common interval step](../src/qp/hpr/interval_hpr.cuh).

- **Affine equalities.** The [equality graph](../src/qp/corrections/structured/aggregate.cuh) requires positive diagonal objective weights and an acyclic assignment of eliminated variables. Substitute \(x=h+Tv\). Retain every unassigned equation and enforce all box restrictions in the original coordinates. HPR solves a Gram system in \(v\), then lifts the prices in reverse order. A bound on the number of paths and pairs limits fill.
- **Dynamic equalities.** A verified banded two-layer pencil with forcing gives a terminal map \(x_T=h+Wu\). A terminal weight \(Q_T\) and control weight \(R\) give the Hessian \(R+W^\top Q_T W\). The [line solver](../src/qp/corrections/control.cu) uses forward and transpose propagation. A [rectangular space-time solver](../src/qp/corrections/structured/time_trace.cuh) diagonalizes a transverse operator and handles observed state bounds by retaining the graph \(w=Lu\). Its inner solve uses conjugate gradients with a bounded dense fallback. A discarded state bound can never bypass the original residuals.
- **Separable stationary equalities.** A rectangular Kronecker sum and separable tracking weights allow spectral propagation. [The field solver](../src/qp/corrections/structured/field.cuh) retains additional violated state bounds in a small Schur complement. A candidate from this relaxation must satisfy the complete model, including the omitted inequalities.
- **Monotone inequalities.** [The network solver](../src/qp/corrections/structured/network.cuh) looks for free, cost-free variables \(s\) with one negative incidence per variable and distinct pivot rows. The selected inequalities have the form \((D_0-N)s\ge g(x)\), with \(D_0>0\) diagonal, \(N\ge0\), and acyclic dependencies. Since \(L=(D_0-N)^{-1}\ge0\), the least feasible choice \(s=Lg(x)\) suffices for the other inequalities \(Bs+r(x)\le0\), where \(B\ge0\). Their multipliers \(\lambda\) induce pivot prices \(L^\top B^\top\lambda\). This reduction needs at most 16 residual resource rows. The controls retain their bounds.
- **Dense systems.** Small enough dense systems retain \(x\), the intervals on \(Ax\), and the quadratic row lifts above. [Dense HPR](../src/qp/corrections/dense_qp.cuh) uses two Cholesky solves with triangular products. Its normal-map trial uses those same factors after at least four HPR steps. A backtracking search requires a decrease in a weighted squared residual. Failure to find a step returns to HPR.

### Reduced controls and state bounds

Both the stationary product and time-dependent surface solvers produce a box problem in controls \(u\) and observed states \(w\). Constant offsets move into the bounds and the linear cost. With the convention used for prices, the graph residual is
\[
  \begin{bmatrix}Ku+g-z-E^\top v\\ Eu-w\end{bmatrix}.
\]
The two boxes have lower-positive reactions \(z,v\). The metric HPR step and a possible correction use the same reduced system. For diagonal positive weights \(D_u,D_w\), eliminating the state increment gives
\[
  (K+D_u+E^\top D_w E)\Delta u=b_u-E^\top D_w b_w,\qquad
  \Delta w=E\Delta u+b_w ,
\]
where \(b_u,b_w\) are the right-hand sides in the control and observation equations. In the correction these weights come from the current slack and reaction pairs. Each predictor and corrector uses the same factorization. The [small observation solver](../src/qp/hpr/interval_hpr.cuh) uses a Schur complement, while the [time-dependent solver](../src/qp/corrections/structured/time_trace.cuh) may form a weighted Gram matrix if the memory guard permits it.

Two HPR epochs precede a correction on a fixed reduced graph. The [common correction](../src/qp/conic_bridge/sparse_newton.cuh) opens the interior pairs at a scale proportional to the root mean of the control metric diagonal. The limit is 56 correction steps per graph. The stationary solver may enlarge the observation set using missing bound violations. It stores at most 64 such rows. The time-dependent solver retains the HPR pair while trying a correction. If the reduced procedure fails, the general HPR path remains available. Acceptance requires the original full state, adjoint, bound reactions and both original certificate checks.

### Dynamic observation graph

When the current HPR iterate does not yet verify, the correction tries a strictly feasible line on the affine graph \(w=L u\). Its endpoints use the projected origin and a convex combination of a box interior reference and the HPR shadow. Intersect all intervals for the common line parameter. If the intersection has positive length, use its midpoint and check each physical slack. On failure keep the original infeasible-start option.

At an interior point with tracking gradient \(g\) and finite control box \(U\), \(\max_{v\in U} g^\top(u-v)\) is a first-order measure of possible decrease. Divide this by twice the number of controls for a complementarity opening with a positive floor from the control energy. For an infinite favorable ray, use the local length \(1+|u_i|\) in this scale only. Initialize prices by dividing the opening by the actual slacks. The correction can then use separate safe fractions for primal and dual changes.

The [trace solve](../src/qp/corrections/structured/time_trace.cuh) reuses the terminal and trace products in HPR and its correction. With positive diagonal \(G=R+D_u\), \(A=[B;L]\), the Schur system has matrix
\[
  \operatorname{diag}(I,D_w^{-1})+A G^{-1} A^\top .
\]
Try preconditioned CG on this system. A failure to reach the inner residual criterion in 160 steps can trigger a factorization of \(G+B^\top B+L^\top D_w L\) in control space. Both systems give the same physical increment in exact arithmetic. Neither requires factoring the full trajectory. A dense array must fit within one eighth of current free device memory, with an additional limit on index products. If a direction is unavailable the general HPR fallback is still allowed. Control, state and adjoint recovery precede the same original-model checks as in other paths.

At strictly interior iterates the preconditioned conjugate gradient method may stop sooner if the residual limits every error in the implied control and trace increments. Let \(E=\mathrm{diag}(I,D_w^{-1})\) and \(M=E+AG^{-1}A^\top\). For a Schur residual \(r\) and error \(e=M^{-1}r\),
\[
 \|G^{-1}A^\top e\|_G^2+\|E e\|_{E^{-1}}^2
 = r^\top M^{-1}r\le r^\top E^{-1}r.
\]
Use the new stopping test only when the last bound is at most \(0.05^2\min_i w_i\delta_i^2\), for the nearest face distances \(\delta_i\) and the diagonal weights \(w_i\) of \(G\) and \(D_w\). In exact arithmetic each affected increment is then within five percent of that distance of its exact value. The GPU recomputes the residual using the full forward operator for this test. The original linear stopping rule, direct fallback, step safeguards and original-model acceptance remain. For background on stopping in Krylov subproblems see [Zanetti and Gondzio](https://www.maths.ed.ac.uk/~gondzio/reports/stopKrylovIPM.pdf#page=1).

### Bounded corrections after HPR

The unlifted inequality correction requires 64 actual scaled D1 steps, at least one quadratic row, and a storage test. With \(A\) denoting the linear rows, \(G\) the matrix of quadratic gradients by row and \(\lambda\) their nonnegative prices, the regularized system has the form
\[
 \begin{bmatrix}
 -(Q+P+\sum_i\lambda_i D_i)&-A^\top&-G^\top\\
 -A&R^{-1}&0\\
 -G&0&\operatorname{diag}(\tau_i/\lambda_i)
 \end{bmatrix}.
\]
Here \(P,R\) collect positive slack/reaction ratios with regularization and \(\tau\) are the positive quadratic slacks. Congruence scaling leaves the equations equivalent. [The sparse step](../src/qp/conic_bridge/sparse_newton.cuh) reuses the predictor factors for a second right-hand side containing complementary products, quadratic row curvature and the price–gradient cross term. The simultaneous primal and dual step preserves positivity. The loop ends after at most 56 updates, earlier on stagnation or expiry of its own time share. A [separable boundary reduction](../src/qp/corrections/structured/boundary.cuh) uses the same loop when a uniform interior stencil, one local exterior control per quadratic row and the required coefficient and cost tests hold. It eliminates the linear interior and its adjoint by spectral solves. Interior bounds are checked on recovery. A separate trial buffer protects the D1 iterate.

For products without large cone blocks the automatic metric path may try a [Nesterov–Todd correction](../src/conic/corrections/nt.cuh) on a copy after four metric HPR steps. The SPD scaling satisfies \(Hu=v\) on the interiorized cone pairs. With \(W=H^{1/2}\) and \(\ell=Wu=W^{-1}v\), the two right-hand sides use
\[
 \Delta v+H\Delta u=-v,\qquad
 \Delta v+H\Delta u=W L_\ell^{-1}(\sigma\mu e-W\Delta u_a\circ W^{-1}\Delta v_a)-v,
\]
where \(L_\ell w=\ell\circ w\) and the subscript \(a\) denotes the predictor. Both use the symbolic system owned by HPR. The step test limits each cone to its interior and the loop stops after stagnation or 36 updates. Declined trials restore the HPR state. A factorization exception can skip the remaining direct phase and leave the matrix-free method available. Background on these scaled equations is in [Vandenberghe’s cone solver notes](https://seas.ucla.edu/~vandenbe/publications/coneprog.pdf#page=7).

The correction loops and the normal-map search are numerical accelerators. Their internal merit values cannot declare optimality. The checks in Section 4 apply to every finish. The convergence discussion below concerns the continuing HPR iteration, without a rate assertion for these finite prefixes.

### Checking a smaller sparse system

For sparse, mixed quadratic constraints with a diagonal objective, the [partition routine](../src/qp/corrections/structured/quotient.cuh) proposes an indicator matrix \(S\) of disjoint classes of primal, affine and nonlinear coordinates. GPU tags combine bounds, curvatures, rounded targets and incident coefficients with neighboring tags. Refinement is bounded to 512 passes. Use a candidate only after stabilization and at least a one-quarter reduction in dimension. The CPU assembles the sparse index lists. Numerical aggregation, linear solves and checks stay on the GPU. The idea is related to [equitable partitions in convex QPs](https://arxiv.org/pdf/1606.04486#page=4).

For a Newton equation \(M\Delta=r\) solve \(S^\top M S\,w=S^\top r\) and expand \(\Delta=S w\). This is exact for an invertible symmetric system when the range of \(S\) is invariant under \(M\) and contains \(r\). Hashes and rounded data only propose groups. Every lifted row must satisfy \(|(M\Delta-r)_i|\le10^{-7}(1+|r_i|)\) in the original Newton system, before the usual feasibility and optimality checks on the optimization problem. A rejected reduction can use the full sparse correction and HPR within the remaining budgets.

### Disjoint ellipsoid supports

Suppose \(Q=0\) in the objective, \(Ax=d\), all variables are free, and the nonlinear rows are centered ellipsoids on disjoint coordinate sets \(I_j\), with positive bounds \(b_j\). Under the sparse storage guard the automatic method first runs an equilibrated HPR epoch of up to 64 updates, then checks these hypotheses on the device. There is no restriction on the dimension of a ball, the equality rank, the load pattern or the ordering of coordinates.

Set \(s_i=\sqrt{2b_j/D_i}\) and \(x_i=s_i z_i\) for \(i\in I_j\), with \(D_i>0\) the corresponding row of the diagonal quadratic form. Each new block satisfies \(\|z_j\|\le1\). On a covered block write \(p_i=s_i(A^\top y-c)_i\). Uncovered columns \(F\) satisfy \(A_F^\top y=c_F\) at a solution. Replace the support \(\|p_j\|\) in the dual minimization \(\sum_j\|p_j\|-d^\top y\) by the smooth function
\[
  \max_{\|z\|<1}\{\langle p,z\rangle+(\mu/2)\log(1-\|z\|^2)\}.
\]
The maximizer satisfies \(z=p/h,\ h=\mu/2+\sqrt{\|p\|^2+\mu^2/4}\). Its identity \(h(1-\|z\|^2)=\mu\) gives the physical multiplier \(h/(2b_j)\) and complementarity \(\mu/2\). The derivative solves
\[
 h\,\Delta z+z\,\Delta h=\Delta p,\qquad
 -z^\top\Delta z+\frac{\mu}{2h^2}\Delta h=0 .
\]
This needs one scalar per ball in the same [sparse graph](../src/qp/conic_bridge/sparse_newton.cuh) as the unlifted correction. The [support iteration](../src/qp/corrections/structured/support.cuh) regularizes directions on the uncovered coordinates and affine rows. It bounds directional overshoot by halving and reduces the smoothing parameter after a centered step. It tries up to 96 directions. Only the recovered point with the original quadratic constraints and their lifted prices is eligible for acceptance. A failure resumes HPR within the same time and iteration budgets. No global convergence result is claimed for this finite accelerator.

After two support directions, the [coupled correction](../src/qp/kernels/jordan.cuh) keeps a private copy of the point and a complete Lorentz pair \(u=(1,z)\), \(v=(h,-p)\) for each block. It initializes \(h=\mu+\|p\|\) and applies the same Nesterov–Todd scaling and exact boundary fractions as the [cone metric correction](../src/conic/corrections/nt.cuh). The vector \(v\) evolves independently and its spatial stationarity residual is included in the linear system.

Write \(W^2=d(2ff^\top-J)\), \(J=\operatorname{diag}(1,-I)\). The head of the primal increment is zero, so the spatial part of the scaling is \(d(I+2f_x f_x^\top)\). Eliminating the spatial dual increment gives a signed diagonal \(-d\), an extra column \(-f_x\), and the auxiliary diagonal \(1/(2d)\). Thus the outer product uses the existing sparse support graph and both directions share a factorization. The auxiliary coordinate is distinct from the head increment of the dual cone. Recover the latter from the full scaled equations.

After at most 24 coupled updates, a rejected trial restores the previous support point and resumes the smoothed search within the same global limits. A successful solution from either path still needs full-model verification. The wider sparse and matrix-free HPR methods remain available.

### Weighted regression on a path

The optional [spline correction](../src/qp/corrections/structured/spline.cuh) starts after up to 64 D1-HPR updates on a QP whose graph could represent bounded monotone slopes. Its indices can be in any order. The program finds a path from the two-entry rows. On the GPU it checks that the variables are free, the Hessian is positive diagonal on the observations, the two-entry rows impose common bounds on successive slopes, and the three-entry rows order adjacent slopes. One unobserved variable with zero cost is allowed at each end. If necessary it negates the ordinates so that slopes are nondecreasing. All times and numerical parameters are recovered from the current model.

Let \(t_{i+1}-t_i=h_i>0\). On the observed part of the path, a convex sequence with slopes in \([\ell,u]\) has the representation
\[
 X_i=b+\ell(t_i-t_0)+\sum_j \alpha_j(t_i-t_j)_+,\qquad
 \alpha\ge0,\quad\sum_j\alpha_j=u-\ell.
\]
The last atom accounts for unused slope. The endpoint trend of the HPR iterate places the initial knot. On each support a weighted least-squares fit in the linear interpolation basis has a positive tridiagonal matrix, including the two exterior rays of known slope. If a candidate jump is negative, move to the first zero along the feasible segment and remove that knot. Otherwise a backward sum gives all hinge prices \(g_j=\sum_{i>j}(t_i-t_j)(w_iX_i+c_i)\). Insert a price minimizer if the gap \(\sum_j\alpha_j(g_j-\min g)\) exceeds the inner threshold. The [support reduction method](https://faculty.washington.edu/jonw/JAW-papers/jaw-groen-jongb-sjs-08.pdf#page=6) explains the underlying active-set idea.

For recovery write \(m=\min g\). Up to the actual row signs and scales, the first lower multiplier is \(g_0-m\), the last upper multiplier is \(m\), and the intervening curvature multipliers are \(g_j-m\). Unobserved endpoints follow the neighboring slope with zero price on the extra constraints. Only the original checks can accept the candidate. A graph mismatch, excessive support, stall or rejection returns to HPR. Serial scans are bounded to 65,536 vertices, 128 knots and 256 support changes.

### Additional safeguards and implementation details

After a declined correction in the metric QP iteration, the method keeps the internal residual at every step. When the latest original score is above 64 times the requested tolerance, up to eight epochs may separate full checks. Above four times the tolerance this spacing is at most two epochs. Otherwise it checks each epoch. Restarts and termination still use a full evaluation. The policy may detect a crossing later. The original and lifted tolerances are unchanged.

Every MPS correction exits on the first checked and confirmed point that meets the three relative inequalities.

With no quadratic constraints, the direct and lifted adjoints coincide. The original-coordinate monitor now shares their two-component product. A warp cooperates on rows with at least 512 entries in the constraint matrix, its transpose or the Hessian. The summation tree can change rounding. The independent replayers use the original coefficients.

## 3. Matrix-free continuation and convergence

A finite prefix with changing metrics is followed, when necessary, by HPR on a preconditioned KKT inclusion. This is the convergence argument for the automatic method if continued indefinitely. Assume finite-dimensional convex data with a KKT point, exact arithmetic, and successful construction of the underlying matrix-free metric. A numerical failure, iteration cap or time limit can of course terminate a run earlier.

For the MPS formulation let \(\mathcal A\) have components \(Qx+c-A^\top y+N_P(x)\) and \(Ax+\partial[\sigma_K(-\,\cdot)](y)\), where \(\sigma_K\) is the support function. For CBF use \(Mu+q+N_C(u)\). These are maximal monotone sums of subdifferentials and a continuous full-domain monotone linear part. The preconditioner has the form
\[
 P_\rho=\begin{bmatrix}D_x+\operatorname{diag}(Q)-Q&A^\top\\ A&D_y\end{bmatrix}.
\]
The cross terms cancel the future y in the x equation and produce \(A(2\bar x-x)\) in the y equation. The resulting resolvent only needs products, diagonal operations and projections.

For MPS let r and s denote the positive variable and row equilibration scales, and \(Q_o=Q-\operatorname{diag}(Q)\). Before positive floors, the x diagonal is \((|Q_o|r+\rho|A^\top|s)/(.95r)\) and the y diagonal is \(|A|r/(.95\rho s)\). Take a common maximum on each cone. Congruence by the diagonal scales \(r/\sqrt\rho\) and \(s\sqrt\rho\) yields strict diagonal dominance. For CBF in equilibrated coordinates the opposite reciprocal weighting applies. Use the maximum absolute row sum on each cone divided by .999 with a positive fallback on zero rows. The balancing parameter stays in a compact positive interval. Thus the metrics have finite upper bounds and a uniform positive lower bound for each fixed problem.

For one fixed epoch write \(J=(I+P_\rho^{-1}\mathcal A)^{-1}\) and \(R=2J-I\). J is firmly nonexpansive and R is nonexpansive in the metric. From an anchor a, let \(H_0(a)=a\) and \(H_j(a)=(a+jRH_{j-1}(a))/(j+1)\). A restart after n steps uses the final shadow
\[
 F_n(a)=JH_{n-1}(a).
\]
Each H is nonexpansive by induction. Expanding \(J=(I+R)/2\) and \(H_{n-1}\) expresses \(F_n\) as the identity with weight \(1/(2n)\) plus a weighted nonexpansive map. Its fixed points are exactly the KKT points. In fact for \(F_n(a)=a\), comparison with any zero of \(\mathcal A\) and firm nonexpansiveness force \(H_{n-1}(a)=a\), hence \(J(a)=a\).

The epoch lengths are between 1 and 8192. The averaged-map inequality for a KKT point p therefore gives
\[
 \|F_n(a)-p\|_{P_\rho}^2
 \le \|a-p\|_{P_\rho}^2-\|F_n(a)-a\|_{P_\rho}^2/(2n-1).
\]
At step count t the clipped proposed balance change is multiplied by \(\min(1,(2^{18}/t)^2)\). The count increases by at least one per epoch. The parameter changes are summable, as are metric changes by Lipschitz continuity on the compact interval. The bound above remains summable after accounting for the changing metric by factors \(1+\eta_j\) with \(\sum_j\eta_j<\infty\). Consequently the anchors are bounded and their successive differences vanish. Along a converging subsequence take a common epoch length and the limiting metric. Continuity of the resolvent gives a fixed point there. The same inequality with this point as p gives convergence of the entire anchor sequence. Nonexpansiveness within epochs gives convergence of their shadows.

This argument uses bounded epochs and the summable safeguard. It gives no rate for the finite changing-metric prefix, and no guarantee about floating-point stopping time. Related sources include [variable-metric proximal splitting, Section 4](https://arxiv.org/pdf/2302.13128#page=18), [variable-metric quasi-Fejér monotonicity](https://arxiv.org/abs/1206.5705), and [HPR-LP](https://link.springer.com/article/10.1007/s12532-025-00292-0).

## 4. Original-model checks

### Relative stopping rule

**MPS.** Use the three relative residuals below on the actual point in unscaled coordinates. For the file interface, \(\phi\) is the indicator of the variable box \(X\). The set \(K\) is a product of row intervals and translated second-order cones. A quadratic inequality is represented by its Lorentz cone lift. Write \(b\) for the finite row endpoints and affine shifts. For a finite certificate set
\[
 P=\tfrac12\langle x,Qx\rangle+\langle c,x\rangle+\phi(x),\qquad
 D=-\tfrac12\langle x,Qx\rangle-\delta_K^*(-y)-\phi^*(-z).
\]
The shared objective constant is restored only in the reported objective. Stop at a checked iterate when
\[
\begin{aligned}
 \eta_{\rm gap}&=\frac{|P-D|}{1+\max\{|P|,|D|\}}\le\varepsilon,\\
 \eta_p&=\frac{\|Ax-\Pi_K(Ax)\|_\infty}{1+\max\{\|b\|_\infty,\|Ax\|_\infty\}}\le\varepsilon,\\
 \eta_d&=\frac{\|-Qx+A^\top y+z-c\|_\infty}
  {1+\max\{\|c\|_\infty,\|A^\top y\|_\infty,\|Qx\|_\infty\}}\le\varepsilon .
\end{aligned}
\]
The default is \(\varepsilon=10^{-6}\). A finite gap requires \(x\in X\) and finite support values. For an interval \([l,u]\) and a positive price \(v\), \(-\delta^*_{[l,u]}(-v)=lv\). For a negative price use \(uv\), and zero contributes zero. A translated Lorentz cone \(h+\mathcal L\) contributes \(\langle h,y\rangle\) for \(y\in\mathcal L\). Round the dual head outward, enforce multiplier signs and clip the box variables before checking the point. Evaluate all three errors again on these same coordinates. The [GPU monitor](../src/qp/verification/certificate.cu) screens with compensated arithmetic. The [rounding guard](../src/qp/verification/accurate/guard.cu) confirms the same three inequalities with outward error bounds. A numerically undecided point cannot trigger an optimal return.

For \(v=Ax-h=(a,t)\) on a translated Lorentz block let \(r=\|t\|_2\). The infinity norm of the projection error is \(\max(0,-a,(r-a)/2)\). In the middle region the change of the leading coordinate is \((r-a)/2\) and dominates every tail change. In the polar region the projection is zero and \(-a\) dominates. This gives the required infinity norm even though projection uses Euclidean distance.

The [replay](../tools/verify/replay.cu) also evaluates the original nonlinear quadratic rows after undoing the lift. Direct residuals, complementary slackness and proximal fixed-point errors are useful diagnostics. They do not enter the MPS stopping inequality. A point satisfying the three relative tests can still have a larger original nonlinear residual or an appreciable absolute error. The same criterion specializes to the CBF convention below.

**CBF.** For the minimization convention let \(s=Ax+b\), \(p=c^\top x\), \(d=-b^\top y\) and \(h=1+\max(|p|,|d|)\). The sign in \(d\) follows from the shift \(-b\). Restore the input objective sense and add \(c_0\) only for display. Write \(\delta(w,D)=\|w-\Pi_D w\|_\infty\). The maximum of the following must be at most the tolerance.

- Primal feasibility uses \(\delta(s,K)/(1+\max(\|Ax\|_\infty,\|b\|_\infty))\).
- Stationarity uses \(\|c-A^\top y-z\|_\infty/(1+\max(\|c\|_\infty,\|A^\top y\|_\infty))\).
- The relative gap is \(|p-d|/h\).

For finite indicators and supports recover \(x\in X,\ y\in K^*,\ z\in X^*\). Project a private copy and enclose the tail square with upward rounding. For rotated cones raise the smaller nonnegative axis if necessary. Recompute the three errors on the returned point. Separate complementarity and membership residuals are diagnostic. After two HPR epochs with progress score above the square root of the tolerance, a product of blocks of at most 32 entries can try a bounded correction on a private state, reusing the symbolic linear system. A failed trial returns to HPR. The receipt separates HPR steps, Newton steps and trial solves.

The device first screens in recovered coordinates, then recomputes products using the original coefficients and compensated summation. The [CBF replay](../tools/verify/check_cone.cpp) reads the original file and vector independently. Normalized residuals depend on the input units. Two equivalent formulations can have different forward errors in their objectives or variables even when both pass these tests.

### Additional corrections after the HPR prefix

The full build can use two more corrections. Both keep the HPR point, check the candidate in the original coordinates and resume the HPR path if the trial fails. The three relative stopping tests are unchanged.

* **Free endpoint slopes.** A chain of homogeneous signed second divided differences, free variables and a positive diagonal Hessian defines weighted convex regression. Recover the path from overlapping triples, infer relative interval lengths on the GPU and seed a knot using the HPR shadow. A fixed face gives a tridiagonal weighted interpolation solve with both endpoints retained. Negative slope jumps trigger a step to the boundary. The local Dirichlet inverse gives each missing knot's multiplier by two segment sums. Add the most violated knot until all signs are consistent, then undo the row and orientation scalings. The existing bounded slope path shares the support reduction loop.
* **Explicit epigraphs.** For equalities \(Cw+De=b\), diagonal nonsingular \(D\), positive diagonal residual quadratic \(Q_e\), and penalties \(c_jt_j\) with \(t_j\ge\alpha_j|w_j|\), set \(B=Q_e^{1/2}D^{-1}\). Normalize the columns of \(BC\) to get \(V\), scaling the variables and penalty weights \(\lambda\) consistently. Project the HPR equality dual radially into the dual box constraints. A semismooth Newton correction minimizes \(\tfrac12\|u-Bb\|^2+\tfrac1{2\sigma}\|S_{\sigma\lambda}(x+\sigma V^\top u)\|^2\), with soft thresholding \(S\). Its generalized Hessian is \(I+\sigma V_JV_J^\top\). Factor the smaller system when feasible, using a matrix-free inexact direction otherwise. A sufficient-decrease test precedes updates. The next proximal center is the thresholded vector. Reconstruct the residuals, epigraph variables and prices before evaluating the stopping tests. See [Li, Sun and Toh](https://arxiv.org/abs/1607.05428) for the underlying semismooth Newton augmented Lagrangian method.

These finite trials give no guarantee of identifying a face, improving the time or producing an acceptable point. Receipts distinguish a correction finish from the fallback.

### Equality-constrained weighted box projection

A positive diagonal objective and a small set of dense equalities allow a dual correction in the row dimension. Coalesce only exact pairs of opposite inequalities with identical support and right-hand side after sign orientation. Each price can be split back into two feasible prices. For \(B=RAQ^{-1/2}\) with row equilibration \(R\), minimize the smooth dual using the gradient \(B\Pi_{Q^{1/2}[l,u]}(B^\top v-Q^{-1/2}c)-Rb\). A generalized Hessian is \(B_F B_F^\top\), with \(F\) the free columns of the current projected point. Start at the HPR multipliers, damp the selected matrix and test dyadic step lengths using the exact piecewise-quadratic difference. The Hessian can be singular even for a unique primal solution. A failed factorization, unproductive search, or failed original certificate resumes HPR. The dual projection approach is related to [Li, Sun and Toh](https://arxiv.org/abs/1702.05934).

### Cartesian quadratic HPR

For a complete bipartite incidence matrix with signed or rescaled row and column sums and a box, the full solver tests for a real symmetric operator \(X\mapsto U X V+S X+X T\). The two pairs of symmetric factors must admit an accurate simultaneous eigenbasis. The solver discovers the grid from the incidence pattern, recovers the factors from the CSR Hessian, checks every coefficient including implicit zeros and verifies the transformed off-diagonals. This extends the matrix representation in [HPR-QP, Section 4.5](https://arxiv.org/pdf/2507.02470#page=18). No external factors are required.

For an \(a\)-by-\(b\) grid let \(n=ab\) and \(\tau=10^{-10}\max_{ij}|Q_{ij}|\). Each CSR row has distinct columns. Check the coefficient difference on every stored column. The number of missing coefficients larger than \(\tau\) in magnitude equals the predicted count on the whole row minus the predicted count on the stored columns. For row \((i,j)\) inspect the \(a+b-1\) columns sharing one of its axes. Elsewhere the coefficient is \(U_{ix}V_{jy}\). Sort the magnitudes of each off-diagonal row of \(V\) with [CUB](https://github.com/NVIDIA/cccl/blob/main/cub/cub/block/block_radix_sort.cuh), replacing its diagonal by zero. A binary search for each \(x\ne i\) counts the products above the threshold, including none for a zero factor. No division by a small number is involved. After the row sorts the work is \(O(\mathrm{nnz}(Q)+n(a\log b+b))\). The temporary storage for the order reuses the later eigenvector matrix.

The first resolvent minimizes the quadratic plus the indicator of the prescribed margins with a squared proximal distance. In spectral coordinates the diagonal inverse is \(D_{ij}=1/(1+\sigma\lambda_{ij})\), including value one at zero eigenvalues. The margin Schur system has diagonal blocks and cross entries \(u_i D_{ij}v_j\), where \(u,v\) are the transformed all-ones vectors. Adding the orthogonal projector onto the price gauge \((u,-v)\) fixes the redundant multiplier. The second resolvent projects onto the box. Take a Halpern average of the two reflected operations with the epoch anchor. Restore original prices and verify the original sparse quadratic and all margins. The finite adaptive epochs use a heuristic penalty update. If recognition or convergence fails, the previous solver paths remain available.

### An affine squared norm with sparse side constraints

After a scaled HPR prefix the solver can condense a single dense affine squared norm. The residual variables must be free, have zero cost and appear in disjoint defining equalities, as well as the quadratic constraint. The objective must be linear. The linear part outside these links may contain box bounds, sparse interval rows and a small set of equalities.

Substitute the defining equations, remove fixed coordinates and scale the norm to obtain \(g(x)=(\|Hx+h\|^2-1)/2\). The bounded Newton trial uses primal and dual interior variables. For constraint Jacobian \(J\), slacks \(s\) and nonnegative prices \(y\), the common predictor and centering matrix is \(y_0 H^\top H+J^\top\operatorname{diag}(y/s)J\), plus a positive diagonal safeguard. The equality Schur complement reuses the same factorization. Restore auxiliary primal coordinates, equality prices and the entire Lorentz dual before the original stopping test. The internal centering residual is never an acceptance criterion.

### When a correction can keep working

The normalized gap may change very little when the primal and dual objectives have opposite signs. On a stalled interior trial, compare the norm of the equilibrated linear KKT residual to the residual at the HPR anchor or the last such comparison. Continue only if this norm has at least halved. This rule controls the allocation of the existing trial limit. It never certifies a point and never overrides the relative stopping tests.

### File addressing and structural tests

A 64-bit line descriptor splits 54 bits for the byte offset and 10 for the card length. Symbol-table byte offsets use the host pointer width. The limit of 1,022 bytes per card and the 32-bit operator and card-count limits remain. Reusing the immediately preceding symbol lookup in a quadratic card section changes no arithmetic.

Run `python tests/regression/structural.py scratch` in a fresh directory to generate five pairs of permuted MPS tests. Each pair has the same known optimal value. The second member violates one requirement of the structural acceleration. The generator emits the optimal values and file digests.

### Single-use slacks in ordered slope bounds

A bounded slope row may be an interval or an equation t (x[k] - x[j]) + b s = d.
The topology test can omit a variable that occurs only in that row. The GPU
also requires an empty Hessian row, zero cost and a nonzero b. It intersects
the slope constraints using the interval d - b [lower, upper] and checks
the entire reduced path. The correction recovers s from the original row,
clamps it to its own box for roundoff and sets its bound price to -b y.
The original HPR iterations, fallback and final three-error checks keep
all variables. No input identifier or instance data controls selection.

### Proximal correction at a metric HPR restart

For a lifted polyhedral convex QP use B = [[-Q,A^T],[A,0]], S = diag(-I,I),
and the scaled residual r = q + S B u - v. On a signed half-line the
linearized complementarity equation is dv = t - D du with D = v/u.
On free axes D and t vanish. At the single pre-restart checkpoint a failed
early trial may retry on a copy of the current HPR point. The signed axes
move into the interior by min(1/8,1/sqrt(N)). At step k solve

    (B + S (D + rho I)) du = S (t - r),   rho = max(1e-11, 1e-4 * 2^(-k)).

The new term makes the negative primal block negative definite for PSD Q,
and the dual block positive definite, including redundant equalities.
One refinement uses the same factors and the full, unmerged equation. Use
the original D for dv, so the regularization affects only the direction.
With a full step and an exact linear solve the linear residual becomes
-rho du. Positivity uses separate fraction-to-boundary steps. This identity
does not assert global convergence for the damped or finite precision case.

The existing predictor, centering calculation and original-point checks
are shared. Limit the retry to 96 predictor-corrector steps, the common iteration/time
budget and a stagnation check on squared residual plus complementarity.
The score and both subsequent replay checks use the unchanged model.
A declined trial leaves the HPR point intact and the usual restart runs.

Related work includes the regularized linear systems in
[PIQP](https://arxiv.org/pdf/2304.00290#page=3) and predictor-corrector
solves in [Gertz and Wright](https://pages.cs.wisc.edu/~swright/papers/p58-m_gertz.pdf#page=7).
This implementation uses a local shift around each current iterate.

### Longer Halpern epochs for a slowly decreasing Cartesian residual

For the margin-constrained quadratic prox x at input w, write
w = x + sigma (Qx + c - A^T y). The box projection is b = P(2x - w)
with z = (b + w - 2x)/sigma. If A x = d, the primal and dual defects are

    A b - d = A (b-x)
    -Q b + A^T y + z - c = (I/sigma - Q)(b-x).

The shadow separation predicts progress but cannot certify either error
without the corresponding operator scales. The full model checks decide.
Keep the first 96 epochs unchanged, then allow up to 96 more within the
original work cap. Double the epoch length every eight epochs from 128 up
to 1,024. For a fixed nonexpansive map T this increases the weight of later
reflections relative to restarting each 64 steps. Check the original point
every eight long epochs and on sufficiently small decreasing separation.
After three windows without a 5 percent improvement in maximum separation,
discard an unsuccessful trial and retain the general HPR fallback. No new
assumption about the spectrum, sparsity or ordering enters the test.

### Unmerged pivoted step on a small stalled scalar lift

A rejected sparse proximal correction may use one alternative after at
least 256 actual metric HPR steps. It keeps both sides of each row. Let K denote
the regularized symmetric system above and set W_ii to the reciprocal
square root of max(1,D_ii+rho). Solve (W K W) h = W rhs and take du = W h.
W is positive diagonal, so this is a change of coordinates. It limits
the contribution of the barrier diagonal to one. Pivoted LU acts on the
full matrix. The same residual refinement acts on the unscaled equations.

Admission requires only scalar QP blocks, the earlier rejection, remaining
iteration and time budgets and an FP64 matrix of at most 512 MiB. Workspace
and pivots are additional allocations. A failed trial preserves the usual
HPR restart. The algorithm records which solve produced the verified point.

### Storage for dense normal equations

With n primal variables and m linear and quadratic rows, the main FP64
arrays are two n by n matrices, two n by m panels and one m by m Schur
complement. The storage test in use_dense limits these arrays together
to 2 GiB. Additional vectors, quadratic-row arrays and library workspaces
are separate. The same density and dimension tests remain in force.
Allocation or factorization failure returns control to the HPR driver.

### Asymmetric border and medium cone correction in CBF

For high-degree systems, first remove high-degree columns. Then examine row
degrees on the remaining graph. A row joining 24 or more remaining coordinates
enters the interface. Check every residual connected component and the full
storage bound before using the existing dense Schur complement. Otherwise use
the original interface search. The split changes elimination order only.

The HPR projection may use a full CUDA block for a cone with over 32 entries.
The separate Nesterov-Todd direction loops over each coordinate, so this
projection choice does not preclude the correction. Allow at most 80 correction
steps when the largest cone has 33 to 256 coordinates, retaining the progress
test and regular HPR state. No change to the original residual or gap tests.
