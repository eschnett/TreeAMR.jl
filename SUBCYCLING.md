# Subcycling in time

**Numerical proposal.** TreeAMR currently uses [one global step](CODE.md#time-integration).
Keep that method as the reference. Start with **coincident spatial and
temporal refinement boundaries**. The step sizes can change at the same
face. Temporary overlap to compute valid stages is a separate issue from
permanently advancing a strip of coarse elements at the fine rate.
Treat the latter as an optional stabilization experiment.

The [boundary cost estimate](SUBCYCLING-COSTS.md) counts extra
stencil applications, flux evaluations and mortar work. In fixed
linear problems, sharing powers of the spatial operator can reduce
the temporary overlap considerably.

The part of the update to share depends on the equation.

| Discretization | Across a change of time step | Accuracy target on smooth data |
|---|---|---|
| Wave equation, point values | Complete RK4 steps on overlapping domains. Select a single pair $(u,v)$ per physical point. | Fourth order in time. Second order overall with the present Laplacian, fourth with a fourth-order Laplacian and suitable transfers. |
| Hydro, finite volumes | Choose **one integral per face** from overlapping SSPRK(3,3) steps. Apply equal and opposite contributions, with a shared admissibility limiter. | Third order in time. Second overall for the current piecewise linear reconstruction. |
| Central OLDG, linear waves | Use a [space-time mortar or a modified explicit step](OLDG-SUBCYCLING.md) at the same face. | Fourth order in time. Compare space-time convergence with the same spatial discretization under global stepping. |

The explicit choices are candidates. The [matrix experiments](#matrix-experiments)
give three useful warnings. RK stages at the same time can differ.
Even first-order upwind fluxes can produce a negative cell average after
conservative subcycling. In a central OLDG example, combining ordinary
RK4 updates at coincident boundaries produced a growing eigenmode even
though two global half steps were stable on the same mesh. For fixed
linear OLDG, a [trace solve](OLDG-SUBCYCLING.md#space-time-mortar)
gives a discrete energy inequality. A [fully coupled implicit
method](#an-energy-conserving-reference) gives exact energy conservation.
Both have sufficient conditions for fourth-order temporal accuracy
under joint refinement.

The design proceeds from [stage consistency](#what-has-to-agree-at-a-boundary)
and [the two-rate step](#one-coarse-step-on-the-leaves) to
[finite differences](#finite-difference-waves), [hydro](#finite-volume-hydro)
and [OLDG](#oldg-waves). The [method comparison](#choosing-a-method)
lists alternatives and the remaining tests.

## What has to agree at a boundary

On a fixed mesh, eliminate all ghosts and dependent copies algebraically.
The resulting method of lines has the form

$$
\dot c=L_c(c,f,t),\qquad \dot f=L_f(c,f,t).
$$

Here $c,f$ are the independent slow and fast unknowns. Both derivatives
generally depend on **both** states. TreeAMR stores only leaves. There is
no independently advancing parent beneath $f$ that supplies $L_c$ for a
whole coarse step. A fine value frozen at the start, a coarse prediction
at the end and a final overwrite leave the intervening feedback unspecified.
Even the pair $\dot c=f,\ \dot f=-c$ exposes the problem. Freezing $f$
in the coarse equation misses $-H^2c/2$ in one step of length $H$.

There are three distinct accuracy tests.

1. Hold the mesh fixed, decrease $H$ and compare with the same coupled
   semidiscrete ODE solved accurately. This tests the time integrator.
2. Decrease $H$ and the spacing $h$ together at fixed Courant number,
   keeping the physical mesh interfaces fixed. Compare with both the
   exact PDE and global stepping on each mesh. This exposes order
   reduction and isolates the additional error from subcycling.
3. At fixed spacing and time step, move the change of time step relative
   to the spatial interface. Include a **uniform mesh with two clocks**.
   This isolates reflections and unstable modes caused by time stepping.

A stage defect $\epsilon$ in a ghost value enters a first derivative or
a flux divergence as $O(\epsilon/h)$ and a Laplacian as
$O(\epsilon/h^2)$. These are local estimates. Propagation, the measure
of the affected region and cancellation between stages determine the
global rate. Fixed-mesh Runge–Kutta order alone gives no uniform bound
on these terms. See [Hundsdorfer, Ketcheson and Savostianov on partitioned
RK order reduction](https://arxiv.org/abs/1310.7168).

### Why a value at the right time can still be wrong

For $\dot y=Ay$, write $z=\delta A$ for a fine step of length $\delta$.
Classical RK4 needs the following **stage states** applied to $y_0$.

| Stage | Relative time | Polynomial |
|---|---:|---|
| 1 | 0 | $I$ |
| 2 | 1/2 | $I+z/2$ |
| 3 | 1/2 | $I+z/2+z^2/4$ |
| 4 | 1 | $I+z+z^2/2+z^3/4$ |

Even the exact midpoint contains $z^2/8$ instead of either midpoint
coefficient. This matters for $u_t=v,\ v_t=\Delta_h u$. With
$u=x^2+t^2,\ v=2t$, starting at zero time, the two RK midpoints of $u$
are $x^2$ and $x^2+\delta^2/2$. Giving both the exact $x^2+\delta^2/4$
introduces opposite $O(\delta^2/h^2)$ acceleration defects for a
three-point stencil at the first interior point. They need not survive
with those sizes in the final sum. In particular, the wrong derivative
at stage 2 changes the state used at stage 3.

[The original Carpet analysis](https://arxiv.org/abs/gr-qc/0310042)
uses buffers. [Mongwane](https://arxiv.org/abs/1504.07609),
[Palenzuela et al., appendices C and D](https://arxiv.org/abs/1806.04182)
and [the CarpetX construction, equations 11–19](https://arxiv.org/abs/2503.09629)
give a more compact alternative. Reconstruct the fine RK stages from
coarse dense output and derivative information at the **start of each
half step**. The usual four-stage RK4 cubic interpolant has an interior
value error $O(H^4)$ from exact starting data. A fourth-order endpoint
alone does not give $O(H^5)$ interior values. For nonlinear systems the
stage expansions also distinguish elementary differentials such as
$L_y y''$ and $L_{yy}(y',y')$. Interpolating only $y(t)$ at the
abscissae loses this distinction.

That approach is worth comparing if overlap is too costly. It would
require either a temporary coarse continuation through the refined
side, with a precise choice of restriction and evolution, or a two-way
predictor for the coupled leaf equations. It also needs a separate
conservation or energy argument. The proposal below avoids those
additional approximations.

## One coarse step on the leaves

Let $H$ be the slow step, $\delta=H/2$ the fast step. A spatial level
may use a faster clock than its spacing alone requires. Assign the
clocks at synchronization, using the local signal speed, geometry,
spatial order and operator stability limit. Enforce at most a factor
two change along interacting stencils by promoting the slower side as
needed. A 2:1 balance of block sizes alone does not do this.

For an explicit one-step method $\Phi$, define two candidates from the
**same** synchronized data $y^n$ and the **same** spatial operator.

$$
C=\Phi_H(y^n,t_n),\qquad
F=\Phi_\delta\big(\Phi_\delta(y^n,t_n),t_n+\delta\big).
$$

These expressions define the required values locally. In particular a
formal coarse candidate far inside the fine region could be unstable
and is never needed.

For a single planar interface the optional promoted strip looks like
this. With coincident boundaries the two vertical lines merge. The
temporary computations overlap at the clock change in either case.

```text
                   clock change         spatial refinement
                         |                       |
      mesh       coarse  |  coarse               |  fine
                         |                       |
   t + H     ------------+-----------------------+-------------
                         |                       |
   t + H/2               +-----------------------+-------------
                         |                       |
   t         ------------+-----------------------+-------------
                one step       two half steps       two half steps
```

1. Designate the quantities to keep from $F$. Include all fine leaves
   and every coarse-fine interface. Promote coarse layers only where
   needed for stability. Select points for
   finite differences, faces for hydro and whole elements for OLDG.
2. Trace each retained quantity backwards through **all** stages to
   $t_n$. The fast calculation needs a valid midpoint over the entire
   dependence region of its second half step. The slow calculation
   needs its own intermediate values on the fast side of the clock
   change. In the overlap, evaluate each candidate independently.
   Boundary data, sources and limiters belong to the candidate and stage
   being evaluated. Discard temporary results outside that candidate's
   retained region.
3. Combine the two sets of quantities as specified below. After the
   common endpoint there is one state. A fast midpoint in the overlap
   is internal to $F$. It is unsuitable as a synchronized output or
   as a replacement for a stage in $C$.

This is a version of [tapering by numerical domain of
dependence](https://arxiv.org/abs/gr-qc/0510111) on the **existing
nonuniform mesh**. It does not extend the fine *spatial* grid or
introduce an overlapping parent solution. Published stability results
for other tapered grids do not establish stability of this combination.

**Two widths matter.** The strip promoted to the fast clock separates
the physical interface from the change of clock. Temporary overlap
supplies complete stages to either side. For a stencil of radius $r$
per RHS and a longest chain of $s$ explicit evaluations, $sr$ and $2sr$
are safe initial-data radii in a uniform region for one and two steps.
For RK4 with $r=2$ these bounds are 8 and 16 cells. The actual dependence
graph can be smaller, for instance when $u_t=v$ is pointwise. Include
the restriction feeding a prolongation, shared-point ownership,
reconstruction, transverse stencils, both OLDG derivatives and any
limiter. A physical travel distance $cH$ or a regridding buffer is
insufficient. One control experiment promotes every output whose slow
dependence region encounters the spatial interface. A useful comparison
keeps the initial-data overlap and reduces the promoted width to zero.

**More levels.** Apply the same rule recursively. The two fast half steps
can each contain two faster steps. First determine the data needed at
their common midpoint, then extend the first half step far enough to
produce them. A middle level can supply data in either direction. Close
the dependencies at corners and across overlapping strips, promoting
instead of extrapolating where necessary. Each pair of levels combines
the contributions over its own common interval. Regrid, change clocks
and take a full restart at a common endpoint, after closing all integrals.
If an observed signal speed invalidates a step, repeat the affected
synchronized interval with safe clocks.

For two levels, if the slow and fast regions cost $N_c,N_f$ RHS work
units and overlap adds $W$ in single-step equivalents, the ideal gain is
$2(N_c+N_f)/(N_c+2N_f+W)$. There is no gain for $W\ge N_c$. Count the
actual cones before choosing this over a compact predictor or a global
step. Recursion in a deep tree makes this check especially important.

## Finite-difference waves

Use both components of $F$ at fast points and both of $C$ elsewhere.
A shared vertex has one independent value on the finest incident level.
Within each candidate use its primary derivative at every stage, including
for coarse stencils that read the shared vertex. At synchronization
reproduce the primary on all copies. Evolving both copies independently
and reconciling them only at the endpoint changes the spatial operator.

For a linear autonomous problem set $Z=HA$, let $P$ pick fast points
in both fields and let $R(z)=\sum_{j=0}^4 z^j/j!$. The entire macro
amplification matrix is

$$
G=(I-P)R(Z)+P R(Z/2)^2 .
$$

For fixed $A$ both polynomials agree with the exponential through degree
four. The same local $O(H^5)$ argument holds for selecting components
of two nonlinear fourth-order endpoint maps on a fixed smooth problem.
$P$ generally does not commute with $A$. A Fourier stability interval for
each uniform grid is therefore insufficient.

For the current [wave problem](test/wave.jl), retain fourth-order
point transfers with the second-order Laplacian. For a fourth-order
centered Laplacian start with sixth-order point transfers to leave an
$O(h^4)$ local spatial defect after two derivatives. Vertex restriction
at coincident positions is injection. Cell-centered point values need
adequate order in **both** directions. Test mixed derivatives separately.
For a first-order symmetric hyperbolic system with an SBP energy, the
energy treatment below is also available. General Lagrange ghost fills
do not automatically supply such an energy.

For a smooth transition one can replace the selector by a weight
$0\le\chi\le1$ varying in a uniform coarse region. A fixed physical
transition width bounds the discrete gradient of $\chi$ as $h\to0$.
This matters in a wave energy norm, where differentiating the selected
$u$ can differentiate the switch as well. A fixed number of cells only
reduces the constant. Test the sharp and smooth choices separately.

## Finite-volume hydro

### The unit of exchange is a space-time face

Fix a normal from left to right. For a coarse face split into fine
subfaces $a$, form the integral

$$
\mathcal F=\sum_{a}\sum_{m=0}^{1} |a|\,\delta
              \sum_i b_i\,\widehat F(U^-_{ami},U^+_{ami},n).
$$

The flux includes reconstruction and any flux limiting. Use area
quadrature when it varies across a subface. For SSPRK(3,3) the stage
times are $(0,1,1/2)$ and weights $(1,1,4)/6$ in evaluation order.
The stage at time 1 is internal. Each fine cell gets its own portion.
The coarse cell gets the negative of the sum received on the other
side, in **extensive** variables. Divide by each volume only after
summing. On a same-resolution face straddling two clocks the same rule
applies, with one area.

Inside each candidate keep the current [spatial flux agreement](CODE.md#conservation-at-coarse-fine-faces)
at **every stage**. Use the fast integral on every face touching a fast
cell and the slow integral farther out. A slow cell can therefore have
a fast integral on one face and a slow one on another. Equivalently,
if its outward slow provisional integral was $\mathcal F_c$, correct
the provisional average by $-(\mathcal F-\mathcal F_c)/V_c$. This is
refluxing. It conserves because the adjacent extensive contributions
cancel. A final correction cannot repair incorrect states already fed
to a Riemann solver. The two complete stage calculations supply them.

For sources use quadrature on the selected local steps and include
the integral in the balance. A well-balanced discretization must keep
its flux-source cancellation through the same selection. Account
separately for floors, atmosphere resets, boundaries and regridding.
In the Butcher form used by TreeHydro a reset of an RHS input changes
the flux, whereas an accepted state reset adds a source to the budget.
If a reset at a fast midpoint persists in the second step, count it.
Discarded overlap states contribute no injection. A Shu–Osher update
that carries corrected stages forward needs its actual stage weights.

### Conservation and order

On a fixed grid the two integrals of a smooth flux are each locally
accurate to $O(H^{p+1})$ for an order-$p$ method. This follows by
appending $\dot J=\widehat F$ to the coupled ODE. Switching between
them can leave a difference of that size across a **single** cell,
hence $O(H^{p+1}/h)$ in its update. The common leading errors normally
cancel between nearby faces in a smooth region. Losing that cancellation
can cost one order at fixed CFL, especially for a stationary mode.

A test prescribes a spatially constant flux $t^4$ in one direction.
Its divergence is zero. RK4 uses Simpson quadrature. One full step
overestimates the integral by $H^5/120$ and two half steps by
$H^5/1920$. A cell between the choices gets a spurious increment of
magnitude $H^5/(128h)$ **every step**, despite exact conservation over
the domain. This isolates quadrature and requires no spatial
interpolation. Integrate a known uniform component identically on
all faces.

Use fast quadrature throughout the spatial transition. If a sharp
change of clock loses order, blend the two **face integrals** with a
shared smooth weight over a fixed physical width in the uniform region.
Where the leading errors vary smoothly, neighboring weights differing
by $O(h)$ restore the missing factor. Alternatively use one extra order
for both candidate integrals, with consistent stage data. For a compact
one-step alternative, [ADER-WENO with local time stepping](https://arxiv.org/abs/1212.3585)
predicts a local space-time polynomial on each side and integrates one
Riemann flux on every common subinterval. This is attractive for
high-order FV when overlap dominates. It changes the local time
discretization and needs a predictor of matching order for sources.

### A positivity failure and a repair

Even first-order upwind space plus two individually SSP methods can
fail. Consider positive unit-speed advection. Cell $i$ is the last
slow cell before the fast region, with a uniform slow stencil upstream.
Its incoming flux uses one SSPRK(3,3) step and its outgoing flux uses
two half steps. Put $\nu=H/h$. The outgoing integral reaches $i-5$
because the two three-stage quadratures together have six evaluations.
The incoming one cannot reach that far. The coefficient of $U_{i-5}$
in $U_i^{n+1}$ is exactly

$$
-\frac{(\nu/2)^6}{(3!)^2}=-\frac{\nu^6}{2304}.
$$

This follows from the highest power in $R_3(z/2)^2$, with
$R_3=1+z+z^2/2+z^3/6$. A single positive impulse there gives a negative
value for **every** positive step size. Moving the clock change merely
moves this counterexample. [Hoang et al.](https://arxiv.org/abs/1905.09705)
analyze a different predictor-corrector LTS construction for RKDG and
scalar conservation laws. Its stability results do not transfer to
this flux selection or to Euler flow.

For shocks use a low-order admissible update and **conservative convex
limiting** of the integrated correction. The following construction
gives an endpoint guarantee for a convex admissible set $\mathcal G$,
for example positive density and internal energy for ideal-gas Euler.

1. Construct a low-order solution $U^L$ and its integrated face fluxes.
   A local option holds each cell at its last accepted state over its
   local interval, evaluates piecewise constant Rusanov fluxes on the
   common subintervals, and accumulates them to either cell's next
   endpoint. This is first order. On a closed Cartesian cell the
   area-weighted outward normals sum to zero. With Rusanov speed
   $a_e$ and $\lambda_e=S_e\Delta t_e/V_i$ for each space-time piece
   $e$ of area $S_e$, its update is

   $$
   U_i^L=\left(1-\sum_e\frac{\lambda_e a_e}{2}\right)U_i+
   \sum_e\frac{\lambda_e a_e}{2}
   \left(U_{j(e)}-\frac{F(U_{j(e)})\cdot n_e}{a_e}\right).
   $$

   Here $U_{j(e)}$ is the neighbor's state for that piece.
   Use positive speeds for which the split states are admissible and
   impose $\sum_e\lambda_e a_e/2\le1$. This proves admissibility by
   induction from already accepted states for the homogeneous problem.
   A simpler reference is synchronized first-order substeps everywhere.
2. Let $d_{ie}$ be the signed difference of high- and low-order
   integrated contributions divided by $V_i$. Choose positive weights
   $\omega_{ie}$ summing to one per cell. Find the largest allowed
   $0\le\theta_{ie}\le1$ such that
   $U_i^L+\theta_{ie}d_{ie}/\omega_{ie}\in\mathcal G$.
   Use a positive margin for strict inequalities. Take the minimum
   from the two neighbors for each piece.
3. Use $U_i^L+\sum_e\theta_e d_{ie}$. It is a convex combination of
   admissible states, and $V_i d_{ie}=-V_j d_{je}$. The high-order
   method survives wherever all factors are one. Aggregate to common
   face intervals before differencing if the quadratures differ.

This applies the [convex limiting argument of Guermond, Popov and
Tomas](https://arxiv.org/abs/1807.02563) to a synchronization interval.
All trial fluxes must exist. Limit reconstructed states and check
every stage, including the fast midpoint and temporary slow stages,
**before** primitive recovery or an EOS call that requires admissibility.
If a candidate fails, revert to admissible lower-order stages or repeat
the window with the low-order method. Limit each accepted inner window
before using it for the next. Reconcile any outer correction with the
same face integral. Sources need their own admissibility condition.
Positivity alone implies neither an entropy inequality nor TVD. Test
entropy and shock profiles separately.

## OLDG waves

### Keep the spatial adjoints

For the flat, source-free central [OLDG derivative](https://arxiv.org/abs/1604.00075),
on a periodic mesh let $W$ be the volume quadrature and $M_c,M_f$ the
two face quadratures. TreeAMR uses coarse-to-fine tangential evaluation
$I_x$ and the [compatible restriction](CODE.md#operators)

$$
M_c R_x=I_x^T M_f,\qquad W D_j+D_j^T W=0 .
$$

The second identity is global. Use the same pair for $u$ and its
gradients. Preserve the elementwise $W$-orthogonal truncation $\Pi$
of $v$ at every use. Because it is a fixed linear projection and
$v^n=\Pi v^n$, projecting stage and final velocities is equivalent here
to evolving in the reduced velocity space.

Write $q_j=D_j u$. Then $\dot q_j=D_j v$ and
$\dot v=\Pi\sum_j D_j q_j$. In coordinates orthonormal in the spatial
mass matrices, with $B$ the stacked gradient restricted to allowed
velocities, this becomes

$$
y=(v,q),\qquad
\dot y=A y,\qquad A=\begin{pmatrix}0&-B^T\\ B&0\end{pmatrix},
\qquad E=\tfrac12\|y\|^2 .
$$

The auxiliary system is a device for analysis. Recover $u$ by
integrating $v$, including its spatial mean. Never invert $D$ to get
$u$. A component of the initial $u$ outside the velocity space can
remain fixed. Its contribution to $q$ still enters the force.

Even in space there is a limitation. The lumped restriction is exact
only through degree $P_{\mathrm{DG}}-1$ tangentially. Making both transfers
exact on degree $P_{\mathrm{DG}}$ with the same two diagonal norms would
force the two quadratures to agree on the squared norm of every such
polynomial, which they do not. Compare with the existing global-step
error in 2D, including the known loss near refined faces
([element operators](CODE.md#open-questions)). Changing time integration
cannot remove it. Do not silently switch the coarse ghost to the exact
$L^2$ projection used for coarsening.

### Explicit candidate

This is the unmodified RK4 baseline. See [OLDG subcycling at a single
interface](OLDG-SUBCYCLING.md) for the alternatives, including a
different slow polynomial and a solve confined to the interface.
The [eighth-order study](OLDG-EIGHTH-ORDER.md) treats eight-point
elements, including Cooper–Verner RK8 and a comparison with global RK4.

For each complete RK4 candidate accumulate the stage quadrature of
$v$ and $q$ over $H$. Choose one pair of integrals $J_v,J_q$ per element,
using both half steps in the fast region. Form

$$
u^+=u^n+J_v,\qquad q^+=q^n+D J_v,\qquad
v^+=v^n+\Pi\sum_j D_j J_{q_j}.
$$

Both spatial derivatives act on the **assembled** integrals. This keeps
$q^+=D u^+$ at synchronization, preserves the periodic mean of $v$, and
includes the response of the slow side to the fast motion. In every
stage used in the quadrature, compute $q=D u$ from that candidate and
exchange it before the second derivative. Holding the slow gradient
fixed during a fast step breaks this construction.

In the energy coordinates define the polynomial $Q(z)=(R(z)-1)/z$
by continuity at zero. Set

$$
Q_c=Q(Z),\qquad Q_f=\tfrac12 Q(Z/2)(I+R(Z/2)),\qquad
G=I+Z\big[Q_c+P(Q_f-Q_c)\big].
$$

Here $P$ selects the same elements for each field and preserves
truncation. The distinction between $ZP$ and $PZ$ matters. For example,
the naive endpoint selection in $(u,v)$ gives the same gradient rows
but replaces the velocity rows by those of $(I-P)R(Z)+P R(Z/2)^2$.

Writing the extra term as
$P(R(Z/2)^2-R(Z))+H[A,P]\,(Q_f-Q_c)$ explains a useful sufficient
consistency condition. The quadrature difference starts at $Z^4$.
If $\|H A\|$ stays bounded, the exact semidiscrete solution has
uniformly bounded derivatives through order five, and $\|[A,P]\|$
is bounded, the local time error is $O(H^5)$ in the energy norm.
The last bound holds for a smooth, fixed-width transition with
elementwise weights varying by $O(h)$ between neighbors, fixed
polynomial degree and a local first derivative of size $O(1/h)$.
It can fail for a sharp switch. To turn this estimate into fourth
order, one still needs a uniform bound on powers of $G$.

**Stability remains a separate test.** Global RK4 contracts this norm
for $H\|A\|\le\sqrt8$ by the imaginary-axis stability polynomial.
Neither selected update is a single polynomial in $A$. Spatial
adjointness and sharing $J_v,J_q$ do not guarantee that the two sides
do equal and opposite work. Even exact cancellation of stage work
would leave the RK time-discretization defect. For a tested linear
mesh, a sufficient certificate is a positive matrix $S$ with
$G^* S G\preceq S$ and upper and lower bounds on $S$ independent of
resolution in energy coordinates. For changing clocks one needs a
common bound on products, not just individual spectral radii.

### An energy-conserving reference

This proposed time discretization uses the same idea as the spatial
adjoint pair. Related work on common time windows and projected interface
data includes [Connors and Sockwell](https://arxiv.org/abs/2112.06099).
The derivation here is for the skew system above.

On the synchronization interval give each element a continuous trial
polynomial $Y$ of degree $s$ **per local step**, continuous also at the
fast midpoint. Let $T$ be the orthogonal projection in time onto
elementwise polynomials of degree $s-1$ separately on each local step.
Solve together for the coefficients satisfying

$$
Y(t_n)=y^n,\qquad Y'=T A T Y .
$$

Equivalently the projected states $w=T Y$ satisfy
$w=y^n+T J T A w$, where $J$ integrates from $t_n$ to the running
time. The endpoint is $y^+=y^n+\int A w\,dt$. Thus
$u^+=u^n+\int w_v\,dt$ maintains gradient compatibility at synchronization.
The fast midpoint need not coincide with the gradient of a separately
sampled coarse displacement. This is an implicit solve over the interval.
One predictor pass does not satisfy the equations.

On a face, restrict a slow test polynomial to both halves by $I_t$,
and project the broken fast polynomial back by $R_t$. With time mass
matrices $N_c,N_f$ including the actual step lengths, use
$N_c R_t=I_t^T N_f$. In orthonormal bases this is just a transpose.
Integrate products on the **intersection** of the local intervals.
For the linear, constant-coefficient problem $s$ Gauss nodes per half
integrate products of the test functions exactly. Forming $T Y$ also
requires exact trial-test moments, of degree at most $2s-1$.
The space-time transfer is the tensor product with $I_x,R_x$.
The same time functions must occur in the two opposite work terms.

Since $T$ is self-adjoint,

$$
E^+-E^n=\int Y^T T A T Y\,dt=\int (T Y)^T A(T Y)\,dt=0 .
$$

This identity holds whenever the algebraic equations are solved.
A residual $r=Y'-T A T Y$ contributes $\int Y^T r\,dt$. For an
energy-dissipative linear spatial operator the equality becomes an
inequality. For forcing, include the matching projected source work.
A moving mesh, nonlinear coefficients, nonorthogonal truncation or
radiative boundaries require their own balance. Orthogonal projection
in time alone cannot repair an unstable spatial coupling.

**Order on a fixed mesh.** For $s=2$, the endpoint Taylor coefficients
through degree four are exact. Expand in powers of $H A$ on the unit
interval. Each order-$k$ term has $k$ factors of $A$ separated by
$k-1$ integrations, with projections inserted and a final integral.
Constants pass through $T$. For $k\le4$, remove projections from the
right and the left using $J1=t$ and $J^*1=1-t$. With at most three
internal integrations every projection can be reached from one side
with at most a linear polynomial. The coefficients are $A^k/k!$.
This argument does not bound the fifth-order constant as $h$ shrinks.

**A sufficient joint-refinement estimate.** To guarantee temporal
order four under conservative assumptions, use $s=5$ (quartic tests)
on both clocks. Here is a deliberately non-sharp bound. Use normalized
time $L^2$ norms over a window, assume $\|H A\|\le C$ and uniformly
bounded time derivatives through $s+1$ of the exact semidiscrete
solution $y$. Require a uniformly bounded inverse of $I-T J T A$
on the projected space. For example $\|J\|\le H$ and
$H\|A\|\le\eta<1$ suffice by a geometric series. That sufficient
condition can be quite restrictive. At larger CFL the inverse bound
must be checked independently.

Start from exact data and compare with $Y_*=y^n+J T y'$.
Its endpoints are exact, $\|Y_*-y\|=O(H^{s+1})$ and
$\|y-TY_*\|=O(H^s)$ by local polynomial approximation. The residual
$T A(y-TY_*)$ is $O(H^{s-1})$. The bounded solve and one integration
give an endpoint defect $O(H^s)$. Energy stability accumulates these
to at most $O(H^{s-1})$ over a fixed time. This gives fourth order
for $s=5$ without assuming commuting projections. It is a bound on
time error relative to the semidiscrete solution. Rough initial
projections, unresolved modes or repeated regridding can invalidate
the derivative bounds. This sufficient estimate is for fixed step
ratios. In a deep hierarchy the bound on the largest time step times
the finest spatial frequency may be too large to be useful.

## Matrix experiments

These are independent Float64 calculations on prescribed matrices.
They exercise **the numerical couplings only**. There is no TreeAMR
time stepper in these tests. Operators, masks and normalizations are
specified here so the experiments can be repeated. In the convergence
tables the change of clock coincides with the spatial interface to
stress the coupling. These short tests do not select a production CFL.

### Wave and transport

On a periodic interval of length 2, one half has $n$ coarse intervals of
width $h=1/n$, the other $2n$ fine intervals of width $h/2$. Use
$H=h/2$, unit speed and final time $1.25$. The traveling wave is
$u=\sin(\pi(x-t)+0.3)$, with $v=u_t$. Put the fine vertices on
$[0,1]$, including both endpoints. In a row of the centered Laplacian
use that vertex's spacing. Inject on coincident nodes and fill missing
half points by centered four- or six-point Lagrange interpolation for
second- or fourth-order differences respectively. Apply the matrix
$G$ from [finite-difference waves](#finite-difference-waves).

For scalar transport put the coarse cells first. Use exact initial cell
averages of the same sine. For positive speed reconstruct each outgoing
face by the degree-four polynomial matching the five actual cell
averages centered on the upwind cell. This deliberately high spatial
order exposes temporal error. With $D$ the negative finite-volume
divergence, $F$ this face reconstruction and $Z=HDF$, set
$Q_3(z)=1+z/2+z^2/6$. The slow and fast face integral matrices are
$H F Q_3(Z)$ and $(H/2) F Q_3(Z/2)(I+R_3(Z/2))$. Choose the fast row
on every face touching a fast cell. Apply $D$ to the selected integrals
and add the identity.

| $n$ | Wave, second order, max error in $u$ | Wave, fourth order, max error in $u$ | Fourth order, max error in $v/\pi$ | Transport, max error in cell averages |
|---:|---:|---:|---:|---:|
| 16 | 5.70e-3 | 3.08e-5 | 2.24e-5 | 1.25e-4 |
| 32 | 1.48e-3 | 2.08e-6 | 1.47e-6 | 1.43e-5 |
| 64 | 3.78e-4 | 1.34e-7 | 9.34e-8 | 1.74e-6 |
| 128 | 9.53e-5 | 8.53e-9 | 5.89e-9 | 2.17e-7 |
| Last rate | 1.99 | 3.98 | 3.99 | 3.00 |

At $n=128$ the fourth-order wave's $u$ error with two global half steps
was $7.82\,10^{-9}$. For transport, with volumes $w$ in units of $h$,
$\|w^T(G-I)\|_\infty$ was below $1.5\,10^{-16}$ throughout. As a
negative control, selecting endpoint rows with the same right-face mask
gave $0.043$. With piecewise constant reconstruction and $n=16$, the
predicted negative coefficient at distance five was $-6.782\,10^{-6}$
and the most negative matrix entry was $-1.289\,10^{-4}$. Conservation,
smooth order and positivity are independent tests.

### Two-dimensional wave spectrum

Extend the vertex mesh above to a straight refined stripe. Factor out
$\exp(\mathrm i\theta y/h)$ in the tangential direction. Per normal
coordinate retain one amplitude on the coarse grid and **two** on
the fine grid, one for each parity of the tangential fine index.
This retains the aliased mode. For a fine ghost interpolated from
coarse data, use the tensor product of the normal interpolation above
with injection at even tangential indices and the corresponding
Lagrange midpoint formula at odd ones. At $\theta=0$ take the quotient
by spatially constant $u$ and $v$ to exclude uniform drift.

I sampled $\theta=j\pi/32$ for $j=0,\ldots,32$, $n=12,24$, and
$H/h=0.25,0.5,0.75$ plus 0.95 for second order or 0.85 for fourth.
For spatial order $k$ the fast strip included 0, 1, or $2k$ additional
coarse planes on each side, with global half steps as a control.
No sampled amplification matrix had a spectral radius above one.
This checks normal and tangential coupling for straight interfaces.
It leaves nonnormal growth, unsampled frequencies and corners open.

### OLDG amplification

Use the same interval with $n$ coarse and $2n$ fine **elements**,
degree 3 and periodic central fluxes. On the reference interval
$[-1,1]$ use GLL nodes $\{-1,-1/\sqrt5,1/\sqrt5,1\}$ and weights
$(1,5,5,1)/6$. Use the wide derivative on each element with central
neighbor contributions and the normalized Legendre modes 0–2 for
the velocity. In detail, for the diagonal nodal mass $W$ and the
orthonormal velocity columns $V$ in mass-scaled coordinates, form
$B=W^{1/2}D W^{-1/2}V$. This gives a skew matrix of size $21n$.
Set $H=C h/16$ and let $b$ be the number of coarse elements at
**each** interface additionally taking two half steps.

| $n$ | $C$ | $b$ | Method | $\rho(G)$ | $\|G\|_2$ | $\|G^{100}\|_2$ |
|---:|---:|---:|---|---:|---:|---:|
| 8 | 4.5 | all | Two global RK4 half steps | 1 | 1 | 1 |
| 8 | 4.5 | 0 | Select $u,v$ endpoints | 1.23439 | 2.00787 | 1.96e9 |
| 8 | 4.5 | 0 | Select $J_v,J_q$ | 1.05573 | 2.16994 | 696 |
| 8 | 4.5 | 1 | Select $u,v$ endpoints | 1 | 1.04630 | 1.00199 |
| 8 | 4.5 | 1 | Select $J_v,J_q$ | 1 | 1.00579 | 1.000002 |
| 16 | 4.5 | 4 | Select $J_v,J_q$ | 1 | 1.00545 | 1.000002 |
| 8 | 0.5 | 0 | Select $J_v,J_q$ | 1 | 1.0000094 | 1.000013 |

The entries shown as 1 are rounded. Norms refer to amplitude, so
the largest possible energy ratio is the **square** of the norm.
The large $C$ is a stress test. The example rejects direct endpoint
selection as a generally stable OLDG rule. Separating the two boundaries
removes the observed growing mode here. Even then the norm exceeds one.
The absence of a growing eigenvalue in this sample proves no uniform
power bound.

### OLDG temporal accuracy

For the projected method with $s=2$, $n=8$ and $b=0$,
$\|G^T G-I\|_2<6\,10^{-16}$ for $C=1/2,1/4,1/8,1/16$. At fixed
final time $h/32$ the operator errors against the exact matrix
exponential were $8.15\,10^{-6}$, $5.12\,10^{-7}$, $3.21\,10^{-8}$
and $2.01\,10^{-9}$. This is the expected fourth order at fixed mesh.

Now fix $C=4$, $b=0$ and final time 1. Evolve the pair of positive
frequency modes near $3\pi$ (the fifth and sixth smallest positive
singular values of $B$). For $B v_k=\sigma_k u_k$ use columns
$(v_k,-\mathrm i u_k)$ and compare with multiplication by
$\exp(\mathrm i\sigma_k t)$. This removes spatial truncation error
from the comparison, even though the spatial spectrum changes. Report
the relative Frobenius norm of the two-column error in energy
coordinates.

| $n$ | Explicit $J_v,J_q$ | Projected $s=2$ | $s=3$ | $s=4$ | $s=5$ |
|---:|---:|---:|---:|---:|---:|
| 8 | 3.57e-4 | 1.38e-4 | 7.97e-7 | 3.34e-9 | 9.22e-12 |
| 16 | 2.23e-5 | 1.74e-5 | 8.17e-8 | 1.82e-10 | 2.61e-13 |
| 32 | 1.40e-6 | 3.05e-6 | 6.29e-9 | 7.00e-12 | 6.50e-14 |
| 64 | 8.72e-8 | 5.66e-7 | 5.66e-10 | 3.39e-13 | 1.36e-13 |

The last rates are about 4.00, 2.43, 3.47 and 4.37 respectively for
the first four columns. The last column reaches the numerical error
floor. Thus two time modes suffice for energy and fixed-mesh fourth
order but fail the combined fourth-order test. Four modes are promising
in this example. Five give the sufficient estimate above under its
hypotheses. The small-step sufficient inverse bound was **not** assumed
to hold at $C=4$.

## Choosing a method

* For explicit waves start with RK4 overlap. Compare the stage
  reconstruction of [Ji et al.](https://arxiv.org/abs/2503.09629)
  when the dependence regions are too expensive. Use the same
  semidiscretization and equal accuracy in both comparisons.
* For hydro keep shared integrals and the admissibility check regardless
  of how the states are predicted. If small patches leave little slow
  interior, prioritize a local space-time predictor. For smooth systems
  with usable histories, [Throwe and Teukolsky](https://arxiv.org/abs/1811.02499)
  give a conservative high-order multistep alternative. Regridding and
  limiter events complicate its history and startup.
* For OLDG use the five-mode mortar as the reference for subcycling
  and the projected method for exact energy conservation. Compare
  [coincident-interface methods](OLDG-SUBCYCLING.md) before paying for
  coarse elements at the fast rate. For a fixed linear, undamped second-order
  operator, also compare the [fourth-order modified-equation LTS of
  Grote and Mitkova](https://arxiv.org/abs/1205.0654). In reduced
  coordinates the homogeneous dynamic stiffness is $B^T B$.
  A fixed displacement component outside the reduced space contributes
  forcing. Two-step methods need consistent startup, velocity recovery
  and a restart after mesh changes. Check the modified discrete energy
  and scan the **interior** of the CFL interval. [Stabilized leapfrog
  LTS](https://arxiv.org/abs/2005.13350) addresses isolated resonances
  at second order. [Inhomogeneous wave results](https://arxiv.org/abs/2409.18085)
  also motivate testing smooth transitions when a source crosses a
  boundary. Neither result certifies fourth-order OLDG.
* If only fewer coarse RHS evaluations are required, [fourth-order
  paired explicit RK](https://arxiv.org/abs/2408.05470) is a useful
  comparator. It shares a macro step with different stage counts,
  without providing two accepted fine steps. [Interface monotonicity
  problems](https://arxiv.org/abs/2403.05144) remain relevant to hydro.

### Evidence needed before adopting a CFL

1. **Linear stability.** Scan step sizes from near zero to the uniform
   limit, multiple block sizes, two and three levels, both directions of
   crossing, corners, thin refined bands and tangential wave numbers.
   Remove the physical constant-displacement drift where appropriate.
   Check spectra, singular values and long products in a physical norm.
   Inspect transient growth and the location of the growing modes.
   Test repeated clock changes. A repeatable unstable mode disqualifies
   that configuration, even if a short smooth convergence test passes.
2. **Wave accuracy.** Run traveling packets through both interfaces at
   normal, oblique and grazing incidence. Measure reflected amplitude
   against global stepping on the same mesh, phase, and errors in $u,v$
   and gradients separately in the interface strip, interior and whole
   domain. Use $L^2$, maximum and energy norms at several fractions of
   a period. Include manufactured time-dependent boundary data and a
   source crossing the clock transition. Repeat for truncated OLDG at
   several degrees and with velocity truncation disabled.
3. **Hydro.** Use the uniform-flux and impulse tests above, then smooth
   Burgers and Euler entropy waves, a stationary contact, shocks and
   rarefactions crossing in both directions, and an oblique blast with
   near-vacuum states. Check admissibility at every stage and endpoint,
   entropy production, limiter activity and the extensive budget after
   subtracting physical fluxes and all measured injections. Require
   cancellation to accumulated rounding precision. Do not expect smooth
   convergence orders at shocks.
4. **Adaptivity.** First keep the mesh fixed. Then move only the clock
   change, then regrid at synchronized times. Measure energy and mass
   jumps separately across the time step and across the spatial remap.
   A regrid changes the OLDG quadrature and derivative. A new global
   energy identity does not follow from the fixed-mesh proof.

Until these checks pass, use global stepping for unsupported cases.
The particular outstanding questions are stability of explicit OLDG
coupling under changes of mesh or step, the error of the limited Euler update
through shocks and near vacuum, and whether deep hierarchies retain
enough slow interior to justify the overlap.
