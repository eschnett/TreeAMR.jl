# Eight-point OLDG with eighth-order subcycling

**Recommendation for fixed linear waves.** Keep the change of step at
the coarse-fine face. Use **eight temporal modes per trace** on a
space-time mortar when an accepted fine midpoint or a physical energy
estimate matters. Use **two eighth-order half steps and a matched
degree-13 coarse polynomial** for an explicit comparison. Both methods
use the same central spatial operator. Neither needs a strip of coarse
elements permanently on the fine clock.

Eight GLL points per direction mean $p=7$. With the standard OLDG
truncation, velocity has degree at most six per coordinate. The aim is
eighth-order **time** integration of that semidiscretization. A generic
eighth-order **solution** in the nodal norm is already ruled out by the
velocity space.

| Method | Stability for the model below | Main work per coarse interval |
|---|---|---|
| Matched Taylor | Power bounded for $H\|A\|\le\sqrt{41}$ | 13 slow and $2\times8$ fast operator applications |
| Matched Cooper–Verner | Same sufficient bound | 13 slow and $2\times11$ fast applications |
| Eight-mode mortar | Nonincreasing physical energy for local scaled frequencies up to 4.5 | Degree 17 on each local step plus a trace solve |
| Nine-mode reference | Nonincreasing physical energy for local scaled frequencies up to 3.25 | Degree 20 on each local step plus a larger trace solve |

These are polynomial degrees or stage counts. The explicit methods need
temporary overlap for powers of the full operator. The mortar requires
work moments and an accurate interface solve. No speedup has been
measured. These results are calculations for this design, without an
external mathematical review.

## What eight points change

Use the [fixed skew system and spatial SATs](OLDG-SUBCYCLING.md#spatial-problem-and-notation)
in mass-orthonormal coordinates. The coarse element has width $h$.
The fine width and time step are $h/2$ and $H/2$. Wave speed is one.

$$
 y=(v,q),\quad q=\nabla_h u,\quad
 A=\begin{pmatrix}0&-B^*\\B&0\end{pmatrix},\quad
 y'=Ay,\quad E=\tfrac12\|y\|^2,\quad Z=HA,\quad C=64H/h .
$$

Here $B$ acts on the allowed velocity space. Retain all gradient modes.
Both occurrences of the wide derivative use the same [adjoint spatial
transfers](CODE.md#operators). The factor 64 follows from $(p+1)^2$.
At fixed $C$ and element width the step is a quarter of the earlier
degree-three step. At fixed effective spacing $h/(p+1)$ it is half.

### A spatial accuracy ceiling

The [OLDG truncation in sections II.I–K](https://arxiv.org/pdf/1604.00075)
and the default TreeWaveOLDG scheme project $v$ into tensor degree six
at each stage. Write $\Pi$ for this orthogonal projection. At any time,

$$
 \|v_h-v\|_W\ge\|(I-\Pi)v\|_W .
$$

Also, $(I-\Pi)u_h$ stays at its initial value since $\dot u_h=v_h$.
For nodally exact initial displacement this gives a lower bound
$\|(I-\Pi)(u(t)-u(0))\|_W$ on its error. In one coordinate the coefficient
of $P_7$ for a smooth function is
$h^7 f^{(7)}(x_c)/(7!\binom{14}{7})+O(h^9)$ at element center $x_c$.
Generic solutions thus have at best seventh-order accuracy in these
norms. Special times, averages and other observables can behave differently.

There is a second issue in two or more dimensions. On a bisected
tangential line the compatible restriction $R_x$ and evaluation $I_x$
satisfy

$$
 R_x I_x P_7=\alpha P_7,\qquad
 \alpha=\frac{7+8\,2^{-14}}{15}=0.46669921875 .
$$

All lower modes are reproduced. The coarse squared GLL norm of $P_7$
is $2/7$, and the exact integral is $2/15$. On each half the leading
coefficient is reduced by $2^{-7}$, so the composite norm is the exact
integral plus $2^{-14}$ times the original quadrature error. Dividing
by the coarse norm gives $\alpha$. Compatibility with the mass
matrices fixes this result.

A check using the TreeAMR and TreeWaveOLDG element tables at 512 bits
used $f=e^{2\pi i y}$, constant in the normal direction. Its exact
normal derivative is zero. The coarse SAT lift is $28/h$ times the
trace mismatch. The last column counts one straight interface of
unit length.

| $1/h$ | Velocity projection error | $\|D_x f\|_\infty$ on coarse side | Volume $L^2$ contribution |
|---:|---:|---:|---:|
| 8 | 4.01e-9 | 1.27e-6 | 2.26e-8 |
| 16 | 3.14e-11 | 1.99e-8 | 2.51e-10 |
| 32 | 2.46e-13 | 3.11e-10 | 2.77e-12 |
| 64 | 1.92e-15 | 4.86e-12 | 3.07e-14 |

The observed orders are 7, 6 and 6.5. The last two describe a spatial
derivative defect before any time step. Propagation and cancellation
determine its contribution to the evolved error. For an eighth-order
solution target I would start by testing nine GLL nodes ($p=8$) and
separately checking the tangential transfer. A temporal mortar leaves
this spatial issue intact.

## The eight-mode mortar

Use the [forced polynomial responses and trace Schur system](OLDG-SUBCYCLING.md#space-time-mortar)
with $m=8$. Store a degree-seven time polynomial for velocity and normal
gradient on each side of the face, piecewise on the two fine steps.
Use the exact adjoint of time restriction in the physical time norm to
send moments back. This preserves the SAT work cancellation even for
different time steps.

Let $T_l(z)=\sum_{j=0}^l z^j/j!$. My preferred local response uses

$$
 R(z)=T_{16}(z)+\frac{47}{50}\frac{z^{17}}{17!}.
$$

Use precisely this polynomial for the endpoint **and** its tails for
all work moments. The fraction matters. For coefficient $\beta$ in
place of $47/50$ the leading term of $1-|R(\mathrm i x)|^2$ is
$2(17-18\beta)x^{18}/18!$. Plain $T_{17}$ therefore amplifies small
frequencies. With $47/50$ the degree-eight polynomial after removing
$x^{18}$ has strictly positive Bernstein coefficients in $x^2$ on
$[0,4.5^2]$. The smallest exceeds $2.49\,10^{-17}$ by rational
arithmetic. The local work identity gives

$$
 E^{n+1}\le E^n
 \quad\text{if}\quad
 \max(H\|D_c\|,(H/2)\|D_f\|)\le4.5 ,
$$

where $D_c,D_f$ are the principal skew blocks by clock. This statement
assumes an exact trace solve. Inexact residuals contribute the work
specified in [the energy argument](OLDG-SUBCYCLING.md#why-the-work-cancels).
The estimate is at synchronization. The fine midpoint is available
after solving the coupled system. Update $u$ using the same integrated
velocity as $q$ to preserve $q=\nabla_h u$ at synchronization.

### Storage

Per scalar wave and coarse face the maximum number of trace channels
is $r=7^{d-1}+8^{d-1}$. Count the normal gradient once. The fine time
polynomials can be eliminated before the solve.

| Dimension | Channels | Coarse unknowns $8r$ | Recoverable fine coefficients $16r$ |
|---|---:|---:|---:|
| 1D | 2 | 16 | 32 |
| 2D | 15 | 120 | 240 |
| 3D | 113 | 904 | 1808 |

These are counts of independent scalar coefficients before dependencies
shared by neighboring faces. The numbers do not include a solver
factorization. Faces interact via the interior response. In particular
the 3D figure does not imply a separate dense solve on each face.

### Why eight temporal modes suffice

The [general error estimate](OLDG-SUBCYCLING.md#solvability-and-order-under-joint-refinement)
gives order $m-1$ under joint refinement. Thus $m=9$ with $T_{20}$
is a useful eighth-order reference. The following refinement of the
argument gains one order with fixed step, fixed mesh and fixed two-clock
partition throughout each run. Require bounded semidiscrete time
derivatives through $m+1$, the local energy bounds above and

$$
 H\|A\|\le 2\pi-\delta,\qquad \delta>0
$$

uniformly in the mesh family. The latter is a sufficient condition for
the accuracy argument. Energy contraction does not require it.

Let $M$ map initial data to the combined step **average** of the local
work polynomials in the volume, averaging both fine halves. The step is
$G=I+ZM$. We first show that $M^{-1}$ is uniformly bounded.

Suppose otherwise, with $\|y\|=1$ and $My\to0$. Then $Gy-y\to0$, so
the total loss tends to zero. The uniform Schur bound ensures bounded
coefficients. Apply the local trial-polynomial argument from the
linked proof to this sequence. Strict loss away from zero frequency
forces $Z_{\mathrm{local}}d\to0$ for the highest trial coefficient $d$.
The two fine trials approach one polynomial because they see
restrictions of the same coarse forcing. Their combined mean agrees
with the mean of that polynomial up to vanishing error.

Consequently the joint trial $Y$ on the unit interval has
$Y(0)=y$, $Y(1)-Y(0)\to0$, $\int Y\to0$, and
$Y'=Z\mathcal P Y+o(1)$ in $L^2$, where $\mathcal P$ projects on
degree $m-1$ over the entire interval. Subtract the linear endpoint
mismatch and then the mean. Both corrections vanish in $H^1$. The
periodic Wirtinger inequality now gives

$$
 2\pi\|Y\|_{L^2}\le\|Y'\|_{L^2}+o(1)
 \le (2\pi-\delta)\|Y\|_{L^2}+o(1).
$$

This forces $Y\to0$, contradicting its unit start by norm equivalence
for fixed-degree polynomials. The argument is uniform in the spatial
dimension of the vector space.

Let $d_n$ be the average error of $M$ acting on exact starting data
relative to the exact step average. Polynomial reproduction of degree
$m-1$ and the bounded response give $d_n=O(H^m)$. Applying the same
argument to the time derivative gives $d_{n+1}-d_n=O(H^{m+1})$.
The local endpoint defect has the special form

$$
 Z d_n=(G-I)b_n,\qquad b_n=M^{-1}d_n .
$$

Summation by parts over $N$ intervals gives the accumulated defect

$$
 G^N b_0-b_{N-1}+
 \sum_{j=1}^{N-1}G^{N-j}(b_j-b_{j-1}) .
$$

Contraction bounds this by $O(H^m)$ for fixed final time. This proves
eighth-order time accuracy for $m=8$ under the stated assumptions. It
also gives fourth order with four modes under the analogous conditions.
For unrelated solve errors allow $O(H^9)$ per step in normalized force
coefficients for an eighth-order target. They need not telescope.

## An explicit eighth-order method

Take either $R=T_8$ for the autonomous linear problem or the
[eleven-stage Cooper–Verner method](https://epubs.siam.org/doi/10.1137/0709037)
for the two fine half steps. For the latter I used the positive
$\sqrt{21}$ branch in IMEXRungeKutta 1.4.0, checked against its
explicit tableau via $R_j=b^T A_{\mathrm{RK}}^{j-1}\mathbf{1}$. For $s=\sqrt{21}$,

$$
 R(z)=T_8(z)
 +\frac{-191+39s}{16934400}z^9
 +\frac{-91+19s}{59270400}z^{10}
 +\frac{49-11s}{67737600}z^{11}.
$$

The unmodified coarse RK8 step is an important control. Given $f(z)=R(z/2)^2$,
the fine time average is $(f(z)-1)/z$. The coarse analogue for $R$
differs at order $z^8$. Applying the assembled derivative at a sharp
clock switch can cost the extra power of $H$ needed for eighth order.

### Construct the coarse polynomial

Use the following recipe for **either** fine integrator.

1. Keep the coefficients of $f$ through degree nine, including its
   actual ninth coefficient. Write the remainder as
   $z^{10}(a(z^2)+z b(z^2))$.
2. Interpolate $a$ and $b$ separately by linear polynomials at $-16$
   and $-40$. This makes the coarse and fine maps agree also at
   $z=\pm4\mathrm i,\ \pm\sqrt{40}\mathrm i$. The resulting coarse
   polynomial $c$ has degree 13.
3. Let $Q$ be the orthogonal selector of coarse elements on both
   $v$ and $q$. Assemble the update from **averages**,

$$
 M_f=\frac{f(Z)-I}{Z},\qquad
 G=I+Z\left[M_f+Q\,\frac{c(Z)-f(Z)}{Z}\right]
   =f(Z)+ZQ Z^9 L(Z),\qquad L(z)=\frac{c(z)-f(z)}{z^{10}} .
$$

All quotients are polynomial. Update $u$ by $H$ times the velocity
part of the assembled average. This retains the gradient identity
and the periodic mean. Powers act on the full spatial operator, so
overlap is temporary and must cover the dependence of both candidates.
The internal fine midpoint belongs to the fast candidate. Only the
synchronized endpoint is accepted.

For $T_8$ this reduces to

$$
 L(z)=-\frac{(z^2+16)(z^2+40)(z^2+32z+648)}{106542032486400}.
$$

The interpolation points were chosen to control the stability
inequality below. They are independent of the spatial degree. A
different RK8 tableau changes the polynomial and requires a new check.
Even when Cooper–Verner is used, the modified slow step and the
coupling here are derived for a fixed linear system. They do not
supply nonlinear Runge–Kutta order conditions.

### Stability and accuracy

The following is a mesh-independent sufficient bound for both choices.
For $z=\mathrm i x$ write $d=1-|f|=1-|R(\mathrm i x/2)|^2$.
The accompanying exact calculations verify that for $0< x^2\le41$,

$$
 d>0,\qquad |c-f|\le\gamma d,\qquad
 \gamma=\begin{cases}5/6&\text{Taylor},\\2/3&\text{Cooper–Verner}.\end{cases}
$$

Specifically, with $t=x^2$, test positivity of $p(t)=d/x^{10}$ and
$\gamma^2 p(t)^2-|L(\mathrm i x)|^2$ by Bernstein coefficients on
subintervals of $[0,41]$. For Cooper–Verner the arithmetic is exact
in $\mathbb Q(\sqrt{21})$. The limit of $p$ at zero is positive.

To apply the [similarity proof](OLDG-SUBCYCLING.md#a-power-bound-independent-of-the-mesh),
put $M_j=M_f+Z^j Q Z^{9-j}L$ for $j=1,\ldots,4$ and
$P=M_1 M_2 M_3 M_4$. Then

$$
 GP=P\{f(Z)+Z^5 Q Z^5 L\}.
$$

Each $M_j$ is uniformly invertible. After factoring out $M_f$,
the inverse identity for $I+UV$ reduces the remaining inverse to
$I+Q(c-f)/(f-1)$, whose perturbation has norm at most $\gamma$.
The ratio at zero is removable. Conjugate the balanced expression
in braces by the positive spectral multiplier $S=\sqrt d/|x|^5$
with its continuous value at zero. This gives
$f+\sqrt d\,K_0\sqrt d$ with $\|K_0\|\le\gamma$, a contraction by
the same isometry argument as before. All similarity factors and
their inverses are uniformly bounded on the compact interval.

Thus $\sup_k\|G^k\|$ is bounded independently of the mesh for
**$H\|A\|\le\sqrt{41}\simeq6.403$** with the operator, mask and step
fixed during the run. Physical energy may grow transiently. Since
$G-f=ZQ Z^9 L$, uniformly bounded ninth derivatives give $O(H^9)$
local error and eighth order over fixed physical time. No smooth
transition of the clock selector is assumed.

## Numerical checks

Use fixed periodic stripes with $n$ coarse elements on one half of
the length-two normal interval and $2n$ fine elements on the other.
Both clock changes are on spatial refinement faces. In 2D repeat a
coarse tangential width with Bloch phase $\exp(\mathrm i\theta)$,
retaining both fine children and the full tensor-product transfer.
These are prescribed matrix tests. All errors below use mass-scaled
$(v,q)$ coordinates.

### Stability near the interface

For $n=8$ in 1D and $C=4.5$ we have $H\|A\|=5.12825$.
“Ordinary” denotes selection of time integrals from the same method
on each clock. Both global two-half-step controls are stable.

| Coarse and fine combination | $\rho(G)$ | $\|G\|_2$ | $\|G^{100}\|_2$ |
|---|---:|---:|---:|
| Ordinary Taylor 8 | 1.04109 | 1.22716 | 60.66 |
| Matched Taylor 8 | 1 | 1.000000164 | 1 |
| Ordinary Cooper–Verner 8 | 1.04407 | 1.26286 | 91.10 |
| Matched Cooper–Verner 8 | 1 | 1.000000081 | 1 |
| Eight-mode mortar, degree 17 | $\le1$ | 1 | $\le1$ |

Values near one are rounded. The inequalities in the last row use
the energy estimate. Norms are amplitude gains, so their squares
are energy gains. At $C=5.5$ the matched Taylor and Cooper–Verner
one-step norms were 1.00000350 and 1.00000199, still within the
power-bound regime. These large $C$ values are stress tests.

The local polynomial strongly affects the 2-norm condition number of
the mortar Schur solve. All rows below use eight modes and the same
orthonormal time basis.

| Geometry | $C$ in 1D or $C\sqrt2$ in 2D | $T_{16}$ | Modified degree 17 |
|---|---:|---:|---:|
| 1D | 4 | 8.03 | 2.44 |
| 1D | 4.5 | 15.28 | 2.73 |
| 1D | 5.5 | 46.72 | 3.49 |
| 2D, $\theta=\pi$ | 4.5 | 13.34 | 1.97 |
| 2D, $\theta=\pi$ | 5.5 | 44.24 | 2.75 |

The 2D stress test used $n=2$, hence 240 mortar unknowns over two
interfaces per frequency. At $\theta=\pi$ and $C\sqrt2=4.5$ ordinary
Cooper–Verner gave $\rho=1.08611$, the matched version gave a one-step
norm of 1.000000027 and the mortar norm was within $6\,10^{-15}$ of
one. Ordinary Taylor also grew for each sampled phase $0,\pi/2,\pi$.
The matched Taylor one-step norms were below 1.0000001 at all three.

### Smooth semidiscrete modes

Use the pair near frequency $5\pi$ in 1D, $C=4$ and final time one.
Errors are relative to exact semidiscrete evolution. Compare the two
columns together in the Frobenius norm.

| $n$ | Matched Taylor | Matched Cooper–Verner | Eight-mode mortar, degree 17 |
|---:|---:|---:|---:|
| 4 | 2.24e-12 | 2.82e-12 | 2.77e-18 |
| 8 | 8.71e-15 | 1.10e-14 | 1.04e-20 |
| 16 | 3.40e-17 | 4.29e-17 | 2.18e-23 |
| 32 | 1.33e-19 | 1.68e-19 | 7.36e-26 |

In 2D take $\theta=\pi/n$ for a fixed physical tangential wave number,
the pair near $\sqrt{10}\pi$, $C=3.2$ and final time $1/4$.

| $n$ | Matched Taylor | Eight-mode mortar, degree 17 |
|---:|---:|---:|
| 2 | 3.90e-13 | 5.49e-19 |
| 4 | 1.51e-15 | 1.72e-21 |
| 8 | 5.91e-18 | 4.74e-24 |

The explicit error falls by about $2^8$ per doubling. Mortar errors
for these modes are even smaller and their ratios vary. Inferring a
stronger general convergence rate from those ratios would be premature.

**How the small numbers were obtained.** These are estimates of
discretization error in exact arithmetic. Direct Float64 evolution
already plateaus around $10^{-14}$ to $10^{-13}$ in 1D. For an
eigenvector $y$ with $Zy=zy$, evaluate the local defect after
canceling the low Taylor terms analytically. For the mortar, subtract
the degree-$(m-1)$ Taylor trajectory. Its residual leaves a normalized
forcing $m s^{m-1}y$ times $z^m/m!$. Apply the zero-start coupled
response to that forcing and subtract its exact exponential response
before restoring the factor $z^m/m!$. Propagate the resulting defect
with $G$ and the exact eigenphase. This avoids subtracting two
order-one final states.

A direct 192-bit step on the 1D matrices, refining the invariant pair
after promoting the spatial factors, independently gave relative
one-step mortar errors $4.4431\,10^{-18}$, $1.2031\,10^{-20}$,
$3.3065\,10^{-23}$ and $9.1215\,10^{-26}$. These agree with the
factored calculation. The 2D measurements use the factored method
only. They do not indicate achievable floating-point solution accuracy.

### A sampled travelling wave

For a more physical test take $k=5\pi$ and $u=e^{\mathrm i k(x+t)}/(\mathrm i k)$
on the length-two 1D mesh. Initialize $u$ at the nodes, project
$v=e^{\mathrm i kx}$ to degree six and set $q=D_h u$. Evolve to time
one. The spatial column compares exact semidiscrete evolution of those
data with the continuum $(v,q)$. All other columns measure the time
error against that semidiscrete reference, normalized by the same
continuum norm. Take $C=4$, with global methods taking two half steps.

| $n$ | Spatial | Global RK4 | Global CV8 | Matched CV8 | Mortar 8, degree 17 |
|---:|---:|---:|---:|---:|---:|
| 4 | 1.22e-3 | 1.05e-4 | 2.26e-6 | 2.31e-6 | 2.10e-11 |
| 8 | 1.68e-5 | 2.07e-6 | 2.50e-8 | 2.56e-8 | 2.59e-13 |
| 16 | 1.41e-7 | 1.16e-7 | 2.44e-10 | 2.50e-10 | 3.96e-14 |
| 32 | 1.21e-9 | 7.25e-9 | 2.21e-12 | 2.27e-12 | 8.73e-14 |

Here CV8 denotes Cooper–Verner. The mortar column uses direct Float64
evolution and the last entries are roundoff limited. At $n=32$ the
matched Taylor time error was $1.97\,10^{-12}$. Decreasing $C$ to
0.5 gave $1.83\,10^{-12}$ with global RK4, at eight times as many
half steps. These comparisons count steps, without a runtime model.

The matched CV8 errors are within 3% of global CV8. Their last
refinement rate is about 6.8. The projected travelling wave contains
mesh-scale components. In fact
$\|A^9y_0\|/(k^9\|y_0\|)$ grew from about $9.4\,10^5$ to
$2.5\,10^7$ over the four meshes. Smooth continuum initial data
do not by themselves justify uniform semidiscrete derivative bounds.
The two tests answer different questions. The eigenmodes isolate time
order. The sampled wave shows when time error matters for a PDE run.

## Decision

For this fixed linear model, **test matched Taylor first for economy**
and use **the eight-mode mortar with modified degree 17 as the
physical-energy reference**. Keep the matched Cooper–Verner construction
for comparisons using an actual RK8 fine step. The unmodified coarse
and fine RK8 pair can fail even at a spatially energy-stable SAT face.

The decision depends on the required output. An accepted fine midpoint
favors the coupled mortar. If only synchronized output is needed,
matched Taylor saves three of sixteen linear operator applications
in a uniform slow interior. At small $C$ the global RK4 reference
may already be sufficiently accurate. Cost at equal solution error
should decide between them.

All proofs here assume a fixed, linear, skew-adjoint wave operator.
They cover neither nonlinear sources nor changes of mesh or mask.
The tests do not cover general 3D forests, corners or multiple nested
clock changes. The spatial restriction and velocity truncation remain
independent limits on accuracy.
