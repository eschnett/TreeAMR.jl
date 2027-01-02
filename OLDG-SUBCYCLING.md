# OLDG subcycling at a single interface

**Numerical proposal for linear waves.** Keep the change of time step
at the coarse-fine face. With storage for mortar elements, my first
choice for a stability reference is a **space-time mortar with five
temporal coefficients per trace**. It takes one coarse step and two real
fine steps. Only the interface traces have to be solved for. The
polynomial updates inside the two regions are explicit.

The main comparison here targets fourth order in time. For eight GLL
nodes per direction, see [eighth-order subcycling](OLDG-EIGHTH-ORDER.md)
for a sharper order argument, a matched RK8 construction and tests
with a sampled travelling wave.

For an economical, fully explicit comparison use a **degree-seven coarse
polynomial matched to two RK4 half steps**. This preserves the original
central spatial operator and needs no persistent history. A third option
is especially cheap if only synchronized output is needed.

| Alternative | Fine midpoint | Stability statement for fixed linear OLDG | Main cost or limitation |
|---|---|---|---|
| [Space-time mortar](#space-time-mortar) | Yes, coupled to the coarse trace | Nonincreasing physical energy under a local spectral condition | A trace solve and higher polynomial degree |
| [Matched polynomial](#a-fully-explicit-one-step-alternative) | Internal to the fast calculation | Uniform power bound for $H\|A\|\le5.2$ | Seven slow operator applications, eight fast, plus temporary overlap |
| [Selective two-step recurrence](#when-only-synchronized-output-is-needed) | No | Positive modified energy under block spectral bounds | Startup, velocity recovery and treatment of the mean |
| [SAT corrections to ordinary RK4](#what-sat-alone-buys) | Internal | Some stable samples and counterexamples | Tuning by spectrum alone misses large transient growth |

The estimates below are derivations for this proposal. They have
numerical checks, but have not had an external mathematical review.
The [experiments](#numerical-comparison) use small prescribed matrices,
including a 2D nonconforming stripe. There is no change to TreeAMR's
current global integrator. No production CFL or speedup has been
established.

## Spatial problem and notation

Use the [central OLDG formulation](SUBCYCLING.md#oldg-waves) with a
fixed mesh, quadrature and velocity truncation. In the quadrature norm,
express $v$ in an orthonormal basis of the allowed velocity space.
Keep all components of $q=\nabla_h u$. In these coordinates

$$
 y=(v,q),\qquad y'=A y,\qquad
 A=\begin{pmatrix}0&-B^*\\B&0\end{pmatrix},\qquad
 E=\tfrac12 y^*y .
$$

$B$ is the stacked wide derivative from the velocity space into the
gradient space. The adjoint includes the effect of projecting the
velocity RHS. A time-independent component of $u$ outside the velocity
space still contributes to $q$. We assume periodic boundaries or an
equivalent skew-adjoint closure. For complex Fourier modes use conjugate
transposes and real parts of inner products.

Both occurrences of the wide derivative use the same [spatial
transfer pair](CODE.md#operators), $M_c R_x=I_x^* M_f$. This is the
nonconforming extension of the central SBP interface in
[OLDG](https://arxiv.org/abs/1604.00075). Its face contributions
can be written as simultaneous approximation terms (SATs).
The energy failure of the
[unmodified RK4 combination](SUBCYCLING.md#oldg-amplification)
occurs even with this exact spatial identity. The missing condition is
agreement of the **work over the time interval**.

For example, orient the normal from the coarse side to the fine side.
For a scalar derivative along this normal, let $F_c,F_f$ extract face
values and $W_c,W_f$ be the volume masses. Add the following SATs
to the two element-local derivatives of a field $a$ before truncation.

$$
 \tfrac12 W_c^{-1}F_c^*M_c(R_x F_f a_f-F_c a_c),\qquad
 -\tfrac12 W_f^{-1}F_f^*M_f(I_x F_c a_c-F_f a_f).
$$

The self terms cancel the corresponding SBP boundary terms in the
symmetric part. The cross terms are negative adjoints. Use these
derivatives for $a=v$ and for $a=q_n$ measured in the same orientation.
In the time mortar below, the self terms stay on their local clocks.
The cross terms use adjoint projections in time as well as in space.

### What to put on a mortar

Reorder the complete mass-scaled state by time step, putting **both**
$v$ and $q$ of an element on its clock. For one interval of length $H$
write

$$
 A=\begin{pmatrix}D_c&-K^*\\K&D_f\end{pmatrix},\qquad
 D_c^*=-D_c,\quad D_f^*=-D_f,\qquad K=U\Sigma V^* .
$$

Here $D_c,D_f$ are principal blocks of the coupled first-order matrix,
including all same-clock neighbors. The factorization separates trace
extraction, spatial transfer and lifting. For analysis choose orthonormal
columns of $U,V$ and positive singular values in $\Sigma$. Only nonzero
face couplings enter. A local realization can instead use the existing
weighted face maps and their adjoints. A global SVD is unnecessary.
Do not drop nonzero modes to compress the interface without rechecking
consistency.

A mortar holds velocity and normal-gradient traces, including their
orientation and tangential projection. Use one coarse face and its
fine subfaces as the spatial support. Store one degree-$(m-1)$
polynomial on the coarse interval and a broken polynomial of the same
degree on the two fine halves. They represent projected **moments**,
not samples at RK stage times. Only one set of $mr$ scalar coefficients
must remain in the linear solve, where $r=\operatorname{rank}K$.
The second set of $2mr$ coefficients is recovered by substitution.
The mortar carries no extra physical mass or evolving surface energy.

For tensor degree $p$ with velocity truncated to $p-1$ in each
direction, the coarse trace provides at most
$p^{d-1}+(p+1)^{d-1}$ channels per face. For $p=3$ and $m=5$ this is
10, 35 and 125 scalar unknowns per coarse face in 1D, 2D and 3D
respectively, before any dependencies between faces are removed.
There may be several fields. Neighboring mortars generally interact
through the interior response, especially in tangential directions.

This factorization preserves the current lumped restriction. More
storage by itself does not raise its tangential exactness from $p-1$
to $p$. Achieving that while retaining energy stability is a separate
spatial problem, potentially involving [degree-preserving SBP
operators](https://arxiv.org/abs/1611.00979) with different norms.

## Space-time mortar

The idea of projecting interface quantities over a common window is
related to [Connors and Sockwell](https://arxiv.org/abs/2112.06099).
Here we derive a forced polynomial response that leaves no implicit
volume unknowns. It differs from the [fully coupled temporal Galerkin
reference](SUBCYCLING.md#an-energy-conserving-reference), which solves
for time coefficients throughout the volume.

### One local response

Normalize one local step of length $k$ to $0\le s\le1$. The local
equation is

$$
 \frac{dy}{ds}=Zy+f(s),\quad Z=kD,\quad
 f(s)=\sum_{i=0}^{m-1} f_i s^i/i! .
$$

$f$ is the unknown force lifted from the neighboring mortar. It already
includes $k$. Choose a real polynomial $R$ of degree $l$ that agrees
with $\exp(z)$ through degree $2m$ and satisfies
$|R(\mathrm i x)|<1$ for $0<|x|\le a$. Define the polynomial tails

$$
 \phi_j(z)=\sum_{b=j}^{l} R_b z^{b-j},\qquad
 R(z)=\sum_{b=0}^l R_b z^b .
$$

Empty sums are zero. Use the **same coefficients** for the step and
all its work moments. Given $y_0$ evaluate

$$
 y_1=R(Z)y_0+\sum_{i=0}^{m-1}\phi_{i+1}(Z)f_i ,
$$
$$
 w_j=\phi_{j+1}(Z)y_0+
         \sum_{i=0}^{m-1}\phi_{i+j+2}(Z)f_i,\qquad 0\le j<m .
$$

$w_j$ represents the moment against $(1-s)^j/j!$. Define $w(s)$ as
the unique polynomial of degree at most $m-1$ with these moments.
For the solve, use orthonormal shifted Legendre coefficients. Compute
the moments only where their traces or synchronized integrals are
needed. These are finite polynomial actions, even for singular $D$.
They obey the exact identity

$$
 y_1-y_0=Z w_0+\int_0^1 f(s)\,ds .
$$

The useful choices are $m=2,l=4$ (the RK4 stability polynomial),
$m=4,l=8$ and $m=5,l=12$, each with the Taylor polynomial $R_l$.
For the last two, $a=3.25$ is sufficient. For RK4 use
$a<\sqrt8$. To verify the bound for degree 12, write
$1-|R_{12}(\mathrm i x)|^2=x^{14} b(x^2)$. Transform $b$ to the
Bernstein basis on $[0,(13/4)^2]$. All six coefficients are positive,
the smallest exceeding $1.16\,10^{-11}$. The accompanying rational
calculation also checks degree eight.

### Coupling the two clocks

Let $T$ express a coarse polynomial in the local bases on both halves,
using the substitution $s\mapsto(s+j)/2$, $j=0,1$. The basis is
orthonormal on **each normalized unit interval**, so $T^*T=2I$ and
the physical projection back is $T^*/2$. Set

$$
 X=\frac{H}{2}(T\otimes\Sigma).
$$

Let $w_c,w_f$ now denote the extracted trace coefficients $V^*w$ and
$U^*w$ on the respective clocks. The latter are stacked in chronological
order. Use lifted forces $V\eta_c,U\eta_f$, with

$$
 \eta_c=-X^* w_f,\qquad \eta_f=X w_c .
$$

The factor $1/2$ in $X$ accounts for the shorter fine steps and the
projection back to the coarse interval. For example a constant coarse
trace drives each half with factor $H/2$. A constant fine trace drives
the coarse step with factor $H$ and opposite orientation.

For known starting data each side has an affine response
$w_c=b_c+S_c\eta_c$, $w_f=b_f+S_f\eta_f$. If the single fine step maps
$(y_0,\eta)$ to $(G y_0+B_1\eta,W_1 y_0+S_1\eta)$, then

$$
 b_f=\binom{W_1 y_f^n}{W_1 G y_f^n},\qquad
 S_f=\begin{pmatrix}S_1&0\\W_1 B_1&S_1\end{pmatrix}.
$$

The lower-left block propagates the first half's forcing through its
endpoint into the second half. Omitting it would decouple the two fine
steps. Eliminate the fine force to obtain a **trace-only Schur system**

$$
 (I+X^* S_f X S_c)\eta_c=-X^*(b_f+S_f X b_c).
$$

Recover $\eta_f$ and both local solutions. The fine midpoint is an
actual step result once the trace solve is complete. There is no
independently accepted fine step before that solve. With fixed geometry,
step and coefficients, the Schur matrix is independent of the data.

By the zeroth-moment identity, after summing both half steps the full
change is $A\int w\,dt$ with each component integrated on its own
clock. In particular update $u^+=u^n+\int w_v\,dt$.
Then $q^+=\nabla_h u^+$ whenever this held at the start. The periodic
velocity mean is unchanged. Neither a separate correction of the
gradient nor an inverse derivative is needed.

### Why the work cancels

For a local step the response satisfies

$$
 \tfrac12(\|y_1\|^2-\|y_0\|^2)
 \le \operatorname{Re}\int_0^1 f(s)^*w(s)\,ds .
$$

To see this on nonzero modes of $Z$, form the polynomial particular
solution $p=-\sum_{i=0}^{m-1} Z^{-i-1} f^{(i)}$ and put
$r_0=y_0-p(0)$. This inverse is only for the proof. Since
$p'=Zp+f$, substitution gives $y_1=p(1)+R(Z)r_0$. The moments are the
exact moments of $p$ plus $\phi_{j+1}(Z)r_0$. Call the polynomial
reconstructed from the latter moments $w_r$. The tail recurrence
$Z\phi_{j+1}=\phi_j-I/j!$ gives, for any polynomial test $a$ of
degree below $m$,

$$
 \int_0^1(a'^* w_r+a^* Z w_r)\,ds
      =a(1)^*R(Z)r_0-a(0)^*r_0 .
$$

Use $a=p$, take real parts, and add the work of the particular
solution. The difference **work minus energy change** is exactly
$\tfrac12 r_0^*(I-R^*R)r_0$. On the kernel of $Z$, integration of the
polynomial force and its moments is exact. This proves the inequality
including zero modes.

Sum the three local steps. The two trace contributions
$\operatorname{Re}(\eta_c^* w_c+\eta_f^* w_f)$ cancel algebraically.
Thus **$E^{n+1}\le E^n$** if
$H\|D_c\|\le a$ and $(H/2)\|D_f\|\le a$. There is a small volume
dissipation from $R$. The central interface does no net work.
For an approximate solve with force residuals
$e_c=\eta_c+X^*w_f$, $e_f=\eta_f-Xw_c$, the extra work is exactly
$\operatorname{Re}(e_c^*w_c+e_f^*w_f)$. Measure it. A predetermined
number of predictor iterations carries no such energy guarantee.

### Solvability and order under joint refinement

Here is a sufficient argument for the **two-clock** system. Hold $m,l$
fixed, keep the two local spectra in the strict intervals above, and
bound $H\|A\|$ uniformly. Normalize time to the unit coarse interval.
Use orthonormal trace factors or uniformly bounded equivalents.

**The Schur inverses are uniformly bounded.** Otherwise choose a
sequence of unit coarse force vectors with vanishing Schur residual
and zero initial state. Recover the fine force exactly by substitution.
The local polynomial maps are uniformly bounded, so the fine forces,
all endpoints and all moments stay bounded. The work estimate now
forces each local dissipation to tend to zero.

For each normalized local step define a trial polynomial
$Y(s)=\sum_{j=0}^m y_j s^j/j!$, using the starting value and the
recursion $y_{j+1}=Z y_j+f_j$. Put $d=y_m$. All these coefficients
are bounded. In each nonzero spectral mode $d=Z^m r_0$. On any closed
frequency interval away from zero, strict loss forces that part of
$d$ to tend to zero. Near zero use the uniform bound on $d$.
Consequently $\|Zd\|\to0$ on the whole space. Three useful identities
follow by expanding the polynomial tails.

* The trial equation has residual $Y'-ZY-f=-s^m Z d/m!$.
* The actual endpoint minus the trial endpoint is
  $\phi_{m+1}(Z) Z d$.
* The actual moment $j$ minus the corresponding trial moment is
  $\phi_{m+j+2}(Z) Z d$.

Thus the trial solves the local equation up to a vanishing residual,
and the output moments agree with its projection up to vanishing error.
Also $Z(Y-\Pi_m Y)\to0$, with $\Pi_m$ the local projection through
degree $m-1$, since the only discarded coefficient is proportional
to $d$.

The two fine halves are driven by restrictions of the **same** coarse
polynomial. Continue the first fine trial through the second half.
Its defect there still tends to zero by norm equivalence for fixed
polynomial degree. Continuity at the midpoint up to vanishing error
and the skew local evolution then make the second trial approach
that continuation. We have one degree-$m$ trial on the full interval
on each side. Testing the broken fine projection with coarse
polynomials gives the same integrals as testing that single polynomial.

In normalized coarse time $t$, the combined trial consequently has
$Y(0)=0$ and $R_0=Y'-H A\Pi Y\to0$, where $\Pi$ now projects both
sides on the **same** coarse interval. Test with $Y/t$, a polynomial
of degree at most $m-1$. The projection drops out of the pairing and
the real part of the skew term vanishes. Integration by parts gives

$$
 \tfrac12\|Y(1)\|^2+\tfrac12\|Y/t\|_{L^2}^2
     =\operatorname{Re}\langle Y/t,R_0\rangle_{L^2}.
$$

The trial and hence all its traces tend to zero. The feedback equation
then forces the input to zero, contradicting unit norm. This proves
the claimed bound, including nonsingularity on each admissible mesh.
It does not give a sharp condition number.

**Temporal order.** Assume bounded time derivatives through $m$ of
the exact semidiscrete solution in the energy norm, uniformly over
the mesh family. On a window of length $H$ replace that solution by
its degree-$(m-1)$ Taylor polynomial $Y_*$ at the start. Every local
response reproduces its part of this polynomial exactly when given
the manufactured normalized force $Y_*'-Z Y_*$. Both trace spaces
represent it. Compared with the coupled force, the residual is
$O(H^m)$ in normalized time since $H\|A\|$ is bounded. The uniform
response and Schur bounds give a local endpoint error $O(H^m)$.
The energy estimate then gives global error $O(H^{m-1})$ over fixed
physical time.

This is a lower bound on the order. Five modes suffice for fourth
order. A [fixed-step summation argument](OLDG-EIGHTH-ORDER.md#why-eight-temporal-modes-suffice)
also gives fourth order with four modes if the full scaled frequency
stays uniformly below $2\pi$ and five derivatives are bounded.
The estimate concerns the exact semidiscrete trajectory. Projecting
initial data, regridding, or injecting a poorly resolved source can
destroy the derivative bounds even for a smooth continuum solution.
For a global fourth-order target, solve errors in the normalized force
coefficients should be $O(H^5)$ or smaller per window in this scaling.

## A fully explicit one-step alternative

For a fixed linear skew system, the ordinary RK4 coarse step and
the two RK4 half steps disagree first in the fifth power of $Z=H A$.
This is amplified by the spatial derivative after the clock switch.
Match this term **before** taking the derivative. The higher coefficients
can then be chosen for stability.

Write $Q$ for the orthogonal selector of **coarse** elements in
$(v,q)$, $R_4$ for classical RK4 and $f(z)=R_4(z/2)^2$. For either
choice of a coarse polynomial $c$ below, use

$$
 M_f=(f(Z)-I)/Z,\qquad M_c=(c(Z)-I)/Z,\qquad
 G=I+Z\{M_f+Q(M_c-M_f)\}.
$$

All quotients by $Z$ are polynomials with the value at zero filled in.
The braces give the time-averaged states, so $u$ is updated with the
same velocity integral that gives $q^+-q$. This keeps the gradient
constraint and linear invariants. All powers are of the full spatial
operator. A complete evaluation needs temporary cross-face data in
the dependence regions. [Sharing the common powers](SUBCYCLING-COSTS.md#matched-explicit-method)
avoids duplicate element applications for degree seven. No coarse
element switches its time step.
The finer candidate can be formed as two RK4 steps, but its midpoint
is internal. The slow candidate is a linear polynomial integrator.
No nonlinear RK order conditions are implied.

The proposed choices satisfy $c-f=z^6 L(z)$.

| Slow polynomial | $L(z)$ | Sufficient bound on $\|Z\|$ |
|---|---|---:|
| $c_6=R_4+z^5/128+z^6/1024$ | $-(1+z+z^2/16)/9216$ | $\sqrt{8/3}$ |
| $c_7=R_4+z^5/128+(17/2)z^6/9216+z^7/9216$ | $-(3/2+z^2/16)/9216$ | $5.2$ |

**Use degree seven when the stability guarantee matters.** Degree
six worked well beyond its sufficient bound in the tests. Since
$G-f(Z)=ZQZ^5 L(Z)$, bounded $H\|A\|$ and bounded fifth derivatives
give $O(H^5)$ local error even at a sharp change of clock. There is
no commutator bound on the mask in this estimate.

### A power bound independent of the mesh

In a spectral coordinate $z=\mathrm i x$ define

$$
 d=1-|f|=x^6(2-x^2/16)/9216 .
$$

In the stated ranges $|c-f|\le d$. For degree six, the squared
difference $d^2-|c-f|^2$ is
$(x^6/9216)^2(3-9x^2/8)$. For degree seven,
$|c-f|/d=|3/2-x^2/16|/(2-x^2/16)\le3/4$, with the continuous limit
at zero. In the following formulas scalar functions of $Z$ act by
spectral calculus.

Set $M_j=M_f+Z^j Q Z^{5-j}L$ for $j=1,2$. Moving one factor of $Z$
at a time gives the exact similarity relation

$$
 G M_1 M_2=M_1 M_2 G_2,\qquad
 G_2=f(Z)+Z^3 Q Z^3 L .
$$

$M_f$ is uniformly invertible since $|f|<1$ away from zero on the
compact interval and $M_f(0)=1$. For degree seven the identity
$(I+UV)^{-1}=I-U(I+VU)^{-1}V$ reduces
invertibility of each $M_j$ to that of
$I+Q(c-f)/(f-1)$. The added term has norm at most $3/4$.
All prefactors stay bounded. For degree six one can use
$\operatorname{Re} M_f\ge16/27$ and
$\|Z^j Q Z^{5-j} L\|<0.0024$ on the shorter interval.

Finally let $S=\sqrt d/|x|^3$ with its nonzero limit at zero.
Both $S$ and $S^{-1}$ are uniformly bounded. Then

$$
 S G_2 S^{-1}=f+\sqrt d\,K\,\sqrt d,\qquad \|K\|\le1 .
$$

Indeed the left factor $S Z^3$ has magnitude $\sqrt d$ and the right
factor $Z^3 L S^{-1}$ has magnitude at most $\sqrt d$, with the
contraction $Q$ between them. The sum is a contraction as well. Apply
the isometry $y\mapsto(\sqrt{|f|}y,\sqrt d\,y)$, then the block
contraction with entries $\operatorname{phase}(f)$ and $K$, and
finally the adjoint isometry. This proves a uniform bound on all
powers of $G$ in the physical norm, and thus fourth-order time
accuracy under the regularity assumption above.

The norm that contracts involves $S(M_1 M_2)^{-1}$. Physical energy
can grow transiently. Keeping the same mesh, $H$ and selector is
important. The proof gives no bound for arbitrary products of
different similarities. The degree-seven bound uses the **full**
frequency $H\|A\|$, not the local frequencies in the mortar proof.
It is useful for 2:1 subcycling, and does not establish a multilevel
CFL independent of the smallest element.

## When only synchronized output is needed

The [modified-equation local time stepping of Grote and Mitkova,
section 3.2](https://arxiv.org/abs/1205.0654) suggests another
construction. In this section only let $X=H^2B^*B$ in the reduced
displacement space, and let $P$ select fine displacements. A fixed
gradient contribution outside the reduced space can be handled by
using $H^2B^*q$ for the first $Xu$ and translating by a static
equilibrium for the proof.

Consider this proposed two-step recurrence

$$
 u^{n+1}-2u^n+u^{n-1}=-Q u^n,\qquad
 Q=X-X^2/12+P X^3/512 .
$$

It uses two global stiffness applications and one evaluated on just
the fine rows. The last term acts **after** forming the smooth high
derivative. There is no accepted solution at $t_n+H/2$. For an
application requiring that solution to drive another subsystem the
mortar is preferable.

Here is a sufficient stability check. Set $W=P/512$,
$L=-I/12+WX$, $R=I+XL$ and $T=I+LX$. Then $Q=TX$ is similar
to $RX$ by $T$, since $RX=XT$. For $z=T^{-1}u$ the recurrence
conserves the modified energy

$$
 2 H^2 E_{n+1/2}=
 (z^+-z)^*(R^{-1}-X/4)(z^+-z)
 +\left\|X^{1/2}(z^++z)/2\right\|^2 .
$$

Multiply the recurrence for $z$ by $(z^+-z^-)^*R^{-1}$ and take
real parts to verify this. Write $X$ in slow and fast blocks
$X_{cc},X_{cf},X_{ff}$. Sufficient conditions are

$$
 \|X\|\le24,\quad
 \|X_{cc}\|/12+\|X_{cf}\|^2/64\le1-\delta,\qquad \delta>0.
$$

Indeed the fast block of $R$ is $r(X_{ff})$ with
$r(x)=1-x/12+x^2/512\ge1/9$. Its Schur complement is
$I-X_{cc}/12+X_{cf}d(X_{ff})X_{cf}^*$, where
$r(x)(d(x)+1/64)=(x-56/3)^2/32768$. Thus $R$ has a uniform
positive lower bound. Also
$X^{1/2} R X^{1/2}\preceq X-X^2/12+X^3/512\preceq3.68I$ on
the stated interval, so the kinetic matrix is uniformly positive.
$T$ and $T^{-1}=I-LR^{-1}X$ are bounded in both the Euclidean and
$X^{1/2}$ seminorms. This transfers the energy bound to $u$.
These inverses are used only in the proof.

For smooth semidiscrete data $X^3 u=-H^6u^{(6)}$. The local
displacement defect is $O(H^6)$ even for a discontinuous $P$. It
costs $O(H^5)$ per step in the energy norm. Use a Taylor start
$u^1=(I-X/2+X^2/24)u^0+H(I-X/6)v^0$ and recover the fourth-order
centered velocity as
$v^n=(I+Q/6)(u^{n+1}-u^{n-1})/(2H)$. This identity follows by using
the recurrence to eliminate the outer two points of the five-point
centered derivative. The energy bound yields fourth-order global
accuracy under bounded derivatives through order six.

There is a drawback. $Q$ annihilates the kernel of $X$ but can inject
a component into it. Advance that component by its exact free drift
or restore it on output. In the 1D truncated example it is the mean.
The numerical comparison includes this correction. In the same test
at $C=4.5$, $n=64$, the sufficient bounds were 23.626 and 0.81037.
The largest modified eigenvalue was 3.67847. The original two-way
LFME4 formula gave 3.99962, very close to a degenerate kinetic
energy. This concern about isolated time-step resonances is consistent
with the motivation of [stabilized leapfrog LTS](https://arxiv.org/abs/2005.13350).

## What SAT alone buys

A weak penalty is a useful baseline. Let $J$ take the fine minus
interpolated coarse velocity jump in the face norm, zero on gradient
components. Include velocity truncation in its adjoint.
$A_\tau=A-\tau J^*J$ dissipates $\tau\|Jy\|^2$ per unit time.
Apply it in every stage and in the assembled update. Positive $\tau$
does not guarantee stability of that multirate update. It also
changes the semidiscrete problem. The 1D sweeps below had a narrow
useful range.

An alternative penalizes a **time integration defect**. Take the
ordinary RK4 time average $M y$ selected by element, $Z=H A$ and
$g=y+Z M y$. The cubic Hermite mean of the endpoints is
$(y+y^+)/2+Z(y-y^+)/12$. Solve

$$
 y^+=g+\sigma H J^*J\left[
 M y-(y+y^+)/2-Z(y-y^+)/12\right].
$$

Since $JAJ^*=0$, the correction equals
$\sigma H J^*(I+\sigma H JJ^*/2)^{-1}J$ applied to the bracket
evaluated at $g$. In the 1D model $JJ^*=27I$ in units of the
coarse width. This is an inexpensive velocity-only correction, with
the original spatial operator.

The sign of this feedback is empirical. With constant $\sigma=0.5$
a simple oscillatory mode at $n=8$ acquired a positive leading
amplitude term $1.07\,10^{-5} C^5$. The Hermite difference begins at
$(P_f/128-I/144)Z^4$ for the fine selector $P_f$, hence its sign
is indefinite. This term can dominate RK4's sixth-power damping for
small $C$. Using $\sigma=\tfrac12\min(1,C^2)$ moves that term to
seventh order at fixed mesh. This removed the detected small-step
growth in the sweep but leaves large transients. I would retain these
SATs as controls.

## Numerical comparison

All calculations use a fixed periodic mesh and the same central
operator unless a velocity penalty is specified. Let the coarse element
width be $h=1/n$, the fine width $h/2$, and $C=H(p+1)^2/h$ with
unit wave speed. The spatial degree is three, with velocity modes
through degree two. The interval is of length two with one half refined.
The clocks change exactly at the two faces. The scripts use the
coarse width as the unit of length and time.

### One-dimensional stress test

At $n=8$, $C=4.5$, $H\|A\|=4.85923$. Norms measure **amplitude**
in mass-scaled coordinates. Energy ratios are their squares.

| Method | Spectral radius | One-step norm | Norm after 100 steps |
|---|---:|---:|---:|
| Two global RK4 half steps | 1 | 1 | 1 |
| Select $u,v$ endpoints | 1.23439 | 2.00787 | 1.96e9 |
| Select ordinary RK4 integrals | 1.05573 | 2.16994 | 696 |
| Same, velocity SAT $\tau=0.075$ | 1 | 1.95121 | 1.13719 |
| Hermite defect SAT | 1 | 1.60956 | 1.00142 |
| Matched degree six | 1 | 1.02391 | 1.00013 |
| Matched degree seven | 1 | 1.000022 | 1.00000 |
| Mortar, five modes, degree 12 | 1 | 1 | 1 |

Entries near 1 are rounded. In a scan in increments of 0.05 followed
by bisection at the first detected $\rho-1>10^{-9}$, the ordinary
integral combination first failed near $C=4.45$. The velocity SAT
moved this to 4.70 at $\tau=0.075$ and down to 4.15 at $\tau=0.5$.
The Hermite correction first failed near 5.06, yet at 5.0 its peak
gain over the first 100 steps was already 3.50. These are sampled
thresholds. A scan can miss isolated windows.

For the five-mode mortar the local scaled frequencies were 2.428 and
2.430. The two faces together had rank four and 20 Schur unknowns.
The 2-norm condition number was 2.23. The norm of the undamped
fixed-point iteration matrix was 1.008, and that of its square was
0.336. A small number of sweeps can leave measurable work error even
when iteration converges. Use the residual as the stopping criterion.

### Varying the tangential frequency

For a straight 2D stripe, repeat one coarse *tangential* element,
split into two on the fine side, with a Bloch phase
$\exp(\mathrm i\theta)$ across that width. Retain every GLL mode in
both children. Along the normal use $n=3$ and $2n=6$ elements on the
two sides. Use the tensor-product adjoint transfer, normal injection
and the same degree-two tensor velocity truncation. At
$\theta=0,\pi/4,\pi/2,3\pi/4,\pi$ and $C\sqrt2=4.5,5.2$ we found
the following results.

* The five-mode mortar had 70 scalar Schur unknowns for the two
  interfaces per frequency. The largest scaled local frequency was
  2.806. Condition numbers lay between 1.59 and 1.84. The largest
  measured one-step norm was below $1+4\,10^{-15}$.
* At $\theta=\pi$, $C\sqrt2=5.2$ the ordinary integral combination
  gave $\rho=1.00236$. The degree-six polynomial gave no growing
  eigenvalue on the sampled set. This particular test lies outside
  its proven interval.
* At $C\sqrt2=4.5$, $\theta=0,\pi/2,\pi$ the degree-seven update
  gave one-step norms below 1.000011. All three were inside its
  sufficient bound.

The stripe tests exercise the nontrivial spatial restriction. They
do not cover corners, changes in face orientation or arbitrary forests.

### Accuracy with space and time refined together

The reference is the same semidiscrete wave evolved by its exponential.
Use the pair of positive-frequency modes near $3\pi$ in 1D, and near
$\sqrt{10}\pi$ in 2D with $\theta=\pi/n$ (fixed physical tangential
wave number $\pi$). Report relative errors of the two columns together
in energy coordinates at time one. The independent reference in the
comparison script applies the degree-24 Taylor exponential in four
pieces per macro step and checks against the eigenmode phases.

| 1D, $C=4$ | Matched degree seven | Selective recurrence | Mortar $m=2,l=4$ | $m=4,l=8$ | $m=5,l=12$ |
|---:|---:|---:|---:|---:|---:|
| $n=8$ | 3.73e-5 | 2.31e-4 | 4.68e-4 | 1.08e-7 | 1.06e-11 |
| 16 | 2.31e-6 | 1.45e-5 | 4.64e-5 | 4.19e-9 | 2.75e-13 |
| 32 | 1.44e-7 | 9.05e-7 | 6.85e-6 | 1.91e-10 | 7.75e-15 |
| 64 | 9.02e-9 | 5.66e-8 | 1.17e-6 | 8.00e-12 | 1.02e-14 |

| 2D, $C=3.2$ | Matched degree seven | Matched degree six | Mortar $m=2,l=4$ | $m=4,l=8$ | $m=5,l=12$ |
|---:|---:|---:|---:|---:|---:|
| $n=4$ | 3.28e-4 | 3.18e-4 | 3.43e-3 | 5.72e-7 | 5.50e-11 |
| 8 | 1.98e-5 | 1.97e-5 | 2.38e-4 | 2.01e-8 | 1.10e-12 |
| 16 | 1.23e-6 | 1.23e-6 | 2.12e-5 | 7.98e-10 | 3.21e-14 |
| 32 | 7.69e-8 | 7.69e-8 | 2.91e-6 | 3.73e-11 | 2.40e-14 |

The degree-seven method converged at fourth order in both dimensions.
Two mortar modes are energy stable but lose temporal order. The last
four-mode rates were 4.58 and 4.42. The five-mode errors reach a
roundoff floor too early to fit a meaningful asymptotic slope. The
fourth-order case for five modes rests on the error estimate.
These comparisons isolate time error. Spatial
errors, including the known loss from coarse tangential restriction,
remain in a PDE solution.

## Decision and limits

* **For an accepted midpoint and a physical energy inequality**, use
  the five-mode mortar as the reference. Measure four modes against it
  at equal error. A degree-12 step on each clock costs considerably
  more than RK4. Extra mortar storage makes the Schur solve feasible
  to study, but cannot by itself establish an efficiency advantage.
* **For a one-step explicit comparison**, use degree seven first. In
  the uniform slow interior it saves only one of the eight linear
  operator applications of two RK4 half steps. Degree six saves two,
  with a more restrictive proof. Evaluating independent candidates can
  consume those savings. Share the common powers on a fixed linear mesh.
  Compare equal error and include the existing global step.
* **For a homogeneous wave needing only synchronized data**, the
  selective recurrence is the stronger cost candidate. It also
  deserves comparison with a global modified-equation integrator,
  including startup and velocity reconstruction.
* **For more than two clocks** the work cancellation extends to
  compatible pairwise projections on a shared window if the entire
  coupled system is solved. The uniform inverse proof above uses two
  clocks. It has not been established for a hierarchy of independently
  closed windows. Changes to the mesh, time-dependent coefficients,
  nonlinear equations, particles or absorbing boundaries also need
  new analysis. In particular, no conclusion about a full nonlinear
  TreeWaveOLDG evolution follows from these tests.
