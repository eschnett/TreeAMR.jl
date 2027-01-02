# Cost of subcycling at a refinement boundary

**A work estimate for a fixed 2:1 interface.** For the linear waves,
reuse spatial derivatives of the synchronized data. For hydro, the
high-order Riemann solves in the overlap are the largest extra cost in
this model. A trace-only OLDG solve gives a useful energy reference,
but its volume polynomial alone can cost more than global stepping.

These are counts of numerical work per coarse interval $H$.
They do not predict wall time. The calculations assume an admissible
$H$ for each candidate. Compare one coarse step and two fine half
steps with two half steps on **all** leaves at that same $H$.
A different stable CFL, a different error target or idle ranks during
a partial step can outweigh the savings below.

## Summary for a 3D plane

Use degree-three OLDG ($p=3$, four GLL nodes per direction), a
vertex-centered finite-difference wave and piecewise-linear finite-volume
hydro. Put the clock change exactly on the spatial face. Charge each
extra evaluation to one coarse tangential grid position for FD, one
coarse face cell for hydro, or one coarse **element** face for OLDG.
There are four fine positions per coarse position on a 3D plane.

| Method | Extra boundary work above independent interior rates, per coarse patch | Coarse interior work saved per layer |
|---|---|---|
| FD, RK4 both clocks | 4 scalar Laplacian evaluations with common powers, 15 for direct stage evaluation with shared start | 4 Laplacians |
| Hydro, SSPRK(3,3) | 28 cell-stage updates, or 88 extra reconstructed face solves when counting fluxes | About 9 face solves |
| OLDG, matched degree seven | No extra full element derivative applications with common powers. Transfers still cross the face. | 1 element application |
| OLDG, four-mode mortar | 100 trace unknowns per face, coupled across faces. See the response costs below. | None relative to two global RK4 steps. Fine volume work doubles. |

The extra FD and hydro entries are for isolated faces. A cell-stage
count and a face count measure the same hydro calculation in two ways.
Do not add them. Counts exclude pointwise combinations, primitive
recovery, any extra admissibility passes, interpolation arithmetic,
synchronization and communication unless explicitly priced below.

### What this means for a mesh

Take alternating periodic slabs of $2C$ coarse and $2F$ fine normal
**intervals** with two interfaces. Divide total work by the combined
coarse interface area in local grid units. Thus $C$ and $F$ count depth
per interface in each side's own spacings, and $C=F=N$ models one
block depth on each side per face. Here $C$ denotes a depth. A block of $N$ OLDG points across contains $N/4$
elements. Tangential directions are periodic. Use unique primary
points and unique numerical fluxes.

| 3D, $C=F$ | FD work saved | Hydro flux work saved | Matched OLDG work saved | Mortar volume work relative to global RK4 |
|---:|---:|---:|---:|---:|
| 8 | 7.8% | −2.3% | 2.5% | 1.80× |
| 16 | 8.9% | 3.8% | 2.5% | 1.80× |
| 32 | 9.4% | 6.9% | 2.5% | 1.80× |
| 64 | 9.7% | 8.4% | 2.5% | 1.80× |

The fraction saved is $1-W_{\mathrm{sub}}/W_{\mathrm{global}}$.
For example, in 3D at $C=F=16$ a $16\times16$ coarse grid face has
256 positions or 16 degree-three element faces. Per such block face
the extra FD work is 1,024 Laplacians. Hydro adds 22,528 Riemann
solves. The matched OLDG method saves only 64 full element applications
in that part of the mesh. There are four times as many fine blocks as
coarse blocks in this geometry. Even free interfaces and perfect 2:1
subcycling would save only about 10% of volume work.

For an actual forest use total volumes and interface area. If $A$ is
the number of coarse interface patches, $V_c,V_f$ the numbers of
independent volume units, use $V_c/A$ and $V_f/A$ for the coarse and
fine work per patch. Coarse leaves far from any interface still count.
Use unions of the required stencil regions where interfaces get close.
The slab formulas account for the two parallel faces meeting. They
do not resolve corners, repeated time levels or intersecting fronts.

## Finite-difference waves

Use the [linear scalar wave](test/wave.jl) with $u_t=v$, $v_t=L u$,
a radius-one Laplacian and order-four vertex interpolation. The spatial
operator $L$ includes ghost elimination and primary ownership. The
coarse side supplies values at $-2h,-h$ to the fine ghost at $-h/2$.
The remaining stencil values at $0,h$ come from the fine grid by
injection. This is the vertex rule in [the ghost schedule](src/schedule.jl).

**Direct stages.** Trace RK4 backwards with both fields retained at
each selected point. Only $v_t$ costs a Laplacian. Stages 1 and 2
need Laplacians over one enlarged stencil, stages 3 and 4 over the
target. For the fine candidate the extra coarse row depths in time
order are

$$
 (4,4,3,3)\quad\text{and}\quad (2,2,0,0).
$$

For the coarse candidate the extra fine values are $(1,1,0,0)$
at coincident vertices. The first stage on both sides is common,
so the additional work is $4+3+3+2+2+1=15$. Evaluating a full fine
plane for the last term would raise this to 18 in 3D.

**Common powers.** For a fixed linear spatial operator the two RK4
endpoint polynomials are $R_4(HA)$ and $R_4(HA/2)^2$, with
$A(u,v)=(v,Lu)$. Since $A^2$ applies $L$ to both fields, compute
$Lu,Lv,L^2u,L^2v$ everywhere. Compute $L^3u,L^3v$ on the fine side
and just the two coarse donor planes, then $L^4u,L^4v$ on the fine
side. Only the third powers cost extra. Select the same endpoints
as in [the original proposal](SUBCYCLING.md#finite-difference-waves).
The two fields can exchange their input planes together on each
power. The total is still eight scalar fine ghost fills per $H$,
as in global RK4, with four sequential rounds if paired.

Set $w=2^{d-1}$ in dimension $d$. In the periodic slab, the fine side
owns both endpoints. The unique vertex counts per coarse patch are
$a=C-1/2$ and $b=w(F+1/2)$. Therefore

$$
 W_g=8(a+b),\qquad W_s=4a+8b+4 .
$$

A radius-two fourth-order Laplacian and six-point transfers need
three coarse donor planes for these powers, raising the last term to
six. Nonlinear equations, time-dependent operators and stage limiters
generally prevent this reuse. The algebra preserves the original
endpoint method and its stability limitations.

## Finite-volume hydro

Use [conservative face selection](SUBCYCLING.md#finite-volume-hydro)
with SSPRK(3,3), piecewise-linear MUSCL reconstruction of primitives
and one HLL-family flux per physical face. A normal face reads four
cells. A cell update reaches two cells in either direction. At a
coarse-fine interface use the fine subface fluxes, restrict the first
two fine layers to supply a coarse ghost, and use order-three
conservative prolongation for the two fine ghosts. This gives the
following active layers beyond each candidate's own region.

| Candidate | Unpruned extra output layers in stage order | Extra layers after sharing stage 1 |
|---|---|---|
| Two fast steps, into coarse cells | 10, 8, 6, 4, 2, 0 | 0, 8, 6, 4, 2, 0 |
| One slow step, into fine cells | 4, 2, 0 | 0, 2, 0 |

Sharing requires identical stage-one inputs, including any resets.
It means evaluating the initial RHS **once everywhere** and using it
to form both next states. It does not remove the spatial dependence
on that initial data. If a floor or stage limiter depends on the
step size, verify this assumption first.

The overlap costs $20+2w$ extra cell-stage updates. Each extra layer
requires one newly exposed normal flux and $d-1$ tangential fluxes
per cell. The six fast evaluations of the interface are already in
the global budget. Slow stage 1 shares the first. Slow stage 2 needs
one additional set of $w$ fine fluxes to form the slow stage-3 state.
Slow stage 3 retains only the slow-side interior fluxes, so omit its
discarded interface flux. This gives

$$
 B=d(20+2w)+w .
$$

In 3D $B=88$. Computing the discarded last slow interface flux gives
92. With independent first stages and the last discarded flux omitted
the cost is $d(30+6w)+2w=170$ in 3D. The extra $4w$ here is in
addition to the two fine layers of the shared-start case.

### Break-even and guard costs

The unique ordinary coarse and fine flux counts per patch per stage
are $I_c=dC-1/2$ and $I_f=w(dF-1/2)$. Reserve the $w$ subfaces for
the interface. Then

$$
 W_g=6(I_c+I_f+w),\qquad W_s=3 I_c+6(I_f+w)+B .
$$

For the finite periodic slabs with $C,F\ge4$, use
$J(k,L)=(d-1)\min(k,L)+\min(k,L-1/2)$ for a layer depth $k$.
This counts tangential and normal faces once when opposing regions
meet. Replace $B$ by
$\sum_{k\in\{8,6,4,2\}}J(k,C)+wJ(2,F)+w$.

The 3D flux budget breaks even when $3(3C-1/2)>88$, or
**$C>89.5/9\simeq9.94$**. The first integer depth saving work is
10 in 3D and 9 in 1D and 2D. At 10 the saving is only half a flux
per coarse patch. With independent starts, the first integer depth in
3D rises to 20. Recomputing whole blocks for narrow layers can be
much worse. At $C=F=16$, rounding each active layer to a full depth
of 16 would spend $4\times16+4\times16=128$ extra cell-stage updates
per patch against only $3\times16=48$ saved.

For five conserved variables in 3D, one Float64 flux register is
40 bytes per coarse face cell. Keeping four separate integrated
subface fluxes costs 160 bytes, or 320 bytes for both high and low
orders. Holding a separate copy of the widest extra active stage on
each side costs another $(8+2w)\times40=640$ bytes per patch.
These are example data volumes. They exclude ghost arrays, primitive
variables, stage scratch and limiter metadata. Storage can be reused.

The [admissibility construction](SUBCYCLING.md#a-positivity-failure-and-a-repair)
can dominate. A first-order backup computed everywhere adds
$I_c+2(I_f+w)$ low-order fluxes plus cell tests and limiting. At
$C=F=16$ in 3D, 54.5 high-order solves saved must pay for 435.5
low-order solves if the global reference did not already need
them. The low-order solves alone exhaust the saving at about 12.5%
of the cost of a high-order solve each. If both schemes pay for
guards, compare the **difference** in guard work. The high-order
counts assume every trial flux was admissible. A rejected step costs
extra.

## Degree-three OLDG

Count one full application of $A(v,q)=(-B^*q,Bv)$ on one element.
Its main spatial work is one gradient and one divergence, comparable
to the two derivative passes in a wave RHS. Its state, scratch and
memory traffic can differ. A 3D degree-three element has 64 nodes.
The reduced velocity has 27 modes and the full gradient has 192
components. Carrying the gradient explicitly adds 1,536 Float64 bytes
per element to a displacement/velocity state if it was not already kept.

### Matched explicit method

Use the [degree-seven coarse polynomial](OLDG-SUBCYCLING.md#a-fully-explicit-one-step-alternative)
and two classical RK4 half steps on the fast side for the fixed
linear problem. The cost follows from sharing **powers** between the two
polynomials. With $Z=HA$, write
$M_c=(c_7-1)/z$ and $M_f=(R_4(z/2)^2-1)/z$.

1. Compute powers through $Z^6 y$ everywhere. Accumulate the local
   polynomial coefficients for the selected average on each element.
2. Only the fast average needs $Z^7 y$. Its coarse inputs at power
   six already exist. Compute the seventh power on fine rows only.
3. Apply $Z$ once everywhere to the assembled averages. Use the
   same integrated velocity to update displacement.

The exact-arithmetic update is unchanged. The seventh power is the
only fast-only application. No coarse element needs an extra power.
With $e=C/4$ and $g=wF/4$ element rows per coarse element face,

$$
 W_g=8(e+g),\qquad W_s=7e+8g .
$$

Thus even with zero duplicated element work the saving is only one
eighth of the coarse volume work. The explicit power bound requires
$H\|A\|\le5.2$. The degree-six variant would save two applications
per coarse element under a more restrictive sufficient bound, with
one extra coarse layer for the penultimate power on a wide slab.

**Spatial transfer still costs work.** On a 3D coarse element face
each scalar has 16 coarse and 64 fine nodal values. The two 1D
contractions taking a $4\times4$ trace to $8\times8$ need
$8\cdot4\cdot4+8\cdot8\cdot4=384$ multiply-accumulates in a dense
tensor evaluation. The [adjoint transfer](CODE.md#operators) costs
the same with weights folded in. Exchange velocity and normal
gradient. Seven bidirectional applications plus one coarse-to-fine
application cost **11,520 multiply-accumulates** per coarse element
face per $H$, versus 12,288 globally. The nodal source traces carry
$7\cdot2(16+64)+2\cdot16=1152$ doubles, or 9 KiB, versus 10 KiB.
These are logical source volumes for one send per trace. Actual
network bytes depend on decomposition, fan-out and compression.

### Energy-stable mortar

For a fixed step satisfying the [four-mode order conditions](OLDG-EIGHTH-ORDER.md#why-eight-temporal-modes-suffice),
use $m=4$ time modes with polynomial degree $l=8$. The more
conservative reference uses $m=5,l=12$. Both use the [same trace
system](OLDG-SUBCYCLING.md#space-time-mortar). The following costs
are per coarse element face of one scalar wave.

| Time modes | Unknowns in 1D / 2D / 3D | 3D trace storage, one coarse and two fine sets | 3D dense self block only |
|---|---|---:|---:|
| 4 | 8 / 28 / 100 | 2,400 bytes | 80,000 bytes |
| 5 | 10 / 35 / 125 | 3,000 bytes | 125,000 bytes |

There are $m(3^{d-1}+4^{d-1})$ independent coarse coefficients
before eliminating any dependencies shared between faces. The table
counts one set of compressed Float64 trace coefficients on each local
interval. A dense self-block multiplication costs about 20,000 or
31,250 floating-point operations. Neighboring faces generally couple.
**These self blocks alone cannot price the whole solve.** On fixed
geometry with fixed step, response matrices or a factorization can
be reused. Both setup cost and storage then depend on the graph of
interacting traces.

As a concrete alternative, the following estimates are for a
matrix-free evaluation of the coupled force equations. Begin with
the homogeneous volume response at cost $l(e+2g)$. Accumulate trace
moments while forming powers. No separate volume evolution is needed
per time coefficient. In a forced step one can use
$r_0=y_0$, $r_{j+1}=Z_{\mathrm{local}}r_j+f_j$, with $f_j=0$ beyond
the available forcing coefficients in the factorial basis. The endpoint
is $\sum R_j r_j$ and work moment $i$ is
$\sum_{j=0}^{l-i-1} R_{i+j+1}r_j$.

For the zero-start force response, $r_1$ is a lift at the face.
Each subsequent action reaches at most one more element layer.
Only layers that can still reach the face are needed for a trace.
Budget full element applications per active layer for a segment of
degree $p$ and available depth $L$,

$$
 S(p,L)=\sum_{j=2}^{p-1}\min(j,p-j,L),\qquad
 T(p,L)=\sum_{j=2}^{p}\min(j,L).
$$

Here $S$ is for a trace response and $T$ for the final volume
correction. Count the two fine steps together, including propagation
of the first forced endpoint through the second step. A budget for
$k$ applications of the coupled trace response is

$$
 l(e+2g)
 + k\{S(l,e)+w S(2l,F/4)\}
 + T(l,e)+w T(2l,F/4).
$$

This is one schedule with full active rows, no stored response
matrices, and a separate final correction. It excludes trace algebra,
lifts and vector operations. Cached maps or retaining the last volume
response can change the cost substantially. The iteration count must
be set by the residual and acceptable work defect. No fixed $k$ is
known to suffice generally.

For $C=F=16$ in 3D this gives $288+203k+253$ element applications
for four modes and $432+347k+397$ for five. Two global RK4 half steps
cost 160. At this step size the mortar is an energy reference.
A useful efficiency comparison should also run a global polynomial
method of the same degree at the same error tolerance.

### When only synchronized output is required

The [selective recurrence](OLDG-SUBCYCLING.md#when-only-synchronized-output-is-needed)
uses $2e+3g$ stiffness applications against $3(e+g)$ for its
all-fast counterpart. Only the final stiffness operation needs a
partial coarse calculation. It needs the normal gradient trace from
the coarse neighbor, obtainable from its boundary rows. Charging a
whole extra coarse gradient per face would cost roughly half a
stiffness application. Budget separately for startup, handling the
mean and velocity recovery. This is a two-step alternative without
an independently accepted midpoint.

## Practical choice

For fixed linear FD waves use the common powers. For hydro, count
the active faces on the actual mesh before choosing overlap. A large
ratio of interface area to slow volume favors global stepping or a
more compact time predictor. For degree-three OLDG, the matched
method minimizes duplicated boundary work but offers modest volume
savings. If energy control is required, the mortar needs an explicit
budget for its response matrices or iterations.

These counts do not certify stability or shock accuracy. They also
exclude load imbalance, synchronization latency, regridding and the
cost of extra vector passes. No package time stepper was modified.
