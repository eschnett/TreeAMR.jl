# TreeAMR.jl — Plan

Each milestone has a concrete acceptance test; serial correctness is
established before any parallelism. The numbers are the order the
milestones were planned in, and the list below is in execution order.

**Contents**

- [Milestones](#milestones)
  - [M0 — Scaffolding](#m0--scaffolding)
  - [M1 — Tree core](#m1--tree-core)
  - [M2 — Ghost exchange and default operators](#m2--ghost-exchange-and-default-operators)
  - [M3 — Wave equation and OrdinaryDiffEq](#m3--wave-equation-and-ordinarydiffeq)
  - [M4 — Regridding](#m4--regridding)
  - [M5 — Multi-threading](#m5--multi-threading)
  - [M6 — GPU](#m6--gpu)
  - [M8 — Every centering, per-field-set ghost width, conservation, Burgers](#m8--every-centering-per-field-set-ghost-width-conservation-burgers)
  - [M10 — Reflecting boundaries](#m10--reflecting-boundaries)
  - [M11 — Point interpolation](#m11--point-interpolation)
  - [M9a — Checkpoint and restart](#m9a--checkpoint-and-restart)
  - [M7 — MPI](#m7--mpi)
  - [M12 — Rotating symmetry](#m12--rotating-symmetry)
  - [M13 — Nested-mesh ghost fill](#m13--nested-mesh-ghost-fill)
  - [M14 — Half-turn symmetry](#m14--half-turn-symmetry)
  - [M15 — Folds over points](#m15--folds-over-points)
  - [M16 — Element centering](#m16--element-centering)
  - [M9b — Visualization export](#m9b--visualization-export)
  - [Release 0.2.0 with TreeIOHDF5](#release-020-with-treeiohdf5)
  - [M17 — Multi-patch forests (uniform)](#m17--multi-patch-forests-uniform)
  - [M18 — KernelAbstractions 0.10](#m18--kernelabstractions-010)
  - [M19 — Interpolation on element sets and patches](#m19--interpolation-on-element-sets-and-patches)
  - [M20 — TreeMultiPatch, and finite differences on patches](#m20--treemultipatch-and-finite-differences-on-patches)
  - [M21 — Symmetries on patches](#m21--symmetries-on-patches)
  - [M22 — Closed blocks](#m22--closed-blocks)
  - [M23 — Lagrange on sets interpolated across a glue](#m23--lagrange-on-sets-interpolated-across-a-glue)
  - [M24 — Variables as tensor components](#m24--variables-as-tensor-components)
  - [M25 — Chart components across sets and glues](#m25--chart-components-across-sets-and-glues)
  - [M26 — Checkpoints back in TreeAMR](#m26--checkpoints-back-in-treeamr)

## Milestones

### M0 — Scaffolding

Done. Its record is in [HISTORY.md](HISTORY.md#m0--scaffolding).

### M1 — Tree core

Done. The design is under "Tree structure" in [CODE.md](CODE.md#tree-structure); the record is in [HISTORY.md](HISTORY.md#m1--tree-core).

### M2 — Ghost exchange and default operators

Done. The design is under "Ghost filling" and "Operators" in [CODE.md](CODE.md#ghost-filling); the record is in [HISTORY.md](HISTORY.md#m2--ghost-exchange-and-default-operators).

### M3 — Wave equation and OrdinaryDiffEq

Done. The design is under "Time integration" and the interface-order rule under "Operators" in [CODE.md](CODE.md#time-integration); the record is in [HISTORY.md](HISTORY.md#m3--wave-equation-and-ordinarydiffeq).

### M4 — Regridding

Done. The design is under "Regridding" in [CODE.md](CODE.md#regridding); the record is in [HISTORY.md](HISTORY.md#m4--regridding).

### M5 — Multi-threading

Done. The design and its measurements are under "Parallelism" in [CODE.md](CODE.md#parallelism); the record is in [HISTORY.md](HISTORY.md#m5--multi-threading).

### M6 — GPU

Done. The design and its measurements are under "Parallelism" in [CODE.md](CODE.md#parallelism); the record is in [HISTORY.md](HISTORY.md#m6--gpu).

### M8 — Every centering, per-field-set ghost width, conservation, Burgers

Done (M8a and M8b). The design is under "Centerings", "Operators" and "Conservation at coarse-fine faces" in [CODE.md](CODE.md#centerings); the record is in [HISTORY.md](HISTORY.md#m8--every-centering-per-field-set-ghost-width-conservation-burgers).

### M10 — Reflecting boundaries

Done. The design is under "Domain and boundaries" and "Ghost filling" in [CODE.md](CODE.md#domain-and-boundaries); the record is in [HISTORY.md](HISTORY.md#m10--reflecting-boundaries).

### M11 — Point interpolation

Done. The design is under "Point interpolation" in [CODE.md](CODE.md#point-interpolation); the record is in [HISTORY.md](HISTORY.md#m11--point-interpolation).

### M9a — Checkpoint and restart

Done. Since TreeAMR 0.2 the checkpoints are the companion package [TreeIOHDF5](https://github.com/eschnett/TreeIOHDF5.jl), whose `CODE.md` has the design; the record is in [HISTORY.md](HISTORY.md#m9a--checkpoint-and-restart).

### M7 — MPI

Done, 2026-10-02 (steps 0–9 and 6b). The design is under "Distributed meshes" in [CODE.md](CODE.md#distributed-meshes), and what it leaves for later under "Performance work left for later" there; the record is in [HISTORY.md](HISTORY.md#m7--mpi).

### M12 — Rotating symmetry

Done, 2026-10-03 (steps 0–10). The design is under "Domain and boundaries" and "Rotating seams" in "Ghost filling" in [CODE.md](CODE.md#ghost-filling), and what it leaves open under "Open questions"; the record is in [HISTORY.md](HISTORY.md#m12--rotating-symmetry).

### M13 — Nested-mesh ghost fill

Done, 2026-10-20 (steps 1–4; step 4, a partition balanced per class of leaves, parked). The design is under "Ghost filling", "What the ghost fill costs" and "Stages" in "Distributed meshes" in [CODE.md](CODE.md#ghost-filling), and what it leaves open under "Performance work left for later" there; the record is in [HISTORY.md](HISTORY.md#m13--nested-mesh-ghost-fill).

### M14 — Half-turn symmetry

Done, 2026-10-21 (steps 0–8). The design is under "Half turn" in "Domain and boundaries" and *Half turns* under "Rotating seams" in "Ghost filling" in [CODE.md](CODE.md#ghost-filling), and what it leaves open under "Open questions"; the record is in [HISTORY.md](HISTORY.md#m14--half-turn-symmetry).

### M15 — Folds over points

Done, 2026-10-22. The design is under "Folds over points" in "Operations" in [CODE.md](CODE.md#folds-over-points), and what it leaves open there; the record is in [HISTORY.md](HISTORY.md#m15--folds-over-points).

### M16 — Element centering

Done, 2026-10-31 (steps 1–8). The design is under *The element centering* in "Centerings", the element-local family in "Operators", and "Ghost filling" and "Regridding" in [CODE.md](CODE.md#centerings), and what it leaves open under "Open questions"; the record is in [HISTORY.md](HISTORY.md#m16--element-centering).

### M9b — Visualization export

*(Not designed.)* After M7. The candidates:
- an XDMF sidecar that describes the checkpoint's own datasets as
  hyperslabs, for ParaView and VisIt (it grows by one grid per block);
- VTKHDF `OverlappingAMR` with restricted parents added, which turns
  leaf-only data into a real overlapping hierarchy and gives level of
  detail for about 1/7 more storage in 3D (ParaView only);
- Conduit Blueprint through Conduit.jl, for VisIt;
- a Parthenon-compatible export, which yt reads directly;
- sampling onto output grids (slices, a uniform box) through M11's
  `interpolate`.

An in-file view goes in a top-level group of its own and points at
the checkpoint's datasets without copying them, through links or
virtual datasets, as the layout under
[Checkpoint and restart](CODE.md#checkpoint-and-restart) leaves room for.

### Release 0.2.0 with TreeIOHDF5

Done, 2026-10-09: TreeAMR 0.2.0 and TreeIOHDF5 0.1.0 registered, the checkpoints moved to TreeIOHDF5; the release history is in [HISTORY.md](HISTORY.md#releases).

### M17 — Multi-patch forests (uniform)

Done, 2026-11-07 (steps 1–8 and TreeWaveOLDG's acceptance), released in TreeAMR 0.2.8 and TreeIOHDF5 0.1.7. The design is under "A multi-patch forest" in "Domain and boundaries" and "Glued faces" in "Ghost filling" in [CODE.md](CODE.md#domain-and-boundaries), and what it leaves open under "Open questions"; the record is in [HISTORY.md](HISTORY.md#m17--multi-patch-forests-uniform).

### M18 — KernelAbstractions 0.10

Done, and released in 0.4.0 (2026-12-15). The design is "The CPU backend"
in [CODE.md](CODE.md#the-cpu-backend); the record, with the light kernels'
slowdown at full occupancy that Erik accepted, is in
[HISTORY.md](HISTORY.md#m18--kernelabstractions-010).

### M19 — Interpolation on element sets and patches

*(Designed 2026-11-08. TreeAMR's steps 1–7 implemented 2026-11-09 and
released in 0.2.9, their record in
[HISTORY.md](HISTORY.md#m19--interpolation-on-element-sets-and-patches).
TreeWaveOLDG's steps 8 and 9 are not run: it locates points on the
seven-patch ball by `PatchPoint` and evaluates them by
`ElementPolynomial` for its waveform extraction, but its acceptance as
planned below has not been measured.)*
Point interpolation on the two things M11's
`interpolate` refuses, element sets (M16) and forests of patches (M17),
for TreeWaveOLDG's annulus and seven-patch ball: a horizon finder that
needs the metric and its first derivatives at physical points, and a
viewer that samples regular grids. The design is "Interpolation on
element sets and patches" in [CODE.md](CODE.md#interpolation-on-element-sets-and-patches);
the decisions taken in it are under "Point interpolation" in
[HISTORY.md](HISTORY.md#point-interpolation). Each step has the test that
says it is done:

1. **Location split from evaluation.** *(Implemented 2026-11-09.)*
   `LocatedPoints`, `locate`, and `interpolate(fs, pts, basis)`. *Done when* M11's tests pass unchanged,
   the split path reproduces the fused one bit for bit, and the
   thread-independence line still holds.
2. **The basis interface by position** *(implemented 2026-11-09)*, `t` in spacings from the block's
   origin in place of the continuous stored index. *Done when*
   `Lagrange` is bit for bit what it was.
3. **`ElementPolynomial` and the state-vector form.** *(Implemented
   2026-11-09.)* *Done when*:
   - it is exact on `Q_P` at random points, to a few eps;
   - a query at a node reproduces the node's value to rounding;
   - derivatives are exact on `Q_P`;
   - the measured rates on a smooth field over a refined forest are
     `P + 1` for the value and `P + 1 − maxₐ mₐ` for a derivative;
   - filling the ghosts with NaN leaves every result unchanged.
4. **`PatchPoint` on a forest of patches.** *(Implemented 2026-11-09.)*
   *Done when* chart points
   on a four-patch annulus agree bit for bit with the brick of four times
   the roots, a point on a glued face is located in the patch it names,
   and `Lagrange` is refused there.
5. **The atlas, the chain rule, and `outside = :mark`.** *(Implemented
   2026-11-09.)* *Done when* a
   test atlas on a brick, one affine map and one nonlinear map, matches
   analytic derivatives up to second order, a missing method is refused
   on the host naming it, and outside points are marked and filled with
   NaN.
6. **Grids and `element_lattice`.** *(Implemented 2026-11-09.)* *Done when* a `UniformGrid` and an
   `AffineGrid` give the values of the same points passed as an array,
   bit for bit, and `element_lattice` places its points where
   `positions` says.
7. **Distributed.** *(Implemented 2026-11-09.)* *Done when*, with an atlas, `LocatedPoints`' routing
   gives the serial values bit for bit at 1 and 3 ranks (a line of
   `test/mpi_workload.jl`).
8. **TreeWaveOLDG's acceptance.** The annulus's rotating mode and the
   seven-patch ball's plane wave, at random physical points that include
   glued faces and patch corners. *Done when* the value converges at
   `P + 1` and the gradient through the chain rule at `P`, and its
   annulus viewer draws a `UniformGrid` image.
9. **A horizon finder end to end**, as a script in TreeWaveOLDG's
   `bin/`, not in either suite. Kerr–Schild `γ` and `K` are filled at the
   nodes of a seven-patch ball, and ApparentHorizonFinder's
   `find_horizon` runs through a batched callback. *Done when* the
   horizon agrees with the analytic one at the element order.

*Done when* steps 1–9 pass, and TreeAMR is released with it.

### M20 — TreeMultiPatch, and finite differences on patches

*(Proposed 2026-11-22; its design decisions taken 2026-11-23; the
TreeAMR side designed in CODE.md, "Finite differences across a glue",
implemented in step 4 and released in 0.2.12. Steps 1, 3, 3b, 4 and 5
are done; step 2 and the rest of step 6 remain. The closed ownership
at glued faces and the appendix described below were M20's; M22's
closed blocks replaced both in 0.3.0, every block owning its closed
range.)*
TreeWave's scalar wave, a finite-difference scheme, on the patch systems
TreeWaveOLDG runs, as the simplified version of what
TreeGeneralizedHarmonic needs. The patch systems move out of
TreeWaveOLDG into a package of their own, **TreeMultiPatch**, which
TreeWave and TreeWaveOLDG use now and TreeGeneralizedHarmonic and
TreeGRRMHD later. Across a glue, TreeWave's ghosts are **interpolated**
from the patch across rather than copied; why, and the couplings not
taken, are under M20 in [HISTORY.md](HISTORY.md#m20--treemultipatch-and-finite-differences-on-patches).

**The split.** TreeAMR keeps what moves data: the forest of patches, the
glue and the ghost fill across it, interpolated ghosts included, point
location by `PatchPoint`, and the atlas *interface* (`chart_locate`,
`chart_map`, `chart_jacobian`, `chart_hessian`), whose design already
leaves inverting a map to the package that owns the patch system
("Interpolation on element sets and patches" in
[CODE.md](CODE.md#interpolation-on-element-sets-and-patches)).
TreeMultiPatch owns the patch systems, which TreeWaveOLDG's
`geometry.jl` holds today:

- each layout's roots, glue and forest builder, taking the forest's own
  keywords (`N`, `comm`, …) rather than a scheme's `P` and `E`, and the
  check that a forest is that layout;
- the map to physical space, with its Jacobian, the area vectors
  `S[d] = √g ∇ξ^d`, `√g`, and the second derivatives, generic in the
  number type and isbits, so that kernels on a device and the
  extended-precision tables evaluate them alike, and defined past each
  patch's box by at least the widest ghost region, since an
  interpolated ghost's position is the target's map there;
- the atlas methods, the inverse map included;
- `affine_patch` and `affine_map`, whether `√g` factorizes along a
  dimension, and the largest speed of light in chart coordinates for a
  time step.

The scheme stays in the application: TreeWaveOLDG's flux coefficients,
truncation tables, Cartesian gradient set and its rule that only affine
patches refine, and every application's exact solutions and boundary
hooks.

Why a package and not TreeAMR: TreeAMR's coordinates stay chart
coordinates ("A multi-patch forest" in
[CODE.md](CODE.md#domain-and-boundaries)); the maps want ForwardDiff,
StaticArrays and MultiFloats, none of which TreeAMR needs; and a new
layout should not cost a TreeAMR release and the TreeIOHDF5 release that
follows every one. TreeMultiPatch uses TreeAMR's exports only and takes
an ordinary `[compat]` range, not exact versions as a companion does:
needing an internal would mean the thing belongs in TreeAMR, exported.
TreeAMR's tests keep their own glue lists and atlases in `test/helpers/`
and do not depend on it.

**Interpolated ghosts.** The TreeAMR side is designed under
"Finite differences across a glue" in
[CODE.md](CODE.md#finite-differences-across-a-glue) (proposed); what
follows is the plan's summary of it. A ghost of a block at a glued
face, edge or corner sits at the point the target patch's map, extended
past its box, names. The schedule locates that point once, at build
time, through the atlas and the search of M19's location step, in
whichever patch holds it; each fill then evaluates a Lagrange stencil
there. Between ranks the sender computes (decided): the rank that owns
the source points applies the stencil and sends the value in the
schedule's own point-to-point messages, laid out once when the schedule
is built, as a copy's are. M19's routing, an `allgather` and an
`alltoallv` on every `interpolate`, is for occasional batches and stays
out of the fill. So no tree query and no collective enters the
per-evaluation path, a patch corner has a source like any other ghost,
and the refusals of a patch corner and of a reversed vertex-like axis
across a glue do not apply to an interpolated set. The stencil reads
the patch across's points, its face planes included, and its ghosts
inside that patch, but not its ghosts across a glue, which are
interpolated from this one; so the interpolation runs as a stage of its
own, after phase 1 and the boundary hook and before phase 2. Copying
stays what an element set does across a glue, since its
face nodes are its coupling. Decided, and still to settle in step 4:

- **Global components** (decided). TreeAMR interpolates each variable
  as a scalar. The states hold global tensor components, Cartesian, as
  TreeGeneralizedHarmonic's do today, so an interpolated value needs no
  transformation, and TreeWave's `u` and `v` are scalars. Patch-local
  components would need each interpolated tensor transformed into the
  target patch's basis by the Jacobians of both maps at the point; that
  callback is not in M20.
- **Touching patches, not overlapping.** The patches tile, as M17 built
  them, sharing only their face planes; overlap is the overset case
  CODE.md rules out. The price is the off-centered stencil at the
  patch's edge, which cost no accuracy in step 3b, and the dissipation
  the patch corners need.
- **The interpolation order**, a keyword with no default, since what a
  derivative stencil of order `p` needs from its ghosts is the scheme's
  to say.
- **Closed ownership at glued faces** (decided). Every point on a
  glued face is a degree of freedom of each patch holding it, evolved
  by each with its own stencil: a block on a patch's high glued face
  owns its high face plane too, `N + 1` planes along that dimension,
  and a point on a patch edge or corner is evolved by every patch
  there. The copies of a point differ by the scheme's error, as on
  overlapping grids, and nothing averages them. Why, against the
  alternatives, is under M20 in
  [HISTORY.md](HISTORY.md#m20--treemultipatch-and-finite-differences-on-patches):
  half-open ownership, a patch owning its low face planes only, leaves
  two of the seven-patch ball's eight corner lines to no shell whatever
  the orientation, and step 3b found them impossible to extrapolate
  stably. Closed ownership owns them three times over, needs no
  orientation rule, no averaging and no exchange back to an owner,
  treats every glued face alike and so keeps the ball's symmetry, and
  was stable in every test at `ε = 0.5`, the dissipation that the
  corners where three patches meet need under any coupling. Overlap of
  one plane or more failed at least one test.
- **An appendix to the state** (decided). The core stays `N^D` per
  block per variable ("Shared points and half-open ownership" in
  [CODE.md](CODE.md#centerings)), and the high face planes that closed
  ownership adds, on blocks at a patch's high glued face, follow the
  cores in the state vector as an appendix. A brick has none, so
  nothing changes for it, and the change is additive. The planes are
  stored already, as every vertex-like set stores its non-owned high
  plane; what changes is that they are evolved: `statelength`,
  `scatter!` and `gather!` carry the appendix; `statearray` stays the
  cores' array, and `statearray(u, fs; appendix = true)` the whole state;
  `map_blocks!` on a set with an appendix requires `appendix = true` or
  `false`, so that the application's right-hand side covers the planes
  by choice; the fill skips them; the flat device launches, the MPI
  message layouts and TreeIOHDF5's format learn of them. A fold or norm
  counts a point once, at the copy of the lowest-numbered patch holding
  it. A glue's low face plane,
  owned under half-open ownership already, is unchanged. Closed
  ownership was rejected for bricks because the copies of a point at a
  coarse-fine face drift apart ([HISTORY.md](HISTORY.md#centerings));
  across a kinked glue no copy can be exact anyway, step 3b measured the
  drift stable, and the next item keeps coarse-fine faces away from it.
- **No refinement boundary at a glue** (decided, for now). A
  coarse-fine face, edge or corner never touches a glued face, and a
  block on a glued face keeps its level through `regrid!`, so that
  neither the interpolated ghosts nor the appendix meet a level
  difference, and the appendix is never prolongated or restricted.
  `GhostSchedule` refuses an interpolated set on a forest that breaks
  this, and `regrid!` refuses a change that would, each saying why.
  Lifting it, with interpolation from a leaf at another level and the
  appendix in the regrid transfers, comes after M20.
Each step has the test that says it is done:

1. **TreeMultiPatch**, with `PolarAnnulus`, `SevenPatchBall` and
   `ThirteenPatchBall` moved from TreeWaveOLDG, the balls' shells
   reoriented with the radial axis outward, so that the outer sphere is
   every shell's high face and the hook's, and the thirteen-patch ball's
   atlas declaring its aligned coordinates (`chart_aligned`: the radius
   between outer shells, both angles between an inner and an outer shell
   over one face). *Done when* the
   Jacobian, area vectors and second derivatives agree with
   ForwardDiff's, past the box too; `Σ_d ∂_d S[d] = 0` holds to rounding
   on every patch; `chart_locate` inverts `chart_map` at random points,
   glued faces and patch corners included; every declared alignment
   holds to rounding at random points past each box; each layout's `√g` integrates
   to its physical volume; every layout's forest builds and passes its
   check; and the maps run in a kernel on Metal.
2. **TreeWaveOLDG on TreeMultiPatch**, its geometry code removed and the
   scheme's kept — not done: TreeWaveOLDG still has its own. If M19's
   step 8 is not done by then, its atlases are written in
   TreeMultiPatch, not TreeWaveOLDG. *Done when* the annulus's, the
   seven-patch and the thirteen-patch ball's convergence tables and
   energies are what they were.
3. **TreeWave on the annulus.** Done 2026-11-24, before step 2, and
   vertex-centred only (Erik's decision), now on TreeWave's `main`: the
   rotating Bessel mode converges at the operator's order, two. The
   record is under M20 in
   [HISTORY.md](HISTORY.md#m20--treemultipatch-and-finite-differences-on-patches).
3b. **A prototype of the coupling.** Done 2026-11-23, on two tori and the
   cubed sphere's surface; closed ownership chosen. The record is in
   [HISTORY.md](HISTORY.md#m20--treemultipatch-and-finite-differences-on-patches).
4. **TreeAMR: closed ownership and interpolated ghosts across a
   glue.** Done 2026-11-24, serially, over MPI and on a device, and
   TreeIOHDF5 saves the appendix (released in its 0.1.11); two criteria
   restated by Erik. The design is in
   [CODE.md](CODE.md#finite-differences-across-a-glue); the record and
   the criteria as met in
   [HISTORY.md](HISTORY.md#m20--treemultipatch-and-finite-differences-on-patches).
5. **TreeWave on the seven-patch ball.** Done 2026-11-24, before step
   2, now on TreeWave's `main` against the registered 0.2.12: the plane
   wave converges at second order in L2 and near the glues, the closed
   ball's energy falls over 33 crossings at `ε = 1/2`, the quadrature
   gives the volume at second order, and both inversion and the mirror
   hold to rounding. The record is under M20 in
   [HISTORY.md](HISTORY.md#m20--treemultipatch-and-finite-differences-on-patches).
6. **The releases.** TreeAMR 0.2.12 and TreeIOHDF5 0.1.11 are
   registered (2026-11-25; the record is in
   [HISTORY.md](HISTORY.md#m20--treemultipatch-and-finite-differences-on-patches)).
   Left: TreeMultiPatch registered, its 0.1.1 (`[compat] TreeAMR =
   "0.3.1"`) submitted to General as a new package on 2026-11-30 and
   waiting out the three days General gives one
   (JuliaRegistries/General#178332); then TreeWave, whose 0.1.1 is
   merged and takes TreeMultiPatch from its `main` through `[sources]`,
   and TreeWaveOLDG, after step 2, released with a `[compat]` bound in
   its place.

Not in M20: refinement boundaries at a glue; the transformation of
patch-local components; per-patch face kinds, for a reflecting or
outflow outer sphere (the face kinds are per `(dim, side)`, and a cubed
sphere is glued on every one), which TreeWave's Dirichlet hook does not
need and the GR codes' outer boundaries will; and
TreeGeneralizedHarmonic and TreeGRRMHD on patches.

*Done when* steps 1–6 pass.

### M21 — Symmetries on patches

Done, 2026-11-30 (steps 1–7), released in TreeAMR 0.3.1. The design is "Symmetries on patches" in [CODE.md](CODE.md#symmetries-on-patches); the record, with the plan as it stood, is in [HISTORY.md](HISTORY.md#m21--symmetries-on-patches).

### M22 — Closed blocks

*(Proposed 2026-11-25, with Erik's decisions of that day; the
design is "Closed blocks" in [CODE.md](CODE.md#closed-blocks), the
record under M22 in [HISTORY.md](HISTORY.md#m22--closed-blocks).
Released in TreeAMR 0.3.0 on 2026-11-27, with TreeIOHDF5 0.2.0 and
every downstream ported. Two items remain, both marked **(open)** in
[CODE.md](CODE.md#closed-blocks): step 3's vertex convergence table,
waiting for Erik's review, and step 9a.)*
Vertex-like dimensions own their closed range, `N + 1` points, so that
domains, refined regions, seams and glues are symmetric by
construction; shared points are stored by every block holding them and
unified by the fill. It replaces half-open ownership and its
work-arounds — symmetric walls, the derived wall row, the half turn's
shifted slab, the appendix of a set interpolated across a glue, and the
refusals that cite ownership — and it is a breaking release, 0.3.0,
for TreeAMR, TreeIOHDF5 and every downstream.

**Decided** (Erik): the state is uniform and holds every copy,
`∏(N + c_d)` per block; at a coarse-fine face the fine block is the
authority; half-open ownership is removed, not kept as an option; the
copies across a kinked glue are averaged; an outer wall is evolved
unless the hook prescribes it; unifying is a stage of its own in the
fill, to be measured; `unify!` on a state vector is offered and
optional; the interface restriction becomes `unify!` on a flux set;
positions are formed from integer coordinates, so that every copy of a
point is at one position bit for bit.

**How it is built.** Step 1 is independent of the rest and goes to
`main` by itself. Steps 2–10 are built on an integration branch,
`m22`, each as a pull request into it, so that `main` stays releasable
until the branch merges; the releases are step 11.

- *No half-open path is kept beside the new one.* What a later step
  rebuilds is refused by `GhostSchedule` until then — reflecting and
  outflow faces, a seam, a forest of patches, a mesh with two levels —
  with a message naming the step, rather than left half-working.
- *A test that needs a later step is pending*, by testset, marked in
  the test file with the step that brings it back, and by case in
  `test/mpi_workload.jl` and the thread workload. A step is done when
  the testsets it names are back and pass, on the CPU, in the flat
  form `gpu_tests.jl` runs, over simulated ranks and under MPI; the
  branch merges when none is pending.
- *Each step begins with a written plan against the code*, on its pull
  request and reviewed before any code: the functions that change, the
  keys and ranges, what is deleted, and the testsets that come back.
  The plan settles what the design leaves to the implementer, named
  under each step below, and records it in `CODE.md` as it lands.
- *The cost is measured at step 5*, as soon as the downstream's nested
  mesh fills, so that a change of the fill's partition costs the steps
  before it and not the whole milestone.

Steps:

1. **Positions from integer coordinates** — done: every position is
   formed by `nodeposition` from integer coordinates ("Positions" under
   [Centerings](CODE.md#centerings)); the record is M22 step 1 in
   [HISTORY.md](HISTORY.md#m22--closed-blocks).
2. **The layout, the uniform fill and outer faces** — done on `m22`:
   the closed own range, stage 0 and the symmetric partition, the
   primary mask with the reductions that take each point once and
   `isprimary`, the trapezoid's weights, `unify!`, and the hook at an
   outer face, the wall evolved or prescribed (stage W), on uniform
   meshes with periodic and outer faces; what later steps rebuild is
   refused until then, its tests pending. The design text is under
   [Closed blocks](CODE.md#closed-blocks) (*Stage 0, the mask and the hook*),
   the record, with what the code corrected in the design, is step 2 in
   [HISTORY.md](HISTORY.md#m22--closed-blocks).
3. **Coarse-fine faces.** Stage 0's injections, the mask across
   levels, prolongation into ghosts only, on meshes refined once and
   left alone; the interface restriction as `unify!` on a flux set,
   with `InterfaceSchedule` and `restrict_interfaces!` removed. The
   plan settles: which finer neighbour fills the mid-plane of a halved
   range; whether `N ≥ 2G + 2` is still needed anywhere along a
   stagger. *Done when* the fill of a refined mesh is mirror-symmetric
   to rounding for a vertex-centered set (4.7 × 10⁻⁵ today); the vertex
   convergence tables under [Operators](CODE.md#operators) are
   re-measured and recorded; the interface tests pass on `unify!` with
   their conservation numbers, exact at same-level faces; and an
   edge-centered set's copies around an edge beside a diagonal finer
   block are one number. *Implemented on `m22`*, every done-when item
   passing but one: the vertex convergence table is re-measured (0.97 /
   1.92 in `D = 1`, 1.04 / 1.95 in `D = 2`, against 0.99 / 1.99 and 1.01 /
   1.99) and awaits Erik's review before [CODE.md](CODE.md#operators)
   records it; the step is done then. The record is step 3 in
   [HISTORY.md](HISTORY.md#m22--closed-blocks).
4. **Reflecting and outflow faces** — done on `m22`: the mirror about
   the wall plane, stage P after stage W, the clamp to the wall row;
   `walls`, `wall_stencil` and the derived wall row deleted. Its
   done-when, as corrected: a closed box, uniform and refined, is
   mirror-symmetric to rounding under every face kind without a
   keyword; an odd variable is zero on its mirror plane; a bitant
   domain's `total_mass` is half the full domain's and its
   `volume_weighted_norm` equal, exactly on dyadic data and to a few ulp
   otherwise. The design text is under [Closed blocks](CODE.md#closed-blocks)
   (*Walls*, *Stage P*), the record step 4 in
   [HISTORY.md](HISTORY.md#m22--closed-blocks).
5. **The first measurement, and the partition settled** — done: measured
   on Symmetry and Fir against the half-open baseline, and Erik decided
   on 2026-11-26 that stage 0 stays a stage of its own and that
   `map_blocks!` does not skip secondaries by default. The numbers are
   under [Closed blocks](CODE.md#closed-blocks), the record M22 step 5
   in [HISTORY.md](HISTORY.md#m22--closed-blocks). Merging stage 0 into
   phase 1 is to be revisited after step 9's repeated measurements
   (step 9a below).
6. **Regridding** — done on `m22`, ahead of step 5's cluster numbers
   (the review's decision): transfers over closed boxes, the kept
   blocks' copies over the created ones, flagging over the closed box
   ("Regridding" under [Closed blocks](CODE.md#closed-blocks)); the
   record is M22 step 6 in
   [HISTORY.md](HISTORY.md#m22--closed-blocks).
7. **Seams** — done on `m22`: quarter and half turns on the ordinary
   partition, the seam's copies under rule 2 and the axis under rule 3
   (`seam_shift` had already gone in step 2). The design text is
   *Seams* under [Closed blocks](CODE.md#closed-blocks), the record M22
   step 7 in [HISTORY.md](HISTORY.md#m22--closed-blocks).
8. **Glues** — done on `m22`, but for its last done-when item: a glue
   that copies in any pairing and with reversed axes, the lowest patch's
   copy the primary; a kinked glue's copies averaged by stage A; group
   keys carrying the glue's axis map. The wave on the balls at M20's
   dissipation is TreeWave's, whose ball code used the appendix, and is
   checked when the downstream is ported. The design text is *Glues*
   under [Closed blocks](CODE.md#closed-blocks), the record M22 step 8
   in [HISTORY.md](HISTORY.md#m22--closed-blocks).
9. **What is left in TreeAMR** — done: `interpolate!`'s windows, the schedule build of a
   vertex-like set made about as fast as a cell set's, the compile time
   cut, the documentation with the [migration
   note](docs/src/migration.md); no testset is pending. Step 5's
   measurements, `bench/mpi.jl` and the device suite on CUDA were
   repeated on the finished branch on 2026-11-26, and their numbers
   replace step 5's in [CODE.md](CODE.md#closed-blocks) (the studies
   are in M22 step 9's record in
   [HISTORY.md](HISTORY.md#m22--closed-blocks)).
   - 9a. **Stage 0 revisited**: on those numbers, whether stage 0 merges
     into phase 1 (Erik's decision of step 5, "revisit this later").
     Not decided; an **(open)** item under
     [Closed blocks](CODE.md#closed-blocks).
10. **TreeIOHDF5 and the downstreams** — done (TreeIOHDF5 0.2.0 on
    2026-11-27, every downstream's port merged on 2026-11-28): the
    closed format feature and
    what a file of half-open blocks becomes; TreeWave, TreeHydro and
    TreeGRRMHD (which drops `walls_to_state!` and its symmetry
    testset's bound), then the others, sized by `N .+ staggers(fs)`
    and forming their kernels' positions through `nodeposition`, as
    the [migration note](docs/src/migration.md) lists. Step 8's last
    done-when item comes here: TreeWave's wave on the seven-patch ball
    stays bounded at M20's dissipation, once its right-hand side no
    longer uses the appendix. *Done when* each suite passes against the
    branch from a scratch copy.
    - 10b. **Positions anchored at zero** (Erik's request, 2026-11-26):
      where zero is on a patch's grid, positions are formed from zero,
      so that a symmetric domain and its full box agree bit for bit at
      any spacing and a centred box is antisymmetric; elsewhere the low
      corner. *Done when* TreeGeneralizedHarmonic's quadrant and bitant
      against the box agree at `h = 5/48` at `main`'s level (4.0e−11 or
      better) and every port's suite passes against it. Numbered 10b so
      that the steps keep their numbers and the releases stay last.
    - 10c. **A point on a coarse-fine face read from the finest leaf**
      (the review's request; Erik's "yes", 2026-11-27): `locate_point`
      gives a point on a face, edge or corner that leaves of two levels
      share to the finest leaf
      holding it in its closed box, rule 1 of "One value per point";
      among leaves of one level the half-open rule stays. And an
      editing pass over [Closed blocks](CODE.md#closed-blocks). *Done
      when* step 9's mirror test holds with the coarse-fine face points
      put back, simulated ranks agree with serial, and the ports that
      call `interpolate!` pass against it.
    - 10d. **The anchor's fallback** (Erik's choice, 2026-11-27: "centre
      and symmetry face, unless there are disadvantages you found that i
      haven't seen yet"): off zero, a patch is anchored at a symmetry
      face of the dimension (reflecting, or the seam's), else at its
      centre (*Positions* under [Centerings](CODE.md#centerings)).
      *Done when* the rule is tested under each branch, the forward and
      inverse maps agree there, a reloaded checkpoint keeps its anchor,
      and every port's suite passes against it. Done, and taken out
      again by 10f.
    - 10e. **Positions in twice precision** (Erik, 2026-11-27, on
      `range`: "if so, use it"): tried and parked unmerged on
      `eschnett-claude/m22-step-10e-range`; an open question in
      [CODE.md](CODE.md#open-questions).
    - 10f. **Back to the low corner** (Erik's question, "this is getting
      complicated. should we just get back to your original
      recommendation?", and his decision, 2026-11-27: "make it so"):
      positions from zero where zero is a level-0 node, else from the
      low corner, one `fma`, whatever the faces (*Positions* under
      [Centerings](CODE.md#centerings)). *Done when* the tests state
      what holds (edges, antisymmetry on zero, accuracy off it, no
      dependence on the faces), GH's quadrant and bitant agree with the
      box at about `5e−14` again, and every port's suite passes.
11. **The releases** — done: `m22` merged (eschnett/TreeAMR.jl#54) and
    TreeAMR 0.3.0 registered on 2026-11-27, TreeIOHDF5 0.2.0 with it,
    and M21 resumed on it.

Not in M22: refinement at a kinked glue; a patch corner's ghosts for a
set that copies; `map_blocks!` skipping the secondaries by itself,
unless step 5's numbers ask for it.

*Done when* steps 1–11 pass.

### M23 — Lagrange on sets interpolated across a glue

Done in TreeAMR (2026-11-30), for TreeGeneralizedHarmonic's horizon
finder in the thirteen-patch ball's cube; the release remains. The
design is under "Interpolation on element sets and patches" in
[CODE.md](CODE.md#interpolation-on-element-sets-and-patches); the record
is in [HISTORY.md](HISTORY.md#m23--lagrange-on-sets-interpolated-across-a-glue).

### M24 — Variables as tensor components

Done, and released in 0.3.6 (2026-12-06). The design is "Variables and
their symmetries" in
[CODE.md](CODE.md#variables-and-their-symmetries); the record is in
[HISTORY.md](HISTORY.md#m24--variables-as-tensor-components).

### M25 — Chart components across sets and glues

Done, and released in 0.3.9 (2026-12-10); TreeIOHDF5's side is
eschnett/TreeIOHDF5.jl#26, released after it. The design is *Chart
components and groups* under "Variables and their symmetries" in
[CODE.md](CODE.md#variables-and-their-symmetries); the record is in
[HISTORY.md](HISTORY.md#m25--chart-components-across-sets-and-glues).

### M26 — Checkpoints back in TreeAMR

*(Proposed 2026-12-15 at Erik's request, revised 2026-12-19, and decided
the same day: Erik accepted every answer the revision proposed, the
patch release 0.4.2 among them. Steps 1–7 are done, 2026-12-19, in
eschnett/TreeAMR.jl#98: the gate passed, TreeHydro and TreeGRRMHD passed
against it and the shim, TreeGeneralizedHarmonic needs a test changed
first (step 9), and TreeWaveGR fails a test that fails without M26 too
([HISTORY.md](HISTORY.md#downstream-checks)).)* The checkpoints left
TreeAMR for TreeIOHDF5 in 0.2.0 (2026-10-08), to make TreeAMR smaller
and drop its HDF5 weak dependency, its `CRC32c` dependency and its
`__init__` ([HISTORY.md](HISTORY.md#code-structure)). The split has
proved tight rather than loose:
- **Lockstep releases.** TreeIOHDF5 uses the companion interface and
  pins exact TreeAMR versions ("Companion interface" in `CODE.md` until
  M26; [HISTORY.md](HISTORY.md#code-structure)). In the ten weeks since the
  split it has made 26 releases (0.1.1 to 0.2.14); 13 of them changed
  nothing in `src/` and only appended a TreeAMR version to the list,
  among them the last five.
- **No change of its own.** Every other release followed a TreeAMR
  milestone: patches (M17), symmetries on patches (M21), closed blocks
  (M22), the unified state, components (M24, M25). The format's
  decisions for those, the `chart_basis` feature for one, were taken in
  TreeAMR's design. The format was always TreeAMR's: the group
  `/TreeAMR.jl`, and `treeamr_version` in every file.
- **A wide interface.** The companion interface lists about thirty
  internal names and fields, some of which (`bcast`, `commnodes`) exist
  only for the checkpoints, and it changes with the design.
- **Copied tests.** TreeIOHDF5's suite copies TreeAMR's oracles and test
  applications (`oracles.jl`, `ghost_oracles.jl`, `wave.jl`,
  `burgers.jl`, `ball.jl`, `tables.jl`) verbatim, and keeping them
  verbatim took a pull request of its own (eschnett/TreeIOHDF5.jl#31).
- **The pin reaches the physics packages.** TreeHydro,
  TreeGeneralizedHarmonic, TreeGRRMHD and TreeWaveGR depend on both
  packages, so none of them resolves to a new TreeAMR until TreeIOHDF5
  has released for it, and each carries two bounds that must agree.
  On their GitHub `main` (2026-12-19) all four bound TreeAMR within
  0.4 (`"0.4"`, TreeGRRMHD `"0.4.1"`) and TreeIOHDF5 within 0.2
  (TreeHydro `"0.2"`, TreeGeneralizedHarmonic and TreeWaveGR
  `"0.2.13"`, TreeGRRMHD `"0.2.14"`); TreeHydro and TreeGRRMHD list it
  in `test/Project.toml` too. TreeBSSN plans its checkpoints through
  TreeIOHDF5 (a comment in `src/driver.jl`) and does not depend on it
  yet; TreeWave, TreeWaveOLDG and TreeMultiPatch do not use it.

M26 brings the checkpoints back, without bringing back what the split
removed.

**What moves.**
- TreeIOHDF5's five exports, `save_checkpoint`, `load_checkpoint`,
  `write_plain`, `read_plain` and `checkpoint_environment`, become
  TreeAMR's: stubs with their docstrings in `src/`, on a new API page
  `docs/src/api/io.md`, and the methods in a package extension,
  `TreeAMRHDF5Ext = "HDF5"`, which loads when an application loads
  HDF5. HDF5 is a weak dependency, as MPI is, so TreeAMR gains no hard
  dependency; `CRC32c` is a standard library.
- One extension on HDF5 alone suffices. The checkpoints use no MPI-IO:
  every file has one writer and, on reading, one opener, and the data
  travel between ranks as messages through TreeAMR's `Communicator`
  ("Checkpoints without parallel I/O" in TreeIOHDF5's `CODE.md`). So
  there is no extension on HDF5 and MPI together, and the serial HDF5_jll
  build serves every site.
- The tests, with the fixtures (`checkpoint-v1-*.h5`), the MPI workload
  and the device round trip; the copied oracles and applications go,
  since TreeAMR's own `test/helpers/` are the originals.
- The design: TreeIOHDF5's `CODE.md` sections "Checkpoint and restart"
  and "Checkpoints over MPI" replace the pointer that TreeAMR's
  "Checkpoint and restart" is now, and its `HISTORY.md` joins TreeAMR's
  by topic.
- The checkpoint benchmarks (`bench/checkpoint*.jl`,
  `bench/romio_hints`, `bench/stress_summary.sh`) and their jobs
  (`jobs/checkpoint-*`) move to TreeAMR's `bench/` and `jobs/`.

**What does not change.**
- The file format: the group `/TreeAMR.jl`, the format names, version 2,
  the features, `treeamr_version`. Files with `treeiohdf5_version` keep
  loading, and a new file records TreeAMR's version only.
- The functions' behaviour and keywords.

**Without HDF5.** A fallback method of each stub that throws an
`ArgumentError` saying to load HDF5, in place of the error hint that
needed `__init__`; the extension's methods are more specific and take
precedence (step 1).

**The release.** A 0.4 patch release, 0.4.2, rather than 0.5 as first
proposed: adding exports breaks nothing, and the exact pin makes it
safe, because no TreeIOHDF5 release up to 0.2.14 lists the new version,
so the resolver never loads an old TreeIOHDF5, whose functions would
clash with TreeAMR's, beside it. With TreeIOHDF5's last release (below)
at 0.2.15, all four downstreams, whose bounds admit TreeAMR 0.4.2 and
TreeIOHDF5 0.2.15, pick both up without a change of their own.

**TreeIOHDF5 afterwards.** A last release, 0.2.15, that depends on
TreeAMR and HDF5, re-exports TreeAMR's five functions (the same
bindings, so `using TreeAMR, TreeIOHDF5` has no clash) and says it is
deprecated, bounded by an ordinary `TreeAMR = "0.4.x"` with `x` the new
release, since it then uses exports only. Then the repository is
archived. Applications drop the dependency at their own pace. (Retiring
it with no last release would force every downstream to change before it
takes the new TreeAMR.)

**The companion interface.** With no companion left, the section
"Companion interface" in `CODE.md` and its exact-version lists go, its
reasons recorded in `HISTORY.md`, and the names it lists become ordinary
internals; the rule in `CLAUDE.md` keeps the physics packages' half
("exported and `public` names only"). A future companion would bring the
arrangement back with it. TreeIOHDF5's precedent argues for not making
one: the point-interpolation package was not split off for the same
reason ([HISTORY.md](HISTORY.md#code-structure)).

**The suite's budget.** TreeIOHDF5's local run took 294 s on 2026-12-04
against its own 300, and TreeAMR's local run is already over its five
minutes (7 min measured). The quick tier takes the device round trip (7
s at one thread in TreeIOHDF5's run), the refusal of a communicator
without a verb (1 s) and the core of the round trip, over centerings and
face kinds with the fixtures, at most 30 s; the rest of
`checkpoint_tests.jl` is marked `@tier :gate`, and the restarts, the
geometry, the components and the MPI checkpoint workload go to the gate
tier as files. HDF5 enters `test/Project.toml`; the rule "the test
environment must not gain a device package" is unaffected.

**The MPI workload.** TreeIOHDF5's workload stays a workload of its own,
`test/checkpoint_mpi_workload.jl`, rather than merging into
`test/mpi_workload.jl`: it loads HDF5, its runs wait on one another's
files, and it is the gate tier's, while `mpi_workload.jl` is in the
quick tier. Both stay self-contained and deterministic, and they share
`test/mpi_jobs.jl`.

**History.** The files are copied, not merged with their git history:
the first commit names TreeIOHDF5's commit it copies, and the history
stays readable in TreeIOHDF5's archived repository.

**How it is built.** Steps 1–5 are one pull request against `main`, one
commit or more per step, so that `main` never has the checkpoints half
moved; steps 6 and 7 check it; step 8 is a pull request in TreeIOHDF5;
step 9 the releases. The source is TreeIOHDF5's `main` at the time
(be81e82 at 0.2.14); a TreeIOHDF5 change merged after it is carried over
before step 5 ends.

1. **The extension and the exports.**
   - `Project.toml`: `HDF5 = "0.17"` under `[weakdeps]` and
     `[compat]`, `[extensions] TreeAMRHDF5Ext = "HDF5"`, and `CRC32c`
     under `[deps]` (a standard library: an extension may load only its
     parent's dependencies and its triggers). `MPI` needs no new
     extension: the checkpoints talk to other ranks only through the
     `Communicator` verbs that `TreeAMRMPIExt` implements.
   - `src/checkpoint.jl`, from TreeIOHDF5's `src/api.jl`: the five
     stubs with their docstrings, the examples' `using TreeAMR,
     TreeIOHDF5` becoming `using TreeAMR, HDF5`, and every "TreeIOHDF5"
     in the prose becoming TreeAMR or "the HDF5 extension". Each stub
     gets a fallback method, `f(args...; kwargs...)`, that throws an
     `ArgumentError` saying the function needs `using HDF5` when
     `Base.get_extension(TreeAMR, :TreeAMRHDF5Ext)` is `nothing`, and
     otherwise rethrows the `MethodError` the call would have raised,
     so that a wrong call with HDF5 loaded is not told to load it. The
     five are exported.
   - `ext/TreeAMRHDF5Ext.jl`, from `src/TreeIOHDF5.jl` and
     `src/hdf5.jl`: `import TreeAMR: save_checkpoint, …` so that its
     methods extend the stubs; the `using TreeAMR: …` list of internals
     unchanged, its comment no longer citing a companion interface. The
     provenance stops writing `treeiohdf5_version`, which
     `pkgversion` of an extension cannot give, and still reads it: the
     files TreeIOHDF5 0.1 and 0.2 load from before the split have none.
     The messages and test hooks that name TreeIOHDF5
     (`TreeIOHDF5.FAIL_PART`, "the TreeIOHDF5 and TreeAMR it was written
     with") name the extension.

   *Accept:* `using TreeAMR` loads no HDF5; `using TreeAMR, HDF5` loads
   the extension; each function called without HDF5 throws the
   `ArgumentError`, and with HDF5 and wrong arguments a `MethodError`;
   `--trace-compile-timing` of `test/mpi_workload.jl` is unchanged
   against `main`, since nothing on a launch path changes.

2. **The tests.**
   - `test/Project.toml` gains `HDF5 = "0.17"`; `MultiFloats`, `SHA`
     and `Random` are there already.
   - The files, renamed where TreeAMR has one of the name:
     `checkpoint_tests.jl`, `checkpoint_restart_tests.jl`,
     `checkpoint_geometry_tests.jl`, `checkpoint_components_tests.jl`,
     `checkpoint_device_tests.jl`, `checkpoint_partition_tests.jl`,
     `checkpoint_mpi_tests.jl` and `checkpoint_mpi_workload.jl`; the
     fixtures in `test/fixtures/`. Each `using TreeIOHDF5` becomes
     `using HDF5`, and each `TreeIOHDF5.x` (the test hooks `FAIL_PART`,
     `OPEN_LOG`, `MAX_MESSAGE`, and `FEATURES`, `typename`) reads
     `CKPT.x`, with `CKPT = Base.get_extension(TreeAMR,
     :TreeAMRHDF5Ext)` defined once in `test/helpers/checkpoint.jl`.
   - TreeIOHDF5's copies of `oracles.jl`, `ghost_oracles.jl`, `wave.jl`,
     `burgers.jl`, `helpers/tables.jl` and `helpers/ball.jl` are
     dropped: on 2026-12-19 each differs from TreeAMR's only in its
     two-line header.
   - `test/helpers/checkpoint.jl` loads HDF5 at include time. Measure
     what `using HDF5` costs a test process: if it is under a second,
     the file joins `TEST_HELPERS`; otherwise each checkpoint test file
     includes it once, behind a guard, so that the other processes do
     not load HDF5.
   - `test/mpi_jobs.jl` takes what TreeIOHDF5's copy adds, the runs
     that wait for another run's files (`TREEAMR_CHECKPOINT_FROM`),
     without changing what `mpi_tests.jl` gets.
   - `test/test_groups.jl` lists the files with their tiers and
     one-thread seconds, as under "The suite's budget" above.
   - `jobs/gate-gpu.toml` runs `checkpoint_device_tests` beside
     `gpu_tests`, and the local run's device half does too.
   - **New:** a fixture written by TreeIOHDF5 0.2.14, serially, with a
     forest of patches, an element set and a set declared by chart
     components, so that a file TreeIOHDF5 wrote is loaded by every
     later TreeAMR, not only by this step's check. `checkpoint_tests.jl`
     loads it and compares it with the same save made by TreeAMR, every
     dataset bit for bit and the provenance apart.

   *Accept:* every moved testset passes by name
   (`julia --project=test test/runtests.jl checkpoint_tests …`); the
   gate tier runs all of them; the copies are gone and nothing failed
   for it.

3. **The documentation.**
   - `docs/src/api/io.md`, "Checkpoints": TreeIOHDF5's
     `docs/src/index.md` and `api.md` with the five `@docs` entries,
     the `TreeIOHDF5` module docstring dropped; `docs/make.jl` lists
     the page; `docs/Project.toml` gains HDF5, which the page's
     `jldoctest` needs.
   - `CODE.md`: TreeIOHDF5's "Checkpoint and restart" replaces the
     pointer that "Checkpoint and restart" under "Operations" is now,
     and its "Checkpoints over MPI" becomes a `###` section after
     "Distributed meshes"; its "Rules that span several files" join
     TreeAMR's, its "Tests" join "Tests", its "Open questions" join
     "Open questions". The layer table gains `src/checkpoint.jl` and
     `ext/TreeAMRHDF5Ext.jl`. "Companion interface" goes; every
     reference to it is rewritten (CLAUDE.md, TESTING.md, the comment
     in `test/partition_tests.jl`, "Distributed meshes"). The table of
     contents follows.
   - `HISTORY.md`: TreeIOHDF5's `HISTORY.md` by topic, following the
     sections it lands in; under "Code structure" the reversal of the
     split and its reasons, beside the split's own entry; the M26
     record.
   - `README.md` and `docs/src/index.md`: checkpoints are TreeAMR's
     again, with `using HDF5`.
   - `CLAUDE.md`: "What this is", the rule "Checkpoints are
     TreeIOHDF5's; do not bring HDF5 back", the companion half of the
     rule on physics and companion packages, "Companion checks" under
     "Commands", and the checkpoint jobs. `TESTING.md`: the companion
     suites. `jobs/downstream.toml`: its header's TreeIOHDF5 checkout.

   *Accept:* `julia --project=docs docs/make.jl` builds, doctests
   included; "TreeIOHDF5" is left in the repository only where it
   names the past or the files TreeIOHDF5 wrote: `HISTORY.md`, the
   provenance reader, the migration note, the fixtures and their tests.

4. **The benchmarks and jobs.** `bench/checkpoint/` with its own
   `Project.toml` (HDF5, MPI, the H5Z filter packages, `Printf`, and
   TreeAMR through `[sources]` as `../..`), holding
   `checkpoint.jl`, `checkpoint_inspect.jl`, `checkpoint_layout.jl`,
   `checkpoint_stress.jl`, `romio_hints` and `stress_summary.sh`;
   `jobs/checkpoint-smoke.toml`, `checkpoint-mpi.jl`,
   `checkpoint-stress.jl` and `checkpoint-stress-hpcx.jl`, their study's
   project now `bench/checkpoint`. `CLAUDE.md`'s "Commands" names them.

   *Accept:* `jobs/checkpoint-smoke.toml` runs on the site `local`.

5. **The migration note.** `docs/src/migration-checkpoints.md` (or a
   section of `docs/src/index.md`): replace `using TreeIOHDF5` by
   `using HDF5`, drop TreeIOHDF5 from `[deps]` and `[compat]`, and
   files load unchanged. The status at the top of `README.md`,
   `docs/src/index.md` and `CODE.md`; the version bump to 0.4.2.

6. **The local checks.** The local run (and the tiers moved until it
   is no longer than before step 2 plus the 30 s allowed); the device
   half on Metal with `checkpoint_device_tests`; the docs build; and in
   a scratch environment with TreeIOHDF5 0.1.11 and 0.2.14 from
   General, files of each, serial and from a two-rank run, loaded by
   this checkout.

7. **The cluster checks.** The gate on Symmetry on the pull request's
   head (`ci/gate.sh submit --site symmetry --post`), now with the
   checkpoint files; `checkpoint-mpi.jl` on Symmetry against
   TreeIOHDF5 0.2.14's numbers in its `HISTORY.md`, to show the move
   cost nothing; and the downstream suites (`jobs/downstream.toml`) of
   TreeHydro, TreeGeneralizedHarmonic, TreeGRRMHD and TreeWaveGR against
   this checkout and the shim's branch (step 8), each from its GitHub
   `main`. TreeHydro and TreeGeneralizedHarmonic name the checkpoint's
   files by TreeIOHDF5's conventions (`….h5.partial`,
   `<index>.<save id>.<j>.h5`) in their own `src/checkpoint.jl`, so the
   move keeps those names, which are part of the format anyway.

8. **TreeIOHDF5 0.2.15, the shim** (a pull request in TreeIOHDF5).
   `src/TreeIOHDF5.jl` keeps only `using TreeAMR`, `import HDF5` (which
   loads the extension) and `export` of the five names, TreeAMR's
   bindings, with a module docstring that says it is deprecated and
   names TreeAMR's version; `src/api.jl` and `src/hdf5.jl` go;
   `[compat] TreeAMR = "0.4.2"` (an ordinary bound, since it now uses
   exports only), `HDF5 = "0.17"`. Its test suite shrinks to a test that
   `TreeIOHDF5.save_checkpoint === TreeAMR.save_checkpoint` for each
   name, that `using TreeAMR, TreeIOHDF5` warns of no clash, and one
   round trip; its `README.md` and docs point at TreeAMR. The shim
   covers 0.4 only: TreeAMR 0.5 is when a downstream must have dropped
   it.

   *Accept:* the four downstreams' suites pass with their `[compat]`
   unchanged (step 7).

9. **The releases.** First, TreeGeneralizedHarmonic's prerequisite test
   accepts TreeAMR defining the checkpoint names when they are
   TreeIOHDF5's bindings (it asserts today that TreeAMR does not define
   them, and so fails against 0.4.2 and the shim, though the package
   works); merged there, or its CI fails on its next resolve. Then
   TreeAMR 0.4.2, merged and tagged; until TreeIOHDF5
   0.2.15 is registered, its 0.2.14 keeps every application on TreeAMR
   0.4.1, which is safe. Then TreeIOHDF5 0.2.15. Then Erik archives the
   TreeIOHDF5 repository. The downstreams drop the dependency in pull
   requests of their own, each a session of its own.

*Done when* the released TreeAMR saves and loads every checkpoint
TreeIOHDF5 0.2 writes, serially, under MPI and on a device, with files
written before the move loading unchanged; the downstreams resolve to it
with the shim and pass their suites; and TreeAMR's release needs no
release of another package beside it.
