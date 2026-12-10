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

*(Not designed.)* `[compat]` allows KernelAbstractions 0.9 only, here
and in every Tree* package. In 0.10, `KernelAbstractions.CPU` is the
POCL (OpenCL) backend, and the native CPU backend is gone, with its
`static` option: `launch_by_owner!` calls `CPU(; static=true)`, so the
suite fails almost throughout on 0.10.5 (932 of 966 failures on
2026-11-07 are that call). Moving to 0.10 is therefore a port of the
CPU path, not a compat bump. It has to keep what the CPU backend
carries now: every block on its owner's thread and the first-touch
placement that follows ("What one process loses" in
[CODE.md](CODE.md#parallelism)), results bit-identical across thread
counts, the shaped CPU launch of the copy kernels, and the CPU
cross-check of the device folds. The candidates for the owner launch
are POCL's own threading, if it can be pinned to blocks, or a host
loop through `threaded_chunks` with one launch per block. The device
backends need releases that work with 0.10 (Metal 1.12 does; CUDA is
not checked).

*Done when* the suite passes on 0.10, thread scaling and the compile
times of `test/mpi_workload.jl` are no worse than on 0.9, and TreeAMR,
TreeIOHDF5 and the downstreams are released with `"0.10"` in their
`[compat]`.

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

*(Implemented on eschnett/TreeAMR.jl#67, 2026-12-09, and TreeIOHDF5's
side, its step 9, on a branch of its own, 2026-12-10: the releases
remain. Proposed 2026-12-07,
with Erik's decisions of that day. Requested by
TreeGRRMHD as its AMR-16, restated on M24's terms in its `CODE.md` on
eschnett/TreeGRRMHD.jl#31, with the symmetries on patches that its
request lets land later taken in. The design is *Chart components and
groups* under "Variables and their symmetries" in
[CODE.md](CODE.md#variables-and-their-symmetries), how it came about
under "Domain and boundaries" in
[HISTORY.md](HISTORY.md#domain-and-boundaries).)*
A field's components may be taken in a patch's **chart basis**, along
its chart axes, and may lie in several sets that the forest's maps carry
onto each other, a **group**. Every map the forest applies — a glue
entry, a turned entry, a mirror at a patch's reflecting face, and a
brick's mirrors and seams — then acts on them through
`variable_action`, as the brick's maps act on Cartesian components since
M24, and a set's fill tables are built per map pair rather than per
generator. It is what an integral over a mesh element needs on a forest
of patches, full or reduced by its symmetries: TreeGRRMHD's `A_d` and
`EMF_d` are the chart components of one-forms and `F_d` a flux through a
chart face, one component a set, and a glue between two shells of a ball
exchanges a radial axis with a tangential one, so the image of `A_1`
here is `±A_2` there. Since 0.3.5 TreeAMR refuses such a set
(`check_glue_layout`), and no staggered set of TreeGRRMHD builds on a
ball. It is not breaking: a set declared in the Cartesian basis, or by
keywords, fills bit for bit as today, `RotationPair` stays, and it is a
0.3.x release, with a TreeIOHDF5 release beside it.

**Decided** (Erik): the milestone is one step, one pull request and one
release, as M24; the group is `SetGroup`, which collides with nothing in
`Base` or in any Tree* package's sources (checked 2026-12-07), and
`RotationPair` stays an exported type with its checks; a group is a
collection of sets closed under every map of the forest, which may hold
several fields, and the explicit group is a statement TreeAMR checks
against the components; a chart set takes `glue = :interpolate` at a
kinked entry, its elements on the glued face averaged and its ghosts
beyond not written until AMR-17, and `glue = :copy` copies through the
rule; the symmetries on patches are part of the milestone; a chart set's
`parity`, `rotation` and `halfturn` hold `nothing`, it is declared by
`components` only, and TreeIOHDF5 saves the components of every set
declared by them; and `basis = :chart` is accepted only in the release
that delivers the rest, since TreeGRRMHD's prerequisite probe takes its
acceptance to mean that AMR-16 has landed.

**What the step delivers:**

- *The chart basis.* `TensorField(…; basis)` takes `:cartesian`,
  `:chart`, or a tuple naming one per index (`FS = TensorField(:FS, 2;
  basis = (:cartesian, :chart))`, a conserved vector's flux through a
  chart face). An index symmetry across two bases is refused. On a brick
  the chart axes are the Cartesian ones, and a chart set fills as the
  Cartesian set. `interpolate` of a chart-basis set on a forest of
  patches is refused, saying in which patch's basis its values would be.
- *The tables by map pair*, for every set: the transfers' map code
  (`mr` and its kin) names a column of the set's tables, built from
  `variable_action` of the map pair on its components or from its
  keywords, the projection of stage P included. A transfer's map pair
  follows from what its `GroupKey` holds already — the mirrored
  dimensions and their labels, the orientation and the glue's axis map —
  so blocks whose maps differ already fall in different groups.
- *`SetGroup(sets)`*: one forest, one element type and backend, no
  element set. It refuses, naming the component, the map and the image:
  a variable whose image under a map of the forest is in no set of the
  group; and a set whose image set's layout, centering and ghost widths,
  is not the map's image of its own. `check_glue_layout` asks this of
  the group; a lone edge or face set across a glue that exchanges its
  axes keeps 0.3.5's refusal, which then names the group as the way.
- *The calls that take a pair take a group*: `GhostSchedule(grp, ops;
  atlas)` and `UnifySchedule`, one schedule per set, built together;
  `fill_ghosts!`, `unify!`, `isunified`, `statevector`, `scatter!`,
  `gather!` and `regrid!`'s pairs (`grp => schedules`).
- *Copies through the rule.* At a turned entry, at a reflecting face and
  under `:copy`, a transfer reads the image set and applies the sign;
  edges and corners prolongate and restrict through the same rule, and
  stage P projects a chart component on a mirror plane by its own
  parity there. Under the identity map this is today's fill.
- *Stage A across sets.* At a kinked entry an element on the glued face,
  a patch corner's line included, is averaged over its copies in member
  order, `x₁ + Σ (x_m − x₁)/M`, each copy read from its own set through
  the rule, beside a symmetry as M21's classes of exact copies:
  `mean_gather_kernel!` reads a member by set as well as by block and
  point. The primary mask marks one copy of each element, so a fold with
  `primaries = true` counts it once.
- *Ranks.* A group's sets and each field's basis enter `actionhash`, so
  a group declared differently on two ranks is refused on all of them.
- *Regridding.* `regrid!`'s guard for a set interpolated across a glue
  holds for a group: no refinement boundary at a kinked entry.
- *Reduced layouts for the tests*: a five-patch disk in `test/helpers/`
  (MP-1's shape, until TreeMultiPatch has one), and the seven-patch
  ball of `test/helpers/ball.jl`, each also cut to a half by a mirror
  and to a quarter by a turn about the axis, as the geometry under
  [Symmetries on patches](CODE.md#symmetries-on-patches) describes.
- *A chart set's declaration fields.* `parity`, `rotation` and
  `halfturn` hold `nothing` for a set with a chart index, and a chart
  set given those keywords is refused, saying that its parity differs
  from patch to patch; a Cartesian set's hold what they hold today.
- *TreeIOHDF5 saves components*, a change of the [companion
  interface](CODE.md#companion-interface) and a TreeIOHDF5 release: for
  every set declared by them, each field once (name, rank, index
  groups, basis per index) and each variable's field and indices, from
  which `read_layout` rebuilds `components`. A Cartesian set keeps its
  `parity`, `rotation` and `halfturn` attributes, so a reader that
  ignores the components loads it correctly and the file lists no
  feature for it; a file holding a chart set lists a new feature, so
  that an older reader refuses it rather than rebuild the set without a
  declaration. No format version bump, on the precedent of `patches`,
  `elements` and `patch_symmetry`. A group is not stored: the caller
  rebuilds it after the sets, as it rebuilds the schedules.
- *The documents*: *Chart components and groups* under "Variables and
  their symmetries" in `CODE.md` made current and its **(proposed)**
  removed; "Symmetries on patches" with what a mirror and a turned entry
  do to a chart index; the kinked rule where "Glued faces" and "Finite
  differences across a glue" describe the copies and the refusal; the
  docstrings; the storage layer's API page.

The plan of the pull request settles: the map code's encoding, that the
`GroupKey` needs nothing more, and whether stage 0's search, memoised by
`neighbourhood_signature`, reads anything new that must enter its key;
how far `RotationPair`'s tables and checks become a group's, if that is
simpler than keeping both; keeping the set index of a member out of a
Cartesian set's launch path, so that it compiles nothing new; and the
shape of the cross-set read, so that AMR-17's interpolation, which reads
`D` sets with a weight each (the Jacobian `M^c_a`) where stage A reads
them with a sign, is an addition to it.

*Done when:*

- the action takes a chart one-form across a glue that exchanges and
  reverses axes, across a turned entry and at a mirror plane on a
  patch, to the documented component and sign, acts by label on the
  Cartesian index of `FS_{ia}` and by chart dimension on the other, and
  refuses a symmetry across two bases;
- the tables by map pair are bit for bit today's for every set the suite
  builds, keyword and component declarations alike, and the whole suite
  passes unchanged, a `RotationPair`'s fill included;
- on a brick cut into patches (`test/helpers/patch.jl`), glued as it was
  and with the patches' axes exchanged and reversed, in `D = 2` and `3`,
  the edge group of a chart one-form and the face group of `(Fρ, FS)`,
  with ghosts: the fill, `unify!`, `isunified`, the folds and a regrid
  are the brick's bit for bit, up to the rule's signs;
- on the five-patch disk and the seven-patch ball, an edge group and a
  face group, with `G = 0` and with ghosts: after `unify!` every element
  on a glue holds one number up to its sign on every patch holding it,
  at the lines where three and four patches meet too; a second `unify!`
  changes no bit; the face group's unified numbers on the two sides of a
  glue sum to zero as outward fluxes; and a fold over the primaries
  counts the distinct edges;
- on their halves and quarters, the same groups filled, unified and
  regridded are the full layout's, restricted, bit for bit up to the
  rule's signs, and a chart component odd under a mirror is zero on its
  plane;
- the same beside a Cartesian vertex set interpolated across the glues,
  in one state vector and one `regrid!` that refines the cube away from
  the glue;
- over one, two and three ranks (a case of `test/mpi_workload.jl`), on
  threads, and on a device in `gpu_tests.jl`'s flat form;
- `--trace-compile-timing` of `test/mpi_workload.jl` is compared against
  `main`, since the tables and the stage-A kernel's arguments change;
- the docs build, the local run and the gate pass; the downstream suites
  run as cluster jobs, TreeWave and TreeHydro, since the exchange
  changes, and TreeGRRMHD's step 28 against the branch, its probe
  reporting AMR-16 present; TreeIOHDF5's suite runs against the branch,
  a chart group on the half ball surviving a checkpoint and a restart
  bit for bit, a set declared by Cartesian components restarting
  declared by them, and the release before it refusing the chart
  group's file by its feature and loading the Cartesian one;
- TreeAMR 0.3.x is released, and TreeIOHDF5 with the new version in its
  `[compat]`.

Not in M25: ghosts of a chart group beyond a kinked entry (AMR-17); a
group at a refinement boundary on a kinked glue; `interpolate` of a
chart-basis set on a forest of patches; index variance and density
weights, which only a Jacobian that is not a signed permutation needs
(AMR-17); and a map composed with an internal symmetry.
