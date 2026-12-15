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

*(Proposed and accepted 2026-12-14, with Erik's decisions of that day;
built and measured 2026-12-14–15, the record in
[HISTORY.md](HISTORY.md#m18--kernelabstractions-010), the design "The
CPU backend" in [CODE.md](CODE.md#the-cpu-backend). Owner launch A was
taken. The light kernels' slowdown at full occupancy, open pending
[JuliaGPU/KernelAbstractions.jl#1020](https://github.com/JuliaGPU/KernelAbstractions.jl/issues/1020),
is accepted for 0.4.0 (Erik, 2026-12-15). Left: TreeIOHDF5's suite and
the downstream suites; the releases.)* `[compat]` allows KernelAbstractions 0.9
only, here and in every Tree* package. Every environment that loads
TreeAMR is therefore held below the releases that require 0.10:
CUDACore 6.5.1 (CUDA 6.5.1), AMDGPU 2.11, Metal 1.12.1 and GPUArrays
12.3 (General, 2026-12-13). That keeps every fix after them out of
reach, among them an AMDGPU bug Erik met on 2026-12-14, and it keeps
Frontier on AMDGPU 2.8 (`HISTORY.md`, M6).

**What 0.10 changes for TreeAMR**, read from the source of 0.10.9.
`KernelAbstractions.CPU` is an alias for `POCLBackend`: a CPU kernel is
compiled by GPUCompiler to SPIR-V, and PoCL runs it on Julia's default
thread pool through ThreadTeams. The native CPU backend is gone, and
four things follow.

1. *There is no static schedule.* `CPU(; static=true)` is a
   `MethodError`, and `launch_by_owner!` calls it: on 0.10.5 that call
   was 932 of the suite's 966 failures (2026-11-07). KA splits a
   launch's workgroups the way `Threads.@threads :static` does, by the
   same `divrem` as `equalsplit`, with block `k` starting on the pool's
   `k`-th thread, so one block per workgroup would place blocks as
   `threadchunks` does. But KA decides the schedule for itself. A
   launch of at most 8192 work-items that took under 4 µs last time runs
   on the launching task alone. A launch from a threaded region, or
   while another launch holds the threads, also runs on the launching
   task. The first launch of a grid, a launch whose number of
   workgroups changed, and any launch whose last run took 50 µs or more
   let idle threads steal workgroups from the others. No switch turns
   stealing off. A right-hand side on a large mesh takes well over
   50 µs, so it is exactly the launch that may lose its owners.
2. *A workgroup is capped.* PoCL refuses a workgroup larger than the
   kernel's maximum, 4096 work-items on the laptop: in the trial below
   a block of 4394 work-items was refused. A block of `32³` points, at
   TreeGeneralizedHarmonic's sizes, never fits, so one block per
   workgroup is not possible in general.
3. *A function called inside a kernel must compile as device code, on
   the CPU too.* On 0.9 the CPU ran a kernel as plain Julia and was the
   forgiving backend; on 0.10 no backend is. A test's initial-data
   function that reaches `sum` over an array failed to link: PoCL found
   recursion (`mapreduce_impl`). A downstream's `map_blocks!` body,
   coordinate function or initial data that runs on the CPU today can
   stop working, with no change to TreeAMR's API.
4. *The CPU emitter is gone.* The reasons recorded for three CPU-only
   choices were measured on it and need measuring again: `@index` must
   be assigned at statement level ("Rules that span several files" in
   [CODE.md](CODE.md#code-structure)); the copy kernels launch shaped
   on the CPU, because flat cost the scatter 2.3x ("The copy kernels on
   a device"); and the device folds avoid barriers because the CPU
   split the kernel at each one (the comment above the device
   reductions in `src/state.jl`).

**The trial** (2026-12-14, the laptop, 3 threads, KA 0.10.9 against
0.9.42). `launch_by_owner!` was patched to one block per workgroup on
0.10, falling back to KA's default workgroup for a block over 4096.
`tree_tests` and `group_tests` then passed but for the one testset of
item 3. They took 77 s on 0.10 and 75 s on 0.9, so compilation of this
sample did not change: GPUCompiler's SPIR-V costs about what the native
path did. PoCL's own on-disk kernel cache (`~/.cache/pocl`, 163 MB after
those two files) changed it by only 6 s. Not measured: the whole
suite, the compile times of `test/mpi_workload.jl`, and the speed of
any kernel under PoCL.

**Decided** (Erik, 2026-12-14): every function a kernel calls must
compile as device code, on the CPU too, and a migration note says so;
the port is TreeAMR 0.4.0, with KernelAbstractions 0.10 only, so that
downstreams move when they choose to and there is one CPU path and one
test matrix (a 0.3.x release that widened the bound would move every
downstream to PoCL on its next resolve, since the resolver takes 0.10
wherever it can); 0.4.0 holds the port and nothing else, leaving the
compatibility shims (`forest.reflecting`, `RotationPair`'s old field
names) as they are; and measurement decides the two questions below.

- **(open)** *The owner launch.* (A) KA's own split: one block per
  workgroup where it fits, and otherwise a block split along its last
  point axis into `W` workgroups. Ownership is then exact only when
  `W` is 1, and stealing can move any block of a long launch. PoCL's
  cap is the kernel's own, not only the device's: bounds-checked, the
  lattice kernel took at most 3874 work-items (the gate, 2026-12-14),
  and KernelAbstractions gives a kernel's cap only through internal
  functions, so A cannot know that a block fits. And a launch over a
  ranged ndrange counts `@index(Global, Linear)` from the range's start,
  so under B a `map_blocks!` kernel must take its block from the tuple
  index (the migration note says so). (B)
  TreeAMR's own split: a `Threads.@threads :static` loop over
  `threadchunks(nblocks)` in which each task launches its own block
  range, with a block offset as a kernel argument. KA runs a launch
  from a threaded region on the launching task, so every block stays on
  its owner and nothing is stolen. The cost is a block offset in every
  by-owner kernel and `nthreads()` launches a pass instead of one. A
  caller's own threaded region falls back as it does today. B keeps
  the rule exact without depending on KA's heuristics; A is less code.
  Step 3 decides.
- **(open)** *The shaped CPU launch and the fold's barriers*: kept,
  or dropped in favour of the device's forms, by step 3's numbers.

**Steps.**

1. *Port.* The owner launch, with both A and B built so that step 3
   can compare them; the `static` uses in `bench/stream.jl` and
   `bench/affinity.jl`; the KA bound. The suite passes on 0.10: every
   test function that does not compile as device code is rewritten and
   listed (step 5's migration note uses the list).
2. *The laptop.* The local run on 0.10 against 0.9, with
   `TREE_TEST_VERBOSE=1` to find any file or testset whose time
   changed, and the
   `--trace-compile-timing` comparison of `test/mpi_workload.jl`
   against `main`. The device half on Metal 1.12.1 or later.
3. *Symmetry.* `bench/threads.jl` and `bench/affinity_mesh.jl` at 1
   to 64 threads, `bench/copies.jl` and `bench/fold.jl` on the CPU, on
   0.9 and on 0.10 with A and B, pinned and unpinned (KA recommends
   ThreadPinning.jl's `pinthreads`). This decides the owner launch and
   the CPU forms. The results go to `CODE.md`, "Parallelism".
4. *Devices.* The gate on CUDA 6.5.1 or later; `jobs/mpi-gpu.toml`;
   AMDGPU 2.11 or later on Frontier, by Erik, after checking which ROCm
   it needs against Frontier's modules.
5. *Downstreams and the companion.* Each Tree* package's KA bound, a
   migration note for item 3, TreeIOHDF5's suite and a release of it
   with 0.4.0 in its `[compat]`, and the downstream suites as cluster
   jobs.

*Done when* the suite passes on 0.10 in every tier on every backend;
thread scaling on Symmetry at 64 threads and the compile times of
`test/mpi_workload.jl` are no worse than on 0.9, or the loss is
measured, recorded and accepted by Erik; and TreeAMR 0.4.0,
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

Done, and released in 0.3.9 (2026-12-10); TreeIOHDF5's side is
eschnett/TreeIOHDF5.jl#26, released after it. The design is *Chart
components and groups* under "Variables and their symmetries" in
[CODE.md](CODE.md#variables-and-their-symmetries); the record is in
[HISTORY.md](HISTORY.md#m25--chart-components-across-sets-and-glues).

### M26 — Checkpoints back in TreeAMR

*(Proposed 2026-12-15, for 0.5, at Erik's request; nothing is decided
yet. Open questions are marked **(open)**.)* The checkpoints left
TreeAMR for TreeIOHDF5 in 0.2.0 (2026-10-08), to make TreeAMR smaller
and drop its HDF5 weak dependency, its `CRC32c` dependency and its
`__init__` ([HISTORY.md](HISTORY.md#code-structure)). The split has
proved tight rather than loose:
- TreeIOHDF5 uses the companion interface and pins exact TreeAMR
  versions, so every TreeAMR release since has needed a TreeIOHDF5
  release beside it (it is at 0.2.12, mostly compat-only releases), and
  its suite before every release that touches the interface ("Companion
  interface" in [CODE.md](CODE.md#companion-interface)).
- TreeHydro and TreeGeneralizedHarmonic depend on both packages and
  carry two bounds that must agree.

M26 brings the checkpoints back, without bringing back what the split
removed.

**What moves.**
- TreeIOHDF5's five exports, `save_checkpoint`, `load_checkpoint`,
  `write_plain`, `read_plain` and `checkpoint_environment`, become
  TreeAMR's.
- Their implementation goes into a package extension,
  `TreeAMRHDF5Ext`, loaded when an application loads HDF5. HDF5 is a
  weak dependency, as MPI is, so TreeAMR gains no hard dependency.
  `CRC32c` is a standard library.
- The tests move into TreeAMR's suite, with the fixtures
  (`checkpoint-v1-*.h5`) and the MPI and device checkpoint tests.
- The checkpoint benchmarks and their jobs move to TreeAMR's `bench/`
  and `jobs/`.

**What does not change.**
- The file format: the group `/TreeAMR.jl`, the format names, version 2,
  `treeamr_version`. Files with `treeiohdf5_version` keep loading, and a
  new file records TreeAMR's version only.
- The functions' behaviour and keywords.

**TreeIOHDF5 afterwards.** **(open)** Either a last release that
re-exports TreeAMR's functions with a deprecation note, bounded
`TreeAMR = "0.5"` (and so with no exact-version list), or retired
outright. The first lets applications change their imports at their
own pace.

**The companion interface.** With no companion left, the exact-version
pinning has no user. **(open)** Whether "Companion interface" in
`CODE.md` goes, or stays for a future companion; and whether the
internals it lists keep their names.

**Other open questions.**
- **(open)** Parallel HDF5: TreeIOHDF5 writes one shared file through
  MPI-IO, so the extension needs HDF5 and MPI together. Is that one
  extension on both, `TreeAMRHDF5Ext = ["HDF5", "MPI"]`, or two?
- **(open)** The cost to the suite's budget. HDF5 enters the test
  environment, and the checkpoint tests join the quick or gate tier
  (TESTING.md).
- **(open)** `CLAUDE.md`'s rule "Checkpoints are TreeIOHDF5's; do not
  bring HDF5 back" changes with this milestone.

**Steps.**
1. *Move.* The extension, the exports, the tests, the fixtures, the docs
   (an API page for checkpoints) and the benchmarks, in one pull request.
   The rule in `CLAUDE.md`, the companion interface in `CODE.md`, and
   `HISTORY.md`'s record of the move.
2. *Check.* The local run, the gate on Symmetry, and the MPI checkpoint
   jobs that TreeIOHDF5 runs today (`jobs/checkpoint-*.toml` there).
3. *Downstream.* TreeHydro and TreeGeneralizedHarmonic change their
   imports and drop TreeIOHDF5 (or keep the shim); their suites run
   against the commit.
4. *Release.* TreeAMR 0.5.0; then TreeIOHDF5's last release, as decided
   above.

*Done when* TreeAMR 0.5.0 saves and loads every checkpoint TreeIOHDF5
0.2 writes, serially, under MPI and on a device, with files written
before the move loading unchanged; and the downstreams are released
against it.

