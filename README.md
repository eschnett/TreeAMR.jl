# TreeAMR.jl

<img src="docs/src/assets/logo.svg" alt="TreeAMR.jl logo" width="160" align="right">

TreeAMR.jl implements a tree-based (octree-style) adaptive mesh
refinement (AMR) discretization for Julia. It provides mesh, storage,
and inter-grid operations.

[![CI](https://github.com/eschnett/TreeAMR.jl/actions/workflows/CI.yml/badge.svg)](https://github.com/eschnett/TreeAMR.jl/actions/workflows/CI.yml)
[![Documentation](https://img.shields.io/badge/docs-dev-blue.svg)](https://eschnett.github.io/TreeAMR.jl/dev)
[![codecov](https://codecov.io/gh/eschnett/TreeAMR.jl/graph/badge.svg?token=IHXP23WQ1H)](https://codecov.io/gh/eschnett/TreeAMR.jl)

[Partial differential equations
(PDEs)](https://en.wikipedia.org/wiki/Partial_differential_equation)
are often discretized on a spatial mesh. This package provides such a
mesh, consisting of squares (in 2d) or cubes (in 3d). In regions where
the solution requires a higher resolution,
[AMR](https://en.wikipedia.org/wiki/Adaptive_mesh_refinement) replaces
the mesh with a set of finer meshes.

See [CODE.md](CODE.md) for the full design document, [PLAN.md](PLAN.md)
for the milestone roadmap and [HISTORY.md](HISTORY.md) for how the
package got here, or the [documentation](https://eschnett.github.io/TreeAMR.jl/dev).
The package has completed milestone **M21** (after M8's every
centering, per-field-set ghost widths and conservation at coarse-fine
faces, M10's reflecting boundaries as a property of the domain, M11's
interpolation to arbitrary points, M9a's checkpoint and restart, M7's
distribution over MPI, M12's rotating symmetry, M13's faster ghost
fill on nested meshes, M14's half turn, M15's folds over points,
M16's element centering and M17's multi-patch forests): its
symmetries on patches — mirror planes and quarter and half turns on a
forest of patches, so that a ball of patches is computed in a half, a
quarter or an eighth of it — came with 0.3.1. M22's closed blocks, in
which a vertex-like dimension owns both face planes of a block and the
fill makes every copy of a shared point one number, came with 0.3.0 and
the changes a downstream makes for it (the [migration
note](docs/src/migration.md)). M19's point interpolation on element sets
and forests of patches, through an application's atlas, came with
0.2.9, its downstream acceptance not yet run; M20's ghosts interpolated
across a glue, for finite differences on a cubed sphere, came with
0.2.12, and TreeWave's wave runs on them on the seven-patch ball. M23 lets
`Lagrange` interpolate such a set at physical points on a forest of
patches. M24, released in 0.3.6, lets a field set name
its variables as components of Cartesian tensors (`TensorField`), from
which what every mirror and turn does to them follows. M25, released in
0.3.9, lets a component be taken in a patch's chart basis, and the sets
that hold a field's components be filled together as a `SetGroup`,
which the forest's maps carry onto each other, as an edge's circulation
or a face's flux on a ball of patches needs. M18, in 0.4.0, moves the
package to KernelAbstractions 0.10, whose CPU backend compiles every
kernel as device code, as a GPU's does (the [migration
note](docs/src/migration04.md)). M26, in 0.4.2, brings the checkpoints
back from the companion package TreeIOHDF5 as TreeAMR's own, loaded with
`using HDF5` (the [migration note](docs/src/migration-checkpoints.md)).
M28, not yet released, lets a field set store complex numbers and static
vectors, its weights and positions staying real.
M7 is measured on a
cluster: weak scaling to four nodes, the distributed run on CUDA GPUs
with and without a CUDA-aware MPI, and checkpoints. A first checkpoint,
one shared file written through MPI-IO, lost data between nodes on the
cluster's BeeGFS, so a distributed checkpoint is now an index and one
part file per I/O process, none written or opened by more than one
process, and every checkpoint carries checksums that a load verifies;
a thousand verified saves on four nodes lost nothing. M12 stores one
quadrant of a plane and fills the ghosts across its seam as the turned
image of the data, vector components mixed as each field set declares,
for a spinning object that no mirror maps onto itself; with a
reflecting face below `z = 0` it stores an octant. M13 prolongs a
vertex-centered fine point that sits on a coarse node by one tap per
dimension on the CPU, and lets the prolongation levels of a mesh that
do not depend on each other run at once, which on a nested mesh over
MPI takes the fill from the sum over its levels to one level.
M14 stores half a plane, its low face glued to itself by a half turn
about its middle, as Cactus's RotatingSymmetry180 does.
M15 folds every owned point of the mesh, with its position, level and
variables, into one accumulator, so that the norms of many regions come
from one sweep and one collective rather than one each.
M16 adds an element centering for element-local discontinuous Galerkin
schemes: elements of `P + 1` Gauss–Lobatto nodes on refined forests,
filled across element faces only and in one stage, with a coarse-fine
coupling that keeps a summation-by-parts scheme's discrete energy an
exact invariant.
M17 glues several bricks of roots, patches, at their faces, their axes
permuted and reversed as each glue says, for an annulus or a cubed
sphere on uniform meshes; the coordinates are chart coordinates, patch by patch,
and the application's map places each patch's points. It is
accepted by TreeWaveOLDG, whose scalar wave converges at order `P` on a
four-patch annulus, and was released in 0.2.8.
Next is visualization output (M9b).

This package is still under development. It is ready for experimental use.

**Contents**

- [Overview](#overview)
- [Installing](#installing)
- [Testing](#testing)

## Overview

TreeAMR is the mesh layer of a block-structured AMR code. It stores
the data, keeps the ghost zones filled, interpolates between levels,
and adapts the mesh. The equations, fluxes, boundary conditions, and
refinement criterion are decided by the application. A
finite-difference or finite-volume code written for one uniform block
should need little additional work to run on an adaptive mesh.

**The mesh.** The domain is a brick (rectangular grid) of octree
roots, each a block of `N^D` cells. Each block can be refined with a
factor of two between levels and 2:1 balance enforced across faces,
edges, and corners. Only the leaves of the tree store data, there is
no coarse data underneath refined regions. The leaves are kept as a
sorted vector of Morton keys, so neighbour finding is just arithmetic
on keys rather than pointer chasing, and periodic directions are built
into that arithmetic. Reflecting faces (symmetry planes, solid walls)
are declared on the domain too, with an even or odd parity per
variable, and the ghost exchange fills them itself; so are outflow
faces, whose ghosts repeat the nearest interior cell, and so is a rotating
symmetry, a quadrant whose two low faces are glued to each other by a
quarter turn, with a signed map per field set saying how a vector's
components turn, or a half plane whose low face is glued to itself by a
half turn. Other physical
boundaries need to go through a per-cell hook that the application
needs to define. The dimension `D`
is a type parameter, and the same code runs in 1D, 2D, and 3D, and the
tests cover all three.

**Global time stepping.** Every block advances with the same global
`dt`, set by the finest level. Ghost filling does
not need to interpolate in time. The whole hierarchy is one flat state
vector, so any time integrator from OrdinaryDiffEq.jl (or your own)
can drive an adaptive run exactly as it would a uniform one.
Conservation at coarse-fine faces reduces to a purely spatial
condition: the fine fluxes are averaged onto the coarse face within
each right-hand-side evaluation, with no flux registers necessary and
no corrections accumulated over time. The disadvantage is that coarse
levels take more steps than they need. For vertex-centered finite
differences there is an experimental alternative, in which the coarse
levels take one step for the finest level's two ("Two clocks" in
[CODE.md](CODE.md#two-clocks)).

**Numerics.** Inter-level transfer comes in two families since
finite-difference and finite-volume codes require different
properties. The *point-value* family is Lagrange interpolation of even
order, for schemes whose unknowns are values at points. The
*conservative* family restricts by exact cell averaging and prolongs
by reconstructing a polynomial of odd order and averaging it over the
fine cells, so both operators preserve the volume integral of
arbitrary data to roundoff. You would choose the order according to
the discretization scheme you are using. For example, to stay second
order across a refinement boundary, a second-derivative stencil needs
order-4 interpolation, and a flux divergence needs order-3
conservative prolongation, two orders above the differencing in either
family. The operators can also be *bounded* (`bounded = true`): the
order-3 conservative prolongation, or point-value interpolation of any
order, so that refining across a shock or a stellar surface creates no
new extrema and a positive quantity stays positive.

Fields (variables) can live at cell centers (cell averages), vertices,
faces, or edges, per dimension, and different field sets with
different centerings and ghost widths can coexist on one refinement
forest. A typical hydro setup might use a cell-centered state with two
ghost cells and face-centered fluxes without ghosts.

**Regridding.** The application needs to flag blocks, either directly
or through a per-cell criterion. TreeAMR does the rest automatically:
it buffers the flags (i.e. it increases the set of flagged cells
outwards to ensure that the newly refined region stays safe for some
time) and completes them to ensure the 2:1 balance. Blocks are only
coarsened once a whole sibling group agrees. TreeAMR then
rebuilds the tree, and transfers the data with the same operators it
uses for ghost filling. A block can change by at most one level per
regrid. Initial data is re-evaluated on each new mesh rather than
interpolated, iterating until the mesh stops changing.

**Performance.** All per-cell work is implemented as
KernelAbstractions kernels, so that one implementation runs
multi-threaded on the CPU and efficiently on a GPU. If you start Julia
with `--threads=auto` then everything is multi-threaded, with results
that are bit-identical across thread counts except for floating-point
sums such as norms and totals, which are promised to roundoff only (so
that a device may reduce hierarchically, as it does, and ranks may each
fold their own blocks). If you allocate the state vector storage with
`backend=CUDABackend()`, then the data and the exchange schedule live
on the device, and every kernel, the reductions included, runs on the
device. Both Float64 and Float32 are supported, and
the test suite passes both on CUDA (with both precisions) and on Metal
(which does not support double precision), and the device tests pass
on AMD GPUs (an MI250X, in both precisions). Some performance
measurements are listed in [CODE.md](CODE.md#parallelism).

**Tests.** The test suite contains two small applications. The scalar
wave equation, as a vertex-centered finite-difference code, converges
at second order on a refined mesh, and a travelling pulse followed by
a moving refined region matches the accuracy of a uniformly fine mesh
with fewer cells. Burgers' equation, as a cell-centered finite-volume
code, sends a shock through a refined region that regrids around it
and conserves the domain integral to one or two ulp over hundreds of
steps. A standalone sample application,
[TreeWave.jl](https://github.com/eschnett/TreeWave.jl), solves the
wave equation with a Löhner refinement criterion.

**Checkpoints.** A long run can stop and resume. `save_checkpoint`
writes the mesh, the evolved fields and the application's own run state
to one HDF5 file, and `load_checkpoint` reads them back exactly in a
new process, on any thread count or backend; at any thread count the
run then continues bit for bit. Only what cannot be recomputed is
stored: the leaves, and the fields without their ghost zones. HDF5 is
an optional dependency: the functions load with `using HDF5`. (From
TreeAMR 0.2.0 to 0.4.1 they were the companion package
[TreeIOHDF5](https://github.com/eschnett/TreeIOHDF5.jl), whose files
load unchanged.)

**MPI.** One forest runs over many processes when it is built with
`comm = MPI.COMM_WORLD`. Every rank holds the whole tree, which keeps
every tree query a local call, and stores the blocks of one contiguous
run of the space-filling curve. The ghost exchange, the interface
restriction, the reductions, the regrid (which also rebalances the
blocks between ranks), point interpolation and checkpoints all work
across ranks, on the CPU or on GPUs. The results are bit-identical to a
serial run at any rank count, except floating-point sums, which agree
to roundoff. MPI is an optional dependency too: the distributed
methods load with `using MPI`. A distributed checkpoint is an index file and one part file per node (or per rank, or per any
number of I/O processes), each written and read by a single process, so
it needs no parallel I/O; it loads at any rank count or serially.

**Still missing.** There is no visualization output yet; that is the
next milestone. The leaf-only storage also rules out multigrid
algorithms on the mesh hierarchy.

## Installing

```julia
using Pkg
Pkg.develop(url="https://github.com/eschnett/TreeAMR.jl")
```

## Testing

```julia
using Pkg
Pkg.test("TreeAMR")
```

This runs the quick tier of the suite, in three processes. The whole
suite is the gate tier (`TREEAMR_TEST_TIER=gate`), which is sized for a
cluster node; [TESTING.md](TESTING.md) has the tiers and their budgets.
