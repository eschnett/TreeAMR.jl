# TreeAMR.jl

TreeAMR.jl implements a tree-based (octree-style) AMR discretization for
Julia. It provides the mesh, the storage, and the inter-grid operations —
no physics.

See the [design document](https://github.com/eschnett/TreeAMR.jl/blob/main/CODE.md)
for the full design, and [PLAN.md](https://github.com/eschnett/TreeAMR.jl/blob/main/PLAN.md)
for the milestone roadmap.

The package has completed milestone **M16**: the tree core (Morton keys over a
brick of octree roots, neighbor finding, refinement and coarsening, 2:1
balance, periodic wraparound, block storage), the cached ghost exchange
with configurable interpolation operators, the state-vector coupling
that lets a standard ODE integrator drive the whole hierarchy, adaptive
regridding, multi-threading throughout, and GPU support: the storage,
the exchange schedule and every kernel follow a KernelAbstractions
backend of the caller's choosing. M7 distributes all of it over MPI.

M8 added the layout and the conservation. The ghost width `G` is a
[`FieldSet`](@ref) keyword, one per dimension, rather than a
[`Forest`](@ref) one, and a field set also carries a **centering** —
[`cellcentered`](@ref), [`vertexcentered`](@ref), [`facecentered`](@ref)
or [`edgecentered`](@ref) — so a [`GhostSchedule`](@ref) belongs to a
*layout* rather than to a forest. A flux fixup within each right-hand
side then makes a finite-volume scheme conservative across coarse-fine
faces, which under one global `dt` needs nothing else; on closed blocks
it is [`unify!`](@ref) on the flux set with a
[`UnifySchedule`](@ref).

M10 added reflecting boundaries: a face declared `reflecting` on the
forest is filled by the ghost exchange itself, with the parity each
variable declares on its field set (see [Reflecting boundaries](@ref)).

M11 added point interpolation: [`interpolate`](@ref) evaluates a field
set, and its first and second derivatives, at an arbitrary batch of
points, for a horizon finder or any other analysis that asks for values
where the mesh has none (see [Interpolating to points](@ref)).

M9a added checkpoint and restart, ahead of MPI because long runs need to
resume before they need more nodes: `save_checkpoint` writes the
forest, the evolved field sets and the application's own plain data to
one HDF5 file, and `load_checkpoint` reads them into a fresh
process, which continues bit for bit at any thread count. They load
with `using HDF5`, a weak dependency (see [Checkpoint and
restart](api/io.md)); from TreeAMR 0.2.0 to 0.4.1 they were the
companion package [TreeIOHDF5](https://github.com/eschnett/TreeIOHDF5.jl),
whose files load unchanged.

M7 added MPI: one forest runs over many processes,
`Forest(…; comm = MPI.COMM_WORLD)`, with the forest replicated on every
rank and the blocks distributed in contiguous runs of the curve. The
ghost exchange for every centering, the interface restriction, the
reductions, the regrid, point interpolation and checkpoints all work
across ranks. Results are bit-identical to a serial run at any rank
count, except floating-point sums, which agree to roundoff. MPI is a
weak dependency, loaded with `using MPI` (see
[Running distributed](@ref)). It is measured on a cluster: weak
scaling to four nodes, the distributed run on CUDA GPUs with and
without a CUDA-aware MPI, and checkpoints. A first checkpoint, one
shared file written through MPI-IO, lost data between nodes on the
cluster's BeeGFS, so a distributed checkpoint is now an index and one
part file per I/O process, none of them written or opened by more than
one process, and every checkpoint carries checksums that a load
verifies.

M12 added a rotating symmetry: a forest declared `rotating = (d1, d2)`
stores one quadrant of the plane, and the exchange fills the ghosts
across the seam as the turned image of the data, mixing the components
of vectors as each field set's `rotation` says, on every backend and
across ranks (see [Rotating symmetry](@ref)).

M13 made the ghost fill of nested meshes cheaper: a vertex-centered fine
point that sits on a coarse node is prolonged by one tap per dimension
on the CPU, and prolongation levels that read nothing from each other
run as one group, so over MPI a nested mesh's fill no longer waits for
its levels one after another.

M14 added the 180° counterpart of the rotating symmetry, a half plane
whose low face is glued to itself by a half turn about its middle (see
[Half turns](@ref)).

M15 added folds over points: [`mesh_fold`](@ref) hands its callback every
owned point with its variables, position, level and a per-block tag, and
carries any `isbits` accumulator, so that an analysis computes the norms
of many regions — spherical shells, levels, a band of blocks — in one
sweep and one collective.

M16 added an element centering for element-local discontinuous Galerkin
schemes: [`elementcentered`](@ref) with the order `P` on the
[`FieldSet`](@ref) holds elements of `P + 1` Gauss–Lobatto nodes, and
the [`ElementLocal`](@ref) operators fill them across element faces only,
in one stage, with a coarse-fine coupling that keeps a
summation-by-parts scheme's discrete energy an exact invariant. A regrid
refines and coarsens them exactly to the element's degree.

M17, released in 0.2.8, glues several bricks of roots, *patches*, at
their faces, for an annulus or a cubed sphere on uniform meshes (see
[Forests of patches](@ref)). M19, released in 0.2.9, interpolates
element sets through the element's own polynomial and forests of
patches at chart points or, through the application's atlas, physical
ones ([`locate`](@ref), [`ElementPolynomial`](@ref)). M20, released in
0.2.12, fills a finite-difference set's ghosts across a glue by
interpolation through the atlas, for the kinked maps of a cubed sphere
(`glue = :interpolate` on a [`FieldSet`](@ref)), as TreeWave's wave on
the seven-patch ball does. M23, implemented, lets
[`Lagrange`](@ref) read those ghosts, so such a set is interpolated at
physical points as on a brick. M22, closed blocks,
which this documentation describes, came with 0.3.0; what a downstream
changes for it is in [Moving to closed blocks](migration.md). M21, done
and released in 0.3.1, gives a forest of patches the symmetries a brick
has — mirror planes as faces of each patch they cut, and quarter and
half turns as glue entries — so that a ball of patches can be computed
in a half, a quarter or an eighth of it (see [Forests of
patches](@ref)). M24, released in 0.3.6, lets a field set
name its variables as tensor components instead of declaring their
parities and turns by hand (see [Variables as tensor components](@ref)).
M25, released in 0.3.9, lets a component be taken in a patch's chart
basis, and the sets that hold a field's components be filled together as
a `SetGroup` (see [Chart components and groups](@ref)).
M18, in 0.4.0, moves the package to KernelAbstractions 0.10, whose CPU
backend compiles kernels as device code, as a GPU's does: what that asks
of an application is in [Moving to KernelAbstractions 0.10](migration04.md).
M26, in 0.4.2, brings the checkpoints back from the companion package
TreeIOHDF5 as TreeAMR's own, loaded with `using HDF5` (see [Moving the
checkpoints into TreeAMR](migration-checkpoints.md)).
M28, not yet released, lets a field set store complex numbers and static
vectors, its weights and positions staying real (see
[Element types](@ref)).
Next is visualization export (M9b).

This page is a guide to the package. The docstrings are in the API
reference, one page per layer — [Tree and geometry](api/tree.md),
[Storage](api/storage.md), [Ghost exchange and conservation](api/exchange.md),
[ODE coupling](api/ode.md), [Regridding](api/regrid.md),
[Point interpolation](api/interpolate.md),
[Checkpoint and restart](api/io.md),
[Distributed meshes](api/distributed.md)
and [Internals](api/internals.md) — with an
[Index](api/genindex.md) of every documented name.

## Overview

The domain is a brick of `M₁ × … × M_D` octree roots. Refinement is
all-or-nothing, and only leaves carry data, so the leaves tile the
domain exactly:

```jldoctest overview
julia> using TreeAMR

julia> forest = Forest((2, 2); N = 8, periodic = (true, true));

julia> nleaves(forest)
4

julia> refine!(forest, first(forest.leaves));

julia> nleaves(forest)
7
```

The tree is a *linear* octree: a sorted flat vector of [`MortonKey`](@ref)s,
with no pointers. Neighbor finding is key arithmetic plus binary search,
and periodic wraparound lives in that arithmetic rather than in special
boundary code:

```jldoctest overview
julia> k = first(forest.leaves);

julia> neighbor_keys(forest, k, (1, 0))
1-element Vector{MortonKey{2}}:
 MortonKey{2}(root=0, level=1, coords=(1, 0))
```

Enforcing [`balance!`](@ref) guarantees that every ghost region touches
at most one level up or down, which is what bounds the ghost-filling
cases in M2.

Data lives in a [`FieldSet`](@ref): one big array over all leaf blocks,
cell indices fastest, ghosts included. The ghost width `G` belongs to the
field set rather than to the forest, per dimension: it says how far a
stencil reaches into a neighbor's data, which is a property of what is
stored. An evolved state with `G = 2` and the fluxes computed from it
with `G = 0`, over one forest, is the normal case.

```jldoctest overview
julia> state = FieldSet(forest, 2; G = 2);

julia> size(state.work)
(12, 12, 2, 7)
```

## Centerings

A field set also carries a **centering**: per dimension, its values sit
either at cell centers (`:cell`) or at cell boundaries (`:vertex`). The
familiar names are spellings of that tuple — [`cellcentered`](@ref),
[`vertexcentered`](@ref), [`facecentered`](@ref), [`edgecentered`](@ref)
— because every transfer is a product of `D` one-dimensional stencils,
and the stencil for dimension `d` depends on the centering in *that*
dimension alone.

A vertex-like dimension stores one plane more, and its blocks are
**closed** (M22, since 0.3.0): a block owns both of its face
planes, `N + 1` points, so a point on a block face is held by every block
that touches it, and the state vector holds every copy, `∏(N + c_d)`
values per block per variable. One copy, on the block lying lowest along
the dimensions the point is shared in, is the primary, and every ghost fill first gives the
others its value ([`isprimary`](@ref), [`unify!`](@ref)). A flux
therefore needs no ghosts at all, only its own faces:

```jldoctest overview
julia> flux = FieldSet(forest, 2; G = (0, 0), centering = facecentered(2, 1));

julia> size(flux.work)
(9, 8, 2, 7)
```

At an outer face of the domain both walls of a vertex-like dimension are
own points, alike: evolved by default, with the boundary hook filling the
ghosts beyond, or prescribed by the hook,
`CellBoundary(g; wall = :prescribed)`. A closed box is therefore
mirror-symmetric. A sum or a count over such a set says whether it takes
each point once, `primaries = true`, and the norms weight a face plane by
a half. On a mesh of several levels the finest copy of a point is the
primary, and a coarser copy takes its value by the set's restriction, so
a fine block evolves its whole closed box and a refined region is
symmetric. At a reflecting face the ghosts are the mirror image about the
wall plane and an odd variable is zero on it; at an outflow face they
repeat the wall. Across a rotating seam a seam point's copies are one
number through the turn, and a point on the axis is projected onto the
turn's invariant part. Across a glue that copies, the copy on the
lowest-numbered patch is the primary; across a glue the set is
interpolated at (`glue = :interpolate`), every patch evolves its own
copy, and the fill makes them their mean. **Every state an application
stores is unified at all times**: every right-hand side ends with
[`unify!`](@ref)`(du, fs, schedule)`, every other writer of the state
unifies after it writes, and [`isunified`](@ref) checks it ([Keeping
every state unified](unified.md)). After a regrid, rebuild the schedule
and fill before [`gather!`](@ref): `regrid!` leaves stages W, P and 0 to
the next fill, and a kept block's evolved value on a plane it shares
with a created block is the one that survives.

[`interiorview`](@ref) returns the own points — a block's `N+1` faces in
a staggered dimension, which is what a flux kernel launched with
`map_blocks!` writes. A second launch range,
`map_blocks!(...; stored = true)`, covers every stored point, ghosts
included; there the kernel's global index *is* the stored index, while
the default hands out an offset into the own range that the kernel
shifts by `G`.

In a vertex-like dimension the inter-grid operators change with it:
restriction is exact **injection** (the coarse point at position `X`
coincides with fine point `2X`), and prolongation interpolates at integer
or half-integer coarse coordinates, needing `G[d] ≥ p/2 − 1` rather than
`p/2`. The conservative family is refused along a stagger, where a
staggered quantity stores a point value and there is nothing to conserve.

## Element types

The mesh is generic in its floating-point type, and not merely in what it
stores: the geometry is *computed* in that type too, so nothing on the
path from a key to a cell center evaluates in `Float64` unless that is
the type you asked for. This matters because hardware fp64 is not
available everywhere — on many GPUs it is absent or an order of magnitude
slower.

A [`Forest`](@ref) carries the type, and [`FieldSet`](@ref) and
[`GhostSchedule`](@ref) take theirs from it unless told otherwise:

```jldoctest overview
julia> floattype(forest)
Float64

julia> small = Forest{Float32}((2, 2); N = 8);

julia> eltype(FieldSet(small, 1; G = 2).work)
Float32
```

Interpolation weights are built in exact rational arithmetic and rounded
once, at the point where they enter a stencil, so they carry no error
beyond the target type's own — and the conservative family's
"children average back to their parent" is an algebraic identity rather
than a statement about roundoff. `Float64`, `Float32`, and a
double-`Float32` (MultiFloats.jl's `Float32x2`, which has no hardware
support at all) are exercised in the test suite.

A field set may also store values that are not real (M28): complex
numbers, or `isbits` arrays of numbers such as StaticArrays'
`SVector{3,Float64}`. The values are then in that type, and the weights
and positions in the real type that goes with it, which
[`floattype`](@ref) gives:

```jldoctest overview
julia> z = FieldSet{ComplexF64}(forest, 1; G = 2);

julia> fill_by_coordinates!((x, v) -> complex(x[1], x[2]), z);

julia> floattype(ComplexF64), eltype(coordinates(z, 1, (3, 3)))
(Float64, Float64)
```

Ghost filling, [`unify!`](@ref), regridding, [`interpolate`](@ref),
[`total_mass`](@ref), the norms and checkpoints all take such a set. The
exceptions are these:

- Bounded [`Operators`](@ref) compare values, so they are refused unless
  the element type is real. Dual numbers, which are real, may use them.
- A reflecting face or a rotating seam multiplies a whole value by one
  sign, so the components of a value must be scalars. Store a physical
  vector as `D` variables declared by `components`, not as one `SVector`.
- [`volume_weighted_norm`](@ref) takes a complex value by its modulus and
  a vector by its Euclidean length, as one entry.

## Ghost exchange

Ghost filling runs at every RHS evaluation, while neighbor finding is
only needed when the tree changes. So the exchange is split in two: a
[`GhostSchedule`](@ref) is built once and [`fill_ghosts!`](@ref) merely
replays it, with no tree query in the per-evaluation path.

A schedule belongs to a *layout* — one ghost width, one centering, one
element type, one backend — so it is built from a field set:

```jldoctest overview
julia> schedule = GhostSchedule(state, Operators(prolongation=2, restriction=2));

julia> fill_by_coordinates!((x, v) -> v * x[1], state);

julia> fill_ghosts!(state, schedule);
```

A coordinate callback is called once per point *and variable*. Wrapping
it in [`AllVariables`](@ref) selects the once-per-point form instead,
which returns every variable at once — what a state that is only
definable as a whole needs, such as a set of conserved variables built
from a primitive one:

```jldoctest overview
julia> fill_by_coordinates!(AllVariables(x -> (x[1], 2 * x[1])), state);
```

The two forms write bit-for-bit the same numbers, and
[`CellBoundary`](@ref), [`boundary_by_coordinates`](@ref) and
[`adapt_to_initial_data!`](@ref)'s `initial` take the wrapper too. On a forest of patches, [`WithPatch`](@ref)
wrapped around either form hands the callback its point's patch as well
(see [Forests of patches](@ref)).

Under 2:1 balance there are only three cases — a same-level copy, a
restriction from finer neighbors, and a prolongation from a coarser one
— and all three are tensor products of one-dimensional stencils, so a
single KernelAbstractions kernel serves them all.

The schedule is tied to the tree it was built from, and says so:

```jldoctest overview
julia> isstale(schedule)
false

julia> refine!(forest, last(forest.leaves));

julia> isstale(schedule)
true
```

Interpolation order is configurable via [`Operators`](@ref), and is
constrained by the block geometry, per dimension and per centering: order
`p` prolongation needs `G[d] ≥ p/2` in a cell-centered dimension and
`G[d] ≥ p/2 − 1` in a vertex-like one, which [`check_operators`](@ref)
enforces when the schedule is built. It is also constrained by your
discretization — see the warning in [`Operators`](@ref), which is worth
reading before picking an order.

## Reflecting boundaries

A face can be declared **reflecting** on the forest, one `(lo, hi)` pair
per dimension, much as a dimension is declared periodic. The solution
beyond it is its own mirror image — a symmetry plane, or a solid wall —
so every variable says how it behaves under the mirror, through the
field set's `parity`: [`EvenParity`](@ref Parity) values are copied
across the wall and [`OddParity`](@ref Parity) values change sign. The
parity is required on a forest with a reflecting face, since it is
physics. The schedule then fills those ghosts itself, as mirrored copies,
restrictions and prolongations, on every backend, and the boundary hook
only sees the faces that are neither periodic nor reflecting.

```jldoctest reflecting
julia> using TreeAMR

julia> line = Forest((1,); N = 4, reflecting = ((true, false),));

julia> fs = FieldSet(line, 2; G = 1, parity = [EvenParity, OddParity]);

julia> fill_by_coordinates!((x, v) -> x[1], fs);

julia> fill_ghosts!(fs, GhostSchedule(fs, Operators(prolongation=2, restriction=2)));

julia> fs.work[1, :, 1]        # the low ghost, mirroring the first cell at x = 1/8
2-element Vector{Float64}:
  0.125
 -0.125
```

In a vertex-like dimension the upper wall point is shared with nobody,
and a mirror maps it onto itself; the exchange derives it — zero for an
odd variable, the symmetric interpolant of the prolongation order for an
even one. See "Domain and boundaries" and "Ghost filling" in the design
document.

## Outflow boundaries

A face can be declared **outflow** on the forest, one `(lo, hi)` pair per
dimension like `reflecting`: the ghosts beyond it repeat the nearest
owned cell or point (zero-gradient extrapolation). The schedule fills
them itself, as clamped copies, restrictions and prolongations, on every
backend and across ranks; no parity is needed and the boundary hook
never sees the face. A condition beyond a plain copy, such as forbidding
inflow, is the application's, applied to the ghosts after the fill.

```jldoctest outflow
julia> using TreeAMR

julia> line = Forest((1,); N = 4, outflow = ((true, true),));

julia> fs = FieldSet(line, 1; G = 2);

julia> fill_by_coordinates!((x, v) -> x[1], fs);

julia> fill_ghosts!(fs, GhostSchedule(fs, Operators(prolongation=2, restriction=2)));

julia> fs.work[:, 1, 1]        # two ghosts at each end, repeating the end cells
8-element Vector{Float64}:
 0.125
 0.125
 0.125
 0.375
 0.625
 0.875
 0.875
 0.875
```

## Rotating symmetry

A pair of dimensions `(d1, d2)` can be declared **rotating** on the
forest: only the quadrant `x_{d1}, x_{d2} ≥ 0` is stored, and the other
three are its images under quarter turns about the axis where the two
low faces meet, as for a spinning star or black hole, which no mirror
maps onto itself. The low face of `d1` is glued to the low face of `d2`,
so the ghosts there are the turned image of data elsewhere in the tree.
Together with a reflecting low face in `z` that gives an octant. The
two sides of the seam are kept at one level ([`balance!`](@ref) refines
across it), so no coarse-fine face crosses it.

A quarter turn `R` takes `e_{d1}` to `e_{d2}` and `e_{d2}` to `−e_{d1}`,
and it mixes the components of a vector: `v_x` at the turned point is
`−v_y` at the original one. Each field set says how its variables turn
with `rotation`, a signed permutation: variable `v` beyond the seam is
`sign(rotation[v])` times variable `abs(rotation[v])` at the preimage.
It is required on a rotating forest, as `parity` is on a reflecting one:

```jldoctest rotating
julia> using TreeAMR

julia> quadrant = Forest((2, 2); N = 4, rotating = (1, 2));

julia> fs = FieldSet(quadrant, 3; G = 1, rotation = (1, -3, 2));   # (ρ, v_x, v_y)

julia> fill_by_coordinates!((x, v) -> v == 1 ? x[1]^2 + x[2]^2 : x[v - 1], fs);

julia> ops = Operators(prolongation = 2, restriction = 2);

julia> fill_ghosts!(fs, GhostSchedule(fs, ops));

julia> coordinates(fs, 1, (1, 2))     # a ghost beyond the low face of x
(-0.125, 0.125)

julia> fs.work[1, 2, :, 1]            # ρ = |x|² and v = x, turned from (0.125, 0.125)
3-element Vector{Float64}:
  0.03125
 -0.125
  0.125
```

A set whose layout is not symmetric under exchanging `d1` and `d2` — a
face-centered `B_x` beside `B_y`, as in constrained transport — turns
into its partner, so the two are filled together as a
[`RotationPair`](@ref), each `rotation` naming the partner's variables.
On closed blocks (M22) `B_x`'s copies of the seam plane are `B_y`'s
turned, so the pair is unified ([`unify!`](@ref)) and regridded together
too, a flux with no ghosts included.

```julia
a = FieldSet(quadrant, 1; G = (1, 2), centering = facecentered(2, 1),
             rotation = (-1,))                                          # B_x
b = FieldSet(quadrant, 1; G = (2, 1), centering = facecentered(2, 2),
             rotation = (1,))                                           # B_y
fill_by_coordinates!((x, v) -> -x[2], a); fill_by_coordinates!((x, v) -> x[1], b)
fill_ghosts!(RotationPair(a, b), (GhostSchedule(a, ops), GhostSchedule(b, ops)))
coordinates(a, 1, (2, 1)), a.work[2, 1, 1, 1]   # B = (−y, x) beyond the low face of y:
                                                # ((0.0, -0.375), 0.375)
```

Regridding ([`regrid!`](@ref) and [`adapt_to_initial_data!`](@ref) take
`pair => (schedule_a, schedule_b)`), point interpolation (which folds a
point beyond the seam back and turns its value and gradient),
checkpoints and MPI all know the seam. See "Rotating" under "Domain and
boundaries" and "Rotating seams" under "Ghost filling" in the design
document.

### Half turns

A forest declared `halfturn = (d1, d2)` instead stores the half of the
plane above the low face of `d1`, and the other half is its image under
a rotation by 180° about the line where that face meets the centre plane
of `d2`, as Cactus's RotatingSymmetry180 does, for a binary or for a
spinning black hole off the octant's axes. The low face of `d1` is
glued to itself, reversed along `d2`; `roots[d2]` must be even, so that
the axis lies on a root boundary. A half turn negates both axes of its
plane and exchanges none, so every field set turns into itself, and
each says how its variables turn with `halfturn`, a signed map like
`rotation`, usually signs alone:

```jldoctest rotating
julia> half = Forest((1, 2); N = 4, halfturn = (1, 2), extents = ((0, 1), (-1, 1)));

julia> hs = FieldSet(half, 3; G = 1, halfturn = (1, -2, -3));      # (ρ, v_x, v_y)

julia> fill_by_coordinates!((x, v) -> v == 1 ? x[1] * x[2] : x[v - 1], hs);

julia> fill_ghosts!(hs, GhostSchedule(hs, ops));

julia> coordinates(hs, 1, (1, 2))     # a ghost beyond the low face of x
(-0.125, -0.875)

julia> hs.work[1, 2, :, 1]            # ρ = xy and v = x, turned from (0.125, 0.875)
3-element Vector{Float64}:
  0.109375
 -0.125
 -0.875
```

See "Half turn" under "Domain and boundaries" and *Half turns* under
"Rotating seams" in the design document.

## Variables as tensor components

A `parity`, a `rotation` and a `halfturn` say, variable by variable,
what a mirror and a turn do. For a component of a Cartesian tensor that
is geometry, so a field set may instead name each variable as a
component of a [`TensorField`](@ref), and TreeAMR derives all three,
on a brick and on a forest of patches alike (M24). The keywords are
derived exactly as one would write them, and given beside the
components they must agree; a set declared either way fills bit for bit
alike, so adopting `components` is optional and changes nothing else:

```jldoctest rotating
julia> ρ, v = TensorField(:ρ, 0), TensorField(:v, 1);

julia> ts = FieldSet(quadrant, 3; G = 1, components = [ρ[], v[1], v[2]]);

julia> ts.rotation        # as written by hand above: v_x′ = −v_y, v_y′ = v_x
3-element Vector{Int64}:
  1
 -3
  2
```

Indices run over `0 … 3`, `0` being time: TreeGeneralizedHarmonic's
`h_ab` is `TensorField(:h, 2; symmetric = (1, 2))`, its components
`h[0, 0]`, `h[0, 1]`, …, `h[3, 3]`. A symmetric group's indices may come
in any order; an antisymmetric group's must increase. An axial vector is
declared as the antisymmetric tensor it is dual to, `B_{jk} = ε_{jki}
B^i`, so that a variable holding `B^x` is `B[2, 3]` and one holding
`B^y` is minus `B[1, 3]`: the stored numbers do not change. A set must
hold every component a turn of its forest carries its variables onto,
and is refused, naming the component, where it does not; the two sets of
a [`RotationPair`](@ref) hold each other's images, variable for
variable. See "Variables and their symmetries" in the design document.

## Forests of patches

A forest may also be several bricks of roots, **patches**, glued at
their faces (M17), for a domain that no one brick covers: an annulus, a
cubed sphere. Each patch has its own `roots` and its own `extents` in
chart coordinates, and `glue` lists, for each glued face `(patch, dim,
side)`, the face across it and the signed axis permutation `map` that carries
this patch's axes onto that patch's, both directions of every gluing.
The coordinates are chart coordinates, patch by patch: the map from a patch's box
to space is the application's, and the boxes may coincide, so a
callback is told the patch of its point by wrapping it in
[`WithPatch`](@ref). Four patches with one box, glued around a ring by
the identity, make an annulus when patch `p` covers the angles
`(p − 1 + x₁) π/2`:

```jldoctest patches
julia> using TreeAMR

julia> next(p) = mod1(p + 1, 4);

julia> ring = Forest([(roots = (2, 1), extents = ((0, 1), (1, 1.5))) for p in 1:4]; N = 4,
                     glue = [g for p in 1:4 for g in
                             ((from = (p, 1, 2), to = (next(p), 1, 1), map = (1, 2)),
                              (from = (next(p), 1, 1), to = (p, 1, 2), map = (1, 2)))]);

julia> block_patches(ring) == [1, 1, 2, 2, 3, 3, 4, 4]
true

julia> xphys(x, p) = (φ = (p - 1 + x[1]) * π / 2; (x[2] * cos(φ), x[2] * sin(φ)));

julia> fs = FieldSet(ring, 1; G = 1);

julia> f = WithPatch((x, p, v) -> xphys(x, p)[1]);      # the physical x

julia> fill_by_coordinates!(f, fs);

julia> fill_ghosts!(fs, GhostSchedule(fs, Operators(prolongation = 2, restriction = 2));
                    boundary = boundary_by_coordinates(f));

julia> coordinates(fs, 2, (6, 3))     # a ghost of patch 1 beyond its glued high face
(1.0625, 1.1875)

julia> fs.work[6, 3, 1, 2] == xphys((1.0625, 1.1875), 1)[1]    # patch 2's point there
true
```

The meshes are uniform across a glued face: [`balance!`](@ref) keeps
the leaves on either side of one at the same level. A ghost region
beyond two glued faces at once, at a patch corner where three or more
patches meet, is refused by the schedule for a cell- or vertex-centered
set that copies across a glue, unless both orders of crossing the two
faces agree, as at a turn's axis. A set interpolated across a glue
(`glue = :interpolate`) has a source there like any other ghost, and
element sets are filled on faces only and never reach one, so a cubed
sphere runs both. A chart position names a point in each patch, so
point location on a forest of patches takes a [`PatchPoint`](@ref), or a
physical point through the application's atlas (see [Interpolating to
points](@ref)). See "A multi-patch forest" under "Domain and boundaries"
and "Glued faces" under "Ghost filling" in the design document.

A forest of patches has the symmetries a brick has (M21), so that a
ball of patches is computed in a half, a quarter or an eighth of it. A
**mirror plane** is a face of each patch it cuts: a patch gives its own
faces kinds, `mirror = ((k_lo, k_hi), …)`, the mirror label of each
reflecting face — the axis its plane is normal to — and 0 elsewhere,
and `outflow = ((lo, hi), …)`. A field set's `parity` is then declared
per label, so a plane that is a different chart face on each patch
reflects each variable as the plane's own axis says. A **turn** about an
axis is a glue entry with `turn = r`, the quarter turns that carry a
point beyond the face to its image, and the forest names the turn's
plane by mirror labels, `rotating = (k1, k2)` for a quarter turn or
`halfturn = (k1, k2)` for a half turn. Every set copies across a turned
entry, mixing vector components by its `rotation` or `halfturn` map as
at a brick's seam. Across the kinked glues of a cubed sphere, a set
with `glue = :interpolate` folds a ghost that lands past a symmetry
plane back into the reduced domain, and [`interpolate!`](@ref) folds a
point the same way. The reduced balls themselves are TreeMultiPatch's.
See "Symmetries on patches" in the design document.

A set interpolated across a glue never interpolates across levels, so
[`regrid!`](@ref) keeps the blocks on a kinked glued face, and those the
glue stencils read, at their level, and refuses a refinement that 2:1
balance would carry into them. A turned face and a mirror plane keep
nothing: a refinement may cross a reduced ball's seam and mirror plane.
[`kept_blocks`](@ref)`(forest, pairs)`, with the pairs `regrid!` takes,
says which of your blocks these are, one `Bool` per local block, for a
refinement that must stay clear of them. Ask it rather than working the
rule out from the faces. See "Finite differences across a glue" in the
design document.

### Chart components and groups

On a forest of patches a number that belongs to a mesh element — the
circulation of a one-form along an edge, a flux through a face — is a
component in the patch's chart basis (M25): a [`TensorField`](@ref)
declared with `basis = :chart`, or `basis = (:cartesian, :chart)` for
the flux of a Cartesian vector through a chart face, one basis per
index. A glue's axis map permutes and reverses the chart indices, a
patch's mirror reverses the chart dimension its face is normal to, and
a turn turns the Cartesian ones. A set with a chart index is declared
by its `components` alone, since a mirror's action on it differs from
patch to patch and no `parity` can say it.

An edge or a face set holds the components along one axis, and a glue
that exchanges two axes carries them onto another set's. Such sets are
filled together, as a [`SetGroup`](@ref), with one schedule per member:

```julia
A = TensorField(:A, 1; basis = :chart)              # A_a, by chart axis
ax = FieldSet(forest, 1; G = 1, centering = edgecentered(2, 1),
              components = [A[1]], glue = :interpolate)
ay = FieldSet(forest, 1; G = 1, centering = edgecentered(2, 2),
              components = [A[2]], glue = :interpolate)
group = SetGroup(ax, ay)
schedules = GhostSchedule(group, ops)
fill_ghosts!(group, schedules)
unify!(u, (U, group), (UnifySchedule(U), UnifySchedule(group)))
regrid!(forest, group => schedules; flags)
```

Members with boundary conditions of their own bring them, one hook per
member, in the group's element of `regrid!`, as `fill_ghosts!` takes
them: `regrid!(forest, group => (schedules, (hook_x, hook_y)); flags)`.

A group is refused, saying why, where a map carries a component onto
one no member holds or a member's layout onto another's that does not
match. Across a kinked glue an element on the glued face is averaged
over its copies, whichever member holds each; a chart component's
ghosts beyond the kink are not written, so the application writes them,
or the set has none. Inside a tuple of sets a group stands for its
members, in order, for the state functions, and a
[`RotationPair`](@ref) is the group of two a brick's quarter turn makes.
See "Chart components and groups" in the design document.

## Conservation at coarse-fine faces

With one global timestep, a conservative scheme needs only that the flux
a coarse cell sees on a coarse-fine face equals the area-weighted sum of
the fine-face fluxes there. That is a purely spatial condition, settled
within a single right-hand side, so there are no flux registers and no
time-accumulated corrections — they exist only to bridge subcycled steps.

A conservative RHS is therefore three steps: compute the fluxes over each
face set's closed range, restrict them at coarse-fine faces, then apply
the divergence.

```julia
map_blocks!(flux_kernel!, flux, ...)                  # N+1 faces per dimension
unify!(flux, s)                                       # the fixup
map_blocks!(divergence_kernel!, state, ...)
```

On closed blocks (M22) the fixup is stage 0 of a fill
on the flux set: every block owns both of its face planes, so a face
value at a coarse-fine face has a coarse copy and fine ones, and the
coarse copy takes the restriction of the fine — injection along the
normal, the exact two-cell average across it — while the two copies at a
same-level face become one number, so conservation there is exact. The
[`UnifySchedule`](@ref) `s = UnifySchedule(flux)` is built once per tree
like a [`GhostSchedule`](@ref), and takes no [`Operators`](@ref): the
restriction is fixed by the geometry, not chosen. It is built over the
*flux* field set — the one whose centering is vertex-like in the face
dimension — and refuses a cell-centered one, which has no values lying on
a block's face at all. It reads and writes own values only, so a computed
flux may carry `G = 0`. It replaces `InterfaceSchedule` and
`restrict_interfaces!`.

## Time integration

The whole hierarchy advances with one global `dt`, and the state is a
single flat vector holding leaf **interiors only**, so a standard
integrator drives it unmodified. Ghosts live in the working array, which
is scratch, refreshed at every evaluation.

The application writes its own `f!`, calling the three steps explicitly
rather than through a `semidiscretize`-style wrapper:

```julia
function rhs!(du, u, p, t)
    scatter!(p.fs, u)                    # flat vector -> working array
    fill_ghosts!(p.fs, p.schedule)       # copies, restrictions, prolongations
    map_blocks!(my_kernel!, p.fs, statearray(du, p.fs), p.fs.work, ...)
    unify!(du, p.fs, p.schedule)         # every copy of a shared point one value
end

dt = cfl * minimum_spacing(forest)       # global step, set by the finest level
solve(ODEProblem(rhs!, u, tspan, p), RK4(); dt = dt, adaptive = false)
```

The last line keeps the state unified, every copy of a shared point
holding its primary's value, so that whatever reads `u` — a norm, an
output, a checkpoint, a limiter — reads the values the fill would give
it; the initial data are unified after their `gather!` ([Keeping every
state unified](unified.md)). Because the integrator owns the stages,
ghosts are refilled at *every* evaluation; the classic wide-ghost optimization is unavailable by
construction, which `CODE.md` accepts.

Errors and tolerances on an adaptive mesh want
[`volume_weighted_norm`](@ref): refined regions contribute more entries
per unit volume, so an unweighted norm silently emphasizes them.

## Regridding

The application flags blocks; [`regrid!`](@ref) completes the marks to
preserve 2:1 balance, rebuilds the key list, and moves the data —
surviving blocks copied, refined blocks prolongated from their parent,
coarsened blocks restricted from their children.

```julia
flags = flag_blocks((b, key) -> needs_refining(fs, b) ? Refine : Keep, forest)
if regrid!(forest, fs => schedule; flags = flags)
    schedule = GhostSchedule(fs, operators)       # the old one is now stale
    fill_ghosts!(fs, schedule)                    # unified, then gathered
    u = statevector(fs); gather!(u, fs)           # and u changed length
    # ... then reinit! the integrator
end
```

Regridding changes both the size and the meaning of the state vector, so
in practice it means stop → rebuild → `reinit!` for anything beyond a
one-step method. Block indices are not stable across a regrid: slots are
compacted, and [`blockkey`](@ref)`(fs, b)` is the only way to say which
block is which.

Building initial data iterates the same machinery, *re-evaluating* the
data on each new mesh rather than interpolating it — otherwise a newly
refined block would only ever carry the coarse mesh's resolution:

```julia
schedule, passes, converged = adapt_to_initial_data!(fs, operators;
                                                     initial = f, flag = flag)
```

Whether the transfer conserves [`total_mass`](@ref) depends on which
operator family the field set uses. With [`Conservative`](@ref OperatorFamily)
operators it is exact for arbitrary data; with [`PointValue`](@ref OperatorFamily) ones
only for fields the operators reproduce exactly, since prolongation is
not locally conservative. Coarsening alone conserves either way.

```julia
ops = Operators(prolongation = 3, restriction = 2, family = Conservative)
```

Where the data have jumps — a shock, a stellar surface — the order-3
reconstruction overshoots by an eighth of the jump, which can make a
positive quantity negative in a fresh child or a fine ghost. A bounded
prolongation keeps every prolongated value between the extremes of its
parent and the parent's face neighbours, still conservative and still
exact for linear data:

```julia
ops = Operators(prolongation = 3, restriction = 2, family = Conservative,
                bounded = true)
```

Point values can be bounded too, at any order: every interpolated value —
a prolongated ghost or child, a restricted coarse value where restriction
interpolates, the derived wall point of a reflecting vertex-like face — is
clamped into the range of the source points that enclose it. Linear data
are still reproduced, and where no clamp acts the value is the unbounded
interpolant's, bit for bit. It is meant for primitive variables, which an
application may prolongate in the ghost fill:

```julia
ops = Operators(prolongation = 4, restriction = 4, bounded = true)
```

The bound is all the mesh promises: whether a state is physically
admissible — a positive pressure, say — is a condition on all of a cell's
variables together, and the application checks it after the fill or the
regrid.

A face- or edge-centered set holds averages along its cell-like
dimensions and point values along its vertex-like ones — a flux through
a face, a vector potential along an edge. The conservative family serves
it with point values of a width of their own along the vertex-like
dimensions, so that a coarse edge's line integral stays the sum of its
fine edges', and the flux of `B = curl A` through a coarse face the sum
of its fine faces':

```julia
ops = Operators(prolongation = 3, restriction = 2, family = Conservative,
                vertex_prolongation = 4)
```

## Interpolating to points

[`interpolate`](@ref) answers "what is the field *here*" for a batch of
points the mesh did not choose, by tensor-product interpolation in a
basis — today [`Lagrange`](@ref)`(n)`, through `n` stored points per
dimension, exact on polynomials of degree `n − 1`. Each query reads one
block, the one [`locate_point`](@ref) finds, ghosts included, so the
ghosts must be current:

```jldoctest interpolate
julia> using TreeAMR

julia> forest = Forest((2, 2); N = 8, extents = ((0, 1), (0, 1)));

julia> fs = FieldSet(forest, 1; G = 2, centering = vertexcentered(2));

julia> f(x, v) = 1 + 2x[1] - x[1] * x[2]^2;

julia> fill_by_coordinates!(f, fs);

julia> schedule = GhostSchedule(fs, Operators(prolongation = 4, restriction = 4));

julia> fill_ghosts!(fs, schedule; boundary = boundary_by_coordinates(f));

julia> r = interpolate(fs, [(0.3, 0.7), (1.0, 1.0)], Lagrange(4);
                       derivs = ((0, 0), (1, 0), (0, 1), (1, 1), (0, 2)));

julia> round.(r.values[1, :, 1]; digits = 10)    # f, ∂ₓf, ∂ᵧf, ∂ₓ∂ᵧf, ∂ᵧ²f at (0.3, 0.7)
5-element Vector{Float64}:
  1.453
  1.51
 -0.42
 -1.4
 -0.6
```

`derivs` names the derivatives as multi-indices; values, first and
second derivatives are implemented. A point is wrapped along a periodic
dimension and mirrored across a reflecting face, with the variable's
parity; one outside the domain after that is refused. An `exclude`
region — an [`Ellipsoid`](@ref) — flags every query whose stencil reaches
into it, which is how a caller keeps data that is not a solution (a black
hole's interior) out of its answers without the mesh knowing why:

```jldoctest interpolate
julia> interpolate(fs, [(0.3, 0.7), (0.6, 0.6)], Lagrange(4);
                   exclude = Ellipsoid((0.7, 0.7), (0.1, 0.1))).excluded
2-element Vector{Bool}:
 0
 1
```

### Element sets, patches and atlases

An element set (M16) takes [`ElementPolynomial`](@ref)`()`, the
degree-`P` polynomial of the element containing the point, which reads
the element's own nodes and no ghosts — so it needs no ghost fill, and
reads a state vector as well. [`locate`](@ref) finds a batch of points
once, for any number of field sets; with `outside = :mark` a point
outside the domain is kept, marked, and filled with `NaN`, which a
heatmap draws transparent:

```jldoctest interpolate
julia> es = FieldSet(forest, 1; G = 1, centering = elementcentered(2), P = 3);

julia> fill_by_coordinates!(f, es);

julia> pts = locate(forest, [(0.3, 0.7), (2.0, 0.5)]; outside = :mark);

julia> r = interpolate(es, pts, ElementPolynomial(); derivs = ((0, 0), (1, 0)));

julia> round.(r.values[1, :, 1]; digits = 10)    # f, ∂ₓf at (0.3, 0.7)
2-element Vector{Float64}:
 1.453
 1.51

julia> r.inside
2-element Vector{Bool}:
 1
 0
```

On a forest of patches a position names a point in every patch whose box
holds it, so a point is a [`PatchPoint`](@ref)`(ξ, p)`, a chart
position in patch `p`. `Lagrange` reads ghosts, so it takes a set built
with `glue = :interpolate`, whose ghosts across a glue are interpolated
onto each patch's grid, and refuses one that copies them across a glue
whose maps kink, since those ghosts hold another chart's points; an
element set's [`ElementPolynomial`](@ref) reads none. An application that owns the
maps from its patches to physical space passes them as an `atlas`, any
value with the methods [`TreeAMR.chart_locate`](@ref) and
[`TreeAMR.chart_map`](@ref), and for derivatives
[`TreeAMR.chart_jacobian`](@ref) and [`TreeAMR.chart_hessian`](@ref):
then the points are physical, the atlas choosing each one's patch, and
the derivatives physical, through the chain rule. A viewer samples a
[`UniformGrid`](@ref) or an [`AffineGrid`](@ref), computed from the
index, or [`element_lattice`](@ref), points inside every element located
without a search.

## Threading

Start Julia with threads and everything in the package uses them:

```bash
julia -t auto --project=. my_run.jl
```

There is no switch to throw and nothing to configure. Per-cell work is
KernelAbstractions kernels, whose CPU backend spreads a launch over the
available threads, and the host-side passes over blocks — neighbor
finding when a [`GhostSchedule`](@ref) is built, the mark arithmetic in
[`regrid!`](@ref), the boundary hook, the reductions — are parallel
loops over blocks.

Results are **bit-identical** whatever the thread count, for everything
that is not a floating-point sum: every parallel loop writes to its own
slot, so the state, the mesh, the schedule and every max or integer
reduction on 64 threads reproduce a run on one exactly. A floating-point
sum — a norm, a total mass — is promised to roundoff only, so that a
device may reduce hierarchically (it does: 256 lanes per block, then one
fold per block, in two launches with no barrier) and so that ranks may
each fold their own blocks; the CPU fold is per block and so still
exact at any thread count. That is
worth relying on when debugging: a difference between two runs beyond
the last bits of a sum is never the thread count.

One exception: on Linux the last bit of a `cos`, `exp` or the like
in a kernel depends on how the compiler vectorized it. TreeAMR launches
your boundary hooks, initial data and `map_blocks!` kernels so that this
does not change with the thread count or from call to call, but the same
function called in two different kernels may differ in its last bit, and
so may the map of an atlas evaluated for different lists of
points. A kernel you launch yourself with `kernel(CPU())(…)` has
KernelAbstractions' own workgroups, which follow the thread count; launch
it with [`map_blocks!`](@ref).

Two consequences for application code:

- callbacks run concurrently. The `f(x, v)` of
  [`fill_by_coordinates!`](@ref), the `f(b, key)` of
  [`flag_blocks`](@ref), and the `boundary` hook of
  [`fill_ghosts!`](@ref) are each called from several threads at once,
  so they must be pure functions of their arguments (the boundary hook
  may write the region it was handed, and nothing else);
- a block is the unit of parallelism, so a mesh wants appreciably more
  blocks than threads — a few dozen blocks per thread is comfortable,
  a handful is not.

On the CPU every per-block pass — scatter, ghost fill, your
[`map_blocks!`](@ref) kernels, the reductions, the zeroing that first
touches fresh storage — runs each block on the same thread, the one
that owns it. On a many-core machine that is worth up to 2.4× on a
right-hand side, because data that stays on one core streams far faster
than data that changes core from one pass to the next. To get all of
it, **pin the threads**, so that a thread is also a core:

```bash
JULIA_EXCLUSIVE=1 julia -t 64 --project=. my_run.jl
```

(or ThreadPinning.jl). Pinned, the default first-touch placement puts
each block's pages on the NUMA domain of the core that computes on it,
and nothing more is needed. If you cannot pin, interleave the pages
instead, which is the better of the two for threads the operating
system is free to move:

```bash
numactl --interleave=all julia -t 64 --project=. my_run.jl
```

Measured numbers are in
[CODE.md](https://github.com/eschnett/TreeAMR.jl/blob/main/CODE.md#parallelism);
`bench/affinity_mesh.jl` and `bench/scan.sh` reproduce them.

## Devices

The storage decides where the work runs. Pass a KernelAbstractions
backend when you allocate, and every kernel in the package follows:

```julia
using CUDA                                # or Metal, or any KA backend

forest   = Forest((4, 4); N = 32, periodic = (true, true),
                  extents = ((0f0, 1f0), (0f0, 1f0)))
fs       = FieldSet{Float32}(forest, 2; G = 2, backend = CUDABackend())
schedule = GhostSchedule(fs, ops)
```

There is nothing else to choose. [`statevector`](@ref) allocates where
the field set lives, [`regrid!`](@ref) reallocates there, and each
kernel takes its backend from the storage it is handed — so an RHS
written for the CPU is already the device RHS.

The schedule takes the backend too, and must be built for the same one:
its stencil weights and index vectors are read *inside* the transfer
kernel, so they have to live where that kernel runs. They are still
built on the host in exact rational arithmetic and uploaded once, when
the schedule is built, which is the same argument that put the exchange
in a cached schedule in the first place. A mismatch is reported rather
than left to fail in memory.

**Precision.** The mesh is generic in its floating-point type and
computes the geometry and the interpolation weights in it from the first
operation, so `Float32` needs no fp64 anywhere. A field set holding
`Float64`, a `ComplexF64` one included, is refused at construction on a
backend without hardware fp64, with the reason.

Two callbacks change shape on a device, because both used to be host
loops over block data:

- **Boundary conditions.** [`CellBoundary`](@ref) expresses the hook per
  cell — `g(x, v, δ)`, or `g(x, δ)` returning every variable at once
  under [`AllVariables`](@ref) — and the package launches it as a
  kernel. [`boundary_by_coordinates`](@ref) is one of these, so it runs
  anywhere. A condition relative to the block's own data,
  [`Relative`](@ref)`(f)` — a ghost set to `f(x)` plus the evolution's
  offset from `f` at the nearest evolved point, Dirichlet data "in the
  field" — is a kernel too. The older whole-region form, `boundary(fs,
  b, key, δ, region)`, is still accepted and is still what any other
  condition that reads the block's interior needs — but it indexes the
  working array cell by cell, so it is CPU-only, and says so if handed a
  device field set.
- **Refinement criteria.** [`flag_blocks`](@ref) calls `f(b, key)` on
  the host, which cannot read device data. [`firing_boxes`](@ref) is the
  device form: it evaluates a per-cell predicate over every block in one
  kernel and returns each block's firing-cell count and bounding box.
  The *verdict* — which flag, against which maximum level — stays with
  the application, because that is physics the mesh cannot know:

```julia
fires(work, idx, b, x) = abs(work[idx..., 1, b]) > threshold

flags = map(enumerate(firing_boxes(fires, fs))) do (b, (n, box))
    n == 0 && return Coarsen
    level(blockkey(fs, b)) < lmax ? (Refine, box) : (Keep, box)
end
regrid!(forest, fs => schedule; flags = flags, buffer = 4)
```

The box is exactly what [`regrid!`](@ref)'s buffering dilates, so the
device path feeds the same machinery the host one does.
[`adapt_to_initial_data!`](@ref) takes such a criterion through its
`flags` keyword.

`bench/gpu.jl` times the per-evaluation phases on a chosen backend, in
the format `bench/threads.jl` prints, so a device run and a host run can
be read side by side.

## Running distributed

One forest can run over many processes through MPI. Load MPI.jl beside
TreeAMR, which loads the package's MPI extension, initialize it, and
hand the forest your communicator:

```julia
using MPI, TreeAMR
MPI.Init()

forest = Forest((8, 8, 8); N = 16, periodic = (true, true, true),
                comm = MPI.COMM_WORLD)
fs     = FieldSet(forest, 2; G = 2)
```

Everything else is the code you would write for one process. MPI is a
weak dependency: an application that never runs distributed
never loads it.

**What is distributed.** Every rank holds the whole forest —
`forest.leaves`, [`nleaves`](@ref), [`maxlevel`](@ref),
[`minimum_spacing`](@ref), [`find_leaf`](@ref), [`locate_point`](@ref)
are the same on every rank and answer for the whole mesh. A leaf is
about 20 bytes, so this costs little until the mesh has millions of
blocks, and it keeps every tree query a local call. Only the field data
are distributed: rank `r` stores the blocks of one contiguous run of
the curve, [`blockrange`](@ref)`(forest)`, of equal length on every
rank up to one block. Ranks with no blocks at all are allowed.

**Block indices are local.** A [`FieldSet`](@ref) stores this rank's
blocks, and every block index `b` — of [`map_blocks!`](@ref)'s kernels,
[`flag_blocks`](@ref)'s callback, [`block_mapreduce`](@ref) and
[`firing_boxes`](@ref)'s results, [`block_spacings`](@ref), the state
vector — counts this rank's blocks from 1. Serially a local index *is*
the leaf index, which is why serial code that mixes the two still works
and will silently go wrong over MPI. Two rules cover it:

- the key of block `b` is [`blockkey`](@ref)`(fs, b)`, never
  `forest.leaves[b]`;
- a per-block array has [`nblocks`](@ref)`(fs)` entries, never
  `nleaves(forest)`.

```jldoctest blocks
julia> using TreeAMR

julia> forest = Forest((4, 4); N = 8);

julia> blockrange(forest) == 1:nleaves(forest)   # serially, every leaf
true

julia> fs = FieldSet(forest, 1; G = 1);

julia> blockkey(fs, 3) == forest.leaves[first(blockrange(forest)) + 3 - 1]
true
```

**What is collective.** Anything that communicates must be called on
every rank, with the same arguments, in the same order, from one task
at a time:

- every forest mutation — the constructors, [`refine!`](@ref),
  [`coarsen!`](@ref), [`balance!`](@ref) — since each rank applies it
  to its own copy;
- the schedule builds, [`GhostSchedule`](@ref) and
  [`UnifySchedule`](@ref), and their use, [`fill_ghosts!`](@ref)
  and [`unify!`](@ref);
- the reductions, [`mesh_mapreduce`](@ref),
  [`volume_weighted_norm`](@ref) and [`total_mass`](@ref);
- [`regrid!`](@ref) and [`adapt_to_initial_data!`](@ref);
- [`interpolate`](@ref) and [`interpolate!`](@ref);
- [`save_checkpoint`](@ref), [`write_plain`](@ref) in its do-block, and
  [`load_checkpoint`](@ref)`(path; comm)`.

What touches only this rank's blocks is local: [`fill_by_coordinates!`](@ref),
[`statevector`](@ref), [`scatter!`](@ref) and [`gather!`](@ref),
[`map_blocks!`](@ref), [`block_mapreduce`](@ref), [`firing_boxes`](@ref)
and [`flag_blocks`](@ref).

The schedule builds and `regrid!` check that the forest is still the
same on every rank, and refuse on every rank together if it is not — a
`refine!` made on one rank only, say. An argument that one rank refuses
is refused on all of them, with the reason. What the package cannot
agree on for you is an exception thrown by your own code on one rank,
which leaves the others waiting in their next collective; wrap the run
so that such a rank takes the job down:

```julia
try
    main()
catch err
    showerror(stderr, err, catch_backtrace())
    MPI.Abort(MPI.COMM_WORLD, 1)
end
```

**Reductions are global.** [`mesh_mapreduce`](@ref) and the norms built
on it gather one partial per rank and fold them in rank order, so every
rank gets the same value — which a time step or a stopping test needs.
Max, min and integer reductions are bit-identical to a serial run at any
rank count; a floating-point sum agrees to roundoff, and at one rank
exactly. [`block_mapreduce`](@ref) stays per block, and so per rank:
a value you combine from it yourself — a CFL speed, the scale of a
refinement criterion — is this rank's value, not the mesh's. Reduce it
with [`mesh_mapreduce`](@ref) instead:

```julia
λ  = mesh_mapreduce(abs, max, zero(T), fs; vars = 2)    # the same on every rank
dt = cfl * minimum_spacing(forest) / λ
```

The same goes for any decision that gates a collective call. A
checkpoint taken when a rank's own wall clock says so, or a step
rejected by a norm of the local state vector, sends some ranks into
the call and the others past it. Agree on such a value first with
[`TreeAMR.allgather`](@ref)`(`[`communicator`](@ref)`(forest), x)`,
which returns every rank's `x` in rank order, the same vector on every
rank; [`TreeAMR.allgatherv`](@ref) concatenates a vector from each rank.
Both are collective, and serially they return your own value:

```julia
comm = communicator(forest)
checkpoint = any(TreeAMR.allgather(comm, time() - last_checkpoint > interval))
```

**Regridding.** Flag your own blocks as before: `regrid!` takes one flag
per local block, gathers them, and every rank completes the marks and
arrives at the same new forest. The data move with the regrid, between
ranks where the partition shifts, so a refinement near the start of the
curve rebalances the whole run. [`buffered_flags`](@ref) and
[`complete_marks`](@ref) take the *global* flag vector, one per leaf;
over MPI let `regrid!` buffer the flags (its `buffer` keyword) rather
than calling them yourself.

**Interpolation.** [`interpolate`](@ref) routes each
rank's points to the ranks that own them and the values back: every
rank passes the same field set and arguments and its own points, any
number of them or none, and gets the values of its own points in its
own order. How checkpoints are distributed is under [Over MPI](@ref).


**Devices.** Field sets on a device work the same way. Their message
buffers live on the device and are staged through page-locked host
mirrors, which any MPI can send. An MPI that reads device memory — a
CUDA-aware one, for CUDA — can be handed the device buffers directly:

```julia
forest = Forest((8, 8, 8); N = 16,
                comm = communicator(MPI.COMM_WORLD; deviceaware = MPI.has_cuda()))
```

**Launching.** Start one process per rank with the `mpiexec` of the MPI
library that MPI.jl uses. MPI.jl's wrapper `mpiexecjl` (installed with
`MPI.install_mpiexecjl()`) finds the right one for a project:

```bash
mpiexecjl --project=. -n 4 julia -t 8 my_run.jl
```

On a cluster, use the cluster's own MPI, through MPIPreferences and
the wrapper [A cluster's own MPI](@ref) describes — between nodes it is
not optional, since MPI.jl's default binary may not use the fast
interconnect — and launch with the batch system's launcher (`srun`), or
with that MPI's own `mpiexec` inside the allocation where it is not
built for `srun`. Ranks and threads combine. Within one node, one
process with a thread per core, pinned as under [Threading](@ref),
measured faster than a rank per NUMA domain, since ranks pay for
packing their halos; so use a rank per node and threads within it.
Every rank should be able to compile on its own core; while a rank waits
for a message, MPI usually spins rather than sleeps, so oversubscribing
the cores slows every rank down.

### A cluster's own MPI

MPI.jl's default binary, MPICH_jll, runs anywhere, but on a cluster it
may not use the fast interconnect: on Symmetry, Nibi, Trillium and Fir
its latency between nodes is six to sixteen times the system MPI's, and
its bandwidth a fifth to a fifteenth of it. The cluster's own MPI is the
one to use, and
[mpi_abi_wrapper](https://github.com/eschnett/mpi_abi_wrapper) is the
way to use it: it wraps an installed MPI so that it provides the
standard ABI of MPI 5.0, which MPI.jl supports as `MPIABI`, the same
ABI that MPIABI_jll provides on a laptop. The wrapper forwards every
call to the MPI underneath and costs nothing that a ping-pong can see.
Two-node ping-pong, half a round trip, best of five (2026-11-13, and
Trillium and Fir 2026-11-15):

| | 8 B | 16 MiB |
|---|---|---|
| Symmetry, wrapper over HPC-X 2.20 (Open MPI 4.1.7, InfiniBand) | 1.44 µs | 12.0 GB/s |
| Symmetry, HPC-X used directly | 1.41 µs | 12.0 GB/s |
| Symmetry, MPICH_jll | 22.6 µs | 1.85 GB/s |
| Nibi, wrapper over Open MPI 4.1.5 (`StdEnv/2023`, 200 Gbit/s Ethernet) | 2.64 µs | 24.2 GB/s |
| Nibi, Open MPI 4.1.5 used directly | 2.65 µs | 24.2 GB/s |
| Nibi, MPICH_jll | 18.9 µs | 3.41 GB/s |
| Trillium, wrapper over Open MPI 4.1.5 (`StdEnv/2023`, NDR InfiniBand) | 2.35 µs | 47.4 GB/s |
| Trillium, Open MPI 4.1.5 used directly | 2.28 µs | 47.4 GB/s |
| Trillium, MPICH_jll | 14.1 µs | 3.24 GB/s |
| Fir, wrapper over Open MPI 4.1.5 (`StdEnv/2023`, 200 Gbit/s InfiniBand) | 1.47 µs | 24.6 GB/s |
| Fir, Open MPI 4.1.5 used directly | 1.48 µs | 24.6 GB/s |
| Fir, MPICH_jll | 13.5 µs | 5.04 GB/s |

It takes three steps: build the wrapper once for each MPI installation,
point MPIPreferences at it once for each Julia environment, and launch
with that MPI's launcher.

**Build the wrapper** on a login node, with the MPI's module loaded.
`MPI_C_COMPILER` selects the MPI to wrap, and the install prefix must be
a directory of its own:

```bash
git clone https://github.com/eschnett/mpi_abi_wrapper
cd mpi_abi_wrapper
cmake -S . -B build -DMPI_C_COMPILER=$(which mpicc) -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_INSTALL_PREFIX=$HOME/openmpi-4.1.5-mpi-abi
cmake --build build -j8
cmake --install build
$HOME/openmpi-4.1.5-mpi-abi/bin/mpi_abi_wrapper_info
```

The last line says which MPI and which launcher the prefix forwards to.
The libraries go to `lib/` or `lib64/`, as the system's convention has
it. On Symmetry nothing needs the module loaded at run time; on the
Alliance clusters it does (below). On Symmetry,
HPC-X's `mpicc` wraps NVIDIA's `nvc`, and the wrapper was built there
with `CC=gcc OMPI_CC=gcc`.

**Select it** in the environment that runs the job, once. Add
MPIPreferences to that environment first; the preference goes to its
`LocalPreferences.toml`, and MPI.jl recompiles for it on its next load:

```julia
using MPIPreferences
prefix = joinpath(homedir(), "openmpi-4.1.5-mpi-abi")
MPIPreferences.use_system_binary(;
    library_names = [joinpath(prefix, "lib64", "libmpi_abi.so")],
    mpiexec = joinpath(prefix, "bin", "mpiexec"),
    abi = "MPIABI")
```

Give `abi` explicitly: MPIPreferences identifies an MPI by its version
string, which here begins with the wrapper's name, and does not
recognize it. Afterwards `julia --project -e 'using MPI;
MPI.versioninfo()'` reports `MPI version: 5.0.0` and, under the library
version, the MPI that is wrapped. To leave a project's own preferences
untouched — the test environment, say — put the preference into an
environment of its own and stack it with
`JULIA_LOAD_PATH="@:<that environment>:@stdlib"`.

**Launch** with the prefix's `mpiexec`, which `MPI.mpiexec()` now
returns and `mpiexecjl` runs, and which hands its arguments unchanged
to the wrapped MPI's own `mpiexec`; or with `srun` where that MPI is
built for it. Inside a SLURM job, Open MPI's `mpiexec` takes its slots from
the job's tasks: ask for `--ntasks=8 --cpus-per-task=8`, not
`--ntasks=1 --cpus-per-task=64`, or it refuses to start more than one
rank. HPC-X on Symmetry is not built with SLURM's PMI, so there
`mpiexec` it is; on Nibi, Trillium and Fir `srun` and `mpiexec`
measured the same. Under
`mpiexec` between nodes, pass the environment a rank needs with Open
MPI's `-x NAME`.

**On the Alliance clusters** (Nibi, Trillium, Fir and the others that use the
`StdEnv` software stack), the MPI and every library it loads are built
against the stack's own glibc and dynamic loader, under
`$EPREFIX=/cvmfs/soft.computecanada.ca/gentoo/2023/x86-64-v3`, while
juliaup's Julia runs under the host's loader. Loading the wrapper
then fails with `libze_loader.so.1: cannot open shared object file`,
and putting `$EPREFIX/usr/lib64` on `LD_LIBRARY_PATH` brings in the
stack's newer glibc and kills Julia at start-up. Instead, run Julia
under the stack's loader: copy a juliaup installation, let the
Alliance's `setrpaths.sh` rewrite the copy's interpreter, and put the
copy's `bin` first on `PATH`, in the job script as well:

```bash
cp -a ~/.julia/juliaup/julia-1.13.3+0.x64.linux.gnu ~/julia-1.13.3-stdenv
setrpaths.sh --path ~/julia-1.13.3-stdenv
export PATH=$HOME/julia-1.13.3-stdenv/bin:$PATH
```

Load the MPI's module in the job script too, with `module load
StdEnv/2023`: the wrapper finds Open MPI's libraries without it, but
not the settings the module makes, which keep Open MPI off transports
the cluster does not support (`OMPI_MCA_btl=^openib,ofi`,
`OMPI_MCA_mtl=^ofi`). Without them, on Trillium's InfiniBand, every
rank printed `unknown link speed` warnings on its standard output, and
`mpiexec` between nodes hung. Nibi and Fir load `StdEnv/2023` by
default, in jobs as well, so there the line changes nothing; Trillium
loads no `StdEnv` by default, submits every job with `--export=NONE`,
so that nothing set before `sbatch` reaches the job, and mounts `/home` read-only on its compute
nodes, which have no internet: instantiate and precompile on a login
node, whose CPUs are those of the compute nodes, before the job runs.

The Alliance's own `julia/1.13.0` module was not tried: it needs
`StdEnv/2026`, whose Open MPI is a different one and would need a
wrapper of its own.
