# --- Centerings ----------------------------------------------------------
#
# Per dimension a variable lives either at cell centers (`:cell`, `N`
# values per block at the half-integer positions) or at cell boundaries
# (`:vertex`, the integer positions). A centering is therefore a
# `D`-tuple, and the familiar names are spellings of tuples — see
# "Centerings" in CODE.md for why a tuple rather than an enumeration of
# the `2^D` cases: every transfer is a product of `D` one-dimensional
# stencils, and the stencil for dimension `d` depends on the centering in
# *that dimension* alone.

"""
    cellcentered(D)

The all-`:cell` centering: `N^D` values per block at the cell centers.
This is what every field set was through M6, and what
[`FieldSet`](@ref) defaults to.
"""
cellcentered(D::Integer) = ntuple(_ -> :cell, Int(D))

"""
    vertexcentered(D)

The all-`:vertex` centering: values at the integer positions, so a block
stores its `N` owned points per dimension plus the boundary plane it
shares with its high-side neighbor.
"""
vertexcentered(D::Integer) = ntuple(_ -> :vertex, Int(D))

"""
    facecentered(D, d)

The centering of a quantity living on the faces **normal to** dimension
`d` — `:vertex` in `d`, `:cell` in every other dimension. A flux `F_d`
or a face-centered magnetic field `B_d` has this centering.
"""
facecentered(D::Integer, d::Integer) = staggeredalong(D, d, :vertex, :cell)

"""
    edgecentered(D, d)

The centering of a quantity living on the edges running **along**
dimension `d` — `:cell` in `d`, `:vertex` in every other dimension, the
complement of [`facecentered`](@ref). A constrained-transport EMF `E_d`
or a vector potential `A_d` has this centering.
"""
edgecentered(D::Integer, d::Integer) = staggeredalong(D, d, :cell, :vertex)

"""
    elementcentered(D)

The all-`:element` centering (M16), for element-local discontinuous
Galerkin schemes such as OLDG: per dimension a block holds `N/(P+1)`
elements of `P + 1` Gauss–Lobatto–Legendre nodes each, `P` the field
set's polynomial order ([`FieldSet`](@ref)'s `P`). Both face nodes of
every element are stored, so a face position carries two values, one
per side, and the element on each side owns its own.

It stores and owns as a cell-centered set does — `N` points per
dimension, no shared plane, [`staggers`](@ref) `0` — so the state layout
and every range are unchanged; only the positions and the weights of the
points differ, and the operators that move data between levels. A ghost
of an element set sits *at* the block's face, on the other side of it,
which is where the neighbouring element's face node is. An element is a
tensor product of nodes in every dimension, so `:element` is accepted
only in every dimension at once.
"""
elementcentered(D::Integer) = ntuple(_ -> :element, Int(D))

function staggeredalong(D::Integer, d::Integer, along::Symbol, across::Symbol)
    1 <= d <= D || throw(ArgumentError(
        "the staggered dimension must be in 1:$D, got $d"))
    return ntuple(e -> e == d ? along : across, Int(D))
end

# Validate a user-supplied centering into an `NTuple{D,Symbol}` — the
# same shape `ghostwidths` gives `G`.
function centerings(C::Tuple{Vararg{Symbol}}, ::Val{D}) where {D}
    length(C) == D || throw(ArgumentError(
        "centering must have one entry per dimension: got $(length(C)) for a " *
        "$D-dimensional forest, $C. Spell it with cellcentered($D), " *
        "vertexcentered($D), facecentered($D, d) or edgecentered($D, d)."))
    if any(s -> s === :element, C)
        all(s -> s === :element, C) || throw(ArgumentError(
            "the :element centering must be in every dimension or in none, got $C. " *
            "An element is a tensor product of P+1 Gauss–Lobatto nodes in every " *
            "dimension, and its operators move whole elements between levels, so " *
            "a set cannot be elements along some dimensions and cells or vertices " *
            "along others. Spell it elementcentered($D)."))
        return ntuple(d -> C[d], D)
    end
    all(s -> s === :cell || s === :vertex, C) || throw(ArgumentError(
        "each centering entry must be :cell or :vertex, or :element in every " *
        "dimension, got $C. A dimension is either cell-centered (values at the " *
        "half-integer positions) or vertex-like (values at the integer positions, " *
        "with a shared boundary plane); elementcentered(D) puts the Gauss–Lobatto " *
        "nodes of elements in every dimension at once."))
    return ntuple(d -> C[d], D)
end
centerings(C, ::Val{D}) where {D} = throw(ArgumentError(
    "centering must be a tuple of :cell / :vertex / :element symbols, got a " *
    "$(typeof(C))"))

# Whether a validated centering is the element centering, which is
# all-or-nothing (see `centerings`).
iselement(C::NTuple{D,Symbol}) where {D} = D > 0 && C[1] === :element

# Validate the polynomial order of a field set or schedule (M16) against
# its layout, returning it as an `Int`, `0` for a set that is not
# element-centered. `P` is `nothing` when it was not given. Every
# refusal says why: `P` is the scheme's, so it has no default, and the
# layout must let a coarse-fine face be filled from whole elements.
function element_order(P, centers::NTuple{D,Symbol}, N::Int, G::NTuple{D,Int},
                       forest::Forest) where {D}
    if !iselement(centers)
        P === nothing || throw(ArgumentError(
            "P = $P is the polynomial order of an element-centered set, but this " *
            "set's centering is $centers, which has no elements: its points are " *
            "equally spaced cell centres or vertices. Pass " *
            "centering = elementcentered($D) for elements of P+1 Gauss–Lobatto " *
            "nodes, or drop P."))
        return 0
    end
    P === nothing && throw(ArgumentError(
        "an element-centered set needs `P`, the polynomial order of its elements: " *
        "each holds P+1 Gauss–Lobatto nodes per dimension. It is the scheme's " *
        "order, which the mesh cannot know, so it has no default."))
    P isa Integer || throw(ArgumentError(
        "P must be an integer, the polynomial order of the elements, got a " *
        "$(typeof(P))"))
    P >= 1 || throw(ArgumentError(
        "P must be at least 1, got P = $P: an element stores both of its face " *
        "nodes, so it holds at least two, and P+1 nodes carry a polynomial of " *
        "degree P."))
    all(<=(1), G) || throw(ArgumentError(
        "an element-centered set has at most one ghost layer, got G = $G: an " *
        "element-local scheme reads only the neighbouring element's face node, " *
        "and an element set's ghost sits at the face, so a second layer would lie " *
        "inside the neighbour's element where no ghost is defined."))
    N % (2 * (P + 1)) == 0 || throw(ArgumentError(
        "N = $N is not a multiple of 2(P+1) = $(2 * (P + 1)) for elements of order " *
        "P = $P: a fine block must cover whole parent elements, since the " *
        "operators between levels map a coarse element onto the two fine elements " *
        "covering it, and a fine block spans half of its parent, N/2 points. " *
        "Choose N = 2(P+1)·k."))
    hasrotating(forest) && throw(ArgumentError(
        "an element-centered set cannot live on a forest with a rotating seam: the " *
        "transfers across a seam are turned copies of the cell and vertex " *
        "stencils, and the element operators, which fill faces only, have no " *
        "turned form."))
    return Int(P)
end

"""
    staggers(centering::NTuple{D,Symbol})
    staggers(fs::FieldSet)

The centering as the arithmetic sees it: `c_d = 1` where dimension `d`
is vertex-like, `0` where it is cell-centered. This is the `c_d` of
CODE.md — the extra stored plane, the offset from a stored index to a
position, and the length a `closed` loop adds. An element-centered
dimension ([`elementcentered`](@ref)) is `0`, since it stores and owns
as a cell-centered one does.
"""
staggers(C::NTuple{D,Symbol}) where {D} = ntuple(d -> C[d] === :vertex ? 1 : 0, D)
# An element dimension is `0`: it stores and owns as a cell-centered one.

"""
    Parity

How a variable behaves under a mirror across a reflecting face (M10):
`EvenParity` (a scalar, a tangential vector component: the value beyond
the wall is the value at its mirror point) or `OddParity` (the normal
component of a vector: the value changes sign). A product of components
takes the product of their parities, so `T_xy` is odd across a wall
normal to `x` and across one normal to `y`.

`NoParity` is for dimensions without a reflecting face, where the
question does not arise. It is refused in a dimension with one: a
variable without a parity has no value beyond the wall, and ghosts
without a value do not stay in the ghosts — the first regrid
prolongation that reads them carries them into the interior.

Declared per variable and per dimension through the `parity` keyword of
[`FieldSet`](@ref); see "Domain and boundaries" in `CODE.md`.
"""
@enum Parity EvenParity OddParity NoParity

"""
    FieldSet{T,D,R,A}

Block storage for `nvars` variables over every leaf of a
[`Forest`](@ref): one big persistent array holding all leaf blocks
including their ghosts,

    work :: A   # size (N+2G[1]+c[1], ..., N+2G[D]+c[D], nvars, nblocks)

Cell indices vary fastest (so a GPU reads them coalesced), then the
variable index, then the block index; blocks are ordered by the forest's
Morton key order, so [`blockkey`](@ref)`(fs, b)` is the key of block `b`.
Over a distributed forest (M7) the array holds this rank's blocks only,
the leaves of [`blockrange`](@ref), and `b` is a **local** block index;
serially that is every leaf, and `forest.leaves[b]` is the same key.

`G` is the **ghost width, per dimension**, and it lives here rather than
on the forest (amended in M8): it says how far a stencil reaches into a
neighbor's data, which is a property of what is stored and not of how
space is cut up. Two field sets over one forest with different `G` — an
evolved state with `G = 2` and the fluxes computed from it with `G = 0` —
is the normal case. It is **required**: like the operator orders, it
follows from the application's discretization, which the mesh cannot
know. Pass a plain integer for the uniform case or an `NTuple{D,Integer}`
for one width per dimension; it is stored as an `NTuple{D,Int}`.

`centering` says, per dimension, whether a value sits at a cell center
(`:cell`) or at a cell boundary (`:vertex`), and defaults to
[`cellcentered`](@ref)`(D)`. Spell it with [`cellcentered`](@ref),
[`vertexcentered`](@ref), [`facecentered`](@ref) or
[`edgecentered`](@ref), or, for elements of Gauss–Lobatto nodes, with
[`elementcentered`](@ref) and the order `P` below; an element dimension
stores and owns as a cell-centered one does. A vertex-like dimension
stores one plane more, and its own range is its closed range, both
boundary planes (M22, "Closed blocks" in `CODE.md`): a point on a block
face is held by every block whose closed box contains it, and the fill
gives every copy its primary's value. Per dimension, with `c_d = 1` in a
vertex-like dimension and `0` otherwise:

| stored index | role | view |
|---|---|---|
| `1 … G` | low ghosts | |
| `G+1 … G+N+c` | **own** — what the state vector holds | [`interiorview`](@ref) |
| `G+N+c+1 … N+2G+c` | high ghosts | |

The invariant
`N ≥ 2G[d] + 2c[d]` is checked here, per dimension: a block's high
exchange region must be reachable from one ring of neighbors, and a
finer neighbor spans only `N/2` of this block's cells.

Element type `T` is generic: `Float32` for GPUs, `Float64` on a host,
or a software type such as a double-`Float32` where no hardware fp64
exists. It may also be complex, or an `isbits` array of numbers such as
StaticArrays' `SVector{3,Float64}` (M28): the values are then in `T`, and
the weights and positions in its real type, [`floattype`](@ref)`(T)`.
Two things need more than that. Bounded [`Operators`](@ref) compare
values and are refused unless `T` is real; and a map of the forest, a
mirror or a turn, multiplies a whole value by one sign, so the components
of a value must be scalars under it. Store a physical vector as `D`
variables, declared by `components`. The type defaults to the forest's
own [`floattype`](@ref) `R`, which is also the type the geometry is
computed in; the two are separate parameters only so that a field set may deliberately store something
narrower than its coordinates.

`backend` says where the storage lives, and thereby where every kernel
over it runs (M6): each one takes its backend from `get_backend(fs.work)`,
so this one keyword is the whole switch. A [`GhostSchedule`](@ref) used
with this field set must be built for the same backend. On a device with
no hardware fp64 a field set holding `Float64` is rejected here, with a message,
rather than failing later inside a kernel compilation.

`P` is the polynomial order of an element-centered set (M16;
[`elementcentered`](@ref)): each element holds `P + 1` Gauss–Lobatto–
Legendre nodes per dimension. It is **required** for such a set, since
it is the scheme's order, and refused for any other. Refused, each with
its reason: `P < 1`; a ghost width above 1, since an element set's ghost
sits at the face and an element-local scheme reads only the
neighbouring element's face node; `N` not a multiple of `2(P+1)`, since
a fine block must cover whole parent elements; and a forest with a
rotating seam. It is stored as the field `P`, `0` for a set that is not
element-centered.

At a face of the domain both wall planes of a vertex-like dimension are
the block's own (M22, "Closed blocks" in `CODE.md`): evolved, with the
boundary hook filling the ghosts beyond at an outer face, the mirror at
a reflecting one and the clamp onto the wall at an outflow one, alike on
both sides, so a closed box is mirror-symmetric. A cell-like dimension has
no wall plane.

`glue` says how the set's ghosts across a glued face of a forest of
patches are filled (M20). With `glue = :copy`, the default, they are
copied from the patch across, through the glue's axis map, which is what
an element set needs and what is right where the patches' maps join
smoothly. With `glue = :interpolate` they are interpolated in the patch
across, at the physical point the target's own map names, located through
an atlas the [`GhostSchedule`](@ref) is given: what a finite-difference
scheme needs where the maps join with a kink, as a cubed sphere's do.
Refused for an element set, whose face nodes are its coupling. On a
brick it changes nothing. See "Finite differences across a glue" in
`CODE.md`.

`parity` gives each variable its [`Parity`](@ref) under a mirror, and
is **required** when the forest has a reflecting face (M10): whether a
variable changes sign in a mirror is physics, which the mesh cannot
know. It holds one entry per variable, each either a single `Parity` for
every dimension or an `NTuple{D,Parity}`; every dimension with a
reflecting face needs `EvenParity` or `OddParity`. On a forest of
patches whose patches give their own mirror faces (M21), entry `k` is
the parity under the mirror of label `k`, the axis its plane is normal
to, rather than along dimension `k`, and every label some face carries
needs one. Over a forest without reflecting faces it may be omitted, and
is ignored if given.

`rotation` says how the variables turn under the quarter turn `R` of a
rotating seam, and is **required** when the forest has one (M12; see
[`Forest`](@ref)'s `rotating`), for the reason `parity` is: it is
physics. It is a signed map with one nonzero integer per variable:
variable `v` at `Rp` equals `sign(rotation[v])` times variable
`abs(rotation[v])` at `p` of the set it rotates *from*. That is the set
itself when its layout is symmetric under exchanging the seam's two
dimensions `(d1, d2)` — equal `G` and equal centering along both, as for
a cell- or vertex-centered set — and its partner in a
[`RotationPair`](@ref) otherwise. For `(ρ, vx, vy, vz)` with
`rotating = (1, 2)` it is `rotation = (1, -3, 2, 4)`: the turned velocity
has `vx′ = −vy` and `vy′ = vx`. A 90° turn sends every Cartesian tensor
component to plus or minus another one, so a signed map covers any
variable stored in Cartesian components. Refused, with the reason: a map
that is not a signed permutation of `1:nvars`; for a symmetric set, one
whose fourth power is not the identity; and one that sends a variable to
another of a different parity in a reflecting dimension. Over a forest
without a quarter-turn seam it may be omitted, and if given is checked
for its shape and otherwise ignored, as `parity` is.

`halfturn` says how the variables turn under the half turn of a
half-turn seam, and is **required** when the forest has one (M14; see
[`Forest`](@ref)'s `halfturn`), with the same meaning: variable `v` at
the turned point equals `sign(halfturn[v])` times variable
`abs(halfturn[v])` at the point. A half turn negates both axes of its
plane, so a Cartesian component takes the sign `(-1)^k`, `k` the number
of its indices in the plane: for `(ρ, vx, vy, vz)` with
`halfturn = (1, 2)` it is `halfturn = (1, -2, -3, 4)`. Every set turns
into itself, whatever its layout, so there is no pair. Refused, with the
reason: a map that is not a signed permutation of `1:nvars`, one whose
square is not the identity, and one that sends a variable to another of
a different parity in a reflecting dimension. Over a forest without a
half turn it may be omitted, and if given is checked for its shape and
otherwise ignored.

`components` names each variable as a component of a [`TensorField`](@ref)
instead (M24): one entry per variable, `components = [ρ[], S[1], S[2],
S[3]]`. What a mirror, a quarter turn and a half turn do to a component
of a Cartesian tensor is geometry, so `parity`, `rotation` and `halfturn`
are then derived — `parity` under the mirror of every axis, `rotation`
and `halfturn` where the forest has the turn — and stored as a keyword
declaration would store them. Given beside them, the keywords must say
the same, and are kept. Refused, with the reason: a component given
twice, and a set whose variables a turn carries onto a component it does
not hold; under a quarter turn a set whose layout does not turn into
itself maps variable `v` onto variable `v` of its partner, which
[`RotationPair`](@ref) checks. See "Variables and their symmetries" in
`CODE.md`.

A field set is tied to the forest's *current* leaf array. Block indices
are deliberately not stable across regridding (M4), which compacts the
block slots and rebuilds the storage.

    FieldSet(forest, nvars; G)          # element type = floattype(forest)
    FieldSet{Float32}(forest, nvars; G = (2, 0))
    FieldSet(forest, nvars; G = 0, centering = facecentered(3, 1))
    FieldSet(forest, nvars; G = 1, centering = edgecentered(3, 1))
    FieldSet{Float32}(forest, nvars; G = 2, backend = CUDABackend())
    FieldSet(octant, 4; G = 2,          # ρ, and a vector (vx, vy, vz)
             parity = [EvenParity, (OddParity, EvenParity, EvenParity),
                       (EvenParity, OddParity, EvenParity),
                       (EvenParity, EvenParity, OddParity)])
    FieldSet(quadrant, 4; G = 2,        # the same, on a rotating forest
             rotation = (1, -3, 2, 4))
    FieldSet(half, 4; G = 2,            # the same, on a half-turn forest
             halfturn = (1, -2, -3, 4))
    ρ, v = TensorField(:ρ, 0), TensorField(:v, 1)
    FieldSet(octant, 4; G = 2,          # the same, on any of them
             components = [ρ[], v[1], v[2], v[3]])
    FieldSet(forest, 2; G = 1,          # elements of order 3, N = 8k
             centering = elementcentered(D), P = 3)

# Examples

```jldoctest
julia> forest = Forest((2,); N = 4);

julia> fs = FieldSet(forest, 3; G = 1);

julia> size(fs.work)
(6, 3, 2)

julia> FieldSet(Forest((1, 1); N = 8), 1; G = (2, 0)).G
(2, 0)

julia> size(FieldSet(Forest((1, 1); N = 8), 1;
                     G = 0, centering = facecentered(2, 1)).work)
(9, 8, 1, 1)
```
"""
mutable struct FieldSet{T,D,R,A<:AbstractArray{T}}
    const forest::Forest{D,R}
    const nvars::Int
    const G::NTuple{D,Int}
    const centering::NTuple{D,Symbol}
    # The polynomial order of an element-centered set (M16), `0` for any
    # other: what every position, weight and element stencil of the set
    # is built from, so it is passed explicitly wherever those are.
    const P::Int
    # `:copy` or `:interpolate`: how ghosts across a glued face are
    # filled (M20).
    const glue::Symbol
    const parity::Union{Nothing,Vector{NTuple{D,Parity}}}
    # The signed variable map of a rotating seam (M12), as checked by
    # `rotations_of`; `nothing` when none was given.
    const rotation::Union{Nothing,Vector{Int}}
    # The signed variable map of a half-turn seam (M14), as checked by
    # `halfturns_of`; `nothing` when none was given.
    const halfturn::Union{Nothing,Vector{Int}}
    # The tensor components the variables are declared as (M24), from which
    # `parity`, `rotation` and `halfturn` were derived; `nothing` for a set
    # declared by those alone.
    const components::Union{Nothing,Vector{TensorComponent}}
    # What every map of the forest does to the variables (M25; see
    # `MapTables`): one column per entry of the forest's catalogue, the
    # variable each target variable reads, the set it reads it from, and
    # the factor — a mirror's parity, a turn's sign, stage P's `(1 + σ)/2`.
    # `nothing` over a forest that applies no map but the identity. It
    # lives here rather than in the schedule because what a map does
    # belongs to the variables, while a schedule belongs to a layout and
    # serves every field set of it: the schedule names the column.
    const tables::Union{Nothing,MapTables}
    # Replaced wholesale by regridding, which compacts the block slots
    # into a freshly sized array. Mutable so that references an
    # application already holds stay valid across a regrid.
    work::A
    # The primary mask (M22) over the forest's current leaves, on the set's
    # backend, built on first use after each change of the forest
    # (`primary_mask`); `nothing` until then. Untyped, so that a set's type
    # does not depend on it.
    primary::Any
    # The buffers `isunified` and `unified_deviation` save a state's shared
    # planes in, kept for the next check of a state of the same shape;
    # `nothing` until the first. Untyped for the same reason.
    planes::Any
    # The group the set was last made a member of (M25, `SetGroup`), and its
    # number there, or `nothing`: across a kinked glue its points' copies
    # may lie in another member, which its primary mask counts. Untyped
    # for the same reason.
    group::Any
end

# `G` as a sentinel-defaulted keyword rather than a required one, so that
# omitting it reports *why* there is no default — the same reason
# `Operators` has no default order. `centering` does have one:
# cell-centered is what a field set was before M8, and it is the answer
# for everything that is not deliberately staggered.
function FieldSet{T}(forest::Forest{D,R}, nvars::Integer;
                     G::Union{Integer,Tuple{Vararg{Integer}},Nothing}=nothing,
                     centering=cellcentered(D), P=nothing,
                     parity=nothing, rotation=nothing, halfturn=nothing,
                     components=nothing, glue::Symbol=:copy,
                     backend::Backend=CPU()) where {T,D,R}
    nvars > 0 || throw(ArgumentError("nvars must be positive, got $nvars"))
    check_glue(glue)
    G === nothing && throw(ArgumentError(
        "FieldSet has no default ghost width: pass `G` explicitly. It follows " *
        "from what this field set stores and from the operator orders that read " *
        "it — an evolved state needs G >= prolongation ÷ 2, a computed flux needs " *
        "none at all — which the mesh cannot know."))
    check_floattype(T, backend)
    ghosts = ghostwidths(G, Val(D))
    centers = centerings(centering, Val(D))
    stored = storedsize(forest.N, ghosts, staggers(centers))
    order = element_order(P, centers, forest.N, ghosts, forest)
    check_glue_order(glue, order)
    # Components (M24) derive the keyword declarations, which the rest
    # validates and builds the tables from as though they had been given.
    # A set with a chart index (M25) has no keyword declaration — its
    # parity under a mirror differs from patch to patch — and its tables
    # come from the components themselves.
    cs = components_of(components, Int(nvars))
    if cs !== nothing && any(ischart, cs)
        (parity === nothing && rotation === nothing && halfturn === nothing) ||
            throw(ArgumentError(
                "this set has a component in a patch's chart basis, " *
                "$(cs[findfirst(ischart, cs)]), so it is declared by its components " *
                "alone: a mirror reverses the chart axis its face is normal to, which " *
                "differs from patch to patch, so no `parity`, `rotation` or `halfturn`, " *
                "one map for every patch, can say what the forest's maps do to it"))
        parities = rotations = halfturns = nothing
        tables = component_tables(T, forest, [cs], 1, backend)
    else
        if cs !== nothing
            parity, rotation, halfturn = declarations_from(cs, forest, Int(nvars),
                                                           ghosts, staggers(centers),
                                                           parity, rotation, halfturn)
        end
        parities = parities_of(parity, forest, Int(nvars))
        rotations = rotations_of(rotation, forest, Int(nvars), ghosts, staggers(centers),
                                 parities)
        halfturns = halfturns_of(halfturn, forest, Int(nvars), parities)
        turns = set_turns(forest, Int(nvars), ghosts, staggers(centers), rotations,
                          halfturns)
        tables = keyword_tables(T, forest, parities, Int(nvars), turns, backend)
    end
    work = allocate(backend, T, (stored..., Int(nvars), length(blockrange(forest))))
    # Through the kernel rather than `fill!`, for the first-touch reason
    # in `zerofill!` below.
    zerofill!(work, backend)
    return FieldSet{T,D,R,typeof(work)}(forest, Int(nvars), ghosts, centers, order,
                                        glue, parities, rotations, halfturns, cs,
                                        tables, work, nothing, nothing, nothing)
end
FieldSet(forest::Forest{D,R}, nvars::Integer; kwargs...) where {D,R} =
    FieldSet{R}(forest, nvars; kwargs...)

staggers(fs::FieldSet) = staggers(fs.centering)

# What the maps of the forest do to the set's variables, as one number the
# ranks compare when they build a schedule, regrid or interpolate (M24): a
# set declared differently on two ranks would exchange messages that match
# and fill its ghosts with different signs, without an error. The keyword
# declarations, given or derived from components, are host values, and
# print alike in every process. A set with a chart index (M25) has none,
# and its components, with the basis of each index, say it instead.
actionhash(fs::FieldSet) =
    ischartset(fs) ? layouthash(nothing, nothing, nothing,
                                [(c.field, c.indices) for c in fs.components]) :
    layouthash(fs.parity, fs.rotation, fs.halfturn)

# Whether a set has a component in a patch's chart basis (M25).
ischartset(fs::FieldSet) = fs.components !== nothing && any(ischart, fs.components)

# The keyword declarations of a set declared by `components` (M24): those
# given are checked against the components and kept, the others derived.
function declarations_from(cs::Vector{TensorComponent}, forest::Forest{D}, nvars::Int,
                           G::NTuple{D,Int}, c::NTuple{D,Int}, parity, rotation,
                           halfturn) where {D}
    symmetric = rotating_dims(forest) === nothing || symmetric_layout(forest, G, c)
    dp, dr, dh = derived_declarations(cs, forest, symmetric)
    parity === nothing ||
        check_agreement(parities_of(parity, forest, nvars), dp, "parity", cs,
                        "the mirrors of the axes")
    rotation === nothing ||
        check_agreement(signed_map(rotation, nvars, "rotation", "a quarter turn"), dr,
                        "rotation", cs, "the quarter turn")
    halfturn === nothing ||
        check_agreement(signed_map(halfturn, nvars, "halfturn", "a half turn"), dh,
                        "halfturn", cs, "the half turn")
    return something(parity, dp), something(rotation, Some(dr)),
           something(halfturn, Some(dh))
end

check_glue(glue::Symbol) =
    glue === :copy || glue === :interpolate || throw(ArgumentError(
        "glue must be :copy (the ghosts across a glued face are copied from the " *
        "patch across) or :interpolate (they are interpolated there, at the point " *
        "the target's own map names), got :$glue"))

# An element set couples across a face through its face nodes, which a
# copy carries; interpolating them would read across the element's face.
check_glue_order(glue::Symbol, order::Integer) =
    glue === :interpolate && order > 0 && throw(ArgumentError(
        "glue = :interpolate is refused for an element-centered set: its ghosts are " *
        "the face nodes of the element across, which its scheme couples through, " *
        "and a copy across the glue carries them exactly. Interpolated ghosts are " *
        "for cell- and vertex-centered finite-difference sets (CODE.md, \"Finite " *
        "differences across a glue\")."))

# Validate a user-supplied `parity` into one `NTuple{D,Parity}` per
# variable — the same shape `ghostwidths` gives `G` — against the faces
# the forest actually reflects at.
function parities_of(parity, forest::Forest{D}, nvars::Int) where {D}
    if parity === nothing
        hasreflecting(forest) && throw(ArgumentError(
            "this forest has reflecting faces, so the field set needs `parity`: one " *
            "entry per variable, EvenParity or OddParity in each dimension with a " *
            "reflecting face. Whether a variable changes sign in a mirror is physics " *
            "— a scalar is even, the d component of a vector is odd in d and even " *
            "elsewhere — which the mesh cannot know."))
        return nothing
    end
    (parity isa AbstractVector || parity isa Tuple) || throw(ArgumentError(
        "parity must be a vector or tuple with one entry per variable, got a " *
        "$(typeof(parity))"))
    length(parity) == nvars || throw(ArgumentError(
        "parity must have one entry per variable: got $(length(parity)) for " *
        "nvars = $nvars"))
    parities = map(collect(parity)) do p
        p isa Parity && return ntuple(_ -> p, D)
        (p isa Tuple && length(p) == D && all(q -> q isa Parity, p)) ||
            throw(ArgumentError(
                "each parity entry must be a Parity, for every dimension, or an " *
                "NTuple{$D,Parity}, one per dimension; got $(repr(p))"))
        return ntuple(d -> p[d], D)
    end
    # On a forest of patches the parity is per mirror label (M21), which on
    # a brick is the dimension.
    mirrored = mirrored_labels(forest)
    where_(d) = ispatched(forest) ?
                "under mirror label $d, which some patch's reflecting face has" :
                "in dimension $d, which has a reflecting face"
    for (v, p) in enumerate(parities), d in 1:D
        mirrored[d] && p[d] === NoParity && throw(ArgumentError(
            "variable $v has NoParity $(where_(d)). " *
            "A variable without a parity has no value beyond the wall, and its " *
            "ghosts there would not stay ghosts: the first prolongation that reads " *
            "them carries them into the interior. Give it EvenParity or OddParity."))
    end
    return Vector{NTuple{D,Parity}}(parities)
end

# --- Rotating seams (M12) ----------------------------------------------------
#
# A ghost region beyond a rotating seam lies in the image `R^r` of real
# data, and since `u(R^r q) = Q^r u(q)` its values are the composed
# signed map `Q^r` applied to the data at `R^{-r} p` (CODE.md, "Rotating
# seams"). A signed map splits into a permutation, which the transfer
# kernel applies on the source load through the tables' variables, and a
# sign, which it applies on the target through their factors, where it
# applies a parity: the same two places, so a rotated transfer that is
# also mirrored multiplies one factor (M25: one column of `MapTables`).

# Whether a layout turns into itself under the quarter turn: equal ghost
# widths and equal staggers along the seam's two dimensions. Such a set
# rotates from itself; any other from its partner. Under a half turn
# (M14) every layout turns into itself, since it exchanges no dimensions.
function symmetric_layout(forest::Forest, G::NTuple{D,Int}, c::NTuple{D,Int}) where {D}
    ishalfturn(forest) && return true
    d1, d2 = rotating_dims(forest)
    return G[d1] == G[d2] && c[d1] == c[d2]
end
symmetric_layout(fs::FieldSet) = symmetric_layout(fs.forest, fs.G, staggers(fs))

# Validate a user-supplied `rotation` into a `Vector{Int}`, the signed
# map one quarter turn applies, against the forest's seam. Shape is
# checked on any forest, as `parity`'s is; the rest needs the seam, and
# the fourth-power and parity checks need the set the map reads from,
# which is the set itself only for a symmetric layout. A pair's are made
# by `RotationPair`.
function rotations_of(rotation, forest::Forest{D}, nvars::Int, G::NTuple{D,Int},
                      c::NTuple{D,Int}, parities) where {D}
    # A forest of patches with a quarter turn (M21) asks the same, the plane
    # named by mirror labels; a set that fills across its turned glue turns
    # into itself.
    pt = patch_turn(forest)
    patchquarter = pt !== nothing && !pt[2]
    quarter = rotating_dims(forest) !== nothing || patchquarter
    seamname = patchquarter ? "a quarter turn, rotating = $(Tuple(pt[1])) (mirror labels)" :
               "a rotating seam, rotating = $(rotating_dims(forest))"
    if rotation === nothing
        quarter && throw(ArgumentError(
            "this forest has $seamname, so " *
            "the field set needs `rotation`: one signed variable index per variable, " *
            "saying which variable, and with which sign, each one equals a quarter " *
            "turn away. How a variable turns — a scalar into itself, the x component " *
            "of a vector into minus its y component — is physics, which the mesh " *
            "cannot know."))
        return nothing
    end
    q = signed_map(rotation, nvars, "rotation", "a quarter turn")
    quarter || return q
    if patchquarter || symmetric_layout(forest, G, c)
        steps = (q, q, q, q)
        σ, s = composed_rotation(steps, nvars)
        all(v -> σ[v] == v && s[v] == 1, 1:nvars) || throw(ArgumentError(
            "rotation = $(Tuple(q)) turned four times is not the identity: four " *
            "quarter turns are no turn at all, so applying the map four times must " *
            "return every variable to itself with its sign. (This set's layout is " *
            "symmetric in the seam's plane, so it turns into itself.)"))
        check_rotation_parity(forest, parities, parities, q, "rotation")
    end
    return q
end

# A user-supplied signed variable map, `rotation` or `halfturn`, checked
# for its shape: one nonzero integer per variable, naming every variable
# once. `name` is the keyword, `turn` what the map is the effect of.
function signed_map(map_, nvars::Int, name::AbstractString, turn::AbstractString)
    (map_ isa AbstractVector || map_ isa Tuple) || throw(ArgumentError(
        "$name must be a vector or tuple with one signed variable index per " *
        "variable, got a $(typeof(map_))"))
    length(map_) == nvars || throw(ArgumentError(
        "$name must have one entry per variable: got $(length(map_)) for " *
        "nvars = $nvars"))
    q = map(collect(map_)) do x
        x isa Integer || throw(ArgumentError(
            "each $name entry must be a nonzero integer, a signed variable index; " *
            "got $(repr(x))"))
        return Int(x)
    end
    sort!(abs.(q)) == 1:nvars || throw(ArgumentError(
        "$name = $(Tuple(q)) is not a signed permutation of 1:$nvars: $turn sends " *
        "each variable to plus or minus exactly one variable, so the absolute " *
        "values must name every variable once, and none may be zero"))
    return q
end

# Validate a user-supplied `halfturn` (M14) into a `Vector{Int}`, the
# signed map the half turn applies, against the forest's seam: required
# over a half-turn forest, where its square must be the identity and it
# must keep the parities; checked for its shape anywhere else.
function halfturns_of(halfturn, forest::Forest, nvars::Int, parities)
    pt = patch_turn(forest)
    half = ishalfturn(forest) || (pt !== nothing && pt[2])
    seamname = ishalfturn(forest) ? "halfturn = $(halfturn_dims(forest))" :
               pt === nothing ? "" : "halfturn = $(Tuple(pt[1])) (mirror labels)"
    if halfturn === nothing
        half && throw(ArgumentError(
            "this forest has a half-turn seam, $seamname, " *
            "so the field set needs `halfturn`: one signed variable index per " *
            "variable, saying which variable, and with which sign, each one equals " *
            "at the turned point. How a variable turns — a scalar into itself, a " *
            "vector component in the plane into minus itself — is physics, which " *
            "the mesh cannot know."))
        return nothing
    end
    q = signed_map(halfturn, nvars, "halfturn", "a half turn")
    half || return q
    σ, s = composed_rotation((q, q), nvars)
    all(v -> σ[v] == v && s[v] == 1, 1:nvars) || throw(ArgumentError(
        "halfturn = $(Tuple(q)) applied twice is not the identity: two half turns " *
        "are no turn at all, so applying the map twice must return every variable " *
        "to itself with its sign"))
    check_rotation_parity(forest, parities, parities, q, "halfturn")
    return q
end

# Compose a sequence of signed maps, one per quarter turn: after the
# steps, target variable `v` reads variable `σ[v]` of the set the last
# step reads from, times `s[v]`. A step reads the next set's variable
# `abs(q[v])` with the sign of `q[v]`, so `σ_r = σ_{r−1}` followed by step
# `r`, and the sign is the product along the way.
function composed_rotation(steps, nvars::Int)
    σ = collect(1:nvars)
    s = ones(Int, nvars)
    for q in steps, v in 1:nvars
        x = q[σ[v]]
        s[v] *= sign(x)
        σ[v] = abs(x)
    end
    return σ, s
end

# A variable and its image must have one parity in every dimension with
# a reflecting face, which lies outside the seam's plane: the rotation
# and the mirror commute, so the two declarations must agree, or a ghost
# that is both turned and mirrored would depend on which came first.
function check_rotation_parity(forest::Forest{D}, target, source, q::Vector{Int},
                               what::AbstractString) where {D}
    (target === nothing || source === nothing) && return nothing
    mirrored = mirrored_labels(forest)
    for v in eachindex(q), d in 1:D
        mirrored[d] || continue
        w = abs(q[v])
        target[v][d] == source[w][d] || throw(ArgumentError(
            "$what sends variable $v to variable $w, but in dimension $d, which has a " *
            "reflecting face, the first has $(target[v][d]) and the second " *
            "$(source[w][d]). The rotation and the mirror commute, so a variable and " *
            "its image under the turn must have the same parity there."))
    end
    return nothing
end

# What the turns of the forest do to one set's variables, as a keyword
# declaration says it: `turns(r)` is `(σ, s, member)` for `r` quarter turns
# — target variable `v` reads variable `σ[v]` of member `member` times
# `s[v]` — or `nothing` where the set does not turn into itself. A
# symmetric set applies its own map `r` times; an asymmetric one turns
# into its partner, whose map it does not know, so only the identity is
# its own (`RotationPair` builds the pair's); a half-turn set (M14) has the
# half turn as its orientation 2.
function set_turns(forest::Forest, nvars::Int, G::NTuple{D,Int}, c::NTuple{D,Int},
                   rotations, halfturns) where {D}
    own(r) = r == 0 ? (collect(1:nvars), ones(Int, nvars), 1) : nothing
    pt = patch_turn(forest)
    if ishalfturn(forest) || (pt !== nothing && pt[2])
        return r -> r == 2 ? (composed_rotation((halfturns,), nvars)..., 1) : own(r)
    elseif hasrotating(forest) || pt !== nothing
        # Every set that fills across a turned glue turns into itself
        # (`check_glue_layout`); a brick's set does where its layout is
        # symmetric in the seam's plane.
        pt !== nothing || symmetric_layout(forest, G, c) || return own
        steps = (rotations, rotations, rotations)
        return r -> r == 0 ? own(0) : (composed_rotation(steps[1:r], nvars)..., 1)
    end
    return own
end

# The tables of a set declared by components over the forest's catalogue
# (M25), the set being member `owner` of `members`, the components of the
# sets of its pair or group, or of itself alone: for each entry, the
# component each variable reads and its sign (`act`), found among the
# members, times the projection's `(1 + σ)/2` for each projected wall,
# `σ` the variable's sign under that wall's mirror (its dimension for
# chart indices, its label for Cartesian ones). A column whose images do
# not all lie in one member has member 0, zero factors and the identity
# map, as an asymmetric set's turn does alone: a schedule that applies it
# is refused for the set. A transfer multiplies by the factor where the
# map changes the axes the set's indices are taken along, the chart ones
# included for a set with a chart index. On a brick, where the chart axes
# are the Cartesian ones, the tables are the keyword declaration's.
function component_tables(::Type{T}, forest::Forest, members::Vector{Vector{TensorComponent}},
                          owner::Int, backend::Backend) where {T}
    cat = map_catalogue(forest)
    ncol = length(cat)
    ncol == 1 && return nothing
    cs = members[owner]
    nvars = length(cs)
    where_ = Dict(c => (m, v) for (m, mc) in enumerate(members) for (v, c) in enumerate(mc))
    haschart = any(ischart, cs)
    W = floattype(T)                 # the factors are real (M28)
    factors = Matrix{W}(undef, nvars, ncol)
    vars = Matrix{Int32}(undef, nvars, ncol)
    member = Vector{Int8}(undef, ncol)
    scaled = Vector{Bool}(undef, ncol)
    for (col, m) in enumerate(cat.maps)
        scaled[col] = isprojected(m) || !isidentity(m.cart) ||
                      (haschart && !isidentity(m.chart))
        images = [act(MapPair(m.chart, m.cart), c) for c in cs]
        holders = unique(first(get(where_, c′, (0, 0))) for (c′, _) in images)
        if length(holders) != 1 || holders[1] == 0
            member[col] = 0
            vars[:, col] .= Int32.(1:nvars)
            factors[:, col] .= zero(W)
            continue
        end
        member[col] = Int8(holders[1])
        for (v, (c′, s)) in enumerate(images)
            f = s
            for d in 1:3
                m.proj[d] == 0 && continue
                σ = act(MapPair(mirror_map(d), mirror_map(m.proj[d])), cs[v])[2]
                f *= (1 + σ) ÷ 2
            end
            factors[v, col] = W(f)
            vars[v, col] = Int32(where_[c′][2])
        end
    end
    return MapTables(todevice(backend, factors), todevice(backend, vars), member, scaled)
end

# The tables of a keyword declaration over the forest's catalogue (M25):
# for each entry, its Cartesian part as `r` quarter turns after the mirrors
# of some labels (`turn_and_mirrors`), and its projected labels; the
# factor is the target variable's parity factor for those mirror states —
# `σ` mirrored, `(1 + σ)/2` projected, 1 otherwise — times the sign of the
# turn, and the variable and the member are the turn's (`turns`). A
# component declaration reaches here as the keywords it derives (M24).
# Each entry is formed in integers and converted once, so a zero is `+0`
# whatever the sign. `nothing` where the catalogue is the identity alone.
function keyword_tables(::Type{T}, forest::Forest{D}, parities, nvars::Int, turns,
                        backend::Backend) where {T,D}
    cat = map_catalogue(forest)
    ncol = length(cat)
    ncol == 1 && return nothing
    W = floattype(T)                 # the factors are real (M28)
    factors = Matrix{W}(undef, nvars, ncol)
    vars = Matrix{Int32}(undef, nvars, ncol)
    member = Vector{Int8}(undef, ncol)
    scaled = Vector{Bool}(undef, ncol)
    for (col, m) in enumerate(cat.maps)
        r, mask = turn_and_mirrors(forest, m.cart)
        proj = projected_labels(m)
        scaled[col] = r != 0 || mask != 0 || proj != 0
        t = turns(r)
        if t === nothing
            member[col] = 0
            vars[:, col] .= Int32.(1:nvars)
            factors[:, col] .= zero(W)
            continue
        end
        σ, s, mem = t
        member[col] = Int8(mem)
        for v in 1:nvars
            f = 1
            for k in 1:D
                parities === nothing && break
                σk = parities[v][k] === OddParity ? -1 : 1      # NoParity is never mirrored
                f *= (mask >> (k - 1)) & 1 == 1 ? σk :
                     (proj >> (k - 1)) & 1 == 1 ? (1 + σk) ÷ 2 : 1
            end
            factors[v, col] = W(f * s[v])
            vars[v, col] = Int32(σ[v])
        end
    end
    return MapTables(todevice(backend, factors), todevice(backend, vars), member, scaled)
end

"""
    SetGroup(sets::FieldSet...)

Field sets over one forest that the forest's maps carry onto each other
(M25): the edge sets of a one-form held by its components along a
patch's chart axes, the face sets of a flux, wherever a glue that
exchanges two axes carries a component along one onto a component along
the other, which a set staggered by axis holds in another set. The
group is closed: every map of the forest (see `map_catalogue`) carries
the components of each member onto the components of one member, and
the layout of each member, through the glue's axis map, onto that
member's. It holds the tables of each member over the members (see
`MapTables`), as a set alone holds its own, so a transfer into a member
reads the member its map names.

Every member is declared by `components` (see [`TensorField`](@ref)),
since only components say which member holds an image; the members
share the forest, the element type, the backend, the element order and
the `glue`, since a transfer reads one member and writes another. A
component is held by one member, and every member holds as many
variables, since the members are images of each other, component for
component. A group that is not closed is refused,
naming a component, the map and where its image is, and so is a member
whose layout the glue does not carry onto its image's.

Build its schedules with [`GhostSchedule`](@ref)`(group, operators)` and
[`UnifySchedule`](@ref)`(group)`, a tuple of one per member, and fill and
unify it as a whole, [`fill_ghosts!`](@ref) and [`unify!`](@ref): a
transfer into a member reads the member its map names, and across a glue
the group is interpolated at, stage A averages the copies of a glued
point over every member holding one. A member with a chart index has
its ghosts beyond a kinked glue left unwritten (AMR-17's interpolation
through both charts' Jacobians is not in the package), so nothing may
read them: the application writes them, or the member has none.

A set that every map carries onto itself needs no group, and a brick's
quarter-turn seam pairs two sets as a [`RotationPair`](@ref), which holds
a group of two.

    A = TensorField(:A, 1; basis = :chart)          # a one-form, by chart axes
    ax = FieldSet(forest, 1; G = 2, centering = edgecentered(2, 1),
                  components = [A[1]])
    ay = FieldSet(forest, 1; G = 2, centering = edgecentered(2, 2),
                  components = [A[2]])
    group = SetGroup(ax, ay)
    schedules = GhostSchedule(group, ops)           # one per member
"""
struct SetGroup{S<:Tuple{Vararg{FieldSet}},TT<:Tuple}
    sets::S
    # The tables of each member's targets (`MapTables`, or `nothing` over a
    # forest that applies no map but the identity), whose members are
    # numbered as `sets`.
    tables::TT
    # Stage A's plan, joint over the members, with the forest generation it
    # was built for (`group_means`), or `nothing` until the first fill
    # that needs one.
    means::Base.RefValue{Any}
end
SetGroup{S,TT}(sets::S, tables::TT) where {S,TT} =
    SetGroup{S,TT}(sets, tables, Ref{Any}(nothing))

function SetGroup(sets::FieldSet...)
    isempty(sets) && throw(ArgumentError(
        "a SetGroup needs at least one field set: its members are the sets the " *
        "forest's maps carry onto each other"))
    check_group_members(sets)
    T = eltype(first(sets).work)
    forest = first(sets).forest
    for (m, fs) in enumerate(sets)
        fs.components === nothing && throw(ArgumentError(
            "member $m of the group is declared by `parity`, `rotation` or `halfturn`, " *
            "not by `components`: a group's tables say which member holds the image of " *
            "each variable, which only components name. Declare every member by " *
            "components; a set declared by keywords turns into itself, or on a brick's " *
            "quarter-turn seam into its RotationPair partner"))
    end
    held = Dict{TensorComponent,Int}()
    for (m, fs) in enumerate(sets), c in fs.components
        n = get(held, c, 0)
        n == 0 || throw(ArgumentError(
            "$c is held by members $n and $m of the group: a component is stored once, " *
            "so that the image of a variable lies in one member"))
        held[c] = m
    end
    members = [fs.components for fs in sets]
    backend = get_backend(first(sets).work)
    tables = ntuple(m -> component_tables(T, forest, members, m, backend), length(sets))
    check_group_closed(sets, tables)
    check_group_layout(sets, tables)
    return register_members!(SetGroup{typeof(sets),typeof(tables)}(sets, tables))
end

# Make each set a member of `group`, which its primary mask then follows;
# the mask it had is dropped. A set belongs to the last group made of it.
function register_members!(group)
    for (m, fs) in enumerate(group.sets)
        fs.group = (group, m)
        fs.primary = nothing
    end
    return group
end

Base.length(g::SetGroup) = length(g.sets)

# What the maps do to the group, as one number for the ranks to compare
# (`actionhash` of a set): the members' layouts and declarations, in order.
actionhash(g::SetGroup) =
    foldl((h, fs) -> hash((fs.G, fs.centering, actionhash(fs)), h), g.sets; init=UInt(0))

# What the members of a group, or of a pair, share: one forest, one element
# type, one backend, and, for a group, one element order and one glue,
# since a transfer reads one member and writes another.
function check_group_members(sets)
    for (m, fs) in enumerate(sets), n in 1:(m - 1)
        fs === sets[n] && throw(ArgumentError(
            "the field set is member $n and member $m of the group: a member's targets " *
            "are written once per fill"))
    end
    first_ = first(sets)
    T = eltype(first_.work)
    backend = get_backend(first_.work)
    for (m, fs) in enumerate(sets)
        m == 1 && continue
        fs.forest === first_.forest || throw(ArgumentError(
            "member $m of the group is over another forest than member 1: a transfer " *
            "into one member reads another's blocks, block for block"))
        eltype(fs.work) === T || throw(ArgumentError(
            "member $m of the group stores $(eltype(fs.work)) and member 1 stores $T: " *
            "a transfer reads one member and writes another, in one element type"))
        samebackend(backend, get_backend(fs.work)) || throw(ArgumentError(
            "member $m of the group lives on $(nameof(typeof(get_backend(fs.work)))) " *
            "and member 1 on $(nameof(typeof(backend))): a transfer reads one member " *
            "and writes another, on one backend"))
        fs.P == first_.P || throw(ArgumentError(
            "member $m of the group has element order $(fs.P) and member 1 has " *
            "$(first_.P): a transfer copies a member's points onto another's, which " *
            "needs the same points"))
        fs.nvars == first_.nvars || throw(ArgumentError(
            "member $m of the group has $(fs.nvars) variables and member 1 has " *
            "$(first_.nvars): the members of a group are images of each other, a " *
            "component for a component, so they hold as many variables each; sets of " *
            "another count are another group"))
        fs.glue === first_.glue || throw(ArgumentError(
            "member $m of the group has glue = :$(fs.glue) and member 1 has " *
            ":$(first_.glue): a glue carries one member's values onto another's, so the " *
            "members fill across it the same way"))
    end
    return nothing
end

# Every map of the forest carries every member's components onto one
# member's: `component_tables` gives member 0 where not. Refused naming the
# first component whose image no member holds, or two components whose
# images lie in different members.
function check_group_closed(sets, tables)
    first(tables) === nothing && return nothing
    forest = first(sets).forest
    cat = map_catalogue(forest)
    held = Dict(c => m for (m, fs) in enumerate(sets) for c in fs.components)
    for (m, fs) in enumerate(sets), (col, M) in enumerate(cat.maps)
        tables[m].member[col] == 0 || continue
        images = [act(MapPair(M.chart, M.cart), c)[1] for c in fs.components]
        lone = findfirst(c′ -> !haskey(held, c′), images)
        if lone !== nothing
            throw(ArgumentError(
                "$(fs.components[lone]) of member $m is carried by $(mapname(forest, M)) " *
                "onto $(images[lone]), which no member of the group holds: a group is " *
                "closed under the forest's maps, so add the set that holds " *
                "$(images[lone])"))
        end
        w = findfirst(c′ -> held[c′] != held[images[1]], images)
        throw(ArgumentError(
            "$(fs.components[1]) and $(fs.components[w]) of member $m are carried by " *
            "$(mapname(forest, M)) onto $(images[1]) and $(images[w]), which members " *
            "$(held[images[1]]) and $(held[images[w]]) hold: a map carries a member " *
            "onto one member, since a transfer reads one, so the images of a member's " *
            "components lie in one set"))
    end
    return nothing
end

# A map pair in words, for a refusal: each part as the image of each axis.
function mapname(forest::Forest{D}, M::MapPair) where {D}
    axes(P) = "(" * join((P.sign[j] < 0 ? "−" : "") * "e$(P.perm[j])" for j in 1:D) * ")"
    ispatched(forest) || return "the map e1, e2, … ↦ $(axes(M.cart))"
    return "the map of chart axes e1, e2, … ↦ $(axes(M.chart)) and Cartesian axes " *
           "↦ $(axes(M.cart))"
end

# The layouts of a group's members through the maps that move axes (M25):
# a ghost across a glued face, or across a brick's quarter-turn seam, is
# read with the target's own layout through the axis map, from the member
# the target's tables name for the map, so that member holds its points
# along each axis as the target does along the axis the map carries there
# (`check_glue_layout`, which says the same of a set alone). Mirrors and
# half turns move no axis, and maps composed of ones that keep the layouts
# keep them.
function check_group_layout(sets, tables)
    fs1 = first(sets)
    forest = fs1.forest
    cat = map_catalogue(forest)
    layouts = [(fs.G, fs.centering) for fs in sets]
    member(m, M) = tables[m] === nothing ? m : Int(tables[m].member[mapindex(cat, M)])
    if ispatched(forest)
        image(m, e) = member(m, MapPair(gather_map(e.perm, e.flip), turn_map(forest, e.turn)))
        check_glue_layout(forest.conn, layouts, image;
                          interpolated=interpolates(forest, fs1.glue))
    elseif hasrotating(forest) && !ishalfturn(forest)
        Q = turn_map(forest, 1)
        d1, d2 = rotating_dims(forest)
        swap(t) = Base.setindex(Base.setindex(t, t[d2], d1), t[d1], d2)
        for m in eachindex(sets)
            n = member(m, MapPair(Q, Q))
            n == 0 && continue                   # refused by `check_group_closed`
            (layouts[n][1] == swap(layouts[m][1]) &&
             layouts[n][2] == swap(layouts[m][2])) || throw(ArgumentError(
                "the quarter turn of the seam $((d1, d2)) carries member $m of the group " *
                "onto member $n, so member $n must have member $m's layout with the " *
                "seam's dimensions exchanged: got G = $(layouts[m][1]) and " *
                "$(layouts[n][1]), centering $(layouts[m][2]) and $(layouts[n][2])"))
        end
    end
    return nothing
end

"""
    RotationPair(a::FieldSet, b::FieldSet)

Two field sets over one forest with a rotating seam (M12; see
[`Forest`](@ref)'s `rotating`), each of which turns into the other: the
case of a set whose layout is not symmetric under exchanging the seam's
two dimensions `(d1, d2)`. `B_x`, face-centered along `x`, is `−B_y`
across the low face of `x`, so `B_x`'s ghosts there come from `B_y`'s
data, and the other way round.

The two sets must have each other's layout with `d1` and `d2` exchanged
— ghost widths and centering — and the same number of variables,
element type and backend. Each declares, with [`FieldSet`](@ref)'s
`rotation`, how its variables turn into the *other* set's: for
`a = (B_x,)` and `b = (B_y,)` with `rotating = (1, 2)`,
`rotation = (-1,)` on `a` and `(1,)` on `b`. Four quarter turns are the
identity, so the maps must compose to it, `Q_a Q_b Q_a Q_b = I`; a
mismatched pair, or one whose maps do not, is refused with the reason.
A set whose layout is symmetric turns into itself and is never part of
a pair.

The pair holds the tables the rotated transfers of each set read: for
`a`'s targets the maps `Q_a`, `Q_a Q_b` and `Q_a Q_b Q_a` for one, two
and three quarter turns, the first and the last reading `b` and the
middle one `a` itself, since two quarter turns map a layout onto itself;
and symmetrically for `b`. They are the tables of a
[`SetGroup`](@ref) of the two sets, which the pair holds as `group`: a
pair is the group of two a brick's quarter turn makes, checked with the
messages above and built from either declaration. It is an immutable
value: [`regrid!`](@ref) replaces each set's storage in place, so a pair
stays valid across regrids.

Fill it with [`fill_ghosts!`](@ref)`(pair, (schedule_a, schedule_b))`;
each set keeps its own [`GhostSchedule`](@ref). A set whose ghost widths
are zero in both dimensions of the plane, as a flux's are, has no ghost
across the seam at all and needs no partner.

    a = FieldSet(quadrant, 1; G = (1, 2), centering = facecentered(2, 1),
                 rotation = (-1,))                       # B_x
    b = FieldSet(quadrant, 1; G = (2, 1), centering = facecentered(2, 2),
                 rotation = (1,))                        # B_y
    pair = RotationPair(a, b)
    fill_ghosts!(pair, (GhostSchedule(a, ops), GhostSchedule(b, ops)))
"""
struct RotationPair{G<:SetGroup}
    # The group of the two sets, `a` member 1 and `b` member 2, with the
    # tables of each one's targets (M25).
    group::G
end

# `a`, `b` and their tables, as the fields they were before the pair held
# a group.
function Base.getproperty(p::RotationPair, s::Symbol)
    g = getfield(p, :group)
    s === :a && return g.sets[1]
    s === :b && return g.sets[2]
    s === :atables && return g.tables[1]
    s === :btables && return g.tables[2]
    return getfield(p, s)
end
Base.propertynames(::RotationPair) = (:a, :b, :atables, :btables, :group)

# The field sets of a set, a group or a pair (M25): the set itself, or the
# members in order, a `RotationPair` being the group of its two; and the
# group of a group or a pair.
members_of(fs::FieldSet) = (fs,)
members_of(g::SetGroup) = g.sets
members_of(p::RotationPair) = p.group.sets
group_of(g::SetGroup) = g
group_of(p::RotationPair) = p.group

# A tuple of field sets in which a group or a pair stands for its members,
# in order (M25), and the tuple of the field sets it stands for.
const SetsAndGroups = Tuple{Vararg{Union{FieldSet,SetGroup,RotationPair}}}
member_sets(sets::Tuple{Vararg{FieldSet}}) = sets
member_sets(sets::SetsAndGroups) = (Iterators.flatten(map(members_of, sets))...,)

# The pair's group from tables its constructor built.
pair_group(a, b, at, bt) =
    register_members!(SetGroup{typeof((a, b)),typeof((at, bt))}((a, b), (at, bt)))

function RotationPair(a::FieldSet{T,D}, b::FieldSet{S,E}) where {T,D,S,E}
    (a.P > 0 || b.P > 0) && throw(ArgumentError(
        "a RotationPair cannot hold an element-centered set: an element set " *
        "cannot live on a forest with a rotating seam, whose transfers are turned " *
        "copies of the cell and vertex stencils, and the element operators have no " *
        "turned form"))
    a.forest === b.forest || throw(ArgumentError(
        "the two sets of a RotationPair must be over one forest: each fills its " *
        "ghosts across the seam from the other's blocks, block for block"))
    forest = a.forest
    hasrotating(forest) || throw(ArgumentError(
        "a RotationPair needs a forest with a rotating seam: without one no set " *
        "turns into another, and each fills its ghosts alone"))
    ishalfturn(forest) && throw(ArgumentError(
        "a RotationPair needs a quarter-turn seam, and this forest's is a half " *
        "turn, halfturn = $(halfturn_dims(forest)): a half turn exchanges no " *
        "dimensions, so every set turns into itself and fills its ghosts alone"))
    d1, d2 = rotating_dims(forest)
    swap(t) = Base.setindex(Base.setindex(t, t[d2], d1), t[d1], d2)
    (a.G == swap(b.G) && a.centering == swap(b.centering)) || throw(ArgumentError(
        "the two sets of a RotationPair must have each other's layout with the " *
        "seam's dimensions $d1 and $d2 exchanged, since a quarter turn of one is the " *
        "other: got G = $(a.G) and $(b.G), centering $(a.centering) and " *
        "$(b.centering)"))
    symmetric_layout(a) && throw(ArgumentError(
        "these sets have a layout symmetric in the seam's dimensions $d1 and $d2 " *
        "(G = $(a.G), centering $(a.centering)), so each turns into itself and fills " *
        "its ghosts alone; a RotationPair is for two sets whose layouts are each " *
        "other's swap, such as the face-centered B_x and B_y"))
    a.nvars == b.nvars || throw(ArgumentError(
        "the two sets of a RotationPair must have the same number of variables, " *
        "since each turns variable for variable into the other: got $(a.nvars) and " *
        "$(b.nvars)"))
    T === S || throw(ArgumentError(
        "the two sets of a RotationPair must store one element type, since a " *
        "transfer reads one and writes the other: got $T and $S"))
    backend = get_backend(a.work)
    samebackend(backend, get_backend(b.work)) || throw(ArgumentError(
        "the two sets of a RotationPair must live on one backend, since a transfer " *
        "reads one and writes the other: got $(nameof(typeof(backend))) and " *
        "$(nameof(typeof(get_backend(b.work))))"))
    # Declared by components (M24), each set holds the other's images,
    # variable for variable, which its derived rotation assumes.
    if a.components !== nothing && b.components !== nothing
        Q = quarter_turn(d1, d2)
        for (x, y, which) in ((a, b, "first"), (b, a, "second"))
            for v in 1:x.nvars
                c′ = act(Q, x.components[v])[1]
                c′ == y.components[v] || throw(ArgumentError(
                    "variable $v of the $which set, $(x.components[v]), is carried by " *
                    "the quarter turn onto $c′, so variable $v of the other set must " *
                    "be $c′, and it is $(y.components[v]): the two sets of a pair " *
                    "hold each other's images, variable for variable"))
            end
        end
    end
    # Sets with a chart index (M25) have no keyword maps to compose: their
    # tables come from their components, the pair as their members.
    if ischartset(a) || ischartset(b)
        (a.components !== nothing && b.components !== nothing) || throw(ArgumentError(
            "a RotationPair of a set with a chart index takes a partner declared by " *
            "components too: the pair's tables come from the components of both"))
        members = [a.components, b.components]
        at = component_tables(T, forest, members, 1, backend)
        bt = component_tables(T, forest, members, 2, backend)
        return RotationPair(pair_group(a, b, at, bt))
    end
    qa, qb = a.rotation, b.rotation
    σ, s = composed_rotation((qa, qb, qa, qb), a.nvars)
    all(v -> σ[v] == v && s[v] == 1, 1:a.nvars) || throw(ArgumentError(
        "the rotations of the pair, $(Tuple(qa)) and $(Tuple(qb)), composed four " *
        "times as Q_a Q_b Q_a Q_b are not the identity: four quarter turns are no " *
        "turn at all, so a variable carried from one set to the other and back " *
        "twice must return to itself with its sign"))
    check_rotation_parity(forest, a.parity, b.parity, qa, "the rotation of the first set")
    check_rotation_parity(forest, b.parity, a.parity, qb, "the rotation of the second set")
    # `r` quarter turns read the partner for an odd `r` and the set itself
    # for an even one, through the maps composed alternately.
    turns(steps, self, other) =
        r -> r == 0 ? (collect(1:a.nvars), ones(Int, a.nvars), self) :
             (composed_rotation(steps[1:r], a.nvars)..., isodd(r) ? other : self)
    at = keyword_tables(T, forest, a.parity, a.nvars, turns((qa, qb, qa), 1, 2), backend)
    bt = keyword_tables(T, forest, b.parity, b.nvars, turns((qb, qa, qb), 2, 1), backend)
    return RotationPair(pair_group(a, b, at, bt))
end

# The uniform shorthand, and the per-dimension invariant. `N ≥ 2G[d]` is
# what makes a block's high exchange region, `G` points beyond its closed
# range as the low one is (M22), reachable from one ring of neighbors even
# when those neighbors are finer and each spans only `N/2` of this block's
# cells or points (see "Blocks" in CODE.md).
ghostwidths(G::Integer, ::Val{D}) where {D} = ghostwidths(ntuple(_ -> G, D), Val(D))
function ghostwidths(G::Tuple{Vararg{Integer}}, ::Val{D}) where {D}
    length(G) == D || throw(ArgumentError(
        "G must have one width per dimension: got $(length(G)) for a $D-dimensional " *
        "forest, $G. Pass a plain integer for the uniform case."))
    all(>=(0), G) || throw(ArgumentError("G must be nonnegative, got $G"))
    return ntuple(d -> Int(G[d]), D)
end

function storedsize(N::Int, G::NTuple{D,Int}, c::NTuple{D,Int}) where {D}
    all(d -> N >= 2 * G[d], 1:D) || throw(ArgumentError(
        "N must be >= 2G in every dimension, got N=$N, G=$G. A block's exchange " *
        "regions, G cells or points beyond its own range on either side, must be " *
        "reachable from one ring of neighbors, and a finer neighbor spans only N/2 " *
        "of this block's cells or points."))
    return ntuple(d -> N + 2 * G[d] + c[d], D)
end

"""
    get_backend(fs::FieldSet)

The KernelAbstractions backend this field set's storage lives on — the
backend every kernel over it is launched with.
"""
KernelAbstractions.get_backend(fs::FieldSet) = get_backend(fs.work)

"""
    nblocks(fs::FieldSet)

The number of blocks stored — one per leaf of the underlying forest, or
over a distributed forest one per leaf of this rank's
[`blockrange`](@ref). Every per-block array is sized by this, and never
by [`nleaves`](@ref), which counts the leaves of every rank.
"""
nblocks(fs::FieldSet) = size(fs.work, ndims(fs.work))

"""
    blockkey(fs::FieldSet, b::Integer)

The [`MortonKey`](@ref) of local block `b`: leaf
`first(blockrange(fs.forest)) + b - 1`, which serially is
`fs.forest.leaves[b]`.
"""
blockkey(fs::FieldSet, b::Integer) = fs.forest.leaves[blockrange(fs.forest)[b]]

# The communicator of the set's forest (AMR-13); see `communicator`.
communicator(fs::FieldSet) = communicator(fs.forest)

"""
    blockview(fs::FieldSet, b::Integer)
    blockview(fs::FieldSet, b::Integer, v::Integer)

A view of block `b` **including ghosts** — shape `(N+2G[1]+c[1], ...,
N+2G[D]+c[D], nvars)`, or without the trailing `nvars` for a single
variable `v`.
"""
blockview(fs::FieldSet{T,D}, b::Integer) where {T,D} =
    view(fs.work, ntuple(_ -> Colon(), D + 1)..., b)
blockview(fs::FieldSet{T,D}, b::Integer, v::Integer) where {T,D} =
    view(fs.work, ntuple(_ -> Colon(), D)..., v, b)

"""
    interiorview(fs::FieldSet, b::Integer)
    interiorview(fs::FieldSet, b::Integer, v::Integer)

A view of block `b`'s **own** points — shape `(N+c[1], ..., N+c[D],
nvars)`, or without the trailing `nvars` for a single variable `v`: what
the ODE state vector holds. In a vertex-like dimension that is the
block's closed range, both of its face planes, `N + 1` points, each face
point shared with the blocks across (M22, "Closed blocks" in `CODE.md`).
"""
interiorview(fs::FieldSet{T,D}, b::Integer) where {T,D} =
    view(fs.work, interiorranges(fs)..., :, b)
interiorview(fs::FieldSet{T,D}, b::Integer, v::Integer) where {T,D} =
    view(fs.work, interiorranges(fs)..., v, b)

# The own range per dimension, `G[d]+1 … G[d]+N+c[d]`.
function interiorranges(fs::FieldSet{T,D}) where {T,D}
    c = staggers(fs)
    return ntuple(d -> (fs.G[d] + 1):(fs.G[d] + fs.forest.N + c[d]), D)
end

# The points of a block's own range per dimension, `N + c[d]`.
ownextents(fs::FieldSet{T,D}) where {T,D} =
    ntuple(d -> fs.forest.N + staggers(fs)[d], D)

# The offset from an owned index to a position along a dimension of an
# equally spaced set: half a cell in a cell-centered dimension (the value
# sits at the center), a whole one in a vertex-like dimension (it sits on
# the boundary). `one(h) / 2` rather than `0.5`: a floating-point literal
# would be an fp64 operand and would drag the whole position into fp64.
# And rather than `oftype(h, 1//2)`, which it was until M11: that folds
# away for a hardware float, but a `Float32x2` converts a `Rational`
# through `BigFloat`, at run time, in every kernel that forms a position
# — 530 bytes and some 15 µs per point, measured on the point
# interpolator. Halving one is exact in any binary type, so the value is
# the same. Positions are formed through `nodeposition` only; this is
# also what the point interpolator inverts, which refuses element sets.
@inline uniform_shift(h, c::Integer) = c == 1 ? one(h) : one(h) / 2

"""
    nodeposition(lo, h, B::Integer, I::Integer, c::Integer, nodes)

The position along one dimension of owned index `I` of a block — the
stored index minus the ghost width, so `1 … N` (`N + 1` on a vertex-like
dimension's shared plane) for its own points and `≤ 0` or beyond for its
ghosts — given its patch's anchor `lo` along that dimension (an entry
of [`block_lows`](@ref): zero where zero is on the patch's grid, else
its low corner), its level's spacing `h` (of
[`block_spacings`](@ref)) and its integer corner `B` (of
[`block_bases`](@ref)). `c` is the set's stagger along the dimension, 1
vertex-like and 0 cell-like, and `nodes` is `nothing` for an equally
spaced set, else the element's node offsets (a vector, or a tuple in a
stencil).

The point's integer coordinate `k = B + I − 1` counts spacings of its
level from the patch's anchor, and the position is

    fma(T(k), h, lo)            lo + k·h        (vertex-like)
    fma(T(2k + 1), h/2, lo)     lo + (k + ½)·h  (cell-like)

each correctly rounded: the product is exact inside the `fma` and the sum
is rounded once, wherever `T(k)` (or `T(2k + 1)`) is exact — `k < 2⁵³` in
`Float64`, `2²⁴` in `Float32`. The cell-like form takes the odd integer
`2k + 1` and the half spacing, which is exact, rather than `T(k) + ½`,
which loses the half one bit earlier. An explicit `fma`, not a multiply
and an add, because a device may fuse the two of its own accord (CUDA
does) and the host does not: with the `fma` written out, every backend
rounds once and forms the same bits. Every block that holds a point at
one level has the same `k`, `lo` and `h`, and a level up `k` halves and
`h` doubles, both exactly, so every copy of a point — on a shared plane,
in a ghost, a coarse point under a fine one — is at one position bit for
bit, even where `k` is too large for the type to hold exactly. A type
without an IEEE `fma` takes the product and then the sum (`position_fma`).
This is the only function that forms a position from an index:
[`coordinates`](@ref), [`fill_by_coordinates!`](@ref), the boundary
hooks, [`firing_boxes`](@ref) and the folds all call it, and a kernel
that forms a position of its own should too. See "Positions" under
"Centerings" in `CODE.md`.

For an element set (M16) `nodes` are the node offsets in spacings from
an element's low face, and owned point `I` is node `i = (I-1) mod (P+1)`
of element `q = (I-1) ÷ (P+1)`, at `fma(T(B + q(P+1)) + oᵢ, h, lo)`: the
offset is not an integer, so its sum with the integer part rounds once
before the `fma` does, and the halving of the cell-like form would gain
nothing. The first node (`o₀ = 0`) is the integer form exactly. The last
node, whose offset is exactly `P + 1`, is formed as the next element's
first, at `fma(T(B + (q+1)(P+1)), h, lo)`, so that the two face nodes at
one position have the same integer and get the same bits. A ghost of an
element set sits at the face: `lo + B·h` below and `lo + (B + N)·h`
above, by the same integer form.
"""
@inline function nodeposition(lo, h, B::Integer, I::Integer, c::Integer, ::Nothing)
    # Not `uniform_shift` added to `k`: the shift goes into the integer,
    # `2k + 1` half spacings for a cell-like dimension, so that the one
    # rounding is the `fma`'s. One conversion, of whichever integer the
    # stagger picks: converting in each branch made a `Float32` fill of
    # the positions on an H200 take 214 µs against 174 (HISTORY.md, M22
    # step 1).
    k = B + I - 1
    m, s = c == 1 ? (k, h) : (2 * k + 1, h / 2)
    return position_fma(oftype(h, m), s, lo)
end
@inline function nodeposition(lo, h, B::Integer, I::Integer, c::Integer,
                              nodes::Union{AbstractVector,Tuple})
    I <= 0 && return position_fma(oftype(h, B), h, lo)
    P1 = length(nodes)
    q, i = divrem(I - 1, P1)
    i == P1 - 1 && return position_fma(oftype(h, B + (q + 1) * P1), h, lo)
    return position_fma(oftype(h, B + q * P1) + @inbounds(nodes[i + 1]), h, lo)
end

# The one rounding of a position, `x·y + z` (CODE.md, "Positions" under
# "Centerings"). An IEEE type takes `fma`, which rounds once on the host
# and on every device alike; a CPU without hardware FMA computes the same
# bits in software, slowly. Any other type — `MultiFloats`' `Float32x2`
# and `Float64x2`, whose `fma` is `Base`'s "not defined" error — takes the
# product and then the sum. Its copies of a point still agree: they all
# evaluate the same expression on the same `k`, `lo` and `h`, and the
# coarse copy's `T(k)·2h` is the fine one's `T(2k)·h` because the
# product scales by two exactly. Such a type is a host type here; no
# device test uses one. A local function rather than a method of
# `Base.fma` for a type that is not ours.
@inline position_fma(x::Base.IEEEFloat, y::Base.IEEEFloat, z::Base.IEEEFloat) =
    fma(x, y, z)
@inline position_fma(x, y, z) = x * y + z

# The node offsets the position kernels of a set of order `P` read, in
# `T`, or `nothing` for a set without elements (`P = 0`), on the host.
# A small array rather than an `NTuple`: `P` is a run-time value, and a
# tuple of run-time length would be neither inferable nor kept in
# registers on a device. The tables are reached behind
# `Base.inferencebarrier`, as everything element-only is (`with_nodes`),
# so that a cell or vertex set compiles none of their construction.
element_offsets(::Type{T}, P::Int) where {T} =
    P == 0 ? nothing : Base.inferencebarrier(element_tables)(T, P).offsets::Vector{T}

# The same on `backend`, as a vector that is empty for a set without
# elements: one type for every `P`, so that a schedule that keeps it (the
# `BoundaryPlan`) has one type whatever its layout.
node_offsets(backend::Backend, ::Type{T}, P::Int) where {T} =
    todevice(backend, P == 0 ? T[] : element_offsets(T, P))

# Run `launch(nodes)` with what the position kernels take as `nodes`:
# `nothing` for a set without elements, inferred as such, so that a cell
# or vertex launch is the one it was before M16 and compiles nothing
# more; and an element set's offsets behind `Base.inferencebarrier`, so
# that a kernel's element variant is compiled when an element set first
# reaches it rather than beside every cell launch. Passed as a
# `Union{Nothing,Vector}`, the offsets compiled both variants at every
# launch site, and kept in the `BoundaryPlan` they made every schedule's
# type a `Union`, which `test/mpi_workload.jl` measured as about 5% more
# compilation on its cell and vertex sets alone. The barrier costs an
# element set one dynamic dispatch per launch. `launch` returns nothing.
@inline function with_nodes(launch, backend::Backend, ::Type{T}, P::Int) where {T}
    if P == 0
        launch(nothing)
    else
        launch(Base.inferencebarrier(todevice(backend, element_offsets(T, P))))
    end
    return nothing
end
@inline function with_nodes(launch, offsets::AbstractVector)
    if isempty(offsets)
        launch(nothing)
    else
        launch(Base.inferencebarrier(offsets))
    end
    return nothing
end

"""
    coordinates([S], fs::FieldSet, b::Integer, idx::NTuple{D,Integer})

The physical position of point `idx` of block `b` of `fs`. `idx` is
1-based over the **stored** array, so the owned points are
`G[d]+1 : G[d]+N` and values outside that range name the shared plane
and the ghosts, whose positions are still well defined and lie on or
outside the block's boundary.

The position depends on the field set's ghost width *and* on its
centering — `lo + (k + 1/2)·h` in a cell-centered dimension and `lo +
k·h` in a vertex-like one, with `k = B + i − G[d] − 1` the point's
integer coordinate in its level's spacings from its patch's anchor
`lo` ([`block_lows`](@ref)), and for an element set (M16;
[`elementcentered`](@ref)) the
Gauss–Lobatto node the index holds, with a ghost at the block's face;
see [`nodeposition`](@ref TreeAMR.nodeposition), which forms every one
of them, so that the copies of a point held by several blocks are at one
position bit for bit — which is why this takes a field set and a block
index rather than a forest and a key (replacing `cell_center`, which
assumed the forest carried `G` and that every dimension was
cell-centered).

The optional leading `S` is the type the arithmetic is done in, as
everywhere in `geometry.jl`; it defaults to [`floattype`](@ref)`(T)` of
the field set's own element type `T` — `T` itself where that is real —
which is what [`fill_by_coordinates!`](@ref) and
[`boundary_by_coordinates`](@ref) hand their callbacks.
"""
function coordinates(::Type{S}, fs::FieldSet{T,D}, b::Integer,
                     idx::NTuple{D,<:Integer}) where {S,T,D}
    forest = fs.forest
    k = blockkey(fs, b)
    lo, B = block_low(S, forest, k), block_base(forest, k)
    h = spacing(S, forest, k)
    c = staggers(fs)
    nodes = element_offsets(S, fs.P)
    return ntuple(d -> nodeposition(lo[d], h, B[d], Int(idx[d]) - fs.G[d], c[d], nodes), D)
end
coordinates(fs::FieldSet{T,D}, b::Integer, idx::NTuple{D,<:Integer}) where {T,D} =
    coordinates(floattype(T), fs, b, idx)

"""
    AllVariables(f)

Wraps a coordinate callback that is called **once per point** and returns
**every variable at once**, as an `NTuple{nvars}`, instead of once per
point and variable. It selects that form wherever the package takes such
a callback: [`fill_by_coordinates!`](@ref)`(AllVariables(f), fs)` with
`f(x) -> vals`, [`CellBoundary`](@ref)`(AllVariables(g))` with
`g(x, δ) -> vals`, [`boundary_by_coordinates`](@ref)`(AllVariables(f))`,
and [`adapt_to_initial_data!`](@ref)'s `initial`. The per-variable forms
are unchanged and remain the default.

The reason is that some states are only definable as a whole (added for
the TreeHydro application; see `CODE.md`, "Application interface"). A
hydrodynamics code states its initial and boundary data as *primitive*
variables and stores *conserved* ones, and the conversion between them
needs all the primitives of a point together: the energy density is
built from the density, the velocity and the pressure. Called once per
variable, such a callback would redo the whole conversion `nvars` times
per point and throw all but one number away — at setup for the initial
data, and at **every** right-hand side evaluation for the boundary hook.

It is a wrapper type rather than an arity test on `f` because a closure
does not advertise its arity reliably, and because the package already
spells a callback's form as a type ([`CellBoundary`](@ref)). A single
field, so `AllVariables(f)` is `isbits` whenever `f` is and can be a
kernel argument like the bare callback.

The tuple's length is checked once on the host before the launch, since
a kernel cannot report it usefully; the message names both numbers.

    fill_by_coordinates!(AllVariables(x -> (sum(x), prod(x))), fs)     # nvars == 2

!!! note "Callbacks on a device"
    The wrapped callback becomes a kernel argument, so everything it
    closes over must be `isbits` — the rule the per-variable forms state
    too. Return a tuple, not a vector. One consequence is specific to
    this form: the length check evaluates the callback **on the host**,
    so one that closes over a *device array* — which a kernel argument
    may legally do, since the backend adapts it on the way in — would
    scalar-index it there. Such a callback needs the per-variable form.
"""
struct AllVariables{F}
    f::F
end

# The sample point the host-side length check evaluates at: the first
# owned point of block 1. Under MPI a rank may hold no blocks, so every
# caller returns before this on such a rank. Any point would do
# — the check is about how many values come back, and a callback whose
# tuple length varies with position is broken in a way no single
# evaluation could catch.
allvariables_sample(fs::FieldSet{T,D}) where {T,D} =
    coordinates(T, fs, 1, ntuple(d -> fs.G[d] + 1, D))

# Check, once on the host, that an `AllVariables` callback returns one
# value per variable. A kernel cannot say this usefully: an out-of-range
# tuple index inside a launch is an error with no context on a good day
# and a wrong number on a bad one. Evaluating the callback on the host is
# always legal — everything it closes over is `isbits` by the device
# rule, which is what lets it be a kernel argument at all — and it costs
# one call at setup, or one per ghost fill for the boundary form.
function check_allvariables(vals, fs::FieldSet, what::AbstractString)
    length(vals) == fs.nvars && return nothing
    throw(ArgumentError(
        "an AllVariables $what must return one value per variable, as a tuple: " *
        "this field set has nvars = $(fs.nvars), but the callback returned " *
        "$(length(vals)). A per-variable callback takes the variable index and " *
        "returns one number; an AllVariables one takes no index and returns the " *
        "whole tuple."))
end

"""
    WithPatch(f)

Wraps a coordinate callback so that it is also handed the **patch** of
the point (M17; see [`patch`](@ref)), as an `Int` right after the
position: `f(x, p, v)` for [`fill_by_coordinates!`](@ref),
[`boundary_by_coordinates`](@ref) and [`adapt_to_initial_data!`](@ref)'s
`initial`, which hands it on, and `g(x, p, v, δ)` for
[`CellBoundary`](@ref). Around [`AllVariables`](@ref) it hands the patch
to the once-per-point form in the same place: `WithPatch(AllVariables(f))`
with `f(x, p) -> vals`, and `CellBoundary(WithPatch(AllVariables(g)))`
with `g(x, p, δ) -> vals`. `WithPatch` goes outside, since it adds an
argument to whatever form it wraps. The forms without it are unchanged.

The reason is that a position does not say which patch it is in. The
coordinates of a forest of patches are chart coordinates, patch by patch, and the
patches' boxes may overlap or coincide — the six faces of a cubed sphere
are all naturally `[-1, 1]² × [r₀, r₁]` — so the application, whose map
from each patch's box to space it is, needs the patch to place a point.
The kernel gets it from [`block_patches`](@ref), as it gets the position
from [`block_lows`](@ref) and [`block_bases`](@ref): a number per block,
not a range of coordinates to test. On a forest of one brick `p` is always 1.

A single field, so `WithPatch(f)` is `isbits` whenever `f` is and can be
a kernel argument like the bare callback: the forms run on every
backend. [`Relative`](@ref) does not take it.

    fill_by_coordinates!(WithPatch((x, p, v) -> p * sum(x)), fs)
"""
struct WithPatch{F}
    f::F
end

# `WithPatch` is not a callback itself, so a form that calls it as one
# was nested the wrong way round; the host-side checks of the
# all-variables forms reach this before any launch.
(w::WithPatch)(args...) = throw(ArgumentError(
    "a WithPatch was called as a callback: it hands the patch to the form it wraps, " *
    "so it goes outside — WithPatch(AllVariables(f)) with f(x, p) -> vals, not " *
    "AllVariables(WithPatch(f)) — and Relative does not take it"))

# The patch of the point the host-side length check of an all-variables
# form evaluates at, the first owned point of block 1.
allvariables_sample_patch(fs::FieldSet) = patch(fs.forest, blockkey(fs, 1))

@kernel function coordinates_kernel!(work, f, @Const(lows), @Const(bases),
                                     @Const(spacings), nodes, ::Val{D}, ::Val{G},
                                     ::Val{C}) where {D,G,C}
    I = @index(Global, NTuple)                     # (i1..iD, var, block)
    v, b = I[D + 1], I[D + 2]
    lo, B, h = lows[b], bases[b], spacings[b]
    # The stored index of owned point i is i + G[d], so `coordinates`'
    # owned index (idx - G[d]) is just i, and `nodeposition` forms the
    # same arithmetic, in the same order, on the same corner and spacing:
    # this reproduces `coordinates` bit for bit.
    x = ntuple(d -> nodeposition(lo[d], h, B[d], I[d], C[d], nodes), Val(D))
    work[ntuple(d -> I[d] + G[d], Val(D))..., v, b] = f(x, v)
end

# The all-variables form: no variable axis in the ndrange, one call per
# point, every slot written from the tuple that comes back. The position
# is formed by the same expression as `coordinates_kernel!` above, on the
# same corner and spacing in the same order, so the two forms fill a
# field set with bit-for-bit the same numbers.
@kernel function coordinates_all_kernel!(work, f, @Const(lows), @Const(bases),
                                         @Const(spacings), nodes, ::Val{D}, ::Val{G},
                                         ::Val{C}, ::Val{NV}) where {D,G,C,NV}
    I = @index(Global, NTuple)                     # (i1..iD, block)
    b = I[D + 1]
    lo, B, h = lows[b], bases[b], spacings[b]
    x = ntuple(d -> nodeposition(lo[d], h, B[d], I[d], C[d], nodes), Val(D))
    vals = f(x)
    idx = ntuple(d -> I[d] + G[d], Val(D))
    # Unrolled through `Val`, so every tuple index is a literal: a
    # runtime index into a tuple would spill it to local memory.
    ntuple(Val(NV)) do v
        work[idx..., v, b] = vals[v]
        nothing
    end
end

# The forms with the patch (M17): the kernels above, handed the block's
# patch from `block_patches` beside its corner and spacing, and passing it
# to the callback after the position. The position is formed by the same
# expression, so a callback that ignores the patch fills bit for bit what
# the form without it does.
@kernel function coordinates_patch_kernel!(work, f, @Const(lows), @Const(bases),
                                           @Const(spacings), @Const(patches), nodes,
                                           ::Val{D}, ::Val{G}, ::Val{C}) where {D,G,C}
    I = @index(Global, NTuple)                     # (i1..iD, var, block)
    v, b = I[D + 1], I[D + 2]
    lo, B, h, p = lows[b], bases[b], spacings[b], Int(patches[b])
    x = ntuple(d -> nodeposition(lo[d], h, B[d], I[d], C[d], nodes), Val(D))
    work[ntuple(d -> I[d] + G[d], Val(D))..., v, b] = f(x, p, v)
end

@kernel function coordinates_patch_all_kernel!(work, f, @Const(lows), @Const(bases),
                                               @Const(spacings), @Const(patches), nodes,
                                               ::Val{D}, ::Val{G}, ::Val{C},
                                               ::Val{NV}) where {D,G,C,NV}
    I = @index(Global, NTuple)                     # (i1..iD, block)
    b = I[D + 1]
    lo, B, h, p = lows[b], bases[b], spacings[b], Int(patches[b])
    x = ntuple(d -> nodeposition(lo[d], h, B[d], I[d], C[d], nodes), Val(D))
    vals = f(x, p)
    idx = ntuple(d -> I[d] + G[d], Val(D))
    ntuple(Val(NV)) do v
        work[idx..., v, b] = vals[v]
        nothing
    end
end

"""
    fill_by_coordinates!(f, fs::FieldSet)
    fill_by_coordinates!(AllVariables(f), fs::FieldSet)
    fill_by_coordinates!(WithPatch(f), fs::FieldSet)
    fill_by_coordinates!(WithPatch(AllVariables(f)), fs::FieldSet)

Set every **own** point of every block from the callback
`f(x, v) -> value`, where `x` is that point's position — a cell center,
a face center, a vertex, an element's Gauss–Lobatto node, whatever this
field set's centering says (an
`NTuple{D}` in the [`floattype`](@ref) of its element type, see
[`coordinates`](@ref)) — and
`v` the variable index — both face planes of a vertex-like dimension
included, every copy of a shared point at one position bit for bit, so
that every copy gets the same value. The ghosts are left untouched: they
are filled by the ghost exchange (M2).

`f` is called once per point from a KernelAbstractions kernel, so it runs
concurrently across blocks (M5) and must be a pure function of its
arguments. The tree is not consulted: the kernel gets the geometry as
the plain per-block arrays [`block_lows`](@ref), [`block_bases`](@ref)
and [`block_spacings`](@ref), which is what makes it a device kernel
(M6), and forms each position through
[`nodeposition`](@ref TreeAMR.nodeposition).

Wrapping the callback in [`AllVariables`](@ref) selects the second form:
`f(x) -> vals` is then called **once per point** and returns all
`fs.nvars` values as a tuple, which is what a state that is only
definable as a whole needs. The two forms fill a field set with
bit-for-bit the same numbers — the position is formed by the same
expression, on the same corner and spacing, in the same order — so
switching between them is not a numerical change. The tuple's length is
checked once on the host, at the first owned point of block 1, before
anything is launched.

Wrapping either in [`WithPatch`](@ref) hands the callback the point's
patch (M17) after the position, `f(x, p, v)` or `f(x, p) -> vals`, which
a forest of patches with overlapping boxes needs to tell the
application's maps apart.

!!! note "Callbacks on a device"
    The callback becomes a kernel argument, so everything it closes over
    must be `isbits`. A captured `Type` is the usual trip: write
    `oftype(x[1], 2)` rather than closing over `T` and calling `T(2)`.
    The same rule covers captured arrays (pass a device array, or index
    the one the callback is already given) and any mutable state, which
    the purity requirement rules out anyway.
"""
function fill_by_coordinates!(f, fs::FieldSet{T,D}) where {T,D}
    forest = fs.forest
    backend = get_backend(fs.work)
    # The geometry is built on the host and moved to wherever the kernel
    # runs. This is a setup-frequency call (initial data, and one pass of
    # `adapt_to_initial_data!`), not part of the per-evaluation path, so
    # the upload is not worth caching.
    lows = todevice(backend, block_lows(forest, floattype(T)))
    bases = todevice(backend, block_bases(forest))
    spacings = todevice(backend, block_spacings(forest, floattype(T)))
    with_nodes(backend, floattype(T), fs.P) do nodes
        launch_by_owner!(coordinates_kernel!, backend, fs.work, f, lows, bases,
                         spacings, nodes, Val(D), Val(fs.G), Val(staggers(fs));
                         ndrange=(ownextents(fs)..., fs.nvars, nblocks(fs)))
    end
    synchronize(backend)
    return fs
end

function fill_by_coordinates!(w::AllVariables, fs::FieldSet{T,D}) where {T,D}
    forest = fs.forest
    backend = get_backend(fs.work)
    # A rank without blocks has no point to check the callback at, and
    # nothing to fill.
    nblocks(fs) == 0 && return fs
    check_allvariables(w.f(allvariables_sample(fs)), fs, "fill callback")
    lows = todevice(backend, block_lows(forest, floattype(T)))
    bases = todevice(backend, block_bases(forest))
    spacings = todevice(backend, block_spacings(forest, floattype(T)))
    with_nodes(backend, floattype(T), fs.P) do nodes
        launch_by_owner!(coordinates_all_kernel!, backend, fs.work, w.f, lows, bases,
                         spacings, nodes, Val(D), Val(fs.G), Val(staggers(fs)),
                         Val(fs.nvars); ndrange=(ownextents(fs)..., nblocks(fs)))
    end
    synchronize(backend)
    return fs
end

function fill_by_coordinates!(w::WithPatch, fs::FieldSet{T,D}) where {T,D}
    forest = fs.forest
    backend = get_backend(fs.work)
    lows = todevice(backend, block_lows(forest, floattype(T)))
    bases = todevice(backend, block_bases(forest))
    spacings = todevice(backend, block_spacings(forest, floattype(T)))
    patches = todevice(backend, block_patches(forest))
    with_nodes(backend, floattype(T), fs.P) do nodes
        launch_by_owner!(coordinates_patch_kernel!, backend, fs.work, w.f, lows, bases,
                         spacings, patches, nodes, Val(D), Val(fs.G), Val(staggers(fs));
                         ndrange=(ownextents(fs)..., fs.nvars, nblocks(fs)))
    end
    synchronize(backend)
    return fs
end

function fill_by_coordinates!(w::WithPatch{<:AllVariables}, fs::FieldSet{T,D}) where {T,D}
    forest = fs.forest
    backend = get_backend(fs.work)
    nblocks(fs) == 0 && return fs
    f = w.f.f
    check_allvariables(f(allvariables_sample(fs), allvariables_sample_patch(fs)), fs,
                       "fill callback")
    lows = todevice(backend, block_lows(forest, floattype(T)))
    bases = todevice(backend, block_bases(forest))
    spacings = todevice(backend, block_spacings(forest, floattype(T)))
    patches = todevice(backend, block_patches(forest))
    with_nodes(backend, floattype(T), fs.P) do nodes
        launch_by_owner!(coordinates_patch_all_kernel!, backend, fs.work, f, lows, bases,
                         spacings, patches, nodes, Val(D), Val(fs.G), Val(staggers(fs)),
                         Val(fs.nvars); ndrange=(ownextents(fs)..., nblocks(fs)))
    end
    synchronize(backend)
    return fs
end

@kernel function zero_kernel!(work)
    I = @index(Global, NTuple)
    work[I...] = zero(eltype(work))
end

# Zeroing fresh block storage through a kernel rather than `fill!` is
# not about speed: on a multi-socket node it is the *first touch* that
# decides which NUMA domain each page lands in, and a serial `fill!`
# would park the whole array on whichever domain the driver thread sits
# on. `work` is block-shaped (last axis the block), and the launch is by
# owner, so each block's pages land on the domain of the thread that
# will compute on it — which is what makes first-touch placement
# domain-local without `numactl` (`CODE.md`, "What one process loses").
function zerofill!(work, backend)
    launch_by_owner!(zero_kernel!, backend, work; ndrange=size(work), whole=false)
    synchronize(backend)
    return work
end
