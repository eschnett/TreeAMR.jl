# Variables as tensor components (M24): the maps TreeAMR applies exactly,
# as signed permutations of the Cartesian axes, the tensor types a field
# set may name its variables by, and the action of a map on them. What a
# mirror or a turn does to a component of a tensor is geometry, so a set
# that names its variables as components needs no `parity`, `rotation` or
# `halfturn`: they are derived here (see "Variables and their symmetries"
# in CODE.md).

# --- Signed permutations -----------------------------------------------------

# A map of the axes `1:3`, `P e_j = sign[j] e_{perm[j]}`: a mirror, a
# quarter or half turn, or a product of them. Index `0` of a tensor, time,
# is never moved, and neither is an axis past a mesh's `D`, since no map
# of a forest moves one. `isbits`, so that a kernel can build and apply
# one.
struct SignedPerm
    perm::NTuple{3,Int8}
    sign::NTuple{3,Int8}
end

identity_map() = SignedPerm((Int8(1), Int8(2), Int8(3)), (Int8(1), Int8(1), Int8(1)))

# The mirror through the plane normal to axis `k`.
mirror_map(k::Integer) =
    SignedPerm((Int8(1), Int8(2), Int8(3)), ntuple(j -> j == k ? Int8(-1) : Int8(1), 3))

# The quarter turn in the plane `(k1, k2)`, `e_k1 → e_k2` and `e_k2 → −e_k1`:
# the sense of a brick's `rotating = (k1, k2)` and of a forest of patches'
# turn in the plane of mirror labels `(k1, k2)`.
@inline quarter_turn(k1::Integer, k2::Integer) =
    SignedPerm(ntuple(j -> j == k1 ? Int8(k2) : j == k2 ? Int8(k1) : Int8(j), 3),
               ntuple(j -> j == k2 ? Int8(-1) : Int8(1), 3))

# The half turn in the plane `(k1, k2)`, which negates both axes.
half_turn(k1::Integer, k2::Integer) =
    SignedPerm((Int8(1), Int8(2), Int8(3)),
               ntuple(j -> j == k1 || j == k2 ? Int8(-1) : Int8(1), 3))

# `(A ∘ B) e_j = A(B e_j)`.
@inline Base.:∘(A::SignedPerm, B::SignedPerm) =
    SignedPerm(ntuple(j -> A.perm[B.perm[j]], 3),
               ntuple(j -> Int8(B.sign[j] * A.sign[B.perm[j]]), 3))

Base.inv(P::SignedPerm) =
    SignedPerm(ntuple(i -> Int8(findfirst(==(i), P.perm)), 3),
               ntuple(i -> P.sign[findfirst(==(i), P.perm)], 3))

# The map of a fold (M12, M21): the mirrors of the axes (on a forest of
# patches the mirror labels) set in `mask`, then `turn` quarter turns in
# the plane `(k1, k2)`. A plane `(0, 0)` has no turn. What the folded
# point and its value, and the derivatives at it, are carried back by.
@inline function fold_map(mask::Integer, turn::Integer, plane::NTuple{2,<:Integer})
    P = SignedPerm((Int8(1), Int8(2), Int8(3)),
                   ntuple(j -> (mask >> (j - 1)) & 1 == 1 ? Int8(-1) : Int8(1), 3))
    turn == 0 && return P
    Q = quarter_turn(plane[1], plane[2])
    for _ in 1:turn
        P = Q ∘ P
    end
    return P
end

# The index a component's index `i` reads at the image under `P`, and its
# sign: `(P T)_i = sign[j] T_j` with `perm[j] = i`. Index `0` stays.
@inline function index_action(P::SignedPerm, i::Integer)
    i == 0 && return 0, 1
    for j in 1:3
        P.perm[j] == i && return j, Int(P.sign[j])
    end
    return Int(i), 1
end

# A derivative's multi-index `m` (orders along axes `1:D`) at a point `P`
# carried onto, as a symmetric covariant tuple of indices: `∂_m u` at the
# image is `σ ∂_{m′}` of the turned variables at the point, with
# `m′[j] = m[perm[j]]` and `σ` the product of the signs, each once per
# order. Every map of a forest keeps the axes `1:D` among themselves.
@inline function multiindex_action(P::SignedPerm, m::NTuple{D,<:Integer}) where {D}
    m′ = ntuple(j -> m[P.perm[j]], Val(D))
    flips = 0
    for j in 1:D
        P.sign[j] < 0 && (flips += m[P.perm[j]])
    end
    return m′, isodd(flips) ? -1 : 1
end

# --- Tensor types --------------------------------------------------------------

"""
    TensorField(name::Symbol, rank::Integer;
                symmetric = (), antisymmetric = (), basis = :cartesian)

A field with a tensor type: a rank, the groups of index positions under
which it is symmetric or antisymmetric, and the basis its components are
taken in (M24; "Variables and their symmetries" in `CODE.md`). A field
set declares each of its variables as one of its components,
`FieldSet(…; components = [ρ[], S[1], …])`, and TreeAMR derives from
them what every mirror and turn of the forest does to each variable,
which `parity`, `rotation` and `halfturn` would otherwise declare by
hand.

A group is a tuple of positions, `symmetric = (1, 2)`, or a tuple of such
tuples. Indices run over `0 … 3`, `0` being time, which no map moves; so
does an axis past the mesh's `D`. Whether an index is up or down plays
no part: every map is a signed permutation, under which both transform
alike. An axial vector is declared as the antisymmetric tensor it is
dual to, `B_{jk} = ε_{jki} B^i`, so that `B^x` is `B[2, 3]`: the stored
number is the same, and `ε`, which carries the orientation, is never
stored.

`basis` says what each index is taken along (M25): `:cartesian`, the
physical axes every patch shares, `:chart`, a patch's chart axes, or a
tuple naming one per index, for a field with indices of both kinds — a
conserved vector's flux through a chart face is `TensorField(:FS, 2;
basis = (:cartesian, :chart))`. Every map acts on the two kinds
separately: a glue turns the chart axes and not the Cartesian ones, and
a mirror at a patch's reflecting face reverses the chart dimension it is
normal to and the Cartesian axis of its label. A set with a chart index
is declared by its components alone, since its parity under a mirror
differs from patch to patch, and no `parity` can say that. An index
symmetry joins indices of one basis only.

Index a field to name a component: `ρ[]` for a scalar, `S[1]`,
`g[1, 3]`, `h[0, 1]`. A symmetric group's indices may come in any order
(`g[3, 1]` is `g[1, 3]`); an antisymmetric group's must increase, since
`B[3, 2]` is `−B[2, 3]`, which no variable can be, and `B[2, 2]` is zero.

    ρ = TensorField(:ρ, 0)
    S = TensorField(:S, 1)
    g = TensorField(:g, 2; symmetric = (1, 2))
    B = TensorField(:B, 2; antisymmetric = (1, 2))
    Φ = TensorField(:Φ, 3; symmetric = (2, 3))       # Φ_{iab}, a, b ∈ 0:3
    U = FieldSet(forest, 5; G = 2, components = [ρ[], S[1], S[2], S[3], B[2, 3]])
"""
struct TensorField
    name::Symbol
    rank::Int
    # Each group's positions, increasing, and whether it is antisymmetric.
    groups::Vector{Tuple{Bool,Vector{Int}}}
    # The basis of each index, `:cartesian` or `:chart` (M25).
    basis::Vector{Symbol}
end

function TensorField(name::Symbol, rank::Integer; symmetric=(), antisymmetric=(),
                     basis=:cartesian)
    rank >= 0 || throw(ArgumentError("a tensor's rank is at least 0, got $rank"))
    bases = index_bases(name, Int(rank), basis)
    groups = Tuple{Bool,Vector{Int}}[]
    for (anti, spec) in ((false, symmetric), (true, antisymmetric))
        for g in index_groups(spec)
            push!(groups, (anti, sort(collect(Int, g))))
        end
    end
    seen = Int[]
    for (anti, g) in groups
        length(g) >= 2 || throw(ArgumentError(
            "a symmetry group of $name names at least two index positions, got $(Tuple(g))"))
        all(p -> 1 <= p <= rank, g) || throw(ArgumentError(
            "a symmetry group of $name names positions $(Tuple(g)), but a tensor of " *
            "rank $rank has positions 1:$rank"))
        allunique(g) && isempty(intersect(seen, g)) || throw(ArgumentError(
            "the symmetry groups of $name overlap or repeat a position: each index " *
            "position belongs to one group at most"))
        allequal(bases[g]) || throw(ArgumentError(
            "the symmetry group $(Tuple(g)) of $name joins indices of two bases, " *
            "$(Tuple(bases[g])): a map acts on a chart index and a Cartesian one " *
            "differently, so the symmetry would not hold after it"))
        append!(seen, g)
    end
    sort!(groups; by=x -> x[2][1])
    return TensorField(name, Int(rank), groups, bases)
end

# The basis of each index of a rank-`rank` field, from `basis`: one symbol
# for every index, or one per index.
function index_bases(name::Symbol, rank::Int, basis)
    known(b) = b === :cartesian || b === :chart
    bases = basis isa Symbol ? fill(basis, rank) :
            basis isa Union{Tuple,AbstractVector} ? collect(basis) :
            throw(ArgumentError(
                "basis of $name must be :cartesian, :chart, or a tuple of those, one " *
                "per index; got $(repr(basis))"))
    length(bases) == rank || throw(ArgumentError(
        "basis of $name names $(length(bases)) indices, but $name has rank $rank: " *
        "give one symbol for every index, or one per index"))
    for b in bases
        known(b) || throw(ArgumentError(
            "basis $(repr(b)) of $name is not accepted: an index is taken along the " *
            "Cartesian axes every patch shares, `:cartesian`, or along a patch's chart " *
            "axes, `:chart`"))
    end
    return Vector{Symbol}(bases)
end

# Whether a field or a component has an index in a patch's chart basis.
ischart(f::TensorField) = :chart in f.basis

# One group, `(1, 2)`, or several, `((1, 2), (3, 4))`.
index_groups(spec::Tuple{}) = ()
index_groups(spec::Tuple{Vararg{Integer}}) = (spec,)
index_groups(spec::Tuple{Vararg{Tuple}}) = spec
index_groups(spec) = throw(ArgumentError(
    "a symmetry group is a tuple of index positions, or a tuple of such tuples; " *
    "got $(repr(spec))"))

Base.:(==)(a::TensorField, b::TensorField) =
    a.name === b.name && a.rank == b.rank && a.groups == b.groups && a.basis === b.basis
Base.hash(f::TensorField, h::UInt) = hash((f.name, f.rank, f.groups, f.basis), h)

function Base.show(io::IO, f::TensorField)
    keywords = String[]
    for (anti, name) in ((false, "symmetric"), (true, "antisymmetric"))
        gs = [Tuple(g) for (a, g) in f.groups if a == anti]
        isempty(gs) || push!(keywords, "$name = $(length(gs) == 1 ? gs[1] : Tuple(gs))")
    end
    if any(!=(:cartesian), f.basis)
        push!(keywords, allequal(f.basis) ? "basis = :$(f.basis[1])" :
                        "basis = $(Tuple(f.basis))")
    end
    print(io, "TensorField(:", f.name, ", ", f.rank,
          isempty(keywords) ? "" : "; " * join(keywords, ", "), ")")
end

# A component of a field: its index tuple, canonical (a symmetric group
# sorted, an antisymmetric one increasing).
struct TensorComponent
    field::TensorField
    indices::Vector{Int}
end

Base.:(==)(a::TensorComponent, b::TensorComponent) =
    a.field == b.field && a.indices == b.indices
Base.hash(c::TensorComponent, h::UInt) = hash((c.field, c.indices), h)

Base.show(io::IO, c::TensorComponent) =
    print(io, c.field.name, "[", join(c.indices, ", "), "]")

function Base.getindex(f::TensorField, i::Integer...)
    length(i) == f.rank || throw(ArgumentError(
        "$(f.name) has rank $(f.rank), so a component names $(f.rank) indices; got " *
        "$(f.name)$(collect(i))"))
    all(x -> 0 <= x <= 3, i) || throw(ArgumentError(
        "an index of $(f.name)$(collect(i)) is outside 0:3: index 0 is time and 1:3 " *
        "the spatial axes"))
    idx = collect(Int, i)
    c, s = canonical(f, idx)
    s == 0 && throw(ArgumentError(
        "$(f.name)$idx repeats an index of an antisymmetric group, so it is " *
        "identically zero and is not a variable"))
    all(((anti, g),) -> !anti || issorted(idx[g]), f.groups) || throw(ArgumentError(
        "$(f.name)$idx is $(s < 0 ? "minus " : "")$c: an antisymmetric group's " *
        "indices must increase, since a variable holds a component, not its negative"))
    return c
end

# A component brought to canonical order, and the sign that took: `0` for
# a repeated index in an antisymmetric group.
function canonical(f::TensorField, idx::Vector{Int})
    idx = copy(idx)
    s = 1
    for (anti, g) in f.groups
        vals = idx[g]
        if anti
            allunique(vals) || return TensorComponent(f, idx), 0
            isodd(count_inversions(vals)) && (s = -s)
        end
        idx[g] = sort(vals)
    end
    return TensorComponent(f, idx), s
end

count_inversions(v) = count(((a, b),) -> a < b && v[a] > v[b],
                            ((a, b) for a in eachindex(v), b in eachindex(v)))

ischart(c::TensorComponent) = ischart(c.field)

# The component a variable holding `c` reads at the point a map carries
# onto its own, and the sign: the value of `c` at `P p` is `sign` times
# the value of the result at `p`. A `SignedPerm` acts on every index; a
# map pair (M25) acts on a chart index by its chart part and on a
# Cartesian one by its Cartesian part (`maps.jl`).
act(P::SignedPerm, c::TensorComponent) = act_by(b -> P, c)

function act_by(mapof, c::TensorComponent)
    s = 1
    idx = map(eachindex(c.indices)) do n
        j, σ = index_action(mapof(c.field.basis[n]), c.indices[n])
        s *= σ
        return j
    end
    c′, t = canonical(c.field, idx)
    return c′, s * t
end

# The action of `P` on the variables `components`: for each, the variable
# of `into` it reads and the sign. Refused where an image is not among
# `into`, naming `what` the map is.
function variable_action(components::AbstractVector{TensorComponent},
                         P;
                         into::AbstractVector{TensorComponent}=components,
                         what::AbstractString="the map")
    where_ = Dict(c => v for (v, c) in enumerate(into))
    src = Vector{Int}(undef, length(components))
    sign = Vector{Int}(undef, length(components))
    for (v, c) in enumerate(components)
        c′, s = act(P, c)
        w = get(where_, c′, 0)
        w == 0 && throw(ArgumentError(
            "variable $v, $c, is carried by $what onto $(s < 0 ? "minus " : "")$c′, " *
            "which the field set does not hold: the variables of a set must be closed " *
            "under every map of its forest, so add $c′ to it"))
        src[v], sign[v] = w, s
    end
    return src, sign
end

# --- From components to the generator actions -----------------------------------

# Validate a `components` declaration: one canonical component per
# variable, none twice.
function components_of(components, nvars::Int)
    components === nothing && return nothing
    (components isa AbstractVector || components isa Tuple) || throw(ArgumentError(
        "components must be a vector or tuple with one TensorComponent per variable, " *
        "got a $(typeof(components))"))
    length(components) == nvars || throw(ArgumentError(
        "components must have one entry per variable: got $(length(components)) for " *
        "nvars = $nvars"))
    cs = map(collect(components)) do c
        c isa TensorComponent || throw(ArgumentError(
            "each components entry must be a component of a TensorField, such as " *
            "S[1]; got $(repr(c))"))
        return c
    end
    for v in eachindex(cs), w in 1:(v - 1)
        cs[v] == cs[w] && throw(ArgumentError(
            "variables $w and $v are both $(cs[v]): a component is stored once"))
    end
    return Vector{TensorComponent}(cs)
end

# The quarter turn and the half turn a forest applies, as Cartesian maps,
# `nothing` for none: a brick's seam, or a forest of patches' turn, whose
# plane is named by mirror labels, which are Cartesian axes.
function forest_turns(forest::Forest)
    pt = patch_turn(forest)
    if pt !== nothing
        (k1, k2), half = pt
        return half ? (nothing, half_turn(k1, k2)) : (quarter_turn(k1, k2), nothing)
    end
    q = rotating_dims(forest)
    h = halfturn_dims(forest)
    return (q === nothing ? nothing : quarter_turn(q...),
            h === nothing ? nothing : half_turn(h...))
end

# The parity, rotation and half-turn maps a set of `components` has, as a
# keyword declaration would give them: the parity under the mirror of every
# axis `1:D`; the quarter turn's map where the forest has one, into the set
# itself where its layout turns into itself (`symmetric`) and, where it
# does not, into the partner of a `RotationPair`, whose variable `v` is
# then the image of this one's (checked by the pair); the half turn's map
# where the forest has one.
function derived_declarations(cs::Vector{TensorComponent}, forest::Forest{D},
                              symmetric::Bool) where {D}
    parity = map(cs) do c
        ntuple(k -> act(mirror_map(k), c)[2] < 0 ? OddParity : EvenParity, D)
    end
    Q, H = forest_turns(forest)
    rotation = Q === nothing ? nothing :
               symmetric ? signed_vector(variable_action(cs, Q; what="the quarter turn")) :
               [act(Q, c)[2] * v for (v, c) in enumerate(cs)]
    halfturn = H === nothing ? nothing :
               signed_vector(variable_action(cs, H; what="the half turn"))
    return parity, rotation, halfturn
end

signed_vector((src, sign)) = src .* sign

# Where a keyword declaration is given beside the components, it must say
# what they say. `NoParity` is the keyword's way of saying nothing, in a
# dimension without a mirror, so it agrees with anything.
function check_agreement(given, derived, name::AbstractString, cs, maps)
    (given === nothing || derived === nothing) && return nothing
    for v in eachindex(cs)
        g, d = given[v], derived[v]
        agree = g isa Tuple ?
                all(k -> g[k] === NoParity || g[k] === d[k], eachindex(g)) : g == d
        agree || throw(ArgumentError(
            "variable $v is declared $(cs[v]), which gives $name $(repr(d)) under " *
            "$maps, but $name says $(repr(g)): a set given both components and " *
            "$name must be given the same thing twice"))
    end
    return nothing
end
