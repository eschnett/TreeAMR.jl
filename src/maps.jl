# The maps a forest applies, and its catalogue of them (M25). Every
# transfer of the fill — a copy across a glue or a seam, a mirrored copy at
# a reflecting face, stage P's projection, a stage-0 copy, a member of
# stage A or of a seam's axis, a fold — carries a point onto a point by a
# signed permutation of the chart axes, and the variables there onto
# variables by a signed permutation of the Cartesian axes. A `MapPair` is
# the two, with the projection stage P applies on a wall plane. The forest
# lists every map pair it can apply, its catalogue; a set's or a group's
# tables hold one column per entry, and a schedule names the entry each
# transfer applies, so that what a map does to a set's variables lives
# with the set and which map a transfer applies with the schedule
# ("Variables and their symmetries" in CODE.md).

# A map pair: the signed permutation of the chart axes, of the Cartesian
# axes, and the projection on the wall planes of stage P: `proj[d]` is the
# mirror label of the wall plane normal to chart dimension `d` that is
# projected, 0 for none, so that each wall's dimension goes with its own
# label (a variable's parity under the wall is the product of its chart
# indices' under the dimension and its Cartesian indices' under the
# label). On a brick the chart axes are the Cartesian ones, the two parts
# are equal, and a wall's label is its dimension. `isbits`.
struct MapPair
    chart::SignedPerm
    cart::SignedPerm
    proj::NTuple{3,Int8}
end
MapPair(chart::SignedPerm, cart::SignedPerm) = MapPair(chart, cart, (Int8(0), Int8(0), Int8(0)))

act(m::MapPair, c::TensorComponent) = act_by(b -> b === :chart ? m.chart : m.cart, c)

isidentity(P::SignedPerm) = P == identity_map()
isprojected(m::MapPair) = any(!iszero, m.proj)
isidentity(m::MapPair) = isidentity(m.chart) && isidentity(m.cart) && !isprojected(m)

# The labels a map pair projects, as bits.
projected_labels(m::MapPair) = sum(ntuple(d -> m.proj[d] == 0 ? 0 : 1 << (m.proj[d] - 1), 3))

# A product of mirrors only: no axis moves.
isdiagonal(P::SignedPerm) = P.perm == (Int8(1), Int8(2), Int8(3))

# The mirrors of the axes whose bits are set in `mask`, as one map.
mirror_mask(mask::Integer) =
    SignedPerm((Int8(1), Int8(2), Int8(3)),
               ntuple(j -> (mask >> (j - 1)) & 1 == 1 ? Int8(-1) : Int8(1), 3))

# The axes a diagonal map reverses, as bits.
reversed_mask(P::SignedPerm) =
    sum(ntuple(j -> P.sign[j] < 0 ? 1 << (j - 1) : 0, 3))

# An axis map in the gather form of `GlueEntry` and `TransferGroup` (axis
# `a` read from axis `perm[a]`, reversed where `flip[a]`), as a signed
# permutation of three axes, the axes past `D` left alone. Used for the
# chart part of a map, whose only use is to tell maps apart: the
# catalogue's chart part is the group these generate, whatever the order
# of composition.
gather_map(perm::NTuple{D,<:Integer}, flip::NTuple{D,Bool}) where {D} =
    SignedPerm(ntuple(j -> j <= D ? Int8(perm[j]) : Int8(j), 3),
               ntuple(j -> j <= D && flip[j] ? Int8(-1) : Int8(1), 3))

# The order of the catalogue: the identity first, then by the parts.
maporder(m::MapPair) = (!isidentity(m), m.chart.perm, m.chart.sign, m.cart.perm,
                        m.cart.sign, m.proj)

# The Cartesian map of `r` quarter turns of the forest's turn — a brick's
# seam, or a forest of patches' turn in the plane of its mirror labels
# (`forest_turns`); on a half-turn forest only `r = 2` occurs, the half
# turn itself.
function turn_map(forest::Forest, r::Integer)
    r == 0 && return identity_map()
    Q, H = forest_turns(forest)
    if H !== nothing
        r == 2 || throw(ArgumentError(
            "$r quarter turns on a forest whose turn is a half turn: only 2 occurs"))
        return H
    end
    Q === nothing && throw(ArgumentError("$r quarter turns on a forest with no turn"))
    P = identity_map()
    for _ in 1:r
        P = Q ∘ P
    end
    return P
end

# A Cartesian map of the forest written as `r` quarter turns after the
# mirrors of the axes in `mask`, `turn_map(r) ∘ mirror_mask(mask)`: the
# form a keyword declaration's tables are indexed by, the mirrors by
# label. Unique, since no mirror lies in the turn's plane: two quarter
# turns are the two mirrors of the plane, which the mask never holds.
function turn_and_mirrors(forest::Forest, cart::SignedPerm)
    Q, H = forest_turns(forest)
    rs = H !== nothing ? (0, 2) : Q !== nothing ? (0, 1, 2, 3) : (0,)
    plane = H !== nothing ? reversed_mask(H) :
            Q !== nothing ? sum(ntuple(j -> Q.perm[j] != j ? 1 << (j - 1) : 0, 3)) : 0
    for r in rs
        M = inv(turn_map(forest, r)) ∘ cart
        isdiagonal(M) && reversed_mask(M) & plane == 0 && return r, reversed_mask(M)
    end
    throw(ArgumentError("the map $cart is no turn of this forest after mirrors"))
end

# The group a set of signed permutations generates.
function generated(gens)
    seen = Set{SignedPerm}((identity_map(),))
    queue = [identity_map()]
    while !isempty(queue)
        a = pop!(queue)
        for g in gens
            b = g ∘ a
            b in seen && continue
            push!(seen, b)
            push!(queue, b)
        end
    end
    return seen
end

# The catalogue: the map pairs, in order, and the index of each.
struct MapCatalogue
    maps::Vector{MapPair}
    index::Dict{MapPair,Int}
end

Base.length(c::MapCatalogue) = length(c.maps)

# The column of map pair `m`, refused, saying so, where the forest cannot
# apply it: a bug in whatever formed the pair.
function mapindex(cat::MapCatalogue, m::MapPair)
    i = get(cat.index, m, 0)
    i == 0 && error("the map pair $m is not in the forest's catalogue")
    return i
end

"""
    map_catalogue(forest) -> MapCatalogue

Every map pair the forest can apply (M25): the chart maps its glue entries
and reflecting faces generate, by the Cartesian maps its turns and
mirrors generate, and for each pair of mirror products the same with
some of one patch's wall planes that it does not mirror projected. On a brick the chart axes are the
Cartesian ones, so the two parts are equal. A superset of what the
transfers use, complete by construction: a transfer that crosses several
entries at a corner, or a mirror and a glue at once, applies a product of
generators. The identity is first; a forest with no symmetry and identity
glues has nothing else. Built once per forest, from its connectivity,
which no regrid changes, alike on every rank.
"""
function map_catalogue(forest::Forest)
    cached = forest.state.catalogue
    cached === nothing || return cached::MapCatalogue
    cat = build_catalogue(forest)
    forest.state.catalogue = cat
    return cat
end

function build_catalogue(forest::Forest{D}) where {D}
    chartgens = SignedPerm[]
    cartgens = SignedPerm[]
    walls = Vector{Vector{Tuple{Int,Int}}}()       # (dimension, label), by patch
    Q, H = forest_turns(forest)
    if ispatched(forest)
        conn = forest.conn::Patches{D}
        for p in eachindex(conn.roots)
            own = Tuple{Int,Int}[]
            for d in 1:D, side in 1:2
                slot = glue_slot(p, d, side, D)
                e = conn.glue[slot]
                if e.patch != 0
                    push!(chartgens, gather_map(e.perm, e.flip))
                    e.turn != 0 && push!(cartgens, turn_map(forest, e.turn))
                elseif conn.kinds[slot] == ReflectingFace
                    k = Int(conn.labels[slot])
                    push!(chartgens, mirror_map(d))
                    push!(cartgens, mirror_map(k))
                    (d, k) in own || push!(own, (d, k))
                end
            end
            push!(walls, own)
        end
    else
        own = Tuple{Int,Int}[]
        for (d, faces) in enumerate(reflecting_faces(forest))
            any(faces) || continue
            push!(cartgens, mirror_map(d))
            push!(own, (d, d))
        end
        Q === nothing || push!(cartgens, Q)
        H === nothing || push!(cartgens, H)
        push!(walls, own)
    end
    D <= 3 || (isempty(chartgens) && isempty(cartgens)) || throw(ArgumentError(
        "a forest of $D dimensions with mirrors, turns or glues: the maps a forest " *
        "applies are signed permutations of three axes"))
    cart = sort!(collect(generated(unique(cartgens))); by=P -> (P.perm, P.sign))
    pairs = if ispatched(forest)
        chart = sort!(collect(generated(unique(chartgens))); by=P -> (P.perm, P.sign))
        [(a, b) for a in chart for b in cart]
    else
        [(c, c) for c in cart]
    end
    maps = MapPair[MapPair(a, b) for (a, b) in pairs]
    # Stage P's projections: one patch's wall planes, a subset with one
    # plane per dimension, beside every pair of mirror products that
    # mirrors none of them, since a transfer either mirrors a wall or
    # projects on it.
    projections = Set{NTuple{3,Int8}}()
    for own in walls, bits in 1:(2^length(own) - 1)
        chosen = [own[i] for i in eachindex(own) if (bits >> (i - 1)) & 1 == 1]
        allunique(first.(chosen)) || continue
        proj = zeros(Int8, 3)
        for (d, k) in chosen
            proj[d] = k
        end
        push!(projections, Tuple(proj))
    end
    for (a, b) in pairs, p in projections
        isdiagonal(a) && isdiagonal(b) || continue
        any(d -> p[d] != 0 && (a.sign[d] < 0 || b.sign[p[d]] < 0), 1:3) && continue
        push!(maps, MapPair(a, b, p))
    end
    unique!(sort!(maps; by=maporder))
    return MapCatalogue(maps, Dict(m => i for (i, m) in enumerate(maps)))
end

# The column of a map that only a Cartesian set applies — a fold of
# `interpolate!`, of an interpolated ghost, or of a stage-A member, none of
# which a set with a chart index has — by its Cartesian part: on a brick
# the pair of equal parts, on a forest of patches the Cartesian map with
# the identity on the chart axes, which the catalogue holds by
# construction.
cartesian_column(forest::Forest, cart::SignedPerm) =
    mapindex(map_catalogue(forest),
             ispatched(forest) ? MapPair(identity_map(), cart) : MapPair(cart, cart))

# The column of `r` quarter turns after the mirrors of the labels in
# `mask` (bits), for a Cartesian set.
cartesian_column(forest::Forest, mask::Integer, r::Integer) =
    cartesian_column(forest, turn_map(forest, r) ∘ mirror_mask(mask))

"""
    MapTables

What every map of a forest's catalogue does to the variables of a set,
or of the members of a group (M25): column `c` for catalogue entry `c`.
Target variable `v` reads variable `vars[v, c]` of member `member[c]`
and multiplies it by `factors[v, c]` — a mirror's parity, a turn's sign,
stage P's `(1 + σ)/2`, each `-1`, `0` or `1`, so that the product is
exact. `member` is the set's own number, 1 for a set alone, or 0 where
the map carries the set onto no variables of its own: a schedule that
applies such a map is refused for it. `scaled[c]` says whether the
transfer multiplies at all: a map that moves only the chart axes, as a
glue does for a Cartesian set, copies, so that the sign of a zero is
what it was. `factors` and `vars` live on the set's backend, `member`
and `scaled` on the host, where the launch reads them.
"""
struct MapTables{MF<:AbstractMatrix,MV<:AbstractMatrix{Int32}}
    factors::MF
    vars::MV
    member::Vector{Int8}
    scaled::Vector{Bool}
end

# The factor table a launch of column `col` reads, and the column, or
# `nothing` and 0 for a copy.
@inline launch_factors(::Nothing, col::Integer) = nothing, 0
@inline launch_factors(t::MapTables, col::Integer) =
    t.scaled[col] ? (t.factors, Int(col)) : (nothing, 0)
