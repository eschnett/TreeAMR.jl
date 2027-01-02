# Unifying a set without its ghost fill: stage 0 alone (M22).
#
# A set with a vertex-like dimension owns both face planes of its blocks
# ("Closed blocks" in CODE.md), so a point on a block face has a copy on
# every block that holds it, and stage 0 of the fill gives every secondary
# copy its primary's value: a copy from a block of its own level, the
# set's restriction from a finer one (M22 rule 1). A flux computed on
# every block's own range is such a set without ghosts, and stage 0 is
# all it needs: at a coarse-fine face the coarse copy of a face value
# takes the restriction of the fine ones — injection along the stagger,
# the exact two-cell average across it — which is what conservation
# needs ("Conservation at coarse-fine faces" in CODE.md), and at a
# same-level face the two copies become one number. `UnifySchedule`
# holds that stage alone, with the restriction the geometry fixes.

"""
    UnifySchedule{T,D,R}

Stage 0 of a fill alone, for a field set with a vertex-like dimension,
replayed by [`unify!`](@ref): every secondary copy of a shared point
takes its primary's value (M22, "Closed blocks" in `CODE.md`).

    s = UnifySchedule(flux)                # rebuilt when the tree changes
    unify!(flux, s)

    UnifySchedule(group::SetGroup)         # one per member (M25)

The second form builds a tuple of schedules, one per member of a
[`SetGroup`](@ref), whose glue layout the group checks and whose stage A,
the mean of a kinked glue's copies, the group plans over all its members.

What a conservative right-hand side needs between computing its fluxes
and applying their divergence: at a coarse-fine face the coarse copy of
a face value becomes the restriction of the fine ones — injection along
the face's normal, the exact average over the `2^(D-1)` fine faces it
covers across it — so the flux a coarse cell sees there is the
area-weighted sum of the fine fluxes, and the scheme conserves to
roundoff under a global time step. At a same-level face the two blocks'
copies, which computed the same flux, become the same number, so
conservation there is exact; and on an edge-centered set every block
around an edge holds one value, a diagonal finer block's included, which
constrained transport needs for a face shared by two coarse blocks to
evolve as one.

Unlike a [`GhostSchedule`](@ref) it takes no [`Operators`](@ref): the
restriction is not interpolation, and there is no order to choose. A
`GhostSchedule` holds the same stage built with its operators'
restriction, and [`unify!`](@ref) takes either. The set needs no ghosts,
and nothing outside a block's own range is read or written.

Over a forest with reflecting faces it also holds stage P, which projects
a reflecting wall plane onto each variable's parity and has no transfer
for a piece whose variables are all even there; so it serves only sets
with the parities of the set it was built from, which `unify!` checks.
Before M22 step 4 one interface schedule served every set of the same
layout.

A cell-centered set has no shared point and is refused, and so is an
element set (P > 0), whose conservative scheme needs mortar fluxes; a
forest with what a later step of M22 rebuilds is refused as
`GhostSchedule` refuses it, and so is a layout a glue's axis map does
not carry: an edge or a face set across a glue that exchanges its axes,
interpolated or not, whose component along one logical axis the glue
carries onto another set; and a set that copies across its glues and is
vertex-like along both glued dimensions at a patch corner, as on a cubed
sphere, whose points on the corner line are shared by three or more
patches that stage 0 does not join. Building it is collective over a distributed
forest, and the schedule is tied to the forest's leaves and to the set's
layout as they were: `unify!` refuses a stale or mismatched one.
"""
struct UnifySchedule{T,D,R,BK<:Backend,GRP<:TransferGroup{<:Any,D},ST<:ExchangeStage{GRP}}
    forest::Forest{D,R}
    generation::Int                              # forest generation it was built for
    G::NTuple{D,Int}                             # ghost width it was built for
    centering::NTuple{D,Symbol}                  # centering it was built for
    backend::BK
    unify::Vector{GRP}                           # stage 0's local groups
    stages::Vector{ST}                           # stage 0, one stage
    stateunify::Vector{ST}                       # stage 0 on a state, for `unify!`
    selfimage::Vector{GRP}                       # stage P (M22), local
    stateselfimage::Vector{GRP}                  # stage P on a state
    parities::Vector{NTuple{D,Parity}}           # stage P's parities; empty: none
    axis::Any                                    # stage P's axis points, or `nothing`
    means::Any                                   # stage A (M22), or `nothing`
end

isstale(s::UnifySchedule) = generation(s.forest) != s.generation

# A group's members (M25), one schedule each, as `GhostSchedule(group,
# operators)` builds them: the glue layout is the group's question, stage A
# the group's plan, and the action the group's with the member's number.
UnifySchedule(group::SetGroup) =
    ntuple(m -> UnifySchedule(group.sets[m]; grouped=true,
                              action=hash(m, actionhash(group))), length(group))

function UnifySchedule(fs::FieldSet{T,D}; grouped::Bool=false,
                       action::UInt=actionhash(fs)) where {T,D}
    forest = fs.forest
    N = forest.N
    # The weights are in the real type `W`, the buffers in `T` (M28).
    W = floattype(T)
    ghosts = fs.G
    stags = staggers(fs)
    backend = get_backend(fs.work)
    # Collective over a distributed forest (M7), as `GhostSchedule` is.
    collective_checks(forest, "UnifySchedule") do
        # Before the stagger test, which an element set, cell-like in
        # every dimension, would fail with the wrong reason.
        fs.P == 0 || throw(ArgumentError(
            "an element-centered field set (P = $(fs.P)) has no unify schedule: across " *
            "a coarse-fine face a conservative element scheme needs mortar fluxes, the " *
            "coarse face's flux the integral of the fine faces' polynomials, not a " *
            "restriction of stored values onto one plane, and this schedule builds " *
            "none. The ghost fill's compatible restriction (`Operators(family = " *
            "ElementLocal)`) is what keeps a summation-by-parts scheme's energy " *
            "invariant across the face."))
        any(==(1), stags) || throw(ArgumentError(
            "a cell-centered field set has no shared point to unify: the fixup replaces " *
            "the values lying *on* a block's boundary face, and a cell-centered field " *
            "has none — its values sit half a cell in from every face. Build it over " *
            "the field set that holds the face quantity, whose centering is vertex-like " *
            "in the face dimension (`facecentered($D, d)`), not over the cell-centered " *
            "state."))
        # Stage 0 copies across a glue through its axis map, as the fill
        # does, and stage A averages a glued face's copies: the layout
        # `GhostSchedule` refuses is refused here too, and so is a patch
        # corner's line, whose copies stage 0 reaches one glue at a time.
        # There is no ghost region to refuse, and a set interpolated across
        # its glues averages the line's copies in stage A.
        interpolated = interpolates(forest, fs.glue)
        grouped || check_glue_layout(forest.conn, ghosts, fs.centering, stags;
                                     interpolated=interpolated)
        interpolated || check_patch_corners(forest.conn, N, ghosts, stags, 0;
                                            regions=false)
        return nothing, layouthash(ghosts, fs.centering, T, nameof(typeof(backend)),
                                   action)
    end
    # This rank's blocks, in global leaf indices, as in `GhostSchedule`.
    owned = blockrange(forest)
    offset = first(owned) - 1
    nb = length(owned)

    # Threaded over blocks and merged in chunk order, so the schedule is
    # a function of the tree alone — the same argument as in
    # `GhostSchedule`, and the same bit-identity obligation.
    # Across a glue the set is interpolated at, no copy (M22 step 8).
    across = !interpolates(forest, fs.glue)
    chunks = threadchunks(nb)
    perpairs = [TransferPairs{D}() for _ in chunks]
    memos = [UnifyMemo{D}() for _ in chunks]
    threaded_chunks(nb) do c, range
        for b in range
            unify_sources!(perpairs[c], forest, stags, offset + b; acrossglue=across,
                           memo=memos[c])
        end
    end
    pairs = TransferPairs{D}()
    for c in eachindex(chunks)
        merge_pairs!(pairs, perpairs[c])
    end
    # The three classes of a distributed forest (M7), as in `GhostSchedule`.
    received = split_received!(pairs, owned, nleaves(forest))
    sent = sent_transfers(forest, owned) do into, j
        unify_sources!(into, forest, stags, j; acrossglue=across)
    end

    # The restriction the geometry fixes: injection along a vertex-like
    # dimension, the exact two-cell average, order 2, along a cell-like one.
    build(key) = ntuple(d -> unify_stencil(floattype(T), N, ghosts[d], stags[d], key, d, 2,
                                           UNBOUNDED), D)
    # Stage P's groups take the parity projection's column, and a transfer
    # across a rotating seam the turn's (M12), each the catalogue's column
    # of its map pair (M25); every other is a plain copy or restriction.
    catalogue = map_catalogue(forest)
    mapcolof(key) = mapindex(catalogue, key_mappair(forest, key))
    axesof(key) = group_axes(forest, key)
    bounded(key) = UNBOUNDED
    stageof(key) = UNIFY_TAG
    GRP = grouptype(backend, W, Val(D))
    unify, _, _ = local_groups(GRP, W, Val(D), backend, pairs, build, mapcolof, axesof,
                               bounded, stageof)
    ST = stagetype(backend, T, Val(D))
    stages = build_stages(ST, W, backend, [UNIFY_TAG], tag -> unify, bystage(stageof, sent),
                          bystage(stageof, received), build, mapcolof, forest;
                          required=[UNIFY_TAG], axesof=axesof, bounded=bounded)
    stateunify = state_unify_stages(ST, GRP, W, backend, forest, owned, ghosts, pairs, sent,
                                    received, build, mapcolof, axesof, bounded, stageof)
    # Stage P (M22): a reflecting wall plane projected onto each variable's
    # parity, at the primaries, before stage 0; a flux normal to the wall
    # is odd there, and becomes zero.
    ppairs = TransferPairs{D}()
    parities = stage_p_parities(fs)
    for b in 1:nb
        selfimage_sources!(ppairs, forest, stags, offset + b, b, parities;
                           acrossglue=across)
    end
    selfimage = selfimage_groups(GRP, W, Val(D), backend, ppairs, build, mapcolof, axesof)
    stateselfimage = selfimage_groups(GRP, W, Val(D), backend, ppairs, build, mapcolof,
                                      axesof; ghosts=ghosts)
    # And on a rotating seam's axis (M22 rule 3).
    axis = hasrotating(forest) ?
           Base.inferencebarrier(axis_points)(forest, ghosts, stags, backend) :
           patch_turn(forest) !== nothing ?
           Base.inferencebarrier(patch_axis_points)(forest, ghosts, stags, backend;
                                                    acrossglue=across) : nothing
    # And stage A on a glue the set is interpolated at (M22 rule 4).
    means = across || !ispatched(forest) ? nothing : grouped ? GROUP_STAGE_A :
            Base.inferencebarrier(glue_means)(forest, ghosts, stags, backend)
    return UnifySchedule{T,D,floattype(forest),typeof(backend),GRP,ST}(
        forest, generation(forest), ghosts, fs.centering, backend, unify, stages,
        stateunify, selfimage, stateselfimage, parities, axis, means)
end

function Base.show(io::IO, s::UnifySchedule{T,D}) where {T,D}
    bykind(kind) = sum(g -> g.kind === kind ? ntransfers(g) : 0, s.unify; init=0)
    print(io, "UnifySchedule{", T, ",", D, "}(", bykind(:copy), " copies, ",
          bykind(:restrict), " restrictions", messages_summary(s.stages), ")")
end

# Checking that a state is unified, without a second state vector.
#
# Every state an application stores is unified at all times ("Copies in a
# state" under "Closed blocks" in CODE.md), and the check of that rule is
# `isequal(v, unify!(copy(v), fs, schedule))`, which takes a second state
# vector — on a device, where the state is most of the memory, more than a
# production run can spare. What `unify!` writes lies on the face planes
# of the vertex-like dimensions alone (stage A's copies at a glue, stage
# P's wall planes and a seam's axis, stage 0's secondaries), so the check
# saves those planes into buffers kept with the set, unifies the state in
# place, compares the planes with what it saved, and writes them back. The
# state comes back bit for bit, and the answer is the one `isequal` gives,
# since the planes are everything `unify!` can change.

"""
    isunified(v::AbstractVector, fs::FieldSet, schedule) -> Bool
    isunified(v::AbstractVector, sets::Tuple, schedules::Tuple) -> Bool
    isunified(v::AbstractVector, pair::RotationPair, (schedule_a, schedule_b)) -> Bool
    isunified(v::AbstractVector, group::SetGroup, schedules::Tuple) -> Bool

Whether the state-shaped vector `v` is unified: whether every copy of a
shared point holds the value [`unify!`](@ref) gives it, bit for bit (M22,
"Copies in a state" under "Closed blocks" in `CODE.md`). It is
`isequal(v, unify!(copy(v), fs, schedule))` without the copy, and agrees
with it entry for entry: a `-0.0` where `unify!` writes `+0.0` is not
unified, and two `NaN` copies are. The schedules are those `unify!`
takes, a [`GhostSchedule`](@ref) or a [`UnifySchedule`](@ref) per set.

Every state an application stores is unified at all times, which every
right-hand side keeps by ending with `unify!(du, …)` and every other
writer of the state by unifying after it writes; this is the read-only
check of that rule, cheap enough for a production run to make at every
chunk. It saves the face planes of `v`'s vertex-like dimensions, the
only points `unify!` writes, into buffers kept with the set, unifies `v`
in place, compares, and writes the planes back, so `v` is left as it was
bit for bit, and nothing but those buffers is allocated: no second state
vector. `v` must not be read or written by anyone else meanwhile.

A prescribed wall's values (`CellBoundary(g; wall = :prescribed)`) are
the hook's, which `unify!` does not write and this does not check. The
call is collective over a distributed forest, as `unify!` is, and every
rank gets the same answer. See also [`unified_deviation`](@ref).
"""
isunified(v::AbstractVector, x, schedules) = unified_check(v, x, schedules)[1] == 0

"""
    unified_deviation(v::AbstractVector, fs::FieldSet, schedule)
    unified_deviation(v::AbstractVector, sets::Tuple, schedules::Tuple)
    unified_deviation(v::AbstractVector, pair::RotationPair, (schedule_a, schedule_b))
    unified_deviation(v::AbstractVector, group::SetGroup, schedules::Tuple)

The largest `|v[i] − (U v)[i]|` over the state's entries, `U v` what
[`unify!`](@ref) makes of `v`: how far the copies of a shared point stray
from the values the fill gives them, `NaN` if one of them is a `NaN` that
its unified value is not; for a vector-valued entry `|·|` is the
Euclidean length. Zero for a unified state, and for one whose
copies differ only in the sign of a zero, which [`isunified`](@ref)
reports as not unified. Read-only, collective and allocation-free but for
the buffers it keeps, as `isunified` is, with which it shares its
implementation; a production run records it where a test asserts
`isunified`.
"""
unified_deviation(v::AbstractVector, x, schedules) = unified_check(v, x, schedules)[2]

unified_check(v::AbstractVector, fs::FieldSet, schedule) =
    unified_check(() -> unify!(v, fs, schedule), (statearray(v, fs),), (fs,))

function unified_check(v::AbstractVector, sets::Tuple{Vararg{FieldSet}}, schedules::Tuple)
    check_unify_tuple(sets, schedules)
    check_statelength(v, sets)
    arrays = ntuple(i -> statearray(stateview(v, sets, i), sets[i]), length(sets))
    return unified_check(() -> unify!(v, sets, schedules), arrays, sets)
end

function unified_check(v::AbstractVector, sets::SetsAndGroups, schedules::Tuple)
    check_unify_tuple(sets, schedules)
    flat = member_sets(sets)
    check_statelength(v, flat)
    arrays = ntuple(i -> statearray(stateview(v, flat, i), flat[i]), length(flat))
    return unified_check(() -> unify!(v, sets, schedules), arrays, flat)
end

unified_check(v::AbstractVector, pair::RotationPair, schedules::Tuple) =
    (check_pair_unify(pair, schedules); unified_check(v, pair.group, schedules))

function unified_check(v::AbstractVector, group::SetGroup, schedules::Tuple)
    sets = group.sets
    check_group_unify(group, schedules)
    check_statelength(v, sets)
    arrays = ntuple(i -> statearray(stateview(v, sets, i), sets[i]), length(sets))
    return unified_check(() -> unify!(v, group, schedules), arrays, sets)
end

# Save the shared planes of every segment, unify, compare and restore,
# whatever `apply!` throws; then combine the ranks' partials, a count of
# the entries `isequal` tells apart and the largest difference, through
# the one cross-rank site of a reduction (`combine_blocks`).
function unified_check(apply!, arrays::Tuple, sets::Tuple)
    planes = map(shared_planes, arrays, sets)
    buffers = map(plane_buffers!, sets, planes)
    foreach(save_planes!, buffers, planes)
    R = typeof(magnitude(zero(eltype(first(arrays)))))
    partial = (0, zero(R))
    try
        apply!()
        for (ps, bs) in zip(planes, buffers), (p, b) in zip(ps, bs)
            bc = Broadcast.instantiate(Broadcast.broadcasted(unified_entry, p, b))
            partial = unified_combine(partial,
                                      mapreduce(identity, unified_combine, bc;
                                                init=(0, zero(R))))
        end
    finally
        foreach(restore_planes!, planes, buffers)
    end
    fs = first(sets)
    values = nblocks(fs) == 0 ? typeof(partial)[] : [partial]
    return combine_blocks(unified_combine, (0, zero(R)), fs, values, nothing)
end

# One entry: whether the saved value `b` and the unified one `a` are told
# apart by `isequal`, and by how much.
@inline function unified_entry(a, b)
    same = isequal(a, b)
    return (same ? 0 : 1, same ? zero(magnitude(a - b)) : magnitude(a - b))
end

@inline unified_combine(x, y) = (x[1] + y[1], max(x[2], y[2]))

# The points of a state array `A` of `fs` that `unify!` may write, the face
# planes of its vertex-like dimensions, as disjoint views, one per
# dimension: along `d` the two planes `1` and `N+1`, along a vertex-like
# dimension before it the open interior `2:N` (its planes are an earlier
# view's), the whole own range along every other. Every range is a
# `StepRange`, so that the views have one type; a cell-like dimension's
# view is empty.
function shared_planes(A::AbstractArray, fs::FieldSet{T,D}) where {T,D}
    N = fs.forest.N
    c = staggers(fs)
    return ntuple(Val(D)) do d
        ranges = ntuple(Val(D)) do k
            k == d ? (c[d] == 1 ? (1:N:(N + 1)) : (1:1:0)) :
            k < d && c[k] == 1 ? (2:1:N) : (1:1:(N + c[k]))
        end
        view(A, ranges..., :, :)
    end
end

# A buffer for each of `planes`, on the state's backend, kept with the set
# and made again when the shapes change (a regrid, another set's state).
function plane_buffers!(fs::FieldSet, planes::Tuple)
    shapes = map(size, planes)
    cached = fs.planes
    cached !== nothing && cached[1] == shapes && cached[2] === typeof(planes) &&
        return cached[3]
    buffers = map(similar, planes)
    fs.planes = (shapes, typeof(planes), buffers)
    return buffers
end

save_planes!(buffers::Tuple, planes::Tuple) = foreach((b, p) -> (b .= p), buffers, planes)
restore_planes!(planes::Tuple, buffers::Tuple) = foreach((p, b) -> (p .= b), planes, buffers)
