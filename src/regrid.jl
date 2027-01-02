# Regridding: flag -> complete -> rebuild -> transfer.
#
# The transfer reuses the M2 stencil machinery. A block that survives is
# copied, a newly refined block is prolongated from its parent, and a
# coarsened block is restricted from its children — which are exactly
# the `δ = 0` cases of the ghost-exchange stencils, since the target
# region is a block's own interior rather than a halo slab.

"""
    RegridFlag

What the application wants done with a block: `Refine`, `Coarsen`, or
`Keep` it as is.

Flags are requests, not commands. Refinement is completed outward to
maintain 2:1 balance, and coarsening happens only where all `2^D`
siblings ask for it *and* balance still permits — see
[`complete_marks`](@ref).
"""
@enum RegridFlag Coarsen Keep Refine

"""
    flag_blocks(f, forest) -> Vector

Build a flag vector by calling `f(b, key)` for every block this rank
stores, with `b` the local block index and `key` its [`MortonKey`](@ref)
— serially, for every leaf (see [`blockrange`](@ref)).

`f` may return either a bare [`RegridFlag`](@ref) or a
`(flag, box)` pair, where `box::NTuple{D,UnitRange{Int}}` is the
bounding box of the cells that fired, in that block's own cell indices
`1:N`. Along a vertex-like dimension, whose own points are the `N + 1`
nodes of the closed range (M22), a box built by hand from firing nodes
`lo … hi` (in `1:N+1`, as [`interiorview`](@ref) indexes them) is the
cells touching them, `max(1, lo - 1):min(N, hi)`, as
[`firing_boxes`](@ref) reports it; node `N + 1` is not a cell index, and
clamping it to `N` would recruit across one face and not the other.
Reporting a box is what makes a block a source of the
regrid buffer, so the form carries meaning beyond the flag — see
[`buffered_flags`](@ref). The two forms may be mixed within one vector.

`f` is called once per leaf, threaded over blocks (M5), so it must be a
pure function of its arguments — reading field data is fine, writing to
shared state of its own is not.

A convenience for host-side flagging; an application is free to produce
the vector any other way, which is what will let the flagging kernel run
on the device in M6 while the completion logic stays on the host.
"""
function flag_blocks(f, forest::Forest)
    owned = blockrange(forest)
    offset = first(owned) - 1
    out = Vector{Any}(undef, length(owned))
    threaded_foreach(length(owned)) do b
        out[b] = f(b, forest.leaves[offset + b])
    end
    # The element type has to come from the values, not from `f`: the
    # bare and `(flag, box)` forms may be mixed within one vector.
    return identity.(out)
end

# --- device flagging (M6) -------------------------------------------------
#
# `flag_blocks` calls the application's `f(b, key)` on the host, and a
# realistic criterion reads its block's data — which is a scalar index
# into a device array. So flagging gets a device form, split where
# `CODE.md` says it should be: the mesh does the mechanical part (a
# per-cell predicate and the min/max reduction over the cells that
# fired) and the application supplies the *verdict*, which is physics
# the mesh cannot know.
#
# The same two launches as `block_mapreduce`'s device path (see
# `state.jl`): `REDUCE_LANES` lanes per block, each striding over the
# block's cells into a private count and box, then one work item per
# block folding its lanes. One work item per block, the M6 form, was
# enough parallelism for a rare operation but sat at 5.5x against the
# RHS path's 35x on the H200 (`CODE.md`, "Parallelism") — and on the
# CPU backend it was *serial*, since an ndrange of up to 1024 items is
# one workgroup there. Every lane owns its output slots, and a count, a
# min and a max are order independent, so the result is bit-identical
# to the one-item form whatever the lane count and however the lanes
# are scheduled.
#
# Widen a running bounding box by one cell. Ordinary functions rather
# than closures written inline: `lo` and `hi` are reassigned inside the
# loop below, and a closure capturing a reassigned local boxes it, which
# on a device is a dynamic `getindex` and so does not compile at all.
# (Found on Metal; it is invisible on the CPU backend, where the box
# costs only a pointer chase.) The fold over lanes below reuses them,
# with another lane's corner in place of a cell index — the same boxing
# trap, in the same loop shape.
@inline widen_lo(lo::NTuple{D,Int32}, i::NTuple{D,<:Integer}) where {D} =
    ntuple(d -> min(lo[d], Int32(i[d])), Val(D))
@inline widen_hi(hi::NTuple{D,Int32}, i::NTuple{D,<:Integer}) where {D} =
    ntuple(d -> max(hi[d], Int32(i[d])), Val(D))

@kernel function firing_lanes_kernel!(counts, los, his, @Const(work), fires,
                                      @Const(lows), @Const(bases), @Const(spacings),
                                      nodes, ::Val{D}, ::Val{G}, ::Val{C}, ::Val{N},
                                      ::Val{W}) where {D,G,C,N,W}
    g = @index(Global)
    b, l = divrem(g - 1, W) .+ 1
    # `x0`, not `lo`: `lo` is the firing box below.
    x0, B, h = lows[b], bases[b], spacings[b]
    # Every own point: `N + 1` along a vertex-like dimension, its closed
    # range (M22), so that a point on a face fires in every block holding
    # it.
    cells = CartesianIndices(ntuple(d -> N + C[d], Val(D)))

    n = 0
    lo = ntuple(_ -> Int32(N + 2), Val(D))
    hi = ntuple(_ -> Int32(0), Val(D))
    for k in l:W:length(cells)
        c = Tuple(cells[k])
        i = ntuple(d -> c[d], Val(D))                  # own index, 1:N+c
        idx = ntuple(d -> i[d] + G[d], Val(D))         # stored index
        # The same expression `coordinates` forms, per centering.
        x = ntuple(d -> nodeposition(x0[d], h, B[d], i[d], C[d], nodes), Val(D))
        if fires(work, idx, b, x)
            n += 1
            lo = widen_lo(lo, i)
            hi = widen_hi(hi, i)
        end
    end
    counts[l, b] = Int32(n)
    los[l, b] = lo
    his[l, b] = hi
end

# The kernel takes its linear index, one for each lane of each block: flat on
# a device, which would divide for a shaped one, and by block on the CPU.
lanes_ndrange(::Backend, W, n) = W * n
lanes_ndrange(::CPU, W, n) = (W, n)

@kernel function firing_fold_kernel!(counts, los, his, @Const(lcounts), @Const(llos),
                                     @Const(lhis), ::Val{D}, ::Val{W}) where {D,W}
    b = @index(Global)
    n = lcounts[1, b]
    lo = llos[1, b]
    hi = lhis[1, b]
    for l in 2:W
        n += lcounts[l, b]
        lo = widen_lo(lo, llos[l, b])
        hi = widen_hi(hi, lhis[l, b])
    end
    counts[b] = n
    los[b] = lo
    his[b] = hi
end

"""
    firing_boxes(fires, fs::FieldSet) -> Vector{Tuple{Int,NTuple{D,UnitRange{Int}}}}

Per block, how many own points satisfied `fires` and the bounding box of
the cells they lie in, in that block's own cell indices `1:N`. Along a
cell-like dimension that is the box of the firing cells; along a
vertex-like one, whose points are the `N + 1` nodes of the closed range
(M22, "Closed blocks" in `CODE.md`), it is **the cells touching a firing
point**: for firing nodes `lo … hi` the cells `max(1, lo − 1) … min(N,
hi)`. That box is mirror-symmetric — the mirror image of a firing
pattern gives the mirror image of its box — and a node on a face fires
in every block holding it, so a face point flags both sides alike and
the buffer reaches across neither face more than the other. The
blocks are the ones this rank stores (see [`blockrange`](@ref)), so over
a distributed forest the result is this rank's part of the flags, which
is what [`regrid!`](@ref) takes; nothing is communicated.

`fires(work, idx, b, x) -> Bool` is evaluated at every **own** point of
every block from a kernel, so it runs on the field set's backend and
must be a pure function of its arguments. `work` is the whole working
array, `idx` the point's **stored** index (so `work[idx..., v, b]` reads
it and `Base.setindex(idx, idx[d] + 1, d)` reaches its neighbour — the
ghosts are there, so a stencil may cross a block face), `b` the block
index, and `x` its position for this field set's centering (see
[`coordinates`](@ref)).

This is the device half of regridding: the mesh does the per-cell sweep
and the min/max reduction, and the application turns the result into
flags, which is where the physics is. A criterion with a maximum
refinement level reads

```julia
flags = map(enumerate(firing_boxes(fires, fs))) do (b, (n, box))
    n == 0 && return Coarsen
    level(blockkey(fs, b)) < lmax ? (Refine, box) : (Keep, box)
end
```

and the `(flag, box)` pairs go straight to [`regrid!`](@ref), whose
buffering is driven by exactly this box (see [`buffered_flags`](@ref)).
A block where nothing fired gets the empty box `1:0` in every dimension.

[`flag_blocks`](@ref) remains the host form, for criteria that want the
tree rather than the data.

!!! note "Callbacks on a device"
    The callback becomes a kernel argument, so everything it closes over
    must be `isbits`. A captured `Type` is the usual trip: write
    `oftype(x[1], 2)` rather than closing over `T` and calling `T(2)`.
    The same rule covers captured arrays (pass a device array, or index
    the one the callback is already given) and any mutable state, which
    the purity requirement rules out anyway.
"""
function firing_boxes(fires, fs::FieldSet{T,D}) where {T,D}
    forest = fs.forest
    backend = get_backend(fs.work)
    n = nblocks(fs)
    n == 0 && return Tuple{Int,NTuple{D,UnitRange{Int}}}[]   # a rank without blocks
    W = REDUCE_LANES
    lcounts = allocate(backend, Int32, (W, n))
    llos = allocate(backend, NTuple{D,Int32}, (W, n))
    lhis = allocate(backend, NTuple{D,Int32}, (W, n))
    counts = allocate(backend, Int32, (n,))
    los = allocate(backend, NTuple{D,Int32}, (n,))
    his = allocate(backend, NTuple{D,Int32}, (n,))
    lows = todevice(backend, block_lows(forest, floattype(T)))
    bases = todevice(backend, block_bases(forest))
    spacings = todevice(backend, block_spacings(forest, floattype(T)))
    with_nodes(backend, floattype(T), fs.P) do nodes
        # `fires` is the application's, so on the CPU the lanes go in workgroups
        # that depend on neither the thread count nor the number of blocks.
        launch_by_owner!(firing_lanes_kernel!, backend, lcounts, llos, lhis, fs.work,
                         fires, lows, bases, spacings, nodes, Val(D), Val(fs.G),
                         Val(staggers(fs)), Val(forest.N), Val(W);
                         ndrange=lanes_ndrange(backend, W, n))
    end
    firing_fold_kernel!(backend)(counts, los, his, lcounts, llos, lhis, Val(D), Val(W);
                                 ndrange=n)
    synchronize(backend)

    c = staggers(fs)
    hc, hlo, hhi = tohost(counts), tohost(los), tohost(his)
    return [(Int(hc[b]), ntuple(d -> hc[b] == 0 ? (1:0) :
                                     touching_cells(Int(hlo[b][d]), Int(hhi[b][d]),
                                                    forest.N, c[d]), D))
            for b in 1:n]
end

# The cells of a block touching the firing points `lo … hi` along one
# dimension: the points themselves along a cell-like one, and along a
# vertex-like one the cells on either side of each firing node, `max(1,
# lo − 1) … min(N, hi)`, so that node `I` and its mirror image `N + 2 −
# I` give mirror-image boxes (`firing_boxes`).
touching_cells(lo::Int, hi::Int, N::Int, c::Int) =
    c == 1 ? (max(1, lo - 1):min(N, hi)) : (lo:hi)

# Whatever a flagging function reported, reduced to its flag and to the
# box of firing cells. An omitted box means the whole interior — the
# conservative isotropic case.
markflag(m::RegridFlag) = m
markflag(m::Tuple{RegridFlag,Any}) = m[1]
markflag(m) = throw(ArgumentError(
    "a flag must be a RegridFlag or a (RegridFlag, box) pair, got $(typeof(m))"))

markbox(m::RegridFlag, N::Int, ::Val{D}) where {D} = ntuple(_ -> 1:N, D)
function markbox(m::Tuple{RegridFlag,Any}, N::Int, ::Val{D}) where {D}
    box = m[2]
    box isa NTuple{D,UnitRange{Int}} || throw(ArgumentError(
        "a flag box must be an NTuple{$D,UnitRange{Int}} of interior indices, " *
        "got $(typeof(box))"))
    all(r -> !isempty(r) && first(r) >= 1 && last(r) <= N, box) || throw(ArgumentError(
        "flag box $box is empty or outside the interior indices 1:$N"))
    return box
end
markbox(m, N::Int, ::Val) = markflag(m)      # not a flag at all: complain about that

# A block is a dilation source iff it *explicitly* reports a box, with any
# flag but `Coarsen`. With a bare flag only `Refine` is a source: a bare
# `Keep` must not recruit, or every quiescent block would hold its
# neighbours and coarsening would die globally.
issource(m::RegridFlag) = m === Refine
issource(m::Tuple{RegridFlag,Any}) = m[1] !== Coarsen

# A flag in canonical form (M7): what `markflag`, `markbox` and
# `issource` read from either form a caller may report, as one `isbits`
# value. Over a distributed forest each rank reports flags for its own
# blocks, and `regrid!` gathers them into the global vector in curve
# order; a caller's vector may mix the bare and the `(flag, box)` forms,
# so it cannot be gathered as it is ("Regridding" under "Distributed
# meshes" in CODE.md). `explicit` records which form it was, since that
# decides whether a `Keep` is a source. The box has been validated by
# `markbox` when the mark is made.
struct RegridMark{D}
    flag::RegridFlag
    explicit::Bool
    lo::NTuple{D,Int32}
    hi::NTuple{D,Int32}
end

function RegridMark{D}(m, N::Int) where {D}
    box = markbox(m, N, Val(D))              # validates, and complains about a non-flag
    return RegridMark{D}(markflag(m), m isa Tuple, ntuple(d -> Int32(first(box[d])), D),
                         ntuple(d -> Int32(last(box[d])), D))
end

markflag(m::RegridMark) = m.flag
markbox(m::RegridMark{D}, N::Int, ::Val{D}) where {D} =
    ntuple(d -> Int(m.lo[d]):Int(m.hi[d]), D)
issource(m::RegridMark) = m.explicit ? m.flag !== Coarsen : m.flag === Refine

# The limits on `buffer`, shared by `buffered_flags` and the argument
# checks of `regrid!`, which have to refuse it before the flags are
# gathered.
function check_buffer(buffer::Integer, N::Int)
    buffer >= 0 || throw(ArgumentError("buffer must be non-negative, got $buffer"))
    buffer <= N || throw(ArgumentError(
        "buffer of $buffer cells exceeds the block width N = $N; recruitment is a " *
        "single pass and cannot reach past the first ring of neighbours"))
    return nothing
end

# The level a source is asking to hold around itself.
requestedlevel(f::RegridFlag, l::Int) = f === Refine ? l + 1 : l

"""
    buffered_flags(forest, flags, buffer) -> Vector{RegridFlag}

The flags of `flags` widened by a `buffer`-cell margin around every
region whose criterion fired — step 2 of the regridding sequence in
`CODE.md`, evaluated in mark space, before any refine or coarsen is
applied and before balancing, without touching `forest`.

The source of a margin is a **box**, not a flag. A block is a dilation
source iff it *explicitly* reports a `(flag, box)` pair with any flag but
`Coarsen`, or is marked with a bare `Refine` (whose box defaults to the
whole interior, the conservative isotropic case). A bare `Keep` is never
a source — else quiescent blocks would recruit their neighbours and
coarsening would die globally — and `Coarsen` is never a source even
with a box.

Each source asks for a **level** `L`: `level + 1` for `Refine`, `level`
for `Keep`. Its box is dilated by `buffer` cells per dimension *at the
source's own resolution*, and every other leaf the dilated box reaches
joins the buffer:

- it is promoted to `Refine` if its level is below `L` — a neighbour
  already at or above `L` is fine enough;
- its `Coarsen` is demoted to `Keep` if its level is at or below `L`,
  which is what suppresses coarsen/refine flicker at the edge of the
  refined region. An over-fine neighbour, above `L`, may still coarsen
  toward it.

A block holding a feature at its target level therefore returns
`(Keep, box)` and holds an equal-level margin that travels with the
feature — the proactive margin a `Refine`-keyed rule cannot give, since
a freshly refined block's box hugs the face the feature entered through.

The dilated box reaches the neighbour in direction `δ` exactly when it
leaves the block along *every* nonzero component of `δ`, so a feature
near one face recruits that face's neighbour only, while one near a
corner recruits the face, edge, and corner neighbours on that side —
the conjunction comes out of the box geometry rather than being
computed by hand.

Recruitment is a single pass over the original marks: a block pulled
into the buffer does not itself recruit further neighbours. `buffer` is
therefore limited to `N` cells, one block width, so that the dilated
box cannot reach past the first ring of neighbours.

`flags` has one entry per leaf of the whole forest, in leaf order, and a
vector of another length is refused. Serially that is one per block.
Over a distributed forest (M7) a rank's [`flag_blocks`](@ref) are its
own blocks' only; pass those to [`regrid!`](@ref) with its `buffer`
keyword, which searches the buffer from each rank's own sources and
gathers the result.
"""
function buffered_flags(forest::Forest{D}, flags::AbstractVector,
                        buffer::Integer) where {D}
    N = forest.N
    check_buffer(buffer, N)
    # One flag per leaf of the whole forest, as `complete_marks` asks: the
    # recruits it writes are global leaves. Over a distributed forest a
    # rank's flags are its local blocks' only, which without this check
    # would buffer around the wrong leaves (step 9 of M7 found a
    # downstream calling it that way); `regrid!` buffers those itself.
    length(flags) == nleaves(forest) || throw(DimensionMismatch(
        "got $(length(flags)) flags for $(nleaves(forest)) leaves: buffered_flags " *
        "takes one flag per leaf of the whole forest; over a distributed forest, " *
        "pass the local flags to regrid! with its buffer keyword instead"))

    # Validate every box even when there is no buffering to do, so that a
    # malformed box is reported the same way either way.
    foreach(m -> markbox(m, N, Val(D)), flags)
    marks = RegridFlag[markflag(m) for m in flags]
    buffer == 0 && return marks
    return apply_recruits!(marks, forest, buffer_recruits(forest, flags, 0, buffer))
end

# One leaf drawn into the regrid buffer: global leaf `leaf` is asked by a
# source to hold `level`. `isbits`, so that over a distributed forest the
# recruits can be gathered (M7).
struct Recruit
    leaf::Int32
    level::Int32
end

# The recruits of the buffer's sources among `flags`, which are the marks
# of the leaves `offset + 1 : offset + length(flags)`: every leaf a
# source's dilated box reaches, with the level the source asks for, in
# source order. This is the neighbour search, the expensive half of
# `buffered_flags`, and it touches only the tree, so each source's
# recruits are found in parallel, and over a distributed forest each
# rank searches from its own blocks only (`regrid_marks`). Writing the
# marks from the tasks would race, since one leaf can be recruited by
# several sources at once; `apply_recruits!` writes them afterwards.
function buffer_recruits(forest::Forest{D}, flags::AbstractVector, offset::Int,
                         buffer::Integer) where {D}
    N = forest.N
    directions = alldirections(Val(D))
    return threaded_collect(Recruit, length(flags)) do found, b
        # The *reported* mark: a block recruited into the buffer by
        # another source must not become a source itself.
        m = flags[b]
        issource(m) || return
        k = forest.leaves[offset + b]
        L = requestedlevel(markflag(m), level(k))
        box = markbox(m, N, Val(D))
        # The dilated box leaves the block in direction δ[d] = ∓1 only if
        # it crosses that face; a tangential dimension never restricts.
        exits = ntuple(d -> (first(box[d]) - buffer < 1, last(box[d]) + buffer > N), D)
        for δ in directions
            reaches = all(d -> δ[d] == 0 ||
                               (δ[d] < 0 ? exits[d][1] : exits[d][2]), 1:D)
            reaches || continue
            for nk in neighbor_keys(forest, k, δ)
                j = find_leaf(forest, nk)
                j === nothing && continue          # cannot happen: nk is a leaf
                push!(found, Recruit(j, L))
            end
        end
    end
end

# Rewrite the marks for the recruits: a recruit at level `L` raises a
# leaf below `L` to `Refine` and lifts its `Coarsen` to `Keep` at or
# below `L`. The result does not depend on the order of the recruits, nor
# on how often one appears (M7; "What was done about it" under step 7 in
# HISTORY.md): `Refine` is never undone, a `Keep` made from `Coarsen` is only
# ever raised to `Refine`, and so a leaf of level `l` ends as `Refine` if
# any recruit asks it for more than `l`, as `Keep` if it was `Coarsen`
# and some recruit asks for `l` exactly, and as it was otherwise — a
# function of its own mark and of the largest level asked of it. That is
# what lets the ranks search separately and apply the union.
function apply_recruits!(marks::Vector{RegridFlag}, forest::Forest,
                         recruits::AbstractVector{Recruit})
    for r in recruits
        j, L = Int(r.leaf), Int(r.level)
        l = level(forest.leaves[j])
        marks[j] === Coarsen && l <= L && (marks[j] = Keep)
        l < L && (marks[j] = Refine)
    end
    return marks
end

# What a rank contributes to the gathered recruits: per leaf only the
# largest level asked of it, and nothing for a leaf already finer than
# that, where a recruit changes no mark. By the argument above the marks
# come out the same, and the gather is at most one entry per leaf the
# rank's sources reach.
function strongest_recruits(forest::Forest, recruits::Vector{Recruit})
    sort!(recruits; by=r -> (r.leaf, r.level))
    out = Recruit[]
    for r in recruits
        level(forest.leaves[r.leaf]) <= r.level || continue
        if !isempty(out) && out[end].leaf == r.leaf
            out[end] = r                           # sorted, so a larger level
        else
            push!(out, r)
        end
    end
    return out
end

# The buffered marks `regrid!` completes (M7): `allmarks` the gathered
# global vector, `marks` this rank's own part of it. Each rank runs the
# neighbour search for its own sources only, and the strongest recruits
# of every rank are gathered and applied on every rank, which gives every
# rank the marks the serial `buffered_flags` gives over `allmarks`, at
# `O(local sources)` rather than `O(sources)` per rank and one more
# `allgatherv`. Serially it is `buffered_flags` itself. Every rank knows
# whether there is a buffer, since it is agreed, so they all gather or
# none does.
function regrid_marks(forest::Forest, allmarks::AbstractVector, marks::AbstractVector,
                      buffer::Integer)
    out = RegridFlag[markflag(m) for m in allmarks]
    buffer == 0 && return out
    recruits = buffer_recruits(forest, marks, first(blockrange(forest)) - 1, buffer)
    if isdistributed(forest)
        recruits = allgatherv(forest.comm, strongest_recruits(forest, recruits))
    end
    return apply_recruits!(out, forest, recruits)
end

"""
    complete_marks(forest, flags; buffer=0) -> Vector{MortonKey}

The sorted leaf array that `flags` asks for, completed so that the
result is still 2:1 balanced.

`flags` holds one entry per leaf, each either a [`RegridFlag`](@ref) or
a `(flag, box)` pair as [`flag_blocks`](@ref) produces — per leaf of the
whole forest, which serially is per block; over a distributed forest
[`regrid!`](@ref) assembles this global vector from every rank's flags
for its own blocks. `buffer` is a
margin in **cells**, applied first: every block that reports a box (or
is marked with a bare `Refine`) pulls the neighbouring leaves its box
comes within `buffer` cells of up to the level it asks for — `level + 1`
for `Refine`, `level` for `Keep`. See [`buffered_flags`](@ref).

Refinement is applied first, then coarsening — but only for sibling
groups where all `2^D` children are present as leaves and all of them
ask to coarsen, since refinement is all-or-nothing. The result is then
balanced, which may refine blocks the application did not flag, and may
undo a coarsening that balance cannot support.

`forest` is not modified.
"""
function complete_marks(forest::Forest{D}, flags::AbstractVector;
                        buffer::Integer=0) where {D}
    length(flags) == nleaves(forest) || throw(DimensionMismatch(
        "got $(length(flags)) flags for $(nleaves(forest)) leaves"))
    return completed_leaves(forest, buffered_flags(forest, flags, buffer))
end

# `complete_marks` after the buffer: the leaves that the buffered marks,
# one per leaf, ask for, balanced. `regrid!` comes in here with the marks
# of `regrid_marks`.
function completed_leaves(forest::Forest{D}, marks::Vector{RegridFlag}) where {D}
    length(marks) == nleaves(forest) || throw(DimensionMismatch(
        "got $(length(marks)) marks for $(nleaves(forest)) leaves"))

    # A sibling group coarsens only if it is complete and unanimous.
    wanted = Dict{MortonKey{D},Int}()
    for (k, f) in zip(forest.leaves, marks)
        f === Coarsen && level(k) > 0 || continue
        parent = parentkey(k)
        wanted[parent] = get(wanted, parent, 0) + 1
    end
    coarsening = Set{MortonKey{D}}(p for (p, n) in wanted if n == 2^D)

    candidate = Vector{MortonKey{D}}()
    sizehint!(candidate, length(forest.leaves))
    emitted = Set{MortonKey{D}}()
    for (k, f) in zip(forest.leaves, marks)
        parent = level(k) > 0 ? parentkey(k) : nothing
        if parent !== nothing && parent in coarsening
            # Descendants are contiguous on the curve, so emitting the
            # parent at the first child keeps the array sorted.
            if !(parent in emitted)
                push!(candidate, parent)
                push!(emitted, parent)
            end
        elseif f === Refine && level(k) < MAX_LEVEL
            append!(candidate, sortedchildkeys(k))
        else
            push!(candidate, k)
        end
    end

    # Balance the candidate tree without disturbing the live one. It
    # carries the live forest's communicator, so that it is the forest
    # the ranks will hold; balancing sends nothing, since every rank
    # holds the whole tree and arrives at the same leaves. Its state is
    # its own, so it has no buffer pool, and would make its own if it
    # exchanged anything.
    scratch = typeof(forest)(forest.roots, forest.periodic, forest.faces,
                             forest.rotating, forest.extents, forest.N, candidate,
                             ForestState(), forest.comm, forest.conn)
    balance!(scratch)
    return scratch.leaves
end

# Classify new leaves by where their data come from, and batch the
# transfers by (kind, child offset) so each batch shares one set of
# stencils — the same grouping the ghost schedule uses, under the same
# `GroupKey`, with direction zero. Targets are new leaves and sources old
# ones, both as global leaf indices.
#
# Not every new leaf (amended in M7 after step 7, which measured the
# replicated classification at 38 % of a rank's regrid at 512 ranks): a
# rank needs the transfers of the new leaves it will own, `newrange`,
# and of those whose sources it owns now, which are the new leaves that
# overlap its old leaves `oldrange` — one contiguous range of new
# indices, since refinement and coarsening keep the curve order
# (`overlapping_leaves`). The leaves are classified in ascending order,
# so every list comes out as the whole classification's, restricted to
# them; `split_regrid` keeps only this rank's ends of it, and the stage
# layouts are sorted explicitly, so no message changes. An old leaf is
# found in the sorted old leaves by a search that starts at the previous
# target's sources (`findfrom`), rather than in a `Dict` of every old
# leaf. The default ranges are every leaf, the serial classification.
function regrid_sources(oldleaves::AbstractVector{MortonKey{D}},
                        newleaves::AbstractVector{MortonKey{D}};
                        oldrange::UnitRange{Int}=1:length(oldleaves),
                        newrange::UnitRange{Int}=1:length(newleaves)) where {D}
    targets = Int[]
    for r in union_ranges(newrange, overlapping_leaves(oldleaves, newleaves, oldrange))
        append!(targets, r)
    end

    # Classify the new blocks in parallel (lookups only), then merge in
    # block order so the batches come out the same whatever the thread
    # count. The sources of ascending new leaves are non-decreasing old
    # leaves, so within a chunk each target's lookups start where the
    # previous target's sources were found.
    perblock = [Pair{GroupKey{D},Int32}[] for _ in 1:length(targets)]
    threaded_chunks(length(targets)) do _, chunk
        from = 1
        for t in chunk
            from = classify_regrid!(perblock[t], oldleaves, newleaves[targets[t]], from)
        end
    end

    pairs = TransferPairs{D}()
    for (t, bn) in enumerate(targets)
        for (key, source) in perblock[t]
            push!.(get!(pairs, key, (Int32[], Int32[])), (Int32(bn), source))
        end
    end
    return pairs
end

# Where new leaf `kn`'s data come from, pushed onto `out` as
# `GroupKey => old leaf`: the old leaf itself (a copy), its parent (a
# prolongation), or each of its children (a restriction). Every source
# is at or after old leaf `from`; returns the last one found, where the
# next target's search can start.
function classify_regrid!(out::Vector{Pair{GroupKey{D},Int32}},
                          oldleaves::AbstractVector{MortonKey{D}}, kn::MortonKey{D},
                          from::Int) where {D}
    zerodir = ntuple(_ -> 0, D)
    same = findfrom(oldleaves, kn, from)
    if same != 0
        push!(out, GroupKey{D}(:copy, zerodir, zerodir, 0) => Int32(same))
        return same
    end

    parent = level(kn) > 0 ? findfrom(oldleaves, parentkey(kn), from) : 0
    if parent != 0
        push!(out, GroupKey{D}(:prolong, zerodir, childoffset(kn), 0) => Int32(parent))
        return parent
    end

    # Otherwise this block was coarsened, so its children were leaves.
    level(kn) < MAX_LEVEL || throw(ArgumentError(
        "cannot rebuild $kn: it is neither an old leaf, a child of one, nor a parent"))
    last_ = from
    for kc in childkeys(kn)
        child = findfrom(oldleaves, kc, from)
        child == 0 && throw(ArgumentError(
            "cannot rebuild $kn: neither it, its parent, nor its child $kc was a " *
            "leaf before regridding. A single regrid may move a block by at most " *
            "one level, which holds when the previous tree was 2:1 balanced."))
        push!(out, GroupKey{D}(:restrict, zerodir, childoffset(kc), 0) => Int32(child))
        last_ = max(last_, child)
    end
    return last_
end

# The index of `k` in the sorted `v`, or 0, given that it is not before
# `from`: a few steps along the curve first, since a regrid's next source
# is almost always among them, and a binary search over the rest
# otherwise — the first lookup of a chunk, or after a run of new leaves
# without old ones.
function findfrom(v::AbstractVector{MortonKey{D}}, k::MortonKey{D}, from::Int) where {D}
    n = length(v)
    for i in from:min(from + 3, n)
        x = v[i]
        x == k && return i
        isless(k, x) && return 0
    end
    from + 4 > n && return 0
    i = from + 3 + searchsortedfirst(view(v, (from + 4):n), k)
    return i <= n && v[i] == k ? i : 0
end

# The new leaves that overlap the old leaves `oldrange`, as one range of
# new indices. Both arrays tile the same brick in curve order, so they
# are a contiguous run: from the new leaf that covers where the first
# old leaf begins — that leaf itself or an ancestor, which precedes it,
# else its first descendant, which follows it directly — to the last new
# leaf at or before the last old leaf's deepest last descendant, the
# last node of its subtree in the curve's pre-order. An ancestor of that
# old leaf qualifies, since everything after the ancestor lies beyond
# its subtree; anything later lies beyond the old leaf's own.
function overlapping_leaves(oldleaves::AbstractVector{MortonKey{D}},
                            newleaves::AbstractVector{MortonKey{D}},
                            oldrange::UnitRange{Int}) where {D}
    isempty(oldrange) && return 1:0
    a, z = oldleaves[first(oldrange)], oldleaves[last(oldrange)]
    i = searchsortedlast(newleaves, a)
    lo = i >= 1 && (newleaves[i] == a || isancestor(newleaves[i], a)) ? i : i + 1
    shift = MAX_LEVEL - level(z)
    deepest = MortonKey{D}(z.root, MAX_LEVEL,
                           map(c -> (UInt64(c) << shift) | ((UInt64(1) << shift) - 1),
                               z.coords))
    return lo:searchsortedlast(newleaves, deepest)
end

# Two ranges as ascending, disjoint ranges covering both.
function union_ranges(a::UnitRange{Int}, b::UnitRange{Int})
    isempty(a) && return (b,)
    isempty(b) && return (a,)
    first(a) > first(b) && ((a, b) = (b, a))
    last(a) + 1 >= first(b) && return (first(a):max(last(a), last(b)),)
    return (a, b)
end

# The regrid transfers split by where their ends live (M7): targets in
# the new partition, `newrange` this rank's new leaves, and sources in
# the old one, `oldrange` its old leaves. A transfer with both ends here
# is *local*, shifted to local block indices (new ones for the target,
# old ones for the source); one with only its target here is
# *received*, one with only its source here is *sent*, both kept global
# for the stage builder; the rest belong to other ranks. Each list stays
# in the order of `pairs`, so the local targets are still
# non-decreasing.
function split_regrid(pairs::TransferPairs{D}, oldrange::UnitRange{Int},
                      newrange::UnitRange{Int}) where {D}
    local_, sent, received = TransferPairs{D}(), TransferPairs{D}(), TransferPairs{D}()
    toffset, soffset = Int32(first(newrange) - 1), Int32(first(oldrange) - 1)
    for (key, (targets, sources)) in pairs, i in eachindex(targets)
        t, s = targets[i], sources[i]
        heret, heres = t in newrange, s in oldrange
        into, tt, ss = heret && heres ? (local_, t - toffset, s - soffset) :
                       heret ? (received, t, s) : heres ? (sent, t, s) :
                       (nothing, t, s)
        into === nothing && continue
        push!.(get!(into, key, (Int32[], Int32[])), (tt, ss))
    end
    return local_, sent, received
end

# The regrid transfer of one layout as one stage (M7, tag `REGRID_TAG`),
# from the classified `pairs`. Its local groups are the serial transfer
# groups restricted to this rank's ends; its messages are built by the
# exchange's own `remote_stage`, with the targets in the new partition
# and the sources in the old, so the old owner of each source evaluates
# the transfer — a copy, a prolongation from the parent, or one child's
# share of a restriction — into a slot shaped like that transfer's target
# box, and the new owner copies it into place. Serially both ranges are
# every leaf, nothing is split, and the stage is the serial groups with
# no messages.
#
# Every target here is the new block's own range — the δ = 0 case of
# the ghost builders, closed along a vertex-like dimension (M22): a
# prolongation writes the created fine block's `G+1 … G+N+1` from its
# parent, and a restriction the coarse block's closed halves, the
# mid-plane from the lower child (`target_range`), by injection from the
# children's even points, all of them own points. A restriction reads a
# child's own points only, so none mirrors at a wall: the closed-half
# rule of `mirror_restriction` never arises here. The ghosts are left to
# the next `fill_ghosts!`, as ghosts always are, and the kept blocks'
# copies of a shared point over the created blocks' to the second stage
# (`regrid_kept_pairs`).
#
# `P` is the layout's element order, `0` for none, and is required, as
# for `kind_stencil`. An element set (M16) refines by `I` and coarsens by
# the exact `L²` projection, the regrid's own coarsening (`regrid`), not
# the ghost fill's compatible restriction: across a regrid energy is not
# conserved anyway, and the projection keeps the degree `R` loses.
function regrid_stage(::Type{T}, N::Int, G::NTuple{D,Int}, c::NTuple{D,Int},
                      operators::Operators, backend::Backend, pairs::TransferPairs{D};
                      P::Integer, oldrange::UnitRange{Int}, newrange::UnitRange{Int},
                      nold::Int, nnew::Int, oldowner, newowner) where {T,D}
    # These stencils are rebuilt on every regrid — the child offsets
    # involved depend on which blocks moved — so, like the schedule's,
    # they are uploaded here, once, rather than at the launch.
    # Bounded operators bound the new blocks too: the children a
    # prolongation makes, and the parent a point-value restriction
    # interpolates.
    bounded(key) = boundedmode(operators, key.kind, key.mirror, c)
    build1(key) = ntuple(d -> kind_stencil(floattype(T), N, G[d], c[d], key.kind, 0,
                                           key.offset[d], operators, bounded(key);
                                           P=P, regrid=true), D)
    built = Dict{GroupKey{D},Any}()
    stencils(key) = get!(() -> build1(key), built, key)

    serial = oldrange == 1:nold && newrange == 1:nnew
    local_, sent, received = serial ? (pairs, nothing, nothing) :
                             split_regrid(pairs, oldrange, newrange)
    GRP = grouptype(backend, floattype(T), Val(D))
    locals = GRP[todevice(backend, TransferGroup{floattype(T),D}(
                     key.kind, stencils(key), targets, sources, 1, 0,
                     identity_axes(Val(D)), bounded(key)))
                 for (key, (targets, sources)) in local_]
    ST = stagetype(backend, T, Val(D))
    remote = serial ? nothing :
             remote_stage(remotetype(ST), floattype(T), backend, sent, received, stencils,
                          key -> 1; targetowner=newowner, sourceowner=oldowner,
                          targetrange=newrange, sourcerange=oldrange, bounded=bounded)
    return ST(REGRID_TAG, locals, remote)
end

# The kept-over-created pass (M22, "Closed blocks" in CODE.md): the
# regrid transfer's second stage, which gives every created copy of a
# shared point the value a kept block holds there, wherever a kept block
# holds the point at the finest level holding it. A created fine block's
# face planes are prolongated from its parent, so at the hanging nodes
# of a plane it shares with a kept fine block it holds interpolated
# values where the kept block holds evolved ones, and stage 0 of the
# next fill would carry whichever copy the class rule makes the primary
# to the others: the interpolated one, where the created block is the
# lower. Every other pair already agrees. Created beside created: each
# child's stencils read its parent's copy of the plane and the parent's
# ghosts along it, and the fill before the regrid gives every stored copy
# of a point the value of the finest level holding it
# (`ghost_plane_parts`), so both parents read the same values through
# the same weights. A created fine block beside a kept coarser one is
# the finer, so the primary; a created coarse block beside a kept finer
# one has the secondary. The pass runs once every set has moved, reading
# the new arrays, where the first stage copied each kept block's points
# bit for bit, and across a rotating seam the turned copy of a
# `RotationPair`'s partner; its targets are disjoint sub-pieces, each
# from one source, so its groups never write the same point. Its keys
# carry the orientation of a copy across the seam, with the turn's axis
# map and sign column (`regrid_kept_stage`).
#
# The kept block's value is the evolved one only if the old storage is
# unified — every copy of a point at its level equal, a coarse copy its
# fine primary's restriction — which `regrid!` makes so itself: it fills
# every set it moves before the transfer, and the fill's stage 0 does
# exactly that.
#
# `view` is a serial forest holding the new leaves, for the neighbour
# lookups. A created block's pairs depend on it and the tree alone, so
# each rank classifies only the created blocks among `among` — every new
# leaf serially; over a distributed forest the ones it receives for and
# the ones it sends to (`kept_candidates`) — and `split_regrid` keeps this
# rank's ends, so the sender and the receiver find the same transfers.
# Its sources are new leaf indices, its keys same-level copies over the
# spans `merged_transfers` gives.
function regrid_kept_pairs(view::Forest{D}, oldleaves::AbstractVector{MortonKey{D}},
                           newleaves::AbstractVector{MortonKey{D}},
                           c::NTuple{D,Int}; among=nothing, acrossglue::Bool=true) where {D}
    pairs = TransferPairs{D}()
    any(==(1), c) || return pairs
    oldindex(k) = (i = searchsortedfirst(oldleaves, k);
                   i <= length(oldleaves) && oldleaves[i] == k ? i : 0)
    kept = [oldindex(k) for k in newleaves]
    created = among === nothing ? findall(iszero, kept) :
              [j for j in among if kept[j] == 0]
    allowed = closed_subpieces(c, view.N).iterators
    perblock = [Pair{GroupKey{D},Int32}[] for _ in created]
    threaded_chunks(length(created)) do _, chunk
        for i in chunk
            j = created[i]
            t = NeighbourTable(view, j; acrossglue=acrossglue)
            # A kept holder on this block's level is a neighbour across a
            # face, edge or corner of a vertex-like dimension; most created
            # blocks have none, and are skipped before their sub-pieces.
            steps = ntuple(d -> c[d] == 1 ? (-1, 0, 1) : (0,), D)
            any(Iterators.product(steps...)) do δ
                all(iszero, δ) && return false
                lv, nbrs, _ = neighbours(t, δ)
                lv == t.level && any(x -> kept[x[1]] != 0, nbrs)
            end || continue
            entries = StageEntry{D}[]
            for sub in closed_subpieces(c, view.N)
                all(==(1), piece_of(sub)) && continue      # the open interior
                copies = piece_copies(t, sub, c)
                finest = maximum(x -> x[1], copies)
                t.level == finest || continue
                holders = filter(x -> x[1] == finest && kept[x[2]] != 0, copies)
                isempty(holders) && continue
                # The kept holder that would be the primary among them, by
                # the rule of `piece_primary`.
                _, s, _, δ, o, r, _, _, g = piece_primary(holders)
                push!(entries, (sub, :copy, s, δ, o, r, g))
            end
            for (kind, s, δ, o, r, g, spans) in merged_transfers(entries, allowed)
                key = GroupKey{D}(kind, δ, o, 0, ntuple(_ -> Int8(0), D), Int8(r), g,
                                  spans)
                push!(perblock[i], key => Int32(s))
            end
        end
    end
    for (i, j) in enumerate(created), (key, s) in perblock[i]
        push!.(get!(pairs, key, (Int32[], Int32[])), (Int32(j), s))
    end
    return pairs
end

# The new leaves whose kept-over-created pairs this rank needs, over a
# distributed forest: the ones it stores after the regrid, `newrange`, for
# the pairs it receives or keeps, and every new leaf sharing a point with
# a kept block it stores, for the pairs whose source it sends (the pass
# reads the new arrays, so a source's owner is its new one). A pair's target holds a point with its source, so it is a
# neighbour of the source across a face, edge or corner.
function kept_candidates(view::Forest{D}, newleaves::AbstractVector{MortonKey{D}},
                         oldleaves::AbstractVector{MortonKey{D}},
                         newrange::UnitRange{Int}) where {D}
    cand = Set{Int}(newrange)
    dirs = alldirections(Val(D))
    for j in newrange
        k = newleaves[j]
        i = searchsortedfirst(oldleaves, k)
        i <= length(oldleaves) && oldleaves[i] == k || continue   # not kept
        for δ in dirs, nbr in neighbor_keys(view, k, δ)
            push!(cand, find_leaf(view, nbr)::Int)
        end
    end
    return sort!(collect(cand))
end

# The leaves `leaves` over `forest`'s geometry, as one serial forest: what
# the neighbour lookups of the kept-over-created pass ask, before the
# forest itself holds them.
leaves_view(forest::Forest{D,T}, leaves::Vector{MortonKey{D}}) where {D,T} =
    Forest{D,T}(forest.roots, forest.periodic, forest.faces, forest.rotating,
                forest.extents, forest.N, leaves, ForestState(), SerialCommunicator(),
                forest.conn)

# The kept-over-created pass as a stage (tag `REGRID_KEPT_TAG`), from its
# pairs, built as `regrid_stage` builds the first: same-level copies over
# stage 0's spans, with no factor, mirror or bound.
function regrid_kept_stage(::Type{T}, view::Forest{D}, G::NTuple{D,Int},
                           c::NTuple{D,Int}, backend::Backend, pairs::TransferPairs{D};
                           newrange::UnitRange{Int}, nnew::Int, newowner) where {T,D}
    N = view.N
    built = Dict{GroupKey{D},Any}()
    stencils(key) = get!(() -> ntuple(d -> copy_stencil(floattype(T), N, G[d], c[d],
                                                        key.direction[d];
                                                        span=key.span[d]), D),
                         built, key)
    # Across a rotating seam, the turn's column and axis map (M12), the
    # catalogue's column of its map pair (M25).
    catalogue = map_catalogue(view)
    mapcolof(key) = mapindex(catalogue, key_mappair(view, key))
    serial = newrange == 1:nnew
    local_, sent, received = serial ? (pairs, nothing, nothing) :
                             split_regrid(pairs, newrange, newrange)
    GRP = grouptype(backend, floattype(T), Val(D))
    locals = GRP[todevice(backend, TransferGroup{floattype(T),D}(
                     :copy, stencils(key), targets, sources, mapcolof(key),
                     key.orientation, group_axes(view, key), UNBOUNDED))
                 for (key, (targets, sources)) in local_]
    ST = stagetype(backend, T, Val(D))
    remote = serial ? nothing :
             remote_stage(remotetype(ST), floattype(T), backend, sent, received, stencils,
                          mapcolof; targetowner=newowner, sourceowner=newowner,
                          targetrange=newrange, sourcerange=newrange,
                          axesof=key -> group_axes(view, key), bounded=key -> UNBOUNDED)
    return ST(REGRID_KEPT_TAG, locals, remote)
end

# The serial regrid transfer's groups, from the old and the new leaf
# arrays: what `regrid!` runs over a forest on one rank, kept as a
# function of its own for the tests and `bench/gpu.jl`.
function transfer_groups(::Type{T}, forest::Forest{D}, G::NTuple{D,Int},
                         c::NTuple{D,Int}, oldleaves, newleaves,
                         operators::Operators, backend::Backend;
                         P::Integer) where {T,D}
    nold, nnew = length(oldleaves), length(newleaves)
    stage = regrid_stage(T, forest.N, G, c, operators, backend,
                         regrid_sources(oldleaves, newleaves); P=P, oldrange=1:nold,
                         newrange=1:nnew, nold=nold, nnew=nnew, oldowner=nothing,
                         newowner=nothing)
    return stage.locals
end

# The regrid of a set interpolated across a glue (M20). Every leaf on a
# glued face keeps its level, so that the ghosts across a glue are never
# interpolated across levels (CODE.md, "Finite differences across a glue", *No refinement
# boundary at a glue*).

# Whether any set `regrid!` moves is interpolated across a glue of the
# forest's patches.
function glue_guarded(forest::Forest, sets)
    ispatched(forest) || return false
    for p in sets
        any(fs -> interpolates(forest, fs.glue), members_of(p.first)) && return true
    end
    return false
end


# The leaves the glue stencils of the sets' schedules read, over every
# rank: what a regrid must not change, beside the leaves on a glued face,
# for the schedule to build again.
function glue_read_leaves(forest::Forest, sets)
    reads = Int[]
    for p in sets
        scheds = p.first isa FieldSet ? (first(set_schedule_hook(p.second)),) :
                 first(members_schedules_hooks(p.first, p.second))
        scheds === nothing && continue
        for (fs, sched) in zip(members_of(p.first), scheds)
            sched isa GhostSchedule && interpolates(forest, fs.glue) || continue
            append!(reads, sched.glueplan.reads)
        end
    end
    isdistributed(forest) && (reads = allgatherv(forest.comm, reads))
    return sort!(unique!(reads))
end

# The leaves a regrid keeps at their level once it is guarded, one entry
# per leaf of the forest, replicated: those on a kinked glued face
# (`kinked_faces`) and those the glue stencils read (`read`). `regrid!`
# and `kept_blocks` both take it from here, so that the query and the
# regrid cannot disagree.
function glue_kept_mask(forest::Forest, read::Vector{Int})
    kept = [!isempty(kinked_faces(forest, k)) for k in forest.leaves]
    kept[read] .= true
    return kept
end

# Drop the marks of the kept leaves, whatever asked for them, the
# application or the buffer.
function keep_glued!(marks::Vector{RegridFlag}, forest::Forest, read::Vector{Int})
    for (i, kept) in enumerate(glue_kept_mask(forest, read))
        kept && (marks[i] = Keep)
    end
    return marks
end

# Refuse new leaves that change a leaf on a glued face or one the glue
# stencils read: what 2:1 balance carried there from a refinement nearby.
function check_glue_kept(forest::Forest{D}, newleaves::Vector{MortonKey{D}},
                         read::Vector{Int}) where {D}
    for i in read
        k = forest.leaves[i]
        insorted(k, newleaves) && continue
        throw(ArgumentError(
            "regrid! would change leaf $k of patch $(patch(forest, k)), which the " *
            "interpolation across a glue reads (a source block, or a neighbor that fills " *
            "the ghosts one reads): its own flag was dropped, but 2:1 balance carries a " *
            "refinement nearby into it. A set interpolated across a glue keeps those " *
            "blocks at their levels, so that the schedule builds again (CODE.md, " *
            "\"Finite differences across a glue\"); keep the refinement further from the " *
            "patches' glued faces"))
    end
    for k in forest.leaves
        faces = kinked_faces(forest, k)
        isempty(faces) && continue
        insorted(k, newleaves) && continue
        e, s = first(faces)
        throw(ArgumentError(
            "regrid! would refine leaf $k of patch $(patch(forest, k)), which lies on the " *
            "$(sidename(s)) face of dimension $e, a glued face: its own flag was dropped, " *
            "but 2:1 balance carries a refinement nearby into it. A set interpolated " *
            "across a glue keeps every block on a glued face at its level, so that no " *
            "ghost is interpolated across levels (CODE.md, \"Finite differences across " *
            "a glue\"); keep the refinement further from the patches' glued faces"))
    end
    return nothing
end

"""
    kept_blocks(forest, pairs) -> Vector{Bool}

Which of this rank's blocks [`regrid!`](@ref)`(forest, pairs; flags)`
keeps at their level whatever `flags` asks: one entry per local block,
in the order `flags` takes them, `true` for a block whose flag, or the
buffer's, the regrid drops. `pairs` is what `regrid!` takes, checked as
it checks it.

A block is kept when some set in `pairs` is interpolated across a glue
(`glue = :interpolate`) and the block lies on a kinked glued face of its
patch, or the sets' glue stencils read it: a source of one, or a
neighbor whose copies or restrictions fill the ghosts one reads. A
turned face, such as a symmetry's seam, and a mirror plane keep nothing,
so a refinement may cross both. Without such a set, and on a forest
without patches, nothing is kept. Since a refinement that 2:1 balance
would carry into a kept block is refused, an application that wants its
refinement to follow a feature needs it to stay clear of these blocks.

Over a forest distributed between ranks the call is collective, as
`regrid!` is: the stencils' reads are gathered over the ranks, and an
argument some ranks refuse is refused on all of them. The answer is the
one `regrid!` acts on, taken from the same function; it holds until the
forest or a schedule changes. See "Finite differences across a glue",
*No refinement boundary at a glue*, in `CODE.md`.
"""
function kept_blocks(forest::Forest, pairs)
    sets = pairs isa Union{Pair,RotationPair,SetGroup} ? (pairs,) : pairs
    range = blockrange(forest)
    collective_checks(forest, "kept_blocks") do
        check_regrid(forest, sets, fill(Keep, length(range)), 0, false, nothing)
    end
    ispatched(forest) && glue_guarded(forest, sets) || return fill(false, length(range))
    return glue_kept_mask(forest, glue_read_leaves(forest, sets))[range]
end

# The argument checks of `regrid!`, run on every rank before anything is
# gathered so that a refusal on some ranks is raised on all of them
# (`collective_checks`). Returns this rank's flags in canonical form and
# a hash of what every rank must agree on beyond the forest: the field
# sets' layouts and schedules' operators, in order, `buffer`, `transfer`
# and whether there is a hook — a rank that moved other field sets, or
# the same ones in another order, would match its regrid messages to the
# wrong field set's.
function check_regrid(forest::Forest{D}, sets, flags, buffer::Integer, transfer::Bool,
                      boundary) where {D}
    # A tuple of hooks is a group's or a pair's, and belongs in its element:
    # the call's `boundary` is the fallback of every set that brings no hook
    # of its own, which a tuple fits none of (AMR-22).
    boundary isa Tuple && throw(ArgumentError(
        "regrid!'s `boundary` is one hook, the one every set that brings none of its " *
        "own is filled with; got a tuple of $(length(boundary)). A group or a " *
        "RotationPair brings a hook per member in its own element, `group => " *
        "(schedules, hooks)`, and a set its own as `fs => (schedule, hook)`."))
    layout = Any[transfer, Int(buffer), boundary === nothing]
    for p in sets
        p isa Pair && p.first isa Union{FieldSet,RotationPair,SetGroup} ||
            throw(ArgumentError(
                "regrid! takes `fs => schedule` pairs, got a $(typeof(p)). Each field " *
                "set brings its own schedule, since a schedule belongs to a layout " *
                "(G, element type, backend) and not to the forest; write " *
                "`fs => nothing` for a set that should only be resized, " *
                "`pair => (schedule_a, schedule_b)` for a RotationPair, and " *
                "`group => schedules`, one per member, for a SetGroup."))
        if p.first isa SetGroup
            # A group (M25) is filled as a group before its transfers, as a
            # pair is, since a member's ghosts across a glue that exchanges
            # axes are another member's data; then each member is moved with
            # its own schedule's operators.
            g = p.first
            scheds, hooks = members_schedules_hooks(g, p.second)
            M = length(g)
            scheds === nothing ||
                scheds isa Tuple && length(scheds) == M &&
                all(s -> s isa GhostSchedule, scheds) || throw(ArgumentError(
                "a SetGroup is regridded with one schedule per member, `group => " *
                "schedules` as `GhostSchedule(group, operators)` builds them, the fill " *
                "before the transfer reading each member's ghosts across a glue out " *
                "of another member; or `group => nothing` to resize its members only. " *
                "Got a $(typeof(scheds)) for $M members"))
            push!(layout, (:group, M, hooks_layout(hooks)))
            for (m, fs) in enumerate(g.sets)
                check_regrid_set!(layout, forest, fs, scheds === nothing ? nothing : scheds[m])
            end
        elseif p.first isa RotationPair
            # A pair (M12) is filled as a pair before its transfers, since
            # each set's ghosts across the seam are the other's data; then
            # each set is moved with its own schedule's operators.
            scheds, hooks = members_schedules_hooks(p.first, p.second)
            scheds isa Tuple{GhostSchedule,GhostSchedule} || throw(ArgumentError(
                "a RotationPair is regridded with its two schedules, " *
                "`pair => (schedule_a, schedule_b)`, one per set in the pair's order, " *
                "or with them and its sets' hooks, `pair => ((schedule_a, schedule_b), " *
                "hooks)`: the fill before the transfer reads each set's ghosts across " *
                "the seam out of the other; got a $(typeof(scheds))"))
            push!(layout, (:pair, hooks_layout(hooks)))
            check_regrid_set!(layout, forest, p.first.a, scheds[1])
            check_regrid_set!(layout, forest, p.first.b, scheds[2])
        else
            fs = p.first
            sched, hook = set_schedule_hook(p.second)
            sched === nothing && hook !== nothing && throw(ArgumentError(
                "`fs => (nothing, hook)` names a boundary hook for a field set that is " *
                "only resized: such a set is not filled before the regrid, so the hook " *
                "would never run. Write `fs => nothing`, or pass the set's schedule."))
            push!(layout, hook === nothing)
            check_regrid_set!(layout, forest, fs, sched)
            # What `fill_ghosts!` would refuse before the transfer, refused
            # here, where the refusal is agreed between the ranks.
            transfer && sched !== nothing && seam_partnered(fs) && throw(ArgumentError(
                    "this field set's layout is not symmetric in the rotating seam's " *
                    "dimensions $(rotating_dims(forest)) (G = $(fs.G), centering " *
                    "$(fs.centering)), so the fill before its transfer needs its " *
                    "partner's data across the seam. Regrid the two sets as a pair, " *
                    "`regrid!(forest, RotationPair(a, b) => (schedule_a, schedule_b); " *
                    "flags)`, or pass `fs => nothing` to resize it only."))
        end
    end
    check_buffer(buffer, forest.N)
    length(flags) == length(blockrange(forest)) || throw(DimensionMismatch(
        "got $(length(flags)) flags for the $(length(blockrange(forest))) blocks " *
        "this rank stores" *
        (isdistributed(forest) ? " (one per local block, not per leaf of the forest)" :
         "")))
    marks = RegridMark{D}[RegridMark{D}(m, forest.N) for m in flags]
    return marks, layouthash(layout...)
end

# The schedule and the set's own boundary hook of a `fs => …` element:
# `fs => schedule`, `fs => nothing`, or `fs => (schedule, hook)` (for
# TreeGRRMHD: sets with different `nvars` cannot share one all-variables
# hook). A 2-tuple of schedules is a `RotationPair`'s and is refused here
# with the form a field set takes.
set_schedule_hook(x::Union{GhostSchedule,Nothing}) = (x, nothing)
set_schedule_hook(x::Tuple{Union{GhostSchedule,Nothing},Any}) =
    x[2] isa GhostSchedule ? throw(ArgumentError(
        "a field set is regridded with one schedule, `fs => schedule`, or with a " *
        "schedule and its own boundary hook, `fs => (schedule, hook)`; two " *
        "schedules are a RotationPair's, `RotationPair(a, b) => (schedule_a, " *
        "schedule_b)`")) : (x[1], x[2])
set_schedule_hook(x) = throw(ArgumentError(
    "a field set is regridded as `fs => schedule`, `fs => (schedule, hook)` with a " *
    "boundary hook of its own, or `fs => nothing` to resize it only; got " *
    "`fs => ` a $(typeof(x))"))

# The schedules and the members' own boundary hooks of a group's or a
# pair's element (TreeGRRMHD's AMR-22), as `set_schedule_hook` is a set's:
# `x => schedules`, `x => nothing` (a group only), or `x => (schedules,
# hooks)` with `hooks` one hook for every member or a tuple of one per
# member, as `fill_ghosts!(x, schedules; boundary = hooks)` takes them.
# The two are told apart by the first entry, a schedule in the first form
# and a tuple of them in the second, for a group of two members too.
# Returns the schedules (or `nothing`) and the hooks as a tuple of one per
# member, `nothing` for a member that brings none and so takes the call's
# `boundary`, or `nothing` for the whole element when it brings no hooks.
function members_schedules_hooks(x::Union{RotationPair,SetGroup}, s)
    s isa Tuple{Union{Tuple,Nothing},Any} || return (s, nothing)
    scheds, hooks = s
    M = length(members_of(x))
    what = x isa RotationPair ? "RotationPair" : "SetGroup"
    scheds === nothing && hooks === nothing && return (s, nothing)
    scheds === nothing && throw(ArgumentError(
        "`$(x isa RotationPair ? "pair" : "group") => (nothing, hooks)` names boundary " *
        "hooks for a $what with no schedules: its members are not filled before the " *
        "regrid, so the hooks would never run. " *
        (x isa RotationPair ? "Pass the pair's two schedules." :
         "Write `group => nothing` to resize the members only, or pass their schedules.")))
    hooks === nothing && return (scheds, nothing)
    hooks isa Tuple || return (scheds, ntuple(_ -> hooks, M))
    length(hooks) == M || throw(ArgumentError(
        "the hooks of a $what's regrid are one hook for every member or a tuple of one " *
        "per member, in the members' order, as `fill_ghosts!` takes them: got a tuple " *
        "of $(length(hooks)) for $M members"))
    return (scheds, hooks)
end

# The hook a set's or a group's fill before its transfer takes: the
# element's own, a member without one taking the call's `boundary`.
fill_hook(hook, boundary) = hook === nothing ? boundary : hook
fill_hook(hooks::Tuple, boundary) = map(h -> fill_hook(h, boundary), hooks)

# Which members bring a hook of their own, for the ranks to agree on.
hooks_layout(hooks) = hooks === nothing ? () : map(h -> h === nothing, hooks)

# The checks of one field set and its schedule (or `nothing`), adding what
# the ranks must agree on to `layout`.
function check_regrid_set!(layout, forest::Forest, fs::FieldSet, sched)
    fs.forest === forest || throw(ArgumentError(
        "every field set must be over the forest being regridded"))
    nblocks(fs) == length(blockrange(forest)) || throw(ArgumentError(
        "field set has $(nblocks(fs)) blocks but the forest has " *
        "$(length(blockrange(forest))) on this rank"))
    backend = get_backend(fs.work)
    push!(layout, (fs.nvars, fs.G, fs.centering, fs.P, fs.glue,
                   eltype(fs.work), nameof(typeof(backend)), sched === nothing,
                   actionhash(fs)))
    sched === nothing && return nothing
    sched.forest === forest || throw(ArgumentError(
        "schedule was built for a different forest"))
    isstale(sched) && throw(ArgumentError(
        "schedule is stale; rebuild it before regridding"))
    fs.G == sched.G || throw(ArgumentError(
        "the field set has ghost width G=$(fs.G) but its schedule was built " *
        "for G=$(sched.G); pair each field set with its own schedule"))
    fs.centering == sched.centering || throw(ArgumentError(
        "the field set has centering $(fs.centering) but its schedule was " *
        "built for $(sched.centering); pair each field set with its own " *
        "schedule"))
    fs.P == sched.P || throw(ArgumentError(
        "the field set has element order P = $(fs.P) but its schedule was built for " *
        "P = $(sched.P); the transfer's stencils follow from the element order, so " *
        "pair each field set with its own schedule"))
    fs.glue === sched.glue || throw(ArgumentError(
        "the field set has glue = :$(fs.glue) but its schedule was built for " *
        ":$(sched.glue); pair each field set with its own schedule"))
    # What `fill_ghosts!` would refuse further down, refused here,
    # where the refusal is agreed between the ranks.
    eltype(fs.work) == scheduletype(sched) || throw(ArgumentError(
        "the field set stores $(eltype(fs.work)) but its schedule was built for " *
        "$(scheduletype(sched)); pair each field set with its own schedule"))
    samebackend(backend, sched.backend) || throw(ArgumentError(
        "the field set lives on $(nameof(typeof(backend))) but its schedule was " *
        "built for $(nameof(typeof(sched.backend))); pair each field set with its " *
        "own schedule"))
    ops = sched.operators
    push!(layout, (Int(ops.family), ops.prolongation, ops.restriction, ops.bounded,
                   ops.vertex_prolongation, ops.glue, ops.glue_positive))
    return nothing
end

scheduletype(::GhostSchedule{T}) where {T} = T

"""
    regrid!(forest, pairs; flags, buffer=0, boundary=nothing, transfer=true)

Refine and coarsen `forest` as `flags` asks, and move every field set's
data onto the new mesh. Returns `true` if the mesh changed.

The steps are those in `CODE.md`: widen the refinement requests by a
`buffer`-cell margin ([`buffered_flags`](@ref)), complete the marks to
preserve 2:1 balance ([`complete_marks`](@ref)), build the new sorted
key list, allocate fresh block storage, and transfer — surviving blocks
copied, newly refined blocks prolongated from their parent, coarsened
blocks restricted from their children.

`flags` holds a [`RegridFlag`](@ref) or a `(flag, box)` pair per leaf,
as [`flag_blocks`](@ref) produces; a box is in cell indices `1:N`, and
along a vertex-like dimension one built by hand from the own points
(nodes `lo … hi` in `1:N+1`) is the cells touching them, `max(1, lo -
1):min(N, hi)`, as [`firing_boxes`](@ref) reports it. `buffer` is a
width in cells, the application's choice (feature speed × regrid
cadence), and defaults to no buffering.

`pairs` is one `fs => schedule` or a collection of them, each field set
over `forest` and each schedule the current one *for that field set*
(amended in M8: with `G` on the field set a schedule belongs to a
layout, so a bare field set no longer says which schedule moves it).
Every set's storage is replaced in place, so references an application
already holds stay valid, but **block indices do not survive**: slots
are compacted, and [`blockkey`](@ref)`(fs, b)` is the only way to say
which block is which.

Over a forest with a rotating seam (M12) an element may also be `pair =>
(schedule_a, schedule_b)` for a [`RotationPair`](@ref): the pair is
filled as a pair before its transfers, since each set's ghosts across
the seam are the other's data, and each set then moves with its own
schedule; `pair => ((schedule_a, schedule_b), hooks)` fills it with its
sets' own hooks, as for a group below. A set whose layout is not
symmetric in the seam's plane and has ghosts there is refused on its
own, with that hint, unless it is only resized (`fs => nothing`). The
transfers themselves never cross the seam, and a pair stays valid, since
its sets' storage is replaced in place. The regridded mesh is conforming
at the seam, as [`balance!`](@ref) leaves it. A [`SetGroup`](@ref) (M25)
is regridded the same way, `group => schedules` with one schedule per
member as `GhostSchedule(group, operators)` builds them, filled as a
group before its members move, or `group => nothing` to resize its
members only; a group interpolated across its glues keeps the leaves on
a kinked glued face, as a set alone does. A group whose members have
boundary conditions of their own brings them as `group => (schedules,
hooks)`, `hooks` one hook for every member or a tuple of one per member,
in the members' order, as [`fill_ghosts!`](@ref)`(group, schedules;
boundary = hooks)` takes them: the fill before the transfer is that
call, and a member whose hook is `nothing` takes `boundary`, as a set
without one does. `group => (nothing, hooks)` is refused, since a group
only resized is never filled.

The target of every transfer is the new block's **own** range, whatever
the centering: along a vertex-like dimension its closed range, both face
planes (M22, "Closed blocks" in `CODE.md`); its ghosts are left to the
next [`fill_ghosts!`](@ref), as ghosts always are. A created block takes
its face planes from its parent, or its children, and two created
blocks agree on a common plane, since the fill before the transfer gives
every stored copy of a point, own or ghost, the value of the finest
level holding it; where a *kept* block holds the
same point at the finest level holding it, a second pass gives the
created copy the kept block's value, which is evolved where the created
one is interpolated. Stages W, P and 0 are not run, since they need the
schedule of the new mesh, which the application builds next: the first
[`fill_ghosts!`](@ref) with the rebuilt schedule runs them, so the order
is regrid, rebuild the schedule, fill, then [`gather!`](@ref), and the
state gathered is unified, as every stored state must be ("Copies in a
state" under "Closed blocks" in `CODE.md`). Where no hook prescribes a
wall, [`unify!`](@ref) on the working array does as well as the fill. A
`gather!` without either takes every copy as the transfer left it: the
copies of a point on one level equal, a coarse copy its fine primary's
restriction only to the operators' order along a cell-like dimension
(exactly along a vertex-like one), an odd variable on a reflecting wall
zero, and a prescribed wall's points of a refined block interpolated,
not the hook's. Building the schedule here to unify with it would double
the most expensive part of a regrid.

An element-centered set (M16, [`ElementLocal`](@ref) operators) is
refined by its elements' polynomials evaluated at the fine nodes and
coarsened by the exact `L²` projection, exact to the element's degree
and a left inverse of the refinement, and its transfer reads owned
points only, so it is not filled first and needs no hook.

Ghosts are filled from each schedule before that set's transfer, because
a prolongation stencil reads its parent's ghost layers; pass `boundary`
if the domain has outer faces (neither periodic, reflecting nor outflow
— those faces are filled by the schedule itself). A set whose boundary
condition differs from the others' — another `nvars`, which an
[`AllVariables`](@ref) hook is checked against, or other data — brings
its own hook as `fs => (schedule, hook)`, which replaces `boundary` for
that set's fill, and a group or a pair its members' hooks in its own
element, as above. `boundary` itself is one hook, the fallback of every
set that brings none; a tuple is refused, since it fits no set alone.
Write `fs => nothing` for a set that should only be **resized** — a
computed quantity such as a flux, which the next right-hand side
overwrites anyway, and whose ghost-free layout has no schedule to fill
it from. Afterwards every schedule is stale and the state vector has
changed length, so an application must rebuild both:

```julia
if regrid!(forest, fs => schedule; flags = flags, boundary = hook)
    schedule = GhostSchedule(fs, operators)
    fill_ghosts!(fs, schedule; boundary = hook)  # one value per point (M22)
    u = statevector(fs); gather!(u, fs)          # unified; reinit! the integrator
end
```

Over a forest of patches, if any set moved is interpolated across a
glue (`glue = :interpolate`), every block on a kinked glued face, and
every block the sets' glue stencils read, keeps its level: its flag, or
the buffer's, is dropped, and a refinement that 2:1 balance would carry
into it is refused, saying which block, so that no refinement boundary
reaches a glue. A turned face (a symmetry's seam) and a mirror keep
nothing. [`kept_blocks`](@ref) says which blocks these are before the
call. See "Finite differences across a glue" in `CODE.md`.

Set `transfer = false` to rebuild the mesh and storage without moving
data at all — what the initial-data cycle wants, since it re-evaluates
the initial data on the new mesh instead (see
[`adapt_to_initial_data!`](@ref)).

Over a forest distributed between ranks (M7) the call is collective:
every rank makes it, with the same field sets, schedules, `buffer` and
`transfer`, and `flags` holds one entry per **local** block, as
[`flag_blocks`](@ref) and [`firing_boxes`](@ref) produce them. The ranks
gather the flags into the global vector, complete it identically, and
so arrive at the same leaves and return the same `Bool`. The new leaves
are split over the ranks afresh, and the transfer moves each block to
its new owner: its old owner — the owner of the parent for a refined
block, of each child for a coarsened one — evaluates the transfer and
sends the result. Every block comes out bit for bit as a serial regrid
writes it, whatever the number of ranks. An argument that some ranks'
checks refuse is refused on all of them, and so is a forest that
differs between ranks; see "Distributed meshes" in `CODE.md`.
"""
function regrid!(forest::Forest{D}, pairs;
                 flags::AbstractVector, buffer::Integer=0, boundary=nothing,
                 transfer::Bool=true) where {D}
    # One element alone, or a bare `RotationPair` or `SetGroup`, which the
    # checks refuse with the form it takes rather than iterate.
    sets = pairs isa Union{Pair,RotationPair,SetGroup} ? (pairs,) : pairs
    # The checks run on every rank, and a refusal on any of them is
    # raised on all of them, together with the forest digest: one
    # `allgather` over a distributed forest, nothing serially (M7).
    marks = collective_checks(forest, "regrid!") do
        check_regrid(forest, sets, flags, buffer, transfer, boundary)
    end
    comm = forest.comm
    distributed = isdistributed(forest)
    # Each rank flagged its own blocks; the decision is made over all of
    # them, replicated, so every rank arrives at the same new leaves and
    # returns the same answer. The buffer's neighbour search is the one
    # part that is not replicated: each rank searches from its own
    # sources, and the recruits are gathered (`regrid_marks`).
    allmarks = distributed ? allgatherv(comm, marks) : marks

    oldleaves = copy(forest.leaves)
    flagged = regrid_marks(forest, allmarks, marks, buffer)
    # A set interpolated across a glue (M20) keeps every leaf on a glued
    # face at its level: their marks are dropped here, and a change that
    # balance carries into one of them is refused. Replicated, so every
    # rank decides alike.
    guarded = ispatched(forest) && Base.inferencebarrier(glue_guarded)(forest, sets)::Bool
    # So does every leaf the sets' glue stencils read, their sources and
    # the neighbors that fill the ghosts they read.
    read = guarded ? Base.inferencebarrier(glue_read_leaves)(forest, sets)::Vector{Int} :
           Int[]
    guarded && Base.inferencebarrier(keep_glued!)(flagged, forest, read)
    newleaves = completed_leaves(forest, flagged)
    guarded && Base.inferencebarrier(check_glue_kept)(forest, newleaves, read)
    newleaves == oldleaves && return false

    # The partitions before and after: this rank's old leaves, which its
    # field sets store now, and its new ones (`blockrange` of the forest
    # once it holds `newleaves`).
    nold, nnew = length(oldleaves), length(newleaves)
    P, rank = commsize(comm), commrank(comm)
    oldrange = blockrange(forest)
    newrange = equalsplit(nnew, P, rank + 1)
    oldowner(i) = equalsplit_part(nold, P, Int(i)) - 1
    newowner(j) = equalsplit_part(nnew, P, Int(j)) - 1
    sources = nothing                            # classified once, on first use
    keptsets = FieldSet[]                        # the sets the second stage runs on
    # The kept-over-created pairs, per set of staggers, on first use.
    kept = Dict{Tuple{NTuple{D,Int},Bool},TransferPairs{D}}()

    for (fs, sched, fill, hook) in regrid_steps(sets)
        # Per field set, not once from the first one: nothing says two
        # field sets over the same forest share a backend, a ghost width,
        # or an operator family.
        backend = get_backend(fs.work)
        move = transfer && sched !== nothing
        # An element set (M16) is not filled: its transfer reads owned
        # points only. The choice is the layout's, which every rank
        # agrees on (`check_regrid_set!`), so no rank waits in a fill the
        # others skip.
        if move && fill !== nothing && fs.P == 0
            # Prolongation from a parent reaches into that parent's ghost
            # layers, so they have to hold data before anything moves.
            # Over a distributed forest this is the distributed fill, so a
            # parent's ghosts are current on its owner. A `RotationPair`
            # is filled as a pair before either of its sets moves (M12).
            fill_ghosts!(fill.first, fill.second; boundary=fill_hook(hook, boundary))
        end
        stored = storedsize(forest.N, fs.G, staggers(fs))
        fresh = similar(fs.work, stored..., fs.nvars, length(newrange))
        zerofill!(fresh, backend)
        if move
            sources === nothing && (sources = regrid_sources(oldleaves, newleaves;
                                                             oldrange=oldrange,
                                                             newrange=newrange))
            stage = regrid_stage(eltype(fs.work), forest.N, fs.G, staggers(fs),
                                 sched.operators, backend, sources; P=fs.P,
                                 oldrange=oldrange,
                                 newrange=newrange, nold=nold, nnew=nnew,
                                 oldowner=oldowner, newowner=newowner)
            # The transfer moves every cell in the domain, so it is
            # threaded the same way a ghost phase is — its groups are
            # just as uneven, a whole block against a single child — and
            # by owner of the *new* block, which is also the thread that
            # zeroed it above and will compute on it next. Over a
            # distributed forest it is one stage, which is also the
            # repartitioning: a kept block whose owner changes is a copy
            # between ranks.
            sends = run_stages!(fresh, fs.work, fs.nvars, nothing, [stage], 1:1,
                                stage.locals, forest, backend, nothing, (fs.work,),
                                BY_OWNER)
            sends === nothing || waitall(comm, sends)
            # The stage lives for this call, so its buffers go back to the
            # forest's pool now that nothing is in flight, for the next
            # field set's stage or the next regrid to take.
            stage.remote === nothing || release_stage!(forest, stage.remote)
            any(==(1), staggers(fs)) && push!(keptsets, fs)
        end
        fs.work = fresh
    end

    # A set with a vertex-like dimension (M22): the kept blocks' copies of a
    # shared point over the created blocks' at the finest level holding it
    # (`regrid_kept_pairs`), once every set has moved, from the new arrays,
    # where a kept block's points are its old ones bit for bit; across a
    # rotating seam an odd orientation reads a `RotationPair`'s partner,
    # and across a glue that exchanges axes a group's member another
    # member (M25), through the group's tables, which is why the pass waits
    # for every set.
    if !isempty(keptsets)
        view = leaves_view(forest, newleaves)
        tables = IdDict{Any,Any}()
        for p in sets
            x = p.first
            x isa FieldSet && continue
            g = group_of(x)
            works = map(fs -> fs.work, g.sets)
            for (m, fs) in enumerate(g.sets)
                tables[fs] = (g.tables[m], works)
            end
        end
        for fs in keptsets
            c = staggers(fs)
            backend = get_backend(fs.work)
            # A set interpolated across its glues has no copy across one.
            across = !interpolates(view, fs.glue)
            pairs = get!(kept, (c, across)) do
                among = distributed ? kept_candidates(view, newleaves, oldleaves, newrange) :
                        nothing
                regrid_kept_pairs(view, oldleaves, newleaves, c; among=among,
                                  acrossglue=across)
            end
            second = regrid_kept_stage(eltype(fs.work), view, fs.G, c, backend, pairs;
                                       newrange=newrange, nnew=nnew, newowner=newowner)
            settables, srcs = get(tables, fs, (fs.tables, (fs.work,)))
            sends = run_stages!(fs.work, fs.work, fs.nvars, settables, [second], 1:1,
                                second.locals, forest, backend, nothing, srcs,
                                BY_OWNER)
            sends === nothing || waitall(comm, sends)
            second.remote === nothing || release_stage!(forest, second.remote)
        end
    end

    rebuild_leaves!(forest, newleaves)
    return true
end

# The field sets `regrid!` moves, in order, each with its schedule, what
# to fill before its transfer, and its own boundary hook (`nothing` for
# the call's `boundary`): itself with its schedule, or for the first set
# of a `RotationPair` the pair with both schedules, which fills the
# second set too, so that it moves without a fill of its own, and for the
# first member of a `SetGroup` the group (M25). The transfers are δ = 0
# and never cross the seam or a glue, so once every member's ghosts are
# current the members move independently.
function regrid_steps(sets)
    steps = Tuple{FieldSet,Any,Any,Any}[]
    for (x, s) in sets
        if x isa Union{RotationPair,SetGroup}
            # A group's (M25) as a pair's: the first member fills them all,
            # with the members' own hooks where the element brings them
            # (AMR-22).
            scheds, hooks = members_schedules_hooks(x, s)
            for (m, fs) in enumerate(members_of(x))
                fill = m == 1 && scheds !== nothing ? x => scheds : nothing
                push!(steps, (fs, scheds === nothing ? nothing : scheds[m], fill,
                              m == 1 ? hooks : nothing))
            end
        else
            sched, hook = set_schedule_hook(s)
            push!(steps, (x, sched, x => sched, hook))
        end
    end
    return steps
end

# The M6 form, so that a caller written against it gets told what moved
# rather than a `MethodError` on a three-argument `regrid!`.
regrid!(::Forest, ::Any, ::GhostSchedule; kwargs...) = throw(ArgumentError(
    "regrid! now takes `fs => schedule` pairs rather than field sets and one " *
    "shared schedule: write `regrid!(forest, fs => schedule; flags = ...)`. A " *
    "schedule belongs to a layout (G, element type, backend) from M8 on, and " *
    "different field sets over one forest have different layouts."))

"""
    adapt_to_initial_data!(fs, operators; initial, flag, buffer=0, maxpasses=10,
                           boundary=nothing)
    adapt_to_initial_data!(pair::RotationPair, operators; initial, flag, …)
    adapt_to_initial_data!(group::SetGroup, operators; initial, flag, …)
    adapt_to_initial_data!(pairs::Tuple; initial::Tuple, flag, …)

Run the initialization cycle from `CODE.md`: fill the initial data, flag,
regrid, then **re-evaluate** the initial data on the new mesh rather than
interpolating it, and repeat until the hierarchy stops changing.

Re-evaluating is the point: interpolating initial data onto a newly
refined block would bake in the coarse mesh's resolution, so the
refinement would never buy anything.

`initial` is an `(x, v) -> value` callback as
[`fill_by_coordinates!`](@ref) takes — or an [`AllVariables`](@ref)`(f)`
with `f(x) -> vals`, which the cycle simply hands on, and which is what
an initial state definable only as a whole needs; `buffer` is passed on
to [`regrid!`](@ref). Returns `(schedule, passes, converged)`;
`converged` is `false` if the hierarchy was still changing when
`maxpasses` ran out. The cycle ends with a fill of the data on the final
mesh, with `boundary`, so the working array is unified and a `gather!`
gives the unified state a run starts from ("Copies in a state" under
"Closed blocks" in `CODE.md`).

The criterion is given exactly one of two ways:

- `flag`, a `(b, key) -> RegridFlag` (or `(b, key) -> (flag, box)`)
  callback as [`flag_blocks`](@ref) takes — the host form;
- `flags`, a callable `fs -> flagvector` producing the whole vector at
  once. This is what a device-side criterion wants, since it reduces
  every block in one kernel: `flags = fs -> map(..., firing_boxes(fires, fs))`.
  See [`firing_boxes`](@ref).

The schedule is rebuilt from `fs` itself, so it carries that field set's
ghost width, element type and backend — a device-resident field set
adapts without anything further. A set interpolated across a glue (M20)
needs the application's atlas for its schedules: pass `atlas`, as to
[`GhostSchedule`](@ref); the first and the third form take it.

Over a forest with a rotating seam (M12) a set whose layout is not
symmetric in the seam's plane, and that has ghosts there, adapts
together with its partner, through the second form: `pair` is a
[`RotationPair`](@ref), filled as a pair in every pass, `initial` is one
callback for both sets or a tuple of two, `flags` receives the pair, and
`boundary` is one hook or a tuple of two, as for
[`fill_ghosts!`](@ref). It returns `((schedule_a, schedule_b), passes,
converged)`. A [`SetGroup`](@ref) (M25) adapts the same way, `initial`
one callback for every member or a tuple of one per member, `flags`
receiving the group, `atlas` as for the first form; it returns the
tuple of the members' schedules.

Several field sets over one forest adapt together through the third
form, so that the criterion may read all of them and every set is
re-evaluated on the final mesh:

```julia
(schedules, passes, converged) = adapt_to_initial_data!(
    (matter => ops, metric => (ops, metric_hook), flux => nothing);
    initial = (matter_data, metric_data, nothing),
    flags = sets -> my_flags(sets...))
```

Each element of `pairs` is `fs => operators`, `fs => (operators, hook)`
with a boundary hook of the set's own that replaces `boundary` — sets
with different `nvars` cannot share one [`AllVariables`](@ref) hook — or
`fs => nothing` for a set that is only resized, as in
[`regrid!`](@ref). `initial` has one entry per element: a callback as
above, or `nothing` exactly for the sets that are only resized. Every
set with data is refilled after every pass, and its ghosts are filled
before the criterion runs; `flags` receives the tuple of field sets, in
the order of `pairs`. It returns `(schedules, passes, converged)` with
one schedule per element, `nothing` for a set only resized.

A [`SetGroup`](@ref) or a [`RotationPair`](@ref) is an element too,
whose members cannot be filled alone: `group => operators`, `group =>
(operators, hooks)` with one hook for every member or a tuple of one per
member, a member whose hook is `nothing` taking `boundary`, or `group =>
nothing`. Its `initial` entry is one callback for every member or a
tuple of one per member; `flags` receives the group or the pair itself
in its slot, and its schedules come back as a tuple in its place.
`boundary` is one hook: a tuple of hooks belongs in a group's element.
The hooks run in the cycle's fills, before the criterion and on the
final mesh, not in its `regrid!`, which moves no data.

Over a distributed forest (M7) the cycle is collective, as every
[`regrid!`](@ref) in it is: `flag` is called for this rank's blocks,
`flags` returns the flags of this rank's blocks, and every rank leaves
with the same mesh after the same number of passes. A rank may start
without blocks, as all but one do from a single leaf.
"""
function adapt_to_initial_data!(fs::FieldSet{T,D}, operators::Operators;
                                initial, flag=nothing, flags=nothing,
                                buffer::Integer=0, maxpasses::Integer=10,
                                boundary=nothing, atlas=nothing) where {T,D}
    criterion = adapt_criterion(flag, flags)
    forest = fs.forest
    schedule = GhostSchedule(fs, operators; atlas=atlas)
    fill_by_coordinates!(initial, fs)

    for pass in 1:maxpasses
        fill_ghosts!(fs, schedule; boundary=boundary)
        changed = regrid!(forest, fs => schedule; flags=criterion(fs), buffer=buffer,
                          boundary=boundary, transfer=false)
        schedule = GhostSchedule(fs, operators; atlas=atlas)
        fill_by_coordinates!(initial, fs)
        if !changed
            # The data on the final mesh, unified: a `gather!` gives a
            # unified state ("Copies in a state" in CODE.md).
            fill_ghosts!(fs, schedule; boundary=boundary)
            return (schedule, pass, true)
        end
    end
    fill_ghosts!(fs, schedule; boundary=boundary)
    return (schedule, Int(maxpasses), false)
end

# The pair form (M12): the same cycle over both sets of a `RotationPair`,
# filled as a pair, since the criterion may read ghosts across the seam,
# and each set's ghosts there are the other's data.
function adapt_to_initial_data!(pair::RotationPair, operators::Operators;
                                initial, flag=nothing, flags=nothing,
                                buffer::Integer=0, maxpasses::Integer=10,
                                boundary=nothing)
    inits = initial isa Tuple ? initial : (initial, initial)
    length(inits) == 2 || throw(ArgumentError(
        "initial for a RotationPair is one callback for both sets or a tuple of two, " *
        "one per set; got a tuple of $(length(inits))"))
    build() = (GhostSchedule(pair.a, operators), GhostSchedule(pair.b, operators))
    return adapt_members!(pair, build, inits, adapt_criterion(flag, flags), buffer,
                          maxpasses, boundary)
end

# The group form (M25): the same cycle over a `SetGroup`'s members, filled
# as a group, since a member's ghosts across a glue that exchanges axes are
# another member's data.
function adapt_to_initial_data!(group::SetGroup, operators::Operators;
                                initial, flag=nothing, flags=nothing,
                                buffer::Integer=0, maxpasses::Integer=10,
                                boundary=nothing, atlas=nothing)
    M = length(group)
    inits = initial isa Tuple ? initial : ntuple(_ -> initial, M)
    length(inits) == M || throw(ArgumentError(
        "initial for a SetGroup is one callback for every member or a tuple of one " *
        "per member, $M; got a tuple of $(length(inits))"))
    build() = GhostSchedule(group, operators; atlas=atlas)
    return adapt_members!(group, build, inits, adapt_criterion(flag, flags), buffer,
                          maxpasses, boundary)
end

# The cycle of a pair or a group: every member filled with its initial
# data, the whole filled before the criterion runs, regridded together.
function adapt_members!(x, build, inits, criterion, buffer, maxpasses, boundary)
    sets = members_of(x)
    forest = first(sets).forest
    refill() = foreach((init, fs) -> fill_by_coordinates!(init, fs), inits, sets)
    schedules = build()
    refill()
    for pass in 1:maxpasses
        fill_ghosts!(x, schedules; boundary=boundary)
        # The hooks, one or one per member, go in the element (AMR-22);
        # without a transfer nothing is filled, so they never run.
        changed = regrid!(forest, x => (schedules, boundary); flags=criterion(x),
                          buffer=buffer, transfer=false)
        schedules = build()
        refill()
        if !changed
            fill_ghosts!(x, schedules; boundary=boundary)   # unified, as above
            return (schedules, pass, true)
        end
    end
    fill_ghosts!(x, schedules; boundary=boundary)
    return (schedules, Int(maxpasses), false)
end

# The several-set form (for TreeGRRMHD): the same cycle over every set of
# the tuple, each filled with its own initial data and its own hook, and
# the forest regridded once per pass for all of them. A group or a pair
# is an element as in `regrid!` (TreeGRRMHD's AMR-23): its members filled
# with their callbacks and as a whole with their hooks, the criterion
# handed the group or the pair itself in its slot.
function adapt_to_initial_data!(pairs::Tuple{Vararg{Pair}}; initial::Tuple,
                                flag=nothing, flags=nothing, buffer::Integer=0,
                                maxpasses::Integer=10, boundary=nothing, atlas=nothing)
    criterion = adapt_criterion(flag, flags)
    # As in `regrid!` (AMR-22): a tuple of hooks is a group's or a pair's,
    # and belongs in its element.
    boundary isa Tuple && throw(ArgumentError(
        "the several-set form's `boundary` is one hook, the one every set that brings " *
        "none of its own is filled with; got a tuple of $(length(boundary)). A group or " *
        "a RotationPair brings a hook per member in its own element, `group => " *
        "(operators, hooks)`, and a set its own as `fs => (operators, hook)`."))
    entries = adapt_entries(pairs, initial)
    sets = map(e -> e.x, entries)
    forest = adapted_forest(sets)
    build() = map(e -> e.ops === nothing ? nothing : adapt_schedule(e.x, e.ops, atlas),
                  entries)
    refill() = foreach(e -> e.init === nothing || adapt_refill!(e.x, e.init), entries)
    function fillall()
        for (e, sched) in zip(entries, schedules)
            sched === nothing && continue
            # A member without a hook of its own takes `boundary`, as in
            # `regrid!` (AMR-22).
            fill_ghosts!(e.x, sched; boundary=fill_hook(e.hook, boundary))
        end
    end
    schedules = build()
    refill()

    for pass in 1:maxpasses
        fillall()
        # Without a transfer nothing is filled, so the elements need no
        # hooks here: they act in the cycle's own fills.
        changed = regrid!(forest, map((e, sched) -> e.x => sched, entries, schedules);
                          flags=criterion(sets), buffer=buffer, transfer=false)
        schedules = build()
        refill()
        if !changed
            fillall()                          # unified, as in the one-set form
            return (schedules, pass, true)
        end
    end
    fillall()
    return (schedules, Int(maxpasses), false)
end

# The schedules of an element of the several-set form, and its refill from
# the initial data, member by member for a group or a pair: a pair's as
# its one-set form builds them, a set's each its own.
adapt_schedule(fs::FieldSet, ops, atlas) = GhostSchedule(fs, ops; atlas=atlas)
adapt_schedule(group::SetGroup, ops, atlas) = GhostSchedule(group, ops; atlas=atlas)
adapt_schedule(pair::RotationPair, ops, atlas) =
    (GhostSchedule(pair.a, ops; atlas=atlas), GhostSchedule(pair.b, ops; atlas=atlas))
adapt_refill!(fs::FieldSet, init) = fill_by_coordinates!(init, fs)
adapt_refill!(x::Union{SetGroup,RotationPair}, inits::Tuple) =
    foreach((init, fs) -> fill_by_coordinates!(init, fs), inits, members_of(x))

# The elements of the several-set form, checked and taken apart: each
# set, group or pair with its operators (or `nothing`), its own hook (a
# tuple of one per member for a group or a pair, `nothing` for a member
# that takes `boundary`), and its initial data (a tuple of one callback
# per member for a group or a pair).
function adapt_entries(pairs::Tuple, initial::Tuple)
    isempty(pairs) && throw(ArgumentError(
        "adapt_to_initial_data! needs at least one `fs => operators` element"))
    length(initial) == length(pairs) || throw(ArgumentError(
        "initial has $(length(initial)) entries for $(length(pairs)) elements: give " *
        "one callback per set (one per member, or one for every member, for a group " *
        "or a pair), in the order of the pairs, and `nothing` for an element that is " *
        "only resized"))
    forest = nothing
    return ntuple(length(pairs)) do i
        p = pairs[i]
        x = p.first
        x isa Union{FieldSet,SetGroup,RotationPair} || throw(ArgumentError(
            "element $i is a `$(typeof(x)) => …`; the several-set form takes " *
            "`fs => operators` with a FieldSet, `group => operators` with a SetGroup, " *
            "or `pair => operators` with a RotationPair"))
        for fs in members_of(x)
            forest === nothing && (forest = fs.forest)
            fs.forest === forest || throw(ArgumentError(
                "field set $i is over a different forest from field set 1: the sets " *
                "adapt together, so they must share the forest"))
        end
        what = x isa FieldSet ? "fs" : x isa SetGroup ? "group" : "pair"
        hookform = x isa FieldSet ? "(operators, hook)` with a boundary hook of the " *
                                    "set's own" :
                   "(operators, hooks)` with one boundary hook for every member or a " *
                   "tuple of one per member"
        s = p.second
        ops, hook = s isa Operators ? (s, nothing) :
                    s === nothing ? (nothing, nothing) :
                    s isa Tuple{Operators,Any} ? (s[1], s[2]) :
                    throw(ArgumentError(
                        "element $i is `$what => ` a $(typeof(s)); write " *
                        "`$what => operators`, `$what => $hookform, or `$what => " *
                        "nothing` for $(x isa FieldSet ? "a set" : "members") that " *
                        "only resize"))
        init = initial[i]
        (ops === nothing) == (init === nothing) || throw(ArgumentError(
            ops === nothing ?
            "element $i is only resized (`$what => nothing`) but has initial data: an " *
            "element without operators has no schedule to fill ghosts with, so give it " *
            "operators, or `nothing` as its initial data" :
            "element $i has operators but `nothing` as its initial data: the cycle " *
            "re-evaluates every element with operators on each new mesh, so give it a " *
            "callback, or write `$what => nothing` to resize it only"))
        x isa FieldSet && return (x=x, ops=ops, hook=hook, init=init)
        # A group or a pair: a hook and a callback for every member, or a
        # tuple of one per member, as its one-set form takes them.
        M = length(members_of(x))
        hooks = hook isa Tuple ? hook : hook === nothing ? nothing : ntuple(_ -> hook, M)
        hooks === nothing || length(hooks) == M || throw(ArgumentError(
            "the hooks of element $i are one hook for every member or a tuple of one " *
            "per member, in the members' order, as `fill_ghosts!` takes them: got a " *
            "tuple of $(length(hooks)) for $M members"))
        init === nothing && return (x=x, ops=ops, hook=hooks, init=nothing)
        inits = init isa Tuple ? init : ntuple(_ -> init, M)
        length(inits) == M || throw(ArgumentError(
            "the initial data of element $i is one callback for every member or a " *
            "tuple of one per member, in the members' order: got a tuple of " *
            "$(length(inits)) for $M members"))
        return (x=x, ops=ops, hook=hooks, init=inits)
    end
end

# The criterion of `adapt_to_initial_data!` as a callable of what is
# adapted, a field set or a pair, from exactly one of its two forms.
function adapt_criterion(flag, flags)
    (flag === nothing) == (flags === nothing) && throw(ArgumentError(
        "pass exactly one of `flag` (a (b, key) callback, evaluated per block on " *
        "the host) and `flags` (a callable producing the whole flag vector, which " *
        "is what a device-side criterion built on `firing_boxes` produces)"))
    return flags === nothing ? (f -> flag_blocks(flag, adapted_forest(f))) : flags
end

adapted_forest(fs::FieldSet) = fs.forest
adapted_forest(pair::RotationPair) = pair.a.forest
adapted_forest(group::SetGroup) = first(group.sets).forest
adapted_forest(sets::Tuple) = adapted_forest(first(sets))

"""
    total_mass(fs::FieldSet, var=1)

The volume integral of one variable over the domain — `Σ hᴰ u` over
every interior cell, with each block weighted by its own cell volume.
For an element-centered set (M16) it is the Gauss–Lobatto quadrature,
each node weighted by the tensor product of `(P+1)ŵᵢ/2` times `hᴰ`.
It is a value of the set's own type: complex for a complex set, a vector
for a set of vectors.

What [`regrid!`](@ref) does to this depends on the operator family:

- With [`Conservative`](@ref OperatorFamily) operators it is preserved to roundoff for
  **any** field. Restriction is the exact volume average, and
  prolongation reconstructs over the coarse cell preserving its average,
  so a parent's children always average back to it.
- With [`PointValue`](@ref OperatorFamily) operators it is preserved only for fields the
  operators reproduce exactly. Coarsening alone still conserves any
  field — order-2 restriction is the `2^D` average — but refinement does
  not: prolongation is not locally conservative, and at a refinement
  boundary the fine region draws on neighbor values through the parent's
  ghosts without those neighbors giving anything up.
- With [`ElementLocal`](@ref) operators, on an element set, it is
  preserved to roundoff for any field: refinement evaluates the coarse
  element's polynomial at the fine nodes, and coarsening is the exact
  `L²` projection of the fine elements' polynomials, both of which keep
  the integral the Gauss–Lobatto quadrature takes of an element's
  polynomial.
"""
function total_mass(fs::FieldSet{T,D}, var::Integer=1) where {T,D}
    forest = fs.forest
    S = sumtype(T)
    # A volume-weighted `mesh_mapreduce`: one value per block, scaled by
    # its cell volume and summed on the host, so on the CPU the answer
    # does not move when the thread count does (M5). That exactness is
    # how it is written, not what is promised: a sum is guaranteed to
    # roundoff only, and the suite asserts exactly that on a device,
    # where the lanes split the cells differently.
    # `realtype(T)` inline, not a local: see `volume_weighted_norm`.
    cellvolume(key) = spacing(realtype(T), forest, key)^D
    # The trapezoid's weights along a vertex-like dimension (M22).
    any(==(:vertex), fs.centering) &&
        return combine_blocks(+, zero(S), fs,
                              trapezoid_quadrature_barrier(identity, S, fs.work, fs, fs.G,
                                                           _varrange(var, fs.nvars)),
                              cellvolume)
    fs.P == 0 && return mesh_mapreduce(identity, +, zero(S), fs; vars=var,
                                       weight=cellvolume)
    # An element set's nodes are weighted by the GLL quadrature (M16).
    vars = _varrange(var, fs.nvars)
    values = element_quadrature_barrier(identity, S, fs.work, fs, fs.G, vars)
    return combine_blocks(+, zero(S), fs, values, cellvolume)
end
