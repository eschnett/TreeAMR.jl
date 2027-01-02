# Two clocks: which points each stage of a subcycled step needs.
#
# Experimental. With two clocks the slow blocks take one Runge–Kutta step
# of `H` and the fast ones two of `H/2`: two complete calculations from one
# synchronized state, which overlap at the change of clock ("Two clocks" in
# CODE.md; SUBCYCLING-FD.md has the design). This file decides where each
# stage of the two has to run, and builds what running it takes: the points
# where the right-hand side is evaluated, as boxes batched by shape, the
# points where the stage value has to be known, and a `GhostSchedule` with
# the transfers that fill what the stage reads. It runs nothing; `points.jl`
# has what runs a stage.
#
# The sets are found backwards from the points a calculation's result is
# kept at, through the schedule's own transfers: a stage's evaluations read
# a stencil's reach around them, a ghost among those is written by one
# transfer, and that transfer reads a box of its source. So the pass asks
# the tree nothing: corners, walls and levels are what the neighbor search
# already made of them, and whatever a later transfer kind reads is read
# here through its stencils too.
#
# Everything is a set of stored points of blocks, kept as a short list of
# boxes per block. A transfer maps a box to a box, dimension by dimension,
# which is what `stage_groups` relies on as well. While marks are being
# collected a list may hold boxes that overlap; where a set becomes a
# launch it is rewritten as disjoint boxes (`disjoint_boxes`), which depend
# on the set alone and not on the order it was collected in, so that a plan
# is the same whatever the thread count and the order of a schedule's
# groups.

# --- The clocks -----------------------------------------------------------

"""
    BlockClocks(forest; fast = key -> Bool)

**Experimental.** Which blocks of `forest` step fast and which slow, for
subcycling with two clocks: a slow block takes one step of `H` where a
fast one takes two of `H/2`. `fast` is asked once per leaf, with its
[`MortonKey`](@ref); the usual choice is a refinement level,
`fast = key -> level(key) >= 3`. A uniform mesh may have two clocks too.

*A block is never slower than a coarser block it touches*, across a face,
an edge or a corner, periodic wraps included: this is checked, and refused
with the two blocks named. The point the two share is held by the finer
block, whose value every other copy takes, so its result has to be the
fast one's; and the finer block is the one whose spacing asks for the
smaller step.

`H` is the application's choice. [`minimum_spacing`](@ref)`(clocks)` gives
the smallest spacing on each clock, as `(; slow, fast)`. `H` has to satisfy
the time step condition on the slow blocks and `H/2` on the fast ones, so
it goes with `min(slow, 2fast)`. A clock without blocks limits nothing: its
spacing is `Inf`.

The clocks belong to the forest's leaves as they were, like a
[`GhostSchedule`](@ref): after a regrid [`isstale`](@ref) is true and they
have to be built again. A forest distributed between ranks is refused so
far.
"""
struct BlockClocks{D,R}
    forest::Forest{D,R}
    generation::Int
    fast::Vector{Bool}                 # by leaf
end

function BlockClocks(forest::Forest{D,R}; fast=nothing) where {D,R}
    fast === nothing && throw(ArgumentError(
        "BlockClocks has no default clocks: pass `fast`, a function of a block's key " *
        "that says whether it takes two steps of H/2, such as " *
        "`fast = key -> level(key) >= 3`. Which blocks are worth a clock of their own " *
        "depends on the mesh and on the cost of a right-hand side, neither of which " *
        "has a sensible default."))
    check_undistributed(forest, "BlockClocks")
    isfast = Vector{Bool}(undef, nleaves(forest))
    for (j, k) in enumerate(forest.leaves)
        x = fast(k)
        x isa Bool || throw(ArgumentError(
            "`fast` must return `true` or `false` for every block, got $(repr(x)) for " *
            "$k: there are two clocks, H and H/2, and no more so far."))
        isfast[j] = x
    end
    check_clocks(forest, isfast)
    return BlockClocks{D,R}(forest, generation(forest), isfast)
end

isstale(c::BlockClocks) = generation(c.forest) != c.generation

function minimum_spacing(::Type{T}, c::BlockClocks) where {T}
    isstale(c) && throw(ArgumentError(
        "the forest changed since these clocks were built (generation " *
        "$(c.generation) -> $(generation(c.forest))); build them again"))
    finest(isfast) = maximum((level(k) for (k, f) in zip(c.forest.leaves, c.fast)
                              if f == isfast); init=-1)
    h(lvl) = lvl < 0 ? T(Inf) : spacing(T, c.forest, lvl)
    return (; slow=h(finest(false)), fast=h(finest(true)))
end
minimum_spacing(c::BlockClocks{D,R}) where {D,R} = minimum_spacing(R, c)

function Base.show(io::IO, c::BlockClocks{D}) where {D}
    n = count(c.fast)
    print(io, "BlockClocks{", D, "}(", length(c.fast) - n, " slow and ", n,
          " fast blocks", isstale(c) ? ", stale" : "", ")")
end

check_undistributed(forest::Forest, what::AbstractString) =
    isdistributed(forest) && throw(ArgumentError(
        "$what does not support a forest distributed between ranks yet: which points " *
        "a stage needs is found by following the transfers backwards, and those that " *
        "cross ranks would have to be asked for by message. Use one process."))

# Rule 1: no slow block touches a coarser fast one. Only a slow block that
# is finer than some fast one can, so clocks chosen by level ask the tree
# nothing.
function check_clocks(forest::Forest{D}, isfast::Vector{Bool}) where {D}
    any(isfast) || return nothing
    coarsest = minimum(level(k) for (k, f) in zip(forest.leaves, isfast) if f)
    suspects = [j for (j, k) in enumerate(forest.leaves) if !isfast[j] && level(k) > coarsest]
    isempty(suspects) && return nothing
    dirs = alldirections(Val(D))
    offender = zeros(Int, length(suspects))
    threaded_foreach(length(suspects)) do i
        k = forest.leaves[suspects[i]]
        for δ in dirs, nbr in last(oriented_neighbors(forest, k, δ))
            level(nbr) < level(k) || continue
            j = find_leaf(forest, nbr)
            isfast[j] && (offender[i] = j; return)
        end
    end
    i = findfirst(!iszero, offender)
    i === nothing && return nothing
    throw(ArgumentError(
        "block $(forest.leaves[suspects[i]]) is slow but touches the coarser fast block " *
        "$(forest.leaves[offender[i]]). A block must not be slower than a coarser block " *
        "it touches across a face, an edge or a corner: the finer block's value is the " *
        "one every copy of a shared point takes, so it has to be a fast one, and the " *
        "finer block needs the smaller step anyway. Make it fast too, or its coarser " *
        "neighbor slow."))
end

# --- Boxes ------------------------------------------------------------------

meet(a::Box{D}, b::Box{D}) where {D} = ntuple(d -> intersect(a[d], b[d]), Val(D))
within(a::Box{D}, b::Box{D}) where {D} =
    all(ntuple(d -> first(b[d]) <= first(a[d]) && last(a[d]) <= last(b[d]), Val(D)))
isvoid(a::Box) = any(isempty, a)

# Add `box` to a list, dropping whichever boxes another one covers: most of
# what is marked on a block is marked many times over, by each neighbour
# that reads it.
function mark!(list::Vector{Box{D}}, box::Box{D}) where {D}
    for b in list
        within(box, b) && return list
    end
    filter!(b -> !within(b, box), list)
    push!(list, box)
    return list
end

# The set `boxes` covers, as disjoint boxes: painted on the grid of all their
# edges, then taken apart greedily, each box as long as the set allows from
# the first point left, along dimension 1, then 2, and so on. A box ends
# where the set does and not where a painted box did, so the result is a
# function of the set.
function disjoint_boxes(boxes::Vector{Box{D}}) where {D}
    length(boxes) <= 1 && return boxes
    edges = ntuple(Val(D)) do d
        e = Int[]
        for b in boxes
            push!(e, first(b[d]), last(b[d]) + 1)
        end
        unique!(sort!(e))
    end
    painted = fill(false, ntuple(d -> length(edges[d]) - 1, Val(D)))
    for b in boxes
        cells = ntuple(Val(D)) do d
            searchsortedfirst(edges[d], first(b[d])):(searchsortedfirst(edges[d],
                                                                        last(b[d]) + 1) - 1)
        end
        painted[cells...] .= true
    end
    out = Box{D}[]
    for I in CartesianIndices(painted)
        painted[I] || continue
        cells = ntuple(d -> I[d]:I[d], Val(D))
        for d in 1:D
            while last(cells[d]) < size(painted, d)
                next = Base.setindex(cells, (last(cells[d]) + 1):(last(cells[d]) + 1), d)
                all(view(painted, next...)) || break
                cells = Base.setindex(cells, first(cells[d]):last(next[d]), d)
            end
        end
        painted[cells...] .= false
        push!(out, ntuple(d -> edges[d][first(cells[d])]:(edges[d][last(cells[d]) + 1] - 1),
                          Val(D)))
    end
    return out
end

# A set of points per block. Sets of primaries are disjoint and share the
# very list of `all primaries of block b` where they hold them all, so that
# whether a block is wholly in a set is one comparison (`===`), and the cost
# of the pass follows the area of the change of clock.
const BlockSets{D} = Vector{Vector{Box{D}}}

npoints(set::BlockSets) = sum(l -> sum(b -> prod(length, b), l; init=0), set; init=0)
isnone(set::BlockSets) = all(isempty, set)
iswhole(set::BlockSets, primaries::BlockSets) =
    all(b -> set[b] === primaries[b], eachindex(set))

# The union of sets of primaries, disjoint again.
function union_sets(sets::Vector{BlockSets{D}}, primaries::BlockSets{D}) where {D}
    length(sets) == 1 && return only(sets)
    out = BlockSets{D}(undef, length(primaries))
    plan_foreach(length(out)) do b
        if any(s -> s[b] === primaries[b], sets)
            out[b] = primaries[b]
        else
            marks = Box{D}[]
            for s in sets, box in s[b]
                mark!(marks, box)
            end
            out[b] = settle(marks, primaries[b])
        end
    end
    return out
end

# A block's marked points as disjoint boxes, and as the block's own list of
# primaries where that is what they are.
function settle(marks::Vector{Box{D}}, all::Vector{Box{D}}) where {D}
    boxes = disjoint_boxes(marks)
    return boxes == all ? all : boxes
end

# The pieces of a closed box that `bits` names (`PrimaryMask`), as disjoint
# boxes of stored indices, one list per different `bits`.
function piece_boxes(bits::Vector{UInt32}, N::Int, G::NTuple{D,Int},
                     c::NTuple{D,Int}) where {D}
    lists = Dict{UInt32,Vector{Box{D}}}()
    return Vector{Box{D}}[get!(lists, m) do
                              boxes = Box{D}[ntuple(d -> piece_range(N, G[d], c[d],
                                                                     piece_span(cls[d])),
                                                    Val(D))
                                             for cls in closed_pieces(c)
                                             if (m >> piece_index(cls)) & 0x1 == 0x1]
                              disjoint_boxes(boxes)
                          end
                          for m in bits]
end

# The pass's loops over blocks, run on the caller's thread for a mesh so
# small that starting tasks costs more than the work: a plan makes about a
# hundred such loops, and at three threads one of 232 blocks took 10 ms
# instead of 4, one of 3928 blocks 68 instead of 121. What a plan holds does
# not depend on it.
const PLAN_THREADED_BLOCKS = Ref(1000)
plan_chunks(f, n::Int) =
    n < PLAN_THREADED_BLOCKS[] ? (n > 0 && f(1, 1:n); nothing) : threaded_chunks(f, n)
plan_foreach(f, n::Int) = plan_chunks((_, range) -> foreach(f, range), n)

# --- The backward pass --------------------------------------------------------

# A `TransferGroup` as the pass reads it, on the host and free of the element
# type: the box its transfers write, the window they read, and per dimension
# the first source point of every target row, from which the window of a part
# of the box follows. The whole window of a row counts, zero weights included,
# since a device sums them all.
struct PullGroup{D}
    write::Box{D}
    read::Box{D}
    width::NTuple{D,Int}
    starts::NTuple{D,Vector{Int32}}
    targets::Vector{Int32}
    sources::Vector{Int32}
end

function PullGroup(g::TransferGroup{T,D}) where {T,D}
    starts = ntuple(d -> tohost(g.stencils[d].srcstart)::Vector{Int32}, Val(D))
    width = ntuple(Val(D)) do d
        w = stencilorder(g.stencils[d])
        g.bounded == BOUNDED_POINTVALUE ? w ÷ 2 : w
    end
    write = write_box(g.stencils)
    read = ntuple(d -> isempty(starts[d]) ? (1:0) : window(starts[d], width[d]), Val(D))
    return PullGroup{D}(write, read, width, starts, tohost(g.targetblocks),
                        tohost(g.sourceblocks))
end

window(starts, width::Int) = Int(minimum(starts)):(Int(maximum(starts)) + width - 1)

# What the transfers of `g` read to write `part` of their target box.
source_box(g::PullGroup{D}, part::Box{D}) where {D} =
    ntuple(Val(D)) do d
        part[d] == g.write[d] && return g.read[d]
        rows = part[d] .- (first(g.write[d]) - 1)
        return window(view(g.starts[d], rows), g.width[d])
    end

# Mark what the transfers of one phase read to write the points marked, and
# say which of them are needed, by position in their group's lists. The
# transfers of a phase write no point another one reads, so their order does
# not matter: each thread goes through the targets it owns, and what it finds
# is marked afterwards.
function pull_phase!(marks::BlockSets{D}, groups::Vector{PullGroup{D}}) where {D}
    nb = length(marks)
    chunks = threadchunks(nb)
    needed = [[Int32[] for _ in groups] for _ in chunks]
    found = [Tuple{Int32,Box{D}}[] for _ in chunks]
    plan_chunks(nb) do c, owned
        for (i, g) in enumerate(groups)
            pull_group!(needed[c][i], found[c], marks, g, owned)
        end
    end
    for list in found, (b, box) in list
        mark!(marks[b], box)
    end
    return [reduce(vcat, [n[i] for n in needed]) for i in eachindex(groups)]
end

function pull_group!(needed::Vector{Int32}, found::Vector{Tuple{Int32,Box{D}}},
                     marks::BlockSets{D}, g::PullGroup{D}, owned) where {D}
    isvoid(g.write) && return nothing
    for n in searchsortedfirst(g.targets, first(owned)):searchsortedlast(g.targets,
                                                                         last(owned))
        s = g.sources[n]
        hit = false
        for mark in marks[g.targets[n]]
            part = meet(mark, g.write)
            isvoid(part) && continue
            hit = true
            box = source_box(g, part)
            any(b -> within(box, b), marks[s]) || push!(found, (s, box))
        end
        hit && push!(needed, Int32(n))
    end
    return nothing
end

# The same for hook regions: the relative hook reads the nearest evolved
# point of every ghost, which other hooks do not, but which hook will run is
# not known here. Returns the regions needed.
function pull_regions!(marks::BlockSets{D}, regions::Vector{BoundaryRegion{D}}) where {D}
    needed = BoundaryRegion{D}[]
    for r in regions
        reads = Box{D}[]
        for mark in marks[r.block]
            part = meet(mark, r.region.indices)
            isvoid(part) && continue
            push!(reads, ntuple(d -> r.clamps[d] == 0 ? part[d] :
                                     (Int(r.clamps[d]):Int(r.clamps[d])), Val(D)))
        end
        isempty(reads) && continue
        push!(needed, r)
        foreach(box -> mark!(marks[r.block], box), reads)
    end
    return needed
end

# The set `points` widened by the stencil's `reach` inside each block's
# stored array.
function widen(points::BlockSets{D}, reach::NTuple{D,Int}, stored::NTuple{D,Int}) where {D}
    out = BlockSets{D}(undef, length(points))
    plan_foreach(length(points)) do b
        marks = Box{D}[]
        for box in points[b]
            mark!(marks, ntuple(d -> max(1, first(box[d]) - reach[d]):min(stored[d],
                                                                       last(box[d]) + reach[d]),
                                Val(D)))
        end
        out[b] = marks
    end
    return out
end

# A schedule as the backward pass reads it, made once per plan.
struct PullSchedule{D,S<:GhostSchedule}
    schedule::S
    unify::Vector{PullGroup{D}}
    phase1::Vector{PullGroup{D}}
    phase2::Vector{Vector{PullGroup{D}}}
    selfimage::Vector{PullGroup{D}}
    after::Vector{Vector{BoundaryRegion{D}}}   # hook regions after phase 1, then by level
    walls::Vector{BoundaryRegion{D}}           # stage W's
    filled::Int                                # points its transfers write
    launches::Int
end

function PullSchedule(s::GhostSchedule{T,D}) where {T,D}
    pulls(groups) = PullGroup{D}[PullGroup(g) for g in groups]
    tags = [PHASE1_TAG; prolongation_tag.(s.levels)]
    after = [BoundaryRegion{D}[] for _ in tags]
    for r in s.boundaries
        push!(after[something(findfirst(==(r.slot), tags), 1)], r)
    end
    walls = BoundaryRegion{D}[]
    for batch in s.boundaryplan.walls
        append!(walls, batch_regions(batch))
    end
    return PullSchedule{D,typeof(s)}(s, pulls(s.unify), pulls(s.phase1),
                                     [pulls(g) for g in s.phase2], pulls(s.selfimage),
                                     after, walls, filled_points(s), fill_launches(s))
end

# The regions of a batch, which holds them on the backend.
function batch_regions(batch::BoundaryBatch{D}) where {D}
    blocks, directions = tohost(batch.blocks), tohost(batch.directions)
    firsts, clamps = tohost(batch.firsts), tohost(batch.clamps)
    return [BoundaryRegion{D}(blocks[i], map(Int, directions[i]),
                              CartesianIndices(ntuple(d -> Int(firsts[i][d]) .+
                                                           (0:(batch.boxlen[d] - 1)), D)),
                              clamps[i], batch.slot) for i in eachindex(blocks)]
end

# What a fill writes: the points of its transfers, secondary copies (stage 0)
# and ghosts, and the kernel launches a device makes for them. The hook's
# are the application's.
filled_points(s::GhostSchedule) =
    sum(g -> prod(boxsize(g)) * ntransfers(g),
        Iterators.flatten((s.unify, s.phase1, Iterators.flatten(s.phase2))); init=0)
fill_launches(s::GhostSchedule) =
    length(s.selfimage) + length(s.unify) + length(s.phase1) +
    sum(length, s.phase2; init=0)

# The primaries that evaluating the right-hand side at `points` depends on,
# and the part of the schedule that brings their values to where it reads
# them: the fill's stages in reverse, `marks` holding what is needed after
# each. Stage P scales a wall's points where they are, so it reads no other.
function reads(pull::PullSchedule{D}, points::BlockSets{D}, primaries::BlockSets{D},
               reach::NTuple{D,Int}, stored::NTuple{D,Int}) where {D}
    iswhole(points, primaries) && return points, pull.schedule
    marks = widen(points, reach, stored)
    nl = length(pull.phase2)
    phase2 = Vector{Vector{Vector{Int32}}}(undef, nl)
    after = Vector{Vector{BoundaryRegion{D}}}(undef, nl + 1)
    for l in nl:-1:1
        after[l + 1] = pull_regions!(marks, pull.after[l + 1])
        phase2[l] = pull_phase!(marks, pull.phase2[l])
    end
    after[1] = pull_regions!(marks, pull.after[1])
    phase1 = pull_phase!(marks, pull.phase1)
    unify = pull_phase!(marks, pull.unify)
    selfimage = [Int32[n for (n, b) in enumerate(g.targets)
                       if any(m -> !isvoid(meet(m, g.write)), marks[b])]
                 for g in pull.selfimage]
    walls = pull_regions!(marks, pull.walls)
    part = partial_schedule(pull.schedule, unify, phase1, phase2, selfimage, after, walls)
    needed = BlockSets{D}(undef, length(marks))
    plan_foreach(length(marks)) do b
        own = Box{D}[]
        for mark in marks[b], box in primaries[b]
            m = meet(mark, box)
            isvoid(m) || mark!(own, m)
        end
        needed[b] = settle(own, primaries[b])
    end
    return needed, part
end

# --- A part of a schedule -------------------------------------------------------

# The transfers of `g` at positions `needed` of its lists, `g` itself where
# they are all: the same stencils, and block lists still sorted by target.
function part_group(backend::Backend, g::TransferGroup{T,D}, needed::Vector{Int32}) where {T,D}
    length(needed) == ntransfers(g) && return g
    return TransferGroup{T,D}(g.kind, g.stencils,
                              todevice(backend, tohost(g.targetblocks)[needed]),
                              todevice(backend, tohost(g.sourceblocks)[needed]),
                              g.mapcol, g.orientation, (g.perm, g.flip), g.bounded)
end
part_groups(backend::Backend, groups::Vector{GRP}, needed) where {GRP<:TransferGroup} =
    GRP[part_group(backend, g, n) for (g, n) in zip(groups, needed) if !isempty(n)]

# A schedule that fills part of the ghosts: a value of the same type, with
# the transfers and hook regions named and no others, so that everything that
# runs a schedule runs it, and compiles nothing for it. Groups, levels and
# hook batches left without work are dropped. The stage groups are the full
# schedule's without the stages dropped: fewer transfers cannot conflict
# where more did not. `stateunify` and `stateselfimage` stay whole, so
# `unify!` of a state through a part unifies all of it.
function partial_schedule(s::GhostSchedule{T,D,R,BK,GRP,BP,ST}, unify, phase1, phase2,
                          selfimage,
                          after::Vector{Vector{BoundaryRegion{D}}},
                          walls::Vector{BoundaryRegion{D}}) where {T,D,R,BK,GRP,BP,ST}
    backend = s.backend
    unified = part_groups(backend, s.unify, unify)
    first_phase = part_groups(backend, s.phase1, phase1)
    kept2 = [part_groups(backend, s.phase2[l], phase2[l]) for l in eachindex(s.phase2)]
    # A level stays while the hook has regions to fill after it.
    keep = [l for l in eachindex(kept2) if !isempty(kept2[l]) || !isempty(after[l + 1])]
    tags = prolongation_tag.(s.levels[keep])
    stages, stagegroups = eltype(s.stages)[], UnitRange{Int}[]
    for range in s.stagegroups
        lo = length(stages) + 1
        for i in range
            tag = s.stages[i].tag
            l = findfirst(==(tag), tags)
            locals = tag == UNIFY_TAG ? unified : tag == PHASE1_TAG ? first_phase :
                     l === nothing ? nothing : kept2[keep[l]]
            # Phase 1 stays even when empty, since the hook runs after it.
            locals === nothing || (tag == UNIFY_TAG && isempty(locals)) ||
                push!(stages, eltype(stages)(tag, locals, nothing))
        end
        lo <= length(stages) && push!(stagegroups, lo:length(stages))
    end
    splits = phase_splits(backend, [reduce(vcat, [stages[i].locals for i in r])
                                    for r in stagegroups], nleaves(s.forest))
    # Of one slot in the full schedule's order, which is all a batch keeps.
    regions = reduce(vcat, after)
    bp = s.boundaryplan
    bplan = typeof(bp)(boundary_batches(backend, regions), boundary_batches(backend, walls),
                       bp.lows, bp.bases, bp.spacings, bp.patches, bp.nodes)
    return GhostSchedule{T,D,R,BK,GRP,BP,ST}(
             s.forest, s.generation, s.G, s.centering, s.P, s.glue, s.operators, backend,
             unified, first_phase, kept2[keep], s.levels[keep], regions, bplan, stages,
             stagegroups, s.stateunify, s.glueplan,
             part_groups(backend, s.selfimage, selfimage), s.stateselfimage, s.parities,
             s.axis, s.means, s.chart, splits)
end

# How the threads share each phase of a partial fill on the CPU: as evenly in
# points written as whole blocks allow, where a split by owner would give a
# fast stage's blocks, consecutive on the curve, to few of them ("Two clocks"
# in CODE.md). On a device, and on one thread, there is nothing to share.
function phase_splits(backend::Backend, phases, nb::Int)
    backend isa CPU && Threads.nthreads() > 1 || return Vector{UnitRange{Int}}[]
    return [balanced_chunks(filled_weights(groups, nb), Threads.nthreads())
            for groups in phases]
end

# The points that each block's transfers in `groups` write.
function filled_weights(groups, nb::Int)
    weights = zeros(Int, nb)
    for g in groups
        n = prod(boxsize(g))
        for b in tohost(g.targetblocks)
            weights[b] += n
        end
    end
    return weights
end

# --- The plan --------------------------------------------------------------------

"""
    PointBatch{D}

The boxes of one shape in a [`PointSet`](@ref TreeAMR.PointSet): box `n`
is the `boxlen` points of local block `blocks[n]` from its own point
`firsts[n]` on, as [`map_blocks!`](@ref) numbers a block's own points.
`blocks` is non-decreasing. The lists are on the host: what a launch reads
is made from them.
"""
struct PointBatch{D}
    boxlen::NTuple{D,Int}
    blocks::Vector{Int32}
    firsts::Vector{NTuple{D,Int32}}
end

"""
    BoxPoints{D}

A box of a [`PointSet`](@ref TreeAMR.PointSet), or some layers of one along
its last dimension, which one launch on the CPU covers: the `len` points of
block `block` from its own point `first` on. [`own_index`](@ref) takes the
block and the first point from it. They are values, not entries of a list
that the kernel reads at every point, which keeps PoCL from vectorizing a
light kernel and made the integrator's combinations four times as slow.
"""
struct BoxPoints{D}
    block::Int
    first::NTuple{D,Int}
    len::NTuple{D,Int}
end

# The boxes of `batches` in pieces for `threads` threads, and the even split
# of the pieces over the threads. A piece is at most a third of a thread's
# share, or one layer of its box: so the shares come out even where a thread
# has few blocks, and a thread that is done can take over a piece of another's.
# Smaller ones helped an expensive kernel little and slowed a cheap one, whose
# launches contend for a lock ("The CPU backend" in CODE.md). A box of one
# dimension is a row, which is never cut: a row is a workgroup, and the last
# bit of a `cos` depends on that. The pieces are in the order of their blocks,
# as what a fill writes is split.
function box_pieces(batches::Vector{PointBatch{D}}, npoints::Int, threads::Int) where {D}
    most = cld(npoints, 3threads)
    pieces = BoxPoints{D}[]
    for batch in batches, (b, f) in zip(batch.blocks, batch.firsts)
        len, first_ = batch.boxlen, map(Int, f)
        layers = threads == 1 || D == 1 ? len[D] : max(1, most ÷ prod(Base.front(len)))
        for o in 0:layers:(len[D] - 1)
            push!(pieces, BoxPoints{D}(Int(b), Base.setindex(first_, first_[D] + o, D),
                                       Base.setindex(len, min(layers, len[D] - o), D)))
        end
    end
    sort!(pieces; by=p -> (p.block, p.first))
    return pieces, balanced_chunks([prod(p.len) for p in pieces], threads)
end

# The points of `batches` as linear indices into `(extents..., nb)`, block by
# block and each box along its first dimension first: what a device launches
# over.
function point_list(batches::Vector{PointBatch{D}}, extents::NTuple{D,Int}, nb::Int) where {D}
    prod(Int, extents) * nb <= typemax(Int32) || throw(ArgumentError(
        "a stage's points are listed for the device by 32-bit indices, which cannot " *
        "number the points of $nb blocks of $extents. Use larger blocks or a smaller " *
        "mesh per device."))
    boxes = [(b, f, batch.boxlen) for batch in batches for (b, f) in zip(batch.blocks,
                                                                         batch.firsts)]
    index = LinearIndices((extents..., nb))
    list = Int32[]
    for (b, f, len) in sort!(boxes), I in CartesianIndices(len)
        push!(list, index[ntuple(d -> f[d] + I[d] - 1, Val(D))..., b])
    end
    return list
end

"""
    PointSet{D}

A set of primaries as disjoint boxes in [`PointBatch`](@ref
TreeAMR.PointBatch)es, one per shape. `whole` says that it holds every
primary of the mesh, for which one launch over every block serves as well.
`length` is its number of points. The boxes name blocks by number, so the
set belongs to its forest's leaves as they were.

What runs on a part of the mesh comes with it. On the CPU that is the boxes
cut into `pieces` ([`BoxPoints`](@ref TreeAMR.BoxPoints)), and the `shares`
of them that the threads begin with, which depend on the thread count, as
the boxes do not. On a device it is `list`, the points one by one as linear
indices of the `extents` and the block.
"""
struct PointSet{D,F<:Forest{D},VL<:AbstractVector{Int32}}
    whole::Bool
    npoints::Int
    batches::Vector{PointBatch{D}}
    pieces::Vector{BoxPoints{D}}
    shares::Vector{UnitRange{Int}}
    list::VL
    extents::NTuple{D,Int}
    forest::F
    generation::Int
end
Base.length(p::PointSet) = p.npoints

function PointSet(backend::Backend, forest::Forest{D}, set::BlockSets{D},
                  primaries::BlockSets{D}, G::NTuple{D,Int}) where {D}
    byshape = Dict{NTuple{D,Int},Tuple{Vector{Int32},Vector{NTuple{D,Int32}}}}()
    for b in eachindex(set), box in set[b]
        blocks, firsts = get!(() -> (Int32[], NTuple{D,Int32}[]), byshape,
                              map(length, box))
        push!(blocks, b)
        push!(firsts, ntuple(d -> Int32(first(box[d]) - G[d]), Val(D)))
    end
    # Sorted by shape, so that the order is not the dictionary's.
    batches = [PointBatch{D}(shape, byshape[shape]...) for shape in sort!(collect(keys(byshape)))]
    whole, n = iswhole(set, primaries), npoints(set)
    extents = ntuple(_ -> forest.N + 1, Val(D))
    none = BoxPoints{D}[], UnitRange{Int}[]
    pieces, shares = backend isa CPU && !whole ? box_pieces(batches, n, Threads.nthreads()) :
                     none
    list = todevice(backend, backend isa CPU || whole ? Int32[] :
                             point_list(batches, extents, length(set)))
    return PointSet{D,typeof(forest),typeof(list)}(whole, n, batches, pieces, shares, list,
                                                   extents, forest, generation(forest))
end

nboxes(p::PointSet) = sum(b -> length(b.blocks), p.batches; init=0)

"""
    StageWork{D}

**Experimental.** One right-hand side of a subcycled step, as a
[`SubcyclePlan`](@ref) lists them:

- `calculation`: `:slow`, the step of `H`; `:fast`, one of the two steps
  of `H/2`; or `:shared`, the first stage of both, which is one evaluation
  of the synchronized state;
- `half`: which of the two fast steps, 1 or 2, and 0 for the others;
- `stage`: its number in the tableau;
- `time`: the time it is evaluated at, as an exact fraction of `H` from the
  start of the step;
- `evaluate`: the points where the right-hand side is evaluated, and
- `value`: those where the stage's state has to be known for it, both
  [`PointSet`](@ref TreeAMR.PointSet)s;
- `schedule`: the [`GhostSchedule`](@ref) that fills what `evaluate` reads
  from the state at `value`, and little else. It has the type of the full
  schedule, and is the full schedule where the stage runs on the whole mesh.
"""
struct StageWork{D,P<:PointSet{D},S<:GhostSchedule}
    calculation::Symbol
    half::Int
    stage::Int
    time::Rational{Int}
    evaluate::P
    value::P
    schedule::S
end

function Base.show(io::IO, w::StageWork)
    print(io, "StageWork(", stagename(w), " at ", showtime(w.time), ": ",
          length(w.evaluate), " points", w.evaluate.whole ? ", the whole mesh" :
          " in $(nboxes(w.evaluate)) boxes of $(length(w.evaluate.batches)) shapes", ")")
end
stagename(w) = w.half == 0 ? "$(w.calculation) stage $(w.stage)" :
               "$(w.calculation) step $(w.half) stage $(w.stage)"
showtime(θ::Rational) = iszero(θ) ? "t" : isone(θ) ? "t+H" :
                        isone(denominator(θ)) ? "t+$(numerator(θ))H" :
                        "t+$(isone(numerator(θ)) ? "" : numerator(θ))H/$(denominator(θ))"

# A tableau as a plan keeps it.
const ExactTableau = @NamedTuple{A::Matrix{Rational{Int}}, b::Vector{Rational{Int}},
                                 c::Vector{Rational{Int}}}

"""
    SubcyclePlan(fs::FieldSet, schedule::GhostSchedule, clocks::BlockClocks;
                 tableau, reach)

**Experimental.** Where every stage of one subcycled step of `fs` runs: a
slow Runge–Kutta step of `H` and two fast ones of `H/2`, each complete and
from the same synchronized state, of which a point keeps the fast result
if any block holding it is fast and the slow one otherwise. Near the change
of clock both calculations run, neither interpolating in time. The plan
holds what has to be computed where, and runs nothing itself.

`plan.stages` lists the right-hand sides in the order to take them, each a
[`StageWork`](@ref): the first, which both calculations share where the
tableau begins at the start of its step, then the rest of the slow step,
then the two fast ones. Each is on as few points as its later stages leave
needed, found by following the schedule's transfers backwards.
[`subcycle_work`](@ref) reports what that costs against stepping the whole
mesh at `H/2`; look at it before running a plan, since on a small refined
region the overlap can cost more than it saves.

Three more sets of points say where a step's result is needed: `plan.slow`,
the points that keep the slow result; `plan.fast`, those that keep the
second fast one; and `plan.half`, those where the first fast step's result
is read. `plan.retained` is a [`PrimaryMask`](@ref) of `plan.fast`:
`isprimary(plan.retained, i1, …, iD, b)` says whether an own point is a
primary that keeps the fast result.

An integrator needs nothing beside the plan: `plan.tableau` is the tableau
it was made for, as `(; A, b, c)` in rationals, `plan.schedule` the schedule,
with which the step's result is unified, and `plan.clocks` the clocks.

Neither keyword has a default:

- `tableau`: an explicit Runge–Kutta tableau, as `(; A, b, c)`, in integers
  and rationals: which coefficients are zero decides which stages need which
  points, and a rounded zero would not be one.
- `reach`: how many points the right-hand side's stencil reaches, a number
  or one per dimension, at most the ghost width. Every variable is taken to
  be read in the whole box. Declared too small, a plan gives wrong numbers.

The hooks a plan knows are those that set a ghost from its position and the
[`Relative`](@ref) one, whose nearest evolved point it counts as read. A
hook in the region form may read deeper into its block, which the plan
cannot see.

Clocks with every block slow, or every block fast, give a plan of ordinary
steps of the whole mesh. A plan belongs to the leaves it was built for, as
its schedule does, and [`isstale`](@ref) says when it has to be rebuilt.

So far it takes one vertex-centered field set on a brick, in one process,
with periodic, reflecting, outflow and outer faces. Any other centering, element sets,
rotating seams, forests of patches, and pairs and groups of sets are refused.
"""
struct SubcyclePlan{D,W<:StageWork{D},P<:PointSet{D},C<:BlockClocks{D},M<:PrimaryMask{D},
                    S<:GhostSchedule}
    stages::Vector{W}
    slow::P
    half::P
    fast::P
    retained::M
    clocks::C
    schedule::S
    tableau::ExactTableau
    reach::NTuple{D,Int}
    nstages::Int                       # the evaluations of one ordinary step
    nprimaries::Int
end

function SubcyclePlan(fs::FieldSet{T,D}, schedule::GhostSchedule{S,D}, clocks::BlockClocks{D};
                      tableau=nothing, reach=nothing) where {T,S,D}
    check_subcycled(fs)
    backend = check_fill(fs, schedule)
    clocks.forest === fs.forest || throw(ArgumentError(
        "these clocks were built for a different forest than the field set"))
    isstale(clocks) && throw(ArgumentError(
        "the forest changed since these clocks were built (generation " *
        "$(clocks.generation) -> $(generation(clocks.forest))); build them again"))
    return subcycle_plan(fs, schedule, clocks, explicit_tableau(tableau),
                         check_reach(reach, fs.G), backend)
end

# Anything else that has a schedule: a pair, a group, a tuple of sets.
SubcyclePlan(sets, schedules, clocks; kwargs...) = throw(ArgumentError(
    "SubcyclePlan takes one FieldSet with its GhostSchedule and the forest's " *
    "BlockClocks. A RotationPair, a SetGroup or a tuple of sets reads one set's ghosts " *
    "from another's points, which the search for the points a stage needs does not " *
    "follow yet."))

# What a plan does not cover yet, each because the search below would not see
# everything a fill reads there.
function check_subcycled(fs::FieldSet)
    forest = fs.forest
    check_undistributed(forest, "SubcyclePlan")
    fs.P == 0 || throw(ArgumentError(
        "SubcyclePlan does not take an element set (P = $(fs.P)): its neighbors meet " *
        "in fluxes integrated over a step, not in values at a point, so two clocks need " *
        "another coupling than the overlap planned here."))
    all(==(:vertex), fs.centering) || throw(ArgumentError(
        "SubcyclePlan takes a set that is vertex-centered in every dimension, got " *
        "centering $(fs.centering). A cell-centered one is as a rule a conserved " *
        "quantity's, and running each side of a face on its own clock would lose what " *
        "crosses it; that needs fluxes added up over the slow step instead."))
    hasrotating(forest) && throw(ArgumentError(
        "SubcyclePlan does not support a rotating seam yet: the ghosts across it are " *
        "read in a turned frame, and its axis from several turned images of a point, " *
        "neither of which the search for the points a stage needs follows."))
    ispatched(forest) && throw(ArgumentError(
        "SubcyclePlan does not support a forest of patches yet: ghosts across a glue " *
        "are read through its axis map or interpolated in the patch across, neither of " *
        "which the search for the points a stage needs follows."))
    return nothing
end

function check_reach(reach, G::NTuple{D,Int}) where {D}
    reach === nothing && throw(ArgumentError(
        "SubcyclePlan has no default reach: pass how many points the right-hand side's " *
        "stencil reaches, a number or one per dimension. The overlap of the two clocks " *
        "is as wide as it says, and one too small gives wrong numbers without an error."))
    r = reach isa Integer ? ntuple(_ -> Int(reach), Val(D)) :
        reach isa Tuple{Vararg{Integer}} && length(reach) == D ? map(Int, reach) :
        throw(ArgumentError("reach must be a number of points or a tuple of $D, one per " *
                            "dimension, got $(repr(reach))"))
    all(d -> 0 <= r[d] <= G[d], 1:D) || throw(ArgumentError(
        "reach must be at least 0 and at most the ghost width in every dimension, got " *
        "$r with G = $G: a stencil cannot read points a block does not store."))
    return r
end

# The tableau in exact arithmetic, checked: which coefficients vanish decides
# what a stage needs.
function explicit_tableau(tableau)
    tableau === nothing && throw(ArgumentError(
        "SubcyclePlan has no default tableau: pass the integrator's own, as " *
        "`tableau = (; A, b, c)`. Which of its coefficients are zero decides how far " *
        "each stage reaches across the change of clock."))
    all(p -> hasproperty(tableau, p), (:A, :b, :c)) || throw(ArgumentError(
        "tableau must have the properties A, b and c, as `(; A, b, c)` has, got a " *
        "$(typeof(tableau))"))
    A, b, c = tableau.A, tableau.b, tableau.c
    s = length(b)
    s >= 1 && size(A) == (s, s) && length(c) == s || throw(ArgumentError(
        "a tableau of $s weights b needs a $s×$s matrix A and $s abscissae c, got sizes " *
        "$(size(A)) and $(length(c))"))
    exact(x) = all(v -> v isa Union{Integer,Rational}, x)
    exact(A) && exact(b) && exact(c) || throw(ArgumentError(
        "the tableau must be given in integers and rationals, such as 1//2: a " *
        "coefficient that is zero up to rounding would make a stage need points it does " *
        "not use, or an abscissa miss the time it means."))
    all(iszero(A[i, j]) for i in 1:s for j in i:s) || throw(ArgumentError(
        "the tableau must be explicit, A strictly lower triangular: the points a stage " *
        "needs are found from the stages after it, and an implicit stage needs itself."))
    isone(sum(b)) || throw(ArgumentError(
        "the weights b must sum to 1, got $(sum(b)): the step would not advance by H"))
    return ExactTableau((Matrix{Rational{Int}}(A), Vector{Rational{Int}}(b),
                         Vector{Rational{Int}}(c)))
end

# Which pieces of each block's primaries keep the fast result, as bits: all
# of a fast block's, and of a slow one those a fast block holds a copy of.
# Stage 0's transfers say who holds a copy: each gives a block's secondaries
# the values of the source's primaries. On one level a copy covers its piece
# whole; a finer source is fast itself wherever the target is, by rule 1, so
# that its window, which may reach past the copies, names no other piece.
function retained_bits(pull::PullSchedule{D}, primary::Vector{UInt32}, fast::Vector{Bool},
                       N::Int, G::NTuple{D,Int}, c::NTuple{D,Int}) where {D}
    bits = UInt32[fast[b] ? primary[b] : UInt32(0) for b in eachindex(primary)]
    all(fast) || !any(fast) && return bits
    for g in pull.unify
        isvoid(g.write) && continue
        held = UInt32(0)
        for cls in closed_pieces(c)
            piece = ntuple(d -> piece_range(N, G[d], c[d], piece_span(cls[d])), Val(D))
            isvoid(meet(piece, g.read)) || (held |= UInt32(1) << piece_index(cls))
        end
        for (t, s) in zip(g.targets, g.sources)
            fast[t] && !fast[s] && (bits[s] |= held & primary[s])
        end
    end
    return bits
end

# One Runge–Kutta step backwards: where each stage evaluates the right-hand
# side, where it needs its state, and the part of the schedule between the
# two, from the points `out` where the step's result is needed. A stage's
# derivative is used by the result where its weight is not zero, and by the
# state of every later stage whose coefficient of it is not, wherever that
# state is needed. A stage nothing uses keeps an empty set. `first_too =
# false` leaves the first stage's state and schedule out, which its caller
# finds for the first stages of two steps together.
struct StepSets{D,S<:GhostSchedule}
    points::Vector{BlockSets{D}}
    value::Vector{BlockSets{D}}
    parts::Vector{S}
end

function step_sets(pull::PullSchedule{D,S}, out::BlockSets{D}, primaries::BlockSets{D},
                   A::Matrix{Bool}, b::Vector{Bool}, reach::NTuple{D,Int},
                   stored::NTuple{D,Int}; first_too::Bool) where {D,S}
    n = length(b)
    none = BlockSets{D}([Box{D}[] for _ in primaries])
    found = StepSets{D,S}(fill(none, n), fill(none, n), fill(pull.schedule, n))
    isnone(out) && return found
    for i in n:-1:1
        uses = BlockSets{D}[found.value[j] for j in (i + 1):n
                            if A[j, i] && !isnone(found.points[j])]
        b[i] && push!(uses, out)
        isempty(uses) && continue
        found.points[i] = union_sets(uses, primaries)
        i == 1 && !first_too && continue
        found.value[i], found.parts[i] = reads(pull, found.points[i], primaries, reach,
                                               stored)
    end
    return found
end

# How many right-hand sides an ordinary step takes: a stage nothing uses,
# as a tableau with an embedded error estimate has, is not evaluated.
function count_stages(A::Matrix{Bool}, b::Vector{Bool})
    used = copy(b)
    for i in length(b):-1:1, j in (i + 1):length(b)
        used[i] |= used[j] && A[j, i]
    end
    return count(used)
end

function subcycle_plan(fs::FieldSet{T,D}, schedule::S, clocks::BlockClocks{D},
                       tableau::ExactTableau, reach::NTuple{D,Int},
                       backend::Backend) where {T,D,S<:GhostSchedule}
    A, b, c = Matrix(.!iszero.(tableau.A)), Vector(.!iszero.(tableau.b)), tableau.c
    N, G, cs = fs.forest.N, fs.G, staggers(fs)
    stored = ntuple(d -> size(fs.work, d), Val(D))
    pull = PullSchedule(schedule)
    mask = primary_mask(fs)
    pbits = tohost(mask.pieces)
    fbits = retained_bits(pull, pbits, clocks.fast, N, G, cs)
    primaries = piece_boxes(pbits, N, G, cs)
    # A block wholly in one of the kept sets shares its list with `primaries`.
    shared(set) = BlockSets{D}([set[i] == primaries[i] ? primaries[i] : set[i]
                                for i in eachindex(set)])
    fast = shared(piece_boxes(fbits, N, G, cs))
    slow = shared(piece_boxes(pbits .& .~fbits, N, G, cs))

    steps(out; first_too=false) = step_sets(pull, out, primaries, A, b, reach, stored;
                                            first_too=first_too)
    second = steps(fast; first_too=true)
    # What the second fast step reads of the first one's result: every stage's
    # state starts from it, and so does its own result.
    half = isnone(fast) ? fast :
           union_sets([[v for (v, p) in zip(second.value, second.points) if !isnone(p)];
                       [fast]], primaries)
    first_ = steps(half)
    whole_step = steps(slow)

    everywhere = PointSet(backend, fs.forest, primaries, primaries, G)
    P = typeof(everywhere)
    pointset(set) = iswhole(set, primaries) ? everywhere :
                    PointSet(backend, fs.forest, set, primaries, G)
    stages = StageWork{D,P,S}[]
    function add!(calculation, h, i, time, points, value, part)
        isnone(points) || push!(stages, StageWork{D,P,S}(calculation, h, i, time,
                                                         pointset(points), pointset(value),
                                                         part))
        return nothing
    end
    add_first!(calculation, h, points) =
        isnone(points) || add!(calculation, h, 1, c[1] // (h + 1), points,
                               reads(pull, points, primaries, reach, stored)...)
    # The two calculations' first stages are one where the tableau starts at
    # the start of its step: the same state at the same time.
    joint = !isnone(fast) && !isnone(slow) && iszero(c[1])
    joint ? add_first!(:shared, 0, union_sets([whole_step.points[1], first_.points[1]],
                                              primaries)) :
    add_first!(:slow, 0, whole_step.points[1])
    for i in 2:length(b)
        add!(:slow, 0, i, c[i], whole_step.points[i], whole_step.value[i],
             whole_step.parts[i])
    end
    joint || add_first!(:fast, 1, first_.points[1])
    for (h, step, from) in ((1, first_, 2), (2, second, 1)), i in from:length(b)
        add!(:fast, h, i, (h - 1 + c[i]) // 2, step.points[i], step.value[i], step.parts[i])
    end
    retained = typeof(mask)(todevice(backend, fbits), mask.N, mask.c)
    return SubcyclePlan{D,eltype(stages),P,typeof(clocks),typeof(mask),S}(
        stages, pointset(slow), pointset(half), pointset(fast), retained, clocks, schedule,
        tableau, reach, count_stages(A, b), npoints(primaries))
end

isstale(p::SubcyclePlan) = isstale(p.clocks)

function Base.show(io::IO, p::SubcyclePlan{D}) where {D}
    print(io, "SubcyclePlan{", D, "}(", length(p.stages), " stages, ")
    if isstale(p)
        print(io, "stale)")
    else
        w = subcycle_work(p)
        print(io, percent(w.evaluated, w.global_evaluated), " of global stepping's ",
              "evaluations, ideally ", percent(w.ideal_evaluated, w.global_evaluated),
              ", and ", percent(w.filled, w.global_filled), " of its filled points)")
    end
end

percent(a, b) = b == 0 ? "none" : string(round(100 * a / b; digits=1), "%")

# --- The report -------------------------------------------------------------------

# What `subcycle_work` returns.
struct SubcycleWork
    stages::Vector{@NamedTuple{calculation::Symbol, half::Int, stage::Int,
                               time::Rational{Int}, evaluated::Int, filled::Int,
                               launches::Int, boxes::Int}}
    evaluated::Int
    filled::Int
    launches::Int
    global_evaluated::Int
    global_filled::Int
    global_launches::Int
    ideal_evaluated::Int
    threads::Int
    busiest_evaluated::Int
    busiest_filled::Int
    global_busiest_evaluated::Int
    global_busiest_filled::Int
end

"""
    subcycle_work(plan::SubcyclePlan; threads) -> SubcycleWork

**Experimental.** What one subcycled step of `plan` costs, in counts: the
points the right-hand side is evaluated at (`evaluated`), the ghosts and
copies of shared points its fills write (`filled`), and the kernel
launches a device makes for both (`launches`, one per box shape and one
per transfer group; a hook's are left out). `stages` has them per stage,
with the number of `boxes`.

For comparison `global_evaluated`, `global_filled` and `global_launches`
are those of stepping the whole mesh at the smallest step any block takes,
and `ideal_evaluated` that of two clocks without an overlap, each point
at its own step only: what no plan of these clocks can beat. The printed
form is a table of all of them.

On the CPU the threads wait for the busiest one at the end of every stage
and of every phase of a fill. `busiest_evaluated` and `busiest_filled` are
what it computes and fills, added up over the step for `threads` threads,
and `global_busiest_evaluated` and `global_busiest_filled` the same for
global stepping. Their ratios are what to expect of the time on that many
threads. A launch over the whole mesh counts every copy of a shared point
there, since it computes them all. `threads` is the number Julia runs with
unless given, so a laptop can ask for a node's; for a plan on a device,
which has no such split, it is 1.

These are counts and not times. An expensive right-hand side goes with
`evaluated`, a cheap one with `filled`, and `launches` matters on a device
where blocks are few.
"""
function subcycle_work(p::SubcyclePlan;
                       threads::Integer=p.schedule.backend isa CPU ? Threads.nthreads() : 1)
    threads >= 1 || throw(ArgumentError("threads must be at least 1, got $threads"))
    stages = [(; w.calculation, w.half, w.stage, w.time, evaluated=length(w.evaluate),
               filled=filled_points(w.schedule),
               launches=1 + fill_launches(w.schedule),
               boxes=nboxes(w.evaluate)) for w in p.stages]
    steps = length(p.fast) == 0 ? 1 : 2
    n = steps * p.nstages
    return SubcycleWork(stages, sum(w -> w.evaluated, stages; init=0),
                        sum(w -> w.filled, stages; init=0),
                        sum(w -> w.launches, stages; init=0), n * p.nprimaries,
                        n * filled_points(p.schedule), n * (1 + fill_launches(p.schedule)),
                        p.nstages * (2 * length(p.fast) + length(p.slow)), threads,
                        sum(w -> busiest(w.evaluate, threads), p.stages; init=0),
                        sum(w -> busiest(w.schedule, threads, w.schedule !== p.schedule),
                            p.stages; init=0),
                        n * busiest(p.clocks.forest, threads),
                        n * busiest(p.schedule, threads, false))
end

# The most points one of `threads` threads has: in a launch over the whole mesh,
# in the even split of a set's pieces, and added up over a fill's phases, `split`
# evenly or by owner.
busiest(forest::Forest{D}, threads::Integer) where {D} =
    (forest.N + 1)^D * cld(nleaves(forest), threads)
function busiest(p::PointSet, threads::Integer)
    p.whole && return busiest(p.forest, threads)
    pieces, shares = box_pieces(p.batches, length(p), Int(threads))
    return heaviest([prod(at.len) for at in pieces], shares)
end
function busiest(s::GhostSchedule, threads::Integer, split::Bool)
    nb = nleaves(s.forest)
    return sum(s.grouplocals; init=0) do groups
        weights = filled_weights(groups, nb)
        heaviest(weights, split ? balanced_chunks(weights, threads) :
                          [equalsplit(nb, Int(threads), i) for i in 1:threads])
    end
end
heaviest(weights, chunks) = maximum(r -> sum(view(weights, r); init=0), chunks; init=0)

function Base.show(io::IO, ::MIME"text/plain", w::SubcycleWork)
    line(xs...) = println(io, rpad(xs[1], 22), rpad(xs[2], 9),
                          join(lpad.(string.(xs[3:end]), 12)))
    line("right-hand side", "time", "evaluated", "filled", "launches", "boxes")
    for s in w.stages
        half = s.half == 0 ? "" : " step $(s.half)"
        line("$(s.calculation)$half stage $(s.stage)", showtime(s.time), s.evaluated,
             s.filled, s.launches, s.boxes)
    end
    line("one step", "", w.evaluated, w.filled, w.launches, "")
    line("global stepping", "", w.global_evaluated, w.global_filled, w.global_launches, "")
    line("ratio", "", percent(w.evaluated, w.global_evaluated),
         percent(w.filled, w.global_filled), percent(w.launches, w.global_launches), "")
    print(io, "without overlap, ", percent(w.ideal_evaluated, w.global_evaluated),
          " of the evaluations")
    w.threads > 1 && print(io, "\non ", w.threads, " threads the busiest has ",
                           percent(w.busiest_evaluated, w.global_busiest_evaluated),
                           " of what it evaluates in global stepping, and ",
                           percent(w.busiest_filled, w.global_busiest_filled),
                           " of what it fills")
end
Base.show(io::IO, w::SubcycleWork) =
    print(io, "SubcycleWork(evaluated ", percent(w.evaluated, w.global_evaluated),
          ", filled ", percent(w.filled, w.global_filled), ", launches ",
          percent(w.launches, w.global_launches), " of global stepping)")
