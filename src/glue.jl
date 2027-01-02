# Ghosts interpolated across a glue (M20).
#
# A field set built with `glue = :interpolate` over a forest of patches
# is filled across a glued face by interpolation in the patch across, at
# the physical point the target's own map names past its box, located
# through the application's atlas when the schedule is built. Each fill
# then evaluates one tensor-product Lagrange stencil per ghost point and
# variable. See "Finite differences across a glue" in CODE.md, which this
# file implements serially and over a distributed forest, on the CPU and
# on a device. On closed blocks (M22) every patch holding a point of a
# glued face holds a copy of it, and stage A, at the end of this file,
# makes the copies their mean.

"""
    TreeAMR.chart_aligned(atlas, p, q) -> NTuple{D,Bool}

Along which dimensions of patch `q` a point at a node of patch `p`'s grid
lands exactly on a node of `q`'s grid at the same level: the radius between
two of a thirteen-patch ball's outer shells, both angles between an inner
and an outer shell over one cube face, both coordinates across an
annulus's glue. An optional method of an atlas (M20). A field set filled
across a glue by interpolation then reads no neighbor along such a
dimension: the schedule checks every ghost against the declaration, to a
thousandth of a spacing, and takes the node exactly, so that the stencil
there has width one. Without the method nothing is aligned. See "Finite
differences across a glue" in `CODE.md`.
"""
function chart_aligned end

# A ghost region across a glue, as the search finds it: the global leaf,
# the direction and the stored indices.
const GlueRegion{D} = Tuple{Int,NTuple{D,Int},CartesianIndices{D,NTuple{D,UnitRange{Int}}}}

# The entries of a list grouped by the local block they belong to, for the
# launch by owner: their order, stable, and where each block's run starts,
# with the length of the longest run.
struct GlueRuns
    order::Vector{Int32}
    start::Vector{Int32}
    longest::Int
end
GlueRuns() = GlueRuns(Int32[], Int32[1], 0)
function GlueRuns(blocks::Vector{Int32}, nb::Int)
    counts = zeros(Int, nb)
    foreach(b -> counts[b] += 1, blocks)
    start = Int32.(cumsum([1; counts]))
    return GlueRuns(Int32.(sortperm(blocks; alg=Base.Sort.DEFAULT_STABLE)), start,
                    maximum(counts; init=0))
end

# The interpolated ghosts of one schedule. Those whose source block is on
# this rank (every one, serially): per ghost point the target block and
# stored index, the source block, the stored index of the stencil's first
# point and its width per dimension (`k`, or 1 along an aligned
# dimension), and its weights, `k` per dimension, column `j`. Over a
# distributed forest (M20) the sender computes: the stencils this rank
# evaluates for other ranks' ghosts (`send…`, in the order the targets'
# ranks located them, peer by peer), and the ghosts of this rank's blocks
# whose values other ranks send (`recv…`, in the order this rank located
# them), each fill one message per peer and direction under `GLUE_TAG`,
# point by point with the variables fastest. On a device the same tables
# are uploaded once, at the build (`device`), and the message buffers live
# there, with host mirrors where the communicator stages (`buffers`). One
# concrete type whether empty or not, so that a schedule's type does not
# say whether it interpolates. `fold` and `sendfold` (M21) give per ghost
# the symmetry a fold carried its point by: the catalogue column (M25) the
# value is read through, 0 for a ghost not folded; `folded` whether any
# is.
struct GluePlan{T,D}
    k::Int
    target::Vector{Int32}
    index::Vector{NTuple{D,Int32}}
    source::Vector{Int32}
    first::Vector{NTuple{D,Int32}}
    width::Vector{NTuple{D,Int8}}
    weights::Matrix{T}
    sendsource::Vector{Int32}
    sendfirst::Vector{NTuple{D,Int32}}
    sendwidth::Vector{NTuple{D,Int8}}
    sendweights::Matrix{T}
    sendpeers::Vector{Int}
    sendcounts::Vector{Int}
    recvtarget::Vector{Int32}
    recvindex::Vector{NTuple{D,Int32}}
    recvpeers::Vector{Int}
    recvcounts::Vector{Int}
    reads::Vector{Int}
    fold::Vector{Int32}
    sendfold::Vector{Int32}
    folded::Bool
    localruns::GlueRuns
    sendruns::GlueRuns
    recvruns::GlueRuns
    device::Any
    buffers::Any
end
GluePlan{T,D}() where {T,D} =
    GluePlan{T,D}(0, Int32[], NTuple{D,Int32}[], Int32[], NTuple{D,Int32}[],
                  NTuple{D,Int8}[], zeros(T, 0, 0), Int32[], NTuple{D,Int32}[],
                  NTuple{D,Int8}[], zeros(T, 0, 0), Int[], Int[], Int32[],
                  NTuple{D,Int32}[], Int[], Int[], Int[], NTuple{2,Int32}[],
                  NTuple{2,Int32}[], false, GlueRuns(), GlueRuns(), GlueRuns(), nothing,
                  GlueBuffers())

# The message buffers of a glue plan, on the backend, and the host mirrors
# a staging communicator sends from and receives into; sized for the
# variable count of the last fill.
mutable struct GlueBuffers
    send::Any
    recv::Any
    wiresend::Any
    wirerecv::Any
end
GlueBuffers() = GlueBuffers(nothing, nothing, nothing, nothing)

# The tables the kernels read, uploaded to `backend`, under the plan's
# own field names.
function upload_glue(plan::GluePlan, backend)
    dev(a) = todevice(backend, a)
    return (target=dev(plan.target), index=dev(plan.index), source=dev(plan.source),
            first=dev(plan.first), width=dev(plan.width), weights=dev(plan.weights),
            sendsource=dev(plan.sendsource), sendfirst=dev(plan.sendfirst),
            sendwidth=dev(plan.sendwidth), sendweights=dev(plan.sendweights),
            recvtarget=dev(plan.recvtarget), recvindex=dev(plan.recvindex),
            fold=dev(plan.fold), sendfold=dev(plan.sendfold))
end

# The buffers for `n` points of `nv` variables each way, made or remade
# when the size changes. New ones are synchronized before a receive is
# posted into them, as a new stage buffer is (`new_stagebuffer`): an
# allocation on a device is ordered on its stream, and MPI writes outside
# it.
function glue_buffers!(plan::GluePlan, ::Type{T}, backend, comm, nv::Int) where {T}
    bufs = plan.buffers::GlueBuffers
    nsend, nrecv = length(plan.sendsource) * nv, length(plan.recvtarget) * nv
    if bufs.send === nothing || length(bufs.send) != nsend || length(bufs.recv) != nrecv
        bufs.send = allocate(backend, T, nsend)
        bufs.recv = allocate(backend, T, nrecv)
        staged = hoststaging(comm, bufs.send)
        bufs.wiresend = staged ? Vector{T}(undef, nsend) : bufs.send
        bufs.wirerecv = staged ? Vector{T}(undef, nrecv) : bufs.recv
        synchronize(backend)
    end
    return bufs
end
Base.isempty(plan::GluePlan) =
    isempty(plan.target) && isempty(plan.sendsource) && isempty(plan.recvtarget)
# The ghosts of this rank's blocks it fills, computed here or received.
Base.length(plan::GluePlan) = length(plan.target) + length(plan.recvtarget)

# The message tag of the interpolated ghosts: a round of its own between
# phase 1 and phase 2, past the prolongation tags (CODE.md, "Deadlock
# freedom and message matching").
const GLUE_TAG = 36

# The faces of its patch a step `δ` from leaf `k` leaves through: per
# dimension 0 where it stays, 1 through the low face, 2 through the high.
function patch_exits(conn::Patches{D}, k::MortonKey{D}, δ::NTuple{D,Int}) where {D}
    lvl = level(k)
    p = searchsortedlast(conn.firstroot, Int(k.root))
    n = conn.roots[p]
    rootpos = root_position(n, Int(k.root) - conn.firstroot[p])
    return ntuple(D) do e
        g = (rootpos[e] << lvl) + Int(k.coords[e]) + δ[e]
        return g < 0 ? 1 : g >= n[e] << lvl ? 2 : 0
    end
end

isglued(conn::Patches{D}, p::Integer, e::Integer, side::Integer) where {D} =
    conn.glue[glue_slot(p, e, side, D)].patch != 0

# The glued faces of its patch that leaf `k` lies on, as `(dim, side)`.
function glued_faces(conn::Patches{D}, k::MortonKey{D}) where {D}
    lvl = level(k)
    p = searchsortedlast(conn.firstroot, Int(k.root))
    n = conn.roots[p]
    rootpos = root_position(n, Int(k.root) - conn.firstroot[p])
    g = ntuple(e -> (rootpos[e] << lvl) + Int(k.coords[e]), D)
    return [(e, s) for e in 1:D for s in 1:2
            if (s == 1 ? g[e] == 0 : g[e] == (n[e] << lvl) - 1) && isglued(conn, p, e, s)]
end

# The glued faces of its patch that leaf `k` lies on whose glue is kinked
# (turn 0), as `(dim, side)`: the faces a set interpolated across a glue
# keeps at one level (M20), in the schedule's refusal and in `regrid!`.
# A turned face (M21) is aligned, copied for every set, and may meet a
# refinement boundary; a mirror is no glue (CODE.md, "Finite differences
# across a glue", *No refinement boundary at a glue*).
function kinked_faces(forest::Forest{D}, k::MortonKey{D}) where {D}
    conn = patch_conn(forest)
    p = patch(forest, k)
    return filter(((e, s),) -> conn.glue[glue_slot(p, e, s, D)].turn == 0,
                  glued_faces(conn, k))
end

# Whether the ghost region of leaf `k` in direction `δ` lies across a
# glue and nowhere else: it leaves `k`'s patch, through glued faces only.
# Such a region is interpolated; one that leaves through an outer face
# too is the boundary hook's, as beyond any outer face.
#
# A region across turned entries only (M21) is copied, as a brick seam's
# is: a turned entry is aligned, and every set copies across it. A region
# that also crosses a kinked one is interpolated, and so is one that
# crosses a kinked glue and a reflecting or outflow face of the patch
# (M21): its ghosts are located past the mirror plane and folded, or at
# their clamp onto the outflow face (`locate_glue_ghosts`).
function interpolated_region(conn::Patches{D}, k::MortonKey{D},
                             δ::NTuple{D,Int}) where {D}
    ex = patch_exits(conn, k, δ)
    all(iszero, ex) && return false
    p = searchsortedlast(conn.firstroot, Int(k.root))
    all(e -> ex[e] == 0 || isglued(conn, p, e, ex[e]) ||
             conn.kinds[glue_slot(p, e, ex[e], D)] != OuterFace, 1:D) || return false
    return any(e -> ex[e] != 0 && isglued(conn, p, e, ex[e]) &&
                    conn.glue[glue_slot(p, e, ex[e], D)].turn == 0, 1:D)
end

# The refusal of a refinement boundary at a glue (M20): a face, edge or
# corner between leaves of two levels that touches a glued face, on
# either side. Checked over this rank's blocks; the build agrees on it
# across the ranks. Along a glued face (e, side) that block `k` touches,
# the interface in direction `δ` touches it unless `δ` points away from
# it.
function check_glue_levels(forest::Forest{D}, range) where {D}
    for b in range
        k = forest.leaves[b]
        p = patch(forest, k)
        lvl = level(k)
        touched = kinked_faces(forest, k)
        isempty(touched) && continue
        for δ in alldirections(Val(D))
            any(((e, s),) -> δ[e] != (s == 1 ? 1 : -1), touched) || continue
            nbrs = oriented_neighbors(forest, k, δ)[2]
            isempty(nbrs) && continue
            level(first(nbrs)) == lvl && continue
            e, s = first(((e, s) for (e, s) in touched if δ[e] != (s == 1 ? 1 : -1)))
            throw(ArgumentError(
                "a refinement boundary touches a glued face: leaf $b, $k, in patch $p, " *
                "lies on the $(s == 1 ? "low" : "high") face of dimension $e, which is " *
                "glued, and its neighbor $(first(nbrs)) in direction $δ is at level " *
                "$(level(first(nbrs))), not $lvl. A set interpolated across a glue " *
                "needs every block within reach of the glue at one level, so that no " *
                "ghost is interpolated across levels (CODE.md, \"Finite differences " *
                "across a glue\"); keep the refinement away from the patches' glued " *
                "faces"))
        end
    end
    return nothing
end

# The checks of an interpolated set's schedule that need no tree search,
# against its layout, its operators and its atlas.
function check_glue_interpolation(forest::Forest{D,R}, N::Int, G::NTuple{D,Int},
                                  c::NTuple{D,Int}, ops::Operators, atlas) where {D,R}
    k = ops.glue
    k > 0 || throw(ArgumentError(
        "a field set with glue = :interpolate needs the order of the interpolation " *
        "across a glue: pass `Operators(…; glue = k)`. There is no default, since " *
        "what a derivative stencil needs from its ghosts is the scheme's to say: a " *
        "second derivative of order 4 needs k = 6 (CODE.md, \"Finite differences " *
        "across a glue\")."))
    atlas === nothing && throw(ArgumentError(
        "a field set with glue = :interpolate over a forest of patches needs the " *
        "application's atlas: pass `GhostSchedule(fs, operators; atlas)`. A ghost " *
        "across a glue lies where the target patch's map puts it, which only the " *
        "atlas knows."))
    check_chart(chart_map, atlas, R, Val(D),
                "a field set interpolated across a glue, whose ghosts lie where the map puts them,")
    check_chart(chart_locate, atlas, R, Val(D),
                "a field set interpolated across a glue, which locates its ghosts,")
    for d in 1:D
        k <= 2 * (G[d] + c[d]) || throw(ArgumentError(
            "the glue order $k does not fit the field set's stored array along " *
            "dimension $d: a centered stencil of k points about a point of the source " *
            "block reaches k ÷ 2 points beyond its owned range, so k ≤ 2(G + c) = " *
            "$(2 * (G[d] + c[d])) with G = $(G[d]) and c = $(c[d]) there"))
    end
    return nothing
end

# The Lagrange weights of the points `first … first + k - 1` at `t`, in
# the arithmetic type `S`, rounded once into `T`, into `w[at + 1 … at + k]`.
function glue_weights!(w::Vector{T}, at::Int, ::Type{S}, t, first::Int, k::Int) where {T,S}
    ts = S(t)
    for i in 1:k
        x = one(S)
        for j in 1:k
            j == i && continue
            x *= (ts - (first + j - 1)) / S(i - j)
        end
        w[at + i] = T(x)
    end
    return w
end

# One interpolated ghost as the target block's rank locates it: the
# target's global leaf, stored index and patch, the source's global leaf
# and the position in the source's patch, and the symmetry a fold carried
# the point by (M21; `fold_column`), 0 for none. Plain bits, so
# that over a distributed forest the build's one `alltoallv` hands it to
# the source's owner, who builds the stencil from it exactly as the
# target's rank did, and applies the symmetry: the sender computes.
struct GlueGhost{D,R}
    target::Int
    index::NTuple{D,Int32}
    from::Int32
    source::Int
    ξ::NTuple{D,R}
    fold::Int32
end

# The glue plan of one schedule: every interpolated region `(b, δ,
# region)` of this rank's blocks — `b` a global leaf, `region` stored
# indices — located through the atlas, with its stencil. Refuses, saying
# why, a ghost the atlas puts in no patch, one whose source is at another
# level, an alignment that does not hold, and a stencil that would read a
# point that phase 1 and the hook leave unfilled. Every rank comes here, whether it has regions or not: over a
# distributed forest the refusals are agreed on (`collective_checks`) and
# the ghosts whose source another rank owns go to that rank in one
# `alltoallv`, which builds their stencils and evaluates them each fill.
function glue_plan(::Type{T}, forest::Forest{D,R}, regions, G::NTuple{D,Int},
                   c::NTuple{D,Int}, ops::Operators, atlas, owned::UnitRange{Int},
                   backend::Backend) where {T,D,R}
    offset = first(owned) - 1
    k, positive = ops.glue, ops.glue_positive
    # Asked once, not per ghost: `hasmethod` costs a method lookup.
    aligned = hasmethod(chart_aligned, Tuple{typeof(atlas),Int,Int})
    # Located and checked in threaded chunks of regions, each with its
    # own buffers and its own cache of what the stencils read, and
    # concatenated in chunk order, so that the plan is the same at any
    # thread count; a refusal is the first chunk's that has one.
    located = collective_checks(forest, "GhostSchedule") do
        nr = length(regions)
        parts = Vector{Any}(undef, length(threadchunks(nr)))
        threaded_chunks(nr) do ci, range
            ghosts = locate_glue_ghosts(forest, view(regions, range), G, c, atlas)
            parts[ci] = (ghosts, glue_stencils(T, forest, atlas, aligned, G, c, k, positive,
                                               ghosts)...)
        end
        isempty(parts) && return (GlueGhost{D,R}[], NTuple{D,Int32}[], NTuple{D,Int8}[], T[],
                                  Int[]), UInt(0)
        ghosts = reduce(vcat, (x[1] for x in parts))
        firsts = reduce(vcat, (x[2] for x in parts))
        widths = reduce(vcat, (x[3] for x in parts))
        weights = reduce(vcat, (x[4] for x in parts))
        reads = sort!(unique!(reduce(vcat, (x[5] for x in parts))))
        return (ghosts, firsts, widths, weights, reads), UInt(0)
    end
    ghosts, allfirst, allwidth, allweights, reads = located
    W = reshape(allweights, k * D, length(ghosts))
    # The ghosts this rank computes, and those it asks other ranks for,
    # counted by owner and kept in the order located.
    P = commsize(forest.comm)
    mine = [i for i in eachindex(ghosts) if ghosts[i].source in owned]
    asked = GlueGhost{D,R}[]
    counts = zeros(Int, P)
    if P > 1
        theirs = [i for i in eachindex(ghosts) if !(ghosts[i].source in owned)]
        owner = [leafowner(forest, ghosts[i].source) for i in theirs]
        perm = sortperm(owner; alg=Base.Sort.DEFAULT_STABLE)
        asked = ghosts[theirs[perm]]
        foreach(o -> counts[o + 1] += 1, owner)
    end
    # What the other ranks ask this one for, in their rank order.
    received, rcounts = P > 1 ? alltoallv(forest.comm, asked, counts) :
                        (GlueGhost{D,R}[], Int[0])
    sfirst, swidth, sweights, _ = glue_stencils(T, forest, atlas, aligned, G, c, k,
                                                 positive, received)
    nonzero(cs) = [r - 1 for r in eachindex(cs) if cs[r] > 0]
    plan = GluePlan{T,D}(k,
                         Int32[ghosts[i].target - offset for i in mine],
                         NTuple{D,Int32}[ghosts[i].index for i in mine],
                         Int32[ghosts[i].source - offset for i in mine],
                         allfirst[mine], allwidth[mine], W[:, mine],
                         Int32[g.source - offset for g in received],
                         sfirst, swidth, reshape(sweights, k * D, length(received)),
                         nonzero(rcounts), filter(>(0), rcounts),
                         Int32[g.target - offset for g in asked],
                         NTuple{D,Int32}[g.index for g in asked],
                         nonzero(counts), filter(>(0), counts), reads,
                         Int32[ghosts[i].fold for i in mine],
                         Int32[g.fold for g in received],
                         any(g -> g.fold != 0, ghosts) ||
                             any(g -> g.fold != 0, received),
                         GlueRuns(), GlueRuns(), GlueRuns(), nothing, GlueBuffers())
    if backend isa CPU
        nb = length(owned)
        return GluePlan{T,D}((getfield(plan, f) for f in fieldnames(GluePlan)[1:21])...,
                             GlueRuns(plan.target, nb), GlueRuns(plan.sendsource, nb),
                             GlueRuns(plan.recvtarget, nb), nothing, GlueBuffers())
    end
    return GluePlan{T,D}((getfield(plan, f) for f in fieldnames(GluePlan)[1:(end - 2)])...,
                         upload_glue(plan, backend), GlueBuffers())
end

# The chart position of stored index `idx` of leaf `key`.
function ghost_position(::Type{R}, forest::Forest{D}, key::MortonKey{D},
                        idx::NTuple{D,<:Integer}, G::NTuple{D,Int},
                        c::NTuple{D,Int}) where {R,D}
    h = spacing(R, forest, level(key))
    lo, B = block_low(R, forest, key), block_base(forest, key)
    return ntuple(d -> nodeposition(lo[d], h, B[d], Int(idx[d]) - G[d], c[d], nothing), D)
end

# Every interpolated ghost of `regions`, located: the atlas names the
# patch and the position there, the search the source leaf, which must
# be at the target's level.
function locate_glue_ghosts(forest::Forest{D,R}, regions, G::NTuple{D,Int},
                            c::NTuple{D,Int}, atlas) where {D,R}
    out = GlueGhost{D,R}[]
    # Once per call, not per ghost: building them scans every leaf and
    # every patch, which per ghost was most of a patched schedule's build.
    geometry, table = PointGeometry(R, forest), patch_table(R, forest)
    for (b, δ, region) in regions
        key = forest.leaves[b]
        p = patch(forest, key)
        lvl = level(key)
        # The faces of `p` the region leaves through that are outflow faces
        # (M21): a ghost beyond one and a kinked glue is located at its clamp
        # onto the face plane, the outflow condition taken before the glue.
        ex = patch_exits(patch_conn(forest), key, δ)
        ext = patch_extents(forest, p)
        clampto = ntuple(D) do e
            ex[e] != 0 && facekind(forest, p, e, ex[e]) == OutflowFace || return nothing
            return R(ext[e][ex[e]])
        end
        for I in region
            idx = Tuple(I)
            ξ0 = ghost_position(R, forest, key, idx, G, c)
            ξ = ntuple(e -> clampto[e] === nothing ? ξ0[e] : clampto[e], D)
            x = chart_map(atlas, ξ, p)
            loc = chart_locate(atlas, x)
            loc === nothing && throw(ArgumentError(
                "the atlas $(typeof(atlas)) puts the ghost at $ξ of patch $p, at $x, in " *
                "no patch, though it lies across a glued face of patch $p in direction " *
                "$δ: a map must be defined past its patch's box, by the ghost width at " *
                "least (CODE.md, \"Finite differences across a glue\")"))
            # The patch across, or `p` itself across a face glued to its own
            # opposite face, a wrap. A point on a glued face may be given to
            # either side: both own their face planes (closed ownership).
            # The atlas may report the symmetry that carries its image back
            # (M21), which composes with the fold of a point past a symmetry
            # face of `q`.
            ξa, qa = loc[1], loc[2]
            mirrors, turn = reported_symmetry(forest, atlas, loc)
            folded = fold_patch_point(forest, ntuple(e -> R(ξa[e]), D), qa)
            folded === nothing && throw(ArgumentError(
                "the atlas $(typeof(atlas)) locates the ghost at $ξ of patch $p at " *
                "$(Tuple(ξa)) of patch $qa, past a face of patch $qa that is no " *
                "symmetry face — no mirror and no turned glue — so no fold brings it " *
                "back: the atlas returns a point inside a patch, or past its mirror or " *
                "turned faces only"))
            ξ′, q, fm, ft = folded
            mirrors = map(xor, mirrors, fm)
            turn = mod(turn + ft, 4)
            s = locate_point(forest, geometry, table, PatchPoint(ξ′, q))
            s === nothing && throw(ArgumentError(
                "no leaf of patch $q holds $ξ′, where the atlas locates the ghost at $ξ " *
                "of patch $p"))
            skey = forest.leaves[s]
            level(skey) == lvl || throw(ArgumentError(
                "the ghost at $ξ of patch $p (level $lvl) lies in leaf $skey of patch " *
                "$q, at level $(level(skey)): a set interpolated across a glue needs " *
                "every block within reach of the glue at one level"))
            push!(out, GlueGhost{D,R}(b, ntuple(d -> Int32(idx[d]), D), Int32(p), s,
                                      ntuple(d -> R(ξ′[d]), D),
                                      fold_column(forest, mirrors, turn)))
        end
    end
    return out
end

# The symmetry an atlas reports with a located point (M21): `(ξ, p)` reports
# none, `(ξ, p, (mirrors, turn))` the mirrors by label and the quarter turns
# that carry the image it located back to the point. A report on a forest
# without a symmetry of its own patches is a broken contract.
function reported_symmetry(forest::Forest{D}, atlas, loc) where {D}
    length(loc) == 2 && return ntuple(_ -> false, D), 0
    mirrors, turn = loc[3]
    !has_symmetry(forest) && (any(mirrors) || turn != 0) && throw(ArgumentError(
        "the atlas $(typeof(atlas)) reports the symmetry $(loc[3]) with a located point " *
        "on a forest with no mirror face and no turned glue: an atlas folds a point " *
        "only for a reduced layout, whose forest declares the symmetry"))
    return ntuple(k -> Bool(mirrors[k]), D), Int(turn)
end

# Whether a forest of patches has a symmetry at all (M21): a turned glue
# entry, or a reflecting face, the forest-wide keywords' included.
has_symmetry(forest::Forest) =
    ispatched(forest) && (patch_turn(forest) !== nothing || hasreflecting(forest))

# The point `ξ` of patch `q`, folded back into a patch's box through the
# forest's own faces (M21): mirrored across a reflecting face, carried
# across a turned glue entry by its axis map and offset into the patch
# across. Returns `(ξ′, q′, mirrors, turn)`, with the mirrors by label and
# the turns that carried it, or `nothing` where the point lies past a face
# that is neither. Exact up to the rounding of the reflection about the
# face, both maps being signed permutations of chart coordinates.
function fold_patch_point(forest::Forest{D,R}, ξ::NTuple{D,R}, q::Int) where {D,R}
    conn = patch_conn(forest)
    mirrors = ntuple(_ -> false, D)
    turn = 0
    for _ in 1:(4D)
        ext = patch_extents(forest, q)
        # A binding of its own: the closure would box the reassigned `ξ`.
        here = ξ
        e = findfirst(a -> here[a] < ext[a][1] || here[a] > ext[a][2], 1:D)
        e === nothing && return ξ, q, mirrors, turn
        side = ξ[e] < ext[e][1] ? 1 : 2
        kind = facekind(forest, q, e, side)
        if kind == ReflectingFace
            ξ = Base.setindex(ξ, 2 * ext[e][side] - ξ[e], e)
            k = mirror_label(forest, q, e, side)
            mirrors = Base.setindex(mirrors, !mirrors[k], k)
            continue
        end
        entry = conn.glue[glue_slot(q, e, side, D)]
        (entry.patch == 0 || entry.turn == 0) && return nothing
        # In root units, the affine map of the entry (see `GlueEntry`).
        h = (ext[1][2] - ext[1][1]) / conn.roots[q][1]
        x = ntuple(a -> (ξ[a] - ext[a][1]) / h, D)
        there = conn.extents[entry.patch]
        ξ = ntuple(D) do a
            y = x[Int(entry.perm[a])]
            r = entry.flip[a] ? entry.offset[a] - y : y + entry.offset[a]
            return there[a][1] + r * h
        end
        q = entry.patch
        turn = mod(turn + Int(entry.turn), 4)
    end
    return nothing
end

# A symmetry's column in a field set's tables (M25): the catalogue's column
# of the turn after the mirrors of the labels, for a Cartesian set, which
# is the only kind interpolated across a glue; 0 for none.
function fold_column(forest::Forest{D}, mirrors::NTuple{D,Bool}, turn::Int) where {D}
    !any(mirrors) && turn == 0 && return Int32(0)
    mask = sum(ntuple(k -> mirrors[k] ? 1 << (k - 1) : 0, D))
    return Int32(cartesian_column(forest, mask, turn))
end

# The stencils of the located ghosts `ghosts`: per ghost the stored index
# of its first point in the source block and its width per dimension,
# its weights, `k` per dimension, one after the other in one vector, and
# the leaves the stencils read (their sources, and the neighbors whose
# ghosts they read). A function of the ghosts and the replicated tree
# alone, so that the source's owner builds what the target's rank
# checked, bit for bit. What a stencil reads beyond its source is checked
# once per source block and direction (`cache`), not per ghost.
function glue_stencils(::Type{T}, forest::Forest{D}, atlas, aligned::Bool,
                       G::NTuple{D,Int}, c::NTuple{D,Int}, k::Int, positive::Bool,
                       ghosts) where {T,D}
    firsts = Vector{NTuple{D,Int32}}(undef, length(ghosts))
    widths = Vector{NTuple{D,Int8}}(undef, length(ghosts))
    weights = zeros(T, k * D * length(ghosts))
    cache = Dict{Tuple{Int,NTuple{D,Int}},Vector{Int}}()
    for (j, g) in enumerate(ghosts)
        firsts[j], widths[j] = glue_stencil!(weights, (j - 1) * k * D, cache, forest, atlas,
                                             aligned, G, c, k, positive, g)
    end
    reads = Int[]
    for ((s, _), nbrs) in cache
        push!(reads, s)
        append!(reads, nbrs)
    end
    return firsts, widths, weights, reads
end

# One located ghost's stencil, its weights into `weights[at + 1 … at + kD]`.
function glue_stencil!(weights::Vector{T}, at::Int, cache, forest::Forest{D,R}, atlas,
                       aligned::Bool, G::NTuple{D,Int}, c::NTuple{D,Int}, k::Int,
                       positive::Bool, g::GlueGhost{D}) where {T,D,R}
    N = forest.N
    S = promote_type(T, Float64)
    p = Int(g.from)
    skey = forest.leaves[g.source]
    q = patch(forest, skey)
    lvl = level(skey)
    h = spacing(R, forest, lvl)
    ξ′ = g.ξ
    al = aligned ? chart_aligned(atlas, p, q) : ntuple(_ -> false, D)
    lo = patch_extents(forest, q)
    npts = patch_roots(forest, q)
    spos = root_position(forest, skey.root)
    start = ntuple(e -> ((spos[e] << lvl) + Int(skey.coords[e])) * N, D)
    where_() = (ghost_position(R, forest, forest.leaves[g.target], g.index, G, c), p)
    fs = ntuple(_ -> Int32(0), D)
    ws = ntuple(_ -> Int8(0), D)
    overhang = ntuple(_ -> 0, D)
    for e in 1:D
        t = (S(ξ′[e]) - S(lo[e][1])) / S(h) - (c[e] == 1 ? 0 : S(1) / 2)
        n = (npts[e] << lvl) * N
        # The window: the patch's own points, its high face plane included
        # along a vertex-like dimension, every block's own (M22); and past a
        # symmetry face (M21: a mirror, a turned glue) on into the ghosts
        # phase 1 fills there, so that the stencil is centred as the full
        # domain's is.
        hi = c[e] == 1 ? n : n - 1
        sym(side) = (kind = facekind(forest, q, e, side); kind == ReflectingFace ||
                     (kind == OuterFace &&
                      patch_conn(forest).glue[glue_slot(q, e, side, D)].turn != 0))
        lowest = sym(1) ? -G[e] : 0
        highest = sym(2) ? hi + G[e] : hi
        if al[e]
            r = round(Int, t)
            abs(t - r) <= S(1) / 1000 || throw(ArgumentError(
                "the atlas $(typeof(atlas)) declares dimension $e of patch $q aligned " *
                "with patch $p (chart_aligned), but the ghost at $(where_()[1]) of patch " *
                "$p lands at $(t) spacings along it, not at a node"))
            f, w = r, 1
            weights[at + (e - 1) * k + 1] = one(T)
        else
            highest - k + 1 >= lowest || throw(ArgumentError(
                "patch $q has $(hi + 1) points along dimension $e at level $lvl, fewer " *
                "than the glue order $k"))
            f = clamp(floor(Int, t) - k ÷ 2 + 1, lowest, highest - k + 1)
            if positive && !(f <= t <= f + k - 1)
                # Past the patch's last centre, where two points would
                # extrapolate: the nearest alone (`glue_positive`, k = 2).
                f, w = t < f ? f : f + k - 1, 1
                weights[at + (e - 1) * k + 1] = one(T)
            else
                w = k
                glue_weights!(weights, at + (e - 1) * k, S, t, f, k)
            end
        end
        first = f - start[e] + G[e] + 1
        last = first + w - 1
        1 <= first && last <= N + 2G[e] + c[e] || throw(ArgumentError(
            "the stencil of the ghost at $(where_()[1]) of patch $p reaches outside the " *
            "stored array of its source block $skey along dimension $e"))
        # Beyond the own range, closed along a vertex-like dimension (M22):
        # the ghosts, which the neighbor within the patch fills.
        overhang = Base.setindex(overhang,
                                 first <= G[e] ? -1 : last > G[e] + N + c[e] ? 1 : 0, e)
        fs = Base.setindex(fs, Int32(first), e)
        ws = Base.setindex(ws, Int8(w), e)
    end
    haskey(cache, (g.source, overhang)) ||
        (cache[(g.source, overhang)] = check_overhang(forest, skey, overhang, where_()...))
    return fs, ws
end

# What a stencil reads beyond its source block's owned range is the
# source's ghosts inside its own patch, which phase 1 fills before this
# stage: a copy from a neighbor at the same level, a restriction from finer
# ones. Refused if a neighbor in one of those directions is missing (the
# stencil would read across a glue) or coarser, whose prolongation comes
# in phase 2, after this stage. Returns the neighbors' leaves, which
# `regrid!` keeps at their levels.
function check_overhang(forest::Forest{D}, skey::MortonKey{D}, overhang, ξ, p) where {D}
    reads = Int[]
    for δ0 in alldirections(Val(D))
        all(e -> δ0[e] == 0 || δ0[e] == overhang[e], 1:D) || continue
        # Across a reflecting or outflow face (M21) the ghosts are the
        # block's own mirrored or clamped points, or those of the block in
        # the rest of the direction, filled in phase 1 alike.
        δ, walls = wall_direction(forest, skey, δ0)
        all(iszero, δ) && continue
        crossing, nbrs = oriented_neighbors(forest, skey, δ)
        # A turned glue (M21) is copied in phase 1, as inside a patch.
        ok = !isempty(nbrs) && all(nb -> level(nb) >= level(skey), nbrs) &&
             (!iscrossing(crossing) || (crossing.glue != 0 && !iskinked(forest, crossing)))
        ok || throw(ArgumentError(
            "the stencil of the ghost at $ξ of patch $p reads the ghosts of its source " *
            "block $skey in direction $δ, which no block of the same level or finer " *
            "in its patch fills before the ghosts across the glue are: the ghost lies " *
            "too deep in the patch across, or a coarser block is within reach of the " *
            "glue"))
        foreach(nb -> push!(reads, find_leaf(forest, nb)), nbrs)
    end
    return reads
end

# The value of the stencil `j` for variable `v`: the tensor product of its
# weights over the source block `s`'s points (M20), summed one dimension
# at a time, the first innermost, each loop as long as the stencil's width
# there — one along an aligned dimension, so that a ghost with shared
# coordinates costs its taps and not `K^D`. The same arithmetic for a
# ghost filled in place and for one evaluated into a message, on every
# backend, so that both are the serial value bit for bit.
@inline function glue_value(work, s, f, w, weights, j, v, ::Val{1}, ::Val{K}) where {K}
    acc = zero(eltype(work))
    @inbounds for i1 in 1:Int(w[1])
        acc += weights[i1, j] * work[Int(f[1]) + i1 - 1, v, s]
    end
    return acc
end
@inline function glue_value(work, s, f, w, weights, j, v, ::Val{2}, ::Val{K}) where {K}
    acc = zero(eltype(work))
    @inbounds for i2 in 1:Int(w[2])
        a1 = zero(eltype(work))
        for i1 in 1:Int(w[1])
            a1 += weights[i1, j] * work[Int(f[1]) + i1 - 1, Int(f[2]) + i2 - 1, v, s]
        end
        acc += weights[K + i2, j] * a1
    end
    return acc
end
@inline function glue_value(work, s, f, w, weights, j, v, ::Val{3}, ::Val{K}) where {K}
    acc = zero(eltype(work))
    @inbounds for i3 in 1:Int(w[3])
        a2 = zero(eltype(work))
        for i2 in 1:Int(w[2])
            a1 = zero(eltype(work))
            for i1 in 1:Int(w[1])
                a1 += weights[i1, j] *
                      work[Int(f[1]) + i1 - 1, Int(f[2]) + i2 - 1, Int(f[3]) + i3 - 1, v, s]
            end
            a2 += weights[K + i2, j] * a1
        end
        acc += weights[2K + i3, j] * a2
    end
    return acc
end

# A ghost's value through the symmetry its fold collected (M21): the
# stencil's for source variable `vars[v, col]`, times the factor at column
# `col = fold[j]`, where that is not 0. `F` says
# whether the plan has a folded ghost at all, so that a plan without one
# compiles the plain path only, the tables then unread.
@inline function folded_value(work, s, f, w, weights, j, v, fold, factors, vars,
                              ::Val{F}, ::Val{D}, ::Val{K}) where {F,D,K}
    if F
        col = Int(fold[j])
        col != 0 &&
            return factors[v, col] *
                   glue_value(work, s, f, w, weights, j, Int(vars[v, col]), Val(D),
                              Val(K))
    end
    return glue_value(work, s, f, w, weights, j, v, Val(D), Val(K))
end

# On the CPU the three kernels run by owner, as every per-block pass does:
# one workgroup per block, its entries the block's (`order[start[b] …
# start[b + 1] - 1]`), every variable of an entry in turn. A local ghost
# and a received one belong to their target block, a ghost evaluated for
# another rank to its source block.
@kernel function glue_owner_kernel!(work, @Const(order), @Const(start), @Const(target),
                                    @Const(index), @Const(source), @Const(firsts),
                                    @Const(widths), @Const(weights), @Const(fold),
                                    @Const(factors), @Const(vars), nvars, ::Val{F},
                                    ::Val{D}, ::Val{K}) where {F,D,K}
    i, b = @index(Global, NTuple)
    @inbounds begin
        r = Int(start[b]) + i - 1
        if r < Int(start[b + 1])
            j = Int(order[r])
            idx = ntuple(d -> Int(index[j][d]), Val(D))
            for v in 1:nvars
                work[idx..., v, Int(target[j])] =
                    folded_value(work, Int(source[j]), firsts[j], widths[j], weights, j, v,
                                 fold, factors, vars, Val(F), Val(D), Val(K))
            end
        end
    end
end
@kernel function glue_owner_pack_kernel!(buf, @Const(work), @Const(order), @Const(start),
                                         @Const(source), @Const(firsts), @Const(widths),
                                         @Const(weights), @Const(fold), @Const(factors),
                                         @Const(vars), nvars, ::Val{F},
                                         ::Val{D}, ::Val{K}) where {F,D,K}
    i, b = @index(Global, NTuple)
    @inbounds begin
        r = Int(start[b]) + i - 1
        if r < Int(start[b + 1])
            j = Int(order[r])
            for v in 1:nvars
                buf[(j - 1) * nvars + v] =
                    folded_value(work, Int(source[j]), firsts[j], widths[j], weights, j, v,
                                 fold, factors, vars, Val(F), Val(D), Val(K))
            end
        end
    end
end
@kernel function glue_owner_unpack_kernel!(work, @Const(buf), @Const(order), @Const(start),
                                           @Const(target), @Const(index), nvars,
                                           ::Val{D}) where {D}
    i, b = @index(Global, NTuple)
    @inbounds begin
        r = Int(start[b]) + i - 1
        if r < Int(start[b + 1])
            j = Int(order[r])
            idx = ntuple(d -> Int(index[j][d]), Val(D))
            for v in 1:nvars
                work[idx..., v, Int(target[j])] = buf[(j - 1) * nvars + v]
            end
        end
    end
end


# A ghost whose source is on this rank: one work item per point and
# variable, each writing its own slot.
@kernel function glue_kernel!(work, @Const(target), @Const(index), @Const(source),
                              @Const(firsts), @Const(widths), @Const(weights),
                              @Const(fold), @Const(factors), @Const(vars), ::Val{F},
                              ::Val{D}, ::Val{K}) where {F,D,K}
    j, v = @index(Global, NTuple)
    @inbounds begin
        acc = folded_value(work, Int(source[j]), firsts[j], widths[j], weights, j, v, fold,
                           factors, vars, Val(F), Val(D), Val(K))
        work[ntuple(d -> Int(index[j][d]), Val(D))..., v, Int(target[j])] = acc
    end
end

# A ghost of another rank's block, evaluated into the send buffer, the
# variables of a point together.
@kernel function glue_pack_kernel!(buf, @Const(work), @Const(source), @Const(firsts),
                                   @Const(widths), @Const(weights), @Const(fold),
                                   @Const(factors), @Const(vars), nvars, ::Val{F},
                                   ::Val{D}, ::Val{K}) where {F,D,K}
    j, v = @index(Global, NTuple)
    @inbounds buf[(j - 1) * nvars + v] =
        folded_value(work, Int(source[j]), firsts[j], widths[j], weights, j, v, fold,
                     factors, vars, Val(F), Val(D), Val(K))
end

# A received ghost, copied into place.
@kernel function glue_unpack_kernel!(work, @Const(buf), @Const(target), @Const(index),
                                     nvars, ::Val{D}) where {D}
    j, v = @index(Global, NTuple)
    @inbounds work[ntuple(d -> Int(index[j][d]), Val(D))..., v, Int(target[j])] =
        buf[(j - 1) * nvars + v]
end

# The fill of the interpolated ghosts, after phase 1 and the boundary hook:
# the receives posted, the sends evaluated and sent, the local ghosts
# filled in place while the messages travel, then the received ones
# copied in. Its sends are waited for here, so that the fill's other
# stages see nothing of this one; every rank posts its receives before it
# waits, so the wait cannot deadlock.
function run_glue!(fs::FieldSet{T,D}, plan::GluePlan{<:Any,D}, backend, comm;
                   maptables=fs.tables) where {T,D}
    isempty(plan) && return nothing
    tables = plan.device === nothing ? plan : plan.device
    run_glue!(fs, plan, tables, backend, comm; maptables=maptables)
    return nothing
end

# The glue stage of a fill, behind a barrier, so that a set without one
# compiles none of it. A set with a chart index (M25) has none of its
# ghosts beyond a kinked entry written: a chart component is not a scalar
# across the kink, and its interpolation there, through both charts'
# Jacobians, is TreeGRRMHD's AMR-17, not this ("Chart components and
# groups" in CODE.md). `tables` are the set's, or its group's.
function run_glue_stage!(fs::FieldSet, plan, backend, comm; tables=fs.tables)
    isempty(plan) && return nothing
    ischartset(fs) && return nothing
    Base.inferencebarrier(run_glue!)(fs, plan, backend, comm; maptables=tables)
    return nothing
end

function run_glue!(fs::FieldSet{T,D}, plan::GluePlan{<:Any,D}, tables, backend,
                   comm; maptables=fs.tables) where {T,D}
    nv = fs.nvars
    bufs = glue_buffers!(plan, T, backend, comm, nv)
    recvs = Any[]
    for (peer, r) in zip(plan.recvpeers, segment_ranges(plan.recvcounts, nv))
        push!(recvs, irecv(comm, view(bufs.wirerecv, r), peer, GLUE_TAG))
    end
    sends = Any[]
    nb = nblocks(fs)
    # A folded ghost (M21) reads the set's tables; without one the plan's
    # weights stand in for them, unread.
    F = plan.folded
    factors, vars = F ? (maptables.factors, maptables.vars) :
                    (tables.weights, tables.weights)
    if !isempty(plan.sendpeers)
        if backend isa CPU
            runs = plan.sendruns
            launch_by_owner!(glue_owner_pack_kernel!, backend, bufs.send, fs.work,
                             runs.order, runs.start, plan.sendsource, plan.sendfirst,
                             plan.sendwidth, plan.sendweights, plan.sendfold, factors,
                             vars, nv, Val(F), Val(D), Val(plan.k);
                             ndrange=(runs.longest, nb), whole=false)
        else
            glue_pack_kernel!(backend)(bufs.send, fs.work, tables.sendsource,
                                       tables.sendfirst, tables.sendwidth,
                                       tables.sendweights, tables.sendfold, factors,
                                       vars, nv, Val(F), Val(D), Val(plan.k);
                                       ndrange=(length(plan.sendsource), nv))
        end
        synchronize(backend)
        bufs.wiresend === bufs.send || copyto!(bufs.wiresend, bufs.send)
        for (peer, r) in zip(plan.sendpeers, segment_ranges(plan.sendcounts, nv))
            push!(sends, isend(comm, view(bufs.wiresend, r), peer, GLUE_TAG))
        end
    end
    if !isempty(plan.target)
        if backend isa CPU
            runs = plan.localruns
            launch_by_owner!(glue_owner_kernel!, backend, fs.work, runs.order, runs.start,
                             plan.target, plan.index, plan.source, plan.first, plan.width,
                             plan.weights, plan.fold, factors, vars, nv, Val(F), Val(D),
                             Val(plan.k); ndrange=(runs.longest, nb), whole=false)
        else
            glue_kernel!(backend)(fs.work, tables.target, tables.index, tables.source,
                                  tables.first, tables.width, tables.weights, tables.fold,
                                  factors, vars, Val(F), Val(D), Val(plan.k);
                                  ndrange=(length(plan.target), nv))
        end
    end
    if !isempty(recvs)
        waitall(comm, recvs)
        bufs.wirerecv === bufs.recv || copyto!(bufs.recv, bufs.wirerecv)
        if backend isa CPU
            runs = plan.recvruns
            launch_by_owner!(glue_owner_unpack_kernel!, backend, fs.work, bufs.recv,
                             runs.order, runs.start, plan.recvtarget, plan.recvindex, nv,
                             Val(D); ndrange=(runs.longest, nb), whole=false)
        else
            glue_unpack_kernel!(backend)(fs.work, bufs.recv, tables.recvtarget,
                                         tables.recvindex, nv, Val(D);
                                         ndrange=(length(plan.recvtarget), nv))
        end
    end
    synchronize(backend)
    isempty(sends) || waitall(comm, sends)
    return nothing
end

# --- The copies of a point across glues --------------------------------------
#
# What stage A's members and the mask's primary at a kinked glue are found
# from (M22): the copies of a point across the glues of a forest of
# patches.

# Every copy of the point at doubled coordinates `y` of patch `p` (twice
# its position in spacings of level `lvl`, so that a cell center is odd
# and never on a face), following each glued face it lies on, as
# `(patch, y, turn, class, chart)`, itself first. A glue that turns the
# axes may carry the point onto a dimension of the other patch with
# another centering, where no point of the set lies but, in a group
# (M25), a point of the member the map names: `keep(q, z, turn, chart)`
# says whether an image is a copy (`copy_filter`), and one that is not is
# neither kept nor followed.
#
# Beside a symmetry (M21) a patch may hold several copies that are exact
# images of each other through a turned entry. `turn` is the quarter turns
# of the forest's turn that carry the first copy's frame to this one's —
# the first copy's value is `Qᵗ` of this one's, `Q` the set's map — summed
# along the turned entries crossed; and `class` numbers the classes of
# exact copies, the copies joined by turned entries, which a kinked entry
# separates: a class is one copy of the full domain, and stage A's members
# are the classes ("Stage A beside a symmetry" in CODE.md). Without a
# turned entry every copy is its own class, turn 0. `chart` is the map of
# the chart axes from the first copy's frame to this one's, the glues'
# axis maps composed along the way in the form a schedule's key holds
# (`glue_axes`), so that a component along a chart axis is read through
# it (M25).
function glue_copies(conn::Patches{D}, p::Int, y::NTuple{D,Int}, lvl::Int, N::Int,
                     keep) where {D}
    copies = [(p, y, 0, 1, identity_map())]
    parent = [1]                                 # the classes, as a union-find
    find(x) = (while parent[x] != x; x = parent[x]; end; x)
    i = 1
    while i <= length(copies)
        q, z, tq, cq, Pq = copies[i]
        n = conn.roots[q]
        for e in 1:D, side in 1:2
            z[e] == (side == 1 ? 0 : 2N * (n[e] << lvl)) || continue
            entry = conn.glue[glue_slot(q, e, side, D)]
            entry.patch == 0 && continue
            there = ntuple(D) do a
                x = z[Int(entry.perm[a])]
                o = 2N * (entry.offset[a] << lvl)
                return entry.flip[a] ? o - x : x + o
            end
            exact = entry.turn != 0
            P = Pq ∘ gather_map(entry.perm, entry.flip)
            keep(entry.patch, there, mod(tq + Int(entry.turn), 4), P) || continue
            at = findfirst(x -> x[1] == entry.patch && x[2] == there, copies)
            if at === nothing
                if exact
                    push!(copies, (entry.patch, there, mod(tq + Int(entry.turn), 4), cq, P))
                else
                    push!(parent, length(parent) + 1)
                    push!(copies, (entry.patch, there, tq, length(parent), P))
                end
            elseif exact
                a, b = find(cq), find(copies[at][4])
                a != b && (parent[max(a, b)] = min(a, b))
            end
        end
        i += 1
    end
    return [(q, z, t, find(k), P) for (q, z, t, k, P) in copies]
end

# --- Stage A: the copies of a point on a kinked glue (M22) -------------------
#
# Across a glue a set is interpolated at (`glue = :interpolate`), the
# patches holding a point of a glued face evolve it by different stencils,
# and their copies differ by the scheme's error. Stage A makes them one
# number, their mean (M22 rule 4; the prototype's "averaged right-hand
# sides", M20 in HISTORY.md), before stages W, P and 0, which carry it to
# every other copy inside each patch. The members of a point are the
# within-patch primaries of the patches holding it, one a patch, or more
# where a patch is glued to itself: found by following the glues of every
# glued face the point lies on (`glue_copies`), in each patch's integer
# coordinates, so exactly, and ordered by patch and then by position. Every
# block holding a member writes the same mean, computed by every rank alike
# from the members in that order (`mean_gather_kernel!`), so the copies are
# one number bit for bit.
#
# Over a distributed forest the members another rank holds come in one
# message round under `GLUE_MEAN_TAG`, the sender packing its members'
# values unchanged; the means are computed where they are written, so no
# second round is needed. Both ends derive the layout from the tree: per
# peer, the entries sorted by the receiving member's global leaf and stored
# index, then the sending member's, the variables of a value together.
#
# The buffers — the means, `nvars × n`; the values sent and received —
# are made on the first fill and kept with the plan, remade when the
# variable count changes, and freed with the schedule, as the glue plan's
# are.

# The tag of stage A's round, past the interpolated ghosts'.
const GLUE_MEAN_TAG = 37

mutable struct MeanBuffers
    means::Any
    send::Any
    recv::Any
    wiresend::Any
    wirerecv::Any
    nofactors::Any         # what stands in for a set's factors, unread
    nvars::Int
end
MeanBuffers() = MeanBuffers(nothing, nothing, nothing, nothing, nothing, nothing, 0)

struct GlueMeans{MP}
    targets::MP            # the members of this rank's within-patch primaries
    sends::MP              # one member each: a value another rank needs
    sendpeers::Vector{Int}
    sendcounts::Vector{Int}
    recvpeers::Vector{Int}
    recvcounts::Vector{Int}
    buffers::MeanBuffers
end
Base.isempty(g::GlueMeans) = length(g.targets) == 0 && length(g.sends) == 0

# The doubled patch coordinates of stored index `idx` of leaf `k` (twice its
# position in spacings of `k`'s level, a cell centre odd), as `glue_copies`
# takes a point.
function doubled_point(forest::Forest{D}, k::MortonKey{D}, idx::NTuple{D,Int},
                       G::NTuple{D,Int}, c::NTuple{D,Int}) where {D}
    lvl = level(k)
    N = forest.N
    rootpos = root_position(forest, k.root)
    return ntuple(D) do e
        g = (rootpos[e] << lvl) + Int(k.coords[e])
        return 2 * (g * N + idx[e] - G[e] - 1) + 1 - c[e]
    end
end

# The within-patch primary of the point at doubled coordinates `z` of patch
# `q`, at level `lvl`: the global leaf holding it on its high planes where a
# block lies below along a dimension it is shared in (the greatest class
# tuple, as `piece_primary` decides inside a patch), and its stored index.
# Every leaf within reach of a kinked glue is at one level (*No refinement
# boundary at a glue*), so the leaf is at `lvl`.
function patch_primary(forest::Forest{D}, q::Int, z::NTuple{D,Int}, lvl::Int,
                       G::NTuple{D,Int}, c::NTuple{D,Int}) where {D}
    N = forest.N
    conn = patch_conn(forest)
    g = ntuple(e -> (c[e] == 1 && z[e] > 0 && z[e] % (2N) == 0) ? z[e] ÷ (2N) - 1 :
                    z[e] ÷ (2N), D)
    root, coords, _ = glued_node(conn, q, g, lvl, Crossing())
    j = find_leaf(forest, MortonKey{D}(Int32(root), Int8(lvl), map(UInt32, coords)))
    j === nothing && error(
        "a point on a kinked glue at $z of patch $q has no leaf at level $lvl " *
        "holding it; every leaf within reach of the glue is at one level, so this " *
        "is a bug")
    idx = ntuple(e -> (z[e] - (1 - c[e])) ÷ 2 - g[e] * N + G[e] + 1, D)
    return j, idx
end

# Whether an image of a point of member `m` of a group of layouts
# `layouts`, at doubled coordinates `z`, reached with `turn` turns and the
# chart map `P`, is a copy: a point of the member the map's column names
# (`memberof(m, column)`), in that member's layout. For a set alone, the
# one member itself: an image with another centering is no copy.
function copy_filter(forest::Forest{D}, layouts::Vector, memberof, m::Int) where {D}
    cat = map_catalogue(forest)
    return function (q, z, t, P)
        col = mapindex(cat, MapPair(P, turn_map(forest, t)))
        n = memberof(m, col)
        n == 0 && return false
        c = layouts[n][2]
        return all(a -> iseven(z[a]) == (c[a] == 1), 1:D)
    end
end

# The members of the point at stored index `idx` of global leaf `j`, in
# member `m` of a group of layouts `layouts` (`(G, c)` per member; one for
# a set alone): per class of exact copies (M21; without a turned entry,
# per patch) its within-class primary — the copy on the lowest patch, at
# the greatest position there, and the leaf holding it there as
# `piece_primary` decides — as `(patch, doubled point, member, leaf,
# stored index, column)`, by patch and then by position. `column` is the
# catalogue entry the member is read through from `j`'s frame, the chart
# map of the way there with the turn's Cartesian map, and `member` the
# member of the group it names (`memberof(m, column)`), whose layout the
# leaf and index are found in.
function glue_members(forest::Forest{D}, j::Int, idx::NTuple{D,Int}, m::Int,
                      layouts::Vector, memberof) where {D}
    k = forest.leaves[j]
    lvl = level(k)
    G, c = layouts[m]
    y = doubled_point(forest, k, idx, G, c)
    copies = glue_copies(patch_conn(forest), patch(forest, k), y, lvl, forest.N,
                         copy_filter(forest, layouts, memberof, m))
    reps = Tuple{Int,NTuple{D,Int},Int,SignedPerm}[]
    for cl in unique(x[4] for x in copies)
        q, z, t, _, P = argmin(x -> (x[1], map(-, x[2])), filter(x -> x[4] == cl, copies))
        push!(reps, (q, z, t, P))
    end
    sort!(reps; by=r -> (r[1], r[2]))
    cat = map_catalogue(forest)
    return map(reps) do (q, z, t, P)
        col = mapindex(cat, ispatched(forest) ?
                            MapPair(P, turn_map(forest, t)) : MapPair(P, P))
        n = memberof(m, col)                     # a copy: `copy_filter`
        Gn, cn = layouts[n]
        return (q, z, n, patch_primary(forest, q, z, lvl, Gn, cn)..., col)
    end
end

# Stage A's plan for a set of ghost widths `G` and staggers `c` over a
# forest of patches it is interpolated across, or `nothing` where no own
# point lies on a glued face (a set cell-like along every glued normal).
glue_means(forest::Forest{D}, G::NTuple{D,Int}, c::NTuple{D,Int}, backend) where {D} =
    glue_means(forest, [(G, c)], (m, col) -> 1, backend)

# Stage A's targets of member `m` of a group of layouts `layouts` (one for
# a set alone) among global leaves `offset .+ range`, pushed onto
# `targets` in block order (`glue_means`).
function glue_targets!(targets, forest::Forest{D}, conn, offset::Int, range, m::Int,
                       layouts::Vector, memberof) where {D}
    N = forest.N
    G, c = layouts[m]
    for b in range
        j = offset + b
        k = forest.leaves[j]
        # The kinked faces only (M21): a point on turned faces alone is no
        # target of stage A, its copies one number by stage 0.
        p = patch(forest, k)
        faces = filter(((e, s),) -> c[e] == 1 && conn.glue[glue_slot(p, e, s, D)].turn == 0,
                       glued_faces(conn, k))
        isempty(faces) && continue
        bits = primary_bits(forest, j, c; acrossglue=false)
        for cls in closed_pieces(c)
            (bits >> piece_index(cls)) & 0x1 == 0x1 || continue
            any(((e, s),) -> cls[e] == (s == 1 ? 0 : 2), faces) || continue
            rng = ntuple(d -> piece_range(N, G[d], c[d], piece_span(cls[d])), D)
            for I in CartesianIndices(rng)
                idx = Tuple(I)
                members = glue_members(forest, j, idx, m, layouts, memberof)
                length(members) > 1 || continue
                any(x -> x[3] == m && x[4] == j && x[5] == idx, members) || error(
                    "the within-patch primary at $idx of leaf $j is not among the " *
                    "members of its point on a kinked glue; this is a bug")
                push!(targets, (m, j, idx, members))
            end
        end
    end
    return targets
end

# The same, joint over the members of a group (M25), whose layouts are
# `layouts` and whose tables say which member a column reads
# (`memberof(m, col)`): a point on a kinked glue has its copies in the
# members its maps carry it to, whichever member it is a point of, and is
# averaged over all of them, every block holding one writing the same
# mean. One plan for the group, one message round: a value sent is a
# member's, and both ends key it by the target's member and the sender's.
function glue_means(forest::Forest{D}, layouts::Vector, memberof, backend) where {D}
    conn = patch_conn(forest)
    N = forest.N
    owned = blockrange(forest)
    offset = first(owned) - 1
    me = commrank(forest.comm)
    # This rank's targets: per member and block on a glued face, the pieces
    # of its closed box on that face whose copy is the within-patch primary.
    # Searched member by member in threaded chunks of blocks, each into its
    # own buffer, concatenated in member and chunk order, so the plan is the
    # same at any thread count. The catalogue the search reads is built
    # first, since it is built on first use.
    map_catalogue(forest)
    Member = Tuple{Int,NTuple{D,Int},Int,Int,NTuple{D,Int},Int}
    Target = Tuple{Int,Int,NTuple{D,Int},Vector{Member}}
    nb = length(owned)
    targets = Target[]
    for m in eachindex(layouts)
        parts = [Target[] for _ in threadchunks(nb)]
        threaded_chunks(nb) do ci, range
            glue_targets!(parts[ci], forest, conn, offset, range, m, layouts, memberof)
        end
        foreach(part -> append!(targets, part), parts)
    end
    isempty(targets) && !isdistributed(forest) && return nothing
    # What is sent and received: a member held elsewhere, per pair of a
    # target and a member, keyed by both with their members, so both ends
    # sort alike.
    Key = Tuple{Int,Int,Int,NTuple{D,Int},Int,Int,NTuple{D,Int}}
    recv = Key[]
    send = Key[]
    for (m, j, idx, members) in targets, (_, _, n, mj, midx, _) in members
        (n == m && mj == j && midx == idx) && continue
        o = leafowner(forest, mj)
        o == me && continue
        # Received: member `(n, mj, midx)` of target `(m, j, idx)`, from `o`.
        push!(recv, (o, m, j, idx, n, mj, midx))
        # Sent: this target's value to `o`, for its target `(n, mj, midx)`,
        # keyed as `o` keys the receive, so that both sort alike.
        push!(send, (o, n, mj, midx, m, j, idx))
    end
    sort!(recv)
    sort!(send)
    M = isempty(targets) ? 1 : maximum(t -> length(t[4]), targets)
    host = host_means(Val(D), length(targets), M, false)
    slot = Dict{Tuple{Int,Int,NTuple{D,Int},Int,Int,NTuple{D,Int}},Int}(
        r[2:end] => i for (i, r) in enumerate(recv))
    for (i, (m, j, idx, members)) in enumerate(targets)
        G = layouts[m][1]
        host.members[i] = Int32(m)
        host.blocks[i] = Int32(j - offset)
        host.points[i] = map(Int32, idx)
        host.statepoints[i] = ntuple(d -> Int32(idx[d] - G[d]), D)
        host.mcount[i] = Int32(length(members))
        for (x, (_, _, n, mj, midx, col)) in enumerate(members)
            Gn = layouts[n][1]
            host.mc[x, i] = Int32(col)
            host.mmember[x, i] = Int32(n)
            if leafowner(forest, mj) == me
                host.mblock[x, i] = Int32(mj - offset)
                host.mpoint[x, i] = map(Int32, midx)
                host.mstatepoint[x, i] = ntuple(d -> Int32(midx[d] - Gn[d]), D)
            else
                host.mslot[x, i] = Int32(slot[(m, j, idx, n, mj, midx)])
            end
        end
    end
    sends = host_means(Val(D), length(send), 1, false)
    for (i, (_, _, _, _, m, j, idx)) in enumerate(send)
        G = layouts[m][1]
        sends.mcount[i] = Int32(1)
        sends.mmember[1, i] = Int32(m)
        sends.mblock[1, i] = Int32(j - offset)
        sends.mpoint[1, i] = map(Int32, idx)
        sends.mstatepoint[1, i] = ntuple(d -> Int32(idx[d] - G[d]), D)
    end
    function peers(list)
        ps = unique(first.(list))
        return ps, [count(x -> x[1] == p, list) for p in ps]
    end
    sendpeers, sendcounts = peers(send)
    recvpeers, recvcounts = peers(recv)
    return GlueMeans(todevice(backend, host), todevice(backend, sends), sendpeers,
                     sendcounts, recvpeers, recvcounts, MeanBuffers())
end

# The buffers of a run of `nv` variables, made or remade when the count
# changes, and synchronized when they are, as `glue_buffers!`'s are.
function mean_buffers!(g::GlueMeans, ::Type{T}, backend, comm, nv::Int) where {T}
    bufs = g.buffers
    if bufs.means === nothing || bufs.nvars != nv
        ns, nr = sum(g.sendcounts; init=0), sum(g.recvcounts; init=0)
        bufs.means = allocate(backend, T, (nv, length(g.targets)))
        bufs.send = allocate(backend, T, (nv, ns))
        bufs.recv = allocate(backend, T, (nv, nr))
        bufs.nofactors = allocate(backend, floattype(T), (1, 1))
        staged = hoststaging(comm, vec(bufs.send))
        bufs.wiresend = staged ? Vector{T}(undef, nv * ns) : vec(bufs.send)
        bufs.wirerecv = staged ? Vector{T}(undef, nv * nr) : vec(bufs.recv)
        bufs.nvars = nv
        synchronize(backend)
    end
    return bufs
end

# Stage A on `arrays`, the working arrays of a set alone or of a group's
# members (M25) or, with `state`, state-shaped ones: the receives posted,
# this rank's members packed and sent, the means formed once the receives
# are in and written back. Its sends are waited for here, so the stages
# after it see nothing of this one. `tables` holds each member's tables,
# which a member read through a column other than the identity's is read
# through — across a turned entry (M21) or a glue that turns the chart
# axes (M25); what is sent is packed as stored, the receiver turning it.
# Over a forest that applies no map but the identity, tables of the right
# types stand in for them, unread: a matrix of one number for the factors,
# and the points' own member columns, `Int32` like a variable table, for
# the variables. A stand-in of another element type would compile the kernel's
# `Int` of a variable as a float conversion, whose `InexactError` boxes its
# value: a device allocation on the throwing branch, which AMDGPU reports as
# a malloc hostcall (`CODE.md`, "Rules that span several files", *One
# kernel for every transfer*).
function run_glue_means!(arrays::Tuple, nv::Integer, g::GlueMeans, backend, comm, tables;
                         state::Bool=false)
    T = eltype(first(arrays))
    bufs = mean_buffers!(g, T, backend, comm, Int(nv))
    recvs = Any[]
    for (peer, r) in zip(g.recvpeers, segment_ranges(g.recvcounts, nv))
        push!(recvs, irecv(comm, view(bufs.wirerecv, r), peer, GLUE_MEAN_TAG))
    end
    sends = Any[]
    dummy = bufs.nofactors
    factors = map(t -> t === nothing ? dummy : t.factors, tables)
    vars = map(t -> t === nothing ? g.targets.mc : t.vars, tables)
    dummies = map(_ -> dummy, tables)
    if !isempty(g.sendpeers)
        sendvars = map(_ -> g.sends.mc, tables)
        gather_means!(bufs.send, arrays, bufs.recv, g.sends, nv, dummies, sendvars,
                      backend; state=state)
        synchronize(backend)
        bufs.wiresend === vec(bufs.send) || copyto!(bufs.wiresend, vec(bufs.send))
        for (peer, r) in zip(g.sendpeers, segment_ranges(g.sendcounts, nv))
            push!(sends, isend(comm, view(bufs.wiresend, r), peer, GLUE_MEAN_TAG))
        end
    end
    if !isempty(recvs)
        waitall(comm, recvs)
        bufs.wirerecv === vec(bufs.recv) || copyto!(vec(bufs.recv), bufs.wirerecv)
    end
    gather_means!(bufs.means, arrays, bufs.recv, g.targets, nv, factors, vars, backend;
                  state=state)
    write_means!(arrays, bufs.means, g.targets, nv, backend; state=state)
    synchronize(backend)
    isempty(sends) || waitall(comm, sends)
    return nothing
end

# The mark a group member's schedule holds for stage A (M25): the plan is
# the group's, joint over its members (`group_means`).
struct GroupStageA end
const GROUP_STAGE_A = GroupStageA()

run_stage_a!(A, fs::FieldSet, ::GroupStageA, backend, comm; kwargs...) =
    throw(ArgumentError(
        "this schedule was built for a member of a SetGroup, whose stage A averages the " *
        "copies of a point on a kinked glue over every member holding one: fill and " *
        "unify the member with its group, `fill_ghosts!(group, schedules)`"))

# The layouts of a group's members and the member a column names, as
# `glue_copies` asks them for member `m`.
group_copies(group, m::Int) =
    (; layouts=[(fs.G, staggers(fs)) for fs in group.sets],
     memberof=(k, col) -> group.tables[k] === nothing ? k : Int(group.tables[k].member[col]),
     m=m)

# A group's stage A over the forest as it is (M25), or `nothing` where its
# members' schedules have none: built on the first fill after a change of
# the forest and kept with the group, since it depends on the members'
# layouts and the group's tables, which no one member's schedule holds.
function group_means(group::SetGroup, schedules::Tuple, backend)
    any(s -> s.means isa GroupStageA, schedules) || return nothing
    forest = first(group.sets).forest
    cached = group.means[]
    cached !== nothing && cached[1] == generation(forest) && return cached[2]
    member = group_copies(group, 1)
    plan = Base.inferencebarrier(glue_means)(forest, member.layouts, member.memberof,
                                             backend)
    group.means[] = (generation(forest), plan)
    return plan
end

# Stage A where a schedule has one, behind a barrier, so that a forest
# without a kinked glue compiles none of it.
function run_stage_a!(A, fs::FieldSet, means, backend, comm; state::Bool=false,
                      tables=fs.tables)
    means === nothing && return nothing
    Base.inferencebarrier(run_glue_means!)((A,), fs.nvars, means, backend, comm,
                                           (tables,); state=state)
    return nothing
end

# A group's stage A on its members' `arrays`, through the group's tables.
function run_group_stage_a!(arrays::Tuple, group::SetGroup, schedules::Tuple, backend;
                            state::Bool=false)
    plan = group_means(group, schedules, backend)
    plan === nothing && return nothing
    Base.inferencebarrier(run_glue_means!)(arrays, first(group.sets).nvars, plan, backend,
                                           first(group.sets).forest.comm, group.tables;
                                           state=state)
    return nothing
end

# The mask's bits of global leaf `j` of a set interpolated across its
# glues: of the within-patch primaries `bits`, those of a piece on a glued
# face only where the block's copy is the member on the lowest patch,
# then at the greatest position within it, which is the primary the
# reductions count once. The patches holding a point are the same along a
# piece, since a glue joins a whole face to a whole face. A member `m` of a
# group (M25) counts the copies its group's other members hold too
# (`layouts`, `memberof`), so that over the group an element is counted
# once.
function glue_lowest_bits(forest::Forest{D}, j::Int, c::NTuple{D,Int}, G::NTuple{D,Int},
                          bits::UInt32; layouts=[(G, c)], memberof=(m, col) -> 1,
                          m::Int=1) where {D}
    conn = patch_conn(forest)
    k = forest.leaves[j]
    N = forest.N
    p = patch(forest, k)
    faces = filter(((e, s),) -> c[e] == 1 && conn.glue[glue_slot(p, e, s, D)].turn == 0,
                   glued_faces(conn, k))
    isempty(faces) && return bits
    for cls in closed_pieces(c)
        (bits >> piece_index(cls)) & 0x1 == 0x1 || continue
        any(((e, s),) -> cls[e] == (s == 1 ? 0 : 2), faces) || continue
        idx = ntuple(d -> c[d] == 0 || cls[d] == 0 ? G[d] + 1 :
                          cls[d] == 2 ? G[d] + N + 1 : G[d] + 1 + N ÷ 2, D)
        # The lowest copy, by patch and then position, whichever member of
        # a group holds it (M25): its patch and point say whether it is
        # this one, without the layout of the member holding it.
        y = doubled_point(forest, k, idx, G, c)
        q, z = argmin(x -> (x[1], map(-, x[2])),
                      glue_copies(conn, p, y, level(k), N,
                                  copy_filter(forest, layouts, memberof, m)))[1:2]
        q == p && z == y || (bits &= ~(UInt32(1) << piece_index(cls)))
    end
    return bits
end
