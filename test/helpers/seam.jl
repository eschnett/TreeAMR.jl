# What the tests of closed blocks across a rotating seam share
# (`seam_tests.jl`, `seam_stencil_tests.jl`): the forests, the field sets
# with the turn's variable map, and the exact positions that say which
# stored copies are one point.
#
# The forests are quadrants of `4 × 4` roots on `(0, 4)²` and half planes
# of `4 × 8` roots on `(0, 4) × (0, 8)`, in 3D with two roots along `z`,
# refined twice about the axis by a rule that is a staircase in the plane,
# so that the refined regions have concave corners, and in 3D refined
# further on the lower half of `z` only, so that the axis line crosses two
# levels.

using TreeAMR: ghost_plane_parts, oriented_neighbors, find_leaf, run_axis!

const SEAM_OPS = Operators(prolongation=4, restriction=4)

# The seam's forest: `half` for a half turn about `x₂ = 4`, else a quarter
# turn about the origin; `other` the kind of the low face of `z` in 3D.
function seam_forest(D; half::Bool=false, other=:outer, N=8)
    roots = ntuple(d -> d == 2 && half ? 8 : d <= 2 ? 4 : 2, D)
    extents = ntuple(d -> (0.0, Float64(roots[d])), D)
    seam = half ? (; halfturn=(1, 2)) : (; rotating=(1, 2))
    forest = Forest(roots; N=N, extents=extents,
                    periodic=ntuple(d -> d == 3 && other === :periodic, D),
                    reflecting=ntuple(d -> (d == 3 && other === :reflect_lo, false), D),
                    seam...)
    refine_where!(forest, (x, l) -> l == 0 && seam_rule1(x, half), 1)
    refine_where!(forest, (x, l) -> l == 1 && seam_rule2(x, half), 1)
    return forest
end

# The refinement about the axis, by a block's centre in the reduced domain:
# with `p` the distance from the seam's face along `x` and `q` from the
# axis along `y`, a level-0 root within `p + q < 2` refines, a staircase;
# a level-1 block within `p + q < 1` on the lower half of `z`, and in 3D
# on the upper half a ring `½ < max(p, q) < 1` below `z = 1.5`, so that
# the axis line crosses two levels and a block on the seam sees a block of
# its level across the seam diagonally where the one straight across is
# coarser (a turned face-plane row, `ghost_plane_parts`).
seam_pq(x, half) = (x[1], abs(x[2] - (half ? 4 : 0)))
seam_rule1(x, half) = sum(seam_pq(x, half)) < 2
function seam_rule2(x, half)
    p, q = seam_pq(x, half)
    length(x) == 2 && return p + q < 1
    return (p + q < 1 && x[3] < 1) || (0.5 < max(p, q) < 1 && 1 < x[3] < 1.5)
end

# The variables: a scalar and a vector in the plane (and `z` in 3D), with
# the quarter turn's map, or the half turn's, which negates the in-plane
# components.
seam_map(D, half) = half ? [1; -2; -3; (D == 3 ? [4] : Int[])] :
                    [1; -3; 2; (D == 3 ? [4] : Int[])]
forestdim(::Forest{D}) where {D} = D
seam_set(forest, C, half; parity=nothing) =
    half ? FieldSet(forest, forestdim(forest) + 1; G=ghosts_for(C, 4), centering=C,
                    halfturn=seam_map(forestdim(forest), true), parity=parity) :
           FieldSet(forest, forestdim(forest) + 1; G=ghosts_for(C, 4), centering=C,
                    rotation=seam_map(forestdim(forest), false), parity=parity)

# The centerings symmetric in the plane with a vertex-like dimension.
seam_centerings(D) = D == 2 ? [vertexcentered(2)] :
                     [vertexcentered(3), facecentered(3, 3), edgecentered(3, 3)]

# The real point of a virtual point `x` (exact) and its orientation: the
# naive point beyond the seam mapped back as the seam's tables do, and
# wrapped along a periodic `z`.
function real_point(forest, x, half)
    a, b = x[1], x[2]
    r, a2, b2 = half ? (a < 0 ? (2, -a, 8 - b) : (0, a, b)) :
                a < 0 && b < 0 ? (2, -a, -b) : a < 0 ? (1, b, -a) :
                b < 0 ? (3, -b, a) : (0, a, b)
    y = Base.setindex(Base.setindex(x, a2, 1), b2, 2)
    if length(x) == 3 && forest.periodic[3]
        y = Base.setindex(y, mod(y[3], 2), 3)
    end
    return y, r
end

seam_inside(forest, y) = all(d -> 0 <= y[d] <= forest.extents[d][2], eachindex(y))

# The exact position of stored index `idx` of local block `b`.
function seam_position(fs, b, idx)
    forest = fs.forest
    ext = block_extent(forest, blockkey(fs, b))
    c = staggers(fs)
    return ntuple(length(idx)) do d
        lo, hi = Rational{Int}.(ext[d])
        h = (hi - lo) / forest.N
        lo + (idx[d] - fs.G[d] - 1 + (1 - c[d]) // 2) * h
    end
end

# Every stored copy of a point, own or ghost, at a level where some block
# of that level owns the point (by its real position), against that own
# copy through the turn: `f_r(v) u_{σ_r(v)} + 0`. Returns `(compared,
# differing, worst)`: the copies that are not that value bit for bit, and
# the largest difference.
function seam_copies(fs, half)
    forest = fs.forest
    D = length(fs.G)
    c = staggers(fs)
    owners = Dict{Any,Dict{Int,Tuple{Int,Any}}}()
    for b in 1:nblocks(fs), I in CartesianIndices(ntuple(d -> forest.N + c[d], D))
        idx = Tuple(I) .+ fs.G
        x = seam_position(fs, b, idx)
        get!(get!(owners, x, Dict{Int,Tuple{Int,Any}}()), level(blockkey(fs, b)), (b, idx))
    end
    compared = differing = 0
    worst = 0.0
    for b in 1:nblocks(fs), I in CartesianIndices(size(fs.work)[1:D])
        idx = Tuple(I)
        y, r = real_point(forest, seam_position(fs, b, idx), half)
        seam_inside(forest, y) || continue
        o = get(get(owners, y, Dict{Int,Tuple{Int,Any}}()), level(blockkey(fs, b)), nothing)
        o === nothing && continue
        ob, oidx = o
        compared += 1
        same = true
        for v in 1:fs.nvars
            c = turncolumn(fs.forest, 0, r)
            σ = r == 0 ? v : Int(fs.tables.vars[v, c])
            f = fs.tables.factors[v, c]
            want = r == 0 ? fs.work[oidx..., v, ob] : f * fs.work[oidx..., σ, ob] + 0.0
            got = fs.work[idx..., v, b]
            reinterpret(UInt64, got) == reinterpret(UInt64, want) && continue
            same = false
            worst = max(worst, abs(got - want))
        end
        same || (differing += 1)
    end
    return compared, differing, worst
end

# How many ghosts split a face-plane row off a prolongation onto a copy
# across the seam (`ghost_plane_parts`'s turned diagonal).
function turned_splits(forest::Forest{D}, c) where {D}
    n = 0
    for k in forest.leaves, δ in TreeAMR.alldirections(Val(D))
        _, nbrs = oriented_neighbors(forest, k, δ)
        isempty(nbrs) && continue
        level(first(nbrs)) < level(k) || continue
        parts = ghost_plane_parts(forest, k, δ, δ, c, find_leaf(forest, first(nbrs)))
        parts === nothing && continue
        n += count(p -> p[1] === :copy && p[5].turns != 0, parts)
    end
    return n
end

# A brick's seam written as glue entries of the one patch it is: the quarter
# turn's low face of axis 1 glued to the low face of axis 2 and back, turned
# by 1 and 3; the half turn's low face of axis 1 glued to itself, reversed
# along axis 2, turned by 2.
function seam_glue(D, kind)
    if kind === :quarter
        σ = ntuple(e -> e == 1 ? -2 : e == 2 ? 1 : e, D)
        τ = ntuple(e -> e == 1 ? 2 : e == 2 ? -1 : e, D)
        return [(from=(1, 1, 1), to=(1, 2, 1), map=σ, turn=1),
                (from=(1, 2, 1), to=(1, 1, 1), map=τ, turn=3)]
    end
    return [(from=(1, 1, 1), to=(1, 1, 1), map=ntuple(e -> e <= 2 ? -e : e, D), turn=2)]
end

# The brick with its seam, in 3D with a mirror at the low face of axis 3
# beneath the turn, as an octant's, and the one patch with the same leaves.
function seam_forests(D, kind; refine=false, N=4)
    roots = ntuple(_ -> 2, D)
    zlow = ntuple(d -> d == 3 ? (true, false) : (false, false), D)
    turn = kind === :quarter ? (rotating=(1, 2),) : (halfturn=(1, 2),)
    brick = Forest(roots; N=N, reflecting=zlow, turn...)
    if refine
        refine!(brick, brick.leaves[1])
        balance!(brick)
        refine!(brick, brick.leaves[end])
        balance!(brick)
    end
    patched = Forest([(roots=roots, mirror=ntuple(d -> d == 3 ? (3, 0) : (0, 0), D))];
                     N=N, glue=seam_glue(D, kind), leaves=brick.leaves, turn...)
    return brick, patched
end
