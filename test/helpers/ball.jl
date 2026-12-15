# The seven-patch and the thirteen-patch ball of TreeMultiPatch's
# `balls.jl` (M20), ungraded, with their glue, maps and inverses, written
# out again here because TreeMultiPatch depends on TreeAMR and the test
# environment cannot depend on it. A cube `[-Lc, Lc]³` of `n³` roots
# (patch 1); six shells over its faces `(k, s)` in the order of
# `ball_shells` (patches 2–7), of `m` roots along their radial dimension
# `k`, which increases outward, and `n` along the other two, which run
# along `x_j`; for the thirteen-patch ball six outer shells over the same
# faces (patches 8–13), of `m′` radial roots, whose radial coordinate is
# the radius. The outer sphere is every outermost shell's high face along
# `k`, an outer face; every other face is glued. In two dimensions the same
# construction is the five-patch disk (M25): a square and four shells over
# its sides.

ball_shell_index(k, s) = 1 + 2(k - 1) + (s == 1 ? 2 : 1)
ball_side(s) = s == 1 ? 2 : 1

struct TestBall
    Lc::Float64
    Rm::Float64          # the sphere the inner shells reach, R1 without outer shells
    R1::Float64
    n::Int
    m::Int
    m′::Int              # 0: the seven-patch ball
    D::Int               # 3 for a ball, 2 for a disk
end
seven_ball(n, m) = TestBall(1.0, 2.5, 2.5, n, m, 0, 3)
thirteen_ball(n, m, m′) = TestBall(1.0, 2.5, 4.0, n, m, m′, 3)
five_disk(n, m) = TestBall(1.0, 2.5, 2.5, n, m, 0, 2)

# The cube's faces `(k, s)`, in the order of the shells over them.
ball_shells(b::TestBall) = Tuple((k, s) for k in 1:(b.D) for s in (-1, 1))
ball_patches(b::TestBall) = b.m′ == 0 ? 1 + 2b.D : 1 + 4b.D

# The `i`-th of `ball_shells`, formed rather than looked up: `chart_map`
# reaches it inside a kernel, where nothing may allocate (M18).
ball_shell_face(i) = ((i + 1) ÷ 2, isodd(i) ? -1 : 1)

# The cube face `(k, s)` patch `p` lies over, `k = 0` for the cube, and
# whether it is an outer shell.
function ball_shell(b::TestBall, p)
    p == 1 && return 0, 1, false
    p <= 1 + 2b.D && return ball_shell_face(p - 1)..., false
    return ball_shell_face(p - 1 - 2b.D)..., true
end

ball_roots(b::TestBall, p) = ntuple(j -> ball_root(b, p, j), b.D)

# Patch `p`'s roots along dimension `j`, which a function run in a kernel
# takes one at a time, since `ball_roots`' tuple has a run-time length
# there (M18).
function ball_root(b::TestBall, p, j)
    k, _, outer = ball_shell(b, p)
    return j == k ? (outer ? b.m′ : b.m) : b.n
end

# The glue, both directions of each gluing: the cube's face onto the
# inner shell's inner face, high to low by the identity or low to low by
# reversing `k`; an inner shell's outer face onto the outer shell's inner
# face; and the quarter turns between the shells of a layer, the radial
# `k` onto the radial `l`, the normal `l` onto `k`, reversed where both
# faces are high or both low.
ball_glue(b::TestBall) = ball_glue(b, Val(b.D))
function ball_glue(b::TestBall, ::Val{D}) where {D}
    glue = NamedTuple{(:from, :to, :map),Tuple{NTuple{3,Int},NTuple{3,Int},NTuple{D,Int}}}[]
    layers = b.m′ == 0 ? (ball_shell_index,) :
             (ball_shell_index, (k, s) -> 2D + ball_shell_index(k, s))
    for (k, s) in ball_shells(b)
        p = ball_shell_index(k, s)
        σ = ntuple(e -> e == k ? s * k : e, D)
        push!(glue, (from=(1, k, ball_side(s)), to=(p, k, 1), map=σ))
        push!(glue, (from=(p, k, 1), to=(1, k, ball_side(s)), map=σ))
        if b.m′ > 0
            push!(glue, (from=(p, k, 2), to=(p + 2D, k, 1), map=ntuple(identity, D)))
            push!(glue, (from=(p + 2D, k, 1), to=(p, k, 2), map=ntuple(identity, D)))
        end
        for index in layers, (l, t) in ball_shells(b)
            l == k && continue
            σ = ntuple(e -> e == k ? l : e == l ? (s == t ? -k : k) : e, D)
            push!(glue, (from=(index(k, s), l, ball_side(t)),
                         to=(index(l, t), k, ball_side(s)), map=σ))
        end
    end
    return glue
end

# The vertex-centered set the ball tests fill, its operators, and the
# hook for the outer sphere's ghosts and face plane, which the stencils of
# the outermost shells read, from the same data as the owned points.
const BALL_OPS = Operators(prolongation=4, restriction=4, glue=6)
ball_set(forest; nvars=1) =
    FieldSet(forest, nvars; G=3, centering=vertexcentered(3), glue=:interpolate)
ball_hook(f) = CellBoundary(WithPatch((x, p, v, δ) -> v * f(x, p)))

ball_forest(b::TestBall; N=8, kw...) =
    Forest([(roots=ball_roots(b, p),) for p in 1:ball_patches(b)]; N=N,
           glue=ball_glue(b), kw...)

# Shell `(k, s)`'s face point `f = Lc c` over chart position `ξ`, continued past
# the face's edges.
ball_face_point(b::TestBall, ξ, k, s) =
    ntuple(j -> j == k ? s * b.Lc : b.Lc * (2ξ[j] / b.n - 1), length(ξ))

function TreeAMR.chart_map(b::TestBall, ξ, p)
    D = length(ξ)
    V = Val(D)                  # a constant length: this runs in a kernel (M18)
    p == 1 && return ntuple(j -> (2b.Lc / b.n) * ξ[j] - b.Lc, V)
    k, s, outer = ball_shell(b, p)
    f = ball_face_point(b, ξ, k, s)
    nf = sqrt(sum(abs2, f))
    if outer
        r = b.Rm + (b.R1 - b.Rm) * ξ[k] / b.m′
        return ntuple(i -> r * f[i] / nf, V)
    end
    ρ = ξ[k] / b.m
    return ntuple(i -> (1 - ρ) * f[i] + ρ * b.Rm * f[i] / nf, V)
end

# The maps' Jacobians, `J[i][a] = ∂xⁱ/∂ξᵃ`, for an interpolation's
# physical first derivatives: the face point moves along the tangential
# `ξ_j` by `2Lc/n`, and its direction `f/|f|` by that times
# `(e_j − f f_j/|f|²)/|f|`.
function TreeAMR.chart_jacobian(b::TestBall, ξ, p)
    D = length(ξ)
    V = Val(D)                  # a constant length: this runs in a kernel (M18)
    s0 = 2b.Lc / b.n
    p == 1 && return ntuple(i -> ntuple(a -> i == a ? s0 : 0.0, V), V)
    k, s, outer = ball_shell(b, p)
    f = ball_face_point(b, ξ, k, s)
    nf = sqrt(sum(abs2, f))
    unit(i, a) = ((i == a ? 1.0 : 0.0) - f[i] * f[a] / nf^2) / nf
    if outer
        r = b.Rm + (b.R1 - b.Rm) * ξ[k] / b.m′
        return ntuple(i -> ntuple(a -> a == k ? (b.R1 - b.Rm) / b.m′ * f[i] / nf :
                                          s0 * r * unit(i, a), V), V)
    end
    ρ = ξ[k] / b.m
    return ntuple(i -> ntuple(a -> a == k ? (b.Rm / nf - 1) * f[i] / b.m :
                                      s0 * ((1 - ρ) * (i == a) + ρ * b.Rm * unit(i, a)),
                              D), V)
end

# The cube if `x` is in it; else the shell over the face `x` is parallel
# to, `k` the first dimension of largest `|x_k|`, with the tangential
# coordinates from `c = x/|x_k|` and the radial one from `|x_k|` (inner)
# or `|x|` (outer); nothing past the outer sphere.
# The index of the first largest entry of a tuple: `findfirst`'s, without
# its `nothing`, which device code cannot index with, and in a function of
# its own, since a loop variable a closure captures is boxed (M18).
function first_largest(t)
    k = 1
    for j in 2:length(t)
        t[j] > t[k] && (k = j)
    end
    return k
end

function TreeAMR.chart_locate(b::TestBall, x)
    n, Lc = b.n, b.Lc
    D = length(x)
    V = Val(D)                  # a constant length: this runs in a kernel (M18)
    ax = abs.(x)
    k = first_largest(ax)
    ax[k] <= Lc && return ntuple(j -> clamp((x[j] + Lc) * n / (2Lc), 0.0, n * 1.0), V), 1
    s = x[k] < 0 ? -1 : 1
    c = ntuple(j -> x[j] / ax[k], V)
    nc = sqrt(sum(abs2, c))
    r2 = sum(abs2, x)
    ξ = ntuple(j -> clamp(n * (c[j] + 1) / 2, 0.0, n * 1.0), V)
    radial(ξk) = ntuple(j -> j == k ? ξk : ξ[j], V)
    if b.m′ == 0 || r2 <= b.Rm^2
        r2 <= (b.Rm * (1 + 8eps()))^2 || return nothing
        # |x_k| = Lc (1 + ρ (Rm/(Lc |c|) - 1))
        ρ = clamp((ax[k] / Lc - 1) / (b.Rm / (Lc * nc) - 1), 0.0, 1.0)
        return radial(b.m * ρ), ball_shell_index(k, s)
    end
    r2 <= (b.R1 * (1 + 8eps()))^2 || return nothing
    ξk = clamp(b.m′ * (sqrt(r2) - b.Rm) / (b.R1 - b.Rm), 0.0, b.m′ * 1.0)
    return radial(ξk), 2D + ball_shell_index(k, s)
end

# The thirteen-patch ball's shared coordinates: the radius between two
# outer shells, both angles between an inner and an outer shell over one
# face. The seven-patch ball shares none, and declares nothing.
struct AlignedBall
    ball::TestBall
end
TreeAMR.chart_map(a::AlignedBall, ξ, p) = TreeAMR.chart_map(a.ball, ξ, p)
TreeAMR.chart_locate(a::AlignedBall, x) = TreeAMR.chart_locate(a.ball, x)
TreeAMR.chart_jacobian(a::AlignedBall, ξ, p) = TreeAMR.chart_jacobian(a.ball, ξ, p)
function TreeAMR.chart_aligned(a::AlignedBall, p, q)
    p == q && return (true, true, true)
    kp, sp, op = ball_shell(a.ball, p)
    kq, sq, oq = ball_shell(a.ball, q)
    op && oq && return ntuple(e -> e == kq, 3)
    kp != 0 && (kp, sp) == (kq, sq) && op != oq && return ntuple(e -> e != kq, 3)
    return (false, false, false)
end

# An atlas declaring the radius shared between inner shells too, which
# their blended maps do not share.
struct OverAlignedBall
    ball::TestBall
end
TreeAMR.chart_map(a::OverAlignedBall, ξ, p) = TreeAMR.chart_map(a.ball, ξ, p)
TreeAMR.chart_locate(a::OverAlignedBall, x) = TreeAMR.chart_locate(a.ball, x)
function TreeAMR.chart_aligned(a::OverAlignedBall, p, q)
    kp, _, op = ball_shell(a.ball, p)
    kq, _, oq = ball_shell(a.ball, q)
    !op && !oq && kp != 0 && kq != 0 && kp != kq && return ntuple(e -> e == kq, 3)
    return TreeAMR.chart_aligned(AlignedBall(a.ball), p, q)
end

# --- Reduced disks and balls (M25) ---------------------------------------------

# A disk's or ball's part on one side of a symmetry: `:half`, `x_D ≥ 0`, a
# mirror through the plane `x_D = 0`; `:quarter`, `x_1, x_2 ≥ 0`, the
# quarter turn about the axis `x_1 = x_2 = 0`. Each patch is a sub-box of a
# full patch: a shell over the face `(j, -1)` of a constrained `x_j` is
# left out, the one over `(j, 1)` kept whole along its radial axis, and
# every other patch keeps the upper half of its chart axis `j`, which runs
# along `x_j` (`n` even). `full[p]` is the full patch of reduced patch `p`
# and `lo[p]` its offset in roots, numbered in the full patches' order. Its
# chart is the full patch's, offset (`chart_map` below), so that a point
# of the reduced layout is one of the full layout.
struct ReducedBall
    ball::TestBall
    kind::Symbol
    full::Vector{Int}
    lo::Vector{Vector{Int}}
    roots::Vector{Vector{Int}}
end

function reduced_ball(ball::TestBall, kind::Symbol)
    D = ball.D
    iseven(ball.n) || error("a reduced ball halves the cube's roots: n must be even")
    cut = kind === :half ? (D,) : (1, 2)
    full, lo, roots = Int[], Vector{Int}[], Vector{Int}[]
    for P in 1:ball_patches(ball)
        k, s, _ = ball_shell(ball, P)
        any(j -> k == j && s == -1, cut) && continue
        r = collect(ball_roots(ball, P))
        l = zeros(Int, D)
        for j in cut
            k == j && continue
            l[j] = r[j] ÷ 2
            r[j] -= l[j]
        end
        push!(full, P)
        push!(lo, l)
        push!(roots, r)
    end
    return ReducedBall(ball, kind, full, lo, roots)
end

# The forest of a reduced layout: the full glue between kept patches where
# both faces are kept, and at a cut a mirror (`:half`, label `D`) or the
# quarter turn (`:quarter`): a cut at `x_1 = 0` glued to the cut at
# `x_2 = 0` of the patch the turn carries it onto — the patch itself, or
# the shell over `(2, 1)` onto the one over `(1, 1)` — by the seam's maps
# (`seam_glue`), every patch's chart axes 1 and 2 running along `x_1` and
# `x_2`.
function reduced_forest(r::ReducedBall; N=4)
    ball, D = r.ball, r.ball.D
    index = Dict(P => p for (p, P) in enumerate(r.full))
    touches(p, d, side) = side == 1 ? r.lo[p][d] == 0 :
                          r.lo[p][d] + r.roots[p][d] == ball_roots(ball, r.full[p])[d]
    glue = NamedTuple{(:from, :to, :map, :turn),
                      Tuple{NTuple{3,Int},NTuple{3,Int},NTuple{D,Int},Int}}[]
    for e in ball_glue(ball)
        P, d, side = e.from
        Q, f, side2 = e.to
        (haskey(index, P) && haskey(index, Q)) || continue
        p, q = index[P], index[Q]
        touches(p, d, side) || continue
        push!(glue, (from=(p, d, side), to=(q, f, side2), map=e.map, turn=0))
    end
    patches = map(eachindex(r.full)) do p
        roots = Tuple(r.roots[p])
        r.kind === :half || return (roots=roots,)
        mirror = ntuple(d -> d == D && r.lo[p][d] > 0 ? (D, 0) : (0, 0), D)
        return (roots=roots, mirror=mirror)
    end
    r.kind === :half && return Forest(patches; N=N, glue=glue)
    σ = ntuple(e -> e == 1 ? -2 : e == 2 ? 1 : e, D)
    τ = ntuple(e -> e == 1 ? 2 : e == 2 ? -1 : e, D)
    for p in eachindex(r.full)
        r.lo[p][1] > 0 || continue
        k, s, _ = ball_shell(ball, r.full[p])
        q = (k, s) == (2, 1) ? index[ball_shell_index(1, 1)] : p
        push!(glue, (from=(p, 1, 1), to=(q, 2, 1), map=σ, turn=1))
        push!(glue, (from=(q, 2, 1), to=(p, 1, 1), map=τ, turn=3))
    end
    return Forest(patches; N=N, glue=glue, rotating=(1, 2))
end

TreeAMR.chart_map(r::ReducedBall, ξ, p) =
    TreeAMR.chart_map(r.ball, ξ .+ Tuple(r.lo[p]), r.full[p])
TreeAMR.chart_jacobian(r::ReducedBall, ξ, p) =
    TreeAMR.chart_jacobian(r.ball, ξ .+ Tuple(r.lo[p]), r.full[p])
