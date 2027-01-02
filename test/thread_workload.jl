# The workload behind the M5 thread-count independence test.
#
# Run as a standalone script — `julia -t N --project=test
# test/thread_workload.jl` — it prints a digest of everything a full
# TreeAMR cycle produces: the state vector bit for bit, the leaf array,
# the schedule's shape, and the diagnostic reductions. Two runs at
# different thread counts must print the same lines, character for
# character. For everything but the `l2` and `mass` lines that is what
# `CODE.md` promises — every parallel loop in the package writes to its
# own slot. Those two are floating-point sums, promised to roundoff only
# since M8; they are exact today because the CPU fold combines its
# per-block partials in block order, and they are the lines to relax if
# that ever changes. See `thread_tests.jl`.
#
# It is a script rather than a testset because the thread count is a
# command-line argument to Julia and cannot be changed from inside a
# running session. Deliberately self-contained — no ODE package, just a
# hand-written RK4 for the wave cycles and an SSPRK3 for the conservative
# one — so that a subprocess starts in a couple of seconds.

using TreeAMR
using KernelAbstractions: @kernel, @index, @Const
using Printf: @sprintf
using SHA: sha256

@kernel function workload_rhs_kernel!(du, @Const(work), @Const(spacings),
                                      ::Val{D}, ::Val{G}) where {D,G}
    I = @index(Global, NTuple)
    b = I[D + 1]
    c = ntuple(d -> I[d] + G[d], Val(D))
    u0 = work[c..., 1, b]
    laplacian = zero(eltype(du))
    for d in 1:D
        up = Base.setindex(c, c[d] + 1, d)
        um = Base.setindex(c, c[d] - 1, d)
        laplacian += work[up..., 1, b] - 2 * u0 + work[um..., 1, b]
    end
    h = spacings[b]
    du[ntuple(d -> I[d], Val(D))..., 1, b] = work[c..., 2, b]
    du[ntuple(d -> I[d], Val(D))..., 2, b] = laplacian / (h * h)
end

function rhs!(du, u, fs, schedule, spacings, ::Val{D}, ::Val{G}, boundary) where {D,G}
    scatter!(fs, u)
    fill_ghosts!(fs, schedule; boundary=boundary)
    map_blocks!(workload_rhs_kernel!, fs, statearray(du, fs), fs.work, spacings,
                Val(D), Val(G))
    # Every right-hand side ends here, so the state stays unified ("Copies
    # in a state" in CODE.md).
    unify!(du, fs, schedule)
    return du
end

# Plain fixed-step RK4, so the workload needs no ODE package.
function rk4!(u, fs, schedule, dt, nsteps, ::Val{D}, ::Val{G}, boundary) where {D,G}
    spacings = block_spacings(fs.forest)
    k1, k2, k3, k4, tmp = (similar(u) for _ in 1:5)
    for _ in 1:nsteps
        rhs!(k1, u, fs, schedule, spacings, Val(D), Val(G), boundary)
        @. tmp = u + (dt / 2) * k1
        rhs!(k2, tmp, fs, schedule, spacings, Val(D), Val(G), boundary)
        @. tmp = u + (dt / 2) * k2
        rhs!(k3, tmp, fs, schedule, spacings, Val(D), Val(G), boundary)
        @. tmp = u + dt * k3
        rhs!(k4, tmp, fs, schedule, spacings, Val(D), Val(G), boundary)
        @. u += (dt / 6) * (k1 + 2 * k2 + 2 * k3 + k4)
    end
    return u
end

"""A Gaussian pulse travelling in +x, as an `(x, v) -> value` callback."""
function workload_pulse(D, L, x0, σ, t)
    return function (x, var)
        d = mod(x[1] - x0 - t + L / 2, L) - L / 2
        g = exp(-d^2 / (2σ^2))
        return var == 1 ? g : (d / σ^2) * g
    end
end

digest(bytes::AbstractVector{UInt8}) = bytes2hex(sha256(bytes))[1:32]
digest(u::Vector{Float64}) = digest(reinterpret(UInt8, u))
digest(s::AbstractString) = digest(codeunits(s))

# A fold over points (M15): per-level bins of the count, the sum of
# squares and the peak of the first variable, beside its minimum, in one
# sweep. Each block is one sequential fold on its owner's thread and the
# blocks combine in block order, so every number here — the sums
# included — must be bit-identical at any thread count.
function workload_fold(fs, u)
    bin = (n = Sum(0), sq = Sum(0.0), peak = Max(0.0))
    init = (bins = ntuple(_ -> bin, 4), low = Min(Inf))
    r = mesh_fold(TreeAMR.combine, init, fs, u; vars=1, primaries=true) do acc, p
        q = p.u[1]
        return (bins = addto(acc.bins, min(p.level + 1, 4),
                             (n = Sum(1), sq = Sum(q * q), peak = Max(abs(q)))),
                low = TreeAMR.combine(acc.low, Min(q)))
    end
    words = String[]
    for b in r.bins
        push!(words, string(b.n.value), @sprintf("%.17g", b.sq.value),
              @sprintf("%.17g", b.peak.value))
    end
    push!(words, @sprintf("%.17g", r.low.value))
    return join(words, " ")
end

"""
One full cycle — initial-data adaptation, evolution, a regrid with data
transfer, more evolution — reduced to a handful of printed lines.
"""
function workload(::Val{D}; roots, N, G, ops, periodic, σ, steps, buffer,
                  centering=cellcentered(D), reflecting=nothing, x0=0.35,
                  rotating=nothing, halfturn=nothing) where {D}
    L = 1.0
    walls = reflecting === nothing ? ntuple(_ -> (false, false), D) : reflecting
    forest = Forest(ntuple(_ -> roots, D); N=N,
                    periodic=ntuple(_ -> periodic, D), reflecting=walls,
                    rotating=rotating, halfturn=halfturn,
                    extents=ntuple(_ -> (0.0, L), D))
    # A wall normal to x₁ that the pulse runs into: odd along x₁, even
    # along the rest, for both variables.
    parity = reflecting === nothing ? nothing :
             [ntuple(d -> d == 1 ? OddParity : EvenParity, D) for _ in 1:2]
    # A rotating seam (M12) turns a scalar into itself, and the pulse is
    # a ring about the axis, so that the refinement follows the seam
    # faces and reaches the axis.
    # So does a half turn (M14), whose axis is at the middle of the low x₁
    # face.
    rotation = rotating === nothing ? nothing : (1, 2)
    fs = FieldSet(forest, 2; G=G, centering=centering, parity=parity,
                  rotation=rotation, halfturn=halfturn === nothing ? nothing : (1, 2))
    initial = rotating !== nothing ? workload_ring(x0, σ) :
              halfturn !== nothing ? workload_ring(x0, σ; centre=(0.0, L / 2)) :
              workload_pulse(D, L, x0, σ, 0.0)
    outer = !periodic && !all(w -> w[1] && w[2], walls)
    boundary = outer ? boundary_by_coordinates(initial) : nothing

    # Flags that report a box, so the buffer dilation runs too: in cell
    # indices, along a vertex-like dimension the cells touching the firing
    # nodes, as `firing_boxes` reports them (M22).
    c = staggers(fs)
    function flag(b, k)
        fired = findall(x -> abs(x) > 0.05, interiorview(fs, b, 1))
        isempty(fired) && return level(k) > 0 ? Coarsen : Keep
        box = ntuple(D) do d
            lo, hi = minimum(i -> i[d], fired), maximum(i -> i[d], fired)
            c[d] == 1 ? (max(1, lo - 1):min(N, hi)) : (lo:hi)
        end
        return level(k) >= 1 ? (Keep, box) : (Refine, box)
    end

    fill_by_coordinates!(initial, fs)
    schedule, passes, converged =
        adapt_to_initial_data!(fs, ops; initial=initial, flag=flag, buffer=buffer,
                               maxpasses=6, boundary=boundary)

    u = statevector(fs)
    gather!(u, fs)
    dt = 0.25 * minimum_spacing(forest)
    rk4!(u, fs, schedule, dt, steps, Val(D), Val(fs.G), boundary)

    # A regrid that actually moves data, then more evolution on the new mesh.
    scatter!(fs, u)
    fill_ghosts!(fs, schedule; boundary=boundary)
    changed = regrid!(forest, fs => schedule; flags=flag_blocks(flag, forest),
                      buffer=buffer, boundary=boundary)
    changed && (schedule = GhostSchedule(fs, ops))
    # The regrid recipe: rebuild, fill, gather — a unified state.
    fill_ghosts!(fs, schedule; boundary=boundary)
    u = statevector(fs)
    gather!(u, fs)
    rk4!(u, fs, schedule, dt, steps, Val(D), Val(fs.G), boundary)
    unified = isunified(u, fs, schedule)

    tag = "D$(D)$(periodic ? "p" : "o")$(all(==(:cell), centering) ? "c" : "v")" *
          (reflecting === nothing ? "" : "r") * (rotating === nothing ? "" : "q") *
          (halfturn === nothing ? "" : "h")
    println(tag, " passes ", passes, " ", converged, " changed ", changed)
    println(tag, " leaves ", nleaves(forest), " ", digest(string(forest.leaves)))
    println(tag, " schedule ", length(schedule.phase1), " ", schedule.levels, " ",
            length(schedule.boundaries))
    rotating === nothing && halfturn === nothing ||
        println(tag, " rotated ", sum(g -> g.orientation == 0 ? 0 : TreeAMR.ntransfers(g),
                                      Iterators.flatten((schedule.phase1,
                                                         schedule.phase2...))))
    println(tag, " state ", digest(u))
    println(tag, " unified ", unified)
    println(tag, " l2 ", @sprintf("%.17g", volume_weighted_norm(fs, u)))
    println(tag, " linf ", @sprintf("%.17g", volume_weighted_norm(fs, u; p=Inf)))
    println(tag, " mass ", @sprintf("%.17g", total_mass(fs, 1)))
    println(tag, " fold ", workload_fold(fs, u))

    # Point interpolation over the final mesh, value and gradient, with an
    # excluded ball: a fixed low-discrepancy set of points, reaching
    # across the wall where there is one so the fold runs too.
    scatter!(fs, u)
    fill_ghosts!(fs, schedule; boundary=boundary)
    # Beyond a rotating seam the points spread over the whole plane, so
    # that three quarters of them are turned back.
    below(d) = rotating !== nothing && d in rotating ? L :
               halfturn !== nothing && d == halfturn[1] ? L :
               d == 1 && walls[1][1] ? 0.2 : 0.0
    xs = [ntuple(d -> mod(0.6180339887498949 * j * (d + 1) + 0.1d, 1.0) *
                      (L + below(d)) - below(d), D)
          for j in 1:257]
    derivs = (ntuple(_ -> 0, D), ntuple(a -> ntuple(d -> Int(d == a), D), D)...)
    r = interpolate(fs, xs, Lagrange(4); derivs=derivs,
                    exclude=Ellipsoid(ntuple(_ -> 0.5, D), ntuple(_ -> 0.2, D)))
    println(tag, " interp ", digest(vec(r.values)), " ", count(r.excluded))
    # Located once, then evaluated (M19): two launches, each point's slots
    # its own, so the same digest at any thread count.
    pts = locate(eltype(fs.work), forest, xs)
    s = interpolate(fs, pts, Lagrange(4); derivs=derivs,
                    exclude=Ellipsoid(ntuple(_ -> 0.5, D), ntuple(_ -> 0.2, D)))
    println(tag, " interp-split ", digest(vec(s.values)), " ", count(s.excluded),
            " ", isequal(s.values, r.values))
    rotating === nothing || rotating_pair(forest, tag, rotating, ops)
    return nothing
end

"""A ring about the axis travelling outwards, as an `(x, v) -> value` callback."""
function workload_ring(ρ0, σ; centre=(0.0, 0.0))
    return function (x, var)
        d = hypot(x[1] - centre[1], x[2] - centre[2]) - ρ0
        g = exp(-d^2 / (2σ^2))
        return var == 1 ? g : (d / σ^2) * g
    end
end

# A face-centered `RotationPair` (M12) on the final mesh, filled once as a
# pair: odd turns read the partner's array, so this is the one fill whose
# transfers read two arrays, dealt out by the same `run_phase!`.
function rotating_pair(forest::Forest{D}, tag, (d1, d2), ops) where {D}
    swap(t) = Base.setindex(Base.setindex(t, t[d2], d1), t[d1], d2)
    Ca = facecentered(D, d1)
    Ga = ntuple(d -> Ca[d] === :vertex ? 1 : 2, D)
    a = FieldSet(forest, 1; G=Ga, centering=Ca, rotation=(-1,))
    b = FieldSet(forest, 1; G=swap(Ga), centering=swap(Ca), rotation=(1,))
    # B = (−x₂, x₁) + (x₁, x₂) |x|², covariant under the turn.
    fa = (x, v) -> -x[d2] + x[d1] * (x[d1]^2 + x[d2]^2)
    fb = (x, v) -> x[d1] + x[d2] * (x[d1]^2 + x[d2]^2)
    fill_by_coordinates!(fa, a)
    fill_by_coordinates!(fb, b)
    fill_ghosts!(RotationPair(a, b), (GhostSchedule(a, ops), GhostSchedule(b, ops));
                 boundary=(boundary_by_coordinates(fa), boundary_by_coordinates(fb)))
    println(tag, " pair ", digest(vec(a.work)), " ", digest(vec(b.work)))
    return nothing
end

const OPS4 = Operators(prolongation=4, restriction=4)
const OPS2 = Operators(prolongation=2, restriction=2)

# A case that needs what a later step of M22 ("Closed blocks") rebuilds
# is pending, and says so in one comment line, the same at every thread
# count, in place of its output.
pending_case(tag, step) = println("# pending until M22 step $step: $tag")

# The quick tier's cycles (TESTING.md), with the argument `quick`: the
# cell-centered and the vertex-centered cycle in 2D against outer faces,
# both cycles of the list below, and nothing after them.
if "quick" in ARGS
    workload(Val(2); roots=4, N=8, G=2, ops=OPS4, periodic=false, σ=0.05, steps=20,
             buffer=3)
    workload(Val(2); roots=4, N=8, G=1, ops=OPS4, periodic=false, σ=0.05, steps=12,
             buffer=3, centering=vertexcentered(2))
    exit(0)
end

workload(Val(1); roots=8, N=8, G=2, ops=OPS4, periodic=true, σ=0.04, steps=24, buffer=3)
workload(Val(2); roots=4, N=8, G=2, ops=OPS4, periodic=true, σ=0.05, steps=20, buffer=3)
workload(Val(2); roots=4, N=8, G=2, ops=OPS4, periodic=false, σ=0.05, steps=20, buffer=3)
workload(Val(3); roots=4, N=4, G=1, ops=OPS2, periodic=true, σ=0.03, steps=6, buffer=1)

# The same cycle on a staggered layout (M8a). It is not a rerun with a
# keyword changed: a vertex-like dimension adds the shared boundary
# plane to every exchange region, replaces the restriction stencils with
# injection, and narrows the prolongation window, so the parallel loops
# `run_phase!` deals out are differently shaped ones. `G = 1` is what
# order 4 needs along a stagger, which also keeps these cheap.
workload(Val(1); roots=8, N=8, G=1, ops=OPS4, periodic=true, σ=0.04, steps=24, buffer=3,
         centering=vertexcentered(1))
workload(Val(2); roots=4, N=8, G=1, ops=OPS4, periodic=false, σ=0.05, steps=12, buffer=3,
         centering=vertexcentered(2))

# Reflecting faces (M10): the mirrored transfers are ordinary groups in
# the same phases, so a slice dealt out of order would show here as it
# would anywhere. The pulse starts beside the low x₁ wall, so the
# refinement reaches it and mirrored restrictions and prolongations
# occur. The vertex-centered cycle is walled at both ends of every
# dimension, which brings in the derived upper wall row.
workload(Val(2); roots=4, N=8, G=2, ops=OPS4, periodic=false, σ=0.05, steps=12, buffer=3,
         reflecting=((true, false), (true, false)), x0=0.12)
workload(Val(2); roots=4, N=8, G=1, ops=OPS4, periodic=false, σ=0.05, steps=12, buffer=3,
         centering=vertexcentered(2), reflecting=((true, true), (true, true)), x0=0.12)

# A rotating seam (M12): the turned transfers are ordinary groups in the
# same phases too, but read through the axis map and the variable map,
# and a pair's odd turns read the partner's array. A ring about the axis
# puts the refinement on both seam faces and at the axis, and the
# interpolation points spread over the whole plane.
workload(Val(2); roots=4, N=8, G=2, ops=OPS4, periodic=false, σ=0.05, steps=12, buffer=3,
         rotating=(1, 2), x0=0.3)
workload(Val(2); roots=4, N=8, G=1, ops=OPS4, periodic=false, σ=0.05, steps=12, buffer=3,
         centering=vertexcentered(2), rotating=(1, 2), x0=0.3)

# A half-turn seam (M14): orientation 2 about the middle of the low x₁
# face, with the vertex-centered seam slab partitioned one plane up.
workload(Val(2); roots=4, N=8, G=1, ops=OPS4, periodic=false, σ=0.05, steps=12, buffer=3,
         centering=vertexcentered(2), halfturn=(1, 2), x0=0.3)

function closed_workload(::Val{D}; roots, N, periodic, steps) where {D}
    forest = Forest(ntuple(_ -> roots, D); N=N, periodic=ntuple(_ -> periodic, D),
                    extents=ntuple(_ -> (0.0, 1.0), D))
    fs = FieldSet(forest, 2; G=1, centering=vertexcentered(D))
    initial = workload_pulse(D, 1.0, 0.35, 0.08, 0.0)
    fill_by_coordinates!(initial, fs)
    schedule = GhostSchedule(fs, OPS4)
    boundary = periodic ? nothing : boundary_by_coordinates(initial)
    tag = "C$(D)$(periodic ? "p" : "o")v"
    println(tag, " schedule ", schedule)
    u = statevector(fs)
    gather!(u, fs)
    # Initial data are a writer: the copies across a periodic wrap are at
    # positions that differ, so unify after the gather.
    unify!(u, fs, schedule)
    rk4!(u, fs, schedule, 0.25 * minimum_spacing(forest), steps, Val(D), Val(fs.G),
         boundary)
    println(tag, " state ", digest(u))
    println(tag, " unified ", isunified(u, fs, schedule))
    scatter!(fs, u)
    fill_ghosts!(fs, schedule; boundary=boundary)
    println(tag, " work ", digest(vec(fs.work)))
    println(tag, " l2 ", @sprintf("%.17g", volume_weighted_norm(fs, u)))
    println(tag, " mass ", @sprintf("%.17g", total_mass(fs, 1)))
    println(tag, " fold ", workload_fold(fs, u))
    return nothing
end

# Closed blocks (M22 step 2): stage 0's copies, the symmetric partition
# and the hook at an outer face, on uniform vertex-centered boxes, the
# evolution without a regrid, and `unify!` on the state; the norms take
# the trapezoid's weights and the folds each point once.
closed_workload(Val(2); roots=4, N=8, periodic=false, steps=12)
closed_workload(Val(3); roots=2, N=4, periodic=true, steps=4)

# --- element sets (M16) ----------------------------------------------------
#
# No evolution — an element scheme lives downstream — but an element
# set's fill, regrid and folds are parallel loops like any other, and
# differently shaped ones: the fill is one stage of face transfers whose
# tangential windows are P+1 and 2(P+1) wide, the regrid reads owned
# points only, and the folds weigh by the GLL quadrature. The initial-
# data cycle, then two regrids by other thresholds, one that coarsens and
# one that refines, each printed after a fill.
const OPSE = Operators(family=ElementLocal)

function element_workload(::Val{D}; roots, N, P, periodic, reflecting=nothing,
                          x0=0.35) where {D}
    walls = reflecting === nothing ? ntuple(_ -> (false, false), D) : reflecting
    forest = Forest(ntuple(_ -> roots, D); N=N, periodic=ntuple(_ -> periodic, D),
                    reflecting=walls, extents=ntuple(_ -> (0.0, 1.0), D))
    parity = reflecting === nothing ? nothing :
             [ntuple(d -> d == 1 ? OddParity : EvenParity, D) for _ in 1:2]
    fs = FieldSet(forest, 2; G=1, centering=elementcentered(D), P=P, parity=parity)
    initial = workload_pulse(D, 1.0, x0, 0.08, 0.0)
    outer = !periodic && !all(w -> w[1] && w[2], walls)
    boundary = outer ? boundary_by_coordinates(initial) : nothing
    flag(threshold) = (b, k) -> begin
        fired = findall(x -> abs(x) > threshold, interiorview(fs, b, 1))
        isempty(fired) && return level(k) > 0 ? Coarsen : Keep
        box = ntuple(d -> minimum(i -> i[d], fired):maximum(i -> i[d], fired), D)
        return level(k) >= 2 ? (Keep, box) : (Refine, box)
    end
    fill_by_coordinates!(initial, fs)
    schedule, passes, converged =
        adapt_to_initial_data!(fs, OPSE; initial=initial, flag=flag(0.05), buffer=1,
                               maxpasses=6, boundary=boundary)
    tag = "E$(D)$(periodic ? "p" : "o")" * (reflecting === nothing ? "" : "r")
    println(tag, " passes ", passes, " ", converged)
    for (step, threshold) in enumerate((nothing, 0.5, 0.01))
        if threshold !== nothing
            changed = regrid!(forest, fs => schedule; flags=flag_blocks(flag(threshold),
                                                                        forest),
                              buffer=1, boundary=boundary)
            println(tag, ".", step, " changed ", changed, " ", digest(vec(fs.work)))
            changed && (schedule = GhostSchedule(fs, OPSE))
        end
        fill_ghosts!(fs, schedule; boundary=boundary)
        u = statevector(fs)
        gather!(u, fs)
        name = "$tag.$step"
        println(name, " leaves ", nleaves(forest), " ", maxlevel(forest), " ",
                digest(string(forest.leaves)))
        println(name, " schedule ", length(schedule.stages), " ",
                length(schedule.phase1), " ", length(schedule.boundaries))
        println(name, " work ", digest(vec(fs.work)))
        println(name, " l2 ", @sprintf("%.17g", volume_weighted_norm(fs, u)))
        println(name, " linf ", @sprintf("%.17g", volume_weighted_norm(fs, u; p=Inf)))
        println(name, " mass ", @sprintf("%.17g", total_mass(fs, 1)))
        println(name, " fold ", workload_fold(fs, u))
        # The element's polynomial at a fixed low-discrepancy set (M19),
        # value and gradient, from the state vector, reaching across a low
        # wall in x where there is one so that the mirror runs too.
        below = walls[1][1] ? 0.2 : 0.0
        xs = [ntuple(d -> mod(0.6180339887498949 * j * (d + 1) + 0.1d, 1.0) *
                          (1 + (d == 1 ? below : 0.0)) - (d == 1 ? below : 0.0), D)
              for j in 1:257]
        derivs = (ntuple(_ -> 0, D), ntuple(a -> ntuple(d -> Int(d == a), D), D)...)
        r = interpolate(fs, u, xs, ElementPolynomial(); derivs=derivs)
        println(name, " interp ", digest(vec(r.values)))
    end
    return nothing
end

element_workload(Val(2); roots=4, N=8, P=3, periodic=true)
element_workload(Val(2); roots=4, N=8, P=3, periodic=false,
                 reflecting=((true, false), (true, false)), x0=0.12)
element_workload(Val(3); roots=2, N=4, P=1, periodic=true)

# --- forests of patches (M17) ----------------------------------------------
#
# A glued face is filled by the same `run_phase!` over the same kind of
# groups, but a glued group reads its source through the glue's axis map,
# and the boundary hook is handed each block's patch. Three forests: the
# annulus, four patches of one chart box each around a ring, glued with
# the identity, every centering, the wave evolved on the two that carry
# it; a brick cut in two with its second half laid out with the axes
# swapped and both reversed, refined beside the glue, so that phase 2
# holds turned prolongations across the glue's edges; and a cubed-sphere
# shell, six faces glued along both tangents with swapped and reversed
# axes, whose patch corners leave the element set as the one it fills.
# Initial data and boundary values come from one callable type through
# `WithPatch`, a function of the point each patch's map places, so that
# every case shares its kernels.
struct PatchData
    layout::Int
end

# The faces of the cube `[-1, 1]³`, each a patch `(ξ, η, r)` placed at
# `r (n + ξ u + η v) / |n + ξ u + η v|` by its frame `(n, u, v)`.
const CUBE_FRAMES = (((1, 0, 0), (0, 1, 0), (0, 0, 1)), ((-1, 0, 0), (0, 0, 1), (0, 1, 0)),
                     ((0, 1, 0), (0, 0, 1), (1, 0, 0)), ((0, -1, 0), (-1, 0, 0), (0, 0, 1)),
                     ((0, 0, 1), (1, 0, 0), (0, 1, 0)), ((0, 0, -1), (0, 1, 0), (-1, 0, 0)))

# Around the annulus (layout 1) the angle runs along x₁ and the radius
# along x₂; in the cut brick (layout 2) the laid-out half's axes are
# undone.
function patch_point(layout, x::NTuple{2}, p)
    layout == 1 || return p == 1 ? x : (4 - x[2], 3 - x[1])
    θ = (p - 1 + x[1] / 2) * (π / 2)
    r = 1 + x[2] / 2
    return (r * cos(θ), r * sin(θ))
end
function patch_point(layout, x::NTuple{3}, p)
    n, u, v = CUBE_FRAMES[p]
    c = n .+ x[1] .* u .+ x[2] .* v
    return c .* (x[3] / sqrt(sum(abs2, c)))
end

function (f::PatchData)(x, p, v)
    y = patch_point(f.layout, x, p)
    return v + sin(2 * y[1]) * cos(y[2]) + sum(y) / 3
end

# Both directions of a glue: `map` sends axis `e` of `from`'s patch to
# axis `|map[e]|` of `to`'s, reversed where negative, and the reverse is
# its inverse.
function glued(from, to, map)
    D = length(map)
    inverse = ntuple(a -> (e = findfirst(e -> abs(map[e]) == a, 1:D); sign(map[e]) * e),
                     D)
    return [(from=from, to=to, map=map), (from=to, to=from, map=inverse)]
end

annulus() = Forest([(roots=(2, 2),) for _ in 1:4]; N=8,
                   glue=reduce(vcat, [glued((p, 1, 2), (mod1(p + 1, 4), 1, 1), (1, 2))
                                      for p in 1:4]))

# A brick of `(4, 3)` roots cut at `x₁ = 2`: the upper half's axis 1 is
# the brick's axis 2 reversed, and its axis 2 the brick's axis 1 reversed,
# so its roots are `(3, 2)` and the cut is its high face of dimension 2.
function laid_out()
    forest = Forest([(roots=(2, 3),), (roots=(3, 2),)]; N=8,
                    glue=glued((1, 1, 2), (2, 2, 2), (-2, -1)))
    refine!(forest, filter(k -> patch(forest, k) == 1 &&
                                block_extent(forest, k)[1][2] == 2 &&
                                block_extent(forest, k)[2][1] == 0, forest.leaves))
    balance!(forest)
    return forest
end

# The glue of the cubed sphere, derived from the frames: face `(d, s)` of
# patch `p` is the edge at `±a_d`, shared with the patch whose `n` that
# is, where it is the face at `n_p`. Out of the one face is into the
# other, the tangent along the edge is parallel in both frames, and the
# radius is the radius. Every face is a `from` once.
function cube_glue()
    glue = []
    for (p, (n, u, v)) in enumerate(CUBE_FRAMES), d in 1:2, s in 1:2
        a = (u, v)
        q = findfirst(f -> f[1] == (s == 2 ? 1 : -1) .* a[d], CUBE_FRAMES)
        aq = CUBE_FRAMES[q][2:3]
        d2, s2 = only((d2, s2) for d2 in 1:2 for s2 in 1:2
                      if (s2 == 2 ? 1 : -1) .* aq[d2] == n)
        t, t2 = 3 - d, 3 - d2
        σ = Base.setindex(Base.setindex((0, 0, 3),
                                        (s2 == 1 ? 1 : -1) * (s == 2 ? 1 : -1) * d2, d),
                          (a[t] == aq[t2] ? 1 : -1) * t2, t)
        push!(glue, (from=(p, d, s), to=(q, d2, s2), map=σ))
    end
    return glue
end

cubed_sphere() = Forest([(roots=(2, 2, 1), extents=((-1, 1), (-1, 1), (1, 2)))
                         for _ in 1:6]; N=4, glue=cube_glue())

function patch_workload(tag, forest::Forest{D}, centering; G, ops, layout, steps,
                        P=nothing) where {D}
    fs = FieldSet(forest, 2; G=G, centering=centering, P=P)
    data = WithPatch(PatchData(layout))
    boundary = boundary_by_coordinates(data)
    fill_by_coordinates!(data, fs)
    schedule = GhostSchedule(fs, ops)
    fill_ghosts!(fs, schedule; boundary=boundary)
    turned(groups) = sum(g -> g.turned ? TreeAMR.ntransfers(g) : 0, groups; init=0)
    println(tag, " leaves ", nleaves(forest), " ", maxlevel(forest), " ",
            digest(string(forest.leaves)))
    println(tag, " schedule ", length(schedule.stages), " ", length(schedule.phase1), " ",
            schedule.levels, " ", length(schedule.boundaries), " turned ",
            turned(schedule.phase1), " ", turned(Iterators.flatten(schedule.phase2)))
    println(tag, " filled ", digest(vec(fs.work)))
    u = statevector(fs)
    gather!(u, fs)
    if steps > 0
        rk4!(u, fs, schedule, 0.25 * minimum_spacing(forest), steps, Val(D), Val(fs.G),
             boundary)
        scatter!(fs, u)
        fill_ghosts!(fs, schedule; boundary=boundary)
        println(tag, " state ", digest(u))
        println(tag, " unified ", isunified(u, fs, schedule))
        println(tag, " work ", digest(vec(fs.work)))
    end
    println(tag, " l2 ", @sprintf("%.17g", volume_weighted_norm(fs, u)))
    println(tag, " linf ", @sprintf("%.17g", volume_weighted_norm(fs, u; p=Inf)))
    println(tag, " mass ", @sprintf("%.17g", total_mass(fs, 1)))
    println(tag, " fold ", workload_fold(fs, u))
    return nothing
end

let ring = annulus()
    refine!(ring, copy(ring.leaves))
    patch_workload("PR2c", ring, cellcentered(2); G=2, ops=OPS4, layout=1, steps=8)
    patch_workload("PR2v", ring, vertexcentered(2); G=2, ops=OPS4, layout=1, steps=8)
    patch_workload("PR2e", ring, elementcentered(2); G=1, P=3, ops=OPSE, layout=1, steps=0)
end
patch_workload("PL2c", laid_out(), cellcentered(2); G=2, ops=OPS4, layout=2, steps=8)
let sphere = cubed_sphere()
    refine!(sphere, copy(sphere.leaves))
    patch_workload("PS3e", sphere, elementcentered(3); G=1, P=1, ops=OPSE, layout=3,
                   steps=0)
end

# --- a chart group on the five-patch disk (M25) ----------------------------

# The five-patch disk of `test/helpers/ball.jl`: a square of `n × n` roots
# and four shells over its sides, `m` roots along their radial axis,
# glued to the square and, by quarter turns of the chart axes, to each
# other.
function disk_glue()
    shells = ((1, -1), (1, 1), (2, -1), (2, 1))
    index(k, s) = 1 + 2(k - 1) + (s == 1 ? 2 : 1)
    side(s) = s == 1 ? 2 : 1
    glue = []
    for (k, s) in shells
        p = index(k, s)
        σ = ntuple(e -> e == k ? s * k : e, 2)
        push!(glue, (from=(1, k, side(s)), to=(p, k, 1), map=σ))
        push!(glue, (from=(p, k, 1), to=(1, k, side(s)), map=σ))
        for (l, t) in shells
            l == k && continue
            σ = ntuple(e -> e == k ? l : e == l ? (s == t ? -k : k) : e, 2)
            push!(glue, (from=(p, l, side(t)), to=(index(l, t), k, side(s)), map=σ))
        end
    end
    return glue
end

# The edge group of a chart one-form on the disk, interpolated across its
# kinked glues: filled, its state perturbed and unified as a whole, then
# regridded about the square's centre and filled again.
function group_workload(tag; n=4, m=1, N=8)
    forest = Forest([(roots=p == 1 ? (n, n) : ntuple(j -> j == p ÷ 2 ? m : n, 2),)
                     for p in 1:5]; N=N, glue=disk_glue())
    A = TensorField(:A, 1; basis=:chart)
    members = [FieldSet(forest, 1; G=1, centering=edgecentered(2, a), components=[A[a]],
                        glue=:interpolate) for a in 1:2]
    for (a, fs) in enumerate(members)
        fill_by_coordinates!(WithPatch((x, p, v) -> sin(a * x[1] + p) * cos(x[2] - a)), fs)
    end
    group = SetGroup(members...)
    ops = Operators(prolongation=2, restriction=2)
    schedules = GhostSchedule(group, ops)
    fill_ghosts!(group, schedules)
    println(tag, " filled ", join((digest(vec(fs.work)) for fs in members), " "))
    u = statevector((group,))
    gather!(u, (group,))
    u .+= 1e-3 .* sin.(1:length(u))
    unifier = UnifySchedule(group)
    unify!(u, (group,), (unifier,))
    println(tag, " unified ", isunified(u, (group,), (unifier,)), " ", digest(u))
    scatter!((group,), u)
    flags = map(forest.leaves) do k
        x, y = block_extent(forest, k)
        patch(forest, k) == 1 && x[1] <= n / 2 <= x[2] && y[1] <= n / 2 <= y[2] ? Refine :
        Keep
    end
    changed = regrid!(forest, group => schedules; flags=flags)
    schedules = GhostSchedule(group, ops)
    fill_ghosts!(group, schedules)
    println(tag, " regridded ", changed, " ", nleaves(forest), " ",
            digest(string(forest.leaves)))
    println(tag, " refilled ", join((digest(vec(fs.work)) for fs in members), " "))
    return nothing
end

group_workload("C2")

# --- hooks that call `cos` and `exp` -----------------------------------------

# A subcycled step (M27): each stage on the points its plan says, launched as
# one run of boxes a thread, so that a run that began or ended in the wrong
# place, or a workgroup that followed the thread count, would show. The
# `cos` is for the workgroup ("The CPU backend" in `CODE.md`); the hook
# depends on time, and the finest level is fast. RK4 in its six vectors.
@kernel function clocks_rhs_kernel!(at, du, @Const(work), @Const(spacings),
                                    ::Val{D}, ::Val{G}) where {D,G}
    I = own_index(at, @index(Global, NTuple))
    b = I[D + 1]
    c = ntuple(d -> I[d] + G[d], Val(D))
    u0 = work[c..., 1, b]
    laplacian = zero(eltype(du))
    for d in 1:D
        laplacian += work[Base.setindex(c, c[d] + 1, d)..., 1, b] - 2 * u0 +
                     work[Base.setindex(c, c[d] - 1, d)..., 1, b]
    end
    h = spacings[b]
    du[ntuple(d -> I[d], Val(D))..., 1, b] = work[c..., 2, b]
    du[ntuple(d -> I[d], Val(D))..., 2, b] = laplacian / (h * h) + cos(3 * u0)
end

function clocks_workload(::Val{D}; roots, N, steps) where {D}
    forest = Forest(ntuple(_ -> roots, D); N=N, extents=ntuple(_ -> (0.0, 1.0), D))
    refine!(forest, filter(k -> all(e -> 0.2 < sum(e) / 2 < 0.8, block_extent(forest, k)),
                           forest.leaves))
    fs = FieldSet(forest, 2; G=1, centering=vertexcentered(D))
    schedule = GhostSchedule(fs, OPS4)
    spacings = block_spacings(forest)
    a, b = (0, 1//2, 1//2, 1), (1//6, 1//3, 1//3, 1//6)
    tableau = (; A=[0 0 0 0; 1//2 0 0 0; 0 1//2 0 0; 0 0 1 0], b=collect(b), c=collect(a))
    plan = SubcyclePlan(fs, schedule, BlockClocks(forest; fast=k -> level(k) == 1);
                        tableau=tableau, reach=1)
    fill_by_coordinates!((x, v) -> v + sum(x)^2, fs)
    u = unify!(gather!(statevector(fs), fs), fs, schedule)
    shared, k, y, slow, half = (statevector(fs) for _ in 1:5)
    H = 0.4 * spacing(forest, 0)
    for n in 1:steps, w in plan.stages
        T, h = (n - 1) * H + w.time * H, w.half == 0 ? H : H / 2
        base = w.half == 2 ? half : u
        i = w.stage
        # The first stages of the slow step and the first fast one are one.
        du = w.calculation === :shared ? shared : k
        before = i == 2 && w.half != 2 ? shared : k
        v = i == 1 ? base : combine_points!(y, fs, w.value, base, (a[i] * h, before))
        scatter!(fs, v, w)
        fill_ghosts!(fs, schedule, w;
                     boundary=CellBoundary((x, v, δ) -> v + sum(x)^2 + T * x[1]))
        map_points!(clocks_rhs_kernel!, fs, w, statearray(du, fs), fs.work, spacings,
                    Val(D), Val(fs.G))
        sums = w.half == 2 ? ((u, plan.fast, H / 2),) : w.half == 1 ? ((half, plan.half, H / 2),) :
               i == 1 ? ((slow, plan.slow, H), (half, plan.half, H / 2)) :
               ((slow, plan.slow, H),)
        for (r, points, h) in sums
            combine_points!(r, fs, points, i == 1 ? base : r, (b[i] * h, du))
        end
        w === last(plan.stages) || continue
        combine_points!(u, fs, plan.slow, slow)
        unify!(u, fs, schedule)
    end
    println("T$D clocks state ", digest(u), " finite ", all(isfinite, u), " unified ",
            isunified(u, fs, schedule))
    return nothing
end

# In 1D a box is one row, which the split over the threads must not cut.
clocks_workload(Val(1); roots=4, N=64, steps=3)
clocks_workload(Val(2); roots=4, N=8, steps=3)
clocks_workload(Val(3); roots=3, N=4, steps=2)

# Under PoCL the last bit of a `cos` depends on whether the kernel was
# vectorized, and so on its workgroup, which must not follow the thread count
# ("The CPU backend" in `CODE.md`). On Zen 5 the relative hook's fills at
# four threads differed from those at one, two and eight. The mesh of
# `ghost_tests.jl`'s failing case: outer faces, two levels at two corners.
# Two fills, since a kernel's first launch may be the odd one.
function hook_workload(tag)
    D = 3
    forest = Forest((2, 2, 2); N=8, extents=ntuple(_ -> (0.0, 2.0), D),
                    reflecting=((true, false), (false, false), (false, false)),
                    outflow=((false, false), (false, false), (false, true)))
    for (l, r) in ((0, 1.0), (1, 0.5))
        refine!(forest, filter(forest.leaves) do k
            c = map(e -> (e[1] + e[2]) / 2, block_extent(forest, k))
            level(k) == l && (all(<(r), c) || all(>(2 - r), c))
        end)
        balance!(forest)
    end
    fs = FieldSet(forest, 2; G=2, centering=vertexcentered(D),
                  parity=[ntuple(_ -> EvenParity, D) for _ in 1:2])
    schedule = GhostSchedule(fs, Operators(prolongation=4, restriction=4))
    f = x -> (cos(sum(x)), exp(x[1]) * sin(x[2]))
    for (name, hook) in (("point", CellBoundary(AllVariables((x, δ) -> f(x)))),
                         ("relative", CellBoundary(Relative(AllVariables(f)))))
        for n in 1:2
            fill_by_coordinates!((x, v) -> sum(x)^2 + cos(v * x[1]), fs)
            fill_ghosts!(fs, schedule; boundary=hook)
            println(tag, " ", name, " ", n, " ", digest(vec(fs.work)))
        end
    end
    println(tag, " plan ", plan_digest(fs, schedule))
    return nothing
end

# The plan of a subcycled step (M27), with the finest level fast: the marks
# of its backward pass are found by a loop over threads, and neither its boxes
# nor the partial schedules may depend on how many there were.
function plan_digest(fs, schedule)
    tableau = (; A=[0 0 0 0; 1//2 0 0 0; 0 1//2 0 0; 0 0 1 0], b=[1//6, 1//3, 1//3, 1//6],
               c=[0, 1//2, 1//2, 1])
    clocks = BlockClocks(fs.forest; fast=k -> level(k) == maxlevel(fs.forest))
    TreeAMR.PLAN_THREADED_BLOCKS[] = 0          # this mesh is below it
    plan = SubcyclePlan(fs, schedule, clocks; tableau=tableau, reach=2)
    io = IOBuffer()
    for w in plan.stages
        for p in (w.evaluate, w.value), b in p.batches
            print(io, b.boxlen, b.blocks, b.firsts)
        end
        s = w.schedule
        for stage in s.stages
            # A stage's groups come in a dictionary's order, which follows the
            # thread count, as the full schedule's do.
            join(io, sort!([string(g.kind, g.targetblocks, g.sourceblocks)
                            for g in stage.locals]))
        end
        foreach(r -> print(io, r.block, r.region), s.boundaries)
    end
    return digest(String(take!(io)))
end

hook_workload("H3v")

# --- the conservative cycle (M8b) ----------------------------------------
#
# Burgers' equation, which brings in everything the wave cycle above does
# not: a second field set per dimension with a different centering and no
# ghosts at all, a kernel launched over the *closed* range, and
# `unify!` — whose groups are dealt out to threads by the same
# `run_phase!` that fills ghosts, over target ranges one plane thick. If
# the fixup's slices were ever combined out of order, or if
# its schedule's neighbour walk merged its per-task lists by anything but
# block order, the mass line below would move with the thread count.
#
# Self-contained like the rest of this file: its own SSPRK3, no ODE
# package. `test/burgers.jl` is the readable version of the same scheme.

@kernel function workload_flux_kernel!(flux, @Const(work), ::Val{D}, ::Val{GU},
                                       ::Val{GF}, ::Val{d}) where {D,GU,GF,d}
    I = @index(Global, NTuple)                   # I[d] runs over 1:N+1
    b = I[D + 1]
    c = ntuple(e -> I[e] + GU[e], Val(D))
    m1 = Base.setindex(c, c[d] - 1, d)
    m2 = Base.setindex(c, c[d] - 2, d)
    p1 = Base.setindex(c, c[d] + 1, d)
    um2 = work[m2..., 1, b]
    um1 = work[m1..., 1, b]
    u0 = work[c..., 1, b]
    up1 = work[p1..., 1, b]
    uL = um1 + minmod(um1 - um2, u0 - um1) / 2
    uR = u0 - minmod(u0 - um1, up1 - u0) / 2
    a = max(abs(uL), abs(uR))
    flux[ntuple(e -> I[e] + GF[e], Val(D))..., 1, b] =
        (uL * uL / 2 + uR * uR / 2 - a * (uR - uL)) / 2
end

@inline function minmod(back, forw)
    z = zero(back)
    back * forw <= z && return z
    return abs(back) < abs(forw) ? back : forw
end

@kernel function workload_divergence_kernel!(du, fluxes, @Const(spacings),
                                             ::Val{D}, ::Val{GF}) where {D,GF}
    I = @index(Global, NTuple)
    b = I[D + 1]
    c = ntuple(e -> I[e] + GF[e], Val(D))
    acc = zero(eltype(du))
    for d in 1:D
        hi = Base.setindex(c, c[d] + 1, d)
        acc += fluxes[d][hi..., 1, b] - fluxes[d][c..., 1, b]
    end
    du[ntuple(e -> I[e], Val(D))..., 1, b] = -acc / spacings[b]
end

# The three steps: ghosts, fluxes with the fixup, divergence.
function burgers_rhs!(du, u, state, fluxes, schedule, ischeds, spacings,
                      ::Val{D}, ::Val{GU}, ::Val{GF}) where {D,GU,GF}
    scatter!(state, u)
    fill_ghosts!(state, schedule)
    ntuple(Val(D)) do d
        map_blocks!(workload_flux_kernel!, fluxes[d], fluxes[d].work, state.work,
                    Val(D), Val(GU), Val(GF), Val(d))
        unify!(fluxes[d], ischeds[d])
        nothing
    end
    map_blocks!(workload_divergence_kernel!, state, statearray(du, state),
                map(f -> f.work, fluxes), spacings, Val(D), Val(GF))
    unify!(du, state, schedule)                  # a cell-centered state: nothing to do
    return du
end

# Plain fixed-step SSPRK33, so the workload needs no ODE package.
function ssprk33!(u, state, fluxes, schedule, ischeds, dt, nsteps,
                  ::Val{D}, ::Val{GU}, ::Val{GF}) where {D,GU,GF}
    spacings = block_spacings(state.forest)
    k, u1, u2 = (similar(u) for _ in 1:3)
    args = (state, fluxes, schedule, ischeds, spacings, Val(D), Val(GU), Val(GF))
    for _ in 1:nsteps
        burgers_rhs!(k, u, args...)
        @. u1 = u + dt * k
        burgers_rhs!(k, u1, args...)
        @. u2 = (3 * u + u1 + dt * k) / 4
        burgers_rhs!(k, u2, args...)
        @. u = (u + 2 * (u2 + dt * k)) / 3
    end
    return u
end

"""
An adapt / evolve / regrid / evolve cycle on the conservative scheme,
reduced to printed lines as the wave cycle above is. The mass line is the
one that tests the fixup: it is conserved to roundoff, so a thread
count that changed any of it would show up as a changed digit.
"""
function burgers_workload(::Val{D}; roots, N, G, ops, steps, buffer,
                          threshold, width) where {D}
    L = 1.0
    forest = Forest(ntuple(_ -> roots, D); N=N, periodic=ntuple(_ -> true, D),
                    extents=ntuple(_ -> (0.0, L), D))
    state = FieldSet(forest, 1; G=G)
    # A periodic profile that is *already* steep, so the criterion fires
    # from the first pass: a plain sine would have to be evolved past its
    # breaking time before anything refined, and a workload with no
    # coarse-fine face would exercise the fixup on an empty schedule.
    initial = (x, v) -> 1.0 + 0.5 * tanh(sin(2 * pi * sum(x) / L) / width)

    function fires(work, idx, b, x)
        m = 0.0
        for d in 1:D
            hi = Base.setindex(idx, idx[d] + 1, d)
            lo = Base.setindex(idx, idx[d] - 1, d)
            m = max(m, abs(work[hi..., 1, b] - work[lo..., 1, b]))
        end
        return m > threshold
    end
    flags_now(fs) = map(enumerate(firing_boxes(fires, fs))) do (b, (n, box))
        k = forest.leaves[b]
        n == 0 && return level(k) > 0 ? Coarsen : Keep
        return level(k) >= 1 ? (Keep, box) : (Refine, box)
    end

    fill_by_coordinates!(initial, state)
    schedule, passes, converged =
        adapt_to_initial_data!(state, ops; initial=initial, flags=flags_now,
                               buffer=buffer, maxpasses=6)
    fluxes = ntuple(d -> FieldSet(forest, 1; G=0, centering=facecentered(D, d)), D)
    ischeds = ntuple(d -> UnifySchedule(fluxes[d]), D)

    u = statevector(state)
    gather!(u, state)
    dt = 0.2 * minimum_spacing(forest) / (D * D * 1.5)
    valG = (Val(D), Val(state.G), Val(first(fluxes).G))
    ssprk33!(u, state, fluxes, schedule, ischeds, dt, steps, valG...)

    scatter!(state, u)
    fill_ghosts!(state, schedule)
    pairs = (state => schedule, ntuple(d -> fluxes[d] => nothing, D)...)
    changed = regrid!(forest, pairs; flags=flags_now(state), buffer=buffer)
    if changed
        schedule = GhostSchedule(state, ops)
        ischeds = ntuple(d -> UnifySchedule(fluxes[d]), D)
    end
    u = statevector(state)
    gather!(u, state)
    ssprk33!(u, state, fluxes, schedule, ischeds, dt, steps, valG...)

    tag = "B$D"
    println(tag, " passes ", passes, " ", converged, " changed ", changed)
    println(tag, " leaves ", nleaves(forest), " ", digest(string(forest.leaves)))
    println(tag, " ischeds ", join((string(s) for s in ischeds), " | "))
    println(tag, " state ", digest(u))
    println(tag, " unified ", isunified(u, state, schedule))
    println(tag, " l2 ", @sprintf("%.17g", volume_weighted_norm(state, u)))
    println(tag, " linf ", @sprintf("%.17g", volume_weighted_norm(state, u; p=Inf)))
    println(tag, " mass ", @sprintf("%.17g", total_mass(state, 1)))
    return nothing
end

const OPSC = Operators(family=Conservative, prolongation=3, restriction=2)

burgers_workload(Val(1); roots=8, N=8, G=2, ops=OPSC, steps=40, buffer=4,
                 threshold=0.15, width=0.2)
burgers_workload(Val(2); roots=4, N=8, G=2, ops=OPSC, steps=24, buffer=1,
                 threshold=0.6, width=0.08)
