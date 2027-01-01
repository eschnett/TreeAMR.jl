# What time subcycling costs and gains: one slow step of `H` on two clocks,
# each stage on its part of the mesh (`partial_step!` of `test/subcycle.jl`),
# against two RK4 steps of `H/2` on the whole mesh.
#
#     julia -t T --project=test bench/subcycle.jl                         # cpu
#     TREEAMR_BENCH_BACKEND=cuda julia --project=<env> bench/subcycle.jl  # cuda
#     TREEAMR_BENCH_BACKEND=metal julia --project=<env> bench/subcycle.jl # metal
#
# Two meshes: `bench/nested.jl`'s, 232 blocks on four levels of which the 64
# finest are fast, where the plan evaluates 0.70 of global stepping's points,
# and `box`, a periodic `4³` brick with its central `2³` roots refined, 120
# blocks of which 64 are fast, where it evaluates 1.04 at `N = 16`. Two
# kernels:
#
#     wave      the wave equation, two variables, the fourth-order Laplacian
#               of `test/subcycle.jl`, `G = 2`: a step is mostly ghost fill
#     einstein  a stand-in for an Einstein right-hand side: 20 variables,
#               `G = 3`, sixth-order differences along the axes, mixed ones in
#               the coordinate planes, and a pointwise source of
#               `TREEAMR_BENCH_SOURCE` rounds of arithmetic, which sets its
#               cost a point. The defaults, 10 rounds on the CPU and 140 on a
#               device, give about what TreeGeneralizedHarmonic's kernel takes
#               ("The right-hand side on an H200" and its counterpart on the
#               CPU in its `CODE.md`): 1.1 to 1.4 ns a point on an H200, and
#               0.5 µs on one core of an EPYC 7532. Its ten pairs of variables
#               obey wave equations coupled by a small nonlinear source, so
#               that a step's result is worth checking.
#
# Order 6 prolongation and restriction in both. Before anything is timed the
# step on part of the mesh is compared with `reference_step`, which computes
# both calculations everywhere, and the run stops where they differ by more
# than roundoff.
#
# A step is timed as a whole and by what it does, in every right-hand side:
# the scatter, the fill, the kernel, the `unify!(du)` that a global one ends
# with, and as the rest of the step the integrator's combinations (`combine`,
# which for two clocks includes the one `unify!` at the end). Every part ends
# with a synchronization in both forms, as the package's calls do. Global and
# subcycled steps alternate, after one untimed step of each. Output: a header
# line, `#` lines with the counts and the check, and
#
#     S  <mesh> <N> <kernel> <backend> <threads> <scheme> <part> <best s> <median s>
#     P  <mesh> <N> <kernel> <backend> <threads> <quantity> <value>
#
# `scheme` is `global` or `subcycled`. The `P` lines have, from the medians,
# the speedup and each part's ratio, subcycled to global, beside what the
# counts say (`subcycle_work`, for the busiest thread on the CPU); the speedup
# those counts predict from the global step's parts, the scatter and the
# combinations going with the evaluations; the cost of a point; and what a
# step allocates on the host. On a device also the kernel over every own point
# as `map_blocks!` launches it and over a list of every primary as a stage
# does, and what one launch costs.
#
#     TREEAMR_BENCH_MESH     nested (default) or box
#     TREEAMR_BENCH_N        points per block edge (default 16)
#     TREEAMR_BENCH_KERNEL   einstein (default) or wave
#     TREEAMR_BENCH_SOURCE   rounds of the stand-in's source
#     TREEAMR_BENCH_REPS     timed steps of each form, at most (default 20)
#     TREEAMR_BENCH_SECONDS  and no more once this time is up, but three
#                            (default 40)
#     TREEAMR_BENCH_BACKEND  cpu (default), cuda, or metal
#     TREEAMR_BENCH_T        Float64 (default where the backend has it) or Float32

using TreeAMR
using KernelAbstractions: @kernel, @index, @Const, get_backend, synchronize, CPU,
                          supports_float64
using Printf: @printf

include(joinpath(@__DIR__, "..", "test", "wave.jl"))
include(joinpath(@__DIR__, "..", "test", "subcycle.jl"))

const MESH = get(ENV, "TREEAMR_BENCH_MESH", "nested")
const N = parse(Int, get(ENV, "TREEAMR_BENCH_N", "16"))
const KERNEL = get(ENV, "TREEAMR_BENCH_KERNEL", "einstein")
const REPS = parse(Int, get(ENV, "TREEAMR_BENCH_REPS", "20"))
const BNAME = lowercase(get(ENV, "TREEAMR_BENCH_BACKEND", "cpu"))
const SOURCE = parse(Int, get(ENV, "TREEAMR_BENCH_SOURCE", BNAME == "cpu" ? "10" : "140"))
MESH in ("nested", "box") || error("TREEAMR_BENCH_MESH must be nested or box")
KERNEL in ("einstein", "wave") || error("TREEAMR_BENCH_KERNEL must be einstein or wave")

if BNAME == "cuda"
    using CUDA
elseif BNAME == "metal"
    using Metal
elseif BNAME != "cpu"
    error("TREEAMR_BENCH_BACKEND must be cpu, cuda, or metal; got \"$BNAME\"")
end
const BACKEND = BNAME == "cuda" ? CUDABackend() : BNAME == "metal" ? MetalBackend() : CPU()
const T = let want = get(ENV, "TREEAMR_BENCH_T", "")
    isempty(want) ? (supports_float64(BACKEND) ? Float64 : Float32) :
    want == "Float64" ? Float64 : want == "Float32" ? Float32 :
    error("TREEAMR_BENCH_T must be Float64 or Float32, got \"$want\"")
end
const D = 3
const SECONDS = parse(Float64, get(ENV, "TREEAMR_BENCH_SECONDS", "40"))

# --- the meshes -----------------------------------------------------------------

function build_forest()
    if MESH == "box"
        forest = Forest{T}(ntuple(_ -> 4, D); N=N, periodic=ntuple(_ -> true, D),
                           extents=ntuple(_ -> (zero(T), T(32)), D))
        refine!(forest, filter(forest.leaves) do k
                    all(e -> 8 < (e[1] + e[2]) / 2 < 24, block_extent(forest, k))
                end)
        return forest, 1
    end
    forest = Forest{T}(ntuple(_ -> 4, D); N=N, reflecting=ntuple(_ -> (true, false), D),
                       extents=ntuple(_ -> (zero(T), T(32)), D))
    for l in 1:3
        refine!(forest, filter(forest.leaves) do k
                    level(k) == l - 1 &&
                        all(e -> e[2] <= T(32) / 2^l, block_extent(forest, k))
                end)
    end
    balance!(forest)
    return forest, 3
end

# --- the stand-in ---------------------------------------------------------------

const PAIRS = 10

@inline at_offset(c, d, o) = Base.setindex(c, c[d] + o, d)

# Sixth-order differences along `d`, times `180 h²` and `60 h`, and the sixth
# undivided difference, the dissipation's.
@inline function axis_sums(work, c, d, v, b)
    @inbounds begin
        m3, m2, m1 = work[at_offset(c, d, -3)..., v, b], work[at_offset(c, d, -2)..., v, b],
                     work[at_offset(c, d, -1)..., v, b]
        p3, p2, p1 = work[at_offset(c, d, 3)..., v, b], work[at_offset(c, d, 2)..., v, b],
                     work[at_offset(c, d, 1)..., v, b]
        u = work[c..., v, b]
    end
    second = 2 * (m3 + p3) - 27 * (m2 + p2) + 270 * (m1 + p1) - 490 * u
    first_ = (p3 - m3) - 9 * (p2 - m2) + 45 * (p1 - m1)
    sixth = (m3 + p3) - 6 * (m2 + p2) + 15 * (m1 + p1) - 20 * u
    return second, first_, sixth
end

# The second-order mixed difference in the plane `(d, e)`, times `4 h²`.
@inline function mixed_sum(work, c, d, e, v, b)
    p, m = at_offset(c, d, 1), at_offset(c, d, -1)
    return @inbounds (work[at_offset(p, e, 1)..., v, b] - work[at_offset(p, e, -1)..., v, b]) -
                     (work[at_offset(m, e, 1)..., v, b] - work[at_offset(m, e, -1)..., v, b])
end

# `rounds` rounds of coupled polynomials of a point's values and gradients:
# the cost of an Einstein source, bounded by one in size.
@inline function source(s::NTuple{M,F}, rounds) where {M,F}
    for _ in 1:rounds
        s = source_round(s)
    end
    return s
end
@inline source_round(s::NTuple{M,F}) where {M,F} =
    ntuple(Val(M)) do i
        @inbounds a, b, c = s[i], s[mod1(i + 1, M)], s[mod1(i + 3, M)]
        F(0.5) * a + F(0.25) * b * c - F(0.125) * a * a * b + F(0.0625) * c
    end

@kernel function einstein_kernel!(at, du, @Const(work), @Const(spacings), rounds::Int, σ, ε,
                                  ::Val{G}) where {G}
    I = own_index(at, @index(Global, NTuple))
    b = I[4]
    c = (I[1] + G, I[2] + G, I[3] + G)
    F = eltype(du)
    @inbounds h = spacings[b]
    i2, i1 = inv(180 * h * h), inv(60 * h)
    # The pointwise part: every value, weighted into ten, and its source.
    values = ntuple(Val(PAIRS)) do k
        @inbounds work[c..., 2k - 1, b] + F(0.1) * work[c..., 2k, b]
    end
    s = source(values, rounds)
    for k in 1:PAIRS
        u, v = 2k - 1, 2k
        x2, x1, x6 = axis_sums(work, c, 1, u, b)
        y2, y1, y6 = axis_sums(work, c, 2, u, b)
        z2, z1, z6 = axis_sums(work, c, 3, u, b)
        mixed = mixed_sum(work, c, 1, 2, u, b) + mixed_sum(work, c, 1, 3, u, b) +
                mixed_sum(work, c, 2, 3, u, b)
        _, vx, v6x = axis_sums(work, c, 1, v, b)
        _, vy, v6y = axis_sums(work, c, 2, v, b)
        _, vz, v6z = axis_sums(work, c, 3, v, b)
        @inbounds begin
            du[I[1], I[2], I[3], u, b] = work[c..., v, b] + ε * i1 * (x1 + y1 + z1) +
                                         σ / h * (x6 + y6 + z6)
            du[I[1], I[2], I[3], v, b] = i2 * (x2 + y2 + z2) + ε * inv(4 * h * h) * mixed +
                                         ε * i1 * (vx + vy + vz) + σ / h * (v6x + v6y + v6z) +
                                         ε * (@inbounds s[k])
        end
    end
end

# --- the timed right-hand side ----------------------------------------------------

# What a step spends where, in seconds.
mutable struct Parts
    scatter::Float64
    fill::Float64
    kernel::Float64
    unify::Float64
end
const PARTS = Parts(0, 0, 0, 0)
reset!(p::Parts) = (p.scatter = p.fill = p.kernel = p.unify = 0.0; p)

function launch_kernel!(du, p, on)
    fs = p.fs
    if KERNEL == "wave"
        map_points!(clocked_wave_kernel!, fs, on, statearray(du, fs), fs.work, p.spacings,
                    p.valD, p.valG, Val(4))
    else
        map_points!(einstein_kernel!, fs, on, statearray(du, fs), fs.work, p.spacings, SOURCE,
                    T(1) / 64 / 4, T(1) / 20, Val(3))
    end
    return nothing
end

function rhs!(du, u, p, t, on=nothing)
    t0 = time_ns()
    scatter!(p.fs, u, on)
    synchronize(BACKEND)
    t1 = time_ns()
    fill_ghosts!(p.fs, p.schedule, on; boundary=p.fs.nvars == 2 ? HOOK2 : HOOK20)
    synchronize(BACKEND)
    t2 = time_ns()
    launch_kernel!(du, p, on)
    t3 = time_ns()
    unify!(du, p.fs, p.schedule, on)
    synchronize(BACKEND)
    t4 = time_ns()
    PARTS.scatter += 1e-9 * (t1 - t0)
    PARTS.fill += 1e-9 * (t2 - t1)
    PARTS.kernel += 1e-9 * (t3 - t2)
    PARTS.unify += 1e-9 * (t4 - t3)
    return nothing
end

# The nested mesh's outer faces, the downstream's form of hook.
hook(::Val{NV}) where {NV} = CellBoundary(AllVariables((x, δ) -> ntuple(_ -> zero(T), Val(NV))))
const HOOK2, HOOK20 = MESH == "box" ? (nothing, nothing) : (hook(Val(2)), hook(Val(20)))

# RK4 on the whole mesh in place, in the vectors `w`, its combinations those
# of `partial_step!` with one clock.
function global_step!(u, p, w, t, h)
    fs, (; y, k, sum) = p.fs, w
    half, sixth, third = h / 2, h / 6, h / 3
    rhs!(k, u, p, t)
    combine_points!(sum, fs, nothing, u, (sixth, k))
    combine_points!(y, fs, nothing, u, (half, k))
    rhs!(k, y, p, t + half)
    combine_points!(sum, fs, nothing, sum, (third, k))
    combine_points!(y, fs, nothing, u, (half, k))
    rhs!(k, y, p, t + half)
    combine_points!(sum, fs, nothing, sum, (third, k))
    combine_points!(y, fs, nothing, u, (h, k))
    rhs!(k, y, p, t + h)
    combine_points!(u, fs, nothing, sum, (sixth, k))
    return u
end

# --- timing ------------------------------------------------------------------------

const PARTNAMES = (:step, :kernel, :fill, :scatter, :unify, :combine)

function timed(step!)
    reset!(PARTS)
    t = @elapsed (step!(); synchronize(BACKEND))
    p = PARTS
    return (t, p.kernel, p.fill, p.scatter, p.unify,
            t - p.kernel - p.fill - p.scatter - p.unify)
end

median(ts) = (s = sort(ts); n = length(s); (s[(n + 1) ÷ 2] + s[n ÷ 2 + 1]) / 2)

# The medians of the parts of a step over the repetitions.
medians(times) = NamedTuple{PARTNAMES}(ntuple(q -> median(getindex.(times, q)),
                                              length(PARTNAMES)))

function main()
    forest, fastlevel = build_forest()
    nvars, G = KERNEL == "wave" ? (2, 2) : (2 * PAIRS, 3)
    parity = MESH == "box" ? nothing : [ntuple(_ -> EvenParity, D) for _ in 1:nvars]
    fs = FieldSet{T}(forest, nvars; G=G, centering=vertexcentered(D), parity=parity,
                     backend=BACKEND)
    schedule = GhostSchedule(fs, Operators(prolongation=6, restriction=6))
    p = WaveProblem(fs, schedule)
    isfast(key) = level(key) >= fastlevel
    partial = PartialClocks(TwoClocks(rhs!, p, nothing, RK4_TABLEAU), isfast; reach=G)
    plan = partial.plan
    work = subcycle_work(plan)
    @printf("backend=%s T=%s threads=%d mesh=%s N=%d kernel=%s vars=%d G=%d blocks=%d fast=%d source=%d cpu=%s\n",
            BNAME, T, Threads.nthreads(), MESH, N, KERNEL, nvars, G, nblocks(fs),
            count(isfast, forest.leaves), KERNEL == "wave" ? 0 : SOURCE,
            Sys.cpu_info()[1].model)
    println("# ", replace(sprint(show, MIME("text/plain"), work), "\n" => "\n# "))

    scale = T(2π) / 64
    u = unified_state((x, v) -> cos(scale * x[1] + v) * cos(scale * x[2]) *
                                cos(2 * scale * x[3]) / 10, fs, schedule)
    fresh() = combine_points!(similar(u), fs, nothing, u)     # by owner, as first touch
    H = T(minimum_spacing(plan.clocks).slow) / 4

    # The check, before any timing. The reference selects at the primaries,
    # by the plan's mask, and unifies.
    mask = PrimaryMask(Array(plan.retained.pieces), plan.retained.N, plan.retained.c)
    keepfast = [isprimary(mask, Tuple(I)..., b)
                for I in CartesianIndices(ntuple(_ -> N + 1, D)), _ in 1:1, b in 1:nblocks(fs)]
    clocks = TwoClocks(rhs!, p, to_backend(BACKEND, keepfast), RK4_TABLEAU)
    reference = Array(reference_step(clocks, u, zero(T), H))
    v, w = fresh(), (; y=fresh(), k=fresh(), sum=fresh())
    partial_step!(u, partial, zero(T), H)
    err = maximum(abs, Array(u) .- reference) / maximum(abs, reference)
    err <= 64 * eps(T) || error("the step on part of the mesh differs from the reference " *
                                "by $err")
    println("# check: ", Array(u) == reference ? "equal to the reference step bit for bit" :
                         "the reference step's result within $err")

    subcycled!() = partial_step!(u, partial, zero(T), H)
    function global2!()
        global_step!(v, p, w, zero(T), H / 2)
        global_step!(v, p, w, H / 2, H / 2)
    end
    steps = (global2!, subcycled!)
    foreach(f -> f(), steps)
    GC.gc()
    times, bytes, start = ([], []), [0, 0], time()
    for rep in 1:REPS
        rep > 3 && time() - start > SECONDS && break
        for (i, f) in enumerate(steps)
            bytes[i] = @allocated push!(times[i], timed(f))
        end
    end
    all(isfinite, Array(u)) && all(isfinite, Array(v)) || error("a step gave NaN or Inf")

    tag = "$MESH\t$N\t$KERNEL\t$BNAME\t$(Threads.nthreads())"
    for (scheme, ts) in zip(("global", "subcycled"), times), (q, name) in enumerate(PARTNAMES)
        @printf("S\t%s\t%s\t%s\t%.6e\t%.6e\n", tag, scheme, name,
                minimum(getindex.(ts, q)), median(getindex.(ts, q)))
    end
    quantity(name, x) = @printf("P\t%s\t%s\t%.5g\n", tag, name, x)
    g, c = medians(times[1]), medians(times[2])
    rest(t) = t.scatter + t.unify + t.combine
    evaluated = work.busiest_evaluated / work.global_busiest_evaluated
    filled = work.busiest_filled / work.global_busiest_filled
    quantity("speedup", g.step / c.step)
    quantity("speedup predicted",
             g.step / ((g.kernel + rest(g)) * evaluated + g.fill * filled))
    quantity("kernel ratio", c.kernel / g.kernel)
    quantity("kernel ratio predicted", evaluated)
    quantity("fill ratio", c.fill / g.fill)
    quantity("fill ratio predicted", filled)
    quantity("rest ratio", rest(c) / rest(g))
    quantity("kernel share of a global step", g.kernel / g.step)
    quantity("fill share of a global step", g.fill / g.step)
    nt = BNAME == "cpu" ? Threads.nthreads() : 1
    own = length(u) ÷ nvars
    quantity("kernel ns an own point and thread", 1e9 * nt * g.kernel / 8 / own)
    quantity("fill ns a point and thread", 1e9 * nt * g.fill / work.global_filled)
    quantity("bytes allocated, global", bytes[1])
    quantity("bytes allocated, subcycled", bytes[2])
    quantity("steps timed", length(times[1]))
    BNAME == "cpu" || report_launches(quantity, p, plan, mask, w.k)
    return nothing
end

# What the form of a launch does on a device, so that it is not taken for what
# the points do, and what a launch costs: 1000 of one point each.
function report_launches(quantity, p, plan, mask, du)
    fs = p.fs
    on(f) = (f(); median([@elapsed(f()) for _ in 1:REPS]))
    pieces = TreeAMR.piece_boxes(mask.pieces, N, fs.G, staggers(fs))
    # Lists of their own, so that the set is not taken for the whole mesh.
    listed = TreeAMR.PointSet(BACKEND, fs.forest, map(copy, pieces), pieces, fs.G)
    quantity("kernel mapped, ns an own point",
             1e9 * on(() -> launch_kernel!(du, p, nothing)) / (length(du) ÷ fs.nvars))
    quantity("kernel listed, ns a primary",
             1e9 * on(() -> launch_kernel!(du, p, listed)) / length(listed))
    one = typeof(listed)(ntuple(fieldcount(typeof(listed))) do i
        name = fieldname(typeof(listed), i)
        name === :list ? listed.list[1:1] : name === :npoints ? 1 : getfield(listed, name)
    end...)
    # Without the synchronization that `map_points!` ends with.
    launch() = TreeAMR.launch_points!(clocked_wave_kernel!, one, BACKEND, (), (),
                                      (statearray(du, fs), fs.work, p.spacings, p.valD,
                                       p.valG, Val(2)))
    quantity("launch, us", 1e3 * on(() -> (foreach(_ -> launch(), 1:1000);
                                           synchronize(BACKEND))))
    quantity("launch and wait, us",
             1e3 * on(() -> foreach(_ -> (launch(); synchronize(BACKEND)), 1:1000)))
    return nothing
end

main()
