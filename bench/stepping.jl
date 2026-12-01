# One time step, by integrator: OrdinaryDiffEq against IMEXRungeKutta,
# the latter with its stage arithmetic broadcast and by owner.
#
#     julia -t N --project=test bench/stepping.jl
#
# It runs in the test environment, which has both integrators. Prints the
# tab-separated lines of `bench/threads.jl`, so `bench/scan.sh` drives it
# with `TREEAMR_BENCH_SCRIPT=bench/stepping.jl TREEAMR_BENCH_PROJECT=test`.
#
# Why: OrdinaryDiffEq forms its stages with a serial broadcast, copies the
# state and scans it for finiteness every step, and allocates its buffers
# on the calling thread at every `solve` ("Open questions" in `CODE.md`,
# where that path is left as measured). IMEXRungeKutta does four
# combinations an RK4 step and nothing else, and by owner it gives each
# block's entries to the thread `map_blocks!` runs the block on. Each
# integrator is built once and stepped, the way a driver keeps one per
# mesh generation, so the per-`solve` allocation is not in these numbers;
# `solve_rk4_ode` is the `solve`-per-chunk pattern, four steps a call.
#
# Sizes come from the environment, as in `bench/threads.jl`:
#
#     TREEAMR_BENCH_D      dimension (default 3)
#     TREEAMR_BENCH_N      cells per block edge (default 16)
#     TREEAMR_BENCH_ROOTS  roots per edge (default 4)
#     TREEAMR_BENCH_REPS   timed repetitions (default 10)
#
# Every right-hand side ends with `unify!(du, fs, schedule)` and the
# initial data are unified after `gather!`, as every state an application
# stores is unified at all times ("Copies in a state" under "Closed blocks"
# in `CODE.md`). The default study's set is cell-centered, where `unify!`
# finds nothing to do.
#
#     TREEAMR_BENCH_UNIFY  1: instead, the price of that `unify!(du)`
#
# prices it on vertex-centered sets in 3D at `N` (2 and 20 variables): a
# uniform periodic brick of `ROOTS³` roots, the two-level brick below, and
# the seven-patch ball of `test/helpers/ball.jl` (a cube of `2³` roots and
# shells of `2` radial roots, `glue = :interpolate`, glue order 6). Per
# mesh it prints the right-hand side without the `unify!` (scatter, fill
# and kernel), the `unify!(du)` alone, its share of the two, and one RK4
# step of IMEXRungeKutta by owner with the `unify!` in every evaluation.

using TreeAMR
using TreeAMR: threadchunks
using KernelAbstractions: @kernel, @index, @Const
import IMEXRungeKutta as IRK
import OrdinaryDiffEqLowOrderRK, OrdinaryDiffEqSSPRK
import SciMLBase
using Printf: @printf

const D = parse(Int, get(ENV, "TREEAMR_BENCH_D", "3"))
const N = parse(Int, get(ENV, "TREEAMR_BENCH_N", "16"))
const ROOTS = parse(Int, get(ENV, "TREEAMR_BENCH_ROOTS", "4"))
const REPS = parse(Int, get(ENV, "TREEAMR_BENCH_REPS", "10"))
const G = 2
const OPS = Operators(prolongation=4, restriction=4)

@kernel function bench_rhs_kernel!(du, @Const(work), @Const(spacings),
                                   ::Val{DD}, ::Val{GG}) where {DD,GG}
    I = @index(Global, NTuple)
    b = I[DD + 1]
    c = ntuple(d -> I[d] + GG[d], Val(DD))
    u0 = work[c..., 1, b]
    laplacian = zero(eltype(du))
    for d in 1:DD
        up = Base.setindex(c, c[d] + 1, d)
        um = Base.setindex(c, c[d] - 1, d)
        laplacian += work[up..., 1, b] - 2 * u0 + work[um..., 1, b]
    end
    h = spacings[b]
    du[ntuple(d -> I[d], Val(DD))..., 1, b] = work[c..., 2, b]
    du[ntuple(d -> I[d], Val(DD))..., 2, b] = laplacian / (h * h)
end

struct Problem{F,S,V}
    fs::F
    schedule::S
    spacings::V
end

function rhs!(du, u, p, t)
    scatter!(p.fs, u)
    fill_ghosts!(p.fs, p.schedule)
    map_blocks!(bench_rhs_kernel!, p.fs, statearray(du, p.fs), p.fs.work, p.spacings,
                Val(D), Val(p.fs.G))
    unify!(du, p.fs, p.schedule)
    return nothing
end

# The ownership partition of the state vector, as `test/imex_tests.jl`
# defines and checks it.
function state_partition(fs)
    L = prod(fs.forest.N .+ staggers(fs)) * fs.nvars
    parts = UnitRange{Int}[(first(r) - 1) * L + 1:last(r) * L
                           for r in threadchunks(nblocks(fs))]
    append!(parts, fill(1:0, Threads.nthreads() - length(parts)))
    return parts
end

"""A two-level mesh: the middle eighth of the domain refined once."""
function build_forest()
    forest = Forest(ntuple(_ -> ROOTS, D); N=N, periodic=ntuple(_ -> true, D),
                    extents=ntuple(_ -> (0.0, 1.0), D))
    targets = filter(forest.leaves) do k
        ext = block_extent(forest, k)
        all(d -> 0.25 < (ext[d][1] + ext[d][2]) / 2 < 0.75, 1:D)
    end
    refine!(forest, targets)
    balance!(forest)
    return forest
end

function best(f, reps=REPS)
    f()
    t = Inf
    for _ in 1:reps
        t = min(t, @elapsed f())
    end
    return t
end

function main()
    forest = build_forest()
    fs = FieldSet(forest, 2; G=G)
    p = Problem(fs, GhostSchedule(fs, OPS), block_spacings(forest))
    fill_by_coordinates!((x, v) -> sin(2π * x[1]) + v, fs)
    u0 = statevector(fs)
    gather!(u0, fs)
    unify!(u0, fs, p.schedule)
    du = similar(u0)
    dt = 0.1 * minimum_spacing(forest)
    far = 1e6 * dt                               # never reached
    part = state_partition(fs)

    imex(tab, partition) =
        IRK.init(IRK.IMEXProblem(rhs!, nothing, u0, (0.0, far), p), tab; dt=dt,
                 partition=partition)
    ode(alg) = SciMLBase.init(SciMLBase.ODEProblem(rhs!, u0, (0.0, far), p), alg;
                              dt=dt, adaptive=false, save_everystep=false)
    rk4, ssp = OrdinaryDiffEqLowOrderRK.RK4(), OrdinaryDiffEqSSPRK.SSPRK33()
    solve4() = SciMLBase.solve(SciMLBase.ODEProblem(rhs!, u0, (0.0, 4dt), p), rk4;
                               dt=dt, adaptive=false, save_everystep=false)

    rows = Tuple{String,Float64}[]
    push!(rows, ("rhs", best(() -> rhs!(du, u0, p, 0.0))))
    for (name, integ, step) in (
            ("step_rk4_ode", ode(rk4), SciMLBase.step!),
            ("step_rk4_imex_broadcast", imex(IRK.RK4(), nothing), IRK.step!),
            ("step_rk4_imex_owner", imex(IRK.RK4(), part), IRK.step!),
            ("step_ssprk33_ode", ode(ssp), SciMLBase.step!),
            ("step_ssprk33_imex_broadcast", imex(IRK.SSPRK33(), nothing), IRK.step!),
            ("step_ssprk33_imex_owner", imex(IRK.SSPRK33(), part), IRK.step!))
        push!(rows, (name, best(() -> step(integ))))
    end
    push!(rows, ("solve_rk4_ode", best(solve4) / 4))

    @printf("threads=%d D=%d N=%d roots=%d blocks=%d entries=%d\n",
            Threads.nthreads(), D, N, ROOTS, nblocks(fs), length(u0))
    for (name, t) in rows
        @printf("%d\t%s\t%.6f\n", Threads.nthreads(), name, t)
    end
    t_rhs = rows[1][2]
    for (name, t) in rows[2:end]
        nrhs = occursin("rk4", name) ? 4 : 3
        @printf("# %s: %.1f ms over its %d RHS evaluations\n", name,
                1e3 * (t - nrhs * t_rhs), nrhs)
    end
    return nothing
end

# The price of `unify!(du)` (`TREEAMR_BENCH_UNIFY=1`).

# The index-free Laplacian of every variable over the spacing, the
# five-point stencil of `bench_rhs_kernel!` per variable: on the ball the
# spacing is the logical one, which prices the same reads.
@kernel function unify_rhs_kernel!(du, @Const(work), @Const(spacings), ::Val{DD},
                                   ::Val{GG}, nvars::Int) where {DD,GG}
    I = @index(Global, NTuple)
    b = I[DD + 1]
    c = ntuple(d -> I[d] + GG[d], Val(DD))
    h = spacings[b]
    for v in 1:nvars
        u0 = work[c..., v, b]
        laplacian = zero(eltype(du))
        for d in 1:DD
            up = Base.setindex(c, c[d] + 1, d)
            um = Base.setindex(c, c[d] - 1, d)
            laplacian += work[up..., v, b] - 2 * u0 + work[um..., v, b]
        end
        du[ntuple(d -> I[d], Val(DD))..., v, b] = laplacian / (h * h)
    end
end

struct UnifyProblem{F,S,V,H}
    fs::F
    schedule::S
    spacings::V
    hook::H
end

function rhs_nounify!(du, u, p::UnifyProblem, t)
    scatter!(p.fs, u)
    fill_ghosts!(p.fs, p.schedule; boundary=p.hook)
    map_blocks!(unify_rhs_kernel!, p.fs, statearray(du, p.fs), p.fs.work, p.spacings,
                Val(D), Val(p.fs.G), p.fs.nvars)
    return nothing
end

function rhs_unify!(du, u, p::UnifyProblem, t)
    rhs_nounify!(du, u, p, t)
    unify!(du, p.fs, p.schedule)
    return nothing
end

function unify_meshes()
    D == 3 || error("TREEAMR_BENCH_UNIFY prices 3D meshes; got TREEAMR_BENCH_D=$D")
    ops = Operators(prolongation=4, restriction=4)
    uniform = Forest(ntuple(_ -> ROOTS, D); N=N, periodic=ntuple(_ -> true, D),
                     extents=ntuple(_ -> (0.0, 1.0), D))
    ball = seven_ball(2, 2)
    return [("uniform", uniform, G, ops, nothing, nothing),
            ("refined", build_forest(), G, ops, nothing, nothing),
            ("ball", ball_forest(ball; N=N), 3, BALL_OPS, ball,
             ball_hook((x, p) -> 0.0))]
end

function unify_main()
    @printf("threads=%d D=%d N=%d roots=%d\n", Threads.nthreads(), D, N, ROOTS)
    @printf("#mesh\tnvars\tblocks\trhs_ms\tunify_ms\tshare_pct\tstep_ms\tstep_share_pct\n")
    for (name, forest, g, ops, atlas, hook) in unify_meshes(), nvars in (2, 20)
        fs = FieldSet(forest, nvars; G=g, centering=vertexcentered(D),
                      glue=atlas === nothing ? :copy : :interpolate)
        sched = atlas === nothing ? GhostSchedule(fs, ops) :
                GhostSchedule(fs, ops; atlas=atlas)
        p = UnifyProblem(fs, sched, block_spacings(forest), hook)
        fill_by_coordinates!((x, v) -> sin(2π * x[1]) * cos(2π * x[2]) + v, fs)
        u0 = statevector(fs)
        gather!(u0, fs)
        unify!(u0, fs, sched)
        du = similar(u0)
        t_rhs = best(() -> rhs_nounify!(du, u0, p, 0.0))
        t_unify = best(() -> unify!(du, fs, sched))
        dt = 0.01 * minimum_spacing(forest)
        integ = IRK.init(IRK.IMEXProblem(rhs_unify!, nothing, u0, (0.0, 1e6 * dt), p),
                         IRK.RK4(); dt=dt, partition=state_partition(fs))
        t_step = best(() -> IRK.step!(integ))
        @printf("%s\t%d\t%d\t%.3f\t%.3f\t%.1f\t%.3f\t%.1f\n", name, nvars, nblocks(fs),
                1e3 * t_rhs, 1e3 * t_unify, 100 * t_unify / t_rhs, 1e3 * t_step,
                100 * 4 * t_unify / t_step)
    end
    return nothing
end

if get(ENV, "TREEAMR_BENCH_UNIFY", "0") == "1"
    include(joinpath(@__DIR__, "..", "test", "helpers", "ball.jl"))
    Base.invokelatest(unify_main)
else
    main()
end
