# Every state an application stores is unified at all times ("Copies in a
# state" under "Closed blocks" in CODE.md, Erik's decision of 2026-12-01):
# every right-hand side ends with `unify!(du, …)`, every other writer
# unifies after it writes, and the rule is checked with zero tolerance.
# This file holds the checks: that `unify!` is idempotent, which the rule's
# zero tolerance needs; that `isunified` and `unified_deviation` agree with
# `isequal(v, unify!(copy(v), …))` and leave `v` as it was; and that a state
# stays unified bit for bit through RK4 steps on every kind of shared
# point the suite builds — coarse-fine faces, reflecting walls, a mixed
# centering, a kinked glue the set is interpolated at, the same glue under
# a mirror, a seam's turn with its axis, and a `RotationPair`. Simulated
# ranks are `mpi_workload.jl`'s, which checks the same after its steps.

using Random
using KernelAbstractions: @kernel, @index, @Const, CPU
using OrdinaryDiffEqLowOrderRK: RK4
using SciMLBase: ODEProblem, init, step!

# The index-space Laplacian of every variable, unscaled: a right-hand
# side that reads a point's neighbours on every side, and so its ghosts —
# prolongated, mirrored, turned or interpolated across a glue — which is
# all the invariant needs; the physics is not under test. The two
# neighbours are added first, so that a point and its image under a turn
# compute the same bits (`rotwave_kernel!`).
@kernel function unified_lap_kernel!(du, @Const(work), ::Val{D}, ::Val{G},
                                     nvars::Int) where {D,G}
    I = @index(Global, NTuple)
    b = I[D + 1]
    inner = ntuple(d -> I[d], Val(D))
    c = ntuple(d -> I[d] + G[d], Val(D))
    @inbounds for v in 1:nvars
        u0 = work[c..., v, b]
        lap = zero(eltype(du))
        for d in 1:D
            up = Base.setindex(c, c[d] + 1, d)
            um = Base.setindex(c, c[d] - 1, d)
            lap += (work[up..., v, b] + work[um..., v, b]) - 2 * u0
        end
        du[inner..., v, b] = lap / 8
    end
end

# The right-hand side as the rule writes it: scatter, fill, compute at
# every copy, then `unify!(du, …)`.
function unified_rhs!(du, u, p, t)
    scatter!(p.fs, u)
    fill_ghosts!(p.fs, p.sched; boundary=p.hook)
    map_blocks!(unified_lap_kernel!, p.fs, statearray(du, p.fs), p.fs.work,
                Val(forest_dims(p.fs.forest)), Val(p.fs.G), p.fs.nvars)
    unify!(du, p.fs, p.sched)
    return nothing
end

function unified_pair_rhs!(du, u, p, t)
    sets = (p.pair.a, p.pair.b)
    scatter!(sets, u)
    fill_ghosts!(p.pair, p.scheds; boundary=p.hook)
    for i in 1:2
        fs = sets[i]
        map_blocks!(unified_lap_kernel!, fs, statearray(du, sets, i), fs.work,
                    Val(forest_dims(fs.forest)), Val(fs.G), fs.nvars)
    end
    unify!(du, p.pair, p.scheds)
    return nothing
end

forest_dims(::Forest{D}) where {D} = D

# Whether every copy of a shared point is one value — a copy, an injection
# along a vertex-like dimension, a parity projection, a glue's mean —
# rather than the restriction of fine values along a cell-like dimension
# at a coarse-fine face.
unifies_exactly(fs) = all(==(1), staggers(fs)) || maxlevel(fs.forest) == 0

# Random data at every own point of every copy, so that the copies of a
# point differ, and their unified image.
unified_random(rng, n) = rand(rng, n) .- 0.5

# The configurations: `(name, fs, schedule, hook)`, each with a vertex-like
# dimension, its shared points of one kind or several.
function unified_configurations()
    configs = []
    ops = Operators(prolongation=4, restriction=4)
    for D in 1:3
        forest = wave_forest(Val(D), D == 3 ? 8 : 16; roots=4)
        fs = FieldSet(forest, 2; G=2, centering=vertexcentered(D))
        push!(configs, ("refined brick, vertex, D=$D", fs, GhostSchedule(fs, ops), nothing))
    end
    # A mixed centering: the restriction along its cell-like dimension is
    # the operators' (stage 0 across levels).
    forest = wave_forest(Val(2), 16; roots=4)
    C = facecentered(2, 1)
    fs = FieldSet(forest, 2; G=(2, 2), centering=C)
    push!(configs, ("refined brick, face-centered", fs, GhostSchedule(fs, ops), nothing))
    # Reflecting walls, an odd variable (stage P), refined at the walls'
    # corners, and an outer face, its wall evolved.
    for D in 2:3
        kinds = D == 2 ? (:reflect_both, :outer) : (:reflect_lo, :outer, :periodic)
        forest = faces_forest(kinds; N=8)
        par = [ntuple(_ -> EvenParity, D), ntuple(d -> d == 1 ? OddParity : EvenParity, D)]
        fs = FieldSet(forest, 2; G=2, centering=vertexcentered(D), parity=par)
        hook = boundary_by_coordinates((x, v) -> 0.0)
        push!(configs, ("reflecting walls, D=$D", fs, GhostSchedule(fs, ops), hook))
    end
    # A kinked glue the set is interpolated at (stage A).
    forest = kinked_forest(2)
    fs = kinked_set(forest)
    push!(configs, ("kinked torus, interpolated", fs,
                    GhostSchedule(fs, KINKED_OPS; atlas=KINKED), nothing))
    # The same glue under a mirror, given as a reflecting face and patch by
    # patch (stages A and P at one point).
    for kind in (:mirror, :ownmirror)
        forest = strip_forest(kind; N=8)
        fs = FieldSet(forest, 2; G=3, centering=vertexcentered(2), glue=:interpolate,
                      strip_keywords(Val(kind))...)
        hook = CellBoundary(WithPatch((ξ, p, v, δ) -> 0.0))
        push!(configs, ("kinked strip, $kind", fs, GhostSchedule(fs, KINKED_OPS; atlas=STRIP),
                        hook))
    end
    # A seam's turn and its axis, a vector on the refined quadrant.
    quad, _ = quadrant_and_full(Val(2); rotating=(1, 2), other=:periodic, N=8)
    fs = FieldSet(quad, 4; G=2, centering=vertexcentered(2),
                  rotation=rotwave_rotation(2, (1, 2)))
    push!(configs, ("rotating quadrant, vector", fs, GhostSchedule(fs, ROT_OPS4),
                    boundary_by_coordinates((x, v) -> 0.0)))
    return configs
end

# The pair: the two face-centered members over the refined quadrant.
function unified_pair()
    quad, _ = quadrant_and_full(Val(2); rotating=(1, 2), other=:periodic, N=8)
    layouts = rotating_exchange_layouts(2, :outer)
    a, b = rotating_set(quad, layouts[3]), rotating_set(quad, layouts[4])
    return RotationPair(a, b), (GhostSchedule(a, ROT_OPS4), GhostSchedule(b, ROT_OPS4)),
           boundary_by_coordinates((x, v) -> 0.0)
end

# Each own point of every block with the dimensions along which it lies on
# a reflecting wall plane, through the face kinds.
function map_points(f, fs::FieldSet{T,D}) where {T,D}
    forest = fs.forest
    N = forest.N
    c = staggers(fs)
    for b in 1:nblocks(fs)
        k = blockkey(fs, b)
        walls = ntuple(D) do d
            lo = TreeAMR.wall_direction(forest, k, ntuple(e -> e == d ? -1 : 0, D))[2][d]
            hi = TreeAMR.wall_direction(forest, k, ntuple(e -> e == d ? 1 : 0, D))[2][d]
            (lo == TreeAMR.ReflectingFace, hi == TreeAMR.ReflectingFace)
        end
        for I in CartesianIndices(ntuple(d -> N + c[d], D))
            idx = Tuple(I)
            onwall = [d for d in 1:D if c[d] == 1 &&
                                         ((idx[d] == 1 && walls[d][1]) ||
                                          (idx[d] == N + 1 && walls[d][2]))]
            f(idx, b, onwall)
        end
    end
    return nothing
end

# `unify!` idempotent is what lets the rule be checked with zero tolerance:
# a projection that moved a unified state would make every check fail.
# Before the fix (2026-12-01), stage P projected an odd variable on a
# mirror plane only on the lowest patch's copy where the plane meets a
# glue the set is interpolated at, and stage A then averaged it with the
# other patches' unprojected copies: each `unify!` halved the value there
# instead of zeroing it (found by TreeGeneralizedHarmonic on a thirteen-
# patch ball reduced by a mirror).
@testset "unify! is idempotent, and an odd variable is zero on a mirror plane: $name" for
        (name, fs, sched, hook) in unified_configurations()
    v = unified_random(MersenneTwister(5), statelength(fs))
    a = unify!(copy(v), fs, sched)
    @test isequal(unify!(copy(a), fs, sched), a)
    if fs.parity !== nothing
        # After `unify!` and after a fill, every odd variable is exactly
        # zero on every reflecting wall plane, at every copy.
        scatter!(fs, v)
        fill_ghosts!(fs, sched; boundary=hook)
        w = statevector(fs)
        gather!(w, fs)
        for (x, label) in ((a, "unify!"), (w, "fill"))
            A = statearray(x, fs)
            worst = 0.0
            map_points(fs) do idx, b, onwall
                for v in 1:fs.nvars, d in onwall
                    fs.parity[v][d] === OddParity &&
                        (worst = max(worst, abs(A[idx..., v, b])))
                end
            end
            @test worst == 0
        end
    end
end

# A check that disagreed with `isequal(v, unify!(copy(v)))` would let a
# drifting state pass or a unified one fail; a check that changed `v`
# would not be read-only. Both on random data, which is not unified, and
# on its unified image, which is.
@testset "isunified is isequal(v, unify!(copy(v))) and leaves v as it was: $name" for
        (name, fs, sched, hook) in unified_configurations()
    v = unified_random(MersenneTwister(6), statelength(fs))
    u = unify!(copy(v), fs, sched)
    for x in (v, u)
        saved = copy(x)
        expected = isequal(x, unify!(copy(x), fs, sched))
        @test isunified(x, fs, sched) == expected
        @test isequal(x, saved)
        @test unified_deviation(x, fs, sched) == maximum(abs, x .- unify!(copy(x), fs, sched))
        @test isequal(x, saved)
    end
    @test !isunified(v, fs, sched)
    @test isunified(u, fs, sched)
    @test unified_deviation(u, fs, sched) == 0
    # A sign of zero is told apart, as `isequal` tells it: stage P writes
    # `+0` for an odd variable on a wall plane, and a `-0` there is not
    # unified, by zero.
    if fs.parity !== nothing
        z = copy(u)
        Z = statearray(z, fs)
        found = nothing
        map_points(fs) do idx, b, onwall
            found === nothing && any(d -> fs.parity[2][d] === OddParity, onwall) &&
                (found = (idx, b))
        end
        Z[found[1]..., 2, found[2]] = -0.0
        @test !isunified(z, fs, sched)
        @test unified_deviation(z, fs, sched) == 0
    end
end

@testset "isunified of a RotationPair and of a tuple of sets is isequal's" begin
    pair, scheds, hook = unified_pair()
    sets = (pair.a, pair.b)
    v = unified_random(MersenneTwister(7), statelength(sets))
    u = unify!(copy(v), pair, scheds)
    @test isequal(unify!(copy(u), pair, scheds), u)
    for x in (v, u)
        saved = copy(x)
        @test isunified(x, pair, scheds) == isequal(x, unify!(copy(x), pair, scheds))
        @test isequal(x, saved)
    end
    @test !isunified(v, pair, scheds)
    @test isunified(u, pair, scheds)
    # A member alone is refused, before anything is written.
    w = copy(statearray(u, sets, 1))
    @test_throws "Unify it as a RotationPair" isunified(vec(w), pair.a, scheds[1])
    @test isequal(vec(w), vec(statearray(u, sets, 1)))
    # The tuple form over two independent sets.
    forest = wave_forest(Val(2), 16; roots=4)
    ops = Operators(prolongation=4, restriction=4)
    f1 = FieldSet(forest, 2; G=2, centering=vertexcentered(2))
    f2 = FieldSet(forest, 1; G=(2, 2), centering=facecentered(2, 2))
    ts = (GhostSchedule(f1, ops), UnifySchedule(f2))
    v = unified_random(MersenneTwister(8), statelength((f1, f2)))
    u = unify!(copy(v), (f1, f2), ts)
    @test !isunified(v, (f1, f2), ts)
    @test isunified(u, (f1, f2), ts)
    @test unified_deviation(v, (f1, f2), ts) ==
          maximum(abs, v .- unify!(copy(v), (f1, f2), ts))
end

# The rule itself: a state that starts unified and is advanced by a
# right-hand side ending with `unify!(du, …)` is unified bit for bit after
# every step, with no settling. A right-hand side that left `du`'s copies
# as computed would fail this at the first step on every configuration
# but the uniform brick.
@testset "A state stays unified bit for bit through RK4 steps: $name" for
        (name, fs, sched, hook) in unified_configurations()
    fill_by_coordinates!((x, v) -> sin(1.3 * x[1] + 0.7 * v) * cos(0.9 * x[end]), fs)
    fill_ghosts!(fs, sched; boundary=hook)
    u0 = statevector(fs)
    gather!(u0, fs)
    @test isunified(u0, fs, sched)
    problem = (; fs, sched, hook)
    integ = init(ODEProblem(unified_rhs!, u0, (0.0, 1.0), problem), RK4(); dt=0.1,
                 adaptive=false, save_everystep=false)
    # Exact where every copy of a point is a copy, injection or projection
    # of one value (`unifies_exactly`); to rounding where a coarse copy is
    # the restriction of fine values along a cell-like dimension, since
    # `R(u + dt k)` and `R(u) + dt R(k)` round differently, the difference
    # integrated along and never read (0.4–0.7 ulp of `u` over 40 steps of
    # the face-centered set, measured 2026-12-01).
    steps = 0
    for _ in 1:4
        step!(integ)
        steps += unifies_exactly(fs) ? isunified(integ.u, fs, sched) :
                 unified_deviation(integ.u, fs, sched) <= 4 * eps(maximum(abs, integ.u))
    end
    @test steps == 4
    # The control: the same steps without the `unify!` leave copies apart
    # wherever a copy's stencil is not its primary's, which every
    # configuration here has.
    let
        raw(du, u, p, t) = (scatter!(p.fs, u); fill_ghosts!(p.fs, p.sched; boundary=p.hook);
                            map_blocks!(unified_lap_kernel!, p.fs, statearray(du, p.fs),
                                        p.fs.work, Val(forest_dims(p.fs.forest)), Val(p.fs.G),
                                        p.fs.nvars); nothing)
        integ = init(ODEProblem(raw, u0, (0.0, 1.0), problem), RK4(); dt=0.1,
                     adaptive=false, save_everystep=false)
        step!(integ)
        @test !isunified(integ.u, fs, sched)
    end
end

@testset "A RotationPair's state stays unified bit for bit through RK4 steps" begin
    pair, scheds, hook = unified_pair()
    sets = (pair.a, pair.b)
    for (i, fs) in enumerate(sets)
        fill_by_coordinates!((x, v) -> sin(1.3 * x[1] + 0.7 * v + i) * cos(0.9 * x[2]), fs)
    end
    fill_ghosts!(pair, scheds; boundary=hook)
    u0 = statevector(sets)
    gather!(u0, sets)
    @test isunified(u0, pair, scheds)
    integ = init(ODEProblem(unified_pair_rhs!, u0, (0.0, 1.0), (; pair, scheds, hook)),
                 RK4(); dt=0.1, adaptive=false, save_everystep=false)
    # Face-centered members: to rounding, as above.
    steps = 0
    for _ in 1:4
        step!(integ)
        steps += unified_deviation(integ.u, pair, scheds) <= 4 * eps(maximum(abs, integ.u))
    end
    @test steps == 4
end

# The entry points that leave data for a `gather!`: the initial-data cycle
# ends with a fill, and the regrid recipe (rebuild, fill, gather) gives a
# unified state; a `gather!` straight after `fill_by_coordinates!` does
# not, where a point's copies are at different positions (a periodic
# wrap) or a wall projects.
@testset "adapt_to_initial_data! and the regrid recipe leave a unified state" begin
    for D in 1:3
        forest = Forest(ntuple(_ -> 4, D); N=8, periodic=ntuple(_ -> true, D),
                        extents=ntuple(_ -> (0.0, 1.0), D))
        fs = FieldSet(forest, 2; G=2, centering=vertexcentered(D))
        ops = Operators(prolongation=4, restriction=4)
        # Over a tuple, not `1:D`: `f` runs in a kernel (M18).
        f(x, v) = exp(-20 * sum(ntuple(d -> (x[d] - 0.5)^2, Val(length(x))))) +
                  v * sin(2π * x[1])
        raw = (fill_by_coordinates!(f, fs); u = statevector(fs); gather!(u, fs); u)
        @test !isunified(raw, fs, GhostSchedule(fs, ops))
        flag(b, k) = level(k) == 0 &&
                     all(d -> abs(sum(block_extent(forest, k)[d]) / 2 - 0.5) < 0.3, 1:D) ?
                     Refine : Keep
        sched, _, _ = adapt_to_initial_data!(fs, ops; initial=f, flag=flag)
        @test maxlevel(forest) == 1
        u = statevector(fs)
        gather!(u, fs)
        @test isunified(u, fs, sched)
        # A regrid: refine the low corner block, coarsen nothing.
        flags = [k == forest.leaves[1] && level(k) == 0 ? Refine : Keep
                 for k in forest.leaves]
        scatter!(fs, u)
        @test regrid!(forest, fs => sched; flags=flags)
        sched = GhostSchedule(fs, ops)
        fill_ghosts!(fs, sched)
        u = statevector(fs)
        gather!(u, fs)
        @test isunified(u, fs, sched)
    end
end
