# The reference step of time subcycling on two clocks (`subcycle.jl`;
# FD1 of M27, SUBCYCLING-FD.md): the wave equation on a periodic box
# whose central blocks take two steps of `H/2` for the others' one of
# `H`, both calculations on the whole mesh and each point's kept at the
# end.
#
# What is under test is the method and the reference itself, which a step
# on part of the mesh is later compared with: that it is global stepping
# where there is one clock, that a shared point keeps the calculation the
# rule says, that it is of fourth order in time on a fixed mesh and loses
# no spatial order under joint refinement, with the change of clock on a
# coarse-fine face and on a uniform mesh, and that every synchronized
# state is unified. `u` and `v` are judged separately, in the maximum
# norm: an L2 norm would dilute an error confined to the change of clock,
# and `v` is the one that a wrong neighbor's value reaches first.
# `TREEAMR_SHOW_ERRORS=1` prints the measured errors and rates.

# Global stepping as a step function for `evolve`: the fast calculation
# everywhere, which is two steps of `H/2`.
global_step(c, u, t, H) = fast_candidate(c.f!, u, c.p, t, H, c.tab)

# The negative control for accuracy: a fast calculation that holds the
# slow points at their values of the start of the slow step, as if the
# slow side had not moved, instead of evolving them alongside.
struct FrozenSlow{F,P,A}
    f!::F
    p::P
    keepfast::A
end

function frozen_rhs!(du, u, q, t)
    q.f!(du, u, q.p, t)
    statearray(du, q.p.fs) .*= q.keepfast
    return nothing
end

frozen_step(c, u, t, H) =
    two_clock_step(slow_candidate,
                   (f!, u, p, t, H, tab) ->
                       fast_candidate(frozen_rhs!, u, FrozenSlow(f!, p, c.keepfast),
                                      t, H, tab),
                   c, u, t, H)

# The primaries of a set as an array indexed as `retained_fast` returns.
function primaries(fs::FieldSet{T,D}) where {T,D}
    mask = primary_mask(fs)
    return [isprimary(mask, Tuple(I)..., b)
            for I in CartesianIndices(ntuple(_ -> fs.forest.N + 1, D)), _ in 1:1,
                b in 1:nblocks(fs)]
end

# A clock per own point: that of the block it is stored on.
own_clock(fs::FieldSet{T,D}, fast) where {T,D} =
    [fast[b] for _ in CartesianIndices(ntuple(_ -> fs.forest.N + 1, D)), _ in 1:1,
         b in 1:nblocks(fs)]

vertex_set(forest) =
    FieldSet(forest, 1; G=1, centering=vertexcentered(length(forest.roots)))

@testset "One explicit tableau is as good as its order conditions" begin
    # Guards the tableaus' literals, which every other testset trusts, and
    # the refusals of what `rk_step` would silently compute wrongly: an
    # implicit entry it never reads, an abscissa that is not its row's
    # sum.
    for (tab, order) in ((RK4_TABLEAU, 4), (RK38_TABLEAU, 4), (SSPRK33_TABLEAU, 3))
        A, b, c = tab.A, tab.b, tab.c
        @test sum(b .* c) == 1//2
        @test sum(b .* c .^ 2) == 1//3
        @test sum(b .* (A * c)) == 1//6
        order == 4 || continue
        @test sum(b .* c .^ 3) == 1//4
        @test sum(b .* c .* (A * c)) == 1//8
        @test sum(b .* (A * c .^ 2)) == 1//12
        @test sum(b .* (A * (A * c))) == 1//24
    end
    @test_throws "implicit" ExplicitTableau([1//2;;], [1], [1//2])
    @test_throws "inconsistent" ExplicitTableau([0 0; 1 0], [1//2, 1//2], [0, 1//2])
end

@testset "The fourth-order Laplacian refuses one ghost plane" begin
    # Its kernel is `@inbounds` and reads two points either side: with
    # `G = 1` it would read another variable's values and stay in bounds
    # of the array.
    forest, _ = clock_forest(Val(1), 8; refined=false, region=central_box)
    fs = FieldSet(forest, 2; G=1, centering=vertexcentered(1))
    p = WaveProblem(fs, GhostSchedule(fs, Operators(prolongation=4, restriction=4)))
    u = zeros(statelength(fs))
    @test_throws "G >= 2" wave_rhs4!(similar(u), u, p, 0.0)
end

@testset "A point keeps the fast calculation where any block holding it is fast, in 1D by hand" begin
    # Guards the reference's own selection, against masks written out: the
    # blocks beside the fast ones keep `F` on the shared plane and nowhere
    # else, through the periodic wrap too, and not across an outer face.
    N = 4
    slow, fast = fill(false, N + 1), fill(true, N + 1)
    low, high = [true; fill(false, N)], [fill(false, N); true]
    expect(columns...) = reshape(reduce(hcat, columns), N + 1, 1, :)

    for refined in (false, true)
        forest, clocks = clock_forest(Val(1), N; refined=refined, region=central_box)
        middle = fill(fast, refined ? 4 : 2)
        @test retained_fast(vertex_set(forest), clocks) == expect(high, middle..., low)
    end
    # The first root alone: its low plane is the last block's high one.
    forest, clocks = clock_forest(Val(1), N; refined=false, region=x -> x[1] < 0.25)
    @test retained_fast(vertex_set(forest), clocks) == expect(fast, low, slow, high)
    outer = Forest((4,); N=N, extents=((0.0, 1.0),))
    @test retained_fast(vertex_set(outer), clocks) == expect(fast, low, slow, slow)
end

@tier_each (D == 3 ? :gate : :quick) @testset "Copies agree on their clock, and a primary on a slow block keeps the fast one: D=$D" for D in 1:3
    # The failure mode is asking the block that holds the primary, which
    # is right wherever levels decide and wrong on a uniform mesh, where
    # the primary of a shared point is chosen by position and can be the
    # slow block's. The closed fast box is counted: `(2N + 1)^D` points,
    # `(4N + 1)^D` where refined, one primary each.
    N = 4
    for refined in (false, true)
        forest, fast = clock_forest(Val(D), N; refined=refined, region=central_box)
        fs = vertex_set(forest)
        schedule = GhostSchedule(fs, Operators(prolongation=4, restriction=4))
        keep = retained_fast(fs, fast)
        primary, own = primaries(fs), own_clock(fs, fast)
        @test isunified(vec(Float64.(keep)), fs, schedule)
        @test count(keep .& primary) == ((refined ? 4N : 2N) + 1)^D
        # What the primary's block says: `unify!` carries it to the copies.
        byprimary = statearray(unify!(vec(Float64.(own)), fs, schedule), fs) .== 1
        onslow = count(keep .& primary .& .!own)
        if refined
            @test onslow == 0 && byprimary == keep
        else
            @test onslow == (2N + 1)^D - (2N)^D
            @test count(byprimary .& primary) == (2N)^D
        end
    end
end

@tier_each (D == 3 ? :gate : :quick) @testset "The plan keeps the fast calculation where the reference does: D=$D" for D in 1:3
    # Two independent answers to one question: the plan reads who holds a
    # copy off stage 0's transfers, the reference off the points' integer
    # places. A plan that keeps the wrong calculation at a few points is
    # still of the right order, so only a comparison of the masks sees it.
    for refined in (false, true), region in (central_box, central_ell),
        periodic in (true, false)
        forest = Forest(ntuple(_ -> 4, D); N=4, periodic=ntuple(_ -> periodic, D),
                        extents=ntuple(_ -> (0.0, 1.0), D))
        inside(k) = region(ntuple(d -> sum(block_extent(forest, k)[d]) / 2, D))
        refined && refine!(forest, filter(inside, forest.leaves))
        # Beside the region, blocks on the domain's edge, so that a shared
        # point's copies meet through the periodic wrap too.
        isfast(k) = inside(k) || all(e -> first(e) == 0, block_extent(forest, k))
        fs = vertex_set(forest)
        schedule = GhostSchedule(fs, Operators(prolongation=4, restriction=4))
        plan = SubcyclePlan(fs, schedule, BlockClocks(forest; fast=isfast);
                            tableau=RK4_TABLEAU, reach=1)
        keep = retained_fast(fs, isfast.(forest.leaves)) .& primaries(fs)
        planned = [isprimary(plan.retained, Tuple(I)..., b)
                   for I in CartesianIndices(ntuple(_ -> 5, D)), _ in 1:1,
                       b in 1:nblocks(fs)]
        @test planned == keep
        @test length(plan.fast) == count(keep)
        @test length(plan.slow) == count(primaries(fs) .& .!keep)
    end
end

@tier_each (D == 3 ? :gate : :quick) @testset "The step keeps F or C whole, also where the primary's block is slow: D=$D" for D in 1:3
    # A step that mixes the two (`u` of one calculation and `v` of the
    # other), or that reads the choice off the wrong copy, is still of the
    # right order, so no convergence test sees it. Every copy is compared
    # bit for bit, on the uniform mesh, whose primaries are on both sides.
    N = D == 3 ? 4 : 8
    forest, fast = clock_forest(Val(D), N; refined=false, region=central_box)
    c = forced_clocks(forest, fast; order=4)
    fs, schedule = c.p.fs, c.p.schedule
    u = unified_state(packet_exact(ntuple(_ -> 1, D), 1.0, 0.1, 0.0), fs, schedule)
    t, H = 0.3, 0.5 / 4N
    C = slow_candidate(c.f!, u, c.p, t, H, c.tab)
    F = fast_candidate(c.f!, u, c.p, t, H, c.tab)
    before = copy(u)
    w = reference_step(c, u, t, H)
    @test u == before
    expected = ifelse.(c.keepfast, statearray(F, fs), statearray(C, fs))
    @test statearray(w, fs) == expected
    # The selection is unified already: `C`, `F` and the choice are.
    @test isunified(vec(expected), fs, schedule)
    @test isunified(w, fs, schedule)
    # The points at stake: `F` and `C` differ there, in both variables,
    # and the choice by the primary's block would have kept `C`.
    own = own_clock(fs, fast)
    stake = c.keepfast .& primaries(fs) .& .!own
    @test count(stake) == (2N + 1)^D - (2N)^D
    @test all(>(0), variable_maxima(F .- C, fs, stake))
    @test variable_maxima(w .- F, fs, stake) == (0, 0)
    byblock = ifelse.(own, statearray(F, fs), statearray(C, fs))
    @test !isunified(vec(byblock), fs, schedule)
    @test variable_maxima(unify!(vec(byblock), fs, schedule) .- C, fs, stake) == (0, 0)
end

@testset "Each stage's right-hand side gets its own time" begin
    # The abscissae of the fast calculation are the half steps', not the
    # slow step's. A wrong one is invisible in an autonomous equation.
    # Dyadic `t` and `H`, so that the times are exact.
    forest, fast = clock_forest(Val(1), 8; refined=true, region=central_box)
    w = wave_clocks(forest, fast; order=2)
    times = Float64[]
    recorded!(du, u, p, t) = (push!(times, t); w.f!(du, u, p, t))
    c = TwoClocks(recorded!, w.p, fast)
    u = unified_state(packet_exact((1,), 1.0, 0.0, 0.0), w.p.fs, w.p.schedule)
    reference_step(c, u, 3.0, 2.0^-6)
    @test (times .- 3.0) .* 2^6 == [0, 1//2, 1//2, 1,                # C
                                    0, 1//4, 1//4, 1//2,             # F, first half
                                    1//2, 3//4, 3//4, 1]             # F, second half
    empty!(times)
    reference_step(TwoClocks(recorded!, w.p, fast, SSPRK33_TABLEAU), u, 3.0, 2.0^-6)
    @test (times .- 3.0) .* 2^6 == [0, 1, 1//2, 0, 1//2, 1//4, 1//2, 1, 3//4]
end

@testset "One clock is global stepping: D=$D, refined=$refined" for D in (1, 2),
                                                                    refined in (false, true)
    # With every block fast the slow step must be two global RK4 steps,
    # with every block slow one. Against the same stage arithmetic that is
    # bit for bit; against OrdinaryDiffEq's RK4, which shares none of it,
    # to roundoff, which the Laplacian's `1/h²` amplifies in `v`. The
    # source depends on time, so the stages' times are compared too, and
    # `t` and `H` are dyadic, so that they are the same bits whether formed
    # from the slow step or from its halves.
    forest, _ = clock_forest(Val(D), 8; refined=refined, region=central_box)
    n = nleaves(forest)
    t, H = 0.25, 0.5 / 32
    for (fast, nsteps) in ((trues(n), 2), (falses(n), 1))
        c = forced_clocks(forest, collect(Bool, fast); order=4)
        fs, schedule = c.p.fs, c.p.schedule
        u = unified_state(packet_exact(ntuple(_ -> 1, D), 1.0, 0.1, 0.0), fs, schedule)
        w = reference_step(c, u, t, H)
        h = H / nsteps
        same = u
        for i in 0:(nsteps - 1)
            same = rk_step(c.f!, same, c.p, t + i * h, h, c.tab)
        end
        @test w == same
        ode = solve(ODEProblem(c.f!, u, (t, t + H), c.p), RK4(); dt=h, adaptive=false,
                    save_everystep=false).u[end]
        d = variable_maxima(w .- ode, fs) ./ variable_maxima(ode, fs)
        showerrors() && println("one clock, D=$D refined=$refined, $nsteps global: $d")
        @test all(<(1e-13), d)
        # It is not equality of anything with anything: a step moves far more.
        @test all(>(1e-3), variable_maxima(w .- u, fs))
    end
end

# The rates of a study: `errs` holds a tuple of errors per resolution,
# and the result a vector of rates per error.
column_rates(errs) = [halving_rates(getindex.(errs, i)) for i in eachindex(first(errs))]

# The errors in time of `step` on one mesh after `t1`, for each number of
# steps in `counts`: the maxima of `u` and `v` over the points that keep
# the slow calculation, then over those that keep the fast, so that the
# slow side's larger error hides nothing on the other. Asserts that every
# synchronized state is unified.
function time_errors(step, c, u0, reference, t1, counts)
    fs, schedule = c.p.fs, c.p.schedule
    return map(counts) do n
        unified = Ref(0)
        w = evolve(step, c, u0, 0.0, t1, n;
                   check=w -> (unified[] += isunified(w, fs, schedule)))
        @test unified[] == n
        e = w .- reference
        (variable_maxima(e, fs, .!c.keepfast)..., variable_maxima(e, fs, c.keepfast)...)
    end
end

# A forced wave on two clocks, its initial state, and the accurate
# solution of its semidiscrete equations at `t1`, by another integrator
# at an eighth of the fast calculation's smallest step below, so with an
# error 4096 times smaller than its.
function time_study(::Val{D}; order, refined, tab=RK4_TABLEAU) where {D}
    N = D == 1 ? 16 : 8
    forest, fast = clock_forest(Val(D), N; refined=refined,
                                region=D == 1 ? central_box : central_ell)
    c = forced_clocks(forest, fast; order=order, tab=tab)
    u0 = unified_state(packet_exact(ntuple(_ -> 1, D), 1.0, 0.1, 0.0), c.p.fs,
                       c.p.schedule)
    t1 = 8 * 0.8 / (4N)
    reference = solve(ODEProblem(c.f!, u0, (0.0, t1), c.p), RK4();
                      dt=t1 / (16 * maximum(TIME_COUNTS)), adaptive=false,
                      save_everystep=false).u[end]
    return c, u0, reference, t1
end

# Slow steps to `t1`: `H` is 0.2, 0.1 and 0.05 of the slow spacing. At 0.4
# the 2D error of `u` on the fast points is not yet in its asymptotic
# range (rates 3.77, 3.90, 3.95, 3.98 from there on).
const TIME_COUNTS = (32, 64, 128)

@tier_each (order == 2 ? :gate : :quick) @testset "Fourth order in time on a fixed mesh: D=$D, Laplacian of order $order, refined=$refined" for
        D in (1, 2), order in (2, 4), refined in (true, false)
    # The claim that matters most, freed of the spatial error: as `H → 0`
    # on one mesh the step converges to the solution of the same
    # semidiscrete equations at the tableau's order, on either side of the
    # change of clock. The failure mode is an overlap that hands a stage a
    # neighbor's value of the wrong time or order, which costs one or more
    # orders at the change of clock. The control holds the slow side still
    # during the fast steps, and drops to first order.
    c, u0, reference, t1 = time_study(Val(D); order=order, refined=refined)
    errs = time_errors(reference_step, c, u0, reference, t1, TIME_COUNTS)
    rates = column_rates(errs)
    frozen = time_errors(frozen_step, c, u0, reference, t1, TIME_COUNTS[2:3])
    showerrors() && println("in time, D=$D order=$order refined=$refined: slow u, slow v, ",
                    "fast u, fast v\n  errors $errs\n  rates $rates\n  frozen $frozen ",
                    column_rates(frozen))
    @test all(r -> all(≈(4; atol=0.15), r), rates)
    @test all(r -> all(<(1.2), r), column_rates(frozen))
    @test all(frozen[end] .> 1e4 .* errs[end])
end

@testset "The order in time is the tableau's: $name" for (name, tab, order) in
        (("Kutta's 3/8 rule", RK38_TABLEAU, 4), ("SSPRK33", SSPRK33_TABLEAU, 3))
    # Guards a step that is right for the classical method only, whose
    # stages each read one earlier derivative: these read several.
    c, u0, reference, t1 = time_study(Val(1); order=4, refined=true, tab=tab)
    rates = column_rates(time_errors(reference_step, c, u0, reference, t1, TIME_COUNTS))
    showerrors() && println("$name: rates $rates")
    @test all(r -> all(≈(order; atol=0.15), r), rates)
end

@tier_each (D == 2 && order == 2 ? :gate : :quick) @testset "Joint refinement keeps the Laplacian's order: D=$D, order $order, refined=$refined" for
        D in (1, 2), order in (2, 4), refined in (true, false)
    # `h` and `H` halve together, so an order lost at the change of clock
    # is the study's order. Both ways across it: in 1D a packet that
    # starts on the slow side and ends on the fast one, then the reverse;
    # in 2D a wave along the diagonal and its opposite over an L of fast
    # blocks, whose corners it meets in the two orders. On the uniform
    # mesh the change of clock is all there is to see. The error stays
    # near global stepping's, where a weak reflection off the change of
    # clock would add to it without changing the rate.
    Ns = D == 1 ? (16, 32, 64) : (8, 16, 32)
    ways = D == 1 ? (((1,), 0.0), ((1,), 0.5)) : (((1, 1), 0.1), ((-1, -1), 0.1))
    for (n, s0) in ways
        study(N; kw...) = packet_errors(Val(D), N; order=order, refined=refined, n=n,
                                        s0=s0, κ=(D == 1 ? 2.0 : 1.0),
                                        t_end=(D == 1 ? 0.5 : 0.55),
                                        region=(D == 1 ? central_box : central_ell), kw...)
        rs = [study(N) for N in Ns]
        @test all(r.unified for r in rs)
        errs = [(r.u, r.v) for r in rs]
        rates = column_rates(errs)
        whole = study(last(Ns); step=global_step)
        ratio = last(errs) ./ (whole.u, whole.v)
        showerrors() && println("jointly, D=$D order=$order refined=$refined n=$n s0=$s0: u, v\n",
                        "  errors $errs\n  rates $rates\n  over global $ratio")
        @test all(r -> all(≈(order; atol=0.15), r), rates)
        @test all(<(order == 2 ? 1.01 : 1.5), ratio)
    end
end

@testset "A slow side held still loses convergence under joint refinement" begin
    # The control of the testset above: its numbers can fail. With the
    # slow points frozen during the fast steps the error does not shrink
    # at all, on the refined mesh and on the uniform one: a neighbor late
    # by `O(H)` puts an error `O(H/h²)` into the Laplacian beside the
    # change of clock, in as many steps as there are.
    for refined in (true, false)
        rs = [packet_errors(Val(1), N; order=4, refined=refined, n=(1,), s0=0.0, κ=2.0,
                            t_end=0.5, step=frozen_step) for N in (16, 32, 64)]
        errs = [(r.u, r.v) for r in rs]
        rates = column_rates(errs)
        showerrors() && println("jointly, frozen, refined=$refined: errors $errs ",
                                "rates $rates")
        @test all(r -> all(<(0.5), r), rates)
        @test all(>(0.01), last(errs))
    end
end
