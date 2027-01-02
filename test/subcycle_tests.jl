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
#
# The second half holds the step that computes each stage on part of the
# mesh only, against this reference. One file, so that the two share what
# they compile, which is nearly all of the time they take; for the same
# reason the quick tier runs the 2D cases, whose code the package image has
# a part of, and the gate tier those in 1D and 3D.

using Random: Xoshiro

# Global stepping as a step function for `evolve`: the fast calculation
# everywhere, which is two steps of `H/2`.
global_step(c, u, t, H) = fast_candidate(c.f!, u, c.p, t, H, c.tab)

# The negative control for accuracy: a fast calculation that holds the
# slow points at their values of the start of the slow step, as if the
# slow side had not moved, instead of evolving them alongside.
struct FrozenSlow
    f!::Any
    p::Any
    keepfast::Any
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
    forest, _ = clock_forest(Val(2), 8; refined=false, region=central_box)
    fs = FieldSet(forest, 2; G=1, centering=vertexcentered(2))
    p = WaveProblem(fs, GhostSchedule(fs, Operators(prolongation=4, restriction=4)))
    u = zeros(statelength(fs))
    @test_throws "G >= 2" clocked_wave4!(similar(u), u, p, 0.0)
end

@tier :gate @testset "A point keeps the fast calculation where any block holding it is fast, in 1D by hand" begin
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

@tier_each (D == 2 ? :quick : :gate) @testset "Copies agree on their clock, and a primary on a slow block keeps the fast one: D=$D" for D in 1:3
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

@tier :gate @testset "The plan keeps the fast calculation where the reference does: D=$D" for D in 1:3
    # (In the quick tier the partial step's comparison with the reference
    # needs the two to agree.)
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

@tier_each (D == 2 ? :quick : :gate) @testset "The step keeps F or C whole, also where the primary's block is slow: D=$D" for D in 1:3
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
    forest, fast = clock_forest(Val(2), 8; refined=true, region=central_box)
    w = wave_clocks(forest, fast; order=2)
    times = Float64[]
    recorded!(du, u, p, t) = (push!(times, t); w.f!(du, u, p, t))
    c = TwoClocks(recorded!, w.p, fast)
    u = unified_state(packet_exact((1, 1), 1.0, 0.0, 0.0), w.p.fs, w.p.schedule)
    reference_step(c, u, 3.0, 2.0^-6)
    @test (times .- 3.0) .* 2^6 == [0, 1//2, 1//2, 1,                # C
                                    0, 1//4, 1//4, 1//2,             # F, first half
                                    1//2, 3//4, 3//4, 1]             # F, second half
    empty!(times)
    reference_step(TwoClocks(recorded!, w.p, fast, SSPRK33_TABLEAU), u, 3.0, 2.0^-6)
    @test (times .- 3.0) .* 2^6 == [0, 1, 1//2, 0, 1//2, 1//4, 1//2, 1, 3//4]
end

@tier_each (D == 2 ? :quick : :gate) @testset "One clock is global stepping: D=$D, refined=$refined" for D in (1, 2),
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

@tier_each (D == 2 && order == 4 ? :quick : :gate) @testset "Fourth order in time on a fixed mesh: D=$D, Laplacian of order $order, refined=$refined" for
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

@tier_each (order == 3 ? :quick : :gate) @testset "The order in time is the tableau's: $name" for (name, tab, order) in
        (("Kutta's 3/8 rule", RK38_TABLEAU, 4), ("SSPRK33", SSPRK33_TABLEAU, 3))
    # Guards a step that is right for the classical method only, whose
    # stages each read one earlier derivative: these read several.
    c, u0, reference, t1 = time_study(Val(2); order=4, refined=true, tab=tab)
    rates = column_rates(time_errors(reference_step, c, u0, reference, t1, TIME_COUNTS))
    showerrors() && println("$name: rates $rates")
    @test all(r -> all(≈(order; atol=0.15), r), rates)
end

@tier :gate @testset "Joint refinement keeps the Laplacian's order: D=$D, order $order, refined=$refined" for
        D in (1, 2), order in (2, 4), refined in (true, false)
    # (The quick tier runs it with the step on parts of the mesh, whose
    # errors are the same, below.)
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

@tier :gate @testset "A slow side held still loses convergence under joint refinement: D=$D" for D in 1:2
    # The control of the testset above: its numbers can fail. With the
    # slow points frozen during the fast steps the error does not shrink
    # at all, on the refined mesh and on the uniform one: a neighbor late
    # by `O(H)` puts an error `O(H/h²)` into the Laplacian beside the
    # change of clock, in as many steps as there are.
    for refined in (true, false)
        rs = [packet_errors(Val(D), N; order=4, refined=refined, n=ntuple(_ -> 1, D),
                            s0=(D == 1 ? 0.0 : 0.1), κ=(D == 1 ? 2.0 : 1.0),
                            t_end=(D == 1 ? 0.5 : 0.55), step=frozen_step)
              for N in (D == 1 ? (16, 32, 64) : (8, 16, 32))]
        errs = [(r.u, r.v) for r in rs]
        rates = column_rates(errs)
        showerrors() && println("jointly, frozen, refined=$refined: errors $errs ",
                                "rates $rates")
        @test all(r -> all(<(0.5), r), rates)
        @test all(>(0.01), last(errs))
    end
end

# --- The step on parts of the mesh -------------------------------------------
#
# `partial_step`, which computes each stage only where its plan says, through
# the functions of `src/points.jl`. What it must give is `reference_step`,
# which shares with it the right-hand side's kernel and the order of the
# additions. The two agree bit for bit on the laptop; the tests ask for
# roundoff, since a box and a whole block have different workgroups ("The CPU
# backend" in CODE.md). They run with poisoning on: whatever the plan says is
# not read is `NaN`, so a point left out cannot pass as a plausible number.

# The face kinds with the hook each is run with.
const PARTIAL_FACES = ((:periodic, nothing, nothing), (:reflecting, nothing, nothing),
                       (:outflow, nothing, nothing), (:outer, moving_hook, nothing),
                       (:outer, wall_hook, WALL_RATE), (:outer, relative_hook, nothing),
                       (:mixed, moving_hook, nothing))

@testset "A step on part of the mesh is the reference's" begin
    # A stage that misses a point, takes a ghost of an earlier stage, or is
    # handed the wrong time gives a number that is only slightly off. Each
    # face kind fills its ghosts by another path (transfers through the wrap,
    # mirrored ones, one-sided ones, the hook after phase 1, before stage 0 at
    # a prescribed wall, after a prolongation in the relative form), and each
    # is cut down on its own. The four meshes: one refined region, three
    # levels, the change of clock a block away from the change of spacing, and
    # none of spacing at all.
    @tier_each (D == 2 && order == 4 ? :quick : :gate) @testset "every kind of face: D=$D, Laplacian of order $order" for
            D in 1:3, order in (2, 4)
        for (kind, hook, rate) in PARTIAL_FACES, name in (:box, :levels, :apart, :uniform)
            check_partial_step(D, name, kind; hook=hook, rate=rate, order=order,
                               N=D == 3 ? 4 : 8)
        end
    end
end

@testset "The step holds six state vectors with RK4, for any tableau what it needs" begin
    # A tableau whose stages read several derivatives needs them kept, and
    # one kept too short a time is overwritten by a finite number that
    # poisoning does not see. Six for RK4 is the design's claim. The last
    # two begin their result at the second stage, and have no stage of the
    # first fast step but the shared one.
    for (tab, vectors) in ((RK4_TABLEAU, 6), (SSPRK33_TABLEAU, 6), (RK38_TABLEAU, 7),
                           (MIDPOINT_TABLEAU, 6), (EULER_TABLEAU, 4)),
        name in (:levels, :apart, :uniform)
        @test statevectors(check_partial_step(2, name, :mixed; tab=tab,
                                              hook=moving_hook)) == vectors
    end
end

# A right-hand side given the wrong time, the start of the slow step's.
struct LateRHS{F}
    f!::F
    t::Float64
end
(f::LateRHS)(du, u, p, t, on=nothing) = f.f!(du, u, p, f.t, on)

@testset "Poisoning finds a reach declared too small, and times matter" begin
    # The controls of the comparisons above. With the reach one too small a
    # stage reads points no transfer filled; without poisoning the result is
    # finite and wrong, which is what makes the option worth having. And a
    # stage given another time than its own is seen.
    forest, fast = clock_case(2, :box; N=8, clock_faces(2, :outer)...)
    c = forced_clocks(forest, fast.(forest.leaves); order=4, hook=moving_hook)
    fs, schedule = c.p.fs, c.p.schedule
    u = unified_state((x, v) -> v + sinpi(2 * x[1] + 0.3), fs, schedule)
    t, H = 0.3, 0.4 * spacing(forest, 0)
    w = reference_step(c, u, t, H)
    step(c; kw...) = partial_step(PartialClocks(c, fast; kw...), u, t, H)
    n = count(isnan, statearray(step(c; reach=1, poison=true), fs) .* primaries(fs))
    showerrors() && println("reach one too small: $n of $(length(u)) values NaN")
    @test n > 0
    off = step(c; reach=1)
    @test !any(isnan, off) && maximum(abs, off .- w) > 1e-6
    @test step(c; reach=2) == step(c; reach=2, poison=true)
    late = step(TwoClocks(LateRHS(c.f!, t), c.p, c.keepfast, c.tab); reach=2)
    @test maximum(abs, late .- w) > 1e-6
end

@testset "One clock is global stepping on parts of the mesh too" begin
    # Every stage is then the whole mesh, launched as an ordinary right-hand
    # side: two steps of `H/2` where every block is fast, one of `H` where
    # none is, against the stage arithmetic of the reference alone.
    forest, _ = clock_case(2, :box; N=8, clock_faces(2, :mixed)...)
    parity = [EvenParity, (OddParity, EvenParity)]
    # Without a second calculation to share the first derivative, and without
    # its result, four vectors do.
    for (isfast, nsteps) in ((true, 2), (false, 1))
        c = forced_clocks(forest, fill(isfast, nleaves(forest)); order=4, hook=moving_hook,
                          parity=parity)
        p = PartialClocks(c, _ -> isfast; reach=2, poison=true)
        fs, schedule = c.p.fs, c.p.schedule
        u = unified_state((x, v) -> v + sinpi(2 * x[1] + 0.3), fs, schedule)
        t, H = 0.25, 2.0^-7
        w = partial_step(p, u, t, H)
        for i in 0:(nsteps - 1)
            u = rk_step(c.f!, u, c.p, t + i * H / nsteps, H / nsteps, c.tab)
        end
        @test w == unify!(u, fs, schedule)
        @test statevectors(p) == 4
    end
end

@tier_each (D == 2 && refined ? :quick : :gate) @testset "Many steps on parts of the mesh keep the rates: D=$D, refined=$refined" for
        D in 1:2, refined in (true, false)
    # An error at the change of clock too small for the comparison of two
    # steps would add up over a run. The fourth-order Laplacian, whose
    # spatial error hides least, at the reference's resolutions.
    Ns = D == 1 ? (16, 32, 64) : (8, 16, 32)
    region = D == 1 ? central_box : central_ell
    study = Base.inferencebarrier(packet_errors)
    rs = [study(Val(D), N; order=4, refined=refined, n=ntuple(_ -> 1, D), s0=0.1,
                κ=(D == 1 ? 2.0 : 1.0), t_end=(D == 1 ? 0.5 : 0.55), region=region,
                step=partial_step,
                prepare=(c, fast, reach) -> PartialClocks(c, fast; reach=reach)) for N in Ns]
    @test all(r.unified for r in rs)
    rates = column_rates([(r.u, r.v) for r in rs])
    showerrors() && println("partial, many steps, D=$D refined=$refined: ",
                            "$([(r.u, r.v) for r in rs]) rates $rates")
    @test all(r -> all(≈(4; atol=0.15), r), rates)
end

# The derivative at the points of a row, `W` of them from one launch index as
# a right-hand side in SIMD lanes evaluates them: only the index that leads a
# group works, the last group of a row overlaps the one before, and a row
# shorter than a group goes point by point.
@kernel function grouped_kernel!(at, du, @Const(work), ::Val{D}, ::Val{G},
                                 ::Val{W}) where {D,G,W}
    J = @index(Global, NTuple)
    I, row = own_index(at, J), own_row(at, J, size(du, 1))
    i, n = I[1] - first(row), length(row)
    width = n < W ? 1 : i <= n - W && i % W == 0 || i == n - W ? W : 0
    for l in 0:(width - 1)
        p = Base.setindex(I, I[1] + l, 1)
        c = ntuple(d -> p[d] + G[d], Val(D))
        @inbounds du[ntuple(d -> p[d], Val(D))..., 1, p[D + 1]] =
            2 * work[c..., 1, p[D + 1]]
    end
end

@testset "The operations on a stage's points" begin
    forest, fast = clock_case(2, :box; N=8, clock_faces(2, :periodic)...)
    fs, s = clock_set(forest, 2, 4)
    clocks = BlockClocks(forest; fast=fast)
    plan = SubcyclePlan(fs, s, clocks; tableau=RK4_TABLEAU, reach=2)
    w = plan.stages[end]
    # Which own points a set holds, as a state.
    function members(points)
        a = statearray(zeros(statelength(fs)), fs)
        for batch in points.batches, (b, o) in zip(batch.blocks, batch.firsts)
            a[ntuple(d -> o[d] .+ (0:(batch.boxlen[d] - 1)), ndims(a) - 2)..., :, b] .= 1
        end
        return vec(a)
    end
    x, k1, k2 = (sin.(q .* (1:statelength(fs))) for q in (1.3, 0.7, 2.1))

    # A combination that wrote outside its points would overwrite the other
    # calculation's result, in the vector they share.
    @testset "A combination writes its points and no others" begin
        for (on, points) in ((plan.slow, plan.slow), (w, w.evaluate), (w.value, w.value))
            y, on_ = fill(-5.0, length(x)), members(points) .== 1
            @test 0 < count(on_) < length(x)
            combine_points!(y, fs, on, x, (0.5, k1), (-2, k2))
            @test y == ifelse.(on_, (x .+ 0.5 .* k1) .+ -2.0 .* k2, -5.0)
            combine_points!(y, fs, on, y, (3, k1))       # in place
            @test y == ifelse.(on_, ((x .+ 0.5 .* k1) .+ -2.0 .* k2) .+ 3.0 .* k1, -5.0)
            combine_points!(y, fs, on, k2)               # a copy
            @test y == ifelse.(on_, k2, -5.0)
        end
        @test combine_points!(similar(x), fs, nothing, x, (0.5, k1)) == x .+ 0.5 .* k1
    end

    # Values outside `value` are stale or `NaN` in a stage's state, and must
    # not reach the working array.
    @testset "A stage's scatter copies the values it needs" begin
        fill!(fs.work, NaN)
        scatter!(fs, x, w)
        @test isequal(gather!(similar(x), fs), ifelse.(members(w.value) .== 1, x, NaN))
        @test unify!(copy(x), fs, s, w) == x             # a stage unifies nothing
        @test unify!(copy(x), fs, s, nothing) == unify!(copy(x), fs, s)
    end

    # A right-hand side in lanes takes groups of points, and a box begins
    # where no group of the block's row does: a point whose group had no
    # leader in the box would keep what an earlier stage left.
    @testset "Groups of points along a row cover a stage's points and no others" begin
        scatter!(fs, x)
        once = zeros(statelength(fs))
        map_points!(grouped_kernel!, fs, nothing, statearray(once, fs), fs.work, Val(2),
                    Val(fs.G), Val(4))
        first_variable = vec(statearray(ones(statelength(fs)), fs) .* reshape([1, 0], 1, 1, 2, 1))
        @test once == 2 .* x .* first_variable
        starts = Set{Int}()
        for v in plan.stages, points in (v.evaluate, v.value)
            y = fill(-5.0, length(x))
            map_points!(grouped_kernel!, fs, points, statearray(y, fs), fs.work, Val(2),
                        Val(fs.G), Val(4))
            on_ = (points.whole ? 1 : members(points)) .* first_variable .== 1
            @test y == ifelse.(on_, 2 .* x, -5.0)
            points.whole || union!(starts, p.first[1] for p in points.pieces)
        end
        # The case it is about: boxes that begin inside a group of the block's.
        @test any(i -> (i - 1) % 4 != 0, starts)
        at = TreeAMR.ListedPoints(Int32[12], TreeAMR.LinearShape((9, 9, 3)))
        @test own_row(at, (1,), 9) == 3:3
    end

    # On a device a stage is one launch over a list of its points, and CI has
    # none. An entry names its point by one number, which `own_index` has to
    # take apart again.
    @testset "The list a device launches over holds the points, each once" begin
        for points in (plan.slow, w.evaluate)
            list = TreeAMR.point_list(points.batches, points.extents, nblocks(fs))
            at = TreeAMR.ListedPoints(list, TreeAMR.LinearShape((points.extents..., nblocks(fs))))
            a = statearray(zeros(statelength(fs)), fs)
            for n in eachindex(list)
                i, j, b = own_index(at, (n,))
                a[i, j, :, b] .+= 1
            end
            @test vec(a) == members(points) && length(list) == length(points)
            # The copies in the device's form.
            listed = typeof(points)(ntuple(fieldcount(typeof(points))) do i
                name = fieldname(typeof(points), i)
                name === :list ? list : getfield(points, name)
            end...)
            y, z = fill(-5.0, length(x)), fill(-5.0, length(x))
            combine_points!(y, fs, points, x, (0.5, k1))
            TreeAMR.run_combination!(z, fs, listed, CPU(), x, ((0.5, k1),); flat=true)
            @test y == z
        end
    end

    # The split over the threads and the workgroup are invisible in a result.
    # A run that skipped a piece would leave `NaN`, one launched twice costs
    # time, and a workgroup that followed the thread count or left a partial
    # one would change the last bit of a `cos` on some machines.
    # In 1D the last dimension, along which boxes are cut, is the row itself.
    @testset "A box of one dimension is never cut" begin
        row = [TreeAMR.PointBatch{1}((64,), Int32[1, 2], [(Int32(1),), (Int32(2),)])]
        pieces, _ = TreeAMR.box_pieces(row, 128, 16)
        @test [p.len for p in pieces] == [(64,), (64,)]
    end

    @testset "Each box is launched once, in whole rows, on $threads threads" for
            threads in (1, 3, 64)
        whole = plan.stages[2].evaluate
        pieces, shares = TreeAMR.box_pieces(whole.batches, length(whole), threads)
        points = typeof(whole)(ntuple(fieldcount(typeof(whole))) do i
            name = fieldname(typeof(whole), i)
            name === :pieces ? pieces : name === :shares ? shares : getfield(whole, name)
        end...)
        calls, lock_ = [], ReentrantLock()
        record(at, a; ndrange, workgroupsize) =
            @lock lock_ push!(calls, (at, ndrange, workgroupsize))
        TreeAMR.share_pieces!(record, points, (), (), (0,))
        @test 1 <= length(shares) <= threads
        @test reduce(vcat, shares) == eachindex(pieces)
        a = statearray(zeros(statelength(fs)), fs)
        for (at, ndrange, wg) in calls
            @test ndrange == (at.len..., 1)
            @test all(iszero, ndrange .% wg) && all(isone, Base.tail(wg)) && first(wg) != 2
            for I in CartesianIndices(at.len)
                i, j, b = own_index(at, (Tuple(I)..., 1))
                a[i, j, :, b] .+= 1
            end
        end
        @test vec(a) == members(whole)
        # A piece is small, so the shares come out even.
        loads = [sum(i -> prod(pieces[i].len), r) for r in shares]
        largest = maximum(at -> prod(at.len), pieces)
        layer = maximum(at -> prod(Base.front(at.len)), pieces)
        @test threads == 1 || largest <= max(layer, cld(length(whole), 3threads))
        @test maximum(loads) <= cld(length(whole), threads) + largest
    end

    # The points are block numbers and unchecked indices: used on another
    # mesh they are in bounds or not, and wrong either way.
    @testset "Points of another mesh, set or schedule are refused" begin
        du = zeros(statelength(fs))
        @test_throws "planned from another schedule" fill_ghosts!(
            fs, GhostSchedule(fs, s.operators), w)
        other, _ = clock_case(2, :box; N=8, clock_faces(2, :periodic)...)
        fsother, _ = clock_set(other, 2, 4)
        @test_throws "a different forest" scatter!(fsother, x, w)
        cells = FieldSet{Float64}(forest, 2; G=2)
        @test_throws "vertex-centered in every" map_points!(clocked_wave_kernel!, cells, w)
        line = FieldSet{Float64}(Forest((4,); N=8), 2; G=2, centering=vertexcentered(1))
        @test_throws "points in 2 dimensions" combine_points!(du, line, w, du)
        @test_throws DimensionMismatch combine_points!(du[1:4], fs, w, du)
        refine!(forest, forest.leaves[1])
        @test_throws "the forest changed since these points were planned" scatter!(fs, x, w)
        @test_throws "Rebuild the schedule" combine_points!(du, fs, plan.fast, du)
    end
end

@kernel function payload_points_kernel!(at, du, @Const(work), @Const(h), ::Val{G}) where {G}
    I = own_index(at, @index(Global, NTuple))
    i, j, b = I[1] + G[1], I[2] + G[2], I[3]
    @inbounds for v in axes(du, 3)
        du[I[1], I[2], v, b] = (work[i + 1, j, v, b] - 2 * work[i, j, v, b] +
                                work[i, j - 1, v, b]) / h[b]
    end
end

@tier :gate @testset "A stage of $T values is each component's" for T in PAYLOADS
    # The weights and coefficients of a complex or vector-valued set are in its
    # real type (M28). What multiplied them in the set's own would fail for a
    # vector, and a partial schedule has to keep the two apart as the full
    # one does. Poisoned, so that the points left out are compared too.
    forest, fast = clock_forest(Val(2), 8; refined=true, region=central_box)
    isfast = in(Set(forest.leaves[fast]))
    fs, refs = payload_sets(Xoshiro(3), T, forest, 2; G=2, centering=vertexcentered(2))
    R = floattype(T)
    function stages(fs::FieldSet{E}) where {E}
        schedule = GhostSchedule(fs, Operators(prolongation=4, restriction=4))
        plan = SubcyclePlan(fs, schedule, BlockClocks(forest; fast=isfast);
                            tableau=RK4_TABLEAU, reach=1)
        u = unify!(gather!(statevector(fs), fs), fs, schedule)
        du, y = statevector(fs), statevector(fs)
        return map(plan.stages) do w
            poison!(du, fs)
            scatter!(fs, u, w)
            fill_ghosts!(fs, schedule, w)
            map_points!(payload_points_kernel!, fs, w, statearray(du, fs), fs.work,
                        block_spacings(forest, R), Val(fs.G))
            copy(combine_points!(copy(u), fs, w, u, (1 // 3, du), (-0.25, y .= u)))
        end
    end
    values, parts = stages(fs), map(stages, refs)
    @test length(values) == 11
    for n in eachindex(values)
        @test all(x -> all(isfinite, x), values[n])
        @test same_components(values[n], map(p -> p[n], parts))
    end
end

# --- Stability ------------------------------------------------------------------
#
# The step as a matrix, made by `partial_step!` itself column by column. What
# it is compared with is global stepping at `H/2` on the same mesh and never
# 1: with the second-order Laplacian the spatial operator has growing modes of
# its own at refined corners. The study behind these few cases is
# `bench/subcycle_range.jl`.

# A test process is one core of the run's budget, its eigenvalues included.
BLAS.set_num_threads(1)

# The matrices of the subcycled step and of the global one, drift removed, for
# `H` at the fraction `x` of the uniform limit. `clocks` are the blocks that
# are fast, the mesh's own unless given.
function step_pair(::Val{D}, name; N=4, roots=4, order, ε, x, clocks=nothing) where {D}
    forest, fast = range_case(Val(D), name; N=N, roots=roots)
    clocks === nothing && (clocks = [fast])
    c, reach = Base.inferencebarrier(damped_clocks)(forest, fast.(forest.leaves); order=order,
                                                    ε=ε)
    fs, schedule = c.p.fs, c.p.schedule
    spacings = minimum_spacing(BlockClocks(forest; fast=fast))
    H = x * uniform_limit(D; order=order, ε=ε) * min(spacings.slow, 2spacings.fast)
    matrices = map([clocks; _ -> true]) do f
        p = PartialClocks(c, f; reach=reach)
        step_matrix(w -> remove_drift!(partial_step!(w, p, 0.0, H), fs), fs, schedule)
    end
    return matrices[1:(end - 1)], matrices[end], H
end

# Growth per step beyond one, and the norm of 256 steps.
spectral_growth(G) = maximum(abs, eigvals(G)) - 1
long_product(G, doublings=8) = (foreach(_ -> G = G * G, 1:doublings); opnorm(G))

@tier_each (order == 2 && ε == 0 ? :quick : :gate) @testset "At refined corners global stepping grows, and subcycling no faster: Laplacian of order $order, ε=$ε" for
        (order, ε) in ((2, 0.0), (2, 0.1), (4, 0.0))
    # Two failures. A coupling of the clocks that pumps energy in, which a
    # smooth packet does not excite and a long run dies of. And the wrong
    # measure of it: the rate at which the mesh's own modes grow, 0.1 per unit
    # time for a box that light crosses in 1, would count against subcycling
    # if the spectral radius were compared with one. A single refined root,
    # all corners. Kreiss-Oliger dissipation removes the growth.
    for x in (0.2, 0.9)
        (sub,), whole, H = step_pair(Val(2), :root; order=order, ε=ε, x=x)
        s, g = spectral_growth(sub), spectral_growth(whole)
        ps, pg = long_product(sub), long_product(whole)
        showerrors() && println("stability, order=$order ε=$ε H/limit=$x: growth rates ",
                                "$(s / H) $(g / H), 256 steps $ps $pg")
        @test s < 1.01 * max(g, 0) + 1e-9
        @test ps < 1.3 * pg
        x == 0.2 && @test (order == 2 && ε == 0 ? 0.1 < g / H < 0.13 : g / H < 0.02)
    end
end

@tier :gate @testset "In 1D no clocks grow up to the uniform limit, and beyond it they do: $name" for
        name in (:box, :root, :gap, :checker, :levels, :top, :apart, :uniform, :one)
    # Every way two clocks can lie on a line, one block wide regions of either
    # clock included. In 1D global stepping has no growing mode, so here the
    # comparison is with one after all. The limit is the control: five
    # percent beyond it the slow blocks' shortest wave grows.
    for (order, ε) in ((2, 0.0), (2, 0.5), (4, 0.0), (4, 0.25)), x in (0.1, 0.5, 0.9, 1.05)
        (sub,), whole, _ = step_pair(Val(1), name; N=6, order=order, ε=ε, x=x)
        s, ps, pg = spectral_growth(sub), long_product(sub), long_product(whole)
        showerrors() && println("stability, 1D $name order=$order ε=$ε H/limit=$x: $s, $ps $pg")
        if x > 1
            @test s > 0.1
        else
            @test s < 1e-9
            @test ps < 1.5 * pg
        end
    end
end

@tier :gate @testset "Clocks that change from step to step do not grow" begin
    # A regrid moves the change of clock, and each step is stable with the
    # clocks it has; that says nothing about their product, whose factors do
    # not commute. A cycle of four clocks about a refined root, every coarse
    # block free to take either, against as many global steps.
    some(n) = k -> level(k) > 0 || isodd(sum(k.coords) + Int(k.root) ÷ n)
    forest, fast = range_case(Val(2), :root; N=4)
    clocks = [fast, some(1), some(2), some(4)]
    @test allunique([f.(forest.leaves) for f in clocks])
    for (order, ε) in ((2, 0.0), (2, 0.25), (4, 0.0)), x in (0.2, 0.9)
        steps, whole, _ = step_pair(Val(2), :root; order=order, ε=ε, x=x, clocks=clocks)
        cycle = reduce((P, G) -> G * P, steps)
        s, g = spectral_growth(cycle), spectral_growth(whole^length(clocks))
        ps, pg = long_product(cycle, 6), long_product(whole)
        showerrors() && println("stability, changing clocks, order=$order ε=$ε H/limit=$x: ",
                                "$s $g, $ps $pg")
        @test s < 1.01 * max(g, 0) + 1e-9
        @test ps < 1.3 * pg
    end
end

@tier :gate @testset "In 3D a long run grows as global stepping does" begin
    # Too large for its matrix: the step itself, by Arnoldi's iteration after
    # a run from noise. A single refined root, whose edges and corners make the
    # second-order Laplacian grow, at the rate 0.125 by its own matrix. The run
    # is too short to find all of it, but it is the same one for both.
    forest, fast = range_case(Val(3), :root; N=4)
    c, reach = Base.inferencebarrier(damped_clocks)(forest, fast.(forest.leaves); order=2)
    fs, schedule = c.p.fs, c.p.schedule
    H = 0.25 * uniform_limit(3; order=2) * spacing(forest, 0)
    points, scales = primary_points(fs)
    w = statevector(fs)
    w[points] .= sin.(1.7 .* (1:length(points)) .^ 2) .* scales
    unify!(w, fs, schedule)
    sub, whole = map((fast, _ -> true)) do f
        p = PartialClocks(c, f; reach=reach)
        rate, residual, _ = growth(w -> partial_step!(w, p, 0.0, H), w, fs, schedule;
                                   filter=1200, power=40, dim=20)
        showerrors() && println("stability, 3D: growth rate $(log(rate) / H), residual ",
                                "$residual")
        log(rate) / H
    end
    @test 0.06 < whole < 0.135
    @test sub < whole + 0.01
end
