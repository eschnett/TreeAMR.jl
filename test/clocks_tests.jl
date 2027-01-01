# Two clocks (M27): the clocks, and the plan of where each stage of a
# subcycled step runs. Nothing is stepped here.
#
# The plan finds its points by following the schedule backwards in boxes.
# The oracle goes the other way and point by point: it replays the fill
# forwards on *sets*, every stored point holding the primaries its value
# was made from, and reads off what a set of evaluations depends on. The
# two share the schedule's stencils and nothing else.

using TreeAMR: PointSet, write_box, stencilorder, BOUNDED_POINTVALUE, batch_regions,
               prolongation_tag, PHASE1_TAG, disjoint_boxes, Box

using Random: Xoshiro, shuffle

# Of one type whatever the numbers, so that one oracle is compiled.
clock_tableau(A, b, c) = (; A=Rational{Int}.(A), b=Rational{Int}.(b), c=Rational{Int}.(c))
const CLOCK_RK4 = clock_tableau([0 0 0 0; 1//2 0 0 0; 0 1//2 0 0; 0 0 1 0],
                                [1//6, 1//3, 1//3, 1//6], [0, 1//2, 1//2, 1])

# --- The oracle ---------------------------------------------------------------

# Which primaries every stored point's value depends on after a full fill,
# as sorted lists of linear indices into `(stored indices…, block)`; empty
# where nothing the state holds is read. `hook` is what the boundary hook
# reads: nothing (`:position`), the nearest evolved point (`:relative`), or
# that and, at the walls it prescribes, the point one plane in (`:wall`).
function fill_dependences(fs::FieldSet{T,D}, s::GhostSchedule; hook=:relative) where {T,D}
    dims = (size(fs.work)[1:D]..., nblocks(fs))
    index = LinearIndices(dims)
    dep = [Int32[] for _ in index]
    mask = primary_mask(fs)
    for b in 1:nblocks(fs), I in CartesianIndices(ntuple(d -> fs.forest.N + 1, D))
        isprimary(mask, Tuple(I)..., b) || continue
        p = index[(Tuple(I) .+ fs.G)..., b]
        dep[p] = [p]
    end
    joined(ps) = sort!(unique!(reduce(vcat, (dep[p] for p in ps); init=Int32[])))
    function replay!(groups)
        for g in groups
            box = write_box(g.stencils)
            for (t, src) in zip(g.targetblocks, g.sourceblocks), I in CartesianIndices(box)
                window = ntuple(D) do d
                    st = g.stencils[d]
                    w = stencilorder(st) ÷ (g.bounded == BOUNDED_POINTVALUE ? 2 : 1)
                    lo = Int(st.srcstart[I[d] - first(box[d]) + 1])
                    return lo:(lo + w - 1)
                end
                dep[index[I, t]] = joined(vec(index[window..., src]))
            end
        end
    end
    function apply_hook!(regions; keep=false)
        for r in regions, I in r.region
            p = index[I, r.block]
            q = index[ntuple(d -> r.clamps[d] == 0 ? I[d] : Int(r.clamps[d]), D)..., r.block]
            dep[p] = hook === :position ? Int32[] : joined(keep ? (p, q) : (q,))
        end
    end
    hook === :wall &&
        apply_hook!([r for b in s.boundaryplan.walls for r in batch_regions(b)]; keep=true)
    replay!(s.unify)
    replay!(s.phase1)
    apply_hook!(filter(r -> r.slot == PHASE1_TAG, s.boundaries))
    for (l, groups) in zip(s.levels, s.phase2)
        replay!(groups)
        apply_hook!(filter(r -> r.slot == prolongation_tag(l), s.boundaries))
    end
    return dep
end

# The primaries that keep the fast result: any block holding the point is
# fast, asked of the points' positions.
function kept_fast(fs::FieldSet{T,D}, fast) where {T,D}
    forest = fs.forest
    lmax = maxlevel(forest)
    position(b, I) = ntuple(D) do d
        # In units of the finest spacing, from the leaf's integer corner.
        k = blockkey(fs, b)
        ext = block_extent(forest, k)[d]
        h = (ext[2] - ext[1]) / forest.N
        x = round(Int, (ext[1] + (I[d] - 1) * h - forest.extents[d][1]) /
                       spacing(forest, lmax))
        return forest.periodic[d] ? mod(x, forest.roots[d] * forest.N << lmax) : x
    end
    points = CartesianIndices(ntuple(_ -> forest.N + 1, D))
    held = Set(position(b, I) for b in 1:nblocks(fs) if fast(blockkey(fs, b)) for I in points)
    mask = primary_mask(fs)
    F = falses(size(fs.work)[1:D]..., nblocks(fs))
    C = copy(F)
    for b in 1:nblocks(fs), I in points
        isprimary(mask, Tuple(I)..., b) || continue
        (position(b, I) in held ? F : C)[(Tuple(I) .+ fs.G)..., b] = true
    end
    return C, F
end

# The stored points that evaluations at the points `K` read.
function read_from(K, reach::NTuple{D,Int}) where {D}
    near = falses(size(K))
    for p in CartesianIndices(K)
        K[p] > 0 || continue
        near[ntuple(d -> max(1, p[d] - reach[d]):min(size(K, d), p[d] + reach[d]),
                    Val(D))..., p[D + 1]] .= true
    end
    return near
end

# The primaries they depend on, and those points.
function oracle_reads(dep, K, reach)
    near = read_from(K, reach)
    V = falses(size(K))
    for p in findall(vec(near))
        V[dep[p]] .= true
    end
    return V, near
end

# The points of every stage, `(evaluated, value, read)`, of the calculations
# `:slow`, `:fast` step 1 and 2, by the definition: a derivative is needed
# where the result is or a later stage's state is, if either uses it.
function oracle_stages(dep, C, F, tableau, reach)
    (; A, b) = tableau
    s = length(b)
    function step(out)
        K = [falses(size(out)) for _ in 1:s]
        V, near = deepcopy(K), deepcopy(K)
        for i in s:-1:1
            iszero(b[i]) || (K[i] .|= out)
            for j in (i + 1):s
                iszero(A[j, i]) || (K[i] .|= V[j])
            end
            V[i], near[i] = oracle_reads(dep, K[i], reach)
        end
        return K, V, near
    end
    second = step(F)
    half = reduce((x, y) -> x .| y, second[2]; init=F)
    return Dict((:slow, 0) => step(C), (:fast, 1) => step(half), (:fast, 2) => second), half
end

# --- Reading a plan -------------------------------------------------------------

# How often each stored point is in a point set.
function cover(set::PointSet, fs::FieldSet{T,D}) where {T,D}
    n = zeros(Int, size(fs.work)[1:D]..., nblocks(fs))
    for batch in set.batches, (b, o) in zip(batch.blocks, batch.firsts)
        n[ntuple(d -> (o[d] + fs.G[d]) .+ (0:(batch.boxlen[d] - 1)), D)..., b] .+= 1
    end
    return n
end

"""
Check every stage of the plan of `fs` with `clocks` against the oracle, and
return the plan, the points it evaluates and those the oracle does.
"""
check_plan(fs::FieldSet, schedule, fast, tableau, reach; hook=nothing) =
    check_plan(fs, schedule, SubcyclePlan(fs, schedule, BlockClocks(fs.forest; fast=fast);
                                          tableau=tableau, reach=reach),
               kept_fast(fs, fast)..., tableau, hook)

# Apart from the above, so that it is compiled once, whatever function says
# which blocks are fast and whichever hook runs.
function check_plan(fs::FieldSet, schedule, plan::SubcyclePlan, C, F, @nospecialize(tableau),
                    @nospecialize(hook))
    reach = plan.reach
    check_kept(fs, plan, C, F)

    # Whichever hook runs, the plan has what it reads, and it has little more
    # than what the usual ones, which leave the walls alone, read.
    outer = !isempty(schedule.boundaries)
    needed(kind) = oracle_stages(fill_dependences(fs, schedule; hook=kind), C, F, tableau,
                                 reach)
    contained = needed(outer ? :wall : :relative)
    tight = outer ? needed(:relative) : contained
    @test all(contained[2] .<= (cover(plan.half, fs) .> 0))
    evaluated, exact = 0, 0
    for w in plan.stages
        evaluated += check_points(fs, w, C .| F, oracle_stage(contained[1], w)...)
        exact += count(first(oracle_stage(tight[1], w)))
    end
    check_fills(fs, schedule, plan, hook)
    return plan, evaluated, exact
end

# A stage's points as the oracle has them, the shared one's of both
# calculations.
function oracle_stage(steps, w::StageWork)
    K, V, _ = steps[w.calculation === :shared ? (:slow, 0) : (w.calculation, w.half)]
    w.calculation === :shared || return K[w.stage], V[w.stage]
    K1, V1, _ = steps[(:fast, 1)]
    return K[1] .| K1[1], V[1] .| V1[1]
end

function check_kept(fs::FieldSet, plan::SubcyclePlan, C, F)
    @test cover(plan.slow, fs) == C
    @test cover(plan.fast, fs) == F
    retained = falses(size(F))
    for b in 1:nblocks(fs), I in CartesianIndices(map(c -> fs.forest.N + c, staggers(fs)))
        retained[(Tuple(I) .+ fs.G)..., b] = isprimary(plan.retained, Tuple(I)..., b)
    end
    @test retained == F
    return nothing
end

function check_points(fs::FieldSet, w::StageWork, prim, K, V)
    n, v = cover(w.evaluate, fs), cover(w.value, fs)
    batches = w.evaluate.batches
    # Evaluated outside `@test`, as in `check_fills`.
    checks = (; disjoint=all(<=(1), n) && all(<=(1), v), primaries=all(n .<= prim) && all(v .<= prim),
              counted=length(w.evaluate) == sum(n) && length(w.value) == sum(v),
              whole=w.evaluate.whole == (n == prim) && w.value.whole == (v == prim),
              sorted=all(b -> issorted(b.blocks), batches) &&
                     allunique(map(b -> b.boxlen, batches)),
              evaluated=all(K .<= n), value=all(V .<= v))
    failed = [name for (name, ok) in pairs(checks) if !ok]
    @test failed == Symbol[]
    return sum(n)
end

# Each stage's schedule is an ordinary one, and fills everything the stage
# reads from the values the plan says it needs: with every other one `NaN`,
# the ghosts come out as the full fill's, bit for bit. The conditions are
# evaluated outside `@test`, which is compiled anew for the types in it: a
# schedule's cost five seconds.
function check_fills(fs::FieldSet, schedule, plan::SubcyclePlan, @nospecialize(hook))
    u = statevector(fs)
    u .= sin.(1.3 .* eachindex(u))              # no value like another
    unify!(u, fs, schedule)
    refill!(fs, u, schedule, hook)
    full = copy(fs.work)
    for w in plan.stages
        part = w.schedule
        sametype = typeof(part) === typeof(schedule)
        @test sametype
        groups = copy(part.unify)
        append!(groups, part.phase1)
        foreach(g -> append!(groups, g), part.phase2)
        sortedgroups = all(g -> !isempty(g.targetblocks) && issorted(g.targetblocks), groups)
        everystage = reduce(vcat, map(collect, part.stagegroups)) == eachindex(part.stages)
        @test sortedgroups
        @test everystage
        known = fill(NaN, length(u))
        U, A = statearray(u, fs), statearray(known, fs)
        v, G = cover(w.value, fs), fs.G
        for I in CartesianIndices(axes(A)), _ in 1:1
            p = (ntuple(d -> I[d] + G[d], length(G))..., I[length(G) + 2])
            v[p...] == 1 && (A[I] = U[I])
        end
        refill!(fs, known, part, hook)
        filled = unread_or_equal(fs.work, full, read_from(cover(w.evaluate, fs), plan.reach))
        @test filled
    end
    return nothing
end

# The fill is hidden from inference: for a hook of unknown type it would be
# compiled for every form a hook has, nine seconds of a run.
function refill!(fs::FieldSet, u, schedule, @nospecialize(hook))
    fill!(fs.work, NaN)
    scatter!(fs, u)
    refill = Base.inferencebarrier(fill_ghosts!)
    hook === nothing ? refill(fs, schedule) : refill(fs, schedule; boundary=hook)
    return fs
end

# Whether `a` and `b` agree wherever `near`, for every variable.
unread_or_equal(a::Array{T,M}, b::Array{T,M}, near) where {T,M} =
    all(CartesianIndices(a)) do I
        !near[ntuple(d -> I[d], Val(M - 2))..., I[M]] || isequal(a[I], b[I])
    end

const RELATIVE_HOOK = CellBoundary(Relative(AllVariables(x -> (1 + sum(x), 2 + sum(x)))))

@testset "Clocks" begin
    # A slow block beside a coarser fast one would leave the shared point to
    # the slow calculation on the block with the smaller spacing, and the
    # mask of kept points assumes it never happens.
    # In 2D in the quick tier, here and below, since the package image holds
    # the 2D schedule's code and not the 1D one's.
    @tier_each (D == 2 ? :quick : :gate) @testset "A block slower than a coarser block it touches is refused: D=$D" for D in 1:2
        f = clock_forest(D; N=4)
        @test_throws "is slow but touches the coarser fast block" BlockClocks(
            f; fast=k -> level(k) == 0)
        # Across a corner only, and across a periodic wrap only.
        f = Forest(ntuple(_ -> 3, D); N=4, extents=ntuple(_ -> (0.0, 1.0), D))
        refine!(f, [f.leaves[1]])
        middle(k) = all(e -> e[1] ≈ 1 / 3, block_extent(f, k))
        corner = only(k for k in f.leaves if level(k) == 0 && middle(k))
        @test_throws "smaller step" BlockClocks(f; fast=isequal(corner))
        for (periodic, refused) in ((true, true), (false, false))
            f = Forest(ntuple(_ -> 4, D); N=4, periodic=ntuple(_ -> periodic, D))
            refine!(f, [f.leaves[1]])
            last_root = f.leaves[end]
            if refused
                @test_throws "coarser fast block" BlockClocks(f; fast=isequal(last_root))
            else
                @test count(BlockClocks(f; fast=isequal(last_root)).fast) == 1
            end
        end
    end

    @testset "Clocks know their spacings and go stale with the forest" begin
        f = clock_forest(2; N=4, levels=2)
        c = BlockClocks(f; fast=k -> level(k) >= 1)
        @test minimum_spacing(c) == (; slow=spacing(f, 0), fast=spacing(f, 2))
        @test minimum_spacing(Float32, c).fast isa Float32
        # A clock without blocks limits nothing, so the rule `H` follows from
        # needs no case for it.
        one_clock = minimum_spacing(Float32, BlockClocks(f; fast=_ -> true))
        @test one_clock.slow === Inf32
        @test min(one_clock.slow, 2 * one_clock.fast) == 2 * spacing(f, 2)
        fs, s = clock_set(f, 1, 2)
        plan = SubcyclePlan(fs, s, c; tableau=CLOCK_RK4, reach=1)
        @test !isstale(c) && !isstale(plan)
        refine!(f, [f.leaves[1]])
        @test isstale(c) && isstale(plan)
        @test occursin("stale", sprint(show, plan))
        @test_throws "build them again" minimum_spacing(c)
        fs, s = clock_set(f, 1, 2)
        @test_throws "these clocks were built" SubcyclePlan(fs, s, c; tableau=CLOCK_RK4,
                                                            reach=1)
    end

    # Each of these would plan a step that reads points the plan does not
    # know of.
    @testset "What a plan does not cover is refused, saying why" begin
        f = clock_forest(2; N=4)
        fs, s = clock_set(f, 1, 2)
        c = BlockClocks(f; fast=k -> level(k) == 1)
        plan(; tableau=CLOCK_RK4, reach=1) = SubcyclePlan(fs, s, c; tableau, reach)
        @test_throws "no default clocks" BlockClocks(f)
        @test_throws "two clocks" BlockClocks(f; fast=level)
        @test_throws "no default reach" plan(; reach=nothing)
        @test_throws "at most the ghost width" plan(; reach=2)
        @test_throws "one per dimension" plan(; reach=(1,))
        @test_throws "no default tableau" plan(; tableau=nothing)
        @test_throws "integers and rationals" plan(; tableau=(; A=[0.0;;], b=[1], c=[0]))
        @test_throws "must be explicit" plan(; tableau=(; A=[1//2;;], b=[1], c=[1//2]))
        @test_throws "sum to 1" plan(; tableau=(; A=[0;;], b=[1//2], c=[0]))
        @test_throws "abscissae" plan(; tableau=(; A=[0;;], b=[1], c=[0, 1]))
        @test_throws "properties A, b and c" plan(; tableau=[1])
        ops = Operators(prolongation=2, restriction=2)
        for C in (cellcentered(2), (:vertex, :cell))
            cs = FieldSet{Float64}(f, 1; G=1, centering=C)
            @test_throws "vertex-centered in every dimension" SubcyclePlan(
                cs, GhostSchedule(cs, ops), c; tableau=CLOCK_RK4, reach=1)
        end
        @test_throws "takes one FieldSet" SubcyclePlan((fs, fs), (s, s), c;
                                                       tableau=CLOCK_RK4, reach=1)
        g = clock_forest(2; N=4)
        @test_throws "a different forest" SubcyclePlan(
            fs, s, BlockClocks(g; fast=k -> true); tableau=CLOCK_RK4, reach=1)
        seam = Forest((2, 2); N=4, rotating=(1, 2))
        rs = FieldSet{Float64}(seam, 1; G=1, centering=vertexcentered(2), rotation=[1])
        @test_throws "rotating seam" SubcyclePlan(
            rs, GhostSchedule(rs, ops), BlockClocks(seam; fast=k -> true);
            tableau=CLOCK_RK4, reach=1)
        apart = Forest((4, 4); N=4, comm=PartitionCommunicator(0, 2))
        @test_throws "distributed between ranks" BlockClocks(apart; fast=k -> true)
    end
end

# One dimension's kernels are what the time goes to: the package image has
# the 2D schedule's.
plan_tier(D) = D == 2 ? :quick : :gate

@testset "The points of each stage" begin
    # A set too small gives wrong numbers with no error, and one much too
    # large gives away what subcycling saves. Measured, the plan evaluates at
    # most 1.015 times the points of the exact dependence set, and in 1D no
    # more: the box a restriction's window covers holds the fine points
    # between those an injection reads.
    @tier_each plan_tier(D) @testset "A plan has a stage's points and few others: $(D)D, $kind" for D in 1:3,
        kind in (:periodic, :reflecting, :outflow, :outer, :mixed)

        # The narrow block of the bound N = 2G, and one with room for sets
        # that do not reach across it.
        for N in (D < 3 || kind in (:periodic, :mixed) ? (4, 8) : (4,)),
            name in (:box, :levels, :apart, :uniform)

            forest, fast = clock_case(D, name; N=N, clock_faces(D, kind)...)
            fs, s = clock_set(forest, 2, 4)
            hook = isempty(s.boundaries) ? nothing : RELATIVE_HOOK
            _, evaluated, exact = check_plan(fs, s, fast, CLOCK_RK4, ntuple(_ -> 2, D);
                                             hook=hook)
            @test evaluated <= (D == 1 ? 1 : 1.02) * exact
        end
    end

    # The wide stencils of a real application, a reach of its own per
    # dimension, and the operators whose stencils stack two sets of weights
    # over one window.
    @tier :gate @testset "The same for wide, uneven and bounded stencils" begin
        for (G, p, N, reach, bounded) in ((3, 6, 8, (3, 3), false), (3, 6, 8, (3, 1), false),
                                          (2, 4, 8, (0, 2), false), (2, 4, 8, (2, 2), true)),
            name in (:box, :levels, :apart, :uniform)

            forest, fast = clock_case(2, name; N=N, clock_faces(2, :mixed)...)
            fs, s = clock_set(forest, G, p; bounded=bounded)
            _, evaluated, exact = check_plan(fs, s, fast, CLOCK_RK4, reach;
                                             hook=RELATIVE_HOOK)
            @test evaluated <= 1.02 * exact
        end
    end

    # The checks above have to be able to fail: a stencil that reaches one
    # point further than the plan was told depends on points it left out.
    @testset "A reach declared too small leaves points out" begin
        forest, fast = clock_case(2, :box; N=8, clock_faces(2, :periodic)...)
        fs, s = clock_set(forest, 2, 4)
        plan = SubcyclePlan(fs, s, BlockClocks(forest; fast=fast); tableau=CLOCK_RK4, reach=1)
        steps, _ = oracle_stages(fill_dependences(fs, s), kept_fast(fs, fast)..., CLOCK_RK4,
                                 (2, 2))
        w = plan.stages[end]
        K, V = oracle_stage(steps, w)
        @test K == (cover(w.evaluate, fs) .== 1)
        @test !all(V .<= cover(w.value, fs))
        refill!(fs, ones(statelength(fs)), w.schedule, nothing)
        near = read_from(cover(w.evaluate, fs), (2, 2))
        @test any(I -> near[I[1], I[2], I[4]] && isnan(fs.work[I]), CartesianIndices(fs.work))
    end

    # Which coefficients vanish decides which stages wait for which. A stage
    # nothing uses, the last of an embedded pair, is not evaluated.
    @testset "Every explicit tableau has its own stages" begin
        forest, fast = clock_case(2, :box; N=8, clock_faces(2, :periodic)...)
        fs, s = clock_set(forest, 2, 4)
        midpoint = clock_tableau([0 0; 1//2 0], [0, 1], [0, 1//2])
        dense = clock_tableau([0 0 0 0; 1//3 0 0 0; -1//3 1 0 0; 1 -1 1 0],
                              [1//8, 3//8, 3//8, 1//8], [0, 1//3, 2//3, 1])
        embedded = clock_tableau([0 0 0 0; 1//2 0 0 0; 0 3//4 0 0; 2//9 1//3 4//9 0],
                                 [2//9, 1//3, 4//9, 0], [0, 1//2, 3//4, 1])
        late = clock_tableau(fill(0, 1, 1), [1], [1//2])
        for (tableau, n, stages) in ((midpoint, 5, 2), (dense, 11, 4), (embedded, 8, 3),
                                     (late, 3, 1))
            plan, evaluated, exact = check_plan(fs, s, fast, tableau, (2, 2))
            @test length(plan.stages) == n && plan.nstages == stages
            @test evaluated <= 1.02 * exact
        end
        # The plan keeps its tableau for the integrator, in rationals of
        # `Int` whatever it was given in: IMEXRungeKutta's are of `BigInt`.
        big = (; A=Rational{BigInt}.(CLOCK_RK4.A), b=Rational{BigInt}.(CLOCK_RK4.b),
               c=Rational{BigInt}.(CLOCK_RK4.c))
        kept = SubcyclePlan(fs, s, BlockClocks(forest; fast=fast); tableau=big,
                            reach=2).tableau
        @test kept == (; A=CLOCK_RK4.A, b=CLOCK_RK4.b, c=CLOCK_RK4.c)
        @test eltype(kept.A) === eltype(kept.b) === eltype(kept.c) === Rational{Int}
        # The first stages of the two calculations are one evaluation only at
        # one time.
        late_plan = SubcyclePlan(fs, s, BlockClocks(forest; fast=fast); tableau=late, reach=2)
        @test [(w.calculation, w.time) for w in late_plan.stages] ==
              [(:slow, 1//2), (:fast, 1//4), (:fast, 3//4)]
    end

    @testset "The stages of RK4 come in order, at their times" begin
        forest, fast = clock_case(2, :box; N=8, clock_faces(2, :periodic)...)
        fs, s = clock_set(forest, 2, 4)
        plan = SubcyclePlan(fs, s, BlockClocks(forest; fast=fast); tableau=CLOCK_RK4, reach=2)
        @test [(w.calculation, w.half, w.stage, w.time) for w in plan.stages] ==
              [(:shared, 0, 1, 0//1); (:slow, 0, 2, 1//2); (:slow, 0, 3, 1//2);
               (:slow, 0, 4, 1//1); (:fast, 1, 2, 1//4); (:fast, 1, 3, 1//4);
               (:fast, 1, 4, 1//2); (:fast, 2, 1, 1//2); (:fast, 2, 2, 3//4);
               (:fast, 2, 3, 3//4); (:fast, 2, 4, 1//1)]
        @test plan.stages[1].evaluate.whole && plan.stages[1].schedule === s
        # Each stage waits for the ones after it, so the sets shrink.
        for h in (0, 1, 2)
            n = [length(w.evaluate) for w in plan.stages[2:end] if w.half == h]
            @test issorted(n; rev=true)
        end
        # `show` names the stage, its time and its cost.
        @test occursin("fast step 2 stage 2 at t+3H/4", sprint(show, plan.stages[9]))
        @test occursin("11 stages", sprint(show, plan))
        report = sprint(show, MIME"text/plain"(), subcycle_work(plan))
        @test occursin("global stepping", report) && occursin("slow stage 3", report)
    end

    # The primary of a point between two blocks of one level is chosen by
    # position, so asking its block for the clock would keep the slow result
    # of a point the fast block holds, and the fast block would read a value
    # that is not its own calculation's.
    @tier_each (D == 2 ? :quick : :gate) @testset "A shared point whose primary is on the slow block keeps the fast result: D=$D" for D in 1:2
        N = 4
        forest = Forest(ntuple(_ -> 4, D); N=N, periodic=ntuple(_ -> true, D),
                        extents=ntuple(_ -> (0.0, 1.0), D))
        fs, s = clock_set(forest, 1, 2)
        # The two middle roots along dimension 1, whatever the others.
        middle(k) = 0.25 < sum(first(block_extent(forest, k))) / 2 < 0.75
        plan = SubcyclePlan(fs, s, BlockClocks(forest; fast=middle); tableau=CLOCK_RK4,
                            reach=1)
        own(i) = (i, ntuple(_ -> 2, D - 1)..., 1)               # of the first root
        stored(i) = (i + 1, ntuple(_ -> 3, D - 1)..., 1)
        fast, slow = cover(plan.fast, fs), cover(plan.slow, fs)
        @test isprimary(primary_mask(fs), own(N + 1)...) && isprimary(plan.retained, own(N + 1)...)
        @test fast[stored(N + 1)...] == 1 && slow[stored(N + 1)...] == 0
        # And the one below it on the slow block keeps the slow result.
        @test !isprimary(plan.retained, own(N)...) && slow[stored(N)...] == 1
        @test length(plan.fast) == (2N + 1) * (4N)^(D - 1)
        @test length(plan.slow) == (2N - 1) * (4N)^(D - 1)
    end

    @testset "The plan of one clock is ordinary steps of the whole mesh" begin
        forest, _ = clock_case(2, :levels; N=4, clock_faces(2, :mixed)...)
        fs, s = clock_set(forest, 2, 4)
        for (fast, n, calculation) in ((true, 8, :fast), (false, 4, :slow))
            plan = SubcyclePlan(fs, s, BlockClocks(forest; fast=_ -> fast); tableau=CLOCK_RK4,
                                reach=2)
            @test length(plan.stages) == n
            @test all(w -> w.calculation === calculation && w.evaluate.whole &&
                           w.value.whole && w.schedule === s, plan.stages)
            @test cover(plan.stages[1].evaluate, fs) == cover(plan.stages[1].value, fs)
            @test length(plan.stages[1].evaluate) == plan.nprimaries
            w = subcycle_work(plan)
            @test w.evaluated == w.global_evaluated == w.ideal_evaluated
            @test w.filled == w.global_filled && w.launches == w.global_launches
        end
    end

    # The order of a schedule's groups is a dictionary's, and the order marks
    # are found in depends on the thread count: neither may show in the
    # boxes, or a run would launch different ones each time.
    @tier_each (D == 2 ? :quick : :gate) @testset "The boxes are a function of the set they cover: D=$D" for D in 1:3
        rng = Xoshiro(1)
        for _ in 1:20
            boxes = Box{D}[ntuple(D) do _
                               a = rand(rng, 1:8)
                               a:min(9, a + rand(rng, 0:5))
                           end for _ in 1:rand(rng, 1:6)]
            points = Set(I for b in boxes for I in CartesianIndices(b))
            out = disjoint_boxes(boxes)
            @test sum(b -> prod(length, b), out) == length(points)
            @test points == Set(I for b in out for I in CartesianIndices(b))
            singles = shuffle(rng, [map(i -> i:i, Tuple(I)) for I in points])
            @test disjoint_boxes(singles) == out
        end
    end
    @testset "A plan does not depend on the order of its schedule's groups" begin
        forest, fast = clock_case(2, :levels; N=8, clock_faces(2, :mixed)...)
        clocks = BlockClocks(forest; fast=fast)
        plans = map((false, true)) do reversed
            fs, s = clock_set(forest, 2, 4)
            reversed && foreach(reverse!, [[s.unify, s.phase1]; s.phase2])
            SubcyclePlan(fs, s, clocks; tableau=CLOCK_RK4, reach=2)
        end
        sets(plan) = [(b.boxlen, b.blocks, b.firsts) for w in plan.stages
                      for p in (w.evaluate, w.value) for b in p.batches]
        @test sets(plans[1]) == sets(plans[2])
    end
end

# --- The work table ---------------------------------------------------------------

# The mesh of `bench/nested.jl`: a reflecting octant, each level an eighth
# of the one below it, about the origin. In 2D the quadrant of the same.
function nested_forest(N; D=3)
    forest = Forest(ntuple(_ -> 4, D); N=N, reflecting=ntuple(_ -> (true, false), D),
                    extents=ntuple(_ -> (0.0, 32.0), D))
    for l in 1:3
        refine!(forest, filter(k -> level(k) == l - 1 &&
                                    all(e -> e[2] <= 32 / 2^l, block_extent(forest, k)),
                               forest.leaves))
    end
    return balance!(forest)
end

function ratios(forest, r, p, fastest)
    fs, s = clock_set(forest, r, p)
    plan = SubcyclePlan(fs, s, BlockClocks(forest; fast=k -> level(k) >= fastest);
                        tableau=CLOCK_RK4, reach=r)
    w = subcycle_work(plan)
    return fs, s, plan, map(x -> round(x; digits=4),
                            (w.ideal_evaluated / w.global_evaluated,
                             w.evaluated / w.global_evaluated, w.filled / w.global_filled))
end

# RK4 on masks, as the design's table was counted: how many points the
# stages after the first evaluate and their fills write, in the calculation
# of `n` stages whose result is kept at `kept`, for a stencil that reaches
# `r` along the axes and a box of `box` otherwise. A transfer is taken to
# need the bounding box of what is needed of its target. Also what the fill
# before evaluating every primary writes.
function mask_counts(fs::FieldSet{T,D}, s, plan, r, box) where {T,D}
    F, C = cover(plan.fast, fs) .> 0, cover(plan.slow, fs) .> 0
    prim = F .| C
    # Widened along dimension `d` by `q`.
    function widened(K, d, q)
        B = copy(K)
        m = size(K, d)
        for i in 1:q
            selectdim(B, d, (1 + i):m) .|= selectdim(K, d, 1:(m - i))
            selectdim(B, d, 1:(m - i)) .|= selectdim(K, d, (1 + i):m)
        end
        return B
    end
    function fill_back(K)
        need = foldl((B, d) -> widened(B, d, box), 1:D; init=K)
        need = foldl((B, d) -> B .| widened(K, d, r), 1:D; init=need)
        written = 0
        for groups in (reverse(s.phase2)..., s.phase1, s.unify), g in groups
            target = write_box(g.stencils)
            for (t, q) in zip(g.targetblocks, g.sourceblocks)
                v = view(need, target..., Int(t))
                any(v) || continue
                written += length(v)
                source = ntuple(D) do d
                    m = vec(any(v; dims=Tuple(e for e in 1:D if e != d)))
                    starts = g.stencils[d].srcstart[findfirst(m):findlast(m)]
                    Int(minimum(starts)):(Int(maximum(starts)) +
                                          stencilorder(g.stencils[d]) - 1)
                end
                need[source..., Int(q)] .= true
            end
        end
        return need .& prim, written
    end
    evaluated, filled = 0, 0
    for (kept, n) in ((C, 3), (F, 7))
        K = kept
        for _ in 1:n
            evaluated += count(K)
            V, w = fill_back(K)
            filled += w
            K = K .| V
        end
    end
    return evaluated, filled, last(fill_back(prim))
end

# How a fast stage's blocks are shared over the threads. A split worse than
# the best one only costs time, which no other test would notice.
@testset "A balanced split has the smallest busiest range" begin
    # The best over every way of cutting `w` into at most `p` ranges.
    best(w, p) = p == 1 || length(w) <= 1 ? sum(w; init=0) :
                 minimum(max(sum(w[1:i]), best(w[(i + 1):end], p - 1)) for i in 1:length(w))
    for w in ([5, 5, 5, 5], [0, 0, 7, 1, 1, 9, 0, 2], [0, 0, 0], [3], [1, 9, 1, 1, 1, 1]),
        p in (1, 2, 3, 5, 9)

        chunks = TreeAMR.balanced_chunks(w, p)
        @test length(chunks) <= p && reduce(vcat, chunks) == eachindex(w)
        @test maximum(r -> sum(w[r]), chunks) == best(w, p)
    end
    @test isempty(TreeAMR.balanced_chunks(Int[], 3))
    # Many small ones come out even to within one of them.
    w = [mod(7i, 17) + 1 for i in 1:800]
    @test maximum(r -> sum(w[r]), TreeAMR.balanced_chunks(w, 64)) <= cld(sum(w), 64) + 17
end

@testset "The work of a step" begin
    # What decides whether subcycling is worth running on a mesh.
    # The report's numbers are what a user decides by, so they are pinned: in
    # 2D, and in the gate tier on the mesh the design was judged on.
    @testset "The nested mesh in 2D evaluates less than global stepping" begin
        fs, s, plan, r = ratios(nested_forest(16; D=2), 2, 4, 3)
        @test r == (0.655, 0.6961, 0.7442)
        w = subcycle_work(plan)
        @test w.evaluated == sum(w -> length(w.evaluate), plan.stages)
        @test w.ideal_evaluated == 4 * (length(plan.slow) + 2 * length(plan.fast))
        # On one thread the busiest has it all, every own point of a launch
        # over the whole mesh counted; on many it has at least an even share.
        one, many = subcycle_work(plan; threads=1), subcycle_work(plan; threads=8)
        own = statelength(fs) ÷ fs.nvars
        @test one.busiest_evaluated == w.evaluated - length(plan.stages[1].evaluate) + own
        @test one.global_busiest_evaluated == 8own
        @test (one.busiest_filled, one.global_busiest_filled) == (w.filled, w.global_filled)
        @test many.evaluated == one.evaluated
        @test one.busiest_evaluated / 8 <= many.busiest_evaluated < one.busiest_evaluated / 4
        @test one.busiest_filled / 8 <= many.busiest_filled < one.busiest_filled
        @test_throws "at least 1" subcycle_work(plan; threads=0)
    end
    @tier :gate @testset "The nested mesh evaluates 0.70 of global stepping" begin
        forest = nested_forest(16)
        fs, s, plan, r = ratios(forest, 3, 6, 3)
        @test nblocks(fs) == 232
        @test r == (0.6386, 0.6975, 0.7541)
        # Making more levels fast costs more.
        @test ratios(forest, 3, 6, 2)[4] == (0.7591, 0.8180, 0.8800)
        @test ratios(forest, 3, 6, 1)[4] == (0.8795, 0.9384, 1.0059)
        # Printed, not asserted, since a laptop's timings are not reliable:
        # building a plan should cost less than its schedule.
        clocks = plan.clocks
        ops = s.operators
        best(f) = minimum(@elapsed(f()) for _ in 1:5)
        t = best(() -> GhostSchedule(fs, ops))
        u = best(() -> SubcyclePlan(fs, s, clocks; tableau=CLOCK_RK4, reach=3))
        @info "bench/nested.jl's mesh, N = 16: the plan takes $(round(1000u; digits=1)) ms, " *
              "its schedule $(round(1000t; digits=1)) ms, at $(Threads.nthreads()) thread(s)"
    end
    # The design's table was counted on masks, for a stencil that reaches a
    # box one point narrower than its axes, and against a global fill
    # without the transfers that stencil never reads. The same count here
    # gives the table. A plan widens by the whole box, which evaluates at
    # most 0.7% of global stepping more, and measures against the fill as it
    # is.
    @tier :gate @testset "The counts of the design's table" begin
        nested, box = nested_forest(16), clock_forest(3; N=16, clock_faces(3, :periodic)...)
        for (forest, fastest, r, p, evaluated, filled) in
            ((nested, 3, 1, 4, 0.66, 0.73), (nested, 3, 2, 6, 0.68, 0.73),
             (nested, 3, 3, 6, 0.70, 0.76), (box, 1, 1, 4, 0.85, 1.15),
             (box, 1, 3, 6, 1.04, 1.19))

            fs, s, plan, planned = ratios(forest, r, p, fastest)
            all8 = 8 * plan.nprimaries
            star, starfill, starglobal = mask_counts(fs, s, plan, r, r - 1)
            full, fullfill, _ = mask_counts(fs, s, plan, r, r)
            @test abs((plan.nprimaries + star) / all8 - evaluated) < 0.006
            @test abs((starglobal + starfill) / (8starglobal) - filled) < 0.006
            w = subcycle_work(plan)
            n = sum(x -> x.evaluated, w.stages[2:end])
            @test star <= n <= full
            @test n - star < 0.007all8
            @test sum(x -> x.filled, w.stages[2:end]) <= fullfill
        end
    end
end
