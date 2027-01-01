# Multi-threading (M5).
#
# Two things are asserted here. The host-side helpers partition work
# correctly and thread-safely, and — the milestone's acceptance test —
# a complete cycle produces *bit-identical* results whatever thread
# count Julia was started with. For the state vector, the leaf array,
# the schedule and the max norm that is what `CODE.md` promises: every
# parallel loop writes to its own slot. For the two floating-point sums
# in the digest (`l2`, `mass`) `CODE.md` promises roundoff only, since
# M8; they come out exact because the CPU fold sums its per-block
# partials in block order, and they are the lines to give a tolerance
# if that fold is ever reassociated. Everything else must stay exact —
# that is the race detector.

using TreeAMR: threadchunks, threaded_foreach, threaded_chunks, TransferGroup, ntransfers
using KernelAbstractions: @kernel, @index, CPU

@testset "Thread chunks tile 1:n without gaps or overlap" begin
    # A chunking that dropped or repeated an index would corrupt a
    # schedule rather than merely slow it down, so this is checked for
    # its own sake and not only through the loops that use it.
    for n in 0:37
        chunks = threadchunks(n)
        @test sum(length, chunks; init=0) == n
        @test all(!isempty, chunks)
        @test vcat(collect.(chunks)...) == collect(1:n)
        @test length(chunks) <= max(Threads.nthreads(), 1)
        @test length(chunks) <= max(n, 1)
        # Balanced to within one item, so no task does twice the work.
        isempty(chunks) ||
            @test maximum(length, chunks) - minimum(length, chunks) <= 1
    end
    @test threadchunks(0) == UnitRange{Int}[]
    @test threadchunks(1) == [1:1]
end

@testset "Threaded loops visit every index exactly once" begin
    for n in (0, 1, 3, 100, 1000)
        seen = zeros(Int, n)
        threaded_foreach(n) do i
            seen[i] += 1
        end
        @test all(==(1), seen)
    end
end

@testset "An error in a threaded loop arrives unwrapped" begin
    # The package's ArgumentErrors say *why* something is wrong, and
    # tests match on that text. Raising one on a worker task must not
    # bury it inside a TaskFailedException.
    err = try
        threaded_foreach(200) do i
            i == 137 && throw(ArgumentError("the reason, stated plainly"))
        end
        nothing
    catch e
        e
    end
    @test err isa ArgumentError
    @test occursin("stated plainly", err.msg)
end

@testset "Prolongation groups are homogeneous in target level: D=$D" for D in (1, 2, 3)
    # A regression guard. Prolongations used to be batched by direction
    # and child offset alone, so targets at different levels landed in
    # one group, which was then filed under whichever level happened to
    # be recorded last. That silently defeats the coarsest-target-first
    # sweep phase 2 exists for — a prolongation may read its coarse
    # source's own prolongated ghosts.
    forest = nested_forest(Val(D))
    @test length(unique(level.(forest.leaves))) >= 3

    schedule = GhostSchedule(FieldSet(forest, 1; G=1),
                             Operators(prolongation=2, restriction=2))
    @test issorted(schedule.levels)
    @test length(schedule.phase2) == length(schedule.levels)
    @test length(schedule.levels) >= 2

    for (sweep, lvl) in zip(schedule.phase2, schedule.levels)
        for group in sweep
            @test group.kind === :prolong
            @test ntransfers(group) > 0
            for t in group.targetblocks
                @test level(forest.leaves[t]) == lvl
            end
        end
    end

    # Every prolongation in the schedule is still present exactly once.
    prolongations = sum(g -> ntransfers(g), Iterators.flatten(schedule.phase2); init=0)
    expected = 0
    for k in forest.leaves, δ in alldirections(Val(D))
        nbrs = neighbor_keys(forest, k, δ)
        isempty(nbrs) && continue
        level(first(nbrs)) < level(k) && (expected += 1)
    end
    @test prolongations == expected
end

@testset "fill_by_coordinates! reproduces coordinates exactly: D=$D" for D in (1, 2, 3)
    # The kernel computes positions from the per-block origin and
    # spacing arrays rather than from the tree; it has to land on the
    # same floating-point value `coordinates` gives, not merely a close
    # one, or ghost exchange and boundary hooks would disagree at the
    # last bit. Checked at two ghost widths, since the two expressions
    # cancel `G` differently: the kernel never forms it, `coordinates`
    # subtracts it.
    forest = nested_forest(Val(D); N=4)
    f = (x, v) -> sum(x) + 100v
    for G in (1, 2)
        fs = FieldSet(forest, 2; G=G)
        fill_by_coordinates!(f, fs)

        N = forest.N
        interior = CartesianIndices(ntuple(_ -> (G + 1):(G + N), D))
        identical = all(1:nblocks(fs)) do b
            all(1:fs.nvars) do v
                block = blockview(fs, b, v)
                all(idx -> block[idx] === f(coordinates(fs, b, Tuple(idx)), v), interior)
            end
        end
        @test identical
    end
end

@testset "Every transfer group lists its targets in block order: D=$D" for D in (1, 2, 3)
    # The ghost fill, the interface fixup and the regrid transfer give
    # each thread the transfers whose target block it owns, found by
    # bisection in `targetblocks`. A group whose targets were out of
    # order would have transfers silently skipped and their ghosts left
    # stale, so the order every builder produces is asserted for all
    # three kinds of schedule.
    forest = nested_forest(Val(D))
    ops = Operators(prolongation=2, restriction=2)
    schedule = GhostSchedule(FieldSet(forest, 1; G=1), ops)
    ghostgroups = vcat(schedule.phase1, schedule.phase2...)
    @test length(ghostgroups) > 1
    @test all(g -> issorted(g.targetblocks), ghostgroups)

    isched = UnifySchedule(FieldSet(forest, 1; G=0, centering=facecentered(D, 1)))
    facegroups = isched.unify
    @test sum(ntransfers, facegroups; init=0) > 0
    @test all(g -> issorted(g.targetblocks), facegroups)

    finest = maxlevel(forest)
    flags = [level(k) == finest ? Coarsen : level(k) == 0 ? Refine : Keep
             for k in forest.leaves]
    newleaves = complete_marks(forest, flags)
    groups = TreeAMR.transfer_groups(Float64, forest, ntuple(_ -> 1, D),
                                     ntuple(_ -> 0, D), copy(forest.leaves), newleaves,
                                     ops, CPU(); P=0)
    @test Set(g.kind for g in groups) == Set((:copy, :prolong, :restrict))
    @test all(g -> issorted(g.targetblocks), groups)
end

# A stand-in for a kernel: `launch_by_owner!` calls
# `kernel(backend)(args...; ndrange, …)`, and this records the thread
# that made each call, its ndrange and its workgroup size. A kernel
# itself cannot say which thread runs it: device code has no
# `threadid` (M18).
struct LaunchRecorder
    calls::Vector{Tuple{Int,Any,Any}}
    lock::ReentrantLock
end
LaunchRecorder() = LaunchRecorder(Tuple{Int,Any,Any}[], ReentrantLock())
function (r::LaunchRecorder)(backend)
    return function (args...; ndrange, workgroupsize=nothing)
        @lock r.lock push!(r.calls, (Threads.threadid(), ndrange, workgroupsize))
        return nothing
    end
end

# A stand-in kernel whose own workgroup cap is `cap` work-items: PoCL
# refuses a larger workgroup with this `ArgumentError` before the launch.
struct CappedRecorder
    cap::Int
    calls::Vector{Tuple{Int,Any,Any}}
end
CappedRecorder(cap) = CappedRecorder(cap, Tuple{Int,Any,Any}[])
(r::CappedRecorder)(backend) = r
function (r::CappedRecorder)(args...; ndrange, workgroupsize=nothing)
    push!(r.calls, (Threads.threadid(), ndrange, workgroupsize))
    prod(workgroupsize) > r.cap && throw(ArgumentError(
        "Work-group size $workgroupsize has more than $(r.cap) work-items, the maximum " *
        "for this kernel"))
    return nothing
end

@testset "Every per-block pass runs a block on the thread that owns it" begin
    # The block-ownership policy (CODE.md, "What one process loses"):
    # block `b` belongs to the thread whose chunk of
    # `threadchunks(nblocks)` contains it, and the host loops and the
    # kernel launches must both put it there, since data that changes
    # core from one pass to the next streams at a fraction of the rate
    # on a many-core node. Only a threaded run can tell the difference;
    # single-threaded, everything runs on the calling thread. The
    # launches are checked as `launch_by_owner!` makes them, since a kernel
    # cannot name its thread (M18).
    forest = nested_forest(Val(2))
    fs = FieldSet(forest, 1; G=1)
    nb = nblocks(fs)
    owner = fill(Threads.threadid(), nb)
    if Threads.nthreads() > 1
        offset = Threads.threadpoolsize(:interactive)
        for (c, range) in enumerate(threadchunks(nb))
            owner[range] .= offset + c
        end
    end

    seen = zeros(Int, nb)
    threaded_chunks(nb) do _, range
        for b in range
            seen[b] = Threads.threadid()
        end
    end
    @test seen == owner
    seen .= 0
    TreeAMR.owner_foreach(nb) do _, range
        for b in range
            seen[b] = Threads.threadid()
        end
    end
    @test seen == owner

    # One launch, a block per workgroup, which PoCL splits as
    # `threadchunks` does; a block over the cap in slabs of whole leading
    # axes.
    N = forest.N
    r = LaunchRecorder()
    TreeAMR.launch_by_owner!(r, CPU(); ndrange=(N, N, nb))
    @test r.calls == [(Threads.threadid(), (N, N, nb), (N, N, 1))]
    @test TreeAMR.owner_workgroup((32, 32, 32), 4096, true) == (32, 32, 4)
    @test TreeAMR.owner_workgroup((16, 16, 16), 4096, true) == (16, 16, 16)
    @test TreeAMR.owner_workgroup((5000,), 4096, false) == (4096,)
    # A kernel whose own cap is lower is launched again with half the
    # work-items until it fits, and the next launch starts from what fit.
    c = CappedRecorder(N + 1)
    TreeAMR.launch_by_owner!(c, CPU(); ndrange=(N, N, nb))
    fit = last(c.calls)[3]
    @test length(c.calls) > 1 && prod(fit) <= N + 1 && last(fit) == 1
    @test all(call -> prod(call[3]) > N + 1, c.calls[1:(end - 1)])
    n = length(c.calls)
    TreeAMR.launch_by_owner!(c, CPU(); ndrange=(N, N, nb))
    @test length(c.calls) == n + 1 && last(c.calls)[3] == fit
end

@testset "A launch that calls the application's functions has whole workgroups" begin
    # Under PoCL the last bit of a `cos` depends on whether the compiler
    # vectorized the kernel, which depends on the workgroup and on whether the
    # launch has a partial one ("The CPU backend" in CODE.md). So those
    # launches take a workgroup that follows from one block's extents and
    # tiles it, whatever the thread count and the number of blocks. Most
    # machines give the same bits either way; the shapes are checked here on
    # every one.
    tiles(ext, cap) = (wg = TreeAMR.owner_workgroup(ext, cap, true);
                       all(iszero, ext .% wg) && 1 <= prod(wg) <= cap)
    for cap in (64, 7, 1)
        @test all(n -> all(ext -> tiles(ext, cap),
                           ((n,), (n, n, n), (n, 2, n, 3), (2, n, 5))), 1:130)
    end
    @test TreeAMR.owner_workgroup((17, 17, 17), 64, true) == (17, 1, 1)
    @test TreeAMR.owner_workgroup((9, 9, 2), 64, true) == (9, 3, 1)
    # No slab ends in an extent of 2, in which PoCL does not finish compiling
    # a heavy kernel (AMR-25, TreeGRRMHD's tabulated initial state on `20³`):
    # one row instead. A 2 before a longer extent stays.
    ends_in_two(ext, cap) = (i = findlast(>(1), TreeAMR.owner_workgroup(ext, cap, true));
                             i !== nothing && TreeAMR.owner_workgroup(ext, cap, true)[i] == 2)
    for cap in (4096, 64, 32, 7, 2, 1)
        @test !any(n -> any(ext -> ends_in_two(ext, cap),
                            ((n,), (n, n), (n, n, n), (n, 2, n), (2, n, n), (n, n, 2))), 1:130)
    end
    @test TreeAMR.owner_workgroup((20, 20, 20), 64, true) == (20, 1, 1)
    @test TreeAMR.owner_workgroup((32, 32, 32), 64, true) == (32, 1, 1)
    @test TreeAMR.owner_workgroup((2, 20, 20), 64, true) == (2, 20, 1)
    @test TreeAMR.owner_workgroup((2, 2, 2), 64, true) == (1, 1, 1)
    # The package's own copies and sums give the same bits however they are
    # split, and keep the larger workgroup.
    @test TreeAMR.owner_workgroup((17, 17, 17), 64, false) == (17, 3, 1)
    for nb in (1, 5, 12)
        r = LaunchRecorder()
        TreeAMR.launch_by_owner!(r, CPU(); ndrange=(17, 17, 17, nb))
        @test only(r.calls)[3] == (17, 1, 1, 1)
        r = LaunchRecorder()
        TreeAMR.launch_by_owner!(r, CPU(); ndrange=(17, 17, 17, nb), whole=false)
        @test only(r.calls)[3] == (17, 3, 1, 1)
    end
end

@testset "Per-block passes still run inside a caller's own threaded loop" begin
    # The owner loop behind `launch_by_owner!` and the fill is `@threads
    # :static`, which refuses to run inside another threaded region, so
    # there the loop has to fall back to the calling task rather
    # than throw; and `threaded_chunks` uses sticky tasks of its own
    # precisely so that it nests. Both must give the same answer as the
    # unnested call.
    forest = nested_forest(Val(2))
    fs = FieldSet(forest, 1; G=1)
    schedule = GhostSchedule(fs, Operators(prolongation=2, restriction=2))
    step!() = (fill_by_coordinates!((x, v) -> x[1] + 2x[2], fs); fill_ghosts!(fs, schedule))
    fs.work .= 0
    step!()
    expected = copy(fs.work)
    fs.work .= 0
    Threads.@threads :static for i in 1:Threads.nthreads()
        i == 1 && step!()
    end
    @test fs.work == expected

    visits = zeros(Int, 12, 12)
    threaded_foreach(12) do i
        threaded_foreach(12) do j
            visits[i, j] += 1
        end
    end
    @test all(==(1), visits)
end

@testset "Results are bit-identical across thread counts" begin
    # The acceptance test for M5. The thread count is a command-line
    # argument to Julia, so the only way to vary it is to run the
    # workload in subprocesses; `test/thread_workload.jl` prints a
    # digest of the state vector, the leaf array, the schedule shape,
    # and the reductions after a full adapt/evolve/regrid/evolve cycle
    # in D = 1, 2, 3, periodic and not; and (M17) the fill across glued
    # faces, on the annulus, a pair of patches with swapped and reversed
    # axes, and a cubed-sphere shell.
    script = joinpath(@__DIR__, "thread_workload.jl")
    # The *active* environment, not `test/`: under `Pkg.test` the tests
    # run in a sandbox, and `test/` may have no manifest at all.
    project = Base.active_project()
    # The quick tier runs the workload's quick cycles only (TESTING.md).
    args = tier_runs(:gate) ? String[] : ["quick"]
    run_with(n) = read(`$(Base.julia_cmd()) --threads=$n --project=$project $script
                        $args`, String)

    serial = run_with(1)
    @test occursin("state", serial)
    @test count(==('\n'), serial) >= 4
    # The second thread count within the core budget (three on a laptop).
    @test run_with(max(2, min(4, core_budget()))) == serial
    # What the full workload's lines show beyond the comparison.
    if tier_runs(:gate)
        # The forests of patches ran, and the glue turned what it should: the
        # annulus' identity glue nothing, the laid-out pair's transfers in both
        # phases, the sphere's in its one.
        lines = split(serial, '\n')
        turned(tag) = parse.(Int, split(only(filter(startswith("$tag schedule "),
                                                    lines)))[(end - 1):end])
        @test all(t -> turned(t) == [0, 0], ("PR2c", "PR2v", "PR2e"))
        @test all(>(0), turned("PL2c"))
        @test turned("PS3e")[1] > 0
        # Every state printed after its steps is unified bit for bit ("Copies
        # in a state" in CODE.md).
        @test count(l -> occursin(r" unified true$", l), lines) >= 12
        @test !any(l -> occursin(r" unified false$", l), lines)
        @test count(contains(" clocks state "), lines) ==
              count(contains(r" clocks state .* finite true "), lines) == 3
    end
end
