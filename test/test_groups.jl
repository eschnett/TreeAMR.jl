# The test files, the tier of each, and how a run splits them over
# processes ("Tiers" and "Processes and the core budget" in CODE.md,
# TESTING.md for the rules). Every test file runs on its own after the helper files, so any
# split of them is a correct one: the weights below only balance it.

# The helper files every test process includes, in this order: the
# oracles and the two test applications first, then the definitions split
# off from test files (`helpers/`), which call nothing at include time.
const TEST_HELPERS = ["oracles.jl", "ghost_oracles.jl", "wave.jl", "burgers.jl",
                      "helpers/ghost.jl", "helpers/centering.jl", "helpers/reflect.jl",
                      "helpers/rotate.jl", "helpers/interpolate.jl",
                      "helpers/partition.jl", "helpers/exchange.jl",
                      "helpers/regrid_exchange.jl", "helpers/state.jl",
                      "helpers/walls.jl", "helpers/patch.jl", "helpers/glue.jl",
                      "helpers/ball.jl", "helpers/pending.jl"]

# A test file: its seconds at one thread, compilation included (the
# weight a split balances), the first tier that runs it, and
# whether it starts subprocesses of its own, which count against the core
# budget. A file in the quick tier may still leave testsets to a later
# tier (`@tier`). A new file starts in `:quick`, and moves when the quick
# run is measured over its budget (TESTING.md, "Budgets").
testfile(name, seconds, tier=:quick; spawns=false) = (; name, seconds, tier, spawns)

# Every test file in the order a single process runs them. The seconds
# are those of the gate's bounds-checked run on Symmetry (an EPYC node,
# `--check-bounds=yes`, the files in sixteen groups, 2026-12-02), which is
# close to what a GitHub runner takes; a laptop without bounds checks
# takes a third to a half. They need refreshing only when the groups come
# out badly unbalanced.
const TEST_FILES = [testfile("tree_tests", 18),
                    testfile("ghost_tests", 110),
                    testfile("centering_tests", 117),
                    testfile("element_tests", 156, :gate),
                    testfile("position_tests", 149, :gate),
                    testfile("closed_tests", 285, :gate),
                    testfile("reflect_tests", 127, :gate),
                    testfile("outflow_tests", 48),
                    testfile("rotate_tests", 172, :gate),
                    testfile("halfturn_tests", 154, :gate),
                    testfile("seam_tests", 442, :gate),
                    testfile("patch_tests", 94, :gate),
                    testfile("symmetry_tests", 91, :gate),
                    testfile("interpolate_tests", 127),
                    testfile("element_interpolate_tests", 69, :gate),
                    testfile("atlas_tests", 36, :gate),
                    testfile("glue_tests", 29, :gate),
                    testfile("glue_ball_tests", 40, :gate),
                    testfile("glue_lagrange_tests", 63, :gate),
                    testfile("glue_exchange_tests", 64, :gate),
                    testfile("glue_closed_tests", 22, :gate),
                    testfile("interface_tests", 17),
                    testfile("partition_tests", 33),
                    testfile("exchange_tests", 195, :gate),
                    testfile("regrid_exchange_tests", 161, :gate),
                    testfile("interpolate_exchange_tests", 137, :gate),
                    testfile("allvariables_tests", 49),
                    testfile("state_tests", 37),
                    testfile("fold_tests", 32),
                    testfile("regrid_tests", 60),
                    testfile("bounded_tests", 153, :gate),
                    testfile("staggered_conservative_tests", 45),
                    testfile("relative_tests", 28),
                    testfile("wave_tests", 40),
                    testfile("wave_cell_tests", 40),
                    testfile("unified_tests", 61),
                    testfile("burgers_tests", 56),
                    testfile("imex_tests", 25, :gate),
                    testfile("type_tests", 115, :gate),
                    testfile("thread_tests", 218; spawns=true),
                    testfile("mpi_tests", 45; spawns=true),
                    testfile("gpu_tests", 309, :gate)]

# The files this run's tier holds, and those it leaves out.
tier_files() = filter(f -> tier_runs(f.tier), TEST_FILES)
left_out_files() = [f.name => f.tier for f in TEST_FILES if !tier_runs(f.tier)]

# The test files named on the command line, with or without `.jl` and a
# `test/` prefix, checked against the list so that a typo fails at once
# rather than after the helpers have loaded. A file named is run whatever
# its tier.
function selected_test_files(args)
    names = [replace(basename(a), r"\.jl$" => "") for a in args]
    known = [f.name for f in TEST_FILES]
    for n in names
        n in known ||
            throw(ArgumentError("$n is not a test file of this suite; the files are " *
                                join(known, ", ")))
    end
    return names
end

# The cores set aside for the process that runs the files with
# subprocesses, where it runs beside the groups: the three MPI jobs' six
# ranks, the thread workload's four threads, and the two that wait.
const SPAWNING_CORES = 12

# How a run is laid out within its core budget (`core_budget`, three
# unless `TREE_TEST_CORES` says otherwise): the plain files in groups, one
# process a group, and the files that start subprocesses in a process of
# their own, after the groups, so that its subprocesses do not come on top
# of them. On a budget of twice `SPAWNING_CORES` or more that process runs
# beside the groups instead. A group lighter than a minute of weight is
# not worth a process, since each pays the shared compilation again.
# `TREEAMR_TEST_GROUPS` sets the number of groups by hand.
function suite_plan(files; budget=core_budget(), threads=Threads.nthreads(), env=ENV)
    plain = [f for f in files if !f.spawns]
    spawning = [f.name for f in files if f.spawns]
    beside = !isempty(spawning) && !isempty(plain) && budget >= 2 * SPAWNING_CORES
    processes, each = split_budget(beside ? budget - SPAWNING_CORES : budget, threads)
    choice = get(env, "TREEAMR_TEST_GROUPS", "")
    n = if isempty(choice)
        min(processes, max(1, sum(f -> f.seconds, plain; init=0) ÷ 60))
    else
        m = tryparse(Int, choice)
        m !== nothing && m >= 1 ||
            throw(ArgumentError("TREEAMR_TEST_GROUPS must be a positive integer, the " *
                                "number of processes to run the plain files in; got " *
                                choice))
        m
    end
    return (; groups=pack_groups(plain, n), spawning, beside, threads=each, budget)
end

# The files split into `n` groups: heaviest first, each into the group
# with the least weight so far, ties to the lowest group; within a group
# the files keep the serial order. Deterministic, so a failure reproduces
# in the same group.
function pack_groups(files, n)
    n >= 1 || throw(ArgumentError("a suite runs in at least one group; got $n"))
    order = sortperm([f.seconds for f in files]; rev=true, alg=MergeSort)
    loads = zeros(Int, n)
    members = [Int[] for _ in 1:n]
    for i in order
        g = argmin(loads)
        push!(members[g], i)
        loads[g] += files[i].seconds
    end
    return [[files[i].name for i in sort(m)] for m in members if !isempty(m)]
end

# One process running `files`: `runtests.jl <files…>` with this process's
# flags (`Base.julia_cmd()` carries `--check-bounds` and `--code-coverage`
# but not the threads), its project and `threads` threads. Its output goes
# to a file the child writes directly, so that stdout and stderr
# interleave as on a terminal.
function start_test_process(label, files, threads)
    project = Base.active_project()
    script = joinpath(@__DIR__, "runtests.jl")
    path, io = mktemp()
    counts = "$threads,$(Threads.nthreads(:interactive))"
    cmd = `$(Base.julia_cmd()) --threads=$counts --project=$project $script $files`
    proc = run(pipeline(cmd; stdout=io, stderr=io); wait=false)
    return (; label, files, proc, path, io, start=time())
end

# Waits for `jobs`, reporting each as it finishes: its files, its wall
# time and its output. A process passes if it exits successfully, which a
# failing or erroring test prevents.
function collect_test_processes(jobs)
    finished = Channel{Any}(length(jobs))
    for j in jobs
        errormonitor(@async (wait(j.proc); put!(finished, j)))
    end
    for _ in jobs
        j = take!(finished)
        close(j.io)
        seconds = round(Int, time() - j.start)
        println("\n── $(j.label), $seconds s: ", join(j.files, " "))
        print(read(j.path, String))
        flush(stdout)          # before the summary's stderr, under `Pkg.test`
        rm(j.path; force=true)
        @test success(j.proc)
    end
    return nothing
end

# Runs the suite as `plan` lays it out. This process only starts the
# others and waits: it has loaded neither the package nor the helpers, so
# it does not count against the budget.
function run_suite(plan)
    (; groups, spawning, beside, threads) = plan
    running = Any[]
    atexit() do
        for j in running
            process_running(j.proc) && kill(j.proc)
        end
    end
    start(label, files) = (push!(running, start_test_process(label, files, threads));
                           last(running))
    jobs = [start("Group $i of $(length(groups))", files)
            for (i, files) in enumerate(groups)]
    label = "The files with subprocesses"
    beside && push!(jobs, start(label, spawning))
    collect_test_processes(jobs)
    !beside && !isempty(spawning) && collect_test_processes([start(label, spawning)])
    return nothing
end
