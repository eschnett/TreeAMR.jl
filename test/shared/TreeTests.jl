# What the test suites of the Tree* packages share (TESTING.md): the tier a
# run is in, the markers that assign a testset or an iteration of one to a
# tier, the core budget a run sizes itself by, the machine-wide lock, the
# layout of a suite's files over processes, and the report of where the
# time went. A helper, not a test. TreeAMR's `runtests.jl` includes it
# first, and another package's includes it from the TreeAMR it tests
# against, which ships its `test/` directory:
#
#     include(joinpath(pkgdir(TreeAMR), "test", "shared", "TreeTests.jl"))
#     using .TreeTests
#
# It uses Base and `Test` only, so that every test environment can load
# it. Its exported names are an interface to the other packages' suites: a
# change to one reaches them with the next TreeAMR release ("Shared test
# code" in TESTING.md).

module TreeTests

using Test

export @tier, @tier_each, set_tier!, test_tier, tier_runs, report_left_out,
       core_budget, split_budget, with_test_lock, timed, report_times, report_outcome,
       testfile, tier_files, left_out_files, unlisted_test_files, selected_test_files,
       suite_plan, suite_processes, run_suite

# --- tiers -----------------------------------------------------------------
#
# The tiers are nested, each holding the one before it: `quick` is sized
# for one job on a GitHub runner, `gate` for ten minutes on a cluster node,
# and `full` is every test. A run is in one tier and runs every test
# marked with that tier or an earlier one.

const TIERS = (:quick, :gate, :full)

const TIER = Ref(:quick)
const TIER_VARIABLE = Ref("")
const PACKAGE = Ref("")
const LEFT_OUT = Pair{String,Symbol}[]

function tier_index(tier::Symbol)
    i = findfirst(==(tier), TIERS)
    i === nothing &&
        throw(ArgumentError("$(repr(tier)) is not a test tier; the tiers are " *
                            join(TIERS, ", ", " and ") * ", each holding the one before"))
    return i
end

"""
    set_tier!(package; env=ENV)

Read this run's tier from `<PACKAGE>_TEST_TIER` (`TREEAMR_TEST_TIER` for
`"TreeAMR"`) and return it. Unset, the tier is `quick`: a bare `Pkg.test()`
must be safe to start on any machine, so the larger tiers are asked for by
name.
"""
function set_tier!(package::AbstractString; env=ENV)
    variable = uppercase(package) * "_TEST_TIER"
    choice = get(env, variable, "quick")
    Symbol(choice) in TIERS ||
        throw(ArgumentError("$variable=$choice: the tiers are quick (the default, " *
                            "what GitHub and the laptop run), gate (a cluster, before " *
                            "a merge) and full (everything)"))
    TIER_VARIABLE[] = variable
    PACKAGE[] = package
    TIER[] = Symbol(choice)
    return TIER[]
end

"The tier this run is in."
test_tier() = TIER[]

"Whether this run includes the tests marked `tier`."
tier_runs(tier::Symbol) = tier_index(tier) <= tier_index(TIER[])

# The name of the testset in `@testset …`, as written: a literal string, or
# an interpolated one with its `\$(…)` left in, since the names of a
# testset left out are listed without evaluating anything it would.
function testset_name(ex)
    for arg in ex.args[2:end]
        arg isa String && return arg
        if arg isa Expr && arg.head === :string
            return join(map(p -> p isa String ? p : "\$($p)", arg.args))
        end
    end
    return nothing
end

function left_out!(name, tier)
    push!(LEFT_OUT, name => tier)
    return nothing
end

"""
    @tier :gate @testset "name" begin … end

The testset in a run whose tier holds `tier`. In an earlier tier it is a
testset of the same name holding one skipped test, which the summary
counts as broken, and `report_left_out` names it: a green tick claims no
more than it ran. The body is not evaluated there, and neither is a `for`
of the testset, so the testset needs a name written as a string.
"""
macro tier(tier, ex)
    ex isa Expr && ex.head === :macrocall && ex.args[1] === Symbol("@testset") ||
        error("@tier marks a `@testset`: `@tier :gate @testset \"name\" begin … end`")
    name = testset_name(ex)
    name === nothing &&
        error("@tier needs a testset whose name is written as a string, so that a " *
              "tier which leaves it out can still name it")
    return quote
        if tier_runs($(esc(tier)))
            $(esc(ex))
        else
            left_out!($name, $(esc(tier)))
            @testset $name begin
                @test_skip "left out of this tier"
            end
        end
    end
end

"""
    @tier_each tier @testset "name \$x" for x in xs … end

A tier per iteration of a `for` testset. `tier` is an expression of the
loop variables, evaluated for each iteration: an iteration whose tier
this run holds runs, and one it does not is a testset of the same name
holding one skipped test, which `report_left_out` lists with its name
interpolated. The quick tier keeps a claim at its cheapest instantiation
this way, and leaves the others to the gate:

    @tier_each (D == 1 ? :quick : :gate) @testset "Converges in \$(D)D" for D in 1:3
"""
macro tier_each(tier, ex)
    ex isa Expr && ex.head === :macrocall && ex.args[1] === Symbol("@testset") &&
        ex.args[end] isa Expr && ex.args[end].head === :for ||
        error("@tier_each marks a `for` testset: `@tier_each (D == 1 ? :quick : " *
              ":gate) @testset \"name \$D\" for D in (1, 2) … end`")
    name = nothing
    for arg in ex.args[2:(end - 1)]
        if arg isa String || (arg isa Expr && arg.head === :string)
            name = arg
            break
        end
    end
    name === nothing &&
        error("@tier_each needs a testset whose name is written as a string, so " *
              "that an iteration which is left out can still be named")
    loop = ex.args[end]
    body = loop.args[2]
    t = gensym("tier")
    skip = Expr(:macrocall, GlobalRef(Test, Symbol("@test_skip")), __source__,
                "left out of this tier")
    loop.args[2] = quote
        $t = $tier
        if $(GlobalRef(@__MODULE__, :tier_runs))($t)
            $body
        else
            $(GlobalRef(@__MODULE__, :left_out!))($name, $t)
            $skip
        end
    end
    return esc(ex)
end

"""
    report_left_out(io=stdout; files=())

List what this run's tier left out: the test `files` given as
`name => tier` pairs, and the testsets `@tier` skipped.
"""
function report_left_out(io::IO=stdout; files=())
    left = [collect(Pair{String,Symbol}, files); LEFT_OUT]
    isempty(left) && return nothing
    println(io, "\nThe $(TIER[]) tier left out $(length(left)) test file(s) and ",
            "testset(s); $(TIER_VARIABLE[])=gate or full runs them:")
    for (name, tier) in left
        println(io, "  [", tier, "] ", name)
    end
    flush(io)
    return nothing
end

# --- the core budget -------------------------------------------------------
#
# A run sizes itself by a budget of cores, not by the machine it finds
# itself on: three unless `TREE_TEST_CORES` says otherwise, which is what a
# laptop can give a test run while it is used for something else. A
# cluster job and a CI runner state their own.

"""
    core_budget(; env=ENV)

How many cores this run may keep busy: `TREE_TEST_CORES`, or 3. Every
process that works counts, the ranks of an MPI job and the subprocesses a
test starts among them; a process that only waits for its children does
not.
"""
function core_budget(; env=ENV)
    choice = get(env, "TREE_TEST_CORES", "")
    isempty(choice) && return 3
    n = tryparse(Int, choice)
    n !== nothing && n >= 1 ||
        throw(ArgumentError("TREE_TEST_CORES must be a positive integer, the number " *
                            "of cores the test run may keep busy; got $choice"))
    return n
end

"""
    split_budget(budget, threads) -> (processes, threads)

How many test processes fit the budget, and the threads of each. The
suites are bound by compilation, which is serial within a process, so a
run asked for one thread gets as many processes as the budget has cores;
a run asked for more threads keeps them, up to the budget, and gets the
processes that fit.
"""
function split_budget(budget::Integer, threads::Integer)
    each = clamp(threads, 1, budget)
    return (max(1, budget ÷ each), each)
end

# --- the lock --------------------------------------------------------------
#
# One test run at a time on a machine, across every session and every
# repository: a budget per run does not bound the machine when several
# runs start at once. The lock is a directory, since `mkdir` either
# creates it or fails, holding its owner's process id.

"""
    lock_path(; env=ENV)

Where the machine-wide lock is, or `nothing` where a run takes none:
`TREE_TEST_LOCK` if set (`0` for none), and otherwise none on a CI runner
or inside a Slurm job, whose runs are meant to share a node, and
`~/.julia/tree-tests.lock` anywhere else.
"""
function lock_path(; env=ENV)
    choice = get(env, "TREE_TEST_LOCK", "")
    choice == "0" && return nothing
    isempty(choice) || return choice
    (haskey(env, "CI") || haskey(env, "SLURM_JOB_ID")) && return nothing
    return joinpath(homedir(), ".julia", "tree-tests.lock")
end

# Whether a process exists: signal 0 delivers nothing and fails with ESRCH
# only where there is none. A process this one may not signal (EPERM, as
# inside a sandbox) exists.
process_exists(pid::Integer) =
    ccall(:uv_kill, Cint, (Cint, Cint), pid, 0) != Base.UV_ESRCH

function lock_holder(path)
    file = joinpath(path, "pid")
    return try
        tryparse(Int, strip(read(file, String)))
    catch
        nothing
    end
end

function try_lock(path)
    try
        mkdir(path)
    catch err
        err isa Base.IOError && err.code == Base.UV_EEXIST && return false
        rethrow()
    end
    write(joinpath(path, "pid"), string(getpid()))
    return true
end

# A lock left by a run that was killed: its process is gone, or it never
# wrote its id and the directory is a minute old. Checked twice, so that a
# run which took the lock in between keeps it; what is left of that race
# costs two runs side by side once, not a wrong result.
function stale_lock(path)
    holder = lock_holder(path)
    holder === nothing && return time() - mtime(path) > 60
    return !process_exists(holder)
end

"""
    with_test_lock(f; path=lock_path(), poll=5, io=stderr)

Run `f()` holding the machine-wide test lock, waiting for it first and
saying who holds it. The processes `f` starts run under this lock and take
none of their own.
"""
function with_test_lock(f; path=lock_path(), poll=5, io::IO=stderr)
    path === nothing && return f()
    mkpath(dirname(path))
    told = false
    start = time()
    while !try_lock(path)
        if stale_lock(path) && stale_lock(path)
            rm(path; recursive=true, force=true)
            continue
        end
        if !told
            println(io, "Waiting for the test lock $path, held by process ",
                    something(lock_holder(path), "?"), ": one test run at a time on a ",
                    "machine (TESTING.md). Remove the directory if that process is ",
                    "not a test run.")
            flush(io)
            told = true
        end
        sleep(poll)
    end
    told && println(io, "Got the test lock after $(round(Int, time() - start)) s.")
    previous = get(ENV, "TREE_TEST_LOCK", nothing)
    ENV["TREE_TEST_LOCK"] = "0"
    try
        return f()
    finally
        previous === nothing ? delete!(ENV, "TREE_TEST_LOCK") :
        (ENV["TREE_TEST_LOCK"] = previous)
        rm(path; recursive=true, force=true)
    end
end

# --- where the time went ---------------------------------------------------

const TIMES = Pair{String,Float64}[]

"""
    timed(f, label)

Run `f()` and record its wall time, compilation included, under `label`.
In a process that `run_suite` started, the run's log says at once that
`label` started and, when it ends, how long it took.
"""
function timed(f, label::AbstractString)
    start = time()
    report_progress("$label started")
    try
        return f()
    finally
        seconds = time() - start
        push!(TIMES, String(label) => seconds)
        report_progress("$label ended after $(round(Int, seconds)) s")
    end
end

# One line of progress from a process of the suite, under its group's
# label, for the parent to copy into the log (`follow_progress`). The
# process's own output reaches the log only when it ends, so a run killed
# at its time limit would otherwise not say which file it was in. The
# processes of a suite append to one file, each line in a single write.
function report_progress(line)
    path = get(ENV, "TREE_TEST_PROGRESS", "")
    isempty(path) && return nothing
    open(io -> write(io, "$(get(ENV, "TREE_TEST_GROUP", "")): $line\n"), path, "a")
    return nothing
end

"""
    report_times(io=stdout; processes=1)

Print what `timed` recorded, slowest first, with the total and this
process's peak resident memory: a run over its budget is brought back by
moving tests to a later tier, and this says which.
"""
function report_times(io::IO=stdout; processes::Integer=1)
    isempty(TIMES) && return nothing
    println(io, "\nWall time by test file, tier $(TIER[]), ",
            Threads.nthreads(), " thread(s):")
    for (label, seconds) in sort(TIMES; by=last, rev=true)
        println(io, "  ", lpad(round(Int, seconds), 5), " s  ", label)
    end
    println(io, "  ", lpad(round(Int, sum(last, TIMES)), 5), " s  in all, in ",
            processes, " process(es); peak resident ",
            round(Sys.maxrss() / 2^30; digits=1), " GB in this one")
    flush(io)
    return nothing
end

"""
    report_outcome(package, passed, seconds; io=stdout)

The run's last line, the same in every Tree* suite and whether the run
passed or not, for whatever reads a job's log:
`TreeAMR tests, gate tier: passed in 412 s`.

A process that `run_suite` started prints its group's label instead
(`Group 3 of 5: passed in 98 s`), from `TREE_TEST_GROUP`. The parent
copies each group's output into the log as the group ends, so with the
package's prefix a run killed before its own last line would show a
group's "passed" as the run's (eschnett/TreeAMR.jl#68); this way only the
run's own line starts with the package, and a killed run has none.
"""
function report_outcome(package::AbstractString, passed::Bool, seconds::Real;
                        io::IO=stdout)
    group = get(ENV, "TREE_TEST_GROUP", "")
    who = isempty(group) ? "$package tests, $(TIER[]) tier" : group
    println(io, "\n", who, ": ", passed ? "passed" : "FAILED", " in ",
            round(Int, seconds), " s")
    flush(io)
    return nothing
end

# --- the suite's files, and their layout over processes ----------------------
#
# A suite is a list of test files, each of which runs on its own after the
# suite's helper files, so that any split of them over processes is a
# correct one. A repository's `test/test_groups.jl` holds the list, and
# its `runtests.jl` asks `suite_plan` for the layout and `run_suite` to run
# it.

"""
    testfile(name, seconds, tier=:quick; spawns=false)

A test file of a suite: its `seconds` alone in a process at one thread,
compilation included (the weight a split balances), the first `tier` that
runs it, and whether it `spawns` subprocesses of its own, which count
against the core budget. A new file starts in `:quick`, and moves when the
quick run is measured over its budget.
"""
testfile(name, seconds, tier=:quick; spawns=false) = (; name, seconds, tier, spawns)

"The `files` this run's tier holds."
tier_files(files) = filter(f -> tier_runs(f.tier), files)

"The `files` this run's tier leaves out, as `name => tier`, for `report_left_out`."
left_out_files(files) = [f.name => f.tier for f in files if !tier_runs(f.tier)]

"""
    unlisted_test_files(files, dir; except=())

The `*_tests.jl` in `dir` that `files` does not name, but for the names in
`except`: a file the list leaves out runs in no tier, and nothing else
would notice.
"""
unlisted_test_files(files, dir; except=()) =
    setdiff(filter(endswith("_tests.jl"), readdir(dir)),
            [f.name * ".jl" for f in files], [e * ".jl" for e in except])

"""
    selected_test_files(files, args)

The test files named in `args`, with or without `.jl` and a `test/`
prefix, checked against `files` so that a typo fails at once rather than
after the package has loaded. A file named is run whatever its tier.
"""
function selected_test_files(files, args)
    names = [replace(basename(a), r"\.jl$" => "") for a in args]
    known = [f.name for f in files]
    for n in names
        n in known ||
            throw(ArgumentError("$n is not a test file of this suite; the files are " *
                                join(known, ", ")))
    end
    return names
end

"""
    suite_plan(files; spawning_cores=nothing, group_seconds=60,
               budget=core_budget(), threads=Threads.nthreads(), env=ENV)

How a run of `files` is laid out within its core budget: the plain files
in groups, one process a group, and the files that start subprocesses in
a process of their own, after the groups, so that its subprocesses do not
come on top of them. `spawning_cores` is what that process and its
subprocesses keep busy; on a budget of twice as much or more it runs
beside the groups instead. It has no default, since only the suite knows
what its subprocesses are, and is needed only where a file spawns.

A group lighter than `group_seconds` of weight is not worth a process,
since each pays the shared compilation again. `<PACKAGE>_TEST_GROUPS` sets
the number of groups by hand.
"""
function suite_plan(files; spawning_cores=nothing, group_seconds=60,
                    budget=core_budget(), threads=Threads.nthreads(), env=ENV)
    plain = [f for f in files if !f.spawns]
    spawning = [f.name for f in files if f.spawns]
    isempty(spawning) || spawning_cores !== nothing ||
        throw(ArgumentError("suite_plan needs spawning_cores, the cores that the " *
                            "process running " * join(spawning, ", ", " and ") *
                            " keeps busy with its subprocesses: they count against " *
                            "the core budget, and only the suite knows how many"))
    beside = !isempty(spawning) && !isempty(plain) && budget >= 2 * spawning_cores
    processes, each = split_budget(beside ? budget - spawning_cores : budget, threads)
    variable = uppercase(PACKAGE[]) * "_TEST_GROUPS"
    choice = isempty(PACKAGE[]) ? "" : get(env, variable, "")
    n = if isempty(choice)
        min(processes, max(1, sum(f -> f.seconds, plain; init=0) ÷ group_seconds))
    else
        m = tryparse(Int, choice)
        m !== nothing && m >= 1 ||
            throw(ArgumentError("$variable must be a positive integer, the number " *
                                "of processes to run the plain files in; got $choice"))
        m
    end
    return (; groups=pack_groups(plain, n), spawning, beside, threads=each, budget)
end

"How many test processes a `suite_plan` runs at a time, at most."
suite_processes(plan) = max(length(plan.groups) + plan.beside, !isempty(plan.spawning))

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

# The `k`th of `n` shares of `files`, by weight, packed as the groups are:
# how a run that is too much for one CI job is split over several.
function shard_files(files, (k, n))
    1 <= k <= n || throw(ArgumentError("a shard is k/n with 1 ≤ k ≤ n, the kth of n " *
                                       "shares of the test files; got $k/$n"))
    order = sortperm([f.seconds for f in files]; rev=true, alg=MergeSort)
    loads = zeros(Int, n)
    owner = zeros(Int, length(files))
    for i in order
        owner[i] = argmin(loads)
        loads[owner[i]] += files[i].seconds
    end
    return files[owner .== k]
end

# One process running `files`: `script <files…>` with this process's flags
# (`Base.julia_cmd()` carries `--check-bounds` and `--code-coverage` but
# not the threads), its project and `threads` threads. Its output goes to
# a file the child writes directly, so that stdout and stderr interleave
# as on a terminal. `TREE_TEST_GROUP` is its label, which `report_outcome`
# prints in place of the package's prefix, and `TREE_TEST_PROGRESS` the
# file that `report_progress` appends to.
function start_test_process(script, label, files, threads, progress)
    project = Base.active_project()
    path, io = mktemp()
    counts = "$threads,$(Threads.nthreads(:interactive))"
    julia = `$(Base.julia_cmd()) --threads=$counts --project=$project`
    cmd = addenv(`$julia $script $files`, "TREE_TEST_GROUP" => label,
                 "TREE_TEST_PROGRESS" => progress)
    proc = run(pipeline(cmd; stdout=io, stderr=io); wait=false)
    return (; label, files, proc, path, io, start=time())
end

# Held by whoever writes to the log, so that a line of progress does not
# land inside a group's output.
const LOG = ReentrantLock()

# Runs `f()` while copying the lines that the suite's processes append to
# `path` into the log, every `every` seconds and once more at the end.
function follow_progress(f, path; every=5)
    copied = 0
    function copy_new()
        lock(LOG) do
            text = open(io -> (seek(io, copied); read(io, String)), path)
            stop = findlast('\n', text)      # a line still being written waits
            stop === nothing && return nothing
            print(SubString(text, 1, stop))
            flush(stdout)
            copied += stop                    # in bytes, as `seek` counts
            return nothing
        end
    end
    timer = Timer(_ -> copy_new(), every; interval=every)
    try
        return f()
    finally
        close(timer)
        copy_new()
    end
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
        lock(LOG) do
            println("\n── $(j.label), $seconds s: ", join(j.files, " "))
            print(read(j.path, String))
            flush(stdout)          # before the summary's stderr, under `Pkg.test`
        end
        rm(j.path; force=true)
        @test success(j.proc)
    end
    return nothing
end

"""
    run_suite(plan, script)

Run the suite as `plan` lays it out, each process as `script <files…>`,
where `script` is the suite's `runtests.jl`, and record in the current
testset whether each passed. The calling process only starts the others
and waits: it has loaded neither the package nor the helpers, so it does
not count against the budget. A process's output is printed when it ends;
until then the log has a line as each test file starts and ends.
"""
function run_suite(plan, script::AbstractString)
    (; groups, spawning, beside, threads) = plan
    running = Any[]
    atexit() do
        for j in running
            process_running(j.proc) && kill(j.proc)
        end
    end
    progress, io = mktemp()
    close(io)
    start(label, files) =
        (push!(running, start_test_process(script, label, files, threads, progress));
         last(running))
    label = "The files with subprocesses"
    follow_progress(progress) do
        jobs = [start("Group $i of $(length(groups))", files)
                for (i, files) in enumerate(groups)]
        beside && push!(jobs, start(label, spawning))
        collect_test_processes(jobs)
        !beside && !isempty(spawning) &&
            collect_test_processes([start(label, spawning)])
    end
    rm(progress; force=true)
    return nothing
end

end # module
