# What the test suites of the Tree* packages share (TESTING.md): the tier a
# run is in, the marker that assigns a testset to a tier, the core budget
# a run sizes itself by, the machine-wide lock, and the report of where
# the time went. A helper, not a test. TreeAMR's `runtests.jl` includes it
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

export @tier, set_tier!, test_tier, tier_runs, report_left_out, core_budget,
       split_budget, with_test_lock, timed, report_times, report_outcome

# --- tiers -----------------------------------------------------------------
#
# The tiers are nested, each holding the one before it: `quick` is sized
# for one job on a GitHub runner, `gate` for ten minutes on a cluster node,
# and `full` is every test. A run is in one tier and runs every test
# marked with that tier or an earlier one.

const TIERS = (:quick, :gate, :full)

const TIER = Ref(:quick)
const TIER_VARIABLE = Ref("")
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
"""
function timed(f, label::AbstractString)
    start = time()
    try
        return f()
    finally
        push!(TIMES, String(label) => time() - start)
    end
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
"""
function report_outcome(package::AbstractString, passed::Bool, seconds::Real;
                        io::IO=stdout)
    println(io, "\n", package, " tests, ", TIER[], " tier: ",
            passed ? "passed" : "FAILED", " in ", round(Int, seconds), " s")
    flush(io)
    return nothing
end

end # module
