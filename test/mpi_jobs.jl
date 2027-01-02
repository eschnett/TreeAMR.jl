# The `mpiexec` jobs of the MPI test (M7), and of the checkpoint MPI test
# (M26), as a helper rather than a test: `runtests.jl` includes it before
# the first test, and `mpi_tests.jl` and `checkpoint_mpi_tests.jl`
# include it if it was not.
#
# Each job runs `mpi_workload.jl` in a process of its own — serially,
# which is the reference, and under `mpiexec` at three ranks and at two —
# and is compilation-bound: some 55 s of wall clock a job, against a few
# seconds of arithmetic (measured in M7 step 9, "Suite cost" in HISTORY.md).
# The reference is not run in the test process, whose earlier test files
# have loaded packages the ranks never load, and a package image can
# change what a Base function computes (`packages` in `mpi_workload.jl`).
# How many of them run at once follows from the core budget
# (`core_budget`, TESTING.md), not from the machine: on a budget with
# room for all three beside the rest (`early_launches`) they start at the
# start of the process that runs `mpi_tests.jl` and compile while its
# other files run; with room for the three at once (`concurrent_launches`)
# they start together in `mpi_tests.jl`; and on less, a laptop's or a CI
# runner's three cores, `mpi_tests.jl` runs the reference, the three-rank
# job and the two-rank job one after the other, and below four cores
# skips the three-rank job (`three_ranks`). The quick tier runs the
# workload's quick cases, serially and at two ranks.

using MPI: MPI

const MPI_WORKLOAD = joinpath(@__DIR__, "mpi_workload.jl")

# What `TREEAMR_TEST_MPI_CONCURRENT` decides by hand: `1` starts the jobs
# early and at once, `0` one after the other.
function launch_choice()
    choice = get(ENV, "TREEAMR_TEST_MPI_CONCURRENT", "")
    return choice == "1" ? true : choice == "0" ? false : nothing
end

# Whether the three jobs may run at once: six single-threaded processes,
# each compiling the workload, at about 2 GB resident a rank with its
# heap-size hint (2026-11-16; 3 GB without).
concurrent_launches() = something(launch_choice(), core_budget() >= 6)

# Whether they may start at the start of the process that runs
# `mpi_tests.jl`, beside its other files and the thread-independence
# test's subprocess of up to four threads.
early_launches() = something(launch_choice(), core_budget() >= SPAWNING_CORES)

# Whether the three-rank job runs at all: only on a budget with a core
# beyond its three ranks. On the macOS runners CI had (3 vCPUs of an M1) three
# ranks compiling at once got less than one core between them — 730 s
# against 222 s for two ranks, and past the 900 s deadline under coverage
# — while Ubuntu's 4 vCPUs ran them in about 240 s (2026-11-16). There the
# test compares the two-rank job alone. `TREEAMR_TEST_MPI_THREE=0` or `1`
# decides it by hand. The quick tier never runs it.
function three_ranks()
    tier_runs(:gate) || return false
    choice = get(ENV, "TREEAMR_TEST_MPI_THREE", "")
    choice == "1" && return true
    choice == "0" && return false
    return core_budget() >= 4
end

# The workload's arguments beyond `mpi`: the quick tier runs its quick
# cases only.
workload_args() = tier_runs(:gate) ? String[] : ["quick"]

# The workload under `mpiexec -n $n`, or with `n = 0` serially without
# `mpiexec` (the reference), started and not waited for, and failing if
# `timeout` seconds pass first. Each process gets the same Julia flags,
# the test process's, and the same project. Each rank gets a heap-size
# hint of 1 GB, which holds it to 2.0 GB resident in the same time,
# against 3.0 GB without (2026-11-16); nearly all of the rest is
# compiled code, which the hint cannot shrink (512 MB saves nothing more
# and costs 17 % in time). It was added for the macOS runners' 7 GB, but
# the timeouts there were short CPU, not memory (see `three_ranks`).
function launch_workload(n; threads=1, timeout=900)
    project = Base.active_project()
    julia = `$(Base.julia_cmd()) --threads=$threads --heap-size-hint=1G
             --project=$project $MPI_WORKLOAD`
    args = workload_args()
    cmd = if n == 0
        `$julia $args`
    else
        mpi = MPI.mpiexec()
        setenv(`$mpi -n $n $julia mpi $args`, mpi.env)
    end
    out, err = IOBuffer(), IOBuffer()
    proc = run(pipeline(cmd; stdout=out, stderr=err); wait=false)
    return (; n, proc, out, err, start=time(), timeout)
end

# The processes under `pid`, children first found by `pgrep -P`: `mpiexec`,
# MPICH's proxy and the ranks.
function descendants(pid)
    found = Int[]
    for line in eachline(ignorestatus(`pgrep -P $pid`))
        child = parse(Int, line)
        push!(found, child)
        append!(found, descendants(child))
    end
    return found
end

# What a job that ran out of time was doing, for the error: CPU, memory and
# age of each of its processes, which tells a hang (ranks spinning in MPI,
# or idle) from a slow run (ranks compiling), and each Julia rank's
# backtrace, which Julia writes to the job's stderr on SIGINFO (macOS, BSD)
# or SIGUSR1 (Linux), followed by a one-second profile.
function rank_state(proc)
    # The process itself too: the serial reference has no `mpiexec` above it.
    pids = [getpid(proc); descendants(getpid(proc))]
    table = read(ignorestatus(`ps -o pid,ppid,%cpu,rss,time,etime,command
                                  -p $(join(pids, ","))`), String)
    signal = Sys.isapple() || Sys.isbsd() ? "INFO" : "USR1"
    for line in split(table, '\n')[2:end]
        words = split(line)
        # By the binary's name, not its path: MPICH's `mpiexec` and proxy
        # live under `~/.julia`, and SIGUSR1 would end them.
        length(words) >= 7 && startswith(basename(words[7]), "julia") || continue
        run(ignorestatus(`kill -$signal $(words[1])`))
    end
    sleep(10)
    # The whole machine: whether the ranks were short of CPU, and to what.
    load = read(ignorestatus(`uptime`), String)
    bycpu = Sys.islinux() ? "--sort=-%cpu" : "-r"   # Linux's `-r` means running only
    top = join(first(split(read(ignorestatus(`ps -A -o pid,ppid,%cpu,rss,time,etime,command
                                                 $bycpu`), String), '\n'), 12), '\n')
    return table * "\nThe machine:\n" * load * top
end

# Its output, with the deadline from its start: a rank that waited for a
# message never sent would otherwise hang the suite. A failed job takes
# the jobs in `others` down with it, since the test fails anyway.
function finish_workload(job; others=())
    (; n, proc, out, err, start, timeout) = job
    how = n == 0 ? "serially" : "at -n $n"
    left = max(1.0, timeout - (time() - start))
    if timedwait(() -> process_exited(proc), left) !== :ok
        state = rank_state(proc)
        kill(proc)
        foreach(j -> kill(j.proc), others)
        error("the MPI workload $how did not finish in $timeout s.\n" *
              "Its processes before the kill:\n$state\n" *
              "Its output so far:\n" * String(take!(out)) *
              "\nIts stderr, with each rank's backtrace:\n" * String(take!(err)))
    end
    if !success(proc)
        foreach(j -> kill(j.proc), others)
        error("the MPI workload $how failed; its stderr:\n" * String(take!(err)))
    end
    # How close it came to its deadline, in every CI cell's log.
    @info "The MPI workload $how took $(round(Int, time() - start)) s of $timeout"
    return String(take!(out))
end

# The workload's lines, split into those that must agree byte for byte,
# the floating-point sums, and the rank-count-dependent `#` lines.
workload_lines(out) = split(out, '\n'; keepempty=false)

# Every line of `out` that does not match its counterpart in `ref`: the
# same line, or a `sum` line whose value agrees to `rtol`. `#` lines are
# not compared.
function workload_mismatches(ref, out; rtol=1e-12)
    a = filter(!startswith("#"), workload_lines(ref))
    b = filter(!startswith("#"), workload_lines(out))
    length(a) == length(b) || return ["$(length(a)) lines against $(length(b))"]
    bad = String[]
    for (x, y) in zip(a, b)
        wx, wy = split(x), split(y)
        same = if length(wx) == 4 && wx[2] == "sum"
            wx[1:3] == wy[1:3] &&
                isapprox(parse(Float64, wx[4]), parse(Float64, wy[4]); rtol=rtol)
        else
            x == y
        end
        same || push!(bad, "$x  vs  $y")
    end
    return bad
end

# The checkpoint workload (`checkpoint_mpi_workload.jl`, M26) under
# `mpiexec -n $n`, started and not waited for, loading the files of the
# runs at the rank counts `from` once they are there, and failing if
# `timeout` seconds pass first; `finish_workload` collects it. Its serial
# reference runs in the test process (`checkpoint_mpi_tests.jl`). Each
# waits at its checkpoint loads for the files of the runs it loads,
# sleeping, not spinning in MPI. The heap-size hint is `launch_workload`'s.
const CHECKPOINT_MPI_WORKLOAD = joinpath(@__DIR__, "checkpoint_mpi_workload.jl")

function launch_checkpoint_workload(n, dir; from, threads=1, timeout=900)
    mpi = MPI.mpiexec()
    project = Base.active_project()
    cmd = `$mpi -n $n $(Base.julia_cmd()) --threads=$threads --heap-size-hint=1G
           --project=$project $CHECKPOINT_MPI_WORKLOAD mpi`
    cmd = addenv(setenv(cmd, mpi.env), "TREEAMR_CHECKPOINT_DIR" => dir,
                 "TREEAMR_CHECKPOINT_FROM" => join(from, " "),
                 "TREEAMR_CHECKPOINT_WAIT" => string(timeout))
    out, err = IOBuffer(), IOBuffer()
    proc = run(pipeline(cmd; stdout=out, stderr=err); wait=false)
    return (; n, proc, out, err, start=time(), timeout)
end

# The jobs started at the start of the suite, if any; `mpi_tests.jl` takes
# them. Their deadline covers the suite before `mpi_tests.jl` as well, and
# a suite that ends without taking them kills them.
const MPI_JOBS = Ref{Any}(nothing)

function start_mpi_jobs!()
    early_launches() || return nothing
    serial = launch_workload(0; timeout=3600)
    three = three_ranks() ? launch_workload(3; timeout=3600) : nothing
    two = launch_workload(2; timeout=3600)
    MPI_JOBS[] = (; serial, three, two)
    atexit() do
        for job in (serial, three, two)
            job === nothing || process_running(job.proc) && kill(job.proc)
        end
    end
    return nothing
end

function take_mpi_jobs!()
    jobs = MPI_JOBS[]
    MPI_JOBS[] = nothing
    return jobs
end
