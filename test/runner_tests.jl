# The shared runner (`shared/TreeTests.jl`): what a run prints for whatever
# reads its log. A run's result is the last line of its log that starts
# with the package's name (the gate specs' `[after]` step, `ci/gate.sh
# collect`), so no process the run starts may print such a line: a run
# killed at its time limit, before its own last line, would show a group's
# "passed" as its own (eschnett/TreeAMR.jl#68).

# The environment of a process that is not one of a suite's groups, even
# when this file runs in one.
function runner_env()
    env = copy(ENV)
    delete!(env, "TREE_TEST_GROUP")
    delete!(env, "TREE_TEST_PROGRESS")
    return env
end

@testset "A group's outcome line does not start with the package" begin
    # A group that printed the package's prefix would be read as the run
    # whenever the run was killed before its own line.
    io = IOBuffer()
    withenv("TREE_TEST_GROUP" => nothing) do
        return TreeTests.report_outcome("Pkg", true, 1.4; io)
    end
    @test strip(String(take!(io))) == "Pkg tests, $(TreeTests.TIER[]) tier: passed in 1 s"
    withenv("TREE_TEST_GROUP" => "Group 2 of 3") do
        return TreeTests.report_outcome("Pkg", false, 2.6; io)
    end
    @test strip(String(take!(io))) == "Group 2 of 3: FAILED in 3 s"
end

@testset "A suite's log has one line that starts with the package, its last" begin
    # The whole path: `run_suite` starts two groups, which report, copies
    # their output into the log as each ends, and the run reports last. A
    # group that did not learn its label from `start_test_process` would
    # print a second such line.
    mktempdir() do dir
        script = joinpath(dir, "runtests.jl")
        shared = joinpath(@__DIR__, "shared", "TreeTests.jl")
        write(script, """
              using Test
              include($(repr(shared)))
              using .TreeTests
              set_tier!("Pkg")
              if isempty(ARGS)
                  @testset "suite" begin
                      run_suite((; groups=[["a"], ["b"]], spawning=String[],
                                  beside=false, threads=1), @__FILE__)
                  end
              end
              report_outcome("Pkg", true, 0)
              """)
        project = Base.active_project()
        cmd = `$(Base.julia_cmd()) --startup-file=no --project=$project $script`
        lines = filter(!isempty, split(read(setenv(cmd, runner_env()), String), '\n'))
        @test count(startswith("Pkg tests, "), lines) == 1
        @test startswith(last(lines), "Pkg tests, ")
        @test count(l -> occursin(r"^Group [12] of 2: passed in \d+ s$", l), lines) == 2
    end
end

@testset "A run killed in a test file has said which one" begin
    # A process's output reaches the log when the process ends, so a CI
    # job stopped at its time limit used to log nothing at all of the
    # files it had run: five macOS runs in December 2026. The suite here
    # hangs in its second file and is killed there.
    mktempdir() do dir
        script = joinpath(dir, "runtests.jl")
        shared = joinpath(@__DIR__, "shared", "TreeTests.jl")
        write(script, """
              using Test
              include($(repr(shared)))
              using .TreeTests
              set_tier!("Pkg")
              if isempty(ARGS)
                  run_suite((; groups=[["quick", "hangs"]], spawning=String[],
                              beside=false, threads=1), @__FILE__)
              else
                  timed(() -> nothing, "quick")
                  # Until this test's directory is gone: the process
                  # outlives its parent, which is killed.
                  timed("hangs") do
                      while isdir($(repr(dir)))
                          sleep(0.1)
                      end
                  end
              end
              """)
        project = Base.active_project()
        cmd = `$(Base.julia_cmd()) --startup-file=no --project=$project $script`
        log = Pipe()
        proc = run(pipeline(setenv(cmd, runner_env()); stdout=log, stderr=devnull);
                   wait=false)
        close(log.in)
        lines = String[]
        # The deadline only bounds a failure: the loop ends at the line
        # it waits for.
        deadline = Timer(_ -> kill(proc), 120)
        for line in eachline(log)
            push!(lines, line)
            line == "Group 1 of 1: hangs started" && break
        end
        close(deadline)
        kill(proc)
        wait(proc)
        @test filter(!isempty, lines) ==
              ["Group 1 of 1: quick started", "Group 1 of 1: quick ended after 0 s",
               "Group 1 of 1: hangs started"]
    end
end

@testset "The shards of a suite hold every file once" begin
    # A file that no shard held would run in no CI job, and nothing else
    # would notice.
    files = [testfile("t$i", s) for (i, s) in enumerate((5, 300, 5, 120, 40, 40, 7))]
    for n in 1:9
        shards = [TreeTests.shard_files(files, (k, n)) for k in 1:n]
        @test sort([f.name for s in shards for f in s]) == sort([f.name for f in files])
    end
    @test_throws "1 ≤ k ≤ n" TreeTests.shard_files(files, (3, 2))
    @test_throws "1 ≤ k ≤ n" TreeTests.shard_files(files, (0, 2))
end
