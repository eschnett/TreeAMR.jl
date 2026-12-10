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
