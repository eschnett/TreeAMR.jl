# The test suite (TESTING.md has the rules; "Tests" in CODE.md what is in
# which tier). With no arguments it runs the files of this run's tier,
# `TREEAMR_TEST_TIER` (`quick` unless set; `gate`, `full`), split over as
# many processes as the core budget allows, `TREE_TEST_CORES` (3 unless
# set), holding the machine-wide test lock. With test file names as
# arguments it runs those, in this process:
#
#     julia --project=test test/runtests.jl exchange_tests regrid_tests
#
# which is also how each process of the suite is started. `--plain` and
# `--subprocesses` narrow the suite to the files that start no subprocess
# of their own, or to those that do (the thread-independence and MPI
# tests): the two halves CI runs as two jobs. `--shard=k/n` keeps the `k`th
# of `n` shares of the plain files, by weight, which is how CI splits the
# macOS run over jobs. `TREE_TEST_VERBOSE=1` prints every testset's time.

using Test

include("shared/TreeTests.jl")
using .TreeTests

const TIER = set_tier!("TreeAMR")
include("test_groups.jl")

const VERBOSE = get(ENV, "TREE_TEST_VERBOSE", "") == "1"

const START = time()
const PASSED = Ref(false)

const OPTIONS = filter(startswith("--"), ARGS)
const NAMED = filter(!startswith("--"), ARGS)
const SHARDS = filter(!isnothing, match.(r"^--shard=(\d+)/(\d+)$", OPTIONS))
length(SHARDS) <= 1 &&
    issubset(OPTIONS, ("--plain", "--subprocesses", (m.match for m in SHARDS)...)) ||
    throw(ArgumentError("the options are --plain (the files that start no subprocess), " *
                        "--subprocesses (those that do) and one --shard=k/n (the kth " *
                        "of n shares of the plain files); got " * join(OPTIONS, " ")))

if isempty(NAMED)
    # The suite: this process starts the others and waits for them.
    const FILES = let files = filter(f -> f.spawns ? !("--plain" in OPTIONS) :
                                          !("--subprocesses" in OPTIONS),
                                     tier_files(TEST_FILES))
        isempty(SHARDS) ? files :
        [TreeTests.shard_files(filter(f -> !f.spawns, files),
                               Tuple(parse.(Int, only(SHARDS).captures)));
         filter(f -> f.spawns, files)]
    end
    const PLAN = suite_plan(FILES; spawning_cores=SPAWNING_CORES)
    const NPROCESSES = suite_processes(PLAN)
    @info "Running the $TIER tier of the tests in $(length(PLAN.groups)) process(es) " *
          "of $(PLAN.threads) thread(s), on a budget of $(PLAN.budget) cores"
    try
        with_test_lock() do
            @testset "TreeAMR.jl" begin
                @testset "Every test file is in a tier" begin
                    # A file that `TEST_FILES` does not name runs in no
                    # tier, and nothing else would notice.
                    @test isempty(unlisted_test_files(TEST_FILES, @__DIR__;
                                                      except=UNLISTED))
                end
                run_suite(PLAN, @__FILE__)
            end
        end
        PASSED[] = true
    finally
        report_left_out(; files=left_out_files(TEST_FILES))
        println("\nAt most $NPROCESSES test process(es) at a time.")
        report_outcome("TreeAMR", PASSED[], time() - START)
    end
else
    using Random
    using TreeAMR

    foreach(include, TEST_HELPERS)
    include("mpi_jobs.jl")

    const SELECTED = selected_test_files(TEST_FILES, NAMED)
    @info "Running $(length(SELECTED)) test file(s) in the $TIER tier on " *
          "$(Threads.nthreads()) thread(s)"

    try
        with_test_lock() do
            # The MPI test's `mpiexec` jobs start now where the budget has room
            # for them beside the rest, and are collected by `mpi_tests.jl` (M7).
            "mpi_tests" in SELECTED && start_mpi_jobs!()
            @testset verbose = VERBOSE "TreeAMR.jl" begin
                for file in SELECTED
                    timed(file) do
                        include("$file.jl")
                    end
                end
            end
        end
        PASSED[] = true
    finally
        report_times()
        report_left_out()
        report_outcome("TreeAMR", PASSED[], time() - START)
    end
end
