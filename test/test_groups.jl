# The test files and the tier of each ("Tiers" and "Processes and the
# core budget" in CODE.md, TESTING.md for the rules). Every test file runs
# on its own after the helper files, so any split of them over processes
# is a correct one: the weights below only balance it. The split itself
# is the shared module's (`suite_plan` in `shared/TreeTests.jl`).

# The helper files every test process includes, in this order: the
# oracles and the test applications first, then the definitions split
# off from test files (`helpers/`), which call nothing at include time.
# `helpers/checkpoint.jl` loads HDF5, and with it TreeAMR's HDF5
# extension, which costs a process 0.2–0.4 s (the laptop, 2026-12-19).
const TEST_HELPERS = ["oracles.jl", "ghost_oracles.jl", "wave.jl", "subcycle.jl",
                      "burgers.jl", "helpers/ghost.jl", "helpers/centering.jl",
                      "helpers/reflect.jl",
                      "helpers/rotate.jl", "helpers/interpolate.jl",
                      "helpers/partition.jl", "helpers/exchange.jl",
                      "helpers/regrid_exchange.jl", "helpers/state.jl",
                      "helpers/walls.jl", "helpers/patch.jl", "helpers/glue.jl",
                      "helpers/ball.jl", "helpers/seam.jl", "helpers/pending.jl",
                      "helpers/tables.jl", "helpers/clocks.jl", "helpers/range.jl",
                      "helpers/checkpoint.jl", "helpers/payload.jl"]

# Every test file in the order a single process runs them, each a
# `testfile`: its seconds at one thread, the first tier that runs it,
# and whether it starts subprocesses of its own. A file in the quick
# tier may still leave testsets to a later tier (`@tier`, `@tier_each`),
# so its seconds are those of the running tier, `seconds(quick, gate)`:
# with the gate's in both, the quick run's three groups took 307, 309
# and 533 s. The quick ones are those of GitHub's bounds-checked job,
# which has the tightest budget (an EPYC 9V74, 2026-12-29), scaled for
# the files that lost testsets to the gate tier since; the gate ones
# those of the gate's bounds-checked run on Symmetry (an EPYC node,
# `--check-bounds=yes`, the files in sixteen groups, 2026-12-02). They
# need refreshing only when the groups come out badly unbalanced. The
# checkpoint files (M26), `group_tests` and `seam_stencil_tests` are
# from the same run of the gate on 2026-12-19 (eschnett/TreeAMR.jl#98,
# 4aaaa1c), where the last two, weighted 20 and 228, took 245 and 365 s
# and made the longest groups. `clocks_tests` and `subcycle_tests` are
# scaled from the laptop's times after they lost testsets to the gate tier
# and gained the step on parts of the mesh (2026-12-31).
seconds(quick, gate) = tier_runs(:gate) ? gate : quick

const TEST_FILES = [testfile("tree_tests", seconds(25, 18)),
                    testfile("ghost_tests", seconds(97, 110)),
                    testfile("centering_tests", seconds(57, 117)),
                    testfile("element_tests", 156, :gate),
                    testfile("position_tests", 149, :gate),
                    testfile("closed_tests", 285, :gate),
                    testfile("reflect_tests", 127, :gate),
                    testfile("outflow_tests", seconds(14, 48)),
                    testfile("rotate_tests", 172, :gate),
                    testfile("halfturn_tests", 154, :gate),
                    testfile("seam_tests", 266, :gate),
                    testfile("seam_stencil_tests", 365, :gate),
                    testfile("patch_tests", 94, :gate),
                    testfile("symmetry_tests", 91, :gate),
                    testfile("tensor_tests", seconds(72, 60)),
                    testfile("group_tests", seconds(91, 245)),
                    testfile("interpolate_tests", seconds(183, 127)),
                    testfile("element_interpolate_tests", 69, :gate),
                    testfile("atlas_tests", 36, :gate),
                    testfile("glue_tests", 29, :gate),
                    testfile("glue_ball_tests", 40, :gate),
                    testfile("glue_lagrange_tests", 63, :gate),
                    testfile("glue_exchange_tests", 64, :gate),
                    testfile("glue_closed_tests", 22, :gate),
                    testfile("interface_tests", seconds(19, 17)),
                    testfile("partition_tests", seconds(16, 33)),
                    testfile("exchange_tests", 195, :gate),
                    testfile("regrid_exchange_tests", 161, :gate),
                    testfile("interpolate_exchange_tests", 137, :gate),
                    testfile("allvariables_tests", seconds(28, 49)),
                    testfile("state_tests", seconds(28, 37)),
                    testfile("fold_tests", seconds(30, 32)),
                    testfile("regrid_tests", seconds(54, 60)),
                    testfile("bounded_tests", 153, :gate),
                    testfile("staggered_conservative_tests", seconds(31, 45)),
                    testfile("relative_tests", seconds(9, 28)),
                    testfile("clocks_tests", seconds(20, 100)),
                    testfile("wave_tests", seconds(44, 40)),
                    testfile("wave_cell_tests", seconds(5, 40)),
                    testfile("subcycle_tests", seconds(48, 230)),
                    testfile("unified_tests", seconds(54, 61)),
                    testfile("burgers_tests", seconds(39, 56)),
                    testfile("imex_tests", 25, :gate),
                    testfile("type_tests", 115, :gate),
                    testfile("payload_tests", 170, :gate),
                    testfile("checkpoint_tests", seconds(56, 210)),
                    testfile("checkpoint_restart_tests", 83, :gate),
                    testfile("checkpoint_geometry_tests", 191, :gate),
                    testfile("checkpoint_components_tests", 42, :gate),
                    testfile("checkpoint_device_tests", seconds(1, 5)),
                    testfile("checkpoint_partition_tests", seconds(4, 4)),
                    testfile("runner_tests", seconds(8, 15); spawns=true),
                    testfile("thread_tests", seconds(51, 218); spawns=true),
                    testfile("mpi_tests", seconds(49, 45); spawns=true),
                    testfile("checkpoint_mpi_tests", 174, :gate; spawns=true),
                    testfile("gpu_tests", 309, :gate)]

# The cores set aside for the process that runs the files with
# subprocesses, where it runs beside the groups: the three MPI jobs' six
# ranks, the thread workload's four threads, and the two that wait.
const SPAWNING_CORES = 12

# The test files with no entry above, by intent: the device counterpart of
# the MPI tests runs in an environment of its own (CLAUDE.md, "Commands").
const UNLISTED = ["mpi_device_tests"]
